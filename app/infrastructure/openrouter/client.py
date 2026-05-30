"""Low-level asynchronous OpenRouter API client.

This adapter is the *only* place that knows how to talk HTTP to OpenRouter. It
centralises authentication, retries, timeouts, client-side rate limiting and
logging so the higher-level provider adapters can stay declarative.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config.settings import Settings
from app.domain.exceptions.domain_exceptions import OpenRouterException
from app.infrastructure.logging.logging_config import get_logger

logger = get_logger(__name__)

#: HTTP status codes worth retrying (rate limit + transient upstream errors).
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class _RetryableOpenRouterError(OpenRouterException):
    """Internal marker so tenacity only retries transient failures."""


class OpenRouterClient:
    """Thin async wrapper over the OpenRouter chat-completions endpoint."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient) -> None:
        """Initialise the client.

        Args:
            settings: Application settings (API key, models, timeouts).
            client: A shared, externally-managed ``httpx.AsyncClient``.
        """

        self._settings = settings
        self._client = client
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_requests)

    @property
    def _headers(self) -> dict[str, str]:
        """Authentication and attribution headers required by OpenRouter."""
        return {
            "Authorization": f"Bearer {self._settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self._settings.openrouter_referer,
            "X-Title": self._settings.openrouter_title,
        }

    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        force_json: bool = True,
        max_tokens: int | None = None,
    ) -> str:
        """Call the chat-completions endpoint and return the message content.

        Args:
            model: OpenRouter model identifier.
            messages: Chat messages (may include multimodal parts).
            temperature: Sampling temperature; defaults to deterministic.
            force_json: Request ``response_format=json_object`` when ``True``.
            max_tokens: Optional output token cap.

        Returns:
            The assistant message content as a string.

        Raises:
            OpenRouterException: On configuration, transport, or protocol error.
        """

        if not self._settings.openrouter_api_key:
            raise OpenRouterException(
                "OPENROUTER_API_KEY is not configured.",
            )

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if force_json:
            payload["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        return await self._send_with_retry(model=model, payload=payload)

    async def _send_with_retry(self, *, model: str, payload: dict[str, Any]) -> str:
        """Execute the request with bounded exponential-backoff retries."""
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._settings.max_retries + 1),
            wait=wait_exponential(
                multiplier=self._settings.retry_backoff_seconds, max=30
            ),
            retry=retry_if_exception_type(
                (_RetryableOpenRouterError, httpx.TransportError)
            ),
            reraise=True,
        )

        async for attempt in retrying:
            with attempt:
                return await self._post(model=model, payload=payload)

        # Unreachable: AsyncRetrying either returns or reraises.
        raise OpenRouterException("Exhausted OpenRouter retries.")  # pragma: no cover

    async def _post(self, *, model: str, payload: dict[str, Any]) -> str:
        """Perform a single POST and extract the message content."""
        url = f"{self._settings.openrouter_base_url_str}/chat/completions"
        started = time.perf_counter()

        async with self._semaphore:
            try:
                response = await self._client.post(
                    url,
                    headers=self._headers,
                    json=payload,
                    timeout=self._settings.request_timeout,
                )
            except httpx.TransportError as exc:
                logger.warning("OpenRouter transport error", extra={"model": model})
                raise exc

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

        if response.status_code in _RETRYABLE_STATUS:
            logger.warning(
                "OpenRouter transient error",
                extra={
                    "model": model,
                    "status_code": response.status_code,
                    "elapsed_ms": elapsed_ms,
                },
            )
            raise _RetryableOpenRouterError(
                f"OpenRouter returned retryable status {response.status_code}.",
                status_code=response.status_code,
            )

        if response.status_code >= 400:
            logger.error(
                "OpenRouter request failed",
                extra={"model": model, "status_code": response.status_code},
            )
            raise OpenRouterException(
                f"OpenRouter request failed with status {response.status_code}.",
                status_code=response.status_code,
                details=_safe_body(response),
            )

        logger.info(
            "OpenRouter request completed",
            extra={"model": model, "elapsed_ms": elapsed_ms},
        )
        return self._extract_content(response)

    @staticmethod
    def _extract_content(response: httpx.Response) -> str:
        """Pull the assistant message text out of a successful response."""
        try:
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise OpenRouterException(
                "Unexpected OpenRouter response shape.", details=str(exc)
            ) from exc


def _safe_body(response: httpx.Response) -> Any:
    """Return a JSON body if possible, otherwise truncated text."""
    try:
        return response.json()
    except ValueError:
        return response.text[:500]
