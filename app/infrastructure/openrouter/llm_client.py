"""OpenRouter-backed implementation of :class:`LLMProvider`."""

from __future__ import annotations

from typing import Any

from app.core.utils.json_parser import parse_model_json
from app.domain.exceptions.domain_exceptions import LLMException, OpenRouterException
from app.domain.interfaces.llm_provider import LLMProvider
from app.infrastructure.logging.logging_config import get_logger
from app.infrastructure.openrouter.client import OpenRouterClient
from app.prompts.rc_llm_prompt import build_llm_messages

logger = get_logger(__name__)


class OpenRouterLLMProvider(LLMProvider):
    """Generates structured RC JSON from OCR text via an OpenRouter chat model."""

    def __init__(
        self,
        client: OpenRouterClient,
        model: str,
        *,
        max_tokens: int = 1500,
        json_retries: int = 2,
        force_json: bool = True,
    ) -> None:
        """Initialise the provider.

        Args:
            client: Shared low-level OpenRouter client.
            model: Chat model identifier (e.g. ``openai/gpt-oss-120b``).
            max_tokens: Output token budget for the completion.
            json_retries: Extra generation attempts if the model returns
                content that is not valid JSON.
            force_json: Whether to request ``response_format=json_object``;
                disable for models that do not support it (e.g. Gemma).
        """

        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._json_retries = json_retries
        self._force_json = force_json

    async def generate_structured_output(self, text: str) -> dict[str, Any]:
        """Send OCR text to the LLM and parse its JSON response.

        Transport failures are not retried here (the client already retries
        transient HTTP errors); only unparseable output triggers a re-generation.

        Raises:
            LLMException: If the call fails or output is not valid JSON.
        """

        if not text or not text.strip():
            raise LLMException("Cannot run LLM extraction on empty OCR text.")

        messages = build_llm_messages(text)
        last_error: ValueError | None = None

        for attempt in range(self._json_retries + 1):
            try:
                content = await self._client.chat_completion(
                    model=self._model,
                    messages=messages,
                    max_tokens=self._max_tokens,
                    force_json=self._force_json,
                )
            except OpenRouterException as exc:
                raise LLMException(
                    "LLM provider request failed.", details=exc.message
                ) from exc

            try:
                return parse_model_json(content)
            except ValueError as exc:
                last_error = exc
                logger.warning(
                    "LLM returned unparseable JSON; retrying",
                    extra={"attempt": attempt + 1, "model": self._model},
                )

        raise LLMException(
            "LLM returned output that is not valid JSON.", details=str(last_error)
        )
