"""OpenRouter-backed implementation of :class:`VLMProvider`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.core.utils.json_parser import parse_model_json
from app.domain.exceptions.domain_exceptions import OpenRouterException, VLMException
from app.domain.interfaces.vlm_provider import VLMProvider
from app.domain.models.image import RCImage
from app.infrastructure.logging.logging_config import get_logger
from app.infrastructure.openrouter.client import OpenRouterClient
from app.prompts.rc_vlm_prompt import build_vlm_messages

logger = get_logger(__name__)


class OpenRouterVLMProvider(VLMProvider):
    """Extracts structured RC JSON directly from images via a vision model."""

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
            model: Vision model identifier (e.g. ``qwen/qwen2.5-vl-72b-instruct``).
            max_tokens: Output token budget for the completion.
            json_retries: Extra generation attempts if the model returns
                content that is not valid JSON (helps with flaky free models).
            force_json: Whether to request ``response_format=json_object``;
                disable for models that do not support it (e.g. Gemma).
        """

        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._json_retries = json_retries
        self._force_json = force_json

    async def extract_json(self, images: Sequence[RCImage]) -> dict[str, Any]:
        """Send images to the VLM and parse its JSON response.

        Transport failures are not retried here (the client already retries
        transient HTTP errors); only unparseable output triggers a re-generation.

        Raises:
            VLMException: If the call fails or output is not valid JSON.
        """

        if not images:
            raise VLMException("Cannot run VLM extraction without images.")

        messages = build_vlm_messages(images)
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
                raise VLMException(
                    "VLM provider request failed.", details=exc.message
                ) from exc

            try:
                return parse_model_json(content)
            except ValueError as exc:
                last_error = exc
                logger.warning(
                    "VLM returned unparseable JSON; retrying",
                    extra={"attempt": attempt + 1, "model": self._model},
                )

        raise VLMException(
            "VLM returned output that is not valid JSON.", details=str(last_error)
        )
