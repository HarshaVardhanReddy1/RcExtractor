"""Factory that builds the configured :class:`RCExtractionStrategy`.

Implements the Strategy + Factory patterns: a registry maps each
:class:`ExtractionMode` to a builder, so new pipelines are added by registering
a builder rather than editing branching logic (Open/Closed Principle).
"""

from __future__ import annotations

from collections.abc import Callable

from app.application.strategies.ocr_llm_strategy import OCRLLMExtractionStrategy
from app.application.strategies.vlm_strategy import VLMExtractionStrategy
from app.core.config.settings import Settings
from app.core.constants.enums import ExtractionMode
from app.domain.exceptions.domain_exceptions import UnsupportedStrategyError
from app.domain.interfaces.extraction_strategy import RCExtractionStrategy
from app.domain.interfaces.response_validator import ResponseValidator
from app.infrastructure.ocr.ocr_factory import OCRProviderFactory
from app.infrastructure.openrouter.client import OpenRouterClient
from app.infrastructure.openrouter.llm_client import OpenRouterLLMProvider
from app.infrastructure.openrouter.vlm_client import OpenRouterVLMProvider

StrategyBuilder = Callable[[], RCExtractionStrategy]


class StrategyFactory:
    """Resolves the active extraction strategy from configuration."""

    def __init__(
        self,
        settings: Settings,
        openrouter_client: OpenRouterClient,
        validator: ResponseValidator,
    ) -> None:
        self._settings = settings
        self._client = openrouter_client
        self._validator = validator
        self._builders: dict[ExtractionMode, StrategyBuilder] = {
            ExtractionMode.OCR_LLM: self._build_ocr_llm,
            ExtractionMode.VLM: self._build_vlm,
        }

    def create(self) -> RCExtractionStrategy:
        """Build the strategy for the configured ``EXTRACTION_MODE``.

        Raises:
            UnsupportedStrategyError: If the mode has no registered builder.
        """

        builder = self._builders.get(self._settings.extraction_mode)
        if builder is None:
            raise UnsupportedStrategyError(
                f"No strategy registered for mode '{self._settings.extraction_mode}'."
            )
        return builder()

    def _build_ocr_llm(self) -> RCExtractionStrategy:
        """Construct the OCR + LLM pipeline with the configured OCR engine."""
        ocr_provider = OCRProviderFactory.create(self._settings.ocr_engine)
        llm_provider = OpenRouterLLMProvider(
            self._client,
            self._settings.chat_model,
            max_tokens=self._settings.model_max_tokens,
            json_retries=self._settings.model_json_retries,
            force_json=self._settings.model_force_json,
        )
        return OCRLLMExtractionStrategy(ocr_provider, llm_provider, self._validator)

    def _build_vlm(self) -> RCExtractionStrategy:
        """Construct the direct VLM pipeline."""
        vlm_provider = OpenRouterVLMProvider(
            self._client,
            self._settings.vlm_model,
            max_tokens=self._settings.model_max_tokens,
            json_retries=self._settings.model_json_retries,
            force_json=self._settings.model_force_json,
        )
        return VLMExtractionStrategy(vlm_provider, self._validator)
