"""Domain-level exception hierarchy.

These exceptions are intentionally free of any HTTP/transport concepts. The API
layer is responsible for translating them into status codes, keeping the domain
independent of the delivery mechanism.
"""

from __future__ import annotations

from typing import Any


class RCExtractionError(Exception):
    """Base class for all domain errors raised by the extraction system."""

    #: Stable, machine-readable error code surfaced to API clients.
    code: str = "rc_extraction_error"

    def __init__(self, message: str, *, details: Any | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


class OCRException(RCExtractionError):
    """Raised when an OCR engine fails to produce text."""

    code = "ocr_error"


class LLMException(RCExtractionError):
    """Raised when the LLM provider fails or returns unusable output."""

    code = "llm_error"


class VLMException(RCExtractionError):
    """Raised when the VLM provider fails or returns unusable output."""

    code = "vlm_error"


class OpenRouterException(RCExtractionError):
    """Raised for transport/protocol failures talking to OpenRouter."""

    code = "openrouter_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        details: Any | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.status_code = status_code


class ValidationException(RCExtractionError):
    """Raised when extracted data fails domain validation/normalisation."""

    code = "validation_error"


class ConfigurationException(RCExtractionError):
    """Raised when the application is misconfigured (e.g. missing API key)."""

    code = "configuration_error"


class UnsupportedStrategyError(ConfigurationException):
    """Raised when an extraction mode has no registered strategy."""

    code = "unsupported_strategy"


class UnsupportedOCREngineError(ConfigurationException):
    """Raised when an OCR engine has no registered provider."""

    code = "unsupported_ocr_engine"


class InvalidImageError(RCExtractionError):
    """Raised when an uploaded file is missing, too large, or not an image."""

    code = "invalid_image"
