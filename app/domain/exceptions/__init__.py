"""Public export surface for domain exceptions."""

from app.domain.exceptions.domain_exceptions import (
    ConfigurationException,
    InvalidImageError,
    LLMException,
    OCRException,
    OpenRouterException,
    RCExtractionError,
    UnsupportedOCREngineError,
    UnsupportedStrategyError,
    ValidationException,
    VLMException,
)

__all__ = [
    "ConfigurationException",
    "InvalidImageError",
    "LLMException",
    "OCRException",
    "OpenRouterException",
    "RCExtractionError",
    "UnsupportedOCREngineError",
    "UnsupportedStrategyError",
    "ValidationException",
    "VLMException",
]
