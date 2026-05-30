"""Enumerations used across the application for type-safe configuration.

Centralising these values keeps the factories (strategy selection, OCR engine
selection) closed for modification but open for extension: adding a new member
here plus a registration in the relevant factory is all that is required.
"""

from __future__ import annotations

from enum import StrEnum


class ExtractionMode(StrEnum):
    """Supported RC extraction pipelines.

    The active mode is selected purely through configuration; the public API
    contract is identical regardless of the chosen mode.
    """

    OCR_LLM = "OCR_LLM"
    VLM = "VLM"


class OCREngine(StrEnum):
    """OCR engines that can back the :class:`OCRProvider` abstraction.

    Only ``PADDLE`` and ``TESSERACT`` ship with concrete adapters today, but the
    abstraction is designed so cloud engines (Azure, Textract) can be added
    without touching calling code.
    """

    PADDLE = "PADDLE"
    TESSERACT = "TESSERACT"
    EASYOCR = "EASYOCR"
    AZURE = "AZURE"
    TEXTRACT = "TEXTRACT"


class LogLevel(StrEnum):
    """Standard logging levels, mirrored as strings for env configuration."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"
