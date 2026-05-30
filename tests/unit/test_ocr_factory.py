"""Unit tests for the OCR provider factory."""

from __future__ import annotations

import pytest

from app.core.constants.enums import OCREngine
from app.domain.exceptions.domain_exceptions import UnsupportedOCREngineError
from app.infrastructure.ocr.ocr_factory import OCRProviderFactory
from app.infrastructure.ocr.paddle_ocr_provider import PaddleOCRProvider
from app.infrastructure.ocr.tesseract_ocr_provider import TesseractOCRProvider


def test_creates_paddle_by_default() -> None:
    # Construction is lazy: the heavy engine is not imported here.
    provider = OCRProviderFactory.create(OCREngine.PADDLE)
    assert isinstance(provider, PaddleOCRProvider)
    assert provider.name == "paddleocr"


def test_creates_tesseract() -> None:
    provider = OCRProviderFactory.create(OCREngine.TESSERACT)
    assert isinstance(provider, TesseractOCRProvider)


def test_unregistered_engine_raises() -> None:
    with pytest.raises(UnsupportedOCREngineError):
        OCRProviderFactory.create(OCREngine.AZURE)
