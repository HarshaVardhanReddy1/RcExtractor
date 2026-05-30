"""Unit tests for the extraction strategies (with fake providers)."""

from __future__ import annotations

import pytest

from app.application.services.validation_service import RCValidationService
from app.application.strategies.ocr_llm_strategy import OCRLLMExtractionStrategy
from app.application.strategies.vlm_strategy import VLMExtractionStrategy
from app.core.constants.enums import ExtractionMode
from app.domain.exceptions.domain_exceptions import OCRException
from tests.conftest import FakeLLMProvider, FakeOCRProvider, FakeVLMProvider
from tests.fixtures.sample_responses import SAMPLE_RC_RAW


async def test_ocr_llm_strategy_happy_path(rc_images) -> None:
    strategy = OCRLLMExtractionStrategy(
        ocr_provider=FakeOCRProvider(),
        llm_provider=FakeLLMProvider(SAMPLE_RC_RAW),
        validator=RCValidationService(),
    )

    cert = await strategy.extract(rc_images)

    assert strategy.mode is ExtractionMode.OCR_LLM
    assert cert.registration_number == "MH12AB1234"
    assert cert.confidence_score == 0.92


async def test_ocr_llm_strategy_empty_text_raises(rc_images) -> None:
    strategy = OCRLLMExtractionStrategy(
        ocr_provider=FakeOCRProvider(text="   "),
        llm_provider=FakeLLMProvider(SAMPLE_RC_RAW),
        validator=RCValidationService(),
    )
    with pytest.raises(OCRException):
        await strategy.extract(rc_images)


async def test_vlm_strategy_happy_path(rc_images) -> None:
    strategy = VLMExtractionStrategy(
        vlm_provider=FakeVLMProvider(SAMPLE_RC_RAW),
        validator=RCValidationService(),
    )

    cert = await strategy.extract(rc_images)

    assert strategy.mode is ExtractionMode.VLM
    assert cert.owner_name == "RAVI KUMAR"
    assert cert.registration_date == "2019-06-15"
