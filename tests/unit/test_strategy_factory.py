"""Unit tests for the extraction strategy factory."""

from __future__ import annotations

from collections.abc import Iterator

import httpx
import pytest

from app.application.services.validation_service import RCValidationService
from app.application.strategies.ocr_llm_strategy import OCRLLMExtractionStrategy
from app.application.strategies.vlm_strategy import VLMExtractionStrategy
from app.core.constants.enums import ExtractionMode
from app.core.dependency_container.strategy_factory import StrategyFactory
from app.infrastructure.openrouter.client import OpenRouterClient
from tests.conftest import make_settings


@pytest.fixture
def http_client() -> Iterator[httpx.AsyncClient]:
    # No requests are issued here (only construction is exercised), so the
    # client never opens connections and needs no async teardown.
    client = httpx.AsyncClient()
    yield client


def _factory(mode: ExtractionMode, client: httpx.AsyncClient) -> StrategyFactory:
    settings = make_settings(extraction_mode=mode)
    return StrategyFactory(settings, OpenRouterClient(settings, client), RCValidationService())


def test_builds_vlm_strategy(http_client: httpx.AsyncClient) -> None:
    strategy = _factory(ExtractionMode.VLM, http_client).create()
    assert isinstance(strategy, VLMExtractionStrategy)
    assert strategy.mode is ExtractionMode.VLM


def test_builds_ocr_llm_strategy(http_client: httpx.AsyncClient) -> None:
    strategy = _factory(ExtractionMode.OCR_LLM, http_client).create()
    assert isinstance(strategy, OCRLLMExtractionStrategy)
    assert strategy.mode is ExtractionMode.OCR_LLM
