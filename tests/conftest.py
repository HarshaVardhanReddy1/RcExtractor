"""Shared pytest fixtures.

These fixtures build isolated :class:`Settings`, generate small in-memory PNG
images, and provide fake providers so tests never need GPUs, OCR binaries, or a
live OpenRouter key.
"""

from __future__ import annotations

import io
from collections.abc import Iterator, Sequence
from typing import Any

import pytest

from app.core.config.settings import Settings
from app.core.constants.enums import ExtractionMode, OCREngine
from app.domain.interfaces.llm_provider import LLMProvider
from app.domain.interfaces.ocr_provider import OCRProvider
from app.domain.interfaces.vlm_provider import VLMProvider
from app.domain.models.image import ImageSide, RCImage
from app.domain.models.ocr import OCRResult
from app.infrastructure.ocr.ocr_factory import OCRProviderFactory


def make_settings(**overrides: Any) -> Settings:
    """Build a Settings instance with test-friendly defaults.

    ``_env_file=None`` prevents a developer's local ``.env`` from leaking into
    test runs, keeping them deterministic.
    """

    defaults: dict[str, Any] = {
        "openrouter_api_key": "test-key",
        "extraction_mode": ExtractionMode.VLM,
        "ocr_engine": OCREngine.PADDLE,
        "request_timeout": 5.0,
        "max_retries": 2,
        "retry_backoff_seconds": 0.0,
        "json_logs": False,
        "api_key": "",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


@pytest.fixture
def settings() -> Settings:
    """Default VLM-mode settings for tests."""
    return make_settings()


def make_png(color: tuple[int, int, int] = (255, 255, 255)) -> bytes:
    """Return the bytes of a tiny solid-colour PNG."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def png_bytes() -> bytes:
    """Bytes of a valid 8x8 PNG image."""
    return make_png()


@pytest.fixture
def rc_images(png_bytes: bytes) -> list[RCImage]:
    """A front/back pair of valid RC images."""
    return [
        RCImage(content=png_bytes, content_type="image/png", side=ImageSide.FRONT),
        RCImage(content=png_bytes, content_type="image/png", side=ImageSide.BACK),
    ]


class FakeOCRProvider(OCRProvider):
    """OCR provider returning canned text, for strategy/integration tests."""

    def __init__(self, text: str = "REGN NO MH12AB1234\nOWNER RAVI KUMAR") -> None:
        self._text = text

    @property
    def name(self) -> str:
        return "fake-ocr"

    async def extract_text(self, images: Sequence[RCImage]) -> list[OCRResult]:
        return [
            OCRResult(side=img.side, text=self._text, confidence=0.8, engine=self.name)
            for img in images
        ]


class FakeLLMProvider(LLMProvider):
    """LLM provider returning a canned structured object."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    async def generate_structured_output(self, text: str) -> dict[str, Any]:
        return dict(self._payload)


class FakeVLMProvider(VLMProvider):
    """VLM provider returning a canned structured object."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    async def extract_json(self, images: Sequence[RCImage]) -> dict[str, Any]:
        return dict(self._payload)


@pytest.fixture
def fake_ocr_engine() -> Iterator[OCREngine]:
    """Register a fake OCR provider and yield its engine, restoring afterwards.

    Lets OCR_LLM integration tests run without a real OCR backend.
    """

    engine = OCREngine.PADDLE
    original = OCRProviderFactory._registry.get(engine)
    OCRProviderFactory.register(engine, FakeOCRProvider)
    try:
        yield engine
    finally:
        if original is not None:
            OCRProviderFactory.register(engine, original)
