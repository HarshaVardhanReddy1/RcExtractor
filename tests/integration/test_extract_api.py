"""End-to-end API tests driving the real FastAPI app (mocked OpenRouter)."""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.core.constants.enums import ExtractionMode, OCREngine
from app.main import create_app
from tests.conftest import make_settings
from tests.fixtures.sample_responses import SAMPLE_RC_RAW, openrouter_chat_response

URL = "https://openrouter.ai/api/v1/chat/completions"


def _files(png_bytes: bytes) -> dict:
    return {
        "front_image": ("front.png", png_bytes, "image/png"),
        "back_image": ("back.png", png_bytes, "image/png"),
    }


def _client(**overrides) -> TestClient:
    return TestClient(create_app(make_settings(**overrides)))


def _mock_ok() -> None:
    respx.post(URL).mock(
        return_value=httpx.Response(
            200, json=openrouter_chat_response(json.dumps(SAMPLE_RC_RAW))
        )
    )


@respx.mock
def test_extract_vlm_end_to_end(png_bytes: bytes) -> None:
    _mock_ok()
    with _client(extraction_mode=ExtractionMode.VLM) as client:
        response = client.post("/api/v1/rc/extract", files=_files(png_bytes))

    assert response.status_code == 200
    body = response.json()
    assert body["strategy_used"] == "VLM"
    assert body["extraction_result"]["registration_number"] == "MH12AB1234"
    assert body["processing_time"] >= 0
    assert "X-Request-ID" in response.headers
    assert body["request_id"]


@respx.mock
def test_extract_ocr_llm_end_to_end(
    png_bytes: bytes, fake_ocr_engine: OCREngine
) -> None:
    _mock_ok()
    with _client(
        extraction_mode=ExtractionMode.OCR_LLM, ocr_engine=fake_ocr_engine
    ) as client:
        response = client.post("/api/v1/rc/extract", files=_files(png_bytes))

    assert response.status_code == 200
    assert response.json()["strategy_used"] == "OCR_LLM"


def test_rejects_invalid_image_type(png_bytes: bytes) -> None:
    with _client(extraction_mode=ExtractionMode.VLM) as client:
        response = client.post(
            "/api/v1/rc/extract",
            files={
                "front_image": ("f.pdf", png_bytes, "application/pdf"),
                "back_image": ("b.png", png_bytes, "image/png"),
            },
        )
    assert response.status_code == 400
    assert response.json()["error_code"] == "invalid_image"


def test_requires_api_key_when_configured(png_bytes: bytes) -> None:
    with _client(extraction_mode=ExtractionMode.VLM, api_key="secret") as client:
        response = client.post("/api/v1/rc/extract", files=_files(png_bytes))
    assert response.status_code == 401


@respx.mock
def test_accepts_valid_api_key(png_bytes: bytes) -> None:
    _mock_ok()
    with _client(extraction_mode=ExtractionMode.VLM, api_key="secret") as client:
        response = client.post(
            "/api/v1/rc/extract",
            files=_files(png_bytes),
            headers={"X-API-Key": "secret"},
        )
    assert response.status_code == 200


def test_health_and_readiness(png_bytes: bytes) -> None:
    with _client(extraction_mode=ExtractionMode.VLM) as client:
        health = client.get("/health")
        ready = client.get("/ready")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert ready.status_code == 200  # api key configured -> ready
    assert ready.json()["strategy"] == "VLM"
