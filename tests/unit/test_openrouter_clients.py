"""Unit tests for the OpenRouter client and provider adapters (mocked HTTP)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from app.domain.exceptions.domain_exceptions import LLMException, VLMException
from app.infrastructure.openrouter.client import OpenRouterClient
from app.infrastructure.openrouter.llm_client import OpenRouterLLMProvider
from app.infrastructure.openrouter.vlm_client import OpenRouterVLMProvider
from tests.conftest import make_settings
from tests.fixtures.sample_responses import SAMPLE_RC_RAW, openrouter_chat_response

URL = "https://openrouter.ai/api/v1/chat/completions"


@pytest.fixture
async def http_client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as client:
        yield client


def _ok_response() -> httpx.Response:
    return httpx.Response(
        200, json=openrouter_chat_response(json.dumps(SAMPLE_RC_RAW))
    )


@respx.mock
async def test_llm_provider_success(http_client: httpx.AsyncClient) -> None:
    respx.post(URL).mock(return_value=_ok_response())
    settings = make_settings()
    provider = OpenRouterLLMProvider(
        OpenRouterClient(settings, http_client), settings.chat_model
    )

    result = await provider.generate_structured_output("REGN NO MH12AB1234")
    assert result["registration_number"] == "mh 12 ab 1234"


@respx.mock
async def test_client_retries_transient_errors(
    http_client: httpx.AsyncClient,
) -> None:
    route = respx.post(URL).mock(
        side_effect=[httpx.Response(503), _ok_response()]
    )
    settings = make_settings(max_retries=2, retry_backoff_seconds=0.0)
    provider = OpenRouterLLMProvider(
        OpenRouterClient(settings, http_client), settings.chat_model
    )

    result = await provider.generate_structured_output("text")
    assert result["owner_name"] == "RAVI KUMAR"
    assert route.call_count == 2


@respx.mock
async def test_llm_provider_raises_on_4xx(http_client: httpx.AsyncClient) -> None:
    respx.post(URL).mock(return_value=httpx.Response(400, json={"error": "bad"}))
    settings = make_settings(max_retries=0)
    provider = OpenRouterLLMProvider(
        OpenRouterClient(settings, http_client), settings.chat_model
    )

    with pytest.raises(LLMException):
        await provider.generate_structured_output("text")


@respx.mock
async def test_llm_provider_raises_on_bad_json(
    http_client: httpx.AsyncClient,
) -> None:
    respx.post(URL).mock(
        return_value=httpx.Response(
            200, json=openrouter_chat_response("totally not json")
        )
    )
    settings = make_settings()
    provider = OpenRouterLLMProvider(
        OpenRouterClient(settings, http_client), settings.chat_model
    )

    with pytest.raises(LLMException):
        await provider.generate_structured_output("text")


async def test_llm_provider_requires_api_key(
    http_client: httpx.AsyncClient,
) -> None:
    settings = make_settings(openrouter_api_key="")
    provider = OpenRouterLLMProvider(
        OpenRouterClient(settings, http_client), settings.chat_model
    )
    with pytest.raises(LLMException):
        await provider.generate_structured_output("text")


@respx.mock
async def test_vlm_provider_success(
    http_client: httpx.AsyncClient, rc_images
) -> None:
    respx.post(URL).mock(return_value=_ok_response())
    settings = make_settings()
    provider = OpenRouterVLMProvider(
        OpenRouterClient(settings, http_client), settings.vlm_model
    )

    result = await provider.extract_json(rc_images)
    assert result["maker_model"] == "MARUTI SWIFT VDI"


async def test_vlm_provider_requires_images(
    http_client: httpx.AsyncClient,
) -> None:
    settings = make_settings()
    provider = OpenRouterVLMProvider(
        OpenRouterClient(settings, http_client), settings.vlm_model
    )
    with pytest.raises(VLMException):
        await provider.extract_json([])
