"""Reusable sample payloads for tests."""

from __future__ import annotations

from typing import Any

#: A representative, fully-populated model response (pre-normalisation).
SAMPLE_RC_RAW: dict[str, Any] = {
    "registration_number": "mh 12 ab 1234",
    "owner_name": "RAVI KUMAR",
    "father_or_husband_name": "SURESH KUMAR",
    "vehicle_class": "LMV",
    "maker_model": "MARUTI SWIFT VDI",
    "fuel_type": "DIESEL",
    "engine_number": "d13a 1234567",
    "chassis_number": "ma3 1234567890",
    "registration_date": "15-06-2019",
    "manufacturing_year": "2019",
    "vehicle_color": "WHITE",
    "seating_capacity": "5",
    "address": "12 MG ROAD, PUNE",
    "fitness_validity": "14-06-2034",
    "tax_validity": "LTT",
    "insurance_validity": "20-07-2025",
    "issuing_authority": "RTO PUNE",
    "confidence_score": 0.92,
}


def openrouter_chat_response(content: str) -> dict[str, Any]:
    """Build an OpenRouter chat-completions response wrapping ``content``."""
    return {
        "id": "gen-test",
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
