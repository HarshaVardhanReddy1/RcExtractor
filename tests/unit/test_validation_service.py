"""Unit tests for the validation/normalisation service."""

from __future__ import annotations

import pytest

from app.application.services.validation_service import RCValidationService
from app.domain.exceptions.domain_exceptions import ValidationException
from tests.fixtures.sample_responses import SAMPLE_RC_RAW


@pytest.fixture
def validator() -> RCValidationService:
    return RCValidationService()


def test_full_payload_normalised(validator: RCValidationService) -> None:
    cert = validator.validate(SAMPLE_RC_RAW)

    assert cert.registration_number == "MH12AB1234"  # de-spaced + upper
    assert cert.engine_number == "D13A1234567"  # identifier normalised
    assert cert.registration_date == "2019-06-15"  # ISO normalised
    assert cert.insurance_validity == "2025-07-20"
    assert cert.confidence_score == 0.92


def test_null_tokens_become_none(validator: RCValidationService) -> None:
    cert = validator.validate(
        {"owner_name": "  N/A ", "vehicle_color": "", "fuel_type": "null"}
    )
    assert cert.owner_name is None
    assert cert.vehicle_color is None
    assert cert.fuel_type is None


def test_unparseable_date_is_preserved(validator: RCValidationService) -> None:
    cert = validator.validate({"tax_validity": "LTT"})
    assert cert.tax_validity == "LTT"


def test_confidence_clamped_and_falls_back_to_ocr(
    validator: RCValidationService,
) -> None:
    assert validator.validate({"confidence_score": 5}).confidence_score == 1.0
    assert validator.validate({"confidence_score": -1}).confidence_score == 0.0
    assert (
        validator.validate({}, ocr_confidence=0.7).confidence_score == 0.7
    )  # model omitted it


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("MH12AB1234", True),
        ("DL1CAB1234", True),
        ("21BH1234AA", True),
        ("HELLO", False),
        ("1234", False),
    ],
)
def test_registration_format_validation(
    validator: RCValidationService, value: str, expected: bool
) -> None:
    assert validator.is_valid_registration(value) is expected


def test_non_mapping_rejected(validator: RCValidationService) -> None:
    with pytest.raises(ValidationException):
        validator.validate("not a mapping")  # type: ignore[arg-type]


def test_extra_keys_ignored(validator: RCValidationService) -> None:
    cert = validator.validate({"registration_number": "MH12AB1234", "junk": "x"})
    assert cert.registration_number == "MH12AB1234"
    assert not hasattr(cert, "junk")
