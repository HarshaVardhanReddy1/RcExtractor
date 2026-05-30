"""Validation and normalisation of raw model output.

This is the single place where messy model output is coerced into a clean,
trustworthy :class:`RCCertificate`. It never invents data: unparseable values
are preserved as-is, and absent values stay ``None``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import fields
from datetime import datetime
from typing import Any

from app.domain.entities.rc_certificate import RCCertificate
from app.domain.exceptions.domain_exceptions import ValidationException
from app.domain.interfaces.response_validator import ResponseValidator
from app.infrastructure.logging.logging_config import get_logger

logger = get_logger(__name__)

#: Tokens that models emit to mean "no value"; treated as ``None``.
_NULL_TOKENS = {"", "null", "none", "n/a", "na", "-", "not available", "not found"}

#: Fields that should be upper-cased and stripped of internal spaces.
_IDENTIFIER_FIELDS = ("engine_number", "chassis_number")

#: Fields parsed as dates and normalised to ISO 8601 when possible.
_DATE_FIELDS = (
    "registration_date",
    "fitness_validity",
    "tax_validity",
    "insurance_validity",
)

#: Date input formats tried in order during normalisation.
_DATE_FORMATS = (
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d.%m.%Y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%b-%Y",
    "%d %b %Y",
    "%d-%B-%Y",
    "%d %B %Y",
)

#: Indian registration number patterns (standard state series + BH series).
_REG_PATTERNS = (
    re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}$"),
    re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$"),
)


class RCValidationService(ResponseValidator):
    """Concrete validator/normaliser for extracted RC data."""

    #: Valid entity attribute names (excludes the PII constant).
    _VALID_FIELDS = frozenset(
        f.name for f in fields(RCCertificate) if f.name != "PII_FIELDS"
    )

    def validate(
        self,
        raw: Mapping[str, Any],
        *,
        ocr_confidence: float | None = None,
    ) -> RCCertificate:
        """Normalise ``raw`` into a validated :class:`RCCertificate`."""
        if not isinstance(raw, Mapping):
            raise ValidationException("Extraction result is not an object.")

        normalised: dict[str, Any] = {}
        for key in self._VALID_FIELDS:
            if key == "confidence_score":
                continue
            normalised[key] = self._clean_str(raw.get(key))

        for field_name in _IDENTIFIER_FIELDS:
            normalised[field_name] = self._normalise_identifier(normalised[field_name])

        normalised["registration_number"] = self._normalise_registration(
            normalised["registration_number"]
        )

        for field_name in _DATE_FIELDS:
            normalised[field_name] = self._normalise_date(normalised[field_name])

        normalised["confidence_score"] = self._resolve_confidence(
            raw.get("confidence_score"), ocr_confidence
        )

        try:
            return RCCertificate(**normalised)
        except TypeError as exc:  # pragma: no cover - guarded by _VALID_FIELDS
            raise ValidationException(
                "Failed to construct certificate entity.", details=str(exc)
            ) from exc

    # ------------------------------------------------------------------ #
    # Field helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _clean_str(value: Any) -> str | None:
        """Trim strings and convert null-like tokens to ``None``."""
        if value is None:
            return None
        text = str(value).strip()
        if text.lower() in _NULL_TOKENS:
            return None
        return text

    @staticmethod
    def _normalise_identifier(value: str | None) -> str | None:
        """Upper-case identifiers and remove internal whitespace."""
        if value is None:
            return None
        return re.sub(r"\s+", "", value).upper()

    @classmethod
    def _normalise_registration(cls, value: str | None) -> str | None:
        """Upper-case and de-space a registration number; log if malformed."""
        if value is None:
            return None
        compact = re.sub(r"[\s-]+", "", value).upper()
        if not cls.is_valid_registration(compact):
            logger.warning(
                "Registration number failed format validation",
                extra={"valid": False},
            )
        return compact

    @staticmethod
    def is_valid_registration(value: str) -> bool:
        """Return ``True`` if ``value`` matches a known Indian RC format."""
        return any(pattern.match(value) for pattern in _REG_PATTERNS)

    @staticmethod
    def _normalise_date(value: str | None) -> str | None:
        """Return an ISO date string when parseable; otherwise the original."""
        if value is None:
            return None
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(value, fmt).date().isoformat()
            except ValueError:
                continue
        return value

    @staticmethod
    def _resolve_confidence(
        raw_value: Any, ocr_confidence: float | None
    ) -> float:
        """Clamp the model confidence, falling back to OCR confidence."""
        candidate: float | None = None
        if raw_value is not None:
            try:
                candidate = float(raw_value)
            except (TypeError, ValueError):
                candidate = None

        if candidate is None:
            candidate = ocr_confidence if ocr_confidence is not None else 0.0

        return round(max(0.0, min(1.0, candidate)), 4)
