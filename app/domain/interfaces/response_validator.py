"""Abstract contract for the validation/normalisation layer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from app.domain.entities.rc_certificate import RCCertificate


class ResponseValidator(ABC):
    """Validates and normalises raw model output into a domain entity.

    Responsibilities include date normalisation, registration-number
    validation, field cleanup, and confidence calculation.
    """

    @abstractmethod
    def validate(
        self,
        raw: Mapping[str, Any],
        *,
        ocr_confidence: float | None = None,
    ) -> RCCertificate:
        """Convert a raw model mapping into a validated :class:`RCCertificate`.

        Args:
            raw: The decoded JSON object returned by an LLM/VLM provider.
            ocr_confidence: Optional OCR confidence used as a prior when the
                model does not supply a confidence score.

        Returns:
            A validated, normalised certificate entity.

        Raises:
            ValidationException: If the payload cannot be coerced into a valid
                certificate.
        """
