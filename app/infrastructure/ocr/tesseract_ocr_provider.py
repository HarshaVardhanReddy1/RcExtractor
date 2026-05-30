"""Tesseract implementation of :class:`OCRProvider` (lightweight fallback)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.domain.exceptions.domain_exceptions import OCRException
from app.infrastructure.logging.logging_config import get_logger
from app.infrastructure.ocr.base import BaseOCRProvider

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np

logger = get_logger(__name__)


class TesseractOCRProvider(BaseOCRProvider):
    """Recognises text using Tesseract via ``pytesseract``."""

    def __init__(self, lang: str = "eng") -> None:
        self._lang = lang

    @property
    def name(self) -> str:
        return "tesseract"

    def _recognize(self, image: "np.ndarray") -> tuple[str, float]:
        """Run Tesseract, returning recognised text and mean word confidence."""
        try:
            import pytesseract
            from pytesseract import Output
        except ImportError as exc:  # pragma: no cover - install guard
            raise OCRException(
                "pytesseract is not installed. Install 'pytesseract' and the "
                "Tesseract binary, or choose a different OCR_ENGINE."
            ) from exc

        try:
            data = pytesseract.image_to_data(
                image, lang=self._lang, output_type=Output.DICT
            )
        except Exception as exc:  # noqa: BLE001 - normalise engine failures
            raise OCRException(
                "Tesseract recognition failed.", details=str(exc)
            ) from exc

        words = [w for w in data.get("text", []) if w and w.strip()]
        confidences = [
            float(c)
            for c in data.get("conf", [])
            if _is_number(c) and float(c) >= 0
        ]
        text = " ".join(words)
        confidence = (sum(confidences) / len(confidences) / 100.0) if confidences else 0.0
        return text, round(confidence, 4)


def _is_number(value: object) -> bool:
    """Return ``True`` when ``value`` can be parsed as a float."""
    try:
        float(value)  # type: ignore[arg-type]
        return True
    except (TypeError, ValueError):
        return False
