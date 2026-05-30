"""Template base class for OCR providers.

Common concerns — decoding bytes to an image array and keeping blocking
recognition off the event loop — live here so concrete engines implement only
the recognition step (Template Method pattern, DRY).
"""

from __future__ import annotations

import asyncio
import io
from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.domain.exceptions.domain_exceptions import OCRException
from app.domain.interfaces.ocr_provider import OCRProvider
from app.domain.models.image import RCImage
from app.domain.models.ocr import OCRResult
from app.infrastructure.logging.logging_config import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np

logger = get_logger(__name__)


class BaseOCRProvider(OCRProvider):
    """Provides decoding + threading; subclasses implement recognition."""

    async def extract_text(self, images: Sequence[RCImage]) -> list[OCRResult]:
        """Recognise text for each image, decoding and threading per item."""
        if not images:
            raise OCRException("No images supplied to OCR engine.")

        results: list[OCRResult] = []
        for image in images:
            text, confidence = await asyncio.to_thread(self._process_one, image)
            results.append(
                OCRResult(
                    side=image.side,
                    text=text,
                    confidence=confidence,
                    engine=self.name,
                )
            )
        return results

    def _process_one(self, image: RCImage) -> tuple[str, float]:
        """Decode a single image and run synchronous recognition on it."""
        array = self._decode(image)
        return self._recognize(array)

    def _decode(self, image: RCImage) -> "np.ndarray":
        """Decode raw image bytes into an RGB numpy array."""
        try:
            import numpy as np
            from PIL import Image
        except ImportError as exc:  # pragma: no cover - install guard
            raise OCRException(
                "Pillow/numpy are required for OCR but are not installed."
            ) from exc

        try:
            with Image.open(io.BytesIO(image.content)) as pil_image:
                return np.array(pil_image.convert("RGB"))
        except Exception as exc:  # noqa: BLE001 - normalise decode failures
            raise OCRException(
                f"Failed to decode {image.side.value} image.", details=str(exc)
            ) from exc

    @abstractmethod
    def _recognize(self, image: "np.ndarray") -> tuple[str, float]:
        """Run engine-specific recognition.

        Args:
            image: An RGB image as a numpy array.

        Returns:
            A ``(text, confidence)`` tuple where confidence is in ``[0, 1]``.
        """
