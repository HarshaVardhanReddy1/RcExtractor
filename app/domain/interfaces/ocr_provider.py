"""Abstract contract for OCR engines (Interface Segregation Principle)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from app.domain.models.image import RCImage
from app.domain.models.ocr import OCRResult


class OCRProvider(ABC):
    """Recognises text from images.

    Implementations must be safe to call concurrently and must offload any
    blocking/CPU-bound work off the event loop.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable identifier of the underlying engine (e.g. ``paddleocr``)."""

    @abstractmethod
    async def extract_text(self, images: Sequence[RCImage]) -> list[OCRResult]:
        """Recognise text for each supplied image.

        Args:
            images: Images to process, typically the front and back faces.

        Returns:
            One :class:`OCRResult` per input image, in the same order.

        Raises:
            OCRException: If recognition fails.
        """

    async def warm_up(self) -> None:
        """Pre-initialise heavy resources (models) ahead of the first request.

        Optional capability with a no-op default so lightweight engines need
        not implement it. Engines with expensive lazy initialisation (e.g.
        PaddleOCR loading models) should override this.
        """
        return None
