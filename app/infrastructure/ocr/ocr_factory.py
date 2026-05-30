"""Factory that resolves an :class:`OCRProvider` from configuration.

Adding a new engine is a two-line change here plus a new adapter class; calling
code never changes (Open/Closed Principle).
"""

from __future__ import annotations

from collections.abc import Callable

from app.core.constants.enums import OCREngine
from app.domain.exceptions.domain_exceptions import UnsupportedOCREngineError
from app.domain.interfaces.ocr_provider import OCRProvider
from app.infrastructure.ocr.paddle_ocr_provider import PaddleOCRProvider
from app.infrastructure.ocr.tesseract_ocr_provider import TesseractOCRProvider


class OCRProviderFactory:
    """Creates OCR providers based on the configured engine."""

    #: Registry mapping each engine to a zero-arg constructor.
    _registry: dict[OCREngine, Callable[[], OCRProvider]] = {
        OCREngine.PADDLE: PaddleOCRProvider,
        OCREngine.TESSERACT: TesseractOCRProvider,
    }

    @classmethod
    def create(cls, engine: OCREngine) -> OCRProvider:
        """Instantiate the provider registered for ``engine``.

        Raises:
            UnsupportedOCREngineError: If no provider is registered.
        """

        factory = cls._registry.get(engine)
        if factory is None:
            raise UnsupportedOCREngineError(
                f"No OCR provider registered for engine '{engine}'."
            )
        return factory()

    @classmethod
    def register(
        cls, engine: OCREngine, factory: Callable[[], OCRProvider]
    ) -> None:
        """Register or override a provider factory (used by tests/plugins)."""
        cls._registry[engine] = factory
