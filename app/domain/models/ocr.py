"""Domain models describing OCR output.

Kept deliberately small and free of framework dependencies so they can flow
through the application layer unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.domain.models.image import ImageSide


@dataclass(frozen=True, slots=True)
class OCRResult:
    """Text recognised from a single image.

    Attributes:
        side: The certificate face the text was read from.
        text: The concatenated recognised text.
        confidence: Mean recogniser confidence in the ``[0, 1]`` range.
        engine: Identifier of the engine that produced the result.
    """

    side: ImageSide
    text: str
    confidence: float
    engine: str
