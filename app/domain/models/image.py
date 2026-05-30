"""The :class:`RCImage` value object shared by every extraction pipeline.

Both the OCR engines and the vision-language models consume images, but they
need them in different shapes (raw bytes vs. a base64 data URI). Encapsulating
those representations here means provider adapters never duplicate encoding
logic.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import StrEnum


class ImageSide(StrEnum):
    """Which face of the registration certificate an image represents."""

    FRONT = "front"
    BACK = "back"


@dataclass(frozen=True, slots=True)
class RCImage:
    """An immutable in-memory representation of an uploaded RC image.

    Attributes:
        content: Raw image bytes.
        content_type: MIME type, e.g. ``image/jpeg``.
        side: Which face of the certificate this image shows.
        filename: Original upload filename (diagnostics only).
    """

    content: bytes
    content_type: str
    side: ImageSide
    filename: str | None = None

    @property
    def size_bytes(self) -> int:
        """Size of the image payload in bytes."""
        return len(self.content)

    def to_base64(self) -> str:
        """Return the raw image encoded as a base64 string."""
        return base64.b64encode(self.content).decode("ascii")

    def to_data_uri(self) -> str:
        """Return an ``data:`` URI suitable for multimodal chat messages."""
        return f"data:{self.content_type};base64,{self.to_base64()}"
