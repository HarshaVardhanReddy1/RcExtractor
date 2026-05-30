"""Validation and construction of :class:`RCImage` value objects.

Kept free of FastAPI types so it can be unit-tested in isolation; the API layer
reads the upload bytes and delegates validation here.
"""

from __future__ import annotations

from app.core.config.settings import Settings
from app.domain.exceptions.domain_exceptions import InvalidImageError
from app.domain.models.image import ImageSide, RCImage


class ImageLoader:
    """Validates raw upload data and builds :class:`RCImage` instances."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def build(
        self,
        *,
        content: bytes,
        content_type: str | None,
        filename: str | None,
        side: ImageSide,
    ) -> RCImage:
        """Validate upload data and return an :class:`RCImage`.

        Args:
            content: Raw uploaded bytes.
            content_type: Declared MIME type of the upload.
            filename: Original filename (diagnostics only).
            side: Which certificate face this image represents.

        Returns:
            A validated :class:`RCImage`.

        Raises:
            InvalidImageError: If the file is empty, too large, or not an
                accepted image type.
        """

        if not content:
            raise InvalidImageError(f"The {side.value} image is empty.")

        if len(content) > self._settings.max_image_size_bytes:
            raise InvalidImageError(
                f"The {side.value} image exceeds the "
                f"{self._settings.max_image_size_mb} MB limit."
            )

        normalized_type = (content_type or "").split(";")[0].strip().lower()
        if normalized_type not in self._settings.allowed_image_types:
            raise InvalidImageError(
                f"Unsupported {side.value} image type '{content_type}'. "
                f"Allowed: {', '.join(self._settings.allowed_image_types)}."
            )

        return RCImage(
            content=content,
            content_type=normalized_type,
            side=side,
            filename=filename,
        )
