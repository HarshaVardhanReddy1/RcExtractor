"""Unit tests for image upload validation."""

from __future__ import annotations

import pytest

from app.domain.exceptions.domain_exceptions import InvalidImageError
from app.domain.models.image import ImageSide
from app.infrastructure.storage.image_loader import ImageLoader
from tests.conftest import make_settings


@pytest.fixture
def loader() -> ImageLoader:
    return ImageLoader(make_settings(max_image_size_mb=1.0))


def test_builds_valid_image(loader: ImageLoader, png_bytes: bytes) -> None:
    image = loader.build(
        content=png_bytes,
        content_type="image/png",
        filename="front.png",
        side=ImageSide.FRONT,
    )
    assert image.side is ImageSide.FRONT
    assert image.content_type == "image/png"
    assert image.to_data_uri().startswith("data:image/png;base64,")


def test_rejects_empty(loader: ImageLoader) -> None:
    with pytest.raises(InvalidImageError):
        loader.build(
            content=b"", content_type="image/png", filename="x", side=ImageSide.FRONT
        )


def test_rejects_wrong_type(loader: ImageLoader, png_bytes: bytes) -> None:
    with pytest.raises(InvalidImageError):
        loader.build(
            content=png_bytes,
            content_type="application/pdf",
            filename="x.pdf",
            side=ImageSide.BACK,
        )


def test_rejects_too_large(loader: ImageLoader) -> None:
    big = b"\x89" * (2 * 1024 * 1024)  # 2 MB > 1 MB limit
    with pytest.raises(InvalidImageError):
        loader.build(
            content=big,
            content_type="image/png",
            filename="big.png",
            side=ImageSide.FRONT,
        )


def test_content_type_with_charset_is_normalised(
    loader: ImageLoader, png_bytes: bytes
) -> None:
    image = loader.build(
        content=png_bytes,
        content_type="image/png; charset=binary",
        filename="front.png",
        side=ImageSide.FRONT,
    )
    assert image.content_type == "image/png"
