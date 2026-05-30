"""FastAPI dependencies that expose container-managed services.

These adapters are the bridge between FastAPI's ``Depends`` mechanism and our
hand-rolled composition root, so request handlers receive ready-to-use
collaborators without knowing how they were built.
"""

from __future__ import annotations

from fastapi import Request

from app.application.use_cases.extract_rc_use_case import ExtractRCUseCase
from app.core.config.settings import Settings
from app.core.dependency_container.container import Container
from app.infrastructure.storage.image_loader import ImageLoader


def get_container(request: Request) -> Container:
    """Return the application container stored on ``app.state``."""
    return request.app.state.container


def get_settings(request: Request) -> Settings:
    """Return the active application settings."""
    return get_container(request).settings


def get_image_loader(request: Request) -> ImageLoader:
    """Return the shared image loader/validator."""
    return get_container(request).image_loader


def get_extract_use_case(request: Request) -> ExtractRCUseCase:
    """Return a fresh extraction use case bound to the active strategy."""
    return get_container(request).create_use_case()
