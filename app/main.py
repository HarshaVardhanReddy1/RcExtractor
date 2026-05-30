"""Application entrypoint and FastAPI app factory.

Run locally with::

    uvicorn app.main:app --reload

The :func:`create_app` factory keeps construction explicit and testable; the
module-level ``app`` is the ASGI target used by uvicorn/Gunicorn.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.middleware.exception_handlers import register_exception_handlers
from app.api.middleware.request_context import RequestContextMiddleware
from app.api.router import api_v1_router
from app.api.routes import health_routes
from app.core.config.settings import Settings, get_settings
from app.core.dependency_container.container import Container
from app.infrastructure.logging.logging_config import configure_logging, get_logger

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application.

    Args:
        settings: Optional settings override (useful for tests).

    Returns:
        A fully wired :class:`FastAPI` instance.
    """

    settings = settings or get_settings()
    configure_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Manage the dependency container's lifecycle."""
        container = Container(settings)
        await container.startup()
        app.state.container = container
        try:
            yield
        finally:
            await container.shutdown()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Extracts structured data from Indian Vehicle Registration "
            "Certificates using interchangeable OCR+LLM and VLM pipelines."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    app.include_router(health_routes.router)
    app.include_router(api_v1_router, prefix=settings.api_v1_prefix)

    logger.info(
        "Application created",
        extra={
            "version": settings.app_version,
            "extraction_mode": settings.extraction_mode.value,
        },
    )
    return app


app = create_app()
