"""Liveness and readiness probes for orchestrators (Docker/K8s)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies.container import get_container
from app.core.dependency_container.container import Container
from app.schemas.responses import HealthResponse, ReadinessResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health(
    container: Container = Depends(get_container),
) -> HealthResponse:
    """Return ``ok`` if the process is running and able to serve requests."""
    settings = container.settings
    return HealthResponse(service=settings.app_name, version=settings.app_version)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness probe",
)
async def ready(
    response: Response,
    container: Container = Depends(get_container),
) -> ReadinessResponse:
    """Report whether all dependencies required to serve traffic are present."""
    checks = container.readiness_checks()
    is_ready = all(checks.values())
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        strategy=container.settings.extraction_mode,
        checks=checks,
    )
