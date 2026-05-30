"""API response envelopes shared across endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from app.core.constants.enums import ExtractionMode
from app.schemas.rc import RCData


def _utcnow() -> datetime:
    """Timezone-aware UTC ``now`` used as a default factory."""
    return datetime.now(timezone.utc)


class RCExtractionResponse(BaseModel):
    """Standardised successful response for the extraction endpoint."""

    request_id: str = Field(description="Correlates logs and responses.")
    strategy_used: ExtractionMode = Field(description="Pipeline that ran.")
    extraction_result: RCData = Field(description="Extracted certificate data.")
    processing_time: float = Field(
        description="End-to-end processing time in seconds."
    )
    timestamp: datetime = Field(default_factory=_utcnow)


class ErrorResponse(BaseModel):
    """Standardised error payload for failed requests."""

    request_id: str | None = Field(default=None)
    error_code: str = Field(description="Stable machine-readable error code.")
    message: str = Field(description="Human-readable error message.")
    details: Any | None = Field(default=None)
    timestamp: datetime = Field(default_factory=_utcnow)


class HealthResponse(BaseModel):
    """Liveness response."""

    status: str = Field(default="ok")
    service: str
    version: str


class ReadinessResponse(BaseModel):
    """Readiness response with per-dependency checks."""

    status: str = Field(description="``ready`` or ``not_ready``.")
    strategy: ExtractionMode
    checks: dict[str, bool] = Field(default_factory=dict)
