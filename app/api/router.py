"""Aggregates the versioned API routers."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.routes import rc_routes

#: Router carrying all ``/api/v1`` endpoints. The prefix is applied by the app
#: factory so the version lives in one place.
api_v1_router = APIRouter()
api_v1_router.include_router(rc_routes.router)
