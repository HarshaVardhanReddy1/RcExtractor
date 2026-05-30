"""Maps domain exceptions to HTTP responses.

Centralising this mapping keeps the routes free of try/except translation
logic and guarantees a consistent error envelope across the API.
"""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.context.request_context import get_request_id
from app.domain.exceptions.domain_exceptions import (
    ConfigurationException,
    InvalidImageError,
    LLMException,
    OCRException,
    OpenRouterException,
    RCExtractionError,
    ValidationException,
    VLMException,
)
from app.infrastructure.logging.logging_config import get_logger
from app.schemas.responses import ErrorResponse

logger = get_logger(__name__)

#: Maps each domain exception type to the HTTP status code it represents.
_STATUS_MAP: dict[type[RCExtractionError], int] = {
    InvalidImageError: status.HTTP_400_BAD_REQUEST,
    # 422 Unprocessable Content (the named constant was renamed across
    # Starlette versions; the numeric literal stays stable and warning-free).
    ValidationException: 422,
    ConfigurationException: status.HTTP_503_SERVICE_UNAVAILABLE,
    OCRException: status.HTTP_502_BAD_GATEWAY,
    LLMException: status.HTTP_502_BAD_GATEWAY,
    VLMException: status.HTTP_502_BAD_GATEWAY,
    OpenRouterException: status.HTTP_502_BAD_GATEWAY,
}


def _status_for(exc: RCExtractionError) -> int:
    """Resolve the most specific status code for ``exc``."""
    for exc_type, code in _STATUS_MAP.items():
        if isinstance(exc, exc_type):
            return code
    return status.HTTP_500_INTERNAL_SERVER_ERROR


def _error_payload(exc: RCExtractionError) -> dict:
    """Build a serialisable error envelope from a domain exception."""
    return ErrorResponse(
        request_id=get_request_id(),
        error_code=exc.code,
        message=exc.message,
        details=exc.details,
    ).model_dump(mode="json")


def register_exception_handlers(app: FastAPI) -> None:
    """Attach all exception handlers to ``app``."""

    @app.exception_handler(RCExtractionError)
    async def _handle_domain_error(
        _: Request, exc: RCExtractionError
    ) -> JSONResponse:
        code = _status_for(exc)
        log = logger.error if code >= 500 else logger.warning
        log(
            "Domain error",
            extra={"error_code": exc.code, "status_code": code},
        )
        return JSONResponse(status_code=code, content=_error_payload(exc))

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        payload = ErrorResponse(
            request_id=get_request_id(),
            error_code="request_validation_error",
            message="Request validation failed.",
            details=exc.errors(),
        ).model_dump(mode="json")
        return JSONResponse(status_code=422, content=payload)

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception")
        payload = ErrorResponse(
            request_id=get_request_id(),
            error_code="internal_error",
            message="An unexpected error occurred.",
        ).model_dump(mode="json")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=payload
        )
