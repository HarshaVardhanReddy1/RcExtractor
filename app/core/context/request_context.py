"""Request-scoped context propagation via :mod:`contextvars`.

This lets any layer (logging, services) read the current ``request_id`` without
it being threaded through every function signature, while remaining safe under
``asyncio`` concurrency because each task gets its own context copy.
"""

from __future__ import annotations

import uuid
from contextvars import ContextVar

_request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)


def new_request_id() -> str:
    """Generate a fresh, URL-safe request identifier."""
    return uuid.uuid4().hex


def set_request_id(request_id: str) -> None:
    """Bind ``request_id`` to the current execution context."""
    _request_id_ctx.set(request_id)


def get_request_id() -> str | None:
    """Return the request id bound to the current context, if any."""
    return _request_id_ctx.get()
