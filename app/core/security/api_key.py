"""Framework-agnostic API-key verification helpers."""

from __future__ import annotations

import hmac

from app.core.config.settings import Settings


def api_key_required(settings: Settings) -> bool:
    """Return ``True`` when an API key is configured and must be enforced."""
    return bool(settings.api_key)


def is_valid_api_key(provided: str | None, settings: Settings) -> bool:
    """Constant-time comparison of a provided key against the configured one.

    Args:
        provided: The value supplied in the ``X-API-Key`` header.
        settings: Application settings carrying the expected key.

    Returns:
        ``True`` if authentication is disabled or the key matches.
    """

    if not api_key_required(settings):
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided, settings.api_key)
