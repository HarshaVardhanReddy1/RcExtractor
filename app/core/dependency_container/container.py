"""Composition root / dependency-injection container.

This is the *only* place that constructs concrete implementations and wires them
together. Everything downstream depends on abstractions, so the wiring can
change here without rippling outward. The container owns the lifecycle of shared
resources (the HTTP client) and is created once per application instance.
"""

from __future__ import annotations

import time

import httpx

from app.application.services.validation_service import RCValidationService
from app.application.use_cases.extract_rc_use_case import ExtractRCUseCase
from app.core.config.settings import Settings
from app.core.dependency_container.strategy_factory import StrategyFactory
from app.domain.interfaces.extraction_strategy import RCExtractionStrategy
from app.domain.interfaces.response_validator import ResponseValidator
from app.infrastructure.logging.logging_config import get_logger
from app.infrastructure.openrouter.client import OpenRouterClient
from app.infrastructure.storage.image_loader import ImageLoader

logger = get_logger(__name__)


class Container:
    """Wires and owns the application's long-lived dependencies."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._validator: ResponseValidator = RCValidationService()
        self._image_loader = ImageLoader(settings)
        self._http_client: httpx.AsyncClient | None = None
        self._openrouter_client: OpenRouterClient | None = None
        self._strategy: RCExtractionStrategy | None = None

    async def startup(self) -> None:
        """Create shared resources and build the active strategy once."""
        self._http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(self._settings.request_timeout),
            limits=httpx.Limits(
                max_connections=self._settings.max_concurrent_requests * 2,
                max_keepalive_connections=self._settings.max_concurrent_requests,
            ),
        )
        self._openrouter_client = OpenRouterClient(self._settings, self._http_client)
        self._strategy = StrategyFactory(
            self._settings, self._openrouter_client, self._validator
        ).create()
        logger.info(
            "Container initialised",
            extra={
                "extraction_mode": self._settings.extraction_mode.value,
                "ocr_engine": self._settings.ocr_engine.value,
            },
        )

        if self._settings.ocr_warmup_on_startup:
            await self._warm_up()

    async def _warm_up(self) -> None:
        """Best-effort warm-up of the active strategy's heavy resources.

        A warm-up failure is logged but never aborts startup: the readiness
        probe and the first request will surface any underlying problem.
        """
        started = time.perf_counter()
        try:
            await self.strategy.warm_up()
        except Exception as exc:  # noqa: BLE001 - warm-up must not crash boot
            logger.warning(
                "Strategy warm-up failed; continuing",
                extra={"error": str(exc)},
            )
            return
        logger.info(
            "Strategy warm-up complete",
            extra={"warmup_ms": round((time.perf_counter() - started) * 1000, 2)},
        )

    async def shutdown(self) -> None:
        """Dispose of shared resources."""
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
        logger.info("Container shut down")

    # ------------------------------------------------------------------ #
    # Accessors used by the API layer
    # ------------------------------------------------------------------ #
    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def image_loader(self) -> ImageLoader:
        return self._image_loader

    @property
    def strategy(self) -> RCExtractionStrategy:
        """The active extraction strategy (built during startup)."""
        if self._strategy is None:
            raise RuntimeError("Container.startup() has not been called.")
        return self._strategy

    def create_use_case(self) -> ExtractRCUseCase:
        """Return a fresh, stateless use case bound to the active strategy."""
        return ExtractRCUseCase(self.strategy)

    def readiness_checks(self) -> dict[str, bool]:
        """Return per-dependency readiness booleans for the readiness probe."""
        return {
            "http_client": self._http_client is not None,
            "strategy_initialised": self._strategy is not None,
            "openrouter_api_key": bool(self._settings.openrouter_api_key),
        }
