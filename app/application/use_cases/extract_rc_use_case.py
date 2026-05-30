"""The application use case that drives an RC extraction request."""

from __future__ import annotations

import time
from collections.abc import Sequence

from app.core.context.request_context import get_request_id, new_request_id
from app.domain.interfaces.extraction_strategy import RCExtractionStrategy
from app.domain.models.image import RCImage
from app.infrastructure.logging.logging_config import get_logger
from app.schemas.rc import RCData
from app.schemas.responses import RCExtractionResponse

logger = get_logger(__name__)


class ExtractRCUseCase:
    """Coordinates a single extraction request end-to-end.

    It is deliberately ignorant of *which* strategy it holds; it only times the
    run, correlates it with the request id, and shapes the response envelope.
    """

    def __init__(self, strategy: RCExtractionStrategy) -> None:
        self._strategy = strategy

    async def execute(self, images: Sequence[RCImage]) -> RCExtractionResponse:
        """Run extraction and build the standardised response.

        Args:
            images: The RC images (front and back) to process.

        Returns:
            A populated :class:`RCExtractionResponse`.

        Raises:
            RCExtractionError: Propagated from the underlying strategy.
        """

        request_id = get_request_id() or new_request_id()
        started = time.perf_counter()

        logger.info(
            "Extraction started",
            extra={"strategy": self._strategy.mode.value, "image_count": len(images)},
        )

        certificate = await self._strategy.extract(images)
        processing_time = round(time.perf_counter() - started, 4)

        logger.info(
            "Extraction finished",
            extra={
                "strategy": self._strategy.mode.value,
                "processing_time_s": processing_time,
                "confidence_score": certificate.confidence_score,
            },
        )

        return RCExtractionResponse(
            request_id=request_id,
            strategy_used=self._strategy.mode,
            extraction_result=RCData.from_entity(certificate),
            processing_time=processing_time,
        )
