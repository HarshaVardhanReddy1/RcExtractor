"""The direct VLM extraction strategy."""

from __future__ import annotations

import time
from collections.abc import Sequence

from app.core.constants.enums import ExtractionMode
from app.domain.entities.rc_certificate import RCCertificate
from app.domain.interfaces.extraction_strategy import RCExtractionStrategy
from app.domain.interfaces.response_validator import ResponseValidator
from app.domain.interfaces.vlm_provider import VLMProvider
from app.domain.models.image import RCImage
from app.infrastructure.logging.logging_config import get_logger

logger = get_logger(__name__)


class VLMExtractionStrategy(RCExtractionStrategy):
    """Sends the images straight to a vision model and validates the result."""

    def __init__(
        self,
        vlm_provider: VLMProvider,
        validator: ResponseValidator,
    ) -> None:
        self._vlm = vlm_provider
        self._validator = validator

    @property
    def mode(self) -> ExtractionMode:
        return ExtractionMode.VLM

    async def extract(self, images: Sequence[RCImage]) -> RCCertificate:
        """Execute the VLM → validate pipeline."""
        vlm_started = time.perf_counter()
        raw = await self._vlm.extract_json(images)
        vlm_ms = round((time.perf_counter() - vlm_started) * 1000, 2)

        certificate = self._validator.validate(raw)

        logger.info(
            "VLM extraction complete",
            extra={"strategy": self.mode.value, "vlm_duration_ms": vlm_ms},
        )
        return certificate
