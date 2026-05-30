"""The OCR + LLM extraction strategy."""

from __future__ import annotations

import time
from collections.abc import Sequence

from app.core.constants.enums import ExtractionMode
from app.domain.entities.rc_certificate import RCCertificate
from app.domain.exceptions.domain_exceptions import OCRException
from app.domain.interfaces.extraction_strategy import RCExtractionStrategy
from app.domain.interfaces.llm_provider import LLMProvider
from app.domain.interfaces.ocr_provider import OCRProvider
from app.domain.interfaces.response_validator import ResponseValidator
from app.domain.models.image import RCImage
from app.domain.models.ocr import OCRResult
from app.infrastructure.logging.logging_config import get_logger

logger = get_logger(__name__)


class OCRLLMExtractionStrategy(RCExtractionStrategy):
    """Runs OCR over the images, merges the text, then asks the LLM for JSON."""

    def __init__(
        self,
        ocr_provider: OCRProvider,
        llm_provider: LLMProvider,
        validator: ResponseValidator,
    ) -> None:
        self._ocr = ocr_provider
        self._llm = llm_provider
        self._validator = validator

    @property
    def mode(self) -> ExtractionMode:
        return ExtractionMode.OCR_LLM

    async def warm_up(self) -> None:
        """Pre-initialise the OCR engine to avoid first-request latency."""
        await self._ocr.warm_up()

    async def extract(self, images: Sequence[RCImage]) -> RCCertificate:
        """Execute the OCR → merge → LLM → validate pipeline."""
        ocr_started = time.perf_counter()
        ocr_results = await self._ocr.extract_text(images)
        ocr_ms = _elapsed_ms(ocr_started)

        merged_text = self._merge(ocr_results)
        if not merged_text.strip():
            raise OCRException("OCR produced no usable text from the images.")

        mean_confidence = self._mean_confidence(ocr_results)

        llm_started = time.perf_counter()
        raw = await self._llm.generate_structured_output(merged_text)
        llm_ms = _elapsed_ms(llm_started)

        certificate = self._validator.validate(raw, ocr_confidence=mean_confidence)

        logger.info(
            "OCR_LLM extraction complete",
            extra={
                "strategy": self.mode.value,
                "ocr_engine": self._ocr.name,
                "ocr_duration_ms": ocr_ms,
                "llm_duration_ms": llm_ms,
                "ocr_mean_confidence": mean_confidence,
            },
        )
        return certificate

    @staticmethod
    def _merge(results: Sequence[OCRResult]) -> str:
        """Concatenate per-image OCR text with side headers."""
        blocks = [
            f"--- {result.side.value.upper()} SIDE ---\n{result.text}".strip()
            for result in results
            if result.text and result.text.strip()
        ]
        return "\n\n".join(blocks)

    @staticmethod
    def _mean_confidence(results: Sequence[OCRResult]) -> float:
        """Mean OCR confidence across images that produced text."""
        scored = [r.confidence for r in results if r.text and r.text.strip()]
        return round(sum(scored) / len(scored), 4) if scored else 0.0


def _elapsed_ms(started: float) -> float:
    """Milliseconds elapsed since ``started`` (a ``perf_counter`` value)."""
    return round((time.perf_counter() - started) * 1000, 2)
