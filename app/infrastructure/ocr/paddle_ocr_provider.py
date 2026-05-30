"""PaddleOCR implementation of :class:`OCRProvider` (the default engine).

Targets the PaddleOCR 3.x API (``predict`` returning ``OCRResult`` objects).
MKL-DNN is disabled by default because some PaddlePaddle 3.x CPU builds raise
``ConvertPirAttribute2RuntimeAttribute`` errors in the oneDNN execution path.
"""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING, Any

from app.domain.exceptions.domain_exceptions import OCRException
from app.infrastructure.logging.logging_config import get_logger
from app.infrastructure.ocr.base import BaseOCRProvider

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np

logger = get_logger(__name__)


class PaddleOCRProvider(BaseOCRProvider):
    """Recognises text using PaddleOCR 3.x.

    The (expensive) engine is constructed lazily on first use and cached, and
    its construction is guarded by a lock because PaddleOCR is not safe to
    initialise from multiple threads simultaneously.
    """

    def __init__(
        self,
        lang: str = "en",
        use_textline_orientation: bool = False,
        enable_mkldnn: bool = False,
    ) -> None:
        self._lang = lang
        self._use_textline_orientation = use_textline_orientation
        self._enable_mkldnn = enable_mkldnn
        self._engine: Any | None = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "paddleocr"

    async def warm_up(self) -> None:
        """Build the engine and run one dummy inference off the event loop.

        Loading the detection/recognition models and initialising the predict
        pipeline is the bulk of the first-request latency; doing it here moves
        that cost to startup.
        """
        await asyncio.to_thread(self._warm_up_sync)

    def _warm_up_sync(self) -> None:
        """Synchronous warm-up: load models, then prime the predict pipeline."""
        import numpy as np

        engine = self._get_engine()
        dummy = np.full((32, 32, 3), 255, dtype=np.uint8)
        engine.predict(dummy)
        logger.info("PaddleOCR engine warmed up", extra={"engine": self.name})

    def _get_engine(self) -> Any:
        """Lazily build and cache the PaddleOCR engine."""
        if self._engine is not None:
            return self._engine

        with self._lock:
            if self._engine is None:
                try:
                    from paddleocr import PaddleOCR
                except ImportError as exc:  # pragma: no cover - install guard
                    raise OCRException(
                        "PaddleOCR is not installed. Install 'paddleocr' and "
                        "'paddlepaddle', or set OCR_ENGINE=TESSERACT."
                    ) from exc
                self._engine = PaddleOCR(
                    lang=self._lang,
                    use_textline_orientation=self._use_textline_orientation,
                    enable_mkldnn=self._enable_mkldnn,
                )
        return self._engine

    def _recognize(self, image: "np.ndarray") -> tuple[str, float]:
        """Run PaddleOCR and flatten the result into text + mean confidence."""
        engine = self._get_engine()
        try:
            raw = engine.predict(image)
        except Exception as exc:  # noqa: BLE001 - normalise engine failures
            raise OCRException("PaddleOCR recognition failed.", details=str(exc)) from exc

        return _flatten_paddle_result(raw)


def _flatten_paddle_result(raw: Any) -> tuple[str, float]:
    """Convert PaddleOCR 3.x output into ``(text, confidence)``.

    ``predict`` returns a list of ``OCRResult`` mappings (one per input image),
    each exposing ``rec_texts`` (recognised strings) and ``rec_scores`` (their
    confidences). Parsing stays defensive against shape changes.
    """

    if not raw:
        return "", 0.0

    lines: list[str] = []
    scores: list[float] = []

    for item in raw:
        rec_texts = item.get("rec_texts") if hasattr(item, "get") else None
        rec_scores = item.get("rec_scores") if hasattr(item, "get") else None

        for text in rec_texts or []:
            if text and str(text).strip():
                lines.append(str(text))
        for score in rec_scores or []:
            try:
                scores.append(float(score))
            except (TypeError, ValueError):
                continue

    text_out = "\n".join(lines)
    confidence = sum(scores) / len(scores) if scores else 0.0
    return text_out, round(confidence, 4)
