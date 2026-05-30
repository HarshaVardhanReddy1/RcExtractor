"""Abstract contract for an end-to-end RC extraction strategy.

This is the seam that makes the two pipelines interchangeable (Liskov
Substitution / Strategy Pattern). The API depends only on this abstraction.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from app.core.constants.enums import ExtractionMode
from app.domain.entities.rc_certificate import RCCertificate
from app.domain.models.image import RCImage


class RCExtractionStrategy(ABC):
    """Extracts structured data from RC images using a concrete pipeline."""

    @property
    @abstractmethod
    def mode(self) -> ExtractionMode:
        """The extraction mode this strategy implements (for observability)."""

    @abstractmethod
    async def extract(self, images: Sequence[RCImage]) -> RCCertificate:
        """Run the full extraction pipeline.

        Args:
            images: The RC images to process (front and back).

        Returns:
            A validated certificate entity.

        Raises:
            RCExtractionError: On any failure within the pipeline.
        """

    async def warm_up(self) -> None:
        """Pre-initialise expensive collaborators ahead of the first request.

        Optional capability with a no-op default; pipelines that own heavy
        resources (such as OCR models) should override this.
        """
        return None
