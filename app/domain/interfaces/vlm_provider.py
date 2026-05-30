"""Abstract contract for vision-language models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from app.domain.models.image import RCImage


class VLMProvider(ABC):
    """Extracts a structured JSON object directly from images."""

    @abstractmethod
    async def extract_json(self, images: Sequence[RCImage]) -> dict[str, Any]:
        """Extract structured data from the supplied images.

        Args:
            images: The RC images to analyse (front and back).

        Returns:
            The model's JSON response decoded into a dictionary.

        Raises:
            VLMException: If the model call fails or returns unparseable output.
        """
