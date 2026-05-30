"""Abstract contract for text-only large language models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    """Turns raw OCR text into a structured JSON object.

    The provider owns transport and JSON parsing only; it does not normalise or
    validate field values (that is the validation layer's responsibility).
    """

    @abstractmethod
    async def generate_structured_output(self, text: str) -> dict[str, Any]:
        """Produce a structured object from the supplied document text.

        Args:
            text: Merged OCR text from all RC images.

        Returns:
            The model's JSON response decoded into a dictionary.

        Raises:
            LLMException: If the model call fails or returns unparseable output.
        """
