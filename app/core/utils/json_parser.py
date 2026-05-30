"""Robust JSON extraction from LLM/VLM completions.

Language models frequently wrap JSON in markdown fences or add a short preamble
even when instructed not to. This module isolates the parsing/repair concern so
provider adapters stay focused on transport.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def parse_model_json(raw: str) -> dict[str, Any]:
    """Parse a model response into a JSON object.

    The function tries, in order:

    1. A direct :func:`json.loads`.
    2. The content of the first fenced code block.
    3. The substring spanning the first ``{`` to the last ``}``.

    Args:
        raw: The raw textual content returned by the model.

    Returns:
        The decoded JSON object as a dictionary.

    Raises:
        ValueError: If no valid JSON object can be recovered.
    """

    if raw is None:
        raise ValueError("Model returned no content to parse.")

    text = raw.strip()
    if not text:
        raise ValueError("Model returned empty content.")

    for candidate in _candidate_payloads(text):
        try:
            decoded = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict):
            return decoded
        raise ValueError("Model returned JSON that is not an object.")

    raise ValueError("Could not locate a valid JSON object in model output.")


def _candidate_payloads(text: str) -> list[str]:
    """Yield progressively more permissive JSON candidate strings."""
    candidates: list[str] = [text]

    fenced = _FENCE_RE.search(text)
    if fenced:
        candidates.append(fenced.group(1).strip())

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start : end + 1])

    return candidates
