"""Prompt templates for the direct VLM extraction pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.domain.models.image import RCImage
from app.prompts.rc_llm_prompt import _JSON_SCHEMA_HINT

PROMPT_VERSION = "rc-vlm-v1"

SYSTEM_PROMPT = (
    "You are a precise vision data-extraction engine for Indian Vehicle "
    "Registration Certificates (RC). You read the supplied images and return a "
    "single strict JSON object. You never invent, infer, or hallucinate values; "
    "you only transcribe what is clearly legible in the images."
)

_INSTRUCTIONS = """Read the attached RC images (front and back) and extract the fields.

STRICT RULES:
1. Respond with a SINGLE valid JSON object and nothing else. No markdown, no prose.
2. Use EXACTLY these keys, in this shape:
{schema}
3. If a field is not legible or not present, set it to null. Never guess.
4. Preserve values EXACTLY as printed; only trim surrounding whitespace.
5. "confidence_score" is YOUR confidence in the overall extraction, a number
   between 0.0 and 1.0. Lower it for blurry, partial, or ambiguous images.""".format(
    schema=_JSON_SCHEMA_HINT
)


def build_vlm_messages(images: Sequence[RCImage]) -> list[dict[str, Any]]:
    """Build multimodal chat messages embedding the RC images.

    Args:
        images: The RC images to send to the vision model.

    Returns:
        A list of chat messages with interleaved text and image parts.
    """

    content: list[dict[str, Any]] = [{"type": "text", "text": _INSTRUCTIONS}]
    for image in images:
        content.append(
            {
                "type": "text",
                "text": f"[{image.side.value.upper()} SIDE]",
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image.to_data_uri()},
            }
        )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
