"""Prompt templates for the OCR + LLM extraction pipeline."""

from __future__ import annotations

PROMPT_VERSION = "rc-llm-v1"

#: The exact field set the model must emit, documented inline to anchor output.
_JSON_SCHEMA_HINT = """{
  "registration_number": string|null,
  "owner_name": string|null,
  "father_or_husband_name": string|null,
  "vehicle_class": string|null,
  "maker_model": string|null,
  "fuel_type": string|null,
  "engine_number": string|null,
  "chassis_number": string|null,
  "registration_date": string|null,
  "manufacturing_year": string|null,
  "vehicle_color": string|null,
  "seating_capacity": string|null,
  "address": string|null,
  "fitness_validity": string|null,
  "tax_validity": string|null,
  "insurance_validity": string|null,
  "issuing_authority": string|null,
  "confidence_score": number
}"""

SYSTEM_PROMPT = (
    "You are a precise data-extraction engine for Indian Vehicle Registration "
    "Certificates (RC). You convert raw OCR text into a single strict JSON "
    "object. You never invent, infer, translate, or correct values. You only "
    "transcribe what is present in the supplied text."
)

_USER_TEMPLATE = """Extract the registration certificate fields from the OCR text below.

STRICT RULES:
1. Respond with a SINGLE valid JSON object and nothing else. No markdown, no prose.
2. Use EXACTLY these keys, in this shape:
{schema}
3. If a field is not present in the text, set it to null. Never guess.
4. Preserve values EXACTLY as written (do not reformat numbers or dates),
   except trim surrounding whitespace.
5. Do not merge unrelated lines; map each value to its correct field only.
6. "confidence_score" is YOUR confidence the extraction is correct, a number
   between 0.0 and 1.0. Lower it when the text is noisy or ambiguous.

OCR TEXT:
\"\"\"
{ocr_text}
\"\"\""""


def build_llm_messages(ocr_text: str) -> list[dict[str, str]]:
    """Build the chat messages for the LLM extraction call.

    Args:
        ocr_text: Merged OCR text from the RC images.

    Returns:
        A list of chat message dicts ready for the chat-completions API.
    """

    user_content = _USER_TEMPLATE.format(
        schema=_JSON_SCHEMA_HINT, ocr_text=ocr_text.strip()
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
