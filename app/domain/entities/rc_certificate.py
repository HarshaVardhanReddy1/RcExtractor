"""The :class:`RCCertificate` domain entity.

This is the canonical, persistence-agnostic representation of an extracted
registration certificate. The Pydantic schema in ``app.schemas`` is the
transport/validation projection of this concept; the entity itself is a plain
dataclass so the domain never depends on a serialization framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any


@dataclass(slots=True)
class RCCertificate:
    """Structured data extracted from a vehicle registration certificate.

    Every textual field is optional because a given certificate (or a poor
    quality scan) may not expose all of them. Missing values are represented as
    ``None`` rather than guessed.
    """

    registration_number: str | None = None
    owner_name: str | None = None
    father_or_husband_name: str | None = None
    vehicle_class: str | None = None
    maker_model: str | None = None
    fuel_type: str | None = None
    engine_number: str | None = None
    chassis_number: str | None = None
    registration_date: str | None = None
    manufacturing_year: str | None = None
    vehicle_color: str | None = None
    seating_capacity: str | None = None
    address: str | None = None
    fitness_validity: str | None = None
    tax_validity: str | None = None
    insurance_validity: str | None = None
    issuing_authority: str | None = None
    confidence_score: float = 0.0

    #: Field names that contain personally identifiable information and must
    #: never be written to logs.
    PII_FIELDS: tuple[str, ...] = field(
        default=(
            "owner_name",
            "father_or_husband_name",
            "address",
            "engine_number",
            "chassis_number",
        ),
        repr=False,
        compare=False,
    )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict of the data fields (excludes class constants)."""
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name != "PII_FIELDS"
        }
