"""Pydantic v2 schemas for RC extraction data.

These models define the public, strict JSON contract returned by the API. They
are the transport projection of the :class:`RCCertificate` domain entity.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.domain.entities.rc_certificate import RCCertificate


class RCData(BaseModel):
    """Structured fields extracted from a registration certificate.

    All textual fields are optional and default to ``None``; missing data is
    represented as ``null`` and is never inferred or fabricated.
    """

    model_config = ConfigDict(extra="ignore")

    registration_number: str | None = Field(
        default=None, description="Vehicle registration number, e.g. MH12AB1234."
    )
    owner_name: str | None = Field(default=None, description="Registered owner.")
    father_or_husband_name: str | None = Field(
        default=None, description="Owner's father or husband name."
    )
    vehicle_class: str | None = Field(default=None, description="Vehicle class.")
    maker_model: str | None = Field(
        default=None, description="Manufacturer and model."
    )
    fuel_type: str | None = Field(default=None, description="Fuel type.")
    engine_number: str | None = Field(default=None, description="Engine number.")
    chassis_number: str | None = Field(default=None, description="Chassis number.")
    registration_date: str | None = Field(
        default=None, description="Registration date (ISO 8601 when parseable)."
    )
    manufacturing_year: str | None = Field(
        default=None, description="Year/month of manufacture."
    )
    vehicle_color: str | None = Field(default=None, description="Vehicle colour.")
    seating_capacity: str | None = Field(
        default=None, description="Seating capacity."
    )
    address: str | None = Field(default=None, description="Owner address.")
    fitness_validity: str | None = Field(
        default=None, description="Fitness/registration validity date."
    )
    tax_validity: str | None = Field(default=None, description="Tax validity date.")
    insurance_validity: str | None = Field(
        default=None, description="Insurance validity date."
    )
    issuing_authority: str | None = Field(
        default=None, description="Issuing RTO/authority."
    )
    confidence_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Overall extraction confidence in the [0, 1] range.",
    )

    @classmethod
    def from_entity(cls, entity: RCCertificate) -> "RCData":
        """Build the transport model from a validated domain entity."""
        return cls.model_validate(entity.to_dict())
