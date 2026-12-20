"""Target schemas for document extraction, one per document kind.

Defined as Pydantic models so the same definition produces the JSON schema
shown to the model, the validation applied to its reply, and the typed object
the rest of the system reads. Every field is optional: a document that does
not state something must extract as null, never as a guess.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.enums import DocumentKind

SCHEMA_VERSION = "1"


class FieldEvidence(BaseModel):
    """Where one extracted value came from."""

    model_config = ConfigDict(extra="ignore")

    page: int | None = Field(default=None, description="1-based page number.")
    quote: str | None = Field(default=None, max_length=400, description="Verbatim supporting text.")
    confidence: float | None = Field(
        default=None, ge=0.0, le=1.0, description="0 to 1, how clearly stated."
    )


class _Base(BaseModel):
    """Shared behaviour for every extraction schema."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    @field_validator("*", mode="before")
    @classmethod
    def _empty_to_none(cls, value: Any) -> Any:
        """Models return '', 'N/A' or 'not mentioned' instead of null."""
        if isinstance(value, str):
            cleaned = value.strip()
            if cleaned.lower() in {
                "",
                "n/a",
                "na",
                "none",
                "null",
                "not mentioned",
                "not specified",
                "not available",
                "unknown",
                "-",
                "--",
            }:
                return None
            return cleaned
        return value


class SaleDeedFields(_Base):
    """A registered conveyance transferring ownership."""

    execution_date: dt.date | None = Field(
        default=None, description="Date the deed was executed (signed)."
    )
    registration_date: dt.date | None = Field(
        default=None, description="Date registered at the sub-registrar."
    )
    registration_number: str | None = Field(
        default=None, description="Document/registration number, e.g. 'PNE-1-04521-2024'."
    )
    sub_registrar_office: str | None = Field(
        default=None, description="Sub-registrar office where it was registered."
    )

    seller_names: list[str] = Field(
        default_factory=list, description="Vendors / transferors, as written."
    )
    buyer_names: list[str] = Field(
        default_factory=list, description="Purchasers / transferees, as written."
    )

    consideration_amount: float | None = Field(
        default=None, description="Sale consideration in rupees, digits only."
    )
    consideration_in_words: str | None = Field(
        default=None, description="The amount as written in words, verbatim."
    )
    stamp_duty_paid: float | None = Field(default=None, description="Stamp duty in rupees.")
    registration_fee: float | None = Field(default=None, description="Registration fee in rupees.")
    market_value: float | None = Field(
        default=None, description="Government/ready-reckoner value if stated."
    )

    property_address: str | None = Field(default=None, description="Full address as described.")
    survey_number: str | None = Field(
        default=None, description="Survey / CTS / plot number identifying the land."
    )
    plot_area_sqft: float | None = Field(default=None, description="Land area in square feet.")
    built_up_area_sqft: float | None = Field(default=None, description="Built-up area in sq ft.")
    carpet_area_sqft: float | None = Field(default=None, description="Carpet area in sq ft.")

    encumbrances_mentioned: bool | None = Field(
        default=None,
        description="True if any mortgage, lien, charge or encumbrance is referenced.",
    )
    encumbrance_details: str | None = Field(
        default=None, description="What the encumbrance clause says, if any."
    )
    possession_handed_over: bool | None = Field(
        default=None, description="Whether the deed records possession being handed over."
    )
    witness_names: list[str] = Field(default_factory=list, description="Attesting witnesses.")


class LeaseAgreementFields(_Base):
    """A lease or leave-and-licence agreement."""

    agreement_date: dt.date | None = Field(default=None, description="Date of the agreement.")
    lease_start_date: dt.date | None = Field(default=None, description="Commencement date.")
    lease_end_date: dt.date | None = Field(default=None, description="Expiry date.")
    tenure_months: int | None = Field(default=None, description="Term length in months.")

    lessor_names: list[str] = Field(default_factory=list, description="Landlords / licensors.")
    lessee_names: list[str] = Field(default_factory=list, description="Tenants / licensees.")

    monthly_rent: float | None = Field(default=None, description="Monthly rent in rupees.")
    security_deposit: float | None = Field(default=None, description="Deposit in rupees.")
    maintenance_charges: float | None = Field(
        default=None, description="Monthly maintenance, if stated separately."
    )
    rent_escalation_percent: float | None = Field(
        default=None, description="Periodic rent increase, as a percentage."
    )
    escalation_frequency_months: int | None = Field(
        default=None, description="How often the escalation applies."
    )

    lock_in_months: int | None = Field(default=None, description="Lock-in period in months.")
    notice_period_months: int | None = Field(default=None, description="Notice period in months.")

    property_address: str | None = Field(default=None, description="Address of the premises.")
    permitted_use: str | None = Field(
        default=None, description="Residential, commercial or as specified."
    )
    is_registered: bool | None = Field(
        default=None, description="Whether the agreement states it is registered."
    )
    registration_number: str | None = Field(
        default=None, description="Registration number, if any."
    )


class ReraCertificateFields(_Base):
    """A project registration certificate issued by a state RERA authority."""

    rera_registration_number: str | None = Field(
        default=None, description="Registration number, e.g. 'P52100012345'."
    )
    project_name: str | None = Field(default=None, description="Registered project name.")
    promoter_name: str | None = Field(default=None, description="Promoter / developer name.")
    state_authority: str | None = Field(
        default=None, description="Issuing authority, e.g. 'MahaRERA'."
    )

    registration_date: dt.date | None = Field(default=None, description="Date of registration.")
    validity_end_date: dt.date | None = Field(
        default=None, description="Date the registration expires."
    )
    proposed_completion_date: dt.date | None = Field(
        default=None, description="Declared completion date."
    )

    project_address: str | None = Field(default=None, description="Project location.")
    total_area_sqm: float | None = Field(default=None, description="Total project area in sq m.")
    number_of_units: int | None = Field(default=None, description="Apartments/plots registered.")
    number_of_buildings: int | None = Field(default=None, description="Buildings or towers.")


class GenericDocumentFields(_Base):
    """Fallback for a document whose kind we do not model yet."""

    document_title: str | None = Field(default=None, description="Title as printed.")
    document_date: dt.date | None = Field(default=None, description="Principal date.")
    parties: list[str] = Field(default_factory=list, description="Named parties.")
    property_address: str | None = Field(default=None, description="Property referenced.")
    amounts: list[float] = Field(default_factory=list, description="Monetary amounts in rupees.")
    summary: str | None = Field(
        default=None, max_length=1000, description="Two or three sentences on what this is."
    )


SCHEMA_BY_KIND: dict[DocumentKind, type[_Base]] = {
    DocumentKind.SALE_DEED: SaleDeedFields,
    DocumentKind.LEASE_AGREEMENT: LeaseAgreementFields,
    DocumentKind.RERA_CERTIFICATE: ReraCertificateFields,
}


def schema_for(kind: DocumentKind) -> type[_Base]:
    return SCHEMA_BY_KIND.get(kind, GenericDocumentFields)


def extraction_json_schema(kind: DocumentKind) -> dict[str, Any]:
    """The JSON schema handed to the model, including the evidence envelope."""
    model = schema_for(kind)
    fields_schema = model.model_json_schema()
    fields_schema.pop("$defs", None)
    fields_schema.pop("title", None)
    return {
        "type": "object",
        "properties": {
            "fields": fields_schema,
            "evidence": {
                "type": "object",
                "description": (
                    "For each field you filled, an object keyed by the field name "
                    "with 'page' (number), 'quote' (verbatim text) and "
                    "'confidence' (0 to 1)."
                ),
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "page": {"type": "integer"},
                        "quote": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                },
            },
        },
        "required": ["fields", "evidence"],
    }


# Fields whose absence or disagreement matters enough to force human review,
# per kind. A sale deed with no consideration amount is not a usable
# extraction, whatever its average confidence looks like.
CRITICAL_FIELDS: dict[DocumentKind, tuple[str, ...]] = {
    DocumentKind.SALE_DEED: (
        "consideration_amount",
        "seller_names",
        "buyer_names",
        "registration_number",
    ),
    DocumentKind.LEASE_AGREEMENT: (
        "monthly_rent",
        "lessor_names",
        "lessee_names",
        "lease_start_date",
    ),
    DocumentKind.RERA_CERTIFICATE: (
        "rera_registration_number",
        "project_name",
        "promoter_name",
    ),
}


def critical_fields_for(kind: DocumentKind) -> tuple[str, ...]:
    return CRITICAL_FIELDS.get(kind, ())
