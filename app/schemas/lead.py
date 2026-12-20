"""Lead payloads."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from pydantic import BaseModel, EmailStr, Field

from app.models.enums import (
    FinancingMode,
    LeadSource,
    LeadStatus,
    LeadTemperature,
    PurchasePurpose,
)
from app.schemas.common import Schema


class LeadCreate(BaseModel):
    full_name: str | None = Field(default=None, max_length=200)
    phone: str | None = Field(default=None, max_length=32)
    email: EmailStr | None = None
    source: LeadSource = LeadSource.WEB_CHAT

    budget_min: float | None = Field(default=None, ge=0)
    budget_max: float | None = Field(default=None, ge=0)
    bedrooms_min: int | None = Field(default=None, ge=0, le=40)
    preferred_cities: list[str] = Field(default_factory=list)
    preferred_localities: list[str] = Field(default_factory=list)
    property_types: list[str] = Field(default_factory=list)
    must_have_amenities: list[str] = Field(default_factory=list)
    purpose: PurchasePurpose = PurchasePurpose.UNKNOWN
    financing: FinancingMode = FinancingMode.UNDECIDED
    timeline_months: int | None = Field(default=None, ge=0, le=120)
    notes: str = Field(default="", max_length=4000)
    # Must be an explicit act by the enquirer, never a default.
    consent_to_contact: bool = False


class LeadUpdate(BaseModel):
    full_name: str | None = Field(default=None, max_length=200)
    phone: str | None = Field(default=None, max_length=32)
    email: EmailStr | None = None
    status: LeadStatus | None = None
    budget_min: float | None = Field(default=None, ge=0)
    budget_max: float | None = Field(default=None, ge=0)
    bedrooms_min: int | None = Field(default=None, ge=0, le=40)
    preferred_cities: list[str] | None = None
    preferred_localities: list[str] | None = None
    property_types: list[str] | None = None
    must_have_amenities: list[str] | None = None
    purpose: PurchasePurpose | None = None
    financing: FinancingMode | None = None
    timeline_months: int | None = Field(default=None, ge=0, le=120)
    notes: str | None = Field(default=None, max_length=4000)
    assigned_user_id: uuid.UUID | None = None
    consent_to_contact: bool | None = None
    do_not_disturb: bool | None = None
    lost_reason: str | None = Field(default=None, max_length=240)


class LeadOut(Schema):
    id: uuid.UUID
    full_name: str | None = None
    phone: str | None = None
    email: str | None = None
    source: LeadSource
    status: LeadStatus
    temperature: LeadTemperature
    score: int
    score_breakdown: dict[str, Any] = Field(default_factory=dict)

    budget_min: float | None = None
    budget_max: float | None = None
    bedrooms_min: int | None = None
    preferred_cities: list[str] = Field(default_factory=list)
    preferred_localities: list[str] = Field(default_factory=list)
    property_types: list[str] = Field(default_factory=list)
    must_have_amenities: list[str] = Field(default_factory=list)
    purpose: PurchasePurpose
    financing: FinancingMode
    timeline_months: int | None = None
    notes: str = ""

    assigned_user_id: uuid.UUID | None = None
    consent_to_contact: bool
    do_not_disturb: bool
    last_activity_at: dt.datetime | None = None
    lost_reason: str | None = None
    created_at: dt.datetime
    updated_at: dt.datetime


class LeadActivityOut(Schema):
    id: uuid.UUID
    kind: str
    summary: str
    actor_label: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: dt.datetime


class LeadDetail(BaseModel):
    lead: LeadOut
    activities: list[LeadActivityOut] = Field(default_factory=list)
    appointments: list[dict[str, Any]] = Field(default_factory=list)


class LeadFilter(BaseModel):
    status: LeadStatus | None = None
    temperature: LeadTemperature | None = None
    assigned_user_id: uuid.UUID | None = None
    source: LeadSource | None = None
    min_score: int | None = Field(default=None, ge=0, le=100)
    search: str | None = Field(default=None, max_length=120)
