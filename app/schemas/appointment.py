"""Site-visit payloads."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from pydantic import BaseModel, Field

from app.models.enums import AppointmentStatus, Channel
from app.schemas.common import Schema


class SlotOut(BaseModel):
    starts_at: dt.datetime
    ends_at: dt.datetime
    local_day: str
    local_time: str
    agent_user_id: uuid.UUID
    agent_name: str


class AvailabilityQuery(BaseModel):
    days: int = Field(default=7, ge=1, le=30)
    duration_minutes: int | None = Field(default=None, ge=15, le=240)
    agent_user_id: uuid.UUID | None = None
    limit: int = Field(default=12, ge=1, le=50)


class AppointmentCreate(BaseModel):
    lead_id: uuid.UUID
    starts_at: dt.datetime
    duration_minutes: int | None = Field(default=None, ge=15, le=240)
    agent_user_id: uuid.UUID | None = None
    property_id: uuid.UUID | None = None
    channel: Channel = Channel.WEB
    meeting_point: str | None = Field(default=None, max_length=320)
    notes: str = Field(default="", max_length=2000)


class AppointmentReschedule(BaseModel):
    starts_at: dt.datetime


class AppointmentCancel(BaseModel):
    reason: str = Field(default="", max_length=240)


class AppointmentOutcome(BaseModel):
    status: AppointmentStatus = Field(
        description="completed or no_show; anything else is rejected."
    )
    feedback: dict[str, Any] = Field(default_factory=dict)


class AppointmentOut(Schema):
    id: uuid.UUID
    lead_id: uuid.UUID
    property_id: uuid.UUID | None = None
    agent_user_id: uuid.UUID | None = None
    starts_at: dt.datetime
    ends_at: dt.datetime
    status: AppointmentStatus
    booked_via: Channel
    meeting_point: str | None = None
    notes: str = ""
    confirmed_at: dt.datetime | None = None
    cancelled_at: dt.datetime | None = None
    cancellation_reason: str | None = None
    reminder_sent_at: dt.datetime | None = None
    outcome: dict[str, Any] = Field(default_factory=dict)
    created_at: dt.datetime


class AvailabilityRuleIn(BaseModel):
    user_id: uuid.UUID
    weekday: int = Field(ge=0, le=6, description="0 is Monday, matching datetime.weekday().")
    start_time: dt.time
    end_time: dt.time
    is_active: bool = True
