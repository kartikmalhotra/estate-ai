"""Site visits and the agent availability they are booked against."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Time,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TenantScoped, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import JSONColumn, StringEnum
from app.models.enums import AppointmentStatus, Channel

if TYPE_CHECKING:
    from app.models.lead import Lead
    from app.models.property import Property


class AgentAvailability(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    """Recurring weekly working hours for one agent.

    Stored as local wall-clock times against the organisation's timezone,
    because "Tuesdays 10:00-18:00" should survive a daylight-saving change.
    """

    __tablename__ = "agent_availability"
    __extra_table_args__ = (
        UniqueConstraint(
            "org_id",
            "user_id",
            "weekday",
            "start_time",
            name="uq_agent_availability_slot",
        ),
        Index("ix_agent_availability_user", "user_id", "weekday"),
        CheckConstraint("weekday >= 0 AND weekday <= 6", name="weekday_in_range"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    # 0 = Monday, matching datetime.weekday().
    weekday: Mapped[int] = mapped_column(Integer, nullable=False)
    start_time: Mapped[dt.time] = mapped_column(Time, nullable=False)
    end_time: Mapped[dt.time] = mapped_column(Time, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class Appointment(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    __tablename__ = "appointments"
    __extra_table_args__ = (
        Index("ix_appointments_agent_window", "org_id", "agent_user_id", "starts_at"),
        Index("ix_appointments_lead", "lead_id", "starts_at"),
        Index("ix_appointments_upcoming", "org_id", "status", "starts_at"),
        CheckConstraint("ends_at > starts_at", name="ends_after_starts"),
    )

    lead_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("leads.id", ondelete="CASCADE"), nullable=False
    )
    property_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("properties.id", ondelete="SET NULL")
    )
    agent_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("conversations.id", ondelete="SET NULL")
    )

    starts_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ends_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[AppointmentStatus] = mapped_column(
        StringEnum(AppointmentStatus), default=AppointmentStatus.REQUESTED, nullable=False
    )
    booked_via: Mapped[Channel] = mapped_column(
        StringEnum(Channel), default=Channel.WEB, nullable=False
    )
    meeting_point: Mapped[str | None] = mapped_column(String(320))
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)

    reminder_sent_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    confirmed_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    cancelled_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    cancellation_reason: Mapped[str | None] = mapped_column(String(240))
    outcome: Mapped[dict[str, Any]] = mapped_column(JSONColumn(), default=dict, nullable=False)

    # Joined eagerly: confirmations and reminders always need both.
    lead: Mapped[Lead] = relationship(lazy="joined")
    listing: Mapped[Property | None] = relationship(lazy="joined")

    @property
    def duration_minutes(self) -> int:
        return int((self.ends_at - self.starts_at).total_seconds() // 60)

    @property
    def is_live(self) -> bool:
        """Counts against an agent's calendar when checking for conflicts."""
        return self.status in {
            AppointmentStatus.REQUESTED,
            AppointmentStatus.CONFIRMED,
            AppointmentStatus.RESCHEDULED,
        }
