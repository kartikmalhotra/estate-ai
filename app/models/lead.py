"""Leads and their timeline.

A lead is the buyer or tenant side of the business. Its ``requirement`` is
built up turn by turn by the qualification agent, which is why the fields are
all optional: a lead that has told us only a city is still a lead.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TenantScoped, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import JSONColumn, StringEnum
from app.models.enums import (
    FinancingMode,
    LeadSource,
    LeadStatus,
    LeadTemperature,
    PurchasePurpose,
)


class Lead(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    __tablename__ = "leads"
    __extra_table_args__ = (
        Index("ix_leads_phone", "org_id", "phone"),
        Index("ix_leads_pipeline", "org_id", "status", "score"),
        Index("ix_leads_assignee", "org_id", "assigned_user_id", "status"),
        CheckConstraint("score >= 0 AND score <= 100", name="score_in_range"),
    )

    full_name: Mapped[str | None] = mapped_column(String(200))
    phone: Mapped[str | None] = mapped_column(String(32))
    email: Mapped[str | None] = mapped_column(String(320))

    source: Mapped[LeadSource] = mapped_column(
        StringEnum(LeadSource), default=LeadSource.WEB_CHAT, nullable=False
    )
    status: Mapped[LeadStatus] = mapped_column(
        StringEnum(LeadStatus), default=LeadStatus.NEW, nullable=False
    )
    temperature: Mapped[LeadTemperature] = mapped_column(
        StringEnum(LeadTemperature), default=LeadTemperature.COLD, nullable=False
    )

    # 0-100, recomputed by the scoring rules whenever the requirement changes.
    score: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    score_breakdown: Mapped[dict[str, Any]] = mapped_column(
        JSONColumn(), default=dict, nullable=False
    )

    # --- Requirement, accumulated across conversations -----------------------
    budget_min: Mapped[float | None] = mapped_column(Float)
    budget_max: Mapped[float | None] = mapped_column(Float)
    bedrooms_min: Mapped[int | None] = mapped_column(Integer)
    preferred_cities: Mapped[list[str]] = mapped_column(
        JSONColumn(), default=list, nullable=False
    )
    preferred_localities: Mapped[list[str]] = mapped_column(
        JSONColumn(), default=list, nullable=False
    )
    property_types: Mapped[list[str]] = mapped_column(JSONColumn(), default=list, nullable=False)
    must_have_amenities: Mapped[list[str]] = mapped_column(
        JSONColumn(), default=list, nullable=False
    )
    purpose: Mapped[PurchasePurpose] = mapped_column(
        StringEnum(PurchasePurpose), default=PurchasePurpose.UNKNOWN, nullable=False
    )
    financing: Mapped[FinancingMode] = mapped_column(
        StringEnum(FinancingMode), default=FinancingMode.UNDECIDED, nullable=False
    )
    # Months until they intend to transact; the strongest single predictor.
    timeline_months: Mapped[int | None] = mapped_column(Integer)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)

    # --- Ownership and consent ---------------------------------------------
    assigned_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    assigned_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    # Indian outreach rules make this non-optional in practice: no automated
    # follow-up goes out to a lead that has not opted in.
    consent_to_contact: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    consent_recorded_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    do_not_disturb: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    last_activity_at: Mapped[dt.datetime | None] = mapped_column(
        DateTime(timezone=True), index=True
    )
    lost_reason: Mapped[str | None] = mapped_column(String(240))

    activities: Mapped[list[LeadActivity]] = relationship(
        back_populates="lead",
        cascade="all, delete-orphan",
        order_by="desc(LeadActivity.created_at)",
    )

    @property
    def is_contactable(self) -> bool:
        return (
            self.consent_to_contact
            and not self.do_not_disturb
            and self.status not in {LeadStatus.WON, LeadStatus.LOST, LeadStatus.DISQUALIFIED}
        )

    @property
    def display_name(self) -> str:
        return self.full_name or self.phone or self.email or "Unnamed lead"

    def requirement_summary(self) -> dict[str, Any]:
        """The requirement as the search tools expect it."""
        return {
            "budget_min": self.budget_min,
            "budget_max": self.budget_max,
            "bedrooms_min": self.bedrooms_min,
            "cities": list(self.preferred_cities or []),
            "localities": list(self.preferred_localities or []),
            "property_types": list(self.property_types or []),
            "amenities": list(self.must_have_amenities or []),
            "purpose": str(self.purpose),
            "financing": str(self.financing),
            "timeline_months": self.timeline_months,
        }


class LeadActivity(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    """One entry in the lead's history — what happened, when, and who did it."""

    __tablename__ = "lead_activities"
    __extra_table_args__ = (Index("ix_lead_activities_lead", "lead_id", "created_at"),)

    lead_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("leads.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(64), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    actor_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    actor_label: Mapped[str] = mapped_column(String(80), default="agent", nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONColumn(), default=dict, nullable=False)

    lead: Mapped[Lead] = relationship(back_populates="activities")
