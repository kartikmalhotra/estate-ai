"""Tools that record what a lead wants and book them a visit.

These change state, so they are withheld from the buyer-facing assistant
(see ``ToolRegistry.read_only``) and offered only to the qualifier, which runs
against an identified lead.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select

from app.agents.tools.property_tools import parse_amount
from app.agents.tools.registry import Citation, Tool, ToolContext, ToolOutcome
from app.core.errors import AppError
from app.core.logging import get_logger
from app.models import Appointment, Conversation, Lead, Organization
from app.models.enums import Channel, ConversationStatus, LeadStatus
from app.services.lead_service import apply_score, record_activity, update_requirement
from app.services.property_service import get_property_by_reference
from app.services.scheduling_service import book_visit, find_available_slots, org_timezone

logger = get_logger(__name__)


def _as_channel(value: str) -> Channel:
    try:
        return Channel(value)
    except ValueError:
        return Channel.WEB


async def _load_lead(ctx: ToolContext) -> Lead | None:
    if ctx.lead_id is None:
        return None
    return await ctx.db.scalar(select(Lead).where(Lead.id == ctx.lead_id))


async def _load_org(ctx: ToolContext) -> Organization | None:
    return await ctx.db.scalar(select(Organization).where(Organization.id == ctx.org_id))


class UpdateRequirementArgs(BaseModel):
    full_name: str | None = Field(default=None, description="The enquirer's name.")
    phone: str | None = Field(default=None, description="Phone number, if they gave one.")
    email: str | None = Field(default=None, description="Email address, if they gave one.")

    budget_min: float | None = Field(default=None, description="Lower budget in rupees.")
    budget_max: float | None = Field(
        default=None, description="Upper budget in rupees. Accepts '1.2 Cr'."
    )
    bedrooms_min: int | None = Field(default=None, ge=0, le=20)
    preferred_cities: list[str] = Field(default_factory=list)
    preferred_localities: list[str] = Field(default_factory=list)
    property_types: list[str] = Field(default_factory=list)
    must_have_amenities: list[str] = Field(default_factory=list)

    purpose: Literal["end_use", "investment"] | None = Field(
        default=None, description="Whether they will live in it or invest."
    )
    financing: Literal["home_loan", "self_funded"] | None = Field(
        default=None, description="How they intend to fund the purchase."
    )
    timeline_months: int | None = Field(
        default=None, ge=0, le=120, description="Months until they intend to transact."
    )
    consent_to_contact: bool | None = Field(
        default=None,
        description=(
            "Set true ONLY when the enquirer has explicitly agreed to be contacted. "
            "Never infer it from them simply continuing the conversation."
        ),
    )
    notes: str | None = Field(
        default=None, max_length=1000, description="Anything else worth recording."
    )

    @field_validator("budget_min", "budget_max", mode="before")
    @classmethod
    def _coerce_amount(cls, value: object) -> object:
        return parse_amount(value) if isinstance(value, str) else value


class UpdateLeadRequirementTool(Tool[UpdateRequirementArgs]):
    name = "update_lead_requirement"
    description = (
        "Record what the enquirer has told you about what they are looking for. "
        "Call this as soon as you learn something, in the same turn — do not wait "
        "until the end of the conversation."
    )
    args_model = UpdateRequirementArgs
    mutates_state = True

    async def run(self, args: UpdateRequirementArgs, ctx: ToolContext) -> ToolOutcome:
        lead = await _load_lead(ctx)
        if lead is None:
            return ToolOutcome(
                content="There is no lead attached to this conversation yet.",
                is_error=True,
            )

        updates = args.model_dump(exclude_none=True)
        changed = update_requirement(lead, updates)
        if not changed:
            return ToolOutcome(
                content="Nothing new to record; the lead already holds those details.",
                data={"lead": lead, "changed": []},
            )

        score = apply_score(lead)
        organization = await _load_org(ctx)
        settings = (organization.settings or {}) if organization else {}
        threshold = int(settings.get("qualified_score_threshold", 60))
        if score >= threshold and lead.status in {LeadStatus.NEW, LeadStatus.CONTACTED}:
            lead.status = LeadStatus.QUALIFIED

        ctx.db.add(
            record_activity(
                lead,
                kind="requirement_updated",
                summary=f"Recorded: {', '.join(changed)}",
                payload={"changed": changed, "score": score},
            )
        )
        await ctx.db.flush()

        return ToolOutcome(
            content=(
                f"Recorded {', '.join(changed)}. Lead score is now {score}/100 "
                f"({lead.temperature}), status {lead.status}. "
                f"Still unknown: {', '.join(missing_signals(lead)) or 'nothing'}."
            ),
            data={"lead": lead, "changed": changed, "score": score},
        )


def missing_signals(lead: Lead) -> list[str]:
    """What the qualifier still needs, in priority order."""
    missing = []
    if lead.timeline_months is None:
        missing.append("timeline")
    if not lead.budget_max:
        missing.append("budget")
    if not (lead.preferred_cities or lead.preferred_localities):
        missing.append("location")
    if not lead.bedrooms_min:
        missing.append("bedrooms")
    if not lead.consent_to_contact:
        missing.append("consent to contact")
    return missing


class VisitSlotsArgs(BaseModel):
    days_ahead: int = Field(default=7, ge=1, le=30, description="How far ahead to look.")
    reference_code: str | None = Field(
        default=None, description="Listing the visit is for, if known."
    )
    limit: int = Field(default=6, ge=1, le=12)


class CheckVisitSlotsTool(Tool[VisitSlotsArgs]):
    name = "check_visit_slots"
    description = (
        "List real available site-visit times from the agents' calendars. Always "
        "call this before offering a time; never invent availability."
    )
    args_model = VisitSlotsArgs

    async def run(self, args: VisitSlotsArgs, ctx: ToolContext) -> ToolOutcome:
        organization = await _load_org(ctx)
        if organization is None:
            return ToolOutcome(content="Organisation not found.", is_error=True)

        slots = await find_available_slots(
            ctx.db, organization, days=args.days_ahead, limit=args.limit
        )
        if not slots:
            return ToolOutcome(
                content=(
                    "No visit slots are free in that window. Offer to have an advisor "
                    "call to arrange a time instead."
                ),
                data={"slots": []},
            )

        tz = org_timezone(organization)
        rendered = [slot.to_dict(tz) for slot in slots]
        return ToolOutcome(
            content=(
                f"{len(rendered)} slots available (times are {organization.timezone}):\n"
                + json.dumps(rendered, ensure_ascii=False)
            ),
            data={"slots": rendered},
        )


class BookVisitArgs(BaseModel):
    starts_at: str = Field(
        description=(
            "Slot start time in ISO 8601, copied exactly from check_visit_slots "
            "(for example 2026-12-23T10:00:00+00:00)."
        )
    )
    reference_code: str | None = Field(
        default=None, description="Listing to visit, if the enquirer named one."
    )
    agent_user_id: str | None = Field(
        default=None, description="Agent id from the chosen slot, if given."
    )
    notes: str = Field(default="", max_length=1000)


class BookVisitTool(Tool[BookVisitArgs]):
    name = "book_site_visit"
    description = (
        "Book a site visit at a slot returned by check_visit_slots. Only call this "
        "once the enquirer has chosen a specific time."
    )
    args_model = BookVisitArgs
    mutates_state = True

    async def run(self, args: BookVisitArgs, ctx: ToolContext) -> ToolOutcome:
        lead = await _load_lead(ctx)
        if lead is None:
            return ToolOutcome(
                content="There is no lead attached to this conversation yet.", is_error=True
            )
        organization = await _load_org(ctx)
        if organization is None:
            return ToolOutcome(content="Organisation not found.", is_error=True)

        try:
            starts_at = dt.datetime.fromisoformat(args.starts_at.strip())
        except ValueError:
            return ToolOutcome(
                content=(
                    f"'{args.starts_at}' is not a valid ISO 8601 time. Copy the "
                    "starts_at value from check_visit_slots exactly."
                ),
                is_error=True,
            )
        if starts_at.tzinfo is None:
            # A naive time from the model means the organisation's local time.
            starts_at = starts_at.replace(tzinfo=org_timezone(organization))

        listing = None
        if args.reference_code:
            listing = await get_property_by_reference(ctx.db, args.reference_code)
            if listing is None:
                return ToolOutcome(
                    content=(
                        f"No listing '{args.reference_code}' exists, so the visit was not "
                        "booked. Search first and use a real reference code."
                    ),
                    is_error=True,
                )

        agent_id: uuid.UUID | None = None
        if args.agent_user_id:
            try:
                agent_id = uuid.UUID(args.agent_user_id)
            except ValueError:
                agent_id = None

        try:
            appointment = await book_visit(
                ctx.db,
                organization,
                lead,
                starts_at=starts_at,
                agent_user_id=agent_id,
                property_id=listing.id if listing else None,
                conversation_id=ctx.conversation_id,
                # ToolContext carries the channel as a plain string because it
                # crosses a JSON boundary; the column wants the enum.
                channel=_as_channel(ctx.channel),
                notes=args.notes,
            )
        except AppError as exc:
            # A refusal the model can act on: offer another slot.
            return ToolOutcome(
                content=f"Could not book that slot: {exc.message} Offer a different time.",
                is_error=True,
            )

        ctx.db.add(
            record_activity(
                lead,
                kind="visit_booked",
                summary=f"Site visit booked for {appointment.starts_at.isoformat()}",
                payload={
                    "appointment_id": str(appointment.id),
                    "property": listing.reference_code if listing else None,
                },
            )
        )
        await ctx.db.flush()

        tz = org_timezone(organization)
        local = appointment.starts_at.astimezone(tz)
        return ToolOutcome(
            content=(
                f"Visit confirmed for {local.strftime('%A %d %B at %H:%M')} "
                f"({organization.timezone}), {appointment.duration_minutes} minutes"
                + (f", for {listing.reference_code}" if listing else "")
                + "."
            ),
            data={"appointment": appointment},
            citations=[
                Citation(
                    kind="appointment",
                    ref=str(appointment.id),
                    label=f"Site visit {local.strftime('%d %b %H:%M')}",
                )
            ],
        )


class HandoffArgs(BaseModel):
    reason: str = Field(
        max_length=240,
        description="Why a human is needed, in one sentence, for the agent picking it up.",
    )
    urgency: Literal["normal", "high"] = Field(default="normal")


class HandoffTool(Tool[HandoffArgs]):
    name = "handoff_to_human"
    description = (
        "Hand the conversation to a human advisor. Use when the enquirer asks for a "
        "person, wants to negotiate, raises a legal or payment question, or is "
        "unhappy."
    )
    args_model = HandoffArgs
    mutates_state = True

    async def run(self, args: HandoffArgs, ctx: ToolContext) -> ToolOutcome:
        conversation = None
        if ctx.conversation_id:
            conversation = await ctx.db.scalar(
                select(Conversation).where(Conversation.id == ctx.conversation_id)
            )
        if conversation is not None:
            conversation.status = ConversationStatus.AWAITING_HUMAN
            conversation.handoff_reason = args.reason
            conversation.handed_off_at = dt.datetime.now(dt.UTC)

        lead = await _load_lead(ctx)
        if lead is not None:
            ctx.db.add(
                record_activity(
                    lead,
                    kind="handoff_requested",
                    summary=args.reason,
                    payload={"urgency": args.urgency},
                )
            )
        await ctx.db.flush()

        logger.info("conversation.handoff", reason=args.reason, urgency=args.urgency)
        return ToolOutcome(
            content=(
                "A human advisor has been notified and will pick up this conversation. "
                "Tell the enquirer someone will be in touch, and do not promise a "
                "specific time."
            ),
            data={"handoff": {"reason": args.reason, "urgency": args.urgency}},
        )


class UpcomingVisitsArgs(BaseModel):
    limit: int = Field(default=5, ge=1, le=20)


class UpcomingVisitsTool(Tool[UpcomingVisitsArgs]):
    name = "list_my_visits"
    description = "List the site visits already booked for this enquirer."
    args_model = UpcomingVisitsArgs

    async def run(self, args: UpcomingVisitsArgs, ctx: ToolContext) -> ToolOutcome:
        if ctx.lead_id is None:
            return ToolOutcome(content="No lead is attached to this conversation.", is_error=True)
        organization = await _load_org(ctx)
        tz = org_timezone(organization) if organization else dt.UTC

        appointments = list(
            await ctx.db.scalars(
                select(Appointment)
                .where(
                    Appointment.lead_id == ctx.lead_id,
                    Appointment.ends_at >= dt.datetime.now(dt.UTC),
                )
                .order_by(Appointment.starts_at)
                .limit(args.limit)
            )
        )
        live = [a for a in appointments if a.is_live]
        if not live:
            return ToolOutcome(content="No upcoming visits are booked.", data={"appointments": []})

        rendered = [
            {
                "id": str(a.id),
                "starts_at": a.starts_at.isoformat(),
                "local_time": a.starts_at.astimezone(tz).strftime("%A %d %B at %H:%M"),
                "status": str(a.status),
                "property": a.listing.reference_code if a.listing else None,
            }
            for a in live
        ]
        return ToolOutcome(
            content=json.dumps(rendered, ensure_ascii=False),
            data={"appointments": rendered},
        )
