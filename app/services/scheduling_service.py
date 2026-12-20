"""Site-visit availability and booking.

Availability is derived, not stored: an agent's recurring working hours minus
the visits already on their calendar. Storing free slots instead would mean
every booking has to rewrite a slot table, and any crash between the two
writes leaves a slot that is either double-booked or lost.

All reasoning happens in the organisation's local timezone, because "Tuesday
afternoon" is a local idea, and everything is persisted in UTC.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.models import AgentAvailability, Appointment, Lead, Organization, User
from app.models.enums import AppointmentStatus, Channel, LeadStatus, UserRole

# Anyone except a read-only viewer may be booked for a visit. In a small
# brokerage the owner does viewings too, and excluding admins and owners by
# role meant their configured working hours were silently ignored. What
# actually decides whether someone takes visits is whether they have
# availability rules, which is an explicit act.
VISIT_CAPABLE_ROLES = (
    UserRole.AGENT,
    UserRole.MANAGER,
    UserRole.ADMIN,
    UserRole.OWNER,
)

logger = get_logger(__name__)

DEFAULT_VISIT_MINUTES = 45
# Gap between consecutive visits: an agent needs to get across the city.
TRAVEL_BUFFER_MINUTES = 15
# Visits cannot be booked for the next few minutes; nobody can get there.
MIN_LEAD_TIME_MINUTES = 90
MAX_DAYS_AHEAD = 30


def org_timezone(organization: Organization) -> ZoneInfo:
    try:
        return ZoneInfo(organization.timezone or "Asia/Kolkata")
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("scheduling.unknown_timezone", value=organization.timezone)
        return ZoneInfo("Asia/Kolkata")


@dataclass(slots=True)
class Slot:
    starts_at: dt.datetime
    ends_at: dt.datetime
    agent_user_id: uuid.UUID
    agent_name: str

    def to_dict(self, tz: ZoneInfo) -> dict[str, object]:
        local_start = self.starts_at.astimezone(tz)
        return {
            "starts_at": self.starts_at.isoformat(),
            "ends_at": self.ends_at.isoformat(),
            "local_day": local_start.strftime("%A %d %B"),
            "local_time": local_start.strftime("%H:%M"),
            "agent_user_id": str(self.agent_user_id),
            "agent_name": self.agent_name,
        }


def _overlaps(
    start_a: dt.datetime, end_a: dt.datetime, start_b: dt.datetime, end_b: dt.datetime
) -> bool:
    """Half-open interval overlap: touching end to end is not a clash."""
    return start_a < end_b and end_a > start_b


async def _load_agents(db: AsyncSession, agent_user_id: uuid.UUID | None) -> list[User]:
    stmt = select(User).where(
        User.is_active.is_(True),
        User.role.in_(VISIT_CAPABLE_ROLES),
    )
    if agent_user_id:
        stmt = stmt.where(User.id == agent_user_id)
    return list(await db.scalars(stmt))


async def find_available_slots(
    db: AsyncSession,
    organization: Organization,
    *,
    from_time: dt.datetime | None = None,
    days: int = 7,
    duration_minutes: int | None = None,
    agent_user_id: uuid.UUID | None = None,
    limit: int = 12,
) -> list[Slot]:
    """Free visit slots across the next ``days`` days, earliest first."""
    tz = org_timezone(organization)
    duration = duration_minutes or int(
        (organization.settings or {}).get("visit_duration_minutes", DEFAULT_VISIT_MINUTES)
    )
    if duration <= 0:
        raise ValidationError("Visit duration must be positive.")

    now = (from_time or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    earliest = now + dt.timedelta(minutes=MIN_LEAD_TIME_MINUTES)
    days = max(1, min(days, MAX_DAYS_AHEAD))
    window_end = now + dt.timedelta(days=days)

    agents = await _load_agents(db, agent_user_id)
    if not agents:
        return []
    agent_ids = [a.id for a in agents]
    names = {a.id: a.full_name for a in agents}

    availability = list(
        await db.scalars(
            select(AgentAvailability).where(
                AgentAvailability.user_id.in_(agent_ids),
                AgentAvailability.is_active.is_(True),
            )
        )
    )
    if not availability:
        return []

    booked = list(
        await db.scalars(
            select(Appointment).where(
                Appointment.agent_user_id.in_(agent_ids),
                Appointment.starts_at < window_end,
                Appointment.ends_at > now,
            )
        )
    )
    # A cancelled visit frees its slot again.
    busy: dict[uuid.UUID, list[tuple[dt.datetime, dt.datetime]]] = {}
    for appointment in booked:
        if not appointment.is_live or appointment.agent_user_id is None:
            continue
        busy.setdefault(appointment.agent_user_id, []).append(
            (
                appointment.starts_at - dt.timedelta(minutes=TRAVEL_BUFFER_MINUTES),
                appointment.ends_at + dt.timedelta(minutes=TRAVEL_BUFFER_MINUTES),
            )
        )

    by_agent_weekday: dict[tuple[uuid.UUID, int], list[AgentAvailability]] = {}
    for window in availability:
        by_agent_weekday.setdefault((window.user_id, window.weekday), []).append(window)

    slots: list[Slot] = []
    local_start_day = now.astimezone(tz).date()

    for offset in range(days + 1):
        day = local_start_day + dt.timedelta(days=offset)
        for agent in agents:
            for window in by_agent_weekday.get((agent.id, day.weekday()), []):
                # Localised then converted, so DST shifts resolve correctly.
                cursor = dt.datetime.combine(day, window.start_time, tzinfo=tz).astimezone(dt.UTC)
                window_close = dt.datetime.combine(
                    day, window.end_time, tzinfo=tz
                ).astimezone(dt.UTC)

                while cursor + dt.timedelta(minutes=duration) <= window_close:
                    slot_end = cursor + dt.timedelta(minutes=duration)
                    if cursor < earliest or slot_end > window_end:
                        cursor = slot_end
                        continue
                    clash = any(
                        _overlaps(cursor, slot_end, busy_start, busy_end)
                        for busy_start, busy_end in busy.get(agent.id, [])
                    )
                    if not clash:
                        slots.append(
                            Slot(
                                starts_at=cursor,
                                ends_at=slot_end,
                                agent_user_id=agent.id,
                                agent_name=names[agent.id],
                            )
                        )
                    cursor = slot_end

    slots.sort(key=lambda s: (s.starts_at, s.agent_name))
    return slots[:limit]


async def book_visit(
    db: AsyncSession,
    organization: Organization,
    lead: Lead,
    *,
    starts_at: dt.datetime,
    duration_minutes: int | None = None,
    agent_user_id: uuid.UUID | None = None,
    property_id: uuid.UUID | None = None,
    conversation_id: uuid.UUID | None = None,
    channel: Channel = Channel.WEB,
    notes: str = "",
) -> Appointment:
    """Book a site visit, refusing anything that would double-book an agent."""
    duration = duration_minutes or int(
        (organization.settings or {}).get("visit_duration_minutes", DEFAULT_VISIT_MINUTES)
    )
    starts_at = starts_at.astimezone(dt.UTC)
    ends_at = starts_at + dt.timedelta(minutes=duration)
    now = dt.datetime.now(dt.UTC)

    if starts_at < now + dt.timedelta(minutes=MIN_LEAD_TIME_MINUTES):
        raise ValidationError(
            f"Visits need at least {MIN_LEAD_TIME_MINUTES} minutes' notice.",
            code="visit_too_soon",
        )
    if starts_at > now + dt.timedelta(days=MAX_DAYS_AHEAD):
        raise ValidationError(
            f"Visits can only be booked up to {MAX_DAYS_AHEAD} days ahead.",
            code="visit_too_far_ahead",
        )

    agent: User | None = None
    if agent_user_id:
        agent = await db.scalar(select(User).where(User.id == agent_user_id))
        if agent is None or not agent.is_active:
            raise NotFoundError("That agent is not available.", code="agent_not_found")
    else:
        # Offer the slot to whoever is genuinely free at that moment.
        candidates = await find_available_slots(
            db,
            organization,
            from_time=now,
            days=MAX_DAYS_AHEAD,
            duration_minutes=duration,
            limit=500,
        )
        match = next((s for s in candidates if s.starts_at == starts_at), None)
        if match is None:
            raise ConflictError(
                "No agent is free at that time.", code="no_agent_available"
            )
        agent = await db.scalar(select(User).where(User.id == match.agent_user_id))

    if agent is None:
        raise ConflictError("No agent could be assigned.", code="no_agent_available")

    # Re-check this specific agent's calendar; the availability scan above and
    # this booking are not one transaction, and two chats can race.
    existing = list(
        await db.scalars(
            select(Appointment).where(
                Appointment.agent_user_id == agent.id,
                Appointment.starts_at < ends_at + dt.timedelta(minutes=TRAVEL_BUFFER_MINUTES),
                Appointment.ends_at > starts_at - dt.timedelta(minutes=TRAVEL_BUFFER_MINUTES),
            )
        )
    )
    if any(a.is_live for a in existing):
        raise ConflictError(
            f"{agent.full_name} already has a visit around that time.",
            code="agent_double_booked",
        )

    appointment = Appointment(
        org_id=organization.id,
        lead_id=lead.id,
        property_id=property_id,
        agent_user_id=agent.id,
        conversation_id=conversation_id,
        starts_at=starts_at,
        ends_at=ends_at,
        status=AppointmentStatus.CONFIRMED,
        confirmed_at=now,
        booked_via=channel,
        notes=notes[:2000],
    )
    db.add(appointment)

    lead.status = LeadStatus.VISIT_SCHEDULED
    lead.last_activity_at = now
    if lead.assigned_user_id is None:
        lead.assigned_user_id = agent.id
        lead.assigned_at = now

    await db.flush()
    logger.info(
        "visit.booked",
        appointment_id=str(appointment.id),
        lead_id=str(lead.id),
        agent=agent.full_name,
        starts_at=starts_at.isoformat(),
    )
    return appointment


async def cancel_visit(
    db: AsyncSession, appointment: Appointment, *, reason: str = ""
) -> Appointment:
    if appointment.status in {AppointmentStatus.CANCELLED, AppointmentStatus.COMPLETED}:
        raise ConflictError(
            f"That visit is already {appointment.status}.", code="visit_not_cancellable"
        )
    appointment.status = AppointmentStatus.CANCELLED
    appointment.cancelled_at = dt.datetime.now(dt.UTC)
    appointment.cancellation_reason = reason[:240] or None
    await db.flush()
    return appointment


async def reschedule_visit(
    db: AsyncSession,
    organization: Organization,
    appointment: Appointment,
    *,
    starts_at: dt.datetime,
) -> Appointment:
    """Move a visit, checking the new time as strictly as a fresh booking.

    The old slot is released first so that moving a visit by fifteen minutes
    does not clash with itself.
    """
    if appointment.status is AppointmentStatus.CANCELLED:
        raise ConflictError("A cancelled visit cannot be rescheduled.", code="visit_cancelled")

    duration = appointment.duration_minutes
    previous_status = appointment.status
    appointment.status = AppointmentStatus.CANCELLED
    await db.flush()

    try:
        lead = await db.scalar(select(Lead).where(Lead.id == appointment.lead_id))
        if lead is None:
            raise NotFoundError("The lead for that visit no longer exists.")
        moved = await book_visit(
            db,
            organization,
            lead,
            starts_at=starts_at,
            duration_minutes=duration,
            agent_user_id=appointment.agent_user_id,
            property_id=appointment.property_id,
            conversation_id=appointment.conversation_id,
            channel=appointment.booked_via,
            notes=appointment.notes,
        )
    except Exception:
        # Put the original back; a failed move must not lose the booking.
        appointment.status = previous_status
        await db.flush()
        raise

    moved.status = AppointmentStatus.RESCHEDULED
    appointment.cancellation_reason = f"Rescheduled to {starts_at.isoformat()}"
    appointment.cancelled_at = dt.datetime.now(dt.UTC)
    await db.flush()
    return moved
