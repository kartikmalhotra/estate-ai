"""Site-visit endpoints."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Annotated

from fastapi import APIRouter, Query, status
from sqlalchemy import func, select

from app.api.deps import CurrentOrg, Db, RequireAgent, RequireManager
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.models import AgentAvailability, Appointment, Lead, User
from app.models.enums import AppointmentStatus
from app.schemas.appointment import (
    AppointmentCancel,
    AppointmentCreate,
    AppointmentOut,
    AppointmentOutcome,
    AppointmentReschedule,
    AvailabilityRuleIn,
    SlotOut,
)
from app.schemas.common import Message
from app.services.lead_service import record_activity
from app.services.scheduling_service import (
    VISIT_CAPABLE_ROLES,
    book_visit,
    cancel_visit,
    find_available_slots,
    org_timezone,
    reschedule_visit,
)

router = APIRouter(prefix="/v1/appointments", tags=["appointments"])
logger = get_logger(__name__)


@router.get("/availability", response_model=list[SlotOut], summary="Free visit slots")
async def availability(
    principal: RequireAgent,
    org: CurrentOrg,
    db: Db,
    days: Annotated[int, Query(ge=1, le=30)] = 7,
    duration_minutes: Annotated[int | None, Query(ge=15, le=240)] = None,
    agent_user_id: Annotated[uuid.UUID | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 12,
) -> list[SlotOut]:
    slots = await find_available_slots(
        db,
        org,
        days=days,
        duration_minutes=duration_minutes,
        agent_user_id=agent_user_id,
        limit=limit,
    )
    tz = org_timezone(org)
    return [SlotOut(**slot.to_dict(tz)) for slot in slots]


@router.get("", response_model=list[AppointmentOut], summary="List visits")
async def list_appointments(
    principal: RequireAgent,
    db: Db,
    upcoming_only: Annotated[bool, Query()] = True,
    agent_user_id: Annotated[uuid.UUID | None, Query()] = None,
    lead_id: Annotated[uuid.UUID | None, Query()] = None,
    mine: Annotated[bool, Query(description="Only your own visits.")] = False,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> list[AppointmentOut]:
    stmt = select(Appointment)
    if upcoming_only:
        stmt = stmt.where(Appointment.ends_at >= dt.datetime.now(dt.UTC))
    if mine and principal.user_id:
        stmt = stmt.where(Appointment.agent_user_id == principal.user_id)
    elif agent_user_id is not None:
        stmt = stmt.where(Appointment.agent_user_id == agent_user_id)
    if lead_id is not None:
        stmt = stmt.where(Appointment.lead_id == lead_id)

    rows = await db.scalars(stmt.order_by(Appointment.starts_at).limit(limit))
    return [AppointmentOut.model_validate(row) for row in rows]


@router.post(
    "",
    response_model=AppointmentOut,
    status_code=status.HTTP_201_CREATED,
    summary="Book a site visit",
)
async def create_appointment(
    payload: AppointmentCreate, principal: RequireAgent, org: CurrentOrg, db: Db
) -> AppointmentOut:
    lead = await db.scalar(select(Lead).where(Lead.id == payload.lead_id))
    if lead is None:
        raise NotFoundError("Lead not found.")

    appointment = await book_visit(
        db,
        org,
        lead,
        starts_at=payload.starts_at,
        duration_minutes=payload.duration_minutes,
        agent_user_id=payload.agent_user_id,
        property_id=payload.property_id,
        channel=payload.channel,
        notes=payload.notes,
    )
    if payload.meeting_point:
        appointment.meeting_point = payload.meeting_point

    db.add(
        record_activity(
            lead,
            kind="visit_booked",
            summary=f"Visit booked for {appointment.starts_at.isoformat()}",
            actor_label=principal.label,
            actor_user_id=principal.user_id,
            payload={"appointment_id": str(appointment.id)},
        )
    )
    await db.commit()
    await db.refresh(appointment)
    return AppointmentOut.model_validate(appointment)


@router.get("/{appointment_id}", response_model=AppointmentOut, summary="Fetch a visit")
async def read_appointment(
    appointment_id: uuid.UUID, principal: RequireAgent, db: Db
) -> AppointmentOut:
    appointment = await db.scalar(
        select(Appointment).where(Appointment.id == appointment_id)
    )
    if appointment is None:
        raise NotFoundError("Appointment not found.")
    return AppointmentOut.model_validate(appointment)


@router.post(
    "/{appointment_id}/reschedule",
    response_model=AppointmentOut,
    summary="Move a visit to another time",
)
async def reschedule(
    appointment_id: uuid.UUID,
    payload: AppointmentReschedule,
    principal: RequireAgent,
    org: CurrentOrg,
    db: Db,
) -> AppointmentOut:
    appointment = await db.scalar(
        select(Appointment).where(Appointment.id == appointment_id)
    )
    if appointment is None:
        raise NotFoundError("Appointment not found.")

    moved = await reschedule_visit(db, org, appointment, starts_at=payload.starts_at)
    await db.commit()
    await db.refresh(moved)
    return AppointmentOut.model_validate(moved)


@router.post(
    "/{appointment_id}/cancel",
    response_model=AppointmentOut,
    summary="Cancel a visit",
)
async def cancel(
    appointment_id: uuid.UUID,
    payload: AppointmentCancel,
    principal: RequireAgent,
    db: Db,
) -> AppointmentOut:
    appointment = await db.scalar(
        select(Appointment).where(Appointment.id == appointment_id)
    )
    if appointment is None:
        raise NotFoundError("Appointment not found.")

    await cancel_visit(db, appointment, reason=payload.reason)
    lead = await db.scalar(select(Lead).where(Lead.id == appointment.lead_id))
    if lead is not None:
        db.add(
            record_activity(
                lead,
                kind="visit_cancelled",
                summary=payload.reason or "Visit cancelled",
                actor_label=principal.label,
                actor_user_id=principal.user_id,
            )
        )
    await db.commit()
    await db.refresh(appointment)
    return AppointmentOut.model_validate(appointment)


@router.post(
    "/{appointment_id}/outcome",
    response_model=AppointmentOut,
    summary="Record what happened at a visit",
)
async def record_outcome(
    appointment_id: uuid.UUID,
    payload: AppointmentOutcome,
    principal: RequireAgent,
    db: Db,
) -> AppointmentOut:
    if payload.status not in {AppointmentStatus.COMPLETED, AppointmentStatus.NO_SHOW}:
        raise ValidationError(
            "An outcome must be either 'completed' or 'no_show'.",
            code="invalid_outcome",
        )

    appointment = await db.scalar(
        select(Appointment).where(Appointment.id == appointment_id)
    )
    if appointment is None:
        raise NotFoundError("Appointment not found.")
    if appointment.status is AppointmentStatus.CANCELLED:
        raise ConflictError(
            "A cancelled visit has no outcome to record.", code="visit_cancelled"
        )

    appointment.status = payload.status
    appointment.outcome = payload.feedback

    lead = await db.scalar(select(Lead).where(Lead.id == appointment.lead_id))
    if lead is not None:
        lead.last_activity_at = dt.datetime.now(dt.UTC)
        db.add(
            record_activity(
                lead,
                kind=f"visit_{payload.status}",
                summary=f"Visit marked {payload.status}",
                actor_label=principal.label,
                actor_user_id=principal.user_id,
                payload=payload.feedback,
            )
        )
    await db.commit()
    await db.refresh(appointment)
    return AppointmentOut.model_validate(appointment)


# --- Agent working hours ----------------------------------------------------


@router.get(
    "/availability/rules",
    response_model=list[AvailabilityRuleIn],
    summary="List agents' working hours",
)
async def list_availability_rules(
    principal: RequireAgent, db: Db
) -> list[AvailabilityRuleIn]:
    rows = await db.scalars(
        select(AgentAvailability).order_by(
            AgentAvailability.user_id, AgentAvailability.weekday
        )
    )
    return [
        AvailabilityRuleIn(
            user_id=row.user_id,
            weekday=row.weekday,
            start_time=row.start_time,
            end_time=row.end_time,
            is_active=row.is_active,
        )
        for row in rows
    ]


@router.put(
    "/availability/rules",
    response_model=Message,
    summary="Replace an agent's working hours",
)
async def set_availability_rules(
    rules: list[AvailabilityRuleIn], principal: RequireManager, db: Db
) -> Message:
    """Replaces every rule for the agents named in the payload.

    A full replacement rather than a patch: partial edits to a weekly
    timetable are how agents end up with two overlapping Tuesday windows.
    """
    if not rules:
        raise ValidationError("Send at least one availability rule.")
    for rule in rules:
        if rule.end_time <= rule.start_time:
            raise ValidationError(
                f"Weekday {rule.weekday}: end_time must be after start_time.",
                code="invalid_window",
            )

    user_ids = {rule.user_id for rule in rules}
    known = {
        user.id
        for user in await db.scalars(
            select(User).where(
                User.id.in_(user_ids),
                User.role.in_(VISIT_CAPABLE_ROLES),
            )
        )
    }
    if missing := user_ids - known:
        raise NotFoundError(
            f"Not bookable users of this organisation: "
            f"{', '.join(str(u) for u in missing)}",
            code="unknown_agents",
        )

    existing = await db.scalars(
        select(AgentAvailability).where(AgentAvailability.user_id.in_(user_ids))
    )
    for row in existing:
        await db.delete(row)
    await db.flush()

    for rule in rules:
        db.add(AgentAvailability(org_id=principal.org_id, **rule.model_dump()))
    await db.commit()
    return Message(
        message=f"Set {len(rules)} availability rule(s) for {len(user_ids)} agent(s)."
    )


@router.get("/calendar/load", summary="Visit load per agent")
async def calendar_load(
    principal: RequireAgent,
    db: Db,
    days: Annotated[int, Query(ge=1, le=60)] = 14,
) -> dict:
    now = dt.datetime.now(dt.UTC)
    rows = (
        await db.execute(
            select(Appointment.agent_user_id, Appointment.status, func.count(Appointment.id))
            .where(
                Appointment.starts_at >= now,
                Appointment.starts_at <= now + dt.timedelta(days=days),
            )
            .group_by(Appointment.agent_user_id, Appointment.status)
        )
    ).all()

    names = {
        user.id: user.full_name
        for user in await db.scalars(select(User).where(User.id.in_([r[0] for r in rows if r[0]])))
    }
    load: dict[str, dict[str, int]] = {}
    for agent_id, visit_status, count in rows:
        key = names.get(agent_id, "unassigned")
        load.setdefault(key, {})[str(visit_status)] = int(count)
    return {"window_days": days, "by_agent": load}
