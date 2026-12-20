"""Lead pipeline endpoints."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Annotated

from fastapi import APIRouter, Query, status
from sqlalchemy import func, or_, select

from app.api.deps import Db, RequireAgent, RequireManager
from app.core.errors import ConflictError, NotFoundError
from app.core.logging import get_logger
from app.models import Appointment, Lead, LeadActivity, User
from app.models.enums import LeadSource, LeadStatus, LeadTemperature
from app.schemas.common import Page
from app.schemas.lead import (
    LeadActivityOut,
    LeadCreate,
    LeadDetail,
    LeadOut,
    LeadUpdate,
)
from app.services.lead_service import (
    apply_score,
    assign_lead,
    find_lead_by_contact,
    record_activity,
    update_requirement,
)

router = APIRouter(prefix="/v1/leads", tags=["leads"])
logger = get_logger(__name__)


@router.get("", response_model=Page[LeadOut], summary="List and filter leads")
async def list_leads(
    principal: RequireAgent,
    db: Db,
    lead_status: Annotated[LeadStatus | None, Query(alias="status")] = None,
    temperature: Annotated[LeadTemperature | None, Query()] = None,
    assigned_user_id: Annotated[uuid.UUID | None, Query()] = None,
    source: Annotated[LeadSource | None, Query()] = None,
    min_score: Annotated[int | None, Query(ge=0, le=100)] = None,
    search: Annotated[str | None, Query(max_length=120)] = None,
    mine: Annotated[bool, Query(description="Only leads assigned to you.")] = False,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[LeadOut]:
    stmt = select(Lead)
    count_stmt = select(func.count()).select_from(Lead)

    def both(clause):
        nonlocal stmt, count_stmt
        stmt = stmt.where(clause)
        count_stmt = count_stmt.where(clause)

    if lead_status is not None:
        both(Lead.status == lead_status)
    if temperature is not None:
        both(Lead.temperature == temperature)
    if source is not None:
        both(Lead.source == source)
    if min_score is not None:
        both(Lead.score >= min_score)
    if mine and principal.user_id:
        both(Lead.assigned_user_id == principal.user_id)
    elif assigned_user_id is not None:
        both(Lead.assigned_user_id == assigned_user_id)
    if search:
        term = f"%{search.strip()}%"
        both(
            or_(
                Lead.full_name.ilike(term),
                Lead.phone.ilike(term),
                Lead.email.ilike(term),
            )
        )

    rows = await db.scalars(
        # Hottest first: the pipeline view exists to decide who to call next.
        stmt.order_by(Lead.score.desc(), Lead.last_activity_at.desc().nullslast())
        .limit(limit)
        .offset(offset)
    )
    total = await db.scalar(count_stmt)
    return Page[LeadOut](
        items=[LeadOut.model_validate(row) for row in rows],
        total=int(total or 0),
        limit=limit,
        offset=offset,
    )


@router.post(
    "",
    response_model=LeadOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create a lead",
)
async def create_lead(payload: LeadCreate, principal: RequireAgent, db: Db) -> LeadOut:
    if payload.phone or payload.email:
        existing = await find_lead_by_contact(db, phone=payload.phone, email=payload.email)
        if existing is not None:
            raise ConflictError(
                f"A lead with that contact already exists ({existing.display_name}).",
                code="lead_exists",
                details={"lead_id": str(existing.id)},
            )

    lead = Lead(org_id=principal.org_id, **payload.model_dump())
    if payload.consent_to_contact:
        lead.consent_recorded_at = dt.datetime.now(dt.UTC)
    lead.last_activity_at = dt.datetime.now(dt.UTC)
    db.add(lead)
    await db.flush()

    apply_score(lead)
    agent = await assign_lead(db, lead)
    db.add(
        record_activity(
            lead,
            kind="lead_created",
            summary=f"Lead created via {payload.source}",
            actor_label=principal.label,
            actor_user_id=principal.user_id,
            payload={"assigned_to": agent.full_name if agent else None},
        )
    )
    await db.commit()
    await db.refresh(lead)
    return LeadOut.model_validate(lead)


@router.get("/{lead_id}", response_model=LeadDetail, summary="Fetch a lead with its history")
async def read_lead(lead_id: uuid.UUID, principal: RequireAgent, db: Db) -> LeadDetail:
    lead = await db.scalar(select(Lead).where(Lead.id == lead_id))
    if lead is None:
        raise NotFoundError("Lead not found.")

    activities = await db.scalars(
        select(LeadActivity)
        .where(LeadActivity.lead_id == lead_id)
        .order_by(LeadActivity.created_at.desc())
        .limit(50)
    )
    appointments = await db.scalars(
        select(Appointment)
        .where(Appointment.lead_id == lead_id)
        .order_by(Appointment.starts_at.desc())
        .limit(20)
    )
    return LeadDetail(
        lead=LeadOut.model_validate(lead),
        activities=[LeadActivityOut.model_validate(a) for a in activities],
        appointments=[
            {
                "id": str(a.id),
                "starts_at": a.starts_at.isoformat(),
                "ends_at": a.ends_at.isoformat(),
                "status": str(a.status),
                "property_id": str(a.property_id) if a.property_id else None,
                "agent_user_id": str(a.agent_user_id) if a.agent_user_id else None,
            }
            for a in appointments
        ],
    )


@router.patch("/{lead_id}", response_model=LeadOut, summary="Update a lead")
async def update_lead(
    lead_id: uuid.UUID, payload: LeadUpdate, principal: RequireAgent, db: Db
) -> LeadOut:
    lead = await db.scalar(select(Lead).where(Lead.id == lead_id))
    if lead is None:
        raise NotFoundError("Lead not found.")

    changes = payload.model_dump(exclude_unset=True)

    # Reassignment and status are set directly; requirement fields go through
    # update_requirement so lists accumulate instead of being replaced.
    if "assigned_user_id" in changes:
        new_owner = changes.pop("assigned_user_id")
        if new_owner is not None:
            owner = await db.scalar(select(User).where(User.id == new_owner))
            if owner is None:
                raise NotFoundError("That user does not exist.", code="assignee_not_found")
        lead.assigned_user_id = new_owner
        lead.assigned_at = dt.datetime.now(dt.UTC) if new_owner else None

    if (new_status := changes.pop("status", None)) is not None:
        lead.status = new_status
    if (dnd := changes.pop("do_not_disturb", None)) is not None:
        lead.do_not_disturb = dnd
    if (reason := changes.pop("lost_reason", None)) is not None:
        lead.lost_reason = reason

    changed = update_requirement(lead, changes) if changes else []
    score = apply_score(lead)

    db.add(
        record_activity(
            lead,
            kind="lead_updated",
            summary=f"Updated by {principal.label}",
            actor_label=principal.label,
            actor_user_id=principal.user_id,
            payload={"changed": changed, "score": score},
        )
    )
    await db.commit()
    await db.refresh(lead)
    return LeadOut.model_validate(lead)


@router.post(
    "/{lead_id}/rescore",
    response_model=LeadOut,
    summary="Recompute a lead's score",
)
async def rescore_lead(lead_id: uuid.UUID, principal: RequireManager, db: Db) -> LeadOut:
    """Useful after changing the scoring weights."""
    lead = await db.scalar(select(Lead).where(Lead.id == lead_id))
    if lead is None:
        raise NotFoundError("Lead not found.")
    apply_score(lead)
    await db.commit()
    await db.refresh(lead)
    return LeadOut.model_validate(lead)


@router.get(
    "/pipeline/summary",
    summary="Counts and value by pipeline stage",
)
async def pipeline_summary(principal: RequireAgent, db: Db) -> dict:
    rows = (
        await db.execute(
            select(
                Lead.status,
                func.count(Lead.id),
                func.coalesce(func.avg(Lead.score), 0.0),
                func.coalesce(func.sum(Lead.budget_max), 0.0),
            ).group_by(Lead.status)
        )
    ).all()

    by_status = {
        str(status_value): {
            "leads": int(count),
            "mean_score": round(float(mean_score), 1),
            # Indicative only: a budget ceiling is what the buyer said, not a
            # forecast, and summing ceilings across a pipeline overstates it.
            "budget_ceiling_total": round(float(budget_total), 2),
        }
        for status_value, count, mean_score, budget_total in rows
    }
    temperatures = (
        await db.execute(
            select(Lead.temperature, func.count(Lead.id)).group_by(Lead.temperature)
        )
    ).all()

    return {
        "by_status": by_status,
        "by_temperature": {str(t): int(c) for t, c in temperatures},
        "total_leads": sum(entry["leads"] for entry in by_status.values()),
    }
