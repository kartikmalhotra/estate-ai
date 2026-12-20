"""Lead scoring, requirement accumulation and assignment.

Scoring is a transparent rule set rather than a model judgement. A broker has
to be able to ask "why is this lead 80 and that one 40", answer it, and argue
with the weights — none of which is possible if the number came out of a
prompt. The model's job is to *find* the facts; the weighting of those facts
is a business decision that belongs in code.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.models import Lead, LeadActivity, User
from app.models.enums import (
    FinancingMode,
    LeadStatus,
    LeadTemperature,
    PurchasePurpose,
    UserRole,
)

logger = get_logger(__name__)

# Who a lead may be assigned to. Viewers are excluded; everyone else can own a
# lead, because a two-person brokerage has no dedicated agent role.
ASSIGNABLE_ROLES = (
    UserRole.AGENT,
    UserRole.MANAGER,
    UserRole.ADMIN,
    UserRole.OWNER,
)


@dataclass(frozen=True, slots=True)
class ScoreWeights:
    """How much each signal is worth, out of 100.

    Timeline dominates on purpose: across the funnel, when someone intends to
    transact predicts conversion far better than how much they say they will
    spend.
    """

    timeline: int = 30
    budget: int = 20
    location: int = 15
    contactable: int = 15
    configuration: int = 10
    financing: int = 5
    purpose: int = 5


WEIGHTS = ScoreWeights()

HOT_THRESHOLD = 70
WARM_THRESHOLD = 40


def score_lead(lead: Lead, weights: ScoreWeights = WEIGHTS) -> tuple[int, dict[str, Any]]:
    """Return a 0-100 score and the per-signal breakdown behind it."""
    breakdown: dict[str, Any] = {}

    # --- Timeline ---------------------------------------------------------
    months = lead.timeline_months
    if months is None:
        timeline = 0
        timeline_note = "not stated"
    elif months <= 1:
        timeline = weights.timeline
        timeline_note = "within a month"
    elif months <= 3:
        timeline = int(weights.timeline * 0.85)
        timeline_note = "within a quarter"
    elif months <= 6:
        timeline = int(weights.timeline * 0.6)
        timeline_note = "within six months"
    elif months <= 12:
        timeline = int(weights.timeline * 0.35)
        timeline_note = "within a year"
    else:
        timeline = int(weights.timeline * 0.15)
        timeline_note = "beyond a year"
    breakdown["timeline"] = {"points": timeline, "of": weights.timeline, "note": timeline_note}

    # --- Budget -----------------------------------------------------------
    if lead.budget_max:
        # A range is a better signal than a ceiling: it means they have
        # thought about it rather than named the largest number they can.
        budget = weights.budget if lead.budget_min else int(weights.budget * 0.75)
        budget_note = "range given" if lead.budget_min else "ceiling only"
    else:
        budget = 0
        budget_note = "not stated"
    breakdown["budget"] = {"points": budget, "of": weights.budget, "note": budget_note}

    # --- Location ---------------------------------------------------------
    if lead.preferred_localities:
        location = weights.location
        location_note = "localities named"
    elif lead.preferred_cities:
        location = int(weights.location * 0.6)
        location_note = "city only"
    else:
        location = 0
        location_note = "not stated"
    breakdown["location"] = {"points": location, "of": weights.location, "note": location_note}

    # --- Contactability ---------------------------------------------------
    reachable = bool(lead.phone or lead.email)
    if reachable and lead.consent_to_contact and not lead.do_not_disturb:
        contactable = weights.contactable
        contact_note = "reachable with consent"
    elif reachable:
        contactable = int(weights.contactable * 0.4)
        contact_note = "reachable, no consent on record"
    else:
        contactable = 0
        contact_note = "no contact details"
    breakdown["contactable"] = {
        "points": contactable,
        "of": weights.contactable,
        "note": contact_note,
    }

    # --- Configuration ----------------------------------------------------
    config = 0
    if lead.bedrooms_min:
        config += int(weights.configuration * 0.6)
    if lead.property_types:
        config += weights.configuration - int(weights.configuration * 0.6)
    breakdown["configuration"] = {
        "points": config,
        "of": weights.configuration,
        "note": "specified" if config else "not stated",
    }

    # --- Financing --------------------------------------------------------
    financing = (
        weights.financing
        if lead.financing in {FinancingMode.HOME_LOAN, FinancingMode.SELF_FUNDED}
        else 0
    )
    breakdown["financing"] = {
        "points": financing,
        "of": weights.financing,
        "note": str(lead.financing),
    }

    # --- Purpose ----------------------------------------------------------
    purpose = weights.purpose if lead.purpose is not PurchasePurpose.UNKNOWN else 0
    breakdown["purpose"] = {"points": purpose, "of": weights.purpose, "note": str(lead.purpose)}

    total = min(
        100,
        timeline + budget + location + contactable + config + financing + purpose,
    )
    breakdown["total"] = total
    breakdown["scored_at"] = dt.datetime.now(dt.UTC).isoformat()
    return total, breakdown


def temperature_for(score: int) -> LeadTemperature:
    if score >= HOT_THRESHOLD:
        return LeadTemperature.HOT
    if score >= WARM_THRESHOLD:
        return LeadTemperature.WARM
    return LeadTemperature.COLD


def apply_score(lead: Lead) -> int:
    """Recompute and store the score. Call after any requirement change."""
    score, breakdown = score_lead(lead)
    lead.score = score
    lead.score_breakdown = breakdown
    lead.temperature = temperature_for(score)
    return score


# --- Requirement accumulation ---------------------------------------------

_LIST_FIELDS = {
    "preferred_cities",
    "preferred_localities",
    "property_types",
    "must_have_amenities",
}
_SCALAR_FIELDS = {
    "full_name", "phone", "email", "budget_min", "budget_max",
    "bedrooms_min", "timeline_months",
}
_ENUM_FIELDS = {"purpose": PurchasePurpose, "financing": FinancingMode}


def update_requirement(lead: Lead, updates: dict[str, Any]) -> list[str]:
    """Merge newly learned facts into the lead, returning what changed.

    Lists accumulate rather than replace: a buyer who mentions Baner in one
    turn and Aundh in the next is interested in both, and a conversational
    agent that overwrote the first would keep losing context.
    """
    changed: list[str] = []

    for name in _SCALAR_FIELDS:
        if name not in updates:
            continue
        value = updates[name]
        if value in (None, ""):
            continue
        if getattr(lead, name) != value:
            setattr(lead, name, value)
            changed.append(name)

    for name in _LIST_FIELDS:
        incoming = updates.get(name)
        if not incoming:
            continue
        if isinstance(incoming, str):
            incoming = [incoming]
        existing = list(getattr(lead, name) or [])
        lowered = {str(v).strip().lower() for v in existing}
        added = [
            str(v).strip()
            for v in incoming
            if str(v).strip() and str(v).strip().lower() not in lowered
        ]
        if added:
            setattr(lead, name, [*existing, *added])
            changed.append(name)

    for name, enum_class in _ENUM_FIELDS.items():
        if name not in updates or updates[name] in (None, ""):
            continue
        try:
            value = enum_class(str(updates[name]))
        except ValueError:
            continue
        if getattr(lead, name) != value:
            setattr(lead, name, value)
            changed.append(name)

    # Consent is recorded, never inferred, and never silently revoked here.
    if updates.get("consent_to_contact") is True and not lead.consent_to_contact:
        lead.consent_to_contact = True
        lead.consent_recorded_at = dt.datetime.now(dt.UTC)
        changed.append("consent_to_contact")

    if notes := updates.get("notes"):
        addition = str(notes).strip()
        if addition and addition not in (lead.notes or ""):
            lead.notes = f"{lead.notes}\n{addition}".strip() if lead.notes else addition
            changed.append("notes")

    if changed:
        lead.last_activity_at = dt.datetime.now(dt.UTC)
        if lead.status is LeadStatus.NEW:
            lead.status = LeadStatus.CONTACTED
    return changed


def record_activity(
    lead: Lead,
    *,
    kind: str,
    summary: str,
    actor_label: str = "assistant",
    actor_user_id: uuid.UUID | None = None,
    payload: dict[str, Any] | None = None,
) -> LeadActivity:
    return LeadActivity(
        org_id=lead.org_id,
        lead_id=lead.id,
        kind=kind,
        summary=summary[:2000],
        actor_label=actor_label,
        actor_user_id=actor_user_id,
        payload=payload or {},
    )


# --- Lookup and assignment -------------------------------------------------


def normalise_phone(phone: str | None) -> str | None:
    """Reduce a phone number to a comparable form.

    Indian numbers arrive as +919822011001, 919822011001, 09822011001 and
    9822011001; all four are the same person, and deduplication has to see
    that or every inbound channel creates a new lead.
    """
    if not phone:
        return None
    digits = "".join(c for c in str(phone) if c.isdigit())
    if len(digits) > 10:
        digits = digits[-10:]
    return digits or None


async def find_lead_by_contact(
    db: AsyncSession, *, phone: str | None = None, email: str | None = None
) -> Lead | None:
    """Match an inbound contact to an existing lead."""
    if normalised := normalise_phone(phone):
        # Compare on the last ten digits so stored formats do not matter.
        candidates = await db.scalars(select(Lead).where(Lead.phone.isnot(None)))
        for candidate in candidates:
            if normalise_phone(candidate.phone) == normalised:
                return candidate
    if email:
        found = await db.scalar(
            select(Lead).where(func.lower(Lead.email) == email.strip().lower())
        )
        if found:
            return found
    return None


async def next_assignee(db: AsyncSession, org_id: uuid.UUID) -> User | None:
    """Pick the agent with the fewest open leads.

    Least-loaded rather than round-robin: round-robin keeps handing work to
    whoever is already behind.
    """
    open_statuses = (
        LeadStatus.NEW,
        LeadStatus.CONTACTED,
        LeadStatus.QUALIFIED,
        LeadStatus.VISIT_SCHEDULED,
        LeadStatus.NEGOTIATING,
    )
    agents = list(
        await db.scalars(
            select(User).where(
                User.is_active.is_(True),
                User.role.in_(ASSIGNABLE_ROLES),
            )
        )
    )
    if not agents:
        return None

    counts = dict(
        (
            await db.execute(
                select(Lead.assigned_user_id, func.count())
                .where(Lead.status.in_(open_statuses))
                .group_by(Lead.assigned_user_id)
            )
        ).all()
    )
    return min(agents, key=lambda agent: counts.get(agent.id, 0))


async def assign_lead(db: AsyncSession, lead: Lead) -> User | None:
    agent = await next_assignee(db, lead.org_id)
    if agent is not None:
        lead.assigned_user_id = agent.id
        lead.assigned_at = dt.datetime.now(dt.UTC)
    return agent
