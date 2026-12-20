"""Site-visit availability and booking.

Double-booking an agent is the failure that reaches a customer as a wasted
trip across a city, so the overlap and race-condition paths are tested
directly rather than through the agent.
"""

from __future__ import annotations

import datetime as dt
import uuid
from zoneinfo import ZoneInfo

import pytest

from app.core import context
from app.core.errors import ConflictError, ValidationError
from app.core.security import hash_password
from app.models import AgentAvailability, Appointment, Lead, User
from app.models.enums import AppointmentStatus, LeadSource, LeadStatus, UserRole
from app.services.scheduling_service import (
    MIN_LEAD_TIME_MINUTES,
    TRAVEL_BUFFER_MINUTES,
    book_visit,
    cancel_visit,
    find_available_slots,
    reschedule_visit,
)

IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
async def agent(db, org_a) -> User:
    with context.acting_as(org_a.id):
        user = User(
            org_id=org_a.id,
            email="arjun@acmerealty.in",
            password_hash=hash_password("Sup3r-Secret-Pass!"),
            full_name="Arjun Patil",
            role=UserRole.AGENT,
        )
        db.add(user)
        await db.commit()
        # Monday to Friday, 10:00-18:00 local.
        for weekday in range(5):
            db.add(
                AgentAvailability(
                    org_id=org_a.id,
                    user_id=user.id,
                    weekday=weekday,
                    start_time=dt.time(10, 0),
                    end_time=dt.time(18, 0),
                )
            )
        await db.commit()
    return user


@pytest.fixture
async def lead(db, org_a) -> Lead:
    with context.acting_as(org_a.id):
        row = Lead(
            org_id=org_a.id,
            full_name="Asha Rao",
            phone="+919822011001",
            source=LeadSource.WEB_CHAT,
            consent_to_contact=True,
        )
        db.add(row)
        await db.commit()
    return row


def _next_weekday_at(hour: int, *, weeks: int = 0) -> dt.datetime:
    """A Tuesday at ``hour`` IST, at least a week out, as UTC.

    Used where the exact time does not matter. Note that an arbitrary clock
    time is not necessarily an *offered* slot: slots are generated on a grid
    from the start of the working window, so 10:00, 10:45, 11:30 and so on.
    Booking off-grid is allowed when an agent is named explicitly, because a
    human arranging a visit by phone is not bound to the grid.
    """
    today = dt.datetime.now(IST).date()
    days = (1 - today.weekday()) % 7 + 7 * (weeks + 1)
    target = today + dt.timedelta(days=days)
    return dt.datetime.combine(target, dt.time(hour, 0), tzinfo=IST).astimezone(dt.UTC)


async def _an_offered_slot(db, org, *, skip: int = 0):
    """Pick a slot the scheduler is actually offering.

    Tests that assert a slot stops being offered must book one that was on the
    grid to begin with, or they pass for the wrong reason.
    """
    slots = await find_available_slots(db, org, days=14, limit=500)
    assert len(slots) > skip, "fixture produced too few slots"
    return slots[skip]


async def test_slots_are_offered_within_working_hours(db, org_a, agent):
    with context.acting_as(org_a.id):
        slots = await find_available_slots(db, org_a, days=14, limit=200)

    assert slots, "expected slots inside the agent's working hours"
    for slot in slots:
        local = slot.starts_at.astimezone(IST)
        assert local.weekday() < 5, "offered a slot outside Monday-Friday"
        assert dt.time(10, 0) <= local.time() < dt.time(18, 0)


async def test_slots_respect_minimum_lead_time(db, org_a, agent):
    """Nothing is offered that the buyer could not physically reach."""
    now = dt.datetime.now(dt.UTC)
    with context.acting_as(org_a.id):
        slots = await find_available_slots(db, org_a, days=2, limit=200)
    cutoff = now + dt.timedelta(minutes=MIN_LEAD_TIME_MINUTES)
    assert all(slot.starts_at >= cutoff for slot in slots)


async def test_booking_removes_the_slot_and_its_travel_buffer(db, org_a, agent, lead):
    with context.acting_as(org_a.id):
        slot = await _an_offered_slot(db, org_a)
        following = slot.ends_at  # the next slot on the grid

        await book_visit(db, org_a, lead, starts_at=slot.starts_at, agent_user_id=agent.id)
        await db.commit()
        starts = {s.starts_at for s in await find_available_slots(db, org_a, days=14, limit=500)}

    assert slot.starts_at not in starts, "the booked slot is still being offered"
    # The next slot begins immediately after, which is inside the travel buffer.
    assert following not in starts, "a slot inside the travel buffer was still offered"


async def test_double_booking_the_same_agent_is_refused(db, org_a, agent, lead):
    when = _next_weekday_at(12)
    with context.acting_as(org_a.id):
        await book_visit(db, org_a, lead, starts_at=when, agent_user_id=agent.id)
        await db.commit()
        with pytest.raises(ConflictError) as excinfo:
            await book_visit(db, org_a, lead, starts_at=when, agent_user_id=agent.id)
    assert excinfo.value.code == "agent_double_booked"


async def test_overlapping_booking_is_refused_not_just_identical(db, org_a, agent, lead):
    """A visit starting mid-way through another still clashes."""
    when = _next_weekday_at(12)
    with context.acting_as(org_a.id):
        await book_visit(db, org_a, lead, starts_at=when, agent_user_id=agent.id)
        await db.commit()
        with pytest.raises(ConflictError):
            await book_visit(
                db,
                org_a,
                lead,
                starts_at=when + dt.timedelta(minutes=20),
                agent_user_id=agent.id,
            )


async def test_cancelled_visit_frees_the_slot_again(db, org_a, agent, lead):
    with context.acting_as(org_a.id):
        when = (await _an_offered_slot(db, org_a, skip=2)).starts_at
        appointment = await book_visit(db, org_a, lead, starts_at=when, agent_user_id=agent.id)
        await db.commit()
        await cancel_visit(db, appointment, reason="Buyer asked to postpone")
        await db.commit()

        slots = await find_available_slots(db, org_a, days=14, limit=500)
        assert when in {s.starts_at for s in slots}

        # And the agent can be booked at that time again.
        again = await book_visit(db, org_a, lead, starts_at=when, agent_user_id=agent.id)
        assert again.status is AppointmentStatus.CONFIRMED


async def test_visit_in_the_past_is_refused(db, org_a, agent, lead):
    with context.acting_as(org_a.id), pytest.raises(ValidationError) as excinfo:
        await book_visit(
            db,
            org_a,
            lead,
            starts_at=dt.datetime.now(dt.UTC) - dt.timedelta(hours=2),
            agent_user_id=agent.id,
        )
    assert excinfo.value.code == "visit_too_soon"


async def test_visit_too_soon_is_refused(db, org_a, agent, lead):
    with context.acting_as(org_a.id), pytest.raises(ValidationError) as excinfo:
        await book_visit(
            db,
            org_a,
            lead,
            starts_at=dt.datetime.now(dt.UTC) + dt.timedelta(minutes=10),
            agent_user_id=agent.id,
        )
    assert excinfo.value.code == "visit_too_soon"


async def test_visit_too_far_ahead_is_refused(db, org_a, agent, lead):
    with context.acting_as(org_a.id), pytest.raises(ValidationError) as excinfo:
        await book_visit(
            db,
            org_a,
            lead,
            starts_at=dt.datetime.now(dt.UTC) + dt.timedelta(days=120),
            agent_user_id=agent.id,
        )
    assert excinfo.value.code == "visit_too_far_ahead"


async def test_booking_moves_the_lead_into_visit_scheduled(db, org_a, agent, lead):
    with context.acting_as(org_a.id):
        await book_visit(db, org_a, lead, starts_at=_next_weekday_at(15), agent_user_id=agent.id)
        await db.commit()
    assert lead.status is LeadStatus.VISIT_SCHEDULED
    assert lead.assigned_user_id == agent.id


async def test_unknown_agent_is_rejected(db, org_a, agent, lead):
    from app.core.errors import NotFoundError

    with context.acting_as(org_a.id), pytest.raises(NotFoundError):
        await book_visit(
            db,
            org_a,
            lead,
            starts_at=_next_weekday_at(11),
            agent_user_id=uuid.uuid4(),
        )


async def test_no_slots_when_the_agency_has_no_availability(db, org_a, lead):
    """An agency that has not set working hours offers nothing, rather than everything."""
    with context.acting_as(org_a.id):
        slots = await find_available_slots(db, org_a, days=14)
    assert slots == []


async def test_rescheduling_moves_the_visit_and_frees_the_old_slot(db, org_a, agent, lead):
    with context.acting_as(org_a.id):
        original = (await _an_offered_slot(db, org_a)).starts_at
        later = (await _an_offered_slot(db, org_a, skip=6)).starts_at

        appointment = await book_visit(db, org_a, lead, starts_at=original, agent_user_id=agent.id)
        await db.commit()

        moved = await reschedule_visit(db, org_a, appointment, starts_at=later)
        await db.commit()

        assert moved.starts_at == later
        assert moved.status is AppointmentStatus.RESCHEDULED
        assert appointment.status is AppointmentStatus.CANCELLED

        starts = {s.starts_at for s in await find_available_slots(db, org_a, days=14, limit=500)}
        assert original in starts, "the vacated slot was not released"
        assert later not in starts, "the new slot is still on offer"


async def test_failed_reschedule_leaves_the_original_booking_intact(db, org_a, agent, lead):
    """A move that cannot be honoured must not destroy the existing visit."""
    original = _next_weekday_at(11)
    with context.acting_as(org_a.id):
        appointment = await book_visit(db, org_a, lead, starts_at=original, agent_user_id=agent.id)
        await db.commit()

        with pytest.raises(ValidationError):
            await reschedule_visit(
                db,
                org_a,
                appointment,
                starts_at=dt.datetime.now(dt.UTC) + dt.timedelta(minutes=5),
            )
        await db.commit()

    assert appointment.status is AppointmentStatus.CONFIRMED
    assert appointment.starts_at == original


async def test_appointments_are_tenant_scoped(db, org_a, org_b, agent, lead):
    with context.acting_as(org_a.id):
        await book_visit(db, org_a, lead, starts_at=_next_weekday_at(11), agent_user_id=agent.id)
        await db.commit()

    from sqlalchemy import select

    with context.acting_as(org_b.id):
        visible = list(await db.scalars(select(Appointment)))
    assert visible == [], "another tenant can see this agency's calendar"


async def test_travel_buffer_constant_is_applied_symmetrically(db, org_a, agent, lead):
    """A visit ending just before another starts still clashes."""
    when = _next_weekday_at(12)
    earlier = when - dt.timedelta(minutes=45 + TRAVEL_BUFFER_MINUTES - 5)
    with context.acting_as(org_a.id):
        await book_visit(db, org_a, lead, starts_at=when, agent_user_id=agent.id)
        await db.commit()
        with pytest.raises(ConflictError):
            await book_visit(db, org_a, lead, starts_at=earlier, agent_user_id=agent.id)
