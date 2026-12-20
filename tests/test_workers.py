"""Background jobs.

The worker runs unattended, so a failure here is silent until someone notices
a lead was never followed up. These tests cover the parts that are easy to get
wrong and impossible to spot in production: tenant re-establishment inside a
job, idempotency across repeated cron firings, and the consent rule that
decides whether a follow-up may be sent at all.
"""

from __future__ import annotations

import datetime as dt

import pytest
from sqlalchemy import select

from app.core import context
from app.core.security import hash_password
from app.models import AgentAvailability, Appointment, Lead, Task, User
from app.models.enums import (
    AppointmentStatus,
    LeadSource,
    LeadStatus,
    TaskKind,
    UserRole,
)
from app.workers.queue import (
    REMINDER_LEAD_HOURS,
    STALE_LEAD_DAYS,
    expire_overdue_visits,
    queue_stale_lead_followups,
    send_visit_reminders,
)


@pytest.fixture
def ctx() -> dict:
    """The arq job context. No gateway is needed by these jobs."""
    return {}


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
        for weekday in range(7):
            db.add(
                AgentAvailability(
                    org_id=org_a.id,
                    user_id=user.id,
                    weekday=weekday,
                    start_time=dt.time(9, 0),
                    end_time=dt.time(20, 0),
                )
            )
        await db.commit()
    return user


async def make_lead(db, org, **overrides) -> Lead:
    defaults = dict(
        org_id=org.id,
        full_name="Asha Rao",
        phone="+919822011001",
        source=LeadSource.WEB_CHAT,
        status=LeadStatus.CONTACTED,
        consent_to_contact=True,
        last_activity_at=dt.datetime.now(dt.UTC),
    )
    lead = Lead(**{**defaults, **overrides})
    with context.acting_as(org.id):
        db.add(lead)
        await db.commit()
    return lead


async def make_appointment(db, org, lead, agent, *, starts_in: dt.timedelta) -> Appointment:
    starts_at = dt.datetime.now(dt.UTC) + starts_in
    appointment = Appointment(
        org_id=org.id,
        lead_id=lead.id,
        agent_user_id=agent.id,
        starts_at=starts_at,
        ends_at=starts_at + dt.timedelta(minutes=45),
        status=AppointmentStatus.CONFIRMED,
    )
    with context.acting_as(org.id):
        db.add(appointment)
        await db.commit()
    return appointment


# --- Visit reminders -------------------------------------------------------


async def test_reminder_is_queued_for_an_upcoming_visit(db, org_a, agent, ctx):
    lead = await make_lead(db, org_a)
    appointment = await make_appointment(db, org_a, lead, agent, starts_in=dt.timedelta(hours=6))

    result = await send_visit_reminders(ctx)
    assert result["reminders_created"] == 1

    with context.acting_as(org_a.id):
        tasks = list(await db.scalars(select(Task).where(Task.kind == TaskKind.VISIT_REMINDER)))
        await db.refresh(appointment)
    assert len(tasks) == 1
    assert tasks[0].appointment_id == appointment.id
    assert tasks[0].autonomous is True
    assert appointment.reminder_sent_at is not None


async def test_reminder_is_not_queued_twice(db, org_a, agent, ctx):
    """Cron fires hourly; a lead must not be reminded every hour."""
    lead = await make_lead(db, org_a)
    await make_appointment(db, org_a, lead, agent, starts_in=dt.timedelta(hours=6))

    first = await send_visit_reminders(ctx)
    second = await send_visit_reminders(ctx)

    assert (first["reminders_created"], second["reminders_created"]) == (1, 0)
    with context.acting_as(org_a.id):
        tasks = list(await db.scalars(select(Task).where(Task.kind == TaskKind.VISIT_REMINDER)))
    assert len(tasks) == 1


async def test_visit_beyond_the_reminder_window_is_left_alone(db, org_a, agent, ctx):
    lead = await make_lead(db, org_a)
    await make_appointment(
        db, org_a, lead, agent, starts_in=dt.timedelta(hours=REMINDER_LEAD_HOURS + 12)
    )
    assert (await send_visit_reminders(ctx))["reminders_created"] == 0


async def test_cancelled_visit_gets_no_reminder(db, org_a, agent, ctx):
    lead = await make_lead(db, org_a)
    appointment = await make_appointment(db, org_a, lead, agent, starts_in=dt.timedelta(hours=4))
    with context.acting_as(org_a.id):
        appointment.status = AppointmentStatus.CANCELLED
        await db.commit()

    assert (await send_visit_reminders(ctx))["reminders_created"] == 0


async def test_reminders_stamp_the_right_tenant(db, org_a, org_b, agent, ctx):
    """A job that lost its tenant would write rows against the wrong org."""
    lead = await make_lead(db, org_a)
    await make_appointment(db, org_a, lead, agent, starts_in=dt.timedelta(hours=5))

    await send_visit_reminders(ctx)

    with context.acting_as(org_a.id):
        mine = list(await db.scalars(select(Task)))
    with context.acting_as(org_b.id):
        theirs = list(await db.scalars(select(Task)))

    assert len(mine) == 1
    assert mine[0].org_id == org_a.id
    assert theirs == []


# --- Stale lead re-engagement ---------------------------------------------


async def test_quiet_lead_is_queued_for_re_engagement(db, org_a, ctx):
    await make_lead(
        db,
        org_a,
        last_activity_at=dt.datetime.now(dt.UTC) - dt.timedelta(days=STALE_LEAD_DAYS + 3),
    )
    result = await queue_stale_lead_followups(ctx)
    assert result["tasks_created"] == 1

    with context.acting_as(org_a.id):
        tasks = list(await db.scalars(select(Task).where(Task.kind == TaskKind.REENGAGE)))
    assert len(tasks) == 1
    # A human decides whether to actually reach out.
    assert tasks[0].autonomous is False


async def test_lead_without_consent_is_never_chased(db, org_a, ctx):
    """Contacting someone who never opted in is a complaint, not a lead."""
    await make_lead(
        db,
        org_a,
        consent_to_contact=False,
        last_activity_at=dt.datetime.now(dt.UTC) - dt.timedelta(days=STALE_LEAD_DAYS + 10),
    )
    assert (await queue_stale_lead_followups(ctx))["tasks_created"] == 0


async def test_do_not_disturb_is_respected(db, org_a, ctx):
    await make_lead(
        db,
        org_a,
        do_not_disturb=True,
        last_activity_at=dt.datetime.now(dt.UTC) - dt.timedelta(days=STALE_LEAD_DAYS + 10),
    )
    assert (await queue_stale_lead_followups(ctx))["tasks_created"] == 0


async def test_closed_leads_are_not_chased(db, org_a, ctx):
    for status in (LeadStatus.WON, LeadStatus.LOST, LeadStatus.DISQUALIFIED):
        await make_lead(
            db,
            org_a,
            phone=f"+9198220{hash(status) % 100000:05d}",
            status=status,
            last_activity_at=dt.datetime.now(dt.UTC) - dt.timedelta(days=STALE_LEAD_DAYS + 5),
        )
    assert (await queue_stale_lead_followups(ctx))["tasks_created"] == 0


async def test_recently_active_lead_is_left_alone(db, org_a, ctx):
    await make_lead(db, org_a, last_activity_at=dt.datetime.now(dt.UTC) - dt.timedelta(days=2))
    assert (await queue_stale_lead_followups(ctx))["tasks_created"] == 0


async def test_re_engagement_is_deduplicated_within_the_window(db, org_a, ctx):
    """Running twice in one week must not queue the same nudge twice."""
    await make_lead(
        db,
        org_a,
        last_activity_at=dt.datetime.now(dt.UTC) - dt.timedelta(days=STALE_LEAD_DAYS + 3),
    )
    first = await queue_stale_lead_followups(ctx)
    second = await queue_stale_lead_followups(ctx)
    assert (first["tasks_created"], second["tasks_created"]) == (1, 0)


# --- Overdue visits --------------------------------------------------------


async def test_long_past_visit_is_closed_out_as_a_no_show(db, org_a, agent, ctx):
    lead = await make_lead(db, org_a)
    appointment = await make_appointment(
        db, org_a, lead, agent, starts_in=-dt.timedelta(days=2)
    )

    result = await expire_overdue_visits(ctx)
    assert result["visits_closed"] == 1

    with context.acting_as(org_a.id):
        await db.refresh(appointment)
        tasks = list(
            await db.scalars(select(Task).where(Task.kind == TaskKind.POST_VISIT_FEEDBACK))
        )
    # Not "completed": nobody has confirmed it actually happened.
    assert appointment.status is AppointmentStatus.NO_SHOW
    assert len(tasks) == 1
    assert tasks[0].autonomous is False


async def test_a_visit_that_just_ended_is_not_closed_yet(db, org_a, agent, ctx):
    """An agent needs a window to record the outcome themselves."""
    lead = await make_lead(db, org_a)
    await make_appointment(db, org_a, lead, agent, starts_in=-dt.timedelta(hours=1))
    assert (await expire_overdue_visits(ctx))["visits_closed"] == 0


async def test_already_completed_visit_is_untouched(db, org_a, agent, ctx):
    lead = await make_lead(db, org_a)
    appointment = await make_appointment(
        db, org_a, lead, agent, starts_in=-dt.timedelta(days=3)
    )
    with context.acting_as(org_a.id):
        appointment.status = AppointmentStatus.COMPLETED
        await db.commit()

    assert (await expire_overdue_visits(ctx))["visits_closed"] == 0
    with context.acting_as(org_a.id):
        await db.refresh(appointment)
    assert appointment.status is AppointmentStatus.COMPLETED


async def test_expiry_is_idempotent(db, org_a, agent, ctx):
    lead = await make_lead(db, org_a)
    await make_appointment(db, org_a, lead, agent, starts_in=-dt.timedelta(days=2))
    first = await expire_overdue_visits(ctx)
    second = await expire_overdue_visits(ctx)
    assert (first["visits_closed"], second["visits_closed"]) == (1, 0)


# --- Cross-tenant behaviour ------------------------------------------------


async def test_one_run_serves_every_tenant(db, org_a, org_b, agent, ctx):
    """The worker scans the platform, not one tenant at a time."""
    with context.acting_as(org_b.id):
        rival_agent = User(
            org_id=org_b.id,
            email="agent@rivalhomes.in",
            password_hash=hash_password("Sup3r-Secret-Pass!"),
            full_name="Rival Agent",
            role=UserRole.AGENT,
        )
        db.add(rival_agent)
        await db.commit()

    lead_a = await make_lead(db, org_a)
    lead_b = await make_lead(db, org_b, phone="+919800000999")
    await make_appointment(db, org_a, lead_a, agent, starts_in=dt.timedelta(hours=5))
    await make_appointment(db, org_b, lead_b, rival_agent, starts_in=dt.timedelta(hours=5))

    result = await send_visit_reminders(ctx)
    assert result["reminders_created"] == 2

    # And each row landed under its own tenant.
    with context.acting_as(org_a.id):
        assert len(list(await db.scalars(select(Task)))) == 1
    with context.acting_as(org_b.id):
        assert len(list(await db.scalars(select(Task)))) == 1


async def test_jobs_leave_no_tenant_bound_afterwards(db, org_a, agent, ctx):
    """A leaked tenant would silently scope the next job to the wrong org."""
    lead = await make_lead(db, org_a)
    await make_appointment(db, org_a, lead, agent, starts_in=dt.timedelta(hours=5))

    await send_visit_reminders(ctx)
    assert context.current_org_id() is None
