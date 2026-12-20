"""Background job definitions and the arq worker entry point.

Work lands here when it is too slow to hold a request open — OCR plus two
model passes over a forty-page deed is minutes, not milliseconds — or when it
is scheduled rather than triggered, like a visit reminder.

Every job re-establishes its tenant with ``acting_as`` before touching the
database. The worker itself has no ambient tenant, so a job that forgot would
read nothing rather than read everything; see ``app.db.base``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, ClassVar

from arq import cron
from arq.connections import RedisSettings
from sqlalchemy import select

from app.core.config import settings
from app.core.context import acting_as
from app.core.logging import configure_logging, get_logger
from app.db.session import dispose_engine, platform_session, session_scope
from app.llm.gateway import build_gateway, close_providers
from app.models import Appointment, Document, Lead, Organization, Task
from app.models.enums import (
    AppointmentStatus,
    DocumentStatus,
    LeadStatus,
    TaskKind,
    TaskStatus,
)

logger = get_logger(__name__)

# Visits get a reminder this long before they start.
REMINDER_LEAD_HOURS = 24
# A lead with no activity for this long is a re-engagement candidate.
STALE_LEAD_DAYS = 14


def _redis_settings() -> RedisSettings:
    return RedisSettings.from_dsn(settings.redis_url)


# --- Jobs ------------------------------------------------------------------


async def process_document_job(
    ctx: dict[str, Any], org_id: str, document_id: str
) -> dict[str, Any]:
    """OCR and extract one uploaded document."""
    from app.services.document_service import process_document

    org_uuid, doc_uuid = uuid.UUID(org_id), uuid.UUID(document_id)
    gateway = ctx["gateway"]

    with acting_as(org_uuid):
        async with session_scope() as session:
            document = await session.scalar(select(Document).where(Document.id == doc_uuid))
            if document is None:
                logger.warning("worker.document_missing", document_id=document_id)
                return {"status": "missing"}
            if document.is_terminal:
                return {"status": str(document.status), "skipped": True}

            try:
                extraction = await process_document(session, gateway, document)
            except Exception as exc:
                logger.exception("worker.document_failed", document_id=document_id)
                return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

            return {
                "status": str(document.status),
                "kind": str(document.kind),
                "confidence": extraction.overall_confidence,
                "red_flags": len(extraction.red_flags or []),
                "requires_review": extraction.requires_review,
            }


async def send_visit_reminders(ctx: dict[str, Any]) -> dict[str, Any]:
    """Queue a reminder for every visit starting within the lead window.

    Cross-tenant by design — it runs once for the whole platform rather than
    once per tenant — so it uses a platform session to find the work and then
    acts as each tenant to write.
    """
    now = dt.datetime.now(dt.UTC)
    horizon = now + dt.timedelta(hours=REMINDER_LEAD_HOURS)
    created = 0

    async with platform_session() as session:
        due = list(
            await session.scalars(
                select(Appointment).where(
                    Appointment.status.in_(
                        [AppointmentStatus.CONFIRMED, AppointmentStatus.RESCHEDULED]
                    ),
                    Appointment.starts_at > now,
                    Appointment.starts_at <= horizon,
                    Appointment.reminder_sent_at.is_(None),
                )
            )
        )
        pending = [(a.org_id, a.id, a.lead_id, a.starts_at) for a in due]

    for org_id, appointment_id, lead_id, starts_at in pending:
        with acting_as(org_id):
            async with session_scope() as session:
                appointment = await session.scalar(
                    select(Appointment).where(Appointment.id == appointment_id)
                )
                if appointment is None or appointment.reminder_sent_at is not None:
                    continue
                session.add(
                    Task(
                        org_id=org_id,
                        lead_id=lead_id,
                        appointment_id=appointment_id,
                        kind=TaskKind.VISIT_REMINDER,
                        title=f"Remind lead about visit at {starts_at.isoformat()}",
                        due_at=now,
                        autonomous=True,
                        # One reminder per appointment, however often this runs.
                        idempotency_key=f"visit-reminder:{appointment_id}",
                        payload={"appointment_id": str(appointment_id)},
                    )
                )
                appointment.reminder_sent_at = now
                created += 1

    logger.info("worker.visit_reminders", created=created, examined=len(pending))
    return {"reminders_created": created}


async def queue_stale_lead_followups(ctx: dict[str, Any]) -> dict[str, Any]:
    """Create re-engagement tasks for leads that have gone quiet.

    Only for leads that consented to contact. A follow-up to someone who never
    agreed to be contacted is not a missed opportunity, it is a complaint.
    """
    now = dt.datetime.now(dt.UTC)
    cutoff = now - dt.timedelta(days=STALE_LEAD_DAYS)
    created = 0

    async with platform_session() as session:
        stale = list(
            await session.scalars(
                select(Lead).where(
                    Lead.status.in_(
                        [LeadStatus.CONTACTED, LeadStatus.QUALIFIED, LeadStatus.NEGOTIATING]
                    ),
                    Lead.consent_to_contact.is_(True),
                    Lead.do_not_disturb.is_(False),
                    Lead.last_activity_at.isnot(None),
                    Lead.last_activity_at <= cutoff,
                )
            )
        )
        pending = [(lead.org_id, lead.id, lead.display_name) for lead in stale]

    for org_id, lead_id, label in pending:
        with acting_as(org_id):
            async with session_scope() as session:
                # Keyed by fortnight so a quiet lead is nudged at most once
                # per window rather than every time this cron fires.
                key = f"reengage:{lead_id}:{now.strftime('%Y-%W')}"
                existing = await session.scalar(
                    select(Task).where(Task.idempotency_key == key)
                )
                if existing is not None:
                    continue
                session.add(
                    Task(
                        org_id=org_id,
                        lead_id=lead_id,
                        kind=TaskKind.REENGAGE,
                        title=f"Re-engage {label} — no activity for {STALE_LEAD_DAYS} days",
                        due_at=now,
                        autonomous=False,
                        idempotency_key=key,
                    )
                )
                created += 1

    logger.info("worker.stale_lead_followups", created=created, examined=len(pending))
    return {"tasks_created": created}


async def expire_overdue_visits(ctx: dict[str, Any]) -> dict[str, Any]:
    """Mark visits as no-shows once they are well past, and ask for feedback.

    Without this, a calendar fills with confirmed visits that happened days
    ago and no agent ever closed out.
    """
    now = dt.datetime.now(dt.UTC)
    cutoff = now - dt.timedelta(hours=6)
    updated = 0

    async with platform_session() as session:
        overdue = list(
            await session.scalars(
                select(Appointment).where(
                    Appointment.status.in_(
                        [AppointmentStatus.CONFIRMED, AppointmentStatus.RESCHEDULED]
                    ),
                    Appointment.ends_at < cutoff,
                )
            )
        )
        pending = [(a.org_id, a.id, a.lead_id) for a in overdue]

    for org_id, appointment_id, lead_id in pending:
        with acting_as(org_id):
            async with session_scope() as session:
                appointment = await session.scalar(
                    select(Appointment).where(Appointment.id == appointment_id)
                )
                if appointment is None or not appointment.is_live:
                    continue
                # Not marked completed: nobody has confirmed it happened.
                appointment.status = AppointmentStatus.NO_SHOW
                session.add(
                    Task(
                        org_id=org_id,
                        lead_id=lead_id,
                        appointment_id=appointment_id,
                        kind=TaskKind.POST_VISIT_FEEDBACK,
                        title="Confirm whether this visit happened",
                        due_at=now,
                        autonomous=False,
                        idempotency_key=f"post-visit:{appointment_id}",
                    )
                )
                updated += 1

    logger.info("worker.overdue_visits", updated=updated)
    return {"visits_closed": updated}


async def retry_failed_documents(ctx: dict[str, Any]) -> dict[str, Any]:
    """Re-queue documents whose processing failed transiently."""
    requeued = 0
    async with platform_session() as session:
        stuck = list(
            await session.scalars(
                select(Document).where(
                    Document.status.in_(
                        [DocumentStatus.EXTRACTING, DocumentStatus.OCR_RUNNING]
                    ),
                    Document.updated_at < dt.datetime.now(dt.UTC) - dt.timedelta(hours=1),
                )
            )
        )
        pending = [(d.org_id, d.id) for d in stuck]

    for org_id, document_id in pending:
        if await enqueue_document_processing(org_id, document_id):
            requeued += 1

    logger.info("worker.retry_failed_documents", requeued=requeued)
    return {"requeued": requeued}


async def mark_task_done(ctx: dict[str, Any], org_id: str, task_id: str) -> dict[str, Any]:
    with acting_as(uuid.UUID(org_id)):
        async with session_scope() as session:
            task = await session.scalar(select(Task).where(Task.id == uuid.UUID(task_id)))
            if task is None:
                return {"status": "missing"}
            task.status = TaskStatus.DONE
            task.completed_at = dt.datetime.now(dt.UTC)
            return {"status": "done"}


# --- Enqueueing -------------------------------------------------------------


async def enqueue_document_processing(org_id: uuid.UUID, document_id: uuid.UUID) -> bool:
    """Hand a document to the worker. Returns False if Redis is unreachable.

    The caller decides what to do about that; the document is already stored,
    so the upload itself has not failed.
    """
    from arq import create_pool

    try:
        pool = await create_pool(_redis_settings())
    except Exception as exc:
        logger.warning("worker.enqueue_failed", error=str(exc), document_id=str(document_id))
        return False

    try:
        await pool.enqueue_job(
            "process_document_job",
            str(org_id),
            str(document_id),
            # Deduplicates if the same document is submitted twice.
            _job_id=f"document:{document_id}",
        )
    except Exception as exc:
        logger.warning("worker.enqueue_failed", error=str(exc), document_id=str(document_id))
        return False
    finally:
        await pool.aclose()
    return True


# --- Worker lifecycle --------------------------------------------------------


async def startup(ctx: dict[str, Any]) -> None:
    configure_logging()
    # One gateway for the worker process, so providers pool connections.
    ctx["gateway"] = build_gateway()
    async with platform_session() as session:
        count = len(list(await session.scalars(select(Organization.id))))
    logger.info("worker.started", organizations=count, llm_provider=settings.llm_provider)


async def shutdown(ctx: dict[str, Any]) -> None:
    await close_providers()
    await dispose_engine()
    logger.info("worker.stopped")


class WorkerSettings:
    """arq entry point: ``arq app.workers.queue.WorkerSettings``."""

    functions: ClassVar[list] = [
        process_document_job,
        send_visit_reminders,
        queue_stale_lead_followups,
        expire_overdue_visits,
        retry_failed_documents,
        mark_task_done,
    ]
    cron_jobs: ClassVar[list] = [
        # Hourly: catches visits booked for tomorrow soon after booking.
        cron(send_visit_reminders, minute=5),
        cron(expire_overdue_visits, minute=20),
        cron(retry_failed_documents, minute=35),
        # Once a day, in the morning, so nudges are actioned the same day.
        cron(queue_stale_lead_followups, hour=4, minute=0),
    ]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = _redis_settings()
    # Document extraction is slow; this bounds how many run at once per worker.
    max_jobs = 4
    job_timeout = 900
    keep_result = 3600
    max_tries = 3
