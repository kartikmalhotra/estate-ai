"""Operational dashboard: model spend, latency and agent quality.

Answers the two questions a brokerage actually asks about an AI system —
"what is this costing me" and "is it working" — broken down by the thing being
paid for rather than by model name alone.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Annotated

from fastapi import APIRouter, Query
from sqlalchemy import func, select

from app.api.deps import Db, RequireManager
from app.core.config import settings
from app.models import Conversation, Document, Lead, LLMCall, Message, Property
from app.models.enums import (
    AppointmentStatus,
    ConversationStatus,
    DocumentStatus,
    LeadStatus,
    MessageRole,
    PropertyStatus,
)
from app.services.telemetry_service import (
    conversation_cost,
    daily_spend,
    model_breakdown,
    purpose_breakdown,
    recent_failures,
    spend_by,
    spend_summary,
)

router = APIRouter(prefix="/v1/dashboard", tags=["dashboard"])


@router.get("/cost", summary="Model spend, latency and failure rate")
async def cost_dashboard(
    principal: RequireManager,
    db: Db,
    days: Annotated[int, Query(ge=1, le=365)] = 30,
) -> dict:
    since = dt.datetime.now(dt.UTC) - dt.timedelta(days=days)
    summary = await spend_summary(db, since=since)

    return {
        "window_days": days,
        "summary": summary,
        "by_purpose": await purpose_breakdown(db, days=days),
        "by_model": await model_breakdown(db, days=days),
        "by_provider": await spend_by(db, LLMCall.provider, since=since),
        "daily": await daily_spend(db, days=days),
        "recent_failures": await recent_failures(db, limit=10),
        "configured": {
            "provider": settings.llm_provider,
            "model": (
                settings.anthropic_model
                if settings.llm_provider == "anthropic"
                else settings.openai_compat_model
            ),
            "fallback_provider": settings.llm_fallback_provider,
            "vector_search": settings.vector_search_available,
        },
    }


@router.get("/cost/conversations/{conversation_id}", summary="Cost of one conversation")
async def conversation_cost_detail(
    conversation_id: uuid.UUID, principal: RequireManager, db: Db
) -> dict:
    return await conversation_cost(db, conversation_id)


@router.get("/quality", summary="Agent grounding and handoff behaviour")
async def quality_dashboard(
    principal: RequireManager,
    db: Db,
    days: Annotated[int, Query(ge=1, le=365)] = 30,
) -> dict:
    """How the conversational agents are behaving, not just what they cost.

    Tool usage is the signal that matters: an assistant turn that cited no
    listing and called no tool either answered a general question or invented
    something, and the grounding guard is what separates the two.
    """
    since = dt.datetime.now(dt.UTC) - dt.timedelta(days=days)

    assistant_turns = list(
        await db.scalars(
            select(Message).where(
                Message.role == MessageRole.ASSISTANT, Message.created_at >= since
            )
        )
    )
    with_tools = sum(1 for m in assistant_turns if m.tool_calls)
    with_citations = sum(1 for m in assistant_turns if m.citations)
    tool_counts: dict[str, int] = {}
    tool_failures: dict[str, int] = {}
    for message in assistant_turns:
        for call in message.tool_calls or []:
            name = str(call.get("name", "unknown"))
            tool_counts[name] = tool_counts.get(name, 0) + 1
            if not call.get("succeeded", True):
                tool_failures[name] = tool_failures.get(name, 0) + 1

    conversations = (
        await db.execute(
            select(Conversation.status, func.count(Conversation.id))
            .where(Conversation.created_at >= since)
            .group_by(Conversation.status)
        )
    ).all()
    conversation_counts = {str(s): int(c) for s, c in conversations}
    total_conversations = sum(conversation_counts.values())
    handed_off = conversation_counts.get(
        str(ConversationStatus.HANDED_OFF), 0
    ) + conversation_counts.get(str(ConversationStatus.AWAITING_HUMAN), 0)

    return {
        "window_days": days,
        "assistant_turns": len(assistant_turns),
        "turns_using_tools": with_tools,
        "turns_with_citations": with_citations,
        "tool_use_rate": round(with_tools / len(assistant_turns), 4) if assistant_turns else 0.0,
        "citation_rate": (
            round(with_citations / len(assistant_turns), 4) if assistant_turns else 0.0
        ),
        "tool_calls": dict(sorted(tool_counts.items(), key=lambda kv: -kv[1])),
        "tool_failures": tool_failures,
        "conversations": conversation_counts,
        "handoff_rate": (
            round(handed_off / total_conversations, 4) if total_conversations else 0.0
        ),
    }


@router.get("/documents", summary="Document pipeline throughput and review load")
async def document_dashboard(
    principal: RequireManager,
    db: Db,
    days: Annotated[int, Query(ge=1, le=365)] = 30,
) -> dict:
    since = dt.datetime.now(dt.UTC) - dt.timedelta(days=days)

    by_status = {
        str(s): int(c)
        for s, c in (
            await db.execute(
                select(Document.status, func.count(Document.id))
                .where(Document.created_at >= since)
                .group_by(Document.status)
            )
        ).all()
    }
    by_kind = {
        str(k): int(c)
        for k, c in (
            await db.execute(
                select(Document.kind, func.count(Document.id))
                .where(Document.created_at >= since)
                .group_by(Document.kind)
            )
        ).all()
    }

    ocr_stats = (
        await db.execute(
            select(
                func.coalesce(func.avg(Document.ocr_mean_confidence), 0.0),
                func.coalesce(func.avg(Document.ocr_duration_ms), 0.0),
                func.coalesce(
                    func.sum(func.cast(Document.has_text_layer, func.INTEGER().type)), 0
                ),
            ).where(Document.created_at >= since)
        )
    ).one_or_none()

    total = sum(by_status.values())
    needs_review = by_status.get(str(DocumentStatus.NEEDS_REVIEW), 0)
    return {
        "window_days": days,
        "total": total,
        "by_status": by_status,
        "by_kind": by_kind,
        "needs_review": needs_review,
        "review_rate": round(needs_review / total, 4) if total else 0.0,
        "mean_ocr_confidence": round(float(ocr_stats[0]), 4) if ocr_stats else None,
        "mean_ocr_duration_ms": int(ocr_stats[1]) if ocr_stats else None,
    }


@router.get("/overview", summary="One-screen view of the business")
async def overview(principal: RequireManager, db: Db) -> dict:
    """The numbers a principal would want on opening the back office."""
    now = dt.datetime.now(dt.UTC)
    week_ago = now - dt.timedelta(days=7)

    listings_live = await db.scalar(
        select(func.count())
        .select_from(Property)
        .where(Property.status.in_([PropertyStatus.AVAILABLE, PropertyStatus.UNDER_OFFER]))
    )
    leads_total = await db.scalar(select(func.count()).select_from(Lead))
    leads_new = await db.scalar(
        select(func.count()).select_from(Lead).where(Lead.created_at >= week_ago)
    )
    leads_hot = await db.scalar(
        select(func.count()).select_from(Lead).where(Lead.score >= 70)
    )
    leads_won = await db.scalar(
        select(func.count()).select_from(Lead).where(Lead.status == LeadStatus.WON)
    )

    from app.models import Appointment

    visits_upcoming = await db.scalar(
        select(func.count())
        .select_from(Appointment)
        .where(
            Appointment.starts_at >= now,
            Appointment.status.in_(
                [AppointmentStatus.CONFIRMED, AppointmentStatus.RESCHEDULED]
            ),
        )
    )
    docs_review = await db.scalar(
        select(func.count())
        .select_from(Document)
        .where(Document.status == DocumentStatus.NEEDS_REVIEW)
    )
    spend_week = await spend_summary(db, since=week_ago)

    return {
        "listings_live": int(listings_live or 0),
        "leads": {
            "total": int(leads_total or 0),
            "new_this_week": int(leads_new or 0),
            "hot": int(leads_hot or 0),
            "won": int(leads_won or 0),
        },
        "visits_upcoming": int(visits_upcoming or 0),
        "documents_awaiting_review": int(docs_review or 0),
        "model_spend_7d_usd": spend_week["cost_usd"],
        "model_calls_7d": spend_week["calls"],
    }
