"""Conversational endpoints.

``/v1/chat`` is the public buyer assistant: read-only, no lead record, usable
with the widget's API key. ``/v1/chat/qualify`` additionally identifies the
enquirer, records what they want and can book a visit, so it is the endpoint
inbound channels (WhatsApp, voice) drive. ``/v1/chat/intake`` faces the other
side of the market: an owner listing a property, which leaves a draft for a
colleague to verify.
"""

from __future__ import annotations

import datetime as dt

from fastapi import APIRouter

from app.agents.buyer_assistant import build_buyer_assistant, run_grounded
from app.agents.lead_qualifier import build_lead_qualifier, run_qualifier_turn
from app.agents.listing_intake import build_listing_intake, draft_from_turn, run_intake_turn
from app.agents.tools.lead_tools import missing_signals
from app.agents.tools.registry import ToolContext
from app.api.deps import CurrentOrg, CurrentPrincipal, Db, Gateway, require_scope
from app.api.rate_limit import enforce
from app.core.config import settings
from app.core.logging import get_logger
from app.llm.gateway import CallContext
from app.llm.pricing import estimate_cost_usd
from app.llm.types import Message as LLMMessage
from app.models import Lead
from app.models.enums import Channel, LeadSource, LLMPurpose
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ChatUsage,
    Citation,
    IntakeResponse,
    QualifyRequest,
    QualifyResponse,
)
from app.services.conversation_service import (
    cited_references,
    get_or_create_conversation,
    handoff_requested,
    listings_from_turn,
    load_history,
    record_assistant_turn,
    record_user_message,
)
from app.services.lead_service import (
    apply_score,
    assign_lead,
    find_lead_by_contact,
    record_activity,
)
from app.services.property_service import serialize_property

router = APIRouter(prefix="/v1/chat", tags=["chat"])
logger = get_logger(__name__)


def _usage(turn) -> ChatUsage:
    return ChatUsage(
        prompt_tokens=turn.usage.prompt_tokens,
        completion_tokens=turn.usage.completion_tokens,
        cost_usd=estimate_cost_usd(turn.usage, turn.model, turn.provider),
        latency_ms=turn.latency_ms,
        iterations=turn.iterations,
        model=turn.model,
        provider=turn.provider,
    )


@router.post("", response_model=ChatResponse, summary="Ask the buyer assistant")
async def chat(
    payload: ChatRequest,
    principal: CurrentPrincipal,
    org: CurrentOrg,
    db: Db,
    gateway: Gateway,
) -> ChatResponse:
    await enforce(
        f"chat:{principal.org_id}:{payload.session_ref or principal.label}",
        settings.rate_limit_chat_per_minute,
    )

    conversation = await get_or_create_conversation(
        db,
        principal.org_id,
        conversation_id=payload.conversation_id,
        channel=payload.channel,
        external_ref=payload.session_ref,
    )

    # Server-held history is authoritative; the client's copy is only used to
    # seed a brand-new thread, because a browser can replay anything it likes.
    history = await load_history(db, conversation.id)
    if not history and payload.history:
        history = [LLMMessage(role=t.role, content=t.content) for t in payload.history]

    await record_user_message(db, conversation, payload.message)
    await db.flush()

    agent = build_buyer_assistant(gateway, org)
    turn, verdict = await run_grounded(
        agent,
        [*history, LLMMessage.user(payload.message)],
        tool_context=ToolContext(
            db=db,
            org_id=principal.org_id,
            conversation_id=conversation.id,
            channel=str(payload.channel),
        ),
        call_context=CallContext(
            purpose=LLMPurpose.BUYER_ASSISTANT, conversation_id=conversation.id
        ),
        known_references=await cited_references(db, conversation.id),
    )

    await record_assistant_turn(db, conversation, turn)
    await db.commit()

    listings = listings_from_turn(turn)
    return ChatResponse(
        message=turn.content,
        conversation_id=conversation.id,
        properties=[serialize_property(listing) for listing in listings],
        citations=[Citation(**c.to_dict()) for c in turn.citations if c.kind == "listing"],
        tools_used=turn.used_tools,
        grounded=verdict.grounded,
        usage=_usage(turn),
    )


@router.post(
    "/qualify",
    response_model=QualifyResponse,
    summary="Qualify an enquirer and book visits",
    dependencies=[],
)
async def qualify(
    payload: QualifyRequest,
    principal: CurrentPrincipal,
    org: CurrentOrg,
    db: Db,
    gateway: Gateway,
) -> QualifyResponse:
    await enforce(
        f"qualify:{principal.org_id}:{payload.phone or payload.session_ref or principal.label}",
        settings.rate_limit_chat_per_minute,
    )

    lead = await _resolve_lead(db, payload, principal)
    conversation = await get_or_create_conversation(
        db,
        principal.org_id,
        conversation_id=payload.conversation_id,
        lead_id=lead.id,
        channel=payload.channel,
        external_ref=payload.session_ref,
    )

    history = await load_history(db, conversation.id)
    if not history and payload.history:
        history = [LLMMessage(role=t.role, content=t.content) for t in payload.history]

    await record_user_message(db, conversation, payload.message)
    await db.flush()

    agent = build_lead_qualifier(gateway, org)
    turn, verdict = await run_qualifier_turn(
        agent,
        lead,
        [*history, LLMMessage.user(payload.message)],
        tool_context=ToolContext(
            db=db,
            org_id=principal.org_id,
            lead_id=lead.id,
            conversation_id=conversation.id,
            channel=str(payload.channel),
        ),
        call_context=CallContext(
            purpose=LLMPurpose.LEAD_QUALIFICATION,
            conversation_id=conversation.id,
            lead_id=lead.id,
        ),
        known_references=await cited_references(db, conversation.id),
    )

    await record_assistant_turn(db, conversation, turn)
    lead.last_activity_at = dt.datetime.now(dt.UTC)
    await db.commit()
    await db.refresh(lead)

    appointment = next(
        (
            inv.data["appointment"]
            for inv in turn.invocations
            if inv.name == "book_site_visit"
            and isinstance(inv.data, dict)
            and inv.data.get("appointment")
        ),
        None,
    )

    listings = listings_from_turn(turn)
    return QualifyResponse(
        message=turn.content,
        conversation_id=conversation.id,
        lead_id=lead.id,
        lead_score=lead.score,
        lead_status=str(lead.status),
        missing_information=missing_signals(lead),
        properties=[serialize_property(listing) for listing in listings],
        citations=[Citation(**c.to_dict()) for c in turn.citations if c.kind == "listing"],
        tools_used=turn.used_tools,
        grounded=verdict.grounded,
        handoff_requested=handoff_requested(turn),
        appointment=(
            {
                "id": str(appointment.id),
                "starts_at": appointment.starts_at.isoformat(),
                "ends_at": appointment.ends_at.isoformat(),
                "status": str(appointment.status),
            }
            if appointment is not None
            else None
        ),
        usage=_usage(turn),
    )


@router.post(
    "/intake",
    response_model=IntakeResponse,
    summary="Take down a property from its owner",
)
async def intake(
    payload: ChatRequest,
    principal: CurrentPrincipal,
    org: CurrentOrg,
    db: Db,
    gateway: Gateway,
) -> IntakeResponse:
    """Record an owner's property as a draft listing.

    Reachable with the widget key like the other two, because the agent cannot
    publish: everything it writes is DRAFT, which ``LISTABLE_STATUSES`` excludes
    from every buyer-facing read until a colleague moves it on.
    """
    await enforce(
        f"intake:{principal.org_id}:{payload.session_ref or principal.label}",
        settings.rate_limit_chat_per_minute,
    )

    conversation = await get_or_create_conversation(
        db,
        principal.org_id,
        conversation_id=payload.conversation_id,
        channel=payload.channel,
        external_ref=payload.session_ref,
    )

    history = await load_history(db, conversation.id)
    if not history and payload.history:
        history = [LLMMessage(role=t.role, content=t.content) for t in payload.history]

    await record_user_message(db, conversation, payload.message)
    await db.flush()

    agent = build_listing_intake(gateway, org)
    turn, verdict = await run_intake_turn(
        agent,
        [*history, LLMMessage.user(payload.message)],
        tool_context=ToolContext(
            db=db,
            org_id=principal.org_id,
            conversation_id=conversation.id,
            channel=str(payload.channel),
            user_id=principal.user_id,
        ),
        call_context=CallContext(
            purpose=LLMPurpose.LISTING_INTAKE, conversation_id=conversation.id
        ),
        known_references=await cited_references(db, conversation.id),
    )

    await record_assistant_turn(db, conversation, turn)
    await db.commit()

    recorded = draft_from_turn(turn)
    return IntakeResponse(
        message=turn.content,
        conversation_id=conversation.id,
        draft=recorded["draft"] if recorded else None,
        missing_information=list(recorded["still_missing"]) if recorded else [],
        citations=[Citation(**c.to_dict()) for c in turn.citations if c.kind == "listing"],
        tools_used=turn.used_tools,
        grounded=verdict.grounded,
        handoff_requested=handoff_requested(turn),
        usage=_usage(turn),
    )


async def _resolve_lead(db: Db, payload: QualifyRequest, principal) -> Lead:
    """Find the lead this enquiry belongs to, or create one.

    Matching on phone first means a buyer who calls, then messages on
    WhatsApp, then uses the website is one lead with one history, rather than
    three partial records nobody can reconcile.
    """
    if payload.lead_id is not None:
        from sqlalchemy import select

        found = await db.scalar(select(Lead).where(Lead.id == payload.lead_id))
        if found is not None:
            return found

    if payload.phone or payload.email:
        found = await find_lead_by_contact(db, phone=payload.phone, email=payload.email)
        if found is not None:
            # Fill in a detail the enquirer has supplied since.
            if payload.full_name and not found.full_name:
                found.full_name = payload.full_name
            if payload.email and not found.email:
                found.email = payload.email
            if payload.phone and not found.phone:
                found.phone = payload.phone
            return found

    source = {
        Channel.WHATSAPP: LeadSource.WHATSAPP,
        Channel.VOICE: LeadSource.VOICE,
    }.get(payload.channel, LeadSource.WEB_CHAT)

    lead = Lead(
        org_id=principal.org_id,
        full_name=payload.full_name,
        phone=payload.phone,
        email=payload.email,
        source=source,
        last_activity_at=dt.datetime.now(dt.UTC),
    )
    db.add(lead)
    await db.flush()

    apply_score(lead)
    agent = await assign_lead(db, lead)
    db.add(
        record_activity(
            lead,
            kind="lead_created",
            summary=f"New enquiry via {source}",
            payload={"assigned_to": agent.full_name if agent else None},
        )
    )
    await db.flush()
    logger.info("lead.created", lead_id=str(lead.id), source=str(source))
    return lead


# Exposed so the widget key's scope is enforced where it matters.
require_chat_scope = require_scope("chat:write")
