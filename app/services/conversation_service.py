"""Conversation and message persistence shared by every chat surface.

Web chat, WhatsApp and voice all resolve to the same conversation record, so a
buyer who starts on the website and continues on WhatsApp is one thread with
one history — which is also what stops the qualifier re-asking for a budget it
was already given.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.runtime import AgentTurn
from app.core.logging import get_logger
from app.llm.pricing import estimate_cost_usd
from app.llm.types import Message as LLMMessage
from app.models import Conversation, Message
from app.models.enums import Channel, ConversationStatus, MessageRole

logger = get_logger(__name__)

# How much history to replay into the model. Long enough to hold a
# requirement-gathering exchange, short enough to bound cost per turn.
HISTORY_TURNS = 16


async def get_or_create_conversation(
    db: AsyncSession,
    org_id: uuid.UUID,
    *,
    conversation_id: uuid.UUID | None = None,
    lead_id: uuid.UUID | None = None,
    channel: Channel = Channel.WEB,
    external_ref: str | None = None,
) -> Conversation:
    """Find the thread this turn belongs to, or start one."""
    if conversation_id is not None:
        found = await db.scalar(select(Conversation).where(Conversation.id == conversation_id))
        if found is not None:
            # Attach the lead if the caller has identified them since.
            if lead_id and found.lead_id is None:
                found.lead_id = lead_id
            return found

    if external_ref:
        found = await db.scalar(
            select(Conversation).where(
                Conversation.channel == channel,
                Conversation.external_ref == external_ref,
            )
        )
        if found is not None:
            if lead_id and found.lead_id is None:
                found.lead_id = lead_id
            return found

    if lead_id is not None and external_ref is None:
        # Reuse this lead's open thread on the same channel rather than
        # fragmenting their history across conversations.
        found = await db.scalar(
            select(Conversation)
            .where(
                Conversation.lead_id == lead_id,
                Conversation.channel == channel,
                Conversation.status == ConversationStatus.ACTIVE,
            )
            .order_by(Conversation.last_message_at.desc().nullslast())
        )
        if found is not None:
            return found

    conversation = Conversation(
        org_id=org_id,
        lead_id=lead_id,
        channel=channel,
        external_ref=external_ref,
        status=ConversationStatus.ACTIVE,
    )
    db.add(conversation)
    await db.flush()
    return conversation


async def load_history(
    db: AsyncSession, conversation_id: uuid.UUID, *, limit: int = HISTORY_TURNS
) -> list[LLMMessage]:
    """Replay recent user and assistant turns in chronological order."""
    rows: list[Message] = list(
        await db.scalars(
            select(Message)
            .where(
                Message.conversation_id == conversation_id,
                Message.role.in_([MessageRole.USER, MessageRole.ASSISTANT]),
            )
            .order_by(Message.created_at.desc())
            .limit(limit)
        )
    )
    rows.reverse()
    return [
        LLMMessage(
            role="user" if row.role is MessageRole.USER else "assistant", content=row.content
        )
        for row in rows
        if row.content
    ]


async def cited_references(db: AsyncSession, conversation_id: uuid.UUID) -> set[str]:
    """Listing references already cited in this thread.

    A follow-up question about a listing retrieved three turns ago is
    grounded, so the grounding check needs to know what has been cited before.
    """
    rows: list[Any] = list(
        await db.scalars(
            select(Message.citations).where(
                Message.conversation_id == conversation_id,
                Message.role == MessageRole.ASSISTANT,
            )
        )
    )
    refs: set[str] = set()
    for citations in rows:
        for citation in citations or []:
            if citation.get("kind") == "listing" and citation.get("ref"):
                refs.add(str(citation["ref"]))
    return refs


async def record_user_message(
    db: AsyncSession, conversation: Conversation, content: str
) -> Message:
    message = Message(
        org_id=conversation.org_id,
        conversation_id=conversation.id,
        role=MessageRole.USER,
        content=content[:8000],
    )
    db.add(message)
    conversation.message_count += 1
    conversation.last_message_at = dt.datetime.now(dt.UTC)
    return message


async def record_assistant_turn(
    db: AsyncSession, conversation: Conversation, turn: AgentTurn
) -> Message:
    """Persist the reply together with how it was produced.

    The tool trace and citations are stored, not just the prose: an answer
    that cannot be traced back to the rows it came from cannot be audited
    later, and auditing it is the whole premise of the grounding design.
    """
    message = Message(
        org_id=conversation.org_id,
        conversation_id=conversation.id,
        role=MessageRole.ASSISTANT,
        content=turn.content[:8000],
        tool_calls=[invocation.to_dict() for invocation in turn.invocations],
        citations=[citation.to_dict() for citation in turn.citations],
        provider=turn.provider or None,
        model=turn.model or None,
        prompt_tokens=turn.usage.prompt_tokens,
        completion_tokens=turn.usage.completion_tokens,
        cost_usd=estimate_cost_usd(turn.usage, turn.model, turn.provider),
        latency_ms=turn.latency_ms,
    )
    db.add(message)
    conversation.message_count += 1
    conversation.last_message_at = dt.datetime.now(dt.UTC)
    return message


def listings_from_turn(turn: AgentTurn) -> list[Any]:
    """Pull the listing rows the tools returned, de-duplicated, in order.

    The UI renders these records rather than parsing them out of the model's
    prose, which is both more reliable and the only way the card shown matches
    the row in the database.
    """
    seen: set[str] = set()
    ordered: list[Any] = []
    for invocation in turn.invocations:
        if not isinstance(invocation.data, dict):
            continue
        for listing in invocation.data.get("results") or []:
            key = str(getattr(listing, "id", listing))
            if key not in seen:
                seen.add(key)
                ordered.append(listing)
    return ordered


def handoff_requested(turn: AgentTurn) -> bool:
    return any(
        invocation.name == "handoff_to_human" and invocation.succeeded
        for invocation in turn.invocations
    )
