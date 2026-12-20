"""The inbound reply job.

This is the path a WhatsApp message actually travels: webhook stores the turn,
worker runs the qualifier and sends the answer. The model is scripted, so what
is under test is the orchestration and — mostly — the conditions under which
the system declines to send anything at all.
"""

from __future__ import annotations

import datetime as dt
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import select

from app.channels.base import SendResult
from app.core import context
from app.llm.gateway import LLMGateway
from app.llm.types import Completion, Usage
from app.models import Conversation, Lead, Message, OutboundMessage
from app.models.enums import (
    Channel,
    ConversationStatus,
    DeliveryStatus,
    LeadSource,
    MessageRole,
)
from app.workers.queue import reply_to_inbound_job
from tests.test_api_chat import ScriptedProvider


def _say(text: str) -> Completion:
    return Completion(
        content=text,
        tool_calls=[],
        usage=Usage(prompt_tokens=80, completion_tokens=20),
        model="scripted-model",
        provider="scripted",
        latency_ms=5,
    )


@pytest.fixture
async def configured_org(db, org_a):
    with context.acting_as(org_a.id):
        org_a.settings = {
            **(org_a.settings or {}),
            "channels": {
                "whatsapp_cloud": {
                    "app_secret": "s",
                    "phone_number_id": "1234567890",
                    "access_token": "t",
                }
            },
        }
        await db.commit()
    return org_a


@pytest.fixture
async def thread(db, configured_org):
    """A lead with one inbound message waiting for an answer."""

    async def _make(*, consent: bool = True, dnd: bool = False) -> tuple[Lead, Conversation]:
        with context.acting_as(configured_org.id):
            lead = Lead(
                org_id=configured_org.id,
                full_name="Asha Rao",
                phone="+919822011001",
                source=LeadSource.WHATSAPP,
                consent_to_contact=consent,
                consent_recorded_at=dt.datetime.now(dt.UTC) if consent else None,
                do_not_disturb=dnd,
            )
            db.add(lead)
            await db.flush()
            conversation = Conversation(
                org_id=configured_org.id,
                lead_id=lead.id,
                channel=Channel.WHATSAPP,
                external_ref="+919822011001",
            )
            db.add(conversation)
            await db.flush()
            db.add(
                Message(
                    org_id=configured_org.id,
                    conversation_id=conversation.id,
                    role=MessageRole.USER,
                    content="Do you have a 2 BHK in Baner?",
                    external_id="wamid.1",
                )
            )
            await db.commit()
        return lead, conversation

    return _make


def _ctx(script: list[Completion]) -> dict:
    return {"gateway": LLMGateway(primary=ScriptedProvider(script))}


async def _run(org, conversation, lead) -> dict:
    return await reply_to_inbound_job(
        _ctx([_say("Yes — PNQ-001 in Baner at Rs 92 lakh. Shall I arrange a visit?")]),
        str(org.id),
        str(conversation.id),
        str(lead.id),
        "whatsapp_cloud",
    )


async def test_reply_is_generated_and_sent(db, configured_org, thread):
    lead, conversation = await thread()
    send = AsyncMock(return_value=SendResult("wamid.OUT", accepted=True))

    with patch("app.channels.whatsapp.WhatsAppAdapter.send", send):
        result = await _run(configured_org, conversation, lead)

    assert result["status"] == "sent"
    send.assert_awaited_once()
    assert send.await_args.kwargs["to"] == "+919822011001"

    with context.acting_as(configured_org.id):
        outbound = (await db.scalars(select(OutboundMessage))).one()
        replies = list(
            await db.scalars(select(Message).where(Message.role == MessageRole.ASSISTANT))
        )
    assert outbound.status is DeliveryStatus.SENT
    assert outbound.provider_message_id == "wamid.OUT"
    assert outbound.sent_at is not None
    # The assistant turn is on the thread, so the next turn has context.
    assert len(replies) == 1


async def test_nothing_is_sent_without_consent(db, configured_org, thread):
    """An inbound message is a strong signal, but it is not an opt-in."""
    lead, conversation = await thread(consent=False)
    send = AsyncMock(return_value=SendResult("x", accepted=True))

    with patch("app.channels.whatsapp.WhatsAppAdapter.send", send):
        result = await _run(configured_org, conversation, lead)

    assert result["status"] == "suppressed"
    send.assert_not_awaited()

    with context.acting_as(configured_org.id):
        outbound = (await db.scalars(select(OutboundMessage))).one()
    # Recorded, so the suppression is auditable rather than silent.
    assert outbound.status is DeliveryStatus.SUPPRESSED
    assert "consent" in (outbound.failed_reason or "").lower()


async def test_do_not_disturb_suppresses_the_reply(db, configured_org, thread):
    lead, conversation = await thread(dnd=True)
    send = AsyncMock(return_value=SendResult("x", accepted=True))

    with patch("app.channels.whatsapp.WhatsAppAdapter.send", send):
        result = await _run(configured_org, conversation, lead)

    assert result["status"] == "suppressed"
    send.assert_not_awaited()


async def test_the_agent_does_not_talk_over_a_human(db, configured_org, thread):
    """Once handed off, the conversation belongs to the advisor."""
    lead, conversation = await thread()
    with context.acting_as(configured_org.id):
        conversation.status = ConversationStatus.AWAITING_HUMAN
        await db.commit()

    send = AsyncMock(return_value=SendResult("x", accepted=True))
    with patch("app.channels.whatsapp.WhatsAppAdapter.send", send):
        result = await _run(configured_org, conversation, lead)

    assert result["status"] == "handed_off"
    send.assert_not_awaited()


async def test_a_rejected_send_is_recorded_not_raised(db, configured_org, thread):
    lead, conversation = await thread()
    send = AsyncMock(return_value=SendResult(None, accepted=False, error="470: outside 24h window"))

    with patch("app.channels.whatsapp.WhatsAppAdapter.send", send):
        result = await _run(configured_org, conversation, lead)

    assert result["status"] == "failed"
    with context.acting_as(configured_org.id):
        outbound = (await db.scalars(select(OutboundMessage))).one()
    assert outbound.status is DeliveryStatus.FAILED
    assert "470" in (outbound.failed_reason or "")


async def test_unconfigured_channel_does_not_lose_the_reply(db, org_a, thread, configured_org):
    """Credentials removed after the message arrived; the draft is kept."""
    lead, conversation = await thread()
    with context.acting_as(org_a.id):
        org_a.settings = {**(org_a.settings or {}), "channels": {}}
        await db.commit()

    result = await _run(org_a, conversation, lead)
    assert result["status"] == "unconfigured"

    with context.acting_as(org_a.id):
        outbound = (await db.scalars(select(OutboundMessage))).one()
    assert outbound.status is DeliveryStatus.FAILED
    assert outbound.body, "the generated reply was discarded"


async def test_missing_conversation_is_not_an_error(db, configured_org, thread):
    """A deleted thread must not wedge the queue with a retrying job."""
    import uuid

    lead, _ = await thread()
    result = await reply_to_inbound_job(
        _ctx([_say("unused")]),
        str(configured_org.id),
        str(uuid.uuid4()),
        str(lead.id),
        "whatsapp_cloud",
    )
    assert result["status"] == "missing"


async def test_the_job_leaves_no_tenant_bound(db, configured_org, thread):
    lead, conversation = await thread()
    with patch(
        "app.channels.whatsapp.WhatsAppAdapter.send",
        AsyncMock(return_value=SendResult("x", accepted=True)),
    ):
        await _run(configured_org, conversation, lead)
    assert context.current_org_id() is None
