"""Inbound channel webhooks.

These are the only unauthenticated routes in the service. The tests below are
mostly about what must *not* happen: an unsigned payload must not be
accepted, one tenant's webhook must not reach another's data, and a retried
delivery must not produce a second reply.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import select

from app.channels.twilio import TwilioAdapter, form_encode
from app.channels.whatsapp import WhatsAppAdapter
from app.core import context
from app.models import Conversation, Lead, Message

APP_SECRET = "meta-app-secret"
AUTH_TOKEN = "twilio-auth-token"
VERIFY_TOKEN = "subscribe-me"
PUBLIC_URL = "http://estate.test/v1/webhooks/twilio/acme-realty"


@pytest.fixture(autouse=True)
def no_queue():
    """The worker is tested separately; here we only assert it was asked."""
    with patch(
        "app.workers.queue.enqueue_inbound_reply", new=AsyncMock(return_value=True)
    ) as mock:
        yield mock


@pytest.fixture
async def configured_org(db, org_a):
    with context.acting_as(org_a.id):
        org_a.settings = {
            **(org_a.settings or {}),
            "channels": {
                "whatsapp_cloud": {
                    "app_secret": APP_SECRET,
                    "verify_token": VERIFY_TOKEN,
                    "phone_number_id": "1234567890",
                    "access_token": "meta-access-token",
                },
                "twilio": {
                    "auth_token": AUTH_TOKEN,
                    "account_sid": "AC123",
                    "from_number": "whatsapp:+14155238886",
                    "public_url": PUBLIC_URL,
                },
            },
        }
        await db.commit()
    return org_a


def whatsapp_payload(text: str, *, message_id: str = "wamid.TEST1") -> dict:
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "WABA",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messaging_product": "whatsapp",
                            "metadata": {
                                "display_phone_number": "919000000000",
                                "phone_number_id": "1234567890",
                            },
                            "contacts": [
                                {"wa_id": "919822011001", "profile": {"name": "Asha Rao"}}
                            ],
                            "messages": [
                                {
                                    "from": "919822011001",
                                    "id": message_id,
                                    "type": "text",
                                    "text": {"body": text},
                                }
                            ],
                        },
                    }
                ],
            }
        ],
    }


def sign_whatsapp(body: bytes, secret: str = APP_SECRET) -> dict[str, str]:
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return {"X-Hub-Signature-256": f"sha256={digest}", "Content-Type": "application/json"}


def sign_twilio(fields: dict[str, str], *, url: str = PUBLIC_URL) -> dict[str, str]:
    payload = url + "".join(f"{k}{fields[k]}" for k in sorted(fields))
    digest = hmac.new(AUTH_TOKEN.encode(), payload.encode(), hashlib.sha1).digest()
    return {
        "X-Twilio-Signature": base64.b64encode(digest).decode(),
        "Content-Type": "application/x-www-form-urlencoded",
    }


# --- Signature enforcement -------------------------------------------------


async def test_correctly_signed_whatsapp_message_is_accepted(
    client, db, configured_org, no_queue
):
    body = json.dumps(whatsapp_payload("Looking for a 2 BHK in Baner")).encode()
    response = await client.post(
        "/v1/webhooks/whatsapp_cloud/acme-realty", content=body, headers=sign_whatsapp(body)
    )
    assert response.status_code == 200, response.text
    assert response.json() == {"received": 1}
    no_queue.assert_awaited_once()

    with context.acting_as(configured_org.id):
        messages = list(await db.scalars(select(Message)))
        leads = list(await db.scalars(select(Lead)))
    assert len(messages) == 1
    assert messages[0].content == "Looking for a 2 BHK in Baner"
    assert messages[0].external_id == "wamid.TEST1"
    # A lead was created from the sender, with the WhatsApp profile name.
    assert len(leads) == 1
    assert leads[0].full_name == "Asha Rao"
    assert leads[0].phone == "919822011001"


async def test_unsigned_payload_is_refused(client, db, configured_org, no_queue):
    body = json.dumps(whatsapp_payload("let me in")).encode()
    response = await client.post(
        "/v1/webhooks/whatsapp_cloud/acme-realty",
        content=body,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "bad_signature"
    no_queue.assert_not_awaited()

    with context.acting_as(configured_org.id):
        assert list(await db.scalars(select(Message))) == []


async def test_payload_signed_with_the_wrong_secret_is_refused(
    client, db, configured_org, no_queue
):
    """Knowing the URL is not enough; you need that tenant's secret."""
    body = json.dumps(whatsapp_payload("forged")).encode()
    response = await client.post(
        "/v1/webhooks/whatsapp_cloud/acme-realty",
        content=body,
        headers=sign_whatsapp(body, secret="not-the-secret"),
    )
    assert response.status_code == 403
    with context.acting_as(configured_org.id):
        assert list(await db.scalars(select(Message))) == []


async def test_tampered_body_is_refused(client, db, configured_org):
    """The digest covers the body, so editing it after signing must fail."""
    original = json.dumps(whatsapp_payload("genuine")).encode()
    headers = sign_whatsapp(original)
    tampered = json.dumps(whatsapp_payload("tampered")).encode()

    response = await client.post(
        "/v1/webhooks/whatsapp_cloud/acme-realty", content=tampered, headers=headers
    )
    assert response.status_code == 403


# --- Tenant resolution -----------------------------------------------------


async def test_unknown_tenant_is_a_flat_404(client, configured_org):
    body = json.dumps(whatsapp_payload("hello")).encode()
    response = await client.post(
        "/v1/webhooks/whatsapp_cloud/no-such-brokerage",
        content=body,
        headers=sign_whatsapp(body),
    )
    assert response.status_code == 404


async def test_unconfigured_channel_is_a_404_not_a_hint(client, db, org_b):
    """An org without this channel reveals nothing about its configuration."""
    body = json.dumps(whatsapp_payload("hello")).encode()
    response = await client.post(
        "/v1/webhooks/whatsapp_cloud/rival-homes",
        content=body,
        headers=sign_whatsapp(body),
    )
    assert response.status_code == 404


async def test_message_lands_under_the_tenant_in_the_path(
    client, db, configured_org, org_b, no_queue
):
    body = json.dumps(whatsapp_payload("scoped correctly")).encode()
    await client.post(
        "/v1/webhooks/whatsapp_cloud/acme-realty", content=body, headers=sign_whatsapp(body)
    )

    with context.acting_as(configured_org.id):
        assert len(list(await db.scalars(select(Message)))) == 1
    with context.acting_as(org_b.id):
        assert list(await db.scalars(select(Message))) == []
        assert list(await db.scalars(select(Lead))) == []


# --- Idempotency -----------------------------------------------------------


async def test_retried_delivery_is_ignored(client, db, configured_org, no_queue):
    """Providers retry; the buyer must not be answered twice."""
    body = json.dumps(whatsapp_payload("same message")).encode()
    headers = sign_whatsapp(body)

    first = await client.post(
        "/v1/webhooks/whatsapp_cloud/acme-realty", content=body, headers=headers
    )
    second = await client.post(
        "/v1/webhooks/whatsapp_cloud/acme-realty", content=body, headers=headers
    )

    assert first.json() == {"received": 1}
    assert second.json() == {"received": 0}
    assert no_queue.await_count == 1

    with context.acting_as(configured_org.id):
        assert len(list(await db.scalars(select(Message)))) == 1


async def test_second_message_from_the_same_sender_reuses_the_conversation(
    client, db, configured_org, no_queue
):
    for index, text in enumerate(["first", "second"], start=1):
        body = json.dumps(whatsapp_payload(text, message_id=f"wamid.M{index}")).encode()
        await client.post(
            "/v1/webhooks/whatsapp_cloud/acme-realty",
            content=body,
            headers=sign_whatsapp(body),
        )

    with context.acting_as(configured_org.id):
        conversations = list(await db.scalars(select(Conversation)))
        leads = list(await db.scalars(select(Lead)))
        messages = list(await db.scalars(select(Message)))
    assert len(conversations) == 1
    assert len(leads) == 1
    assert len(messages) == 2


# --- Payload shapes --------------------------------------------------------


async def test_status_callback_carrying_no_message_is_accepted_quietly(
    client, configured_org, no_queue
):
    """Delivery receipts are valid payloads with nothing to answer."""
    payload = {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "metadata": {"phone_number_id": "1234567890"},
                            "statuses": [{"id": "wamid.X", "status": "delivered"}],
                        },
                    }
                ]
            }
        ],
    }
    body = json.dumps(payload).encode()
    response = await client.post(
        "/v1/webhooks/whatsapp_cloud/acme-realty", content=body, headers=sign_whatsapp(body)
    )
    assert response.status_code == 200
    assert response.json() == {"received": 0}
    no_queue.assert_not_awaited()


async def test_unsupported_message_type_is_skipped(client, configured_org, no_queue):
    payload = whatsapp_payload("ignored")
    payload["entry"][0]["changes"][0]["value"]["messages"][0] = {
        "from": "919822011001",
        "id": "wamid.IMG",
        "type": "image",
        "image": {"id": "media-1"},
    }
    body = json.dumps(payload).encode()
    response = await client.post(
        "/v1/webhooks/whatsapp_cloud/acme-realty", content=body, headers=sign_whatsapp(body)
    )
    assert response.json() == {"received": 0}


async def test_malformed_json_does_not_500(client, configured_org):
    body = b"{not json at all"
    response = await client.post(
        "/v1/webhooks/whatsapp_cloud/acme-realty", content=body, headers=sign_whatsapp(body)
    )
    assert response.status_code == 200
    assert response.json() == {"received": 0}


# --- Handshake -------------------------------------------------------------


async def test_subscription_handshake_echoes_the_challenge(client, configured_org):
    response = await client.get(
        "/v1/webhooks/whatsapp_cloud/acme-realty",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": VERIFY_TOKEN,
            "hub.challenge": "challenge-12345",
        },
    )
    assert response.status_code == 200
    assert response.text == "challenge-12345"


async def test_handshake_with_the_wrong_token_is_refused(client, configured_org):
    response = await client.get(
        "/v1/webhooks/whatsapp_cloud/acme-realty",
        params={
            "hub.mode": "subscribe",
            "hub.verify_token": "guessed",
            "hub.challenge": "challenge-12345",
        },
    )
    assert response.status_code == 404


# --- Twilio ----------------------------------------------------------------


async def test_twilio_whatsapp_message_is_accepted(client, db, configured_org, no_queue):
    fields = {
        "From": "whatsapp:+919822011001",
        "To": "whatsapp:+14155238886",
        "Body": "Do you have 3 BHK in Wakad?",
        "MessageSid": "SM0001",
        "ProfileName": "Imran Shaikh",
    }
    response = await client.post(
        "/v1/webhooks/twilio/acme-realty",
        content=form_encode(fields),
        headers=sign_twilio(fields),
    )
    assert response.status_code == 200, response.text
    assert response.json() == {"received": 1}

    with context.acting_as(configured_org.id):
        leads = list(await db.scalars(select(Lead)))
    # The whatsapp: prefix is stripped so the number matches other channels.
    assert leads[0].phone == "+919822011001"
    assert leads[0].full_name == "Imran Shaikh"


async def test_twilio_signature_covers_the_url(client, configured_org):
    """A signature minted for another URL must not be replayable here."""
    fields = {"From": "whatsapp:+919822011001", "To": "x", "Body": "hi", "MessageSid": "SM2"}
    response = await client.post(
        "/v1/webhooks/twilio/acme-realty",
        content=form_encode(fields),
        headers=sign_twilio(fields, url="http://evil.test/v1/webhooks/twilio/acme-realty"),
    )
    assert response.status_code == 403


async def test_voice_transcript_becomes_a_turn(client, db, configured_org, no_queue):
    fields = {
        "From": "+919822011004",
        "To": "+14155238886",
        "CallSid": "CA0001",
        "TranscriptionSid": "TR0001",
        "TranscriptionStatus": "completed",
        "TranscriptionText": "Hi, I'm looking for a villa in Bhugaon around 3 crore.",
    }
    response = await client.post(
        "/v1/webhooks/twilio/acme-realty",
        content=form_encode(fields),
        headers=sign_twilio(fields),
    )
    assert response.json() == {"received": 1}

    with context.acting_as(configured_org.id):
        conversation = (await db.scalars(select(Conversation))).one()
        message = (await db.scalars(select(Message))).one()
    assert str(conversation.channel) == "voice"
    assert "Bhugaon" in message.content


async def test_failed_transcription_is_not_answered(client, configured_org, no_queue):
    fields = {
        "From": "+919822011004",
        "To": "+14155238886",
        "CallSid": "CA0002",
        "TranscriptionSid": "TR0002",
        "TranscriptionStatus": "failed",
        "TranscriptionText": "",
    }
    response = await client.post(
        "/v1/webhooks/twilio/acme-realty",
        content=form_encode(fields),
        headers=sign_twilio(fields),
    )
    assert response.json() == {"received": 0}
    no_queue.assert_not_awaited()


# --- Adapter units ---------------------------------------------------------


def test_whatsapp_parses_interactive_button_replies():
    payload = whatsapp_payload("x")
    payload["entry"][0]["changes"][0]["value"]["messages"][0] = {
        "from": "919822011001",
        "id": "wamid.BTN",
        "type": "interactive",
        "interactive": {"type": "button_reply", "button_reply": {"title": "Book a visit"}},
    }
    parsed = WhatsAppAdapter().parse_inbound(payload)
    assert [m.text for m in parsed] == ["Book a visit"]


def test_twilio_sms_is_distinguished_from_whatsapp():
    adapter = TwilioAdapter(public_url=PUBLIC_URL)
    sms = adapter.parse_inbound(
        {"From": "+919822011001", "To": "+14155238886", "Body": "hi", "MessageSid": "SM9"}
    )
    assert str(sms[0].channel) == "sms"
