"""Twilio: WhatsApp, SMS, and post-call voice transcripts.

Twilio posts form-encoded bodies rather than JSON, and signs the request by
hashing the full URL concatenated with the sorted POST parameters. That makes
the public URL part of the signature, so a proxy that rewrites the host or
scheme will break verification — see ``public_url`` below.

Voice is handled as a *post-call transcript*, not a live conversation: when a
recording is transcribed, the text is fed to the qualifier exactly like a
message. Real-time call handling needs media streaming and barge-in, which is
a different system.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
from typing import Any
from urllib.parse import urlencode

import httpx

from app.channels.base import (
    ChannelAdapter,
    ChannelConfigurationError,
    InboundMessage,
    SendResult,
)
from app.core.logging import get_logger
from app.models.enums import Channel

logger = get_logger(__name__)

API_BASE_URL = "https://api.twilio.com/2010-04-01"
SEND_TIMEOUT_SECONDS = 20.0
MAX_BODY_CHARS = 1600


class TwilioAdapter(ChannelAdapter):
    name = "twilio"
    channel = Channel.WHATSAPP

    def __init__(self, public_url: str | None = None) -> None:
        # Twilio hashes the URL it posted to. Behind a load balancer the
        # request's own host is the internal one, so the externally visible
        # URL has to be supplied rather than inferred.
        self.public_url = public_url

    def verify_signature(self, *, body: bytes, headers: dict[str, str], secret: str) -> bool:
        if not secret:
            raise ChannelConfigurationError(
                "No Twilio auth token configured for this organisation."
            )
        provided = (headers.get("x-twilio-signature") or "").strip()
        url = self.public_url or headers.get("x-original-url") or ""
        if not provided or not url:
            return False

        # Signature base: the URL, then each POST field name and value
        # concatenated in lexical order by field name.
        try:
            fields = _parse_form(body)
        except ValueError:
            return False
        payload = url + "".join(f"{k}{fields[k]}" for k in sorted(fields))

        digest = hmac.new(
            secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha1
        ).digest()
        expected = base64.b64encode(digest).decode("ascii")
        return hmac.compare_digest(expected, provided)

    def parse_inbound(self, payload: dict[str, Any]) -> list[InboundMessage]:
        sender = str(payload.get("From") or "")
        recipient = str(payload.get("To") or "")

        # A completed transcription callback: treat the text as a turn.
        if payload.get("TranscriptionText") is not None:
            text = str(payload.get("TranscriptionText") or "").strip()
            if not text or payload.get("TranscriptionStatus") == "failed":
                logger.info("twilio.transcription_unusable")
                return []
            return [
                InboundMessage(
                    external_id=str(
                        payload.get("TranscriptionSid") or payload.get("CallSid") or ""
                    ),
                    sender=_strip_scheme(sender),
                    recipient=_strip_scheme(recipient),
                    text=text,
                    channel=Channel.VOICE,
                    transcript_of_call=True,
                    raw=dict(payload),
                )
            ]

        # Delivery status callbacks carry no Body; they are not messages.
        body = payload.get("Body")
        if body is None:
            return []
        text = str(body).strip()
        if not text:
            return []

        channel = Channel.WHATSAPP if sender.startswith("whatsapp:") else Channel.SMS
        return [
            InboundMessage(
                external_id=str(payload.get("MessageSid") or payload.get("SmsSid") or ""),
                sender=_strip_scheme(sender),
                recipient=_strip_scheme(recipient),
                text=text,
                channel=channel,
                sender_name=str(payload.get("ProfileName") or "") or None,
                raw=dict(payload),
            )
        ]

    async def send(self, *, to: str, text: str, credentials: dict[str, Any]) -> SendResult:
        account_sid = credentials.get("account_sid")
        auth_token = credentials.get("auth_token")
        from_number = credentials.get("from_number")
        if not (account_sid and auth_token and from_number):
            raise ChannelConfigurationError(
                "Twilio needs account_sid, auth_token and from_number configured."
            )

        # The whatsapp: prefix has to match on both ends of the conversation.
        if from_number.startswith("whatsapp:") and not to.startswith("whatsapp:"):
            to = f"whatsapp:{to}"

        form = {"To": to, "From": from_number, "Body": text[:MAX_BODY_CHARS]}
        try:
            async with httpx.AsyncClient(timeout=SEND_TIMEOUT_SECONDS) as client:
                response = await client.post(
                    f"{API_BASE_URL}/Accounts/{account_sid}/Messages.json",
                    data=form,
                    auth=(account_sid, auth_token),
                )
        except httpx.HTTPError as exc:
            logger.warning("twilio.send_transport_error", error=str(exc))
            return SendResult(None, accepted=False, error=f"transport: {exc}")

        if response.status_code >= 400:
            detail = response.text[:300]
            logger.warning("twilio.send_rejected", status=response.status_code)
            return SendResult(None, accepted=False, error=f"{response.status_code}: {detail}")

        return SendResult(str(response.json().get("sid") or "") or None, accepted=True)


def _strip_scheme(address: str) -> str:
    """``whatsapp:+919822011001`` and ``+919822011001`` are the same person."""
    return address.split(":", 1)[1] if ":" in address else address


def _parse_form(body: bytes) -> dict[str, str]:
    from urllib.parse import parse_qsl

    text = body.decode("utf-8", errors="strict")
    # Last value wins, matching Twilio's own canonicalisation.
    return dict(parse_qsl(text, keep_blank_values=True))


def form_encode(fields: dict[str, str]) -> bytes:
    """Helper for tests and for replaying a payload."""
    return urlencode(fields).encode("utf-8")
