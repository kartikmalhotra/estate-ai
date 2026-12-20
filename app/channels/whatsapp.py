"""WhatsApp Business via Meta's Cloud API."""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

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

GRAPH_API_VERSION = "v21.0"
GRAPH_BASE_URL = f"https://graph.facebook.com/{GRAPH_API_VERSION}"
SEND_TIMEOUT_SECONDS = 20.0

# WhatsApp truncates beyond this; splitting mid-sentence reads worse than a
# short reply, and the assistant is instructed to be brief anyway.
MAX_BODY_CHARS = 4096


class WhatsAppAdapter(ChannelAdapter):
    name = "whatsapp_cloud"
    channel = Channel.WHATSAPP

    def verify_signature(self, *, body: bytes, headers: dict[str, str], secret: str) -> bool:
        """Verify Meta's ``X-Hub-Signature-256`` header.

        The digest is over the raw request body, so the route must hand us
        the exact bytes received — re-serialising the parsed JSON produces a
        different digest and every request would be rejected.
        """
        if not secret:
            raise ChannelConfigurationError(
                "No WhatsApp app secret configured for this organisation."
            )
        provided = (headers.get("x-hub-signature-256") or "").strip()
        if not provided.startswith("sha256="):
            return False

        expected = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, provided.removeprefix("sha256="))

    def challenge_response(self, params: dict[str, str], secret: str) -> str | None:
        """Answer Meta's subscription handshake.

        Meta GETs the webhook with a verify token when it is first
        registered, and expects the challenge echoed back.
        """
        if params.get("hub.mode") != "subscribe":
            return None
        token = params.get("hub.verify_token") or ""
        if not secret or not hmac.compare_digest(token, secret):
            logger.warning("whatsapp.challenge_token_mismatch")
            return None
        return params.get("hub.challenge")

    def parse_inbound(self, payload: dict[str, Any]) -> list[InboundMessage]:
        messages: list[InboundMessage] = []

        for entry in payload.get("entry") or []:
            for change in entry.get("changes") or []:
                value = change.get("value") or {}
                metadata = value.get("metadata") or {}
                recipient = str(
                    metadata.get("display_phone_number")
                    or metadata.get("phone_number_id")
                    or ""
                )
                # Contacts carry the sender's profile name, keyed by wa_id.
                names = {
                    str(contact.get("wa_id")): (contact.get("profile") or {}).get("name")
                    for contact in value.get("contacts") or []
                }

                for message in value.get("messages") or []:
                    text = self._extract_text(message)
                    if text is None:
                        # Image, sticker, location, reaction — nothing to
                        # qualify on, and answering "I can't read that" to a
                        # reaction emoji is worse than silence.
                        logger.info(
                            "whatsapp.unsupported_message_type",
                            message_type=message.get("type"),
                        )
                        continue

                    sender = str(message.get("from") or "")
                    messages.append(
                        InboundMessage(
                            external_id=str(message.get("id") or ""),
                            sender=sender,
                            recipient=recipient,
                            text=text,
                            channel=self.channel,
                            sender_name=names.get(sender),
                            raw=message,
                        )
                    )
        return messages

    @staticmethod
    def _extract_text(message: dict[str, Any]) -> str | None:
        """Pull readable text out of the message types we can act on."""
        kind = message.get("type")
        if kind == "text":
            return str((message.get("text") or {}).get("body") or "")
        if kind == "button":
            return str((message.get("button") or {}).get("text") or "")
        if kind == "interactive":
            interactive = message.get("interactive") or {}
            for key in ("button_reply", "list_reply"):
                if reply := interactive.get(key):
                    return str(reply.get("title") or "")
            return None
        return None

    async def send(self, *, to: str, text: str, credentials: dict[str, Any]) -> SendResult:
        phone_number_id = credentials.get("phone_number_id")
        access_token = credentials.get("access_token")
        if not phone_number_id or not access_token:
            raise ChannelConfigurationError(
                "WhatsApp needs phone_number_id and access_token configured."
            )

        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to,
            "type": "text",
            "text": {"preview_url": False, "body": text[:MAX_BODY_CHARS]},
        }

        try:
            async with httpx.AsyncClient(timeout=SEND_TIMEOUT_SECONDS) as client:
                response = await client.post(
                    f"{GRAPH_BASE_URL}/{phone_number_id}/messages",
                    json=payload,
                    headers={"Authorization": f"Bearer {access_token}"},
                )
        except httpx.HTTPError as exc:
            logger.warning("whatsapp.send_transport_error", error=str(exc))
            return SendResult(None, accepted=False, error=f"transport: {exc}")

        if response.status_code >= 400:
            # Surfaced, not raised: the caller records a failed delivery and
            # the lead is still intact.
            detail = response.text[:300]
            logger.warning(
                "whatsapp.send_rejected", status=response.status_code, detail=detail
            )
            return SendResult(None, accepted=False, error=f"{response.status_code}: {detail}")

        body = response.json()
        message_id = ((body.get("messages") or [{}])[0]).get("id")
        return SendResult(str(message_id) if message_id else None, accepted=True)
