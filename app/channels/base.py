"""The contract every messaging provider implements.

WhatsApp Business (Meta), Twilio and the rest disagree on payload shape,
signature scheme and send API. Everything above this module works with
:class:`InboundMessage`, so adding a provider is a new adapter rather than a
change to the qualifier, the worker or the webhook route.

Two things are non-negotiable for any adapter:

* **Signature verification.** A webhook is a public endpoint. Without it,
  anyone who learns the URL can inject messages into a brokerage's
  conversations, impersonate a buyer, and make the agent book visits.
* **A provider message id.** Providers retry delivery, so the same message
  arrives more than once. Without a stable id there is nothing to deduplicate
  on, and a buyer gets answered twice.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

from app.models.enums import Channel


@dataclass(slots=True)
class InboundMessage:
    """One message received from a provider, normalised."""

    # Stable per provider; the deduplication key.
    external_id: str
    # The sender, in whatever form the provider uses — usually E.164.
    sender: str
    # The brokerage's own number or account that received it.
    recipient: str
    text: str
    channel: Channel
    sender_name: str | None = None
    # Present for a voice call: the transcript and the call's duration.
    transcript_of_call: bool = False
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


@dataclass(slots=True)
class SendResult:
    """What came back from a send attempt."""

    provider_message_id: str | None
    accepted: bool
    error: str | None = None


class ChannelAdapter(abc.ABC):
    """A messaging provider."""

    name: str
    channel: Channel

    @abc.abstractmethod
    def verify_signature(
        self, *, body: bytes, headers: dict[str, str], secret: str
    ) -> bool:
        """Whether this payload genuinely came from the provider.

        Implementations must compare digests in constant time, and must
        return False rather than raising on a malformed header — a crafted
        header should not be able to produce a 500 and a stack trace.
        """

    @abc.abstractmethod
    def parse_inbound(self, payload: dict[str, Any]) -> list[InboundMessage]:
        """Pull messages out of a webhook body.

        Returns a list because providers batch. Delivery receipts, read
        receipts and status callbacks yield an empty list rather than an
        error: they are valid payloads that simply contain no message.
        """

    @abc.abstractmethod
    async def send(
        self, *, to: str, text: str, credentials: dict[str, Any]
    ) -> SendResult:
        """Send a message. Must not raise for an upstream rejection."""

    def challenge_response(self, params: dict[str, str], secret: str) -> str | None:
        """Answer a provider's subscription handshake, if it has one.

        Meta performs a GET challenge when a webhook is first registered;
        Twilio does not. Returning None means "this provider has no
        handshake", which the route turns into a 404.
        """
        return None


class ChannelConfigurationError(Exception):
    """A tenant has not finished configuring this channel."""
