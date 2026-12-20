"""Conversations and messages across web chat, WhatsApp and voice."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TenantScoped, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import JSONColumn, StringEnum, UTCDateTime
from app.models.enums import Channel, ConversationStatus, MessageRole


class Conversation(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    __tablename__ = "conversations"
    __extra_table_args__ = (
        # Inbound WhatsApp and voice webhooks arrive keyed by the provider's
        # thread id; this is how we find the conversation to append to.
        UniqueConstraint(
            "org_id", "channel", "external_ref", name="uq_conversations_org_channel_ref"
        ),
        Index("ix_conversations_lead", "lead_id", "created_at"),
        Index("ix_conversations_status", "org_id", "status"),
    )

    lead_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("leads.id", ondelete="CASCADE")
    )
    channel: Mapped[Channel] = mapped_column(
        StringEnum(Channel), default=Channel.WEB, nullable=False
    )
    # Anonymous web visitor session, WhatsApp wa_id, or telephony call sid.
    external_ref: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[ConversationStatus] = mapped_column(
        StringEnum(ConversationStatus), default=ConversationStatus.ACTIVE, nullable=False
    )
    assigned_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    handoff_reason: Mapped[str | None] = mapped_column(String(240))
    handed_off_at: Mapped[dt.datetime | None] = mapped_column(UTCDateTime())
    last_message_at: Mapped[dt.datetime | None] = mapped_column(UTCDateTime())
    message_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )

    @property
    def needs_human(self) -> bool:
        return self.status in {ConversationStatus.AWAITING_HUMAN, ConversationStatus.HANDED_OFF}


class Message(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    """A single turn.

    Assistant turns keep the tool calls that produced them and the listing ids
    they cited, so an answer can always be traced back to the rows it was
    grounded in — the audit the faithfulness eval scores against.
    """

    __tablename__ = "messages"
    __extra_table_args__ = (Index("ix_messages_conversation", "conversation_id", "created_at"),)

    conversation_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[MessageRole] = mapped_column(StringEnum(MessageRole), nullable=False)
    content: Mapped[str] = mapped_column(Text, default="", nullable=False)

    # The provider's own id for an inbound message; null for anything this
    # system generated. Carries the deduplication constraint above.
    external_id: Mapped[str | None] = mapped_column(String(128))

    tool_calls: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONColumn(), default=list, nullable=False
    )
    citations: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONColumn(), default=list, nullable=False
    )

    provider: Mapped[str | None] = mapped_column(String(40))
    model: Mapped[str | None] = mapped_column(String(80))
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    cost_usd: Mapped[float | None] = mapped_column(Float)
    latency_ms: Mapped[int | None] = mapped_column(Integer)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
