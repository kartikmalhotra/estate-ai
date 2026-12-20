"""Follow-up work and the messages it sends.

``Task`` is the intent ("call this lead back on Thursday"); ``OutboundMessage``
is the record of an actual send, kept separately so delivery receipts and
suppression have somewhere to live.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TenantScoped, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import JSONColumn, StringEnum
from app.models.enums import Channel, DeliveryStatus, TaskKind, TaskStatus


class Task(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    __tablename__ = "tasks"
    __extra_table_args__ = (
        # The worker's hot query: what is due, oldest first.
        Index("ix_tasks_due", "status", "due_at"),
        Index("ix_tasks_lead", "lead_id", "status"),
        Index("ix_tasks_assignee", "org_id", "assigned_user_id", "status", "due_at"),
        # Guards against a retried webhook queueing the same follow-up twice.
        UniqueConstraint("org_id", "idempotency_key", name="uq_tasks_org_idempotency_key"),
    )

    lead_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("leads.id", ondelete="CASCADE")
    )
    appointment_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("appointments.id", ondelete="CASCADE")
    )
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE")
    )
    assigned_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )

    kind: Mapped[TaskKind] = mapped_column(StringEnum(TaskKind), nullable=False)
    status: Mapped[TaskStatus] = mapped_column(
        StringEnum(TaskStatus), default=TaskStatus.PENDING, nullable=False
    )
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    due_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))

    # Whether a human must do this, or the worker may act on it unattended.
    autonomous: Mapped[bool] = mapped_column(default=False, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    last_error: Mapped[str | None] = mapped_column(Text)
    idempotency_key: Mapped[str | None] = mapped_column(String(128))

    payload: Mapped[dict[str, Any]] = mapped_column(JSONColumn(), default=dict, nullable=False)
    result: Mapped[dict[str, Any]] = mapped_column(JSONColumn(), default=dict, nullable=False)

    @property
    def is_exhausted(self) -> bool:
        return self.attempts >= self.max_attempts


class OutboundMessage(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    __tablename__ = "outbound_messages"
    __extra_table_args__ = (
        Index("ix_outbound_messages_lead", "lead_id", "created_at"),
        Index("ix_outbound_messages_status", "org_id", "status"),
        UniqueConstraint(
            "org_id", "provider_message_id", name="uq_outbound_messages_provider_id"
        ),
    )

    lead_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("leads.id", ondelete="CASCADE")
    )
    task_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("tasks.id", ondelete="SET NULL")
    )
    channel: Mapped[Channel] = mapped_column(StringEnum(Channel), nullable=False)
    to_address: Mapped[str] = mapped_column(String(320), nullable=False)
    template: Mapped[str | None] = mapped_column(String(120))
    subject: Mapped[str | None] = mapped_column(String(240))
    body: Mapped[str] = mapped_column(Text, nullable=False)

    status: Mapped[DeliveryStatus] = mapped_column(
        StringEnum(DeliveryStatus), default=DeliveryStatus.QUEUED, nullable=False
    )
    provider: Mapped[str | None] = mapped_column(String(40))
    provider_message_id: Mapped[str | None] = mapped_column(String(128))
    sent_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    delivered_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    failed_reason: Mapped[str | None] = mapped_column(Text)
