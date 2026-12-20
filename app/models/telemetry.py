"""Per-call model telemetry.

One row per language-model request. This is the source of truth for the cost
and latency dashboard, and for answering "why did last month cost that much"
broken down by tenant and by purpose.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import Boolean, Float, Index, Integer, String, Text, Uuid, text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TenantScoped, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import JSONColumn, StringEnum
from app.models.enums import LLMPurpose


class LLMCall(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    __tablename__ = "llm_calls"
    __extra_table_args__ = (
        Index("ix_llm_calls_purpose_time", "org_id", "purpose", "created_at"),
        Index("ix_llm_calls_model_time", "model", "created_at"),
        # Partial index: failures are rare, and the alerting query only wants those.
        Index(
            "ix_llm_calls_failures",
            "org_id",
            "created_at",
            postgresql_where=text("NOT success"),
        ),
    )

    purpose: Mapped[LLMPurpose] = mapped_column(StringEnum(LLMPurpose), nullable=False)
    provider: Mapped[str] = mapped_column(String(40), nullable=False)
    model: Mapped[str] = mapped_column(String(80), nullable=False)

    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cached_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # How many round trips the tool-calling loop needed to reach an answer.
    tool_iterations: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    success: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(80))
    error_detail: Mapped[str | None] = mapped_column(Text)
    # Set when the primary provider failed and the fallback answered instead.
    fell_back_from: Mapped[str | None] = mapped_column(String(40))

    conversation_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True))
    document_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True))
    lead_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True))
    request_id: Mapped[str | None] = mapped_column(String(64))

    extra: Mapped[dict[str, Any]] = mapped_column(JSONColumn(), default=dict, nullable=False)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens
