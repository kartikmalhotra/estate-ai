"""Chat payloads for the buyer assistant and the qualifier."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from pydantic import BaseModel, EmailStr, Field

from app.models.enums import Channel


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    # Only used when the server has no conversation to load history from.
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    conversation_id: uuid.UUID | None = Field(
        default=None, description="Continue an existing conversation."
    )
    # Anonymous browser session; lets a visitor keep one thread without login.
    session_ref: str | None = Field(default=None, max_length=128)
    channel: Channel = Channel.WEB


class QualifyRequest(ChatRequest):
    """A chat turn that also builds a lead record."""

    lead_id: uuid.UUID | None = None
    phone: str | None = Field(default=None, max_length=32)
    email: EmailStr | None = None
    full_name: str | None = Field(default=None, max_length=200)


class Citation(BaseModel):
    kind: str
    ref: str
    label: str


class ChatUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    iterations: int = 0
    model: str = ""
    provider: str = ""


class ChatResponse(BaseModel):
    message: str
    conversation_id: uuid.UUID
    properties: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    # False when the answer was rewritten or refused because it was not
    # supported by tool results.
    grounded: bool = True
    handoff_requested: bool = False
    usage: ChatUsage = ChatUsage()


class QualifyResponse(ChatResponse):
    lead_id: uuid.UUID
    lead_score: int = 0
    lead_status: str = ""
    missing_information: list[str] = Field(default_factory=list)
    appointment: dict[str, Any] | None = None


class IntakeResponse(ChatResponse):
    """An owner-intake turn. ``draft`` is the unpublished listing, if any."""

    draft: dict[str, Any] | None = None
    missing_information: list[str] = Field(default_factory=list)
