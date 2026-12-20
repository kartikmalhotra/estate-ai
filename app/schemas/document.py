"""Document intelligence payloads."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from pydantic import BaseModel, Field

from app.models.enums import DocumentKind, DocumentStatus
from app.schemas.common import Schema


class DocumentOut(Schema):
    id: uuid.UUID
    original_filename: str
    content_type: str
    byte_size: int
    kind: DocumentKind
    kind_source: str
    kind_confidence: float | None = None
    status: DocumentStatus
    status_detail: str | None = None
    page_count: int | None = None
    text_characters: int | None = None
    ocr_engine: str | None = None
    ocr_mean_confidence: float | None = None
    has_text_layer: bool
    property_id: uuid.UUID | None = None
    lead_id: uuid.UUID | None = None
    created_at: dt.datetime


class RedFlagOut(BaseModel):
    code: str
    severity: str
    message: str
    page: int | None = None
    quote: str | None = None
    source: str = "rule"


class ExtractionOut(Schema):
    id: uuid.UUID
    document_id: uuid.UUID
    schema_version: str
    document_kind: DocumentKind
    fields: dict[str, Any] = Field(default_factory=dict)
    field_evidence: dict[str, Any] = Field(default_factory=dict)
    red_flags: list[dict[str, Any]] = Field(default_factory=list)
    overall_confidence: float | None = None
    requires_review: bool
    review_reason: str | None = None
    provider: str | None = None
    model: str | None = None
    cost_usd: float | None = None
    latency_ms: int | None = None
    reviewed_at: dt.datetime | None = None
    review_notes: str | None = None
    corrected_fields: dict[str, Any] = Field(default_factory=dict)
    created_at: dt.datetime


class DocumentDetail(BaseModel):
    document: DocumentOut
    extraction: ExtractionOut | None = None
    # Page text is large; returned only when explicitly requested.
    pages: list[dict[str, Any]] | None = None


class DocumentUploadResponse(BaseModel):
    document: DocumentOut
    queued: bool = Field(
        description="True when processing was handed to the background worker."
    )
    message: str


class ReviewRequest(BaseModel):
    corrected_fields: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Field values the reviewer corrected. These become labelled "
            "examples the extraction eval can be extended with."
        ),
    )
    notes: str | None = Field(default=None, max_length=4000)
    accept: bool = Field(
        default=True, description="True marks the document verified; false leaves it in review."
    )


class DocumentFilter(BaseModel):
    kind: DocumentKind | None = None
    status: DocumentStatus | None = None
    requires_review: bool | None = None
    property_id: uuid.UUID | None = None
