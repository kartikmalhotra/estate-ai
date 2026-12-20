"""Property document intelligence: the uploaded file and what we read out of it.

Split in two deliberately. ``Document`` is the immutable artefact plus OCR
output; ``DocumentExtraction`` is one attempt at structuring it. Re-running a
newer prompt or model adds a row rather than overwriting the old answer, which
is what makes extraction accuracy measurable over time.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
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
from app.db.types import JSONColumn, StringEnum
from app.models.enums import DocumentKind, DocumentStatus


class Document(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    __tablename__ = "documents"
    __extra_table_args__ = (
        # Re-uploading the same file is common; dedupe within a tenant.
        UniqueConstraint("org_id", "sha256", name="uq_documents_org_id_sha256"),
        Index("ix_documents_status", "org_id", "status"),
        Index("ix_documents_property", "property_id"),
    )

    property_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("properties.id", ondelete="SET NULL")
    )
    lead_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("leads.id", ondelete="SET NULL")
    )
    uploaded_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )

    original_filename: Mapped[str] = mapped_column(String(320), nullable=False)
    content_type: Mapped[str] = mapped_column(String(120), nullable=False)
    byte_size: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    storage_path: Mapped[str] = mapped_column(Text, nullable=False)

    kind: Mapped[DocumentKind] = mapped_column(
        StringEnum(DocumentKind), default=DocumentKind.UNKNOWN, nullable=False
    )
    # Whether the kind was asserted by the uploader or inferred by the model.
    kind_source: Mapped[str] = mapped_column(String(24), default="declared", nullable=False)
    kind_confidence: Mapped[float | None] = mapped_column(Float)

    status: Mapped[DocumentStatus] = mapped_column(
        StringEnum(DocumentStatus), default=DocumentStatus.UPLOADED, nullable=False
    )
    status_detail: Mapped[str | None] = mapped_column(Text)

    page_count: Mapped[int | None] = mapped_column(Integer)
    # [{"page": 1, "text": "...", "confidence": 0.94}] — page granularity is
    # what lets an extracted field cite where it came from.
    pages: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONColumn(), default=list, nullable=False
    )
    text_characters: Mapped[int | None] = mapped_column(Integer)
    ocr_engine: Mapped[str | None] = mapped_column(String(40))
    ocr_mean_confidence: Mapped[float | None] = mapped_column(Float)
    ocr_duration_ms: Mapped[int | None] = mapped_column(Integer)
    # True when the PDF carried a real text layer and OCR was not needed.
    has_text_layer: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    extractions: Mapped[list[DocumentExtraction]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="desc(DocumentExtraction.created_at)",
        lazy="selectin",
    )

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.get("text", "") for page in (self.pages or []))

    @property
    def latest_extraction(self) -> DocumentExtraction | None:
        return self.extractions[0] if self.extractions else None

    @property
    def is_terminal(self) -> bool:
        return self.status in {
            DocumentStatus.VERIFIED,
            DocumentStatus.OCR_FAILED,
            DocumentStatus.EXTRACTION_FAILED,
        }


class DocumentExtraction(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    __tablename__ = "document_extractions"
    __extra_table_args__ = (
        Index("ix_document_extractions_document", "document_id", "created_at"),
        Index("ix_document_extractions_review", "org_id", "requires_review"),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    # Bumped whenever the target schema changes, so old rows stay interpretable.
    schema_version: Mapped[str] = mapped_column(String(16), default="1", nullable=False)
    document_kind: Mapped[DocumentKind] = mapped_column(
        StringEnum(DocumentKind), default=DocumentKind.UNKNOWN, nullable=False
    )

    # The structured result, shaped by the schema for this document kind.
    fields: Mapped[dict[str, Any]] = mapped_column(JSONColumn(), default=dict, nullable=False)
    # Per-field {"value_confidence": float, "page": int, "quote": str}.
    field_evidence: Mapped[dict[str, Any]] = mapped_column(
        JSONColumn(), default=dict, nullable=False
    )
    # [{"code": "...", "severity": "high", "message": "...", "page": 3}]
    red_flags: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONColumn(), default=list, nullable=False
    )

    overall_confidence: Mapped[float | None] = mapped_column(Float)
    requires_review: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    review_reason: Mapped[str | None] = mapped_column(Text)

    provider: Mapped[str | None] = mapped_column(String(40))
    model: Mapped[str | None] = mapped_column(String(80))
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    cost_usd: Mapped[float | None] = mapped_column(Float)
    latency_ms: Mapped[int | None] = mapped_column(Integer)

    reviewed_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    reviewed_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    review_notes: Mapped[str | None] = mapped_column(Text)
    # What a human said the answer should have been. Every correction here is
    # a labelled example the accuracy eval can be extended with.
    corrected_fields: Mapped[dict[str, Any]] = mapped_column(
        JSONColumn(), default=dict, nullable=False
    )

    document: Mapped[Document] = relationship(back_populates="extractions")

    @property
    def accepted_fields(self) -> dict[str, Any]:
        """Human corrections win over the model's answer."""
        return {**(self.fields or {}), **(self.corrected_fields or {})}
