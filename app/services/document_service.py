"""Document storage and the OCR-then-extract pipeline.

Uploads are content-addressed by SHA-256 so re-uploading the same deed is
recognised rather than duplicated — brokerages email the same file around
repeatedly, and extracting it twice costs money and produces two answers
someone then has to reconcile.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.document_extractor import classify_document, extract_document
from app.core.config import settings
from app.core.errors import DocumentProcessingError, NotFoundError
from app.core.logging import get_logger
from app.llm.gateway import CallContext, LLMGateway
from app.llm.pricing import estimate_cost_usd
from app.models import Document, DocumentExtraction
from app.models.enums import DocumentKind, DocumentStatus, LLMPurpose
from app.services.ocr import extract_text, tesseract_available

logger = get_logger(__name__)

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "image/jpeg", "image/jpg", "image/png", "image/tiff", "image/webp", "image/bmp",
}


def storage_path_for(org_id: uuid.UUID, document_id: uuid.UUID, filename: str) -> Path:
    """Namespace files by tenant so one tenant's directory holds only its own."""
    suffix = Path(filename).suffix.lower()[:12]
    directory = settings.document_storage_dir / str(org_id)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{document_id}{suffix}"


async def store_upload(
    db: AsyncSession,
    *,
    org_id: uuid.UUID,
    filename: str,
    content_type: str,
    data: bytes,
    uploaded_by_id: uuid.UUID | None = None,
    property_id: uuid.UUID | None = None,
    lead_id: uuid.UUID | None = None,
    declared_kind: DocumentKind = DocumentKind.UNKNOWN,
) -> tuple[Document, bool]:
    """Persist an upload. Returns ``(document, is_new)``."""
    normalised = (content_type or "").split(";")[0].strip().lower()
    if normalised not in ALLOWED_CONTENT_TYPES:
        raise DocumentProcessingError(
            f"'{content_type}' is not a supported document type. Upload a PDF or an image.",
            code="unsupported_document_type",
        )
    if not data:
        raise DocumentProcessingError("The uploaded file is empty.", code="document_empty")
    if len(data) > settings.max_upload_bytes:
        raise DocumentProcessingError(
            f"The file is larger than the {settings.max_upload_bytes // 1_048_576} MB limit.",
            code="document_too_large",
        )

    digest = hashlib.sha256(data).hexdigest()
    existing = await db.scalar(select(Document).where(Document.sha256 == digest))
    if existing is not None:
        logger.info("document.duplicate_upload", document_id=str(existing.id))
        return existing, False

    document = Document(
        id=uuid.uuid4(),
        org_id=org_id,
        original_filename=filename[:320],
        content_type=normalised,
        byte_size=len(data),
        sha256=digest,
        storage_path="",
        kind=declared_kind,
        kind_source="declared" if declared_kind is not DocumentKind.UNKNOWN else "pending",
        status=DocumentStatus.UPLOADED,
        uploaded_by_id=uploaded_by_id,
        property_id=property_id,
        lead_id=lead_id,
    )
    path = storage_path_for(org_id, document.id, filename)
    # Off the event loop: a 25 MB write would otherwise stall every other
    # request on this worker.
    await asyncio.to_thread(path.write_bytes, data)
    document.storage_path = str(path)

    db.add(document)
    await db.flush()
    logger.info(
        "document.stored",
        document_id=str(document.id),
        bytes=len(data),
        content_type=normalised,
    )
    return document, True


async def run_ocr(db: AsyncSession, document: Document) -> Document:
    """Extract page text, recording how it was obtained."""
    path = Path(document.storage_path)
    if not await asyncio.to_thread(path.is_file):
        document.status = DocumentStatus.OCR_FAILED
        document.status_detail = "The stored file is missing."
        await db.flush()
        raise NotFoundError("The stored document file is missing.", code="file_missing")

    if document.content_type != "application/pdf" and not await asyncio.to_thread(
        tesseract_available
    ):
        document.status = DocumentStatus.OCR_FAILED
        document.status_detail = (
            "No OCR engine is available. Install tesseract, or set TESSERACT_CMD."
        )
        await db.flush()
        raise DocumentProcessingError(document.status_detail, code="ocr_unavailable")

    document.status = DocumentStatus.OCR_RUNNING
    await db.flush()

    try:
        # OCR is CPU-bound and fully blocking; rendering a 40-page scan would
        # otherwise hold the event loop for minutes.
        result = await asyncio.to_thread(extract_text, path, document.content_type)
    except DocumentProcessingError as exc:
        document.status = DocumentStatus.OCR_FAILED
        document.status_detail = exc.message
        await db.flush()
        raise

    document.pages = [page.to_dict() for page in result.pages]
    document.page_count = result.page_count
    document.text_characters = result.character_count
    document.ocr_engine = result.engine
    document.ocr_mean_confidence = result.mean_confidence
    document.ocr_duration_ms = result.duration_ms
    document.has_text_layer = result.has_text_layer

    if result.is_empty:
        document.status = DocumentStatus.OCR_FAILED
        document.status_detail = (
            "No readable text was found. The scan may be blank, upside down or "
            "too low-resolution."
        )
    else:
        document.status = DocumentStatus.EXTRACTING

    await db.flush()
    logger.info(
        "document.ocr_complete",
        document_id=str(document.id),
        engine=result.engine,
        pages=result.page_count,
        characters=result.character_count,
    )
    return document


async def run_extraction(
    db: AsyncSession, gateway: LLMGateway, document: Document
) -> DocumentExtraction:
    """Classify if needed, extract fields, and store the attempt."""
    if not document.pages:
        raise DocumentProcessingError(
            "Run OCR before extraction.", code="document_not_ocred"
        )

    call_context = CallContext(
        purpose=LLMPurpose.DOCUMENT_EXTRACTION, document_id=document.id
    )

    if document.kind is DocumentKind.UNKNOWN:
        kind, confidence = await classify_document(
            gateway,
            document.pages,
            call_context=CallContext(
                purpose=LLMPurpose.DOCUMENT_CLASSIFICATION, document_id=document.id
            ),
        )
        document.kind = kind
        document.kind_source = "inferred"
        document.kind_confidence = confidence
        await db.flush()

    try:
        result = await extract_document(
            gateway,
            kind=document.kind,
            pages=document.pages,
            call_context=call_context,
            model=settings.anthropic_extraction_model
            if settings.llm_provider == "anthropic"
            else None,
        )
    except Exception as exc:
        document.status = DocumentStatus.EXTRACTION_FAILED
        document.status_detail = f"{type(exc).__name__}: {exc}"[:500]
        await db.flush()
        raise

    extraction = DocumentExtraction(
        org_id=document.org_id,
        document_id=document.id,
        schema_version=result.schema_version,
        document_kind=result.document_kind,
        fields=result.fields,
        field_evidence=result.evidence,
        red_flags=[flag.to_dict() for flag in result.red_flags],
        overall_confidence=result.overall_confidence,
        requires_review=result.requires_review,
        review_reason=result.review_reason,
        provider=result.provider,
        model=result.model,
        prompt_tokens=result.usage.prompt_tokens,
        completion_tokens=result.usage.completion_tokens,
        cost_usd=estimate_cost_usd(result.usage, result.model, result.provider),
        latency_ms=result.latency_ms,
    )
    db.add(extraction)

    document.status = (
        DocumentStatus.NEEDS_REVIEW if result.requires_review else DocumentStatus.EXTRACTED
    )
    document.status_detail = result.review_reason
    await db.flush()

    logger.info(
        "document.extracted",
        document_id=str(document.id),
        kind=str(document.kind),
        confidence=result.overall_confidence,
        red_flags=len(result.red_flags),
        requires_review=result.requires_review,
    )
    return extraction


async def process_document(
    db: AsyncSession, gateway: LLMGateway, document: Document
) -> DocumentExtraction:
    """OCR then extract, in one call."""
    await run_ocr(db, document)
    if document.status is DocumentStatus.OCR_FAILED:
        raise DocumentProcessingError(
            document.status_detail or "OCR failed.", code="ocr_failed"
        )
    return await run_extraction(db, gateway, document)


async def apply_review(
    db: AsyncSession,
    extraction: DocumentExtraction,
    *,
    reviewer_id: uuid.UUID | None,
    corrected_fields: dict[str, Any],
    notes: str | None,
    accept: bool,
) -> DocumentExtraction:
    """Record a human's corrections.

    Corrections are stored separately from the model's answer rather than
    overwriting it, so the original remains measurable — a correction is a
    labelled example, and losing the thing it corrected loses the label.
    """
    extraction.corrected_fields = {
        **(extraction.corrected_fields or {}),
        **(corrected_fields or {}),
    }
    extraction.review_notes = notes
    extraction.reviewed_by_id = reviewer_id
    extraction.reviewed_at = dt.datetime.now(dt.UTC)
    extraction.requires_review = not accept

    document = await db.scalar(select(Document).where(Document.id == extraction.document_id))
    if document is not None:
        document.status = (
            DocumentStatus.VERIFIED if accept else DocumentStatus.NEEDS_REVIEW
        )
    await db.flush()
    logger.info(
        "document.reviewed",
        extraction_id=str(extraction.id),
        corrected=sorted(corrected_fields or {}),
        accepted=accept,
    )
    return extraction
