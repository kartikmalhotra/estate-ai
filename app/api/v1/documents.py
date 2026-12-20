"""Document intelligence endpoints."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, Query, UploadFile, status
from sqlalchemy import func, select

from app.api.deps import Db, Gateway, RequireAgent, RequireManager
from app.core.errors import ConflictError, NotFoundError
from app.core.logging import get_logger
from app.models import Document, DocumentExtraction
from app.models.enums import DocumentKind, DocumentStatus
from app.schemas.common import Message, Page
from app.schemas.document import (
    DocumentDetail,
    DocumentOut,
    DocumentUploadResponse,
    ExtractionOut,
    ReviewRequest,
)
from app.services.document_service import apply_review, process_document, store_upload

router = APIRouter(prefix="/v1/documents", tags=["documents"])
logger = get_logger(__name__)


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a property document for extraction",
)
async def upload_document(
    principal: RequireAgent,
    db: Db,
    gateway: Gateway,
    file: Annotated[UploadFile, File(description="PDF or image of the document.")],
    kind: Annotated[DocumentKind, Form()] = DocumentKind.UNKNOWN,
    property_id: Annotated[uuid.UUID | None, Form()] = None,
    lead_id: Annotated[uuid.UUID | None, Form()] = None,
    process_now: Annotated[
        bool,
        Form(
            description=(
                "Process inline and wait. Convenient for testing; in production "
                "leave false so the worker handles it, because OCR plus two model "
                "passes can take minutes."
            )
        ),
    ] = False,
) -> DocumentUploadResponse:
    data = await file.read()
    document, is_new = await store_upload(
        db,
        org_id=principal.org_id,
        filename=file.filename or "upload",
        content_type=file.content_type or "application/octet-stream",
        data=data,
        uploaded_by_id=principal.user_id,
        property_id=property_id,
        lead_id=lead_id,
        declared_kind=kind,
    )
    await db.commit()

    if not is_new:
        return DocumentUploadResponse(
            document=DocumentOut.model_validate(document),
            queued=False,
            message="This file has already been uploaded; returning the existing record.",
        )

    if process_now:
        await process_document(db, gateway, document)
        await db.commit()
        await db.refresh(document)
        return DocumentUploadResponse(
            document=DocumentOut.model_validate(document),
            queued=False,
            message=f"Processed. Status: {document.status}.",
        )

    from app.workers.queue import enqueue_document_processing

    queued = await enqueue_document_processing(principal.org_id, document.id)
    return DocumentUploadResponse(
        document=DocumentOut.model_validate(document),
        queued=queued,
        message=(
            "Queued for processing."
            if queued
            else (
                "Stored, but the background worker is unreachable. Re-run "
                "processing once it is available, or call with process_now=true."
            )
        ),
    )


@router.get("", response_model=Page[DocumentOut], summary="List documents")
async def list_documents(
    principal: RequireAgent,
    db: Db,
    kind: Annotated[DocumentKind | None, Query()] = None,
    doc_status: Annotated[DocumentStatus | None, Query(alias="status")] = None,
    requires_review: Annotated[bool | None, Query()] = None,
    property_id: Annotated[uuid.UUID | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[DocumentOut]:
    stmt = select(Document)
    count_stmt = select(func.count()).select_from(Document)

    if kind is not None:
        stmt = stmt.where(Document.kind == kind)
        count_stmt = count_stmt.where(Document.kind == kind)
    if doc_status is not None:
        stmt = stmt.where(Document.status == doc_status)
        count_stmt = count_stmt.where(Document.status == doc_status)
    if property_id is not None:
        stmt = stmt.where(Document.property_id == property_id)
        count_stmt = count_stmt.where(Document.property_id == property_id)
    if requires_review is True:
        stmt = stmt.where(Document.status == DocumentStatus.NEEDS_REVIEW)
        count_stmt = count_stmt.where(Document.status == DocumentStatus.NEEDS_REVIEW)

    rows = await db.scalars(
        stmt.order_by(Document.created_at.desc()).limit(limit).offset(offset)
    )
    total = await db.scalar(count_stmt)
    return Page[DocumentOut](
        items=[DocumentOut.model_validate(row) for row in rows],
        total=int(total or 0),
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentDetail,
    summary="Fetch a document and its latest extraction",
)
async def read_document(
    document_id: uuid.UUID,
    principal: RequireAgent,
    db: Db,
    include_pages: Annotated[
        bool, Query(description="Include the full OCR text; large.")
    ] = False,
) -> DocumentDetail:
    document = await db.scalar(select(Document).where(Document.id == document_id))
    if document is None:
        raise NotFoundError("Document not found.")

    extraction = document.latest_extraction
    return DocumentDetail(
        document=DocumentOut.model_validate(document),
        extraction=ExtractionOut.model_validate(extraction) if extraction else None,
        pages=document.pages if include_pages else None,
    )


@router.post(
    "/{document_id}/process",
    response_model=DocumentDetail,
    summary="Run or re-run OCR and extraction",
)
async def reprocess_document(
    document_id: uuid.UUID, principal: RequireAgent, db: Db, gateway: Gateway
) -> DocumentDetail:
    """Re-running adds a new extraction rather than replacing the old one.

    That is what makes a prompt or model change measurable: the previous
    answer stays on the record to compare against.
    """
    document = await db.scalar(select(Document).where(Document.id == document_id))
    if document is None:
        raise NotFoundError("Document not found.")

    extraction = await process_document(db, gateway, document)
    await db.commit()
    await db.refresh(document)
    return DocumentDetail(
        document=DocumentOut.model_validate(document),
        extraction=ExtractionOut.model_validate(extraction),
    )


@router.get(
    "/{document_id}/extractions",
    response_model=list[ExtractionOut],
    summary="Every extraction attempt for a document",
)
async def list_extractions(
    document_id: uuid.UUID, principal: RequireAgent, db: Db
) -> list[ExtractionOut]:
    rows = await db.scalars(
        select(DocumentExtraction)
        .where(DocumentExtraction.document_id == document_id)
        .order_by(DocumentExtraction.created_at.desc())
    )
    return [ExtractionOut.model_validate(row) for row in rows]


@router.post(
    "/extractions/{extraction_id}/review",
    response_model=ExtractionOut,
    summary="Record a reviewer's corrections",
)
async def review_extraction(
    extraction_id: uuid.UUID,
    payload: ReviewRequest,
    principal: RequireAgent,
    db: Db,
) -> ExtractionOut:
    extraction = await db.scalar(
        select(DocumentExtraction).where(DocumentExtraction.id == extraction_id)
    )
    if extraction is None:
        raise NotFoundError("Extraction not found.")

    updated = await apply_review(
        db,
        extraction,
        reviewer_id=principal.user_id,
        corrected_fields=payload.corrected_fields,
        notes=payload.notes,
        accept=payload.accept,
    )
    await db.commit()
    return ExtractionOut.model_validate(updated)


@router.delete(
    "/{document_id}",
    response_model=Message,
    summary="Delete a document and its stored file",
)
async def delete_document(
    document_id: uuid.UUID, principal: RequireManager, db: Db
) -> Message:
    """Hard delete, including the file on disk.

    Unlike a listing, a document is personal data a client may ask to have
    removed, so this genuinely removes it rather than hiding it.
    """
    import asyncio
    from pathlib import Path

    document = await db.scalar(select(Document).where(Document.id == document_id))
    if document is None:
        raise NotFoundError("Document not found.")
    if document.status is DocumentStatus.VERIFIED:
        raise ConflictError(
            "A verified document cannot be deleted; it is part of the transaction record.",
            code="document_verified",
        )

    path = Path(document.storage_path)
    await db.delete(document)
    await db.commit()

    try:
        await asyncio.to_thread(path.unlink, True)
    except OSError:
        # The row is gone either way; a leftover file is a cleanup job, not a
        # reason to fail the caller's request.
        logger.warning("document.file_unlink_failed", path=str(path))

    return Message(message="Document deleted.")
