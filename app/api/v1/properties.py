"""Listing catalogue endpoints."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Query, status
from sqlalchemy import func, select

from app.agents.listing_enrichment import enrich_listing
from app.api.deps import CurrentOrg, CurrentPrincipal, Db, Gateway, RequireAgent, RequireManager
from app.core.config import settings
from app.core.errors import ConflictError, NotFoundError
from app.core.logging import get_logger
from app.llm.gateway import CallContext
from app.models import Property, PropertyMedia
from app.models.enums import ListingType, LLMPurpose, PropertyStatus, PropertyType
from app.schemas.common import Message, Page
from app.schemas.property import (
    EmbedResponse,
    EnrichmentOut,
    PropertyCreate,
    PropertyOut,
    PropertyUpdate,
)
from app.services.property_service import (
    LISTABLE_STATUSES,
    PropertyFilters,
    apply_description,
    build_search_document,
    get_property,
    get_property_by_reference,
    refresh_embeddings,
    search_properties,
    serialize_property,
)

router = APIRouter(prefix="/v1/properties", tags=["properties"])
logger = get_logger(__name__)


def _visible_privately(principal: CurrentPrincipal) -> bool:
    """Owner contact details are for staff only, never for the chat widget."""
    return principal.user is not None


@router.get("", response_model=Page[PropertyOut], summary="Search listings")
async def list_properties(
    principal: CurrentPrincipal,
    db: Db,
    gateway: Gateway,
    city: Annotated[str | None, Query()] = None,
    locality: Annotated[str | None, Query()] = None,
    budget_min: Annotated[float | None, Query(gt=0)] = None,
    budget_max: Annotated[float | None, Query(gt=0)] = None,
    bedrooms_min: Annotated[int | None, Query(ge=0, le=40)] = None,
    property_type: Annotated[PropertyType | None, Query()] = None,
    listing_type: Annotated[ListingType | None, Query()] = None,
    min_area_sqft: Annotated[float | None, Query(gt=0)] = None,
    amenities: Annotated[list[str] | None, Query()] = None,
    q: Annotated[
        str | None,
        Query(max_length=500, description="Free text, used for semantic ranking."),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[PropertyOut]:
    filters = PropertyFilters(
        city=city,
        localities=[locality] if locality else [],
        budget_min=budget_min,
        budget_max=budget_max,
        bedrooms_min=bedrooms_min,
        property_types=[str(property_type)] if property_type else [],
        listing_type=listing_type,
        min_area_sqft=min_area_sqft,
        amenities=amenities or [],
    )

    embedding = None
    if q and settings.vector_search_available:
        try:
            vectors = await gateway.embed([q])
            embedding = vectors[0] if vectors else None
        except Exception:
            # Ranking degrades to cheapest-first; the results are still correct.
            logger.warning("properties.embedding_unavailable")

    listings = await search_properties(
        db, filters, limit=limit + offset, query_text=q, embedding=embedding
    )
    total = await db.scalar(
        select(func.count()).select_from(Property).where(Property.status.in_(LISTABLE_STATUSES))
    )
    window = listings[offset : offset + limit]
    private = _visible_privately(principal)
    return Page[PropertyOut](
        items=[
            PropertyOut(**serialize_property(listing, include_private=private))
            for listing in window
        ],
        total=int(total or 0),
        limit=limit,
        offset=offset,
    )


@router.get("/{property_id}", response_model=PropertyOut, summary="Fetch one listing")
async def read_property(property_id: uuid.UUID, principal: CurrentPrincipal, db: Db) -> PropertyOut:
    listing = await get_property(db, property_id)
    if listing is None:
        raise NotFoundError("Listing not found.")
    # Staff can see any listing; the public may only see live ones.
    if not _visible_privately(principal) and not listing.is_listed:
        raise NotFoundError("Listing not found.")
    return PropertyOut(**serialize_property(listing, include_private=_visible_privately(principal)))


@router.post(
    "",
    response_model=PropertyOut,
    status_code=status.HTTP_201_CREATED,
    summary="Add a listing",
)
async def create_property(payload: PropertyCreate, principal: RequireAgent, db: Db) -> PropertyOut:
    if await get_property_by_reference(db, payload.reference_code):
        raise ConflictError(
            f"A listing with reference '{payload.reference_code}' already exists.",
            code="reference_taken",
        )

    data = payload.model_dump(exclude={"media"})
    listing = Property(org_id=principal.org_id, listed_by_id=principal.user_id, **data)
    listing.search_document = build_search_document(listing)
    db.add(listing)
    await db.flush()

    for item in payload.media:
        db.add(
            PropertyMedia(
                org_id=principal.org_id,
                property_id=listing.id,
                **item.model_dump(),
            )
        )
    await db.commit()
    await db.refresh(listing)
    logger.info("property.created", reference=listing.reference_code)
    return PropertyOut(**serialize_property(listing, include_private=True))


@router.patch("/{property_id}", response_model=PropertyOut, summary="Update a listing")
async def update_property(
    property_id: uuid.UUID, payload: PropertyUpdate, principal: RequireAgent, db: Db
) -> PropertyOut:
    listing = await get_property(db, property_id)
    if listing is None:
        raise NotFoundError("Listing not found.")

    changes = payload.model_dump(exclude_unset=True)
    for key, value in changes.items():
        setattr(listing, key, value)

    if changes:
        # The embedding is now stale; the text it was built from changed.
        listing.search_document = build_search_document(listing)
        listing.embedding_updated_at = None
    await db.commit()
    await db.refresh(listing)
    logger.info("property.updated", reference=listing.reference_code, fields=sorted(changes))
    return PropertyOut(**serialize_property(listing, include_private=True))


@router.delete("/{property_id}", response_model=Message, summary="Withdraw a listing")
async def withdraw_property(property_id: uuid.UUID, principal: RequireManager, db: Db) -> Message:
    """Withdraws rather than deletes.

    Enquiries, visits and documents reference a listing; deleting the row
    would orphan the history of every deal that touched it.
    """
    listing = await get_property(db, property_id)
    if listing is None:
        raise NotFoundError("Listing not found.")
    listing.status = PropertyStatus.WITHDRAWN
    await db.commit()
    return Message(message=f"Listing {listing.reference_code} withdrawn.")


@router.post(
    "/{property_id}/enrich",
    response_model=EnrichmentOut,
    summary="Draft the public description for a listing",
)
async def enrich_property(
    property_id: uuid.UUID,
    principal: RequireAgent,
    org: CurrentOrg,
    db: Db,
    gateway: Gateway,
    apply: Annotated[
        bool, Query(description="Save the description when it passes the checks.")
    ] = True,
) -> EnrichmentOut:
    """Write a listing's description from its own facts.

    Staff-triggered rather than automatic: this rewrites customer-facing copy,
    and a draft that fails its checks is discarded rather than published, so
    somebody should be there to see that happen.
    """
    listing = await get_property(db, property_id)
    if listing is None:
        raise NotFoundError("Listing not found.")

    result = await enrich_listing(
        gateway,
        listing,
        org_name=org.name,
        call_context=CallContext(purpose=LLMPurpose.LISTING_ENRICHMENT),
    )

    applied = False
    if result.accepted and apply:
        apply_description(listing, result.description)
        await db.commit()
        applied = True
        logger.info("property.description_enriched", reference=listing.reference_code)
    elif not result.accepted:
        logger.warning(
            "property.enrichment_rejected",
            reference=listing.reference_code,
            problems=result.rejected_claims,
        )

    return EnrichmentOut(
        reference_code=listing.reference_code,
        accepted=result.accepted,
        applied=applied,
        description=result.description,
        rejected_claims=result.rejected_claims,
        attempts=result.attempts,
    )


@router.post(
    "/embeddings/refresh",
    response_model=EmbedResponse,
    summary="Recompute embeddings for listings that need them",
)
async def refresh_listing_embeddings(
    principal: RequireManager,
    db: Db,
    gateway: Gateway,
    org: CurrentOrg,
    force: Annotated[bool, Query(description="Re-embed every listing.")] = False,
    batch_size: Annotated[int, Query(ge=1, le=64)] = 16,
) -> EmbedResponse:
    if not settings.vector_search_available:
        return EmbedResponse(
            embedded=0,
            skipped=0,
            message=(
                "Vector search is not available: it needs PostgreSQL with pgvector "
                "and an embedding provider configured."
            ),
        )

    listings = list(await db.scalars(select(Property)))
    pending = [
        listing
        for listing in listings
        if force or listing.embedding is None or listing.embedding_updated_at is None
    ]

    embedded = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        for listing in batch:
            listing.search_document = build_search_document(listing)
        vectors = await gateway.embed([listing.search_document for listing in batch])
        await refresh_embeddings(db, batch, vectors)
        embedded += len(batch)
    await db.commit()

    return EmbedResponse(
        embedded=embedded,
        skipped=len(listings) - embedded,
        message=f"Embedded {embedded} of {len(listings)} listings.",
    )
