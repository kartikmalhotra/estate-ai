"""Listing search, serialisation and embedding upkeep.

Search is hybrid. Structured constraints (budget, bedrooms, city) are applied
in SQL because they are hard requirements a buyer stated. Ranking within those
results is either semantic, when embeddings are available and the buyer
described what they want in prose, or cheapest-first, which is the behaviour
buyers expect by default.
"""

from __future__ import annotations

import datetime as dt
import statistics
import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Select, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import get_logger
from app.models import Property
from app.models.enums import FurnishingStatus, ListingType, PropertyStatus, PropertyType
from app.services.finance import format_inr

logger = get_logger(__name__)

# Listings a buyer may be shown. Sold and withdrawn stock is excluded here
# rather than at each call site, so no caller can accidentally surface it.
LISTABLE_STATUSES = (PropertyStatus.AVAILABLE, PropertyStatus.UNDER_OFFER)

MAX_RESULTS = 50


@dataclass(slots=True)
class PropertyFilters:
    """Hard constraints. Anything None is simply not constrained."""

    city: str | None = None
    localities: list[str] = field(default_factory=list)
    budget_min: float | None = None
    budget_max: float | None = None
    bedrooms_min: int | None = None
    bedrooms_max: int | None = None
    bathrooms_min: int | None = None
    property_types: list[str] = field(default_factory=list)
    listing_type: ListingType | None = None
    min_area_sqft: float | None = None
    amenities: list[str] = field(default_factory=list)
    reference_codes: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """Human-readable summary, echoed back so the buyer can correct us."""
        parts: list[str] = []
        if self.bedrooms_min:
            parts.append(f"{self.bedrooms_min}+ bedrooms")
        if self.property_types:
            parts.append("/".join(self.property_types))
        if self.localities:
            parts.append("in " + ", ".join(self.localities))
        elif self.city:
            parts.append(f"in {self.city}")
        if self.budget_max:
            parts.append(f"under {format_inr(self.budget_max)}")
        if self.amenities:
            parts.append("with " + ", ".join(self.amenities))
        return ", ".join(parts) or "no filters"

    @property
    def is_empty(self) -> bool:
        return not any(
            [
                self.city,
                self.localities,
                self.budget_min,
                self.budget_max,
                self.bedrooms_min,
                self.bedrooms_max,
                self.bathrooms_min,
                self.property_types,
                self.min_area_sqft,
                self.amenities,
                self.reference_codes,
            ]
        )


def _apply_filters(stmt: Select, filters: PropertyFilters) -> Select:
    stmt = stmt.where(Property.status.in_(LISTABLE_STATUSES))

    if filters.reference_codes:
        # An explicit reference lookup ignores the soft filters entirely.
        return stmt.where(Property.reference_code.in_(filters.reference_codes))

    if filters.city:
        stmt = stmt.where(Property.city.ilike(f"%{filters.city.strip()}%"))
    if filters.localities:
        stmt = stmt.where(
            or_(*[Property.locality.ilike(f"%{loc.strip()}%") for loc in filters.localities])
        )
    if filters.budget_min is not None:
        stmt = stmt.where(Property.price >= filters.budget_min)
    if filters.budget_max is not None:
        stmt = stmt.where(Property.price <= filters.budget_max)
    if filters.bedrooms_min is not None:
        stmt = stmt.where(Property.bedrooms >= filters.bedrooms_min)
    if filters.bedrooms_max is not None:
        stmt = stmt.where(Property.bedrooms <= filters.bedrooms_max)
    if filters.bathrooms_min is not None:
        stmt = stmt.where(Property.bathrooms >= filters.bathrooms_min)
    if filters.min_area_sqft is not None:
        stmt = stmt.where(Property.area_sqft >= filters.min_area_sqft)
    if filters.property_types:
        stmt = stmt.where(Property.property_type.in_([t.strip() for t in filters.property_types]))
    if filters.listing_type is not None:
        stmt = stmt.where(Property.listing_type == filters.listing_type)
    return stmt


def _matches_amenities(listing: Property, required: list[str]) -> bool:
    """Amenity matching happens in Python.

    The column is a JSON array, and querying it portably across PostgreSQL and
    SQLite is not worth the branching for a list this short.
    """
    if not required:
        return True
    have = {str(a).strip().lower() for a in (listing.amenities or [])}
    return all(any(want.strip().lower() in amenity for amenity in have) for want in required)


async def search_properties(
    db: AsyncSession,
    filters: PropertyFilters,
    *,
    limit: int = 12,
    query_text: str | None = None,
    embedding: list[float] | None = None,
) -> list[Property]:
    """Return listings matching ``filters``, best first.

    ``embedding`` is the caller's pre-computed vector for ``query_text``; it is
    passed in rather than computed here so one embedding can be reused across
    several searches in a single conversation turn.
    """
    limit = max(1, min(limit, MAX_RESULTS))
    # Over-fetch so amenity post-filtering does not under-fill the page.
    fetch = limit * 4 if filters.amenities else limit

    stmt = _apply_filters(select(Property), filters)

    use_vector = (
        embedding is not None
        and settings.vector_search_available
        and Property.embedding is not None
    )
    if use_vector:
        # Cosine distance: smaller is closer.
        stmt = stmt.where(Property.embedding.isnot(None)).order_by(
            Property.embedding.cosine_distance(embedding)
        )
    else:
        if query_text:
            logger.debug("property_search.lexical_fallback", reason="no embedding")
        stmt = stmt.order_by(Property.price.asc(), Property.created_at.desc())

    result = await db.execute(stmt.limit(fetch))
    listings: list[Property] = list(result.scalars().unique())

    if filters.amenities:
        listings = [p for p in listings if _matches_amenities(p, filters.amenities)]
    return listings[:limit]


async def get_property(db: AsyncSession, property_id: uuid.UUID) -> Property | None:
    return await db.scalar(select(Property).where(Property.id == property_id))


async def get_property_by_reference(db: AsyncSession, reference: str) -> Property | None:
    return await db.scalar(select(Property).where(Property.reference_code == reference.strip()))


def build_search_document(listing: Property) -> str:
    """The text an embedding is computed from.

    Includes the facts buyers phrase searches around — size, rooms, locality,
    amenities — and excludes owner contact details, which must never reach a
    model or a similarity index.
    """
    bits = [
        listing.title,
        f"{listing.bedrooms} BHK" if listing.bedrooms else "",
        str(listing.property_type).replace("_", " "),
        f"for {listing.listing_type}",
        listing.locality or "",
        listing.city,
        listing.state or "",
        f"{listing.area_sqft:.0f} sqft",
        f"{listing.bathrooms} bathrooms" if listing.bathrooms else "",
        str(listing.furnishing).replace("_", " "),
        format_inr(listing.price),
        " ".join(str(a) for a in (listing.amenities or [])),
        listing.description or "",
    ]
    return " | ".join(part for part in bits if part).strip()


# --- Owner intake drafts ---------------------------------------------------

# Draft references carry a D so an unverified intake record is never mistaken
# for live stock in an export, a WhatsApp message or a conversation.
_DRAFT_INFIX = "D"

# Below this there is no meaningful distribution to report, and quoting a
# "market range" from one or two listings is worse than admitting we cannot say.
MIN_COMPARABLES = 3


def _city_prefix(city: str) -> str:
    letters = "".join(ch for ch in city.upper() if ch.isalpha())
    return letters[:3] or "GEN"


def draft_title(
    *,
    bedrooms: int | None,
    property_type: PropertyType,
    locality: str | None,
    city: str,
) -> str:
    """A provisional title, replaced by whoever verifies the listing."""
    kind = str(property_type).replace("_", " ")
    head = f"{bedrooms} BHK {kind}" if bedrooms else kind.capitalize()
    return f"{head} in {locality or city}"[:240]


async def next_draft_reference(db: AsyncSession, org_id: uuid.UUID, city: str) -> str:
    """The next free draft code for this organisation, e.g. ``PUN-D004``.

    The org filter is explicit rather than left to the ORM's tenant scoping,
    because this scan exists to satisfy a per-org unique constraint and reading
    one tenant's codes while writing another's row would be a silent collision.
    """
    prefix = f"{_city_prefix(city)}-{_DRAFT_INFIX}"
    codes = await db.scalars(
        select(Property.reference_code).where(
            Property.org_id == org_id,
            Property.reference_code.like(f"{prefix}%"),
        )
    )
    highest = 0
    for code in codes:
        suffix = code[len(prefix) :]
        if suffix.isdigit():
            highest = max(highest, int(suffix))
    return f"{prefix}{highest + 1:03d}"


async def find_matching_draft(
    db: AsyncSession,
    org_id: uuid.UUID,
    *,
    city: str,
    listing_type: ListingType,
    price: float,
    area_sqft: float,
) -> Property | None:
    """An existing draft that looks like the same property.

    An owner repeating themselves, or a model calling the tool twice, must not
    leave two drafts of one flat for a colleague to reconcile.
    """
    return await db.scalar(
        select(Property).where(
            Property.org_id == org_id,
            Property.status == PropertyStatus.DRAFT,
            Property.city.ilike(city.strip()),
            Property.listing_type == listing_type,
            Property.price == price,
            Property.area_sqft == area_sqft,
        )
    )


async def create_draft_listing(
    db: AsyncSession,
    org_id: uuid.UUID,
    *,
    city: str,
    listing_type: ListingType,
    property_type: PropertyType,
    price: float,
    area_sqft: float,
    locality: str | None = None,
    bedrooms: int = 0,
    bathrooms: int = 0,
    furnishing: FurnishingStatus = FurnishingStatus.UNFURNISHED,
    description: str = "",
    amenities: list[str] | None = None,
    owner_name: str | None = None,
    owner_phone: str | None = None,
    listed_by_id: uuid.UUID | None = None,
) -> tuple[Property, bool]:
    """Record a property an owner wants to list, as an unpublished draft.

    Returns the listing and whether it was newly created. The status is always
    DRAFT: ``LISTABLE_STATUSES`` excludes it, so nothing recorded here can reach
    a buyer until a human moves it on.
    """
    existing = await find_matching_draft(
        db, org_id, city=city, listing_type=listing_type, price=price, area_sqft=area_sqft
    )
    if existing is not None:
        return existing, False

    listing = Property(
        org_id=org_id,
        reference_code=await next_draft_reference(db, org_id, city),
        title=draft_title(
            bedrooms=bedrooms, property_type=property_type, locality=locality, city=city
        ),
        description=description,
        property_type=property_type,
        listing_type=listing_type,
        status=PropertyStatus.DRAFT,
        price=price,
        area_sqft=area_sqft,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        furnishing=furnishing,
        locality=locality,
        city=city.strip(),
        amenities=amenities or [],
        proximity={},
        owner_name=owner_name,
        owner_phone=owner_phone,
        listed_by_id=listed_by_id,
        # Populate the collection up front. Serialising a listing reads its
        # media, and on a row that has just been flushed that would be a lazy
        # load — which raises under asyncio rather than returning the empty
        # list it is bound to be.
        media=[],
    )
    listing.search_document = build_search_document(listing)
    db.add(listing)
    await db.flush()
    logger.info("property.draft_created", reference=listing.reference_code, city=listing.city)
    return listing, True


async def comparable_prices(
    db: AsyncSession,
    *,
    city: str,
    listing_type: ListingType,
    property_type: PropertyType | None = None,
    locality: str | None = None,
    bedrooms: int | None = None,
) -> dict[str, Any]:
    """What comparable live listings are actually asking.

    Deliberately returns a distribution and a count rather than a valuation:
    the agency's own stock is not a valuation, and the owner is entitled to
    know how thin the comparison is.
    """
    filters = PropertyFilters(
        city=city,
        localities=[locality] if locality else [],
        property_types=[str(property_type)] if property_type else [],
        listing_type=listing_type,
        bedrooms_min=bedrooms,
        bedrooms_max=bedrooms,
    )
    listings = await search_properties(db, filters, limit=MAX_RESULTS)

    # Fall back to the whole city when a locality is too thin to say anything.
    widened = False
    if len(listings) < MIN_COMPARABLES and locality:
        filters.localities = []
        listings = await search_properties(db, filters, limit=MAX_RESULTS)
        widened = True

    prices = sorted(listing.price for listing in listings)
    payload: dict[str, Any] = {
        "comparables": len(prices),
        "city": city,
        "locality": None if widened else locality,
        "widened_to_city": widened,
        "listing_type": str(listing_type),
        "bedrooms": bedrooms,
    }
    if len(prices) < MIN_COMPARABLES:
        payload["enough_data"] = False
        payload["note"] = (
            f"Only {len(prices)} comparable listing(s) on our books. That is too few to "
            "describe a range; say so rather than quoting a figure."
        )
        return payload

    per_sqft = [listing.price / listing.area_sqft for listing in listings if listing.area_sqft > 0]
    payload.update(
        enough_data=True,
        median=round(statistics.median(prices)),
        median_display=format_inr(statistics.median(prices)),
        low=round(prices[0]),
        low_display=format_inr(prices[0]),
        high=round(prices[-1]),
        high_display=format_inr(prices[-1]),
        median_per_sqft=round(statistics.median(per_sqft)) if per_sqft else None,
    )
    return payload


def apply_description(listing: Property, description: str) -> None:
    """Replace a listing's public copy.

    The search document is rebuilt from it and the embedding marked stale,
    because the text the vector was computed from has just changed.
    """
    listing.description = description.strip()
    listing.search_document = build_search_document(listing)
    listing.embedding_updated_at = None


def serialize_property(listing: Property, *, include_private: bool = False) -> dict[str, Any]:
    """Shape a listing for API responses and tool output.

    ``include_private`` gates owner contact details behind an authenticated
    agent; the buyer-facing assistant never sets it.
    """
    payload: dict[str, Any] = {
        "id": str(listing.id),
        "reference_code": listing.reference_code,
        "title": listing.title,
        "description": listing.description,
        "property_type": str(listing.property_type),
        "listing_type": str(listing.listing_type),
        "status": str(listing.status),
        "price": listing.price,
        "price_display": format_inr(listing.price),
        "maintenance_monthly": listing.maintenance_monthly,
        "area_sqft": listing.area_sqft,
        "carpet_area_sqft": listing.carpet_area_sqft,
        "bedrooms": listing.bedrooms,
        "bathrooms": listing.bathrooms,
        "balconies": listing.balconies,
        "floor": listing.floor,
        "total_floors": listing.total_floors,
        "furnishing": str(listing.furnishing),
        "age_years": listing.age_years,
        "possession_date": (
            listing.possession_date.isoformat() if listing.possession_date else None
        ),
        "locality": listing.locality,
        "city": listing.city,
        "state": listing.state,
        "pincode": listing.pincode,
        "amenities": list(listing.amenities or []),
        "proximity": dict(listing.proximity or {}),
        "rera_id": listing.rera_id,
        "price_negotiable": listing.price_negotiable,
        "media": [
            {"kind": m.kind, "url": m.url, "caption": m.caption}
            for m in sorted(listing.media or [], key=lambda m: m.position)
        ],
    }
    if include_private:
        payload |= {
            "owner_name": listing.owner_name,
            "owner_phone": listing.owner_phone,
            "listed_by_id": str(listing.listed_by_id) if listing.listed_by_id else None,
        }
    return payload


def summarize_for_model(listing: Property) -> dict[str, Any]:
    """A compact view for the model's context.

    Full records waste tokens and bury the comparable facts; the reference
    code is included so the model can cite a listing precisely.
    """
    return {
        "ref": listing.reference_code,
        "title": listing.title,
        "type": str(listing.property_type),
        "price": listing.price,
        "price_display": format_inr(listing.price),
        "bedrooms": listing.bedrooms,
        "bathrooms": listing.bathrooms,
        "area_sqft": listing.area_sqft,
        "locality": listing.locality,
        "city": listing.city,
        "furnishing": str(listing.furnishing),
        "amenities": list(listing.amenities or [])[:8],
        "status": str(listing.status),
        "possession": (listing.possession_date.isoformat() if listing.possession_date else None),
    }


async def refresh_embeddings(
    db: AsyncSession,
    listings: list[Property],
    vectors: list[list[float]],
) -> None:
    """Attach freshly computed vectors to listings."""
    if len(listings) != len(vectors):
        raise ValueError("listings and vectors must be the same length")
    now = dt.datetime.now(dt.UTC)
    for listing, vector in zip(listings, vectors, strict=True):
        listing.embedding = vector
        listing.embedding_updated_at = now
    await db.flush()
