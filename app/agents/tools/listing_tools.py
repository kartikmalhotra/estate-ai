"""Tools that record a property an owner wants to list.

These write to the catalogue, so they are offered only to the intake agent and
never to a buyer-facing one. Two limits are enforced here rather than in the
prompt, because a prompt is not a permission: everything created is a DRAFT,
and a listing that is already live cannot be edited by a model at all.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.agents.tools.property_tools import parse_amount
from app.agents.tools.registry import Citation, Tool, ToolContext, ToolOutcome
from app.core.logging import get_logger
from app.models import Property
from app.models.enums import FurnishingStatus, ListingType, PropertyStatus, PropertyType
from app.services.property_service import (
    build_search_document,
    comparable_prices,
    create_draft_listing,
    draft_title,
    get_property_by_reference,
    serialize_property,
)

logger = get_logger(__name__)

PropertyTypeName = Literal[
    "apartment", "villa", "independent_house", "plot", "office", "retail", "warehouse", "other"
]
ListingTypeName = Literal["sale", "rent"]
FurnishingName = Literal["unfurnished", "semi_furnished", "furnished"]

# Types where a bedroom count is part of the listing; a plot or a warehouse has
# none, and asking the owner for one makes the agent look like it is not reading.
_RESIDENTIAL = frozenset(
    {PropertyType.APARTMENT, PropertyType.VILLA, PropertyType.INDEPENDENT_HOUSE}
)


def missing_listing_fields(listing: Property) -> list[str]:
    """What a colleague still needs before this draft can be verified."""
    missing: list[str] = []
    if not listing.locality:
        missing.append("locality")
    if listing.property_type in _RESIDENTIAL:
        if not listing.bedrooms:
            missing.append("bedrooms")
        if not listing.bathrooms:
            missing.append("bathrooms")
    if not listing.owner_name:
        missing.append("owner_name")
    if not listing.owner_phone:
        missing.append("owner_phone")
    if not listing.description:
        missing.append("description")
    return missing


def _draft_payload(listing: Property, *, created: bool) -> dict[str, object]:
    return {
        "reference": listing.reference_code,
        "status": str(listing.status),
        "created": created,
        "title": listing.title,
        "still_missing": missing_listing_fields(listing),
    }


class DraftListingArgs(BaseModel):
    city: str = Field(max_length=120, description="City the property is in.")
    listing_type: ListingTypeName = Field(
        description="Whether the owner wants to sell the property or rent it out."
    )
    property_type: PropertyTypeName = Field(description="What kind of property it is.")
    price: float = Field(
        gt=0,
        description=(
            "Expected price in rupees: the total for a sale, or the monthly rent for a "
            "rental. Accepts '1.2 Cr' or 12000000."
        ),
    )
    area_sqft: float = Field(gt=0, description="Built-up area in square feet.")

    locality: str | None = Field(default=None, max_length=160, description="Neighbourhood.")
    bedrooms: int = Field(default=0, ge=0, le=20)
    bathrooms: int = Field(default=0, ge=0, le=20)
    furnishing: FurnishingName = "unfurnished"
    description: str = Field(
        default="", max_length=2000, description="The owner's own description, as given."
    )
    amenities: list[str] = Field(
        default_factory=list, max_length=20, description="e.g. ['lift', 'parking', 'gym']."
    )
    owner_name: str | None = Field(default=None, max_length=200)
    owner_phone: str | None = Field(default=None, max_length=32)

    @field_validator("price", "area_sqft", mode="before")
    @classmethod
    def _coerce_amount(cls, value: object) -> object:
        return parse_amount(value) if isinstance(value, str) else value


class DraftListingTool(Tool[DraftListingArgs]):
    name = "draft_listing"
    description = (
        "Record a property an owner wants to list, as an unpublished draft for a "
        "colleague to verify. Call this as soon as you know the city, whether it is "
        "for sale or rent, the property type, the area and the expected price."
    )
    args_model = DraftListingArgs
    mutates_state = True

    async def run(self, args: DraftListingArgs, ctx: ToolContext) -> ToolOutcome:
        listing, created = await create_draft_listing(
            ctx.db,
            ctx.org_id,
            city=args.city,
            listing_type=ListingType(args.listing_type),
            property_type=PropertyType(args.property_type),
            price=args.price,
            area_sqft=args.area_sqft,
            locality=args.locality,
            bedrooms=args.bedrooms,
            bathrooms=args.bathrooms,
            furnishing=FurnishingStatus(args.furnishing),
            description=args.description,
            amenities=args.amenities,
            owner_name=args.owner_name,
            owner_phone=args.owner_phone,
            listed_by_id=ctx.user_id,
        )
        payload = _draft_payload(listing, created=created)
        if not created:
            payload["note"] = (
                "This property was already recorded. Nothing was changed — use "
                "update_draft_listing to add or correct details."
            )
        return ToolOutcome(
            content=json.dumps(payload, ensure_ascii=False),
            data={
                "draft": serialize_property(listing),
                "still_missing": missing_listing_fields(listing),
            },
            citations=[
                Citation(
                    kind="listing",
                    ref=listing.reference_code,
                    label=listing.title,
                    detail={"status": str(listing.status)},
                )
            ],
        )


class UpdateDraftListingArgs(BaseModel):
    reference_code: str = Field(
        max_length=64, description="The draft's reference code, as draft_listing returned it."
    )

    locality: str | None = Field(default=None, max_length=160)
    bedrooms: int | None = Field(default=None, ge=0, le=20)
    bathrooms: int | None = Field(default=None, ge=0, le=20)
    balconies: int | None = Field(default=None, ge=0, le=20)
    floor: int | None = Field(default=None, ge=-5, le=200)
    total_floors: int | None = Field(default=None, ge=0, le=200)
    age_years: int | None = Field(default=None, ge=0, le=150)
    furnishing: FurnishingName | None = None
    price: float | None = Field(default=None, gt=0, description="Corrected expected price.")
    maintenance_monthly: float | None = Field(default=None, ge=0)
    area_sqft: float | None = Field(default=None, gt=0)
    carpet_area_sqft: float | None = Field(default=None, gt=0)
    description: str | None = Field(default=None, max_length=2000)
    amenities: list[str] | None = Field(default=None, max_length=20)
    state: str | None = Field(default=None, max_length=120)
    pincode: str | None = Field(default=None, max_length=12)
    rera_id: str | None = Field(default=None, max_length=64)
    owner_name: str | None = Field(default=None, max_length=200)
    owner_phone: str | None = Field(default=None, max_length=32)

    @field_validator("price", "area_sqft", "carpet_area_sqft", "maintenance_monthly", mode="before")
    @classmethod
    def _coerce_amount(cls, value: object) -> object:
        return parse_amount(value) if isinstance(value, str) else value


class UpdateDraftListingTool(Tool[UpdateDraftListingArgs]):
    name = "update_draft_listing"
    description = (
        "Add or correct details on a draft you created earlier in this conversation. "
        "Record what the owner tells you as soon as they tell you."
    )
    args_model = UpdateDraftListingArgs
    mutates_state = True

    async def run(self, args: UpdateDraftListingArgs, ctx: ToolContext) -> ToolOutcome:
        listing = await get_property_by_reference(ctx.db, args.reference_code)
        if listing is None:
            return ToolOutcome(
                content=(
                    f"No listing '{args.reference_code}' exists. Use the reference code "
                    "draft_listing returned, or call draft_listing first."
                ),
                is_error=True,
            )
        if listing.status is not PropertyStatus.DRAFT:
            # The one thing this agent must never do: move the price of stock
            # that is already on the market.
            logger.warning(
                "intake.live_listing_edit_refused",
                reference=listing.reference_code,
                status=str(listing.status),
            )
            return ToolOutcome(
                content=(
                    f"{listing.reference_code} is already a live listing, so it cannot be "
                    "changed here. Tell the owner a colleague will handle any change to it, "
                    "and use handoff_to_human."
                ),
                is_error=True,
            )

        changes = args.model_dump(exclude_unset=True, exclude={"reference_code"})
        changes = {key: value for key, value in changes.items() if value is not None}
        if not changes:
            return ToolOutcome(
                content="No fields were given to update.",
                is_error=True,
            )

        if "furnishing" in changes:
            changes["furnishing"] = FurnishingStatus(changes["furnishing"])
        for key, value in changes.items():
            setattr(listing, key, value)

        # The title was generated from facts that may have just changed, and the
        # embedding was built from text that certainly has.
        listing.title = draft_title(
            bedrooms=listing.bedrooms,
            property_type=listing.property_type,
            locality=listing.locality,
            city=listing.city,
        )
        listing.search_document = build_search_document(listing)
        listing.embedding_updated_at = None
        await ctx.db.flush()

        logger.info(
            "property.draft_updated",
            reference=listing.reference_code,
            fields=sorted(changes),
        )
        return ToolOutcome(
            content=json.dumps(
                {**_draft_payload(listing, created=False), "updated": sorted(changes)},
                ensure_ascii=False,
            ),
            data={
                "draft": serialize_property(listing),
                "still_missing": missing_listing_fields(listing),
            },
        )


class PriceGuidanceArgs(BaseModel):
    city: str = Field(max_length=120)
    listing_type: ListingTypeName = Field(description="Compare against sales or rentals.")
    property_type: PropertyTypeName | None = None
    locality: str | None = Field(default=None, max_length=160)
    bedrooms: int | None = Field(default=None, ge=0, le=20)


class PriceGuidanceTool(Tool[PriceGuidanceArgs]):
    name = "price_guidance"
    description = (
        "What comparable listings on the agency's books are asking. Use this for any "
        "question about what a property is worth, and report the range and the number "
        "of comparables exactly as returned. This is not a valuation."
    )
    args_model = PriceGuidanceArgs

    async def run(self, args: PriceGuidanceArgs, ctx: ToolContext) -> ToolOutcome:
        payload = await comparable_prices(
            ctx.db,
            city=args.city,
            listing_type=ListingType(args.listing_type),
            property_type=PropertyType(args.property_type) if args.property_type else None,
            locality=args.locality,
            bedrooms=args.bedrooms,
        )
        return ToolOutcome(
            content=json.dumps(payload, ensure_ascii=False),
            data={"price_guidance": payload},
            citations=[
                Citation(
                    kind="comparables",
                    ref=f"{args.city}:{args.listing_type}",
                    label=(
                        f"{payload['comparables']} comparable listing(s) in "
                        f"{payload.get('locality') or args.city}"
                    ),
                )
            ],
        )
