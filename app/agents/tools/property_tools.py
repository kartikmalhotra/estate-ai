"""Tools that read the listing catalogue and compute financial figures.

Every number a buyer is given comes from one of these: listing facts from the
database, loan figures from closed-form formulas. The model's job is to choose
the tool and explain the result, never to supply the figures itself.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.agents.tools.registry import Citation, Tool, ToolContext, ToolOutcome
from app.core.config import settings
from app.llm.gateway import LLMGateway
from app.models.enums import ListingType
from app.services.finance import affordable_price, calculate_emi, format_inr
from app.services.property_service import (
    PropertyFilters,
    get_property_by_reference,
    search_properties,
    summarize_for_model,
)

# Indian budget shorthand. Buyers type "1.2 Cr" far more often than 12000000,
# and small models are unreliable at expanding it, so the tool accepts both.
_UNIT_MULTIPLIERS = {
    "cr": 10_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "l": 100_000,
    "lac": 100_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "k": 1_000,
    "m": 1_000_000,
}


def parse_amount(value: float | int | str | None) -> float | None:
    """Normalise a budget to plain rupees."""
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)

    text = str(value).strip().lower().replace(",", "").replace("₹", "").replace("rs.", "")
    text = text.replace("rs", "").strip()
    if not text:
        return None

    for unit, multiplier in sorted(_UNIT_MULTIPLIERS.items(), key=lambda kv: -len(kv[0])):
        if text.endswith(unit):
            number = text[: -len(unit)].strip()
            try:
                return float(number) * multiplier
            except ValueError:
                return None
    try:
        return float(text)
    except ValueError:
        return None


class SearchListingsArgs(BaseModel):
    city: str | None = Field(
        default=None, description="City to search in, for example 'Pune' or 'Noida'."
    )
    localities: list[str] = Field(
        default_factory=list,
        description="Neighbourhoods or micro-markets, e.g. ['Baner', 'Wakad'].",
    )
    bedrooms_min: int | None = Field(
        default=None, ge=0, le=20, description="Minimum bedroom count (3 for a 3BHK)."
    )
    budget_max: float | None = Field(
        default=None,
        description="Maximum price in rupees. Accepts '1.2 Cr' or 12000000.",
    )
    budget_min: float | None = Field(default=None, description="Minimum price in rupees.")
    property_types: list[str] = Field(
        default_factory=list,
        description="apartment, villa, independent_house, plot, office, retail, warehouse.",
    )
    listing_type: Literal["sale", "rent"] | None = Field(
        default=None, description="Whether the buyer wants to buy or rent."
    )
    min_area_sqft: float | None = Field(default=None, description="Minimum built-up area.")
    amenities: list[str] = Field(
        default_factory=list,
        description="Required amenities, e.g. ['gym', 'parking', 'metro'].",
    )
    query: str | None = Field(
        default=None,
        description="The buyer's own words, used for semantic ranking.",
    )
    limit: int = Field(default=6, ge=1, le=20)

    @field_validator("budget_max", "budget_min", "min_area_sqft", mode="before")
    @classmethod
    def _coerce_amount(cls, value: object) -> object:
        return parse_amount(value) if isinstance(value, str) else value


class SearchListingsTool(Tool[SearchListingsArgs]):
    name = "search_listings"
    description = (
        "Search the agency's property catalogue. Returns only real listings that are "
        "currently on the market. Use this before describing any property to a buyer."
    )
    args_model = SearchListingsArgs

    def __init__(self, gateway: LLMGateway | None = None) -> None:
        self._gateway = gateway

    async def run(self, args: SearchListingsArgs, ctx: ToolContext) -> ToolOutcome:
        filters = PropertyFilters(
            city=args.city,
            localities=args.localities,
            budget_min=args.budget_min,
            budget_max=args.budget_max,
            bedrooms_min=args.bedrooms_min,
            property_types=args.property_types,
            listing_type=ListingType(args.listing_type) if args.listing_type else None,
            min_area_sqft=args.min_area_sqft,
            amenities=args.amenities,
        )

        embedding: list[float] | None = None
        if args.query and self._gateway and settings.vector_search_available:
            try:
                vectors = await self._gateway.embed([args.query])
                embedding = vectors[0] if vectors else None
            except Exception:
                # Lexical ordering still returns correct results, just less
                # well ranked — not worth failing the buyer's search over.
                embedding = None

        listings = await search_properties(
            ctx.db, filters, limit=args.limit, query_text=args.query, embedding=embedding
        )

        if not listings:
            return ToolOutcome(
                content=(
                    f"No listings match {filters.describe()}. "
                    "Suggest relaxing one constraint — budget, locality or bedroom count."
                ),
                data={"filters": filters.describe(), "results": []},
            )

        summaries = [summarize_for_model(listing) for listing in listings]
        citations = [
            Citation(
                kind="listing",
                ref=listing.reference_code,
                label=listing.title,
                detail={"id": str(listing.id), "price": listing.price},
            )
            for listing in listings
        ]
        return ToolOutcome(
            content=(
                f"{len(summaries)} listings match {filters.describe()}:\n"
                + json.dumps(summaries, ensure_ascii=False)
            ),
            data={"filters": filters.describe(), "results": listings},
            citations=citations,
        )


class GetListingArgs(BaseModel):
    reference_code: str = Field(
        description="The listing reference code exactly as returned by search_listings."
    )


class GetListingTool(Tool[GetListingArgs]):
    name = "get_listing_details"
    description = (
        "Fetch the full record for one listing by its reference code, including "
        "description, amenities, floor and possession date."
    )
    args_model = GetListingArgs

    async def run(self, args: GetListingArgs, ctx: ToolContext) -> ToolOutcome:
        listing = await get_property_by_reference(ctx.db, args.reference_code)
        if listing is None:
            return ToolOutcome(
                content=(
                    f"No listing with reference '{args.reference_code}' exists. "
                    "Do not describe it; search again instead."
                ),
                is_error=True,
            )

        detail = summarize_for_model(listing) | {
            "description": listing.description,
            "floor": listing.floor,
            "total_floors": listing.total_floors,
            "carpet_area_sqft": listing.carpet_area_sqft,
            "maintenance_monthly": listing.maintenance_monthly,
            "price_negotiable": listing.price_negotiable,
            "rera_id": listing.rera_id,
            "proximity_metres": dict(listing.proximity or {}),
        }
        return ToolOutcome(
            content=json.dumps(detail, ensure_ascii=False),
            data={"results": [listing]},
            citations=[
                Citation(
                    kind="listing",
                    ref=listing.reference_code,
                    label=listing.title,
                    detail={"id": str(listing.id)},
                )
            ],
        )


class CompareListingsArgs(BaseModel):
    reference_codes: list[str] = Field(
        min_length=2, max_length=5, description="Two to five listing reference codes."
    )


class CompareListingsTool(Tool[CompareListingsArgs]):
    name = "compare_listings"
    description = (
        "Compare listings side by side on price, price per square foot, size, rooms "
        "and amenities. Use when a buyer is weighing specific options."
    )
    args_model = CompareListingsArgs

    async def run(self, args: CompareListingsArgs, ctx: ToolContext) -> ToolOutcome:
        rows: list[dict[str, object]] = []
        missing: list[str] = []
        found = []

        for code in args.reference_codes:
            listing = await get_property_by_reference(ctx.db, code)
            if listing is None:
                missing.append(code)
                continue
            found.append(listing)
            rows.append(
                summarize_for_model(listing)
                | {
                    "price_per_sqft": round(listing.price / listing.area_sqft, 2)
                    if listing.area_sqft
                    else None,
                }
            )

        if not rows:
            return ToolOutcome(
                content=f"None of these references exist: {', '.join(args.reference_codes)}.",
                is_error=True,
            )

        # The cheapest per square foot is the comparison buyers actually want,
        # and is arithmetic rather than judgement, so compute it here.
        best_value = min(
            (r for r in rows if r.get("price_per_sqft")),
            key=lambda r: float(r["price_per_sqft"]),  # type: ignore[arg-type]
            default=None,
        )
        note = ""
        if best_value:
            note = (
                f"\nLowest price per sq ft: {best_value['ref']} at "
                f"₹{best_value['price_per_sqft']:,.0f}/sqft."
            )
        if missing:
            note += f"\nNot found (do not mention these): {', '.join(missing)}."

        return ToolOutcome(
            content=json.dumps(rows, ensure_ascii=False) + note,
            data={"results": found},
            citations=[
                Citation(kind="listing", ref=listing.reference_code, label=listing.title)
                for listing in found
            ],
        )


class EmiArgs(BaseModel):
    property_price: float = Field(
        gt=0, description="Property price in rupees. Accepts '1.2 Cr' or 12000000."
    )
    annual_rate_percent: float = Field(
        default=8.5, ge=0, le=30, description="Annual interest rate; default 8.5%."
    )
    tenure_years: int = Field(default=20, ge=1, le=35)
    down_payment_percent: float = Field(default=20.0, ge=0, le=100)
    down_payment_amount: float | None = Field(
        default=None, description="Absolute down payment; overrides the percentage."
    )

    @field_validator("property_price", "down_payment_amount", mode="before")
    @classmethod
    def _coerce_amount(cls, value: object) -> object:
        return parse_amount(value) if isinstance(value, str) else value


class EmiTool(Tool[EmiArgs]):
    name = "calculate_emi"
    description = (
        "Calculate the monthly home-loan instalment, total interest and the income "
        "a lender would expect. Always use this for loan figures; never estimate them."
    )
    args_model = EmiArgs

    async def run(self, args: EmiArgs, ctx: ToolContext) -> ToolOutcome:
        quote = calculate_emi(
            property_price=args.property_price,
            annual_rate_percent=args.annual_rate_percent,
            tenure_years=args.tenure_years,
            down_payment_percent=args.down_payment_percent,
            down_payment_amount=args.down_payment_amount,
        )
        payload = quote.to_dict()
        payload["monthly_emi_display"] = format_inr(quote.monthly_emi)
        payload["total_interest_display"] = format_inr(quote.total_interest)
        return ToolOutcome(
            content=json.dumps(payload, ensure_ascii=False),
            data={"emi": payload},
            citations=[
                Citation(
                    kind="calculation",
                    ref="emi",
                    label=(
                        f"EMI on {format_inr(quote.loan_amount)} at "
                        f"{quote.annual_rate_percent}% for {quote.tenure_years} years"
                    ),
                )
            ],
        )


class AffordabilityArgs(BaseModel):
    monthly_income: float = Field(gt=0, description="Net monthly household income in rupees.")
    annual_rate_percent: float = Field(default=8.5, ge=0, le=30)
    tenure_years: int = Field(default=20, ge=1, le=35)
    down_payment_available: float = Field(default=0.0, ge=0)

    @field_validator("monthly_income", "down_payment_available", mode="before")
    @classmethod
    def _coerce_amount(cls, value: object) -> object:
        return parse_amount(value) if isinstance(value, str) else value


class AffordabilityTool(Tool[AffordabilityArgs]):
    name = "estimate_budget"
    description = (
        "Work out the property budget a given monthly income supports. Use when a "
        "buyer asks what they can afford rather than naming a budget."
    )
    args_model = AffordabilityArgs

    async def run(self, args: AffordabilityArgs, ctx: ToolContext) -> ToolOutcome:
        result = affordable_price(
            monthly_income=args.monthly_income,
            annual_rate_percent=args.annual_rate_percent,
            tenure_years=args.tenure_years,
            down_payment_available=args.down_payment_available,
        )
        result["indicative_budget_display"] = format_inr(result["indicative_budget"])
        return ToolOutcome(
            content=json.dumps(result, ensure_ascii=False),
            data={"affordability": result},
            citations=[
                Citation(
                    kind="calculation",
                    ref="affordability",
                    label=f"Budget supported by {format_inr(args.monthly_income)}/month",
                )
            ],
        )
