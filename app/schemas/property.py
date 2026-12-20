"""Listing payloads."""

from __future__ import annotations

import datetime as dt
import uuid

from pydantic import BaseModel, Field, field_validator

from app.models.enums import (
    FurnishingStatus,
    ListingType,
    PropertyStatus,
    PropertyType,
)
from app.schemas.common import Schema


class PropertyMediaIn(BaseModel):
    kind: str = Field(default="photo", max_length=32)
    url: str = Field(min_length=1, max_length=2000)
    caption: str | None = Field(default=None, max_length=240)
    position: int = Field(default=0, ge=0)


class PropertyCreate(BaseModel):
    reference_code: str = Field(
        min_length=1,
        max_length=64,
        description="The agency's own code for this listing; unique within the agency.",
    )
    title: str = Field(min_length=1, max_length=240)
    description: str = Field(default="", max_length=8000)

    property_type: PropertyType = PropertyType.APARTMENT
    listing_type: ListingType = ListingType.SALE
    status: PropertyStatus = PropertyStatus.DRAFT

    price: float = Field(gt=0, description="Rupees for a sale, rupees per month for a rental.")
    maintenance_monthly: float | None = Field(default=None, ge=0)
    price_negotiable: bool = True

    area_sqft: float = Field(gt=0)
    carpet_area_sqft: float | None = Field(default=None, gt=0)
    bedrooms: int = Field(default=0, ge=0, le=40)
    bathrooms: int = Field(default=0, ge=0, le=40)
    balconies: int | None = Field(default=None, ge=0, le=20)
    floor: int | None = Field(default=None, ge=-5, le=200)
    total_floors: int | None = Field(default=None, ge=0, le=200)
    furnishing: FurnishingStatus = FurnishingStatus.UNFURNISHED
    age_years: int | None = Field(default=None, ge=0, le=200)
    possession_date: dt.date | None = None

    locality: str | None = Field(default=None, max_length=160)
    city: str = Field(min_length=1, max_length=120)
    state: str | None = Field(default=None, max_length=120)
    pincode: str | None = Field(default=None, max_length=12)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)

    amenities: list[str] = Field(default_factory=list)
    proximity: dict[str, float] = Field(
        default_factory=dict, description="Distances in metres, e.g. {'metro_station_m': 800}."
    )
    rera_id: str | None = Field(default=None, max_length=64)
    owner_name: str | None = Field(default=None, max_length=200)
    owner_phone: str | None = Field(default=None, max_length=32)
    media: list[PropertyMediaIn] = Field(default_factory=list, max_length=30)

    @field_validator("amenities")
    @classmethod
    def _tidy_amenities(cls, value: list[str]) -> list[str]:
        return [a.strip() for a in value if a and a.strip()][:40]

    @field_validator("carpet_area_sqft")
    @classmethod
    def _carpet_within_built_up(cls, value: float | None, info) -> float | None:
        area = info.data.get("area_sqft")
        if value is not None and area is not None and value > area:
            raise ValueError("carpet_area_sqft cannot exceed area_sqft")
        return value


class PropertyUpdate(BaseModel):
    """Every field optional; only what is sent is changed."""

    title: str | None = Field(default=None, min_length=1, max_length=240)
    description: str | None = Field(default=None, max_length=8000)
    status: PropertyStatus | None = None
    price: float | None = Field(default=None, gt=0)
    maintenance_monthly: float | None = Field(default=None, ge=0)
    price_negotiable: bool | None = None
    area_sqft: float | None = Field(default=None, gt=0)
    carpet_area_sqft: float | None = Field(default=None, gt=0)
    bedrooms: int | None = Field(default=None, ge=0, le=40)
    bathrooms: int | None = Field(default=None, ge=0, le=40)
    furnishing: FurnishingStatus | None = None
    possession_date: dt.date | None = None
    locality: str | None = Field(default=None, max_length=160)
    city: str | None = Field(default=None, min_length=1, max_length=120)
    amenities: list[str] | None = None
    proximity: dict[str, float] | None = None
    rera_id: str | None = Field(default=None, max_length=64)
    owner_name: str | None = Field(default=None, max_length=200)
    owner_phone: str | None = Field(default=None, max_length=32)


class PropertyMediaOut(Schema):
    kind: str
    url: str
    caption: str | None = None


class PropertyOut(BaseModel):
    """The public shape. Owner contact details are added only for staff."""

    id: str
    reference_code: str
    title: str
    description: str
    property_type: str
    listing_type: str
    status: str
    price: float
    price_display: str
    maintenance_monthly: float | None = None
    area_sqft: float
    carpet_area_sqft: float | None = None
    bedrooms: int
    bathrooms: int
    balconies: int | None = None
    floor: int | None = None
    total_floors: int | None = None
    furnishing: str
    age_years: int | None = None
    possession_date: str | None = None
    locality: str | None = None
    city: str
    state: str | None = None
    pincode: str | None = None
    amenities: list[str] = Field(default_factory=list)
    proximity: dict[str, float] = Field(default_factory=dict)
    rera_id: str | None = None
    price_negotiable: bool = True
    media: list[dict] = Field(default_factory=list)
    owner_name: str | None = None
    owner_phone: str | None = None
    listed_by_id: str | None = None


class PropertySearchQuery(BaseModel):
    city: str | None = None
    locality: str | None = None
    budget_min: float | None = Field(default=None, gt=0)
    budget_max: float | None = Field(default=None, gt=0)
    bedrooms_min: int | None = Field(default=None, ge=0, le=40)
    property_type: PropertyType | None = None
    listing_type: ListingType | None = None
    min_area_sqft: float | None = Field(default=None, gt=0)
    amenities: list[str] = Field(default_factory=list)
    query: str | None = Field(
        default=None, max_length=500, description="Free text, used for semantic ranking."
    )
    limit: int = Field(default=20, ge=1, le=50)


class EmbedResponse(BaseModel):
    embedded: int
    skipped: int
    message: str


class PropertyIdOut(BaseModel):
    id: uuid.UUID
