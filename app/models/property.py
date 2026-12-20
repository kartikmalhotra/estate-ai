"""The listing catalogue."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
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

from app.core.config import settings
from app.db.base import Base, TenantScoped, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import EmbeddingColumn, JSONColumn, StringEnum
from app.models.enums import (
    FurnishingStatus,
    ListingType,
    PropertyStatus,
    PropertyType,
)

if TYPE_CHECKING:
    from app.models.organization import Organization


class Property(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    __tablename__ = "properties"
    __extra_table_args__ = (
        UniqueConstraint("org_id", "reference_code", name="uq_properties_org_id_reference_code"),
        # The filter buyers actually apply: city + type + budget, live listings only.
        Index("ix_properties_search", "org_id", "status", "city", "property_type", "price"),
        Index("ix_properties_bedrooms", "org_id", "status", "bedrooms"),
        CheckConstraint("price > 0", name="price_positive"),
        CheckConstraint("area_sqft > 0", name="area_positive"),
        CheckConstraint("bedrooms >= 0 AND bathrooms >= 0", name="rooms_non_negative"),
    )

    reference_code: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)

    property_type: Mapped[PropertyType] = mapped_column(
        StringEnum(PropertyType), default=PropertyType.APARTMENT, nullable=False
    )
    listing_type: Mapped[ListingType] = mapped_column(
        StringEnum(ListingType), default=ListingType.SALE, nullable=False
    )
    status: Mapped[PropertyStatus] = mapped_column(
        StringEnum(PropertyStatus), default=PropertyStatus.DRAFT, nullable=False
    )

    # Rupees for a sale, rupees per month for a rental.
    price: Mapped[float] = mapped_column(Float, nullable=False)
    maintenance_monthly: Mapped[float | None] = mapped_column(Float)
    price_negotiable: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    area_sqft: Mapped[float] = mapped_column(Float, nullable=False)
    carpet_area_sqft: Mapped[float | None] = mapped_column(Float)
    bedrooms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    bathrooms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    balconies: Mapped[int | None] = mapped_column(Integer)
    floor: Mapped[int | None] = mapped_column(Integer)
    total_floors: Mapped[int | None] = mapped_column(Integer)
    furnishing: Mapped[FurnishingStatus] = mapped_column(
        StringEnum(FurnishingStatus), default=FurnishingStatus.UNFURNISHED, nullable=False
    )
    age_years: Mapped[int | None] = mapped_column(Integer)
    possession_date: Mapped[dt.date | None] = mapped_column(Date)

    locality: Mapped[str | None] = mapped_column(String(160), index=True)
    city: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    state: Mapped[str | None] = mapped_column(String(120))
    pincode: Mapped[str | None] = mapped_column(String(12))
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)

    # Free-form but queried: ["gym", "metro_1km", "power_backup"].
    amenities: Mapped[list[str]] = mapped_column(JSONColumn(), default=list, nullable=False)
    # Distances in metres to landmarks the buyer assistant is asked about.
    proximity: Mapped[dict[str, Any]] = mapped_column(JSONColumn(), default=dict, nullable=False)

    rera_id: Mapped[str | None] = mapped_column(String(64), index=True)
    owner_name: Mapped[str | None] = mapped_column(String(200))
    owner_phone: Mapped[str | None] = mapped_column(String(32))

    listed_by_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )

    # Denormalised text the embedding is built from; also the lexical search
    # target so we do not have to concatenate columns at query time.
    search_document: Mapped[str] = mapped_column(Text, default="", nullable=False)
    embedding = mapped_column(EmbeddingColumn(settings.embedding_dimensions), nullable=True)
    embedding_updated_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))

    organization: Mapped[Organization] = relationship(back_populates="properties")
    media: Mapped[list[PropertyMedia]] = relationship(
        back_populates="listing",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="PropertyMedia.position",
    )

    @property
    def is_listed(self) -> bool:
        return self.status in {PropertyStatus.AVAILABLE, PropertyStatus.UNDER_OFFER}

    def __repr__(self) -> str:
        return f"<Property {self.reference_code} {self.city} {self.price:,.0f}>"


class PropertyMedia(Base, UUIDPrimaryKeyMixin, TimestampMixin, TenantScoped):
    __tablename__ = "property_media"
    __extra_table_args__ = (Index("ix_property_media_property", "property_id", "position"),)

    property_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("properties.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(32), default="photo", nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    caption: Mapped[str | None] = mapped_column(String(240))
    position: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Named "listing", not "property": a relationship called ``property``
    # shadows the builtin inside the class body and breaks @property below.
    listing: Mapped[Property] = relationship(back_populates="media")
