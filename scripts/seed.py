"""Seed a demo tenant with realistic listings, agents and leads.

Idempotent: re-running updates the existing organisation rather than creating
a second copy. Intended for local development and demos only.

    python scripts/seed.py --slug acme-realty
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import func, select

from app.core.context import acting_as
from app.core.security import generate_api_key, hash_password
from app.db.session import dispose_engine, platform_session, session_scope
from app.models import (
    AgentAvailability,
    ApiKey,
    Lead,
    Organization,
    Property,
    PropertyMedia,
    User,
)
from app.models.enums import (
    FinancingMode,
    FurnishingStatus,
    LeadSource,
    LeadStatus,
    LeadTemperature,
    ListingType,
    OrgStatus,
    PropertyStatus,
    PropertyType,
    PurchasePurpose,
    UserRole,
)
from app.services.property_service import build_search_document

DEMO_PASSWORD = "Estate-Demo-2026!"

PHOTOS = [
    "https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?auto=format&fit=crop&w=900&q=80",
    "https://images.unsplash.com/photo-1600566753086-00f18fb6b3ea?auto=format&fit=crop&w=900&q=80",
    "https://images.unsplash.com/photo-1600585154340-be6161a56a0c?auto=format&fit=crop&w=900&q=80",
    "https://images.unsplash.com/photo-1600210492486-724fe5c67fb0?auto=format&fit=crop&w=900&q=80",
]

# Prices are in rupees and roughly reflect 2026 asking prices in these
# micro-markets, so demo answers are not obviously wrong to anyone local.
LISTINGS: list[dict] = [
    dict(
        reference_code="PNQ-001",
        title="Sunlit 2 BHK in Baner with balcony garden",
        property_type=PropertyType.APARTMENT,
        price=9_200_000,
        area_sqft=1080,
        carpet_area_sqft=820,
        bedrooms=2,
        bathrooms=2,
        balconies=2,
        floor=7,
        total_floors=14,
        furnishing=FurnishingStatus.SEMI_FURNISHED,
        age_years=3,
        locality="Baner",
        city="Pune",
        state="Maharashtra",
        pincode="411045",
        amenities=["gym", "clubhouse", "covered parking", "power backup", "children's play area"],
        proximity={"metro_station_m": 1200, "school_m": 600, "hospital_m": 1800, "it_park_m": 3200},
        rera_id="P52100012345",
        description=(
            "A bright east-facing two bedroom on the seventh floor of a 2023 tower, "
            "with a wide balcony that takes morning sun. Walking distance to Baner "
            "Road, and about fifteen minutes to Hinjewadi outside peak hours."
        ),
    ),
    dict(
        reference_code="PNQ-002",
        title="Spacious 3 BHK near Wakad IT corridor",
        property_type=PropertyType.APARTMENT,
        price=13_500_000,
        area_sqft=1565,
        carpet_area_sqft=1180,
        bedrooms=3,
        bathrooms=3,
        balconies=2,
        floor=11,
        total_floors=22,
        furnishing=FurnishingStatus.UNFURNISHED,
        age_years=1,
        locality="Wakad",
        city="Pune",
        state="Maharashtra",
        pincode="411057",
        amenities=[
            "gym",
            "swimming pool",
            "clubhouse",
            "covered parking",
            "power backup",
            "security",
        ],
        proximity={"metro_station_m": 2400, "school_m": 900, "hospital_m": 1100, "it_park_m": 1500},
        rera_id="P52100023456",
        description=(
            "Three bedrooms with a separate utility and servant's toilet, in a tower "
            "handed over last year. The eleventh floor clears the surrounding "
            "buildings, so both bedrooms get cross ventilation."
        ),
    ),
    dict(
        reference_code="PNQ-003",
        title="Compact 1 BHK investment unit in Hinjewadi",
        property_type=PropertyType.APARTMENT,
        price=4_750_000,
        area_sqft=620,
        carpet_area_sqft=460,
        bedrooms=1,
        bathrooms=1,
        balconies=1,
        floor=4,
        total_floors=11,
        furnishing=FurnishingStatus.FURNISHED,
        age_years=5,
        locality="Hinjewadi Phase 2",
        city="Pune",
        state="Maharashtra",
        pincode="411057",
        amenities=["gym", "covered parking", "power backup", "security"],
        proximity={"metro_station_m": 800, "school_m": 1500, "hospital_m": 2200, "it_park_m": 400},
        rera_id="P52100034567",
        description=(
            "Rented to an IT professional at ₹19,000 a month on a renewing lease. "
            "Four hundred metres from the Phase 2 tech park gate, which is why it "
            "has not been vacant since 2021."
        ),
    ),
    dict(
        reference_code="PNQ-004",
        title="4 BHK villa with private lawn in Bhugaon",
        property_type=PropertyType.VILLA,
        price=28_500_000,
        area_sqft=3200,
        carpet_area_sqft=2650,
        bedrooms=4,
        bathrooms=4,
        balconies=3,
        floor=0,
        total_floors=2,
        furnishing=FurnishingStatus.SEMI_FURNISHED,
        age_years=2,
        locality="Bhugaon",
        city="Pune",
        state="Maharashtra",
        pincode="412115",
        amenities=[
            "private garden",
            "covered parking",
            "power backup",
            "clubhouse",
            "swimming pool",
            "security",
            "rainwater harvesting",
        ],
        proximity={"school_m": 2800, "hospital_m": 5500, "it_park_m": 9000},
        rera_id="P52100045678",
        description=(
            "A two-storey villa on a 2,400 sq ft plot in a gated scheme of forty "
            "houses, backing onto the hill. Four bedrooms, all en suite, with the "
            "master opening onto the first-floor terrace."
        ),
    ),
    dict(
        reference_code="PNQ-005",
        title="2 BHK in Kothrud, walk to Deccan",
        property_type=PropertyType.APARTMENT,
        price=11_800_000,
        area_sqft=1020,
        carpet_area_sqft=790,
        bedrooms=2,
        bathrooms=2,
        balconies=1,
        floor=3,
        total_floors=7,
        furnishing=FurnishingStatus.UNFURNISHED,
        age_years=12,
        locality="Kothrud",
        city="Pune",
        state="Maharashtra",
        pincode="411038",
        amenities=["covered parking", "power backup", "security", "lift"],
        proximity={"metro_station_m": 450, "school_m": 400, "hospital_m": 700, "it_park_m": 7000},
        description=(
            "An older building, well maintained, in the part of Kothrud where you "
            "can still walk to a market. Four hundred and fifty metres from the "
            "Vanaz metro station, which opened in 2022."
        ),
    ),
    dict(
        reference_code="NOI-001",
        title="3 BHK in Sector 150 with sports complex",
        property_type=PropertyType.APARTMENT,
        price=12_200_000,
        area_sqft=1450,
        carpet_area_sqft=1090,
        bedrooms=3,
        bathrooms=3,
        balconies=2,
        floor=18,
        total_floors=25,
        furnishing=FurnishingStatus.UNFURNISHED,
        age_years=2,
        locality="Sector 150",
        city="Noida",
        state="Uttar Pradesh",
        pincode="201310",
        amenities=[
            "gym",
            "swimming pool",
            "tennis court",
            "clubhouse",
            "covered parking",
            "power backup",
            "security",
            "jogging track",
        ],
        proximity={
            "metro_station_m": 2100,
            "school_m": 1200,
            "hospital_m": 3400,
            "expressway_m": 800,
        },
        rera_id="UPRERAPRJ123456",
        description=(
            "Eighteenth floor in a low-density sector where most of the land is "
            "under sport and green cover. Eight hundred metres to the Noida-Greater "
            "Noida Expressway."
        ),
    ),
    dict(
        reference_code="NOI-002",
        title="2 BHK near Noida Sector 76 metro",
        property_type=PropertyType.APARTMENT,
        price=8_400_000,
        area_sqft=1075,
        carpet_area_sqft=800,
        bedrooms=2,
        bathrooms=2,
        balconies=2,
        floor=9,
        total_floors=16,
        furnishing=FurnishingStatus.SEMI_FURNISHED,
        age_years=6,
        locality="Sector 76",
        city="Noida",
        state="Uttar Pradesh",
        pincode="201301",
        amenities=["gym", "clubhouse", "covered parking", "power backup", "security"],
        proximity={"metro_station_m": 550, "school_m": 800, "hospital_m": 1500, "mall_m": 1900},
        rera_id="UPRERAPRJ234567",
        description=(
            "Five hundred and fifty metres from Sector 76 metro, which puts Botanical "
            "Garden interchange about twelve minutes away. Two balconies, both facing "
            "into the complex rather than the road."
        ),
    ),
    dict(
        reference_code="NOI-003",
        title="Office floor in Sector 62, fitted",
        property_type=PropertyType.OFFICE,
        price=22_000_000,
        area_sqft=2400,
        carpet_area_sqft=1950,
        bedrooms=0,
        bathrooms=3,
        floor=5,
        total_floors=9,
        furnishing=FurnishingStatus.FURNISHED,
        age_years=8,
        locality="Sector 62",
        city="Noida",
        state="Uttar Pradesh",
        pincode="201309",
        listing_type=ListingType.SALE,
        amenities=["power backup", "security", "lift", "central air conditioning", "parking"],
        proximity={"metro_station_m": 700, "expressway_m": 2500},
        description=(
            "A fitted fifth floor with forty workstations, four cabins and a server "
            "room, vacated by the previous tenant in 2026. Sector 62 metro is a "
            "seven-minute walk."
        ),
    ),
    dict(
        reference_code="PNQ-R01",
        title="3 BHK for rent in Viman Nagar",
        property_type=PropertyType.APARTMENT,
        price=52_000,
        area_sqft=1380,
        carpet_area_sqft=1040,
        bedrooms=3,
        bathrooms=3,
        balconies=2,
        floor=6,
        total_floors=12,
        furnishing=FurnishingStatus.FURNISHED,
        age_years=7,
        locality="Viman Nagar",
        city="Pune",
        state="Maharashtra",
        pincode="411014",
        listing_type=ListingType.RENT,
        maintenance_monthly=4_500,
        amenities=["gym", "swimming pool", "covered parking", "power backup", "security"],
        proximity={"airport_m": 3200, "school_m": 700, "hospital_m": 1400, "mall_m": 900},
        description=(
            "Fully furnished three bedroom, available from the first of next month. "
            "Three kilometres from the airport and walking distance to Phoenix "
            "Marketcity."
        ),
    ),
    dict(
        reference_code="PNQ-006",
        title="Under-offer 2 BHK in Aundh",
        property_type=PropertyType.APARTMENT,
        price=10_400_000,
        area_sqft=1120,
        carpet_area_sqft=860,
        bedrooms=2,
        bathrooms=2,
        balconies=1,
        floor=5,
        total_floors=9,
        furnishing=FurnishingStatus.SEMI_FURNISHED,
        age_years=9,
        locality="Aundh",
        city="Pune",
        state="Maharashtra",
        pincode="411007",
        status=PropertyStatus.UNDER_OFFER,
        amenities=["covered parking", "power backup", "security", "lift"],
        proximity={"school_m": 500, "hospital_m": 900, "it_park_m": 4500},
        description="An offer has been accepted but the sale has not closed.",
    ),
    dict(
        reference_code="PNQ-007",
        title="Sold 3 BHK in Balewadi",
        property_type=PropertyType.APARTMENT,
        price=15_900_000,
        area_sqft=1620,
        bedrooms=3,
        bathrooms=3,
        floor=12,
        total_floors=18,
        furnishing=FurnishingStatus.UNFURNISHED,
        age_years=4,
        locality="Balewadi",
        city="Pune",
        state="Maharashtra",
        pincode="411045",
        status=PropertyStatus.SOLD,
        amenities=["gym", "swimming pool", "clubhouse"],
        description="Sold in 2026; must never appear in buyer-facing search results.",
    ),
]

LEADS: list[dict] = [
    dict(
        full_name="Asha Rao",
        phone="+919822011001",
        email="asha.rao@example.com",
        source=LeadSource.WEB_CHAT,
        status=LeadStatus.QUALIFIED,
        temperature=LeadTemperature.HOT,
        budget_min=8_000_000,
        budget_max=10_000_000,
        bedrooms_min=2,
        preferred_cities=["Pune"],
        preferred_localities=["Baner", "Aundh"],
        property_types=["apartment"],
        must_have_amenities=["covered parking"],
        purpose=PurchasePurpose.END_USE,
        financing=FinancingMode.HOME_LOAN,
        timeline_months=3,
        consent_to_contact=True,
        notes="Relocating from Bengaluru in March. Wants to be near Baner Road.",
    ),
    dict(
        full_name="Imran Shaikh",
        phone="+919822011002",
        source=LeadSource.WHATSAPP,
        status=LeadStatus.NEW,
        temperature=LeadTemperature.WARM,
        budget_max=14_000_000,
        bedrooms_min=3,
        preferred_cities=["Pune"],
        property_types=["apartment"],
        purpose=PurchasePurpose.END_USE,
        financing=FinancingMode.UNDECIDED,
        timeline_months=9,
        consent_to_contact=True,
        notes="Enquired about Wakad. Has not shared a firm budget yet.",
    ),
    dict(
        full_name="Priya Menon",
        phone="+919822011003",
        email="priya.menon@example.com",
        source=LeadSource.PORTAL,
        status=LeadStatus.CONTACTED,
        temperature=LeadTemperature.WARM,
        budget_min=4_000_000,
        budget_max=5_500_000,
        bedrooms_min=1,
        preferred_cities=["Pune"],
        preferred_localities=["Hinjewadi"],
        property_types=["apartment"],
        purpose=PurchasePurpose.INVESTMENT,
        financing=FinancingMode.SELF_FUNDED,
        timeline_months=2,
        consent_to_contact=True,
        notes="Buying to rent out. Asked about yields in Hinjewadi.",
    ),
    dict(
        full_name="Rohit Verma",
        phone="+919822011004",
        source=LeadSource.VOICE,
        status=LeadStatus.NEW,
        temperature=LeadTemperature.COLD,
        preferred_cities=["Noida"],
        purpose=PurchasePurpose.UNKNOWN,
        financing=FinancingMode.UNDECIDED,
        consent_to_contact=False,
        notes="Called and hung up before giving details. No consent on record.",
    ),
]


async def seed(slug: str, name: str, city: str, rotate_widget_key: bool = False) -> None:
    # Creating or finding a tenant is cross-tenant by definition.
    async with platform_session() as session:
        org = await session.scalar(select(Organization).where(Organization.slug == slug))
        if org is None:
            org = Organization(id=uuid.uuid4(), slug=slug, name=name)
            session.add(org)
        org.name = name
        org.status = OrgStatus.ACTIVE
        org.primary_city = city
        org.contact_email = f"hello@{slug}.in"
        org.settings = {
            "assistant_tone": "warm",
            "business_hours": {"start": "09:30", "end": "19:00"},
            "visit_duration_minutes": 45,
            "qualified_score_threshold": 60,
        }
        await session.flush()
        org_id = org.id

    # Everything below is this tenant's data, so it runs scoped.
    with acting_as(org_id):
        async with session_scope() as session:
            # --- People ---------------------------------------------------
            people = [
                (f"owner@{slug}.in", "Nikhil Deshpande", UserRole.OWNER, "+919822010001"),
                (f"manager@{slug}.in", "Sneha Kulkarni", UserRole.MANAGER, "+919822010002"),
                (f"agent@{slug}.in", "Arjun Patil", UserRole.AGENT, "+919822010003"),
                (f"agent2@{slug}.in", "Fatima Khan", UserRole.AGENT, "+919822010004"),
            ]
            users: list[User] = []
            for email, full_name, role, phone in people:
                user = await session.scalar(select(User).where(User.email == email))
                if user is None:
                    user = User(id=uuid.uuid4(), org_id=org_id, email=email)
                    session.add(user)
                user.full_name = full_name
                user.role = role
                user.phone = phone
                user.is_active = True
                user.password_hash = hash_password(DEMO_PASSWORD)
                users.append(user)
            await session.flush()
            agents = [u for u in users if u.role == UserRole.AGENT]

            # --- Availability: weekdays 10:00-18:00, Saturday mornings ----
            for agent in agents:
                existing = await session.scalars(
                    select(AgentAvailability).where(AgentAvailability.user_id == agent.id)
                )
                if list(existing):
                    continue
                for weekday in range(0, 5):
                    session.add(
                        AgentAvailability(
                            org_id=org_id,
                            user_id=agent.id,
                            weekday=weekday,
                            start_time=dt.time(10, 0),
                            end_time=dt.time(18, 0),
                        )
                    )
                session.add(
                    AgentAvailability(
                        org_id=org_id,
                        user_id=agent.id,
                        weekday=5,
                        start_time=dt.time(10, 0),
                        end_time=dt.time(14, 0),
                    )
                )

            # --- Listings -------------------------------------------------
            for index, spec in enumerate(LISTINGS):
                spec = dict(spec)
                ref = spec.pop("reference_code")
                listing = await session.scalar(
                    select(Property).where(Property.reference_code == ref)
                )
                if listing is None:
                    listing = Property(id=uuid.uuid4(), org_id=org_id, reference_code=ref)
                    session.add(listing)
                for key, value in spec.items():
                    setattr(listing, key, value)
                listing.status = spec.get("status", PropertyStatus.AVAILABLE)
                listing.listing_type = spec.get("listing_type", ListingType.SALE)
                listing.listed_by_id = agents[index % len(agents)].id
                listing.owner_name = f"Owner {ref}"
                listing.owner_phone = f"+9198220{20000 + index:05d}"
                listing.search_document = build_search_document(listing)
                await session.flush()

                # Counted with a query rather than by touching
                # ``listing.media``: a lazy load on a just-flushed object
                # raises MissingGreenlet under the async session.
                media_count = await session.scalar(
                    select(func.count())
                    .select_from(PropertyMedia)
                    .where(PropertyMedia.property_id == listing.id)
                )
                if not media_count:
                    for position in range(2):
                        session.add(
                            PropertyMedia(
                                org_id=org_id,
                                property_id=listing.id,
                                kind="photo",
                                url=PHOTOS[(index + position) % len(PHOTOS)],
                                caption=None,
                                position=position,
                            )
                        )

            # --- Leads ----------------------------------------------------
            now = dt.datetime.now(dt.UTC)
            for index, spec in enumerate(LEADS):
                spec = dict(spec)
                phone = spec["phone"]
                lead = await session.scalar(select(Lead).where(Lead.phone == phone))
                if lead is None:
                    lead = Lead(id=uuid.uuid4(), org_id=org_id)
                    session.add(lead)
                for key, value in spec.items():
                    setattr(lead, key, value)
                lead.assigned_user_id = agents[index % len(agents)].id
                lead.assigned_at = now
                lead.last_activity_at = now - dt.timedelta(days=index)
                if lead.consent_to_contact:
                    lead.consent_recorded_at = now

            # --- A public API key for the chat widget ----------------------
            existing_key = await session.scalar(select(ApiKey).where(ApiKey.name == "demo-widget"))
            plaintext = None
            if existing_key is None or rotate_widget_key:
                if existing_key is not None:
                    existing_key.revoked_at = dt.datetime.now(dt.UTC)
                plaintext, prefix, key_hash = generate_api_key()
                session.add(
                    ApiKey(
                        org_id=org_id,
                        name="demo-widget",
                        prefix=prefix,
                        key_hash=key_hash,
                        scopes=["chat:write", "properties:read"],
                        created_by_id=users[0].id,
                    )
                )

    print(f"Seeded organisation '{name}' ({slug})")
    print(f"  org id      : {org_id}")
    print(f"  users       : {len(people)} (password: {DEMO_PASSWORD})")
    listable = sum(1 for s in LISTINGS if s.get("status") in (None, PropertyStatus.AVAILABLE))
    print(f"  listings    : {len(LISTINGS)} ({listable} listable)")
    print(f"  leads       : {len(LEADS)}")
    if plaintext:
        print(f"  widget key  : {plaintext}   <- shown once")
    await dispose_engine()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slug", default="acme-realty")
    parser.add_argument("--name", default="Acme Realty")
    parser.add_argument("--city", default="Pune")
    parser.add_argument(
        "--rotate-widget-key",
        action="store_true",
        help="Revoke the existing demo widget key and print a fresh one.",
    )
    args = parser.parse_args()
    asyncio.run(seed(args.slug, args.name, args.city, args.rotate_widget_key))


if __name__ == "__main__":
    main()
