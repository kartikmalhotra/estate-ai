"""Compute and store embeddings for listings that need them.

Run after seeding or importing stock. Only listings whose text has changed
since their vector was written are re-embedded, so repeated runs are cheap.

    python scripts/embed_listings.py --slug acme-realty
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select

from app.core.config import settings
from app.core.context import acting_as
from app.db.session import dispose_engine, platform_session, session_scope
from app.llm.gateway import LLMGateway, close_providers, get_embedding_provider
from app.models import Organization, Property
from app.services.property_service import build_search_document, refresh_embeddings

BATCH_SIZE = 16


async def embed(slug: str, force: bool) -> None:
    if not settings.vector_search_available:
        print(
            "Vector search is unavailable "
            f"(postgres={settings.is_postgres}, embeddings={settings.embedding_provider}). "
            "Nothing to do."
        )
        return

    # Only the embedding backend is needed here; building the full gateway
    # would demand a chat provider this script never calls.
    gateway = LLMGateway(primary=get_embedding_provider())

    # Finding a tenant by slug is inherently cross-tenant, so it needs a
    # platform session; the work itself then runs scoped to that tenant.
    async with platform_session() as session:
        org = await session.scalar(select(Organization).where(Organization.slug == slug))
        if org is None:
            raise SystemExit(f"No organisation with slug '{slug}'")
        org_id = org.id

    with acting_as(org_id):
        async with session_scope() as session:
            listings = list(await session.scalars(select(Property)))
            pending = []
            for listing in listings:
                document = build_search_document(listing)
                if document != listing.search_document:
                    listing.search_document = document
                stale = (
                    force
                    or listing.embedding is None
                    or listing.embedding_updated_at is None
                )
                if stale:
                    pending.append(listing)

            print(f"{len(listings)} listings, {len(pending)} need embedding")
            for start in range(0, len(pending), BATCH_SIZE):
                batch = pending[start : start + BATCH_SIZE]
                vectors = await gateway.embed([p.search_document for p in batch])
                await refresh_embeddings(session, batch, vectors)
                print(f"  embedded {start + len(batch)}/{len(pending)}")

    await close_providers()
    await dispose_engine()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slug", default="acme-realty")
    parser.add_argument("--force", action="store_true", help="Re-embed everything.")
    args = parser.parse_args()
    asyncio.run(embed(args.slug, args.force))


if __name__ == "__main__":
    main()
