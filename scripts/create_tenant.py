"""Onboard a new brokerage.

There is deliberately no public signup route: the first account of a new
tenant cannot be authenticated by an existing one, so an open endpoint would
let anyone create organisations. Onboarding is therefore an operator command
run against the database directly.

    python scripts/create_tenant.py --name "Acme Realty" --slug acme-realty \
        --owner-email owner@acmerealty.in --city Pune

The owner password is read from the ESTATE_OWNER_PASSWORD environment
variable, or generated and printed once if that is unset. It is never taken
as a command-line argument, because arguments are visible in the process list
and land in shell history.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.v1.auth import bootstrap_organization
from app.core.errors import AppError
from app.db.session import dispose_engine

SLUG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{1,78}[a-z0-9]$")
MIN_PASSWORD_LENGTH = 12


async def create(args: argparse.Namespace) -> int:
    slug = args.slug.strip().lower()
    if not SLUG_PATTERN.match(slug):
        print(
            f"'{slug}' is not a valid slug. Use lowercase letters, digits and "
            "hyphens, starting and ending alphanumeric."
        )
        return 2

    password = os.environ.get("ESTATE_OWNER_PASSWORD", "").strip()
    generated = False
    if not password:
        password = secrets.token_urlsafe(18)
        generated = True
    elif len(password) < MIN_PASSWORD_LENGTH:
        print(f"ESTATE_OWNER_PASSWORD must be at least {MIN_PASSWORD_LENGTH} characters.")
        return 2

    try:
        org, owner = await bootstrap_organization(
            name=args.name.strip(),
            slug=slug,
            owner_email=args.owner_email,
            owner_password=password,
            city=args.city,
        )
    except AppError as exc:
        print(f"Could not create the organisation: {exc.message}")
        return 1
    finally:
        await dispose_engine()

    print(f"Created organisation '{org.name}'")
    print(f"  slug        : {org.slug}")
    print(f"  org id      : {org.id}")
    print(f"  owner       : {owner.email} ({owner.role})")
    if generated:
        print(f"  password    : {password}")
        print("                ^ generated, shown once. Store it now.")
    else:
        print("  password    : taken from ESTATE_OWNER_PASSWORD")
    print()
    print("Sign in with:")
    print(
        f'  curl -s $HOST/v1/auth/login -H "content-type: application/json" \\\n'
        f'    -d \'{{"org_slug":"{org.slug}","email":"{owner.email}","password":"…"}}\''
    )
    print()
    print("Then mint a widget key via POST /v1/auth/api-keys.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Display name of the brokerage.")
    parser.add_argument("--slug", required=True, help="URL-safe identifier used at login.")
    parser.add_argument("--owner-email", required=True, help="First owner account.")
    parser.add_argument("--city", default=None, help="Primary city, used by the assistant.")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(create(args)))


if __name__ == "__main__":
    main()
