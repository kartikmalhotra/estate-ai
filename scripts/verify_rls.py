"""Prove that PostgreSQL row-level security really isolates tenants.

This exists because the first time the policies were written they did
nothing: the application was connecting as a superuser, and a superuser
bypasses RLS entirely — the migration ran, the policies existed, and every
tenant could still read every row. A green migration is not evidence.

So the check connects as the least-privilege application role and issues
deliberately unscoped SQL. Run in CI after migrating.

    python scripts/verify_rls.py
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psycopg

from app.core.config import settings

ORG_SQL = (
    "INSERT INTO organizations (id, name, slug, status, timezone, currency, settings,"
    " created_at, updated_at)"
    " VALUES (%s, %s, %s, 'active', 'Asia/Kolkata', 'INR', '{}', now(), now())"
)
LEAD_SQL = (
    "INSERT INTO leads (id, org_id, source, status, temperature, score, score_breakdown,"
    " preferred_cities, preferred_localities, property_types, must_have_amenities,"
    " purpose, financing, notes, consent_to_contact, do_not_disturb, full_name,"
    " created_at, updated_at)"
    " VALUES (%s, %s, 'web_chat', 'new', 'cold', 0, '{}', '[]', '[]', '[]', '[]',"
    " 'unknown', 'undecided', '', false, false, %s, now(), now())"
)


def _owner_dsn() -> str:
    """The migration role, used only to plant the fixtures."""
    return settings.sync_database_url.replace("+psycopg", "")


def _app_dsn(owner_dsn: str, role: str, password: str) -> str:
    """The same database, reached as the least-privilege application role."""
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(owner_dsn)
    netloc = f"{role}:{password}@{parts.hostname}"
    if parts.port:
        netloc += f":{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


class VerificationError(Exception):
    pass


def verify(role: str, password: str) -> list[str]:
    owner_dsn = _owner_dsn()
    app_dsn = _app_dsn(owner_dsn, role, password)
    org_a, org_b = uuid.uuid4(), uuid.uuid4()
    checks: list[str] = []

    with psycopg.connect(owner_dsn, autocommit=True) as owner:
        owner.execute("SET app.bypass_rls = 'on'")
        for org_id, slug in ((org_a, "rls-check-a"), (org_b, "rls-check-b")):
            owner.execute("DELETE FROM organizations WHERE slug = %s", (slug,))
            owner.execute(ORG_SQL, (org_id, slug.title(), slug))
            owner.execute(LEAD_SQL, (uuid.uuid4(), org_id, f"{slug} lead"))

    try:
        with psycopg.connect(app_dsn, autocommit=True) as app:
            superuser = app.execute(
                "SELECT usesuper FROM pg_user WHERE usename = current_user"
            ).fetchone()[0]
            if superuser:
                raise VerificationError(
                    f"Role '{role}' is a superuser, which bypasses RLS entirely. "
                    "The application must connect as a non-superuser."
                )
            checks.append(f"'{role}' is not a superuser")

            app.execute("SELECT set_config('app.current_org_id', %s, false)", (str(org_a),))

            visible = [
                row[0]
                for row in app.execute(
                    "SELECT full_name FROM leads WHERE full_name LIKE 'rls-check%'"
                ).fetchall()
            ]
            if visible != ["rls-check-a lead"]:
                raise VerificationError(f"Unscoped SELECT leaked rows: {visible}")
            checks.append("unscoped SELECT returns only the current tenant's rows")

            orgs = [
                row[0]
                for row in app.execute(
                    "SELECT slug FROM organizations WHERE slug LIKE 'rls-check%'"
                ).fetchall()
            ]
            if orgs != ["rls-check-a"]:
                raise VerificationError(f"The tenant list leaked: {orgs}")
            checks.append("organizations is policed, so the customer list does not leak")

            try:
                app.execute(LEAD_SQL, (uuid.uuid4(), org_b, "smuggled"))
            except psycopg.errors.Error:
                checks.append("cross-tenant INSERT is refused")
            else:
                raise VerificationError("A cross-tenant INSERT succeeded.")

            touched = app.execute(
                "UPDATE leads SET notes = 'rls-probe' WHERE full_name LIKE 'rls-check%' "
                "RETURNING full_name"
            ).fetchall()
            if [row[0] for row in touched] != ["rls-check-a lead"]:
                raise VerificationError(f"A blanket UPDATE reached other tenants: {touched}")
            checks.append("blanket UPDATE touches only the current tenant")

            deleted = app.execute(
                "DELETE FROM leads WHERE full_name LIKE 'rls-check%' RETURNING full_name"
            ).fetchall()
            if [row[0] for row in deleted] != ["rls-check-a lead"]:
                raise VerificationError(f"A blanket DELETE reached other tenants: {deleted}")
            checks.append("blanket DELETE touches only the current tenant")

            try:
                app.execute("ALTER TABLE leads DISABLE ROW LEVEL SECURITY")
            except psycopg.errors.Error:
                checks.append("the application role cannot disable RLS")
            else:
                raise VerificationError("The application role was able to disable RLS.")

        with psycopg.connect(owner_dsn, autocommit=True) as owner:
            owner.execute("SET app.bypass_rls = 'on'")
            survivors = [
                row[0]
                for row in owner.execute(
                    "SELECT full_name FROM leads WHERE full_name LIKE 'rls-check%'"
                ).fetchall()
            ]
            if survivors != ["rls-check-b lead"]:
                raise VerificationError(f"Other tenant's row did not survive: {survivors}")
            checks.append("the other tenant's row survived the blanket DELETE")
    finally:
        with psycopg.connect(owner_dsn, autocommit=True) as owner:
            owner.execute("SET app.bypass_rls = 'on'")
            owner.execute("DELETE FROM organizations WHERE slug LIKE 'rls-check%'")

    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", default="estate_app")
    parser.add_argument("--password", default="estate_app")
    args = parser.parse_args()

    if not settings.is_postgres:
        print("DATABASE_URL is not PostgreSQL; row-level security does not apply.")
        return

    try:
        checks = verify(args.role, args.password)
    except VerificationError as exc:
        print(f"RLS VERIFICATION FAILED: {exc}")
        raise SystemExit(1) from exc

    print("Row-level security verified:")
    for check in checks:
        print(f"  - {check}")


if __name__ == "__main__":
    main()
