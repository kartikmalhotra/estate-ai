"""Postgres hardening: row-level security and search indexes

Two concerns, both PostgreSQL-only:

1. Row-level security. The ORM already scopes every query (see
   ``app.db.base``), but that only protects code going through the ORM. These
   policies make the database itself refuse cross-tenant rows, so a hand-written
   SQL query or a future reporting job cannot leak one tenant's data into
   another's. The policy reads the ``app.current_org_id`` setting that
   ``app.db.session`` binds on every connection.

2. Search indexes. Trigram indexes for lexical matching on listing text, and
   an HNSW index for vector similarity. Both back the hybrid search the buyer
   assistant uses.

Revision ID: 03bb41c06439
Revises: eb1b88e510e1
Created: 2026-12-20
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "03bb41c06439"
down_revision: str | None = "eb1b88e510e1"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None

# Every table carrying org_id. Kept explicit rather than reflected so that a
# new tenant table is a deliberate decision to add here, not an omission.
TENANT_TABLES: tuple[str, ...] = (
    "users",
    "api_keys",
    "audit_logs",
    "properties",
    "property_media",
    "leads",
    "lead_activities",
    "conversations",
    "messages",
    "agent_availability",
    "appointments",
    "documents",
    "document_extractions",
    "tasks",
    "outbound_messages",
    "llm_calls",
)

# Rows are visible when they belong to the session's tenant, or when the
# session has explicitly asked to act across tenants. The bypass exists for
# the background worker, which scans due work for every tenant in one query;
# it mirrors ``app.core.context.unscoped()`` and must be set deliberately.
POLICY_PREDICATE = """
    org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid
    OR coalesce(current_setting('app.bypass_rls', true), 'off') = 'on'
"""

# ``organizations`` is the tenant rather than a tenant-owned row, so it keys on
# its own primary key. Without this a tenant could read the whole customer
# list, which is a leak in itself.
ORG_POLICY_PREDICATE = """
    id = NULLIF(current_setting('app.current_org_id', true), '')::uuid
    OR coalesce(current_setting('app.bypass_rls', true), 'off') = 'on'
"""


# The least-privilege role the API and worker connect as. Created by
# scripts/db/01_app_role.sql before migrations run.
APP_ROLE = "estate_app"


def _grant_app_role_privileges() -> None:
    """Give the application role DML, and nothing else.

    Guarded so the migration still runs on a database where the role has not
    been provisioned — a developer using the owner account directly, for
    instance, where RLS will not engage and the README says so.
    """
    op.execute(
        f"""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{APP_ROLE}') THEN
                GRANT USAGE ON SCHEMA public TO {APP_ROLE};
                GRANT SELECT, INSERT, UPDATE, DELETE
                    ON ALL TABLES IN SCHEMA public TO {APP_ROLE};
                GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {APP_ROLE};
                ALTER DEFAULT PRIVILEGES IN SCHEMA public
                    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {APP_ROLE};
                ALTER DEFAULT PRIVILEGES IN SCHEMA public
                    GRANT USAGE, SELECT ON SEQUENCES TO {APP_ROLE};
            END IF;
        END
        $$
        """
    )


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return

    for table in TENANT_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        # FORCE makes the policy apply to the table owner too. Without it,
        # an application connecting as the owning role silently bypasses RLS
        # and this migration would be decorative.
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"""
            CREATE POLICY tenant_isolation ON {table}
                USING ({POLICY_PREDICATE})
                WITH CHECK ({POLICY_PREDICATE})
            """
        )

    op.execute("ALTER TABLE organizations ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE organizations FORCE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY tenant_isolation ON organizations
            USING ({ORG_POLICY_PREDICATE})
            WITH CHECK ({ORG_POLICY_PREDICATE})
        """
    )

    # --- Lexical search ----------------------------------------------------
    # GIN + trigram answers "baner" against "Baner, Pune" and tolerates the
    # misspellings that arrive through chat.
    op.execute(
        "CREATE INDEX ix_properties_search_document_trgm "
        "ON properties USING gin (search_document gin_trgm_ops)"
    )
    op.execute(
        "CREATE INDEX ix_properties_locality_trgm "
        "ON properties USING gin (locality gin_trgm_ops)"
    )
    op.execute(
        "CREATE INDEX ix_leads_name_trgm "
        "ON leads USING gin (full_name gin_trgm_ops)"
    )

    # --- Vector search -----------------------------------------------------
    # HNSW over cosine distance. Built on an empty table here so it costs
    # nothing; pgvector maintains it incrementally as listings are embedded.
    op.execute(
        "CREATE INDEX ix_properties_embedding_hnsw "
        "ON properties USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )

    _grant_app_role_privileges()


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return

    op.execute("DROP INDEX IF EXISTS ix_properties_embedding_hnsw")
    op.execute("DROP INDEX IF EXISTS ix_leads_name_trgm")
    op.execute("DROP INDEX IF EXISTS ix_properties_locality_trgm")
    op.execute("DROP INDEX IF EXISTS ix_properties_search_document_trgm")

    for table in (*TENANT_TABLES, "organizations"):
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
