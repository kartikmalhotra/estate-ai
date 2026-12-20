"""Alembic environment.

Runs migrations synchronously against the URL derived from application
settings, and imports every model so autogenerate sees the full metadata.
"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.core.config import settings
from app.db.base import Base

import app.models  # noqa: F401  (registers every table on Base.metadata)

config = context.config
config.set_main_option("sqlalchemy.url", settings.sync_database_url)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


# Indexes created with raw SQL in a migration because SQLAlchemy cannot
# express them: GIN with trigram operator classes, and pgvector's HNSW.
# Autogenerate cannot see them in the model metadata, so without this it
# proposes dropping them on every run.
HAND_MANAGED_INDEXES = frozenset(
    {
        "ix_properties_search_document_trgm",
        "ix_properties_locality_trgm",
        "ix_leads_name_trgm",
        "ix_properties_embedding_hnsw",
    }
)


def _include_object(obj, name, type_, reflected, compare_to) -> bool:
    """Keep autogenerate from proposing drops for things we manage by hand."""
    if type_ == "table" and name in {"alembic_version"}:
        return False
    if type_ == "index" and name in HAND_MANAGED_INDEXES:
        return False
    return True


def _render_item(type_, obj, autogen_context) -> str | bool:
    """Render custom column types as something the migration can import.

    ``StringEnum`` takes the enum class as a constructor argument, which
    autogenerate cannot reproduce. Its storage is plain text and the
    application enum does the validating, so emit the underlying type.
    """
    from app.db.types import StringEnum, UTCDateTime

    if type_ == "type" and isinstance(obj, StringEnum):
        return "sa.Text()"
    if type_ == "type" and isinstance(obj, UTCDateTime):
        # Same DDL as before the decorator existed, so no migration is needed.
        return "sa.DateTime(timezone=True)"
    return False


def run_migrations_offline() -> None:
    context.configure(
        url=settings.sync_database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
        include_object=_include_object,
        render_item=_render_item,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
            include_object=_include_object,
            render_item=_render_item,
            # SQLite cannot ALTER most things; batch mode rewrites the table.
            render_as_batch=settings.is_sqlite,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
