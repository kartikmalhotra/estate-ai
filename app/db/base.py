"""Declarative base, shared mixins, and tenant isolation at the ORM layer."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Index, MetaData, Uuid, event, func
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    declared_attr,
    mapped_column,
    with_loader_criteria,
)

from app.core.context import current_org_id, tenant_scope_bypassed
from app.core.errors import ForbiddenError, TenantResolutionError

# Predictable constraint names so Alembic can autogenerate reversible migrations.
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)

    def __repr__(self) -> str:
        identifier = getattr(self, "id", None)
        return f"<{type(self).__name__} id={identifier}>"


class UUIDPrimaryKeyMixin:
    """UUID v4 primary keys.

    Sequential integers leak volume and let one tenant guess another's row
    ids; UUIDs also let a client mint an id before the row exists, which the
    document upload flow relies on.
    """

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)


class TimestampMixin:
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class TenantScoped:
    """Marks a table as belonging to exactly one organisation.

    Inheriting this is the only thing a model needs to do to get automatic
    query filtering and insert stamping; see the event listeners below.
    """

    @declared_attr
    @classmethod
    def org_id(cls) -> Mapped[uuid.UUID]:
        return mapped_column(
            Uuid(as_uuid=True),
            ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )

    @declared_attr.directive
    @classmethod
    def __table_args__(cls) -> tuple[Any, ...]:
        """Compose the shared tenant index with whatever the model adds.

        Models declare their own constraints in ``__extra_table_args__`` so
        they do not have to restate the composite index every time. Requires
        ``TimestampMixin`` for the ``created_at`` half of the index.
        """
        # Most reads are "this tenant's rows, newest first".
        # __tablename__ is defined on the concrete model, not on this mixin.
        table_name = cls.__tablename__  # type: ignore[attr-defined]
        return (
            Index(f"ix_{table_name}_org_created", "org_id", "created_at"),
            *getattr(cls, "__extra_table_args__", ()),
        )


@event.listens_for(Session, "do_orm_execute")
def _scope_queries_to_tenant(execute_state: Any) -> None:
    """Add ``WHERE org_id = <current tenant>`` to every ORM SELECT.

    Fails closed: with no tenant bound, the criteria compares against NULL,
    which matches no rows because ``org_id`` is NOT NULL. Forgetting to bind a
    tenant therefore returns nothing rather than everything.
    """
    if not execute_state.is_select or execute_state.is_column_load:
        return
    if execute_state.execution_options.get("skip_tenant_filter", False):
        return
    if tenant_scope_bypassed():
        return

    org_id = current_org_id()
    execute_state.statement = execute_state.statement.options(
        with_loader_criteria(
            TenantScoped,
            lambda cls: cls.org_id == org_id,
            include_aliases=True,
        )
    )


@event.listens_for(Session, "before_flush")
def _stamp_and_guard_tenant(session: Session, _flush_context: Any, _instances: Any) -> None:
    """Stamp ``org_id`` on new rows and refuse writes that cross tenants."""
    if tenant_scope_bypassed():
        return
    org_id = current_org_id()

    for obj in session.new:
        if not isinstance(obj, TenantScoped):
            continue
        if obj.org_id is None:
            if org_id is None:
                raise TenantResolutionError(
                    f"Cannot persist {type(obj).__name__} without an organisation in context."
                )
            obj.org_id = org_id
        elif org_id is not None and obj.org_id != org_id:
            raise ForbiddenError(
                f"Refusing to create {type(obj).__name__} for another organisation."
            )

    for obj in session.dirty:
        if not isinstance(obj, TenantScoped) or not session.is_modified(obj):
            continue
        if org_id is not None and obj.org_id != org_id:
            raise ForbiddenError(
                f"Refusing to modify {type(obj).__name__} belonging to another organisation."
            )

    for obj in session.deleted:
        if isinstance(obj, TenantScoped) and org_id is not None and obj.org_id != org_id:
            raise ForbiddenError(
                f"Refusing to delete {type(obj).__name__} belonging to another organisation."
            )
