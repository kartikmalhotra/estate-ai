"""Column types that behave on both PostgreSQL and SQLite.

Production runs on PostgreSQL. The test suite runs on SQLite so it needs no
services, which means any Postgres-specific type needs a portable variant.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from pgvector.sqlalchemy import Vector as PGVector
from sqlalchemy import JSON, DateTime, Text, TypeDecorator
from sqlalchemy.dialects.postgresql import JSONB


def JSONColumn() -> Any:  # noqa: N802 - reads as a type at the call site
    """JSONB on PostgreSQL (indexable, binary), plain JSON elsewhere."""
    return JSON().with_variant(JSONB(), "postgresql")


def EmbeddingColumn(dimensions: int) -> Any:  # noqa: N802
    """A pgvector column on PostgreSQL, degrading to JSON on SQLite.

    Similarity search is only issued when ``settings.vector_search_available``
    is true, so the SQLite variant just stores the values inertly.
    """
    return JSON().with_variant(PGVector(dimensions), "postgresql")


class StringEnum(TypeDecorator):
    """Store a Python ``StrEnum`` as a plain string.

    Native PostgreSQL enums make every added variant a migration with an
    exclusive lock, so we trade database-level validation for the application
    enum plus a CHECK-free varchar. Unknown values round-trip as raw strings
    rather than raising, which keeps a rolling deploy from crashing on a value
    written by a newer instance.
    """

    impl = Text
    cache_ok = True

    def __init__(self, enum_class: type[Any], **kwargs: Any) -> None:
        self.enum_class = enum_class
        super().__init__(**kwargs)

    def process_bind_param(self, value: Any, dialect: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, self.enum_class):
            return str(value.value)
        return str(value)  # already a raw string, e.g. from a bulk insert

    def process_result_value(self, value: Any, dialect: Any) -> Any:
        if value is None:
            return None
        try:
            return self.enum_class(value)
        except ValueError:
            return value


class UTCDateTime(TypeDecorator):
    """A timestamp that is always timezone-aware UTC on the way out.

    PostgreSQL returns ``timestamptz`` as an aware datetime; SQLite has no
    timezone type and hands back a naive one. Mixing the two raises
    ``TypeError: can't compare offset-naive and offset-aware datetimes`` at
    whatever unlucky line first compares a stored time with ``now()`` — which
    in this codebase was the appointment overlap check.

    Normalising here means no caller has to remember which backend it is
    talking to.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: dt.datetime | None, dialect: object) -> dt.datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            # A naive value from application code is taken as UTC rather than
            # silently stored with an unknown offset.
            return value.replace(tzinfo=dt.UTC)
        return value.astimezone(dt.UTC)

    def process_result_value(
        self, value: dt.datetime | None, dialect: object
    ) -> dt.datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=dt.UTC)
        return value.astimezone(dt.UTC)
