"""Column types that behave on both PostgreSQL and SQLite.

Production runs on PostgreSQL. The test suite runs on SQLite so it needs no
services, which means any Postgres-specific type needs a portable variant.
"""

from __future__ import annotations

from typing import Any

from pgvector.sqlalchemy import Vector as PGVector
from sqlalchemy import JSON, Text, TypeDecorator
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

    def __init__(self, enum_class: type, **kwargs: Any) -> None:
        self.enum_class = enum_class
        super().__init__(**kwargs)

    def process_bind_param(self, value: Any, dialect: Any) -> str | None:
        if value is None:
            return None
        return str(value.value if isinstance(value, self.enum_class) else value)

    def process_result_value(self, value: Any, dialect: Any) -> Any:
        if value is None:
            return None
        try:
            return self.enum_class(value)
        except ValueError:
            return value
