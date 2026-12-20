"""Shared request and response shapes."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class Schema(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")


class Page(BaseModel, Generic[T]):
    """A slice of a result set.

    Offset paging, deliberately: brokerage result sets are small and sorting
    by price or score is more useful to users than the stable ordering a
    cursor would require.
    """

    items: list[T]
    total: int = Field(description="Total rows matching the filter, ignoring paging.")
    limit: int
    offset: int

    @property
    def has_more(self) -> bool:
        return self.offset + len(self.items) < self.total


class PageParams(BaseModel):
    limit: int = Field(default=25, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class Message(BaseModel):
    """A plain acknowledgement where there is nothing else to return."""

    message: str
    detail: dict[str, Any] | None = None
