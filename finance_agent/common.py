"""Small shared types: actors, months and tickers."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, StringConstraints

MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"
_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.]{0,9}$")

Month = Annotated[str, StringConstraints(pattern=MONTH_PATTERN)]


def _normalise_ticker(value: str) -> str:
    ticker = value.strip().upper()
    if not _TICKER_RE.match(ticker):
        raise ValueError("ticker must be 1-10 characters: letters, digits or '.'")
    return ticker


Ticker = Annotated[str, StringConstraints(max_length=10), AfterValidator(_normalise_ticker)]


class ActorKind(StrEnum):
    OWNER = "owner"
    AGENT = "agent"
    SYSTEM = "system"


@dataclass(frozen=True)
class Actor:
    """Who is performing an action. Only an OWNER may approve or execute orders."""

    kind: ActorKind
    name: str

    @property
    def label(self) -> str:
        return f"{self.kind.value}:{self.name}"

    @classmethod
    def owner(cls) -> Actor:
        return cls(ActorKind.OWNER, "api-token")

    @classmethod
    def agent(cls, name: str = "chat") -> Actor:
        return cls(ActorKind.AGENT, name)

    @classmethod
    def system(cls, name: str = "cli") -> Actor:
        return cls(ActorKind.SYSTEM, name)


def month_of(day: date) -> str:
    return f"{day.year:04d}-{day.month:02d}"


def month_bounds(month: str) -> tuple[str, str]:
    """Return ISO dates ``[first day, first day of next month)`` for an index-friendly range."""
    year, mon = (int(part) for part in month.split("-"))
    start = date(year, mon, 1)
    end = date(year + 1, 1, 1) if mon == 12 else date(year, mon + 1, 1)
    return start.isoformat(), end.isoformat()


def add_months(day: date, months: int) -> date:
    index = day.year * 12 + (day.month - 1) + months
    year, mon = divmod(index, 12)
    last_day = calendar.monthrange(year, mon + 1)[1]
    return date(year, mon + 1, min(day.day, last_day))


def months_between(start: date, end: date) -> int:
    """Whole calendar months from ``start`` until ``end`` (0 if end is not later)."""
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day < start.day:
        months -= 1
    return max(months, 0)
