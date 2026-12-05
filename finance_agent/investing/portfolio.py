"""Holdings, prices, target allocation and drift."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from finance_agent import audit
from finance_agent.common import Actor, Ticker
from finance_agent.config import TradingLimits
from finance_agent.db import iso_now, transaction
from finance_agent.errors import ValidationFailed
from finance_agent.money import NonNegativeMoney, Price, Quantity, from_cents, round_cents, to_cents

PCT = Decimal("0.01")


class HoldingIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: Ticker
    quantity: Quantity
    avg_cost: Price


class PortfolioSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cash: NonNegativeMoney
    holdings: list[HoldingIn] = Field(default_factory=list, max_length=200)

    @field_validator("holdings")
    @classmethod
    def _unique(cls, value: list[HoldingIn]) -> list[HoldingIn]:
        tickers = [h.ticker for h in value]
        if len(tickers) != len(set(tickers)):
            raise ValueError("each ticker may appear only once")
        return value


class PriceIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: Ticker
    price: Price


class PricesUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prices: list[PriceIn] = Field(min_length=1, max_length=500)


class TargetIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: Ticker
    weight_pct: Decimal = Field(gt=0, le=100, decimal_places=2)


class TargetsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    targets: list[TargetIn] = Field(min_length=1, max_length=50)

    @field_validator("targets")
    @classmethod
    def _sums_to_100(cls, value: list[TargetIn]) -> list[TargetIn]:
        if len({t.ticker for t in value}) != len(value):
            raise ValueError("each ticker may appear only once")
        total = sum((t.weight_pct for t in value), Decimal(0))
        if total != 100:
            raise ValueError(f"target weights must add up to 100 (got {total})")
        return value


@dataclass(frozen=True)
class Holding:
    quantity: Decimal
    avg_cost: Decimal


@dataclass(frozen=True)
class PortfolioState:
    cash: Decimal
    holdings: dict[str, Holding]
    prices: dict[str, Decimal]
    targets: dict[str, Decimal]


class Position(BaseModel):
    ticker: str
    quantity: Decimal
    avg_cost: Decimal | None
    price: Decimal | None
    market_value: Decimal | None
    current_pct: Decimal | None
    target_pct: Decimal
    drift_pct: Decimal | None
    needs_rebalance: bool
    tradable: bool


class PortfolioView(BaseModel):
    cash: Decimal
    invested_value: Decimal
    total_value: Decimal
    investable_value: Decimal
    min_cash_buffer: Decimal
    drift_threshold_pct: Decimal
    positions: list[Position]
    unpriced: list[str]


def load_state(conn: sqlite3.Connection) -> PortfolioState:
    cash_row = conn.execute("SELECT cash_cents FROM portfolio WHERE id = 1").fetchone()
    holdings = {
        str(r["ticker"]): Holding(Decimal(r["quantity"]), Decimal(r["avg_cost"]))
        for r in conn.execute("SELECT ticker, quantity, avg_cost FROM holdings")
    }
    prices = {str(r["ticker"]): Decimal(r["price"]) for r in conn.execute("SELECT ticker, price FROM prices")}
    targets = {
        str(r["ticker"]): Decimal(r["weight_pct"]) for r in conn.execute("SELECT ticker, weight_pct FROM targets")
    }
    return PortfolioState(
        from_cents(int(cash_row["cash_cents"])) if cash_row else Decimal("0.00"), holdings, prices, targets
    )


def value_portfolio(state: PortfolioState, limits: TradingLimits) -> PortfolioView:
    """Weights are measured against the investable value: total value minus the cash buffer."""
    tickers = sorted(set(state.holdings) | set(state.targets))
    values: dict[str, Decimal] = {}
    unpriced: list[str] = []
    for ticker in tickers:
        held = state.holdings.get(ticker)
        price = state.prices.get(ticker)
        if price is None:
            if held is not None and held.quantity > 0:
                unpriced.append(ticker)
            continue
        values[ticker] = round_cents((held.quantity if held else Decimal(0)) * price)
    invested = sum(values.values(), Decimal("0.00"))
    total = state.cash + invested
    investable = max(total - limits.min_cash_buffer, Decimal("0.00"))

    positions = []
    for ticker in tickers:
        held = state.holdings.get(ticker)
        target = state.targets.get(ticker, Decimal(0))
        value = values.get(ticker)
        current = (value * 100 / investable).quantize(PCT, ROUND_HALF_UP) if value is not None and investable else None
        drift = (current - target).quantize(PCT) if current is not None else None
        positions.append(
            Position(
                ticker=ticker,
                quantity=held.quantity if held else Decimal(0),
                avg_cost=held.avg_cost if held else None,
                price=state.prices.get(ticker),
                market_value=value,
                current_pct=current,
                target_pct=target,
                drift_pct=drift,
                needs_rebalance=drift is not None and abs(drift) >= limits.drift_threshold_pct,
                tradable=ticker in limits.allowed_tickers,
            )
        )
    return PortfolioView(
        cash=state.cash,
        invested_value=invested,
        total_value=total,
        investable_value=investable,
        min_cash_buffer=limits.min_cash_buffer,
        drift_threshold_pct=limits.drift_threshold_pct,
        positions=positions,
        unpriced=unpriced,
    )


def replace_holdings(conn: sqlite3.Connection, snapshot: PortfolioSnapshot, actor: Actor) -> None:
    """Replace the whole portfolio with a broker statement snapshot."""
    with transaction(conn):
        conn.execute("DELETE FROM holdings")
        conn.executemany(
            "INSERT INTO holdings (ticker, quantity, avg_cost) VALUES (?, ?, ?)",
            [(h.ticker, str(h.quantity), str(h.avg_cost)) for h in snapshot.holdings if h.quantity > 0],
        )
        conn.execute("UPDATE portfolio SET cash_cents = ? WHERE id = 1", (to_cents(snapshot.cash),))
        audit.append(
            conn,
            actor.label,
            "portfolio.snapshot",
            {
                "cash": str(snapshot.cash),
                "holdings": [[h.ticker, str(h.quantity)] for h in snapshot.holdings],
            },
        )


def update_prices(conn: sqlite3.Connection, update: PricesUpdate, actor: Actor) -> None:
    now = iso_now()
    with transaction(conn):
        conn.executemany(
            "INSERT INTO prices (ticker, price, as_of) VALUES (?, ?, ?) "
            "ON CONFLICT(ticker) DO UPDATE SET price = excluded.price, as_of = excluded.as_of",
            [(p.ticker, str(p.price), now) for p in update.prices],
        )
        audit.append(conn, actor.label, "prices.updated", {"prices": [[p.ticker, str(p.price)] for p in update.prices]})


def set_targets(conn: sqlite3.Connection, update: TargetsUpdate, limits: TradingLimits, actor: Actor) -> None:
    not_allowed = sorted(t.ticker for t in update.targets if t.ticker not in limits.allowed_tickers)
    if not_allowed:
        raise ValidationFailed("targets include tickers outside ALLOWED_TICKERS", not_allowed)
    with transaction(conn):
        conn.execute("DELETE FROM targets")
        conn.executemany(
            "INSERT INTO targets (ticker, weight_pct) VALUES (?, ?)",
            [(t.ticker, str(t.weight_pct)) for t in update.targets],
        )
        audit.append(
            conn,
            actor.label,
            "targets.updated",
            {"targets": [[t.ticker, str(t.weight_pct)] for t in update.targets]},
        )
