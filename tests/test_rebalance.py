from __future__ import annotations

import sqlite3
from dataclasses import replace
from decimal import Decimal

import pytest
from pydantic import ValidationError

from finance_agent.common import Actor
from finance_agent.config import Settings, TradingLimits
from finance_agent.errors import ValidationFailed
from finance_agent.investing.orders import list_orders
from finance_agent.investing.portfolio import (
    Holding,
    PortfolioState,
    TargetIn,
    TargetsUpdate,
    set_targets,
    value_portfolio,
)
from finance_agent.investing.rebalance import plan_rebalance, propose_rebalance

from .conftest import seed_portfolio

LIMITS = TradingLimits(
    allowed_tickers=frozenset({"VTI", "VXUS", "BND"}),
    min_cash_buffer=Decimal("500.00"),
    max_order_notional=Decimal("2000.00"),
    max_daily_notional=Decimal("5000.00"),
    allow_fractional=False,
    drift_threshold_pct=Decimal("5"),
)


def _state(cash: str = "3000.00", **extra: tuple[str, str]) -> PortfolioState:
    holdings = {"VTI": ("40", "250.00"), "VXUS": ("30", "60.00"), "BND": ("20", "72.00"), **extra}
    return PortfolioState(
        cash=Decimal(cash),
        holdings={t: Holding(Decimal(q), Decimal(p)) for t, (q, p) in holdings.items()},
        prices={t: Decimal(p) for t, (_, p) in holdings.items()},
        targets={"VTI": Decimal(50), "VXUS": Decimal(30), "BND": Decimal(20)},
    )


def _orders(plan: object) -> list[tuple[str, str, Decimal, Decimal, tuple[str, ...]]]:
    return [(o.side, o.ticker, o.quantity, o.notional, o.limited_by) for o in plan.orders]  # type: ignore[attr-defined]


def test_drift_is_measured_against_investable_value() -> None:
    view = value_portfolio(_state(), LIMITS)
    assert view.total_value == Decimal("16240.00")
    assert view.investable_value == Decimal("15740.00")
    vti = next(p for p in view.positions if p.ticker == "VTI")
    assert vti.current_pct == Decimal("63.53")
    assert vti.drift_pct == Decimal("13.53")
    assert vti.needs_rebalance


def test_plan_respects_every_limit() -> None:
    plan = plan_rebalance(_state(), LIMITS, traded_today=Decimal(0))
    assert _orders(plan) == [
        # Sell first; 8 shares (2000.00) is exactly the max order size.
        ("sell", "VTI", Decimal(8), Decimal("2000.00"), ()),
        # Wanted 48 shares (~2922), capped at floor(2000 / 60) = 33.
        ("buy", "VXUS", Decimal(33), Decimal("1980.00"), ("max_order_notional",)),
        # Wanted 23 shares, but only 1020.00 of the 5000.00 daily cap is left: 14 shares.
        ("buy", "BND", Decimal(14), Decimal("1008.00"), ("max_daily_notional",)),
    ]
    total = sum(o.notional for o in plan.orders)
    assert total <= LIMITS.max_daily_notional
    assert plan.cash_after >= LIMITS.min_cash_buffer


def test_cash_buffer_limits_buys() -> None:
    limits = replace(LIMITS, min_cash_buffer=Decimal("2900.00"))
    state = PortfolioState(
        cash=Decimal("3000.00"),
        holdings={"ACME": Holding(Decimal(10), Decimal(100))},  # cannot be sold to raise cash
        prices={"ACME": Decimal(100), "BND": Decimal(30)},
        targets={"BND": Decimal(100)},
    )
    plan = plan_rebalance(state, limits, Decimal(0))
    buy = next(o for o in plan.orders if o.ticker == "BND")
    assert buy.quantity == Decimal(3), "only 100.00 above the 2900.00 buffer is spendable"
    assert buy.limited_by == ("min_cash_buffer",)
    assert plan.cash_after == Decimal("2910.00")


def test_daily_cap_counts_earlier_trades() -> None:
    plan = plan_rebalance(_state(), LIMITS, traded_today=Decimal("4990.00"))
    assert plan.orders == ()
    assert {s.reason for s in plan.skipped} == {
        "sell blocked by max_daily_notional",
        "buy blocked by max_daily_notional",
    }


def test_disallowed_and_unpriced_tickers_are_skipped() -> None:
    state = _state(ACME=("200", "15.00"))
    state.prices.pop("BND")
    plan = plan_rebalance(state, LIMITS, Decimal(0))
    traded = {o.ticker for o in plan.orders}
    assert "ACME" not in traded
    assert "BND" not in traded
    reasons = {s.ticker: s.reason for s in plan.skipped}
    assert reasons["ACME"] == "not in ALLOWED_TICKERS"
    assert reasons["BND"] == "no price available"


def test_no_fractional_shares_unless_enabled() -> None:
    state = PortfolioState(
        cash=Decimal("1500.00"),
        holdings={},
        prices={"VTI": Decimal("333.33")},
        targets={"VTI": Decimal(100)},
    )
    whole = plan_rebalance(state, LIMITS, Decimal(0)).orders[0]
    assert whole.quantity == Decimal(3)
    fractional = plan_rebalance(state, replace(LIMITS, allow_fractional=True), Decimal(0)).orders[0]
    assert fractional.quantity == Decimal("3.00003")
    assert fractional.notional <= Decimal("1000.00")


def test_zero_target_sells_the_whole_position() -> None:
    state = PortfolioState(
        cash=Decimal("0.00"),
        holdings={"VTI": Holding(Decimal(3), Decimal(100)), "BND": Holding(Decimal(0), Decimal(1))},
        prices={"VTI": Decimal(100), "BND": Decimal(10)},
        targets={"BND": Decimal(100)},
    )
    plan = plan_rebalance(state, replace(LIMITS, min_cash_buffer=Decimal(0)), Decimal(0))
    sell = next(o for o in plan.orders if o.side == "sell")
    assert sell.quantity == Decimal(3)


def test_within_threshold_means_no_trades() -> None:
    state = PortfolioState(
        cash=Decimal("500.00"),
        holdings={"VTI": Holding(Decimal(52), Decimal(100)), "BND": Holding(Decimal(48), Decimal(100))},
        prices={"VTI": Decimal(100), "BND": Decimal(100)},
        targets={"VTI": Decimal(50), "BND": Decimal(50)},
    )
    assert plan_rebalance(state, LIMITS, Decimal(0)).orders == ()


def test_proposal_creates_pending_orders_and_supersedes_old_ones(conn: sqlite3.Connection, settings: Settings) -> None:
    seed_portfolio(conn, settings)
    first = propose_rebalance(conn, settings.limits, Actor.owner())
    assert first.orders
    assert all(o.status == "PENDING_APPROVAL" for o in first.orders)
    second = propose_rebalance(conn, settings.limits, Actor.agent())
    assert second.superseded_orders == len(first.orders)
    statuses = {o.id: o.status for o in list_orders(conn)}
    assert all(statuses[o.id] == "SUPERSEDED" for o in first.orders)
    assert all(statuses[o.id] == "PENDING_APPROVAL" for o in second.orders)
    assert second.orders[0].created_by == "agent:chat"


def test_targets_must_sum_to_100_and_be_allowed(conn: sqlite3.Connection, settings: Settings) -> None:
    with pytest.raises(ValidationError):
        TargetsUpdate(targets=[TargetIn(ticker="VTI", weight_pct="60"), TargetIn(ticker="BND", weight_pct="30")])
    with pytest.raises(ValidationError):
        TargetIn(ticker="not a ticker!", weight_pct="10")
    with pytest.raises(ValidationFailed):
        set_targets(
            conn, TargetsUpdate(targets=[TargetIn(ticker="ACME", weight_pct="100")]), settings.limits, Actor.owner()
        )
