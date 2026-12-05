"""Rebalance proposals.

``plan_rebalance`` is a pure function: given the portfolio, targets and limits it
returns the orders it would place and the reasons it skipped or shrank others.
``propose_rebalance`` stores that plan as orders waiting for owner approval. No
code in this module can execute an order.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel

from finance_agent import audit
from finance_agent.common import Actor
from finance_agent.config import TradingLimits
from finance_agent.db import transaction, utcnow
from finance_agent.investing.orders import OrderView, get_order, traded_notional_today
from finance_agent.investing.portfolio import PortfolioState, Position, load_state, value_portfolio
from finance_agent.money import floor_quantity, round_cents, to_cents


@dataclass(frozen=True)
class PlannedOrder:
    ticker: str
    side: str
    quantity: Decimal
    price: Decimal
    notional: Decimal
    limited_by: tuple[str, ...]


@dataclass(frozen=True)
class Skipped:
    ticker: str
    reason: str


@dataclass(frozen=True)
class RebalancePlan:
    orders: tuple[PlannedOrder, ...]
    skipped: tuple[Skipped, ...]
    positions: tuple[Position, ...]
    cash_after: Decimal


class SkippedView(BaseModel):
    ticker: str
    reason: str


class ProposalView(BaseModel):
    proposal_id: int
    created_at: str
    created_by: str
    orders: list[OrderView]
    limited_by: dict[int, list[str]]
    skipped: list[SkippedView]
    superseded_orders: int
    positions: list[Position]
    message: str


def _blocked_reason(side: str, limited: list[str]) -> str:
    if limited:
        return f"{side} blocked by {limited[-1]}"
    return f"{side} would be smaller than one share"


def _cap(quantity: Decimal, limit_value: Decimal, price: Decimal, fractional: bool) -> Decimal:
    return min(quantity, floor_quantity(max(limit_value, Decimal(0)) / price, fractional))


def plan_rebalance(state: PortfolioState, limits: TradingLimits, traded_today: Decimal) -> RebalancePlan:
    view = value_portfolio(state, limits)
    skipped = [Skipped(t, "no price available") for t in view.unpriced]
    daily_left = max(limits.max_daily_notional - traded_today, Decimal(0))
    free_cash = state.cash - limits.min_cash_buffer
    sells: list[tuple[Position, Decimal]] = []
    buys: list[tuple[Position, Decimal]] = []
    for position in view.positions:
        if not position.needs_rebalance or position.price is None or position.market_value is None:
            continue
        if not position.tradable:
            skipped.append(Skipped(position.ticker, "not in ALLOWED_TICKERS"))
            continue
        delta = view.investable_value * position.target_pct / 100 - position.market_value
        (sells if delta < 0 else buys).append((position, delta))

    orders: list[PlannedOrder] = []
    fractional = limits.allow_fractional
    # Sells first: they free cash that the buys may use.
    for position, delta in sorted(sells, key=lambda item: item[1]):
        price = position.price or Decimal(1)
        limited: list[str] = []
        quantity = floor_quantity(-delta / price, fractional)
        for name, cap in (
            ("position_size", floor_quantity(position.quantity, fractional) * price),
            ("max_order_notional", limits.max_order_notional),
            ("max_daily_notional", daily_left),
        ):
            capped = _cap(quantity, cap, price, fractional)
            if capped < quantity:
                quantity = capped
                limited.append(name)
        if quantity <= 0:
            skipped.append(Skipped(position.ticker, _blocked_reason("sell", limited)))
            continue
        notional = round_cents(quantity * price)
        daily_left -= notional
        free_cash += notional
        orders.append(PlannedOrder(position.ticker, "sell", quantity, price, notional, tuple(limited)))

    for position, delta in sorted(buys, key=lambda item: -item[1]):
        price = position.price or Decimal(1)
        limited = []
        quantity = floor_quantity(delta / price, fractional)
        for name, cap in (
            ("max_order_notional", limits.max_order_notional),
            ("max_daily_notional", daily_left),
            ("min_cash_buffer", free_cash),
        ):
            capped = _cap(quantity, cap, price, fractional)
            if capped < quantity:
                quantity = capped
                limited.append(name)
        if quantity <= 0:
            skipped.append(Skipped(position.ticker, _blocked_reason("buy", limited)))
            continue
        notional = round_cents(quantity * price)
        daily_left -= notional
        free_cash -= notional
        orders.append(PlannedOrder(position.ticker, "buy", quantity, price, notional, tuple(limited)))

    return RebalancePlan(tuple(orders), tuple(skipped), tuple(view.positions), free_cash + limits.min_cash_buffer)


def propose_rebalance(
    conn: sqlite3.Connection, limits: TradingLimits, actor: Actor, now: datetime | None = None
) -> ProposalView:
    """Store a fresh plan as PENDING_APPROVAL orders, superseding older pending ones."""
    moment = now or utcnow()
    stamp = moment.isoformat(timespec="seconds")
    with transaction(conn):
        plan = plan_rebalance(load_state(conn), limits, traded_notional_today(conn, moment))
        superseded = conn.execute(
            "UPDATE orders SET status = 'SUPERSEDED', decided_at = ?, decided_by = ? WHERE status = 'PENDING_APPROVAL'",
            (stamp, actor.label),
        ).rowcount
        summary = {
            "skipped": [[s.ticker, s.reason] for s in plan.skipped],
            "drift": [[p.ticker, str(p.drift_pct) if p.drift_pct is not None else None] for p in plan.positions],
        }
        proposal_id = int(
            conn.execute(
                "INSERT INTO proposals (created_at, created_by, summary_json) VALUES (?, ?, ?)",
                (stamp, actor.label, json.dumps(summary)),
            ).lastrowid
            or 0
        )
        order_ids: list[int] = []
        limited_by: dict[int, list[str]] = {}
        for planned in plan.orders:
            order_id = int(
                conn.execute(
                    "INSERT INTO orders (proposal_id, ticker, side, quantity, ref_price, notional_cents, status, "
                    "created_at, created_by) VALUES (?, ?, ?, ?, ?, ?, 'PENDING_APPROVAL', ?, ?)",
                    (
                        proposal_id,
                        planned.ticker,
                        planned.side,
                        str(planned.quantity),
                        str(planned.price),
                        to_cents(planned.notional),
                        stamp,
                        actor.label,
                    ),
                ).lastrowid
                or 0
            )
            order_ids.append(order_id)
            limited_by[order_id] = list(planned.limited_by)
        audit.append(
            conn,
            actor.label,
            "proposal.created",
            {
                "proposal_id": proposal_id,
                "orders": [
                    [oid, p.side, p.ticker, str(p.quantity), str(p.notional)]
                    for oid, p in zip(order_ids, plan.orders, strict=True)
                ],
                "skipped": summary["skipped"],
                "superseded": superseded,
            },
        )
        orders = [get_order(conn, oid) for oid in order_ids]

    if orders:
        message = (
            f"{len(orders)} order(s) are waiting for owner approval. Nothing is executed until each one is approved."
        )
    else:
        message = "No trades are needed: every position is within the drift threshold or blocked by a limit."
    return ProposalView(
        proposal_id=proposal_id,
        created_at=stamp,
        created_by=actor.label,
        orders=orders,
        limited_by=limited_by,
        skipped=[SkippedView(ticker=s.ticker, reason=s.reason) for s in plan.skipped],
        superseded_orders=superseded,
        positions=list(plan.positions),
        message=message,
    )
