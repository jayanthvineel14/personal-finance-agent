"""The order approval queue, execution checks and the kill switch.

An order is created as PENDING_APPROVAL by a proposal. Only ``approve_order``
called with an OWNER actor can move it forward, and every limit is checked again
at that moment against the current portfolio, prices and kill switch.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from finance_agent import audit
from finance_agent.common import Actor, ActorKind
from finance_agent.config import TradingLimits
from finance_agent.db import get_state, set_state, transaction, utcnow
from finance_agent.errors import (
    BrokerError,
    ConflictError,
    LimitViolation,
    NotFoundError,
    PermissionDenied,
    TradingHalted,
)
from finance_agent.investing.brokers import Broker, BrokerResult, OrderTicket
from finance_agent.money import floor_quantity, from_cents, round_cents, to_cents

OrderStatus = Literal["PENDING_APPROVAL", "APPROVED", "SUBMITTED", "EXECUTED", "REJECTED", "SUPERSEDED", "FAILED"]
Side = Literal["buy", "sell"]
_IN_FLIGHT = ("APPROVED", "SUBMITTED", "EXECUTED")
_KILL_SWITCH_KEY = "kill_switch"


class OrderView(BaseModel):
    id: int
    proposal_id: int
    ticker: str
    side: Side
    quantity: Decimal
    ref_price: Decimal
    notional: Decimal
    status: OrderStatus
    created_at: str
    created_by: str
    decided_at: str | None
    decided_by: str | None
    executed_at: str | None
    fill_price: Decimal | None
    broker: str | None
    broker_order_id: str | None
    failure_reason: str | None


class KillSwitchState(BaseModel):
    engaged: bool
    reason: str | None = None
    changed_at: str | None = None
    changed_by: str | None = None


class KillSwitchUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    engaged: bool
    reason: str | None = Field(default=None, max_length=200)


class RejectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reason: str | None = Field(default=None, max_length=200)


def _row_to_order(row: sqlite3.Row) -> OrderView:
    return OrderView(
        id=int(row["id"]),
        proposal_id=int(row["proposal_id"]),
        ticker=str(row["ticker"]),
        side=row["side"],
        quantity=Decimal(row["quantity"]),
        ref_price=Decimal(row["ref_price"]),
        notional=from_cents(int(row["notional_cents"])),
        status=row["status"],
        created_at=str(row["created_at"]),
        created_by=str(row["created_by"]),
        decided_at=row["decided_at"],
        decided_by=row["decided_by"],
        executed_at=row["executed_at"],
        fill_price=Decimal(row["fill_price"]) if row["fill_price"] is not None else None,
        broker=row["broker"],
        broker_order_id=row["broker_order_id"],
        failure_reason=row["failure_reason"],
    )


def get_order(conn: sqlite3.Connection, order_id: int) -> OrderView:
    row = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"order {order_id} not found")
    return _row_to_order(row)


def list_orders(conn: sqlite3.Connection, status: OrderStatus | None = None, limit: int = 100) -> list[OrderView]:
    rows = conn.execute(
        "SELECT * FROM orders WHERE (:status IS NULL OR status = :status) ORDER BY id DESC LIMIT :limit",
        {"status": status, "limit": max(1, min(limit, 500))},
    ).fetchall()
    return [_row_to_order(row) for row in rows]


def traded_notional_today(conn: sqlite3.Connection, now: datetime, exclude_order: int | None = None) -> Decimal:
    """Notional approved, submitted or executed on the current UTC day (both sides count)."""
    row = conn.execute(
        "SELECT COALESCE(SUM(notional_cents), 0) AS total FROM orders "
        "WHERE status IN (?, ?, ?) AND substr(decided_at, 1, 10) = ? AND id != ?",
        (*_IN_FLIGHT, now.date().isoformat(), exclude_order or -1),
    ).fetchone()
    return from_cents(int(row["total"]))


def kill_switch_state(conn: sqlite3.Connection) -> KillSwitchState:
    raw = get_state(conn, _KILL_SWITCH_KEY)
    return KillSwitchState.model_validate_json(raw) if raw else KillSwitchState(engaged=False)


def set_kill_switch(conn: sqlite3.Connection, update: KillSwitchUpdate, actor: Actor) -> KillSwitchState:
    if actor.kind is ActorKind.AGENT:
        raise PermissionDenied("the agent cannot change the kill switch")
    state = KillSwitchState(
        engaged=update.engaged,
        reason=update.reason,
        changed_at=utcnow().isoformat(timespec="seconds"),
        changed_by=actor.label,
    )
    with transaction(conn):
        set_state(conn, _KILL_SWITCH_KEY, state.model_dump_json())
        audit.append(conn, actor.label, "kill_switch.changed", {"engaged": update.engaged, "reason": update.reason})
    return state


def _require_owner(actor: Actor, action: str) -> None:
    if actor.kind is not ActorKind.OWNER:
        raise PermissionDenied(f"only the owner can {action} orders")


def _check_limits(
    conn: sqlite3.Connection,
    order: OrderView,
    price: Decimal,
    limits: TradingLimits,
    now: datetime,
) -> Decimal:
    """Re-validate an order against the current state; return its notional at ``price``."""
    if order.ticker not in limits.allowed_tickers:
        raise LimitViolation(f"{order.ticker} is not in ALLOWED_TICKERS")
    if order.quantity <= 0:
        raise LimitViolation("quantity must be positive")
    if floor_quantity(order.quantity, limits.allow_fractional) != order.quantity:
        raise LimitViolation("fractional shares are disabled")
    notional = round_cents(order.quantity * price)
    if notional > limits.max_order_notional:
        raise LimitViolation(f"order notional {notional} exceeds MAX_ORDER_NOTIONAL {limits.max_order_notional}")
    traded = traded_notional_today(conn, now, exclude_order=order.id)
    if traded + notional > limits.max_daily_notional:
        raise LimitViolation(
            f"order would bring today's traded notional to {traded + notional}, "
            f"above MAX_DAILY_NOTIONAL {limits.max_daily_notional}"
        )
    if order.side == "buy":
        cash = from_cents(int(conn.execute("SELECT cash_cents FROM portfolio WHERE id = 1").fetchone()["cash_cents"]))
        reserved = from_cents(
            int(
                conn.execute(
                    "SELECT COALESCE(SUM(notional_cents), 0) AS r FROM orders "
                    "WHERE status = 'APPROVED' AND side = 'buy' AND id != ?",
                    (order.id,),
                ).fetchone()["r"]
            )
        )
        if cash - reserved - notional < limits.min_cash_buffer:
            raise LimitViolation(
                f"buying would leave {cash - reserved - notional} cash, below MIN_CASH_BUFFER {limits.min_cash_buffer}"
            )
    else:
        row = conn.execute("SELECT quantity FROM holdings WHERE ticker = ?", (order.ticker,)).fetchone()
        held = Decimal(row["quantity"]) if row else Decimal(0)
        pending_sells = sum(
            (
                Decimal(r["quantity"])
                for r in conn.execute(
                    "SELECT quantity FROM orders "
                    "WHERE status = 'APPROVED' AND side = 'sell' AND ticker = ? AND id != ?",
                    (order.ticker, order.id),
                )
            ),
            Decimal(0),
        )
        if order.quantity > held - pending_sells:
            raise LimitViolation(f"cannot sell {order.quantity} {order.ticker}; only {held - pending_sells} available")
    return notional


def _apply_fill(conn: sqlite3.Connection, order: OrderView, result: BrokerResult) -> Decimal:
    price = result.fill_price or order.ref_price
    quantity = result.filled_quantity or order.quantity
    notional = round_cents(quantity * price)
    row = conn.execute("SELECT quantity, avg_cost FROM holdings WHERE ticker = ?", (order.ticker,)).fetchone()
    held = Decimal(row["quantity"]) if row else Decimal(0)
    if order.side == "buy":
        new_qty = held + quantity
        old_cost = held * Decimal(row["avg_cost"]) if row else Decimal(0)
        avg_cost = ((old_cost + quantity * price) / new_qty).quantize(Decimal("0.0001"), ROUND_HALF_UP)
        conn.execute(
            "INSERT INTO holdings (ticker, quantity, avg_cost) VALUES (?, ?, ?) "
            "ON CONFLICT(ticker) DO UPDATE SET quantity = excluded.quantity, avg_cost = excluded.avg_cost",
            (order.ticker, str(new_qty), str(avg_cost)),
        )
        conn.execute("UPDATE portfolio SET cash_cents = cash_cents - ? WHERE id = 1", (to_cents(notional),))
    else:
        remaining = held - quantity
        if remaining > 0:
            conn.execute("UPDATE holdings SET quantity = ? WHERE ticker = ?", (str(remaining), order.ticker))
        else:
            conn.execute("DELETE FROM holdings WHERE ticker = ?", (order.ticker,))
        conn.execute("UPDATE portfolio SET cash_cents = cash_cents + ? WHERE id = 1", (to_cents(notional),))
    return price


def approve_order(
    conn: sqlite3.Connection,
    order_id: int,
    *,
    actor: Actor,
    limits: TradingLimits,
    broker: Broker,
    now: datetime | None = None,
) -> OrderView:
    """Approve and execute one order. The only code path that reaches a broker."""
    _require_owner(actor, "approve")
    moment = now or utcnow()
    stamp = moment.isoformat(timespec="seconds")
    with transaction(conn):
        if kill_switch_state(conn).engaged:
            raise TradingHalted("the kill switch is engaged; no orders can be executed")
        order = get_order(conn, order_id)
        if order.status != "PENDING_APPROVAL":
            raise ConflictError(f"order {order_id} is {order.status}, not PENDING_APPROVAL")
        price_row = conn.execute("SELECT price FROM prices WHERE ticker = ?", (order.ticker,)).fetchone()
        if price_row is None:
            raise LimitViolation(f"no price is available for {order.ticker}")
        price = Decimal(price_row["price"])
        notional = _check_limits(conn, order, price, limits, moment)
        conn.execute(
            "UPDATE orders SET status = 'APPROVED', decided_at = ?, decided_by = ?, ref_price = ?, "
            "notional_cents = ?, broker = ? WHERE id = ?",
            (stamp, actor.label, str(price), to_cents(notional), broker.name, order_id),
        )
        audit.append(
            conn,
            actor.label,
            "order.approved",
            {
                "order_id": order_id,
                "ticker": order.ticker,
                "side": order.side,
                "quantity": str(order.quantity),
                "price": str(price),
                "notional": str(notional),
                "broker": broker.name,
            },
        )

    ticket = OrderTicket(order_id, order.ticker, order.side, order.quantity, price)
    try:
        result = broker.submit(ticket)
    except Exception as exc:
        # Never leave an order stuck in APPROVED (it would keep reserving cash and daily notional).
        reason = str(exc)[:200] if isinstance(exc, BrokerError) else "unexpected broker error"
        with transaction(conn):
            conn.execute("UPDATE orders SET status = 'FAILED', failure_reason = ? WHERE id = ?", (reason, order_id))
            audit.append(conn, actor.label, "order.failed", {"order_id": order_id, "reason": reason})
        if isinstance(exc, BrokerError):
            raise
        raise BrokerError(reason) from exc

    with transaction(conn):
        if result.status == "filled":
            fill_price = _apply_fill(conn, get_order(conn, order_id), result)
            conn.execute(
                "UPDATE orders SET status = 'EXECUTED', executed_at = ?, fill_price = ?, broker_order_id = ? "
                "WHERE id = ?",
                (utcnow().isoformat(timespec="seconds"), str(fill_price), result.broker_order_id, order_id),
            )
            action = "order.executed"
        else:
            conn.execute(
                "UPDATE orders SET status = 'SUBMITTED', broker_order_id = ? WHERE id = ?",
                (result.broker_order_id, order_id),
            )
            action = "order.submitted"
        audit.append(
            conn,
            actor.label,
            action,
            {
                "order_id": order_id,
                "broker": broker.name,
                "broker_order_id": result.broker_order_id,
                "fill_price": str(result.fill_price) if result.fill_price is not None else None,
            },
        )
    return get_order(conn, order_id)


def reject_order(conn: sqlite3.Connection, order_id: int, *, actor: Actor, reason: str | None = None) -> OrderView:
    _require_owner(actor, "reject")
    with transaction(conn):
        order = get_order(conn, order_id)
        if order.status != "PENDING_APPROVAL":
            raise ConflictError(f"order {order_id} is {order.status}, not PENDING_APPROVAL")
        conn.execute(
            "UPDATE orders SET status = 'REJECTED', decided_at = ?, decided_by = ?, failure_reason = ? WHERE id = ?",
            (utcnow().isoformat(timespec="seconds"), actor.label, reason, order_id),
        )
        audit.append(conn, actor.label, "order.rejected", {"order_id": order_id, "reason": reason})
    return get_order(conn, order_id)
