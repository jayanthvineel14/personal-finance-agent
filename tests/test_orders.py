from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from finance_agent import audit
from finance_agent.common import Actor
from finance_agent.config import ALPACA_LIVE_URL, ALPACA_PAPER_URL, Settings
from finance_agent.errors import (
    BrokerError,
    ConfigError,
    ConflictError,
    LimitViolation,
    PermissionDenied,
    TradingHalted,
)
from finance_agent.investing.brokers import AlpacaBroker, OrderTicket, PaperBroker, build_broker
from finance_agent.investing.orders import (
    KillSwitchUpdate,
    OrderView,
    approve_order,
    get_order,
    kill_switch_state,
    list_orders,
    reject_order,
    set_kill_switch,
)
from finance_agent.investing.portfolio import load_state
from finance_agent.investing.rebalance import propose_rebalance

from .conftest import make_settings, seed_portfolio


@pytest.fixture
def proposal(conn: sqlite3.Connection, settings: Settings) -> list[int]:
    seed_portfolio(conn, settings)
    view = propose_rebalance(conn, settings.limits, Actor.owner())
    return [o.id for o in view.orders]


def _approve(conn: sqlite3.Connection, settings: Settings, order_id: int, actor: Actor | None = None) -> OrderView:
    return approve_order(conn, order_id, actor=actor or Actor.owner(), limits=settings.limits, broker=PaperBroker())


def test_owner_approval_executes_on_paper_broker_and_updates_positions(
    conn: sqlite3.Connection, settings: Settings, proposal: list[int]
) -> None:
    sell_id, buy_vxus_id, buy_bnd_id = proposal
    executed = _approve(conn, settings, sell_id)
    assert (executed.status, executed.broker, executed.fill_price) == ("EXECUTED", "paper", Decimal("250.00"))
    state = load_state(conn)
    assert state.holdings["VTI"].quantity == Decimal(32)
    assert state.cash == Decimal("5000.00")

    _approve(conn, settings, buy_vxus_id)
    _approve(conn, settings, buy_bnd_id)
    state = load_state(conn)
    assert state.holdings["VXUS"].quantity == Decimal(63)
    assert state.holdings["BND"].quantity == Decimal(34)
    assert state.cash == Decimal("5000.00") - Decimal("1980.00") - Decimal("1008.00")
    # Average cost blends the old position and the new fill.
    assert state.holdings["VXUS"].avg_cost == Decimal("60.0000")

    actions = [e.action for e in reversed(audit.recent(conn))]
    assert actions.count("order.approved") == 3
    assert actions.count("order.executed") == 3
    assert audit.verify_chain(conn).ok


def test_agent_and_system_actors_cannot_approve_or_reject(
    conn: sqlite3.Connection, settings: Settings, proposal: list[int]
) -> None:
    for actor in (Actor.agent("chat"), Actor.agent("mcp"), Actor.system("cli")):
        with pytest.raises(PermissionDenied):
            _approve(conn, settings, proposal[0], actor)
        with pytest.raises(PermissionDenied):
            reject_order(conn, proposal[0], actor=actor)
    assert get_order(conn, proposal[0]).status == "PENDING_APPROVAL"


def test_order_cannot_be_approved_twice(conn: sqlite3.Connection, settings: Settings, proposal: list[int]) -> None:
    _approve(conn, settings, proposal[0])
    with pytest.raises(ConflictError):
        _approve(conn, settings, proposal[0])


def test_reject(conn: sqlite3.Connection, settings: Settings, proposal: list[int]) -> None:
    rejected = reject_order(conn, proposal[1], actor=Actor.owner(), reason="not now")
    assert (rejected.status, rejected.failure_reason) == ("REJECTED", "not now")
    with pytest.raises(ConflictError):
        _approve(conn, settings, proposal[1])


def test_kill_switch_blocks_execution_until_released(
    conn: sqlite3.Connection, settings: Settings, proposal: list[int]
) -> None:
    set_kill_switch(conn, KillSwitchUpdate(engaged=True, reason="market turmoil"), Actor.owner())
    with pytest.raises(TradingHalted):
        _approve(conn, settings, proposal[0])
    assert get_order(conn, proposal[0]).status == "PENDING_APPROVAL", "a halted order stays pending"
    set_kill_switch(conn, KillSwitchUpdate(engaged=False), Actor.owner())
    assert _approve(conn, settings, proposal[0]).status == "EXECUTED"
    changes = [e for e in audit.recent(conn) if e.action == "kill_switch.changed"]
    assert [c.details["engaged"] for c in reversed(changes)] == [True, False]


def test_agent_cannot_touch_the_kill_switch(conn: sqlite3.Connection) -> None:
    with pytest.raises(PermissionDenied):
        set_kill_switch(conn, KillSwitchUpdate(engaged=False), Actor.agent())
    assert kill_switch_state(conn).engaged is False


def test_limits_are_rechecked_at_execution(conn: sqlite3.Connection, settings: Settings, proposal: list[int]) -> None:
    _, buy_vxus_id, _ = proposal
    # Buying before the sell has freed cash would breach the cash buffer only with less cash.
    conn.execute("UPDATE portfolio SET cash_cents = 200000 WHERE id = 1")
    with pytest.raises(LimitViolation, match="MIN_CASH_BUFFER"):
        _approve(conn, settings, buy_vxus_id)
    # A price jump pushes the same order over the per-order limit.
    conn.execute("UPDATE portfolio SET cash_cents = 900000 WHERE id = 1")
    conn.execute("UPDATE prices SET price = '70.00' WHERE ticker = 'VXUS'")
    with pytest.raises(LimitViolation, match="MAX_ORDER_NOTIONAL"):
        _approve(conn, settings, buy_vxus_id)
    # A ticker removed from the allow-list after the proposal cannot be traded.
    narrowed = replace(settings.limits, allowed_tickers=frozenset({"BND"}))
    with pytest.raises(LimitViolation, match="ALLOWED_TICKERS"):
        approve_order(conn, buy_vxus_id, actor=Actor.owner(), limits=narrowed, broker=PaperBroker())
    assert get_order(conn, buy_vxus_id).status == "PENDING_APPROVAL"


def test_daily_cap_is_enforced_across_approvals(
    conn: sqlite3.Connection, settings: Settings, proposal: list[int]
) -> None:
    tight = replace(settings.limits, max_daily_notional=Decimal("3000.00"), max_order_notional=Decimal("2000.00"))
    approve_order(conn, proposal[0], actor=Actor.owner(), limits=tight, broker=PaperBroker())
    with pytest.raises(LimitViolation, match="MAX_DAILY_NOTIONAL"):
        approve_order(conn, proposal[1], actor=Actor.owner(), limits=tight, broker=PaperBroker())


def test_selling_more_than_held_is_refused(conn: sqlite3.Connection, settings: Settings, proposal: list[int]) -> None:
    conn.execute("UPDATE holdings SET quantity = '2' WHERE ticker = 'VTI'")
    with pytest.raises(LimitViolation, match="cannot sell"):
        _approve(conn, settings, proposal[0])


def test_broker_failure_marks_order_failed(conn: sqlite3.Connection, settings: Settings, proposal: list[int]) -> None:
    class BrokenBroker:
        name = "broken"

        def submit(self, ticket: OrderTicket) -> None:
            raise BrokerError("connection refused")

    with pytest.raises(BrokerError):
        approve_order(conn, proposal[0], actor=Actor.owner(), limits=settings.limits, broker=BrokenBroker())  # type: ignore[arg-type]
    order = get_order(conn, proposal[0])
    assert (order.status, order.failure_reason) == ("FAILED", "connection refused")
    assert load_state(conn).holdings["VTI"].quantity == Decimal(40), "no position change on failure"


def test_unexpected_broker_exception_does_not_leave_order_approved(
    conn: sqlite3.Connection, settings: Settings, proposal: list[int]
) -> None:
    class CrashingBroker:
        name = "crashing"

        def submit(self, ticket: OrderTicket) -> None:
            raise RuntimeError("socket exploded with api key sk-secret")

    with pytest.raises(BrokerError, match="unexpected broker error"):
        approve_order(conn, proposal[0], actor=Actor.owner(), limits=settings.limits, broker=CrashingBroker())  # type: ignore[arg-type]
    order = get_order(conn, proposal[0])
    assert order.status == "FAILED"
    assert order.failure_reason == "unexpected broker error"


def test_live_trading_is_disabled_by_default(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    assert settings.live_trading is False
    assert settings.broker == "paper"
    assert isinstance(build_broker(settings), PaperBroker)
    alpaca = make_settings(tmp_path, BROKER="alpaca", ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY="s")
    assert alpaca.alpaca_base_url == ALPACA_PAPER_URL
    broker = build_broker(alpaca)
    assert isinstance(broker, AlpacaBroker)
    assert broker.base_url == ALPACA_PAPER_URL


def test_live_endpoint_requires_live_trading_flag(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="LIVE_TRADING"):
        make_settings(tmp_path, ALPACA_BASE_URL=ALPACA_LIVE_URL)
    with pytest.raises(ConfigError, match="LIVE_TRADING"):
        AlpacaBroker(key_id="k", secret_key="s", base_url=ALPACA_LIVE_URL)
    with pytest.raises(ConfigError):
        AlpacaBroker(key_id="k", secret_key="s", base_url="http://paper-api.alpaca.markets")
    live = make_settings(
        tmp_path, LIVE_TRADING="true", BROKER="alpaca", ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY="s"
    )
    assert live.alpaca_base_url == ALPACA_LIVE_URL


def test_live_trading_still_needs_owner_approval(conn: sqlite3.Connection, tmp_path: Path) -> None:
    live = make_settings(
        tmp_path, LIVE_TRADING="true", BROKER="alpaca", ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY="s"
    )
    seed_portfolio(conn, live)
    order_id = propose_rebalance(conn, live.limits, Actor.agent()).orders[0].id
    with pytest.raises(PermissionDenied):
        approve_order(conn, order_id, actor=Actor.agent(), limits=live.limits, broker=build_broker(live))


def test_alpaca_adapter_sends_market_order_to_paper_endpoint(
    conn: sqlite3.Connection, settings: Settings, proposal: list[int]
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": "alpaca-123", "status": "accepted"})

    broker = AlpacaBroker(
        key_id="key", secret_key="secret", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    order = approve_order(conn, proposal[0], actor=Actor.owner(), limits=settings.limits, broker=broker)
    assert (order.status, order.broker_order_id) == ("SUBMITTED", "alpaca-123")
    request = seen[0]
    assert str(request.url) == f"{ALPACA_PAPER_URL}/v2/orders"
    assert request.headers["APCA-API-KEY-ID"] == "key"
    assert json.loads(request.content) == {
        "symbol": "VTI",
        "qty": "8",
        "side": "sell",
        "type": "market",
        "time_in_force": "day",
        "client_order_id": f"pfa-{proposal[0]}",
    }
    assert [o.status for o in list_orders(conn, "SUBMITTED")] == ["SUBMITTED"]


def test_alpaca_http_error_becomes_broker_error() -> None:
    broker = AlpacaBroker(
        key_id="k",
        secret_key="s",
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(403, json={"message": "no"}))),
    )
    with pytest.raises(BrokerError, match="403"):
        broker.submit(OrderTicket(1, "VTI", "buy", Decimal(1), Decimal(100)))
