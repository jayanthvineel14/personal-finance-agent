from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from finance_agent.api.app import create_app
from finance_agent.common import Actor
from finance_agent.config import Settings
from finance_agent.crypto import FieldCipher, generate_key
from finance_agent.db import open_db
from finance_agent.investing.portfolio import (
    HoldingIn,
    PortfolioSnapshot,
    PriceIn,
    PricesUpdate,
    TargetIn,
    TargetsUpdate,
    replace_holdings,
    set_targets,
    update_prices,
)
from finance_agent.ledger.accounts import Account, AccountCreate, create_account
from finance_agent.llm.base import LLMError, LLMResponse, Message, ToolSpec

TOKEN = "test-token-0123456789abcdefghijklmnopqrstuvwxyz"
KEY = generate_key()
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def make_settings(tmp_path: Path, **overrides: str) -> Settings:
    env = {
        "FINANCE_AGENT_DB": str(tmp_path / "finance.db"),
        "FINANCE_AGENT_TOKEN": TOKEN,
        "FIELD_ENCRYPTION_KEY": KEY,
        "LLM_PROVIDER": "offline",
    }
    env.update(overrides)
    return Settings.from_env(env)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def conn(settings: Settings) -> Iterator[sqlite3.Connection]:
    connection = open_db(settings.db_path)
    yield connection
    connection.close()


@pytest.fixture
def cipher() -> FieldCipher:
    return FieldCipher.from_b64(KEY)


@pytest.fixture
def account(conn: sqlite3.Connection) -> Account:
    return create_account(
        conn,
        AccountCreate(
            name="Chequing", type="chequing", institution="Test Bank", last4="1234", opening_balance="100.00"
        ),
        cipher=None,
    )


@pytest.fixture
def owner() -> Actor:
    return Actor.owner()


def seed_portfolio(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    cash: str = "3000.00",
    holdings: Sequence[tuple[str, str, str]] = (
        ("VTI", "40", "250.00"),
        ("VXUS", "30", "60.00"),
        ("BND", "20", "72.00"),
    ),
    targets: Sequence[tuple[str, str]] = (("VTI", "50"), ("VXUS", "30"), ("BND", "20")),
) -> None:
    actor = Actor.system("test")
    replace_holdings(
        conn,
        PortfolioSnapshot(cash=cash, holdings=[HoldingIn(ticker=t, quantity=q, avg_cost=p) for t, q, p in holdings]),
        actor,
    )
    update_prices(conn, PricesUpdate(prices=[PriceIn(ticker=t, price=p) for t, _, p in holdings]), actor)
    set_targets(
        conn, TargetsUpdate(targets=[TargetIn(ticker=t, weight_pct=w) for t, w in targets]), settings.limits, actor
    )


@dataclass
class FakeProvider:
    """Scripted LLM: returns the queued responses in order and records every call."""

    responses: list[LLMResponse | Exception | Callable[[Sequence[Message]], LLMResponse]] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    name: str = "fake"
    model: str = "fake-model"

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 1024,
    ) -> LLMResponse:
        self.calls.append({"system": system, "messages": list(messages), "tools": list(tools)})
        if not self.responses:
            raise LLMError("no scripted response left")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            return response(messages)
        return response


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        test_client.headers["Authorization"] = f"Bearer {TOKEN}"
        yield test_client
