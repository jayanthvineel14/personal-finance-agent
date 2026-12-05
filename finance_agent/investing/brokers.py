"""Brokers that turn an approved order into a fill.

``PaperBroker`` simulates an immediate fill at the latest stored price.
``AlpacaBroker`` talks to Alpaca's REST API and is pinned to the paper endpoint
unless LIVE_TRADING is explicitly enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, Protocol

import httpx

from finance_agent.config import ALPACA_PAPER_URL, Settings, assert_broker_url_allowed
from finance_agent.errors import BrokerError, ConfigError


@dataclass(frozen=True)
class OrderTicket:
    order_id: int
    ticker: str
    side: Literal["buy", "sell"]
    quantity: Decimal
    price: Decimal


@dataclass(frozen=True)
class BrokerResult:
    status: Literal["filled", "submitted"]
    broker_order_id: str
    fill_price: Decimal | None = None
    filled_quantity: Decimal | None = None


class Broker(Protocol):
    name: str

    def submit(self, ticket: OrderTicket) -> BrokerResult: ...


class PaperBroker:
    name = "paper"

    def submit(self, ticket: OrderTicket) -> BrokerResult:
        return BrokerResult(
            status="filled",
            broker_order_id=f"paper-{ticket.order_id}",
            fill_price=ticket.price,
            filled_quantity=ticket.quantity,
        )


class AlpacaBroker:
    """Market orders through Alpaca's Trading API. Fills are reconciled on Alpaca's side."""

    name = "alpaca"

    def __init__(
        self,
        *,
        key_id: str,
        secret_key: str,
        base_url: str = ALPACA_PAPER_URL,
        live_trading: bool = False,
        timeout: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        assert_broker_url_allowed(base_url, live_trading)
        self.base_url = base_url.rstrip("/")
        self.live_trading = live_trading
        self._headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret_key}
        self._client = client or httpx.Client(timeout=timeout)

    def submit(self, ticket: OrderTicket) -> BrokerResult:
        body = {
            "symbol": ticket.ticker,
            "qty": str(ticket.quantity),
            "side": ticket.side,
            "type": "market",
            "time_in_force": "day",
            "client_order_id": f"pfa-{ticket.order_id}",
        }
        try:
            response = self._client.post(f"{self.base_url}/v2/orders", headers=self._headers, json=body)
        except httpx.HTTPError as exc:
            raise BrokerError(f"broker request failed: {type(exc).__name__}") from exc
        if response.status_code not in (200, 201):
            raise BrokerError(f"broker rejected the order with HTTP {response.status_code}")
        try:
            order_id = str(response.json()["id"])
        except (ValueError, KeyError, TypeError) as exc:
            raise BrokerError("broker response did not include an order id") from exc
        return BrokerResult(status="submitted", broker_order_id=order_id)


def build_broker(settings: Settings) -> Broker:
    if settings.broker == "paper":
        return PaperBroker()
    if settings.broker == "alpaca" and settings.alpaca_key_id and settings.alpaca_secret_key:
        return AlpacaBroker(
            key_id=settings.alpaca_key_id,
            secret_key=settings.alpaca_secret_key,
            base_url=settings.alpaca_base_url,
            live_trading=settings.live_trading,
        )
    raise ConfigError("broker is not configured")
