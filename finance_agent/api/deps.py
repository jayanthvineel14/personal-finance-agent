"""Per-process services and per-request dependencies."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass

from fastapi import Request

from finance_agent.agent.chat import FinanceAgent
from finance_agent.api.security import RateLimiter
from finance_agent.categorization.classifiers import Classifier
from finance_agent.config import Settings
from finance_agent.crypto import FieldCipher
from finance_agent.db import connect
from finance_agent.investing.brokers import Broker


@dataclass(frozen=True)
class Services:
    settings: Settings
    cipher: FieldCipher
    classifier: Classifier
    broker: Broker
    agent: FinanceAgent
    limiter: RateLimiter


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


def get_conn(request: Request) -> Iterator[sqlite3.Connection]:
    """One short-lived SQLite connection per request."""
    conn = connect(get_services(request).settings.db_path)
    try:
        yield conn
    finally:
        conn.close()
