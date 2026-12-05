"""Settings loaded from environment variables (and an optional, uncommitted .env file).

Everything that is a secret or a safety limit lives here, so that one object
describes how the process is allowed to behave.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from finance_agent.errors import ConfigError
from finance_agent.money import MoneyError, to_decimal

ALPACA_PAPER_URL = "https://paper-api.alpaca.markets"
ALPACA_LIVE_URL = "https://api.alpaca.markets"
DEFAULT_ALLOWED_TICKERS = ("VTI", "VXUS", "BND", "VCN", "XBB")
MIN_TOKEN_LENGTH = 32
_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.]{0,9}$")
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}


def _bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ConfigError(f"{name} must be true or false")


def _int(env: Mapping[str, str], name: str, default: int, minimum: int, maximum: int) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}")
    return value


def _decimal(env: Mapping[str, str], name: str, default: str, minimum: Decimal, maximum: Decimal) -> Decimal:
    raw = env.get(name)
    try:
        value = to_decimal(raw if raw is not None and raw.strip() else default)
    except MoneyError as exc:
        raise ConfigError(f"{name} must be a decimal number") from exc
    if not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}")
    return value


def _str(env: Mapping[str, str], name: str, default: str | None = None) -> str | None:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def parse_tickers(raw: str) -> frozenset[str]:
    tickers = {part.strip().upper() for part in raw.split(",") if part.strip()}
    bad = sorted(t for t in tickers if not _TICKER_RE.match(t))
    if bad:
        raise ConfigError(f"invalid ticker symbols in ALLOWED_TICKERS: {', '.join(bad)}")
    return frozenset(tickers)


@dataclass(frozen=True)
class TradingLimits:
    allowed_tickers: frozenset[str]
    min_cash_buffer: Decimal
    max_order_notional: Decimal
    max_daily_notional: Decimal
    allow_fractional: bool
    drift_threshold_pct: Decimal


@dataclass(frozen=True)
class Settings:
    db_path: Path
    api_token: str | None = field(default=None, repr=False)
    encryption_key: str | None = field(default=None, repr=False)
    rate_limit_per_minute: int = 120

    llm_provider: str = "offline"
    anthropic_api_key: str | None = field(default=None, repr=False)
    anthropic_model: str = "claude-sonnet-5-5"
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_version: str = "2026-10-21"
    openai_api_key: str | None = field(default=None, repr=False)
    openai_model: str = "gpt-5.4-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    llm_timeout_seconds: int = 30
    confidence_threshold: Decimal = Decimal("0.80")
    budget_alert_pct: Decimal = Decimal("80")

    limits: TradingLimits = field(
        default_factory=lambda: TradingLimits(
            allowed_tickers=frozenset(DEFAULT_ALLOWED_TICKERS),
            min_cash_buffer=Decimal("500.00"),
            max_order_notional=Decimal("2000.00"),
            max_daily_notional=Decimal("5000.00"),
            allow_fractional=False,
            drift_threshold_pct=Decimal("5"),
        )
    )
    broker: str = "paper"
    live_trading: bool = False
    alpaca_key_id: str | None = field(default=None, repr=False)
    alpaca_secret_key: str | None = field(default=None, repr=False)
    alpaca_base_url: str = ALPACA_PAPER_URL

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        provider = (_str(env, "LLM_PROVIDER", "auto") or "auto").lower()
        if provider not in {"auto", "offline", "anthropic", "openai"}:
            raise ConfigError("LLM_PROVIDER must be one of auto, offline, anthropic, openai")
        anthropic_key = _str(env, "ANTHROPIC_API_KEY")
        openai_key = _str(env, "OPENAI_API_KEY")
        if provider == "auto":
            provider = "anthropic" if anthropic_key else "openai" if openai_key else "offline"
        if provider == "anthropic" and not anthropic_key:
            raise ConfigError("LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY")
        if provider == "openai" and not openai_key:
            raise ConfigError("LLM_PROVIDER=openai needs OPENAI_API_KEY")

        limits = TradingLimits(
            allowed_tickers=parse_tickers(_str(env, "ALLOWED_TICKERS", ",".join(DEFAULT_ALLOWED_TICKERS)) or ""),
            min_cash_buffer=_decimal(env, "MIN_CASH_BUFFER", "500.00", Decimal(0), Decimal(10**8)),
            max_order_notional=_decimal(env, "MAX_ORDER_NOTIONAL", "2000.00", Decimal(1), Decimal(10**8)),
            max_daily_notional=_decimal(env, "MAX_DAILY_NOTIONAL", "5000.00", Decimal(1), Decimal(10**8)),
            allow_fractional=_bool(env, "ALLOW_FRACTIONAL_SHARES", False),
            drift_threshold_pct=_decimal(env, "DRIFT_THRESHOLD_PCT", "5", Decimal("0.1"), Decimal(100)),
        )
        if limits.max_order_notional > limits.max_daily_notional:
            raise ConfigError("MAX_ORDER_NOTIONAL cannot exceed MAX_DAILY_NOTIONAL")

        broker = (_str(env, "BROKER", "paper") or "paper").lower()
        if broker not in {"paper", "alpaca"}:
            raise ConfigError("BROKER must be paper or alpaca")
        live = _bool(env, "LIVE_TRADING", False)
        alpaca_url = _str(env, "ALPACA_BASE_URL", ALPACA_LIVE_URL if live else ALPACA_PAPER_URL)
        assert_broker_url_allowed(alpaca_url or ALPACA_PAPER_URL, live)
        if broker == "alpaca" and not (_str(env, "ALPACA_API_KEY_ID") and _str(env, "ALPACA_API_SECRET_KEY")):
            raise ConfigError("BROKER=alpaca needs ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY")

        token = _str(env, "FINANCE_AGENT_TOKEN")
        if token is not None and len(token) < MIN_TOKEN_LENGTH:
            raise ConfigError(f"FINANCE_AGENT_TOKEN must be at least {MIN_TOKEN_LENGTH} characters")

        return cls(
            db_path=Path(_str(env, "FINANCE_AGENT_DB", "data/finance.db") or "data/finance.db"),
            api_token=token,
            encryption_key=_str(env, "FIELD_ENCRYPTION_KEY"),
            rate_limit_per_minute=_int(env, "RATE_LIMIT_PER_MINUTE", 120, 1, 100_000),
            llm_provider=provider,
            anthropic_api_key=anthropic_key,
            anthropic_model=_str(env, "ANTHROPIC_MODEL", "claude-sonnet-5-5") or "",
            anthropic_base_url=_str(env, "ANTHROPIC_BASE_URL", "https://api.anthropic.com") or "",
            anthropic_version=_str(env, "ANTHROPIC_VERSION", "2026-10-21") or "",
            openai_api_key=openai_key,
            openai_model=_str(env, "OPENAI_MODEL", "gpt-5.4-mini") or "",
            openai_base_url=_str(env, "OPENAI_BASE_URL", "https://api.openai.com/v1") or "",
            llm_timeout_seconds=_int(env, "LLM_TIMEOUT_SECONDS", 30, 1, 600),
            confidence_threshold=_decimal(env, "CATEGORISATION_CONFIDENCE_THRESHOLD", "0.80", Decimal(0), Decimal(1)),
            budget_alert_pct=_decimal(env, "BUDGET_ALERT_PCT", "80", Decimal(1), Decimal(1000)),
            limits=limits,
            broker=broker,
            live_trading=live,
            alpaca_key_id=_str(env, "ALPACA_API_KEY_ID"),
            alpaca_secret_key=_str(env, "ALPACA_API_SECRET_KEY"),
            alpaca_base_url=alpaca_url or ALPACA_PAPER_URL,
        )


def assert_broker_url_allowed(base_url: str, live_trading: bool) -> None:
    """Refuse any non-paper brokerage endpoint unless live trading is switched on."""
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ConfigError("broker base URL must be an https URL")
    if not live_trading and not parsed.hostname.startswith("paper-api."):
        raise ConfigError("broker base URL points at a live trading endpoint but LIVE_TRADING is not true")


def load_settings(env_file: str | None = ".env") -> Settings:
    """Read settings from the process environment, filling gaps from a local .env file."""
    if env_file and Path(env_file).is_file():
        load_dotenv(env_file, override=False)
    return Settings.from_env(os.environ)
