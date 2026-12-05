"""SQLite storage: connection handling, schema and explicit transactions.

Money columns are INTEGER cents. Share quantities and prices are TEXT decimals
so that fractional shares and sub-cent prices survive a round trip exactly.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 1

DEFAULT_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("Groceries", "expense"),
    ("Dining", "expense"),
    ("Transport", "expense"),
    ("Housing", "expense"),
    ("Utilities", "expense"),
    ("Subscriptions", "expense"),
    ("Shopping", "expense"),
    ("Health", "expense"),
    ("Entertainment", "expense"),
    ("Travel", "expense"),
    ("Fees", "expense"),
    ("Income", "income"),
    ("Transfers", "transfer"),
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    type TEXT NOT NULL CHECK (type IN ('chequing', 'savings', 'credit_card', 'cash', 'loan', 'other')),
    institution TEXT NOT NULL DEFAULT '',
    last4 TEXT CHECK (last4 IS NULL OR (length(last4) = 4 AND last4 NOT GLOB '*[^0-9]*')),
    opening_balance_cents INTEGER NOT NULL DEFAULT 0,
    notes_enc TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    kind TEXT NOT NULL CHECK (kind IN ('expense', 'income', 'transfer'))
);

CREATE TABLE IF NOT EXISTS import_batches (
    id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(id),
    filename TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    rows_total INTEGER NOT NULL,
    rows_inserted INTEGER NOT NULL,
    rows_duplicate INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(id),
    posted_on TEXT NOT NULL,
    description TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    category_id INTEGER REFERENCES categories(id),
    category_source TEXT CHECK (category_source IN ('rule', 'llm', 'offline', 'manual')),
    confidence TEXT,
    review_status TEXT NOT NULL DEFAULT 'none' CHECK (review_status IN ('none', 'pending', 'resolved')),
    suggested_category_id INTEGER REFERENCES categories(id),
    review_reason TEXT,
    notes_enc TEXT,
    dedupe_hash TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL CHECK (source IN ('csv', 'manual')),
    import_batch_id INTEGER REFERENCES import_batches(id),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_transactions_posted_on ON transactions(posted_on);
CREATE INDEX IF NOT EXISTS ix_transactions_account ON transactions(account_id, posted_on);
CREATE INDEX IF NOT EXISTS ix_transactions_category ON transactions(category_id, posted_on);
CREATE INDEX IF NOT EXISTS ix_transactions_review ON transactions(review_status);

CREATE TABLE IF NOT EXISTS category_rules (
    id INTEGER PRIMARY KEY,
    pattern TEXT NOT NULL,
    match_type TEXT NOT NULL CHECK (match_type IN ('contains', 'regex')),
    category_id INTEGER NOT NULL REFERENCES categories(id),
    priority INTEGER NOT NULL DEFAULT 100,
    created_at TEXT NOT NULL,
    UNIQUE (pattern, match_type)
);

CREATE TABLE IF NOT EXISTS budgets (
    id INTEGER PRIMARY KEY,
    category_id INTEGER NOT NULL REFERENCES categories(id),
    month TEXT NOT NULL,
    amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
    alert_threshold_pct TEXT,
    UNIQUE (category_id, month)
);

CREATE TABLE IF NOT EXISTS goals (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    target_cents INTEGER NOT NULL CHECK (target_cents > 0),
    saved_cents INTEGER NOT NULL DEFAULT 0 CHECK (saved_cents >= 0),
    target_date TEXT,
    monthly_contribution_cents INTEGER CHECK (monthly_contribution_cents IS NULL OR monthly_contribution_cents >= 0),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS portfolio (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    cash_cents INTEGER NOT NULL DEFAULT 0 CHECK (cash_cents >= 0)
);
INSERT OR IGNORE INTO portfolio (id, cash_cents) VALUES (1, 0);

CREATE TABLE IF NOT EXISTS holdings (
    ticker TEXT PRIMARY KEY,
    quantity TEXT NOT NULL,
    avg_cost TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prices (
    ticker TEXT PRIMARY KEY,
    price TEXT NOT NULL,
    as_of TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS targets (
    ticker TEXT PRIMARY KEY,
    weight_pct TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    summary_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    proposal_id INTEGER NOT NULL REFERENCES proposals(id),
    ticker TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    quantity TEXT NOT NULL,
    ref_price TEXT NOT NULL,
    notional_cents INTEGER NOT NULL CHECK (notional_cents > 0),
    status TEXT NOT NULL CHECK (status IN (
        'PENDING_APPROVAL', 'APPROVED', 'SUBMITTED', 'EXECUTED', 'REJECTED', 'SUPERSEDED', 'FAILED'
    )),
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    decided_at TEXT,
    decided_by TEXT,
    executed_at TEXT,
    fill_price TEXT,
    broker TEXT,
    broker_order_id TEXT,
    failure_reason TEXT
);
CREATE INDEX IF NOT EXISTS ix_orders_status ON orders(status);

CREATE TABLE IF NOT EXISTS app_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    seq INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    details_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only');
END;
CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only');
END;
"""


def utcnow() -> datetime:
    return datetime.now(UTC)


def iso_now() -> str:
    return utcnow().isoformat(timespec="seconds")


def connect(path: Path | str) -> sqlite3.Connection:
    """Open a connection in autocommit mode; writes go through ``transaction``."""
    conn = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create tables if needed and seed the default categories. Safe to re-run."""
    if conn.execute("PRAGMA database_list").fetchone()["file"]:
        conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    with transaction(conn):
        conn.executemany("INSERT OR IGNORE INTO categories (name, kind) VALUES (?, ?)", DEFAULT_CATEGORIES)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION:d}")


def open_db(path: Path | str) -> sqlite3.Connection:
    """Connect and make sure the schema exists. Creates the parent folder."""
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(db_path)
    init_db(conn)
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """``BEGIN IMMEDIATE`` ... ``COMMIT``; nested calls join the outer transaction."""
    if conn.in_transaction:
        yield conn
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def get_state(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM app_state WHERE key = ?", (key,)).fetchone()
    return None if row is None else str(row["value"])


def set_state(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO app_state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
