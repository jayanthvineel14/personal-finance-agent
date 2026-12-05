"""Transactions: listing, manual entry, encrypted notes and the review queue."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import uuid
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from finance_agent.common import month_bounds
from finance_agent.crypto import FieldCipher, note_context
from finance_agent.db import iso_now, transaction
from finance_agent.errors import ConfigError, NotFoundError, ValidationFailed
from finance_agent.money import Money, from_cents, to_cents

CategorySource = Literal["rule", "llm", "offline", "manual"]
ReviewStatus = Literal["none", "pending", "resolved"]
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalise_description(description: str) -> str:
    """Lowercase, punctuation-free form used for de-duplication and caching."""
    return _NON_ALNUM.sub(" ", description.lower()).strip()


def clean_description(description: str) -> str:
    return " ".join(description.split())


def dedupe_hash(account_id: int, posted_on: date, amount_cents: int, description: str, occurrence: int) -> str:
    """Stable identity of a statement line.

    ``occurrence`` counts identical lines inside one file (two coffees on the same
    day), so re-importing the file or an overlapping statement never duplicates
    them while still keeping both.
    """
    key = "|".join(
        [
            str(account_id),
            posted_on.isoformat(),
            str(amount_cents),
            normalise_description(description),
            str(occurrence),
        ]
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class TransactionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    account_id: int = Field(gt=0)
    posted_on: date
    description: str = Field(min_length=1, max_length=300)
    amount: Money
    category_id: int | None = Field(default=None, gt=0)
    notes: str | None = Field(default=None, max_length=2000)


class Transaction(BaseModel):
    id: int
    account_id: int
    account_name: str
    posted_on: date
    description: str
    amount: Decimal
    category_id: int | None
    category: str | None
    category_source: CategorySource | None
    confidence: Decimal | None
    review_status: ReviewStatus
    has_notes: bool


class TransactionDetail(Transaction):
    notes: str | None


class ReviewItem(BaseModel):
    id: int
    account_name: str
    posted_on: date
    description: str
    amount: Decimal
    suggested_category_id: int | None
    suggested_category: str | None
    confidence: Decimal | None
    reason: str | None


_SELECT_TX = """
SELECT t.id, t.account_id, a.name AS account_name, t.posted_on, t.description, t.amount_cents,
       t.category_id, c.name AS category_name, t.category_source, t.confidence, t.review_status, t.notes_enc
FROM transactions t
JOIN accounts a ON a.id = t.account_id
LEFT JOIN categories c ON c.id = t.category_id
WHERE (:start IS NULL OR t.posted_on >= :start)
  AND (:end IS NULL OR t.posted_on < :end)
  AND (:account_id IS NULL OR t.account_id = :account_id)
  AND (:tx_id IS NULL OR t.id = :tx_id)
ORDER BY t.posted_on DESC, t.id DESC
LIMIT :limit OFFSET :offset
"""


def _row_to_tx(row: sqlite3.Row) -> Transaction:
    return Transaction(
        id=int(row["id"]),
        account_id=int(row["account_id"]),
        account_name=str(row["account_name"]),
        posted_on=date.fromisoformat(str(row["posted_on"])),
        description=str(row["description"]),
        amount=from_cents(int(row["amount_cents"])),
        category_id=row["category_id"],
        category=row["category_name"],
        category_source=row["category_source"],
        confidence=Decimal(row["confidence"]) if row["confidence"] is not None else None,
        review_status=row["review_status"],
        has_notes=row["notes_enc"] is not None,
    )


def list_transactions(
    conn: sqlite3.Connection,
    *,
    month: str | None = None,
    account_id: int | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Transaction]:
    start, end = month_bounds(month) if month else (None, None)
    rows = conn.execute(
        _SELECT_TX,
        {
            "start": start,
            "end": end,
            "account_id": account_id,
            "tx_id": None,
            "limit": max(1, min(limit, 500)),
            "offset": max(0, offset),
        },
    ).fetchall()
    return [_row_to_tx(row) for row in rows]


def get_transaction(conn: sqlite3.Connection, tx_id: int, cipher: FieldCipher | None) -> TransactionDetail:
    row = conn.execute(
        _SELECT_TX,
        {"start": None, "end": None, "account_id": None, "tx_id": tx_id, "limit": 1, "offset": 0},
    ).fetchone()
    if row is None:
        raise NotFoundError(f"transaction {tx_id} not found")
    notes = None
    if row["notes_enc"] is not None:
        if cipher is None:
            raise ConfigError("FIELD_ENCRYPTION_KEY is required to read notes")
        notes = cipher.decrypt(str(row["notes_enc"]), note_context("transactions", tx_id))
    return TransactionDetail(**_row_to_tx(row).model_dump(), notes=notes)


def create_manual_transaction(conn: sqlite3.Connection, data: TransactionCreate, cipher: FieldCipher | None) -> int:
    """Insert a hand-entered transaction. Manual entries are never treated as duplicates."""
    if data.notes and cipher is None:
        raise ConfigError("FIELD_ENCRYPTION_KEY is required to store notes")
    if data.amount == 0:
        raise ValidationFailed("amount cannot be zero")
    with transaction(conn):
        if not conn.execute("SELECT 1 FROM accounts WHERE id = ?", (data.account_id,)).fetchone():
            raise NotFoundError(f"account {data.account_id} not found")
        if (
            data.category_id is not None
            and not conn.execute("SELECT 1 FROM categories WHERE id = ?", (data.category_id,)).fetchone()
        ):
            raise NotFoundError(f"category {data.category_id} not found")
        cur = conn.execute(
            "INSERT INTO transactions (account_id, posted_on, description, amount_cents, category_id, "
            "category_source, dedupe_hash, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'manual', ?)",
            (
                data.account_id,
                data.posted_on.isoformat(),
                clean_description(data.description),
                to_cents(data.amount),
                data.category_id,
                "manual" if data.category_id is not None else None,
                hashlib.sha256(f"manual|{uuid.uuid4()}".encode()).hexdigest(),
                iso_now(),
            ),
        )
        tx_id = int(cur.lastrowid or 0)
        if data.notes and cipher is not None:
            conn.execute(
                "UPDATE transactions SET notes_enc = ? WHERE id = ?",
                (cipher.encrypt(data.notes, note_context("transactions", tx_id)), tx_id),
            )
    return tx_id


def review_queue(conn: sqlite3.Connection, limit: int = 200) -> list[ReviewItem]:
    rows = conn.execute(
        "SELECT t.id, a.name AS account_name, t.posted_on, t.description, t.amount_cents, "
        "t.suggested_category_id, c.name AS suggested_name, t.confidence, t.review_reason "
        "FROM transactions t JOIN accounts a ON a.id = t.account_id "
        "LEFT JOIN categories c ON c.id = t.suggested_category_id "
        "WHERE t.review_status = 'pending' ORDER BY t.posted_on DESC, t.id DESC LIMIT ?",
        (max(1, min(limit, 500)),),
    ).fetchall()
    return [
        ReviewItem(
            id=int(r["id"]),
            account_name=str(r["account_name"]),
            posted_on=date.fromisoformat(str(r["posted_on"])),
            description=str(r["description"]),
            amount=from_cents(int(r["amount_cents"])),
            suggested_category_id=r["suggested_category_id"],
            suggested_category=r["suggested_name"],
            confidence=Decimal(r["confidence"]) if r["confidence"] is not None else None,
            reason=r["review_reason"],
        )
        for r in rows
    ]
