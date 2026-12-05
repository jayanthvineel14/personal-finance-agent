"""Accounts. Only the last four digits of an account number are ever stored."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from finance_agent.crypto import FieldCipher, note_context
from finance_agent.db import iso_now, transaction
from finance_agent.errors import ConfigError, ConflictError, NotFoundError
from finance_agent.money import Money, from_cents, to_cents

AccountType = Literal["chequing", "savings", "credit_card", "cash", "loan", "other"]


class AccountCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=80)
    type: AccountType
    institution: str = Field(default="", max_length=80)
    last4: str | None = Field(default=None, pattern=r"^\d{4}$")
    opening_balance: Money = Decimal("0.00")
    notes: str | None = Field(default=None, max_length=2000)


class Account(BaseModel):
    id: int
    name: str
    type: AccountType
    institution: str
    last4: str | None
    opening_balance: Decimal
    balance: Decimal
    has_notes: bool


_SELECT = """
SELECT a.id, a.name, a.type, a.institution, a.last4, a.opening_balance_cents, a.notes_enc,
       a.opening_balance_cents + COALESCE(SUM(t.amount_cents), 0) AS balance_cents
FROM accounts a LEFT JOIN transactions t ON t.account_id = a.id
"""


def _row_to_account(row: sqlite3.Row) -> Account:
    return Account(
        id=int(row["id"]),
        name=str(row["name"]),
        type=row["type"],
        institution=str(row["institution"]),
        last4=row["last4"],
        opening_balance=from_cents(int(row["opening_balance_cents"])),
        balance=from_cents(int(row["balance_cents"])),
        has_notes=row["notes_enc"] is not None,
    )


def create_account(conn: sqlite3.Connection, data: AccountCreate, cipher: FieldCipher | None) -> Account:
    if data.notes and cipher is None:
        raise ConfigError("FIELD_ENCRYPTION_KEY is required to store notes")
    with transaction(conn):
        if conn.execute("SELECT 1 FROM accounts WHERE name = ?", (data.name,)).fetchone():
            raise ConflictError(f"an account named {data.name!r} already exists")
        cur = conn.execute(
            "INSERT INTO accounts (name, type, institution, last4, opening_balance_cents, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (data.name, data.type, data.institution, data.last4, to_cents(data.opening_balance), iso_now()),
        )
        account_id = int(cur.lastrowid or 0)
        if data.notes and cipher is not None:
            conn.execute(
                "UPDATE accounts SET notes_enc = ? WHERE id = ?",
                (cipher.encrypt(data.notes, note_context("accounts", account_id)), account_id),
            )
    return get_account(conn, account_id)


def get_account(conn: sqlite3.Connection, account_id: int) -> Account:
    row = conn.execute(_SELECT + " WHERE a.id = ? GROUP BY a.id", (account_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"account {account_id} not found")
    return _row_to_account(row)


def find_account_by_name(conn: sqlite3.Connection, name: str) -> Account | None:
    row = conn.execute(_SELECT + " WHERE a.name = ? GROUP BY a.id", (name,)).fetchone()
    return None if row is None else _row_to_account(row)


def list_accounts(conn: sqlite3.Connection) -> list[Account]:
    rows = conn.execute(_SELECT + " GROUP BY a.id ORDER BY a.name").fetchall()
    return [_row_to_account(row) for row in rows]
