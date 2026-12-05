"""Spending categories."""

from __future__ import annotations

import sqlite3
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from finance_agent.db import transaction
from finance_agent.errors import ConflictError, NotFoundError

CategoryKind = Literal["expense", "income", "transfer"]


class CategoryCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=60, pattern=r"^[\w &/().,'-]+$")
    kind: CategoryKind = "expense"


class Category(BaseModel):
    id: int
    name: str
    kind: CategoryKind


def list_categories(conn: sqlite3.Connection) -> list[Category]:
    rows = conn.execute("SELECT id, name, kind FROM categories ORDER BY name").fetchall()
    return [Category(id=int(r["id"]), name=str(r["name"]), kind=r["kind"]) for r in rows]


def get_category(conn: sqlite3.Connection, category_id: int) -> Category:
    row = conn.execute("SELECT id, name, kind FROM categories WHERE id = ?", (category_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"category {category_id} not found")
    return Category(id=int(row["id"]), name=str(row["name"]), kind=row["kind"])


def find_category(conn: sqlite3.Connection, name: str) -> Category | None:
    row = conn.execute(
        "SELECT id, name, kind FROM categories WHERE name = ? COLLATE NOCASE", (name.strip(),)
    ).fetchone()
    return None if row is None else Category(id=int(row["id"]), name=str(row["name"]), kind=row["kind"])


def create_category(conn: sqlite3.Connection, data: CategoryCreate) -> Category:
    with transaction(conn):
        if find_category(conn, data.name) is not None:
            raise ConflictError(f"category {data.name!r} already exists")
        cur = conn.execute("INSERT INTO categories (name, kind) VALUES (?, ?)", (data.name, data.kind))
    return get_category(conn, int(cur.lastrowid or 0))
