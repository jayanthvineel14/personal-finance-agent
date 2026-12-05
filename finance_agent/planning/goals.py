"""Savings goals: required monthly contribution and projected completion date."""

from __future__ import annotations

import sqlite3
from datetime import date
from decimal import ROUND_CEILING, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from finance_agent.common import add_months, months_between
from finance_agent.db import iso_now, transaction
from finance_agent.errors import ConflictError, NotFoundError
from finance_agent.money import NonNegativeMoney, PositiveMoney, ceil_cents, from_cents, percent, to_cents

GoalState = Literal["complete", "on_track", "behind", "no_plan"]


class GoalCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=80)
    target: PositiveMoney
    saved: NonNegativeMoney = Decimal("0.00")
    target_date: date | None = None
    monthly_contribution: NonNegativeMoney | None = None


class GoalUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    saved: NonNegativeMoney | None = None
    monthly_contribution: NonNegativeMoney | None = None
    target_date: date | None = None


class GoalProgress(BaseModel):
    id: int
    name: str
    target: Decimal
    saved: Decimal
    remaining: Decimal
    percent_complete: Decimal | None
    target_date: date | None
    months_left: int | None
    monthly_needed: Decimal | None
    monthly_contribution: Decimal | None
    projected_completion: date | None
    state: GoalState


def compute_progress(
    *,
    goal_id: int,
    name: str,
    target: Decimal,
    saved: Decimal,
    target_date: date | None,
    monthly_contribution: Decimal | None,
    today: date,
) -> GoalProgress:
    remaining = max(target - saved, Decimal("0.00"))
    months_left = months_between(today, target_date) if target_date else None
    monthly_needed: Decimal | None = None
    if target_date is not None and months_left is not None:
        monthly_needed = remaining if months_left == 0 else ceil_cents(remaining / months_left)

    projected: date | None = None
    if remaining == 0:
        projected = today
    elif monthly_contribution:
        months = int((remaining / monthly_contribution).to_integral_value(rounding=ROUND_CEILING))
        projected = add_months(today, months)

    state: GoalState
    if remaining == 0:
        state = "complete"
    elif projected is None:
        state = "no_plan"
    elif target_date is None or projected <= target_date:
        state = "on_track"
    else:
        state = "behind"

    return GoalProgress(
        id=goal_id,
        name=name,
        target=target,
        saved=saved,
        remaining=remaining,
        percent_complete=percent(min(saved, target), target),
        target_date=target_date,
        months_left=months_left,
        monthly_needed=monthly_needed,
        monthly_contribution=monthly_contribution,
        projected_completion=projected,
        state=state,
    )


def create_goal(conn: sqlite3.Connection, data: GoalCreate) -> int:
    with transaction(conn):
        if conn.execute("SELECT 1 FROM goals WHERE name = ?", (data.name,)).fetchone():
            raise ConflictError(f"a goal named {data.name!r} already exists")
        cur = conn.execute(
            "INSERT INTO goals (name, target_cents, saved_cents, target_date, monthly_contribution_cents, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                data.name,
                to_cents(data.target),
                to_cents(data.saved),
                data.target_date.isoformat() if data.target_date else None,
                to_cents(data.monthly_contribution) if data.monthly_contribution is not None else None,
                iso_now(),
            ),
        )
    return int(cur.lastrowid or 0)


def update_goal(conn: sqlite3.Connection, goal_id: int, data: GoalUpdate) -> None:
    with transaction(conn):
        if not conn.execute("SELECT 1 FROM goals WHERE id = ?", (goal_id,)).fetchone():
            raise NotFoundError(f"goal {goal_id} not found")
        if data.saved is not None:
            conn.execute("UPDATE goals SET saved_cents = ? WHERE id = ?", (to_cents(data.saved), goal_id))
        if data.monthly_contribution is not None:
            conn.execute(
                "UPDATE goals SET monthly_contribution_cents = ? WHERE id = ?",
                (to_cents(data.monthly_contribution), goal_id),
            )
        if data.target_date is not None:
            conn.execute("UPDATE goals SET target_date = ? WHERE id = ?", (data.target_date.isoformat(), goal_id))


def list_goals(conn: sqlite3.Connection, today: date) -> list[GoalProgress]:
    rows = conn.execute(
        "SELECT id, name, target_cents, saved_cents, target_date, monthly_contribution_cents FROM goals ORDER BY name"
    ).fetchall()
    return [
        compute_progress(
            goal_id=int(r["id"]),
            name=str(r["name"]),
            target=from_cents(int(r["target_cents"])),
            saved=from_cents(int(r["saved_cents"])),
            target_date=date.fromisoformat(r["target_date"]) if r["target_date"] else None,
            monthly_contribution=(
                from_cents(int(r["monthly_contribution_cents"]))
                if r["monthly_contribution_cents"] is not None
                else None
            ),
            today=today,
        )
        for r in rows
    ]
