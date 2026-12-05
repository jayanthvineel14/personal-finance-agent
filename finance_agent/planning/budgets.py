"""Monthly budgets per category, with status and alerts."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from finance_agent.common import Month, month_bounds
from finance_agent.db import transaction
from finance_agent.errors import NotFoundError
from finance_agent.money import PositiveMoney, fmt_money, from_cents, percent, to_cents

BudgetState = Literal["ok", "warning", "over"]


class BudgetSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category_id: int = Field(gt=0)
    month: Month
    amount: PositiveMoney
    alert_threshold_pct: Decimal | None = Field(default=None, ge=1, le=1000, decimal_places=1)


class BudgetStatus(BaseModel):
    budget_id: int
    category_id: int
    category: str
    month: str
    budget: Decimal
    spent: Decimal
    remaining: Decimal
    percent_used: Decimal | None
    alert_threshold_pct: Decimal
    state: BudgetState


class BudgetReport(BaseModel):
    month: str
    items: list[BudgetStatus]
    total_budget: Decimal
    total_spent: Decimal
    unbudgeted_spending: Decimal
    alerts: list[str]


def set_budget(conn: sqlite3.Connection, data: BudgetSet) -> None:
    with transaction(conn):
        if not conn.execute("SELECT 1 FROM categories WHERE id = ?", (data.category_id,)).fetchone():
            raise NotFoundError(f"category {data.category_id} not found")
        conn.execute(
            "INSERT INTO budgets (category_id, month, amount_cents, alert_threshold_pct) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(category_id, month) DO UPDATE SET amount_cents = excluded.amount_cents, "
            "alert_threshold_pct = excluded.alert_threshold_pct",
            (
                data.category_id,
                data.month,
                to_cents(data.amount),
                str(data.alert_threshold_pct) if data.alert_threshold_pct is not None else None,
            ),
        )


def classify_state(spent: Decimal, budget: Decimal, threshold_pct: Decimal) -> BudgetState:
    if spent > budget:
        return "over"
    # Compare the exact ratio; the rounded percentage is for display only.
    if spent * 100 >= threshold_pct * budget:
        return "warning"
    return "ok"


def budget_status(conn: sqlite3.Connection, month: str, default_alert_pct: Decimal) -> BudgetReport:
    start, end = month_bounds(month)
    rows = conn.execute(
        """
        SELECT b.id, b.category_id, c.name, b.amount_cents, b.alert_threshold_pct,
               COALESCE((SELECT -SUM(t.amount_cents) FROM transactions t
                         WHERE t.category_id = b.category_id AND t.posted_on >= ? AND t.posted_on < ?), 0) AS spent
        FROM budgets b JOIN categories c ON c.id = b.category_id
        WHERE b.month = ?
        ORDER BY c.name
        """,
        (start, end, month),
    ).fetchall()
    items: list[BudgetStatus] = []
    alerts: list[str] = []
    for row in rows:
        budget = from_cents(int(row["amount_cents"]))
        spent = from_cents(int(row["spent"]))
        threshold = Decimal(row["alert_threshold_pct"]) if row["alert_threshold_pct"] else default_alert_pct
        state = classify_state(spent, budget, threshold)
        used = percent(spent, budget)
        items.append(
            BudgetStatus(
                budget_id=int(row["id"]),
                category_id=int(row["category_id"]),
                category=str(row["name"]),
                month=month,
                budget=budget,
                spent=spent,
                remaining=budget - spent,
                percent_used=used,
                alert_threshold_pct=threshold,
                state=state,
            )
        )
        if state == "over":
            alerts.append(f"{row['name']} is over budget by {fmt_money(spent - budget)}")
        elif state == "warning":
            alerts.append(f"{row['name']} has used {used}% of its {fmt_money(budget)} budget")

    unbudgeted = conn.execute(
        """
        SELECT COALESCE(-SUM(t.amount_cents), 0) AS spent
        FROM transactions t LEFT JOIN categories c ON c.id = t.category_id
        WHERE t.posted_on >= ? AND t.posted_on < ? AND t.amount_cents < 0
          AND (c.kind IS NULL OR c.kind = 'expense')
          AND (t.category_id IS NULL OR t.category_id NOT IN (SELECT category_id FROM budgets WHERE month = ?))
        """,
        (start, end, month),
    ).fetchone()
    return BudgetReport(
        month=month,
        items=items,
        total_budget=sum((i.budget for i in items), Decimal("0.00")),
        total_spent=sum((i.spent for i in items), Decimal("0.00")),
        unbudgeted_spending=from_cents(int(unbudgeted["spent"])),
        alerts=alerts,
    )
