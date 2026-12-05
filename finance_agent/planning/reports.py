"""Spending, monthly cash flow and net worth."""

from __future__ import annotations

import sqlite3
from datetime import date
from decimal import Decimal

from pydantic import BaseModel

from finance_agent.common import month_bounds, month_of
from finance_agent.config import TradingLimits
from finance_agent.investing.portfolio import load_state, value_portfolio
from finance_agent.ledger.accounts import list_accounts
from finance_agent.money import from_cents, percent


class CategorySpend(BaseModel):
    category: str
    spent: Decimal
    transactions: int


class SpendingReport(BaseModel):
    month: str
    total_spent: Decimal
    categories: list[CategorySpend]
    uncategorised_transactions: int


class CashFlow(BaseModel):
    month: str
    income: Decimal
    expenses: Decimal
    net: Decimal
    savings_rate_pct: Decimal | None
    transfers_excluded: Decimal


class AccountBalance(BaseModel):
    name: str
    type: str
    balance: Decimal


class NetWorth(BaseModel):
    assets: Decimal
    liabilities: Decimal
    investments: Decimal
    net_worth: Decimal
    accounts: list[AccountBalance]
    unpriced_holdings: list[str]


def default_month(conn: sqlite3.Connection, today: date) -> str:
    """The latest month that has transactions, else the current month."""
    row = conn.execute("SELECT MAX(posted_on) AS latest FROM transactions").fetchone()
    return str(row["latest"])[:7] if row and row["latest"] else month_of(today)


def spending_by_category(conn: sqlite3.Connection, month: str) -> SpendingReport:
    """Expense outflows net of refunds, grouped by category. Transfers and income are excluded."""
    start, end = month_bounds(month)
    rows = conn.execute(
        """
        SELECT COALESCE(c.name, 'Uncategorised') AS category, -SUM(t.amount_cents) AS spent, COUNT(*) AS n
        FROM transactions t LEFT JOIN categories c ON c.id = t.category_id
        WHERE t.posted_on >= ? AND t.posted_on < ?
          AND (c.kind = 'expense' OR (c.kind IS NULL AND t.amount_cents < 0))
        GROUP BY category
        HAVING spent > 0
        ORDER BY spent DESC
        """,
        (start, end),
    ).fetchall()
    uncategorised = conn.execute(
        "SELECT COUNT(*) AS n FROM transactions WHERE category_id IS NULL AND posted_on >= ? AND posted_on < ?",
        (start, end),
    ).fetchone()
    categories = [
        CategorySpend(category=str(r["category"]), spent=from_cents(int(r["spent"])), transactions=int(r["n"]))
        for r in rows
    ]
    return SpendingReport(
        month=month,
        total_spent=sum((c.spent for c in categories), Decimal("0.00")),
        categories=categories,
        uncategorised_transactions=int(uncategorised["n"]),
    )


def cash_flow(conn: sqlite3.Connection, month: str) -> CashFlow:
    start, end = month_bounds(month)
    row = conn.execute(
        """
        SELECT
          COALESCE(SUM(CASE WHEN c.kind = 'income' OR (c.kind IS NULL AND t.amount_cents > 0)
                            THEN t.amount_cents END), 0) AS income,
          COALESCE(SUM(CASE WHEN c.kind = 'expense' OR (c.kind IS NULL AND t.amount_cents < 0)
                            THEN t.amount_cents END), 0) AS expenses,
          COALESCE(SUM(CASE WHEN c.kind = 'transfer' THEN ABS(t.amount_cents) END), 0) AS transfers
        FROM transactions t LEFT JOIN categories c ON c.id = t.category_id
        WHERE t.posted_on >= ? AND t.posted_on < ?
        """,
        (start, end),
    ).fetchone()
    income = from_cents(int(row["income"]))
    expenses = -from_cents(int(row["expenses"]))
    net = income - expenses
    return CashFlow(
        month=month,
        income=income,
        expenses=expenses,
        net=net,
        savings_rate_pct=percent(net, income) if income > 0 else None,
        transfers_excluded=from_cents(int(row["transfers"])),
    )


def net_worth(conn: sqlite3.Connection, limits: TradingLimits) -> NetWorth:
    accounts = list_accounts(conn)
    assets = Decimal("0.00")
    liabilities = Decimal("0.00")
    for account in accounts:
        # A credit card with a positive balance (in credit) counts as an asset.
        if account.balance >= 0:
            assets += account.balance
        else:
            liabilities += -account.balance
    portfolio = value_portfolio(load_state(conn), limits)
    investments = portfolio.total_value
    return NetWorth(
        assets=assets,
        liabilities=liabilities,
        investments=investments,
        net_worth=assets + investments - liabilities,
        accounts=[AccountBalance(name=a.name, type=a.type, balance=a.balance) for a in accounts],
        unpriced_holdings=portfolio.unpriced,
    )
