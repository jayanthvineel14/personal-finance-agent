from __future__ import annotations

import sqlite3
from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from finance_agent.config import Settings
from finance_agent.errors import ConflictError, NotFoundError
from finance_agent.ledger.accounts import Account, AccountCreate, create_account
from finance_agent.ledger.categories import find_category
from finance_agent.ledger.transactions import TransactionCreate, create_manual_transaction
from finance_agent.planning.budgets import BudgetSet, budget_status, classify_state, set_budget
from finance_agent.planning.goals import GoalCreate, GoalUpdate, compute_progress, create_goal, list_goals, update_goal
from finance_agent.planning.reports import cash_flow, default_month, net_worth, spending_by_category

from .conftest import seed_portfolio


def _cat(conn: sqlite3.Connection, name: str) -> int:
    category = find_category(conn, name)
    assert category is not None
    return category.id


def _tx(
    conn: sqlite3.Connection, account: Account, day: str, amount: str, category: str | None, desc: str = "x"
) -> None:
    create_manual_transaction(
        conn,
        TransactionCreate(
            account_id=account.id,
            posted_on=date.fromisoformat(day),
            description=desc,
            amount=amount,
            category_id=_cat(conn, category) if category else None,
        ),
        cipher=None,
    )


@pytest.fixture
def october(conn: sqlite3.Connection, account: Account) -> sqlite3.Connection:
    _tx(conn, account, "2026-10-01", "3000.00", "Income")
    _tx(conn, account, "2026-10-02", "-1500.00", "Housing")
    _tx(conn, account, "2026-10-05", "-300.00", "Groceries")
    _tx(conn, account, "2026-10-12", "-120.00", "Groceries")
    _tx(conn, account, "2026-10-14", "-20.00", "Groceries")
    _tx(conn, account, "2026-10-15", "10.00", "Groceries")  # refund
    _tx(conn, account, "2026-10-09", "-180.00", "Dining")
    _tx(conn, account, "2026-10-20", "-400.00", "Transfers")
    _tx(conn, account, "2026-10-21", "-35.00", None)
    _tx(conn, account, "2026-09-30", "-999.00", "Groceries")  # other month
    _tx(conn, account, "2026-11-01", "-999.00", "Groceries")  # other month
    return conn


def test_budget_status_spent_remaining_percent_and_alerts(october: sqlite3.Connection) -> None:
    conn = october
    set_budget(conn, BudgetSet(category_id=_cat(conn, "Groceries"), month="2026-10", amount="500.00"))
    set_budget(conn, BudgetSet(category_id=_cat(conn, "Dining"), month="2026-10", amount="150.00"))
    set_budget(
        conn, BudgetSet(category_id=_cat(conn, "Transport"), month="2026-10", amount="100.00", alert_threshold_pct="50")
    )
    report = budget_status(conn, "2026-10", Decimal("80"))
    items = {i.category: i for i in report.items}

    groceries = items["Groceries"]
    assert groceries.spent == Decimal("430.00"), "refunds reduce spending; other months are excluded"
    assert groceries.remaining == Decimal("70.00")
    assert groceries.percent_used == Decimal("86.0")
    assert groceries.state == "warning"

    dining = items["Dining"]
    assert (dining.spent, dining.remaining, dining.state) == (Decimal("180.00"), Decimal("-30.00"), "over")
    assert items["Transport"].state == "ok"
    assert items["Transport"].alert_threshold_pct == Decimal("50")

    assert report.total_budget == Decimal("750.00")
    assert report.total_spent == Decimal("610.00")
    # Housing 1500 + uncategorised 35 have no budget; transfers are not spending.
    assert report.unbudgeted_spending == Decimal("1535.00")
    assert report.alerts == ["Dining is over budget by $30.00", "Groceries has used 86.0% of its $500.00 budget"]


def test_budget_upsert_and_validation(conn: sqlite3.Connection) -> None:
    groceries = _cat(conn, "Groceries")
    set_budget(conn, BudgetSet(category_id=groceries, month="2026-10", amount="100.00"))
    set_budget(conn, BudgetSet(category_id=groceries, month="2026-10", amount="200.00"))
    assert [i.budget for i in budget_status(conn, "2026-10", Decimal(80)).items] == [Decimal("200.00")]
    with pytest.raises(ValidationError):
        BudgetSet(category_id=groceries, month="2026-13", amount="1.00")
    with pytest.raises(ValidationError):
        BudgetSet(category_id=groceries, month="2026-10", amount="0")
    with pytest.raises(NotFoundError):
        set_budget(conn, BudgetSet(category_id=999, month="2026-10", amount="1.00"))


def test_budget_state_thresholds() -> None:
    assert classify_state(Decimal("79.99"), Decimal("100"), Decimal("80")) == "ok"
    assert classify_state(Decimal("80"), Decimal("100"), Decimal("80")) == "warning"
    assert classify_state(Decimal("100"), Decimal("100"), Decimal("80")) == "warning"
    assert classify_state(Decimal("100.01"), Decimal("100"), Decimal("80")) == "over"


def test_goal_monthly_needed_and_projection() -> None:
    progress = compute_progress(
        goal_id=1,
        name="Emergency fund",
        target=Decimal("15000.00"),
        saved=Decimal("8000.00"),
        target_date=date(2027, 12, 1),
        monthly_contribution=Decimal("500.00"),
        today=date(2026, 12, 5),
    )
    assert progress.remaining == Decimal("7000.00")
    assert progress.months_left == 11
    assert progress.monthly_needed == Decimal("636.37"), "rounded up so the goal is not missed by a cent"
    assert progress.projected_completion == date(2028, 2, 5)  # 14 months of 500
    assert progress.state == "behind"
    assert progress.percent_complete == Decimal("53.3")


def test_goal_states() -> None:
    def make(**kw: object) -> str:
        base: dict[str, object] = {
            "goal_id": 1,
            "name": "g",
            "target": Decimal("1000.00"),
            "saved": Decimal("0.00"),
            "target_date": None,
            "monthly_contribution": None,
            "today": date(2026, 1, 15),
        }
        base.update(kw)
        return compute_progress(**base).state  # type: ignore[arg-type]

    assert make(saved=Decimal("1000.00")) == "complete"
    assert make(saved=Decimal("1500.00")) == "complete"
    assert make() == "no_plan"
    assert make(monthly_contribution=Decimal("100.00")) == "on_track"
    assert make(monthly_contribution=Decimal("100.00"), target_date=date(2026, 6, 1)) == "behind"
    assert make(monthly_contribution=Decimal("250.00"), target_date=date(2026, 6, 1)) == "on_track"


def test_goal_due_this_month_needs_full_remaining() -> None:
    progress = compute_progress(
        goal_id=1,
        name="g",
        target=Decimal("300.00"),
        saved=Decimal("100.00"),
        target_date=date(2026, 1, 20),
        monthly_contribution=None,
        today=date(2026, 1, 15),
    )
    assert (progress.months_left, progress.monthly_needed) == (0, Decimal("200.00"))


def test_goal_crud(conn: sqlite3.Connection) -> None:
    goal_id = create_goal(conn, GoalCreate(name="Trip", target="1000.00", saved="100.00"))
    with pytest.raises(ConflictError):
        create_goal(conn, GoalCreate(name="Trip", target="5.00"))
    update_goal(conn, goal_id, GoalUpdate(saved="400.00", monthly_contribution="200.00"))
    goal = list_goals(conn, date(2026, 1, 1))[0]
    assert (goal.saved, goal.projected_completion) == (Decimal("400.00"), date(2026, 4, 1))
    with pytest.raises(NotFoundError):
        update_goal(conn, 999, GoalUpdate(saved="1.00"))


def test_spending_and_cash_flow(october: sqlite3.Connection) -> None:
    spending = spending_by_category(october, "2026-10")
    by_category = {c.category: c.spent for c in spending.categories}
    assert by_category == {
        "Housing": Decimal("1500.00"),
        "Groceries": Decimal("430.00"),
        "Dining": Decimal("180.00"),
        "Uncategorised": Decimal("35.00"),
    }
    assert spending.total_spent == Decimal("2145.00")
    assert spending.uncategorised_transactions == 1

    flow = cash_flow(october, "2026-10")
    assert flow.income == Decimal("3000.00")
    assert flow.expenses == Decimal("2145.00")
    assert flow.net == Decimal("855.00")
    assert flow.savings_rate_pct == Decimal("28.5")
    assert flow.transfers_excluded == Decimal("400.00")


def test_net_worth_includes_liabilities_and_investments(
    conn: sqlite3.Connection, account: Account, settings: Settings
) -> None:
    card = create_account(conn, AccountCreate(name="Visa", type="credit_card"), cipher=None)
    _tx(conn, card, "2026-10-05", "-250.00", "Dining")
    seed_portfolio(conn, settings, cash="1000.00", holdings=(("VTI", "10", "100.00"),), targets=(("VTI", "100"),))
    worth = net_worth(conn, settings.limits)
    assert worth.assets == Decimal("100.00")  # chequing opening balance
    assert worth.liabilities == Decimal("250.00")
    assert worth.investments == Decimal("2000.00")
    assert worth.net_worth == Decimal("1850.00")


def test_default_month_uses_latest_transactions(conn: sqlite3.Connection, account: Account) -> None:
    assert default_month(conn, date(2026, 12, 5)) == "2026-12"
    _tx(conn, account, "2026-10-03", "-1.00", None)
    assert default_month(conn, date(2026, 12, 5)) == "2026-10"
