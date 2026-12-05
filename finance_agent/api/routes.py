"""JSON API. Every route here requires the owner's bearer token."""

from __future__ import annotations

import sqlite3
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response
from pydantic import BaseModel, ConfigDict, Field

from finance_agent import audit
from finance_agent.agent.chat import AgentReply, ChatRequest
from finance_agent.api.deps import Services, get_conn, get_services
from finance_agent.api.security import require_owner
from finance_agent.categorization.rules import Rule, RuleCreate, create_rule, delete_rule, list_rules
from finance_agent.categorization.service import ReviewDecision, categorise_transactions, resolve_review
from finance_agent.common import MONTH_PATTERN, Actor
from finance_agent.investing.orders import (
    KillSwitchState,
    KillSwitchUpdate,
    OrderStatus,
    OrderView,
    RejectRequest,
    approve_order,
    kill_switch_state,
    list_orders,
    reject_order,
    set_kill_switch,
)
from finance_agent.investing.portfolio import (
    PortfolioSnapshot,
    PortfolioView,
    PricesUpdate,
    TargetsUpdate,
    load_state,
    replace_holdings,
    set_targets,
    update_prices,
    value_portfolio,
)
from finance_agent.investing.rebalance import ProposalView, propose_rebalance
from finance_agent.ledger.accounts import Account, AccountCreate, create_account, list_accounts
from finance_agent.ledger.categories import Category, CategoryCreate, create_category, list_categories
from finance_agent.ledger.importer import MAX_IMPORT_BYTES, ColumnMapping, ImportResult, import_csv
from finance_agent.ledger.transactions import (
    ReviewItem,
    Transaction,
    TransactionCreate,
    TransactionDetail,
    create_manual_transaction,
    get_transaction,
    list_transactions,
    review_queue,
)
from finance_agent.planning.budgets import BudgetReport, BudgetSet, budget_status, set_budget
from finance_agent.planning.goals import (
    GoalCreate,
    GoalProgress,
    GoalUpdate,
    create_goal,
    list_goals,
    update_goal,
)
from finance_agent.planning.reports import (
    CashFlow,
    NetWorth,
    SpendingReport,
    cash_flow,
    default_month,
    net_worth,
    spending_by_category,
)

Conn = Annotated[sqlite3.Connection, Depends(get_conn)]
Svc = Annotated[Services, Depends(get_services)]
Owner = Annotated[Actor, Depends(require_owner)]
MonthQuery = Annotated[str | None, Query(pattern=MONTH_PATTERN)]

router = APIRouter(prefix="/api", dependencies=[Depends(require_owner)])


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account_id: int = Field(gt=0)
    filename: str = Field(default="statement.csv", min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=MAX_IMPORT_BYTES)
    mapping: ColumnMapping = Field(default_factory=ColumnMapping)


class AuditStatus(BaseModel):
    ok: bool
    entries: int
    head_hash: str
    error: str | None


class Dashboard(BaseModel):
    month: str
    agent_mode: str
    broker: str
    live_trading: bool
    kill_switch: KillSwitchState
    budgets: BudgetReport
    cash_flow: CashFlow
    goals: list[GoalProgress]
    net_worth: NetWorth
    review_queue: list[ReviewItem]
    categories: list[Category]
    pending_orders: list[OrderView]


def _month(conn: sqlite3.Connection, month: str | None) -> str:
    return month or default_month(conn, date.today())


# Accounts, categories and rules -------------------------------------------------------------


@router.get("/accounts")
def get_accounts(conn: Conn) -> list[Account]:
    return list_accounts(conn)


@router.post("/accounts", status_code=201)
def post_account(body: AccountCreate, conn: Conn, svc: Svc) -> Account:
    return create_account(conn, body, svc.cipher)


@router.get("/categories")
def get_categories(conn: Conn) -> list[Category]:
    return list_categories(conn)


@router.post("/categories", status_code=201)
def post_category(body: CategoryCreate, conn: Conn) -> Category:
    return create_category(conn, body)


@router.get("/rules")
def get_rules(conn: Conn) -> list[Rule]:
    return list_rules(conn)


@router.post("/rules", status_code=201)
def post_rule(body: RuleCreate, conn: Conn) -> Rule:
    return create_rule(conn, body)


@router.delete("/rules/{rule_id}", status_code=204)
def remove_rule(rule_id: int, conn: Conn) -> Response:
    delete_rule(conn, rule_id)
    return Response(status_code=204)


# Transactions, imports and the review queue ---------------------------------------------------


@router.get("/transactions")
def get_transactions(
    conn: Conn,
    month: MonthQuery = None,
    account_id: Annotated[int | None, Query(gt=0)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Transaction]:
    return list_transactions(conn, month=month, account_id=account_id, limit=limit, offset=offset)


@router.post("/transactions", status_code=201)
def post_transaction(body: TransactionCreate, conn: Conn, svc: Svc, actor: Owner) -> TransactionDetail:
    tx_id = create_manual_transaction(conn, body, svc.cipher)
    if body.category_id is None:
        categorise_transactions(conn, [tx_id], svc.classifier, svc.settings.confidence_threshold, actor)
    return get_transaction(conn, tx_id, svc.cipher)


@router.get("/transactions/{tx_id}")
def get_one_transaction(tx_id: int, conn: Conn, svc: Svc) -> TransactionDetail:
    return get_transaction(conn, tx_id, svc.cipher)


@router.post("/imports", status_code=201)
def post_import(body: ImportRequest, conn: Conn, svc: Svc, actor: Owner) -> ImportResult:
    return import_csv(
        conn,
        account_id=body.account_id,
        content=body.content,
        mapping=body.mapping,
        filename=body.filename,
        classifier=svc.classifier,
        threshold=svc.settings.confidence_threshold,
        actor=actor,
    )


@router.get("/review-queue")
def get_review_queue(conn: Conn) -> list[ReviewItem]:
    return review_queue(conn)


@router.post("/transactions/{tx_id}/category")
def post_category_decision(tx_id: int, body: ReviewDecision, conn: Conn, svc: Svc, actor: Owner) -> TransactionDetail:
    resolve_review(conn, tx_id, body, actor)
    return get_transaction(conn, tx_id, svc.cipher)


# Budgets, goals and reports ------------------------------------------------------------------


@router.put("/budgets")
def put_budget(body: BudgetSet, conn: Conn, svc: Svc) -> BudgetReport:
    set_budget(conn, body)
    return budget_status(conn, body.month, svc.settings.budget_alert_pct)


@router.get("/budgets/status")
def get_budget_status(conn: Conn, svc: Svc, month: MonthQuery = None) -> BudgetReport:
    return budget_status(conn, _month(conn, month), svc.settings.budget_alert_pct)


@router.get("/goals")
def get_goals(conn: Conn) -> list[GoalProgress]:
    return list_goals(conn, date.today())


@router.post("/goals", status_code=201)
def post_goal(body: GoalCreate, conn: Conn) -> GoalProgress:
    goal_id = create_goal(conn, body)
    return next(g for g in list_goals(conn, date.today()) if g.id == goal_id)


@router.patch("/goals/{goal_id}")
def patch_goal(goal_id: int, body: GoalUpdate, conn: Conn) -> GoalProgress:
    update_goal(conn, goal_id, body)
    return next(g for g in list_goals(conn, date.today()) if g.id == goal_id)


@router.get("/reports/spending")
def get_spending(conn: Conn, month: MonthQuery = None) -> SpendingReport:
    return spending_by_category(conn, _month(conn, month))


@router.get("/reports/cash-flow")
def get_cash_flow(conn: Conn, month: MonthQuery = None) -> CashFlow:
    return cash_flow(conn, _month(conn, month))


@router.get("/reports/net-worth")
def get_net_worth(conn: Conn, svc: Svc) -> NetWorth:
    return net_worth(conn, svc.settings.limits)


# Investing ---------------------------------------------------------------------------------------


@router.get("/portfolio")
def get_portfolio(conn: Conn, svc: Svc) -> PortfolioView:
    return value_portfolio(load_state(conn), svc.settings.limits)


@router.put("/portfolio/holdings")
def put_holdings(body: PortfolioSnapshot, conn: Conn, svc: Svc, actor: Owner) -> PortfolioView:
    replace_holdings(conn, body, actor)
    return value_portfolio(load_state(conn), svc.settings.limits)


@router.post("/portfolio/prices")
def post_prices(body: PricesUpdate, conn: Conn, svc: Svc, actor: Owner) -> PortfolioView:
    update_prices(conn, body, actor)
    return value_portfolio(load_state(conn), svc.settings.limits)


@router.put("/portfolio/targets")
def put_targets(body: TargetsUpdate, conn: Conn, svc: Svc, actor: Owner) -> PortfolioView:
    set_targets(conn, body, svc.settings.limits, actor)
    return value_portfolio(load_state(conn), svc.settings.limits)


@router.post("/proposals", status_code=201)
def post_proposal(conn: Conn, svc: Svc, actor: Owner) -> ProposalView:
    return propose_rebalance(conn, svc.settings.limits, actor)


@router.get("/orders")
def get_orders(conn: Conn, status: OrderStatus | None = None) -> list[OrderView]:
    return list_orders(conn, status)


@router.post("/orders/{order_id}/approve")
def post_approve(order_id: int, conn: Conn, svc: Svc, actor: Owner) -> OrderView:
    return approve_order(conn, order_id, actor=actor, limits=svc.settings.limits, broker=svc.broker)


@router.post("/orders/{order_id}/reject")
def post_reject(order_id: int, conn: Conn, actor: Owner, body: RejectRequest | None = None) -> OrderView:
    return reject_order(conn, order_id, actor=actor, reason=body.reason if body else None)


@router.get("/kill-switch")
def get_kill_switch(conn: Conn) -> KillSwitchState:
    return kill_switch_state(conn)


@router.post("/kill-switch")
def post_kill_switch(body: KillSwitchUpdate, conn: Conn, actor: Owner) -> KillSwitchState:
    return set_kill_switch(conn, body, actor)


# Agent, audit and dashboard ----------------------------------------------------------------------


@router.post("/agent/chat")
def post_chat(body: ChatRequest, conn: Conn, svc: Svc) -> AgentReply:
    return svc.agent.ask(conn, body.message)


@router.get("/audit/verify")
def get_audit_verify(conn: Conn) -> AuditStatus:
    report = audit.verify_chain(conn)
    return AuditStatus(ok=report.ok, entries=report.entries, head_hash=report.head_hash, error=report.error)


@router.get("/dashboard")
def get_dashboard(conn: Conn, svc: Svc, month: MonthQuery = None) -> Dashboard:
    selected = _month(conn, month)
    return Dashboard(
        month=selected,
        agent_mode=svc.agent.mode,
        broker=svc.broker.name,
        live_trading=svc.settings.live_trading,
        kill_switch=kill_switch_state(conn),
        budgets=budget_status(conn, selected, svc.settings.budget_alert_pct),
        cash_flow=cash_flow(conn, selected),
        goals=list_goals(conn, date.today()),
        net_worth=net_worth(conn, svc.settings.limits),
        review_queue=review_queue(conn, limit=50),
        categories=list_categories(conn),
        pending_orders=list_orders(conn, "PENDING_APPROVAL"),
    )
