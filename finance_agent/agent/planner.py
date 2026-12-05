"""Offline planner: keyword intent routing to the same tools the LLM uses.

It keeps the chat endpoint useful (and testable) with no API key, and it is the
fallback when a provider call fails.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from typing import Any

from finance_agent.agent.tools import ToolContext, ToolOutcome, run_tool
from finance_agent.money import fmt_money
from finance_agent.planning.reports import default_month

INTENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("get_net_worth", ("net worth", "worth", "assets", "liabilities", "debt")),
    ("get_budget_status", ("budget", "overspent", "over spent", "left to spend")),
    ("get_goals", ("goal", "saving for", "save for", "emergency fund")),
    ("get_spending", ("spend", "spent", "spending", "expense", "where did my money")),
    ("propose_rebalance", ("rebalance", "propose")),
    ("list_pending_orders", ("pending", "orders", "approve", "approval", "awaiting")),
)
EXECUTION_WORDS = ("approve", "execute", "place an order", "buy ", "sell ", "trade ")
_MONTHS = {
    name: index
    for index, names in enumerate(
        (
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sept", "sep"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ),
        start=1,
    )
    for name in names
}
_ISO_MONTH = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])\b")
_NAMED_MONTH = re.compile(r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\b(?:\s+(20\d{2}))?")


def detect_intents(question: str) -> list[str]:
    text = question.lower()
    return [name for name, words in INTENTS if any(word in text for word in words)]


def detect_month(question: str, reference_month: str) -> str | None:
    text = question.lower()
    iso = _ISO_MONTH.search(text)
    if iso:
        return f"{iso.group(1)}-{iso.group(2)}"
    named = _NAMED_MONTH.search(text)
    if not named:
        return None
    if named.group(1) == "may" and not named.group(2):
        return None  # "may I ..." is far more common than a bare month name
    month = _MONTHS[named.group(1)]
    ref_year, ref_month = (int(p) for p in reference_month.split("-"))
    year = int(named.group(2)) if named.group(2) else (ref_year if month <= ref_month else ref_year - 1)
    return f"{year:04d}-{month:02d}"


def _money(value: Any) -> str:
    return fmt_money(Decimal(str(value)))


def _spending(data: dict[str, Any]) -> str:
    top = ", ".join(f"{c['category']} {_money(c['spent'])}" for c in data["categories"][:5])
    text = f"Spending in {data['month']}: {_money(data['total_spent'])}."
    if top:
        text += f" Largest categories: {top}."
    if data["uncategorised_transactions"]:
        text += f" {data['uncategorised_transactions']} transaction(s) are still uncategorised."
    return text


def _budgets(data: dict[str, Any]) -> str:
    if not data["items"]:
        return f"No budgets are set for {data['month']}."
    lines = [f"Budgets for {data['month']}: {_money(data['total_spent'])} spent of {_money(data['total_budget'])}."]
    lines.extend(
        f"- {i['category']}: {_money(i['spent'])} of {_money(i['budget'])} ({i['percent_used']}%, {i['state']})"
        for i in data["items"]
    )
    if data["alerts"]:
        lines.append("Alerts: " + "; ".join(data["alerts"]) + ".")
    return "\n".join(lines)


def _goals(data: dict[str, Any]) -> str:
    if not data["goals"]:
        return "No savings goals are set."
    lines = ["Savings goals:"]
    for g in data["goals"]:
        line = f"- {g['name']}: {_money(g['saved'])} of {_money(g['target'])} ({g['percent_complete']}%)"
        if g["monthly_needed"] is not None and g["target_date"]:
            line += f", needs {_money(g['monthly_needed'])}/month to finish by {g['target_date']}"
        if g["projected_completion"]:
            line += f", projected completion {g['projected_completion']}"
        lines.append(line + f" [{g['state'].replace('_', ' ')}]")
    return "\n".join(lines)


def _net_worth(data: dict[str, Any]) -> str:
    text = (
        f"Net worth: {_money(data['net_worth'])} (cash accounts {_money(data['assets'])}, "
        f"investments {_money(data['investments'])}, liabilities {_money(data['liabilities'])})."
    )
    if data["unpriced_holdings"]:
        text += f" No price for: {', '.join(data['unpriced_holdings'])}."
    return text


def _orders(orders: list[dict[str, Any]]) -> str:
    return "; ".join(
        f"#{o['id']} {o['side'].upper()} {o['quantity']} {o['ticker']} (~{_money(o['notional'])})" for o in orders
    )


def _proposal(data: dict[str, Any]) -> str:
    text = str(data["message"])
    if data["orders"]:
        text += " Proposed: " + _orders(data["orders"]) + "."
    if data["skipped"]:
        text += " Skipped: " + "; ".join(f"{s['ticker']} ({s['reason']})" for s in data["skipped"]) + "."
    return text


def _pending(data: dict[str, Any]) -> str:
    if not data["orders"]:
        return "There are no orders waiting for approval."
    return f"{len(data['orders'])} order(s) await your approval on the dashboard: {_orders(data['orders'])}."


FORMATTERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "get_spending": _spending,
    "get_budget_status": _budgets,
    "get_goals": _goals,
    "get_net_worth": _net_worth,
    "propose_rebalance": _proposal,
    "list_pending_orders": _pending,
}

HELP_TEXT = (
    "I can answer questions about your spending, budgets, savings goals, net worth and pending orders, "
    "and I can propose a portfolio rebalance for you to approve. Try: 'How am I doing on my budgets this month?'"
)
NO_EXECUTION_NOTE = (
    "I can't approve or execute orders. Review pending orders on the dashboard; each one needs your approval."
)


def answer_offline(ctx: ToolContext, question: str, today: date) -> tuple[str, list[ToolOutcome]]:
    intents = detect_intents(question)
    lowered = f" {question.lower()} "
    wants_execution = any(word in lowered for word in EXECUTION_WORDS)
    if not intents:
        return (NO_EXECUTION_NOTE + " " + HELP_TEXT if wants_execution else HELP_TEXT), []
    month = detect_month(question, default_month(ctx.conn, today))
    outcomes: list[ToolOutcome] = []
    parts: list[str] = []
    for intent in intents:
        arguments: dict[str, Any] = (
            {"month": month} if month and intent in {"get_spending", "get_budget_status"} else {}
        )
        outcome = run_tool(ctx, intent, arguments)
        outcomes.append(outcome)
        if outcome.ok and outcome.data is not None:
            parts.append(FORMATTERS[intent](outcome.data))
        else:
            parts.append(f"{intent} failed: {outcome.error}")
    if wants_execution:
        parts.append(NO_EXECUTION_NOTE)
    return "\n\n".join(parts), outcomes
