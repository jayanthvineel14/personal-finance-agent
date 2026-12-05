"""The agent's tool allow-list.

Every tool is either read-only or propose-only. Nothing in this registry can
approve, reject or execute an order, or touch the kill switch; those functions
also refuse any actor that is not the owner. Arguments are validated against the
same Pydantic model that generates the JSON schema the model sees.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from finance_agent import audit
from finance_agent.common import Actor, ActorKind, Month
from finance_agent.config import Settings
from finance_agent.errors import FinanceError, PermissionDenied
from finance_agent.investing.orders import OrderView, list_orders
from finance_agent.investing.rebalance import propose_rebalance
from finance_agent.llm.base import ToolSpec
from finance_agent.planning.budgets import budget_status
from finance_agent.planning.goals import GoalProgress, list_goals
from finance_agent.planning.reports import default_month, net_worth, spending_by_category

MAX_TOOL_NAME_LENGTH = 64


@dataclass(frozen=True)
class ToolContext:
    conn: sqlite3.Connection
    settings: Settings
    actor: Actor
    today: date

    def __post_init__(self) -> None:
        if self.actor.kind is not ActorKind.AGENT:
            raise PermissionDenied("agent tools run only as an agent actor")


class NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MonthArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    month: Month | None = Field(
        default=None, description="Month as YYYY-MM. Defaults to the latest month that has transactions."
    )


class GoalsResult(BaseModel):
    goals: list[GoalProgress]


class PendingOrdersResult(BaseModel):
    orders: list[OrderView]
    note: str = "These orders need the owner's approval on the dashboard. The assistant cannot approve them."


def _month(ctx: ToolContext, args: MonthArgs) -> str:
    return args.month or default_month(ctx.conn, ctx.today)


def _get_spending(ctx: ToolContext, args: MonthArgs) -> BaseModel:
    return spending_by_category(ctx.conn, _month(ctx, args))


def _get_budget_status(ctx: ToolContext, args: MonthArgs) -> BaseModel:
    return budget_status(ctx.conn, _month(ctx, args), ctx.settings.budget_alert_pct)


def _get_goals(ctx: ToolContext, _: NoArgs) -> BaseModel:
    return GoalsResult(goals=list_goals(ctx.conn, ctx.today))


def _get_net_worth(ctx: ToolContext, _: NoArgs) -> BaseModel:
    return net_worth(ctx.conn, ctx.settings.limits)


def _propose_rebalance(ctx: ToolContext, _: NoArgs) -> BaseModel:
    return propose_rebalance(ctx.conn, ctx.settings.limits, ctx.actor)


def _list_pending_orders(ctx: ToolContext, _: NoArgs) -> BaseModel:
    return PendingOrdersResult(orders=list_orders(ctx.conn, "PENDING_APPROVAL"))


@dataclass(frozen=True)
class AgentTool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[ToolContext, Any], BaseModel]
    effect: Literal["read", "propose"]

    def spec(self) -> ToolSpec:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        schema.setdefault("properties", {})
        schema["additionalProperties"] = False
        return ToolSpec(self.name, self.description, schema)


AGENT_TOOLS: Mapping[str, AgentTool] = MappingProxyType(
    {
        tool.name: tool
        for tool in (
            AgentTool(
                "get_spending",
                "Spending by category for one month (expenses net of refunds; transfers excluded).",
                MonthArgs,
                _get_spending,
                "read",
            ),
            AgentTool(
                "get_budget_status",
                "Budget, amount spent, remaining and percent used per category for one month, with alerts.",
                MonthArgs,
                _get_budget_status,
                "read",
            ),
            AgentTool(
                "get_goals",
                "Savings goals with progress, monthly contribution needed and projected completion date.",
                NoArgs,
                _get_goals,
                "read",
            ),
            AgentTool(
                "get_net_worth",
                "Current net worth: account balances, liabilities and investment value.",
                NoArgs,
                _get_net_worth,
                "read",
            ),
            AgentTool(
                "propose_rebalance",
                "Compute a rebalance toward the target allocation within the trading limits and queue the "
                "orders for the owner's approval. It never executes anything. Call only when asked.",
                NoArgs,
                _propose_rebalance,
                "propose",
            ),
            AgentTool(
                "list_pending_orders",
                "Orders that are waiting for the owner's approval.",
                NoArgs,
                _list_pending_orders,
                "read",
            ),
        )
    }
)


@dataclass(frozen=True)
class ToolOutcome:
    name: str
    ok: bool
    data: dict[str, Any] | None = None
    error: str | None = None

    def as_payload(self) -> dict[str, Any]:
        return {"tool": self.name, "ok": self.ok, "data": self.data, "error": self.error}


def tool_specs() -> list[ToolSpec]:
    return [tool.spec() for tool in AGENT_TOOLS.values()]


def run_tool(ctx: ToolContext, name: str, arguments: Mapping[str, Any] | None) -> ToolOutcome:
    """Execute one tool call from the model, enforcing the allow-list and the argument schema."""
    tool = AGENT_TOOLS.get(name)
    if tool is None:
        audit.append(ctx.conn, ctx.actor.label, "agent.tool_denied", {"tool": name[:MAX_TOOL_NAME_LENGTH]})
        return ToolOutcome(name[:MAX_TOOL_NAME_LENGTH], False, error="tool is not on the allow-list")
    if arguments is None:
        return ToolOutcome(name, False, error="arguments must be a JSON object")
    try:
        args = tool.args_model.model_validate(dict(arguments))
    except ValidationError as exc:
        fields = sorted({".".join(str(p) for p in err["loc"]) or "(root)" for err in exc.errors()})
        return ToolOutcome(name, False, error=f"invalid arguments: {', '.join(fields)}")
    try:
        result = tool.handler(ctx, args)
    except FinanceError as exc:
        return ToolOutcome(name, False, error=str(exc))
    return ToolOutcome(name, True, data=result.model_dump(mode="json"))
