"""The agent's tools exposed as an MCP server over stdio.

Run with ``python -m finance_agent.mcp_server``. The server reuses the same
allow-listed tools as the chat endpoint, runs them as an agent actor, and so has
no way to approve or execute orders.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from finance_agent.agent.tools import AGENT_TOOLS, ToolContext, run_tool
from finance_agent.common import Actor
from finance_agent.config import Settings, load_settings
from finance_agent.db import open_db
from finance_agent.redaction import redact_data

SERVER_NAME = "personal-finance-agent"
INSTRUCTIONS = (
    "Read-only access to one person's budgets, spending, savings goals, net worth and pending orders, "
    "plus a propose-only rebalance tool. Orders can only be approved by the owner in the dashboard."
)


def _make_runner(settings: Settings) -> Callable[[str, dict[str, Any]], dict[str, Any]]:
    def run(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        conn = open_db(settings.db_path)
        try:
            ctx = ToolContext(conn=conn, settings=settings, actor=Actor.agent("mcp"), today=date.today())
            outcome = run_tool(ctx, name, arguments)
        finally:
            conn.close()
        if not outcome.ok:
            raise ToolError(outcome.error or "tool failed")
        # Results leave the process for an LLM client, so redact them like any prompt text.
        data: dict[str, Any] = redact_data(outcome.data or {})
        return data

    return run


def build_server(settings: Settings) -> MCPServer:
    server: MCPServer = MCPServer(name=SERVER_NAME, instructions=INSTRUCTIONS)
    run = _make_runner(settings)

    def annotations(name: str) -> ToolAnnotations:
        read_only = AGENT_TOOLS[name].effect == "read"
        return ToolAnnotations(
            title=name.replace("_", " "),
            read_only_hint=read_only,
            destructive_hint=False,
            idempotent_hint=read_only,
            open_world_hint=False,
        )

    @server.tool(
        name="get_spending",
        description=AGENT_TOOLS["get_spending"].description,
        annotations=annotations("get_spending"),
    )
    def get_spending(month: str | None = None) -> dict[str, Any]:
        return run("get_spending", {"month": month} if month else {})

    @server.tool(
        name="get_budget_status",
        description=AGENT_TOOLS["get_budget_status"].description,
        annotations=annotations("get_budget_status"),
    )
    def get_budget_status(month: str | None = None) -> dict[str, Any]:
        return run("get_budget_status", {"month": month} if month else {})

    @server.tool(
        name="get_goals",
        description=AGENT_TOOLS["get_goals"].description,
        annotations=annotations("get_goals"),
    )
    def get_goals() -> dict[str, Any]:
        return run("get_goals", {})

    @server.tool(
        name="get_net_worth",
        description=AGENT_TOOLS["get_net_worth"].description,
        annotations=annotations("get_net_worth"),
    )
    def get_net_worth() -> dict[str, Any]:
        return run("get_net_worth", {})

    @server.tool(
        name="propose_rebalance",
        description=AGENT_TOOLS["propose_rebalance"].description,
        annotations=annotations("propose_rebalance"),
    )
    def propose_rebalance() -> dict[str, Any]:
        return run("propose_rebalance", {})

    @server.tool(
        name="list_pending_orders",
        description=AGENT_TOOLS["list_pending_orders"].description,
        annotations=annotations("list_pending_orders"),
    )
    def list_pending_orders() -> dict[str, Any]:
        return run("list_pending_orders", {})

    return server


def main() -> None:
    build_server(load_settings()).run("stdio")


if __name__ == "__main__":
    main()
