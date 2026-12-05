from __future__ import annotations

import asyncio
import sqlite3

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from finance_agent.config import Settings
from finance_agent.investing.orders import list_orders
from finance_agent.mcp_server import SERVER_NAME, build_server

from .conftest import seed_portfolio

EXPECTED = {
    "get_spending",
    "get_budget_status",
    "get_goals",
    "get_net_worth",
    "propose_rebalance",
    "list_pending_orders",
}


def test_mcp_server_registers_exactly_the_agent_tools(settings: Settings) -> None:
    server = build_server(settings)
    assert server.name == SERVER_NAME
    tools = asyncio.run(server.list_tools())
    assert {t.name for t in tools} == EXPECTED
    by_name = {t.name: t for t in tools}
    assert by_name["get_net_worth"].annotations is not None
    assert by_name["get_net_worth"].annotations.read_only_hint is True
    assert by_name["propose_rebalance"].annotations is not None
    assert by_name["propose_rebalance"].annotations.read_only_hint is False
    assert "month" in by_name["get_spending"].input_schema["properties"]


def test_mcp_tools_run_against_the_database(settings: Settings, conn: sqlite3.Connection) -> None:
    seed_portfolio(conn, settings)
    server = build_server(settings)
    result = asyncio.run(server.call_tool("get_net_worth", {}))
    assert not result.is_error
    assert "16240.00" in str(result)

    asyncio.run(server.call_tool("propose_rebalance", {}))
    pending = list_orders(conn, "PENDING_APPROVAL")
    assert pending
    assert all(o.created_by == "agent:mcp" for o in pending)


def test_mcp_rejects_invalid_arguments_and_unknown_tools(settings: Settings, conn: sqlite3.Connection) -> None:
    server = build_server(settings)
    with pytest.raises(ToolError, match="invalid arguments: month"):
        asyncio.run(server.call_tool("get_spending", {"month": "not-a-month"}))
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("approve_order", {"order_id": 1}))
