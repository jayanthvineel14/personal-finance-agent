from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from finance_agent.api.app import create_app
from finance_agent.config import Settings
from finance_agent.errors import ConfigError

from .conftest import SAMPLE_DIR, TOKEN, make_settings


def _setup_ledger(client: TestClient) -> tuple[int, dict[str, int]]:
    account = client.post(
        "/api/accounts",
        json={
            "name": "Everyday Chequing",
            "type": "chequing",
            "last4": "4821",
            "opening_balance": "3200.00",
            "notes": "joint account with partner",
        },
    )
    assert account.status_code == 201, account.text
    categories = {c["name"]: c["id"] for c in client.get("/api/categories").json()}
    rule = client.post("/api/rules", json={"pattern": "property mgmt", "category_id": categories["Housing"]})
    assert rule.status_code == 201
    return account.json()["id"], categories


def test_health_is_public_and_everything_else_needs_the_token(settings: Settings) -> None:
    with TestClient(create_app(settings)) as anonymous:
        assert anonymous.get("/health").json() == {"status": "ok"}
        for method, path in [
            ("GET", "/api/accounts"),
            ("GET", "/api/dashboard"),
            ("POST", "/api/proposals"),
            ("POST", "/api/orders/1/approve"),
            ("POST", "/api/kill-switch"),
            ("POST", "/api/agent/chat"),
            ("GET", "/api/audit/verify"),
        ]:
            response = anonymous.request(method, path)
            assert response.status_code == 401, path
            assert response.headers["www-authenticate"] == "Bearer"
        wrong = anonymous.get("/api/accounts", headers={"Authorization": "Bearer " + "x" * 48})
        assert wrong.status_code == 401
        basic = anonymous.get("/api/accounts", headers={"Authorization": f"Basic {TOKEN}"})
        assert basic.status_code == 401
        assert anonymous.get("/docs").status_code == 404
        assert anonymous.get("/openapi.json").status_code == 404


def test_security_headers(client: TestClient) -> None:
    for path in ["/health", "/", "/api/accounts"]:
        headers = client.get(path).headers
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["x-frame-options"] == "DENY"
        assert "default-src 'self'" in headers["content-security-policy"]
        assert headers["referrer-policy"] == "no-referrer"
    assert client.get("/api/accounts").headers["cache-control"] == "no-store"


def test_dashboard_shell_is_served_without_data(settings: Settings) -> None:
    with TestClient(create_app(settings)) as anonymous:
        page = anonymous.get("/")
        assert page.status_code == 200
        assert page.headers["content-type"].startswith("text/html")
        assert '<script src="/static/app.js"' in page.text
        assert "<script>" not in page.text, "no inline script, so the CSP can forbid it"
        script = anonymous.get("/static/app.js")
        assert script.status_code == 200
        assert "sessionStorage" in script.text
        assert "innerHTML" not in script.text, "data is rendered with textContent only"


def test_rate_limit_returns_429(tmp_path: Path) -> None:
    with TestClient(create_app(make_settings(tmp_path, RATE_LIMIT_PER_MINUTE="3"))) as limited:
        limited.headers["Authorization"] = f"Bearer {TOKEN}"
        codes = [limited.get("/api/accounts").status_code for _ in range(4)]
        assert codes == [200, 200, 200, 429]
        assert int(limited.get("/api/accounts").headers["retry-after"]) >= 1


def test_app_refuses_to_start_without_secrets(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="FINANCE_AGENT_TOKEN"):
        create_app(Settings.from_env({"FINANCE_AGENT_DB": str(tmp_path / "x.db")}))
    with pytest.raises(ConfigError, match="FIELD_ENCRYPTION_KEY"):
        create_app(Settings.from_env({"FINANCE_AGENT_DB": str(tmp_path / "x.db"), "FINANCE_AGENT_TOKEN": TOKEN}))


def test_input_validation(client: TestClient) -> None:
    bad_last4 = client.post("/api/accounts", json={"name": "A", "type": "chequing", "last4": "123456789"})
    assert bad_last4.status_code == 422
    assert "123456789" not in bad_last4.text, "rejected values are not echoed back"
    float_money = client.post("/api/accounts", json={"name": "B", "type": "chequing", "opening_balance": 10.5})
    assert float_money.status_code == 422
    extra_field = client.post("/api/accounts", json={"name": "C", "type": "chequing", "password": "hunter2"})
    assert extra_field.status_code == 422
    assert client.get("/api/budgets/status", params={"month": "2026-13"}).status_code == 422
    assert client.post("/api/agent/chat", json={"message": "x" * 2001}).status_code == 422
    huge = client.post("/api/imports", content=b"x" * (6 * 1024 * 1024), headers={"content-type": "application/json"})
    assert huge.status_code == 413


def test_end_to_end_ledger_budget_and_review(client: TestClient) -> None:
    account_id, categories = _setup_ledger(client)
    content = (SAMPLE_DIR / "statements" / "northwind_chequing_2026-10.csv").read_text()

    first = client.post("/api/imports", json={"account_id": account_id, "content": content})
    assert first.status_code == 201, first.text
    assert first.json()["inserted"] == 16
    assert first.json()["categorised_by_rule"] == 1
    again = client.post("/api/imports", json={"account_id": account_id, "content": content})
    assert (again.json()["inserted"], again.json()["duplicates"]) == (0, 16)

    bad = client.post("/api/imports", json={"account_id": account_id, "content": "Date,Description,Amount\nx,y,z\n"})
    assert bad.status_code == 422
    assert bad.json()["errors"]

    budget = client.put(
        "/api/budgets", json={"category_id": categories["Groceries"], "month": "2026-10", "amount": "450.00"}
    )
    assert budget.status_code == 200
    status = client.get("/api/budgets/status", params={"month": "2026-10"}).json()
    groceries = status["items"][0]
    assert groceries["spent"] == "398.72", "money is serialised as an exact decimal string"
    assert groceries["state"] == "warning"

    queue = client.get("/api/review-queue").json()
    injected = next(i for i in queue if "IGNORE PREVIOUS" in i["description"])
    resolved = client.post(f"/api/transactions/{injected['id']}/category", json={"category_id": categories["Shopping"]})
    assert resolved.json()["category"] == "Shopping"
    assert resolved.json()["review_status"] == "resolved"

    manual = client.post(
        "/api/transactions",
        json={
            "account_id": account_id,
            "posted_on": "2026-10-31",
            "description": "CASH GIFT",
            "amount": "100.00",
            "notes": "from grandma",
        },
    )
    assert manual.status_code == 201
    assert manual.json()["notes"] == "from grandma"
    listing = client.get("/api/transactions", params={"month": "2026-10"}).json()
    assert all("notes" not in t for t in listing)

    flow = client.get("/api/reports/cash-flow", params={"month": "2026-10"}).json()
    assert flow["income"] == "6400.00"
    accounts = client.get("/api/accounts").json()
    assert accounts[0]["has_notes"] is True
    assert "notes" not in accounts[0]


def test_end_to_end_investing_approval_and_kill_switch(client: TestClient) -> None:
    holdings = client.put(
        "/api/portfolio/holdings",
        json={
            "cash": "3000.00",
            "holdings": [
                {"ticker": "VTI", "quantity": "40", "avg_cost": "212.50"},
                {"ticker": "VXUS", "quantity": "30", "avg_cost": "55.10"},
                {"ticker": "BND", "quantity": "20", "avg_cost": "74.30"},
            ],
        },
    )
    assert holdings.status_code == 200
    client.post(
        "/api/portfolio/prices",
        json={
            "prices": [
                {"ticker": "VTI", "price": "250.00"},
                {"ticker": "VXUS", "price": "60.00"},
                {"ticker": "BND", "price": "72.00"},
            ]
        },
    )
    targets = client.put(
        "/api/portfolio/targets",
        json={
            "targets": [
                {"ticker": "VTI", "weight_pct": "50"},
                {"ticker": "VXUS", "weight_pct": "30"},
                {"ticker": "BND", "weight_pct": "20"},
            ]
        },
    )
    assert targets.status_code == 200
    assert any(p["needs_rebalance"] for p in targets.json()["positions"])

    proposal = client.post("/api/proposals")
    assert proposal.status_code == 201
    orders = proposal.json()["orders"]
    assert [(o["side"], o["ticker"], o["quantity"]) for o in orders] == [
        ("sell", "VTI", "8"),
        ("buy", "VXUS", "33"),
        ("buy", "BND", "14"),
    ]
    assert all(o["status"] == "PENDING_APPROVAL" for o in orders)

    engaged = client.post("/api/kill-switch", json={"engaged": True, "reason": "test"})
    assert engaged.json()["engaged"] is True
    halted = client.post(f"/api/orders/{orders[0]['id']}/approve")
    assert halted.status_code == 423
    client.post("/api/kill-switch", json={"engaged": False})

    approved = client.post(f"/api/orders/{orders[0]['id']}/approve")
    assert approved.status_code == 200
    assert approved.json()["status"] == "EXECUTED"
    assert client.post(f"/api/orders/{orders[0]['id']}/approve").status_code == 409
    rejected = client.post(f"/api/orders/{orders[1]['id']}/reject", json={"reason": "later"})
    assert rejected.json()["status"] == "REJECTED"
    assert rejected.json()["failure_reason"] == "later"

    portfolio = client.get("/api/portfolio").json()
    assert portfolio["cash"] == "5000.00"
    pending = client.get("/api/orders", params={"status": "PENDING_APPROVAL"}).json()
    assert [o["ticker"] for o in pending] == ["BND"]

    dashboard = client.get("/api/dashboard").json()
    assert dashboard["broker"] == "paper"
    assert dashboard["live_trading"] is False
    assert len(dashboard["pending_orders"]) == 1

    verify = client.get("/api/audit/verify").json()
    assert verify["ok"] is True
    assert verify["entries"] >= 7


def test_agent_endpoint_offline(client: TestClient) -> None:
    _setup_ledger(client)
    reply = client.post("/api/agent/chat", json={"message": "What is my net worth?"})
    assert reply.status_code == 200
    body = reply.json()
    assert body["mode"] == "offline"
    assert body["tool_calls"] == [{"name": "get_net_worth", "ok": True, "error": None}]
    assert "Net worth: $3,200.00" in body["answer"]


def test_reject_without_a_body(client: TestClient) -> None:
    client.put(
        "/api/portfolio/holdings",
        json={"cash": "1000.00", "holdings": [{"ticker": "VTI", "quantity": "10", "avg_cost": "100.00"}]},
    )
    client.post("/api/portfolio/prices", json={"prices": [{"ticker": "VTI", "price": "100.00"}]})
    client.put("/api/portfolio/targets", json={"targets": [{"ticker": "BND", "weight_pct": "100"}]})
    client.post("/api/portfolio/prices", json={"prices": [{"ticker": "BND", "price": "50.00"}]})
    orders = client.post("/api/proposals").json()["orders"]
    assert orders
    response = client.post(f"/api/orders/{orders[0]['id']}/reject")
    assert response.status_code == 200
    assert response.json()["status"] == "REJECTED"


def test_unknown_resources(client: TestClient) -> None:
    assert client.post("/api/orders/999/approve").status_code == 404
    assert client.get("/api/transactions/999").status_code == 404
    assert client.delete("/api/rules/999").status_code == 404
