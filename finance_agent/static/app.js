"use strict";

// The bearer token lives in sessionStorage only: it is gone when the tab closes.
const TOKEN_KEY = "finance-agent-token";
const $ = (id) => document.getElementById(id);

function token() {
  return sessionStorage.getItem(TOKEN_KEY) || "";
}

function setStatus(message, isError) {
  const el = $("status");
  el.textContent = message || "";
  el.className = isError ? "error" : "";
}

async function api(path, options = {}) {
  const headers = { Authorization: "Bearer " + token() };
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method: options.method || "GET",
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
    cache: "no-store",
  });
  const data = response.status === 204 ? null : await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data && data.detail ? data.detail : response.statusText;
    throw new Error(response.status + ": " + detail);
  }
  return data;
}

function money(value) {
  if (value === null || value === undefined) return "";
  const n = Number(value);
  const sign = n < 0 ? "-" : "";
  return sign + "$" + Math.abs(n).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function cell(text, className) {
  const td = document.createElement("td");
  td.textContent = text === null || text === undefined ? "" : String(text);
  if (className) td.className = className;
  return td;
}

function button(label, onClick, className) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = label;
  if (className) b.className = className;
  b.addEventListener("click", onClick);
  return b;
}

function fill(tbodyId, rows, emptyText, columns) {
  const tbody = $(tbodyId);
  tbody.replaceChildren();
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = cell(emptyText, "note");
    td.colSpan = columns;
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }
  rows.forEach((tr) => tbody.appendChild(tr));
}

function renderNetWorth(nw) {
  const box = $("net-worth");
  box.replaceChildren();
  [
    ["Net worth", nw.net_worth],
    ["Cash accounts", nw.assets],
    ["Investments", nw.investments],
    ["Liabilities", nw.liabilities],
  ].forEach(([label, value]) => {
    const card = document.createElement("div");
    card.className = "card";
    const span = document.createElement("span");
    span.textContent = label;
    card.appendChild(span);
    card.appendChild(document.createTextNode(money(value)));
    box.appendChild(card);
  });
}

function renderBudgets(report, cashFlow) {
  const alerts = $("alerts");
  alerts.replaceChildren();
  report.alerts.forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    alerts.appendChild(li);
  });
  const rows = report.items.map((item) => {
    const tr = document.createElement("tr");
    tr.append(
      cell(item.category),
      cell(money(item.budget), "num"),
      cell(money(item.spent), "num"),
      cell(money(item.remaining), "num"),
      cell(item.percent_used === null ? "" : item.percent_used + "%", "num"),
      cell(item.state, "state-" + item.state),
    );
    return tr;
  });
  fill("budgets", rows, "No budgets for this month.", 6);
  const rate = cashFlow.savings_rate_pct === null ? "n/a" : cashFlow.savings_rate_pct + "%";
  $("cash-flow").textContent =
    "Cash flow: income " + money(cashFlow.income) + ", expenses " + money(cashFlow.expenses) +
    ", net " + money(cashFlow.net) + ", savings rate " + rate +
    ". Unbudgeted spending " + money(report.unbudgeted_spending) + ".";
}

function renderGoals(goals) {
  const rows = goals.map((g) => {
    const tr = document.createElement("tr");
    tr.append(
      cell(g.name),
      cell(money(g.saved), "num"),
      cell(money(g.target), "num"),
      cell(g.monthly_needed === null ? "" : money(g.monthly_needed), "num"),
      cell(g.projected_completion || ""),
      cell(g.state.replace("_", " "), "state-" + g.state),
    );
    return tr;
  });
  fill("goals", rows, "No goals yet.", 6);
}

function renderReview(items, categories) {
  const rows = items.map((item) => {
    const tr = document.createElement("tr");
    const select = document.createElement("select");
    categories.forEach((c) => {
      const option = document.createElement("option");
      option.value = String(c.id);
      option.textContent = c.name;
      if (c.id === item.suggested_category_id) option.selected = true;
      select.appendChild(option);
    });
    const selectCell = document.createElement("td");
    selectCell.appendChild(select);
    const actionCell = document.createElement("td");
    actionCell.appendChild(
      button("Apply", async () => {
        await run(() => api("/api/transactions/" + item.id + "/category", {
          method: "POST",
          body: { category_id: Number(select.value) },
        }), "Category saved.");
      }),
    );
    tr.append(
      cell(item.posted_on),
      cell(item.description),
      cell(money(item.amount), "num"),
      cell(item.suggested_category ? item.suggested_category + " (" + item.reason + ")" : item.reason),
      selectCell,
      actionCell,
    );
    return tr;
  });
  fill("review", rows, "Nothing to review.", 6);
}

function renderOrders(orders, killSwitch) {
  $("kill-state").textContent = killSwitch.engaged ? "ENGAGED (no orders can execute)" : "off";
  $("kill-toggle").textContent = killSwitch.engaged ? "Release kill switch" : "Engage kill switch";
  $("kill-toggle").onclick = () =>
    run(() => api("/api/kill-switch", { method: "POST", body: { engaged: !killSwitch.engaged } }), "Kill switch updated.");
  const rows = orders.map((o) => {
    const tr = document.createElement("tr");
    const actions = document.createElement("td");
    actions.append(
      button("Approve", () => {
        const text = "Approve " + o.side.toUpperCase() + " " + o.quantity + " " + o.ticker + " (about " + money(o.notional) + ")?";
        if (window.confirm(text)) run(() => api("/api/orders/" + o.id + "/approve", { method: "POST" }), "Order approved.");
      }, "primary"),
      document.createTextNode(" "),
      button("Reject", () => run(() => api("/api/orders/" + o.id + "/reject", { method: "POST", body: {} }), "Order rejected.")),
    );
    tr.append(
      cell(o.id),
      cell(o.side.toUpperCase()),
      cell(o.ticker),
      cell(o.quantity, "num"),
      cell(money(o.ref_price), "num"),
      cell(money(o.notional), "num"),
      actions,
    );
    return tr;
  });
  fill("orders", rows, "No orders are waiting for approval.", 7);
}

async function load() {
  if (!token()) {
    $("content").hidden = true;
    setStatus("Enter your API token to load the dashboard.");
    return;
  }
  const month = $("month").value;
  const data = await api("/api/dashboard" + (month ? "?month=" + encodeURIComponent(month) : ""));
  $("month").value = data.month;
  $("mode").textContent =
    "Agent: " + data.agent_mode + " | Broker: " + data.broker + (data.live_trading ? " (LIVE)" : " (paper)");
  renderNetWorth(data.net_worth);
  renderBudgets(data.budgets, data.cash_flow);
  renderGoals(data.goals);
  renderReview(data.review_queue, data.categories);
  renderOrders(data.pending_orders, data.kill_switch);
  $("content").hidden = false;
}

async function run(action, successMessage) {
  try {
    await action();
    setStatus(successMessage || "");
    await load();
  } catch (err) {
    setStatus(err.message, true);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $("token-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const value = $("token").value.trim();
    if (value) sessionStorage.setItem(TOKEN_KEY, value);
    $("token").value = "";
    run(async () => {}, "Connected.");
  });
  $("forget").addEventListener("click", () => {
    sessionStorage.removeItem(TOKEN_KEY);
    $("content").hidden = true;
    setStatus("Token removed from this tab.");
  });
  $("month").addEventListener("change", () => run(async () => {}));
  $("propose").addEventListener("click", () =>
    run(() => api("/api/proposals", { method: "POST" }), "Rebalance proposed. Review the orders below."));
  $("chat-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const question = $("question").value.trim();
    if (!question) return;
    $("answer").textContent = "Thinking...";
    try {
      const reply = await api("/api/agent/chat", { method: "POST", body: { message: question } });
      $("answer").textContent = reply.answer;
      await load();
    } catch (err) {
      $("answer").textContent = "";
      setStatus(err.message, true);
    }
  });
  run(async () => {});
});
