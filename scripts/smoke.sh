#!/usr/bin/env bash
# End-to-end smoke test: load the sample data, start the API, and walk through
# health, auth, budgets, a rebalance proposal, the kill switch and paper-broker approval.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
PORT="${SMOKE_PORT:-8765}"
BASE="http://127.0.0.1:${PORT}"
WORKDIR="$(mktemp -d)"
SERVER_PID=""

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}"
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  rm -rf "${WORKDIR}"
}
trap cleanup EXIT

fail() {
  echo "SMOKE FAIL: $*" >&2
  if [[ -f "${WORKDIR}/server.log" ]]; then
    tail -n 40 "${WORKDIR}/server.log" >&2
  fi
  exit 1
}

step() {
  echo "==> $*"
}

# Evaluate a Python expression over the JSON document on stdin (bound to `d`).
pyjson() {
  "${PYTHON}" -c "import json, sys; d = json.load(sys.stdin); print($1)"
}

# Run from an empty folder so a developer's .env in the repository is never read.
cd "${WORKDIR}"
export FINANCE_AGENT_DB="${WORKDIR}/smoke.db"
FINANCE_AGENT_TOKEN="$("${PYTHON}" -m finance_agent.cli generate-token)"
FIELD_ENCRYPTION_KEY="$("${PYTHON}" -m finance_agent.cli generate-key)"
export FINANCE_AGENT_TOKEN FIELD_ENCRYPTION_KEY
export LLM_PROVIDER=offline BROKER=paper LIVE_TRADING=false

step "seed sample data"
"${PYTHON}" -m finance_agent.cli init-db
"${PYTHON}" -m finance_agent.cli seed-demo --sample-dir "${ROOT}/sample_data"
reimport="$("${PYTHON}" -m finance_agent.cli import-csv --account "Everyday Chequing" \
  --file "${ROOT}/sample_data/statements/northwind_chequing_2026-10.csv")"
[[ "${reimport}" == *"inserted=0 duplicates=16"* ]] || fail "re-import was not idempotent: ${reimport}"

step "start API on ${BASE}"
"${PYTHON}" -m uvicorn finance_agent.api.app:create_app --factory --host 127.0.0.1 --port "${PORT}" \
  >"${WORKDIR}/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 50); do
  if curl -fsS "${BASE}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done

step "health"
health="$(curl -fsS "${BASE}/health")" || fail "API did not start"
[[ "${health}" == '{"status":"ok"}' ]] || fail "unexpected health response: ${health}"

step "auth rejection"
status="$(curl -s -o /dev/null -w '%{http_code}' "${BASE}/api/budgets/status")"
[[ "${status}" == "401" ]] || fail "expected 401 without a token, got ${status}"
status="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer wrong-token" "${BASE}/api/budgets/status")"
[[ "${status}" == "401" ]] || fail "expected 401 with a wrong token, got ${status}"

AUTH_HEADER="Authorization: Bearer ${FINANCE_AGENT_TOKEN}"
api() {
  curl -fsS -H "${AUTH_HEADER}" -H "Content-Type: application/json" "$@"
}
api_status() {
  curl -s -o /dev/null -w '%{http_code}' -H "${AUTH_HEADER}" -H "Content-Type: application/json" "$@"
}

step "budget status"
budgets="$(api "${BASE}/api/budgets/status?month=2026-11")"
groceries="$(pyjson 'next(i["state"] for i in d["items"] if i["category"] == "Groceries")' <<<"${budgets}")"
[[ "${groceries}" == "over" ]] || fail "expected Groceries to be over budget in 2026-11, got ${groceries}"
alerts="$(pyjson 'len(d["alerts"])' <<<"${budgets}")"
[[ "${alerts}" -ge 1 ]] || fail "expected at least one budget alert"

step "rebalance proposal"
proposal="$(api -X POST "${BASE}/api/proposals")"
summary="$(pyjson '" ".join(o["side"] + ":" + o["ticker"] + ":" + o["status"] for o in d["orders"])' <<<"${proposal}")"
echo "    ${summary}"
[[ "${summary}" == "sell:VTI:PENDING_APPROVAL buy:VXUS:PENDING_APPROVAL buy:BND:PENDING_APPROVAL" ]] ||
  fail "unexpected proposal: ${summary}"
skipped="$(pyjson '",".join(s["ticker"] for s in d["skipped"])' <<<"${proposal}")"
[[ "${skipped}" == "ACME" ]] || fail "ACME should be skipped as outside the allow-list, got ${skipped}"
read -r -a order_ids <<<"$(pyjson '" ".join(str(o["id"]) for o in d["orders"])' <<<"${proposal}")"

step "kill switch blocks execution"
api -X POST "${BASE}/api/kill-switch" -d '{"engaged": true, "reason": "smoke test"}' >/dev/null
status="$(api_status -X POST "${BASE}/api/orders/${order_ids[0]}/approve")"
[[ "${status}" == "423" ]] || fail "expected 423 while the kill switch is engaged, got ${status}"
api -X POST "${BASE}/api/kill-switch" -d '{"engaged": false}' >/dev/null

step "approve orders on the paper broker"
for order_id in "${order_ids[@]}"; do
  result="$(api -X POST "${BASE}/api/orders/${order_id}/approve")"
  state="$(pyjson 'd["status"] + " " + d["broker"]' <<<"${result}")"
  [[ "${state}" == "EXECUTED paper" ]] || fail "order ${order_id} ended as ${state}"
done
status="$(api_status -X POST "${BASE}/api/orders/${order_ids[0]}/approve")"
[[ "${status}" == "409" ]] || fail "approving twice should be a conflict, got ${status}"
portfolio="$(api "${BASE}/api/portfolio")"
positions="$(pyjson '" ".join(p["ticker"] + "=" + p["quantity"] for p in d["positions"])' <<<"${portfolio}")"
echo "    ${positions}"
[[ "${positions}" == "ACME=60 BND=41 VTI=34 VXUS=63" ]] || fail "unexpected positions: ${positions}"

step "agent (offline planner)"
reply="$(api -X POST "${BASE}/api/agent/chat" -d '{"message": "What is my net worth?"}')"
mode="$(pyjson 'd["mode"]' <<<"${reply}")"
[[ "${mode}" == "offline" ]] || fail "expected offline agent mode, got ${mode}"
answer="$(pyjson 'd["answer"]' <<<"${reply}")"
[[ "${answer}" == *"Net worth:"* ]] || fail "agent answer missing net worth: ${answer}"

step "audit chain"
[[ "$(pyjson 'd["ok"]' <<<"$(api "${BASE}/api/audit/verify")")" == "True" ]] || fail "audit chain is broken"
"${PYTHON}" -m finance_agent.cli verify-audit

echo "smoke test passed"
