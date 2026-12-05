# Personal Finance Agent

I built this to run my own budget and to see how far I could push an AI agent on real money questions without
giving it the ability to move real money. It imports bank and credit card statements, categorises spending,
tracks budgets and savings goals, reports cash flow and net worth, and watches my portfolio for drift. An agent
answers questions about my finances through tool calling and can propose a rebalance, but every order waits in an
approval queue until I approve it myself.

> **Not financial advice.** This is a personal project. Rebalance proposals are mechanical calculations against
> targets I set; they are not recommendations. Trading is simulated (paper) by default. Use it at your own risk.

## What it does

- **Accounts and transactions.** Accounts store a name, type, institution and only the last four digits of the
  account number. Statements are imported from CSV with a configurable column mapping (single signed amount, or
  separate debit and credit columns, several date formats). Imports are all-or-nothing and idempotent: each line is
  identified by a SHA-256 of account, date, amount and normalised description, plus an occurrence counter so two
  identical coffees on the same day stay two transactions while a re-imported or overlapping statement adds nothing.
- **Categorisation.** My own rules run first (whole-word "contains" or regex). Whatever they miss goes to a
  classifier: an LLM when an API key is configured, otherwise a deterministic keyword classifier. Results below the
  confidence threshold, unknown categories and unparseable replies go to a review queue instead of being applied.
  Resolving a review item can save a rule so the same merchant is handled next time.
- **Budgets and goals.** Monthly budgets per category with spent, remaining, percent used and alerts above a
  threshold. Savings goals with the monthly contribution needed to hit a target date (rounded up to the cent) and a
  projected completion date from the planned contribution.
- **Reports.** Monthly cash flow (income, expenses net of refunds, net, savings rate, with transfers excluded),
  spending by category and net worth across accounts and investments.
- **Investing.** Holdings, prices and a target allocation. Drift is measured against the investable value (total
  minus the cash buffer). Rebalance proposals respect an allowed-ticker list, a minimum cash buffer, a maximum
  notional per order and per day, and whole shares unless fractional shares are enabled.
- **Agent.** `POST /api/agent/chat` answers questions such as "how am I doing on my budgets this month?" using
  read-only tools. The same tools are exposed as an MCP server.
- **Dashboard.** A small static page served by the API showing budgets, goals, net worth, the review queue and
  pending orders with Approve and Reject buttons.

All money is `Decimal` in memory and integer cents in SQLite. Floats are rejected at every entry point, including
JSON request bodies, and amounts are returned as exact decimal strings.

## Architecture

```
  Browser dashboard         CLI (python -m finance_agent.cli)       MCP client (stdio)
  token in sessionStorage          |                                       |
          | Bearer token           |                                       v
          v                        |                          MCP server: same allow-listed
  +---------------------------------------------------+       read / propose-only tools
  | FastAPI: auth, rate limit, security headers,      |                    |
  | body size cap, input validation                   |                    |
  +----+-----------+-------------+------------+-------+                    |
       |           |             |            |       |                    |
       v           v             v            v       v                    |
   Ledger     Categorisation  Planning    Investing   Agent <--------------+
   CSV import rules -> LLM or budgets,    drift,      tool-calling loop or
   dedupe     offline ->      goals,      proposals,  offline planner
              review queue    reports     approvals       |
       |           |             |          |   |         v
       v           v             v          v   |     LLM provider (Anthropic Messages
  +--------------------------------------------+ |     or OpenAI Chat Completions);
  | SQLite: cents, AES-GCM notes, append-only  | |     every string PII-redacted
  | hash-chained audit log                     | v
  +--------------------------------------------+ Broker: PaperBroker (default) or
                                                 Alpaca adapter (paper endpoint unless
                                                 LIVE_TRADING=true), owner approval only
```

The code is plain Python modules with no framework magic: `ledger`, `categorization`, `planning` and `investing`
hold the domain logic and take a SQLite connection; `api` is a thin HTTP layer; `agent` and `mcp_server` reuse the
same domain functions through one tool registry.

## Safety model for investing

1. **Propose.** `propose_rebalance` computes orders for positions whose drift exceeds the threshold. Sells are
   planned before buys so their proceeds can fund the buys. Each order is capped by, in order: the position size,
   `MAX_ORDER_NOTIONAL`, what is left of `MAX_DAILY_NOTIONAL` today, and (for buys) the cash above
   `MIN_CASH_BUFFER`. Quantities are rounded down to whole shares unless `ALLOW_FRACTIONAL_SHARES=true`. Tickers
   outside `ALLOWED_TICKERS` and tickers without a price are skipped with a reason. The orders are stored as
   `PENDING_APPROVAL`; a newer proposal supersedes older pending orders.
2. **Approve.** Only `approve_order` called with the owner actor can move an order forward. The check is in the
   order service itself, not only in the HTTP layer, so neither the chat agent nor the MCP server can reach it.
   At approval every limit is checked again against the current cash, positions, latest price, today's traded
   notional and the allow-list, and the kill switch is checked.
3. **Execute.** The default `PaperBroker` fills immediately at the latest stored price and updates cash and
   positions in the same transaction. The `AlpacaBroker` adapter submits a market order and records the broker
   order id; its base URL must be the paper endpoint unless `LIVE_TRADING=true`, and the settings loader refuses to
   start if a live URL is configured without that flag. Live trading still needs a per-order approval.
4. **Kill switch.** `POST /api/kill-switch {"engaged": true}` stops all execution immediately. Approvals return
   `423 Locked` and orders stay pending until I release it. The agent cannot change it.

Every proposal, approval, execution, rejection, failure and kill-switch change is written to the audit log.

## Security model

- **Authentication.** Every API route requires `Authorization: Bearer <token>`. The token comes from
  `FINANCE_AGENT_TOKEN` (at least 32 characters) and is compared with `secrets.compare_digest`. The only
  unauthenticated routes are `/health` and the static dashboard shell, which contains no data. The OpenAPI and docs
  routes are disabled. Generate a token with `python -m finance_agent.cli generate-token`.
- **Rate limiting.** A token bucket per token (and per client address for failed attempts) returns `429` with
  `Retry-After`.
- **Secrets.** Only from the environment or an uncommitted `.env` file (see `.env.example`). Secrets are excluded
  from the settings `repr`, never logged and never baked into the Docker image. No bank credentials are stored.
- **Encryption at rest.** Free-text notes on accounts and transactions are encrypted with AES-256-GCM using
  `FIELD_ENCRYPTION_KEY`. Each value has a random nonce, and the associated data binds the ciphertext to its table
  and row, so a value copied to another row fails to decrypt. Generate a key with
  `python -m finance_agent.cli generate-key`.
- **PII redaction.** Before any text reaches an LLM (statement descriptions, my questions, tool results), email
  addresses, phone numbers and long digit runs such as card, account or SIN numbers are replaced with placeholders.
  Dates and decimal amounts are kept.
- **Prompt-injection hygiene.** Transaction descriptions are treated as data: in the classifier they are
  JSON-encoded inside a fence with a random per-request marker, and the system prompts say that text inside data is
  never an instruction. The agent's tools return aggregates, not raw descriptions. Tool calls are checked against an
  allow-list, and arguments are validated against the same Pydantic model that produces the JSON schema the model
  sees (`extra="forbid"`). Denied tool calls are audited. Even a fully compromised model can only read data and
  queue a proposal.
- **Audit log.** Imports, categorisation changes, proposals, approvals, executions and kill-switch changes are
  appended to a hash-chained log. SQLite triggers reject `UPDATE` and `DELETE`, and
  `python -m finance_agent.cli verify-audit` (or `GET /api/audit/verify`) recomputes the chain to detect edits made
  around the triggers. Recording the printed head hash elsewhere also detects truncation of the newest entries.
- **HTTP hardening.** Strict Content-Security-Policy (no inline scripts), `X-Frame-Options: DENY`, `nosniff`,
  `no-referrer`, `Cache-Control: no-store` on API responses, a request body size cap, and validation errors that do
  not echo submitted values. The dashboard renders all data with `textContent`, never `innerHTML`.
- **Input validation.** Pydantic models with `extra="forbid"` on every request, length limits, month and ticker
  formats, positive amounts where required, and regex rules limited in length and compiled before they are saved.

## AI agent design

- **Tool calling.** A provider abstraction (`finance_agent/llm`) talks to the Anthropic Messages API (tool use) and
  OpenAI Chat Completions (function tools) over `httpx`, with model names from the environment. The loop sends the
  question, executes the requested tools, returns results as `tool_result` / `tool` messages and stops after six
  model calls. Anthropic content blocks (including thinking blocks) are echoed back unchanged between tool turns.
- **Read-only and propose-only tools.** `get_spending`, `get_budget_status`, `get_goals`, `get_net_worth`,
  `propose_rebalance` and `list_pending_orders`. There is no tool that approves, rejects or executes an order or
  touches the kill switch, and the order service refuses any non-owner actor anyway. Tests drive a fake model that
  tries to call `approve_order`, `execute_order` and `set_kill_switch` and check that nothing changes.
- **Offline fallback.** Without an API key, a deterministic planner routes the question by keywords to the same
  tools and writes the answer from their results. If a provider call fails, the agent falls back to it. The whole
  test suite and the smoke test run with no API key.
- **Classifier.** The LLM classifier batches up to 25 distinct descriptions per request (identical descriptions
  are classified once), validates the JSON reply with Pydantic, and maps any problem to a review reason.
- **MCP.** `python -m finance_agent.mcp_server` serves the same six tools over stdio with the official MCP Python
  SDK (`MCPServer`, the high-level server API that was called FastMCP before SDK 2.0). Tools carry read-only hints,
  run as an agent actor and return redacted results.

## Run it locally

Requires Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# put the output of these two commands into .env
python -m finance_agent.cli generate-token     # FINANCE_AGENT_TOKEN
python -m finance_agent.cli generate-key       # FIELD_ENCRYPTION_KEY

python -m finance_agent.cli init-db
python -m finance_agent.cli seed-demo          # fictional sample accounts, statements and portfolio
python -m finance_agent.cli serve              # http://127.0.0.1:8000
```

Open `http://127.0.0.1:8000`, paste the token, and the dashboard loads. Other commands:

```bash
python -m finance_agent.cli add-account --name "Everyday Chequing" --type chequing --last4 4821
python -m finance_agent.cli import-csv --account "Everyday Chequing" --file statement.csv
python -m finance_agent.cli import-csv --account "Rewards Visa" --file visa.csv \
    --mapping sample_data/mappings/harbour_visa.json
python -m finance_agent.cli import-holdings --file sample_data/holdings.csv --cash 3000.00
python -m finance_agent.cli verify-audit
python -m finance_agent.mcp_server             # MCP server on stdio
```

Example API calls:

```bash
TOKEN=...   # from .env
curl -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:8000/api/budgets/status?month=2026-11"
curl -H "Authorization: Bearer $TOKEN" -X POST http://127.0.0.1:8000/api/proposals
curl -H "Authorization: Bearer $TOKEN" -X POST http://127.0.0.1:8000/api/orders/1/approve
curl -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
     -d '{"message": "What is my net worth?"}' http://127.0.0.1:8000/api/agent/chat
```

The sample data under `sample_data/` is fictional: two chequing statements that overlap by two lines (to show
de-duplication), a credit card export with debit and credit columns, a holdings file that includes a ticker outside
the allow-list, and a demo description that tries a prompt injection.

## Run with Docker

The image is a two-stage build on `python:3.12-slim`: the first stage installs the package into a virtual
environment, the runtime stage copies only that environment and the sample data, runs as an unprivileged user
(UID 10001), exposes port 8000 and has a health check against `/health`. No secrets are in the image; they come
from `.env` at run time.

```bash
cp .env.example .env    # fill in FINANCE_AGENT_TOKEN and FIELD_ENCRYPTION_KEY
docker compose up --detach --build --wait
docker compose exec api python -m finance_agent.cli seed-demo --sample-dir /app/sample_data   # optional
curl http://127.0.0.1:8000/health
docker compose down     # add --volumes to delete the database
```

`docker-compose.yml` keeps the SQLite database on the named volume `finance-data` (mounted at `/data`), runs the
container with a read-only root filesystem, a tmpfs `/tmp`, all capabilities dropped and `no-new-privileges`, and
publishes the port on `127.0.0.1` only. For access from other machines, put a TLS-terminating reverse proxy in front.
To build the image without Compose: `docker build --tag personal-finance-agent:local .`

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `FINANCE_AGENT_TOKEN` | required | Bearer token for the API (32+ characters) |
| `FIELD_ENCRYPTION_KEY` | required | Base64 32-byte key for AES-GCM note encryption |
| `FINANCE_AGENT_DB` | `data/finance.db` | SQLite database path |
| `RATE_LIMIT_PER_MINUTE` | `120` | Requests per minute per token |
| `LLM_PROVIDER` | `auto` | `auto`, `offline`, `anthropic` or `openai` (`auto` uses whichever key is set) |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | unset / `claude-sonnet-5-5` | Anthropic Messages API |
| `ANTHROPIC_BASE_URL` / `ANTHROPIC_VERSION` | `https://api.anthropic.com` / `2026-10-21` | API endpoint and version header |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | unset / `gpt-5.4-mini` | OpenAI Chat Completions (use a model with function calling) |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | API endpoint |
| `LLM_TIMEOUT_SECONDS` | `30` | HTTP timeout for LLM calls |
| `CATEGORISATION_CONFIDENCE_THRESHOLD` | `0.80` | Below this, a suggestion goes to the review queue |
| `BUDGET_ALERT_PCT` | `80` | Default budget alert threshold (percent used) |
| `ALLOWED_TICKERS` | `VTI,VXUS,BND,VCN,XBB` | Only these tickers can be targeted or traded |
| `MIN_CASH_BUFFER` | `500.00` | Cash that buys may never dip into |
| `MAX_ORDER_NOTIONAL` | `2000.00` | Largest single order |
| `MAX_DAILY_NOTIONAL` | `5000.00` | Total buys and sells per UTC day |
| `ALLOW_FRACTIONAL_SHARES` | `false` | Whole shares only unless enabled |
| `DRIFT_THRESHOLD_PCT` | `5` | Percentage points of drift before a position is rebalanced |
| `BROKER` | `paper` | `paper` (simulated) or `alpaca` |
| `LIVE_TRADING` | `false` | Required to use a non-paper brokerage endpoint |
| `ALPACA_API_KEY_ID` / `ALPACA_API_SECRET_KEY` | unset | Alpaca credentials (only with `BROKER=alpaca`) |
| `ALPACA_BASE_URL` | paper endpoint | Must be a `paper-api.` host unless `LIVE_TRADING=true` |

## API

All routes are under `/api` and need the bearer token.

| Area | Routes |
| --- | --- |
| Ledger | `GET/POST /accounts`, `GET/POST /categories`, `GET/POST /rules`, `DELETE /rules/{id}`, `GET/POST /transactions`, `GET /transactions/{id}`, `POST /imports` |
| Review | `GET /review-queue`, `POST /transactions/{id}/category` |
| Planning | `PUT /budgets`, `GET /budgets/status`, `GET/POST /goals`, `PATCH /goals/{id}`, `GET /reports/spending`, `GET /reports/cash-flow`, `GET /reports/net-worth` |
| Investing | `GET /portfolio`, `PUT /portfolio/holdings`, `POST /portfolio/prices`, `PUT /portfolio/targets`, `POST /proposals`, `GET /orders`, `POST /orders/{id}/approve`, `POST /orders/{id}/reject`, `GET/POST /kill-switch` |
| Agent and audit | `POST /agent/chat`, `GET /audit/verify`, `GET /dashboard` |

## Tests and checks

```bash
make check        # ruff, mypy, bandit, pytest, smoke test, shellcheck
make audit        # pip-audit
make hadolint     # lint the Dockerfile
```

The pytest suite covers money parsing and rounding, CSV import and de-duplication, rule and LLM categorisation with
a fake provider (high and low confidence, malformed output, provider errors), budget and goal maths, rebalance
limits (cash buffer, order and daily caps, allow-list, whole shares), the approval flow, the agent being unable to
approve or execute, the kill switch, live trading being off by default, the Alpaca adapter against a mock transport,
auth and rate limiting, PII redaction, encryption round trips and tamper cases, audit-chain tamper detection, MCP
tool registration and end-to-end API flows through `TestClient`. `scripts/smoke.sh` loads the sample data, starts
the server and checks health, auth rejection, budget status, a rebalance proposal, the kill switch and approvals on
the paper broker.

CI (`.github/workflows/ci.yml`) runs ruff, mypy, bandit, pip-audit, pytest, the smoke test and shellcheck, and a
separate job lints the Dockerfile with hadolint, builds the image, validates the Compose file and starts the stack to
check health, auth and the CLI inside the container.

## Project layout

```
finance_agent/
  agent/            tool registry, LLM loop, offline planner
  api/              FastAPI app, routes, auth, rate limiting, security headers
  categorization/   rules, LLM and offline classifiers, review queue
  investing/        portfolio, rebalance planner, orders and kill switch, brokers
  ledger/           accounts, categories, transactions, CSV import
  llm/              Anthropic and OpenAI providers
  planning/         budgets, goals, reports
  static/           dashboard (HTML, JS, CSS)
  audit.py  cli.py  config.py  crypto.py  db.py  mcp_server.py  money.py  redaction.py
sample_data/        fictional statements, mappings, holdings and demo config
scripts/smoke.sh    end-to-end smoke test
tests/              pytest suite
```

## Limitations

- Single user and single currency. There is no FX handling, and the daily trading cap resets at 00:00 UTC.
- Alpaca orders are recorded as submitted; fills are not synced back into local positions.
- Redaction is pattern based. It covers emails, phone numbers and long digit runs, not names or street addresses.
- Regex rules are owner-supplied and length-limited, but Python's `re` has no timeout.

## License

MIT. See [LICENSE](LICENSE).
