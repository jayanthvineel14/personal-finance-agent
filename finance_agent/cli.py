"""Command-line interface: ``python -m finance_agent.cli <command>``."""

from __future__ import annotations

import argparse
import csv
import json
import secrets
import sys
from collections.abc import Sequence
from contextlib import suppress
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError

from finance_agent import audit
from finance_agent.categorization.classifiers import Classifier, LLMClassifier, OfflineClassifier
from finance_agent.categorization.rules import RuleCreate, create_rule
from finance_agent.common import Actor
from finance_agent.config import Settings, load_settings
from finance_agent.crypto import generate_key
from finance_agent.db import open_db
from finance_agent.errors import ConflictError, FinanceError
from finance_agent.investing.portfolio import (
    HoldingIn,
    PortfolioSnapshot,
    PriceIn,
    PricesUpdate,
    TargetsUpdate,
    replace_holdings,
    set_targets,
    update_prices,
)
from finance_agent.ledger.accounts import AccountCreate, create_account, find_account_by_name
from finance_agent.ledger.categories import find_category
from finance_agent.ledger.importer import ColumnMapping, import_csv
from finance_agent.llm import build_provider
from finance_agent.planning.budgets import BudgetSet, set_budget
from finance_agent.planning.goals import GoalCreate, create_goal

ACTOR = Actor.system("cli")


def _classifier(settings: Settings) -> Classifier:
    provider = build_provider(settings)
    return LLMClassifier(provider) if provider else OfflineClassifier()


def _read_mapping(path: str | None) -> ColumnMapping:
    if not path:
        return ColumnMapping()
    return ColumnMapping.model_validate_json(Path(path).read_text(encoding="utf-8"))


def cmd_init_db(settings: Settings, _: argparse.Namespace) -> int:
    open_db(settings.db_path).close()
    print(f"database ready at {settings.db_path}")
    return 0


def cmd_generate_token(_: Settings | None, __: argparse.Namespace) -> int:
    print(secrets.token_urlsafe(32))
    return 0


def cmd_generate_key(_: Settings | None, __: argparse.Namespace) -> int:
    print(generate_key())
    return 0


def cmd_add_account(settings: Settings, args: argparse.Namespace) -> int:
    conn = open_db(settings.db_path)
    try:
        account = create_account(
            conn,
            AccountCreate(
                name=args.name,
                type=args.type,
                institution=args.institution or "",
                last4=args.last4,
                opening_balance=Decimal(args.opening_balance),
            ),
            cipher=None,
        )
    finally:
        conn.close()
    print(f"account {account.id}: {account.name}")
    return 0


def cmd_import_csv(settings: Settings, args: argparse.Namespace) -> int:
    conn = open_db(settings.db_path)
    try:
        account = find_account_by_name(conn, args.account)
        if account is None:
            print(f"no account named {args.account!r}; create it with add-account", file=sys.stderr)
            return 1
        result = import_csv(
            conn,
            account_id=account.id,
            content=Path(args.file).read_text(encoding="utf-8-sig"),
            mapping=_read_mapping(args.mapping),
            filename=Path(args.file).name,
            classifier=_classifier(settings),
            threshold=settings.confidence_threshold,
            actor=ACTOR,
        )
    finally:
        conn.close()
    print(
        f"rows={result.rows} inserted={result.inserted} duplicates={result.duplicates} "
        f"by_rule={result.categorised_by_rule} by_classifier={result.categorised_by_classifier} "
        f"needs_review={result.needs_review}"
    )
    return 0


def _read_holdings(path: Path) -> tuple[list[HoldingIn], list[PriceIn]]:
    holdings: list[HoldingIn] = []
    prices: list[PriceIn] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            holdings.append(HoldingIn(ticker=row["ticker"], quantity=row["quantity"], avg_cost=row["avg_cost"]))
            if row.get("price"):
                prices.append(PriceIn(ticker=row["ticker"], price=row["price"]))
    return holdings, prices


def cmd_import_holdings(settings: Settings, args: argparse.Namespace) -> int:
    holdings, prices = _read_holdings(Path(args.file))
    conn = open_db(settings.db_path)
    try:
        replace_holdings(conn, PortfolioSnapshot(cash=args.cash, holdings=holdings), ACTOR)
        if prices:
            update_prices(conn, PricesUpdate(prices=prices), ACTOR)
    finally:
        conn.close()
    print(f"holdings={len(holdings)} prices={len(prices)} cash={args.cash}")
    return 0


def cmd_seed_demo(settings: Settings, args: argparse.Namespace) -> int:
    """Load the fictional sample data set described by sample_data/demo.json."""
    base = Path(args.sample_dir)
    demo = json.loads((base / "demo.json").read_text(encoding="utf-8"))
    conn = open_db(settings.db_path)
    try:
        for spec in demo["accounts"]:
            if find_account_by_name(conn, spec["name"]) is None:
                create_account(conn, AccountCreate.model_validate(spec), cipher=None)

        def category_id(name: str) -> int:
            category = find_category(conn, name)
            if category is None:
                raise FinanceError(f"unknown category in demo data: {name}")
            return category.id

        # Re-running the seed is harmless: existing rules and goals are kept as they are.
        for rule in demo["rules"]:
            with suppress(ConflictError):
                create_rule(
                    conn,
                    RuleCreate(
                        pattern=rule["pattern"],
                        match_type=rule.get("match_type", "contains"),
                        category_id=category_id(rule["category"]),
                    ),
                )
        for budget in demo["budgets"]:
            for month in budget["months"]:
                set_budget(
                    conn,
                    BudgetSet(category_id=category_id(budget["category"]), month=month, amount=budget["amount"]),
                )
        for goal in demo["goals"]:
            with suppress(ConflictError):
                create_goal(conn, GoalCreate.model_validate(goal))
        classifier = _classifier(settings)
        for item in demo["imports"]:
            account = find_account_by_name(conn, item["account"])
            if account is None:
                raise FinanceError(f"unknown account in demo data: {item['account']}")
            mapping = _read_mapping(str(base / item["mapping"])) if item.get("mapping") else ColumnMapping()
            result = import_csv(
                conn,
                account_id=account.id,
                content=(base / item["file"]).read_text(encoding="utf-8-sig"),
                mapping=mapping,
                filename=item["file"],
                classifier=classifier,
                threshold=settings.confidence_threshold,
                actor=ACTOR,
            )
            print(
                f"{item['file']}: inserted={result.inserted} duplicates={result.duplicates} "
                f"needs_review={result.needs_review}"
            )
        holdings, prices = _read_holdings(base / demo["portfolio"]["holdings"])
        replace_holdings(conn, PortfolioSnapshot(cash=demo["portfolio"]["cash"], holdings=holdings), ACTOR)
        if prices:
            update_prices(conn, PricesUpdate(prices=prices), ACTOR)
        set_targets(
            conn,
            TargetsUpdate.model_validate({"targets": demo["portfolio"]["targets"]}),
            settings.limits,
            ACTOR,
        )
    finally:
        conn.close()
    print("demo data loaded")
    return 0


def cmd_verify_audit(settings: Settings, _: argparse.Namespace) -> int:
    conn = open_db(settings.db_path)
    try:
        report = audit.verify_chain(conn)
    finally:
        conn.close()
    if report.ok:
        print(f"audit chain OK: {report.entries} entries, head {report.head_hash}")
        return 0
    print(f"audit chain BROKEN: {report.error}", file=sys.stderr)
    return 2


def cmd_serve(settings: Settings, args: argparse.Namespace) -> int:
    import uvicorn  # noqa: PLC0415 - only needed for this command

    from finance_agent.api.app import create_app  # noqa: PLC0415

    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="finance_agent.cli", description="Personal finance agent")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="create the SQLite database and tables")
    sub.add_parser("generate-token", help="print a new random API bearer token")
    sub.add_parser("generate-key", help="print a new random field encryption key")

    add = sub.add_parser("add-account", help="create an account (only the last 4 digits are stored)")
    add.add_argument("--name", required=True)
    add.add_argument("--type", required=True, choices=["chequing", "savings", "credit_card", "cash", "loan", "other"])
    add.add_argument("--institution", default="")
    add.add_argument("--last4")
    add.add_argument("--opening-balance", default="0.00")

    imp = sub.add_parser("import-csv", help="import a CSV statement into an account")
    imp.add_argument("--account", required=True, help="account name")
    imp.add_argument("--file", required=True)
    imp.add_argument("--mapping", help="JSON file with the column mapping")

    hold = sub.add_parser("import-holdings", help="replace holdings from a CSV (ticker,quantity,avg_cost,price)")
    hold.add_argument("--file", required=True)
    hold.add_argument("--cash", required=True, help="cash balance in the investment account")

    seed = sub.add_parser("seed-demo", help="load the fictional sample data set")
    seed.add_argument("--sample-dir", default="sample_data")

    sub.add_parser("verify-audit", help="verify the hash chain of the audit log")

    serve = sub.add_parser("serve", help="run the API and dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


COMMANDS = {
    "init-db": cmd_init_db,
    "add-account": cmd_add_account,
    "import-csv": cmd_import_csv,
    "import-holdings": cmd_import_holdings,
    "seed-demo": cmd_seed_demo,
    "verify-audit": cmd_verify_audit,
    "serve": cmd_serve,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate-token":
        return cmd_generate_token(None, args)
    if args.command == "generate-key":
        return cmd_generate_key(None, args)
    try:
        return COMMANDS[args.command](load_settings(), args)
    except (FinanceError, ValidationError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
