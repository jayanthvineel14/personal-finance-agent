"""Categorisation pipeline: rules, then a classifier, then the review queue.

Network calls to an LLM happen outside any database transaction, so a slow
provider never holds the SQLite write lock.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from finance_agent import audit
from finance_agent.categorization.classifiers import ClassificationRequest, Classifier
from finance_agent.categorization.rules import (
    RuleCreate,
    compile_rules,
    create_rule,
    first_match,
    list_rules,
    suggest_pattern,
)
from finance_agent.common import Actor
from finance_agent.db import transaction
from finance_agent.errors import ConflictError, NotFoundError
from finance_agent.ledger.categories import list_categories
from finance_agent.ledger.transactions import normalise_description
from finance_agent.money import from_cents


@dataclass(frozen=True)
class CategorisationSummary:
    by_rule: int = 0
    by_classifier: int = 0
    needs_review: int = 0


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category_id: int = Field(gt=0)
    create_rule: bool = False
    rule_pattern: str | None = Field(default=None, min_length=2, max_length=200)


def categorise_transactions(
    conn: sqlite3.Connection,
    tx_ids: Iterable[int],
    classifier: Classifier,
    threshold: Decimal,
    actor: Actor,
) -> CategorisationSummary:
    ids = sorted(set(tx_ids))
    if not ids:
        return CategorisationSummary()
    rows = []
    for start in range(0, len(ids), 500):
        chunk = ids[start : start + 500]
        rows.extend(
            conn.execute(
                "SELECT id, description, amount_cents FROM transactions "
                "WHERE category_id IS NULL AND id IN (SELECT value FROM json_each(?))",
                (json.dumps(chunk),),
            ).fetchall()
        )
    rules = compile_rules(list_rules(conn))
    categories = list_categories(conn)
    category_ids = {c.name: c.id for c in categories}
    category_names = [c.name for c in categories]

    by_rule: list[tuple[int, int, int]] = []  # (tx_id, category_id, rule_id)
    unmatched: list[sqlite3.Row] = []
    for row in rows:
        rule = first_match(rules, str(row["description"]))
        if rule is None:
            unmatched.append(row)
        else:
            by_rule.append((int(row["id"]), rule.category_id, rule.rule_id))

    # One classifier request per distinct description keeps LLM calls (and cost) down.
    requests: dict[str, ClassificationRequest] = {}
    for row in unmatched:
        key = normalise_description(str(row["description"]))
        requests.setdefault(
            key,
            ClassificationRequest(
                f"t{len(requests) + 1}", str(row["description"]), from_cents(int(row["amount_cents"]))
            ),
        )
    results = {r.key: r for r in classifier.classify_batch(list(requests.values()), category_names)}

    applied: list[tuple[int, int, str]] = []  # (tx_id, category_id, confidence)
    review: list[tuple[int, int | None, str, str]] = []  # (tx_id, suggestion, confidence, reason)
    for row in unmatched:
        result = results.get(requests[normalise_description(str(row["description"]))].key)
        tx_id = int(row["id"])
        if result is None:
            review.append((tx_id, None, "0", "missing_result"))
            continue
        suggestion = category_ids.get(result.category) if result.category else None
        if suggestion is not None and result.error is None and result.confidence >= threshold:
            applied.append((tx_id, suggestion, str(result.confidence)))
        else:
            reason = result.error or ("low_confidence" if suggestion is not None else "no_category")
            review.append((tx_id, suggestion, str(result.confidence), reason))

    with transaction(conn):
        conn.executemany(
            "UPDATE transactions SET category_id = ?, category_source = 'rule', confidence = NULL, "
            "review_status = 'none' WHERE id = ? AND category_id IS NULL",
            [(category_id, tx_id) for tx_id, category_id, _ in by_rule],
        )
        conn.executemany(
            "UPDATE transactions SET category_id = ?, category_source = ?, confidence = ?, "
            "review_status = 'none' WHERE id = ? AND category_id IS NULL",
            [(category_id, classifier.source, conf, tx_id) for tx_id, category_id, conf in applied],
        )
        conn.executemany(
            "UPDATE transactions SET suggested_category_id = ?, confidence = ?, review_status = 'pending', "
            "review_reason = ? WHERE id = ? AND category_id IS NULL",
            [(suggestion, conf, reason, tx_id) for tx_id, suggestion, conf, reason in review],
        )
        audit.append(
            conn,
            actor.label,
            "categorisation.auto",
            {
                "classifier": classifier.source,
                "threshold": str(threshold),
                "rule": [[tx, cat, rule] for tx, cat, rule in by_rule],
                "classified": [[tx, cat, conf] for tx, cat, conf in applied],
                "review": [[tx, sug, conf, reason] for tx, sug, conf, reason in review],
            },
        )
    return CategorisationSummary(len(by_rule), len(applied), len(review))


def resolve_review(conn: sqlite3.Connection, tx_id: int, decision: ReviewDecision, actor: Actor) -> None:
    """Apply the owner's category choice and optionally remember it as a rule."""
    with transaction(conn):
        row = conn.execute(
            "SELECT id, description, category_id, review_status FROM transactions WHERE id = ?", (tx_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError(f"transaction {tx_id} not found")
        if not conn.execute("SELECT 1 FROM categories WHERE id = ?", (decision.category_id,)).fetchone():
            raise NotFoundError(f"category {decision.category_id} not found")
        previous = row["category_id"]
        conn.execute(
            "UPDATE transactions SET category_id = ?, category_source = 'manual', confidence = NULL, "
            "review_status = CASE WHEN review_status = 'pending' THEN 'resolved' ELSE review_status END "
            "WHERE id = ?",
            (decision.category_id, tx_id),
        )
        rule_id = None
        if decision.create_rule:
            pattern = decision.rule_pattern or suggest_pattern(str(row["description"]))
            try:
                rule_id = create_rule(
                    conn, RuleCreate(pattern=pattern, match_type="contains", category_id=decision.category_id)
                ).id
            except ConflictError:
                rule_id = None
        audit.append(
            conn,
            actor.label,
            "categorisation.manual",
            {"transaction_id": tx_id, "from": previous, "to": decision.category_id, "rule_id": rule_id},
        )
