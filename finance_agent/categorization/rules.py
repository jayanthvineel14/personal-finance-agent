"""User-defined categorisation rules. They always run before any classifier."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from finance_agent.db import iso_now, transaction
from finance_agent.errors import ConflictError, NotFoundError
from finance_agent.ledger.transactions import normalise_description

MatchType = Literal["contains", "regex"]
MAX_PATTERN_LENGTH = 200


class RuleCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    pattern: str = Field(min_length=2, max_length=MAX_PATTERN_LENGTH)
    match_type: MatchType = "contains"
    category_id: int = Field(gt=0)
    priority: int = Field(default=100, ge=0, le=10_000)

    @model_validator(mode="after")
    def _regex_compiles(self) -> RuleCreate:
        if self.match_type == "regex":
            try:
                re.compile(self.pattern, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"invalid regular expression: {exc}") from exc
        return self


class Rule(BaseModel):
    id: int
    pattern: str
    match_type: MatchType
    category_id: int
    category: str
    priority: int


@dataclass(frozen=True)
class CompiledRule:
    """``contains`` rules match whole words of the normalised description; regex rules see the raw text."""

    rule_id: int
    category_id: int
    phrase: str | None = None
    regex: re.Pattern[str] | None = None

    def matches(self, description: str) -> bool:
        if self.regex is not None:
            return self.regex.search(description) is not None
        return f" {self.phrase} " in f" {normalise_description(description)} "


def list_rules(conn: sqlite3.Connection) -> list[Rule]:
    rows = conn.execute(
        "SELECT r.id, r.pattern, r.match_type, r.category_id, c.name AS category, r.priority "
        "FROM category_rules r JOIN categories c ON c.id = r.category_id ORDER BY r.priority, r.id"
    ).fetchall()
    return [
        Rule(
            id=int(r["id"]),
            pattern=str(r["pattern"]),
            match_type=r["match_type"],
            category_id=int(r["category_id"]),
            category=str(r["category"]),
            priority=int(r["priority"]),
        )
        for r in rows
    ]


def compile_rules(rules: list[Rule]) -> list[CompiledRule]:
    compiled = []
    for rule in rules:
        if rule.match_type == "regex":
            compiled.append(CompiledRule(rule.id, rule.category_id, regex=re.compile(rule.pattern, re.IGNORECASE)))
        elif phrase := normalise_description(rule.pattern):
            compiled.append(CompiledRule(rule.id, rule.category_id, phrase=phrase))
    return compiled


def suggest_pattern(description: str, words: int = 2) -> str:
    """A reusable ``contains`` pattern: the first words of the merchant name, without store numbers."""
    tokens = [t for t in normalise_description(description).split() if not any(ch.isdigit() for ch in t)]
    return " ".join(tokens[:words]) or normalise_description(description)


def first_match(rules: list[CompiledRule], description: str) -> CompiledRule | None:
    return next((rule for rule in rules if rule.matches(description)), None)


def create_rule(conn: sqlite3.Connection, data: RuleCreate) -> Rule:
    with transaction(conn):
        if not conn.execute("SELECT 1 FROM categories WHERE id = ?", (data.category_id,)).fetchone():
            raise NotFoundError(f"category {data.category_id} not found")
        if conn.execute(
            "SELECT 1 FROM category_rules WHERE pattern = ? AND match_type = ?",
            (data.pattern, data.match_type),
        ).fetchone():
            raise ConflictError("an identical rule already exists")
        cur = conn.execute(
            "INSERT INTO category_rules (pattern, match_type, category_id, priority, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (data.pattern, data.match_type, data.category_id, data.priority, iso_now()),
        )
    rule_id = int(cur.lastrowid or 0)
    return next(rule for rule in list_rules(conn) if rule.id == rule_id)


def delete_rule(conn: sqlite3.Connection, rule_id: int) -> None:
    with transaction(conn):
        cur = conn.execute("DELETE FROM category_rules WHERE id = ?", (rule_id,))
        if cur.rowcount == 0:
            raise NotFoundError(f"rule {rule_id} not found")
