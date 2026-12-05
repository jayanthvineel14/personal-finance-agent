"""CSV statement import with a configurable column mapping.

The import is all-or-nothing: if any row fails to parse, nothing is written and
the caller gets the list of bad rows. Re-importing a file, or a statement that
overlaps one already imported, inserts only the lines that are new.
"""

from __future__ import annotations

import csv
import hashlib
import io
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from finance_agent import audit
from finance_agent.categorization.classifiers import Classifier
from finance_agent.categorization.service import categorise_transactions
from finance_agent.common import Actor
from finance_agent.db import iso_now, transaction
from finance_agent.errors import NotFoundError, ValidationFailed
from finance_agent.ledger.transactions import clean_description, dedupe_hash, normalise_description
from finance_agent.money import MoneyError, parse_amount, to_cents

MAX_IMPORT_BYTES = 5 * 1024 * 1024
MAX_IMPORT_ROWS = 50_000
MAX_REPORTED_ERRORS = 20
_BOM = "\ufeff"  # byte order mark some banks put at the start of exports
_ALLOWED_DATE_FORMATS = frozenset({"%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y", "%b %d, %Y"})


class ColumnMapping(BaseModel):
    """Which CSV columns hold the date, description and amount.

    Use either a single signed ``amount_column`` or a ``debit_column`` (money out)
    plus a ``credit_column`` (money in). ``invert_sign`` flips a single amount
    column for statements that print purchases as positive numbers.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    date_column: str = Field(default="Date", min_length=1, max_length=60)
    description_column: str = Field(default="Description", min_length=1, max_length=60)
    amount_column: str | None = Field(default=None, min_length=1, max_length=60)
    debit_column: str | None = Field(default=None, min_length=1, max_length=60)
    credit_column: str | None = Field(default=None, min_length=1, max_length=60)
    date_format: str = "%Y-%m-%d"
    invert_sign: bool = False
    delimiter: str = Field(default=",", min_length=1, max_length=1)

    @model_validator(mode="after")
    def _check(self) -> ColumnMapping:
        if self.date_format not in _ALLOWED_DATE_FORMATS:
            raise ValueError(f"date_format must be one of {sorted(_ALLOWED_DATE_FORMATS)}")
        split = self.debit_column is not None or self.credit_column is not None
        if split and self.amount_column is not None:
            raise ValueError("use amount_column or debit_column/credit_column, not both")
        if split and (self.debit_column is None or self.credit_column is None):
            raise ValueError("debit_column and credit_column must be given together")
        if not split and self.amount_column is None:
            self.amount_column = "Amount"
        return self


@dataclass(frozen=True)
class ParsedRow:
    line: int
    posted_on: date
    description: str
    amount_cents: int


class ImportResult(BaseModel):
    batch_id: int | None
    rows: int
    inserted: int
    duplicates: int
    categorised_by_rule: int
    categorised_by_classifier: int
    needs_review: int


def _cell(row: dict[str | None, str | list[str] | None], column: str) -> str:
    value = row.get(column)
    return value.strip() if isinstance(value, str) else ""


def parse_csv(content: str, mapping: ColumnMapping) -> list[ParsedRow]:
    if len(content.encode("utf-8")) > MAX_IMPORT_BYTES:
        raise ValidationFailed(f"file is larger than {MAX_IMPORT_BYTES // (1024 * 1024)} MB")
    reader = csv.DictReader(io.StringIO(content.lstrip(_BOM)), delimiter=mapping.delimiter)
    header = [h.strip() for h in (reader.fieldnames or [])]
    reader.fieldnames = header
    required = [mapping.date_column, mapping.description_column]
    required += [c for c in (mapping.amount_column, mapping.debit_column, mapping.credit_column) if c]
    missing = [column for column in required if column not in header]
    if missing:
        raise ValidationFailed("CSV is missing columns", [f"missing column: {m}" for m in missing])

    parsed: list[ParsedRow] = []
    errors: list[str] = []
    for index, row in enumerate(reader, start=2):
        if index - 1 > MAX_IMPORT_ROWS:
            raise ValidationFailed(f"file has more than {MAX_IMPORT_ROWS} rows")
        if not any((v or "").strip() for v in row.values() if isinstance(v, str)):
            continue  # blank line
        try:
            posted_on = datetime.strptime(_cell(row, mapping.date_column), mapping.date_format).date()
            description = clean_description(_cell(row, mapping.description_column))
            if not description:
                raise ValueError("empty description")
            if len(description) > 300:
                raise ValueError("description longer than 300 characters")
            if mapping.amount_column:
                amount = parse_amount(_cell(row, mapping.amount_column))
                if mapping.invert_sign:
                    amount = -amount
            else:
                debit_raw = _cell(row, mapping.debit_column or "")
                credit_raw = _cell(row, mapping.credit_column or "")
                if bool(debit_raw) == bool(credit_raw):
                    raise ValueError("exactly one of debit or credit must be filled")
                amount = -abs(parse_amount(debit_raw)) if debit_raw else abs(parse_amount(credit_raw))
            if amount == Decimal(0):
                raise ValueError("amount is zero")
            parsed.append(ParsedRow(index, posted_on, description, to_cents(amount)))
        except (ValueError, MoneyError) as exc:
            errors.append(f"line {index}: {exc}")
    if errors:
        shown = errors[:MAX_REPORTED_ERRORS]
        if len(errors) > MAX_REPORTED_ERRORS:
            shown.append(f"... and {len(errors) - MAX_REPORTED_ERRORS} more")
        raise ValidationFailed("CSV rows could not be parsed; nothing was imported", shown)
    return parsed


def import_csv(
    conn: sqlite3.Connection,
    *,
    account_id: int,
    content: str,
    mapping: ColumnMapping,
    filename: str,
    classifier: Classifier,
    threshold: Decimal,
    actor: Actor,
) -> ImportResult:
    rows = parse_csv(content, mapping)
    file_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    occurrences: Counter[tuple[date, int, str]] = Counter()
    inserted_ids: list[int] = []
    with transaction(conn):
        if not conn.execute("SELECT 1 FROM accounts WHERE id = ?", (account_id,)).fetchone():
            raise NotFoundError(f"account {account_id} not found")
        batch = conn.execute(
            "INSERT INTO import_batches (account_id, filename, file_sha256, rows_total, rows_inserted, "
            "rows_duplicate, created_at) VALUES (?, ?, ?, ?, 0, 0, ?)",
            (account_id, filename[:200], file_hash, len(rows), iso_now()),
        )
        batch_id = int(batch.lastrowid or 0)
        now = iso_now()
        for row in rows:
            identity = (row.posted_on, row.amount_cents, normalise_description(row.description))
            occurrence = occurrences[identity]
            occurrences[identity] += 1
            cur = conn.execute(
                "INSERT OR IGNORE INTO transactions (account_id, posted_on, description, amount_cents, "
                "dedupe_hash, source, import_batch_id, created_at) VALUES (?, ?, ?, ?, ?, 'csv', ?, ?)",
                (
                    account_id,
                    row.posted_on.isoformat(),
                    row.description,
                    row.amount_cents,
                    dedupe_hash(account_id, row.posted_on, row.amount_cents, row.description, occurrence),
                    batch_id,
                    now,
                ),
            )
            if cur.rowcount == 1:
                inserted_ids.append(int(cur.lastrowid or 0))
        duplicates = len(rows) - len(inserted_ids)
        conn.execute(
            "UPDATE import_batches SET rows_inserted = ?, rows_duplicate = ? WHERE id = ?",
            (len(inserted_ids), duplicates, batch_id),
        )
        audit.append(
            conn,
            actor.label,
            "import.csv",
            {
                "account_id": account_id,
                "batch_id": batch_id,
                "file_sha256": file_hash,
                "rows": len(rows),
                "inserted": len(inserted_ids),
                "duplicates": duplicates,
            },
        )
    summary = categorise_transactions(conn, inserted_ids, classifier, threshold, actor)
    return ImportResult(
        batch_id=batch_id,
        rows=len(rows),
        inserted=len(inserted_ids),
        duplicates=duplicates,
        categorised_by_rule=summary.by_rule,
        categorised_by_classifier=summary.by_classifier,
        needs_review=summary.needs_review,
    )
