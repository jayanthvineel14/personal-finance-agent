from __future__ import annotations

import sqlite3
from decimal import Decimal

import pytest
from pydantic import ValidationError

from finance_agent.categorization.classifiers import OfflineClassifier
from finance_agent.common import Actor
from finance_agent.errors import NotFoundError, ValidationFailed
from finance_agent.ledger.accounts import Account, get_account
from finance_agent.ledger.importer import ColumnMapping, ImportResult, import_csv
from finance_agent.ledger.transactions import list_transactions

from .conftest import SAMPLE_DIR

CSV = """Date,Description,Amount
2026-10-01,PAYROLL DIRECT DEPOSIT,2500.00
2026-10-02,BEAN THERE CAFE,-5.75
2026-10-02,BEAN THERE CAFE,-5.75
2026-10-03,GREENLEAF GROCERS #212,-80.10
"""


def _import(
    conn: sqlite3.Connection, account: Account, content: str, mapping: ColumnMapping | None = None
) -> ImportResult:
    return import_csv(
        conn,
        account_id=account.id,
        content=content,
        mapping=mapping or ColumnMapping(),
        filename="test.csv",
        classifier=OfflineClassifier(),
        threshold=Decimal("0.8"),
        actor=Actor.system("test"),
    )


def test_import_inserts_rows_and_updates_balance(conn: sqlite3.Connection, account: Account) -> None:
    result = _import(conn, account, CSV)
    assert (result.rows, result.inserted, result.duplicates) == (4, 4, 0)
    # Opening 100.00 + 2500.00 - 5.75 - 5.75 - 80.10
    assert get_account(conn, account.id).balance == Decimal("2508.40")


def test_reimport_is_idempotent_and_keeps_same_day_duplicates(conn: sqlite3.Connection, account: Account) -> None:
    _import(conn, account, CSV)
    again = _import(conn, account, CSV)
    assert (again.inserted, again.duplicates) == (0, 4)
    coffees = [t for t in list_transactions(conn) if "CAFE" in t.description]
    assert len(coffees) == 2, "two identical coffees on one day are two real purchases"


def test_overlapping_statement_only_adds_new_lines(conn: sqlite3.Connection, account: Account) -> None:
    _import(conn, account, CSV)
    overlap = "Date,Description,Amount\n2026-10-03,Greenleaf Grocers  #212,-80.10\n2026-10-04,NEW SHOP,-10.00\n"
    result = _import(conn, account, overlap)
    assert (result.inserted, result.duplicates) == (1, 1), "description is normalised before hashing"


def test_debit_credit_mapping_and_date_format(conn: sqlite3.Connection, account: Account) -> None:
    content = "Transaction Date,Merchant,Debit,Credit\n10/05/2026,BOOKSTORE,42.00,\n10/06/2026,REFUND,,12.00\n"
    mapping = ColumnMapping(
        date_column="Transaction Date",
        description_column="Merchant",
        debit_column="Debit",
        credit_column="Credit",
        date_format="%m/%d/%Y",
    )
    _import(conn, account, content, mapping)
    amounts = {t.description: t.amount for t in list_transactions(conn)}
    assert amounts == {"BOOKSTORE": Decimal("-42.00"), "REFUND": Decimal("12.00")}


def test_invert_sign_for_card_statements(conn: sqlite3.Connection, account: Account) -> None:
    _import(conn, account, "Date,Description,Amount\n2026-10-05,SHOP,25.00\n", ColumnMapping(invert_sign=True))
    assert list_transactions(conn)[0].amount == Decimal("-25.00")


def test_byte_order_mark_and_blank_lines_are_ignored(conn: sqlite3.Connection, account: Account) -> None:
    content = "\ufeffDate,Description,Amount\n2026-10-01,SHOP,-3.00\n\n"
    assert _import(conn, account, content).inserted == 1


def test_bad_row_rejects_whole_file(conn: sqlite3.Connection, account: Account) -> None:
    content = CSV + "2026-13-01,BAD DATE,-1.00\n2026-10-04,BAD AMOUNT,12.345\n"
    with pytest.raises(ValidationFailed) as info:
        _import(conn, account, content)
    assert len(info.value.details) == 2
    assert "line 6" in info.value.details[0]
    assert list_transactions(conn) == [], "nothing is written when any row fails"


def test_missing_column_is_reported(conn: sqlite3.Connection, account: Account) -> None:
    with pytest.raises(ValidationFailed) as info:
        _import(conn, account, "Date,Memo,Amount\n2026-10-01,x,1.00\n")
    assert info.value.details == ["missing column: Description"]


def test_unknown_account(conn: sqlite3.Connection, account: Account) -> None:
    ghost = account.model_copy(update={"id": 999})
    with pytest.raises(NotFoundError):
        _import(conn, ghost, CSV)


def test_mapping_validation() -> None:
    with pytest.raises(ValidationError):
        ColumnMapping(amount_column="Amount", debit_column="Debit", credit_column="Credit")
    with pytest.raises(ValidationError):
        ColumnMapping(debit_column="Debit")
    with pytest.raises(ValidationError):
        ColumnMapping(date_format="%s")
    assert ColumnMapping().amount_column == "Amount"


def test_sample_statements_import_cleanly(conn: sqlite3.Connection, account: Account) -> None:
    october = (SAMPLE_DIR / "statements" / "northwind_chequing_2026-10.csv").read_text()
    november = (SAMPLE_DIR / "statements" / "northwind_chequing_2026-11.csv").read_text()
    first = _import(conn, account, october)
    second = _import(conn, account, november)
    assert first.duplicates == 0
    assert second.duplicates == 2, "the November statement repeats the last two October lines"
