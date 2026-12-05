from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from pydantic import BaseModel, ValidationError

from finance_agent.common import add_months, month_bounds, months_between
from finance_agent.money import (
    Money,
    MoneyError,
    ceil_cents,
    floor_quantity,
    fmt_money,
    from_cents,
    parse_amount,
    percent,
    round_cents,
    to_cents,
    to_decimal,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12.34", "12.34"),
        ("-12.34", "-12.34"),
        ("$1,234.56", "1234.56"),
        ("(45.00)", "-45.00"),
        ("45.00-", "-45.00"),
        ("+7", "7"),
        (" 0.10 ", "0.10"),
    ],
)
def test_parse_amount_accepts_statement_formats(text: str, expected: str) -> None:
    assert parse_amount(text) == Decimal(expected)


@pytest.mark.parametrize("text", ["", "abc", "12.345", "1e5", "NaN", "12..3", "1,2,3.4.5"])
def test_parse_amount_rejects_garbage_and_sub_cent_values(text: str) -> None:
    with pytest.raises(MoneyError):
        parse_amount(text)


def test_floats_are_refused_everywhere() -> None:
    with pytest.raises(MoneyError):
        to_decimal(0.1)
    with pytest.raises(MoneyError):
        to_decimal(True)

    class Model(BaseModel):
        amount: Money

    with pytest.raises(ValidationError):
        Model(amount=0.1)
    assert Model(amount="0.10").amount == Decimal("0.10")
    assert Model(amount=5).amount == Decimal(5)
    with pytest.raises(ValidationError):
        Model(amount="0.001")


def test_cents_round_trip_is_exact() -> None:
    for value in ["0.01", "0.10", "19.99", "-1234567.89", "0.00"]:
        assert from_cents(to_cents(Decimal(value))) == Decimal(value)
    # 0.1 + 0.2 is exactly 0.3 with Decimal, unlike binary floats.
    assert to_cents(Decimal("0.1") + Decimal("0.2")) == 30


def test_to_cents_refuses_silent_rounding() -> None:
    with pytest.raises(MoneyError):
        to_cents(Decimal("1.005"))


def test_rounding_helpers() -> None:
    assert round_cents(Decimal("1.005")) == Decimal("1.01")
    assert round_cents(Decimal("-1.005")) == Decimal("-1.01")
    assert ceil_cents(Decimal("10.001")) == Decimal("10.01")
    assert floor_quantity(Decimal("8.99"), fractional=False) == Decimal(8)
    assert floor_quantity(Decimal("8.9999999"), fractional=True) == Decimal("8.999999")
    assert floor_quantity(Decimal("-1"), fractional=False) == Decimal(0)
    assert percent(Decimal("1"), Decimal("3")) == Decimal("33.3")
    assert percent(Decimal("1"), Decimal("0")) is None


def test_fmt_money() -> None:
    assert fmt_money(Decimal("1234.5")) == "$1,234.50"
    assert fmt_money(Decimal("-0.5")) == "-$0.50"


def test_month_helpers() -> None:
    assert month_bounds("2026-12") == ("2026-12-01", "2027-01-01")
    assert month_bounds("2026-02") == ("2026-02-01", "2026-03-01")
    assert add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)
    assert add_months(date(2026, 11, 15), 3) == date(2027, 2, 15)
    assert months_between(date(2026, 12, 5), date(2027, 6, 1)) == 5
    assert months_between(date(2026, 12, 5), date(2027, 6, 5)) == 6
    assert months_between(date(2026, 12, 5), date(2026, 1, 1)) == 0
