"""Money helpers.

Amounts are ``Decimal`` in memory and integer cents in the database. Floats are
rejected at every entry point so that binary rounding never reaches a balance.
"""

from __future__ import annotations

import re
from decimal import ROUND_CEILING, ROUND_DOWN, ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Annotated

from pydantic import BeforeValidator, Field

CENT = Decimal("0.01")
SHARE_STEP = Decimal("0.000001")
MAX_ABS_AMOUNT = Decimal("1000000000")  # one billion: far above any personal balance

_AMOUNT_RE = re.compile(r"^-?\d+(\.\d{1,2})?$")


class MoneyError(ValueError):
    pass


def to_decimal(value: object) -> Decimal:
    """Convert a str, int or Decimal to Decimal. Floats and bools are refused."""
    if isinstance(value, bool | float):
        raise MoneyError("money must be given as a string or integer, not a float")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, str):
        try:
            result = Decimal(value.strip())
        except InvalidOperation as exc:
            raise MoneyError(f"not a number: {value!r}") from exc
    else:
        raise MoneyError(f"unsupported money type: {type(value).__name__}")
    if not result.is_finite():
        raise MoneyError("money must be finite")
    return result


def parse_amount(text: str) -> Decimal:
    """Parse an amount as it appears on a bank statement.

    Accepts ``1234.56``, ``-1,234.56``, ``$12.00``, ``(12.00)`` (negative) and
    ``12.00-``. More than two decimal places is an error rather than a rounding.
    """
    raw = text.strip()
    if not raw:
        raise MoneyError("empty amount")
    negative = False
    if raw.startswith("(") and raw.endswith(")"):
        negative, raw = True, raw[1:-1].strip()
    if raw.endswith("-"):
        negative, raw = True, raw[:-1].strip()
    if raw.startswith("-"):
        negative, raw = (not negative), raw[1:].strip()
    elif raw.startswith("+"):
        raw = raw[1:].strip()
    raw = raw.replace("$", "").replace(",", "").replace(" ", "")
    if not _AMOUNT_RE.match(raw):
        raise MoneyError(f"invalid amount: {text!r}")
    value = Decimal(raw)
    if abs(value) >= MAX_ABS_AMOUNT:
        raise MoneyError(f"amount out of range: {text!r}")
    return -value if negative else value


def round_cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def ceil_cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_CEILING)


def to_cents(value: Decimal) -> int:
    """Exact conversion to integer cents. Sub-cent precision is an error."""
    quantized = value.quantize(CENT)
    if quantized != value:
        raise MoneyError(f"{value} has more than two decimal places")
    return int(quantized * 100)


def from_cents(cents: int) -> Decimal:
    return (Decimal(cents) / 100).quantize(CENT)


def floor_quantity(value: Decimal, fractional: bool) -> Decimal:
    """Round a share quantity down to a whole share or to the fractional step."""
    step = SHARE_STEP if fractional else Decimal(1)
    return value.quantize(step, rounding=ROUND_DOWN) if value > 0 else Decimal(0)


def percent(part: Decimal, whole: Decimal) -> Decimal | None:
    if whole == 0:
        return None
    return (part * 100 / whole).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


def fmt_money(value: Decimal, currency_symbol: str = "$") -> str:
    """Format for human-readable answers, e.g. ``-$1,234.50``."""
    rounded = round_cents(value)
    sign = "-" if rounded < 0 else ""
    return f"{sign}{currency_symbol}{abs(rounded):,.2f}"


def _reject_float(value: object) -> object:
    if isinstance(value, bool | float):
        raise ValueError('send money as a string, for example "12.34"')
    return value


Money = Annotated[
    Decimal,
    BeforeValidator(_reject_float),
    Field(max_digits=14, decimal_places=2, gt=-MAX_ABS_AMOUNT, lt=MAX_ABS_AMOUNT),
]
PositiveMoney = Annotated[
    Decimal,
    BeforeValidator(_reject_float),
    Field(max_digits=14, decimal_places=2, gt=0, lt=MAX_ABS_AMOUNT),
]
NonNegativeMoney = Annotated[
    Decimal,
    BeforeValidator(_reject_float),
    Field(max_digits=14, decimal_places=2, ge=0, lt=MAX_ABS_AMOUNT),
]
Quantity = Annotated[
    Decimal,
    BeforeValidator(_reject_float),
    Field(max_digits=18, decimal_places=6, ge=0),
]
Price = Annotated[
    Decimal,
    BeforeValidator(_reject_float),
    Field(max_digits=14, decimal_places=4, gt=0),
]
