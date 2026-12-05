from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pytest

from finance_agent import audit
from finance_agent.api.security import RateLimiter
from finance_agent.config import Settings
from finance_agent.crypto import DecryptionError, FieldCipher, generate_key, note_context
from finance_agent.errors import ConfigError
from finance_agent.ledger.accounts import Account
from finance_agent.ledger.transactions import TransactionCreate, create_manual_transaction, get_transaction
from finance_agent.redaction import redact, redact_data

from .conftest import make_settings

# --- PII redaction ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("E-TRANSFER TO jordan.lee@example.com", "E-TRANSFER TO [EMAIL]"),
        ("Contact J.Doe+bank@mail.example.co.uk today", "Contact [EMAIL] today"),
        ("Call 416-555-0199 now", "Call [PHONE] now"),
        ("Call (416) 555-0199", "Call [PHONE]"),
        ("Call +1 416 555 0199", "Call [PHONE]"),
        ("Card 4111 1111 1111 1111 declined", "Card [ACCOUNT_NUMBER] declined"),
        ("Card 4111-1111-1111-1111", "Card [ACCOUNT_NUMBER]"),
        ("ACCT 0047712093", "ACCT [ACCOUNT_NUMBER]"),
        ("transit 12345-003-1234567", "transit [ACCOUNT_NUMBER]"),
        ("SIN 046 454 286", "SIN [ACCOUNT_NUMBER]"),
    ],
)
def test_redaction_masks_pii(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "GREENLEAF GROCERS #212 TORONTO",
        "posted 2026-10-05 for 12345.67",
        "VISA ****1234",
        "order 123456 at 10:30",
        '{"amount": "-1850.00", "date": "2026-11-01"}',
        "2026-10-01 2026-10-31",
    ],
)
def test_redaction_keeps_dates_amounts_and_short_numbers(text: str) -> None:
    assert redact(text) == text


def test_redact_data_keeps_json_structure() -> None:
    data = {"a": ["mail me at x@y.com", 12345678], "b": {"c": "acct 0047712093"}, "d": None}
    assert redact_data(data) == {"a": ["mail me at [EMAIL]", 12345678], "b": {"c": "acct [ACCOUNT_NUMBER]"}, "d": None}


# --- Encryption at rest ----------------------------------------------------------------------


def test_encryption_round_trip_and_nonce_uniqueness(cipher: FieldCipher) -> None:
    context = note_context("transactions", 7)
    first = cipher.encrypt("reimbursable: team lunch", context)
    second = cipher.encrypt("reimbursable: team lunch", context)
    assert first != second, "a fresh nonce is used for every value"
    assert first.startswith("v1:")
    assert "team lunch" not in first
    assert cipher.decrypt(first, context) == "reimbursable: team lunch"


def test_ciphertext_is_bound_to_its_row_and_key(cipher: FieldCipher) -> None:
    token = cipher.encrypt("secret note", note_context("transactions", 1))
    with pytest.raises(DecryptionError):
        cipher.decrypt(token, note_context("transactions", 2))
    with pytest.raises(DecryptionError):
        FieldCipher.from_b64(generate_key()).decrypt(token, note_context("transactions", 1))
    tampered = token[:-4] + ("AAAA" if not token.endswith("AAAA") else "BBBB")
    with pytest.raises(DecryptionError):
        cipher.decrypt(tampered, note_context("transactions", 1))
    with pytest.raises(DecryptionError):
        cipher.decrypt("plaintext", note_context("transactions", 1))


def test_bad_keys_are_rejected() -> None:
    with pytest.raises(ConfigError):
        FieldCipher(b"short")
    with pytest.raises(ConfigError):
        FieldCipher.from_b64("not base64!!")


def test_notes_are_stored_encrypted(conn: sqlite3.Connection, account: Account, cipher: FieldCipher) -> None:
    tx_id = create_manual_transaction(
        conn,
        TransactionCreate(
            account_id=account.id,
            posted_on=date(2026, 11, 2),
            description="DENTIST",
            amount="-80.00",
            notes="claim with insurer, policy 77-1234",
        ),
        cipher,
    )
    raw = conn.execute("SELECT notes_enc FROM transactions WHERE id = ?", (tx_id,)).fetchone()["notes_enc"]
    assert "insurer" not in raw
    assert get_transaction(conn, tx_id, cipher).notes == "claim with insurer, policy 77-1234"


# --- Audit log -------------------------------------------------------------------------------


def _fill_audit(conn: sqlite3.Connection) -> None:
    for i in range(5):
        audit.append(conn, "owner:api-token", "test.event", {"n": i, "note": "café"})


def test_audit_chain_verifies(conn: sqlite3.Connection) -> None:
    _fill_audit(conn)
    report = audit.verify_chain(conn)
    assert report.ok
    assert report.entries == 5
    assert report.head_hash == audit.recent(conn, 1)[0].hash


def test_audit_log_is_append_only(conn: sqlite3.Connection) -> None:
    _fill_audit(conn)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE audit_log SET actor = 'mallory' WHERE seq = 2")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM audit_log WHERE seq = 2")


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("UPDATE audit_log SET details_json = '{\"n\":99}' WHERE seq = 3", "entry 3 was modified"),
        ("UPDATE audit_log SET actor = 'mallory' WHERE seq = 1", "entry 1 was modified"),
        ("DELETE FROM audit_log WHERE seq = 3", "missing entry before seq 4"),
        ("UPDATE audit_log SET prev_hash = hash WHERE seq = 4", "broken link at seq 4"),
    ],
)
def test_audit_tampering_is_detected(conn: sqlite3.Connection, tamper: str, message: str) -> None:
    _fill_audit(conn)
    # An attacker with raw file access can drop the triggers; the hash chain still catches it.
    conn.execute("DROP TRIGGER audit_log_no_update")
    conn.execute("DROP TRIGGER audit_log_no_delete")
    conn.execute(tamper)
    report = audit.verify_chain(conn)
    assert not report.ok
    assert report.error == message


# --- Rate limiting and configuration --------------------------------------------------------


def test_rate_limiter_token_bucket() -> None:
    now = [0.0]
    limiter = RateLimiter(per_minute=3, clock=lambda: now[0])
    assert [limiter.allow("a")[0] for _ in range(4)] == [True, True, True, False]
    assert limiter.allow("b")[0], "keys are independent"
    allowed, wait = limiter.allow("a")
    assert not allowed
    assert wait == pytest.approx(20.0)
    now[0] += 20.0
    assert limiter.allow("a")[0]


def test_config_validation(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="at least 32"):
        make_settings(tmp_path, FINANCE_AGENT_TOKEN="short")
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        make_settings(tmp_path, LLM_PROVIDER="anthropic")
    with pytest.raises(ConfigError, match="MAX_ORDER_NOTIONAL"):
        make_settings(tmp_path, MAX_ORDER_NOTIONAL="6000", MAX_DAILY_NOTIONAL="5000")
    with pytest.raises(ConfigError, match="invalid ticker"):
        make_settings(tmp_path, ALLOWED_TICKERS="VTI,DROP TABLE")
    with pytest.raises(ConfigError, match="true or false"):
        make_settings(tmp_path, LIVE_TRADING="maybe")
    settings = make_settings(tmp_path, ALLOWED_TICKERS=" vti, xeqt ", ALLOW_FRACTIONAL_SHARES="yes")
    assert settings.limits.allowed_tickers == frozenset({"VTI", "XEQT"})
    assert settings.limits.allow_fractional is True


def test_secrets_are_not_in_settings_repr(settings: Settings) -> None:
    text = repr(settings)
    assert settings.api_token is not None
    assert settings.api_token not in text
    assert settings.encryption_key is not None
    assert settings.encryption_key not in text
