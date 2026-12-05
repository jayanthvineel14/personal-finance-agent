from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from finance_agent.cli import main
from finance_agent.crypto import FieldCipher

from .conftest import KEY, SAMPLE_DIR, TOKEN


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)  # keep any developer .env out of the test
    db = tmp_path / "cli.db"
    monkeypatch.setenv("FINANCE_AGENT_DB", str(db))
    monkeypatch.setenv("FINANCE_AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("FIELD_ENCRYPTION_KEY", KEY)
    monkeypatch.setenv("LLM_PROVIDER", "offline")
    return db


def test_generate_token_and_key(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["generate-token"]) == 0
    token = capsys.readouterr().out.strip()
    assert len(token) >= 43
    assert main(["generate-key"]) == 0
    FieldCipher.from_b64(capsys.readouterr().out.strip())


def test_init_import_and_verify(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["init-db"]) == 0
    assert cli_env.exists()
    assert main(["add-account", "--name", "Chequing", "--type", "chequing", "--last4", "4821"]) == 0
    statement = str(SAMPLE_DIR / "statements" / "northwind_chequing_2026-10.csv")
    assert main(["import-csv", "--account", "Chequing", "--file", statement]) == 0
    assert "inserted=16 duplicates=0" in capsys.readouterr().out
    assert main(["import-csv", "--account", "Chequing", "--file", statement]) == 0
    assert "inserted=0 duplicates=16" in capsys.readouterr().out
    assert main(["verify-audit"]) == 0
    assert "audit chain OK" in capsys.readouterr().out


def test_import_errors_are_reported(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["init-db"])
    assert main(["import-csv", "--account", "Nope", "--file", "missing.csv"]) == 1
    assert "no account named" in capsys.readouterr().err
    assert main(["add-account", "--name", "A", "--type", "chequing", "--last4", "12345678"]) == 1
    assert "last4" in capsys.readouterr().err


def test_seed_demo_is_repeatable(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["seed-demo", "--sample-dir", str(SAMPLE_DIR)]) == 0
    assert main(["seed-demo", "--sample-dir", str(SAMPLE_DIR)]) == 0
    out = capsys.readouterr().out
    assert "harbour_visa_2026-10_2026-11.csv: inserted=0 duplicates=31" in out
    conn = sqlite3.connect(cli_env)
    assert conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 3
    assert conn.execute("SELECT COUNT(*) FROM goals").fetchone()[0] == 3
    conn.close()


def test_verify_audit_detects_tampering(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["seed-demo", "--sample-dir", str(SAMPLE_DIR)])
    conn = sqlite3.connect(cli_env)
    conn.execute("DROP TRIGGER audit_log_no_update")
    conn.execute("UPDATE audit_log SET details_json = '{}' WHERE seq = 2")
    conn.commit()
    conn.close()
    assert main(["verify-audit"]) == 2
    assert "entry 2 was modified" in capsys.readouterr().err
