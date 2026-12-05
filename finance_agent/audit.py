"""Append-only, hash-chained audit log.

Each entry stores the SHA-256 of its predecessor, and its own hash covers that
link plus every field of the entry. SQLite triggers reject UPDATE and DELETE, and
``verify_chain`` recomputes the chain to detect edits made around the triggers
(for example with another tool that drops them). Recording the head hash
somewhere else from time to time also detects truncation of the newest entries.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from finance_agent.db import iso_now, transaction

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    ts: str
    actor: str
    action: str
    details: dict[str, Any]
    prev_hash: str
    hash: str


@dataclass(frozen=True)
class ChainReport:
    ok: bool
    entries: int
    head_hash: str
    error: str | None = None
    broken_at_seq: int | None = None


def _canonical(details: Mapping[str, Any]) -> str:
    return json.dumps(details, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _entry_hash(prev_hash: str, seq: int, ts: str, actor: str, action: str, details_json: str) -> str:
    material = json.dumps([prev_hash, seq, ts, actor, action, details_json], separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def append(conn: sqlite3.Connection, actor: str, action: str, details: Mapping[str, Any]) -> AuditEntry:
    """Add an entry. Joins the caller's transaction so the record commits with the change."""
    details_json = _canonical(details)
    with transaction(conn):
        last = conn.execute("SELECT seq, hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        prev_hash = str(last["hash"]) if last else GENESIS_HASH
        seq = int(last["seq"]) + 1 if last else 1
        ts = iso_now()
        entry_hash = _entry_hash(prev_hash, seq, ts, actor, action, details_json)
        conn.execute(
            "INSERT INTO audit_log (seq, ts, actor, action, details_json, prev_hash, hash) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (seq, ts, actor, action, details_json, prev_hash, entry_hash),
        )
    return AuditEntry(seq, ts, actor, action, json.loads(details_json), prev_hash, entry_hash)


def verify_chain(conn: sqlite3.Connection) -> ChainReport:
    expected_prev = GENESIS_HASH
    expected_seq = 1
    count = 0
    rows = conn.execute("SELECT seq, ts, actor, action, details_json, prev_hash, hash FROM audit_log ORDER BY seq")
    for row in rows:
        seq = int(row["seq"])
        if seq != expected_seq:
            return ChainReport(False, count, expected_prev, f"missing entry before seq {seq}", seq)
        if row["prev_hash"] != expected_prev:
            return ChainReport(False, count, expected_prev, f"broken link at seq {seq}", seq)
        recomputed = _entry_hash(
            str(row["prev_hash"]),
            seq,
            str(row["ts"]),
            str(row["actor"]),
            str(row["action"]),
            str(row["details_json"]),
        )
        if recomputed != row["hash"]:
            return ChainReport(False, count, expected_prev, f"entry {seq} was modified", seq)
        expected_prev = recomputed
        expected_seq += 1
        count += 1
    return ChainReport(True, count, expected_prev)


def recent(conn: sqlite3.Connection, limit: int = 50) -> list[AuditEntry]:
    rows = conn.execute(
        "SELECT seq, ts, actor, action, details_json, prev_hash, hash FROM audit_log ORDER BY seq DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [
        AuditEntry(
            int(r["seq"]),
            str(r["ts"]),
            str(r["actor"]),
            str(r["action"]),
            json.loads(r["details_json"]),
            str(r["prev_hash"]),
            str(r["hash"]),
        )
        for r in rows
    ]
