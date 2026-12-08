"""SQLite WAL persistence primitives and unwritable-path memory fallback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS vault_config_state (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    config_hash TEXT NOT NULL,
    edition_epoch INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sop_editions (
    sop_id TEXT PRIMARY KEY,
    sop_family TEXT NOT NULL,
    version_seq INTEGER NOT NULL,
    title TEXT NOT NULL,
    station_id TEXT NOT NULL,
    dome_bay TEXT NOT NULL,
    subsystem TEXT NOT NULL,
    required_clearance TEXT NOT NULL,
    status TEXT NOT NULL,
    supersedes_id TEXT,
    superseded_by_id TEXT,
    effective_start TEXT NOT NULL,
    effective_end TEXT NOT NULL,
    clauses_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shutter_cite_ledger (
    entry_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    station_id TEXT NOT NULL,
    engineer_role TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    cited_clauses_json TEXT NOT NULL,
    blocked_obsolete_json TEXT NOT NULL,
    pruned_acl_json TEXT NOT NULL,
    abstained INTEGER NOT NULL,
    refusal_reason TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class DatabaseBinding:
    """Metadata describing the active SQLite WAL or degraded memory connection."""

    requested_path: str
    effective_path: str
    wal_enabled: bool
    degraded_mode: bool
    fallback_reason: str


class DomeWalDatabase:
    """Thread-safe SQLite WAL manager with BEGIN IMMEDIATE locking and fallback."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.requested_path = str(db_path)
        self.degraded_mode = False
        self.fallback_reason = ""
        self.effective_path = self.requested_path
        self.wal_enabled = False
        self._conn = self._open_connection(self.requested_path)
        self._initialize_schema()

    def _open_connection(self, target: str) -> sqlite3.Connection:
        if target == ":memory:":
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            return conn
        target_path = Path(target)
        try:
            if target_path.exists() and target_path.is_dir():
                raise OSError(f"Target database path is a directory: {target_path}")
            for ancestor in target_path.parents:
                if ancestor.exists() and ancestor.is_file():
                    raise OSError(f"Parent path component is a regular file: {ancestor}")
            target_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(target_path),
                timeout=5.0,
                check_same_thread=False,
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
            mode_row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            self.wal_enabled = bool(mode_row and str(mode_row[0]).lower() == "wal")
            return conn
        except (OSError, sqlite3.Error) as exc:
            self.degraded_mode = True
            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            self.effective_path = ":memory:"
            self.wal_enabled = False
            fallback = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            fallback.row_factory = sqlite3.Row
            return fallback

    def _initialize_schema(self) -> None:
        with self.begin_immediate() as cur:
            cur.executescript(SCHEMA_DDL)

    @property
    def binding(self) -> DatabaseBinding:
        return DatabaseBinding(
            requested_path=self.requested_path,
            effective_path=self.effective_path,
            wal_enabled=self.wal_enabled,
            degraded_mode=self.degraded_mode,
            fallback_reason=self.fallback_reason,
        )

    @contextmanager
    def begin_immediate(self) -> Iterator[sqlite3.Cursor]:
        """Execute statements inside an explicit BEGIN IMMEDIATE write transaction."""
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            yield cur
        except Exception:
            if self._conn.in_transaction:
                cur.execute("ROLLBACK;")
            cur.close()
            raise
        else:
            if self._conn.in_transaction:
                cur.execute("COMMIT;")
            cur.close()

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        cur = self._conn.execute(sql, params)
        rows = cur.fetchall()
        cur.close()
        return rows

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        cur = self._conn.execute(sql, params)
        row = cur.fetchone()
        cur.close()
        return row

    def compute_catalog_digest(self) -> str:
        """Compute deterministic SHA-256 fingerprint of all stored SOP editions."""
        rows = self.query_all(
            """
            SELECT sop_id, sop_family, version_seq, station_id, dome_bay,
                   subsystem, required_clearance, status, supersedes_id,
                   superseded_by_id, effective_start, effective_end, clauses_json
            FROM sop_editions
            ORDER BY sop_id ASC
            """
        )
        payload = [dict(row) for row in rows]
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    def close(self) -> None:
        self._conn.close()
