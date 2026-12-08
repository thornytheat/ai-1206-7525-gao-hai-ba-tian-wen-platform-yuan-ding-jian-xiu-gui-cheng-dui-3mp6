"""SHA-256 hash-chained citation ledger, config_hash cache, and atomic export."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from observatory_dome_rag.dome_wal_db import DomeWalDatabase

from .contracts import (
    AtomicExportReceipt,
    LedgerEntryRecord,
    LedgerPreInsertDecision,
    LedgerVerificationResult,
)

GENESIS_HASH = "0" * 64


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_entry_hash(
    request_id: str,
    station_id: str,
    engineer_role: str,
    config_hash: str,
    cited_clauses: Sequence[str],
    blocked_obsolete: Sequence[str],
    pruned_acl: Sequence[str],
    abstained: bool,
    refusal_reason: str,
    prev_hash: str,
    created_at: str,
) -> str:
    payload = {
        "request_id": request_id,
        "station_id": station_id,
        "engineer_role": engineer_role,
        "config_hash": config_hash,
        "cited_clauses": list(cited_clauses),
        "blocked_obsolete": list(blocked_obsolete),
        "pruned_acl": list(pruned_acl),
        "abstained": bool(abstained),
        "refusal_reason": refusal_reason,
        "prev_hash": prev_hash,
        "created_at": created_at,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class ShutterCiteLedgerService:
    """Append-only hash-chained citation & refusal audit ledger."""

    def __init__(self, db: DomeWalDatabase) -> None:
        self._db = db
        self._summary_cache: dict[str, dict[str, Any]] = {}
        self._active_config_hash = "uninitialized"
        self._cache_epoch = 0
        self._hits = 0
        self._misses = 0

    def invalidate_cache(self, new_config_hash: str) -> None:
        """Invalidate cached ledger summaries when vault config_hash rotates."""
        if new_config_hash != self._active_config_hash:
            self._summary_cache.clear()
            self._active_config_hash = new_config_hash
            self._cache_epoch += 1

    def cache_stats(self) -> dict[str, Any]:
        return {
            "active_config_hash": self._active_config_hash,
            "cache_epoch": self._cache_epoch,
            "entries": len(self._summary_cache),
            "hits": self._hits,
            "misses": self._misses,
        }

    @staticmethod
    def _row_to_record(row: sqlite3.Row, deduplicated: bool = False) -> LedgerEntryRecord:
        return LedgerEntryRecord(
            entry_seq=int(row["entry_seq"]),
            request_id=str(row["request_id"]),
            station_id=str(row["station_id"]),
            engineer_role=str(row["engineer_role"]),
            config_hash=str(row["config_hash"]),
            cited_clauses=tuple(json.loads(row["cited_clauses_json"])),
            blocked_obsolete=tuple(json.loads(row["blocked_obsolete_json"])),
            pruned_acl=tuple(json.loads(row["pruned_acl_json"])),
            abstained=bool(row["abstained"]),
            refusal_reason=str(row["refusal_reason"]),
            prev_hash=str(row["prev_hash"]),
            entry_hash=str(row["entry_hash"]),
            created_at=str(row["created_at"]),
            deduplicated=deduplicated,
        )

    def record_event(
        self,
        request_id: str,
        station_id: str,
        engineer_role: str,
        config_hash: str,
        cited_clauses: Sequence[str],
        blocked_obsolete: Sequence[str],
        pruned_acl: Sequence[str],
        abstained: bool,
        refusal_reason: str = "",
        created_at: str | None = None,
        pre_insert: Callable[[sqlite3.Cursor], LedgerPreInsertDecision | None] | None = None,
        dedupe: bool = True,
    ) -> LedgerEntryRecord:
        """Append a hash-chained citation or refusal audit entry inside BEGIN IMMEDIATE.

        When `pre_insert` is given it runs inside the same write transaction and
        its decision replaces the recorded fields, so a revocation landing just
        before issuance is honored atomically. When `dedupe` is on, an existing
        entry with the same (request_id, config_hash) — i.e. a retry of an
        undelivered receipt while the regulation catalog is unchanged — is
        returned as-is without appending a new record.
        """
        if config_hash != self._active_config_hash:
            self.invalidate_cache(config_hash)

        ts = created_at or _utc_now_iso()
        cited_tuple = tuple(cited_clauses)
        blocked_tuple = tuple(blocked_obsolete)
        pruned_tuple = tuple(pruned_acl)
        abstained_flag = bool(abstained)

        with self._db.begin_immediate() as cur:
            if pre_insert is not None:
                decision = pre_insert(cur)
                if decision is not None:
                    config_hash = decision.config_hash
                    cited_tuple = tuple(decision.cited_clauses)
                    blocked_tuple = tuple(decision.blocked_obsolete)
                    pruned_tuple = tuple(decision.pruned_acl)
                    abstained_flag = bool(decision.abstained)
                    refusal_reason = decision.refusal_reason
                    if config_hash != self._active_config_hash:
                        self.invalidate_cache(config_hash)

            if dedupe:
                existing = cur.execute(
                    """
                    SELECT * FROM shutter_cite_ledger
                    WHERE request_id = ? AND config_hash = ?
                    ORDER BY entry_seq DESC LIMIT 1
                    """,
                    (request_id, config_hash),
                ).fetchone()
                if existing is not None:
                    return self._row_to_record(existing, deduplicated=True)

            tail = cur.execute(
                "SELECT entry_hash FROM shutter_cite_ledger ORDER BY entry_seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(tail["entry_hash"]) if tail else GENESIS_HASH
            entry_hash = _compute_entry_hash(
                request_id=request_id,
                station_id=station_id,
                engineer_role=engineer_role,
                config_hash=config_hash,
                cited_clauses=cited_tuple,
                blocked_obsolete=blocked_tuple,
                pruned_acl=pruned_tuple,
                abstained=abstained_flag,
                refusal_reason=refusal_reason,
                prev_hash=prev_hash,
                created_at=ts,
            )
            cur.execute(
                """
                INSERT INTO shutter_cite_ledger (
                    request_id, station_id, engineer_role, config_hash,
                    cited_clauses_json, blocked_obsolete_json, pruned_acl_json,
                    abstained, refusal_reason, prev_hash, entry_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    station_id,
                    engineer_role,
                    config_hash,
                    json.dumps(list(cited_tuple), ensure_ascii=False),
                    json.dumps(list(blocked_tuple), ensure_ascii=False),
                    json.dumps(list(pruned_tuple), ensure_ascii=False),
                    1 if abstained_flag else 0,
                    refusal_reason,
                    prev_hash,
                    entry_hash,
                    ts,
                ),
            )
            entry_seq = int(cur.lastrowid or 0)

        self._summary_cache.clear()
        return LedgerEntryRecord(
            entry_seq=entry_seq,
            request_id=request_id,
            station_id=station_id,
            engineer_role=engineer_role,
            config_hash=config_hash,
            cited_clauses=cited_tuple,
            blocked_obsolete=blocked_tuple,
            pruned_acl=pruned_tuple,
            abstained=abstained_flag,
            refusal_reason=refusal_reason,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            created_at=ts,
        )

    def list_entries(self, limit: int = 100) -> list[LedgerEntryRecord]:
        rows = self._db.query_all(
            "SELECT * FROM shutter_cite_ledger ORDER BY entry_seq ASC LIMIT ?",
            (max(1, limit),),
        )
        return [self._row_to_record(r) for r in rows]

    def verify_chain(self) -> LedgerVerificationResult:
        """Recompute SHA-256 links from genesis to verify tamper resistance."""
        rows = self._db.query_all(
            "SELECT * FROM shutter_cite_ledger ORDER BY entry_seq ASC"
        )
        expected_prev = GENESIS_HASH
        for row in rows:
            seq = int(row["entry_seq"])
            if str(row["prev_hash"]) != expected_prev:
                return LedgerVerificationResult(
                    valid=False,
                    total_entries=len(rows),
                    head_hash=expected_prev,
                    broken_seq=seq,
                    reason_code="PREV_HASH_MISMATCH",
                    detail=f"Entry {seq} prev_hash does not match predecessor digest.",
                )
            recomputed = _compute_entry_hash(
                request_id=str(row["request_id"]),
                station_id=str(row["station_id"]),
                engineer_role=str(row["engineer_role"]),
                config_hash=str(row["config_hash"]),
                cited_clauses=json.loads(row["cited_clauses_json"]),
                blocked_obsolete=json.loads(row["blocked_obsolete_json"]),
                pruned_acl=json.loads(row["pruned_acl_json"]),
                abstained=bool(row["abstained"]),
                refusal_reason=str(row["refusal_reason"]),
                prev_hash=str(row["prev_hash"]),
                created_at=str(row["created_at"]),
            )
            if recomputed != str(row["entry_hash"]):
                return LedgerVerificationResult(
                    valid=False,
                    total_entries=len(rows),
                    head_hash=expected_prev,
                    broken_seq=seq,
                    reason_code="ENTRY_HASH_TAMPERED",
                    detail=f"Entry {seq} digest mismatch: content modified outside ledger.",
                )
            expected_prev = recomputed

        return LedgerVerificationResult(
            valid=True,
            total_entries=len(rows),
            head_hash=expected_prev,
            broken_seq=None,
            reason_code="CHAIN_INTACT",
            detail="All ledger entries verified against SHA-256 chain.",
        )

    def summarize_for_config(self, config_hash: str) -> dict[str, Any]:
        """Return cached summary statistics keyed by active config_hash."""
        if config_hash != self._active_config_hash:
            self.invalidate_cache(config_hash)

        cached = self._summary_cache.get(config_hash)
        if cached is not None:
            self._hits += 1
            return {**cached, "cache_hit": True, "cache_epoch": self._cache_epoch}

        self._misses += 1
        entries = self.list_entries(limit=10000)
        verification = self.verify_chain()
        summary = {
            "config_hash": config_hash,
            "total_entries": len(entries),
            "abstentions": sum(1 for e in entries if e.abstained),
            "chain_valid": verification.valid,
            "head_hash": verification.head_hash,
            "cache_hit": False,
            "cache_epoch": self._cache_epoch,
        }
        self._summary_cache[config_hash] = summary
        return summary

    def export_json_atomic(self, target_path: str | Path, config_hash: str) -> AtomicExportReceipt:
        """Atomically export full audit ledger using temp file + flush + fsync + os.replace."""
        dest = Path(target_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        entries = self.list_entries(limit=100000)
        verification = self.verify_chain()

        payload = {
            "exported_at": _utc_now_iso(),
            "config_hash": config_hash,
            "chain_valid": verification.valid,
            "head_hash": verification.head_hash,
            "entry_count": len(entries),
            "entries": [
                {
                    "entry_seq": e.entry_seq,
                    "request_id": e.request_id,
                    "station_id": e.station_id,
                    "engineer_role": e.engineer_role,
                    "config_hash": e.config_hash,
                    "cited_clauses": list(e.cited_clauses),
                    "blocked_obsolete": list(e.blocked_obsolete),
                    "pruned_acl": list(e.pruned_acl),
                    "abstained": e.abstained,
                    "refusal_reason": e.refusal_reason,
                    "prev_hash": e.prev_hash,
                    "entry_hash": e.entry_hash,
                    "created_at": e.created_at,
                }
                for e in entries
            ],
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(dest.parent),
                prefix=".ledger_export_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                tmp_file.write(serialized)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, dest)
            tmp_path = None
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                os.unlink(tmp_path)

        return AtomicExportReceipt(
            target_path=str(dest),
            entry_count=len(entries),
            head_hash=verification.head_hash,
            bytes_written=len(serialized),
            config_hash=config_hash,
            notes=("ATOMIC_FSYNC_REPLACE_OK",),
        )
