"""Optimistic-locked SOP edition manager with config_hash rotation and cache invalidation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from observatory_dome_rag.dome_wal_db import DomeWalDatabase
from observatory_dome_rag.mirror_rev_resolver.service import MirrorRevResolverService
from observatory_dome_rag.shutter_cite_ledger.service import ShutterCiteLedgerService
from observatory_dome_rag.station_acl_pruner.service import StationAclPrunerService

from .contracts import (
    EditionConflictError,
    EditionMutationReceipt,
    EditionPublishRequest,
    EditionRevokeRequest,
    EditionSupersedeRequest,
    StaleVersionError,
    StoredSopClause,
    StoredSopEdition,
)


class CacheInvalidator(Protocol):
    """Protocol implemented by downstream cache-holding services."""

    def invalidate_cache(self, new_config_hash: str) -> None: ...


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clauses_to_json(clauses: tuple[StoredSopClause, ...]) -> str:
    payload = [
        {
            "clause_id": c.clause_id,
            "clause_code": c.clause_code,
            "equipment_tag": c.equipment_tag,
            "safety_tag": c.safety_tag,
            "text": c.text,
        }
        for c in clauses
    ]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _clauses_from_json(raw_json: str) -> tuple[StoredSopClause, ...]:
    items = json.loads(raw_json)
    return tuple(
        StoredSopClause(
            clause_id=str(item["clause_id"]),
            clause_code=str(item["clause_code"]),
            equipment_tag=str(item["equipment_tag"]),
            safety_tag=str(item["safety_tag"]),
            text=str(item["text"]),
        )
        for item in items
    )


class DomeEditionVaultService:
    """Manages SOP publish/supersede/revoke via BEGIN IMMEDIATE optimistic locking."""

    def __init__(
        self,
        db: DomeWalDatabase,
        acl_pruner: StationAclPrunerService | None = None,
        rev_resolver: MirrorRevResolverService | None = None,
        cite_ledger: ShutterCiteLedgerService | None = None,
    ) -> None:
        self._db = db
        self._targets: list[tuple[str, CacheInvalidator]] = []
        if acl_pruner is not None:
            self._targets.append(("station_acl_pruner", acl_pruner))
        if rev_resolver is not None:
            self._targets.append(("mirror_rev_resolver", rev_resolver))
        if cite_ledger is not None:
            self._targets.append(("shutter_cite_ledger", cite_ledger))

    def register_cache_target(self, name: str, target: CacheInvalidator) -> None:
        if all(existing_name != name for existing_name, _ in self._targets):
            self._targets.append((name, target))

    def _notify_invalidators(self, new_config_hash: str) -> tuple[str, ...]:
        notified: list[str] = []
        for name, target in self._targets:
            target.invalidate_cache(new_config_hash)
            notified.append(name)
        return tuple(notified)

    def _refresh_config_state_in_tx(self, cur: Any, now_iso: str) -> tuple[str, int]:
        rows = cur.execute(
            """
            SELECT sop_id, sop_family, version_seq, station_id, dome_bay,
                   subsystem, required_clearance, status, supersedes_id,
                   superseded_by_id, effective_start, effective_end, clauses_json
            FROM sop_editions
            ORDER BY sop_id ASC
            """
        ).fetchall()
        catalog_payload = [dict(r) for r in rows]
        canonical = json.dumps(catalog_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        new_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

        state_row = cur.execute(
            "SELECT edition_epoch FROM vault_config_state WHERE singleton_id = 1"
        ).fetchone()
        new_epoch = (int(state_row["edition_epoch"]) + 1) if state_row else 1
        cur.execute(
            """
            INSERT INTO vault_config_state (singleton_id, config_hash, edition_epoch, updated_at)
            VALUES (1, ?, ?, ?)
            ON CONFLICT(singleton_id) DO UPDATE SET
                config_hash = excluded.config_hash,
                edition_epoch = excluded.edition_epoch,
                updated_at = excluded.updated_at
            """,
            (new_hash, new_epoch, now_iso),
        )
        return new_hash, new_epoch

    def current_config_state(self) -> tuple[str, int]:
        row = self._db.query_one(
            "SELECT config_hash, edition_epoch FROM vault_config_state WHERE singleton_id = 1"
        )
        if row is None:
            return self._db.compute_catalog_digest(), 0
        return str(row["config_hash"]), int(row["edition_epoch"])

    def seed_from_file(self, seed_path: str | Path) -> EditionMutationReceipt | None:
        """Seed initial SOP editions from JSON when vault is empty."""
        existing = self._db.query_one("SELECT COUNT(*) AS cnt FROM sop_editions")
        if existing and int(existing["cnt"]) > 0:
            cfg_hash, epoch = self.current_config_state()
            self._notify_invalidators(cfg_hash)
            return None

        with Path(seed_path).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)

        now_iso = _utc_now_iso()
        editions = raw.get("editions", [])
        with self._db.begin_immediate() as cur:
            for item in editions:
                clauses = tuple(
                    StoredSopClause(
                        clause_id=str(c["clause_id"]),
                        clause_code=str(c["clause_code"]),
                        equipment_tag=str(c["equipment_tag"]),
                        safety_tag=str(c["safety_tag"]),
                        text=str(c["text"]),
                    )
                    for c in item.get("clauses", [])
                )
                cur.execute(
                    """
                    INSERT INTO sop_editions (
                        sop_id, sop_family, version_seq, title, station_id,
                        dome_bay, subsystem, required_clearance, status,
                        supersedes_id, superseded_by_id, effective_start,
                        effective_end, clauses_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["sop_id"],
                        item["sop_family"],
                        int(item["version_seq"]),
                        item["title"],
                        item["station_id"],
                        item["dome_bay"],
                        item["subsystem"],
                        item["required_clearance"],
                        item["status"],
                        item.get("supersedes_id"),
                        item.get("superseded_by_id"),
                        item["effective_start"],
                        item["effective_end"],
                        _clauses_to_json(clauses),
                        now_iso,
                    ),
                )
            cfg_hash, epoch = self._refresh_config_state_in_tx(cur, now_iso)

        invalidated = self._notify_invalidators(cfg_hash)
        return EditionMutationReceipt(
            action="seed",
            sop_id="SEED_CATALOG",
            new_version_seq=len(editions),
            config_hash=cfg_hash,
            edition_epoch=epoch,
            invalidated_targets=invalidated,
        )

    def publish_edition(self, request: EditionPublishRequest) -> EditionMutationReceipt:
        """Publish a brand-new SOP edition inside BEGIN IMMEDIATE and rotate config_hash."""
        if not request.clauses:
            raise EditionConflictError("Published SOP edition must contain at least one clause.")
        now_iso = _utc_now_iso()
        with self._db.begin_immediate() as cur:
            dup = cur.execute(
                "SELECT version_seq FROM sop_editions WHERE sop_id = ?",
                (request.sop_id,),
            ).fetchone()
            if dup is not None:
                raise EditionConflictError(f"SOP edition already exists: {request.sop_id}")

            cur.execute(
                """
                INSERT INTO sop_editions (
                    sop_id, sop_family, version_seq, title, station_id,
                    dome_bay, subsystem, required_clearance, status,
                    supersedes_id, superseded_by_id, effective_start,
                    effective_end, clauses_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request.sop_id,
                    request.sop_family,
                    int(request.version_seq),
                    request.title,
                    request.station_id,
                    request.dome_bay,
                    request.subsystem,
                    request.required_clearance,
                    request.status.upper(),
                    None,
                    None,
                    request.effective_start,
                    request.effective_end,
                    _clauses_to_json(request.clauses),
                    now_iso,
                ),
            )
            cfg_hash, epoch = self._refresh_config_state_in_tx(cur, now_iso)

        invalidated = self._notify_invalidators(cfg_hash)
        return EditionMutationReceipt(
            action="publish",
            sop_id=request.sop_id,
            new_version_seq=request.version_seq,
            config_hash=cfg_hash,
            edition_epoch=epoch,
            invalidated_targets=invalidated,
        )

    def supersede_edition(self, request: EditionSupersedeRequest) -> EditionMutationReceipt:
        """Atomically supersede old SOP edition using optimistic version_seq check."""
        new_ed = request.new_edition
        if new_ed.sop_id == request.old_sop_id:
            raise EditionConflictError("An edition cannot supersede itself.")
        if not new_ed.clauses:
            raise EditionConflictError("Superseding SOP edition must contain at least one clause.")

        now_iso = _utc_now_iso()
        with self._db.begin_immediate() as cur:
            old_row = cur.execute(
                "SELECT sop_id, version_seq, status FROM sop_editions WHERE sop_id = ?",
                (request.old_sop_id,),
            ).fetchone()
            if old_row is None:
                raise EditionConflictError(f"Target SOP to supersede not found: {request.old_sop_id}")

            actual_ver = int(old_row["version_seq"])
            if actual_ver != request.expected_old_version:
                raise StaleVersionError(
                    f"Optimistic lock failed for {request.old_sop_id}: "
                    f"expected version {request.expected_old_version}, found {actual_ver}."
                )

            dup = cur.execute(
                "SELECT sop_id FROM sop_editions WHERE sop_id = ?",
                (new_ed.sop_id,),
            ).fetchone()
            if dup is not None:
                raise EditionConflictError(f"New SOP ID already exists: {new_ed.sop_id}")

            updated = cur.execute(
                """
                UPDATE sop_editions
                SET status = 'SUPERSEDED',
                    superseded_by_id = ?,
                    version_seq = version_seq + 1,
                    updated_at = ?
                WHERE sop_id = ? AND version_seq = ?
                """,
                (new_ed.sop_id, now_iso, request.old_sop_id, request.expected_old_version),
            )
            if updated.rowcount != 1:
                raise StaleVersionError(
                    f"Concurrent modification detected on {request.old_sop_id}."
                )

            cur.execute(
                """
                INSERT INTO sop_editions (
                    sop_id, sop_family, version_seq, title, station_id,
                    dome_bay, subsystem, required_clearance, status,
                    supersedes_id, superseded_by_id, effective_start,
                    effective_end, clauses_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_ed.sop_id,
                    new_ed.sop_family,
                    int(new_ed.version_seq),
                    new_ed.title,
                    new_ed.station_id,
                    new_ed.dome_bay,
                    new_ed.subsystem,
                    new_ed.required_clearance,
                    new_ed.status.upper(),
                    request.old_sop_id,
                    None,
                    new_ed.effective_start,
                    new_ed.effective_end,
                    _clauses_to_json(new_ed.clauses),
                    now_iso,
                ),
            )
            cfg_hash, epoch = self._refresh_config_state_in_tx(cur, now_iso)

        invalidated = self._notify_invalidators(cfg_hash)
        return EditionMutationReceipt(
            action="supersede",
            sop_id=new_ed.sop_id,
            new_version_seq=new_ed.version_seq,
            config_hash=cfg_hash,
            edition_epoch=epoch,
            invalidated_targets=invalidated,
        )

    def revoke_edition(self, request: EditionRevokeRequest) -> EditionMutationReceipt:
        """Atomically revoke an SOP edition using optimistic version_seq check."""
        now_iso = _utc_now_iso()
        with self._db.begin_immediate() as cur:
            row = cur.execute(
                "SELECT sop_id, version_seq FROM sop_editions WHERE sop_id = ?",
                (request.sop_id,),
            ).fetchone()
            if row is None:
                raise EditionConflictError(f"SOP not found: {request.sop_id}")
            actual_ver = int(row["version_seq"])
            if actual_ver != request.expected_version:
                raise StaleVersionError(
                    f"Optimistic lock failed for {request.sop_id}: "
                    f"expected version {request.expected_version}, found {actual_ver}."
                )
            updated = cur.execute(
                """
                UPDATE sop_editions
                SET status = 'REVOKED',
                    version_seq = version_seq + 1,
                    updated_at = ?
                WHERE sop_id = ? AND version_seq = ?
                """,
                (now_iso, request.sop_id, request.expected_version),
            )
            if updated.rowcount != 1:
                raise StaleVersionError(f"Concurrent modification detected on {request.sop_id}.")
            cfg_hash, epoch = self._refresh_config_state_in_tx(cur, now_iso)

        invalidated = self._notify_invalidators(cfg_hash)
        return EditionMutationReceipt(
            action="revoke",
            sop_id=request.sop_id,
            new_version_seq=request.expected_version + 1,
            config_hash=cfg_hash,
            edition_epoch=epoch,
            invalidated_targets=invalidated,
        )

    def list_editions(self) -> list[StoredSopEdition]:
        rows = self._db.query_all("SELECT * FROM sop_editions ORDER BY sop_id ASC")
        return [
            StoredSopEdition(
                sop_id=str(r["sop_id"]),
                sop_family=str(r["sop_family"]),
                version_seq=int(r["version_seq"]),
                title=str(r["title"]),
                station_id=str(r["station_id"]),
                dome_bay=str(r["dome_bay"]),
                subsystem=str(r["subsystem"]),
                required_clearance=str(r["required_clearance"]),
                status=str(r["status"]),
                supersedes_id=r["supersedes_id"],
                superseded_by_id=r["superseded_by_id"],
                effective_start=str(r["effective_start"]),
                effective_end=str(r["effective_end"]),
                clauses=_clauses_from_json(str(r["clauses_json"])),
                updated_at=str(r["updated_at"]),
            )
            for r in rows
        ]
