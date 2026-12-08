"""Pre-retrieval station, dome bay, and cryo-camera clearance pruner."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .contracts import (
    CLEARANCE_RANKS,
    AclCorpusDocument,
    AclPruneResult,
    EngineerAccessContext,
    PruneAuditRecord,
    TemporaryBayPermit,
)


def _parse_utc_instant(raw_ts: str) -> datetime:
    text = raw_ts.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class StationAclPrunerService:
    """Enforces observatory station and cryo clearance BEFORE retrieval scoring."""

    def __init__(self, policy_data: dict[str, Any] | None = None) -> None:
        self._policy = policy_data or self._default_policy()
        self._cache: dict[str, AclPruneResult] = {}
        self._active_config_hash = "uninitialized"
        self._cache_epoch = 0
        self._hits = 0
        self._misses = 0

    @classmethod
    def from_policy_file(cls, path: str | Path) -> "StationAclPrunerService":
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls(policy_data=data)

    @staticmethod
    def _default_policy() -> dict[str, Any]:
        return {
            "clearance_hierarchy": dict(CLEARANCE_RANKS),
            "stations": {},
            "role_defaults": {
                "trainee_tech": {
                    "max_clearance": "L1_PUBLIC",
                    "permitted_subsystems": ["shutter_drive"],
                },
                "dome_operator": {
                    "max_clearance": "L2_STATION_OPS",
                    "permitted_subsystems": ["shutter_drive", "azimuth_rail"],
                },
                "cryo_specialist": {
                    "max_clearance": "L3_CRYO_OPTICS",
                    "permitted_subsystems": [
                        "shutter_drive",
                        "azimuth_rail",
                        "primary_mirror_aluminizing",
                        "cryo_camera_vacuum",
                    ],
                },
                "chief_engineer": {
                    "max_clearance": "L4_SAFETY_OVERRIDE",
                    "permitted_subsystems": [
                        "shutter_drive",
                        "azimuth_rail",
                        "primary_mirror_aluminizing",
                        "cryo_camera_vacuum",
                        "emergency_interlock",
                    ],
                },
            },
        }

    def build_context(
        self,
        engineer_id: str,
        role: str,
        station_id: str,
        clearance_level: str | None = None,
        permitted_subsystems: Sequence[str] | None = None,
        allowed_bays: Sequence[str] = (),
        temporary_permits: Sequence[TemporaryBayPermit] = (),
        evaluated_at: str = "",
    ) -> EngineerAccessContext:
        """Build an EngineerAccessContext bounded by station and role caps."""
        role_cfg = self._policy.get("role_defaults", {}).get(role)
        if role_cfg is None:
            raise ValueError(f"Unknown observatory engineer role: {role}")

        hierarchy = self._policy.get("clearance_hierarchy", CLEARANCE_RANKS)
        role_max = role_cfg["max_clearance"]
        chosen_clearance = clearance_level or role_max
        if chosen_clearance not in hierarchy:
            raise ValueError(f"Unknown clearance level: {chosen_clearance}")
        if hierarchy[chosen_clearance] > hierarchy[role_max]:
            raise ValueError(
                f"Clearance {chosen_clearance} exceeds role ceiling {role_max} for {role}"
            )

        role_subs = tuple(role_cfg["permitted_subsystems"])
        if permitted_subsystems is None:
            final_subs = role_subs
        else:
            allowed_set = set(role_subs)
            final_subs = tuple(s for s in permitted_subsystems if s in allowed_set)

        return EngineerAccessContext(
            engineer_id=engineer_id,
            role=role,
            station_id=station_id,
            clearance_level=chosen_clearance,
            permitted_subsystems=final_subs,
            allowed_bays=tuple(allowed_bays),
            temporary_permits=tuple(temporary_permits),
            evaluated_at=evaluated_at,
        )

    def invalidate_cache(self, new_config_hash: str) -> None:
        """Drop all cached ACL decisions when edition vault changes config_hash."""
        if new_config_hash != self._active_config_hash:
            self._cache.clear()
            self._active_config_hash = new_config_hash
            self._cache_epoch += 1

    def cache_stats(self) -> dict[str, Any]:
        return {
            "active_config_hash": self._active_config_hash,
            "cache_epoch": self._cache_epoch,
            "entries": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
        }

    def _effective_permit(
        self,
        ctx: EngineerAccessContext,
        doc: AclCorpusDocument,
        eval_dt: datetime,
    ) -> TemporaryBayPermit | None:
        hierarchy = self._policy.get("clearance_hierarchy", CLEARANCE_RANKS)
        req_rank = hierarchy.get(doc.required_clearance, 999)
        for permit in ctx.temporary_permits:
            if permit.station_id != doc.station_id:
                continue
            if permit.dome_bay not in {"*", doc.dome_bay}:
                continue
            if permit.subsystem not in {"*", doc.subsystem}:
                continue
            if hierarchy.get(permit.granted_clearance, -1) < req_rank:
                continue
            start_dt = _parse_utc_instant(permit.valid_from)
            end_dt = _parse_utc_instant(permit.valid_until)
            if start_dt <= eval_dt < end_dt:
                return permit
        return None

    def _evaluate_doc(
        self,
        ctx: EngineerAccessContext,
        doc: AclCorpusDocument,
        eval_dt: datetime,
    ) -> PruneAuditRecord | None:
        hierarchy = self._policy.get("clearance_hierarchy", CLEARANCE_RANKS)
        if doc.required_clearance not in hierarchy:
            return PruneAuditRecord(
                sop_id=doc.sop_id,
                station_id=doc.station_id,
                dome_bay=doc.dome_bay,
                subsystem=doc.subsystem,
                required_clearance=doc.required_clearance,
                reason_code="ACL_UNKNOWN_CLEARANCE",
                detail=f"Document clearance {doc.required_clearance} is not registered.",
            )

        permit = self._effective_permit(ctx, doc, eval_dt)
        if permit is not None:
            return None

        if ctx.station_id != "*" and doc.station_id != ctx.station_id:
            return PruneAuditRecord(
                sop_id=doc.sop_id,
                station_id=doc.station_id,
                dome_bay=doc.dome_bay,
                subsystem=doc.subsystem,
                required_clearance=doc.required_clearance,
                reason_code="ACL_STATION_MISMATCH",
                detail=f"Engineer station {ctx.station_id} lacks access to {doc.station_id}.",
            )

        if ctx.allowed_bays and doc.dome_bay not in ctx.allowed_bays:
            return PruneAuditRecord(
                sop_id=doc.sop_id,
                station_id=doc.station_id,
                dome_bay=doc.dome_bay,
                subsystem=doc.subsystem,
                required_clearance=doc.required_clearance,
                reason_code="ACL_BAY_RESTRICTED",
                detail=f"Dome bay {doc.dome_bay} not in engineer allowed bays.",
            )

        eng_rank = hierarchy.get(ctx.clearance_level, -1)
        req_rank = hierarchy[doc.required_clearance]
        if eng_rank < req_rank:
            return PruneAuditRecord(
                sop_id=doc.sop_id,
                station_id=doc.station_id,
                dome_bay=doc.dome_bay,
                subsystem=doc.subsystem,
                required_clearance=doc.required_clearance,
                reason_code="ACL_CLEARANCE_INSUFFICIENT",
                detail=(
                    f"Clearance {ctx.clearance_level} (rank {eng_rank}) below "
                    f"required {doc.required_clearance} (rank {req_rank})."
                ),
            )

        if doc.subsystem not in ctx.permitted_subsystems:
            return PruneAuditRecord(
                sop_id=doc.sop_id,
                station_id=doc.station_id,
                dome_bay=doc.dome_bay,
                subsystem=doc.subsystem,
                required_clearance=doc.required_clearance,
                reason_code="ACL_SUBSYSTEM_DENIED",
                detail=f"Role {ctx.role} cannot access subsystem {doc.subsystem}.",
            )

        return None

    def prune_before_scoring(
        self,
        context: EngineerAccessContext,
        corpus: Sequence[AclCorpusDocument],
        config_hash: str,
    ) -> AclPruneResult:
        """Filter corpus documents by station/bay/clearance BEFORE any scoring occurs."""
        if config_hash != self._active_config_hash:
            self.invalidate_cache(config_hash)

        corpus_sig = hashlib.sha256(
            "|".join(
                sorted(
                    f"{d.sop_id}:{d.station_id}:{d.dome_bay}:{d.subsystem}:{d.required_clearance}"
                    for d in corpus
                )
            ).encode("utf-8")
        ).hexdigest()[:16]
        cache_key = f"{config_hash}::{context.cache_fingerprint()}::{corpus_sig}"

        cached = self._cache.get(cache_key)
        if cached is not None:
            self._hits += 1
            return AclPruneResult(
                config_hash=cached.config_hash,
                authorized_ids=cached.authorized_ids,
                pruned_records=cached.pruned_records,
                cache_hit=True,
                cache_epoch=self._cache_epoch,
                diagnostics=cached.diagnostics,
            )

        self._misses += 1
        eval_dt = (
            _parse_utc_instant(context.evaluated_at)
            if context.evaluated_at
            else datetime.now(timezone.utc)
        )

        authorized: list[str] = []
        pruned: list[PruneAuditRecord] = []
        for doc in corpus:
            denial = self._evaluate_doc(context, doc, eval_dt)
            if denial is None:
                authorized.append(doc.sop_id)
            else:
                pruned.append(denial)

        diagnostics: list[str] = [
            f"ACL_PRUNED_{len(pruned)}_OF_{len(corpus)}_DOCS",
        ]
        if not authorized:
            diagnostics.append("ACL_ZERO_AUTHORIZED_DOCS")

        result = AclPruneResult(
            config_hash=config_hash,
            authorized_ids=tuple(authorized),
            pruned_records=tuple(pruned),
            cache_hit=False,
            cache_epoch=self._cache_epoch,
            diagnostics=tuple(diagnostics),
        )
        self._cache[cache_key] = result
        return result
