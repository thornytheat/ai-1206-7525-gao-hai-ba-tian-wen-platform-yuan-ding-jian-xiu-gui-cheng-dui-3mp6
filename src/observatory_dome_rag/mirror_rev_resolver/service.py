"""Revision-chain DAG cycle detection, half-open UTC gating, and obsolete blocking."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Sequence

from .contracts import (
    BLOCKED_STATUSES,
    BlockedRevisionRecord,
    MirrorEditionNode,
    OverlapConflictRecord,
    RevisionCycleRecord,
    RevisionResolutionResult,
)


def parse_utc_timestamp(raw_ts: str) -> datetime:
    """Normalize ISO-8601 timestamp (Z, +08:00, naive) into UTC-aware datetime."""
    cleaned = raw_ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    parsed = datetime.fromisoformat(cleaned)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def format_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MirrorRevResolverService:
    """Resolves active mirror/dome SOP revisions with cycle breaking and [start, end) gating."""

    def __init__(self) -> None:
        self._cache: dict[str, RevisionResolutionResult] = {}
        self._active_config_hash = "uninitialized"
        self._cache_epoch = 0
        self._hits = 0
        self._misses = 0

    def invalidate_cache(self, new_config_hash: str) -> None:
        """Invalidate cached revision resolutions when catalog config_hash changes."""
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

    def detect_revision_cycles(
        self,
        editions: Sequence[MirrorEditionNode],
    ) -> tuple[list[RevisionCycleRecord], set[str]]:
        """Run 3-color DFS over revision edges to break self-loops and cycles."""
        by_id = {ed.sop_id: ed for ed in editions}
        adj: dict[str, list[str]] = {ed.sop_id: [] for ed in editions}

        for ed in editions:
            if ed.supersedes_id and ed.supersedes_id in by_id:
                adj[ed.sop_id].append(ed.supersedes_id)
            if ed.superseded_by_id and ed.superseded_by_id in by_id:
                adj[ed.superseded_by_id].append(ed.sop_id)

        for src in adj:
            adj[src] = sorted(set(adj[src]))

        color: dict[str, int] = {nid: 0 for nid in sorted(by_id)}
        stack: list[str] = []
        cycles: list[RevisionCycleRecord] = []
        quarantined: set[str] = set()
        seen_signatures: set[tuple[str, ...]] = set()

        def dfs(node: str) -> None:
            color[node] = 1
            stack.append(node)
            for nxt in adj.get(node, ()):
                nxt_color = color.get(nxt, 0)
                if nxt_color == 1:
                    anchor = stack.index(nxt)
                    cycle_nodes = tuple(stack[anchor:] + [nxt])
                    sig = tuple(sorted(set(cycle_nodes)))
                    if sig not in seen_signatures:
                        seen_signatures.add(sig)
                        cycles.append(
                            RevisionCycleRecord(
                                cycle_path=cycle_nodes,
                                quarantined_ids=sig,
                            )
                        )
                    quarantined.update(sig)
                elif nxt_color == 0:
                    dfs(nxt)
            stack.pop()
            color[node] = 2

        for node_id in sorted(by_id):
            if color[node_id] == 0:
                dfs(node_id)

        return cycles, quarantined

    def resolve(
        self,
        editions: Sequence[MirrorEditionNode],
        at_timestamp: str,
        config_hash: str,
    ) -> RevisionResolutionResult:
        """Resolve active SOP IDs at UTC instant `at_timestamp` using [start, end)."""
        if config_hash != self._active_config_hash:
            self.invalidate_cache(config_hash)

        eval_dt = parse_utc_timestamp(at_timestamp)
        eval_utc_str = format_utc_iso(eval_dt)
        catalog_sig = hashlib.sha256(
            "|".join(
                sorted(
                    f"{e.sop_id}:{e.sop_family}:{e.version_seq}:{e.status}:"
                    f"{e.effective_start}:{e.effective_end}:{e.supersedes_id}:{e.superseded_by_id}"
                    for e in editions
                )
            ).encode("utf-8")
        ).hexdigest()[:16]
        cache_key = f"{config_hash}::{eval_utc_str}::{catalog_sig}"

        cached = self._cache.get(cache_key)
        if cached is not None:
            self._hits += 1
            return RevisionResolutionResult(
                config_hash=cached.config_hash,
                evaluated_at_utc=cached.evaluated_at_utc,
                active_sop_ids=cached.active_sop_ids,
                blocked_revisions=cached.blocked_revisions,
                cycles_detected=cached.cycles_detected,
                overlap_conflicts=cached.overlap_conflicts,
                cache_hit=True,
                cache_epoch=self._cache_epoch,
                diagnostics=cached.diagnostics,
            )

        self._misses += 1
        cycles, quarantined = self.detect_revision_cycles(editions)

        superseded_targets: set[str] = {
            ed.supersedes_id
            for ed in editions
            if ed.supersedes_id and ed.status.upper() not in {"REVOKED"}
        }

        blocked: list[BlockedRevisionRecord] = []
        time_valid_candidates: list[tuple[MirrorEditionNode, datetime, datetime]] = []

        for ed in sorted(editions, key=lambda x: (x.sop_family, -x.version_seq, x.sop_id)):
            status_upper = ed.status.upper()
            if ed.sop_id in quarantined:
                blocked.append(
                    BlockedRevisionRecord(
                        sop_id=ed.sop_id,
                        sop_family=ed.sop_family,
                        version_seq=ed.version_seq,
                        status=status_upper,
                        reason_code="REVISION_CYCLE_DETECTED",
                        detail="Edition participates in a cyclic supersedes chain.",
                    )
                )
                continue

            if status_upper in BLOCKED_STATUSES:
                code = (
                    "REVOKED_EDITION_BLOCKED"
                    if status_upper == "REVOKED"
                    else "OBSOLETE_PROCEDURE_BLOCKED"
                )
                blocked.append(
                    BlockedRevisionRecord(
                        sop_id=ed.sop_id,
                        sop_family=ed.sop_family,
                        version_seq=ed.version_seq,
                        status=status_upper,
                        reason_code=code,
                        detail=f"Edition status {status_upper} is barred from retrieval.",
                    )
                )
                continue

            if ed.superseded_by_id or ed.sop_id in superseded_targets:
                blocked.append(
                    BlockedRevisionRecord(
                        sop_id=ed.sop_id,
                        sop_family=ed.sop_family,
                        version_seq=ed.version_seq,
                        status=status_upper,
                        reason_code="SUPERSEDED_BY_NEWER_EDITION",
                        detail=f"Superseded by newer SOP edition ({ed.superseded_by_id or 'successor'}).",
                    )
                )
                continue

            try:
                start_dt = parse_utc_timestamp(ed.effective_start)
                end_dt = parse_utc_timestamp(ed.effective_end)
            except ValueError as exc:
                blocked.append(
                    BlockedRevisionRecord(
                        sop_id=ed.sop_id,
                        sop_family=ed.sop_family,
                        version_seq=ed.version_seq,
                        status=status_upper,
                        reason_code="INVALID_EFFECTIVE_TIMESTAMP",
                        detail=str(exc),
                    )
                )
                continue

            if start_dt >= end_dt:
                blocked.append(
                    BlockedRevisionRecord(
                        sop_id=ed.sop_id,
                        sop_family=ed.sop_family,
                        version_seq=ed.version_seq,
                        status=status_upper,
                        reason_code="INVALID_EFFECTIVE_WINDOW",
                        detail=f"Half-open window [{ed.effective_start}, {ed.effective_end}) is empty or inverted.",
                    )
                )
                continue

            if not (start_dt <= eval_dt < end_dt):
                reason = "NOT_YET_EFFECTIVE" if eval_dt < start_dt else "EFFECTIVE_WINDOW_EXPIRED"
                blocked.append(
                    BlockedRevisionRecord(
                        sop_id=ed.sop_id,
                        sop_family=ed.sop_family,
                        version_seq=ed.version_seq,
                        status=status_upper,
                        reason_code=reason,
                        detail=f"Instant {eval_utc_str} outside [{format_utc_iso(start_dt)}, {format_utc_iso(end_dt)}).",
                    )
                )
                continue

            time_valid_candidates.append((ed, start_dt, end_dt))

        by_family: dict[str, list[tuple[MirrorEditionNode, datetime, datetime]]] = {}
        for item in time_valid_candidates:
            by_family.setdefault(item[0].sop_family, []).append(item)

        active_ids: list[str] = []
        overlaps: list[OverlapConflictRecord] = []

        for family, members in sorted(by_family.items()):
            members.sort(key=lambda tup: (-tup[0].version_seq, -tup[1].timestamp(), tup[0].sop_id))
            winner_ed, w_start, w_end = members[0]
            active_ids.append(winner_ed.sop_id)

            for other_ed, o_start, o_end in members[1:]:
                ov_start = max(w_start, o_start)
                ov_end = min(w_end, o_end)
                if ov_start < ov_end:
                    overlaps.append(
                        OverlapConflictRecord(
                            sop_family=family,
                            winner_sop_id=winner_ed.sop_id,
                            shadowed_sop_id=other_ed.sop_id,
                            overlap_start_utc=format_utc_iso(ov_start),
                            overlap_end_utc=format_utc_iso(ov_end),
                        )
                    )
                    blocked.append(
                        BlockedRevisionRecord(
                            sop_id=other_ed.sop_id,
                            sop_family=family,
                            version_seq=other_ed.version_seq,
                            status=other_ed.status.upper(),
                            reason_code="OVERLAPPING_EFFECTIVE_WINDOW",
                            detail=(
                                f"Overlaps with higher-priority {winner_ed.sop_id} "
                                f"in [{format_utc_iso(ov_start)}, {format_utc_iso(ov_end)})."
                            ),
                        )
                    )

        diagnostics: list[str] = [
            f"ACTIVE_{len(active_ids)}_BLOCKED_{len(blocked)}",
        ]
        if cycles:
            diagnostics.append(f"CYCLES_BROKEN_{len(cycles)}")
        if overlaps:
            diagnostics.append(f"OVERLAP_CONFLICTS_{len(overlaps)}")

        result = RevisionResolutionResult(
            config_hash=config_hash,
            evaluated_at_utc=eval_utc_str,
            active_sop_ids=tuple(active_ids),
            blocked_revisions=tuple(blocked),
            cycles_detected=tuple(cycles),
            overlap_conflicts=tuple(overlaps),
            cache_hit=False,
            cache_epoch=self._cache_epoch,
            diagnostics=tuple(diagnostics),
        )
        self._cache[cache_key] = result
        return result
