"""Data contracts for mirror/dome SOP revision DAG resolution and temporal gating."""

from __future__ import annotations

from dataclasses import dataclass, field


BLOCKED_STATUSES = frozenset({"SUPERSEDED", "OBSOLETE", "REVOKED", "ARCHIVED"})


@dataclass(frozen=True)
class MirrorEditionNode:
    """Versioned observatory SOP metadata node in the revision graph."""

    sop_id: str
    sop_family: str
    version_seq: int
    status: str
    effective_start: str
    effective_end: str
    supersedes_id: str | None = None
    superseded_by_id: str | None = None
    title: str = ""


@dataclass(frozen=True)
class RevisionCycleRecord:
    """Detected self-loop or multi-hop revision cycle broken before retrieval."""

    cycle_path: tuple[str, ...]
    quarantined_ids: tuple[str, ...]
    reason_code: str = "REVISION_CYCLE_DETECTED"


@dataclass(frozen=True)
class OverlapConflictRecord:
    """Detected overlapping [effective_start, effective_end) window within a SOP family."""

    sop_family: str
    winner_sop_id: str
    shadowed_sop_id: str
    overlap_start_utc: str
    overlap_end_utc: str


@dataclass(frozen=True)
class BlockedRevisionRecord:
    """Audit entry explaining why a revision was blocked from active retrieval."""

    sop_id: str
    sop_family: str
    version_seq: int
    status: str
    reason_code: str
    detail: str


@dataclass(frozen=True)
class RevisionResolutionResult:
    """Resolved active SOP IDs plus blocked, cyclic, and overlap diagnostics."""

    config_hash: str
    evaluated_at_utc: str
    active_sop_ids: tuple[str, ...]
    blocked_revisions: tuple[BlockedRevisionRecord, ...]
    cycles_detected: tuple[RevisionCycleRecord, ...]
    overlap_conflicts: tuple[OverlapConflictRecord, ...]
    cache_hit: bool
    cache_epoch: int
    diagnostics: tuple[str, ...] = field(default_factory=tuple)
