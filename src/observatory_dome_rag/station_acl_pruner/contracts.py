"""Data contracts for pre-retrieval station, dome, and cryo-optics ACL pruning."""

from __future__ import annotations

from dataclasses import dataclass, field


CLEARANCE_RANKS: dict[str, int] = {
    "L1_PUBLIC": 1,
    "L2_STATION_OPS": 2,
    "L3_CRYO_OPTICS": 3,
    "L4_SAFETY_OVERRIDE": 4,
}


@dataclass(frozen=True)
class TemporaryBayPermit:
    """Time-bounded cross-station or elevated-bay maintenance permit."""

    permit_id: str
    station_id: str
    dome_bay: str
    subsystem: str
    granted_clearance: str
    valid_from: str
    valid_until: str


@dataclass(frozen=True)
class EngineerAccessContext:
    """Authenticated observatory engineer identity and station scope."""

    engineer_id: str
    role: str
    station_id: str
    clearance_level: str
    permitted_subsystems: tuple[str, ...]
    allowed_bays: tuple[str, ...] = ()
    temporary_permits: tuple[TemporaryBayPermit, ...] = ()
    evaluated_at: str = ""

    def cache_fingerprint(self) -> str:
        """Stable key summarizing engineer permissions for cache lookup."""
        subs = ",".join(sorted(self.permitted_subsystems))
        bays = ",".join(sorted(self.allowed_bays))
        permits = ",".join(
            sorted(
                f"{p.permit_id}:{p.station_id}:{p.dome_bay}:{p.subsystem}:{p.granted_clearance}"
                for p in self.temporary_permits
            )
        )
        return (
            f"{self.engineer_id}|{self.role}|{self.station_id}|"
            f"{self.clearance_level}|{subs}|{bays}|{permits}|{self.evaluated_at}"
        )


@dataclass(frozen=True)
class AclCorpusDocument:
    """Metadata envelope for an observatory SOP evaluated before scoring."""

    sop_id: str
    station_id: str
    dome_bay: str
    subsystem: str
    required_clearance: str
    title: str = ""


@dataclass(frozen=True)
class PruneAuditRecord:
    """Structured denial reason recorded for each pruned unauthorized manual."""

    sop_id: str
    station_id: str
    dome_bay: str
    subsystem: str
    required_clearance: str
    reason_code: str
    detail: str


@dataclass(frozen=True)
class AclPruneResult:
    """Result of pre-retrieval ACL filtering with cache telemetry."""

    config_hash: str
    authorized_ids: tuple[str, ...]
    pruned_records: tuple[PruneAuditRecord, ...]
    cache_hit: bool
    cache_epoch: int
    diagnostics: tuple[str, ...] = field(default_factory=tuple)
