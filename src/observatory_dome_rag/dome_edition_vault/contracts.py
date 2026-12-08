"""Data contracts and optimistic-lock exceptions for the SOP edition vault."""

from __future__ import annotations

from dataclasses import dataclass, field


class StaleVersionError(RuntimeError):
    """Raised when a publish/supersede/revoke carries an outdated version_seq."""


class EditionConflictError(ValueError):
    """Raised when a SOP transition violates uniqueness or revision DAG constraints."""


@dataclass(frozen=True)
class StoredSopClause:
    """Persisted maintenance clause belonging to a SOP edition."""

    clause_id: str
    clause_code: str
    equipment_tag: str
    safety_tag: str
    text: str


@dataclass(frozen=True)
class StoredSopEdition:
    """Full persisted SOP edition row loaded from SQLite WAL."""

    sop_id: str
    sop_family: str
    version_seq: int
    title: str
    station_id: str
    dome_bay: str
    subsystem: str
    required_clearance: str
    status: str
    supersedes_id: str | None
    superseded_by_id: str | None
    effective_start: str
    effective_end: str
    clauses: tuple[StoredSopClause, ...]
    updated_at: str


@dataclass(frozen=True)
class EditionPublishRequest:
    """Request to publish a new SOP edition into the WAL vault."""

    sop_id: str
    sop_family: str
    title: str
    station_id: str
    dome_bay: str
    subsystem: str
    required_clearance: str
    effective_start: str
    effective_end: str
    clauses: tuple[StoredSopClause, ...]
    version_seq: int = 1
    status: str = "ACTIVE"


@dataclass(frozen=True)
class EditionSupersedeRequest:
    """Optimistic-locked request to supersede an existing SOP with a new edition."""

    old_sop_id: str
    expected_old_version: int
    new_edition: EditionPublishRequest


@dataclass(frozen=True)
class EditionRevokeRequest:
    """Optimistic-locked request to immediately revoke an active SOP edition."""

    sop_id: str
    expected_version: int
    reason: str = ""


@dataclass(frozen=True)
class EditionMutationReceipt:
    """Result of an edition transition including updated config_hash and invalidated caches."""

    action: str
    sop_id: str
    new_version_seq: int
    config_hash: str
    edition_epoch: int
    invalidated_targets: tuple[str, ...] = field(default_factory=tuple)
