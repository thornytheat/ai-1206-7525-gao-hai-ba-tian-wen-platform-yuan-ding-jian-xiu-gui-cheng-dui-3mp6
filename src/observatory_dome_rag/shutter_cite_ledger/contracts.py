"""Data contracts for SHA-256 hash-chained citation audit and atomic export."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LedgerEntryRecord:
    """Single tamper-evident citation or abstention audit entry."""

    entry_seq: int
    request_id: str
    station_id: str
    engineer_role: str
    config_hash: str
    cited_clauses: tuple[str, ...]
    blocked_obsolete: tuple[str, ...]
    pruned_acl: tuple[str, ...]
    abstained: bool
    refusal_reason: str
    prev_hash: str
    entry_hash: str
    created_at: str
    deduplicated: bool = False


@dataclass(frozen=True)
class LedgerPreInsertDecision:
    """Authoritative field override computed inside the append transaction.

    Produced by the pipeline's pre-insert guard so that a concurrent edition
    revocation/supersession landing before issuance is reflected in both the
    checklist and the ledger entry atomically.
    """

    config_hash: str
    cited_clauses: tuple[str, ...]
    blocked_obsolete: tuple[str, ...]
    pruned_acl: tuple[str, ...]
    abstained: bool
    refusal_reason: str


@dataclass(frozen=True)
class LedgerVerificationResult:
    """Integrity verification outcome across the entire SHA-256 audit chain."""

    valid: bool
    total_entries: int
    head_hash: str
    broken_seq: int | None = None
    reason_code: str = "CHAIN_INTACT"
    detail: str = ""


@dataclass(frozen=True)
class AtomicExportReceipt:
    """Confirmation metadata from temp-file fsync + os.replace export."""

    target_path: str
    entry_count: int
    head_hash: str
    bytes_written: int
    config_hash: str
    notes: tuple[str, ...] = field(default_factory=tuple)
