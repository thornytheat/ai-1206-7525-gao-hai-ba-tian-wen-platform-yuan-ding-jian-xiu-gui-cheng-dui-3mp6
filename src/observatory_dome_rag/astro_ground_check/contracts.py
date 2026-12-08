"""Data contracts for sentence-level grounding and Helmholtz free-energy abstention."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GroundingClause:
    """Self-contained valid SOP clause input for citation grounding."""

    clause_id: str
    sop_id: str
    clause_code: str
    equipment_tag: str
    safety_tag: str
    text: str
    bm25_score: float
    dense_score: float
    rrf_score: float


@dataclass(frozen=True)
class GroundedChecklistItem:
    """Verified maintenance checklist sentence bound to a specific SOP clause."""

    step_index: int
    sentence: str
    cited_clause_id: str
    cited_sop_id: str
    clause_code: str
    equipment_tag: str
    grounding_score: float
    evidence_quote: str
    cited_clause_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RejectedClaimRecord:
    """Claim stripped due to insufficient clause support or numeric/unit conflict."""

    sentence: str
    reason_code: str
    detail: str


@dataclass(frozen=True)
class TemperatureCalibrationSummary:
    """Calibration metrics before and after temperature scaling."""

    temperature: float
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float


@dataclass(frozen=True)
class GroundingReport:
    """Final grounding and OOD abstention verdict for a dome maintenance query."""

    abstained: bool
    refusal_reason: str
    free_energy: float
    energy_threshold: float
    calibrated_confidence: float
    grounding_coverage: float
    checklist: tuple[GroundedChecklistItem, ...]
    rejected_claims: tuple[RejectedClaimRecord, ...]
    cited_clause_ids: tuple[str, ...]
    diagnostics: tuple[str, ...] = field(default_factory=tuple)
