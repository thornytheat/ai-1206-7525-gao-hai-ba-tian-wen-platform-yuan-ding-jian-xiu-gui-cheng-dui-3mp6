"""Data contracts for offline observatory RAG retrieval and grounding evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AstroEvalCase:
    """Single offline evaluation sample for dome SOP retrieval and grounding."""

    case_id: str
    bucket: str
    relevant_clause_ids: tuple[str, ...]
    predicted_clause_ids: tuple[str, ...]
    obsolete_clause_ids: tuple[str, ...] = ()
    unauthorized_clause_ids: tuple[str, ...] = ()
    cited_clause_ids: tuple[str, ...] = ()
    grounding_coverage: float = 0.0
    abstained: bool = False
    expected_abstain: bool = False


@dataclass(frozen=True)
class CaseEvalOutcome:
    """Per-query metric outcome with explicit degenerate state classification."""

    case_id: str
    bucket: str
    status: str
    recall_at_k: float | None
    ndcg_at_k: float | None
    mrr: float | None
    grounding_coverage: float
    obsolete_leaked: bool
    acl_leaked: bool
    abstention_correct: bool


@dataclass(frozen=True)
class BucketEvalSummary:
    """Aggregated evaluation metrics within a single station/subsystem bucket."""

    bucket: str
    total_cases: int
    scorable_cases: int
    empty_relevant_count: int
    empty_prediction_count: int
    bucket_status: str
    metrics_valid: bool
    mean_recall_at_k: float | None
    mean_ndcg_at_k: float | None
    mean_mrr: float | None
    mean_grounding_coverage: float
    obsolete_leak_rate: float
    acl_leak_rate: float
    abstention_accuracy: float


@dataclass(frozen=True)
class AstroEvalReport:
    """Full offline evaluation report across all observatory RAG slices."""

    k: int
    total_cases: int
    scorable_cases: int
    empty_relevant_count: int
    empty_prediction_count: int
    overall_status: str
    metrics_valid: bool
    recall_at_k: float | None
    ndcg_at_k: float | None
    mrr: float | None
    grounding_coverage: float
    obsolete_leak_rate: float
    acl_leak_rate: float
    abstention_accuracy: float
    buckets: tuple[BucketEvalSummary, ...]
    cases: tuple[CaseEvalOutcome, ...] = field(default_factory=tuple)
