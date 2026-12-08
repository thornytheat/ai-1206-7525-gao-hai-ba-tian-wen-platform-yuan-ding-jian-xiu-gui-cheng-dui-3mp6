"""Data contracts for BM25 sparse and dense semantic clause RRF fusion."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class OpticClauseRecord:
    """Authorized, temporally valid SOP clause eligible for retrieval scoring."""

    clause_id: str
    sop_id: str
    sop_title: str
    station_id: str
    dome_bay: str
    subsystem: str
    clause_code: str
    equipment_tag: str
    safety_tag: str
    text: str
    exposure_propensity: float = 1.0


@dataclass(frozen=True)
class FusedClauseCandidate:
    """Ranked clause candidate carrying sparse, dense, and RRF fusion evidence."""

    clause: OpticClauseRecord
    bm25_score: float
    dense_score: float
    bm25_rank: int
    dense_rank: int
    rrf_score: float
    ips_weight: float
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class FusionDiagnostics:
    """Corpus-slice statistics verifying pre-pruned retrieval isolation."""

    corpus_clause_count: int
    avg_doc_length: float
    vocabulary_size: int
    rrf_k: int
    bm25_scale_invariant: bool = True


@dataclass(frozen=True)
class RetrievalFusionResult:
    """Top-K RRF fused clauses and per-retriever diagnostic metadata."""

    query_terms: tuple[str, ...]
    candidates: tuple[FusedClauseCandidate, ...]
    diagnostics: FusionDiagnostics
    notes: tuple[str, ...] = field(default_factory=tuple)
