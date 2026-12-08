"""Dual-path BM25 + dense semantic clause retriever with RRF rank fusion."""

from .contracts import (
    FusedClauseCandidate,
    FusionDiagnostics,
    OpticClauseRecord,
    RetrievalFusionResult,
)
from .service import OpticClauseFuserService

__all__ = [
    "FusedClauseCandidate",
    "FusionDiagnostics",
    "OpticClauseFuserService",
    "OpticClauseRecord",
    "RetrievalFusionResult",
]
