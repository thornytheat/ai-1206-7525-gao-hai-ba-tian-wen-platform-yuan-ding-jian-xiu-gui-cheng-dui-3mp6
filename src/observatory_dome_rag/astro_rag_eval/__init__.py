"""Offline RAG retrieval and grounding evaluator with degenerate-bucket guards."""

from .contracts import (
    AstroEvalCase,
    AstroEvalReport,
    BucketEvalSummary,
    CaseEvalOutcome,
)
from .service import AstroRagEvalService

__all__ = [
    "AstroEvalCase",
    "AstroEvalReport",
    "AstroRagEvalService",
    "BucketEvalSummary",
    "CaseEvalOutcome",
]
