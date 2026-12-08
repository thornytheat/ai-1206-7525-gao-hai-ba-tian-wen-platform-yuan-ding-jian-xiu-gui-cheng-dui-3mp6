"""Offline Recall@k, NDCG@k, MRR, and grounding evaluator with safe empty-set handling."""

from __future__ import annotations

import math
from typing import Sequence

from .contracts import (
    AstroEvalCase,
    AstroEvalReport,
    BucketEvalSummary,
    CaseEvalOutcome,
)


class AstroRagEvalService:
    """Evaluates retrieval ranking, grounding coverage, and leak rates safely."""

    def __init__(self, k: int = 5) -> None:
        if k <= 0:
            raise ValueError("Evaluation cutoff k must be positive.")
        self.k = k

    @staticmethod
    def _compute_dcg(relevances: Sequence[int]) -> float:
        total = 0.0
        for idx, rel in enumerate(relevances, start=1):
            if rel > 0:
                total += (2**rel - 1) / math.log2(idx + 1)
        return total

    def score_case(self, case: AstroEvalCase, k: int | None = None) -> CaseEvalOutcome:
        """Compute Recall@k, NDCG@k, MRR, and leak flags for a single query."""
        cutoff = k or self.k
        rel_set = set(case.relevant_clause_ids)
        preds = list(dict.fromkeys(case.predicted_clause_ids))[:cutoff]
        cited_or_pred = set(preds) | set(case.cited_clause_ids)

        obsolete_leaked = bool(cited_or_pred & set(case.obsolete_clause_ids))
        acl_leaked = bool(cited_or_pred & set(case.unauthorized_clause_ids))
        abstention_correct = bool(case.abstained) == bool(case.expected_abstain)

        if not rel_set:
            return CaseEvalOutcome(
                case_id=case.case_id,
                bucket=case.bucket,
                status="EMPTY_RELEVANT_SET",
                recall_at_k=None,
                ndcg_at_k=None,
                mrr=None,
                grounding_coverage=round(case.grounding_coverage, 4),
                obsolete_leaked=obsolete_leaked,
                acl_leaked=acl_leaked,
                abstention_correct=abstention_correct,
            )

        if not preds:
            return CaseEvalOutcome(
                case_id=case.case_id,
                bucket=case.bucket,
                status="EMPTY_PREDICTIONS",
                recall_at_k=0.0,
                ndcg_at_k=0.0,
                mrr=0.0,
                grounding_coverage=round(case.grounding_coverage, 4),
                obsolete_leaked=obsolete_leaked,
                acl_leaked=acl_leaked,
                abstention_correct=abstention_correct,
            )

        hits = sum(1 for pid in preds if pid in rel_set)
        recall = hits / len(rel_set)

        gains = [1 if pid in rel_set else 0 for pid in preds]
        dcg = self._compute_dcg(gains)
        ideal_len = min(cutoff, len(rel_set))
        idcg = self._compute_dcg([1] * ideal_len)
        ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

        mrr = 0.0
        for rank, pid in enumerate(preds, start=1):
            if pid in rel_set:
                mrr = 1.0 / rank
                break

        return CaseEvalOutcome(
            case_id=case.case_id,
            bucket=case.bucket,
            status="SCORED",
            recall_at_k=round(recall, 6),
            ndcg_at_k=round(ndcg, 6),
            mrr=round(mrr, 6),
            grounding_coverage=round(case.grounding_coverage, 4),
            obsolete_leaked=obsolete_leaked,
            acl_leaked=acl_leaked,
            abstention_correct=abstention_correct,
        )

    def _aggregate_bucket(
        self,
        bucket_name: str,
        outcomes: Sequence[CaseEvalOutcome],
    ) -> BucketEvalSummary:
        total = len(outcomes)
        empty_rel = sum(1 for o in outcomes if o.status == "EMPTY_RELEVANT_SET")
        empty_pred = sum(1 for o in outcomes if o.status == "EMPTY_PREDICTIONS")
        scorable = [o for o in outcomes if o.status != "EMPTY_RELEVANT_SET"]

        avg_grounding = sum(o.grounding_coverage for o in outcomes) / max(1, total)
        obs_rate = sum(1 for o in outcomes if o.obsolete_leaked) / max(1, total)
        acl_rate = sum(1 for o in outcomes if o.acl_leaked) / max(1, total)
        abs_acc = sum(1 for o in outcomes if o.abstention_correct) / max(1, total)

        if not scorable:
            return BucketEvalSummary(
                bucket=bucket_name,
                total_cases=total,
                scorable_cases=0,
                empty_relevant_count=empty_rel,
                empty_prediction_count=empty_pred,
                bucket_status="ALL_NEGATIVE_BUCKET",
                metrics_valid=False,
                mean_recall_at_k=None,
                mean_ndcg_at_k=None,
                mean_mrr=None,
                mean_grounding_coverage=round(avg_grounding, 4),
                obsolete_leak_rate=round(obs_rate, 4),
                acl_leak_rate=round(acl_rate, 4),
                abstention_accuracy=round(abs_acc, 4),
            )

        mean_recall = sum(o.recall_at_k or 0.0 for o in scorable) / len(scorable)
        mean_ndcg = sum(o.ndcg_at_k or 0.0 for o in scorable) / len(scorable)
        mean_mrr = sum(o.mrr or 0.0 for o in scorable) / len(scorable)

        status = "OK" if empty_pred == 0 and empty_rel == 0 else "PARTIAL_DEGENERATE"
        return BucketEvalSummary(
            bucket=bucket_name,
            total_cases=total,
            scorable_cases=len(scorable),
            empty_relevant_count=empty_rel,
            empty_prediction_count=empty_pred,
            bucket_status=status,
            metrics_valid=True,
            mean_recall_at_k=round(mean_recall, 6),
            mean_ndcg_at_k=round(mean_ndcg, 6),
            mean_mrr=round(mean_mrr, 6),
            mean_grounding_coverage=round(avg_grounding, 4),
            obsolete_leak_rate=round(obs_rate, 4),
            acl_leak_rate=round(acl_rate, 4),
            abstention_accuracy=round(abs_acc, 4),
        )

    def evaluate(
        self,
        cases: Sequence[AstroEvalCase],
        k: int | None = None,
    ) -> AstroEvalReport:
        """Evaluate all cases and guard against empty sets and all-negative buckets."""
        cutoff = k or self.k
        if not cases:
            return AstroEvalReport(
                k=cutoff,
                total_cases=0,
                scorable_cases=0,
                empty_relevant_count=0,
                empty_prediction_count=0,
                overall_status="EMPTY_DATASET",
                metrics_valid=False,
                recall_at_k=None,
                ndcg_at_k=None,
                mrr=None,
                grounding_coverage=0.0,
                obsolete_leak_rate=0.0,
                acl_leak_rate=0.0,
                abstention_accuracy=0.0,
                buckets=(),
                cases=(),
            )

        outcomes = [self.score_case(c, k=cutoff) for c in cases]
        by_bucket: dict[str, list[CaseEvalOutcome]] = {}
        for outcome in outcomes:
            by_bucket.setdefault(outcome.bucket, []).append(outcome)

        bucket_summaries = tuple(
            self._aggregate_bucket(b_name, by_bucket[b_name])
            for b_name in sorted(by_bucket)
        )

        overall = self._aggregate_bucket("__overall__", outcomes)
        overall_status = (
            "ALL_NEGATIVE_BUCKET"
            if overall.scorable_cases == 0
            else ("OK" if overall.empty_prediction_count == 0 else "HAS_EMPTY_PREDICTIONS")
        )
        return AstroEvalReport(
            k=cutoff,
            total_cases=overall.total_cases,
            scorable_cases=overall.scorable_cases,
            empty_relevant_count=overall.empty_relevant_count,
            empty_prediction_count=overall.empty_prediction_count,
            overall_status=overall_status,
            metrics_valid=overall.metrics_valid,
            recall_at_k=overall.mean_recall_at_k,
            ndcg_at_k=overall.mean_ndcg_at_k,
            mrr=overall.mean_mrr,
            grounding_coverage=overall.mean_grounding_coverage,
            obsolete_leak_rate=overall.obsolete_leak_rate,
            acl_leak_rate=overall.acl_leak_rate,
            abstention_accuracy=overall.abstention_accuracy,
            buckets=bucket_summaries,
            cases=tuple(outcomes),
        )
