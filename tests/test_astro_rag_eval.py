"""Unit tests for astro_rag_eval subpackage."""

from __future__ import annotations

import unittest

from observatory_dome_rag.astro_rag_eval import (
    AstroEvalCase,
    AstroRagEvalService,
)


class TestAstroRagEval(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = AstroRagEvalService(k=5)

    def test_exact_recall_ndcg_and_mrr_calculation(self) -> None:
        case = AstroEvalCase(
            case_id="C1",
            bucket="OBS-ALI-5100",
            relevant_clause_ids=("A", "B"),
            predicted_clause_ids=("X", "A", "B"),
            cited_clause_ids=("A", "B"),
            grounding_coverage=1.0,
        )
        report = self.evaluator.evaluate([case])
        self.assertTrue(report.metrics_valid)
        self.assertAlmostEqual(report.recall_at_k or 0.0, 1.0, places=6)
        self.assertAlmostEqual(report.mrr or 0.0, 0.5, places=6)
        self.assertGreater(report.ndcg_at_k or 0.0, 0.6)
        self.assertLess(report.ndcg_at_k or 1.0, 1.0)

    def test_empty_relevant_and_empty_predictions_handled_without_zero_division(self) -> None:
        cases = [
            AstroEvalCase(
                case_id="E-REL",
                bucket="DEGEN",
                relevant_clause_ids=(),
                predicted_clause_ids=(),
                abstained=True,
                expected_abstain=True,
            ),
            AstroEvalCase(
                case_id="E-PRED",
                bucket="SCORED_MISS",
                relevant_clause_ids=("CL-1",),
                predicted_clause_ids=(),
                abstained=True,
                expected_abstain=False,
            ),
        ]
        report = self.evaluator.evaluate(cases)
        self.assertEqual(report.empty_relevant_count, 1)
        self.assertEqual(report.empty_prediction_count, 1)
        self.assertEqual(report.cases[0].status, "EMPTY_RELEVANT_SET")
        self.assertIsNone(report.cases[0].recall_at_k)
        self.assertEqual(report.cases[1].status, "EMPTY_PREDICTIONS")
        self.assertEqual(report.recall_at_k, 0.0)
        self.assertEqual(report.ndcg_at_k, 0.0)
        self.assertEqual(report.mrr, 0.0)

    def test_all_negative_bucket_flags_metrics_invalid(self) -> None:
        cases = [
            AstroEvalCase(
                case_id="NEG-1",
                bucket="OOD_ONLY",
                relevant_clause_ids=(),
                predicted_clause_ids=(),
                abstained=True,
                expected_abstain=True,
            ),
            AstroEvalCase(
                case_id="NEG-2",
                bucket="OOD_ONLY",
                relevant_clause_ids=(),
                predicted_clause_ids=("CL-X",),
                abstained=False,
                expected_abstain=True,
            ),
        ]
        report = self.evaluator.evaluate(cases)
        self.assertEqual(report.overall_status, "ALL_NEGATIVE_BUCKET")
        self.assertFalse(report.metrics_valid)
        self.assertIsNone(report.recall_at_k)
        self.assertAlmostEqual(report.abstention_accuracy, 0.5, places=4)

    def test_obsolete_and_acl_leak_rates_detected(self) -> None:
        cases = [
            AstroEvalCase(
                case_id="LEAK-1",
                bucket="ALI",
                relevant_clause_ids=("CL-NEW",),
                predicted_clause_ids=("CL-OBS", "CL-NEW"),
                obsolete_clause_ids=("CL-OBS",),
                unauthorized_clause_ids=("CL-SEC",),
                cited_clause_ids=("CL-OBS",),
                grounding_coverage=0.5,
            ),
            AstroEvalCase(
                case_id="CLEAN-2",
                bucket="ALI",
                relevant_clause_ids=("CL-NEW",),
                predicted_clause_ids=("CL-NEW",),
                obsolete_clause_ids=("CL-OBS",),
                unauthorized_clause_ids=("CL-SEC",),
                cited_clause_ids=("CL-NEW",),
                grounding_coverage=1.0,
            ),
        ]
        report = self.evaluator.evaluate(cases)
        self.assertAlmostEqual(report.obsolete_leak_rate, 0.5, places=4)
        self.assertAlmostEqual(report.acl_leak_rate, 0.0, places=4)

    def test_empty_dataset_returns_explicit_empty_status(self) -> None:
        report = self.evaluator.evaluate(())
        self.assertEqual(report.overall_status, "EMPTY_DATASET")
        self.assertFalse(report.metrics_valid)
        self.assertEqual(report.total_cases, 0)

    def test_duplicate_predictions_deduplicated_before_cutoff(self) -> None:
        case = AstroEvalCase(
            case_id="DUP-1",
            bucket="ALI",
            relevant_clause_ids=("CL-1", "CL-2"),
            predicted_clause_ids=("CL-1", "CL-1", "CL-1", "CL-2"),
        )
        outcome = self.evaluator.score_case(case, k=2)
        self.assertAlmostEqual(outcome.recall_at_k or 0.0, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
