"""Unit tests for astro_ground_check subpackage."""

from __future__ import annotations

import math
import unittest

from observatory_dome_rag.astro_ground_check import (
    AstroGroundCheckService,
    GroundingClause,
)


class TestAstroGroundCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.grounder = AstroGroundCheckService(
            temperature=1.15,
            ood_energy_threshold=-1.35,
            min_grounding_score=0.25,
        )
        self.valid_clauses = [
            GroundingClause(
                clause_id="CL-ALI-M2-02",
                sop_id="SOP-ALI-MIRROR-v2",
                clause_code="COAT-VAC-02",
                equipment_tag="PM-CRYO-PUMP",
                safety_tag="VACUUM_THRESHOLD",
                text="进入磁控溅射镀铝前，镀膜罐高真空度必须稳定优于1.2e-4 Pa且残余水汽分压低于3.0e-5 Pa。",
                bm25_score=5.2,
                dense_score=0.84,
                rrf_score=0.032,
            ),
            GroundingClause(
                clause_id="CL-ALI-S2-01",
                sop_id="SOP-ALI-SHUTTER-v2",
                clause_code="SHU-LOCK-01",
                equipment_tag="SHUTTER-HYD-A",
                safety_tag="MANDATORY_INTERLOCK",
                text="风速持续超过16.5 m/s时必须将双叶快门归零位并断开400V断路器，再挂接机械安全插销。",
                bm25_score=3.1,
                dense_score=0.58,
                rrf_score=0.025,
            ),
        ]

    def test_helmholtz_stability_and_ood_abstention(self) -> None:
        extreme_logits = [500.0, -500.0, 498.0]
        probs = self.grounder.stable_softmax(extreme_logits, temperature=1.0)
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertTrue(all(math.isfinite(p) for p in probs))

        fe_extreme = self.grounder.compute_helmholtz_free_energy(extreme_logits, temperature=1.0)
        self.assertTrue(math.isfinite(fe_extreme))

        ood_clauses = [
            GroundingClause(
                clause_id="CL-LOW",
                sop_id="SOP-NONE",
                clause_code="NA",
                equipment_tag="NA",
                safety_tag="NA",
                text="无关条文",
                bm25_score=0.0,
                dense_score=0.02,
                rrf_score=0.005,
            )
        ]
        report = self.grounder.verify_and_synthesize("如何调节意式咖啡机萃取压力？", ood_clauses)
        self.assertTrue(report.abstained)
        self.assertEqual(report.refusal_reason, "OOD_FREE_ENERGY_EXCEEDED")
        self.assertEqual(report.checklist, ())

    def test_sentence_grounding_accepts_supported_and_rejects_ungrounded(self) -> None:
        drafts = [
            "磁控溅射镀铝前镀膜罐高真空度必须稳定优于1.2e-4 Pa。",
            "建议向圆顶轴承喷洒普通家用植物油进行临时降噪。",
        ]
        report = self.grounder.verify_and_synthesize(
            "主镜镀铝高真空要求",
            self.valid_clauses,
            draft_sentences=drafts,
        )
        self.assertFalse(report.abstained)
        self.assertEqual(len(report.checklist), 1)
        self.assertEqual(report.checklist[0].cited_clause_id, "CL-ALI-M2-02")
        self.assertEqual(len(report.rejected_claims), 1)
        self.assertEqual(report.rejected_claims[0].reason_code, "UNGROUNDED_CLAIM")

    def test_numeric_unit_conflict_blocked(self) -> None:
        drafts = [
            "磁控溅射镀铝前镀膜罐高真空度抽到5.0e-2 Pa即可开始镀膜。",
        ]
        report = self.grounder.verify_and_synthesize(
            "主镜镀铝真空度",
            self.valid_clauses,
            draft_sentences=drafts,
        )
        self.assertTrue(report.abstained)
        self.assertEqual(report.refusal_reason, "ALL_CLAIMS_UNGROUNDED")
        self.assertEqual(report.rejected_claims[0].reason_code, "NUMERIC_UNIT_CONFLICT")

    def test_temperature_scaling_reduces_ece_on_overconfident_logits(self) -> None:
        val_logits = [
            [4.5, 0.2, 0.1],
            [4.4, 0.3, 0.1],
            [0.2, 4.3, 0.1],
            [0.1, 4.2, 0.3],
            [0.2, 0.3, 4.4],
            [0.1, 0.2, 4.1],
            [4.0, 0.4, 0.2],
            [4.1, 0.3, 0.1],
            [0.3, 3.9, 0.2],
            [0.2, 0.3, 3.8],
        ]
        val_targets = [0, 0, 1, 1, 2, 2, 0, 1, 2, 0]
        summary = self.grounder.fit_temperature(val_logits, val_targets)
        self.assertGreater(summary.temperature, 1.0)
        self.assertLess(summary.nll_after, summary.nll_before)
        self.assertLess(summary.ece_after, summary.ece_before)

    def test_empty_clauses_abstains_with_explicit_reason(self) -> None:
        report = self.grounder.verify_and_synthesize("主镜脱膜清洗液温度", ())
        self.assertTrue(report.abstained)
        self.assertEqual(report.refusal_reason, "NO_AUTHORIZED_VALID_EVIDENCE")
        self.assertEqual(report.grounding_coverage, 0.0)

    def test_auto_checklist_synthesis_cites_valid_clauses(self) -> None:
        report = self.grounder.verify_and_synthesize("镀铝前高真空度和快门风速联锁", self.valid_clauses)
        self.assertFalse(report.abstained)
        self.assertEqual(report.grounding_coverage, 1.0)
        self.assertIn("CL-ALI-M2-02", report.cited_clause_ids)


if __name__ == "__main__":
    unittest.main()
