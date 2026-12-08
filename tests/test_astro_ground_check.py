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


class TestClauseBundlingAndLimitBasis(unittest.TestCase):
    """Combinability of split condition/limit clauses and strict dimension+value basis."""

    def setUp(self) -> None:
        self.grounder = AstroGroundCheckService(
            temperature=1.15,
            ood_energy_threshold=-1.35,
            min_grounding_score=0.25,
        )
        self.az_condition = GroundingClause(
            clause_id="CL-ALI-AZ1-01",
            sop_id="SOP-ALI-AZMOTOR-v1",
            clause_code="AZM-COND-01",
            equipment_tag="AZ-MOTOR-ALI42",
            safety_tag="APPLIES_WHEN",
            text="适用条件：阿里4.2米圆顶方位驱动电机解体检修仅在圆顶归零位、方位随动联锁挂签且环境风速低于10.0 m/s时适用。",
            bm25_score=4.0,
            dense_score=0.7,
            rrf_score=0.03,
        )
        self.az_limit = GroundingClause(
            clause_id="CL-ALI-AZ1-02",
            sop_id="SOP-ALI-AZMOTOR-v1",
            clause_code="AZM-TORQ-02",
            equipment_tag="AZ-MOTOR-ALI42",
            safety_tag="TORQUE_LIMIT",
            text="方位驱动电机地脚螺栓复紧力矩限值为85 N·m，复紧后须点检防松标记并记录力矩扳手编号。",
            bm25_score=4.2,
            dense_score=0.72,
            rrf_score=0.031,
        )
        self.shutter_encoder_limit = GroundingClause(
            clause_id="CL-ALI-S2-02",
            sop_id="SOP-ALI-SHUTTER-v2",
            clause_code="SHU-LOCK-02",
            equipment_tag="SHUTTER-ENC-A2",
            safety_tag="TORQUE_LIMIT",
            text="检修快门同步齿形带前需确认液压蓄能器泄压至0.2 MPa以下，并用力矩扳手按45 N·m复紧编码器联轴器。",
            bm25_score=3.5,
            dense_score=0.6,
            rrf_score=0.026,
        )
        self.mirror_clean = GroundingClause(
            clause_id="CL-ALI-M2-01",
            sop_id="SOP-ALI-MIRROR-v2",
            clause_code="COAT-STRIP-01",
            equipment_tag="PM-COAT-CHAMBER",
            safety_tag="OPTIC_SURFACE_GUARD",
            text="主镜铝膜脱附严禁使用强热碱浸泡，须用中性氯化铁稀释液配合无尘去离子水雾化清洗，清洗液温度控制在18至22摄氏度。",
            bm25_score=4.5,
            dense_score=0.75,
            rrf_score=0.03,
        )
        self.mirror_vacuum = GroundingClause(
            clause_id="CL-ALI-M2-02",
            sop_id="SOP-ALI-MIRROR-v2",
            clause_code="COAT-VAC-02",
            equipment_tag="PM-CRYO-PUMP",
            safety_tag="VACUUM_THRESHOLD",
            text="进入磁控溅射镀铝前，镀膜罐高真空度必须稳定优于1.2e-4 Pa且残余水汽分压低于3.0e-5 Pa。",
            bm25_score=5.2,
            dense_score=0.84,
            rrf_score=0.032,
        )

    def test_split_condition_and_limit_combine_within_same_equipment(self) -> None:
        drafts = [
            "圆顶归零位且方位随动联锁挂签、环境风速低于10.0 m/s后，按85 N·m复紧方位驱动电机地脚螺栓。",
        ]
        report = self.grounder.verify_and_synthesize(
            "方位驱动电机解体检修",
            [self.az_condition, self.az_limit],
            draft_sentences=drafts,
        )
        self.assertFalse(report.abstained)
        self.assertEqual(len(report.checklist), 1)
        item = report.checklist[0]
        self.assertEqual(
            set(item.cited_clause_ids), {"CL-ALI-AZ1-01", "CL-ALI-AZ1-02"}
        )
        self.assertIn("CL-ALI-AZ1-01", report.cited_clause_ids)
        self.assertIn("CL-ALI-AZ1-02", report.cited_clause_ids)

    def test_cross_equipment_torque_splicing_rejected(self) -> None:
        drafts = [
            "按45 N·m复紧方位驱动电机地脚螺栓并点检防松标记。",
        ]
        report = self.grounder.verify_and_synthesize(
            "方位驱动电机地脚螺栓力矩",
            [self.az_condition, self.az_limit, self.shutter_encoder_limit],
            draft_sentences=drafts,
        )
        self.assertTrue(report.abstained)
        self.assertEqual(len(report.checklist), 0)
        self.assertEqual(report.rejected_claims[0].reason_code, "NUMERIC_UNIT_CONFLICT")

    def test_missing_dimension_basis_not_passed_by_similar_wording(self) -> None:
        drafts = [
            "按85 N复紧方位驱动电机地脚螺栓并点检防松标记。",
        ]
        report = self.grounder.verify_and_synthesize(
            "方位驱动电机地脚螺栓力矩",
            [self.az_condition, self.az_limit],
            draft_sentences=drafts,
        )
        self.assertTrue(report.abstained)
        self.assertEqual(report.rejected_claims[0].reason_code, "LIMIT_BASIS_NOT_FOUND")

    def test_temperature_range_condition_accepts_in_range_value(self) -> None:
        drafts = [
            "主镜铝膜脱附清洗液温度控制在20摄氏度。",
        ]
        report = self.grounder.verify_and_synthesize(
            "主镜脱膜清洗液温度",
            [self.mirror_clean],
            draft_sentences=drafts,
        )
        self.assertFalse(report.abstained)
        self.assertEqual(report.checklist[0].cited_clause_id, "CL-ALI-M2-01")

    def test_equivalent_value_in_other_unit_of_same_dimension_accepted(self) -> None:
        drafts = [
            "镀膜罐高真空度必须稳定优于0.12 mPa。",
        ]
        report = self.grounder.verify_and_synthesize(
            "镀膜前高真空度",
            [self.mirror_vacuum],
            draft_sentences=drafts,
        )
        self.assertFalse(report.abstained)
        self.assertEqual(report.checklist[0].cited_clause_id, "CL-ALI-M2-02")

    def test_same_wording_different_dimension_value_rejected(self) -> None:
        drafts = [
            "镀膜罐高真空度必须稳定优于1.2e-4 mbar。",
        ]
        report = self.grounder.verify_and_synthesize(
            "镀膜前高真空度",
            [self.mirror_vacuum],
            draft_sentences=drafts,
        )
        self.assertTrue(report.abstained)
        self.assertEqual(report.rejected_claims[0].reason_code, "NUMERIC_UNIT_CONFLICT")


if __name__ == "__main__":
    unittest.main()
