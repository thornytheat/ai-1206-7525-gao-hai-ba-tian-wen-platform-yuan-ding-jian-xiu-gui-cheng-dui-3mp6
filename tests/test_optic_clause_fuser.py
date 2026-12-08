"""Unit tests for optic_clause_fuser subpackage."""

from __future__ import annotations

import unittest

from observatory_dome_rag.optic_clause_fuser import (
    OpticClauseFuserService,
    OpticClauseRecord,
)


class TestOpticClauseFuser(unittest.TestCase):
    def setUp(self) -> None:
        self.fuser = OpticClauseFuserService(rrf_k=60)
        self.clauses = [
            OpticClauseRecord(
                clause_id="CL-SHU-01",
                sop_id="SOP-ALI-SHUTTER-v2",
                sop_title="阿里4.2米圆顶双叶快门风载联锁规程",
                station_id="OBS-ALI-5100",
                dome_bay="Ali-4.2m-Dome-A",
                subsystem="shutter_drive",
                clause_code="SHU-LOCK-01",
                equipment_tag="SHUTTER-HYD-A",
                safety_tag="MANDATORY_INTERLOCK",
                text="风速超过16.5 m/s或结霜告警时，双叶快门归零位并断开400V断路器再挂机械插销。",
                exposure_propensity=0.9,
            ),
            OpticClauseRecord(
                clause_id="CL-MIR-01",
                sop_id="SOP-ALI-MIRROR-v2",
                sop_title="阿里4.2米主镜磁控溅射镀铝规程",
                station_id="OBS-ALI-5100",
                dome_bay="Ali-4.2m-Dome-A",
                subsystem="primary_mirror_aluminizing",
                clause_code="COAT-VAC-02",
                equipment_tag="PM-CRYO-PUMP",
                safety_tag="VACUUM_THRESHOLD",
                text="磁控溅射镀铝前镀膜罐高真空度必须优于1.2e-4 Pa且残余水汽分压低于3.0e-5 Pa。",
                exposure_propensity=0.5,
            ),
            OpticClauseRecord(
                clause_id="CL-CRYO-01",
                sop_id="SOP-ALI-CRYO-v3",
                sop_title="阿里冷相机杜瓦回温检修规程",
                station_id="OBS-ALI-5100",
                dome_bay="Ali-1.6m-Dome-B",
                subsystem="cryo_camera_vacuum",
                clause_code="CRYO-WARM-01",
                equipment_tag="CCD-DEWAR-B1",
                safety_tag="THERMAL_SHOCK_GUARD",
                text="CCD冷相机杜瓦回温速率不得超过1.5 K/min，回温至275 K以上方可开启前级干泵旁通阀。",
                exposure_propensity=0.35,
            ),
        ]

    def test_rrf_invariant_to_bm25_scale(self) -> None:
        base_bm25 = {"CL-SHU-01": 4.2, "CL-MIR-01": 2.1, "CL-CRYO-01": 0.9}
        dense = {"CL-SHU-01": 0.62, "CL-MIR-01": 0.89, "CL-CRYO-01": 0.41}
        scaled_bm25 = {k: v * 500.0 for k, v in base_bm25.items()}

        fused_base = self.fuser.fuse_score_dicts(base_bm25, dense)
        fused_scaled = self.fuser.fuse_score_dicts(scaled_bm25, dense)
        self.assertEqual([row[0] for row in fused_base], [row[0] for row in fused_scaled])
        self.assertEqual(fused_base, fused_scaled)

    def test_retrieve_ranks_relevant_mirror_vacuum_clause_first(self) -> None:
        res = self.fuser.retrieve(
            query_text="主镜磁控溅射镀铝高真空度阈值是多少",
            query_terms=("主镜", "镀铝", "高真空"),
            authorized_clauses=self.clauses,
            top_k=3,
            subsystem_hint="primary_mirror_aluminizing",
        )
        self.assertEqual(res.candidates[0].clause.clause_id, "CL-MIR-01")
        self.assertGreater(res.candidates[0].bm25_score, 0.0)
        self.assertGreater(res.candidates[0].dense_score, 0.0)

    def test_empty_authorized_pool_returns_zero_candidates_cleanly(self) -> None:
        res = self.fuser.retrieve(
            query_text="主镜镀铝",
            query_terms=("主镜", "镀铝"),
            authorized_clauses=(),
            top_k=5,
        )
        self.assertEqual(res.candidates, ())
        self.assertEqual(res.diagnostics.corpus_clause_count, 0)
        self.assertIn("EMPTY_AUTHORIZED_CLAUSE_POOL", res.notes)

    def test_ips_propensity_boosts_low_exposure_item_when_tied_in_ranks(self) -> None:
        bm25 = {"A": 5.0, "B": 3.0}
        dense = {"A": 0.5, "B": 0.8}
        equal_prop = self.fuser.fuse_score_dicts(bm25, dense, propensities={"A": 1.0, "B": 1.0})
        debiased = self.fuser.fuse_score_dicts(bm25, dense, propensities={"A": 1.0, "B": 0.25})
        self.assertEqual(equal_prop[0][0], "A")
        self.assertEqual(debiased[0][0], "B")

    def test_dense_vectors_are_l2_normalized_and_deterministic(self) -> None:
        v1 = self.fuser.encode_dense_vector("阿里4.2米圆顶双叶快门风速锁止")
        v2 = self.fuser.encode_dense_vector("阿里4.2米圆顶双叶快门风速锁止")
        self.assertEqual(v1, v2)
        norm_sq = sum(x * x for x in v1)
        self.assertAlmostEqual(norm_sq, 1.0, places=6)

    def test_bm25_scores_only_depend_on_passed_slice(self) -> None:
        slice_a = [self.clauses[0], self.clauses[1]]
        slice_b = [self.clauses[0], self.clauses[1], self.clauses[2]]
        scores_a, _, _, vocab_a = self.fuser.score_bm25(("冷相机", "杜瓦"), slice_a)
        scores_b, _, _, vocab_b = self.fuser.score_bm25(("冷相机", "杜瓦"), slice_b)
        self.assertLess(vocab_a, vocab_b)
        self.assertEqual(scores_a["CL-SHU-01"], 0.0)
        self.assertGreater(scores_b["CL-CRYO-01"], 0.0)


if __name__ == "__main__":
    unittest.main()
