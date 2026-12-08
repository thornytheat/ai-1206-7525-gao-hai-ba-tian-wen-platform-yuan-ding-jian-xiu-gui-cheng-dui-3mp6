"""Unit tests for station_acl_pruner subpackage."""

from __future__ import annotations

import unittest

from observatory_dome_rag.station_acl_pruner import (
    AclCorpusDocument,
    StationAclPrunerService,
    TemporaryBayPermit,
)


class TestStationAclPruner(unittest.TestCase):
    def setUp(self) -> None:
        self.pruner = StationAclPrunerService()
        self.corpus = [
            AclCorpusDocument(
                sop_id="SOP-ALI-SHUTTER",
                station_id="OBS-ALI-5100",
                dome_bay="Ali-4.2m-Dome-A",
                subsystem="shutter_drive",
                required_clearance="L2_STATION_OPS",
            ),
            AclCorpusDocument(
                sop_id="SOP-ALI-MIRROR",
                station_id="OBS-ALI-5100",
                dome_bay="Ali-4.2m-Dome-A",
                subsystem="primary_mirror_aluminizing",
                required_clearance="L3_CRYO_OPTICS",
            ),
            AclCorpusDocument(
                sop_id="SOP-ALI-OVERRIDE",
                station_id="OBS-ALI-5100",
                dome_bay="Ali-4.2m-Dome-A",
                subsystem="emergency_interlock",
                required_clearance="L4_SAFETY_OVERRIDE",
            ),
            AclCorpusDocument(
                sop_id="SOP-LEN-AZIMUTH",
                station_id="OBS-LEN-4200",
                dome_bay="Lenghu-2.5m-Dome-A",
                subsystem="azimuth_rail",
                required_clearance="L2_STATION_OPS",
            ),
        ]

    def test_cross_station_and_higher_clearance_pruned_before_scoring(self) -> None:
        ctx = self.pruner.build_context(
            engineer_id="eng-ali-01",
            role="dome_operator",
            station_id="OBS-ALI-5100",
            evaluated_at="2026-06-15T12:00:00Z",
        )
        res = self.pruner.prune_before_scoring(ctx, self.corpus, config_hash="hash-v1")
        self.assertEqual(res.authorized_ids, ("SOP-ALI-SHUTTER",))
        reasons = {r.sop_id: r.reason_code for r in res.pruned_records}
        self.assertEqual(reasons["SOP-ALI-MIRROR"], "ACL_CLEARANCE_INSUFFICIENT")
        self.assertEqual(reasons["SOP-ALI-OVERRIDE"], "ACL_CLEARANCE_INSUFFICIENT")
        self.assertEqual(reasons["SOP-LEN-AZIMUTH"], "ACL_STATION_MISMATCH")

    def test_bay_restriction_filters_disallowed_dome_bay(self) -> None:
        ctx = self.pruner.build_context(
            engineer_id="eng-ali-02",
            role="cryo_specialist",
            station_id="OBS-ALI-5100",
            allowed_bays=("Ali-1.6m-Dome-B",),
            evaluated_at="2026-06-15T12:00:00Z",
        )
        res = self.pruner.prune_before_scoring(ctx, self.corpus, config_hash="hash-v1")
        self.assertEqual(res.authorized_ids, ())
        self.assertEqual(res.pruned_records[0].reason_code, "ACL_BAY_RESTRICTED")

    def test_temporary_permit_half_open_window_grants_and_expires(self) -> None:
        permit = TemporaryBayPermit(
            permit_id="PRM-99",
            station_id="OBS-ALI-5100",
            dome_bay="Ali-4.2m-Dome-A",
            subsystem="primary_mirror_aluminizing",
            granted_clearance="L3_CRYO_OPTICS",
            valid_from="2026-06-15T08:00:00Z",
            valid_until="2026-06-15T18:00:00Z",
        )
        inside_ctx = self.pruner.build_context(
            engineer_id="eng-temp",
            role="dome_operator",
            station_id="OBS-ALI-5100",
            temporary_permits=(permit,),
            evaluated_at="2026-06-15T08:00:00Z",
        )
        res_in = self.pruner.prune_before_scoring(inside_ctx, self.corpus, config_hash="hash-v1")
        self.assertIn("SOP-ALI-MIRROR", res_in.authorized_ids)

        end_ctx = self.pruner.build_context(
            engineer_id="eng-temp",
            role="dome_operator",
            station_id="OBS-ALI-5100",
            temporary_permits=(permit,),
            evaluated_at="2026-06-15T18:00:00Z",
        )
        res_end = self.pruner.prune_before_scoring(end_ctx, self.corpus, config_hash="hash-v1")
        self.assertNotIn("SOP-ALI-MIRROR", res_end.authorized_ids)

    def test_config_hash_rotation_invalidates_acl_cache(self) -> None:
        ctx = self.pruner.build_context(
            engineer_id="eng-cache",
            role="dome_operator",
            station_id="OBS-ALI-5100",
            evaluated_at="2026-06-15T12:00:00Z",
        )
        r1 = self.pruner.prune_before_scoring(ctx, self.corpus, config_hash="hash-a")
        r2 = self.pruner.prune_before_scoring(ctx, self.corpus, config_hash="hash-a")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        r3 = self.pruner.prune_before_scoring(ctx, self.corpus, config_hash="hash-b")
        self.assertFalse(r3.cache_hit)
        self.assertGreater(r3.cache_epoch, r2.cache_epoch)

    def test_role_ceiling_enforced_against_escalation(self) -> None:
        with self.assertRaises(ValueError):
            self.pruner.build_context(
                engineer_id="eng-bad",
                role="trainee_tech",
                station_id="OBS-ALI-5100",
                clearance_level="L4_SAFETY_OVERRIDE",
            )

    def test_unknown_document_clearance_denied_safely(self) -> None:
        ctx = self.pruner.build_context(
            engineer_id="eng-chief",
            role="chief_engineer",
            station_id="OBS-ALI-5100",
            evaluated_at="2026-06-15T12:00:00Z",
        )
        weird_doc = [
            AclCorpusDocument(
                sop_id="SOP-WEIRD",
                station_id="OBS-ALI-5100",
                dome_bay="Ali-4.2m-Dome-A",
                subsystem="shutter_drive",
                required_clearance="L9_UNKNOWN",
            )
        ]
        res = self.pruner.prune_before_scoring(ctx, weird_doc, config_hash="hash-x")
        self.assertEqual(res.authorized_ids, ())
        self.assertEqual(res.pruned_records[0].reason_code, "ACL_UNKNOWN_CLEARANCE")


if __name__ == "__main__":
    unittest.main()
