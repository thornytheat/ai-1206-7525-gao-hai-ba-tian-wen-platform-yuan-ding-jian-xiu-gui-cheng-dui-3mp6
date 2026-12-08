"""Unit tests for mirror_rev_resolver subpackage."""

from __future__ import annotations

import unittest

from observatory_dome_rag.mirror_rev_resolver import (
    MirrorEditionNode,
    MirrorRevResolverService,
)


class TestMirrorRevResolver(unittest.TestCase):
    def setUp(self) -> None:
        self.resolver = MirrorRevResolverService()

    def test_revision_cycle_broken_and_quarantined(self) -> None:
        editions = [
            MirrorEditionNode(
                sop_id="SOP-CYC-A",
                sop_family="FAM_CYC",
                version_seq=1,
                status="ACTIVE",
                supersedes_id="SOP-CYC-B",
                superseded_by_id="SOP-CYC-B",
                effective_start="2025-01-01T00:00:00Z",
                effective_end="2028-01-01T00:00:00Z",
            ),
            MirrorEditionNode(
                sop_id="SOP-CYC-B",
                sop_family="FAM_CYC",
                version_seq=2,
                status="ACTIVE",
                supersedes_id="SOP-CYC-A",
                superseded_by_id="SOP-CYC-A",
                effective_start="2025-02-01T00:00:00Z",
                effective_end="2028-01-01T00:00:00Z",
            ),
            MirrorEditionNode(
                sop_id="SOP-SELF",
                sop_family="FAM_SELF",
                version_seq=1,
                status="ACTIVE",
                supersedes_id="SOP-SELF",
                effective_start="2025-01-01T00:00:00Z",
                effective_end="2028-01-01T00:00:00Z",
            ),
        ]
        res = self.resolver.resolve(editions, "2026-06-15T12:00:00Z", config_hash="cyc-1")
        self.assertEqual(res.active_sop_ids, ())
        self.assertGreaterEqual(len(res.cycles_detected), 2)
        reasons = {b.sop_id: b.reason_code for b in res.blocked_revisions}
        self.assertEqual(reasons["SOP-CYC-A"], "REVISION_CYCLE_DETECTED")
        self.assertEqual(reasons["SOP-CYC-B"], "REVISION_CYCLE_DETECTED")
        self.assertEqual(reasons["SOP-SELF"], "REVISION_CYCLE_DETECTED")

    def test_half_open_boundary_and_overlap_conflict(self) -> None:
        editions = [
            MirrorEditionNode(
                sop_id="SOP-M-V1",
                sop_family="MIRROR_COAT",
                version_seq=1,
                status="ACTIVE",
                effective_start="2025-01-01T00:00:00+08:00",
                effective_end="2026-06-15T12:00:00Z",
            ),
            MirrorEditionNode(
                sop_id="SOP-M-V2",
                sop_family="MIRROR_COAT",
                version_seq=2,
                status="ACTIVE",
                effective_start="2026-06-15T12:00:00Z",
                effective_end="2028-01-01T00:00:00Z",
            ),
            MirrorEditionNode(
                sop_id="SOP-OV-LOW",
                sop_family="SHUTTER_OP",
                version_seq=1,
                status="ACTIVE",
                effective_start="2025-01-01T00:00:00Z",
                effective_end="2027-01-01T00:00:00Z",
            ),
            MirrorEditionNode(
                sop_id="SOP-OV-HIGH",
                sop_family="SHUTTER_OP",
                version_seq=3,
                status="ACTIVE",
                effective_start="2026-01-01T00:00:00Z",
                effective_end="2028-01-01T00:00:00Z",
            ),
        ]
        res = self.resolver.resolve(editions, "2026-06-15T12:00:00Z", config_hash="bnd-1")
        self.assertEqual(set(res.active_sop_ids), {"SOP-M-V2", "SOP-OV-HIGH"})
        self.assertEqual(len(res.overlap_conflicts), 1)
        self.assertEqual(res.overlap_conflicts[0].winner_sop_id, "SOP-OV-HIGH")
        self.assertEqual(res.overlap_conflicts[0].shadowed_sop_id, "SOP-OV-LOW")

    def test_obsolete_superseded_and_revoked_blocked(self) -> None:
        editions = [
            MirrorEditionNode(
                sop_id="SOP-OBS",
                sop_family="F1",
                version_seq=1,
                status="OBSOLETE",
                effective_start="2024-01-01T00:00:00Z",
                effective_end="2028-01-01T00:00:00Z",
            ),
            MirrorEditionNode(
                sop_id="SOP-REV",
                sop_family="F2",
                version_seq=1,
                status="REVOKED",
                effective_start="2024-01-01T00:00:00Z",
                effective_end="2028-01-01T00:00:00Z",
            ),
            MirrorEditionNode(
                sop_id="SOP-SUP-BY-LINK",
                sop_family="F3",
                version_seq=1,
                status="ACTIVE",
                superseded_by_id="SOP-NEW",
                effective_start="2024-01-01T00:00:00Z",
                effective_end="2028-01-01T00:00:00Z",
            ),
            MirrorEditionNode(
                sop_id="SOP-NEW",
                sop_family="F3",
                version_seq=2,
                status="ACTIVE",
                supersedes_id="SOP-SUP-BY-LINK",
                effective_start="2025-01-01T00:00:00Z",
                effective_end="2028-01-01T00:00:00Z",
            ),
        ]
        res = self.resolver.resolve(editions, "2026-06-15T12:00:00Z", config_hash="obs-1")
        self.assertEqual(res.active_sop_ids, ("SOP-NEW",))
        reasons = {b.sop_id: b.reason_code for b in res.blocked_revisions}
        self.assertEqual(reasons["SOP-OBS"], "OBSOLETE_PROCEDURE_BLOCKED")
        self.assertEqual(reasons["SOP-REV"], "REVOKED_EDITION_BLOCKED")
        self.assertEqual(reasons["SOP-SUP-BY-LINK"], "SUPERSEDED_BY_NEWER_EDITION")

    def test_inverted_or_empty_window_rejected(self) -> None:
        editions = [
            MirrorEditionNode(
                sop_id="SOP-INV",
                sop_family="F_INV",
                version_seq=1,
                status="ACTIVE",
                effective_start="2026-07-01T00:00:00Z",
                effective_end="2026-06-01T00:00:00Z",
            )
        ]
        res = self.resolver.resolve(editions, "2026-06-15T12:00:00Z", config_hash="inv-1")
        self.assertEqual(res.active_sop_ids, ())
        self.assertEqual(res.blocked_revisions[0].reason_code, "INVALID_EFFECTIVE_WINDOW")

    def test_timezone_offset_equivalence_at_exact_instant(self) -> None:
        editions = [
            MirrorEditionNode(
                sop_id="SOP-TZ",
                sop_family="F_TZ",
                version_seq=1,
                status="ACTIVE",
                effective_start="2026-06-15T20:00:00+08:00",
                effective_end="2026-06-16T20:00:00+08:00",
            )
        ]
        res_start = self.resolver.resolve(editions, "2026-06-15T12:00:00Z", config_hash="tz-1")
        res_before = self.resolver.resolve(editions, "2026-06-15T11:59:59Z", config_hash="tz-1")
        self.assertEqual(res_start.active_sop_ids, ("SOP-TZ",))
        self.assertEqual(res_before.active_sop_ids, ())

    def test_config_hash_change_invalidates_revision_cache(self) -> None:
        editions = [
            MirrorEditionNode(
                sop_id="SOP-C1",
                sop_family="F_C",
                version_seq=1,
                status="ACTIVE",
                effective_start="2025-01-01T00:00:00Z",
                effective_end="2028-01-01T00:00:00Z",
            )
        ]
        r1 = self.resolver.resolve(editions, "2026-06-15T12:00:00Z", config_hash="c-hash-1")
        r2 = self.resolver.resolve(editions, "2026-06-15T12:00:00Z", config_hash="c-hash-1")
        r3 = self.resolver.resolve(editions, "2026-06-15T12:00:00Z", config_hash="c-hash-2")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertFalse(r3.cache_hit)
        self.assertGreater(r3.cache_epoch, r2.cache_epoch)


if __name__ == "__main__":
    unittest.main()
