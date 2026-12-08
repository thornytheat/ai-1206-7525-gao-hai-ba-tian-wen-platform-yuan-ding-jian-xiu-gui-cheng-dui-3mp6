"""Unit tests for dome_edition_vault subpackage and WAL fallback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from observatory_dome_rag.dome_edition_vault import (
    DomeEditionVaultService,
    EditionConflictError,
    EditionPublishRequest,
    EditionRevokeRequest,
    EditionSupersedeRequest,
    StaleVersionError,
    StoredSopClause,
)
from observatory_dome_rag.dome_wal_db import DomeWalDatabase
from observatory_dome_rag.mirror_rev_resolver import (
    MirrorEditionNode,
    MirrorRevResolverService,
)
from observatory_dome_rag.shutter_cite_ledger import ShutterCiteLedgerService
from observatory_dome_rag.station_acl_pruner import (
    AclCorpusDocument,
    StationAclPrunerService,
)


def _sample_clause(cid: str, code: str, text: str) -> tuple[StoredSopClause, ...]:
    return (
        StoredSopClause(
            clause_id=cid,
            clause_code=code,
            equipment_tag="PM-COAT-CHAMBER",
            safety_tag="OPTIC_GUARD",
            text=text,
        ),
    )


class TestDomeEditionVault(unittest.TestCase):
    def test_wal_mode_enabled_on_disk_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "dome_vault.sqlite"
            db = DomeWalDatabase(db_path=db_path)
            try:
                self.assertTrue(db.binding.wal_enabled)
                self.assertFalse(db.binding.degraded_mode)
                vault = DomeEditionVaultService(db=db)
                receipt = vault.publish_edition(
                    EditionPublishRequest(
                        sop_id="SOP-DISK-01",
                        sop_family="DISK_FAM",
                        title="磁盘持久化规程",
                        station_id="OBS-ALI-5100",
                        dome_bay="Ali-4.2m-Dome-A",
                        subsystem="shutter_drive",
                        required_clearance="L2_STATION_OPS",
                        effective_start="2025-01-01T00:00:00Z",
                        effective_end="2028-01-01T00:00:00Z",
                        clauses=_sample_clause("CL-D-01", "SHU-01", "关闭主断路器。"),
                    )
                )
                self.assertEqual(receipt.action, "publish")
                self.assertEqual(len(vault.list_editions()), 1)
            finally:
                db.close()

    def test_unwritable_blocker_file_falls_back_to_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "blocker_regular_file"
            blocker.write_text("regular-file-blocking-mkdir", encoding="utf-8")
            blocked_target = blocker / "nested.sqlite"
            db = DomeWalDatabase(db_path=blocked_target)
            try:
                self.assertTrue(db.binding.degraded_mode)
                self.assertEqual(db.binding.effective_path, ":memory:")
                self.assertIn("blocker", db.binding.fallback_reason.lower() + str(blocked_target))
                vault = DomeEditionVaultService(db=db)
                receipt = vault.publish_edition(
                    EditionPublishRequest(
                        sop_id="SOP-FB-01",
                        sop_family="FB_FAM",
                        title="内存降级规程",
                        station_id="OBS-ALI-5100",
                        dome_bay="Ali-4.2m-Dome-A",
                        subsystem="shutter_drive",
                        required_clearance="L2_STATION_OPS",
                        effective_start="2025-01-01T00:00:00Z",
                        effective_end="2028-01-01T00:00:00Z",
                        clauses=_sample_clause("CL-FB-01", "FB-01", "降级模式下仍可读写。"),
                    )
                )
                self.assertEqual(receipt.sop_id, "SOP-FB-01")
            finally:
                db.close()

    def test_stale_version_optimistic_lock_rejected(self) -> None:
        db = DomeWalDatabase(":memory:")
        try:
            vault = DomeEditionVaultService(db=db)
            vault.publish_edition(
                EditionPublishRequest(
                    sop_id="SOP-LOCK-v1",
                    sop_family="LOCK_FAM",
                    title="初始版",
                    station_id="OBS-ALI-5100",
                    dome_bay="Ali-4.2m-Dome-A",
                    subsystem="primary_mirror_aluminizing",
                    required_clearance="L3_CRYO_OPTICS",
                    effective_start="2025-01-01T00:00:00Z",
                    effective_end="2028-01-01T00:00:00Z",
                    clauses=_sample_clause("CL-L1", "L-01", "初始条文。"),
                    version_seq=1,
                )
            )
            vault.supersede_edition(
                EditionSupersedeRequest(
                    old_sop_id="SOP-LOCK-v1",
                    expected_old_version=1,
                    new_edition=EditionPublishRequest(
                        sop_id="SOP-LOCK-v2",
                        sop_family="LOCK_FAM",
                        title="第二版",
                        station_id="OBS-ALI-5100",
                        dome_bay="Ali-4.2m-Dome-A",
                        subsystem="primary_mirror_aluminizing",
                        required_clearance="L3_CRYO_OPTICS",
                        effective_start="2025-06-01T00:00:00Z",
                        effective_end="2028-01-01T00:00:00Z",
                        clauses=_sample_clause("CL-L2", "L-02", "新条文。"),
                        version_seq=2,
                    ),
                )
            )
            with self.assertRaises(StaleVersionError):
                vault.revoke_edition(
                    EditionRevokeRequest(sop_id="SOP-LOCK-v1", expected_version=1)
                )
        finally:
            db.close()

    def test_vault_mutation_rotates_hash_and_invalidates_caches(self) -> None:
        db = DomeWalDatabase(":memory:")
        try:
            acl = StationAclPrunerService()
            rev = MirrorRevResolverService()
            ledger = ShutterCiteLedgerService(db)
            vault = DomeEditionVaultService(
                db=db, acl_pruner=acl, rev_resolver=rev, cite_ledger=ledger
            )
            r1 = vault.publish_edition(
                EditionPublishRequest(
                    sop_id="SOP-CACHE-v1",
                    sop_family="CACHE_FAM",
                    title="缓存联动规程v1",
                    station_id="OBS-ALI-5100",
                    dome_bay="Ali-4.2m-Dome-A",
                    subsystem="shutter_drive",
                    required_clearance="L2_STATION_OPS",
                    effective_start="2025-01-01T00:00:00Z",
                    effective_end="2028-01-01T00:00:00Z",
                    clauses=_sample_clause("CL-C1", "C-01", "快门联锁条文。"),
                )
            )
            ctx = acl.build_context("e1", "dome_operator", "OBS-ALI-5100", evaluated_at="2026-06-15T12:00:00Z")
            docs = [AclCorpusDocument("SOP-CACHE-v1", "OBS-ALI-5100", "Ali-4.2m-Dome-A", "shutter_drive", "L2_STATION_OPS")]
            nodes = [MirrorEditionNode("SOP-CACHE-v1", "CACHE_FAM", 1, "ACTIVE", "2025-01-01T00:00:00Z", "2028-01-01T00:00:00Z")]

            acl.prune_before_scoring(ctx, docs, r1.config_hash)
            rev.resolve(nodes, "2026-06-15T12:00:00Z", r1.config_hash)
            ledger.summarize_for_config(r1.config_hash)
            self.assertEqual(acl.cache_stats()["entries"], 1)
            self.assertEqual(rev.cache_stats()["entries"], 1)
            self.assertEqual(ledger.cache_stats()["entries"], 1)

            r2 = vault.revoke_edition(EditionRevokeRequest(sop_id="SOP-CACHE-v1", expected_version=1))
            self.assertNotEqual(r1.config_hash, r2.config_hash)
            self.assertEqual(set(r2.invalidated_targets), {"station_acl_pruner", "mirror_rev_resolver", "shutter_cite_ledger"})
            self.assertEqual(acl.cache_stats()["entries"], 0)
            self.assertEqual(rev.cache_stats()["entries"], 0)
            self.assertEqual(ledger.cache_stats()["entries"], 0)
        finally:
            db.close()

    def test_duplicate_publish_and_self_supersede_raise_conflict(self) -> None:
        db = DomeWalDatabase(":memory:")
        try:
            vault = DomeEditionVaultService(db=db)
            req = EditionPublishRequest(
                sop_id="SOP-DUP",
                sop_family="DUP_FAM",
                title="重复测试",
                station_id="OBS-ALI-5100",
                dome_bay="Ali-4.2m-Dome-A",
                subsystem="shutter_drive",
                required_clearance="L2_STATION_OPS",
                effective_start="2025-01-01T00:00:00Z",
                effective_end="2028-01-01T00:00:00Z",
                clauses=_sample_clause("CL-DUP", "DUP-1", "测试条文。"),
            )
            vault.publish_edition(req)
            with self.assertRaises(EditionConflictError):
                vault.publish_edition(req)
            with self.assertRaises(EditionConflictError):
                vault.supersede_edition(
                    EditionSupersedeRequest(
                        old_sop_id="SOP-DUP",
                        expected_old_version=1,
                        new_edition=req,
                    )
                )
        finally:
            db.close()

    def test_supersede_marks_old_edition_superseded_and_links_chain(self) -> None:
        db = DomeWalDatabase(":memory:")
        try:
            vault = DomeEditionVaultService(db=db)
            vault.publish_edition(
                EditionPublishRequest(
                    sop_id="SOP-CH-1",
                    sop_family="CH_FAM",
                    title="链条v1",
                    station_id="OBS-ALI-5100",
                    dome_bay="Ali-4.2m-Dome-A",
                    subsystem="shutter_drive",
                    required_clearance="L2_STATION_OPS",
                    effective_start="2025-01-01T00:00:00Z",
                    effective_end="2028-01-01T00:00:00Z",
                    clauses=_sample_clause("CL-CH-1", "CH-1", "旧规则。"),
                )
            )
            vault.supersede_edition(
                EditionSupersedeRequest(
                    old_sop_id="SOP-CH-1",
                    expected_old_version=1,
                    new_edition=EditionPublishRequest(
                        sop_id="SOP-CH-2",
                        sop_family="CH_FAM",
                        title="链条v2",
                        station_id="OBS-ALI-5100",
                        dome_bay="Ali-4.2m-Dome-A",
                        subsystem="shutter_drive",
                        required_clearance="L2_STATION_OPS",
                        effective_start="2026-01-01T00:00:00Z",
                        effective_end="2029-01-01T00:00:00Z",
                        clauses=_sample_clause("CL-CH-2", "CH-2", "新规则。"),
                        version_seq=2,
                    ),
                )
            )
            by_id = {ed.sop_id: ed for ed in vault.list_editions()}
            self.assertEqual(by_id["SOP-CH-1"].status, "SUPERSEDED")
            self.assertEqual(by_id["SOP-CH-1"].superseded_by_id, "SOP-CH-2")
            self.assertEqual(by_id["SOP-CH-2"].supersedes_id, "SOP-CH-1")
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
