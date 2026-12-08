"""Unit tests for shutter_cite_ledger subpackage."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from observatory_dome_rag.dome_wal_db import DomeWalDatabase
from observatory_dome_rag.shutter_cite_ledger import ShutterCiteLedgerService


class TestShutterCiteLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.db = DomeWalDatabase(":memory:")
        self.ledger = ShutterCiteLedgerService(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_hash_chain_links_from_genesis_and_verifies(self) -> None:
        e1 = self.ledger.record_event(
            request_id="req-1",
            station_id="OBS-ALI-5100",
            engineer_role="cryo_specialist",
            config_hash="cfg-1",
            cited_clauses=("CL-ALI-M2-01",),
            blocked_obsolete=("SOP-ALI-MIRROR-v1",),
            pruned_acl=("SOP-ALI-INTERLOCK-v1",),
            abstained=False,
            created_at="2026-06-15T12:00:00Z",
        )
        e2 = self.ledger.record_event(
            request_id="req-2",
            station_id="OBS-ALI-5100",
            engineer_role="dome_operator",
            config_hash="cfg-1",
            cited_clauses=(),
            blocked_obsolete=("SOP-ALI-MIRROR-v1",),
            pruned_acl=("SOP-ALI-MIRROR-v2",),
            abstained=True,
            refusal_reason="OOD_FREE_ENERGY_EXCEEDED",
            created_at="2026-06-15T12:01:00Z",
        )
        self.assertEqual(e1.prev_hash, "0" * 64)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        ver = self.ledger.verify_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.total_entries, 2)
        self.assertEqual(ver.head_hash, e2.entry_hash)

    def test_tamper_detection_catches_modified_ledger_row(self) -> None:
        self.ledger.record_event(
            request_id="req-t1",
            station_id="OBS-ALI-5100",
            engineer_role="cryo_specialist",
            config_hash="cfg-1",
            cited_clauses=("CL-ALI-M2-02",),
            blocked_obsolete=(),
            pruned_acl=(),
            abstained=False,
            created_at="2026-06-15T12:00:00Z",
        )
        with self.db.begin_immediate() as cur:
            cur.execute(
                "UPDATE shutter_cite_ledger SET cited_clauses_json = ? WHERE entry_seq = 1",
                ('["CL-ALI-M1-01"]',),
            )
        ver = self.ledger.verify_chain()
        self.assertFalse(ver.valid)
        self.assertEqual(ver.broken_seq, 1)
        self.assertEqual(ver.reason_code, "ENTRY_HASH_TAMPERED")

    def test_atomic_json_export_replaces_target_cleanly(self) -> None:
        self.ledger.record_event(
            request_id="req-exp-1",
            station_id="OBS-LEN-4200",
            engineer_role="dome_operator",
            config_hash="cfg-exp",
            cited_clauses=("CL-LEN-A2-01",),
            blocked_obsolete=("SOP-LEN-CRYO-REVOKED",),
            pruned_acl=(),
            abstained=False,
            created_at="2026-06-15T12:05:00Z",
        )
        with tempfile.TemporaryDirectory() as tmp:
            export_path = Path(tmp) / "exports" / "ledger_snapshot.json"
            receipt = self.ledger.export_json_atomic(export_path, config_hash="cfg-exp")
            self.assertTrue(export_path.is_file())
            self.assertEqual(receipt.entry_count, 1)
            self.assertEqual(list(export_path.parent.glob("*.tmp")), [])
            parsed = json.loads(export_path.read_text(encoding="utf-8"))
            self.assertTrue(parsed["chain_valid"])
            self.assertEqual(parsed["entries"][0]["request_id"], "req-exp-1")

    def test_config_hash_cache_hits_and_invalidates_on_rotation(self) -> None:
        self.ledger.record_event(
            request_id="req-c1",
            station_id="OBS-ALI-5100",
            engineer_role="dome_operator",
            config_hash="cfg-a",
            cited_clauses=("CL-ALI-S2-01",),
            blocked_obsolete=(),
            pruned_acl=(),
            abstained=False,
        )
        s1 = self.ledger.summarize_for_config("cfg-a")
        s2 = self.ledger.summarize_for_config("cfg-a")
        self.assertFalse(s1["cache_hit"])
        self.assertTrue(s2["cache_hit"])

        s3 = self.ledger.summarize_for_config("cfg-b")
        self.assertFalse(s3["cache_hit"])
        self.assertGreater(s3["cache_epoch"], s2["cache_epoch"])

    def test_empty_ledger_verifies_intact_with_genesis_head(self) -> None:
        ver = self.ledger.verify_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.total_entries, 0)
        self.assertEqual(ver.head_hash, "0" * 64)

    def test_refusal_events_tracked_in_summary_and_list(self) -> None:
        self.ledger.record_event(
            request_id="req-ref-1",
            station_id="OBS-XIN-2080",
            engineer_role="trainee_tech",
            config_hash="cfg-r",
            cited_clauses=(),
            blocked_obsolete=(),
            pruned_acl=("SOP-ALI-MIRROR-v2",),
            abstained=True,
            refusal_reason="NO_AUTHORIZED_VALID_EVIDENCE",
        )
        summary = self.ledger.summarize_for_config("cfg-r")
        self.assertEqual(summary["abstentions"], 1)
        entries = self.ledger.list_entries()
        self.assertTrue(entries[0].abstained)
        self.assertEqual(entries[0].refusal_reason, "NO_AUTHORIZED_VALID_EVIDENCE")

    def test_retry_same_request_and_config_appends_no_new_entry(self) -> None:
        first = self.ledger.record_event(
            request_id="req-retry-1",
            station_id="OBS-ALI-5100",
            engineer_role="cryo_specialist",
            config_hash="cfg-stable",
            cited_clauses=("CL-ALI-M2-02",),
            blocked_obsolete=(),
            pruned_acl=(),
            abstained=False,
            created_at="2026-06-15T12:00:00Z",
        )
        retry = self.ledger.record_event(
            request_id="req-retry-1",
            station_id="OBS-ALI-5100",
            engineer_role="cryo_specialist",
            config_hash="cfg-stable",
            cited_clauses=("CL-ALI-M2-02",),
            blocked_obsolete=(),
            pruned_acl=(),
            abstained=False,
            created_at="2026-06-15T12:00:00Z",
        )
        self.assertFalse(first.deduplicated)
        self.assertTrue(retry.deduplicated)
        self.assertEqual(retry.entry_seq, first.entry_seq)
        self.assertEqual(retry.entry_hash, first.entry_hash)
        ver = self.ledger.verify_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.total_entries, 1)

    def test_retry_after_catalog_rotation_appends_new_entry(self) -> None:
        first = self.ledger.record_event(
            request_id="req-retry-2",
            station_id="OBS-ALI-5100",
            engineer_role="cryo_specialist",
            config_hash="cfg-v1",
            cited_clauses=("CL-ALI-M2-02",),
            blocked_obsolete=(),
            pruned_acl=(),
            abstained=False,
            created_at="2026-06-15T12:00:00Z",
        )
        rotated = self.ledger.record_event(
            request_id="req-retry-2",
            station_id="OBS-ALI-5100",
            engineer_role="cryo_specialist",
            config_hash="cfg-v2",
            cited_clauses=("CL-ALI-M2-02",),
            blocked_obsolete=(),
            pruned_acl=(),
            abstained=False,
            created_at="2026-06-15T12:05:00Z",
        )
        self.assertFalse(rotated.deduplicated)
        self.assertNotEqual(rotated.entry_seq, first.entry_seq)
        ver = self.ledger.verify_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.total_entries, 2)

    def test_pre_insert_decision_overrides_recorded_fields_atomically(self) -> None:
        from observatory_dome_rag.shutter_cite_ledger import LedgerPreInsertDecision

        def guard(_cur: object) -> LedgerPreInsertDecision:
            return LedgerPreInsertDecision(
                config_hash="cfg-issue",
                cited_clauses=(),
                blocked_obsolete=("SOP-ALI-MIRROR-v2",),
                pruned_acl=(),
                abstained=True,
                refusal_reason="EVIDENCE_REVOKED_PRE_ISSUE",
            )

        entry = self.ledger.record_event(
            request_id="req-guard-1",
            station_id="OBS-ALI-5100",
            engineer_role="cryo_specialist",
            config_hash="cfg-query",
            cited_clauses=("CL-ALI-M2-02",),
            blocked_obsolete=(),
            pruned_acl=(),
            abstained=False,
            pre_insert=guard,  # type: ignore[arg-type]
        )
        self.assertEqual(entry.config_hash, "cfg-issue")
        self.assertEqual(entry.cited_clauses, ())
        self.assertTrue(entry.abstained)
        self.assertEqual(entry.refusal_reason, "EVIDENCE_REVOKED_PRE_ISSUE")
        stored = self.ledger.list_entries()[0]
        self.assertEqual(stored.cited_clauses, ())
        self.assertEqual(stored.blocked_obsolete, ("SOP-ALI-MIRROR-v2",))
        self.assertTrue(self.ledger.verify_chain().valid)


if __name__ == "__main__":
    unittest.main()
