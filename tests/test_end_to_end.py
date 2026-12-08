"""End-to-end integration tests across pipeline, CLI, and ThreadingHTTPServer."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from observatory_dome_rag.cli import main as cli_main
from observatory_dome_rag.dome_dialog_lexer import DialogTurn
from observatory_dome_rag.pipeline import ObservatoryDomePipeline
from observatory_dome_rag.server import create_server


class TestEndToEndObservatoryRag(unittest.TestCase):
    def test_multi_turn_dirty_query_returns_grounded_checklist_zero_obsolete(self) -> None:
        pipe = ObservatoryDomePipeline(db_path=":memory:")
        try:
            history = (
                DialogTurn(
                    turn_index=0,
                    speaker="engineer",
                    utterance="阿里4.2米圆顶主镜镀铝室准备检修。",
                    station_hint="OBS-ALI-5100",
                    bay_hint="Ali-4.2m-Dome-A",
                ),
            )
            res = pipe.ask(
                utterance="\ufeffＭ１主镜\u200b铝膜脱附🔭和镀膜前高真空度要求是多少？",
                station_id="OBS-ALI-5100",
                role="cryo_specialist",
                clearance_level="L3_CRYO_OPTICS",
                history=history,
            )
            self.assertFalse(res["grounding"]["abstained"])
            cited = set(res["grounding"]["cited_clause_ids"])
            self.assertTrue(cited & {"CL-ALI-M2-01", "CL-ALI-M2-02"})
            self.assertNotIn("CL-ALI-M1-01", cited)
            self.assertIn("SOP-ALI-MIRROR-v1", res["revision_gating"]["blocked_sop_ids"] if "blocked_sop_ids" in res["revision_gating"] else [b["sop_id"] for b in res["revision_gating"]["blocked_revisions"]])
            self.assertTrue(pipe.cite_ledger.verify_chain().valid)
        finally:
            pipe.close()

    def test_acl_pruning_prevents_unauthorized_clauses_from_scoring(self) -> None:
        pipe = ObservatoryDomePipeline(db_path=":memory:")
        try:
            res = pipe.ask(
                utterance="主镜镀铝脱膜真空度和应急越权解封步骤是什么？",
                station_id="OBS-XIN-2080",
                role="trainee_tech",
                clearance_level="L1_PUBLIC",
            )
            self.assertEqual(res["retrieval"]["scored_corpus_clauses"], 0)
            self.assertTrue(res["grounding"]["abstained"])
            self.assertEqual(res["grounding"]["refusal_reason"], "NO_AUTHORIZED_VALID_EVIDENCE")
        finally:
            pipe.close()

    def test_edition_supersede_invalidates_caches_and_blocks_old_clauses(self) -> None:
        pipe = ObservatoryDomePipeline(db_path=":memory:")
        try:
            r1 = pipe.ask(
                utterance="高美古圆顶防雨密封胶条检查标准是什么？",
                station_id="OBS-GAO-3200",
                role="dome_operator",
                clearance_level="L1_PUBLIC",
            )
            self.assertIn("CL-GAO-G1-01", r1["grounding"]["cited_clause_ids"])

            receipt = pipe.transition_edition(
                {
                    "action": "supersede",
                    "old_sop_id": "SOP-GAO-SHUTTER-v1",
                    "expected_old_version": 1,
                    "new_edition": {
                        "sop_id": "SOP-GAO-SHUTTER-v2",
                        "sop_family": "GAOMEIGU_SHUTTER",
                        "version_seq": 2,
                        "title": "高美古2.4米圆顶防潮密封胶条升级规程",
                        "station_id": "OBS-GAO-3200",
                        "dome_bay": "Gaomeigu-2.4m-Dome-A",
                        "subsystem": "shutter_drive",
                        "required_clearance": "L1_PUBLIC",
                        "effective_start": "2026-01-01T00:00:00Z",
                        "effective_end": "2029-01-01T00:00:00Z",
                        "clauses": [
                            {
                                "clause_id": "CL-GAO-G2-01",
                                "clause_code": "SHU-SEAL-02",
                                "equipment_tag": "SHUTTER-SEAL-G24",
                                "safety_tag": "HUMIDITY_CHECK",
                                "text": "新版高美古圆顶防雨胶条开裂超过1.5 mm即须停开天窗并更换硅氟密封条。",
                            }
                        ],
                    },
                }
            )
            self.assertNotEqual(receipt.config_hash, r1["config_hash"])
            r2 = pipe.ask(
                utterance="高美古圆顶防雨密封胶条检查标准是什么？",
                station_id="OBS-GAO-3200",
                role="dome_operator",
                clearance_level="L1_PUBLIC",
            )
            cited_after = set(r2["grounding"]["cited_clause_ids"])
            self.assertIn("CL-GAO-G2-01", cited_after)
            self.assertNotIn("CL-GAO-G1-01", cited_after)
        finally:
            pipe.close()

    def test_split_condition_and_limit_clauses_combine_end_to_end(self) -> None:
        pipe = ObservatoryDomePipeline(db_path=":memory:")
        try:
            res = pipe.ask(
                utterance="阿里4.2米圆顶方位驱动电机解体检修怎么核对？",
                station_id="OBS-ALI-5100",
                role="dome_operator",
                clearance_level="L2_STATION_OPS",
                draft_sentences=[
                    "圆顶归零位且方位随动联锁挂签、环境风速低于10.0 m/s后，按85 N·m复紧方位驱动电机地脚螺栓。",
                ],
            )
            self.assertFalse(res["grounding"]["abstained"])
            checklist = res["grounding"]["checklist"]
            self.assertEqual(len(checklist), 1)
            self.assertEqual(
                set(checklist[0]["cited_clause_ids"]),
                {"CL-ALI-AZ1-01", "CL-ALI-AZ1-02"},
            )
            self.assertTrue(pipe.cite_ledger.verify_chain().valid)
        finally:
            pipe.close()

    def test_cross_equipment_torque_splice_rejected_end_to_end(self) -> None:
        pipe = ObservatoryDomePipeline(db_path=":memory:")
        try:
            res = pipe.ask(
                utterance="方位驱动电机地脚螺栓复紧力矩是多少？",
                station_id="OBS-ALI-5100",
                role="dome_operator",
                clearance_level="L2_STATION_OPS",
                draft_sentences=[
                    "按45 N·m复紧方位驱动电机地脚螺栓并点检防松标记。",
                ],
            )
            rejected = res["grounding"]["rejected_claims"]
            self.assertTrue(res["grounding"]["abstained"])
            self.assertEqual(rejected[0]["reason_code"], "NUMERIC_UNIT_CONFLICT")
        finally:
            pipe.close()

    def test_concurrent_revocation_before_issuance_strips_citations(self) -> None:
        pipe = ObservatoryDomePipeline(db_path=":memory:")
        try:
            def revoke_hook() -> None:
                pipe.transition_edition(
                    {
                        "action": "revoke",
                        "sop_id": "SOP-GAO-SHUTTER-v1",
                        "expected_version": 1,
                        "reason": "出单前并发撤回",
                    }
                )

            res = pipe.ask(
                utterance="高美古圆顶防雨密封胶条检查标准是什么？",
                station_id="OBS-GAO-3200",
                role="dome_operator",
                clearance_level="L1_PUBLIC",
                draft_sentences=[
                    "雨季前巡检高美古圆顶天窗EPDM防雨胶条，局部开裂超过2 mm即停开天窗。",
                ],
                pre_ledger_hook=revoke_hook,
            )
            self.assertTrue(res["grounding"]["abstained"])
            self.assertEqual(
                res["grounding"]["refusal_reason"], "EVIDENCE_REVOKED_PRE_ISSUE"
            )
            self.assertEqual(res["grounding"]["checklist"], [])
            self.assertEqual(res["grounding"]["cited_clause_ids"], [])
            self.assertEqual(res["issuance_recheck"]["dropped_step_count"], 1)
            self.assertEqual(
                res["issuance_recheck"]["revoked_clause_ids"], ["CL-GAO-G1-01"]
            )
            self.assertNotEqual(
                res["issuance_recheck"]["config_hash_at_issue"],
                res["issuance_recheck"]["config_hash_at_query"],
            )
            entries = pipe.cite_ledger.list_entries()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].cited_clauses, ())
            self.assertTrue(entries[0].abstained)
            self.assertEqual(entries[0].refusal_reason, "EVIDENCE_REVOKED_PRE_ISSUE")
            self.assertTrue(pipe.cite_ledger.verify_chain().valid)
        finally:
            pipe.close()

    def test_retry_with_same_request_id_adds_no_new_ledger_entry(self) -> None:
        pipe = ObservatoryDomePipeline(db_path=":memory:")
        try:
            kwargs = dict(
                utterance="高美古圆顶防雨密封胶条检查标准是什么？",
                station_id="OBS-GAO-3200",
                role="dome_operator",
                clearance_level="L1_PUBLIC",
                request_id="req-gao-seal-001",
            )
            first = pipe.ask(**kwargs)
            second = pipe.ask(**kwargs)
            self.assertFalse(first["ledger"]["deduplicated"])
            self.assertTrue(second["ledger"]["deduplicated"])
            self.assertEqual(first["ledger"]["entry_seq"], second["ledger"]["entry_seq"])
            self.assertEqual(first["ledger"]["entry_hash"], second["ledger"]["entry_hash"])
            entries = pipe.cite_ledger.list_entries()
            self.assertEqual(len(entries), 1)
            self.assertTrue(pipe.cite_ledger.verify_chain().valid)
        finally:
            pipe.close()

    def test_retry_after_catalog_change_appends_new_ledger_entry(self) -> None:
        pipe = ObservatoryDomePipeline(db_path=":memory:")
        try:
            kwargs = dict(
                utterance="高美古圆顶防雨密封胶条检查标准是什么？",
                station_id="OBS-GAO-3200",
                role="dome_operator",
                clearance_level="L1_PUBLIC",
                request_id="req-gao-seal-002",
            )
            first = pipe.ask(**kwargs)
            pipe.transition_edition(
                {
                    "action": "revoke",
                    "sop_id": "SOP-GAO-SHUTTER-v1",
                    "expected_version": 1,
                    "reason": "规程撤回后重试",
                }
            )
            second = pipe.ask(**kwargs)
            self.assertFalse(second["ledger"]["deduplicated"])
            self.assertNotEqual(
                first["ledger"]["entry_seq"], second["ledger"]["entry_seq"]
            )
            entries = pipe.cite_ledger.list_entries()
            self.assertEqual(len(entries), 2)
            self.assertTrue(pipe.cite_ledger.verify_chain().valid)
        finally:
            pipe.close()

    def test_degraded_pipeline_exercises_cycles_ood_and_isolation(self) -> None:
        pipe = ObservatoryDomePipeline(db_path=":memory:")
        try:
            report = pipe.run_degraded()
            self.assertGreaterEqual(len(report["corrupted_revision_cycles"]), 2)
            self.assertTrue(report["ood_abstention"]["abstained"])
            self.assertEqual(report["ood_abstention"]["refusal_reason"], "OOD_FREE_ENERGY_EXCEEDED")
            self.assertEqual(report["acl_unauthorized_isolation"]["scored_corpus_clauses"], 0)
        finally:
            pipe.close()

    def test_cli_subcommands_return_zero_on_valid_inputs(self) -> None:
        self.assertEqual(cli_main(["demo"]), 0)
        self.assertEqual(cli_main(["degraded"]), 0)
        self.assertEqual(cli_main(["edition", "--action", "list"]), 0)
        self.assertEqual(cli_main(["eval"]), 0)
        self.assertEqual(
            cli_main(
                [
                    "ask",
                    "--station",
                    "OBS-ALI-5100",
                    "--role",
                    "dome_operator",
                    "--query",
                    "双叶快门风速联锁怎么操作？",
                ]
            ),
            0,
        )

    def test_http_server_routes_ask_transition_and_error_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "http_test.sqlite")
            server, runtime = create_server(host="127.0.0.1", port=0, db_path=db_path)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/healthz", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")

                with urllib.request.urlopen(f"{base}/routes", timeout=3) as resp:
                    routes = json.loads(resp.read().decode("utf-8"))
                    self.assertGreaterEqual(len(routes["routes"]), 6)

                ask_req = urllib.request.Request(
                    f"{base}/api/v1/dome/ask",
                    data=json.dumps(
                        {
                            "utterance": "阿里4.2米圆顶双叶快门风速超过16.5 m/s怎么锁止？",
                            "station_id": "OBS-ALI-5100",
                            "role": "dome_operator",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(ask_req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    ask_data = json.loads(resp.read().decode("utf-8"))
                    self.assertFalse(ask_data["grounding"]["abstained"])

                bad_req = urllib.request.Request(
                    f"{base}/api/v1/dome/ask",
                    data=b"{not-valid-json",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req, timeout=3)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                runtime.pipeline.close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
