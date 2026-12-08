"""End-to-end observatory dome maintenance RAG orchestration pipeline."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Sequence

from observatory_dome_rag.astro_ground_check import (
    AstroGroundCheckService,
    GroundingClause,
)
from observatory_dome_rag.astro_rag_eval import (
    AstroEvalCase,
    AstroRagEvalService,
)
from observatory_dome_rag.dome_dialog_lexer import (
    DialogTurn,
    DomeDialogLexerService,
)
from observatory_dome_rag.dome_edition_vault import (
    DomeEditionVaultService,
    EditionMutationReceipt,
    EditionPublishRequest,
    EditionRevokeRequest,
    EditionSupersedeRequest,
    StoredSopClause,
    StoredSopEdition,
)
from observatory_dome_rag.dome_wal_db import DomeWalDatabase
from observatory_dome_rag.mirror_rev_resolver import (
    MirrorEditionNode,
    MirrorRevResolverService,
)
from observatory_dome_rag.optic_clause_fuser import (
    OpticClauseFuserService,
    OpticClauseRecord,
)
from observatory_dome_rag.shutter_cite_ledger import (
    LedgerPreInsertDecision,
    ShutterCiteLedgerService,
)
from observatory_dome_rag.station_acl_pruner import (
    AclCorpusDocument,
    EngineerAccessContext,
    StationAclPrunerService,
)


def default_config_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "configs"


def default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


class ObservatoryDomePipeline:
    """Coordinates lexer, ACL pruner, revision resolver, fuser, grounder, vault, and ledger."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_dir: str | Path | None = None,
        ood_energy_threshold: float = -1.35,
        temperature: float = 1.15,
    ) -> None:
        cfg_root = Path(config_dir) if config_dir else default_config_dir()
        policy_path = cfg_root / "dome_acl_policy.json"
        seed_path = cfg_root / "mirror_sops_seed.json"

        self.db = DomeWalDatabase(db_path=db_path)
        self.lexer = DomeDialogLexerService()
        self.acl_pruner = (
            StationAclPrunerService.from_policy_file(policy_path)
            if policy_path.is_file()
            else StationAclPrunerService()
        )
        self.rev_resolver = MirrorRevResolverService()
        self.clause_fuser = OpticClauseFuserService()
        self.ground_check = AstroGroundCheckService(
            temperature=temperature,
            ood_energy_threshold=ood_energy_threshold,
        )
        self.cite_ledger = ShutterCiteLedgerService(self.db)
        self.edition_vault = DomeEditionVaultService(
            db=self.db,
            acl_pruner=self.acl_pruner,
            rev_resolver=self.rev_resolver,
            cite_ledger=self.cite_ledger,
        )
        self.rag_eval = AstroRagEvalService(k=5)

        if seed_path.is_file():
            self.edition_vault.seed_from_file(seed_path)

    def _to_acl_docs(self, editions: Sequence[StoredSopEdition]) -> list[AclCorpusDocument]:
        return [
            AclCorpusDocument(
                sop_id=ed.sop_id,
                station_id=ed.station_id,
                dome_bay=ed.dome_bay,
                subsystem=ed.subsystem,
                required_clearance=ed.required_clearance,
                title=ed.title,
            )
            for ed in editions
        ]

    def _to_rev_nodes(self, editions: Sequence[StoredSopEdition]) -> list[MirrorEditionNode]:
        return [
            MirrorEditionNode(
                sop_id=ed.sop_id,
                sop_family=ed.sop_family,
                version_seq=ed.version_seq,
                status=ed.status,
                effective_start=ed.effective_start,
                effective_end=ed.effective_end,
                supersedes_id=ed.supersedes_id,
                superseded_by_id=ed.superseded_by_id,
                title=ed.title,
            )
            for ed in editions
        ]

    def ask(
        self,
        utterance: str,
        station_id: str,
        role: str,
        clearance_level: str | None = None,
        engineer_id: str = "eng-shift-01",
        history: Sequence[DialogTurn] = (),
        evaluated_at: str = "2026-06-15T12:00:00Z",
        top_k: int = 4,
        draft_sentences: Sequence[str] | None = None,
        allowed_bays: Sequence[str] = (),
        request_id: str | None = None,
        pre_ledger_hook: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Execute full ACL-pruned, revision-filtered, grounded observatory RAG pipeline.

        `pre_ledger_hook` is a test/simulation hook invoked after grounding but
        before the ledger append; the issuance recheck inside the append
        transaction still has the final say on which citations may be issued.
        """
        req_id = request_id or f"req-{uuid.uuid4().hex[:12]}"
        lexed = self.lexer.lex(
            raw_utterance=utterance,
            history=history,
            explicit_station=station_id,
        )
        eng_ctx: EngineerAccessContext = self.acl_pruner.build_context(
            engineer_id=engineer_id,
            role=role,
            station_id=station_id,
            clearance_level=clearance_level,
            allowed_bays=allowed_bays,
            evaluated_at=evaluated_at,
        )

        editions = self.edition_vault.list_editions()
        config_hash, edition_epoch = self.edition_vault.current_config_state()

        acl_result = self.acl_pruner.prune_before_scoring(
            context=eng_ctx,
            corpus=self._to_acl_docs(editions),
            config_hash=config_hash,
        )
        authorized_set = set(acl_result.authorized_ids)

        rev_result = self.rev_resolver.resolve(
            editions=self._to_rev_nodes(editions),
            at_timestamp=evaluated_at,
            config_hash=config_hash,
        )
        active_set = set(rev_result.active_sop_ids)
        eligible_sop_ids = authorized_set & active_set

        eligible_clauses: list[OpticClauseRecord] = []
        for ed in editions:
            if ed.sop_id not in eligible_sop_ids:
                continue
            for clause in ed.clauses:
                eligible_clauses.append(
                    OpticClauseRecord(
                        clause_id=clause.clause_id,
                        sop_id=ed.sop_id,
                        sop_title=ed.title,
                        station_id=ed.station_id,
                        dome_bay=ed.dome_bay,
                        subsystem=ed.subsystem,
                        clause_code=clause.clause_code,
                        equipment_tag=clause.equipment_tag,
                        safety_tag=clause.safety_tag,
                        text=clause.text,
                    )
                )

        fusion = self.clause_fuser.retrieve(
            query_text=lexed.resolved_query or lexed.normalized_text,
            query_terms=lexed.search_terms,
            authorized_clauses=eligible_clauses,
            top_k=top_k,
            subsystem_hint=lexed.inferred_subsystem,
            bay_hint=lexed.inferred_bay,
        )

        ground_clauses = [
            GroundingClause(
                clause_id=cand.clause.clause_id,
                sop_id=cand.clause.sop_id,
                clause_code=cand.clause.clause_code,
                equipment_tag=cand.clause.equipment_tag,
                safety_tag=cand.clause.safety_tag,
                text=cand.clause.text,
                bm25_score=cand.bm25_score,
                dense_score=cand.dense_score,
                rrf_score=cand.rrf_score,
            )
            for cand in fusion.candidates
        ]
        grounding = self.ground_check.verify_and_synthesize(
            query_text=lexed.normalized_text,
            clauses=ground_clauses,
            draft_sentences=draft_sentences,
        )

        blocked_obsolete_ids = [b.sop_id for b in rev_result.blocked_revisions]
        pruned_acl_ids = [p.sop_id for p in acl_result.pruned_records]

        clause_sop_map = {gc.clause_id: gc.sop_id for gc in ground_clauses}
        issuance: dict[str, Any] = {}

        def _pre_issuance_guard(cur: sqlite3.Cursor) -> LedgerPreInsertDecision:
            """Re-resolve edition validity inside the ledger write transaction.

            A revoke/supersede that commits after retrieval but before issuance
            must strip the affected citations from both the checklist and the
            ledger entry; whatever this guard returns is what gets issued.
            """
            rows = cur.execute(
                """
                SELECT sop_id, sop_family, version_seq, status, effective_start,
                       effective_end, supersedes_id, superseded_by_id, title
                FROM sop_editions
                """
            ).fetchall()
            state = cur.execute(
                "SELECT config_hash FROM vault_config_state WHERE singleton_id = 1"
            ).fetchone()
            issue_config_hash = str(state["config_hash"]) if state else config_hash

            fresh_nodes = [
                MirrorEditionNode(
                    sop_id=str(r["sop_id"]),
                    sop_family=str(r["sop_family"]),
                    version_seq=int(r["version_seq"]),
                    status=str(r["status"]),
                    effective_start=str(r["effective_start"]),
                    effective_end=str(r["effective_end"]),
                    supersedes_id=r["supersedes_id"],
                    superseded_by_id=r["superseded_by_id"],
                    title=str(r["title"]),
                )
                for r in rows
            ]
            fresh = self.rev_resolver.resolve(
                editions=fresh_nodes,
                at_timestamp=evaluated_at,
                config_hash=issue_config_hash,
            )
            active_now = set(fresh.active_sop_ids)

            kept_items = []
            dropped_items = []
            for item in grounding.checklist:
                cited = item.cited_clause_ids or (item.cited_clause_id,)
                cited_sops = {item.cited_sop_id} | {
                    clause_sop_map.get(cid, item.cited_sop_id) for cid in cited
                }
                if cited_sops <= active_now:
                    kept_items.append(item)
                else:
                    dropped_items.append(item)

            renumbered = [
                replace(item, step_index=idx + 1) for idx, item in enumerate(kept_items)
            ]
            final_cited = tuple(
                dict.fromkeys(
                    cid
                    for item in renumbered
                    for cid in (item.cited_clause_ids or (item.cited_clause_id,))
                )
            )
            final_abstained = grounding.abstained
            final_reason = grounding.refusal_reason
            if not renumbered and not grounding.abstained:
                final_abstained = True
                final_reason = "EVIDENCE_REVOKED_PRE_ISSUE"

            blocked_union = tuple(
                sorted(
                    set(blocked_obsolete_ids)
                    | {b.sop_id for b in fresh.blocked_revisions}
                )
            )
            issuance.update(
                rechecked=True,
                config_hash_at_issue=issue_config_hash,
                dropped_step_count=len(dropped_items),
                revoked_clause_ids=sorted(
                    {
                        cid
                        for item in dropped_items
                        for cid in (item.cited_clause_ids or (item.cited_clause_id,))
                    }
                ),
                final_checklist=renumbered,
                final_cited=final_cited,
                final_abstained=final_abstained,
                final_reason=final_reason,
                dropped_sentences=[item.sentence for item in dropped_items],
            )
            return LedgerPreInsertDecision(
                config_hash=issue_config_hash,
                cited_clauses=final_cited,
                blocked_obsolete=blocked_union,
                pruned_acl=tuple(pruned_acl_ids),
                abstained=final_abstained,
                refusal_reason=final_reason,
            )

        if pre_ledger_hook is not None:
            pre_ledger_hook()

        ledger_entry = self.cite_ledger.record_event(
            request_id=req_id,
            station_id=station_id,
            engineer_role=role,
            config_hash=config_hash,
            cited_clauses=grounding.cited_clause_ids,
            blocked_obsolete=blocked_obsolete_ids,
            pruned_acl=pruned_acl_ids,
            abstained=grounding.abstained,
            refusal_reason=grounding.refusal_reason,
            created_at=evaluated_at,
            pre_insert=_pre_issuance_guard,
        )

        final_checklist = issuance.get("final_checklist", list(grounding.checklist))
        final_cited = issuance.get("final_cited", grounding.cited_clause_ids)
        final_abstained = issuance.get("final_abstained", grounding.abstained)
        final_reason = issuance.get("final_reason", grounding.refusal_reason)
        revoked_pre_issue_rejections = [
            {
                "sentence": sent,
                "reason_code": "CITATION_REVOKED_PRE_ISSUE",
                "detail": "Cited SOP edition was revoked or superseded before checklist issuance.",
            }
            for sent in issuance.get("dropped_sentences", [])
        ]

        return {
            "request_id": req_id,
            "station_id": station_id,
            "engineer_role": role,
            "clearance_level": eng_ctx.clearance_level,
            "config_hash": config_hash,
            "edition_epoch": edition_epoch,
            "db_degraded": self.db.degraded_mode,
            "lexer": {
                "normalized_text": lexed.normalized_text,
                "resolved_query": lexed.resolved_query,
                "stripped_artifacts": list(lexed.stripped_artifacts),
                "coreferences": [asdict(c) for c in lexed.coreferences],
                "token_count": len(lexed.tokens),
            },
            "acl_pruning": {
                "authorized_sop_ids": list(acl_result.authorized_ids),
                "pruned_count": len(acl_result.pruned_records),
                "pruned_records": [asdict(r) for r in acl_result.pruned_records],
                "cache_hit": acl_result.cache_hit,
            },
            "revision_gating": {
                "active_sop_ids": list(rev_result.active_sop_ids),
                "blocked_count": len(rev_result.blocked_revisions),
                "blocked_revisions": [asdict(b) for b in rev_result.blocked_revisions],
                "cycles_detected": [asdict(c) for c in rev_result.cycles_detected],
                "overlap_conflicts": [asdict(o) for o in rev_result.overlap_conflicts],
            },
            "retrieval": {
                "scored_corpus_clauses": fusion.diagnostics.corpus_clause_count,
                "candidates": [
                    {
                        "clause_id": c.clause.clause_id,
                        "sop_id": c.clause.sop_id,
                        "clause_code": c.clause.clause_code,
                        "bm25_score": c.bm25_score,
                        "dense_score": c.dense_score,
                        "rrf_score": c.rrf_score,
                    }
                    for c in fusion.candidates
                ],
            },
            "grounding": {
                "abstained": final_abstained,
                "refusal_reason": final_reason,
                "free_energy": grounding.free_energy,
                "energy_threshold": grounding.energy_threshold,
                "calibrated_confidence": grounding.calibrated_confidence,
                "grounding_coverage": grounding.grounding_coverage,
                "checklist": [asdict(item) for item in final_checklist],
                "rejected_claims": [asdict(r) for r in grounding.rejected_claims]
                + revoked_pre_issue_rejections,
                "cited_clause_ids": list(final_cited),
            },
            "issuance_recheck": {
                "rechecked": bool(issuance.get("rechecked", False)),
                "config_hash_at_query": config_hash,
                "config_hash_at_issue": issuance.get("config_hash_at_issue", config_hash),
                "dropped_step_count": issuance.get("dropped_step_count", 0),
                "revoked_clause_ids": issuance.get("revoked_clause_ids", []),
            },
            "ledger": {
                "entry_seq": ledger_entry.entry_seq,
                "entry_hash": ledger_entry.entry_hash,
                "prev_hash": ledger_entry.prev_hash,
                "config_hash": ledger_entry.config_hash,
                "deduplicated": ledger_entry.deduplicated,
            },
        }

    def run_demo(self) -> dict[str, Any]:
        """Run a standard multi-turn observatory dome SOP inspection scenario."""
        turns = (
            DialogTurn(
                turn_index=0,
                speaker="engineer",
                utterance="正在巡检阿里4.2米圆顶主镜镀铝腔室与快门驱动系统。",
                station_hint="OBS-ALI-5100",
                bay_hint="Ali-4.2m-Dome-A",
            ),
        )
        follow_up = "\ufeffＭ１主镜\u200b铝膜脱附🔭，刚才那台4.2米圆顶镀膜前高真空和清洗液怎么核对？"
        response = self.ask(
            utterance=follow_up,
            station_id="OBS-ALI-5100",
            role="cryo_specialist",
            clearance_level="L3_CRYO_OPTICS",
            history=turns,
            evaluated_at="2026-06-15T12:00:00Z",
        )
        chain = self.cite_ledger.verify_chain()
        return {
            "scenario": "demo_multi_turn_ali_mirror_checklist",
            "response": response,
            "ledger_verification": asdict(chain),
        }

    def run_degraded(self) -> dict[str, Any]:
        """Exercise dirty inputs, cycle detection, OOD abstention, and ACL isolation."""
        sample_dir = default_sample_dir()
        corrupted_path = sample_dir / "corrupted_mirror_revisions.json"
        cycle_report: list[dict[str, Any]] = []
        if corrupted_path.is_file():
            with corrupted_path.open("r", encoding="utf-8") as handle:
                raw_corrupted = json.load(handle)
            nodes = [
                MirrorEditionNode(
                    sop_id=n["sop_id"],
                    sop_family=n["sop_family"],
                    version_seq=int(n["version_seq"]),
                    status=n["status"],
                    effective_start=n["effective_start"],
                    effective_end=n["effective_end"],
                    supersedes_id=n.get("supersedes_id"),
                    superseded_by_id=n.get("superseded_by_id"),
                    title=n.get("title", ""),
                )
                for n in raw_corrupted.get("editions", [])
            ]
            rev_check = self.rev_resolver.resolve(
                editions=nodes,
                at_timestamp="2026-06-15T12:00:00Z",
                config_hash="degraded-probe",
            )
            cycle_report = [asdict(c) for c in rev_check.cycles_detected]

        ood_result = self.ask(
            utterance="请问高海拔咖啡机萃取压力不足怎么调研磨度？",
            station_id="OBS-ALI-5100",
            role="dome_operator",
            clearance_level="L2_STATION_OPS",
            evaluated_at="2026-06-15T12:00:00Z",
        )
        unauthorized_probe = self.ask(
            utterance="主镜镀铝脱膜用热碱液还是氯化铁？高真空要多少？",
            station_id="OBS-XIN-2080",
            role="trainee_tech",
            clearance_level="L1_PUBLIC",
            evaluated_at="2026-06-15T12:00:00Z",
        )
        return {
            "scenario": "degraded_resilience_suite",
            "corrupted_revision_cycles": cycle_report,
            "ood_abstention": {
                "abstained": ood_result["grounding"]["abstained"],
                "refusal_reason": ood_result["grounding"]["refusal_reason"],
                "free_energy": ood_result["grounding"]["free_energy"],
            },
            "acl_unauthorized_isolation": {
                "pruned_count": unauthorized_probe["acl_pruning"]["pruned_count"],
                "scored_corpus_clauses": unauthorized_probe["retrieval"]["scored_corpus_clauses"],
                "abstained": unauthorized_probe["grounding"]["abstained"],
                "refusal_reason": unauthorized_probe["grounding"]["refusal_reason"],
            },
        }

    def run_offline_eval(self, dataset_path: str | Path | None = None) -> dict[str, Any]:
        """Run offline RAG evaluation over a JSON benchmark dataset."""
        target = Path(dataset_path) if dataset_path else (default_sample_dir() / "degraded_eval_queries.json")
        with target.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        cases = [
            AstroEvalCase(
                case_id=str(item["case_id"]),
                bucket=str(item["bucket"]),
                relevant_clause_ids=tuple(item.get("relevant_clause_ids", [])),
                predicted_clause_ids=tuple(item.get("predicted_clause_ids", [])),
                obsolete_clause_ids=tuple(item.get("obsolete_clause_ids", [])),
                unauthorized_clause_ids=tuple(item.get("unauthorized_clause_ids", [])),
                cited_clause_ids=tuple(item.get("cited_clause_ids", [])),
                grounding_coverage=float(item.get("grounding_coverage", 0.0)),
                abstained=bool(item.get("abstained", False)),
                expected_abstain=bool(item.get("expected_abstain", False)),
            )
            for item in raw.get("cases", [])
        ]
        report = self.rag_eval.evaluate(cases)
        return asdict(report)

    def transition_edition(self, payload: dict[str, Any]) -> EditionMutationReceipt:
        """Dispatch publish/supersede/revoke mutations cleanly to the edition vault."""
        action = str(payload.get("action", "")).lower()
        if action == "publish":
            clauses = tuple(
                StoredSopClause(
                    clause_id=str(c["clause_id"]),
                    clause_code=str(c["clause_code"]),
                    equipment_tag=str(c["equipment_tag"]),
                    safety_tag=str(c["safety_tag"]),
                    text=str(c["text"]),
                )
                for c in payload.get("clauses", [])
            )
            req = EditionPublishRequest(
                sop_id=str(payload["sop_id"]),
                sop_family=str(payload["sop_family"]),
                title=str(payload["title"]),
                station_id=str(payload["station_id"]),
                dome_bay=str(payload["dome_bay"]),
                subsystem=str(payload["subsystem"]),
                required_clearance=str(payload["required_clearance"]),
                effective_start=str(payload["effective_start"]),
                effective_end=str(payload["effective_end"]),
                clauses=clauses,
                version_seq=int(payload.get("version_seq", 1)),
                status=str(payload.get("status", "ACTIVE")),
            )
            return self.edition_vault.publish_edition(req)

        if action == "supersede":
            new_raw = payload["new_edition"]
            clauses = tuple(
                StoredSopClause(
                    clause_id=str(c["clause_id"]),
                    clause_code=str(c["clause_code"]),
                    equipment_tag=str(c["equipment_tag"]),
                    safety_tag=str(c["safety_tag"]),
                    text=str(c["text"]),
                )
                for c in new_raw.get("clauses", [])
            )
            new_req = EditionPublishRequest(
                sop_id=str(new_raw["sop_id"]),
                sop_family=str(new_raw["sop_family"]),
                title=str(new_raw["title"]),
                station_id=str(new_raw["station_id"]),
                dome_bay=str(new_raw["dome_bay"]),
                subsystem=str(new_raw["subsystem"]),
                required_clearance=str(new_raw["required_clearance"]),
                effective_start=str(new_raw["effective_start"]),
                effective_end=str(new_raw["effective_end"]),
                clauses=clauses,
                version_seq=int(new_raw.get("version_seq", 1)),
                status=str(new_raw.get("status", "ACTIVE")),
            )
            sup_req = EditionSupersedeRequest(
                old_sop_id=str(payload["old_sop_id"]),
                expected_old_version=int(payload["expected_old_version"]),
                new_edition=new_req,
            )
            return self.edition_vault.supersede_edition(sup_req)

        if action == "revoke":
            rev_req = EditionRevokeRequest(
                sop_id=str(payload["sop_id"]),
                expected_version=int(payload["expected_version"]),
                reason=str(payload.get("reason", "")),
            )
            return self.edition_vault.revoke_edition(rev_req)

        raise ValueError(f"Unsupported edition transition action: {action}")

    def close(self) -> None:
        self.db.close()
