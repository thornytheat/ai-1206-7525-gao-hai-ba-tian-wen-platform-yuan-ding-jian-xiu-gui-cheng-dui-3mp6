"""Structured JSON CLI for the observatory dome maintenance RAG system."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from observatory_dome_rag.dome_dialog_lexer import DialogTurn
from observatory_dome_rag.dome_edition_vault import (
    EditionConflictError,
    StaleVersionError,
)
from observatory_dome_rag.pipeline import ObservatoryDomePipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="observatory-dome-rag",
        description="High-altitude observatory dome maintenance RAG CLI",
    )
    parser.add_argument(
        "--db-path",
        default=os.environ.get("DOME_DB_PATH", ":memory:"),
        help="SQLite WAL path or :memory:",
    )
    parser.add_argument(
        "--config-dir",
        default=os.environ.get("DOME_CONFIG_DIR", ""),
        help="Directory containing dome_acl_policy.json and mirror_sops_seed.json",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run standard multi-turn observatory dome SOP demo")
    sub.add_parser("degraded", help="Run dirty-input, cycle, OOD, and ACL isolation probes")

    ask_p = sub.add_parser("ask", help="Execute end-to-end dome SOP retrieval and grounding")
    ask_p.add_argument("--station", required=True, help="Station ID, e.g. OBS-ALI-5100")
    ask_p.add_argument("--role", required=True, help="Engineer role, e.g. cryo_specialist")
    ask_p.add_argument("--clearance", default="", help="Optional explicit clearance tier")
    ask_p.add_argument("--query", required=True, help="Observatory engineer query text")
    ask_p.add_argument("--at", default="2026-06-15T12:00:00Z", help="UTC timestamp")
    ask_p.add_argument("--top-k", type=int, default=4, help="Max retrieved clauses")
    ask_p.add_argument("--turns-json", default="[]", help="JSON array of prior dialog turns")
    ask_p.add_argument(
        "--request-id",
        default="",
        help="Idempotency key; retrying with the same ID while the catalog is "
        "unchanged appends no new ledger entry",
    )

    ed_p = sub.add_parser("edition", help="Inspect or mutate SOP editions in SQLite WAL vault")
    ed_p.add_argument(
        "--action",
        required=True,
        choices=["list", "publish", "supersede", "revoke"],
        help="Edition operation",
    )
    ed_p.add_argument("--sop-id", default="", help="SOP ID for revoke action")
    ed_p.add_argument("--expected-version", type=int, default=1, help="Optimistic lock version")
    ed_p.add_argument("--reason", default="", help="Revocation reason")
    ed_p.add_argument("--payload-json", default="", help="JSON payload or path to JSON file")

    ev_p = sub.add_parser("eval", help="Run offline RAG retrieval and grounding benchmark")
    ev_p.add_argument("--dataset", default="", help="Path to evaluation JSON cases")

    return parser


def _load_json_arg(raw_or_path: str) -> dict[str, Any]:
    if not raw_or_path:
        return {}
    candidate = Path(raw_or_path)
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return json.loads(raw_or_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config_dir = args.config_dir or None
    pipeline = ObservatoryDomePipeline(db_path=args.db_path, config_dir=config_dir)

    try:
        if args.command == "demo":
            result = pipeline.run_demo()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "degraded":
            result = pipeline.run_degraded()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "ask":
            raw_turns = json.loads(args.turns_json)
            if not isinstance(raw_turns, list):
                raise ValueError("--turns-json must decode to a JSON list")
            turns = tuple(
                DialogTurn(
                    turn_index=int(item.get("turn_index", idx)),
                    speaker=str(item.get("speaker", "engineer")),
                    utterance=str(item["utterance"]),
                    station_hint=str(item.get("station_hint", "")),
                    bay_hint=str(item.get("bay_hint", "")),
                    subsystem_hint=str(item.get("subsystem_hint", "")),
                )
                for idx, item in enumerate(raw_turns)
            )
            result = pipeline.ask(
                utterance=args.query,
                station_id=args.station,
                role=args.role,
                clearance_level=args.clearance or None,
                history=turns,
                evaluated_at=args.at,
                top_k=args.top_k,
                request_id=args.request_id or None,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "edition":
            if args.action == "list":
                editions = [asdict(ed) for ed in pipeline.edition_vault.list_editions()]
                cfg_hash, epoch = pipeline.edition_vault.current_config_state()
                payload = {
                    "config_hash": cfg_hash,
                    "edition_epoch": epoch,
                    "count": len(editions),
                    "editions": editions,
                }
                print(json.dumps(payload, ensure_ascii=False, indent=2))
                return 0

            data = _load_json_arg(args.payload_json)
            data["action"] = args.action
            if args.action == "revoke":
                if args.sop_id:
                    data["sop_id"] = args.sop_id
                data.setdefault("expected_version", args.expected_version)
                if args.reason:
                    data["reason"] = args.reason
            receipt = pipeline.transition_edition(data)
            print(json.dumps(asdict(receipt), ensure_ascii=False, indent=2))
            return 0

        if args.command == "eval":
            dataset = args.dataset or None
            report = pipeline.run_offline_eval(dataset_path=dataset)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

        return 1
    except (ValueError, KeyError, json.JSONDecodeError, StaleVersionError, EditionConflictError) as exc:
        err_payload = {
            "error": type(exc).__name__,
            "message": str(exc),
        }
        print(json.dumps(err_payload, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
