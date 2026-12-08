"""Standard-library ThreadingHTTPServer JSON API for observatory dome RAG."""

from __future__ import annotations

import argparse
import json
import os
import threading
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from observatory_dome_rag.dome_dialog_lexer import DialogTurn
from observatory_dome_rag.dome_edition_vault import (
    EditionConflictError,
    StaleVersionError,
)
from observatory_dome_rag.pipeline import ObservatoryDomePipeline

ROUTE_MANIFEST: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "description": "Service and SQLite WAL liveness"},
    {"method": "GET", "path": "/routes", "description": "Available HTTP JSON API endpoints"},
    {"method": "GET", "path": "/api/v1/editions", "description": "List stored SOP editions"},
    {"method": "GET", "path": "/api/v1/ledger/verify", "description": "Verify SHA-256 citation chain"},
    {"method": "POST", "path": "/api/v1/dome/ask", "description": "Run ACL-pruned dome SOP RAG"},
    {"method": "POST", "path": "/api/v1/editions/transition", "description": "Publish/supersede/revoke SOP"},
    {"method": "POST", "path": "/api/v1/ledger/export", "description": "Atomically export ledger JSON"},
    {"method": "POST", "path": "/api/v1/eval/run", "description": "Execute offline RAG benchmark"},
]


class DomeApiRuntime:
    """Thread-safe container holding the shared ObservatoryDomePipeline."""

    def __init__(
        self,
        db_path: str = ":memory:",
        config_dir: str | None = None,
    ) -> None:
        self.pipeline = ObservatoryDomePipeline(db_path=db_path, config_dir=config_dir)
        self.lock = threading.Lock()


def make_handler(runtime: DomeApiRuntime) -> type[BaseHTTPRequestHandler]:
    """Bind a ThreadingHTTPServer handler class to a specific DomeApiRuntime."""

    class ObservatoryHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "")
            if not raw_len:
                raise ValueError("Missing Content-Length header.")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc
            if length <= 0 or length > 2_000_000:
                raise ValueError("Request body length must be within (0, 2000000].")
            payload_bytes = self.rfile.read(length)
            try:
                decoded = json.loads(payload_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Malformed JSON payload: {exc}") from exc
            if not isinstance(decoded, dict):
                raise ValueError("JSON request body must be an object.")
            return decoded

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/healthz":
                with runtime.lock:
                    cfg_hash, epoch = runtime.pipeline.edition_vault.current_config_state()
                    binding = runtime.pipeline.db.binding
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "observatory-dome-rag",
                        "config_hash": cfg_hash,
                        "edition_epoch": epoch,
                        "wal_enabled": binding.wal_enabled,
                        "degraded_mode": binding.degraded_mode,
                    },
                )
                return

            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": ROUTE_MANIFEST})
                return

            if path == "/api/v1/editions":
                with runtime.lock:
                    editions = [asdict(ed) for ed in runtime.pipeline.edition_vault.list_editions()]
                    cfg_hash, epoch = runtime.pipeline.edition_vault.current_config_state()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "config_hash": cfg_hash,
                        "edition_epoch": epoch,
                        "count": len(editions),
                        "editions": editions,
                    },
                )
                return

            if path == "/api/v1/ledger/verify":
                with runtime.lock:
                    verification = runtime.pipeline.cite_ledger.verify_chain()
                self._send_json(HTTPStatus.OK, asdict(verification))
                return

            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "NOT_FOUND", "message": f"Unknown GET route: {path}"},
            )

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json_body()
            except ValueError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "INVALID_REQUEST", "message": str(exc)},
                )
                return

            if path == "/api/v1/dome/ask":
                try:
                    utterance = body.get("utterance")
                    station_id = body.get("station_id")
                    role = body.get("role")
                    if not isinstance(utterance, str) or not utterance.strip():
                        raise ValueError("Field 'utterance' must be a non-empty string.")
                    if not isinstance(station_id, str) or not station_id.strip():
                        raise ValueError("Field 'station_id' must be a non-empty string.")
                    if not isinstance(role, str) or not role.strip():
                        raise ValueError("Field 'role' must be a non-empty string.")

                    top_k = body.get("top_k", 4)
                    if not isinstance(top_k, int) or top_k <= 0 or top_k > 25:
                        raise ValueError("Field 'top_k' must be an integer in [1, 25].")

                    raw_history = body.get("history", [])
                    if not isinstance(raw_history, list):
                        raise ValueError("Field 'history' must be a list.")
                    turns = tuple(
                        DialogTurn(
                            turn_index=int(t.get("turn_index", idx)),
                            speaker=str(t.get("speaker", "engineer")),
                            utterance=str(t["utterance"]),
                            station_hint=str(t.get("station_hint", "")),
                            bay_hint=str(t.get("bay_hint", "")),
                            subsystem_hint=str(t.get("subsystem_hint", "")),
                        )
                        for idx, t in enumerate(raw_history)
                    )
                    drafts = body.get("draft_sentences")
                    if drafts is not None and not isinstance(drafts, list):
                        raise ValueError("Field 'draft_sentences' must be a list of strings.")

                    request_id = body.get("request_id")
                    if request_id is not None and (
                        not isinstance(request_id, str)
                        or not request_id.strip()
                        or len(request_id) > 128
                    ):
                        raise ValueError(
                            "Field 'request_id' must be a non-empty string of at most 128 chars."
                        )

                    with runtime.lock:
                        result = runtime.pipeline.ask(
                            utterance=utterance,
                            station_id=station_id,
                            role=role,
                            clearance_level=body.get("clearance_level"),
                            engineer_id=str(body.get("engineer_id", "api-engineer")),
                            history=turns,
                            evaluated_at=str(body.get("evaluated_at", "2026-06-15T12:00:00Z")),
                            top_k=top_k,
                            draft_sentences=drafts,
                            request_id=request_id,
                        )
                    self._send_json(HTTPStatus.OK, result)
                except (ValueError, KeyError, TypeError) as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "BAD_ASK_INPUT", "message": str(exc)},
                    )
                return

            if path == "/api/v1/editions/transition":
                try:
                    with runtime.lock:
                        receipt = runtime.pipeline.transition_edition(body)
                    self._send_json(HTTPStatus.OK, asdict(receipt))
                except StaleVersionError as exc:
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {"error": "STALE_VERSION_CONFLICT", "message": str(exc)},
                    )
                except (EditionConflictError, ValueError, KeyError, TypeError) as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "INVALID_EDITION_TRANSITION", "message": str(exc)},
                    )
                return

            if path == "/api/v1/ledger/export":
                target = body.get("target_path")
                if not isinstance(target, str) or not target.strip():
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "BAD_EXPORT_PATH", "message": "Field 'target_path' is required."},
                    )
                    return
                with runtime.lock:
                    cfg_hash, _ = runtime.pipeline.edition_vault.current_config_state()
                    receipt = runtime.pipeline.cite_ledger.export_json_atomic(
                        target_path=Path(target),
                        config_hash=cfg_hash,
                    )
                self._send_json(HTTPStatus.OK, asdict(receipt))
                return

            if path == "/api/v1/eval/run":
                try:
                    dataset = body.get("dataset_path")
                    with runtime.lock:
                        report = runtime.pipeline.run_offline_eval(dataset_path=dataset)
                    self._send_json(HTTPStatus.OK, report)
                except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "BAD_EVAL_REQUEST", "message": str(exc)},
                    )
                return

            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "NOT_FOUND", "message": f"Unknown POST route: {path}"},
            )

    return ObservatoryHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str = ":memory:",
    config_dir: str | None = None,
) -> tuple[ThreadingHTTPServer, DomeApiRuntime]:
    runtime = DomeApiRuntime(db_path=db_path, config_dir=config_dir)
    server = ThreadingHTTPServer((host, port), make_handler(runtime))
    return server, runtime


def main() -> int:
    parser = argparse.ArgumentParser(description="Observatory Dome RAG HTTP JSON server")
    parser.add_argument("--host", default=os.environ.get("DOME_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DOME_PORT", "8000")))
    parser.add_argument("--db-path", default=os.environ.get("DOME_DB_PATH", ":memory:"))
    parser.add_argument("--config-dir", default=os.environ.get("DOME_CONFIG_DIR", ""))
    args = parser.parse_args()

    server, runtime = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db_path,
        config_dir=args.config_dir or None,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        runtime.pipeline.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
