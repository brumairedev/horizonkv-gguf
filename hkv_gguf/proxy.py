from __future__ import annotations

import argparse
import json
import shutil
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from inspect import Parameter, signature
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from .context_manager import TieredContextManager
from .l4_store import L4BlockStore
from .slot_pager import SlotKVPager


def _construct_with_supported_arguments(
    constructor: Any,
    candidates: dict[str, Any],
    positional_fallback: tuple[Any, ...] = (),
) -> Any:
    """Construct an object using the keyword arguments its signature accepts."""
    try:
        parameters = signature(constructor).parameters
        accepts_kwargs = any(
            parameter.kind is Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        kwargs = (
            candidates
            if accepts_kwargs
            else {key: value for key, value in candidates.items() if key in parameters}
        )
        return constructor(**kwargs)
    except (TypeError, ValueError):
        return constructor(*positional_fallback)


def _safe_session_id(session_id: str) -> str:
    """Return a filesystem-safe session identifier."""
    value = str(session_id).strip()
    if not value or value in {".", ".."}:
        return "default"
    safe = "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in value
    )
    return safe[:128] or "default"


def _jsonable(value: Any) -> Any:
    """Convert common telemetry values into JSON-serializable values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "to_dict"):
        try:
            return _jsonable(value.to_dict())
        except Exception:
            return str(value)
    return str(value)


class HKVProxyState:
    """Shared configuration, session managers, and telemetry for the proxy."""

    def __init__(
        self,
        backend_url: str,
        sessions_root: str | Path,
        max_ctx_tokens: int = 32768,
        reserve_output_tokens: int = 4096,
        hot_tail_tokens: int = 12288,
        default_session: str = "default",
    ) -> None:
        self.backend_url = backend_url.rstrip("/")
        self.sessions_root = Path(sessions_root)
        self.max_ctx_tokens = max_ctx_tokens
        self.reserve_output_tokens = reserve_output_tokens
        self.hot_tail_tokens = hot_tail_tokens
        self.default_session = default_session
        self.lock = threading.RLock()
        self.managers: dict[str, TieredContextManager] = {}
        self.l4_store_type: type[L4BlockStore] = L4BlockStore
        self.slot_pager = SlotKVPager(
            backend_url=self.backend_url,
            sessions_dir=str(self.sessions_root),
        )
        self.stats: dict[str, int] = {
            "requests": 0,
            "paged_requests": 0,
            "backend_errors": 0,
            "recalled_blocks": 0,
        }

    def get_manager(self, session_id: str) -> TieredContextManager:
        """Lazily create or return the manager for a safe persistent session."""
        safe_id = _safe_session_id(session_id)
        with self.lock:
            manager = self.managers.get(safe_id)
            if manager is not None:
                return manager
            session_path = self.sessions_root / safe_id
            session_path.mkdir(parents=True, exist_ok=True)
            manager = _construct_with_supported_arguments(
                TieredContextManager,
                {
                    "session_dir": session_path,
                    "session_path": session_path,
                    "sessions_root": self.sessions_root,
                    "session_id": safe_id,
                    "max_ctx_tokens": self.max_ctx_tokens,
                    "reserve_output_tokens": self.reserve_output_tokens,
                    "hot_tail_tokens": self.hot_tail_tokens,
                },
                (session_path,),
            )
            self.managers[safe_id] = manager
            return manager

    def derive_session_id(self, headers: Any, body: dict[str, Any]) -> str:
        """Derive a session identifier from the request header or JSON body."""
        header_value = headers.get("X-HKV-Session")
        for value in (
            header_value,
            body.get("user"),
            body.get("session_id"),
            self.default_session,
        ):
            if value is not None and str(value).strip():
                return _safe_session_id(str(value))
        return "default"

    def telemetry(self) -> dict[str, Any]:
        """Return global, per-session, and slot-pager telemetry."""
        with self.lock:
            session_stats: dict[str, Any] = {}
            for session_id, manager in self.managers.items():
                value: Any = {}
                for attribute in ("stats", "telemetry", "get_stats"):
                    candidate = getattr(manager, attribute, None)
                    if callable(candidate):
                        try:
                            value = candidate()
                            break
                        except Exception:
                            continue
                    if candidate is not None:
                        value = candidate
                        break
                session_stats[session_id] = _jsonable(value)
            slot_stats: Any = {}
            for attribute in ("stats", "telemetry", "get_stats"):
                candidate = getattr(self.slot_pager, attribute, None)
                if callable(candidate):
                    try:
                        slot_stats = candidate()
                        break
                    except Exception:
                        continue
                if candidate is not None:
                    slot_stats = candidate
                    break
            return {
                "global": dict(self.stats),
                "sessions": session_stats,
                "slot_pager": _jsonable(slot_stats),
            }


class _ProxyHandler(BaseHTTPRequestHandler):
    """HTTP handler implementing OpenAI-compatible and HorizonKV endpoints."""

    server: ThreadingHTTPServer
    state: HKVProxyState

    def log_message(self, format_string: str, *args: Any) -> None:
        """Use the standard HTTP server logger."""
        super().log_message(format_string, *args)

    def _send_json(self, status: int, payload: Any) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _backend_request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        request = urllib.request.Request(
            f"{self.state.backend_url}/{path.lstrip('/')}",
            data=body,
            headers=headers or {},
            method=method,
        )
        return urllib.request.urlopen(request, timeout=None)

    def do_GET(self) -> None:
        """Handle health, telemetry, session listing, and model listing."""
        path = urlsplit(self.path).path.rstrip("/") or "/"
        if path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "backend": self.state.backend_url,
                    "sessions": len(self.state.managers),
                    "stats": dict(self.state.stats),
                },
            )
            return
        if path == "/hkv/stats":
            self._send_json(200, self.state.telemetry())
            return
        if path == "/hkv/sessions":
            self.state.sessions_root.mkdir(parents=True, exist_ok=True)
            sessions = sorted(
                entry.name
                for entry in self.state.sessions_root.iterdir()
                if entry.is_dir()
            )
            self._send_json(200, {"sessions": sessions})
            return
        if path == "/v1/models":
            try:
                with self._backend_request("GET", "models") as response:
                    data = response.read()
                    self.send_response(response.status)
                    self.send_header(
                        "Content-Type",
                        response.headers.get("Content-Type", "application/json"),
                    )
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except urllib.error.HTTPError as error:
                data = error.read()
                self.send_response(error.code)
                self.send_header(
                    "Content-Type",
                    error.headers.get("Content-Type", "application/json"),
                )
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as error:
                self._send_json(502, {"error": str(error)})
            return
        self._send_json(404, {"error": "not found"})

    def do_DELETE(self) -> None:
        """Close and delete a persistent session."""
        parts = [unquote(part) for part in urlsplit(self.path).path.split("/") if part]
        if len(parts) != 3 or parts[:2] != ["hkv", "sessions"]:
            self._send_json(404, {"error": "not found"})
            return
        session_id = _safe_session_id(parts[2])
        with self.state.lock:
            manager = self.state.managers.pop(session_id, None)
            if manager is not None:
                close = getattr(manager, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            path = self.state.sessions_root / session_id
            if path.exists():
                shutil.rmtree(path)
        self._send_json(200, {"status": "deleted", "session_id": session_id})

    def do_POST(self) -> None:
        """Handle session save/load and chat-completion requests."""
        path = urlsplit(self.path).path.rstrip("/")
        parts = [unquote(part) for part in path.split("/") if part]
        if len(parts) == 4 and parts[:2] == ["hkv", "sessions"]:
            self._handle_session_action(_safe_session_id(parts[2]), parts[3])
            return
        if path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        self._handle_chat_completion()

    def _handle_session_action(self, session_id: str, action: str) -> None:
        if action not in {"save", "load"}:
            self._send_json(404, {"error": "not found"})
            return
        try:
            manager = self.state.get_manager(session_id)
            if action == "save":
                flush = getattr(manager, "flush", None)
                if callable(flush):
                    flush()
                pager_method = getattr(self.state.slot_pager, "save_slot", None)
            else:
                pager_method = getattr(self.state.slot_pager, "restore_slot", None)
            slot_result = None
            if callable(pager_method):
                try:
                    slot_result = pager_method(session_id)
                except Exception as error:
                    slot_result = {"error": str(error)}
            self._send_json(
                200,
                {"status": action, "session_id": session_id, "slot": _jsonable(slot_result)},
            )
        except Exception as error:
            self._send_json(500, {"error": str(error)})

    def _handle_chat_completion(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            body = json.loads(raw_body.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            self._send_json(400, {"error": str(error)})
            return

        session_id = self.state.derive_session_id(self.headers, body)
        messages = body.get("messages", [])
        tools = body.get("tools")
        if not isinstance(messages, list):
            self._send_json(400, {"error": "messages must be a list"})
            return
        try:
            manager = self.state.get_manager(session_id)
            paged_messages, telemetry = manager.prepare_messages(messages, tools)
            # Jinja safety net for Qwen3.8 / Llama / Gemma templates:
            # 1) Merge any multiple system messages into index 0
            # 2) Ensure at least one role=="user" message exists AFTER system
            sys_msgs = [m for m in paged_messages if m.get("role") == "system"]
            non_sys = [m for m in paged_messages if m.get("role") != "system"]
            if len(sys_msgs) > 1:
                merged_txt = "\n\n".join(str(m.get("content", "")) for m in sys_msgs if str(m.get("content", "")).strip())
                sys_msgs = [{"role": "system", "content": merged_txt}]
            if not any(m.get("role") == "user" for m in non_sys):
                last_orig_user = next((dict(m) for m in reversed(messages) if m.get("role") == "user"), None)
                anchor = last_orig_user if last_orig_user is not None else {"role": "user", "content": "Continue with the task based on the conversation and tool results."}
                non_sys.insert(0, anchor)
            # Qwen3.8 Jinja multi_step_tool checks for a user query with non-empty text
            for m in non_sys:
                if m.get("role") == "user" and isinstance(m.get("content"), list):
                    txt_parts = [p.get("text", "") for p in m["content"] if isinstance(p, dict) and p.get("type") == "text"]
                    if txt_parts:
                        m["content"] = "\n".join(txt_parts)
            paged_messages = sys_msgs + non_sys
            print(
                f"[HKV] sess={session_id} paged={telemetry.get('paged')} "
                f"{telemetry.get('orig_tokens',0)}->{telemetry.get('final_tokens',0)}tok "
                f"in_roles={[m.get('role') for m in messages][:6]}..{[m.get('role') for m in messages][-3:]} "
                f"out_roles={[m.get('role') for m in paged_messages]}",
                flush=True,
            )
            forwarded = dict(body)
            forwarded["messages"] = paged_messages
            forwarded_body = json.dumps(forwarded, ensure_ascii=False).encode("utf-8")
        except Exception as error:
            self._send_json(500, {"error": str(error)})
            return

        original_tokens = _first_value(
            telemetry, "orig_tokens", "original_tokens", "input_tokens", default=0
        )
        final_tokens = _first_value(
            telemetry, "final_tokens", "paged_tokens", "kept_tokens", default=0
        )
        recalled = _first_value(
            telemetry, "recalled_blocks", "blocks_recalled", default=0
        )
        prune_ratio = _first_value(
            telemetry, "sbox_prune_ratio", "prune_ratio", "pruning_ratio", default=0.0
        )
        paged = bool(_first_value(telemetry, "paged", "is_paged", default=False))
        stream = bool(body.get("stream", False))
        request_headers = {"Content-Type": "application/json"}
        for header in ("Authorization", "Accept"):
            value = self.headers.get(header)
            if value:
                request_headers[header] = value

        with self.state.lock:
            self.state.stats["requests"] += 1
            if paged:
                self.state.stats["paged_requests"] += 1
            try:
                self.state.stats["recalled_blocks"] += int(recalled or 0)
            except (TypeError, ValueError):
                pass

        try:
            response = self._backend_request(
                "POST", "chat/completions", forwarded_body, request_headers
            )
        except urllib.error.HTTPError as error:
            response = error
        except Exception as error:
            with self.state.lock:
                self.state.stats["backend_errors"] += 1
            self._send_json(502, {"error": str(error)})
            return

        with response:
            self.send_response(response.status)
            self.send_header("X-HKV-Session", session_id)
            self.send_header("X-HKV-Paged", "true" if paged else "false")
            self.send_header("X-HKV-Orig-Tokens", str(original_tokens))
            self.send_header("X-HKV-Final-Tokens", str(final_tokens))
            self.send_header("X-HKV-Recalled-Blocks", str(recalled))
            self.send_header("X-HKV-Prune-Ratio", str(prune_ratio))
            content_type = (
                "text/event-stream"
                if stream
                else response.headers.get("Content-Type", "application/json")
            )
            self.send_header("Content-Type", content_type)
            if not stream:
                data = response.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            try:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return


def _first_value(
    source: Any,
    *keys: str,
    default: Any,
) -> Any:
    """Read the first available telemetry field from a mapping or object."""
    for key in keys:
        if isinstance(source, dict) and key in source:
            return source[key]
        if hasattr(source, key):
            return getattr(source, key)
    return default


def create_proxy_server(
    host: str = "127.0.0.1",
    port: int = 8090,
    backend_url: str = "http://127.0.0.1:8080/v1",
    sessions_root: str = "./hkv_sessions",
    max_ctx_tokens: int = 32768,
    reserve_output_tokens: int = 4096,
    hot_tail_tokens: int = 12288,
) -> ThreadingHTTPServer:
    """Create and return the HorizonKV OpenAI-compatible proxy server."""
    state = HKVProxyState(
        backend_url=backend_url,
        sessions_root=sessions_root,
        max_ctx_tokens=max_ctx_tokens,
        reserve_output_tokens=reserve_output_tokens,
        hot_tail_tokens=hot_tail_tokens,
    )
    handler = type("HKVBoundProxyHandler", (_ProxyHandler,), {"state": state})
    return ThreadingHTTPServer((host, port), handler)


def run_proxy_server(
    host: str = "127.0.0.1",
    port: int = 8090,
    backend_url: str = "http://127.0.0.1:8080/v1",
    sessions_root: str = "./hkv_sessions",
    max_ctx_tokens: int = 32768,
    reserve_output_tokens: int = 4096,
    hot_tail_tokens: int = 12288,
) -> None:
    """Create and run the HorizonKV OpenAI-compatible proxy server."""
    server = create_proxy_server(
        host=host,
        port=port,
        backend_url=backend_url,
        sessions_root=sessions_root,
        max_ctx_tokens=max_ctx_tokens,
        reserve_output_tokens=reserve_output_tokens,
        hot_tail_tokens=hot_tail_tokens,
    )
    print(
        f"HorizonKV proxy listening on http://{host}:{port} "
        f"(backend: {backend_url})",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the HorizonKV OpenAI proxy.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--backend", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--sessions", default="./hkv_sessions")
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--reserve-output", type=int, default=4096)
    parser.add_argument("--hot-tail", type=int, default=12288)
    arguments = parser.parse_args()
    run_proxy_server(
        host=arguments.host,
        port=arguments.port,
        backend_url=arguments.backend,
        sessions_root=arguments.sessions,
        max_ctx_tokens=arguments.ctx,
        reserve_output_tokens=arguments.reserve_output,
        hot_tail_tokens=arguments.hot_tail,
    )
