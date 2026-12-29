"""Binary KV-cache session pager for llama-server.exe (/slots save/restore).

Persists and restores llama-server KV-cache slots to disk via the
``/slots/{id}?action=save|restore`` HTTP endpoints, tracking saved files in a
local ``index.json`` and enforcing an LRU disk budget.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

__all__ = ["SlotKVPager"]

_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_SAFE_LEN = 64
_INDEX_NAME = "index.json"


class SlotKVPager:
    """Persist and restore llama-server KV-cache slots to disk."""

    def __init__(
        self,
        backend_url: str,
        sessions_dir: str,
        max_disk_bytes: int = 20 * 1024**3,
        timeout: float = 15.0,
    ) -> None:
        self.backend_url = backend_url.rstrip("/")
        self.base_url = self._derive_base_url(self.backend_url)
        self.sessions_dir = Path(sessions_dir)
        self.max_disk_bytes = int(max_disk_bytes)
        self.timeout = float(timeout)
        self._supported: bool | None = None
        self._lock = threading.Lock()
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.sessions_dir / _INDEX_NAME

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _derive_base_url(backend_url: str) -> str:
        """Strip a trailing ``/v1`` segment to obtain the server root URL."""
        url = backend_url.rstrip("/")
        if url.endswith("/v1"):
            url = url[: -len("/v1")]
        return url.rstrip("/")

    @staticmethod
    def _sanitize(session_id: str) -> str:
        """Return a filesystem-safe stem: alnum/-/_ (<=64 chars) + sha256 suffix."""
        digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8]
        safe = _SAFE_RE.sub("_", session_id).strip("_")
        if not safe:
            safe = "session"
        safe = safe[:_MAX_SAFE_LEN]
        return f"{safe}_{digest}"

    def _filename_for(self, session_id: str) -> str:
        return f"{self._sanitize(session_id)}.kvbin"

    # ------------------------------------------------------------- index storage

    def _load_index(self) -> dict[str, dict[str, Any]]:
        if not self._index_path.exists():
            return {}
        try:
            with self._index_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _save_index(self, index: dict[str, dict[str, Any]]) -> None:
        tmp = self._index_path.with_suffix(".json.tmp")
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(index, fh, indent=2, sort_keys=True)
            os.replace(tmp, self._index_path)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    # ------------------------------------------------------------------ HTTP I/O

    def _request(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, bytes]:
        """Perform an HTTP request; return ``(status, body)`` (status 0 on error)."""
        data: bytes | None = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            body = b""
            try:
                body = exc.read()
            except Exception:
                pass
            return int(exc.code), body
        except (urllib.error.URLError, OSError, TimeoutError, ValueError):
            return 0, b""

    # --------------------------------------------------------------- public API

    def probe_support(self) -> bool:
        """Return True if the backend exposes a usable ``/slots`` endpoint.

        The result is cached after a definitive HTTP response. Connection
        failures are not cached so a later call may retry.
        """
        if self._supported is not None:
            return self._supported
        status, body = self._request("GET", f"{self.base_url}/slots")
        if status == 0:
            return False
        supported = False
        if status == 200:
            try:
                parsed = json.loads(body.decode("utf-8"))
                supported = isinstance(parsed, (list, dict))
            except (ValueError, UnicodeDecodeError):
                supported = False
        self._supported = supported
        return supported

    def save_slot(self, session_id: str, slot_id: int = 0) -> dict[str, Any]:
        """Save ``slot_id`` to disk and record it in the index (with LRU eviction)."""
        filename = self._filename_for(session_id)
        url = f"{self.base_url}/slots/{slot_id}?action=save"
        status, body = self._request("POST", url, {"filename": filename})
        result: dict[str, Any] = {
            "ok": status == 200,
            "session_id": session_id,
            "filename": filename,
            "slot_id": slot_id,
            "status": status,
        }
        if status != 200:
            result["error"] = body.decode("utf-8", errors="replace")[:500]
            return result

        path = self.sessions_dir / filename
        try:
            size = path.stat().st_size
        except OSError:
            size = 0

        now = time.time()
        with self._lock:
            index = self._load_index()
            index[filename] = {
                "session_id": session_id,
                "filename": filename,
                "slot_id": slot_id,
                "size": size,
                "saved_at": now,
                "last_used": now,
            }
            evicted = self._evict_locked(index)
            self._save_index(index)

        result["size"] = size
        result["evicted"] = evicted
        return result

    def restore_slot(self, session_id: str, slot_id: int = 0) -> dict[str, Any]:
        """Restore a previously saved session into ``slot_id``."""
        filename = self._filename_for(session_id)
        url = f"{self.base_url}/slots/{slot_id}?action=restore"
        status, body = self._request("POST", url, {"filename": filename})
        result: dict[str, Any] = {
            "ok": status == 200,
            "session_id": session_id,
            "filename": filename,
            "slot_id": slot_id,
            "status": status,
        }
        if status != 200:
            result["error"] = body.decode("utf-8", errors="replace")[:500]
            return result

        now = time.time()
        with self._lock:
            index = self._load_index()
            if filename in index:
                index[filename]["last_used"] = now
                self._save_index(index)
        return result

    def list_saved(self) -> list[dict[str, Any]]:
        """Return saved-session metadata, most recently used first."""
        with self._lock:
            index = self._load_index()
        items = [dict(meta) for meta in index.values()]
        items.sort(key=lambda m: float(m.get("last_used", 0)), reverse=True)
        return items

    def delete_saved(self, session_id: str) -> bool:
        """Remove a saved session from the index and disk; return True if removed."""
        filename = self._filename_for(session_id)
        with self._lock:
            index = self._load_index()
            existed = filename in index
            index.pop(filename, None)
            self._save_index(index)

        removed_file = False
        path = self.sessions_dir / filename
        try:
            if path.exists():
                path.unlink()
                removed_file = True
        except OSError:
            pass
        return existed or removed_file

    def stats(self) -> dict[str, Any]:
        """Return pager statistics."""
        with self._lock:
            index = self._load_index()
        total = sum(int(meta.get("size", 0)) for meta in index.values())
        return {
            "supported": self.probe_support(),
            "saved_count": len(index),
            "total_bytes": total,
            "max_disk_bytes": self.max_disk_bytes,
        }

    # ------------------------------------------------------------------ eviction

    def _evict_locked(self, index: dict[str, dict[str, Any]]) -> list[str]:
        """Evict least-recently-used entries until total size fits the budget.

        Caller must hold ``self._lock``. Mutates ``index`` in place and returns
        the list of evicted filenames.
        """
        total = sum(int(meta.get("size", 0)) for meta in index.values())
        if total <= self.max_disk_bytes:
            return []

        evicted: list[str] = []
        ordered = sorted(
            index.items(),
            key=lambda kv: float(kv[1].get("last_used", 0)),
        )
        for fname, meta in ordered:
            if total <= self.max_disk_bytes:
                break
            size = int(meta.get("size", 0))
            try:
                (self.sessions_dir / fname).unlink(missing_ok=True)
            except OSError:
                pass
            index.pop(fname, None)
            total -= size
            evicted.append(fname)
        return evicted
