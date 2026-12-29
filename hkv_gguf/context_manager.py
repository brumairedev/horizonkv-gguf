from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .l4_store import L4BlockStore
from .qbox_index import QBoxHybridIndex
from .tokenizer import TokenEstimator


class TieredContextManager:
    """Manage conversation context across hot, RAM, and NVMe-backed tiers."""

    def __init__(
        self,
        session_dir: str,
        max_ctx_tokens: int = 32768,
        reserve_output_tokens: int = 4096,
        hot_tail_tokens: int = 12288,
        block_tokens: int = 256,
        ram_cache_max_bytes: int = 128 * 1024 * 1024,
        dim: int = 128,
        sbox_size: int = 8,
        backend_url: str | None = None,
    ) -> None:
        self.session_dir = str(Path(session_dir))
        Path(self.session_dir).mkdir(parents=True, exist_ok=True)
        self.max_ctx_tokens = max(1024, int(max_ctx_tokens))
        self.reserve_output_tokens = max(0, int(reserve_output_tokens))
        self.hot_tail_tokens = max(1, int(hot_tail_tokens))
        self.block_tokens = max(1, int(block_tokens))
        self.ram_cache_max_bytes = max(0, int(ram_cache_max_bytes))

        self.tokenizer = TokenEstimator(backend_url=backend_url)
        self.store = L4BlockStore(self.session_dir, dim=dim, sbox_size=sbox_size)
        self.index = QBoxHybridIndex(
            store=self.store,
            dim=dim,
        )
        self._ram_cache: OrderedDict[int, str] = OrderedDict()
        self._ram_cache_bytes = 0
        self._content_hashes: set[str] = set()
        self._block_meta: dict[int, dict[str, Any]] = {}
        self._next_block_id = 0
        self._closed = False
        self._lock = threading.RLock()
        self._last_search_tel: dict[str, Any] = {}

    @staticmethod
    def _utf8_size(text: str) -> int:
        return len(text.encode("utf-8", errors="replace"))

    def _count_tokens(self, text: str) -> int:
        for name in ("count_tokens", "estimate_tokens", "count"):
            method = getattr(self.tokenizer, name, None)
            if callable(method):
                result = method(text)
                if isinstance(result, (int, float)):
                    return max(0, int(result))
        return max(1, (len(text) + 3) // 4) if text else 0

    def _count_messages(self, messages: list[dict[str, Any]]) -> int:
        total = 0
        for message in messages:
            total += self._count_tokens(str(message.get("content", "")))
            total += self._count_tokens(str(message.get("role", ""))) + 4
        return total

    def _split_blocks(self, content: str) -> list[str]:
        splitter = getattr(self.tokenizer, "split_into_blocks", None)
        if callable(splitter):
            blocks = splitter(
                content,
                self.block_tokens,
                overlap_tokens=32,
            )
            return [str(block) for block in blocks if str(block)]
        return [content] if content else []

    def _store_block(self, block_id: int, text: str, metadata: dict[str, Any]) -> None:
        for name in ("put_block", "write_block", "add_block", "store_block"):
            method = getattr(self.store, name, None)
            if callable(method):
                try:
                    method(block_id, text, metadata)
                except TypeError:
                    try:
                        method(block_id, text)
                    except TypeError:
                        method(
                            {
                                "block_id": block_id,
                                "text": text,
                                "metadata": metadata,
                            }
                        )
                return
        raise AttributeError("L4BlockStore has no supported block-write method")

    def _index_block(self, block_id: int, text: str, metadata: dict[str, Any]) -> None:
        for name in ("add", "add_block", "index_block", "insert"):
            method = getattr(self.index, name, None)
            if callable(method):
                try:
                    method(block_id, text, metadata)
                except TypeError:
                    try:
                        method(block_id, text)
                    except TypeError:
                        method(
                            text=text,
                            block_id=block_id,
                            metadata=metadata,
                        )
                return
        raise AttributeError("QBoxHybridIndex has no supported indexing method")

    def _cache_block(self, block_id: int, text: str) -> None:
        previous = self._ram_cache.pop(block_id, None)
        if previous is not None:
            self._ram_cache_bytes -= self._utf8_size(previous)
        size = self._utf8_size(text)
        if size > self.ram_cache_max_bytes:
            return
        self._ram_cache[block_id] = text
        self._ram_cache_bytes += size
        while self._ram_cache and self._ram_cache_bytes > self.ram_cache_max_bytes:
            _, evicted = self._ram_cache.popitem(last=False)
            self._ram_cache_bytes -= self._utf8_size(evicted)

    def ingest_message(self, role: str, content: str, turn_idx: int) -> list[int]:
        """Persist and index unique token blocks from a message."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Context manager is closed")
            new_ids: list[int] = []
            for text in self._split_blocks(content):
                digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
                if digest in self._content_hashes:
                    continue
                self._content_hashes.add(digest)
                tok_count = self._count_tokens(text)
                block_id = self.index.index_text(
                    text,
                    token_count=tok_count,
                    turn_idx=int(turn_idx),
                    role=role,
                )
                self._next_block_id = max(self._next_block_id, block_id + 1)
                metadata = {
                    "role": role,
                    "turn_idx": int(turn_idx),
                    "token_count": tok_count,
                    "sha256": digest,
                }
                self._block_meta[block_id] = metadata
                self._cache_block(block_id, text)
                new_ids.append(block_id)
            return new_ids

    def _get_block(self, block_id: int) -> str | None:
        cached = self._ram_cache.pop(block_id, None)
        if cached is not None:
            self._ram_cache[block_id] = cached
            return cached
        try:
            value = self.store.read_block_text(block_id)
        except (KeyError, IndexError, FileNotFoundError):
            return None
        if isinstance(value, str):
            self._cache_block(block_id, value)
            return value
        return None

    def _search(self, query: str, top_k: int) -> list[Any]:
        res = self.index.search(query, top_k=top_k, neighbor_radius=1)
        if isinstance(res, tuple) and len(res) == 2:
            selected, tel = res
            self._last_search_tel = tel
            return list(selected or [])
        return list(res or [])

    @staticmethod
    def _result_id(result: Any) -> int | None:
        if isinstance(result, int):
            return result
        if isinstance(result, tuple) and result and isinstance(result[0], int):
            return result[0]
        if isinstance(result, dict):
            for key in ("block_id", "id", "index"):
                value = result.get(key)
                if isinstance(value, int):
                    return value
        for key in ("block_id", "id", "index"):
            value = getattr(result, key, None)
            if isinstance(value, int):
                return value
        return None

    def _flush(self) -> None:
        for target in (self.store, self.index):
            method = getattr(target, "flush", None)
            if callable(method):
                method()

    def _disk_bytes(self) -> int:
        total = 0
        root = Path(self.session_dir)
        try:
            for path in root.rglob("*"):
                if path.is_file():
                    try:
                        total += path.stat().st_size
                    except OSError:
                        continue
        except OSError:
            return total
        return total

    def _truncate_middle(self, text: str, token_limit: int) -> str:
        if token_limit <= 0:
            return ""
        cur_toks = self._count_tokens(text)
        if cur_toks <= token_limit:
            return text
        marker = "\n[…]\n"
        marker_tokens = self._count_tokens(marker)
        remaining = max(0, token_limit - marker_tokens)
        if remaining == 0:
            return ""
        # Estimate chars/token from the real text (handles dense HTML/SVG/Cyrillic accurately!)
        chars_per_tok = max(1.0, len(text) / max(1, cur_toks))
        left_budget = remaining // 2
        right_budget = remaining - left_budget
        left_chars = min(len(text), int(left_budget * chars_per_tok))
        right_chars = min(len(text) - left_chars, int(right_budget * chars_per_tok))
        out = text[:left_chars] + marker + (text[-right_chars:] if right_chars else "")
        # Guarantee strict <= token_limit (handles unevenly dense head/tail HTML)
        while self._count_tokens(out) > token_limit and (left_chars > 16 or right_chars > 16):
            left_chars = max(0, int(left_chars * 0.8))
            right_chars = max(0, int(right_chars * 0.8))
            out = text[:left_chars] + marker + (text[-right_chars:] if right_chars else "")
        return out

    def _trim_messages(self, messages: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
        result = [dict(message) for message in messages]
        # First: middle-truncate oversized tool/non-system messages instead of deleting the latest tool result!
        if self._count_messages(result) > budget and len(result) > 1:
            last_idx = len(result) - 1
            for i in range(len(result)):
                if result[i].get("role") == "tool" and self._count_messages(result) > budget:
                    excess = self._count_messages(result) - budget
                    current = self._count_tokens(str(result[i].get("content", "")))
                    target = max(128, current - excess - 16)
                    if target < current:
                        result[i]["content"] = self._truncate_middle(str(result[i].get("content", "")), target)
            # If the very last message is still oversized, truncate it cleanly rather than popping it
            if self._count_messages(result) > budget and result[last_idx].get("role") != "system":
                excess = self._count_messages(result) - budget
                current = self._count_tokens(str(result[last_idx].get("content", "")))
                target = max(64, current - excess - 16)
                result[last_idx]["content"] = self._truncate_middle(str(result[last_idx].get("content", "")), target)
        while result and self._count_messages(result) > budget:
            # Never pop the very last message (keeps latest user query or latest tool result intact!)
            removable = next(
                (i for i in range(len(result) - 1) if result[i].get("role") != "system"),
                None,
            )
            if removable is None:
                break
            result.pop(removable)
        if self._count_messages(result) > budget:
            for message in result:
                if message.get("role") == "system":
                    excess = self._count_messages(result) - budget
                    current = self._count_tokens(str(message.get("content", "")))
                    message["content"] = self._truncate_middle(
                        str(message.get("content", "")),
                        max(0, current - excess - 1),
                    )
                    if self._count_messages(result) <= budget:
                        break
        return result

    def prepare_messages(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> tuple[list[dict], dict]:
        """Fit messages into the context budget and retrieve archived blocks."""
        original = [dict(message) for message in messages]
        tool_overhead = self._count_tokens(json.dumps(tools, ensure_ascii=False)) if tools else 0
        budget = max(
            1024,
            self.max_ctx_tokens - self.reserve_output_tokens - tool_overhead,
        )
        orig_tokens = self._count_messages(original) + tool_overhead
        if orig_tokens <= budget:
            for idx, message in enumerate(original[:-1]):
                if message.get("role") != "system":
                    self.ingest_message(
                        str(message.get("role", "user")),
                        str(message.get("content", "")),
                        idx,
                    )
            return original, {
                "paged": False,
                "orig_tokens": orig_tokens,
                "final_tokens": orig_tokens,
                "budget_tokens": budget,
            }

        systems = [dict(m) for m in original if m.get("role") == "system"]
        others = [dict(m) for m in original if m.get("role") != "system"]
        pinned_limit = max(1, int(budget * 0.40))
        for message in systems:
            text = str(message.get("content", ""))
            if self._count_tokens(text) > pinned_limit:
                message["content"] = self._truncate_middle(text, pinned_limit)

        pinned_tokens = self._count_messages(systems)
        hot_limit = min(self.hot_tail_tokens, int(budget * 0.55))
        # Preserve room for at least one 'user' anchor when the tail ends with tool results
        single_msg_cap = max(256, min(hot_limit, max(256, budget - pinned_tokens - 512)))
        hot_reversed: list[dict[str, Any]] = []
        hot_used = 0
        for message in reversed(others):
            size = self._count_messages([message])
            if hot_reversed and hot_used + size > hot_limit:
                break
            # Truncate ANY oversized tail message (especially giant webfetch/read_file tool outputs!)
            # so it stays visible in hot_tail instead of being archived/dropped (which caused tool loops).
            if not hot_reversed and size > single_msg_cap:
                message = dict(message)
                message["content"] = self._truncate_middle(
                    str(message.get("content", "")),
                    max(128, single_msg_cap - 16),
                )
                size = self._count_messages([message])
            if hot_reversed and hot_used + size > hot_limit:
                break
            hot_reversed.append(message)
            hot_used += size
            # If this message is a tool result, also pull its matching preceding assistant(tool_calls) message!
            if message.get("role") == "tool":
                continue
        hot_tail = list(reversed(hot_reversed))
        hot_start = len(others) - len(hot_tail)
        archived = others[:hot_start]
        # Qwen3.8 / Llama / Gemma Jinja templates require at least one 'user' message!
        if not any(m.get("role") == "user" for m in hot_tail):
            for m in reversed(archived):
                if m.get("role") == "user":
                    anchor = dict(m)
                    a_txt = str(anchor.get("content", ""))
                    if self._count_tokens(a_txt) > 1024:
                        anchor["content"] = self._truncate_middle(a_txt, 1024)
                    hot_tail.insert(0, anchor)
                    hot_used += self._count_messages([anchor])
                    break
        for idx, message in enumerate(archived):
            self.ingest_message(
                str(message.get("role", "user")),
                str(message.get("content", "")),
                idx,
            )

        last_user = next(
            (
                str(message.get("content", ""))
                for message in reversed(others)
                if message.get("role") == "user"
            ),
            "",
        )
        query = last_user[-2000:]
        retrieval_budget = budget - pinned_tokens - hot_used - 160
        search_started = time.perf_counter()
        hits = self._search(query, 32) if retrieval_budget > 200 and query else []
        search_ms = (time.perf_counter() - search_started) * 1000.0

        ranked: list[tuple[int, float, str]] = []
        seen: set[int] = set()
        for hit in hits:
            block_id = self._result_id(hit)
            if block_id is None or block_id in seen:
                continue
            seen.add(block_id)
            text = self._get_block(block_id)
            if text is None:
                continue
            score = 0.0
            if isinstance(hit, dict):
                score = float(hit.get("score", 0.0) or 0.0)
            else:
                score = float(getattr(hit, "score", 0.0) or 0.0)
            ranked.append((block_id, score, text))

        selected: list[tuple[int, float, str]] = []
        used = 0
        for item in sorted(ranked, key=lambda value: value[0]):
            size = self._count_tokens(item[2])
            if used + size <= retrieval_budget:
                selected.append(item)
                used += size

        def _build_assembled(sel: list[tuple[int, float, str]]) -> list[dict[str, Any]]:
            sys_parts = [str(m.get("content", "")) for m in systems if str(m.get("content", "")).strip()]
            if sel:
                rec_text = "\n\n".join(text for _, _, text in sel)
                sys_parts.append(
                    f"[HorizonKV Memory — {len(sel)} relevant blocks recalled "
                    f"from {self._next_block_id} archived blocks on NVMe]\n"
                    f"{rec_text}"
                )
            merged_sys = [{"role": "system", "content": "\n\n".join(sys_parts)}] if sys_parts else []
            return merged_sys + hot_tail

        assembled = _build_assembled(selected)
        final_tokens = self._count_messages(assembled) + tool_overhead
        if final_tokens > budget and selected:
            while selected and final_tokens > budget:
                selected.pop()
                assembled = _build_assembled(selected)
                final_tokens = self._count_messages(assembled) + tool_overhead

        if final_tokens > budget:
            assembled = self._trim_messages(assembled, max(1, budget - tool_overhead))
            final_tokens = self._count_messages(assembled) + tool_overhead

        self._flush()
        total_archived = self._next_block_id
        stats = self.get_stats()
        telemetry = {
            "paged": True,
            "orig_tokens": orig_tokens,
            "final_tokens": final_tokens,
            "budget_tokens": budget,
            "recalled_blocks": len(selected),
            "total_archived_blocks": total_archived,
            "sbox_prune_ratio": float(self._last_search_tel.get("sbox_prune_ratio", stats.get("sbox_prune_ratio", 0.0))),
            "nvme_disk_bytes": self._disk_bytes(),
            "ram_cache_blocks": len(self._ram_cache),
            "ram_cache_bytes": self._ram_cache_bytes,
            "search_ms": search_ms,
            "tier_savings_ratio": max(0.0, 1.0 - final_tokens / max(1, orig_tokens)),
        }
        return assembled, telemetry

    def get_stats(self) -> dict:
        """Return in-memory, archive, and index statistics."""
        result: dict[str, Any] = {
            "total_archived_blocks": self._next_block_id,
            "ram_cache_blocks": len(self._ram_cache),
            "ram_cache_bytes": self._ram_cache_bytes,
            "ram_cache_max_bytes": self.ram_cache_max_bytes,
            "nvme_disk_bytes": self._disk_bytes(),
        }
        for name in ("get_stats", "stats", "statistics"):
            method = getattr(self.index, name, None)
            if callable(method):
                value = method()
                if isinstance(value, dict):
                    result.update(value)
                    break
        for key in ("sbox_prune_ratio",):
            if key not in result:
                result[key] = 0.0
        return result

    def save(self) -> None:
        """Flush persistent stores."""
        if not self._closed:
            self._flush()

    def close(self) -> None:
        """Flush and close backing stores when supported."""
        if self._closed:
            return
        self._flush()
        for target in (self.index, self.store):
            method = getattr(target, "close", None)
            if callable(method):
                method()
        self._closed = True
