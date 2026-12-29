from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from functools import lru_cache
from typing import Any


def _is_cyrillic(char: str) -> bool:
    codepoint = ord(char)
    return (
        0x0400 <= codepoint <= 0x052F
        or 0x2DE0 <= codepoint <= 0x2DFF
        or 0xA640 <= codepoint <= 0xA69F
    )


def _estimate_uncached(text: str) -> int:
    if not text:
        return 0

    total = 0.0
    run_category: str | None = None
    run_length = 0

    def rate(category: str) -> float:
        return {
            "ascii_word": 3.8,
            "cyrillic": 2.1,
            "digit": 2.7,
            "space": 4.0,
            "symbol": 1.8,
        }[category]

    def flush(category: str | None, length: int) -> float:
        if category is None or length == 0:
            return 0.0
        return math.ceil(length / rate(category))

    for char in text:
        if char.isspace():
            category = "space"
        elif _is_cyrillic(char):
            category = "cyrillic"
        elif char.isascii() and char.isalpha():
            category = "ascii_word"
        elif char.isdigit():
            category = "digit"
        elif char.isascii() and char.isalnum():
            category = "ascii_word"
        else:
            category = "symbol"

        if category == run_category:
            run_length += 1
        else:
            total += flush(run_category, run_length)
            run_category = category
            run_length = 1

    total += flush(run_category, run_length)
    return max(1, int(total))


@lru_cache(maxsize=8192)
def _cached_count(text_hash: int, text_length: int, text: str) -> int:
    # Including the original text keeps hash collisions from affecting results.
    del text_hash, text_length
    return _estimate_uncached(text)


class TokenEstimator:
    """Estimate token counts locally, with an optional exact-count HTTP backend."""

    def __init__(self, backend_url: str | None = None, timeout: float = 2.0) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        self.backend_url = backend_url.rstrip("/") if backend_url else None
        self.timeout = timeout

    def count(self, text: str) -> int:
        """Return a fast local token-count estimate."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            return 0
        if len(text) <= 4096:
            return _cached_count(hash(text), len(text), text)
        return _estimate_uncached(text)

    def count_exact(self, text: str) -> int:
        """Try the configured tokenizer service and fall back to the local estimate."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not self.backend_url:
            return self.count(text)

        payload = json.dumps({"content": text}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.backend_url}/tokenize",
            data=payload,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result: Any = json.loads(response.read().decode("utf-8"))
            if isinstance(result, int) and not isinstance(result, bool):
                return max(0, result)
            if isinstance(result, list):
                return len(result)
            if isinstance(result, dict):
                for key in ("count", "token_count", "tokens"):
                    value = result.get(key)
                    if isinstance(value, int) and not isinstance(value, bool):
                        return max(0, value)
                    if isinstance(value, list):
                        return len(value)
        except (
            OSError,
            ValueError,
            TypeError,
            urllib.error.URLError,
            urllib.error.HTTPError,
        ):
            pass
        return self.count(text)

    def count_messages(self, messages: list[dict]) -> int:
        """Estimate tokens in chat messages, including per-message overhead."""
        total = 0
        for message in messages:
            if not isinstance(message, dict):
                continue
            total += 4
            role = message.get("role")
            if role is not None:
                total += self.count(str(role))

            content = message.get("content")
            if isinstance(content, str):
                total += self.count(content)
            elif content is not None:
                total += self.count(
                    json.dumps(content, ensure_ascii=False, default=str)
                )

            tool_calls = message.get("tool_calls")
            if tool_calls:
                try:
                    encoded = json.dumps(tool_calls, ensure_ascii=False, default=str)
                except (TypeError, ValueError):
                    encoded = str(tool_calls)
                total += self.count(encoded)
        return total

    def split_into_blocks(
        self,
        text: str,
        block_tokens: int = 256,
        overlap_tokens: int = 32,
    ) -> list[str]:
        """Split text into approximate token-sized slices, retaining source text."""
        if block_tokens <= 0:
            raise ValueError("block_tokens must be greater than zero")
        if overlap_tokens < 0:
            raise ValueError("overlap_tokens cannot be negative")
        if not text:
            return []

        boundaries = re.compile(r"\n{2,}|\n|(?<=[.!?])\s+")
        blocks: list[str] = []
        start = 0
        text_length = len(text)

        while start < text_length:
            remaining = text[start:]
            if self.count(remaining) <= block_tokens:
                blocks.append(remaining)
                break

            low = start + 1
            high = text_length
            best_end = low
            while low <= high:
                middle = (low + high) // 2
                if self.count(text[start:middle]) <= block_tokens:
                    best_end = middle
                    low = middle + 1
                else:
                    high = middle - 1

            if best_end <= start:
                best_end = start + 1

            candidate_end = best_end
            boundary_end = None
            for match in boundaries.finditer(text, start, best_end):
                if match.end() > start:
                    boundary_end = match.end()
            if boundary_end is not None and boundary_end > start:
                candidate_end = boundary_end

            blocks.append(text[start:candidate_end])
            if candidate_end >= text_length:
                break

            next_start = candidate_end
            if overlap_tokens:
                low = start
                high = candidate_end
                overlap_start = candidate_end
                while low <= high:
                    middle = (low + high) // 2
                    if self.count(text[middle:candidate_end]) <= overlap_tokens:
                        overlap_start = middle
                        high = middle - 1
                    else:
                        low = middle + 1
                if overlap_start < candidate_end:
                    next_start = overlap_start

            if next_start <= start:
                next_start = candidate_end
            start = next_start

        return blocks
