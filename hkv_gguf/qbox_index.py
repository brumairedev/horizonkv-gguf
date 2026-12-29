from __future__ import annotations

import hashlib
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


_HKV_REPO = (Path(__file__).resolve().parent.parent / "HKV").resolve()
if _HKV_REPO.is_dir() and str(_HKV_REPO) not in sys.path:
    sys.path.insert(0, str(_HKV_REPO))

try:
    from horizonkv.qbox import qbox_ub_numpy as _real_qbox_ub_numpy
except ImportError:
    _real_qbox_ub_numpy = None


_WORD_RE = re.compile(r"[^\W_]+(?:_[^\W_]+)*", re.UNICODE)
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-zа-яё0-9])(?=[A-ZА-ЯЁ])", re.UNICODE)
_SENTENCE_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+", re.UNICODE)


def _split_identifier(token: str) -> list[str]:
    """Return a full identifier and its lowercase component tokens."""
    parts: list[str] = []
    for segment in token.split("_"):
        parts.extend(part for part in _CAMEL_BOUNDARY_RE.sub(" ", segment).split() if part)
    result = [token.lower()]
    result.extend(part.lower() for part in parts if len(part) >= 2)
    return result


def extract_terms(text: str) -> list[str]:
    """Extract lowercase Unicode words, numbers, and identifier components."""
    terms: list[str] = []
    for match in _WORD_RE.finditer(text):
        token = match.group(0)
        components = _split_identifier(token)
        for term in components:
            if len(term) >= 2 or term.isnumeric():
                terms.append(term)
    return terms


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8", errors="surrogatepass"), digest_size=8).digest()
    value = int.from_bytes(digest, "little", signed=False)
    return value % dim, (1.0 if (value >> 63) == 0 else -1.0)


def embed_text(text: str, dim: int = 128) -> np.ndarray:
    """Create a deterministic signed-feature-hashed, unit-length text embedding."""
    if dim <= 0:
        raise ValueError("dim must be positive")

    vector = np.zeros(dim, dtype=np.float32)
    if not text:
        return vector

    raw_tokens = [match.group(0) for match in _WORD_RE.finditer(text)]
    token_groups = [_split_identifier(token) for token in raw_tokens]
    lexical_tokens: list[str] = []
    for group in token_groups:
        lexical_tokens.extend(group)

    features: list[tuple[str, float]] = []
    features.extend((f"word:{token}", 1.5) for token in lexical_tokens)

    for left, right in zip(lexical_tokens, lexical_tokens[1:]):
        features.append((f"bigram:{left}\x1f{right}", 0.8))

    for token in raw_tokens:
        normalized = token.lower()
        padded = f"^{normalized}$"
        for width in (3, 4):
            if len(padded) >= width:
                features.extend(
                    (f"char{width}:{padded[index:index + width]}", 0.4)
                    for index in range(len(padded) - width + 1)
                )

    for feature, weight in features:
        bucket, sign = _hash_feature(feature, dim)
        vector[bucket] += np.float32(weight * sign)

    norm = float(np.linalg.norm(vector))
    if norm > 0.0:
        vector /= np.float32(norm)
    return vector


def qbox_ub_numpy(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    k_lo: np.ndarray,
    k_hi: np.ndarray,
    margin: float = 0.0,
) -> np.ndarray:
    """Compute the exact QBox upper bound for one query and one or more key boxes."""
    q_lo_arr = np.asarray(q_lo, dtype=np.float32)
    q_hi_arr = np.asarray(q_hi, dtype=np.float32)
    k_lo_arr = np.asarray(k_lo, dtype=np.float32)
    k_hi_arr = np.asarray(k_hi, dtype=np.float32)

    if _real_qbox_ub_numpy is not None:
        try:
            return np.asarray(
                _real_qbox_ub_numpy(q_lo_arr, q_hi_arr, k_lo_arr, k_hi_arr, margin=margin),
                dtype=np.float32,
            )
        except TypeError:
            try:
                return np.asarray(
                    _real_qbox_ub_numpy(q_lo_arr, q_hi_arr, k_lo_arr, k_hi_arr, margin),
                    dtype=np.float32,
                )
            except (TypeError, ValueError):
                pass

    qlo_pos = np.maximum(q_lo_arr, 0.0)
    qhi_pos = np.maximum(q_hi_arr, 0.0)
    qlo_neg = np.minimum(q_lo_arr, 0.0)
    qhi_neg = np.minimum(q_hi_arr, 0.0)
    klo_pos = np.maximum(k_lo_arr, 0.0)
    khi_pos = np.maximum(k_hi_arr, 0.0)
    klo_neg = np.minimum(k_lo_arr, 0.0)
    khi_neg = np.minimum(k_hi_arr, 0.0)

    result = (
        np.matmul(qhi_pos, np.swapaxes(khi_pos, -1, -2))
        + np.matmul(qlo_neg, np.swapaxes(klo_neg, -1, -2))
        + np.matmul(qlo_pos, np.swapaxes(khi_neg, -1, -2))
        + np.matmul(qhi_neg, np.swapaxes(klo_pos, -1, -2))
        + np.float32(margin)
    )
    return np.asarray(result, dtype=np.float32)


class QBoxHybridIndex:
    """Hybrid QBox and BM25-style search over an L4BlockStore."""

    def __init__(self, store: Any, dim: int = 128, prune_keep_sboxes: int = 16) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if prune_keep_sboxes <= 0:
            raise ValueError("prune_keep_sboxes must be positive")
        self.store = store
        self.dim = dim
        self.prune_keep_sboxes = prune_keep_sboxes
        self.term_counts: dict[str, Counter[int]] = defaultdict(Counter)
        self.block_terms: dict[int, Counter[str]] = {}
        self._document_lengths: dict[int, int] = {}
        self.rebuild_term_index()

    def index_text(self, text: str, token_count: int, turn_idx: int = 0, role: str = "user") -> int:
        """Append a text block and update the in-memory lexical postings."""
        embedding = embed_text(text, self.dim)
        append = getattr(self.store, "append_block", None)
        if not callable(append):
            raise AttributeError("store must provide append_block")

        try:
            block_id = append(
                text=text,
                embedding=embedding,
                token_count=token_count,
                turn_idx=turn_idx,
                role=role,
            )
        except TypeError:
            try:
                block_id = append(text, embedding, token_count, turn_idx, role)
            except TypeError:
                block_id = append(text, token_count, turn_idx, role, embedding)

        if block_id is None:
            blocks = self._load_blocks()
            block_id = self._block_id(blocks[-1]) if blocks else 0
        block_id = int(block_id)
        counts = Counter(extract_terms(text))
        self._add_document(block_id, counts, token_count)
        return block_id

    def rebuild_term_index(self) -> None:
        """Rebuild lexical postings by reading the store's persisted blocks."""
        self.term_counts = defaultdict(Counter)
        self.block_terms = {}
        self._document_lengths = {}
        total = int(self.store.stats()["block_count"])
        for block_id in range(total):
            text = self.store.read_block_text(block_id)
            counts = Counter(extract_terms(str(text)))
            meta = self.store.get_meta(block_id) if hasattr(self.store, "get_meta") else {}
            tc = meta.get("token_count") if isinstance(meta, dict) else None
            self._add_document(block_id, counts, int(tc) if tc is not None else sum(counts.values()))

    def search(
        self,
        query: str,
        top_k: int = 12,
        exclude_ids: set[int] | None = None,
        neighbor_radius: int = 1,
    ) -> tuple[list[tuple[int, float]], dict[str, int | float]]:
        """Search blocks using Level-2 Super-Box QBox pruning + BM25 lexical boost."""
        started = time.perf_counter()
        if top_k <= 0:
            return [], {
                "total_blocks": 0,
                "total_sboxes": 0,
                "scanned_sboxes": 0,
                "sbox_prune_ratio": 0.0,
                "scanned_boxes": 0,
                "search_ms": (time.perf_counter() - started) * 1000.0,
            }

        excluded = exclude_ids or set()
        query_lo, query_hi = self._query_box(query)
        q_mid = (query_lo + query_hi) * np.float32(0.5)

        s_lo, s_hi = self.store.load_sbox_envelopes()
        total_sboxes = int(s_lo.shape[0])
        total_blocks = int(self.store.stats()["block_count"])
        sbox_size = int(getattr(self.store, "sbox_size", 8))

        if total_sboxes == 0 or total_blocks == 0:
            return [], {
                "total_blocks": total_blocks,
                "total_sboxes": total_sboxes,
                "scanned_sboxes": 0,
                "sbox_prune_ratio": 0.0,
                "scanned_boxes": 0,
                "search_ms": (time.perf_counter() - started) * 1000.0,
            }

        # Step 2: Vectorized QBox upper bound over ALL Level-2 Super-Boxes at once!
        ub_sbox = np.asarray(qbox_ub_numpy(query_lo, query_hi, s_lo, s_hi), dtype=np.float32).reshape(-1)
        adaptive_keep = max(self.prune_keep_sboxes, int(math.ceil(total_sboxes * 0.10)))
        keep_k = min(total_sboxes, adaptive_keep)
        top_sbox_idx = np.argsort(-ub_sbox)[:keep_k].tolist()
        surviving_sboxes = set(int(i) for i in top_sbox_idx)
        qbox_pruned = 1.0 - (len(surviving_sboxes) / total_sboxes) if total_sboxes else 0.0

        # Also rescue super-boxes containing rare exact lexical terms (identifiers, numbers, codes)
        q_terms = extract_terms(query)
        doc_count = max(len(self.block_terms), 1)
        rescued_sboxes: set[int] = set()
        for term in q_terms:
            postings = self.term_counts.get(term)
            if postings and len(postings) <= max(16, int(doc_count * 0.08)):
                for bid in postings:
                    if bid not in excluded:
                        rescued_sboxes.add(bid // sbox_size)

        all_scan_sboxes = sorted(surviving_sboxes | rescued_sboxes)
        scanned_sboxes = len(all_scan_sboxes)
        prune_ratio = 1.0 - (scanned_sboxes / total_sboxes) if total_sboxes else 0.0

        # Step 3: Load Level-1 Box envelopes ONLY for surviving/rescued super-boxes
        block_ids, k_lo, k_hi = self.store.load_box_envelopes(all_scan_sboxes)
        candidates: dict[int, float] = {}
        scanned_boxes = int(len(block_ids))
        if scanned_boxes > 0:
            ub_box = np.asarray(qbox_ub_numpy(query_lo, query_hi, k_lo, k_hi), dtype=np.float32).reshape(-1)
            k_mid = (k_lo + k_hi) * np.float32(0.5)
            dots = k_mid @ q_mid
            scores = 0.5 * ub_box + 0.5 * dots
            for i in range(scanned_boxes):
                bid = int(block_ids[i])
                if bid not in excluded:
                    candidates[bid] = float(scores[i])

        # Step 4: Strong BM25 lexical boost (crucial for exact IDs, ports, passwords, Cyrillic terms)
        self._apply_lexical_boost(query, candidates, weight=2.5)
        ranked = sorted(candidates.items(), key=lambda item: (-item[1], item[0]))
        selected = ranked[:top_k]

        if neighbor_radius > 0 and selected:
            for block_id, score in list(selected):
                for offset in range(1, neighbor_radius + 1):
                    decay = 1.0 / (offset + 1.0)
                    for neighbor in (block_id - offset, block_id + offset):
                        if 0 <= neighbor < total_blocks and neighbor not in excluded:
                            candidates[neighbor] = max(
                                candidates.get(neighbor, -math.inf),
                                score * decay if score >= 0 else score / (offset + 1.0),
                            )
            ranked = sorted(candidates.items(), key=lambda item: (-item[1], item[0]))
            selected = ranked[:top_k]

        telemetry: dict[str, int | float] = {
            "total_blocks": total_blocks,
            "total_sboxes": total_sboxes,
            "scanned_sboxes": scanned_sboxes,
            "sbox_prune_ratio": float(max(0.0, prune_ratio)),
            "qbox_only_prune_ratio": float(max(0.0, qbox_pruned)),
            "scanned_boxes": scanned_boxes,
            "search_ms": (time.perf_counter() - started) * 1000.0,
        }
        return selected, telemetry

    def _add_document(self, block_id: int, counts: Counter[str], length: int) -> None:
        old = self.block_terms.get(block_id)
        if old is not None:
            for term in old:
                self.term_counts[term].pop(block_id, None)
                if not self.term_counts[term]:
                    del self.term_counts[term]
        self.block_terms[block_id] = counts
        self._document_lengths[block_id] = max(0, length)
        for term, count in counts.items():
            self.term_counts[term][block_id] = count

    def _apply_lexical_boost(self, query: str, candidates: dict[int, float], weight: float = 2.5) -> None:
        query_counts = Counter(extract_terms(query))
        if not query_counts or not candidates:
            return
        document_count = max(len(self.block_terms), 1)
        average_length = max(
            sum(self._document_lengths.values()) / document_count,
            1.0,
        )
        raw: dict[int, float] = defaultdict(float)
        for term, query_frequency in query_counts.items():
            postings = self.term_counts.get(term)
            if not postings:
                continue
            document_frequency = len(postings)
            inverse_frequency = math.log1p(
                (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            for block_id, frequency in postings.items():
                if block_id not in candidates:
                    continue
                length = self._document_lengths.get(block_id, 0)
                denominator = frequency + 1.2 * (
                    0.25 + 0.75 * length / average_length
                )
                bm25 = inverse_frequency * frequency * 2.2 / denominator
                raw[block_id] += bm25 * min(query_frequency, 2)
        if not raw:
            return
        maximum = max(raw.values())
        if maximum <= 0:
            return
        for block_id, value in raw.items():
            candidates[block_id] += weight * value / maximum

    def _query_box(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        sentences = [part.strip() for part in _SENTENCE_RE.split(query) if part.strip()]
        if not sentences:
            sentences = [query]
        vectors = np.stack([embed_text(sentence, self.dim) for sentence in sentences])
        return np.min(vectors, axis=0), np.max(vectors, axis=0)

    def _load_blocks(self) -> list[Any]:
        for name in ("iter_blocks", "get_blocks", "read_blocks", "blocks"):
            source = getattr(self.store, name, None)
            if callable(source):
                try:
                    result = source()
                except TypeError:
                    continue
                if result is not None:
                    return list(result)
            elif source is not None:
                try:
                    return list(source)
                except TypeError:
                    continue
        return []

    def _load_sboxes(
        self, records: Mapping[int, Any]
    ) -> list[tuple[Any, list[int], np.ndarray, np.ndarray]]:
        for name in ("get_sboxes", "iter_sboxes", "load_sboxes", "super_boxes"):
            source = getattr(self.store, name, None)
            if source is None:
                continue
            try:
                raw_groups = source() if callable(source) else source
                parsed = self._parse_sboxes(raw_groups, records)
                if parsed:
                    return parsed
            except (TypeError, ValueError, AttributeError):
                continue

        grouped: dict[Any, list[int]] = defaultdict(list)
        for block_id, block in records.items():
            group_id = self._value(block, ("sbox_id", "super_box_id", "superblock_id"), block_id)
            grouped[group_id].append(block_id)

        groups: list[tuple[Any, list[int], np.ndarray, np.ndarray]] = []
        for group_id, ids in grouped.items():
            boxes = [self._block_box(records[block_id]) for block_id in ids]
            lows = np.stack([box[0] for box in boxes])
            highs = np.stack([box[1] for box in boxes])
            groups.append((group_id, ids, np.min(lows, axis=0), np.max(highs, axis=0)))
        return groups

    def _parse_sboxes(
        self, raw_groups: Iterable[Any], records: Mapping[int, Any]
    ) -> list[tuple[Any, list[int], np.ndarray, np.ndarray]]:
        result: list[tuple[Any, list[int], np.ndarray, np.ndarray]] = []
        for index, group in enumerate(raw_groups):
            if isinstance(group, Mapping):
                ids_raw = group.get("block_ids", group.get("ids", []))
                low = group.get("lo", group.get("low", group.get("s_lo")))
                high = group.get("hi", group.get("high", group.get("s_hi")))
                group_id = group.get("id", group.get("sbox_id", index))
            else:
                ids_raw = self._value(group, ("block_ids", "ids"), [])
                low = self._value(group, ("lo", "low", "s_lo"), None)
                high = self._value(group, ("hi", "high", "s_hi"), None)
                group_id = self._value(group, ("id", "sbox_id"), index)
            ids = [int(value) for value in ids_raw if int(value) in records]
            if not ids:
                continue
            if low is None or high is None:
                boxes = [self._block_box(records[block_id]) for block_id in ids]
                low = np.min(np.stack([box[0] for box in boxes]), axis=0)
                high = np.max(np.stack([box[1] for box in boxes]), axis=0)
            result.append(
                (group_id, ids, np.asarray(low, dtype=np.float32), np.asarray(high, dtype=np.float32))
            )
        return result

    def _block_box(self, block: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        low = self._value(block, ("lo", "low", "q_lo", "box_lo"), None)
        high = self._value(block, ("hi", "high", "q_hi", "box_hi"), None)
        embedding = self._value(block, ("embedding", "vector", "embedding_vector"), None)
        if low is None or high is None:
            if embedding is None:
                embedding = np.zeros(self.dim, dtype=np.float32)
            vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
            if vector.size != self.dim:
                raise ValueError(f"stored embedding has dimension {vector.size}; expected {self.dim}")
            low = vector
            high = vector
        low_arr = np.asarray(low, dtype=np.float32).reshape(-1)
        high_arr = np.asarray(high, dtype=np.float32).reshape(-1)
        if low_arr.size != self.dim or high_arr.size != self.dim:
            raise ValueError("stored box dimension does not match index dimension")
        midpoint = (low_arr + high_arr) * np.float32(0.5)
        return low_arr, high_arr, midpoint

    @staticmethod
    def _value(item: Any, names: Sequence[str], default: Any = None) -> Any:
        if isinstance(item, Mapping):
            for name in names:
                if name in item:
                    return item[name]
            return default
        for name in names:
            if hasattr(item, name):
                return getattr(item, name)
        return default

    @classmethod
    def _block_id(cls, block: Any) -> int:
        value = cls._value(block, ("block_id", "id", "index"), None)
        if value is None:
            raise ValueError("stored block does not expose a block id")
        return int(value)
