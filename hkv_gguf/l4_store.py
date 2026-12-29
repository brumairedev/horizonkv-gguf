from __future__ import annotations

import json
import os
import struct
import threading
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


_BLOCK_HEADER = struct.Struct("<II")
_BOX_PREFIX = struct.Struct("<IQIIIIII")
_FLOAT16_VECTOR_BYTES = 128 * np.dtype(np.float16).itemsize
_BOX_RECORD_BYTES = _BOX_PREFIX.size + 2 * _FLOAT16_VECTOR_BYTES
_SBOX_RECORD_BYTES = 2 * _FLOAT16_VECTOR_BYTES


def _binary_flag() -> int:
    """Return the Windows binary-mode flag when available."""
    return getattr(os, "O_BINARY", 0)


def _pread(path: str | os.PathLike[str], offset: int, length: int) -> bytes:
    """Read bytes at an offset through a fresh binary file handle."""
    if offset < 0 or length < 0:
        raise ValueError("offset and length must be non-negative")
    fd = os.open(os.fspath(path), os.O_RDONLY | _binary_flag())
    try:
        os.lseek(fd, offset, os.SEEK_SET)
        chunks: list[bytes] = []
        remaining = length
        while remaining:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _pwrite(path: str | os.PathLike[str], offset: int, data: bytes) -> None:
    """Write bytes at an offset through a fresh binary file handle."""
    if offset < 0:
        raise ValueError("offset must be non-negative")
    fd = os.open(
        os.fspath(path),
        os.O_WRONLY | os.O_CREAT | _binary_flag(),
        0o666,
    )
    try:
        os.lseek(fd, offset, os.SEEK_SET)
        view = memoryview(data)
        written = 0
        while written < len(view):
            count = os.write(fd, view[written:])
            if count <= 0:
                raise OSError("short write")
            written += count
    finally:
        os.close(fd)


def _utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _rounded_envelopes(key_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Create float16 bounds strictly below and above each finite input."""
    values = np.asarray(key_vec, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        lo = values.astype(np.float16)
        hi = values.astype(np.float16)

    lo = np.where(lo.astype(np.float32) >= values, np.nextafter(lo, np.float16(-np.inf)), lo)
    hi = np.where(hi.astype(np.float32) <= values, np.nextafter(hi, np.float16(np.inf)), hi)
    return lo.astype(np.float16), hi.astype(np.float16)


class L4BlockStore:
    """Persistent append-only compressed block store with float16 envelopes."""

    def __init__(self, session_dir: str, dim: int = 128, sbox_size: int = 8) -> None:
        if dim != 128:
            raise ValueError("the on-disk box format requires dim=128")
        if sbox_size != 8:
            raise ValueError("the on-disk super-box format requires sbox_size=8")

        self.session_dir = Path(session_dir)
        self.dim = dim
        self.sbox_size = sbox_size
        self.blocks_path = self.session_dir / "blocks.hkv.blk"
        self.boxes_path = self.session_dir / "boxes.hkv.box"
        self.sboxes_path = self.session_dir / "sboxes.hkv.sbox"
        self.manifest_path = self.session_dir / "manifest.json"
        self._lock = threading.RLock()
        self._closed = False

        self.session_dir.mkdir(parents=True, exist_ok=True)
        for path in (self.blocks_path, self.boxes_path, self.sboxes_path):
            fd = os.open(
                str(path),
                os.O_CREAT | os.O_APPEND | os.O_WRONLY | _binary_flag(),
                0o666,
            )
            os.close(fd)

        manifest = self._read_manifest()
        self.session_id = str(manifest.get("session_id") or self.session_dir.name)
        self.created_at = str(manifest.get("created_at") or _utc_now())
        self.updated_at = str(manifest.get("updated_at") or self.created_at)
        self.metadata: list[dict[str, Any]] = list(manifest.get("metadata", []))
        self._records: list[tuple[int, int, int, int, int, int, int, int]] = []

        box_size = self.boxes_path.stat().st_size
        if box_size % _BOX_RECORD_BYTES:
            raise ValueError("boxes file has a truncated record")
        for index in range(box_size // _BOX_RECORD_BYTES):
            raw = _pread(self.boxes_path, index * _BOX_RECORD_BYTES, _BOX_PREFIX.size)
            if len(raw) != _BOX_PREFIX.size:
                raise OSError("unable to read box record")
            self._records.append(_BOX_PREFIX.unpack(raw))

        if len(self.metadata) < len(self._records):
            self.metadata.extend(
                {
                    "role": "user",
                    "preview": "",
                    "token_count": record[4],
                    "turn_idx": record[5],
                    "offset": record[1],
                    "comp_len": record[2],
                    "raw_len": record[3],
                    "crc32": record[6],
                }
                for record in self._records[len(self.metadata) :]
            )
        self.metadata = self.metadata[: len(self._records)]
        self.flush()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("store is closed")

    def _read_manifest(self) -> dict[str, Any]:
        try:
            with self.manifest_path.open("r", encoding="utf-8") as stream:
                value = json.load(stream)
            return value if isinstance(value, dict) else {}
        except FileNotFoundError:
            return {}
        except (json.JSONDecodeError, OSError):
            return {}

    def _box_envelope(self, block_id: int) -> tuple[np.ndarray, np.ndarray]:
        offset = block_id * _BOX_RECORD_BYTES + _BOX_PREFIX.size
        raw = _pread(self.boxes_path, offset, 2 * _FLOAT16_VECTOR_BYTES)
        if len(raw) != 2 * _FLOAT16_VECTOR_BYTES:
            raise OSError(f"missing envelope for block {block_id}")
        values = np.frombuffer(raw, dtype=np.float16)
        return values[: self.dim].copy(), values[self.dim :].copy()

    def _write_sbox(self, sbox_index: int) -> None:
        first = sbox_index * self.sbox_size
        last = min(first + self.sbox_size, len(self._records))
        if first >= last:
            return
        lows: list[np.ndarray] = []
        highs: list[np.ndarray] = []
        for block_id in range(first, last):
            lo, hi = self._box_envelope(block_id)
            lows.append(lo)
            highs.append(hi)
        s_lo = np.min(np.stack(lows), axis=0).astype(np.float16)
        s_hi = np.max(np.stack(highs), axis=0).astype(np.float16)
        payload = s_lo.tobytes() + s_hi.tobytes()
        _pwrite(self.sboxes_path, sbox_index * _SBOX_RECORD_BYTES, payload)

    def append_block(
        self,
        text: str,
        key_vec: np.ndarray,
        token_count: int,
        turn_idx: int = 0,
        role: str = "user",
    ) -> int:
        """Compress and persist one UTF-8 text block and its vector envelope."""
        self._ensure_open()
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        vector = np.asarray(key_vec)
        if vector.shape != (self.dim,):
            raise ValueError(f"key_vec must have shape ({self.dim},)")
        if vector.dtype != np.float32:
            raise TypeError("key_vec must have dtype float32")
        if not np.isfinite(vector).all():
            raise ValueError("key_vec must contain only finite values")
        if token_count < 0 or turn_idx < 0:
            raise ValueError("token_count and turn_idx must be non-negative")
        if not isinstance(role, str):
            raise TypeError("role must be a string")

        payload = text.encode("utf-8")
        compressed = zlib.compress(payload, level=3)
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        k_lo, k_hi = _rounded_envelopes(vector)

        with self._lock:
            self._ensure_open()
            block_id = len(self._records)
            offset = self.blocks_path.stat().st_size
            _pwrite(
                self.blocks_path,
                offset,
                _BLOCK_HEADER.pack(len(payload), crc) + compressed,
            )
            prefix = _BOX_PREFIX.pack(
                block_id,
                offset,
                len(compressed),
                len(payload),
                token_count,
                turn_idx,
                crc,
                0,
            )
            _pwrite(
                self.boxes_path,
                block_id * _BOX_RECORD_BYTES,
                prefix + k_lo.tobytes() + k_hi.tobytes(),
            )
            self._records.append(
                (block_id, offset, len(compressed), len(payload), token_count, turn_idx, crc, 0)
            )
            self.metadata.append(
                {
                    "role": role,
                    "preview": text[:120],
                    "token_count": token_count,
                    "turn_idx": turn_idx,
                    "offset": offset,
                    "comp_len": len(compressed),
                    "raw_len": len(payload),
                    "crc32": crc,
                }
            )
            self._write_sbox(block_id // self.sbox_size)
            self.flush()
            return block_id

    def read_block_text(self, block_id: int) -> str:
        """Read one block, validating its header and CRC."""
        self._ensure_open()
        if block_id < 0 or block_id >= len(self._records):
            raise IndexError("block_id out of range")
        record = self._records[block_id]
        _, offset, comp_len, raw_len, _, _, expected_crc, _ = record
        raw = _pread(self.blocks_path, offset, _BLOCK_HEADER.size + comp_len)
        if len(raw) != _BLOCK_HEADER.size + comp_len:
            raise OSError("truncated block payload")
        header_raw = raw[: _BLOCK_HEADER.size]
        header_len, header_crc = _BLOCK_HEADER.unpack(header_raw)
        if header_len != raw_len or header_crc != expected_crc:
            raise ValueError("block header does not match box record")
        payload = zlib.decompress(raw[_BLOCK_HEADER.size :])
        if len(payload) != raw_len or zlib.crc32(payload) & 0xFFFFFFFF != expected_crc:
            raise ValueError("block CRC or length mismatch")
        return payload.decode("utf-8")

    def read_blocks_text(self, block_ids: list[int]) -> dict[int, str]:
        """Read several blocks into a mapping keyed by block ID."""
        return {block_id: self.read_block_text(block_id) for block_id in block_ids}

    def load_sbox_envelopes(self) -> tuple[np.ndarray, np.ndarray]:
        """Load all super-box envelopes as float32 arrays."""
        self._ensure_open()
        count = (len(self._records) + self.sbox_size - 1) // self.sbox_size
        if self.sboxes_path.stat().st_size < count * _SBOX_RECORD_BYTES:
            for index in range(count):
                self._write_sbox(index)
        raw = _pread(self.sboxes_path, 0, count * _SBOX_RECORD_BYTES)
        if len(raw) != count * _SBOX_RECORD_BYTES:
            raise OSError("truncated super-box file")
        values = np.frombuffer(raw, dtype=np.float16).reshape(count, 2, self.dim)
        return values[:, 0, :].astype(np.float32), values[:, 1, :].astype(np.float32)

    def load_box_envelopes(
        self, sbox_indices: list[int] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load block IDs and envelopes, optionally for selected super-boxes."""
        self._ensure_open()
        if sbox_indices is None:
            block_ids = list(range(len(self._records)))
        else:
            block_ids = []
            for index in sbox_indices:
                if index < 0:
                    raise IndexError("sbox index must be non-negative")
                start = index * self.sbox_size
                if start >= len(self._records):
                    raise IndexError("sbox index out of range")
                block_ids.extend(range(start, min(start + self.sbox_size, len(self._records))))
        ids = np.asarray(block_ids, dtype=np.int64)
        lows = np.empty((len(block_ids), self.dim), dtype=np.float32)
        highs = np.empty_like(lows)
        for row, block_id in enumerate(block_ids):
            lo, hi = self._box_envelope(block_id)
            lows[row] = lo.astype(np.float32)
            highs[row] = hi.astype(np.float32)
        return ids, lows, highs

    def get_meta(self, block_id: int) -> dict[str, Any]:
        """Return a copy of a block's lightweight metadata."""
        self._ensure_open()
        if block_id < 0 or block_id >= len(self.metadata):
            raise IndexError("block_id out of range")
        return dict(self.metadata[block_id])

    def flush(self) -> None:
        """Atomically persist the session manifest."""
        self._ensure_open()
        with self._lock:
            total_raw = sum(record[3] for record in self._records)
            total_tokens = sum(record[4] for record in self._records)
            total_disk = sum(
                path.stat().st_size
                for path in (self.blocks_path, self.boxes_path, self.sboxes_path)
            )
            now = _utc_now()
            manifest = {
                "session_id": self.session_id,
                "created_at": self.created_at,
                "updated_at": now,
                "dim": self.dim,
                "sbox_size": self.sbox_size,
                "block_count": len(self._records),
                "total_tokens": total_tokens,
                "total_raw_bytes": total_raw,
                "total_disk_bytes": total_disk,
                "metadata": self.metadata,
            }
            temp_path = self.manifest_path.with_name(self.manifest_path.name + ".tmp")
            data = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            fd = os.open(
                str(temp_path),
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _binary_flag(),
                0o666,
            )
            try:
                view = memoryview(data)
                written = 0
                while written < len(view):
                    count = os.write(fd, view[written:])
                    if count <= 0:
                        raise OSError("short manifest write")
                    written += count
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(temp_path, self.manifest_path)
            self.updated_at = now

    def stats(self) -> dict[str, int | float]:
        """Return aggregate block, token, and storage statistics."""
        self._ensure_open()
        raw_bytes = sum(record[3] for record in self._records)
        disk_bytes = sum(
            path.stat().st_size
            for path in (self.blocks_path, self.boxes_path, self.sboxes_path)
        )
        return {
            "block_count": len(self._records),
            "sbox_count": (len(self._records) + self.sbox_size - 1) // self.sbox_size,
            "total_tokens": sum(record[4] for record in self._records),
            "disk_bytes": disk_bytes,
            "raw_bytes": raw_bytes,
            "compression_ratio": raw_bytes / disk_bytes if disk_bytes else 0.0,
        }

    def close(self) -> None:
        """Flush the manifest and mark this store closed."""
        if not self._closed:
            self.flush()
            self._closed = True

    @classmethod
    def list_sessions(cls, root_dir: str) -> list[dict[str, Any]]:
        """List session manifests directly inside a root directory."""
        root = Path(root_dir)
        if not root.exists():
            return []
        sessions: list[dict[str, Any]] = []
        for manifest_path in root.glob("*/manifest.json"):
            try:
                with manifest_path.open("r", encoding="utf-8") as stream:
                    manifest = json.load(stream)
                if isinstance(manifest, dict):
                    manifest["session_dir"] = str(manifest_path.parent)
                    sessions.append(manifest)
            except (OSError, json.JSONDecodeError):
                continue
        return sessions

    @classmethod
    def delete_session(cls, session_dir: str) -> bool:
        """Delete a session directory and all its contents."""
        path = Path(session_dir)
        if not path.exists():
            return False
        if not path.is_dir():
            raise NotADirectoryError(str(path))
        for child in path.iterdir():
            if child.is_dir():
                cls.delete_session(str(child))
            else:
                child.unlink()
        path.rmdir()
        return True
