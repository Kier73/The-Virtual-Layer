r"""Durable Content-Addressed On-Disk `PageSpace`, Persistent `StructuralMemory`,
Persistent Range-Index Cache, and Crash-Safe `CasQuantumRegister` (`vl.store`).

Governing durability invariants:
1. Every M1 page ($|b| \le 4096$) is persisted atomically (`tmp -> flush -> fsync -> os.replace`)
   under `<root>/pages/<dg[:2]>/<dg>.vlpage` and re-verified against
   $\nu = H(\texttt{"vl.m1-page.v1"}, \{|b|, \operatorname{SHA256}(b \,\|\, 0^{4096-|b|})\})$ on read.
2. `PersistentStructuralMemory` enforces the E0 admission gate (`FITTED`/`HYPOTHESIS`/`tape` refused)
   both on `admit()` AND on disk replay, compounding certified Grounds monotonically across sessions:
   $$\mathcal{M}_{\text{struct}}^{(k)} \subseteq \mathcal{M}_{\text{struct}}^{(k+1)}, \qquad \mathbf{C}_{k+1}(q) \preceq \mathbf{C}_k(q).$$
3. `PersistentCasRegister` persists the monotonic M4 epoch atomically so stale CAS writes are refused
   even across daemon restarts.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import math
import os
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any

from vl.authority import (
    PAGE_SIZE_BYTES,
    AuthorityRefusedError,
    CasQuantumRegister,
    PageSpace,
    _iter_jsonl_raw_lines,
    advisory_file_lock,
)
from vl.canonical import (
    GENESIS_DIGEST,
    canonical_bytes,
    domain_digest,
    parse_strict_json,
    sha256_hex,
)
from vl.ground import StructuralMemory
from vl.triad import EpistemicAdmissionError, EpistemicStatus

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Crash-safe atomic file write via sibling temp file + flush + fsync + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    # Brief retry loop for transient Windows file-replace contention (antivirus / concurrent readers)
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.005 * (attempt + 1))


def _validate_hex64(value: str, label: str) -> str:
    if type(value) is not str or _HEX64_RE.fullmatch(value) is None:
        raise AuthorityRefusedError(f"Invalid {label}: expected 64-char lowercase hex digest.")
    return value


def _compute_m1_page_digest(data: bytes) -> str:
    padded = data + b"\x00" * (PAGE_SIZE_BYTES - len(data))
    return domain_digest("vl.m1-page.v1", {"len": len(data), "raw_sha256": sha256_hex(padded)})


class DiskPageSpace(PageSpace):
    r"""Crash-safe, content-addressed on-disk M1 4 KiB `PageSpace` drop-in replacement.

    Binary on-disk layout per page (`<root>/pages/<dg[:2]>/<dg>.vlpage`):
    `[4-byte little-endian uint32 payload_len][payload_bytes]`
    with full SHA-256 domain-digest verification on every disk load.
    """

    def __init__(self, root_dir: Path | str, *, max_cache_pages: int = 8192) -> None:
        super().__init__()
        if max_cache_pages < 0:
            raise ValueError("max_cache_pages must be >= 0.")
        self.root_dir = Path(root_dir)
        self.pages_dir = self.root_dir / "pages"
        self.packs_dir = self.root_dir / "packs"
        self.ranges_dir = self.root_dir / "ranges"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.packs_dir.mkdir(parents=True, exist_ok=True)
        self.ranges_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._lock_path = self.root_dir / ".pagespace.lock"
        self._max_cache_pages = int(max_cache_pages)
        self._lru: OrderedDict[str, bytes] = OrderedDict()
        self.disk_writes: int = 0
        self.disk_reads: int = 0
        self.cache_hits: int = 0
        self.pack_writes: int = 0
        self.pack_reads: int = 0

    def _page_path(self, page_digest: str) -> Path:
        dg = _validate_hex64(page_digest, "page_digest")
        return self.pages_dir / dg[:2] / f"{dg}.vlpage"

    def _cache_put(self, dg: str, data: bytes) -> None:
        if self._max_cache_pages <= 0:
            return
        self._lru[dg] = data
        self._lru.move_to_end(dg)
        while len(self._lru) > self._max_cache_pages:
            self._lru.popitem(last=False)

    def clear_memory_cache(self) -> None:
        with self._lock:
            self._lru.clear()

    def has_page(self, page_digest: str) -> bool:
        try:
            p = self._page_path(page_digest)
        except AuthorityRefusedError:
            return False
        with self._lock:
            return page_digest in self._lru or p.is_file()

    def put_page(self, data: bytes) -> str:
        if type(data) is not bytes or len(data) > PAGE_SIZE_BYTES:
            raise AuthorityRefusedError(f"M1 page must be bytes of length <= {PAGE_SIZE_BYTES}.")
        dg = _compute_m1_page_digest(data)
        target = self._page_path(dg)
        with self._lock, advisory_file_lock(self._lock_path):
            if target.is_file():
                # Verify existing page wasn't corrupted or collided
                existing = self._read_and_verify_disk_locked(dg, target)
                if existing != data:
                    raise AuthorityRefusedError("M1 on-disk page collision or tamper detected.")
            else:
                packed = struct.pack("<I", len(data)) + data
                _atomic_write_bytes(target, packed)
                self.disk_writes += 1
            self._cache_put(dg, data)
        return dg

    def _read_and_verify_disk_locked(self, page_digest: str, target: Path) -> bytes:
        if not target.is_file():
            raise AuthorityRefusedError(f"Missing M1 disk page {page_digest!r}.")
        blob = target.read_bytes()
        self.disk_reads += 1
        if len(blob) < 4:
            raise AuthorityRefusedError(f"Truncated M1 disk page {page_digest!r}.")
        (payload_len,) = struct.unpack_from("<I", blob, 0)
        if payload_len > PAGE_SIZE_BYTES or len(blob) != 4 + payload_len:
            raise AuthorityRefusedError(f"Malformed M1 disk page length for {page_digest!r}.")
        raw = blob[4:]
        recheck = _compute_m1_page_digest(raw)
        if recheck != page_digest:
            raise AuthorityRefusedError(f"Corrupted M1 disk page payload detected on read for {page_digest!r}!")
        return raw

    def get_page(self, page_digest: str, *, expected_digest: str | None = None, bypass_cache: bool = False) -> bytes:
        if expected_digest is not None and page_digest != expected_digest:
            raise AuthorityRefusedError("Tampered M1 page digest reference.")
        dg = _validate_hex64(page_digest, "page_digest")
        target = self._page_path(dg)
        with self._lock:
            if not bypass_cache and dg in self._lru:
                raw = self._lru[dg]
                if _compute_m1_page_digest(raw) != dg:
                    self._lru.pop(dg, None)
                    raise AuthorityRefusedError("Corrupted M1 cached page payload detected on read!")
                self._lru.move_to_end(dg)
                self.cache_hits += 1
                return raw
            raw = self._read_and_verify_disk_locked(dg, target)
            self._cache_put(dg, raw)
            return raw

    def put_blob(self, data: bytes) -> tuple[str, tuple[str, ...]]:
        """Chunk an arbitrary byte blob into immutable 4 KiB M1 pages, returning `(sha256, page_digests)`."""
        if type(data) is not bytes:
            raise AuthorityRefusedError("put_blob expects raw bytes.")
        with self._lock, advisory_file_lock(self._lock_path):
            digests = tuple(
                self.put_page(data[off:off + PAGE_SIZE_BYTES])
                for off in range(0, max(1, len(data)), PAGE_SIZE_BYTES)
            ) if data else ()
        return sha256_hex(data), digests

    def get_blob(self, page_digests: Sequence[str], *, expected_sha256: str | None = None) -> bytes:
        raw = b"".join(self.get_page(d) for d in page_digests)
        if expected_sha256 is not None and sha256_hex(raw) != expected_sha256:
            raise AuthorityRefusedError("Reassembled M1 blob SHA-256 mismatch!")
        return raw

    # --- Contiguous Content-Addressed Pack Segments (for Multi-MB Tensor Streams) ---
    # Avoids O(N/4096) individual NTFS/ext4 fsync calls when streaming 100+ MB model checkpoints
    # while preserving exact SHA-256 content addressing + M1 4 KiB Merkle root verification!

    def _pack_path(self, blob_sha256: str) -> Path:
        dg = _validate_hex64(blob_sha256, "blob_sha256")
        return self.packs_dir / dg[:2] / f"{dg}.vlpack"

    def has_pack_blob(self, blob_sha256: str) -> bool:
        try:
            return self._pack_path(blob_sha256).is_file()
        except AuthorityRefusedError:
            return False

    def put_pack_blob(self, data: bytes) -> tuple[str, int]:
        """Atomically persist a contiguous tensor/stream blob as one crash-safe `.vlpack` segment.
        Returns `(blob_sha256, logical_4k_page_count)` with a single fsync + atomic replace.
        """
        if type(data) is not bytes:
            raise AuthorityRefusedError("put_pack_blob expects raw bytes.")
        blob_sha = sha256_hex(data)
        target = self._pack_path(blob_sha)
        n_pages = (len(data) + PAGE_SIZE_BYTES - 1) // PAGE_SIZE_BYTES if data else 0
        with self._lock, advisory_file_lock(self._lock_path):
            if target.is_file():
                existing = target.read_bytes()
                if len(existing) != len(data) or sha256_hex(existing) != blob_sha:
                    raise AuthorityRefusedError(f"M1 on-disk pack collision or tamper detected for {blob_sha!r}.")
            else:
                _atomic_write_bytes(target, data)
                self.pack_writes += 1
        return blob_sha, n_pages

    def get_pack_blob(self, blob_sha256: str, *, expected_len: int | None = None) -> bytes:
        dg = _validate_hex64(blob_sha256, "blob_sha256")
        target = self._pack_path(dg)
        with self._lock:
            if not target.is_file():
                raise AuthorityRefusedError(f"Missing M1 pack blob {dg!r}.")
            raw = target.read_bytes()
            self.pack_reads += 1
        if expected_len is not None and len(raw) != expected_len:
            raise AuthorityRefusedError(f"Pack blob {dg!r} length {len(raw)} != expected {expected_len}.")
        if sha256_hex(raw) != dg:
            raise AuthorityRefusedError(f"Corrupted M1 pack blob detected on read for {dg!r}!")
        return raw

    def corrupt_for_adversarial_test(self, page_digest: str, bad_bytes: bytes) -> None:
        dg = _validate_hex64(page_digest, "page_digest")
        target = self._page_path(dg)
        with self._lock, advisory_file_lock(self._lock_path):
            self._lru.pop(dg, None)
            if target.is_file():
                _atomic_write_bytes(target, struct.pack("<I", len(bad_bytes)) + bad_bytes)

    def list_pages(self) -> tuple[str, ...]:
        found: list[str] = []
        with self._lock:
            if not self.pages_dir.is_dir():
                return ()
            for sub in self.pages_dir.iterdir():
                if not sub.is_dir() or len(sub.name) != 2:
                    continue
                for fp in sub.glob("*.vlpage"):
                    if _HEX64_RE.fullmatch(fp.stem):
                        found.append(fp.stem)
        return tuple(sorted(set(found)))

    def verify_all_pages(self) -> dict[str, Any]:
        """Re-read every `.vlpage` from disk bypassing cache and verify every digest."""
        digests = self.list_pages()
        total_bytes = 0
        for dg in digests:
            raw = self.get_page(dg, bypass_cache=True)
            total_bytes += len(raw)
        return {"pages_verified": len(digests), "status": "PASS", "total_payload_bytes": total_bytes}

    # --- Persistent Range-Index Manifests for HTTP Range Safetensors CAS ---

    def _range_index_path(self, url_digest: str) -> Path:
        ud = _validate_hex64(url_digest, "url_digest")
        return self.ranges_dir / f"{ud}.jsonl"

    def record_range_entry(
        self,
        url_digest: str,
        *,
        lo: int,
        hi: int,
        page_digests: Sequence[str],
        byte_len: int,
        raw_sha256: str,
        total_shard_bytes: int | None = None,
        storage_mode: str = "pages",
    ) -> None:
        path = self._range_index_path(url_digest)
        entry = {
            "byte_len": int(byte_len),
            "hi": int(hi),
            "lo": int(lo),
            "page_digests": list(page_digests),
            "raw_sha256": _validate_hex64(raw_sha256, "raw_sha256"),
            "storage_mode": str(storage_mode),
            "total_shard_bytes": None if total_shard_bytes is None else int(total_shard_bytes),
        }
        entry["entry_digest"] = domain_digest("vl.range-index-entry.v1", entry)
        raw_line = canonical_bytes(entry) + b"\n"
        with self._lock, advisory_file_lock(self._lock_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("ab") as fh:
                fh.write(raw_line)
                fh.flush()
                os.fsync(fh.fileno())

    def load_range_index(self, url_digest: str) -> tuple[dict[tuple[int, int], tuple[tuple[str, ...], int, str, str]], int | None]:
        """Reload verified `(lo, hi) -> (page_digests, byte_len, sha256, storage_mode)` entries across restarts."""
        path = self._range_index_path(url_digest)
        ranges: dict[tuple[int, int], tuple[tuple[str, ...], int, str, str]] = {}
        total_sz: int | None = None
        with self._lock, advisory_file_lock(self._lock_path):
            if not path.is_file():
                return ranges, total_sz
            for raw_line in _iter_jsonl_raw_lines(path.read_bytes()):
                rec = parse_strict_json(raw_line)
                body = {k: v for k, v in rec.items() if k != "entry_digest"}
                if rec.get("entry_digest") != domain_digest("vl.range-index-entry.v1", body):
                    raise AuthorityRefusedError(f"Corrupted range index entry in {path.name}!")
                digs = tuple(str(d) for d in rec["page_digests"])
                mode = str(rec.get("storage_mode", "pages"))
                raw_sha = str(rec["raw_sha256"])
                present = self.has_pack_blob(raw_sha) if mode == "pack" else all(self.has_page(d) for d in digs)
                if present:
                    ranges[(int(rec["lo"]), int(rec["hi"]))] = (digs, int(rec["byte_len"]), raw_sha, mode)
                    if rec.get("total_shard_bytes") is not None:
                        total_sz = int(rec["total_shard_bytes"])
        return ranges, total_sz

    def list_packs(self) -> tuple[str, ...]:
        found: list[str] = []
        with self._lock:
            if not self.packs_dir.is_dir():
                return ()
            for sub in self.packs_dir.iterdir():
                if not sub.is_dir() or len(sub.name) != 2:
                    continue
                for fp in sub.glob("*.vlpack"):
                    if _HEX64_RE.fullmatch(fp.stem):
                        found.append(fp.stem)
        return tuple(sorted(set(found)))

    def verify_all_packs(self) -> dict[str, Any]:
        """Re-read every `.vlpack` segment from disk and verify its SHA-256 digest."""
        packs = self.list_packs()
        total_bytes = 0
        for dg in packs:
            raw = self.get_pack_blob(dg)
            total_bytes += len(raw)
        return {"packs_verified": len(packs), "status": "PASS", "total_pack_bytes": total_bytes}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            pages = self.list_pages()
            packs = self.list_packs()
            total_disk = sum(self._page_path(dg).stat().st_size for dg in pages if self._page_path(dg).is_file())
            total_disk += sum(self._pack_path(dg).stat().st_size for dg in packs if self._pack_path(dg).is_file())
            return {
                "cache_hits": self.cache_hits,
                "cached_pages": len(self._lru),
                "disk_reads": self.disk_reads,
                "disk_writes": self.disk_writes,
                "pack_reads": self.pack_reads,
                "pack_writes": self.pack_writes,
                "packs_on_disk": len(packs),
                "pages_on_disk": len(pages),
                "root_dir": str(self.root_dir),
                "total_disk_bytes": total_disk,
            }


class PersistentStructuralMemory(StructuralMemory):
    r"""Durable, append-only content-addressed `StructuralMemory` compounding certified Grounds across sessions.

    Enforces E0 Admission Gate (`FITTED`/`HYPOTHESIS`/`OBSERVED`/`tape` refused) on BOTH live `admit()`
    AND startup disk replay. Every admitted Ground is also snapshotted into `DiskPageSpace` when supplied.
    """

    def __init__(self, root_dir: Path | str, *, page_space: DiskPageSpace | None = None) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.root_dir / "structural_memory.jsonl"
        self.stats_path = self.root_dir / "memory_stats.json"
        self.page_space = page_space
        self._lock = threading.RLock()
        self._lock_path = self.root_dir / ".memory.lock"
        self._ledger_offset: int = 0
        self._by_signature: dict[str, str] = {}  # signature_key -> record_id
        self._session_count: int = 0
        self._lifetime_hits: int = 0
        self._lifetime_ops_saved: float = 0.0
        self._reload_from_disk()

    def _sync_ledger_locked(self) -> None:
        if not self.ledger_path.is_file():
            if self._ledger_offset > 0:
                self._records.clear()
                self._by_signature.clear()
                self._ledger_offset = 0
            return
        size = self.ledger_path.stat().st_size
        if size == self._ledger_offset:
            return
        if size < self._ledger_offset:
            self._records.clear()
            self._by_signature.clear()
            self._ledger_offset = 0
        with self.ledger_path.open("rb") as fh:
            fh.seek(self._ledger_offset)
            chunk = fh.read()
            new_end = fh.tell()
        parsed_records: list[tuple[str, dict[str, Any], str | None]] = []
        for raw_line in _iter_jsonl_raw_lines(chunk):
            rec = parse_strict_json(raw_line)
            status = EpistemicStatus(str(rec["status"]))
            status.require_certified("PersistentStructuralMemory replay")
            law_family = str(rec["law_family"])
            if law_family in ("tape", "fitted", "raw_tape"):
                raise EpistemicAdmissionError(
                    f"Refused uncertified family {law_family!r} during disk replay."
                )
            record_id = str(rec["record_id"])
            spec = dict(rec["spec"])
            expected_dg = domain_digest(
                "vl.structural-memory.v1",
                {"law_family": law_family, "record_id": record_id, "spec": spec, "status": status.value},
            )
            if rec.get("digest") != expected_dg:
                raise AuthorityRefusedError(
                    f"Tampered StructuralMemory ledger entry for record_id={record_id!r}!"
                )
            sig = rec.get("signature_key")
            parsed_records.append(
                (
                    record_id,
                    {
                        "digest": expected_dg,
                        "law_family": law_family,
                        "page_digests": list(rec.get("page_digests", [])),
                        "signature_key": sig,
                        "spec": spec,
                        "status": status.value,
                    },
                    sig if isinstance(sig, str) and sig else None,
                )
            )
        for record_id, entry, sig_str in parsed_records:
            prev = self._records.get(record_id)
            if prev is not None:
                old_sig = prev.get("signature_key")
                if isinstance(old_sig, str) and old_sig != sig_str and self._by_signature.get(old_sig) == record_id:
                    del self._by_signature[old_sig]
            self._records[record_id] = entry
            if sig_str is not None:
                self._by_signature[sig_str] = record_id
        self._ledger_offset = new_end

    def _sync_stats_from_disk_locked(self) -> bool:
        if not self.stats_path.is_file():
            return False
        st = parse_strict_json(self.stats_path.read_bytes())
        self._session_count = max(self._session_count, int(st.get("session_count", 0)))
        self._lifetime_hits = max(self._lifetime_hits, int(st.get("lifetime_hits", 0)))
        self._lifetime_ops_saved = max(self._lifetime_ops_saved, float(st.get("lifetime_ops_saved", 0.0)))
        return True

    def _reload_from_disk(self) -> None:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_ledger_locked()
            if self.stats_path.is_file():
                st = parse_strict_json(self.stats_path.read_bytes())
                self._session_count = int(st.get("session_count", 0)) + 1
                self._lifetime_hits = int(st.get("lifetime_hits", 0))
                self._lifetime_ops_saved = float(st.get("lifetime_ops_saved", 0.0))
            else:
                self._session_count = 1
            self._persist_stats_locked()

    def _persist_stats_locked(self) -> None:
        doc = {
            "grounds_admitted": len(self._records),
            "lifetime_hits": self._lifetime_hits,
            "lifetime_ops_saved": float(self._lifetime_ops_saved),
            "session_count": self._session_count,
        }
        _atomic_write_bytes(self.stats_path, canonical_bytes(doc) + b"\n")

    def admit(
        self,
        record_id: str,
        *,
        law_family: str,
        status: EpistemicStatus,
        spec: Mapping[str, Any],
        signature_key: str | None = None,
    ) -> str:
        if type(record_id) is not str or not record_id.strip():
            raise ValueError("record_id must be a non-empty string.")
        status.require_certified("StructuralMemory E0 admission")
        if law_family in ("tape", "fitted", "raw_tape"):
            raise EpistemicAdmissionError(
                f"StructuralMemory refuses uncertified fallback family {law_family!r}."
            )
        spec_copy = dict(spec)
        dg = domain_digest(
            "vl.structural-memory.v1",
            {"law_family": law_family, "record_id": record_id, "spec": spec_copy, "status": status.value},
        )
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_ledger_locked()
            prev_rec = self._records.get(record_id)
            if (
                prev_rec is not None
                and prev_rec.get("digest") == dg
                and prev_rec.get("signature_key") == signature_key
            ):
                if signature_key:
                    self._by_signature[signature_key] = record_id
                return dg

            page_digests: list[str] = []
            if self.page_space is not None:
                raw_entry = canonical_bytes(
                    {
                        "digest": dg,
                        "law_family": law_family,
                        "record_id": record_id,
                        "spec": spec_copy,
                        "status": status.value,
                    }
                )
                _, p_digs = self.page_space.put_blob(raw_entry)
                page_digests = list(p_digs)

            full_rec = {
                "digest": dg,
                "law_family": law_family,
                "page_digests": page_digests,
                "record_id": record_id,
                "signature_key": signature_key,
                "spec": spec_copy,
                "status": status.value,
            }
            raw_line = canonical_bytes(full_rec) + b"\n"
            with self.ledger_path.open("ab") as fh:
                fh.write(raw_line)
                fh.flush()
                os.fsync(fh.fileno())
                self._ledger_offset = os.fstat(fh.fileno()).st_size

            if prev_rec is not None:
                old_sig = prev_rec.get("signature_key")
                if isinstance(old_sig, str) and old_sig != signature_key and self._by_signature.get(old_sig) == record_id:
                    del self._by_signature[old_sig]
            self._records[record_id] = {
                "digest": dg,
                "law_family": law_family,
                "page_digests": page_digests,
                "signature_key": signature_key,
                "spec": spec_copy,
                "status": status.value,
            }
            if signature_key:
                self._by_signature[signature_key] = record_id

            self._sync_stats_from_disk_locked()
            self._persist_stats_locked()
            return dg

    def get(self, record_id: str) -> dict[str, Any]:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_ledger_locked()
            return super().get(record_id)

    def __len__(self) -> int:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_ledger_locked()
            return len(self._records)

    def find_by_signature(self, signature_key: str) -> tuple[str, dict[str, Any]] | None:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_ledger_locked()
            rid = self._by_signature.get(signature_key)
            if rid is None or rid not in self._records:
                return None
            return rid, dict(self._records[rid])

    def record_cache_hit(self, *, ops_saved: float = 0.0) -> None:
        ops_val = float(ops_saved)
        if not math.isfinite(ops_val) or ops_val < 0.0:
            raise ValueError(f"ops_saved must be finite and >= 0, got {ops_saved!r}.")
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_ledger_locked()
            self._sync_stats_from_disk_locked()
            self._lifetime_hits += 1
            if ops_val > 0.0:
                self._lifetime_ops_saved += ops_val
            self._persist_stats_locked()

    def list_records(self) -> list[dict[str, Any]]:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_ledger_locked()
            return [
                {"record_id": rid, **dict(rec)}
                for rid, rec in sorted(self._records.items())
            ]

    def stats(self) -> dict[str, Any]:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_ledger_locked()
            self._sync_stats_from_disk_locked()
            return {
                "grounds_admitted": len(self._records),
                "lifetime_hits": self._lifetime_hits,
                "lifetime_ops_saved": round(self._lifetime_ops_saved, 3),
                "session_count": self._session_count,
            }


class PersistentCasRegister(CasQuantumRegister):
    """Crash-safe on-disk M4 Compare-And-Swap monotonically advancing epoch state register."""

    def __init__(self, state_path: Path | str, initial_state_digest: str = GENESIS_DIGEST) -> None:
        super().__init__(initial_state_digest=initial_state_digest)
        self.state_path = Path(state_path)
        self._lock = threading.RLock()
        self._lock_path = self.state_path.with_name(f".{self.state_path.name}.lock")
        self._last_raw: bytes | None = None
        with self._lock, advisory_file_lock(self._lock_path):
            if self.state_path.is_file():
                self._sync_from_disk_locked()
            else:
                self._persist_locked()

    def _sync_from_disk_locked(self) -> None:
        if not self.state_path.is_file():
            return
        raw = self.state_path.read_bytes()
        if raw == self._last_raw:
            return
        doc = parse_strict_json(raw)
        expected_dg = domain_digest(
            "vl.cas-register.v1",
            {"epoch": int(doc["epoch"]), "state_digest": str(doc["state_digest"])},
        )
        if doc.get("record_digest") != expected_dg:
            raise AuthorityRefusedError("Corrupted PersistentCasRegister file on disk!")
        self._epoch = int(doc["epoch"])
        self._state_digest = str(doc["state_digest"])
        self._last_raw = raw

    def _persist_locked(self) -> None:
        body = {"epoch": self._epoch, "state_digest": self._state_digest}
        rec = {**body, "record_digest": domain_digest("vl.cas-register.v1", body)}
        payload = canonical_bytes(rec) + b"\n"
        _atomic_write_bytes(self.state_path, payload)
        self._last_raw = payload

    @property
    def epoch(self) -> int:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()
            return self._epoch

    @property
    def state_digest(self) -> str:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()
            return self._state_digest

    def cas_advance(self, *, expected_epoch: int, expected_state_digest: str, new_state_digest: str) -> int:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()
            nxt = super().cas_advance(
                expected_epoch=expected_epoch,
                expected_state_digest=expected_state_digest,
                new_state_digest=new_state_digest,
            )
            self._persist_locked()
            return nxt

    def snapshot(self) -> dict[str, Any]:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()
            return {"epoch": self._epoch, "state_digest": self._state_digest}
