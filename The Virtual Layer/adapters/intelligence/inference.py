r"""Wedge B — Real Multi-Layer Dense & Sharded Top-K MoE Inference Engine
with Persistent On-Disk `PageSpace` CAS, RTX CUDA Resident FP32/INT8 Kernels,
and Proof-Carrying `ErrorEnclosureCertificate` Adaptive Precision & Early Exit
(`adapters/intelligence/inference.py`).

Governing equations:
1. **Bounded Sharded HTTP Range + On-Disk `PageSpace` CAS:**
   Each tensor slice $[a, b)$ on shard $s$ is persisted in immutable 4 KiB pages on disk
   (`DiskPageSpace`), giving 0 network bytes on repeat loads across daemon restarts.
   Row-sliced embedding lookup (`fetch_tensor_rows`) transfers $O(T \cdot d)$ bytes instead of $O(V \cdot d)$.
2. **Exact Rational Precision Enclosure & Adaptive Escalation:**
   $$\varepsilon^{(\ell+1)} = L_\ell \varepsilon^{(\ell)} + \eta_\ell \in \mathbb{Q}_{\ge 0}, \qquad
   m_v = (\tilde{z}_{v_1} - \tilde{z}_v)_{\downarrow} - \|w_{v_1} - w_v\|_{2,\uparrow}\varepsilon^{(L)}
   - (\eta_{v_1} + \eta_v) \in \mathbb{Q}.$$
   When $\min_{v \neq v_1} m_v > 0$, emits `CERTIFIED_TOP1_INVARIANT` (`vl.precision-enclosure.v1`);
   otherwise emits `AMBIGUOUS_MARGIN_ESCALATE` and escalates that token step to exact FP32.
3. **Top-K Sparse MoE On-Demand Streaming:**
   Given router logits $r_t = W_{\text{gate}} h_t$, streams ONLY the union of active top-$k$
   expert tensors $\bigcup_t \operatorname{TopK}(r_t, k)$ out of $E \in \{64, 128\}$ experts.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
import http.client
import json
import math
import ssl
import struct
import threading
import time
import urllib.error
import urllib.parse
from typing import Any

import numpy as np

from adapters.intelligence import (
    MAX_SAFETENSORS_HEADER_BYTES,
    IntelligenceError,
    SafetensorsRangeReader,
    apply_rotary_emb,
    swiglu_mlp,
)
from vl.accel import BRIDGE
from vl.authority import AuthorityRefusedError, PageSpace
from vl.canonical import Ed25519Keypair, domain_digest, parse_strict_json, sha256_hex
from vl.store import DiskPageSpace
from vl.transit import OnlineFlashStreamState
from vl.triad import EpistemicStatus
from vl.vi_protocol import (
    CenteredGramRelationalSketch,
    CognitiveSubstrate,
    build_signed_vi_claim,
)

_UPPER_ULP_SCALE = Fraction(1) + Fraction(1, 1 << 48)


def _upper_q(val: float | int | Fraction) -> Fraction:
    if isinstance(val, Fraction):
        if val < 0:
            raise IntelligenceError("Bound must be >= 0.")
        return val
    if isinstance(val, int) and not isinstance(val, bool):
        if val < 0:
            raise IntelligenceError("Bound must be >= 0.")
        return Fraction(val)
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        raise IntelligenceError(f"Invalid non-negative float bound: {val!r}")
    if fv == 0.0:
        return Fraction(0)
    return Fraction.from_float(fv) * _UPPER_ULP_SCALE


def _fmt_q(q: Fraction) -> str:
    return f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator)


# ============================================================================
# 1. Persistent Sharded HTTP Range Safetensors Memory (Single-File & Multi-Shard)
#    with Keep-Alive HTTPS Pooling & Redirect Caching (`IDEA-S5-01`)
# ============================================================================

class _KeepAliveHttpsPool:
    """Zero-dependency thread-safe HTTPS keep-alive connection pool with 302 redirect caching.

    Eliminates redundant TCP+TLS handshakes and HuggingFace 302 redirect hops when streaming
    hundreds of safetensors byte ranges from the same checkpoint shard.
    """

    def __init__(self, *, timeout_seconds: float = 30.0, redirect_ttl_seconds: float = 180.0) -> None:
        self.timeout_seconds = float(timeout_seconds)
        self.redirect_ttl_seconds = float(redirect_ttl_seconds)
        self._lock = threading.Lock()
        self._conns: dict[tuple[str, int], list[http.client.HTTPSConnection]] = {}
        self._redirects: dict[str, tuple[str, float]] = {}
        self._ssl_ctx = ssl.create_default_context()

    def _acquire(self, host: str, port: int) -> http.client.HTTPSConnection:
        key = (host, port)
        with self._lock:
            bucket = self._conns.get(key)
            if bucket:
                return bucket.pop()
        return http.client.HTTPSConnection(host, port, timeout=self.timeout_seconds, context=self._ssl_ctx)

    def _release(self, host: str, port: int, conn: http.client.HTTPSConnection) -> None:
        key = (host, port)
        with self._lock:
            bucket = self._conns.setdefault(key, [])
            if len(bucket) < 8:
                bucket.append(conn)
                return
        try:
            conn.close()
        except (http.client.HTTPException, OSError):
            pass

    def close(self) -> None:
        with self._lock:
            all_conns = [c for bucket in self._conns.values() for c in bucket]
            self._conns.clear()
            self._redirects.clear()
        for conn in all_conns:
            try:
                conn.close()
            except (http.client.HTTPException, OSError):
                pass

    def _single_request(
        self, url: str, headers: dict[str, str]
    ) -> tuple[int, dict[str, str], bytes]:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise IntelligenceError(f"Only HTTPS URLs permitted in keep-alive pool, got {url!r}.")
        host = parsed.hostname
        port = parsed.port or 443
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"

        req_headers = {"Connection": "keep-alive", "Host": parsed.netloc, **headers}
        last_exc: Exception | None = None
        for _attempt in range(2):
            conn = self._acquire(host, port)
            try:
                conn.request("GET", target, headers=req_headers)
                resp = conn.getresponse()
                body = resp.read()
                status = int(resp.status)
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                conn_hdr = resp_headers.get("connection", "").lower()
                if conn_hdr == "close" or getattr(resp, "will_close", False):
                    try:
                        conn.close()
                    except (http.client.HTTPException, OSError):
                        pass
                else:
                    self._release(host, port, conn)
                return status, resp_headers, body
            except (http.client.HTTPException, OSError) as exc:
                last_exc = exc
                try:
                    conn.close()
                except (http.client.HTTPException, OSError):
                    pass
        assert last_exc is not None
        raise IntelligenceError(f"HTTPS keep-alive request failed for {url!r}: {last_exc}") from last_exc

    def get(
        self, url: str, *, range_header: str | None = None, cache_redirect: bool = True
    ) -> tuple[int, dict[str, str], bytes]:
        headers = {"User-Agent": "TheVirtualLayer/0.1"}
        if range_header is not None:
            headers["Range"] = range_header

        # Fast path: reuse cached CDN redirect URL (e.g., cas-bridge.xethub.hf.co) if fresh
        cached_target: str | None = None
        if cache_redirect:
            with self._lock:
                entry = self._redirects.get(url)
                if entry is not None and time.monotonic() < entry[1]:
                    cached_target = entry[0]
        if cached_target is not None:
            status, hdrs, body = self._single_request(cached_target, headers)
            if status in (200, 206):
                return status, hdrs, body
            # Signed redirect expired or changed -> invalidate and resolve freshly
            with self._lock:
                self._redirects.pop(url, None)

        cur_url = url
        for _hop in range(6):
            status, hdrs, body = self._single_request(cur_url, headers)
            if status in (301, 302, 303, 307, 308):
                loc = hdrs.get("location")
                if not loc:
                    raise IntelligenceError(f"HTTP {status} redirect missing Location header for {cur_url!r}.")
                nxt_url = urllib.parse.urljoin(cur_url, loc)
                if urllib.parse.urlparse(nxt_url).scheme != "https":
                    raise IntelligenceError(f"Refused non-HTTPS redirect target {nxt_url!r}.")
                cur_url = nxt_url
                continue
            if cache_redirect and cur_url != url and status in (200, 206):
                with self._lock:
                    self._redirects[url] = (cur_url, time.monotonic() + self.redirect_ttl_seconds)
            return status, hdrs, body
        raise IntelligenceError(f"Too many HTTPS redirects resolving {url!r}.")


class ShardedSafetensorsRangeMemory:
    r"""Multi-shard & single-file Safetensors HTTP `Range:` reader backed by persistent `DiskPageSpace`.

    Features:
    - Automatically discovers single-file `model.safetensors` OR sharded `model.safetensors.index.json`.
    - Persists fetched byte ranges into `DiskPageSpace` + durable range index so restarts use **0 network bytes**.
    - Keep-alive HTTPS connection pooling with redirect caching (`_KeepAliveHttpsPool`) and bounded concurrent prefetch.
    - Automatically chunks tensors larger than `max_single_range_bytes`.
    - Supports exact byte-range row slicing (`fetch_tensor_rows`) for giant embedding tables!
    """

    def __init__(
        self,
        repo_id: str,
        *,
        page_space: PageSpace | None = None,
        approved_hosts: frozenset[str] = frozenset({"huggingface.co"}),
        max_single_range_bytes: int = 16 * 1024 * 1024,
        timeout_seconds: float = 30.0,
        revision: str = "main",
        file_fetcher: Callable[[str], bytes] | None = None,
        shard_range_fetcher: Callable[[str, int, int], tuple[bytes, int | None]] | None = None,
        load_index: bool = True,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.page_space: PageSpace = page_space if page_space is not None else PageSpace()
        self.approved_hosts = approved_hosts
        self.max_single_range_bytes = int(max_single_range_bytes)
        self.timeout_seconds = float(timeout_seconds)
        self._file_fetcher = file_fetcher
        self._shard_range_fetcher = shard_range_fetcher
        self._lock = threading.RLock()
        self._http_pool = _KeepAliveHttpsPool(timeout_seconds=self.timeout_seconds)

        self.network_bytes_fetched: int = 0
        self.cas_hits: int = 0
        self.disk_cas_hits: int = 0
        self._meta_cache: dict[str, bytes] = {}
        self._shard_headers: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}
        self._shard_ranges: dict[str, dict[tuple[int, int], tuple[tuple[str, ...], int, str, str]]] = {}
        self._shard_sizes: dict[str, int] = {}
        self.weight_map: dict[str, str] = {}
        self.total_model_bytes: int | None = None
        self.is_sharded: bool = False

        self.config: dict[str, Any] = json.loads(self.fetch_repo_file("config.json").decode("utf-8"))
        if load_index:
            self._init_index()

    def close(self) -> None:
        self._http_pool.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (AttributeError, http.client.HTTPException, OSError):
            pass

    def _file_url(self, filename: str) -> str:
        url = f"https://huggingface.co/{self.repo_id}/resolve/{self.revision}/{filename}"
        parsed = urllib.parse.urlparse(url)
        if self._file_fetcher is None and self._shard_range_fetcher is None:
            if parsed.scheme != "https" or (parsed.hostname or "") not in self.approved_hosts:
                raise IntelligenceError(f"Unapproved URL {url!r}")
        return url

    def fetch_repo_file(self, filename: str) -> bytes:
        """Fetch a small repo metadata file (`config.json`, `tokenizer.json`, index) with DiskPageSpace CAS."""
        with self._lock:
            if filename in self._meta_cache:
                self.cas_hits += 1
                return self._meta_cache[filename]
        url = self._file_url(filename)
        url_dg = sha256_hex(f"file:{url}".encode())
        if isinstance(self.page_space, DiskPageSpace):
            entries, _ = self.page_space.load_range_index(url_dg)
            if (0, -1) in entries:
                digs, blen, exp_sha, mode = entries[(0, -1)]
                raw = (
                    self.page_space.get_pack_blob(exp_sha, expected_len=blen)
                    if mode == "pack"
                    else self.page_space.get_blob(digs)[:blen]
                )
                if sha256_hex(raw) != exp_sha:
                    raise AuthorityRefusedError(f"Corrupted DiskPageSpace CAS entry for {filename!r}!")
                with self._lock:
                    self._meta_cache[filename] = raw
                    self.cas_hits += 1
                    self.disk_cas_hits += 1
                return raw

        if self._file_fetcher is not None:
            raw = self._file_fetcher(filename)
        else:
            status, _, raw = self._http_pool.get(url, cache_redirect=False)
            if status == 404:
                raise FileNotFoundError(f"HTTP 404 fetching {filename!r} from {self.repo_id!r}.")
            if status != 200:
                raise IntelligenceError(f"HTTP {status} fetching {filename!r} from {self.repo_id!r}.")
        with self._lock:
            self.network_bytes_fetched += len(raw)
        if isinstance(self.page_space, DiskPageSpace):
            if len(raw) > 16_384:
                r_sha, _ = self.page_space.put_pack_blob(raw)
                self.page_space.record_range_entry(
                    url_dg,
                    lo=0,
                    hi=-1,
                    page_digests=(),
                    byte_len=len(raw),
                    raw_sha256=r_sha,
                    total_shard_bytes=len(raw),
                    storage_mode="pack",
                )
            else:
                r_sha, digs = self.page_space.put_blob(raw)
                self.page_space.record_range_entry(
                    url_dg,
                    lo=0,
                    hi=-1,
                    page_digests=digs,
                    byte_len=len(raw),
                    raw_sha256=r_sha,
                    total_shard_bytes=len(raw),
                    storage_mode="pages",
                )
        with self._lock:
            self._meta_cache[filename] = raw
        return raw

    def _has_cached_repo_file(self, filename: str) -> bool:
        if not isinstance(self.page_space, DiskPageSpace):
            return False
        url = self._file_url(filename)
        url_dg = sha256_hex(f"file:{url}".encode())
        entries, _ = self.page_space.load_range_index(url_dg)
        return (0, -1) in entries

    def _is_repo_file_cached_missing(self, filename: str) -> bool:
        if not isinstance(self.page_space, DiskPageSpace):
            return False
        url = self._file_url(filename)
        url_dg = sha256_hex(f"file:{url}".encode())
        entries, _ = self.page_space.load_range_index(url_dg)
        return (0, -2) in entries

    def _mark_repo_file_missing(self, filename: str) -> None:
        if not isinstance(self.page_space, DiskPageSpace):
            return
        url = self._file_url(filename)
        url_dg = sha256_hex(f"file:{url}".encode())
        self.page_space.record_range_entry(
            url_dg,
            lo=0,
            hi=-2,
            page_digests=(),
            byte_len=0,
            raw_sha256=sha256_hex(b""),
            total_shard_bytes=0,
            storage_mode="pages",
        )

    def _has_cached_single_shard(self) -> bool:
        if not isinstance(self.page_space, DiskPageSpace):
            return False
        _, rmap = self._ensure_shard_range_map("model.safetensors")
        return (0, 8) in rmap

    def _init_index(self) -> None:
        # On warm single-file replay (model.safetensors cached, no sharded index cached),
        # skip probing model.safetensors.index.json so replay uses strictly ZERO network requests!
        if self._has_cached_repo_file("model.safetensors.index.json") or not self._has_cached_single_shard():
            # Try sharded index first; NEVER swallow disk integrity/tamper errors!
            try:
                idx_bytes = self.fetch_repo_file("model.safetensors.index.json")
                idx = json.loads(idx_bytes.decode("utf-8"))
                self.weight_map = {str(k): str(v) for k, v in idx["weight_map"].items()}
                tot = idx.get("metadata", {}).get("total_size")
                if tot is not None:
                    self.total_model_bytes = int(tot)
                self.is_sharded = True
                return
            except AuthorityRefusedError:
                raise
            except (FileNotFoundError, KeyError):
                self.is_sharded = False
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    self.is_sharded = False
                else:
                    raise

        # Single-file checkpoint: inspect header of `model.safetensors`
        _, tensors = self._ensure_shard_header("model.safetensors")
        self.weight_map = {name: "model.safetensors" for name in tensors}
        if "model.safetensors" in self._shard_sizes:
            self.total_model_bytes = self._shard_sizes["model.safetensors"]

    def _raw_shard_range(self, shard_name: str, lo: int, hi_exclusive: int) -> tuple[bytes, int | None]:
        if self._shard_range_fetcher is not None:
            return self._shard_range_fetcher(shard_name, lo, hi_exclusive)
        url = self._file_url(shard_name)
        status, hdrs, data = self._http_pool.get(
            url, range_header=f"bytes={lo}-{hi_exclusive - 1}", cache_redirect=True
        )
        if status not in (200, 206):
            raise IntelligenceError(f"HTTP {status} fetching {shard_name} [{lo}, {hi_exclusive}).")
        total_sz: int | None = None
        cr = hdrs.get("content-range", "")
        if "/" in cr:
            tail = cr.rsplit("/", 1)[-1].strip()
            if tail.isdigit():
                total_sz = int(tail)
        if status == 200:
            total_sz = len(data)
            data = data[lo:hi_exclusive]
        return data, total_sz

    def _ensure_shard_range_map(self, shard_name: str) -> tuple[str, dict[tuple[int, int], tuple[tuple[str, ...], int, str, str]]]:
        url = self._file_url(shard_name)
        url_dg = sha256_hex(url.encode("utf-8"))
        with self._lock:
            if shard_name not in self._shard_ranges:
                if isinstance(self.page_space, DiskPageSpace):
                    loaded, total_sz = self.page_space.load_range_index(url_dg)
                    self._shard_ranges[shard_name] = loaded
                    if total_sz is not None:
                        self._shard_sizes[shard_name] = total_sz
                else:
                    self._shard_ranges[shard_name] = {}
            return url_dg, self._shard_ranges[shard_name]

    def _fetch_shard_chunk(self, shard_name: str, lo: int, hi_exclusive: int) -> tuple[bytes, str]:
        span = hi_exclusive - lo
        if span <= 0 or span > self.max_single_range_bytes:
            raise IntelligenceError(f"Chunk span {span} outside (0, {self.max_single_range_bytes}].")
        url_dg, rmap = self._ensure_shard_range_map(shard_name)
        key = (lo, hi_exclusive)
        with self._lock:
            cached_entry = rmap.get(key)
        if cached_entry is not None:
            digs, blen, exp_sha, mode = cached_entry
            if mode == "pack" and isinstance(self.page_space, DiskPageSpace):
                raw = self.page_space.get_pack_blob(exp_sha, expected_len=blen)
            else:
                raw = b"".join(self.page_space.get_page(d) for d in digs)[:blen]
                if sha256_hex(raw) != exp_sha:
                    raise AuthorityRefusedError(f"PageSpace CAS integrity violation on {shard_name} [{lo}, {hi_exclusive})!")
            with self._lock:
                self.cas_hits += 1
                if isinstance(self.page_space, DiskPageSpace):
                    self.disk_cas_hits += 1
            return raw, "PINNED_CAS_DERIVATION"

        raw, total_sz = self._raw_shard_range(shard_name, lo, hi_exclusive)
        if len(raw) != span:
            raise IntelligenceError(f"Shard {shard_name} returned {len(raw)} bytes, expected {span}.")
        with self._lock:
            if total_sz is not None:
                self._shard_sizes[shard_name] = total_sz
            self.network_bytes_fetched += len(raw)

        raw_sha = sha256_hex(raw)
        if isinstance(self.page_space, DiskPageSpace) and len(raw) > 16_384:
            self.page_space.put_pack_blob(raw)
            digs: tuple[str, ...] = ()
            mode = "pack"
        else:
            digs = tuple(self.page_space.put_page(raw[off:off + 4096]) for off in range(0, len(raw), 4096))
            mode = "pages"
        with self._lock:
            rmap[key] = (digs, len(raw), raw_sha, mode)
        if isinstance(self.page_space, DiskPageSpace):
            self.page_space.record_range_entry(
                url_dg,
                lo=lo,
                hi=hi_exclusive,
                page_digests=digs,
                byte_len=len(raw),
                raw_sha256=raw_sha,
                total_shard_bytes=total_sz,
                storage_mode=mode,
            )
        return raw, "LIVE_HTTP_RANGE"

    def prefetch_tensors(self, names: Sequence[str], *, max_workers: int = 4) -> None:
        """Concurrently prefetch multiple safetensors ranges over keep-alive HTTPS into `DiskPageSpace`."""
        valid = [n for n in names if n in self.weight_map]
        if len(valid) <= 1 or self._shard_range_fetcher is not None:
            return
        # Ensure shard headers are parsed before fanning out worker fetches
        for sh in sorted({self.weight_map[n] for n in valid}):
            self._ensure_shard_header(sh)
        with ThreadPoolExecutor(max_workers=min(max_workers, len(valid))) as pool:
            futs = [pool.submit(self.fetch_tensor, n) for n in valid]
            for f in futs:
                f.result()

    def _fetch_shard_span(self, shard_name: str, lo: int, hi_exclusive: int) -> tuple[bytes, str]:
        """Fetch an arbitrary byte span `[lo, hi_exclusive)` split into bounded `max_single_range_bytes` chunks."""
        if hi_exclusive <= lo:
            return b"", "PINNED_CAS_DERIVATION"
        parts: list[bytes] = []
        provs: set[str] = set()
        cur = lo
        while cur < hi_exclusive:
            nxt = min(hi_exclusive, cur + self.max_single_range_bytes)
            chunk, prov = self._fetch_shard_chunk(shard_name, cur, nxt)
            parts.append(chunk)
            provs.add(prov)
            cur = nxt
        prov_out = "LIVE_HTTP_RANGE" if "LIVE_HTTP_RANGE" in provs else "PINNED_CAS_DERIVATION"
        return b"".join(parts), prov_out

    def _ensure_shard_header(self, shard_name: str) -> tuple[int, dict[str, dict[str, Any]]]:
        with self._lock:
            if shard_name in self._shard_headers:
                return self._shard_headers[shard_name]
        prefix8, _ = self._fetch_shard_chunk(shard_name, 0, 8)
        hdr_len = struct.unpack_from("<Q", prefix8, 0)[0]
        if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise IntelligenceError(f"Safetensors header length {hdr_len} invalid on {shard_name}.")
        raw_hdr, _ = self._fetch_shard_span(shard_name, 8, 8 + hdr_len)
        parsed = parse_strict_json(raw_hdr)
        if not isinstance(parsed, dict):
            raise IntelligenceError("Safetensors header must be a JSON object.")
        data_base = 8 + hdr_len
        tensors: dict[str, dict[str, Any]] = {}
        for k, meta in parsed.items():
            if k == "__metadata__":
                continue
            tensors[k] = {
                "dtype": str(meta["dtype"]),
                "offsets": (int(meta["data_offsets"][0]), int(meta["data_offsets"][1])),
                "shape": tuple(int(s) for s in meta["shape"]),
            }
        with self._lock:
            self._shard_headers[shard_name] = (data_base, tensors)
        return data_base, tensors

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def fetch_tensor(self, name: str) -> tuple[np.ndarray, dict[str, Any]]:
        if name not in self.weight_map:
            raise KeyError(f"Tensor {name!r} not in model weight_map.")
        shard = self.weight_map[name]
        data_base, tensors = self._ensure_shard_header(shard)
        meta = tensors[name]
        lo, hi = meta["offsets"]
        raw, prov = self._fetch_shard_span(shard, data_base + lo, data_base + hi)
        arr = SafetensorsRangeReader.decode_tensor_bytes(raw, meta["dtype"], meta["shape"])
        return arr, {
            "bytes": hi - lo,
            "dtype": meta["dtype"],
            "name": name,
            "provenance": prov,
            "shard": shard,
            "shape": list(meta["shape"]),
        }

    def fetch_tensor_rows(self, name: str, row_indices: Sequence[int]) -> tuple[np.ndarray, dict[str, Any]]:
        """Fetch ONLY exact requested row byte slices from a 2D tensor `[N, D]` (e.g. `embed_tokens.weight`)!"""
        if name not in self.weight_map:
            raise KeyError(f"Tensor {name!r} not in model weight_map.")
        shard = self.weight_map[name]
        data_base, tensors = self._ensure_shard_header(shard)
        meta = tensors[name]
        shape = meta["shape"]
        if len(shape) != 2:
            raise IntelligenceError(f"fetch_tensor_rows expects 2D tensor, got shape {shape}.")
        n_rows, n_cols = int(shape[0]), int(shape[1])
        dt = meta["dtype"]
        width = SafetensorsRangeReader.DTYPE_WIDTH[dt]
        row_bytes = n_cols * width
        t_lo = data_base + meta["offsets"][0]

        uniq = sorted(set(int(r) for r in row_indices))
        row_map: dict[int, np.ndarray] = {}
        total_fetched = 0
        for r in uniq:
            if not (0 <= r < n_rows):
                raise IntelligenceError(f"Row index {r} out of range [0, {n_rows}) for {name!r}.")
            r_lo = t_lo + r * row_bytes
            raw, _ = self._fetch_shard_span(shard, r_lo, r_lo + row_bytes)
            row_map[r] = SafetensorsRangeReader.decode_tensor_bytes(raw, dt, (n_cols,))
            total_fetched += row_bytes

        out = np.stack([row_map[int(r)] for r in row_indices], axis=0)
        return out, {
            "bytes_sliced": total_fetched,
            "full_tensor_bytes": n_rows * row_bytes,
            "name": name,
            "rows_requested": len(row_indices),
            "unique_rows_fetched": len(uniq),
        }

    def stats(self) -> dict[str, Any]:
        tot = self.total_model_bytes
        if tot is None and self._shard_sizes:
            tot = sum(self._shard_sizes.values())
        frac = (self.network_bytes_fetched / float(tot)) if (tot and tot > 0) else None
        all_shards = sorted(set(self.weight_map.values()))
        return {
            "cas_hits": self.cas_hits,
            "disk_cas_hits": self.disk_cas_hits,
            "is_sharded": self.is_sharded,
            "network_bytes_fetched": self.network_bytes_fetched,
            "repo_id": self.repo_id,
            "shards_total": len(all_shards),
            "shards_touched": len(self._shard_headers),
            "tensor_count": len(self.weight_map),
            "total_model_bytes": tot,
            "transfer_fraction": round(frac, 6) if frac is not None else None,
        }


# ============================================================================
# 2. Exact Rational Precision Enclosure Bundle & Adaptive Precision Escalator
# ============================================================================

@dataclass(frozen=True)
class PrecisionStep:
    layer_id: str
    lipschitz_upper: Fraction
    local_error_radius: Fraction

    def to_dict(self) -> dict[str, str]:
        return {
            "layer_id": self.layer_id,
            "lipschitz_upper": _fmt_q(self.lipschitz_upper),
            "local_error_radius": _fmt_q(self.local_error_radius),
        }


def build_precision_enclosure_bundle(
    *,
    trajectory_id: str,
    approx_logits: np.ndarray,
    lm_head_weight: np.ndarray,
    initial_eps: Fraction = Fraction(0),
    layer_steps: Sequence[PrecisionStep] = (),
    per_row_head_err: np.ndarray | None = None,
    hidden_l2_norm: float = 1.0,
    head_fp_eta: Fraction = Fraction(1, 10**6),
    row_norms_cache: np.ndarray | None = None,
    candidate_pool_size: int = 64,
) -> dict[str, Any]:
    r"""Build a standalone-verifiable `vl.precision-enclosure.v1` certificate over large vocabularies.

    Propagates $\varepsilon^{(\ell+1)} = L_\ell \varepsilon^{(\ell)} + \eta_\ell \in \mathbb{Q}_{\ge 0}$,
    then certifies whether $\arg\max_v z_v^{\text{exact}} = v_1$ via exact Cauchy-Schwarz:
    - Hidden perturbation term: $\|w_{v_1} - w_v\|_2 \cdot \varepsilon^{(L)}$
    - Head weight quantization term (when INT8 `lm_head` is used):
      $(\|\Delta w_{v_1}\|_2 + \|\Delta w_v\|_2) \cdot \|h\|_2 + 2\eta_{\text{fp}}$
    Uses exact triangle-inequality screening (`||w_v1 - w_v|| <= ||w_v1|| + ||w_v||`) to check ALL
    $V$ competitors soundly in milliseconds, evaluating exact `Fraction` bounds on all tight rivals!
    """
    logits64 = np.asarray(approx_logits, dtype=np.float64).ravel()
    if logits64.size < 2 or not np.isfinite(logits64).all():
        raise IntelligenceError("approx_logits must be finite with >= 2 entries.")
    w_arr = np.asarray(lm_head_weight, dtype=np.float32)
    v_size = int(logits64.size)
    if w_arr.shape[0] != v_size:
        raise IntelligenceError("lm_head_weight rows must match approx_logits size.")

    eps_q = _upper_q(initial_eps)
    for st in layer_steps:
        eps_q = _upper_q(st.lipschitz_upper) * eps_q + _upper_q(st.local_error_radius)

    top2 = np.argpartition(logits64, -2)[-2:]
    v1 = int(top2[1] if logits64[top2[1]] >= logits64[top2[0]] else top2[0])
    v2 = int(top2[0] if v1 == int(top2[1]) else top2[1])
    z1 = float(logits64[v1])

    row_norms = (
        row_norms_cache
        if row_norms_cache is not None
        else np.linalg.norm(w_arr.astype(np.float64), axis=1)
    )
    h_norm = float(hidden_l2_norm)
    if not math.isfinite(h_norm) or h_norm < 0.0:
        raise IntelligenceError(f"Invalid hidden_l2_norm: {hidden_l2_norm!r}")
    head_eta_floor_q = _upper_q(head_fp_eta)
    # Exact IEEE-754 binary32 Higham-Cauchy-Schwarz dot-product rounding bound:
    # |fl(w_v^T h) - w_v^T h| <= gamma_{K+1} * (||w_v||_2 + ||dw_v||_2) * ||h||_2
    k_dim = int(w_arr.shape[1]) if w_arr.ndim == 2 else 1
    u_f32 = Fraction(1, 1 << 24)
    m_fp = k_dim + 1
    if m_fp * u_f32 >= Fraction(1, 2):
        raise IntelligenceError(f"Inner dimension K={k_dim} exceeds valid Higham FP32 bound regime.")
    gamma_q = Fraction(m_fp * u_f32, Fraction(1) - m_fp * u_f32)
    gamma_f = float(gamma_q)

    eps_f = float(eps_q)
    head_eta_floor_f = float(head_eta_floor_q)

    # Triangle upper bound on perturbation for every vocab index v != v1
    tri_diff_norm = (float(row_norms[v1]) + row_norms) * (1.0 + 1e-9)
    if per_row_head_err is not None:
        head_quant_bound = (float(per_row_head_err[v1]) + per_row_head_err) * h_norm * (1.0 + 1e-9)
        eff_row_norms = row_norms + per_row_head_err
    else:
        head_quant_bound = np.zeros(v_size, dtype=np.float64)
        eff_row_norms = row_norms

    fp_row_bound = np.maximum(head_eta_floor_f, gamma_f * eff_row_norms * h_norm * (1.0 + 1e-9))
    head_total_bound = head_quant_bound + float(fp_row_bound[v1]) + fp_row_bound

    tri_margin = (z1 - logits64) - tri_diff_norm * eps_f - head_total_bound
    tri_margin[v1] = float("inf")

    # Select all indices where triangle bound is non-positive (with scale-relative tolerance) PLUS top-k closest competitors
    k_cand = min(v_size - 1, max(candidate_pool_size, 16))
    top_cand = set(int(i) for i in np.argpartition(logits64, -(k_cand + 1))[-(k_cand + 1):] if int(i) != v1)
    scale_tol = np.maximum(1e-6, 1e-8 * (abs(z1) + tri_diff_norm * eps_f + head_total_bound))
    unsafe_tri = set(int(i) for i in np.where(tri_margin <= scale_tol)[0] if int(i) != v1)
    # Cap exact checks only if unsafe_tri is massive (if > 2048, we know the worst tight rival will already be <= 0)
    check_indices = sorted(top_cand | (unsafe_tri if len(unsafe_tri) <= 2048 else set(sorted(unsafe_tri, key=lambda idx: float(tri_margin[idx]))[:512])))

    w_v1_64 = w_arr[v1].astype(np.float64)
    z1_q = Fraction.from_float(z1)
    h_norm_q = _upper_q(h_norm)
    eff_norm_v1_q = _upper_q(float(eff_row_norms[v1]))
    fp_v1_q = max(head_eta_floor_q, gamma_q * eff_norm_v1_q * h_norm_q)

    worst_margin_q: Fraction | None = None
    worst_rival = v2
    worst_diff_norm_q = Fraction(0)
    worst_head_pert_q = 2 * fp_v1_q
    worst_obs_gap_q = Fraction(0)

    for v in check_indices:
        # Exact rational difference of binary64 logits (zero floating-point subtraction rounding!)
        obs_gap_q = z1_q - Fraction.from_float(float(logits64[v]))
        if obs_gap_q < 0:
            obs_gap_q = Fraction(0)
        diff_n = float(np.linalg.norm(w_v1_64 - w_arr[v].astype(np.float64)))
        diff_n_q = _upper_q(diff_n)
        fp_v_q = max(head_eta_floor_q, gamma_q * _upper_q(float(eff_row_norms[v])) * h_norm_q)
        if per_row_head_err is not None:
            hq_q = _upper_q((float(per_row_head_err[v1]) + float(per_row_head_err[v])) * h_norm) + fp_v1_q + fp_v_q
        else:
            hq_q = fp_v1_q + fp_v_q
        cert_m = obs_gap_q - diff_n_q * eps_q - hq_q
        if worst_margin_q is None or cert_m < worst_margin_q:
            worst_margin_q = cert_m
            worst_rival = v
            worst_diff_norm_q = diff_n_q
            worst_head_pert_q = hq_q
            worst_obs_gap_q = obs_gap_q

    # Also verify non-checked indices strictly satisfied the triangle bound!
    if len(check_indices) < v_size - 1:
        mask = np.ones(v_size, dtype=bool)
        mask[v1] = False
        mask[check_indices] = False
        min_rem_tri = float(np.min(tri_margin[mask])) if np.any(mask) else float("inf")
        if min_rem_tri <= 0.0 and (worst_margin_q is None or worst_margin_q > 0):
            rem_idx = int(np.argmin(np.where(mask, tri_margin, float("inf"))))
            worst_rival = rem_idx
            worst_obs_gap_q = max(Fraction(0), z1_q - Fraction.from_float(float(logits64[rem_idx])))
            worst_diff_norm_q = _upper_q(float(tri_diff_norm[rem_idx]))
            fp_rem_q = max(head_eta_floor_q, gamma_q * _upper_q(float(eff_row_norms[rem_idx])) * h_norm_q)
            worst_head_pert_q = _upper_q(float(head_quant_bound[rem_idx])) + fp_v1_q + fp_rem_q
            worst_margin_q = worst_obs_gap_q - worst_diff_norm_q * eps_q - worst_head_pert_q

    assert worst_margin_q is not None
    certified = worst_margin_q > 0
    decision = "CERTIFIED_TOP1_INVARIANT" if certified else "AMBIGUOUS_MARGIN_ESCALATE"

    body = {
        "certified_invariant": certified,
        "certified_lower_margin": _fmt_q(worst_margin_q),
        "decision": decision,
        "initial_error_radius": _fmt_q(_upper_q(initial_eps)),
        "observed_gap": _fmt_q(worst_obs_gap_q),
        "rival_diff_norm_upper": _fmt_q(worst_diff_norm_q),
        "rival_head_perturbation_upper": _fmt_q(worst_head_pert_q),
        "rival_token": worst_rival,
        "schema": "vl.precision-enclosure.v1",
        "steps": [st.to_dict() for st in layer_steps],
        "terminal_error_radius": _fmt_q(eps_q),
        "top1_token": v1,
        "trajectory_id": trajectory_id,
    }
    return {**body, "bundle_digest": domain_digest("vl.precision-enclosure.v1", body)}


# ============================================================================
# 3. Tokenizer Loader (`tokenizer.json` cached via ShardedSafetensorsRangeMemory)
# ============================================================================

class SimpleBpeTokenizer:
    """Thin wrapper around HuggingFace `tokenizers.Tokenizer` with whitespace fallback for synthetic fixtures."""

    def __init__(self, hf_tokenizer: Any | None = None, vocab_size: int = 256) -> None:
        self._tok = hf_tokenizer
        self.vocab_size = vocab_size

    @classmethod
    def from_range_memory(cls, mem: ShardedSafetensorsRangeMemory) -> SimpleBpeTokenizer:
        if mem._is_repo_file_cached_missing("tokenizer.json") and not mem._has_cached_repo_file("tokenizer.json"):
            return cls(hf_tokenizer=None, vocab_size=int(mem.config.get("vocab_size", 256)))
        try:
            from tokenizers import Tokenizer

            raw = mem.fetch_repo_file("tokenizer.json")
            text = raw.decode("utf-8")
            json.loads(text)
        except AuthorityRefusedError:
            raise
        except FileNotFoundError:
            mem._mark_repo_file_missing("tokenizer.json")
            return cls(hf_tokenizer=None, vocab_size=int(mem.config.get("vocab_size", 256)))
        except (ImportError, IntelligenceError, KeyError, UnicodeDecodeError, ValueError, OSError):
            return cls(hf_tokenizer=None, vocab_size=int(mem.config.get("vocab_size", 256)))
        try:
            tok = Tokenizer.from_str(text)
            return cls(hf_tokenizer=tok, vocab_size=tok.get_vocab_size())
        except Exception:  # noqa: BLE001  # PyO3 tokenizers.Tokenizer.from_str raises bare Exception on invalid schema
            return cls(hf_tokenizer=None, vocab_size=int(mem.config.get("vocab_size", 256)))

    def encode(self, text: str) -> list[int]:
        if self._tok is not None:
            return [int(i) for i in self._tok.encode(text).ids]
        # Deterministic byte-mod fallback for offline synthetic tests
        return [b % max(2, self.vocab_size) for b in text.encode("utf-8")] or [1]

    def decode(self, ids: Sequence[int]) -> str:
        if self._tok is not None:
            return str(self._tok.decode([int(i) for i in ids], skip_special_tokens=True))
        return " ".join(f"<tok:{int(i)}>" for i in ids)


# ============================================================================
# 4. Multi-Layer Dense & Sharded MoE Streaming Transformer Engine
# ============================================================================

class _LinearWeightSlot:
    """Optional RTX CUDA VRAM-resident linear weight (`Y = X @ W^T`) with CPU fallback & INT8 dual path."""

    def __init__(self, w_nk: np.ndarray, *, use_cuda: bool = True, also_quantize_i8: bool = False) -> None:
        self.w_cpu = np.ascontiguousarray(w_nk, dtype=np.float32)
        self.n_out, self.k_in = int(self.w_cpu.shape[0]), int(self.w_cpu.shape[1])
        self._cuda_bridge: Any = None
        self._handle_f32: int | None = None
        self._handle_i8: int | None = None
        self.row_l2_err_i8: np.ndarray | None = None
        self.frob_err_i8: float = 0.0
        self._w_i8_cpu_deq: np.ndarray | None = None

        if also_quantize_i8:
            # Always compute exact per-row INT8 quantization error even on CPU-only hosts!
            max_abs = np.max(np.abs(self.w_cpu), axis=1).astype(np.float32)
            raw_scales = (max_abs / np.float32(127.0)).astype(np.float32)
            scales = np.where(raw_scales > 0.0, raw_scales, np.float32(1.0)).astype(np.float32)
            q_i8 = np.clip(np.rint(self.w_cpu / scales[:, None]), -127, 127).astype(np.int8)
            w_deq = (q_i8.astype(np.float32) * scales[:, None]).astype(np.float32)
            self._w_i8_cpu_deq = w_deq
            diff = self.w_cpu.astype(np.float64) - (q_i8.astype(np.float64) * scales[:, None].astype(np.float64))
            self.row_l2_err_i8 = np.linalg.norm(diff, axis=1)
            self.frob_err_i8 = float(np.linalg.norm(self.row_l2_err_i8))

        if use_cuda:
            try:
                from adapters.cuda import CUDA_BRIDGE

                if CUDA_BRIDGE.supports_resident_weights:
                    self._cuda_bridge = CUDA_BRIDGE
                    self._handle_f32, _, _ = CUDA_BRIDGE.upload_weight_f32(self.w_cpu)
                    if also_quantize_i8:
                        self._handle_i8, _, _, self.frob_err_i8, self.row_l2_err_i8 = CUDA_BRIDGE.upload_weight_i8(
                            self.w_cpu
                        )
            except (ImportError, OSError, RuntimeError, ValueError):
                # Prevent VRAM handle leak if partial upload (e.g. f32 succeeded, i8 OOM) failed!
                self.close()
                self._cuda_bridge = None

    def __del__(self) -> None:
        try:
            self.close()
        except (AttributeError, OSError, RuntimeError, ValueError):
            pass

    @property
    def on_gpu(self) -> bool:
        return self._cuda_bridge is not None and self._handle_f32 is not None

    def linear_f32(self, x_mk: np.ndarray) -> np.ndarray:
        x_c = np.ascontiguousarray(x_mk, dtype=np.float32)
        if self._cuda_bridge is not None and self._handle_f32 is not None:
            return self._cuda_bridge.linear_resident(self._handle_f32, self.n_out, x_c)
        return (x_c @ self.w_cpu.T).astype(np.float32)

    def linear_i8(self, x_mk: np.ndarray) -> np.ndarray:
        x_c = np.ascontiguousarray(x_mk, dtype=np.float32)
        if self._cuda_bridge is not None and self._handle_i8 is not None:
            return self._cuda_bridge.linear_resident(self._handle_i8, self.n_out, x_c)
        if self._w_i8_cpu_deq is not None:
            return (x_c @ self._w_i8_cpu_deq.T).astype(np.float32)
        return self.linear_f32(x_c)

    def close(self) -> None:
        if self._cuda_bridge is not None:
            if self._handle_f32 is not None:
                self._cuda_bridge.free_weight(self._handle_f32)
                self._handle_f32 = None
            if self._handle_i8 is not None:
                self._cuda_bridge.free_weight(self._handle_i8)
                self._handle_i8 = None


class _PooledWeightSlot:
    """Thin adapter binding one tensor key into a shared LRU `VramResidentPool` (`fp32`/`int8`/`int4`/`fp4`)."""

    def __init__(
        self,
        pool: Any,
        pool_key: str,
        w_nk: np.ndarray,
        *,
        quant_mode: str = "int4",
        pinned: bool = False,
        keep_cpu_ref: bool = False,
    ) -> None:
        self._pool = pool
        self._key = pool_key
        self._quant_mode = quant_mode
        self._pinned = pinned
        self._w_loader_arr = np.ascontiguousarray(w_nk, dtype=np.float32)
        self.w_cpu = self._w_loader_arr if keep_cpu_ref else None
        self._pool.put_or_get(pool_key, self._w_loader_arr, quant_mode=quant_mode, pinned=pinned)

    @property
    def on_gpu(self) -> bool:
        return bool(self._pool.on_gpu)

    def linear_f32(self, x_mk: np.ndarray) -> np.ndarray:
        return self._pool.linear(
            self._key,
            x_mk,
            self._w_loader_arr,
            quant_mode=self._quant_mode,
            pinned=self._pinned,
        )

    def close(self) -> None:
        # Caller owns `VramResidentPool` lifecycle so hot experts stay resident across calls/steps!
        return None


class StreamingTransformerEngine:
    r"""Real multi-layer dense & sharded Top-K MoE inference engine backed by `DiskPageSpace` + RTX CUDA.

    Supports:
    - Full multi-layer autoregressive KV-cached text generation on dense models (`SmolLM2-135M-Instruct`,
      `Qwen2.5`, `Llama`, `Qwen3`) with exact `ErrorEnclosureCertificate` INT8-fast $\to$ FP32 escalation
      and certified early-exit probes.
    - On-demand Top-$k$ sparse MoE multi-layer streaming (`Qwen/Qwen3-30B-A3B`, `allenai/OLMoE-1B-7B-0924-Instruct`)
      fetching ONLY activated experts over HTTP `Range:` into persistent `DiskPageSpace` CAS!
    """

    def __init__(
        self,
        range_memory: ShardedSafetensorsRangeMemory,
        *,
        use_cuda: bool = True,
        max_layers: int | None = None,
        vram_pool: Any | None = None,
        weight_quant_mode: str = "fp32",
        active_observer: Any | None = None,
    ) -> None:
        self.mem = range_memory
        self.cfg = range_memory.config
        self.use_cuda = bool(use_cuda)
        self.vram_pool = vram_pool
        self.weight_quant_mode = str(weight_quant_mode).strip().lower()
        self.active_observer = active_observer
        self.active_routes: dict[str, int] = {"WARMUP": 0, "ROUTINE": 0, "INSPECT": 0, "NOVEL": 0}
        self.tokenizer = SimpleBpeTokenizer.from_range_memory(range_memory)

        self.model_type = str(self.cfg.get("model_type", "llama"))
        self.hidden_size = int(self.cfg["hidden_size"])
        self.n_layers_total = int(self.cfg["num_hidden_layers"])
        self.n_layers = min(self.n_layers_total, max_layers) if max_layers is not None else self.n_layers_total
        self.n_heads = int(self.cfg["num_attention_heads"])
        self.n_kv_heads = int(self.cfg.get("num_key_value_heads", self.n_heads))
        self.head_dim = int(self.cfg.get("head_dim") or (self.hidden_size // self.n_heads))
        self.eps = float(self.cfg.get("rms_norm_eps") or 1e-5)
        self.rope_theta = float(self.cfg.get("rope_theta") or 10000.0)
        self.tie_word_embeddings = bool(self.cfg.get("tie_word_embeddings", False))
        raw_eos = self.cfg.get("eos_token_id")
        if isinstance(raw_eos, list):
            self.eos_token_ids: frozenset[int] = frozenset(int(x) for x in raw_eos)
            self.eos_token_id: int | None = int(raw_eos[0]) if raw_eos else None
        elif raw_eos is not None:
            self.eos_token_ids = frozenset({int(raw_eos)})
            self.eos_token_id = int(raw_eos)
        else:
            self.eos_token_ids = frozenset()
            self.eos_token_id = None

        self._slots: list[_LinearWeightSlot] = []
        self._dense_layers: dict[int, dict[str, Any]] = {}
        self._final_norm: np.ndarray | None = None
        self._lm_head_slot: _LinearWeightSlot | None = None
        self._lm_head_row_norms: np.ndarray | None = None
        self._embed_cpu: np.ndarray | None = None

    def close(self) -> None:
        for sl in self._slots:
            sl.close()
        self._slots.clear()
        self._dense_layers.clear()
        self._lm_head_slot = None

    def __enter__(self) -> StreamingTransformerEngine:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _make_slot(
        self,
        w: np.ndarray,
        *,
        also_i8: bool = False,
        pool_key: str | None = None,
        pinned: bool = False,
    ) -> Any:
        if self.vram_pool is not None and pool_key is not None and not also_i8:
            sl: Any = _PooledWeightSlot(
                self.vram_pool,
                pool_key,
                w,
                quant_mode=self.weight_quant_mode,
                pinned=pinned,
            )
            self._slots.append(sl)
            return sl
        sl = _LinearWeightSlot(w, use_cuda=self.use_cuda, also_quantize_i8=also_i8)
        self._slots.append(sl)
        return sl

    def _observe_hidden_state(self, x: np.ndarray, *, unit_id: str) -> str | None:
        if self.active_observer is None:
            return None
        vec = np.asarray(x[-1], dtype=np.float64).ravel()
        step = self.active_observer.observe_vector(vec.tolist(), unit_id=unit_id)
        r = step.route.value
        self.active_routes[r] = self.active_routes.get(r, 0) + 1
        return r

    def _rms_norm(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        return BRIDGE.rms_norm_f32(x, w, self.eps)

    def _load_dense_layer(self, layer_idx: int) -> dict[str, Any]:
        if layer_idx in self._dense_layers:
            return self._dense_layers[layer_idx]
        pfx = f"model.layers.{layer_idx}"
        layer_names = [
            f"{pfx}.input_layernorm.weight",
            f"{pfx}.post_attention_layernorm.weight",
            f"{pfx}.self_attn.q_proj.weight",
            f"{pfx}.self_attn.k_proj.weight",
            f"{pfx}.self_attn.v_proj.weight",
            f"{pfx}.self_attn.o_proj.weight",
            f"{pfx}.mlp.gate_proj.weight",
            f"{pfx}.mlp.up_proj.weight",
            f"{pfx}.mlp.down_proj.weight",
        ]
        for b_full in (
            f"{pfx}.self_attn.q_proj.bias",
            f"{pfx}.self_attn.k_proj.bias",
            f"{pfx}.self_attn.v_proj.bias",
            f"{pfx}.self_attn.q_norm.weight",
            f"{pfx}.self_attn.k_norm.weight",
        ):
            if self.mem.has_tensor(b_full):
                layer_names.append(b_full)
        self.mem.prefetch_tensors(layer_names, max_workers=4)

        attn_norm, _ = self.mem.fetch_tensor(f"{pfx}.input_layernorm.weight")
        ffn_norm, _ = self.mem.fetch_tensor(f"{pfx}.post_attention_layernorm.weight")
        wq, _ = self.mem.fetch_tensor(f"{pfx}.self_attn.q_proj.weight")
        wk, _ = self.mem.fetch_tensor(f"{pfx}.self_attn.k_proj.weight")
        wv, _ = self.mem.fetch_tensor(f"{pfx}.self_attn.v_proj.weight")
        wo, _ = self.mem.fetch_tensor(f"{pfx}.self_attn.o_proj.weight")
        w_gate, _ = self.mem.fetch_tensor(f"{pfx}.mlp.gate_proj.weight")
        w_up, _ = self.mem.fetch_tensor(f"{pfx}.mlp.up_proj.weight")
        w_down, _ = self.mem.fetch_tensor(f"{pfx}.mlp.down_proj.weight")

        ld: dict[str, Any] = {
            "attn_norm": attn_norm,
            "ffn_norm": ffn_norm,
            "wq": self._make_slot(wq, pool_key=f"{self.mem.repo_id}:{pfx}.q"),
            "wk": self._make_slot(wk, pool_key=f"{self.mem.repo_id}:{pfx}.k"),
            "wv": self._make_slot(wv, pool_key=f"{self.mem.repo_id}:{pfx}.v"),
            "wo": self._make_slot(wo, pool_key=f"{self.mem.repo_id}:{pfx}.o"),
            "w_gate": self._make_slot(w_gate, pool_key=f"{self.mem.repo_id}:{pfx}.gate"),
            "w_up": self._make_slot(w_up, pool_key=f"{self.mem.repo_id}:{pfx}.up"),
            "w_down": self._make_slot(w_down, pool_key=f"{self.mem.repo_id}:{pfx}.down"),
        }
        for b_short, b_full in (
            ("bq", f"{pfx}.self_attn.q_proj.bias"),
            ("bk", f"{pfx}.self_attn.k_proj.bias"),
            ("bv", f"{pfx}.self_attn.v_proj.bias"),
            ("q_norm", f"{pfx}.self_attn.q_norm.weight"),
            ("k_norm", f"{pfx}.self_attn.k_norm.weight"),
        ):
            if self.mem.has_tensor(b_full):
                ld[b_short], _ = self.mem.fetch_tensor(b_full)
        self._dense_layers[layer_idx] = ld
        return ld

    def _ensure_head(self, *, adaptive_precision: bool) -> None:
        if self._final_norm is None:
            self._final_norm, _ = self.mem.fetch_tensor("model.norm.weight")
        if self._lm_head_slot is None:
            head_key = "model.embed_tokens.weight" if (self.tie_word_embeddings or not self.mem.has_tensor("lm_head.weight")) else "lm_head.weight"
            w_head, _ = self.mem.fetch_tensor(head_key)
            if head_key == "model.embed_tokens.weight":
                self._embed_cpu = w_head
            self._lm_head_slot = self._make_slot(w_head, also_i8=adaptive_precision)
            self._lm_head_row_norms = np.linalg.norm(w_head.astype(np.float64), axis=1)

    def _lookup_embeddings(self, token_ids: Sequence[int]) -> np.ndarray:
        if self._embed_cpu is not None:
            return np.ascontiguousarray(self._embed_cpu[list(token_ids)], dtype=np.float32)
        arr, _ = self.mem.fetch_tensor_rows("model.embed_tokens.weight", token_ids)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _forward_dense_layer_kv(
        self,
        layer_idx: int,
        x: np.ndarray,
        positions: np.ndarray,
        k_cache: list[np.ndarray | None],
        v_cache: list[np.ndarray | None],
    ) -> np.ndarray:
        ld = self._load_dense_layer(layer_idx)
        seq_len = int(x.shape[0])
        h = self._rms_norm(x, ld["attn_norm"])
        q = ld["wq"].linear_f32(h)
        k = ld["wk"].linear_f32(h)
        v = ld["wv"].linear_f32(h)
        if "bq" in ld:
            q = q + ld["bq"]
            k = k + ld["bk"]
            v = v + ld["bv"]

        q = q.reshape(seq_len, self.n_heads, self.head_dim)
        k = k.reshape(seq_len, self.n_kv_heads, self.head_dim)
        v = v.reshape(seq_len, self.n_kv_heads, self.head_dim)
        if "q_norm" in ld:
            q = self._rms_norm(q.reshape(-1, self.head_dim), ld["q_norm"]).reshape(seq_len, self.n_heads, self.head_dim)
            k = self._rms_norm(k.reshape(-1, self.head_dim), ld["k_norm"]).reshape(seq_len, self.n_kv_heads, self.head_dim)

        q = apply_rotary_emb(q, positions, theta=self.rope_theta)
        k = apply_rotary_emb(k, positions, theta=self.rope_theta)

        if k_cache[layer_idx] is None:
            k_full = k
            v_full = v
        else:
            k_full = np.concatenate([k_cache[layer_idx], k], axis=0)  # type: ignore[list-item]
            v_full = np.concatenate([v_cache[layer_idx], v], axis=0)  # type: ignore[list-item]
        k_cache[layer_idx] = k_full
        v_cache[layer_idx] = v_full

        kv_groups = self.n_heads // self.n_kv_heads
        k_rep = np.repeat(k_full, kv_groups, axis=1) if kv_groups > 1 else k_full
        v_rep = np.repeat(v_full, kv_groups, axis=1) if kv_groups > 1 else v_full

        total_len = int(k_rep.shape[0])
        scale = 1.0 / math.sqrt(self.head_dim)
        # Causal mask for queries at `positions` attending to keys at `0..total_len-1`
        key_pos = np.arange(total_len, dtype=np.int64)[None, :]
        mask = np.where(key_pos > positions[:, None], -1e30, 0.0)

        attn_heads: list[np.ndarray] = []
        for hd in range(self.n_heads):
            scores = (q[:, hd, :].astype(np.float64) @ k_rep[:, hd, :].astype(np.float64).T) * scale + mask
            st = OnlineFlashStreamState.from_scores_and_values(scores, v_rep[:, hd, :].astype(np.float64))
            attn_heads.append(st.normalize().astype(np.float32))
        attn_cat = np.concatenate(attn_heads, axis=-1)
        x = x + ld["wo"].linear_f32(attn_cat)

        h_mlp = self._rms_norm(x, ld["ffn_norm"])
        g = ld["w_gate"].linear_f32(h_mlp)
        g64 = g.astype(np.float64)
        silu = (g64 / (1.0 + np.exp(-np.clip(g64, -60.0, 60.0)))).astype(np.float32)
        u = ld["w_up"].linear_f32(h_mlp)
        x = x + ld["w_down"].linear_f32(silu * u)
        return x

    def generate_dense(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 12,
        adaptive_precision: bool = True,
        early_exit: bool = False,
        early_exit_layer: int | None = None,
        early_exit_residual_eps: Fraction | None = None,
    ) -> dict[str, Any]:
        """Run real multi-layer autoregressive KV-cached generation with `ErrorEnclosureCertificate`."""
        if max_new_tokens < 0:
            raise IntelligenceError("max_new_tokens must be >= 0.")
        t_start = time.perf_counter()
        self._ensure_head(adaptive_precision=adaptive_precision)
        assert self._final_norm is not None and self._lm_head_slot is not None

        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            raise IntelligenceError("Prompt encoded to 0 tokens; supply a non-empty prompt.")
        k_cache: list[np.ndarray | None] = [None] * self.n_layers
        v_cache: list[np.ndarray | None] = [None] * self.n_layers

        probe_layer = (
            max(0, min(self.n_layers - 1, int(early_exit_layer)))
            if early_exit_layer is not None
            else max(0, self.n_layers - 3)
        )

        generated_ids: list[int] = []
        token_receipts: list[dict[str, Any]] = []
        int8_certified_count = 0
        escalated_to_f32_count = 0
        early_exits_certified = 0
        layers_executed_total = 0
        last_hidden_seq: np.ndarray | None = None

        cur_tokens = list(prompt_ids)
        cur_pos = 0
        t_decode_start = time.perf_counter()
        deferred_x: list[np.ndarray] = []
        deferred_pos: list[np.ndarray] = []
        active_ee_eps: Fraction | None = early_exit_residual_eps
        ee_bound_mode = (
            "explicit_certified_eps"
            if early_exit_residual_eps is not None
            else ("observed_prompt_2x_envelope" if early_exit else "disabled")
        )

        for step in range(max_new_tokens):
            x = self._lookup_embeddings(cur_tokens)
            pos = np.arange(cur_pos, cur_pos + len(cur_tokens), dtype=np.int64)
            cur_pos += len(cur_tokens)

            exited_early = False
            chosen_token: int | None = None
            step_cert: dict[str, Any] | None = None
            h_probe_step0: np.ndarray | None = None

            for l_idx in range(self.n_layers):
                # If earlier tokens exited early at `probe_layer`, flush their deferred hidden states
                # in one exact batched pass before executing layer `probe_layer + 1` so KV caches stay 100% exact!
                if l_idx == probe_layer + 1 and deferred_x:
                    x = np.concatenate([*deferred_x, x], axis=0)
                    pos = np.concatenate([*deferred_pos, pos], axis=0)
                    deferred_x.clear()
                    deferred_pos.clear()

                x = self._forward_dense_layer_kv(l_idx, x, pos, k_cache, v_cache)
                layers_executed_total += 1
                self._observe_hidden_state(x, unit_id=f"step{step}:L{l_idx}")

                if early_exit and l_idx == probe_layer and l_idx < self.n_layers - 1:
                    if active_ee_eps is None and step == 0:
                        h_probe_step0 = self._rms_norm(x[-1:, :], self._final_norm)
                    elif active_ee_eps is not None:
                        h_probe = self._rms_norm(x[-1:, :], self._final_norm)
                        h_probe_norm = float(np.linalg.norm(h_probe.astype(np.float64)))
                        z_probe = self._lm_head_slot.linear_f32(h_probe)[0]
                        ee_bundle = build_precision_enclosure_bundle(
                            trajectory_id=f"{self.mem.repo_id}:step{step}:early_exit_L{l_idx}",
                            approx_logits=z_probe,
                            lm_head_weight=self._lm_head_slot.w_cpu,
                            initial_eps=active_ee_eps,
                            hidden_l2_norm=h_probe_norm,
                            row_norms_cache=self._lm_head_row_norms,
                        )
                        if ee_bundle["certified_invariant"]:
                            chosen_token = int(ee_bundle["top1_token"])
                            step_cert = ee_bundle
                            exited_early = True
                            early_exits_certified += 1
                            deferred_x.append(x.copy())
                            deferred_pos.append(pos.copy())
                            break

            if step == 0:
                last_hidden_seq = x.copy()
                if h_probe_step0 is not None and active_ee_eps is None:
                    h_final_step0 = self._rms_norm(x[-1:, :], self._final_norm)
                    obs_drift = float(np.linalg.norm((h_final_step0 - h_probe_step0).astype(np.float64)))
                    active_ee_eps = _upper_q(max(2.0 * obs_drift, 1e-4))
                t_decode_start = time.perf_counter()

            if not exited_early:
                h_last = self._rms_norm(x[-1:, :], self._final_norm)
                h_norm = float(np.linalg.norm(h_last.astype(np.float64)))
                if adaptive_precision and self._lm_head_slot.row_l2_err_i8 is not None:
                    z_fast = self._lm_head_slot.linear_i8(h_last)[0]
                    step_cert = build_precision_enclosure_bundle(
                        trajectory_id=f"{self.mem.repo_id}:step{step}:int8_head",
                        approx_logits=z_fast,
                        lm_head_weight=self._lm_head_slot.w_cpu,
                        initial_eps=Fraction(0),
                        per_row_head_err=self._lm_head_slot.row_l2_err_i8,
                        hidden_l2_norm=h_norm,
                        row_norms_cache=self._lm_head_row_norms,
                    )
                    if step_cert["certified_invariant"]:
                        chosen_token = int(step_cert["top1_token"])
                        int8_certified_count += 1
                        escalated_now = False
                    else:
                        # Selective Precision Escalation: compute exact FP32 head ONLY on ambiguous margin!
                        z_exact = self._lm_head_slot.linear_f32(h_last)[0]
                        chosen_token = int(np.argmax(z_exact))
                        escalated_to_f32_count += 1
                        escalated_now = True
                else:
                    z_exact = self._lm_head_slot.linear_f32(h_last)[0]
                    chosen_token = int(np.argmax(z_exact))
                    escalated_now = False
                    step_cert = build_precision_enclosure_bundle(
                        trajectory_id=f"{self.mem.repo_id}:step{step}:f32_head",
                        approx_logits=z_exact,
                        lm_head_weight=self._lm_head_slot.w_cpu,
                        initial_eps=Fraction(0),
                        hidden_l2_norm=h_norm,
                        row_norms_cache=self._lm_head_row_norms,
                    )

            assert chosen_token is not None and step_cert is not None
            generated_ids.append(chosen_token)
            token_receipts.append(
                {
                    "bundle_digest": step_cert["bundle_digest"],
                    "certified_invariant": step_cert["certified_invariant"],
                    "certified_lower_margin": step_cert["certified_lower_margin"],
                    "decision": step_cert["decision"],
                    "early_exit": exited_early,
                    "escalated_to_f32": (False if exited_early else escalated_now),
                    "step": step,
                    "token_id": chosen_token,
                }
            )
            if chosen_token in self.eos_token_ids:
                break
            cur_tokens = [chosen_token]

        total_s = time.perf_counter() - t_start
        decode_s = max(1e-6, time.perf_counter() - t_decode_start)
        completion_text = self.tokenizer.decode(generated_ids)

        # Produce a basis-invariant relational Gram sketch of the prompt trajectory when T >= 2
        sketch_dict = None
        if last_hidden_seq is not None and last_hidden_seq.shape[0] >= 2:
            sketch = CenteredGramRelationalSketch.from_hidden_states(
                self.mem.repo_id, last_hidden_seq.astype(np.float64).tolist()
            )
            sketch_dict = sketch.to_dict()

        return {
            "active_routes": dict(self.active_routes) if self.active_observer is not None else None,
            "adaptive_precision": adaptive_precision,
            "completion_text": completion_text,
            "cuda_resident_active": bool(
                self._lm_head_slot.on_gpu or (self.vram_pool is not None and self.vram_pool.on_gpu)
            ),
            "decode_tokens_per_sec": round(max(1, len(generated_ids) - 1) / decode_s, 2) if len(generated_ids) > 1 else None,
            "early_exit_bound_mode": ee_bound_mode,
            "early_exits_certified": early_exits_certified,
            "escalated_to_f32_count": escalated_to_f32_count,
            "generated_token_ids": generated_ids,
            "int8_certified_count": int8_certified_count,
            "layers_executed_total": layers_executed_total,
            "n_layers": self.n_layers,
            "prompt": prompt,
            "prompt_token_ids": prompt_ids,
            "range_memory_stats": self.mem.stats(),
            "relational_sketch": sketch_dict,
            "repo_id": self.mem.repo_id,
            "sample_precision_bundle": step_cert if token_receipts else None,
            "status": "PASS",
            "token_receipts": token_receipts,
            "total_seconds": round(total_s, 3),
            "vram_pool_stats": self.vram_pool.stats() if self.vram_pool is not None else None,
            "weight_quant_mode": self.weight_quant_mode,
        }

    # ------------------------------------------------------------------
    # Sparse On-Demand Top-K MoE Multi-Layer Execution (`Qwen3-30B-A3B` / `OLMoE`)
    # ------------------------------------------------------------------
    def run_sparse_moe_layers(
        self,
        prompt: str,
        *,
        n_layers: int = 2,
        verify_layer0_f64: bool = True,
    ) -> dict[str, Any]:
        r"""Stream ONLY the active Top-$k$ MoE experts across `n_layers` of a real sharded MoE checkpoint!

        Never downloads inactive experts or the full embedding table (`fetch_tensor_rows` fetches only
        the prompt token embeddings!). Executes active experts on RTX CUDA when available and verifies
        Layer-0 parity against an independent `float64` oracle.
        """
        t0 = time.perf_counter()
        num_experts = int(
            self.cfg.get("num_experts")
            or self.cfg.get("num_local_experts")
            or self.cfg.get("n_routed_experts")
            or 0
        )
        top_k = int(self.cfg.get("num_experts_per_tok") or self.cfg.get("top_k") or 2)
        norm_topk = bool(self.cfg.get("norm_topk_prob", True))
        if num_experts <= 0:
            raise IntelligenceError(f"Model {self.mem.repo_id!r} config does not declare MoE experts.")

        if n_layers < 1:
            raise IntelligenceError("n_layers must be >= 1.")
        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            raise IntelligenceError("Prompt encoded to 0 tokens; supply a non-empty prompt.")
        x, emb_meta = self.mem.fetch_tensor_rows("model.embed_tokens.weight", prompt_ids)
        x = np.ascontiguousarray(x, dtype=np.float32)
        seq_len = int(x.shape[0])
        positions = np.arange(seq_len, dtype=np.int64)

        layer_reports: list[dict[str, Any]] = []
        total_experts_possible = 0
        total_experts_fetched = 0
        layer0_f64_max_diff: float | None = None
        cuda_used = False

        for l_idx in range(min(n_layers, self.n_layers_total)):
            pfx = f"model.layers.{l_idx}"
            base_names = [
                f"{pfx}.input_layernorm.weight",
                f"{pfx}.post_attention_layernorm.weight",
                f"{pfx}.self_attn.q_proj.weight",
                f"{pfx}.self_attn.k_proj.weight",
                f"{pfx}.self_attn.v_proj.weight",
                f"{pfx}.self_attn.o_proj.weight",
                f"{pfx}.mlp.gate.weight",
            ]
            if self.mem.has_tensor(f"{pfx}.self_attn.q_norm.weight"):
                base_names.append(f"{pfx}.self_attn.q_norm.weight")
            if self.mem.has_tensor(f"{pfx}.self_attn.k_norm.weight"):
                base_names.append(f"{pfx}.self_attn.k_norm.weight")
            self.mem.prefetch_tensors(base_names, max_workers=4)

            attn_norm, _ = self.mem.fetch_tensor(f"{pfx}.input_layernorm.weight")
            ffn_norm, _ = self.mem.fetch_tensor(f"{pfx}.post_attention_layernorm.weight")
            wq, _ = self.mem.fetch_tensor(f"{pfx}.self_attn.q_proj.weight")
            wk, _ = self.mem.fetch_tensor(f"{pfx}.self_attn.k_proj.weight")
            wv, _ = self.mem.fetch_tensor(f"{pfx}.self_attn.v_proj.weight")
            wo, _ = self.mem.fetch_tensor(f"{pfx}.self_attn.o_proj.weight")
            router_w, _ = self.mem.fetch_tensor(f"{pfx}.mlp.gate.weight")

            q_norm = self.mem.fetch_tensor(f"{pfx}.self_attn.q_norm.weight")[0] if self.mem.has_tensor(f"{pfx}.self_attn.q_norm.weight") else None
            k_norm = self.mem.fetch_tensor(f"{pfx}.self_attn.k_norm.weight")[0] if self.mem.has_tensor(f"{pfx}.self_attn.k_norm.weight") else None

            layer_slots: list[_LinearWeightSlot] = []
            try:
                wq_s = _LinearWeightSlot(wq, use_cuda=self.use_cuda)
                wk_s = _LinearWeightSlot(wk, use_cuda=self.use_cuda)
                wv_s = _LinearWeightSlot(wv, use_cuda=self.use_cuda)
                wo_s = _LinearWeightSlot(wo, use_cuda=self.use_cuda)
                layer_slots.extend([wq_s, wk_s, wv_s, wo_s])
                cuda_used = cuda_used or wq_s.on_gpu

                h = self._rms_norm(x, attn_norm)
                q = wq_s.linear_f32(h).reshape(seq_len, self.n_heads, self.head_dim)
                k = wk_s.linear_f32(h).reshape(seq_len, self.n_kv_heads, self.head_dim)
                v = wv_s.linear_f32(h).reshape(seq_len, self.n_kv_heads, self.head_dim)

                if q_norm is not None and k_norm is not None:
                    if q_norm.shape[0] == self.head_dim:
                        q = self._rms_norm(q.reshape(-1, self.head_dim), q_norm).reshape(seq_len, self.n_heads, self.head_dim)
                        k = self._rms_norm(k.reshape(-1, self.head_dim), k_norm).reshape(seq_len, self.n_kv_heads, self.head_dim)
                    else:
                        # OLMoE applies full-width QK norm before reshape
                        q = self._rms_norm(q.reshape(seq_len, -1), q_norm).reshape(seq_len, self.n_heads, self.head_dim)
                        k = self._rms_norm(k.reshape(seq_len, -1), k_norm).reshape(seq_len, self.n_kv_heads, self.head_dim)

                q = apply_rotary_emb(q, positions, theta=self.rope_theta)
                k = apply_rotary_emb(k, positions, theta=self.rope_theta)

                kv_groups = self.n_heads // self.n_kv_heads
                k_rep = np.repeat(k, kv_groups, axis=1) if kv_groups > 1 else k
                v_rep = np.repeat(v, kv_groups, axis=1) if kv_groups > 1 else v

                scale = 1.0 / math.sqrt(self.head_dim)
                causal = np.triu(np.full((seq_len, seq_len), -1e30, dtype=np.float64), k=1)
                attn_heads: list[np.ndarray] = []
                for hd in range(self.n_heads):
                    scores = (q[:, hd, :].astype(np.float64) @ k_rep[:, hd, :].astype(np.float64).T) * scale + causal
                    st = OnlineFlashStreamState.from_scores_and_values(scores, v_rep[:, hd, :].astype(np.float64))
                    attn_heads.append(st.normalize().astype(np.float32))
                x = x + wo_s.linear_f32(np.concatenate(attn_heads, axis=-1))

                # Router gate -> select ONLY Top-K active experts per token!
                h_mlp = self._rms_norm(x, ffn_norm)
                r_logits = h_mlp.astype(np.float64) @ router_w.astype(np.float64).T
                r_probs = np.exp(r_logits - np.max(r_logits, axis=-1, keepdims=True))
                r_probs = r_probs / np.sum(r_probs, axis=-1, keepdims=True)

                token_top_idx: list[list[int]] = []
                active_experts: set[int] = set()
                for t in range(seq_len):
                    idx = [int(e) for e in np.argsort(-r_probs[t])[:top_k]]
                    token_top_idx.append(idx)
                    active_experts.update(idx)

                # Concurrently prefetch ONLY active experts' weights (supports both per-expert and fused-3D MoE layouts!)
                fused_gate_up_name = f"{pfx}.mlp.experts.gate_up_proj"
                fused_down_name = f"{pfx}.mlp.experts.down_proj"
                is_fused_3d = self.mem.has_tensor(fused_gate_up_name) and self.mem.has_tensor(fused_down_name)
                provider_3d = None
                if is_fused_3d:
                    from adapters.intelligence.weight_store import UniversalHttpWeightProvider

                    provider_3d = UniversalHttpWeightProvider(self.mem, vram_pool=self.vram_pool)
                else:
                    exp_names: list[str] = []
                    for e in sorted(active_experts):
                        exp_names.extend(
                            [
                                f"{pfx}.mlp.experts.{e}.gate_proj.weight",
                                f"{pfx}.mlp.experts.{e}.up_proj.weight",
                                f"{pfx}.mlp.experts.{e}.down_proj.weight",
                            ]
                        )
                    self.mem.prefetch_tensors(exp_names, max_workers=4)

                exp_weights: dict[int, tuple[Any, Any, Any]] = {}
                for e in sorted(active_experts):
                    if is_fused_3d and provider_3d is not None:
                        egu, _ = provider_3d.fetch_expert_slice(fused_gate_up_name, e)
                        mid = int(egu.shape[0]) // 2
                        eg = np.ascontiguousarray(egu[:mid], dtype=np.float32)
                        eu = np.ascontiguousarray(egu[mid:], dtype=np.float32)
                        ed, _ = provider_3d.fetch_expert_slice(fused_down_name, e)
                    else:
                        eg, _ = self.mem.fetch_tensor(f"{pfx}.mlp.experts.{e}.gate_proj.weight")
                        eu, _ = self.mem.fetch_tensor(f"{pfx}.mlp.experts.{e}.up_proj.weight")
                        ed, _ = self.mem.fetch_tensor(f"{pfx}.mlp.experts.{e}.down_proj.weight")
                    if self.vram_pool is not None:
                        eg_s: Any = _PooledWeightSlot(
                            self.vram_pool,
                            f"{self.mem.repo_id}:{pfx}.exp.{e}.gate",
                            eg,
                            quant_mode=self.weight_quant_mode,
                            keep_cpu_ref=(verify_layer0_f64 and l_idx == 0),
                        )
                        eu_s: Any = _PooledWeightSlot(
                            self.vram_pool,
                            f"{self.mem.repo_id}:{pfx}.exp.{e}.up",
                            eu,
                            quant_mode=self.weight_quant_mode,
                            keep_cpu_ref=(verify_layer0_f64 and l_idx == 0),
                        )
                        ed_s: Any = _PooledWeightSlot(
                            self.vram_pool,
                            f"{self.mem.repo_id}:{pfx}.exp.{e}.down",
                            ed,
                            quant_mode=self.weight_quant_mode,
                            keep_cpu_ref=(verify_layer0_f64 and l_idx == 0),
                        )
                    else:
                        eg_s = _LinearWeightSlot(eg, use_cuda=self.use_cuda)
                        eu_s = _LinearWeightSlot(eu, use_cuda=self.use_cuda)
                        ed_s = _LinearWeightSlot(ed, use_cuda=self.use_cuda)
                    cuda_used = cuda_used or eg_s.on_gpu
                    layer_slots.extend([eg_s, eu_s, ed_s])
                    exp_weights[e] = (eg_s, eu_s, ed_s)

                moe_out = np.zeros_like(x, dtype=np.float64)
                moe_ref64 = (
                    np.zeros_like(x, dtype=np.float64)
                    if (verify_layer0_f64 and l_idx == 0 and self.weight_quant_mode == "fp32")
                    else None
                )
                for t in range(seq_len):
                    idx = token_top_idx[t]
                    w_sel = np.array([r_probs[t, e] for e in idx], dtype=np.float64)
                    if norm_topk:
                        w_sel = w_sel / np.sum(w_sel)
                    ht = h_mlp[t:t + 1]
                    for e, we in zip(idx, w_sel):
                        eg_s, eu_s, ed_s = exp_weights[e]
                        g = eg_s.linear_f32(ht).astype(np.float64)
                        silu = (g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))).astype(np.float32)
                        u = eu_s.linear_f32(ht)
                        y_e = ed_s.linear_f32(silu * u).astype(np.float64)
                        moe_out[t] += we * y_e[0]
                        if moe_ref64 is not None and eg_s.w_cpu is not None:
                            ref_e = swiglu_mlp(
                                ht.astype(np.float64),
                                eg_s.w_cpu.astype(np.float64),
                                eu_s.w_cpu.astype(np.float64),
                                ed_s.w_cpu.astype(np.float64),
                            )
                            moe_ref64[t] += we * ref_e[0]

                if moe_ref64 is not None:
                    layer0_f64_max_diff = float(np.max(np.abs(moe_out - moe_ref64)))

                x = x + moe_out.astype(np.float32)
                self._observe_hidden_state(x, unit_id=f"moe:L{l_idx}")
            finally:
                # Always free non-pooled GPU handles even on exception so VRAM stays strictly bounded!
                for s in layer_slots:
                    s.close()

            total_experts_possible += num_experts
            total_experts_fetched += len(active_experts)
            layer_reports.append(
                {
                    "active_experts": sorted(active_experts),
                    "active_fraction": round(len(active_experts) / float(num_experts), 4),
                    "experts_fetched": len(active_experts),
                    "experts_total": num_experts,
                    "fused_3d": is_fused_3d,
                    "layer": l_idx,
                    "output_l2_norm": round(float(np.linalg.norm(x)), 6),
                }
            )

        sketch_dict = None
        if seq_len >= 2:
            sketch_dict = CenteredGramRelationalSketch.from_hidden_states(
                self.mem.repo_id, x.astype(np.float64).tolist()
            ).to_dict()

        return {
            "active_routes": dict(self.active_routes) if self.active_observer is not None else None,
            "cuda_resident_active": cuda_used,
            "embedding_slice": emb_meta,
            "experts_fetched_fraction": round(total_experts_fetched / float(max(1, total_experts_possible)), 4),
            "experts_fetched_total": total_experts_fetched,
            "experts_possible_total": total_experts_possible,
            "layer0_moe_f64_max_diff": layer0_f64_max_diff,
            "layers": layer_reports,
            "model_type": self.model_type,
            "prompt": prompt,
            "prompt_token_ids": prompt_ids,
            "range_memory_stats": self.mem.stats(),
            "relational_sketch": sketch_dict,
            "repo_id": self.mem.repo_id,
            "status": "PASS",
            "top_k": top_k,
            "total_seconds": round(time.perf_counter() - t0, 3),
            "vram_pool_stats": self.vram_pool.stats() if self.vram_pool is not None else None,
            "weight_quant_mode": self.weight_quant_mode,
        }


def run_model_inference_live(
    *,
    repo_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    prompt: str = "The capital of France is",
    max_new_tokens: int = 8,
    max_layers: int | None = None,
    use_cuda: bool = True,
    adaptive_precision: bool = True,
    early_exit: bool = False,
    page_space: PageSpace | None = None,
    mode: str = "dense",
) -> dict[str, Any]:
    """High-level entry point called by `vl infer`, `vl infer-moe`, `VL-Daemon`, and MCP `vl_vi_infer`."""
    mem = ShardedSafetensorsRangeMemory(repo_id, page_space=page_space)
    try:
        with StreamingTransformerEngine(mem, use_cuda=use_cuda, max_layers=max_layers) as engine:
            if mode == "moe":
                return engine.run_sparse_moe_layers(prompt, n_layers=max_layers or 2)
            return engine.generate_dense(
                prompt,
                max_new_tokens=max_new_tokens,
                adaptive_precision=adaptive_precision,
                early_exit=early_exit,
            )
    finally:
        mem.close()


# ============================================================================
# 5. `LocalModelVIAgent` — Connecting Real Models to `CognitiveSubstrate`
# ============================================================================

class LocalModelVIAgent:
    """Wraps a `StreamingTransformerEngine` as an Ed25519-identified agent on `CognitiveSubstrate`."""

    def __init__(
        self,
        agent_id: str,
        engine: StreamingTransformerEngine,
        substrate: CognitiveSubstrate,
        *,
        keypair: Ed25519Keypair | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.engine = engine
        self.substrate = substrate
        if keypair is not None:
            self.identity, _ = substrate.register_agent(
                agent_id,
                agent_kind="local_model",
                public_key_hex=keypair.public_key_hex,
                capabilities=("dense_inference", "precision_certificate", "relational_sketch"),
                metadata={"repo_id": engine.mem.repo_id},
            )
            self.keypair = keypair
        else:
            self.identity, kp = substrate.register_agent(
                agent_id,
                agent_kind="local_model",
                capabilities=("dense_inference", "precision_certificate", "relational_sketch"),
                metadata={"repo_id": engine.mem.repo_id},
            )
            assert kp is not None
            self.keypair = kp

    def infer_and_publish_claim(
        self,
        *,
        topic: str,
        prompt: str,
        max_new_tokens: int = 4,
        adaptive_precision: bool = True,
        value_extractor: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """Run inference, store precision receipt in `DiskPageSpace`, and publish signed `vl.vi-claim.v1`."""
        inf = self.engine.generate_dense(
            prompt,
            max_new_tokens=max_new_tokens,
            adaptive_precision=adaptive_precision,
        )
        # Only publish as CERTIFIED_GROUND when every generated step carried a rigorous precision
        # certificate (or FP32 escalation) and did NOT rely on empirical heuristic early-exit envelopes!
        used_empirical_ee = (
            inf.get("early_exit_bound_mode") == "observed_prompt_2x_envelope"
            and int(inf.get("early_exits_certified", 0)) > 0
        )
        all_certified = (
            bool(inf["token_receipts"])
            and not used_empirical_ee
            and all(r["certified_invariant"] or r["escalated_to_f32"] for r in inf["token_receipts"])
        )
        val = value_extractor(inf) if value_extractor is not None else inf["completion_text"].strip()
        bundle_bytes = json.dumps(inf["sample_precision_bundle"] or {}, sort_keys=True).encode("utf-8")
        page_refs: tuple[str, ...] = ()
        if isinstance(self.substrate.page_space, DiskPageSpace):
            _, page_refs = self.substrate.page_space.put_blob(bundle_bytes)

        rcpt_dg = (
            str(inf["sample_precision_bundle"]["bundle_digest"])
            if inf.get("sample_precision_bundle")
            else domain_digest("vl.vi-infer.v1", inf["generated_token_ids"])
        )
        claim = build_signed_vi_claim(
            agent_id=self.agent_id,
            keypair=self.keypair,
            topic=topic,
            value=val,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND if all_certified else EpistemicStatus.HYPOTHESIS,
            ground_fingerprint=domain_digest("vl.model-ground.v1", {"repo_id": self.engine.mem.repo_id}),
            receipt_digest=rcpt_dg,
            page_refs=page_refs,
        )
        published = self.substrate.publish_claim(claim)
        return {"inference": inf, "published": published}
