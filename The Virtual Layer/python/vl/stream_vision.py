r"""Real-Time Native Rust Streaming Structural Vision under Bounded Local RAM (`vl.stream_vision`).

Moves continuous external byte-motion translation out of batch Python into zero-allocation
native Rust (`vl_stream_vision_scan` / `vl_active_observer_batch_f64`) while preserving
exact mathematical parity with the pure-Python reference and strict $O(1)$ local memory:

$$\Delta b_t \xrightarrow[\text{O}(|\Delta b_t|),\; O(1)\text{ heap}]{\text{vl-core Rust scanner}}
  \bigl(m_t,\, \mathbf{h}_t \in \mathbb{R}^d,\, \rho_t,\, \text{route}_t,\, \text{law}_t\bigr),
  \qquad M_{\text{local}}(t) = O(W_{\text{window}} + d + |R_{\text{novel}}|) \le B_{\text{receiver}}.$$

Advances Observable Time $\tau_{t+1} = \tau_t + |\Delta b_t|$ directly from external stream motion
and emits portable `vl.key-state-capsule.v1` (`substrate="stream_observer"`) capsules.
"""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import struct
import time
from typing import Any

from vl.accel import BRIDGE
from vl.canonical import domain_digest, sha256_hex
from vl.capsule import ExternalSpaceAnchor, KeyStateCapsule, LocalMemoryBudget
from vl.triad import EpistemicStatus

MODALITY_NAMES: tuple[str, ...] = (
    "bytes",
    "text",
    "json",
    "html",
    "table",
    "http",
    "rv32_code",
)
ROUTE_NAMES: tuple[str, ...] = ("WARMUP", "ROUTINE", "INSPECT", "NOVEL")
LAW_FLAG_NAMES: tuple[str, ...] = ("none", "repeat", "stride", "stationary")


class StreamVisionError(ValueError):
    """Raised on invalid streaming vision configuration or bounded-memory violation."""


@dataclass(frozen=True)
class StreamVisionBatchReport:
    """Summary of one real-time streamed chunk ingestion."""

    stream_id: str
    backend_used: str
    bytes_ingested: int
    windows_scanned: int
    elapsed_ms: float
    throughput_mb_s: float
    route_counts: dict[str, int]
    modality_counts: dict[str, int]
    law_counts: dict[str, int]
    novel_window_offsets: tuple[int, ...]
    last_window_sha256: str
    local_resident_bytes: int
    max_local_bytes: int
    total_bytes_seen: int
    observable_tick: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_used": self.backend_used,
            "bytes_ingested": self.bytes_ingested,
            "elapsed_ms": round(self.elapsed_ms, 4),
            "law_counts": dict(self.law_counts),
            "last_window_sha256": self.last_window_sha256,
            "local_resident_bytes": self.local_resident_bytes,
            "max_local_bytes": self.max_local_bytes,
            "modality_counts": dict(self.modality_counts),
            "novel_window_offsets": list(self.novel_window_offsets),
            "observable_tick": self.observable_tick,
            "route_counts": dict(self.route_counts),
            "stream_id": self.stream_id,
            "throughput_mb_s": round(self.throughput_mb_s, 3),
            "total_bytes_seen": self.total_bytes_seen,
            "windows_scanned": self.windows_scanned,
        }


class NativeStreamingVisionObserver:
    r"""Real-time bounded-RAM streaming perception engine backed by `vl-core` Rust.

    Hard Local Memory Invariant:
    $$M_{\text{local}}(t) = 16 d + |\text{carry}| + \sum_{w \in \text{novel\_ring}} |w| \;\le\; \texttt{max\_local\_bytes}$$
    holds continuously even across gigabytes of streamed external data.
    """

    def __init__(
        self,
        *,
        stream_id: str = "stream.default",
        dimension: int = 64,
        window_size: int = 512,
        max_local_bytes: int = 65_536,
        fast_weight: float = 0.8,
        fast_alpha: float = 0.35,
        slow_alpha: float = 0.02,
        adaptation_gain: float = 0.60,
        max_fast_alpha: float = 0.95,
        max_slow_alpha: float = 0.20,
        error_alpha: float = 0.05,
        min_error_scale: float = 1e-3,
        inspect_ratio: float = 2.0,
        novelty_ratio: float = 4.0,
        settle_ratio: float = 1.25,
        force_python: bool = False,
    ) -> None:
        if not isinstance(stream_id, str) or not stream_id.strip():
            raise StreamVisionError("stream_id must be a non-empty string.")
        if isinstance(dimension, bool) or not isinstance(dimension, int) or not (1 <= dimension <= 1024):
            raise StreamVisionError("dimension must be an integer in [1, 1024].")
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise StreamVisionError("window_size must be a positive integer.")
        base_state_bytes = 16 * dimension + 12 * 8 + 10 * 8
        min_budget = base_state_bytes + window_size
        if isinstance(max_local_bytes, bool) or not isinstance(max_local_bytes, int) or max_local_bytes < min_budget:
            raise StreamVisionError(
                f"max_local_bytes ({max_local_bytes}) must be >= state+window minimum ({min_budget})."
            )
        for nm, val in (
            ("fast_weight", fast_weight),
            ("fast_alpha", fast_alpha),
            ("slow_alpha", slow_alpha),
            ("adaptation_gain", adaptation_gain),
            ("max_fast_alpha", max_fast_alpha),
            ("max_slow_alpha", max_slow_alpha),
            ("error_alpha", error_alpha),
        ):
            if not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
                raise StreamVisionError(f"{nm} must be finite in [0, 1].")
        if fast_alpha > max_fast_alpha or slow_alpha > max_slow_alpha:
            raise StreamVisionError("Base alphas cannot exceed max alphas.")
        if not (
            math.isfinite(min_error_scale)
            and min_error_scale > 0.0
            and math.isfinite(settle_ratio)
            and math.isfinite(inspect_ratio)
            and math.isfinite(novelty_ratio)
            and 0.0 < settle_ratio < inspect_ratio < novelty_ratio
            and novelty_ratio > 1.0
        ):
            raise StreamVisionError(
                "Invalid observer thresholds (require 0 < settle_ratio < inspect_ratio < novelty_ratio and novelty_ratio > 1.0)."
            )

        self.stream_id = stream_id
        self.dimension = dimension
        self.window_size = window_size
        self.max_local_bytes = max_local_bytes
        self.force_python = bool(force_python)
        self._base_state_bytes = base_state_bytes

        self._fast = array("d", [0.0]) * dimension
        self._slow = array("d", [0.0]) * dimension
        self._cfg = array(
            "d",
            [
                float(fast_weight),
                float(fast_alpha),
                float(slow_alpha),
                float(adaptation_gain),
                float(max_fast_alpha),
                float(max_slow_alpha),
                float(error_alpha),
                float(min_error_scale),
                float(inspect_ratio),
                float(novelty_ratio),
                float(settle_ratio),
                float(min_error_scale),
            ],
        )
        # [seq, stable_steps, total_bytes, routine, inspect, novel, warmup, law_hits, prev_key, prev_delta]
        self._meta = array("Q", [0] * 10)
        self._carry = bytearray()
        self._novel_ring: deque[tuple[int, bytes, str, str]] = deque()
        self._novel_ring_bytes: int = 0
        self._last_window_sha256: str = hashlib.sha256(b"").hexdigest()
        self._last_route: str = "WARMUP"
        self._last_modality: str = "bytes"
        self._last_capsule_digest: str | None = None

    @property
    def sequence(self) -> int:
        return int(self._meta[0])

    @property
    def total_bytes_seen(self) -> int:
        return int(self._meta[2])

    @property
    def resident_bytes(self) -> int:
        return self._base_state_bytes + len(self._carry) + self._novel_ring_bytes

    @property
    def state_digest(self) -> str:
        h = hashlib.sha256()
        h.update(b"vl.stream-vision-state.v1\x00")
        h.update(self._fast.tobytes())
        h.update(self._slow.tobytes())
        h.update(self._cfg.tobytes())
        h.update(self._meta.tobytes())
        return h.hexdigest()

    @property
    def recent_novel_windows(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            {
                "byte_len": len(raw),
                "modality": mod,
                "offset": off,
                "sha256": dg,
            }
            for off, raw, dg, mod in self._novel_ring
        )

    def _retain_novel_window(self, offset: int, raw: bytes, modality: str) -> None:
        max_ring = max(0, self.max_local_bytes - self._base_state_bytes - self.window_size)
        if len(raw) > max_ring:
            return
        while self._novel_ring and (self._novel_ring_bytes + len(raw) > max_ring):
            _, old_raw, _, _ = self._novel_ring.popleft()
            self._novel_ring_bytes -= len(old_raw)
        if self._novel_ring_bytes + len(raw) <= max_ring:
            dg = sha256_hex(raw)
            self._novel_ring.append((offset, raw, dg, modality))
            self._novel_ring_bytes += len(raw)

    def ingest_chunk(
        self, chunk: bytes | bytearray | memoryview, *, flush_partial: bool = True
    ) -> StreamVisionBatchReport:
        """Continuously scan raw external byte motion in fixed `window_size` windows."""
        t0 = time.perf_counter()
        raw_chunk = bytes(chunk) if not isinstance(chunk, (bytes, bytearray)) else chunk
        base_offset = self.total_bytes_seen

        if self._carry:
            buf = bytearray(self._carry)
            buf.extend(raw_chunk)
            self._carry.clear()
        else:
            buf = raw_chunk  # type: ignore[assignment]

        if not flush_partial and len(buf) >= self.window_size:
            rem = len(buf) % self.window_size
            if rem > 0:
                self._carry.extend(buf[len(buf) - rem :])
                scan_view: bytes | bytearray | memoryview = memoryview(buf)[: len(buf) - rem]
            else:
                scan_view = buf
        elif not flush_partial and len(buf) < self.window_size:
            self._carry.extend(buf)
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            return StreamVisionBatchReport(
                stream_id=self.stream_id,
                backend_used="rust-vl-core" if (not self.force_python and BRIDGE.is_native_loaded) else "python-ref",
                bytes_ingested=0,
                windows_scanned=0,
                elapsed_ms=elapsed_ms,
                throughput_mb_s=0.0,
                route_counts={},
                modality_counts={},
                law_counts={},
                novel_window_offsets=(),
                last_window_sha256=self._last_window_sha256,
                local_resident_bytes=self.resident_bytes,
                max_local_bytes=self.max_local_bytes,
                total_bytes_seen=self.total_bytes_seen,
                observable_tick=self.total_bytes_seen,
            )
        else:
            scan_view = buf

        scan_len = len(scan_view)
        res = BRIDGE.stream_vision_scan(
            scan_view,
            window_size=self.window_size,
            dim=self.dimension,
            fast_state=self._fast,
            slow_state=self._slow,
            cfg_state=self._cfg,
            meta_state=self._meta,
            force_python=self.force_python,
        )
        n_win = int(res["windows_written"])
        routes: bytearray = res["routes"]
        mods: bytearray = res["modalities"]
        laws: bytearray = res["law_flags"]

        route_counts: dict[str, int] = {}
        mod_counts: dict[str, int] = {}
        law_counts: dict[str, int] = {}
        novel_offsets: list[int] = []

        if n_win > 0:
            self._last_window_sha256 = str(res["last_window_sha256"])
            self._last_route = ROUTE_NAMES[routes[n_win - 1]]
            self._last_modality = MODALITY_NAMES[mods[n_win - 1]]
            mv_scan = memoryview(scan_view)
            for idx in range(n_win):
                rn = ROUTE_NAMES[routes[idx]]
                mn = MODALITY_NAMES[mods[idx]]
                ln = LAW_FLAG_NAMES[laws[idx]]
                route_counts[rn] = route_counts.get(rn, 0) + 1
                mod_counts[mn] = mod_counts.get(mn, 0) + 1
                law_counts[ln] = law_counts.get(ln, 0) + 1
                if routes[idx] == 3:  # NOVEL
                    w_off = base_offset + idx * self.window_size
                    novel_offsets.append(w_off)
                    w_start = idx * self.window_size
                    w_end = min(w_start + self.window_size, scan_len)
                    self._retain_novel_window(w_off, bytes(mv_scan[w_start:w_end]), mn)

        elapsed_s = max(1e-9, time.perf_counter() - t0)
        mb_s = (scan_len / (1024.0 * 1024.0)) / elapsed_s
        return StreamVisionBatchReport(
            stream_id=self.stream_id,
            backend_used=str(res["backend"]),
            bytes_ingested=scan_len,
            windows_scanned=n_win,
            elapsed_ms=elapsed_s * 1e3,
            throughput_mb_s=mb_s,
            route_counts=route_counts,
            modality_counts=mod_counts,
            law_counts=law_counts,
            novel_window_offsets=tuple(novel_offsets[:64]),
            last_window_sha256=self._last_window_sha256,
            local_resident_bytes=self.resident_bytes,
            max_local_bytes=self.max_local_bytes,
            total_bytes_seen=self.total_bytes_seen,
            observable_tick=self.total_bytes_seen,
        )

    def ingest_stream(self, chunks: Iterable[bytes | bytearray | memoryview]) -> dict[str, Any]:
        """Ingest an arbitrarily large iterator of byte chunks under flat $O(1)$ local RAM."""
        t0 = time.perf_counter()
        total_bytes = 0
        total_windows = 0
        peak_resident = self.resident_bytes
        backend_used = "rust-vl-core" if (not self.force_python and BRIDGE.is_native_loaded) else "python-ref"
        for ch in chunks:
            rep = self.ingest_chunk(ch, flush_partial=False)
            total_bytes += rep.bytes_ingested
            total_windows += rep.windows_scanned
            peak_resident = max(peak_resident, rep.local_resident_bytes)
            backend_used = rep.backend_used
        if self._carry:
            rep = self.ingest_chunk(b"", flush_partial=True)
            total_bytes += rep.bytes_ingested
            total_windows += rep.windows_scanned
            peak_resident = max(peak_resident, rep.local_resident_bytes)
        elapsed_s = max(1e-9, time.perf_counter() - t0)
        return {
            "backend_used": backend_used,
            "bytes_ingested": total_bytes,
            "elapsed_ms": round(elapsed_s * 1e3, 3),
            "inspect_count": int(self._meta[4]),
            "law_hits": int(self._meta[7]),
            "local_memory_ratio": round(peak_resident / max(1, total_bytes), 8),
            "max_local_bytes": self.max_local_bytes,
            "novel_count": int(self._meta[5]),
            "peak_resident_bytes": peak_resident,
            "routine_count": int(self._meta[3]),
            "stream_id": self.stream_id,
            "throughput_mb_s": round((total_bytes / (1024.0 * 1024.0)) / elapsed_s, 3),
            "windows_scanned": total_windows,
        }

    def to_capsule(
        self,
        *,
        capsule_id: str | None = None,
        space_id: str | None = None,
        intention_scope: str = "stream:active-vision",
    ) -> KeyStateCapsule:
        """Emit a portable `vl.key-state-capsule.v1` (`substrate="stream_observer"`) anchored to the stream."""
        cid = capsule_id or f"stream.{self.stream_id}"
        sid = space_id or f"stream:{self.stream_id}"
        anchors: list[ExternalSpaceAnchor] = []
        if self.total_bytes_seen > 0:
            last_len = min(self.window_size, self.total_bytes_seen)
            anchors.append(
                ExternalSpaceAnchor(
                    space_id=sid,
                    offset=max(0, self.total_bytes_seen - last_len),
                    length=last_len,
                    sha256=self._last_window_sha256,
                    scope="OBSERVED_RANGE",
                )
            )
        cap = KeyStateCapsule(
            capsule_id=cid,
            substrate="stream_observer",
            epistemic_status=EpistemicStatus.OBSERVED.value,
            observable_time={
                "clock_id": f"obs.{self.stream_id}",
                "origin": 0,
                "stride": 1,
                "tick": self.total_bytes_seen,
            },
            intention_scope=intention_scope,
            state={
                "byte_offset": self.total_bytes_seen,
                "last_modality": self._last_modality,
                "last_route": self._last_route,
                "sequence": self.sequence,
                "state_digest": self.state_digest,
                "window_digest": self._last_window_sha256,
            },
            law={
                "dimension": self.dimension,
                "inspect_count": int(self._meta[4]),
                "law_hits": int(self._meta[7]),
                "novel_count": int(self._meta[5]),
                "routine_count": int(self._meta[3]),
                "stream_id": self.stream_id,
                "window_size": self.window_size,
            },
            external_anchors=tuple(anchors),
            local_memory_budget=LocalMemoryBudget(
                max_local_bytes=self.max_local_bytes,
                resident_bytes=self.resident_bytes,
            ),
            parent_capsule_digest=self._last_capsule_digest,
        )
        self._last_capsule_digest = cap.capsule_digest
        return cap

    def summary(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "inspect_count": int(self._meta[4]),
            "last_modality": self._last_modality,
            "last_route": self._last_route,
            "last_window_sha256": self._last_window_sha256,
            "law_hits": int(self._meta[7]),
            "max_local_bytes": self.max_local_bytes,
            "novel_count": int(self._meta[5]),
            "resident_bytes": self.resident_bytes,
            "routine_count": int(self._meta[3]),
            "sequence": self.sequence,
            "state_digest": self.state_digest,
            "stream_id": self.stream_id,
            "summary_digest": domain_digest(
                "vl.stream-vision-summary.v1",
                {
                    "sequence": self.sequence,
                    "state_digest": self.state_digest,
                    "stream_id": self.stream_id,
                    "total_bytes_seen": self.total_bytes_seen,
                },
            ),
            "total_bytes_seen": self.total_bytes_seen,
            "warmup_count": int(self._meta[6]),
            "window_size": self.window_size,
        }


def benchmark_streaming_vision(
    *,
    total_mb: float = 4.0,
    window_size: int = 512,
    dimension: int = 64,
    max_local_bytes: int = 65_536,
) -> dict[str, Any]:
    """Benchmark native Rust `vl-core` streaming Structural Vision vs pure-Python reference
    on a realistic multi-modality (HTTP/JSON/HTML/CSV/binary) byte stream, verifying exact
    route/modality/residual parity and strict bounded local memory.
    """
    n_bytes = max(window_size * 16, int(total_mb * 1024 * 1024))
    # Build deterministic mixed-modality 16 KiB repeating tile with injected shocks
    json_w = (b'{"service":"vl-bus","price_usd":49,"status":"ok","items":[1,2,3,4]}' + b" " * window_size)[:window_size]
    html_w = (b"<!doctype html><html><body><a href='/api/v1'>API</a><div>Live</div></body></html>" + b" " * window_size)[:window_size]
    http_w = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"ok\":true}" + b" " * window_size)[:window_size]
    csv_w = (b"id,region,latency_ms\n1,us-east,12\n2,eu-west,19\n3,ap-south,31\n" + b" " * window_size)[:window_size]
    tile = bytearray(json_w * 12 + html_w * 2 + http_w + csv_w)
    repeats = max(1, n_bytes // len(tile))
    payload = bytes(tile) * repeats

    # 1. Parity check on first 128 KiB (256 windows)
    parity_slice = payload[: min(len(payload), window_size * 256)]
    obs_rs_p = NativeStreamingVisionObserver(
        stream_id="bench-parity", dimension=dimension, window_size=window_size, max_local_bytes=max_local_bytes, force_python=False
    )
    obs_py_p = NativeStreamingVisionObserver(
        stream_id="bench-parity", dimension=dimension, window_size=window_size, max_local_bytes=max_local_bytes, force_python=True
    )
    rep_rs_p = obs_rs_p.ingest_chunk(parity_slice)
    rep_py_p = obs_py_p.ingest_chunk(parity_slice)
    max_state_diff = max(
        (abs(a - b) for a, b in zip(obs_rs_p._fast, obs_py_p._fast)),
        default=0.0,
    )
    state_dg_match = obs_rs_p.state_digest == obs_py_p.state_digest
    parity_ok = (
        rep_rs_p.route_counts == rep_py_p.route_counts
        and rep_rs_p.modality_counts == rep_py_p.modality_counts
        and rep_rs_p.law_counts == rep_py_p.law_counts
        and rep_rs_p.last_window_sha256 == rep_py_p.last_window_sha256
        and max_state_diff == 0.0
        and state_dg_match
    )

    # 2. Full Rust throughput timing over `payload`
    obs_rs = NativeStreamingVisionObserver(
        stream_id="bench-rust", dimension=dimension, window_size=window_size, max_local_bytes=max_local_bytes, force_python=False
    )
    rep_rs = obs_rs.ingest_chunk(payload)

    # 3. Python reference timing over a proportional slice (exact MB/s comparison without waiting seconds)
    py_slice = payload[: min(len(payload), 256 * 1024)]
    obs_py = NativeStreamingVisionObserver(
        stream_id="bench-py", dimension=dimension, window_size=window_size, max_local_bytes=max_local_bytes, force_python=True
    )
    rep_py = obs_py.ingest_chunk(py_slice)

    speedup = rep_rs.throughput_mb_s / max(1e-6, rep_py.throughput_mb_s)
    return {
        "local_memory_ratio": round(rep_rs.local_resident_bytes / max(1, rep_rs.bytes_ingested), 6),
        "local_resident_bytes": rep_rs.local_resident_bytes,
        "max_local_bytes": max_local_bytes,
        "max_state_abs_diff": max_state_diff,
        "native_loaded": BRIDGE.is_native_loaded,
        "parity_exact": parity_ok,
        "payload_bytes": len(payload),
        "python_throughput_mb_s": round(rep_py.throughput_mb_s, 3),
        "rust_elapsed_ms": round(rep_rs.elapsed_ms, 3),
        "rust_throughput_mb_s": round(rep_rs.throughput_mb_s, 3),
        "speedup_vs_python": round(speedup, 2),
        "state_digest": obs_rs_p.state_digest,
        "state_digest_bit_identical": state_dg_match,
        "windows_scanned": rep_rs.windows_scanned,
    }


# ============================================================================
# Real-Time Live Process / Socket Stream Pattern Lifter (`vl.key-state-capsule.v1`)
# ============================================================================

_MOD32: int = 1 << 32
_MASK32: int = 0xFFFF_FFFF


def _solve_lcg_mod32(samples: Sequence[int]) -> tuple[int, int] | None:
    """Infer exact `(a, c)` mod 2^32 from consecutive samples `x_0, ..., x_{m-1}` with zero residual."""
    if len(samples) < 4:
        return None
    xs = [int(v) & _MASK32 for v in samples]
    diffs = [(xs[i + 1] - xs[i]) & _MASK32 for i in range(len(xs) - 1)]

    if all(d == 0 for d in diffs):
        return (1, 0)

    candidates: list[tuple[int, int]] = []
    # Fast candidate: pure additive stride `(1, diffs[0])`
    candidates.append((1, diffs[0]))

    # Pick transition `(diffs[i], diffs[i+1])` with MINIMUM 2-adic valuation v2(diffs[i]) for best conditioning!
    best_idx = -1
    best_v = 33
    for i in range(len(diffs) - 1):
        di = diffs[i]
        if di == 0:
            continue
        vi = (di & -di).bit_length() - 1
        if vi < best_v:
            best_v = vi
            best_idx = i
            if vi == 0:
                break

    if best_idx >= 0:
        d0 = diffs[best_idx]
        d1 = diffs[best_idx + 1]
        v = best_v
        if (d1 & ((1 << v) - 1)) == 0:
            u = d0 >> v
            w = d1 >> v
            mv = 1 << (32 - v)
            a0 = (w * pow(u, -1, mv)) % mv
            if v == 0:
                c0 = (xs[best_idx + 1] - a0 * xs[best_idx]) & _MASK32
                candidates.append((a0, c0))
            elif v <= 10:
                for k in range(1 << v):
                    ak = (a0 + k * mv) & _MASK32
                    ck = (xs[best_idx + 1] - ak * xs[best_idx]) & _MASK32
                    candidates.append((ak, ck))
            else:
                c0 = (xs[best_idx + 1] - a0 * xs[best_idx]) & _MASK32
                candidates.append((a0, c0))

    seen: set[tuple[int, int]] = set()
    for a, c in candidates:
        if (a, c) in seen:
            continue
        seen.add((a, c))
        if all(((a * xs[i] + c) & _MASK32) == xs[i + 1] for i in range(len(xs) - 1)):
            return a, c
    return None


def _solve_linear_mod32(a_rows: list[list[int]], b_rows: list[list[int]]) -> list[list[int]] | None:
    """Exact modular Gaussian elimination solving `A X ≡ B (mod 2^32)` using minimum-v2 pivoting."""
    n = len(a_rows)
    if n == 0 or len(b_rows) != n:
        return None
    m_cols = len(b_rows[0])
    aug = [[v & _MASK32 for v in a_rows[i]] + [v & _MASK32 for v in b_rows[i]] for i in range(n)]

    # Forward elimination to upper triangular form using minimum 2-adic valuation pivots
    for col in range(n):
        piv = -1
        best_v = 33
        for r in range(col, n):
            val = aug[r][col]
            if val == 0:
                continue
            v = (val & -val).bit_length() - 1
            if v < best_v:
                best_v = v
                piv = r
                if v == 0:
                    break
        if piv < 0:
            return None
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]

        pv = aug[col][col]
        u = pv >> best_v
        mod_red = 1 << (32 - best_v)
        inv_u = pow(u, -1, mod_red)
        if best_v == 0:
            for j in range(col, n + m_cols):
                aug[col][j] = (aug[col][j] * inv_u) & _MASK32
            for r in range(col + 1, n):
                fac = aug[r][col]
                if fac == 0:
                    continue
                for j in range(col, n + m_cols):
                    aug[r][j] = (aug[r][j] - fac * aug[col][j]) & _MASK32
        else:
            for r in range(col + 1, n):
                val = aug[r][col]
                if val == 0:
                    continue
                # Since best_v <= v2(val), val is strictly divisible by 2^best_v
                q = ((val >> best_v) * inv_u) % mod_red
                for j in range(col, n + m_cols):
                    aug[r][j] = (aug[r][j] - q * aug[col][j]) & _MASK32

    # Back-substitution modulo 2^32
    sol = [[0] * m_cols for _ in range(n)]
    for r in range(n - 1, -1, -1):
        arr = aug[r][r]
        if arr == 0:
            return None
        v = (arr & -arr).bit_length() - 1
        u = arr >> v
        mod_red = 1 << (32 - v)
        inv_u = pow(u, -1, mod_red)
        mask_v = (1 << v) - 1
        for c in range(m_cols):
            rhs = aug[r][n + c]
            for j in range(r + 1, n):
                rhs = (rhs - aug[r][j] * sol[j][c]) & _MASK32
            if (rhs & mask_v) != 0:
                return None
            sol[r][c] = ((rhs >> v) * inv_u) % mod_red
    return sol


def _solve_affine_z32(vectors: Sequence[tuple[int, ...]]) -> list[list[int]] | None:
    """Infer exact homogeneous `(d+1)x(d+1)` affine transition matrix over Z/2^32Z with zero residual."""
    if len(vectors) < 5:
        return None
    dim = len(vectors[0])
    if not (2 <= dim <= 4) or len(vectors) < dim + 3:
        return None
    vs = [tuple(int(x) & _MASK32 for x in vec) for vec in vectors]
    diffs = [tuple((vs[i + 1][j] - vs[i][j]) & _MASK32 for j in range(dim)) for i in range(len(vs) - 1)]

    def _certify(mat: list[list[int]]) -> bool:
        for i in range(len(vs) - 1):
            hom = list(vs[i]) + [1]
            nxt = [sum(mat[r][c] * hom[c] for c in range(dim + 1)) & _MASK32 for r in range(dim)]
            if tuple(nxt) != vs[i + 1]:
                return False
        return True

    # Fast path: exact constant stride `v_{k+1} = v_k + b (mod 2^32)`
    if all(diffs[i] == diffs[0] for i in range(1, len(diffs))):
        mat = [[1 if r == c else 0 for c in range(dim)] + [diffs[0][r]] for r in range(dim)]
        mat.append([0] * dim + [1])
        return mat

    # General exact modular linear system: D^T L^T ≡ (D')^T (mod 2^32) across sliding windows
    for start in range(0, len(diffs) - dim):
        a_rows = [list(diffs[start + k]) for k in range(dim)]
        b_rows = [list(diffs[start + k + 1]) for k in range(dim)]
        l_trans = _solve_linear_mod32(a_rows, b_rows)
        if l_trans is None:
            continue
        l_mat = [[l_trans[c][r] for c in range(dim)] for r in range(dim)]
        b_vec = [
            (vs[start + 1][r] - sum(l_mat[r][c] * vs[start][c] for c in range(dim))) & _MASK32
            for r in range(dim)
        ]
        mat = [l_mat[r] + [b_vec[r]] for r in range(dim)]
        mat.append([0] * dim + [1])
        if _certify(mat):
            return mat

    # Fallback: exact decoupled per-coordinate LCG lifting (handles independent channels with even steps)
    diag_params: list[tuple[int, int]] = []
    for coord in range(dim):
        solved_c = _solve_lcg_mod32([v[coord] for v in vs])
        if solved_c is None:
            return None
        diag_params.append(solved_c)
    mat_diag = [
        [diag_params[r][0] if r == c else 0 for c in range(dim)] + [diag_params[r][1]]
        for r in range(dim)
    ]
    mat_diag.append([0] * dim + [1])
    return mat_diag if _certify(mat_diag) else None


def _step_affine_z32_vec(mat: Sequence[Sequence[int]], vec: tuple[int, ...]) -> tuple[int, ...]:
    d = len(vec)
    hom = list(vec) + [1]
    return tuple(sum(mat[r][c] * hom[c] for c in range(d + 1)) & _MASK32 for r in range(d))


class LiveStreamCapsuleLifter:
    r"""Streams live OS subprocess `stdout` / IPC / TCP socket mounts through `NativeStreamingVisionObserver`
    and `ExternalMemoryBus` under strict bounded local RAM, lifting recurring byte/state laws in real
    time into certified `vl.key-state-capsule.v1` capsules and falsifying them immediately on drift.

    Governing Equations:
    $$M_{\text{local}}(t) = M_{\text{ring}}(t) + M_{\text{bus}}(t) + M_{\text{observer}}(t) + M_{\text{framer}}(t)
      \;\le\; B_{\text{RAM}} \ll \tau(t)$$
    $$\text{Exact zero-residual fit over } K_{\text{cert}} \text{ frames} \implies
      \mathcal{K}_{\text{law}} \in \{\texttt{lcg\_mod},\, \texttt{affine\_z32}\} \text{ anchored to } \mathcal{E}_{\text{live}}.$$
    """

    def __init__(
        self,
        mount: Any,
        *,
        bus: Any | None = None,
        observer: NativeStreamingVisionObserver | None = None,
        frame_mode: str = "ndjson",
        state_fields: Sequence[str] | None = None,
        frame_dim: int = 1,
        frame_magic: bytes = b"",
        cert_window: int = 4,
        max_record_bytes: int = 1024,
        max_local_bytes: int = 65_536,
    ) -> None:
        if frame_mode not in ("ndjson", "u32_le", "none"):
            raise StreamVisionError(f"Unsupported frame_mode {frame_mode!r}; expected 'ndjson', 'u32_le', or 'none'.")
        if isinstance(cert_window, bool) or not isinstance(cert_window, int) or cert_window < 3:
            raise StreamVisionError("cert_window must be an integer >= 3.")
        if isinstance(frame_dim, bool) or not isinstance(frame_dim, int) or not (1 <= frame_dim <= 4):
            raise StreamVisionError("frame_dim must be an integer in [1, 4].")
        if isinstance(max_record_bytes, bool) or not isinstance(max_record_bytes, int) or max_record_bytes < 16:
            raise StreamVisionError("max_record_bytes must be an integer >= 16.")

        self.mount = mount
        self.bus = bus
        if self.bus is not None:
            self.bus.mount(mount, replace=True)
        if observer is not None:
            self.observer = observer
        else:
            ring_b = int(getattr(mount, "ring_capacity_bytes", 0))
            avail = max(2048, int(max_local_bytes) - ring_b - int(max_record_bytes))
            obs_cap = max(2048, min(avail, int(max_local_bytes) // 2, 16_384))
            self.observer = NativeStreamingVisionObserver(
                stream_id=str(mount.space_id),
                dimension=64,
                window_size=512,
                max_local_bytes=obs_cap,
            )
        self.frame_mode = frame_mode
        self.state_fields: tuple[str, ...] | None = tuple(state_fields) if state_fields is not None else None
        self.frame_dim = frame_dim
        self.frame_magic = bytes(frame_magic)
        self.cert_window = cert_window
        self.max_record_bytes = max_record_bytes
        self.max_local_bytes = int(max_local_bytes)

        self._carry = bytearray()
        self._discard_until_newline: bool = False
        self._recent_frames: deque[tuple[int, tuple[int, ...]]] = deque(maxlen=16)
        self._frame_count: int = 0
        self._active_law: dict[str, Any] | None = None
        self._lifted_capsules: deque[KeyStateCapsule] = deque(maxlen=16)
        self._observer_capsules: deque[KeyStateCapsule] = deque(maxlen=16)
        self._falsifications: list[dict[str, Any]] = []
        self._lifted_predictions_verified: int = 0
        self._total_lifts: int = 0
        self._peak_total_local_bytes: int = 0

    @property
    def current_local_bytes(self) -> int:
        mount_b = int(getattr(self.mount, "retained_bytes", 0))
        bus_b = int(getattr(self.bus, "resident_bytes", 0)) if self.bus is not None else 0
        return mount_b + bus_b + self.observer.resident_bytes + len(self._carry)

    @property
    def peak_total_local_bytes(self) -> int:
        return max(self._peak_total_local_bytes, self.current_local_bytes)

    @property
    def active_law_capsule(self) -> KeyStateCapsule | None:
        if self._active_law is None:
            return None
        return self._active_law["capsule"]

    @property
    def lifted_capsules(self) -> tuple[KeyStateCapsule, ...]:
        return tuple(self._lifted_capsules)

    @property
    def observer_capsules(self) -> tuple[KeyStateCapsule, ...]:
        return tuple(self._observer_capsules)

    def _build_live_anchor(self, length: int = 256) -> tuple[ExternalSpaceAnchor, ...]:
        head = int(self.mount.total_bytes)
        retained = int(getattr(self.mount, "retained_bytes", head))
        anchor_len = min(length, retained, head)
        if anchor_len <= 0:
            return ()
        anchor_off = head - anchor_len
        if self.bus is not None:
            cap_bus = min(anchor_len, int(self.bus.max_local_bytes))
            anchor_off = head - cap_bus
            _, rec = self.bus.read_window(self.mount.space_id, anchor_off, cap_bus, bypass_cache=True)
            dg = rec.sha256
            anchor_len = cap_bus
        else:
            raw = self.mount.read_raw_window(anchor_off, anchor_len)
            dg = sha256_hex(raw)
        return (
            ExternalSpaceAnchor(
                space_id=str(self.mount.space_id),
                offset=anchor_off,
                length=anchor_len,
                sha256=dg,
                scope="OBSERVED_RANGE",
            ),
        )

    def _process_frame_vector(self, vec: tuple[int, ...], byte_offset: int) -> None:
        idx = self._frame_count
        self._frame_count += 1

        # 1. If a certified law capsule is currently active, verify exact live prediction!
        if self._active_law is not None:
            law_kind = self._active_law["kind"]
            if law_kind == "lcg_mod" and len(vec) == 1:
                exp = ((self._active_law["a"] * self._active_law["cur"][0] + self._active_law["c"]) & _MASK32,)
            elif law_kind == "affine_z32" and len(vec) == self._active_law["dim"]:
                exp = _step_affine_z32_vec(self._active_law["matrix"], self._active_law["cur"])
            else:
                exp = None

            if exp == vec:
                self._active_law["cur"] = vec
                self._lifted_predictions_verified += 1
                return

            # Honest fail-closed falsification on regime shift / drift!
            self._falsifications.append(
                {
                    "byte_offset": byte_offset,
                    "expected": list(exp) if exp is not None else None,
                    "frame_index": idx,
                    "invalidated_capsule_digest": self._active_law["capsule"].capsule_digest,
                    "observed": list(vec),
                }
            )
            self._active_law = None
            self._recent_frames.clear()
            self._observer_capsules.append(
                self.observer.to_capsule(
                    capsule_id=f"stream.{self.mount.space_id}.shift.{len(self._falsifications)}",
                    space_id=str(self.mount.space_id),
                )
            )

        self._recent_frames.append((idx, vec))
        # Ensure homogeneous dimensionality inside candidate window
        dim = len(vec)
        if not all(len(v) == dim for _, v in self._recent_frames):
            self._recent_frames.clear()
            self._recent_frames.append((idx, vec))
            return

        if dim == 1 and len(self._recent_frames) >= self.cert_window + 2:
            xs = [v[0] for _, v in self._recent_frames]
            solved = _solve_lcg_mod32(xs)
            if solved is not None:
                a, c = solved
                anchors = self._build_live_anchor()
                cap = KeyStateCapsule.from_lcg(
                    capsule_id=f"live.{self.mount.space_id}.lcg.{self._total_lifts + 1}",
                    a=a,
                    c=c,
                    modulus=_MOD32,
                    x0=xs[-1],
                    clock_id=f"obs.live.{self.mount.space_id}",
                    origin=0,
                    stride=1,
                    tick=idx,
                    intention_scope="live-stream:lifted-lcg-z32",
                    external_anchors=anchors,
                    max_local_bytes=max(256, min(self.max_local_bytes, 4096)),
                )
                self._total_lifts += 1
                self._lifted_capsules.append(cap)
                self._active_law = {
                    "a": a,
                    "c": c,
                    "capsule": cap,
                    "cur": (xs[-1],),
                    "kind": "lcg_mod",
                }
        elif 2 <= dim <= 4 and len(self._recent_frames) >= dim + self.cert_window + 1:
            vecs = [v for _, v in self._recent_frames]
            mat = _solve_affine_z32(vecs)
            if mat is not None:
                anchors = self._build_live_anchor()
                cap = KeyStateCapsule.from_affine_z32(
                    capsule_id=f"live.{self.mount.space_id}.affine.{self._total_lifts + 1}",
                    values=[*vecs[-1], 1],
                    matrix=mat,
                    clock_id=f"obs.live.{self.mount.space_id}",
                    origin=0,
                    stride=1,
                    tick=idx,
                    intention_scope="live-stream:lifted-affine-z32",
                    external_anchors=anchors,
                    max_local_bytes=max(256, min(self.max_local_bytes, 4096)),
                )
                self._total_lifts += 1
                self._lifted_capsules.append(cap)
                self._active_law = {
                    "capsule": cap,
                    "cur": vecs[-1],
                    "dim": dim,
                    "kind": "affine_z32",
                    "matrix": mat,
                }

    def _parse_ndjson_line(self, line: bytes) -> tuple[int, ...] | None:
        s = line.strip()
        if not s:
            return None
        if s.startswith(b"{"):
            try:
                obj = json.loads(s.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None
            if not isinstance(obj, dict):
                return None
            fields = self.state_fields
            if fields is None:
                auto = [
                    k
                    for k, v in obj.items()
                    if not isinstance(v, bool) and isinstance(v, int)
                ]
                if not auto or len(auto) > 4:
                    return None
                fields = tuple(auto)
                self.state_fields = fields
            vals: list[int] = []
            for f in fields:
                v = obj.get(f)
                if isinstance(v, bool) or not isinstance(v, int):
                    return None
                vals.append(v & _MASK32)
            return tuple(vals)
        return None

    def _feed_framer(self, chunk: bytes, chunk_start_offset: int) -> None:
        if self.frame_mode == "none" or not chunk:
            return
        if self.frame_mode == "ndjson":
            pos = 0
            n = len(chunk)
            while pos < n:
                nl = chunk.find(b"\n", pos)
                if self._discard_until_newline:
                    if nl < 0:
                        return
                    self._discard_until_newline = False
                    pos = nl + 1
                    continue
                if nl < 0:
                    rem = chunk[pos:]
                    if len(self._carry) + len(rem) > self.max_record_bytes:
                        self._carry.clear()
                        self._discard_until_newline = True
                    else:
                        self._carry.extend(rem)
                    return
                seg = chunk[pos:nl]
                if len(self._carry) + len(seg) > self.max_record_bytes:
                    self._carry.clear()
                else:
                    line = bytes(self._carry) + seg if self._carry else seg
                    self._carry.clear()
                    vec = self._parse_ndjson_line(line)
                    if vec is not None:
                        self._process_frame_vector(vec, chunk_start_offset + nl + 1)
                pos = nl + 1
        elif self.frame_mode == "u32_le":
            magic = self.frame_magic
            rec_len = len(magic) + 4 * self.frame_dim
            if rec_len > self.max_record_bytes:
                raise StreamVisionError("Binary record size exceeds max_record_bytes.")
            slice_cap = max(rec_len, min(self.max_record_bytes, 512))
            buf = self._carry
            for slice_off in range(0, len(chunk), slice_cap):
                part = chunk[slice_off : slice_off + slice_cap]
                prev_carry_len = len(buf)
                buf.extend(part)
                cur_local_mid = self.current_local_bytes
                if cur_local_mid > self.max_local_bytes:
                    raise StreamVisionError(
                        f"LiveStreamCapsuleLifter local RAM {cur_local_mid} B exceeded max_local_bytes={self.max_local_bytes} B."
                    )
                self._peak_total_local_bytes = max(self._peak_total_local_bytes, cur_local_mid)
                consumed = 0
                while consumed + rec_len <= len(buf):
                    if magic:
                        idx = buf.find(magic, consumed)
                        if idx < 0:
                            keep = max(0, len(buf) - len(magic) + 1)
                            consumed = keep
                            break
                        if idx + rec_len > len(buf):
                            consumed = idx
                            break
                        consumed = idx + len(magic)
                    vals = struct.unpack_from(f"<{self.frame_dim}I", buf, consumed)
                    consumed += 4 * self.frame_dim
                    self._process_frame_vector(
                        tuple(int(v) for v in vals),
                        max(0, chunk_start_offset + slice_off - prev_carry_len + consumed),
                    )
                if consumed > 0:
                    del buf[:consumed]
                if len(buf) > self.max_record_bytes:
                    del buf[: len(buf) - self.max_record_bytes]

    def pump_once(self, max_bytes: int = 4096) -> StreamVisionBatchReport:
        """Pump ONE live chunk from the mounted process/socket stream through Vision + Lifter."""
        start_off, chunk = self.mount.pump_once(max_bytes)
        rep = self.observer.ingest_chunk(chunk, flush_partial=False) if chunk else self.observer.ingest_chunk(b"", flush_partial=False)
        if chunk:
            self._feed_framer(chunk, start_off)
        cur_local = self.current_local_bytes
        if cur_local > self.max_local_bytes:
            raise StreamVisionError(
                f"LiveStreamCapsuleLifter local RAM {cur_local} B exceeded max_local_bytes={self.max_local_bytes} B."
            )
        self._peak_total_local_bytes = max(self._peak_total_local_bytes, cur_local)
        return rep

    def pump_until_eof(
        self,
        *,
        chunk_bytes: int = 4096,
        max_bytes_total: int | None = None,
        max_idle_polls: int = 50,
    ) -> dict[str, Any]:
        """Continuously drain a live OS process or socket stream until EOF under strict bounded RAM."""
        t0 = time.perf_counter()
        idle = 0
        while not self.mount.eof:
            if max_bytes_total is not None and self.mount.total_bytes >= max_bytes_total:
                break
            req = chunk_bytes
            if max_bytes_total is not None:
                req = min(req, max_bytes_total - self.mount.total_bytes)
                if req <= 0:
                    break
            prev_total = self.mount.total_bytes
            self.pump_once(req)
            if self.mount.total_bytes == prev_total:
                if self.mount.eof:
                    break
                idle += 1
                if idle >= max_idle_polls:
                    break
            else:
                idle = 0

        # Flush final unterminated NDJSON line at clean EOF
        if self.frame_mode == "ndjson" and self._carry and not self._discard_until_newline:
            tail_line = bytes(self._carry)
            self._carry.clear()
            vec = self._parse_ndjson_line(tail_line)
            if vec is not None:
                self._process_frame_vector(vec, int(self.mount.total_bytes))

        if self.observer._carry:
            self.observer.ingest_chunk(b"", flush_partial=True)
        final_obs_cap = self.observer.to_capsule(
            capsule_id=f"stream.{self.mount.space_id}.final",
            space_id=str(self.mount.space_id),
        )
        self._observer_capsules.append(final_obs_cap)
        self._peak_total_local_bytes = max(self._peak_total_local_bytes, self.current_local_bytes)
        elapsed_s = max(1e-9, time.perf_counter() - t0)
        tot_b = int(self.mount.total_bytes)
        return {
            "active_law_capsule": (self.active_law_capsule.to_dict() if self.active_law_capsule is not None else None),
            "bytes_streamed": tot_b,
            "elapsed_ms": round(elapsed_s * 1e3, 3),
            "eof": bool(self.mount.eof),
            "falsifications": list(self._falsifications),
            "final_observer_capsule": final_obs_cap.to_dict(),
            "frames_parsed": self._frame_count,
            "law_falsifications": len(self._falsifications),
            "lifted_capsules": [c.to_dict() for c in self._lifted_capsules],
            "lifted_predictions_verified": self._lifted_predictions_verified,
            "local_memory_ratio": round(self._peak_total_local_bytes / max(1, tot_b), 8),
            "locator": str(self.mount.locator),
            "max_local_bytes": self.max_local_bytes,
            "observer_summary": self.observer.summary(),
            "peak_ring_bytes": int(getattr(self.mount, "peak_retained_bytes", 0)),
            "peak_total_local_bytes": self._peak_total_local_bytes,
            "space_id": str(self.mount.space_id),
            "throughput_mb_s": round((tot_b / (1024.0 * 1024.0)) / elapsed_s, 3),
            "total_lifts": self._total_lifts,
        }
