r"""Intention-to-Observation Runtime (`vl.intention_runtime`).

Real headless HTTP-206 Range + strong-ETag (`If-Match`) intention-driven observation
runtime integrated with `FileVisor-main`'s exact revision-pinning & receipt contracts
(`SourceDescriptor`, `RevisionPin`, `RangeObservation`, `ObservationReceipt`,
`ResourceBudget`, `SourceChangedError`).

Governing Observation Equations:
1. **Intention-Conditioned Selective Acquisition:**
   $$I \;\xrightarrow{\;\text{coarse probe } W_0\;}\; \mathcal{I}_0 \;\xrightarrow{\;\text{plan}\;}\;
     \{W_1, \dots, W_m\} \;\xrightarrow{\;\text{HTTP 206 + If-Match}\;}\; \mathcal{S}_{\text{local}}(I)$$
2. **Sub-Linear Observation & Memory Retention Invariant:**
   $$B_{\text{observed}} = \sum_{j=0}^{m} |W_j| \;\ll\; N_{\text{total}}, \qquad
     \rho_{\text{obs}} = \frac{B_{\text{observed}}}{\max(1, N_{\text{total}})} \ll 1, \qquad
     M_{\text{retained}} \le B_{\text{observed}} \ll N_{\text{total}}.$$
3. **Fail-Closed Strong-ETag Revision Pinning:**
   $$\forall j \ge 1:\quad \text{Req}_j.\texttt{If-Match} = E_0, \qquad
     \bigl(\text{HTTP } 412 \;\lor\; E_j \neq E_0 \;\lor\; N_j \neq N_0\bigr)
     \;\implies\; \text{raise } \texttt{RevisionDriftError}.$$
4. **Digest-Sealed Observation Receipt (`vl.intention-observation-receipt.v1`):**
   $$\mathcal{R}.\texttt{receipt\_sha256} = \operatorname{domain\_digest}\!\bigl(
     \texttt{"vl.intention-observation-receipt.v1"},\; \mathcal{R}_{\setminus \texttt{receipt\_sha256}}\bigr).$$
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import re
import struct
import threading
import types
import zipfile
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

from vl.authority import AuthorityRefusedError
from vl.canonical import (
    CanonicalError,
    canonical_bytes,
    domain_digest,
    parse_strict_json,
    sha256_hex,
)
from vl.handles import SourcePinDriftError, ensure_filevisor_importable
from vl.net_guard import pinned_http_request

ensure_filevisor_importable()

from filevisor.contracts import (
    ObservationReceipt,
    PolicyError,
    ProtocolError,
    RangeNotSatisfiable,
    RangeNotSupported,
    RangeObservation,
    ResourceBudget,
    RevisionPin,
    SourceChangedError,
    SourceDescriptor,
    safe_source_locator,
    source_identity,
)
from filevisor.contracts import (
    digest as fv_digest,
)

INTENTION_OBSERVATION_RECEIPT_SCHEMA: str = "vl.intention-observation-receipt.v1"
VL_INDEXED_DOC_MAGIC: bytes = b"VLIDX1\x00\x01"
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")

_CONTENT_RANGE_RE = re.compile(r"\Abytes\s+(\d+)-(\d+)/(\d+)\Z")
_REQ_RANGE_RE = re.compile(r"\Abytes=(\d+)-(\d+)\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")

_SAFETENSORS_DTYPES: dict[str, tuple[int, str]] = {
    "BOOL": (1, "?"),
    "U8": (1, "B"),
    "I8": (1, "b"),
    "I16": (2, "<h"),
    "U16": (2, "<H"),
    "F16": (2, "<e"),
    "BF16": (2, "<H"),
    "I32": (4, "<i"),
    "U32": (4, "<I"),
    "F32": (4, "<f"),
    "I64": (8, "<q"),
    "U64": (8, "<Q"),
    "F64": (8, "<d"),
}


# ============================================================================
# Typed Fail-Closed Exceptions
# ============================================================================


class IntentionObservationError(ValueError):
    """Base error for intention-to-observation planning, decoding, or protocol failures."""


class RevisionDriftError(SourcePinDriftError, SourceChangedError):
    """Raised fail-closed when remote ETag/total length drifts or server returns HTTP 412."""


class WeakRevisionError(ProtocolError):
    """Raised fail-closed when strong ETag pinning is required but server returns weak/missing ETag."""


class ObservationBudgetExceeded(PolicyError):
    """Raised when an intention observation exceeds its configured byte or request budget."""


# ============================================================================
# Addressable Minimal-Memory Sparse Structural Representation
# ============================================================================


@dataclass(frozen=True)
class ObservedByteRange:
    """One verified HTTP-206 byte interval held in sparse local memory."""

    phase: str
    start: int
    end: int
    total_length: int
    sha256: str
    etag: str
    scope: str
    status: int = 206
    data: bytes = field(default=b"", repr=False)

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def to_telemetry_dict(self) -> dict[str, Any]:
        return {
            "end": self.end,
            "etag": self.etag,
            "length": self.length,
            "phase": self.phase,
            "scope": self.scope,
            "sha256": self.sha256,
            "start": self.start,
            "status": self.status,
            "total_length": self.total_length,
        }


@dataclass(frozen=True)
class StructuralNode:
    """Addressable node in a sparse observed structure (bounded metadata; never full-source copy)."""

    node_id: str
    kind: str
    label: str
    byte_start: int | None
    byte_end: int | None
    observed: bool
    metadata: dict[str, Any] = field(default_factory=dict)
    payload_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "byte_end": self.byte_end,
            "byte_start": self.byte_start,
            "kind": self.kind,
            "label": self.label,
            "metadata": dict(self.metadata),
            "node_id": self.node_id,
            "observed": self.observed,
            "payload_sha256": self.payload_sha256,
        }


@dataclass(frozen=True)
class StructuralEdge:
    """Directed typed structural relationship between two nodes."""

    src: str
    relation: str
    dst: str

    def to_dict(self) -> dict[str, str]:
        return {"dst": self.dst, "relation": self.relation, "src": self.src}


class SparseObservedStructure:
    r"""Addressable structural representation whose retained memory scales ONLY with observed ranges:
    $$M_{\text{retained}} = \sum_{r \in \mathcal{W}_{\text{obs}}} |r.\text{data}| \le B_{\text{observed}} \ll N_{\text{total}}.$$
    """

    def __init__(self, *, root_id: str, total_source_bytes: int, source_kind: str) -> None:
        self.root_id = root_id
        self.total_source_bytes = int(total_source_bytes)
        self.source_kind = source_kind
        self.nodes: dict[str, StructuralNode] = {}
        self.edges: list[StructuralEdge] = []
        self._observed_ranges: list[ObservedByteRange] = []
        self.add_node(
            StructuralNode(
                node_id=root_id,
                kind=source_kind,
                label=root_id,
                byte_start=0,
                byte_end=max(0, self.total_source_bytes - 1) if self.total_source_bytes > 0 else None,
                observed=False,
                metadata={"total_source_bytes": self.total_source_bytes},
            )
        )

    def add_node(self, node: StructuralNode) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, src: str, relation: str, dst: str) -> None:
        edge = StructuralEdge(src=src, relation=relation, dst=dst)
        if edge not in self.edges:
            self.edges.append(edge)

    def record_range(self, obs_range: ObservedByteRange) -> None:
        self._observed_ranges.append(obs_range)

    @property
    def observed_ranges(self) -> tuple[ObservedByteRange, ...]:
        return tuple(self._observed_ranges)

    @property
    def retained_bytes(self) -> int:
        """Exact byte count of raw observed slice payloads retained in local memory."""
        return sum(len(r.data) for r in self._observed_ranges)

    def evict_raw_payloads(self) -> int:
        """Discard retained raw slice payloads while preserving addressable structural nodes & digests."""
        freed = self.retained_bytes
        self._observed_ranges = [
            ObservedByteRange(
                phase=r.phase,
                start=r.start,
                end=r.end,
                total_length=r.total_length,
                sha256=r.sha256,
                etag=r.etag,
                scope=r.scope,
                status=r.status,
                data=b"",
            )
            for r in self._observed_ranges
        ]
        return freed

    def get_node(self, node_id: str) -> StructuralNode:
        if node_id not in self.nodes:
            raise KeyError(f"Structural node {node_id!r} not found.")
        return self.nodes[node_id]

    def children(self, node_id: str, *, relation: str | None = None) -> list[StructuralNode]:
        out: list[StructuralNode] = []
        for edge in self.edges:
            if edge.src == node_id and (relation is None or edge.relation == relation) and edge.dst in self.nodes:
                out.append(self.nodes[edge.dst])
        return out

    def find_nodes(self, *, kind: str | None = None, observed: bool | None = None) -> list[StructuralNode]:
        out: list[StructuralNode] = []
        for node in self.nodes.values():
            if kind is not None and node.kind != kind:
                continue
            if observed is not None and node.observed != observed:
                continue
            out.append(node)
        return out

    def path_to(self, target_node_id: str) -> list[str]:
        """BFS shortest structural path from `root_id` to `target_node_id`."""
        if target_node_id == self.root_id:
            return [self.root_id]
        queue: list[tuple[str, list[str]]] = [(self.root_id, [self.root_id])]
        visited: set[str] = {self.root_id}
        while queue:
            cur, path = queue.pop(0)
            for edge in self.edges:
                if edge.src == cur and edge.dst not in visited:
                    nxt_path = [*path, edge.dst]
                    if edge.dst == target_node_id:
                        return nxt_path
                    visited.add(edge.dst)
                    queue.append((edge.dst, nxt_path))
        return []

    def read_observed_bytes(self, start: int, length: int) -> bytes:
        """Read bytes strictly from an already-observed retained interval (zero implicit network fetch)."""
        end = start + length - 1
        for r in self._observed_ranges:
            if r.data and r.start <= start and end <= r.end:
                rel = start - r.start
                return r.data[rel : rel + length]
        raise IntentionObservationError(
            f"Requested byte slice [{start}, {end}] is not covered by retained observed ranges."
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "edge_count": len(self.edges),
            "edges": [e.to_dict() for e in self.edges],
            "node_count": len(self.nodes),
            "nodes": [self.nodes[k].to_dict() for k in sorted(self.nodes.keys())],
            "observed_node_count": sum(1 for n in self.nodes.values() if n.observed),
            "retained_payload_bytes": self.retained_bytes,
            "root_id": self.root_id,
            "source_kind": self.source_kind,
            "total_source_bytes": self.total_source_bytes,
        }


# ============================================================================
# Real FileVisor-Compatible HTTP-206 Strong-ETag Client
# ============================================================================


class PinnedRangeHttpClient:
    """Real HTTP/1.1 Range + Strong-ETag (`If-Match`) client speaking the exact FileVisor protocol.

    Executes real socket requests via `vl.net_guard.pinned_http_request`, enforces `Accept-Encoding: identity`,
    strictly refuses HTTP 200 full-object fallback and 3xx redirects, requires strong ETags by default,
    pins every follow-up Range request with `If-Match`, fails closed on HTTP 412 revision drift, and
    emits verified `filevisor.contracts.RangeObservation` + `ObservationReceipt` records.
    """

    def __init__(
        self,
        url: str,
        *,
        allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
        budget: ResourceBudget | None = None,
        require_strong_etag: bool = True,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.url = str(url)
        self.allowed_hosts = tuple(allowed_hosts)
        self.budget = budget or ResourceBudget(
            max_bytes=1_048_576,
            max_total_bytes=4_194_304,
            max_requests=64,
            max_memory_bytes=4_194_304,
            timeout_seconds=15.0,
        )
        self.require_strong_etag = bool(require_strong_etag)
        self.extra_headers = dict(extra_headers or {})
        self._descriptor: SourceDescriptor | None = None
        self._pin: RevisionPin | None = None
        self.http_requests: int = 0
        self.bytes_observed: int = 0
        self.ranges_fetched: list[ObservedByteRange] = []
        self.filevisor_receipts: list[ObservationReceipt] = []

    @property
    def descriptor(self) -> SourceDescriptor | None:
        return self._descriptor

    @property
    def pin(self) -> RevisionPin | None:
        return self._pin

    def _build_descriptor(
        self,
        *,
        size: int,
        headers: Mapping[str, str],
        range_advertised: bool,
    ) -> SourceDescriptor:
        etag = headers.get("etag")
        last_modified = headers.get("last-modified")
        strong = bool(etag and not etag.startswith("W/"))
        strength = "strong" if strong else ("weak" if (etag or last_modified) else "unknown")
        if self.require_strong_etag and strength != "strong":
            raise WeakRevisionError(
                f"Strong ETag required for pinned observation of {self.url}, got ETag={etag!r} ({strength})."
            )
        rev_id = fv_digest(
            "filevisor.revision.v1",
            {"etag": etag, "last_modified": last_modified, "size": size},
        )
        return SourceDescriptor(
            source_id=source_identity(self.url),
            locator=safe_source_locator(self.url),
            size=size,
            media_type=headers.get("content-type"),
            etag=etag,
            last_modified=last_modified,
            range_advertised=range_advertised,
            revision_id=rev_id,
            revision_strength=strength,
        )

    def _send(self, method: str, headers: Mapping[str, str], *, max_response_bytes: int) -> Any:
        if self.http_requests >= self.budget.max_requests:
            raise ObservationBudgetExceeded(
                f"HTTP request budget exhausted ({self.http_requests}/{self.budget.max_requests})."
            )
        merged = {
            "User-Agent": "VL-IntentionRuntime/1.0 (FileVisor-Compatible)",
            "Accept": "*/*",
            "Accept-Encoding": "identity",
            **self.extra_headers,
            **headers,
        }
        self.http_requests += 1
        return pinned_http_request(
            self.url,
            method=method,
            headers=merged,
            allowed_hosts=self.allowed_hosts,
            timeout_seconds=self.budget.timeout_seconds,
            max_response_bytes=max_response_bytes,
            refuse_redirects=True,
            allow_private_ip_literals=True,
        )

    def describe(self) -> SourceDescriptor:
        """Discover remote total length & strong ETag via `HEAD` (zero payload bytes)."""
        if self._descriptor is not None:
            return self._descriptor
        resp = self._send("HEAD", {}, max_response_bytes=0)
        if resp.status == 412:
            raise RevisionDriftError("Server returned HTTP 412 during HEAD discovery.")
        if resp.status != 200:
            raise ProtocolError(f"HEAD metadata discovery failed with HTTP {resp.status}.")
        if resp.headers.get("content-encoding", "identity").lower() != "identity":
            raise ProtocolError("Non-identity Content-Encoding is refused.")
        raw_cl = resp.headers.get("content-length")
        if raw_cl is None or not re.fullmatch(r"\d+", raw_cl):
            raise ProtocolError(f"HEAD response missing valid integer Content-Length: {raw_cl!r}.")
        size = int(raw_cl)
        accept_ranges = resp.headers.get("accept-ranges", "").lower()
        desc = self._build_descriptor(
            size=size,
            headers=resp.headers,
            range_advertised=("bytes" in accept_ranges),
        )
        self._descriptor = desc
        self._pin = RevisionPin.from_descriptor(desc)
        return desc

    def read_range(self, start: int, length: int, *, phase: str = "targeted") -> tuple[RangeObservation, ObservedByteRange]:
        """Acquire an exact byte range `[start, start+length-1]` via HTTP-206 with `If-Match` strong-ETag pin."""
        if type(start) is not int or start < 0:
            raise ValueError("Range start must be a non-negative integer.")
        if type(length) is not int or length < 1:
            raise ValueError("Range length must be a positive integer.")

        if self._descriptor is not None and self._descriptor.size is not None:
            if start >= self._descriptor.size:
                raise RangeNotSatisfiable(
                    f"Range start {start} >= pinned resource size {self._descriptor.size}."
                )
            clamped_length = min(length, self._descriptor.size - start)
        else:
            clamped_length = length

        if clamped_length > self.budget.max_bytes or clamped_length > self.budget.max_memory_bytes:
            raise ObservationBudgetExceeded(
                f"Requested range length {clamped_length} exceeds per-range budget ({self.budget.max_bytes})."
            )
        if self.bytes_observed + clamped_length > self.budget.max_total_bytes:
            raise ObservationBudgetExceeded(
                f"Cumulative observation budget exceeded ({self.bytes_observed + clamped_length} > {self.budget.max_total_bytes})."
            )

        end = start + clamped_length - 1
        req_headers: dict[str, str] = {"Range": f"bytes={start}-{end}"}
        if self._pin is not None and self._pin.strength == "strong" and self._pin.etag:
            req_headers["If-Match"] = self._pin.etag

        resp = self._send("GET", req_headers, max_response_bytes=max(clamped_length, 4096))
        if resp.status == 412:
            raise RevisionDriftError(
                f"HTTP 412 Precondition Failed: remote resource mutated after strong ETag pin "
                f"{self._pin.etag if self._pin else None!r} (server ETag={resp.headers.get('etag')!r})."
            )
        if resp.status == 416:
            raise RangeNotSatisfiable(f"Remote server returned HTTP 416 for Range bytes={start}-{end}.")
        if resp.status == 200:
            raise RangeNotSupported(
                "Server ignored HTTP Range request and returned HTTP 200; full-object fallback is strictly refused."
            )
        if resp.status != 206:
            raise ProtocolError(f"Expected HTTP 206 Partial Content, got HTTP {resp.status}.")
        if resp.headers.get("content-encoding", "identity").lower() != "identity":
            raise ProtocolError("HTTP 206 response used non-identity Content-Encoding.")

        cr = resp.headers.get("content-range", "").strip()
        m = _CONTENT_RANGE_RE.fullmatch(cr)
        if m is None:
            raise ProtocolError(f"Missing or malformed Content-Range header: {cr!r}.")
        actual_start, actual_end, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
        expected_end = min(end, total - 1)
        if actual_start != start or actual_end != expected_end or actual_end < actual_start or total <= actual_end:
            raise ProtocolError(
                f"Content-Range {cr!r} does not match requested interval bytes={start}-{expected_end}."
            )
        expected_len = actual_end - actual_start + 1
        if len(resp.body) != expected_len:
            raise ProtocolError(
                f"HTTP 206 body length {len(resp.body)} != Content-Range span {expected_len}."
            )
        cl_hdr = resp.headers.get("content-length")
        if cl_hdr is not None and (not re.fullmatch(r"\d+", cl_hdr) or int(cl_hdr) != expected_len):
            raise ProtocolError(f"Content-Length {cl_hdr!r} inconsistent with range body length {expected_len}.")

        resp_etag = resp.headers.get("etag")
        if self._descriptor is None:
            desc = self._build_descriptor(size=total, headers=resp.headers, range_advertised=True)
            self._descriptor = desc
            self._pin = RevisionPin.from_descriptor(desc)
        else:
            assert self._pin is not None
            if self._pin.size is not None and total != self._pin.size:
                raise RevisionDriftError(
                    f"Remote total_bytes changed from {self._pin.size} to {total} after revision pin."
                )
            if self._pin.strength == "strong" and resp_etag != self._pin.etag:
                raise RevisionDriftError(
                    f"Remote ETag drifted from {self._pin.etag!r} to {resp_etag!r} during observation."
                )

        assert self._descriptor is not None and self._pin is not None
        scope = "complete-object" if (actual_start == 0 and actual_end == total - 1) else "verified-range"
        fv_obs = RangeObservation(
            source_id=self._descriptor.source_id,
            revision_id=self._descriptor.revision_id,
            start=actual_start,
            end=actual_end,
            total_length=total,
            data=resp.body,
            bytes_transferred=len(resp.body),
            response_status=206,
            scope=scope,
        )
        self.bytes_observed += len(resp.body)

        fv_receipt = ObservationReceipt.create(
            source_id=fv_obs.source_id,
            revision_id=fv_obs.revision_id,
            locator={"end": fv_obs.end, "phase": phase, "start": fv_obs.start, "total_length": total},
            result_digest=fv_obs.content_digest,
            epistemic_status="exact",
            evidence_scope=fv_obs.scope,
            revision_strength=self._descriptor.revision_strength,
            resources={
                "bytes_read": fv_obs.bytes_transferred,
                "bytes_transferred": self.bytes_observed,
                "memory_peak_estimate": len(resp.body),
                "requests": self.http_requests,
            },
        )
        self.filevisor_receipts.append(fv_receipt)

        obs_range = ObservedByteRange(
            phase=phase,
            start=actual_start,
            end=actual_end,
            total_length=total,
            sha256=fv_obs.content_digest,
            etag=str(self._descriptor.etag or ""),
            scope=scope,
            status=206,
            data=resp.body,
        )
        self.ranges_fetched.append(obs_range)
        return fv_obs, obs_range


class FileVisorSourceAdapter:
    """Adapter allowing an already-admitted `filevisor.http_range.RemoteHTTPSource` to drive `IntentionObservationRuntime`."""

    def __init__(self, source: Any, *, require_strong_etag: bool = True) -> None:
        self._source = source
        self.url = str(getattr(source, "url", "filevisor://source"))
        self.require_strong_etag = bool(require_strong_etag)
        self.bytes_observed: int = 0
        self.http_requests: int = 0
        self.ranges_fetched: list[ObservedByteRange] = []
        self.filevisor_receipts: list[ObservationReceipt] = []

    @property
    def descriptor(self) -> SourceDescriptor | None:
        return getattr(self._source, "cached_descriptor", None)

    @property
    def pin(self) -> RevisionPin | None:
        desc = self.descriptor
        return RevisionPin.from_descriptor(desc) if desc is not None else None

    def describe(self) -> SourceDescriptor:
        desc: SourceDescriptor = self._source.describe()
        if self.require_strong_etag and desc.revision_strength != "strong":
            raise WeakRevisionError(f"Strong ETag required, got {desc.revision_strength!r}.")
        self.http_requests = int(getattr(self._source, "request_count", self.http_requests))
        return desc

    def read_range(self, start: int, length: int, *, phase: str = "targeted") -> tuple[RangeObservation, ObservedByteRange]:
        desc = self.describe()
        if desc.size is not None:
            if start >= desc.size:
                raise RangeNotSatisfiable(f"Range start {start} >= source size {desc.size}.")
            length = min(length, desc.size - start)
        try:
            fv_obs: RangeObservation = self._source.read_range(start, length, pin=RevisionPin.from_descriptor(desc))
        except SourceChangedError as exc:
            raise RevisionDriftError(str(exc)) from exc
        self.bytes_observed += fv_obs.bytes_transferred
        self.http_requests = int(getattr(self._source, "request_count", self.http_requests + 1))
        fv_receipt = ObservationReceipt.create(
            source_id=fv_obs.source_id,
            revision_id=fv_obs.revision_id,
            locator={"end": fv_obs.end, "phase": phase, "start": fv_obs.start, "total_length": fv_obs.total_length},
            result_digest=fv_obs.content_digest,
            epistemic_status="exact",
            evidence_scope=fv_obs.scope,
            revision_strength=desc.revision_strength,
            resources={
                "bytes_read": fv_obs.bytes_transferred,
                "bytes_transferred": self.bytes_observed,
                "memory_peak_estimate": len(fv_obs.data),
                "requests": self.http_requests,
            },
        )
        self.filevisor_receipts.append(fv_receipt)
        obs_range = ObservedByteRange(
            phase=phase,
            start=fv_obs.start,
            end=fv_obs.end,
            total_length=fv_obs.total_length,
            sha256=fv_obs.content_digest,
            etag=str(desc.etag or ""),
            scope=fv_obs.scope,
            status=206,
            data=fv_obs.data,
        )
        self.ranges_fetched.append(obs_range)
        return fv_obs, obs_range


# ============================================================================
# Real Local Loopback HTTP-206 Range + Strong-ETag Server (FileVisor Contract)
# ============================================================================


@dataclass
class _HostedResource:
    data: bytes
    content_type: str
    etag: str
    revision: int = 1
    weak_etag: bool = False
    simulate_broken_200: bool = False


class FileVisorCompatibleRangeServer(ThreadingHTTPServer):
    """Real loopback HTTP/1.1 Range + Strong-ETag + HTTP 412 server speaking the exact FileVisor contract."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        if host != "127.0.0.1":
            raise AuthorityRefusedError("FileVisorCompatibleRangeServer binds strictly to 127.0.0.1.")
        self._lock = threading.RLock()
        self._resources: dict[str, _HostedResource] = {}
        self.request_log: list[dict[str, Any]] = []
        self._after_request_hook: Callable[[dict[str, Any], FileVisorCompatibleRangeServer], None] | None = None
        super().__init__((host, port), _RangeRequestHandler)
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def url_for(self, path: str) -> str:
        norm = path if path.startswith("/") else "/" + path
        return f"{self.base_url}{norm}"

    @staticmethod
    def _make_etag(data: bytes, revision: int, *, weak: bool = False) -> str:
        tag = f'"{sha256_hex(data)[:32]}-r{revision}"'
        return f"W/{tag}" if weak else tag

    def register_bytes(
        self,
        path: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
        weak_etag: bool = False,
        simulate_broken_200: bool = False,
    ) -> str:
        norm = path if path.startswith("/") else "/" + path
        raw = bytes(data)
        with self._lock:
            etag = self._make_etag(raw, 1, weak=weak_etag)
            self._resources[norm] = _HostedResource(
                data=raw,
                content_type=content_type,
                etag=etag,
                revision=1,
                weak_etag=weak_etag,
                simulate_broken_200=simulate_broken_200,
            )
            return etag

    def register_file(self, path: str, file_path: str | Path, *, content_type: str = "application/octet-stream") -> str:
        return self.register_bytes(path, Path(file_path).read_bytes(), content_type=content_type)

    def mutate_resource(self, path: str, new_data: bytes) -> str:
        """Atomically replace a hosted resource and advance its strong ETag (triggering HTTP 412 on stale pins)."""
        norm = path if path.startswith("/") else "/" + path
        raw = bytes(new_data)
        with self._lock:
            prev = self._resources.get(norm)
            if prev is None:
                raise KeyError(f"Resource {norm!r} not registered.")
            nxt_rev = prev.revision + 1
            nxt_etag = self._make_etag(raw, nxt_rev, weak=prev.weak_etag)
            self._resources[norm] = _HostedResource(
                data=raw,
                content_type=prev.content_type,
                etag=nxt_etag,
                revision=nxt_rev,
                weak_etag=prev.weak_etag,
                simulate_broken_200=prev.simulate_broken_200,
            )
            return nxt_etag

    def set_after_request_hook(
        self,
        hook: Callable[[dict[str, Any], FileVisorCompatibleRangeServer], None] | None,
    ) -> None:
        with self._lock:
            self._after_request_hook = hook

    def start_background(self) -> Self:
        if self._thread is None:
            self._thread = threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> Self:
        return self.start_background()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> None:
        self.stop()


class _RangeRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "VLFileVisorRange/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _record_and_hook(self, entry: dict[str, Any]) -> None:
        srv: FileVisorCompatibleRangeServer = self.server  # type: ignore[assignment]
        with srv._lock:
            srv.request_log.append(entry)
            hook = srv._after_request_hook
        if hook is not None:
            hook(entry, srv)

    def _send_json_error(
        self,
        status: int,
        message: str,
        *,
        head: bool = False,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        body = json.dumps({"error": message}, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(0 if head else len(body)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _lookup(self) -> tuple[str, _HostedResource | None]:
        path = urlsplit(self.path).path
        srv: FileVisorCompatibleRangeServer = self.server  # type: ignore[assignment]
        with srv._lock:
            return path, srv._resources.get(path)

    def do_HEAD(self) -> None:
        path, res = self._lookup()
        if res is None:
            self._send_json_error(404, "Resource not found", head=True)
            self._record_and_hook({"method": "HEAD", "path": path, "status": 404, "bytes_sent": 0})
            return
        if_match = self.headers.get("If-Match")
        if if_match is not None and if_match != res.etag:
            self._send_json_error(412, "Precondition Failed", head=True, extra_headers={"ETag": res.etag})
            self._record_and_hook({"method": "HEAD", "path": path, "status": 412, "bytes_sent": 0, "etag": res.etag})
            return
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", res.content_type)
        self.send_header("Content-Length", str(len(res.data)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", res.etag)
        self.end_headers()
        self._record_and_hook(
            {"method": "HEAD", "path": path, "status": 200, "bytes_sent": 0, "etag": res.etag}
        )

    def do_GET(self) -> None:
        path, res = self._lookup()
        if res is None:
            self._send_json_error(404, "Resource not found")
            self._record_and_hook({"method": "GET", "path": path, "status": 404, "bytes_sent": 0})
            return

        if_match = self.headers.get("If-Match")
        if if_match is not None and if_match != res.etag:
            self._send_json_error(
                412,
                "ETag precondition failed: resource revision changed",
                extra_headers={"ETag": res.etag},
            )
            self._record_and_hook(
                {
                    "method": "GET",
                    "path": path,
                    "range": self.headers.get("Range"),
                    "if_match": if_match,
                    "status": 412,
                    "bytes_sent": 0,
                    "etag": res.etag,
                }
            )
            return

        if_range = self.headers.get("If-Range")
        if if_range is not None and if_range != res.etag:
            self._send_json_error(
                412,
                "If-Range revision pin no longer matches resource",
                extra_headers={"ETag": res.etag},
            )
            self._record_and_hook(
                {
                    "method": "GET",
                    "path": path,
                    "range": self.headers.get("Range"),
                    "if_range": if_range,
                    "status": 412,
                    "bytes_sent": 0,
                    "etag": res.etag,
                }
            )
            return

        if res.simulate_broken_200:
            body = res.data
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", res.content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", res.etag)
            self.end_headers()
            self.wfile.write(body)
            self._record_and_hook(
                {"method": "GET", "path": path, "status": 200, "bytes_sent": len(body), "etag": res.etag}
            )
            return

        rng_hdr = (self.headers.get("Range") or "").strip()
        m = _REQ_RANGE_RE.fullmatch(rng_hdr)
        if m is None:
            self._send_json_error(
                416,
                "Explicit Range: bytes=<start>-<end> header is required; full-object GET is disabled",
                extra_headers={"Content-Range": f"bytes */{len(res.data)}"},
            )
            self._record_and_hook({"method": "GET", "path": path, "range": rng_hdr, "status": 416, "bytes_sent": 0})
            return

        start, end = int(m.group(1)), int(m.group(2))
        total = len(res.data)
        if end < start or start >= total:
            self._send_json_error(
                416,
                "Requested byte range is not satisfiable",
                extra_headers={"Content-Range": f"bytes */{total}"},
            )
            self._record_and_hook({"method": "GET", "path": path, "range": rng_hdr, "status": 416, "bytes_sent": 0})
            return

        actual_end = min(end, total - 1)
        body = res.data[start : actual_end + 1]
        scope = "complete-object" if (start == 0 and actual_end == total - 1) else "verified-range"
        self.send_response(206)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", res.content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Range", f"bytes {start}-{actual_end}/{total}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", res.etag)
        self.send_header("X-FileVisor-Scope", scope)
        self.end_headers()
        self.wfile.write(body)
        self._record_and_hook(
            {
                "method": "GET",
                "path": path,
                "range": rng_hdr,
                "if_match": if_match,
                "status": 206,
                "bytes_sent": len(body),
                "start": start,
                "end": actual_end,
                "etag": res.etag,
            }
        )


# ============================================================================
# Real Standard Format Builders (Safetensors, VL-Indexed Doc, PKZIP, Sorted Table)
# ============================================================================


def build_safetensors_bytes(
    tensors: Mapping[str, tuple[str, Sequence[int], bytes]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> bytes:
    """Build a real HuggingFace `.safetensors` binary buffer (`[u64 header_len][JSON header][payload]`)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    payload = bytearray()
    for name, (dtype, shape, raw_bytes) in tensors.items():
        if dtype not in _SAFETENSORS_DTYPES:
            raise IntentionObservationError(f"Unsupported safetensors dtype {dtype!r}.")
        itemsize = _SAFETENSORS_DTYPES[dtype][0]
        expected_elems = math.prod(int(d) for d in shape) if shape else 1
        if len(raw_bytes) != expected_elems * itemsize:
            raise IntentionObservationError(
                f"Tensor {name!r} byte length {len(raw_bytes)} != shape {shape} * {itemsize}."
            )
        start = len(payload)
        payload.extend(raw_bytes)
        end = len(payload)
        header[str(name)] = {
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [start, end],
        }
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload)


def build_indexed_document_bytes(
    sections: Sequence[Mapping[str, Any]],
    *,
    document_title: str = "VL Indexed Document",
) -> bytes:
    """Build a real `VLIDX1` trailer-indexed multi-section document container."""
    body = bytearray()
    toc_entries: list[dict[str, Any]] = []
    for idx, sec in enumerate(sections):
        sec_id = str(sec["id"])
        title = str(sec.get("title", sec_id))
        kind = str(sec.get("kind", "text"))
        tags = [str(t) for t in (sec.get("tags") or [])]
        raw_content = sec["content"]
        if isinstance(raw_content, bytes):
            sec_bytes = raw_content
        elif isinstance(raw_content, str):
            sec_bytes = raw_content.encode("utf-8")
        else:
            sec_bytes = canonical_bytes(raw_content)
        offset = len(body)
        body.extend(sec_bytes)
        toc_entries.append(
            {
                "id": sec_id,
                "index": idx,
                "kind": kind,
                "length": len(sec_bytes),
                "offset": offset,
                "sha256": sha256_hex(sec_bytes),
                "tags": tags,
                "title": title,
            }
        )
    toc_doc = {
        "document_title": document_title,
        "format": "vl_indexed_doc.v1",
        "section_count": len(toc_entries),
        "sections": toc_entries,
    }
    toc_bytes = canonical_bytes(toc_doc)
    return bytes(body) + toc_bytes + struct.pack("<Q", len(toc_bytes)) + VL_INDEXED_DOC_MAGIC


def build_zip_archive_bytes(entries: Mapping[str, bytes | str], *, compress: bool = True) -> bytes:
    """Build a real PKZIP archive buffer for remote HTTP-206 EOCD -> Central Directory -> Entry observation."""
    buf = io.BytesIO()
    comp = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(buf, mode="w", compression=comp) as zf:
        for name, val in entries.items():
            zf.writestr(name, val.encode("utf-8") if isinstance(val, str) else val)
    return buf.getvalue()


# ============================================================================
# Intention-to-Observation Runtime
# ============================================================================


def _decode_typed_elements(dtype: str, raw: bytes) -> list[int | float | bool]:
    itemsize, fmt = _SAFETENSORS_DTYPES[dtype]
    if len(raw) % itemsize != 0:
        raise IntentionObservationError(f"Slice byte length {len(raw)} not aligned to {dtype} ({itemsize}B).")
    count = len(raw) // itemsize
    if dtype == "BF16":
        u16s = struct.unpack(f"<{count}H", raw)
        return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]
    base_fmt = fmt.removeprefix("<")
    endian = "<" if fmt.startswith("<") else ""
    vals = list(struct.unpack(f"{endian}{count}{base_fmt}", raw))
    for v in vals:
        if isinstance(v, float) and not math.isfinite(v):
            raise IntentionObservationError("Decoded non-finite float value in tensor slice.")
    return vals


def _compare_keys(a: Any, b: Any, *, key_type: str = "auto") -> int:
    if key_type == "int":
        ia, ib = int(a), int(b)
        return -1 if ia < ib else (1 if ia > ib else 0)
    if key_type == "float":
        fa, fb = float(a), float(b)
        return -1 if fa < fb else (1 if fa > fb else 0)
    if key_type == "str":
        sa, sb = str(a), str(b)
        return -1 if sa < sb else (1 if sa > sb else 0)
    # auto
    try:
        ia, ib = int(a), int(b)
        return -1 if ia < ib else (1 if ia > ib else 0)
    except (TypeError, ValueError):
        sa, sb = str(a), str(b)
        return -1 if sa < sb else (1 if sa > sb else 0)


@dataclass(frozen=True)
class IntentionObservationResult:
    """Verified, digest-sealed result of an intention-driven partial HTTP-206 observation."""

    receipt: dict[str, Any]
    structure: SparseObservedStructure

    @property
    def answer(self) -> Any:
        return self.receipt["answer"]

    @property
    def telemetry(self) -> dict[str, Any]:
        return dict(self.receipt["telemetry"])

    @property
    def receipt_sha256(self) -> str:
        return str(self.receipt["receipt_sha256"])


def verify_intention_observation_receipt(receipt: Mapping[str, Any]) -> bool:
    """Independently verify a `vl.intention-observation-receipt.v1` receipt and all nested FileVisor receipts."""
    if not isinstance(receipt, Mapping):
        return False
    if receipt.get("schema") != INTENTION_OBSERVATION_RECEIPT_SCHEMA:
        return False
    declared = receipt.get("receipt_sha256")
    if type(declared) is not str or _HEX64_RE.fullmatch(declared) is None:
        return False
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    try:
        expected = domain_digest(INTENTION_OBSERVATION_RECEIPT_SCHEMA, body)
        answer_sha = sha256_hex(canonical_bytes(receipt.get("answer")))
    except CanonicalError:
        return False
    if declared != expected:
        return False
    if receipt.get("result_sha256") != answer_sha:
        return False

    if receipt.get("status") != "verified":
        return False
    telemetry = receipt.get("telemetry")
    if not isinstance(telemetry, Mapping):
        return False
    if receipt.get("etag") != telemetry.get("etag") or receipt.get("revision_id") != telemetry.get("revision_id"):
        return False
    ranges = telemetry.get("ranges_fetched")
    if not isinstance(ranges, list) or not ranges:
        return False
    sum_len = sum(int(r["length"]) for r in ranges)
    bytes_obs = telemetry.get("bytes_observed")
    retained = telemetry.get("retained_bytes")
    total_b = telemetry.get("total_bytes")
    if type(bytes_obs) is not int or bytes_obs != sum_len:
        return False
    if type(retained) is not int or not (0 <= retained <= bytes_obs):
        return False
    if type(total_b) is not int or total_b < 1:
        return False
    etag = telemetry.get("etag")
    if type(etag) is not str or not etag or etag.startswith("W/"):
        return False

    fv_list = receipt.get("filevisor_receipts")
    if not isinstance(fv_list, list) or len(fv_list) != len(ranges):
        return False
    for rng_info, raw_r in zip(ranges, fv_list, strict=True):
        if not isinstance(raw_r, Mapping):
            return False
        try:
            rec = ObservationReceipt(
                source_id=str(raw_r["source_id"]),
                revision_id=str(raw_r["revision_id"]),
                locator=dict(raw_r["locator"]),
                result_digest=str(raw_r["result_digest"]),
                epistemic_status=str(raw_r["epistemic_status"]),
                evidence_scope=str(raw_r["evidence_scope"]),
                resources=dict(raw_r["resources"]),
                revision_strength=str(raw_r["revision_strength"]),
                receipt_digest=str(raw_r["receipt_digest"]),
            )
        except (KeyError, TypeError, ValueError):
            return False
        if not rec.verify():
            return False
        if (
            rec.locator.get("start") != rng_info.get("start")
            or rec.locator.get("end") != rng_info.get("end")
            or rec.result_digest != rng_info.get("sha256")
            or rec.revision_id != receipt.get("revision_id")
        ):
            return False
    return True


class IntentionObservationRuntime:
    """Headless Intention-to-Observation Runtime over FileVisor-compatible HTTP-206 strong-ETag sources."""

    def __init__(
        self,
        *,
        allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
        default_budget: ResourceBudget | None = None,
        require_strong_etag: bool = True,
    ) -> None:
        self.allowed_hosts = tuple(allowed_hosts)
        self.default_budget = default_budget or ResourceBudget(
            max_bytes=1_048_576,
            max_total_bytes=4_194_304,
            max_requests=64,
            max_memory_bytes=4_194_304,
            timeout_seconds=15.0,
        )
        self.require_strong_etag = bool(require_strong_etag)

    def observe_url(
        self,
        url: str,
        intention: Mapping[str, Any],
        *,
        allowed_hosts: Sequence[str] | None = None,
        budget: ResourceBudget | None = None,
        require_strong_etag: bool | None = None,
    ) -> IntentionObservationResult:
        """Execute an intention-conditioned observation against a remote HTTP-206 strong-ETag URL."""
        client = PinnedRangeHttpClient(
            url,
            allowed_hosts=tuple(allowed_hosts) if allowed_hosts is not None else self.allowed_hosts,
            budget=budget or self.default_budget,
            require_strong_etag=self.require_strong_etag if require_strong_etag is None else require_strong_etag,
        )
        return self._run_observation(client, intention)

    def observe_source(
        self,
        filevisor_source: Any,
        intention: Mapping[str, Any],
        *,
        require_strong_etag: bool | None = None,
    ) -> IntentionObservationResult:
        """Execute an intention-conditioned observation over an existing `filevisor.http_range.RemoteHTTPSource`."""
        adapter = FileVisorSourceAdapter(
            filevisor_source,
            require_strong_etag=self.require_strong_etag if require_strong_etag is None else require_strong_etag,
        )
        return self._run_observation(adapter, intention)

    def _run_observation(
        self,
        client: PinnedRangeHttpClient | FileVisorSourceAdapter,
        intention: Mapping[str, Any],
    ) -> IntentionObservationResult:
        if not isinstance(intention, Mapping) or not isinstance(intention.get("kind"), str):
            raise IntentionObservationError("intention must be a mapping containing string 'kind'.")
        kind = str(intention["kind"]).strip().lower()

        # Step (a): Coarse metadata discovery (HEAD: 0 payload bytes, pins total_bytes & strong ETag!)
        desc = client.describe()
        if desc.size is None or desc.size < 1:
            raise IntentionObservationError("Remote source must have a positive known byte length.")

        if kind == "query_tensor_slice":
            answer, structure = self._observe_safetensors_slice(client, desc, intention)
        elif kind == "extract_section":
            answer, structure = self._observe_section(client, desc, intention)
        elif kind == "query_tabular_record":
            answer, structure = self._observe_sorted_tabular_record(client, desc, intention)
        elif kind == "find_pattern":
            answer, structure = self._observe_find_pattern(client, desc, intention)
        else:
            raise IntentionObservationError(
                f"Unsupported observation intention kind {kind!r}; expected one of "
                "'query_tensor_slice', 'extract_section', 'query_tabular_record', 'find_pattern'."
            )

        total_bytes = int(desc.size)
        bytes_observed = int(client.bytes_observed)
        retained_bytes = int(structure.retained_bytes)
        ratio = round(bytes_observed / float(total_bytes), 8)
        result_sha = sha256_hex(canonical_bytes(answer))

        telemetry = {
            "bytes_observed": bytes_observed,
            "etag": str(desc.etag or ""),
            "full_download_avoided": bytes_observed < total_bytes,
            "http_requests": int(client.http_requests),
            "observation_ratio": ratio,
            "ranges_fetched": [r.to_telemetry_dict() for r in client.ranges_fetched],
            "retained_bytes": retained_bytes,
            "revision_id": desc.revision_id,
            "revision_strength": desc.revision_strength,
            "total_bytes": total_bytes,
        }
        receipt_body: dict[str, Any] = {
            "schema": INTENTION_OBSERVATION_RECEIPT_SCHEMA,
            "status": "verified",
            "source_url": safe_source_locator(client.url),
            "source_id": desc.source_id,
            "revision_id": desc.revision_id,
            "etag": str(desc.etag or ""),
            "revision_strength": desc.revision_strength,
            "intention": dict(intention),
            "answer": answer,
            "result_sha256": result_sha,
            "structure": structure.to_summary_dict(),
            "telemetry": telemetry,
            "filevisor_receipts": [r.to_dict() for r in client.filevisor_receipts],
        }
        receipt_body["receipt_sha256"] = domain_digest(INTENTION_OBSERVATION_RECEIPT_SCHEMA, receipt_body)
        return IntentionObservationResult(receipt=receipt_body, structure=structure)

    # ------------------------------------------------------------------
    # Strategy 1: Real `.safetensors` Tensor Header + Targeted Slice
    # ------------------------------------------------------------------
    def _observe_safetensors_slice(
        self,
        client: PinnedRangeHttpClient | FileVisorSourceAdapter,
        desc: SourceDescriptor,
        intention: Mapping[str, Any],
    ) -> tuple[dict[str, Any], SparseObservedStructure]:
        assert desc.size is not None
        total = desc.size
        if total < 10:
            raise IntentionObservationError("Resource too small to be a valid .safetensors file.")

        tensor_name = intention.get("tensor")
        if type(tensor_name) is not str or not tensor_name:
            raise IntentionObservationError("query_tensor_slice requires non-empty string 'tensor'.")

        # Coarse Probe 1: 8-byte little-endian uint64 header length
        obs_len, rng_len = client.read_range(0, 8, phase="coarse_header_len")
        header_len = struct.unpack("<Q", obs_len.data)[0]
        max_hdr = int(intention.get("max_header_bytes", 1_048_576))
        if header_len < 2 or header_len > max_hdr or 8 + header_len > total:
            raise IntentionObservationError(f"Invalid .safetensors header length {header_len} for size {total}.")

        # Coarse Probe 2: JSON tensor directory header ONLY
        obs_hdr, rng_hdr = client.read_range(8, header_len, phase="coarse_tensor_index")
        try:
            header_obj = parse_strict_json(obs_hdr.data)
        except CanonicalError as exc:
            raise IntentionObservationError(f"Malformed .safetensors JSON header: {exc}") from exc
        if not isinstance(header_obj, dict):
            raise IntentionObservationError(".safetensors header must be a JSON object.")

        payload_base = 8 + header_len
        structure = SparseObservedStructure(root_id="safetensors:root", total_source_bytes=total, source_kind="safetensors")
        structure.record_range(rng_len)
        structure.record_range(rng_hdr)
        structure.add_node(
            StructuralNode(
                node_id="safetensors:header",
                kind="tensor_index",
                label="header",
                byte_start=8,
                byte_end=8 + header_len - 1,
                observed=True,
                metadata={"header_bytes": header_len, "tensor_count": sum(1 for k in header_obj if k != "__metadata__")},
                payload_sha256=obs_hdr.content_digest,
            )
        )
        structure.add_edge("safetensors:root", "has_index", "safetensors:header")

        for name, meta in sorted(header_obj.items()):
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            offs = meta.get("data_offsets")
            if isinstance(offs, list) and len(offs) == 2:
                t_start = payload_base + int(offs[0])
                t_end = payload_base + int(offs[1]) - 1
            else:
                t_start, t_end = None, None
            tid = f"tensor:{name}"
            structure.add_node(
                StructuralNode(
                    node_id=tid,
                    kind="tensor_metadata",
                    label=name,
                    byte_start=t_start,
                    byte_end=t_end,
                    observed=False,
                    metadata={"dtype": meta.get("dtype"), "shape": meta.get("shape")},
                )
            )
            structure.add_edge("safetensors:header", "indexes_tensor", tid)

        if tensor_name not in header_obj or tensor_name == "__metadata__":
            raise IntentionObservationError(f"Tensor {tensor_name!r} not found in .safetensors header.")
        tmeta = header_obj[tensor_name]
        dtype = str(tmeta["dtype"])
        if dtype not in _SAFETENSORS_DTYPES:
            raise IntentionObservationError(f"Unsupported tensor dtype {dtype!r}.")
        itemsize = _SAFETENSORS_DTYPES[dtype][0]
        shape = [int(d) for d in tmeta["shape"]]
        rel_start, rel_end = int(tmeta["data_offsets"][0]), int(tmeta["data_offsets"][1])
        total_elems = math.prod(shape) if shape else 1
        if (
            rel_start < 0
            or rel_end < rel_start
            or payload_base + rel_end > total
            or rel_end - rel_start != total_elems * itemsize
        ):
            raise IntentionObservationError(f"Tensor {tensor_name!r} data_offsets inconsistent with shape/dtype/bounds.")

        slice_spec = intention.get("slice") or {}
        if "row_start" in slice_spec or "row_end" in slice_spec:
            if not shape:
                raise IntentionObservationError("Row slicing requires a tensor with rank >= 1.")
            row_stride = math.prod(shape[1:]) if len(shape) > 1 else 1
            r0 = int(slice_spec.get("row_start", 0))
            r1 = int(slice_spec.get("row_end", min(shape[0], r0 + 1)))
            if r0 < 0 or r1 <= r0 or r1 > shape[0]:
                raise IntentionObservationError(f"Invalid row slice [{r0}, {r1}) for shape {shape}.")
            elem_start = r0 * row_stride
            elem_end = r1 * row_stride
            slice_shape = [r1 - r0, *shape[1:]]
        else:
            elem_start = int(slice_spec.get("element_start", 0))
            elem_end = int(slice_spec.get("element_end", min(total_elems, elem_start + 16)))
            if elem_start < 0 or elem_end <= elem_start or elem_end > total_elems:
                raise IntentionObservationError(f"Invalid element slice [{elem_start}, {elem_end}) for {total_elems} elements.")
            slice_shape = [elem_end - elem_start]

        byte_start = payload_base + rel_start + elem_start * itemsize
        byte_len = (elem_end - elem_start) * itemsize
        if byte_start + byte_len > total:
            raise IntentionObservationError("Computed tensor slice exceeds remote source bounds.")

        # Step (c): Targeted HTTP-206 Range fetch with If-Match strong-ETag pinning
        obs_slice, rng_slice = client.read_range(byte_start, byte_len, phase="targeted_tensor_slice")
        structure.record_range(rng_slice)

        values = _decode_typed_elements(dtype, obs_slice.data)
        slice_node_id = f"tensor_slice:{tensor_name}[{elem_start}:{elem_end}]"
        structure.add_node(
            StructuralNode(
                node_id=slice_node_id,
                kind="tensor_slice",
                label=f"{tensor_name}[{elem_start}:{elem_end}]",
                byte_start=obs_slice.start,
                byte_end=obs_slice.end,
                observed=True,
                metadata={
                    "dtype": dtype,
                    "element_count": len(values),
                    "slice_shape": slice_shape,
                },
                payload_sha256=obs_slice.content_digest,
            )
        )
        structure.add_edge(f"tensor:{tensor_name}", "observed_slice", slice_node_id)

        answer = {
            "byte_end": obs_slice.end,
            "byte_start": obs_slice.start,
            "dtype": dtype,
            "element_end": elem_end,
            "element_start": elem_start,
            "full_shape": shape,
            "metadata": header_obj.get("__metadata__", {}),
            "navigation_path": structure.path_to(slice_node_id),
            "slice_sha256": obs_slice.content_digest,
            "slice_shape": slice_shape,
            "tensor": tensor_name,
            "tensor_count_in_file": sum(1 for k in header_obj if k != "__metadata__"),
            "values": values,
        }
        return answer, structure

    # ------------------------------------------------------------------
    # Strategy 2: Extract Section from PKZIP `.zip` or `VLIDX1` Indexed Document
    # ------------------------------------------------------------------
    def _observe_section(
        self,
        client: PinnedRangeHttpClient | FileVisorSourceAdapter,
        desc: SourceDescriptor,
        intention: Mapping[str, Any],
    ) -> tuple[dict[str, Any], SparseObservedStructure]:
        assert desc.size is not None
        fmt = str(intention.get("format", "auto")).lower()
        if fmt == "zip":
            return self._observe_zip_entry(client, desc, intention)
        if fmt == "vl_indexed_doc":
            return self._observe_vl_indexed_section(client, desc, intention)
        if fmt != "auto":
            raise IntentionObservationError(f"Unsupported section container format {fmt!r}.")

        # Auto-detect via minimal 16-byte tail probe (zero wasted transfer!)
        total = desc.size
        tail_probe_len = min(total, 16)
        obs_tail, rng_tail = client.read_range(total - tail_probe_len, tail_probe_len, phase="coarse_format_probe")
        if obs_tail.data.endswith(VL_INDEXED_DOC_MAGIC):
            return self._observe_vl_indexed_section(client, desc, intention, tail_probe=(obs_tail, rng_tail))
        return self._observe_zip_entry(client, desc, intention, initial_probe=(obs_tail, rng_tail))

    def _observe_vl_indexed_section(
        self,
        client: PinnedRangeHttpClient | FileVisorSourceAdapter,
        desc: SourceDescriptor,
        intention: Mapping[str, Any],
        *,
        tail_probe: tuple[RangeObservation, ObservedByteRange] | None = None,
    ) -> tuple[dict[str, Any], SparseObservedStructure]:
        assert desc.size is not None
        total = desc.size
        if total < 16:
            raise IntentionObservationError("Resource too small for VLIDX1 trailer.")
        if tail_probe is None:
            obs_tail, rng_tail = client.read_range(total - 16, 16, phase="coarse_trailer")
        else:
            obs_tail, rng_tail = tail_probe
        if len(obs_tail.data) < 16 or not obs_tail.data.endswith(VL_INDEXED_DOC_MAGIC):
            raise IntentionObservationError("VLIDX1 magic trailer not found.")
        toc_len = struct.unpack("<Q", obs_tail.data[-16:-8])[0]
        if toc_len < 2 or toc_len > total - 16:
            raise IntentionObservationError(f"Invalid VLIDX1 TOC length {toc_len} for size {total}.")

        toc_start = total - 16 - toc_len
        obs_toc, rng_toc = client.read_range(toc_start, toc_len, phase="coarse_toc_index")
        toc = parse_strict_json(obs_toc.data)
        if not isinstance(toc, dict) or not isinstance(toc.get("sections"), list):
            raise IntentionObservationError("Malformed VLIDX1 TOC JSON.")

        structure = SparseObservedStructure(root_id="doc:root", total_source_bytes=total, source_kind="vl_indexed_doc")
        structure.record_range(rng_tail)
        structure.record_range(rng_toc)
        structure.add_node(
            StructuralNode(
                node_id="doc:toc",
                kind="table_of_contents",
                label=str(toc.get("document_title", "toc")),
                byte_start=toc_start,
                byte_end=toc_start + toc_len - 1,
                observed=True,
                metadata={"section_count": len(toc["sections"])},
                payload_sha256=obs_toc.content_digest,
            )
        )
        structure.add_edge("doc:root", "has_toc", "doc:toc")

        target_id = intention.get("section_id")
        target_title = intention.get("title_contains")
        target_tag = intention.get("tag")
        matched_entry: dict[str, Any] | None = None

        for entry in toc["sections"]:
            eid = str(entry["id"])
            off = int(entry["offset"])
            ln = int(entry["length"])
            nid = f"section:{eid}"
            structure.add_node(
                StructuralNode(
                    node_id=nid,
                    kind=str(entry.get("kind", "section")),
                    label=str(entry.get("title", eid)),
                    byte_start=off,
                    byte_end=off + ln - 1 if ln > 0 else off,
                    observed=False,
                    metadata={"tags": list(entry.get("tags", [])), "expected_sha256": entry.get("sha256")},
                )
            )
            structure.add_edge("doc:toc", "contains_section", nid)
            if matched_entry is None and (
                (target_id is not None and eid == str(target_id))
                or (target_title is not None and str(target_title).lower() in str(entry.get("title", "")).lower())
                or (target_tag is not None and str(target_tag) in (entry.get("tags") or []))
            ):
                matched_entry = entry

        if matched_entry is None:
            raise IntentionObservationError(
                f"No section matched section_id={target_id!r}, title_contains={target_title!r}, tag={target_tag!r}."
            )

        sec_off = int(matched_entry["offset"])
        sec_len = int(matched_entry["length"])
        if sec_off < 0 or sec_len < 1 or sec_off + sec_len > toc_start:
            raise IntentionObservationError(f"Section {matched_entry['id']!r} bounds [{sec_off}, +{sec_len}) invalid.")

        obs_sec, rng_sec = client.read_range(sec_off, sec_len, phase="targeted_section")
        structure.record_range(rng_sec)

        expected_sha = matched_entry.get("sha256")
        if expected_sha is not None and obs_sec.content_digest != expected_sha:
            raise IntentionObservationError(
                f"Section {matched_entry['id']!r} SHA-256 mismatch: TOC declared {expected_sha}, observed {obs_sec.content_digest}."
            )

        nid = f"section:{matched_entry['id']}"
        structure.add_node(
            StructuralNode(
                node_id=nid,
                kind=str(matched_entry.get("kind", "section")),
                label=str(matched_entry.get("title", matched_entry["id"])),
                byte_start=obs_sec.start,
                byte_end=obs_sec.end,
                observed=True,
                metadata={"tags": list(matched_entry.get("tags", [])), "verified_against_toc": True},
                payload_sha256=obs_sec.content_digest,
            )
        )

        decode_as = str(intention.get("decode", matched_entry.get("kind", "utf-8"))).lower()
        decoded: Any
        if decode_as == "json":
            decoded = parse_strict_json(obs_sec.data)
        elif decode_as in ("bytes", "base64", "binary"):
            decoded = base64.b64encode(obs_sec.data).decode("ascii")
        else:
            decoded = obs_sec.data.decode("utf-8", errors="strict")

        answer = {
            "byte_end": obs_sec.end,
            "byte_start": obs_sec.start,
            "content": decoded,
            "document_title": str(toc.get("document_title", "")),
            "navigation_path": structure.path_to(nid),
            "section_count_in_document": len(toc["sections"]),
            "section_id": str(matched_entry["id"]),
            "section_sha256": obs_sec.content_digest,
            "title": str(matched_entry.get("title", matched_entry["id"])),
        }
        return answer, structure

    def _observe_zip_entry(
        self,
        client: PinnedRangeHttpClient | FileVisorSourceAdapter,
        desc: SourceDescriptor,
        intention: Mapping[str, Any],
        *,
        initial_probe: tuple[RangeObservation, ObservedByteRange] | None = None,
    ) -> tuple[dict[str, Any], SparseObservedStructure]:
        assert desc.size is not None
        total = desc.size
        if total < 22:
            raise IntentionObservationError("Resource too small to be a valid PKZIP archive.")

        target_name = intention.get("entry_name") or intention.get("section_id")
        if type(target_name) is not str or not target_name:
            raise IntentionObservationError("ZIP extract_section requires 'entry_name' or 'section_id'.")

        # Coarse Probe 1: Read tail <= 4096 B to locate PKZIP EOCD (`PK\x05\x06`)
        eocd_window = min(total, int(intention.get("eocd_probe_bytes", 4096)))
        obs_eocd, rng_eocd = client.read_range(total - eocd_window, eocd_window, phase="coarse_zip_eocd")
        eocd_pos = obs_eocd.data.rfind(b"PK\x05\x06")
        if eocd_pos < 0 or eocd_pos + 22 > len(obs_eocd.data):
            raise IntentionObservationError("PKZIP End-of-Central-Directory (PK\\x05\\x06) not found in tail probe.")
        _, _, _, _, total_entries, cd_size, cd_offset, _ = struct.unpack(
            "<4sHHHHIIH", obs_eocd.data[eocd_pos : eocd_pos + 22]
        )
        if cd_offset + cd_size > total or cd_size < 46:
            raise IntentionObservationError(f"Invalid PKZIP central directory bounds [{cd_offset}, +{cd_size}).")

        # Coarse Probe 2: Read Central Directory ONLY
        obs_cd, rng_cd = client.read_range(cd_offset, cd_size, phase="coarse_zip_central_dir")

        structure = SparseObservedStructure(root_id="zip:root", total_source_bytes=total, source_kind="pkzip")
        if initial_probe is not None:
            structure.record_range(initial_probe[1])
        structure.record_range(rng_eocd)
        structure.record_range(rng_cd)
        structure.add_node(
            StructuralNode(
                node_id="zip:central_directory",
                kind="zip_directory",
                label="central_directory",
                byte_start=cd_offset,
                byte_end=cd_offset + cd_size - 1,
                observed=True,
                metadata={"entry_count": total_entries},
                payload_sha256=obs_cd.content_digest,
            )
        )
        structure.add_edge("zip:root", "has_directory", "zip:central_directory")

        # Parse all Central Directory entries
        pos = 0
        cd_bytes = obs_cd.data
        entries: list[dict[str, Any]] = []
        while pos + 46 <= len(cd_bytes) and cd_bytes[pos : pos + 4] == b"PK\x01\x02":
            (
                _sig,
                _ver_made,
                _ver_need,
                _flags,
                method,
                _mtime,
                _mdate,
                crc32,
                comp_size,
                uncomp_size,
                fname_len,
                extra_len,
                comment_len,
                _disk_no,
                _int_attr,
                _ext_attr,
                local_off,
            ) = struct.unpack("<4sHHHHHHIIIHHHHHII", cd_bytes[pos : pos + 46])
            name_start = pos + 46
            name_end = name_start + fname_len
            entry_name = cd_bytes[name_start:name_end].decode("utf-8", errors="replace")
            info = {
                "compression_method": method,
                "compressed_size": comp_size,
                "crc32": crc32,
                "entry_name": entry_name,
                "local_header_offset": local_off,
                "uncompressed_size": uncomp_size,
            }
            entries.append(info)
            nid = f"zip_entry:{entry_name}"
            structure.add_node(
                StructuralNode(
                    node_id=nid,
                    kind="zip_entry",
                    label=entry_name,
                    byte_start=local_off,
                    byte_end=local_off + 30 + fname_len + comp_size - 1,
                    observed=False,
                    metadata={"compressed_size": comp_size, "uncompressed_size": uncomp_size, "method": method},
                )
            )
            structure.add_edge("zip:central_directory", "contains_entry", nid)
            pos = name_end + extra_len + comment_len

        chosen = next((e for e in entries if e["entry_name"] == target_name), None)
        if chosen is None:
            raise IntentionObservationError(f"ZIP entry {target_name!r} not found in Central Directory.")

        # Step (c): Fetch Local File Header (30 B) + exact compressed entry payload ONLY!
        loc_off = int(chosen["local_header_offset"])
        if loc_off < 0 or loc_off + 30 > total:
            raise IntentionObservationError(f"PKZIP local header offset {loc_off} out of bounds for size {total}.")
        obs_lh, rng_lh = client.read_range(loc_off, 30, phase="targeted_zip_local_header")
        structure.record_range(rng_lh)
        if obs_lh.data[:4] != b"PK\x03\x04":
            raise IntentionObservationError("Invalid PKZIP Local File Header signature.")
        lh_fname_len, lh_extra_len = struct.unpack("<HH", obs_lh.data[26:30])

        data_start = loc_off + 30 + lh_fname_len + lh_extra_len
        comp_size = int(chosen["compressed_size"])
        if data_start + comp_size > total:
            raise IntentionObservationError(
                f"PKZIP entry {target_name!r} payload [{data_start}, +{comp_size}) exceeds archive size {total}."
            )
        if comp_size == 0:
            raw_entry = b""
            payload_sha = sha256_hex(b"")
            data_end = data_start
        else:
            obs_payload, rng_payload = client.read_range(data_start, comp_size, phase="targeted_zip_entry_payload")
            structure.record_range(rng_payload)
            comp_bytes = obs_payload.data
            method = int(chosen["compression_method"])
            if method == 0:
                raw_entry = comp_bytes
            elif method == 8:
                raw_entry = zlib.decompress(comp_bytes, -15)
            else:
                raise IntentionObservationError(f"Unsupported ZIP compression method {method}.")
            payload_sha = sha256_hex(raw_entry)
            data_end = obs_payload.end

        actual_crc = zlib.crc32(raw_entry) & 0xFFFF_FFFF
        if actual_crc != int(chosen["crc32"]):
            raise IntentionObservationError(
                f"ZIP entry {target_name!r} CRC32 mismatch: expected {chosen['crc32']:#x}, actual {actual_crc:#x}."
            )

        nid = f"zip_entry:{target_name}"
        structure.add_node(
            StructuralNode(
                node_id=nid,
                kind="zip_entry",
                label=target_name,
                byte_start=data_start,
                byte_end=data_end,
                observed=True,
                metadata={
                    "compressed_size": comp_size,
                    "crc32": actual_crc,
                    "uncompressed_size": len(raw_entry),
                },
                payload_sha256=payload_sha,
            )
        )

        decode_as = str(intention.get("decode", "utf-8")).lower()
        decoded: Any
        if decode_as == "json":
            decoded = parse_strict_json(raw_entry)
        elif decode_as in ("bytes", "base64", "binary"):
            decoded = base64.b64encode(raw_entry).decode("ascii")
        else:
            decoded = raw_entry.decode("utf-8", errors="strict")

        answer = {
            "byte_end": data_end,
            "byte_start": data_start,
            "compressed_size": comp_size,
            "content": decoded,
            "crc32": actual_crc,
            "entry_count_in_archive": len(entries),
            "entry_name": target_name,
            "navigation_path": structure.path_to(nid),
            "payload_sha256": payload_sha,
            "uncompressed_size": len(raw_entry),
        }
        return answer, structure

    # ------------------------------------------------------------------
    # Strategy 3: Unindexed Sorted CSV / NDJSON O(log N) Binary Search
    # ------------------------------------------------------------------
    def _observe_sorted_tabular_record(
        self,
        client: PinnedRangeHttpClient | FileVisorSourceAdapter,
        desc: SourceDescriptor,
        intention: Mapping[str, Any],
    ) -> tuple[dict[str, Any], SparseObservedStructure]:
        assert desc.size is not None
        total = desc.size
        key_field = intention.get("key_field")
        if type(key_field) is not str or not key_field:
            raise IntentionObservationError("query_tabular_record requires non-empty string 'key_field'.")
        if "target_key" not in intention:
            raise IntentionObservationError("query_tabular_record requires 'target_key'.")
        target_key = intention["target_key"]
        key_type = str(intention.get("key_type", "auto")).lower()
        fmt = str(intention.get("format", "auto")).lower()
        probe_window = max(256, int(intention.get("probe_window_bytes", 1024)))

        # Step (a): Coarse header probe at offset 0
        head_len = min(total, probe_window)
        obs_head, rng_head = client.read_range(0, head_len, phase="coarse_table_header")
        head_text = obs_head.data.decode("utf-8", errors="strict")
        first_nl = head_text.find("\n")
        first_line = head_text[:first_nl].rstrip("\r") if first_nl >= 0 else head_text.rstrip("\r")

        if fmt == "auto":
            fmt = "ndjson" if first_line.lstrip().startswith("{") else "csv"
        if fmt not in ("csv", "ndjson"):
            raise IntentionObservationError(f"Unsupported tabular format {fmt!r}; expected 'csv' or 'ndjson'.")

        columns: list[str] = []
        if fmt == "csv":
            columns = next(csv.reader([first_line]))
            if key_field not in columns:
                raise IntentionObservationError(f"CSV header missing key_field {key_field!r}: {columns}.")
            data_start = first_nl + 1 if first_nl >= 0 else total
        else:
            data_start = 0

        structure = SparseObservedStructure(root_id="table:root", total_source_bytes=total, source_kind=f"sorted_{fmt}")
        structure.record_range(rng_head)
        structure.add_node(
            StructuralNode(
                node_id="table:schema",
                kind="table_header",
                label=fmt,
                byte_start=0,
                byte_end=max(0, data_start - 1),
                observed=True,
                metadata={"columns": columns, "format": fmt, "key_field": key_field},
                payload_sha256=obs_head.content_digest,
            )
        )
        structure.add_edge("table:root", "has_schema", "table:schema")

        def parse_record(line: str) -> dict[str, Any]:
            if fmt == "ndjson":
                obj = parse_strict_json(line)
                if not isinstance(obj, dict):
                    raise IntentionObservationError("NDJSON row must be a JSON object.")
                return obj
            vals = next(csv.reader([line]))
            if len(vals) != len(columns):
                raise IntentionObservationError(f"Malformed CSV row column count {len(vals)} != {len(columns)}.")
            return dict(zip(columns, vals, strict=True))

        def extract_complete_lines(buf: bytes, buf_start: int, *, include_first: bool) -> list[tuple[int, int, str]]:
            lines: list[tuple[int, int, str]] = []
            pos = 0
            if not include_first:
                nl0 = buf.find(b"\n")
                if nl0 < 0:
                    return []
                pos = nl0 + 1
            while pos < len(buf):
                nl = buf.find(b"\n", pos)
                if nl < 0:
                    if buf_start + len(buf) == total and pos < len(buf):
                        raw_ln = buf[pos:].rstrip(b"\r")
                        if raw_ln:
                            lines.append((buf_start + pos, buf_start + len(buf) - 1, raw_ln.decode("utf-8", errors="strict")))
                    break
                raw_ln = buf[pos:nl].rstrip(b"\r")
                if raw_ln:
                    lines.append((buf_start + pos, buf_start + nl - 1, raw_ln.decode("utf-8", errors="strict")))
                pos = nl + 1
            return lines

        # Check lines already inside the coarse header probe first (zero extra RTT if match is at top!)
        head_lines = extract_complete_lines(obs_head.data[data_start:], data_start, include_first=True)
        for rec_start, rec_end, line in head_lines:
            rec = parse_record(line)
            if _compare_keys(rec[key_field], target_key, key_type=key_type) == 0:
                nid = f"record:{target_key}"
                structure.add_node(
                    StructuralNode(
                        node_id=nid,
                        kind="tabular_record",
                        label=str(target_key),
                        byte_start=rec_start,
                        byte_end=rec_end,
                        observed=True,
                        metadata={"found": True, "key_field": key_field, "probes": 1},
                        payload_sha256=sha256_hex(line.encode("utf-8")),
                    )
                )
                structure.add_edge("table:schema", "matched_record", nid)
                return (
                    {
                        "byte_end": rec_end,
                        "byte_start": rec_start,
                        "format": fmt,
                        "found": True,
                        "key_field": key_field,
                        "navigation_path": structure.path_to(nid),
                        "probes": 1,
                        "record": rec,
                        "target_key": target_key,
                    },
                    structure,
                )

        # Binary search over byte offsets [lo, hi)
        lo = data_start
        hi = total
        probes = 1
        max_probes = int(intention.get("max_probes", 40))

        while lo < hi and probes < max_probes:
            mid = (lo + hi) // 2
            win_len = min(probe_window, total - mid)
            if win_len <= 0:
                break
            obs_p, rng_p = client.read_range(mid, win_len, phase=f"bsearch_probe_{probes}")
            structure.record_range(rng_p)
            probes += 1

            lines = extract_complete_lines(obs_p.data, mid, include_first=(mid == data_start))
            if not lines:
                # Mid fell inside the final line near `hi`; scan small tail slice from `lo`
                rem = hi - lo
                if rem <= probe_window * 2:
                    obs_fin, rng_fin = client.read_range(lo, rem, phase=f"bsearch_final_{probes}")
                    structure.record_range(rng_fin)
                    probes += 1
                    for r_s, r_e, ln in extract_complete_lines(obs_fin.data, lo, include_first=(lo == data_start)):
                        rec = parse_record(ln)
                        if _compare_keys(rec[key_field], target_key, key_type=key_type) == 0:
                            nid = f"record:{target_key}"
                            structure.add_node(
                                StructuralNode(
                                    node_id=nid,
                                    kind="tabular_record",
                                    label=str(target_key),
                                    byte_start=r_s,
                                    byte_end=r_e,
                                    observed=True,
                                    metadata={"found": True, "key_field": key_field, "probes": probes},
                                    payload_sha256=sha256_hex(ln.encode("utf-8")),
                                )
                            )
                            structure.add_edge("table:schema", "matched_record", nid)
                            return (
                                {
                                    "byte_end": r_e,
                                    "byte_start": r_s,
                                    "format": fmt,
                                    "found": True,
                                    "key_field": key_field,
                                    "navigation_path": structure.path_to(nid),
                                    "probes": probes,
                                    "record": rec,
                                    "target_key": target_key,
                                },
                                structure,
                            )
                break

            first_start, _first_end, first_ln = lines[0]
            first_rec = parse_record(first_ln)
            _last_start, last_end, last_ln = lines[-1]
            last_rec = parse_record(last_ln)

            probe_nid = f"probe:{probes - 1}"
            structure.add_node(
                StructuralNode(
                    node_id=probe_nid,
                    kind="bsearch_probe",
                    label=f"probe@{mid}",
                    byte_start=obs_p.start,
                    byte_end=obs_p.end,
                    observed=True,
                    metadata={"first_key": first_rec[key_field], "last_key": last_rec[key_field]},
                    payload_sha256=obs_p.content_digest,
                )
            )
            structure.add_edge("table:schema", "bsearch_probe", probe_nid)

            for r_s, r_e, ln in lines:
                rec = parse_record(ln)
                if _compare_keys(rec[key_field], target_key, key_type=key_type) == 0:
                    nid = f"record:{target_key}"
                    structure.add_node(
                        StructuralNode(
                            node_id=nid,
                            kind="tabular_record",
                            label=str(target_key),
                            byte_start=r_s,
                            byte_end=r_e,
                            observed=True,
                            metadata={"found": True, "key_field": key_field, "probes": probes},
                            payload_sha256=sha256_hex(ln.encode("utf-8")),
                        )
                    )
                    structure.add_edge(probe_nid, "matched_record", nid)
                    return (
                        {
                            "byte_end": r_e,
                            "byte_start": r_s,
                            "format": fmt,
                            "found": True,
                            "key_field": key_field,
                            "navigation_path": structure.path_to(nid),
                            "probes": probes,
                            "record": rec,
                            "target_key": target_key,
                        },
                        structure,
                    )

            cmp_first = _compare_keys(target_key, first_rec[key_field], key_type=key_type)
            cmp_last = _compare_keys(target_key, last_rec[key_field], key_type=key_type)
            if cmp_first < 0:
                if first_start <= lo:
                    # Target might sit strictly between `lo` and `first_start` (one partial line)
                    if mid > lo:
                        hi = mid
                    else:
                        break
                else:
                    hi = first_start
            elif cmp_last > 0:
                nxt_lo = last_end + 1
                if nxt_lo <= lo:
                    break
                lo = nxt_lo
            else:
                # Strictly between first_rec and last_rec in this window, yet absent from all lines -> not present!
                break

        return (
            {
                "byte_end": None,
                "byte_start": None,
                "format": fmt,
                "found": False,
                "key_field": key_field,
                "navigation_path": ["table:root", "table:schema"],
                "probes": probes,
                "record": None,
                "target_key": target_key,
            },
            structure,
        )

    # ------------------------------------------------------------------
    # Strategy 4: Targeted Pattern Search in Remote Byte Stream
    # ------------------------------------------------------------------
    def _observe_find_pattern(
        self,
        client: PinnedRangeHttpClient | FileVisorSourceAdapter,
        desc: SourceDescriptor,
        intention: Mapping[str, Any],
    ) -> tuple[dict[str, Any], SparseObservedStructure]:
        assert desc.size is not None
        total = desc.size
        if "pattern_hex" in intention:
            pattern = bytes.fromhex(str(intention["pattern_hex"]))
        elif "pattern" in intention and type(intention["pattern"]) is str:
            pattern = intention["pattern"].encode("utf-8")
        else:
            raise IntentionObservationError("find_pattern requires 'pattern' (utf-8 string) or 'pattern_hex'.")
        if not pattern:
            raise IntentionObservationError("Pattern must be non-empty.")

        chunk_size = max(len(pattern) + 16, int(intention.get("chunk_size", 4096)))
        max_matches = max(1, int(intention.get("max_matches", 1)))
        context_bytes = max(0, int(intention.get("context_bytes", 32)))
        max_bytes = int(intention.get("max_bytes_observed", client.budget.max_total_bytes if isinstance(client, PinnedRangeHttpClient) else 1_048_576))

        region = intention.get("region_hint") or {}
        scan_start = max(0, int(region.get("start", 0)))
        scan_end = min(total, scan_start + int(region["length"])) if "length" in region else total
        if scan_start >= scan_end:
            raise IntentionObservationError(f"Empty scan region [{scan_start}, {scan_end}).")

        structure = SparseObservedStructure(root_id="stream:root", total_source_bytes=total, source_kind="byte_stream")
        # Step (a): Minimal coarse magic/framing probe (<= 64 B) if scanning beyond offset 0
        if scan_start > 0:
            obs_m, rng_m = client.read_range(0, min(64, total), phase="coarse_stream_prefix")
            structure.record_range(rng_m)
            structure.add_node(
                StructuralNode(
                    node_id="stream:prefix",
                    kind="stream_prefix",
                    label="prefix[0:64]",
                    byte_start=obs_m.start,
                    byte_end=obs_m.end,
                    observed=True,
                    metadata={"prefix_hex": obs_m.data[:16].hex()},
                    payload_sha256=obs_m.content_digest,
                )
            )
            structure.add_edge("stream:root", "has_prefix", "stream:prefix")

        matches: list[dict[str, Any]] = []
        overlap = len(pattern) - 1
        pos = scan_start
        window_idx = 0
        seen_offsets: set[int] = set()

        while pos < scan_end and len(matches) < max_matches:
            req_len = min(chunk_size, scan_end - pos)
            if client.bytes_observed + req_len > max_bytes:
                raise ObservationBudgetExceeded(
                    f"find_pattern exceeded max_bytes_observed budget ({client.bytes_observed + req_len} > {max_bytes})."
                )
            obs_w, rng_w = client.read_range(pos, req_len, phase=f"pattern_window_{window_idx}")
            structure.record_range(rng_w)
            window_idx += 1

            search_from = 0
            while len(matches) < max_matches:
                idx = obs_w.data.find(pattern, search_from)
                if idx < 0:
                    break
                abs_off = obs_w.start + idx
                if abs_off not in seen_offsets:
                    seen_offsets.add(abs_off)
                    ctx_s = max(0, idx - context_bytes)
                    ctx_e = min(len(obs_w.data), idx + len(pattern) + context_bytes)
                    ctx_slice = obs_w.data[ctx_s:ctx_e]
                    match_nid = f"match:{abs_off}"
                    structure.add_node(
                        StructuralNode(
                            node_id=match_nid,
                            kind="pattern_match",
                            label=f"offset={abs_off}",
                            byte_start=abs_off,
                            byte_end=abs_off + len(pattern) - 1,
                            observed=True,
                            metadata={"context_start": obs_w.start + ctx_s, "context_end": obs_w.start + ctx_e - 1},
                            payload_sha256=sha256_hex(ctx_slice),
                        )
                    )
                    structure.add_edge("stream:root", "matched_pattern", match_nid)
                    matches.append(
                        {
                            "context_utf8": ctx_slice.decode("utf-8", errors="replace"),
                            "context_sha256": sha256_hex(ctx_slice),
                            "length": len(pattern),
                            "navigation_path": structure.path_to(match_nid),
                            "offset": abs_off,
                        }
                    )
                search_from = idx + 1

            if obs_w.end + 1 >= scan_end:
                break
            next_pos = obs_w.end + 1 - overlap
            if next_pos <= pos:
                break
            pos = next_pos

        answer = {
            "found": bool(matches),
            "match_count": len(matches),
            "matches": matches,
            "pattern_hex": pattern.hex(),
            "pattern_length": len(pattern),
            "windows_scanned": window_idx,
        }
        return answer, structure


# ============================================================================
# Capability Entrypoint (`vl.intention-observer`)
# ============================================================================


def execute_intention_capability(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical `vl.capability-envelope.v1` entrypoint for `vl.intention-observer`."""
    url = str(payload["url"])
    intention = dict(payload["intention"])
    allowed_hosts = tuple(payload.get("allowed_hosts") or DEFAULT_ALLOWED_HOSTS)
    budget_cfg = payload.get("budget") or {}
    budget = ResourceBudget(
        max_bytes=int(budget_cfg.get("max_bytes", 1_048_576)),
        max_total_bytes=int(budget_cfg.get("max_total_bytes", 4_194_304)),
        max_requests=int(budget_cfg.get("max_requests", 64)),
        max_memory_bytes=int(budget_cfg.get("max_memory_bytes", 4_194_304)),
        timeout_seconds=float(budget_cfg.get("timeout_seconds", 15.0)),
    )
    runtime = IntentionObservationRuntime(
        allowed_hosts=allowed_hosts,
        default_budget=budget,
        require_strong_etag=bool(payload.get("require_strong_etag", True)),
    )
    res = runtime.observe_url(url, intention)
    return res.receipt


__all__ = [
    "DEFAULT_ALLOWED_HOSTS",
    "INTENTION_OBSERVATION_RECEIPT_SCHEMA",
    "VL_INDEXED_DOC_MAGIC",
    "FileVisorCompatibleRangeServer",
    "FileVisorSourceAdapter",
    "IntentionObservationError",
    "IntentionObservationResult",
    "IntentionObservationRuntime",
    "ObservationBudgetExceeded",
    "ObservedByteRange",
    "PinnedRangeHttpClient",
    "RevisionDriftError",
    "SparseObservedStructure",
    "StructuralEdge",
    "StructuralNode",
    "WeakRevisionError",
    "build_indexed_document_bytes",
    "build_safetensors_bytes",
    "build_zip_archive_bytes",
    "execute_intention_capability",
    "verify_intention_observation_receipt",
]
