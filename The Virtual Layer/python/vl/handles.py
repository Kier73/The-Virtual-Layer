r"""Stage 16 Pillar 1 — Unified Revision-Pinned Virtual Handles (`vl.handles`).

Bridges `FileVisor-main` (`RevisionPin`, `RemoteHTTPSource`, `ResourceBudget`,
`ObservationReceipt`, `ObservationLedger`) with `vl.external_bus.ExternalMemoryBus`
(`ExternalSpaceMount`) and real local files without full-file materialization.

Governing Pin & Bounded-Access Equations:
1. **Local Strong Pin ($O(1)$ bounded boundary probe, $\le 2 W_{\text{edge}}$ bytes):**
   $$\pi_{\text{local}}(p) = \bigl(\text{size}(p),\; \text{mtime\_ns}(p),\;
     H(b_{[0,\,W)}),\; H(b_{[\max(0,L-W),\,L)})\bigr)$$
   $$\text{revision\_id}(p) = \mathrm{SHA256}\!\bigl(\texttt{"filevisor.revision.v1"} \parallel \texttt{0x00} \parallel \operatorname{canon}(\pi_{\text{local}}(p))\bigr)$$
2. **Fail-Closed Drift Law (`current` freshness):**
   $$\pi_{\text{live}}(h) \neq \pi_{\text{pinned}}(h) \;\implies\; \text{raise } \texttt{SourcePinDriftError}.$$
3. **Bounded Read Law:**
   $$\forall \text{read}(h, \text{off}, \ell):\quad 0 \le \ell \le B_{\max}(h) \;\land\; \text{off} + \ell \le L(h).$$
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any
from urllib.parse import unquote, urlsplit

from vl.authority import AuthorityRefusedError
from vl.canonical import domain_digest, parse_strict_json, sha256_hex
from vl.external_bus import ExternalBusError, ExternalMemoryBus

DEFAULT_EDGE_WINDOW_BYTES: int = 4096
DEFAULT_MAX_HANDLE_BYTES: int = 4 * 1024 * 1024
DEFAULT_MAX_CNF_BYTES: int = 8 * 1024 * 1024
DEFAULT_MAX_JSON_BYTES: int = 4 * 1024 * 1024

_HANDLE_ID_RE = re.compile(r"\A[A-Za-z0-9._:@/-]{1,128}\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def ensure_filevisor_importable() -> Path | None:
    """Ensure the sibling `FileVisor-main/src` package is importable if `filevisor` is not installed."""
    try:
        import filevisor  # noqa: F401

        return Path(filevisor.__file__).resolve().parent
    except ImportError:
        pass

    candidates: list[Path] = []
    env_src = os.environ.get("FILEVISOR_SRC")
    if env_src:
        candidates.append(Path(env_src))
    here = Path(__file__).resolve()
    # Layout: <repo-root>/The Virtual Layer/python/vl/handles.py -> parents[3]/FileVisor-main/src
    if len(here.parents) > 3:
        candidates.append(here.parents[3] / "FileVisor-main" / "src")
    if len(here.parents) > 2:
        candidates.append(here.parents[2] / "FileVisor-main" / "src")

    for cand in candidates:
        if (cand / "filevisor" / "__init__.py").is_file():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            import filevisor  # noqa: F401

            return cand
    raise ImportError(
        "Unable to locate FileVisor (`filevisor` package). "
        "Install FileVisor or set FILEVISOR_SRC to FileVisor-main/src."
    )


ensure_filevisor_importable()

from filevisor.contracts import (  # noqa: E402
    FileVisorError,
    ObservationReceipt,
    PolicyError,
    ProtocolError,
    ResourceBudget,
    RevisionPin,
    SourceChangedError,
    SourceDescriptor,
    digest as fv_digest,
    safe_source_locator,
    source_identity,
)
from filevisor.http_range import RemoteHTTPSource  # noqa: E402


class HandleError(ValueError):
    """Invalid handle specification, locator, or bounded parse error."""


class HandleBudgetError(AuthorityRefusedError):
    """Raised when a bounded read exceeds its declared byte budget."""


class SourcePinDriftError(AuthorityRefusedError, SourceChangedError):
    """Fail-closed refusal raised when a mounted source drifts from its pinned RevisionPin."""


def _validate_handle_id(handle_id: str) -> str:
    if type(handle_id) is not str or _HANDLE_ID_RE.fullmatch(handle_id) is None or ".." in handle_id:
        raise HandleError(
            f"Invalid handle_id {handle_id!r}: expected 1..128 safe ASCII chars without '..'."
        )
    return handle_id


def _validate_freshness(freshness: str) -> str:
    if freshness not in ("current", "snapshot"):
        raise HandleError(f"Invalid freshness policy {freshness!r}; expected 'current' or 'snapshot'.")
    return freshness


def revision_pin_to_dict(pin: RevisionPin) -> dict[str, Any]:
    """Serialize a FileVisor `RevisionPin` to canonical dict form."""
    if not isinstance(pin, RevisionPin):
        raise TypeError("pin must be a filevisor.contracts.RevisionPin.")
    return {
        "etag": pin.etag,
        "last_modified": pin.last_modified,
        "revision_id": pin.revision_id,
        "size": pin.size,
        "source_id": pin.source_id,
        "strength": pin.strength,
    }


def revision_pin_from_dict(data: Mapping[str, Any]) -> RevisionPin:
    """Reconstruct and validate a FileVisor `RevisionPin` from canonical dict form."""
    expected = {"etag", "last_modified", "revision_id", "size", "source_id", "strength"}
    if not isinstance(data, Mapping) or set(data.keys()) != expected:
        raise HandleError("RevisionPin dict schema mismatch.")
    return RevisionPin(
        source_id=str(data["source_id"]),
        revision_id=str(data["revision_id"]),
        strength=str(data["strength"]),
        etag=None if data["etag"] is None else str(data["etag"]),
        last_modified=None if data["last_modified"] is None else str(data["last_modified"]),
        size=None if data["size"] is None else int(data["size"]),
    )


def pin_digest(pin: RevisionPin) -> str:
    """Compute a deterministic 64-hex domain-separated digest for a `RevisionPin`."""
    return domain_digest("vl.source-pin.v1", revision_pin_to_dict(pin))


def _file_uri_to_path(uri: str) -> Path:
    parsed = urlsplit(uri)
    if parsed.scheme.lower() != "file":
        raise HandleError(f"Expected file:// URI, got {uri!r}.")
    if os.name == "nt" and len(parsed.netloc) == 2 and parsed.netloc[0].isalpha() and parsed.netloc[1] == ":":
        return Path(f"{parsed.netloc}{unquote(parsed.path)}")
    if parsed.netloc and parsed.netloc.lower() not in ("", "localhost"):
        raise HandleError(f"Remote file:// authority {parsed.netloc!r} is refused.")
    raw_path = unquote(parsed.path)
    # Windows file:///C:/... arrives with a leading slash before drive letter.
    if os.name == "nt" and len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
        raw_path = raw_path[1:]
    return Path(raw_path)


def _compute_local_file_pin(
    resolved_path: Path,
    *,
    edge_window_bytes: int = DEFAULT_EDGE_WINDOW_BYTES,
) -> tuple[RevisionPin, dict[str, Any]]:
    """Probe a local file in O(1) bounded I/O (head + tail <= 2*edge_window_bytes) to build a strong RevisionPin."""
    if not resolved_path.is_file():
        raise SourcePinDriftError(f"Local file handle target is missing or not a regular file: {resolved_path}")
    st = resolved_path.stat()
    size = int(st.st_size)
    mtime_ns = int(st.st_mtime_ns)
    w = max(64, int(edge_window_bytes))
    with resolved_path.open("rb") as fh:
        head_len = min(size, w)
        head_bytes = fh.read(head_len) if head_len > 0 else b""
        if size > w:
            fh.seek(size - w)
            tail_bytes = fh.read(w)
        else:
            tail_bytes = head_bytes
    if len(head_bytes) != min(size, w) or len(tail_bytes) != min(size, w):
        raise SourcePinDriftError(f"Concurrent truncation while probing local file {resolved_path}.")
    head_sha = hashlib.sha256(head_bytes).hexdigest()
    tail_sha = hashlib.sha256(tail_bytes).hexdigest()
    locator = resolved_path.as_uri()
    src_id = fv_digest("filevisor.source.v1", {"url": locator})
    etag = f'"local:{size}:{mtime_ns}:{head_sha[:16]}:{tail_sha[:16]}"'
    rev_id = fv_digest(
        "filevisor.revision.v1",
        {
            "etag": etag,
            "head_sha256": head_sha,
            "mtime_ns": mtime_ns,
            "size": size,
            "tail_sha256": tail_sha,
        },
    )
    pin = RevisionPin(
        source_id=src_id,
        revision_id=rev_id,
        strength="strong",
        etag=etag,
        last_modified=None,
        size=size,
    )
    probe_meta = {
        "head_sha256": head_sha,
        "mtime_ns": mtime_ns,
        "size": size,
        "tail_sha256": tail_sha,
    }
    return pin, probe_meta


@dataclass(frozen=True)
class VerifiedWindow:
    """Verified bounded byte-window read tied to a FileVisor `ObservationReceipt` and `RevisionPin`."""

    handle_id: str
    source_id: str
    revision_id: str
    pin_digest: str
    offset: int
    length: int
    total_bytes: int
    data: bytes
    sha256: str
    scope: str
    receipt: ObservationReceipt
    reused_retained: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "handle_id": self.handle_id,
            "length": self.length,
            "offset": self.offset,
            "pin_digest": self.pin_digest,
            "receipt": self.receipt.to_dict(),
            "reused_retained": self.reused_retained,
            "revision_id": self.revision_id,
            "scope": self.scope,
            "sha256": self.sha256,
            "source_id": self.source_id,
            "total_bytes": self.total_bytes,
        }


class LocalFileHandle:
    r"""Revision-pinned local file handle implementing `ExternalSpaceMount` with zero full-file copy.

    Strong pin binds `(size, mtime_ns, head_sha256, tail_sha256)` into a FileVisor `RevisionPin`.
    Any mutation before a `current`-freshness read raises `SourcePinDriftError`.
    """

    kind: str = "local_file"

    def __init__(
        self,
        path: str | Path,
        *,
        handle_id: str | None = None,
        max_bytes: int = DEFAULT_MAX_HANDLE_BYTES,
        edge_window_bytes: int = DEFAULT_EDGE_WINDOW_BYTES,
        retain: bool = False,
        expected_pin: RevisionPin | None = None,
    ) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise HandleError("max_bytes must be a positive integer.")
        if isinstance(edge_window_bytes, bool) or not isinstance(edge_window_bytes, int) or edge_window_bytes < 64:
            raise HandleError("edge_window_bytes must be an integer >= 64.")
        if type(retain) is not bool:
            raise HandleError("retain must be a bool.")

        raw_p = _file_uri_to_path(path) if (isinstance(path, str) and path.startswith("file://")) else Path(path)
        self._path: Path = raw_p.resolve()
        if not self._path.is_file():
            raise HandleError(f"LocalFileHandle target not found or not a regular file: {self._path}")

        self._max_bytes: int = int(max_bytes)
        self._edge_window_bytes: int = int(edge_window_bytes)
        self._retain: bool = retain
        self._lock = threading.RLock()
        self._bytes_read: int = 0
        self._read_count: int = 0
        self._drifted: bool = False

        live_pin, probe_meta = _compute_local_file_pin(self._path, edge_window_bytes=self._edge_window_bytes)
        if expected_pin is not None:
            if live_pin != expected_pin:
                self._drifted = True
            self._pin: RevisionPin = expected_pin
        else:
            self._pin = live_pin
        self._probe_meta: dict[str, Any] = probe_meta

        if handle_id is None:
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", self._path.name).strip("_") or "file"
            handle_id = f"local:{stem}:{self._pin.source_id[:8]}"
        self._handle_id: str = _validate_handle_id(handle_id)

    # --- ExternalSpaceMount protocol ---
    @property
    def space_id(self) -> str:
        return self._handle_id

    @property
    def locator(self) -> str:
        return self._path.as_uri()

    @property
    def total_bytes(self) -> int:
        return int(self._pin.size or 0)

    def read_raw_window(self, offset: int, length: int) -> bytes:
        win = self.read_window_verified(offset, length, freshness="current")
        return win.data

    # --- Revision-pin handle API ---
    @property
    def handle_id(self) -> str:
        return self._handle_id

    @property
    def path(self) -> Path:
        return self._path

    @property
    def pin(self) -> RevisionPin:
        return self._pin

    @property
    def source_id(self) -> str:
        return self._pin.source_id

    @property
    def revision_id(self) -> str:
        return self._pin.revision_id

    @property
    def pin_digest(self) -> str:
        return pin_digest(self._pin)

    @property
    def retain(self) -> bool:
        return self._retain

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def is_drifted(self) -> bool:
        return self._drifted

    def current_pin(self) -> RevisionPin:
        """Probe the current on-disk file state without mutating the handle's pinned revision."""
        live_pin, _ = _compute_local_file_pin(self._path, edge_window_bytes=self._edge_window_bytes)
        return live_pin

    def revalidate(self) -> RevisionPin:
        """Verify that the on-disk file still matches the handle's pinned `RevisionPin`."""
        with self._lock:
            live_pin = self.current_pin()
            if live_pin != self._pin:
                self._drifted = True
                raise SourcePinDriftError(
                    f"Local file handle {self._handle_id!r} drifted from pinned revision "
                    f"{self._pin.revision_id[:12]} to {live_pin.revision_id[:12]}."
                )
            self._drifted = False
            return live_pin

    def read_window_verified(
        self,
        offset: int,
        length: int,
        *,
        freshness: str = "current",
        max_bytes: int | None = None,
    ) -> VerifiedWindow:
        """Read a bounded byte range, enforcing `max_bytes` and `current`-freshness pin revalidation."""
        _validate_freshness(freshness)
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise HandleError("offset must be a non-negative integer.")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise HandleError("length must be a non-negative integer.")
        budget_limit = self._max_bytes if max_bytes is None else int(max_bytes)
        if budget_limit < 1:
            raise HandleError("max_bytes must be >= 1.")
        if length > budget_limit or length > self._max_bytes:
            raise HandleBudgetError(
                f"Requested window length {length} exceeds handle byte budget {min(budget_limit, self._max_bytes)}."
            )

        with self._lock:
            if freshness == "current":
                self.revalidate()
            total = self.total_bytes
            if offset + length > total:
                raise ExternalBusError(
                    f"Range [{offset}, {offset + length}) exceeds handle {self._handle_id!r} size {total}."
                )
            if length == 0:
                data = b""
            else:
                with self._path.open("rb") as fh:
                    fh.seek(offset)
                    data = fh.read(length)
                if len(data) != length:
                    self._drifted = True
                    raise SourcePinDriftError(
                        f"Short read on {self._handle_id!r}: expected {length}, got {len(data)}."
                    )
            if freshness == "current":
                # Post-read revalidation prevents TOCTOU drift during the window read.
                self.revalidate()

            self._read_count += 1
            self._bytes_read += len(data)
            content_sha = sha256_hex(data)
            scope = "complete-object" if (offset == 0 and length == total) else "verified-range"
            end_coord = offset + max(0, length - 1)
            receipt = ObservationReceipt.create(
                source_id=self._pin.source_id,
                revision_id=self._pin.revision_id,
                locator={
                    "end": end_coord,
                    "path": self._handle_id,
                    "start": offset,
                    "total_length": max(total, end_coord + 1),
                },
                result_digest=content_sha,
                epistemic_status="exact",
                evidence_scope=scope,
                revision_strength=self._pin.strength,
                resources={
                    "bytes_read": len(data),
                    "bytes_transferred": self._bytes_read,
                    "memory_peak_estimate": len(data),
                    "requests": self._read_count,
                },
            )
            return VerifiedWindow(
                handle_id=self._handle_id,
                source_id=self._pin.source_id,
                revision_id=self._pin.revision_id,
                pin_digest=self.pin_digest,
                offset=offset,
                length=length,
                total_bytes=total,
                data=data,
                sha256=content_sha,
                scope=scope,
                receipt=receipt,
                reused_retained=False,
            )

    def to_descriptor(self) -> dict[str, Any]:
        return {
            "edge_window_bytes": self._edge_window_bytes,
            "handle_id": self._handle_id,
            "kind": self.kind,
            "locator": self.locator,
            "max_bytes": self._max_bytes,
            "path": str(self._path),
            "pin": revision_pin_to_dict(self._pin),
            "pin_digest": self.pin_digest,
            "retain": self._retain,
        }


class RemoteHTTPHandle:
    r"""Revision-pinned remote HTTPS handle backed directly by FileVisor's `RemoteHTTPSource`.

    Implements `ExternalSpaceMount` for `ExternalMemoryBus` while enforcing allowlisted HTTPS:443,
    non-public IP rejection, no redirects, no HTTP-200 fallback, and strong ETag `If-Match` pinning.
    """

    kind: str = "remote_https"

    def __init__(
        self,
        url: str,
        *,
        allowed_hosts: set[str] | frozenset[str] | Sequence[str],
        handle_id: str | None = None,
        budget: ResourceBudget | None = None,
        transport: Any = None,
        resolver: Any = None,
        retain: bool = False,
        bootstrap: bool = True,
        expected_pin: RevisionPin | None = None,
    ) -> None:
        if isinstance(allowed_hosts, str) or not allowed_hosts:
            raise HandleError("RemoteHTTPHandle requires a non-empty allowed_hosts collection.")
        if type(retain) is not bool:
            raise HandleError("retain must be a bool.")

        self._url: str = str(url)
        self._allowed_hosts: frozenset[str] = frozenset(h.strip().lower() for h in allowed_hosts if h.strip())
        if not self._allowed_hosts:
            raise HandleError("allowed_hosts must contain at least one hostname.")
        self._budget: ResourceBudget = budget or ResourceBudget()
        self._transport = transport
        self._resolver = resolver
        self._retain: bool = retain
        self._lock = threading.RLock()
        self._drifted: bool = False
        self._source = RemoteHTTPSource(
            self._url,
            allowed_hosts=self._allowed_hosts,
            budget=self._budget,
            transport=self._transport,
            resolver=self._resolver,
        )

        if bootstrap or expected_pin is None:
            live_pin = self._discover_pin(self._source)
            if expected_pin is not None:
                if live_pin != expected_pin:
                    self._drifted = True
                self._pin: RevisionPin = expected_pin
            else:
                self._pin = live_pin
        else:
            self._pin = expected_pin

        if handle_id is None:
            handle_id = f"https:{self._pin.source_id[:12]}"
        self._handle_id: str = _validate_handle_id(handle_id)

    @staticmethod
    def _discover_pin(src: RemoteHTTPSource) -> RevisionPin:
        try:
            desc: SourceDescriptor = src.describe()
            if desc.size is not None:
                return RevisionPin.from_descriptor(desc)
        except ProtocolError:
            pass
        # Range-first discovery fallback if HEAD is unsupported or lacks Content-Length.
        src.read_range(0, 1)
        desc = src.describe()
        return RevisionPin.from_descriptor(desc)

    # --- ExternalSpaceMount protocol ---
    @property
    def space_id(self) -> str:
        return self._handle_id

    @property
    def locator(self) -> str:
        return safe_source_locator(self._url)

    @property
    def total_bytes(self) -> int:
        if self._pin.size is None:
            raise HandleError(f"RemoteHTTPHandle {self._handle_id!r} has unknown remote size.")
        return int(self._pin.size)

    def read_raw_window(self, offset: int, length: int) -> bytes:
        return self.read_window_verified(offset, length, freshness="current").data

    # --- Revision-pin handle API ---
    @property
    def handle_id(self) -> str:
        return self._handle_id

    @property
    def url(self) -> str:
        return self._url

    @property
    def allowed_hosts(self) -> frozenset[str]:
        return self._allowed_hosts

    @property
    def budget(self) -> ResourceBudget:
        return self._budget

    @property
    def pin(self) -> RevisionPin:
        return self._pin

    @property
    def source_id(self) -> str:
        return self._pin.source_id

    @property
    def revision_id(self) -> str:
        return self._pin.revision_id

    @property
    def pin_digest(self) -> str:
        return pin_digest(self._pin)

    @property
    def retain(self) -> bool:
        return self._retain

    @property
    def max_bytes(self) -> int:
        return int(self._budget.max_bytes)

    @property
    def is_drifted(self) -> bool:
        return self._drifted

    def current_pin(self) -> RevisionPin:
        """Probe the remote URL cleanly via a fresh `RemoteHTTPSource` descriptor without mutating pinned state."""
        probe = RemoteHTTPSource(
            self._url,
            allowed_hosts=self._allowed_hosts,
            budget=ResourceBudget(
                max_bytes=min(self._budget.max_bytes, 1024),
                max_total_bytes=min(self._budget.max_total_bytes, 4096),
                max_requests=2,
                max_memory_bytes=min(self._budget.max_memory_bytes, 4096),
                timeout_seconds=self._budget.timeout_seconds,
            ),
            transport=self._transport,
            resolver=self._resolver,
        )
        return self._discover_pin(probe)

    def revalidate(self) -> RevisionPin:
        """Revalidate the remote resource against the handle's pinned `RevisionPin`."""
        with self._lock:
            live_pin = self.current_pin()
            if live_pin != self._pin:
                self._drifted = True
                raise SourcePinDriftError(
                    f"Remote handle {self._handle_id!r} drifted from revision "
                    f"{self._pin.revision_id[:12]} to {live_pin.revision_id[:12]}."
                )
            self._drifted = False
            return live_pin

    def read_window_verified(
        self,
        offset: int,
        length: int,
        *,
        freshness: str = "current",
        max_bytes: int | None = None,
    ) -> VerifiedWindow:
        """Read a bounded remote byte range via FileVisor's pinned `RemoteHTTPSource`."""
        _validate_freshness(freshness)
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise HandleError("offset must be a non-negative integer.")
        if isinstance(length, bool) or not isinstance(length, int) or length < 1:
            raise HandleError("RemoteHTTPHandle range length must be a positive integer.")
        budget_limit = self._budget.max_bytes if max_bytes is None else int(max_bytes)
        if budget_limit < 1:
            raise HandleError("max_bytes must be >= 1.")
        if length > budget_limit or length > self._budget.max_bytes:
            raise HandleBudgetError(
                f"Requested range length {length} exceeds budget {min(budget_limit, self._budget.max_bytes)}."
            )

        with self._lock:
            if freshness == "current" and self._drifted:
                raise SourcePinDriftError(f"Remote handle {self._handle_id!r} previously drifted; re-mount required.")
            try:
                obs = self._source.read_range(offset, length, pin=self._pin)
            except SourceChangedError as exc:
                self._drifted = True
                raise SourcePinDriftError(str(exc)) from exc
            except PolicyError as exc:
                raise HandleBudgetError(str(exc)) from exc
            except FileVisorError as exc:
                raise ExternalBusError(str(exc)) from exc

            desc = self._source.describe()
            receipt = ObservationReceipt.create(
                source_id=desc.source_id,
                revision_id=desc.revision_id,
                locator={
                    "end": obs.end,
                    "path": self._handle_id,
                    "start": obs.start,
                    "total_length": obs.total_length,
                },
                result_digest=obs.content_digest,
                epistemic_status="exact",
                evidence_scope=obs.scope,
                revision_strength=desc.revision_strength,
                resources={
                    "bytes_read": obs.bytes_transferred,
                    "bytes_transferred": self._source.bytes_transferred,
                    "memory_peak_estimate": len(obs.data),
                    "requests": self._source.request_count,
                },
            )
            return VerifiedWindow(
                handle_id=self._handle_id,
                source_id=desc.source_id,
                revision_id=desc.revision_id,
                pin_digest=self.pin_digest,
                offset=obs.start,
                length=len(obs.data),
                total_bytes=obs.total_length,
                data=obs.data,
                sha256=obs.content_digest,
                scope=obs.scope,
                receipt=receipt,
                reused_retained=False,
            )

    def to_descriptor(self) -> dict[str, Any]:
        return {
            "allowed_hosts": sorted(self._allowed_hosts),
            "budget": {
                "max_bytes": self._budget.max_bytes,
                "max_memory_bytes": self._budget.max_memory_bytes,
                "max_requests": self._budget.max_requests,
                "max_total_bytes": self._budget.max_total_bytes,
            },
            "handle_id": self._handle_id,
            "kind": self.kind,
            "locator": self.locator,
            "pin": revision_pin_to_dict(self._pin),
            "pin_digest": self.pin_digest,
            "retain": self._retain,
            "url": self._url,
        }


VirtualHandle = LocalFileHandle | RemoteHTTPHandle


# ============================================================================
# Bounded Real-File Readers
# ============================================================================


def _coerce_handle(handle_or_path: VirtualHandle | str | Path, *, max_bytes: int) -> VirtualHandle:
    if isinstance(handle_or_path, (LocalFileHandle, RemoteHTTPHandle)):
        return handle_or_path
    return LocalFileHandle(handle_or_path, max_bytes=max_bytes)


def read_window_verified(
    handle: VirtualHandle,
    offset: int,
    length: int,
    *,
    freshness: str = "current",
    max_bytes: int | None = None,
) -> VerifiedWindow:
    """Read a verified bounded window from a `LocalFileHandle` or `RemoteHTTPHandle`."""
    if not isinstance(handle, (LocalFileHandle, RemoteHTTPHandle)):
        raise TypeError("handle must be a LocalFileHandle or RemoteHTTPHandle.")
    return handle.read_window_verified(offset, length, freshness=freshness, max_bytes=max_bytes)


def read_dimacs_cnf(
    handle_or_path: VirtualHandle | str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_CNF_BYTES,
    freshness: str = "current",
) -> dict[str, Any]:
    """Read and parse a real DIMACS `.cnf` file through a bounded, pin-verified handle."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise HandleError("max_bytes must be a positive integer.")
    handle = _coerce_handle(handle_or_path, max_bytes=max_bytes)
    total = handle.total_bytes
    if total > max_bytes:
        raise HandleBudgetError(
            f"DIMACS CNF handle {handle.handle_id!r} ({total} B) exceeds max_bytes budget ({max_bytes} B)."
        )
    if total == 0:
        raise HandleError("DIMACS CNF source is empty.")

    win = handle.read_window_verified(0, total, freshness=freshness, max_bytes=max_bytes)
    try:
        text = win.data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise HandleError("DIMACS CNF source is not valid UTF-8.") from exc

    n_vars: int | None = None
    declared_clauses: int | None = None
    clauses: list[list[int]] = []
    current_clause: list[int] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("c"):
            continue
        if line.startswith("%"):
            break
        if line.startswith("p"):
            parts = line.split()
            if len(parts) < 4 or parts[1].lower() != "cnf":
                raise HandleError(f"Malformed DIMACS header: {line!r}")
            try:
                n_vars = int(parts[2])
                declared_clauses = int(parts[3])
            except ValueError as exc:
                raise HandleError(f"Invalid DIMACS header counts: {line!r}") from exc
            if n_vars < 0 or declared_clauses < 0:
                raise HandleError("DIMACS variable/clause counts must be non-negative.")
            continue

        for tok in line.split():
            if tok.startswith("%"):
                break
            try:
                lit = int(tok)
            except ValueError as exc:
                raise HandleError(f"Invalid DIMACS literal token: {tok!r}") from exc
            if lit == 0:
                clauses.append(current_clause)
                current_clause = []
            else:
                if n_vars is not None and abs(lit) > n_vars:
                    raise HandleError(f"DIMACS literal {lit} exceeds declared n_vars={n_vars}.")
                current_clause.append(lit)

    if current_clause:
        clauses.append(current_clause)

    if n_vars is None:
        n_vars = max((abs(lit) for cl in clauses for lit in cl), default=0)
    if declared_clauses is None:
        declared_clauses = len(clauses)

    return {
        "bytes_read": win.length,
        "clauses": clauses,
        "content_sha256": win.sha256,
        "declared_clauses": declared_clauses,
        "handle_id": handle.handle_id,
        "n_vars": n_vars,
        "num_clauses": len(clauses),
        "receipt": win.receipt.to_dict(),
        "source_pin_digest": win.pin_digest,
    }


def read_json_bounded(
    handle_or_path: VirtualHandle | str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_JSON_BYTES,
    freshness: str = "current",
) -> tuple[Any, dict[str, Any]]:
    """Read and strictly parse a bounded JSON file through a revision-pinned handle."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise HandleError("max_bytes must be a positive integer.")
    handle = _coerce_handle(handle_or_path, max_bytes=max_bytes)
    total = handle.total_bytes
    if total > max_bytes:
        raise HandleBudgetError(
            f"JSON handle {handle.handle_id!r} ({total} B) exceeds max_bytes budget ({max_bytes} B)."
        )
    if total == 0:
        raise HandleError("JSON source is empty.")

    win = handle.read_window_verified(0, total, freshness=freshness, max_bytes=max_bytes)
    parsed = parse_strict_json(win.data)
    meta = {
        "bytes_read": win.length,
        "content_sha256": win.sha256,
        "handle_id": handle.handle_id,
        "receipt": win.receipt.to_dict(),
        "source_pin_digest": win.pin_digest,
    }
    return parsed, meta


# ============================================================================
# Session Handle Registry (synchronized with ExternalMemoryBus)
# ============================================================================


class SessionHandleRegistry:
    """Thread-safe registry of revision-pinned handles bridged into `vl.external_bus.ExternalMemoryBus`."""

    def __init__(self, external_bus: ExternalMemoryBus | None = None) -> None:
        self._lock = threading.RLock()
        self._handles: dict[str, VirtualHandle] = {}
        self.external_bus: ExternalMemoryBus = (
            external_bus if external_bus is not None else ExternalMemoryBus(max_local_bytes=262_144)
        )

    def mount_local(
        self,
        path: str | Path,
        *,
        handle_id: str | None = None,
        max_bytes: int = DEFAULT_MAX_HANDLE_BYTES,
        edge_window_bytes: int = DEFAULT_EDGE_WINDOW_BYTES,
        retain: bool = False,
        replace: bool = True,
        expected_pin: RevisionPin | None = None,
    ) -> LocalFileHandle:
        handle = LocalFileHandle(
            path,
            handle_id=handle_id,
            max_bytes=max_bytes,
            edge_window_bytes=edge_window_bytes,
            retain=retain,
            expected_pin=expected_pin,
        )
        return self._register(handle, replace=replace)

    def mount_https(
        self,
        url: str,
        *,
        allowed_hosts: set[str] | frozenset[str] | Sequence[str],
        handle_id: str | None = None,
        budget: ResourceBudget | None = None,
        transport: Any = None,
        resolver: Any = None,
        retain: bool = False,
        bootstrap: bool = True,
        replace: bool = True,
        expected_pin: RevisionPin | None = None,
    ) -> RemoteHTTPHandle:
        handle = RemoteHTTPHandle(
            url,
            allowed_hosts=allowed_hosts,
            handle_id=handle_id,
            budget=budget,
            transport=transport,
            resolver=resolver,
            retain=retain,
            bootstrap=bootstrap,
            expected_pin=expected_pin,
        )
        return self._register(handle, replace=replace)

    def mount(
        self,
        uri_or_path: str | Path,
        *,
        handle_id: str | None = None,
        allowed_hosts: set[str] | frozenset[str] | Sequence[str] | None = None,
        max_bytes: int = DEFAULT_MAX_HANDLE_BYTES,
        budget: ResourceBudget | None = None,
        transport: Any = None,
        resolver: Any = None,
        retain: bool = False,
        replace: bool = True,
    ) -> VirtualHandle:
        if isinstance(uri_or_path, str):
            low = uri_or_path.lower()
            if low.startswith("https://"):
                if not allowed_hosts:
                    raise HandleError("Mounting an https:// handle requires explicit allowed_hosts.")
                return self.mount_https(
                    uri_or_path,
                    allowed_hosts=allowed_hosts,
                    handle_id=handle_id,
                    budget=budget,
                    transport=transport,
                    resolver=resolver,
                    retain=retain,
                    replace=replace,
                )
            if low.startswith("http://"):
                raise HandleError("Plain http:// remote handles are refused; use allowlisted https://.")
        return self.mount_local(
            uri_or_path,
            handle_id=handle_id,
            max_bytes=max_bytes,
            retain=retain,
            replace=replace,
        )

    def _register(self, handle: VirtualHandle, *, replace: bool) -> Any:
        with self._lock:
            if not replace and handle.handle_id in self._handles:
                raise HandleError(f"Handle {handle.handle_id!r} is already mounted.")
            self._handles[handle.handle_id] = handle
            self.external_bus.mount(handle, replace=True)
            return handle

    def _evict_bus_mount(self, handle_id: str) -> None:
        bus = self.external_bus
        bus_lock = getattr(bus, "_lock", None)
        if bus_lock is not None:
            with bus_lock:
                if hasattr(bus, "_mounts"):
                    bus._mounts.pop(handle_id, None)
                if hasattr(bus, "_cache"):
                    stale = [k for k in list(bus._cache.keys()) if k[0] == handle_id]
                    for k in stale:
                        raw, _ = bus._cache.pop(k)
                        if hasattr(bus, "_resident_bytes"):
                            bus._resident_bytes = max(0, int(bus._resident_bytes) - len(raw))
        elif hasattr(bus, "_mounts"):
            bus._mounts.pop(handle_id, None)

    def unmount(self, handle_id: str) -> bool:
        with self._lock:
            removed = self._handles.pop(handle_id, None) is not None
            if removed:
                self._evict_bus_mount(handle_id)
            return removed

    def get(self, handle_id: str) -> VirtualHandle:
        with self._lock:
            h = self._handles.get(handle_id)
            if h is None:
                raise KeyError(f"Unknown mounted handle {handle_id!r}.")
            return h

    def resolve_uri(self, uri_or_id: str) -> VirtualHandle:
        """Resolve `handle://<id>`, `file://...` (if mounted), or a direct `handle_id`."""
        if not isinstance(uri_or_id, str) or not uri_or_id.strip():
            raise HandleError("Handle URI/identifier must be a non-empty string.")
        if uri_or_id.startswith("handle://"):
            return self.get(uri_or_id[len("handle://"):])
        with self._lock:
            if uri_or_id in self._handles:
                return self._handles[uri_or_id]
            if uri_or_id.startswith("file://"):
                target_path = _file_uri_to_path(uri_or_id).resolve()
                for h in self._handles.values():
                    if isinstance(h, LocalFileHandle) and h.path == target_path:
                        return h
        raise KeyError(f"No mounted handle matches {uri_or_id!r}.")

    def list_handles(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._handles[k].to_descriptor() for k in sorted(self._handles.keys())]

    def __len__(self) -> int:
        with self._lock:
            return len(self._handles)

    def strong_pin_count(self) -> int:
        with self._lock:
            return sum(1 for h in self._handles.values() if h.pin.strength == "strong")

    def revision_pins(self) -> tuple[RevisionPin, ...]:
        """Return deduplicated `RevisionPin`s sorted by `source_id` (required by FileVisor `SessionCheckpoint`)."""
        with self._lock:
            by_source: dict[str, RevisionPin] = {}
            for h in sorted(self._handles.values(), key=lambda x: x.handle_id):
                prev = by_source.get(h.pin.source_id)
                if prev is not None and prev != h.pin:
                    raise SourcePinDriftError(
                        f"Conflicting pins for identical source_id {h.pin.source_id[:12]} across mounted handles."
                    )
                by_source[h.pin.source_id] = h.pin
            return tuple(by_source[sid] for sid in sorted(by_source.keys()))

    def current_revision_pins(self) -> tuple[RevisionPin, ...]:
        """Freshly probe all mounted handles and return sorted, deduplicated live `RevisionPin`s."""
        with self._lock:
            by_source: dict[str, RevisionPin] = {}
            for h in sorted(self._handles.values(), key=lambda x: x.handle_id):
                live = h.current_pin()
                by_source[live.source_id] = live
            return tuple(by_source[sid] for sid in sorted(by_source.keys()))

    def revalidate_all(self, *, strict: bool = True) -> dict[str, str]:
        """Revalidate every mounted handle against its pinned revision."""
        statuses: dict[str, str] = {}
        with self._lock:
            for hid in sorted(self._handles.keys()):
                h = self._handles[hid]
                try:
                    h.revalidate()
                    statuses[hid] = "valid"
                except SourcePinDriftError:
                    statuses[hid] = "drifted"
                    if strict:
                        raise
        return statuses

    def snapshot_descriptors(self) -> list[dict[str, Any]]:
        return self.list_handles()

    def restore_descriptors(
        self,
        descriptors: Sequence[Mapping[str, Any]],
        *,
        strict_pin_check: bool = True,
        transport_factory: Callable[[Mapping[str, Any]], Any] | None = None,
        resolver_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> dict[str, str]:
        """Reconstruct mounted handles from serialized checkpoint descriptors."""
        statuses: dict[str, str] = {}
        with self._lock:
            for old_id in list(self._handles.keys()):
                self._evict_bus_mount(old_id)
            self._handles.clear()
            for desc in descriptors:
                kind = str(desc.get("kind", ""))
                hid = str(desc["handle_id"])
                exp_pin = revision_pin_from_dict(desc["pin"])
                retain = bool(desc.get("retain", False))
                if kind == "local_file":
                    h_local = self.mount_local(
                        desc["path"],
                        handle_id=hid,
                        max_bytes=int(desc.get("max_bytes", DEFAULT_MAX_HANDLE_BYTES)),
                        edge_window_bytes=int(desc.get("edge_window_bytes", DEFAULT_EDGE_WINDOW_BYTES)),
                        retain=retain,
                        replace=True,
                        expected_pin=exp_pin,
                    )
                    if h_local.is_drifted:
                        statuses[hid] = "drifted"
                        if strict_pin_check:
                            raise SourcePinDriftError(
                                f"Mounted local file {hid!r} drifted before session restore."
                            )
                    else:
                        statuses[hid] = "valid"
                elif kind == "remote_https":
                    b_raw = desc.get("budget", {})
                    budget = ResourceBudget(
                        max_bytes=int(b_raw.get("max_bytes", 1_048_576)),
                        max_total_bytes=int(b_raw.get("max_total_bytes", 16_777_216)),
                        max_requests=int(b_raw.get("max_requests", 8)),
                        max_memory_bytes=int(b_raw.get("max_memory_bytes", 2_097_152)),
                    )
                    transport = transport_factory(desc) if transport_factory is not None else None
                    resolver = resolver_factory(desc) if resolver_factory is not None else None
                    h_remote = self.mount_https(
                        str(desc["url"]),
                        allowed_hosts=list(desc["allowed_hosts"]),
                        handle_id=hid,
                        budget=budget,
                        transport=transport,
                        resolver=resolver,
                        retain=retain,
                        bootstrap=strict_pin_check,
                        replace=True,
                        expected_pin=exp_pin,
                    )
                    if h_remote.is_drifted:
                        statuses[hid] = "drifted"
                        if strict_pin_check:
                            raise SourcePinDriftError(
                                f"Mounted remote handle {hid!r} drifted before session restore."
                            )
                    else:
                        statuses[hid] = "valid"
                else:
                    raise HandleError(f"Unsupported persisted handle kind {kind!r}.")
        return statuses


__all__ = [
    "DEFAULT_EDGE_WINDOW_BYTES",
    "DEFAULT_MAX_CNF_BYTES",
    "DEFAULT_MAX_HANDLE_BYTES",
    "DEFAULT_MAX_JSON_BYTES",
    "HandleBudgetError",
    "HandleError",
    "LocalFileHandle",
    "RemoteHTTPHandle",
    "SessionHandleRegistry",
    "SourcePinDriftError",
    "VerifiedWindow",
    "VirtualHandle",
    "ensure_filevisor_importable",
    "pin_digest",
    "read_dimacs_cnf",
    "read_json_bounded",
    "read_window_verified",
    "revision_pin_from_dict",
    "revision_pin_to_dict",
]
