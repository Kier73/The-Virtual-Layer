r"""Persistent Local Runtime Daemon (`VL-Daemon`) & Local HTTP JSON API (`vl.daemon`).

Owns one durable local workspace (`--data-dir`) uniting Wedge A and Wedge B:
- `DiskPageSpace` (crash-safe content-addressed 4 KiB M1 pages + persistent HTTP range index)
- `PersistentStructuralMemory` (E0-gated certified Grounds compounding across sessions)
- `EffectLedger` WAL (`Persist(Intent) < Execute(Effect) < Commit(Receipt)`)
- `PersistentCasRegister` (monotonic M4 epoch state)
- `VLRouter` (unified `VL-IR` automatic pocket lifter & Rust/CUDA/WASM router)
- `CognitiveSubstrate` (Ed25519-signed VI Ground claims, sheaf $H^1$ consensus, $2q>N$ quorum)
- Lazy `StreamingTransformerEngine` access for live open-model & MoE inference
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import http.client
import json
import math
import os
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from vl.accel import BRIDGE
from vl.authority import (
    AuthorityRefusedError,
    EffectLedger,
    ReceiverHypervisor,
    advisory_file_lock,
)
from vl.canonical import CanonicalError, domain_digest, parse_strict_json
from vl.capsule import CapsuleError, decode_vlkc_binary
from vl.external_bus import (
    DEFAULT_ALLOWED_HOSTS,
    ActivePathComputeFabric,
    ExternalBusError,
    ExternalMemoryBus,
    HttpRangeSpaceMount,
    MemoryMapSpaceMount,
    ProceduralExternalSpaceMount,
    execute_local_path_stage,
)
from vl.ground import NavigationCostVector
from vl.ir import VLRouter, VLRouterError
from vl.net_guard import build_server_ssl_context, pinned_http_request
from vl.perception import inspect_raw_artifact
from vl.store import DiskPageSpace, PersistentCasRegister, PersistentStructuralMemory
from vl.triad import EpistemicAdmissionError, EpistemicStatus
from vl.vi_protocol import CognitiveSubstrate, build_signed_vi_claim

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
MAX_HTTP_BODY_BYTES: int = 16 * 1024 * 1024
MAX_VLLANG_SOURCE_BYTES: int = 64 * 1024
MAX_EXACT_QUBITS_CEILING: int | None = None  # Unwalled: attempt in motion without hardcoded 12q cap
_ASCII_UINT_RE = re.compile(r"\A[0-9]+\Z")
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_MESH_ADDRESS_SPACE_SIZE: int = 16_777_216
_MESH_SAFE_ID_RE = re.compile(r"\A[A-Za-z0-9._:@/-]{1,128}\Z")
_SESSION_DIR_ID_RE = re.compile(r"\A[A-Za-z0-9._-]{1,64}\Z")
_MESH_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_MESH_ALLOWED_SUBSTRATES: frozenset[str] = frozenset(
    {
        "browser_wasm",
        "node_wasm",
        "rust_native",
        "python_exact",
        "wsl2_loopback",
        "gpu_cuda",
        "gcpu_drive",
        "remote_peer",
    }
)


class MeshVerificationError(ValueError):
    """Raised when a mesh worker submits tampered or mismatched VLKC output (HTTP 422)."""

    def __init__(self, message: str, detail: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.detail: dict[str, Any] = dict(detail)


def _validate_mesh_id(val: Any, label: str) -> str:
    if type(val) is not str or _MESH_SAFE_ID_RE.fullmatch(val) is None or ".." in val:
        raise VLRouterError(f"{label} must be a safe non-empty ASCII identifier (1..128 chars, no '..').")
    return val


class MeshBroker:
    """Thread-safe zero-trust heterogeneous compute mesh broker for Stage 14 (`FAB-16M`)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._nodes: dict[str, dict[str, Any]] = {}
        self._pending: deque[str] = deque()
        self._slices: dict[str, dict[str, Any]] = {}
        self._verified_slices: int = 0
        self._refused_slices: int = 0

    def register(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("mesh register requires a JSON object.")
        node_id = _validate_mesh_id(payload.get("node_id"), "node_id")
        substrate = payload.get("substrate")
        if type(substrate) is not str or substrate not in _MESH_ALLOWED_SUBSTRATES:
            raise VLRouterError(
                f"Invalid mesh substrate {substrate!r}; expected one of {sorted(_MESH_ALLOWED_SUBSTRATES)}."
            )
        raw_caps = payload.get("capabilities", [])
        if (
            isinstance(raw_caps, (str, bytes))
            or not isinstance(raw_caps, list)
            or any(type(c) is not str or not c.strip() for c in raw_caps)
        ):
            raise VLRouterError("capabilities must be a list of non-empty strings.")
        caps = sorted(set(raw_caps))
        with self._lock:
            prev = self._nodes.get(node_id)
            record = {
                "capabilities": caps,
                "node_id": node_id,
                "registered_at": round(time.time(), 3),
                "slices_refused": int(prev["slices_refused"]) if prev else 0,
                "slices_verified": int(prev["slices_verified"]) if prev else 0,
                "substrate": substrate,
            }
            self._nodes[node_id] = record
            return {
                "node": dict(record),
                "registered": True,
                "registered_nodes": len(self._nodes),
            }

    def enqueue(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("mesh enqueue requires a JSON object.")
        slice_id = _validate_mesh_id(payload.get("slice_id"), "slice_id")
        locus_id = payload.get("locus_id")
        if isinstance(locus_id, bool) or not isinstance(locus_id, int) or not (0 <= locus_id < _MESH_ADDRESS_SPACE_SIZE):
            raise VLRouterError(f"locus_id must be an integer in [0, {_MESH_ADDRESS_SPACE_SIZE - 1}].")
        delta_steps = payload.get("delta_steps")
        if isinstance(delta_steps, bool) or not isinstance(delta_steps, int) or not (1 <= delta_steps < (1 << 63)):
            raise VLRouterError("delta_steps must be an integer >= 1 (int64).")
        vlkc_wire_b64 = payload.get("vlkc_wire_b64")
        if type(vlkc_wire_b64) is not str or not vlkc_wire_b64.strip():
            raise VLRouterError("vlkc_wire_b64 must be a non-empty base64 string.")
        try:
            raw_wire = base64.b64decode(vlkc_wire_b64.encode("ascii"), validate=True)
        except Exception as exc:
            raise VLRouterError(f"Invalid base64 vlkc_wire_b64: {exc}") from exc
        decoded = decode_vlkc_binary(raw_wire)
        wire_sha = str(decoded["wire_sha256"])
        norm_b64 = base64.b64encode(raw_wire).decode("ascii")
        with self._lock:
            if slice_id in self._slices:
                raise VLRouterError(f"Duplicate mesh slice_id {slice_id!r}.")
            self._slices[slice_id] = {
                "claimed_by": None,
                "delta_steps": delta_steps,
                "locus_id": locus_id,
                "output_wire_b64": None,
                "output_wire_sha256": None,
                "slice_id": slice_id,
                "status": "PENDING",
                "substrate": str(decoded["substrate"]),
                "verified": False,
                "vlkc_wire_b64": norm_b64,
                "vlkc_wire_bytes": raw_wire,
                "vlkc_wire_sha256": wire_sha,
            }
            self._pending.append(slice_id)
            return {
                "delta_steps": delta_steps,
                "enqueued": True,
                "locus_id": locus_id,
                "pending_slices": len(self._pending),
                "slice_id": slice_id,
                "vlkc_wire_sha256": wire_sha,
            }

    def claim(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("mesh claim requires a JSON object.")
        node_id = _validate_mesh_id(payload.get("node_id"), "node_id")
        with self._lock:
            if node_id not in self._nodes:
                raise VLRouterError(f"Unregistered mesh node_id {node_id!r}.")
            while self._pending:
                sid = self._pending.popleft()
                rec = self._slices.get(sid)
                if rec is not None and rec["status"] == "PENDING":
                    rec["status"] = "CLAIMED"
                    rec["claimed_by"] = node_id
                    return {
                        "slice": {
                            "delta_steps": rec["delta_steps"],
                            "locus_id": rec["locus_id"],
                            "slice_id": rec["slice_id"],
                            "vlkc_wire_b64": rec["vlkc_wire_b64"],
                            "vlkc_wire_sha256": rec["vlkc_wire_sha256"],
                        }
                    }
            return {"slice": None}

    def submit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("mesh submit requires a JSON object.")
        node_id = _validate_mesh_id(payload.get("node_id"), "node_id")
        slice_id = _validate_mesh_id(payload.get("slice_id"), "slice_id")
        output_wire_b64 = payload.get("output_wire_b64")
        output_wire_sha256 = payload.get("output_wire_sha256")
        if type(output_wire_b64) is not str:
            raise VLRouterError("output_wire_b64 must be a string.")
        if type(output_wire_sha256) is not str:
            raise VLRouterError("output_wire_sha256 must be a string.")

        with self._lock:
            if node_id not in self._nodes:
                raise VLRouterError(f"Unregistered mesh node_id {node_id!r}.")
            rec = self._slices.get(slice_id)
            if rec is None:
                raise VLRouterError(f"Unknown mesh slice_id {slice_id!r}.")
            if rec["status"] == "VERIFIED":
                raise VLRouterError(f"Mesh slice_id {slice_id!r} is already verified.")
            orig_wire: bytes = rec["vlkc_wire_bytes"]
            delta_steps: int = int(rec["delta_steps"])
            locus_id: int = int(rec["locus_id"])

        # Zero-trust independent verification outside the lock (CPU-bound Rust/Python exact step)
        expected_wire, expected_sha = BRIDGE.capsule_step_binary(orig_wire, delta_steps, force_python=False)

        sub_wire: bytes | None = None
        decode_ok = True
        try:
            sub_wire = base64.b64decode(output_wire_b64.encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError, TypeError):
            decode_ok = False

        sha_format_ok = _MESH_HEX64_RE.fullmatch(output_wire_sha256) is not None
        actual_sub_sha = hashlib.sha256(sub_wire).hexdigest() if (decode_ok and sub_wire is not None) else ""
        is_bit_identical = (
            decode_ok
            and sub_wire is not None
            and sha_format_ok
            and sub_wire == expected_wire
            and hmac.compare_digest(actual_sub_sha, expected_sha)
            and hmac.compare_digest(output_wire_sha256, expected_sha)
        )

        with self._lock:
            node = self._nodes[node_id]
            rec = self._slices[slice_id]
            if not is_bit_identical:
                self._refused_slices += 1
                node["slices_refused"] = int(node["slices_refused"]) + 1
                rec["status"] = "REFUSED"
                rec["verified"] = False
                detail = {
                    "error": "Zero-trust VLKC verification failed: submitted output does not match independent daemon step.",
                    "expected_wire_sha256": expected_sha,
                    "locus_id": locus_id,
                    "node_id": node_id,
                    "slice_id": slice_id,
                    "status": "REFUSED",
                    "submitted_wire_sha256": output_wire_sha256,
                    "verified": False,
                }
                raise MeshVerificationError(detail["error"], detail)

            if rec["status"] != "VERIFIED":
                self._verified_slices += 1
                node["slices_verified"] = int(node["slices_verified"]) + 1
            rec["status"] = "VERIFIED"
            rec["verified"] = True
            rec["claimed_by"] = node_id
            rec["output_wire_b64"] = base64.b64encode(expected_wire).decode("ascii")
            rec["output_wire_sha256"] = expected_sha
            return {
                "expected_wire_sha256": expected_sha,
                "locus_id": locus_id,
                "node_id": node_id,
                "slice_id": slice_id,
                "status": "VERIFIED",
                "submitted_wire_sha256": output_wire_sha256,
                "verified": True,
            }

    def status(self) -> dict[str, Any]:
        with self._lock:
            active_loci = sorted({int(s["locus_id"]) for s in self._slices.values()})
            nodes = [dict(self._nodes[k]) for k in sorted(self._nodes.keys())]
            return {
                "active_loci": active_loci,
                "nodes": nodes,
                "pending_slices": len(self._pending),
                "refused_slices": self._refused_slices,
                "registered_nodes": len(self._nodes),
                "verified_slices": self._verified_slices,
            }


def _validate_auth_token(auth_token: str | None) -> str | None:
    if auth_token is None:
        return None
    if (
        type(auth_token) is not str
        or not auth_token
        or auth_token != auth_token.strip()
        or any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in auth_token)
    ):
        raise ValueError(
            "auth_token must be a non-empty printable ASCII string with no leading/trailing whitespace or control characters."
        )
    return auth_token


def _is_loopback_host(host: str) -> bool:
    return isinstance(host, str) and host.strip().lower() in _LOOPBACK_HOSTS


class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def _ensure_workspace_root() -> None:
    ws = str(WORKSPACE_ROOT)
    if ws not in sys.path:
        sys.path.insert(0, ws)


def _sanitize_workbench_json(obj: Any) -> Any:
    """Recursively normalize objects into canonical-JSON-safe Python primitives."""
    if obj is None or type(obj) is bool or type(obj) is int or type(obj) is str:
        return obj
    if type(obj) is float:
        if not math.isfinite(obj):
            return str(obj)
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_workbench_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_workbench_json(x) for x in obj]
    if hasattr(obj, "item") and callable(obj.item):
        return _sanitize_workbench_json(obj.item())
    return str(obj)


def workbench_solve_in_session(
    session: Any,
    target: str | Path | Mapping[str, Any],
    *,
    kind: str = "auto",
    rank_budget: int = 8,
    max_exact_qubits: int | None = None,
    patch_widths: Sequence[int] = (2, 3, 4),
    seed: int = 42,
    probe_centers: Sequence[Sequence[int]] | None = None,
    idempotency_key: str | None = None,
    publish: bool = True,
) -> dict[str, Any]:
    """Execute `QStarNavigator` against a session handle, file path, or inline spec,
    persisting calibrator telemetry, promoted invariants, SGL-001 implications, and
    the verified `vl.obstruction-route.v1` receipt idempotently inside `session`.
    """
    _ensure_workspace_root()
    from adapters.algosolve_bridge import (
        AlgosolveBridgeError,
        BQPBridgeError,
        QStarNavigator,
        verify_obstruction_route_receipt,
    )
    from vl.handles import (
        DEFAULT_MAX_CNF_BYTES,
        DEFAULT_MAX_JSON_BYTES,
        HandleError,
        LocalFileHandle,
        SourcePinDriftError,
    )

    def _req_strict_int(val: Any, label: str, *, lo: int | None = None, hi: int | None = None) -> int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise VLRouterError(f"{label} must be an integer (not bool).")
        if lo is not None and val < lo:
            raise VLRouterError(f"{label} must be >= {lo}.")
        if hi is not None and val > hi:
            raise VLRouterError(f"{label} must be <= {hi}.")
        return val

    if type(kind) is not str:
        raise VLRouterError("workbench solve 'kind' must be a string (auto|sat|bqp|csp|affine).")
    k = kind.strip().lower()
    if k not in ("auto", "sat", "bqp", "csp", "affine"):
        raise VLRouterError(f"Unsupported workbench solve kind {kind!r}; expected auto|sat|bqp|csp|affine.")
    caller_rank_budget = _req_strict_int(rank_budget, "rank_budget", lo=1)
    caller_max_exact: int | None = (
        None
        if max_exact_qubits is None
        else _req_strict_int(max_exact_qubits, "max_exact_qubits", lo=1, hi=MAX_EXACT_QUBITS_CEILING)
    )
    caller_seed = _req_strict_int(seed, "seed")
    if isinstance(patch_widths, (str, bytes)) or not isinstance(patch_widths, Sequence):
        raise VLRouterError("patch_widths must be a sequence of integers.")
    norm_pw = tuple(_req_strict_int(w, "patch_widths entry", lo=1) for w in patch_widths)

    handle: Any | None = None
    handle_id: str | None = None
    bound_handle_ids: list[str] = []
    source_pin_digest: str | None = None
    effective_kind: str = k
    problem_input: Any
    target_digest: str

    if isinstance(target, (str, Path)):
        target_str = str(target).strip()
        if not target_str:
            raise VLRouterError("workbench solve target must be non-empty.")
        try:
            handle = session.resolve_handle(target_str)
        except (KeyError, HandleError):
            handle = None

        if handle is None and not target_str.startswith("handle://"):
            # Reuse an existing pinned handle if this exact local file is already mounted
            # (so post-mount file mutations OR deletions fail closed with SourcePinDriftError!).
            cand_path: Path | None = None
            is_local_uri = target_str.startswith("file://")
            if is_local_uri:
                from vl.handles import _file_uri_to_path

                cand_path = _file_uri_to_path(target_str).resolve()
            elif not target_str.lower().startswith(("http://", "https://")):
                try:
                    cand_path = Path(target_str).resolve()
                except OSError:
                    cand_path = None
            if cand_path is not None:
                for desc in session.handles.list_handles():
                    if desc.get("kind") == "local_file" and Path(str(desc["path"])).resolve() == cand_path:
                        handle = session.get_handle(str(desc["handle_id"]))
                        break
            if handle is None and (is_local_uri or (cand_path is not None and cand_path.is_file())):
                try:
                    handle = session.mount_handle(target_str)
                except HandleError as exc:
                    raise VLRouterError(f"Failed to mount workbench target {target_str!r}: {exc}") from exc

        if handle is None:
            raise VLRouterError(f"Unknown mounted handle or missing file: {target_str!r}")

        if session.freshness_policy == "current":
            try:
                handle.revalidate()
            except SourcePinDriftError:
                session.invalidate_implications(handle.pin_digest, reason="workbench_solve_pin_drift")
                session._admission_mode = "refused"
                raise

        is_cnf_hint = k == "sat" or (
            k == "auto" and isinstance(handle, LocalFileHandle) and handle.path.suffix.lower() == ".cnf"
        )
        max_bytes = DEFAULT_MAX_CNF_BYTES if is_cnf_hint else DEFAULT_MAX_JSON_BYTES
        total = int(handle.total_bytes)
        if total == 0:
            raise VLRouterError(f"Mounted handle {handle.handle_id!r} is empty.")
        if total > max_bytes:
            from vl.handles import HandleBudgetError

            raise HandleBudgetError(
                f"Mounted handle {handle.handle_id!r} ({total} B) exceeds solve budget ({max_bytes} B)."
            )
        win = session.read_handle_window(handle.handle_id, 0, total, max_bytes=max_bytes)
        try:
            text = win.data.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise VLRouterError(f"Mounted handle {handle.handle_id!r} is not valid UTF-8.") from exc

        if k == "sat" or (k == "auto" and (is_cnf_hint or not text.lstrip().startswith("{"))):
            problem_input = text
            effective_kind = "sat" if k == "auto" else k
        else:
            problem_input = parse_strict_json(win.data)
            if not isinstance(problem_input, Mapping):
                raise VLRouterError(f"Expected JSON object in handle {handle.handle_id!r}.")
            effective_kind = k
        handle_id = handle.handle_id
        bound_handle_ids = [handle.handle_id]
        source_pin_digest = handle.pin_digest
        target_digest = win.sha256
    elif isinstance(target, Mapping):
        if "dimacs" in target and target["dimacs"] is not None:
            if type(target["dimacs"]) is not str or not target["dimacs"].strip():
                raise VLRouterError("'dimacs' must be a non-empty string.")
            problem_input = target["dimacs"]
            effective_kind = "sat" if k == "auto" else k
        else:
            problem_input = dict(target)
            effective_kind = k
        raw_pin = target.get("source_pin_digest")
        if raw_pin is not None:
            if type(raw_pin) is not str:
                raise VLRouterError("'source_pin_digest' must be a 64-char hex string.")
            source_pin_digest = raw_pin
        target_digest = domain_digest("vl.workbench-inline-target.v1", _sanitize_workbench_json(target))
    else:
        raise VLRouterError("workbench solve target must be a handle/path string or JSON object.")

    # Strictly validate integer fields inside mapping inputs (rejecting bool coercion)
    # and clamp file/payload `max_exact_qubits` & `rank_budget` to caller caps and global ceiling.
    eff_rank_budget = caller_rank_budget
    eff_max_exact = caller_max_exact
    eff_pw = norm_pw
    eff_seed = caller_seed
    if isinstance(problem_input, Mapping):
        clean_input: dict[str, Any] = dict(problem_input)
        if "n_qubits" in clean_input:
            clean_input["n_qubits"] = _req_strict_int(clean_input["n_qubits"], "n_qubits", lo=1)
        if "n_vars" in clean_input:
            clean_input["n_vars"] = _req_strict_int(clean_input["n_vars"], "n_vars", lo=0)
        if "n_bits" in clean_input:
            clean_input["n_bits"] = _req_strict_int(clean_input["n_bits"], "n_bits", lo=1)
        if "rank_budget" in clean_input:
            in_rb = _req_strict_int(clean_input["rank_budget"], "rank_budget", lo=1)
            eff_rank_budget = min(caller_rank_budget, in_rb)
        if "max_exact_qubits" in clean_input:
            raw_in_meq = clean_input["max_exact_qubits"]
            if raw_in_meq is None:
                eff_max_exact = caller_max_exact
            else:
                in_meq = _req_strict_int(raw_in_meq, "max_exact_qubits", lo=1)
                eff_max_exact = in_meq if caller_max_exact is None else min(caller_max_exact, in_meq)
        if "patch_widths" in clean_input:
            raw_in_pw = clean_input["patch_widths"]
            if isinstance(raw_in_pw, (str, bytes)) or not isinstance(raw_in_pw, Sequence):
                raise VLRouterError("patch_widths must be a sequence of integers.")
            eff_pw = tuple(_req_strict_int(w, "patch_widths entry", lo=1) for w in raw_in_pw)
            clean_input["patch_widths"] = list(eff_pw)
        if "seed" in clean_input:
            eff_seed = _req_strict_int(clean_input["seed"], "seed")
            clean_input["seed"] = eff_seed
        if "rank_budget" in clean_input or "gates" in clean_input:
            clean_input["rank_budget"] = eff_rank_budget
        if "max_exact_qubits" in clean_input or "gates" in clean_input:
            clean_input["max_exact_qubits"] = eff_max_exact
        problem_input = clean_input

    if idempotency_key is not None:
        if type(idempotency_key) is not str or not idempotency_key.strip():
            raise VLRouterError("idempotency_key must be a non-empty string.")
        idem_key = idempotency_key
    else:
        idem_key = domain_digest(
            "vl.workbench-solve.v1",
            {
                "effective_kind": effective_kind,
                "max_exact_qubits": eff_max_exact,
                "patch_widths": list(eff_pw),
                "probe_centers": _sanitize_workbench_json(probe_centers) if probe_centers is not None else None,
                "rank_budget": eff_rank_budget,
                "seed": eff_seed,
                "source_pin_digest": source_pin_digest or "",
                "target_digest": target_digest,
            },
        )

    op_descriptor = {
        "effective_kind": effective_kind,
        "handle_id": handle_id,
        "kind": "workbench.solve",
        "target_digest": target_digest,
    }

    def _do_solve() -> dict[str, Any]:
        t0 = time.perf_counter()
        nav = QStarNavigator()
        cal_state = session.get_calibrator_state()
        raw_state = cal_state.get("raw_state")
        if isinstance(raw_state, Mapping) and raw_state:
            with contextlib.suppress(ValueError, TypeError, KeyError, RuntimeError):
                nav.load_state(raw_state)
        try:
            if (
                effective_kind == "bqp"
                and isinstance(problem_input, Mapping)
                and "n_qubits" in problem_input
                and "gates" in problem_input
            ):
                qres = nav.navigate_bqp(
                    problem_input["n_qubits"],
                    problem_input["gates"],
                    name=str(problem_input.get("name", "circuit")),
                    source_pin_digest=source_pin_digest,
                    rank_budget=eff_rank_budget,
                    max_exact_qubits=eff_max_exact,
                    patch_widths=eff_pw,
                    seed=eff_seed,
                )
            elif effective_kind == "sat" and isinstance(problem_input, str):
                qres = nav.navigate_dimacs(
                    problem_input,
                    source_pin_digest=source_pin_digest,
                    probe_centers=probe_centers,
                )
            elif (
                effective_kind == "sat"
                and isinstance(problem_input, Mapping)
                and "clauses" in problem_input
            ):
                qres = nav.navigate_sat(
                    problem_input.get("n_vars", 0),
                    problem_input["clauses"],
                    source_pin_digest=source_pin_digest,
                    probe_centers=problem_input.get("probe_centers", probe_centers),
                )
            else:
                qres = nav.navigate_auto(
                    problem_input,
                    kind=effective_kind,
                    source_pin_digest=source_pin_digest,
                    rank_budget=eff_rank_budget,
                    max_exact_qubits=eff_max_exact,
                )
        except (AlgosolveBridgeError, BQPBridgeError, ValueError, TypeError, KeyError) as exc:
            raise VLRouterError(f"QStarNavigator solve failed: {exc}") from exc

        ok, errs = verify_obstruction_route_receipt(qres.receipt)
        if not ok:
            raise AuthorityRefusedError(f"Obstruction-route receipt verification failed: {errs}")
        elapsed_ms = round((time.perf_counter() - t0) * 1e3, 3)

        eff_pin = str(qres.receipt["source_pin_digest"])
        imp_edges: list[list[int]] = []
        if qres.domain_kind == "sat_cnf":
            imp_edges = [[int(u), int(v)] for u, v in nav.get_implication_graph(eff_pin).edges()[:64]]

        exported = _sanitize_workbench_json(nav.export_state())
        # Keep persisted calibrator state compact; SGL-001 implications are persisted separately in session._implications
        if isinstance(exported, dict) and isinstance(exported.get("sat_engine"), dict):
            exported["sat_engine"] = {
                ek: ev for ek, ev in exported["sat_engine"].items() if ek != "implication_graphs"
            }
        if isinstance(exported, dict) and isinstance(exported.get("promoted_history"), list):
            exported["promoted_history"] = exported["promoted_history"][-32:]

        return {
            "elapsed_ms": elapsed_ms,
            "implication_edges": imp_edges,
            "nav_state": exported,
            "qstar": _sanitize_workbench_json(qres.to_dict()),
            "receipt": dict(qres.receipt),
        }

    op_state, result_bytes, executed_now = session.execute_idempotent(
        "workbench.solve",
        idem_key,
        _do_solve,
        descriptor=op_descriptor,
        publish=publish,
        handle_ids=bound_handle_ids,
    )
    committed = parse_strict_json(result_bytes)
    if not isinstance(committed, Mapping) or "receipt" not in committed or "qstar" not in committed:
        raise VLRouterError("Corrupt committed workbench solve artifact.")
    q_rcpt = dict(committed["receipt"])
    ok, errs = verify_obstruction_route_receipt(q_rcpt)
    if not ok:
        raise AuthorityRefusedError(f"Committed obstruction-route receipt failed verification: {errs}")

    edges_recorded = 0
    if executed_now:
        promoted_list = committed["qstar"].get("promoted_obstructions", [])
        inv_ids: list[str] = []
        for idx, obs in enumerate(promoted_list if isinstance(promoted_list, list) else []):
            if isinstance(obs, Mapping):
                obs_kind = str(obs.get("kind", "obstruction"))
                inv_id = f"{q_rcpt['route_id']}:{obs_kind}:{idx}"
                inv_ids.append(obs_kind)
                session.record_invariant(inv_id, _sanitize_workbench_json(obs))
        session.record_calibrator_update(
            str(q_rcpt["solver_backend"]),
            f"{q_rcpt['domain_kind']}:{q_rcpt['stratification']}",
            float(committed.get("elapsed_ms", 0.0)),
            solved=bool(q_rcpt["independent_verified"]),
            calibrator_state=committed.get("nav_state"),
            invariant_ids=inv_ids,
        )
        eff_pin = str(q_rcpt["source_pin_digest"])
        for pair in committed.get("implication_edges", []):
            if isinstance(pair, list) and len(pair) == 2:
                session.record_implication(eff_pin, int(pair[0]), int(pair[1]), handle_id=handle_id)
                edges_recorded += 1

    return {
        "handle_id": handle_id,
        "implication_edges_recorded": edges_recorded,
        "operation": {
            "executed_now": executed_now,
            "operation_id": op_state.operation_id,
            "status": op_state.status,
        },
        "qstar": committed["qstar"],
        "receipt": q_rcpt,
        "session_id": session.session_id,
        "session_receipt": session.emit_receipt(),
        "source_pin_digest": str(q_rcpt["source_pin_digest"]),
        "status": "PASS",
    }


class VLDaemonRuntime:
    """Persistent single-node Virtual Layer runtime uniting Wedge A storage/routing and Wedge B VI protocol."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        cost_ceiling: NavigationCostVector | None = None,
        max_external_local_bytes: int = 262_144,
        allowed_external_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
        allow_internet_vi_loopback: bool = False,
        internet_vi_allowed_hosts: Sequence[str] | None = None,
        tls_ca_file: str | Path | None = None,
        tls_client_certfile: str | Path | None = None,
        tls_client_keyfile: str | Path | None = None,
        chat_plugins: Any | None = None,
    ) -> None:
        if type(allow_internet_vi_loopback) is not bool:
            raise ValueError("allow_internet_vi_loopback must be a strict bool.")
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.started_at = time.time()
        self.allowed_external_hosts: tuple[str, ...] = tuple(
            h.strip().lower() for h in allowed_external_hosts if isinstance(h, str) and h.strip()
        )
        self.allow_internet_vi_loopback: bool = allow_internet_vi_loopback
        self.internet_vi_allowed_hosts: tuple[str, ...] | None = (
            None
            if internet_vi_allowed_hosts is None
            else tuple(h.strip().lower() for h in internet_vi_allowed_hosts if isinstance(h, str) and h.strip())
        )
        self.tls_ca_file = tls_ca_file
        self.tls_client_certfile = tls_client_certfile
        self.tls_client_keyfile = tls_client_keyfile

        self.page_space = DiskPageSpace(self.data_dir / "pagespace")
        self.memory = PersistentStructuralMemory(self.data_dir / "memory", page_space=self.page_space)
        self.cas_register = PersistentCasRegister(self.data_dir / "cas_epoch.json")
        self.effect_ledger = EffectLedger(self.data_dir / "effect_wal.jsonl")
        self.hypervisor = ReceiverHypervisor(
            cost_ceiling=(
                cost_ceiling
                if cost_ceiling is not None
                else NavigationCostVector(
                    latency_ms=120_000.0,
                    compute_ops=1e10,
                    bytes_moved=2e9,
                    verification_ops=1e7,
                    probe_count=1e6,
                    fallback_risk=1.0,
                )
            )
        )
        self.external_bus = ExternalMemoryBus(max_local_bytes=max_external_local_bytes)
        self.path_fabric = ActivePathComputeFabric(
            self.external_bus,
            allowed_peer_hosts=self.allowed_external_hosts,
            ca_file=self.tls_ca_file,
            client_certfile=self.tls_client_certfile,
            client_keyfile=self.tls_client_keyfile,
        )
        self.router = VLRouter(
            page_space=self.page_space,
            structural_memory=self.memory,
            hypervisor=self.hypervisor,
            effect_ledger=self.effect_ledger,
            external_bus=self.external_bus,
            path_fabric=self.path_fabric,
            allow_internet_vi_loopback=self.allow_internet_vi_loopback,
            internet_vi_allowed_hosts=self.internet_vi_allowed_hosts,
        )
        self.vi = CognitiveSubstrate(
            self.data_dir / "vi",
            page_space=self.page_space,
            structural_memory=self.memory,
            cas_register=self.cas_register,
            hypervisor=self.hypervisor,
        )
        self._nav_lock = threading.RLock()
        self._nav_manifest_path = self.data_dir / "raw_navigator_head.json"
        self._nav_lock_path = self.data_dir / ".raw_navigator_head.lock"
        self._raw_navigator: Any | None = None
        self._raw_navigator_digest: str | None = None
        self._fleet_lock = threading.RLock()
        self._fleet_engine: Any | None = None
        self.mesh_broker = MeshBroker()
        self._wan_relay_lock = threading.RLock()
        self._wan_relay: Any | None = None
        self._workbench_lock = threading.RLock()
        self._workbench_sessions: dict[str, Any] = {}
        self._default_session_id: str = "default"
        self._chat_lock = threading.RLock()
        self._chat_plugins: Any | None = chat_plugins
        self._chat_plane: Any | None = None
        self._bootstrap_manifest: dict[str, Any] | None = None

    def status(self) -> dict[str, Any]:
        _ensure_workspace_root()
        cuda_info: dict[str, Any] = {"available": False}
        try:
            from adapters.cuda import CUDA_BRIDGE

            cuda_info = CUDA_BRIDGE.device_info
        except (ImportError, OSError, RuntimeError):
            cuda_info = {"available": False}

        wasm_path = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
        return {
            "cas_register": self.cas_register.snapshot(),
            "cuda": cuda_info,
            "data_dir": str(self.data_dir),
            "external_bus": self.external_bus.stats(),
            "native_vl_core_loaded": BRIDGE.is_native_loaded,
            "page_space": self.page_space.stats(),
            "platform": sys.platform,
            "status": "OK",
            "structural_memory": self.memory.stats(),
            "uptime_seconds": round(time.time() - self.started_at, 3),
            "vi_substrate": self.vi.stats(),
            "wasm_built": wasm_path.is_file(),
        }

    def route_task(self, request: Mapping[str, Any]) -> dict[str, Any]:
        return self.router.route(request).to_dict()

    def put_page_b64(self, data_b64: str) -> dict[str, Any]:
        raw = base64.b64decode(data_b64.encode("ascii"), validate=True)
        dg = self.page_space.put_page(raw)
        return {"byte_len": len(raw), "page_digest": dg}

    def get_page_b64(self, page_digest: str) -> dict[str, Any]:
        raw = self.page_space.get_page(page_digest)
        return {
            "byte_len": len(raw),
            "data_b64": base64.b64encode(raw).decode("ascii"),
            "page_digest": page_digest,
        }

    def list_grounds(self) -> dict[str, Any]:
        return {"grounds": self.memory.list_records(), "stats": self.memory.stats()}

    def register_vi_agent(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        ident, kp = self.vi.register_agent(
            str(payload["agent_id"]),
            agent_kind=str(payload.get("agent_kind", "mcp_external")),
            public_key_hex=payload.get("public_key_hex"),
            capabilities=tuple(payload.get("capabilities", [])),
            metadata=payload.get("metadata"),
        )
        return {"agent": ident.to_dict(), "managed_local_key": kp is not None}

    def publish_vi_claim(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        # Accept either a pre-signed `vl.vi-claim.v1` packet OR an unsigned convenience payload for a daemon-managed agent
        if payload.get("schema") == "vl.vi-claim.v1" and payload.get("signature_hex"):
            claim = dict(payload)
        else:
            aid = str(payload["agent_id"])
            kp = self.vi.get_local_keypair(aid)
            if kp is None:
                _, kp = self.vi.register_agent(
                    aid, agent_kind=str(payload.get("agent_kind", "mcp_external"))
                )
            assert kp is not None
            ep_raw = str(payload.get("epistemic_status", EpistemicStatus.OBSERVED.value)).strip().lower()
            ep = EpistemicStatus(ep_raw)
            claim = build_signed_vi_claim(
                agent_id=aid,
                keypair=kp,
                topic=str(payload["topic"]),
                value=payload["value"],
                epistemic_status=ep,
                ground_fingerprint=str(payload.get("ground_fingerprint", "")),
                receipt_digest=str(payload.get("receipt_digest", "")),
                page_refs=tuple(payload.get("page_refs", [])),
                parent_claim_digests=tuple(payload.get("parent_claim_digests", [])),
                claim_id=str(payload.get("claim_id", "")),
            )
        return self.vi.publish_claim(claim)

    def audit_vi_consensus(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.vi.audit_consensus_round(
            str(payload["topic"]),
            claim_digests=payload.get("claim_digests"),
            quarantine_dissenters=bool(payload.get("quarantine_dissenters", True)),
        )

    def list_vi_agents(self) -> dict[str, Any]:
        return {"agents": self.vi.list_agents(), "stats": self.vi.stats()}

    def get_vi_topic_claims(self, topic: str, *, lane: str | None = None) -> dict[str, Any]:
        return {"claims": self.vi.get_topic_claims(topic, lane=lane), "topic": topic}

    def run_vi_inference(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run real open-model or MoE inference backed by this daemon's persistent `DiskPageSpace`."""
        _ensure_workspace_root()
        from adapters.intelligence.inference import run_model_inference_live

        return run_model_inference_live(
            repo_id=str(payload.get("repo_id", "HuggingFaceTB/SmolLM2-135M-Instruct")),
            prompt=str(payload.get("prompt", "The capital of France is")),
            max_new_tokens=int(payload.get("max_new_tokens", 8)),
            max_layers=(None if payload.get("max_layers") is None else int(payload["max_layers"])),
            use_cuda=bool(payload.get("use_cuda", True)),
            adaptive_precision=bool(payload.get("adaptive_precision", True)),
            early_exit=bool(payload.get("early_exit", False)),
            page_space=self.page_space,
            mode=str(payload.get("mode", "dense")),
        )

    def observe_raw(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Observe raw internet/application data at face value (`vl.perception.inspect_raw_artifact`)."""
        if "data_b64" in payload and payload["data_b64"] is not None:
            raw: bytes | str = base64.b64decode(str(payload["data_b64"]).encode("ascii"), validate=True)
        elif "text" in payload and payload["text"] is not None:
            raw = str(payload["text"])
        else:
            raise VLRouterError("observe_raw requires 'text' or 'data_b64'.")
        dim = payload.get("dimension", 64)
        top_k = payload.get("top_k", 5)
        if isinstance(dim, bool) or not isinstance(dim, int) or not (1 <= dim <= 4096):
            raise VLRouterError("observe_raw 'dimension' must be an integer in [1, 4096].")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (0 <= top_k <= 256):
            raise VLRouterError("observe_raw 'top_k' must be an integer in [0, 256].")
        return inspect_raw_artifact(
            raw,
            source=str(payload.get("source", "daemon-raw")),
            modality=str(payload.get("modality", "auto")),
            dimension=dim,
            top_k=top_k,
        )

    def inspect_model(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Classify any HuggingFace model (or inline config) along the 5 orthogonal axes & 8 GB VRAM budget."""
        _ensure_workspace_root()
        from adapters.intelligence.inference import ShardedSafetensorsRangeMemory
        from adapters.intelligence.weight_store import inspect_model_architecture

        raw_vram_gb = payload.get("vram_gb", 6.8)
        if isinstance(raw_vram_gb, bool) or not isinstance(raw_vram_gb, (int, float)):
            raise VLRouterError("inspect_model 'vram_gb' must be a positive finite number.")
        vram_gb = float(raw_vram_gb)
        if not math.isfinite(vram_gb) or vram_gb <= 0.0:
            raise VLRouterError("inspect_model 'vram_gb' must be a positive finite number.")
        vram_cap = max(1, int(vram_gb * (1024**3)))
        if isinstance(payload.get("config"), Mapping):
            t_names = payload.get("tensor_names")
            if t_names is not None and (
                isinstance(t_names, (str, bytes))
                or not isinstance(t_names, list)
                or any(not isinstance(t, str) for t in t_names)
            ):
                raise VLRouterError("inspect_model 'tensor_names' must be a list of strings.")
            arch = inspect_model_architecture(
                payload["config"],
                tensor_names=t_names,
                total_model_bytes=payload.get("total_model_bytes"),
                vram_cap_bytes=vram_cap,
            )
            return {"architecture": arch, "mode": "inline_config", "status": "PASS"}
        repo_id = str(payload.get("repo_id", "")).strip()
        if not repo_id:
            raise VLRouterError("inspect_model requires 'repo_id' or inline 'config'.")
        fast_mode = bool(payload.get("fast", False))
        mem = ShardedSafetensorsRangeMemory(
            repo_id,
            page_space=self.page_space,
            revision=str(payload.get("revision", "main")),
            load_index=not fast_mode,
        )
        try:
            arch = inspect_model_architecture(
                mem.config,
                tensor_names=None if fast_mode else list(mem.weight_map.keys()),
                total_model_bytes=mem.total_model_bytes,
                vram_cap_bytes=vram_cap,
            )
            return {
                "architecture": arch,
                "mode": "remote_config_fast_probe" if fast_mode else "remote_header_probe",
                "range_memory_stats": mem.stats(),
                "repo_id": repo_id,
                "status": "PASS",
            }
        finally:
            mem.close()

    def synthesize_procedural(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Synthesize a zero-download `ProceduralModelGenome`, verify with `audit.py`, and optionally execute it."""
        _ensure_workspace_root()
        from adapters.intelligence.inference import StreamingTransformerEngine
        from adapters.intelligence.weight_store import (
            synthesize_procedural_model_genome,
        )

        def _req_int(key: str, default: int, lo: int, hi: int) -> int:
            val = payload.get(key, default)
            if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
                raise VLRouterError(f"synthesize_procedural {key!r} must be an integer in [{lo}, {hi}].")
            return val

        model_id = str(payload.get("model_id", "vl-procedural/hybrid")).strip()
        if not model_id:
            raise VLRouterError("synthesize_procedural requires non-empty 'model_id'.")
        n_layers = _req_int("n_layers", 3, 1, 16)
        hidden_size = _req_int("hidden_size", 32, 4, 512)
        n_heads = _req_int("n_heads", 4, 1, 32)
        n_kv_heads = _req_int("n_kv_heads", min(2, n_heads), 1, n_heads)
        intermediate_size = _req_int("intermediate_size", hidden_size * 2, 4, 2048)
        vocab_size = _req_int("vocab_size", 64, 8, 4096)
        rank = _req_int("rank", 4, 1, 64)
        orbit_len = _req_int("orbit_len", 4, 0, 32)
        sparse_nnz = _req_int("sparse_nnz", 8, 0, 256)
        use_mhc = bool(payload.get("use_mhc", False))
        layer_types = payload.get("layer_types")
        if layer_types is not None and (
            isinstance(layer_types, (str, bytes))
            or not isinstance(layer_types, list)
            or any(not isinstance(lt, str) for lt in layer_types)
        ):
            raise VLRouterError("synthesize_procedural 'layer_types' must be a list of strings.")

        genome = synthesize_procedural_model_genome(
            model_id,
            seed=str(payload.get("seed", "vl-procedural-2026")),
            n_layers=n_layers,
            hidden_size=hidden_size,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            intermediate_size=intermediate_size,
            vocab_size=vocab_size,
            layer_types=layer_types,
            use_mhc=use_mhc,
            rank=rank,
            orbit_len=orbit_len,
            sparse_nnz=sparse_nnz,
        )
        cert = genome.to_certificate()
        audit_res = self.audit_bundle(cert)

        gen_out: dict[str, Any] | None = None
        prompt = payload.get("prompt")
        if prompt is not None:
            max_new = _req_int("max_new_tokens", 4, 1, 16)
            prov = genome.to_provider()
            with StreamingTransformerEngine(prov, use_cuda=False) as eng:
                gen_out = eng.generate_dense(str(prompt), max_new_tokens=max_new, adaptive_precision=False)
                gen_out["structural_eval_calls"] = prov.structural_eval_calls

        return {
            "audit": audit_res,
            "certificate": cert,
            "compression_ratio": round(genome.compression_ratio, 4),
            "generation": gen_out,
            "genome_digest": genome.genome_digest,
            "model_id": genome.model_id,
            "status": "PASS",
        }

    def navigate_raw(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run receiver-governed `AutopoieticRawNavigator` step or multi-step raw workflow via `EffectLedger` WAL."""
        _ensure_workspace_root()
        from adapters.intelligence.lifting_and_distill import (
            AutopoieticRawNavigator,
            MultiModelTraceHarvester,
            RawFormatVLNavigator,
        )

        intention_tag = str(payload.get("intention_tag", "")).strip()
        if not intention_tag:
            raise VLRouterError("navigate_raw requires non-empty 'intention_tag'.")
        raw_hosts = payload.get("approved_hosts", ["127.0.0.1", "localhost"])
        if (
            isinstance(raw_hosts, (str, bytes))
            or not isinstance(raw_hosts, list)
            or any(not isinstance(h, str) or not h.strip() for h in raw_hosts)
        ):
            raise VLRouterError("navigate_raw 'approved_hosts' must be a list of non-empty hostnames.")
        approved_hosts = frozenset(h.strip().lower() for h in raw_hosts)

        min_conf_raw = payload.get("min_confidence", 0.55)
        if (
            isinstance(min_conf_raw, bool)
            or not isinstance(min_conf_raw, (int, float))
            or not math.isfinite(float(min_conf_raw))
            or not (0.0 <= float(min_conf_raw) <= 1.0)
        ):
            raise VLRouterError("navigate_raw 'min_confidence' must be a finite number in [0.0, 1.0].")
        min_conf = float(min_conf_raw)

        with self._nav_lock, advisory_file_lock(self._nav_lock_path):
            if self._raw_navigator is None:
                if self._nav_manifest_path.is_file():
                    raw_m = self._nav_manifest_path.read_bytes()
                    manifest = parse_strict_json(raw_m)
                    self._raw_navigator = RawFormatVLNavigator.load_from_page_space(self.page_space, manifest)
                    self._raw_navigator_digest = str(manifest["state_digest"])
                else:
                    self._raw_navigator = RawFormatVLNavigator(
                        obs_dim=32, intent_dim=12, hidden_dim=48, pointer_dim=24, seed=73
                    )
            nav = self._raw_navigator

            def _persist_nav() -> str:
                manifest = nav.save_to_page_space(self.page_space)
                raw_out = (json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
                tmp_p = self._nav_manifest_path.with_suffix(".json.tmp")
                with tmp_p.open("wb") as fh:
                    fh.write(raw_out)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_p, self._nav_manifest_path)
                self._raw_navigator_digest = str(manifest["state_digest"])
                return self._raw_navigator_digest

            # Optional supervised trace batch to train/adapt the persistent daemon navigator
            train_traces = payload.get("train_traces")
            train_summary: dict[str, Any] | None = None
            steps_before = int(nav.training_steps)
            if train_traces is not None:
                if not isinstance(train_traces, list) or not train_traces:
                    raise VLRouterError("navigate_raw 'train_traces' must be a non-empty list.")
                harvester = MultiModelTraceHarvester()
                for idx, item in enumerate(train_traces):
                    if not isinstance(item, Mapping):
                        raise VLRouterError(f"train_traces[{idx}] must be an object.")
                    if "data_b64" in item and item["data_b64"] is not None:
                        t_raw: bytes | str = base64.b64decode(str(item["data_b64"]).encode("ascii"), validate=True)
                    elif "text" in item and item["text"] is not None:
                        t_raw = str(item["text"])
                    else:
                        raise VLRouterError(f"train_traces[{idx}] requires 'text' or 'data_b64'.")
                    t_act = str(item.get("action", ""))
                    t_uid = item.get("target_unit_id")
                    t_intent = str(item.get("intention_tag", intention_tag))
                    harvester.harvest_round(
                        trace_id=f"daemon-tr-{idx}",
                        raw_payload=t_raw,
                        intention_tag=t_intent,
                        teacher_responses={"daemon_verified": {"action": t_act, "target_unit_id": t_uid}},
                        source=str(item.get("source", "daemon-train")),
                        modality=str(item.get("modality", "auto")),
                    )
                epochs_raw = payload.get("epochs", 40)
                if isinstance(epochs_raw, bool) or not isinstance(epochs_raw, int) or not (1 <= epochs_raw <= 200):
                    raise VLRouterError("navigate_raw 'epochs' must be an integer in [1, 200].")
                train_summary = nav.train_on_harvested_traces(harvester, epochs=epochs_raw, lr=0.02, lambda_cka=0.0)
                _persist_nav()

            auto = AutopoieticRawNavigator(
                nav,
                hypervisor=self.hypervisor,
                effect_ledger=self.effect_ledger,
                approved_hosts=approved_hosts,
                min_confidence=min_conf,
                page_space=self.page_space,
                ca_file=self.tls_ca_file,
            )

            if payload.get("url"):
                max_steps_raw = payload.get("max_steps", 4)
                if isinstance(max_steps_raw, bool) or not isinstance(max_steps_raw, int) or not (1 <= max_steps_raw <= 12):
                    raise VLRouterError("navigate_raw 'max_steps' must be an integer in [1, 12].")
                raw_si = payload.get("step_intentions")
                step_intents = [str(s) for s in raw_si] if isinstance(raw_si, list) else None
                wf = auto.navigate_workflow(
                    str(payload["url"]),
                    intention_tag=intention_tag,
                    step_intentions=step_intents,
                    max_steps=max_steps_raw,
                    online_adapt=bool(payload.get("online_adapt", False)),
                )
                if int(nav.training_steps) != steps_before:
                    _persist_nav()
                return {
                    **wf,
                    "navigator_state_digest": self._raw_navigator_digest,
                    "status": "PASS",
                    "train_summary": train_summary,
                }

            if "data_b64" in payload and payload["data_b64"] is not None:
                raw_in: bytes | str = base64.b64decode(str(payload["data_b64"]).encode("ascii"), validate=True)
            elif "text" in payload and payload["text"] is not None:
                raw_in = str(payload["text"])
            else:
                raise VLRouterError("navigate_raw requires 'url', 'text', or 'data_b64'.")

            step_res = auto.step_raw(
                raw_in,
                intention_tag=intention_tag,
                base_url=str(payload["base_url"]) if payload.get("base_url") else None,
                source=str(payload.get("source", "daemon-raw")),
                modality=str(payload.get("modality", "auto")),
                execute_network=bool(payload.get("execute_network", False)),
                online_adapt=bool(payload.get("online_adapt", False)),
            )
            step_res.pop("next_payload_bytes", None)
            if int(nav.training_steps) != steps_before:
                _persist_nav()
            return {
                **step_res,
                "navigator_state_digest": self._raw_navigator_digest,
                "status": "PASS",
                "train_summary": train_summary,
            }

    def audit_bundle(self, bundle: Mapping[str, Any]) -> dict[str, Any]:
        """Invoke the zero-import standalone auditor `verifiers/audit.py` on any supported bundle."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
            tf.write(json.dumps(bundle, allow_nan=False))
            tmp_path = Path(tf.name)
        try:
            proc = subprocess.run(
                [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(tmp_path)],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0:
                raise AuthorityRefusedError(f"Standalone audit.py failed: {(proc.stderr or proc.stdout).strip()}")
            return json.loads(proc.stdout)
        finally:
            tmp_path.unlink(missing_ok=True)

    # --- Stage 9: Universal External Memory Bus, Active Path Compute, Capsules, & Streaming Vision ---

    def list_external_spaces(self) -> dict[str, Any]:
        return {"spaces": self.external_bus.list_spaces(), "stats": self.external_bus.stats()}

    def read_external_window(self, space_id: str, offset: int, length: int) -> dict[str, Any]:
        raw, rcpt = self.external_bus.read_window(space_id, offset, length)
        return {
            "data_b64": base64.b64encode(raw).decode("ascii"),
            "receipt": rcpt.to_dict(),
            "sha256": rcpt.sha256,
        }

    def mount_external_space(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        kind = str(payload.get("kind", "")).strip().lower()
        space_id = payload.get("space_id")
        if type(space_id) is not str or not space_id.strip():
            raise VLRouterError("mount_external_space requires a non-empty string 'space_id'.")

        def _req_i(val: Any, label: str) -> int:
            if isinstance(val, bool) or not isinstance(val, int):
                raise VLRouterError(f"mount_external_space {label!r} must be an integer (not bool).")
            return val

        if kind == "procedural":
            tile_b64 = payload.get("tile_b64")
            tile = base64.b64decode(str(tile_b64).encode("ascii"), validate=True) if tile_b64 else None
            mount = ProceduralExternalSpaceMount(
                space_id=space_id,
                total_bytes=_req_i(payload["total_bytes"], "total_bytes"),
                tile=tile,
                stride_header=bool(payload.get("stride_header", False)),
                stride_step=_req_i(payload.get("stride_step", 37), "stride_step"),
                block_size=_req_i(payload.get("block_size", 512), "block_size"),
            )
        elif kind == "http":
            server_allow = set(self.allowed_external_hosts)
            raw_allow = payload.get("allowed_hosts")
            if raw_allow is not None:
                if (
                    isinstance(raw_allow, (str, bytes))
                    or not isinstance(raw_allow, list)
                    or any(type(h) is not str or not h.strip() for h in raw_allow)
                ):
                    raise VLRouterError("mount_external_space 'allowed_hosts' must be a list of non-empty hostnames.")
                req_hosts = tuple(h.strip().lower() for h in raw_allow)
                unauthorized = [h for h in req_hosts if h not in server_allow]
                if unauthorized:
                    raise AuthorityRefusedError(
                        f"Refused caller attempt to widen daemon allowed_external_hosts with {unauthorized!r} "
                        f"(daemon allows only {sorted(server_allow)})."
                    )
                effective_allow: tuple[str, ...] = req_hosts
            else:
                effective_allow = self.allowed_external_hosts
            raw_tb = payload.get("total_bytes")
            mount = HttpRangeSpaceMount(
                space_id=space_id,
                url=str(payload["url"]),
                allowed_hosts=effective_allow,
                total_bytes=(None if raw_tb is None else _req_i(raw_tb, "total_bytes")),
                ca_file=self.tls_ca_file,
                client_certfile=self.tls_client_certfile,
                client_keyfile=self.tls_client_keyfile,
            )
        elif kind == "bytes":
            raw_b64 = payload.get("data_b64")
            if type(raw_b64) is not str:
                raise VLRouterError("mount_external_space kind='bytes' requires string 'data_b64'.")
            raw = base64.b64decode(raw_b64.encode("ascii"), validate=True)
            mount = MemoryMapSpaceMount.from_buffer(space_id, raw)
        else:
            raise VLRouterError(f"Unsupported HTTP external mount kind {kind!r} (use procedural, http, or bytes).")
        return self.external_bus.mount(mount, replace=bool(payload.get("replace", True)))

    def execute_path_compute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if "hops" in payload:
            raw_hops = payload["hops"]
            if not isinstance(raw_hops, list):
                raise VLRouterError("execute_path_compute 'hops' must be a list.")
            for idx, h in enumerate(raw_hops):
                if isinstance(h, Mapping) and "ca_file" in h and h["ca_file"] is not None:
                    raise AuthorityRefusedError(
                        f"Caller-supplied hops[{idx}].ca_file is forbidden over HTTP; configure daemon tls_ca_file instead."
                    )
            return self.path_fabric.execute_pipeline(
                list(raw_hops),
                pipeline_id=str(payload.get("pipeline_id", "daemon.path")),
                initial_input=payload.get("initial_input"),
            )
        if "stage" in payload:
            res = execute_local_path_stage(
                payload["stage"],
                external_bus=self.external_bus,
                incoming_payload=payload.get("incoming_payload"),
                hop_id=str(payload.get("hop_id", "daemon.hop")),
            )
            res["output_digest"] = domain_digest("vl.path-payload.v1", res["output"])
            return res
        raise VLRouterError("execute_path_compute requires 'hops' or 'stage'.")

    def navigate_capsule(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.router.route({"kind": "capsule_navigate", "payload": dict(payload)}).to_dict()

    def scan_stream(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.router.route({"kind": "stream_vision", "payload": dict(payload)}).to_dict()

    # --- Stage 12: Continuous Autonomous Fleet Control Plane (lazy-imported `vl.fleet`) ---

    def _get_fleet_engine(self) -> Any:
        if self._fleet_engine is None:
            from vl.fleet import ContinuousFleetEngine

            self._fleet_engine = ContinuousFleetEngine(
                fleet_id=f"vl-daemon:{self.data_dir.name or 'default'}",
                wal_path=self.data_dir / "fleet_wal.jsonl",
            )
        return self._fleet_engine

    def fleet_status(self) -> dict[str, Any]:
        with self._fleet_lock:
            return dict(self._get_fleet_engine().status_snapshot())

    def fleet_submit_task(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("fleet_submit_task requires a JSON object.")
        from vl.fleet import FleetTask, validate_fleet_task

        task_id = payload.get("task_id")
        if type(task_id) is not str or not task_id.strip():
            raise VLRouterError("fleet_submit_task requires non-empty string 'task_id'.")
        source_channel = payload.get("source_channel", "http_daemon")
        if type(source_channel) is not str or not source_channel.strip():
            raise VLRouterError("fleet_submit_task 'source_channel' must be a non-empty string.")
        kind = payload.get("kind")
        if type(kind) is not str or not kind.strip():
            raise VLRouterError("fleet_submit_task requires non-empty string 'kind'.")
        idempotency_key = payload.get("idempotency_key")
        if type(idempotency_key) is not str or not idempotency_key.strip():
            raise VLRouterError("fleet_submit_task requires non-empty string 'idempotency_key'.")
        task_payload = payload.get("payload", {})
        if not isinstance(task_payload, Mapping):
            raise VLRouterError("fleet_submit_task 'payload' must be a JSON object.")
        priority = payload.get("priority", 50)
        if type(priority) is not int:
            raise VLRouterError("fleet_submit_task 'priority' must be an integer (not bool).")
        created_utc = payload.get("created_utc", "")
        if type(created_utc) is not str:
            raise VLRouterError("fleet_submit_task 'created_utc' must be a string.")

        task = FleetTask(
            task_id=task_id,
            source_channel=source_channel,
            kind=kind,
            payload=dict(task_payload),
            idempotency_key=idempotency_key,
            priority=priority,
            created_utc=created_utc,
        )
        validate_fleet_task(task)
        with self._fleet_lock:
            engine = self._get_fleet_engine()
            engine.submit_task(task)
            snap = engine.status_snapshot()
        return {
            "accepted": True,
            "idempotency_key": task.idempotency_key,
            "kind": task.kind,
            "pending_count": int(snap["pending_count"]),
            "source_channel": task.source_channel,
            "task_id": task.task_id,
        }

    def fleet_tick(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if payload is not None and not isinstance(payload, Mapping):
            raise VLRouterError("fleet_tick body must be a JSON object.")
        from vl.fleet import verify_fleet_dispatch_receipt

        with self._fleet_lock:
            receipt = self._get_fleet_engine().tick()
        ok, errs = verify_fleet_dispatch_receipt(receipt)
        if not ok:
            raise AuthorityRefusedError(f"Fleet dispatch receipt verification failed: {errs}")
        return dict(receipt)

    # --- Stage 14: Zero-Trust Heterogeneous Mesh Broker (`/v1/mesh/*`) ---

    def mesh_register(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.mesh_broker.register(payload)

    def mesh_enqueue(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.mesh_broker.enqueue(payload)

    def mesh_claim(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.mesh_broker.claim(payload)

    def mesh_submit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.mesh_broker.submit(payload)

    def mesh_status(self) -> dict[str, Any]:
        return self.mesh_broker.status()

    # --- Stage 15: VL-Lang Unified Calculus Compiler/Runtime (`/v1/vllang/run`) ---

    def run_vllang(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Compile and execute a bounded VL-Lang program and return its verified `vl.vllang-execution.v1` receipt."""
        if not isinstance(payload, Mapping):
            raise VLRouterError("vllang_run requires a JSON object.")
        source = payload.get("source")
        if type(source) is not str or not source.strip():
            raise VLRouterError("vllang_run requires a non-empty string 'source'.")
        source_bytes = source.encode("utf-8")
        if len(source_bytes) > MAX_VLLANG_SOURCE_BYTES:
            raise VLRouterError(
                f"VL-Lang source length {len(source_bytes)} bytes exceeds limit {MAX_VLLANG_SOURCE_BYTES} bytes."
            )
        options = payload.get("options")
        if options is None:
            opts: dict[str, Any] = {}
        elif isinstance(options, Mapping):
            opts = dict(options)
        else:
            raise VLRouterError("vllang_run 'options' must be a JSON object.")

        from vl.vl_lang import run_vl_program, verify_vllang_receipt

        # Refuse caller-supplied arbitrary filesystem session_dir / session objects over daemon boundary
        if "session_dir" in opts or "session" in opts:
            raise AuthorityRefusedError(
                "Caller-supplied options['session_dir'/'session'] is forbidden on VLDaemon; "
                "pass 'session_id' to bind to a daemon-confined persistent workbench session."
            )

        # Optional Stage 16 session binding when session_id or use_session is requested
        req_sid = payload.get("session_id")
        if req_sid is None and "session_id" in opts:
            req_sid = opts.pop("session_id")
        use_sess = bool(payload.get("use_session", False)) or bool(opts.pop("use_session", False))
        bind_session = req_sid is not None or use_sess
        if bind_session and req_sid is not None and (type(req_sid) is not str or not req_sid.strip()):
            raise VLRouterError("vllang_run 'session_id' must be a non-empty string.")

        def _invoke_vllang() -> Any:
            try:
                return run_vl_program(source, options=opts) if opts else run_vl_program(source)
            except TypeError:
                try:
                    return run_vl_program(source, **opts)
                except Exception as exc:
                    raise VLRouterError(f"VL-Lang execution failed: {exc}") from exc
            except (VLRouterError, AuthorityRefusedError, EpistemicAdmissionError):
                raise
            except Exception as exc:
                raise VLRouterError(f"VL-Lang execution failed: {exc}") from exc

        if bind_session:
            with self._workbench_lock:
                opts["session"] = self._get_workbench_session(req_sid)
                result = _invoke_vllang()
        else:
            result = _invoke_vllang()

        receipt = (
            result["receipt"]
            if (isinstance(result, Mapping) and "receipt" in result and isinstance(result["receipt"], Mapping))
            else result
        )
        if not isinstance(receipt, Mapping):
            raise VLRouterError("VL-Lang runtime returned non-object receipt.")
        ok = verify_vllang_receipt(receipt)
        if isinstance(ok, tuple):
            is_ok, errs = ok[0], ok[1] if len(ok) > 1 else ""
            if not is_ok:
                raise AuthorityRefusedError(f"VL-Lang receipt verification failed: {errs}")
        elif ok is False:
            raise AuthorityRefusedError("VL-Lang receipt verification failed.")
        return dict(receipt)

    # --- Stage 31: In-Motion PSLM Agent Runtime (`/v1/pslm/*`) ---

    def _ensure_pslm_importable(self) -> None:
        root_str = str(WORKSPACE_ROOT)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

    @staticmethod
    def _assert_pslm_safe_ops(ops: Sequence[Mapping[str, Any]]) -> None:
        if len(ops) > 128:
            raise VLRouterError(f"pslm_exec ops count {len(ops)} exceeds limit 128.")
        for idx, step in enumerate(ops):
            if not isinstance(step, Mapping):
                raise VLRouterError(f"pslm_exec ops[{idx}] must be a JSON object.")
            op_name = str(step.get("op", ""))
            args = step.get("args")
            has_path = bool(step.get("path")) or (isinstance(args, Mapping) and bool(args.get("path")))
            if op_name in ("pslm.snapshot", "pslm.restore") and has_path:
                raise AuthorityRefusedError(
                    f"{op_name} over daemon/MCP forbids arbitrary filesystem 'path'; use inline snapshot_json."
                )

    @staticmethod
    def _strict_int(val: Any, name: str, *, lo: int, hi: int) -> int:
        if type(val) is not int or val < lo or val > hi:
            raise VLRouterError(f"{name} must be an integer in [{lo}, {hi}], got {val!r}.")
        return val

    def pslm_schema(self) -> dict[str, Any]:
        """Return the canonical machine-readable `vl.pslm-agent-schema.v1` descriptor."""
        self._ensure_pslm_importable()
        from adapters.intelligence.pslm_agent_ir import get_pslm_agent_schema

        return dict(get_pslm_agent_schema())

    def pslm_bench(self) -> dict[str, Any]:
        """Run the deterministic `vl.pslm-motion.v1` benchmark and return its verified receipt."""
        self._ensure_pslm_importable()
        from adapters.intelligence.pslm_runtime import run_pslm_motion_benchmark

        return dict(run_pslm_motion_benchmark())

    def pslm_exec(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Execute a deterministic PSLM Agent-IR program (ops list or `.vl-pslm` DSL) under daemon sandbox."""
        if not isinstance(payload, Mapping):
            raise VLRouterError("pslm_exec requires a JSON object.")
        self._ensure_pslm_importable()
        from adapters.intelligence.pslm_agent_ir import (
            PSLM_AGENT_PROGRAM_SCHEMA,
            PSLMAgentExecutor,
            parse_pslm_dsl,
        )

        max_local_bytes = self._strict_int(payload.get("max_local_bytes", 65_536), "max_local_bytes", lo=1024, hi=1_048_576)
        ops_raw = payload.get("ops")
        dsl_raw = payload.get("dsl")
        if ops_raw is not None and dsl_raw is not None:
            raise VLRouterError("pslm_exec accepts either 'ops' or 'dsl', not both.")
        if dsl_raw is not None:
            if type(dsl_raw) is not str or not dsl_raw.strip():
                raise VLRouterError("pslm_exec 'dsl' must be a non-empty string.")
            if len(dsl_raw.encode("utf-8")) > 65_536:
                raise VLRouterError("pslm_exec 'dsl' exceeds 65536 bytes.")
            prog = parse_pslm_dsl(dsl_raw)
            ops = list(prog["ops"])
        elif isinstance(ops_raw, Sequence) and not isinstance(ops_raw, (str, bytes)):
            ops = [dict(step) for step in ops_raw]
        else:
            raise VLRouterError("pslm_exec requires 'ops' (array) or 'dsl' (string).")
        self._assert_pslm_safe_ops(ops)
        if not any(str(s.get("op", "")) == "pslm.init" for s in ops):
            ops = [{"op": "pslm.init", "max_local_bytes": max_local_bytes}] + ops
        ex = PSLMAgentExecutor()
        return dict(ex.execute_program({"schema": PSLM_AGENT_PROGRAM_SCHEMA, "ops": ops}))

    def pslm_forage(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run bounded epistemic foraging over seed URLs."""
        if not isinstance(payload, Mapping):
            raise VLRouterError("pslm_forage requires a JSON object.")
        seeds = payload.get("seed_urls")
        if not isinstance(seeds, Sequence) or isinstance(seeds, (str, bytes)) or not seeds:
            raise VLRouterError("pslm_forage requires a non-empty 'seed_urls' array.")
        max_pages = self._strict_int(payload.get("max_pages", 8), "max_pages", lo=1, hi=64)
        max_bytes = self._strict_int(payload.get("max_bytes_total", 131_072), "max_bytes_total", lo=1024, hi=4_194_304)
        target_query = str(payload.get("target_query", ""))
        init_op: dict[str, Any] = {
            "op": "pslm.init",
            "max_local_bytes": self._strict_int(payload.get("max_local_bytes", 65_536), "max_local_bytes", lo=1024, hi=1_048_576),
            "allow_loopback": bool(payload.get("allow_loopback", False)),
        }
        if payload.get("allowed_hosts") is not None:
            init_op["allowed_hosts"] = list(payload["allowed_hosts"])
        return self.pslm_exec(
            {
                "ops": [
                    init_op,
                    {
                        "op": "pslm.forage",
                        "seed_urls": [str(u) for u in seeds],
                        "target_query": target_query,
                        "max_pages": max_pages,
                        "max_bytes_total": max_bytes,
                    },
                    {"op": "pslm.emit_receipt"},
                ]
            }
        )

    def pslm_query(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Evaluate a K3 truth query and provenance-grounded realization against optional seed payloads."""
        if not isinstance(payload, Mapping):
            raise VLRouterError("pslm_query requires a JSON object.")
        subj = str(payload.get("subject", "")).strip()
        rel = str(payload.get("relation", "")).strip()
        obj = str(payload.get("object", "")).strip()
        if not (subj and rel and obj):
            raise VLRouterError("pslm_query requires non-empty 'subject', 'relation', and 'object'.")
        ops: list[dict[str, Any]] = []
        for doc in payload.get("ingest", ()) or ():
            if isinstance(doc, Mapping):
                ops.append({"op": "pslm.ingest_payload", **dict(doc)})
        ops.append({"op": "pslm.query_k3", "subject": subj, "relation": rel, "object": obj})
        ops.append({"op": "pslm.realize", "subject": subj, "relation": rel, "object": obj})
        ops.append({"op": "pslm.emit_receipt"})
        return self.pslm_exec(
            {
                "max_local_bytes": payload.get("max_local_bytes", 65_536),
                "ops": ops,
            }
        )

    # --- Stage 16: Bootstrapped Persistent VL Workbench (`/v1/sessions/*`, `/v1/workbench/*`) ---

    def _validate_session_id(self, session_id: str | None) -> str:
        if session_id is None:
            return self._default_session_id
        if type(session_id) is not str or _SESSION_DIR_ID_RE.fullmatch(session_id) is None or ".." in session_id:
            raise VLRouterError(
                "session_id must be 1..64 safe ASCII chars [A-Za-z0-9._-] without '..'."
            )
        return session_id

    def _get_workbench_session(
        self,
        session_id: str | None = None,
        *,
        freshness_policy: str = "current",
    ) -> Any:
        from vl.session import VLWorkbenchSession

        sid = self._validate_session_id(session_id)
        with self._workbench_lock:
            existing = self._workbench_sessions.get(sid)
            if existing is not None and not getattr(existing, "_closed", False):
                return existing
            sessions_root = (self.data_dir / "sessions").resolve()
            sdir = (sessions_root / sid).resolve()
            if sessions_root not in sdir.parents:
                raise AuthorityRefusedError(f"Refused session path escape for {sid!r}.")
            # Isolate each workbench session with its own ExternalMemoryBus to prevent cross-session mount collisions.
            session_bus = ExternalMemoryBus(max_local_bytes=self.external_bus.max_local_bytes)
            sess = VLWorkbenchSession.open(
                sdir,
                session_id=sid,
                external_bus=session_bus,
                freshness_policy=freshness_policy,
            )
            self._workbench_sessions[sid] = sess
            return sess

    def close_workbench_sessions(self) -> None:
        with self._workbench_lock:
            for sess in list(self._workbench_sessions.values()):
                with contextlib.suppress(OSError, RuntimeError, ValueError):
                    sess.close()
            self._workbench_sessions.clear()

    def session_status(self, session_id: str | None = None) -> dict[str, Any]:
        with self._workbench_lock:
            sess = self._get_workbench_session(session_id)
            return sess.status()

    def session_checkpoint(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if payload is not None and not isinstance(payload, Mapping):
            raise VLRouterError("session_checkpoint body must be a JSON object.")
        req = payload or {}
        with self._workbench_lock:
            sess = self._get_workbench_session(req.get("session_id"))
            cp = sess.checkpoint()
            return {"session_id": sess.session_id, **cp}

    def workbench_mount(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("workbench_mount requires a JSON object.")
        target = payload.get("target") or payload.get("uri") or payload.get("path") or payload.get("url")
        if type(target) is not str or not target.strip():
            raise VLRouterError("workbench_mount requires non-empty string 'target' (or 'uri'/'path'/'url').")
        handle_name = payload.get("name", payload.get("handle_id"))
        if handle_name is not None and (type(handle_name) is not str or not handle_name.strip()):
            raise VLRouterError("workbench_mount 'name'/'handle_id' must be a non-empty string.")
        retain = payload.get("retain", False)
        if type(retain) is not bool:
            raise VLRouterError("workbench_mount 'retain' must be a strict bool.")

        from vl.handles import DEFAULT_MAX_HANDLE_BYTES

        max_bytes = payload.get("max_bytes", DEFAULT_MAX_HANDLE_BYTES)
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise VLRouterError("workbench_mount 'max_bytes' must be an integer >= 1.")

        allowed_hosts: tuple[str, ...] | None = None
        if target.strip().lower().startswith("https://"):
            server_allow = set(self.allowed_external_hosts)
            raw_allow = payload.get("allowed_hosts")
            if raw_allow is not None:
                if (
                    isinstance(raw_allow, (str, bytes))
                    or not isinstance(raw_allow, list)
                    or any(type(h) is not str or not h.strip() for h in raw_allow)
                ):
                    raise VLRouterError("workbench_mount 'allowed_hosts' must be a list of non-empty hostnames.")
                req_hosts = tuple(h.strip().lower() for h in raw_allow)
                unauthorized = [h for h in req_hosts if h not in server_allow]
                if unauthorized:
                    raise AuthorityRefusedError(
                        f"Refused caller attempt to widen daemon allowed_external_hosts with {unauthorized!r}."
                    )
                allowed_hosts = req_hosts
            else:
                allowed_hosts = self.allowed_external_hosts

        with self._workbench_lock:
            sess = self._get_workbench_session(payload.get("session_id"))
            handle = sess.mount_handle(
                target.strip(),
                handle_id=handle_name,
                allowed_hosts=allowed_hosts,
                max_bytes=max_bytes,
                retain=retain,
            )
            return {
                "descriptor": handle.to_descriptor(),
                "handle_id": handle.handle_id,
                "mounted": True,
                "pin_digest": handle.pin_digest,
                "session_id": sess.session_id,
                "session_receipt": sess.emit_receipt(),
            }

    def workbench_solve(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("workbench_solve requires a JSON object.")
        raw_kind = payload.get("kind", "auto")
        if type(raw_kind) is not str:
            raise VLRouterError("workbench_solve 'kind' must be a string (auto|sat|bqp|csp|affine).")
        kind = raw_kind
        rank_budget = payload.get("rank_budget", 8)
        max_exact_qubits = payload.get("max_exact_qubits", None)
        patch_widths = payload.get("patch_widths", (2, 3, 4))
        seed = payload.get("seed", 42)
        probe_centers = payload.get("probe_centers")
        idem_key = payload.get("idempotency_key")

        target_ref = (
            payload.get("target")
            or payload.get("handle_id")
            or payload.get("handle")
            or payload.get("path")
        )
        if target_ref is not None:
            if type(target_ref) is not str or not target_ref.strip():
                raise VLRouterError("workbench_solve target/handle_id/path must be a non-empty string.")
            solve_target: str | Mapping[str, Any] = target_ref.strip()
        elif isinstance(payload.get("spec"), Mapping):
            solve_target = payload["spec"]
        elif any(k in payload for k in ("dimacs", "clauses", "gates", "action_matrices", "type")):
            solve_target = {
                k: v
                for k, v in payload.items()
                if k
                not in (
                    "session_id",
                    "kind",
                    "rank_budget",
                    "max_exact_qubits",
                    "patch_widths",
                    "seed",
                    "idempotency_key",
                )
            }
        else:
            raise VLRouterError(
                "workbench_solve requires 'target'/'handle_id'/'path', 'dimacs', 'clauses', 'gates', or 'spec'."
            )

        with self._workbench_lock:
            sess = self._get_workbench_session(payload.get("session_id"))
            return workbench_solve_in_session(
                sess,
                solve_target,
                kind=kind,
                rank_budget=rank_budget,
                max_exact_qubits=max_exact_qubits,
                patch_widths=patch_widths,
                seed=seed,
                probe_centers=probe_centers,
                idempotency_key=idem_key,
            )

    def workbench_bqp(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("workbench_bqp requires a JSON object.")
        bqp_payload = dict(payload)
        bqp_payload["kind"] = "bqp"
        if not any(
            k in bqp_payload and bqp_payload[k] is not None
            for k in ("target", "handle_id", "handle", "path", "gates")
        ):
            raise VLRouterError("workbench_bqp requires 'n_qubits' + 'gates' or a mounted circuit handle/path.")
        return self.workbench_solve(bqp_payload)

    # --- Stage 17: Internet-as-Dataset Virtual Intelligence (`POST /v1/vi/internet`) ---

    def vi_internet(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run bounded-RAM SSRF-pinned Internet-VI observation/training/query returning verified `vl.internet-vi.v1`."""
        return self.router.execute_internet_vi(payload)

    # --- Stage 18: NAT-Proof Outbound-Only WAN Inversion Relay (`/v1/relay/*`) ---

    def _get_wan_relay(self) -> Any:
        with self._wan_relay_lock:
            if self._wan_relay is None:
                _ensure_workspace_root()
                from adapters.fab16m_mesh.wan_relay import InMemoryInversionRelay

                self._wan_relay = InMemoryInversionRelay()
            return self._wan_relay

    def relay_publish(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("relay_publish requires a JSON object.")
        token = payload.get("token")
        if type(token) is not str or not token.strip():
            raise VLRouterError("relay_publish requires a non-empty string 'token'.")
        channel = payload.get("channel", "default")
        now_unix = payload.get("now_unix")
        if now_unix is not None and (isinstance(now_unix, bool) or not isinstance(now_unix, int)):
            raise VLRouterError("relay_publish 'now_unix' must be an integer.")
        return self._get_wan_relay().publish(token, channel=channel, now_unix=now_unix)

    def relay_poll(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("relay_poll requires a JSON object.")
        worker_id = payload.get("worker_id")
        if type(worker_id) is not str or not worker_id.strip():
            raise VLRouterError("relay_poll requires a non-empty string 'worker_id'.")
        channel = payload.get("channel", "default")
        max_items = payload.get("max_items", 1)
        now_unix = payload.get("now_unix")
        if now_unix is not None and (isinstance(now_unix, bool) or not isinstance(now_unix, int)):
            raise VLRouterError("relay_poll 'now_unix' must be an integer.")
        return self._get_wan_relay().poll(worker_id, channel=channel, max_items=max_items, now_unix=now_unix)

    def relay_submit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("relay_submit requires a JSON object.")
        token = payload.get("token")
        if type(token) is not str or not token.strip():
            raise VLRouterError("relay_submit requires a non-empty string 'token'.")
        channel = payload.get("channel", "default")
        now_unix = payload.get("now_unix")
        if now_unix is not None and (isinstance(now_unix, bool) or not isinstance(now_unix, int)):
            raise VLRouterError("relay_submit 'now_unix' must be an integer.")
        return self._get_wan_relay().submit(token, channel=channel, now_unix=now_unix)

    def relay_collect(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if payload is not None and not isinstance(payload, Mapping):
            raise VLRouterError("relay_collect body must be a JSON object.")
        req = payload or {}
        channel = req.get("channel", "default")
        slice_id = req.get("slice_id")
        max_items = req.get("max_items", 32)
        now_unix = req.get("now_unix")
        if now_unix is not None and (isinstance(now_unix, bool) or not isinstance(now_unix, int)):
            raise VLRouterError("relay_collect 'now_unix' must be an integer.")
        return self._get_wan_relay().collect(
            channel=channel,
            slice_id=slice_id,
            max_items=max_items,
            now_unix=now_unix,
        )

    def relay_status(self, channel: str | None = None) -> dict[str, Any]:
        return self._get_wan_relay().status(channel=channel)

    @property
    def chat_plane(self) -> Any:
        with self._chat_lock:
            if self._chat_plane is None:
                from vl.chat import ConversationalPlane

                self._chat_plane = ConversationalPlane(
                    self,
                    self.data_dir / "chat",
                    plugins=self._chat_plugins,
                )
            return self._chat_plane

    def set_bootstrap_manifest(self, manifest: Mapping[str, Any]) -> None:
        self._bootstrap_manifest = dict(manifest)

    def bootstrap_status(self) -> dict[str, Any]:
        return {
            "bootstrapped": self._bootstrap_manifest is not None,
            "chat_turns_total": self.chat_plane.ledger.total_turns(),
            "hooks": self.chat_plane.plugins.summary(),
            "manifest": dict(self._bootstrap_manifest) if self._bootstrap_manifest is not None else None,
            "mesh": self.mesh_status(),
            "runtime": self.status(),
        }

    def chat(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise VLRouterError("chat request must be a JSON object.")
        prompt = payload.get("prompt")
        if prompt is None:
            prompt = payload.get("message")
        if type(prompt) is not str or not prompt.strip():
            raise VLRouterError("chat requires a non-empty string 'prompt' (or 'message').")
        session_id = str(payload.get("session_id", "default"))
        return self.chat_plane.handle_turn(prompt, session_id=session_id)

    def chat_history(self, *, session_id: str = "default", limit: int = 20) -> dict[str, Any]:
        return self.chat_plane.history(session_id=session_id, limit=limit)


# ============================================================================
# Local Threaded HTTP JSON Server & Client
# ============================================================================

class VLDaemonHTTPServer:
    """Threaded local HTTP/HTTPS JSON server exposing `VLDaemonRuntime` (loopback-only unless `auth_token` is set)."""

    def __init__(
        self,
        runtime: VLDaemonRuntime,
        *,
        host: str = "127.0.0.1",
        port: int = 7331,
        auth_token: str | None = None,
        ssl_certfile: str | Path | None = None,
        ssl_keyfile: str | Path | None = None,
        ssl_cafile: str | Path | None = None,
        require_client_cert: bool = False,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        if type(host) is not str:
            raise ValueError("host must be a string.")
        self.runtime = runtime
        self.host = host.strip()
        self.port = port
        self.auth_token: str | None = _validate_auth_token(auth_token)
        self._ssl_context: ssl.SSLContext | None
        if ssl_context is not None:
            self._ssl_context = ssl_context
        elif ssl_certfile is not None:
            self._ssl_context = build_server_ssl_context(
                ssl_certfile,
                ssl_keyfile,
                cafile=ssl_cafile,
                require_client_cert=require_client_cert,
            )
        else:
            if ssl_keyfile is not None or require_client_cert:
                raise ValueError("ssl_keyfile / require_client_cert requires ssl_certfile or ssl_context.")
            self._ssl_context = None
        self._validate_bind_policy()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _validate_bind_policy(self) -> None:
        token = _validate_auth_token(self.auth_token)
        if not _is_loopback_host(self.host) and token is None:
            raise AuthorityRefusedError(
                f"Refusing to bind VLDaemonHTTPServer on non-loopback host {self.host!r} without auth_token. "
                "Configure auth_token (--auth-token / VL_DAEMON_TOKEN) or bind to a loopback host "
                "(127.0.0.1, localhost, ::1)."
            )

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        rt = self.runtime
        expected_token = self.auth_token

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # Keep stdout/stderr clean during daemon & MCP operation

            def _send_json(
                self,
                status_code: int,
                payload: Mapping[str, Any],
                *,
                extra_headers: Mapping[str, str] | None = None,
            ) -> None:
                raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                if extra_headers is not None:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(raw)))
                if status_code == 401:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
                if status_code == 401:
                    # RFC 9112 §9.6 graceful tear-down: half-close write side and discard
                    # small unread POST bytes so Windows Winsock delivers 401 without TCP RST.
                    self.close_connection = True
                    try:
                        self.connection.shutdown(socket.SHUT_WR)
                        if self.command in ("POST", "PUT", "PATCH"):
                            self.connection.settimeout(0.05)
                            self.connection.recv(4096)
                    except OSError:
                        pass

            def _check_auth(self) -> bool:
                if expected_token is None:
                    return True
                auth_hdrs = self.headers.get_all("Authorization")
                if not auth_hdrs or len(auth_hdrs) != 1:
                    self._send_json(
                        401,
                        {"error": "Missing or duplicate Authorization: Bearer token."},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return False
                auth_hdr = auth_hdrs[0]
                if not isinstance(auth_hdr, str) or not auth_hdr.startswith("Bearer "):
                    self._send_json(
                        401,
                        {"error": "Missing or malformed Authorization: Bearer token."},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return False
                supplied = auth_hdr[len("Bearer "):]
                if not hmac.compare_digest(supplied.encode(), expected_token.encode()):
                    self._send_json(
                        401,
                        {"error": "Invalid Authorization: Bearer token."},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return False
                return True

            def _read_json_body(self) -> dict[str, Any]:
                if self.headers.get("Transfer-Encoding"):
                    raise VLRouterError("Transfer-Encoding is not supported; supply exact Content-Length.")
                cl_raw = self.headers.get("Content-Length")
                if cl_raw is None:
                    cl = 0
                else:
                    cl_str = cl_raw.strip()
                    if _ASCII_UINT_RE.fullmatch(cl_str) is None:
                        raise VLRouterError(f"Malformed Content-Length header {cl_raw!r}.")
                    cl = int(cl_str, 10)
                if cl > MAX_HTTP_BODY_BYTES:
                    raise VLRouterError(f"Request body {cl} bytes exceeds limit {MAX_HTTP_BODY_BYTES}.")
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                if cl > 0 and len(raw) != cl:
                    raise VLRouterError(f"Truncated request body: expected {cl} bytes, got {len(raw)}.")
                doc = parse_strict_json(raw)
                if not isinstance(doc, dict):
                    raise VLRouterError("HTTP JSON request body must be an object.")
                return doc

            def _send_bytes(
                self,
                status_code: int,
                raw: bytes,
                content_type: str,
                *,
                extra_headers: Mapping[str, str] | None = None,
            ) -> None:
                self.send_response(status_code)
                self.send_header("Content-Type", content_type)
                self.send_header("X-Content-Type-Options", "nosniff")
                if extra_headers is not None:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

            def do_GET(self) -> None:
                try:
                    path = self.path.split("?", 1)[0]
                    # Public static UI/WASM bundle allowlist (zero daemon state/secrets;
                    # required so browser navigation `/web/workbench.html#token=...` loads
                    # static HTML/MJS/WASM before attaching Authorization: Bearer to `/v1/*` APIs).
                    _public_web_paths = (
                        "/favicon.ico",
                        "/web",
                        "/web/",
                        "/web/index.html",
                        "/web/vl_browser_runtime.mjs",
                        "/web/mesh_node.html",
                        "/web/vl_worker_node.mjs",
                        "/web/workbench.html",
                        "/web/vl_workbench.mjs",
                        "/web/vl_wasm.wasm",
                    )
                    if path not in _public_web_paths and not self._check_auth():
                        return
                    if path == "/favicon.ico":
                        self._send_bytes(204, b"", "image/x-icon")
                    elif path in ("/health", "/status", "/v1/status"):
                        self._send_json(200, rt.status())
                    elif path in ("/web", "/web/", "/web/index.html"):
                        html_p = WORKSPACE_ROOT / "web" / "index.html"
                        if not html_p.is_file():
                            self._send_json(404, {"error": "Browser runtime index.html not found."})
                        else:
                            self._send_bytes(
                                200,
                                html_p.read_bytes(),
                                "text/html; charset=utf-8",
                                extra_headers={
                                    "Content-Security-Policy": (
                                        "default-src 'self' 'unsafe-inline'; "
                                        "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'"
                                    )
                                },
                            )
                    elif path == "/web/vl_browser_runtime.mjs":
                        js_p = WORKSPACE_ROOT / "web" / "vl_browser_runtime.mjs"
                        if not js_p.is_file():
                            self._send_json(404, {"error": "vl_browser_runtime.mjs not found."})
                        else:
                            self._send_bytes(200, js_p.read_bytes(), "application/javascript; charset=utf-8")
                    elif path == "/web/mesh_node.html":
                        html_p = WORKSPACE_ROOT / "web" / "mesh_node.html"
                        if not html_p.is_file():
                            self._send_json(404, {"error": "mesh_node.html not found."})
                        else:
                            self._send_bytes(
                                200,
                                html_p.read_bytes(),
                                "text/html; charset=utf-8",
                                extra_headers={
                                    "Content-Security-Policy": (
                                        "default-src 'self' 'unsafe-inline'; "
                                        "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'"
                                    )
                                },
                            )
                    elif path == "/web/vl_worker_node.mjs":
                        js_p = WORKSPACE_ROOT / "web" / "vl_worker_node.mjs"
                        if not js_p.is_file():
                            self._send_json(404, {"error": "vl_worker_node.mjs not found."})
                        else:
                            self._send_bytes(200, js_p.read_bytes(), "application/javascript; charset=utf-8")
                    elif path == "/web/workbench.html":
                        html_p = WORKSPACE_ROOT / "web" / "workbench.html"
                        if not html_p.is_file():
                            self._send_json(404, {"error": "workbench.html not found."})
                        else:
                            self._send_bytes(
                                200,
                                html_p.read_bytes(),
                                "text/html; charset=utf-8",
                                extra_headers={
                                    "Content-Security-Policy": (
                                        "default-src 'self'; "
                                        "script-src 'self' 'wasm-unsafe-eval'; "
                                        "style-src 'self' 'unsafe-inline'; "
                                        "connect-src 'self'; "
                                        "object-src 'none'; "
                                        "base-uri 'none'; "
                                        "frame-ancestors 'none'"
                                    )
                                },
                            )
                    elif path == "/web/vl_workbench.mjs":
                        js_p = WORKSPACE_ROOT / "web" / "vl_workbench.mjs"
                        if not js_p.is_file():
                            self._send_json(404, {"error": "vl_workbench.mjs not found."})
                        else:
                            self._send_bytes(200, js_p.read_bytes(), "application/javascript; charset=utf-8")
                    elif path == "/web/vl_wasm.wasm":
                        wasm_p = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
                        if not wasm_p.is_file():
                            wasm_p = WORKSPACE_ROOT / "web" / "vl_wasm.wasm"
                        if not wasm_p.is_file():
                            self._send_json(404, {"error": "vl_wasm.wasm not built."})
                        else:
                            self._send_bytes(200, wasm_p.read_bytes(), "application/wasm")
                    elif path == "/v1/memory/grounds":
                        self._send_json(200, rt.list_grounds())
                    elif path == "/v1/vi/agents":
                        self._send_json(200, rt.list_vi_agents())
                    elif path.startswith("/v1/pages/"):
                        dg = path[len("/v1/pages/"):]
                        self._send_json(200, rt.get_page_b64(dg))
                    elif path.startswith("/v1/vi/claims/"):
                        topic = urllib.parse.unquote(path[len("/v1/vi/claims/"):])
                        self._send_json(200, rt.get_vi_topic_claims(topic))
                    elif path == "/v1/ext/spaces":
                        self._send_json(200, rt.list_external_spaces())
                    elif path == "/v1/ext/window":
                        qs = urllib.parse.parse_qs(
                            self.path.split("?", 1)[1] if "?" in self.path else ""
                        )
                        sid = str((qs.get("space_id") or [""])[0])
                        off = int((qs.get("offset") or ["0"])[0])
                        ln = int((qs.get("length") or ["0"])[0])
                        self._send_json(200, rt.read_external_window(sid, off, ln))
                    elif path == "/v1/fleet/status":
                        self._send_json(200, rt.fleet_status())
                    elif path == "/v1/mesh/status":
                        self._send_json(200, rt.mesh_status())
                    elif path == "/v1/relay/status":
                        qs = urllib.parse.parse_qs(
                            self.path.split("?", 1)[1] if "?" in self.path else ""
                        )
                        ch = (qs.get("channel") or [None])[0]
                        self._send_json(200, rt.relay_status(channel=ch))
                    elif path == "/v1/sessions/status":
                        qs = urllib.parse.parse_qs(
                            self.path.split("?", 1)[1] if "?" in self.path else ""
                        )
                        sid = (qs.get("session_id") or [None])[0]
                        self._send_json(200, rt.session_status(session_id=sid))
                    elif path == "/v1/bootstrap/status":
                        self._send_json(200, rt.bootstrap_status())
                    elif path == "/v1/pslm/schema":
                        self._send_json(200, rt.pslm_schema())
                    elif path == "/v1/pslm/bench":
                        self._send_json(200, rt.pslm_bench())
                    elif path == "/v1/chat/history":
                        qs = urllib.parse.parse_qs(
                            self.path.split("?", 1)[1] if "?" in self.path else ""
                        )
                        sid = str((qs.get("session_id") or ["default"])[0])
                        lim = int((qs.get("limit") or ["20"])[0])
                        self._send_json(200, rt.chat_history(session_id=sid, limit=lim))
                    else:
                        self._send_json(404, {"error": f"Unknown GET route {path!r}"})
                except (AuthorityRefusedError, EpistemicAdmissionError) as exc:
                    self._send_json(403, {"error": str(exc)})
                except (VLRouterError, CanonicalError, CapsuleError, ExternalBusError, ValueError, KeyError) as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:  # noqa: BLE001  # pragma: no cover
                    self._send_json(500, {"error": str(exc)})

            def do_POST(self) -> None:
                try:
                    if not self._check_auth():
                        return
                    path = self.path.split("?", 1)[0]
                    body = self._read_json_body()
                    if path == "/v1/route":
                        self._send_json(200, rt.route_task(body))
                    elif path == "/v1/pages":
                        self._send_json(200, rt.put_page_b64(str(body["data_b64"])))
                    elif path == "/v1/vi/register":
                        self._send_json(200, rt.register_vi_agent(body))
                    elif path == "/v1/vi/publish":
                        self._send_json(200, rt.publish_vi_claim(body))
                    elif path == "/v1/vi/consensus":
                        self._send_json(200, rt.audit_vi_consensus(body))
                    elif path == "/v1/vi/infer":
                        self._send_json(200, rt.run_vi_inference(body))
                    elif path == "/v1/vi/internet":
                        self._send_json(200, rt.vi_internet(body))
                    elif path == "/v1/observe":
                        self._send_json(200, rt.observe_raw(body))
                    elif path == "/v1/inspect-model":
                        self._send_json(200, rt.inspect_model(body))
                    elif path == "/v1/procedural/synthesize":
                        self._send_json(200, rt.synthesize_procedural(body))
                    elif path == "/v1/navigate/raw":
                        self._send_json(200, rt.navigate_raw(body))
                    elif path == "/v1/ext/mount":
                        self._send_json(200, rt.mount_external_space(body))
                    elif path == "/v1/path/execute":
                        self._send_json(200, rt.execute_path_compute(body))
                    elif path == "/v1/capsule/navigate":
                        self._send_json(200, rt.navigate_capsule(body))
                    elif path == "/v1/stream/scan":
                        self._send_json(200, rt.scan_stream(body))
                    elif path == "/v1/audit":
                        self._send_json(200, rt.audit_bundle(body))
                    elif path == "/v1/fleet/tasks":
                        self._send_json(200, rt.fleet_submit_task(body))
                    elif path == "/v1/fleet/tick":
                        self._send_json(200, rt.fleet_tick(body))
                    elif path == "/v1/mesh/register":
                        self._send_json(200, rt.mesh_register(body))
                    elif path == "/v1/mesh/enqueue":
                        self._send_json(200, rt.mesh_enqueue(body))
                    elif path == "/v1/mesh/claim":
                        self._send_json(200, rt.mesh_claim(body))
                    elif path == "/v1/mesh/submit":
                        self._send_json(200, rt.mesh_submit(body))
                    elif path == "/v1/relay/publish":
                        self._send_json(200, rt.relay_publish(body))
                    elif path == "/v1/relay/poll":
                        self._send_json(200, rt.relay_poll(body))
                    elif path == "/v1/relay/submit":
                        self._send_json(200, rt.relay_submit(body))
                    elif path == "/v1/relay/collect":
                        self._send_json(200, rt.relay_collect(body))
                    elif path == "/v1/vllang/run":
                        self._send_json(200, rt.run_vllang(body))
                    elif path == "/v1/pslm/exec":
                        self._send_json(200, rt.pslm_exec(body))
                    elif path == "/v1/pslm/forage":
                        self._send_json(200, rt.pslm_forage(body))
                    elif path == "/v1/pslm/query":
                        self._send_json(200, rt.pslm_query(body))
                    elif path == "/v1/sessions/checkpoint":
                        self._send_json(200, rt.session_checkpoint(body))
                    elif path == "/v1/workbench/mount":
                        self._send_json(200, rt.workbench_mount(body))
                    elif path == "/v1/workbench/solve":
                        self._send_json(200, rt.workbench_solve(body))
                    elif path == "/v1/workbench/bqp":
                        self._send_json(200, rt.workbench_bqp(body))
                    elif path == "/v1/chat":
                        self._send_json(200, rt.chat(body))
                    else:
                        self._send_json(404, {"error": f"Unknown POST route {path!r}"})
                except MeshVerificationError as exc:
                    self._send_json(422, exc.detail)
                except (AuthorityRefusedError, EpistemicAdmissionError) as exc:
                    self._send_json(403, {"error": str(exc)})
                except (VLRouterError, CanonicalError, CapsuleError, ExternalBusError, ValueError, KeyError) as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:  # noqa: BLE001  # pragma: no cover
                    self._send_json(500, {"error": str(exc)})

        return _Handler

    @property
    def bound_port(self) -> int:
        if self._httpd is None:
            return self.port
        return int(self._httpd.server_address[1])

    @property
    def tls_enabled(self) -> bool:
        return self._ssl_context is not None

    @property
    def base_url(self) -> str:
        scheme = "https" if self._ssl_context is not None else "http"
        host_fmt = f"[{self.host}]" if ":" in self.host else self.host
        return f"{scheme}://{host_fmt}:{self.bound_port}"

    def bind(self) -> str:
        self._validate_bind_policy()
        if self._httpd is None:
            base_cls = _IPv6ThreadingHTTPServer if ":" in self.host else ThreadingHTTPServer
            ssl_ctx = self._ssl_context

            class _QuietTLSServer(base_cls):  # type: ignore[valid-type,misc]
                def process_request_thread(self, request: Any, client_address: Any) -> None:
                    if ssl_ctx is not None:
                        sock_to_close: Any = request
                        try:
                            tls_sock = ssl_ctx.wrap_socket(
                                request, server_side=True, do_handshake_on_connect=False
                            )
                            sock_to_close = tls_sock
                            tls_sock.do_handshake()
                            request = tls_sock
                        except (ssl.SSLError, OSError):
                            try:
                                sock_to_close.shutdown(socket.SHUT_WR)
                                sock_to_close.settimeout(0.05)
                                drained = 0
                                while drained < 16384:
                                    chunk = socket.socket.recv(sock_to_close, 4096)
                                    if not chunk:
                                        break
                                    drained += len(chunk)
                            except OSError:
                                pass
                            self.shutdown_request(sock_to_close)
                            return
                    super().process_request_thread(request, client_address)

                def handle_error(self, request: Any, client_address: Any) -> None:
                    exc = sys.exc_info()[1]
                    if isinstance(exc, (ssl.SSLError, ConnectionResetError, BrokenPipeError)):
                        return
                    super().handle_error(request, client_address)

            self._httpd = _QuietTLSServer((self.host, self.port), self._build_handler())
        return self.base_url

    def start_background(self) -> str:
        if self._thread is not None and self._thread.is_alive():
            return self.base_url
        self.bind()
        assert self._httpd is not None
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def serve_forever(self) -> None:
        self.bind()
        httpd = self._httpd
        assert httpd is not None
        try:
            httpd.serve_forever()
        finally:
            httpd.server_close()
            if self._httpd is httpd:
                self._httpd = None

    def stop(self) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            if self._thread is not None and self._thread.is_alive():
                httpd.shutdown()
            httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


class VLDaemonClient:
    """Zero-dependency IP-pinned HTTP/HTTPS client for talking to a running `VL-Daemon`."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 60.0,
        auth_token: str | None = None,
        ca_file: str | Path | None = None,
        ssl_context: ssl.SSLContext | None = None,
        client_certfile: str | Path | None = None,
        client_keyfile: str | Path | None = None,
        allowed_hosts: Sequence[str] | None = None,
        resolver: Callable[..., list[Any]] | None = None,
        allow_private_dns_ips: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.auth_token: str | None = _validate_auth_token(auth_token)
        self.ca_file = ca_file
        self.ssl_context = ssl_context
        self.client_certfile = client_certfile
        self.client_keyfile = client_keyfile
        self.resolver = resolver
        self.allow_private_dns_ips = bool(allow_private_dns_ips)
        if allowed_hosts is not None:
            self._allowed_hosts = tuple(allowed_hosts)
        else:
            parsed = urllib.parse.urlparse(self.base_url)
            host = (parsed.hostname or "").strip().lower().strip("[]")
            self._allowed_hosts = (host,) if host else DEFAULT_ALLOWED_HOSTS

    def _req(self, method: str, path: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode()
        headers = {"User-Agent": "VLDaemonClient/0.2"}
        if self.auth_token is not None:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        if data is not None:
            headers["Content-Type"] = "application/json"
        try:
            resp = pinned_http_request(
                f"{self.base_url}{path}",
                method=method,
                headers=headers,
                body=data,
                allowed_hosts=self._allowed_hosts,
                timeout_seconds=self.timeout_seconds,
                refuse_redirects=True,
                ca_file=self.ca_file,
                ssl_context=self.ssl_context,
                client_certfile=self.client_certfile,
                client_keyfile=self.client_keyfile,
                resolver=self.resolver,
                allow_private_dns_ips=self.allow_private_dns_ips,
            )
        except AuthorityRefusedError:
            raise
        except ssl.SSLError as exc:
            raise AuthorityRefusedError(f"TLS verification failed for {self.base_url}: {exc}") from exc
        except (http.client.HTTPException, OSError) as exc:
            raise VLRouterError(f"Daemon transport error for {self.base_url}{path}: {exc}") from exc

        if 200 <= resp.status < 300:
            return json.loads(resp.body.decode("utf-8"))
        raw_err = resp.body.decode("utf-8", errors="replace")
        try:
            parsed_err = json.loads(raw_err)
            msg = parsed_err.get("error", raw_err) if isinstance(parsed_err, dict) else raw_err
        except (json.JSONDecodeError, TypeError, ValueError):
            msg = raw_err
        if resp.status == 401:
            raise AuthorityRefusedError(f"HTTP 401: {msg}")
        if resp.status == 403:
            raise AuthorityRefusedError(str(msg))
        raise VLRouterError(f"HTTP {resp.status}: {msg}")

    def status(self) -> dict[str, Any]:
        return self._req("GET", "/v1/status")

    def route_task(self, request: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/route", request)

    def list_grounds(self) -> dict[str, Any]:
        return self._req("GET", "/v1/memory/grounds")

    def put_page_b64(self, data_b64: str) -> dict[str, Any]:
        return self._req("POST", "/v1/pages", {"data_b64": data_b64})

    def get_page_b64(self, page_digest: str) -> dict[str, Any]:
        return self._req("GET", f"/v1/pages/{page_digest}")

    def register_vi_agent(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/vi/register", payload)

    def publish_vi_claim(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/vi/publish", payload)

    def audit_vi_consensus(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/vi/consensus", payload)

    def list_vi_agents(self) -> dict[str, Any]:
        return self._req("GET", "/v1/vi/agents")

    def get_vi_topic_claims(self, topic: str) -> dict[str, Any]:
        return self._req("GET", f"/v1/vi/claims/{urllib.parse.quote(topic, safe='')}")

    def run_vi_inference(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/vi/infer", payload)

    def observe_raw(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/observe", payload)

    def inspect_model(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/inspect-model", payload)

    def synthesize_procedural(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/procedural/synthesize", payload)

    def navigate_raw(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/navigate/raw", payload)

    def list_external_spaces(self) -> dict[str, Any]:
        return self._req("GET", "/v1/ext/spaces")

    def read_external_window(self, space_id: str, offset: int, length: int) -> dict[str, Any]:
        q = urllib.parse.urlencode({"length": length, "offset": offset, "space_id": space_id})
        return self._req("GET", f"/v1/ext/window?{q}")

    def mount_external_space(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/ext/mount", payload)

    def execute_path_compute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/path/execute", payload)

    def navigate_capsule(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/capsule/navigate", payload)

    def scan_stream(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/stream/scan", payload)

    def audit_bundle(self, bundle: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/audit", bundle)

    def fleet_status(self) -> dict[str, Any]:
        return self._req("GET", "/v1/fleet/status")

    def fleet_submit_task(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/fleet/tasks", payload)

    def fleet_tick(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._req("POST", "/v1/fleet/tick", {} if payload is None else payload)

    def mesh_register(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/mesh/register", payload)

    def mesh_enqueue(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/mesh/enqueue", payload)

    def mesh_claim(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/mesh/claim", payload)

    def mesh_submit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/mesh/submit", payload)

    def mesh_status(self) -> dict[str, Any]:
        return self._req("GET", "/v1/mesh/status")

    def relay_publish(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/relay/publish", payload)

    def relay_poll(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/relay/poll", payload)

    def relay_submit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/relay/submit", payload)

    def relay_collect(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._req("POST", "/v1/relay/collect", {} if payload is None else payload)

    def relay_status(self, *, channel: str | None = None) -> dict[str, Any]:
        if channel is not None:
            q = urllib.parse.urlencode({"channel": channel})
            return self._req("GET", f"/v1/relay/status?{q}")
        return self._req("GET", "/v1/relay/status")

    def vllang_run(
        self,
        source: str,
        *,
        options: Mapping[str, Any] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"source": source}
        if options is not None:
            payload["options"] = dict(options)
        if session_id is not None:
            payload["session_id"] = session_id
        return self._req("POST", "/v1/vllang/run", payload)

    def run_vllang(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/vllang/run", payload)

    def pslm_schema(self) -> dict[str, Any]:
        return self._req("GET", "/v1/pslm/schema")

    def pslm_bench(self) -> dict[str, Any]:
        return self._req("GET", "/v1/pslm/bench")

    def pslm_exec(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/pslm/exec", payload)

    def pslm_forage(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/pslm/forage", payload)

    def pslm_query(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/pslm/query", payload)

    def session_status(self, *, session_id: str | None = None) -> dict[str, Any]:
        if session_id is not None:
            q = urllib.parse.urlencode({"session_id": session_id})
            return self._req("GET", f"/v1/sessions/status?{q}")
        return self._req("GET", "/v1/sessions/status")

    def session_checkpoint(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._req("POST", "/v1/sessions/checkpoint", {} if payload is None else payload)

    def workbench_mount(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/workbench/mount", payload)

    def workbench_solve(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/workbench/solve", payload)

    def workbench_bqp(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/workbench/bqp", payload)

    def vi_internet(
        self,
        payload: Mapping[str, Any] | None = None,
        *,
        urls: Sequence[str] | None = None,
        offline_documents: Mapping[str, str] | None = None,
        query: str | None = None,
        queries: Sequence[str] | None = None,
        eval_queries: Sequence[Sequence[str]] | None = None,
        train: bool | None = None,
        revalidate: bool | None = None,
        max_local_bytes: int | None = None,
        max_bytes_per_url: int | None = None,
        allowed_hosts: Sequence[str] | None = None,
        allow_loopback: bool | None = None,
        top_k: int | None = None,
        vi_session_id: str | None = None,
        force_byte_fallback: bool | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = dict(payload) if payload is not None else {}
        if urls is not None:
            body["urls"] = list(urls)
        if offline_documents is not None:
            body["offline_documents"] = dict(offline_documents)
        if query is not None:
            body["query"] = query
        if queries is not None:
            body["queries"] = list(queries)
        if eval_queries is not None:
            body["eval_queries"] = [list(pair) for pair in eval_queries]
        if train is not None:
            body["train"] = train
        if revalidate is not None:
            body["revalidate"] = revalidate
        if max_local_bytes is not None:
            body["max_local_bytes"] = max_local_bytes
        if max_bytes_per_url is not None:
            body["max_bytes_per_url"] = max_bytes_per_url
        if allowed_hosts is not None:
            body["allowed_hosts"] = list(allowed_hosts)
        if allow_loopback is not None:
            body["allow_loopback"] = allow_loopback
        if top_k is not None:
            body["top_k"] = top_k
        if vi_session_id is not None:
            body["vi_session_id"] = vi_session_id
        if force_byte_fallback is not None:
            body["force_byte_fallback"] = force_byte_fallback
        if seed is not None:
            body["seed"] = seed
        return self._req("POST", "/v1/vi/internet", body)

    def bootstrap_status(self) -> dict[str, Any]:
        return self._req("GET", "/v1/bootstrap/status")

    def chat(self, prompt: str, *, session_id: str = "default") -> dict[str, Any]:
        return self._req("POST", "/v1/chat", {"prompt": prompt, "session_id": session_id})

    def chat_history(self, *, session_id: str = "default", limit: int = 20) -> dict[str, Any]:
        q = urllib.parse.urlencode({"limit": limit, "session_id": session_id})
        return self._req("GET", f"/v1/chat/history?{q}")
