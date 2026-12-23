r"""Unified Intermediate Representation (`VL-IR`) & Automatic Self-Routing Engine (`vl.ir`).

Governing routing equation:
$$\mathcal{R}_{\text{IR}}(Q) = \arg\min_{r \in \operatorname{Pareto}(\mathcal{A}(Q),\, B)} \mathbf{C}(r)
\quad \text{subject to } \operatorname{Hypervisor}(r) = \texttt{ALLOW},$$
where $\mathcal{A}(Q)$ automatically probes incoming streams, programs, sequences, clauses, and tensors:
1. Checks `PersistentStructuralMemory` for previously certified Grounds across sessions ($\mathbf{C}_{k+1} \prec \mathbf{C}_k$).
2. Lifts admissible algebraic pockets (6-rung laws, Rule 90 Frobenius, $O(N)$ Rho-Orbit Atlas,
   Four-Russians $\mathbb{F}_2$ programs, RV32IM basic blocks, $\mathrm{SL}(2,\mathbb{F}_p)$ symplectic rays,
   A17 2-SAT obstruction routing, Hankel predictive laws).
3. Refuses uncertified/chaotic/mixed-ring pockets honestly (unwrapped prefixes $\to$ `FITTED` refusal,
   Putnam Guard on Rule 30/110 $\to$ bounded step fallback, mixed-ring RV32 / `add_const` $\to$ exact fallback).
4. Routes irreducible numeric/program work to native Rust `vl-core`, RTX CUDA `vl_cuda`, or import-free `vl_wasm.wasm`.
"""

from __future__ import annotations

from array import array
import base64
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any

from vl.accel import BRIDGE
from vl.authority import AuthorityRefusedError, EffectLedger, PageSpace, ReceiverHypervisor
from vl.canonical import domain_digest, sha256_hex
from vl.capsule import CapsuleError, KeyStateCapsule
from vl.causal_kernel import (
    RhoOrbitAtlas,
    build_ckn_nonlinear_vm_map,
    causality_anf_profile,
    rule90_lucas_oracle_cell,
    rule90_navigate,
)
from vl.data_ground import DataGroundRefused, admit_byte_window
from vl.external_bus import (
    ActivePathComputeFabric,
    ExternalBusError,
    ExternalMemoryBus,
)
from vl.ground import NavigationCostVector, StructuralMemory
from vl.law import (
    CertifiedLaw,
    certify_sequence_law,
    find_coordinate_int,
    find_coordinate_lcg,
)
from vl.store import DiskPageSpace, PersistentStructuralMemory
from vl.stream_vision import NativeStreamingVisionObserver, StreamVisionError
from vl.symplectic import SymplecticTransferGround, verify_symplectic_receipt
from vl.triad import EpistemicStatus

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
GF2_COLD_CROSSOVER_CYCLES: int = 160
MAX_CA_FALLBACK_CELL_STEPS: int = 2_000_000
MAX_GF2_FALLBACK_OPS: int = 5_000_000
MAX_VM_REG_BITS: int = 11
DEFAULT_MAX_CACHE_ENTRIES: int = 64
MAX_EXACT_QUBITS_CEILING: int | None = None  # Unwalled: attempt in motion without hardcoded 12q cap
MAX_INTERNET_VI_URLS: int = 16
MAX_INTERNET_VI_QUERIES: int = 16
MAX_INTERNET_VI_LOCAL_BYTES: int = 262_144
MAX_INTERNET_VI_BYTES_PER_URL: int = 131_072
MAX_INTERNET_VI_OFFLINE_DOC_BYTES: int = 262_144
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _require_strict_int(val: Any, label: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise VLRouterError(f"{label} must be an integer (not bool).")
    if lo is not None and val < lo:
        raise VLRouterError(f"{label} must be >= {lo}.")
    if hi is not None and val > hi:
        raise VLRouterError(f"{label} must be <= {hi}.")
    return val


def _validate_optional_hex64(val: Any, label: str) -> str | None:
    if val is None:
        return None
    if type(val) is not str or _HEX64_RE.fullmatch(val) is None:
        raise VLRouterError(f"{label} must be a 64-char lowercase hex SHA-256 digest.")
    return val


class VLRouterError(ValueError):
    """Raised on malformed VL-IR task specifications."""


def _ensure_workspace_on_path() -> None:
    ws = str(WORKSPACE_ROOT)
    if ws not in sys.path:
        sys.path.insert(0, ws)


def _sanitize_canonical(obj: Any) -> Any:
    """Recursively normalize dicts/tuples/scalars into canonical-JSON-safe Python primitives."""
    if obj is None or type(obj) is bool or type(obj) is int or type(obj) is str:
        return obj
    if type(obj) is float:
        if not math.isfinite(obj):
            return str(obj)
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_canonical(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_canonical(x) for x in obj]
    if hasattr(obj, "item") and callable(obj.item):
        return _sanitize_canonical(obj.item())
    return str(obj)


def _step_elementary_ca(bits: list[int], rule: int, steps: int) -> list[int]:
    n = len(bits)
    cur = list(bits)
    for _ in range(steps):
        nxt = [0] * n
        for i in range(n):
            pat = (cur[(i - 1) % n] << 2) | (cur[i] << 1) | cur[(i + 1) % n]
            nxt[i] = (rule >> pat) & 1
        cur = nxt
    return cur


@dataclass(frozen=True)
class VLTask:
    """Canonical JSON-serializable VL-IR request."""

    kind: str
    payload: Mapping[str, Any]
    task_id: str = ""
    cost_ceiling: NavigationCostVector | None = None

    def __post_init__(self) -> None:
        if type(self.kind) is not str or not self.kind.strip():
            raise VLRouterError("VLTask.kind must be a non-empty string.")
        if not isinstance(self.payload, Mapping):
            raise VLRouterError("VLTask.payload must be a JSON object/mapping.")
        norm_payload = dict(self.payload)
        object.__setattr__(self, "payload", norm_payload)
        if not self.task_id:
            tid = "vl-" + domain_digest("vl.ir-task.v1", {"kind": self.kind, "payload": norm_payload})[:16]
            object.__setattr__(self, "task_id", tid)

    @property
    def task_digest(self) -> str:
        return domain_digest("vl.ir-task.v1", {"kind": self.kind, "payload": self.payload, "task_id": self.task_id})

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VLTask:
        if not isinstance(data, Mapping):
            raise VLRouterError("VLTask dict must be a mapping.")
        kind = str(data.get("kind", "auto"))
        payload = data.get("payload")
        if payload is None:
            # Allow flat request dicts when `kind` is omitted or inline
            payload = {k: v for k, v in data.items() if k not in ("kind", "task_id", "cost_ceiling")}
        if not isinstance(payload, Mapping):
            raise VLRouterError("VLTask payload must be a mapping.")
        ceiling_raw = data.get("cost_ceiling")
        ceiling: NavigationCostVector | None = None
        if isinstance(ceiling_raw, Mapping):
            ceiling = NavigationCostVector(
                latency_ms=float(ceiling_raw.get("latency_ms", 60_000.0)),
                compute_ops=float(ceiling_raw.get("compute_ops", 1e9)),
                bytes_moved=float(ceiling_raw.get("bytes_moved", 1e9)),
                verification_ops=float(ceiling_raw.get("verification_ops", 1e7)),
                probe_count=float(ceiling_raw.get("probe_count", 1e6)),
                fallback_risk=float(ceiling_raw.get("fallback_risk", 1.0)),
            )
        return cls(
            kind=kind,
            payload=payload,
            task_id=str(data.get("task_id", "")),
            cost_ceiling=ceiling,
        )


@dataclass(frozen=True)
class VLRouteReceipt:
    """Content-addressed verifiable execution receipt emitted by `VLRouter`."""

    task_id: str
    task_digest: str
    requested_kind: str
    resolved_kind: str
    route_chosen: str
    backend_used: str
    lift_applied: bool
    cache_hit: bool
    epistemic_status: str
    hypervisor_decision: str
    ground_fingerprint: str | None
    cost_vector: dict[str, float]
    result: Any
    receipt_digest: str = ""

    def __post_init__(self) -> None:
        body = {
            "backend_used": self.backend_used,
            "cache_hit": self.cache_hit,
            "cost_vector": self.cost_vector,
            "epistemic_status": self.epistemic_status,
            "ground_fingerprint": self.ground_fingerprint,
            "hypervisor_decision": self.hypervisor_decision,
            "lift_applied": self.lift_applied,
            "requested_kind": self.requested_kind,
            "resolved_kind": self.resolved_kind,
            "result": self.result,
            "route_chosen": self.route_chosen,
            "schema": "vl.route-receipt.v1",
            "task_digest": self.task_digest,
            "task_id": self.task_id,
        }
        dg = domain_digest("vl.route-receipt.v1", body)
        object.__setattr__(self, "receipt_digest", dg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_used": self.backend_used,
            "cache_hit": self.cache_hit,
            "cost_vector": dict(self.cost_vector),
            "epistemic_status": self.epistemic_status,
            "ground_fingerprint": self.ground_fingerprint,
            "hypervisor_decision": self.hypervisor_decision,
            "lift_applied": self.lift_applied,
            "receipt_digest": self.receipt_digest,
            "requested_kind": self.requested_kind,
            "resolved_kind": self.resolved_kind,
            "result": self.result,
            "route_chosen": self.route_chosen,
            "schema": "vl.route-receipt.v1",
            "task_digest": self.task_digest,
            "task_id": self.task_id,
        }


class VLRouter:
    r"""Self-routing `VL-IR` analyzer & executor backed by durable `PageSpace`, `StructuralMemory`,
    `EffectLedger`, and `ReceiverHypervisor`.

    Automatically detects liftable pockets across incoming tasks, caches certified Grounds durably
    across sessions, and routes irreducible work to native Rust (`vl-core`), RTX CUDA (`vl_cuda`),
    or import-free WASM (`vl_wasm.wasm`).
    """

    def __init__(
        self,
        *,
        page_space: PageSpace | None = None,
        structural_memory: StructuralMemory | None = None,
        hypervisor: ReceiverHypervisor | None = None,
        effect_ledger: EffectLedger | None = None,
        external_bus: ExternalMemoryBus | None = None,
        path_fabric: ActivePathComputeFabric | None = None,
        max_cache_entries: int = DEFAULT_MAX_CACHE_ENTRIES,
        allow_internet_vi_loopback: bool = False,
        internet_vi_allowed_hosts: Sequence[str] | None = None,
    ) -> None:
        if type(allow_internet_vi_loopback) is not bool:
            raise VLRouterError("allow_internet_vi_loopback must be a strict bool.")
        self.allow_internet_vi_loopback: bool = allow_internet_vi_loopback
        if internet_vi_allowed_hosts is None:
            self.internet_vi_allowed_hosts: tuple[str, ...] | None = None
        else:
            if isinstance(internet_vi_allowed_hosts, (str, bytes)):
                raise VLRouterError("internet_vi_allowed_hosts must be a sequence of hostnames, not str.")
            norm_ih = tuple(
                h.strip().lower().strip("[]")
                for h in internet_vi_allowed_hosts
                if isinstance(h, str) and h.strip()
            )
            if not norm_ih:
                raise VLRouterError("internet_vi_allowed_hosts must contain at least one non-empty hostname.")
            self.internet_vi_allowed_hosts = norm_ih
        self.page_space: PageSpace = page_space if page_space is not None else PageSpace()
        self.memory: StructuralMemory = structural_memory if structural_memory is not None else StructuralMemory()
        self.hypervisor: ReceiverHypervisor = (
            hypervisor
            if hypervisor is not None
            else ReceiverHypervisor(
                cost_ceiling=NavigationCostVector(
                    latency_ms=60_000.0,
                    compute_ops=1e9,
                    bytes_moved=5e8,
                    verification_ops=1e7,
                    probe_count=1e6,
                    fallback_risk=1.0,
                )
            )
        )
        self.effect_ledger = effect_ledger
        self.external_bus: ExternalMemoryBus = (
            external_bus if external_bus is not None else ExternalMemoryBus(max_local_bytes=262_144)
        )
        self.path_fabric: ActivePathComputeFabric = (
            path_fabric if path_fabric is not None else ActivePathComputeFabric(self.external_bus)
        )
        self._cache_lock = threading.RLock()
        self._max_cache_entries = max(1, int(max_cache_entries))
        self._rho_cache: OrderedDict[str, RhoOrbitAtlas] = OrderedDict()
        self._gf2_mem_cache: OrderedDict[str, Any] = OrderedDict()
        self._qstar_navigator: Any | None = None

    def _get_qstar_navigator(self) -> Any:
        with self._cache_lock:
            if self._qstar_navigator is None:
                _ensure_workspace_on_path()
                from adapters.algosolve_bridge import QStarNavigator

                self._qstar_navigator = QStarNavigator()
            return self._qstar_navigator

    def _lru_get(self, cache: OrderedDict[str, Any], key: str) -> Any | None:
        with self._cache_lock:
            if key not in cache:
                return None
            cache.move_to_end(key)
            return cache[key]

    def _lru_put(self, cache: OrderedDict[str, Any], key: str, value: Any) -> None:
        with self._cache_lock:
            cache[key] = value
            cache.move_to_end(key)
            while len(cache) > self._max_cache_entries:
                cache.popitem(last=False)

    @staticmethod
    def _require_certified_allow(
        hv: ReceiverHypervisor,
        *,
        task: VLTask,
        ground_fingerprint: str,
        cost: NavigationCostVector,
        label: str,
    ) -> str:
        verdict = hv.evaluate(
            proposal_id=task.task_id,
            ground_fingerprint=ground_fingerprint,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
            cost=cost,
        )
        if verdict.decision != "ALLOW":
            raise AuthorityRefusedError(f"Hypervisor refused {label}: {verdict.reason}")
        return verdict.decision

    @staticmethod
    def _require_within_ceiling(hv: ReceiverHypervisor, cost: NavigationCostVector, label: str) -> None:
        if not cost.within_ceilings(hv.cost_ceiling):
            raise AuthorityRefusedError(f"Hypervisor refused {label}: Cost vector exceeds receiver budget ceiling")

    def _effective_hypervisor(self, task: VLTask) -> ReceiverHypervisor:
        if task.cost_ceiling is None:
            return self.hypervisor
        return ReceiverHypervisor(
            cost_ceiling=task.cost_ceiling,
            admitted_ground_fingerprints=self.hypervisor.admitted_grounds,
        )

    def _find_cached_ground(self, sig_key: str) -> tuple[str, dict[str, Any]] | None:
        if isinstance(self.memory, PersistentStructuralMemory):
            return self.memory.find_by_signature(sig_key)
        for rid, rec in self.memory._records.items():
            if rec.get("spec", {}).get("_signature_key") == sig_key:
                return rid, dict(rec)
        return None

    def _admit_ground(
        self,
        record_id: str,
        *,
        law_family: str,
        status: EpistemicStatus,
        spec: Mapping[str, Any],
        signature_key: str,
    ) -> str:
        spec_with_sig = dict(spec)
        if isinstance(self.memory, PersistentStructuralMemory):
            return self.memory.admit(
                record_id,
                law_family=law_family,
                status=status,
                spec=spec_with_sig,
                signature_key=signature_key,
            )
        spec_with_sig["_signature_key"] = signature_key
        return self.memory.admit(record_id, law_family=law_family, status=status, spec=spec_with_sig)

    def _record_hit(self, ops_saved: float) -> None:
        if isinstance(self.memory, PersistentStructuralMemory):
            self.memory.record_cache_hit(ops_saved=ops_saved)

    @staticmethod
    def infer_kind(payload: Mapping[str, Any]) -> str:
        """Inspect an untyped payload and infer its canonical VL-IR task kind."""
        if "samples" in payload:
            return "sequence_navigate"
        if "rule" in payload and ("initial_bits" in payload or "cells" in payload):
            return "ca_navigate"
        if "f_next" in payload or "vm_reg_bits" in payload:
            return "finite_map_navigate"
        if "ops" in payload and "size_bytes" in payload:
            return "gf2_program"
        if "rv32_words" in payload or "elf_hex" in payload:
            return "rv32_program"
        if "p" in payload and "pattern" in payload:
            return "symplectic_navigate"
        if ("clauses" in payload and "n_vars" in payload) or "dimacs" in payload:
            return "sat_solve"
        if "gates" in payload and "n_qubits" in payload:
            return "bqp_profile"
        if ("action_matrices" in payload and "observer_rows" in payload) or "qstar_payload" in payload:
            return "qstar_navigate"
        if "tensor_op" in payload:
            return "tensor_op"
        if "wasm_op" in payload:
            return "wasm_eval"
        if "capsule" in payload and "delta_steps" in payload:
            return "capsule_navigate"
        if "hops" in payload or "path_op" in payload:
            return "path_compute"
        if "stream_id" in payload or ("window_size" in payload and ("data_b64" in payload or "text" in payload or "space_id" in payload)):
            return "stream_vision"
        if "space_id" in payload and "offset" in payload and "length" in payload:
            return "external_window"
        if "data_hex" in payload or "utf8" in payload:
            return "data_ground"
        if "urls" in payload or "offline_documents" in payload:
            return "internet_vi"
        raise VLRouterError(
            "Unable to infer VL-IR kind from payload keys: "
            f"{sorted(payload.keys())}. Supply an explicit 'kind'."
        )

    def route(self, request: VLTask | Mapping[str, Any]) -> VLRouteReceipt:
        """Analyze, lift/route, verify, and emit a canonical `VLRouteReceipt`."""
        task = request if isinstance(request, VLTask) else VLTask.from_dict(request)
        resolved = self.infer_kind(task.payload) if task.kind == "auto" else task.kind
        hv = self._effective_hypervisor(task)

        dispatch = {
            "sequence_navigate": self._route_sequence,
            "ca_navigate": self._route_ca,
            "finite_map_navigate": self._route_finite_map,
            "gf2_program": self._route_gf2_program,
            "rv32_program": self._route_rv32_program,
            "symplectic_navigate": self._route_symplectic,
            "sat_solve": self._route_sat,
            "bqp_profile": self._route_bqp_profile,
            "qstar_navigate": self._route_qstar_navigate,
            "tensor_op": self._route_tensor_op,
            "wasm_eval": self._route_wasm,
            "data_ground": self._route_data_ground,
            "capsule_navigate": self._route_capsule_navigate,
            "stream_vision": self._route_stream_vision,
            "external_window": self._route_external_window,
            "path_compute": self._route_path_compute,
            "internet_vi": self._route_internet_vi,
        }
        handler = dispatch.get(resolved)
        if handler is None:
            raise VLRouterError(f"Unknown VL-IR task kind {resolved!r}.")

        rcpt = handler(task, resolved, hv)
        if self.effect_ledger is not None:
            op_id = f"vl-ir:{task.task_id}:{rcpt.receipt_digest[:12]}"
            self.effect_ledger.execute_idempotent(
                op_id,
                {"kind": resolved, "route": rcpt.route_chosen, "task_digest": task.task_digest},
                lambda: {
                    "epistemic_status": rcpt.epistemic_status,
                    "receipt_digest": rcpt.receipt_digest,
                    "route_chosen": rcpt.route_chosen,
                },
            )
        return rcpt

    # ------------------------------------------------------------------
    # Route 1: Sequence 6-Rung Law Certification & Navigation
    # ------------------------------------------------------------------
    def _route_sequence(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        t0 = time.perf_counter()
        p = task.payload
        raw_samples = p.get("samples")
        if not isinstance(raw_samples, Sequence) or isinstance(raw_samples, (str, bytes)) or len(raw_samples) == 0:
            raise VLRouterError("sequence_navigate requires non-empty integer list 'samples'.")
        samples = [int(x) for x in raw_samples]
        declared_mod = None if p.get("modulus") is None else int(p["modulus"])
        target_step = None if p.get("target_step") is None else int(p["target_step"])
        target_value = None if p.get("target_value") is None else int(p["target_value"])
        if target_step is not None and target_step < 0:
            raise VLRouterError("target_step must be >= 0.")

        sig_key = domain_digest("vl.sig.seq.v1", {"modulus": declared_mod, "samples": samples})
        cached = self._find_cached_ground(sig_key)
        cache_hit = False
        if cached is not None:
            _, rec = cached
            law = CertifiedLaw(
                rung=int(rec["spec"]["rung"]),
                family=str(rec["law_family"]),
                status=EpistemicStatus(str(rec["status"])),
                params=dict(rec["spec"]["params"]),
            )
            ground_fp = str(rec["digest"])
            cache_hit = True
        else:
            law = certify_sequence_law(samples, declared_modulus=declared_mod)
            ground_fp = law.fingerprint
            if law.status.is_admissible_ground and law.family != "tape":
                rid = f"seq.{law.family}.{sig_key[:12]}"
                ground_fp = self._admit_ground(
                    rid,
                    law_family=law.family,
                    status=law.status,
                    spec={"params": dict(law.params), "rung": law.rung},
                    signature_key=sig_key,
                )

        # Epistemic Honesty Gate: NEVER extrapolate uncertified FITTED/OBSERVED/tape laws beyond observed samples!
        if not law.status.is_admissible_ground or law.family == "tape":
            if target_step is not None and target_step < len(samples):
                elapsed_ms = (time.perf_counter() - t0) * 1e3
                cost = NavigationCostVector(latency_ms=elapsed_ms, compute_ops=float(len(samples)), probe_count=float(len(samples)))
                return VLRouteReceipt(
                    task_id=task.task_id,
                    task_digest=task.task_digest,
                    requested_kind=task.kind,
                    resolved_kind=resolved,
                    route_chosen=f"observed:in_prefix.{law.family}",
                    backend_used="python-exact",
                    lift_applied=False,
                    cache_hit=False,
                    epistemic_status=law.status.value,
                    hypervisor_decision="ALLOW",
                    ground_fingerprint=None,
                    cost_vector=cost.to_dict(),
                    result={
                        "family": law.family,
                        "in_observed_window": True,
                        "note": "Uncertified law; returned exact observed prefix value without extrapolation.",
                        "target_step": target_step,
                        "value": samples[target_step],
                    },
                )
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            cost = NavigationCostVector(latency_ms=elapsed_ms, compute_ops=float(len(samples)), fallback_risk=1.0)
            verdict = hv.evaluate(
                proposal_id=task.task_id,
                ground_fingerprint=ground_fp,
                epistemic_status=law.status,
                cost=cost,
            )
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen=f"refused:epistemic_{law.status.value.lower()}",
                backend_used="none",
                lift_applied=False,
                cache_hit=False,
                epistemic_status=law.status.value,
                hypervisor_decision=verdict.decision,
                ground_fingerprint=None,
                cost_vector=cost.to_dict(),
                result={
                    "family": law.family,
                    "reason": verdict.reason,
                    "refused_extrapolation": True,
                    "rung": law.rung,
                },
            )

        # Certified Ground navigation
        step_val = None
        if target_step is not None:
            step_val = law.evaluate_step(target_step)
        inv_coord = None
        if target_value is not None:
            if law.family == "int" and law.params.get("modulus") is not None:
                inv_coord = find_coordinate_int(
                    int(law.params["x0"]), int(law.params["delta"]), int(law.params["modulus"]), target_value
                )
            elif law.family == "lcg":
                inv_coord = find_coordinate_lcg(
                    int(law.params["a"]), int(law.params["c"]), int(law.params["modulus"]), int(law.params["x0"]), target_value
                )

        ops = float(max(1, (target_step or 1).bit_length() if law.family in ("lcg", "gf2", "kreg") else 1))
        naive_ops = float(max(len(samples), target_step or len(samples)))
        if cache_hit:
            self._record_hit(ops_saved=max(0.0, naive_ops - ops))
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(
            latency_ms=elapsed_ms,
            compute_ops=ops,
            bytes_moved=float(8 * len(samples)),
            verification_ops=2.0 if law.family == "lcg" else 1.0,
            probe_count=0.0 if cache_hit else float(len(samples)),
            fallback_risk=0.0,
        )
        verdict = hv.evaluate(
            proposal_id=task.task_id,
            ground_fingerprint=ground_fp,
            epistemic_status=law.status,
            cost=cost,
        )
        if verdict.decision != "ALLOW":
            raise AuthorityRefusedError(f"Hypervisor refused sequence_navigate: {verdict.reason}")

        backend = "cached-ground" if cache_hit else ("rust-vl-core" if (law.family == "lcg" and BRIDGE.is_native_loaded) else "python-exact")
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen=f"lift:law.{law.family}+{'cache' if cache_hit else backend}",
            backend_used=backend,
            lift_applied=True,
            cache_hit=cache_hit,
            epistemic_status=law.status.value,
            hypervisor_decision=verdict.decision,
            ground_fingerprint=ground_fp,
            cost_vector=cost.to_dict(),
            result={
                "family": law.family,
                "inverse_coordinate": inv_coord,
                "params": dict(law.params),
                "rung": law.rung,
                "target_step": target_step,
                "value": step_val,
            },
        )

    # ------------------------------------------------------------------
    # Route 2: Cellular Automaton + Tier C Putnam Guard + Rust Frobenius
    # ------------------------------------------------------------------
    def _route_ca(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        t0 = time.perf_counter()
        p = task.payload
        rule = int(p["rule"])
        if not (0 <= rule <= 255):
            raise VLRouterError("CA rule must be in 0..255.")
        steps = int(p.get("steps", 1))
        if steps < 0:
            raise VLRouterError("steps must be >= 0.")

        import numpy as np

        if "initial_bits" in p:
            raw_bits = p["initial_bits"]
            if not isinstance(raw_bits, Sequence) or isinstance(raw_bits, (str, bytes)) or len(raw_bits) == 0:
                raise VLRouterError("initial_bits must be a non-empty sequence of bits.")
            init_bits = [int(b) & 1 for b in raw_bits]
            x0 = np.asarray(init_bits, dtype=np.uint8)
        else:
            cells = int(p.get("cells", 1009))
            seed = int(p.get("seed", 90))
            if cells <= 0:
                raise VLRouterError("cells must be >= 1.")
            x0 = np.random.default_rng(seed).integers(0, 2, cells, dtype=np.uint8)
        n_cells = int(x0.size)

        putnam = causality_anf_profile(rule, max_t=5)
        if rule == 90 and putnam["admitted_for_sparse_kernel"]:
            y, rec = rule90_navigate(x0, steps)
            lucas_checked = False
            if steps.bit_count() <= 24:
                bit0, _ = rule90_lucas_oracle_cell(x0, steps, 0)
                if bit0 != int(y[0]):
                    raise AuthorityRefusedError("Rule 90 Lucas oracle mismatch!")
                lucas_checked = True
            sig_key = domain_digest("vl.sig.ca.v1", {"cells": n_cells, "rule": rule})
            cached = self._find_cached_ground(sig_key)
            cache_hit = cached is not None
            if cached is None:
                ground_fp = self._admit_ground(
                    f"ca.rule90.{n_cells}",
                    law_family="gf2",
                    status=EpistemicStatus.CERTIFIED_GROUND,
                    spec={"cells": n_cells, "putnam": putnam["decision"], "rule": rule},
                    signature_key=sig_key,
                )
            else:
                ground_fp = str(cached[1]["digest"])
                self._record_hit(ops_saved=float(max(0, n_cells * steps - rec.bit_ops_navigate)))
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            cost = NavigationCostVector(
                latency_ms=elapsed_ms,
                compute_ops=float(rec.bit_ops_navigate),
                bytes_moved=float(n_cells),
                verification_ops=1.0 if lucas_checked else 0.0,
                fallback_risk=0.0,
            )
            verdict = hv.evaluate(
                proposal_id=task.task_id,
                ground_fingerprint=ground_fp,
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                cost=cost,
            )
            if verdict.decision != "ALLOW":
                raise AuthorityRefusedError(f"Hypervisor refused ca_navigate: {verdict.reason}")
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen="lift:ca.rule90_frobenius",
                backend_used="rust-vl-core" if BRIDGE.is_native_loaded else "python-exact",
                lift_applied=True,
                cache_hit=cache_hit,
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
                hypervisor_decision=verdict.decision,
                ground_fingerprint=ground_fp,
                cost_vector=cost.to_dict(),
                result={
                    "bit_ops_navigate": rec.bit_ops_navigate,
                    "cells": n_cells,
                    "lucas_checked": lucas_checked,
                    "popcount": rec.popcount,
                    "putnam_decision": putnam["decision"],
                    "result_digest": rec.result_digest,
                    "sample_prefix": [int(v) for v in y[:16]],
                    "steps": str(steps),
                },
            )

        # Putnam Guard refused sparse lifting (e.g., Rule 30 / Rule 110) -> bounded direct execution or budget refusal!
        work = n_cells * steps
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        if work > MAX_CA_FALLBACK_CELL_STEPS:
            cost = NavigationCostVector(latency_ms=elapsed_ms, compute_ops=float(work), fallback_risk=1.0)
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen="refused:putnam_irreducible_over_budget",
                backend_used="none",
                lift_applied=False,
                cache_hit=False,
                epistemic_status=EpistemicStatus.OBSERVED.value,
                hypervisor_decision="REFUSE",
                ground_fingerprint=None,
                cost_vector=cost.to_dict(),
                result={
                    "max_fallback_cell_steps": MAX_CA_FALLBACK_CELL_STEPS,
                    "putnam_decision": putnam["decision"],
                    "reason": f"Rule {rule} failed Putnam Guard; direct work {work} exceeds fallback ceiling.",
                    "required_cell_steps": work,
                    "rule": rule,
                },
            )

        out_bits = _step_elementary_ca([int(v) for v in x0.tolist()], rule, steps)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(latency_ms=elapsed_ms, compute_ops=float(max(1, work)), bytes_moved=float(n_cells))
        self._require_within_ceiling(hv, cost, "ca_navigate fallback")
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen="fallback:ca.direct_step_after_putnam",
            backend_used="python-exact",
            lift_applied=False,
            cache_hit=False,
            epistemic_status=EpistemicStatus.OBSERVED.value,
            hypervisor_decision="ALLOW",
            ground_fingerprint=None,
            cost_vector=cost.to_dict(),
            result={
                "cells": n_cells,
                "putnam_decision": putnam["decision"],
                "result_digest": sha256_hex(bytes(out_bits)),
                "rule": rule,
                "sample_prefix": out_bits[:16],
                "steps": str(steps),
            },
        )

    # ------------------------------------------------------------------
    # Route 3: Finite Deterministic Map -> Native Rust O(N) Rho-Orbit Atlas
    # ------------------------------------------------------------------
    def _route_finite_map(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        t0 = time.perf_counter()
        p = task.payload
        import numpy as np

        if "vm_reg_bits" in p:
            bits = int(p["vm_reg_bits"])
            if not (1 <= bits <= MAX_VM_REG_BITS):
                raise VLRouterError(f"vm_reg_bits must be in 1..{MAX_VM_REG_BITS}.")
            sig_key = domain_digest("vl.sig.rho.vm.v1", {"vm_reg_bits": bits})
            atlas = self._lru_get(self._rho_cache, sig_key)
            cache_hit = atlas is not None
            if atlas is None:
                f_map, obs_mod = build_ckn_nonlinear_vm_map(reg_bits=bits)
                atlas = RhoOrbitAtlas.build(f_map, observer_mask=obs_mod - 1)
                self._lru_put(self._rho_cache, sig_key, atlas)
        else:
            raw_f = p.get("f_next")
            if not isinstance(raw_f, Sequence) or isinstance(raw_f, (str, bytes)) or len(raw_f) == 0:
                raise VLRouterError("finite_map_navigate requires non-empty integer sequence 'f_next'.")
            f_list = [int(v) for v in raw_f]
            n_st = len(f_list)
            if any(not (0 <= v < n_st) for v in f_list):
                raise VLRouterError(f"f_next values must lie in [0, {n_st}).")
            obs_mask = None if p.get("observer_mask") is None else int(p["observer_mask"])
            sig_key = domain_digest("vl.sig.rho.map.v1", {"f_next": f_list, "observer_mask": obs_mask})
            atlas = self._lru_get(self._rho_cache, sig_key)
            cache_hit = atlas is not None
            if atlas is None:
                atlas = RhoOrbitAtlas.build(np.asarray(f_list, dtype=np.int32), observer_mask=obs_mask)
                self._lru_put(self._rho_cache, sig_key, atlas)

        cached_mem = self._find_cached_ground(sig_key)
        if cached_mem is not None:
            ground_fp = str(cached_mem[1]["digest"])
        else:
            ground_fp = self._admit_ground(
                f"rho.atlas.{sig_key[:12]}",
                law_family="fgraph",
                status=EpistemicStatus.CERTIFIED_GROUND,
                spec=atlas.summary(),
                signature_key=sig_key,
            )
        state0 = int(p.get("state0", 0))
        if not (0 <= state0 < atlas.n_states):
            raise VLRouterError(f"state0 {state0} out of range [0, {atlas.n_states}).")
        steps = None if p.get("steps") is None else int(p["steps"])
        if steps is not None and steps < 0:
            raise VLRouterError("steps must be >= 0.")
        target_obs = None if p.get("target_obs") is None else int(p["target_obs"])
        fwd = atlas.forward(state0, steps) if steps is not None else None
        hit = atlas.first_hit(state0, target_obs) if target_obs is not None else None
        if cache_hit:
            self._record_hit(ops_saved=float(atlas.n_states))
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(
            latency_ms=elapsed_ms,
            compute_ops=1.0 if cache_hit else float(atlas.n_states),
            bytes_moved=float(4 * atlas.n_states),
        )
        verdict = hv.evaluate(
            proposal_id=task.task_id,
            ground_fingerprint=ground_fp,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
            cost=cost,
        )
        if verdict.decision != "ALLOW":
            raise AuthorityRefusedError(f"Hypervisor refused finite_map_navigate: {verdict.reason}")
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen="lift:rho_orbit_atlas",
            backend_used="cached-ground" if cache_hit else ("rust-vl-core" if BRIDGE.is_native_loaded else "python-exact"),
            lift_applied=True,
            cache_hit=cache_hit,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            hypervisor_decision=verdict.decision,
            ground_fingerprint=ground_fp,
            cost_vector=cost.to_dict(),
            result={
                "atlas_summary": atlas.summary(),
                "first_hit_step": hit,
                "forward_state": fwd,
                "proved_never": (target_obs is not None and hit is None),
                "state0": state0,
                "steps": None if steps is None else str(steps),
            },
        )

    # ------------------------------------------------------------------
    # Route 4: GF(2) Byte Program -> Crossover-Guided Four-Russians vs Native Step
    # ------------------------------------------------------------------
    def _route_gf2_program(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        _ensure_workspace_on_path()
        from adapters.algebra_sat import (
            ByteOp,
            CompiledGf2Ground,
            Gf2ByteProgram,
            UnsupportedGroundError,
            compile_gf2_byte_ground,
        )

        t0 = time.perf_counter()
        p = task.payload
        size_bytes = int(p["size_bytes"])
        ops_spec = [
            {"arg": int(o.get("arg", o.get("src", 0))), "dst": int(o["dst"]), "op": str(o["op"])}
            for o in p["ops"]
        ]
        byte_ops = [ByteOp(o["op"], o["dst"], o["arg"]) for o in ops_spec]
        prog = Gf2ByteProgram(size_bytes, byte_ops)
        raw_in = bytes.fromhex(str(p["input_hex"]))
        cycles = int(p.get("cycles", 1))
        if len(raw_in) != size_bytes or cycles < 0:
            raise VLRouterError("Invalid input_hex length or negative cycles for gf2_program.")

        sig_key = domain_digest("vl.sig.gf2.v1", {"ops": ops_spec, "size_bytes": size_bytes})
        cached_rec = self._find_cached_ground(sig_key)
        compiled: CompiledGf2Ground | None = self._lru_get(self._gf2_mem_cache, sig_key)

        # Rehydrate CompiledGf2Ground from DiskPageSpace across sessions if previously compiled!
        if compiled is None and cached_rec is not None:
            spec = cached_rec[1]["spec"]
            a_pages = spec.get("a_cols_pages")
            b_pages = spec.get("b_words_pages")
            if a_pages and b_pages and isinstance(self.page_space, DiskPageSpace):
                a_raw = self.page_space.get_blob(a_pages)
                b_raw = self.page_space.get_blob(b_pages)
                a_arr = array("Q")
                a_arr.frombytes(a_raw)
                b_arr = array("Q")
                b_arr.frombytes(b_raw)
                compiled = CompiledGf2Ground(size_bytes, int(spec["n_words"]), a_arr, b_arr)
                self._lru_put(self._gf2_mem_cache, sig_key, compiled)

        if compiled is not None:
            out_bytes = compiled.jump(raw_in, cycles)
            ground_fp = str(cached_rec[1]["digest"]) if cached_rec is not None else sig_key
            log_ops = float(max(1, cycles.bit_length()) * size_bytes)
            self._record_hit(ops_saved=float(max(0, cycles * len(byte_ops) - log_ops)))
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            cost = NavigationCostVector(latency_ms=elapsed_ms, compute_ops=log_ops, bytes_moved=float(size_bytes))
            verdict = hv.evaluate(
                proposal_id=task.task_id,
                ground_fingerprint=ground_fp,
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
                cost=cost,
            )
            if verdict.decision != "ALLOW":
                raise AuthorityRefusedError(f"Hypervisor refused gf2_program: {verdict.reason}")
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen="lift:gf2.four_russians+cached_ground",
                backend_used="rust-vl-core" if BRIDGE.is_native_loaded else "python-exact",
                lift_applied=True,
                cache_hit=True,
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
                hypervisor_decision=verdict.decision,
                ground_fingerprint=ground_fp,
                cost_vector=cost.to_dict(),
                result={"cycles": cycles, "output_hex": out_bytes.hex()},
            )

        # Below cold crossover: execute directly in Rust native byte executor (faster than compiling!)
        if cycles < GF2_COLD_CROSSOVER_CYCLES and prog._packed_u32 is not None and BRIDGE.is_native_loaded:
            out_bytes = prog.execute_native(raw_in, cycles=cycles)
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            cost = NavigationCostVector(
                latency_ms=elapsed_ms, compute_ops=float(max(1, cycles * len(byte_ops))), bytes_moved=float(size_bytes)
            )
            dec = self._require_certified_allow(
                hv, task=task, ground_fingerprint=sig_key, cost=cost, label="gf2_program"
            )
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen="native:gf2.rust_step_below_crossover",
                backend_used="rust-vl-core",
                lift_applied=False,
                cache_hit=False,
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
                hypervisor_decision=dec,
                ground_fingerprint=None,
                cost_vector=cost.to_dict(),
                result={"crossover_threshold": GF2_COLD_CROSSOVER_CYCLES, "cycles": cycles, "output_hex": out_bytes.hex()},
            )

        # Try GF(2) lift; if non-affine (e.g. `add_const`), refuse lift cleanly and fall back to bounded exact execution!
        try:
            compiled = compile_gf2_byte_ground(prog)
        except UnsupportedGroundError as exc:
            est_ops = cycles * max(1, len(byte_ops))
            if est_ops > MAX_GF2_FALLBACK_OPS:
                elapsed_ms = (time.perf_counter() - t0) * 1e3
                cost = NavigationCostVector(
                    latency_ms=elapsed_ms,
                    compute_ops=float(est_ops),
                    bytes_moved=float(size_bytes),
                    fallback_risk=1.0,
                )
                return VLRouteReceipt(
                    task_id=task.task_id,
                    task_digest=task.task_digest,
                    requested_kind=task.kind,
                    resolved_kind=resolved,
                    route_chosen="refused:gf2_non_affine_over_budget",
                    backend_used="none",
                    lift_applied=False,
                    cache_hit=False,
                    epistemic_status=EpistemicStatus.OBSERVED.value,
                    hypervisor_decision="REFUSE",
                    ground_fingerprint=None,
                    cost_vector=cost.to_dict(),
                    result={
                        "cycles": cycles,
                        "lift_refusal_reason": str(exc),
                        "max_fallback_ops": MAX_GF2_FALLBACK_OPS,
                        "required_ops": est_ops,
                    },
                )
            out_bytes = prog.execute(raw_in, cycles=cycles)
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            cost = NavigationCostVector(
                latency_ms=elapsed_ms,
                compute_ops=float(max(1, est_ops)),
                bytes_moved=float(size_bytes),
                fallback_risk=0.1,
            )
            self._require_within_ceiling(hv, cost, "gf2_program fallback")
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen="fallback:byte_exec_non_affine_refused",
                backend_used="python-exact",
                lift_applied=False,
                cache_hit=False,
                epistemic_status=EpistemicStatus.OBSERVED.value,
                hypervisor_decision="ALLOW",
                ground_fingerprint=None,
                cost_vector=cost.to_dict(),
                result={"cycles": cycles, "lift_refusal_reason": str(exc), "output_hex": out_bytes.hex()},
            )

        # Persist compiled GF(2) operator in DiskPageSpace + PersistentStructuralMemory!
        self._lru_put(self._gf2_mem_cache, sig_key, compiled)
        spec_dict: dict[str, Any] = {"n_words": compiled.n_words, "size_bytes": size_bytes}
        if isinstance(self.page_space, DiskPageSpace):
            _, a_pages = self.page_space.put_blob(compiled.a_cols.tobytes())
            _, b_pages = self.page_space.put_blob(compiled.b_words.tobytes())
            spec_dict["a_cols_pages"] = list(a_pages)
            spec_dict["b_words_pages"] = list(b_pages)
        ground_fp = self._admit_ground(
            f"gf2.op.{sig_key[:12]}",
            law_family="gf2",
            status=EpistemicStatus.CERTIFIED_GROUND,
            spec=spec_dict,
            signature_key=sig_key,
        )
        out_bytes = compiled.jump(raw_in, cycles)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(
            latency_ms=elapsed_ms,
            compute_ops=float(max(1, cycles.bit_length()) * size_bytes),
            bytes_moved=float(size_bytes),
        )
        verdict = hv.evaluate(
            proposal_id=task.task_id,
            ground_fingerprint=ground_fp,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
            cost=cost,
        )
        if verdict.decision != "ALLOW":
            raise AuthorityRefusedError(f"Hypervisor refused gf2_program: {verdict.reason}")
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen="lift:gf2.four_russians",
            backend_used="rust-vl-core" if BRIDGE.is_native_loaded else "python-exact",
            lift_applied=True,
            cache_hit=False,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            hypervisor_decision=verdict.decision,
            ground_fingerprint=ground_fp,
            cost_vector=cost.to_dict(),
            result={"cycles": cycles, "output_hex": out_bytes.hex()},
        )

    # ------------------------------------------------------------------
    # Route 5: RV32IM Program -> Automatic Basic-Block Lifter
    # ------------------------------------------------------------------
    def _route_rv32_program(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        _ensure_workspace_on_path()
        from adapters.rv32_boot import Rv32Machine, build_rv32_elf

        t0 = time.perf_counter()
        p = task.payload
        if "elf_hex" in p:
            elf = bytes.fromhex(str(p["elf_hex"]))
        elif "rv32_words" in p:
            elf = build_rv32_elf([int(w) & 0xFFFF_FFFF for w in p["rv32_words"]])
        else:
            raise VLRouterError("rv32_program requires 'elf_hex' or 'rv32_words'.")

        rep = Rv32Machine(elf).run(enable_lifting=True)
        lifted = rep.lifts_applied > 0
        sig_key = domain_digest("vl.sig.rv32.v1", {"elf_sha": sha256_hex(elf)})
        ground_fp = None
        if lifted:
            cached_rv = self._find_cached_ground(sig_key)
            if cached_rv is not None:
                ground_fp = str(cached_rv[1]["digest"])
            else:
                ground_fp = self._admit_ground(
                    f"rv32.bb.{sig_key[:12]}",
                    law_family="lcg",
                    status=EpistemicStatus.CERTIFIED_GROUND,
                    spec={"elf_sha": sha256_hex(elf), "lifts_applied": rep.lifts_applied},
                    signature_key=sig_key,
                )
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(
            latency_ms=elapsed_ms, compute_ops=float(rep.work_units), bytes_moved=float(len(elf))
        )
        dec = self._require_certified_allow(
            hv, task=task, ground_fingerprint=ground_fp or sig_key, cost=cost, label="rv32_program"
        )
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen="lift:rv32.basic_block_ground" if lifted else "fallback:rv32.step_interpreter",
            backend_used="python-exact",
            lift_applied=lifted,
            cache_hit=False,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            hypervisor_decision=dec,
            ground_fingerprint=ground_fp,
            cost_vector=cost.to_dict(),
            result={
                "last_lift_status": rep.last_lift_status,
                "lifts_applied": rep.lifts_applied,
                "lifts_refused": rep.lifts_refused,
                "registers": [int(r) for r in rep.registers[:18]],
                "work_units": rep.work_units,
            },
        )

    # ------------------------------------------------------------------
    # Route 6: Symplectic SL(2, F_p) Metaplectic Transfer Ground
    # ------------------------------------------------------------------
    def _route_symplectic(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        t0 = time.perf_counter()
        p = task.payload
        prime = int(p["p"])
        pattern = tuple(int(v) for v in p["pattern"])
        steps = int(p.get("steps", 1))
        source = int(p.get("source", 0))
        g = SymplecticTransferGround(prime, pattern)
        receipt = g.receipt(steps, source=source)
        if not verify_symplectic_receipt(receipt):
            raise AuthorityRefusedError("Internal symplectic receipt verification failed.")
        inv = None
        if bool(p.get("find_inverse", False)):
            mat = ((receipt["matrix"][0][0], receipt["matrix"][0][1]), (receipt["matrix"][1][0], receipt["matrix"][1][1]))
            inv = g.find_operator_coordinate(mat)
        sig_key = domain_digest("vl.sig.symplectic.v1", {"p": prime, "pattern": list(pattern)})
        cached = self._find_cached_ground(sig_key)
        cache_hit = cached is not None
        ground_fp = (
            str(cached[1]["digest"])
            if cached is not None
            else self._admit_ground(
                f"symplectic.p{prime}.{sig_key[:10]}",
                law_family="lcg",
                status=EpistemicStatus.CERTIFIED_GROUND,
                spec={"p": prime, "pattern": list(pattern), "period_bound": g.operator_period_bound()},
                signature_key=sig_key,
            )
        )
        if cache_hit:
            self._record_hit(ops_saved=float(prime))
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(latency_ms=elapsed_ms, compute_ops=float(max(1, steps.bit_length())))
        dec = self._require_certified_allow(
            hv, task=task, ground_fingerprint=ground_fp, cost=cost, label="symplectic_navigate"
        )
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen="lift:symplectic.sl2_fp",
            backend_used="cached-ground" if cache_hit else "python-exact",
            lift_applied=True,
            cache_hit=cache_hit,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            hypervisor_decision=dec,
            ground_fingerprint=ground_fp,
            cost_vector=cost.to_dict(),
            result={"earliest_inverse_step": inv, "symplectic_receipt": receipt},
        )

    # ------------------------------------------------------------------
    # Route 7: SAT A17 Obstruction Router + Stage 16 Algosolve / Q* Upgrade
    # ------------------------------------------------------------------
    def _route_sat(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        _ensure_workspace_on_path()
        from adapters.algebra_sat import ObstructionRouter

        t0 = time.perf_counter()
        p = task.payload
        dimacs_src = p.get("dimacs")
        engine_pref = str(p.get("engine", "auto")).strip().lower()
        use_qstar_explicit = bool(p.get("use_qstar", False)) or (engine_pref in ("algosolve", "qstar"))
        probe_centers = p.get("probe_centers")
        source_pin_digest = _validate_optional_hex64(p.get("source_pin_digest"), "sat_solve 'source_pin_digest'")
        max_conflicts = _require_strict_int(p.get("max_conflicts", 200_000), "sat_solve 'max_conflicts'", lo=1)

        if dimacs_src is not None:
            if type(dimacs_src) is not str or not dimacs_src.strip():
                raise VLRouterError("sat_solve 'dimacs' must be a non-empty DIMACS CNF string.")
            from adapters.algosolve_bridge import AlgosolveBridgeError, verify_obstruction_route_receipt

            nav = self._get_qstar_navigator()
            try:
                qres = nav.navigate_dimacs(
                    dimacs_src,
                    source_pin_digest=source_pin_digest,
                    probe_centers=probe_centers,
                    max_conflicts=max_conflicts,
                )
            except AlgosolveBridgeError as exc:
                raise VLRouterError(f"sat_solve dimacs failed: {exc}") from exc
            ok, errs = verify_obstruction_route_receipt(qres.receipt)
            if not ok:
                raise AuthorityRefusedError(f"Invalid obstruction-route receipt: {errs}")
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            assign = qres.witness.get("assignment")
            model_map = (
                {str(idx + 1): bool(val) for idx, val in enumerate(assign)}
                if isinstance(assign, Sequence) and not isinstance(assign, (str, bytes))
                else None
            )
            obs_cert = (
                _sanitize_canonical(qres.promoted_obstructions[0])
                if qres.promoted_obstructions
                else _sanitize_canonical(qres.witness.get("unsat_certificate"))
            )
            canon_res: dict[str, Any] = {
                "coupling_order_kappa": int(qres.coupling_order_kappa),
                "independent_verified": bool(qres.independent_verified),
                "model": model_map,
                "obstruction_certificate": obs_cert,
                "obstruction_receipt": dict(qres.receipt),
                "promoted_obstructions": _sanitize_canonical(qres.promoted_obstructions),
                "qstar_promoted": bool(qres.qstar_promoted),
                "route": qres.stratification,
                "solver_backend": qres.solver_backend,
                "status": qres.verdict,
                "work": max(1, int(qres.global_rank_or_backdoor) + 1),
            }
            cost = NavigationCostVector(latency_ms=elapsed_ms, compute_ops=float(canon_res["work"]))
            ep = (
                EpistemicStatus.CERTIFIED_GROUND
                if (qres.verdict in ("SAT", "UNSAT") and qres.independent_verified)
                else EpistemicStatus.OBSERVED
            )
            if ep.is_admissible_ground:
                dec = self._require_certified_allow(
                    hv, task=task, ground_fingerprint=qres.receipt["receipt_digest"], cost=cost, label="sat_solve"
                )
            else:
                self._require_within_ceiling(hv, cost, "sat_solve")
                dec = "ALLOW"
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen=f"sat:qstar.{qres.stratification}",
                backend_used=qres.solver_backend,
                lift_applied=bool(qres.qstar_promoted or obs_cert is not None),
                cache_hit=False,
                epistemic_status=ep.value,
                hypervisor_decision=dec,
                ground_fingerprint=qres.receipt["receipt_digest"] if ep.is_admissible_ground else None,
                cost_vector=cost.to_dict(),
                result=canon_res,
            )

        if "n_vars" not in p or "clauses" not in p:
            raise VLRouterError("sat_solve requires ('n_vars' and 'clauses') or 'dimacs'.")
        n_vars = _require_strict_int(p["n_vars"], "sat_solve 'n_vars'", lo=0)
        clauses = [[int(lit) for lit in cl] for cl in p["clauses"]]
        budget = _require_strict_int(p.get("work_budget", 5_000), "sat_solve 'work_budget'", lo=1)
        allowance = _require_strict_int(
            p.get("horn_backdoor_allowance", 1), "sat_solve 'horn_backdoor_allowance'", lo=0
        )

        if use_qstar_explicit or probe_centers is not None or n_vars > 32 or len(clauses) > 64:
            from adapters.algosolve_bridge import AlgosolveBridgeError, verify_obstruction_route_receipt

            nav = self._get_qstar_navigator()
            try:
                qres = nav.navigate_sat(
                    n_vars,
                    clauses,
                    source_pin_digest=source_pin_digest,
                    probe_centers=probe_centers,
                    max_conflicts=max_conflicts,
                )
            except AlgosolveBridgeError as exc:
                raise VLRouterError(f"sat_solve algosolve failed: {exc}") from exc
            ok, errs = verify_obstruction_route_receipt(qres.receipt)
            if not ok:
                raise AuthorityRefusedError(f"Invalid obstruction-route receipt: {errs}")
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            assign = qres.witness.get("assignment")
            model_map = (
                {str(idx + 1): bool(val) for idx, val in enumerate(assign)}
                if isinstance(assign, Sequence) and not isinstance(assign, (str, bytes))
                else None
            )
            obs_cert = (
                _sanitize_canonical(qres.promoted_obstructions[0])
                if qres.promoted_obstructions
                else _sanitize_canonical(qres.witness.get("unsat_certificate"))
            )
            canon_res = {
                "coupling_order_kappa": int(qres.coupling_order_kappa),
                "independent_verified": bool(qres.independent_verified),
                "model": model_map,
                "obstruction_certificate": obs_cert,
                "obstruction_receipt": dict(qres.receipt),
                "promoted_obstructions": _sanitize_canonical(qres.promoted_obstructions),
                "qstar_promoted": bool(qres.qstar_promoted),
                "route": qres.stratification,
                "solver_backend": qres.solver_backend,
                "status": qres.verdict,
                "work": max(1, len(clauses)),
            }
            cost = NavigationCostVector(latency_ms=elapsed_ms, compute_ops=float(canon_res["work"]))
            ep = (
                EpistemicStatus.CERTIFIED_GROUND
                if (qres.verdict in ("SAT", "UNSAT") and qres.independent_verified)
                else EpistemicStatus.OBSERVED
            )
            if ep.is_admissible_ground:
                dec = self._require_certified_allow(
                    hv, task=task, ground_fingerprint=qres.receipt["receipt_digest"], cost=cost, label="sat_solve"
                )
            else:
                self._require_within_ceiling(hv, cost, "sat_solve")
                dec = "ALLOW"
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen=f"sat:qstar.{qres.stratification}",
                backend_used=qres.solver_backend,
                lift_applied=bool(qres.qstar_promoted or obs_cert is not None),
                cache_hit=False,
                epistemic_status=ep.value,
                hypervisor_decision=dec,
                ground_fingerprint=qres.receipt["receipt_digest"] if ep.is_admissible_ground else None,
                cost_vector=cost.to_dict(),
                result=canon_res,
            )

        # Backwards-compatible Stage 1-15 path: preserve ObstructionRouter fields and lazily attach Q* receipt
        res = ObstructionRouter().solve(
            n_vars, clauses, horn_backdoor_allowance=allowance, shared_work_budget=budget
        )
        # Canonical JSON requires exact string keys (ObstructionRouter returns int variable keys)
        canon_res = dict(res)
        if isinstance(canon_res.get("model"), Mapping):
            canon_res["model"] = {str(k): bool(v) for k, v in sorted(canon_res["model"].items())}
        backend_used = "python-exact"
        ground_fp: str | None = None
        try:
            from adapters.algosolve_bridge import verify_obstruction_route_receipt

            qres = self._get_qstar_navigator().navigate_sat(
                n_vars, clauses, source_pin_digest=source_pin_digest
            )
            ok, _ = verify_obstruction_route_receipt(qres.receipt)
            if ok:
                canon_res["obstruction_receipt"] = dict(qres.receipt)
                canon_res["algosolve_backend"] = qres.solver_backend
                if canon_res["status"] not in ("SAT", "UNSAT") and qres.verdict in ("SAT", "UNSAT") and qres.independent_verified:
                    canon_res["status"] = qres.verdict
                    canon_res["route"] = f"qstar.{qres.stratification}"
                    assign = qres.witness.get("assignment")
                    if isinstance(assign, Sequence) and not isinstance(assign, (str, bytes)):
                        canon_res["model"] = {str(idx + 1): bool(val) for idx, val in enumerate(assign)}
                    if canon_res.get("obstruction_certificate") is None and qres.promoted_obstructions:
                        canon_res["obstruction_certificate"] = _sanitize_canonical(qres.promoted_obstructions[0])
                    backend_used = qres.solver_backend
                    ground_fp = qres.receipt["receipt_digest"]
        except Exception:
            pass

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(latency_ms=elapsed_ms, compute_ops=float(canon_res["work"]))
        ep = EpistemicStatus.CERTIFIED_GROUND if canon_res["status"] in ("SAT", "UNSAT") else EpistemicStatus.OBSERVED
        if ep.is_admissible_ground:
            dec = self._require_certified_allow(
                hv, task=task, ground_fingerprint=ground_fp or task.task_digest, cost=cost, label="sat_solve"
            )
        else:
            self._require_within_ceiling(hv, cost, "sat_solve")
            dec = "ALLOW"
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen=f"sat:{canon_res['route']}",
            backend_used=backend_used,
            lift_applied=canon_res["obstruction_certificate"] is not None,
            cache_hit=False,
            epistemic_status=ep.value,
            hypervisor_decision=dec,
            ground_fingerprint=ground_fp,
            cost_vector=cost.to_dict(),
            result=canon_res,
        )

    # ------------------------------------------------------------------
    # Route 15: Stage 16 BQP Clifford+T Dequantization & Obstruction Profiler
    # ------------------------------------------------------------------
    def _route_bqp_profile(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        _ensure_workspace_on_path()
        from adapters.algosolve_bridge import (
            AlgosolveBridgeError,
            BQPBridgeError,
            verify_obstruction_route_receipt,
        )

        t0 = time.perf_counter()
        p = task.payload
        raw_nq = _require_strict_int(p.get("n_qubits"), "bqp_profile 'n_qubits'", lo=1)
        raw_gates = p.get("gates")
        if isinstance(raw_gates, (str, bytes)) or not isinstance(raw_gates, Sequence):
            raise VLRouterError("bqp_profile requires sequence 'gates'.")
        raw_rb = _require_strict_int(p.get("rank_budget", 8), "bqp_profile 'rank_budget'", lo=1)
        raw_meq_val = p.get("max_exact_qubits", None)
        raw_meq: int | None = (
            None
            if raw_meq_val is None
            else _require_strict_int(
                raw_meq_val,
                "bqp_profile 'max_exact_qubits'",
                lo=1,
                hi=MAX_EXACT_QUBITS_CEILING,
            )
        )
        raw_seed = _require_strict_int(p.get("seed", 42), "bqp_profile 'seed'")
        raw_pw = p.get("patch_widths", (2, 3, 4))
        if isinstance(raw_pw, (str, bytes)) or not isinstance(raw_pw, Sequence):
            raise VLRouterError("bqp_profile 'patch_widths' must be a sequence of integers.")
        patch_widths = tuple(
            _require_strict_int(w, "bqp_profile 'patch_widths' item", lo=1) for w in raw_pw
        )
        source_pin = _validate_optional_hex64(p.get("source_pin_digest"), "bqp_profile 'source_pin_digest'")

        nav = self._get_qstar_navigator()
        try:
            qres = nav.navigate_bqp(
                raw_nq,
                raw_gates,
                name=str(p.get("name", "circuit")),
                source_pin_digest=source_pin,
                route_id=None if p.get("route_id") is None else str(p["route_id"]),
                rank_budget=raw_rb,
                max_exact_qubits=raw_meq,
                patch_widths=patch_widths,
                seed=raw_seed,
            )
        except (AlgosolveBridgeError, BQPBridgeError, ValueError, TypeError) as exc:
            raise VLRouterError(f"bqp_profile failed: {exc}") from exc

        ok, errs = verify_obstruction_route_receipt(qres.receipt)
        if not ok:
            raise AuthorityRefusedError(f"bqp_profile receipt verification failed: {errs}")

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(
            latency_ms=elapsed_ms,
            compute_ops=float(max(1, len(raw_gates) * raw_nq)),
            bytes_moved=float(max(1, len(raw_gates) * 32)),
        )
        ep = (
            EpistemicStatus.CERTIFIED_GROUND
            if qres.independent_verified
            else EpistemicStatus.OBSERVED
        )
        if ep.is_admissible_ground:
            dec = self._require_certified_allow(
                hv,
                task=task,
                ground_fingerprint=qres.receipt["receipt_digest"],
                cost=cost,
                label="bqp_profile",
            )
        else:
            self._require_within_ceiling(hv, cost, "bqp_profile")
            dec = "ALLOW"
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen=f"bqp:{qres.stratification}.{qres.solver_backend}",
            backend_used=qres.solver_backend,
            lift_applied=qres.stratification in ("navigated_p", "quotient_reduced"),
            cache_hit=False,
            epistemic_status=ep.value,
            hypervisor_decision=dec,
            ground_fingerprint=qres.receipt["receipt_digest"],
            cost_vector=cost.to_dict(),
            result=_sanitize_canonical(qres.to_dict()),
        )

    # ------------------------------------------------------------------
    # Route 16: Stage 16 Q*(G, W*) Dual-Induced Quotient Navigator
    # ------------------------------------------------------------------
    def _route_qstar_navigate(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        _ensure_workspace_on_path()
        from adapters.algosolve_bridge import (
            AlgosolveBridgeError,
            BQPBridgeError,
            verify_obstruction_route_receipt,
        )

        t0 = time.perf_counter()
        p = task.payload
        inner: Any = p["qstar_payload"] if "qstar_payload" in p else p
        domain_hint = str(p.get("domain_kind", p.get("kind_hint", "auto"))).strip().lower()
        source_pin = _validate_optional_hex64(p.get("source_pin_digest"), "qstar_navigate 'source_pin_digest'")
        rank_budget = _require_strict_int(p.get("rank_budget", 8), "qstar_navigate 'rank_budget'", lo=1)
        raw_q_meq = p.get("max_exact_qubits", None)
        max_exact_qubits: int | None = (
            None
            if raw_q_meq is None
            else _require_strict_int(
                raw_q_meq,
                "qstar_navigate 'max_exact_qubits'",
                lo=1,
                hi=MAX_EXACT_QUBITS_CEILING,
            )
        )
        route_id = None if p.get("route_id") is None else str(p["route_id"])

        eff_rb = rank_budget
        eff_meq = max_exact_qubits
        if isinstance(inner, Mapping):
            clean_inner: dict[str, Any] = dict(inner)
            if "n_qubits" in clean_inner:
                clean_inner["n_qubits"] = _require_strict_int(clean_inner["n_qubits"], "qstar_navigate 'n_qubits'", lo=1)
            if "n_vars" in clean_inner:
                clean_inner["n_vars"] = _require_strict_int(clean_inner["n_vars"], "qstar_navigate 'n_vars'", lo=0)
            if "n_bits" in clean_inner:
                clean_inner["n_bits"] = _require_strict_int(clean_inner["n_bits"], "qstar_navigate 'n_bits'", lo=1)
            if "rank_budget" in clean_inner:
                in_rb = _require_strict_int(clean_inner["rank_budget"], "qstar_navigate inner 'rank_budget'", lo=1)
                eff_rb = min(rank_budget, in_rb)
            if "max_exact_qubits" in clean_inner:
                raw_in_meq = clean_inner["max_exact_qubits"]
                if raw_in_meq is None:
                    eff_meq = max_exact_qubits
                else:
                    in_meq = _require_strict_int(
                        raw_in_meq, "qstar_navigate inner 'max_exact_qubits'", lo=1
                    )
                    eff_meq = in_meq if max_exact_qubits is None else min(max_exact_qubits, in_meq)
            if "rank_budget" in clean_inner or "gates" in clean_inner:
                clean_inner["rank_budget"] = eff_rb
            if "max_exact_qubits" in clean_inner or "gates" in clean_inner:
                clean_inner["max_exact_qubits"] = eff_meq
            inner = clean_inner

        nav = self._get_qstar_navigator()
        try:
            qres = nav.navigate_auto(
                inner,
                kind=domain_hint,
                source_pin_digest=source_pin,
                route_id=route_id,
                rank_budget=eff_rb,
                max_exact_qubits=eff_meq,
            )
        except (AlgosolveBridgeError, BQPBridgeError, ValueError, TypeError, KeyError) as exc:
            raise VLRouterError(f"qstar_navigate failed: {exc}") from exc

        ok, errs = verify_obstruction_route_receipt(qres.receipt)
        if not ok:
            raise AuthorityRefusedError(f"qstar_navigate receipt verification failed: {errs}")

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(
            latency_ms=elapsed_ms,
            compute_ops=float(max(1, qres.global_rank_or_backdoor + qres.coupling_order_kappa)),
            bytes_moved=float(max(1, len(json.dumps(_sanitize_canonical(qres.receipt))))),
        )
        ep = (
            EpistemicStatus.CERTIFIED_GROUND
            if qres.independent_verified
            else EpistemicStatus.OBSERVED
        )
        if ep.is_admissible_ground:
            dec = self._require_certified_allow(
                hv,
                task=task,
                ground_fingerprint=qres.receipt["receipt_digest"],
                cost=cost,
                label="qstar_navigate",
            )
        else:
            self._require_within_ceiling(hv, cost, "qstar_navigate")
            dec = "ALLOW"
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen=f"qstar:{qres.domain_kind}.{qres.stratification}",
            backend_used=qres.solver_backend,
            lift_applied=bool(qres.qstar_promoted or qres.stratification in ("navigated_p", "quotient_reduced")),
            cache_hit=False,
            epistemic_status=ep.value,
            hypervisor_decision=dec,
            ground_fingerprint=qres.receipt["receipt_digest"],
            cost_vector=cost.to_dict(),
            result=_sanitize_canonical(qres.to_dict()),
        )

    # ------------------------------------------------------------------
    # Route 8: Tensor Operations -> Pareto Hardware Router (CUDA vs Rust AVX2 vs NumPy)
    # ------------------------------------------------------------------
    def _route_tensor_op(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        _ensure_workspace_on_path()
        import numpy as np

        t0 = time.perf_counter()
        p = task.payload
        op = str(p["tensor_op"])
        prefer_cuda = bool(p.get("prefer_cuda", True))

        cuda_bridge = None
        if prefer_cuda:
            try:
                from adapters.cuda import CUDA_BRIDGE

                if CUDA_BRIDGE.available:
                    cuda_bridge = CUDA_BRIDGE
            except (ImportError, OSError, RuntimeError):
                cuda_bridge = None

        if op == "rms_norm":
            try:
                x = np.asarray(p["x"], dtype=np.float32)
                w = np.asarray(p["weight"], dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise VLRouterError(f"Invalid rms_norm array payload: {exc}") from exc
            eps = float(p.get("eps", 1e-6))
            if x.ndim != 2 or x.size == 0 or w.ndim != 1 or w.shape[0] != x.shape[1]:
                raise VLRouterError("rms_norm requires non-empty 2D x [R, C] and 1D weight [C].")
            if not math.isfinite(eps) or eps <= 0.0:
                raise VLRouterError("rms_norm eps must be finite and > 0.")
            if not np.isfinite(x).all() or not np.isfinite(w).all():
                raise VLRouterError("rms_norm inputs must be finite.")
            use_cuda = cuda_bridge is not None and (x.size >= 65_536 or bool(p.get("force_cuda", False)))
            if use_cuda and cuda_bridge is not None:
                y = cuda_bridge.rms_norm_f32(x, w, eps=eps)
                backend = "cuda-rtx"
                route = "native:cuda.rms_norm_f32"
            else:
                y = BRIDGE.rms_norm_f32(x, w, eps=eps)
                backend = "rust-vl-core" if BRIDGE.is_native_loaded else "python-exact"
                route = "native:rust.avx2_rms_norm_f32" if BRIDGE.is_native_loaded else "native:numpy.rms_norm_f32"
            if not np.isfinite(y).all():
                raise VLRouterError("rms_norm produced non-finite output.")
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            cost = NavigationCostVector(latency_ms=elapsed_ms, compute_ops=float(3 * x.size), bytes_moved=float(4 * x.size))
            dec = self._require_certified_allow(
                hv, task=task, ground_fingerprint=task.task_digest, cost=cost, label="tensor_op:rms_norm"
            )
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen=route,
                backend_used=backend,
                lift_applied=False,
                cache_hit=False,
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
                hypervisor_decision=dec,
                ground_fingerprint=None,
                cost_vector=cost.to_dict(),
                result={"output_digest": sha256_hex(y.tobytes()), "output_shape": list(y.shape), "sample": [round(float(v), 6) for v in y.ravel()[:8]]},
            )

        if op == "matmul":
            try:
                a = np.asarray(p["a"], dtype=np.float32)
                b = np.asarray(p["b"], dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise VLRouterError(f"Invalid matmul array payload: {exc}") from exc
            if a.ndim != 2 or b.ndim != 2 or a.size == 0 or b.size == 0 or a.shape[1] != b.shape[0]:
                raise VLRouterError("matmul requires non-empty 2D arrays a [M, K] and b [K, N].")
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise VLRouterError("matmul inputs must be finite.")
            m, k = int(a.shape[0]), int(a.shape[1])
            n = int(b.shape[1])
            use_cuda = cuda_bridge is not None and (
                bool(p.get("force_cuda", False)) or (m >= 8 and m * k * n >= 262_144)
            )
            if use_cuda and cuda_bridge is not None:
                c = cuda_bridge.tiled_matmul_f32(a, b)
                backend = "cuda-rtx"
                route = "native:cuda.tiled_matmul_f32"
            else:
                c = (a @ b).astype(np.float32)
                backend = "numpy-blas"
                route = "native:numpy.matmul_f32"
            if not np.isfinite(c).all():
                raise VLRouterError("matmul produced non-finite output.")
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            cost = NavigationCostVector(
                latency_ms=elapsed_ms, compute_ops=float(2 * m * k * n), bytes_moved=float(4 * (a.size + b.size + c.size))
            )
            dec = self._require_certified_allow(
                hv, task=task, ground_fingerprint=task.task_digest, cost=cost, label="tensor_op:matmul"
            )
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen=route,
                backend_used=backend,
                lift_applied=False,
                cache_hit=False,
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
                hypervisor_decision=dec,
                ground_fingerprint=None,
                cost_vector=cost.to_dict(),
                result={"output_digest": sha256_hex(c.tobytes()), "output_shape": list(c.shape), "sample": [round(float(v), 6) for v in c.ravel()[:8]]},
            )

        raise VLRouterError(f"Unsupported tensor_op {op!r}.")

    # ------------------------------------------------------------------
    # Route 9: Import-Free WASM Nucleus (`vl_wasm.wasm`)
    # ------------------------------------------------------------------
    def _route_wasm(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        t0 = time.perf_counter()
        p = task.payload
        wasm_path = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
        if not wasm_path.is_file():
            raise VLRouterError(f"vl_wasm.wasm not built at {wasm_path}.")
        op = str(p["wasm_op"])
        if op == "lcg_jump":
            a, c, m, x0, steps = int(p["a"]), int(p["c"]), int(p["modulus"]), int(p["x0"]), int(p["steps"])
            u64_max = (1 << 64) - 1
            if not (2 <= m <= u64_max and 0 <= a <= u64_max and 0 <= c <= u64_max and 0 <= x0 <= u64_max and 0 <= steps <= u64_max):
                raise VLRouterError("wasm lcg_jump arguments must satisfy 2 <= modulus < 2^64 and 0 <= a,c,x0,steps < 2^64.")
            js = (
                "const fs=require('fs');"
                f"const buf=fs.readFileSync({json.dumps(str(wasm_path))});"
                "const mod=new WebAssembly.Module(buf);"
                "if(WebAssembly.Module.imports(mod).length!==0) throw new Error('imports!=0');"
                "const inst=new WebAssembly.Instance(mod);"
                f"const y=BigInt.asUintN(64,inst.exports.vl_wasm_lcg_jump_u64({a}n,{c}n,{m}n,{x0}n,{steps}n));"
                "console.log(JSON.stringify({imports:0,value:y.toString()}));"
            )
            proc = subprocess.run(["node", "-e", js], check=True, capture_output=True, text=True, timeout=10)
            out = json.loads(proc.stdout)
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            cost = NavigationCostVector(latency_ms=elapsed_ms, compute_ops=float(max(1, steps.bit_length())))
            wasm_fp = domain_digest("vl.wasm.module.v1", sha256_hex(wasm_path.read_bytes()))
            dec = self._require_certified_allow(
                hv, task=task, ground_fingerprint=wasm_fp, cost=cost, label="wasm_eval"
            )
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen="native:wasm.vl_wasm_lcg_jump",
                backend_used="wasm-vl-wasm",
                lift_applied=True,
                cache_hit=False,
                epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
                hypervisor_decision=dec,
                ground_fingerprint=wasm_fp,
                cost_vector=cost.to_dict(),
                result={"imports_count": out["imports"], "value": int(out["value"])},
            )
        raise VLRouterError(f"Unsupported wasm_op {op!r}.")

    # ------------------------------------------------------------------
    # Route 10: DATA-GROUND-001 Byte Window Admission into DiskPageSpace
    # ------------------------------------------------------------------
    def _route_data_ground(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        t0 = time.perf_counter()
        p = task.payload
        raw = bytes.fromhex(str(p["data_hex"])) if "data_hex" in p else str(p["utf8"]).encode("utf-8")
        req_lens = p.get("lens")
        try:
            env = admit_byte_window(raw, requested_lens=req_lens)
        except DataGroundRefused as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            cost = NavigationCostVector(latency_ms=elapsed_ms, bytes_moved=float(len(raw)), fallback_risk=1.0)
            return VLRouteReceipt(
                task_id=task.task_id,
                task_digest=task.task_digest,
                requested_kind=task.kind,
                resolved_kind=resolved,
                route_chosen="refused:data_ground_lens",
                backend_used="python-exact",
                lift_applied=False,
                cache_hit=False,
                epistemic_status=EpistemicStatus.REFUSED.value,
                hypervisor_decision="REFUSE",
                ground_fingerprint=None,
                cost_vector=cost.to_dict(),
                result={"reason": str(exc)},
            )

        page_digests: list[str] = []
        if isinstance(self.page_space, DiskPageSpace):
            _, p_digs = self.page_space.put_blob(raw)
            page_digests = list(p_digs)
        elif len(raw) <= 4096:
            page_digests = [self.page_space.put_page(raw)]
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(latency_ms=elapsed_ms, bytes_moved=float(len(raw)))
        self._require_within_ceiling(hv, cost, "data_ground")
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen=f"admit:data_ground.{req_lens or 'multi_view'}",
            backend_used="python-exact",
            lift_applied=False,
            cache_hit=False,
            epistemic_status=EpistemicStatus.OBSERVED.value,
            hypervisor_decision="ALLOW",
            ground_fingerprint=env.raw_sha256,
            cost_vector=cost.to_dict(),
            result={
                "admitted_lenses": sorted(env.candidate_views.keys()),
                "byte_len": len(raw),
                "page_digests": page_digests,
                "raw_sha256": env.raw_sha256,
            },
        )

    # ------------------------------------------------------------------
    # Route 11: M9.1 Universal Shareable Key State Capsule Navigation
    # ------------------------------------------------------------------
    def _route_capsule_navigate(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        t0 = time.perf_counter()
        p = task.payload
        try:
            cap = KeyStateCapsule.from_dict(p["capsule"])
            raw_delta = p["delta_steps"]
            if isinstance(raw_delta, bool) or not isinstance(raw_delta, int):
                raise VLRouterError("capsule_navigate 'delta_steps' must be an integer (not bool).")
            delta_steps = raw_delta
            interp = str(p.get("interpreter", "auto"))
            nxt, nav = cap.navigate(delta_steps, interpreter=interp)
        except (CapsuleError, KeyError, TypeError, ValueError) as exc:
            raise VLRouterError(f"capsule_navigate failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(
            latency_ms=elapsed_ms,
            compute_ops=float(max(1, abs(delta_steps).bit_length())),
            bytes_moved=float(nav["wire_bytes"]),
        )
        dec = self._require_certified_allow(
            hv, task=task, ground_fingerprint=nxt.capsule_digest, cost=cost, label="capsule_navigate"
        )
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen=f"capsule:{cap.substrate}.{nav['interpreter_used']}",
            backend_used=str(nav["interpreter_used"]),
            lift_applied=True,
            cache_hit=False,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            hypervisor_decision=dec,
            ground_fingerprint=nxt.capsule_digest,
            cost_vector=cost.to_dict(),
            result={"capsule": nxt.to_dict(), "navigation": nav},
        )

    # ------------------------------------------------------------------
    # Route 12: M9.2 Real-Time Native Rust Streaming Structural Vision
    # ------------------------------------------------------------------
    def _route_stream_vision(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        t0 = time.perf_counter()
        p = task.payload
        stream_id = str(p.get("stream_id", "ir.stream"))

        def _req_i(val: Any, label: str, lo: int | None = None) -> int:
            if isinstance(val, bool) or not isinstance(val, int):
                raise VLRouterError(f"stream_vision {label!r} must be an integer (not bool).")
            if lo is not None and val < lo:
                raise VLRouterError(f"stream_vision {label!r} must be >= {lo}.")
            return val

        dim = _req_i(p.get("dimension", 64), "dimension", lo=1)
        win_sz = _req_i(p.get("window_size", 512), "window_size", lo=1)
        max_local = _req_i(p.get("max_local_bytes", self.external_bus.max_local_bytes), "max_local_bytes", lo=1)
        if max_local > self.external_bus.max_local_bytes:
            raise AuthorityRefusedError(
                f"stream_vision requested max_local_bytes={max_local} exceeds router/daemon ceiling "
                f"{self.external_bus.max_local_bytes}."
            )
        force_py = bool(p.get("force_python", False))
        try:
            obs = NativeStreamingVisionObserver(
                stream_id=stream_id,
                dimension=dim,
                window_size=win_sz,
                max_local_bytes=max_local,
                force_python=force_py,
            )
            if "space_id" in p:
                sid = str(p["space_id"])
                mount = self.external_bus.get_mount(sid)
                off = _req_i(p.get("offset", 0), "offset", lo=0)
                length = _req_i(p.get("length", mount.total_bytes - off), "length", lo=0)
                if off + length > mount.total_bytes:
                    raise VLRouterError(
                        f"stream_vision range [{off}, {off + length}) exceeds space {sid!r} ({mount.total_bytes} B)."
                    )
                req_chunk = _req_i(p.get("chunk_bytes", 16_384), "chunk_bytes", lo=1)
                chunk_sz = min(self.external_bus.max_local_bytes, max(win_sz, req_chunk))
                pos = off
                end = off + length
                last_rep = None
                while pos < end:
                    take = min(chunk_sz, end - pos)
                    raw, _ = self.external_bus.read_window(sid, pos, take)
                    last_rep = obs.ingest_chunk(raw, flush_partial=(pos + take >= end))
                    pos += take
                rep_dict = last_rep.to_dict() if last_rep is not None else obs.summary()
                backend = str(rep_dict.get("backend_used", "rust-vl-core"))
            else:
                if "data_b64" in p and p["data_b64"] is not None:
                    raw = base64.b64decode(str(p["data_b64"]).encode("ascii"), validate=True)
                elif "text" in p and p["text"] is not None:
                    raw = str(p["text"]).encode("utf-8")
                else:
                    raise VLRouterError("stream_vision requires 'space_id', 'data_b64', or 'text'.")
                rep = obs.ingest_chunk(raw)
                rep_dict = rep.to_dict()
                backend = rep.backend_used
            cap = obs.to_capsule()
        except (StreamVisionError, ExternalBusError, ValueError) as exc:
            raise VLRouterError(f"stream_vision failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(
            latency_ms=elapsed_ms,
            compute_ops=float(max(1, obs.total_bytes_seen)),
            bytes_moved=float(obs.resident_bytes),
        )
        self._require_within_ceiling(hv, cost, "stream_vision")
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen=f"vision:native_stream.{backend}",
            backend_used=backend,
            lift_applied=int(obs._meta[7]) > 0,
            cache_hit=False,
            epistemic_status=EpistemicStatus.OBSERVED.value,
            hypervisor_decision="ALLOW",
            ground_fingerprint=cap.capsule_digest,
            cost_vector=cost.to_dict(),
            result={"batch": rep_dict, "capsule": cap.to_dict(), "summary": obs.summary()},
        )

    # ------------------------------------------------------------------
    # Route 13: M9.3 Bounded-RAM Universal External Window Read
    # ------------------------------------------------------------------
    def _route_external_window(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        t0 = time.perf_counter()
        p = task.payload
        try:
            sid = str(p["space_id"])
            raw_off = p["offset"]
            raw_len = p["length"]
            if isinstance(raw_off, bool) or not isinstance(raw_off, int):
                raise VLRouterError("external_window 'offset' must be an integer (not bool).")
            if isinstance(raw_len, bool) or not isinstance(raw_len, int):
                raise VLRouterError("external_window 'length' must be an integer (not bool).")
            offset = raw_off
            length = raw_len
            raw, rcpt = self.external_bus.read_window(sid, offset, length)
            cap = rcpt.to_capsule()
        except (ExternalBusError, KeyError, TypeError, ValueError) as exc:
            raise VLRouterError(f"external_window failed: {exc}") from exc

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(
            latency_ms=elapsed_ms,
            compute_ops=float(max(1, length)),
            bytes_moved=float(length),
        )
        self._require_within_ceiling(hv, cost, "external_window")
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen="ext:bounded_window",
            backend_used="external-memory-bus",
            lift_applied=False,
            cache_hit=rcpt.cache_hit,
            epistemic_status=EpistemicStatus.OBSERVED.value,
            hypervisor_decision="ALLOW",
            ground_fingerprint=cap.capsule_digest,
            cost_vector=cost.to_dict(),
            result={
                "capsule": cap.to_dict(),
                "data_b64": base64.b64encode(raw).decode("ascii"),
                "window_receipt": rcpt.to_dict(),
            },
        )

    # ------------------------------------------------------------------
    # Route 14: M9.3 Active Path-Compute Dispatch (`E-CPU` + `VL-K`)
    # ------------------------------------------------------------------
    def _route_path_compute(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        t0 = time.perf_counter()
        p = task.payload
        pipeline_id = str(p.get("pipeline_id", f"ir-path:{task.task_id}"))
        if "hops" in p:
            hops = list(p["hops"])
        elif "path_op" in p:
            stage = {k: v for k, v in p.items() if k not in ("pipeline_id", "initial_input")}
            stage["op"] = str(p["path_op"])
            hops = [{"hop_id": "hop-0", "stage": stage}]
        else:
            raise VLRouterError("path_compute requires 'hops' or 'path_op'.")

        try:
            out = self.path_fabric.execute_pipeline(
                hops,
                pipeline_id=pipeline_id,
                initial_input=p.get("initial_input"),
            )
        except ExternalBusError as exc:
            raise VLRouterError(f"path_compute failed: {exc}") from exc

        ver = out["verification"]
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(
            latency_ms=elapsed_ms,
            compute_ops=float(max(1, ver["hops_verified"])),
            bytes_moved=float(ver["local_bytes_received"]),
        )
        dec = self._require_certified_allow(
            hv,
            task=task,
            ground_fingerprint=str(ver["receipt_digest"]),
            cost=cost,
            label="path_compute",
        )
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen=f"path:active_hops[{ver['hops_verified']}]",
            backend_used="active-path-fabric",
            lift_applied=ver["local_byte_ratio"] < 0.5,
            cache_hit=False,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            hypervisor_decision=dec,
            ground_fingerprint=str(ver["receipt_digest"]),
            cost_vector=cost.to_dict(),
            result=out,
        )

    # ------------------------------------------------------------------
    # Route 17: Stage 17 Internet-as-Dataset Virtual Intelligence (`vl.internet-vi.v1`)
    # ------------------------------------------------------------------
    def execute_internet_vi(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate bounds/SSRF policy and execute a lazy `adapters.intelligence.internet_vi` session."""
        if not isinstance(payload, Mapping):
            raise VLRouterError("internet_vi requires a JSON object.")

        def _req_bool(key: str, default: bool) -> bool:
            if key not in payload or payload[key] is None:
                return default
            val = payload[key]
            if type(val) is not bool:
                raise VLRouterError(f"internet_vi {key!r} must be a strict bool.")
            return val

        # Security policy gates (fail closed with AuthorityRefusedError -> HTTP 403)
        req_priv_dns = _req_bool("allow_private_dns_ips", False)
        if req_priv_dns:
            raise AuthorityRefusedError("Caller-supplied allow_private_dns_ips=True is forbidden on internet_vi.")
        if "tokenizer_path" in payload and payload["tokenizer_path"] is not None:
            raise AuthorityRefusedError(
                "Caller-supplied 'tokenizer_path' is forbidden on VLRouter/VLDaemon internet_vi."
            )

        if "allow_loopback" in payload and payload["allow_loopback"] is not None:
            req_lb = payload["allow_loopback"]
            if type(req_lb) is not bool:
                raise VLRouterError("internet_vi 'allow_loopback' must be a strict bool.")
            if req_lb and not self.allow_internet_vi_loopback:
                raise AuthorityRefusedError(
                    "Refused allow_loopback=True: loopback Internet-VI observation is disabled by router/daemon policy."
                )
            eff_loopback = req_lb
        else:
            eff_loopback = self.allow_internet_vi_loopback

        _ensure_workspace_on_path()
        from adapters.intelligence.internet_vi import (
            DEFAULT_LOOPBACK_HOSTS,
            DEFAULT_PUBLIC_ALLOWED_HOSTS,
            InternetVIError,
            run_internet_vi_session,
            verify_internet_vi_receipt,
        )

        base_hosts = (
            set(self.internet_vi_allowed_hosts)
            if self.internet_vi_allowed_hosts is not None
            else set(DEFAULT_PUBLIC_ALLOWED_HOSTS)
        )
        permitted_hosts = frozenset(base_hosts | set(DEFAULT_LOOPBACK_HOSTS)) if eff_loopback else frozenset(base_hosts)

        raw_ah = payload.get("allowed_hosts")
        if raw_ah is not None:
            if (
                isinstance(raw_ah, (str, bytes))
                or not isinstance(raw_ah, list)
                or len(raw_ah) == 0
                or any(type(h) is not str or not h.strip() for h in raw_ah)
            ):
                raise VLRouterError("internet_vi 'allowed_hosts' must be a non-empty list of non-empty hostnames.")
            req_hosts = tuple(h.strip().lower().strip("[]") for h in raw_ah)
            unauthorized = sorted({h for h in req_hosts if h not in permitted_hosts})
            if unauthorized:
                raise AuthorityRefusedError(
                    f"Refused caller attempt to widen internet_vi allowed_hosts with {unauthorized!r}."
                )
            eff_allowed_hosts: tuple[str, ...] = req_hosts
        else:
            eff_allowed_hosts = tuple(sorted(permitted_hosts))

        # Validate URLs & offline documents (strict cap <= MAX_INTERNET_VI_URLS)
        urls_list: list[str] | None = None
        if "urls" in payload and payload["urls"] is not None:
            raw_urls = payload["urls"]
            if isinstance(raw_urls, (str, bytes)) or not isinstance(raw_urls, Sequence):
                raise VLRouterError("internet_vi 'urls' must be a list of URL strings.")
            urls_list = list(raw_urls)
            if len(urls_list) == 0:
                raise VLRouterError("internet_vi 'urls' must be non-empty when provided.")
            if len(urls_list) > MAX_INTERNET_VI_URLS:
                raise VLRouterError(
                    f"internet_vi 'urls' count {len(urls_list)} exceeds maximum {MAX_INTERNET_VI_URLS}."
                )
            for idx, u in enumerate(urls_list):
                if type(u) is not str or not u.strip():
                    raise VLRouterError(f"internet_vi urls[{idx}] must be a non-empty string.")
            urls_list = [u.strip() for u in urls_list]

        offline_docs: dict[str, str] | None = None
        if "offline_documents" in payload and payload["offline_documents"] is not None:
            raw_off = payload["offline_documents"]
            if not isinstance(raw_off, Mapping) or len(raw_off) == 0:
                raise VLRouterError("internet_vi 'offline_documents' must be a non-empty JSON object.")
            if len(raw_off) > MAX_INTERNET_VI_URLS:
                raise VLRouterError(
                    f"internet_vi 'offline_documents' count {len(raw_off)} exceeds maximum {MAX_INTERNET_VI_URLS}."
                )
            offline_docs = {}
            for k, v in raw_off.items():
                if type(k) is not str or not k.strip():
                    raise VLRouterError("internet_vi offline_documents keys must be non-empty strings.")
                if type(v) is not str or not v.strip():
                    raise VLRouterError(f"internet_vi offline_documents[{k!r}] must be a non-empty string.")
                if len(v.encode("utf-8")) > MAX_INTERNET_VI_OFFLINE_DOC_BYTES:
                    raise VLRouterError(
                        f"internet_vi offline_documents[{k!r}] exceeds {MAX_INTERNET_VI_OFFLINE_DOC_BYTES} byte limit."
                    )
                offline_docs[k] = v

        total_sources = (len(urls_list) if urls_list else 0) + (len(offline_docs) if offline_docs else 0)
        if total_sources == 0:
            raise VLRouterError("internet_vi requires non-empty 'urls' or 'offline_documents'.")
        if total_sources > MAX_INTERNET_VI_URLS:
            raise VLRouterError(
                f"internet_vi total sources ({total_sources}) exceeds maximum {MAX_INTERNET_VI_URLS}."
            )

        # Bounded RAM and per-URL caps
        local_cap = max(1, min(self.external_bus.max_local_bytes, MAX_INTERNET_VI_LOCAL_BYTES))
        default_local = min(65_536, local_cap)
        max_local_bytes = _require_strict_int(
            payload.get("max_local_bytes", default_local),
            "internet_vi 'max_local_bytes'",
            lo=1,
            hi=local_cap,
        )
        default_per_url = min(16_384, MAX_INTERNET_VI_BYTES_PER_URL)
        max_bytes_per_url = _require_strict_int(
            payload.get("max_bytes_per_url", default_per_url),
            "internet_vi 'max_bytes_per_url'",
            lo=1,
            hi=MAX_INTERNET_VI_BYTES_PER_URL,
        )

        # Queries validation (accepts single `query` string and/or `queries` list)
        queries_list: list[str] = []
        if "query" in payload and payload["query"] is not None:
            q_one = payload["query"]
            if type(q_one) is not str or not q_one.strip():
                raise VLRouterError("internet_vi 'query' must be a non-empty string.")
            queries_list.append(q_one.strip())
        if "queries" in payload and payload["queries"] is not None:
            raw_qs = payload["queries"]
            if isinstance(raw_qs, (str, bytes)) or not isinstance(raw_qs, Sequence):
                raise VLRouterError("internet_vi 'queries' must be a list of non-empty strings.")
            for idx, q_item in enumerate(raw_qs):
                if type(q_item) is not str or not q_item.strip():
                    raise VLRouterError(f"internet_vi queries[{idx}] must be a non-empty string.")
                q_clean = q_item.strip()
                if q_clean not in queries_list:
                    queries_list.append(q_clean)
        if len(queries_list) > MAX_INTERNET_VI_QUERIES:
            raise VLRouterError(
                f"internet_vi queries count {len(queries_list)} exceeds maximum {MAX_INTERNET_VI_QUERIES}."
            )

        eval_queries_norm: list[tuple[str, str]] | None = None
        if "eval_queries" in payload and payload["eval_queries"] is not None:
            raw_eq = payload["eval_queries"]
            if isinstance(raw_eq, (str, bytes)) or not isinstance(raw_eq, Sequence) or len(raw_eq) > 32:
                raise VLRouterError("internet_vi 'eval_queries' must be a sequence of <= 32 [query, url] pairs.")
            eval_queries_norm = []
            for idx, pair in enumerate(raw_eq):
                if (
                    isinstance(pair, (str, bytes))
                    or not isinstance(pair, Sequence)
                    or len(pair) != 2
                    or type(pair[0]) is not str
                    or not pair[0].strip()
                    or type(pair[1]) is not str
                    or not pair[1].strip()
                ):
                    raise VLRouterError(f"internet_vi eval_queries[{idx}] must be a [non-empty str, non-empty str] pair.")
                eval_queries_norm.append((pair[0].strip(), pair[1].strip()))

        train = _req_bool("train", False)
        revalidate = _req_bool("revalidate", False)
        allow_drive_download = _req_bool("allow_drive_download", False)
        force_byte_fallback = _req_bool("force_byte_fallback", False)
        top_k = _require_strict_int(payload.get("top_k", 5), "internet_vi 'top_k'", lo=1, hi=64)
        seed = _require_strict_int(payload.get("seed", 1701), "internet_vi 'seed'")

        raw_timeout = payload.get("timeout_seconds", 15.0)
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or not math.isfinite(float(raw_timeout))
            or not (0.0 < float(raw_timeout) <= 60.0)
        ):
            raise VLRouterError("internet_vi 'timeout_seconds' must be a finite number in (0, 60].")
        timeout_seconds = float(raw_timeout)

        vi_session_id = payload.get("vi_session_id")
        if vi_session_id is not None:
            if type(vi_session_id) is not str or not vi_session_id.strip() or len(vi_session_id) > 128:
                raise VLRouterError("internet_vi 'vi_session_id' must be a non-empty string (<= 128 chars).")
            vi_session_id = vi_session_id.strip()

        try:
            res = run_internet_vi_session(
                urls=urls_list,
                offline_documents=offline_docs,
                queries=queries_list or None,
                eval_queries=eval_queries_norm,
                train=train,
                revalidate=revalidate,
                max_local_bytes=max_local_bytes,
                max_bytes_per_url=max_bytes_per_url,
                allowed_hosts=eff_allowed_hosts,
                allow_loopback=eff_loopback,
                allow_private_dns_ips=False,
                vi_session_id=vi_session_id,
                tokenizer_path=None,
                allow_drive_download=allow_drive_download,
                force_byte_fallback=force_byte_fallback,
                top_k=top_k,
                timeout_seconds=timeout_seconds,
                seed=seed,
            )
        except AuthorityRefusedError:
            raise
        except (InternetVIError, ValueError, TypeError) as exc:
            raise VLRouterError(f"internet_vi failed: {exc}") from exc

        receipt = res.get("receipt")
        ok, errs = verify_internet_vi_receipt(receipt)
        if not ok:
            raise AuthorityRefusedError(f"vl.internet-vi.v1 receipt verification failed: {errs}")
        if int(receipt["peak_resident_bytes"]) > max_local_bytes:
            raise AuthorityRefusedError(
                f"internet_vi peak_resident_bytes ({receipt['peak_resident_bytes']}) exceeded budget ({max_local_bytes})."
            )

        out = _sanitize_canonical(res)
        out["receipt"] = dict(receipt)
        out["status"] = "PASS"
        return out

    def _route_internet_vi(self, task: VLTask, resolved: str, hv: ReceiverHypervisor) -> VLRouteReceipt:
        t0 = time.perf_counter()
        out = self.execute_internet_vi(task.payload)
        rcpt = out["receipt"]
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        cost = NavigationCostVector(
            latency_ms=elapsed_ms,
            compute_ops=float(max(1, int(rcpt["tokens_indexed"]))),
            bytes_moved=float(int(rcpt["peak_resident_bytes"])),
        )
        dec = self._require_certified_allow(
            hv,
            task=task,
            ground_fingerprint=str(rcpt["receipt_digest"]),
            cost=cost,
            label="internet_vi",
        )
        return VLRouteReceipt(
            task_id=task.task_id,
            task_digest=task.task_digest,
            requested_kind=task.kind,
            resolved_kind=resolved,
            route_chosen=f"vi:internet.{rcpt['source_mode']}.{rcpt['tokenizer_kind']}",
            backend_used=f"internet-vi:{rcpt['tokenizer_kind']}",
            lift_applied=int(rcpt["mrr_after_ppm"]) >= int(rcpt["mrr_before_ppm"]) and int(rcpt["surgery_h1_after"]) == 0,
            cache_hit=int(rcpt["conditional_304_hits"]) > 0,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            hypervisor_decision=dec,
            ground_fingerprint=str(rcpt["receipt_digest"]),
            cost_vector=cost.to_dict(),
            result=out,
        )
