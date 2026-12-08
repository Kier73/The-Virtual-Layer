r"""Stage 17 Pillar 3 — Live `R-CPU-main` Physical-Signal Bridge into `The Virtual Layer`
(`adapters/ecosystem_bridge/rcpu_bridge.py`).

Dynamically discovers the sibling `R-CPU-main` repository (zero vendoring, zero mocks)
and wires its live physical-signal observation stack into `The Virtual Layer`:

1. **Rayleigh Uncertainty-Ball Refusal Geometry (`QAMRefusalGate`):**
   For complex baseband IQ observation $y = I + jQ \in \mathbb{C}$, uncertainty radius
   $\varepsilon = k \sigma \ge 0$ (Rayleigh 2D AWGN coverage $1 - e^{-k^2/2}$), quorum $q \ge 1$,
   constellation $\{q Q_k\}_{k=0}^3$, acceptance radius $R_{\text{acc}} > 0$, and null-conflict
   radius $R_{\text{null}} \ge 0$:
   $$m_{\text{acc}}(y, \varepsilon) = R_{\text{acc}} - \bigl(\min_k |y - q Q_k| + \varepsilon\bigr), \qquad
     m_{\text{null}}(y, \varepsilon) = (|y| - \varepsilon) - R_{\text{null}}.$$
   Admission requires exact source-label quorum ($|S_{\text{distinct}}| = q$) AND strict interior
   containment ($m_{\text{acc}} > 0 \land m_{\text{null}} > 0$). Whenever the Rayleigh ball touches or
   breaches a decision boundary ($m_{\text{acc}} \le 0$ or $m_{\text{null}} \le 0$), both
   `QAMRefusalGate` and `ReceiverHypervisor` fail closed (`REFUSE`, zero CAS/WAL mutation).

2. **Pilot Channel Equalization (`PilotChannelTracker` / `estimate_channel`):**
   $$\hat{h} = \frac{\sum_{k=1}^M \overline{x_k} y_k}{\sum_{k=1}^M |x_k|^2}, \qquad
     \hat{z} = \frac{y}{\hat{h}}, \qquad
     \varepsilon_{\text{eq}} = \frac{\varepsilon_n + \varepsilon_{h,\text{eff}} |\hat{z}|}{|\hat{h}| - \varepsilon_{h,\text{eff}}}.$$

3. **QPSK Acoustic Framing (`AcousticCaptureSubstrate` / WAV & Simulated Channels):**
   Phase-invariant matched-filter pilot sync + quadrature OLS demodulation + pilot equalization.

4. **ExternalMemoryBus Mount (`PhysicalSignalSpaceMount`):**
   Implements `vl.external_bus.ExternalSpaceMount` with deterministic 144-byte binary frames
   and bounded ring retention so physical IQ/acoustic streams are read strictly through
   `ExternalMemoryBus.read_window(...)` under `peak_resident_bytes <= max_local_bytes`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import sys
import threading
from typing import Any

from vl.authority import (
    AuthorityRefusedError,
    CasQuantumRegister,
    Ed25519QuorumCluster,
    EffectLedger,
    HypervisorVerdict,
    ReceiverHypervisor,
)
from vl.canonical import MAX_SAFE_INTEGER, domain_digest, validate_canonical_metadata_v1
from vl.external_bus import ExternalBusError, ExternalMemoryBus
from vl.ground import NavigationCostVector
from vl.signal import SIGNAL8_GROUND, Signal8Backend, SignalPhasorValue
from vl.triad import EpistemicStatus

# Fixed 144-byte deterministic binary layout per recorded physical observation frame:
#   magic(4s) version(H) gate_status(B) hv_decision(B)
#   signal8_coord(b) qpsk_idx(b) distinct_sources(H) flags(I)
#   symbol_tick(Q) monotonic_ns(Q)
#   raw_i(d) raw_q(d) phase_rad(d) magnitude(d) uncertainty_radius(d) rayleigh_margin(d)
#   observation_sha256(32s) verdict_sha256(32s)
SIGNAL_FRAME_MAGIC: bytes = b"RCPU"
SIGNAL_FRAME_VERSION: int = 1
SIGNAL_FRAME_STRUCT = struct.Struct("<4sHBBbbHIQQ6d32s32s")
SIGNAL_FRAME_BYTES: int = SIGNAL_FRAME_STRUCT.size  # 144 bytes

_GATE_STATUS_TO_CODE: dict[str, int] = {
    "AUTHORIZED": 1,
    "CONFLICT": 2,
    "INSUFFICIENT_QUORUM": 3,
}
_CODE_TO_GATE_STATUS: dict[int, str] = {v: k for k, v in _GATE_STATUS_TO_CODE.items()}

_HV_DECISION_TO_CODE: dict[str, int] = {
    "ALLOW": 1,
    "ESCALATE": 2,
    "REFUSE": 3,
}
_CODE_TO_HV_DECISION: dict[int, str] = {v: k for k, v in _HV_DECISION_TO_CODE.items()}

_QPSK_LABEL_TO_IDX: dict[str, int] = {"Q0": 0, "Q1": 1, "Q2": 2, "Q3": 3}
_IDX_TO_QPSK_LABEL: dict[int, str] = {v: k for k, v in _QPSK_LABEL_TO_IDX.items()}

_FLAG_ADMITTED: int = 1 << 0
_FLAG_EQUALIZED: int = 1 << 1
_FLAG_RAYLEIGH_BREACH: int = 1 << 2
_FLAG_IS_LIVE_CAPTURE: int = 1 << 3

_RCPU_REPO_ROOT: Path | None = None
_RCPU_MOD: Any | None = None


class RCPUBridgeError(ValueError):
    """Fail-closed configuration, discovery, or framing error in `rcpu_bridge`."""


# ============================================================================
# 1. Dynamic Discovery & Live Import of `R-CPU-main`
# ============================================================================


def discover_rcpu_repo(explicit_root: str | Path | None = None) -> Path:
    """Dynamically locate the sibling `R-CPU-main` repository containing `rcpu/__init__.py`."""
    candidates: list[Path] = []
    if explicit_root is not None:
        candidates.append(Path(explicit_root))
    env_root = os.environ.get("RCPU_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    here = Path(__file__).resolve()
    # Layout: <VL-E>/The Virtual Layer/adapters/ecosystem_bridge/rcpu_bridge.py
    for idx in (3, 2, 4):
        if len(here.parents) > idx:
            candidates.append(here.parents[idx] / "R-CPU-main")
            candidates.append(here.parents[idx] / "R-CPU")

    for cand in candidates:
        resolved = cand.resolve()
        if (resolved / "rcpu" / "__init__.py").is_file():
            return resolved
    raise ImportError(
        "Unable to discover sibling R-CPU-main repository (set RCPU_ROOT or place R-CPU-main beside The Virtual Layer)."
    )


def load_rcpu_module(explicit_root: str | Path | None = None) -> tuple[Path, Any]:
    """Import the live `rcpu` package from `R-CPU-main` (never mocked or vendored)."""
    global _RCPU_REPO_ROOT, _RCPU_MOD
    if explicit_root is None and _RCPU_MOD is not None and _RCPU_REPO_ROOT is not None:
        return _RCPU_REPO_ROOT, _RCPU_MOD

    repo_root = discover_rcpu_repo(explicit_root)
    repo_str = str(repo_root)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    import importlib

    mod = importlib.import_module("rcpu")
    mod_file = Path(getattr(mod, "__file__", "")).resolve()
    try:
        mod_file.relative_to(repo_root)
    except ValueError as exc:
        raise RCPUBridgeError(
            f"Imported rcpu module {mod_file} does not reside inside discovered repo {repo_root}"
        ) from exc

    if explicit_root is None:
        _RCPU_REPO_ROOT = repo_root
        _RCPU_MOD = mod
    return repo_root, mod


def rcpu_runtime_info(explicit_root: str | Path | None = None) -> dict[str, Any]:
    """Return discovery metadata and live symbol table checks for `R-CPU-main`."""
    repo_root, mod = load_rcpu_module(explicit_root)
    wav_dir = repo_root / "artifacts" / "empirical_acoustic"
    wav_files = sorted(p.name for p in wav_dir.glob("*.wav")) if wav_dir.is_dir() else []
    return {
        "available": True,
        "repo_root": str(repo_root),
        "module_file": str(Path(mod.__file__).resolve()),
        "has_signal8": hasattr(mod, "signal8_components"),
        "has_qam_gate": hasattr(mod, "QAMRefusalGate"),
        "has_pilot_tracker": hasattr(mod, "PilotChannelTracker"),
        "has_acoustic_substrate": hasattr(mod, "AcousticCaptureSubstrate"),
        "has_vl_authority_bridge": hasattr(mod, "VirtualLayerAuthorityBridge"),
        "empirical_acoustic_wavs": wav_files,
    }


def _require_non_bool_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if type(val) is not int:
        raise RCPUBridgeError(f"{name} must be a strict int (not {type(val).__name__}).")
    if lo is not None and val < lo:
        raise RCPUBridgeError(f"{name} must be >= {lo}, got {val}.")
    if hi is not None and val > hi:
        raise RCPUBridgeError(f"{name} must be <= {hi}, got {val}.")
    return val


def _require_finite_float(val: Any, name: str, *, lo: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise RCPUBridgeError(f"{name} must be a finite real number (not {type(val).__name__}).")
    f = float(val)
    if not math.isfinite(f):
        raise RCPUBridgeError(f"{name} must be finite, got {val!r}.")
    if lo is not None and f < lo:
        raise RCPUBridgeError(f"{name} must be >= {lo}, got {f}.")
    return f


def _scale_ppm(value: float, *, clamp_abs: int = MAX_SAFE_INTEGER) -> int:
    """Convert a finite float to integer parts-per-million for zero-float canonical receipts."""
    if not math.isfinite(value):
        raise RCPUBridgeError(f"Cannot convert non-finite float {value!r} to ppm.")
    scaled = int(round(value * 1_000_000.0))
    if abs(scaled) > clamp_abs:
        return clamp_abs if scaled > 0 else -clamp_abs
    return scaled


# ============================================================================
# 2. Rayleigh Ball Geometry & R-CPU -> ReceiverHypervisor Authority Bridge
# ============================================================================


@dataclass(frozen=True)
class RayleighBallAnalysis:
    """Exact Euclidean Rayleigh uncertainty-ball margin analysis against QPSK decision boundaries."""

    nearest_symbol: str
    nearest_distance: float
    uncertainty_radius: float
    acceptance_radius: float
    null_conflict_radius: float
    sample_magnitude: float
    rayleigh_sum: float
    rayleigh_margin: float
    null_margin: float
    quorum_observed: int
    quorum_expected: int
    ball_breaches_acceptance: bool
    ball_intersects_null: bool
    quorum_valid: bool

    @property
    def is_strictly_interior(self) -> bool:
        return self.quorum_valid and (not self.ball_breaches_acceptance) and (not self.ball_intersects_null)


def analyze_rayleigh_ball(obs: Any, gate: Any) -> RayleighBallAnalysis:
    r"""Compute exact Rayleigh ball boundary margins:
    $m_{\text{acc}} = R_{\text{acc}} - (\min_k |y - q Q_k| + \varepsilon)$ and
    $m_{\text{null}} = (|y| - \varepsilon) - R_{\text{null}}$.
    """
    sample = obs.complex_sample
    mag = abs(sample)
    eps = float(obs.uncertainty_radius)

    nearest_label = ""
    nearest_dist = math.inf
    for label, target in sorted(gate.target_constellation.items()):
        dist = abs(sample - target)
        if dist < nearest_dist:
            nearest_dist = dist
            nearest_label = label

    rayleigh_sum = nearest_dist + eps
    rayleigh_margin = float(gate.acceptance_radius) - rayleigh_sum
    null_margin = (mag - eps) - float(gate.null_conflict_radius)
    quorum_obs = len(obs.distinct_sources)
    quorum_exp = int(gate.expected_quorum)

    return RayleighBallAnalysis(
        nearest_symbol=nearest_label,
        nearest_distance=nearest_dist,
        uncertainty_radius=eps,
        acceptance_radius=float(gate.acceptance_radius),
        null_conflict_radius=float(gate.null_conflict_radius),
        sample_magnitude=mag,
        rayleigh_sum=rayleigh_sum,
        rayleigh_margin=rayleigh_margin,
        null_margin=null_margin,
        quorum_observed=quorum_obs,
        quorum_expected=quorum_exp,
        ball_breaches_acceptance=(rayleigh_margin <= 0.0),
        ball_intersects_null=(null_margin <= 0.0),
        quorum_valid=(quorum_obs == quorum_exp),
    )


@dataclass(frozen=True)
class RCPUAdmissionOutcome:
    """Unified result of gating an R-CPU observation through Signal8 + ReceiverHypervisor + optional Tier-4 CAS."""

    admitted: bool
    stage: str
    reason: str
    observation: Any
    gate_decision: Any
    rayleigh: RayleighBallAnalysis
    hypervisor_verdict: HypervisorVerdict
    signal8: Any | None = None
    signal8_coordinate: int | None = None
    decoded_symbol: str | None = None
    tier4_receipt: Any | None = None

    def to_canonical_receipt(self) -> dict[str, Any]:
        """Emit a strict zero-float `canonical-metadata-v1` receipt for this admission decision."""
        body: dict[str, Any] = {
            "admitted": self.admitted,
            "decoded_symbol": self.decoded_symbol,
            "domain": str(self.observation.domain),
            "gate_status": str(self.gate_decision.status.value),
            "hypervisor_decision": str(self.hypervisor_verdict.decision),
            "hypervisor_verdict_digest": str(self.hypervisor_verdict.receipt_digest),
            "null_margin_ppm": _scale_ppm(self.rayleigh.null_margin),
            "observation_digest": str(self.observation.digest()),
            "quorum_expected": int(self.rayleigh.quorum_expected),
            "quorum_observed": int(self.rayleigh.quorum_observed),
            "rayleigh_margin_ppm": _scale_ppm(self.rayleigh.rayleigh_margin),
            "reason": str(self.reason),
            "schema": "vl.rcpu-observation.v1",
            "signal8_coordinate": self.signal8_coordinate,
            "stage": str(self.stage),
            "symbol_tick": int(self.observation.symbol_tick),
            "uncertainty_radius_ppm": _scale_ppm(self.rayleigh.uncertainty_radius),
        }
        validate_canonical_metadata_v1(body)
        return {**body, "receipt_digest": domain_digest("vl.rcpu-observation.v1", body)}


class RCPUHypervisorBridge:
    r"""Fail-closed physical-signal admission bridge wiring `R-CPU-main` into `The Virtual Layer`.

    Enforces:
    1. Exact Rayleigh uncertainty-ball containment: $|y - q Q_k| + \varepsilon < R_{\text{acc}}$
       and $|y| - \varepsilon > R_{\text{null}}$ via live `rcpu.QAMRefusalGate`.
    2. Deferred-decode `Signal8` unit-phasor projection and Voronoi sector non-ambiguity via
       live `rcpu.signal8_components` + `vl.signal.Signal8Backend`.
    3. Receiver-owned authority gating via `vl.authority.ReceiverHypervisor`: any Rayleigh ball
       breach, null-zone intersection, quorum failure, or Signal8 ambiguity produces an explicit
       `HypervisorVerdict(decision="REFUSE", ...)` (fail closed!) with zero CAS/WAL state mutation.
    4. Optional durable Tier-4 WAL + CAS + RFC 8032 Ed25519 quorum commit via live
       `rcpu.VirtualLayerAuthorityBridge`.
    """

    def __init__(
        self,
        *,
        expected_quorum: int = 2,
        acceptance_radius: float = 0.45,
        null_conflict_radius: float = 0.55,
        observer: int = 1,
        hypervisor: ReceiverHypervisor | None = None,
        ground_fingerprint: str | None = None,
        effect_ledger: EffectLedger | None = None,
        cas_register: CasQuantumRegister | None = None,
        quorum: Ed25519QuorumCluster | None = None,
        lineage_id: str = "vl.rcpu.bridge.v1",
        margin_escalate_threshold: float = 0.0,
        repo_root: str | Path | None = None,
    ) -> None:
        _, rcpu = load_rcpu_module(repo_root)
        self._rcpu = rcpu

        _require_non_bool_int(expected_quorum, "expected_quorum", lo=1)
        _require_finite_float(acceptance_radius, "acceptance_radius", lo=1e-12)
        _require_finite_float(null_conflict_radius, "null_conflict_radius", lo=0.0)
        _require_non_bool_int(observer, "observer")
        if observer not in (1, 3, 5, 7):
            raise RCPUBridgeError(f"observer must be in (1, 3, 5, 7), got {observer!r}.")
        _require_finite_float(margin_escalate_threshold, "margin_escalate_threshold", lo=0.0)

        self.gate = rcpu.QAMRefusalGate(
            expected_quorum=expected_quorum,
            acceptance_radius=float(acceptance_radius),
            null_conflict_radius=float(null_conflict_radius),
        )
        self.observer = observer
        self.signal_backend = Signal8Backend()
        self.ground_fingerprint = ground_fingerprint or SIGNAL8_GROUND.fingerprint
        self.lineage_id = lineage_id
        self.margin_escalate_threshold = float(margin_escalate_threshold)

        if hypervisor is None:
            self.hypervisor = ReceiverHypervisor(
                cost_ceiling=NavigationCostVector(
                    latency_ms=1000.0,
                    compute_ops=100_000.0,
                    bytes_moved=1024 * 1024.0,
                    verification_ops=10_000.0,
                    probe_count=1000.0,
                    fallback_risk=0.25,
                ),
                admitted_ground_fingerprints={self.ground_fingerprint},
            )
        else:
            self.hypervisor = hypervisor

        self.effect_ledger = effect_ledger
        self.cas_register = cas_register
        self.quorum = quorum
        self._tier4_bridge: Any | None = None
        if effect_ledger is not None and cas_register is not None:
            self._tier4_bridge = rcpu.VirtualLayerAuthorityBridge(
                gate=self.gate,
                hypervisor=self.hypervisor,
                effect_ledger=effect_ledger,
                cas_register=cas_register,
                ground_fingerprint=self.ground_fingerprint,
                lineage_id=lineage_id,
                quorum=quorum,
                signal_phasor_type=SignalPhasorValue,
                signal_backend=self.signal_backend,
                observer=observer,
            )
        elif effect_ledger is not None or cas_register is not None:
            raise RCPUBridgeError("Both effect_ledger and cas_register must be supplied together for Tier-4 commits.")

        self._lock = threading.RLock()
        self._admitted_count: int = 0
        self._refused_count: int = 0
        self._rayleigh_breach_count: int = 0

    @property
    def tier4_bridge(self) -> Any | None:
        return self._tier4_bridge

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "admitted_count": self._admitted_count,
                "rayleigh_breach_count": self._rayleigh_breach_count,
                "refused_count": self._refused_count,
            }

    def admit_observation(
        self,
        obs: Any,
        *,
        target_register: str = "signal_rx",
        epistemic_status: EpistemicStatus = EpistemicStatus.CERTIFIED_GROUND,
        cost: NavigationCostVector | None = None,
        phase_error_bound: float | None = None,
        ambiguous_margin: bool = False,
        expected_epoch: int | None = None,
        expected_predecessor_digest: str | None = None,
        proposer_id: str | None = None,
        participating_voters: Sequence[str] | None = None,
        quorum_term: int = 1,
    ) -> RCPUAdmissionOutcome:
        """Evaluate an R-CPU `PhysicalObservation` with strict fail-closed refusal on Rayleigh ball breach."""
        rcpu = self._rcpu
        if not isinstance(obs, rcpu.PhysicalObservation):
            raise RCPUBridgeError(f"obs must be an rcpu.PhysicalObservation, got {type(obs).__name__}.")
        if not isinstance(epistemic_status, EpistemicStatus):
            raise RCPUBridgeError(f"epistemic_status must be EpistemicStatus, got {type(epistemic_status).__name__}.")

        eff_cost = cost if cost is not None else NavigationCostVector(latency_ms=1.0, compute_ops=10.0, probe_count=1.0)
        obs_digest = obs.digest()
        proposal_id = f"{self.lineage_id}:{target_register}:{obs.domain}:{obs.symbol_tick}:{obs_digest[:16]}"

        # 1. Exact Rayleigh ball boundary analysis + live QAMRefusalGate evaluation.
        rayleigh = analyze_rayleigh_ball(obs, self.gate)
        decision = self.gate.evaluate(obs)
        gate_authorized = decision.status == rcpu.DecisionStatus.AUTHORIZED and decision.decoded_symbol is not None

        if (not gate_authorized) or (not rayleigh.is_strictly_interior):
            # Fail closed: Rayleigh ball breach / null-zone / quorum failure MUST produce REFUSE
            # in ReceiverHypervisor and NEVER mutate CAS or WAL.
            verdict = self.hypervisor.evaluate(
                proposal_id=proposal_id,
                ground_fingerprint=self.ground_fingerprint,
                epistemic_status=EpistemicStatus.REFUSED,
                cost=eff_cost,
                ambiguous_margin=False,
            )
            tier4_rcpt = None
            if self._tier4_bridge is not None:
                tier4_rcpt = self._tier4_bridge.admit_observation(
                    obs,
                    target_register=target_register,
                    epistemic_status=EpistemicStatus.REFUSED,
                    cost=eff_cost,
                    phase_error_bound=phase_error_bound,
                )
            with self._lock:
                self._refused_count += 1
                if rayleigh.ball_breaches_acceptance or rayleigh.ball_intersects_null:
                    self._rayleigh_breach_count += 1
            reason = decision.reason if not gate_authorized else "rayleigh_boundary_breach_refused"
            return RCPUAdmissionOutcome(
                admitted=False,
                stage="signal_gate_refused",
                reason=reason,
                observation=obs,
                gate_decision=decision,
                rayleigh=rayleigh,
                hypervisor_verdict=verdict,
                signal8=None,
                signal8_coordinate=None,
                decoded_symbol=None,
                tier4_receipt=tier4_rcpt,
            )

        decoded_symbol = str(decision.decoded_symbol)
        base_coord = rcpu.qpsk_symbol_to_signal8_coordinate(decoded_symbol)
        expected_coord = (self.observer * base_coord) % 8

        # 2. Live Signal8 phasor projection + VL Signal8Backend Voronoi check.
        try:
            s8_comp = rcpu.signal8_components(
                obs,
                phase_error_bound=phase_error_bound,
                observer=self.observer,
            )
            phasor_val = s8_comp.to_virtual_layer_value(SignalPhasorValue)
            observed_coord = self.signal_backend.observe_symbol(phasor_val)
        except Exception as exc:
            verdict = self.hypervisor.evaluate(
                proposal_id=proposal_id,
                ground_fingerprint=self.ground_fingerprint,
                epistemic_status=EpistemicStatus.REFUSED,
                cost=eff_cost,
                ambiguous_margin=False,
            )
            with self._lock:
                self._refused_count += 1
            return RCPUAdmissionOutcome(
                admitted=False,
                stage="signal8_refused",
                reason=f"signal8_refused: {exc}",
                observation=obs,
                gate_decision=decision,
                rayleigh=rayleigh,
                hypervisor_verdict=verdict,
                signal8=None,
                signal8_coordinate=None,
                decoded_symbol=None,
                tier4_receipt=None,
            )

        if observed_coord != expected_coord:
            verdict = self.hypervisor.evaluate(
                proposal_id=proposal_id,
                ground_fingerprint=self.ground_fingerprint,
                epistemic_status=EpistemicStatus.REFUSED,
                cost=eff_cost,
                ambiguous_margin=False,
            )
            with self._lock:
                self._refused_count += 1
            return RCPUAdmissionOutcome(
                admitted=False,
                stage="signal8_refused",
                reason=f"signal8_coordinate_mismatch: observed={observed_coord}, expected={expected_coord}",
                observation=obs,
                gate_decision=decision,
                rayleigh=rayleigh,
                hypervisor_verdict=verdict,
                signal8=s8_comp,
                signal8_coordinate=observed_coord,
                decoded_symbol=None,
                tier4_receipt=None,
            )

        # 3. Live ReceiverHypervisor evaluation (epistemic ground + cost ceiling + near-boundary escalation).
        tight_margin = self.margin_escalate_threshold > 0.0 and rayleigh.rayleigh_margin < self.margin_escalate_threshold
        eff_ambiguous = bool(ambiguous_margin or tight_margin)
        verdict = self.hypervisor.evaluate(
            proposal_id=proposal_id,
            ground_fingerprint=self.ground_fingerprint,
            epistemic_status=epistemic_status,
            cost=eff_cost,
            ambiguous_margin=eff_ambiguous,
        )
        if verdict.decision != "ALLOW":
            with self._lock:
                self._refused_count += 1
            return RCPUAdmissionOutcome(
                admitted=False,
                stage="hypervisor_refused",
                reason=f"{verdict.decision}: {verdict.reason}",
                observation=obs,
                gate_decision=decision,
                rayleigh=rayleigh,
                hypervisor_verdict=verdict,
                signal8=s8_comp,
                signal8_coordinate=observed_coord,
                decoded_symbol=None,
                tier4_receipt=None,
            )

        # 4. Optional durable Tier-4 WAL + CAS + Ed25519 Quorum execution via live VirtualLayerAuthorityBridge.
        tier4_rcpt = None
        stage_name = "admitted"
        if self._tier4_bridge is not None:
            tier4_rcpt = self._tier4_bridge.admit_observation(
                obs,
                target_register=target_register,
                epistemic_status=epistemic_status,
                cost=eff_cost,
                phase_error_bound=phase_error_bound,
                ambiguous_margin=eff_ambiguous,
                expected_epoch=expected_epoch,
                expected_predecessor_digest=expected_predecessor_digest,
                proposer_id=proposer_id,
                participating_voters=participating_voters,
                quorum_term=quorum_term,
            )
            if isinstance(tier4_rcpt, rcpu.Tier4RefusalReceipt):
                with self._lock:
                    self._refused_count += 1
                return RCPUAdmissionOutcome(
                    admitted=False,
                    stage=str(tier4_rcpt.stage),
                    reason=str(tier4_rcpt.reason),
                    observation=obs,
                    gate_decision=decision,
                    rayleigh=rayleigh,
                    hypervisor_verdict=verdict,
                    signal8=s8_comp,
                    signal8_coordinate=observed_coord,
                    decoded_symbol=None,
                    tier4_receipt=tier4_rcpt,
                )
            stage_name = str(tier4_rcpt.stage)

        with self._lock:
            self._admitted_count += 1
        return RCPUAdmissionOutcome(
            admitted=True,
            stage=stage_name,
            reason="admitted_signal8_and_hypervisor",
            observation=obs,
            gate_decision=decision,
            rayleigh=rayleigh,
            hypervisor_verdict=verdict,
            signal8=s8_comp,
            signal8_coordinate=observed_coord,
            decoded_symbol=decoded_symbol,
            tier4_receipt=tier4_rcpt,
        )


# ============================================================================
# 3. Pilot Equalizer & QPSK Acoustic Framing Helpers (Live R-CPU Stack)
# ============================================================================


def create_pilot_equalizer(
    *,
    window_size: int = 8,
    min_pilots: int = 2,
    uncertainty_sigma: float = 3.0,
    drift_margin_per_tick: float = 0.0,
    min_channel_gain: float = 1e-6,
    repo_root: str | Path | None = None,
) -> Any:
    """Instantiate a live `rcpu.PilotChannelTracker` for sliding-window complex channel equalization."""
    _, rcpu = load_rcpu_module(repo_root)
    return rcpu.PilotChannelTracker(
        window_size=window_size,
        min_pilots=min_pilots,
        uncertainty_sigma=uncertainty_sigma,
        drift_margin_per_tick=drift_margin_per_tick,
        min_channel_gain=min_channel_gain,
    )


def build_acoustic_qpsk_substrate(
    payload_symbols: Sequence[str],
    *,
    carrier_hz: float = 4_000.0,
    sample_rate_hz: int = 48_000,
    symbol_duration_s: float = 0.04,
    amplitude: float = 0.35,
    delay_samples: int = 120,
    gain: float = 0.8,
    echo_delay_samples: int = 0,
    echo_gain: float = 0.0,
    noise_std: float = 0.005,
    seed: int = 42,
    domain_name: str = "acoustic.qpsk.vl",
    contributing_sources: tuple[str, ...] = ("acoustic.rx",),
    repo_root: str | Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Synthesize a framed QPSK acoustic waveform, pass through a channel, sync pilots, and calibrate."""
    _, rcpu = load_rcpu_module(repo_root)
    cfg = rcpu.AcousticFrameConfig(
        carrier_hz=carrier_hz,
        sample_rate_hz=sample_rate_hz,
        symbol_duration_s=symbol_duration_s,
        amplitude=amplitude,
        expected_quorum=len(contributing_sources),
    )
    tx = rcpu.generate_framed_qpsk_samples(payload_symbols, cfg)
    rx = rcpu.simulate_acoustic_channel(
        tx,
        delay_samples=delay_samples,
        gain=gain,
        echo_delay_samples=echo_delay_samples,
        echo_gain=echo_gain,
        noise_std=noise_std,
        seed=seed,
    )
    substrate = rcpu.AcousticCaptureSubstrate(
        rx,
        payload_count=len(payload_symbols),
        config=cfg,
        domain_name=domain_name,
        contributing_sources=contributing_sources,
        interface="vl-acoustic-sim",
        is_live_capture=False,
        sync_to_pilots=True,
    )
    cal = substrate.calibrate()
    return substrate, cal


def load_empirical_acoustic_wav(
    wav_filename: str,
    *,
    payload_count: int = 4,
    carrier_hz: float = 18_000.0,
    symbol_duration_s: float = 0.08,
    core_trim_fraction: float = 0.28,
    repo_root: str | Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load and calibrate one of `R-CPU-main`'s real recorded empirical WAV captures."""
    root, rcpu = load_rcpu_module(repo_root)
    wav_path = root / "artifacts" / "empirical_acoustic" / wav_filename
    if not wav_path.is_file():
        raise RCPUBridgeError(f"Empirical acoustic WAV artifact not found: {wav_path}")
    cfg = rcpu.AcousticFrameConfig(
        carrier_hz=carrier_hz,
        sample_rate_hz=48_000,
        symbol_duration_s=symbol_duration_s,
        core_trim_fraction=core_trim_fraction,
        expected_quorum=1,
    )
    substrate = rcpu.load_acoustic_wav_substrate(
        wav_path,
        payload_count=payload_count,
        config=cfg,
        domain_name=f"acoustic.empirical.{wav_path.stem}",
        contributing_sources=("acoustic.empirical.mic",),
    )
    cal = substrate.calibrate()
    return substrate, cal


# ============================================================================
# 4. `PhysicalSignalSpaceMount` — ExternalMemoryBus Mount for Physical Signals
# ============================================================================


def pack_signal_frame(outcome: RCPUAdmissionOutcome) -> bytes:
    """Pack an `RCPUAdmissionOutcome` into an exact 144-byte deterministic binary frame."""
    obs = outcome.observation
    status_code = _GATE_STATUS_TO_CODE.get(outcome.gate_decision.status.value, 2)
    hv_code = _HV_DECISION_TO_CODE.get(outcome.hypervisor_verdict.decision, 3)
    s8_coord = -1 if outcome.signal8_coordinate is None else int(outcome.signal8_coordinate)
    qpsk_idx = -1 if outcome.decoded_symbol is None else _QPSK_LABEL_TO_IDX.get(outcome.decoded_symbol, -1)

    meta = obs.metadata if isinstance(obs.metadata, Mapping) else {}
    flags = 0
    if outcome.admitted:
        flags |= _FLAG_ADMITTED
    if bool(meta.get("equalized", False)):
        flags |= _FLAG_EQUALIZED
    if outcome.rayleigh.ball_breaches_acceptance or outcome.rayleigh.ball_intersects_null:
        flags |= _FLAG_RAYLEIGH_BREACH
    if bool(meta.get("is_live_capture", False)):
        flags |= _FLAG_IS_LIVE_CAPTURE

    obs_sha = bytes.fromhex(obs.digest())
    verdict_sha = bytes.fromhex(outcome.hypervisor_verdict.receipt_digest)
    return SIGNAL_FRAME_STRUCT.pack(
        SIGNAL_FRAME_MAGIC,
        SIGNAL_FRAME_VERSION,
        status_code,
        hv_code,
        s8_coord,
        qpsk_idx,
        len(obs.distinct_sources),
        flags,
        int(obs.symbol_tick),
        int(obs.monotonic_ns),
        float(obs.raw_i),
        float(obs.raw_q),
        float(obs.phase_rad),
        float(obs.magnitude),
        float(obs.uncertainty_radius),
        float(outcome.rayleigh.rayleigh_margin),
        obs_sha,
        verdict_sha,
    )


def unpack_signal_frame(raw: bytes) -> dict[str, Any]:
    """Decode one 144-byte binary frame read from `ExternalMemoryBus.read_window(...)`."""
    if not isinstance(raw, (bytes, bytearray, memoryview)) or len(raw) != SIGNAL_FRAME_BYTES:
        raise RCPUBridgeError(
            f"PhysicalSignalSpaceMount frame must be exactly {SIGNAL_FRAME_BYTES} bytes, got {len(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else type(raw).__name__}."
        )
    (
        magic,
        version,
        status_code,
        hv_code,
        s8_coord,
        qpsk_idx,
        distinct_sources,
        flags,
        symbol_tick,
        monotonic_ns,
        raw_i,
        raw_q,
        phase_rad,
        magnitude,
        uncertainty_radius,
        rayleigh_margin,
        obs_sha,
        verdict_sha,
    ) = SIGNAL_FRAME_STRUCT.unpack(raw)
    if magic != SIGNAL_FRAME_MAGIC or version != SIGNAL_FRAME_VERSION:
        raise RCPUBridgeError(f"Invalid RCPU signal frame header: magic={magic!r}, version={version}.")
    return {
        "admitted": bool(flags & _FLAG_ADMITTED),
        "decoded_symbol": _IDX_TO_QPSK_LABEL.get(qpsk_idx),
        "distinct_sources": int(distinct_sources),
        "equalized": bool(flags & _FLAG_EQUALIZED),
        "gate_status": _CODE_TO_GATE_STATUS.get(status_code, "CONFLICT"),
        "hypervisor_decision": _CODE_TO_HV_DECISION.get(hv_code, "REFUSE"),
        "is_live_capture": bool(flags & _FLAG_IS_LIVE_CAPTURE),
        "magnitude": float(magnitude),
        "monotonic_ns": int(monotonic_ns),
        "observation_digest": obs_sha.hex(),
        "phase_rad": float(phase_rad),
        "raw_i": float(raw_i),
        "raw_q": float(raw_q),
        "rayleigh_breach": bool(flags & _FLAG_RAYLEIGH_BREACH),
        "rayleigh_margin": float(rayleigh_margin),
        "signal8_coordinate": None if s8_coord < 0 else int(s8_coord),
        "symbol_tick": int(symbol_tick),
        "uncertainty_radius": float(uncertainty_radius),
        "verdict_digest": verdict_sha.hex(),
    }


class PhysicalSignalSpaceMount:
    r"""Bounded-ring `vl.external_bus.ExternalSpaceMount` backed by live `R-CPU-main` observations.

    Exposes gated physical IQ/acoustic observations to `ExternalMemoryBus` as fixed 144-byte
    deterministic binary frames while enforcing bounded local retention:
    $$\texttt{retained\_bytes}(t) \le \texttt{max\_retained\_frames} \cdot 144 \;\le\; B_{\text{ring}}, \qquad
      \texttt{total\_bytes}(t) = N_{\text{ingested}}(t) \cdot 144.$$
    """

    def __init__(
        self,
        space_id: str,
        bridge: RCPUHypervisorBridge,
        *,
        domain_name: str = "sim.iq",
        equalizer: Any | None = None,
        max_retained_frames: int = 256,
    ) -> None:
        if not isinstance(space_id, str) or not space_id.strip():
            raise RCPUBridgeError("PhysicalSignalSpaceMount space_id must be a non-empty string.")
        if not isinstance(bridge, RCPUHypervisorBridge):
            raise RCPUBridgeError("bridge must be an RCPUHypervisorBridge.")
        _require_non_bool_int(max_retained_frames, "max_retained_frames", lo=1)

        self._space_id = space_id
        self._bridge = bridge
        self._domain_name = str(domain_name)
        self._equalizer = equalizer
        self._max_retained_frames = max_retained_frames
        self._lock = threading.RLock()
        self._ring = bytearray(max_retained_frames * SIGNAL_FRAME_BYTES)
        self._total_frames: int = 0
        self._retained_frames: int = 0
        self._outcomes: dict[int, RCPUAdmissionOutcome] = {}

    # --- ExternalSpaceMount Protocol ---

    @property
    def space_id(self) -> str:
        return self._space_id

    @property
    def locator(self) -> str:
        return f"rcpu://{self._domain_name}/{self._space_id}"

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_frames * SIGNAL_FRAME_BYTES

    @property
    def total_frames(self) -> int:
        with self._lock:
            return self._total_frames

    @property
    def retained_bytes(self) -> int:
        with self._lock:
            return self._retained_frames * SIGNAL_FRAME_BYTES

    @property
    def frame_size_bytes(self) -> int:
        return SIGNAL_FRAME_BYTES

    @property
    def bridge(self) -> RCPUHypervisorBridge:
        return self._bridge

    def read_raw_window(self, offset: int, length: int) -> bytes:
        with self._lock:
            if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                raise ExternalBusError("PhysicalSignalSpaceMount offset must be a non-negative integer.")
            if isinstance(length, bool) or not isinstance(length, int) or length < 0:
                raise ExternalBusError("PhysicalSignalSpaceMount length must be a non-negative integer.")
            total = self._total_frames * SIGNAL_FRAME_BYTES
            if offset + length > total:
                raise ExternalBusError(
                    f"Range [{offset}, {offset + length}) exceeds PhysicalSignalSpaceMount head {total}."
                )
            if length == 0:
                return b""
            retained_start_frame = self._total_frames - self._retained_frames
            retained_start_byte = retained_start_frame * SIGNAL_FRAME_BYTES
            if offset < retained_start_byte:
                raise ExternalBusError(
                    f"Requested byte offset {offset} was evicted from PhysicalSignalSpaceMount ring "
                    f"[{retained_start_byte}, {total})."
                )
            cap = self._max_retained_frames * SIGNAL_FRAME_BYTES
            start_pos = offset % cap
            first = min(length, cap - start_pos)
            if first == length:
                return bytes(self._ring[start_pos : start_pos + first])
            rem = length - first
            return bytes(self._ring[start_pos:]) + bytes(self._ring[:rem])

    # --- Physical Observation Ingestion ---

    def ingest_observation(
        self,
        obs: Any,
        *,
        equalize: bool = False,
        target_register: str = "signal_rx",
        epistemic_status: EpistemicStatus = EpistemicStatus.CERTIFIED_GROUND,
        cost: NavigationCostVector | None = None,
        phase_error_bound: float | None = None,
        ambiguous_margin: bool = False,
    ) -> tuple[int, RCPUAdmissionOutcome]:
        """Optional pilot equalization -> Rayleigh/Signal8/Hypervisor gating -> bounded ring frame append."""
        eff_obs = obs
        if equalize:
            if self._equalizer is None:
                raise RCPUBridgeError("equalize=True requested, but no equalizer was attached to PhysicalSignalSpaceMount.")
            eff_obs = self._equalizer.equalize(obs, strict=False)

        outcome = self._bridge.admit_observation(
            eff_obs,
            target_register=target_register,
            epistemic_status=epistemic_status,
            cost=cost,
            phase_error_bound=phase_error_bound,
            ambiguous_margin=ambiguous_margin,
        )
        frame = pack_signal_frame(outcome)
        assert len(frame) == SIGNAL_FRAME_BYTES

        with self._lock:
            frame_idx = self._total_frames
            cap = self._max_retained_frames * SIGNAL_FRAME_BYTES
            pos = (frame_idx * SIGNAL_FRAME_BYTES) % cap
            self._ring[pos : pos + SIGNAL_FRAME_BYTES] = frame
            self._total_frames += 1
            if self._retained_frames < self._max_retained_frames:
                self._retained_frames += 1
            else:
                evicted_idx = frame_idx - self._max_retained_frames
                self._outcomes.pop(evicted_idx, None)
            self._outcomes[frame_idx] = outcome
            return frame_idx, outcome

    def ingest_substrate_ticks(
        self,
        substrate: Any,
        ticks: Sequence[int],
        *,
        equalize: bool = False,
        target_register: str = "signal_rx",
        epistemic_status: EpistemicStatus = EpistemicStatus.CERTIFIED_GROUND,
        cost: NavigationCostVector | None = None,
    ) -> list[tuple[int, RCPUAdmissionOutcome]]:
        """Observe and gate a sequence of symbol ticks from `SimIQBus` or `AcousticCaptureSubstrate`."""
        results: list[tuple[int, RCPUAdmissionOutcome]] = []
        for tick in ticks:
            obs = substrate.observe(int(tick))
            results.append(
                self.ingest_observation(
                    obs,
                    equalize=equalize,
                    target_register=target_register,
                    epistemic_status=epistemic_status,
                    cost=cost,
                )
            )
        return results

    def read_frame_via_bus(
        self,
        bus: ExternalMemoryBus,
        frame_index: int,
    ) -> tuple[dict[str, Any], Any]:
        """Read and decode frame `frame_index` strictly through `ExternalMemoryBus.read_window(...)`."""
        idx = _require_non_bool_int(frame_index, "frame_index", lo=0)
        raw, receipt = bus.read_window(self._space_id, idx * SIGNAL_FRAME_BYTES, SIGNAL_FRAME_BYTES)
        return unpack_signal_frame(raw), receipt

    def get_outcome(self, frame_index: int) -> RCPUAdmissionOutcome | None:
        with self._lock:
            return self._outcomes.get(frame_index)


def mount_physical_signal_space(
    bus: ExternalMemoryBus,
    space_id: str,
    bridge: RCPUHypervisorBridge,
    *,
    domain_name: str = "sim.iq",
    equalizer: Any | None = None,
    max_retained_frames: int = 256,
    replace: bool = True,
) -> PhysicalSignalSpaceMount:
    """Create and mount a `PhysicalSignalSpaceMount` onto `vl.external_bus.ExternalMemoryBus`."""
    if not isinstance(bus, ExternalMemoryBus):
        raise RCPUBridgeError("bus must be an ExternalMemoryBus.")
    mount = PhysicalSignalSpaceMount(
        space_id=space_id,
        bridge=bridge,
        domain_name=domain_name,
        equalizer=equalizer,
        max_retained_frames=max_retained_frames,
    )
    bus.mount(mount, replace=replace)
    return mount


__all__ = [
    "PhysicalSignalSpaceMount",
    "RCPUAdmissionOutcome",
    "RCPUBridgeError",
    "RCPUHypervisorBridge",
    "RayleighBallAnalysis",
    "SIGNAL_FRAME_BYTES",
    "SIGNAL_FRAME_MAGIC",
    "SIGNAL_FRAME_VERSION",
    "analyze_rayleigh_ball",
    "build_acoustic_qpsk_substrate",
    "create_pilot_equalizer",
    "discover_rcpu_repo",
    "load_empirical_acoustic_wav",
    "load_rcpu_module",
    "mount_physical_signal_space",
    "pack_signal_frame",
    "rcpu_runtime_info",
    "unpack_signal_frame",
]
