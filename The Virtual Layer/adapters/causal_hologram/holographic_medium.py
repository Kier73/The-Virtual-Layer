r"""Stage 15 Pillar 2b — Holographic Physical-Layer Medium-as-RAM (Frontier III)
(`adapters/causal_hologram/holographic_medium.py`).

Unifies Stage 13's exact Sylvester Walsh-Hadamard orthogonal carrier bank
($H_R H_R^\top = R I_R$, `adapters.intelligence.eg2_fleet`) with `R-CPU-main`'s
physical-channel noise model and Rayleigh uncertainty-ball fail-closed refusal gate
($|y - q Q_k| + \varepsilon < R_{\text{accept}}$).

Governing Equations:
1. In-Transit Physical-Layer Linear Superposition:
   $$S(t) = \frac{1}{\sqrt{R}} \sum_{k=0}^{K-1} \alpha_k h_k(t)\,\mathbf{v}_k + \eta(t) \in \mathbb{R}^d,
     \qquad t \in \{0, \dots, R-1\}, \qquad H_R H_R^\top = R I_R.$$
   The physical wave medium itself performs linear superposition in transit.
2. Orthogonal Matched-Filter Readout (Individual & Direct Linear Combination):
   $$\hat{\mathbf{v}}_k = \frac{1}{\alpha_k \sqrt{R}} (H_R S)_k = \mathbf{v}_k + \frac{1}{\alpha_k}\tilde{\eta}_k,$$
   $$\hat{\mathbf{y}}_{\mathbf{w}} = \mathbf{c}_{\mathbf{w}}^\top S = \sum_{k=0}^{K-1} w_k \mathbf{v}_k + \mathbf{c}_{\mathbf{w}}^\top \mathcal{N},
     \qquad \mathbf{c}_{\mathbf{w}} = \frac{1}{\sqrt{R}} \sum_{k=0}^{K-1} \frac{w_k}{\alpha_k}\, h_k.$$
3. Rayleigh Uncertainty-Ball Fail-Closed Refusal Gate:
   $$|y_{\text{pilot}} - q Q_{\text{ref}}| + \varepsilon_{\text{eff}} < R_{\text{accept}}
     \quad\land\quad
     |y_{\text{pilot}}| - \varepsilon_{\text{eff}} > R_{\text{null}},$$
   $$\varepsilon_{\text{eff}} = \max\!\bigl(z_\sigma \sqrt{2}\,\sigma_{\text{declared}},\; z_\sigma \sqrt{2}\,\hat{\sigma}_{\text{null}}\bigr).$$
   Whenever channel noise or unannounced interference breaches the Rayleigh uncertainty ball,
   the receiver fails closed (`status == "REFUSED"`) and withholds corrupted vectors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import math
import re
from typing import Any

import numpy as np

from adapters.intelligence.eg2_fleet import (
    _bf16_bytes_to_f32,
    _f32_to_bf16_bytes,
    fwht_axis0,
)
from vl.canonical import (
    domain_digest,
    sha256_hex,
    validate_canonical_metadata_v1,
)

HOLOGRAPHIC_MEDIUM_SCHEMA: str = "vl.holographic-medium.v1"
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
QPSK_PILOT_CONSTELLATION: dict[str, complex] = {
    "Q0": complex(+_INV_SQRT2, +_INV_SQRT2),
    "Q1": complex(-_INV_SQRT2, +_INV_SQRT2),
    "Q2": complex(-_INV_SQRT2, -_INV_SQRT2),
    "Q3": complex(+_INV_SQRT2, -_INV_SQRT2),
}


class HolographicMediumError(ValueError):
    """Raised on invalid medium geometry, carrier parameters, or tampered receipts."""


class HologramDecisionStatus(str, Enum):
    AUTHORIZED = "AUTHORIZED"
    REFUSED = "REFUSED"


def _is_power_of_two(n: int) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n > 0 and (n & (n - 1)) == 0


def _req_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HolographicMediumError(f"{label} must be a finite number, got {type(value).__name__}.")
    f = float(value)
    if not math.isfinite(f):
        raise HolographicMediumError(f"{label} must be finite.")
    return f


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    denom = max(na * nb, 1e-18)
    return float(np.dot(va, vb) / denom)


def walsh_hadamard_matrix(order_r: int) -> np.ndarray:
    """Return exact Sylvester Walsh-Hadamard matrix $H_R \\in \\{-1, +1\\}^{R \\times R}$."""
    if not _is_power_of_two(order_r):
        raise HolographicMediumError(f"Walsh-Hadamard order R must be a power of 2, got {order_r}.")
    return fwht_axis0(np.eye(order_r, dtype=np.float64))


@dataclass(frozen=True)
class AgentTransmission:
    """One agent's weighted vector excitation into the shared holographic wave medium."""

    agent_id: str
    slot: int
    vector: np.ndarray
    alpha: float = 1.0

    def __post_init__(self) -> None:
        if type(self.agent_id) is not str or not self.agent_id.strip():
            raise HolographicMediumError("agent_id must be a non-empty string.")
        if isinstance(self.slot, bool) or not isinstance(self.slot, int) or self.slot < 0:
            raise HolographicMediumError("slot must be a non-negative integer.")
        a = _req_finite(self.alpha, "alpha")
        if abs(a) < 1e-12:
            raise HolographicMediumError("alpha must be non-zero for invertible carrier decoding.")
        vec = np.asarray(self.vector, dtype=np.float64).ravel()
        if vec.size < 1 or not np.isfinite(vec).all():
            raise HolographicMediumError("vector must be a non-empty finite 1D array.")
        object.__setattr__(self, "alpha", a)
        object.__setattr__(self, "vector", vec.copy())


@dataclass(frozen=True)
class SuperposedMediumFrame:
    """Physical-layer superposed wave field $S(t) \\in \\mathbb{R}^{R \\times d}$ plus IQ pilot."""

    bus_id: str
    order_r: int
    dim: int
    slots: tuple[int, ...]
    agent_ids: tuple[str, ...]
    alphas: tuple[float, ...]
    medium_signal: np.ndarray  # shape (R, d), float64
    pilot_symbol: str
    pilot_quorum: int
    pilot_sample: complex
    declared_noise_std: float
    bf16_transport: bool
    medium_sha256: str


@dataclass(frozen=True)
class HologramReadout:
    """Auditable outcome of decoding individual vectors or a direct linear combination."""

    status: HologramDecisionStatus
    reason: str
    pilot_distance: float
    uncertainty_radius: float
    acceptance_radius: float
    null_slot_noise_std: float
    decoded_vectors: np.ndarray | None  # shape (K, d) when AUTHORIZED, else None
    linear_combination: np.ndarray | None  # shape (d,) when AUTHORIZED & requested, else None
    medium_sha256: str
    receipt: dict[str, Any]


class HolographicMediumBus:
    r"""Shared physical-layer holographic wave medium uniting Sylvester Walsh-Hadamard
    zero-crosstalk superposition with Rayleigh uncertainty-ball fail-closed refusal.
    """

    def __init__(
        self,
        *,
        bus_id: str = "vl-holographic-medium.v1",
        order_r: int = 16,
        dim: int = 128,
        acceptance_radius: float = 0.45,
        null_conflict_radius: float = 0.55,
        uncertainty_sigma: float = 3.0,
        pilot_quorum: int = 2,
        pilot_symbol: str = "Q0",
    ) -> None:
        if type(bus_id) is not str or not bus_id.strip():
            raise HolographicMediumError("bus_id must be a non-empty string.")
        if not _is_power_of_two(order_r) or order_r < 2:
            raise HolographicMediumError(f"order_r must be a power of 2 >= 2, got {order_r}.")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise HolographicMediumError(f"dim must be a positive integer, got {dim}.")
        acc = _req_finite(acceptance_radius, "acceptance_radius")
        null_r = _req_finite(null_conflict_radius, "null_conflict_radius")
        z_sig = _req_finite(uncertainty_sigma, "uncertainty_sigma")
        if acc <= 0.0:
            raise HolographicMediumError("acceptance_radius must be strictly positive.")
        if null_r < 0.0:
            raise HolographicMediumError("null_conflict_radius must be non-negative.")
        if z_sig <= 0.0:
            raise HolographicMediumError("uncertainty_sigma must be strictly positive.")
        if isinstance(pilot_quorum, bool) or not isinstance(pilot_quorum, int) or pilot_quorum < 1:
            raise HolographicMediumError("pilot_quorum must be a positive integer.")
        if pilot_symbol not in QPSK_PILOT_CONSTELLATION:
            raise HolographicMediumError(f"Unknown pilot_symbol {pilot_symbol!r}.")

        # Verify disjointness of quorum-scaled QPSK acceptance disks & null conflict disk.
        targets = {k: v * pilot_quorum for k, v in QPSK_PILOT_CONSTELLATION.items()}
        pts = list(targets.values())
        min_sep = min(
            abs(pts[i] - pts[j])
            for i in range(len(pts))
            for j in range(i + 1, len(pts))
        )
        if 2.0 * acc >= min_sep:
            raise HolographicMediumError(
                f"Acceptance disks overlap: 2*acceptance_radius={2.0 * acc} >= min_sep={min_sep}."
            )
        if min(abs(p) for p in pts) <= null_r + acc:
            raise HolographicMediumError(
                "Null conflict disk intersects acceptance disk; increase pilot_quorum or reduce radii."
            )

        self.bus_id = bus_id
        self.order_r = order_r
        self.dim = dim
        self.acceptance_radius = acc
        self.null_conflict_radius = null_r
        self.uncertainty_sigma = z_sig
        self.pilot_quorum = pilot_quorum
        self.pilot_symbol = pilot_symbol
        self.pilot_targets = targets
        self._H = walsh_hadamard_matrix(order_r)  # (R, R)

    def transmit(
        self,
        vectors: np.ndarray | Sequence[AgentTransmission],
        *,
        alphas: Sequence[float] | None = None,
        agent_ids: Sequence[str] | None = None,
        noise_std: float = 0.0,
        interference: np.ndarray | None = None,
        pilot_interference: complex = 0j,
        bf16_transport: bool = False,
        seed: int = 20261206,
    ) -> SuperposedMediumFrame:
        r"""Transmit $K \le R$ weighted vectors into the shared physical wave medium:
        $$S(t) = \frac{1}{\sqrt{R}} \sum_{k=0}^{K-1} \alpha_k h_k(t) \mathbf{v}_k + \eta(t).$$
        """
        n_std = _req_finite(noise_std, "noise_std")
        if n_std < 0.0:
            raise HolographicMediumError("noise_std must be non-negative.")
        p_int = complex(pilot_interference)
        if not (math.isfinite(p_int.real) and math.isfinite(p_int.imag)):
            raise HolographicMediumError("pilot_interference must be finite.")

        if isinstance(vectors, Sequence) and vectors and isinstance(vectors[0], AgentTransmission):
            txs = list(vectors)
            slots = tuple(tx.slot for tx in txs)
            if len(set(slots)) != len(slots):
                raise HolographicMediumError("Duplicate Walsh-Hadamard carrier slots rejected.")
            if any(s >= self.order_r for s in slots):
                raise HolographicMediumError(f"Carrier slot out of range [0, {self.order_r - 1}].")
            ids = tuple(tx.agent_id for tx in txs)
            tx_alphas = tuple(tx.alpha for tx in txs)
            mat = np.stack([tx.vector for tx in txs], axis=0)
        else:
            mat = np.asarray(vectors, dtype=np.float64)
            if mat.ndim != 2 or mat.shape[1] != self.dim:
                raise HolographicMediumError(
                    f"Expected vectors shape (K, {self.dim}), got {mat.shape}."
                )
            k = int(mat.shape[0])
            if k < 1 or k > self.order_r:
                raise HolographicMediumError(
                    f"Agent count K={k} out of bounds [1, {self.order_r}]."
                )
            if not np.isfinite(mat).all():
                raise HolographicMediumError("Input vectors contain non-finite values.")
            slots = tuple(range(k))
            ids = (
                tuple(f"agent_{i}" for i in range(k))
                if agent_ids is None
                else tuple(str(a) for a in agent_ids)
            )
            if len(ids) != k:
                raise HolographicMediumError("agent_ids length must match vector count K.")
            if alphas is None:
                tx_alphas = tuple(1.0 for _ in range(k))
            else:
                tx_alphas = tuple(_req_finite(a, "alpha") for a in alphas)
                if len(tx_alphas) != k:
                    raise HolographicMediumError("alphas length must match vector count K.")
                if any(abs(a) < 1e-12 for a in tx_alphas):
                    raise HolographicMediumError("All alphas must be non-zero.")

        if mat.shape[1] != self.dim:
            raise HolographicMediumError(
                f"Vector dimension mismatch: expected {self.dim}, got {mat.shape[1]}."
            )

        # Spread weighted vectors onto orthogonal Walsh-Hadamard carriers in the medium.
        slot_matrix = np.zeros((self.order_r, self.dim), dtype=np.float64)
        for idx, slot in enumerate(slots):
            slot_matrix[slot, :] = tx_alphas[idx] * mat[idx, :]

        scale = 1.0 / math.sqrt(float(self.order_r))
        medium = fwht_axis0(slot_matrix) * scale

        if bf16_transport:
            raw_bf16 = _f32_to_bf16_bytes(medium.astype(np.float32))
            medium = _bf16_bytes_to_f32(raw_bf16, (self.order_r, self.dim)).astype(np.float64)

        rng = np.random.default_rng(int(seed))
        if n_std > 0.0:
            medium = medium + rng.normal(0.0, n_std, size=medium.shape)
            pilot_noise = complex(
                float(rng.normal(0.0, n_std)),
                float(rng.normal(0.0, n_std)),
            )
        else:
            pilot_noise = 0j

        if interference is not None:
            inter = np.asarray(interference, dtype=np.float64)
            if inter.shape != medium.shape or not np.isfinite(inter).all():
                raise HolographicMediumError(
                    f"interference must be finite with shape {medium.shape}, got {inter.shape}."
                )
            medium = medium + inter

        pilot_target = self.pilot_targets[self.pilot_symbol]
        pilot_sample = pilot_target + pilot_noise + p_int
        medium_sha = sha256_hex(np.ascontiguousarray(medium, dtype="<f8").tobytes())

        return SuperposedMediumFrame(
            bus_id=self.bus_id,
            order_r=self.order_r,
            dim=self.dim,
            slots=slots,
            agent_ids=ids,
            alphas=tx_alphas,
            medium_signal=medium,
            pilot_symbol=self.pilot_symbol,
            pilot_quorum=self.pilot_quorum,
            pilot_sample=pilot_sample,
            declared_noise_std=n_std,
            bf16_transport=bool(bf16_transport),
            medium_sha256=medium_sha,
        )

    def _evaluate_rayleigh_gate(
        self,
        frame: SuperposedMediumFrame,
        despread_all: np.ndarray,
    ) -> tuple[HologramDecisionStatus, str, float, float, float]:
        """Evaluate R-CPU-main Rayleigh uncertainty-ball gate + null-slot interference detector."""
        used = set(frame.slots)
        unused_slots = [s for s in range(self.order_r) if s not in used]
        if unused_slots:
            null_energy = despread_all[unused_slots, :]
            null_std = float(np.sqrt(np.mean(null_energy * null_energy)))
        else:
            null_std = 0.0

        # Rayleigh 2D ball radius: z_sigma * sqrt(2) * max(declared_std, empirical_null_std)
        # Note: if BF16 transport is used without noise, quantization floor is ~1e-3, well below acceptance_radius.
        eps_declared = self.uncertainty_sigma * math.sqrt(2.0) * frame.declared_noise_std
        eps_empirical = self.uncertainty_sigma * math.sqrt(2.0) * null_std
        eps_eff = max(eps_declared, eps_empirical)

        sample = frame.pilot_sample
        sample_mag = abs(sample)
        target = self.pilot_targets[frame.pilot_symbol]
        dist_to_target = abs(sample - target)

        # 1. Null-zone exclusion (matching R-CPU-main QAMRefusalGate)
        if sample_mag + eps_eff <= self.null_conflict_radius:
            return (
                HologramDecisionStatus.REFUSED,
                "destructive_interference_null_zone",
                dist_to_target,
                eps_eff,
                null_std,
            )
        if sample_mag - eps_eff <= self.null_conflict_radius:
            return (
                HologramDecisionStatus.REFUSED,
                "uncertainty_intersects_null_zone",
                dist_to_target,
                eps_eff,
                null_std,
            )

        # 2. Verify expected pilot symbol is the unique nearest constellation point
        nearest_sym = min(
            self.pilot_targets.keys(),
            key=lambda lbl: abs(sample - self.pilot_targets[lbl]),
        )
        if nearest_sym != frame.pilot_symbol:
            return (
                HologramDecisionStatus.REFUSED,
                "pilot_constellation_symbol_mismatch",
                dist_to_target,
                eps_eff,
                null_std,
            )

        # 3. Strict open Rayleigh uncertainty-ball containment: |y - qQ_k| + eps < R_accept
        if dist_to_target + eps_eff < self.acceptance_radius:
            return (
                HologramDecisionStatus.AUTHORIZED,
                "rayleigh_ball_authorized",
                dist_to_target,
                eps_eff,
                null_std,
            )

        reason = (
            "rayleigh_uncertainty_crosses_acceptance_boundary"
            if dist_to_target < self.acceptance_radius
            else "guard_band_off_lattice_refusal"
        )
        return (
            HologramDecisionStatus.REFUSED,
            reason,
            dist_to_target,
            eps_eff,
            null_std,
        )

    def _build_receipt(
        self,
        frame: SuperposedMediumFrame,
        *,
        status: HologramDecisionStatus,
        reason: str,
        pilot_distance: float,
        uncertainty_radius: float,
        min_cosine_ppm: int | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "acceptance_radius_ppm": int(round(self.acceptance_radius * 1_000_000)),
            "agent_count": len(frame.slots),
            "bus_id": self.bus_id,
            "dim": self.dim,
            "medium_sha256": frame.medium_sha256,
            "min_cosine_ppm": min_cosine_ppm,
            "order_r": self.order_r,
            "pilot_distance_ppm": int(round(pilot_distance * 1_000_000)),
            "refusal_reason": reason,
            "schema": HOLOGRAPHIC_MEDIUM_SCHEMA,
            "status": status.value,
            "uncertainty_radius_ppm": int(round(uncertainty_radius * 1_000_000)),
        }
        validate_canonical_metadata_v1(body)
        receipt = dict(body)
        receipt["receipt_digest"] = domain_digest(HOLOGRAPHIC_MEDIUM_SCHEMA, body)
        return receipt

    def receive(
        self,
        frame: SuperposedMediumFrame,
        *,
        combination_weights: Sequence[float] | None = None,
        compensate_tx_weights: bool = True,
        reference_vectors: np.ndarray | None = None,
    ) -> HologramReadout:
        r"""Decode individual agent vectors and/or an exact in-transit linear combination from `frame`.

        Fails closed (`status == REFUSED`, `decoded_vectors=None`, `linear_combination=None`)
        whenever channel noise or interference breaches the Rayleigh uncertainty ball.
        """
        if frame.order_r != self.order_r or frame.dim != self.dim:
            raise HolographicMediumError(
                f"Frame geometry ({frame.order_r}, {frame.dim}) does not match bus ({self.order_r}, {self.dim})."
            )
        if frame.medium_signal.shape != (self.order_r, self.dim):
            raise HolographicMediumError("Frame medium_signal shape mismatch.")

        scale = 1.0 / math.sqrt(float(self.order_r))
        despread_all = fwht_axis0(frame.medium_signal) * scale
        status, reason, dist, eps_eff, null_std = self._evaluate_rayleigh_gate(frame, despread_all)

        if status != HologramDecisionStatus.AUTHORIZED:
            receipt = self._build_receipt(
                frame,
                status=status,
                reason=reason,
                pilot_distance=dist,
                uncertainty_radius=eps_eff,
                min_cosine_ppm=None,
            )
            return HologramReadout(
                status=status,
                reason=reason,
                pilot_distance=dist,
                uncertainty_radius=eps_eff,
                acceptance_radius=self.acceptance_radius,
                null_slot_noise_std=null_std,
                decoded_vectors=None,
                linear_combination=None,
                medium_sha256=frame.medium_sha256,
                receipt=receipt,
            )

        k = len(frame.slots)
        decoded = np.empty((k, self.dim), dtype=np.float64)
        for idx, (slot, alpha) in enumerate(zip(frame.slots, frame.alphas)):
            decoded[idx, :] = despread_all[slot, :] / alpha

        lin_comb: np.ndarray | None = None
        if combination_weights is not None:
            w = np.asarray(combination_weights, dtype=np.float64).ravel()
            if w.size != k or not np.isfinite(w).all():
                raise HolographicMediumError(
                    f"combination_weights must be finite of length K={k}, got {w.shape}."
                )
            # Construct matched-filter carrier directly in the physical medium domain:
            # c_w = (1/sqrt(R)) * sum_k (w_k / alpha_k) * h_k  ->  c_w^T S = sum_k w_k v_k + noise
            code = np.zeros(self.order_r, dtype=np.float64)
            for idx, (slot, alpha) in enumerate(zip(frame.slots, frame.alphas)):
                coeff = (w[idx] / alpha) if compensate_tx_weights else w[idx]
                code += coeff * self._H[slot, :]
            code *= scale
            lin_comb = code @ frame.medium_signal

        min_cos_ppm: int | None = None
        if reference_vectors is not None:
            ref = np.asarray(reference_vectors, dtype=np.float64)
            if ref.shape != decoded.shape:
                raise HolographicMediumError(
                    f"reference_vectors shape {ref.shape} != decoded shape {decoded.shape}."
                )
            cosines = [_cosine_similarity(ref[i], decoded[i]) for i in range(k)]
            min_cos = max(0.0, min(1.0, min(cosines)))
            min_cos_ppm = int(round(min_cos * 1_000_000))

        receipt = self._build_receipt(
            frame,
            status=status,
            reason=reason,
            pilot_distance=dist,
            uncertainty_radius=eps_eff,
            min_cosine_ppm=min_cos_ppm,
        )
        return HologramReadout(
            status=status,
            reason=reason,
            pilot_distance=dist,
            uncertainty_radius=eps_eff,
            acceptance_radius=self.acceptance_radius,
            null_slot_noise_std=null_std,
            decoded_vectors=decoded,
            linear_combination=lin_comb,
            medium_sha256=frame.medium_sha256,
            receipt=receipt,
        )

    def read_linear_combination(
        self,
        frame: SuperposedMediumFrame,
        weights: Sequence[float],
        *,
        compensate_tx_weights: bool = True,
    ) -> HologramReadout:
        """Directly evaluate a superposed linear combination $\\sum_k w_k \\mathbf{v}_k$ in transit."""
        return self.receive(
            frame,
            combination_weights=weights,
            compensate_tx_weights=compensate_tx_weights,
        )


def verify_holographic_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verification of a `vl.holographic-medium.v1` canonical receipt."""
    if not isinstance(receipt, Mapping):
        raise HolographicMediumError("Receipt must be a mapping.")
    expected_keys = {
        "acceptance_radius_ppm",
        "agent_count",
        "bus_id",
        "dim",
        "medium_sha256",
        "min_cosine_ppm",
        "order_r",
        "pilot_distance_ppm",
        "receipt_digest",
        "refusal_reason",
        "schema",
        "status",
        "uncertainty_radius_ppm",
    }
    if set(receipt.keys()) != expected_keys:
        raise HolographicMediumError("Receipt has missing or unexpected keys.")
    validate_canonical_metadata_v1(receipt)
    if receipt["schema"] != HOLOGRAPHIC_MEDIUM_SCHEMA:
        raise HolographicMediumError(f"Unexpected schema {receipt['schema']!r}.")
    if receipt["status"] not in (
        HologramDecisionStatus.AUTHORIZED.value,
        HologramDecisionStatus.REFUSED.value,
    ):
        raise HolographicMediumError(f"Invalid status {receipt['status']!r}.")
    if not _is_power_of_two(receipt["order_r"]) or receipt["order_r"] < 2:
        raise HolographicMediumError("order_r must be a power of 2 >= 2.")
    if receipt["status"] == HologramDecisionStatus.REFUSED.value and receipt["min_cosine_ppm"] is not None:
        raise HolographicMediumError("REFUSED receipt must not report min_cosine_ppm.")
    for dk in ("medium_sha256", "receipt_digest"):
        dv = receipt[dk]
        if type(dv) is not str or _HEX64_RE.fullmatch(dv) is None:
            raise HolographicMediumError(f"{dk} must be a 64-char lowercase hex SHA-256 digest.")
    body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    expected_dg = domain_digest(HOLOGRAPHIC_MEDIUM_SCHEMA, body)
    if receipt["receipt_digest"] != expected_dg:
        raise HolographicMediumError("Holographic medium receipt_digest mismatch (tampering detected).")
    return dict(receipt)


__all__ = [
    "HOLOGRAPHIC_MEDIUM_SCHEMA",
    "QPSK_PILOT_CONSTELLATION",
    "AgentTransmission",
    "HologramDecisionStatus",
    "HologramReadout",
    "HolographicMediumBus",
    "HolographicMediumError",
    "SuperposedMediumFrame",
    "verify_holographic_receipt",
    "walsh_hadamard_matrix",
]
