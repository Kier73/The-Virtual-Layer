r"""Stage 15 Pillar 2a — Causal-Clock Zero-Idle OS (Frontier II)
(`adapters/causal_hologram/causal_clock.py`).

Governing Equations:
1. Surprise-Gated Observable Time Differential:
   $$d\tau_{\text{VL}} = \mathbf{1}\!\left[D_{\text{KL}}\!\bigl(P(\Delta b_t \mid \mathcal{G}_t) \,\|\, P_{\text{pred}}\bigr) > \varepsilon_{\mathcal{I}}\right]\,dt,$$
   $$D_{\text{KL}}(P \,\|\, Q) = \sum_{i=1}^{m} P_i \ln\!\left(\frac{P_i}{Q_i}\right) \ge 0.$$
   When $D_{\text{KL}} \le \varepsilon_{\mathcal{I}}$, zero VMs wake (`idle_wakes_avoided` increments,
   `causal_ticks` remains stationary).
2. Sparse 16.7M-Addressable Locus Pool & $O(1)$ Algebraic Jump Catch-Up:
   $$|\mathcal{V}| = 2^{24} = 16{,}777{,}216, \qquad
     \mathbf{s}_v(\tau_{k+1}) = \mathcal{L}_v^{(\Delta_v)}\!\bigl(\mathbf{s}_v(\tau_k)\bigr), \qquad
     \Delta_v = \max(1, t_{\text{wall}} - \tau_v).$$
   Dormant loci are never instantiated in RAM; on genuine surprise, ONLY the surprised locus
   materializes a `SparseVMCell` and executes an $O(1)$ `VLKC` algebraic jump catch-up.
3. Exact Zero-Float Energy Ratio (Work Reduction):
   $$\text{energy\_ratio\_ppm} = \min\!\left(10^6,\; \left\lfloor \frac{10^6 \cdot N_{\text{active}}}{N_{\text{conventional}}} \right\rfloor\right).$$
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np

from adapters.fab16m_mesh.locus import (
    ADDRESS_SPACE_SIZE,
    SparseVMCell,
    validate_locus_id,
)
from vl.canonical import (
    MAX_SAFE_INTEGER,
    domain_digest,
    validate_canonical_metadata_v1,
)

CAUSAL_CLOCK_SCHEMA: str = "vl.causal-clock-os.v1"
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


class CausalClockError(ValueError):
    """Raised on invalid distributions, clock coordinates, or tampered causal-clock receipts."""


def _req_strict_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CausalClockError(f"{label} must be a strict int (not bool), got {type(value).__name__}.")
    return value


def _req_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CausalClockError(f"{label} must be a finite number, got {type(value).__name__}.")
    f = float(value)
    if not math.isfinite(f):
        raise CausalClockError(f"{label} must be finite.")
    return f


def _normalize_distribution(dist: Sequence[float] | np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(dist, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1:
        raise CausalClockError(f"{label} must be a non-empty 1D probability vector, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise CausalClockError(f"{label} contains non-finite values.")
    if np.any(arr < 0.0):
        raise CausalClockError(f"{label} must have non-negative entries.")
    total = float(np.sum(arr))
    if total <= 0.0:
        raise CausalClockError(f"{label} must have strictly positive total mass.")
    return arr / total


def kl_divergence(
    observed: Sequence[float] | np.ndarray,
    predicted: Sequence[float] | np.ndarray,
) -> float:
    r"""Compute exact discrete Kullback-Leibler divergence $D_{\text{KL}}(P \| Q)$ in nats.

    Returns `0.0` when $P = Q$ and `math.inf` when $\exists i: P_i > 0 \land Q_i = 0$.
    """
    p = _normalize_distribution(observed, "observed")
    q = _normalize_distribution(predicted, "predicted")
    if p.size != q.size:
        raise CausalClockError(
            f"Distribution support mismatch: len(observed)={p.size} != len(predicted)={q.size}."
        )
    nz = p > 0.0
    if np.any(q[nz] == 0.0):
        return math.inf
    val = float(np.sum(p[nz] * np.log(p[nz] / q[nz])))
    if val < 0.0 and val > -1e-12:
        return 0.0
    return max(0.0, val)


@dataclass(frozen=True)
class CausalEvent:
    """Incoming stream observation targeting a single 24-bit virtual locus."""

    locus_id: int
    observed_dist: tuple[float, ...]
    predicted_dist: tuple[float, ...] | None = None
    specialist_vector: np.ndarray | None = None

    def __post_init__(self) -> None:
        validate_locus_id(self.locus_id)


@dataclass(frozen=True)
class CausalStepResult:
    """Outcome of evaluating one event against the Causal-Clock surprise gate."""

    locus_id: int
    wall_tick: int
    causal_tick: int
    kl_divergence: float
    woke: bool
    delta_jumped: int
    virtual_tick: int
    capsule_digest: str | None
    interpreter_used: str | None = None


class CausalClockOS:
    r"""Surprise-gated Zero-Idle OS over a sparse 16.7M-addressable `SparseVMCell` pool.

    Implements Observable Time $d\tau_{\text{VL}} = \mathbf{1}[D_{\text{KL}}(P \| P_{\text{pred}}) > \varepsilon_{\mathcal{I}}]\,dt$:
    - Predictable events ($D_{\text{KL}} \le \varepsilon_{\mathcal{I}}$) wake zero VMs.
    - Surprising events wake ONLY the targeted locus, executing an $O(1)$ `VLKC` algebraic
      jump catch-up across the dormant interval before updating state.
    """

    def __init__(
        self,
        *,
        os_id: str = "vl-causal-clock-os.v1",
        pool_size: int = 1024,
        epsilon_kl: float = 0.05,
        prior_smoothing_alpha: float = 1.0,
        default_dim: int = 128,
        interpreter: str = "auto",
    ) -> None:
        if type(os_id) is not str or not os_id.strip():
            raise CausalClockError("os_id must be a non-empty string.")
        ps = _req_strict_int(pool_size, "pool_size")
        if not (1 <= ps <= ADDRESS_SPACE_SIZE):
            raise CausalClockError(f"pool_size={ps} must be in [1, {ADDRESS_SPACE_SIZE}].")
        eps = _req_finite_float(epsilon_kl, "epsilon_kl")
        if eps < 0.0:
            raise CausalClockError("epsilon_kl must be >= 0.0.")
        alpha = _req_finite_float(prior_smoothing_alpha, "prior_smoothing_alpha")
        if not (0.0 < alpha <= 1.0):
            raise CausalClockError("prior_smoothing_alpha must be in (0.0, 1.0].")
        dim = _req_strict_int(default_dim, "default_dim")
        if dim < 1:
            raise CausalClockError("default_dim must be >= 1.")
        interp = str(interpreter).strip().lower()
        if interp not in ("auto", "rust", "python", "wasm"):
            raise CausalClockError(f"Unsupported interpreter {interpreter!r}.")

        self.os_id = os_id
        self.pool_size = ps
        self.epsilon_kl = eps
        self.prior_smoothing_alpha = alpha
        self.default_dim = dim
        self.interpreter = interp

        self._cells: dict[int, SparseVMCell] = {}
        self._priors: dict[int, np.ndarray] = {}
        self._wall_ticks: int = 0
        self._causal_ticks: int = 0
        self._active_steps: int = 0
        self._conventional_steps: int = 0
        self._idle_wakes_avoided: int = 0
        self._total_jumped_steps: int = 0

    @property
    def wall_ticks(self) -> int:
        return self._wall_ticks

    @property
    def causal_ticks(self) -> int:
        return self._causal_ticks

    @property
    def active_steps(self) -> int:
        return self._active_steps

    @property
    def conventional_steps(self) -> int:
        return self._conventional_steps

    @property
    def idle_wakes_avoided(self) -> int:
        return self._idle_wakes_avoided

    @property
    def total_jumped_steps(self) -> int:
        return self._total_jumped_steps

    @property
    def instantiated_loci(self) -> int:
        return len(self._cells)

    @property
    def energy_ratio_ppm(self) -> int:
        """Exact zero-float ratio `1_000_000 * active_steps // conventional_steps` in `[0, 1_000_000]`."""
        if self._conventional_steps == 0:
            return 0
        return min(1_000_000, (1_000_000 * self._active_steps) // self._conventional_steps)

    def get_cell(self, locus_id: int) -> SparseVMCell | None:
        v = validate_locus_id(locus_id)
        return self._cells.get(v)

    def get_prior(self, locus_id: int) -> np.ndarray | None:
        v = validate_locus_id(locus_id)
        p = self._priors.get(v)
        return None if p is None else p.copy()

    def register_prior(self, locus_id: int, prior_dist: Sequence[float] | np.ndarray) -> None:
        """Set a locus's predicted distribution without waking or instantiating its VM cell."""
        v = validate_locus_id(locus_id)
        self._priors[v] = _normalize_distribution(prior_dist, "prior_dist")

    def _evaluate_single(
        self,
        locus_id: int,
        observed_dist: Sequence[float] | np.ndarray,
        predicted_dist: Sequence[float] | np.ndarray | None,
        *,
        wall_tick: int,
        update_prior: bool,
        specialist_vector: np.ndarray | None,
        interpreter: str,
    ) -> CausalStepResult:
        v = validate_locus_id(locus_id)
        obs = _normalize_distribution(observed_dist, "observed_dist")
        if predicted_dist is not None:
            pred = _normalize_distribution(predicted_dist, "predicted_dist")
        elif v in self._priors and self._priors[v].size == obs.size:
            pred = self._priors[v]
        else:
            pred = np.full(obs.size, 1.0 / float(obs.size), dtype=np.float64)

        d_kl = kl_divergence(obs, pred)
        existing_cell = self._cells.get(v)

        if d_kl <= self.epsilon_kl:
            self._idle_wakes_avoided += 1
            return CausalStepResult(
                locus_id=v,
                wall_tick=wall_tick,
                causal_tick=self._causal_ticks,
                kl_divergence=d_kl,
                woke=False,
                delta_jumped=0,
                virtual_tick=existing_cell.virtual_clock.current_tick if existing_cell else 0,
                capsule_digest=existing_cell.vlkc_capsule.capsule_digest if existing_cell else None,
                interpreter_used=None,
            )

        # Genuine surprise: wake ONLY this locus and execute O(1) VLKC algebraic jump catch-up.
        cell = existing_cell
        if cell is None:
            cell = SparseVMCell.spawn(v, dim=self.default_dim)
            self._cells[v] = cell

        delta_steps = max(1, wall_tick - cell.virtual_clock.current_tick)
        nav = cell.wake_and_jump(delta_steps, interpreter=interpreter)
        if specialist_vector is not None:
            cell.copy_on_write_update_vector(specialist_vector)

        if update_prior:
            a = self.prior_smoothing_alpha
            blended = a * obs + (1.0 - a) * pred
            self._priors[v] = blended / float(np.sum(blended))

        self._causal_ticks += 1
        self._active_steps += 1
        self._total_jumped_steps += delta_steps
        return CausalStepResult(
            locus_id=v,
            wall_tick=wall_tick,
            causal_tick=self._causal_ticks,
            kl_divergence=d_kl,
            woke=True,
            delta_jumped=delta_steps,
            virtual_tick=cell.virtual_clock.current_tick,
            capsule_digest=cell.vlkc_capsule.capsule_digest,
            interpreter_used=str(nav.get("interpreter_used", interpreter)),
        )

    def observe_event(
        self,
        locus_id: int,
        observed_dist: Sequence[float] | np.ndarray,
        predicted_dist: Sequence[float] | np.ndarray | None = None,
        *,
        wall_tick: int | None = None,
        update_prior: bool = True,
        specialist_vector: np.ndarray | None = None,
        interpreter: str | None = None,
    ) -> CausalStepResult:
        """Evaluate a single incoming stream event against the Causal-Clock surprise gate."""
        if wall_tick is None:
            self._wall_ticks += 1
            wt = self._wall_ticks
        else:
            wt = _req_strict_int(wall_tick, "wall_tick")
            if wt < self._wall_ticks or wt < 0:
                raise CausalClockError(
                    f"Non-monotonic wall_tick={wt} < current wall_ticks={self._wall_ticks}."
                )
            self._wall_ticks = wt

        self._conventional_steps += 1
        interp = self.interpreter if interpreter is None else interpreter
        return self._evaluate_single(
            locus_id,
            observed_dist,
            predicted_dist,
            wall_tick=wt,
            update_prior=update_prior,
            specialist_vector=specialist_vector,
            interpreter=interp,
        )

    def observe_stream(
        self,
        events: Sequence[CausalEvent | tuple[Any, ...]],
        *,
        start_wall_tick: int | None = None,
        update_prior: bool = True,
        interpreter: str | None = None,
    ) -> list[CausalStepResult]:
        """Process an ordered stream of events, one wall-clock tick per event."""
        results: list[CausalStepResult] = []
        wt = start_wall_tick
        for ev in events:
            if isinstance(ev, CausalEvent):
                lid, obs, pred, svec = (
                    ev.locus_id,
                    ev.observed_dist,
                    ev.predicted_dist,
                    ev.specialist_vector,
                )
            elif isinstance(ev, tuple) and len(ev) in (2, 3):
                lid = ev[0]
                obs = ev[1]
                pred = ev[2] if len(ev) == 3 else None
                svec = None
            else:
                raise CausalClockError(
                    "Each stream item must be a CausalEvent or (locus_id, observed[, predicted]) tuple."
                )
            res = self.observe_event(
                lid,
                obs,
                pred,
                wall_tick=wt,
                update_prior=update_prior,
                specialist_vector=svec,
                interpreter=interpreter,
            )
            results.append(res)
            if wt is not None:
                wt += 1
        return results

    def step_pool_tick(
        self,
        events: Sequence[CausalEvent | tuple[Any, ...]] = (),
        *,
        wall_tick: int | None = None,
        update_prior: bool = True,
        interpreter: str | None = None,
    ) -> list[CausalStepResult]:
        """Advance the entire `pool_size` locus pool by one wall tick.

        Conventional polling would wake all `pool_size` loci (`conventional_steps += pool_size`).
        `CausalClockOS` skips all silent loci with zero wakes and only wakes incoming events
        whose KL surprise strictly exceeds `epsilon_kl`.
        """
        if len(events) > self.pool_size:
            raise CausalClockError(
                f"Event count {len(events)} exceeds pool_size={self.pool_size} in a single tick."
            )
        if wall_tick is None:
            self._wall_ticks += 1
            wt = self._wall_ticks
        else:
            wt = _req_strict_int(wall_tick, "wall_tick")
            if wt < self._wall_ticks or wt < 0:
                raise CausalClockError(
                    f"Non-monotonic wall_tick={wt} < current wall_ticks={self._wall_ticks}."
                )
            self._wall_ticks = wt

        self._conventional_steps += self.pool_size
        silent_loci = self.pool_size - len(events)
        self._idle_wakes_avoided += silent_loci

        interp = self.interpreter if interpreter is None else interpreter
        results: list[CausalStepResult] = []
        for ev in events:
            if isinstance(ev, CausalEvent):
                lid, obs, pred, svec = (
                    ev.locus_id,
                    ev.observed_dist,
                    ev.predicted_dist,
                    ev.specialist_vector,
                )
            elif isinstance(ev, tuple) and len(ev) in (2, 3):
                lid = ev[0]
                obs = ev[1]
                pred = ev[2] if len(ev) == 3 else None
                svec = None
            else:
                raise CausalClockError(
                    "Each tick event must be a CausalEvent or (locus_id, observed[, predicted]) tuple."
                )
            results.append(
                self._evaluate_single(
                    lid,
                    obs,
                    pred,
                    wall_tick=wt,
                    update_prior=update_prior,
                    specialist_vector=svec,
                    interpreter=interp,
                )
            )
        return results

    def state_digest(self) -> str:
        """Deterministic SHA-256 over all instantiated locus clocks and VLKC capsule digests."""
        entries = [
            {
                "capsule_digest": cell.vlkc_capsule.capsule_digest,
                "locus_id": lid,
                "virtual_tick": cell.virtual_clock.current_tick,
                "wake_count": cell.virtual_clock.wake_count,
            }
            for lid, cell in sorted(self._cells.items())
        ]
        return domain_digest("vl.causal-clock-state.v1", {"cells": entries})

    def build_receipt(self) -> dict[str, Any]:
        """Emit a deterministic zero-float `vl.causal-clock-os.v1` canonical receipt."""
        eps_ppm = int(round(self.epsilon_kl * 1_000_000))
        body: dict[str, Any] = {
            "active_steps": self._active_steps,
            "address_space_size": ADDRESS_SPACE_SIZE,
            "causal_ticks": self._causal_ticks,
            "conventional_steps": self._conventional_steps,
            "energy_ratio_ppm": self.energy_ratio_ppm,
            "epsilon_nats_ppm": eps_ppm,
            "idle_wakes_avoided": self._idle_wakes_avoided,
            "instantiated_loci": self.instantiated_loci,
            "os_id": self.os_id,
            "pool_size": self.pool_size,
            "schema": CAUSAL_CLOCK_SCHEMA,
            "state_digest": self.state_digest(),
            "total_jumped_steps": self._total_jumped_steps,
            "wall_ticks": self._wall_ticks,
        }
        validate_canonical_metadata_v1(body)
        receipt = dict(body)
        receipt["receipt_digest"] = domain_digest(CAUSAL_CLOCK_SCHEMA, body)
        return receipt


def verify_causal_clock_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verification of a `vl.causal-clock-os.v1` canonical receipt."""
    if not isinstance(receipt, Mapping):
        raise CausalClockError("Receipt must be a mapping.")
    expected_keys = {
        "active_steps",
        "address_space_size",
        "causal_ticks",
        "conventional_steps",
        "energy_ratio_ppm",
        "epsilon_nats_ppm",
        "idle_wakes_avoided",
        "instantiated_loci",
        "os_id",
        "pool_size",
        "receipt_digest",
        "schema",
        "state_digest",
        "total_jumped_steps",
        "wall_ticks",
    }
    if set(receipt.keys()) != expected_keys:
        raise CausalClockError("Receipt has missing or unexpected keys.")
    validate_canonical_metadata_v1(receipt)
    if receipt["schema"] != CAUSAL_CLOCK_SCHEMA:
        raise CausalClockError(f"Expected schema {CAUSAL_CLOCK_SCHEMA!r}, got {receipt['schema']!r}.")
    if type(receipt["os_id"]) is not str or not receipt["os_id"].strip():
        raise CausalClockError("os_id must be a non-empty string.")
    if receipt["address_space_size"] != ADDRESS_SPACE_SIZE:
        raise CausalClockError("address_space_size must equal 2^24 (16,777,216).")

    for k in (
        "active_steps",
        "causal_ticks",
        "conventional_steps",
        "epsilon_nats_ppm",
        "idle_wakes_avoided",
        "instantiated_loci",
        "total_jumped_steps",
        "wall_ticks",
    ):
        v = _req_strict_int(receipt[k], k)
        if v < 0 or v > MAX_SAFE_INTEGER:
            raise CausalClockError(f"{k} out of valid non-negative safe integer range.")

    ps = _req_strict_int(receipt["pool_size"], "pool_size")
    if not (1 <= ps <= ADDRESS_SPACE_SIZE):
        raise CausalClockError("pool_size out of range.")
    if receipt["active_steps"] + receipt["idle_wakes_avoided"] != receipt["conventional_steps"]:
        raise CausalClockError(
            "Conservation invariant violated: active_steps + idle_wakes_avoided != conventional_steps."
        )
    expected_ppm = (
        0
        if receipt["conventional_steps"] == 0
        else min(1_000_000, (1_000_000 * receipt["active_steps"]) // receipt["conventional_steps"])
    )
    if receipt["energy_ratio_ppm"] != expected_ppm:
        raise CausalClockError(
            f"energy_ratio_ppm mismatch: declared {receipt['energy_ratio_ppm']} != expected {expected_ppm}."
        )
    for dk in ("state_digest", "receipt_digest"):
        dv = receipt[dk]
        if type(dv) is not str or _HEX64_RE.fullmatch(dv) is None:
            raise CausalClockError(f"{dk} must be a 64-char lowercase hex SHA-256 digest.")

    body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    expected_dg = domain_digest(CAUSAL_CLOCK_SCHEMA, body)
    if receipt["receipt_digest"] != expected_dg:
        raise CausalClockError("Causal-Clock receipt_digest mismatch (tampering detected).")
    return dict(receipt)


__all__ = [
    "CAUSAL_CLOCK_SCHEMA",
    "CausalClockError",
    "CausalClockOS",
    "CausalEvent",
    "CausalStepResult",
    "kl_divergence",
    "verify_causal_clock_receipt",
]
