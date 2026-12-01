r"""Five-Tier Model-to-Virtual-Layer Lifter (`VirtualLayerModelLifter`),
Sheaf-Audited Cross-Architecture Trace Harvester (`MultiModelTraceHarvester`),
and Trainable Raw-Format Native VL Active Perceiver-Navigator (`RawFormatVLStudent`)
(`adapters/intelligence/lifting_and_distill.py`).

Governing Equations:
1. **Amortized Lifting Cost:**
   $$\mathbf{C}_{\text{VL}}(t) = p_{\text{lift}}(t)\,\mathbf{C}_{\text{VL-Ground}}
     + \bigl(1 - p_{\text{lift}}(t)\bigr)\bigl(\mathbf{C}_{\text{teacher}} + \mathbf{C}_{\text{expand}}\bigr).$$
2. **Joint Cross-Architecture CKA + Raw-Format Action Distillation:**
   $$\mathcal{L}(\theta) = \mathcal{L}_{\text{action}} + \lambda_{\text{CKA}}\bigl(1 - \operatorname{CKA}(H G_\theta H,\, \bar{L}_{\text{honest}})\bigr) + \lambda_{\text{pred}}\,\|\hat{z}_\theta - \bar{z}\|_2^2,$$
   with exact analytical batch gradient $\frac{\partial \mathcal{L}_{\text{CKA}}}{\partial X} = -2\bigl(\frac{1}{n}\bar{L} - \frac{s}{n^3} K\bigr) X$.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any
import urllib.parse

import numpy as np

from adapters.cuda import VramResidentPool
from vl.authority import PAGE_SIZE_BYTES, AuthorityRefusedError, EffectLedger, PageSpace, ReceiverHypervisor
from vl.canonical import canonical_bytes, domain_digest, parse_strict_json, sha256_hex
from vl.ground import NavigationCostVector
from vl.hankel import HankelPredictiveLaw, learn_hankel_predictive_law
from vl.perception import (
    ActiveStreamObserver,
    DeterministicFeatureHasher,
    StreamRoute,
    StructuralObservation,
    build_latent_field,
    check_fiber_factorization,
    observe_raw_artifact,
    predict_contextual_residuals,
)
from vl.sheaf import CellularSheaf
from vl.triad import EpistemicStatus
from vl.vi_protocol import CenteredGramRelationalSketch

RAW_VL_ACTIONS: tuple[str, ...] = (
    "DOM_FOLLOW_LINK",
    "DOM_SUBMIT_FORM",
    "JSON_EXTRACT",
    "TABLE_QUERY",
    "HTTP_HANDLE_STATUS",
    "ZOOM_BYTE_RANGE",
    "ESCALATE_TEACHER",
    "REFUSE",
)


class LiftingError(ValueError):
    """Raised on invalid lifting registration or malformed distillation batch."""


# ============================================================================
# 1. Five-Tier Practical Model-to-Virtual-Layer Lifter
# ============================================================================


@dataclass(frozen=True)
class LiftExecutionReceipt:
    model_id: str
    intention_id: str
    tier_used: int
    tier_name: str
    lifted: bool
    teacher_called: bool
    input_digest: str
    output_digest: str
    refusal_reason: str | None
    receipt_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_digest": self.input_digest,
            "intention_id": self.intention_id,
            "lifted": self.lifted,
            "model_id": self.model_id,
            "output_digest": self.output_digest,
            "receipt_digest": self.receipt_digest,
            "refusal_reason": self.refusal_reason,
            "schema": "vl.lift-receipt.v1",
            "teacher_called": self.teacher_called,
            "tier_name": self.tier_name,
            "tier_used": self.tier_used,
        }


class VirtualLayerModelLifter:
    r"""Practical Five-Tier Lifting Engine sitting in front of any teacher model/operator.

    - **Tier 0 (`TIER0_CAS_RESULT_PIN`)**: Exact `(model_id, intention_id, input_digest)` CAS hit.
    - **Tier 1 (`TIER1_FIBER_QUOTIENT`)**: Lean-grounded `FiberFactorization` quotient $g_{\text{VL}} \circ q$.
    - **Tier 2 (`TIER2_HANKEL_REALIZATION`)**: Exact rational weighted Hankel law (`vl.hankel PBG-005`)
      with monotone counterexample basis expansion.
    - **Tier 3 (`TIER3_SUBSPACE_OPERATOR`)**: Monotone `SHAPE-010` orthonormal Gram-Schmidt subspace
      operator with **mandatory linearity witness verification** and honest refusal on off-subspace
      vectors (`LIFT_REFUSED_OFF_SUBSPACE`), novel stream steps (`LIFT_REFUSED_NOVEL`), or nonlinear
      teachers (`LIFT_REFUSED_NONLINEAR_SUBSPACE`).
    - **Tier 4 (`TIER4_TEACHER_FALLBACK`)**: Invokes teacher ONLY on Tier 0–3 refusal, caching and
      harvesting the verified observation to monotonically expand lower tiers.
    """

    def __init__(
        self,
        *,
        model_id: str,
        intention_id: str,
        page_space: PageSpace | None = None,
        max_subspace_rank: int = 16,
        subspace_tol: float = 1e-5,
        linearity_tol: float = 1e-4,
        observer_dim: int = 32,
    ) -> None:
        if not model_id or not intention_id:
            raise LiftingError("model_id and intention_id must be non-empty.")
        self.model_id = model_id
        self.intention_id = intention_id
        self.page_space = page_space if page_space is not None else PageSpace()
        self.max_subspace_rank = int(max_subspace_rank)
        self.subspace_tol = float(subspace_tol)
        self.linearity_tol = float(linearity_tol)

        # Tier 0 CAS Result Pin map: input_digest -> (page_digests, byte_len, output_sha)
        self._tier0_cas: dict[str, tuple[tuple[str, ...], int, str]] = {}

        # Tier 1 Fiber Quotient map
        self._tier1_observe: Callable[[Any], Hashable] | None = None
        self._tier1_map: dict[Hashable, Any] = {}

        # Tier 2 Exact Rational Hankel Law
        self._tier2_hankel: HankelPredictiveLaw | None = None
        self._tier2_alphabet: tuple[str, ...] = ()
        self._tier2_probe_fn: Callable[[str], Any] | None = None
        self._tier2_counterexamples: list[str] = []

        # Tier 3 Monotone Orthonormal Subspace (`Q_k` [d_in, k], `Y_k` [d_out, k])
        self._q_basis: list[np.ndarray] = []
        self._y_basis: list[np.ndarray] = []
        self._basis_inputs: list[np.ndarray] = []
        self._verified_dims: set[int] = set()
        self._verified_pairs: set[tuple[int, int]] = set()
        self._linear_witnesses_verified: int = 0
        self._subspace_linearity_refused: bool = False
        self._active_observer = ActiveStreamObserver(
            dimension=observer_dim, stream_id=f"lift:{model_id}:{intention_id}"
        )

        # Accounting
        self.total_calls: int = 0
        self.lifted_calls: int = 0
        self.teacher_calls: int = 0
        self.tier_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}

    def _emit_receipt(
        self,
        *,
        tier_used: int,
        tier_name: str,
        lifted: bool,
        teacher_called: bool,
        input_digest: str,
        output_digest: str,
        refusal_reason: str | None = None,
    ) -> LiftExecutionReceipt:
        self.total_calls += 1
        self.tier_counts[tier_used] = self.tier_counts.get(tier_used, 0) + 1
        if lifted:
            self.lifted_calls += 1
        if teacher_called:
            self.teacher_calls += 1
        body = {
            "input_digest": input_digest,
            "intention_id": self.intention_id,
            "lifted": lifted,
            "model_id": self.model_id,
            "output_digest": output_digest,
            "refusal_reason": refusal_reason,
            "schema": "vl.lift-receipt.v1",
            "teacher_called": teacher_called,
            "tier_name": tier_name,
            "tier_used": tier_used,
        }
        return LiftExecutionReceipt(
            model_id=self.model_id,
            intention_id=self.intention_id,
            tier_used=tier_used,
            tier_name=tier_name,
            lifted=lifted,
            teacher_called=teacher_called,
            input_digest=input_digest,
            output_digest=output_digest,
            refusal_reason=refusal_reason,
            receipt_digest=domain_digest("vl.lift-receipt.v1", body),
        )

    @property
    def amortized_lift_ratio(self) -> float:
        return (self.lifted_calls / float(self.total_calls)) if self.total_calls > 0 else 0.0

    # --- Tier 0 helpers ---
    def _pin_result(self, input_digest: str, json_result: Any) -> str:
        raw = canonical_bytes(json_result)
        sha = sha256_hex(raw)
        digs = (
            tuple(
                self.page_space.put_page(raw[off : off + PAGE_SIZE_BYTES])
                for off in range(0, len(raw), PAGE_SIZE_BYTES)
            )
            if raw
            else (self.page_space.put_page(b""),)
        )
        self._tier0_cas[input_digest] = (digs, len(raw), sha)
        return sha

    def _lookup_pin(self, input_digest: str) -> tuple[Any, str] | None:
        entry = self._tier0_cas.get(input_digest)
        if entry is None:
            return None
        digs, blen, exp_sha = entry
        raw = b"".join(self.page_space.get_page(d) for d in digs)[:blen]
        if sha256_hex(raw) != exp_sha:
            raise AuthorityRefusedError("Corrupted Tier-0 CAS pinned result in PageSpace.")
        return parse_strict_json(raw), exp_sha

    # --- Tier 1 registration & query ---
    def register_fiber_quotient(
        self,
        states: Sequence[Any],
        observe_fn: Callable[[Any], Hashable],
        target_fn: Callable[[Any], Any],
    ) -> dict[str, Any]:
        """Attempt exact `FiberFactorization` lifting; refuses with counterexample if non-factorable."""
        check = check_fiber_factorization(states, observe_fn, target_fn)
        if check["sufficient"]:
            self._tier1_observe = observe_fn
            self._tier1_map = dict(check["factored_map"])
        return check

    def eval_discrete(
        self, state: Any, teacher_fn: Callable[[Any], Any]
    ) -> tuple[Any, LiftExecutionReceipt]:
        """Evaluate a discrete state through Tier 0 CAS -> Tier 1 Fiber Quotient -> Tier 4 Fallback."""
        in_dg = domain_digest("vl.lift-discrete-in.v1", {"model": self.model_id, "state": state})
        pinned = self._lookup_pin(in_dg)
        if pinned is not None:
            val, out_dg = pinned
            return val, self._emit_receipt(
                tier_used=0,
                tier_name="TIER0_CAS_RESULT_PIN",
                lifted=True,
                teacher_called=False,
                input_digest=in_dg,
                output_digest=out_dg,
            )
        if self._tier1_observe is not None:
            obs = self._tier1_observe(state)
            if obs in self._tier1_map:
                val = self._tier1_map[obs]
                out_dg = sha256_hex(canonical_bytes(val))
                return val, self._emit_receipt(
                    tier_used=1,
                    tier_name="TIER1_FIBER_QUOTIENT",
                    lifted=True,
                    teacher_called=False,
                    input_digest=in_dg,
                    output_digest=out_dg,
                )
        val = teacher_fn(state)
        out_dg = self._pin_result(in_dg, val)
        return val, self._emit_receipt(
            tier_used=4,
            tier_name="TIER4_TEACHER_FALLBACK",
            lifted=False,
            teacher_called=True,
            input_digest=in_dg,
            output_digest=out_dg,
            refusal_reason="OUTSIDE_CERTIFIED_QUOTIENT_DOMAIN",
        )

    # --- Tier 2 Exact Rational Hankel registration & query ---
    def register_hankel_law(
        self,
        alphabet: Sequence[str],
        probe_fn: Callable[[str], Any],
        *,
        max_depth: int = 3,
        max_rank: int = 16,
    ) -> HankelPredictiveLaw:
        self._tier2_alphabet = tuple(alphabet)
        self._tier2_probe_fn = probe_fn
        self._tier2_counterexamples = []
        law = learn_hankel_predictive_law(
            self._tier2_alphabet, probe_fn, max_depth=max_depth, max_rank=max_rank
        )
        self._tier2_hankel = law
        return law

    def refine_hankel_with_counterexample(
        self, counterexample_word: str, *, max_depth: int = 3, max_rank: int = 16
    ) -> HankelPredictiveLaw:
        if self._tier2_probe_fn is None or not self._tier2_alphabet:
            raise LiftingError("No Hankel law registered to refine.")
        if counterexample_word not in self._tier2_counterexamples:
            self._tier2_counterexamples.append(counterexample_word)
        law = learn_hankel_predictive_law(
            self._tier2_alphabet,
            self._tier2_probe_fn,
            max_depth=max_depth,
            max_rank=max_rank,
            counterexamples=self._tier2_counterexamples,
        )
        self._tier2_hankel = law
        return law

    def eval_word_hankel(
        self, word: str, teacher_probe_fn: Callable[[str], Any]
    ) -> tuple[Any, LiftExecutionReceipt]:
        """Evaluate symbolic trace word via Tier 2 Exact Hankel Law when admitted, else Tier 4."""
        in_dg = domain_digest("vl.lift-word.v1", {"model": self.model_id, "word": word})
        if self._tier2_hankel is not None and all(ch in self._tier2_hankel.transitions for ch in word):
            pred = self._tier2_hankel.predict(word)
            out_dg = sha256_hex(f"{pred.numerator}/{pred.denominator}".encode())
            return pred, self._emit_receipt(
                tier_used=2,
                tier_name="TIER2_HANKEL_REALIZATION",
                lifted=True,
                teacher_called=False,
                input_digest=in_dg,
                output_digest=out_dg,
            )
        val = teacher_probe_fn(word)
        out_dg = sha256_hex(str(val).encode("utf-8"))
        return val, self._emit_receipt(
            tier_used=4,
            tier_name="TIER4_TEACHER_FALLBACK",
            lifted=False,
            teacher_called=True,
            input_digest=in_dg,
            output_digest=out_dg,
            refusal_reason="SYMBOL_OUTSIDE_HANKEL_ALPHABET",
        )

    # --- Tier 3 Monotone Certified Orthonormal Subspace Operator (`SHAPE-010`) ---
    def eval_vector(
        self,
        x_vec: np.ndarray,
        teacher_fn: Callable[[np.ndarray], np.ndarray],
        *,
        allow_tier0_pin: bool = True,
    ) -> tuple[np.ndarray, LiftExecutionReceipt]:
        """Evaluate continuous vector `x_vec` through Tier 0 -> Tier 3 Certified Subspace -> Tier 4 Teacher."""
        x64 = np.asarray(x_vec, dtype=np.float64).ravel()
        if x64.size == 0 or not np.isfinite(x64).all():
            raise LiftingError("Input vector must be non-empty and finite.")
        if self._q_basis and x64.shape != self._q_basis[0].shape:
            raise LiftingError(
                f"Input vector length {x64.shape[0]} does not match subspace dimension {self._q_basis[0].shape[0]}."
            )
        x_norm_f32 = np.ascontiguousarray(np.where(x64 == 0.0, 0.0, x64).astype(np.float32))
        in_dg = domain_digest(
            "vl.lift-vector-in.v1",
            {
                "intention": self.intention_id,
                "model": self.model_id,
                "vec_sha256": sha256_hex(x_norm_f32.tobytes()),
            },
        )

        # Tier 0 exact vector pin
        if allow_tier0_pin:
            pinned = self._lookup_pin(in_dg)
            if pinned is not None:
                arr_list, out_dg = pinned
                return np.asarray(arr_list, dtype=np.float32), self._emit_receipt(
                    tier_used=0,
                    tier_name="TIER0_CAS_RESULT_PIN",
                    lifted=True,
                    teacher_called=False,
                    input_digest=in_dg,
                    output_digest=out_dg,
                )

        stream_step = self._active_observer.observe_vector(x64.tolist(), unit_id=in_dg[:12])
        refusal_reason: str | None = None

        # Compute projection onto current orthonormal basis Q_k (two-pass MGS)
        x_norm = float(np.linalg.norm(x64))
        coeffs: list[float] = []
        residual_vec = x64.copy()
        for q in self._q_basis:
            c1 = float(np.dot(q, residual_vec))
            residual_vec = residual_vec - c1 * q
            c2 = float(np.dot(q, residual_vec))
            residual_vec = residual_vec - c2 * q
            coeffs.append(c1 + c2)
        res_norm = float(np.linalg.norm(residual_vec))
        rel_res = res_norm / max(1.0, x_norm)

        in_span = bool(self._q_basis) and (rel_res <= self.subspace_tol)
        if in_span and not self._subspace_linearity_refused:
            y_pred = np.zeros_like(self._y_basis[0], dtype=np.float64)
            for c, y_q in zip(coeffs, self._y_basis):
                y_pred += c * y_q
            active_tol = max(1e-9, self.subspace_tol * max(1.0, x_norm))
            active_dims = sorted(j for j, c in enumerate(coeffs) if abs(c) > active_tol)
            active_set = set(active_dims)
            all_pairs_verified = all(
                (active_dims[a], active_dims[b]) in self._verified_pairs
                for a in range(len(active_dims))
                for b in range(a + 1, len(active_dims))
            )
            all_active_verified = (
                self._linear_witnesses_verified >= 1
                and active_set.issubset(self._verified_dims)
                and all_pairs_verified
            )
            if all_active_verified and stream_step.route != StreamRoute.NOVEL:
                y_f32 = y_pred.astype(np.float32)
                out_dg = sha256_hex(y_f32.tobytes())
                return y_f32, self._emit_receipt(
                    tier_used=3,
                    tier_name="TIER3_SUBSPACE_OPERATOR",
                    lifted=True,
                    teacher_called=False,
                    input_digest=in_dg,
                    output_digest=out_dg,
                )
            # Verify linearity witness (or NOVEL alarm / newly expanded unverified basis dim/pair) against real teacher!
            y_true = np.asarray(teacher_fn(x64.astype(np.float32)), dtype=np.float64).ravel()
            if not np.isfinite(y_true).all():
                raise LiftingError("Non-finite teacher output in eval_vector.")
            lin_err = float(np.linalg.norm(y_true - y_pred)) / max(1.0, float(np.linalg.norm(y_true)))
            if lin_err <= self.linearity_tol:
                # A trivial exact duplicate of a basis-defining input NEVER proves linearity (holds for any f)!
                is_trivial_dup = x_norm <= 1e-12 or any(
                    float(np.linalg.norm(x64 - b_in)) / max(1.0, x_norm) <= 1e-3
                    for b_in in self._basis_inputs
                )
                if is_trivial_dup:
                    refusal_reason = "TRIVIAL_BASIS_DUPLICATE_NOT_WITNESS"
                else:
                    witness_support = sorted(
                        j for j, c in enumerate(coeffs) if abs(c) > 1e-3 * x_norm
                    )
                    # A positive ray multiple of a multi-axis basis input only tests 1-homogeneity on that ray,
                    # NOT independent axis scaling or cross-axis additivity (e.g. f(x) = ||x||).
                    is_pos_ray_of_basis = any(
                        (float(np.linalg.norm(b_in)) > 1e-12)
                        and (float(np.dot(x64, b_in)) / (x_norm * float(np.linalg.norm(b_in))) >= 1.0 - 1e-3)
                        for b_in in self._basis_inputs
                    )
                    if len(witness_support) >= 2 and is_pos_ray_of_basis:
                        refusal_reason = "BASIS_RAY_MULTIPLE_NOT_ADDITIVITY_WITNESS"
                    else:
                        self._verified_dims.update(witness_support)
                        if len(witness_support) >= 2:
                            for a in range(len(witness_support)):
                                for b in range(a + 1, len(witness_support)):
                                    self._verified_pairs.add((witness_support[a], witness_support[b]))
                        self._linear_witnesses_verified += 1
                        refusal_reason = (
                            "LINEARITY_WITNESS_CALIBRATION"
                            if stream_step.route != StreamRoute.NOVEL
                            else "LIFT_REFUSED_NOVEL_VERIFIED"
                        )
            else:
                # Teacher is genuinely nonlinear on this span -> permanently refuse linear subspace lift!
                self._subspace_linearity_refused = True
                self._verified_dims.clear()
                self._verified_pairs.clear()
                refusal_reason = "LIFT_REFUSED_NONLINEAR_SUBSPACE"
            y_f32 = y_true.astype(np.float32)
            out_dg = (
                self._pin_result(in_dg, [float(v) for v in y_f32])
                if allow_tier0_pin
                else sha256_hex(y_f32.tobytes())
            )
            return y_f32, self._emit_receipt(
                tier_used=4,
                tier_name="TIER4_TEACHER_FALLBACK",
                lifted=False,
                teacher_called=True,
                input_digest=in_dg,
                output_digest=out_dg,
                refusal_reason=refusal_reason,
            )

        # Honest refusal: off-subspace or nonlinear teacher -> run Tier 4 teacher & expand basis
        if self._subspace_linearity_refused:
            refusal_reason = "LIFT_REFUSED_NONLINEAR_SUBSPACE"
        else:
            refusal_reason = "LIFT_REFUSED_OFF_SUBSPACE"
        y_true = np.asarray(teacher_fn(x64.astype(np.float32)), dtype=np.float64).ravel()
        if not np.isfinite(y_true).all():
            raise LiftingError("Non-finite teacher output in eval_vector.")
        if not self._subspace_linearity_refused and len(self._q_basis) < self.max_subspace_rank and res_norm > 1e-12:
            # Orthonormal basis expansion: q_new = residual_vec / res_norm,
            # y_q_new = (y_true - sum_i c_i y_i) / res_norm (exact linear operator column on q_new!).
            # Note: new basis dimension index is NOT added to `_verified_dims` until independently witnessed!
            y_rem = y_true.copy()
            for c, y_q in zip(coeffs, self._y_basis):
                y_rem = y_rem - c * y_q
            self._q_basis.append(residual_vec / res_norm)
            self._y_basis.append(y_rem / res_norm)
            self._basis_inputs.append(x64.copy())

        y_f32 = y_true.astype(np.float32)
        out_dg = (
            self._pin_result(in_dg, [float(v) for v in y_f32])
            if allow_tier0_pin
            else sha256_hex(y_f32.tobytes())
        )
        return y_f32, self._emit_receipt(
            tier_used=4,
            tier_name="TIER4_TEACHER_FALLBACK",
            lifted=False,
            teacher_called=True,
            input_digest=in_dg,
            output_digest=out_dg,
            refusal_reason=refusal_reason,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "amortized_lift_ratio": round(self.amortized_lift_ratio, 6),
            "intention_id": self.intention_id,
            "lifted_calls": self.lifted_calls,
            "linear_witnesses_verified": self._linear_witnesses_verified,
            "model_id": self.model_id,
            "subspace_linearity_refused": self._subspace_linearity_refused,
            "subspace_rank": len(self._q_basis),
            "teacher_calls": self.teacher_calls,
            "tier_counts": dict(self.tier_counts),
            "total_calls": self.total_calls,
            "verified_basis_dims": sorted(self._verified_dims),
            "verified_basis_pairs": [list(p) for p in sorted(self._verified_pairs)],
        }


# ============================================================================
# 2. Sheaf-Audited Cross-Architecture Trace Harvester (`vl.trace-harvest.v1`)
# ============================================================================


@dataclass(frozen=True)
class HarvestedTrace:
    trace_id: str
    raw_payload: bytes
    modality: str
    observation: StructuralObservation
    intention_tag: str
    consensus_action: str
    target_unit_id: str | None
    honest_teachers: tuple[str, ...]
    quarantined_teachers: tuple[str, ...]
    teacher_hidden_by_id: Mapping[str, np.ndarray]  # teacher_id -> 1D hidden vector [d_m]
    sheaf_consistent: bool
    sheaf_bundle: Mapping[str, Any] | None
    trace_digest: str


class MultiModelTraceHarvester:
    """Harvests verified trajectories from heterogeneous teacher models running through the Virtual Layer.

    Uses exact-Q `CellularSheaf` $H^1$ coboundary auditing (`vl.sheaf-bundle.v1`, independently
    verifiable by `audit.py` & `audit.mjs`) to filter out Byzantine/divergent teachers before
    admitting trajectories for native VL student distillation!
    """

    def __init__(self) -> None:
        self.admitted_traces: list[HarvestedTrace] = []
        self.quarantined_counts: dict[str, int] = {}
        self.total_rounds: int = 0

    def harvest_round(
        self,
        *,
        trace_id: str,
        raw_payload: bytes | str,
        intention_tag: str,
        teacher_responses: Mapping[str, Mapping[str, Any]],
        source: str = "raw-wire",
        modality: str = "auto",
    ) -> HarvestedTrace:
        """Audit teacher votes via `CellularSheaf` $H^1$ and admit sheaf-certified trace."""
        if not teacher_responses:
            raise LiftingError("harvest_round requires at least one teacher response.")
        data = raw_payload.encode("utf-8") if isinstance(raw_payload, str) else bytes(raw_payload)
        obs = observe_raw_artifact(data, source=source, modality=modality)
        self.total_rounds += 1

        active_ids = sorted(teacher_responses.keys())
        votes: dict[str, str] = {}
        for tid in active_ids:
            act = str(teacher_responses[tid]["action"])
            if act not in RAW_VL_ACTIONS:
                raise LiftingError(f"Unknown raw action {act!r} from teacher {tid!r}.")
            votes[tid] = act

        # Strict majority consensus check
        counts: dict[str, int] = {}
        for act in votes.values():
            counts[act] = counts.get(act, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        top_act, top_cnt = ranked[0]
        has_strict_majority = (len(active_ids) == 1) or (
            top_cnt * 2 > len(active_ids) and (len(ranked) == 1 or ranked[0][1] > ranked[1][1])
        )

        action_codes = {a: i for i, a in enumerate(RAW_VL_ACTIONS)}
        sheaf_bundle: dict[str, Any] | None = None
        if not has_strict_majority:
            consensus_action = "ESCALATE_TEACHER"
            honest: tuple[str, ...] = ()
            quarantined: tuple[str, ...] = ()
            sheaf_ok = False
        else:
            consensus_action = top_act
            maj_code = action_codes[consensus_action]
            vertices = ["__consensus_ref__", *active_ids]
            s_edges: list[tuple[str, str, str, int, int]] = []
            discrepancies: dict[str, int] = {}
            for u in active_ids:
                e_ref = f"ref->{u}"
                s_edges.append((e_ref, "__consensus_ref__", u, 1, 1))
                discrepancies[e_ref] = 0
                e_obs = f"obs->{u}"
                s_edges.append((e_obs, "__consensus_ref__", u, 1, 1))
                discrepancies[e_obs] = action_codes[votes[u]] - maj_code
            sheaf = CellularSheaf.scalar_graph(vertices, s_edges)
            sheaf_res = sheaf.resolve(discrepancies)
            sheaf_ok = bool(sheaf_res.consistent)
            sheaf_bundle = dict(sheaf_res.bundle)
            if sheaf_ok:
                honest = tuple(active_ids)
                quarantined = ()
            else:
                q_list = [
                    u for u in active_ids if (f"obs->{u}" in sheaf_res.inconsistent_edge_ids or votes[u] != consensus_action)
                ]
                quarantined = tuple(sorted(q_list))
                honest = tuple(u for u in active_ids if u not in quarantined)
                for q_tid in quarantined:
                    self.quarantined_counts[q_tid] = self.quarantined_counts.get(q_tid, 0) + 1

        # Majority target_unit_id among honest teachers
        target_uid: str | None = None
        if honest:
            unit_votes: dict[str | None, int] = {}
            for tid in honest:
                uid = teacher_responses[tid].get("target_unit_id")
                unit_votes[uid] = unit_votes.get(uid, 0) + 1
            target_uid = max(unit_votes.items(), key=lambda kv: (kv[1], str(kv[0])))[0]

        hidden_by_id: dict[str, np.ndarray] = {}
        for tid in honest:
            hv = teacher_responses[tid].get("hidden_vec")
            if hv is not None:
                arr = np.ascontiguousarray(hv, dtype=np.float64).ravel()
                if arr.size == 0 or not np.isfinite(arr).all():
                    raise LiftingError(f"Non-finite or empty hidden_vec from honest teacher {tid!r}.")
                hidden_by_id[tid] = arr

        dg = domain_digest(
            "vl.trace-harvest.v1",
            {
                "consensus_action": consensus_action,
                "honest_teachers": list(honest),
                "intention_tag": intention_tag,
                "modality": obs.modality,
                "observation_digest": obs.observation_digest,
                "quarantined_teachers": list(quarantined),
                "sheaf_consistent": sheaf_ok,
                "target_unit_id": target_uid,
                "trace_id": trace_id,
            },
        )
        trace = HarvestedTrace(
            trace_id=trace_id,
            raw_payload=data,
            modality=obs.modality,
            observation=obs,
            intention_tag=intention_tag,
            consensus_action=consensus_action,
            target_unit_id=target_uid,
            honest_teachers=honest,
            quarantined_teachers=quarantined,
            teacher_hidden_by_id=hidden_by_id,
            sheaf_consistent=sheaf_ok,
            sheaf_bundle=sheaf_bundle,
            trace_digest=dg,
        )
        self.admitted_traces.append(trace)
        return trace

    def compute_honest_teacher_gram_target(self, traces: Sequence[HarvestedTrace]) -> np.ndarray | None:
        """Build averaged basis-invariant double-centered unit-Frobenius Gram target across ALL honest teachers."""
        n = len(traces)
        if n < 2:
            return None
        common_teachers: set[str] | None = None
        for tr in traces:
            tset = set(tr.teacher_hidden_by_id.keys())
            common_teachers = tset if common_teachers is None else (common_teachers & tset)
        if not common_teachers:
            return None
        accum = np.zeros((n, n), dtype=np.float64)
        used = 0
        for tid in sorted(common_teachers):
            vecs = [tr.teacher_hidden_by_id[tid] for tr in traces]
            if len({v.shape for v in vecs}) != 1:
                raise LiftingError(f"Inconsistent hidden_vec shapes across traces for teacher {tid!r}.")
            mat = np.stack(vecs, axis=0)
            sketch = CenteredGramRelationalSketch.from_hidden_states(tid, mat.tolist())
            g_centered = np.asarray(sketch.centered_gram, dtype=np.float64)
            frob = float(sketch.frobenius_norm)
            if frob > 1e-12:
                accum += g_centered / frob
                used += 1
        if used == 0:
            return None
        avg = accum / float(used)
        avg = avg - avg.mean(axis=1, keepdims=True) - avg.mean(axis=0, keepdims=True) + avg.mean()
        frob = float(np.linalg.norm(avg, ord="fro"))
        return (avg / frob) if frob > 1e-12 else None


# ============================================================================
# 3. Trainable Native VL Active Perceiver-Navigator (`RawFormatVLStudent`)
#    & Receiver-Governed Raw Action Gate (`verify_student_action_admissibility`)
# ============================================================================


def _double_center_gram(x_bd: np.ndarray) -> tuple[np.ndarray, float]:
    g = x_bd @ x_bd.T
    k = g - g.mean(axis=1, keepdims=True) - g.mean(axis=0, keepdims=True) + g.mean()
    norm = float(np.linalg.norm(k, ord="fro"))
    return k, norm


def _linear_cka_and_grad(x_bd: np.ndarray, target_unit_l: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute exact `1 - LinearCKA(X, L_target)` and analytical gradient w.r.t. `X [B, D]`."""
    l_raw = np.asarray(target_unit_l, dtype=np.float64)
    n = int(x_bd.shape[0])
    if l_raw.shape != (n, n) or not np.isfinite(l_raw).all():
        raise LiftingError(f"target_unit_l must be finite shape ({n}, {n}), got {l_raw.shape}.")
    # Defensively enforce symmetry, double-centering, and unit Frobenius norm so gradient identity holds exactly
    l_sym = 0.5 * (l_raw + l_raw.T)
    l_ctr = l_sym - l_sym.mean(axis=1, keepdims=True) - l_sym.mean(axis=0, keepdims=True) + l_sym.mean()
    l_norm = float(np.linalg.norm(l_ctr, ord="fro"))
    if l_norm <= 1e-12:
        raise LiftingError("target_unit_l has degenerate zero centered Frobenius norm.")
    l_unit = l_ctr / l_norm

    k_mat, k_norm = _double_center_gram(x_bd)
    eps = 1e-9
    denom = k_norm + eps
    s = float(np.sum(k_mat * l_unit))
    cka = s / denom
    loss = 1.0 - cka
    # Exact derivative of s / (||K||_F + eps):
    # d(CKA)/dK = (1/denom)*L - (s / (denom^2 * max(||K||_F, eps))) * K
    d_cka_dk = (l_unit / denom) - (s / (denom * denom * max(k_norm, eps))) * k_mat
    grad_x = -2.0 * (d_cka_dk @ x_bd)
    return float(loss), grad_x


class RawFormatVLStudent:
    r"""Native Virtual Layer Active Perceiver-Navigator operating on raw internet & application formats.

    - **Zero external tokenizer:** ingests raw HTTP, HTML, JSON, CSV/TSV, text, and binary streams
      directly via `vl.perception.observe_raw_artifact` -> `LatentField` + contextual residuals.
    - **Trains jointly** on multi-model sheaf-audited traces (`MultiModelTraceHarvester`) with
      Action Cross-Entropy + Basis-Invariant Linear CKA + Predictive Latent Loss using exact analytical
      gradients (pure NumPy Adam, zero heavy framework requirement).
    - **Deploys directly into `VramResidentPool`** (INT4/FP4/FP32) and enforces `ReceiverHypervisor`
      admissibility before any raw internet/application action!
    """

    def __init__(
        self,
        *,
        obs_dim: int = 48,
        intent_dim: int = 16,
        hidden_dim: int = 64,
        seed: int = 73,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.intent_dim = int(intent_dim)
        self.hidden_dim = int(hidden_dim)
        self.in_dim = self.obs_dim + 2 + self.intent_dim  # [z_unit, residual, uncertainty, q_intent]
        self.n_actions = len(RAW_VL_ACTIONS)
        self._hasher = DeterministicFeatureHasher()

        rng = np.random.default_rng(seed)
        s1 = math.sqrt(2.0 / self.in_dim)
        s2 = math.sqrt(2.0 / self.hidden_dim)
        self.params: dict[str, np.ndarray] = {
            "W1": (rng.standard_normal((self.hidden_dim, self.in_dim)) * s1).astype(np.float64),
            "b1": np.zeros(self.hidden_dim, dtype=np.float64),
            "v_attn": (rng.standard_normal(self.hidden_dim) * 0.1).astype(np.float64),
            "W2": (rng.standard_normal((self.hidden_dim, self.hidden_dim)) * s2 * 0.5).astype(np.float64),
            "b2": np.zeros(self.hidden_dim, dtype=np.float64),
            "W_act": (rng.standard_normal((self.n_actions, self.hidden_dim)) * s2).astype(np.float64),
            "b_act": np.zeros(self.n_actions, dtype=np.float64),
            "W_pred": (rng.standard_normal((self.obs_dim, self.hidden_dim)) * s2).astype(np.float64),
            "b_pred": np.zeros(self.obs_dim, dtype=np.float64),
        }

    def encode_raw_observation(
        self,
        observation: StructuralObservation,
        intention_tag: str,
    ) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
        """Encode `StructuralObservation` + `intention_tag` into unit feature matrix `U [N_u, in_dim]` and mean latent `z_bar`."""
        field = build_latent_field(observation, dimension=self.obs_dim)
        preds = predict_contextual_residuals(field)
        pred_map = {p.target_id: p for p in preds}
        q_int = np.asarray(
            self._hasher.project({f"intent:{intention_tag}": 1.0, f"mod:{observation.modality}": 1.0}, self.intent_dim),
            dtype=np.float64,
        )
        if not field.nodes:
            raise LiftingError("Cannot encode StructuralObservation with 0 units.")
        rows: list[np.ndarray] = []
        latents: list[np.ndarray] = []
        unit_ids: list[str] = []
        for node in field.nodes:
            z = np.asarray(node.vector, dtype=np.float64)
            p = pred_map[node.unit_id]
            res = float(p.residual) if p.residual is not None else 0.0
            unc = float(p.uncertainty)
            rows.append(np.concatenate([z, np.array([res, unc], dtype=np.float64), q_int]))
            latents.append(z)
            unit_ids.append(node.unit_id)
        u_mat = np.stack(rows, axis=0)
        z_bar = np.mean(np.stack(latents, axis=0), axis=0)
        return u_mat, z_bar, tuple(unit_ids)

    def _forward_sample(self, u_mat: np.ndarray) -> dict[str, Any]:
        p = self.params
        a1 = u_mat @ p["W1"].T + p["b1"][None, :]        # [Nu, H]
        h1 = np.maximum(0.0, a1)                         # [Nu, H]
        attn_logits = h1 @ p["v_attn"]                   # [Nu]
        attn_shift = attn_logits - float(np.max(attn_logits))
        attn_exp = np.exp(attn_shift)
        alpha = attn_exp / float(np.sum(attn_exp))       # [Nu]
        r = alpha @ h1                                   # [H]
        a2 = p["W2"] @ r + p["b2"]                       # [H]
        h2 = np.maximum(0.0, a2)                         # [H]
        g = r + h2                                       # [H] residual internal state (CKA-aligned!)
        logits = p["W_act"] @ g + p["b_act"]             # [A]
        l_shift = logits - float(np.max(logits))
        probs = np.exp(l_shift)
        probs = probs / float(np.sum(probs))
        z_pred = p["W_pred"] @ g + p["b_pred"]           # [obs_dim]
        return {
            "a1": a1,
            "a2": a2,
            "alpha": alpha,
            "g": g,
            "h1": h1,
            "h2": h2,
            "logits": logits,
            "probs": probs,
            "r": r,
            "u_mat": u_mat,
            "z_pred": z_pred,
        }

    def train_on_harvested_traces(
        self,
        traces: Sequence[HarvestedTrace],
        *,
        target_teacher_gram: np.ndarray | None = None,
        epochs: int = 80,
        lr: float = 0.015,
        lambda_cka: float = 0.4,
        lambda_pred: float = 0.2,
        weight_decay: float = 1e-4,
    ) -> dict[str, Any]:
        """Train `RawFormatVLStudent` end-to-end on sheaf-audited traces with exact analytical gradients."""
        if not traces:
            raise LiftingError("Cannot train RawFormatVLStudent on empty trace set.")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise LiftingError("epochs must be a positive integer.")
        if not (math.isfinite(lr) and lr > 0.0 and math.isfinite(lambda_cka) and lambda_cka >= 0.0 and math.isfinite(lambda_pred) and lambda_pred >= 0.0):
            raise LiftingError("Invalid training hyperparameters.")
        act_to_idx = {a: i for i, a in enumerate(RAW_VL_ACTIONS)}
        encoded = [self.encode_raw_observation(tr.observation, tr.intention_tag) for tr in traces]
        labels = [act_to_idx[tr.consensus_action] for tr in traces]
        n = len(traces)
        if target_teacher_gram is not None and n >= 2 and lambda_cka > 0.0:
            t_arr = np.asarray(target_teacher_gram, dtype=np.float64)
            if t_arr.shape != (n, n) or not np.isfinite(t_arr).all():
                raise LiftingError(f"target_teacher_gram must be finite shape ({n}, {n}), got {t_arr.shape}.")

        # Adam state
        m_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        initial_loss = 0.0
        final_loss = 0.0
        initial_cka = 0.0
        final_cka = 0.0

        for ep in range(1, epochs + 1):
            caches = [self._forward_sample(u_mat) for u_mat, _, _ in encoded]
            g_batch = np.stack([c["g"] for c in caches], axis=0)  # [N, H]

            ce_loss = 0.0
            pred_loss = 0.0
            d_g_batch = np.zeros_like(g_batch)
            grads = {k: np.zeros_like(v) for k, v in self.params.items()}

            # CKA alignment across batch
            cka_loss = 0.0
            if target_teacher_gram is not None and n >= 2 and lambda_cka > 0.0:
                cka_loss, d_g_cka = _linear_cka_and_grad(g_batch, target_teacher_gram)
                d_g_batch += lambda_cka * d_g_cka
                cka_val = 1.0 - cka_loss
            else:
                cka_val = 0.0

            inv_n = 1.0 / float(n)
            for idx, (c, (_, z_bar, _), y_true) in enumerate(zip(caches, encoded, labels)):
                probs = c["probs"]
                ce_loss += -math.log(max(1e-12, float(probs[y_true]))) * inv_n
                d_logits = probs.copy()
                d_logits[y_true] -= 1.0
                d_logits *= inv_n

                grads["W_act"] += np.outer(d_logits, c["g"])
                grads["b_act"] += d_logits
                d_g = self.params["W_act"].T @ d_logits + d_g_batch[idx]

                # Predictive latent head gradient
                z_diff = c["z_pred"] - z_bar
                pred_loss += float(np.mean(z_diff**2)) * inv_n
                d_zpred = (2.0 * lambda_pred * inv_n / float(self.obs_dim)) * z_diff
                grads["W_pred"] += np.outer(d_zpred, c["g"])
                grads["b_pred"] += d_zpred
                d_g += self.params["W_pred"].T @ d_zpred

                # Residual block g = r + ReLU(W2 r + b2)
                d_a2 = d_g * (c["a2"] > 0.0)
                grads["W2"] += np.outer(d_a2, c["r"])
                grads["b2"] += d_a2
                d_r = d_g + self.params["W2"].T @ d_a2

                # Attention pooling r = alpha @ h1
                h1 = c["h1"]
                alpha = c["alpha"]
                d_alpha = h1 @ d_r
                dot_ad = float(np.dot(alpha, d_alpha))
                d_attn_logits = alpha * (d_alpha - dot_ad)
                grads["v_attn"] += h1.T @ d_attn_logits
                d_h1 = np.outer(alpha, d_r) + np.outer(d_attn_logits, self.params["v_attn"])

                d_a1 = d_h1 * (c["a1"] > 0.0)
                grads["W1"] += d_a1.T @ c["u_mat"]
                grads["b1"] += np.sum(d_a1, axis=0)

            tot_loss = ce_loss + lambda_cka * cka_loss + lambda_pred * pred_loss
            if ep == 1:
                initial_loss = tot_loss
                initial_cka = cka_val
            final_loss = tot_loss
            final_cka = cka_val

            # AdamW step
            b1_corr = 1.0 - beta1**ep
            b2_corr = 1.0 - beta2**ep
            for k, param in self.params.items():
                gk = grads[k] + (weight_decay * param if k.startswith("W") else 0.0)
                m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * gk
                v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (gk * gk)
                m_hat = m_adam[k] / b1_corr
                v_hat = v_adam[k] / b2_corr
                self.params[k] = param - lr * m_hat / (np.sqrt(v_hat) + eps)

        # Measure training accuracy
        correct = sum(
            1
            for tr in traces
            if self.predict_raw(tr.raw_payload, intention_tag=tr.intention_tag, modality=tr.modality)["action"]
            == tr.consensus_action
        )
        return {
            "epochs": epochs,
            "final_cka": round(final_cka, 6),
            "final_loss": round(final_loss, 6),
            "initial_cka": round(initial_cka, 6),
            "initial_loss": round(initial_loss, 6),
            "parameter_count": int(sum(v.size for v in self.params.values())),
            "train_accuracy": round(correct / float(n), 6),
            "traces_trained": n,
        }

    def predict_raw(
        self,
        raw_payload: bytes | str,
        *,
        intention_tag: str,
        source: str = "raw-input",
        modality: str = "auto",
    ) -> dict[str, Any]:
        """Predict raw-format action + highest-attention target unit directly from raw wire/app bytes."""
        obs = observe_raw_artifact(raw_payload, source=source, modality=modality)
        u_mat, _, unit_ids = self.encode_raw_observation(obs, intention_tag)
        c = self._forward_sample(u_mat)
        probs = c["probs"]
        top_idx = int(np.argmax(probs))
        attn_idx = int(np.argmax(c["alpha"]))
        top_unit = obs.unit_by_id(unit_ids[attn_idx])
        return {
            "action": RAW_VL_ACTIONS[top_idx],
            "confidence": round(float(probs[top_idx]), 6),
            "internal_state": [float(v) for v in c["g"]],
            "modality": obs.modality,
            "observation_digest": obs.observation_digest,
            "target_locator": top_unit.provenance.locator,
            "target_metadata": dict(top_unit.metadata),
            "target_unit_id": top_unit.unit_id,
        }

    def mount_into_vram_pool(
        self,
        pool: VramResidentPool,
        *,
        prefix: str = "vl_student",
        quant_mode: str = "int4",
        group_size: int | None = None,
    ) -> list[str]:
        """Upload trained student linear projections into `VramResidentPool` (`fp32`/`int8`/`int4`/`fp4`)."""
        keys: list[str] = []
        for name in ("W1", "W2", "W_act", "W_pred"):
            k = f"{prefix}.{name}"
            pool.put_or_get(
                k,
                self.params[name].astype(np.float32),
                quant_mode=quant_mode,
                group_size=group_size,
                pinned=True,
            )
            keys.append(k)
        return keys

    def predict_raw_from_pool(
        self,
        pool: VramResidentPool,
        raw_payload: bytes | str,
        *,
        intention_tag: str,
        prefix: str = "vl_student",
        source: str = "raw-input",
        modality: str = "auto",
    ) -> dict[str, Any]:
        """Execute mounted `RawFormatVLStudent` forward pass through GPU/CPU `VramResidentPool`!"""
        obs = observe_raw_artifact(raw_payload, source=source, modality=modality)
        u_mat, _, unit_ids = self.encode_raw_observation(obs, intention_tag)
        u_f32 = np.ascontiguousarray(u_mat, dtype=np.float32)
        a1 = pool.linear(f"{prefix}.W1", u_f32) + self.params["b1"].astype(np.float32)[None, :]
        h1 = np.maximum(np.float32(0.0), a1)
        attn_logits = (h1.astype(np.float64) @ self.params["v_attn"]).ravel()
        attn_exp = np.exp(attn_logits - float(np.max(attn_logits)))
        alpha = attn_exp / float(np.sum(attn_exp))
        r = (alpha @ h1.astype(np.float64)).astype(np.float32)[None, :]
        a2 = pool.linear(f"{prefix}.W2", r) + self.params["b2"].astype(np.float32)[None, :]
        g = r + np.maximum(np.float32(0.0), a2)
        logits = (pool.linear(f"{prefix}.W_act", g)[0] + self.params["b_act"].astype(np.float32)).astype(np.float64)
        probs = np.exp(logits - float(np.max(logits)))
        probs = probs / float(np.sum(probs))
        top_idx = int(np.argmax(probs))
        attn_idx = int(np.argmax(alpha))
        top_unit = obs.unit_by_id(unit_ids[attn_idx])
        return {
            "action": RAW_VL_ACTIONS[top_idx],
            "confidence": round(float(probs[top_idx]), 6),
            "executed_on_gpu": pool.on_gpu,
            "internal_state": [float(v) for v in g[0]],
            "modality": obs.modality,
            "observation_digest": obs.observation_digest,
            "target_locator": top_unit.provenance.locator,
            "target_metadata": dict(top_unit.metadata),
            "target_unit_id": top_unit.unit_id,
        }


_DANGEROUS_HTML_TAGS: frozenset[str] = frozenset(
    {"script", "iframe", "object", "embed", "applet", "svg", "math"}
)
_UNSAFE_URI_SCHEMES: tuple[str, ...] = ("javascript:", "data:", "vbscript:", "file:", "blob:", "about:")


def _check_safe_url(raw_url: str, approved_hosts_lower: frozenset[str]) -> str | None:
    """Return refusal reason if `raw_url` violates scheme, control-char, backslash, or host allowlist policy."""
    if not raw_url:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_url):
        return f"Refused URL containing control characters: {raw_url!r}."
    if "\\" in raw_url:
        return f"Refused URL containing backslash host/path confusion: {raw_url!r}."
    trimmed = raw_url.strip()
    if not trimmed:
        return None
    low = trimmed.lower()
    if low.startswith(_UNSAFE_URI_SCHEMES):
        return f"Refused unsafe URI scheme in {trimmed!r}."
    parsed = urllib.parse.urlparse(trimmed)
    if parsed.scheme and parsed.scheme.lower() not in ("http", "https"):
        return f"Refused scheme {parsed.scheme!r}."
    if trimmed.startswith("//") and not parsed.hostname:
        return f"Refused malformed protocol-relative URL {trimmed!r}."
    if parsed.hostname and parsed.hostname.lower() not in approved_hosts_lower:
        return f"Host {parsed.hostname!r} not in receiver approved_hosts."
    return None


def verify_student_action_admissibility(
    proposal: Mapping[str, Any],
    *,
    hypervisor: ReceiverHypervisor,
    approved_hosts: frozenset[str] = frozenset({"example.com", "api.example.com", "huggingface.co"}),
    allowed_actions: frozenset[str] = frozenset(RAW_VL_ACTIONS),
    min_confidence: float = 0.55,
    effect_ledger: EffectLedger | None = None,
) -> dict[str, Any]:
    r"""Enforce `PGT-001` & `ReceiverHypervisor` authority over every raw internet/app student action!

    - Low confidence $\to$ `ESCALATE_TEACHER` (never guesses side effects).
    - `javascript:` / `data:` / backslash / control-char URLs, `<script>`/`<iframe>`/`<object>`/`<embed>`
      nodes, inline `on*` event handlers, or unapproved remote hosts across ALL URL attributes
      (`href`, `action`, `formaction`, `src`, `location`) $\to$ `REFUSE`.
    - Exceeding `ReceiverHypervisor` ceilings or explicit uncertified epistemic status $\to$ `REFUSE`.
    """
    action = str(proposal.get("action", "REFUSE"))
    conf = float(proposal.get("confidence", 0.0))
    meta = proposal.get("target_metadata") or {}
    obs_dg = str(proposal.get("observation_digest", ""))
    approved_lower = frozenset(h.strip().lower() for h in approved_hosts if isinstance(h, str) and h.strip())

    if action not in allowed_actions:
        return {"admitted": False, "decision": "REFUSE", "reason": f"Action {action!r} not in receiver allowlist."}
    if action in ("REFUSE", "ESCALATE_TEACHER"):
        return {"admitted": False, "decision": action, "reason": "Student requested safe refusal/escalation."}
    if not math.isfinite(conf) or conf < min_confidence:
        return {
            "admitted": False,
            "decision": "ESCALATE_TEACHER",
            "reason": f"Confidence {conf:.3f} below threshold {min_confidence:.3f}; escalate to Tier 4 teacher.",
        }

    # Inert-HTML & Host Allowlist Security Gate for web/HTTP actions (inspect EVERY URL attribute!)
    if action in ("DOM_FOLLOW_LINK", "DOM_SUBMIT_FORM", "HTTP_HANDLE_STATUS"):
        tag = str(meta.get("tag", "")).strip().lower()
        if tag in _DANGEROUS_HTML_TAGS:
            return {
                "admitted": False,
                "decision": "REFUSE",
                "reason": f"Inert HTML contract forbids executing <{tag}> nodes.",
            }
        attr_names = meta.get("attr_names")
        if isinstance(attr_names, Sequence) and not isinstance(attr_names, (str, bytes)):
            if any(str(a).strip().lower().startswith("on") for a in attr_names):
                return {
                    "admitted": False,
                    "decision": "REFUSE",
                    "reason": "Inert HTML contract refuses inline on* event-handler targets.",
                }
        for url_field in ("action", "formaction", "href", "src", "location"):
            raw_val = meta.get(url_field)
            if raw_val is not None:
                refusal = _check_safe_url(str(raw_val), approved_lower)
                if refusal is not None:
                    return {"admitted": False, "decision": "REFUSE", "reason": refusal}

    # Respect caller-declared epistemic status; default to CERTIFIED_GROUND only after passing all receiver guards
    raw_ep = proposal.get("epistemic_status")
    if isinstance(raw_ep, EpistemicStatus):
        ep_status = raw_ep
    elif isinstance(raw_ep, str) and raw_ep.strip():
        try:
            ep_status = EpistemicStatus(raw_ep.strip().lower())
        except ValueError:
            return {"admitted": False, "decision": "REFUSE", "reason": f"Invalid epistemic_status {raw_ep!r}."}
    else:
        ep_status = EpistemicStatus.CERTIFIED_GROUND

    # ReceiverHypervisor resource & authority gate
    est_cost = NavigationCostVector(
        latency_ms=5.0,
        compute_ops=10_000.0,
        bytes_moved=4096.0,
        verification_ops=100.0,
        probe_count=1.0,
        fallback_risk=max(0.0, 1.0 - conf),
    )
    receipt_dg = domain_digest(
        "vl.student-action-admitted.v1",
        {
            "action": action,
            "confidence": round(conf, 6),
            "observation_digest": obs_dg,
            "target_unit_id": proposal.get("target_unit_id"),
        },
    )
    verdict = hypervisor.evaluate(
        proposal_id=f"vl-act-{receipt_dg[:16]}",
        ground_fingerprint=obs_dg or receipt_dg,
        epistemic_status=ep_status,
        cost=est_cost,
        ambiguous_margin=False,
    )
    if verdict.decision != "ALLOW":
        return {"admitted": False, "decision": verdict.decision, "reason": f"ReceiverHypervisor denied: {verdict.reason}"}

    if effect_ledger is not None:
        intent_id = f"vl-act-{receipt_dg[:16]}"
        effect_ledger.execute_idempotent(
            intent_id,
            {"action": action, "observation_digest": obs_dg, "target_unit_id": proposal.get("target_unit_id")},
            lambda: {"admitted": True, "receipt_digest": receipt_dg},
        )

    return {
        "action": action,
        "admitted": True,
        "decision": "ALLOW",
        "hypervisor_receipt": verdict.receipt_digest,
        "receipt_digest": receipt_dg,
        "reason": "RECEIVER_HYPERVISOR_ALLOW",
        "target_unit_id": proposal.get("target_unit_id"),
    }
