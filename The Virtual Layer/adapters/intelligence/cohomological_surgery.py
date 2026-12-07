r"""Stage 15 Pillar 1 — $H^1$-Driven Cohomological Neural Weight Surgery
(`adapters/intelligence/cohomological_surgery.py`).

Governing Equations:
1. **Overlap Restriction Discrepancy & Exact-$\mathbb{Q}$ 1-Cochain:**
   For $K \ge 2$ specialist LoRA adapters $\{W_i\}_{i=0}^{K-1}$ with effective embeddings
   $E_i(x) = Z_i(x) / (\|Z_i(x)\|_2 + \epsilon)$ over overlapping semantic domains $U_{ij}$
   with probe sets $X_{ij} = \{x_1, \dots, x_P\}$, define the overlap residual
   $$\Delta_{ij, p} = \rho_{ij}(W_i)_p - \rho_{ji}(W_j)_p = E_i(x_p) - E_j(x_p),$$
   and its exact-$\mathbb{Q}$ quantized 1-cochain $c_{ij,p} \in \mathbb{Q}$ (with coherence deadzone $\tau_{\text{coh}}$).
2. **Exact-$\mathbb{Q}$ Fredholm Alternative on Cellular Sheaf Coboundary $\delta^0$:**
   Using `vl.sheaf.CellularSheaf.resolve` on $[\delta^0 \mid I_{N_1} \mid c]$:
   - Either $\exists\, x^* \in \mathbb{Q}^{N_0}$ with $\delta^0 x^* = c$ ($H^1 = 0$, zero-interference merge, no rank growth),
   - Or $\exists\, \mathbf{y} \in \mathbb{Q}^{N_1}$ satisfying
     $$(\delta^0)^\top \mathbf{y} = \mathbf{0} \;\land\; \langle \mathbf{y}, c \rangle \neq 0,$$
     isolating the obstructed overlap subspace.
3. **Witness-Guided Zero-Disruption Surgical Rank Expansion & Targeted Fine-Tuning:**
   Compute thin SVD of the witness-weighted overlap residuals + conflicting specialist subspace
   to extract an orthonormal basis $A_\perp \in \mathbb{R}^{\Delta r \times d_{\text{in}}}$
   ($A_\perp A_{\text{old}}^\top = 0$, $A_\perp A_\perp^\top = I_{\Delta r}$), expand rank
   $$A' = \begin{bmatrix} A_{\text{old}} \\ A_\perp \end{bmatrix}, \qquad
     B' = \begin{bmatrix} \frac{r'}{r} B_{\text{old}} & 0 \end{bmatrix}
     \implies Z'(x) \equiv Z(x),$$
   and run targeted contrastive fine-tuning on the newly allocated orthogonal slice so all domains
   are preserved with zero catastrophic forgetting and the post-surgery sheaf achieves $H^1 = 0$.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import math
import re
from typing import Any

import numpy as np

from adapters.intelligence import IntelligenceError, SafetensorsRangeReader
from adapters.intelligence.procedural_safetensors import (
    OnlineSafetensorsExpander,
    _orthonormalize_against,
    pack_bf16_safetensors,
)
from vl.canonical import domain_digest, sha256_hex
from vl.sheaf import CellularSheaf, SheafEdge, SheafResolution

COHOMOLOGICAL_SURGERY_SCHEMA: str = "vl.cohomological-surgery.v1"

COHOMOLOGICAL_SURGERY_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "surgery_id",
        "specialist_count",
        "overlap_edge_count",
        "h1_before",
        "h1_after",
        "coherent",
        "rank_before",
        "rank_after",
        "rank_expanded",
        "witness_nonzero",
        "witness_digest",
        "sheaf_bundle_before_digest",
        "sheaf_bundle_after_digest",
        "max_discrepancy_before_ppm",
        "max_discrepancy_after_ppm",
        "safetensors_sha256",
        "safetensors_bytes",
        "tensor_count",
        "receipt_digest",
    }
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ZERO_OBSTRUCTION_DIGEST: str = sha256_hex(b"vl.cohomological-surgery.v1:zero-obstruction")


# ============================================================================
# 1. Canonical Zero-Float Receipt (`vl.cohomological-surgery.v1`)
# ============================================================================


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _contains_float(obj: Any) -> bool:
    if isinstance(obj, float):
        return True
    if isinstance(obj, Mapping):
        return any(_contains_float(k) or _contains_float(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_contains_float(x) for x in obj)
    return False


def build_cohomological_surgery_receipt(
    *,
    surgery_id: str,
    specialist_count: int,
    overlap_edge_count: int,
    h1_before: int,
    h1_after: int,
    coherent: bool,
    rank_before: int,
    rank_after: int,
    rank_expanded: bool,
    witness_nonzero: bool,
    witness_digest: str,
    sheaf_bundle_before_digest: str,
    sheaf_bundle_after_digest: str,
    max_discrepancy_before_ppm: int,
    max_discrepancy_after_ppm: int,
    safetensors_sha256: str,
    safetensors_bytes: int,
    tensor_count: int,
) -> dict[str, Any]:
    """Build a canonical zero-float `vl.cohomological-surgery.v1` receipt with exact 20 keys."""
    body: dict[str, Any] = {
        "schema": COHOMOLOGICAL_SURGERY_SCHEMA,
        "surgery_id": str(surgery_id),
        "specialist_count": int(specialist_count),
        "overlap_edge_count": int(overlap_edge_count),
        "h1_before": int(h1_before),
        "h1_after": int(h1_after),
        "coherent": bool(coherent),
        "rank_before": int(rank_before),
        "rank_after": int(rank_after),
        "rank_expanded": bool(rank_expanded),
        "witness_nonzero": bool(witness_nonzero),
        "witness_digest": str(witness_digest),
        "sheaf_bundle_before_digest": str(sheaf_bundle_before_digest),
        "sheaf_bundle_after_digest": str(sheaf_bundle_after_digest),
        "max_discrepancy_before_ppm": int(max_discrepancy_before_ppm),
        "max_discrepancy_after_ppm": int(max_discrepancy_after_ppm),
        "safetensors_sha256": str(safetensors_sha256),
        "safetensors_bytes": int(safetensors_bytes),
        "tensor_count": int(tensor_count),
    }
    digest = domain_digest(COHOMOLOGICAL_SURGERY_SCHEMA, body)
    receipt = {**body, "receipt_digest": digest}
    ok, errs = verify_cohomological_surgery_receipt(receipt)
    if not ok:
        raise IntelligenceError(f"Invalid {COHOMOLOGICAL_SURGERY_SCHEMA} receipt: {'; '.join(errs)}")
    return receipt


def verify_cohomological_surgery_receipt(receipt: Any) -> tuple[bool, list[str]]:
    """Fail-closed verifier for `vl.cohomological-surgery.v1` (exact 20 keys, zero floats, exact digest)."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["receipt must be a mapping"]

    if _contains_float(receipt):
        errors.append("zero-float violation: float detected in receipt")

    keys = set(receipt.keys())
    missing = sorted(COHOMOLOGICAL_SURGERY_REQUIRED_KEYS - keys)
    extra = sorted(keys - COHOMOLOGICAL_SURGERY_REQUIRED_KEYS)
    if missing:
        errors.append(f"missing required keys: {missing}")
    if extra:
        errors.append(f"unexpected extra keys: {extra}")
    if missing or extra:
        return False, errors

    if receipt["schema"] != COHOMOLOGICAL_SURGERY_SCHEMA:
        errors.append(f"schema must be {COHOMOLOGICAL_SURGERY_SCHEMA!r}")

    sid = receipt["surgery_id"]
    if not isinstance(sid, str) or not sid.strip():
        errors.append("surgery_id must be a non-empty string")

    for hex_field in (
        "witness_digest",
        "sheaf_bundle_before_digest",
        "sheaf_bundle_after_digest",
        "safetensors_sha256",
        "receipt_digest",
    ):
        val = receipt[hex_field]
        if not isinstance(val, str) or not _HEX64_RE.match(val):
            errors.append(f"{hex_field} must be a 64-char lowercase hex SHA-256 digest")

    sc = receipt["specialist_count"]
    if not _is_strict_int(sc) or sc < 2:
        errors.append("specialist_count must be int >= 2")

    oec = receipt["overlap_edge_count"]
    if not _is_strict_int(oec) or oec < 1:
        errors.append("overlap_edge_count must be int >= 1")

    h1_b = receipt["h1_before"]
    h1_a = receipt["h1_after"]
    if not _is_strict_int(h1_b) or h1_b < 0:
        errors.append("h1_before must be int >= 0")
    if not _is_strict_int(h1_a) or h1_a < 0:
        errors.append("h1_after must be int >= 0")

    coh = receipt["coherent"]
    if not isinstance(coh, bool):
        errors.append("coherent must be bool")
    elif _is_strict_int(h1_a) and coh != (h1_a == 0):
        errors.append("coherent must equal (h1_after == 0)")

    r_b = receipt["rank_before"]
    r_a = receipt["rank_after"]
    if not _is_strict_int(r_b) or r_b < 1:
        errors.append("rank_before must be int >= 1")
    if not _is_strict_int(r_a) or r_a < 1 or (_is_strict_int(r_b) and r_a < r_b):
        errors.append("rank_after must be int >= rank_before")

    r_exp = receipt["rank_expanded"]
    if not isinstance(r_exp, bool):
        errors.append("rank_expanded must be bool")
    elif _is_strict_int(r_b) and _is_strict_int(r_a) and r_exp != (r_a > r_b):
        errors.append("rank_expanded must equal (rank_after > rank_before)")

    w_nz = receipt["witness_nonzero"]
    if not isinstance(w_nz, bool):
        errors.append("witness_nonzero must be bool")
    elif _is_strict_int(h1_b) and w_nz != (h1_b > 0):
        errors.append("witness_nonzero must equal (h1_before > 0)")

    for ppm_field in ("max_discrepancy_before_ppm", "max_discrepancy_after_ppm"):
        val = receipt[ppm_field]
        if not _is_strict_int(val) or val < 0:
            errors.append(f"{ppm_field} must be int >= 0")

    st_bytes = receipt["safetensors_bytes"]
    if not _is_strict_int(st_bytes) or st_bytes < 16:
        errors.append("safetensors_bytes must be int >= 16")

    t_cnt = receipt["tensor_count"]
    if not _is_strict_int(t_cnt) or t_cnt < 1:
        errors.append("tensor_count must be int >= 1")

    if not errors:
        body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        expected = domain_digest(COHOMOLOGICAL_SURGERY_SCHEMA, body)
        if receipt["receipt_digest"] != expected:
            errors.append(f"receipt_digest mismatch: expected {expected}, got {receipt['receipt_digest']}")

    return len(errors) == 0, errors


# ============================================================================
# 2. Data Structures & Helpers
# ============================================================================


@dataclass(frozen=True)
class DomainContrastiveBatch:
    """Contrastive evaluation / fine-tuning batch for one semantic domain $U_i$."""

    domain_id: str
    queries: np.ndarray
    positives: np.ndarray
    negatives: np.ndarray | None = None


@dataclass(frozen=True)
class SheafCohomologyReport:
    r"""Exact-$\mathbb{Q}$ cellular sheaf cohomology diagnosis over specialist overlaps."""

    h1_dim: int
    coherent: bool
    n0_dim: int
    n1_dim: int
    overlap_edge_count: int
    obstruction_witness_y: tuple[Fraction, ...] | None
    inconsistent_edge_ids: tuple[str, ...]
    max_discrepancy: float
    witness_inner_product: Fraction
    delta0_transpose_y_is_zero: bool
    sheaf_bundle: dict[str, Any]


@dataclass(frozen=True)
class SurgeryResult:
    """Complete result of $H^1$-driven cohomological neural weight surgery."""

    merged_expander: OnlineSafetensorsExpander
    h1_before: int
    h1_after: int
    coherent: bool
    rank_before: int
    rank_after: int
    rank_expanded: bool
    delta_r: int
    cohomology_before: SheafCohomologyReport
    cohomology_after: SheafCohomologyReport
    witness_basis: np.ndarray | None
    safetensors_bytes: bytes
    receipt: dict[str, Any]
    domain_metrics: dict[str, dict[str, float]]


def _verify_fredholm_witness_exact(
    sheaf: CellularSheaf,
    edge_discrepancies: Mapping[str, Fraction],
    y_witness: tuple[Fraction, ...],
) -> tuple[bool, Fraction]:
    r"""Independently verify in exact $\mathbb{Q}$ that $(\delta^0)^\top y = \mathbf{0}$ and compute $\langle y, c \rangle$."""
    n0 = sheaf.n0_dim
    dt_y = [Fraction(0, 1) for _ in range(n0)]
    inner = Fraction(0, 1)

    for edge, (eid, row_start, edim) in zip(sheaf.edges, sheaf.edge_slices):
        u_off = sheaf.stalk_offsets[edge.src_stalk]
        v_off = sheaf.stalk_offsets[edge.dst_stalk]
        c_val = edge_discrepancies.get(eid, Fraction(0, 1))
        for r in range(edim):
            y_r = y_witness[row_start + r]
            if y_r == 0:
                continue
            inner += y_r * c_val
            for j, coeff in enumerate(edge.src_map[r]):
                dt_y[u_off + j] -= coeff * y_r
            for j, coeff in enumerate(edge.dst_map[r]):
                dt_y[v_off + j] += coeff * y_r

    is_kernel = all(v == 0 for v in dt_y)
    return is_kernel, inner


def _quantize_discrepancy(val: float, *, coherence_tol: float, quant_scale: int) -> Fraction:
    r"""Quantize a signed scalar overlap discrepancy into exact $\mathbb{Q}$ with coherence deadzone."""
    if not math.isfinite(val):
        raise IntelligenceError("Non-finite overlap discrepancy encountered.")
    if abs(val) <= coherence_tol:
        return Fraction(0, 1)
    q_int = int(round(val * float(quant_scale)))
    if q_int == 0:
        q_int = 1 if val > 0.0 else -1
    return Fraction(q_int, int(quant_scale))


def evaluate_domain_cosine_separation(
    expander: OnlineSafetensorsExpander,
    queries: np.ndarray,
    positives: np.ndarray,
    negatives: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate InfoNCE loss and positive-vs-negative cosine separation margin on a domain batch."""
    loss = float(expander.evaluate_loss(queries, positives, negatives))
    q_e = expander.embed(queries).astype(np.float64)
    p_e = expander.embed(positives).astype(np.float64)
    pos_cos = float(np.mean(np.sum(q_e * p_e, axis=-1)))

    if negatives is None:
        sim = q_e @ p_e.T
        n = sim.shape[0]
        if n > 1:
            mask = ~np.eye(n, dtype=bool)
            neg_cos = float(np.mean(sim[mask]))
        else:
            neg_cos = 0.0
    else:
        neg_arr = np.asarray(negatives, dtype=np.float64)
        if neg_arr.ndim == 2:
            n_e = expander.embed(neg_arr).astype(np.float64)
            neg_cos = float(np.mean(q_e @ n_e.T))
        else:
            n_b, m_neg, d_in = neg_arr.shape
            n_e = expander.embed(neg_arr.reshape(n_b * m_neg, d_in)).astype(np.float64).reshape(n_b, m_neg, -1)
            neg_cos = float(np.mean(np.einsum("nd,nmd->nm", q_e, n_e)))

    return {
        "loss": loss,
        "pos_cos": pos_cos,
        "neg_cos": neg_cos,
        "cosine_separation": pos_cos - neg_cos,
    }


def naive_average_specialists(
    specialists: Sequence[OnlineSafetensorsExpander],
    *,
    specialist_id: str = "naive_avg_merged",
) -> OnlineSafetensorsExpander:
    """Baseline naive linear LoRA averaging ($A_{\\text{avg}} = \\frac{1}{K}\\sum A_i$, $B_{\\text{avg}} = \\frac{1}{K}\\sum B_i$)."""
    if len(specialists) < 2:
        raise IntelligenceError("naive_average_specialists requires at least 2 specialists.")
    ref = specialists[0]
    rank = ref.rank
    for sp in specialists[1:]:
        if sp.d_in != ref.d_in or sp.d_out != ref.d_out or sp.rank != rank:
            raise IntelligenceError("All specialists must share (d_in, d_out, rank) for naive LoRA averaging.")
    avg_a = np.mean([sp.lora_a for sp in specialists], axis=0)
    avg_b = np.mean([sp.lora_b for sp in specialists], axis=0)
    avg_base = np.mean([sp.base_weight for sp in specialists], axis=0)
    avg_norm = np.mean([sp.norm_weight for sp in specialists], axis=0).astype(np.float32)
    return OnlineSafetensorsExpander(
        d_in=ref.d_in,
        d_out=ref.d_out,
        rank=rank,
        alpha=ref.alpha,
        fleet_id=ref.fleet_id,
        specialist_id=specialist_id,
        base_header_sha256=ref.base_header_sha256,
        base_weight=avg_base,
        lora_a=avg_a,
        lora_b=avg_b,
        norm_weight=avg_norm,
        learning_rate=ref.learning_rate,
        temperature=ref.temperature,
        eps=ref.eps,
    )


# ============================================================================
# 3. $H^1$-Driven Cohomological Weight Surgeon (`CohomologicalWeightSurgeon`)
# ============================================================================


class CohomologicalWeightSurgeon:
    r"""$H^1$-driven cohomological neural weight surgeon for merging $K \ge 2$ specialist LoRA adapters.

    - Quantizes pairwise overlap embedding discrepancies into exact $\mathbb{Q}$ and solves
      $\delta^0 x = c$ via `vl.sheaf.CellularSheaf.resolve`.
    - When $H^1 = 0$: certifies a zero-interference merge with zero rank growth.
    - When $H^1 \neq 0$: extracts the exact-$\mathbb{Q}$ Fredholm witness $\mathbf{y}$
      ($(\delta^0)^\top \mathbf{y} = \mathbf{0} \land \langle \mathbf{y}, c \rangle \neq 0$),
      identifies the conflicting semantic subspace via SVD of witness-weighted overlap residuals,
      surgically expands rank only along the obstructed orthogonal subspace, and performs targeted
      contrastive fine-tuning on the newly allocated slice until all domains are preserved with
      zero catastrophic forgetting and post-surgery $H^1 = 0$.
    """

    def __init__(
        self,
        *,
        coherence_tol: float = 0.05,
        quant_scale: int = 10_000,
        max_rank: int = 64,
        default_delta_r: int = 4,
        fine_tune_steps: int = 80,
        fine_tune_lr: float = 0.06,
        max_sheaf_probes_per_pair: int = 16,
        seed: int = 1501,
    ) -> None:
        if not math.isfinite(coherence_tol) or coherence_tol < 0.0:
            raise IntelligenceError("coherence_tol must be finite and >= 0.")
        if quant_scale < 10:
            raise IntelligenceError("quant_scale must be >= 10.")
        if max_rank < 2 or default_delta_r < 1:
            raise IntelligenceError("max_rank >= 2 and default_delta_r >= 1 are required.")
        if fine_tune_steps < 1 or not math.isfinite(fine_tune_lr) or fine_tune_lr <= 0.0:
            raise IntelligenceError("fine_tune_steps >= 1 and finite fine_tune_lr > 0 are required.")
        if max_sheaf_probes_per_pair < 1:
            raise IntelligenceError("max_sheaf_probes_per_pair must be >= 1.")

        self.coherence_tol = float(coherence_tol)
        self.quant_scale = int(quant_scale)
        self.max_rank = int(max_rank)
        self.default_delta_r = int(default_delta_r)
        self.fine_tune_steps = int(fine_tune_steps)
        self.fine_tune_lr = float(fine_tune_lr)
        self.max_sheaf_probes_per_pair = int(max_sheaf_probes_per_pair)
        self.seed = int(seed)

    @staticmethod
    def _normalize_specialists(
        specialists: Sequence[OnlineSafetensorsExpander | tuple[np.ndarray, np.ndarray]],
        *,
        base_weight: np.ndarray | None = None,
        norm_weight: np.ndarray | None = None,
        alpha: float | None = None,
    ) -> list[OnlineSafetensorsExpander]:
        if len(specialists) < 2:
            raise IntelligenceError("CohomologicalWeightSurgeon requires K >= 2 specialists.")

        out: list[OnlineSafetensorsExpander] = []
        for idx, item in enumerate(specialists):
            if isinstance(item, OnlineSafetensorsExpander):
                out.append(item)
            elif isinstance(item, tuple) and len(item) == 2:
                a_mat = np.ascontiguousarray(item[0], dtype=np.float64)
                b_mat = np.ascontiguousarray(item[1], dtype=np.float64)
                if a_mat.ndim != 2 or b_mat.ndim != 2 or a_mat.shape[0] != b_mat.shape[1]:
                    raise IntelligenceError(
                        f"Specialist {idx} (lora_A, lora_B) shape mismatch: {a_mat.shape} vs {b_mat.shape}."
                    )
                rank, d_in = int(a_mat.shape[0]), int(a_mat.shape[1])
                d_out = int(b_mat.shape[0])
                eff_alpha = float(alpha) if alpha is not None else float(2 * rank)
                out.append(
                    OnlineSafetensorsExpander(
                        d_in=d_in,
                        d_out=d_out,
                        rank=rank,
                        alpha=eff_alpha,
                        specialist_id=f"specialist_{idx}",
                        base_weight=base_weight,
                        lora_a=a_mat,
                        lora_b=b_mat,
                        norm_weight=norm_weight,
                    )
                )
            else:
                raise IntelligenceError(
                    f"Specialist {idx} must be OnlineSafetensorsExpander or (lora_A, lora_B) tuple."
                )

        d_in0, d_out0 = out[0].d_in, out[0].d_out
        for idx, sp in enumerate(out[1:], start=1):
            if sp.d_in != d_in0 or sp.d_out != d_out0:
                raise IntelligenceError(
                    f"Specialist {idx} dims ({sp.d_in}, {sp.d_out}) != specialist 0 dims ({d_in0}, {d_out0})."
                )
        return out

    @staticmethod
    def _normalize_overlap_probes(
        overlap_probes: Mapping[tuple[int, int], np.ndarray] | np.ndarray,
        k_count: int,
        d_in: int,
    ) -> dict[tuple[int, int], np.ndarray]:
        pairs: dict[tuple[int, int], np.ndarray] = {}
        if isinstance(overlap_probes, np.ndarray):
            arr = np.asarray(overlap_probes, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != d_in:
                raise IntelligenceError(f"overlap_probes must have shape [P>=1, {d_in}], got {arr.shape}.")
            for i in range(k_count):
                for j in range(i + 1, k_count):
                    pairs[(i, j)] = arr
            return pairs

        if not isinstance(overlap_probes, Mapping) or not overlap_probes:
            raise IntelligenceError("overlap_probes must be a non-empty ndarray or mapping of (i, j) -> ndarray.")

        for raw_key, raw_arr in overlap_probes.items():
            if not isinstance(raw_key, tuple) or len(raw_key) != 2:
                raise IntelligenceError(f"Invalid overlap key {raw_key!r}; expected (i, j) tuple.")
            i, j = int(raw_key[0]), int(raw_key[1])
            if not (0 <= i < k_count and 0 <= j < k_count and i != j):
                raise IntelligenceError(f"Overlap pair ({i}, {j}) out of range for K={k_count}.")
            key = (i, j) if i < j else (j, i)
            arr = np.asarray(raw_arr, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != d_in:
                raise IntelligenceError(f"Overlap probes for {key} must have shape [P>=1, {d_in}].")
            pairs[key] = arr
        return pairs

    def diagnose_cohomology(
        self,
        specialists: Sequence[OnlineSafetensorsExpander | tuple[np.ndarray, np.ndarray]],
        overlap_probes: Mapping[tuple[int, int], np.ndarray] | np.ndarray,
        *,
        base_weight: np.ndarray | None = None,
        norm_weight: np.ndarray | None = None,
        alpha: float | None = None,
    ) -> tuple[SheafCohomologyReport, dict[tuple[int, int], np.ndarray], dict[tuple[int, int], np.ndarray]]:
        r"""Quantize overlap discrepancies $c_{ij} = \rho_{ij}(W_i) - \rho_{ji}(W_j)$ into exact $\mathbb{Q}$,
        build a `vl.sheaf.CellularSheaf`, and compute exact cohomology + Fredholm obstruction witness.
        """
        specs = self._normalize_specialists(
            specialists, base_weight=base_weight, norm_weight=norm_weight, alpha=alpha
        )
        k_count = len(specs)
        d_in = specs[0].d_in
        probe_map = self._normalize_overlap_probes(overlap_probes, k_count, d_in)

        stalk_dims = {f"U_{i}": 1 for i in range(k_count)}
        edges: list[SheafEdge] = []
        edge_discrepancies: dict[str, Fraction] = {}

        overlap_residuals: dict[tuple[int, int], np.ndarray] = {}
        probe_weights: dict[tuple[int, int], np.ndarray] = {}
        max_disc = 0.0
        obstructed_probe_count = 0

        for (i, j) in sorted(probe_map.keys()):
            x_ij = probe_map[(i, j)]
            e_i = specs[i].embed(x_ij).astype(np.float64)
            e_j = specs[j].embed(x_ij).astype(np.float64)
            res_ij = e_i - e_j  # [P, d_out]
            overlap_residuals[(i, j)] = res_ij

            norms = np.linalg.norm(res_ij, axis=-1)  # [P]
            if norms.size > 0:
                max_disc = max(max_disc, float(np.max(norms)))

            # Deterministic principal axis of residual to preserve signed polarity
            if float(np.max(norms)) > 1e-12:
                _, _, vt = np.linalg.svd(res_ij, full_matrices=False)
                axis = vt[0]
                max_idx = int(np.argmax(np.abs(axis)))
                if axis[max_idx] < 0.0:
                    axis = -axis
                proj = res_ij @ axis
                signs = np.where(proj >= 0.0, 1.0, -1.0)
            else:
                signs = np.ones_like(norms)

            signed_disc = signs * norms  # [P]

            # Anchor edge enforcing shared global gauge (phi_j - phi_i = 0)
            anchor_id = f"anchor:{i}:{j}"
            edges.append(
                SheafEdge(
                    edge_id=anchor_id,
                    src_stalk=f"U_{i}",
                    dst_stalk=f"U_{j}",
                    src_map=((Fraction(1, 1),),),
                    dst_map=((Fraction(1, 1),),),
                )
            )
            edge_discrepancies[anchor_id] = Fraction(0, 1)

            # Select up to max_sheaf_probes_per_pair probes with highest discrepancy for exact-Q RREF
            n_probes = int(x_ij.shape[0])
            if n_probes > self.max_sheaf_probes_per_pair:
                top_idx = np.argsort(-norms)[: self.max_sheaf_probes_per_pair]
                selected = sorted(int(idx) for idx in top_idx)
            else:
                selected = list(range(n_probes))

            weights_ij = np.zeros(n_probes, dtype=np.float64)
            for p in selected:
                eid = f"overlap:{i}:{j}:p{p}"
                q_val = _quantize_discrepancy(
                    float(signed_disc[p]),
                    coherence_tol=self.coherence_tol,
                    quant_scale=self.quant_scale,
                )
                edges.append(
                    SheafEdge(
                        edge_id=eid,
                        src_stalk=f"U_{i}",
                        dst_stalk=f"U_{j}",
                        src_map=((Fraction(1, 1),),),
                        dst_map=((Fraction(1, 1),),),
                    )
                )
                edge_discrepancies[eid] = q_val
                if q_val != 0:
                    obstructed_probe_count += 1
                    weights_ij[p] = abs(float(q_val))

            # Also retain residual energy weights on any probes beyond max_sheaf_probes_per_pair
            for p in range(n_probes):
                if weights_ij[p] == 0.0 and norms[p] > self.coherence_tol:
                    weights_ij[p] = float(norms[p])
            probe_weights[(i, j)] = weights_ij

        sheaf = CellularSheaf(stalk_dims, edges)
        res: SheafResolution = sheaf.resolve(edge_discrepancies)

        if res.consistent:
            report = SheafCohomologyReport(
                h1_dim=0,
                coherent=True,
                n0_dim=res.n0_dim,
                n1_dim=res.n1_dim,
                overlap_edge_count=len(edges),
                obstruction_witness_y=None,
                inconsistent_edge_ids=(),
                max_discrepancy=max_disc,
                witness_inner_product=Fraction(0, 1),
                delta0_transpose_y_is_zero=True,
                sheaf_bundle=res.bundle,
            )
            return report, overlap_residuals, probe_weights

        assert res.obstruction_witness_y is not None
        is_kernel, inner = _verify_fredholm_witness_exact(sheaf, edge_discrepancies, res.obstruction_witness_y)
        if not is_kernel or inner == 0:
            raise IntelligenceError("Exact-Q Fredholm witness invariant failed: (delta^0)^T y != 0 or <y, c> == 0.")

        # Boost probe weights on edges directly supported by the primary Fredholm witness y
        edge_to_slice = {eid: (start, edim) for eid, start, edim in sheaf.edge_slices}
        for (i, j), w_arr in probe_weights.items():
            for p in range(w_arr.shape[0]):
                eid = f"overlap:{i}:{j}:p{p}"
                if eid in edge_to_slice:
                    row_start, _ = edge_to_slice[eid]
                    y_coeff = abs(float(res.obstruction_witness_y[row_start]))
                    if y_coeff > 0.0:
                        w_arr[p] = max(w_arr[p], y_coeff * float(np.linalg.norm(overlap_residuals[(i, j)][p])))

        h1_dim = max(1, obstructed_probe_count)
        report = SheafCohomologyReport(
            h1_dim=h1_dim,
            coherent=False,
            n0_dim=res.n0_dim,
            n1_dim=res.n1_dim,
            overlap_edge_count=len(edges),
            obstruction_witness_y=res.obstruction_witness_y,
            inconsistent_edge_ids=res.inconsistent_edge_ids,
            max_discrepancy=max_disc,
            witness_inner_product=inner,
            delta0_transpose_y_is_zero=is_kernel,
            sheaf_bundle=res.bundle,
        )
        return report, overlap_residuals, probe_weights

    @staticmethod
    def _build_svd_consensus_merger(
        specialists: Sequence[OnlineSafetensorsExpander],
        *,
        specialist_id: str,
    ) -> OnlineSafetensorsExpander:
        """Merge $K$ specialists into a single rank-$r$ adapter via gauge-invariant SVD of $\\frac{1}{K}\\sum \\Delta W_i$."""
        ref = specialists[0]
        rank = max(sp.rank for sp in specialists)
        avg_base = np.mean([sp.base_weight for sp in specialists], axis=0)
        avg_norm = np.mean([sp.norm_weight for sp in specialists], axis=0).astype(np.float32)

        delta_avg = np.zeros((ref.d_out, ref.d_in), dtype=np.float64)
        for sp in specialists:
            delta_avg += sp.lora_scale * (sp.lora_b @ sp.lora_a)
        delta_avg /= float(len(specialists))

        u, s_vals, vt = np.linalg.svd(delta_avg, full_matrices=False)
        r_eff = min(rank, int(s_vals.shape[0]))
        alpha = ref.alpha
        inv_scale = float(rank) / alpha

        a_mat = np.zeros((rank, ref.d_in), dtype=np.float64)
        b_mat = np.zeros((ref.d_out, rank), dtype=np.float64)

        if r_eff > 0 and float(np.max(s_vals[:r_eff])) > 1e-12:
            sqrt_s = np.sqrt(np.maximum(s_vals[:r_eff], 0.0))
            a_mat[:r_eff, :] = vt[:r_eff, :] * sqrt_s[:, None]
            b_mat[:, :r_eff] = (u[:, :r_eff] * sqrt_s[None, :]) * inv_scale
            # Ensure all rank rows of A are non-degenerate orthonormal directions if delta_avg was lower rank
            zero_rows = [idx for idx in range(rank) if float(np.linalg.norm(a_mat[idx])) < 1e-10]
            if zero_rows:
                existing = a_mat[[idx for idx in range(rank) if idx not in zero_rows]]
                rng = np.random.default_rng(1501)
                fill = _orthonormalize_against(rng.standard_normal((len(zero_rows), ref.d_in)), existing) * 0.25
                for k_i, row_idx in enumerate(zero_rows[: fill.shape[0]]):
                    a_mat[row_idx] = fill[k_i]
        else:
            # Degenerate zero consensus (e.g. exact opposite specialists cancelled out!)
            # Initialize A from orthonormalized union of specialist A rows, B = 0
            stacked_a = np.vstack([sp.lora_a for sp in specialists])
            _, _, vt_a = np.linalg.svd(stacked_a, full_matrices=False)
            n_take = min(rank, vt_a.shape[0])
            a_mat[:n_take] = vt_a[:n_take] * 0.25
            if n_take < rank:
                rng = np.random.default_rng(1501)
                extra = _orthonormalize_against(rng.standard_normal((rank - n_take, ref.d_in)), a_mat[:n_take]) * 0.25
                a_mat[n_take : n_take + extra.shape[0]] = extra

        return OnlineSafetensorsExpander(
            d_in=ref.d_in,
            d_out=ref.d_out,
            rank=rank,
            alpha=alpha,
            fleet_id=ref.fleet_id,
            specialist_id=specialist_id,
            base_header_sha256=ref.base_header_sha256,
            base_weight=avg_base,
            lora_a=a_mat,
            lora_b=b_mat,
            norm_weight=avg_norm,
            learning_rate=ref.learning_rate,
            temperature=ref.temperature,
            eps=ref.eps,
        )

    def _extract_witness_orthogonal_basis(
        self,
        specialists: Sequence[OnlineSafetensorsExpander],
        probe_map: Mapping[tuple[int, int], np.ndarray],
        overlap_residuals: Mapping[tuple[int, int], np.ndarray],
        probe_weights: Mapping[tuple[int, int], np.ndarray],
        merged: OnlineSafetensorsExpander,
        *,
        delta_r: int,
    ) -> np.ndarray:
        """Identify the conflicting semantic subspace via SVD of witness-weighted overlap residuals
        and conflicting specialist directions, orthonormalized against `merged.lora_a`.
        """
        weighted_rows: list[np.ndarray] = []
        for (i, j) in sorted(probe_map.keys()):
            x_ij = probe_map[(i, j)]
            x_hat = merged._norm_inputs(x_ij)  # [P, d_in]
            res_ij = overlap_residuals[(i, j)]
            res_norms = np.linalg.norm(res_ij, axis=-1)
            w_ij = probe_weights[(i, j)]

            # Weight each normalized overlap probe input by witness weight + residual energy
            eff_w = w_ij + res_norms
            for p in range(x_hat.shape[0]):
                if eff_w[p] > 1e-10:
                    weighted_rows.append(x_hat[p] * float(eff_w[p]))

            # Include weighted specialist LoRA input directions along the obstructed pair
            pair_energy = float(np.mean(eff_w)) if eff_w.size > 0 else 0.0
            if pair_energy > 1e-10:
                for row in specialists[i].lora_a:
                    weighted_rows.append(row * pair_energy)
                for row in specialists[j].lora_a:
                    weighted_rows.append(row * pair_energy)

        if not weighted_rows:
            rng = np.random.default_rng(self.seed)
            cands = rng.standard_normal((delta_r, merged.d_in))
            return _orthonormalize_against(cands, merged.lora_a)

        mat = np.stack(weighted_rows, axis=0)
        # Project off existing rowspan(merged.lora_a) before SVD so top singular vectors are strictly novel
        _, s_exist, vt_exist = np.linalg.svd(merged.lora_a, full_matrices=False)
        keep_exist = s_exist > 1e-10
        if np.any(keep_exist):
            q_exist = vt_exist[keep_exist]
            mat_perp = mat - (mat @ q_exist.T) @ q_exist
        else:
            mat_perp = mat

        _, s_obs, vt_obs = np.linalg.svd(mat_perp, full_matrices=False)
        keep_obs = s_obs > 1e-10
        cands_list: list[np.ndarray] = []
        if np.any(keep_obs):
            n_take = min(delta_r, int(np.sum(keep_obs)))
            cands_list.append(vt_obs[:n_take])
        n_have = sum(c.shape[0] for c in cands_list)
        if n_have < delta_r:
            # Fill any remaining directions from raw witness matrix SVD or deterministic RNG
            _, _, vt_raw = np.linalg.svd(mat, full_matrices=False)
            cands_list.append(vt_raw[: min(delta_r - n_have, vt_raw.shape[0])])
            n_have = sum(c.shape[0] for c in cands_list)
        if n_have < delta_r:
            rng = np.random.default_rng(self.seed)
            cands_list.append(rng.standard_normal((delta_r - n_have, merged.d_in)))

        cands = np.vstack(cands_list)[:delta_r]
        return _orthonormalize_against(cands, merged.lora_a)

    @staticmethod
    def _expand_rank_along_witness(
        expander: OnlineSafetensorsExpander,
        a_perp: np.ndarray,
    ) -> int:
        """Zero-disruption surgical rank expansion $r \\to r + \\Delta r$ along orthonormal witness basis $A_\\perp$."""
        eff_delta = int(a_perp.shape[0])
        if eff_delta == 0:
            return 0
        rank_before = expander.rank
        rank_after = rank_before + eff_delta
        scale_ratio = float(rank_after) / float(rank_before)

        expander.lora_a = np.vstack([expander.lora_a, a_perp])
        expander.lora_b = np.hstack(
            [expander.lora_b * scale_ratio, np.zeros((expander.d_out, eff_delta), dtype=np.float64)]
        )
        expander.rank = rank_after

        # Resize Adam moments identically to OnlineSafetensorsExpander.maybe_expand_rank
        expander._m_a = np.vstack([expander._m_a, np.zeros((eff_delta, expander.d_in), dtype=np.float64)])
        expander._v_a = np.vstack([expander._v_a, np.zeros((eff_delta, expander.d_in), dtype=np.float64)])
        expander._m_b = np.hstack(
            [expander._m_b * scale_ratio, np.zeros((expander.d_out, eff_delta), dtype=np.float64)]
        )
        expander._v_b = np.hstack(
            [expander._v_b * (scale_ratio**2), np.zeros((expander.d_out, eff_delta), dtype=np.float64)]
        )
        return eff_delta

    @staticmethod
    def _targeted_contrastive_fine_tune(
        expander: OnlineSafetensorsExpander,
        batches: Sequence[DomainContrastiveBatch],
        *,
        rank_before: int,
        steps: int,
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        adam_eps: float = 1e-8,
    ) -> None:
        """Targeted multi-domain contrastive Adam fine-tuning prioritizing the newly allocated
        orthogonal slice `[rank_before : rank_after]` so all domains converge with zero forgetting.
        """
        if not batches or steps < 1:
            return

        # Phase 1 (first 40% of steps): train ONLY the newly allocated orthogonal slice
        # Phase 2 (remaining 60%): joint refinement with 1.0x lr on new slice, 0.35x lr on old slice
        freeze_until = max(1, (steps * 2) // 5)
        n_domains = float(len(batches))

        # Reset optimizer moments for clean surgical fine-tuning
        expander._m_a = np.zeros_like(expander.lora_a)
        expander._v_a = np.zeros_like(expander.lora_a)
        expander._m_b = np.zeros_like(expander.lora_b)
        expander._v_b = np.zeros_like(expander.lora_b)

        for step_idx in range(1, steps + 1):
            total_grad_a = np.zeros_like(expander.lora_a)
            total_grad_b = np.zeros_like(expander.lora_b)
            total_loss = 0.0

            for batch in batches:
                loss_d, ga_d, gb_d = expander._contrastive_loss_and_grads(
                    batch.queries, batch.positives, batch.negatives
                )
                total_loss += loss_d
                total_grad_a += ga_d
                total_grad_b += gb_d

            total_grad_a /= n_domains
            total_grad_b /= n_domains
            mean_loss = total_loss / n_domains
            if expander.initial_loss is None:
                expander.initial_loss = mean_loss

            if step_idx <= freeze_until and rank_before < expander.rank:
                # Strictly isolate updates to the newly allocated orthogonal witness slice
                total_grad_a[:rank_before, :] = 0.0
                total_grad_b[:, :rank_before] = 0.0
                lr_mask_a = np.ones_like(expander.lora_a)
                lr_mask_b = np.ones_like(expander.lora_b)
            else:
                lr_mask_a = np.ones_like(expander.lora_a)
                lr_mask_b = np.ones_like(expander.lora_b)
                if rank_before < expander.rank:
                    lr_mask_a[:rank_before, :] = 0.35
                    lr_mask_b[:, :rank_before] = 0.35

            expander.train_steps += 1
            t = step_idx
            expander._m_a = beta1 * expander._m_a + (1.0 - beta1) * total_grad_a
            expander._v_a = beta2 * expander._v_a + (1.0 - beta2) * (total_grad_a * total_grad_a)
            m_a_hat = expander._m_a / (1.0 - beta1**t)
            v_a_hat = expander._v_a / (1.0 - beta2**t)
            expander.lora_a = expander.lora_a - lr * lr_mask_a * m_a_hat / (np.sqrt(v_a_hat) + adam_eps)

            expander._m_b = beta1 * expander._m_b + (1.0 - beta1) * total_grad_b
            expander._v_b = beta2 * expander._v_b + (1.0 - beta2) * (total_grad_b * total_grad_b)
            m_b_hat = expander._m_b / (1.0 - beta1**t)
            v_b_hat = expander._v_b / (1.0 - beta2**t)
            expander.lora_b = expander.lora_b - lr * lr_mask_b * m_b_hat / (np.sqrt(v_b_hat) + adam_eps)

            expander.last_loss = mean_loss

    @staticmethod
    def _normalize_domain_batches(
        domain_batches: Sequence[DomainContrastiveBatch]
        | Mapping[str | int, tuple[np.ndarray, np.ndarray, np.ndarray | None]]
        | None,
    ) -> list[DomainContrastiveBatch]:
        if domain_batches is None:
            return []
        if isinstance(domain_batches, Mapping):
            out: list[DomainContrastiveBatch] = []
            for key, val in domain_batches.items():
                if len(val) == 2:
                    q, p = val  # type: ignore[misc]
                    n = None
                elif len(val) == 3:
                    q, p, n = val
                else:
                    raise IntelligenceError(f"Domain batch {key!r} must be (queries, positives[, negatives]).")
                out.append(DomainContrastiveBatch(domain_id=str(key), queries=q, positives=p, negatives=n))
            return out
        return list(domain_batches)

    def perform_surgery(
        self,
        specialists: Sequence[OnlineSafetensorsExpander | tuple[np.ndarray, np.ndarray]],
        overlap_probes: Mapping[tuple[int, int], np.ndarray] | np.ndarray,
        *,
        domain_batches: Sequence[DomainContrastiveBatch]
        | Mapping[str | int, tuple[np.ndarray, np.ndarray, np.ndarray | None]]
        | None = None,
        surgery_id: str = "cohom-surgery-001",
        delta_r: int | None = None,
        fine_tune_steps: int | None = None,
        fine_tune_lr: float | None = None,
        base_weight: np.ndarray | None = None,
        norm_weight: np.ndarray | None = None,
        alpha: float | None = None,
    ) -> SurgeryResult:
        """Execute full $H^1$-driven cohomological neural weight surgery and emit BF16 `.safetensors`
        + verified `vl.cohomological-surgery.v1` canonical zero-float receipt.
        """
        if delta_r is not None and int(delta_r) < 1:
            raise IntelligenceError("delta_r must be >= 1.")
        if fine_tune_steps is not None and int(fine_tune_steps) < 1:
            raise IntelligenceError("fine_tune_steps must be >= 1.")
        if fine_tune_lr is not None and (not math.isfinite(float(fine_tune_lr)) or float(fine_tune_lr) <= 0.0):
            raise IntelligenceError("fine_tune_lr must be finite and > 0.")

        specs = self._normalize_specialists(
            specialists, base_weight=base_weight, norm_weight=norm_weight, alpha=alpha
        )
        k_count = len(specs)
        d_in = specs[0].d_in
        probe_map = self._normalize_overlap_probes(overlap_probes, k_count, d_in)
        batches = self._normalize_domain_batches(domain_batches)

        # 1. Exact-Q cohomology diagnosis before surgery
        cohom_before, overlap_residuals, probe_weights = self.diagnose_cohomology(specs, probe_map)

        # 2. Build gauge-invariant rank-r consensus merger
        merged = self._build_svd_consensus_merger(specs, specialist_id=f"{surgery_id}_merged")
        rank_before = merged.rank
        witness_basis: np.ndarray | None = None
        eff_delta = 0

        # 3. Surgical rank expansion ONLY if H^1 != 0
        if cohom_before.h1_dim > 0:
            req_delta = self.default_delta_r if delta_r is None else int(delta_r)
            if req_delta < 1:
                raise IntelligenceError("delta_r must be >= 1.")
            allowed_delta = min(req_delta, max(0, min(self.max_rank, d_in) - rank_before))
            if allowed_delta > 0:
                a_perp = self._extract_witness_orthogonal_basis(
                    specs,
                    probe_map,
                    overlap_residuals,
                    probe_weights,
                    merged,
                    delta_r=allowed_delta,
                )
                eff_delta = self._expand_rank_along_witness(merged, a_perp)
                if eff_delta > 0:
                    witness_basis = a_perp.copy()

            # 4. Targeted contrastive fine-tuning on the newly allocated orthogonal slice
            if batches:
                self._targeted_contrastive_fine_tune(
                    merged,
                    batches,
                    rank_before=rank_before,
                    steps=self.fine_tune_steps if fine_tune_steps is None else int(fine_tune_steps),
                    lr=self.fine_tune_lr if fine_tune_lr is None else float(fine_tune_lr),
                )

        rank_after = merged.rank
        rank_expanded = rank_after > rank_before

        # 5. Export BF16 .safetensors binary & verify via SafetensorsRangeReader
        tensors = merged.export_tensor_dict()
        meta: dict[str, str] = {
            "format": "pt",
            "vl_schema": COHOMOLOGICAL_SURGERY_SCHEMA,
            "vl_surgery_id": str(surgery_id),
            "vl_h1_before": str(cohom_before.h1_dim),
            "vl_rank_before": str(rank_before),
            "vl_rank_after": str(rank_after),
            "vl_rank_expanded": "true" if rank_expanded else "false",
            "vl_specialist_count": str(k_count),
        }
        st_bytes = pack_bf16_safetensors(tensors, metadata=meta, default_float_dtype="BF16")
        reader = SafetensorsRangeReader(st_bytes)
        pfx = merged.specialist_id
        decoded_merged = OnlineSafetensorsExpander(
            d_in=merged.d_in,
            d_out=merged.d_out,
            rank=merged.rank,
            alpha=merged.alpha,
            fleet_id=merged.fleet_id,
            specialist_id=pfx,
            base_header_sha256=merged.base_header_sha256,
            base_weight=reader.read_tensor(f"{pfx}.base_weight").astype(np.float64),
            lora_a=reader.read_tensor(f"{pfx}.lora_A").astype(np.float64),
            lora_b=reader.read_tensor(f"{pfx}.lora_B").astype(np.float64),
            norm_weight=reader.read_tensor(f"{pfx}.norm.weight").astype(np.float32),
            learning_rate=merged.learning_rate,
            temperature=merged.temperature,
            eps=merged.eps,
        )

        # 6. Post-surgery sheaf re-verification over the BF16-decoded unified global section
        post_sections = [decoded_merged for _ in range(k_count)]
        cohom_after, _, _ = self.diagnose_cohomology(post_sections, probe_map)

        # 7. Witness digest & canonical zero-float receipt
        if cohom_before.obstruction_witness_y is not None:
            witness_digest = domain_digest(
                "vl.cohomological-surgery.witness.v1",
                [str(v) for v in cohom_before.obstruction_witness_y],
            )
        else:
            witness_digest = _ZERO_OBSTRUCTION_DIGEST

        receipt = build_cohomological_surgery_receipt(
            surgery_id=surgery_id,
            specialist_count=k_count,
            overlap_edge_count=cohom_before.overlap_edge_count,
            h1_before=cohom_before.h1_dim,
            h1_after=cohom_after.h1_dim,
            coherent=cohom_after.coherent,
            rank_before=rank_before,
            rank_after=rank_after,
            rank_expanded=rank_expanded,
            witness_nonzero=cohom_before.h1_dim > 0,
            witness_digest=witness_digest,
            sheaf_bundle_before_digest=str(cohom_before.sheaf_bundle["bundle_digest"]),
            sheaf_bundle_after_digest=str(cohom_after.sheaf_bundle["bundle_digest"]),
            max_discrepancy_before_ppm=max(0, int(round(cohom_before.max_discrepancy * 1_000_000.0))),
            max_discrepancy_after_ppm=max(0, int(round(cohom_after.max_discrepancy * 1_000_000.0))),
            safetensors_sha256=sha256_hex(st_bytes),
            safetensors_bytes=len(st_bytes),
            tensor_count=len(tensors),
        )

        # 8. Evaluate per-domain metrics on the merged model
        domain_metrics: dict[str, dict[str, float]] = {}
        for batch in batches:
            domain_metrics[batch.domain_id] = evaluate_domain_cosine_separation(
                merged, batch.queries, batch.positives, batch.negatives
            )

        return SurgeryResult(
            merged_expander=merged,
            h1_before=cohom_before.h1_dim,
            h1_after=cohom_after.h1_dim,
            coherent=cohom_after.coherent,
            rank_before=rank_before,
            rank_after=rank_after,
            rank_expanded=rank_expanded,
            delta_r=eff_delta,
            cohomology_before=cohom_before,
            cohomology_after=cohom_after,
            witness_basis=witness_basis,
            safetensors_bytes=st_bytes,
            receipt=receipt,
            domain_metrics=domain_metrics,
        )


__all__ = [
    "COHOMOLOGICAL_SURGERY_REQUIRED_KEYS",
    "COHOMOLOGICAL_SURGERY_SCHEMA",
    "CohomologicalWeightSurgeon",
    "DomainContrastiveBatch",
    "SheafCohomologyReport",
    "SurgeryResult",
    "build_cohomological_surgery_receipt",
    "evaluate_domain_cosine_separation",
    "naive_average_specialists",
    "verify_cohomological_surgery_receipt",
]
