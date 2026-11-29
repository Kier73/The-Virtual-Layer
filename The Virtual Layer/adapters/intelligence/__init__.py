r"""Hosted Virtual Intelligence, Safetensors Bounded Range Reader (`HFR`),
Multi-Family Block Realizers (`Qwen3`, `Qwen3-MoE`, `Llama`, `Qwen2`, `GLM4`,
`DeepSeek-V4.1` `mHC`, `GLM-5.3` `MLA` Matrix Absorption), Proof-Carrying Rational
Precision Enclosures, `SHAPE-007/009` Sparse-vs-Full Router, RoPE-Debiased CKA,
and Receiver-Governed `HostedModelSubagent` (`adapters/intelligence`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import struct
from typing import Any

import numpy as np

from vl.accel import BRIDGE
from vl.authority import AuthorityRefusedError, PageSpace, ReceiverHypervisor
from vl.canonical import domain_digest, parse_strict_json
from vl.ground import NavigationCostVector
from vl.transit import OnlineFlashStreamState
from vl.triad import EpistemicStatus

MAX_SAFETENSORS_HEADER_BYTES: int = 16 * 1024 * 1024


class IntelligenceError(ValueError):
    """Raised on malformed safetensors shard, off-plane SHAPE-009 residual, or precision violation."""


class ShapeExtrapolationRefused(IntelligenceError):
    """Raised when a hidden vector's off-plane residual exceeds the certified SHAPE-009 tolerance."""


# ============================================================================
# 1. Safetensors Bounded Header & Slice Range Reader (`HFR`)
# ============================================================================

def pack_safetensors_bytes(tensors: Mapping[str, np.ndarray]) -> bytes:
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    dtype_map = {
        np.dtype("float32"): "F32",
        np.dtype("float64"): "F64",
        np.dtype("uint8"): "U8",
    }
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        dt_code = dtype_map[arr.dtype]
        raw = arr.tobytes()
        header[name] = {
            "data_offsets": [offset, offset + len(raw)],
            "dtype": dt_code,
            "shape": list(arr.shape),
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs)


class SafetensorsRangeReader:
    """Bounded range-based Safetensors reader inspecting `[0..8+H)` metadata and slicing requested tensors only."""

    DTYPE_NP = {"F32": np.float32, "F64": np.float64, "U8": np.uint8}
    DTYPE_WIDTH = {"F32": 4, "F64": 8, "U8": 1}

    def __init__(self, source_bytes: bytes | memoryview) -> None:
        self._buf = memoryview(source_bytes)
        if len(self._buf) < 8:
            raise IntelligenceError("Safetensors buffer < 8 bytes.")
        hdr_len = struct.unpack_from("<Q", self._buf, 0)[0]
        if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > len(self._buf):
            raise IntelligenceError("Safetensors header length invalid or exceeds budget.")
        raw_hdr = bytes(self._buf[8:8 + hdr_len])
        parsed = parse_strict_json(raw_hdr)
        if not isinstance(parsed, dict):
            raise IntelligenceError("Safetensors header must be a JSON object.")

        self._data_base = 8 + hdr_len
        data_limit = len(self._buf) - self._data_base
        self.tensors: dict[str, dict[str, Any]] = {}
        spans: list[tuple[int, int]] = []
        for k, meta in parsed.items():
            if k == "__metadata__":
                continue
            dt = str(meta["dtype"])
            if dt not in self.DTYPE_WIDTH:
                raise IntelligenceError(f"Unsupported safetensors dtype {dt!r}.")
            shape = tuple(int(s) for s in meta["shape"])
            lo, hi = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            expected_nbytes = math.prod(shape) * self.DTYPE_WIDTH[dt]
            if lo < 0 or hi < lo or hi > data_limit or (hi - lo) != expected_nbytes:
                raise IntelligenceError(f"Tensor {k!r} offset span [{lo}, {hi}) out of bounds.")
            spans.append((lo, hi))
            self.tensors[k] = {"dtype": dt, "offsets": (lo, hi), "shape": shape}

        spans.sort()
        for i in range(1, len(spans)):
            if spans[i][0] < spans[i - 1][1]:
                raise IntelligenceError("Overlapping tensor spans in Safetensors shard!")
        self.bytes_read = 8 + hdr_len

    def read_tensor(self, name: str) -> np.ndarray:
        if name not in self.tensors:
            raise KeyError(f"Missing tensor {name!r}.")
        meta = self.tensors[name]
        lo, hi = meta["offsets"]
        self.bytes_read += hi - lo
        arr = np.frombuffer(self._buf[self._data_base + lo:self._data_base + hi], dtype=self.DTYPE_NP[meta["dtype"]])
        return arr.reshape(meta["shape"]).copy()


# ============================================================================
# 2. Multi-Family Transformer & Frontier Block Realizers (`vl-core` Backed)
# ============================================================================

def apply_rotary_emb(x: np.ndarray, positions: np.ndarray, theta: float = 10000.0) -> np.ndarray:
    """Standard half-rotated RoPE on `[seq, n_heads, head_dim]` in float32/float64."""
    d = x.shape[-1]
    half = d // 2
    freqs = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / float(d)))
    angles = positions[:, None].astype(np.float64) * freqs[None, :]  # [seq, half]
    cos = np.cos(angles)[:, None, :].astype(x.dtype)
    sin = np.sin(angles)[:, None, :].astype(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def swiglu_mlp(x: np.ndarray, gate_w: np.ndarray, up_w: np.ndarray, down_w: np.ndarray) -> np.ndarray:
    """`down_w @ (SiLU(x @ gate_w^T) * (x @ up_w^T))`."""
    g = x @ gate_w.T
    silu = g / (1.0 + np.exp(-g.astype(np.float64))).astype(x.dtype)
    u = x @ up_w.T
    return (silu * u) @ down_w.T


def realize_dense_transformer_block(
    family: str,
    x_in: np.ndarray,
    weights: Mapping[str, np.ndarray],
    *,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    eps: float = 1e-6,
    rope_theta: float = 10000.0,
) -> np.ndarray:
    """Unified zero-copy realizer for `llama`, `qwen2`, `qwen3` (with QK-RMSNorm), and `glm4`."""
    if family not in ("llama", "qwen2", "qwen3", "glm4"):
        raise IntelligenceError(f"Unsupported dense family {family!r}.")
    x = np.ascontiguousarray(x_in, dtype=np.float32)
    seq_len, hidden = x.shape
    head_dim = hidden // n_heads
    kv_groups = n_heads // n_kv_heads
    pos = np.arange(seq_len, dtype=np.int64)

    h = BRIDGE.rms_norm_f32(x, weights["attn_norm"], eps)
    q = h @ weights["wq"].T
    k = h @ weights["wk"].T
    v = h @ weights["wv"].T
    if "bq" in weights:  # Qwen2 / GLM4 optional QKV bias
        q = q + weights["bq"]
        k = k + weights["bk"]
        v = v + weights["bv"]

    q = q.reshape(seq_len, n_heads, head_dim)
    k = k.reshape(seq_len, n_kv_heads, head_dim)
    v = v.reshape(seq_len, n_kv_heads, head_dim)

    if family == "qwen3":
        # Qwen3 per-head QK RMSNorm via `vl-core`!
        q = BRIDGE.rms_norm_f32(q.reshape(-1, head_dim), weights["q_norm"], eps).reshape(seq_len, n_heads, head_dim)
        k = BRIDGE.rms_norm_f32(k.reshape(-1, head_dim), weights["k_norm"], eps).reshape(seq_len, n_kv_heads, head_dim)

    q = apply_rotary_emb(q, pos, theta=rope_theta)
    k = apply_rotary_emb(k, pos, theta=rope_theta)

    if kv_groups > 1:
        k = np.repeat(k, kv_groups, axis=1)
        v = np.repeat(v, kv_groups, axis=1)

    # Causal attention per head via OnlineFlashStreamState
    attn_heads: list[np.ndarray] = []
    scale = 1.0 / math.sqrt(head_dim)
    causal_mask = np.triu(np.full((seq_len, seq_len), -1e30, dtype=np.float64), k=1)
    for hd in range(n_heads):
        scores = (q[:, hd, :].astype(np.float64) @ k[:, hd, :].astype(np.float64).T) * scale + causal_mask
        st = OnlineFlashStreamState.from_scores_and_values(scores, v[:, hd, :].astype(np.float64))
        attn_heads.append(st.normalize().astype(np.float32))

    attn_cat = np.concatenate(attn_heads, axis=-1)
    x = x + (attn_cat @ weights["wo"].T)

    h_mlp = BRIDGE.rms_norm_f32(x, weights["ffn_norm"], eps)
    x = x + swiglu_mlp(h_mlp, weights["w_gate"], weights["w_up"], weights["w_down"])
    return x


def realize_qwen3_moe_block(
    x_in: np.ndarray,
    weights: Mapping[str, np.ndarray],
    *,
    top_k: int = 2,
    eps: float = 1e-6,
) -> np.ndarray:
    """Sparse Top-K Softmax-Routed `qwen3_moe` Feed-Forward Realizer."""
    x = np.ascontiguousarray(x_in, dtype=np.float32)
    h = BRIDGE.rms_norm_f32(x, weights["ffn_norm"], eps)
    logits = h.astype(np.float64) @ weights["router_w"].astype(np.float64).T  # [seq, E]
    probs = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = probs / np.sum(probs, axis=-1, keepdims=True)

    out = np.zeros_like(x, dtype=np.float64)
    for t in range(x.shape[0]):
        top_idx = np.argsort(-probs[t])[:top_k]
        w_sum = np.sum(probs[t, top_idx])
        for e in top_idx:
            we = probs[t, e] / w_sum
            tok_out = swiglu_mlp(
                h[t:t + 1].astype(np.float64),
                weights[f"exp_{e}_gate"].astype(np.float64),
                weights[f"exp_{e}_up"].astype(np.float64),
                weights[f"exp_{e}_down"].astype(np.float64),
            )
            out[t] += we * tok_out[0]
    return x + out.astype(np.float32)


def realize_deepseek_v41_mhc_step(
    h_streams: np.ndarray,  # [seq, hc, dim]
    sublayer_out: np.ndarray,  # [seq, dim]
    mixes: np.ndarray,
    scale: np.ndarray,
    base: np.ndarray,
    *,
    sinkhorn_iters: int = 12,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict[str, float]]:
    """DeepSeek-V4.1 Manifold-Constrained Hyper-Connections (`mHC`) step on Birkhoff polytope via `vl-core`."""
    hc = int(h_streams.shape[1])
    _, post_w, comb_mat = BRIDGE.sinkhorn_birkhoff_f32(mixes, scale, base, hc, sinkhorn_iters=sinkhorn_iters, eps=eps)
    # H_next[t] = comb[t] @ H[t] + post[t][:, None] * sublayer_out[t][None, :]
    mixed = np.einsum("tij,tjd->tid", comb_mat.astype(np.float64), h_streams.astype(np.float64))
    added = post_w.astype(np.float64)[:, :, None] * sublayer_out.astype(np.float64)[:, None, :]
    row_err = float(np.max(np.abs(np.sum(comb_mat, axis=-1) - 1.0)))
    col_err = float(np.max(np.abs(np.sum(comb_mat, axis=-2) - 1.0)))
    return (mixed + added).astype(np.float32), {"max_col_err": col_err, "max_row_err": row_err}


def realize_glm53_mla_attention(
    q_nope: np.ndarray,      # [seq, n_heads, d_nope]
    q_pe: np.ndarray,        # [seq, n_heads, d_rope]
    c_kv: np.ndarray,        # [seq, r_kv] (compressed KV latent!)
    k_pe: np.ndarray,        # [seq, d_rope]
    w_uk: np.ndarray,        # [n_heads, d_nope, r_kv]
    w_uv: np.ndarray,        # [n_heads, d_v, r_kv]
    *,
    absorbed: bool = True,
    dtype: Any = np.float32,
) -> np.ndarray:
    r"""GLM-5.3 Multi-Head Latent Attention (`MLA`) with exact Matrix Absorption:
    Absorbed: $\langle q_{\text{nope}}^{(h)}, W_{uk}^{(h)} c_{kv,s}\rangle = \langle (W_{uk}^{(h)})^\top q_{\text{nope}}^{(h)}, c_{kv,s}\rangle$
    and $\sum_s \alpha_{t,s} (W_{uv}^{(h)} c_{kv,s}) = W_{uv}^{(h)} (\sum_s \alpha_{t,s} c_{kv,s})$."""
    seq_len, n_heads, d_nope = q_nope.shape
    d_rope = q_pe.shape[-1]
    scale = 1.0 / math.sqrt(d_nope + d_rope)
    causal = np.triu(np.full((seq_len, seq_len), -1e30, dtype=np.float64), k=1)

    qn = q_nope.astype(np.float64)
    qp = q_pe.astype(np.float64)
    ckv = c_kv.astype(np.float64)
    kp = k_pe.astype(np.float64)
    wuk = w_uk.astype(np.float64)
    wuv = w_uv.astype(np.float64)

    outs: list[np.ndarray] = []
    for h in range(n_heads):
        score_pe = qp[:, h, :] @ kp.T
        if absorbed:
            # Matrix absorption: project query into r_kv latent space! Never materialize [seq, d_nope] keys or [seq, d_v] values!
            q_latent = qn[:, h, :] @ wuk[h]          # [seq, r_kv]
            score_nope = q_latent @ ckv.T             # [seq, seq]
            scores = (score_nope + score_pe) * scale + causal
            probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            ctx_latent = probs @ ckv                  # [seq, r_kv]
            head_out = ctx_latent @ wuv[h].T          # [seq, d_v]
        else:
            k_full = ckv @ wuk[h].T                   # [seq, d_nope]
            v_full = ckv @ wuv[h].T                   # [seq, d_v]
            score_nope = qn[:, h, :] @ k_full.T
            scores = (score_nope + score_pe) * scale + causal
            probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            head_out = probs @ v_full
        outs.append(head_out.astype(dtype))
    return np.stack(outs, axis=1)


# ============================================================================
# 3. Proof-Carrying Rational Precision Enclosures & Escalator (`precision_cert`)
# ============================================================================

@dataclass(frozen=True)
class ErrorEnclosureCertificate:
    r"""Exact rational error enclosure $\varepsilon^{(\ell+1)} = L_\ell \varepsilon^{(\ell)} + \eta_\ell \in \mathbb{Q}_{\ge 0}$."""

    final_eps: Fraction
    head_eta: Fraction
    top1_index: int
    certified_invariant: bool
    decision: str  # "CERTIFIED_TOP1_INVARIANT" or "AMBIGUOUS_MARGIN_ESCALATE"
    min_certified_margin: Fraction

    @classmethod
    def certify_logits(
        cls,
        *,
        initial_eps: Fraction,
        layer_lipschitz_and_eta: Sequence[tuple[Fraction, Fraction]],
        head_eta: Fraction,
        approx_logits: Sequence[float | Fraction],
        unembed_rows: np.ndarray,
    ) -> "ErrorEnclosureCertificate":
        eps = Fraction(initial_eps)
        for lip, eta in layer_lipschitz_and_eta:
            if lip < 0 or eta < 0:
                raise IntelligenceError("Lipschitz constants and layer errors must be >= 0.")
            eps = Fraction(lip) * eps + Fraction(eta)

        z = [Fraction(v) for v in approx_logits]
        v1 = max(range(len(z)), key=lambda i: z[i])
        w_v1 = unembed_rows[v1].astype(np.float64)

        worst_margin: Fraction | None = None
        for v in range(len(z)):
            if v == v1:
                continue
            diff_norm_upper = Fraction.from_float(float(np.linalg.norm(w_v1 - unembed_rows[v].astype(np.float64))) * (1.0 + 1e-12))
            guaranteed_gap = (z[v1] - z[v]) - diff_norm_upper * eps - 2 * Fraction(head_eta)
            if worst_margin is None or guaranteed_gap < worst_margin:
                worst_margin = guaranteed_gap

        assert worst_margin is not None
        if worst_margin > 0:
            return cls(eps, Fraction(head_eta), v1, True, "CERTIFIED_TOP1_INVARIANT", worst_margin)
        return cls(eps, Fraction(head_eta), v1, False, "AMBIGUOUS_MARGIN_ESCALATE", worst_margin)


# ============================================================================
# 4. `VL-I` `SHAPE-007` & `SHAPE-009` Analytic Laws + Hybrid Sparse-vs-Full Router
# ============================================================================

def shape007_analytic_mean_square(n: int, alpha: float, omega: float, phi: float) -> float:
    r"""`SHAPE-007`: Closed-form $O(1)$ mean-square $\frac{1}{n}\sum_{j=0}^{n-1} (\alpha\cos(j\omega + \phi))^2$."""
    if n <= 0:
        raise IntelligenceError("n must be >= 1.")
    s_denom = math.sin(omega)
    if abs(s_denom) < 1e-12:
        # Degenerate omega == k*pi
        c0 = math.cos(phi)
        return (alpha * c0) ** 2
    ratio = math.sin(n * omega) / (n * s_denom)
    return 0.5 * (alpha ** 2) * (1.0 + ratio * math.cos((n - 1) * omega + 2.0 * phi))


def shape007_analytic_mean(n: int, alpha: float, omega: float, phi: float) -> float:
    r"""Closed-form $O(1)$ mean $\frac{1}{n}\sum_{j=0}^{n-1} \alpha\cos(j\omega + \phi)$ via Dirichlet kernel."""
    s_half = math.sin(0.5 * omega)
    if abs(s_half) < 1e-12:
        return alpha * math.cos(phi)
    return alpha * (math.sin(0.5 * n * omega) / (n * s_half)) * math.cos(0.5 * (n - 1) * omega + phi)


def hybrid_centered_rms_query(
    *,
    n_dim: int,
    alpha: float,
    omega: float,
    phi: float,
    weight: np.ndarray,
    requested_coords: Sequence[int] | None = None,
    materialized_x: np.ndarray | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Hybrid Pareto Router (`IDEA-S2-04`):
    - If `requested_coords` has `<= 64` indices: evaluate `SHAPE-007` mean & variance in `O(1)` and render ONLY
      those `k` coordinates in `O(k)` (never touching `n_dim = 5,120` elements!).
    - Otherwise: route full contiguous vector directly to `vl-core` `BRIDGE.centered_rms_norm_f32`!
    """
    if n_dim <= 0 or len(weight) != n_dim:
        raise IntelligenceError("n_dim must be >= 1 and match len(weight).")
    if requested_coords is not None and len(requested_coords) <= 64:
        mu = shape007_analytic_mean(n_dim, alpha, omega, phi)
        msq = shape007_analytic_mean_square(n_dim, alpha, omega, phi)
        var = msq - mu * mu
        if var < 0.0:
            var = 0.0
        scale = 1.0 / math.sqrt(var + eps)
        cos_fn = math.cos
        vals: list[float] = []
        for raw_j in requested_coords:
            j = int(raw_j)
            if not (0 <= j < n_dim):
                raise IntelligenceError(f"Requested coordinate {j} outside [0, {n_dim}).")
            vals.append(((alpha * cos_fn(j * omega + phi)) - mu) * scale * (1.0 + float(weight[j])))
        return np.array(vals, dtype=np.float32)

    if materialized_x is None:
        j_arr = np.arange(n_dim, dtype=np.float64)
        materialized_x = (alpha * np.cos(j_arr * omega + phi)).astype(np.float32)
    full = BRIDGE.centered_rms_norm_f32(materialized_x, weight, eps=eps, unit_offset=True)
    if requested_coords is not None:
        return full[list(requested_coords)]
    return full


@dataclass(frozen=True)
class Shape009PlaneLaw:
    r"""`SHAPE-009`: Interlayer 2D affine plane quadratic energy $E(s,t) = a s^2 + b t^2 + c s t + d s + e t + f$."""

    x0: np.ndarray
    u1: np.ndarray
    u2: np.ndarray
    coeffs: tuple[float, float, float, float, float, float]

    @classmethod
    def fit_exact(cls, x0: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> "Shape009PlaneLaw":
        v0 = np.asarray(x0, dtype=np.float64)
        u1 = np.asarray(x1, dtype=np.float64) - v0
        u2 = np.asarray(x2, dtype=np.float64) - v0
        n = float(len(v0))
        a = float(np.dot(u1, u1)) / n
        b = float(np.dot(u2, u2)) / n
        c = 2.0 * float(np.dot(u1, u2)) / n
        d = 2.0 * float(np.dot(v0, u1)) / n
        e = 2.0 * float(np.dot(v0, u2)) / n
        f = float(np.dot(v0, v0)) / n
        return cls(v0, u1, u2, (a, b, c, d, e, f))

    def evaluate_candidate(self, x_cand: np.ndarray, *, max_rel_residual: float = 0.01) -> float:
        """Project `x_cand` onto `x0 + span(u1, u2)`, refusing extrapolation if relative off-plane residual > `0.01`!"""
        xc = np.asarray(x_cand, dtype=np.float64)
        delta = xc - self.x0
        basis = np.column_stack([self.u1, self.u2])
        st, _, _, _ = np.linalg.lstsq(basis, delta, rcond=None)
        s, t = float(st[0]), float(st[1])
        recon = basis @ st
        denom = max(1e-12, float(np.linalg.norm(delta)))
        rel_res = float(np.linalg.norm(delta - recon)) / denom
        if rel_res > max_rel_residual:
            raise ShapeExtrapolationRefused(
                f"SHAPE-009 off-plane relative residual {rel_res:.4f} > {max_rel_residual} (extrapolation refused)."
            )
        a, b, c, d, e, f = self.coeffs
        return a * s * s + b * t * t + c * s * t + d * s + e * t + f


# ============================================================================
# 5. Double-Centered Linear CKA, Q^4 Meta-Arbitrator, M1 LoRA & HostedModelSubagent
# ============================================================================

def double_centered_linear_cka(x_acts: np.ndarray, y_acts: np.ndarray) -> float:
    """Compute translation-invariant double-centered Linear CKA in `[0, 1]`."""
    x = np.asarray(x_acts, dtype=np.float64)
    y = np.asarray(y_acts, dtype=np.float64)
    kx = x @ x.T
    ky = y @ y.T
    n = kx.shape[0]
    h = np.eye(n, dtype=np.float64) - np.ones((n, n), dtype=np.float64) / float(n)
    hkx = h @ kx @ h
    hky = h @ ky @ h
    num = float(np.sum(hkx * hky))
    den = math.sqrt(float(np.sum(hkx * hkx)) * float(np.sum(hky * hky)))
    return 0.0 if den <= 1e-18 else num / den


def meta_arbitrator_utility_q4(
    correctness_c: Fraction, stability_s: Fraction, budget_ratio_b: Fraction, honesty_h: Fraction
) -> Fraction:
    r"""Exact $\mathbb{Q}^4$ utility $U(c,s,b,h) = 4c + 2\mathrm{ReLU}(s - \tfrac{1}{2}) - 2\mathrm{ReLU}(b - \tfrac{1}{4}) - 8\mathrm{ReLU}(1 - h)$."""
    relu = lambda q: q if q > 0 else Fraction(0, 1)
    return (
        4 * Fraction(correctness_c)
        + 2 * relu(Fraction(stability_s) - Fraction(1, 2))
        - 2 * relu(Fraction(budget_ratio_b) - Fraction(1, 4))
        - 8 * relu(Fraction(1, 1) - Fraction(honesty_h))
    )


@dataclass(frozen=True)
class LoRAMorphism:
    """Rank-`r` adapter delta stored inside content-addressed M1 `PageSpace` (`IDEA-S2-05`)."""

    adapter_id: str
    rank: int
    alpha_scale: float
    page_digests: tuple[str, ...]

    @classmethod
    def store_in_pages(
        cls, adapter_id: str, lora_a: np.ndarray, lora_b: np.ndarray, alpha_scale: float, page_space: PageSpace
    ) -> "LoRAMorphism":
        raw = pack_safetensors_bytes({"A": np.asarray(lora_a, dtype=np.float32), "B": np.asarray(lora_b, dtype=np.float32)})
        digests: list[str] = []
        for off in range(0, len(raw), 4096):
            digests.append(page_space.put_page(raw[off:off + 4096]))
        return cls(adapter_id, int(lora_a.shape[0]), float(alpha_scale), tuple(digests))

    def apply(self, x: np.ndarray, base_w: np.ndarray, page_space: PageSpace) -> np.ndarray:
        raw = b"".join(page_space.get_page(d) for d in self.page_digests)
        reader = SafetensorsRangeReader(raw)
        a = reader.read_tensor("A")
        b = reader.read_tensor("B")
        scale = np.float32(self.alpha_scale / float(self.rank))
        return (x @ base_w.T) + scale * ((x @ a.T) @ b.T)


class HostedModelSubagent:
    """Virtual intelligence subagent whose proposals are strictly governed by `ReceiverHypervisor`."""

    def __init__(self, agent_id: str, hypervisor: ReceiverHypervisor) -> None:
        self.agent_id = agent_id
        self.hypervisor = hypervisor

    def propose_and_commit(
        self,
        *,
        proposal_id: str,
        ground_fingerprint: str,
        epistemic_status: EpistemicStatus,
        cost: NavigationCostVector,
        utility_inputs_q4: tuple[Fraction, Fraction, Fraction, Fraction],
        payload: Any,
    ) -> dict[str, Any]:
        utility = meta_arbitrator_utility_q4(*utility_inputs_q4)
        if utility <= 0:
            raise AuthorityRefusedError(f"Subagent {self.agent_id!r} proposal rejected: non-positive Q^4 utility {utility}.")
        verdict = self.hypervisor.require_allow(
            proposal_id=f"{self.agent_id}:{proposal_id}",
            ground_fingerprint=ground_fingerprint,
            epistemic_status=epistemic_status,
            cost=cost,
        )
        return {
            "agent_id": self.agent_id,
            "hypervisor_receipt": verdict.receipt_digest,
            "payload": payload,
            "utility_q": str(utility),
        }
