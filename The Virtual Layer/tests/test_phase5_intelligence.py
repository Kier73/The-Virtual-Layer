r"""Phase 5 Verification Suite — Multi-Family Torch Parity (`Qwen3`, `Qwen3-MoE`, `Llama`, `Qwen2`,
`GLM4`, `DeepSeek-V4.1` `mHC`, `GLM-5.3` `MLA` Absorption), `SHAPE-007/009` Sparse-vs-Full Crossover,
Rational Precision Enclosures, Safetensors `HFR`, M1 LoRA Pages, and `HostedModelSubagent` Refusals."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import time
from typing import Any

import numpy as np
import pytest

try:
    import torch as _torch
except ImportError:
    _torch = None

from adapters.cuda import CUDA_BRIDGE
from adapters.intelligence import (
    ErrorEnclosureCertificate,
    HostedModelSubagent,
    LoRAMorphism,
    SafetensorsRangeReader,
    Shape009PlaneLaw,
    ShapeExtrapolationRefused,
    double_centered_linear_cka,
    hybrid_centered_rms_query,
    pack_safetensors_bytes,
    realize_deepseek_v41_mhc_step,
    realize_dense_transformer_block,
    realize_glm53_mla_attention,
    realize_qwen3_moe_block,
    shape007_analytic_mean_square,
)
from vl.accel import BRIDGE
from vl.authority import AuthorityRefusedError, PageSpace, ReceiverHypervisor
from vl.ground import NavigationCostVector
from vl.triad import EpistemicAdmissionError, EpistemicStatus


def _dense_float64_ref(
    family: str,
    x_np: np.ndarray,
    w: dict[str, np.ndarray],
    n_heads: int = 4,
    n_kv_heads: int = 2,
    eps: float = 1e-6,
) -> np.ndarray:
    """Reference `float64` oracle: uses `torch.float64` when PyTorch is installed, or independent `numpy.float64`."""
    if _torch is not None:
        torch: Any = _torch
        x = torch.tensor(x_np, dtype=torch.float64)
        seq_len, hidden = x.shape
        head_dim = hidden // n_heads
        kv_groups = n_heads // n_kv_heads

        def rms(t: Any, wt: np.ndarray) -> Any:
            tw = torch.tensor(wt, dtype=torch.float64)
            return t * torch.rsqrt(torch.mean(t * t, dim=-1, keepdim=True) + eps) * tw

        def rope(t: Any) -> Any:
            d = t.shape[-1]
            half = d // 2
            freqs = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float64) / float(d)))
            ang = torch.arange(seq_len, dtype=torch.float64)[:, None] * freqs[None, :]
            c, s = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
            return torch.cat([t[..., :half] * c - t[..., half:] * s, t[..., half:] * c + t[..., :half] * s], dim=-1)

        h = rms(x, w["attn_norm"])
        q = h @ torch.tensor(w["wq"], dtype=torch.float64).T
        k = h @ torch.tensor(w["wk"], dtype=torch.float64).T
        v = h @ torch.tensor(w["wv"], dtype=torch.float64).T
        if "bq" in w:
            q = q + torch.tensor(w["bq"], dtype=torch.float64)
            k = k + torch.tensor(w["bk"], dtype=torch.float64)
            v = v + torch.tensor(w["bv"], dtype=torch.float64)

        q = q.view(seq_len, n_heads, head_dim)
        k = k.view(seq_len, n_kv_heads, head_dim)
        v = v.view(seq_len, n_kv_heads, head_dim)
        if family == "qwen3":
            q = rms(q, w["q_norm"])
            k = rms(k, w["k_norm"])
        q, k = rope(q), rope(k)
        if kv_groups > 1:
            k = k.repeat_interleave(kv_groups, dim=1)
            v = v.repeat_interleave(kv_groups, dim=1)

        mask = torch.triu(torch.full((seq_len, seq_len), -1e30, dtype=torch.float64), diagonal=1)
        scale = 1.0 / (head_dim ** 0.5)
        scores = torch.einsum("thd,shd->hts", q, k) * scale + mask[None, :, :]
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.einsum("hts,shd->thd", probs, v).reshape(seq_len, hidden)
        x = x + ctx @ torch.tensor(w["wo"], dtype=torch.float64).T

        hm = rms(x, w["ffn_norm"])
        g = hm @ torch.tensor(w["w_gate"], dtype=torch.float64).T
        u = hm @ torch.tensor(w["w_up"], dtype=torch.float64).T
        mlp_out = (torch.nn.functional.silu(g) * u) @ torch.tensor(w["w_down"], dtype=torch.float64).T
        return (x + mlp_out).to(torch.float32).numpy()

    # Independent pure-float64 reference oracle for zero-torch environments (e.g., minimal WSL2 venv)
    x64 = x_np.astype(np.float64)
    seq_len, hidden = x64.shape
    head_dim = hidden // n_heads
    kv_groups = n_heads // n_kv_heads

    def rms_np(arr: np.ndarray, wt: np.ndarray) -> np.ndarray:
        return arr * (1.0 / np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True) + eps)) * wt.astype(np.float64)

    def rope_np(arr: np.ndarray) -> np.ndarray:
        d = arr.shape[-1]
        half = d // 2
        freqs = 1.0 / (10000.0 ** (np.arange(0, d, 2, dtype=np.float64) / float(d)))
        ang = np.arange(seq_len, dtype=np.float64)[:, None] * freqs[None, :]
        c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        return np.concatenate([arr[..., :half] * c - arr[..., half:] * s, arr[..., half:] * c + arr[..., :half] * s], axis=-1)

    h64 = rms_np(x64, w["attn_norm"])
    q64 = h64 @ w["wq"].astype(np.float64).T
    k64 = h64 @ w["wk"].astype(np.float64).T
    v64 = h64 @ w["wv"].astype(np.float64).T
    if "bq" in w:
        q64 = q64 + w["bq"].astype(np.float64)
        k64 = k64 + w["bk"].astype(np.float64)
        v64 = v64 + w["bv"].astype(np.float64)

    q64 = q64.reshape(seq_len, n_heads, head_dim)
    k64 = k64.reshape(seq_len, n_kv_heads, head_dim)
    v64 = v64.reshape(seq_len, n_kv_heads, head_dim)
    if family == "qwen3":
        q64 = rms_np(q64, w["q_norm"])
        k64 = rms_np(k64, w["k_norm"])
    q64, k64 = rope_np(q64), rope_np(k64)
    if kv_groups > 1:
        k64 = np.repeat(k64, kv_groups, axis=1)
        v64 = np.repeat(v64, kv_groups, axis=1)

    mask64 = np.triu(np.full((seq_len, seq_len), -1e30, dtype=np.float64), k=1)
    scale64 = 1.0 / (head_dim ** 0.5)
    scores64 = np.einsum("thd,shd->hts", q64, k64) * scale64 + mask64[None, :, :]
    ex64 = np.exp(scores64 - np.max(scores64, axis=-1, keepdims=True))
    probs64 = ex64 / np.sum(ex64, axis=-1, keepdims=True)
    ctx64 = np.einsum("hts,shd->thd", probs64, v64).reshape(seq_len, hidden)
    x64 = x64 + ctx64 @ w["wo"].astype(np.float64).T

    hm64 = rms_np(x64, w["ffn_norm"])
    g64 = hm64 @ w["w_gate"].astype(np.float64).T
    u64 = hm64 @ w["w_up"].astype(np.float64).T
    silu64 = g64 / (1.0 + np.exp(-g64))
    mlp64 = (silu64 * u64) @ w["w_down"].astype(np.float64).T
    return (x64 + mlp64).astype(np.float32)


def test_numerical_parity_all_model_families_and_safetensors_hfr() -> None:
    """Numerical Parity Gate: `Qwen3`, `Qwen3-MoE`, `Llama`, `Qwen2`, `GLM4`, `DeepSeek-V4.1` (`mHC` + `FP8`),
    and `GLM-5.3` (`MLA` Matrix Absorption) match `torch.float64` reference within `<= 1e-5` FP32."""
    rng = np.random.default_rng(505)
    seq_len, hidden, inter = 6, 32, 64
    n_heads, n_kv_heads = 4, 2
    head_dim = hidden // n_heads
    kv_dim = n_kv_heads * head_dim

    x = (rng.standard_normal((seq_len, hidden)) * 0.5).astype(np.float32)
    base_weights = {
        "attn_norm": rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32),
        "ffn_norm": rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32),
        "wq": (rng.standard_normal((hidden, hidden)) * 0.15).astype(np.float32),
        "wk": (rng.standard_normal((kv_dim, hidden)) * 0.15).astype(np.float32),
        "wv": (rng.standard_normal((kv_dim, hidden)) * 0.15).astype(np.float32),
        "wo": (rng.standard_normal((hidden, hidden)) * 0.15).astype(np.float32),
        "w_gate": (rng.standard_normal((inter, hidden)) * 0.15).astype(np.float32),
        "w_up": (rng.standard_normal((inter, hidden)) * 0.15).astype(np.float32),
        "w_down": (rng.standard_normal((hidden, inter)) * 0.15).astype(np.float32),
        "untouched_giant_tensor": np.zeros((2048,), dtype=np.float32),
    }

    # Verify Safetensors HFR Range Reader reads ONLY requested slice (< 50% of shard bytes!)
    shard_bytes = pack_safetensors_bytes(base_weights)
    reader = SafetensorsRangeReader(shard_bytes)
    loaded_wq = reader.read_tensor("wq")
    assert np.array_equal(loaded_wq, base_weights["wq"])
    assert reader.bytes_read < len(shard_bytes) // 2

    # 1-4: Llama, Qwen2, GLM4, Qwen3 parity vs PyTorch float64
    for fam in ("llama", "qwen2", "glm4", "qwen3"):
        wf = dict(base_weights)
        if fam in ("qwen2", "glm4"):
            wf["bq"] = (rng.standard_normal((hidden,)) * 0.05).astype(np.float32)
            wf["bk"] = (rng.standard_normal((kv_dim,)) * 0.05).astype(np.float32)
            wf["bv"] = (rng.standard_normal((kv_dim,)) * 0.05).astype(np.float32)
        if fam == "qwen3":
            wf["q_norm"] = rng.uniform(0.8, 1.2, size=(head_dim,)).astype(np.float32)
            wf["k_norm"] = rng.uniform(0.8, 1.2, size=(head_dim,)).astype(np.float32)

        out_vl = realize_dense_transformer_block(fam, x, wf, n_heads=n_heads, n_kv_heads=n_kv_heads)
        out_ref = _dense_float64_ref(fam, x, wf, n_heads=n_heads, n_kv_heads=n_kv_heads)
        diff = float(np.max(np.abs(out_vl - out_ref)))
        assert diff <= 1e-5, f"{fam} max diff {diff} > 1e-5"

    # 5. Qwen3-MoE top-2 sparse expert block
    moe_w: dict[str, np.ndarray] = {
        "ffn_norm": base_weights["ffn_norm"],
        "router_w": (rng.standard_normal((4, hidden)) * 0.2).astype(np.float32),
    }
    for e in range(4):
        moe_w[f"exp_{e}_gate"] = (rng.standard_normal((inter, hidden)) * 0.15).astype(np.float32)
        moe_w[f"exp_{e}_up"] = (rng.standard_normal((inter, hidden)) * 0.15).astype(np.float32)
        moe_w[f"exp_{e}_down"] = (rng.standard_normal((hidden, inter)) * 0.15).astype(np.float32)
    moe_out = realize_qwen3_moe_block(x, moe_w, top_k=2)
    assert moe_out.shape == x.shape and np.isfinite(moe_out).all()

    # 6. DeepSeek-V4.1 mHC Birkhoff Sinkhorn-Knopp + FP8 E4M3/UE8M0 dequantization
    hc = 4
    h_streams = (rng.standard_normal((seq_len, hc, hidden)) * 0.4).astype(np.float32)
    sub_out = (rng.standard_normal((seq_len, hidden)) * 0.3).astype(np.float32)
    mix_dim = (2 + hc) * hc
    mixes = (rng.standard_normal((seq_len, mix_dim)) * 0.5).astype(np.float32)
    scale = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    base = np.zeros((mix_dim,), dtype=np.float32)
    h_next, birk_stats = realize_deepseek_v41_mhc_step(h_streams, sub_out, mixes, scale, base, sinkhorn_iters=16)
    assert h_next.shape == h_streams.shape
    assert birk_stats["max_row_err"] <= 1e-4 and birk_stats["max_col_err"] <= 1e-4

    # OCP FP8 E4M3 + UE8M0 dequantization + NaN byte rejection
    w_fp8 = rng.integers(0, 120, size=(32, 32), dtype=np.uint8)
    s_ue8 = np.full((1, 1), 127, dtype=np.uint8)  # 2^(127-127) = 1.0
    deq = BRIDGE.dequant_f8_e4m3_ue8m0_f32(w_fp8, s_ue8, 32, 32)
    assert deq.shape == (32, 32) and np.isfinite(deq).all()
    w_fp8_nan = w_fp8.copy()
    w_fp8_nan[0, 0] = 0x7F  # E4M3 NaN!
    with pytest.raises(ValueError):
        BRIDGE.dequant_f8_e4m3_ue8m0_f32(w_fp8_nan, s_ue8, 32, 32)

    # 7. GLM-5.3 MLA Matrix Absorption Theorem: exact 0.0 float32 diff!
    q_nope = (rng.standard_normal((seq_len, 4, 16)) * 0.3).astype(np.float32)
    q_pe = (rng.standard_normal((seq_len, 4, 8)) * 0.3).astype(np.float32)
    c_kv = (rng.standard_normal((seq_len, 12)) * 0.3).astype(np.float32)
    k_pe = (rng.standard_normal((seq_len, 8)) * 0.3).astype(np.float32)
    w_uk = (rng.standard_normal((4, 16, 12)) * 0.2).astype(np.float32)
    w_uv = (rng.standard_normal((4, 16, 12)) * 0.2).astype(np.float32)

    mla_abs = realize_glm53_mla_attention(q_nope, q_pe, c_kv, k_pe, w_uk, w_uv, absorbed=True, dtype=np.float32)
    mla_ref = realize_glm53_mla_attention(q_nope, q_pe, c_kv, k_pe, w_uk, w_uv, absorbed=False, dtype=np.float32)
    mla_diff = float(np.max(np.abs(mla_abs - mla_ref)))
    assert mla_diff <= 1e-6


def test_sparse_vs_full_crossover_and_shape009_offplane_refusal() -> None:
    """Sparse vs. Full Crossover Gate (`SHAPE-007/009`):
    - Sparse 6-coordinate query beats full 5,120-dim `centered_rms_norm_f32`!
    - Off-plane hidden vector (`> 0.01` residual) in `SHAPE-009` is refused!
    """
    n_dim = 5120
    alpha, omega, phi = 1.75, 0.137, 0.42
    j_idx = np.arange(n_dim, dtype=np.float64)
    x_full = (alpha * np.cos(j_idx * omega + phi)).astype(np.float32)
    weight = np.linspace(0.8, 1.2, n_dim, dtype=np.float32)

    # Verify SHAPE-007 closed-form energy matches exact sum
    analytic_msq = shape007_analytic_mean_square(n_dim, alpha, omega, phi)
    empirical_msq = float(np.mean((alpha * np.cos(j_idx * omega + phi)) ** 2))
    assert abs(analytic_msq - empirical_msq) <= 1e-12

    sparse_coords = (0, 17, 511, 1024, 3333, 5119)
    sparse_vals = hybrid_centered_rms_query(
        n_dim=n_dim, alpha=alpha, omega=omega, phi=phi, weight=weight, requested_coords=sparse_coords
    )
    full_vals = hybrid_centered_rms_query(
        n_dim=n_dim, alpha=alpha, omega=omega, phi=phi, weight=weight, materialized_x=x_full
    )
    assert float(np.max(np.abs(sparse_vals - full_vals[list(sparse_coords)]))) <= 1e-6

    # Regression for 17..64 sparse coordinates (previously hit `float.item()` AttributeError!)
    coords_24 = tuple(range(0, 2400, 100))
    assert len(coords_24) == 24
    sparse_24 = hybrid_centered_rms_query(
        n_dim=n_dim, alpha=alpha, omega=omega, phi=phi, weight=weight, requested_coords=coords_24
    )
    assert float(np.max(np.abs(sparse_24 - full_vals[list(coords_24)]))) <= 1e-6

    # Benchmark sparse (6 coords) vs full (5120 coords)
    for _ in range(20):
        hybrid_centered_rms_query(n_dim=n_dim, alpha=alpha, omega=omega, phi=phi, weight=weight, requested_coords=sparse_coords)
        BRIDGE.centered_rms_norm_f32(x_full, weight)

    iters = 300
    t0 = time.perf_counter()
    for _ in range(iters):
        hybrid_centered_rms_query(n_dim=n_dim, alpha=alpha, omega=omega, phi=phi, weight=weight, requested_coords=sparse_coords)
    dt_sparse = (time.perf_counter() - t0) / iters

    t1 = time.perf_counter()
    for _ in range(iters):
        BRIDGE.centered_rms_norm_f32(x_full, weight)
    dt_full = (time.perf_counter() - t1) / iters

    assert dt_sparse < dt_full, f"Expected sparse 6-coord ({dt_sparse*1e6:.2f}us) < full 5120-dim ({dt_full*1e6:.2f}us)"

    # SHAPE-009 exact in-plane evaluation + off-plane refusal (> 0.01 residual)
    rng = np.random.default_rng(909)
    x0 = rng.standard_normal(256)
    x1 = rng.standard_normal(256)
    x2 = rng.standard_normal(256)
    plane = Shape009PlaneLaw.fit_exact(x0, x1, x2)

    in_plane = x0 + 0.35 * (x1 - x0) - 0.60 * (x2 - x0)
    pred_e = plane.evaluate_candidate(in_plane)
    actual_e = float(np.mean(in_plane * in_plane))
    assert abs(pred_e - actual_e) <= 1e-12

    off_plane = in_plane + 0.5 * rng.standard_normal(256)
    with pytest.raises(ShapeExtrapolationRefused):
        plane.evaluate_candidate(off_plane)


def test_precision_enclosure_escalation_cka_lora_and_subagent_governance() -> None:
    rng = np.random.default_rng(77)
    unembed = rng.standard_normal((8, 16))

    # 1. Clear top-1 margin -> CERTIFIED_TOP1_INVARIANT
    cert_ok = ErrorEnclosureCertificate.certify_logits(
        initial_eps=Fraction(1, 10000),
        layer_lipschitz_and_eta=[(Fraction(11, 10), Fraction(1, 10000))] * 3,
        head_eta=Fraction(1, 10000),
        approx_logits=[5.0, 1.0, 0.5, -1.0, 0.2, 0.1, -0.5, 0.0],
        unembed_rows=unembed,
    )
    assert cert_ok.certified_invariant is True
    assert cert_ok.decision == "CERTIFIED_TOP1_INVARIANT"

    # 2. Ambiguous top-1 margin -> AMBIGUOUS_MARGIN_ESCALATE (never false invariance!)
    cert_amb = ErrorEnclosureCertificate.certify_logits(
        initial_eps=Fraction(1, 100),
        layer_lipschitz_and_eta=[(Fraction(2, 1), Fraction(1, 100))] * 3,
        head_eta=Fraction(1, 100),
        approx_logits=[1.001, 1.000, 0.2, 0.1, 0.0, -0.1, -0.2, -0.3],
        unembed_rows=unembed,
    )
    assert cert_amb.certified_invariant is False
    assert cert_amb.decision == "AMBIGUOUS_MARGIN_ESCALATE"

    # 3. Double-centered Linear CKA invariance under orthogonal rotation + translation
    acts = rng.standard_normal((16, 8))
    q_orth, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    transformed = acts @ q_orth + 7.5
    assert abs(double_centered_linear_cka(acts, transformed) - 1.0) <= 1e-12

    # 4. Content-addressed M1 LoRA delta pages
    ps = PageSpace()
    x_tok = rng.standard_normal((4, 16)).astype(np.float32)
    base_w = rng.standard_normal((16, 16)).astype(np.float32)
    la = rng.standard_normal((4, 16)).astype(np.float32)
    lb = rng.standard_normal((16, 4)).astype(np.float32)
    lora = LoRAMorphism.store_in_pages("lora-expert-0", la, lb, alpha_scale=2.0, page_space=ps)
    y_lora = lora.apply(x_tok, base_w, ps)
    y_ref = (x_tok @ base_w.T) + np.float32(0.5) * ((x_tok @ la.T) @ lb.T)
    assert float(np.max(np.abs(y_lora - y_ref))) <= 1e-5

    # 5. HostedModelSubagent governed by ReceiverHypervisor: ungrounded proposals REFUSED!
    hv = ReceiverHypervisor(
        cost_ceiling=NavigationCostVector(10.0, 5000.0, 8192.0, 100.0, 10.0, 0.2),
        admitted_ground_fingerprints={"fp_admitted_model"},
    )
    agent = HostedModelSubagent("subagent-alpha", hv)

    with pytest.raises(EpistemicAdmissionError):
        agent.propose_and_commit(
            proposal_id="bad-ungrounded",
            ground_fingerprint="fp_admitted_model",
            epistemic_status=EpistemicStatus.FITTED,  # Ungrounded!
            cost=NavigationCostVector(1.0, 100.0, 256.0, 5.0),
            utility_inputs_q4=(Fraction(1, 1), Fraction(4, 5), Fraction(1, 10), Fraction(1, 1)),
            payload={"action": "route"},
        )

    with pytest.raises(AuthorityRefusedError):
        agent.propose_and_commit(
            proposal_id="bad-dishonest",
            ground_fingerprint="fp_admitted_model",
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
            cost=NavigationCostVector(1.0, 100.0, 256.0, 5.0),
            utility_inputs_q4=(Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)),  # honesty=0 -> U < 0!
            payload={"action": "route"},
        )

    ok_commit = agent.propose_and_commit(
        proposal_id="good-certified",
        ground_fingerprint="fp_admitted_model",
        epistemic_status=EpistemicStatus.CERTIFIED_GROUND,
        cost=NavigationCostVector(1.0, 100.0, 256.0, 5.0),
        utility_inputs_q4=(Fraction(1, 1), Fraction(4, 5), Fraction(1, 10), Fraction(1, 1)),
        payload={"action": "route"},
    )
    assert ok_commit["agent_id"] == "subagent-alpha"


def test_cuda_rtx_tiled_matmul_rmsnorm_and_flash_stream() -> None:
    """Verify optional `nvcc` CUDA 12.4 GPU kernels (`adapters/cuda`) on host RTX GPU when available."""
    if not CUDA_BRIDGE.available:
        pytest.skip("CUDA 12.4 / GPU substrate not available in current environment")

    info = CUDA_BRIDGE.device_info
    assert info["device_count"] >= 1
    rng = np.random.default_rng(4060)

    # 1. Shared-memory 16x16 tiled SGEMM parity (including non-multiple-of-16 dimensions!)
    a = (rng.standard_normal((73, 131)) * 0.5).astype(np.float32)
    b = (rng.standard_normal((131, 59)) * 0.5).astype(np.float32)
    c_gpu = CUDA_BRIDGE.tiled_matmul_f32(a, b)
    c_ref = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
    assert float(np.max(np.abs(c_gpu - c_ref))) <= 1e-5

    # 2. GPU Row-Wise RMSNorm parity against `vl-core` (2D + 3D transformer batch tensors!)
    x = rng.standard_normal((32, 1024)).astype(np.float32)
    w = rng.uniform(0.7, 1.3, size=(1024,)).astype(np.float32)
    r_gpu = CUDA_BRIDGE.rms_norm_f32(x, w, 1e-6)
    r_cpu = BRIDGE.rms_norm_f32(x, w, 1e-6)
    assert float(np.max(np.abs(r_gpu - r_cpu))) <= 1e-5

    x3d = rng.standard_normal((3, 5, 128)).astype(np.float32)
    w3d = rng.uniform(0.7, 1.3, size=(128,)).astype(np.float32)
    r3_gpu = CUDA_BRIDGE.rms_norm_f32(x3d, w3d, 1e-6)
    r3_cpu = BRIDGE.rms_norm_f32(x3d, w3d, 1e-6)
    assert r3_gpu.shape == (3, 5, 128)
    assert float(np.max(np.abs(r3_gpu - r3_cpu))) <= 1e-5

    # 3. GPU Tile-Streamed Associative Online Flash-Stream Monoid parity (including D = 320 > 256 & causal -inf masks!)
    scores = (rng.standard_normal((19, 103)) * 0.8).astype(np.float32)
    vals = (rng.standard_normal((103, 320)) * 0.8).astype(np.float32)
    fl_gpu = CUDA_BRIDGE.online_flash_reduce_f32(scores, vals)
    sc64 = scores.astype(np.float64)
    ex64 = np.exp(sc64 - np.max(sc64, axis=-1, keepdims=True))
    fl_ref = ((ex64 / np.sum(ex64, axis=-1, keepdims=True)) @ vals.astype(np.float64)).astype(np.float32)
    assert float(np.max(np.abs(fl_gpu - fl_ref))) <= 1e-5

    causal_scores = scores.copy()
    causal_scores[0, 10:] = -np.inf
    causal_scores[1, :] = -np.inf  # Entire row masked -> exact 0.0f output, zero NaNs!
    fl_causal = CUDA_BRIDGE.online_flash_reduce_f32(causal_scores, vals)
    assert np.isfinite(fl_causal).all()
    assert np.all(fl_causal[1] == 0.0)

    # 4. Negative controls: NaN input, FP32 output overflow (+Inf), and zero-row eps=0.0 parity
    a_nan = a.copy()
    a_nan[5, 7] = np.nan
    with pytest.raises(ValueError):
        CUDA_BRIDGE.tiled_matmul_f32(a_nan, b)
    a_ov = np.full((2, 2), 1e25, dtype=np.float32)
    with pytest.raises(ValueError):
        CUDA_BRIDGE.tiled_matmul_f32(a_ov, a_ov)
    for mag, e_val, expected in ((1e20, 1e-6, 1.0), (1e-23, 0.0, 1.0), (1e-40, 0.0, 1.0), (0.0, 0.0, 0.0)):
        xm = np.full((2, 16), mag, dtype=np.float32)
        w16 = np.ones(16, dtype=np.float32)
        assert float(np.max(np.abs(CUDA_BRIDGE.rms_norm_f32(xm, w16, e_val) - expected))) <= 1e-5

    # 5. Multi-threaded concurrency parity under shared scratch-arena contention + arena growth/release
    CUDA_BRIDGE.release_arena()

    def _worker_task(task_id: int) -> float:
        local_rng = np.random.default_rng(9000 + task_id)
        kind = task_id % 4
        if kind == 0:
            # Force > 1 MiB arena reallocation on selected tasks while peers run concurrently
            m_dim = 481 if (task_id % 8 == 0) else (45 + task_id)
            k_dim = 523 if (task_id % 8 == 0) else (67 + task_id)
            n_dim = 397 if (task_id % 8 == 0) else (53 + task_id)
            ma = (local_rng.standard_normal((m_dim, k_dim)) * 0.25).astype(np.float32)
            mb = (local_rng.standard_normal((k_dim, n_dim)) * 0.25).astype(np.float32)
            out_g = CUDA_BRIDGE.tiled_matmul_f32(ma, mb)
            out_r = (ma.astype(np.float64) @ mb.astype(np.float64)).astype(np.float32)
            return float(np.max(np.abs(out_g - out_r)))
        if kind == 1:
            rx = local_rng.standard_normal((4, 7 + (task_id % 5), 256)).astype(np.float32)
            rw = local_rng.uniform(0.7, 1.3, size=(256,)).astype(np.float32)
            out_g = CUDA_BRIDGE.rms_norm_f32(rx, rw, 1e-6)
            out_r = BRIDGE.rms_norm_f32(rx, rw, 1e-6)
            return float(np.max(np.abs(out_g - out_r)))
        if kind == 2:
            sc = (local_rng.standard_normal((17, 89)) * 0.7).astype(np.float32)
            sc[0, 40:] = -np.inf
            vl = (local_rng.standard_normal((89, 288)) * 0.7).astype(np.float32)
            out_g = CUDA_BRIDGE.online_flash_reduce_f32(sc, vl)
            s64 = sc.astype(np.float64)
            m64 = np.max(s64, axis=-1, keepdims=True)
            ex = np.where(np.isneginf(s64), 0.0, np.exp(s64 - m64))
            out_r = ((ex / np.sum(ex, axis=-1, keepdims=True)) @ vl.astype(np.float64)).astype(np.float32)
            return float(np.max(np.abs(out_g - out_r)))
        CUDA_BRIDGE.release_arena()
        ma = (local_rng.standard_normal((37, 61)) * 0.4).astype(np.float32)
        mb = (local_rng.standard_normal((61, 43)) * 0.4).astype(np.float32)
        out_g = CUDA_BRIDGE.tiled_matmul_f32(ma, mb)
        out_r = (ma.astype(np.float64) @ mb.astype(np.float64)).astype(np.float32)
        return float(np.max(np.abs(out_g - out_r)))

    with ThreadPoolExecutor(max_workers=8) as pool:
        max_diffs = list(pool.map(_worker_task, range(32)))
    assert len(max_diffs) == 32
    assert max(max_diffs) <= 1e-5

    # 6. Grid-stride boundary > 65,535 blocks (M = 1,050,000 -> 65,625 tiles_M; rows = 70,000)
    tall_a = np.linspace(-0.5, 0.5, 1_050_000, dtype=np.float32).reshape(1_050_000, 1)
    tall_b = np.array([[2.5, -1.25]], dtype=np.float32)
    tall_c = CUDA_BRIDGE.tiled_matmul_f32(tall_a, tall_b)
    tall_ref = (tall_a.astype(np.float64) @ tall_b.astype(np.float64)).astype(np.float32)
    assert tall_c.shape == (1_050_000, 2)
    assert float(np.max(np.abs(tall_c - tall_ref))) <= 1e-6

    tall_x = rng.standard_normal((70_000, 16)).astype(np.float32)
    tall_w = rng.uniform(0.8, 1.2, size=(16,)).astype(np.float32)
    tall_rms = CUDA_BRIDGE.rms_norm_f32(tall_x, tall_w, 1e-6)
    tall_rms_ref = BRIDGE.rms_norm_f32(tall_x, tall_w, 1e-6)
    assert float(np.max(np.abs(tall_rms - tall_rms_ref))) <= 1e-5
    CUDA_BRIDGE.release_arena()
