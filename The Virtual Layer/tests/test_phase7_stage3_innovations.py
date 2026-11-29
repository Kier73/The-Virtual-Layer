r"""Phase 7 (Stage 3) — Direct System Usage, Cross-OS Native Parity, & Research-Refactored Innovations:
- CKN-001 Causal Kernel Navigation (Tier A Rule 90 Rust Frobenius + Lucas oracle, Tier B O(N) Rust Rho-Orbit
  Atlas forward + inverse + mathematical "never" proofs, Tier C Putnam Guard ANF growth, Tier D Late-Binding
  Associative Causal Stream Monoid).
- TCN-002 Symplectic `SL(2, F_p)` Quadratic Transfer Ground (forward $10^{18}+7$, complex-FFT fidelity = 1,
  Tonelli-Shanks goals, earliest BSGS inverse, receipt verification) & TCN-001 Theta-Cayley partial-observation
  discovery with permutation-null refusal on noise and constant streams.
- PBG-005 Exact-Rational Hankel Predictive Law from black-box trace probes + infinite-horizon commutation.
- SHAPE-010 Monotone 3D Simplex Basis Expansion + Zero-Training FSM-to-ReLU Synthesis + Bit-Exact Dyadic
  Net2Wider & ReLU Identity Depth Morphisms.
- SHAPE-005 `HttpSafetensorsRangeMemory` (`BF16`/`F16`/`F32` decoding + E-CPU `PageSpace` 4 KiB CAS zero-network
  reuse) + offline `inspect_hf_layer0_live` harness.
- Multi-Stream RTX 4060 CUDA Slot Pool (`stream_pool_size == 4`) & Expanded `python -m vl` CLI Workbench.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import struct
import subprocess
import sys
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import pytest

from adapters.cuda import CUDA_BRIDGE
from adapters.intelligence import (
    HttpSafetensorsRangeMemory,
    IntelligenceError,
    SafetensorsRangeReader,
    Shape009PlaneLaw,
    Shape010SimplexLaw,
    ShapeExtrapolationRefused,
    compile_fsm_to_neural,
    eval_fsm_neural,
    insert_identity_depth,
    inspect_hf_layer0_live,
    widen_block_dyadic,
)
from vl.accel import BRIDGE
from vl.causal_kernel import (
    CausalStreamMonoid,
    RhoOrbitAtlas,
    build_ckn_nonlinear_vm_map,
    causality_anf_profile,
    rule90_lucas_oracle_cell,
    rule90_navigate,
    rule90_step,
)
from vl.hankel import learn_hankel_predictive_law
from vl.symplectic import (
    SymplecticGroundError,
    SymplecticTransferGround,
    admit_theta_cayley,
    direct_quadratic_transfer,
    ray_fidelity,
    verify_symplectic_receipt,
)
from vl.triad import MooreMachine, minimize_moore_quotient

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def _pack_bf16_safetensors(tensors: dict[str, np.ndarray]) -> bytes:
    """Pack float32 arrays as IEEE-754 BF16 safetensors bytes (matching real HuggingFace checkpoints)."""
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        u32 = arr.view(np.uint32)
        bf16_u16 = (u32 >> np.uint32(16)).astype("<u2")
        raw = bf16_u16.tobytes()
        header[name] = {
            "data_offsets": [offset, offset + len(raw)],
            "dtype": "BF16",
            "shape": list(arr.shape),
        }
        blobs.append(raw)
        offset += len(raw)
    hdr = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + b"".join(blobs)


def test_ckn001_all_four_tiers_and_native_parity() -> None:
    rng = np.random.default_rng(90)

    # Tier A: Rule 90 Frobenius kernel parity vs direct iteration + semigroup law + Lucas/Kummer oracle
    x0 = rng.integers(0, 2, 1009, dtype=np.uint8)
    cur = x0.copy()
    for t in range(1, 65):
        cur = rule90_step(cur)
        if t in (1, 2, 7, 16, 31, 64):
            y_nav, _ = rule90_navigate(x0, t)
            assert np.array_equal(cur, y_nav)

    # Horizon t = 10^18 on 10,007 cells: semigroup f^(a+b) == f^b(f^a) + Lucas oracle
    x_big = rng.integers(0, 2, 10_007, dtype=np.uint8)
    y_t, rec = rule90_navigate(x_big, 10**18)
    a, b = 7 * 10**17 + 12345, 3 * 10**17 - 12345
    ya, _ = rule90_navigate(x_big, a)
    yab, _ = rule90_navigate(ya, b)
    assert np.array_equal(y_t, yab)
    assert rec.popcount == (10**18).bit_count()
    for cell_i in (0, 5003, 10_006):
        bit, _ = rule90_lucas_oracle_cell(x_big, 10**18, cell_i)
        assert bit == int(y_t[cell_i])

    # Tier B: Non-linear branching/squaring VM Rho-Orbit Atlas (16-bit = 65,536 states)
    f_map, obs_mod = build_ckn_nonlinear_vm_map(reg_bits=6)
    atlas = RhoOrbitAtlas.build(f_map, observer_mask=obs_mod - 1)
    assert atlas.n_states == 65_536 and atlas.n_cycles >= 1

    # Verify vectorized post-tail jump matches independent repeated-squaring oracle on ALL 65,536 states!
    horizon = max(atlas.max_tail + 17, 1024)
    sq_base = f_map.copy()
    sq_res = np.arange(atlas.n_states, dtype=np.int32)
    rem = horizon
    while rem:
        if rem & 1:
            sq_res = sq_base[sq_res]
        sq_base = sq_base[sq_base]
        rem >>= 1
    assert np.array_equal(atlas.forward_all_post_tail(horizon), sq_res)

    # Verify inverse first_hit AND mathematical "never" proofs against exhaustive direct rollout
    rollout_len = atlas.max_tail + int(atlas.cycle_lens.max()) + 2
    never_seen = 0
    hit_seen = 0
    for s0 in range(0, 2000, 25):
        target = (s0 * 7 + 3) & (obs_mod - 1)
        ans = atlas.first_hit(s0, target)
        # Direct rollout covering entire orbit (tail + full cycle)
        u = s0
        direct_hit = None
        for t in range(rollout_len):
            if (u & (obs_mod - 1)) == target:
                direct_hit = t
                break
            u = int(f_map[u])
        assert ans == direct_hit
        if ans is None:
            never_seen += 1
        else:
            hit_seen += 1
    assert hit_seen > 0 and never_seen > 0

    # Tier C: Putnam Guard separates compact linear rules (90, 150) from chaotic/universal (30, 110)
    p90 = causality_anf_profile(90, max_t=5)
    p150 = causality_anf_profile(150, max_t=5)
    p30 = causality_anf_profile(30, max_t=5)
    p110 = causality_anf_profile(110, max_t=5)
    assert p90["admitted_for_sparse_kernel"] and p150["admitted_for_sparse_kernel"]
    assert not p30["admitted_for_sparse_kernel"] and not p110["admitted_for_sparse_kernel"]

    # Tier D: Late-Binding Associative Causal Stream Monoid
    mon = CausalStreamMonoid("abracadabra", "abcdr")
    codes = rng.integers(0, 5, 1 << 14)
    for pos in rng.integers(0, (1 << 14) - 11, 120):
        codes[pos : pos + 11] = mon.encode_text("abracadabra")
    for pos in np.arange(512, 1 << 14, 512)[:24] - 5:
        codes[pos : pos + 11] = mon.encode_text("abracadabra")
    segs = mon.summarize_segments(codes, 32)
    shuffled = [segs[int(i)] for i in rng.permutation(32)]
    composed = mon.compose_by_causal_index(shuffled)
    arrival_wrong = mon.compose_in_arrival_order(shuffled)
    for q_start in (0, 4, 7, 10):
        assert int(composed.match_count[q_start]) == mon.sequential_count(codes, initial_state=q_start)
    assert int(arrival_wrong.match_count[0]) != int(composed.match_count[0])


def test_symplectic_tcn002_theta_cayley_tcn001_and_hankel_pbg005() -> None:
    # 1. TCN-002 exact SL(2, F_p) navigation vs direct complex-FFT reference + inverse BSGS + Tonelli-Shanks
    g = SymplecticTransferGround(101, (3, 7, 11))
    ray_19, mat_19, _ = g.navigate(19, source=4)
    vec_19 = direct_quadratic_transfer(101, (3, 7, 11), 19, source=4)
    assert abs(ray_fidelity(ray_19, vec_19) - 1.0) < 1e-12
    assert ray_19.kind == "flat"
    # Verify Tonelli-Shanks phase-goal roots solve a*x^2 + b*x == h (mod p)
    sample_x = 17
    h_res = ray_19.relative_phase_residue(sample_x, 0)
    assert h_res is not None and sample_x in ray_19.goal_coordinates(h_res)

    # Arbitrary remote jump + earliest-time inverse + deterministic receipt verification
    _, mat_big, prods = g.navigate(10**18 + 13, source=4)
    assert prods <= 140
    inv = g.find_operator_coordinate(mat_big)
    assert inv is not None and inv < g.operator_period_bound()
    assert g.advance_matrix(inv)[0] == mat_big
    rec = g.receipt(10**18 + 13, source=4)
    assert verify_symplectic_receipt(rec)
    tampered = dict(rec, steps_decimal="999")
    assert not verify_symplectic_receipt(tampered)

    # 2. TCN-001 Theta-Cayley partial-observation discovery + permutation-null refusal on noise & constant
    p = 67
    rng = np.random.default_rng(77)
    perm = rng.permutation(p)
    tr_x, va_x = perm[:34], perm[34:46]
    a0, b0, c0 = 13, 23, 9
    tr_y = np.exp(2j * np.pi * ((a0 * tr_x * tr_x + b0 * tr_x + c0) % p) / p) * np.exp(1j * rng.normal(0, 0.08, len(tr_x)))
    va_y = np.exp(2j * np.pi * ((a0 * va_x * va_x + b0 * va_x + c0) % p) / p)
    tc = admit_theta_cayley(p, tr_x, tr_y, va_x, va_y, null_trials=29, seed=101)
    assert tc.decision == "qualified" and (tc.a, tc.b) == (a0, b0)
    z_jump, _ = tc.navigate_cayley(0, 17, allow_unwitnessed=True)
    z_exp = np.exp(2j * np.pi * ((a0 * 17 * 17 + b0 * 17 + tc.c) % p) / p)
    assert abs(z_jump - z_exp) < 1e-11

    # Negative controls: pure random noise AND constant phasor MUST be refused!
    tc_noise = admit_theta_cayley(
        p,
        tr_x,
        np.exp(1j * rng.uniform(0, 2 * np.pi, len(tr_x))),
        va_x,
        np.exp(1j * rng.uniform(0, 2 * np.pi, len(va_x))),
        null_trials=29,
        seed=102,
    )
    tc_const = admit_theta_cayley(
        p, tr_x, np.ones(len(tr_x), dtype=np.complex128), va_x, np.ones(len(va_x), dtype=np.complex128), null_trials=29, seed=103
    )
    assert tc_noise.decision == "refused" and tc_const.decision == "refused"
    with pytest.raises(SymplecticGroundError):
        tc_noise.navigate_cayley(0, 5)

    # 3. PBG-005 Exact Rational Hankel Predictive Law
    alpha_s = (Q(1, 2), Q(1, 2))
    a_mats = {
        "0": ((Q(1, 3), Q(2, 3)), (Q(1, 4), Q(3, 4))),
        "1": ((Q(3, 5), Q(2, 5)), (Q(1, 5), Q(4, 5))),
    }
    beta_s = (Q(1, 1), Q(2, 1))

    def _probe(word: str) -> Q:
        v = alpha_s
        for sym in word:
            m = a_mats[sym]
            v = (v[0] * m[0][0] + v[1] * m[1][0], v[0] * m[0][1] + v[1] * m[1][1])
        return v[0] * beta_s[0] + v[1] * beta_s[1]

    law = learn_hankel_predictive_law(("0", "1"), _probe, max_depth=2)
    assert law.rank == 2
    assert law.certify_commutation_against_linear_source(alpha_s, a_mats, beta_s)["certified"]
    assert law.verify_on_words(_probe, ["", "0", "1", "0101", "11001011"]) == []


def test_shape010_fsm_to_relu_morphisms_and_bf16_http_range_memory() -> None:
    rng = np.random.default_rng(42)

    # 1. SHAPE-010 Monotone 3D Simplex Expansion (parent immutable, coplanar expansion refused, 4D off-simplex refused)
    x0, x1, x2, x3, x4 = [rng.standard_normal(64) for _ in range(5)]
    plane = Shape009PlaneLaw.fit_exact(x0, x1, x2)
    with pytest.raises(ShapeExtrapolationRefused):
        plane.evaluate_candidate(x3)
    with pytest.raises(IntelligenceError):
        Shape010SimplexLaw.expand_from_plane(plane, x0 + 0.3 * (x1 - x0) + 0.4 * (x2 - x0))
    simplex = Shape010SimplexLaw.expand_from_plane(plane, x3)
    assert simplex.gram_max_diff < 1e-12
    mix = x0 + 0.2 * (x1 - x0) + 0.3 * (x2 - x0) + 0.4 * (x3 - x0)
    res = simplex.evaluate_candidate(mix)
    assert abs(res["energy"] - float(np.dot(mix, mix) / 64.0)) < 1e-12
    with pytest.raises(ShapeExtrapolationRefused):
        simplex.evaluate_candidate(x4)

    # 2. Zero-Training FSM-to-ReLU Synthesis + Bit-Exact Dyadic Net2Wider + Identity Depth
    m_raw = MooreMachine(
        states=("s0", "s1", "s2", "s3"),
        actions=("a0", "a1"),
        transitions=((1, 2), (3, 0), (1, 2), (3, 0)),
        observations=("even", "odd", "even", "odd"),
    )
    q = minimize_moore_quotient(m_raw)
    assert len(q.quotient.states) == 2
    net = compile_fsm_to_neural(q.quotient)
    for s in range(net.n_states):
        for a in range(net.n_actions):
            ns, obs = eval_fsm_neural(net, s, a)
            exp_s = q.quotient.transitions[s][a]
            assert (ns, obs) == (exp_s, q.quotient.observations[exp_s])
    nw1, nb1, nw2, nb2 = widen_block_dyadic(net.w1, net.b1, net.w2, net.b2, 0)
    xv = rng.standard_normal((12, net.n_states + net.n_actions)).astype(np.float32)
    assert np.array_equal(
        np.maximum(0.0, xv @ net.w1.T + net.b1) @ net.w2.T + net.b2,
        np.maximum(0.0, xv @ nw1.T + nb1) @ nw2.T + nb2,
    )
    iw1, ib1, iw2, ib2 = insert_identity_depth(12)
    x12 = rng.standard_normal((6, 12)).astype(np.float32)
    assert np.array_equal(np.maximum(0.0, x12 @ iw1.T + ib1) @ iw2.T + ib2, x12)

    # 3. SHAPE-005 BF16 Safetensors + HttpSafetensorsRangeMemory + Offline `inspect_hf_layer0_live`
    hidden, inter = 64, 128
    tensors = {
        "model.layers.0.input_layernorm.weight": rng.standard_normal(hidden).astype(np.float32) * 0.2 + 1.0,
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.05,
        "model.layers.0.self_attn.k_proj.weight": rng.standard_normal((hidden // 2, hidden)).astype(np.float32) * 0.05,
        "model.layers.0.self_attn.v_proj.weight": rng.standard_normal((hidden // 2, hidden)).astype(np.float32) * 0.05,
        "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.05,
        "model.layers.0.post_attention_layernorm.weight": rng.standard_normal(hidden).astype(np.float32) * 0.2 + 1.0,
        "model.layers.0.mlp.gate_proj.weight": rng.standard_normal((inter, hidden)).astype(np.float32) * 0.05,
        "model.layers.0.mlp.up_proj.weight": rng.standard_normal((inter, hidden)).astype(np.float32) * 0.05,
        "model.layers.0.mlp.down_proj.weight": rng.standard_normal((hidden, inter)).astype(np.float32) * 0.05,
        "model.layers.99.unused_giant_tensor": rng.standard_normal((256, 256)).astype(np.float32),
    }
    blob = _pack_bf16_safetensors(tensors)
    # Verify BF16 decoding works in local SafetensorsRangeReader too
    local_r = SafetensorsRangeReader(blob)
    assert local_r.read_tensor("model.layers.0.input_layernorm.weight").dtype == np.float32

    # Unapproved remote host MUST be refused by HttpSafetensorsRangeMemory!
    with pytest.raises(IntelligenceError):
        HttpSafetensorsRangeMemory("http://evil.example.com/model.safetensors")

    def _mock_range_fetcher(lo: int, hi: int) -> tuple[bytes, int | None]:
        return blob[lo:hi], len(blob)

    mem = HttpSafetensorsRangeMemory(
        "https://huggingface.co/offline/mock-smol/resolve/main/model.safetensors",
        range_fetcher=_mock_range_fetcher,
    )
    report = inspect_hf_layer0_live("offline/mock-smol", seq_len=6, range_memory=mem)
    assert report["status"] == "PASS"
    assert report["cas_zero_network_reuse"] is True
    assert report["cpu_rms_max_diff_vs_f64"] <= 1e-6
    assert report["shape009_off_plane_refused"] is True
    assert report["shape010_gram_max_diff"] < 1e-11
    # Unused giant tensor was NEVER fetched!
    assert report["range_memory_stats"]["transfer_fraction"] < 0.50


def test_multistream_cuda_pool_and_expanded_cli_workbench() -> None:
    # Verify native vl-core is now loaded on BOTH Windows AND WSL2 Linux!
    assert BRIDGE.is_native_loaded is True

    if CUDA_BRIDGE.available:
        assert CUDA_BRIDGE.device_info.get("stream_pool_size") == 4
        rng = np.random.default_rng(19)
        pairs = [
            (rng.standard_normal((96, 96)).astype(np.float32), rng.standard_normal((96, 96)).astype(np.float32))
            for _ in range(12)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            outs = list(ex.map(lambda ab: CUDA_BRIDGE.tiled_matmul_f32(ab[0], ab[1]), pairs))
        for (a, b), got in zip(pairs, outs):
            ref = a.astype(np.float64) @ b.astype(np.float64)
            assert float(np.max(np.abs(got.astype(np.float64) - ref))) <= 1e-4

    # Exercise expanded CLI workbench subcommands end-to-end
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{os.pathsep}{WORKSPACE_ROOT}"
    for cli_args in (
        ["navigate-ca", "--cells", "4099", "--steps", "1000000"],
        ["rho-atlas", "--bits", "5"],
        ["symplectic", "--p", "101", "--pattern", "3,7", "--steps", "1000000007"],
        ["discover", "--seq", "1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5", "--jump", "1000007"],
        ["compile-fsm"],
    ):
        proc = subprocess.run(
            [sys.executable, "-W", "error::RuntimeWarning", "-W", "error::SyntaxWarning", "-m", "vl", *cli_args],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        payload = json.loads(proc.stdout)
        assert payload["status"] == "PASS", f"CLI {cli_args} failed: {payload}"
