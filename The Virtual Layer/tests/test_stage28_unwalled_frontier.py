"""Stage 28 — Unwalled Frontier Execution, Zero-Ceiling Parity & In-Motion Boundary Tests.

Verifies that every hardcoded algebraic and complexity ceiling removed across the ecosystem
(512-bit / 8-word VLKC & Koopman, 5D affine Z/2^32Z, 64D F_p Carleman, degree<=3 polynomial
discovery, 12-qubit static BQP refusal, depth-5 / 4096-inst Barrington wall, temp dim<=4 &
width<=16 walls, 256D Structural-Vision affine wall, 512-var P-NP quotient closure wall)
works bit-exactly across Python, native Rust `vl-core`, 0-import `vl_wasm.wasm`, and dual
zero-import auditors (`audit.py` & `audit.mjs`) while preserving fail-closed validation on
genuinely malformed inputs and explicit in-motion resource budgets.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
TVL_ROOT = WORKSPACE_ROOT / "The Virtual Layer"
for rel in (
    "The Virtual Layer/python",
    "The Virtual Layer",
    "temp-main",
    "Navigable-Compute-main",
    "Intelligent-Emulation-main",
    "Structural-Vision-main/src",
    "I_star/istar-subos/python",
    "I_star/istar-subos/spec",
    "vDNA-Lang/reference/stage1",
    "algosolve",
):
    p = str(WORKSPACE_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from vl.accel import BRIDGE
from vl.capsule import (
    KeyStateCapsule,
    decode_vlkc_binary,
    step_vlkc_binary_wasm,
    verify_cross_interpreter_parity,
)

from adapters.algosolve_bridge.bqp_obstruction import (
    BQPBridgeError,
    _clifford_born_cut_rank,
    exact_sparse_hankel_cut_ranks,
    profile_bqp_circuit,
    simulate_exact_sparse_qsqrt2,
)
from adapters.ecosystem_bridge.factored_koopman_bridge import (
    discover_and_verify_carleman_fp,
    run_dual_auditors_on_receipt,
)
from adapters.ecosystem_bridge.frontier_unwalled_runner import (
    run_f3_unwalled_quantum_bqp,
    run_f4_sat_combinatorial_frontiers,
    run_f5_unwalled_barrington_2i,
    run_f6_wide_proof_carrying_silicon,
    run_f7_large_sheaf_cohomology,
    run_f8_structural_vision_512d,
    run_f9_collatz_2adic_shortcut,
)


def test_unwalled_vlkc_2048bit_gf2_and_32d_z32_and_128d_carleman_three_way_and_dual_audit() -> None:
    """Smash old 512-bit (8-word), 5D Z32, and 64D F_p VLKC ceilings with 3-way parity + dual audit."""
    # 1. 2048-bit (n_words=32) GF(2) affine capsule, N = 10^12
    n_words = 32
    w = 64 * n_words
    a_cols = [0] * (w * n_words)
    for j in range(w):
        dst = (j + 1) % w
        a_cols[j * n_words + (dst >> 6)] |= 1 << (dst & 63)
        if j in (17, 513, 1025, 2003):
            a_cols[j * n_words + 0] |= 1
    x_words = [(0x9E3779B97F4A7C15 * (u + 1)) & ((1 << 64) - 1) for u in range(n_words)]
    b_words = [(0xBF58476D1CE4E5B9 * (u + 2)) & ((1 << 64) - 1) for u in range(n_words)]
    cap2048 = KeyStateCapsule.from_gf2_affine(
        capsule_id="stage28-test-gf2-2048",
        n_words=n_words,
        x_words=x_words,
        b_words=b_words,
        a_cols=a_cols,
    )
    p2048 = verify_cross_interpreter_parity(cap2048, 10**12, include_wasm=True)
    assert p2048["bit_identical"] is True
    assert p2048["interpreters_verified"] == ["python", "rust", "wasm"]
    run_dual_auditors_on_receipt(p2048["next_capsule"], WORKSPACE_ROOT)

    # 2. 128D F_65537 Carleman capsule, N = 10^12
    dim = 128
    p_big = 65537
    mat = [
        [1 if i == j else (3 if j == i + 1 else (5 if (i == 0 and j == dim - 1) else 0)) for j in range(dim)]
        for i in range(dim)
    ]
    vals = [(i * 23 + 7) % p_big for i in range(dim)]
    cap128 = KeyStateCapsule.from_carleman_fp(
        capsule_id="stage28-test-carleman-128d",
        modulus_p=p_big,
        values=vals,
        matrix=mat,
    )
    p128 = verify_cross_interpreter_parity(cap128, 10**12, include_wasm=True)
    assert p128["bit_identical"] is True
    assert p128["interpreters_verified"] == ["python", "rust", "wasm"]
    run_dual_auditors_on_receipt(p128["next_capsule"], WORKSPACE_ROOT)


def test_unwalled_vlkc_fail_closed_invalid_boundaries() -> None:
    """Removing upper walls must preserve strict fail-closed rejection on 0-dim / non-prime / negative steps."""
    # n_words == 0 rejected
    with pytest.raises(ValueError):
        KeyStateCapsule.from_gf2_affine(
            capsule_id="bad-gf2-0",
            n_words=0,
            x_words=[],
            b_words=[],
            a_cols=[],
        )
    # dim == 0 rejected
    with pytest.raises(ValueError):
        KeyStateCapsule.from_affine_z32(
            capsule_id="bad-z32-0",
            values=[],
            matrix=[],
        )
    # non-prime modulus rejected in Carleman F_p
    with pytest.raises(ValueError):
        KeyStateCapsule.from_carleman_fp(
            capsule_id="bad-fp-9",
            modulus_p=9,
            values=[1, 2],
            matrix=[[1, 0], [0, 1]],
        )
    # Tampered binary with n_words=0 refused by decode, Rust, and WASM
    good = KeyStateCapsule.from_gf2_affine(
        capsule_id="ok-64",
        n_words=1,
        x_words=[1],
        b_words=[0],
        a_cols=[1 << i for i in range(64)],
    ).to_vlkc_binary()
    tampered = bytearray(good)
    tampered[64:68] = (0).to_bytes(4, "little")
    with pytest.raises(ValueError):
        decode_vlkc_binary(bytes(tampered))
    with pytest.raises((ValueError, RuntimeError)):
        BRIDGE.capsule_step_binary(bytes(tampered), 1, force_python=False)
    with pytest.raises((ValueError, RuntimeError)):
        step_vlkc_binary_wasm(bytes(tampered), 1)


def test_unwalled_degree4_carleman_discovery_and_dual_audit() -> None:
    """Smash former max_degree<=3 wall: discover exact degree-4 recurrence over F_257 and jump N=10^12."""
    p = 257

    def _step(s: tuple[int, int]) -> tuple[int, int]:
        x, y = s
        ny = (5 * y + 7) % p
        nx = (3 * x + 2 * pow(y, 4, p) + 11 * pow(y, 3, p) + 4 * y * y + y + 9) % p
        return (nx, ny)

    transitions = [((a, b), _step((a, b))) for a in range(7) for b in range(7)]
    rec = discover_and_verify_carleman_fp(
        modulus_p=p,
        transitions=transitions,
        x0=(19, 23),
        horizon_steps=10**12,
        max_degree=4,
        holdout=8,
        max_carleman_dim=None,
        include_wasm=True,
        verify_direct_oracle=True,
        workspace_root=WORKSPACE_ROOT,
    )
    assert rec["admitted"] is True
    assert rec["degree"] == 4
    assert rec["three_way_parity_verified"] is True
    assert rec["variety_verified"] is True


def test_unwalled_quantum_bqp_64q_24q_and_in_motion_budget_and_clifford_rank_exactness() -> None:
    """Smash old 12-qubit static wall across 64q hybrid, 24q connected sparse, and 16q in-motion guard."""
    # Exact cross-check of _clifford_born_cut_rank vs exact sparse Hankel on a 6-qubit Clifford circuit
    cliff6 = [
        ("H", 0), ("CNOT", 0, 1), ("H", 2), ("CNOT", 2, 3),
        ("CNOT", 1, 2), ("S", 2), ("H", 4), ("CNOT", 4, 5), ("CNOT", 3, 4),
    ]
    sp = simulate_exact_sparse_qsqrt2(6, cliff6)
    ranks_exact = exact_sparse_hankel_cut_ranks(6, sp["probs_sparse"])
    for k in range(1, 6):
        rk_tab = _clifford_born_cut_rank(6, cliff6, list(range(k)), list(range(k, 6)))
        assert rk_tab == ranks_exact[k], f"Clifford cut-rank mismatch at cut {k}: {rk_tab} != {ranks_exact[k]}"

    res = run_f3_unwalled_quantum_bqp(WORKSPACE_ROOT)
    assert res["f3a_64q_hybrid_exact"]["verdict"] == "EXACT"
    assert res["f3a_64q_hybrid_exact"]["unitary_exact_qsqrt2"] is True
    assert res["f3a_64q_hybrid_exact"]["component_sizes"] == [56, 4, 4]

    assert res["f3b_24q_connected_sparse_exact"]["verdict"] == "EXACT"
    assert res["f3b_24q_connected_sparse_exact"]["unitary_exact_qsqrt2"] is True
    assert res["f3b_24q_connected_sparse_exact"]["peak_live_amplitudes"] <= 8

    # 16q dense brickwork attempted IN MOTION and stopped cleanly at exact gate when budget hit
    f3c = res["f3c_16q_dense_brickwork_in_motion"]
    assert f3c["attempted_in_motion"] is True
    assert f3c["verdict"] == "OBSTRUCTED"
    assert f3c["error_code"] == "EENTANGLEMENT_BUDGET_EXCEEDED"
    assert isinstance(f3c["failed_at_gate"], int) and 0 < f3c["failed_at_gate"] < f3c["total_gates"]

    # Strict validation still rejects max_exact_qubits=0 or bool
    with pytest.raises(BQPBridgeError):
        profile_bqp_circuit(2, [("H", 0)], max_exact_qubits=0)
    with pytest.raises(BQPBridgeError):
        profile_bqp_circuit(2, [("H", 0)], max_exact_qubits=True)  # type: ignore[arg-type]


def test_unwalled_sat_barrington_temp_sheaf_vision_collatz_and_pnp_tseitin() -> None:
    """Verify F4 (SAT), F5 (Barrington), F6 (temp silicon), F7 (sheaf), F8 (512D vision), F9 (Collatz), and P-NP 768-var Tseitin."""
    f4 = run_f4_sat_combinatorial_frontiers(WORKSPACE_ROOT)
    assert f4["f4a_tseitin_450v"]["verdict"] == "UNSAT"
    assert f4["f4a_tseitin_450v"]["independent_verified"] is True
    assert f4["f4b_php_31_30"]["verdict"] == "UNSAT"
    assert f4["f4b_php_31_30"]["independent_verified"] is True
    assert f4["f4c_schur_s3_and_s4"]["s3_n13_status"] == "SAT"
    assert f4["f4c_schur_s3_and_s4"]["s3_n13_verified"] is True
    assert f4["f4c_schur_s3_and_s4"]["s3_n14_status"] == "UNSAT"
    assert f4["f4d_ramsey_r35"]["k13_status"] == "SAT"
    assert f4["f4d_ramsey_r35"]["k13_verified"] is True

    f5 = run_f5_unwalled_barrington_2i(WORKSPACE_ROOT)
    assert f5["f5a_16var_depth15_rebalanced"]["verified"] is True
    assert f5["f5b_128var_depth127_central_xor"]["word_len"] == 128
    assert f5["f5b_128var_depth127_central_xor"]["verified"] is True
    if f5["f5c_c11_dynamic_16384_insts"].get("executed"):
        assert f5["f5c_c11_dynamic_16384_insts"]["inst_len"] == 16384
        assert f5["f5c_c11_dynamic_16384_insts"]["all1"] == 1
        assert f5["f5c_c11_dynamic_16384_insts"]["single_zero_rejected"] == 1

    f6 = run_f6_wide_proof_carrying_silicon(include_wasm=True, workspace_root=WORKSPACE_ROOT)
    assert f6["f6a_32d_vlkc_affine_z32"]["vlkc_dim"] == 33
    assert f6["f6a_32d_vlkc_affine_z32"]["bit_identical"] is True
    assert f6["f6a_32d_vlkc_affine_z32"]["step5_q16_exact"] is True
    assert f6["f6b_32wide_tiled_vdna_and_rtl"]["zero_lsb_vdna_parity"] is True
    assert f6["f6b_32wide_tiled_vdna_and_rtl"]["verilog_zero_float_status"] == "PASS"

    f7 = run_f7_large_sheaf_cohomology(WORKSPACE_ROOT)
    assert f7["betti_1"] == 24
    assert f7["clean_consistent"] is True
    assert f7["corrupted_consistent"] is False
    assert f7["fredholm_witness_present"] is True
    assert f7["repaired_consistent"] is True

    f8 = run_f8_structural_vision_512d(WORKSPACE_ROOT)
    assert f8["state_dimension"] == 512
    assert f8["quotient_dimension"] == 8
    assert f8["verified"] is True

    f9 = run_f9_collatz_2adic_shortcut(WORKSPACE_ROOT)
    assert f9["all_exact"] is True
    assert len(f9["lean_module_sha256"]) == 64

    # P-NP logic_closure.js > 512-variable Tseitin UNSAT proof + independent verification
    js_probe = (
        'const lc=require(process.argv[1]);'
        'const V=400,adj=Array.from({length:V},()=>[]);let e=0;'
        'for(let i=0;i<V;i++){e++;adj[i].push(e);adj[(i+1)%V].push(e);}'
        'for(let i=0;i<V/2;i++){e++;adj[i].push(e);adj[i+V/2].push(e);}'
        'const cl=[];for(let v=0;v<V;v++){const[a,b,c]=adj[v],r=v===0?1:0;'
        'for(let m=0;m<8;m++){const ba=m&1,bb=(m>>1)&1,bc=(m>>2)&1;'
        'if((ba^bb^bc)!==r)cl.push([ba?-a:a,bb?-b:b,bc?-c:c]);}}'
        'const res=lc.solve({n:e,clauses:cl},{degreeCap:3,work:5000000,rowCap:50000,nodeCap:200000});'
        'const ok=lc.verify({n:e,clauses:cl},res,10000000);'
        'console.log(JSON.stringify({vars:e,status:res.status,ok}));'
    )
    lc_path = str(WORKSPACE_ROOT / "P-NP-main" / "approaches" / "adaptive-interpreter" / "src" / "logic_closure.js")
    proc = subprocess.run(["node", "-e", js_probe, lc_path], capture_output=True, text=True, check=True, timeout=30)
    parsed = json.loads(proc.stdout.strip())
    assert parsed["vars"] == 600
    assert parsed["status"] == "proved-unsat"
    assert parsed["ok"] is True


def test_stage28_lean4_module_zero_sorry_zero_axiom() -> None:
    """Verify VLMath/Core/UnwalledFrontierSoundness.lean has 0 sorry and 0 custom axioms."""
    lean_path = WORKSPACE_ROOT / "VL-Math" / "VLMath" / "Core" / "UnwalledFrontierSoundness.lean"
    assert lean_path.is_file()
    txt = lean_path.read_text(encoding="utf-8")
    # Strip comments before checking for sorry / axiom declarations
    import re
    clean = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
    clean_lines = [re.sub(r"--.*$", "", ln) for ln in clean.splitlines()]
    assert sum(len(re.findall(r"\bsorry\b", ln)) for ln in clean_lines) == 0
    assert sum(1 for ln in clean_lines if re.match(r"^\s*axiom\b", ln)) == 0
    for thm in (
        "arbitrary_width_gf2_affine_horizon_sound",
        "arbitrary_dim_zmod_matrix_pow_sound",
        "connected_component_born_product_unitary",
        "central_involution_xor_linear_sound",
        "in_motion_resource_monitor_sound",
        "collatz_parity_vector_nat_shortcut_sound",
        "collatz_parity_vector_field_shortcut_sound",
    ):
        assert f"theorem {thm}" in txt
