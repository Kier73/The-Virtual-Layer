"""Stage 29 — Cross-Ecosystem Convergence & Frontier Breakthrough Test Suite
(`tests/test_stage29_frontier_convergence.py`).

Tests:
1. EIX-29 5-repo convergence: FileVisor CAS -> TEMP 16-bit TBOOL2 ANF active synthesis ->
   Intelligent-Emulation safe Genome -> The-Virtual-Layer Koopman VLKC 3-way Python/Rust/WASM
   parity at N=10^12 + dual zero-import audits -> FileVisor + E-CPU durable CAS writeback.
2. F11: Exact GF(2) Algebraic Immunity (F1c 12b cubic NFSR AI=3, 16b deg-4 filter AI=2) and
   128-bit / 1,024-bit Berlekamp–Massey -> VLKC 3-way parity jump at N=10^12.
3. F12: Exact Cyclotomic QPG-6 stabilizer-rank decomposition (64/64 exact identity, dense
   cross-check with exact Q(sqrt(2)) unitarity = 1, and 16q / 50q / 100q connected brickwork).
4. F13: Provably sound Ramsey R(3,5)=14, R(4,4)=18, and Schur S(4)=44 both-sides proofs.
5. F15: Exact-Q 10,000-agent 15,000-edge (beta_1=5,001) SpanningForestSheaf H^1 cohomology,
   twisted non-flat holonomy cross-check against dense CellularSheaf, Fredholm witnesses, and
   O(1) live chord updates.
"""

from __future__ import annotations

import cmath
import math
import random
from fractions import Fraction

import numpy as np
import pytest
from vl.gf2_cryptanalysis import berlekamp_massey_gf2, compute_algebraic_immunity
from vl.sheaf import CellularSheaf, SpanningForestSheaf

from adapters.algosolve_bridge.bqp_obstruction import QSqrt2
from adapters.algosolve_bridge.stabilizer_rank import (
    CHStabilizerState,
    compile_clifford_t_stabilizer_rank,
    verify_qpg6_magic_identity,
)
from adapters.ecosystem_bridge.stage29_frontier_convergence import (
    run_eix29_five_repo_convergence,
    run_f11_gf2_cryptanalysis,
    run_f12_stabilizer_rank_quantum,
    run_f13_ramsey_schur_symbreak,
    run_f15_10k_agent_sheaf_cohomology,
)


def test_eix29_five_repo_convergence_end_to_end():
    res = run_eix29_five_repo_convergence(include_wasm=True)
    t16 = res["tbool2_16bit"]
    assert t16["dimension"] == 16
    assert t16["source_bytes"] == 131_084
    assert t16["transfer_compression_ratio"] > 250.0
    assert t16["degree_escalation"] == [
        "refuted_by_heldout_counterexample",
        "identified_and_heldout_passed",
    ]
    assert t16["accepted_degree"] == 2
    assert t16["heldout_passed"] is True
    assert t16["ie_genome_verified_states"] == 256

    t10 = res["tbool2_10bit_to_vlkc_trillion"]
    assert t10["genome_step20_parity"] is True
    assert t10["trillion_step_bit_identical"] is True
    assert t10["interpreters_verified"] == ["python", "rust", "wasm"]

    wb = res["durable_cas_writeback"]
    assert wb["idempotent_replay_exact"] is True
    assert len(wb["new_revision"]) == 64


def test_f11_algebraic_immunity_and_1024bit_bm_vlkc():
    res = run_f11_gf2_cryptanalysis(include_wasm=True)
    assert res["f1c_12bit_cubic_nfsr"]["algebraic_immunity"] == 3
    assert res["f1c_12bit_cubic_nfsr"]["verified_exact"] is True
    assert res["f11b_16bit_deg4_filter"]["algebraic_immunity"] == 2
    assert res["f11b_16bit_deg4_filter"]["verified_exact"] is True
    bm = res["f11c_1024bit_bm_to_vlkc"]
    assert bm["linear_complexity"] == 1024
    assert bm["connection_poly_taps"] == [1, 6, 19, 1024]
    assert bm["unseen_bit_2100_match"] is True
    assert bm["trillion_step_bit_identical"] is True
    assert bm["interpreters_verified"] == ["python", "rust", "wasm"]


def test_f11_berlekamp_massey_edge_cases():
    empty = berlekamp_massey_gf2([])
    assert empty.linear_complexity == 0 and empty.recurrence_verified_exact
    zeros = berlekamp_massey_gf2([0] * 32)
    assert zeros.linear_complexity == 0 and zeros.recurrence_verified_exact
    alt = berlekamp_massey_gf2([1, 0, 1, 0, 1, 0, 1, 0])
    assert alt.linear_complexity == 2 and alt.connection_poly_taps == (2,)
    assert alt.recurrence_verified_exact


def test_f12_qpg6_stabilizer_rank_dense_parity_and_100q_brickwork():
    assert verify_qpg6_magic_identity() is True

    # Independent dense statevector check on random 6q / 7T circuit (full complex amplitude + exact unitarity)
    n_q = 6
    rng = random.Random(2901)
    gates = [("H", (q,)) for q in range(n_q)]
    for layer in range(4):
        for q in range(layer % 2, n_q - 1, 2):
            gates.append((rng.choice(["CX", "CZ"]), (q, q + 1)))
        for q in range(n_q):
            gates.append((rng.choice(["H", "S", "SDG", "X", "Y", "Z"]), (q,)))
    for q in range(6):
        gates.append(("T" if q % 2 == 0 else "TDG", (q,)))
    gates.append(("T", (2,)))
    gates.append(("CX", (0, 5)))
    for q in range(n_q):
        gates.append(("H", (q,)))

    # Dense exact reference
    state = np.zeros(1 << n_q, dtype=complex)
    state[0] = 1.0
    s2 = 1.0 / math.sqrt(2.0)
    w = cmath.exp(1j * math.pi / 4.0)
    for g, qs in gates:
        gu = g.upper()
        if gu in ("H", "S", "SDG", "Z", "X", "Y", "T", "TDG"):
            q = qs[0]
            step = 1 << q
            for base in range(0, 1 << n_q, step << 1):
                for off in range(step):
                    i0, i1 = base + off, base + off + step
                    a, b = state[i0], state[i1]
                    if gu == "H":
                        state[i0], state[i1] = (a + b) * s2, (a - b) * s2
                    elif gu == "S":
                        state[i1] = b * 1j
                    elif gu == "SDG":
                        state[i1] = b * (-1j)
                    elif gu == "Z":
                        state[i1] = -b
                    elif gu == "X":
                        state[i0], state[i1] = b, a
                    elif gu == "Y":
                        state[i0], state[i1] = -1j * b, 1j * a
                    elif gu == "T":
                        state[i1] = b * w
                    elif gu == "TDG":
                        state[i1] = b * w.conjugate()
        elif gu == "CX":
            mc, mt = 1 << qs[0], 1 << qs[1]
            for idx in range(1 << n_q):
                if (idx & mc) and not (idx & mt):
                    j = idx | mt
                    state[idx], state[j] = state[j], state[idx]
        elif gu == "CZ":
            ma, mb = 1 << qs[0], 1 << qs[1]
            for idx in range(1 << n_q):
                if (idx & ma) and (idx & mb):
                    state[idx] = -state[idx]

    decomp = compile_clifford_t_stabilizer_rank(n_q, gates)
    assert decomp.n_branches == 12  # 6 (first 6 T) * 2 (7th T) vs 128 naive
    total_prob = QSqrt2.from_val(0)
    for x in range(1 << n_q):
        amp = decomp.amplitude(x)
        assert abs(amp.to_complex() - state[x]) < 1e-11
        total_prob = total_prob + amp.norm_squared_qsqrt2()
    assert total_prob == QSqrt2.from_val(1)

    # 16q, 50q, and 100q single-connected brickwork benchmark
    f12 = run_f12_stabilizer_rank_quantum()
    assert f12["qpg6_64state_exact_identity"] is True
    b100 = f12["benchmarks"]["connected_100q_18t"]
    assert b100["n_qubits"] == 100
    assert b100["t_count"] == 18
    assert b100["stabilizer_branches"] == 216
    assert b100["branch_compression_ratio"] > 1200.0


def test_f13_ramsey_and_schur_both_sides_verified():
    res = run_f13_ramsey_schur_symbreak(include_r36=False)
    assert res["r35_k13_sat"]["status"] == "SAT" and res["r35_k13_sat"]["raw_verified"] is True
    assert res["r35_k14_unsat"]["status"] == "UNSAT"
    assert res["r44_k17_sat"]["status"] == "SAT" and res["r44_k17_sat"]["raw_verified"] is True
    assert res["r44_k18_unsat"]["status"] == "UNSAT"
    assert res["s4_n44_sat"]["status"] == "SAT" and res["s4_n44_sat"]["raw_verified"] is True
    assert res["s4_n45_unsat"]["status"] == "UNSAT"


def test_f15_10k_agent_sheaf_and_twisted_holonomy_parity():
    # Twisted non-flat Q-sheaf and F_257-sheaf cross-check against dense CellularSheaf
    verts = [f"v{i}" for i in range(6)]
    edges = [
        ("e0", "v0", "v1", 2, 3),
        ("e1", "v1", "v2", 5, 7),
        ("e2", "v2", "v3", 1, 2),
        ("e3", "v3", "v4", 3, 1),
        ("e4", "v4", "v5", 4, 5),
        ("c0", "v5", "v0", 7, 11),
        ("c1", "v0", "v3", 3, 5),
    ]
    for mod in (None, 257):
        x_true = {f"v{i}": Fraction(i + 2, 1 if mod else 3) for i in range(6)}
        disc = {eid: Fraction(rv) * x_true[v] - Fraction(ru) * x_true[u] for eid, u, v, ru, rv in edges}
        sf = SpanningForestSheaf(verts, edges, modulus=mod)
        cs = CellularSheaf.scalar_graph(verts, edges, modulus=mod)
        r_sf = sf.resolve(disc)
        r_cs = cs.resolve(disc)
        assert r_sf.consistent and r_cs.consistent
        disc_bad = dict(disc)
        disc_bad["c1"] += Fraction(1, 1 if mod else 7)
        r_sf_bad = sf.resolve(disc_bad)
        r_cs_bad = cs.resolve(disc_bad)
        assert (not r_sf_bad.consistent) and (not r_cs_bad.consistent)
        assert r_sf_bad.fredholm_verified is True

    # Full 10,000-agent 15,000-edge exact-Q benchmark
    f15 = run_f15_10k_agent_sheaf_cohomology()
    assert f15["n_vertices"] == 10_000
    assert f15["n_edges"] == 15_000
    assert f15["betti_1"] == 5_001
    assert f15["clean_consistent"] is True
    assert f15["byzantine_detected"] is True
    assert f15["byzantine_exact_chords_isolated"] is True
    assert f15["fredholm_witness_verified"] is True


def test_stage29_adversarial_edge_case_regressions():
    # 1. F11: constant functions have exact Algebraic Immunity AI = 0 (not 1!)
    ai0 = compute_algebraic_immunity(4, lambda _x: 0)
    ai1 = compute_algebraic_immunity(4, lambda _x: 1)
    ai0_cap0 = compute_algebraic_immunity(4, lambda _x: 0, max_degree=0)
    assert ai0.algebraic_immunity == 0 and ai0.witness_annihilator == ((),) and ai0.verified_exact
    assert ai1.algebraic_immunity == 0 and ai1.witness_annihilator == ((),) and ai1.verified_exact
    assert ai0_cap0.algebraic_immunity == 0 and ai0_cap0.verified_exact

    # 2. F12: out-of-range qubits cannot corrupt magic-state ancillas, negative x_mask cannot hang,
    #         and max_branches overflow fails closed cleanly.
    with pytest.raises(TypeError, match="must be a string"):
        compile_clifford_t_stabilizer_rank(2, [(123, (0,))])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="out-of-range"):
        compile_clifford_t_stabilizer_rank(2, [("T", (0,)), ("H", (2,))])
    with pytest.raises(ValueError, match="expects 1 qubit"):
        compile_clifford_t_stabilizer_rank(2, [("H", (0, 1))])
    with pytest.raises(ValueError, match="x_mask out of"):
        CHStabilizerState(2).amplitude(-1)
    with pytest.raises(ValueError, match="x_mask out of"):
        CHStabilizerState(2).amplitude(4)
    with pytest.raises(RuntimeError, match="branch budget exceeded"):
        compile_clifford_t_stabilizer_rank(4, [("T", (i % 4,)) for i in range(24)], max_branches=1000)

    # 3. F15: SpanningForestSheaf rejects duplicate vertices and handles O(1) twisted multi-chord updates
    with pytest.raises(ValueError, match="unique vertex"):
        SpanningForestSheaf(["A", "A", "B"], [("e0", "A", "B", 1, 1)])

    for mod in (None, 257):
        # Single twisted chord: updating its discrepancy shifts unique root x_A cleanly
        sh1 = SpanningForestSheaf(
            ["A", "B", "C"],
            [("e0", "A", "B", 1, 1), ("e1", "A", "C", 1, 1), ("ch", "B", "C", 1, 2)],
            modulus=mod,
        )
        assert sh1.resolve({"e0": 0, "e1": 0, "ch": 5}).consistent is True
        ok_single, resid_single = sh1.check_chord_update_o1("ch", 7)
        assert ok_single is True and resid_single == 0 and sh1.is_consistent_o1() is True

        # Two twisted chords: shifting both to a new consensus restores exact consistency in O(1)
        sh2 = SpanningForestSheaf(
            ["A", "B", "C"],
            [
                ("e0", "A", "B", 1, 1), ("e1", "A", "C", 1, 1),
                ("ch1", "B", "C", 1, 2), ("ch2", "B", "C", 1, 3),
            ],
            modulus=mod,
        )
        assert sh2.resolve({"e0": 0, "e1": 0, "ch1": 5, "ch2": 10}).consistent is True
        ok_mid, resid_mid = sh2.check_chord_update_o1("ch1", 7)
        assert ok_mid is False and resid_mid != 0 and sh2.is_consistent_o1() is False
        ok_new, resid_new = sh2.check_chord_update_o1("ch2", 14)
        assert ok_new is True and resid_new == 0 and sh2.is_consistent_o1() is True
