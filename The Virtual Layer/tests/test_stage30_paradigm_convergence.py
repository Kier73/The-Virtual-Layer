"""Stage 30 Paradigm Convergence Test Suite — Zero-Trust 3-Way RUP Certification,
Zero-SGD Handwritten AI -> vDNA / Verilog-2001 RTL Silicon, VL-Math Cross-Check,
and Frontier F14 Busy Beaver 2-Adic Antihydra & Automated Non-Halting Decider."""
from __future__ import annotations

import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
for rel in ("The Virtual Layer/python", "The Virtual Layer", "algosolve", "temp-main"):
    p = str(WORKSPACE_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from vl.busy_beaver_2adic import (
    GeneralizedCollatzMachine,
    PiecewiseAffineRule,
    TwoAdicAntihydraAccelerator,
    prove_non_halting_modular_invariant,
    run_f14_busy_beaver_frontier,
    verify_modular_non_halting_certificate,
)
from vl.rup_proof import (
    encode_clauses_to_stream,
    solve_and_certify_cnf_3way,
    verify_and_trim_rup_rust,
    verify_rup_python,
    verify_rup_wasm,
)

from adapters.ecosystem_bridge.stage30_paradigm_convergence import (
    run_pnp_3way_rup_certification,
    run_procedural_handwritten_ai_multitarget,
)


def test_stage30_pnp_3way_rup_certification_and_tamper_rejection() -> None:
    res = run_pnp_3way_rup_certification(include_wasm=True, include_deep=False)
    assert res["adversarial_tamper_rejected_all_3_substrates"] is True
    th = res["theorems"]
    for sat_key in ("R_3_5_K13_SAT", "R_4_4_K17_SAT", "W_2_3_5_21_SAT", "W_2_4_4_34_SAT", "W_2_3_6_31_SAT"):
        assert th[sat_key]["status"] == "SAT"
        assert th[sat_key]["raw_verified"] is True
    for unsat_key in ("R_3_5_K14_UNSAT", "R_4_4_K18_UNSAT", "W_2_3_5_22_UNSAT", "W_2_4_4_35_UNSAT", "W_2_3_6_32_UNSAT"):
        assert th[unsat_key]["status"] == "UNSAT"
        assert th[unsat_key]["rup_verified_3way"] is True
        assert th[unsat_key]["verifiers_passed"] == ["rust", "python", "wasm0"]
        assert th[unsat_key]["wasm_imports"] == 0
        assert 0 < th[unsat_key]["trimmed_proof_steps"] <= th[unsat_key]["raw_proof_steps"]


def test_stage30_rup_edge_cases_and_fail_closed() -> None:
    # Immediate empty clause in formula -> trivially UNSAT with 1-step empty proof []
    f0 = encode_clauses_to_stream(1, [[]])
    p0 = encode_clauses_to_stream(1, [[]])
    assert verify_and_trim_rup_rust(1, f0, p0)["valid"] is True
    assert verify_rup_python(1, [[]], [[]])["valid"] is True
    assert verify_rup_wasm(1, f0, p0)["valid"] is True

    # Trailing clause after empty clause MUST be rejected by all 3 verifiers!
    f_triv = encode_clauses_to_stream(1, [[1], [-1]])
    p_trail = encode_clauses_to_stream(1, [[], [1]])
    assert verify_and_trim_rup_rust(1, f_triv, p_trail)["valid"] is False
    assert verify_rup_python(1, [[1], [-1]], [[], [1]])["valid"] is False
    assert verify_rup_wasm(1, f_triv, p_trail)["valid"] is False

    # Missing empty clause at end MUST be rejected by all 3 verifiers!
    p_no_empty = encode_clauses_to_stream(1, [[1]])
    assert verify_and_trim_rup_rust(1, f_triv, p_no_empty)["valid"] is False
    assert verify_rup_python(1, [[1], [-1]], [[1]])["valid"] is False
    assert verify_rup_wasm(1, f_triv, p_no_empty)["valid"] is False

    # PHP(5, 4) end-to-end 3-way RUP proof certification
    clauses = []
    for p in range(5):
        clauses.append([p * 4 + h + 1 for h in range(4)])
    for h in range(4):
        for p1 in range(5):
            for p2 in range(p1 + 1, 5):
                clauses.append([-(p1 * 4 + h + 1), -(p2 * 4 + h + 1)])
    php = solve_and_certify_cnf_3way(20, clauses, include_wasm=True)
    assert php["status"] == "UNSAT"
    assert php["rup_verified_3way"] is True
    assert php["wasm_imports"] == 0

    # Level-0 2WL invariant regression: 2-literal proof clause [1, 3] where 1 is ALREADY FALSE
    # at level 0 MUST immediately promote to level-0 unit +3 and cascade BCP to conflict!
    f_l0_unit = [[-1], [-2], [1, 3, 4], [1, 3, -4], [2, -3, 5], [2, -3, -5]]
    p_l0_unit = [[1, 3], []]
    fs_u = encode_clauses_to_stream(5, f_l0_unit)
    ps_u = encode_clauses_to_stream(5, p_l0_unit)
    r_u = verify_and_trim_rup_rust(5, fs_u, ps_u)
    assert r_u["valid"] is True and r_u["core_formula_clauses"] == 6 and r_u["active_proof_steps"] == 2
    assert verify_and_trim_rup_rust(5, fs_u, r_u["trimmed_stream"])["valid"] is True
    assert verify_rup_python(5, f_l0_unit, p_l0_unit)["valid"] is True
    assert verify_rup_wasm(5, fs_u, ps_u)["valid"] is True

    # Level-0 2WL invariant regression: 4-literal proof clause [1, 2, 3, 4] whose first TWO
    # literals are ALREADY FALSE at level 0 MUST watch the two UNDEF literals (3, 4)!
    f_l0_4 = [
        [-1], [-2],
        [1, 2, 3, 4, 5], [1, 2, 3, 4, -5],
        [-3, 4, 6], [-3, 4, -6],
        [-4, 7], [-4, -7],
    ]
    p_l0_4 = [[1, 2, 3, 4], [4], []]
    fs_4 = encode_clauses_to_stream(7, f_l0_4)
    ps_4 = encode_clauses_to_stream(7, p_l0_4)
    r_4 = verify_and_trim_rup_rust(7, fs_4, ps_4)
    assert r_4["valid"] is True
    assert verify_and_trim_rup_rust(7, fs_4, r_4["trimmed_stream"])["valid"] is True
    assert verify_rup_python(7, f_l0_4, p_l0_4)["valid"] is True
    assert verify_rup_wasm(7, fs_4, ps_4)["valid"] is True


def test_stage30_handwritten_ai_vdna_rtl_and_vlmath_crosscheck() -> None:
    res = run_procedural_handwritten_ai_multitarget(run_wsl_verilog=True)
    assert res["v1_state_count"] == 3
    assert res["v2_state_count"] == 4
    assert res["monotone_suffix_retention"] is True
    assert res["vlmath_cross_check"]["agrees_with_active_lstar"] is True
    assert res["vlmath_cross_check"]["vlmath_witness_verified_and_moore_bounded"] is True
    assert res["outcome_sensitive_lts_check"]["refusal_distinction_preserved"] is True
    assert res["vdna_lowering"]["all_transitions_exact"] is True
    assert res["verilog_rtl_lowering"]["zero_float_audit_status"] == "PASS"
    if res["verilog_rtl_lowering"]["wsl_iverilog_simulated"]:
        assert res["verilog_rtl_lowering"]["wsl_iverilog_0_lsb_exact"] is True


def test_stage30_f14_busy_beaver_antihydra_and_deciders() -> None:
    res = run_f14_busy_beaver_frontier(antihydra_steps=25_000, block_k=14)
    assert res["raw_tm_verification"]["correspondence_exact"] is True
    assert res["raw_tm_verification"]["exact_macro_states_verified"] >= 10
    assert res["accelerator"]["parity_map_bijective_on_z2k"] is True
    assert res["accelerator"]["oracle_2048_exact"] is True
    assert res["antihydra_deep_trajectory"]["steps_executed"] == 25_000
    assert res["antihydra_deep_trajectory"]["halted"] is False
    assert res["automated_decider_results"]["even_invariant"]["verdict"] == "PROVED_NON_HALTING"
    assert res["automated_decider_results"]["even_invariant"]["certificate_verified"] is True
    assert res["automated_decider_results"]["triadic_attractor"]["verdict"] == "PROVED_NON_HALTING"
    assert res["automated_decider_results"]["triadic_attractor"]["certificate_verified"] is True
    assert res["automated_decider_results"]["antihydra_open_obstruction"]["verdict"] == "OPEN_MODULAR_OBSTRUCTION"

    # Adversarial check: a halting Antihydra initial condition `(a0=9, b0=0)` AND mid-block halting
    # (`1 < halt_step < k`) plus exact `max_b`/`min_b`/`odd_steps` parity across diverse trajectories!
    accel = TwoAdicAntihydraAccelerator(k=8)
    halt_res = accel.advance(9, 0, 100)
    assert halt_res["halted"] is True
    assert halt_res["halt_step"] == 1
    assert halt_res["final_b"] == -1
    # Mid-block halting: (a0=7, b0=1) -> 7(odd)->10(b=0) -> wait: (a0=15, b0=1) -> 15(odd,b=0)->22? No, 15->22(even)!
    # Binary 111... stays odd: a0=7 (0b111) -> 10(even); a0=15 -> 22(even); a0=3 (0b11) -> 4(even);
    # Test exact oracle parity (including halt_step, min_b, max_b, odd_steps) over 120 diverse starts!
    mid_block_halts_seen = 0
    for a0 in range(1, 31):
        for b0 in range(4):
            assert accel.cross_check_exact_oracle(a0, b0, steps=40) is True
            r = accel.advance(a0, b0, 40)
            if r["halted"] and r["halt_step"] is not None and 1 < r["halt_step"] < 8:
                mid_block_halts_seen += 1
    assert mid_block_halts_seen > 0

    # Unordered GeneralizedCollatzMachine rules MUST canonicalize by residue (not silently mis-dispatch!)
    unordered_even_trap = GeneralizedCollatzMachine(
        name="unordered_even_trap",
        divisor=2,
        rules=(
            PiecewiseAffineRule(residue=1, mul=3, add=-1, delta_b=-1),
            PiecewiseAffineRule(residue=0, mul=4, add=0, delta_b=1),
        ),
        a0=6,
        b0=0,
    )
    assert unordered_even_trap.step(6, 0) == (12, 1, False)
    dec_u = prove_non_halting_modular_invariant(unordered_even_trap)
    assert dec_u["verdict"] == "PROVED_NON_HALTING" and dec_u["certificate_verified"] is True

    # Negative initial counter b0 < 0 must immediately report HALTED at step 0
    neg_b0_m = GeneralizedCollatzMachine(
        name="neg_b0",
        divisor=2,
        rules=(
            PiecewiseAffineRule(residue=0, mul=4, add=0, delta_b=1),
            PiecewiseAffineRule(residue=1, mul=3, add=-1, delta_b=-1),
        ),
        a0=6,
        b0=-1,
    )
    dec_neg = prove_non_halting_modular_invariant(neg_b0_m)
    assert dec_neg["verdict"] == "HALTED" and dec_neg["halt_step"] == 0

    # Adversarial check: forged non-halting modular certificate for Antihydra MUST be rejected!
    anti = GeneralizedCollatzMachine(
        name="forged_check",
        divisor=2,
        rules=(
            PiecewiseAffineRule(residue=0, mul=3, add=0, delta_b=2),
            PiecewiseAffineRule(residue=1, mul=3, add=-1, delta_b=-1),
        ),
        a0=8,
        b0=0,
    )
    assert verify_modular_non_halting_certificate(anti, 2, 0, [0]) is False
    assert verify_modular_non_halting_certificate(anti, 4, 0, [0, 2]) is False
    # Halting machine correctly identified as HALTED by decider
    halting_m = GeneralizedCollatzMachine(
        name="immediate_halt",
        divisor=2,
        rules=(
            PiecewiseAffineRule(residue=0, mul=3, add=0, delta_b=2),
            PiecewiseAffineRule(residue=1, mul=3, add=-1, delta_b=-1),
        ),
        a0=9,
        b0=0,
    )
    assert prove_non_halting_modular_invariant(halting_m)["verdict"] == "HALTED"
