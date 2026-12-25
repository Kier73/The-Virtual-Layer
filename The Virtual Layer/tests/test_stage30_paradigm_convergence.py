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

    # Adversarial check: a halting Antihydra initial condition `(a0=9, b0=0)` MUST be detected cleanly!
    accel = TwoAdicAntihydraAccelerator(k=8)
    halt_res = accel.advance(9, 0, 100)
    assert halt_res["halted"] is True
    assert halt_res["halt_step"] == 1
    assert halt_res["final_b"] == -1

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
