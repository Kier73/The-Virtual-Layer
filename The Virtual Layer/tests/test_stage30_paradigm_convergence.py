"""Stage 30 Paradigm Convergence Test Suite — Zero-Trust 3-Way RUP Certification,
Zero-SGD Handwritten AI -> vDNA / Verilog-2001 RTL Silicon, VL-Math Cross-Check,
and Frontier F14 Busy Beaver 2-Adic Antihydra & Automated Non-Halting Decider."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

TVL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
for rel in ("The Virtual Layer/python", "The Virtual Layer", "algosolve", "temp-main"):
    p = str(WORKSPACE_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from algosolve.combinatorial_symbreak import (
    encode_ramsey_cnf,
    encode_schur_cnf,
    encode_vdw_cnf,
)
from vl.busy_beaver_2adic import (
    GeneralizedCollatzMachine,
    PiecewiseAffineRule,
    TwoAdicAntihydraAccelerator,
    prove_non_halting_modular_invariant,
    run_f14_busy_beaver_frontier,
    verify_modular_non_halting_certificate,
)
from vl.canonical import domain_digest
from vl.lean_witness_bridge import (
    emit_lean_modular_non_halting_module,
    emit_lean_rup_unsat_module,
    emit_lean_tree_rup_unsat_module,
    verify_lean_module_live,
)
from vl.rup_proof import (
    encode_clauses_to_stream,
    solve_and_certify_cnf_3way,
    stream_sha256,
    verify_and_trim_rup_rust,
    verify_rup_python,
    verify_rup_wasm,
)

from adapters.ecosystem_bridge.stage30_paradigm_convergence import (
    HANDWRITTEN_AI_RECEIPT_SCHEMA,
    RUP_CERTIFICATE_SCHEMA,
    build_rup_certificate_receipt,
    run_pnp_3way_rup_certification,
    run_procedural_handwritten_ai_multitarget,
)


def _dual_audit_cli(receipt: dict) -> tuple[dict, dict]:
    with tempfile.TemporaryDirectory(prefix="vl_s30_audit_") as td:
        fp = Path(td) / "receipt.json"
        fp.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
        py = subprocess.run(
            [sys.executable, "-B", str(TVL_ROOT / "verifiers" / "audit.py"), "--bundle", str(fp)],
            capture_output=True,
            text=True,
            check=False,
        )
        js = subprocess.run(
            ["node", str(TVL_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(fp)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert py.returncode == 0, f"audit.py failed: {py.stdout} {py.stderr}"
        assert js.returncode == 0, f"audit.mjs failed: {js.stdout} {js.stderr}"
        py_res = json.loads(py.stdout.strip())
        js_res = json.loads(js.stdout.strip())
        assert py_res == js_res
        return py_res, js_res


def _assert_dual_audit_refuses_raw(raw_json: str, label: str) -> None:
    with tempfile.TemporaryDirectory(prefix="vl_s30_refuse_") as td:
        fp = Path(td) / "forged.json"
        fp.write_text(raw_json, encoding="utf-8")
        py = subprocess.run(
            [sys.executable, "-B", str(TVL_ROOT / "verifiers" / "audit.py"), "--bundle", str(fp)],
            capture_output=True,
            text=True,
            check=False,
        )
        js = subprocess.run(
            ["node", str(TVL_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(fp)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert py.returncode != 0, f"audit.py unexpectedly accepted forged {label}"
        assert js.returncode != 0, f"audit.mjs unexpectedly accepted forged {label}"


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


def test_stage30_dual_zero_import_auditors_rup_and_handwritten_ai_parity() -> None:
    """Verify bit-identical dual CLI audit.py / audit.mjs semantic replay & tamper refusal for Stage 30 schemas."""
    # 1. Live `vl.rup-certificate.v1` INLINE_WITNESS UNSAT (R(3,5) K14) + SAT (K13) + EXTERNAL_DIGEST_3WAY
    nv14, cls14, meta14 = encode_ramsey_cnf(14, 3, 5, stab_levels=3)
    cert14 = solve_and_certify_cnf_3way(
        nv14,
        cls14,
        raw_clause_count=meta14["raw_clause_count"],
        include_wasm=True,
        return_trimmed_clauses=True,
    )
    rec_unsat_inline = build_rup_certificate_receipt("R_3_5_K14_UNSAT", nv14, cls14, cert14, inline_witness=True)
    py_u, js_u = _dual_audit_cli(rec_unsat_inline)
    assert py_u["status"] == "PASS" and py_u["inline_replayed"] is True and py_u == js_u

    rec_unsat_ext = build_rup_certificate_receipt("R_3_5_K14_UNSAT_EXT", nv14, cls14, cert14, inline_witness=False)
    py_e, js_e = _dual_audit_cli(rec_unsat_ext)
    assert py_e["status"] == "PASS" and py_e["inline_replayed"] is False and py_e == js_e

    nv13, cls13, meta13 = encode_ramsey_cnf(13, 3, 5, stab_levels=3)
    cert13 = solve_and_certify_cnf_3way(nv13, cls13, raw_clause_count=meta13["raw_clause_count"], include_wasm=False)
    rec_sat_inline = build_rup_certificate_receipt("R_3_5_K13_SAT", nv13, cls13, cert13, inline_witness=True)
    py_s, js_s = _dual_audit_cli(rec_sat_inline)
    assert py_s["status"] == "PASS" and py_s["inline_replayed"] is True and py_s == js_s

    # Adversarial RUP forgeries WITH recomputed proof_sha256 & receipt_digest MUST be rejected by BOTH!
    u_body = {k: v for k, v in rec_unsat_inline.items() if k != "receipt_digest"}
    bad_proof_flipped = [list(cl) for cl in rec_unsat_inline["inline_witness"]["proof_clauses"]]
    bad_proof_flipped[0] = [-bad_proof_flipped[0][0], *bad_proof_flipped[0][1:]]
    bad_proof_trail = [*rec_unsat_inline["inline_witness"]["proof_clauses"], [1]]
    s_body = {k: v for k, v in rec_sat_inline.items() if k != "receipt_digest"}
    bad_model = list(rec_sat_inline["inline_witness"]["model"])
    # Flip every variable until at least one clause is falsified
    for i in range(len(bad_model)):
        bad_model[i] = 1 - bad_model[i]
        if any(
            not any((lit > 0 and bad_model[lit - 1] == 1) or (lit < 0 and bad_model[-lit - 1] == 0) for lit in cl)
            for cl in cls13
        ):
            break

    for lbl, fb in (
        (
            "rup_flipped_lit",
            {
                **u_body,
                "inline_witness": {**u_body["inline_witness"], "proof_clauses": bad_proof_flipped},
                "proof_sha256": stream_sha256(encode_clauses_to_stream(nv14, bad_proof_flipped)),
            },
        ),
        (
            "rup_trailing_after_empty",
            {
                **u_body,
                "inline_witness": {**u_body["inline_witness"], "proof_clauses": bad_proof_trail},
                "proof_sha256": stream_sha256(encode_clauses_to_stream(nv14, bad_proof_trail)),
                "raw_proof_steps": u_body["raw_proof_steps"] + 1,
                "trimmed_proof_steps": len(bad_proof_trail),
            },
        ),
        (
            "rup_falsified_sat_model",
            {
                **s_body,
                "inline_witness": {**s_body["inline_witness"], "model": bad_model},
                "proof_sha256": hashlib.sha256(bytes(bad_model)).hexdigest(),
            },
        ),
        ("rup_sat_claims_wasm0", {**s_body, "verifiers_passed": ["wasm0"], "wasm_imports": 0}),
        ("rup_wasm_imports_nonzero", {**u_body, "wasm_imports": 1}),
        ("rup_problem_id_nel_u0085", {**u_body, "problem_id": "\u0085"}),
        ("rup_problem_id_bom_ufeff", {**u_body, "problem_id": "\ufeff"}),
        (
            "rup_mismatched_lean_mod_thm",
            {
                **u_body,
                "lean_soundness": {
                    **u_body["lean_soundness"],
                    "module": "VLMath.Core.Stage30ComputationSoundness",
                    "theorem": "VLMath.Stage30WitnessBridge.checkHintedRUP_unsat_sound",
                },
            },
        ),
        (
            "rup_refused_garbage_model",
            {
                **u_body,
                "core_formula_clauses": 0,
                "inline_witness": {**u_body["inline_witness"], "model": "garbage", "proof_clauses": None},
                "status": "REFUSED_INVALID_PROOF",
                "verifiers_passed": [],
            },
        ),
    ):
        forged = {**fb, "receipt_digest": domain_digest(RUP_CERTIFICATE_SCHEMA, fb)}
        _assert_dual_audit_refuses_raw(json.dumps(forged, sort_keys=True), lbl)

    # Sparse max-i32 n_vars (2^31-1) inline replay MUST verify fast in BOTH Python & Node.js (0 OOM/overflow)
    hi_f = [[0x7FFF_FFFF], [-0x7FFF_FFFF]]
    hi_p: list[list[int]] = [[]]
    hi_body = {
        **u_body,
        "core_formula_clauses": 2,
        "formula_sha256": stream_sha256(encode_clauses_to_stream(0x7FFF_FFFF, hi_f)),
        "inline_witness": {"formula_clauses": hi_f, "model": None, "proof_clauses": hi_p},
        "n_clauses": 2,
        "n_vars": 0x7FFF_FFFF,
        "problem_id": "sparse_i32_max_inline",
        "proof_sha256": stream_sha256(encode_clauses_to_stream(0x7FFF_FFFF, hi_p)),
        "raw_proof_steps": 1,
        "trimmed_proof_steps": 1,
    }
    hi_rec = {**hi_body, "receipt_digest": domain_digest(RUP_CERTIFICATE_SCHEMA, hi_body)}
    py_hi, js_hi = _dual_audit_cli(hi_rec)
    assert py_hi["status"] == "PASS" and py_hi == js_hi

    # Raw float token injection (-0 / 0.0) in canonical-metadata-v1 receipt MUST be refused by BOTH!
    raw_neg0 = json.dumps(rec_unsat_ext, sort_keys=True).replace('"wasm_imports": 0', '"wasm_imports": -0', 1)
    _assert_dual_audit_refuses_raw(raw_neg0, "rup_raw_neg_zero")

    # 2. Live `vl.handwritten-ai.v1` receipt from Active L* -> Q16 -> vDNA + WSL2 Verilog-2001 RTL
    hw_out = run_procedural_handwritten_ai_multitarget(run_wsl_verilog=True)
    hw_rec = hw_out["receipt"]
    assert hw_rec["schema"] == HANDWRITTEN_AI_RECEIPT_SCHEMA
    assert hw_rec["status"] == "VERIFIED_HANDWRITTEN_SILICON_AI"
    py_h, js_h = _dual_audit_cli(hw_rec)
    assert py_h["status"] == "PASS" and py_h["q16_transitions_replayed"] == 12 and py_h == js_h

    # Valid REFUSED_HANDWRITTEN_AI when RTL check fails MUST pass BOTH
    h_body = {k: v for k, v in hw_rec.items() if k != "receipt_digest"}
    hw_ref_body = {
        **h_body,
        "status": "REFUSED_HANDWRITTEN_AI",
        "verilog_rtl": {**h_body["verilog_rtl"], "iverilog_0_lsb_exact": False},
    }
    hw_ref_rec = {**hw_ref_body, "receipt_digest": domain_digest(HANDWRITTEN_AI_RECEIPT_SCHEMA, hw_ref_body)}
    py_hr, js_hr = _dual_audit_cli(hw_ref_rec)
    assert py_hr["status"] == "PASS" and py_hr["verdict"] == "REFUSED_HANDWRITTEN_AI" and py_hr == js_hr

    # Adversarial handwritten AI forgeries WITH recomputed artifact_digest & receipt_digest MUST fail BOTH!
    non_min_aut = {**h_body["automaton"], "distinguishing_suffixes": [[]]}
    non_min_art_dg = domain_digest(
        "tempsynth.handwritten-q16-automaton.v1",
        {
            "automaton": non_min_aut,
            "network_digest": h_body["network_digest"],
            "schema": "tempsynth.handwritten-q16-automaton.v1",
        },
    )
    bad_pref_aut = {**h_body["automaton"], "state_prefixes": [[], [], [], []]}
    bad_pref_art_dg = domain_digest(
        "tempsynth.handwritten-q16-automaton.v1",
        {
            "automaton": bad_pref_aut,
            "network_digest": h_body["network_digest"],
            "schema": "tempsynth.handwritten-q16-automaton.v1",
        },
    )
    fake_net_dg = "0" * 64
    fake_net_art_dg = domain_digest(
        "tempsynth.handwritten-q16-automaton.v1",
        {
            "automaton": h_body["automaton"],
            "network_digest": fake_net_dg,
            "schema": "tempsynth.handwritten-q16-automaton.v1",
        },
    )
    for lbl, fb in (
        ("hw_refused_on_verified", {**h_body, "status": "REFUSED_HANDWRITTEN_AI"}),
        ("hw_forged_network_digest", {**h_body, "network_digest": fake_net_dg, "handwritten_artifact_digest": fake_net_art_dg}),
        ("hw_forged_state_prefixes", {**h_body, "automaton": bad_pref_aut, "handwritten_artifact_digest": bad_pref_art_dg}),
        ("hw_non_minimal_aut", {**h_body, "automaton": non_min_aut, "handwritten_artifact_digest": non_min_art_dg}),
        ("hw_wrong_nnz", {**h_body, "network_nonzero_weights": h_body["network_nonzero_weights"] - 1}),
        (
            "hw_drift_witness_no_sep",
            {
                **h_body,
                "drift_adaptation": {
                    **h_body["drift_adaptation"],
                    "v1_predicted_obs": list(h_body["drift_adaptation"]["v2_actual_obs"]),
                },
            },
        ),
        (
            "hw_drift_replay_lie",
            {**h_body, "drift_adaptation": {**h_body["drift_adaptation"], "v2_actual_obs": [1, 0]}},
        ),
        ("hw_rtl_unverified", {**h_body, "verilog_rtl": {**h_body["verilog_rtl"], "iverilog_0_lsb_exact": False}}),
        ("hw_rtl_module_nel_u0085", {**h_body, "verilog_rtl": {**h_body["verilog_rtl"], "module_name": "\u0085"}}),
    ):
        forged = {**fb, "receipt_digest": domain_digest(HANDWRITTEN_AI_RECEIPT_SCHEMA, fb)}
        _assert_dual_audit_refuses_raw(json.dumps(forged, sort_keys=True), lbl)


def test_stage30_live_witness_to_lean4_kernel_bridge() -> None:
    """Verify live witness -> Lean 4.36.0 kernel proofs (0 sorry, 0 custom axioms) + tamper refusal."""
    # 1. RUP UNSAT core (Schur S(3)=13, n=14 UNSAT) -> Lean 4.36.0 kernel check
    nv_s3, cls_s3, meta_s3 = encode_schur_cnf(14, 3, sym_break=True)
    cert_s3 = solve_and_certify_cnf_3way(
        nv_s3,
        cls_s3,
        raw_clause_count=meta_s3["raw_clause_count"],
        include_wasm=True,
        return_trimmed_clauses=True,
    )
    assert cert_s3["status"] == "UNSAT" and cert_s3["rup_verified_3way"] is True
    lean_rup_src, rup_meta = emit_lean_rup_unsat_module(
        "live_schur_s3_n14_unsat",
        nv_s3,
        cls_s3,
        cert_s3["trimmed_clauses"],
        namespace="VLMath.LiveTest",
    )
    rup_chk = verify_lean_module_live(lean_rup_src, expected_theorems=[rup_meta["full_theorem_name"]])
    assert rup_chk["verified"] is True, rup_chk
    assert rup_chk["has_sorry_warning"] is False
    assert rup_chk["disallowed_axioms"] == {}
    assert set(rup_chk["axioms_by_theorem"][rup_meta["full_theorem_name"]]).issubset(
        {"propext", "Classical.choice", "Quot.sound"}
    )

    # 1b. Larger RUP core via O(log N) ClauseTree/StepTree checker: Van der Waerden W(2;3,5)=22 (163 cls, 105 steps)
    nv_vdw, cls_vdw, meta_vdw = encode_vdw_cnf(22, 3, 5)
    cert_vdw = solve_and_certify_cnf_3way(
        nv_vdw,
        cls_vdw,
        raw_clause_count=meta_vdw["raw_clause_count"],
        include_wasm=False,
        return_trimmed_clauses=True,
    )
    lean_vdw_src, vdw_meta = emit_lean_tree_rup_unsat_module(
        "live_vdw_2_3_5_22_unsat",
        nv_vdw,
        cls_vdw,
        cert_vdw["trimmed_clauses"],
        namespace="VLMath.LiveTest",
    )
    vdw_chk = verify_lean_module_live(lean_vdw_src, expected_theorems=[vdw_meta["full_theorem_name"]])
    assert vdw_chk["verified"] is True, vdw_chk
    assert vdw_chk["disallowed_axioms"] == {}

    # 1c. Edge cases: tautological intermediate proof clause, duplicate literals, L0-2WL promotion
    lean_edge_src, edge_meta = emit_lean_rup_unsat_module(
        "live_edge_taut_dup_l0",
        5,
        [[-1, -1], [-2], [1, 3, 4], [1, 3, -4], [2, -3, 5], [2, -3, -5]],
        [[4, -4], [1, 1, 3], []],
        namespace="VLMath.LiveTest",
        mode="list",
    )
    edge_chk = verify_lean_module_live(lean_edge_src, expected_theorems=[edge_meta["full_theorem_name"]])
    assert edge_chk["verified"] is True, edge_chk

    # Also dual-audit the Lean-verified `vl.rup-certificate.v1` receipt (with "lean4" in verifiers_passed!)
    rec_s3_lean = build_rup_certificate_receipt(
        "S_3_14_UNSAT_LEAN4",
        nv_s3,
        cls_s3,
        cert_s3,
        inline_witness=True,
        lean_verified=True,
        lean_tree_mode=True,
    )
    py_l, js_l = _dual_audit_cli(rec_s3_lean)
    assert py_l["status"] == "PASS" and py_l == js_l

    # Adversarial RUP Lean tamper: valid Lean syntax with corrupted hint literal inside `_steps`,
    # forged empty-clause proof on a SAT CNF, AND custom-axiom spoofing without `#print axioms`!
    steps_marker = "def live_schur_s3_n14_unsat_steps"
    head, tail = lean_rup_src.split(steps_marker, 1)
    assert "false⟩" in tail
    tampered_rup = head + steps_marker + tail.replace("false⟩", "true⟩", 1)
    bad_rup_chk = verify_lean_module_live(tampered_rup, expected_theorems=[rup_meta["full_theorem_name"]])
    assert bad_rup_chk["verified"] is False and bad_rup_chk["returncode"] != 0
    assert "type mismatch" in (bad_rup_chk["stdout"] + bad_rup_chk["stderr"]).lower()

    forged_sat_lean = (
        "import VLMath.Core.Stage30WitnessBridge\n"
        "open VLMath.Stage30ComputationSoundness\n"
        "open VLMath.Stage30WitnessBridge\n"
        "def satF : CNF := [[⟨0, true⟩, ⟨1, true⟩], [⟨0, false⟩, ⟨2, true⟩]]\n"
        "theorem bogus_sat : ¬ Satisfiable satF :=\n"
        "  checkHintedRUP_unsat_sound (F := satF) (steps := [([], [UPHint.conflict 0])]) rfl\n"
    )
    bad_sat_chk = verify_lean_module_live(forged_sat_lean)
    assert bad_sat_chk["verified"] is False and bad_sat_chk["returncode"] != 0

    evil_axiom_lean = (
        "import VLMath.Core.Stage30WitnessBridge\n"
        "open VLMath.Stage30ComputationSoundness\n"
        "axiom evil_false : False\n"
        "theorem spoofed : ¬ Satisfiable [[⟨0, true⟩]] := False.elim evil_false\n"
    )
    evil_chk = verify_lean_module_live(evil_axiom_lean)
    assert evil_chk["verified"] is False and "axiom_declaration_forbidden" in evil_chk["source_violations"]

    # 2. Modular closed-invariant non-halting certificate with delayed entry (`entry_step = 2`) -> Lean 4.36.0
    m_delayed = GeneralizedCollatzMachine(
        name="live_delayed_entry_2adic",
        divisor=2,
        rules=(
            PiecewiseAffineRule(residue=0, mul=4, add=0, delta_b=1),
            PiecewiseAffineRule(residue=1, mul=3, add=-1, delta_b=-1),
        ),
        a0=5,
        b0=2,
    )
    cert_m = prove_non_halting_modular_invariant(m_delayed)
    assert cert_m["verdict"] == "PROVED_NON_HALTING" and cert_m["entry_step"] == 2
    lean_mod_src, mod_meta = emit_lean_modular_non_halting_module(
        "live_delayed_2adic_non_halting",
        m_delayed,
        cert_m,
        namespace="VLMath.LiveTest",
    )
    mod_chk = verify_lean_module_live(lean_mod_src, expected_theorems=[mod_meta["full_theorem_name"]])
    assert mod_chk["verified"] is True, mod_chk
    assert mod_chk["has_sorry_warning"] is False
    assert mod_chk["disallowed_axioms"] == {}

    # Adversarial modular Lean tamper: claim entryStep=0 when a0=5 is odd -> Lean 4.36.0 MUST reject!
    tampered_mod = lean_mod_src.replace(" 2 live_delayed_2adic_non_halting_inv", " 0 live_delayed_2adic_non_halting_inv")
    assert tampered_mod != lean_mod_src
    bad_mod_chk = verify_lean_module_live(tampered_mod, expected_theorems=[mod_meta["full_theorem_name"]])
    assert bad_mod_chk["verified"] is False and bad_mod_chk["returncode"] != 0
