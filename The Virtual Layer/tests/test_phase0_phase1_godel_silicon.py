"""Phase 0 (Immutable Gödel TCB Gate) & Phase 1 (Bidirectional Q16 Neural RUP + Real EG2 .gtnd
+ ProofProducingEGraph Zero-$mul + Yosys Formal Miter + 4-Way 0-LSB Gate Netlist Parity) Test Suite."""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

VL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = VL_ROOT.parent
for _p in (VL_ROOT / "python", VL_ROOT, VL_ROOT / "verifiers"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from adapters.ecosystem_bridge.phase1_bidirectional_silicon import (
    RTL_DIR,
    optimize_q16_rup_via_proof_producing_egraph,
    run_4way_zero_lsb_substrate_parity,
    run_chronovl_loop_gate_iverilog_check,
    run_parametric_rtl_iverilog_check,
    run_real_eg2_orthogonal_gtnd_graft_benchmark,
    stage0_calibration_suite,
)
from verifiers.godel_release_gate import (
    DEFAULT_CONFIG,
    _run_wsl_bwrap_lake_comparator,
    run_godel_release_gate,
    verify_and_append_holonomy_ledger,
)


def test_phase1_stage0_calibration_tier1_tier2_and_vli_prompt() -> None:
    cal = stage0_calibration_suite()
    assert cal["classification"] == "STAGE0_CALIBRATION_NOT_DISCOVERY"
    assert cal["contains_float"] is False
    assert cal["tier1_php32_verified"] is True
    assert cal["tier1_schur2_verified"] is True
    assert cal["tier1_forged_rejected"] is True
    assert cal["tier2_php32_verified"] is True
    assert cal["tier2_php32_drat_rat_verified"] is True
    assert cal["tier2_schur2_verified"] is True
    assert cal["tier2_forged_rejected"] is True
    assert cal["tier2_vli_prompt_verified"] is True
    assert cal["tier2_tempsynth_prompt_verified"] is True
    assert cal["kronecker_gate_exact"] is True


def test_phase1_real_eg2_orthogonal_gtnd_graft_10000_inputs_zero_lsb() -> None:
    eg2 = run_real_eg2_orthogonal_gtnd_graft_benchmark(n_random_inputs=10_000, seed=20261225)
    assert eg2["contains_float"] is False
    assert eg2["eg2_projection_shape"] == [768, 512]
    assert eg2["n_random_semantic_inputs"] == 10_000
    assert eg2["off_diagonal_upper_max"] == 0
    assert eg2["off_diagonal_lower_max"] == 0
    assert eg2["max_lsb_err"] == 0
    assert eg2["alg_lane_max_lsb_err"] == 0
    assert eg2["orthogonal_rup_proof_verified"] is True
    assert eg2["zero_lsb_exact"] is True
    assert eg2["gtnd_wal_bytes"] == 168


def test_phase1_egraph_zero_mul_4way_gate_parity_parametric_rtl_and_loop_gate() -> None:
    eg = optimize_q16_rup_via_proof_producing_egraph()
    assert eg["zero_mul_achieved"] is True
    assert eg["muls_before"] == 4
    assert eg["muls_after"] == 0
    assert eg["standalone_audit_status"] == "VERIFIED"

    parity = run_4way_zero_lsb_substrate_parity(n_random_vectors=32, seed=73, run_yosys=False)
    assert parity["contains_float"] is False
    assert parity["wasm0_imports"] == 0
    assert parity["max_lsb_diff_py_rust"] == 0
    assert parity["max_lsb_diff_py_wasm0"] == 0
    assert parity["max_lsb_diff_py_gate"] == 0
    assert parity["max_lsb_diff_all_4"] == 0
    assert parity["domain_guards"]["rust_out_of_domain_rejected"] is True
    assert parity["domain_guards"]["wasm0_out_of_domain_rejected"] is True
    assert parity["zero_lsb_4way_exact"] is True

    # Parametric Verilog RTL check beyond default N_VARS=6, N_CLAUSES=10
    param_rtl = run_parametric_rtl_iverilog_check(n_vars=8, n_clauses=12)
    assert param_rtl["passed"] is True
    assert param_rtl["max_lsb_diff"] == 0

    # Differential iverilog verification of post-synthesis chronovl_loop_accel_gate.v
    loop_sim = run_chronovl_loop_gate_iverilog_check(n_random_vectors=16, seed=2026)
    assert loop_sim["passed"] is True
    assert loop_sim["max_bit_diff"] == 0
    assert loop_sim["mass_conserved_all"] is True


def test_phase1_gate_netlist_bitflip_fault_injection_detected() -> None:
    """Inject a single output-wire fault into a temporary copy of `universal_q16_rup_gate.v`
    and confirm the 4-way gate-level parity checker detects non-zero LSB drift fail-closed."""
    orig_gate = (RTL_DIR / "universal_q16_rup_gate.v").read_text(encoding="utf-8")
    # Flip a single output assignment of `conf_out[16]` (65536 bit) inside `gate` or `gate_q16_conf_readout_unit`
    _mutated, count = re.subn(
        r"(\.conf_out\(conf_out\))",
        ".conf_out(/* fault-injected */)",
        orig_gate,
        count=1,
    )
    # Better deterministic bit-flip: invert bit 0 of a_out_flat via `assign` in a wrapper, or tie conf_out bit 16 to ~
    assert count == 1
    # Clean deterministic fault: replace first `assign _000_ = ` or tie `a_next[0]` to `1'b1` inside gate_q16_lit_ffn_unit
    mut_gate, n_sub = re.subn(
        r"(assign\s+a_next\[0\]\s*=\s*)([^;]+);",
        r"\1~(\2);",
        orig_gate,
        count=1,
    )
    if n_sub == 0:
        # Fallback: invert `a_out_flat[0]` port output via replacing first `assign \w+ = ~` -> `assign ... = `
        mut_gate, n_sub = re.subn(r"assign\s+(\S+)\s*=\s*~([^;]+);", r"assign \1 = \2;", orig_gate, count=1)
    assert n_sub == 1
    with tempfile.TemporaryDirectory(prefix="vl_gate_fault_") as td:
        bad_gate = Path(td) / "bad_gate.v"
        bad_gate.write_text(mut_gate, encoding="utf-8")
        res = run_4way_zero_lsb_substrate_parity(
            n_random_vectors=8, seed=73, run_yosys=False, gate_verilog_path=bad_gate
        )
        assert res["max_lsb_diff_py_gate"] > 0
        assert res["zero_lsb_4way_exact"] is False


def test_phase0_godel_tcb_gate_adversarial_mutations_and_holonomy_ledger() -> None:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    toolchain_path = WORKSPACE_ROOT / cfg["lean_toolchain_file"]

    # 1. Live Lean solution mutation injecting forbidden `Lean.ofReduceBool` (`native_decide`)
    #    into an otherwise-valid proof MUST be rejected by native WSL2 `bwrap` `lake comparator`!
    ch = cfg["frozen_spec_challenges"][2]  # phase1_bitvec32_and_blockdiag_hardening (fast 4-thm challenge)
    orig_sol = (WORKSPACE_ROOT / ch["solution_file"]).read_text(encoding="utf-8")
    bad_sol_native = orig_sol.replace(
        "  unfold wrapI32 InI32 i32Min i32Max i32Mod at *",
        "  have _hForbid : (1 + 1 == 2) = true := by native_decide\n  unfold wrapI32 InI32 i32Min i32Max i32Mod at *",
        1,
    )
    assert "native_decide" in bad_sol_native
    dep_pairs = [(WORKSPACE_ROOT / d["path"], str(d["module"])) for d in ch["frozen_dependency_files"]]
    with tempfile.TemporaryDirectory(prefix="vl_lean_mut_") as td:
        mut_path = Path(td) / "UniversalQ16BitVec32Soundness.lean"
        mut_path.write_text(bad_sol_native, encoding="utf-8")
        res_native = _run_wsl_bwrap_lake_comparator(
            spec_path=WORKSPACE_ROOT / ch["spec_file"],
            comparator_config_path=WORKSPACE_ROOT / ch["comparator_config"],
            challenge_module=str(ch["challenge_module"]),
            solution_module=str(ch["solution_module"]),
            solution_path=mut_path,
            dependency_files=dep_pairs,
            toolchain_path=toolchain_path,
            paranoid=False,
        )
        assert res_native["passed"] is False

    # 2. Tampered definition-file SHA-256 (even with intact FrozenTargetSpecs.lean!) MUST fail closed
    cfg_tampered = json.loads(json.dumps(cfg))
    cfg_tampered["frozen_spec_challenges"][0]["frozen_dependency_files"][0]["sha256"] = "0" * 64
    with tempfile.TemporaryDirectory(prefix="vl_godel_tamper_") as td:
        bad_cfg = Path(td) / "bad_gate.yaml"
        bad_cfg.write_text(yaml.safe_dump(cfg_tampered), encoding="utf-8")
        res = run_godel_release_gate(
            bad_cfg,
            append_ledger=False,
            run_yosys=True,
            n_eg2_inputs=10_000,
            paranoid_comparator=False,
        )
        assert res["status"] == "FAIL"
        assert res["track_a_soundness"]["passed"] is False
        assert res["track_a_soundness"]["frozen_spec_challenges"][0]["dependencies_sha256_match"] is False

    # 3. Full-chain append-only (2I)^8 holonomy ledger detects reorder, intermediate holonomy,
    #    prev_holonomy linkage, and non-contiguous epoch_index tampering fail-closed!
    with tempfile.TemporaryDirectory(prefix="vl_hol_ledger_") as td:
        ledger = Path(td) / "holonomy.jsonl"
        r0 = {
            "receipt_digest": "a" * 64,
            "track_a_soundness": {"passed": True},
            "track_b_dominance": {"passed": True},
        }
        r1 = {
            "receipt_digest": "b" * 64,
            "track_a_soundness": {"passed": True},
            "track_b_dominance": {"passed": True},
        }
        s0 = verify_and_append_holonomy_ledger(ledger, r0, append=True)
        s1 = verify_and_append_holonomy_ledger(ledger, r1, append=True)
        assert s0["nonabelian_reorder_detected"] is True
        assert s1["epoch_index"] == 1
        assert s1["holonomy_2i_8"] != s0["holonomy_2i_8"]

        orig_lines = ledger.read_text(encoding="utf-8").splitlines()
        # 3a. Intermediate holonomy_2i_8 tamper on epoch 0 MUST raise!
        e0, e1 = json.loads(orig_lines[0]), json.loads(orig_lines[1])
        e0["holonomy_2i_8"] = [0] * 8
        ledger.write_text(json.dumps(e0) + "\n" + json.dumps(e1) + "\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="TAMPERED_HOLONOMY_LEDGER"):
            verify_and_append_holonomy_ledger(ledger, r0, append=False)

        # 3b. prev_holonomy_2i_8 tamper on epoch 1 MUST raise!
        e0, e1 = json.loads(orig_lines[0]), json.loads(orig_lines[1])
        e1["prev_holonomy_2i_8"] = [1, 2, 3, 4, 5, 6, 7, 8]
        ledger.write_text(json.dumps(e0) + "\n" + json.dumps(e1) + "\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="TAMPERED_HOLONOMY_LEDGER"):
            verify_and_append_holonomy_ledger(ledger, r0, append=False)

        # 3c. Reorder swap of epoch 0 and epoch 1 receipt_digests MUST raise!
        e0, e1 = json.loads(orig_lines[0]), json.loads(orig_lines[1])
        e0["receipt_digest"], e1["receipt_digest"] = e1["receipt_digest"], e0["receipt_digest"]
        ledger.write_text(json.dumps(e0) + "\n" + json.dumps(e1) + "\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="TAMPERED_HOLONOMY_LEDGER"):
            verify_and_append_holonomy_ledger(ledger, r0, append=False)
