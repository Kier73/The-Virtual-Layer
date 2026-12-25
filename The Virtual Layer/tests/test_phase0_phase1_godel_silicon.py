"""Phase 0 (Immutable Gödel TCB Gate) & Phase 1 (Bidirectional Q16 Neural RUP + Real EG2 .gtnd
+ ProofProducingEGraph Zero-$mul + Yosys Formal Miter + 4-Way 0-LSB Gate Netlist Parity) Test Suite."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

VL_ROOT = Path(__file__).resolve().parents[1]
for _p in (VL_ROOT / "python", VL_ROOT, VL_ROOT / "verifiers"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from adapters.ecosystem_bridge.phase1_bidirectional_silicon import (
    optimize_q16_rup_via_proof_producing_egraph,
    run_4way_zero_lsb_substrate_parity,
    run_phase1_full_verification,
    run_real_eg2_orthogonal_gtnd_graft_benchmark,
    stage0_calibration_suite,
)
from verifiers.godel_release_gate import (
    DEFAULT_CONFIG,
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
    assert eg2["orthogonal_rup_proof_verified"] is True
    assert eg2["zero_lsb_exact"] is True
    assert eg2["gtnd_wal_bytes"] == 168


def test_phase1_egraph_zero_mul_and_4way_gate_netlist_0lsb_parity() -> None:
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
    assert parity["zero_lsb_4way_exact"] is True


def test_phase0_godel_tcb_gate_frozen_spec_tamper_and_holonomy_ledger_defense() -> None:
    # 1. Tampered frozen spec SHA-256 MUST fail closed
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg_tampered = json.loads(json.dumps(cfg))
    cfg_tampered["frozen_spec_challenges"][0]["spec_sha256"] = "0" * 64
    with tempfile.TemporaryDirectory(prefix="vl_godel_tamper_") as td:
        bad_cfg = Path(td) / "bad_gate.yaml"
        bad_cfg.write_text(yaml.safe_dump(cfg_tampered), encoding="utf-8")
        # Quick tamper check without re-running full 10k EG2 or Yosys twice
        res = run_godel_release_gate(bad_cfg, append_ledger=False, run_yosys=False, n_eg2_inputs=10_000)
        assert res["status"] == "FAIL"
        assert res["track_a_soundness"]["passed"] is False
        assert res["track_a_soundness"]["frozen_spec_challenges"][0]["spec_sha256_match"] is False

    # 2. Append-only (2I)^8 holonomy ledger detects reorder/tamper fail-closed!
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

        # Tamper ledger by swapping epoch 0 and epoch 1 receipt_digests -> MUST raise!
        lines = ledger.read_text(encoding="utf-8").splitlines()
        e0, e1 = json.loads(lines[0]), json.loads(lines[1])
        e0["receipt_digest"], e1["receipt_digest"] = e1["receipt_digest"], e0["receipt_digest"]
        ledger.write_text(json.dumps(e0) + "\n" + json.dumps(e1) + "\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="TAMPERED_HOLONOMY_LEDGER"):
            verify_and_append_holonomy_ledger(ledger, r0, append=False)
