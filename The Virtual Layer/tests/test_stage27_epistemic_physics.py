"""Stage 27 (U2.4) Capstone Verification: Epistemic Physics — Obstruction -> 5-Substrate Physical Realization."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "python"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vl.canonical import domain_digest

from adapters.ecosystem_bridge.epistemic_physics import (
    EPISTEMIC_PHYSICS_SCHEMA,
    STATUS_VERIFIED,
    run_epistemic_physics_pipeline,
)


def _dual_audit_cli(receipt: dict) -> tuple[dict, dict]:
    with tempfile.TemporaryDirectory(prefix="vl_s27_audit_") as td:
        fp = Path(td) / "receipt.json"
        fp.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
        py = subprocess.run(
            [sys.executable, "-B", str(ROOT / "verifiers" / "audit.py"), "--bundle", str(fp)],
            capture_output=True,
            text=True,
            check=False,
        )
        js = subprocess.run(
            ["node", str(ROOT / "verifiers" / "audit.mjs"), "--bundle", str(fp)],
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


def test_stage27_end_to_end_five_substrate_epistemic_physics() -> None:
    """Verify full physical obstruction -> Stage 24/25 lift -> Q16 -> 5-substrate realization + dual audit."""
    out = run_epistemic_physics_pipeline()
    r = out["receipt"]
    assert r["schema"] == EPISTEMIC_PHYSICS_SCHEMA
    assert r["status"] == STATUS_VERIFIED
    assert r["contains_float"] is False
    assert r["substrates_verified_count"] == 5

    ob = r["obstruction_and_u2_lift"]
    assert ob["flat_gate_obstructed"] is True
    assert ob["flat_gate_naive_admitted"] == 0
    assert ob["compensated_q16_decoded_exact"] is True
    assert ob["stage24_prior_drift"] == 0

    assert r["substrate1_lean4_spine"]["all_four_modules_zero_sorry_zero_axiom"] is True
    assert r["substrate2_wasm0_nuclei"]["vl_wasm0_imports"] == 0
    assert r["substrate2_wasm0_nuclei"]["vl_wasm0_verified"] is True
    assert r["substrate2_wasm0_nuclei"]["vdna_wasm0_imports"] == 0
    assert r["substrate2_wasm0_nuclei"]["vdna_wasm0_mismatches"] == 0
    assert r["substrate3_verilog_rtl"]["iverilog_compiled"] is True
    assert r["substrate3_verilog_rtl"]["iverilog_zero_warnings"] is True
    assert r["substrate3_verilog_rtl"]["mismatches_py_vs_verilog_rtl"] == 0
    assert r["substrate3_verilog_rtl"]["zero_float_audit_pass"] is True
    assert r["substrate4_acoustic_wav_qpsk"]["synthetic_qpsk_wav_decoded_4_of_4"] is True
    assert r["substrate4_acoustic_wav_qpsk"]["empirical_18khz_wav_decoded_4_of_4"] is True
    assert r["substrate4_acoustic_wav_qpsk"]["high_noise_rayleigh_refused_4_of_4"] is True
    assert r["substrate4_acoustic_wav_qpsk"]["high_noise_low_snr_admitted"] == 0
    assert r["substrate5_vdna_crn_wgsl"]["wgsl_zero_float"] is True
    assert "q16_mul_tie_even_i32(" in out["wgsl_source"]
    assert "q16_add_sat_i32(" in out["wgsl_source"]
    assert ">> 16u" not in out["wgsl_source"]

    py_a, js_a = _dual_audit_cli(r)
    assert py_a["status"] == "PASS" and js_a["status"] == "PASS"


def test_stage27_forged_epistemic_physics_receipts_refused() -> None:
    """Both zero-import auditors refuse semantically forged Stage 27 receipts even with recomputed digests."""
    base = run_epistemic_physics_pipeline()["receipt"]
    body = {k: v for k, v in base.items() if k != "receipt_digest"}
    forged_variants = [
        {**body, "substrate2_wasm0_nuclei": {**body["substrate2_wasm0_nuclei"], "vl_wasm0_imports": 1}},
        {**body, "substrate3_verilog_rtl": {**body["substrate3_verilog_rtl"], "mismatches_py_vs_verilog_rtl": 1}},
        {**body, "substrate3_verilog_rtl": {**body["substrate3_verilog_rtl"], "iverilog_zero_warnings": False}},
        {**body, "substrate4_acoustic_wav_qpsk": {**body["substrate4_acoustic_wav_qpsk"], "high_noise_low_snr_admitted": 1}},
        {**body, "obstruction_and_u2_lift": {**body["obstruction_and_u2_lift"], "flat_gate_naive_admitted": 4}},
        {**body, "obstruction_and_u2_lift": {**body["obstruction_and_u2_lift"], "stage24_covering_status": 12345}},
    ]
    with tempfile.TemporaryDirectory(prefix="vl_s27_forge_") as td:
        for idx, fb in enumerate(forged_variants):
            forged = {**fb, "receipt_digest": domain_digest(EPISTEMIC_PHYSICS_SCHEMA, fb)}
            fp = Path(td) / f"forged_{idx}.json"
            fp.write_text(json.dumps(forged, sort_keys=True), encoding="utf-8")
            py = subprocess.run(
                [sys.executable, "-B", str(ROOT / "verifiers" / "audit.py"), "--bundle", str(fp)],
                capture_output=True, text=True, check=False,
            )
            js = subprocess.run(
                ["node", str(ROOT / "verifiers" / "audit.mjs"), "--bundle", str(fp)],
                capture_output=True, text=True, check=False,
            )
            assert py.returncode != 0, f"audit.py failed to reject forged variant {idx}"
            assert js.returncode != 0, f"audit.mjs failed to reject forged variant {idx}"
