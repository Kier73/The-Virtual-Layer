"""Stage 20 Comprehensive & Adversarial Tests:
1. Promoted 6-repo Cross-Wave Bridge (`adapters.ecosystem_bridge.cross_wave_bridge`)
2. Nonlinear Boolean ANF Discovery + BooleanKoopmanLift -> Multi-Word VLKC (3-way Python/Rust/WASM parity)
   & Sharp Koopman Dimension Wall Refusal (`REFUSED_KOOPMAN_DIMENSION_WALL`)
3. Full 11-Repo Multi-Cycle Recursive Compounding Capability Loop (`vl.compounding-loop.v1`):
   Cold-Start vs Compounding capability gain, 0 catastrophic forgetting across `.gtnd` / `VLKC` / `vDNA-Lang`,
   and 100% adversarial refusal immunity
4. Dual Zero-Import Auditor (`verifiers/audit.py` + `verifiers/audit.mjs`) 29-schema exact parity & Stage 20 selftests
5. `algosolve` workspace-root cwd-shadowing regression guard.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from adapters.ecosystem_bridge import (
    COMPOUNDING_LOOP_SCHEMA,
    CROSS_WAVE_RECEIPT_SCHEMA,
    KoopmanDimensionWallError,
    compose_dec21_to_vl_receipt,
    default_compounding_curriculum,
    infer_nonlinear_bit_trace,
    lift_nonlinear_bit_trace_to_vlkc,
    run_compounding_capability_benchmark,
    verify_compounding_loop_receipt,
    verify_cross_wave_receipt,
)
from adapters.ecosystem_bridge.compounding_loop import _generate_nfsr_trace
from adapters.ecosystem_bridge.vlmath_bridge import discover_vlmath_repo, inspect_lean_module

VL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = VL_ROOT.parent
AUDIT_PY = VL_ROOT / "verifiers" / "audit.py"
AUDIT_MJS = VL_ROOT / "verifiers" / "audit.mjs"


def _run_dual_auditors(tmp_path: Path, payload: dict, name: str) -> dict:
    fp = tmp_path / f"{name}.json"
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    fp.write_text(raw, encoding="ascii")
    p_py = subprocess.run(
        [sys.executable, "-B", str(AUDIT_PY), "--bundle", str(fp)],
        capture_output=True, text=True, check=True, timeout=20,
    )
    p_js = subprocess.run(
        ["node", str(AUDIT_MJS), "--bundle", str(fp)],
        capture_output=True, text=True, check=True, timeout=20,
    )
    out_py = json.loads(p_py.stdout)
    out_js = json.loads(p_js.stdout)
    assert out_py == out_js
    assert out_py["status"] == "PASS"
    return out_py


def _assert_dual_auditors_refuse(tmp_path: Path, raw_text: str, name: str) -> None:
    fp = tmp_path / f"{name}.json"
    fp.write_text(raw_text, encoding="utf-8")
    p_py = subprocess.run(
        [sys.executable, "-B", str(AUDIT_PY), "--bundle", str(fp)],
        capture_output=True, text=True, check=False, timeout=20,
    )
    p_js = subprocess.run(
        ["node", str(AUDIT_MJS), "--bundle", str(fp)],
        capture_output=True, text=True, check=False, timeout=20,
    )
    assert p_py.returncode != 0, f"audit.py unexpectedly accepted forged {name}"
    assert p_js.returncode != 0, f"audit.mjs unexpectedly accepted forged {name}"


def test_stage20_dual_auditor_selftest_and_29_schema_parity() -> None:
    p_py = subprocess.run(
        [sys.executable, "-B", str(AUDIT_PY), "--selftest"],
        capture_output=True, text=True, check=True, timeout=30,
    )
    p_js = subprocess.run(
        ["node", str(AUDIT_MJS), "--selftest"],
        capture_output=True, text=True, check=True, timeout=30,
    )
    py_res = json.loads(p_py.stdout)
    js_res = json.loads(p_js.stdout)
    assert py_res["status"] == "PASS" and js_res["status"] == "PASS"
    assert py_res["stage20_checks"] >= 10
    assert py_res["stage20_checks"] == js_res["stage20_checks"]
    assert py_res["stage19_checks"] == js_res["stage19_checks"]


def test_stage20_lean4_cross_wave_companion_contract_present() -> None:
    vlmath_root = discover_vlmath_repo(WORKSPACE_ROOT / "VL-Math")
    spec = inspect_lean_module(vlmath_root, "VLMath/Core/CrossWaveCompanion.lean")
    assert spec.verified is True
    assert spec.missing_required == ()
    assert "companion_shift_exact_recurrence" in spec.declarations
    assert "koopman_lift_iterated_commutation" in spec.declarations
    assert "right_kernel_innovation_outside_row_span" in spec.declarations
    assert "obstruction_witness_refutes_existence" in spec.declarations


def test_breakthrough2_nonlinear_anf_koopman_lift_and_dimension_wall(tmp_path: Path) -> None:
    # Genuine 4-bit quadratic NFSR: b_t = b_{t-1} ^ b_{t-4} ^ (b_{t-1} & b_{t-3}) -> monomials (1, 5, 8)
    trace = _generate_nfsr_trace((0, 0, 0, 1), (1, 5, 8), 40)

    # 1. Confirm pure linear/periodic IE bit_prediction up to order=8, period=8 CANNOT identify this nonlinear trace!
    if str(WORKSPACE_ROOT / "Intelligent-Emulation-main") not in sys.path:
        sys.path.insert(0, str(WORKSPACE_ROOT / "Intelligent-Emulation-main"))
    from intelligent_emulation.bit_prediction import infer_bit_trace

    assert infer_bit_trace(trace, holdout=6, max_order=8, max_period=8) is None

    # 2. Nonlinear ANF discovery identifies the exact monomials uniquely and predicts held-out suffix!
    nl_model = infer_nonlinear_bit_trace(trace, holdout=6, max_order=4, max_degree=2)
    assert nl_model is not None
    assert nl_model.kind == "gf2_nonlinear_anf"
    assert nl_model.order == 4
    assert nl_model.max_degree == 2
    assert nl_model.anf_monomials == (1, 5, 8)

    # 3. Full 6-repo cross-wave pipeline lifts nonlinear NFSR via BooleanKoopmanLift -> VLKC + 3-way parity!
    rec = compose_dec21_to_vl_receipt(
        observations=trace,
        constraint_coefficients=((1, 0, 1), (0, 1, 1)),
        constraint_rhs=(1, 1),
        holdout=6,
        max_order=8,
        max_period=8,
        horizon_index=1_000_000,
        include_wasm=True,
        allow_nonlinear_anf=True,
        nonlinear_max_order=4,
        nonlinear_max_degree=2,
        workspace_root=WORKSPACE_ROOT,
    )
    assert verify_cross_wave_receipt(rec) is True
    assert rec["schema"] == CROSS_WAVE_RECEIPT_SCHEMA
    assert rec["admitted"] is True
    assert rec["status"] == "ADMITTED_AND_PARITY_VERIFIED"
    vlp = rec["vl_capsule_parity"]
    assert vlp["bit_model_kind"] == "gf2_nonlinear_anf"
    assert vlp["koopman_basis_dim"] == 10
    assert vlp["ie_vlkc_bit_exact_match"] is True
    assert "python" in vlp["interpreters_verified"]
    assert "rust" in vlp["interpreters_verified"]
    assert "wasm" in vlp["interpreters_verified"]
    out = _run_dual_auditors(tmp_path, rec, "nl_admitted")
    assert out["admitted"] is True and out["verdict"] == "ADMITTED_AND_PARITY_VERIFIED"

    # 4. Sharp Algebraic Wall: Koopman dim budget below actual 10-D closure -> REFUSED_KOOPMAN_DIMENSION_WALL!
    wall_rec = compose_dec21_to_vl_receipt(
        observations=trace,
        constraint_coefficients=((1, 0, 1), (0, 1, 1)),
        constraint_rhs=(1, 1),
        holdout=6,
        max_order=8,
        max_period=8,
        horizon_index=10_000,
        include_wasm=False,
        allow_nonlinear_anf=True,
        nonlinear_max_order=4,
        nonlinear_max_degree=2,
        max_koopman_dim=6,
        workspace_root=WORKSPACE_ROOT,
    )
    assert verify_cross_wave_receipt(wall_rec) is True
    assert wall_rec["admitted"] is False
    assert wall_rec["status"] == "REFUSED_KOOPMAN_DIMENSION_WALL"
    assert wall_rec["vl_capsule_parity"]["lifted"] is False
    out_wall = _run_dual_auditors(tmp_path, wall_rec, "nl_wall")
    assert out_wall["admitted"] is False and out_wall["verdict"] == "REFUSED_KOOPMAN_DIMENSION_WALL"

    # 5. Cryptographic SHA-256 bit stream must NOT hallucinate a nonlinear law (returns None)
    crypto_bytes = hashlib.sha256(b"adversarial-chaotic-stream").digest()
    crypto_bits = tuple((b >> i) & 1 for b in crypto_bytes[:6] for i in range(8))
    assert infer_nonlinear_bit_trace(crypto_bits, holdout=6, max_order=4, max_degree=2) is None

    # 6. Dual auditors refuse float injection and digest tamper on vl.cross-wave-evidence.v1
    raw_ok = json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    _assert_dual_auditors_refuse(tmp_path, raw_ok.replace('"horizon_index":1000000', '"horizon_index":1000000.0'), "cw_float")
    bad_rec = {**rec, "admitted": False}
    _assert_dual_auditors_refuse(tmp_path, json.dumps(bad_rec, sort_keys=True), "cw_tamper")


def test_breakthrough3_phase2_multi_cycle_compounding_loop_and_zero_forgetting(tmp_path: Path) -> None:
    receipt = run_compounding_capability_benchmark(include_wasm=True, workspace_root=WORKSPACE_ROOT)
    ok, errs = verify_compounding_loop_receipt(receipt)
    assert ok, errs
    assert receipt["schema"] == COMPOUNDING_LOOP_SCHEMA
    assert receipt["contains_float"] is False
    assert receipt["lean_contracts_verified"] is True

    # Quantitative Before/After Compounding Proof (Cold-Start vs Compounding under equal CEGIS budget)
    assert receipt["admissible_domains"] == 5
    assert receipt["cold_start_solved"] == 2
    assert receipt["cold_start_solve_rate_ppm"] == 400_000
    assert receipt["compounding_solved"] == 5
    assert receipt["compounding_solve_rate_ppm"] == 1_000_000
    assert receipt["compounding_gain_ppm"] == 600_000

    # Nonlinear ANF-Koopman breakthrough verified across 3 distinct nonlinear NFSR domains
    assert receipt["nonlinear_koopman_lifted_count"] == 3

    # Strict Zero Catastrophic Forgetting across all .gtnd + vDNA-Lang ribosome replays
    assert receipt["forgetting_checks_total"] >= 100
    assert receipt["forgetting_regressions"] == 0
    assert receipt["final_gtnd_bytes"] > 0 and (receipt["final_gtnd_bytes"] % 64) == 0

    # 100% Adversarial Immunity (contradictory constraints, Sheaf H^1 collision, Koopman dim wall)
    assert receipt["adversarial_injected"] == 3
    assert receipt["adversarial_refused"] == 3
    assert receipt["library_digest_preserved_on_refusals"] is True

    # Dual zero-import standalone auditors (audit.py + audit.mjs) bit-identical PASS
    audit_out = _run_dual_auditors(tmp_path, receipt, "compounding_loop_pass")
    assert audit_out["compounding_gain_ppm"] == 600_000
    assert audit_out["forgetting_regressions"] == 0
    assert audit_out["total_cycles"] == 8

    # Adversarial forgery & float injection checks on vl.compounding-loop.v1
    raw_ok = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    _assert_dual_auditors_refuse(
        tmp_path,
        raw_ok.replace('"compounding_gain_ppm":600000', '"compounding_gain_ppm":600000.0'),
        "cl_float",
    )
    _assert_dual_auditors_refuse(
        tmp_path,
        json.dumps({**receipt, "forgetting_regressions": 1}, sort_keys=True),
        "cl_tamper",
    )


def test_algosolve_cwd_shadowing_guard_from_workspace_root() -> None:
    """Running from workspace root `c:\\Users\\kross\\Downloads\\VL-E` (which contains an `algosolve/` dir)
    must still resolve the real `algosolve` package, NOT an empty PEP 420 namespace package!
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{VL_ROOT / 'python'}{os.pathsep}{VL_ROOT}"
    code = (
        "from adapters.algosolve_bridge.sat_csp_engine import load_algosolve, algosolve_runtime_info\n"
        "mod = load_algosolve()\n"
        "info = algosolve_runtime_info()\n"
        "assert mod is not None and getattr(mod, '__file__', None) is not None, f'shadowed: {mod!r}'\n"
        "assert info['algosolve_available'] is True\n"
        "print('ALGOSOLVE_GUARD_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(WORKSPACE_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "ALGOSOLVE_GUARD_OK" in proc.stdout
