"""Stage 22 (U1.2) End-to-End Verification: Proof-Carrying Silicon (Q16 -> vDNA -> WASM0 -> Verilog RTL)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT.parent
for _p in (str(ROOT / "python"), str(ROOT), str(WS / "temp-main")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tempsynth.q16 import (
    I32_MAX,
    I32_MIN,
    Q16_HALF,
    Q16_SCALE,
    Q16Layer,
    Q16Network,
    Q16SparseLayer,
)
from tempsynth.rtl_lowering import audit_verilog_zero_float
from vl.canonical import domain_digest

from adapters.ecosystem_bridge.compounding_loop import (
    _ensure_all_sibling_paths,
    _run_q16_cegis_synthesis,
    default_compounding_curriculum,
)
from adapters.hardware_synth.q16_skill_rtl import (
    SILICON_SKILL_RECEIPT_SCHEMA,
    STATUS_VERIFIED,
    compile_and_verify_q16_skill_to_silicon,
)


def _dual_audit_cli(receipt: dict) -> tuple[dict, dict]:
    with tempfile.TemporaryDirectory(prefix="vl_s22_audit_") as td:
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


def test_stage22_all_five_stage20_skills_four_way_silicon_parity() -> None:
    """Compile ALL 5 Stage 20 compounding skills into Verilog-2001 RTL with 0-LSB 4-way parity."""
    _ensure_all_sibling_paths()
    lib: dict = {}
    verified_skills: list[str] = []
    for spec in default_compounding_curriculum():
        if spec.adversarial_kind is not None:
            continue
        synth = _run_q16_cegis_synthesis(spec, lib)
        assert synth["solved"], f"CEGIS failed on {spec.domain}"
        net = synth["winner_network"]
        lib[spec.domain] = types.SimpleNamespace(q16_network=net)

        truth_vecs = [[b * Q16_SCALE for b in bits] for bits, _ in synth["truth_table_cases"]]
        res = compile_and_verify_q16_skill_to_silicon(
            net, skill_name=spec.domain, extra_vectors=truth_vecs
        )
        receipt = res["receipt"]
        assert receipt["schema"] == SILICON_SKILL_RECEIPT_SCHEMA
        assert receipt["status"] == STATUS_VERIFIED
        assert receipt["contains_float"] is False
        assert receipt["vdna_wasm"]["wasm_imports"] == 0
        assert receipt["verilog_rtl"]["iverilog_compiled"] is True
        assert receipt["verilog_rtl"]["iverilog_zero_warnings"] is True
        assert receipt["verilog_rtl"]["zero_float_audit"]["status"] == "PASS"
        assert receipt["lean_soundness"]["zero_sorry_verified"] is True

        fwp = receipt["four_way_parity"]
        assert fwp["all_four_substrates_bit_identical"] is True
        assert fwp["mismatches_py_vs_vdna_py"] == 0
        assert fwp["mismatches_py_vs_wasm0"] == 0
        assert fwp["mismatches_py_vs_verilog_rtl"] == 0

        # Also verify exact oracle truth table outputs on RTL substrate!
        rtl_outs = res["outputs"]["verilog_rtl"]
        offset = len(rtl_outs) - len(truth_vecs)
        for idx, (_, expected_bit) in enumerate(synth["truth_table_cases"]):
            assert rtl_outs[offset + idx][0] == expected_bit * Q16_SCALE

        py_a, js_a = _dual_audit_cli(receipt)
        assert py_a["status"] == "PASS" and js_a["status"] == "PASS"
        verified_skills.append(spec.domain)

    assert len(verified_skills) == 5


def test_stage22_five_activation_extreme_int32_stress_four_way_parity() -> None:
    """Test all 5 tropical activations + sparse layer + INT32_MIN/INT32_MAX/ties-to-even 4-way."""
    stress = Q16Network(
        input_size=3,
        layers=(
            Q16Layer(
                weights=((Q16_SCALE, -Q16_HALF, 3), (32768, I32_MIN, I32_MAX)),
                biases=(12345, -98304),
                activation="pwl_tanh",
            ),
            Q16SparseLayer(
                input_size=2,
                connections=(((0, Q16_SCALE), (1, -Q16_HALF)), ((1, 32768),)),
                biases=(1, -1),
                activation="hard_tanh",
            ),
            Q16Layer(weights=((65536, 65536), (-65536, 32768)), biases=(0, -32768), activation="relu"),
            Q16Layer(weights=((65536, -65536), (32768, 32768)), biases=(-1, 0), activation="step"),
            Q16Layer(weights=((Q16_SCALE, -Q16_HALF),), biases=(7,), activation="linear"),
        ),
        name="five_act_extreme_i32_stress",
    )
    extra = [
        [I32_MIN, I32_MIN, I32_MIN],
        [I32_MAX, I32_MAX, I32_MAX],
        [I32_MIN, I32_MAX, -1],
        [1, 32768, -3],
        [3, 32768, -1],
    ]
    res = compile_and_verify_q16_skill_to_silicon(
        stress, skill_name="five_act_extreme_i32_stress", extra_vectors=extra
    )
    r = res["receipt"]
    assert r["status"] == STATUS_VERIFIED
    assert r["activations"] == ["pwl_tanh", "hard_tanh", "relu", "step", "linear"]
    assert r["four_way_parity"]["all_four_substrates_bit_identical"] is True
    assert r["four_way_parity"]["mismatches_py_vs_vdna_py"] == 0
    assert r["four_way_parity"]["mismatches_py_vs_wasm0"] == 0
    assert r["four_way_parity"]["mismatches_py_vs_verilog_rtl"] == 0
    assert r["verilog_rtl"]["iverilog_zero_warnings"] is True
    _dual_audit_cli(r)


def test_stage22_forged_receipt_and_float_verilog_refusals() -> None:
    """Both zero-import auditors must reject semantically forged silicon receipts even with valid digest."""
    net = Q16Network(
        input_size=2,
        layers=(Q16Layer(weights=((Q16_SCALE, -Q16_SCALE),), biases=(0,), activation="relu"),),
        name="tiny_relu",
    )
    base = compile_and_verify_q16_skill_to_silicon(net, skill_name="tiny_relu")["receipt"]
    body = {k: v for k, v in base.items() if k != "receipt_digest"}

    forged_variants = [
        {**body, "vdna_wasm": {**body["vdna_wasm"], "wasm_imports": 1}},
        {**body, "four_way_parity": {**body["four_way_parity"], "mismatches_py_vs_verilog_rtl": 1}},
        {**body, "lean_soundness": {**body["lean_soundness"], "zero_sorry_verified": False}},
        {**body, "verilog_rtl": {**body["verilog_rtl"], "yosys_available": False, "yosys_status": "VERIFIED_ZERO_FP_CELLS"}},
        {**body, "verilog_rtl": {**body["verilog_rtl"], "iverilog_zero_warnings": False}},
    ]
    with tempfile.TemporaryDirectory(prefix="vl_s22_forge_") as td:
        for idx, fb in enumerate(forged_variants):
            forged = {**fb, "receipt_digest": domain_digest(SILICON_SKILL_RECEIPT_SCHEMA, fb)}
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

    # Verify all-zero-weight constant Q16Network simulates cleanly in iverilog (no empty always@(*) x-state)
    const_net = Q16Network(
        input_size=1,
        layers=(Q16Layer(weights=((0,),), biases=(Q16_SCALE,), activation="linear"),),
        name="const_zero_weight",
    )
    const_res = compile_and_verify_q16_skill_to_silicon(
        const_net, skill_name="const_zero_weight", include_extreme_i32=False, extra_vectors=[[0], [Q16_SCALE]]
    )
    assert const_res["receipt"]["status"] == STATUS_VERIFIED
    assert const_res["outputs"]["verilog_rtl"] == [[Q16_SCALE], [Q16_SCALE]]
    _dual_audit_cli(const_res["receipt"])

    # Verify static zero-float Verilog auditor refuses floating-point injection (including exponent-only real literals)
    bad_audit = audit_verilog_zero_float("module bad; real leak = 1.25; localparam E = 1e5; endmodule")
    assert bad_audit["status"] == "FAIL_FLOAT_LEAK"
    assert bad_audit["fp_violation_count"] >= 3
