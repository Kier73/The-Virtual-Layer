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
import subprocess
import sys
from pathlib import Path

import pytest
from adapters.ecosystem_bridge import (
    COMPOUNDING_LOOP_SCHEMA,
    CROSS_WAVE_RECEIPT_SCHEMA,
    compose_dec21_to_vl_receipt,
    infer_nonlinear_bit_trace,
    lift_nonlinear_bit_trace_to_vlkc,
    run_compounding_capability_benchmark,
    verify_compounding_loop_receipt,
    verify_cross_wave_receipt,
)
from adapters.ecosystem_bridge.compounding_loop import _generate_nfsr_trace
from adapters.ecosystem_bridge.vlmath_bridge import (
    discover_vlmath_repo,
    inspect_lean_module,
)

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


def test_stage20_procedural_genome_compression_ratio_exact_parity_on_halfway_rationals(tmp_path: Path) -> None:
    """audit.py and audit.mjs must agree bit-identically on half-way decimal rationals where IEEE-754 float diverges."""
    from vl.canonical import domain_digest

    zero64 = "0" * 64
    # Construct valid procedural_seed genomes with exact dense/proc ratios 3/20000, 1/20000, 5/20000, 19/20000, 17/32
    # dense_bytes = 4 * rows * cols, proc_bytes = 12 * sparse_nnz
    # For 3/20000: rows=1, cols=3 -> dense=12; sparse_nnz cannot exceed rows*cols, so use 2 tensors:
    # structural_2d (1 x 20000, rank=1 -> dense=80000, proc=4*1*(20001)=80004? Easier: structural_2d(100, 200) dense=80000,
    # Wait: dense_bytes_total / proc_bytes_total = (4*r*c) / (12*nnz) = (r*c)/(3*nnz).
    # For 17/32: 4*(17*3) = 204 dense, 12*32 = 384 proc -> 204/384 = 17/32 = 0.53125 (ties-to-even = 0.5312)!
    # For 3/20000: dense_vec(size=1) dense=4, proc=4; plus structural_2d(1, 2) dense=8, proc=12*2=24 -> wait we need proc > dense:
    # structural_2d(r=100, c=100) has dense=40000, max proc = 12*10000 + 4*100*200 + 4*100 + 4*orbit_len!
    # Since orbit_len is unbounded >= 0, we can hit ANY exact multiple of 4 for proc_bytes!
    cases = [
        (4, 80_000, 0.0),       # 1/20000 = 0.00005 -> ties-to-even 0.0
        (12, 80_000, 0.0002),   # 3/20000 = 0.00015 -> ties-to-even 0.0002 (float64 gives 0.0001!)
        (20, 80_000, 0.0002),   # 5/20000 = 0.00025 -> ties-to-even 0.0002 (float64 gives 0.0003!)
        (76, 80_000, 0.001),    # 19/20000 = 0.00095 -> ties-to-even 0.001 (float64 gives 0.0009!)
        (204, 384, 0.5312),     # 17/32 = 0.53125 -> ties-to-even 0.5312
    ]
    for idx, (dense_b, proc_b, exp_ratio) in enumerate(cases):
        cols = dense_b // 4
        orbit_len = proc_b // 4
        t = {
            "dense_bytes": dense_b,
            "factor_digest": zero64,
            "frob_err_den": 1,
            "frob_err_num": 0,
            "has_diag": False,
            "kind": "structural_2d",
            "name": "w0",
            "orbit_len": orbit_len,
            "procedural_bytes": proc_b,
            "rank": 0,
            "rel_frob_err_den": 1,
            "rel_frob_err_num": 0,
            "shape": [1, cols],
            "sparse_nnz": 0,
        }
        body = {
            "architecture": {"case": idx},
            "compression_ratio_den": proc_b,
            "compression_ratio_num": dense_b,
            "dense_bytes_total": dense_b,
            "max_rel_frob_error_den": 1,
            "max_rel_frob_error_num": 0,
            "model_id": f"halfway-case-{idx}",
            "procedural_bytes_total": proc_b,
            "schema": "vl.procedural-model-genome.v1",
            "seed_digest": zero64,
            "synthesis_mode": "procedural_seed",
            "tensors": [t],
        }
        bundle = {**body, "genome_digest": domain_digest("vl.procedural-model-genome.v1", body)}
        out = _run_dual_auditors(tmp_path, bundle, f"halfway_{idx}")
        assert out["compression_ratio"] == exp_ratio


def test_stage20_forged_recomputed_digest_refusals_and_nonlinear_boundaries(tmp_path: Path) -> None:
    """Both dual auditors AND Python verifiers refuse semantically forged receipts even with valid recomputed digests."""
    from adapters.ecosystem_bridge.cross_wave_bridge import (
        CrossWaveBridgeError,
        NonlinearBitTraceModel,
    )
    from vl.canonical import domain_digest
    from vl.capsule import verify_cross_interpreter_parity

    zero64 = "0" * 64
    # 1. Forged vl.cross-wave-evidence.v1 with recomputed digest
    forged_cw_body = {
        "admitted": True,
        "contains_float": False,
        "ecpu_qualification": {"admission_status": "BLOCKED_INCONSISTENT"},
        "filevisor_constraints": {"consistent": True},
        "ifs_structural_evidence": {"prefix_ranks": [0, 1]},
        "repos_composed": ["A", "B", "C", "D", "E", "F"],
        "schema": CROSS_WAVE_RECEIPT_SCHEMA,
        "source_binding": {"revision_sha256": zero64},
        "status": "ADMITTED_AND_PARITY_VERIFIED",
        "temp_model_graph": {"gate_verdict": {"admitted": True}},
        "vl_capsule_parity": {"ie_vlkc_bit_exact_match": True, "lifted": True},
    }
    forged_cw = {**forged_cw_body, "receipt_digest": domain_digest(CROSS_WAVE_RECEIPT_SCHEMA, forged_cw_body)}
    _assert_dual_auditors_refuse(tmp_path, json.dumps(forged_cw, sort_keys=True), "forged_cw_recomputed")
    with pytest.raises(CrossWaveBridgeError):
        verify_cross_wave_receipt(forged_cw)

    # 2. Forged vl.compounding-loop.v1 with recomputed digest (regressions > 0, adversarial unrefused, cycle mismatch)
    forged_cl_body = {
        "admissible_domains": 5,
        "adversarial_injected": 3,
        "adversarial_refused": 0,
        "cold_start_solve_rate_ppm": 400_000,
        "cold_start_solved": 2,
        "cold_start_total_evals": 30,
        "compounding_gain_ppm": 600_000,
        "compounding_solve_rate_ppm": 1_000_000,
        "compounding_solved": 5,
        "compounding_total_evals": 25,
        "contains_float": False,
        "cycles": [{"cycle_index": 1}],
        "final_gtnd_bytes": 2048,
        "final_gtnd_sha256": zero64,
        "final_library_digest": zero64,
        "forgetting_checks_total": 10,
        "forgetting_regressions": 1,
        "lean_contracts_verified": False,
        "lean_modules_sha256": {"CrossWaveCompanion": zero64},
        "library_digest_preserved_on_refusals": False,
        "nonlinear_koopman_lifted_count": 3,
        "repos_composed": ["A", "B", "C", "D", "E", "F"],
        "schema": COMPOUNDING_LOOP_SCHEMA,
        "total_cycles": 1,
    }
    forged_cl = {**forged_cl_body, "receipt_digest": domain_digest(COMPOUNDING_LOOP_SCHEMA, forged_cl_body)}
    _assert_dual_auditors_refuse(tmp_path, json.dumps(forged_cl, sort_keys=True), "forged_cl_recomputed")
    ok_cl, errs_cl = verify_compounding_loop_receipt(forged_cl)
    assert not ok_cl and len(errs_cl) >= 3

    # 3. Strict max_koopman_dim validation refuses 0, negative, bool, float (unwalled upper bound!)
    nl_7 = NonlinearBitTraceModel("gf2_nonlinear_anf", 7, 2, (1, 0, 0, 0, 0, 0, 1), (3, 64), 30, 6, True)
    for bad_dim in (0, -5, True, 10.5):
        with pytest.raises(CrossWaveBridgeError):
            lift_nonlinear_bit_trace_to_vlkc(
                nl_7,
                capsule_id="bad-dim",
                source_space_id="vl-e://test",
                source_sha256=zero64,
                source_byte_len=36,
                max_koopman_dim=bad_dim,  # type: ignore[arg-type]
            )
    # Unwalled max_koopman_dim=1024 (> old 512 ceiling) is accepted cleanly
    _, _, meta_7_unwalled = lift_nonlinear_bit_trace_to_vlkc(
        nl_7,
        capsule_id="unwalled-dim-1024",
        source_space_id="vl-e://test",
        source_sha256=zero64,
        source_byte_len=36,
        max_koopman_dim=1024,
    )
    assert meta_7_unwalled["koopman_basis_dim"] == 84

    # 4. Multi-word (2-word, 84-D) 7-bit nonlinear NFSR Koopman lift + 3-way Python/Rust/WASM parity
    cap_7, bi_7, meta_7 = lift_nonlinear_bit_trace_to_vlkc(
        nl_7, capsule_id="nl-7bit-2word", source_space_id="vl-e://test/7bit", source_sha256=zero64, source_byte_len=36
    )
    assert meta_7["koopman_basis_dim"] == 84 and meta_7["vlkc_n_words"] == 2
    p7 = verify_cross_interpreter_parity(cap_7, 500 - bi_7, include_wasm=True)
    assert p7["interpreters_verified"] == ["python", "rust", "wasm"]
    assert (int(p7["next_capsule"]["state"]["words_dec"][0], 10) & 1) == nl_7.evaluate(500)

    # 5. Constant-term nonlinear NFSR (0, 1, 6, 8) discovery + Koopman lift parity
    tr_const = _generate_nfsr_trace((0, 0, 0, 0), (0, 1, 6, 8), 45)
    m_const = infer_nonlinear_bit_trace(tr_const, holdout=6, max_order=4, max_degree=2)
    assert m_const is not None and 0 in m_const.anf_monomials
    cap_c, bi_c, _ = lift_nonlinear_bit_trace_to_vlkc(
        m_const, capsule_id="nl-const", source_space_id="vl-e://test/const", source_sha256=zero64, source_byte_len=45
    )
    pc = verify_cross_interpreter_parity(cap_c, 1000 - bi_c, include_wasm=True)
    assert (int(pc["next_capsule"]["state"]["words_dec"][0], 10) & 1) == m_const.evaluate(1000)


def test_stage20_cegis_proposer_pagination_with_three_plus_binary_skills() -> None:
    """Having >= 3 binary skills in library (3x3 = 9 > 8) must paginate across rounds without starving later pairs or atomics."""
    from adapters.ecosystem_bridge.compounding_loop import (
        CompiledSkillCartridge,
        DomainCycleSpec,
        _run_q16_cegis_synthesis,
    )
    if str(WORKSPACE_ROOT / "temp-main") not in sys.path:
        sys.path.insert(0, str(WORKSPACE_ROOT / "temp-main"))
    from tempsynth.q16 import Q16_SCALE, Q16Layer, Q16Network

    def _dummy_cart(domain: str, net: Q16Network, slot: int) -> CompiledSkillCartridge:
        return CompiledSkillCartridge(
            domain=domain, cycle_index=slot + 1, slot_index=slot, q16_network=net,
            vdna_artifact=None, cross_wave_receipt={}, vip_genome_cert={}, gtnd_delta_record={},
            expected_adapted_embedding_q16=(), truth_table_cases=(), cartridge_digest="0" * 64,
        )

    net_or = Q16Network(2, (Q16Layer(((Q16_SCALE, Q16_SCALE),), (-32768,), "step"),), name="or")
    net_and = Q16Network(2, (Q16Layer(((Q16_SCALE, Q16_SCALE),), (-98304,), "step"),), name="and")
    net_xor = Q16Network(
        2,
        (
            Q16Layer(((Q16_SCALE, Q16_SCALE), (Q16_SCALE, Q16_SCALE)), (-32768, -98304), "step"),
            Q16Layer(((Q16_SCALE, -2 * Q16_SCALE),), (-32768,), "step"),
        ),
        name="xor",
    )
    # Place target composition (xor -> and) at index 7 (past round-1 quota=4) AND test atomic 3-AND!
    lib = {
        "s_or": _dummy_cart("s_or", net_or, 0),
        "s_and": _dummy_cart("s_and", net_and, 1),
        "s_xor": _dummy_cart("s_xor", net_xor, 2),
    }
    spec_comp = DomainCycleSpec(
        cycle_index=9, domain="paginated_xor_and", adversarial_kind=None, input_bits=3,
        oracle_fn=lambda xs: (xs[0] ^ xs[1]) & xs[2], bit_trace=(0, 1) * 16,
        constraint_coefficients=((1, 0),), constraint_rhs=(1,), sv_prime=5,
        sv_obs_rows=((1, 0, 0),), sv_required_rows=((1, 0, 0),), horizon_index=100,
    )
    res_comp = _run_q16_cegis_synthesis(spec_comp, lib, max_rounds=3, max_candidates_per_round=8)
    assert res_comp["solved"] is True
    assert res_comp["accepted_candidate_id"] == "lib-s_xor-s_and-r2"
    assert res_comp["rounds_used"] == 3  # round 0 (init) + round 1 + round 2 (paginated hit!)

    spec_atom = DomainCycleSpec(
        cycle_index=10, domain="atomic_3and_unstarved", adversarial_kind=None, input_bits=3,
        oracle_fn=lambda xs: xs[0] & xs[1] & xs[2], bit_trace=(0, 1) * 16,
        constraint_coefficients=((1, 0),), constraint_rhs=(1,), sv_prime=5,
        sv_obs_rows=((1, 0, 0),), sv_required_rows=((1, 0, 0),), horizon_index=100,
    )
    res_atom = _run_q16_cegis_synthesis(spec_atom, lib, max_rounds=3, max_candidates_per_round=8)
    assert res_atom["solved"] is True
    assert res_atom["accepted_candidate_id"] == "atom-and-r1"
    assert res_atom["rounds_used"] == 2  # round 0 (init) + round 1 (unstarved atomic hit!)
