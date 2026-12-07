"""Stage 16 Pillar 4 Tests: 23-Schema Zero-Import Standalone Auditors (`vl.workbench-session.v1` + `vl.obstruction-route.v1`)."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

from vl.canonical import canonical_bytes, domain_digest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PY = WORKSPACE_ROOT / "verifiers" / "audit.py"
AUDIT_MJS = WORKSPACE_ROOT / "verifiers" / "audit.mjs"


def _load_audit_py_module() -> Any:
    spec = importlib.util.spec_from_file_location("vl_stage16_standalone_audit", AUDIT_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

EXPECTED_23_SCHEMAS: frozenset[str] = frozenset(
    {
        "vl.continuity-bundle.v1",
        "vl.rewrite-proof.v1",
        "vl.sheaf-bundle.v1",
        "vl.snc-capsule.v1",
        "vl.koopman-bundle.v1",
        "vl.pfg001-flow.v1",
        "vl.vi-consensus.v1",
        "vl.precision-enclosure.v1",
        "vl.symplectic-ray.v1",
        "vl.lift-receipt.v1",
        "vl.model-state-snapshot.v2",
        "vl.procedural-model-genome.v1",
        "vl.key-state-capsule.v1",
        "vl.path-compute-receipt.v1",
        "vl.gcpu-relay.v1",
        "vl.workspace-coherence.v1",
        "vl.hardware-realizer.v1",
        "vl.fleet-dispatch.v1",
        "vl.eg2-fleet-expansion.v1",
        "vl.fab16m-mesh.v1",
        "vl.vllang-execution.v1",
        "vl.workbench-session.v1",
        "vl.obstruction-route.v1",
    }
)


def _run_audit_py_raw(
    tmp_path: Path, raw_text: str, name: str = "bundle.json"
) -> subprocess.CompletedProcess[str]:
    p = tmp_path / name
    p.write_text(raw_text, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(AUDIT_PY), "--bundle", str(p)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _run_audit_mjs_raw(
    tmp_path: Path, raw_text: str, name: str = "bundle.json"
) -> subprocess.CompletedProcess[str]:
    p = tmp_path / name
    p.write_text(raw_text, encoding="utf-8")
    return subprocess.run(
        ["node", str(AUDIT_MJS), "--bundle", str(p)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _run_audit_py_bundle(
    tmp_path: Path, bundle: dict[str, Any], name: str = "bundle.json"
) -> subprocess.CompletedProcess[str]:
    return _run_audit_py_raw(tmp_path, json.dumps(bundle, sort_keys=True, allow_nan=False), name)


def _run_audit_mjs_bundle(
    tmp_path: Path, bundle: dict[str, Any], name: str = "bundle.json"
) -> subprocess.CompletedProcess[str]:
    return _run_audit_mjs_raw(tmp_path, json.dumps(bundle, sort_keys=True, allow_nan=False), name)


def _assert_both_pass_identical(
    tmp_path: Path, bundle: dict[str, Any], tag: str
) -> dict[str, Any]:
    py_p = _run_audit_py_bundle(tmp_path, bundle, f"{tag}_py.json")
    js_p = _run_audit_mjs_bundle(tmp_path, bundle, f"{tag}_js.json")
    assert py_p.returncode == 0, f"audit.py failed on {tag}: {py_p.stderr or py_p.stdout}"
    assert js_p.returncode == 0, f"audit.mjs failed on {tag}: {js_p.stderr or js_p.stdout}"
    py_out = json.loads(py_p.stdout)
    js_out = json.loads(js_p.stdout)
    assert py_out["status"] == "PASS"
    assert py_out == js_out
    assert json.dumps(py_out, sort_keys=True) == json.dumps(js_out, sort_keys=True)
    return py_out


def _assert_both_fail_closed(tmp_path: Path, bundle: dict[str, Any], tag: str) -> None:
    py_p = _run_audit_py_bundle(tmp_path, bundle, f"bad_{tag}_py.json")
    js_p = _run_audit_mjs_bundle(tmp_path, bundle, f"bad_{tag}_js.json")
    assert py_p.returncode != 0, f"audit.py unexpectedly accepted {tag}"
    assert js_p.returncode != 0, f"audit.mjs unexpectedly accepted {tag}"


def _make_valid_workbench_session_receipt(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "admission_mode": "transition_congruent",
        "calibrator_observations": 7,
        "freshness_policy": "current",
        "implication_edges": 4,
        "journal_frame_count": 15,
        "journal_head_digest": "a" * 64,
        "lineage_generation": 3,
        "lineage_verified": True,
        "mounted_handle_count": 3,
        "operations_committed": 5,
        "operations_published": 4,
        "schema": "vl.workbench-session.v1",
        "session_id": "wb-stage16-demo",
        "strong_pin_count": 2,
    }
    body.update(overrides)
    return {**body, "receipt_digest": domain_digest("vl.workbench-session.v1", body)}


def _make_valid_obstruction_route_receipt(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "calibrator_score_ppm": 1_325_000,
        "coupling_order_kappa": 2,
        "domain_kind": "sat_cnf",
        "global_rank_or_backdoor": 4,
        "independent_verified": True,
        "local_h1_blind": True,
        "problem_digest": "b" * 64,
        "qstar_promoted": True,
        "route_id": "route-stage16-demo",
        "schema": "vl.obstruction-route.v1",
        "solver_backend": "delsarte_krawtchouk",
        "source_pin_digest": "a" * 64,
        "stratification": "obstruction_certified",
        "verdict": "UNSAT",
        "witness_digest": "c" * 64,
    }
    body.update(overrides)
    return {**body, "receipt_digest": domain_digest("vl.obstruction-route.v1", body)}


def test_auditors_zero_external_imports_and_23_schema_dispatch() -> None:
    """Static guard: ZERO external imports in audit.py/audit.mjs and exact 23-schema dispatch parity."""
    py_src = AUDIT_PY.read_text(encoding="utf-8")
    tree = ast.parse(py_src)
    stdlib = sys.stdlib_module_names
    forbidden_roots = {"vl", "vl_core", "adapters", "filevisor", "algosolve", "numpy", "scipy", "torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in stdlib, f"audit.py imports non-stdlib module {alias.name!r}"
                assert root not in forbidden_roots
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "audit.py must not use relative imports"
            assert node.module is not None
            root = node.module.split(".")[0]
            assert root in stdlib, f"audit.py imports non-stdlib module {node.module!r}"
            assert root not in forbidden_roots

    mjs_src = AUDIT_MJS.read_text(encoding="utf-8")
    mjs_imports = re.findall(r'^\s*import\s+.*?from\s+["\']([^"\']+)["\']', mjs_src, flags=re.MULTILINE)
    assert len(mjs_imports) > 0
    for mod in mjs_imports:
        assert mod.startswith("node:"), f"audit.mjs imports non-builtin module {mod!r}"
    assert re.search(r"\brequire\s*\(", mjs_src) is None

    # Exact 23-schema dispatch set in BOTH audit.py `main()` and audit.mjs `auditAnyBundle()`
    py_main_src = py_src[py_src.index("def main(") :]
    py_schemas = set(re.findall(r'schema == "(vl\.[^"]+)"', py_main_src))
    mjs_switch_src = mjs_src[mjs_src.index("export function auditAnyBundle(") : mjs_src.index("const isMain")]
    mjs_schemas = set(re.findall(r'case "(vl\.[^"]+)":', mjs_switch_src))

    assert len(EXPECTED_23_SCHEMAS) == 23
    assert py_schemas == EXPECTED_23_SCHEMAS
    assert mjs_schemas == EXPECTED_23_SCHEMAS


def test_selftest_23_schemas_py_and_mjs_parity() -> None:
    """Both `audit.py --selftest` and `audit.mjs --selftest` PASS with identical stage16_checks."""
    py_proc = subprocess.run(
        [sys.executable, str(AUDIT_PY), "--selftest"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert py_proc.returncode == 0, py_proc.stderr or py_proc.stdout
    py_res = json.loads(py_proc.stdout)
    assert py_res["status"] == "PASS"
    assert py_res["stage16_checks"] >= 40

    js_proc = subprocess.run(
        ["node", str(AUDIT_MJS), "--selftest"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert js_proc.returncode == 0, js_proc.stderr or js_proc.stdout
    js_res = json.loads(js_proc.stdout)
    assert js_res["status"] == "PASS"
    for key in (
        "stage56_checks",
        "stage7_checks",
        "stage9_checks",
        "stage11_checks",
        "stage12_checks",
        "stage13_checks",
        "stage14_checks",
        "stage15_checks",
        "stage16_checks",
    ):
        assert py_res[key] == js_res[key], f"Selftest count mismatch on {key}: py={py_res[key]} js={js_res[key]}"


def test_workbench_session_schema_parity_and_tamper_refusal(tmp_path: Path) -> None:
    """Bit-identical Python/Node audit parity on `vl.workbench-session.v1` + fail-closed tamper controls."""
    valid_variants = [
        ("ws_default", _make_valid_workbench_session_receipt()),
        (
            "ws_task_sufficient_snapshot",
            _make_valid_workbench_session_receipt(
                admission_mode="task_sufficient",
                freshness_policy="snapshot",
                mounted_handle_count=4,
                strong_pin_count=4,
                operations_committed=3,
                operations_published=3,
            ),
        ),
        (
            "ws_refused_zero",
            _make_valid_workbench_session_receipt(
                admission_mode="refused",
                calibrator_observations=0,
                freshness_policy="snapshot",
                implication_edges=0,
                journal_frame_count=0,
                journal_head_digest="0" * 64,
                lineage_generation=0,
                lineage_verified=False,
                mounted_handle_count=0,
                operations_committed=0,
                operations_published=0,
                strong_pin_count=0,
            ),
        ),
    ]
    audit_py_mod = _load_audit_py_module()
    for tag, doc in valid_variants:
        assert len(doc) == 15
        assert all(type(v) is not float for v in doc.values())
        # Verify canonical-metadata-v1 zero-float byte encoding passes standalone audit
        raw = canonical_bytes(doc) + b"\n"
        parsed_v1, _ = audit_py_mod.audit_canonical_metadata_v1(raw)
        assert parsed_v1 == doc
        out = _assert_both_pass_identical(tmp_path, doc, tag)
        assert out["receipt_digest"] == doc["receipt_digest"]
        assert out["session_id"] == doc["session_id"]

    valid = valid_variants[0][1]

    bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("ws_bad_digest", {**valid, "receipt_digest": "0" * 64}),
        ("ws_extra_key", {**valid, "extra_field": 1}),
        ("ws_missing_key", {k: v for k, v in valid.items() if k != "strong_pin_count"}),
        ("ws_empty_session_id", _make_valid_workbench_session_receipt(session_id="")),
        ("ws_blank_session_id", _make_valid_workbench_session_receipt(session_id="   ")),
        ("ws_neg_lineage_gen", _make_valid_workbench_session_receipt(lineage_generation=-1)),
        ("ws_unsafe_int_gen", _make_valid_workbench_session_receipt(lineage_generation=(1 << 53))),
        ("ws_neg_journal_frames", _make_valid_workbench_session_receipt(journal_frame_count=-1)),
        ("ws_bad_journal_hex", _make_valid_workbench_session_receipt(journal_head_digest="xyz")),
        ("ws_upper_journal_hex", _make_valid_workbench_session_receipt(journal_head_digest="A" * 64)),
        ("ws_neg_mounted", _make_valid_workbench_session_receipt(mounted_handle_count=-1, strong_pin_count=0)),
        ("ws_strong_gt_mounted", _make_valid_workbench_session_receipt(mounted_handle_count=2, strong_pin_count=3)),
        ("ws_neg_strong_pin", _make_valid_workbench_session_receipt(strong_pin_count=-1)),
        ("ws_neg_ops_committed", _make_valid_workbench_session_receipt(operations_committed=-1, operations_published=0)),
        ("ws_pub_gt_committed", _make_valid_workbench_session_receipt(operations_committed=3, operations_published=4)),
        ("ws_neg_ops_published", _make_valid_workbench_session_receipt(operations_published=-1)),
        ("ws_bogus_admission", _make_valid_workbench_session_receipt(admission_mode="admitted")),
        ("ws_bogus_freshness", _make_valid_workbench_session_receipt(freshness_policy="cached")),
        ("ws_neg_calibrator_obs", _make_valid_workbench_session_receipt(calibrator_observations=-1)),
        ("ws_neg_implication_edges", _make_valid_workbench_session_receipt(implication_edges=-1)),
        ("ws_nonbool_verified_int", _make_valid_workbench_session_receipt(lineage_verified=1)),
        ("ws_nonbool_verified_str", _make_valid_workbench_session_receipt(lineage_verified="true")),
        ("ws_bool_as_int_ops", _make_valid_workbench_session_receipt(operations_committed=True, operations_published=False)),
        ("ws_float_calibrator", _make_valid_workbench_session_receipt(calibrator_observations=7.5)),
        ("ws_float_implications", _make_valid_workbench_session_receipt(implication_edges=4.25)),
    ]
    for tag, bad_doc in bad_cases:
        _assert_both_fail_closed(tmp_path, bad_doc, tag)

    # Zero-float & no-negative-zero strictness: even `7.0`, `4e0`, `-0` MUST fail in BOTH auditors
    raw_valid = json.dumps(valid, sort_keys=True)
    raw_zero = json.dumps(valid_variants[2][1], sort_keys=True)
    for label, orig, raw_bad in (
        ("ws_raw_float_dot_zero", raw_valid, raw_valid.replace('"calibrator_observations": 7', '"calibrator_observations": 7.0')),
        ("ws_raw_float_exp", raw_valid, raw_valid.replace('"implication_edges": 4', '"implication_edges": 4e0')),
        ("ws_raw_neg_zero", raw_zero, raw_zero.replace('"calibrator_observations": 0', '"calibrator_observations": -0')),
    ):
        assert raw_bad != orig
        assert _run_audit_py_raw(tmp_path, raw_bad, f"{label}_py.json").returncode != 0
        assert _run_audit_mjs_raw(tmp_path, raw_bad, f"{label}_js.json").returncode != 0


def test_obstruction_route_schema_parity_and_tamper_refusal(tmp_path: Path) -> None:
    """Bit-identical Python/Node audit parity on `vl.obstruction-route.v1` + fail-closed tamper controls."""
    valid_variants = [
        ("or_sat_unsat_krawtchouk", _make_valid_obstruction_route_receipt()),
        (
            "or_csp_sat_navigated",
            _make_valid_obstruction_route_receipt(
                domain_kind="csp",
                stratification="navigated_p",
                verdict="SAT",
                solver_backend="algosolve_radial_ball",
                independent_verified=True,
                qstar_promoted=False,
                coupling_order_kappa=1,
                local_h1_blind=False,
                global_rank_or_backdoor=0,
                calibrator_score_ppm=500_000,
            ),
        ),
        (
            "or_bqp_obstructed_blind",
            _make_valid_obstruction_route_receipt(
                domain_kind="bqp_circuit",
                stratification="obstruction_certified",
                verdict="OBSTRUCTED",
                solver_backend="hankel_q_sqrt2",
                independent_verified=True,
                qstar_promoted=True,
                coupling_order_kappa=3,
                local_h1_blind=True,
                global_rank_or_backdoor=16,
                calibrator_score_ppm=2_400_000,
            ),
        ),
        (
            "or_affine_exact_quotient",
            _make_valid_obstruction_route_receipt(
                domain_kind="affine_ground",
                stratification="quotient_reduced",
                verdict="EXACT",
                solver_backend="gf2_rref_exact",
                independent_verified=True,
                qstar_promoted=True,
                coupling_order_kappa=1,
                local_h1_blind=False,
                global_rank_or_backdoor=8,
                calibrator_score_ppm=100_000,
            ),
        ),
        (
            "or_unknown_unverified",
            _make_valid_obstruction_route_receipt(
                domain_kind="bqp_circuit",
                stratification="indeterminate",
                verdict="UNKNOWN",
                solver_backend="chp_stabilizer",
                independent_verified=False,
                qstar_promoted=False,
                coupling_order_kappa=1,
                local_h1_blind=False,
                global_rank_or_backdoor=0,
                calibrator_score_ppm=0,
            ),
        ),
    ]
    audit_py_mod = _load_audit_py_module()
    for tag, doc in valid_variants:
        assert len(doc) == 16
        assert all(type(v) is not float for v in doc.values())
        raw = canonical_bytes(doc) + b"\n"
        parsed_v1, _ = audit_py_mod.audit_canonical_metadata_v1(raw)
        assert parsed_v1 == doc
        out = _assert_both_pass_identical(tmp_path, doc, tag)
        assert out["receipt_digest"] == doc["receipt_digest"]
        assert out["route_id"] == doc["route_id"]
        assert out["verdict"] == doc["verdict"]

    valid = valid_variants[0][1]

    bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("or_bad_digest", {**valid, "receipt_digest": "0" * 64}),
        ("or_extra_key", {**valid, "extra_field": 1}),
        ("or_missing_key", {k: v for k, v in valid.items() if k != "witness_digest"}),
        ("or_empty_route_id", _make_valid_obstruction_route_receipt(route_id="")),
        ("or_blank_route_id", _make_valid_obstruction_route_receipt(route_id="   ")),
        ("or_bogus_domain_kind", _make_valid_obstruction_route_receipt(domain_kind="neural_heuristic")),
        ("or_bogus_stratification", _make_valid_obstruction_route_receipt(stratification="magic_oracle")),
        ("or_bogus_verdict", _make_valid_obstruction_route_receipt(verdict="LIKELY_SAT")),
        ("or_empty_backend", _make_valid_obstruction_route_receipt(solver_backend="")),
        ("or_blank_backend", _make_valid_obstruction_route_receipt(solver_backend=" \t ")),
        ("or_sat_unverified", _make_valid_obstruction_route_receipt(verdict="SAT", independent_verified=False)),
        ("or_unsat_unverified", _make_valid_obstruction_route_receipt(verdict="UNSAT", independent_verified=False)),
        ("or_exact_unverified", _make_valid_obstruction_route_receipt(verdict="EXACT", independent_verified=False)),
        ("or_obstructed_unverified", _make_valid_obstruction_route_receipt(verdict="OBSTRUCTED", independent_verified=False)),
        ("or_nonbool_verified", _make_valid_obstruction_route_receipt(independent_verified=1)),
        ("or_nonbool_qstar", _make_valid_obstruction_route_receipt(qstar_promoted="true")),
        ("or_kappa_zero", _make_valid_obstruction_route_receipt(coupling_order_kappa=0)),
        ("or_kappa_neg", _make_valid_obstruction_route_receipt(coupling_order_kappa=-2)),
        ("or_kappa_bool", _make_valid_obstruction_route_receipt(coupling_order_kappa=True)),
        ("or_nonbool_h1_blind", _make_valid_obstruction_route_receipt(local_h1_blind=0)),
        ("or_neg_rank", _make_valid_obstruction_route_receipt(global_rank_or_backdoor=-1)),
        ("or_neg_calibrator", _make_valid_obstruction_route_receipt(calibrator_score_ppm=-1)),
        ("or_unsafe_int_calibrator", _make_valid_obstruction_route_receipt(calibrator_score_ppm=(1 << 53))),
        ("or_float_calibrator", _make_valid_obstruction_route_receipt(calibrator_score_ppm=125.5)),
        ("or_float_kappa", _make_valid_obstruction_route_receipt(coupling_order_kappa=2.5)),
        ("or_bad_source_pin", _make_valid_obstruction_route_receipt(source_pin_digest="not-hex")),
        ("or_bad_problem_dg", _make_valid_obstruction_route_receipt(problem_digest="B" * 64)),
        ("or_bad_witness_dg", _make_valid_obstruction_route_receipt(witness_digest="1234")),
    ]
    for tag, bad_doc in bad_cases:
        _assert_both_fail_closed(tmp_path, bad_doc, tag)

    # Zero-float & no-negative-zero strictness: even `2.0`, `4e0`, `-0` MUST fail in BOTH auditors
    raw_valid = json.dumps(valid, sort_keys=True)
    raw_zero = json.dumps(valid_variants[4][1], sort_keys=True)
    for label, orig, raw_bad in (
        ("or_raw_float_dot_zero", raw_valid, raw_valid.replace('"coupling_order_kappa": 2', '"coupling_order_kappa": 2.0')),
        ("or_raw_float_exp", raw_valid, raw_valid.replace('"global_rank_or_backdoor": 4', '"global_rank_or_backdoor": 4e0')),
        ("or_raw_neg_zero", raw_zero, raw_zero.replace('"calibrator_score_ppm": 0', '"calibrator_score_ppm": -0')),
    ):
        assert raw_bad != orig
        assert _run_audit_py_raw(tmp_path, raw_bad, f"{label}_py.json").returncode != 0
        assert _run_audit_mjs_raw(tmp_path, raw_bad, f"{label}_js.json").returncode != 0


def test_real_workbench_session_receipt_dual_audit(tmp_path: Path) -> None:
    """Real `VLWorkbenchSession` receipts pass BOTH `audit.py` and `audit.mjs` bit-identically; tampers fail closed."""
    from vl.session import VLWorkbenchSession, verify_workbench_session_receipt

    audit_py_mod = _load_audit_py_module()
    cnf_file = tmp_path / "real_sample.cnf"
    cnf_file.write_text("p cnf 3 3\n1 2 0\n-1 3 0\n-2 3 0\n", encoding="utf-8")

    session_dir = tmp_path / "wb_session"
    with VLWorkbenchSession.open(session_dir, session_id="stage16-audit-wb") as sess:
        # 1. Pre-checkpoint initial receipt (lineage_generation == 0, lineage_verified == False)
        init_rcpt = sess.emit_receipt()
        ok, errs = verify_workbench_session_receipt(init_rcpt)
        assert ok, errs
        assert init_rcpt["lineage_generation"] == 0
        assert init_rcpt["lineage_verified"] is False
        init_out = _assert_both_pass_identical(tmp_path, init_rcpt, "real_ws_init")
        assert init_out["receipt_digest"] == init_rcpt["receipt_digest"]

        # 2. Mount real local file (strong pin), run committed+published & committed-only ops,
        #    record calibrator telemetry + SGL-001 implications, checkpoint & verify lineage
        handle = sess.mount_handle(cnf_file, handle_id="cnf-main")
        sess.execute_idempotent("solve", "op-published", lambda: {"verdict": "SAT"}, publish=True, handle_ids=[handle.handle_id])
        sess.execute_idempotent("solve", "op-committed", lambda: {"verdict": "SAT"}, publish=False, handle_ids=[handle.handle_id])
        sess.record_calibrator_update("delsarte_krawtchouk", "UNSAT", 1.5, solved=True)
        sess.record_implication(handle.pin_digest, 1, 2, handle_id=handle.handle_id)
        sess.record_implication(handle.pin_digest, 2, 3, handle_id=handle.handle_id)

        ckpt = sess.checkpoint()
        assert ckpt["generation"] == 1
        lin = sess.verify_lineage()
        assert lin["lineage_verified"] is True

        rcpt = sess.emit_receipt()
        ok, errs = verify_workbench_session_receipt(rcpt)
        assert ok, errs
        assert rcpt["lineage_generation"] == 1
        assert rcpt["mounted_handle_count"] == 1
        assert rcpt["strong_pin_count"] == 1
        assert rcpt["operations_committed"] == 2
        assert rcpt["operations_published"] == 1
        assert rcpt["calibrator_observations"] == 1
        assert rcpt["implication_edges"] == 2
        assert rcpt["lineage_verified"] is True

        parsed_v1, _ = audit_py_mod.audit_canonical_metadata_v1(canonical_bytes(rcpt) + b"\n")
        assert parsed_v1 == rcpt
        audited = _assert_both_pass_identical(tmp_path, rcpt, "real_ws_sealed")
        assert audited["receipt_digest"] == rcpt["receipt_digest"]
        assert audited["operations_committed"] == 2
        assert audited["operations_published"] == 1
        assert audited["strong_pin_count"] == 1

    # 3. Resume from disk and re-audit resumed receipt bit-identically
    with VLWorkbenchSession.resume(session_dir) as resumed:
        res_rcpt = resumed.emit_receipt()
        ok, errs = verify_workbench_session_receipt(res_rcpt)
        assert ok, errs
        res_out = _assert_both_pass_identical(tmp_path, res_rcpt, "real_ws_resumed")
        assert res_out["lineage_generation"] == 1
        assert res_out["lineage_verified"] is True

    # 4. Tampered & re-digested invariant violations derived from the REAL receipt MUST fail closed in BOTH auditors
    def _resign_ws(**overrides: Any) -> dict[str, Any]:
        b = {k: v for k, v in rcpt.items() if k != "receipt_digest"}
        b.update(overrides)
        return {**b, "receipt_digest": domain_digest("vl.workbench-session.v1", b)}

    for tag, bad in (
        ("real_ws_tamper_dg", {**rcpt, "receipt_digest": "f" * 64}),
        ("real_ws_pub_gt_comm", _resign_ws(operations_published=3, operations_committed=2)),
        ("real_ws_strong_gt_mounted", _resign_ws(strong_pin_count=2, mounted_handle_count=1)),
        ("real_ws_float_cal", _resign_ws(calibrator_observations=1.5)),
    ):
        _assert_both_fail_closed(tmp_path, bad, tag)


def test_real_qstar_obstruction_route_receipts_dual_audit(tmp_path: Path) -> None:
    """Real `QStarNavigator` receipts across SAT/UNSAT/BQP/Affine domains pass BOTH auditors bit-identically."""
    from adapters.algosolve_bridge import (
        QStarNavigator,
        generate_php_cnf,
        generate_xor_sat_cnf,
        make_brickwork_8q_circuit,
        make_interleaved_64q_clifford_t_circuit,
        verify_obstruction_route_receipt,
    )

    audit_py_mod = _load_audit_py_module()
    nav = QStarNavigator()

    # 1. Real PHP(4,3) UNSAT via Delsarte-Krawtchouk dual refutation
    php_vars, php_clauses = generate_php_cnf(4, 3)
    php_res = nav.navigate_sat(php_vars, php_clauses, route_id="real-php43-unsat")
    assert php_res.verdict == "UNSAT"
    assert php_res.independent_verified is True
    assert php_res.qstar_promoted is True

    # 2. Real XOR-SAT satisfiable CNF via exact GF(2) RREF
    xor_vars, xor_clauses = generate_xor_sat_cnf(
        4,
        [
            ([1, 2], 1),
            ([2, 3], 0),
            ([3, 4], 1),
            ([1, 4], 0),
        ],
    )
    xor_res = nav.navigate_sat(xor_vars, xor_clauses, route_id="real-xorsat-sat")
    assert xor_res.verdict == "SAT"
    assert xor_res.independent_verified is True

    # 3. Real 64-qubit interleaved Clifford+T collapsed by ZX H-frame + CHP stabilizer sim
    gates_64q = make_interleaved_64q_clifford_t_circuit(64)
    bqp64_res = nav.navigate_bqp(64, gates_64q, name="interleaved_64q", route_id="real-bqp-64q")
    assert bqp64_res.domain_kind == "bqp_circuit"
    assert bqp64_res.verdict == "EXACT"
    assert bqp64_res.independent_verified is True

    # 4. Real 8-qubit brickwork circuit exposing local H^1=0 blindness + global Q(sqrt(2)) Hankel rank wall
    gates_8q = make_brickwork_8q_circuit(layers=4)
    bqp8_res = nav.navigate_bqp(8, gates_8q, name="brickwork_8q", route_id="real-bqp-8q", rank_budget=4)
    assert bqp8_res.domain_kind == "bqp_circuit"
    assert bqp8_res.local_h1_blind is True
    assert bqp8_res.coupling_order_kappa >= 2
    assert bqp8_res.independent_verified is True

    # 5. Real VLMath.Core.BinaryAffineCertificate quotient ground
    aff_res = nav.navigate_affine_ground(
        n_bits=4,
        action_matrices={"a": [0b0010, 0b0001, 0b1000, 0b0100]},
        action_offsets={"a": 0},
        observer_rows=[0b0011],
        route_id="real-affine-ground",
    )
    assert aff_res.domain_kind == "affine_ground"
    assert aff_res.verdict == "EXACT"
    assert aff_res.independent_verified is True

    for tag, res in (
        ("real_or_php", php_res),
        ("real_or_xorsat", xor_res),
        ("real_or_bqp64", bqp64_res),
        ("real_or_bqp8", bqp8_res),
        ("real_or_affine", aff_res),
    ):
        rcpt = res.receipt
        ok, errs = verify_obstruction_route_receipt(rcpt)
        assert ok, f"{tag}: {errs}"
        parsed_v1, _ = audit_py_mod.audit_canonical_metadata_v1(canonical_bytes(rcpt) + b"\n")
        assert parsed_v1 == rcpt
        audited = _assert_both_pass_identical(tmp_path, rcpt, tag)
        assert audited["receipt_digest"] == rcpt["receipt_digest"]
        assert audited["verdict"] == rcpt["verdict"]
        assert audited["domain_kind"] == rcpt["domain_kind"]

    # Tampered & re-digested invariant violations derived from the REAL PHP UNSAT receipt MUST fail closed
    base_rcpt = php_res.receipt

    def _resign_or(**overrides: Any) -> dict[str, Any]:
        b = {k: v for k, v in base_rcpt.items() if k != "receipt_digest"}
        b.update(overrides)
        return {**b, "receipt_digest": domain_digest("vl.obstruction-route.v1", b)}

    for tag, bad in (
        ("real_or_tamper_dg", {**base_rcpt, "receipt_digest": "e" * 64}),
        ("real_or_unsat_unverified", _resign_or(verdict="UNSAT", independent_verified=False)),
        ("real_or_kappa_zero", _resign_or(coupling_order_kappa=0)),
        ("real_or_float_score", _resign_or(calibrator_score_ppm=1_000_000.5)),
    ):
        _assert_both_fail_closed(tmp_path, bad, tag)

