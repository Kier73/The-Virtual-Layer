"""Stage 15 Pillar 4 Tests: 21-Schema Zero-Import Auditors (`vl.vllang-execution.v1`) & VLDaemon `/v1/vllang/run`."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

from vl.authority import AuthorityRefusedError
from vl.canonical import domain_digest
from vl.daemon import MAX_VLLANG_SOURCE_BYTES, VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime
from vl.ir import VLRouterError

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PY = WORKSPACE_ROOT / "verifiers" / "audit.py"
AUDIT_MJS = WORKSPACE_ROOT / "verifiers" / "audit.mjs"

FIVE_STMT_VLLANG_PROGRAM = """\
// Stage 15 end-to-end 5-statement VL-Lang program
ground g0 := mount("hf://vl-procedural/demo") ⊕ lora_online(rank: 4, mrl: [64, 128])
locus  l0 := fab16m.route(g0, query: "verify sheaf cohomology", mrl: 64 -> 128, top_k: 4)
exec   e0 := l0 |> dispatch(rust_native | python_exact) |> fold(softmax_monoid)
cert   c0 := sheaf.H1(e0) == 0 ? commit(g0) : expand_rank(g0, witness: sheaf.fredholm(e0))
lower  k0 := intent(c0, proj: parity_moore) -> { vlkc, wasm, verilog_rtl }
"""


def _run_audit_py_bundle(tmp_path: Path, bundle: dict[str, Any], name: str = "bundle.json") -> subprocess.CompletedProcess[str]:
    p = tmp_path / name
    p.write_text(json.dumps(bundle, sort_keys=True), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(AUDIT_PY), "--bundle", str(p)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _run_audit_mjs_bundle(tmp_path: Path, bundle: dict[str, Any], name: str = "bundle.json") -> subprocess.CompletedProcess[str]:
    p = tmp_path / name
    p.write_text(json.dumps(bundle, sort_keys=True), encoding="utf-8")
    return subprocess.run(
        ["node", str(AUDIT_MJS), "--bundle", str(p)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _make_valid_vllang_receipt(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "bit_identical": True,
        "causal_ticks": 8,
        "energy_ratio_ppm": 9_500,
        "idle_wakes_avoided": 992,
        "lowered_targets": ["verilog_rtl", "vlkc", "wasm"],
        "morphogenesis_triggered": True,
        "output_digest": "b" * 64,
        "program_sha256": "a" * 64,
        "rank_expanded": True,
        "routed_locus_count": 4,
        "schema": "vl.vllang-execution.v1",
        "sheaf_h1_after": 0,
        "sheaf_h1_before": 1,
        "stages_executed": ["ground", "locus", "exec", "cert", "lower"],
        "statement_count": 5,
    }
    body.update(overrides)
    return {**body, "receipt_digest": domain_digest("vl.vllang-execution.v1", body)}


def test_auditors_have_zero_external_imports() -> None:
    """Verify both `verifiers/audit.py` and `verifiers/audit.mjs` have zero external/project imports."""
    tree = ast.parse(AUDIT_PY.read_text(encoding="utf-8"))
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in stdlib, f"audit.py imports non-stdlib module {alias.name!r}"
                assert root not in ("vl", "vl_core", "adapters")
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "audit.py must not use relative imports"
            assert node.module is not None
            root = node.module.split(".")[0]
            assert root in stdlib, f"audit.py imports non-stdlib module {node.module!r}"
            assert root not in ("vl", "vl_core", "adapters")

    mjs_src = AUDIT_MJS.read_text(encoding="utf-8")
    mjs_imports = re.findall(r'^\s*import\s+.*?from\s+["\']([^"\']+)["\']', mjs_src, flags=re.MULTILINE)
    assert len(mjs_imports) > 0
    for mod in mjs_imports:
        assert mod.startswith("node:"), f"audit.mjs imports non-builtin module {mod!r}"


def test_selftest_21_schemas_py_and_mjs() -> None:
    """Both `audit.py --selftest` and `audit.mjs --selftest` PASS with Stage 15 checks."""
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
    assert py_res["stage15_checks"] >= 19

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
    assert js_res["stage15_checks"] == py_res["stage15_checks"]


def test_vllang_schema_py_mjs_parity_and_tamper_rejection(tmp_path: Path) -> None:
    """Bit-identical Python/Node audit parity on valid `vl.vllang-execution.v1` + fail-closed tamper controls."""
    valid = _make_valid_vllang_receipt()
    py_ok = _run_audit_py_bundle(tmp_path, valid, "valid.json")
    js_ok = _run_audit_mjs_bundle(tmp_path, valid, "valid.json")
    assert py_ok.returncode == 0, py_ok.stderr or py_ok.stdout
    assert js_ok.returncode == 0, js_ok.stderr or js_ok.stdout
    py_out = json.loads(py_ok.stdout)
    js_out = json.loads(js_ok.stdout)
    assert py_out["status"] == "PASS"
    assert py_out == js_out
    assert json.dumps(py_out, sort_keys=True) == json.dumps(js_out, sort_keys=True)

    # Also valid with empty lowered_targets when no `lower` stage was executed
    no_lower = _make_valid_vllang_receipt(
        statement_count=1,
        stages_executed=["ground"],
        routed_locus_count=0,
        sheaf_h1_before=0,
        sheaf_h1_after=0,
        rank_expanded=False,
        morphogenesis_triggered=False,
        lowered_targets=[],
        causal_ticks=0,
        idle_wakes_avoided=0,
        energy_ratio_ppm=1_000_000,
    )
    py_nl = _run_audit_py_bundle(tmp_path, no_lower, "no_lower.json")
    js_nl = _run_audit_mjs_bundle(tmp_path, no_lower, "no_lower.json")
    assert py_nl.returncode == 0, py_nl.stderr
    assert js_nl.returncode == 0, js_nl.stderr
    assert json.loads(py_nl.stdout) == json.loads(js_nl.stdout)

    # Negative / tampered controls must fail closed in BOTH auditors
    bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("bad_digest", {**valid, "receipt_digest": "0" * 64}),
        ("extra_key", {**valid, "extra_field": 1}),
        ("missing_key", {k: v for k, v in valid.items() if k != "causal_ticks"}),
        ("zero_statements", _make_valid_vllang_receipt(statement_count=0)),
        ("empty_stages", _make_valid_vllang_receipt(stages_executed=[])),
        ("bogus_stage", _make_valid_vllang_receipt(stages_executed=["ground", "teleport"])),
        ("neg_routed", _make_valid_vllang_receipt(routed_locus_count=-1)),
        ("neg_h1_before", _make_valid_vllang_receipt(sheaf_h1_before=-1)),
        ("neg_h1_after", _make_valid_vllang_receipt(sheaf_h1_after=-1)),
        ("nonbool_rank", _make_valid_vllang_receipt(rank_expanded=1)),
        ("nonbool_morph", _make_valid_vllang_receipt(morphogenesis_triggered="true")),
        ("unsorted_targets", _make_valid_vllang_receipt(lowered_targets=["wasm", "vlkc"])),
        ("bogus_target", _make_valid_vllang_receipt(lowered_targets=["fpga_bitstream"])),
        ("bit_identical_false", _make_valid_vllang_receipt(bit_identical=False)),
        ("neg_causal_ticks", _make_valid_vllang_receipt(causal_ticks=-1)),
        ("neg_idle_wakes", _make_valid_vllang_receipt(idle_wakes_avoided=-1)),
        ("energy_above_max", _make_valid_vllang_receipt(energy_ratio_ppm=1_000_001)),
        ("energy_float", _make_valid_vllang_receipt(energy_ratio_ppm=12.5)),
        ("bad_prog_sha", _make_valid_vllang_receipt(program_sha256="xyz")),
        ("bad_out_digest", _make_valid_vllang_receipt(output_digest="xyz")),
    ]
    for label, bad_doc in bad_cases:
        py_r = _run_audit_py_bundle(tmp_path, bad_doc, f"bad_{label}.json")
        js_r = _run_audit_mjs_bundle(tmp_path, bad_doc, f"bad_{label}.json")
        assert py_r.returncode != 0, f"audit.py unexpectedly accepted {label}"
        assert js_r.returncode != 0, f"audit.mjs unexpectedly accepted {label}"


def test_daemon_vllang_run_live_and_guards(tmp_path: Path) -> None:
    """Execute a real 5-statement VL-Lang program over live VLDaemonHTTPServer and audit bit-identically."""
    token = "stage15-vllang-bearer-secret"
    runtime = VLDaemonRuntime(tmp_path / "daemon_data")
    server = VLDaemonHTTPServer(runtime, host="127.0.0.1", port=0, auth_token=token)
    base_url = server.start_background()
    try:
        # 1. HTTP 401 guards: missing and invalid Bearer tokens must be refused
        no_auth = VLDaemonClient(base_url, auth_token=None)
        with pytest.raises(AuthorityRefusedError, match="HTTP 401"):
            no_auth.vllang_run(FIVE_STMT_VLLANG_PROGRAM)

        bad_auth = VLDaemonClient(base_url, auth_token="wrong-token")
        with pytest.raises(AuthorityRefusedError, match="HTTP 401"):
            bad_auth.vllang_run(FIVE_STMT_VLLANG_PROGRAM)

        client = VLDaemonClient(base_url, auth_token=token)

        # 2. HTTP 400 guards: empty source, oversized source (> 64 KiB), non-object options, syntax error
        with pytest.raises(VLRouterError, match="HTTP 400"):
            client.vllang_run("   ")

        oversized_src = "// " + ("x" * (MAX_VLLANG_SOURCE_BYTES + 128))
        with pytest.raises(VLRouterError, match="HTTP 400"):
            client.vllang_run(oversized_src)

        with pytest.raises(VLRouterError, match="HTTP 400"):
            client._req("POST", "/v1/vllang/run", {"source": FIVE_STMT_VLLANG_PROGRAM, "options": "not-a-dict"})

        with pytest.raises(VLRouterError, match="HTTP 400"):
            client.vllang_run("bogus_stmt x := unknown_op(123)")

        # 3. Live 5-statement VL-Lang execution over POST /v1/vllang/run
        receipt = client.vllang_run(FIVE_STMT_VLLANG_PROGRAM)
        assert receipt["schema"] == "vl.vllang-execution.v1"
        assert receipt["statement_count"] == 5
        assert receipt["bit_identical"] is True
        assert set(receipt["stages_executed"]) == {"ground", "locus", "exec", "cert", "lower"}
        assert receipt["lowered_targets"] == sorted(receipt["lowered_targets"])

        # 4. Independent zero-import Python + Node.js audit parity on the live daemon receipt
        py_res = _run_audit_py_bundle(tmp_path, receipt, "live_receipt.json")
        js_res = _run_audit_mjs_bundle(tmp_path, receipt, "live_receipt.json")
        assert py_res.returncode == 0, py_res.stderr or py_res.stdout
        assert js_res.returncode == 0, js_res.stderr or js_res.stdout
        py_parsed = json.loads(py_res.stdout)
        js_parsed = json.loads(js_res.stdout)
        assert py_parsed["status"] == "PASS"
        assert py_parsed == js_parsed

        # 5. Tampered live receipt must fail closed in both auditors
        tampered = {**receipt, "receipt_digest": "f" * 64}
        assert _run_audit_py_bundle(tmp_path, tampered, "tampered_live.json").returncode != 0
        assert _run_audit_mjs_bundle(tmp_path, tampered, "tampered_live.json").returncode != 0
    finally:
        server.stop()
