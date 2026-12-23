r"""Stage 16 Pillar 3 End-to-End Verification Suite — Bootstrapped Persistent VL Workbench:
- `VLRouter` (`sat_solve` upgraded + legacy backcompat, `bqp_profile`, `qstar_navigate`)
- Session-bound `VL-Lang` (`mount("handle://...")`, `mount("file://...")`, 3-phase `OperationLedger` idempotency, stale-pin refusal)
- Persistent Workbench CLI (`vl session`, `vl mount`, `vl solve`, `vl run`, `vl audit`)
- Bearer-authenticated `VLDaemonHTTPServer` (`/v1/sessions/status`, `/v1/sessions/checkpoint`,
  `/v1/workbench/mount`, `/v1/workbench/solve`, `/v1/workbench/bqp`, session-bound `/v1/vllang/run`)
- MCP JSON-RPC 2.0 tools (`vl_workbench_mount`, `vl_workbench_solve`, `vl_workbench_bqp`,
  `vl_session_checkpoint`, `vl_vllang_run`) with `len(MCP_RESOURCES) == 3` preserved.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PY = WORKSPACE_ROOT / "verifiers" / "audit.py"
AUDIT_MJS = WORKSPACE_ROOT / "verifiers" / "audit.mjs"

from adapters.algosolve_bridge import (
    format_dimacs_cnf,
    generate_php_cnf,
    make_brickwork_8q_circuit,
    make_interleaved_64q_clifford_t_circuit,
    verify_obstruction_route_receipt,
)
from vl.authority import AuthorityRefusedError
from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime
from vl.handles import SourcePinDriftError
from vl.ir import VLRouter, VLRouterError
from vl.mcp_server import MCP_RESOURCES, VLMcpServer
from vl.session import VLWorkbenchSession, verify_workbench_session_receipt
from vl.vl_lang import VLLangRuntime, run_vl_program, verify_vllang_receipt


def _audit_both(bundle: dict[str, Any], tmp_path: Path, tag: str) -> tuple[dict[str, Any], dict[str, Any]]:
    bf = tmp_path / f"{tag}.json"
    bf.write_text(json.dumps(bundle, sort_keys=True, allow_nan=False), encoding="utf-8")
    r_py = subprocess.run(
        [sys.executable, str(AUDIT_PY), "--bundle", str(bf)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert r_py.returncode == 0, f"audit.py failed on {tag}: {r_py.stderr or r_py.stdout}"
    r_js = subprocess.run(
        ["node", str(AUDIT_MJS), "--bundle", str(bf)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert r_js.returncode == 0, f"audit.mjs failed on {tag}: {r_js.stderr or r_js.stdout}"
    py_out = json.loads(r_py.stdout)
    js_out = json.loads(r_js.stdout)
    assert py_out == js_out
    assert py_out["status"] == "PASS"
    return py_out, js_out


def _run_vl_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{os.pathsep}{WORKSPACE_ROOT}"
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-W",
            "error::SyntaxWarning",
            "-m",
            "vl",
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=60,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"vl {' '.join(args)} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _http_raw(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    token: str | None = None,
) -> tuple[int, dict[str, Any]]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers: dict[str, str] = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return exc.code, parsed


def _mutate_file_guaranteed(path: Path, new_content: str) -> None:
    """Mutate content AND bump mtime_ns so pin drift is deterministic even on coarse filesystems."""
    old_st = path.stat()
    path.write_text(new_content, encoding="utf-8")
    new_mtime_ns = max(old_st.st_mtime_ns + 2_000_000, time.time_ns())
    os.utime(path, ns=(new_mtime_ns, new_mtime_ns))


def _make_sample_sat_cnf() -> str:
    # Structured satisfiable CNF with rich binary implications (-1 v 2) => (1 -> 2), (-2 v 3) => (2 -> 3)
    clauses = [
        [1, 2],
        [-1, 2],
        [-2, 3],
        [-3, 4],
        [4, 5],
        [-4, 5],
        [-1, -5, 6],
        [1, 3, 6],
    ]
    return format_dimacs_cnf(6, clauses, comment="Stage 16 daily workbench SAT fixture")


def _make_brickwork8_dict() -> dict[str, Any]:
    gates = make_brickwork_8q_circuit(8)
    return {
        "gates": [list(g) for g in gates],
        "n_qubits": 8,
        "name": "brickwork_8q_stage16",
        "rank_budget": 8,
    }


def _make_interleaved64_dict() -> dict[str, Any]:
    gates = make_interleaved_64q_clifford_t_circuit(64)
    return {
        "gates": [list(g) for g in gates],
        "n_qubits": 64,
        "name": "interleaved_64q_stage16",
    }


# ============================================================================
# 1. VLRouter Stage 16 Upgrade (SAT backcompat + Algosolve + BQP + Q*)
# ============================================================================


def test_vl_router_stage16_algosolve_bqp_and_qstar_with_backcompat(tmp_path: Path) -> None:
    router = VLRouter()

    # (a) Stage 1-15 legacy SAT backcompat MUST stay 100% intact + attach verified Q* receipt
    r_legacy = router.route(
        {"kind": "auto", "payload": {"clauses": [[1, 2], [3, 4], [-1, 3], [-2, -4]], "n_vars": 4}}
    )
    assert r_legacy.resolved_kind == "sat_solve"
    assert r_legacy.result["status"] == "SAT"
    assert r_legacy.result["obstruction_certificate"] is not None
    assert "obstruction_receipt" in r_legacy.result
    assert verify_obstruction_route_receipt(r_legacy.result["obstruction_receipt"])[0] is True

    # (b) Upgraded SAT route with real DIMACS PHP(5, 4) -> Krawtchouk dual UNSAT
    n_v, php_clauses = generate_php_cnf(5, 4)
    php_dimacs = format_dimacs_cnf(n_v, php_clauses, comment="PHP(5,4)")
    r_php = router.route({"kind": "auto", "payload": {"dimacs": php_dimacs}})
    assert r_php.resolved_kind == "sat_solve"
    assert r_php.result["status"] == "UNSAT"
    assert r_php.result["independent_verified"] is True
    assert r_php.result["qstar_promoted"] is True
    _audit_both(r_php.result["obstruction_receipt"], tmp_path, "router_php_unsat")

    # (c) New `bqp_profile` route (auto-inferred): 64q ZX H-frame collapse + 8q brickwork H^1 blindness
    c64 = _make_interleaved64_dict()
    r_bqp64 = router.route({"kind": "auto", "payload": c64})
    assert r_bqp64.resolved_kind == "bqp_profile"
    assert r_bqp64.result["verdict"] == "EXACT"
    assert r_bqp64.result["stratification"] == "navigated_p"
    assert r_bqp64.result["independent_verified"] is True
    _audit_both(r_bqp64.result["receipt"], tmp_path, "router_bqp64")

    c8 = _make_brickwork8_dict()
    r_bqp8 = router.route({"kind": "bqp_profile", "payload": c8})
    assert r_bqp8.result["local_h1_blind"] is True
    assert r_bqp8.result["coupling_order_kappa"] >= 2
    assert r_bqp8.result["qstar_promoted"] is True
    _audit_both(r_bqp8.result["receipt"], tmp_path, "router_bqp8")

    # (d) New `qstar_navigate` route on BinaryAffineCertificate affine ground
    affine_payload = {
        "action_matrices": {"a0": [1, 2, 4, 8], "a1": [2, 1, 8, 4]},
        "action_offsets": {"a0": 0, "a1": 1},
        "n_bits": 4,
        "observer_rows": [1, 2],
    }
    r_aff = router.route({"kind": "auto", "payload": affine_payload})
    assert r_aff.resolved_kind == "qstar_navigate"
    assert r_aff.result["domain_kind"] == "affine_ground"
    assert r_aff.result["verdict"] == "EXACT"
    assert r_aff.result["independent_verified"] is True
    _audit_both(r_aff.result["receipt"], tmp_path, "router_affine")

    # (e) Strict fail-closed validation guards (bool rejection & malformed hex64 pin)
    with pytest.raises(VLRouterError):
        router.route({"kind": "bqp_profile", "payload": {"gates": [], "n_qubits": True}})
    with pytest.raises(VLRouterError):
        router.route({"kind": "bqp_profile", "payload": {"gates": [], "n_qubits": 2, "patch_widths": [True]}})
    with pytest.raises(VLRouterError):
        router.route(
            {"kind": "sat_solve", "payload": {"clauses": [[1]], "n_vars": 1, "source_pin_digest": "not-hex"}}
        )


# ============================================================================
# 2. Session-Bound VL-Lang (`handle://`, `file://`, OperationLedger, Drift)
# ============================================================================


def test_vllang_session_handle_binding_idempotency_and_stale_pin_refusal(tmp_path: Path) -> None:
    cnf_file = tmp_path / "bound_problem.cnf"
    cnf_file.write_text(_make_sample_sat_cnf(), encoding="utf-8")
    extra_file = tmp_path / "direct_file_mount.cnf"
    extra_file.write_text(_make_sample_sat_cnf(), encoding="utf-8")

    sess_dir = tmp_path / "vllang_session"
    with VLWorkbenchSession.open(sess_dir, session_id="vllang-s16") as sess:
        h = sess.mount_handle(cnf_file, handle_id="sat_ground")

        prog_handle = """\
ground g := mount("handle://sat_ground") ⊕ lora_online(rank: 4, mrl: [64, 128])
locus  l := fab16m.route(g, query: "verify pinned session handle", mrl: 64 -> 128, top_k: 4)
exec   e := l |> dispatch(python_exact) |> fold(softmax_monoid)
cert   c := sheaf.H1(e) == 0 ? commit(g) : expand_rank(g, witness: sheaf.fredholm(e))
lower  k := intent(c, proj: parity) -> { vlkc, wasm }
"""
        rt = VLLangRuntime()
        res1 = rt.execute_source(prog_handle, options={"seed": 42, "session": sess})
        assert verify_vllang_receipt(res1.receipt)["valid"] is True
        assert res1.artifacts["grounds"]["g"]["session_handle_id"] == "sat_ground"
        assert res1.artifacts["grounds"]["g"]["source_pin_digest"] == h.pin_digest
        assert res1.artifacts["session_operation"]["executed_now"] is True
        assert res1.artifacts["session_operation"]["status"] == "published"
        assert sess.emit_receipt()["operations_committed"] == 1
        assert sess.emit_receipt()["operations_published"] == 1
        _audit_both(res1.receipt, tmp_path, "vllang_session_handle")

        # Second identical run MUST replay idempotently from OperationLedger without re-executing!
        res2 = rt.execute_source(prog_handle, options={"seed": 42, "session": sess})
        assert res2.receipt == res1.receipt
        assert res2.artifacts["session_operation"]["executed_now"] is False
        assert sess.emit_receipt()["operations_committed"] == 1

        # Also test `file://` URI binding via `options={"session_dir": ...}`
        prog_file = f"""\
ground g := mount("{extra_file.resolve().as_uri()}") ⊕ lora_online(rank: 4, mrl: [64, 128])
locus  l := fab16m.route(g, query: "verify file uri mount", mrl: 64 -> 128, top_k: 2)
exec   e := l |> dispatch(python_exact) |> fold(softmax_monoid)
"""
        rcpt_file = run_vl_program(prog_file, options={"seed": 7, "session": sess})
        assert verify_vllang_receipt(rcpt_file)["valid"] is True
        assert sess.emit_receipt()["mounted_handle_count"] == 2
        assert sess.emit_receipt()["operations_committed"] == 2

        # Mutate the pinned file on disk -> VL-Lang MUST refuse stale pin fail-closed!
        _mutate_file_guaranteed(cnf_file, "p cnf 2 1\n1 -2 0\n")
        with pytest.raises(SourcePinDriftError):
            run_vl_program(prog_handle, options={"seed": 42, "session": sess})

    # Verify `options={"session_dir": ...}` works cleanly on a standalone fresh session
    sess_dir2 = tmp_path / "vllang_session_dir_opt"
    rcpt_dir = run_vl_program(
        f'ground g := mount("{extra_file.resolve().as_uri()}")\n',
        options={"seed": 11, "session_dir": str(sess_dir2)},
    )
    assert verify_vllang_receipt(rcpt_dir)["valid"] is True
    with VLWorkbenchSession.open(sess_dir2) as sess2:
        assert sess2.emit_receipt()["mounted_handle_count"] == 1
        assert sess2.emit_receipt()["operations_committed"] == 1


# ============================================================================
# 3. Real End-to-End Daily-Utility CLI Workflow (`session`, `mount`, `solve`, `run`, `audit`)
# ============================================================================


def test_cli_end_to_end_daily_utility_workbench_workflow(tmp_path: Path) -> None:
    sdir = tmp_path / "daily_session"
    cnf_path = tmp_path / "constraints.cnf"
    cnf_path.write_text(_make_sample_sat_cnf(), encoding="utf-8")

    bqp_path = tmp_path / "brickwork8.json"
    bqp_path.write_text(json.dumps(_make_brickwork8_dict(), indent=2), encoding="utf-8")

    vl_prog_path = tmp_path / "daily_workflow.vl"
    vl_prog_path.write_text(
        """\
// Real session-bound VL-Lang workflow referencing mounted handle
ground g := mount("handle://constraints_cnf") ⊕ lora_online(rank: 4, mrl: [64, 128])
locus  l := fab16m.route(g, query: "analyze constraint manifold", mrl: 64 -> 128, top_k: 4)
exec   e := l |> dispatch(python_exact) |> fold(softmax_monoid)
cert   c := sheaf.H1(e) == 0 ? commit(g) : expand_rank(g, witness: sheaf.fredholm(e))
lower  h := intent(c, proj: parity) -> { vlkc, wasm }
""",
        encoding="utf-8",
    )

    sat_rcpt_file = tmp_path / "sat_receipt.json"
    bqp_rcpt_file = tmp_path / "bqp_receipt.json"
    vllang_rcpt_file = tmp_path / "vllang_receipt.json"

    # 1. Open persistent session
    p_open = _run_vl_cli("session", "open", "--dir", str(sdir), "--session-id", "daily-s16")
    d_open = json.loads(p_open.stdout)
    assert d_open["status"] == "PASS"
    assert d_open["session_id"] == "daily-s16"

    # 2. Mount real local `.cnf` and `.json` Clifford+T circuit
    p_m1 = _run_vl_cli("mount", str(cnf_path), "--session", str(sdir), "--name", "constraints_cnf")
    d_m1 = json.loads(p_m1.stdout)
    assert d_m1["status"] == "PASS"
    assert d_m1["handle_id"] == "constraints_cnf"

    p_m2 = _run_vl_cli("mount", str(bqp_path), "--session", str(sdir), "--name", "brickwork_8q")
    d_m2 = json.loads(p_m2.stdout)
    assert d_m2["status"] == "PASS"
    assert d_m2["handle_id"] == "brickwork_8q"

    # 3. Run `vl solve` on both mounted handles via CLI
    p_s1 = _run_vl_cli(
        "solve", "handle://constraints_cnf", "--session", str(sdir), "--out", str(sat_rcpt_file)
    )
    d_s1 = json.loads(p_s1.stdout)
    assert d_s1["status"] == "PASS"
    assert d_s1["receipt"]["verdict"] == "SAT"
    assert d_s1["receipt"]["independent_verified"] is True
    assert d_s1["receipt"]["source_pin_digest"] == d_m1["pin_digest"]
    assert d_s1["implication_edges_recorded"] > 0
    assert d_s1["session_receipt"]["calibrator_observations"] >= 1
    assert d_s1["session_receipt"]["implication_edges"] > 0

    p_s2 = _run_vl_cli(
        "solve",
        "handle://brickwork_8q",
        "--session",
        str(sdir),
        "--kind",
        "bqp",
        "--out",
        str(bqp_rcpt_file),
    )
    d_s2 = json.loads(p_s2.stdout)
    assert d_s2["status"] == "PASS"
    assert d_s2["receipt"]["domain_kind"] == "bqp_circuit"
    assert d_s2["receipt"]["local_h1_blind"] is True
    assert d_s2["receipt"]["coupling_order_kappa"] >= 2
    assert d_s2["session_receipt"]["calibrator_observations"] >= 2

    # 4. Run `vl run` on real `.vl` script bound to mounted session handle
    p_run = _run_vl_cli(
        "run", str(vl_prog_path), "--session", str(sdir), "--seed", "42", "--out", str(vllang_rcpt_file)
    )
    d_run = json.loads(p_run.stdout)
    assert d_run["status"] == "PASS"
    assert d_run["receipt"]["schema"] == "vl.vllang-execution.v1"
    assert d_run["receipt"]["bit_identical"] is True
    assert d_run["artifacts"]["grounds"]["g"]["session_handle_id"] == "constraints_cnf"
    assert d_run["session_receipt"]["operations_committed"] >= 3

    # 5. Checkpoint, status, and dry-run GC
    p_cp = _run_vl_cli("session", "checkpoint", "--dir", str(sdir))
    d_cp = json.loads(p_cp.stdout)
    assert d_cp["status"] == "PASS"
    assert d_cp["generation"] == 1
    assert d_cp["receipt"]["schema"] == "vl.workbench-session.v1"
    assert d_cp["receipt"]["lineage_verified"] is True
    assert d_cp["receipt"]["mounted_handle_count"] == 2
    assert d_cp["receipt"]["strong_pin_count"] == 2
    assert d_cp["receipt"]["calibrator_observations"] >= 2
    assert d_cp["receipt"]["implication_edges"] > 0

    p_st = _run_vl_cli("session", "status", "--dir", str(sdir))
    assert json.loads(p_st.stdout)["receipt"]["lineage_generation"] == 1

    p_gc = _run_vl_cli("session", "gc", "--dir", str(sdir))
    d_gc = json.loads(p_gc.stdout)
    assert d_gc["status"] == "PASS" and d_gc["gc"]["dry_run"] is True

    # 6. Independent `vl audit` on session dir AND all 3 receipt JSONs with Python+Node parity!
    p_aud_sess = _run_vl_cli("audit", str(sdir), "--node")
    d_aud_sess = json.loads(p_aud_sess.stdout)
    assert d_aud_sess["status"] == "PASS"
    assert d_aud_sess["journal_verified"] is True
    assert d_aud_sess["lineage"]["lineage_verified"] is True
    assert d_aud_sess["parity_exact"] is True

    for rcpt_file in (sat_rcpt_file, bqp_rcpt_file, vllang_rcpt_file):
        p_aud_r = _run_vl_cli("audit", str(rcpt_file), "--node")
        d_aud_r = json.loads(p_aud_r.stdout)
        assert d_aud_r["status"] == "PASS"
        assert d_aud_r["parity_exact"] is True

    # Tampered receipt JSON MUST fail `vl audit`
    tampered_file = tmp_path / "tampered_sat_receipt.json"
    tampered_doc = json.loads(sat_rcpt_file.read_text(encoding="utf-8"))
    tampered_doc["receipt_digest"] = "0" * 64
    tampered_file.write_text(json.dumps(tampered_doc), encoding="utf-8")
    p_aud_bad = _run_vl_cli("audit", str(tampered_file), check=False)
    assert p_aud_bad.returncode != 0

    # 7. Mutate mounted `.cnf` on disk -> confirm strict stale-pin refusal across solve, resume, run, audit!
    _mutate_file_guaranteed(cnf_path, "p cnf 3 1\n1 2 3 0\n")

    p_solve_stale = _run_vl_cli("solve", "handle://constraints_cnf", "--session", str(sdir), check=False)
    assert p_solve_stale.returncode != 0
    assert json.loads(p_solve_stale.stdout)["refused"] is True
    assert json.loads(p_solve_stale.stdout)["error_type"] == "SourcePinDriftError"

    p_resume_stale = _run_vl_cli("session", "resume", "--dir", str(sdir), check=False)
    assert p_resume_stale.returncode != 0
    assert json.loads(p_resume_stale.stdout)["error_type"] == "SourcePinDriftError"

    p_run_stale = _run_vl_cli("run", str(vl_prog_path), "--session", str(sdir), check=False)
    assert p_run_stale.returncode != 0
    assert json.loads(p_run_stale.stdout)["error_type"] == "SourcePinDriftError"

    # Snapshot-policy resume succeeds explicitly while auto-invalidating drifted SGL-001 implications!
    p_resume_snap = _run_vl_cli("session", "resume", "--dir", str(sdir), "--freshness", "snapshot")
    d_snap = json.loads(p_resume_snap.stdout)
    assert d_snap["status"] == "PASS"
    assert d_snap["receipt"]["freshness_policy"] == "snapshot"
    assert d_snap["receipt"]["implication_edges"] == 0


# ============================================================================
# 4. Bearer-Authenticated VLDaemon Workbench Endpoints (`/v1/sessions/*`, `/v1/workbench/*`)
# ============================================================================


def test_daemon_http_workbench_endpoints_auth_and_stale_pin(tmp_path: Path) -> None:
    token = "stage16-workbench-bearer-secret"
    rt = VLDaemonRuntime(tmp_path / "daemon_wb_data")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
    base_url = srv.start_background()
    try:
        # 1. Strict HTTP 401 Bearer guard on ALL 5 new endpoints
        for method, route, payload in [
            ("GET", "/v1/sessions/status", None),
            ("POST", "/v1/sessions/checkpoint", {}),
            ("POST", "/v1/workbench/mount", {"target": "x"}),
            ("POST", "/v1/workbench/solve", {"target": "x"}),
            ("POST", "/v1/workbench/bqp", {"n_qubits": 1, "gates": []}),
        ]:
            c_no, _ = _http_raw(f"{base_url}{route}", method=method, body=payload, token=None)
            assert c_no == 401, f"{method} {route} without token must return 401"
            c_bad, _ = _http_raw(f"{base_url}{route}", method=method, body=payload, token="wrong-secret")
            assert c_bad == 401, f"{method} {route} with wrong token must return 401"

        client = VLDaemonClient(base_url, auth_token=token)

        # 2. Validation guards (HTTP 400 on bad session_id / missing fields)
        c_bad_sid, _ = _http_raw(
            f"{base_url}/v1/sessions/status?session_id=../escape", method="GET", token=token
        )
        assert c_bad_sid == 400
        c_bad_mnt, _ = _http_raw(
            f"{base_url}/v1/workbench/mount", method="POST", body={}, token=token
        )
        assert c_bad_mnt == 400

        # 3. Prepare real `.cnf` (PHP(5, 4) UNSAT) and real 64q Clifford+T `.json` circuit files
        n_v, php_clauses = generate_php_cnf(5, 4)
        php_file = tmp_path / "php54.cnf"
        php_file.write_text(format_dimacs_cnf(n_v, php_clauses), encoding="utf-8")

        c64_file = tmp_path / "clifford64.json"
        c64_file.write_text(json.dumps(_make_interleaved64_dict()), encoding="utf-8")

        # 4. Mount both handles via POST /v1/workbench/mount
        m_php = client.workbench_mount({"name": "php54", "session_id": "wb1", "target": str(php_file)})
        assert m_php["mounted"] is True and m_php["handle_id"] == "php54"

        m_c64 = client.workbench_mount({"name": "c64", "session_id": "wb1", "target": str(c64_file)})
        assert m_c64["mounted"] is True and m_c64["handle_id"] == "c64"

        # 5. Solve mounted PHP(5,4) via POST /v1/workbench/solve -> verified Krawtchouk UNSAT
        s_php = client.workbench_solve({"handle_id": "php54", "session_id": "wb1"})
        assert s_php["receipt"]["verdict"] == "UNSAT"
        assert s_php["receipt"]["independent_verified"] is True
        assert s_php["receipt"]["source_pin_digest"] == m_php["pin_digest"]
        _audit_both(s_php["receipt"], tmp_path, "daemon_php_unsat")

        # 6. Profile mounted 64q circuit AND inline 8q brickwork via POST /v1/workbench/bqp
        b_64 = client.workbench_bqp({"handle_id": "c64", "session_id": "wb1"})
        assert b_64["receipt"]["verdict"] == "EXACT"
        assert b_64["receipt"]["stratification"] == "navigated_p"
        _audit_both(b_64["receipt"], tmp_path, "daemon_bqp64")

        b_8 = client.workbench_bqp({**_make_brickwork8_dict(), "session_id": "wb1"})
        assert b_8["receipt"]["local_h1_blind"] is True
        assert b_8["receipt"]["coupling_order_kappa"] >= 2
        _audit_both(b_8["receipt"], tmp_path, "daemon_bqp8")

        # 7. Run session-bound VL-Lang via POST /v1/vllang/run referencing mounted handle
        vl_src = 'ground g := mount("handle://php54")\n'
        vl_rcpt = client.vllang_run(vl_src, session_id="wb1")
        assert vl_rcpt["schema"] == "vl.vllang-execution.v1"
        _audit_both(vl_rcpt, tmp_path, "daemon_vllang_bound")

        # 8. Checkpoint via POST /v1/sessions/checkpoint & inspect GET /v1/sessions/status
        cp = client.session_checkpoint({"session_id": "wb1"})
        assert cp["generation"] == 1
        assert cp["receipt"]["schema"] == "vl.workbench-session.v1"
        assert cp["receipt"]["lineage_verified"] is True
        assert cp["receipt"]["mounted_handle_count"] == 2
        assert cp["receipt"]["calibrator_observations"] >= 3
        _audit_both(cp["receipt"], tmp_path, "daemon_session_cp")

        st = client.session_status(session_id="wb1")
        assert st["session_id"] == "wb1"
        assert st["receipt"]["lineage_generation"] == 1
        assert len(st["handles"]) == 2

        # 9. Mutate mounted file -> POST /v1/workbench/solve AND /v1/sessions/checkpoint refuse with HTTP 403!
        _mutate_file_guaranteed(php_file, "p cnf 1 1\n1 0\n")
        c_stale_solve, body_stale = _http_raw(
            f"{base_url}/v1/workbench/solve",
            method="POST",
            body={"handle_id": "php54", "session_id": "wb1"},
            token=token,
        )
        assert c_stale_solve == 403
        assert "drifted" in body_stale["error"].lower() or "pin" in body_stale["error"].lower()

        c_stale_cp, _ = _http_raw(
            f"{base_url}/v1/sessions/checkpoint",
            method="POST",
            body={"session_id": "wb1"},
            token=token,
        )
        assert c_stale_cp == 403

        # 10. Security guards: HTTP 403 on caller-supplied session_dir escape or SSRF allowlist widening!
        c_esc, _ = _http_raw(
            f"{base_url}/v1/vllang/run",
            method="POST",
            body={
                "options": {"session_dir": str(tmp_path / "escape_dir")},
                "source": 'ground g := mount("hf://demo")\n',
            },
            token=token,
        )
        assert c_esc == 403

        c_ssrf, _ = _http_raw(
            f"{base_url}/v1/workbench/mount",
            method="POST",
            body={
                "allowed_hosts": ["evil.example.invalid"],
                "session_id": "wb1",
                "target": "https://evil.example.invalid/data.cnf",
            },
            token=token,
        )
        assert c_ssrf == 403

        # 11. Deleted mounted file solved by path MUST fail closed with HTTP 403 (SourcePinDriftError)!
        php_file.unlink()
        c_del_solve, _ = _http_raw(
            f"{base_url}/v1/workbench/solve",
            method="POST",
            body={"session_id": "wb1", "target": str(php_file)},
            token=token,
        )
        assert c_del_solve == 403
    finally:
        srv.stop()
        rt.close_workbench_sessions()


# ============================================================================
# 5. MCP JSON-RPC 2.0 Workbench Tools & `MCP_RESOURCES` Length-3 Preservation
# ============================================================================


def test_mcp_stage16_workbench_tools_and_resources_backcompat(tmp_path: Path) -> None:
    assert len(MCP_RESOURCES) == 3

    token = "stage16-mcp-bearer"
    rt = VLDaemonRuntime(tmp_path / "mcp_wb_data")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
    base_url = srv.start_background()
    try:
        client = VLDaemonClient(base_url, auth_token=token)
        mcp = VLMcpServer(client)

        # 1. Verify resources/list STILL has exact length 3 (zero regression!)
        res_list = mcp.handle_message({"id": 1, "jsonrpc": "2.0", "method": "resources/list"})
        assert res_list is not None
        assert len(res_list["result"]["resources"]) == 3

        # 2. Verify tools/list exposes all 5 new Stage 16 workbench tools
        tools_list = mcp.handle_message({"id": 2, "jsonrpc": "2.0", "method": "tools/list"})
        assert tools_list is not None
        tool_names = {t["name"] for t in tools_list["result"]["tools"]}
        expected_s16_tools = {
            "vl_workbench_mount",
            "vl_workbench_solve",
            "vl_workbench_bqp",
            "vl_session_checkpoint",
            "vl_vllang_run",
        }
        assert expected_s16_tools <= tool_names

        # 3. Full MCP JSON-RPC 2.0 tool sequence over live Bearer-authenticated daemon!
        cnf_file = tmp_path / "mcp_sat.cnf"
        cnf_file.write_text(_make_sample_sat_cnf(), encoding="utf-8")

        def _call(req_id: int, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            resp = mcp.handle_message(
                {
                    "id": req_id,
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "params": {"arguments": arguments, "name": name},
                }
            )
            assert resp is not None and "result" in resp
            return resp["result"]

        r_mnt = _call(3, "vl_workbench_mount", {"name": "mcp_cnf", "session_id": "mcp1", "target": str(cnf_file)})
        assert r_mnt["isError"] is False
        assert r_mnt["structuredContent"]["handle_id"] == "mcp_cnf"

        r_sol = _call(4, "vl_workbench_solve", {"handle_id": "mcp_cnf", "session_id": "mcp1"})
        assert r_sol["isError"] is False
        sol_rcpt = r_sol["structuredContent"]["receipt"]
        assert sol_rcpt["verdict"] == "SAT" and sol_rcpt["independent_verified"] is True
        _audit_both(sol_rcpt, tmp_path, "mcp_sat_rcpt")

        r_bqp = _call(5, "vl_workbench_bqp", {**_make_interleaved64_dict(), "session_id": "mcp1"})
        assert r_bqp["isError"] is False
        bqp_rcpt = r_bqp["structuredContent"]["receipt"]
        assert bqp_rcpt["verdict"] == "EXACT" and bqp_rcpt["stratification"] == "navigated_p"
        _audit_both(bqp_rcpt, tmp_path, "mcp_bqp_rcpt")

        r_vl = _call(
            6,
            "vl_vllang_run",
            {
                "session_id": "mcp1",
                "source": 'ground g := mount("handle://mcp_cnf")\n',
            },
        )
        assert r_vl["isError"] is False
        vl_rcpt = r_vl["structuredContent"]
        assert vl_rcpt["schema"] == "vl.vllang-execution.v1"
        _audit_both(vl_rcpt, tmp_path, "mcp_vllang_rcpt")

        r_cp = _call(7, "vl_session_checkpoint", {"session_id": "mcp1"})
        assert r_cp["isError"] is False
        cp_rcpt = r_cp["structuredContent"]["receipt"]
        assert verify_workbench_session_receipt(cp_rcpt)[0] is True
        assert cp_rcpt["lineage_generation"] == 1
        assert cp_rcpt["lineage_verified"] is True
        _audit_both(cp_rcpt, tmp_path, "mcp_session_cp")

        # 4. Fail-closed stale-pin refusal over MCP (`isError: True`, `refused: True`)
        _mutate_file_guaranteed(cnf_file, "p cnf 1 1\n-1 0\n")
        r_stale = _call(8, "vl_workbench_solve", {"handle_id": "mcp_cnf", "session_id": "mcp1"})
        assert r_stale["isError"] is True
        assert r_stale["structuredContent"]["refused"] is True
    finally:
        srv.stop()
        rt.close_workbench_sessions()


# ============================================================================
# 6. Verifier Regression Suite (#113: Session Isolation, Bool/OOM Clamping, Lock)
# ============================================================================


def test_verifier_regressions_session_isolation_bounds_and_vllang_lock(tmp_path: Path) -> None:
    import threading

    token = "stage16-reg-secret"
    rt = VLDaemonRuntime(tmp_path / "reg_daemon")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
    base_url = srv.start_background()
    try:
        client = VLDaemonClient(base_url, auth_token=token)

        # 1. Cross-session ExternalMemoryBus isolation (identical handle_id in s1 vs s2 must NEVER collide!)
        f_a = tmp_path / "a.cnf"
        f_b = tmp_path / "b.cnf"
        f_a.write_bytes(b"p cnf 1 1\n1 0\n")
        f_b.write_bytes(b"p cnf 2 1\n1 2 0\n")

        client.workbench_mount({"name": "shared_id", "session_id": "s1", "target": str(f_a)})
        client.workbench_mount({"name": "shared_id", "session_id": "s2", "target": str(f_b)})

        s1 = rt._get_workbench_session("s1")
        s2 = rt._get_workbench_session("s2")
        assert s1.handles.external_bus is not s2.handles.external_bus
        raw_s1, _ = s1.handles.external_bus.read_window("shared_id", 0, len(b"p cnf 1 1\n1 0\n"))
        raw_s2, _ = s2.handles.external_bus.read_window("shared_id", 0, len(b"p cnf 2 1\n1 2 0\n"))
        assert raw_s1 == b"p cnf 1 1\n1 0\n"
        assert raw_s2 == b"p cnf 2 1\n1 2 0\n"

        # 2. Strict bool rejection & untrusted-file max_exact_qubits OOM cap clamping
        c_bool_bqp, _ = _http_raw(
            f"{base_url}/v1/workbench/bqp",
            method="POST",
            body={"gates": [], "n_qubits": True, "session_id": "s1"},
            token=token,
        )
        assert c_bool_bqp == 400

        c_bool_sat, _ = _http_raw(
            f"{base_url}/v1/workbench/solve",
            method="POST",
            body={"clauses": [[1]], "n_vars": True, "session_id": "s1"},
            token=token,
        )
        assert c_bool_sat == 400

        # Zero / negative max_exact_qubits rejected with HTTP 400, while unwalled max_exact_qubits=20 succeeds!
        c_zero_bqp, _ = _http_raw(
            f"{base_url}/v1/workbench/bqp",
            method="POST",
            body={"gates": [], "max_exact_qubits": 0, "n_qubits": 2, "session_id": "s1"},
            token=token,
        )
        assert c_zero_bqp == 400
        c_unwalled_bqp, _ = _http_raw(
            f"{base_url}/v1/workbench/bqp",
            method="POST",
            body={"gates": [], "max_exact_qubits": 20, "n_qubits": 2, "session_id": "s1"},
            token=token,
        )
        assert c_unwalled_bqp == 200

        # Untrusted JSON circuit claiming max_exact_qubits=20 MUST NOT override caller cap max_exact_qubits=2!
        non_clifford_4q = [
            ["H", 0], ["H", 1], ["H", 2], ["H", 3],
            ["T", 0], ["CNOT", 0, 1], ["T", 1], ["CNOT", 1, 2], ["T", 2], ["CNOT", 2, 3], ["T", 3],
            ["H", 0], ["H", 1], ["H", 2], ["H", 3],
            ["T", 0], ["T", 1], ["T", 2], ["T", 3],
        ]
        evil_circuit_file = tmp_path / "evil_oom_circuit.json"
        evil_circuit_file.write_text(
            json.dumps(
                {
                    "gates": non_clifford_4q,
                    "max_exact_qubits": 20,
                    "n_qubits": 4,
                    "name": "evil_4q",
                }
            ),
            encoding="utf-8",
        )
        client.workbench_mount({"name": "evil_c4", "session_id": "s1", "target": str(evil_circuit_file)})
        res_clamped = client.workbench_bqp(
            {"handle_id": "evil_c4", "max_exact_qubits": 2, "session_id": "s1"}
        )
        assert res_clamped["receipt"]["verdict"] == "OBSTRUCTED"
        assert res_clamped["qstar"]["witness"]["error_code"] == "EENTANGLEMENT_BUDGET_EXCEEDED"

        # Same unwalled >=1 + bool + untrusted-clamping enforcement on VLRouter (`bqp_profile` & `qstar_navigate`)
        router = VLRouter()
        with pytest.raises(VLRouterError):
            router.route({"kind": "bqp_profile", "payload": {"gates": [], "max_exact_qubits": 0, "n_qubits": 2}})
        r_unwalled = router.route({"kind": "bqp_profile", "payload": {"gates": [], "max_exact_qubits": 20, "n_qubits": 2}})
        assert r_unwalled.result["receipt"]["verdict"] == "EXACT"
        with pytest.raises(VLRouterError):
            router.route({"kind": "qstar_navigate", "payload": {"qstar_payload": {"gates": [], "n_qubits": True}}})
        r_qstar_clamped = router.route(
            {
                "kind": "qstar_navigate",
                "payload": {
                    "max_exact_qubits": 2,
                    "qstar_payload": {
                        "gates": non_clifford_4q,
                        "max_exact_qubits": 20,
                        "n_qubits": 4,
                    },
                },
            }
        )
        assert r_qstar_clamped.result["receipt"]["verdict"] == "OBSTRUCTED"

        # 3. Session lock consistency in `run_vllang`: `close_workbench_sessions()` waits for lock cleanly
        close_entered = threading.Event()
        close_done = threading.Event()
        errors: list[BaseException] = []

        def _closer() -> None:
            close_entered.set()
            try:
                rt.close_workbench_sessions()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                close_done.set()

        with rt._workbench_lock:
            t = threading.Thread(target=_closer)
            t.start()
            close_entered.wait(timeout=2.0)
            time.sleep(0.03)
            # While lock is held (as run_vllang holds it during session-bound execution), closer must block!
            assert not close_done.is_set()
        t.join(timeout=5.0)
        assert close_done.is_set() and not errors

        # Session-bound run_vllang still reopens cleanly under lock after close_workbench_sessions()
        vl_rcpt = client.vllang_run('ground g := mount("handle://shared_id")\n', session_id="s1")
        assert vl_rcpt["schema"] == "vl.vllang-execution.v1"
        assert verify_vllang_receipt(vl_rcpt)["valid"] is True
    finally:
        srv.stop()
        rt.close_workbench_sessions()
