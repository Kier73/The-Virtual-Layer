"""Tests for machine-readable PSLM JSON-IR, .vl-pslm DSL, VL-Lang bridge, and `vl pslm` CLI."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from adapters.intelligence.pslm_agent_ir import (
    PSLM_AGENT_PROGRAM_SCHEMA,
    PSLM_AGENT_RESULT_SCHEMA,
    PSLMAgentExecutor,
    get_pslm_agent_schema,
    parse_pslm_dsl,
)
from verifiers.audit import audit_pslm_motion_receipt, audit_vllang_execution_receipt


def _u(scheme: str, rest: str) -> str:
    return f"{scheme}://{rest}"


def _run_vl_cli(args: list[str]) -> tuple[int, dict[str, object]]:
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root / 'python'}{os.pathsep}{repo_root}"
    proc = subprocess.run(
        [sys.executable, "-m", "vl", *args],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    parsed = json.loads(proc.stdout)
    return proc.returncode, parsed


def test_agent_json_ir_and_vllang_bridge(tmp_path: Path) -> None:
    snap_path = tmp_path / "agent_snap.json"
    program = {
        "schema": PSLM_AGENT_PROGRAM_SCHEMA,
        "ops": [
            {"op": "pslm.init", "max_local_bytes": 65_536, "init_dim": 12},
            {
                "op": "pslm.ingest_payload",
                "url": "agent://corpus/physics",
                "text": "Photon is a boson. Boson carries force.",
                "media_type": "text/plain",
                "etag": '"v1"',
            },
            {
                "op": "pslm.stream_vision",
                "chunks": ["Quark forms hadron. " * 6],
                "export_capsule": True,
            },
            {
                "op": "pslm.causal_reduce",
                "segments": [[1, "AXIOM Neutron is a hadron."], [0, "AXIOM Proton is a hadron."]],
            },
            {"op": "pslm.query_k3", "subject": "photon", "relation": "is_a", "object": "boson"},
            {"op": "pslm.realize", "subject": "photon", "relation": "is_a", "object": "boson"},
            {"op": "pslm.realize", "subject": "unicorn", "relation": "is_a", "object": "boson"},
            {"op": "pslm.foraging_plan", "subject": "unicorn", "relation": "is_a", "object": "boson"},
            {"op": "pslm.snapshot", "path": str(snap_path)},
            {"op": "pslm.vllang_bridge", "uri": "pslm://agent/state", "query": "photon_boson", "targets": ["vlkc", "wasm"]},
            {"op": "pslm.emit_receipt", "status": "OK"},
        ],
    }

    res = PSLMAgentExecutor().execute_program(program)
    assert res["schema"] == PSLM_AGENT_RESULT_SCHEMA
    assert res["status"] == "OK"
    assert res["op_count"] == len(program["ops"])
    assert snap_path.is_file()

    # Both canonical zero-float receipts pass standalone VL-E auditors
    assert audit_pslm_motion_receipt(res["pslm_receipt"])["status"] == "PASS"
    assert res["vllang_receipt"] is not None
    assert audit_vllang_execution_receipt(res["vllang_receipt"])["status"] == "PASS"

    # Check K3 query, grounded realization, and abstention
    by_op = [r["output"] for r in res["results"]]
    assert by_op[4]["k3"] == "true"
    assert by_op[5]["abstained"] is False
    assert by_op[6]["k3"] == "unknown"
    assert by_op[6]["abstained"] is True
    assert len(by_op[7]["subgoals"]) >= 1


def test_pslm_dsl_compilation_and_execution() -> None:
    dsl = """
    # Agent-readable DSL program
    init max_local_bytes=65536 init_dim=12
    ingest url=agent://dsl/bio media_type=text/plain text="Mitochondria produces ATP. Neuron is a cell."
    query subject=neuron relation=is_a object=cell
    realize subject=neuron relation=is_a object=cell
    vllang uri=pslm://dsl/state query=neuron_cell targets=vlkc,wasm
    emit status=OK
    """
    prog = parse_pslm_dsl(dsl)
    assert prog["schema"] == PSLM_AGENT_PROGRAM_SCHEMA
    assert len(prog["ops"]) == 6

    res = PSLMAgentExecutor().execute_dsl(dsl)
    assert res["status"] == "OK"
    assert res["results"][2]["output"]["k3"] == "true"
    assert audit_pslm_motion_receipt(res["pslm_receipt"])["status"] == "PASS"
    assert audit_vllang_execution_receipt(res["vllang_receipt"])["status"] == "PASS"


def test_pslm_dsl_rejects_ambiguous_or_unknown_arguments() -> None:
    with pytest.raises(ValueError, match="duplicate argument"):
        parse_pslm_dsl("init init_dim=12 init_dim=32")
    with pytest.raises(ValueError, match="unknown argument"):
        parse_pslm_dsl("query subject=photon relation=is_a object=boson extra=ignored")
    with pytest.raises(ValueError, match="expected boolean"):
        parse_pslm_dsl("init allow_loopback=sometimes")


def test_agent_result_degrades_when_live_observation_is_refused() -> None:
    program = {
        "schema": PSLM_AGENT_PROGRAM_SCHEMA,
        "ops": [
            {"op": "pslm.init", "max_local_bytes": 65_536, "init_dim": 12},
            {"op": "pslm.observe_url", "url": "http://127.0.0.1:9/blocked"},
            {"op": "pslm.emit_receipt", "status": "OK"},
        ],
    }
    result = PSLMAgentExecutor().execute_program(program)
    assert result["status"] == "DEGRADED"
    assert result["results"][1]["output"]["status"] == "REFUSED_AUTHORITY"
    assert result["pslm_receipt"]["status"] == "DEGRADED"
    assert audit_pslm_motion_receipt(result["pslm_receipt"])["status"] == "PASS"


def test_stream_vision_keeps_binary_image_bytes_out_of_text_compiler() -> None:
    image_bytes = b"\x89PNG\r\n\x1a\nA penguin is cold-blooded."
    encoded = base64.b64encode(image_bytes).decode("ascii")
    program = {
        "schema": PSLM_AGENT_PROGRAM_SCHEMA,
        "ops": [
            {"op": "pslm.init", "max_local_bytes": 4096, "init_dim": 12},
            {
                "op": "pslm.stream_vision",
                "chunks_base64": [encoded],
                "media_type": "image/png",
                "dimension": 8,
                "window_size": 16,
                "max_local_bytes": 4096,
            },
        ],
    }
    executor = PSLMAgentExecutor()
    result = executor.execute_program(program)
    vision = result["results"][1]["output"]
    assert vision["compiled_axioms"] == 0
    assert vision["windows_skipped_unmapped"] == 1
    assert ("penguin", "is_a", "cold-blooded") not in executor.pslm.horn.axioms


def test_pslm_dsl_supports_base64_ingest_and_restore() -> None:
    encoded = "UGhvdG9uIGlzIGEgYm9zb24u"
    program = parse_pslm_dsl(
        "init max_local_bytes=65536 init_dim=12\n"
        "ingest url=agent://dsl/base64 base64=" + encoded + "\n"
        "restore path=/tmp/pslm-snapshot.json"
    )
    assert program["ops"][1]["base64"] == encoded
    assert program["ops"][2] == {
        "op": "pslm.restore",
        "path": "/tmp/pslm-snapshot.json",
    }


def test_vl_pslm_cli_end_to_end_machine_json(tmp_path: Path) -> None:
    # 1. vl pslm schema
    rc, schema = _run_vl_cli(["pslm", "schema"])
    assert rc == 0
    assert schema["schema"] == "vl.pslm-agent-schema.v1"
    assert "pslm.vllang_bridge" in schema["ops"]
    assert schema == get_pslm_agent_schema()

    # 2. vl pslm bench
    rc, bench = _run_vl_cli(["pslm", "bench"])
    assert rc == 0
    assert bench["ok"] is True
    assert audit_pslm_motion_receipt(bench["receipt"])["status"] == "PASS"

    # 3. vl pslm audit on emitted receipt
    rcpt_path = tmp_path / "bench_receipt.json"
    rcpt_path.write_text(json.dumps(bench["receipt"], sort_keys=True) + "\n", encoding="utf-8")
    rc, aud = _run_vl_cli(["pslm", "audit", "--receipt", str(rcpt_path)])
    assert rc == 0
    assert aud["status"] == "PASS"

    # 4. Live loopback vl pslm forage + snapshot + vl pslm query
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            body = b"<html><body><p>Photon is a boson. Boson carries force.</p></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("ETag", '"cli-v1"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        seed = _u("http", f"127.0.0.1:{port}/index.html")
        snap_out = tmp_path / "foraged.json"
        rc, fres = _run_vl_cli(
            [
                "pslm",
                "forage",
                "--seed",
                seed,
                "--allow-host",
                "127.0.0.1",
                "--allow-loopback",
                "--query",
                "photon boson",
                "--max-pages",
                "2",
                "--snapshot-out",
                str(snap_out),
            ]
        )
        assert rc == 0
        assert fres["status"] == "OK"
        assert snap_out.is_file()
        assert audit_pslm_motion_receipt(fres["pslm_receipt"])["status"] == "PASS"

        # 5. vl pslm query against saved snapshot
        rc, qres = _run_vl_cli(["pslm", "query", "--snapshot", str(snap_out), "--triple", "photon,is_a,boson"])
        assert rc == 0
        assert qres["status"] == "OK"
        assert qres["results"][1]["output"]["k3"] == "true"
        assert qres["results"][2]["output"]["abstained"] is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_pslm_agent_ir_constraint_ops_and_dual_py_js_audit_parity(tmp_path: Path) -> None:
    """Verify pslm.solve_constraints + pslm.audit_horn_constraints + Python/Node dual audit parity."""
    from adapters.intelligence.pslm_agent_ir import (
        execute_pslm_agent_program,
        parse_pslm_dsl,
    )
    from verifiers.audit import AuditError, audit_constraint_motion_receipt

    # 1. JSON-IR program executing SAT + UNSAT lifted constraint solves AND Horn mutex audit
    program = {
        "schema": "vl.pslm-agent-program.v1",
        "ops": [
            {"op": "pslm.init", "max_local_bytes": 32768, "init_dim": 8},
            {
                "op": "pslm.ingest_payload",
                "url": "https://example.invalid/physics.txt",
                "text": "Photon is a boson. Boson is a particle.",
                "media_type": "text/plain",
            },
            {
                "op": "pslm.solve_constraints",
                "n_variables": 3,
                "clauses": [
                    [[0, 1], [1, 1]],
                    [[0, -1], [2, 1]],
                    [[1, -1], [2, -1]],
                ],
            },
            {
                "op": "pslm.solve_constraints",
                "n_variables": 2,
                "clauses": [
                    [[0, 1], [1, 1]],
                    [[0, 1], [1, -1]],
                    [[0, -1], [1, 1]],
                    [[0, -1], [1, -1]],
                ],
            },
            {
                "op": "pslm.audit_horn_constraints",
                "mutex_groups": [
                    [["photon", "is_a", "boson"], ["photon", "is_a", "particle"]],
                ],
            },
        ],
    }
    res = execute_pslm_agent_program(program)
    assert res["status"] == "OK"
    sat_out = res["results"][2]["output"]
    unsat_out = res["results"][3]["output"]
    horn_out = res["results"][4]["output"]
    assert sat_out["status"] == "SAT"
    assert unsat_out["status"] == "UNSAT"
    assert horn_out["status"] == "UNSAT"
    assert horn_out["k3"] == "false"

    # 2. Verify bit-identical dual zero-import audit parity between audit.py and audit.mjs!
    vl_root = Path(__file__).resolve().parents[1]
    for label, rcpt in (
        ("sat", sat_out["constraint_receipt"]),
        ("unsat", unsat_out["constraint_receipt"]),
        ("horn", horn_out["constraint_receipt"]),
    ):
        py_direct = audit_constraint_motion_receipt(rcpt)
        assert py_direct["status"] == "PASS"

        bundle_path = tmp_path / f"constraint_{label}.json"
        bundle_path.write_text(
            json.dumps(rcpt, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        p_py = subprocess.run(
            [sys.executable, str(vl_root / "verifiers" / "audit.py"), "--bundle", str(bundle_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        p_js = subprocess.run(
            ["node", str(vl_root / "verifiers" / "audit.mjs"), "--bundle", str(bundle_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_py.returncode == 0, p_py.stderr
        assert p_js.returncode == 0, p_js.stderr
        out_py = json.loads(p_py.stdout)
        out_js = json.loads(p_js.stdout)
        assert out_py == out_js == py_direct

    # 3. Verify tampered constraint receipt fails closed in BOTH audit.py and audit.mjs!
    forged = dict(sat_out["constraint_receipt"])
    forged["unsatisfied"] = 1
    with pytest.raises(AuditError):
        audit_constraint_motion_receipt(forged)
    forged_path = tmp_path / "constraint_forged.json"
    forged_path.write_text(json.dumps(forged, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    p_js_bad = subprocess.run(
        ["node", str(vl_root / "verifiers" / "audit.mjs"), "--bundle", str(forged_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_js_bad.returncode != 0

    # 4. Verify DSL verb `audit_horn` compiles cleanly!
    dsl_prog = parse_pslm_dsl(
        'init max_local_bytes=16384 init_dim=8\n'
        'ingest url=https://example.invalid/a text="Photon is a boson."\n'
        'audit_horn seed=7\n'
    )
    assert dsl_prog["ops"][-1] == {"op": "pslm.audit_horn_constraints", "seed": 7}
    dsl_res = execute_pslm_agent_program(dsl_prog)
    assert dsl_res["results"][-1]["output"]["k3"] == "true"

    # 5. Verify `python -m vl pslm audit --receipt` dispatches `vl.constraint-motion.v1`!
    sat_path = tmp_path / "constraint_sat.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{vl_root / 'python'}{os.pathsep}{vl_root}"
    p_cli = subprocess.run(
        [sys.executable, "-m", "vl", "pslm", "audit", "--receipt", str(sat_path)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert p_cli.returncode == 0, p_cli.stderr
    assert json.loads(p_cli.stdout) == audit_constraint_motion_receipt(sat_out["constraint_receipt"])

    # 6. Verify Py/JS strict edge parity (NEL whitespace, unsatisfied > clauses, UNSAT/UNRESOLVED bounds, zero cert)!
    from verifiers.audit import domain_digest

    base_body = {k: v for k, v in sat_out["constraint_receipt"].items() if k != "receipt_digest"}
    for idx, bad_body in enumerate(
        (
            {**base_body, "decided_by_stage": "\u0085"},
            {**base_body, "status": "UNSAT", "assignment_sha256": "0" * 64, "unsatisfied": 999},
            {**base_body, "status": "UNSAT", "assignment_sha256": "0" * 64, "unsatisfied": 0},
            {**base_body, "status": "UNRESOLVED", "unsatisfied": 0},
            {**base_body, "certificate_sha256": "0" * 64},
        )
    ):
        sealed_bad = {**bad_body, "receipt_digest": domain_digest("vl.constraint-motion.v1", bad_body)}
        bp = tmp_path / f"constraint_edge_bad_{idx}.json"
        bp.write_text(json.dumps(sealed_bad, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        rp = subprocess.run(
            [sys.executable, str(vl_root / "verifiers" / "audit.py"), "--bundle", str(bp)],
            capture_output=True,
            text=True,
            check=False,
        )
        rj = subprocess.run(
            ["node", str(vl_root / "verifiers" / "audit.mjs"), "--bundle", str(bp)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert rp.returncode != 0, f"audit.py unexpectedly accepted edge case {idx}"
        assert rj.returncode != 0, f"audit.mjs unexpectedly accepted edge case {idx}"

    # 7. Verify `pslm.solve_constraints` rejects malformed clauses and bools fail-closed!
    for bad_op in (
        {"op": "pslm.solve_constraints", "clauses": [[[0, 0]]], "n_variables": 1},
        {"op": "pslm.solve_constraints", "clauses": [[[-1, 1]]], "n_variables": 1},
        {"op": "pslm.solve_constraints", "clauses": [[[3, 1]]], "n_variables": 2},
        {"op": "pslm.solve_constraints", "clauses": [[[True, 1]]], "n_variables": 2},
    ):
        with pytest.raises(ValueError):
            execute_pslm_agent_program({"schema": "vl.pslm-agent-program.v1", "ops": [bad_op]})

    # 8. Verify `pslm.verify_rup_refutation` delegates live to `vl.rup-verifier`!
    rup_prog = execute_pslm_agent_program(
        {
            "schema": "vl.pslm-agent-program.v1",
            "ops": [
                {
                    "op": "pslm.verify_rup_refutation",
                    "n_vars": 2,
                    "formula_clauses": [[1, 2], [1, -2], [-1, 2], [-1, -2]],
                    "proof_clauses": [[1], []],
                },
            ],
        }
    )
    assert rup_prog["status"] == "OK"
    rup_out = rup_prog["results"][0]["output"]
    assert rup_out["status"] == "verified"
    assert rup_out["valid"] is True
    assert len(rup_out["result_sha256"]) == 64
