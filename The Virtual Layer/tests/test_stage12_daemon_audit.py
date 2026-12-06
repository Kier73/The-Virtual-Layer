"""Stage 12 Pillar 3 tests: Networked Fleet Control Plane (`VLDaemon` + MCP + 18-Schema Auditors)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PY = WORKSPACE_ROOT / "verifiers" / "audit.py"
AUDIT_MJS = WORKSPACE_ROOT / "verifiers" / "audit.mjs"

from vl.authority import AuthorityRefusedError
from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime
from vl.ir import VLRouterError
from vl.mcp_server import VLMcpServer


def _run_auditor(cmd: list[str], bundle: dict[str, Any], tmp_path: Path, name: str) -> subprocess.CompletedProcess[str]:
    p = tmp_path / name
    p.write_text(json.dumps(bundle, sort_keys=True, allow_nan=False), encoding="utf-8")
    return subprocess.run(
        [*cmd, "--bundle", str(p)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _assert_both_auditors_pass(bundle: dict[str, Any], tmp_path: Path, tag: str) -> tuple[dict[str, Any], dict[str, Any]]:
    py_proc = _run_auditor([sys.executable, str(AUDIT_PY)], bundle, tmp_path, f"{tag}_py.json")
    assert py_proc.returncode == 0, f"audit.py failed: {py_proc.stderr or py_proc.stdout}"
    js_proc = _run_auditor(["node", str(AUDIT_MJS)], bundle, tmp_path, f"{tag}_js.json")
    assert js_proc.returncode == 0, f"audit.mjs failed: {js_proc.stderr or js_proc.stdout}"
    py_res = json.loads(py_proc.stdout)
    js_res = json.loads(js_proc.stdout)
    assert py_res == js_res
    assert py_res["status"] == "PASS"
    return py_res, js_res


def _assert_both_auditors_fail(bundle: dict[str, Any], tmp_path: Path, tag: str) -> None:
    py_proc = _run_auditor([sys.executable, str(AUDIT_PY)], bundle, tmp_path, f"{tag}_bad_py.json")
    assert py_proc.returncode != 0, f"audit.py unexpectedly accepted tampered bundle {tag}"
    js_proc = _run_auditor(["node", str(AUDIT_MJS)], bundle, tmp_path, f"{tag}_bad_js.json")
    assert js_proc.returncode != 0, f"audit.mjs unexpectedly accepted tampered bundle {tag}"


def test_auditors_selftest_stage12_parity() -> None:
    """Both zero-import standalone auditors pass --selftest with identical stage12_checks."""
    py_proc = subprocess.run(
        [sys.executable, str(AUDIT_PY), "--selftest"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert py_proc.returncode == 0, py_proc.stderr or py_proc.stdout
    js_proc = subprocess.run(
        ["node", str(AUDIT_MJS), "--selftest"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert js_proc.returncode == 0, js_proc.stderr or js_proc.stdout

    py_out = json.loads(py_proc.stdout)
    js_out = json.loads(js_proc.stdout)
    assert py_out["status"] == "PASS"
    assert js_out["status"] == "PASS"
    assert py_out["stage12_checks"] >= 8
    assert py_out["stage12_checks"] == js_out["stage12_checks"]


def test_daemon_http_fleet_roundtrip_auth_wal_dedup_and_auditors(tmp_path: Path) -> None:
    """Live VLDaemonHTTPServer round-trip: Bearer auth, 400 fail-closed, task submit, tick, WAL dedup, dual audit."""
    token = "stage12-secret-token-xyz"
    rt = VLDaemonRuntime(tmp_path / "daemon_data")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
    base_url = srv.start_background()
    try:
        # 1. Unauthenticated requests MUST be refused with HTTP 401
        unauth_client = VLDaemonClient(base_url)
        with pytest.raises(AuthorityRefusedError, match="401"):
            unauth_client.fleet_status()
        with pytest.raises(AuthorityRefusedError, match="401"):
            unauth_client.fleet_submit_task({"task_id": "t0", "kind": "status_sync", "idempotency_key": "k0"})
        with pytest.raises(AuthorityRefusedError, match="401"):
            unauth_client.fleet_tick()

        client = VLDaemonClient(base_url, auth_token=token)

        # 2. Malformed tasks MUST fail closed with HTTP 400
        for bad_task in (
            {"kind": "status_sync", "idempotency_key": "k-bad"},  # missing task_id
            {"task_id": "t-bad-kind", "kind": "not_a_kind", "idempotency_key": "k-bad-kind"},
            {"task_id": "t-bad-ch", "kind": "status_sync", "source_channel": "bogus_ch", "idempotency_key": "k-bad-ch"},
            {"task_id": "t-bad-prio", "kind": "status_sync", "idempotency_key": "k-bad-prio", "priority": True},
        ):
            with pytest.raises(VLRouterError, match="400"):
                client.fleet_submit_task(bad_task)

        # 3. Enqueue valid task -> tick -> verify receipt with BOTH audit.py and audit.mjs
        sub1 = client.fleet_submit_task(
            {
                "idempotency_key": "idem-http-001",
                "kind": "status_sync",
                "payload": {"note": "stage12-live-http"},
                "priority": 10,
                "source_channel": "http_daemon",
                "task_id": "http-task-001",
            }
        )
        assert sub1["accepted"] is True
        assert sub1["pending_count"] == 1

        rcpt1 = client.fleet_tick()
        assert rcpt1["schema"] == "vl.fleet-dispatch.v1"
        assert rcpt1["tick_seq"] == 1
        assert rcpt1["tasks_ingested"] == 1
        assert rcpt1["tasks_executed"] == 1
        assert rcpt1["tasks_deduplicated"] == 0
        assert rcpt1["tasks_refused"] == 0
        assert rcpt1["wal_entry_count"] >= 1
        assert len(rcpt1["task_results"]) == 1
        assert rcpt1["task_results"][0]["status"] == "EXECUTED"

        py_res1, _ = _assert_both_auditors_pass(rcpt1, tmp_path, "http_tick1")
        assert py_res1["receipt_digest"] == rcpt1["receipt_digest"]
        assert py_res1["tasks_executed"] == 1

        # 4. GET /v1/fleet/status reflects live metrics
        snap1 = client.fleet_status()
        assert snap1["tick_seq"] == 1
        assert snap1["pending_count"] == 0
        assert snap1["wal_entry_count"] == rcpt1["wal_entry_count"]
        assert snap1["wal_head_digest"] == rcpt1["wal_head_digest"]
        assert snap1["last_receipt_digest"] == rcpt1["receipt_digest"]

        # 5. Duplicate POST /v1/fleet/tasks with same idempotency_key -> WAL deduplication!
        sub2 = client.fleet_submit_task(
            {
                "idempotency_key": "idem-http-001",
                "kind": "status_sync",
                "payload": {"note": "stage12-live-http"},
                "priority": 10,
                "source_channel": "http_daemon",
                "task_id": "http-task-001-dup",
            }
        )
        assert sub2["accepted"] is True

        rcpt2 = client.fleet_tick()
        assert rcpt2["schema"] == "vl.fleet-dispatch.v1"
        assert rcpt2["tick_seq"] == 2
        assert rcpt2["tasks_ingested"] == 1
        assert rcpt2["tasks_executed"] == 0
        assert rcpt2["tasks_deduplicated"] == 1
        assert rcpt2["tasks_refused"] == 0
        assert rcpt2["task_results"][0]["status"] == "DEDUPLICATED"

        py_res2, _ = _assert_both_auditors_pass(rcpt2, tmp_path, "http_tick2_dedup")
        assert py_res2["tasks_deduplicated"] == 1

        # 6. Tampered real receipts MUST fail closed in BOTH audit.py and audit.mjs
        _assert_both_auditors_fail({**rcpt1, "receipt_digest": "0" * 64}, tmp_path, "tamper_digest")
        _assert_both_auditors_fail({**rcpt1, "tasks_executed": 2}, tmp_path, "tamper_count")
        _assert_both_auditors_fail({**rcpt1, "wal_head_digest": "zzzz"}, tmp_path, "tamper_wal_hex")
        _assert_both_auditors_fail(
            {**rcpt1, "task_results": [{**rcpt1["task_results"][0], "status": "FORGED"}]},
            tmp_path,
            "tamper_enum",
        )
        _assert_both_auditors_fail({**rcpt1, "extra_field": 1}, tmp_path, "tamper_extra_key")
    finally:
        srv.stop()


def test_mcp_fleet_jsonrpc_roundtrip(tmp_path: Path) -> None:
    """MCP JSON-RPC 2.0 round-trip for vl_fleet_submit, vl_fleet_tick, and vl_fleet_status."""
    rt = VLDaemonRuntime(tmp_path / "mcp_data")
    mcp = VLMcpServer(rt)

    # 1. tools/list exposes the new Stage 12 fleet capabilities
    listed = mcp.handle_message({"id": 1, "jsonrpc": "2.0", "method": "tools/list"})
    assert listed is not None
    tool_names = {t["name"] for t in listed["result"]["tools"]}
    assert {"vl_fleet_status", "vl_fleet_submit", "vl_fleet_tick"} <= tool_names

    # 2. Malformed vl_fleet_submit fails closed with isError=True
    bad_call = mcp.handle_message(
        {
            "id": 3,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "arguments": {"idempotency_key": "k-bad", "kind": "invalid_kind", "task_id": "t-bad"},
                "name": "vl_fleet_submit",
            },
        }
    )
    assert bad_call is not None
    assert bad_call["result"]["isError"] is True
    assert bad_call["result"]["structuredContent"]["refused"] is True

    # 3. Valid vl_fleet_submit -> vl_fleet_tick -> vl_fleet_status -> resources/read
    sub_call = mcp.handle_message(
        {
            "id": 4,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "arguments": {
                    "idempotency_key": "idem-mcp-001",
                    "kind": "status_sync",
                    "payload": {"origin": "mcp"},
                    "source_channel": "http_daemon",
                    "task_id": "mcp-task-001",
                },
                "name": "vl_fleet_submit",
            },
        }
    )
    assert sub_call is not None
    assert sub_call["result"]["isError"] is False
    assert sub_call["result"]["structuredContent"]["accepted"] is True

    tick_call = mcp.handle_message(
        {
            "id": 5,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"arguments": {}, "name": "vl_fleet_tick"},
        }
    )
    assert tick_call is not None
    assert tick_call["result"]["isError"] is False
    rcpt = tick_call["result"]["structuredContent"]
    assert rcpt["schema"] == "vl.fleet-dispatch.v1"
    assert rcpt["tasks_executed"] == 1
    _assert_both_auditors_pass(rcpt, tmp_path, "mcp_tick")

    status_call = mcp.handle_message(
        {
            "id": 6,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"arguments": {}, "name": "vl_fleet_status"},
        }
    )
    assert status_call is not None
    assert status_call["result"]["isError"] is False
    snap = status_call["result"]["structuredContent"]
    assert snap["tick_seq"] == 1
    assert snap["last_receipt_digest"] == rcpt["receipt_digest"]
