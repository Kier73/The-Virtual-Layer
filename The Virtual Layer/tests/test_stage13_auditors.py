"""Stage 13 Pillar 3 tests: 19-Schema Zero-Import Auditors & VL-Fleet Native `eg2_online_expand`."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PY = WORKSPACE_ROOT / "verifiers" / "audit.py"
AUDIT_MJS = WORKSPACE_ROOT / "verifiers" / "audit.mjs"

from adapters.intelligence.procedural_safetensors import (
    EG2_EXPANSION_SCHEMA,
    OnlineSafetensorsExpander,
    verify_eg2_expansion_receipt,
)
from vl.canonical import domain_digest
from vl.fleet import (
    ContinuousFleetEngine,
    FleetTask,
    VALID_TASK_KINDS,
    verify_fleet_dispatch_receipt,
)


def _run_auditor(
    cmd: list[str], bundle: dict[str, Any], tmp_path: Path, name: str
) -> subprocess.CompletedProcess[str]:
    p = tmp_path / name
    p.write_text(json.dumps(bundle, sort_keys=True, allow_nan=False), encoding="utf-8")
    return subprocess.run(
        [*cmd, "--bundle", str(p)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _assert_both_auditors_pass(
    bundle: dict[str, Any], tmp_path: Path, tag: str
) -> tuple[dict[str, Any], dict[str, Any]]:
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


def _resign_eg2(receipt: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    body.update(overrides)
    return {**body, "receipt_digest": domain_digest(EG2_EXPANSION_SCHEMA, body)}


def test_auditors_selftest_stage13_parity() -> None:
    """Both zero-import standalone auditors pass --selftest with identical stage13_checks."""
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
    assert py_out["stage13_checks"] >= 10
    assert py_out["stage13_checks"] == js_out["stage13_checks"]
    assert py_out["stage12_checks"] == js_out["stage12_checks"]


def test_auditors_zero_external_import_invariant() -> None:
    """verifiers/audit.py and verifiers/audit.mjs MUST remain strictly zero external imports."""
    tree = ast.parse(AUDIT_PY.read_text(encoding="utf-8"))
    forbidden_roots = {"vl", "vl_core", "adapters", "numpy", "scipy", "torch", "safetensors"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots

    mjs_src = AUDIT_MJS.read_text(encoding="utf-8")
    for m in re.finditer(r'^\s*import\s+.*?\s+from\s+"([^"]+)"', mjs_src, flags=re.MULTILINE):
        assert m.group(1).startswith("node:"), f"Non-builtin import in audit.mjs: {m.group(1)}"


def test_real_eg2_expansion_receipt_dual_audit_and_tamper_refusal(tmp_path: Path) -> None:
    """Real `vl.eg2-fleet-expansion.v1` receipts pass BOTH auditors; tampered/forged fail closed."""
    rng = np.random.default_rng(2026)
    expander = OnlineSafetensorsExpander(
        d_in=64,
        d_out=64,
        rank=4,
        fleet_id="stage13-audit-fleet",
        specialist_id="eg2_spec_audit",
        learning_rate=0.06,
        seed=2026,
    )
    queries = rng.standard_normal((12, 64))
    rot_q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    positives = (queries @ rot_q) + 0.05 * rng.standard_normal((12, 64))

    for _ in range(8):
        expander.train_step(queries, positives)
    grow = expander.maybe_expand_rank(delta_r=4, force=True)
    assert grow["expanded"] is True
    assert grow["rank_after"] == 8
    lift = expander.expand_mrl_dim(128)
    assert lift["mrl_dims"] == [64, 128]
    for _ in range(8):
        expander.train_step(queries, positives)

    blob, receipt = expander.emit_safetensors_bytes(
        expansion_kind="rank_growth",
        specialist_count_before=2,
        specialist_count_after=4,
        rank_before=4,
        wh_min_cosine_ppm=999_950,
    )
    assert len(blob) == receipt["safetensors_bytes"]
    assert receipt["loss_after_ppm"] < receipt["loss_before_ppm"]
    ok, errs = verify_eg2_expansion_receipt(receipt)
    assert ok, errs

    py_res, _ = _assert_both_auditors_pass(receipt, tmp_path, "real_eg2")
    assert py_res["receipt_digest"] == receipt["receipt_digest"]
    assert py_res["rank_before"] == 4
    assert py_res["rank_after"] == 8
    assert py_res["specialist_count_before"] == 2
    assert py_res["specialist_count_after"] == 4
    assert py_res["wh_min_cosine_ppm"] == 999_950

    # Fail-closed tamper & semantic forgery controls (both raw tamper and re-digested forgeries!)
    for tag, bad_bundle in (
        ("tampered_digest", {**receipt, "receipt_digest": "0" * 64}),
        ("shrunk_rank", _resign_eg2(receipt, rank_before=8, rank_after=4)),
        ("shrunk_specialists", _resign_eg2(receipt, specialist_count_before=4, specialist_count_after=2)),
        ("wh_cosine_too_high", _resign_eg2(receipt, wh_min_cosine_ppm=1_000_001)),
        ("wh_cosine_negative", _resign_eg2(receipt, wh_min_cosine_ppm=-1)),
        ("float_loss", {**receipt, "loss_after_ppm": 123.5}),
        ("float_rank", {**receipt, "rank_after": 8.5}),
        ("float_wh_cos", {**receipt, "wh_min_cosine_ppm": 999_900.5}),
        ("unsorted_mrl", _resign_eg2(receipt, mrl_dims=[128, 64])),
        ("empty_mrl", _resign_eg2(receipt, mrl_dims=[])),
        ("zero_mrl", _resign_eg2(receipt, mrl_dims=[0, 64])),
        ("bad_kind", _resign_eg2(receipt, expansion_kind="unknown_expand")),
        ("tiny_safetensors", _resign_eg2(receipt, safetensors_bytes=15)),
        ("zero_tensors", _resign_eg2(receipt, tensor_count=0)),
        ("extra_key", {**receipt, "forged_extra": 1}),
    ):
        _assert_both_auditors_fail(bad_bundle, tmp_path, tag)


def test_fleet_engine_native_eg2_online_expand_end_to_end(tmp_path: Path) -> None:
    """ContinuousFleetEngine.tick() executes `eg2_online_expand` and emits BOTH verified receipts."""
    assert "eg2_online_expand" in VALID_TASK_KINDS

    wal_path = tmp_path / "fleet_stage13.wal.jsonl"
    engine = ContinuousFleetEngine(fleet_id="vl-stage13-fleet", wal_path=wal_path)

    task = FleetTask(
        task_id="eg2-expand-001",
        source_channel="gdrive_mailbox",
        kind="eg2_online_expand",
        payload={
            "d_in": 64,
            "d_out": 64,
            "delta_r": 4,
            "expansion_kind": "rank_growth",
            "lr_ppm": 60_000,
            "rank": 4,
            "seed": 4242,
            "specialist_count_before": 2,
            "specialist_count_after": 4,
            "specialist_id": "eg2_vl_core",
            "steps": 14,
            "target_mrl_dim": 128,
            "wh_min_cosine_ppm": 999_980,
        },
        idempotency_key="idem-eg2-expand-001",
        priority=5,
        created_utc="2026-12-06T21:30:00Z",
    )
    engine.submit_task(task)
    dispatch_receipt = engine.tick()

    # 1. Verify `vl.fleet-dispatch.v1` receipt
    ok_fd, errs_fd = verify_fleet_dispatch_receipt(dispatch_receipt)
    assert ok_fd, errs_fd
    assert dispatch_receipt["schema"] == "vl.fleet-dispatch.v1"
    assert dispatch_receipt["tasks_ingested"] == 1
    assert dispatch_receipt["tasks_executed"] == 1
    assert dispatch_receipt["tasks_deduplicated"] == 0
    assert dispatch_receipt["tasks_refused"] == 0
    assert dispatch_receipt["task_results"][0]["kind"] == "eg2_online_expand"
    assert dispatch_receipt["task_results"][0]["status"] == "EXECUTED"

    # 2. Verify emitted `vl.eg2-fleet-expansion.v1` receipt
    exp_receipt = engine.last_expansion_receipt
    assert exp_receipt is not None
    ok_eg2, errs_eg2 = verify_eg2_expansion_receipt(exp_receipt)
    assert ok_eg2, errs_eg2
    assert exp_receipt["schema"] == "vl.eg2-fleet-expansion.v1"
    assert exp_receipt["fleet_id"] == "vl-stage13-fleet"
    assert exp_receipt["rank_before"] == 4
    assert exp_receipt["rank_after"] == 8
    assert exp_receipt["mrl_dims"] == [64, 128]
    assert exp_receipt["specialist_count_before"] == 2
    assert exp_receipt["specialist_count_after"] == 4
    assert exp_receipt["loss_after_ppm"] < exp_receipt["loss_before_ppm"]

    task_out = engine.get_task_output("eg2-expand-001")
    assert task_out is not None
    assert task_out["receipt_digest"] == exp_receipt["receipt_digest"]
    assert task_out["safetensors_sha256"] == exp_receipt["safetensors_sha256"]

    # 3. Dual-audit BOTH receipts in audit.py and audit.mjs with bit-identical parity
    fd_py, _ = _assert_both_auditors_pass(dispatch_receipt, tmp_path, "e2e_dispatch")
    assert fd_py["tasks_executed"] == 1
    eg2_py, _ = _assert_both_auditors_pass(exp_receipt, tmp_path, "e2e_expansion")
    assert eg2_py["receipt_digest"] == exp_receipt["receipt_digest"]

    # 4. WAL idempotency deduplication on duplicate submission
    engine.submit_task(task)
    dispatch_dup = engine.tick()
    assert dispatch_dup["tasks_executed"] == 0
    assert dispatch_dup["tasks_deduplicated"] == 1
    assert dispatch_dup["task_results"][0]["status"] == "DEDUPLICATED"
    _assert_both_auditors_pass(dispatch_dup, tmp_path, "e2e_dispatch_dedup")


def test_fleet_engine_eg2_online_expand_fail_closed_refusal(tmp_path: Path) -> None:
    """Invalid `eg2_online_expand` payloads fail closed as REFUSED while dispatch receipt stays valid."""
    engine = ContinuousFleetEngine(
        fleet_id="vl-stage13-refuse",
        wal_path=tmp_path / "fleet_refuse.wal.jsonl",
    )
    engine.submit_task(
        FleetTask(
            task_id="eg2-bad-001",
            source_channel="http_daemon",
            kind="eg2_online_expand",
            payload={"expansion_kind": "invalid_kind"},
            idempotency_key="idem-eg2-bad-001",
        )
    )
    rcpt = engine.tick()
    assert rcpt["tasks_refused"] == 1
    assert rcpt["tasks_executed"] == 0
    assert rcpt["task_results"][0]["status"] == "REFUSED"
    assert engine.last_expansion_receipt is None
    _assert_both_auditors_pass(rcpt, tmp_path, "e2e_refused")
