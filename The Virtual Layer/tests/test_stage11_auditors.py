"""Stage 11 Phase 2A — Zero-Import Cross-Language Auditor Parity Suite (14 -> 17 Schemas).

Exercises REAL generated receipts from all 3 Stage 11 pillars:
1. Pillar 1 (`vl.gcpu-relay.v1` from `adapters.gcpu_workspace`)
2. Pillar 2 (`vl.workspace-coherence.v1` from `vl.cloud_coherence` — both coherent H^1=0 and split-brain H^1!=0)
3. Pillar 3 (`vl.hardware-realizer.v1` from `adapters.hardware_synth` — both Moore quotient & VLKC RTL)

through BOTH zero-import standalone CLI verifiers (`verifiers/audit.py` and `node verifiers/audit.mjs`),
asserting bit-identical PASS on genuine receipts and fail-closed rejection on tampered receipts.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from adapters.gcpu_workspace import (
    key_state_capsule_to_vl1,
    sign_vl1_capsule,
    step_vl1_capsule,
)
from adapters.hardware_synth import (
    ObservationTransitionSample,
    detect_iverilog_backend,
    form_minimal_moore_quotient,
    synthesize_moore_from_observations,
    verify_moore_quotient_rtl,
    verify_vlkc_capsule_rtl,
)
from vl.canonical import Ed25519Keypair
from vl.capsule import KeyStateCapsule
from vl.cloud_coherence import (
    CoherenceConstraint,
    SurfaceState,
    WorkspaceSnapshot,
    audit_workspace_coherence,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PY = WORKSPACE_ROOT / "verifiers" / "audit.py"
AUDIT_MJS = WORKSPACE_ROOT / "verifiers" / "audit.mjs"


def _run_both_auditors(
    tmp_path: Path, name: str, bundle: dict[str, Any], *, expect_pass: bool
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(bundle, sort_keys=True), encoding="utf-8")

    py_proc = subprocess.run(
        [sys.executable, str(AUDIT_PY), "--bundle", str(path)],
        capture_output=True,
        text=True,
        timeout=20,
        shell=False,
    )
    js_proc = subprocess.run(
        ["node", str(AUDIT_MJS), "--bundle", str(path)],
        capture_output=True,
        text=True,
        timeout=20,
        shell=False,
    )
    if expect_pass:
        assert py_proc.returncode == 0, f"audit.py failed: {py_proc.stderr}"
        assert js_proc.returncode == 0, f"audit.mjs failed: {js_proc.stderr}"
        py_res = json.loads(py_proc.stdout)
        js_res = json.loads(js_proc.stdout)
        assert py_res["status"] == "PASS"
        assert js_res["status"] == "PASS"
        assert py_res["receipt_digest"] == js_res["receipt_digest"]
        return py_res, js_res
    assert py_proc.returncode != 0, f"audit.py unexpectedly accepted tampered {name}"
    assert js_proc.returncode != 0, f"audit.mjs unexpectedly accepted tampered {name}"
    return None, None


def test_auditor_selftests_17_schemas_parity() -> None:
    py_proc = subprocess.run(
        [sys.executable, str(AUDIT_PY), "--selftest"],
        capture_output=True,
        text=True,
        timeout=20,
        shell=False,
    )
    js_proc = subprocess.run(
        ["node", str(AUDIT_MJS), "--selftest"],
        capture_output=True,
        text=True,
        timeout=20,
        shell=False,
    )
    assert py_proc.returncode == 0, py_proc.stderr
    assert js_proc.returncode == 0, js_proc.stderr
    py_out = json.loads(py_proc.stdout)
    js_out = json.loads(js_proc.stdout)
    assert py_out["status"] == "PASS" and js_out["status"] == "PASS"
    assert py_out["stage11_checks"] == 10
    assert js_out["stage11_checks"] == 10


def test_pillar1_gcpu_relay_receipt_cross_language_audit(tmp_path: Path) -> None:
    seed_hex = bytes(range(32)).hex()
    kp = Ed25519Keypair.from_seed(bytes(range(32)))
    cap = KeyStateCapsule.from_lcg(
        capsule_id="auditor-s11-lcg",
        a=1103515245,
        c=12345,
        modulus=2**31,
        x0=42,
    )
    _vl1_dict, vl1_token = key_state_capsule_to_vl1(
        cap,
        node_id="auditor-sender",
        seed32_hex=seed_hex,
        delta_steps=1000,
    )
    stepped = step_vl1_capsule(
        vl1_token,
        worker_node_id="auditor-worker",
        worker_seed32_hex=seed_hex,
        trusted_sender_pubkeys={"auditor-sender": kp.public_key_hex},
        verify_parity=True,
        include_wasm_parity=True,
    )
    receipt = stepped["receipt"]

    py_res, js_res = _run_both_auditors(tmp_path, "gcpu_relay_ok", receipt, expect_pass=True)
    assert py_res is not None and js_res is not None
    assert py_res["receipt_digest"] == receipt["receipt_digest"]
    assert js_res["peak_resident_bytes"] == receipt["peak_resident_bytes"]

    # Tampered receipt_digest MUST fail on both
    bad_dg = copy.deepcopy(receipt)
    bad_dg["receipt_digest"] = "0" * 64
    _run_both_auditors(tmp_path, "gcpu_relay_bad_dg", bad_dg, expect_pass=False)

    # Bounded RAM violation (peak_resident_bytes > max_local_bytes) MUST fail on both
    bad_ram = copy.deepcopy(receipt)
    bad_ram["peak_resident_bytes"] = bad_ram["max_local_bytes"] + 1
    _run_both_auditors(tmp_path, "gcpu_relay_bad_ram", bad_ram, expect_pass=False)


def test_pillar2_workspace_coherence_receipt_cross_language_audit(tmp_path: Path) -> None:
    constraints = (
        CoherenceConstraint(
            edge_id="coh:lineage_vs_mailbox",
            src_surface="registry:lineage_highwater",
            dst_surface="registry:mailbox_queue",
            enforce_digest=True,
            description="Lineage vs Mailbox",
        ),
        CoherenceConstraint(
            edge_id="coh:lineage_vs_boot",
            src_surface="registry:lineage_highwater",
            dst_surface="drive:boot_head",
            enforce_digest=True,
            description="Lineage vs BootHead",
        ),
    )
    # 1. Coherent (H^1 == 0) snapshot
    coh_snap = WorkspaceSnapshot(
        source_mode="offline_fixture",
        surfaces=(
            SurfaceState("registry:lineage_highwater", "registry", 24, 100, "a" * 64, "OK", "ok"),
            SurfaceState("registry:mailbox_queue", "registry", 24, 100, "a" * 64, "OK", "ok"),
            SurfaceState("drive:boot_head", "drive", 24, 100, "a" * 64, "OK", "ok"),
        ),
        integrity_alu_verdict="ALL_INVARIANTS_GREEN",
        stale_clock_actor_count=0,
        unsealed_proposals=(),
        local_git_heads={"VL-E": "a236518"},
    )
    coh_receipt = audit_workspace_coherence(coh_snap, constraints=constraints)
    py_ok, js_ok = _run_both_auditors(tmp_path, "coherence_ok", coh_receipt, expect_pass=True)
    assert py_ok is not None and js_ok is not None
    assert py_ok["coherent"] is True and js_ok["coherent"] is True

    # 2. Split-brain (H^1 != 0) snapshot with exact-Q Fredholm obstruction
    split_snap = WorkspaceSnapshot(
        source_mode="offline_fixture",
        surfaces=(
            SurfaceState("registry:lineage_highwater", "registry", 20, 100, "a" * 64, "OK", "ok"),
            SurfaceState("registry:mailbox_queue", "registry", 17, 90, "b" * 64, "OK", "lag"),
            SurfaceState("drive:boot_head", "drive", 23, 120, "c" * 64, "OK", "ahead"),
        ),
        integrity_alu_verdict="ALL_INVARIANTS_GREEN",
        stale_clock_actor_count=0,
        unsealed_proposals=("frag_test.json",),
        local_git_heads={"VL-E": "a236518"},
    )
    split_receipt = audit_workspace_coherence(split_snap, constraints=constraints)
    py_sp, js_sp = _run_both_auditors(tmp_path, "coherence_split", split_receipt, expect_pass=True)
    assert py_sp is not None and js_sp is not None
    assert py_sp["coherent"] is False and js_sp["coherent"] is False
    assert py_sp["h1_obstruction_count"] >= 1

    # Tampered coherent flag MUST fail on both
    bad_flag = copy.deepcopy(split_receipt)
    bad_flag["coherent"] = True
    _run_both_auditors(tmp_path, "coherence_bad_flag", bad_flag, expect_pass=False)

    # Tampered exact-Q sheaf_bundle cochain MUST fail on both
    bad_sheaf = copy.deepcopy(coh_receipt)
    bad_sheaf["sheaf_bundle"]["cochain_c"] = ["99"]
    _run_both_auditors(tmp_path, "coherence_bad_sheaf", bad_sheaf, expect_pass=False)


def test_pillar3_hardware_realizer_receipt_cross_language_audit(tmp_path: Path) -> None:
    if not detect_iverilog_backend()["available"]:
        pytest.skip("iverilog/vvp unavailable on this host")

    # 1. Real Moore Quotient RTL receipt
    samples = [
        ObservationTransitionSample(
            from_state=f"s{i}",
            action="inc",
            to_state=f"s{(i + 1) % 8}",
            from_obs={"parity": i % 2},
            to_obs={"parity": (i + 1) % 2},
        )
        for i in range(8)
    ]
    machine = synthesize_moore_from_observations(
        samples, initial_state="s0", fields=("parity",), actions=("inc",)
    )
    quotient = form_minimal_moore_quotient(machine, ("parity",))
    moore_receipt = verify_moore_quotient_rtl(
        machine, quotient, [0, 0, 0, 0, 0], module_name="vl_audit_moore"
    )
    py_m, js_m = _run_both_auditors(tmp_path, "hw_moore_ok", moore_receipt, expect_pass=True)
    assert py_m is not None and js_m is not None
    assert py_m["artifact_kind"] == "moore_quotient" and js_m["artifact_kind"] == "moore_quotient"

    # 2. Real VLKC LCG RTL receipt
    lcg = KeyStateCapsule.from_lcg(
        capsule_id="auditor-s11-hw-lcg",
        a=6364136223846793005,
        c=1442695040888963407,
        modulus=(1 << 63) - 25,
        x0=77,
    )
    vlkc_receipt = verify_vlkc_capsule_rtl(lcg, steps=6, include_wasm=True)
    py_v, js_v = _run_both_auditors(tmp_path, "hw_vlkc_ok", vlkc_receipt, expect_pass=True)
    assert py_v is not None and js_v is not None
    assert py_v["artifact_kind"] == "vlkc_capsule" and js_v["artifact_kind"] == "vlkc_capsule"

    # Tampered float compression_ratio MUST fail on both
    bad_float = copy.deepcopy(moore_receipt)
    bad_float["compression_ratio"] = 4.0
    _run_both_auditors(tmp_path, "hw_bad_float", bad_float, expect_pass=False)

    # Bare-string interpreters_verified MUST fail on both
    bad_interps = copy.deepcopy(vlkc_receipt)
    bad_interps["interpreters_verified"] = "verilog_iverilog"
    _run_both_auditors(tmp_path, "hw_bad_interps", bad_interps, expect_pass=False)
