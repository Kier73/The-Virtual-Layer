"""Stage 14 Pillar 3 Tests: VLDaemon Zero-Trust Mesh Broker (`/v1/mesh/*`) & 20-Schema Zero-Import Auditors (`vl.fab16m-mesh.v1`)."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any

import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(WORKSPACE_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "python"))

from vl.accel import BRIDGE
from vl.authority import AuthorityRefusedError
from vl.canonical import domain_digest
from vl.capsule import KeyStateCapsule
from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime

AUDIT_PY = WORKSPACE_ROOT / "verifiers" / "audit.py"
AUDIT_MJS = WORKSPACE_ROOT / "verifiers" / "audit.mjs"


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
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return exc.code, parsed


def _run_auditor(cmd: list[str], bundle_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*cmd, "--bundle", str(bundle_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _sample_fab16m_receipt(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "address_space_size": 16_777_216,
        "answer_digest": "b" * 64,
        "bit_identical": True,
        "hot_vm_count": 4,
        "max_hot_vms": 64,
        "merge_order_err_ppm": 0,
        "mesh_id": "test-fab16m-mesh",
        "mrl_coarse_dim": 128,
        "mrl_fine_dim": 256,
        "online_delta_applied": True,
        "query_digest": "a" * 64,
        "realizers_used": ["browser_wasm", "python_exact", "rust_native"],
        "routed_loci": [17, 4096, 8_388_608, 16_777_215],
        "schema": "vl.fab16m-mesh.v1",
        "vm_steps_verified": 4000,
    }
    body.update(overrides)
    return {**body, "receipt_digest": domain_digest("vl.fab16m-mesh.v1", body)}


# ============================================================================
# 1. 20-Schema Zero-Import Auditors (`audit.py` + `audit.mjs`)
# ============================================================================


def test_auditors_selftest_stage14_parity() -> None:
    py_proc = subprocess.run(
        [sys.executable, str(AUDIT_PY), "--selftest"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    js_proc = subprocess.run(
        ["node", str(AUDIT_MJS), "--selftest"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    py_res = json.loads(py_proc.stdout)
    js_res = json.loads(js_proc.stdout)
    assert py_res["status"] == "PASS"
    assert js_res["status"] == "PASS"
    assert py_res["stage14_checks"] >= 10
    assert js_res["stage14_checks"] == py_res["stage14_checks"]


def test_auditors_fab16m_receipt_parity_and_tamper_rejection(tmp_path: Path) -> None:
    valid = _sample_fab16m_receipt()
    vp = tmp_path / "valid_fab16m.json"
    vp.write_text(json.dumps(valid, sort_keys=True), encoding="utf-8")

    py_p = _run_auditor([sys.executable, str(AUDIT_PY)], vp)
    js_p = _run_auditor(["node", str(AUDIT_MJS)], vp)
    assert py_p.returncode == 0, py_p.stderr
    assert js_p.returncode == 0, js_p.stderr
    py_out = json.loads(py_p.stdout)
    js_out = json.loads(js_p.stdout)
    assert py_out == js_out
    assert py_out["status"] == "PASS"
    assert py_out["address_space_size"] == 16_777_216
    assert py_out["receipt_digest"] == valid["receipt_digest"]

    bad_cases = [
        {**valid, "receipt_digest": "0" * 64},
        {k: v for k, v in valid.items() if k != "mesh_id"},
        {**valid, "extra_key": 1},
        _sample_fab16m_receipt(address_space_size=16_777_215),
        _sample_fab16m_receipt(routed_loci=[]),
        _sample_fab16m_receipt(routed_loci=[4096, 17]),
        _sample_fab16m_receipt(routed_loci=[16_777_216]),
        _sample_fab16m_receipt(hot_vm_count=0),
        _sample_fab16m_receipt(hot_vm_count=65, max_hot_vms=64),
        _sample_fab16m_receipt(realizers_used=[]),
        _sample_fab16m_receipt(realizers_used=["unknown_node"]),
        _sample_fab16m_receipt(realizers_used=["rust_native", "browser_wasm"]),
        _sample_fab16m_receipt(vm_steps_verified=0),
        _sample_fab16m_receipt(bit_identical=False),
        _sample_fab16m_receipt(mrl_coarse_dim=256, mrl_fine_dim=128),
        _sample_fab16m_receipt(merge_order_err_ppm=1001),
        _sample_fab16m_receipt(merge_order_err_ppm=0.25),
        _sample_fab16m_receipt(online_delta_applied="true"),
        _sample_fab16m_receipt(query_digest="not-hex"),
        _sample_fab16m_receipt(answer_digest="Z" * 64),
    ]
    for idx, bad in enumerate(bad_cases):
        bp = tmp_path / f"bad_{idx}.json"
        bp.write_text(json.dumps(bad), encoding="utf-8")
        r_py = _run_auditor([sys.executable, str(AUDIT_PY)], bp)
        r_js = _run_auditor(["node", str(AUDIT_MJS)], bp)
        assert r_py.returncode != 0, f"audit.py accepted forged case {idx}: {bad}"
        assert r_js.returncode != 0, f"audit.mjs accepted forged case {idx}: {bad}"


def test_auditors_verify_real_fab16m_converse_receipt(tmp_path: Path) -> None:
    from adapters.fab16m_mesh import Fab16MMesh

    mesh = Fab16MMesh(mesh_id="stage14-audit-e2e", max_hot_vms=16)
    res = mesh.converse("Verify exact sparse VM routing over 16.7M loci", top_k=4, steps=250, online_train=True)
    receipt = res["receipt"]
    assert receipt["schema"] == "vl.fab16m-mesh.v1"

    rp = tmp_path / "real_fab16m_receipt.json"
    rp.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")

    py_p = _run_auditor([sys.executable, str(AUDIT_PY)], rp)
    js_p = _run_auditor(["node", str(AUDIT_MJS)], rp)
    assert py_p.returncode == 0, py_p.stderr
    assert js_p.returncode == 0, js_p.stderr
    assert json.loads(py_p.stdout) == json.loads(js_p.stdout)

    # Tampered real receipt must fail closed on both auditors
    tampered = {**receipt, "vm_steps_verified": int(receipt["vm_steps_verified"]) + 1}
    tp = tmp_path / "tampered_real_fab16m_receipt.json"
    tp.write_text(json.dumps(tampered, sort_keys=True), encoding="utf-8")
    assert _run_auditor([sys.executable, str(AUDIT_PY)], tp).returncode != 0
    assert _run_auditor(["node", str(AUDIT_MJS)], tp).returncode != 0


# ============================================================================
# 2. Live VLDaemonHTTPServer Zero-Trust Mesh Broker (`/v1/mesh/*`)
# ============================================================================


def test_daemon_mesh_broker_full_cycle_and_zero_trust_refusal(tmp_path: Path) -> None:
    token = "stage14-mesh-secret-token"
    rt = VLDaemonRuntime(tmp_path / "daemon_data")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
    base_url = srv.start_background()
    try:
        # 1. Strict Bearer auth 401 guard on ALL /v1/mesh/* endpoints
        for method, route, payload in [
            ("GET", "/v1/mesh/status", None),
            ("POST", "/v1/mesh/register", {"node_id": "n1", "substrate": "browser_wasm"}),
            ("POST", "/v1/mesh/enqueue", {}),
            ("POST", "/v1/mesh/claim", {"node_id": "n1"}),
            ("POST", "/v1/mesh/submit", {}),
        ]:
            code_no_auth, _ = _http_raw(f"{base_url}{route}", method=method, body=payload, token=None)
            assert code_no_auth == 401, f"{method} {route} without auth must return 401"
            code_bad_auth, _ = _http_raw(f"{base_url}{route}", method=method, body=payload, token="wrong-token")
            assert code_bad_auth == 401, f"{method} {route} with bad token must return 401"

        client = VLDaemonClient(base_url, auth_token=token)

        # 2. Register heterogeneous nodes + validation guards
        reg_wasm = client.mesh_register(
            {"node_id": "browser-tab-01", "substrate": "browser_wasm", "capabilities": ["vlkc_v1", "sha256"]}
        )
        assert reg_wasm["registered"] is True
        assert reg_wasm["registered_nodes"] == 1

        reg_node = client.mesh_register(
            {"node_id": "node-worker-01", "substrate": "node_wasm", "capabilities": ["vlkc_v1"]}
        )
        assert reg_node["registered_nodes"] == 2

        code_bad_sub, _ = _http_raw(
            f"{base_url}/v1/mesh/register",
            method="POST",
            body={"node_id": "bad-1", "substrate": "quantum_vaporware"},
            token=token,
        )
        assert code_bad_sub == 400

        code_bad_id, _ = _http_raw(
            f"{base_url}/v1/mesh/register",
            method="POST",
            body={"node_id": "../escape", "substrate": "browser_wasm"},
            token=token,
        )
        assert code_bad_id == 400

        # Claim when queue is empty -> {"slice": None}
        empty_claim = client.mesh_claim({"node_id": "browser-tab-01"})
        assert empty_claim == {"slice": None}

        # 3. Enqueue real VLKC capsules across scattered 24-bit loci
        cap_lcg = KeyStateCapsule.from_lcg(
            capsule_id="mesh-lcg-1",
            a=1103515245,
            c=12345,
            modulus=1 << 31,
            x0=42,
        )
        wire_lcg = cap_lcg.to_vlkc_binary()
        enq1 = client.mesh_enqueue(
            {
                "slice_id": "slice-lcg-01",
                "locus_id": 123_456,
                "vlkc_wire_b64": base64.b64encode(wire_lcg).decode("ascii"),
                "delta_steps": 1000,
            }
        )
        assert enq1["enqueued"] is True
        assert enq1["pending_slices"] == 1

        cap_shear = KeyStateCapsule.from_cubic_shear(
            capsule_id="mesh-shear-2",
            x0=0x12345678,
            k=0x00070000,
        )
        wire_shear = cap_shear.to_vlkc_binary()
        enq2 = client.mesh_enqueue(
            {
                "slice_id": "slice-shear-02",
                "locus_id": 16_777_215,
                "vlkc_wire_b64": base64.b64encode(wire_shear).decode("ascii"),
                "delta_steps": 500,
            }
        )
        assert enq2["pending_slices"] == 2

        # Validation guards on enqueue
        for bad_enq in [
            {"slice_id": "bad-loc", "locus_id": 16_777_216, "vlkc_wire_b64": enq1["slice_id"], "delta_steps": 1},
            {"slice_id": "bad-delta", "locus_id": 1, "vlkc_wire_b64": base64.b64encode(wire_lcg).decode("ascii"), "delta_steps": 0},
            {"slice_id": "bad-vlkc", "locus_id": 1, "vlkc_wire_b64": base64.b64encode(b"NOT_VLKC").decode("ascii"), "delta_steps": 1},
        ]:
            c_err, _ = _http_raw(f"{base_url}/v1/mesh/enqueue", method="POST", body=bad_enq, token=token)
            assert c_err == 400

        # 4. Claim slice 1 & submit valid bit-identical output -> HTTP 200 verified=True
        claimed1 = client.mesh_claim({"node_id": "browser-tab-01"})
        assert claimed1["slice"]["slice_id"] == "slice-lcg-01"
        assert claimed1["slice"]["locus_id"] == 123_456
        out_wire1, out_sha1 = BRIDGE.capsule_step_binary(wire_lcg, 1000, force_python=True)
        sub1 = client.mesh_submit(
            {
                "node_id": "browser-tab-01",
                "slice_id": "slice-lcg-01",
                "output_wire_b64": base64.b64encode(out_wire1).decode("ascii"),
                "output_wire_sha256": out_sha1,
            }
        )
        assert sub1["verified"] is True
        assert sub1["status"] == "VERIFIED"
        assert sub1["expected_wire_sha256"] == out_sha1

        # 5. Claim slice 2 & submit TAMPERED outputs -> HTTP 422 REFUSED, verified=False!
        claimed2 = client.mesh_claim({"node_id": "node-worker-01"})
        assert claimed2["slice"]["slice_id"] == "slice-shear-02"
        out_wire2, out_sha2 = BRIDGE.capsule_step_binary(wire_shear, 500, force_python=True)

        # (a) Tampered SHA-256 with valid bytes
        code_t1, body_t1 = _http_raw(
            f"{base_url}/v1/mesh/submit",
            method="POST",
            body={
                "node_id": "node-worker-01",
                "slice_id": "slice-shear-02",
                "output_wire_b64": base64.b64encode(out_wire2).decode("ascii"),
                "output_wire_sha256": "0" * 64,
            },
            token=token,
        )
        assert code_t1 == 422
        assert body_t1["verified"] is False
        assert body_t1["status"] == "REFUSED"

        # (b) Tampered bytes with consistent SHA-256 of the tampered bytes
        tampered_bytes = bytearray(out_wire2)
        tampered_bytes[-1] ^= 0x01
        tampered_sha = hashlib.sha256(tampered_bytes).hexdigest()
        code_t2, body_t2 = _http_raw(
            f"{base_url}/v1/mesh/submit",
            method="POST",
            body={
                "node_id": "node-worker-01",
                "slice_id": "slice-shear-02",
                "output_wire_b64": base64.b64encode(bytes(tampered_bytes)).decode("ascii"),
                "output_wire_sha256": tampered_sha,
            },
            token=token,
        )
        assert code_t2 == 422
        assert body_t2["verified"] is False
        assert body_t2["expected_wire_sha256"] == out_sha2

        # 6. Check GET /v1/mesh/status
        st = client.mesh_status()
        assert st["registered_nodes"] == 2
        assert st["pending_slices"] == 0
        assert st["verified_slices"] == 1
        assert st["refused_slices"] == 2
        assert st["active_loci"] == [123_456, 16_777_215]
        assert len(st["nodes"]) == 2

        # 7. Verify daemon /v1/audit accepts vl.fab16m-mesh.v1
        audit_res = client.audit_bundle(_sample_fab16m_receipt())
        assert audit_res["status"] == "PASS"

        # Verify unauthenticated VLDaemonClient raises AuthorityRefusedError
        unauth_client = VLDaemonClient(base_url, auth_token=None)
        with pytest.raises(AuthorityRefusedError):
            unauth_client.mesh_status()
    finally:
        srv.stop()
