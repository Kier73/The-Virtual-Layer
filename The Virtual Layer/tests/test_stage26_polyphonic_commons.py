"""Stage 26 (U2.3) Verification: Polyphonic Multi-Intelligence Commons & Live MCP Agent Surface."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "python"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vl.canonical import domain_digest
from vl.daemon import VLDaemonRuntime
from vl.mcp_server import VLMcpServer

from adapters.ecosystem_bridge.polyphonic_commons import (
    POLYPHONIC_BRIDGE_SCHEMA,
    STATUS_VERIFIED,
    run_polyphonic_commons_benchmark,
)


def _dual_audit_cli(receipt: dict) -> tuple[dict, dict]:
    with tempfile.TemporaryDirectory(prefix="vl_s26_audit_") as td:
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


def test_stage26_multiprocess_polyphonic_commons_and_byzantine_defense() -> None:
    """Verify 3 honest VIs + 1 Byzantine injector across real OS subprocesses + dual zero-import audit."""
    out = run_polyphonic_commons_benchmark()
    r = out["receipt"]
    assert r["schema"] == POLYPHONIC_BRIDGE_SCHEMA
    assert r["status"] == STATUS_VERIFIED
    assert r["contains_float"] is False

    cm = r["commons_merge"]
    assert cm["distinct_worker_pids"] is True
    assert cm["honest_minds_count"] == 3
    assert cm["honest_sheaf_h1_ppm"] == 0
    assert cm["max_honest_local_forgetting_lsb"] == 0
    assert cm["base_lsb_drift"] == 0

    hs = r["holonomy_sealing"]
    assert hs["encounters_sealed"] == 3
    assert hs["holonomy_reorder_refused"] is True

    pb = r["perspective_bridge"]
    assert pb["flat_consistent"] is False
    assert pb["lifted_consistent"] is True
    assert pb["bridge_joint_accuracy_ppm"] == 1_000_000
    assert pb["bridge_accuracy_gain_ppm"] == 500_000
    assert pb["prior_projection_max_drift"] == 0

    bd = r["byzantine_defense"]
    assert bd["attacks_injected"] == 3
    assert bd["attacks_refused"] == 3
    assert bd["commons_gtnd_uncorrupted"] is True
    assert bd["k5_conflict_receipt"]["k5_2i_class"] != "CLASS_0_FLAT_TRIVIAL"

    py_a, js_a = _dual_audit_cli(r)
    assert py_a["status"] == "PASS" and js_a["status"] == "PASS"


def test_stage26_live_mcp_server_exposes_and_executes_u2_tools() -> None:
    """Verify cold-start MCP JSON-RPC 2.0 server exposes and runs Stage 20-26 ecosystem tools."""
    with tempfile.TemporaryDirectory(prefix="vl_s26_mcp_") as td:
        rt = VLDaemonRuntime(Path(td))
        srv = VLMcpServer(rt)
        list_resp = srv.handle_message({"id": 1, "jsonrpc": "2.0", "method": "tools/list", "params": {}})
        assert list_resp is not None
        names = {t["name"] for t in list_resp["result"]["tools"]}
        for required in (
            "vl_atlas_verify",
            "compose_wave",
            "compounding_loop",
            "ontology_extension",
            "intention_navigate",
            "polyphonic_negotiate",
        ):
            assert required in names, f"Missing MCP tool {required}"

        # Live JSON-RPC 2.0 calls to ontology_extension (custom obstructed system) & polyphonic_negotiate
        ont_resp = srv.handle_message({
            "id": 2,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "name": "ontology_extension",
                "arguments": {
                    "coefficients": [[1, 0], [1, 0]],
                    "rhs": [1, 2],
                    "fiber_tags": ["same", "same"],
                },
            },
        })
        assert ont_resp is not None and ont_resp["result"]["isError"] is False
        assert ont_resp["result"]["structuredContent"]["status"] == "IRREDUCIBLE_CONTRADICTION"

        poly_resp = srv.handle_message({
            "id": 3,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": "polyphonic_negotiate", "arguments": {}},
        })
        assert poly_resp is not None and poly_resp["result"]["isError"] is False
        assert poly_resp["result"]["structuredContent"]["status"] == STATUS_VERIFIED

        # Live JSON-RPC 2.0 calls to compose_wave & intention_navigate (regression guard against dead imports!)
        cw_resp = srv.handle_message({
            "id": 4,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": "compose_wave", "arguments": {}},
        })
        assert cw_resp is not None and "result" in cw_resp and cw_resp["result"]["isError"] is False
        assert cw_resp["result"]["structuredContent"]["schema"] == "vl.cross-wave-evidence.v1"
        assert cw_resp["result"]["structuredContent"]["admitted"] is True

        nav_resp = srv.handle_message({
            "id": 5,
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": "intention_navigate", "arguments": {}},
        })
        assert nav_resp is not None and "result" in nav_resp and nav_resp["result"]["isError"] is False
        assert nav_resp["result"]["structuredContent"]["schema"] == "vl.intention-navigation.v1"


def test_stage26_forged_polyphonic_receipts_refused() -> None:
    """Both zero-import auditors refuse semantically forged Stage 26 receipts even with recomputed digests."""
    base = run_polyphonic_commons_benchmark()["receipt"]
    body = {k: v for k, v in base.items() if k != "receipt_digest"}
    k5_bad_body = {
        k: v
        for k, v in body["byzantine_defense"]["k5_conflict_receipt"].items()
        if k != "conflict_digest"
    }
    k5_bad_body.update({
        "contradiction_refused": False,
        "gtnd_collision_refused": False,
        "k5_twist_refused": False,
        "k5_2i_monodromy_elem": 0,
    })
    k5_bad = {**k5_bad_body, "conflict_digest": domain_digest("savce.k5-conflict-receipt.v1", k5_bad_body)}
    forged_variants = [
        {**body, "commons_merge": {**body["commons_merge"], "max_honest_local_forgetting_lsb": 1}},
        {**body, "holonomy_sealing": {**body["holonomy_sealing"], "holonomy_reorder_refused": False}},
        {**body, "byzantine_defense": {**body["byzantine_defense"], "attacks_refused": 2}},
        {**body, "byzantine_defense": {**body["byzantine_defense"], "k5_conflict_receipt": k5_bad}},
    ]
    with tempfile.TemporaryDirectory(prefix="vl_s26_forge_") as td:
        for idx, fb in enumerate(forged_variants):
            forged = {**fb, "receipt_digest": domain_digest(POLYPHONIC_BRIDGE_SCHEMA, fb)}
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
