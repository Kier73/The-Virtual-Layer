r"""Stage 14 Pillar 2 — Browser-as-a-Compute-Node (`vl_wasm.wasm` Zero-Import Mesh Worker) Test Suite.

Covers:
1. Static zero-import & zero-external-resource guarantees for `web/vl_worker_node.mjs` & `web/mesh_node.html`,
   plus Node.js v25 unit parity across `lcg_mod`, `affine_z32`, and `gf2_affine` binary `VLKC` slices
   against Rust `vl-core` & Python exact (`vl.accel.BRIDGE.capsule_step_binary`).
2. Test 1: Live `VLDaemonHTTPServer` + Node `web/vl_worker_node.mjs` (`MeshWorkerClient`) claiming & executing
   real `2^{24}` locus `VLKC` slices (`lcg_mod`, `affine_z32`, `gf2_affine`) inside zero-import `vl_wasm.wasm`
   (`18,366 B`, `imports === 0`) -> daemon independently verifies bit-identical parity against Rust `vl-core` & Python.
3. Test 2: Zero-trust rejection test — Bearer auth 401 guard + rogue worker submitting tampered
   `output_wire_sha256` OR tampered stepped bytes (even re-hashed!) is REFUSED with HTTP 422 (`verified: false`).
4. Test 3: Live headless Chromium/Edge/Chrome browser test (via Playwright if installed) loading
   `/web/mesh_node.html` from `VLDaemonHTTPServer`, verifying strict CSP headers, registering as `browser_wasm`,
   executing real `VLKC` slices in-browser via `window.__VL_MESH_NODE__`, and verifying `verified_slices >= 1`.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import pytest

from vl.accel import BRIDGE
from vl.capsule import KeyStateCapsule, encode_vlkc_binary, verify_cross_interpreter_parity
from vl.daemon import VLDaemonHTTPServer, VLDaemonRuntime
from vl.net_guard import pinned_http_request

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
WASM_PATH = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
WORKER_JS_PATH = WORKSPACE_ROOT / "web" / "vl_worker_node.mjs"
MESH_HTML_PATH = WORKSPACE_ROOT / "web" / "mesh_node.html"


def _build_stage14_test_slices() -> list[dict[str, Any]]:
    """Build 3 real 2^{24}-locus VLKC slices (`lcg_mod`, `affine_z32`, `gf2_affine`) with Rust+Python ground truth."""
    cap_lcg = KeyStateCapsule.from_lcg(
        capsule_id="s14.locus.lcg",
        a=1103515245,
        c=12345,
        modulus=2147483648,
        x0=42,
        origin=100,
        stride=2,
        tick=140,
    )
    cap_z32 = KeyStateCapsule.from_affine_z32(
        capsule_id="s14.locus.affine_z32",
        values=[7, 13, 1],
        matrix=[
            [1, 1, 3],
            [0, 1, 5],
            [0, 0, 1],
        ],
        origin=0,
        stride=1,
        tick=10,
    )

    def _xs32(v: int) -> int:
        v &= 0xFFFF_FFFF
        v ^= (v << 13) & 0xFFFF_FFFF
        v ^= (v >> 17) & 0xFFFF_FFFF
        v ^= (v << 5) & 0xFFFF_FFFF
        return v & 0xFFFF_FFFF

    a_cols = [_xs32(1 << j) if j < 32 else 0 for j in range(64)]
    cap_gf2 = KeyStateCapsule.from_gf2_affine(
        capsule_id="s14.locus.gf2_affine",
        n_words=1,
        x_words=[0xDEADBEEF],
        b_words=[0],
        a_cols=a_cols,
        origin=0,
        stride=1,
        tick=0,
    )

    specs = [
        ("slice-lcg-locus-1", 1, cap_lcg, 1000, "lcg_mod"),
        ("slice-z32-locus-8388608", 8_388_608, cap_z32, 500, "affine_z32"),
        ("slice-gf2-locus-16777215", 16_777_215, cap_gf2, 250, "gf2_affine"),
    ]
    out: list[dict[str, Any]] = []
    for slice_id, locus_id, cap, delta_steps, expected_sub in specs:
        # Cross-check Python vs Rust parity on the ground-truth capsule
        par = verify_cross_interpreter_parity(cap, delta_steps)
        assert par["bit_identical"] is True
        raw_in = encode_vlkc_binary(cap)
        exp_rust_bytes, exp_rust_sha = BRIDGE.capsule_step_binary(raw_in, delta_steps, force_python=False)
        exp_py_bytes, exp_py_sha = BRIDGE.capsule_step_binary(raw_in, delta_steps, force_python=True)
        assert exp_rust_bytes == exp_py_bytes
        assert exp_rust_sha == exp_py_sha
        out.append(
            {
                "slice_id": slice_id,
                "locus_id": locus_id,
                "delta_steps": delta_steps,
                "substrate": expected_sub,
                "vlkc_wire_b64": base64.b64encode(raw_in).decode("ascii"),
                "expected_wire_b64": base64.b64encode(exp_rust_bytes).decode("ascii"),
                "expected_wire_sha256": exp_rust_sha,
            }
        )
    return out


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    token: str | None = None,
) -> tuple[int, dict[str, Any]]:
    headers: dict[str, str] = {"Accept": "application/json"}
    body: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    resp = pinned_http_request(
        url,
        method=method,
        headers=headers,
        body=body,
        allowed_hosts=("127.0.0.1",),
    )
    return resp.status, json.loads(resp.body.decode("utf-8"))


def test_stage14_worker_zero_import_and_node_unit_parity(tmp_path: Path) -> None:
    """Verify zero-import static guard on `web/vl_worker_node.mjs` & `web/mesh_node.html` + Node WASM unit parity."""
    assert WASM_PATH.is_file(), "vl_wasm.wasm must be built"
    assert WORKER_JS_PATH.is_file()
    assert MESH_HTML_PATH.is_file()

    # Zero-import static guard on web/vl_worker_node.mjs
    js_src = WORKER_JS_PATH.read_text(encoding="utf-8")
    assert "\nimport " not in f"\n{js_src}", "vl_worker_node.mjs must have ZERO import statements"
    assert "node:" not in js_src, "vl_worker_node.mjs must have ZERO Node built-in references"
    assert "require(" not in js_src, "vl_worker_node.mjs must not use CommonJS require"
    assert "http://" not in js_src and "https://" not in js_src, "vl_worker_node.mjs must not reference external URLs"

    # Zero external resource guard on web/mesh_node.html
    html_src = MESH_HTML_PATH.read_text(encoding="utf-8")
    assert "http://" not in html_src and "https://" not in html_src, "mesh_node.html must have zero external resources"
    assert "./vl_worker_node.mjs" in html_src
    assert "__VL_MESH_NODE__" in html_src

    slices = _build_stage14_test_slices()
    vec_file = tmp_path / "s14_unit_slices.json"
    vec_file.write_text(json.dumps(slices, sort_keys=True), encoding="utf-8")

    node_bin = shutil.which("node")
    assert node_bin is not None, "node must be installed"
    harness = (
        "import fs from 'node:fs';\n"
        "import { pathToFileURL } from 'node:url';\n"
        "const mod = await import(pathToFileURL(process.argv[1]).href);\n"
        "const wasmBytes = new Uint8Array(fs.readFileSync(process.argv[2]));\n"
        "const rt = await mod.instantiateMeshWasm(wasmBytes);\n"
        "const slices = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));\n"
        "const outputs = slices.map((s) => mod.executeMeshSlice(rt, s));\n"
        "console.log(JSON.stringify({ imports: rt.importsCount, wasmBytes: rt.wasmBytes, outputs }));\n"
    )
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", harness, str(WORKER_JS_PATH), str(WASM_PATH), str(vec_file)],
        check=True,
        capture_output=True,
        text=True,
        timeout=25,
    )
    res = json.loads(proc.stdout)
    assert res["imports"] == 0
    assert res["wasmBytes"] == WASM_PATH.stat().st_size
    assert len(res["outputs"]) == 3
    for got, exp in zip(res["outputs"], slices):
        assert got["slice_id"] == exp["slice_id"]
        assert got["locus_id"] == exp["locus_id"]
        assert got["steps_executed"] == exp["delta_steps"]
        assert got["substrate"] == exp["substrate"]
        assert got["output_wire_b64"] == exp["expected_wire_b64"]
        assert got["output_wire_sha256"] == exp["expected_wire_sha256"]


def test_stage14_live_daemon_node_wasm_mesh_bit_identical_parity(tmp_path: Path) -> None:
    """Test 1: Live VLDaemonHTTPServer + Node `vl_worker_node.mjs` claiming & executing real 2^{24} locus VLKC slices."""
    slices = _build_stage14_test_slices()
    token = "stage14-mesh-secret-token"
    rt = VLDaemonRuntime(tmp_path / "daemon_t1")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
    base_url = srv.start_background()
    try:
        # Enqueue all 3 slices across the 2^{24} address space
        for s in slices:
            st, body = _http_json(
                f"{base_url}/v1/mesh/enqueue",
                method="POST",
                payload={
                    "slice_id": s["slice_id"],
                    "locus_id": s["locus_id"],
                    "vlkc_wire_b64": s["vlkc_wire_b64"],
                    "delta_steps": s["delta_steps"],
                },
                token=token,
            )
            assert st == 200
            assert body["enqueued"] is True

        # Run Node.js MeshWorkerClient against live VLDaemonHTTPServer
        node_bin = shutil.which("node")
        assert node_bin is not None
        node_script = (
            "import fs from 'node:fs';\n"
            "import { pathToFileURL } from 'node:url';\n"
            "const { instantiateMeshWasm, MeshWorkerClient } = await import(pathToFileURL(process.argv[1]).href);\n"
            "const wasmBytes = new Uint8Array(fs.readFileSync(process.argv[2]));\n"
            "const rt = await instantiateMeshWasm(wasmBytes);\n"
            "const client = new MeshWorkerClient({\n"
            "  baseUrl: process.argv[3],\n"
            "  bearerToken: process.argv[4],\n"
            "  nodeId: 'node-wasm-worker-1',\n"
            "  substrate: 'node_wasm',\n"
            "  wasmRuntime: rt,\n"
            "});\n"
            "const reg = await client.register();\n"
            "const loop = await client.runLoop(3, { pollIntervalMs: 10, idleStopCount: 3 });\n"
            "const status = await client.fetchMeshStatus();\n"
            "console.log(JSON.stringify({ reg, loop, status, stats: client.getStats() }));\n"
        )
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", node_script, str(WORKER_JS_PATH), str(WASM_PATH), base_url, token],
            check=True,
            capture_output=True,
            text=True,
            timeout=25,
        )
        out = json.loads(proc.stdout)
        assert out["reg"]["registered"] is True
        assert out["loop"]["processed"] == 3
        assert out["loop"]["verified"] == 3
        assert out["loop"]["refused"] == 0
        assert out["stats"]["importsCount"] == 0
        assert out["stats"]["slicesVerified"] == 3

        # Verify bit-identical parity for every slice against Rust vl-core & Python ground truth
        for got_res, exp in zip(out["loop"]["results"], slices):
            assert got_res["verified"] is True
            assert got_res["status"] == 200
            assert got_res["executed"]["output_wire_b64"] == exp["expected_wire_b64"]
            assert got_res["executed"]["output_wire_sha256"] == exp["expected_wire_sha256"]
            assert got_res["submit"]["expected_wire_sha256"] == exp["expected_wire_sha256"]

        # Verify daemon status reflects 1 registered node, 3 verified slices, 0 refused, all 3 loci active
        st_code, mesh_st = _http_json(f"{base_url}/v1/mesh/status", method="GET", token=token)
        assert st_code == 200
        assert mesh_st["registered_nodes"] == 1
        assert mesh_st["pending_slices"] == 0
        assert mesh_st["verified_slices"] == 3
        assert mesh_st["refused_slices"] == 0
        assert mesh_st["active_loci"] == [1, 8_388_608, 16_777_215]
    finally:
        srv.stop()


def test_stage14_zero_trust_rogue_worker_tamper_refused(tmp_path: Path) -> None:
    """Test 2: Zero-trust rejection — tampered SHA-256 and tampered re-hashed bytes MUST be REFUSED (HTTP 422)."""
    slices = _build_stage14_test_slices()
    token = "stage14-zero-trust-token"
    rt = VLDaemonRuntime(tmp_path / "daemon_t2")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
    base_url = srv.start_background()
    try:
        # Unauthenticated / wrong Bearer token MUST be refused with HTTP 401
        st_noauth, _ = _http_json(f"{base_url}/v1/mesh/status", method="GET", token=None)
        assert st_noauth == 401
        st_badauth, _ = _http_json(f"{base_url}/v1/mesh/status", method="GET", token="wrong-token")
        assert st_badauth == 401

        # Enqueue 2 slices for rogue tampering
        for idx, sid in enumerate(("rogue-tamper-sha", "rogue-tamper-bytes")):
            s = slices[idx]
            st, body = _http_json(
                f"{base_url}/v1/mesh/enqueue",
                method="POST",
                payload={
                    "slice_id": sid,
                    "locus_id": s["locus_id"],
                    "vlkc_wire_b64": s["vlkc_wire_b64"],
                    "delta_steps": s["delta_steps"],
                },
                token=token,
            )
            assert st == 200 and body["enqueued"] is True

        # Rogue Node worker claims slices, tampers outputs, and submits via MeshWorkerClient.submitRaw
        node_bin = shutil.which("node")
        assert node_bin is not None
        rogue_script = (
            "import fs from 'node:fs';\n"
            "import { pathToFileURL } from 'node:url';\n"
            "const { instantiateMeshWasm, MeshWorkerClient, executeMeshSlice, base64ToBytes, bytesToBase64 } = "
            "await import(pathToFileURL(process.argv[1]).href);\n"
            "const wasmBytes = new Uint8Array(fs.readFileSync(process.argv[2]));\n"
            "const rt = await instantiateMeshWasm(wasmBytes);\n"
            "const client = new MeshWorkerClient({\n"
            "  baseUrl: process.argv[3],\n"
            "  bearerToken: process.argv[4],\n"
            "  nodeId: 'rogue-wasm-worker',\n"
            "  substrate: 'node_wasm',\n"
            "  wasmRuntime: rt,\n"
            "});\n"
            "await client.register();\n"
            "// Attack 1: valid stepped bytes, forged output_wire_sha256\n"
            "const c1 = await client._requestJson('POST', '/v1/mesh/claim', { node_id: 'rogue-wasm-worker' });\n"
            "const e1 = executeMeshSlice(rt, c1.body.slice);\n"
            "const badSha = (e1.output_wire_sha256[0] === 'a' ? 'b' : 'a') + e1.output_wire_sha256.slice(1);\n"
            "const r1 = await client.submitRaw({ slice_id: e1.slice_id, output_wire_b64: e1.output_wire_b64, output_wire_sha256: badSha });\n"
            "// Attack 2: tampered stepped bytes + re-hashed SHA-256 of tampered bytes\n"
            "const c2 = await client._requestJson('POST', '/v1/mesh/claim', { node_id: 'rogue-wasm-worker' });\n"
            "const e2 = executeMeshSlice(rt, c2.body.slice);\n"
            "const raw2 = base64ToBytes(e2.output_wire_b64);\n"
            "raw2[raw2.length - 1] ^= 0xff;\n"
            "const forgedSha2 = rt.sha256Hex(raw2);\n"
            "const r2 = await client.submitRaw({ slice_id: e2.slice_id, output_wire_b64: bytesToBase64(raw2), output_wire_sha256: forgedSha2 });\n"
            "console.log(JSON.stringify({ r1, r2 }));\n"
        )
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", rogue_script, str(WORKER_JS_PATH), str(WASM_PATH), base_url, token],
            check=True,
            capture_output=True,
            text=True,
            timeout=25,
        )
        out = json.loads(proc.stdout)
        assert out["r1"]["status"] == 422
        assert out["r1"]["body"]["verified"] is False
        assert out["r2"]["status"] == 422
        assert out["r2"]["body"]["verified"] is False

        st_code, mesh_st = _http_json(f"{base_url}/v1/mesh/status", method="GET", token=token)
        assert st_code == 200
        assert mesh_st["verified_slices"] == 0
        assert mesh_st["refused_slices"] == 2
    finally:
        srv.stop()


def test_stage14_live_browser_wasm_mesh_node_playwright(tmp_path: Path) -> None:
    """Test 3: Live headless Chromium/Edge browser loading `/web/mesh_node.html`, registering as `browser_wasm`,
    executing real `VLKC` slices in-browser via `vl_wasm.wasm`, and verifying `verified_slices >= 1` on `VLDaemon`."""
    slices = _build_stage14_test_slices()
    rt = VLDaemonRuntime(tmp_path / "daemon_t3")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0)
    base_url = srv.start_background()
    try:
        # Verify static serving & strict CSP headers on /web/mesh_node.html and /web/vl_worker_node.mjs
        r_html = pinned_http_request(f"{base_url}/web/mesh_node.html", allowed_hosts=("127.0.0.1",))
        assert r_html.status == 200 and "text/html" in r_html.headers["content-type"]
        assert r_html.headers.get("x-content-type-options") == "nosniff"
        assert "wasm-unsafe-eval" in r_html.headers.get("content-security-policy", "")

        r_js = pinned_http_request(f"{base_url}/web/vl_worker_node.mjs", allowed_hosts=("127.0.0.1",))
        assert r_js.status == 200 and "javascript" in r_js.headers["content-type"]

        # Enqueue 3 real VLKC slices across 2^{24} loci
        for s in slices:
            st, body = _http_json(
                f"{base_url}/v1/mesh/enqueue",
                method="POST",
                payload={
                    "slice_id": s["slice_id"],
                    "locus_id": s["locus_id"],
                    "vlkc_wire_b64": s["vlkc_wire_b64"],
                    "delta_steps": s["delta_steps"],
                },
            )
            assert st == 200 and body["enqueued"] is True

        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            sync_playwright = None  # type: ignore[assignment]

        if sync_playwright is not None:
            with sync_playwright() as pw:
                browser = None
                for launch_kw in (
                    {"channel": "msedge", "headless": True},
                    {"channel": "chrome", "headless": True},
                    {"headless": True},
                ):
                    try:
                        browser = pw.chromium.launch(**launch_kw)
                        break
                    except Exception:  # noqa: BLE001
                        browser = None
                if browser is None:
                    pytest.skip("Playwright installed but no Chromium/Edge/Chrome browser binary available")
                try:
                    page = browser.new_page()
                    page.goto(f"{base_url}/web/mesh_node.html", wait_until="networkidle", timeout=20_000)
                    page.wait_for_function("() => window.__VL_MESH_NODE_READY__ === true", timeout=15_000)

                    init_status = page.evaluate("() => window.__VL_MESH_NODE__.getStatus()")
                    assert init_status["ready"] is True
                    assert init_status["importsCount"] == 0
                    assert init_status["wasmBytes"] == WASM_PATH.stat().st_size

                    # Register as browser_wasm & execute all 3 enqueued slices live inside browser vl_wasm.wasm!
                    browser_run = page.evaluate(
                        """async () => {
                          const reg = await window.__VL_MESH_NODE__.register({ nodeId: 'playwright-browser-node' });
                          const loop = await window.__VL_MESH_NODE__.runLoop(3, { pollIntervalMs: 10, idleStopCount: 3 });
                          const st = window.__VL_MESH_NODE__.getStatus();
                          return { reg, loop, st };
                        }"""
                    )
                    assert browser_run["reg"]["registered"] is True
                    assert browser_run["loop"]["processed"] == 3
                    assert browser_run["loop"]["verified"] == 3
                    assert browser_run["loop"]["refused"] == 0
                    assert browser_run["st"]["substrate"] == "browser_wasm"
                    assert browser_run["st"]["slicesVerified"] == 3
                    assert page.locator("#stat-verified").inner_text() == "3"

                    for got_res, exp in zip(browser_run["loop"]["results"], slices):
                        assert got_res["verified"] is True
                        assert got_res["executed"]["output_wire_sha256"] == exp["expected_wire_sha256"]
                        assert got_res["executed"]["output_wire_b64"] == exp["expected_wire_b64"]
                finally:
                    browser.close()
            expected_node_id = "playwright-browser-node"
        else:
            # Direct headless Chromium/Chrome/Edge fallback when Playwright package is not installed
            browser_bin: str | None = None
            for cand in (
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            ):
                if Path(cand).is_file():
                    browser_bin = cand
                    break
            if browser_bin is None:
                for name in ("chromium", "chromium-browser", "google-chrome", "msedge"):
                    found = shutil.which(name)
                    if found:
                        browser_bin = found
                        break
            if browser_bin is None:
                pytest.skip("Neither Playwright nor a Chromium/Edge/Chrome binary is available")

            profile_dir = tmp_path / "headless_browser_profile"
            profile_dir.mkdir(parents=True, exist_ok=True)
            expected_node_id = "headless-browser-node"
            target_url = f"{base_url}/web/mesh_node.html#autostart=1&node_id={expected_node_id}&max_slices=3"
            proc = subprocess.run(
                [
                    browser_bin,
                    "--headless=new",
                    "--disable-gpu",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--dump-dom",
                    "--virtual-time-budget=5000",
                    f"--user-data-dir={profile_dir}",
                    target_url,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert proc.returncode == 0
            assert "Imports: 0" in proc.stdout
            assert '<div id="stat-verified" class="stat-value">3</div>' in proc.stdout

        # Verify on VLDaemon /v1/mesh/status that browser_wasm node registered and verified_slices >= 1
        st_code, mesh_st = _http_json(f"{base_url}/v1/mesh/status", method="GET")
        assert st_code == 200
        assert mesh_st["verified_slices"] == 3
        assert mesh_st["refused_slices"] == 0
        assert mesh_st["registered_nodes"] == 1
        assert mesh_st["nodes"][0]["node_id"] == expected_node_id
        assert mesh_st["nodes"][0]["substrate"] == "browser_wasm"
        assert mesh_st["nodes"][0]["slices_verified"] == 3
    finally:
        srv.stop()
