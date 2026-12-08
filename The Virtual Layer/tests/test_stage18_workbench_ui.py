r"""Stage 18 Pillar 2 — Zero-Dependency Interactive Visual VL Workbench (`/web/workbench.html`) Test Suite.

Covers:
1. Static zero-external-URL, zero-external-import, zero-inline-script, and Bearer-token hygiene guards on
   `web/workbench.html` and `web/vl_workbench.mjs`.
2. Node.js unit parity for `web/vl_workbench.mjs` zero-import `vl_wasm.wasm` streaming SHA-256 self-test
   and independent client-side receipt verification across `vl.vllang-execution.v1`, `vl.obstruction-route.v1`,
   `vl.workbench-session.v1`, and `vl.internet-vi.v1` (plus fail-closed tamper refusal).
3. Live `VLDaemonHTTPServer` static serving allowlist, strict CSP (`default-src 'self'`, `wasm-unsafe-eval`,
   no `'unsafe-inline'` in `script-src`), `X-Content-Type-Options: nosniff`, and Bearer auth boundary.
4. LIVE headless Chrome/Edge Playwright E2E verification loading
   `http://127.0.0.1:<port>/web/workbench.html#token=...` asserting:
   - `0` external network requests, `0` console errors, `0` page errors,
   - `#token=...` immediately scrubbed via `history.replaceState` and never leaked to DOM/logs/state,
   - `Imports: 0` WASM badge & streaming SHA-256 self-test `PASS`,
   - Live 5-statement `VL-Lang` run -> verified `vl.vllang-execution.v1` receipt (`H1: 1 -> 0`!),
   - Live 8q brickwork BQP profile -> `OBSTRUCTED` + `local_h1_blind: true` (`BLIND`) badge,
   - Live PHP(5,4) UNSAT solve -> `UNSAT` verified receipt,
   - Live Internet-as-Dataset VI run -> verified `vl.internet-vi.v1` receipt (`H1=0`),
   - Live `VLWorkbenchSession` mount & checkpoint -> lineage generation >= 1 & `lineage_verified: true`,
   - Live in-browser `vl_wasm.wasm` mesh compute node -> `verified_slices >= 1`,
   - Live client-side receipt tamper refusal (`REFUSED`).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
from urllib.parse import urlparse

import pytest

from adapters.algosolve_bridge import format_dimacs_cnf, generate_php_cnf, make_brickwork_8q_circuit
from vl.capsule import KeyStateCapsule, encode_vlkc_binary
from vl.daemon import VLDaemonHTTPServer, VLDaemonRuntime
from vl.net_guard import pinned_http_request

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
WORKBENCH_HTML = WORKSPACE_ROOT / "web" / "workbench.html"
WORKBENCH_JS = WORKSPACE_ROOT / "web" / "vl_workbench.mjs"
WORKER_JS = WORKSPACE_ROOT / "web" / "vl_worker_node.mjs"
WASM_PATH = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"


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


def _build_demo_mesh_slices() -> list[dict[str, Any]]:
    cap_lcg = KeyStateCapsule.from_lcg(
        capsule_id="s18.wb.lcg",
        a=1103515245,
        c=12345,
        modulus=2147483648,
        x0=42,
        origin=100,
        stride=2,
        tick=140,
    )
    cap_z32 = KeyStateCapsule.from_affine_z32(
        capsule_id="s18.wb.z32",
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
    return [
        {
            "slice_id": "s18-wb-slice-lcg",
            "locus_id": 42,
            "delta_steps": 1000,
            "vlkc_wire_b64": base64.b64encode(encode_vlkc_binary(cap_lcg)).decode("ascii"),
        },
        {
            "slice_id": "s18-wb-slice-z32",
            "locus_id": 8_388_608,
            "delta_steps": 500,
            "vlkc_wire_b64": base64.b64encode(encode_vlkc_binary(cap_z32)).decode("ascii"),
        },
    ]


# ============================================================================
# 1. Static Zero-External-URL, Zero-External-Import & Strict-CSP Guards
# ============================================================================


def test_stage18_workbench_static_zero_external_and_strict_csp_guards() -> None:
    assert WORKBENCH_HTML.is_file(), "web/workbench.html must exist"
    assert WORKBENCH_JS.is_file(), "web/vl_workbench.mjs must exist"
    assert WORKER_JS.is_file(), "web/vl_worker_node.mjs must exist"
    assert WASM_PATH.is_file(), "vl_wasm.wasm must be built"

    html_src = WORKBENCH_HTML.read_text(encoding="utf-8")
    js_src = WORKBENCH_JS.read_text(encoding="utf-8")

    # Zero external URLs / CDNs / external fonts in BOTH files
    for label, src in (("web/workbench.html", html_src), ("web/vl_workbench.mjs", js_src)):
        lower = src.lower()
        assert "http://" not in lower, f"{label} must contain ZERO http:// URLs"
        assert "https://" not in lower, f"{label} must contain ZERO https:// URLs"
        for forbidden in ("fonts.googleapis", "cdn.jsdelivr", "unpkg.com", "cdnjs.cloudflare"):
            assert forbidden not in lower, f"{label} must not reference external CDN {forbidden}"

    # Strict CSP HTML guards: ZERO inline <script> bodies, ZERO inline on*= event attributes
    script_tags = re.findall(r"<script\b([^>]*)>(.*?)</script>", html_src, flags=re.IGNORECASE | re.DOTALL)
    assert len(script_tags) == 1, "workbench.html must load only ./vl_workbench.mjs"
    attrs, body = script_tags[0]
    assert 'type="module"' in attrs and 'src="./vl_workbench.mjs"' in attrs
    assert body.strip() == "", "workbench.html must have ZERO inline <script> code for strict CSP"
    assert re.search(r"\son[a-z]+\s*=", html_src, flags=re.IGNORECASE) is None, (
        "workbench.html must have ZERO inline on*= event handler attributes"
    )
    assert "<link" not in html_src.lower(), "workbench.html must not load external stylesheets or fonts"

    # Zero external imports / Node built-ins / eval / console logging of secrets in vl_workbench.mjs
    import_specs = re.findall(r"""from\s+["']([^"']+)["']""", js_src)
    assert import_specs == ["./vl_worker_node.mjs"], (
        f"vl_workbench.mjs must import ONLY local ./vl_worker_node.mjs, got {import_specs}"
    )
    assert "node:" not in js_src, "vl_workbench.mjs must have ZERO Node built-in references"
    assert "require(" not in js_src, "vl_workbench.mjs must not use CommonJS require"
    assert "eval(" not in js_src and "new Function(" not in js_src
    assert "history.replaceState" in js_src, "vl_workbench.mjs must scrub #token via history.replaceState"
    assert "console." not in js_src, "vl_workbench.mjs must never log to console (prevents token/noise leakage)"
    assert "__VL_WORKBENCH__" in js_src and "__VL_WORKBENCH_READY__" in js_src


# ============================================================================
# 2. Node.js Unit Parity for Client-Side WASM Receipt Verifier & Presets
# ============================================================================


def test_stage18_workbench_node_wasm_inspector_and_presets_parity(tmp_path: Path) -> None:
    """Verify `vl_workbench.mjs` streaming SHA-256 self-test & client-side WASM verification against live receipts."""
    node_bin = shutil.which("node")
    assert node_bin is not None, "node must be installed"

    rt = VLDaemonRuntime(tmp_path / "unit_daemon")
    try:
        prog = (
            'ground g := mount("hf://google/embeddinggemma-300m") ⊕ lora_online(rank: 4, mrl: [128, 256])\n'
            'locus  l := fab16m.route(g, query: "verify cohomological obstruction", mrl: 128 -> 256, top_k: 4)\n'
            "exec   e := l |> dispatch(python_exact | rust_native) |> fold(softmax_monoid)\n"
            "cert   c := sheaf.H1(e) == 0 ? commit(g) : expand_rank(g, witness: sheaf.fredholm(e))\n"
            "lower  h := intent(c, proj: parity) -> { vlkc, wasm, verilog_rtl }\n"
        )
        rcpt_vl = rt.run_vllang({"source": prog, "options": {"seed": 42, "inject_h1_obstruction": True}})
        rcpt_bqp = rt.workbench_bqp(
            {"n_qubits": 8, "gates": [list(g) for g in make_brickwork_8q_circuit(8)], "rank_budget": 8, "session_id": "u1"}
        )["receipt"]
        nv, cl = generate_php_cnf(5, 4)
        rcpt_php = rt.workbench_solve({"dimacs": format_dimacs_cnf(nv, cl), "kind": "sat", "session_id": "u1"})["receipt"]
        rcpt_sess = rt.session_checkpoint({"session_id": "u1"})["receipt"]
        rcpt_vi = rt.vi_internet(
            {
                "offline_documents": {
                    "vl-doc://a": "Virtual Layer cellular sheaf cohomology and Fredholm obstruction witnesses.",
                    "vl-doc://b": "AlgoSolve Krawtchouk dual refutation and Q(sqrt(2)) Hankel cut-rank.",
                },
                "queries": ["Fredholm obstruction cellular sheaf"],
                "train": True,
                "max_local_bytes": 4096,
                "vi_session_id": "u1-vi",
                "force_byte_fallback": True,
                "seed": 1801,
            }
        )["receipt"]
    finally:
        rt.close_workbench_sessions()

    vec_file = tmp_path / "s18_receipts.json"
    vec_file.write_text(
        json.dumps([rcpt_vl, rcpt_bqp, rcpt_php, rcpt_sess, rcpt_vi], sort_keys=True),
        encoding="utf-8",
    )

    harness = (
        "import fs from 'node:fs';\n"
        "import { pathToFileURL } from 'node:url';\n"
        "const worker = await import(pathToFileURL(process.argv[1]).href);\n"
        "const wb = await import(pathToFileURL(process.argv[2]).href);\n"
        "const wasmBytes = new Uint8Array(fs.readFileSync(process.argv[3]));\n"
        "const rt = await worker.instantiateMeshWasm(wasmBytes);\n"
        "const selfTest = wb.runWasmShaSelfTest(rt);\n"
        "const receipts = JSON.parse(fs.readFileSync(process.argv[4], 'utf8'));\n"
        "const verified = receipts.map((r) => wb.inspectReceiptWithWasm(rt, r));\n"
        "const tampered = { ...receipts[0], sheaf_h1_after: 1 };\n"
        "const tamperRes = wb.inspectReceiptWithWasm(rt, tampered);\n"
        "const dupKeyRes = wb.inspectReceiptWithWasm(rt, '{\"a\":1,\"a\":2}');\n"
        "const phpDimacs = wb.buildPhpDimacs(5, 4);\n"
        "const bw8 = wb.buildBrickwork8qCircuit(8);\n"
        "console.log(JSON.stringify({\n"
        "  selfTest, verified, tamperRes, dupKeyRes,\n"
        "  phpHeader: phpDimacs.split('\\n')[1],\n"
        "  bw8Qubits: bw8.n_qubits, bw8Gates: bw8.gates.length,\n"
        "}));\n"
    )
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", harness, str(WORKER_JS), str(WORKBENCH_JS), str(WASM_PATH), str(vec_file)],
        check=True,
        capture_output=True,
        text=True,
        timeout=25,
    )
    out = json.loads(proc.stdout)
    assert out["selfTest"]["passed"] is True
    assert out["selfTest"]["importsCount"] == 0
    assert out["selfTest"]["abcOk"] is True
    assert out["selfTest"]["stream1mAOk"] is True
    assert len(out["verified"]) == 5
    for v in out["verified"]:
        assert v["valid"] is True and v["status"] == "PASS"
        assert v["wasmImports"] == 0
        assert v["declaredDigest"] == v["computedDigest"]
    assert out["tamperRes"]["valid"] is False and out["tamperRes"]["status"] == "REFUSED"
    assert out["dupKeyRes"]["valid"] is False and out["dupKeyRes"]["status"] == "REFUSED"
    assert out["phpHeader"] == "p cnf 20 45"
    assert out["bw8Qubits"] == 8 and out["bw8Gates"] == len(make_brickwork_8q_circuit(8))


# ============================================================================
# 3. Live VLDaemonHTTPServer Static CSP Headers & Bearer Boundary Verification
# ============================================================================


def test_stage18_workbench_http_static_csp_and_bearer_boundary(tmp_path: Path) -> None:
    token = "stage18-workbench-header-secret"
    rt = VLDaemonRuntime(tmp_path / "daemon_headers")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
    base_url = srv.start_background()
    try:
        r_html = pinned_http_request(f"{base_url}/web/workbench.html", allowed_hosts=("127.0.0.1",))
        assert r_html.status == 200
        assert "text/html" in r_html.headers.get("content-type", "")
        assert r_html.headers.get("x-content-type-options") == "nosniff"
        csp = r_html.headers.get("content-security-policy", "")
        assert "default-src 'self'" in csp
        assert "script-src 'self' 'wasm-unsafe-eval'" in csp
        assert "object-src 'none'" in csp
        assert "frame-ancestors 'none'" in csp

        r_js = pinned_http_request(f"{base_url}/web/vl_workbench.mjs", allowed_hosts=("127.0.0.1",))
        assert r_js.status == 200
        assert "javascript" in r_js.headers.get("content-type", "")
        assert r_js.headers.get("x-content-type-options") == "nosniff"

        # API routes and path-traversal escapes remain strictly Bearer-protected
        r_api_noauth = pinned_http_request(f"{base_url}/v1/sessions/status", allowed_hosts=("127.0.0.1",))
        assert r_api_noauth.status == 401
        r_esc = pinned_http_request(f"{base_url}/web/../pyproject.toml", allowed_hosts=("127.0.0.1",))
        assert r_esc.status in (401, 404)
    finally:
        srv.stop()
        rt.close_workbench_sessions()


# ============================================================================
# 4. LIVE Headless Chrome/Edge Playwright E2E Interactive Workbench Test
# ============================================================================


def _find_playwright_python() -> str | None:
    """Locate a local Python interpreter with `playwright` installed when current `pytest` venv lacks it."""
    candidates: list[str] = []
    for name in ("python", "python3"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    for fixed in (
        r"C:\Python314\python.exe",
        r"C:\Python313\python.exe",
        r"C:\Python312\python.exe",
    ):
        if Path(fixed).is_file():
            candidates.append(fixed)
    seen: set[str] = set()
    for cand in candidates:
        norm = str(Path(cand).resolve()).lower()
        if norm in seen:
            continue
        seen.add(norm)
        probe = subprocess.run(
            [cand, "-c", "import playwright.sync_api"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if probe.returncode == 0:
            return cand
    return None


def _run_playwright_e2e_driver(base_url: str, token: str, mount_cnf_path: str) -> dict[str, Any]:
    """Execute the real headless Chrome/Edge Playwright E2E flow against live `base_url`."""
    from playwright.sync_api import sync_playwright

    expected_netloc = urlparse(base_url).netloc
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
        assert browser is not None, "Headless Edge/Chrome/Chromium browser must be available for Stage 18 E2E"

        external_requests: list[str] = []
        failed_responses: list[str] = []
        console_errors: list[str] = []
        page_errors: list[str] = []

        try:
            context = browser.new_context()
            page = context.new_page()

            def _on_request(req: Any) -> None:
                parsed = urlparse(req.url)
                if parsed.scheme not in ("http", "https") or parsed.netloc != expected_netloc:
                    external_requests.append(req.url)

            def _on_response(resp: Any) -> None:
                if resp.status >= 400:
                    failed_responses.append(f"{resp.status} {resp.url}")

            def _on_console(msg: Any) -> None:
                if msg.type == "error":
                    console_errors.append(msg.text)

            def _on_pageerror(err: Any) -> None:
                page_errors.append(str(err))

            page.on("request", _on_request)
            page.on("response", _on_response)
            page.on("console", _on_console)
            page.on("pageerror", _on_pageerror)

            # 1. Navigate with `#token=...` fragment
            page.goto(
                f"{base_url}/web/workbench.html#token={token}&session_id=s18ui",
                wait_until="networkidle",
                timeout=20_000,
            )
            page.wait_for_function("() => window.__VL_WORKBENCH_READY__ === true", timeout=15_000)

            # Verify `#token=...` scrubbed from URL immediately and NEVER leaked to DOM
            assert token not in page.url
            assert "#" not in page.url
            assert page.locator("#badge-wasm-imports").inner_text() == "Imports: 0"
            assert "0-import" in page.locator("#badge-wasm-status").inner_text()
            assert "PASS" in page.locator("#badge-sha-selftest").inner_text()
            assert "Bearer" in page.locator("#badge-auth-mode").inner_text()
            assert "OK" in page.locator("#badge-daemon-status").inner_text()

            # 2. Live 5-statement VL-Lang run inside the UI -> `vl.vllang-execution.v1` + `H1: 1 -> 0`
            page.locator("#btn-vllang-run").click()
            page.wait_for_function(
                "() => document.getElementById('vllang-schema').textContent === 'vl.vllang-execution.v1'",
                timeout=15_000,
            )
            assert page.locator("#vllang-stmts").inner_text() == "5"
            assert page.locator("#vllang-h1-badge").inner_text() == "H1: 1 -> 0"
            assert page.locator("#vllang-h1-zero-pill").inner_text() == "H1=0"
            assert page.locator("#vllang-verify-pill").inner_text() == "PASS"
            assert page.locator("#inspector-status-pill").inner_text() == "PASS"
            assert page.locator("#inspector-schema").inner_text() == "vl.vllang-execution.v1"

            # 3. Live 8q brickwork BQP profile inside the UI -> `OBSTRUCTED` + `local_h1_blind: true`
            page.locator("#btn-preset-bqp8").click()
            page.locator("#btn-solve-bqp").click()
            page.wait_for_function(
                "() => document.getElementById('solver-verdict-pill').textContent === 'OBSTRUCTED'",
                timeout=20_000,
            )
            blind_text = page.locator("#solver-blind-pill").inner_text()
            assert "BLIND" in blind_text and "local_h1_blind: true" in blind_text
            assert page.locator("#solver-verify-pill").inner_text() == "PASS"
            assert page.locator("#inspector-status-pill").inner_text() == "PASS"

            # 4. Live PHP(5,4) UNSAT solve inside the UI -> `UNSAT`
            page.locator("#btn-preset-php").click()
            page.locator("#btn-solve-sat").click()
            page.wait_for_function(
                "() => document.getElementById('solver-verdict-pill').textContent === 'UNSAT'",
                timeout=20_000,
            )
            assert page.locator("#solver-verify-pill").inner_text() == "PASS"

            # 5. Live Internet-as-Dataset VI run inside the UI -> verified `vl.internet-vi.v1` + `H1=0`
            page.locator("#btn-vi-run").click()
            page.wait_for_function(
                "() => document.getElementById('vi-verify-pill').textContent === 'PASS'",
                timeout=20_000,
            )
            assert page.locator("#vi-docs").inner_text() == "5"
            assert page.locator("#vi-h1-pill").inner_text() == "H1=0"

            # 6. Live VLWorkbenchSession mount + checkpoint -> lineage generation >= 1 & `lineage_verified: true`
            page.locator("#mount-target-input").fill(mount_cnf_path)
            page.locator("#mount-name-input").fill("ui_cnf")
            page.locator("#btn-workbench-mount").click()
            page.wait_for_function(
                "() => document.getElementById('sess-handles').textContent === '1'",
                timeout=15_000,
            )
            page.locator("#btn-session-checkpoint").click()
            page.wait_for_function(
                "() => document.getElementById('sess-lineage-verified').textContent === 'lineage_verified: true'",
                timeout=15_000,
            )
            assert int(page.locator("#sess-generation").inner_text()) >= 1
            assert page.locator("#sess-verify-pill").inner_text() == "PASS"

            # 7. Live in-browser `vl_wasm.wasm` compute node execution -> `verified_slices >= 1`
            page.locator("#btn-mesh-run-worker").click()
            page.wait_for_function(
                "() => Number(document.getElementById('mesh-verified').textContent) >= 2",
                timeout=20_000,
            )
            assert int(page.locator("#mesh-local-verified").inner_text()) >= 2
            assert page.locator("#mesh-worker-pill").inner_text() == "PASS"

            # 8. Independent Client-Side Tamper Simulation MUST fail closed (`REFUSED`) with 0 network/console errors
            page.locator("#btn-inspect-tamper").click()
            assert page.locator("#inspector-status-pill").inner_text() == "REFUSED"

            # 9. Verify `window.__VL_WORKBENCH__.getState()` integrity and ZERO secret token leakage
            wb_state = page.evaluate("() => window.__VL_WORKBENCH__.getState()")
            assert wb_state["ready"] is True
            assert wb_state["importsCount"] == 0
            assert wb_state["shaSelfTest"]["passed"] is True
            assert wb_state["hasBearerToken"] is True
            assert token not in json.dumps(wb_state)
            assert token not in page.content()

            assert external_requests == [], f"Unexpected external requests: {external_requests}"
            assert failed_responses == [], f"Unexpected HTTP >=400 responses: {failed_responses}"
            assert page_errors == [], f"Unexpected page errors: {page_errors}"
            assert console_errors == [], f"Unexpected console errors: {console_errors}"
            return {
                "imports": wb_state["importsCount"],
                "verified_local": wb_state["workerStats"]["slicesVerified"],
                "session_gen": wb_state["lastCheckpoint"]["generation"],
            }
        finally:
            browser.close()


def test_stage18_workbench_live_playwright_e2e(tmp_path: Path) -> None:
    """Load `http://127.0.0.1:<port>/web/workbench.html#token=...` in real headless Chrome/Edge Playwright
    and verify all 6 interactive panels, zero external requests, zero console/page errors, and WASM execution."""
    token = "stage18-playwright-live-secret-token-9f3a"
    rt = VLDaemonRuntime(tmp_path / "daemon_e2e")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
    base_url = srv.start_background()

    # Create a real local CNF file for live Session Mount verification
    mount_cnf = tmp_path / "workbench_mounted.cnf"
    mount_cnf.write_text("c Stage 18 UI mount fixture\np cnf 3 2\n1 2 0\n-2 3 0\n", encoding="utf-8")

    # Enqueue 2 real 2^{24}-locus VLKC slices for the in-browser vl_wasm.wasm compute node
    slices = _build_demo_mesh_slices()
    try:
        for sl in slices:
            st, body = _http_json(
                f"{base_url}/v1/mesh/enqueue",
                method="POST",
                payload=sl,
                token=token,
            )
            assert st == 200 and body["enqueued"] is True

        try:
            import playwright.sync_api  # noqa: F401

            has_in_proc_pw = True
        except ImportError:
            has_in_proc_pw = False

        if has_in_proc_pw:
            e2e_summary = _run_playwright_e2e_driver(base_url, token, str(mount_cnf))
        else:
            pw_py = _find_playwright_python()
            assert pw_py is not None, "Playwright Python interpreter must be installed for Stage 18 E2E"
            sub_code = (
                "import json, sys; "
                "from pathlib import Path; "
                f"sys.path.insert(0, {str(WORKSPACE_ROOT)!r}); "
                f"sys.path.insert(0, {str(WORKSPACE_ROOT / 'python')!r}); "
                f"sys.path.insert(0, {str(WORKSPACE_ROOT / 'tests')!r}); "
                "import test_stage18_workbench_ui as m; "
                "res = m._run_playwright_e2e_driver(sys.argv[1], sys.argv[2], sys.argv[3]); "
                "print(json.dumps(res))"
            )
            proc = subprocess.run(
                [pw_py, "-c", sub_code, base_url, token, str(mount_cnf)],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert proc.returncode == 0, f"Playwright subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            e2e_summary = json.loads(proc.stdout.strip().splitlines()[-1])

        assert e2e_summary["imports"] == 0
        assert e2e_summary["verified_local"] >= 2
        assert e2e_summary["session_gen"] >= 1

        # Confirm on live VLDaemon `/v1/mesh/status` that browser_wasm node verified >= 2 slices (0 refused)
        st_code, mesh_st = _http_json(f"{base_url}/v1/mesh/status", method="GET", token=token)
        assert st_code == 200
        assert mesh_st["verified_slices"] >= 2
        assert mesh_st["refused_slices"] == 0
        assert any(n["substrate"] == "browser_wasm" and n["slices_verified"] >= 2 for n in mesh_st["nodes"])
    finally:
        srv.stop()
        rt.close_workbench_sessions()
