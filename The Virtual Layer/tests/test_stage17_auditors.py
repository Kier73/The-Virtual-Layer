"""Stage 17 Pillar 4 Tests: 24-Schema Zero-Import Standalone Auditors (`vl.internet-vi.v1`),
`VLRouter` (`internet_vi`), Bearer-Authenticated `VLDaemon` (`POST /v1/vi/internet`), and CLI (`vl internet-vi`)."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

from vl.canonical import canonical_bytes, domain_digest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PY = WORKSPACE_ROOT / "verifiers" / "audit.py"
AUDIT_MJS = WORKSPACE_ROOT / "verifiers" / "audit.mjs"


def _load_audit_py_module() -> Any:
    spec = importlib.util.spec_from_file_location("vl_stage17_standalone_audit", AUDIT_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXPECTED_24_SCHEMAS: frozenset[str] = frozenset(
    {
        "vl.continuity-bundle.v1",
        "vl.rewrite-proof.v1",
        "vl.sheaf-bundle.v1",
        "vl.snc-capsule.v1",
        "vl.koopman-bundle.v1",
        "vl.pfg001-flow.v1",
        "vl.vi-consensus.v1",
        "vl.precision-enclosure.v1",
        "vl.symplectic-ray.v1",
        "vl.lift-receipt.v1",
        "vl.model-state-snapshot.v2",
        "vl.procedural-model-genome.v1",
        "vl.key-state-capsule.v1",
        "vl.path-compute-receipt.v1",
        "vl.gcpu-relay.v1",
        "vl.workspace-coherence.v1",
        "vl.hardware-realizer.v1",
        "vl.fleet-dispatch.v1",
        "vl.eg2-fleet-expansion.v1",
        "vl.fab16m-mesh.v1",
        "vl.vllang-execution.v1",
        "vl.workbench-session.v1",
        "vl.obstruction-route.v1",
        "vl.internet-vi.v1",
    }
)


def _run_audit_py_raw(
    tmp_path: Path, raw_bytes: bytes | str, name: str = "bundle.json"
) -> subprocess.CompletedProcess[str]:
    p = tmp_path / name
    if isinstance(raw_bytes, bytes):
        p.write_bytes(raw_bytes)
    else:
        p.write_text(raw_bytes, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(AUDIT_PY), "--bundle", str(p)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _run_audit_mjs_raw(
    tmp_path: Path, raw_bytes: bytes | str, name: str = "bundle.json"
) -> subprocess.CompletedProcess[str]:
    p = tmp_path / name
    if isinstance(raw_bytes, bytes):
        p.write_bytes(raw_bytes)
    else:
        p.write_text(raw_bytes, encoding="utf-8")
    return subprocess.run(
        ["node", str(AUDIT_MJS), "--bundle", str(p)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _run_audit_py_bundle(
    tmp_path: Path, bundle: dict[str, Any], name: str = "bundle.json"
) -> subprocess.CompletedProcess[str]:
    return _run_audit_py_raw(tmp_path, json.dumps(bundle, sort_keys=True, allow_nan=False), name)


def _run_audit_mjs_bundle(
    tmp_path: Path, bundle: dict[str, Any], name: str = "bundle.json"
) -> subprocess.CompletedProcess[str]:
    return _run_audit_mjs_raw(tmp_path, json.dumps(bundle, sort_keys=True, allow_nan=False), name)


def _assert_both_pass_identical(
    tmp_path: Path, bundle: dict[str, Any], tag: str
) -> dict[str, Any]:
    py_p = _run_audit_py_bundle(tmp_path, bundle, f"{tag}_py.json")
    js_p = _run_audit_mjs_bundle(tmp_path, bundle, f"{tag}_js.json")
    assert py_p.returncode == 0, f"audit.py failed on {tag}: {py_p.stderr or py_p.stdout}"
    assert js_p.returncode == 0, f"audit.mjs failed on {tag}: {js_p.stderr or js_p.stdout}"
    py_out = json.loads(py_p.stdout)
    js_out = json.loads(js_p.stdout)
    assert py_out["status"] == "PASS"
    assert py_out == js_out
    assert json.dumps(py_out, sort_keys=True) == json.dumps(js_out, sort_keys=True)
    return py_out


def _assert_both_fail_closed(tmp_path: Path, bundle: dict[str, Any], tag: str) -> None:
    py_p = _run_audit_py_bundle(tmp_path, bundle, f"bad_{tag}_py.json")
    js_p = _run_audit_mjs_bundle(tmp_path, bundle, f"bad_{tag}_js.json")
    assert py_p.returncode != 0, f"audit.py unexpectedly accepted {tag}"
    assert js_p.returncode != 0, f"audit.mjs unexpectedly accepted {tag}"


def _make_valid_internet_vi_receipt(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "bytes_fetched": 24_576,
        "conditional_304_hits": 2,
        "corpus_digest": "a" * 64,
        "max_local_bytes": 65_536,
        "mrr_after_ppm": 950_000,
        "mrr_before_ppm": 625_000,
        "peak_resident_bytes": 16_384,
        "schema": "vl.internet-vi.v1",
        "source_mode": "live_internet",
        "strong_pins_verified": 3,
        "surgery_h1_after": 0,
        "tokenizer_kind": "sentencepiece_eg2",
        "tokens_indexed": 2_048,
        "urls_observed": 3,
        "vi_session_id": "ivi-stage17-demo",
    }
    body.update(overrides)
    return {**body, "receipt_digest": domain_digest("vl.internet-vi.v1", body)}


def test_auditors_zero_external_imports_and_24_schema_dispatch() -> None:
    """Static guard: ZERO external imports in audit.py/audit.mjs and exact 24-schema dispatch parity."""
    py_src = AUDIT_PY.read_text(encoding="utf-8")
    tree = ast.parse(py_src)
    stdlib = sys.stdlib_module_names
    forbidden_roots = {
        "vl",
        "vl_core",
        "adapters",
        "filevisor",
        "algosolve",
        "sentencepiece",
        "numpy",
        "scipy",
        "torch",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in stdlib, f"audit.py imports non-stdlib module {alias.name!r}"
                assert root not in forbidden_roots
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "audit.py must not use relative imports"
            assert node.module is not None
            root = node.module.split(".")[0]
            assert root in stdlib, f"audit.py imports non-stdlib module {node.module!r}"
            assert root not in forbidden_roots

    mjs_src = AUDIT_MJS.read_text(encoding="utf-8")
    mjs_imports = re.findall(r'^\s*import\s+.*?from\s+["\']([^"\']+)["\']', mjs_src, flags=re.MULTILINE)
    assert len(mjs_imports) > 0
    for mod in mjs_imports:
        assert mod.startswith("node:"), f"audit.mjs imports non-builtin module {mod!r}"
    assert re.search(r"\brequire\s*\(", mjs_src) is None

    py_main_src = py_src[py_src.index("def main(") :]
    py_schemas = set(re.findall(r'schema == "(vl\.[^"]+)"', py_main_src))
    mjs_switch_src = mjs_src[mjs_src.index("export function auditAnyBundle(") : mjs_src.index("const isMain")]
    mjs_schemas = set(re.findall(r'case "(vl\.[^"]+)":', mjs_switch_src))

    assert len(EXPECTED_24_SCHEMAS) == 24
    assert py_schemas == EXPECTED_24_SCHEMAS
    assert mjs_schemas == EXPECTED_24_SCHEMAS


def test_selftest_24_schemas_py_and_mjs_parity() -> None:
    """Both `audit.py --selftest` and `audit.mjs --selftest` PASS with identical stage17_checks."""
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
    assert py_res["stage17_checks"] >= 26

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
    for key in (
        "stage56_checks",
        "stage7_checks",
        "stage9_checks",
        "stage11_checks",
        "stage12_checks",
        "stage13_checks",
        "stage14_checks",
        "stage15_checks",
        "stage16_checks",
        "stage17_checks",
    ):
        assert py_res[key] == js_res[key], f"Selftest count mismatch on {key}: py={py_res[key]} js={js_res[key]}"


def test_internet_vi_schema_parity_and_tamper_refusal(tmp_path: Path) -> None:
    """Bit-identical Python/Node audit parity on `vl.internet-vi.v1` + fail-closed tamper controls."""
    valid_variants = [
        ("ivi_live_sp", _make_valid_internet_vi_receipt()),
        (
            "ivi_offline_bounds",
            _make_valid_internet_vi_receipt(
                bytes_fetched=0,
                conditional_304_hits=0,
                corpus_digest="b" * 64,
                max_local_bytes=1,
                mrr_after_ppm=1_000_000,
                mrr_before_ppm=0,
                peak_resident_bytes=0,
                source_mode="offline_fixture",
                strong_pins_verified=0,
                surgery_h1_after=2,
                tokenizer_kind="byte_fallback",
                tokens_indexed=1,
                urls_observed=1,
                vi_session_id="ivi-offline-min",
            ),
        ),
        (
            "ivi_exact_budget_edge",
            _make_valid_internet_vi_receipt(
                bytes_fetched=(1 << 53) - 1,
                max_local_bytes=32_768,
                peak_resident_bytes=32_768,
                strong_pins_verified=5,
                tokenizer_kind="byte_fallback",
                urls_observed=5,
                vi_session_id="ivi-budget-exact",
            ),
        ),
    ]
    audit_py_mod = _load_audit_py_module()
    for tag, doc in valid_variants:
        assert len(doc) == 16
        assert all(type(v) is not float for v in doc.values())
        raw = canonical_bytes(doc) + b"\n"
        parsed_v1, _ = audit_py_mod.audit_canonical_metadata_v1(raw)
        assert parsed_v1 == doc
        out = _assert_both_pass_identical(tmp_path, doc, tag)
        assert out["receipt_digest"] == doc["receipt_digest"]
        assert out["vi_session_id"] == doc["vi_session_id"]
        assert out["corpus_digest"] == doc["corpus_digest"]

    valid = valid_variants[0][1]

    bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("ivi_bad_digest", {**valid, "receipt_digest": "0" * 64}),
        ("ivi_extra_key", {**valid, "extra_field": 1}),
        ("ivi_missing_key", {k: v for k, v in valid.items() if k != "corpus_digest"}),
        ("ivi_empty_session_id", _make_valid_internet_vi_receipt(vi_session_id="")),
        ("ivi_blank_session_id", _make_valid_internet_vi_receipt(vi_session_id="   ")),
        ("ivi_bogus_source_mode", _make_valid_internet_vi_receipt(source_mode="proxy_mirror")),
        ("ivi_urls_zero", _make_valid_internet_vi_receipt(urls_observed=0, strong_pins_verified=0)),
        ("ivi_urls_neg", _make_valid_internet_vi_receipt(urls_observed=-1, strong_pins_verified=0)),
        ("ivi_urls_bool", _make_valid_internet_vi_receipt(urls_observed=True, strong_pins_verified=0)),
        ("ivi_pins_gt_urls", _make_valid_internet_vi_receipt(urls_observed=2, strong_pins_verified=3)),
        ("ivi_pins_neg", _make_valid_internet_vi_receipt(strong_pins_verified=-1)),
        ("ivi_304_neg", _make_valid_internet_vi_receipt(conditional_304_hits=-1)),
        ("ivi_bytes_neg", _make_valid_internet_vi_receipt(bytes_fetched=-1)),
        ("ivi_bytes_unsafe_int", _make_valid_internet_vi_receipt(bytes_fetched=(1 << 53))),
        ("ivi_max_bytes_zero", _make_valid_internet_vi_receipt(max_local_bytes=0, peak_resident_bytes=0)),
        ("ivi_peak_gt_max", _make_valid_internet_vi_receipt(max_local_bytes=4096, peak_resident_bytes=4097)),
        ("ivi_peak_neg", _make_valid_internet_vi_receipt(peak_resident_bytes=-1)),
        ("ivi_bogus_tokenizer", _make_valid_internet_vi_receipt(tokenizer_kind="tiktoken_o200k")),
        ("ivi_tokens_zero", _make_valid_internet_vi_receipt(tokens_indexed=0)),
        ("ivi_mrr_before_neg", _make_valid_internet_vi_receipt(mrr_before_ppm=-1)),
        ("ivi_mrr_before_over", _make_valid_internet_vi_receipt(mrr_before_ppm=1_000_001)),
        ("ivi_mrr_after_neg", _make_valid_internet_vi_receipt(mrr_after_ppm=-1)),
        ("ivi_mrr_after_over", _make_valid_internet_vi_receipt(mrr_after_ppm=1_000_001)),
        ("ivi_surgery_h1_neg", _make_valid_internet_vi_receipt(surgery_h1_after=-1)),
        ("ivi_corpus_bad_hex", _make_valid_internet_vi_receipt(corpus_digest="not-hex")),
        ("ivi_corpus_upper_hex", _make_valid_internet_vi_receipt(corpus_digest="A" * 64)),
        ("ivi_float_mrr", _make_valid_internet_vi_receipt(mrr_after_ppm=950_000.5)),
        ("ivi_float_bytes", _make_valid_internet_vi_receipt(bytes_fetched=24_576.25)),
    ]
    for tag, bad_doc in bad_cases:
        _assert_both_fail_closed(tmp_path, bad_doc, tag)

    # Zero-float, no-negative-zero, BOM, and duplicate-key strictness on raw JSON wire bytes
    raw_valid = json.dumps(valid, sort_keys=True)
    raw_zero = json.dumps(valid_variants[1][1], sort_keys=True)
    for label, orig, raw_bad in (
        (
            "ivi_raw_float_dot_zero",
            raw_valid,
            raw_valid.replace('"urls_observed": 3', '"urls_observed": 3.0'),
        ),
        (
            "ivi_raw_float_exp",
            raw_valid,
            raw_valid.replace('"tokens_indexed": 2048', '"tokens_indexed": 2048e0'),
        ),
        (
            "ivi_raw_neg_zero",
            raw_zero,
            raw_zero.replace('"bytes_fetched": 0', '"bytes_fetched": -0'),
        ),
        (
            "ivi_raw_dup_key",
            raw_valid,
            '{"urls_observed": 3, ' + raw_valid[1:],
        ),
    ):
        assert raw_bad != orig
        assert _run_audit_py_raw(tmp_path, raw_bad, f"{label}_py.json").returncode != 0
        assert _run_audit_mjs_raw(tmp_path, raw_bad, f"{label}_js.json").returncode != 0

    bom_bytes = b"\xef\xbb\xbf" + raw_valid.encode("utf-8")
    assert _run_audit_py_raw(tmp_path, bom_bytes, "ivi_bom_py.json").returncode != 0
    assert _run_audit_mjs_raw(tmp_path, bom_bytes, "ivi_bom_js.json").returncode != 0


# ============================================================================
# Local Loopback HTTP Fixture Server (ETag + 304 + 206 Range Support)
# ============================================================================

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import threading
import urllib.error
import urllib.request


class _FixtureHttpServer:
    """Thread-safe local HTTP fixture server supporting strong ETags, If-None-Match 304, and Range 206."""

    def __init__(self, docs: dict[str, bytes]) -> None:
        self.docs: dict[str, bytes] = dict(docs)
        self.etags: dict[str, str] = {
            path: f'"etag-{domain_digest("vl.test.fixture", {"p": path, "len": len(data)})[:16]}"'
            for path, data in self.docs.items()
        }
        self.requests_seen: list[tuple[str, int]] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        parent = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path not in parent.docs:
                    parent.requests_seen.append((path, 404))
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                data = parent.docs[path]
                etag = parent.etags[path]
                inm = self.headers.get("If-None-Match")
                if inm is not None and inm.strip() == etag:
                    parent.requests_seen.append((path, 304))
                    self.send_response(304)
                    self.send_header("ETag", etag)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                rng_hdr = self.headers.get("Range")
                if rng_hdr and rng_hdr.startswith("bytes="):
                    spec = rng_hdr[len("bytes=") :].strip()
                    lo_s, hi_s = spec.split("-", 1)
                    lo = int(lo_s)
                    hi = min(len(data) - 1, int(hi_s) if hi_s else len(data) - 1)
                    chunk = data[lo : hi + 1]
                    parent.requests_seen.append((path, 206))
                    self.send_response(206)
                    self.send_header("Content-Type", "text/markdown; charset=utf-8")
                    self.send_header("ETag", etag)
                    self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

                parent.requests_seen.append((path, 200))
                self.send_response(200)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("ETag", etag)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


def _sample_fixture_docs() -> dict[str, bytes]:
    doc_vl = (
        "# The Virtual Layer Architecture\n\n"
        "The Virtual Layer unifies cellular sheaf H1 cohomology, exact Fredholm dual witnesses, "
        "zero-import standalone Python and Node auditors, and bounded ExternalMemoryBus RAM.\n\n"
        "## Persistence and Routing\n\n"
        "VLRouter automatically lifts algebraic pockets across Rule 90 Frobenius kernels, "
        "RhoOrbitAtlas orbits, and symplectic SL(2, F_p) transfer grounds.\n\n"
        + ("Cellular sheaf cohomology verifies global sections over exact Q without floating point drift. " * 45)
    ).encode("utf-8")
    doc_fv = (
        "# FileVisor Crash-Safe Recovery\n\n"
        "FileVisor provides FVJR append-only binary journals with truncated tail recovery, "
        "SQLite CAS lineage monotonicity, and RevisionPin strong ETag drift invalidation.\n\n"
        "## Operation Ledger\n\n"
        "Three-phase idempotent commit and publish transitions prevent duplicate backend execution "
        "across hard kill crashes and snapshot freshness admission.\n\n"
        + ("FileVisor RevisionPin guards detect silent remote mutation and invalidate stale implications. " * 45)
    ).encode("utf-8")
    doc_algo = (
        "# AlgoSolve Delsarte Krawtchouk UNSAT\n\n"
        "AlgoSolve executes native C11 OpenMP pigeonhole Krawtchouk dual refutations, "
        "exact GF(2) RREF XOR-SAT solvers, and Q(sqrt(2)) Hankel BQP circuit obstruction profilers.\n\n"
        "## Q-Star Obstruction Navigation\n\n"
        "Local H1 blindness escalates coupling order kappa and promotes verified binary affine quotients.\n\n"
        + ("Delsarte Krawtchouk polynomials certify UNSAT pigeonhole obstructions in exact arithmetic. " * 45)
    ).encode("utf-8")
    return {
        "/docs/virtual-layer.md": doc_vl,
        "/docs/filevisor.md": doc_fv,
        "/docs/algosolve.md": doc_algo,
    }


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


# ============================================================================
# 4. Real `InternetVIDataset` Receipts Audited Bit-Identically (Py + Node)
# ============================================================================


def test_real_internet_vi_dataset_receipts_dual_audit_and_tamper_refusal(tmp_path: Path) -> None:
    """Real `InternetVIDataset` receipts pass BOTH `audit.py` and `audit.mjs` bit-identically; tampers fail closed."""
    from adapters.intelligence.internet_vi import InternetVIDataset, verify_internet_vi_receipt

    audit_py_mod = _load_audit_py_module()
    fixture = _FixtureHttpServer(_sample_fixture_docs())
    base = fixture.start()
    try:
        urls = [
            f"{base}/docs/virtual-layer.md",
            f"{base}/docs/filevisor.md",
            f"{base}/docs/algosolve.md",
        ]
        # 1. Real loopback HTTP streaming under strict 4 KiB RAM cap (< document length!) + 304 revalidation + H^1 surgery
        ds = InternetVIDataset(
            vi_session_id="stage17-real-loopback-audit",
            max_local_bytes=4096,
            max_bytes_per_url=8192,
            allow_loopback=True,
            force_byte_fallback=True,
            seed=1701,
        )
        observed = ds.observe(urls)
        assert len(observed) == 3
        assert all(d.strong_pin for d in observed)

        reval = ds.revalidate(urls)
        assert len(reval) == 3
        assert all(d.from_304_cache for d in reval)

        train_info = ds.train_and_merge(train_steps=15, surgery_steps=25)
        assert train_info["h1_after"] == 0
        assert train_info["mrr_after_ppm"] >= train_info["mrr_before_ppm"]

        hits, _ = ds.query("FileVisor FVJR journal RevisionPin drift", top_k=2)
        assert len(hits) >= 1
        assert hits[0].url == urls[1]

        rcpt = ds.emit_receipt()
        ok, errs = verify_internet_vi_receipt(rcpt)
        assert ok, errs
        assert rcpt["urls_observed"] == 3
        assert rcpt["strong_pins_verified"] == 3
        assert rcpt["conditional_304_hits"] == 3
        assert rcpt["max_local_bytes"] == 4096
        assert 0 < rcpt["peak_resident_bytes"] <= 4096
        assert rcpt["bytes_fetched"] > 4096  # Proves bounded streaming across >4 KiB total fetched!
        assert rcpt["surgery_h1_after"] == 0

        parsed_v1, _ = audit_py_mod.audit_canonical_metadata_v1(canonical_bytes(rcpt) + b"\n")
        assert parsed_v1 == rcpt
        audited = _assert_both_pass_identical(tmp_path, rcpt, "real_ivi_loopback")
        assert audited["receipt_digest"] == rcpt["receipt_digest"]
        assert audited["conditional_304_hits"] == 3
        assert audited["peak_resident_bytes"] == rcpt["peak_resident_bytes"]

        # 2. Real offline_fixture InternetVIDataset receipt (uses cached SentencePiece EG2 when available)
        ds_off = InternetVIDataset(
            vi_session_id="stage17-real-offline-audit",
            max_local_bytes=2048,
            max_bytes_per_url=4096,
            allow_drive_download=False,
            force_byte_fallback=False,
            seed=1702,
        )
        ds_off.observe_offline(
            {
                "https://raw.githubusercontent.com/Kier73/The-Virtual-Layer/main/README.md": _sample_fixture_docs()[
                    "/docs/virtual-layer.md"
                ].decode("utf-8"),
                "https://raw.githubusercontent.com/Kier73/FileVisor/main/README.md": _sample_fixture_docs()[
                    "/docs/filevisor.md"
                ].decode("utf-8"),
            }
        )
        off_rcpt = ds_off.emit_receipt()
        assert verify_internet_vi_receipt(off_rcpt)[0] is True
        assert off_rcpt["source_mode"] == "offline_fixture"
        off_audited = _assert_both_pass_identical(tmp_path, off_rcpt, "real_ivi_offline")
        assert off_audited["receipt_digest"] == off_rcpt["receipt_digest"]

        # 3. Tampered & re-digested invariant violations derived from the REAL receipt MUST fail closed!
        def _resign_ivi(**overrides: Any) -> dict[str, Any]:
            b = {k: v for k, v in rcpt.items() if k != "receipt_digest"}
            b.update(overrides)
            return {**b, "receipt_digest": domain_digest("vl.internet-vi.v1", b)}

        for tag, bad in (
            ("real_ivi_tamper_dg", {**rcpt, "receipt_digest": "f" * 64}),
            ("real_ivi_peak_gt_max", _resign_ivi(peak_resident_bytes=4097, max_local_bytes=4096)),
            ("real_ivi_pins_gt_urls", _resign_ivi(strong_pins_verified=4, urls_observed=3)),
            ("real_ivi_mrr_gt_1m", _resign_ivi(mrr_after_ppm=1_000_001)),
            ("real_ivi_float_contam", _resign_ivi(mrr_after_ppm=float(rcpt["mrr_after_ppm"]) + 0.5)),
        ):
            _assert_both_fail_closed(tmp_path, bad, tag)
    finally:
        fixture.stop()


# ============================================================================
# 5. `VLRouter` Lazy `"internet_vi"` Route & Strict Validation + Zero Regression
# ============================================================================


def test_vl_router_internet_vi_route_validation_and_backcompat(tmp_path: Path) -> None:
    from vl.authority import AuthorityRefusedError
    from vl.ir import VLRouter, VLRouterError

    fixture = _FixtureHttpServer(_sample_fixture_docs())
    base = fixture.start()
    try:
        # 1. Default router (allow_internet_vi_loopback=False): offline_documents works & auto-infers "internet_vi"
        router_default = VLRouter()
        r_off = router_default.route(
            {
                "kind": "auto",
                "payload": {
                    "force_byte_fallback": True,
                    "max_local_bytes": 4096,
                    "offline_documents": {
                        "https://raw.githubusercontent.com/Kier73/The-Virtual-Layer/main/README.md": (
                            "Cellular sheaf H1 cohomology and zero-import standalone auditors."
                        ),
                        "https://raw.githubusercontent.com/Kier73/FileVisor/main/README.md": (
                            "FileVisor FVJR crash recovery journal and SQLite CAS lineage."
                        ),
                    },
                    "query": "FileVisor FVJR crash recovery",
                    "train": False,
                },
            }
        )
        assert r_off.resolved_kind == "internet_vi"
        assert r_off.hypervisor_decision == "ALLOW"
        assert r_off.result["status"] == "PASS"
        assert r_off.result["verified"] is True
        _audit_both = _assert_both_pass_identical(tmp_path, r_off.result["receipt"], "router_ivi_off")
        assert _audit_both["urls_observed"] == 2

        # 2. Default router MUST fail closed on loopback URLs, allow_loopback=True, host widening, tokenizer_path, private DNS
        with pytest.raises(AuthorityRefusedError):
            router_default.route(
                {"kind": "internet_vi", "payload": {"urls": [f"{base}/docs/virtual-layer.md"]}}
            )
        with pytest.raises(AuthorityRefusedError):
            router_default.route(
                {
                    "kind": "internet_vi",
                    "payload": {"allow_loopback": True, "urls": [f"{base}/docs/virtual-layer.md"]},
                }
            )
        with pytest.raises(AuthorityRefusedError):
            router_default.route(
                {
                    "kind": "internet_vi",
                    "payload": {
                        "allow_private_dns_ips": True,
                        "urls": ["https://raw.githubusercontent.com/Kier73/The-Virtual-Layer/main/README.md"],
                    },
                }
            )
        with pytest.raises(AuthorityRefusedError):
            router_default.route(
                {
                    "kind": "internet_vi",
                    "payload": {
                        "allowed_hosts": ["evil.example.invalid"],
                        "urls": ["https://evil.example.invalid/doc.md"],
                    },
                }
            )
        with pytest.raises(AuthorityRefusedError):
            router_default.route(
                {
                    "kind": "internet_vi",
                    "payload": {
                        "offline_documents": {"doc://a": "hello world"},
                        "tokenizer_path": "/etc/passwd",
                    },
                }
            )

        # 3. Strict VLRouterError guards (urls > 16, empty urls, bool ints, over-budget max_local_bytes)
        with pytest.raises(VLRouterError):
            router_default.route(
                {
                    "kind": "internet_vi",
                    "payload": {"urls": [f"https://raw.githubusercontent.com/Kier73/r{i}/main/README.md" for i in range(17)]},
                }
            )
        with pytest.raises(VLRouterError):
            router_default.route({"kind": "internet_vi", "payload": {"urls": []}})
        with pytest.raises(VLRouterError):
            router_default.route(
                {
                    "kind": "internet_vi",
                    "payload": {"max_local_bytes": True, "offline_documents": {"doc://a": "hello"}},
                }
            )
        with pytest.raises(VLRouterError):
            router_default.route(
                {
                    "kind": "internet_vi",
                    "payload": {"max_local_bytes": 10_000_000, "offline_documents": {"doc://a": "hello"}},
                }
            )
        with pytest.raises(VLRouterError):
            router_default.route(
                {
                    "kind": "internet_vi",
                    "payload": {"offline_documents": {"doc://a": "hello"}, "train": "yes"},
                }
            )

        # 4. Loopback-enabled VLRouter hits live local HTTP fixture server and produces dual-audited receipt
        router_lb = VLRouter(allow_internet_vi_loopback=True)
        r_lb = router_lb.route(
            {
                "kind": "internet_vi",
                "payload": {
                    "force_byte_fallback": True,
                    "max_local_bytes": 4096,
                    "query": "Delsarte Krawtchouk UNSAT",
                    "revalidate": True,
                    "train": True,
                    "urls": [f"{base}/docs/virtual-layer.md", f"{base}/docs/algosolve.md"],
                },
            }
        )
        assert r_lb.resolved_kind == "internet_vi"
        assert r_lb.cache_hit is True
        assert r_lb.result["receipt"]["conditional_304_hits"] == 2
        assert r_lb.result["receipt"]["surgery_h1_after"] == 0
        _assert_both_pass_identical(tmp_path, r_lb.result["receipt"], "router_ivi_loopback")

        # 5. Zero regression on existing routes (`sequence_navigate` & `sat_solve`)
        r_seq = router_default.route(
            {"kind": "auto", "payload": {"modulus": 20, "samples": [3, 10, 17, 4, 11, 18], "target_step": 10}}
        )
        assert r_seq.resolved_kind == "sequence_navigate"
        assert r_seq.result["value"] == 13
        r_sat = router_default.route({"kind": "auto", "payload": {"clauses": [[1, 2], [-1, 2]], "n_vars": 2}})
        assert r_sat.resolved_kind == "sat_solve"
        assert r_sat.result["status"] == "SAT"
    finally:
        fixture.stop()


# ============================================================================
# 6. Live `VLDaemonHTTPServer` `POST /v1/vi/internet` + `VLDaemonClient.vi_internet`
# ============================================================================


def test_daemon_http_post_v1_vi_internet_auth_ssrf_bounds_and_live_client(tmp_path: Path) -> None:
    from vl.authority import AuthorityRefusedError
    from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime

    fixture = _FixtureHttpServer(_sample_fixture_docs())
    fixture_base = fixture.start()
    token = "stage17-internet-vi-bearer-secret"

    # Server A: DEFAULT daemon (`allow_internet_vi_loopback=False`)
    rt_default = VLDaemonRuntime(tmp_path / "daemon_ivi_default", max_external_local_bytes=32_768)
    srv_default = VLDaemonHTTPServer(rt_default, host="127.0.0.1", port=0, auth_token=token)
    url_default = srv_default.start_background()

    # Server B: Loopback-enabled daemon (`allow_internet_vi_loopback=True`)
    rt_lb = VLDaemonRuntime(
        tmp_path / "daemon_ivi_loopback",
        max_external_local_bytes=32_768,
        allow_internet_vi_loopback=True,
    )
    srv_lb = VLDaemonHTTPServer(rt_lb, host="127.0.0.1", port=0, auth_token=token)
    url_lb = srv_lb.start_background()

    try:
        # 1. Strict HTTP 401 Bearer auth guards (missing token & wrong token)
        c_no_tok, _ = _http_raw(
            f"{url_default}/v1/vi/internet",
            method="POST",
            body={"offline_documents": {"doc://a": "hello world"}},
            token=None,
        )
        assert c_no_tok == 401
        c_bad_tok, _ = _http_raw(
            f"{url_default}/v1/vi/internet",
            method="POST",
            body={"offline_documents": {"doc://a": "hello world"}},
            token="wrong-secret",
        )
        assert c_bad_tok == 401

        # 2. Default daemon enforces `allow_loopback=False` (HTTP 403 on loopback URL or allow_loopback=True)
        c_lb_url, _ = _http_raw(
            f"{url_default}/v1/vi/internet",
            method="POST",
            body={"urls": [f"{fixture_base}/docs/virtual-layer.md"]},
            token=token,
        )
        assert c_lb_url == 403

        c_lb_flag, _ = _http_raw(
            f"{url_default}/v1/vi/internet",
            method="POST",
            body={"allow_loopback": True, "urls": [f"{fixture_base}/docs/virtual-layer.md"]},
            token=token,
        )
        assert c_lb_flag == 403

        # Cross-endpoint SSRF bypass attempt via POST /v1/route MUST ALSO fail closed with HTTP 403!
        c_route_bypass, _ = _http_raw(
            f"{url_default}/v1/route",
            method="POST",
            body={
                "kind": "internet_vi",
                "payload": {"allow_loopback": True, "urls": [f"{fixture_base}/docs/virtual-layer.md"]},
            },
            token=token,
        )
        assert c_route_bypass == 403

        # Host widening, private DNS override, tokenizer_path probing, and cloud metadata IP -> HTTP 403
        for ssrf_body in (
            {"allowed_hosts": ["evil.example.invalid"], "urls": ["https://evil.example.invalid/x"]},
            {"allow_private_dns_ips": True, "offline_documents": {"doc://a": "x"}},
            {"offline_documents": {"doc://a": "x"}, "tokenizer_path": "/etc/passwd"},
            {"urls": ["http://169.254.169.254/latest/meta-data/"]},
        ):
            code, _ = _http_raw(f"{url_default}/v1/vi/internet", method="POST", body=ssrf_body, token=token)
            assert code == 403, f"Expected HTTP 403 for SSRF body {ssrf_body!r}, got {code}"

        # 3. Strict HTTP 400 validation guards (urls > 16, empty urls, max_local_bytes ceiling/bool/0, missing sources)
        for bad_body in (
            {},
            {"urls": []},
            {"urls": [f"https://raw.githubusercontent.com/Kier73/r{i}/main/README.md" for i in range(17)]},
            {"max_local_bytes": 65_536, "offline_documents": {"doc://a": "exceeds daemon 32768 ceiling"}},
            {"max_local_bytes": 0, "offline_documents": {"doc://a": "zero budget"}},
            {"max_local_bytes": True, "offline_documents": {"doc://a": "bool budget"}},
            {"allow_loopback": "yes", "offline_documents": {"doc://a": "non-bool flag"}},
        ):
            code, _ = _http_raw(f"{url_default}/v1/vi/internet", method="POST", body=bad_body, token=token)
            assert code == 400, f"Expected HTTP 400 for malformed body {bad_body!r}, got {code}"

        # 4. Valid `VLDaemonClient.vi_internet(...)` call against default daemon (offline_documents)
        client_default = VLDaemonClient(url_default, auth_token=token)
        res_off = client_default.vi_internet(
            {
                "force_byte_fallback": True,
                "max_local_bytes": 4096,
                "offline_documents": {
                    "https://raw.githubusercontent.com/Kier73/The-Virtual-Layer/main/README.md": (
                        "The Virtual Layer sheaf H1 cohomology and standalone auditors."
                    ),
                    "https://raw.githubusercontent.com/Kier73/Algosolve/main/README.md": (
                        "AlgoSolve Krawtchouk UNSAT dual certificates and BQP Hankel profiling."
                    ),
                },
                "query": "Krawtchouk UNSAT certificates",
            }
        )
        assert res_off["status"] == "PASS"
        assert res_off["verified"] is True
        assert res_off["receipt"]["schema"] == "vl.internet-vi.v1"
        assert res_off["receipt"]["peak_resident_bytes"] <= 4096
        _assert_both_pass_identical(tmp_path, res_off["receipt"], "daemon_default_off")

        # Unauthenticated client MUST raise AuthorityRefusedError (HTTP 401)
        unauth_client = VLDaemonClient(url_default, auth_token=None)
        with pytest.raises(AuthorityRefusedError):
            unauth_client.vi_internet(offline_documents={"doc://a": "hello"})

        # 5. Live loopback-enabled daemon + `VLDaemonClient.vi_internet(...)` keyword API + full audit parity
        client_lb = VLDaemonClient(url_lb, auth_token=token)
        res_lb = client_lb.vi_internet(
            urls=[f"{fixture_base}/docs/virtual-layer.md", f"{fixture_base}/docs/filevisor.md"],
            query="FileVisor FVJR journal RevisionPin",
            train=True,
            revalidate=True,
            max_local_bytes=4096,
            max_bytes_per_url=8192,
            force_byte_fallback=True,
            vi_session_id="daemon-lb-stage17",
        )
        assert res_lb["status"] == "PASS"
        assert res_lb["verified"] is True
        rcpt_lb = res_lb["receipt"]
        assert rcpt_lb["urls_observed"] == 2
        assert rcpt_lb["strong_pins_verified"] == 2
        assert rcpt_lb["conditional_304_hits"] == 2
        assert 0 < rcpt_lb["peak_resident_bytes"] <= 4096
        assert rcpt_lb["surgery_h1_after"] == 0
        assert res_lb["hits_by_query"]["FileVisor FVJR journal RevisionPin"][0]["url"].endswith("/docs/filevisor.md")
        _assert_both_pass_identical(tmp_path, rcpt_lb, "daemon_lb_live")

        # Even on loopback-enabled daemon, metadata IP and RFC1918 IP MUST still fail with HTTP 403!
        for evil_url in ("http://169.254.169.254/latest/meta-data/", "http://10.0.0.1/internal"):
            c_evil, _ = _http_raw(
                f"{url_lb}/v1/vi/internet",
                method="POST",
                body={"urls": [evil_url]},
                token=token,
            )
            assert c_evil == 403
    finally:
        srv_default.stop()
        srv_lb.stop()
        fixture.stop()


# ============================================================================
# 7. CLI `vl internet-vi` Smoke Test & Preservation of All 27 Existing Commands
# ============================================================================


def test_cli_internet_vi_smoke_and_all_27_existing_commands_preserved(tmp_path: Path) -> None:
    from vl.daemon import VLDaemonHTTPServer, VLDaemonRuntime

    # 1. Static check: ALL 27 existing CLI commands preserved + new `internet-vi` = 28 total
    cli_src = (WORKSPACE_ROOT / "python" / "vl" / "__main__.py").read_text(encoding="utf-8")
    declared_cmds = set(re.findall(r'sub\.add_parser\(\s*"([^"]+)"', cli_src))
    expected_existing_27 = {
        "status",
        "verify",
        "dogfood",
        "navigate-ca",
        "rho-atlas",
        "symplectic",
        "discover",
        "compile-fsm",
        "inspect-hf",
        "daemon",
        "mcp",
        "route",
        "infer",
        "infer-moe",
        "observe",
        "inspect-model",
        "synthesize-model",
        "navigate-raw",
        "capsule",
        "stream-bench",
        "path-compute",
        "pure-vl-demo",
        "session",
        "mount",
        "solve",
        "run",
        "audit",
    }
    assert len(expected_existing_27) == 27
    assert expected_existing_27 <= declared_cmds
    assert "internet-vi" in declared_cmds
    assert len(declared_cmds) == 28

    fixture = _FixtureHttpServer(_sample_fixture_docs())
    fixture_base = fixture.start()
    try:
        u1 = f"{fixture_base}/docs/virtual-layer.md"
        u2 = f"{fixture_base}/docs/algosolve.md"
        out_rcpt = tmp_path / "cli_internet_vi_receipt.json"

        # 2. Direct CLI smoke test with --url ... --query ... --train --revalidate --allow-loopback --out
        p_ok = _run_vl_cli(
            "internet-vi",
            "--url",
            u1,
            "--url",
            u2,
            "--query",
            "Delsarte Krawtchouk UNSAT",
            "--train",
            "--revalidate",
            "--allow-loopback",
            "--force-byte-fallback",
            "--max-local-bytes",
            "4096",
            "--out",
            str(out_rcpt),
        )
        d_ok = json.loads(p_ok.stdout)
        assert d_ok["status"] == "PASS"
        assert d_ok["verified"] is True
        rcpt = d_ok["receipt"]
        assert rcpt["schema"] == "vl.internet-vi.v1"
        assert rcpt["urls_observed"] == 2
        assert rcpt["conditional_304_hits"] == 2
        assert rcpt["peak_resident_bytes"] <= 4096
        assert rcpt["surgery_h1_after"] == 0
        assert d_ok["hits_by_query"]["Delsarte Krawtchouk UNSAT"][0]["url"] == u2
        assert out_rcpt.is_file()

        # Cross-verify written receipt with `vl audit <receipt> --node` AND direct dual audit!
        p_aud = _run_vl_cli("audit", str(out_rcpt), "--node")
        d_aud = json.loads(p_aud.stdout)
        assert d_aud["status"] == "PASS"
        assert d_aud["parity_exact"] is True
        _assert_both_pass_identical(tmp_path, rcpt, "cli_ivi_direct")

        # 3. CLI WITHOUT --allow-loopback MUST refuse loopback HTTP fail-closed (exit code != 0)
        p_ref = _run_vl_cli(
            "internet-vi",
            "--url",
            u1,
            "--query",
            "sheaf cohomology",
            check=False,
        )
        assert p_ref.returncode != 0
        d_ref = json.loads(p_ref.stdout)
        assert d_ref["refused"] is True
        assert d_ref["error_type"] == "AuthorityRefusedError"

        # 4. CLI bridged to live Bearer-authenticated VLDaemon via --daemon-url + --auth-token
        token = "stage17-cli-daemon-token"
        rt = VLDaemonRuntime(tmp_path / "cli_daemon_data", allow_internet_vi_loopback=True)
        srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
        daemon_url = srv.start_background()
        try:
            p_bridged = _run_vl_cli(
                "internet-vi",
                "--url",
                u1,
                u2,
                "--query",
                "cellular sheaf cohomology",
                "--daemon-url",
                daemon_url,
                "--auth-token",
                token,
                "--force-byte-fallback",
            )
            d_br = json.loads(p_bridged.stdout)
            assert d_br["status"] == "PASS"
            assert d_br["receipt"]["schema"] == "vl.internet-vi.v1"
            assert d_br["receipt"]["urls_observed"] == 2
            _assert_both_pass_identical(tmp_path, d_br["receipt"], "cli_ivi_daemon_bridged")
        finally:
            srv.stop()
    finally:
        fixture.stop()
