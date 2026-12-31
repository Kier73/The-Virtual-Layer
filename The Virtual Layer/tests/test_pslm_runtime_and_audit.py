"""End-to-end tests for In-Motion PSLM live runtime, dual-language audit.{py,mjs}, and vl bench."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import pytest

from adapters.intelligence.pslm_core import InMotionPSLM, verify_pslm_motion_receipt
from adapters.intelligence.pslm_runtime import (
    CausalOrderPSLMReducer,
    EpistemicForagingController,
    LiveInternetPSLMBridge,
    PSLMCapsuleCodec,
    ProvenanceGroundedRealizer,
    StreamingVisionPSLMBridge,
    run_pslm_motion_benchmark,
)
from vl.bench import _bench_pslm_motion
from vl.triad import K3
from verifiers.audit import audit_key_state_capsule, audit_pslm_motion_receipt


def _u(scheme: str, rest: str) -> str:
    return f"{scheme}://{rest}"


class _FixtureSiteState:
    def __init__(self) -> None:
        self.pages: dict[str, tuple[str, bytes]] = {
            "/index.html": (
                '"etag-idx-v1"',
                (
                    "<html><body>"
                    "<p>Photon is a boson. Boson carries force.</p>"
                    '<a href="/deep.html">Deep Physics</a>'
                    "</body></html>"
                ).encode("utf-8"),
            ),
            "/deep.html": (
                '"etag-deep-v1"',
                (
                    "<html><body>"
                    "<p>Force accelerates mass. Gravity bends spacetime.</p>"
                    "</body></html>"
                ).encode("utf-8"),
            ),
        }


def _start_loopback_site(state: _FixtureSiteState) -> tuple[ThreadingHTTPServer, int, threading.Thread]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            entry = state.pages.get(self.path)
            if entry is None:
                self.send_response(404)
                self.end_headers()
                return
            etag, payload = entry
            inm = self.headers.get("If-None-Match")
            if inm == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng.split("=", 1)[1]
                s_str, e_str = spec.split("-", 1)
                start = int(s_str)
                end = min(len(payload) - 1, int(e_str) if e_str else len(payload) - 1)
                chunk = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("ETag", etag)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("ETag", etag)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, thread


def test_live_loopback_http_bridge_304_drift_and_foraging() -> None:
    state = _FixtureSiteState()
    server, port, _thread = _start_loopback_site(state)
    try:
        pslm = InMotionPSLM(max_local_bytes=65_536, init_dim=12)
        bridge = LiveInternetPSLMBridge(
            pslm,
            allowed_hosts={"127.0.0.1"},
            allow_loopback=True,
            max_bytes_per_url=16_384,
        )
        seed_url = _u("http", f"127.0.0.1:{port}/index.html")
        deep_url = _u("http", f"127.0.0.1:{port}/deep.html")

        # Autonomous epistemic foraging discovers /deep.html from /index.html
        controller = EpistemicForagingController(bridge, max_pages=4)
        steps = controller.forage([seed_url], target_query="photon carries force")
        urls_visited = [s.url for s in steps]
        assert seed_url in urls_visited
        assert deep_url in urls_visited
        assert bridge.peak_resident_bytes <= pslm.max_local_bytes

        # Conditional revalidation -> HTTP 304 Not Modified zero-body hit
        rep_304 = bridge.observe_url(seed_url, revalidate_if_cached=True)
        assert rep_304.status == "CACHED_304"
        assert rep_304.from_304_cache is True
        assert rep_304.bytes_observed == 0
        assert pslm._stats["conditional_304_hits"] >= 1

        # Mutate remote page -> RevisionPin drift detection + re-ingestion
        state.pages["/index.html"] = (
            '"etag-idx-v2"',
            b"<html><body><p>Photon is a boson. Gluon binds quark.</p></body></html>",
        )
        rep_drift = bridge.observe_url(seed_url, revalidate_if_cached=True)
        assert rep_drift.status == "DRIFT_REINGESTED"
        assert rep_drift.drifted_from_revision is not None
        assert pslm._stats["drift_rejections"] >= 1

        # Provenance-grounded realization + K3 epistemic abstention
        realizer = ProvenanceGroundedRealizer(pslm)
        ans_true = realizer.answer_triple("photon", "is_a", "boson")
        assert ans_true.truth == K3.TRUE
        assert ans_true.abstained is False
        assert len(ans_true.citations) >= 1

        ans_unk = realizer.answer_triple("unicorn", "is_a", "boson")
        assert ans_unk.truth == K3.UNKNOWN
        assert ans_unk.abstained is True
    finally:
        server.shutdown()
        server.server_close()


def test_ssrf_and_unlisted_host_refusal_live_bridge() -> None:
    pslm = InMotionPSLM(max_local_bytes=32_768, init_dim=12)
    bridge = LiveInternetPSLMBridge(pslm, allowed_hosts={"127.0.0.1"}, allow_loopback=True)
    metadata_url = _u("http", "169.254.169.254/latest/meta-data/")
    rep = bridge.observe_url(metadata_url)
    assert rep.status == "REFUSED_AUTHORITY"
    assert rep.refusal_reason is not None
    assert pslm._stats["ssrf_blocks"] >= 1


def test_streaming_vision_bridge_novelty_gating_and_capsule() -> None:
    pslm = InMotionPSLM(max_local_bytes=65_536, init_dim=12)
    sv = StreamingVisionPSLMBridge(pslm, dimension=16, window_size=64, max_local_bytes=16_384)
    chunks = [
        b"Photon is a boson. Boson carries force. " * 6,
        b"Photon is a boson. Boson carries force. " * 6,
        b"Mitochondria produces ATP. Neuron is a cell. " * 6,
    ]
    res = sv.ingest_stream_chunks(chunks, media_type="text/plain")
    assert res["windows_total"] == 3
    assert res["windows_compiled"] >= 1
    assert res["resident_bytes"] <= res["max_local_bytes"]

    capsule = sv.export_observer_capsule(capsule_id="pslm-vision-test-v1")
    audit_res = audit_key_state_capsule(capsule.to_dict())
    assert audit_res["status"] == "PASS"


def test_causal_order_reducer_arrival_invariance() -> None:
    reducer = CausalOrderPSLMReducer(marker_pattern="AXIOM")
    seg_in_order = [
        (0, "AXIOM Proton is a hadron."),
        (1, "AXIOM Hadron forms nucleus."),
        (2, "AXIOM Electron orbits nucleus."),
    ]
    seg_shuffled = [seg_in_order[2], seg_in_order[0], seg_in_order[1]]

    p1 = InMotionPSLM(max_local_bytes=32_768, init_dim=12)
    p2 = InMotionPSLM(max_local_bytes=32_768, init_dim=12)
    r1 = reducer.reduce_shuffled_segments(seg_in_order, p1)
    r2 = reducer.reduce_shuffled_segments(seg_shuffled, p2)

    assert r1["canonical_digest"] == r2["canonical_digest"]
    assert r1["causal_matches"] == r2["causal_matches"] == 3
    assert p1.horn.axioms == p2.horn.axioms
    assert p1.horn.derived == p2.horn.derived


def test_pslm_capsule_codec_round_trip() -> None:
    pslm = InMotionPSLM(max_local_bytes=65_536, init_dim=12)
    pslm.ingest_payload(
        url="fixture://pslm/roundtrip",
        raw_bytes=b"Photon is a boson. Boson carries force.",
        media_type="text/plain",
        etag='"v1"',
    )
    sv = StreamingVisionPSLMBridge(pslm, dimension=16, window_size=64, max_local_bytes=16_384)
    sv.ingest_stream_chunks([b"Quark forms hadron. " * 6], media_type="text/plain")
    obs_cap = sv.export_observer_capsule(capsule_id="pslm-cap-rt-v1")

    snap = PSLMCapsuleCodec.export_snapshot(pslm, observer_capsule=obs_cap)
    restored = PSLMCapsuleCodec.restore_snapshot(snap)
    assert restored.horn.axioms == pslm.horn.axioms
    assert restored.horn.derived == pslm.horn.derived
    assert restored.query_k3("photon", "is_a", "boson")[0] == K3.TRUE

    tampered = dict(snap)
    tampered["max_local_bytes"] = 999_999
    with pytest.raises(ValueError, match="snapshot_digest mismatch"):
        PSLMCapsuleCodec.restore_snapshot(tampered)


def test_dual_language_audit_py_and_mjs_on_live_receipt(tmp_path: Path) -> None:
    pslm = InMotionPSLM(max_local_bytes=65_536, init_dim=12)
    pslm.ingest_payload(
        url="fixture://pslm/audit",
        raw_bytes=b"Photon is a boson. Boson carries force.",
        media_type="text/plain",
        etag='"audit-v1"',
    )
    receipt = pslm.emit_receipt(status="OK")
    assert verify_pslm_motion_receipt(receipt) is True
    assert audit_pslm_motion_receipt(receipt)["status"] == "PASS"

    repo_root = Path(__file__).resolve().parents[1]
    bundle_path = tmp_path / "pslm_receipt.json"
    bundle_path.write_text(json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")

    # Python CLI audit.py --bundle
    py_proc = subprocess.run(
        [sys.executable, str(repo_root / "verifiers" / "audit.py"), "--bundle", str(bundle_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    py_out = json.loads(py_proc.stdout)
    assert py_out["status"] == "PASS"
    assert py_out["receipt_digest"] == receipt["receipt_digest"]

    # Node.js CLI audit.mjs --bundle (if node is installed)
    node_bin = shutil.which("node")
    if node_bin is not None:
        js_proc = subprocess.run(
            [node_bin, str(repo_root / "verifiers" / "audit.mjs"), "--bundle", str(bundle_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        js_out = json.loads(js_proc.stdout)
        assert js_out["status"] == "PASS"
        assert js_out["receipt_digest"] == receipt["receipt_digest"]

        # Float token rejection parity check
        bad_path = tmp_path / "pslm_receipt_float.json"
        bad_raw = json.dumps(receipt, sort_keys=True).replace('"seq": 1', '"seq": 1.0')
        bad_path.write_text(bad_raw + "\n", encoding="utf-8")
        bad_py = subprocess.run(
            [sys.executable, str(repo_root / "verifiers" / "audit.py"), "--bundle", str(bad_path)],
            capture_output=True,
            text=True,
        )
        bad_js = subprocess.run(
            [node_bin, str(repo_root / "verifiers" / "audit.mjs"), "--bundle", str(bad_path)],
            capture_output=True,
            text=True,
        )
        assert bad_py.returncode != 0
        assert bad_js.returncode != 0


def test_vl_bench_pslm_motion_integration() -> None:
    res = _bench_pslm_motion()
    assert res["ok"] is True
    assert res["axiom_count_admitted"] >= 1
    assert audit_pslm_motion_receipt(res["receipt"])["status"] == "PASS"

    direct = run_pslm_motion_benchmark()
    assert direct["ok"] is True
