"""Comprehensive tests for the Continuous Multi-Repo GTN Pipeline (`vl.gtn_continuous_pipeline`).

Verifies:
  - Pure-integer Q16.16 log2 & zero-float AST compliance
  - Structural-Vision zero-float ByteVisionObserver & active attention anomaly ranking
  - E-CPU Internet-DAG topological execution, Git blob SHA-1, strong-ETag & cycle/path fail-closed gates
  - Append-only SHA-256 event-chain integrity & tamper rejection
  - Full `continuous_cycle` directive with dual-auditor (`audit.py` + `audit.mjs`) parity
"""

from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import pytest

from vl.gtn_continuous_pipeline import (
    AppendOnlyEventChain,
    ByteVisionObserver,
    ContinuousPipelineError,
    ECPUDataGatheringDAG,
    _log2_q16_ratio,
    git_blob_sha1,
    validate_strong_etag,
)
from vl.gtn_repo_director import (
    DirectorSecurityError,
    REPO_ROOT,
    audit_python_source_strict,
    execute_gtn_directive,
    format_markdown_summary,
)


def test_pure_integer_log2_and_zero_float_ast_compliance() -> None:
    assert _log2_q16_ratio(1, 1) == 0
    assert _log2_q16_ratio(1, 2) == -65536
    assert _log2_q16_ratio(1, 4) == -131072
    assert _log2_q16_ratio(1, 256) == -524288
    # 3/4 -> log2(0.75) ~= -0.4150375 -> -27200 in Q16.16
    val = _log2_q16_ratio(3, 4)
    assert -27210 <= val <= -27190

    with pytest.raises(ContinuousPipelineError):
        _log2_q16_ratio(0, 10)
    with pytest.raises(ContinuousPipelineError):
        _log2_q16_ratio(5, 4)

    # The entire continuous pipeline module itself must pass strict zero-float AST audit!
    src_path = REPO_ROOT / "python" / "vl" / "gtn_continuous_pipeline.py"
    ast_res = audit_python_source_strict(src_path.read_text(encoding="utf-8"), src_path.name)
    assert ast_res["ok"] is True, f"AST violations: {ast_res['violations']}"

    # Augmented true division (/=) must be rejected as float-producing
    aug_div = audit_python_source_strict("x = 4\nx /= 2\n", "aug_div.py")
    assert aug_div["ok"] is False
    assert any("TRUE_DIV_FLOAT" in v for v in aug_div["violations"])


def test_byte_vision_observer_attention_anomaly_and_edge_cases() -> None:
    obs = ByteVisionObserver(window_size=64)

    # Edge case: empty bytes
    empty = obs.observe(b"", source="empty")
    assert empty["window_count"] == 1
    assert empty["observed_byte_count"] == 0
    assert empty["windows"][0]["features"]["entropy_milli_bits"] == 0
    assert empty["git_blob_sha1"] == hashlib.sha1(b"blob 0\0").hexdigest()

    # Anomaly detection: 3 uniform windows + 1 diverse structured window in the middle
    uniform_a = b"A" * 64
    anomalous = bytes(range(32, 96))  # 64 distinct printable bytes -> ~6000 milli-bits entropy
    uniform_b = b"A" * 64
    uniform_c = b"A" * 64
    payload = uniform_a + anomalous + uniform_b + uniform_c

    res = obs.observe(payload, source="synthetic_anomaly")
    assert res["window_count"] == 4
    top = res["attention_ranking"][0]
    assert top["window_id"] == "window:1"
    assert top["entropy_milli_bits"] >= 5900
    assert top["residual_l1"] > 0
    assert res["git_blob_sha1"] == git_blob_sha1(payload)


def test_ecpu_dag_execution_and_fail_closed_gates(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    # 1. Valid multi-node DAG
    dag = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
    dag.add_node("f0", "repo_file_observe", params={"path": str(sample)})
    dag.add_node(
        "h0",
        "http_etag_observe",
        params={"etag": '"strong-1"', "range_start": 0, "range_end": 15, "total_bytes": 64, "fixture_text": "hello world"},
    )
    dag.add_node("v0", "byte_vision_scan", deps=["f0", "h0"], params={"window_size": 32})
    out = dag.execute()
    assert out["execution_order"] == ["f0", "h0", "v0"]
    assert out["event_count"] == 3
    assert len(out["event_head"]) == 64
    assert out["node_results"]["v0"]["observed_byte_count"] == len(sample.read_bytes()) + len(b"hello world")

    # 2. Cycle detection must fail closed
    cyc_dag = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
    cyc_dag.add_node("a", "byte_vision_scan", deps=["b"])
    cyc_dag.add_node("b", "byte_vision_scan", deps=["a"])
    with pytest.raises(ContinuousPipelineError, match="cycle"):
        cyc_dag.topological_order()

    # 3. Path traversal outside allowlisted root must fail closed
    outside = tmp_path.parent / "outside_secret.txt"
    outside.write_text("nope", encoding="utf-8")
    try:
        bad_dag = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
        bad_dag.add_node("esc", "repo_file_observe", params={"path": str(outside)})
        with pytest.raises(ContinuousPipelineError, match="outside allowlisted roots"):
            bad_dag.execute()
    finally:
        outside.unlink(missing_ok=True)

    # 4. Weak ETag, malformed RFC 9110 ETag (CRLF/internal quote/single quote), & invalid byte range must fail closed
    assert validate_strong_etag('"abc"') is True
    assert validate_strong_etag('W/"abc"') is False
    assert validate_strong_etag("abc") is False
    assert validate_strong_etag('"') is False
    assert validate_strong_etag('"a"b"') is False
    assert validate_strong_etag('"a\r\nX-Injected: 1"') is False

    weak_dag = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
    weak_dag.add_node("w", "http_etag_observe", params={"etag": 'W/"weak"', "range_start": 0, "range_end": 1, "total_bytes": 10})
    with pytest.raises(ContinuousPipelineError, match="weak or invalid ETag"):
        weak_dag.execute()

    # 5. Offline expected_sha256 mismatch & invalid max_bytes must fail closed
    bad_sha_dag = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
    bad_sha_dag.add_node(
        "s",
        "http_etag_observe",
        params={
            "etag": '"strong-1"',
            "range_start": 0,
            "range_end": 3,
            "total_bytes": 16,
            "fixture_text": "abcd",
            "expected_sha256": "0" * 64,
        },
    )
    with pytest.raises(ContinuousPipelineError, match="sha256 mismatch"):
        bad_sha_dag.execute()

    neg_dag = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
    neg_dag.add_node("n", "repo_file_observe", params={"path": str(sample), "max_bytes": -1})
    with pytest.raises(ContinuousPipelineError, match="max_bytes"):
        neg_dag.execute()


def test_ecpu_dag_live_http_etag_observe_harness(tmp_path: Path) -> None:
    payload = b"ECPU-DAG-LIVE-PAYLOAD-0123456789"
    payload_sha = hashlib.sha256(payload).hexdigest()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/weak":
                self.send_response(200)
                self.send_header("ETag", 'W/"weak-etag"')
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/range":
                rng = self.headers.get("Range", "")
                if rng == "bytes=0-3":
                    part = payload[:4]
                    self.send_response(206)
                    self.send_header("ETag", '"strong-range"')
                    self.send_header("Content-Length", str(len(part)))
                    self.end_headers()
                    self.wfile.write(part)
                    return
            if self.headers.get("If-None-Match") == '"strong-v1"':
                self.send_response(304)
                self.send_header("ETag", '"strong-v1"')
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("ETag", '"strong-v1"')
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"

        # Default (allow_local_http=False) must refuse non-https URLs
        dag_no_http = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
        dag_no_http.add_node("h", "http_etag_observe", params={"url": f"{base}/ok", "live_fetch": True})
        with pytest.raises(ContinuousPipelineError, match="requires https://"):
            dag_no_http.execute()

        # 200 OK with strong ETag + matching expected_sha256
        dag_200 = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
        dag_200.add_node(
            "h",
            "http_etag_observe",
            params={"url": f"{base}/ok", "live_fetch": True, "allow_local_http": True, "expected_sha256": payload_sha},
        )
        out_200 = dag_200.execute()
        assert out_200["node_results"]["h"]["http_status"] == 200
        assert out_200["node_results"]["h"]["sha256"] == payload_sha
        assert out_200["raw_blobs"]["h"] == payload

        # 206 Partial Content with Range header + expected_sha256 verified
        dag_206 = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
        dag_206.add_node(
            "h",
            "http_etag_observe",
            params={
                "url": f"{base}/range",
                "live_fetch": True,
                "allow_local_http": True,
                "range_start": 0,
                "range_end": 3,
                "expected_sha256": hashlib.sha256(payload[:4]).hexdigest(),
            },
        )
        out_206 = dag_206.execute()
        assert out_206["node_results"]["h"]["http_status"] == 206
        assert out_206["raw_blobs"]["h"] == payload[:4]

        # 304 Not Modified with If-None-Match
        dag_304 = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
        dag_304.add_node(
            "h",
            "http_etag_observe",
            params={"url": f"{base}/ok", "etag": '"strong-v1"', "live_fetch": True, "allow_local_http": True},
        )
        out_304 = dag_304.execute()
        assert out_304["node_results"]["h"]["http_status"] == 304
        assert out_304["node_results"]["h"]["byte_length"] == 0

        # Weak ETag response must fail closed
        dag_weak = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
        dag_weak.add_node(
            "h",
            "http_etag_observe",
            params={"url": f"{base}/weak", "live_fetch": True, "allow_local_http": True},
        )
        with pytest.raises(ContinuousPipelineError, match="weak or invalid ETag"):
            dag_weak.execute()

        # SHA-256 mismatch on 200 must fail closed
        dag_mismatch = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
        dag_mismatch.add_node(
            "h",
            "http_etag_observe",
            params={"url": f"{base}/ok", "live_fetch": True, "allow_local_http": True, "expected_sha256": "0" * 64},
        )
        with pytest.raises(ContinuousPipelineError, match="sha256 mismatch"):
            dag_mismatch.execute()
    finally:
        server.shutdown()
        server.server_close()

    # Transport error (closed port) must wrap cleanly in ContinuousPipelineError
    dag_err = ECPUDataGatheringDAG(allowlisted_roots=[tmp_path])
    dag_err.add_node(
        "h",
        "http_etag_observe",
        params={"url": f"http://127.0.0.1:{port}/closed", "live_fetch": True, "allow_local_http": True},
    )
    with pytest.raises(ContinuousPipelineError, match="transport error"):
        dag_err.execute()


def test_append_only_event_chain_tamper_detection() -> None:
    chain = AppendOnlyEventChain()
    chain.append("OPEN", {"step": 1})
    chain.append("COMMIT", {"step": 2, "ok": True})
    ver = chain.verify()
    assert ver["ok"] is True
    assert ver["event_count"] == 2

    # Tamper payload -> verify must raise
    chain.events[0]["payload"]["step"] = 99
    with pytest.raises(ContinuousPipelineError, match="digest tampered"):
        chain.verify()

    # Float in initial_events must fail closed via canonical metadata validation
    bad_body = {"seq": 1, "kind": "BAD", "payload": {"x": 1.5}, "prev": "0" * 64}
    bad_dig = hashlib.sha256(json.dumps(bad_body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    with pytest.raises(Exception):
        AppendOnlyEventChain([{**bad_body, "digest": bad_dig}])


def test_gtn_director_continuous_cycle_end_to_end() -> None:
    receipt = execute_gtn_directive(
        directive="continuous_cycle",
        prompt="stream http range etag virtual ground shard and scan byte vision",
        target_file="python/vl/gtn_repo_pack.py,python/vl/gtn_continuous_pipeline.py",
    )
    assert receipt["ok"] is True
    assert receipt["status"] == "COMMITTED"
    assert receipt["dual_audit"]["dual_auditor_parity"] is True

    res = receipt["result"]
    assert res["routing"]["best_domain"] == "net_virtual"
    assert res["routing"]["revocation_exact_zero"] is True
    assert len(res["dag_execution_order"]) == 4  # 2 files + 1 http_etag + 1 vision_scan
    assert res["byte_vision"]["window_count"] >= 2
    assert len(res["joint_attention"]) >= 1
    assert len(res["interaction_plan"]) == 3
    assert len(res["event_chain_head"]) == 64

    md = format_markdown_summary(receipt)
    assert "Continuous E-CPU DAG Nodes" in md
    assert "Top Joint Attention Target" in md

    # Unknown cartridge triggers H^1 conflict refusal
    refused = execute_gtn_directive(
        directive="continuous_cycle",
        prompt="prove fwht parseval",
        cartridges=["nonexistent_cartridge"],
    )
    assert refused["ok"] is False
    assert refused["status"] == "REFUSED_H1_CONFLICT"

    # Path traversal in target_file must fail closed
    with pytest.raises(DirectorSecurityError, match="outside repo"):
        execute_gtn_directive(
            directive="continuous_cycle",
            prompt="escape",
            target_file="../README.md",
        )
