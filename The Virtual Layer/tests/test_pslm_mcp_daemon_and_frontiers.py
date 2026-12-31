"""Comprehensive tests for PSLM MCP Server, VL-Daemon HTTP routes, and Wave-2 Frontier Engines."""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

VL_ROOT = Path(__file__).resolve().parents[1]
for _p in (VL_ROOT, VL_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from adapters.intelligence.pslm_core import InMotionPSLM, K3
from adapters.intelligence.pslm_frontiers import (
    IntentionPSLMReframer,
    PSLMCohomologicalSurgeryBridge,
    PSLMHankelDynamicsMonitor,
    PSLMQ16Lowerer,
    PSLMRupProofEngine,
    PSLMWanDeltaMeshCodec,
    PSLMWorkbenchBridge,
    PolyphonicPSLMSwarm,
    SelfCompoundingPSLMLoop,
    SwarmClaim,
)
from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime
from vl.mcp_server import VLMcpServer


def _u(scheme: str, rest: str) -> str:
    return scheme + "://" + rest


def test_mcp_server_pslm_tools_and_sandbox(tmp_path: Path) -> None:
    rt = VLDaemonRuntime(tmp_path / "mcp_state")
    srv = VLMcpServer(rt)

    # 1. tools/list exposes all 6 pslm_* tools
    resp_tools = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert resp_tools is not None
    tool_names = {t["name"] for t in resp_tools["result"]["tools"]}
    for expected in ("pslm_schema", "pslm_exec", "pslm_forage", "pslm_query", "pslm_bench", "pslm_audit"):
        assert expected in tool_names

    # 2. resources/read vl://pslm/schema returns valid machine-readable schema
    resp_res = srv.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "vl://pslm/schema"}}
    )
    assert resp_res is not None
    schema_obj = json.loads(resp_res["result"]["contents"][0]["text"])
    assert schema_obj["schema"] == "vl.pslm-agent-schema.v1"

    # 3. tools/call pslm_bench + pslm_audit round-trip
    resp_bench = srv.handle_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "pslm_bench", "arguments": {}}}
    )
    assert resp_bench is not None and resp_bench["result"]["isError"] is False
    bench_out = resp_bench["result"]["structuredContent"]
    bench_receipt = bench_out.get("receipt", bench_out)
    assert bench_receipt["schema"] == "vl.pslm-motion.v1"
    assert bench_receipt["hallucination_ppm"] == 0

    resp_audit = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "pslm_audit", "arguments": {"receipt": bench_receipt}},
        }
    )
    assert resp_audit is not None and resp_audit["result"]["isError"] is False
    assert resp_audit["result"]["structuredContent"].get("status") == "PASS"

    # 4. Security guard: arbitrary filesystem path on pslm.snapshot over MCP must be refused
    resp_refuse = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "pslm_exec",
                "arguments": {"ops": [{"op": "pslm.snapshot", "path": "C:/evil.json"}]},
            },
        }
    )
    assert resp_refuse is not None and resp_refuse["result"]["isError"] is True
    assert resp_refuse["result"]["structuredContent"]["refused"] is True


def test_daemon_http_pslm_routes_and_auth(tmp_path: Path) -> None:
    rt = VLDaemonRuntime(tmp_path / "daemon_state")
    tok = "pslm-bearer-token-verify-2026"
    server = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=tok)
    base_url = server.start_background()
    try:
        client = VLDaemonClient(base_url, auth_token=tok)
        schema = client.pslm_schema()
        assert schema["schema"] == "vl.pslm-agent-schema.v1"

        bench = client.pslm_bench()
        assert bench.get("receipt", bench)["schema"] == "vl.pslm-motion.v1"

        q_out = client.pslm_query(
            {
                "ingest": [
                    {
                        "url": _u("https", "kb.example.org/birds"),
                        "text": "A bird is warm-blooded. A penguin is a bird.",
                    }
                ],
                "subject": "penguin",
                "relation": "is_a",
                "object": "warm-blooded",
            }
        )
        assert q_out["status"] == "OK"
        k3_step = next(r for r in q_out["results"] if r["op"] == "pslm.query_k3")
        assert k3_step["output"]["k3"] == "true"

        exec_dsl = client.pslm_exec(
            {
                "dsl": (
                    f'INGEST url="{_u("https", "kb.example.org/p")}" text="A photon is a boson."\n'
                    'QUERY subject="photon" relation="is_a" object="boson"\n'
                    'EMIT status="OK"\n'
                )
            }
        )
        assert exec_dsl["status"] == "OK"
        assert exec_dsl["pslm_receipt"]["schema"] == "vl.pslm-motion.v1"
    finally:
        server.stop()


def test_frontier_1_rup_contradiction_proofs() -> None:
    pslm = InMotionPSLM(max_local_bytes=32_768)
    pslm.ingest_payload(
        _u("https", "kb.example.org/bio"),
        b"A bird is warm-blooded. A penguin is a bird.",
    )
    cert = PSLMRupProofEngine.certify_poisoned_axiom(pslm, ("penguin", "is_a", "cold-blooded"))
    assert cert["schema"] == "vl.pslm-rup-certificate.v1"
    assert cert["rup_verified_python"] == 1
    assert PSLMRupProofEngine.verify_certificate(cert) is True

    # Tampering must fail closed
    tampered = dict(cert)
    tampered["num_vars"] = cert["num_vars"] + 1
    assert PSLMRupProofEngine.verify_certificate(tampered) is False


def test_frontier_2_polyphonic_swarm_byzantine_quarantine() -> None:
    swarm = PolyphonicPSLMSwarm(quorum_size=2)
    round_res = swarm.resolve_round(
        [
            SwarmClaim("agent_a", "photon", "is_a", "boson", polarity="POS"),
            SwarmClaim("agent_b", "photon", "is_a", "boson", polarity="POS"),
            SwarmClaim("agent_byz", "photon", "not_is_a", "boson", polarity="POS"),
            # Same-agent equivocation
            SwarmClaim("agent_equiv", "electron", "is_a", "fermion", polarity="POS"),
            SwarmClaim("agent_equiv", "electron", "not_is_a", "fermion", polarity="POS"),
        ]
    )
    assert round_res["schema"] == "vl.pslm-swarm-round.v1"
    assert "agent_byz" in round_res["newly_quarantined"]
    assert "agent_equiv" in round_res["newly_quarantined"]
    assert round_res["admitted_count"] == 1
    assert round_res["admitted"][0]["action"] == "BYZANTINE_QUARANTINE"
    assert len(round_res["rup_cert_digests"]) == 1


def test_frontier_3_intention_prefetch_reframing() -> None:
    urls = [
        _u("https", "kb.example.org/index.html"),
        _u("https", "kb.example.org/photon-boson"),
        _u("https", "kb.example.org/recipes/pasta"),
        _u("https", "kb.example.org/sports/tennis"),
    ]
    # Initial field alone ("has_target_token") collides on index.html vs recipes/pasta -> refused when CEGAR off
    refused = IntentionPSLMReframer.reframe_frontier(
        urls,
        "photon is_a boson",
        initial_fields=("has_target_token",),
        allow_cegar_refine=False,
    )
    assert refused["status"] == "REFUSED_LOSSY_COLLISION"
    assert refused["collision_witness"] is not None
    assert refused["pruned_count"] == 0

    # With CEGAR refinement, adds "is_index", achieves action sufficiency, and prunes 2 irrelevant URLs pre-fetch
    certified = IntentionPSLMReframer.reframe_frontier(
        urls,
        "photon is_a boson",
        initial_fields=("has_target_token",),
        allow_cegar_refine=True,
    )
    assert certified["status"] == "CERTIFIED_ACTION_SUFFICIENT"
    assert "is_index" in certified["intended_fields"]
    assert certified["pruned_count"] == 2
    assert certified["retained_count"] == 2


def test_frontier_4_hankel_exact_q_regime_shift() -> None:
    # Constant-parity rational stream over alphabet ('a', 'b'): P(w) = 1 if count('a') % 2 == 0 else 2
    alphabet = ("a", "b")
    words = [""]
    for _ in range(3):
        words = words + [w + c for w in words for c in alphabet]
    baseline = {w: Fraction(1 if w.count("a") % 2 == 0 else 2, 1) for w in set(words)}

    # Clean live stream -> zero drift
    clean = PSLMHankelDynamicsMonitor.fit_and_audit_regime(
        alphabet, baseline, {"": 1, "a": 2, "aa": 1, "aba": 1}
    )
    assert clean["regime_shift_detected"] == 0
    assert clean["hankel_rank"] >= 1

    # Regime shift on "aa" -> exact rational residual detected
    shifted = PSLMHankelDynamicsMonitor.fit_and_audit_regime(
        alphabet, baseline, {"": 1, "aa": 5}
    )
    assert shifted["regime_shift_detected"] == 1
    assert shifted["drifted_words"][0]["word"] == "aa"
    assert shifted["drifted_words"][0]["residual_q"] == "4/1"


def test_frontier_5_q16_lowering_and_frontier_6_workbench_bridge(tmp_path: Path) -> None:
    pslm = InMotionPSLM(max_local_bytes=32_768)
    src_url = _u("https", "kb.example.org/physics")
    pslm.ingest_payload(src_url, b"A photon is a boson. A boson carries force.")

    # Frontier 5: Q16 lowering
    q16 = PSLMQ16Lowerer.lower_manifold(pslm)
    assert q16["schema"] == "vl.pslm-q16-bundle.v1"
    assert q16["entity_count"] >= 2
    assert q16["buffer_bytes"] == q16["total_int32_elems"] * 4
    assert PSLMQ16Lowerer.dot_q16([65536, 32768], [65536, 65536]) == 98304

    # Frontier 6: Crash-safe VLWorkbenchSession checkpoint + restore + drift invalidation
    bridge = PSLMWorkbenchBridge(tmp_path / "wb_session")
    try:
        cp = bridge.commit_pslm_checkpoint(pslm, key="run1")
        assert cp["schema"] == "vl.pslm-workbench-checkpoint.v1"
        assert cp["implication_edges_recorded"] >= 1

        restored = bridge.restore_from_operation(cp["operation_id"])
        truth, _ = restored.query_k3("photon", "is_a", "boson")
        assert truth == K3.TRUE

        pins = pslm.pins_for_triple(("photon", "is_a", "boson"))
        pin_dg = pins[0].payload_sha256 if pins else cp["snapshot_digest"]
        drift = bridge.propagate_source_drift(pslm, pin_dg, src_url)
        assert drift["session_implications_invalidated"] >= 1
        assert drift["pslm_drift_rejections"] >= 1
    finally:
        bridge.close()


def test_frontier_upgrades_koopman_q16_verilog_compounding_surgery_wan(tmp_path: Path) -> None:
    # 1. Koopman-Hankel 3-action regime controller
    alphabet = ("a", "b")
    words = [""]
    for _ in range(3):
        words = words + [w + c for w in words for c in alphabet]
    baseline = {w: Fraction(1 if w.count("a") % 2 == 0 else 2, 1) for w in set(words)}
    hold = PSLMHankelDynamicsMonitor.evaluate_koopman_hankel_regime(
        epoch=1,
        alphabet=alphabet,
        baseline_probe=baseline,
        live_probe=baseline,
        frontier_words=("", "a", "aa"),
        pfg_args=(2, ((1,), (2,)), (1,)),
    )
    assert hold["action"] == "HOLD"
    assert hold["koopman_rank"] >= 1

    # 2. Q16 mode=1 single-shift (<= 0.5 LSB) + Verilog-2001 RTL tile emitter
    assert PSLMQ16Lowerer.dot_q16([65536, 32768], [65536, 65536], mode=1) == 98304
    rtl = PSLMQ16Lowerer.emit_verilog_k3_tile()
    assert rtl["schema"] == "vl.pslm-verilog-tile.v1"
    assert "prod64 >>> 16" in rtl["verilog_source"]
    assert "endmodule" in rtl["verilog_source"]

    # 3. Frontier 7: Self-Compounding Loop + MRL lift + Anti-Forgetting
    pslm = InMotionPSLM(max_local_bytes=65_536)
    pslm.ingest_payload(_u("https", "kb.example.org/base"), b"A bird is warm-blooded. A penguin is a bird.")
    wb = PSLMWorkbenchBridge(tmp_path / "compound_wb")
    try:
        loop = SelfCompoundingPSLMLoop(pslm, wb, anchor_triples=[("penguin", "is_a", "warm-blooded")])
        tick1 = loop.step(
            source_url=_u("https", "kb.example.org/phys"),
            raw_bytes=b"A photon is a boson.",
            trigger_mrl_lift=True,
        )
        assert tick1["status"] == "COMMITTED"
        assert tick1["regressions"] == 0
        assert tick1["lifted_to_dim"] == 32
    finally:
        wb.close()

    # 4. Frontier 8: Cohomological Weight Surgery contrastive batch
    batch = PSLMCohomologicalSurgeryBridge.build_contrastive_batch(
        pslm,
        [
            ("penguin", "is_a", "warm-blooded"),
            ("penguin", "is_a", "cold-blooded"),
            ("unicorn", "is_a", "mammal"),
            ("photon", "is_a", "boson"),
        ],
        quarantined_triples=[("photon", "is_a", "boson")],
    )
    assert batch["positive_count"] == 1
    assert batch["hard_negative_count"] == 1
    assert batch["excluded_unknown_count"] == 1
    assert batch["excluded_quarantined_count"] == 1

    # 5. Frontier 9: WAN Delta Mesh commutative merge (<= 4096 B)
    d1 = PSLMWanDeltaMeshCodec.encode_delta("node-a", 1, [("photon", "is_a", "boson")], source_pin_sha256="a" * 64)
    d2 = PSLMWanDeltaMeshCodec.encode_delta("node-b", 1, [("electron", "is_a", "fermion")], source_pin_sha256="b" * 64)
    assert PSLMWanDeltaMeshCodec.verify_delta(d1) is True
    m_ab = PSLMWanDeltaMeshCodec.merge_deltas([d1, d2])
    m_ba = PSLMWanDeltaMeshCodec.merge_deltas([d2, d1])
    assert m_ab["receipt_digest"] == m_ba["receipt_digest"]
    assert m_ab["merged_triple_count"] == 2
