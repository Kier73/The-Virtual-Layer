r"""Phase 2 Verification Suite — Receiver Authority, `os._exit(73)` Quorum Crash-Recovery,
Navigable Fabric, Comm-to-Compute Substrates, and Linux Kernel `FAB-008` / `PATH-GROUND-002/004`."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from adapters.linux_net import (
    LinuxNetRefusedError,
    kernel_byte_add,
    observe_connected_udp_decimation,
    observe_loopback_ip_ttl,
    probe_linux_net_capabilities,
    run_netns_tc_netem_udp_probe,
    synthesize_full_adder_from_kernel_nand,
    verify_ttl_stage_role,
)
from vl.authority import (
    AuthorityRefusedError,
    CasQuantumRegister,
    ContinuityStageSpec,
    Ed25519QuorumCluster,
    GenesisContinuityRunner,
    PageSpace,
    ReceiverHypervisor,
)
from vl.canonical import Ed25519Keypair
from vl.fabric import (
    FabricTransportError,
    ReliableChannel,
    TerminalDataflowFabric,
    WorkloadDescriptor,
    generate_ephemeral_mtls_certs,
    mtls_roundtrip_exchange,
    openssl_available,
    project_bounded_intent,
)
from vl.ground import NavigationCostVector
from vl.transit import (
    DelayLoopEngine,
    MailInstruction,
    OnlineFlashStreamState,
    QueueBackend,
    ReferenceMailBackend,
    TransitSubstrateError,
    VirtualMemoryMovementView,
)
from vl.triad import EpistemicStatus

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def _make_5_node_quorum() -> Ed25519QuorumCluster:
    signers = {
        f"node-{i}": Ed25519Keypair.from_seed(bytes([i * 17 + j for j in range(32)]))
        for i in range(1, 6)
    }
    return Ed25519QuorumCluster("lineage.phase2.v1", signers)


def test_real_os_exit_73_crash_recovery_and_cross_language_quorum_audit(tmp_path: Path) -> None:
    """Crash-Recovery Adversarial Gate:
    1. Spawn a real child subprocess that executes stages 0 & 1 and hard-crashes via `os._exit(73)` after stage 1.
    2. Verify forged stage specification at resume is deterministically refused.
    3. Resume on a fresh host with a different `3-of-5` quorum subset (`node-3, node-4, node-5`), completing stages 2 & 3
       with ZERO replay of stages 0 & 1!
    4. Pass both `verifiers/audit.py` and `verifiers/audit.mjs` standalone zero-import audits!
    """
    state_dir = tmp_path / "quorum_state"
    counter_file = tmp_path / "stage_executions.jsonl"

    helper_script = tmp_path / "run_child_crash.py"
    helper_script.write_text(
        f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(WORKSPACE_ROOT / "python")!r})
sys.path.insert(0, {str(WORKSPACE_ROOT)!r})
from vl.canonical import Ed25519Keypair
from vl.authority import ContinuityStageSpec, Ed25519QuorumCluster, GenesisContinuityRunner

state_dir = Path({str(state_dir)!r})
counter_file = Path({str(counter_file)!r})

def record_and_apply(stage_name, fn, x):
    with counter_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"stage": stage_name, "in": x}}) + "\\n")
        fh.flush()
    return fn(x)

signers = {{f"node-{{i}}": Ed25519Keypair.from_seed(bytes([i * 17 + j for j in range(32)])) for i in range(1, 6)}}
quorum = Ed25519QuorumCluster("lineage.phase2.v1", signers)
runner = GenesisContinuityRunner(pipeline_id="pipe-73", initial_input=10, quorum=quorum, state_dir=state_dir)
stages = [
    ContinuityStageSpec("s0_mul3", "fp_ground_s0", lambda x: record_and_apply("s0", lambda v: v * 3, x)),
    ContinuityStageSpec("s1_add7", "fp_ground_s1", lambda x: record_and_apply("s1", lambda v: v + 7, x)),
    ContinuityStageSpec("s2_sq",   "fp_ground_s2", lambda x: record_and_apply("s2", lambda v: v * v, x)),
    ContinuityStageSpec("s3_sub5", "fp_ground_s3", lambda x: record_and_apply("s3", lambda v: v - 5, x)),
]
runner.run_stages(stages, crash_after_stage=1, participating_voters=("node-1", "node-2", "node-3"))
""",
        encoding="utf-8",
    )

    proc = subprocess.run([sys.executable, str(helper_script)], capture_output=True, text=True)
    assert proc.returncode == 73, f"Expected hard exit 73, got {proc.returncode}: {proc.stderr}"

    # Stages s0 and s1 ran once before crash
    lines_before = [json.loads(line) for line in counter_file.read_text(encoding="utf-8").splitlines()]
    assert [r["stage"] for r in lines_before] == ["s0", "s1"]

    # Fresh host quorum instance
    fresh_quorum = _make_5_node_quorum()
    fresh_runner = GenesisContinuityRunner(
        pipeline_id="pipe-73", initial_input=10, quorum=fresh_quorum, state_dir=state_dir
    )

    def _rec(name: str, fn, val: int) -> int:
        with counter_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"stage": name, "in": val}) + "\n")
        return fn(val)

    # Adversarial check: forged stage 1 target_ground_fingerprint MUST be rejected on resume!
    forged_stages = [
        ContinuityStageSpec("s0_mul3", "fp_ground_s0", lambda x: x * 3),
        ContinuityStageSpec("s1_add7", "FORGED_FP_S1", lambda x: x + 7),
        ContinuityStageSpec("s2_sq", "fp_ground_s2", lambda x: x * x),
    ]
    with pytest.raises(AuthorityRefusedError):
        fresh_runner.run_stages(forged_stages)

    # Legitimate resume on fresh host with overlapping quorum ("node-3", "node-4", "node-5")
    valid_stages = [
        ContinuityStageSpec("s0_mul3", "fp_ground_s0", lambda x: _rec("s0", lambda v: v * 3, x)),
        ContinuityStageSpec("s1_add7", "fp_ground_s1", lambda x: _rec("s1", lambda v: v + 7, x)),
        ContinuityStageSpec("s2_sq", "fp_ground_s2", lambda x: _rec("s2", lambda v: v * v, x)),
        ContinuityStageSpec("s3_sub5", "fp_ground_s3", lambda x: _rec("s3", lambda v: v - 5, x)),
    ]
    bundle = fresh_runner.run_stages(valid_stages, participating_voters=("node-3", "node-4", "node-5"))
    # (((10 * 3) + 7)^2) - 5 = 37^2 - 5 = 1369 - 5 = 1364
    assert bundle["final_value"] == 1364

    # Verify ZERO stage replay: s0 and s1 were NOT re-executed!
    lines_after = [json.loads(line) for line in counter_file.read_text(encoding="utf-8").splitlines()]
    assert [r["stage"] for r in lines_after] == ["s0", "s1", "s2", "s3"]

    # Standalone zero-import cross-language audit (`audit.py` + `audit.mjs`)
    bundle_path = tmp_path / "continuity_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    r_py = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(bundle_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(r_py.stdout)["stages_verified"] == 4

    if subprocess.run(["which" if os.name != "nt" else "where", "node"], capture_output=True).returncode == 0:
        r_node = subprocess.run(
            ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(bundle_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(r_node.stdout)["stages_verified"] == 4

    # Truncated continuity prefix (`receipts[:2]` vs 4 `expected_stages`) MUST be rejected by BOTH auditors!
    trunc_bundle = dict(bundle)
    trunc_bundle["receipts"] = bundle["receipts"][:2]
    trunc_path = tmp_path / "trunc_continuity.json"
    trunc_path.write_text(json.dumps(trunc_bundle), encoding="utf-8")
    assert subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(trunc_path)],
        capture_output=True,
    ).returncode != 0
    assert subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(trunc_path)],
        capture_output=True,
    ).returncode != 0


def test_m1_pages_m4_cas_and_quorum_equivocation_refusal() -> None:
    ps = PageSpace()
    dg = ps.put_page(b"immutable virtual layer page")
    assert ps.get_page(dg) == b"immutable virtual layer page"
    ps.corrupt_for_adversarial_test(dg, b"tampered!")
    with pytest.raises(AuthorityRefusedError):
        ps.get_page(dg)

    cas = CasQuantumRegister("state_0")
    ep1 = cas.cas_advance(expected_epoch=0, expected_state_digest="state_0", new_state_digest="state_1")
    assert ep1 == 1
    with pytest.raises(AuthorityRefusedError):
        cas.cas_advance(expected_epoch=0, expected_state_digest="state_0", new_state_digest="stale_write")

    q = _make_5_node_quorum()
    q.certify_slot(
        slot=1, term=1, proposer_id="node-1", operation_id="op1",
        predecessor_manifest_digest="0" * 64, state_manifest_digest="a" * 64,
        participating_voters=("node-1", "node-2", "node-3"),
    )
    # Equivocating vote on same (slot=1, term=1) with different state_manifest_digest MUST be refused!
    with pytest.raises(AuthorityRefusedError):
        q.certify_slot(
            slot=1, term=1, proposer_id="node-1", operation_id="op1_conflict",
            predecessor_manifest_digest="0" * 64, state_manifest_digest="b" * 64,
            participating_voters=("node-3", "node-4", "node-5"),
        )


def test_in_transit_pullback_1m_elements_and_flash_stream_monoid() -> None:
    """In-Transit Pullback Gate: `VirtualMemoryMovementView` achieves bit-exact parity over N = 10^6 elements
    using 32 descriptor bytes without materializing intermediate arrays."""
    rng = np.random.default_rng(2026)
    base = rng.integers(-1000, 1000, size=1_000_000, dtype=np.int64)

    # Compose: slice(100, 900_100, 3) -> reverse() -> slice(5, 250_000, 7)
    v = VirtualMemoryMovementView.wrap(base).slice_step(100, 900_100, 3).reverse().slice_step(5, 250_000, 7)
    naive = base[100:900_100:3][::-1][5:250_000:7]

    assert v.length == len(naive)
    assert v.descriptor_bytes == 32
    assert v.reduce_full_sum() == float(np.sum(naive, dtype=np.float64))
    sample_coords = [0, 17, 1024, v.length - 1]
    assert v.reduce_weighted_sum(sample_coords) == float(sum(int(naive[i]) for i in sample_coords))

    # OnlineFlashStreamState associative partition invariance
    scores = rng.standard_normal((8, 64))
    values = rng.standard_normal((64, 16))
    full_ref = OnlineFlashStreamState.from_scores_and_values(scores, values).normalize()

    s1 = OnlineFlashStreamState.from_scores_and_values(scores[:, :11], values[:11])
    s2 = OnlineFlashStreamState.from_scores_and_values(scores[:, 11:29], values[11:29])
    s3 = OnlineFlashStreamState.from_scores_and_values(scores[:, 29:47], values[29:47])
    s4 = OnlineFlashStreamState.from_scores_and_values(scores[:, 47:], values[47:])
    streamed = OnlineFlashStreamState.identity(8, 16).merge(s1).merge(s2).merge(s3).merge(s4).normalize()
    assert float(np.max(np.abs(streamed - full_ref))) <= 1e-12

    # Causal-masked block streaming where Block 1 is completely -inf for early queries (regression for -inf - (-inf) NaN!)
    causal_sc0 = np.array([[1.2, -0.3], [0.4, 0.9], [-np.inf, -np.inf]], dtype=np.float64)
    causal_sc1 = np.array([[-np.inf, -np.inf], [0.1, -0.5], [-np.inf, -np.inf]], dtype=np.float64)
    v_b0 = rng.standard_normal((2, 8))
    v_b1 = rng.standard_normal((2, 8))
    cs0 = OnlineFlashStreamState.from_scores_and_values(causal_sc0, v_b0)
    cs1 = OnlineFlashStreamState.from_scores_and_values(causal_sc1, v_b1)
    cs_merged = cs0.merge(cs1).normalize()
    assert np.isfinite(cs_merged).all()
    assert np.allclose(cs_merged[0], cs0.normalize()[0])
    assert np.allclose(cs_merged[2], np.zeros(8))


def test_queue_backend_rrns_delay_loop_and_fabric_negative_controls(tmp_path: Path) -> None:
    # 1. QueueBackend vs ReferenceMailBackend bit-exact equivalence (computing sum 1..10 = 55)
    prog = [
        MailInstruction("LOAD_IMM", dst="acc", a=0),
        MailInstruction("LOAD_IMM", dst="i", a=1),
        MailInstruction("LOAD_IMM", dst="one", a=1),
        MailInstruction("LOAD_IMM", dst="limit", a=11),
        MailInstruction("ADD", dst="acc", a="acc", b="i"),      # pc=4
        MailInstruction("ADD", dst="i", a="i", b="one"),        # pc=5
        MailInstruction("CMP_EQ", dst="done", a="i", b="limit"),
        MailInstruction("LOAD_IMM", dst=" mask", a=1),
        MailInstruction("XOR", dst="cont", a="done", b=" mask"),
        MailInstruction("JMP_IF", a="cont", b=4),
        MailInstruction("HALT"),
    ]
    ref_out = ReferenceMailBackend().run(prog)
    q_out = QueueBackend().run(prog)
    assert q_out == ref_out
    assert q_out["acc"] == 55

    # 2. RRNS DelayLoopEngine: 4-of-6 recovery + < k refusal
    dle = DelayLoopEngine(k_required=4)
    secret_val = 123_456_789
    dle.write_memory(secret_val)
    assert dle.read_and_scrub(drop_indices={1, 4}) == secret_val  # 4 surviving >= 4
    with pytest.raises(TransitSubstrateError):
        dle.read_and_scrub(drop_indices={0, 2, 5})  # 3 surviving < 4 refused!
    cal = dle.calibrate_sensor_slot_ms([2.0, 2.5, 1.5, 2.0])
    assert cal["slot_width_ms"] >= 1.0
    assert dle.in_transit_process("xor", 0xFF00, 0x0FF0) == 0xF0F0

    # 3. Bounded <= 4 KiB intent summary + forged bulk payload rejection
    big_payload = b"VL-BULK-" * 4096  # 32 KiB
    proj = project_bounded_intent("intent-32k", big_payload)
    assert len(proj.control_wire_bytes) <= 4096
    assert proj.verify_bulk_payload(big_payload) is True
    with pytest.raises(FabricTransportError):
        proj.verify_bulk_payload(big_payload[:-1] + b"X")

    # 4. ReliableChannel packet-loss & reorder survival
    chan = ReliableChannel(max_retries=5)
    delivered = chan.transmit_over_lossy_link(
        99,
        b"reliable-virtual-layer-stream-" * 60,
        lambda frame, attempt: None if attempt < 2 else frame,
    )
    assert delivered == b"reliable-virtual-layer-stream-" * 60

    # 5. TerminalDataflowFabric (zero NameError on address.workload)
    fab = TerminalDataflowFabric()
    fab.register_host("host-alpha", lambda wl, inp: inp * int(wl.params["scale"]))
    fab.register_host("host-beta", lambda wl, inp: inp + int(wl.params["bias"]))
    a1 = fab.issue_address("host-alpha", WorkloadDescriptor("wl-1", "scale", {"scale": 6}))
    a2 = fab.issue_address("host-beta", WorkloadDescriptor("wl-2", "bias", {"bias": 11}))
    r1 = fab.dispatch(a1, 7)
    r2 = fab.dispatch(a2, r1["result"])
    assert r2["result"] == 53
    assert r2["workload_id"] == "wl-2"

    # 6. mTLS loopback exchange (when openssl CLI is installed)
    if openssl_available():
        certs = generate_ephemeral_mtls_certs(tmp_path / "certs")
        resp = mtls_roundtrip_exchange(certs, {"ping": 42}, lambda req: {"pong": req["ping"] + 1})
        assert resp == {"pong": 43}


def test_connected_udp_projection_and_linux_kernel_substrates() -> None:
    # PATH-GROUND-002 connected UDP socket isolation works cross-platform (Windows + Linux)!
    # Underlying stream: x_{t+1} = (3 * x_t + 5) mod 101; Sender A sends even indices t = 2k ->
    # y_{k+1} = (9 * y_k + 20) mod 101!
    law = observe_connected_udp_decimation(a=3, c=5, modulus=101, x0=7, total_packets=24)
    assert law.status is EpistemicStatus.CERTIFIED_GROUND
    assert law.family == "lcg"
    assert law.params["a"] == 9
    assert law.params["c"] == 20

    # PATH-GROUND-004 carrier vs transform admissibility negative control
    ok_carrier = verify_ttl_stage_role(sent_ttl=64, observed_ttl=64, claimed_role="carrier")
    assert ok_carrier.delta_ttl == 0
    ok_router = verify_ttl_stage_role(sent_ttl=64, observed_ttl=63, claimed_role="transform", expected_hops=1)
    assert ok_router.delta_ttl == -1
    with pytest.raises(LinuxNetRefusedError):
        # L2 bridge (delta_ttl = 0) claiming L3 transform MUST be deterministically rejected!
        verify_ttl_stage_role(sent_ttl=64, observed_ttl=64, claimed_role="transform", expected_hops=1)

    caps = probe_linux_net_capabilities()
    if sys.platform == "linux":
        assert caps["cbpf_reuseport"] is True
        assert caps["ip_recvttl"] is True
        assert observe_loopback_ip_ttl(55) == 55
        adder_table = synthesize_full_adder_from_kernel_nand()
        assert adder_table == (0, 1, 1, 2, 1, 2, 2, 3)
        assert kernel_byte_add(173, 219, adder_table) == 392
        if caps["tc_netem_kernel"]:
            netem_res = run_netns_tc_netem_udp_probe(b"VL-NETEM-PROBE", delay_ms=3)
            assert bytes.fromhex(netem_res["delivered_hex"]) == b"VL-NETEM-PROBE"
            assert netem_res["elapsed_ms"] >= 1.5
    else:
        assert caps["fault_injector_mode"] == "userspace-deterministic"

    # Hypervisor admission test
    hv = ReceiverHypervisor(
        cost_ceiling=NavigationCostVector(10.0, 1000.0, 4096.0, 100.0, 50.0, 0.5),
        admitted_ground_fingerprints={law.fingerprint},
    )
    verdict = hv.require_allow(
        proposal_id="p-udp",
        ground_fingerprint=law.fingerprint,
        epistemic_status=law.status,
        cost=NavigationCostVector(0.5, 12.0, 192.0, 6.0, 12.0, 0.0),
    )
    assert verdict.decision == "ALLOW"
