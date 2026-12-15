"""Comprehensive Verification Suite for IC-2, MT-2, MT-3, MT-4, and Self-Hosting
VL Coding-Agent Swarm (strictly zero-float, real multi-substrate execution).
"""

from __future__ import annotations

import pytest

from adapters.ecosystem_bridge.coding_agent_swarm import (
    CANONICAL_CODING_STAGES,
    VLCodingAgentSwarm,
    WORKSPACE_ROOT,
)
from adapters.ecosystem_bridge.edge_swarm import (
    EdgeSwarmError,
    WAL64_RECORD_BYTES,
    encode_wal64_cow_delta,
    run_edge_swarm_simulation,
    verify_wal64_cow_delta,
)
from adapters.ecosystem_bridge.navigable_mt4_bridge import (
    NAVIGABLE_ROOT,
    run_carleman_koopman_navigation,
    run_navigable_affine_external_check,
)
from adapters.ecosystem_bridge.substrate_parity import (
    SubstrateParityError,
    _scan_wasm_zero_float_and_imports,
    audit_c11_source_zero_float,
    pack_vdnat_into_gtns,
    run_embedded_vdnat_in_gtns_parity,
    run_six_substrate_parity_bundle,
    strict_binary_zero_float_audit,
    unpack_and_verify_gtns,
)
from vl.canonical import validate_canonical_metadata_v1


# ============================================================================
# IC-2: Strict Binary Zero-Float Audit & 6-Substrate Equivalence Bundle
# ============================================================================


def test_ic2_strict_binary_zero_float_audit_and_six_substrate_parity() -> None:
    bundle = run_six_substrate_parity_bundle()
    validate_canonical_metadata_v1(bundle)

    assert bundle["all_six_identical"] is True
    assert bundle["vector_count"] == 20
    assert bundle["seal_schema_id"] == 1
    assert bundle["seal_tag"] == "istar8_2i_u64"
    assert set(bundle["substrate_digests"].keys()) == {
        "python",
        "c11",
        "rust",
        "wasm",
        "verilog",
        "wgsl",
    }

    ba = bundle["binary_audit"]
    assert ba["fp_compute_count"] == 0
    assert ba["all_zero_float"] is True
    assert ba["c11_elf"]["objdump_fp_instruction_count"] == 0
    assert ba["c11_elf"]["links_libm"] is False
    assert ba["wasm"]["import_count"] == 0
    assert ba["wasm"]["float_value_type_hits"] == 0
    assert ba["wasm"]["float_opcode_hits"] == 0
    assert ba["wasm"]["instructions_scanned"] > 0
    assert ba["wgsl"]["float_token_hits"] == 0
    assert ba["verilog"]["float_token_hits"] == 0

    assert bundle["dual_audit"]["dual_auditor_parity"] is True


def test_ic2_negative_binary_auditor_catches_float_c11_and_float_wasm(tmp_path) -> None:
    # 1. Float-contaminated C11 binary must be caught by objdump audit
    bad_c = tmp_path / "float_contaminated.c"
    bad_c.write_text(
        "#include <stdio.h>\n"
        "volatile double g = 1.25;\n"
        "int main(void) { double y = g * 3.5 + 0.25; printf(\"%d\\n\", (int)y); return 0; }\n",
        encoding="utf-8",
    )
    c11_res = audit_c11_source_zero_float(bad_c, disable_hw_fp=False)
    assert c11_res["objdump_fp_instruction_count"] > 0
    assert c11_res["zero_float_ok"] is False

    # 2. WASM module with (param i32) (result i32) and zero float locals/signatures,
    #    but using `f64.const 1.5; drop` on the operand stack must be caught!
    #    Type: 1 func (i32)->(i32); Func: [0]; Code: 0 locals, f64.const 0, drop, local.get 0, end
    wasm_bytes = bytes([
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,  # magic + v1
        0x01, 0x06, 0x01, 0x60, 0x01, 0x7F, 0x01, 0x7F,  # type section: (i32)->(i32)
        0x03, 0x02, 0x01, 0x00,                          # function section: func 0 -> type 0
        0x0A, 0x10, 0x01, 0x0E, 0x00,                    # code section: 1 body, 14B, 0 locals
        0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF8, 0x3F,  # f64.const 1.5
        0x1A,                                            # drop
        0x20, 0x00,                                      # local.get 0
        0x0B,                                            # end
    ])
    bad_wasm = tmp_path / "float_opcode.wasm"
    bad_wasm.write_bytes(wasm_bytes)
    wasm_res = _scan_wasm_zero_float_and_imports(bad_wasm)
    assert wasm_res["float_value_type_hits"] == 0
    assert wasm_res["float_opcode_hits"] >= 1
    assert wasm_res["zero_float_ok"] is False


# ============================================================================
# MT-2: Embedded `.vdnat`-inside-`.gtns` Cross-Substrate Parity
# ============================================================================


def test_mt2_embedded_vdnat_in_gtns_four_substrate_parity_and_tamper_refusal() -> None:
    report = run_embedded_vdnat_in_gtns_parity()
    validate_canonical_metadata_v1(report)

    assert report["tamper_refused"] is True
    assert report["all_four_identical"] is True
    assert set(report["results"].keys()) == {"python", "c11", "rust", "wasm"}

    expected = {"status": "OK", "sp": 1, "stack_top": 221379}
    for sub, res in report["results"].items():
        assert res == expected, f"Mismatch on {sub}: {res}"

    assert report["gtns_dual_audit"]["dual_auditor_parity"] is True
    assert report["vdnat_dual_audit"]["dual_auditor_parity"] is True

    # Edge cases: truncated container and bad magic fail closed
    with pytest.raises(SubstrateParityError, match="GTNS_TRUNCATED"):
        unpack_and_verify_gtns(b"GTNS")
    valid = pack_vdnat_into_gtns("AAAA")
    bad_magic = b"XXXX" + valid[4:]
    with pytest.raises(SubstrateParityError, match="GTNS_BAD_MAGIC_OR_VERSION"):
        unpack_and_verify_gtns(bad_magic)


# ============================================================================
# MT-3: Multi-Node Autonomous Edge Swarm (R-CPU + WAL64 + Sheaf H^1)
# ============================================================================


def test_mt3_wal64_168b_cow_delta_and_tamper_refusal() -> None:
    rec = encode_wal64_cow_delta(
        node_id=7,
        epoch=42,
        delta_q16=(1, -2, 3, -4, 5, -6, 7, -8),
        prev_wal_digest=b"\x11" * 32,
        state_digest=b"\x22" * 32,
    )
    assert len(rec) == WAL64_RECORD_BYTES == 168
    parsed = verify_wal64_cow_delta(rec)
    assert parsed["node_id"] == 7
    assert parsed["epoch"] == 42
    assert parsed["delta_q16"] == [1, -2, 3, -4, 5, -6, 7, -8]

    tampered = bytearray(rec)
    tampered[24] ^= 0x80
    with pytest.raises(EdgeSwarmError, match="WAL64_RECORD_DIGEST_MISMATCH"):
        verify_wal64_cow_delta(bytes(tampered))

    # Tampering trailing 20 reserved bytes must also fail closed
    tampered_res = bytearray(rec)
    tampered_res[-1] ^= 0x01
    with pytest.raises(EdgeSwarmError, match="WAL64_NONZERO_RESERVED_BYTES"):
        verify_wal64_cow_delta(bytes(tampered_res))


def test_mt3_edge_swarm_poisoned_peer_h1_rejection_and_rcpu_refusal() -> None:
    report = run_edge_swarm_simulation(
        num_honest_nodes=4,
        poisoned_peers={"byzantine-peer-01": (999999, -123456, 0, 0, 0, 0, 0, 0)},
        noisy_rf_peers={"edge-node-03"},
        epoch=3,
    )
    validate_canonical_metadata_v1(report)

    assert report["wal64_record_bytes"] == 168
    assert report["kb_budget_ok"] is True
    assert report["max_peer_capsule_wire_bytes"] < 4096
    assert report["rf_refused"] == [{"peer_id": "edge-node-03", "gate_status": "CONFLICT"}]
    assert report["initial_h1_nonzero"] is True
    assert report["quarantined_peers"] == ["byzantine-peer-01"]
    assert report["post_quarantine_h1_nonzero"] is False
    assert report["honest_state_preserved"] is True
    assert report["dual_audit"]["dual_auditor_parity"] is True


def test_mt3_edge_swarm_all_honest_clean_convergence() -> None:
    report = run_edge_swarm_simulation(num_honest_nodes=4, epoch=4)
    validate_canonical_metadata_v1(report)
    assert report["initial_h1_nonzero"] is False
    assert report["quarantined_peers"] == []
    assert report["rf_refused"] == []
    assert report["honest_state_preserved"] is True


def test_mt3_edge_swarm_byzantine_50_50_tie_refuses_fail_closed() -> None:
    # 3 honest peers with 1 dropped by RF noise => 2 honest vs 2 identical poisoned => 50/50 tie
    bad_delta = (999999, -123456, 0, 0, 0, 0, 0, 0)
    with pytest.raises(EdgeSwarmError, match="No strict honest majority"):
        run_edge_swarm_simulation(
            num_honest_nodes=3,
            noisy_rf_peers={"edge-node-02"},
            poisoned_peers={"byz-01": bad_delta, "byz-02": bad_delta},
            epoch=5,
        )


# ============================================================================
# MT-4: Navigable-Compute Independent External Checker & Carleman-Koopman
# ============================================================================


def test_mt4_navigable_affine_independent_external_checker() -> None:
    report = run_navigable_affine_external_check(cycles=10_000)
    validate_canonical_metadata_v1(report)
    assert report["lane"] == "exact-gf2-affine"
    assert report["independent_checker"] is True
    assert report["tamper_rejected"] is True

    # Verify LaneRequest forwarding AND wide state (size=20 > 16 bytes)
    import sys

    if str(NAVIGABLE_ROOT) not in sys.path:
        sys.path.insert(0, str(NAVIGABLE_ROOT))
    from navigable_compute.architect import Intention, LaneRequest, realize
    from navigable_compute.machine import Instruction, Program
    from navigable_compute.observability import ObservationAt

    wide_prog = Program(
        size=20,
        instructions=(
            Instruction("xor", 0, 19),
            Instruction("xor_const", 19, 0xA5),
            Instruction("rotl", 18, 3),
        ),
    )
    wide_obs = (ObservationAt(cycle=25, address=19, mask=0xFF, value=0x3C),)
    wide_intent = Intention(size=20, observations=wide_obs, program=wide_prog)
    lane_res = realize(
        LaneRequest(lane="exact-gf2-affine", params={"intention": wide_intent}),
        external_checker=True,
    )
    assert lane_res.independent_checker is True


def test_mt4_carleman_koopman_logarithmic_jump_and_zonotope_fallback() -> None:
    # 1. Weakly nonlinear contractive regime -> O(log N) certified jump
    jump = run_carleman_koopman_navigation(
        x0_q16=16384,   # 0.25
        a_q16=32768,    # 0.50
        mu_q16=4096,    # 0.0625
        steps=256,
        degree=4,
        tolerance_ppm=100,
    )
    validate_canonical_metadata_v1(jump)
    assert jump["mode"] == "CARLEMAN_KOOPMAN_JUMP"
    assert jump["logarithmic_jump"] is True
    assert jump["nav_ops"] <= 16  # O(log 256) << 256
    assert jump["zonotope_sound"] is True
    assert jump["actual_err_ppm"] <= jump["eps_zono_ppm"] <= 100
    assert jump["independent_checker"] is True
    assert jump["dual_audit"]["dual_auditor_parity"] is True

    # 2. Tight tolerance in contractive regime -> automatic certified fallback
    tight = run_carleman_koopman_navigation(
        x0_q16=16384,
        a_q16=32768,
        mu_q16=4096,
        steps=256,
        degree=2,
        tolerance_ppm=1,  # tighter than degree-2 zonotope bound
    )
    assert tight["mode"] == "EXACT_STEP_FALLBACK"
    assert tight["actual_err_ppm"] == 0
    assert tight["independent_checker"] is True

    # 2b. High-mu, small-R contractive regime (regression for upper-triangular zonotope soundness)
    high_mu = run_carleman_koopman_navigation(
        x0_q16=1024,    # 1/64
        a_q16=32768,    # 0.50
        mu_q16=786432,  # 12.0 (|a| + |mu|*R = 0.6875 < 1)
        steps=2,
        degree=2,
        tolerance_ppm=100_000,
    )
    validate_canonical_metadata_v1(high_mu)
    assert high_mu["mode"] == "CARLEMAN_KOOPMAN_JUMP"
    assert high_mu["zonotope_sound"] is True
    assert high_mu["actual_err_ppm"] <= high_mu["eps_zono_ppm"]

    # 3. Non-contractive high-nonlinearity regime -> automatic certified fallback
    fb = run_carleman_koopman_navigation(
        x0_q16=49152,   # 0.75
        a_q16=52428,    # ~0.80
        mu_q16=32768,   # 0.50
        steps=16,
        degree=4,
        tolerance_ppm=100,
    )
    validate_canonical_metadata_v1(fb)
    assert fb["mode"] == "EXACT_STEP_FALLBACK"
    assert fb["is_contractive"] is False
    assert fb["actual_err_ppm"] == 0
    assert fb["independent_checker"] is True
    assert fb["dual_audit"]["dual_auditor_parity"] is True


# ============================================================================
# Self-Hosting VL Coding-Agent Swarm (I*^8 Sandbox + Sheaf H^1 Review)
# ============================================================================


def test_self_hosting_coding_agent_swarm_sandbox_and_h1_consensus() -> None:
    swarm = VLCodingAgentSwarm()
    bridge_dir = WORKSPACE_ROOT / "adapters" / "ecosystem_bridge"
    targets = [
        bridge_dir / "substrate_parity.py",
        bridge_dir / "edge_swarm.py",
        bridge_dir / "navigable_mt4_bridge.py",
        bridge_dir / "coding_agent_swarm.py",
        NAVIGABLE_ROOT / "navigable_compute" / "affine_external_verify.py",
    ]

    # 1. Out-of-order tool chain must fail closed with TRAP_ISTAR_ORDER_VIOLATION
    swapped = (
        CANONICAL_CODING_STAGES[1],
        CANONICAL_CODING_STAGES[0],
        *CANONICAL_CODING_STAGES[2:],
    )
    bad_order = swarm.run_coding_review(
        target_files=targets,
        capability_id="vl.coding.test",
        nonce=1,
        epoch=1,
        observed_stages=swapped,
        run_pytest=False,
    )
    assert bad_order["status"] == "REFUSED_SANDBOX_TRAP"
    assert bad_order["trap"] == "TRAP_ISTAR_ORDER_VIOLATION"

    # 2. Valid order + honest agents -> COMMITTED + dual-audited KeyStateCapsule
    ok_res = swarm.run_coding_review(
        target_files=targets,
        capability_id="vl.coding.test",
        nonce=2,
        epoch=1,
        run_pytest=False,
    )
    validate_canonical_metadata_v1(ok_res)
    assert ok_res["status"] == "COMMITTED"
    assert ok_res["h1_nonzero"] is False
    assert ok_res["dissenting_agents"] == []
    assert ok_res["dual_audit"]["dual_auditor_parity"] is True
    assert ok_res["agent_details"]["agent-ast-zerof"]["files_audited"] == 5

    # 3. Replay of consumed (capability_id, nonce=2, epoch=1) -> TRAP_CAPABILITY_REPLAY
    replay = swarm.run_coding_review(
        target_files=targets,
        capability_id="vl.coding.test",
        nonce=2,
        epoch=1,
        run_pytest=False,
    )
    assert replay["status"] == "REFUSED_SANDBOX_TRAP"
    assert replay["trap"] == "TRAP_CAPABILITY_REPLAY"

    # 4. Injected dissenting agent -> REFUSED_H1_DISSENT isolating exact dissenter
    dissent = swarm.run_coding_review(
        target_files=targets,
        capability_id="vl.coding.test",
        nonce=3,
        epoch=1,
        run_pytest=False,
        inject_dissenting_agent=True,
    )
    assert dissent["status"] == "REFUSED_H1_DISSENT"
    assert dissent["h1_nonzero"] is True
    assert dissent["dissenting_agents"] == ["agent-injected-dissenter"]


def test_self_hosting_coding_agent_swarm_patch_sandbox_and_syntax_warning_refusal(tmp_path) -> None:
    swarm = VLCodingAgentSwarm()
    target = tmp_path / "sample_module.py"
    original = "def add(a: int, b: int) -> int:\n    return a + b\n"
    target.write_text(original, encoding="utf-8")

    # 1. Patch introducing a SyntaxWarning must fail closed with REFUSED_H1_DISSENT
    bad_patch = 'def add(a: int, b: int) -> int:\n    _ = "\\d+"\n    return a + b\n'
    refused = swarm.propose_and_verify_patch(
        target_file=target,
        proposed_source=bad_patch,
        capability_id="vl.coding.patch.test",
        nonce=1,
        epoch=1,
        apply_if_committed=True,
    )
    assert refused["status"] == "REFUSED_H1_DISSENT"
    assert refused["applied"] is False
    assert refused["dissenting_agents"] == ["agent-ast-zerof"]
    assert target.read_text(encoding="utf-8") == original

    # 2. Clean patch passes all agents, seals dual-audited capsule, and commits cleanly
    good_patch = "def add(a: int, b: int) -> int:\n    return int(a + b)\n"
    committed = swarm.propose_and_verify_patch(
        target_file=target,
        proposed_source=good_patch,
        capability_id="vl.coding.patch.test",
        nonce=2,
        epoch=1,
        apply_if_committed=True,
    )
    assert committed["status"] == "COMMITTED"
    assert committed["applied"] is True
    assert committed["dual_audit"]["dual_auditor_parity"] is True
    assert target.read_text(encoding="utf-8") == good_patch
