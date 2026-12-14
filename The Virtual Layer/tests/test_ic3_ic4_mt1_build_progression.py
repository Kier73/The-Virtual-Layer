"""Build Progression Verification Suite — IC-3, IC-4, and MT-1 Gates.

Verifies:
  - IC-3 (Honest Refusal): H^1 quarantine isolates dissenting observers/shards and emits a
    minimal disambiguation observation request (strictly zero-float).
  - IC-4 (Cryptographically Policed Agent Sandboxes): IStarCausalSandboxGuard enforces
    non-Abelian 2I stage order (g_A * g_B != g_B * g_A) and monotonic capability anti-replay.
  - MT-1 (Composable Zero-Forgetting Skill Cartridges): .gtnd mount, H^1==0 composition,
    conflict refusal, and clean revocation preserving base .gtn digest bit-for-bit.
"""

from __future__ import annotations

import sys

import pytest

from adapters.ecosystem_bridge.capstone_pipeline import (
    ECOSYSTEM_ROOT,
    IStarCausalSandboxGuard,
    diagnose_h1_obstruction,
    run_capstone_pipeline,
)
from vl.canonical import validate_canonical_metadata_v1


def test_ic3_h1_quarantine_isolates_dissenting_observers_and_minimal_probe() -> None:
    res = run_capstone_pipeline(inject_h1_contradiction=True)
    assert res.status == "QUARANTINED_H1_OBSTRUCTION"
    assert res.k3_status == "unknown"
    assert res.conflict_h1 is True

    # Zero-float metadata contract must hold on quarantine receipt
    validate_canonical_metadata_v1(res.receipt)

    # Exact dissenting observers isolated (edge u=1 <-> v=2 => vlo-observer <-> gtn-compiler)
    assert res.receipt["dissenting_observers"] == ["gtn-compiler", "vlo-observer"]
    assert len(res.receipt["conflicting_edges"]) == 1
    edge = res.receipt["conflicting_edges"][0]
    assert edge["discrepancy_ppm"] == 450_000
    assert edge["gauge_diff_mod8"] == 3

    # Structured minimal disambiguation observation request emitted
    req = res.receipt["minimal_disambiguation_request"]
    assert req["action"] == "REPROBE_DISAGREEING_OBSERVERS"
    assert req["observers"] == ["gtn-compiler", "vlo-observer"]
    probe = req["probe"]
    assert probe["required_max_discrepancy_ppm"] == 0
    assert probe["expected_etag"] == '"sha256-vl-capstone-v1"'
    assert probe["byte_end"] >= probe["byte_start"]
    assert probe["tensor_name"] in (
        "model.norm.weight",
        "model.layers.0.mlp.gate_proj.weight",
    )


def test_ic4_istar_causal_sandbox_guard_non_abelian_order_and_anti_replay() -> None:
    guard = IStarCausalSandboxGuard()

    canonical_order = (
        "stage1.filevisor.http206_etag",
        "stage2.vlo.sheaf_h1",
        "stage3.gtn.triple_seal",
        "stage4.vl.cognitive_substrate",
        "stage5.istar.holonomy_commit",
    )
    swapped_order = (
        "stage1.filevisor.http206_etag",
        "stage3.gtn.triple_seal",
        "stage2.vlo.sheaf_h1",
        "stage4.vl.cognitive_substrate",
        "stage5.istar.holonomy_commit",
    )

    # Prove non-Abelian order sensitivity directly in 2I: swapping two stages changes holonomy
    h_canon = guard.fold_stage_order(canonical_order)
    h_swap = guard.fold_stage_order(swapped_order)
    assert h_canon != h_swap

    # 1. Canonical stage order with fresh capability nonce commits cleanly
    ok = run_capstone_pipeline(
        sandbox_guard=guard,
        capability_id="agent.cap.alpha",
        capability_nonce=101,
        capability_epoch=1,
        observed_stage_order=canonical_order,
    )
    assert ok.status == "COMMITTED"
    assert ok.receipt["istar"]["sandbox_audit"]["allowed"] is True
    assert ok.receipt["istar"]["sandbox_audit"]["observed_holonomy_2i"] == h_canon
    validate_canonical_metadata_v1(ok.receipt)

    # 2. Replaying the exact same capability nonce fails closed before commit
    replay = run_capstone_pipeline(
        sandbox_guard=guard,
        capability_id="agent.cap.alpha",
        capability_nonce=101,
        capability_epoch=1,
        observed_stage_order=canonical_order,
    )
    assert replay.status == "TRAP_CAPABILITY_REPLAY"
    assert replay.k3_status == "unknown"
    assert replay.conflict_h1 is True
    validate_canonical_metadata_v1(replay.receipt)

    # 3. Epoch regression with a new nonce also fails closed
    regress = run_capstone_pipeline(
        sandbox_guard=guard,
        capability_id="agent.cap.alpha",
        capability_nonce=102,
        capability_epoch=0,
        observed_stage_order=canonical_order,
    )
    assert regress.status == "TRAP_CAPABILITY_REPLAY"

    # 4. Out-of-order tool chain fails closed via non-Abelian 2I holonomy mismatch
    oob = run_capstone_pipeline(
        sandbox_guard=guard,
        capability_id="agent.cap.alpha",
        capability_nonce=103,
        capability_epoch=2,
        observed_stage_order=swapped_order,
    )
    assert oob.status == "TRAP_ISTAR_ORDER_VIOLATION"
    assert oob.k3_status == "unknown"
    assert oob.conflict_h1 is True
    assert oob.receipt["sandbox_audit"]["observed_holonomy_2i"] == h_swap
    assert oob.receipt["sandbox_audit"]["expected_holonomy_2i"] == h_canon
    validate_canonical_metadata_v1(oob.receipt)

    # 5. Reject bool/negative nonces
    with pytest.raises(ValueError):
        guard.verify_and_consume(
            capability_id="agent.cap.beta",
            nonce=True,  # type: ignore[arg-type]
            epoch=1,
            observed_stages=canonical_order,
            expected_stages=canonical_order,
        )


def test_mt1_cross_repo_skill_cartridge_receipt_zero_float_canonical() -> None:
    savce_ver = ECOSYSTEM_ROOT / "SAVCE" / "verifiers"
    if str(savce_ver) not in sys.path:
        sys.path.insert(0, str(savce_ver))
    from gtnd_polyploid_gate2a import GTNDPolyploidGate2A, Q16_ONE

    base = [Q16_ONE] * 8
    engine = GTNDPolyploidGate2A(base)
    r_tax = engine.admit_task_overlay("tax_code", [Q16_ONE + 4096 if i < 4 else Q16_ONE for i in range(8)])
    r_med = engine.admit_task_overlay("medical", [Q16_ONE - 4096 if i >= 4 else Q16_ONE for i in range(8)])
    comp = engine.compose_overlays(["tax_code", "medical"])
    rev = engine.revoke_task_overlay("medical")

    # All emitted metadata bundles must pass The Virtual Layer's canonical zero-float validator
    validate_canonical_metadata_v1(r_tax)
    validate_canonical_metadata_v1(r_med)
    validate_canonical_metadata_v1({k: (list(v) if isinstance(v, tuple) else v) for k, v in comp.items()})
    validate_canonical_metadata_v1(rev)
    assert comp["composed"] is True
    assert rev["revoked"] is True
    assert rev["base_intact"] is True


def test_ic3_pure_gauge_obstruction_still_isolates_dissenting_observers() -> None:
    """Regression: disc == 0 with gauge_diff_mod8 != 0 must NOT return empty dissenting_observers."""

    class _GaugeEdge:
        def __init__(self, u: int, v: int, disc: int, gauge: int) -> None:
            self.u = u
            self.v = v
            self.discrepancy_ppm = disc
            self.gauge_diff_mod8 = gauge

    diag = diagnose_h1_obstruction(
        edges=[_GaugeEdge(1, 2, 0, 3)],
        observer_names=("filevisor-observer", "vlo-observer", "gtn-compiler"),
        sampled_tensors=[],
        etag='"sha256-gauge-test"',
    )
    assert len(diag["conflicting_edges"]) == 1
    assert diag["dissenting_observers"] == ["gtn-compiler", "vlo-observer"]
    assert diag["minimal_disambiguation_request"]["observers"] == ["gtn-compiler", "vlo-observer"]
    validate_canonical_metadata_v1(diag)


def test_ic4_word64_blocks_single_stage_forgery_central_elem_and_state_dir_mutation(tmp_path) -> None:
    """Regression: 64-bit (I*)^8 guard excludes center Z(2I)={0,1}, blocks 1-stage forgery,
    and fails closed BEFORE mutating persistent state_dir."""
    guard = IStarCausalSandboxGuard()
    canonical = (
        "stage1.filevisor.http206_etag",
        "stage2.vlo.sheaf_h1",
        "stage3.gtn.triple_seal",
        "stage4.vl.cognitive_substrate",
        "stage5.istar.holonomy_commit",
    )

    # 1. No stage generator on any lane may ever return central elements 0 (+1) or 1 (-1)
    for i in range(256):
        for lane in range(8):
            g = guard.stage_generator(f"probe_stage_{i}", lane=lane)
            assert 2 <= g <= 119

    # 2. Even if an attacker finds a 1-stage label colliding on lane 0, 64-bit (I*)^8 + length check rejects it
    lane0_target = guard.fold_stage_order(canonical)
    collided = None
    for i in range(1000):
        lbl = f"evil_single_stage_{i}"
        if guard.fold_stage_order([lbl]) == lane0_target:
            collided = lbl
            break
    assert collided is not None
    res_forge = guard.verify_and_consume(
        capability_id="cap.forgery",
        nonce=1,
        epoch=1,
        observed_stages=[collided],
        expected_stages=canonical,
    )
    assert res_forge["allowed"] is False
    assert res_forge["status"] == "TRAP_ISTAR_ORDER_VIOLATION"

    # 3. Pre-commit enforcement: replayed capability MUST NOT mutate state_dir
    guard.verify_and_consume(
        capability_id="cap.persist",
        nonce=7,
        epoch=1,
        observed_stages=canonical,
        expected_stages=canonical,
    )
    replay_dir = tmp_path / "replay_state"
    replay_dir.mkdir()
    res_replay = run_capstone_pipeline(
        state_dir=replay_dir,
        sandbox_guard=guard,
        capability_id="cap.persist",
        capability_nonce=7,
        capability_epoch=1,
        observed_stage_order=canonical,
    )
    assert res_replay.status == "TRAP_CAPABILITY_REPLAY"
    assert list(replay_dir.rglob("*")) == []
