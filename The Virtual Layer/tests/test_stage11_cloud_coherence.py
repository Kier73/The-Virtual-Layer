"""Stage 11 Pillar 2 tests — Cross-Cloud Sheaf Coherence Auditor & Gen-25 Reconciliation Engine."""

from __future__ import annotations

import copy
from fractions import Fraction

import pytest

from vl.cloud_coherence import (
    CloudCoherenceError,
    EXPECTED_REGISTRY_TABS,
    SurfaceState,
    WORKSPACE_COHERENCE_SCHEMA,
    WorkspaceSnapshot,
    _run_readonly_cli,
    _validate_a1_range,
    _validate_drive_id,
    audit_workspace_coherence,
    render_coalesce_plan_markdown,
    verify_workspace_coherence_receipt,
)


def _coherent_snapshot(gen: int = 25, digest: str = "a" * 64) -> WorkspaceSnapshot:
    return WorkspaceSnapshot(
        surfaces=(
            SurfaceState("sheets:Lineage_HighWater", "sheets", gen, 80, digest, "SEALED"),
            SurfaceState("sheets:Clock_Domains", "sheets", gen, 80, "", "COHERENT"),
            SurfaceState("sheets:Mailbox_Queue", "sheets", gen, 80, "", "ALIGNED"),
            SurfaceState("sheets:Integrity_ALU", "sheets", gen, 80, "", "ALL_INVARIANTS_GREEN"),
            SurfaceState("sheets:Peer_Blackboard", "sheets", gen, 80, digest, "OBSERVED"),
            SurfaceState("sheets:DAG_Frontier", "sheets", gen, 80, "", "OBSERVED"),
            SurfaceState("drive:BOOT_HEAD", "drive", gen, 80, digest, "SEALED"),
            SurfaceState("drive:manifest_head", "drive", gen, 80, "", "ALIGNED"),
            SurfaceState("drive:mailboxes_unsealed", "drive", gen, 80, "", "CLEAN"),
            SurfaceState("local:vl_e_git", "local_git", gen, 0, "b" * 40, "ANCHORED"),
        ),
        registry_tabs=EXPECTED_REGISTRY_TABS,
        unsealed_proposals=(),
        local_git_heads={"VL-E": "b" * 40},
        integrity_alu_verdict="ALL_INVARIANTS_GREEN",
        stale_clock_actor_count=0,
        source_mode="offline_fixture",
    )


def _split_brain_snapshot() -> WorkspaceSnapshot:
    return WorkspaceSnapshot(
        surfaces=(
            SurfaceState("sheets:Lineage_HighWater", "sheets", 20, 43, "7" * 64, "SEALED"),
            SurfaceState("sheets:Clock_Domains", "sheets", 20, 43, "", "STALE_ACTOR_ROWS"),
            SurfaceState("sheets:Mailbox_Queue", "sheets", 17, 37, "", "LAGGING"),
            SurfaceState("sheets:Integrity_ALU", "sheets", 20, 0, "", "ALL_INVARIANTS_GREEN"),
            SurfaceState("sheets:Peer_Blackboard", "sheets", 20, 0, "c" * 64, "OBSERVED"),
            SurfaceState("sheets:DAG_Frontier", "sheets", 21, 0, "", "OBSERVED"),
            SurfaceState("drive:BOOT_HEAD", "drive", 23, 74, "5" * 64, "SEALED_PENDING_QUORUM2_WITNESS"),
            SurfaceState("drive:manifest_head", "drive", 22, 74, "", "MISMATCH"),
            SurfaceState("drive:mailboxes_unsealed", "drive", 24, 74, "", "UNSEALED_PROPOSALS"),
            SurfaceState("local:vl_e_git", "local_git", 20, 0, "a236518" + "0" * 33, "UNANCHORED_BRIDGE"),
        ),
        registry_tabs=EXPECTED_REGISTRY_TABS,
        unsealed_proposals=(
            "frag_eg2_5tb_swarm_full_stack_v1.0.json",
            "frag_gen21_stage3_r21_04_ed25519_v10.json",
            "live_e2e_swarm_proof_20261206.json",
        ),
        local_git_heads={"VL-E": "a236518" + "0" * 33, "algosolve": "1a37a62" + "0" * 33},
        integrity_alu_verdict="ALL_INVARIANTS_GREEN",
        stale_clock_actor_count=7,
        source_mode="offline_fixture",
    )


def test_coherent_workspace_h1_zero() -> None:
    snap = _coherent_snapshot(gen=25)
    receipt = audit_workspace_coherence(snap)

    assert receipt["schema"] == WORKSPACE_COHERENCE_SCHEMA
    assert receipt["coherent"] is True
    assert receipt["h1_obstruction_count"] == 0
    assert receipt["obstructions"] == []
    assert receipt["quarantined_surfaces"] == []
    assert receipt["sheaf_bundle"]["consistent"] is True
    assert receipt["coalesce_plan"]["step_count"] == 0
    assert receipt["coalesce_plan"]["requires_ed25519_signing"] is False
    assert receipt["coalesce_plan"]["target_generation"] == 25

    ok, errs = verify_workspace_coherence_receipt(receipt)
    assert ok is True, errs
    assert errs == ()

    md = render_coalesce_plan_markdown(receipt)
    assert "H^1 = 0 (COHERENT)" in md
    assert "No reconciliation actions required." in md


def test_split_brain_workspace_pinpoints_all_obstructions() -> None:
    snap = _split_brain_snapshot()
    receipt = audit_workspace_coherence(snap)

    assert receipt["coherent"] is False
    assert receipt["sheaf_bundle"]["consistent"] is False
    assert receipt["h1_obstruction_count"] == 6

    bad_edges = {obs["edge_id"]: obs for obs in receipt["obstructions"]}
    assert set(bad_edges.keys()) == {
        "coh:lineage_vs_mailbox_queue",
        "coh:clock_vs_mailbox_queue",
        "coh:lineage_vs_dag_frontier",
        "coh:lineage_vs_boot_head",
        "coh:boot_head_vs_manifest_head",
        "coh:boot_head_vs_unsealed_mailboxes",
    }
    assert bad_edges["coh:lineage_vs_mailbox_queue"]["generation_delta"] == -3
    assert bad_edges["coh:lineage_vs_boot_head"]["generation_delta"] == 3
    assert bad_edges["coh:boot_head_vs_manifest_head"]["generation_delta"] == -1
    assert bad_edges["coh:boot_head_vs_unsealed_mailboxes"]["generation_delta"] == 1
    for obs in bad_edges.values():
        assert Fraction(obs["fredholm_pairing"]) != 0

    plan = receipt["coalesce_plan"]
    assert plan["target_generation"] == 25
    assert plan["requires_ed25519_signing"] is True
    assert plan["unsealed_proposal_count"] == 3
    actions = [s["action"] for s in plan["steps"]]
    assert "backfill_mailbox_queue" in actions
    assert "reconcile_lineage_and_boot_head" in actions
    assert "emit_aligned_gen_manifest" in actions
    assert "coalesce_unsealed_mailbox_proposals" in actions
    assert "sync_stale_clock_actor_rows" in actions
    assert "ed25519_quorum2_seal_and_reaudit" in actions

    ok, errs = verify_workspace_coherence_receipt(receipt)
    assert ok is True, errs

    md = render_coalesce_plan_markdown(receipt)
    assert "H^1 != 0 (SPLIT_BRAIN)" in md
    assert "Gen-25 Coalesce Plan" in md
    assert "coh:lineage_vs_boot_head" in md


def test_same_generation_digest_mismatch_detected() -> None:
    snap = WorkspaceSnapshot(
        surfaces=(
            SurfaceState("sheets:Lineage_HighWater", "sheets", 25, 80, "1" * 64, "SEALED"),
            SurfaceState("drive:BOOT_HEAD", "drive", 25, 80, "2" * 64, "SEALED"),
        ),
        registry_tabs=EXPECTED_REGISTRY_TABS,
    )
    receipt = audit_workspace_coherence(snap)
    assert receipt["coherent"] is False
    assert receipt["h1_obstruction_count"] == 1
    obs = receipt["obstructions"][0]
    assert obs["edge_id"] == "coh:lineage_vs_boot_head"
    assert obs["generation_delta"] == 0
    assert obs["enforce_digest"] is True
    assert Fraction(obs["fredholm_pairing"]) != 0

    ok, errs = verify_workspace_coherence_receipt(receipt)
    assert ok is True, errs


def test_single_faulty_surface_quarantine() -> None:
    base = _coherent_snapshot(gen=25)
    surfaces = tuple(
        SurfaceState("sheets:Mailbox_Queue", "sheets", 17, 37, "", "LAGGING")
        if s.surface_id == "sheets:Mailbox_Queue"
        else s
        for s in base.surfaces
    )
    snap = WorkspaceSnapshot(surfaces=surfaces, registry_tabs=EXPECTED_REGISTRY_TABS)
    receipt = audit_workspace_coherence(snap)
    assert receipt["coherent"] is False
    assert receipt["quarantined_surfaces"] == ["sheets:Mailbox_Queue"]
    ok, errs = verify_workspace_coherence_receipt(receipt)
    assert ok is True, errs


def test_canonical_receipt_determinism_and_tamper_rejection() -> None:
    snap1 = _split_brain_snapshot()
    snap2 = WorkspaceSnapshot(
        surfaces=tuple(reversed(snap1.surfaces)),
        registry_tabs=snap1.registry_tabs,
        unsealed_proposals=snap1.unsealed_proposals,
        local_git_heads=snap1.local_git_heads,
        integrity_alu_verdict=snap1.integrity_alu_verdict,
        stale_clock_actor_count=snap1.stale_clock_actor_count,
        source_mode=snap1.source_mode,
    )
    r1 = audit_workspace_coherence(snap1)
    r2 = audit_workspace_coherence(snap2)
    assert r1["receipt_digest"] == r2["receipt_digest"]
    assert r1 == r2

    # Tamper 1: flip coherent flag
    bad1 = copy.deepcopy(r1)
    bad1["coherent"] = True
    ok1, errs1 = verify_workspace_coherence_receipt(bad1)
    assert ok1 is False
    assert any("receipt_digest mismatch" in e for e in errs1)

    # Tamper 2: corrupt Fredholm witness y
    bad2 = copy.deepcopy(r1)
    bad2["sheaf_bundle"]["obstruction_witness_y"] = ["0"] * bad2["sheaf_bundle"]["n1_dim"]
    ok2, errs2 = verify_workspace_coherence_receipt(bad2)
    assert ok2 is False
    assert any("bundle_digest mismatch" in e for e in errs2)
    assert any("<y, c> != 0" in e for e in errs2)


def test_cli_security_guards_reject_injection_and_mutations() -> None:
    with pytest.raises(CloudCoherenceError):
        _validate_drive_id("abc; rm -rf /")
    with pytest.raises(CloudCoherenceError):
        _validate_drive_id("../etc/passwd")
    with pytest.raises(CloudCoherenceError):
        _validate_a1_range("Sheet1!A1:B2 && whoami")

    with pytest.raises(CloudCoherenceError, match="non-whitelisted"):
        _run_readonly_cli("powershell", ["-Command", "Get-Date"])
    with pytest.raises(CloudCoherenceError, match="non-readonly"):
        _run_readonly_cli("gdrive", ["mutate", "trash", "1234567890"])
    with pytest.raises(CloudCoherenceError, match="non-readonly"):
        _run_readonly_cli("gsheets", ["mutate", "write", "1234567890", "Sheet1!A1", "bad"])


def test_missing_registry_tabs_flagged_in_plan() -> None:
    snap = WorkspaceSnapshot(
        surfaces=_coherent_snapshot(gen=25).surfaces,
        registry_tabs=EXPECTED_REGISTRY_TABS[:-2],
    )
    receipt = audit_workspace_coherence(snap)
    assert receipt["missing_registry_tabs"] == ["DAG_Frontier", "Horizon10_Modules"]
    actions = [s["action"] for s in receipt["coalesce_plan"]["steps"]]
    assert "restore_missing_registry_tabs" in actions


def test_verify_receipt_fails_closed_on_malformed_sheaf_bundle() -> None:
    base = audit_workspace_coherence(_split_brain_snapshot())

    # 1. Division by zero in cochain_c
    bad_div0 = copy.deepcopy(base)
    bad_div0["sheaf_bundle"]["cochain_c"][0] = "1/0"
    ok, errs = verify_workspace_coherence_receipt(bad_div0)
    assert ok is False
    assert any("Invalid rational" in e for e in errs)

    # 2. NaN string in obstruction_witness_y
    bad_nan = copy.deepcopy(base)
    bad_nan["sheaf_bundle"]["obstruction_witness_y"][0] = "nan"
    ok, errs = verify_workspace_coherence_receipt(bad_nan)
    assert ok is False
    assert any("Invalid rational" in e for e in errs)

    # 3. Negative index bypass in delta0
    bad_neg = copy.deepcopy(base)
    bad_neg["sheaf_bundle"]["delta0"][0] = [-1, 0, "1"]
    ok, errs = verify_workspace_coherence_receipt(bad_neg)
    assert ok is False
    assert any("Out-of-bounds" in e for e in errs)

    # 4. Out-of-range positive index in delta0
    bad_oob = copy.deepcopy(base)
    bad_oob["sheaf_bundle"]["delta0"][0] = [9999, 0, "1"]
    ok, errs = verify_workspace_coherence_receipt(bad_oob)
    assert ok is False
    assert any("Out-of-bounds" in e for e in errs)

    # 5. Non-list delta0 / cochain_c
    bad_type = copy.deepcopy(base)
    bad_type["sheaf_bundle"]["delta0"] = "not-a-list"
    ok, errs = verify_workspace_coherence_receipt(bad_type)
    assert ok is False
    assert any("delta0 must be a list" in e for e in errs)

    # 6. Non-canonical float inside sheaf_bundle (CanonicalError fail-closed)
    bad_float = copy.deepcopy(base)
    bad_float["sheaf_bundle"]["extra_bad"] = float("nan")
    ok, errs = verify_workspace_coherence_receipt(bad_float)
    assert ok is False
    assert any("canonicalization error" in e or "Canonical metadata violation" in e for e in errs)

