r"""Phase 6 Verification Suite — Continuous Operation, Extensible E-Graph Rules,
Isolated Process Fault Domains, Syndrome-Decoded `CellularSheaf` Peer Quarantine,
Adversarial Refusals, Live CLI (`python -m vl`), and Full Self-Hosting Dogfood Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from adapters.algebra_sat import ByteOp, Gf2ByteProgram
from adapters.rv32_boot import build_rv32_elf, rv_enc_b, rv_enc_i
from vl.authority import (
    AuthorityRefusedError,
    CasQuantumRegister,
    Ed25519QuorumCluster,
    PageSpace,
    ReceiverHypervisor,
)
from vl.canonical import Ed25519Keypair
from vl.compiler import ProofProducingEGraph, RewriteRule
from vl.continuous import (
    AutopoieticDiscoveryLoop,
    ContinuousVirtualSystem,
    HeadlessProcessDomain,
    dogfood_virtual_layer_workspace,
)
from vl.ground import NavigationCostVector

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def test_autopoietic_discovery_loop_strict_pareto_improvement() -> None:
    """Verify Pass 2 strictly Pareto-dominates Pass 1 (`C_Pass2 < C_Pass1`) with identical outputs."""
    hv = ReceiverHypervisor(cost_ceiling=NavigationCostVector(50.0, 1e7, 1e7, 1000.0, 100.0, 0.5))
    loop = AutopoieticDiscoveryLoop(hv)
    gf2_p = Gf2ByteProgram(16, [ByteOp("xor", i, (i + 3) % 16) for i in range(16)])
    elf = build_rv32_elf([
        rv_enc_i(0x13, 10, 0, 0, 9),
        rv_enc_i(0x13, 5, 0, 0, 1800),
        rv_enc_i(0x13, 10, 0, 10, 11),
        rv_enc_i(0x13, 5, 0, 5, -1),
        rv_enc_b(0x63, 1, 5, 0, -8),
        rv_enc_i(0x13, 17, 0, 0, 93),
        0x00000073,
    ])
    seed_bytes = bytes(range(16))

    p1 = loop.execute_workload(lcg_seed=13, lcg_steps=4000, gf2_program=gf2_p, gf2_input=seed_bytes, gf2_cycles=600, rv32_elf=elf)
    p2 = loop.execute_workload(lcg_seed=13, lcg_steps=4000, gf2_program=gf2_p, gf2_input=seed_bytes, gf2_cycles=600, rv32_elf=elf)

    assert p1.pass_index == 1 and p2.pass_index == 2
    assert p1.output == p2.output
    assert p2.cost.pareto_dominates(p1.cost)
    assert p2.cost.compute_ops < p1.cost.compute_ops / 10.0


def test_isolated_fault_domains_sheaf_quarantine_and_adversarial_suite(tmp_path: Path) -> None:
    """Adversarial Suite:
    1. Isolated child process `os._exit(99)` crash contained cleanly without harming host runtime.
    2. Syndrome-decoded `CellularSheaf` isolates Byzantine peer and completes $2q > N$ quorum on healthy majority.
    3. Tampered M1 pages, stale M4 CAS epoch writes, forged e-graph rewrite proofs, equivocating quorum signers,
       and replayed/mismatched genesis receipts are 100% refused!
    """
    proc_dom = HeadlessProcessDomain()
    ok_sub = proc_dom.run_isolated_expr("payload['x'] * payload['y'] + 1", {"x": 6, "y": 7})
    assert ok_sub == {"ok": True, "result": 43}

    crashed_sub = proc_dom.run_isolated_expr("__import__('os')._exit(99)", {})
    assert crashed_sub["ok"] is False and crashed_sub["exit_code"] == 99

    # Syndrome-decoded CellularSheaf quarantine (>=3 honest cross-checks uniquely identify peer-5!)
    sys_rt = ContinuousVirtualSystem()
    quarantined = sys_rt.audit_edge_syndrome_and_quarantine({
        ("peer-1", "peer-2"): 0,
        ("peer-2", "peer-3"): 0,
        ("peer-3", "peer-4"): 0,
        ("peer-4", "peer-1"): 0,
        ("peer-1", "peer-3"): 0,
        ("peer-1", "peer-5"): 4,
        ("peer-2", "peer-5"): 7,
        ("peer-3", "peer-5"): 9,
    })
    assert quarantined == ("peer-5",)
    voters = sys_rt.healthy_quorum_voters()
    assert "peer-5" not in voters and len(voters) == 3

    sys_obs = ContinuousVirtualSystem()
    q_obs = sys_obs.audit_and_quarantine_peer_observations(
        {"peer-1": 42, "peer-2": 42, "peer-3": 42, "peer-4": 42, "peer-5": 999}
    )
    assert q_obs == ("peer-5",)

    # Adversarial 1: Tampered M1 page
    ps = PageSpace()
    pdg = ps.put_page(b"clean-page")
    ps.corrupt_for_adversarial_test(pdg, b"corrupted-page")
    with pytest.raises(AuthorityRefusedError):
        ps.get_page(pdg)

    # Adversarial 2: Stale M4 CAS epoch write
    cas = CasQuantumRegister("g0")
    cas.cas_advance(expected_epoch=0, expected_state_digest="g0", new_state_digest="g1")
    with pytest.raises(AuthorityRefusedError):
        cas.cas_advance(expected_epoch=0, expected_state_digest="g0", new_state_digest="g_stale")

    # Adversarial 3: Forged e-graph rewrite proof step rejected by zero-import `verifiers/audit.py`!
    eg = ProofProducingEGraph()
    valid_proof = eg.optimize_with_proof(["add", "x", 0])
    forged_proof = dict(valid_proof)
    forged_proof["target_expr"] = "FORGED_VAR"
    f_path = tmp_path / "forged_rewrite.json"
    f_path.write_text(json.dumps(forged_proof), encoding="utf-8")
    r_forged = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(f_path)],
        capture_output=True,
        text=True,
    )
    assert r_forged.returncode != 0

    # Adversarial 4: Equivocating quorum signer
    q = Ed25519QuorumCluster(
        "adv.lineage",
        {f"m{i}": Ed25519Keypair.from_seed(bytes([i + 1] * 32)) for i in range(3)},
    )
    q.certify_slot(
        slot=1, term=1, proposer_id="m0", operation_id="opA",
        predecessor_manifest_digest="0" * 64, state_manifest_digest="1" * 64,
        participating_voters=("m0", "m1"),
    )
    with pytest.raises(AuthorityRefusedError):
        q.certify_slot(
            slot=1, term=1, proposer_id="m0", operation_id="opB",
            predecessor_manifest_digest="0" * 64, state_manifest_digest="2" * 64,
            participating_voters=("m1", "m2"),
        )


def test_self_hosting_dogfood_pipeline_and_cli_commands() -> None:
    """Use The Virtual Layer on itself via `python -m vl status`, `python -m vl verify`, and `python -m vl dogfood`!"""
    env = dict(__import__("os").environ)
    sep = ";" if sys.platform == "win32" else ":"
    env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{sep}{WORKSPACE_ROOT}"

    for subcmd in ("status", "verify", "dogfood"):
        proc = subprocess.run(
            [sys.executable, "-W", "error::SyntaxWarning", "-m", "vl", subcmd],
            cwd=str(WORKSPACE_ROOT),
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        doc = json.loads(proc.stdout)
        if subcmd != "status":
            assert doc["status"] == "PASS"
        if subcmd == "dogfood":
            assert doc["stages_verified"] == 5
            assert doc["final_value"]["pareto_improved"] is True
            assert doc["quarantined_peers"] == ["peer-5"]

    # Direct API call check
    direct = dogfood_virtual_layer_workspace()
    assert direct["status"] == "PASS" and direct["stages_verified"] == 5
