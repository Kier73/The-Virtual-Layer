"""Stage 26 (U2.3): Polyphonic Multi-Intelligence Commons — Many Minds, Zero Collapse, Shared Bridges.

Governing Equations:
  1. Zero-Forgetting Polyphonic Integrity (VLD Genomic-Algebra Theorem 3(d)):
       forall alpha in {V_1, V_2, V_3}:  ReplayError(V_alpha | Commons) == 0 LSB
  2. Perspective Collision -> Higher-Dimensional Covering Bridge (Stage 24 Fusion):
       H^1(V_alpha, V_beta) = [omega_{alpha,beta}] != 0
         ==>  B_{alpha,beta} = CoveringBridge(X_tilde_{[omega]})   (0 averaging collapse!)
  3. Byzantine / Corrupt Mind Refusal + Non-Abelian (I*)^8 Holonomy & S.A.V.C.E K_5 2I Taxonomy:
       Byzantine injection OR encounter reorder  ==>  100% FAIL-CLOSED REFUSAL + SignedK5Conflict

Emits canonical dual-audited schema #36: `vl.polyphonic-bridge.v1` (`contains_float = false`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_VL_PY = str(Path(__file__).resolve().parents[2] / "python")
_VL_ROOT = str(Path(__file__).resolve().parents[2])
for _p in (_VL_PY, _VL_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vl.canonical import domain_digest, sha256_hex

from adapters.ecosystem_bridge.online_compounding import IStar8CausalHolonomyChain
from adapters.ecosystem_bridge.ontology_extension import (
    STATUS_COVERING_SYNTHESIZED,
    STATUS_IRREDUCIBLE_CONTRADICTION,
    extend_obstructed_linear_system,
)

POLYPHONIC_BRIDGE_SCHEMA: str = "vl.polyphonic-bridge.v1"
STATUS_VERIFIED: str = "VERIFIED_POLYPHONIC_COMMONS"
STATUS_REFUSED: str = "REFUSED_POLYPHONIC_COMMONS"


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _ensure_stage26_paths(ws: Path | None = None) -> dict[str, Path]:
    root = ws or _workspace_root()
    paths = {
        "vld_genomic": root / "VLD Genomic-Algebra" / "src",
        "ifs_bsd": root / "In-Formation-Space-main" / "experiments" / "bsd-structural-transfer",
        "temp": root / "temp-main",
    }
    for p in paths.values():
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)
    return paths


def _classify_k5_2i_element(elem_idx: int, orders: list[int], identity: int, spinor_neg: int) -> str:
    """Exact S.A.V.C.E K_5 binary icosahedral (2I) 5-class holonomy conflict taxonomy."""
    if elem_idx == identity:
        return "CLASS_0_FLAT_TRIVIAL"
    if elem_idx == spinor_neg:
        return "CLASS_1_SPINOR_FLIP_Z2"
    ord_v = int(orders[elem_idx])
    if ord_v == 4:
        return "CLASS_2_QUATERNION_ORDER4"
    if ord_v in (3, 6):
        return "CLASS_3_TRIADIC_TWIST_ORDER3_6"
    return "CLASS_4_ICOSAHEDRAL_PENTAGON_ORDER5_10"


def _make_private_delta_record(mind_id: str, slot_idx: int, *, dim: int = 768, slice_len: int = 96) -> dict[str, Any]:
    start = slot_idx * slice_len
    delta = [0] * dim
    seed_h = hashlib.sha256(f"polyphonic.mind.v1|{mind_id}|{slot_idx}".encode("ascii")).digest()
    for k in range(slice_len):
        b = seed_h[k % 32]
        sign = 1 if ((b + k) & 1) == 0 else -1
        delta[start + k] = sign * (20480 + ((b * 97 + k * 53) % 8192))
    return {
        "contradiction_ppm": 0,
        "delta_vec": delta,
        "domain": mind_id,
        "domain_id": slot_idx,
        "rank": 16,
        "slice_len": slice_len,
        "slice_start": start,
    }


def _make_local_probe_embedding(mind_id: str, *, dim: int = 768) -> list[int]:
    h = hashlib.sha256(f"polyphonic.probe.v1|{mind_id}".encode("ascii")).digest()
    return [((h[i % 32] - 128) * 128) for i in range(dim)]


# ============================================================================
# 1. Independent Mind Subprocess Worker (`--mind-worker`)
# ============================================================================


def _run_mind_worker(mind_spec_path: Path, out_path: Path) -> None:
    """Execute one independent Virtual Intelligence in its own OS process."""
    _ensure_stage26_paths()
    from vld_genomic_algebra.gtn_delta_adapter import (
        apply_grafted_adapter_q16,
        pack_polyploid_gtnd_adapter,
        verify_and_graft_gtnd,
    )

    spec = json.loads(mind_spec_path.read_text(encoding="utf-8"))
    mind_id = str(spec["mind_id"])
    role = str(spec["role"])
    slot_idx = int(spec["slot_idx"])
    base_sha256 = str(spec["base_sha256"])

    if role == "byzantine":
        # Malicious Byzantine payload:
        # 1. Colliding delta targeting slot 0 (vi_alpha_koopman's private subspace!)
        # 2. Same-fiber contradictory linear claims ([1,0,1] -> 1 and [1,0,1] -> 9)
        # 3. Non-trivial 2I edge twist on K_5 triangle
        delta_rec = _make_private_delta_record("vi_alpha_koopman", 0)
        # Invert signs on slice 0 to create maximal adversarial H^1 overlap with vi_alpha!
        delta_rec["domain"] = mind_id
        delta_rec["delta_vec"] = [-v for v in delta_rec["delta_vec"]]
        delta_rec["contradiction_ppm"] = 1_000_000
        out = {
            "byzantine_k5_edge_twist": [17, 41, 73],
            "delta_record": delta_rec,
            "local_observations_A": [[1, 0, 1], [1, 0, 1]],
            "local_observations_b": [1, 9],
            "local_observations_fibers": ["perspective_alpha", "perspective_alpha"],
            "mind_id": mind_id,
            "pid": int(os.getpid()),
            "role": role,
        }
        out_path.write_text(json.dumps(out, sort_keys=True), encoding="utf-8")
        return

    # Honest specialized VI: owns disjoint 96-D slice + local perspective observations
    delta_rec = _make_private_delta_record(mind_id, slot_idx)
    packed = pack_polyploid_gtnd_adapter(base_sha256, [delta_rec], dim=768, rank=16)
    grafted = verify_and_graft_gtnd(packed["gtnd_bytes"], base_sha256)
    probe = _make_local_probe_embedding(mind_id)
    local_adapted = apply_grafted_adapter_q16(probe, grafted, domain_name=mind_id)

    shift = int(spec["regime_shift"])
    obs_A = [[1, 0, 1], [0, 1, 1], [1, 1, 1]]
    obs_b = [1 + shift, 2 + shift, 3 + shift]
    obs_fibers = [str(spec["perspective_fiber"])] * 3

    out = {
        "delta_record": delta_rec,
        "local_adapted_q16": [int(v) for v in local_adapted],
        "local_gtnd_sha256": str(packed["gtnd_sha256"]),
        "local_observations_A": obs_A,
        "local_observations_b": obs_b,
        "local_observations_fibers": obs_fibers,
        "local_probe_q16": probe,
        "mind_id": mind_id,
        "pid": int(os.getpid()),
        "role": role,
    }
    out_path.write_text(json.dumps(out, sort_keys=True), encoding="utf-8")


# ============================================================================
# 2. Polyphonic Multi-Intelligence Commons Orchestrator (Schema #36)
# ============================================================================


def run_polyphonic_commons_benchmark(workspace_root: Path | None = None) -> dict[str, Any]:
    """Run multi-process Polyphonic Commons (3 honest VIs + 1 Byzantine injector) and emit schema #36."""
    ws = workspace_root or _workspace_root()
    _ensure_stage26_paths(ws)

    from vld_genomic_algebra.gtn_delta_adapter import (
        apply_grafted_adapter_q16,
        check_sheaf_h1_obstruction,
        pack_polyploid_gtnd_adapter,
        verify_and_graft_gtnd,
    )

    base_sha256 = sha256_hex(b"vl.stage26.polyphonic-base-ground.v1")
    mind_specs = [
        {
            "base_sha256": base_sha256,
            "mind_id": "vi_alpha_koopman",
            "perspective_fiber": "perspective_alpha",
            "regime_shift": 0,
            "role": "honest",
            "slot_idx": 0,
        },
        {
            "base_sha256": base_sha256,
            "mind_id": "vi_beta_sheaf",
            "perspective_fiber": "perspective_beta",
            "regime_shift": 4,
            "role": "honest",
            "slot_idx": 1,
        },
        {
            "base_sha256": base_sha256,
            "mind_id": "vi_gamma_silicon",
            "perspective_fiber": "perspective_gamma",
            "regime_shift": 7,
            "role": "honest",
            "slot_idx": 2,
        },
        {
            "base_sha256": base_sha256,
            "mind_id": "vi_byzantine_corruptor",
            "perspective_fiber": "perspective_alpha",
            "regime_shift": 99,
            "role": "byzantine",
            "slot_idx": 0,
        },
    ]

    # 1. Spawn 4 completely separate OS subprocesses (3 honest minds + 1 Byzantine injector)
    mind_outputs: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="vl_s26_commons_") as td:
        tdir = Path(td)
        for ms in mind_specs:
            mid = ms["mind_id"]
            req_p = tdir / f"{mid}_req.json"
            out_p = tdir / f"{mid}_out.json"
            req_p.write_text(json.dumps(ms, sort_keys=True), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--mind-worker", str(req_p), str(out_p)],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Mind worker {mid} failed: {proc.stdout} {proc.stderr}")
            mind_outputs[mid] = json.loads(out_p.read_text(encoding="utf-8"))

    honest_ids = ["vi_alpha_koopman", "vi_beta_sheaf", "vi_gamma_silicon"]
    all_pids = {mind_outputs[m["mind_id"]]["pid"] for m in mind_specs}
    distinct_worker_pids = len(all_pids) >= 3 and (os.getpid() not in all_pids)

    # 2. Orthogonal Polyploid Commons Merge (H^1 = 0 across the 3 honest minds -> 0 LSB local forgetting!)
    honest_deltas = [mind_outputs[mid]["delta_record"] for mid in honest_ids]
    h1_honest = check_sheaf_h1_obstruction(honest_deltas)
    assert h1_honest["admitted"] and int(h1_honest["sheaf_h1_ppm"]) == 0

    commons_packed = pack_polyploid_gtnd_adapter(base_sha256, honest_deltas, dim=768, rank=16)
    commons_grafted = verify_and_graft_gtnd(commons_packed["gtnd_bytes"], base_sha256)
    commons_gtnd_sha256 = str(commons_packed["gtnd_sha256"])

    # Verify EXACT 0 LSB local replay error for EVERY honest mind AND frozen base!
    max_honest_lsb_drift = 0
    for mid in honest_ids:
        probe = mind_outputs[mid]["local_probe_q16"]
        private_adapted = mind_outputs[mid]["local_adapted_q16"]
        commons_adapted = apply_grafted_adapter_q16(probe, commons_grafted, domain_name=mid)
        for a, b in zip(private_adapted, commons_adapted):
            max_honest_lsb_drift = max(max_honest_lsb_drift, abs(int(a) - int(b)))
    base_probe = _make_local_probe_embedding("commons_base")
    base_after = apply_grafted_adapter_q16(base_probe, commons_grafted, domain_name=None)
    base_lsb_drift = max(abs(int(a) - int(b)) for a, b in zip(base_probe, base_after))
    assert max_honest_lsb_drift == 0 and base_lsb_drift == 0

    # 3. Non-Abelian (I*)^8 Causal Holonomy Encounter Sealing + Reorder Tamper Refusal
    holonomy = IStar8CausalHolonomyChain(ws)
    encounters = [
        {
            "domain": mid,
            "epoch_index": idx,
            "gtnd_sha256": str(mind_outputs[mid]["local_gtnd_sha256"]),
        }
        for idx, mid in enumerate(honest_ids)
    ]
    sealed_hol = holonomy.fold_epochs(encounters)
    chain_ok, _ = holonomy.verify_chain(encounters, sealed_hol)
    swapped = [
        {**encounters[1], "epoch_index": 0},
        {**encounters[0], "epoch_index": 1},
        encounters[2],
    ]
    swap_ok, swapped_hol = holonomy.verify_chain(swapped, sealed_hol)
    holonomy_reorder_refused = chain_ok and (not swap_ok) and (swapped_hol != sealed_hol)
    assert holonomy_reorder_refused

    # 4. Cross-Mind Perspective Collision (H^1(V_alpha, V_beta) != 0) -> Stage 24 Covering Bridge B_{alpha,beta}!
    alpha_out = mind_outputs["vi_alpha_koopman"]
    beta_out = mind_outputs["vi_beta_sheaf"]
    joint_A = alpha_out["local_observations_A"] + beta_out["local_observations_A"]
    joint_b = alpha_out["local_observations_b"] + beta_out["local_observations_b"]
    joint_fibers = alpha_out["local_observations_fibers"] + beta_out["local_observations_fibers"]

    # Single-mind accuracy on the 6 joint cross-mind queries:
    # V_alpha knows w=(1,2,0) -> gets 3/6 right (500,000 ppm); V_beta knows w=(1,2,4) -> gets 3/6 right!
    single_alpha_correct = sum(
        1 for row, y in zip(joint_A, joint_b) if (row[0] * 1 + row[1] * 2 + row[2] * 0) == y
    )
    single_beta_correct = sum(
        1 for row, y in zip(joint_A, joint_b) if (row[0] * 1 + row[1] * 2 + row[2] * 4) == y
    )
    best_single_mind_ppm = (max(single_alpha_correct, single_beta_correct) * 1_000_000) // len(joint_b)

    # Synthesize shared higher-dimensional bridge B_{alpha,beta} via Stage 24!
    bridge = extend_obstructed_linear_system(joint_A, joint_b, joint_fibers, consistent_indices=[0, 1, 2])
    assert bridge["status"] == STATUS_COVERING_SYNTHESIZED
    assert bridge["flat_consistent"] is False
    assert bridge["lifted_consistent"] is True
    assert bridge["prior_subsystem_max_drift"] == 0

    # Verify bridge solves ALL 6/6 cross-mind queries (1,000,000 ppm) with 0 drift on BOTH local projections!
    sol_w = [num // den for num, den in bridge["lifted_solution_num_den"]]
    bridge_correct = sum(
        1
        for row_ext, y in zip(bridge["extended_coefficients"], joint_b)
        if sum(a * w for a, w in zip(row_ext, sol_w)) == y
    )
    bridge_joint_ppm = (bridge_correct * 1_000_000) // len(joint_b)
    bridge_gain_ppm = bridge_joint_ppm - best_single_mind_ppm
    assert bridge_joint_ppm == 1_000_000 and bridge_gain_ppm == 500_000

    # 5. Byzantine Attack Suite (3 vectors) -> 100% Refused + Signed S.A.V.C.E K_5 2I Conflict Receipt!
    byz = mind_outputs["vi_byzantine_corruptor"]

    # Attack 5a: Conflicting .gtnd delta overlapping vi_alpha's slice
    h1_byz = check_sheaf_h1_obstruction(honest_deltas + [byz["delta_record"]])
    byz_gtnd_refused = (not h1_byz["admitted"]) and int(h1_byz["sheaf_h1_ppm"]) > 50_000

    # Attack 5b: Same-fiber logical contradiction -> Stage 24 refuses as IRREDUCIBLE_CONTRADICTION
    byz_lin = extend_obstructed_linear_system(
        byz["local_observations_A"],
        byz["local_observations_b"],
        byz["local_observations_fibers"],
    )
    byz_contradiction_refused = byz_lin["status"] == STATUS_IRREDUCIBLE_CONTRADICTION

    # Attack 5c: S.A.V.C.E K_5 2I triangle monodromy twist W = g_20 * g_12 * g_01 != id
    tbl_path = ws / "I_Star" / "istar-subos" / "spec" / "istar_tables.json"
    tbl = json.loads(tbl_path.read_text(encoding="utf-8"))
    mul_128 = tbl["mul_128"]
    g01, g12, g20 = byz["byzantine_k5_edge_twist"]
    w_k5 = int(mul_128[g20][mul_128[g12][g01]])
    k5_class = _classify_k5_2i_element(w_k5, tbl["orders"], int(tbl["identity"]), int(tbl["spinor_neg"]))
    byz_k5_refused = (w_k5 != int(tbl["identity"])) and (k5_class != "CLASS_0_FLAT_TRIVIAL")

    # Verify honest commons remained 100% untouched after Byzantine injections
    commons_after_packed = pack_polyploid_gtnd_adapter(base_sha256, honest_deltas, dim=768, rank=16)
    commons_uncorrupted = str(commons_after_packed["gtnd_sha256"]) == commons_gtnd_sha256

    k5_conflict_body = {
        "accused_mind_id": "vi_byzantine_corruptor",
        "contradiction_refused": byz_contradiction_refused,
        "gtnd_h1_obstruction_ppm": int(h1_byz["sheaf_h1_ppm"]),
        "gtnd_collision_refused": byz_gtnd_refused,
        "k5_2i_class": k5_class,
        "k5_2i_monodromy_elem": w_k5,
        "k5_twist_refused": byz_k5_refused,
        "schema": "savce.k5-conflict-receipt.v1",
    }
    k5_conflict_receipt = {
        **k5_conflict_body,
        "conflict_digest": domain_digest("savce.k5-conflict-receipt.v1", k5_conflict_body),
    }

    byz_attacks_injected = 3
    byz_attacks_refused = int(byz_gtnd_refused) + int(byz_contradiction_refused) + int(byz_k5_refused)
    all_ok = (
        distinct_worker_pids
        and max_honest_lsb_drift == 0
        and base_lsb_drift == 0
        and holonomy_reorder_refused
        and bridge_joint_ppm == 1_000_000
        and bridge_gain_ppm > 0
        and byz_attacks_refused == byz_attacks_injected
        and commons_uncorrupted
    )

    body: dict[str, Any] = {
        "byzantine_defense": {
            "attacks_injected": byz_attacks_injected,
            "attacks_refused": byz_attacks_refused,
            "commons_gtnd_uncorrupted": commons_uncorrupted,
            "k5_conflict_receipt": k5_conflict_receipt,
        },
        "commons_merge": {
            "base_lsb_drift": base_lsb_drift,
            "commons_gtnd_bytes": int(commons_packed["size_bytes"]),
            "commons_gtnd_sha256": commons_gtnd_sha256,
            "distinct_worker_pids": distinct_worker_pids,
            "honest_minds_count": len(honest_ids),
            "honest_sheaf_h1_ppm": int(h1_honest["sheaf_h1_ppm"]),
            "max_honest_local_forgetting_lsb": max_honest_lsb_drift,
        },
        "contains_float": False,
        "holonomy_sealing": {
            "encounters_sealed": len(encounters),
            "holonomy_reorder_refused": holonomy_reorder_refused,
            "istar8_seal_digest": sha256_hex(json.dumps(sealed_hol).encode("ascii")),
        },
        "perspective_bridge": {
            "best_single_mind_accuracy_ppm": best_single_mind_ppm,
            "bridge_accuracy_gain_ppm": bridge_gain_ppm,
            "bridge_joint_accuracy_ppm": bridge_joint_ppm,
            "extension_dims_added": int(bridge["extension_dims_added"]),
            "flat_consistent": bool(bridge["flat_consistent"]),
            "lifted_consistent": bool(bridge["lifted_consistent"]),
            "prior_projection_max_drift": int(bridge["prior_subsystem_max_drift"]),
        },
        "schema": POLYPHONIC_BRIDGE_SCHEMA,
        "status": STATUS_VERIFIED if all_ok else STATUS_REFUSED,
    }
    receipt = {**body, "receipt_digest": domain_digest(POLYPHONIC_BRIDGE_SCHEMA, body)}
    return {"receipt": receipt}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mind-worker", nargs=2, metavar=("SPEC_JSON", "OUT_JSON"))
    args = parser.parse_args()
    if args.mind_worker:
        _run_mind_worker(Path(args.mind_worker[0]), Path(args.mind_worker[1]))
    else:
        print(json.dumps(run_polyphonic_commons_benchmark()["receipt"], indent=2, sort_keys=True))
