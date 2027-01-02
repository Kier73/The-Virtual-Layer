"""Advancement #7 Verification Suite — Multi-Generation Compounding Self-Improvement Meta-Loop
(`tests/test_compounding_meta_loop.py`).

Independently verifies:
1. Live workspace-wide `CapabilityResolver.discover(..., scan_children=True)` and global
   contract-compatibility + dependency graph construction (`build_capability_graph`), plus
   cross-dialect contract validation & `python_module` execution.
2. Full 6-stage recursive compounding loop (`Observe -> Translate -> Construct -> Verify ->
   Exchange -> Improve -> Repeat`) across Generation 0 -> Generation 1 -> Generation 2:
   - Strict monotone capability & edge growth (`G_0 < G_1 < G_2`)
   - Navigable-Compute empirical Pareto cost-aware routing over competing Gen-1 & Gen-2 pipelines
   - Bounded-depth solvability unlock (`Gen0` unsolvable at depth<=3, `Gen1` fed back unlocks `Gen2` at depth 3)
   - Live TCP loopback HTTP-206 strong-ETag selective observation (`bytes_observed << total_bytes`),
     HTTP-412 mutation drift refusal, and nested Gen-0 artifact tamper rejection inside materialized `Gen2`
   - Automated meta-improvement challenge (`1.0.0 -> 1.1.0`) promoted on fresh unseen remote workload
   - All adversarial meta-regressions rejected fail-closed (`INVARIANT_REGRESSION`,
     `META_COST_REGRESSION`, `ARTIFACT_DIGEST_MISMATCH`, `BEHAVIORAL_REGRESSION`,
     `INVALID_VERSION_PROGRESSION`, `NO_VERIFIED_IMPROVEMENT`)
3. Exported sealed 15-key `capabilities/vl.compounding-meta-loop.capability.json` discovery,
   dependency DAG resolution, execution via `CapabilityResolver.execute`, and receipt verification.
"""

from __future__ import annotations

import copy
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

VL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = VL_ROOT.parent
for _p in (str(VL_ROOT / "python"), str(VL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vl.capability_protocol import (
    REQUIRED_TOP_LEVEL_KEYS,
    CapabilityResolver,
    load_capability_envelope,
    seal_capability_envelope,
    verify_envelope_sha256,
    verify_execution_receipt,
)
from vl.compounding_engine import (
    AFFINE_REACHABILITY_SCHEMA,
    CERTIFIED_VERDICT_SCHEMA,
    GEN1_IDENTITY,
    GEN2_IDENTITY,
    META_LOOP_CAPABILITY_IDENTITY,
    REMOTE_AUDIT_REQUEST_SCHEMA,
    SIX_STAGES,
    CompoundingMetaLoopEngine,
    MetaStrategySpec,
    audit_certified_reachability_verdict,
    build_meta_strategy_envelope,
    evaluate_meta_improvement_challenge,
    observe_remote_affine_problem,
    verify_compounding_ledger,
    verify_compounding_report,
)
from vl.intention_runtime import FileVisorCompatibleRangeServer, WeakRevisionError


def test_ecosystem_wide_discovery_graph_and_exported_manifest() -> None:
    """Discover all valid workspace manifests, build G_0, and verify exported vl.compounding-meta-loop."""
    manifest_path = VL_ROOT / "capabilities" / f"{META_LOOP_CAPABILITY_IDENTITY}.capability.json"
    assert manifest_path.is_file()
    raw_bytes = manifest_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "capability manifest must be LF-only"

    env = load_capability_envelope(manifest_path, repo_root=VL_ROOT)
    assert set(env.keys()) == REQUIRED_TOP_LEVEL_KEYS
    assert verify_envelope_sha256(env) is True
    assert env["identity"] == META_LOOP_CAPABILITY_IDENTITY

    # Owned + baseline stable sibling repos must pass strict=True with zero rejections.
    strict_resolver = CapabilityResolver()
    strict_caps = strict_resolver.discover(
        [
            VL_ROOT,
            WORKSPACE_ROOT / "In-Formation-Space-main",
            WORKSPACE_ROOT / "Navigable-Compute-main",
        ],
        strict=True,
    )
    assert strict_resolver.rejected_manifests == []
    assert len(strict_caps) >= 9

    # Workspace-wide live discovery quarantines any transiently edited sibling manifest fail-closed.
    resolver = CapabilityResolver()
    discovered = resolver.discover([WORKSPACE_ROOT], scan_children=True, strict=False)
    owned_prefixes = (
        str(VL_ROOT.resolve()),
        str((WORKSPACE_ROOT / "In-Formation-Space-main").resolve()),
        str((WORKSPACE_ROOT / "Navigable-Compute-main").resolve()),
    )
    for rej in resolver.rejected_manifests:
        assert not str(rej["manifest_path"]).startswith(owned_prefixes), f"Owned manifest rejected: {rej}"
    assert len(discovered) >= 18

    graph = resolver.build_capability_graph(include_all_versions=False)
    assert graph["node_count"] >= 18
    assert graph["edge_count"] >= 6
    assert graph["contract_edge_count"] >= 2
    assert graph["dependency_edge_count"] >= 4
    assert graph["repository_count"] >= 6
    assert len(graph["graph_digest"]) == 64

    # Verify CapabilityResolver DAG resolution for vl.compounding-meta-loop.
    # vl.intention-observer declares filevisor.range-bus-session as a dependency,
    # so workspace-wide DAG resolution includes FileVisor ahead of vl.intention-observer.
    dag = resolver.resolve_dependency_dag(META_LOOP_CAPABILITY_IDENTITY)
    assert [c.identity for c in dag] == [
        "filevisor.range-bus-session",
        "vl.intention-observer",
        "vl.rup-verifier",
        META_LOOP_CAPABILITY_IDENTITY,
    ]


def test_full_gen0_gen1_gen2_compounding_meta_loop_and_receipt_integrity() -> None:
    """Run the complete Gen 0 -> 1 -> 2 compounding loop via CapabilityResolver.execute and audit every claim."""
    resolver = CapabilityResolver()
    resolver.discover([VL_ROOT, WORKSPACE_ROOT / "FileVisor-main"], strict=True)

    receipt = resolver.execute(
        META_LOOP_CAPABILITY_IDENTITY,
        {
            "bulk_section_bytes": 120_000,
            "bulk_sections": 10,
            "vl_repo_root": str(VL_ROOT),
            "workspace_root": str(WORKSPACE_ROOT),
        },
        artifact_id="compounding_meta_loop_callable",
    )
    assert verify_execution_receipt(receipt) is True
    report = receipt.output
    assert verify_compounding_report(report) is True
    assert report["six_stage_loop"] == list(SIX_STAGES)

    # Gen 0 -> 1 -> 2 strict monotone growth & bounded-depth unlock.
    curve = report["compounding_curve"]
    assert curve["ecosystem_nodes"][0] < curve["ecosystem_nodes"][1] < curve["ecosystem_nodes"][2]
    assert curve["ecosystem_edges"][0] < curve["ecosystem_edges"][1] < curve["ecosystem_edges"][2]
    assert curve["typed_nodes"][0] < curve["typed_nodes"][1] < curve["typed_nodes"][2]
    assert curve["typed_edges"][0] < curve["typed_edges"][1] < curve["typed_edges"][2]
    assert curve["gen0_solves_i2_depth3"] is False
    assert curve["gen1_solves_i2_depth3"] is True

    # Gen 1 Pareto empirical routing strictly reduces proof steps vs static baseline.
    g1_static = report["gen1"]["static_selection"]["selected_record"]["total_cost"]
    g1_pareto = report["gen1"]["pareto_selection"]["selected_record"]["total_cost"]
    assert g1_pareto["proof_steps"] < g1_static["proof_steps"]
    assert report["gen1"]["emergent_identity"] == GEN1_IDENTITY
    assert len(report["gen1"]["unseen_results"]) == 2
    assert all(r["verified"] for r in report["gen1"]["unseen_results"])

    # Gen 2 reuses Gen1, observes < 1% of live HTTP-206 archive, refuses HTTP 412 & nested tamper!
    assert report["gen2"]["emergent_identity"] == GEN2_IDENTITY
    assert report["gen2"]["gen1_alone_solves_i2"] is False
    assert report["gen2"]["gen1_reused_as_primitive"] is True
    assert report["gen2"]["http_412_drift_refused"] is True
    assert report["gen2"]["nested_gen0_tamper_rejected"] is True
    assert report["gen2"]["archive_total_bytes"] > 1_200_000
    g2_static_obs = report["gen2"]["static_selection"]["selected_record"]["total_cost"]["bytes_observed"]
    g2_pareto_obs = report["gen2"]["pareto_selection"]["selected_record"]["total_cost"]["bytes_observed"]
    assert g2_pareto_obs * 10 < g2_static_obs

    for res in report["gen2"]["unseen_results"]:
        assert res["verified"] is True
        assert res["bytes_observed"] < res["total_archive_bytes"]
        assert res["observation_ratio_ppm"] < 10_000  # < 1% of remote archive!
        if res["verdict"] == "UNSAT":
            assert res["proof_format"] == "lrat"
        else:
            assert res["ambient_sat_verified"] is True

    # Automated meta-improvement 1.0.0 -> 1.1.0 promoted + 3 adversarial regressions rejected.
    meta = report["meta_improvement"]
    assert meta["accepted"] is True
    assert meta["base_version"] == "1.0.0"
    assert meta["promoted_version"] == "1.1.0"
    assert meta["metrics"]["proof_step_reduction"] > 0
    assert meta["metrics"]["bytes_observed_reduction"] > 100_000
    assert "pareto_cost_routed" in meta["metrics"]["added_invariants"]
    assert "adaptive_minimal_range_observation" in meta["metrics"]["added_invariants"]

    rej_reasons = {r["kind"]: r["rejection_reason"] for r in report["adversarial_meta_rejections"]}
    assert rej_reasons == {
        "meta_artifact_tamper": "ARTIFACT_DIGEST_MISMATCH",
        "meta_cost_regression": "META_COST_REGRESSION",
        "meta_invariant_drop": "INVARIANT_REGRESSION",
    }

    # Tamper detection on report & compounding ledger fails closed.
    tampered_report = copy.deepcopy(report)
    tampered_report["meta_improvement"]["promoted_version"] = "9.9.9"
    assert verify_compounding_report(tampered_report) is False

    tampered_ledger = copy.deepcopy(report["compounding_ledger"])
    tampered_ledger[1]["event_kind"] = "FORGED"
    assert verify_compounding_ledger(tampered_ledger) is False


def test_meta_challenge_evaluator_rejects_all_regression_classes() -> None:
    """Explicitly test behavioral forgery, version downgrade, and no-op meta-challenges fail-closed."""
    base_invs = ("zero_float", "independent_vl64_verified", "strong_etag_pinned")
    base_env = build_meta_strategy_envelope(
        MetaStrategySpec("1.0.0", "static-shortest-hop", "coarse_64k", base_invs),
        vl_repo_root=VL_ROOT,
    )

    def _eval(params: dict[str, Any], _workload: list[dict[str, Any]]) -> dict[str, Any]:
        if params["router_strategy"] == "forge-verdict":
            return {
                "all_verified": True,
                "total_bytes_observed": 100,
                "total_proof_bytes": 10,
                "total_proof_steps": 1,
                "verdicts": ["SAT"],  # Forged flip from UNSAT -> SAT!
            }
        return {
            "all_verified": True,
            "total_bytes_observed": 1000,
            "total_proof_bytes": 200,
            "total_proof_steps": 20,
            "verdicts": ["UNSAT"],
        }

    # 1. Version downgrade -> INVALID_VERSION_PROGRESSION.
    down_env = build_meta_strategy_envelope(
        MetaStrategySpec("0.9.0", "pareto-empirical-cost", "exact_minimal", base_invs),
        vl_repo_root=VL_ROOT,
    )
    out_down = evaluate_meta_improvement_challenge(
        base_envelope=base_env,
        candidate_envelope=down_env,
        repo_root=VL_ROOT,
        evaluator_fn=_eval,
        unseen_workload=[{"id": "x"}],
    )
    assert out_down["accepted"] is False
    assert out_down["rejection_reason"] == "INVALID_VERSION_PROGRESSION"

    # 2. Identical metrics + no new invariants -> NO_VERIFIED_IMPROVEMENT.
    noop_env = build_meta_strategy_envelope(
        MetaStrategySpec("1.0.1", "static-shortest-hop", "coarse_64k", base_invs),
        vl_repo_root=VL_ROOT,
    )
    out_noop = evaluate_meta_improvement_challenge(
        base_envelope=base_env,
        candidate_envelope=noop_env,
        repo_root=VL_ROOT,
        evaluator_fn=_eval,
        unseen_workload=[{"id": "x"}],
    )
    assert out_noop["accepted"] is False
    assert out_noop["rejection_reason"] == "NO_VERIFIED_IMPROVEMENT"

    # 3. Behavioral verdict forgery claiming tiny latency/steps -> BEHAVIORAL_REGRESSION!
    forge_env = build_meta_strategy_envelope(
        MetaStrategySpec("1.1.0", "forge-verdict", "exact_minimal", (*base_invs, "extra_inv")),
        vl_repo_root=VL_ROOT,
    )
    out_forge = evaluate_meta_improvement_challenge(
        base_envelope=base_env,
        candidate_envelope=forge_env,
        repo_root=VL_ROOT,
        evaluator_fn=_eval,
        unseen_workload=[{"id": "x"}],
    )
    assert out_forge["accepted"] is False
    assert out_forge["rejection_reason"] == "BEHAVIORAL_REGRESSION"

    # 4. Tampered envelope digest -> ENVELOPE_VALIDATION_FAILED.
    bad_dig = copy.deepcopy(noop_env)
    bad_dig["provenance"]["envelope_sha256"] = "0" * 64
    out_dig = evaluate_meta_improvement_challenge(
        base_envelope=base_env,
        candidate_envelope=bad_dig,
        repo_root=VL_ROOT,
        evaluator_fn=_eval,
        unseen_workload=[{"id": "x"}],
    )
    assert out_dig["accepted"] is False
    assert out_dig["rejection_reason"] == "ENVELOPE_VALIDATION_FAILED"


def test_remote_observer_commented_zip_fallback_weak_etag_and_auditor_tamper() -> None:
    """Verify adaptive EOCD lossless fallback on commented ZIP, weak-ETag refusal, and auditor tamper checks."""
    prob = {
        "generators": [{"bias": 0, "rows": [1, 2]}],
        "horizon": 1,
        "initial_state": 0,
        "observer_rows": [1],
        "problem_id": "comment-fallback-test",
        "schema": AFFINE_REACHABILITY_SCHEMA,
        "target_observation": 0,
        "width": 2,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("pad.bin", b"A" * 100_000)
        zf.writestr("p.json", json.dumps(prob, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        # 500-byte ZIP comment exceeds the 256-byte fast EOCD probe, exercising lossless fallback!
        zf.comment = b"C" * 500
    commented_zip = buf.getvalue()

    with FileVisorCompatibleRangeServer() as server:
        server.register_bytes("/commented.zip", commented_zip)
        server.register_bytes("/weak.zip", commented_zip, weak_etag=True)

        # Lossless fallback succeeds on commented ZIP with strong ETag.
        out = observe_remote_affine_problem(
            {
                "allowed_hosts": ["127.0.0.1"],
                "archive_format": "zip",
                "probe_strategy": "exact_minimal",
                "require_strong_etag": True,
                "schema": REMOTE_AUDIT_REQUEST_SCHEMA,
                "section_id": "p.json",
                "url": server.url_for("/commented.zip"),
            }
        )
        assert out["problem_id"] == "comment-fallback-test"
        assert out["remote_observation"]["bytes_observed"] < len(commented_zip)

        # Weak ETag is refused fail-closed.
        with pytest.raises(WeakRevisionError):
            observe_remote_affine_problem(
                {
                    "allowed_hosts": ["127.0.0.1"],
                    "archive_format": "zip",
                    "probe_strategy": "exact_minimal",
                    "require_strong_etag": True,
                    "schema": REMOTE_AUDIT_REQUEST_SCHEMA,
                    "section_id": "p.json",
                    "url": server.url_for("/weak.zip"),
                }
            )

    # Auditor rejects forged receipt_digest and float smuggling fail-closed.
    forged_verdict = {
        "ambient_width": 8,
        "belnap_status": "true",
        "decoded_control_word": [],
        "epistemic_status": "WITNESS_GROUNDED",
        "exact_q_evidence": {
            "clause_to_var_ratio": {"den": 1, "num": 1},
            "core_clause_ratio": {"den": 1, "num": 1},
            "proof_step_retention_ratio": {"den": 1, "num": 1},
            "quotient_compression_ratio": {"den": 2, "num": 1},
            "schema": "ifs.exact-q-structural-evidence.v1",
        },
        "problem_id": "forged",
        "proof_format": "lrat",
        "proof_steps": 4,
        "quotient_dimension": 4,
        "receipt_digest": "a" * 64,
        "schema": CERTIFIED_VERDICT_SCHEMA,
        "verdict": "UNSAT",
        "verified": True,
        "vl64_micro_proof_sha256": "b" * 64,
        "vl64_receipt": {"format": "lrat", "verified": True},
    }
    with pytest.raises(ValueError, match="receipt_digest mismatch"):
        audit_certified_reachability_verdict(forged_verdict)

    # Confirm seal_capability_envelope round-trip stays clean on meta envelopes.
    meta_env = build_meta_strategy_envelope(
        MetaStrategySpec("1.0.0", "static-shortest-hop", "coarse_64k", ("zero_float",)),
        vl_repo_root=VL_ROOT,
    )
    assert verify_envelope_sha256(seal_capability_envelope(meta_env)) is True
    assert CompoundingMetaLoopEngine(workspace_root=WORKSPACE_ROOT, vl_repo_root=VL_ROOT) is not None
