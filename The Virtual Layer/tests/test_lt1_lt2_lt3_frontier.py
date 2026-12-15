"""Comprehensive Verification Suite for Long-Term Frontier Goals LT-1, LT-2, and LT-3,
plus self-hosting `VLCodingAgentSwarm` dogfooding on the new LT modules.
"""

from __future__ import annotations

import hashlib

import pytest
from vl.canonical import validate_canonical_metadata_v1

from adapters.ecosystem_bridge.coding_agent_swarm import (
    WORKSPACE_ROOT,
    VLCodingAgentSwarm,
)
from adapters.ecosystem_bridge.lt1_web_virtual_ground import (
    LT1WebGroundError,
    PinnedWebShardTransport,
    build_synthetic_web_law_stream,
    run_lt1_web_virtual_ground_pipeline,
)
from adapters.ecosystem_bridge.lt2_fpfree_silicon import (
    LT2SiliconError,
    pack_ternary_weights,
    q16_mul_tie_even_py,
    run_lt2_fpfree_silicon_verification,
    sylvester_fwht8_py,
    ternary_mac8_py,
)
from adapters.ecosystem_bridge.lt3_proof_carrying_intelligence import (
    LT3ProofError,
    certify_or_witness_claim,
    run_lt3_proof_carrying_intelligence_bundle,
    verify_lean4_certificate,
)

# ============================================================================
# LT-1: The Web as One Addressable, Verifiable Computer
# ============================================================================


def test_lt1_web_virtual_ground_end_to_end_and_http_412_drift() -> None:
    receipt = run_lt1_web_virtual_ground_pipeline()
    validate_canonical_metadata_v1(receipt)

    assert receipt["law_family"] == "lcg"
    assert receipt["law_verdict"] == "GROUND"
    assert receipt["total_remote_bytes"] == 8192
    assert receipt["observed_bytes"] == 96
    assert receipt["virtualization_ratio_x"] >= 80
    assert receipt["all_unobserved_probes_exact"] is True
    assert len(receipt["probe_results"]) == 4
    assert all(p["exact_match"] is True for p in receipt["probe_results"])
    assert receipt["etag_drift_http_412_refused"] is True
    assert receipt["etag_drift_error_type"] == "SourceChangedError"
    assert receipt["strong_etag_initial"] != receipt["strong_etag_after_1b_mutation"]
    assert receipt["peer_sheaf_initial_h1"] is True
    assert receipt["quarantined_peers"] == ["peer-byzantine-3"]
    assert receipt["admitted_peers"] == ["peer-honest-0", "peer-honest-1", "peer-honest-2"]
    assert receipt["peer_sheaf_post_quarantine_h1"] is False
    assert receipt["dual_audit"]["dual_auditor_parity"] is True


def test_lt1_all_honest_peers_converge_zero_h1() -> None:
    receipt = run_lt1_web_virtual_ground_pipeline(poison_peer_id=None)
    validate_canonical_metadata_v1(receipt)

    assert receipt["peer_sheaf_initial_h1"] is False
    assert receipt["quarantined_peers"] == []
    assert receipt["admitted_peers"] == ["peer-honest-0", "peer-honest-1", "peer-honest-2"]
    assert receipt["peer_sheaf_post_quarantine_h1"] is False
    assert receipt["etag_drift_http_412_refused"] is True


def test_lt1_edge_cases_and_fail_closed_validation() -> None:
    with pytest.raises(LT1WebGroundError, match="even"):
        run_lt1_web_virtual_ground_pipeline(payload=b"\x01\x02\x03")

    with pytest.raises(LT1WebGroundError, match="out of bounds"):
        run_lt1_web_virtual_ground_pipeline(probe_coordinates=(999999,))

    raw = build_synthetic_web_law_stream(num_records=64)
    transport = PinnedWebShardTransport(raw)
    with pytest.raises(IndexError):
        transport.mutate_byte(len(raw))

    resp_416 = transport.request(
        "GET",
        "https://weights.vl-ground.example/shards/test.bin",
        {"Range": f"bytes={len(raw)}-{len(raw) + 10}"},
        5.0,
        1024,
    )
    assert resp_416.status == 416

    # Open-ended RFC 9110 Range: bytes=0- -> 206; malformed Range -> 400
    resp_open = transport.request(
        "GET",
        "https://weights.vl-ground.example/shards/test.bin",
        {"Range": "bytes=0-"},
        5.0,
        1024,
    )
    assert resp_open.status == 206
    assert len(resp_open.body) == len(raw)

    resp_bad = transport.request(
        "GET",
        "https://weights.vl-ground.example/shards/test.bin",
        {"Range": "bytes=abc-def"},
        5.0,
        1024,
    )
    assert resp_bad.status == 400


def test_lt1_custom_url_byzantine_tie_majority_and_high_entropy_refusal() -> None:
    # 1. Custom HTTPS URL host is dynamically allowlisted
    receipt = run_lt1_web_virtual_ground_pipeline(
        url="https://datasets.other.org/shards/custom_lcg.bin",
        poison_peer_id=None,
    )
    assert len(receipt["source_id"]) == 64
    assert receipt["all_unobserved_probes_exact"] is True

    # 2. 50/50 Byzantine tie fails closed
    with pytest.raises(LT1WebGroundError, match="strict honest majority"):
        run_lt1_web_virtual_ground_pipeline(
            honest_peer_count=2,
            byzantine_peer_ids=("peer-byz-0", "peer-byz-1"),
        )

    # 3. Byzantine majority cannot override locally verified StructuralMemory certificate
    with pytest.raises(LT1WebGroundError, match="disagrees with locally verified"):
        run_lt1_web_virtual_ground_pipeline(
            honest_peer_count=1,
            byzantine_peer_ids=("peer-byz-0", "peer-byz-1"),
        )

    # 4. High-entropy uncertifiable stream is refused fail-closed by StructuralMemoryRegistry (TAPE verdict)
    high_entropy = b"".join(hashlib.sha256(i.to_bytes(4, "little")).digest() for i in range(64))
    with pytest.raises(Exception, match="TAPE"):
        run_lt1_web_virtual_ground_pipeline(payload=high_entropy)


# ============================================================================
# LT-2: Floating-Point-Free Silicon (FWHT + Ternary + Q16.16 + 16 KiB 2I LUT)
# ============================================================================


def test_lt2_fpfree_silicon_three_substrate_parity_and_zero_float_audit() -> None:
    report = run_lt2_fpfree_silicon_verification()
    validate_canonical_metadata_v1(report)

    assert report["cayley_lut_bytes"] == 16384
    assert report["fwht_involution_exact"] is True
    assert report["rtl_audit"]["rtl_zero_float"] is True
    assert report["rtl_audit"]["fwht_and_ternary_multiplier_free"] is True
    assert report["c11_binary_audit"]["fp_compute_count"] == 0
    assert report["c11_binary_audit"]["libm_linked"] is False
    assert report["c11_binary_audit"]["zero_float_binary_verified"] is True
    assert report["all_three_identical"] is True
    assert (
        report["substrate_digests"]["python"]
        == report["substrate_digests"]["c11"]
        == report["substrate_digests"]["verilog_rtl"]
    )
    assert report["rtl_non_abelian_2i_verified"] is True
    assert report["rtl_sticky_trap_verified"] is True
    assert report["dual_audit"]["dual_auditor_parity"] is True


def test_lt2_fwht8_involution_and_ternary_edge_cases() -> None:
    vec = [-13, 29, -47, 71, -101, 137, -193, 251]
    y = sylvester_fwht8_py(vec)
    y2 = sylvester_fwht8_py(y)
    assert y2 == [8 * v for v in vec]

    with pytest.raises(LT2SiliconError, match="Ternary weight"):
        pack_ternary_weights([1, 0, -1, 2, 0, 0, 0, 0])

    # Saturation check on ternary MAC
    wp_all_pos = pack_ternary_weights([1, 1, 1, 1, 1, 1, 1, 1])
    assert ternary_mac8_py([0x40000000] * 8, wp_all_pos) == 0x7FFFFFFF
    wp_all_neg = pack_ternary_weights([-1, -1, -1, -1, -1, -1, -1, -1])
    assert ternary_mac8_py([0x40000000] * 8, wp_all_neg) == -0x80000000

    # Q16.16 ties-to-even boundary check
    assert q16_mul_tie_even_py(1, 32768) == 0
    assert q16_mul_tie_even_py(3, 32768) == 2
    assert q16_mul_tie_even_py(-3, 32768) == -2


def test_lt2_int32_min_three_substrate_parity_and_exact_algebraic_checks() -> None:
    extreme_vecs = [
        {
            "name": "int32_min_extreme_trap_at_idx0",
            "x": [-2147483648, 2147483647, -2147483648, 0, -1, 1, -2147483648, 2147483647],
            "weights": [-1, 1, -1, 1, -1, 1, -1, 1],
            "scale_q16": -2147483648,
            "istar_a": 122,
            "istar_b": 5,
        },
        {
            "name": "unrelated_non_swapped_pair_0",
            "x": [-2147483648, 0, 0, 0, 0, 0, 0, 0],
            "weights": [-1, 0, 0, 0, 0, 0, 0, 0],
            "scale_q16": 65536,
            "istar_a": 0,
            "istar_b": 1,
        },
        {
            "name": "unrelated_non_swapped_pair_1",
            "x": [0, -2147483648, 0, 0, 0, 0, 0, 0],
            "weights": [0, -1, 0, 0, 0, 0, 0, 0],
            "scale_q16": -65536,
            "istar_a": 0,
            "istar_b": 2,
        },
    ]
    report = run_lt2_fpfree_silicon_verification(vectors=extreme_vecs)
    assert report["all_three_identical"] is True
    assert report["c11_binary_audit"]["zero_float_binary_verified"] is True
    # Trap at index 0 is detected regardless of vector position
    assert report["rtl_sticky_trap_verified"] is True
    # No swapped (a,b)/(b,a) pair was supplied -> must NOT falsely claim non-Abelian verification
    assert report["rtl_non_abelian_2i_verified"] is False


# ============================================================================
# LT-3: Proof-Carrying Intelligence (Live Lean 4.36.0 + VL-Math)
# ============================================================================


def test_lt3_proof_carrying_intelligence_lean436_bundle() -> None:
    report = run_lt3_proof_carrying_intelligence_bundle()
    validate_canonical_metadata_v1(report)

    assert "4.36.0" in report["lean_version"]
    assert report["vlmath_all_lean_contracts_verified"] is True
    assert report["all_proved_verified"] is True
    assert report["all_refutations_verified"] is True
    assert report["dual_audit"]["dual_auditor_parity"] is True

    for key in (
        "fwht8_involution",
        "binary_affine_quotient",
        "observation_continuity",
        "vlmath_core_olean_bridge",
    ):
        claim = report["claims"][key]
        assert claim["status"] == "PROVED"
        assert claim["lean_verification"]["verified"] is True
        assert claim["lean_verification"]["zero_sorry_verified"] is True
        assert claim["lean_verification"]["axioms_clean"] is True

    assert report["claims"]["vlmath_core_olean_bridge"]["imported_olean_modules"] == [
        "VLMath.Core.Observer",
        "VLMath.Core.Action",
    ]

    for key in ("weak_etag_reuse_without_opt_in", "corrupted_quotient_commutation"):
        claim = report["claims"][key]
        assert claim["status"] == "REFUSED_WITH_WITNESS"
        assert "Missing" in claim["missing_premise"]
        assert claim["lean_refutation_verification"]["verified"] is True
        assert claim["lean_refutation_verification"]["zero_sorry_verified"] is True
        assert claim["lean_refutation_verification"]["axioms_clean"] is True


def test_lt3_negative_sorry_and_custom_axiom_rejected_fail_closed() -> None:
    bad_sorry_src = """\
theorem bogus_claim : (1 : Nat) = 2 := by
  sorry
"""
    # 1. Static pre-kernel gate rejects `sorry` immediately
    with pytest.raises(LT3ProofError, match="Forbidden Lean tokens"):
        verify_lean4_certificate(bad_sorry_src, ("bogus_claim",))

    # 2. Even if static check is bypassed, Lean 4.36.0 `#print axioms` catches `sorryAx`!
    res = verify_lean4_certificate(bad_sorry_src, ("bogus_claim",), allow_static_check_bypass=True)
    assert res["verified"] is False
    assert res["zero_sorry_verified"] is False
    assert res["axioms_clean"] is False
    assert any("sorryAx" in d for d in res["disallowed_axioms"])

    # 3. Custom `axiom` is also rejected fail-closed
    bad_axiom_src = """\
axiom fake_world : False
theorem bogus_from_axiom : (1 : Nat) = 2 := False.elim fake_world
"""
    with pytest.raises(LT3ProofError, match="Forbidden Lean tokens"):
        verify_lean4_certificate(bad_axiom_src, ("bogus_from_axiom",))

    res_ax = verify_lean4_certificate(
        bad_axiom_src, ("bogus_from_axiom",), allow_static_check_bypass=True
    )
    assert res_ax["verified"] is False
    assert res_ax["axioms_clean"] is False
    assert any("fake_world" in d for d in res_ax["disallowed_axioms"])


def test_lt3_unknown_claim_refuses_fail_closed() -> None:
    with pytest.raises(LT3ProofError, match="Unknown LT-3 claim_kind"):
        certify_or_witness_claim("nonexistent_claim")


def test_lt3_nested_comments_and_theorem_identifier_injection_hardening() -> None:
    # Nested Lean 4 block comment containing 'sorry' is valid Lean and must verify cleanly
    nested_src = """\
/- outer comment /- inner comment -/ sorry still commented out -/
theorem nested_comment_ok : (2 + 2 : Nat) = 4 := rfl
"""
    res = verify_lean4_certificate(nested_src, ("nested_comment_ok",))
    assert res["verified"] is True
    assert res["zero_sorry_verified"] is True
    assert res["axioms_clean"] is True

    # Newline / directive injection in required_theorems must fail closed before kernel execution
    with pytest.raises(LT3ProofError, match="Invalid Lean theorem identifier"):
        verify_lean4_certificate(
            "theorem ok_thm : (1 : Nat) = 1 := rfl\n",
            ('ok_thm\n#eval IO.println "injected"',),
        )


# ============================================================================
# Self-Hosting Dogfood: VLCodingAgentSwarm on LT-1, LT-2, LT-3 Modules
# ============================================================================


def test_lt_dogfood_vl_coding_agent_swarm_on_lt1_lt2_lt3() -> None:
    swarm = VLCodingAgentSwarm()
    lt_targets = [
        WORKSPACE_ROOT / "adapters" / "ecosystem_bridge" / "lt1_web_virtual_ground.py",
        WORKSPACE_ROOT / "adapters" / "ecosystem_bridge" / "lt2_fpfree_silicon.py",
        WORKSPACE_ROOT / "adapters" / "ecosystem_bridge" / "lt3_proof_carrying_intelligence.py",
    ]
    res = swarm.run_coding_review(
        target_files=lt_targets,
        test_paths=(),
        capability_id="vl.coding.swarm.lt_frontier.v1",
        nonce=1,
        epoch=1,
        run_pytest=False,
    )
    validate_canonical_metadata_v1(res)
    assert res["status"] == "COMMITTED"
    assert res["h1_nonzero"] is False
    assert res["dissenting_agents"] == []
    assert res["dual_audit"]["dual_auditor_parity"] is True
