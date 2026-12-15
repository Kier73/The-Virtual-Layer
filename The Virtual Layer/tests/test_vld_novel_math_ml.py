"""Tests for Authentic Novel Mathematics & ML Advancements (Lean 4.36.0 + Real EG2 Weights)."""

from __future__ import annotations

from pathlib import Path
import pytest

from adapters.ecosystem_bridge.vld_novel_math_ml import (
    brute_force_optimal_ternary_8,
    exact_optimal_fwht_ternary_quantize,
    exact_optimal_ternary_quantize_int,
    fwht_ternary_reconstruct_int,
    run_vld_novel_math_ml_verification,
    sylvester_fwht_int,
)


def test_vld_novel_math_ml_lean436_theorems_and_real_eg2_empirical() -> None:
    receipt_path = Path(__file__).resolve().parents[1] / "receipts" / "vld_novel_math_ml_receipt.json"
    res = run_vld_novel_math_ml_verification(receipt_path=receipt_path)
    assert res["ok"] is True
    assert res["lean_certificate"]["verified"] is True
    assert res["lean_certificate"]["zero_sorry_verified"] is True
    assert res["lean_certificate"]["axioms_clean"] is True
    assert len(res["lean_certificate"]["required_theorems"]) == 10
    assert "hfwht_pow2_parseval" in res["lean_certificate"]["required_theorems"]
    assert "hfwht_pow2_involution" in res["lean_certificate"]["required_theorems"]
    assert "hfwht_pow2_distortion_equiv" in res["lean_certificate"]["required_theorems"]
    assert res["dual_audit"]["dual_auditor_parity"] is True

    emp = res["empirical_real_eg2"]
    assert emp["blocks_tested"] == 128
    assert emp["bf8_exhaustive_exact_matches"] == emp["bf8_blocks_checked"] == 16
    assert emp["opt_strictly_lower_total_mse_than_fwht_heur"] is True
    assert emp["opt_strictly_lower_total_mse_than_unrot"] is True
    assert emp["outlier_spike_fwht_opt_wins"] is True
    assert emp["ieee754_f32_revocation_forgetting_witness"] is True
    assert emp["exact_int_revocation_zero_forgetting"] is True


def test_exact_optimal_ternary_edge_cases_and_brute_force_parity() -> None:
    # Edge 1: all-zero vector
    trits0, alpha0, k0 = exact_optimal_ternary_quantize_int([0] * 8)
    assert trits0 == [0] * 8 and alpha0 == 0 and k0 == 0

    # Edge 2: non-power-of-two FWHT fails closed
    with pytest.raises(ValueError, match="power of 2"):
        sylvester_fwht_int([1, 2, 3])

    # Edge 3: exhaustive 3^8 - 1 brute-force parity across adversarial signed/sparse/negative vectors
    test_vectors = [
        [-100, -90, -80, -1, -1, -1, -1, -1],
        [50000, 1, -1, 0, 0, 0, 0, 0],
        [1000, -1000, 1000, -1000, 1000, -1000, 1000, -1000],
        [17, -42, 300, -19, 0, 88, -120, 5],
        [-7, -7, -7, -7, -7, -7, -7, -7],
    ]
    for vec in test_vectors:
        u = sylvester_fwht_int(vec)
        # Verify exact Parseval isometry ||H_8 x||^2 = 8 ||x||^2
        assert sum(y * y for y in u) == 8 * sum(x * x for x in vec)
        trits, alpha, k_best = exact_optimal_ternary_quantize_int(u)
        dot = sum(u[i] * trits[i] for i in range(8))
        bf_num, bf_den = brute_force_optimal_ternary_8(u)
        assert bf_den * (dot * dot) == k_best * bf_num

    # Edge 4: multi-block roundtrip preserves sign and bounded distortion
    w32 = [10000, -5000, 2500, -1250] * 8
    trits32, scales32, ks32 = exact_optimal_fwht_ternary_quantize(w32, block_size=32)
    rec32 = fwht_ternary_reconstruct_int(trits32, scales32, block_size=32)
    assert len(rec32) == 32
    assert ks32[0] > 0
    assert sum((a - b) ** 2 for a, b in zip(w32, rec32)) < sum(a * a for a in w32)
