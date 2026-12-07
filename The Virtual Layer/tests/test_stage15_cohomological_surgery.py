"""Stage 15 Pillar 1 tests — H^1-Driven Cohomological Neural Weight Surgery."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import safetensors
import torch

from adapters.intelligence import IntelligenceError, SafetensorsRangeReader
from adapters.intelligence.cohomological_surgery import (
    COHOMOLOGICAL_SURGERY_REQUIRED_KEYS,
    COHOMOLOGICAL_SURGERY_SCHEMA,
    CohomologicalWeightSurgeon,
    DomainContrastiveBatch,
    evaluate_domain_cosine_separation,
    naive_average_specialists,
    verify_cohomological_surgery_receipt,
)
from adapters.intelligence.procedural_safetensors import OnlineSafetensorsExpander


def _make_domain_contrastive_data(
    *,
    d_in: int,
    active_slice: slice,
    overlap_slice: slice,
    polarity: float,
    n_samples: int = 16,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a structured contrastive domain `(queries, positives, negatives, overlap_probes)`.

    Each domain has a distinct semantic subspace `active_slice` plus a shared `overlap_slice`
    whose semantic polarity (`+1.0` vs `-1.0`) creates a genuine overlap conflict when specialists
    are trained independently.
    """
    rng = np.random.default_rng(seed)
    n_classes = 4
    d_active = active_slice.stop - active_slice.start
    d_ov = overlap_slice.stop - overlap_slice.start

    # Orthonormal class prototypes in active_slice
    raw_proto = rng.standard_normal((n_classes, d_active))
    q_proto, _ = np.linalg.qr(raw_proto.T)
    protos = q_proto.T[:n_classes]  # [4, d_active]

    queries = np.zeros((n_samples, d_in), dtype=np.float64)
    positives = np.zeros((n_samples, d_in), dtype=np.float64)
    negatives = np.zeros((n_samples, 3, d_in), dtype=np.float64)

    for i in range(n_samples):
        cls = i % n_classes
        base_q = np.zeros(d_in, dtype=np.float64)
        base_q[active_slice] = protos[cls] + 0.08 * rng.standard_normal(d_active)
        base_q[overlap_slice] = polarity * (0.4 + 0.05 * rng.standard_normal(d_ov))
        queries[i] = base_q

        # Positive is a rotated/shifted transformation in the domain's active subspace
        # (requiring the LoRA adapter to align queries -> positives, not just identity W0)
        pos_cls = (cls + 1) % n_classes
        base_p = np.zeros(d_in, dtype=np.float64)
        base_p[active_slice] = protos[pos_cls] + 0.08 * rng.standard_normal(d_active)
        base_p[overlap_slice] = polarity * (0.4 + 0.05 * rng.standard_normal(d_ov))
        positives[i] = base_p

        neg_idx = 0
        for other in range(n_classes):
            if other == pos_cls:
                continue
            base_n = np.zeros(d_in, dtype=np.float64)
            base_n[active_slice] = protos[other] + 0.08 * rng.standard_normal(d_active)
            base_n[overlap_slice] = -polarity * (0.3 + 0.05 * rng.standard_normal(d_ov))
            negatives[i, neg_idx] = base_n
            neg_idx += 1

    # Overlap probes live primarily in the shared overlap subspace
    rng_ov = np.random.default_rng(999)
    overlap_probes = np.zeros((8, d_in), dtype=np.float64)
    overlap_probes[:, overlap_slice] = rng_ov.standard_normal((8, d_ov))
    overlap_probes[:, active_slice] = 0.05 * rng_ov.standard_normal((8, d_active))
    return queries, positives, negatives, overlap_probes


# ============================================================================
# 1. Coherent Specialists: H^1 == 0, Zero Unnecessary Rank Growth, Clean Merge
# ============================================================================


def test_coherent_specialists_h1_zero_no_rank_expansion(tmp_path: Path) -> None:
    d_in, d_out, rank = 24, 24, 3
    rng = np.random.default_rng(101)
    base_w = np.eye(d_out, d_in, dtype=np.float64)

    a0 = rng.standard_normal((rank, d_in)) * 0.25
    b0 = rng.standard_normal((d_out, rank)) * 0.25

    # Gauge-rotated equivalent specialist: Q orthogonal -> (B0 Q^T)(Q A0) == B0 A0 identically!
    q_orth, _ = np.linalg.qr(rng.standard_normal((rank, rank)))
    a1 = q_orth @ a0
    b1 = b0 @ q_orth.T

    spec0 = OnlineSafetensorsExpander(
        d_in=d_in, d_out=d_out, rank=rank, alpha=6.0,
        specialist_id="coh_spec_0", base_weight=base_w, lora_a=a0, lora_b=b0,
    )
    spec1 = OnlineSafetensorsExpander(
        d_in=d_in, d_out=d_out, rank=rank, alpha=6.0,
        specialist_id="coh_spec_1", base_weight=base_w, lora_a=a1, lora_b=b1,
    )

    overlap_probes = rng.standard_normal((10, d_in))
    surgeon = CohomologicalWeightSurgeon(coherence_tol=0.02)
    res = surgeon.perform_surgery(
        [spec0, spec1],
        overlap_probes,
        surgery_id="coherent-merge-001",
    )

    assert res.h1_before == 0
    assert res.h1_after == 0
    assert res.coherent is True
    assert res.rank_expanded is False
    assert res.rank_before == rank
    assert res.rank_after == rank
    assert res.delta_r == 0
    assert res.witness_basis is None
    assert res.cohomology_before.obstruction_witness_y is None
    assert res.cohomology_after.obstruction_witness_y is None

    # Merged model reproduces specialist predictions on overlap probes accurately
    e_merged = res.merged_expander.embed(overlap_probes)
    e_spec0 = spec0.embed(overlap_probes)
    cos_sim = np.sum(e_merged.astype(np.float64) * e_spec0.astype(np.float64), axis=-1)
    assert float(np.min(cos_sim)) > 0.9999

    # Receipt & BF16 safetensors verified
    ok, errs = verify_cohomological_surgery_receipt(res.receipt)
    assert ok, errs
    assert res.receipt["h1_before"] == 0
    assert res.receipt["h1_after"] == 0
    assert res.receipt["coherent"] is True
    assert res.receipt["rank_expanded"] is False
    assert res.receipt["witness_nonzero"] is False

    st_path = tmp_path / "coherent_merged.safetensors"
    st_path.write_bytes(res.safetensors_bytes)
    with safetensors.safe_open(str(st_path), framework="pt") as sf:
        assert sf.metadata()["vl_rank_expanded"] == "false"
        assert sf.get_tensor("coherent-merge-001_merged.lora_A").dtype == torch.bfloat16


# ============================================================================
# 2. Conflicting Specialists: H^1 > 0 -> Fredholm Witness -> Surgical Rank
#    Expansion -> H^1 == 0 & Zero Catastrophic Forgetting (Beating Naive Avg)
# ============================================================================


def test_conflicting_specialists_witness_surgery_beats_naive_averaging(tmp_path: Path) -> None:
    d_in, d_out, rank = 32, 32, 3
    base_w = np.eye(d_out, d_in, dtype=np.float64)

    # Two distinct semantic domains sharing an overlap subspace with opposite polarity
    q0, p0, n0, ov_probes = _make_domain_contrastive_data(
        d_in=d_in, active_slice=slice(0, 12), overlap_slice=slice(24, 32), polarity=+1.0, seed=11
    )
    q1, p1, n1, _ = _make_domain_contrastive_data(
        d_in=d_in, active_slice=slice(12, 24), overlap_slice=slice(24, 32), polarity=-1.0, seed=22
    )

    # Construct two specialists trained on their respective domains + opposite overlap polarity
    spec0 = OnlineSafetensorsExpander(
        d_in=d_in, d_out=d_out, rank=rank, alpha=6.0,
        specialist_id="spec_domain_0", base_weight=base_w, learning_rate=0.08, seed=101,
    )
    spec1 = OnlineSafetensorsExpander(
        d_in=d_in, d_out=d_out, rank=rank, alpha=6.0,
        specialist_id="spec_domain_1", base_weight=base_w, learning_rate=0.08, seed=202,
    )

    # Train each specialist independently on its own domain
    for _ in range(45):
        spec0.train_step(q0, p0, n0)
        spec1.train_step(q1, p1, n1)

    # Amplify opposite semantic polarity on the shared overlap subspace (dims 24..32)
    # so the two specialists genuinely contradict each other on overlap_probes
    ov_dir = np.zeros(d_in, dtype=np.float64)
    ov_dir[24:32] = 1.0 / np.sqrt(8.0)
    spec0.lora_a[0] = ov_dir.copy()
    spec0.lora_b[24:32, 0] = +1.8
    spec1.lora_a[0] = ov_dir.copy()
    spec1.lora_b[24:32, 0] = -1.8

    # Verify specialists genuinely conflict on overlap probes before surgery
    e0_ov = spec0.embed(ov_probes).astype(np.float64)
    e1_ov = spec1.embed(ov_probes).astype(np.float64)
    max_raw_diff = float(np.max(np.linalg.norm(e0_ov - e1_ov, axis=-1)))
    assert max_raw_diff > 0.5, f"Expected strong overlap conflict, got {max_raw_diff}"

    # Baseline: naive linear LoRA averaging
    naive_merged = naive_average_specialists([spec0, spec1])
    naive_d0 = evaluate_domain_cosine_separation(naive_merged, q0, p0, n0)
    naive_d1 = evaluate_domain_cosine_separation(naive_merged, q1, p1, n1)

    # Execute H^1-driven cohomological weight surgery
    surgeon = CohomologicalWeightSurgeon(
        coherence_tol=0.05,
        default_delta_r=4,
        fine_tune_steps=90,
        fine_tune_lr=0.07,
        seed=1501,
    )
    batches = [
        DomainContrastiveBatch("domain_0", q0, p0, n0),
        DomainContrastiveBatch("domain_1", q1, p1, n1),
    ]
    res = surgeon.perform_surgery(
        [spec0, spec1],
        ov_probes,
        domain_batches=batches,
        surgery_id="conflict-surgery-001",
    )

    # 1. Exact-Q cohomology obstruction & Fredholm witness verified BEFORE surgery
    assert res.h1_before > 0
    assert res.cohomology_before.coherent is False
    y_wit = res.cohomology_before.obstruction_witness_y
    assert y_wit is not None
    assert all(isinstance(v, Fraction) for v in y_wit)
    assert any(v != 0 for v in y_wit)
    assert res.cohomology_before.delta0_transpose_y_is_zero is True
    assert res.cohomology_before.witness_inner_product != 0

    # 2. Surgical rank expansion along orthogonal witness subspace
    assert res.rank_expanded is True
    assert res.rank_before == rank
    assert res.rank_after == rank + 4
    assert res.delta_r == 4
    assert res.witness_basis is not None
    assert res.witness_basis.shape == (4, d_in)
    # Witness basis rows are orthonormal
    gram = res.witness_basis @ res.witness_basis.T
    np.testing.assert_allclose(gram, np.eye(4), atol=1e-9)

    # 3. Post-surgery sheaf reaches H^1 == 0!
    assert res.h1_after == 0
    assert res.coherent is True
    assert res.cohomology_after.coherent is True
    assert res.cohomology_after.obstruction_witness_y is None

    # 4. Zero catastrophic forgetting: BOTH domains preserved & strictly beating naive averaging!
    surg_d0 = res.domain_metrics["domain_0"]
    surg_d1 = res.domain_metrics["domain_1"]

    assert surg_d0["cosine_separation"] > 0.70, f"Domain 0 forgetting: {surg_d0}"
    assert surg_d1["cosine_separation"] > 0.70, f"Domain 1 forgetting: {surg_d1}"
    assert surg_d0["loss"] < naive_d0["loss"], f"Surgery did not beat naive on D0: {surg_d0} vs {naive_d0}"
    assert surg_d1["loss"] < naive_d1["loss"], f"Surgery did not beat naive on D1: {surg_d1} vs {naive_d1}"
    assert surg_d0["cosine_separation"] > naive_d0["cosine_separation"]
    assert surg_d1["cosine_separation"] > naive_d1["cosine_separation"]

    # 5. Valid BF16 .safetensors binary verified by BOTH SafetensorsRangeReader & safetensors.safe_open
    reader = SafetensorsRangeReader(res.safetensors_bytes)
    pfx = "conflict-surgery-001_merged"
    assert reader.tensors[f"{pfx}.lora_A"]["dtype"] == "BF16"
    assert reader.tensors[f"{pfx}.lora_A"]["shape"] == (rank + 4, d_in)
    assert reader.tensors[f"{pfx}.lora_B"]["dtype"] == "BF16"
    assert reader.tensors[f"{pfx}.lora_B"]["shape"] == (d_out, rank + 4)

    st_path = tmp_path / "surgical_expanded.safetensors"
    st_path.write_bytes(res.safetensors_bytes)
    with safetensors.safe_open(str(st_path), framework="pt") as sf:
        meta = sf.metadata()
        assert meta["vl_schema"] == COHOMOLOGICAL_SURGERY_SCHEMA
        assert meta["vl_rank_expanded"] == "true"
        assert meta["vl_rank_before"] == str(rank)
        assert meta["vl_rank_after"] == str(rank + 4)
        t_a = sf.get_tensor(f"{pfx}.lora_A")
        t_b = sf.get_tensor(f"{pfx}.lora_B")
        assert t_a.dtype == torch.bfloat16
        assert t_b.dtype == torch.bfloat16
        np.testing.assert_array_equal(t_a.to(torch.float32).numpy(), reader.read_tensor(f"{pfx}.lora_A"))
        np.testing.assert_array_equal(t_b.to(torch.float32).numpy(), reader.read_tensor(f"{pfx}.lora_B"))

    # 6. Tamper-proof canonical zero-float receipt (`vl.cohomological-surgery.v1`)
    ok, errs = verify_cohomological_surgery_receipt(res.receipt)
    assert ok, errs
    assert set(res.receipt.keys()) == COHOMOLOGICAL_SURGERY_REQUIRED_KEYS
    assert res.receipt["h1_before"] == res.h1_before
    assert res.receipt["h1_after"] == 0
    assert res.receipt["coherent"] is True
    assert res.receipt["rank_expanded"] is True
    assert res.receipt["witness_nonzero"] is True

    # Tamper controls fail closed
    tampered = dict(res.receipt)
    tampered["rank_after"] = rank + 5
    ok_t, errs_t = verify_cohomological_surgery_receipt(tampered)
    assert not ok_t and any("receipt_digest" in e for e in errs_t)

    float_injected = dict(res.receipt)
    float_injected["max_discrepancy_before_ppm"] = 123.45
    ok_f, errs_f = verify_cohomological_surgery_receipt(float_injected)
    assert not ok_f and any("zero-float" in e for e in errs_f)

    extra_key = dict(res.receipt)
    extra_key["rogue"] = 1
    ok_e, _ = verify_cohomological_surgery_receipt(extra_key)
    assert not ok_e


# ============================================================================
# 3. Tuple `(lora_A, lora_B)` Interface, K=3 Triangle Cycle & Determinism
# ============================================================================


def test_tuple_interface_three_specialists_cycle_and_determinism() -> None:
    d_in, d_out, rank = 16, 16, 2
    rng = np.random.default_rng(77)

    a0 = rng.standard_normal((rank, d_in)) * 0.3
    b0 = rng.standard_normal((d_out, rank)) * 0.5
    a1 = a0.copy()
    b1 = -b0.copy()  # Opposite polarity vs specialist 0
    a2 = rng.standard_normal((rank, d_in)) * 0.3
    b2 = rng.standard_normal((d_out, rank)) * 0.5

    ov_map = {
        (0, 1): rng.standard_normal((6, d_in)),
        (1, 2): rng.standard_normal((6, d_in)),
        (0, 2): rng.standard_normal((6, d_in)),
    }

    surgeon = CohomologicalWeightSurgeon(coherence_tol=0.05, default_delta_r=2, seed=1501)
    res1 = surgeon.perform_surgery([(a0, b0), (a1, b1), (a2, b2)], ov_map, surgery_id="tri-cycle-01")
    res2 = surgeon.perform_surgery([(a0, b0), (a1, b1), (a2, b2)], ov_map, surgery_id="tri-cycle-01")

    assert res1.h1_before > 0
    assert res1.h1_after == 0
    assert res1.rank_expanded is True
    assert res1.rank_after == rank + 2
    assert res1.receipt["specialist_count"] == 3

    # Exact bit-for-bit determinism across runs
    assert res1.receipt["receipt_digest"] == res2.receipt["receipt_digest"]
    assert res1.receipt["safetensors_sha256"] == res2.receipt["safetensors_sha256"]
    assert res1.safetensors_bytes == res2.safetensors_bytes

    ok, errs = verify_cohomological_surgery_receipt(res1.receipt)
    assert ok, errs


def test_fail_closed_guardrails() -> None:
    surgeon = CohomologicalWeightSurgeon()
    rng = np.random.default_rng(5)
    sp0 = OnlineSafetensorsExpander(d_in=12, d_out=12, rank=2, seed=1)
    sp1 = OnlineSafetensorsExpander(d_in=16, d_out=16, rank=2, seed=2)

    with pytest.raises(IntelligenceError, match="K >= 2"):
        surgeon.perform_surgery([sp0], rng.standard_normal((4, 12)))

    with pytest.raises(IntelligenceError, match="dims"):
        surgeon.perform_surgery([sp0, sp1], rng.standard_normal((4, 12)))

    with pytest.raises(IntelligenceError, match="delta_r"):
        surgeon.perform_surgery([sp0, sp0], rng.standard_normal((4, 12)), delta_r=0)
