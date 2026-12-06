"""Stage 13 Pillar 1 tests — Procedural In-Motion Safetensors Manifold & Online Trainer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import safetensors
import torch

from adapters.intelligence import IntelligenceError, SafetensorsRangeReader
from adapters.intelligence.procedural_safetensors import (
    EG2_EXPANSION_REQUIRED_KEYS,
    EG2_EXPANSION_SCHEMA,
    OnlineSafetensorsExpander,
    ProceduralSafetensorsSpaceMount,
    bf16_u16_to_f32,
    build_eg2_expansion_receipt,
    f32_to_bf16_u16,
    gemma_unit_offset_rms_norm,
    pack_bf16_safetensors,
    verify_eg2_expansion_receipt,
)
from adapters.intelligence.weight_store import (
    ExternalBusSafetensorsWeightProvider,
    synthesize_procedural_model_genome,
)
from vl.external_bus import ExternalMemoryBus


# ============================================================================
# (a) IEEE-754 RNE BF16 & Safetensors Binary Round-Trip
# ============================================================================


def test_f32_to_bf16_rne_exact_tie_breaking_and_specials() -> None:
    # Exact tie-to-even test:
    # 1.0 (0x3F80_0000) + half-ULP (0x0000_8000): LSB=0 -> rounds DOWN to 0x3F80
    # 1.0 + 1 ULP (0x3F81_0000) + half-ULP (0x0000_8000): LSB=1 -> rounds UP to 0x3F82
    u32 = np.array(
        [
            0x3F80_8000,  # tie, even LSB -> 0x3F80
            0x3F81_8000,  # tie, odd LSB  -> 0x3F82
            0x3F80_8001,  # above tie     -> 0x3F81
            0x7F80_0000,  # +Inf          -> 0x7F80
            0xFF80_0000,  # -Inf          -> 0xFF80
            0x7FC0_0001,  # NaN           -> qNaN (exp=0xFF, mant!=0)
        ],
        dtype="<u4",
    )
    f32 = u32.view("<f4")
    bf16 = f32_to_bf16_u16(f32)
    assert int(bf16[0]) == 0x3F80
    assert int(bf16[1]) == 0x3F82
    assert int(bf16[2]) == 0x3F81
    assert int(bf16[3]) == 0x7F80
    assert int(bf16[4]) == 0xFF80
    # NaN preserved as NaN (not Inf)
    assert (int(bf16[5]) & 0x7F80) == 0x7F80 and (int(bf16[5]) & 0x007F) != 0
    # Round-trip back to f32 matches torch.bfloat16 conversion
    t_bf16 = torch.from_numpy(np.array([1.0, -3.1415927, 0.0001234, 42.5], dtype=np.float32)).to(torch.bfloat16)
    ours = bf16_u16_to_f32(f32_to_bf16_u16(np.array([1.0, -3.1415927, 0.0001234, 42.5], dtype=np.float32)))
    np.testing.assert_array_equal(ours, t_bf16.to(torch.float32).numpy())


def test_pack_bf16_safetensors_roundtrip_with_safetensors_lib_and_range_reader(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    w_bf16 = rng.standard_normal((16, 32)).astype(np.float32)
    w_f32 = rng.standard_normal((8,)).astype(np.float32)
    idx_i32 = np.arange(12, dtype=np.int32)
    flags_u8 = np.array([1, 2, 3, 255], dtype=np.uint8)

    meta = {"format": "pt", "vl_stage": "13", "fleet_id": "eg2-test"}
    blob = pack_bf16_safetensors(
        {
            "lora_A": w_bf16,
            "norm.weight": w_f32,
            "token_ids": idx_i32,
            "flags": flags_u8,
        },
        metadata=meta,
        default_float_dtype="BF16",
        tensor_dtypes={"norm.weight": "F32"},
    )

    # 1. Verify via SafetensorsRangeReader
    reader = SafetensorsRangeReader(blob)
    assert reader.tensors["lora_A"]["dtype"] == "BF16"
    assert reader.tensors["norm.weight"]["dtype"] == "F32"
    assert reader.tensors["token_ids"]["dtype"] == "I32"
    assert reader.tensors["flags"]["dtype"] == "U8"

    expected_bf16_f32 = bf16_u16_to_f32(f32_to_bf16_u16(w_bf16))
    np.testing.assert_array_equal(reader.read_tensor("lora_A"), expected_bf16_f32)
    np.testing.assert_array_equal(reader.read_tensor("norm.weight"), w_f32)
    np.testing.assert_array_equal(reader.read_tensor("token_ids"), idx_i32)
    np.testing.assert_array_equal(reader.read_tensor("flags"), flags_u8)

    # 2. Verify via official `safetensors.safe_open` (PyTorch framework supports BF16 natively)
    st_path = tmp_path / "roundtrip_bf16.safetensors"
    st_path.write_bytes(blob)
    with safetensors.safe_open(str(st_path), framework="pt") as sf:
        assert sf.metadata() == meta
        t_a = sf.get_tensor("lora_A")
        assert t_a.dtype == torch.bfloat16
        assert tuple(t_a.shape) == (16, 32)
        np.testing.assert_array_equal(t_a.to(torch.float32).numpy(), expected_bf16_f32)
        np.testing.assert_array_equal(sf.get_tensor("norm.weight").numpy(), w_f32)
        np.testing.assert_array_equal(sf.get_tensor("token_ids").numpy(), idx_i32)
        np.testing.assert_array_equal(sf.get_tensor("flags").numpy(), flags_u8)


# ============================================================================
# (b) Bounded-RAM Virtual Safetensors Mount on ExternalMemoryBus (<= 16 KiB)
# ============================================================================


def test_procedural_safetensors_space_mount_bounded_ram_on_external_bus() -> None:
    # Synthesize a > 256 KiB virtual BF16 safetensors space (512 x 256 embed = 256 KiB + LoRA)
    genome = synthesize_procedural_model_genome(
        "vl/eg2-virtual-test",
        seed="stage13-bus-seed",
        n_layers=1,
        hidden_size=64,
        n_heads=4,
        n_kv_heads=2,
        intermediate_size=128,
        vocab_size=2048,  # 2048 x 64 x 2B = 262,144 B (> 256 KiB)
        layer_types=["full_attention"],
        rank=4,
    )
    rng = np.random.default_rng(19)
    lora_a = (rng.standard_normal((4, 64)) * 0.1).astype(np.float32)
    lora_b = (rng.standard_normal((64, 4)) * 0.1).astype(np.float32)
    mrl_head = (rng.standard_normal((128, 64)) * 0.05).astype(np.float32)

    mount = ProceduralSafetensorsSpaceMount.from_procedural_graph(
        "eg2_virtual_shard_0",
        base_genome=genome,
        lora_stacks={"model.layers.0.self_attn.q_proj.weight": [(lora_a, lora_b, 2.0)]},
        mrl_heads={"mrl.head_128.weight": mrl_head},
        default_float_dtype="BF16",
        metadata={"format": "pt", "vl_virtual": "true"},
    )
    assert mount.total_bytes > 256 * 1024

    bus = ExternalMemoryBus(max_local_bytes=16 * 1024)
    bus.mount(mount)

    provider = ExternalBusSafetensorsWeightProvider(
        model_id="vl/eg2-virtual-test",
        config=genome.config,
        bus=bus,
        shard_spaces={"model.safetensors": mount.space_id},
    )

    # Row-slice 4 rows from the 256 KiB embedding table without ever blowing the 16 KiB RAM ceiling
    rows, row_meta = provider.fetch_rows("model.embed_tokens.weight", [0, 17, 1024, 2047])
    assert rows.shape == (4, 64)
    assert row_meta["rows_fetched"] == 4

    # Fetch MRL head and verify exact BF16 parity
    mrl_out, _ = provider.fetch_weight("mrl.head_128.weight")
    np.testing.assert_array_equal(mrl_out, bf16_u16_to_f32(f32_to_bf16_u16(mrl_head)))

    # Fetch LoRA-composed q_proj and verify exact composition
    q_fused, _ = provider.fetch_weight("model.layers.0.self_attn.q_proj.weight")
    expected_q = genome.operators["model.layers.0.self_attn.q_proj.weight"].materialize_dense() + 2.0 * (lora_b @ lora_a)
    np.testing.assert_array_equal(q_fused, bf16_u16_to_f32(f32_to_bf16_u16(expected_q)))

    # Strict bounded RAM invariant on ExternalMemoryBus: <= 16 KiB!
    stats = provider.stats()
    assert stats["bus_peak_resident_bytes"] <= 16 * 1024
    assert stats["bus_resident_bytes"] <= 16 * 1024
    assert stats["local_memory_ratio"] < 0.07


# ============================================================================
# (c) Online Contrastive LoRA Trainer — Analytic Grad Parity & Loss Drop
# ============================================================================


def test_online_contrastive_analytic_gradients_match_finite_diff() -> None:
    rng = np.random.default_rng(101)
    exp = OnlineSafetensorsExpander(
        d_in=16,
        d_out=16,
        rank=3,
        alpha=6.0,
        lora_b=rng.standard_normal((16, 3)) * 0.2,
        seed=101,
    )
    queries = rng.standard_normal((4, 16))
    positives = queries + rng.standard_normal((4, 16)) * 0.3
    negatives = rng.standard_normal((4, 3, 16))

    _, grad_a, grad_b = exp._contrastive_loss_and_grads(queries, positives, negatives)

    eps = 1e-6
    for i, j in [(0, 0), (1, 7), (2, 15)]:
        orig = exp.lora_a[i, j]
        exp.lora_a[i, j] = orig + eps
        l_plus = exp.evaluate_loss(queries, positives, negatives)
        exp.lora_a[i, j] = orig - eps
        l_minus = exp.evaluate_loss(queries, positives, negatives)
        exp.lora_a[i, j] = orig
        num_g = (l_plus - l_minus) / (2.0 * eps)
        assert abs(grad_a[i, j] - num_g) < 1e-5

    for i, j in [(0, 0), (5, 1), (15, 2)]:
        orig = exp.lora_b[i, j]
        exp.lora_b[i, j] = orig + eps
        l_plus = exp.evaluate_loss(queries, positives, negatives)
        exp.lora_b[i, j] = orig - eps
        l_minus = exp.evaluate_loss(queries, positives, negatives)
        exp.lora_b[i, j] = orig
        num_g = (l_plus - l_minus) / (2.0 * eps)
        assert abs(grad_b[i, j] - num_g) < 1e-5


def test_online_contrastive_lora_training_drops_loss_measurably() -> None:
    rng = np.random.default_rng(2026)
    d = 64
    # Construct structured domain queries/positives/hard-negatives
    centers = rng.standard_normal((8, d))
    # Rotate positives by a structured domain shift so base identity has high initial loss
    rot_q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    queries = centers + rng.standard_normal((8, d)) * 0.15
    positives = (centers @ rot_q) + rng.standard_normal((8, d)) * 0.15
    negatives = rng.standard_normal((8, 4, d))

    exp = OnlineSafetensorsExpander(
        d_in=d,
        d_out=d,
        rank=8,
        alpha=16.0,
        learning_rate=0.08,
        temperature=0.15,
        seed=2026,
    )
    loss_start = exp.evaluate_loss(queries, positives, negatives)
    for _ in range(25):
        exp.train_step(queries, positives, negatives)
    loss_end = exp.evaluate_loss(queries, positives, negatives)

    assert loss_end < loss_start * 0.5
    blob, receipt = exp.emit_safetensors_bytes(expansion_kind="online_lora_train")
    assert receipt["loss_after_ppm"] < receipt["loss_before_ppm"]
    ok, errs = verify_eg2_expansion_receipt(receipt)
    assert ok, errs
    assert len(blob) == receipt["safetensors_bytes"]


# ============================================================================
# (d) Automatic Procedural Rank Growth (r=4 -> r=8) with Zero-Disruption
# ============================================================================


def test_automatic_procedural_rank_expansion_zero_disruption_and_new_subspace_learning() -> None:
    rng = np.random.default_rng(42)
    d = 64
    exp = OnlineSafetensorsExpander(
        d_in=d,
        d_out=d,
        rank=4,
        alpha=8.0,
        lora_b=rng.standard_normal((d, 4)) * 0.15,
        learning_rate=0.06,
        seed=42,
    )
    probe = rng.standard_normal((12, d))
    emb_before = exp.embed(probe)

    # Probe has high off-subspace residual (60/64 dims orthogonal to rank-4 A) -> triggers expansion!
    res = exp.maybe_expand_rank(delta_r=4, surprise_threshold=0.25, probe_inputs=probe)
    assert res["expanded"] is True
    assert res["rank_before"] == 4
    assert res["rank_after"] == 8
    assert exp.rank == 8
    assert exp.lora_a.shape == (8, d)
    assert exp.lora_b.shape == (d, 8)

    # Zero-disruption continuity: outputs immediately after expansion are identical!
    emb_after = exp.embed(probe)
    np.testing.assert_allclose(emb_after, emb_before, atol=1e-6)

    # Next online train step MUST activate the newly appended rank columns (B[:, 4:8] becomes non-zero)
    pos = np.roll(probe, shift=3, axis=1)
    step_info = exp.train_step(probe, pos)
    assert float(np.linalg.norm(exp.lora_b[:, 4:8])) > 1e-4
    assert step_info["rank"] == 8


# ============================================================================
# (e) Exact Matryoshka (MRL) Dimension Lift (128 -> 256 -> 512)
# ============================================================================


def test_mrl_dim_lift_preserves_inner_products_and_cosines_exactly() -> None:
    rng = np.random.default_rng(314)
    exp = OnlineSafetensorsExpander(
        d_in=128,
        d_out=128,
        rank=4,
        alpha=8.0,
        lora_b=rng.standard_normal((128, 4)) * 0.2,
        seed=314,
    )
    x = rng.standard_normal((10, 128))
    emb_128 = exp.embed(x)
    cos_128 = emb_128 @ emb_128.T

    lift1 = exp.expand_mrl_dim(256)
    assert lift1["d_old"] == 128 and lift1["d_new"] == 256
    assert exp.d_out == 256
    assert lift1["mrl_dims"] == [128, 256]

    emb_256_prefix = exp.embed(x, mrl_dim=128)
    emb_256_full = exp.embed(x)
    np.testing.assert_allclose(emb_256_prefix, emb_128, atol=1e-6)
    np.testing.assert_allclose(emb_256_full @ emb_256_full.T, cos_128, atol=1e-6)

    lift2 = exp.expand_mrl_dim(512)
    assert lift2["mrl_dims"] == [128, 256, 512]
    emb_512_prefix = exp.embed(x, mrl_dim=128)
    np.testing.assert_allclose(emb_512_prefix, emb_128, atol=1e-6)


# ============================================================================
# (f) Deterministic `vl.eg2-fleet-expansion.v1` Receipt & Fail-Closed Verifier
# ============================================================================


def test_eg2_expansion_receipt_determinism_and_tamper_refusal() -> None:
    exp = OnlineSafetensorsExpander(d_in=32, d_out=32, rank=4, seed=99)
    blob1, r1 = exp.emit_safetensors_bytes(
        expansion_kind="rank_growth",
        specialist_count_before=1,
        specialist_count_after=4,
        wh_min_cosine_ppm=999_950,
    )
    blob2, r2 = exp.emit_safetensors_bytes(
        expansion_kind="rank_growth",
        specialist_count_before=1,
        specialist_count_after=4,
        wh_min_cosine_ppm=999_950,
    )
    assert blob1 == blob2
    assert r1 == r2
    assert set(r1.keys()) == EG2_EXPANSION_REQUIRED_KEYS
    assert r1["schema"] == EG2_EXPANSION_SCHEMA
    ok, errs = verify_eg2_expansion_receipt(r1)
    assert ok and errs == []

    # 1. Tampered digest must fail
    bad_digest = {**r1, "receipt_digest": "0" * 64}
    ok, errs = verify_eg2_expansion_receipt(bad_digest)
    assert not ok and any("receipt_digest mismatch" in e for e in errs)

    # 2. Shrunk rank must fail
    bad_rank = {**r1, "rank_before": 8, "rank_after": 4}
    ok, _ = verify_eg2_expansion_receipt(bad_rank)
    assert not ok

    # 3. Shrunk specialist count must fail
    bad_spec = {**r1, "specialist_count_before": 4, "specialist_count_after": 2}
    ok, _ = verify_eg2_expansion_receipt(bad_spec)
    assert not ok

    # 4. Out-of-range wh_min_cosine_ppm must fail
    bad_cos = {**r1, "wh_min_cosine_ppm": 1_000_001}
    ok, _ = verify_eg2_expansion_receipt(bad_cos)
    assert not ok

    # 5. Float contamination must fail
    bad_float = {**r1, "loss_after_ppm": 12.5}
    ok, errs = verify_eg2_expansion_receipt(bad_float)
    assert not ok and any("zero-float" in e for e in errs)

    # 6. Extra/missing keys must fail
    ok, _ = verify_eg2_expansion_receipt({**r1, "rogue": 1})
    assert not ok
    ok, _ = verify_eg2_expansion_receipt({k: v for k, v in r1.items() if k != "tensor_count"})
    assert not ok

    # 7. Unsorted mrl_dims must fail
    bad_mrl = {**r1, "mrl_dims": [256, 128]}
    ok, _ = verify_eg2_expansion_receipt(bad_mrl)
    assert not ok

    # 8. Builder rejects invalid inputs fail-closed
    with pytest.raises(IntelligenceError):
        build_eg2_expansion_receipt(
            fleet_id="f",
            base_header_sha256="a" * 64,
            expansion_kind="invalid_kind",
            specialist_count_before=1,
            specialist_count_after=1,
            rank_before=4,
            rank_after=4,
            mrl_dims=[128],
            loss_before_ppm=100,
            loss_after_ppm=50,
            wh_min_cosine_ppm=999_999,
            safetensors_sha256="b" * 64,
            safetensors_bytes=64,
            tensor_count=1,
        )


def test_gemma_unit_offset_rms_norm_matches_f64_oracle() -> None:
    rng = np.random.default_rng(77)
    x = rng.standard_normal((5, 32)).astype(np.float32)
    w = (rng.standard_normal((32,)) * 0.1).astype(np.float32)
    y = gemma_unit_offset_rms_norm(x, w, eps=1e-6)
    x64 = x.astype(np.float64)
    c64 = x64 - np.mean(x64, axis=-1, keepdims=True)
    ref = c64 / np.sqrt(np.mean(c64 * c64, axis=-1, keepdims=True) + 1e-6) * (1.0 + w.astype(np.float64))
    np.testing.assert_allclose(y, ref.astype(np.float32), atol=1e-5)
