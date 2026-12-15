"""Boost Real-Scale Verification Suite: Live TCP HTTP 206/412 over 1.49 GB EmbeddingGemma-2,
RC-1 Shannon Wall & WAN-vs-NVMe Crossover, and RC-2 Native Tier-2 Scale + Real 768-D Polyploid.
"""

from __future__ import annotations

import math
from pathlib import Path
import pytest

from vl.canonical import validate_canonical_metadata_v1

from adapters.ecosystem_bridge.capstone_pipeline import run_real_model_capstone_pipeline
from adapters.ecosystem_bridge.lt1_web_virtual_ground import run_lt1_real_model_shard_virtual_ground
from adapters.ecosystem_bridge.rc1_shannon_wall_benchmark import (
    compute_wan_vs_nvme_crossover_curve,
    run_rc1_shannon_wall_benchmark,
)
from adapters.ecosystem_bridge.rc2_native_tier2_scale import (
    _int_log2_q16_neg_from_prob_q16,
    run_rc2_native_tier2_scale_bundle,
)
from adapters.ecosystem_bridge.real_http_shard_server import (
    LiveHTTPRangeShardServer,
    SocketHTTPRangeTransport,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
ECOSYSTEM_ROOT = WORKSPACE_ROOT.parent
REAL_EG2_SAFETENSORS = ECOSYSTEM_ROOT / "embeddinggemma-2" / "model.safetensors"
RECEIPTS_DIR = WORKSPACE_ROOT / "receipts"


def test_ic1_capstone_real_1_5gb_model_live_tcp_http206_and_412() -> None:
    res = run_real_model_capstone_pipeline(safetensors_path=REAL_EG2_SAFETENSORS)
    assert res.status == "COMMITTED"
    assert res.conflict_h1 is False
    rec = res.receipt
    validate_canonical_metadata_v1(rec)
    assert rec["transport"] == "live_tcp_http11_socket"
    assert rec["model"]["total_bytes"] == 1_488_915_288
    assert rec["model"]["total_tensors_audited"] == 1376
    assert len(rec["model"]["sampled_tensors"]) == 8
    assert rec["filevisor"]["virtualization_ratio_x"] >= 5000
    assert rec["filevisor"]["http_412_drift_refused"] is True
    assert rec["filevisor"]["etag_initial"] != rec["filevisor"]["etag_after_1b_mutation"]
    assert rec["istar"]["sandbox_audit"]["allowed"] is True
    assert rec["vl"]["dual_audit"]["dual_auditor_parity"] is True


def test_lt1_real_1_5gb_model_shard_live_tcp_virtualization_and_shannon_wall() -> None:
    rec = run_lt1_real_model_shard_virtual_ground(shard_path=REAL_EG2_SAFETENSORS)
    validate_canonical_metadata_v1(rec)
    assert rec["transport"] == "live_tcp_http11_socket"
    assert rec["total_remote_bytes"] == 1_488_915_288
    assert rec["observed_bytes"] == 4096
    assert rec["virtualization_ratio_x"] >= 300_000
    # Honest Shannon Wall: high-entropy pretrained BF16 weights MUST NOT be hallucinated as GROUND
    assert rec["shannon_wall_tape_refused"] is True
    assert rec["structural_memory_status"] == "REFUSED_HIGH_ENTROPY_TAPE"
    # Authentic live TCP HTTP 412 refusal on 1-byte mutation
    assert rec["etag_drift_http_412_refused"] is True
    assert rec["etag_drift_error_type"] == "SourceChangedError"
    assert rec["strong_etag_initial"] != rec["strong_etag_after_1b_mutation"]
    # Byzantine peer quarantine via cellular sheaf H^1
    assert rec["peer_sheaf_initial_h1"] is True
    assert rec["quarantined_peers"] == ["peer-byzantine-3"]
    assert rec["peer_sheaf_post_quarantine_h1"] is False
    assert rec["dual_audit"]["dual_auditor_parity"] is True


def test_rc1_shannon_wall_and_wan_vs_nvme_crossover_real_artifacts() -> None:
    receipt_path = RECEIPTS_DIR / "rc1_shannon_wall_receipt.json"
    rec = run_rc1_shannon_wall_benchmark(
        safetensors_path=REAL_EG2_SAFETENSORS,
        write_receipt_path=receipt_path,
    )
    validate_canonical_metadata_v1(rec)
    assert receipt_path.is_file()
    assert rec["contains_float"] is False
    ent = rec["entropy_audit"]
    assert ent["total_tensors"] == 1376
    assert ent["mean_proj_2d_entropy_milli_bpb"] >= 6000
    assert ent["mean_proj_2d_zlib_milli_x"] <= 1350
    assert ent["shannon_wall_confirmed"] is True

    io = rec["io_benchmark"]
    assert io["file_bytes"] == 1_488_915_288
    assert io["nvme_seq_mbps"] >= 1
    assert io["nvme_rand_mbps"] >= 1
    assert io["tcp_loopback_http206_mbps"] >= 1

    summ = rec["summary"]
    assert summ["crossover_laws_verified"] is True
    assert summ["sparse_1pct_100mbps_k_crossover"] >= 50
    assert summ["dense_100pct_100mbps_k_crossover"] <= 2
    assert rec["dual_audit"]["dual_auditor_parity"] is True


def test_rc1_crossover_edge_cases_and_monotonicity() -> None:
    curve = compute_wan_vs_nvme_crossover_curve(
        model_bytes=1_000_000_000,
        nvme_mbps=20_000,
        wan_profiles=[(100, 20)],
        alpha_ppms=[1_000, 10_000, 100_000, 1_000_000],
        step_counts=[1, 10, 100],
    )
    ks = [row["k_crossover_steps"] for row in curve]
    # Monotonic: denser access lowers K* (local NVMe wins sooner)
    assert ks[0] > ks[1] > ks[2] > ks[3]
    assert ks[-1] <= 2

    # Invalid inputs must fail closed with ValueError
    with pytest.raises(ValueError):
        compute_wan_vs_nvme_crossover_curve(model_bytes=0, nvme_mbps=20_000)
    with pytest.raises(ValueError):
        compute_wan_vs_nvme_crossover_curve(model_bytes=1024, nvme_mbps=0)
    with pytest.raises(ValueError):
        compute_wan_vs_nvme_crossover_curve(model_bytes=1024, nvme_mbps=1000, alpha_ppms=[0])


def test_rc2_pure_integer_log2_lut_zero_bias_regression() -> None:
    """Verify pure-integer Q16.16 -log2(p) has < 0.1 milli-bpb error across the entire domain."""
    max_err_milli = 0.0
    for p in (2, 17, 1024, 16384, 32768, 32769, 49152, 65535, 65536):
        got_bits = _int_log2_q16_neg_from_prob_q16(p) / 65536.0
        exact_bits = -math.log2(p / 65536.0)
        max_err_milli = max(max_err_milli, abs(got_bits - exact_bits) * 1000.0)
    assert max_err_milli < 0.1


def test_rc2_real_corpus_native_tier2_vs_fp64_and_768d_multimodal_polyploid() -> None:
    receipt_path = RECEIPTS_DIR / "rc2_native_tier2_scale_receipt.json"
    rec = run_rc2_native_tier2_scale_bundle(write_receipt_path=receipt_path)
    validate_canonical_metadata_v1(rec)
    assert receipt_path.is_file()
    assert rec["contains_float"] is False

    # Part A: Real unseen workspace files (parameterized zero-float Q16.16 SGD vs dense FP64 SGD)
    part_a = rec["part_a_real_corpus_tier2_vs_fp64"]
    assert part_a["train_bytes"] >= 100_000
    assert part_a["val_bytes"] >= 20_000
    assert part_a["learned_parameters"] == 65_536
    assert part_a["training_epochs"] >= 16
    assert part_a["native_tier2_q16_val_milli_bpb"] <= 4500
    assert part_a["q16_vs_fp64_gap_milli_bpb"] <= 50
    assert abs(part_a["val_top1_next_byte_acc_ppm"] - part_a["fp64_top1_next_byte_acc_ppm"]) <= 10_000
    assert part_a["tracks_fp64_within_50_milli_bpb"] is True

    # Part B: Real 24L GtnRibosome + 16L Vision + 12L Audio + Leak-Free 768-D Polyploid Cartridges
    part_b = rec["part_b_real_768d_multimodal_polyploid"]
    assert part_b["embedding_dim"] == 768
    assert part_b["tokenizer_vocab_size"] == 262144
    assert part_b["zero_test_leakage"] is True
    assert part_b["base_recall_at_1_ppm"] == 1_000_000
    assert part_b["mounted_recall_at_1_ppm"] == 1_000_000
    assert part_b["vision_16l_real_weight_layers"] == 16
    assert part_b["audio_12l_real_weight_layers"] == 12
    assert part_b["mean_mounted_margin_q16"] >= part_b["mean_base_margin_q16"]
    assert part_b["polyploid_768d_h1_conflict_refused"] is True
    assert part_b["polyploid_768d_zero_forgetting_verified"] is True

    assert rec["summary"]["rc2_passed"] is True
    assert rec["dual_audit"]["dual_auditor_parity"] is True


def test_live_tcp_shard_server_edge_cases_and_invalid_ranges(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        LiveHTTPRangeShardServer(tmp_path / "does_not_exist.bin")

    shard = tmp_path / "tiny.bin"
    shard.write_bytes(bytes(range(64)))
    with LiveHTTPRangeShardServer(shard) as server, SocketHTTPRangeTransport(
        server.host, server.port, keep_alive=True
    ) as transport:
        # Out-of-bounds range must return HTTP 416
        resp_416 = transport.request(
            "GET",
            "https://example.test/tiny.bin",
            {"Range": "bytes=100-200"},
            timeout=5.0,
            max_body_bytes=1024,
        )
        assert resp_416.status == 416

        # Malformed non-numeric range must return HTTP 416 cleanly (not crash server thread)
        resp_bad = transport.request(
            "GET",
            "https://example.test/tiny.bin",
            {"Range": "bytes=abc-def"},
            timeout=5.0,
            max_body_bytes=1024,
        )
        assert resp_bad.status == 416

        # RFC 9110 suffix-byte-range-spec must return HTTP 206 with exact last 16 bytes
        resp_suffix = transport.request(
            "GET",
            "https://example.test/tiny.bin",
            {"Range": "bytes=-16"},
            timeout=5.0,
            max_body_bytes=1024,
        )
        assert resp_suffix.status == 206
        assert resp_suffix.body == bytes(range(48, 64))

        # Out-of-bounds mutation offset must raise IndexError
        with pytest.raises(IndexError):
            server.mutate_virtual_byte(64)
