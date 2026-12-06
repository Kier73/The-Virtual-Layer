"""Stage 13 Pillar 2 tests — EmbeddingGemma-2 Fleet Orchestrator, Sylvester Walsh-Hadamard
Zero-Crosstalk Superposition, Associative Flash Reduction & Live Drive Integration.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import pytest
from safetensors import safe_open

from adapters.intelligence import SafetensorsRangeReader
from adapters.intelligence.eg2_fleet import (
    DEFAULT_SPECIALIST_DOMAINS,
    EG2_DRIVE_HEADER_SHA256,
    EG2_DRIVE_LORA_SHA256,
    EG2_DRIVE_MODEL_FILE_BYTES,
    EG2_DRIVE_MODEL_TENSOR_COUNT,
    M1_PAGE_BYTES,
    AssociativeFleetReducer,
    EG2FleetError,
    EmbeddingGemmaFleet,
    WalshHadamardFleetBank,
    fwht_axis0,
    load_drive_eg2_ground,
    make_domain_contrastive_batches,
    make_offline_eg2_ground,
    run_full_procedural_expansion,
    upload_drive_file_nondestructive,
    validate_drive_id,
)
from adapters.intelligence.procedural_safetensors import verify_eg2_expansion_receipt
from vl.external_bus import ExternalMemoryBus


def test_walsh_hadamard_zero_crosstalk_128d_256d_512d() -> None:
    """Sylvester FWHT H_R H_R^T = R I_R achieves cos > 0.9999 across 128d, 256d, and 512d."""
    # Verify exact orthogonality of fwht_axis0 on R=16
    eye16 = np.eye(16, dtype=np.float64)
    h16 = fwht_axis0(eye16)
    assert np.max(np.abs(h16 @ h16.T - 16.0 * eye16)) < 1e-12

    rng = np.random.default_rng(1301)
    for dim, num_pages, k_vecs in ((128, 1, 16), (256, 2, 16), (512, 4, 16)):
        bank = WalshHadamardFleetBank(dim=dim, num_pages=num_pages)
        assert bank.order_r == 16
        vecs = rng.standard_normal((k_vecs, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

        stripe = bank.pack(vecs)
        assert stripe.data_bytes == num_pages * M1_PAGE_BYTES
        assert len(stripe.data_pages) == num_pages
        assert len(stripe.xor_parity_page) == M1_PAGE_BYTES

        recovered = bank.unpack(stripe)
        assert recovered.shape == vecs.shape
        ppm, min_cos = bank.measure_fidelity_ppm(vecs, recovered)
        assert min_cos > 0.9999, f"Expected cos > 0.9999 for {dim}d, got {min_cos}"
        assert ppm >= 999900


def test_walsh_hadamard_xor_parity_recovery_and_fail_closed() -> None:
    """XOR parity recovers any single dropped or bit-corrupted 4 KiB page bit-for-bit,
    and refuses multi-page simultaneous erasure."""
    rng = np.random.default_rng(1302)
    bank = WalshHadamardFleetBank(dim=256, num_pages=4)
    vecs = rng.standard_normal((12, 256)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    stripe = bank.pack(vecs)

    # 1. Single dropped page recovery (page 2 dropped)
    dropped: list[bytes | None] = list(stripe.data_pages)
    dropped[2] = None
    repaired = bank.recover_dropped_page(dropped, stripe.xor_parity_page, stripe.page_sha256s)
    assert repaired == stripe.data_pages

    # 2. Single silent bit-rot corruption detected by SHA-256 and repaired bit-for-bit
    corrupted = list(stripe.data_pages)
    bad = bytearray(corrupted[1])
    bad[17] ^= 0xFF
    corrupted[1] = bytes(bad)
    repaired_rot = bank.recover_dropped_page(corrupted, stripe.xor_parity_page, stripe.page_sha256s)
    assert repaired_rot == stripe.data_pages

    # 3. Two simultaneous dropped pages must fail closed
    two_dropped: list[bytes | None] = list(stripe.data_pages)
    two_dropped[0] = None
    two_dropped[3] = None
    with pytest.raises(EG2FleetError):
        bank.recover_dropped_page(two_dropped, stripe.xor_parity_page, stripe.page_sha256s)


def test_associative_fleet_reducer_order_invariance() -> None:
    """OnlineFlashStreamState cross-fleet reduction is invariant to specialist arrival order (< 1e-12)."""
    rng = np.random.default_rng(1303)
    scores = rng.standard_normal((4, 16)) * 3.0
    embeddings = rng.standard_normal((16, 256))
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    ok, max_err = AssociativeFleetReducer.verify_order_invariance(scores, embeddings, tol=1e-12)
    assert ok, f"Order invariance failed: max_err={max_err}"
    assert max_err < 1e-12


def test_drive_id_validation_and_nondestructive_upload_guard(tmp_path: Path) -> None:
    """Reject malformed Drive IDs and refuse overwriting any existing Drive file."""
    assert validate_drive_id("1XP5BkvVKjnwEq0IBZXS2btZPLlAfdP4s") == "1XP5BkvVKjnwEq0IBZXS2btZPLlAfdP4s"
    for bad_id in ("", "short", "../etc/passwd", "1XP5BkvVKj;rm -rf /", "id with spaces123"):
        with pytest.raises(EG2FleetError):
            validate_drive_id(bad_id)

    dummy = tmp_path / "already_exists.json"
    dummy.write_text("{}", encoding="utf-8")
    with patch(
        "adapters.intelligence.eg2_fleet.list_drive_folder_names_readonly",
        return_value={"already_exists.json"},
    ):
        with pytest.raises(FileExistsError):
            upload_drive_file_nondestructive(dummy, "1XP5BkvVKjnwEq0IBZXS2btZPLlAfdP4s")


def test_offline_full_procedural_expansion_end_to_end(tmp_path: Path) -> None:
    """End-to-end offline proof: 4-domain fleet, r=8->12, MRL 128->256, loss drop,
    WH cos > 0.9999 + XOR recovery, associative < 1e-12, valid BF16 .safetensors + receipt."""
    ground = make_offline_eg2_ground(seed=20261206)
    res = run_full_procedural_expansion(
        ground,
        output_dir=tmp_path,
        upload_to_drive=False,
        seed=20261206,
    )

    receipt = res["receipt"]
    ok, errs = verify_eg2_expansion_receipt(receipt)
    assert ok, f"Receipt invalid: {errs}"
    assert receipt["base_header_sha256"] == EG2_DRIVE_HEADER_SHA256
    assert receipt["specialist_count_before"] == 4
    assert receipt["specialist_count_after"] == 4
    assert receipt["rank_before"] == 8
    assert receipt["rank_after"] == 12
    assert receipt["mrl_dims"] == [128, 256]
    assert receipt["loss_after_ppm"] < receipt["loss_before_ppm"]
    assert receipt["wh_min_cosine_ppm"] >= 999900
    assert res["xor_recovery_exact"] is True
    assert res["associative_order_invariant"] is True
    assert res["associative_max_err"] < 1e-12

    st_path = Path(res["safetensors_path"])
    rc_path = Path(res["receipt_path"])
    assert st_path.is_file()
    assert rc_path.is_file()
    assert hashlib.sha256(st_path.read_bytes()).hexdigest() == receipt["safetensors_sha256"]

    # Verify with SafetensorsRangeReader
    reader = SafetensorsRangeReader(st_path.read_bytes())
    assert len(reader.tensors) == 16  # 4 domains x 4 tensors
    for dom in DEFAULT_SPECIALIST_DOMAINS:
        assert reader.tensors[f"eg2_{dom}.lora_A"]["shape"] == (12, 128)
        assert reader.tensors[f"eg2_{dom}.lora_A"]["dtype"] == "BF16"
        assert reader.tensors[f"eg2_{dom}.lora_B"]["shape"] == (256, 12)
        assert reader.tensors[f"eg2_{dom}.lora_B"]["dtype"] == "BF16"

    # Verify with official safetensors.safe_open
    with safe_open(str(st_path), framework="pt") as f:
        keys = set(f.keys())
        assert len(keys) == 16
        for dom in DEFAULT_SPECIALIST_DOMAINS:
            t_a = f.get_tensor(f"eg2_{dom}.lora_A")
            t_b = f.get_tensor(f"eg2_{dom}.lora_B")
            assert tuple(t_a.shape) == (12, 128)
            assert tuple(t_b.shape) == (256, 12)


def test_fleet_specialist_spawn_and_virtual_mount_bounded_ram() -> None:
    """Dynamic specialist spawning + bounded-RAM ExternalMemoryBus virtual mount."""
    ground = make_offline_eg2_ground(seed=20261206)
    fleet = EmbeddingGemmaFleet(ground, seed=20261206)
    assert fleet.specialist_count == 4

    # Verify exact MRL 128 -> 256 cosine preservation before post-lift training
    rng = np.random.default_rng(1305)
    probes = rng.standard_normal((8, 128)).astype(np.float32)
    emb_128 = fleet.specialists["vl_core"].embed(probes)
    cos_before = emb_128 @ emb_128.T

    fleet.lift_fleet_mrl(256)
    emb_256 = fleet.specialists["vl_core"].embed(probes)
    cos_after = emb_256 @ emb_256.T
    assert float(np.max(np.abs(cos_after - cos_before))) < 1e-6

    fleet.spawn_specialist("formal_proof")
    assert fleet.specialist_count == 5

    # Mount on ExternalMemoryBus under <= 16 KiB resident RAM
    mount = fleet.build_virtual_mount("vl_core")
    bus = ExternalMemoryBus(max_local_bytes=16_384)
    bus.mount(mount)
    header_win, _ = bus.read_window(mount.space_id, 0, 512)
    assert len(header_win) == 512
    assert bus.stats()["resident_bytes"] <= 16_384
    assert bus.stats()["peak_resident_bytes"] <= 16_384


@pytest.mark.skipif(shutil.which("gdrive") is None, reason="gdrive CLI not on PATH")
def test_live_drive_manifest_and_lora_verification(tmp_path: Path) -> None:
    """Read-only live Drive verification of real EG2 header manifest & trained LoRA safetensors."""
    cache_env = os.environ.get("EG2_DRIVE_CACHE_DIR")
    cache_dir = Path(cache_env) if cache_env else (tmp_path / "drive_cache")
    try:
        ground = load_drive_eg2_ground(cache_dir=cache_dir)
    except EG2FleetError as exc:
        msg = str(exc)
        if any(
            tok in msg
            for tok in ("RATE_LIMIT_EXCEEDED", "rateLimitExceeded", "no credentials found")
        ):
            pytest.skip(f"Drive CLI unavailable/unauthenticated in nested pytest: {msg}")
        raise

    assert ground.source == "drive_live"
    assert ground.header_sha256 == EG2_DRIVE_HEADER_SHA256
    assert ground.header_manifest["file_bytes"] == EG2_DRIVE_MODEL_FILE_BYTES
    assert ground.header_manifest["tensor_count"] == EG2_DRIVE_MODEL_TENSOR_COUNT
    assert ground.lora_sha256 == EG2_DRIVE_LORA_SHA256
    assert ground.lora_A.shape == (8, 128)
    assert ground.lora_B.shape == (128, 8)

    # Prove full procedural expansion directly on real Drive LoRA weights
    res = run_full_procedural_expansion(
        ground,
        output_dir=tmp_path / "expanded_live",
        upload_to_drive=False,
        seed=20261206,
    )
    receipt = res["receipt"]
    ok, errs = verify_eg2_expansion_receipt(receipt)
    assert ok, f"Live Drive receipt invalid: {errs}"
    assert receipt["loss_after_ppm"] < receipt["loss_before_ppm"]
    assert receipt["wh_min_cosine_ppm"] >= 999900
    assert res["xor_recovery_exact"] is True
    assert res["associative_order_invariant"] is True
