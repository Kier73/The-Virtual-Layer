"""Stage 14 Pillar 1 — Comprehensive Tests for `FAB-16M` Sparse Self-Computing VM Pool
& EmbeddingGemma Conversational Mesh (`adapters/fab16m_mesh`).
"""

from __future__ import annotations

import copy
import numpy as np
import pytest

from adapters.fab16m_mesh import (
    ADDRESS_SPACE_SIZE,
    FAB16M_MESH_REQUIRED_KEYS,
    FAB16M_MESH_SCHEMA,
    MAX_LOOPBACK_LOCUS,
    MIN_LOOPBACK_LOCUS,
    VALID_REALIZERS,
    Fab16MLocusError,
    Fab16MMesh,
    Fab16MMeshError,
    SparseClock,
    SparseVMCell,
    build_fab16m_mesh_receipt,
    build_locus_capsule,
    locus_to_loopback_ipv4,
    loopback_ipv4_to_locus,
    rank_realizers,
    run_wsl2_loopback_vlkc_hop,
    select_realizer,
    validate_locus_id,
    verify_fab16m_mesh_receipt,
)
from vl.accel import BRIDGE
from vl.canonical import encode_canonical_metadata_v1, sha256_hex


# ============================================================================
# (a) Bijective 2^24 <-> 127.a.b.c, Rendezvous Hashing & SparseVMCell
# ============================================================================


def test_locus_loopback_bijection_and_validation() -> None:
    assert ADDRESS_SPACE_SIZE == 16_777_216
    assert MIN_LOOPBACK_LOCUS == 1
    assert MAX_LOOPBACK_LOCUS == 16_777_214

    # Full 24-bit validation includes endpoints 0 and 16_777_215
    assert validate_locus_id(0) == 0
    assert validate_locus_id(ADDRESS_SPACE_SIZE - 1) == 16_777_215
    for bad in (-1, ADDRESS_SPACE_SIZE, True, False, 1.5, "1"):
        with pytest.raises(Fab16MLocusError):
            validate_locus_id(bad)  # type: ignore[arg-type]

    # Exact endpoints of usable /8 loopback bijection
    assert locus_to_loopback_ipv4(1) == "127.0.0.1"
    assert loopback_ipv4_to_locus("127.0.0.1") == 1
    assert locus_to_loopback_ipv4(16_777_214) == "127.255.255.254"
    assert loopback_ipv4_to_locus("127.255.255.254") == 16_777_214

    # Exhaustive deterministic sample across all 24 bits
    rng = np.random.default_rng(20261206)
    samples = [1, 255, 256, 65535, 65536, 0x123456, 0xABCDEF, 16_777_214]
    samples.extend(int(x) for x in rng.integers(1, 16_777_215, size=2000))
    for v in samples:
        ip = locus_to_loopback_ipv4(v)
        assert ip.startswith("127.")
        assert loopback_ipv4_to_locus(ip) == v

    # Reject reserved / invalid loopback loci and malformed IPs
    for bad_v in (0, 16_777_215, -5, 20_000_000, True):
        with pytest.raises(Fab16MLocusError):
            locus_to_loopback_ipv4(bad_v)  # type: ignore[arg-type]

    for bad_ip in (
        "127.0.0.0",
        "127.255.255.255",
        "127.01.0.1",
        "10.0.0.1",
        "127.256.0.1",
        "127.0.0",
        "127.0.0.1.1",
        127001,
    ):
        with pytest.raises(Fab16MLocusError):
            loopback_ipv4_to_locus(bad_ip)  # type: ignore[arg-type]


def test_rendezvous_hashing_determinism_and_minimal_disruption() -> None:
    realizers = ["rust_native", "python_exact", "browser_wasm", "wsl2_loopback"]
    # Order independence across permutations
    for locus in (0, 1, 42, 65537, 8_388_608, 16_777_215):
        r1 = select_realizer(locus, realizers)
        r2 = select_realizer(locus, list(reversed(realizers)))
        r3 = select_realizer(locus, [realizers[2], realizers[0], realizers[3], realizers[1]])
        assert r1 == r2 == r3
        assert rank_realizers(locus, realizers)[0] == r1

    # Minimal disruption: adding a 5th realizer remaps ~1/5 of loci (well within [10%, 35%])
    expanded = [*realizers, "remote_peer"]
    n_probe = 2000
    remapped = 0
    for i in range(n_probe):
        locus = (i * 8191 + 17) % ADDRESS_SPACE_SIZE
        old_r = select_realizer(locus, realizers)
        new_r = select_realizer(locus, expanded)
        if new_r != old_r:
            assert new_r == "remote_peer"  # HRW invariant: ONLY remaps to the newly added node!
            remapped += 1
    frac = remapped / n_probe
    assert 0.12 <= frac <= 0.28, f"Unexpected HRW remap fraction: {frac:.3f}"


def test_sparse_vm_cell_cow_and_algebraic_jump() -> None:
    cell = SparseVMCell.spawn(1_234_567, specialist_handle="vl_core", dim=256)
    assert cell.loopback_ipv4 == locus_to_loopback_ipv4(1_234_567)
    assert cell.virtual_clock.current_tick == 0
    assert not cell.dirty

    # Copy-on-write snapshot shares immutable vector until mutated
    snap = cell.snapshot_cow()
    assert snap.specialist_vector is cell.specialist_vector
    new_vec = np.ones(256, dtype=np.float32)
    cell.copy_on_write_update_vector(new_vec)
    assert cell.dirty
    assert snap.specialist_vector is not cell.specialist_vector

    # O(1) algebraic jump across 10^9 steps
    nav = cell.wake_and_jump(1_000_000_000, interpreter="python")
    assert nav["virtual_tick"] == 1_000_000_000
    assert cell.virtual_clock.total_jumped_steps == 1_000_000_000
    assert cell.virtual_clock.wake_count == 1
    assert cell.vlkc_capsule.observable_time["tick"] == 1_000_000_000

    # SparseClock rejects negative delta
    clk = SparseClock()
    with pytest.raises(Fab16MLocusError):
        clk.jump(-1)


# ============================================================================
# (b) Bounded Hot-VM LRU Eviction Across Full 16,777,216 Space
# ============================================================================


def test_bounded_hot_vms_lru_over_full_24bit_space() -> None:
    max_hot = 16
    mesh = Fab16MMesh("fab16m-lru-test", max_hot_vms=max_hot, directory_size=32)

    # Address 120 scattered loci spanning [0, 16_777_215] including both endpoints
    scattered = [0, 1, 255, 65536, 4_194_304, 8_388_608, 12_582_912, 16_777_214, 16_777_215]
    rng = np.random.default_rng(77)
    scattered.extend(int(x) for x in rng.integers(0, ADDRESS_SPACE_SIZE, size=111))

    for locus in scattered:
        cell = mesh.wake_vm(locus)
        assert cell.locus_id == locus
        assert len(mesh.hot_vms) <= max_hot

    assert len(mesh.hot_vms) == max_hot
    assert mesh.evicted_count >= len(set(scattered)) - max_hot
    # Most recently accessed locus must remain resident at the MRU tail
    assert list(mesh.hot_vms.keys())[-1] == scattered[-1]


# ============================================================================
# (c) Live WSL2 127.a.b.c Loopback Hop & Heterogeneous VLKC Bit-Identical Parity
# ============================================================================


def test_heterogeneous_vlkc_parity_rust_python_hooks_and_wsl2() -> None:
    mesh = Fab16MMesh(
        "fab16m-parity-test",
        max_hot_vms=16,
        realizers=["python_exact", "rust_native"] if BRIDGE.is_native_loaded else ["python_exact"],
    )

    # Register an injectable simulated browser_wasm realizer hook (exact VLKC stepper)
    def browser_wasm_hook(wire_in: bytes, delta_steps: int, _locus_id: int) -> tuple[bytes, str]:
        return BRIDGE.capsule_step_binary(wire_in, delta_steps, force_python=True)

    mesh.register_realizer_hook("browser_wasm", browser_wasm_hook)

    locus = 0x2A0D07  # 127.42.13.7
    assert locus_to_loopback_ipv4(locus) == "127.42.13.7"

    exec_res = mesh.execute_locus_heterogeneous(locus, steps=10_000, try_wsl2=True)
    assert exec_res["bit_identical"] is True
    assert "python_exact" in exec_res["realizers_executed"]
    assert "browser_wasm" in exec_res["realizers_executed"]
    if BRIDGE.is_native_loaded:
        assert "rust_native" in exec_res["realizers_executed"]
        assert (
            exec_res["realizer_wire_sha256s"]["rust_native"]
            == exec_res["realizer_wire_sha256s"]["python_exact"]
        )

    # Verify WSL2 live 127.a.b.c loopback hop if WSL2 responded on this host
    if "wsl2_loopback" in exec_res["realizers_executed"]:
        assert exec_res["wsl2_hop"] is not None
        assert exec_res["wsl2_hop"]["ip"] == "127.42.13.7"
        assert (
            exec_res["realizer_wire_sha256s"]["wsl2_loopback"]
            == exec_res["realizer_wire_sha256s"]["python_exact"]
        )

    # Verify tampered remote hook is rejected fail-closed
    bad_mesh = Fab16MMesh("fab16m-bad-hook", max_hot_vms=8)

    def corrupted_peer_hook(wire_in: bytes, delta_steps: int, _locus_id: int) -> bytes:
        # Step by wrong delta_steps to simulate silent divergence
        w_out, _ = BRIDGE.capsule_step_binary(wire_in, delta_steps + 1, force_python=True)
        return w_out

    bad_mesh.register_realizer_hook("remote_peer", corrupted_peer_hook)
    with pytest.raises(Fab16MMeshError, match="VLKC parity mismatch"):
        bad_mesh.execute_locus_heterogeneous(42, steps=100, try_wsl2=False)


def test_wsl2_loopback_graceful_boundary_locus() -> None:
    # Locus 0 (127.0.0.0) and 16_777_215 (127.255.255.255) must return None gracefully
    cap0 = build_locus_capsule(0)
    assert run_wsl2_loopback_vlkc_hop(0, cap0.to_vlkc_binary(), 10) is None
    cap_end = build_locus_capsule(ADDRESS_SPACE_SIZE - 1)
    assert run_wsl2_loopback_vlkc_hop(ADDRESS_SPACE_SIZE - 1, cap_end.to_vlkc_binary(), 10) is None


# ============================================================================
# (d) converse(): Coarse-to-Fine MRL Routing, Associative Merge & Online LoRA
# ============================================================================


def test_converse_mrl_routing_associative_merge_and_online_lora() -> None:
    mesh = Fab16MMesh(
        "fab16m-converse-v1",
        max_hot_vms=16,
        mrl_coarse_dim=128,
        mrl_fine_dim=256,
        directory_size=48,
        enable_wsl2_loopback=False,
    )
    assert mesh.wh_fidelity_ppm >= 999_000

    # Snapshot top specialist LoRA weights before online training
    pre_routes = mesh.route_query("sheaf algebra virtual layer kernel capsule", top_k=4)
    assert len(pre_routes) == 4
    top_domain = pre_routes[0].specialist_domain
    lora_b_before = mesh.fleet.specialists[top_domain].lora_b.copy()

    result = mesh.converse(
        "sheaf algebra virtual layer kernel capsule",
        top_k=4,
        steps=1000,
        online_train=True,
    )

    assert len(result["routed_loci"]) == 4
    assert result["routed_loci"] == sorted(result["routed_loci"])
    assert result["merged_embedding"].shape == (256,)
    assert result["merge_max_order_err"] < 1e-12
    assert result["merge_order_err_ppm"] == 0
    assert result["online_delta_applied"] is True
    assert result["online_train_report"] is not None

    # Verify online LoRA delta actually updated specialist weights
    lora_b_after = mesh.fleet.specialists[top_domain].lora_b
    assert not np.allclose(lora_b_before, lora_b_after)

    # Verify emitted canonical vl.fab16m-mesh.v1 receipt
    rcpt = result["receipt"]
    ok, errs = verify_fab16m_mesh_receipt(rcpt)
    assert ok, f"Receipt failed verification: {errs}"
    assert set(rcpt.keys()) == FAB16M_MESH_REQUIRED_KEYS
    assert len(rcpt) == 16
    assert rcpt["schema"] == FAB16M_MESH_SCHEMA
    assert rcpt["address_space_size"] == 16_777_216
    assert rcpt["hot_vm_count"] <= rcpt["max_hot_vms"]
    assert rcpt["vm_steps_verified"] == 4000
    assert rcpt["bit_identical"] is True
    assert rcpt["mrl_coarse_dim"] == 128
    assert rcpt["mrl_fine_dim"] == 256
    assert rcpt["merge_order_err_ppm"] == 0
    assert rcpt["online_delta_applied"] is True
    # Must encode cleanly as zero-float canonical-metadata-v1
    encoded = encode_canonical_metadata_v1(rcpt)
    assert encoded.endswith(b"\n")


# ============================================================================
# (e) `vl.fab16m-mesh.v1` Receipt Determinism & Fail-Closed Tamper Rejection
# ============================================================================


def test_receipt_determinism_and_tamper_rejection() -> None:
    kwargs = dict(
        mesh_id="fab16m-det-mesh",
        routed_loci=[16_777_214, 1, 65537, 42],
        hot_vm_count=4,
        max_hot_vms=64,
        realizers_used=["rust_native", "python_exact"],
        vm_steps_verified=4000,
        bit_identical=True,
        mrl_coarse_dim=128,
        mrl_fine_dim=256,
        merge_order_err_ppm=0,
        online_delta_applied=True,
        query_digest=sha256_hex(b"query"),
        answer_digest=sha256_hex(b"answer"),
    )
    r1 = build_fab16m_mesh_receipt(**kwargs)
    r2 = build_fab16m_mesh_receipt(**kwargs)
    assert r1 == r2
    assert r1["routed_loci"] == [1, 42, 65537, 16_777_214]
    assert r1["realizers_used"] == ["python_exact", "rust_native"]
    assert verify_fab16m_mesh_receipt(r1) == (True, [])

    # 1. Missing key / extra key
    missing = copy.deepcopy(r1)
    del missing["answer_digest"]
    assert verify_fab16m_mesh_receipt(missing)[0] is False

    extra = {**r1, "rogue": 1}
    assert verify_fab16m_mesh_receipt(extra)[0] is False

    # 2. Float injection (zero-float canonical-metadata-v1)
    flt = copy.deepcopy(r1)
    flt["merge_order_err_ppm"] = 0.0
    assert verify_fab16m_mesh_receipt(flt)[0] is False

    # 3. Single-field tampering must fail verification
    tamper_cases = [
        ("schema", "vl.fab16m-mesh.v2"),
        ("mesh_id", "   "),
        ("address_space_size", 65536),
        ("routed_loci", []),
        ("routed_loci", [100, 50]),
        ("routed_loci", [ADDRESS_SPACE_SIZE]),
        ("hot_vm_count", 0),
        ("hot_vm_count", 65),
        ("max_hot_vms", 2),
        ("realizers_used", ["unknown_realizer"]),
        ("realizers_used", ["rust_native", "python_exact"]),
        ("vm_steps_verified", 0),
        ("bit_identical", False),
        ("mrl_coarse_dim", 0),
        ("mrl_fine_dim", 64),
        ("merge_order_err_ppm", 1001),
        ("online_delta_applied", 1),
        ("query_digest", "not-a-hex64"),
        ("answer_digest", "A" * 64),
        ("receipt_digest", "0" * 64),
    ]
    for field_name, bad_val in tamper_cases:
        bad = copy.deepcopy(r1)
        bad[field_name] = bad_val
        ok, errs = verify_fab16m_mesh_receipt(bad)
        assert not ok, f"Tampered field {field_name}={bad_val!r} unexpectedly passed!"
        assert errs

    # 4. Valid field mutation without recomputing receipt_digest must fail digest check
    mutated = copy.deepcopy(r1)
    mutated["vm_steps_verified"] = 4001
    ok, errs = verify_fab16m_mesh_receipt(mutated)
    assert not ok
    assert any("receipt_digest mismatch" in e for e in errs)
    assert VALID_REALIZERS == frozenset(
        {
            "browser_wasm",
            "node_wasm",
            "rust_native",
            "python_exact",
            "wsl2_loopback",
            "gpu_cuda",
            "gcpu_drive",
            "remote_peer",
        }
    )
