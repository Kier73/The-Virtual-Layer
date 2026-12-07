"""Stage 15 Pillar 2 Verification Tests — Causal-Clock Zero-Idle OS (Frontier II)
& Holographic Physical-Layer Medium-as-RAM (Frontier III).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from adapters.causal_hologram import (
    CAUSAL_CLOCK_SCHEMA,
    HOLOGRAPHIC_MEDIUM_SCHEMA,
    AgentTransmission,
    CausalClockError,
    CausalClockOS,
    CausalEvent,
    HologramDecisionStatus,
    HolographicMediumBus,
    HolographicMediumError,
    kl_divergence,
    verify_causal_clock_receipt,
    verify_holographic_receipt,
    walsh_hadamard_matrix,
)
from adapters.fab16m_mesh.locus import ADDRESS_SPACE_SIZE, SparseVMCell


# ---------------------------------------------------------------------------
# Pillar 2a: Causal-Clock Zero-Idle OS (Frontier II)
# ---------------------------------------------------------------------------


def test_kl_divergence_exact_properties_and_validation() -> None:
    p = [0.25, 0.25, 0.25, 0.25]
    assert kl_divergence(p, p) == 0.0

    q = [0.7, 0.1, 0.1, 0.1]
    d = kl_divergence(q, p)
    expected = 0.7 * math.log(0.7 / 0.25) + 3 * 0.1 * math.log(0.1 / 0.25)
    assert math.isclose(d, expected, rel_tol=1e-12, abs_tol=1e-12)
    assert d > 0.0

    # Infinite surprise when observed puts positive mass on zero-probability predicted bin
    assert math.isinf(kl_divergence([0.5, 0.5], [1.0, 0.0]))

    # Validation guards
    with pytest.raises(CausalClockError):
        kl_divergence([-0.1, 1.1], [0.5, 0.5])
    with pytest.raises(CausalClockError):
        kl_divergence([0.0, 0.0], [0.5, 0.5])
    with pytest.raises(CausalClockError):
        kl_divergence([0.5, 0.5], [0.3, 0.3, 0.4])


def test_causal_clock_zero_idle_wakes_on_predictable_stream() -> None:
    os_inst = CausalClockOS(pool_size=16_384, epsilon_kl=0.05)
    prior = (0.70, 0.20, 0.07, 0.03)
    loci = [1, 42, 65_537, 16_000_000]
    for lid in loci:
        os_inst.register_prior(lid, prior)

    # Prior registration alone must NOT instantiate any VM cell
    assert os_inst.instantiated_loci == 0

    for i in range(1_000):
        lid = loci[i % len(loci)]
        # Slight perturbation well within epsilon_kl = 0.05
        obs = (0.695, 0.205, 0.070, 0.030)
        res = os_inst.observe_event(lid, obs)
        assert res.woke is False
        assert res.delta_jumped == 0
        assert res.kl_divergence <= 0.05
        assert res.causal_tick == 0

    assert os_inst.wall_ticks == 1_000
    assert os_inst.causal_ticks == 0
    assert os_inst.active_steps == 0
    assert os_inst.conventional_steps == 1_000
    assert os_inst.idle_wakes_avoided == 1_000
    assert os_inst.instantiated_loci == 0
    assert os_inst.energy_ratio_ppm == 0

    receipt = os_inst.build_receipt()
    verified = verify_causal_clock_receipt(receipt)
    assert verified["schema"] == CAUSAL_CLOCK_SCHEMA
    assert verified["address_space_size"] == ADDRESS_SPACE_SIZE
    assert verified["energy_ratio_ppm"] == 0


def test_causal_clock_surprise_spike_exact_o1_jump_catchup() -> None:
    target_locus = 0xABCDEF  # 11,259,375 inside 16.7M 24-bit address space
    os_inst = CausalClockOS(pool_size=65_536, epsilon_kl=0.05, prior_smoothing_alpha=1.0)
    calm_prior = (0.85, 0.10, 0.03, 0.02)
    os_inst.register_prior(target_locus, calm_prior)

    # 500 predictable wall ticks -> zero wakes
    for _ in range(500):
        r = os_inst.observe_event(target_locus, calm_prior)
        assert r.woke is False
    assert os_inst.causal_ticks == 0
    assert os_inst.get_cell(target_locus) is None

    # Wall tick 501: genuine surprise spike -> wakes ONLY target_locus with O(1) jump of 501 steps
    spike_dist = (0.02, 0.03, 0.10, 0.85)
    wake_res = os_inst.observe_event(target_locus, spike_dist)
    assert wake_res.woke is True
    assert wake_res.kl_divergence > 0.05
    assert wake_res.wall_tick == 501
    assert wake_res.causal_tick == 1
    assert wake_res.delta_jumped == 501
    assert wake_res.virtual_tick == 501
    assert os_inst.instantiated_loci == 1

    # Bit-exact parity with standalone SparseVMCell O(1) VLKC algebraic jump
    ref_cell = SparseVMCell.spawn(target_locus, dim=128)
    ref_cell.wake_and_jump(501)
    assert wake_res.capsule_digest == ref_cell.vlkc_capsule.capsule_digest

    # Subsequent event matching the newly adapted prior does NOT wake the VM
    calm_after = os_inst.observe_event(target_locus, spike_dist)
    assert calm_after.woke is False
    assert calm_after.causal_tick == 1
    assert calm_after.virtual_tick == 501


def test_causal_clock_sparse_novelty_energy_ratio_under_10000_ppm() -> None:
    # (a) Single-event stream: 2,000 events with 10 genuine surprise spikes -> 5,000 ppm (200x savings)
    os_stream = CausalClockOS(pool_size=4096, epsilon_kl=0.05, prior_smoothing_alpha=1.0)
    base = (0.80, 0.10, 0.05, 0.05)
    spike = (0.05, 0.05, 0.10, 0.80)
    os_stream.register_prior(100, base)

    spike_ticks = set(range(100, 2000, 200))  # 10 spikes
    for t in range(1, 2001):
        # Pass explicit predicted_dist=base so each of the 10 spikes is genuinely surprising
        obs = spike if t in spike_ticks else base
        os_stream.observe_event(100, obs, predicted_dist=base, update_prior=False)

    assert os_stream.active_steps == 10
    assert os_stream.conventional_steps == 2000
    assert os_stream.idle_wakes_avoided == 1990
    assert os_stream.energy_ratio_ppm == 5000
    assert os_stream.energy_ratio_ppm < 10_000  # >100x work reduction

    # (b) Pool-level sparse tick across 16,384 monitored loci over 100 wall ticks
    os_pool = CausalClockOS(pool_size=16_384, epsilon_kl=0.05)
    for tick in range(1, 101):
        if tick % 10 == 0:
            lid = 1000 + tick
            os_pool.step_pool_tick([CausalEvent(locus_id=lid, observed_dist=(0.97, 0.01, 0.01, 0.01))])
        else:
            os_pool.step_pool_tick(())

    assert os_pool.conventional_steps == 100 * 16_384
    assert os_pool.active_steps == 10
    assert os_pool.idle_wakes_avoided == 100 * 16_384 - 10
    assert os_pool.energy_ratio_ppm < 100  # >10,000x work reduction!
    verify_causal_clock_receipt(os_pool.build_receipt())


def test_causal_clock_deterministic_digests_and_tamper_rejection() -> None:
    def run_once() -> dict[str, object]:
        inst = CausalClockOS(os_id="det-test-os", pool_size=2048, epsilon_kl=0.05)
        events = [
            CausalEvent(locus_id=7, observed_dist=(0.25, 0.25, 0.25, 0.25)),  # matches default uniform
            CausalEvent(locus_id=7, observed_dist=(0.91, 0.03, 0.03, 0.03)),  # surprise -> wake
            CausalEvent(locus_id=999_999, observed_dist=(0.02, 0.02, 0.02, 0.94)),  # surprise -> wake
            CausalEvent(locus_id=7, observed_dist=(0.91, 0.03, 0.03, 0.03)),  # adapted -> sleep
        ]
        inst.observe_stream(events)
        return inst.build_receipt()

    r1 = run_once()
    r2 = run_once()
    assert r1 == r2
    assert r1["state_digest"] == r2["state_digest"]
    assert r1["receipt_digest"] == r2["receipt_digest"]
    verify_causal_clock_receipt(r1)

    # Tampering must fail closed
    tampered_ppm = copy.deepcopy(r1)
    tampered_ppm["energy_ratio_ppm"] = 0
    with pytest.raises(CausalClockError):
        verify_causal_clock_receipt(tampered_ppm)

    tampered_digest = copy.deepcopy(r1)
    tampered_digest["receipt_digest"] = "0" * 64
    with pytest.raises(CausalClockError):
        verify_causal_clock_receipt(tampered_digest)


# ---------------------------------------------------------------------------
# Pillar 2b: Holographic Physical-Layer Medium-as-RAM (Frontier III)
# ---------------------------------------------------------------------------


def _make_unit_embeddings(k: int, dim: int, seed: int = 20261207) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((k, dim)).astype(np.float64)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs


def test_sylvester_walsh_hadamard_orthogonality() -> None:
    for r in (4, 8, 16, 32):
        h = walsh_hadamard_matrix(r)
        assert h.shape == (r, r)
        assert np.allclose(h @ h.T, r * np.eye(r), atol=1e-12)
        assert np.allclose(h.T @ h, r * np.eye(r), atol=1e-12)


def test_holographic_medium_multi_agent_superposition_and_bf16() -> None:
    bus = HolographicMediumBus(order_r=16, dim=128, acceptance_radius=0.45, null_conflict_radius=0.55)
    vecs = _make_unit_embeddings(8, 128, seed=101)
    alphas = [1.0, 0.75, 1.25, -0.9, 1.5, 0.6, -1.1, 0.85]

    # 1. Clean physical medium
    frame_clean = bus.transmit(vecs, alphas=alphas, noise_std=0.0, seed=42)
    out_clean = bus.receive(frame_clean, reference_vectors=vecs)
    assert out_clean.status == HologramDecisionStatus.AUTHORIZED
    assert out_clean.decoded_vectors is not None
    assert np.allclose(out_clean.decoded_vectors, vecs, atol=1e-12)
    assert out_clean.receipt["min_cosine_ppm"] == 1_000_000
    verify_holographic_receipt(out_clean.receipt)

    # 2. Low-noise physical channel (noise_std = 1e-4) -> cos > 0.9999
    frame_low = bus.transmit(vecs, alphas=alphas, noise_std=1e-4, seed=43)
    out_low = bus.receive(frame_low, reference_vectors=vecs)
    assert out_low.status == HologramDecisionStatus.AUTHORIZED
    assert out_low.decoded_vectors is not None
    assert out_low.pilot_distance + out_low.uncertainty_radius < bus.acceptance_radius
    for i in range(8):
        cos = float(
            np.dot(vecs[i], out_low.decoded_vectors[i])
            / (np.linalg.norm(vecs[i]) * np.linalg.norm(out_low.decoded_vectors[i]))
        )
        assert cos > 0.9999
    assert out_low.receipt["min_cosine_ppm"] >= 999_900
    verify_holographic_receipt(out_low.receipt)

    # 3. BF16 M1-page transport mode -> cos > 0.9999
    frame_bf16 = bus.transmit(vecs, alphas=alphas, noise_std=0.0, bf16_transport=True, seed=44)
    out_bf16 = bus.receive(frame_bf16, reference_vectors=vecs)
    assert out_bf16.status == HologramDecisionStatus.AUTHORIZED
    assert out_bf16.decoded_vectors is not None
    assert out_bf16.receipt["min_cosine_ppm"] >= 999_900


def test_holographic_medium_in_transit_linear_combination_readout() -> None:
    bus = HolographicMediumBus(order_r=16, dim=128)
    vecs = _make_unit_embeddings(6, 128, seed=202)
    alphas = [1.2, -0.8, 0.5, 1.5, -1.0, 0.9]
    txs = [
        AgentTransmission(agent_id=f"eg2_sp_{i}", slot=i * 2, vector=vecs[i], alpha=alphas[i])
        for i in range(6)
    ]

    frame = bus.transmit(txs, noise_std=0.0, seed=7)
    weights = [0.35, -0.20, 0.50, 0.15, -0.40, 0.60]

    # (a) Compensated readout: directly computes sum_k w_k v_k in transit
    out_comp = bus.read_linear_combination(frame, weights, compensate_tx_weights=True)
    assert out_comp.status == HologramDecisionStatus.AUTHORIZED
    assert out_comp.linear_combination is not None
    expected_comp = np.tensordot(np.asarray(weights), vecs, axes=(0, 0))
    assert np.allclose(out_comp.linear_combination, expected_comp, atol=1e-12)

    # (b) Uncompensated readout: directly computes sum_k (w_k * alpha_k) v_k in transit
    out_raw = bus.read_linear_combination(frame, weights, compensate_tx_weights=False)
    assert out_raw.status == HologramDecisionStatus.AUTHORIZED
    assert out_raw.linear_combination is not None
    expected_raw = np.tensordot(np.asarray(weights) * np.asarray(alphas), vecs, axes=(0, 0))
    assert np.allclose(out_raw.linear_combination, expected_raw, atol=1e-12)

    # (c) Low-noise in-transit linear combination preserves cos > 0.9999
    frame_noisy = bus.transmit(txs, noise_std=1e-4, seed=9)
    out_noisy = bus.read_linear_combination(frame_noisy, weights, compensate_tx_weights=True)
    assert out_noisy.status == HologramDecisionStatus.AUTHORIZED
    assert out_noisy.linear_combination is not None
    cos = float(
        np.dot(expected_comp, out_noisy.linear_combination)
        / (np.linalg.norm(expected_comp) * np.linalg.norm(out_noisy.linear_combination))
    )
    assert cos > 0.9999


def test_holographic_medium_rayleigh_fail_closed_refusal_and_tamper_check() -> None:
    bus = HolographicMediumBus(
        order_r=16,
        dim=128,
        acceptance_radius=0.45,
        null_conflict_radius=0.55,
        uncertainty_sigma=3.0,
    )
    vecs = _make_unit_embeddings(4, 128, seed=303)

    # 1. High channel noise breaches Rayleigh uncertainty ball: |y - qQ_k| + eps >= R
    frame_high_noise = bus.transmit(vecs, noise_std=0.15, seed=99)
    out_refused = bus.receive(frame_high_noise, combination_weights=[0.25, 0.25, 0.25, 0.25])
    assert out_refused.status == HologramDecisionStatus.REFUSED
    assert out_refused.decoded_vectors is None
    assert out_refused.linear_combination is None
    assert out_refused.pilot_distance + out_refused.uncertainty_radius >= bus.acceptance_radius
    assert out_refused.receipt["schema"] == HOLOGRAPHIC_MEDIUM_SCHEMA
    assert out_refused.receipt["status"] == "REFUSED"
    assert out_refused.receipt["min_cosine_ppm"] is None
    verify_holographic_receipt(out_refused.receipt)

    # 2. Unannounced jamming/interference into the medium (declared noise_std=0.0) caught by null slots!
    rng = np.random.default_rng(777)
    jammer = rng.normal(0.0, 0.20, size=(16, 128))
    frame_jammed = bus.transmit(vecs, noise_std=0.0, interference=jammer, seed=100)
    out_jammed = bus.receive(frame_jammed)
    assert out_jammed.status == HologramDecisionStatus.REFUSED
    assert out_jammed.decoded_vectors is None
    assert out_jammed.null_slot_noise_std > 0.10
    assert out_jammed.uncertainty_radius >= bus.acceptance_radius

    # 3. Destructive interference driving pilot into null conflict zone -> REFUSED
    pilot_target = bus.pilot_targets[bus.pilot_symbol]
    frame_null = bus.transmit(vecs, noise_std=0.0, pilot_interference=-pilot_target, seed=101)
    out_null = bus.receive(frame_null)
    assert out_null.status == HologramDecisionStatus.REFUSED
    assert out_null.reason == "destructive_interference_null_zone"
    assert out_null.decoded_vectors is None

    # 4. Tampered holographic receipt fails closed
    tampered = copy.deepcopy(out_refused.receipt)
    tampered["status"] = "AUTHORIZED"
    with pytest.raises(HolographicMediumError):
        verify_holographic_receipt(tampered)
