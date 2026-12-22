"""Stage 17 Pillar 3 — Live Integration & Fail-Closed Refusal Tests for `adapters.ecosystem_bridge`.

Directly invokes live code from ALL THREE sibling `VL-E` repositories (zero mocks):
1. `R-CPU-main` (`rcpu_bridge.py`) -> `ExternalMemoryBus` (`PhysicalSignalSpaceMount`),
   `Signal8Backend`, `ReceiverHypervisor`, `EffectLedger`, `CasQuantumRegister`, `Ed25519QuorumCluster`.
2. Synced `Structural-Vision-main` (`bbf236e8`, `structural_vision_bridge.py`) ->
   Exact affine dual obstructions, direct-sum weighted-matroid linear acquisition,
   and iterative polynomial hypothesis frontier (`EXACT` vs `INDETERMINATE`).
3. Synced `VL-Math` (`dd5c358` + `upstream/feat/invariant-contract-calculus`, `vlmath_bridge.py`) ->
   Cross-repo Lean 4 contract verification of `BinaryAffineCertificate`, `FiniteAffineCertificate`,
   `AdaptiveRouting`, and `ObservationContinuity` (live `FileVisor` + `vl.session` + `vl.handles`).
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import itertools
import math
from pathlib import Path
import tempfile
from typing import Any

import pytest

from adapters.algosolve_bridge.bqp_obstruction import build_binary_affine_certificate
from adapters.ecosystem_bridge import (
    LeanRegimeRoutingCounts,
    PhysicalSignalSpaceMount,
    RCPUHypervisorBridge,
    SIGNAL_FRAME_BYTES,
    VLMathBridgeError,
    analyze_affine_obstructions,
    analyze_polynomial_hypothesis_frontier,
    analyze_rayleigh_ball,
    build_acoustic_qpsk_substrate,
    build_finite_affine_certificate_fp,
    create_pilot_equalizer,
    discover_rcpu_repo,
    discover_structural_vision_repo,
    discover_vlmath_repo,
    load_empirical_acoustic_wav,
    load_rcpu_module,
    load_structural_vision_modules,
    mount_physical_signal_space,
    plan_weighted_matroid_acquisition,
    rcpu_runtime_info,
    run_cross_repo_contract_audit,
    structural_vision_runtime_info,
    verify_affine_obstruction_witness,
    verify_finite_affine_packet_lean,
    verify_vl_binary_affine_packet_against_lean,
    vlmath_runtime_info,
)
from vl.authority import (
    AuthorityRefusedError,
    CasQuantumRegister,
    Ed25519QuorumCluster,
    EffectLedger,
    ReceiverHypervisor,
)
from vl.canonical import Ed25519Keypair, sha256_hex, validate_canonical_metadata_v1
from vl.external_bus import ExternalBusError, ExternalMemoryBus
from vl.ground import NavigationCostVector
from vl.signal import SIGNAL8_GROUND
from vl.triad import EpistemicStatus


def _make_rcpu_obs(
    rcpu_mod: Any,
    sample: complex,
    *,
    sources: tuple[str, ...] = ("tx-a", "tx-b"),
    tick: int = 0,
    uncertainty_radius: float = 0.05,
    domain: str = "sim.iq",
) -> Any:
    mag = abs(sample)
    phase = math.atan2(sample.imag, sample.real) if mag > 0.0 else 0.0
    return rcpu_mod.PhysicalObservation(
        domain=domain,
        symbol_tick=tick,
        monotonic_ns=tick + 100,
        raw_i=sample.real,
        raw_q=sample.imag,
        phase_rad=phase,
        magnitude=mag,
        contributing_sources=sources,
        uncertainty_radius=uncertainty_radius,
    )


# ============================================================================
# 1. Live Discovery & Zero-Mock Provenance Across All Three Sibling Repos
# ============================================================================


def test_live_sibling_discovery_and_zero_mocks() -> None:
    rcpu_root = discover_rcpu_repo()
    sv_root, sv_src = discover_structural_vision_repo()
    vlmath_root = discover_vlmath_repo()

    rcpu_info = rcpu_runtime_info(rcpu_root)
    sv_info = structural_vision_runtime_info(sv_root)
    vlmath_info = vlmath_runtime_info(vlmath_root)

    # Confirm all 3 sibling repos are physically resolved outside The Virtual Layer (zero mocks/vendoring).
    assert rcpu_info["available"] is True
    assert Path(rcpu_info["module_file"]).resolve().is_relative_to(rcpu_root)
    assert rcpu_info["has_signal8"] and rcpu_info["has_qam_gate"] and rcpu_info["has_pilot_tracker"]
    assert rcpu_info["has_acoustic_substrate"] and rcpu_info["has_vl_authority_bridge"]
    assert "live_18khz_authorized.wav" in rcpu_info["empirical_acoustic_wavs"]
    assert "live_4khz_low_snr_refusal.wav" in rcpu_info["empirical_acoustic_wavs"]

    assert sv_info["available"] is True
    assert sv_info["head_commit"] is not None and len(sv_info["head_commit"]) >= 7
    import subprocess as _sp
    anc = _sp.run(
        ["git", "-C", str(sv_root), "merge-base", "--is-ancestor", "bbf236e", "HEAD"],
        capture_output=True,
        check=False,
    )
    assert anc.returncode == 0, f"Structural-Vision HEAD {sv_info['head_commit']} is not a descendant of bbf236e"
    assert sv_info["has_affine_obstruction"] is True
    assert sv_info["has_linear_acquisition_engine"] is True
    assert sv_info["has_polynomial_hypothesis_frontier"] is True
    _, sv_mods = load_structural_vision_modules(sv_root)
    for mod in sv_mods.values():
        assert Path(mod.__file__).resolve().is_relative_to(sv_src)

    assert vlmath_info["available"] is True
    assert vlmath_info["all_lean_contracts_verified"] is True
    for name in ("BinaryAffineCertificate", "FiniteAffineCertificate", "AdaptiveRouting", "ObservationContinuity"):
        assert vlmath_info["modules"][name]["verified"] is True
        assert vlmath_info["modules"][name]["missing_required"] == []


# ============================================================================
# 2. R-CPU Bridge: SimIQ + Pilot Equalization + Signal8 + ExternalMemoryBus + Quorum
# ============================================================================


def test_rcpu_sim_iq_pilot_equalization_signal8_external_bus_and_ed25519_quorum() -> None:
    _, rcpu = load_rcpu_module()

    sim = rcpu.SimIQBus(
        domain_name="sim.iq.stage17",
        medium_gain=0.72,
        medium_phase_rad=1.05,
        noise_std=0.012,
        uncertainty_sigma=3.0,
        seed=77,
    )
    tracker = create_pilot_equalizer(window_size=4, min_pilots=2, uncertainty_sigma=3.0)

    # Calibrate live PilotChannelTracker with 4 known QPSK pilot ticks (quorum=2).
    for tick, label in enumerate(("Q0", "Q1", "Q2", "Q3")):
        sym = rcpu.QPSK_SYMBOLS[label]
        sim.excite(rcpu.EmitterBurst("tx-alpha", tick, sym))
        sim.excite(rcpu.EmitterBurst("tx-beta", tick, sym))
        tracker.add_pilot(2.0 * sym, sim.observe(tick))
    assert tracker.current_estimate is not None
    assert tracker.current_estimate.is_identifiable is True

    payload = ("Q3", "Q0", "Q2", "Q1")
    for offset, label in enumerate(payload):
        tick = 4 + offset
        sym = rcpu.QPSK_SYMBOLS[label]
        sim.excite(rcpu.EmitterBurst("tx-alpha", tick, sym))
        sim.excite(rcpu.EmitterBurst("tx-beta", tick, sym))

    with tempfile.TemporaryDirectory(prefix="vl_rcpu_bus_") as tmp:
        wal_path = Path(tmp) / "rcpu_wal.jsonl"
        ledger = EffectLedger(wal_path)
        cas = CasQuantumRegister()
        signers = {
            "node-a": Ed25519Keypair.from_seed(bytes([11] * 32)),
            "node-b": Ed25519Keypair.from_seed(bytes([22] * 32)),
            "node-c": Ed25519Keypair.from_seed(bytes([33] * 32)),
        }
        quorum = Ed25519QuorumCluster("vl.stage17.rcpu", signers)

        bridge = RCPUHypervisorBridge(
            expected_quorum=2,
            acceptance_radius=0.45,
            null_conflict_radius=0.55,
            observer=3,  # non-unit observer in (Z/8Z)* = {1,3,5,7}
            effect_ledger=ledger,
            cas_register=cas,
            quorum=quorum,
        )
        bus = ExternalMemoryBus(max_local_bytes=SIGNAL_FRAME_BYTES * 3)
        mount = mount_physical_signal_space(
            bus,
            "rcpu.sim_iq.rx",
            bridge,
            domain_name="sim.iq.stage17",
            equalizer=tracker,
            max_retained_frames=2,  # small ring to also verify bounded-ring eviction!
        )

        ingested = mount.ingest_substrate_ticks(sim, [4, 5, 6, 7], equalize=True, target_register="phase_reg")
        assert len(ingested) == 4
        assert cas.epoch == 4
        assert mount.total_frames == 4
        assert mount.total_bytes == 4 * SIGNAL_FRAME_BYTES
        assert mount.retained_bytes == 2 * SIGNAL_FRAME_BYTES

        expected_base = {"Q0": 1, "Q1": 3, "Q2": 5, "Q3": 7}
        for (idx, outcome), want_sym in zip(ingested, payload):
            assert outcome.admitted is True
            assert outcome.decoded_symbol == want_sym
            assert outcome.signal8_coordinate == (3 * expected_base[want_sym]) % 8
            assert outcome.hypervisor_verdict.decision == "ALLOW"
            assert outcome.rayleigh.is_strictly_interior is True
            assert outcome.tier4_receipt is not None
            assert outcome.tier4_receipt.quorum_certificate_digest is not None
            canon_rcpt = outcome.to_canonical_receipt()
            validate_canonical_metadata_v1(canon_rcpt)
            assert canon_rcpt["admitted"] is True

        # Retained tail frames (indices 2 and 3) read cleanly through ExternalMemoryBus with SHA-256 receipts.
        for idx, want_sym in ((2, "Q2"), (3, "Q1")):
            decoded, win_rcpt = mount.read_frame_via_bus(bus, idx)
            raw_win, _ = bus.read_window(mount.space_id, idx * SIGNAL_FRAME_BYTES, SIGNAL_FRAME_BYTES)
            assert sha256_hex(raw_win) == win_rcpt.sha256
            assert decoded["admitted"] is True
            assert decoded["equalized"] is True
            assert decoded["decoded_symbol"] == want_sym
            assert decoded["hypervisor_decision"] == "ALLOW"
            assert decoded["rayleigh_breach"] is False
        assert bus.peak_resident_bytes <= bus.max_local_bytes

        # Evicted frames (indices 0 and 1) fail closed when read uncached!
        with pytest.raises(ExternalBusError):
            bus.read_window(mount.space_id, 0, SIGNAL_FRAME_BYTES, bypass_cache=True)

        # Oversized window read exceeding ExternalMemoryBus.max_local_bytes fails closed!
        with pytest.raises(AuthorityRefusedError):
            bus.read_window(mount.space_id, 2 * SIGNAL_FRAME_BYTES, SIGNAL_FRAME_BYTES * 4)


# ============================================================================
# 3. R-CPU Bridge: Fail-Closed Refusal When Rayleigh Ball Breaches Boundary
# ============================================================================


def test_rcpu_rayleigh_ball_boundary_breach_and_fail_closed_refusal_controls() -> None:
    _, rcpu = load_rcpu_module()

    with tempfile.TemporaryDirectory(prefix="vl_rcpu_refuse_") as tmp:
        wal_path = Path(tmp) / "refuse_wal.jsonl"
        ledger = EffectLedger(wal_path)
        cas = CasQuantumRegister()
        bridge = RCPUHypervisorBridge(
            expected_quorum=2,
            acceptance_radius=0.45,
            null_conflict_radius=0.55,
            observer=1,
            effect_ledger=ledger,
            cas_register=cas,
            margin_escalate_threshold=0.05,
        )
        bus = ExternalMemoryBus(max_local_bytes=2048)
        mount = mount_physical_signal_space(bus, "rcpu.refusal", bridge)
        target_q0 = 2.0 * rcpu.QPSK_SYMBOLS["Q0"]

        # (a) Exact boundary equality: |y - qQ_0| + eps == R_acc (0.0 + 0.45 == 0.45 exact) -> MUST REFUSE!
        obs_exact_edge = _make_rcpu_obs(rcpu, target_q0, tick=1, uncertainty_radius=0.45)
        _, out_edge = mount.ingest_observation(obs_exact_edge)
        assert out_edge.admitted is False
        assert out_edge.stage == "signal_gate_refused"
        assert out_edge.rayleigh.ball_breaches_acceptance is True
        assert out_edge.rayleigh.rayleigh_margin == 0.0
        assert out_edge.gate_decision.status == rcpu.DecisionStatus.CONFLICT
        assert out_edge.hypervisor_verdict.decision == "REFUSE"

        # (b) Rayleigh uncertainty ball strictly breaches acceptance boundary (0.20 + 0.30 = 0.50 > 0.45).
        obs_breach = _make_rcpu_obs(rcpu, target_q0 + 0.20, tick=2, uncertainty_radius=0.30)
        idx_breach, out_breach = mount.ingest_observation(obs_breach)
        assert out_breach.admitted is False
        assert out_breach.gate_decision.reason == "uncertainty_crosses_acceptance_boundary"
        assert out_breach.hypervisor_verdict.decision == "REFUSE"
        decoded_breach, _ = mount.read_frame_via_bus(bus, idx_breach)
        assert decoded_breach["admitted"] is False
        assert decoded_breach["rayleigh_breach"] is True
        assert decoded_breach["hypervisor_decision"] == "REFUSE"

        # (c) Uncertainty ball intersects destructive-interference null zone (|y| - eps <= 0.55).
        obs_null = _make_rcpu_obs(rcpu, complex(0.60, 0.0), tick=3, uncertainty_radius=0.10)
        _, out_null = mount.ingest_observation(obs_null)
        assert out_null.admitted is False
        assert out_null.rayleigh.ball_intersects_null is True
        assert out_null.hypervisor_verdict.decision == "REFUSE"

        # (d) Insufficient quorum (1 distinct label) & excess quorum (3 distinct labels) -> REFUSE.
        _, out_low_q = mount.ingest_observation(
            _make_rcpu_obs(rcpu, target_q0, sources=("only-one",), tick=4, uncertainty_radius=0.05)
        )
        assert out_low_q.admitted is False
        assert out_low_q.gate_decision.status == rcpu.DecisionStatus.INSUFFICIENT_QUORUM
        assert out_low_q.hypervisor_verdict.decision == "REFUSE"

        _, out_high_q = mount.ingest_observation(
            _make_rcpu_obs(rcpu, target_q0, sources=("a", "b", "c"), tick=5, uncertainty_radius=0.05)
        )
        assert out_high_q.admitted is False
        assert out_high_q.gate_decision.status == rcpu.DecisionStatus.CONFLICT
        assert out_high_q.hypervisor_verdict.decision == "REFUSE"

        # (e) Unidentifiable channel equalization (eps_h = 0.60 / sqrt(8/2) = 0.30 >= gain = 0.25):
        #     strict=True raises ChannelEstimationError; strict=False inflates uncertainty -> fail-closed REFUSE!
        noisy_pilots = [
            rcpu.PilotSample(2.0 * rcpu.QPSK_SYMBOLS["Q0"], _make_rcpu_obs(rcpu, 0.5 * rcpu.QPSK_SYMBOLS["Q0"], tick=0, uncertainty_radius=0.60)),
            rcpu.PilotSample(2.0 * rcpu.QPSK_SYMBOLS["Q1"], _make_rcpu_obs(rcpu, 0.5 * rcpu.QPSK_SYMBOLS["Q1"], tick=1, uncertainty_radius=0.60)),
        ]
        est_unid = rcpu.estimate_channel(noisy_pilots, uncertainty_sigma=3.0)
        assert est_unid.is_identifiable is False
        raw_unid = _make_rcpu_obs(rcpu, 0.5 * rcpu.QPSK_SYMBOLS["Q0"], tick=6, uncertainty_radius=0.60)
        with pytest.raises(rcpu.ChannelEstimationError):
            est_unid.equalize(raw_unid, strict=True)
        eq_unid = est_unid.equalize(raw_unid, strict=False)
        assert eq_unid.metadata["channel_unidentifiable"] is True
        _, out_unid = mount.ingest_observation(eq_unid)
        assert out_unid.admitted is False
        assert out_unid.hypervisor_verdict.decision == "REFUSE"

        # (f) Signal8 zero-uncertainty refusal (unknown phase error != 0) & Voronoi ambiguity (>= pi/8).
        _, out_zero_unc = mount.ingest_observation(
            _make_rcpu_obs(rcpu, target_q0, tick=7, uncertainty_radius=0.0)
        )
        assert out_zero_unc.admitted is False
        assert out_zero_unc.stage == "signal8_refused"
        assert out_zero_unc.hypervisor_verdict.decision == "REFUSE"

        _, out_voronoi = mount.ingest_observation(
            _make_rcpu_obs(rcpu, target_q0, tick=8, uncertainty_radius=0.05),
            phase_error_bound=math.pi / 6.0,
        )
        assert out_voronoi.admitted is False
        assert out_voronoi.stage == "signal8_refused"
        assert out_voronoi.hypervisor_verdict.decision == "REFUSE"

        # (g) ReceiverHypervisor epistemic refusal (FITTED != CERTIFIED_GROUND), cost overflow, & tight-margin ESCALATE.
        _, out_fitted = mount.ingest_observation(
            _make_rcpu_obs(rcpu, target_q0, tick=9, uncertainty_radius=0.05),
            epistemic_status=EpistemicStatus.FITTED,
        )
        assert out_fitted.admitted is False
        assert out_fitted.stage == "hypervisor_refused"
        assert out_fitted.hypervisor_verdict.decision == "REFUSE"

        _, out_cost = mount.ingest_observation(
            _make_rcpu_obs(rcpu, target_q0, tick=10, uncertainty_radius=0.05),
            cost=NavigationCostVector(latency_ms=99999.0),
        )
        assert out_cost.admitted is False
        assert out_cost.stage == "hypervisor_refused"
        assert out_cost.hypervisor_verdict.decision == "REFUSE"

        # Tight positive margin (0.45 - (0.37 + 0.05) = 0.03 < 0.05) -> Hypervisor ESCALATE!
        _, out_tight = mount.ingest_observation(
            _make_rcpu_obs(rcpu, target_q0 + 0.37, tick=11, uncertainty_radius=0.05)
        )
        assert out_tight.admitted is False
        assert out_tight.stage == "hypervisor_refused"
        assert out_tight.hypervisor_verdict.decision == "ESCALATE"

        # Strict zero-side-effect invariant across ALL 11 refusals!
        assert cas.epoch == 0
        assert not wal_path.exists()
        assert bridge.stats()["admitted_count"] == 0
        assert bridge.stats()["rayleigh_breach_count"] >= 4


# ============================================================================
# 4. R-CPU Bridge: Acoustic QPSK Framing + Real Empirical Recorded WAV Captures
# ============================================================================


def test_rcpu_acoustic_qpsk_framing_and_real_empirical_wav_artifacts() -> None:
    _, rcpu = load_rcpu_module()

    # A. Synthetic framed QPSK acoustic packet -> channel delay/gain/AWGN -> matched-filter sync -> VL bus + Hypervisor.
    tx_payload = ("Q3", "Q1", "Q0", "Q2")
    sub_sim, cal_sim = build_acoustic_qpsk_substrate(
        tx_payload,
        carrier_hz=4_000.0,
        symbol_duration_s=0.03,
        delay_samples=85,
        gain=0.75,
        noise_std=0.004,
        seed=17,
    )
    assert cal_sim["pilot_count"] == len(rcpu.DEFAULT_PILOT_PREAMBLE)
    assert cal_sim["channel_estimate"] is not None

    bridge_sim = RCPUHypervisorBridge(expected_quorum=1, acceptance_radius=0.35, null_conflict_radius=0.30)
    bus = ExternalMemoryBus(max_local_bytes=4096)
    mount_sim = mount_physical_signal_space(bus, "acoustic.sim", bridge_sim, domain_name="acoustic.qpsk.vl")
    outcomes_sim = mount_sim.ingest_substrate_ticks(sub_sim, range(len(tx_payload)), equalize=False)
    assert [o.decoded_symbol for _, o in outcomes_sim] == list(tx_payload)
    assert all(o.admitted and o.hypervisor_verdict.decision == "ALLOW" for _, o in outcomes_sim)

    # B. Real recorded 18 kHz physical speaker-to-mic WAV from R-CPU-main -> 4/4 AUTHORIZED + ALLOW!
    sub_18k, cal_18k = load_empirical_acoustic_wav(
        "live_18khz_authorized.wav",
        payload_count=4,
        carrier_hz=18_000.0,
        symbol_duration_s=0.08,
        core_trim_fraction=0.28,
    )
    assert cal_18k["sync_coherence"] > 0.90
    bridge_18k = RCPUHypervisorBridge(expected_quorum=1, acceptance_radius=0.35, null_conflict_radius=0.30)
    mount_18k = mount_physical_signal_space(bus, "acoustic.empirical.18khz", bridge_18k)
    outcomes_18k = mount_18k.ingest_substrate_ticks(sub_18k, range(4), equalize=False)
    assert [o.decoded_symbol for _, o in outcomes_18k] == ["Q3", "Q0", "Q2", "Q1"]
    assert all(o.admitted and o.hypervisor_verdict.decision == "ALLOW" for _, o in outcomes_18k)

    # C. Real recorded physical low-SNR refusal control WAV -> 0/4 admitted, 4/4 Rayleigh breach REFUSE!
    sub_low, _ = load_empirical_acoustic_wav(
        "live_4khz_low_snr_refusal.wav",
        payload_count=4,
        carrier_hz=4_000.0,
        symbol_duration_s=0.08,
        core_trim_fraction=0.28,
    )
    with tempfile.TemporaryDirectory(prefix="vl_low_snr_") as tmp:
        wal = Path(tmp) / "low_snr.jsonl"
        cas = CasQuantumRegister()
        bridge_low = RCPUHypervisorBridge(
            expected_quorum=1,
            acceptance_radius=0.35,
            null_conflict_radius=0.30,
            effect_ledger=EffectLedger(wal),
            cas_register=cas,
        )
        mount_low = mount_physical_signal_space(bus, "acoustic.empirical.low_snr", bridge_low)
        outcomes_low = mount_low.ingest_substrate_ticks(sub_low, range(4), equalize=False)
        assert all((not o.admitted) and o.hypervisor_verdict.decision == "REFUSE" for _, o in outcomes_low)
        assert all(o.rayleigh.ball_breaches_acceptance for _, o in outcomes_low)
        assert cas.epoch == 0
        assert not wal.exists()

    # D. Real physical ambient silence WAV -> 0/4 admitted, 4/4 null-zone uncertainty refusal!
    sub_amb, _ = load_empirical_acoustic_wav(
        "live_ambient_silence_control.wav",
        payload_count=4,
        carrier_hz=4_000.0,
        symbol_duration_s=0.08,
        core_trim_fraction=0.28,
    )
    bridge_amb = RCPUHypervisorBridge(expected_quorum=1, acceptance_radius=0.35, null_conflict_radius=0.30)
    mount_amb = mount_physical_signal_space(bus, "acoustic.empirical.ambient", bridge_amb)
    outcomes_amb = mount_amb.ingest_substrate_ticks(sub_amb, range(4), equalize=False)
    assert all((not o.admitted) and o.hypervisor_verdict.decision == "REFUSE" for _, o in outcomes_amb)
    assert all(o.rayleigh.ball_intersects_null for _, o in outcomes_amb)

    # E. Digital zero silence -> fails closed at pilot frame sync with AcousticCaptureError!
    zero_cfg = rcpu.AcousticFrameConfig(carrier_hz=4_000.0, sample_rate_hz=48_000, symbol_duration_s=0.02)
    zero_sub = rcpu.AcousticCaptureSubstrate([0.0] * 15_000, payload_count=2, config=zero_cfg)
    with pytest.raises(rcpu.AcousticCaptureError):
        zero_sub.calibrate()


# ============================================================================
# 5. Structural-Vision (`bbf236e8`) Breakthrough 1: Affine Dual Obstructions
# ============================================================================


def test_structural_vision_affine_dual_obstruction_witnesses() -> None:
    # 4D state over GF(5): coordinates (0, 1) form a closed observable block; (2, 3) are hidden.
    prime = 5
    actions = [
        (
            "shift_mix",
            [
                [0, 1, 0, 0],
                [2, 1, 0, 0],
                [0, 0, 3, 1],
                [0, 0, 1, 4],
            ],
            [1, 3, 2, 4],
        ),
        (
            "scale_mix",
            [
                [1, 2, 0, 0],
                [0, 3, 0, 0],
                [0, 0, 2, 0],
                [0, 0, 0, 3],
            ],
            [4, 0, 1, 2],
        ),
    ]
    obs_rows = [[1, 0, 0, 0]]  # spans coordinates 0 and 1 via pullback closure (dim = 2 < 4)
    required_rows = [
        [0, 1, 0, 0],  # ALREADY observable (in Row(B)) -> no obstruction
        [0, 0, 1, 0],  # HIDDEN -> exact dual witness B*v == 0, r^T*v == 1 (mod 5)!
        [1, 1, 0, 2],  # HIDDEN -> exact dual witness!
    ]

    analysis = analyze_affine_obstructions(
        prime=prime,
        observation_rows=obs_rows,
        actions=actions,
        required_rows=required_rows,
    )
    assert analysis.verified is True
    assert analysis.state_dimension == 4
    assert analysis.observable_dimension == 2
    assert analysis.all_required_observable is False
    assert len(analysis.obstructions) == 2
    validate_canonical_metadata_v1(analysis.receipt)

    for obs in analysis.obstructions:
        assert verify_affine_obstruction_witness(analysis.quotient, obs) is True
        v = obs.invisible_direction
        # Exact equations: B v = 0 and r^T v = 1 (mod 5)
        for b_row in analysis.quotient.basis:
            assert sum(a * b for a, b in zip(b_row, v)) % prime == 0
        assert sum(a * b for a, b in zip(obs.target_row, v)) % prime == 1
        # Necessary sensor acquisition constraint checks
        constraint = obs.acquisition_constraint
        assert constraint.satisfied_by_sensor_rows([[1, 0, 0, 0], [0, 1, 0, 0]]) is False
        assert constraint.satisfied_by_sensor_rows([obs.target_row]) is True

    # Adding a sensor row in the hidden block resolves all obstructions cleanly!
    resolved = analyze_affine_obstructions(
        prime=prime,
        observation_rows=[[1, 0, 0, 0], [0, 0, 1, 0]],
        actions=actions,
        required_rows=required_rows,
    )
    assert resolved.observable_dimension == 4
    assert resolved.all_required_observable is True
    assert resolved.obstructions == ()

    # Fail-closed tamper control: wrong invisible direction or mismatched quotient MUST fail verification!
    first_obs = analysis.obstructions[0]
    tampered = replace(first_obs, invisible_direction=(1, 0, 0, 0))
    assert verify_affine_obstruction_witness(analysis.quotient, tampered) is False
    assert verify_affine_obstruction_witness(resolved.quotient, first_obs) is False

    # Fail-closed input validation: composite prime & float entries rejected.
    with pytest.raises(ValueError):
        analyze_affine_obstructions(prime=6, observation_rows=obs_rows, actions=actions, required_rows=required_rows)
    with pytest.raises(TypeError):
        analyze_affine_obstructions(prime=5, observation_rows=[[1.0, 0, 0, 0]], actions=actions, required_rows=required_rows)


# ============================================================================
# 6. Structural-Vision (`bbf236e8`) Breakthrough 2: Direct-Sum Weighted-Matroid Acquisition
# ============================================================================


def test_structural_vision_weighted_matroid_linear_acquisition_eliminates_exponential_search() -> None:
    # A. Exact brute-force optimality check over ALL 2^8 subsets on a 2-action direct sum over GF(5).
    prime = 5
    dims = {"act_a": 2, "act_b": 2}
    small_candidates: list[tuple[str, str, tuple[int, ...], Fraction]] = [
        ("a1", "act_a", (1, 0), Fraction(5, 2)),
        ("a2", "act_a", (0, 1), Fraction(7, 2)),
        ("a3", "act_a", (1, 1), Fraction(2, 1)),
        ("a4", "act_a", (2, 2), Fraction(1, 1)),  # linearly dependent with a3, cheaper -> picks a4!
        ("b1", "act_b", (1, 0), Fraction(4, 1)),
        ("b2", "act_b", (0, 1), Fraction(3, 1)),
        ("b3", "act_b", (1, 2), Fraction(3, 2)),
        ("b4", "act_b", (2, 4), Fraction(5, 1)),
    ]
    res_small = plan_weighted_matroid_acquisition(
        prime=prime,
        coefficient_dimensions=dims,
        candidates=small_candidates,
    )
    assert res_small.verified is True
    assert res_small.complete is True
    validate_canonical_metadata_v1(res_small.receipt)

    # Brute-force verify minimum cost among all rank-complete subsets of size 4!
    def _is_rank2_mod5(r1: tuple[int, ...], r2: tuple[int, ...]) -> bool:
        return (r1[0] * r2[1] - r1[1] * r2[0]) % 5 != 0

    best_bf_cost = None
    for subset in itertools.combinations(small_candidates, 4):
        a_rows = [c[2] for c in subset if c[1] == "act_a"]
        b_rows = [c[2] for c in subset if c[1] == "act_b"]
        if len(a_rows) == 2 and len(b_rows) == 2 and _is_rank2_mod5(a_rows[0], a_rows[1]) and _is_rank2_mod5(b_rows[0], b_rows[1]):
            cost = sum((c[3] for c in subset), Fraction(0))
            if best_bf_cost is None or cost < best_bf_cost:
                best_bf_cost = cost
    assert best_bf_cost is not None
    assert res_small.total_cost == best_bf_cost

    # B. Large-scale direct sum (3 actions, dims 4+3+3=10, 40 candidates -> 2^40 > 10^12 subsets eliminated!).
    big_dims = {"op_x": 4, "op_y": 3, "op_z": 3}
    big_cands: list[tuple[str, str, tuple[int, ...], int]] = []
    # Add cheap independent basis + many redundant & expensive decoys
    for idx in range(4):
        vec = tuple(1 if j == idx else 0 for j in range(4))
        big_cands.append((f"x_basis_{idx}", "op_x", vec, 2 + idx))
        big_cands.append((f"x_expensive_{idx}", "op_x", tuple((2 * v) % 7 for v in vec), 50 + idx))
        big_cands.append((f"x_mix_{idx}", "op_x", tuple((v + (1 if j == (idx + 1) % 4 else 0)) % 7 for j, v in enumerate(vec)), 15 + idx))
    for act, dim in (("op_y", 3), ("op_z", 3)):
        for idx in range(dim):
            vec = tuple(1 if j == idx else 0 for j in range(dim))
            big_cands.append((f"{act}_basis_{idx}", act, vec, 3 + idx))
            big_cands.append((f"{act}_dup_{idx}", act, tuple((3 * v) % 7 for v in vec), 40 + idx))
            big_cands.append((f"{act}_mix_{idx}", act, tuple((v + (2 if j == (idx + 1) % dim else 0)) % 7 for j, v in enumerate(vec)), 20 + idx))
            big_cands.append((f"{act}_zero_{idx}", act, tuple(0 for _ in range(dim)), 1))
    # Total candidates = 12 + 12 + 12 = 36 (add 4 more -> 40 candidates, 2^40 > 10^12!)
    for extra in range(4):
        big_cands.append((f"x_extra_{extra}", "op_x", (1, 1, 1, 1), 100 + extra))
    assert len(big_cands) == 40

    res_big = plan_weighted_matroid_acquisition(
        prime=7,
        coefficient_dimensions=big_dims,
        candidates=big_cands,
    )
    assert res_big.verified is True
    assert res_big.complete is True
    assert len(res_big.selected_names) == 10
    assert len(res_big.redundant_names) == 30
    assert res_big.total_cost == Fraction((2 + 3 + 4 + 5) + 2 * (3 + 4 + 5))

    # C. Incomplete candidate set reports exact non-empty remaining nullspace basis!
    res_inc = plan_weighted_matroid_acquisition(
        prime=5,
        coefficient_dimensions={"act_a": 3},
        candidates=[("c0", "act_a", (1, 0, 0), 1), ("c1", "act_a", (2, 0, 0), 2)],
    )
    assert res_inc.complete is False
    assert res_inc.report.action_insights[0].remaining_dimension == 2
    assert len(res_inc.report.action_insights[0].remaining_nullspace_basis) == 2

    # D. Fail-closed controls: float cost, negative cost, duplicate names, work-unit budget exhaustion.
    with pytest.raises(TypeError):
        plan_weighted_matroid_acquisition(
            prime=5, coefficient_dimensions={"a": 2}, candidates=[("c1", "a", (1, 0), 1.5)]  # type: ignore[list-item]
        )
    with pytest.raises(ValueError):
        plan_weighted_matroid_acquisition(
            prime=5, coefficient_dimensions={"a": 2}, candidates=[("c1", "a", (1, 0), -1)]
        )
    with pytest.raises(ValueError):
        plan_weighted_matroid_acquisition(
            prime=5,
            coefficient_dimensions={"a": 2},
            candidates=[("dup", "a", (1, 0), 1), ("dup", "a", (0, 1), 2)],
        )
    with pytest.raises(ValueError):
        plan_weighted_matroid_acquisition(
            prime=7,
            coefficient_dimensions=big_dims,
            candidates=big_cands,
            max_work_units=5,
        )


# ============================================================================
# 7. Structural-Vision (`bbf236e8`) Breakthrough 3: Polynomial Hypothesis Frontier
# ============================================================================


def test_structural_vision_polynomial_hypothesis_frontier_exact_vs_indeterminate() -> None:
    hv = ReceiverHypervisor(
        cost_ceiling=NavigationCostVector(latency_ms=100.0, compute_ops=1000.0),
        admitted_ground_fingerprints={SIGNAL8_GROUND.fingerprint},
    )

    # A. Certified EXACT: all 4 states of GF(2)^2 observed -> unique even at D_max = 2 * (2 - 1) = 2!
    all_2d_states = [(0, 0), (1, 0), (0, 1), (1, 1)]
    samples_exact = [
        {"action": "swap", "state": [x0, x1], "next_state": [x1, x0]} for x0, x1 in all_2d_states
    ]
    exact_res = analyze_polynomial_hypothesis_frontier(
        prime=2,
        state_dimension=2,
        max_total_degree=1,
        action_names=["swap"],
        samples=samples_exact,
        max_degree_steps=4,
    )
    assert exact_res.verified is True
    assert exact_res.complete is True
    assert exact_res.terminal_degree == 2
    assert exact_res.terminal_nullity == 0
    assert exact_res.sv_epistemic_status == "exact"
    assert exact_res.vl_epistemic_status is EpistemicStatus.CERTIFIED_GROUND
    validate_canonical_metadata_v1(exact_res.receipt)
    assert hv.evaluate(
        proposal_id="poly-exact",
        ground_fingerprint=SIGNAL8_GROUND.fingerprint,
        epistemic_status=exact_res.vl_epistemic_status,
        cost=NavigationCostVector(latency_ms=1.0),
    ).decision == "ALLOW"

    # B. Certified INDETERMINATE via added nullity: 4 basis states of GF(2)^3 are unique at deg 1,
    #    but higher-degree expansions (deg 2, 3) expose added_nullity == 4!
    basis_3d_states = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    samples_underdet = [
        {"action": "id", "state": list(s), "next_state": list(s)} for s in basis_3d_states
    ]
    indet_null = analyze_polynomial_hypothesis_frontier(
        prime=2,
        state_dimension=3,
        max_total_degree=1,
        action_names=["id"],
        samples=samples_underdet,
        max_degree_steps=4,
    )
    assert indet_null.verified is True
    assert indet_null.complete is True
    assert indet_null.base_identification.unique is True
    assert indet_null.added_nullity == 4
    assert indet_null.terminal_nullity == 4
    assert len(indet_null.distinguishing_states) > 0
    assert indet_null.sv_epistemic_status == "indeterminate"
    assert indet_null.vl_epistemic_status is EpistemicStatus.HYPOTHESIS
    validate_canonical_metadata_v1(indet_null.receipt)
    # Fail closed in ReceiverHypervisor: INDETERMINATE frontier NEVER admitted as CERTIFIED_GROUND!
    assert hv.evaluate(
        proposal_id="poly-indet-null",
        ground_fingerprint=SIGNAL8_GROUND.fingerprint,
        epistemic_status=indet_null.vl_epistemic_status,
        cost=NavigationCostVector(latency_ms=1.0),
    ).decision == "REFUSE"

    # C. Certified INDETERMINATE via degree-step cap: EVEN with all 8 states of GF(2)^3 observed,
    #    stopping at max_degree_steps=1 (terminal_degree 2 < 3) refuses to claim EXACT!
    all_3d_states = list(itertools.product((0, 1), repeat=3))
    samples_full_3d = [
        {"action": "id", "state": list(s), "next_state": list(s)} for s in all_3d_states
    ]
    indet_cap = analyze_polynomial_hypothesis_frontier(
        prime=2,
        state_dimension=3,
        max_total_degree=1,
        action_names=["id"],
        samples=samples_full_3d,
        max_degree_steps=1,
    )
    assert indet_cap.verified is True
    assert indet_cap.complete is False
    assert indet_cap.stop_reason == "maximum-expansion-steps-reached"
    assert indet_cap.terminal_degree == 2
    assert indet_cap.sv_epistemic_status == "indeterminate"
    assert indet_cap.vl_epistemic_status is EpistemicStatus.HYPOTHESIS
    assert hv.evaluate(
        proposal_id="poly-indet-cap",
        ground_fingerprint=SIGNAL8_GROUND.fingerprint,
        epistemic_status=indet_cap.vl_epistemic_status,
        cost=NavigationCostVector(latency_ms=1.0),
    ).decision == "REFUSE"

    # D. Tamper refusal & invalid step bound controls.
    first_step = indet_null.frontier_result.frontier_report.steps[0]
    forged_report = replace(
        indet_null.frontier_result.frontier_report,
        steps=(replace(first_step, added_nullity=first_step.added_nullity + 1), *indet_null.frontier_result.frontier_report.steps[1:]),
    )
    forged_frontier = replace(indet_null.frontier_result, frontier_report=forged_report)
    assert forged_frontier.verify(indet_null.document) is False

    with pytest.raises(ValueError):
        analyze_polynomial_hypothesis_frontier(
            prime=2,
            state_dimension=2,
            max_total_degree=1,
            action_names=["swap"],
            samples=samples_exact,
            max_degree_steps=0,
        )


# ============================================================================
# 8. VL-Math Lean 4 Cross-Repo Contract Verifier & Surgical Tamper Refusal
# ============================================================================


def test_vlmath_cross_repo_contract_verifier_and_tamper_refusal() -> None:
    # A. Full live cross-repo audit across all 4 Lean 4 modules.
    audit = run_cross_repo_contract_audit()
    rcpt = audit["receipt"]
    validate_canonical_metadata_v1(rcpt)
    assert rcpt["all_passed"] is True
    assert rcpt["binary_affine_passed"] is True
    assert rcpt["finite_affine_passed"] is True
    assert rcpt["adaptive_routing_passed"] is True
    assert rcpt["observation_continuity_passed"] is True
    assert rcpt["total_checks_passed"] == rcpt["total_checks_run"]
    assert rcpt["total_checks_run"] >= 980

    # B. Surgical tamper controls on ALL 6 Lean 4 `FiniteAffineCertificate.IsValid` clauses over GF(5)!
    p = 5
    transitions = {"rot": [[0, 1, 0], [2, 1, 0], [0, 0, 3]]}
    biases = {"rot": [1, 2, 4]}
    obs_rows = [[1, 0, 0]]
    pkt = build_finite_affine_certificate_fp(p, 3, transitions, biases, obs_rows)
    base_kwargs: dict[str, Any] = dict(
        modulus_p=p,
        n_dim=3,
        transitions=transitions,
        biases=biases,
        observer_rows=obs_rows,
        rank=pkt["rank"],
        basis_rows=pkt["basis_rows"],
        right_inverse=pkt["right_inverse"],
        quotient_matrices=pkt["quotient_matrices"],
        quotient_biases=pkt["quotient_biases"],
        observer_decoders=pkt["observer_decoders"],
        future_witnesses=pkt["future_witnesses"],
        test_states=([1, 2, 3], [4, 0, 2]),
    )
    ok0, errs0 = verify_finite_affine_packet_lean(**base_kwargs)
    assert ok0 is True and errs0 == []

    # Clause 1 tamper: rank > n_dim
    ok1, _ = verify_finite_affine_packet_lean(**{**base_kwargs, "rank": 4})
    assert ok1 is False
    # Clause 2 tamper: rightInverse broken (B*R != I)
    bad_rinv = [list(r) for r in pkt["right_inverse"]]
    bad_rinv[0][0] = (bad_rinv[0][0] + 1) % p
    ok2, _ = verify_finite_affine_packet_lean(**{**base_kwargs, "right_inverse": bad_rinv})
    assert ok2 is False
    # Clause 3 tamper: quotientMatrices pullback broken
    bad_qm = {"rot": [list(r) for r in pkt["quotient_matrices"]["rot"]]}
    bad_qm["rot"][0][0] = (bad_qm["rot"][0][0] + 1) % p
    ok3, _ = verify_finite_affine_packet_lean(**{**base_kwargs, "quotient_matrices": bad_qm})
    assert ok3 is False
    # Clause 4 tamper: quotientBias broken
    bad_qb = {"rot": [(pkt["quotient_biases"]["rot"][0] + 1) % p, *pkt["quotient_biases"]["rot"][1:]]}
    ok4, _ = verify_finite_affine_packet_lean(**{**base_kwargs, "quotient_biases": bad_qb})
    assert ok4 is False
    # Clause 5 tamper: observerDecoder broken
    bad_dec = [[(pkt["observer_decoders"][0][0] + 1) % p, *pkt["observer_decoders"][0][1:]]]
    ok5, _ = verify_finite_affine_packet_lean(**{**base_kwargs, "observer_decoders": bad_dec})
    assert ok5 is False
    # Clause 6 tamper: futureWitnesses broken
    bad_wit = [list(w) for w in pkt["future_witnesses"]]
    bad_wit[0] = [([], 0, 2)]  # wrong scalar coeff
    ok6, _ = verify_finite_affine_packet_lean(**{**base_kwargs, "future_witnesses": bad_wit})
    assert ok6 is False

    # C. Tampered VL BinaryAffineCertificate packet rejected by cross-repo Lean verifier!
    a_mats = {"step": [0b010, 0b001, 0b100]}
    a_offs = {"step": 0b001}
    obs_b = [0b001]
    vl_pkt = build_binary_affine_certificate(3, a_mats, a_offs, obs_b)
    assert verify_vl_binary_affine_packet_against_lean(vl_pkt, a_mats, a_offs, obs_b).passed is True

    tampered_vl_pkt = dict(vl_pkt)
    tampered_vl_pkt["c_offsets_hex"] = {"step": "0x0"}  # flip offset bit
    assert verify_vl_binary_affine_packet_against_lean(tampered_vl_pkt, a_mats, a_offs, obs_b).passed is False

    # D. AdaptiveRouting invalid Lean RegimeRoutingCounts rejected fail-closed!
    with pytest.raises(VLMathBridgeError):
        LeanRegimeRoutingCounts(trials=3, successes=4, obstruction_failures=0)
    with pytest.raises(VLMathBridgeError):
        LeanRegimeRoutingCounts(trials=5, successes=3, obstruction_failures=3)
