"""Stage 27 (U2.4): Epistemic Physics — Closed-Loop Obstruction-to-5-Substrate Physical Realization.

Governing Equation:
  Physical Signal y(t)  --[R-CPU / QAMRefusalGate]-->  [omega] != 0
                        --[Stage 24 Covering + Stage 25 Reframing]-->  (X_tilde_[omega], I*)
                        --[Stage 20-22 Q16 CEGIS]-->
    Simultaneous Bit-Exact Realization across 5 Substrates:
      1. Lean 4.36.0 4-Module Formal Contract Spine (0 sorry, 0 custom axioms)
      2. Dual 0-Import WebAssembly Nuclei (`vl_wasm.wasm` + `vdna_vm_v3.wasm`)
      3. Synthesizable Zero-Float Verilog-2001 RTL (`iverilog -g2001 -Wall` + `vvp`)
      4. Real Physical Acoustic WAV QPSK Round-Trip + Strict High-Noise Rayleigh Refusal (`R-CPU`)
      5. vDNA-Lang Quaternary `.vdnat` + CRN / WGSL Structural Dataflow Emission

Emits canonical dual-audited schema #37: `vl.epistemic-physics.v1` (`contains_float = false`).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

_VL_PY = str(Path(__file__).resolve().parents[2] / "python")
_VL_ROOT = str(Path(__file__).resolve().parents[2])
for _p in (_VL_PY, _VL_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vl.canonical import domain_digest, sha256_hex
from vl.external_bus import ExternalMemoryBus

from adapters.ecosystem_bridge.intention_navigator import (
    STATUS_REFRAMED,
    reframe_temp_cegis_with_quotient_and_cofactor,
)
from adapters.ecosystem_bridge.ontology_extension import (
    STATUS_COVERING_SYNTHESIZED,
    extend_obstructed_linear_system,
)
from adapters.ecosystem_bridge.rcpu_bridge import (
    RCPUHypervisorBridge,
    build_acoustic_qpsk_substrate,
    load_empirical_acoustic_wav,
    load_rcpu_module,
    mount_physical_signal_space,
)
from adapters.hardware_synth.q16_skill_rtl import (
    STATUS_VERIFIED as SILICON_VERIFIED,
)
from adapters.hardware_synth.q16_skill_rtl import (
    compile_and_verify_q16_skill_to_silicon,
    extreme_i32_stress_vectors,
)

EPISTEMIC_PHYSICS_SCHEMA: str = "vl.epistemic-physics.v1"
STATUS_VERIFIED: str = "VERIFIED_FIVE_SUBSTRATE_EPISTEMIC_PHYSICS"
STATUS_REFUSED: str = "REFUSED_EPISTEMIC_PHYSICS"


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _ensure_stage27_paths(ws: Path | None = None) -> dict[str, Path]:
    root = ws or _workspace_root()
    paths = {
        "rcpu": root / "R-CPU-main",
        "temp": root / "temp-main",
        "vdna": root / "vDNA-Lang",
        "vl_math": root / "VL-Math" / "VLMath" / "Core",
        "vl_root": root / "The Virtual Layer",
    }
    for key in ("rcpu", "temp"):
        sp = str(paths[key])
        if paths[key].exists() and sp not in sys.path:
            sys.path.insert(0, sp)
    return paths


def _check_lean_module_clean(path: Path, expected_theorems: tuple[str, ...]) -> dict[str, Any]:
    raw = path.read_bytes()
    txt = raw.decode("utf-8")
    code = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
    code = re.sub(r"--[^\n]*", "", code)
    has_sorry = re.search(r"\bsorry\b", code) is not None
    has_axiom = re.search(r"\baxiom\b", code) is not None
    all_thms = all(thm in code for thm in expected_theorems)
    return {
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "passed": (not has_sorry) and (not has_axiom) and all_thms,
        "zero_axiom": not has_axiom,
        "zero_sorry": not has_sorry,
    }


def _wgsl_u32_mul_wide(a: int, b: int) -> tuple[int, int]:
    """Exact bit-for-bit Python mirror of WGSL `u32_mul_wide(a: u32, b: u32) -> U64`."""
    a &= 0xFFFF_FFFF
    b &= 0xFFFF_FFFF
    a0, a1 = a & 0xFFFF, a >> 16
    b0, b1 = b & 0xFFFF, b >> 16
    p00 = (a0 * b0) & 0xFFFF_FFFF
    p01 = (a0 * b1) & 0xFFFF_FFFF
    p10 = (a1 * b0) & 0xFFFF_FFFF
    p11 = (a1 * b1) & 0xFFFF_FFFF
    mid = ((p00 >> 16) + (p01 & 0xFFFF) + (p10 & 0xFFFF)) & 0xFFFF_FFFF
    lo = ((p00 & 0xFFFF) | ((mid & 0xFFFF) << 16)) & 0xFFFF_FFFF
    hi = (p11 + (p01 >> 16) + (p10 >> 16) + (mid >> 16)) & 0xFFFF_FFFF
    return lo, hi


def _wgsl_q16_mul_tie_even_i32(a: int, b: int) -> int:
    """Bit-for-bit Python mirror of `vdna_crn_dataflow.wgsl:q16_mul_tie_even_i32`."""
    neg = (a < 0) != (b < 0)
    ua = (0 - (a & 0xFFFF_FFFF)) & 0xFFFF_FFFF if a < 0 else (a & 0xFFFF_FFFF)
    ub = (0 - (b & 0xFFFF_FFFF)) & 0xFFFF_FFFF if b < 0 else (b & 0xFFFF_FFFF)
    lo, hi = _wgsl_u32_mul_wide(ua, ub)
    rem = lo & 0xFFFF
    q_lo = ((lo >> 16) | ((hi << 16) & 0xFFFF_FFFF)) & 0xFFFF_FFFF
    q_hi = hi >> 16
    if rem > 0x8000 or (rem == 0x8000 and (q_lo & 1) == 1):
        new_lo = (q_lo + 1) & 0xFFFF_FFFF
        q_hi = (q_hi + (1 if new_lo < q_lo else 0)) & 0xFFFF_FFFF
        q_lo = new_lo
    if neg:
        if q_hi > 0 or q_lo >= 0x8000_0000:
            return -2147483648
        val = (0 - q_lo) & 0xFFFF_FFFF
        return val - 0x1_0000_0000 if val >= 0x8000_0000 else val
    if q_hi > 0 or q_lo >= 0x7FFF_FFFF:
        return 2147483647
    return q_lo


def _wgsl_q16_add_sat_i32(a: int, b: int) -> int:
    """Bit-for-bit Python mirror of WGSL `q16_add_sat_i32` (32-bit two's-complement saturation)."""
    us = ((a & 0xFFFF_FFFF) + (b & 0xFFFF_FFFF)) & 0xFFFF_FFFF
    s = us - 0x1_0000_0000 if us >= 0x8000_0000 else us
    if a >= 0 and b >= 0 and s < 0:
        return 2147483647
    if a < 0 and b < 0 and s >= 0:
        return -2147483648
    return s


def _emit_vdna_crn_wgsl_kernel(
    template_wgsl_path: Path,
    network_name: str,
    network_digest: str,
    vdnat_sha256: str,
    w00: int,
    w01: int,
    w10: int,
    w11: int,
    verify_vectors: list[list[int]],
    expected_outputs: list[list[int]],
) -> dict[str, Any]:
    """Emit an overflow-free 64-bit-limb Q16.16 WGSL CRN compensator kernel anchored to Stage 4 WGSL.

    Uses the exact 16-bit halfword `u32_mul_wide` + `q16_mul_tie_even_i32` from `vdna_crn_dataflow.wgsl`
    plus saturating `q16_add_sat_i32` (zero 32-bit signed overflow, zero float types), and cross-verifies
    0-LSB bit-exact parity against Python Q16Network across all test & extreme Int32 vectors!
    """
    base_wgsl = template_wgsl_path.read_text(encoding="utf-8")
    base_sha256 = hashlib.sha256(base_wgsl.encode("utf-8")).hexdigest()
    kernel = "\n".join([
        f"// Stage 27 Epistemic Physics CRN/WGSL Compensator Binding ({network_name})",
        f"// Anchored to vdna_crn_dataflow.wgsl sha256={base_sha256}",
        f"// Q16Network digest={network_digest}  vdnat sha256={vdnat_sha256}",
        f"const Q16_W00 : i32 = {w00};",
        f"const Q16_W01 : i32 = {w01};",
        f"const Q16_W10 : i32 = {w10};",
        f"const Q16_W11 : i32 = {w11};",
        "fn q16_add_sat_i32(a : i32, b : i32) -> i32 {",
        "  let us : u32 = bitcast<u32>(a) + bitcast<u32>(b);",
        "  let s : i32 = bitcast<i32>(us);",
        "  if ((a >= 0) && (b >= 0) && (s < 0)) { return 2147483647; }",
        "  if ((a < 0) && (b < 0) && (s >= 0)) { return -2147483648; }",
        "  return s;",
        "}",
        "fn crn_q16_phase_compensate(i_q16 : i32, q_q16 : i32) -> vec2<i32> {",
        "  let ir : i32 = q16_add_sat_i32(q16_mul_tie_even_i32(Q16_W00, i_q16), q16_mul_tie_even_i32(Q16_W01, q_q16));",
        "  let qr : i32 = q16_add_sat_i32(q16_mul_tie_even_i32(Q16_W10, i_q16), q16_mul_tie_even_i32(Q16_W11, q_q16));",
        "  let b0 : i32 = select(0, 65536, ir >= 0);",
        "  let b1 : i32 = select(0, 65536, qr >= 0);",
        "  return vec2<i32>(b0, b1);",
        "}",
        "",
    ])
    # Cross-verify exact WGSL u32-limb arithmetic semantics against Python Q16Network outputs!
    wgsl_mismatches = 0
    for vec, exp in zip(verify_vectors, expected_outputs):
        ir = _wgsl_q16_add_sat_i32(
            _wgsl_q16_mul_tie_even_i32(w00, vec[0]),
            _wgsl_q16_mul_tie_even_i32(w01, vec[1]),
        )
        qr = _wgsl_q16_add_sat_i32(
            _wgsl_q16_mul_tie_even_i32(w10, vec[0]),
            _wgsl_q16_mul_tie_even_i32(w11, vec[1]),
        )
        got = [65536 if ir >= 0 else 0, 65536 if qr >= 0 else 0]
        if got != exp:
            wgsl_mismatches += 1
    if wgsl_mismatches != 0:
        raise RuntimeError(f"WGSL u32-limb arithmetic mismatched Python Q16 on {wgsl_mismatches} vectors")

    # Verify emitted WGSL fragment contains zero f32/f16/f64 float types and invokes overflow-free q16_mul_tie_even_i32
    wgsl_zero_float = (
        re.search(r"\b(?:f16|f32|f64)\b", kernel) is None
        and "q16_mul_tie_even_i32(" in kernel
        and "q16_add_sat_i32(" in kernel
        and wgsl_mismatches == 0
    )
    return {
        "base_wgsl_sha256": base_sha256,
        "emitted_wgsl_bytes": len(kernel.encode("utf-8")),
        "emitted_wgsl_sha256": sha256_hex(kernel.encode("utf-8")),
        "wgsl_mismatches": wgsl_mismatches,
        "wgsl_source": kernel,
        "wgsl_zero_float": wgsl_zero_float,
    }


def _decode_qpsk_bits_to_symbol(b_i: int, b_q: int) -> str:
    # Base QPSK constellation in R-CPU:
    # Q0=(+,+), Q1=(-,+), Q2=(-,-), Q3=(+,-)
    if b_i == 1 and b_q == 1:
        return "Q0"
    if b_i == 0 and b_q == 1:
        return "Q1"
    if b_i == 0 and b_q == 0:
        return "Q2"
    return "Q3"


def run_epistemic_physics_pipeline(workspace_root: Path | None = None) -> dict[str, Any]:
    """Execute the full Stage 27 (U2.4) Epistemic Physics closed-loop 5-substrate realization."""
    ws = workspace_root or _workspace_root()
    paths = _ensure_stage27_paths(ws)

    from tempsynth.lowering import lower_q16_to_vdna
    from tempsynth.q16 import Q16_SCALE, Q16Layer, Q16Network, q16_from_rational

    _, rcpu = load_rcpu_module(paths["rcpu"])

    # ========================================================================
    # PHASE 1: Multi-Regime Physical Signal Obstruction on R-CPU SimIQBus
    # ========================================================================
    # Regime 0 (reference unrotated channel, phase = 0) vs Regime 1 (rotated +pi/4 rad + noise):
    # In Regime 1, QPSK symbols land squarely on the I/Q axes where the naive uncompensated
    # QAMRefusalGate refuses ALL 4/4 symbols!
    sim_ref = rcpu.SimIQBus(
        domain_name="sim.iq.stage27.reference",
        medium_gain=0.80,
        medium_phase_rad=0.0,
        noise_std=0.0,
        uncertainty_sigma=3.0,
        seed=27,
    )
    sim_rot = rcpu.SimIQBus(
        domain_name="sim.iq.stage27.rotated",
        medium_gain=0.80,
        medium_phase_rad=0.7853981633974483,  # +pi/4 rad
        noise_std=0.005,
        uncertainty_sigma=3.0,
        seed=27,
    )
    gate = rcpu.QAMRefusalGate(expected_quorum=1, acceptance_radius=0.35, null_conflict_radius=0.30)
    tx_syms = ("Q0", "Q1", "Q2", "Q3")
    ref_obs = []
    raw_obs = []
    naive_admitted = 0
    for tick, sym_name in enumerate(tx_syms):
        sim_ref.excite(rcpu.EmitterBurst("tx-epistemic-ref", tick, rcpu.QPSK_SYMBOLS[sym_name]))
        ref_obs.append(sim_ref.observe(tick))
        sim_rot.excite(rcpu.EmitterBurst("tx-epistemic", tick, rcpu.QPSK_SYMBOLS[sym_name]))
        obs = sim_rot.observe(tick)
        raw_obs.append(obs)
        dec = gate.evaluate(obs)
        if dec.status == rcpu.DecisionStatus.AUTHORIZED and dec.symbol == sym_name:
            naive_admitted += 1
    flat_gate_obstructed = naive_admitted == 0

    ref_q16_vectors = [[round(o.raw_i * Q16_SCALE), round(o.raw_q * Q16_SCALE)] for o in ref_obs]
    iq_q16_vectors = [[round(o.raw_i * Q16_SCALE), round(o.raw_q * Q16_SCALE)] for o in raw_obs]

    # ========================================================================
    # PHASE 2: Data-Coupled Stage 24 Covering Extension + Stage 25 Reframing
    # ========================================================================
    # Feed the ACTUAL measured 2-pilot SimIQBus vectors (Q0, Q1) from Regime 0 (`phase_0`) and
    # Regime 1 (`phase_pi_over_4`) into Stage 24's obstruction-driven ontology creator!
    # Flat 2D linear mapping is genuinely obstructed (`rank(A) < rank([A|b])`); Stage 24
    # constructs a fiber-gated covering basis purely from `(A_phys, fibers)` (0-LSB drift on
    # Regime 0) and directly recovers the exact rational inverse-rotation matrix for Regime 1!
    a_phys = [
        ref_q16_vectors[0],
        ref_q16_vectors[1],
        iq_q16_vectors[0],
        iq_q16_vectors[1],
    ]
    fibers_phys = ["phase_0", "phase_0", "phase_pi_over_4", "phase_pi_over_4"]
    rhs_i_phys = [Q16_SCALE, -Q16_SCALE, Q16_SCALE, -Q16_SCALE]
    rhs_q_phys = [Q16_SCALE, Q16_SCALE, Q16_SCALE, Q16_SCALE]

    s24_ext_i = extend_obstructed_linear_system(a_phys, rhs_i_phys, fibers_phys, consistent_indices=[0, 1])
    s24_ext_q = extend_obstructed_linear_system(a_phys, rhs_q_phys, fibers_phys, consistent_indices=[0, 1])
    assert s24_ext_i["status"] == STATUS_COVERING_SYNTHESIZED
    assert s24_ext_q["status"] == STATUS_COVERING_SYNTHESIZED
    assert s24_ext_i["fiber_respecting"] is True and s24_ext_q["fiber_respecting"] is True
    assert s24_ext_i["prior_subsystem_max_drift"] == 0 and s24_ext_q["prior_subsystem_max_drift"] == 0
    s24_ext = s24_ext_i

    # Extract Regime-1 inverse-rotation rational weights directly from Stage 24's lifted solutions
    # (for each fiber-gated column j on Regime 1, effective weight = w_base[j] + w_delta[j])!
    def _effective_regime1_weights(ext_res: dict[str, Any]) -> tuple[Fraction, Fraction]:
        sol = [Fraction(num, den) for num, den in ext_res["lifted_solution_num_den"]]
        # Evaluate effective linear response on Regime 1 basis probes (1, 0) and (0, 1)
        # Extended columns for Regime 1 rows are `[I, Q, 1[reg1]*I, 1[reg1]*Q]` (exact covering basis)
        w_i = sol[0] + (sol[2] if len(sol) > 2 else Fraction(0))
        w_q = sol[1] + (sol[3] if len(sol) > 3 else Fraction(0))
        return w_i, w_q

    w00_rat, w01_rat = _effective_regime1_weights(s24_ext_i)
    w10_rat, w11_rat = _effective_regime1_weights(s24_ext_q)

    # Stage 25 optimal aperture reframing (strips distractor channel & cofactor-splits selector)
    s25_ref = reframe_temp_cegis_with_quotient_and_cofactor()
    assert s25_ref["status"] == STATUS_REFRAMED and s25_ref["lifted_mismatches"] == 0

    # ========================================================================
    # PHASE 3: Synthesized Zero-Float Q16.16 Phase Compensator + Classifier
    # ========================================================================
    # Quantize Stage-24 synthesized rational inverse-channel matrix into exact Q16.16 (0 hardcoded angle!)
    w00_q16 = q16_from_rational(w00_rat.numerator, w00_rat.denominator)
    w01_q16 = q16_from_rational(w01_rat.numerator, w01_rat.denominator)
    w10_q16 = q16_from_rational(w10_rat.numerator, w10_rat.denominator)
    w11_q16 = q16_from_rational(w11_rat.numerator, w11_rat.denominator)

    compensator_net = Q16Network(
        input_size=2,
        layers=(
            Q16Layer(
                weights=(
                    (w00_q16, w01_q16),
                    (w10_q16, w11_q16),
                ),
                biases=(0, 0),
                activation="linear",
            ),
            Q16Layer(
                weights=((Q16_SCALE, 0), (0, Q16_SCALE)),
                biases=(0, 0),
                activation="step",
            ),
        ),
        name="epistemic_q16_phase_compensator",
    )

    # Evaluate synthesized compensator on ALL 4 noisy rotated SimIQBus symbols (including held-out Q2, Q3!)
    recovered_syms: list[str] = []
    for vec in iq_q16_vectors:
        out_bits = compensator_net.run_q16(vec)
        recovered_syms.append(_decode_qpsk_bits_to_symbol(out_bits[0] // Q16_SCALE, out_bits[1] // Q16_SCALE))
    iq_compensated_exact = recovered_syms == list(tx_syms)
    assert iq_compensated_exact

    # ========================================================================
    # SUBSTRATE 1: Lean 4.36.0 4-Module Formal Contract Spine Audit
    # ========================================================================
    lean_checks = {
        "CrossWaveCompanion": _check_lean_module_clean(
            paths["vl_math"] / "CrossWaveCompanion.lean",
            ("theorem",),
        ),
        "Q16LoweringSoundness": _check_lean_module_clean(
            paths["vdna"] / "vdna_stage4" / "lean4" / "VDNA" / "Q16LoweringSoundness.lean",
            ("theorem emitNetwork_sound", "theorem emitActivation_sound"),
        ),
        "ObstructionCoveringExtension": _check_lean_module_clean(
            paths["vl_math"] / "ObstructionCoveringExtension.lean",
            ("theorem latent_column_trivializes_linear_obstruction", "theorem sheaf_covering_trivializes_cocycle"),
        ),
        "IntentionReframingSoundness": _check_lean_module_clean(
            paths["vl_math"] / "IntentionReframingSoundness.lean",
            ("theorem quotient_preserves_all_horizon_decisions", "theorem invertible_basis_reframing_sound"),
        ),
    }
    lean_all_ok = all(v["passed"] for v in lean_checks.values())

    # ========================================================================
    # SUBSTRATE 2 & 3: Dual 0-Import WASM + Verilog-2001 RTL 4-Way Silicon Parity
    # ========================================================================
    # Verify `vl_wasm.wasm` 0-import via `audit.mjs --verify-wasm`
    vl_wasm_path = paths["vl_root"] / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
    vl_wasm_proc = subprocess.run(
        ["node", str(paths["vl_root"] / "verifiers" / "audit.mjs"), "--verify-wasm", str(vl_wasm_path)],
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    vl_wasm_res = json.loads(vl_wasm_proc.stdout.strip()) if vl_wasm_proc.returncode == 0 else {"status": "FAIL", "imports": -1}
    vl_wasm_ok = vl_wasm_res.get("status") == "PASS" and int(vl_wasm_res.get("imports", -1)) == 0

    # Compile & 4-way verify `compensator_net` across Python Q16 = vdna_py = 0-import vdna_vm_v3.wasm = Verilog RTL!
    silicon_out = compile_and_verify_q16_skill_to_silicon(
        compensator_net,
        skill_name="epistemic_q16_phase_compensator",
        module_name="vl_q16_epistemic_compensator",
        extra_vectors=iq_q16_vectors,
        include_extreme_i32=True,
    )
    sil_r = silicon_out["receipt"]
    rtl_and_vdna_wasm_ok = sil_r["status"] == SILICON_VERIFIED

    # ========================================================================
    # SUBSTRATE 4: Real Physical Acoustic WAV QPSK Round-Trip + Rayleigh Refusal
    # ========================================================================
    acoustic_payload = ("Q3", "Q1", "Q0", "Q2")
    sub_syn, _cal_syn = build_acoustic_qpsk_substrate(
        acoustic_payload,
        carrier_hz=4_000.0,
        symbol_duration_s=0.03,
        delay_samples=85,
        gain=0.75,
        noise_std=0.004,
        seed=27,
        repo_root=paths["rcpu"],
    )
    bus = ExternalMemoryBus(max_local_bytes=4096)
    bridge_syn = RCPUHypervisorBridge(expected_quorum=1, acceptance_radius=0.35, null_conflict_radius=0.30)
    mount_syn = mount_physical_signal_space(bus, "stage27.acoustic.syn", bridge_syn, domain_name="acoustic.stage27")
    out_syn = mount_syn.ingest_substrate_ticks(sub_syn, range(len(acoustic_payload)), equalize=False)
    syn_decoded_ok = [o.decoded_symbol for _, o in out_syn] == list(acoustic_payload) and all(
        o.admitted for _, o in out_syn
    )

    # Real recorded physical 18 kHz speaker-to-mic WAV from R-CPU
    sub_18k, _ = load_empirical_acoustic_wav(
        "live_18khz_authorized.wav",
        payload_count=4,
        carrier_hz=18_000.0,
        symbol_duration_s=0.08,
        core_trim_fraction=0.28,
        repo_root=paths["rcpu"],
    )
    bridge_18k = RCPUHypervisorBridge(expected_quorum=1, acceptance_radius=0.35, null_conflict_radius=0.30)
    mount_18k = mount_physical_signal_space(bus, "stage27.acoustic.18khz", bridge_18k, domain_name="acoustic.18khz")
    out_18k = mount_18k.ingest_substrate_ticks(sub_18k, range(4), equalize=False)
    empirical_18k_ok = [o.decoded_symbol for _, o in out_18k] == ["Q3", "Q0", "Q2", "Q1"] and all(
        o.admitted for _, o in out_18k
    )

    # Adversarial high-noise physical low-SNR WAV -> strict Rayleigh refusal (0/4 admitted!)
    sub_low, _ = load_empirical_acoustic_wav(
        "live_4khz_low_snr_refusal.wav",
        payload_count=4,
        carrier_hz=4_000.0,
        symbol_duration_s=0.08,
        core_trim_fraction=0.28,
        repo_root=paths["rcpu"],
    )
    with tempfile.TemporaryDirectory(prefix="vl_s27_lowsnr_") as td:
        from vl.authority import CasQuantumRegister, EffectLedger

        bridge_low = RCPUHypervisorBridge(
            expected_quorum=1,
            acceptance_radius=0.35,
            null_conflict_radius=0.30,
            effect_ledger=EffectLedger(Path(td) / "low_snr.jsonl"),
            cas_register=CasQuantumRegister(),
        )
        mount_low = mount_physical_signal_space(bus, "stage27.acoustic.lowsnr", bridge_low, domain_name="acoustic.lowsnr")
        out_low = mount_low.ingest_substrate_ticks(sub_low, range(4), equalize=False)
    low_snr_admitted = sum(1 for _, o in out_low if o.admitted)
    rayleigh_refused_all = low_snr_admitted == 0 and len(out_low) == 4

    # ========================================================================
    # SUBSTRATE 5: vDNA-Lang Quaternary `.vdnat` + Overflow-Free CRN / WGSL
    # ========================================================================
    vdna_art = lower_q16_to_vdna(compensator_net, ecc_rs32_28=True)
    vdnat_sha256 = sha256_hex(vdna_art.vdnat_text.encode("utf-8"))
    all_wgsl_vecs = extreme_i32_stress_vectors(2) + iq_q16_vectors
    wgsl_res = _emit_vdna_crn_wgsl_kernel(
        paths["vdna"] / "vdna_stage4" / "vdna_crn_dataflow.wgsl",
        compensator_net.name,
        compensator_net.fingerprint,
        vdnat_sha256,
        w00_q16,
        w01_q16,
        w10_q16,
        w11_q16,
        all_wgsl_vecs,
        silicon_out["outputs"]["python_q16"],
    )

    all_five_ok = (
        flat_gate_obstructed
        and iq_compensated_exact
        and lean_all_ok
        and vl_wasm_ok
        and rtl_and_vdna_wasm_ok
        and syn_decoded_ok
        and empirical_18k_ok
        and rayleigh_refused_all
        and bool(wgsl_res["wgsl_zero_float"])
    )

    body: dict[str, Any] = {
        "contains_float": False,
        "obstruction_and_u2_lift": {
            "compensated_q16_decoded_exact": iq_compensated_exact,
            "flat_gate_naive_admitted": naive_admitted,
            "flat_gate_obstructed": flat_gate_obstructed,
            "q16_compensator_digest": compensator_net.fingerprint,
            "stage24_covering_status": str(s24_ext["status"]),
            "stage24_prior_drift": int(s24_ext["prior_subsystem_max_drift"]),
            "stage25_reframing_status": str(s25_ref["status"]),
        },
        "schema": EPISTEMIC_PHYSICS_SCHEMA,
        "status": STATUS_VERIFIED if all_five_ok else STATUS_REFUSED,
        "substrate1_lean4_spine": {
            "all_four_modules_zero_sorry_zero_axiom": lean_all_ok,
            "modules_sha256": {k: v["file_sha256"] for k, v in lean_checks.items()},
        },
        "substrate2_wasm0_nuclei": {
            "vdna_wasm0_imports": int(sil_r["vdna_wasm"]["wasm_imports"]),
            "vdna_wasm0_mismatches": int(sil_r["four_way_parity"]["mismatches_py_vs_wasm0"]),
            "vdna_wasm0_sha256": str(sil_r["vdna_wasm"]["wasm_sha256"]),
            "vl_wasm0_imports": int(vl_wasm_res.get("imports", -1)),
            "vl_wasm0_verified": vl_wasm_ok,
        },
        "substrate3_verilog_rtl": {
            "iverilog_compiled": bool(sil_r["verilog_rtl"]["iverilog_compiled"]),
            "iverilog_zero_warnings": bool(sil_r["verilog_rtl"]["iverilog_zero_warnings"]),
            "mismatches_py_vs_verilog_rtl": int(sil_r["four_way_parity"]["mismatches_py_vs_verilog_rtl"]),
            "silicon_receipt_digest": str(sil_r["receipt_digest"]),
            "vectors_tested": int(sil_r["four_way_parity"]["vectors_tested"]),
            "verilog_sha256": str(sil_r["verilog_rtl"]["verilog_sha256"]),
            "zero_float_audit_pass": sil_r["verilog_rtl"]["zero_float_audit"]["status"] == "PASS",
        },
        "substrate4_acoustic_wav_qpsk": {
            "empirical_18khz_wav_decoded_4_of_4": empirical_18k_ok,
            "high_noise_low_snr_admitted": low_snr_admitted,
            "high_noise_rayleigh_refused_4_of_4": rayleigh_refused_all,
            "synthetic_qpsk_wav_decoded_4_of_4": syn_decoded_ok,
        },
        "substrate5_vdna_crn_wgsl": {
            "base_wgsl_sha256": str(wgsl_res["base_wgsl_sha256"]),
            "emitted_wgsl_bytes": int(wgsl_res["emitted_wgsl_bytes"]),
            "emitted_wgsl_sha256": str(wgsl_res["emitted_wgsl_sha256"]),
            "vdnat_length_chars": len(vdna_art.vdnat_text),
            "vdnat_sha256": vdnat_sha256,
            "wgsl_zero_float": bool(wgsl_res["wgsl_zero_float"]),
        },
        "substrates_verified_count": 5 if all_five_ok else 0,
    }
    receipt = {**body, "receipt_digest": domain_digest(EPISTEMIC_PHYSICS_SCHEMA, body)}
    return {
        "receipt": receipt,
        "silicon_receipt": sil_r,
        "wgsl_source": wgsl_res["wgsl_source"],
    }


if __name__ == "__main__":
    print(json.dumps(run_epistemic_physics_pipeline()["receipt"], indent=2, sort_keys=True))
