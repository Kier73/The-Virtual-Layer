r"""Stage 17 Pillar 3 — Live Sibling-Ecosystem Integration Bridges (`adapters.ecosystem_bridge`).

Directly wires the live sibling `VL-E` research repositories into `The Virtual Layer`
with zero mocks and zero vendoring:

- `rcpu_bridge`: Live `R-CPU-main` IQ/acoustic observation stack (`Signal8`, Rayleigh
  uncertainty ball $|y - qQ_k| + \varepsilon < R$, pilot channel equalizer, QPSK acoustic
  framing) -> `vl.external_bus.ExternalMemoryBus` (`PhysicalSignalSpaceMount`) and
  fail-closed `vl.authority.ReceiverHypervisor`.
- `structural_vision_bridge`: Live synced `Structural-Vision-main` (`bbf236e8`) exact
  affine dual obstruction witnesses ($Bv = 0 \land r^\top v = 1$), direct-sum weighted-matroid
  linear acquisition, and iterative polynomial hypothesis frontier (`EXACT` vs `INDETERMINATE`).
- `vlmath_bridge`: Live `VL-Math` Lean 4 cross-repo contract verifier checking
  `BinaryAffineCertificate`, `FiniteAffineCertificate`, `AdaptiveRouting`, and
  `ObservationContinuity` bit-for-bit against `The Virtual Layer` and `FileVisor`.
"""

from adapters.ecosystem_bridge.rcpu_bridge import (
    PhysicalSignalSpaceMount,
    RCPUAdmissionOutcome,
    RCPUBridgeError,
    RCPUHypervisorBridge,
    RayleighBallAnalysis,
    SIGNAL_FRAME_BYTES,
    analyze_rayleigh_ball,
    build_acoustic_qpsk_substrate,
    create_pilot_equalizer,
    discover_rcpu_repo,
    load_empirical_acoustic_wav,
    load_rcpu_module,
    mount_physical_signal_space,
    pack_signal_frame,
    rcpu_runtime_info,
    unpack_signal_frame,
)
from adapters.ecosystem_bridge.structural_vision_bridge import (
    AffineObstructionAnalysis,
    MatroidAcquisitionResult,
    PolynomialFrontierAnalysis,
    StructuralVisionBridgeError,
    analyze_affine_obstructions,
    analyze_polynomial_hypothesis_frontier,
    discover_structural_vision_repo,
    load_structural_vision_modules,
    plan_weighted_matroid_acquisition,
    structural_vision_runtime_info,
    verify_affine_obstruction_witness,
)
from adapters.ecosystem_bridge.vlmath_bridge import (
    ContractCheckResult,
    LeanModuleSpec,
    LeanPureOperationState,
    LeanRegimeRoutingCounts,
    VLMathBridgeError,
    build_finite_affine_certificate_fp,
    discover_vlmath_repo,
    inspect_lean_module,
    run_cross_repo_contract_audit,
    verify_adaptive_routing_against_lean,
    verify_finite_affine_packet_lean,
    verify_observation_continuity_against_lean,
    verify_operational_lts_against_lean,
    verify_vl_binary_affine_packet_against_lean,
    vlmath_runtime_info,
)
from adapters.ecosystem_bridge.triad_hooks import (
    VDNALangRibosomeHook,
    VLDGenomicAlgebraHook,
    VirtualLayerObserverHook,
    discover_sibling_chat_plugins,
)
from adapters.ecosystem_bridge.capstone_pipeline import (
    CapstoneResult,
    IStarCausalSandboxGuard,
    ScriptedHTTPRangeTransport,
    build_synthetic_safetensors_blob,
    diagnose_h1_obstruction,
    run_capstone_pipeline,
)
from adapters.ecosystem_bridge.cross_wave_bridge import (
    CrossWaveBridgeError,
    KoopmanDimensionWallError,
    MAX_VLKC_GF2_BITS,
    MAX_VLKC_GF2_WORDS,
    NonlinearBitTraceModel,
    RECEIPT_SCHEMA as CROSS_WAVE_RECEIPT_SCHEMA,
    compose_dec21_to_vl_receipt,
    infer_nonlinear_bit_trace,
    lift_bit_trace_model_to_vlkc,
    lift_nonlinear_bit_trace_to_vlkc,
    verify_cross_wave_receipt,
)
from adapters.ecosystem_bridge.compounding_loop import (
    COMPOUNDING_LOOP_SCHEMA,
    CompiledSkillCartridge,
    CompoundingLoopError,
    DomainCycleSpec,
    default_compounding_curriculum,
    run_compounding_capability_benchmark,
    verify_compounding_loop_receipt,
)

__all__ = [
    # R-CPU bridge
    "PhysicalSignalSpaceMount",
    "RCPUAdmissionOutcome",
    "RCPUBridgeError",
    "RCPUHypervisorBridge",
    "RayleighBallAnalysis",
    "SIGNAL_FRAME_BYTES",
    "analyze_rayleigh_ball",
    "build_acoustic_qpsk_substrate",
    "create_pilot_equalizer",
    "discover_rcpu_repo",
    "load_empirical_acoustic_wav",
    "load_rcpu_module",
    "mount_physical_signal_space",
    "pack_signal_frame",
    "rcpu_runtime_info",
    "unpack_signal_frame",
    # Structural-Vision bridge
    "AffineObstructionAnalysis",
    "MatroidAcquisitionResult",
    "PolynomialFrontierAnalysis",
    "StructuralVisionBridgeError",
    "analyze_affine_obstructions",
    "analyze_polynomial_hypothesis_frontier",
    "discover_structural_vision_repo",
    "load_structural_vision_modules",
    "plan_weighted_matroid_acquisition",
    "structural_vision_runtime_info",
    "verify_affine_obstruction_witness",
    # VL-Math bridge
    "ContractCheckResult",
    "LeanModuleSpec",
    "LeanPureOperationState",
    "LeanRegimeRoutingCounts",
    "VLMathBridgeError",
    "build_finite_affine_certificate_fp",
    "discover_vlmath_repo",
    "inspect_lean_module",
    "run_cross_repo_contract_audit",
    "verify_adaptive_routing_against_lean",
    "verify_finite_affine_packet_lean",
    "verify_observation_continuity_against_lean",
    "verify_operational_lts_against_lean",
    "verify_vl_binary_affine_packet_against_lean",
    "vlmath_runtime_info",
    # Triad NL/Genomic/vDNA hooks
    "VDNALangRibosomeHook",
    "VLDGenomicAlgebraHook",
    "VirtualLayerObserverHook",
    "discover_sibling_chat_plugins",
    # Minimal Viable Local Capstone Pipeline
    "CapstoneResult",
    "ScriptedHTTPRangeTransport",
    "build_synthetic_safetensors_blob",
    "run_capstone_pipeline",
    # Stage 20 Cross-Wave Bridge & Nonlinear ANF-Koopman Lift
    "CROSS_WAVE_RECEIPT_SCHEMA",
    "CrossWaveBridgeError",
    "KoopmanDimensionWallError",
    "MAX_VLKC_GF2_BITS",
    "MAX_VLKC_GF2_WORDS",
    "NonlinearBitTraceModel",
    "compose_dec21_to_vl_receipt",
    "infer_nonlinear_bit_trace",
    "lift_bit_trace_model_to_vlkc",
    "lift_nonlinear_bit_trace_to_vlkc",
    "verify_cross_wave_receipt",
    # Stage 20 Multi-Cycle Compounding Capability Loop
    "COMPOUNDING_LOOP_SCHEMA",
    "CompiledSkillCartridge",
    "CompoundingLoopError",
    "DomainCycleSpec",
    "default_compounding_curriculum",
    "run_compounding_capability_benchmark",
    "verify_compounding_loop_receipt",
]
