"""Stage 11 Pillar 3 — Intention- & Observation-Formed Minimal Processors
(`INTENT-001` / `ONP-001` -> `VLKC` + Synthesizable Verilog-2001 RTL).
"""

from .moore_quotient import (
    FiniteMooreMachine,
    FormedMooreQuotient,
    HardwareSynthError,
    ObservationTransitionSample,
    form_minimal_moore_quotient,
    synthesize_moore_from_external_space,
    synthesize_moore_from_observations,
    verify_moore_quotient,
)
from .rtl_verify import (
    HARDWARE_RECEIPT_SCHEMA,
    detect_iverilog_backend,
    run_iverilog_simulation,
    verify_hardware_realizer_receipt,
    verify_moore_quotient_rtl,
    verify_vlkc_capsule_rtl,
)
from .verilog_lower import (
    LoweredVerilogArtifact,
    lower_moore_quotient_to_verilog,
    lower_vlkc_capsule_to_verilog,
)

__all__ = [
    "FiniteMooreMachine",
    "FormedMooreQuotient",
    "HARDWARE_RECEIPT_SCHEMA",
    "HardwareSynthError",
    "LoweredVerilogArtifact",
    "ObservationTransitionSample",
    "detect_iverilog_backend",
    "form_minimal_moore_quotient",
    "lower_moore_quotient_to_verilog",
    "lower_vlkc_capsule_to_verilog",
    "run_iverilog_simulation",
    "synthesize_moore_from_external_space",
    "synthesize_moore_from_observations",
    "verify_hardware_realizer_receipt",
    "verify_moore_quotient",
    "verify_moore_quotient_rtl",
    "verify_vlkc_capsule_rtl",
]
