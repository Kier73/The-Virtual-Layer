"""Re-export `adapters.algebra_sat` inside `vl.adapters.algebra_sat`."""

from adapters.algebra_sat import (
    ByteOp,
    CompiledGf2Ground,
    Gf2ByteProgram,
    ObstructionRouter,
    ProofCrdtReplica,
    UnsupportedGroundError,
    certify_a17_horn_backdoor_obstruction,
    compile_gf2_byte_ground,
    construct_symbolic_krylov_quotient,
    solve_tsp_active_cone,
    verify_a17_obstruction_certificate,
    verify_f2_matmul_tensor,
)

__all__ = [
    "ByteOp",
    "CompiledGf2Ground",
    "Gf2ByteProgram",
    "ObstructionRouter",
    "ProofCrdtReplica",
    "UnsupportedGroundError",
    "certify_a17_horn_backdoor_obstruction",
    "compile_gf2_byte_ground",
    "construct_symbolic_krylov_quotient",
    "solve_tsp_active_cone",
    "verify_a17_obstruction_certificate",
    "verify_f2_matmul_tensor",
]
