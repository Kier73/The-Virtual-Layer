r"""Stage 14 Pillar 1 — `FAB-16M` 16,777,216-Addressable Sparse Self-Computing VM Pool +
EmbeddingGemma Conversational Mesh (`adapters/fab16m_mesh`).
"""

from __future__ import annotations

from adapters.fab16m_mesh.fabric import (
    FAB16M_MESH_REQUIRED_KEYS,
    FAB16M_MESH_SCHEMA,
    VALID_REALIZERS,
    Fab16MMesh,
    Fab16MMeshError,
    LocusRouteMatch,
    RealizerHook,
    build_fab16m_mesh_receipt,
    encode_query_text,
    run_wsl2_loopback_vlkc_hop,
    verify_fab16m_mesh_receipt,
)
from adapters.fab16m_mesh.locus import (
    ADDRESS_SPACE_SIZE,
    MAX_LOOPBACK_LOCUS,
    MIN_LOOPBACK_LOCUS,
    Fab16MLocusError,
    SparseClock,
    SparseVMCell,
    build_locus_capsule,
    locus_to_loopback_ipv4,
    loopback_ipv4_to_locus,
    rank_realizers,
    select_realizer,
    synthesize_locus_vector,
    validate_locus_id,
)

__all__ = [
    "ADDRESS_SPACE_SIZE",
    "FAB16M_MESH_REQUIRED_KEYS",
    "FAB16M_MESH_SCHEMA",
    "MAX_LOOPBACK_LOCUS",
    "MIN_LOOPBACK_LOCUS",
    "VALID_REALIZERS",
    "Fab16MLocusError",
    "Fab16MMesh",
    "Fab16MMeshError",
    "LocusRouteMatch",
    "RealizerHook",
    "SparseClock",
    "SparseVMCell",
    "build_fab16m_mesh_receipt",
    "build_locus_capsule",
    "encode_query_text",
    "locus_to_loopback_ipv4",
    "loopback_ipv4_to_locus",
    "rank_realizers",
    "run_wsl2_loopback_vlkc_hop",
    "select_realizer",
    "synthesize_locus_vector",
    "validate_locus_id",
    "verify_fab16m_mesh_receipt",
]
