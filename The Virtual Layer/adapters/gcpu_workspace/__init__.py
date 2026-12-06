"""Unified G-CPU <-> The Virtual Layer Bidirectional Transport & Memory Adapter (`adapters.gcpu_workspace`).

Public API:
- `vl1_codec`: Lossless `VL1:` <-> `vl.key-state-capsule.v1` / binary `VLKC` bridge + `vl.gcpu-relay.v1` receipts.
- `workspace_mount`: Bounded-RAM `DriveWorkspaceMount` & `GcpuRegistryMount` (`ExternalSpaceMount`).
- `path_hop`: `ActivePathComputeFabric` integration for Local <-> `VL1:` <-> Google Workspace hops.
"""

from adapters.gcpu_workspace.path_hop import (
    anchor_capsule_to_workspace,
    execute_gcpu_workspace_hop,
)
from adapters.gcpu_workspace.vl1_codec import (
    CAPSULE_PREFIX,
    DEFAULT_MAX_DECOMPRESSED_BYTES,
    GCPU_RELAY_RECEIPT_SCHEMA,
    SCHEMA_VL_RELAY_CAPSULE,
    VLKC_BRIDGE_TASK_KIND,
    Vl1CodecError,
    build_gcpu_relay_receipt,
    canonical_ascii_json,
    decode_vl1_token,
    encode_vl1_token,
    key_state_capsule_to_vl1,
    sha256_canonical_ascii,
    sign_vl1_capsule,
    step_vl1_capsule,
    verify_gcpu_relay_receipt,
    verify_vl1_capsule,
    vl1_to_key_state_capsule,
)
from adapters.gcpu_workspace.workspace_mount import (
    DEFAULT_GCPU_FOLDER_ID,
    DEFAULT_GCPU_REGISTRY_ID,
    DEFAULT_GCPU_RELAY_FILE_ID,
    DriveWorkspaceMount,
    GcpuRegistryMount,
    gdrive_cli_available,
    gsheets_cli_available,
    validate_a1_range,
    validate_drive_id,
)

__all__ = [
    "CAPSULE_PREFIX",
    "DEFAULT_GCPU_FOLDER_ID",
    "DEFAULT_GCPU_REGISTRY_ID",
    "DEFAULT_GCPU_RELAY_FILE_ID",
    "DEFAULT_MAX_DECOMPRESSED_BYTES",
    "DriveWorkspaceMount",
    "GCPU_RELAY_RECEIPT_SCHEMA",
    "GcpuRegistryMount",
    "SCHEMA_VL_RELAY_CAPSULE",
    "VLKC_BRIDGE_TASK_KIND",
    "Vl1CodecError",
    "anchor_capsule_to_workspace",
    "build_gcpu_relay_receipt",
    "canonical_ascii_json",
    "decode_vl1_token",
    "encode_vl1_token",
    "execute_gcpu_workspace_hop",
    "gdrive_cli_available",
    "gsheets_cli_available",
    "key_state_capsule_to_vl1",
    "sha256_canonical_ascii",
    "sign_vl1_capsule",
    "step_vl1_capsule",
    "validate_a1_range",
    "validate_drive_id",
    "verify_gcpu_relay_receipt",
    "verify_vl1_capsule",
    "vl1_to_key_state_capsule",
]
