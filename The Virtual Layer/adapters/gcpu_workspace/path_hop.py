r"""Active Path-Compute Fabric Integration for G-CPU Workspace Hops (`adapters.gcpu_workspace.path_hop`).

Composes `The Virtual Layer`'s `ExternalMemoryBus` and `ActivePathComputeFabric` with G-CPU's
stateless `VL1:` relay capsules and bounded-RAM `DriveWorkspaceMount` / `GcpuRegistryMount`:

$$\mathcal{H}_{\text{G-CPU}}:
\underbrace{\text{Workspace Mounts}}_{\text{Drive / Sheets (bounded RAM)}}
\xrightarrow{\text{ActivePathComputeFabric}}
\underbrace{\text{VLKC} \xleftrightarrow{\text{Ed25519}} \text{VL1:}}_{\text{vl-core / Python / WASM parity}}
\xrightarrow{\text{verify}}
(\texttt{vl.path-compute-receipt.v1},\; \texttt{vl.gcpu-relay.v1}).$$
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from vl.authority import AuthorityRefusedError
from vl.canonical import Ed25519Keypair
from vl.capsule import ExternalSpaceAnchor, KeyStateCapsule, verify_cross_interpreter_parity
from vl.external_bus import (
    ActivePathComputeFabric,
    ExternalBusError,
    ExternalMemoryBus,
    verify_path_compute_receipt,
)

from adapters.gcpu_workspace.vl1_codec import (
    build_gcpu_relay_receipt,
    key_state_capsule_to_vl1,
    step_vl1_capsule,
    verify_gcpu_relay_receipt,
    vl1_to_key_state_capsule,
)


def anchor_capsule_to_workspace(
    capsule: KeyStateCapsule,
    external_bus: ExternalMemoryBus,
    window_specs: Sequence[Mapping[str, Any]],
) -> tuple[KeyStateCapsule, list[dict[str, Any]]]:
    """Read bounded windows from mounted workspace spaces on `external_bus` and bind their
    SHA-256 digests as `ExternalSpaceAnchor`s on `capsule` (strictly honoring `max_local_bytes`)."""
    if not window_specs:
        raise ExternalBusError("anchor_capsule_to_workspace requires >= 1 window_spec.")

    anchors: list[ExternalSpaceAnchor] = list(capsule.external_anchors)
    anchor_records: list[dict[str, Any]] = []
    for spec in window_specs:
        sid = str(spec["space_id"])
        mount = external_bus.get_mount(sid)
        offset = int(spec.get("offset", 0))
        default_len = min(mount.total_bytes - offset, external_bus.max_local_bytes)
        length = int(spec.get("length", default_len))
        _, w_receipt = external_bus.read_window(sid, offset, length)
        anchors.append(
            ExternalSpaceAnchor(
                space_id=sid,
                offset=w_receipt.offset,
                length=w_receipt.length,
                sha256=w_receipt.sha256,
                scope=w_receipt.scope,
            )
        )
        anchor_records.append(
            {
                "length": w_receipt.length,
                "locator": w_receipt.locator,
                "offset": w_receipt.offset,
                "sha256": w_receipt.sha256,
                "space_id": sid,
            }
        )

    anchored = KeyStateCapsule(
        capsule_id=capsule.capsule_id,
        substrate=capsule.substrate,
        epistemic_status=capsule.epistemic_status,
        observable_time=dict(capsule.observable_time),
        intention_scope=capsule.intention_scope,
        state=dict(capsule.state),
        law=dict(capsule.law),
        external_anchors=tuple(anchors),
        local_memory_budget=capsule.local_memory_budget,
        parent_capsule_digest=capsule.parent_capsule_digest,
    )
    return anchored, anchor_records


def execute_gcpu_workspace_hop(
    *,
    external_bus: ExternalMemoryBus,
    capsule: KeyStateCapsule,
    delta_steps: int,
    workspace_windows: Sequence[Mapping[str, Any]],
    sender_node_id: str = "VL_LOCAL_HOST",
    worker_node_id: str = "GCPU_WORKSPACE_RELAY",
    sender_seed32_hex: str | None = None,
    worker_seed32_hex: str | None = None,
    interpreter: str = "auto",
    verify_parity: bool = True,
    include_wasm_parity: bool = False,
    pipeline_id: str = "gcpu.workspace.path.v1",
    relay_id: str = "gcpu.workspace.relay.v1",
) -> dict[str, Any]:
    """Execute a full verified Local (`vl-core`/`VLKC`) -> `VL1:` -> Google Workspace -> Receipt hop.

    1. Anchors `capsule` to bounded windows read from mounted Drive/Sheets spaces on `external_bus`.
    2. Runs `ActivePathComputeFabric` over the mounted workspace spaces (`word_xor_checksum`)
       followed by a `capsule_step` hop, producing a verified `vl.path-compute-receipt.v1`.
    3. Encodes the anchored `KeyStateCapsule` into an Ed25519-signed `VL1:` intent token,
       verifies & steps it through the `VL1:` relay codec (`step_vl1_capsule`), and asserts
       bit-identical stepped capsule digest + `VLKC` wire SHA-256 against `ActivePathComputeFabric`.
    4. Emits and fail-closed verifies a `vl.gcpu-relay.v1` receipt binding both planes.
    """
    if not capsule.is_binary_jumpable:
        raise ExternalBusError(
            f"execute_gcpu_workspace_hop requires a binary-jumpable capsule substrate, got {capsule.substrate!r}."
        )

    # 1. Anchor capsule to bounded workspace windows
    anchored_cap, anchor_records = anchor_capsule_to_workspace(
        capsule, external_bus, workspace_windows
    )

    # 2. Run ActivePathComputeFabric: workspace checksum hops + capsule_step hop
    fabric = ActivePathComputeFabric(external_bus)
    hops_spec: list[dict[str, Any]] = []
    for idx, rec in enumerate(anchor_records):
        hops_spec.append(
            {
                "hop_id": f"hop-workspace-{idx}-{rec['space_id']}",
                "stage": {
                    "chunk_bytes": min(external_bus.max_local_bytes, max(64, rec["length"])),
                    "length": rec["length"],
                    "offset": rec["offset"],
                    "op": "word_xor_checksum",
                    "role": "relay_compute",
                    "space_id": rec["space_id"],
                },
            }
        )
    hops_spec.append(
        {
            "capsule": anchored_cap.to_dict(),
            "delta_steps": int(delta_steps),
            "hop_id": "hop-local-vlkc-step",
            "interpreter": interpreter,
            "op": "capsule_step",
            "role": "relay_compute",
        }
    )
    path_res = fabric.execute_pipeline(hops_spec, pipeline_id=pipeline_id)
    path_ver = verify_path_compute_receipt(path_res["receipt"])
    path_stepped_cap = KeyStateCapsule.from_dict(path_res["output"]["capsule"])
    path_nav = path_res["output"]["navigation"]

    # 3. Bidirectional VLKC -> VL1: -> VLKC relay round-trip with Ed25519 verification
    trusted_pubkeys: dict[str, str] | None = None
    if sender_seed32_hex is not None:
        s_kp = Ed25519Keypair.from_seed(bytes.fromhex(sender_seed32_hex))
        trusted_pubkeys = {sender_node_id: s_kp.public_key_hex}
    if worker_seed32_hex is not None:
        w_kp = Ed25519Keypair.from_seed(bytes.fromhex(worker_seed32_hex))
        if trusted_pubkeys is None:
            trusted_pubkeys = {}
        trusted_pubkeys[worker_node_id] = w_kp.public_key_hex

    in_vl1, in_vl1_tok = key_state_capsule_to_vl1(
        anchored_cap,
        node_id=sender_node_id,
        substrate=f"vl-core:{path_nav['interpreter_used']}",
        seed32_hex=sender_seed32_hex,
        delta_steps=int(delta_steps),
    )
    step_res = step_vl1_capsule(
        in_vl1_tok,
        worker_node_id=worker_node_id,
        delta_steps=int(delta_steps),
        worker_substrate="gcpu-workspace-relay",
        interpreter=interpreter,
        worker_seed32_hex=worker_seed32_hex,
        trusted_sender_pubkeys=trusted_pubkeys,
        verify_parity=False,
        relay_id=relay_id,
    )

    # Verify the emitted VL1: receipt token decodes back to the exact same KeyStateCapsule
    decoded_out_cap, decoded_out_vl1 = vl1_to_key_state_capsule(
        step_res["output_vl1_token"],
        trusted_pubkeys=trusted_pubkeys,
        require_signed=(worker_seed32_hex is not None),
    )

    if decoded_out_cap.capsule_digest != path_stepped_cap.capsule_digest:
        raise AuthorityRefusedError(
            "Divergence between ActivePathComputeFabric capsule_step and VL1: relay round-trip!"
        )
    if step_res["navigation"]["wire_sha256"] != path_nav["wire_sha256"]:
        raise AuthorityRefusedError(
            "VLKC wire SHA-256 mismatch between ActivePathComputeFabric and VL1: relay!"
        )

    parity_report: dict[str, Any] | None = None
    if verify_parity:
        parity_report = verify_cross_interpreter_parity(
            anchored_cap,
            int(delta_steps),
            include_wasm=include_wasm_parity,
        )
        if parity_report["capsule_digest"] != decoded_out_cap.capsule_digest:
            raise AuthorityRefusedError("Cross-interpreter parity digest mismatch!")

    bus_stats = external_bus.stats()
    relay_receipt = build_gcpu_relay_receipt(
        relay_id=relay_id,
        direction="workspace_path_hop",
        input_vl1_digest=in_vl1["capsule_digest"],
        output_vl1_digest=decoded_out_vl1["capsule_digest"],
        input_vlkc_digest=anchored_cap.capsule_digest,
        output_vlkc_digest=decoded_out_cap.capsule_digest,
        vlkc_wire_sha256=path_nav["wire_sha256"],
        delta_steps=int(delta_steps),
        interpreter_used=path_nav["interpreter_used"],
        signed_verified=bool(sender_seed32_hex is not None and worker_seed32_hex is not None),
        hop_count=len(decoded_out_vl1["hop_trace"]) + len(path_res["receipt"]["hops"]),
        workspace_anchors=anchor_records,
        max_local_bytes=int(bus_stats["max_local_bytes"]),
        peak_resident_bytes=int(bus_stats["peak_resident_bytes"]),
    )
    relay_ver = verify_gcpu_relay_receipt(relay_receipt)

    return {
        "anchored_capsule": anchored_cap,
        "bit_identical_path_and_vl1": True,
        "bus_stats": bus_stats,
        "gcpu_relay_receipt": relay_receipt,
        "gcpu_relay_verification": relay_ver,
        "next_capsule": decoded_out_cap,
        "parity": parity_report,
        "path_receipt": path_res["receipt"],
        "path_verification": path_ver,
        "vl1_intent_token": in_vl1_tok,
        "vl1_receipt_token": step_res["output_vl1_token"],
    }
