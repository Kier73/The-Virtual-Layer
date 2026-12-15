r"""MT-3: Autonomous Edge Swarm Simulation on Tiny Power Budgets.

Simulates $N \ge 4$ L1/L2-cache-resident edge nodes exchanging KB-scale
`KeyStateCapsules` and 168-byte CoW deltas (`SAV7 WAL64` framing) over `R-CPU`
(`QAMRefusalGate` Rayleigh uncertainty-ball admission) with cellular sheaf $H^1$
poisoned-peer detection, isolation, and fail-closed quarantine.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import struct
from typing import Any

from adapters.ecosystem_bridge.capstone_pipeline import diagnose_h1_obstruction
from adapters.ecosystem_bridge.rcpu_bridge import load_rcpu_module
from adapters.ecosystem_bridge.substrate_parity import _dual_audit_capsule
from vl.canonical import domain_digest, validate_canonical_metadata_v1
from vl.capsule import KeyStateCapsule

# Exact 168-byte SAV7 WAL64 CoW delta record layout:
# magic(4s="SAV7") version(H=1) flags(H) node_id(I) epoch(Q)
# delta_q16(8i = 32B) prev_wal_sha256(32s) state_sha256(32s) record_sha256(32s)
# reserved(20s) -> 4+2+2+4+8 + 32 + 32 + 32 + 32 + 20 = 168 bytes exact!
WAL64_RECORD_STRUCT = struct.Struct("<4sHHIQ8i32s32s32s20s")
WAL64_RECORD_BYTES: int = WAL64_RECORD_STRUCT.size  # 168 bytes
assert WAL64_RECORD_BYTES == 168

MAX_CAPSULE_WIRE_BYTES: int = 4096  # KB-scale wire budget per peer capsule


class EdgeSwarmError(ValueError):
    """Fail-closed error in MT-3 edge swarm protocol."""


def encode_wal64_cow_delta(
    *,
    node_id: int,
    epoch: int,
    delta_q16: tuple[int, ...],
    prev_wal_digest: bytes,
    state_digest: bytes,
    flags: int = 0,
) -> bytes:
    """Encode an exact 168-byte SAV7 WAL64 Copy-on-Write delta record."""
    if len(delta_q16) != 8:
        raise EdgeSwarmError(f"delta_q16 must have 8 Q16.16 lanes, got {len(delta_q16)}")
    if len(prev_wal_digest) != 32 or len(state_digest) != 32:
        raise EdgeSwarmError("prev_wal_digest and state_digest must be 32 bytes")
    body = struct.pack(
        "<4sHHIQ8i32s32s",
        b"SAV7",
        1,
        flags,
        node_id,
        epoch,
        *delta_q16,
        prev_wal_digest,
        state_digest,
    )
    record_sha = hashlib.sha256(body).digest()
    record = WAL64_RECORD_STRUCT.pack(
        b"SAV7",
        1,
        flags,
        node_id,
        epoch,
        *delta_q16,
        prev_wal_digest,
        state_digest,
        record_sha,
        b"\x00" * 20,
    )
    assert len(record) == WAL64_RECORD_BYTES
    return record


def verify_wal64_cow_delta(record: bytes) -> dict[str, Any]:
    """Verify integrity and framing of a 168-byte SAV7 WAL64 CoW delta record."""
    if len(record) != WAL64_RECORD_BYTES:
        raise EdgeSwarmError(f"Expected 168-byte WAL64 record, got {len(record)} bytes")
    fields = WAL64_RECORD_STRUCT.unpack(record)
    magic, version, flags, node_id, epoch = fields[0], fields[1], fields[2], fields[3], fields[4]
    delta_q16 = fields[5:13]
    prev_wal, state_sha, rec_sha, reserved = fields[13], fields[14], fields[15], fields[16]
    if magic != b"SAV7" or version != 1:
        raise EdgeSwarmError(f"Invalid WAL64 magic/version: {magic!r} v{version}")
    if reserved != b"\x00" * 20:
        raise EdgeSwarmError("WAL64_NONZERO_RESERVED_BYTES")
    expected_sha = hashlib.sha256(record[:116]).digest()
    if rec_sha != expected_sha:
        raise EdgeSwarmError("WAL64_RECORD_DIGEST_MISMATCH")
    return {
        "node_id": node_id,
        "epoch": epoch,
        "flags": flags,
        "delta_q16": list(delta_q16),
        "prev_wal_hex": prev_wal.hex(),
        "state_sha256": state_sha.hex(),
        "record_sha256": rec_sha.hex(),
        "record_bytes": len(record),
    }


@dataclass(frozen=True)
class EdgePeerPacket:
    peer_id: str
    node_idx: int
    epoch: int
    delta_q16: tuple[int, ...]
    wal64_record: bytes
    capsule_dict: dict[str, Any]
    capsule_wire_bytes: int
    rf_snr_sigma: float  # physical channel noise sigma for R-CPU QAMRefusalGate
    poisoned: bool = False


def _evaluate_rcpu_admission(peer_id: str, rf_snr_sigma: float, *, tick: int = 1) -> tuple[bool, str]:
    """Gate physical packet admission through live `R-CPU-main` QAMRefusalGate."""
    import math

    _, rcpu_mod = load_rcpu_module()
    gate = rcpu_mod.QAMRefusalGate(
        expected_quorum=1,
        acceptance_radius=0.45,
        null_conflict_radius=0.25,
    )
    q0 = complex(rcpu_mod.QPSK_SYMBOLS["Q0"])
    obs = rcpu_mod.PhysicalObservation(
        domain="mt3.edge.rf",
        symbol_tick=tick,
        monotonic_ns=tick * 1_000_000,
        raw_i=q0.real,
        raw_q=q0.imag,
        phase_rad=math.atan2(q0.imag, q0.real),
        magnitude=abs(q0),
        contributing_sources=(peer_id,),
        uncertainty_radius=float(rf_snr_sigma),
    )
    verdict = gate.evaluate(obs)
    raw_status = getattr(verdict, "status", "CONFLICT")
    status = str(getattr(raw_status, "value", raw_status))
    admitted = status == "AUTHORIZED"
    return admitted, status


def run_edge_swarm_simulation(
    *,
    num_honest_nodes: int = 4,
    poisoned_peers: dict[str, tuple[int, ...]] | None = None,
    noisy_rf_peers: set[str] | None = None,
    epoch: int = 1,
    honest_delta_q16: tuple[int, ...] = (65536, 32768, -16384, 8192, 4096, 0, -4096, 16384),
) -> dict[str, Any]:
    """Run an end-to-end MT-3 multi-node edge swarm round over R-CPU + Sheaf H^1.

    - Each node emits a 168-byte SAV7 WAL64 delta and a KB-scale KeyStateCapsule (< 4 KB).
    - Noisy RF peers are rejected fail-closed at the R-CPU Rayleigh QAMRefusalGate.
    - Poisoned peers with contradictory deltas induce sheaf H^1 != 0, are isolated via
      `diagnose_h1_obstruction`, and quarantined with zero mutation to honest nodes.
    - Honest majority converges to H^1 == 0 and emits a dual-audited consensus capsule.
    """
    if num_honest_nodes < 3:
        raise EdgeSwarmError("Edge swarm requires at least 3 honest nodes for majority isolation")
    poisoned_peers = dict(poisoned_peers or {})
    noisy_rf_peers = set(noisy_rf_peers or ())

    prev_wal = hashlib.sha256(f"swarm-genesis-epoch-{epoch - 1}".encode("utf-8")).digest()
    packets: list[EdgePeerPacket] = []

    # Build honest peer packets
    for idx in range(num_honest_nodes):
        peer_id = f"edge-node-{idx:02d}"
        state_digest_hex = domain_digest(
            "vl.mt3.edge-state.v1",
            {"epoch": epoch, "delta_q16": list(honest_delta_q16)},
        )
        wal = encode_wal64_cow_delta(
            node_id=idx,
            epoch=epoch,
            delta_q16=honest_delta_q16,
            prev_wal_digest=prev_wal,
            state_digest=bytes.fromhex(state_digest_hex),
        )
        verify_wal64_cow_delta(wal)
        cap = KeyStateCapsule.from_gtns_envelope(
            capsule_id=f"mt3-{peer_id}-e{epoch}",
            triple_seal_digest=state_digest_hex,
            codec_profile="mt3_edge_wal64_v1",
            container_version="2.2",
            five_adic_bucket=idx % 25,
            rho_ppm=1_000_000,
            k3_status="true",
            conflict_h1=False,
            seal_tag="istar8_2i_u64",
            state_digest=state_digest_hex,
            resident_bytes=WAL64_RECORD_BYTES,
            max_local_bytes=4096,
            intention_scope="mt3:edge-swarm-update",
        ).to_dict()
        wire_bytes = len(json.dumps(cap, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        if wire_bytes > MAX_CAPSULE_WIRE_BYTES:
            raise EdgeSwarmError(f"Peer capsule exceeded KB budget: {wire_bytes} > {MAX_CAPSULE_WIRE_BYTES}")
        sigma = 0.60 if peer_id in noisy_rf_peers else 0.05
        packets.append(
            EdgePeerPacket(
                peer_id=peer_id,
                node_idx=idx,
                epoch=epoch,
                delta_q16=honest_delta_q16,
                wal64_record=wal,
                capsule_dict=cap,
                capsule_wire_bytes=wire_bytes,
                rf_snr_sigma=sigma,
                poisoned=False,
            )
        )

    # Build poisoned peer packets
    for p_offset, (peer_id, bad_delta) in enumerate(sorted(poisoned_peers.items())):
        node_idx = num_honest_nodes + p_offset
        state_digest_hex = domain_digest(
            "vl.mt3.edge-state.v1",
            {"epoch": epoch, "delta_q16": list(bad_delta)},
        )
        wal = encode_wal64_cow_delta(
            node_id=node_idx,
            epoch=epoch,
            delta_q16=bad_delta,
            prev_wal_digest=prev_wal,
            state_digest=bytes.fromhex(state_digest_hex),
        )
        verify_wal64_cow_delta(wal)
        cap = KeyStateCapsule.from_gtns_envelope(
            capsule_id=f"mt3-{peer_id}-e{epoch}",
            triple_seal_digest=state_digest_hex,
            codec_profile="mt3_edge_wal64_v1",
            container_version="2.2",
            five_adic_bucket=node_idx % 25,
            rho_ppm=1_000_000,
            k3_status="true",
            conflict_h1=False,
            seal_tag="istar8_2i_u64",
            state_digest=state_digest_hex,
            resident_bytes=WAL64_RECORD_BYTES,
            max_local_bytes=4096,
            intention_scope="mt3:edge-swarm-update",
        ).to_dict()
        wire_bytes = len(json.dumps(cap, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        if wire_bytes > MAX_CAPSULE_WIRE_BYTES:
            raise EdgeSwarmError(f"Peer capsule exceeded KB budget: {wire_bytes} > {MAX_CAPSULE_WIRE_BYTES}")
        sigma = 0.60 if peer_id in noisy_rf_peers else 0.05
        packets.append(
            EdgePeerPacket(
                peer_id=peer_id,
                node_idx=node_idx,
                epoch=epoch,
                delta_q16=bad_delta,
                wal64_record=wal,
                capsule_dict=cap,
                capsule_wire_bytes=wire_bytes,
                rf_snr_sigma=sigma,
                poisoned=True,
            )
        )

    # Stage 1: R-CPU physical link admission (Rayleigh uncertainty-ball refusal gate)
    rf_admitted: list[EdgePeerPacket] = []
    rf_refused: list[dict[str, str]] = []
    for pkt in packets:
        ok, gate_status = _evaluate_rcpu_admission(pkt.peer_id, pkt.rf_snr_sigma)
        if ok:
            rf_admitted.append(pkt)
        else:
            rf_refused.append({"peer_id": pkt.peer_id, "gate_status": gate_status})

    # Stage 2: Cellular Sheaf H^1 obstruction check across all RF-admitted peers
    from types import SimpleNamespace

    admitted_ids = [pkt.peer_id for pkt in rf_admitted]
    peer_by_id = {pkt.peer_id: pkt for pkt in rf_admitted}

    def _build_sheaf_edges(peer_ids: list[str]) -> list[Any]:
        out_edges: list[Any] = []
        for i in range(len(peer_ids)):
            for j in range(i + 1, len(peer_ids)):
                di = peer_by_id[peer_ids[i]].delta_q16
                dj = peer_by_id[peer_ids[j]].delta_q16
                l1_diff = sum(abs(a - b) for a, b in zip(di, dj))
                disc_ppm = min(1_000_000, l1_diff) if l1_diff > 0 else 0
                out_edges.append(
                    SimpleNamespace(u=i, v=j, discrepancy_ppm=disc_ppm, gauge_diff_mod8=0)
                )
        return out_edges

    wal_sample = [{
        "name": f"wal64_epoch_{epoch}",
        "offset": 0,
        "tensor_bytes": WAL64_RECORD_BYTES,
        "raw_bytes": b"\x00" * WAL64_RECORD_BYTES,
    }]
    sheaf_edges = _build_sheaf_edges(admitted_ids)
    h1_diag = diagnose_h1_obstruction(
        edges=sheaf_edges,
        observer_names=admitted_ids,
        sampled_tensors=wal_sample,
        etag=f'"mt3-swarm-epoch-{epoch}"',
    )
    initial_h1_nonzero = len(h1_diag["conflicting_edges"]) > 0

    # Isolate exact Byzantine/poisoned peers: equivalence classes over delta_q16;
    # honest strict majority forms the canonical sheaf section; minority dissenters are quarantined.
    class_members: dict[tuple[int, ...], list[str]] = {}
    for pid in admitted_ids:
        class_members.setdefault(peer_by_id[pid].delta_q16, []).append(pid)
    majority_delta, majority_peers = max(class_members.items(), key=lambda kv: (len(kv[1]), kv[1]))
    if len(majority_peers) * 2 <= len(admitted_ids):
        raise EdgeSwarmError("No strict honest majority available to resolve H^1 obstruction")

    quarantined_peers: list[str] = sorted(pid for pid in admitted_ids if pid not in majority_peers)

    # Stage 3: Quarantine dissenting peers and re-verify H^1 == 0 on surviving honest quorum
    surviving = [peer_by_id[pid] for pid in sorted(majority_peers)]
    surviving_ids = [pkt.peer_id for pkt in surviving]
    post_edges = _build_sheaf_edges(surviving_ids)
    post_diag = diagnose_h1_obstruction(
        edges=post_edges,
        observer_names=surviving_ids,
        sampled_tensors=wal_sample,
        etag=f'"mt3-swarm-epoch-{epoch}"',
    )
    if len(post_diag["conflicting_edges"]) > 0:
        raise EdgeSwarmError("Swarm failed to converge to H^1 == 0 after quarantining dissenting peers")

    consensus_delta = list(majority_delta)
    consensus_digest = domain_digest(
        "vl.mt3.edge-swarm-consensus.v1",
        {
            "epoch": epoch,
            "honest_quorum_size": len(surviving),
            "quarantined_peers": quarantined_peers,
            "consensus_delta_q16": consensus_delta,
            "wal64_record_bytes": WAL64_RECORD_BYTES,
        },
    )

    consensus_capsule = KeyStateCapsule.from_gtns_envelope(
        capsule_id=f"mt3-swarm-consensus-e{epoch}",
        triple_seal_digest=consensus_digest,
        codec_profile="mt3_edge_swarm_consensus_v1",
        container_version="2.2",
        five_adic_bucket=epoch % 25,
        rho_ppm=1_000_000,
        k3_status="true",
        conflict_h1=False,
        seal_tag="istar8_2i_u64",
        state_digest=consensus_digest,
        resident_bytes=WAL64_RECORD_BYTES * len(surviving),
        max_local_bytes=65_536,
        intention_scope="mt3:edge-swarm-consensus",
    ).to_dict()
    dual_audit = _dual_audit_capsule(consensus_capsule)

    max_peer_wire_bytes = max((p.capsule_wire_bytes for p in packets), default=0)
    result = {
        "schema": "vl.mt3.edge-swarm-simulation.v1",
        "epoch": epoch,
        "total_peers": len(packets),
        "rf_admitted_count": len(rf_admitted),
        "rf_refused": rf_refused,
        "wal64_record_bytes": WAL64_RECORD_BYTES,
        "max_peer_capsule_wire_bytes": max_peer_wire_bytes,
        "kb_budget_ok": max_peer_wire_bytes <= MAX_CAPSULE_WIRE_BYTES,
        "initial_h1_nonzero": initial_h1_nonzero,
        "initial_conflicting_edge_count": len(h1_diag["conflicting_edges"]),
        "quarantined_peers": quarantined_peers,
        "post_quarantine_h1_nonzero": len(post_diag["conflicting_edges"]) > 0,
        "honest_quorum_peers": surviving_ids,
        "consensus_delta_q16": consensus_delta,
        "honest_state_preserved": consensus_delta == list(honest_delta_q16),
        "consensus_capsule": consensus_capsule,
        "dual_audit": dual_audit,
    }
    validate_canonical_metadata_v1(result)
    return result
