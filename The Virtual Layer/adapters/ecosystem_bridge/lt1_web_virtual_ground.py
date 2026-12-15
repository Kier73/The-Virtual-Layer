r"""LT-1 — The Web as One Addressable, Verifiable Computer (`lt1_web_virtual_ground.py`).

Wires the live cross-repo stack:
  1. `FileVisor-main` (`RemoteHTTPSource`, strong-ETag `If-Match` HTTP 206 Range streaming,
     fail-closed HTTP 412 `SourceChangedError` on any 1-byte remote mutation).
  2. `VL-64-main` (`filevisor.integrations.vl64.build_ground` -> `experiments.byte_fabric`)
     turning admitted ETag-pinned byte observations into a verified VL-64 Byte Ground.
  3. `E-CPU-main` (`filevisor.integrations.ecpu.build_data_ground` + `mailcpu.structural_memory.StructuralMemoryRegistry`)
     lifting verified deterministic mathematical laws from the observed byte stream into local
     Structural Memory pinned to the exact strong ETag & observation digest, enabling guarded
     $O(\log t)$ navigation without re-downloading the remote object.
  4. `The Virtual Layer` (`KeyStateCapsule`, `diagnose_h1_obstruction`, dual-audited by
     `audit.py` + `audit.mjs`) sharing proof-carrying capsules across peers with cellular
     sheaf $H^1$ Byzantine quarantine.

All emitted receipts and capsules are strictly zero-float canonical JSON
(`validate_canonical_metadata_v1` clean).
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

from vl.canonical import domain_digest, validate_canonical_metadata_v1
from vl.capsule import KeyStateCapsule
from vl.handles import ensure_filevisor_importable

from adapters.ecosystem_bridge.capstone_pipeline import diagnose_h1_obstruction
from adapters.ecosystem_bridge.substrate_parity import _dual_audit_capsule

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
ECOSYSTEM_ROOT = WORKSPACE_ROOT.parent
VL64_ROOT = ECOSYSTEM_ROOT / "VL-64-main"
ECPU_ROOT = ECOSYSTEM_ROOT / "E-CPU-main"


class LT1WebGroundError(ValueError):
    """Fail-closed error in LT-1 Web Virtual Ground pipeline."""


def _ensure_lt1_repos_on_path() -> None:
    ensure_filevisor_importable()
    for path in (VL64_ROOT / "src", VL64_ROOT, ECPU_ROOT):
        p_str = str(path)
        if p_str not in sys.path:
            sys.path.insert(0, p_str)


class PinnedWebShardTransport:
    """In-process deterministic HTTPS Range + strong-ETag transport for FileVisor.

    Supports HEAD, GET with `Range: bytes=start-end` and `If-Match: "<etag>"`,
    strong ETag derivation from content SHA-256, and `mutate_byte(offset)` to
    trigger authentic HTTP 412 Precondition Failed drift on any 1-byte mutation.
    """

    def __init__(self, payload: bytes) -> None:
        self._data = bytearray(payload)
        self.request_log: list[dict[str, Any]] = []
        self.bytes_served: int = 0

    @property
    def total_bytes(self) -> int:
        return len(self._data)

    @property
    def strong_etag(self) -> str:
        digest = hashlib.sha256(bytes(self._data)).hexdigest()[:24]
        return f'"{digest}"'

    def mutate_byte(self, offset: int) -> None:
        """Flip 1 bit at `offset`, invalidating the strong ETag."""
        if offset < 0 or offset >= len(self._data):
            raise IndexError(f"offset {offset} out of range for {len(self._data)} bytes")
        self._data[offset] ^= 0x01

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        timeout: float,
        max_body_bytes: int,
    ) -> Any:
        _ensure_lt1_repos_on_path()
        from filevisor.http_range import HTTPResponse

        norm_headers = {str(k).lower(): str(v).strip() for k, v in headers.items()}
        cur_etag = self.strong_etag
        total = len(self._data)

        if method == "HEAD":
            self.request_log.append({"method": "HEAD", "status": 200, "etag": cur_etag})
            return HTTPResponse(
                status=200,
                headers={
                    "accept-ranges": "bytes",
                    "content-length": str(total),
                    "etag": cur_etag,
                    "content-type": "application/octet-stream",
                },
                body=b"",
            )

        if method != "GET":
            return HTTPResponse(status=405, headers={"etag": cur_etag}, body=b"")

        # Enforce strong ETag precondition (RFC 9110 If-Match -> HTTP 412 on mismatch)
        if_match = norm_headers.get("if-match")
        if if_match is not None and if_match != cur_etag:
            self.request_log.append(
                {"method": "GET", "status": 412, "expected_etag": if_match, "actual_etag": cur_etag}
            )
            return HTTPResponse(
                status=412,
                headers={"etag": cur_etag, "content-length": "0"},
                body=b"",
            )

        range_hdr = norm_headers.get("range", "")
        if not range_hdr.startswith("bytes="):
            return HTTPResponse(status=400, headers={"etag": cur_etag}, body=b"")
        spec = range_hdr[len("bytes=") :].strip()
        if "-" not in spec:
            return HTTPResponse(status=400, headers={"etag": cur_etag}, body=b"")
        start_s, end_s = spec.split("-", 1)
        start_s = start_s.strip()
        end_s = end_s.strip()
        if not start_s:
            return HTTPResponse(status=400, headers={"etag": cur_etag}, body=b"")
        try:
            start = int(start_s)
            end = (total - 1) if end_s == "" else int(end_s)
        except ValueError:
            return HTTPResponse(status=400, headers={"etag": cur_etag}, body=b"")
        if start < 0 or end < start or start >= total:
            return HTTPResponse(
                status=416,
                headers={"content-range": f"bytes */{total}", "etag": cur_etag},
                body=b"",
            )
        end_clamped = min(end, total - 1)
        chunk = bytes(self._data[start : end_clamped + 1])
        if len(chunk) > max_body_bytes:
            chunk = chunk[: max_body_bytes + 1]
        self.bytes_served += len(chunk)
        self.request_log.append(
            {"method": "GET", "status": 206, "start": start, "end": end_clamped, "etag": cur_etag}
        )
        return HTTPResponse(
            status=206,
            headers={
                "accept-ranges": "bytes",
                "etag": cur_etag,
                "content-length": str(len(chunk)),
                "content-range": f"bytes {start}-{end_clamped}/{total}",
                "content-type": "application/octet-stream",
            },
            body=chunk,
        )


def build_synthetic_web_law_stream(
    *,
    num_records: int = 4096,
    a: int = 17,
    c: int = 23,
    modulus: int = 251,
    x0: int = 7,
) -> bytes:
    """Generate a deterministic uint16 little-endian stream following an exact affine recurrence
    x_{t+1} = (a * x_t + c) mod modulus, simulating a remote addressable dataset/weight shard.
    """
    if num_records < 64:
        raise LT1WebGroundError("num_records must be >= 64")
    if modulus < 2 or modulus > 65535:
        raise LT1WebGroundError("modulus must be in [2, 65535]")
    vals: list[int] = []
    cur = x0 % modulus
    for _ in range(num_records):
        vals.append(cur)
        cur = (a * cur + c) % modulus
    return struct.pack(f"<{num_records}H", *vals)


def run_lt1_web_virtual_ground_pipeline(
    *,
    url: str = "https://weights.vl-ground.example/shards/layer0_lcg.bin",
    payload: bytes | None = None,
    observe_records: int = 48,
    training_records: int = 24,
    probe_coordinates: Sequence[int] = (64, 256, 1024, 4095),
    poison_peer_id: str | None = "peer-byzantine-3",
    byzantine_peer_ids: Sequence[str] | None = None,
    honest_peer_count: int = 3,
) -> dict[str, Any]:
    """Execute the full LT-1 pipeline:
    FileVisor (HTTP 206 + strong ETag) -> VL-64 Byte Ground -> E-CPU DataGround + StructuralMemory
    -> Dual-Audited Proof-Carrying KeyStateCapsule -> Peer Sheaf H^1 Verification
    -> Fail-Closed HTTP 412 ETag Drift Check.
    """
    _ensure_lt1_repos_on_path()

    from filevisor.contracts import ResourceBudget, RevisionPin, SourceChangedError
    from filevisor.http_range import RemoteHTTPSource
    from filevisor.integrations.ecpu import build_data_ground
    from filevisor.integrations.vl64 import build_ground
    from mailcpu.structural_memory import StructuralMemoryRegistry

    raw_stream = payload if payload is not None else build_synthetic_web_law_stream()
    if len(raw_stream) % 2 != 0:
        raise LT1WebGroundError("Payload byte length must be even (uint16 records).")
    total_records = len(raw_stream) // 2
    if observe_records < 16 or observe_records > total_records:
        raise LT1WebGroundError("observe_records must be in [16, total_records].")
    if training_records < 8 or training_records >= observe_records:
        raise LT1WebGroundError("training_records must be in [8, observe_records - 1].")

    transport = PinnedWebShardTransport(raw_stream)
    budget = ResourceBudget(
        max_bytes=65536,
        max_total_bytes=262144,
        max_requests=16,
    )
    def _deterministic_public_resolver(host: str, port: int, **kwargs: Any) -> list[Any]:
        import socket

        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", port))]

    parsed_url = urlparse(url)
    allowed_hosts = {parsed_url.hostname} if parsed_url.hostname else set()
    source = RemoteHTTPSource(
        url,
        allowed_hosts=allowed_hosts,
        budget=budget,
        transport=transport,
        resolver=_deterministic_public_resolver,
    )

    # 1. FileVisor: Describe + Sparse HTTP 206 Range Read pinned to strong ETag
    descriptor = source.describe()
    pin = RevisionPin(
        source_id=descriptor.source_id,
        revision_id=descriptor.revision_id,
        strength=descriptor.revision_strength,
        etag=descriptor.etag,
        size=descriptor.size,
    )
    observe_bytes = observe_records * 2
    observation = source.read_range(0, observe_bytes, pin=pin)
    if observation.response_status != 206:
        raise LT1WebGroundError(f"Expected HTTP 206 Partial Content, got {observation.response_status}")
    if descriptor.revision_strength != "strong":
        raise LT1WebGroundError(f"Expected strong ETag, got {descriptor.revision_strength!r}")

    # 2. VL-64: Lift FileVisor observation into VL-64 Byte Fabric Ground
    vl64_ground = build_ground(observation, descriptor, hint="uint16_le_stream")
    vl64_ground_digest = domain_digest(
        "vl.lt1.vl64-ground.v1",
        {
            "capture_sha256": str(getattr(vl64_ground, "capture_sha256", observation.content_digest)),
            "ground_type": type(vl64_ground).__name__,
            "observation_digest": observation.content_digest,
            "revision_id": str(descriptor.revision_id),
        },
    )

    # 3. E-CPU DataGround + StructuralMemory: Lift verified mathematical law from observed window
    ecpu_ground = build_data_ground(observation, descriptor)
    ecpu_ground_meta = ecpu_ground.to_dict()

    observed_values = list(struct.unpack(f"<{observe_records}H", observation.data))
    training = observed_values[:training_records]
    withheld = observed_values[training_records:]

    law_context = {
        "source_id": str(descriptor.source_id),
        "revision_id": str(descriptor.revision_id),
        "observation_sha256": str(observation.content_digest),
        "vl64_ground_digest": vl64_ground_digest,
    }
    def _strict_etag_ground_policy(prop: Any) -> bool:
        ctx = json.loads(prop.spec.context_json)
        return (
            prop.spec.law_verdict == "GROUND"
            and isinstance(ctx, dict)
            and ctx.get("revision_id") == str(descriptor.revision_id)
            and ctx.get("observation_sha256") == str(observation.content_digest)
        )

    registry = StructuralMemoryRegistry(admission_policy=_strict_etag_ground_policy)
    proposal = registry.propose_trace(
        "web.layer0_lcg",
        training,
        withheld,
        domain="integer-orbit",
        context=law_context,
    )
    admitted = registry.admit(proposal.proposal_id, expected_revision=0)

    # Verify O(log t) guarded navigation on unobserved remote coordinates WITHOUT downloading them!
    probe_results: list[dict[str, int | bool]] = []
    all_probes_exact = True
    for coord in probe_coordinates:
        if coord < 0 or coord >= total_records:
            raise LT1WebGroundError(f"Probe coordinate {coord} out of bounds [0, {total_records})")
        read_receipt = registry.read("web.layer0_lcg", coord, context=law_context)
        predicted_val = int(read_receipt.value)
        ground_truth_val = struct.unpack_from("<H", raw_stream, coord * 2)[0]
        matched = predicted_val == ground_truth_val
        if not matched:
            all_probes_exact = False
        probe_results.append(
            {
                "coordinate": int(coord),
                "predicted": predicted_val,
                "ground_truth": int(ground_truth_val),
                "exact_match": matched,
            }
        )

    if not all_probes_exact:
        raise LT1WebGroundError("Lifted structural law failed exact match on remote probe coordinates.")

    # 4. Build Proof-Carrying KeyStateCapsule (zero-float canonical + dual-audited)
    capsule_payload = {
        "schema": "vl.lt1.web-virtual-ground.capsule.v1",
        "source_id": str(descriptor.source_id),
        "revision_id": str(descriptor.revision_id),
        "revision_strength": str(descriptor.revision_strength),
        "total_remote_bytes": int(transport.total_bytes),
        "observed_bytes": int(transport.bytes_served),
        "observation_sha256": str(observation.content_digest),
        "vl64_ground_digest": vl64_ground_digest,
        "ecpu_ground_sha256": str(ecpu_ground_meta["ground_byte_sha256"]),
        "structural_memory_id": str(admitted.spec.memory_id),
        "structural_memory_revision": int(admitted.spec.revision),
        "law_family": str(admitted.spec.family),
        "law_verdict": str(admitted.spec.law_verdict),
        "certificate_digest": str(admitted.certificate.spec_digest),
        "probe_results": probe_results,
    }
    validate_canonical_metadata_v1(capsule_payload)
    capsule_digest = domain_digest("vl.lt1.capsule.v1", capsule_payload)

    capsule = KeyStateCapsule.from_gtns_envelope(
        capsule_id=f"lt1-web-ground-{admitted.spec.family!s}",
        triple_seal_digest=capsule_digest,
        codec_profile="lt1_filevisor_vl64_ecpu_v1",
        container_version="2.2",
        five_adic_bucket=int(transport.bytes_served) % 25,
        rho_ppm=1_000_000,
        k3_status="true",
        conflict_h1=False,
        seal_tag="istar8_2i_u64",
        state_digest=capsule_digest,
        resident_bytes=int(transport.bytes_served),
        intention_scope="lt1:web-virtual-ground-structural-memory",
    ).to_dict()
    dual_audit = _dual_audit_capsule(capsule)

    # 5. Peer Sharing & Cellular Sheaf H^1 Consensus Verification
    honest_claim = domain_digest(
        "vl.lt1.peer-claim.v1",
        {
            "etag": str(descriptor.revision_id),
            "law_family": str(admitted.spec.family),
            "certificate_digest": str(admitted.certificate.spec_digest),
            "probe_values": [int(p["predicted"]) for p in probe_results],
        },
    )
    if honest_peer_count < 1:
        raise LT1WebGroundError("honest_peer_count must be >= 1")
    peer_claims: dict[str, str] = {
        f"peer-honest-{i}": honest_claim for i in range(honest_peer_count)
    }
    byz_list: list[str]
    if byzantine_peer_ids is not None:
        byz_list = list(byzantine_peer_ids)
    elif poison_peer_id is not None:
        byz_list = [poison_peer_id]
    else:
        byz_list = []

    for byz_id in byz_list:
        peer_claims[byz_id] = domain_digest(
            "vl.lt1.peer-claim.v1",
            {
                "etag": str(descriptor.revision_id),
                "law_family": "forged_constant",
                "certificate_digest": "0" * 64,
                "probe_values": [0 for _ in probe_results],
            },
        )

    def _run_peer_sheaf(claims: dict[str, str]) -> dict[str, Any]:
        names = list(claims.keys())
        edges = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                disc = 0 if claims[names[i]] == claims[names[j]] else 1_000_000
                edges.append(SimpleNamespace(u=i, v=j, discrepancy_ppm=disc, gauge_diff_mod8=0))
        return diagnose_h1_obstruction(
            edges=edges,
            observer_names=names,
            sampled_tensors=[
                {
                    "name": "lt1_peer_law_claims",
                    "offset": 0,
                    "tensor_bytes": max(1, len(names)),
                    "raw_bytes": b"\x01" * max(1, len(names)),
                }
            ],
            etag=str(descriptor.revision_id),
        )

    sheaf_diag = _run_peer_sheaf(peer_claims)
    # Equivalence classes over peer claim digests: strict honest majority forms the
    # canonical sheaf section; minority dissenters are quarantined; ties fail closed.
    claim_classes: dict[str, list[str]] = {}
    for pid, claim_dig in peer_claims.items():
        claim_classes.setdefault(claim_dig, []).append(pid)
    majority_claim, majority_peers = max(claim_classes.items(), key=lambda kv: (len(kv[1]), kv[1]))
    if len(majority_peers) * 2 <= len(peer_claims):
        raise LT1WebGroundError("No strict honest majority available to resolve peer sheaf H^1 obstruction.")
    if majority_claim != honest_claim:
        raise LT1WebGroundError(
            "Peer majority claim disagrees with locally verified ETag-pinned StructuralMemory certificate (fail-closed)."
        )
    admitted_peers = sorted(majority_peers)
    quarantined_peers = sorted(p for p in peer_claims if p not in admitted_peers)
    honest_sub_diag = _run_peer_sheaf({p: peer_claims[p] for p in admitted_peers})

    # 6. Fail-Closed HTTP 412 Drift Check: mutate 1 byte on remote web server -> must refuse!
    transport.mutate_byte(len(raw_stream) - 1)
    etag_drift_refused = False
    etag_drift_error_type = ""
    try:
        source.read_range(observe_bytes, 32, pin=pin)
    except SourceChangedError as exc:
        etag_drift_refused = True
        etag_drift_error_type = type(exc).__name__

    if not etag_drift_refused:
        raise LT1WebGroundError("Expected FileVisor SourceChangedError (HTTP 412) after 1-byte remote mutation.")

    receipt = {
        "schema": "vl.lt1.web-virtual-ground.receipt.v1",
        "source_id": str(descriptor.source_id),
        "strong_etag_initial": str(descriptor.revision_id),
        "strong_etag_after_1b_mutation": transport.strong_etag,
        "total_remote_bytes": int(transport.total_bytes),
        "observed_bytes": int(transport.bytes_served),
        "virtualization_ratio_x": int(transport.total_bytes // max(1, transport.bytes_served)),
        "vl64_ground_digest": vl64_ground_digest,
        "ecpu_ground_sha256": str(ecpu_ground_meta["ground_byte_sha256"]),
        "law_family": str(admitted.spec.family),
        "law_verdict": str(admitted.spec.law_verdict),
        "structural_memory_revision": int(admitted.spec.revision),
        "certificate_digest": str(admitted.certificate.spec_digest),
        "all_unobserved_probes_exact": all_probes_exact,
        "probe_results": probe_results,
        "etag_drift_http_412_refused": etag_drift_refused,
        "etag_drift_error_type": etag_drift_error_type,
        "peer_sheaf_initial_h1": len(sheaf_diag["conflicting_edges"]) > 0,
        "quarantined_peers": quarantined_peers,
        "admitted_peers": admitted_peers,
        "peer_sheaf_post_quarantine_h1": len(honest_sub_diag["conflicting_edges"]) > 0,
        "capsule_digest": capsule_digest,
        "dual_audit": dual_audit,
    }
    validate_canonical_metadata_v1(receipt)
    return receipt
