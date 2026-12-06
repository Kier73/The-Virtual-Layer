r"""Lossless Bidirectional `VL1:` <-> `vl.key-state-capsule.v1` / Binary `VLKC` Codec (`adapters.gcpu_workspace.vl1_codec`).

Wire-compatible with G-CPU's `gcpu_vl_relay_v0.1.py` stateless compute capsule protocol:
$$\texttt{VL1:}\langle \mathrm{base64url}(\mathrm{zlib}_9(\mathrm{canon\_ascii\_json}(\mathcal{C})))\rangle$$
with SHA-256 canonical content digesting, RFC 8032 Ed25519 signatures (via `vl.canonical`),
bounded zlib decompression (zip-bomb defense), and lossless bidirectional conversion to/from
The Virtual Layer's `KeyStateCapsule` (`vl.key-state-capsule.v1`) and binary `VLKC` v1 wire format.

Emits and fail-closed verifies canonical `vl.gcpu-relay.v1` receipts.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import hashlib
import json
import re
import time
from typing import Any
import zlib

from vl.authority import AuthorityRefusedError
from vl.canonical import (
    MAX_SAFE_INTEGER,
    Ed25519Keypair,
    domain_digest,
    ed25519_sign,
    ed25519_verify,
    sha256_hex,
)
from vl.capsule import (
    CAPSULE_SCHEMA,
    KeyStateCapsule,
    decode_vlkc_binary,
    verify_cross_interpreter_parity,
)

SCHEMA_VL_RELAY_CAPSULE: str = "vl.relay-capsule/0.1"
CAPSULE_PREFIX: str = "VL1:"
GCPU_RELAY_RECEIPT_SCHEMA: str = "vl.gcpu-relay.v1"
VLKC_BRIDGE_TASK_KIND: str = "vlkc_key_state_bridge"
DEFAULT_MAX_DECOMPRESSED_BYTES: int = 1_048_576  # 1 MiB zip-bomb ceiling

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_HEX128_RE = re.compile(r"\A[0-9a-f]{128}\Z")
_VALID_DIRECTIONS: frozenset[str] = frozenset(
    {"vlkc_to_vl1", "vl1_to_vlkc", "vl1_step_roundtrip", "workspace_path_hop"}
)


class Vl1CodecError(ValueError):
    """Raised on malformed, tampered, oversized, or schema-invalid VL1:/VLKC bridge capsules."""


def canonical_ascii_json(obj: Any) -> str:
    """Exact G-CPU `gcpu_vl_relay_v0.1.py` canonical ASCII JSON serialization."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_canonical_ascii(obj: Any) -> str:
    """Exact G-CPU `gcpu_vl_relay_v0.1.py` SHA-256 over canonical ASCII JSON."""
    return hashlib.sha256(canonical_ascii_json(obj).encode("utf-8")).hexdigest()


def _req_hex64(val: Any, label: str) -> str:
    if type(val) is not str or _HEX64_RE.fullmatch(val) is None:
        raise AuthorityRefusedError(f"{label} must be a 64-char lowercase hex SHA-256 digest.")
    return val


def _req_safe_int(val: Any, label: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or abs(val) > MAX_SAFE_INTEGER:
        raise AuthorityRefusedError(f"{label} must be a canonical safe integer.")
    if lo is not None and val < lo:
        raise AuthorityRefusedError(f"{label} must be >= {lo}.")
    if hi is not None and val > hi:
        raise AuthorityRefusedError(f"{label} must be <= {hi}.")
    return val


# ============================================================================
# 1. Wire-Compatible G-CPU `VL1:` Encode / Decode / Sign / Verify
# ============================================================================


def encode_vl1_token(capsule_obj: Mapping[str, Any]) -> str:
    """Serialize a verified `vl.relay-capsule/0.1` dict into a `VL1:...` ASCII transport token."""
    if not isinstance(capsule_obj, Mapping):
        raise Vl1CodecError("capsule_obj must be a mapping.")
    if capsule_obj.get("schema") != SCHEMA_VL_RELAY_CAPSULE:
        raise Vl1CodecError(f"EBAD_CAPSULE_SCHEMA: expected {SCHEMA_VL_RELAY_CAPSULE!r}.")
    raw = canonical_ascii_json(dict(capsule_obj)).encode("utf-8")
    comp = zlib.compress(raw, level=9)
    b64 = base64.urlsafe_b64encode(comp).decode("ascii").rstrip("=")
    return CAPSULE_PREFIX + b64


def decode_vl1_token(
    token: str,
    *,
    max_decompressed_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES,
) -> dict[str, Any]:
    """Decode a `VL1:...` ASCII transport token with bounded zlib decompression (zip-bomb safe)."""
    if type(token) is not str:
        raise Vl1CodecError("VL1 token must be a string.")
    if isinstance(max_decompressed_bytes, bool) or not isinstance(max_decompressed_bytes, int) or max_decompressed_bytes < 64:
        raise Vl1CodecError("max_decompressed_bytes must be an integer >= 64.")
    s = token.strip()
    if not s.startswith(CAPSULE_PREFIX):
        raise Vl1CodecError("EBAD_CAPSULE_PREFIX: expected 'VL1:'")
    payload = s[len(CAPSULE_PREFIX) :]
    if not payload:
        raise Vl1CodecError("EBAD_CAPSULE_PAYLOAD: empty VL1 payload.")
    pad = "=" * ((4 - (len(payload) % 4)) % 4)
    try:
        comp = base64.urlsafe_b64decode(payload + pad)
    except Exception as exc:
        raise Vl1CodecError(f"EBAD_CAPSULE_BASE64: {exc}") from exc

    dobj = zlib.decompressobj()
    try:
        raw = dobj.decompress(comp, max_decompressed_bytes + 1)
        if len(raw) > max_decompressed_bytes or dobj.unconsumed_tail:
            raise Vl1CodecError(
                f"ECAPSULE_TOO_LARGE: decompressed payload exceeds {max_decompressed_bytes} bytes."
            )
        tail = dobj.flush(max_decompressed_bytes + 1 - len(raw))
        raw += tail
        if len(raw) > max_decompressed_bytes or not dobj.eof:
            raise Vl1CodecError(
                f"ECAPSULE_TOO_LARGE: decompressed payload exceeds {max_decompressed_bytes} bytes."
            )
    except Vl1CodecError:
        raise
    except zlib.error as exc:
        raise Vl1CodecError(f"EBAD_CAPSULE_ZLIB: {exc}") from exc

    try:
        obj = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise Vl1CodecError(f"EBAD_CAPSULE_JSON: {exc}") from exc
    if not isinstance(obj, dict) or obj.get("schema") != SCHEMA_VL_RELAY_CAPSULE:
        raise Vl1CodecError(f"EBAD_CAPSULE_SCHEMA: {obj.get('schema') if isinstance(obj, dict) else type(obj).__name__}")
    return obj


def sign_vl1_capsule(
    capsule_core: Mapping[str, Any],
    *,
    node_id: str,
    substrate: str,
    seed32_hex: str | None = None,
) -> dict[str, Any]:
    """Compute canonical `capsule_digest` and optionally attach RFC 8032 Ed25519 signature."""
    base = {k: v for k, v in capsule_core.items() if k not in ("capsule_digest", "signature")}
    base["schema"] = SCHEMA_VL_RELAY_CAPSULE
    digest = sha256_canonical_ascii(base)
    out = dict(base)
    out["capsule_digest"] = digest
    if seed32_hex is not None:
        seed_bytes = bytes.fromhex(seed32_hex)
        kp = Ed25519Keypair.from_seed(seed_bytes)
        sig_hex = ed25519_sign(kp.seed_hex, digest.encode("ascii"))
        out["signature"] = {
            "alg": "Ed25519",
            "node_id": node_id,
            "substrate": substrate,
            "pubkey_hex": kp.public_key_hex,
            "sig_hex": sig_hex,
        }
    return out


def verify_vl1_capsule(
    capsule: Mapping[str, Any],
    *,
    trusted_pubkeys: Mapping[str, str] | None = None,
    require_signed: bool = False,
) -> tuple[bool, str]:
    """Fail-closed verification of `vl.relay-capsule/0.1` SHA-256 digest and Ed25519 signature."""
    if not isinstance(capsule, Mapping) or capsule.get("schema") != SCHEMA_VL_RELAY_CAPSULE:
        return False, "EBAD_CAPSULE_SCHEMA"
    base = {k: v for k, v in capsule.items() if k not in ("capsule_digest", "signature")}
    try:
        recomputed = sha256_canonical_ascii(base)
    except Exception:
        return False, "EBAD_CAPSULE_CANONICAL"
    if recomputed != capsule.get("capsule_digest"):
        return False, "EBAD_CAPSULE_DIGEST"
    sig = capsule.get("signature")
    if require_signed or trusted_pubkeys is not None or sig is not None:
        if not isinstance(sig, Mapping) or sig.get("alg") != "Ed25519":
            return False, "EUNSIGNED_CAPSULE"
        nid = str(sig.get("node_id", ""))
        pub_hex = str(sig.get("pubkey_hex", "")).lower()
        sig_hex = str(sig.get("sig_hex", "")).lower()
        if _HEX64_RE.fullmatch(pub_hex) is None or _HEX128_RE.fullmatch(sig_hex) is None:
            return False, f"EMALFORMED_ED25519_HEX:{nid}"
        if trusted_pubkeys is not None:
            exp = trusted_pubkeys.get(nid)
            if not exp or exp.lower() != pub_hex:
                return False, f"EUNTRUSTED_NODE:{nid}"
        if not ed25519_verify(pub_hex, recomputed.encode("ascii"), sig_hex):
            return False, f"EBAD_ED25519_SIGNATURE:{nid}"
    return True, "OK"


# ============================================================================
# 2. Lossless Bidirectional `KeyStateCapsule` / Binary `VLKC` <-> `VL1:` Bridge
# ============================================================================


def key_state_capsule_to_vl1(
    capsule: KeyStateCapsule,
    *,
    node_id: str,
    substrate: str = "vl-core-python",
    seed32_hex: str | None = None,
    parent_vl1_digest: str | None = None,
    delta_steps: int = 0,
    capsule_type: str = "INTENT_CAPSULE",
    hop_trace: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], str]:
    """Wrap a `KeyStateCapsule` (and binary `VLKC` if jumpable) into a signed G-CPU `VL1:` capsule."""
    if not isinstance(capsule, KeyStateCapsule):
        raise Vl1CodecError("capsule must be a KeyStateCapsule instance.")
    if capsule_type not in ("INTENT_CAPSULE", "RECEIPT_CAPSULE"):
        raise Vl1CodecError(f"Unsupported VL1 capsule_type {capsule_type!r}.")
    if isinstance(delta_steps, bool) or not isinstance(delta_steps, int):
        raise Vl1CodecError("delta_steps must be an integer.")

    vlkc_hex: str | None = None
    vlkc_wire_sha256: str | None = None
    if capsule.is_binary_jumpable:
        raw_vlkc = capsule.to_vlkc_binary()
        vlkc_hex = raw_vlkc.hex()
        vlkc_wire_sha256 = sha256_hex(raw_vlkc)

    payload: dict[str, Any] = {
        "delta_steps": delta_steps,
        "key_state_capsule": capsule.to_dict(),
        "vlkc_binary_hex": vlkc_hex,
        "vlkc_wire_sha256": vlkc_wire_sha256,
    }
    hops = (
        [dict(h) for h in hop_trace]
        if hop_trace is not None
        else [
            {
                "action": "EMIT_VLKC_BRIDGE" if capsule_type == "INTENT_CAPSULE" else "EMIT_VLKC_RECEIPT",
                "hop": 0,
                "node_id": node_id,
                "substrate": substrate,
            }
        ]
    )
    core: dict[str, Any] = {
        "capsule_type": capsule_type,
        "hop_trace": hops,
        "parent_capsule_digest": parent_vl1_digest,
        "payload": payload,
        "task_kind": VLKC_BRIDGE_TASK_KIND,
    }
    signed = sign_vl1_capsule(core, node_id=node_id, substrate=substrate, seed32_hex=seed32_hex)
    return signed, encode_vl1_token(signed)


def vl1_to_key_state_capsule(
    token_or_obj: str | Mapping[str, Any],
    *,
    trusted_pubkeys: Mapping[str, str] | None = None,
    require_signed: bool = False,
    max_decompressed_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES,
) -> tuple[KeyStateCapsule, dict[str, Any]]:
    """Fail-closed decode, verify, and reconstruct a `KeyStateCapsule` from a `VL1:` token or dict."""
    cap_obj = (
        decode_vl1_token(token_or_obj, max_decompressed_bytes=max_decompressed_bytes)
        if isinstance(token_or_obj, str)
        else dict(token_or_obj)
    )
    ok, reason = verify_vl1_capsule(
        cap_obj,
        trusted_pubkeys=trusted_pubkeys,
        require_signed=require_signed,
    )
    if not ok:
        raise AuthorityRefusedError(f"ECAPSULE_REFUSED: {reason}")
    if cap_obj.get("task_kind") != VLKC_BRIDGE_TASK_KIND:
        raise AuthorityRefusedError(f"EUNEXPECTED_TASK_KIND: {cap_obj.get('task_kind')!r}")

    payload = cap_obj.get("payload")
    if not isinstance(payload, Mapping) or "key_state_capsule" not in payload:
        raise AuthorityRefusedError("EMISSING_KEY_STATE_CAPSULE_PAYLOAD")

    ksc_dict = payload["key_state_capsule"]
    if not isinstance(ksc_dict, Mapping) or ksc_dict.get("schema") != CAPSULE_SCHEMA:
        raise AuthorityRefusedError("EBAD_KEY_STATE_CAPSULE_SCHEMA")

    capsule = KeyStateCapsule.from_dict(ksc_dict)
    vlkc_hex = payload.get("vlkc_binary_hex")
    vlkc_sha = payload.get("vlkc_wire_sha256")
    if capsule.is_binary_jumpable:
        expected_raw = capsule.to_vlkc_binary()
        expected_sha = sha256_hex(expected_raw)
        if vlkc_hex is not None:
            if type(vlkc_hex) is not str:
                raise AuthorityRefusedError("EMALFORMED_VLKC_HEX")
            try:
                provided_raw = bytes.fromhex(vlkc_hex)
            except ValueError as exc:
                raise AuthorityRefusedError("EBAD_VLKC_HEX") from exc
            if provided_raw != expected_raw:
                raise AuthorityRefusedError("EVLKC_JSON_BINARY_MISMATCH")
            decode_vlkc_binary(provided_raw)
        if vlkc_sha is not None and vlkc_sha != expected_sha:
            raise AuthorityRefusedError("EVLKC_WIRE_SHA256_MISMATCH")
    else:
        if vlkc_hex is not None or vlkc_sha is not None:
            raise AuthorityRefusedError("EUNEXPECTED_VLKC_ON_NON_JUMPABLE_SUBSTRATE")

    return capsule, cap_obj


# ============================================================================
# 3. Canonical `vl.gcpu-relay.v1` Receipt Construction & Fail-Closed Verifier
# ============================================================================


def build_gcpu_relay_receipt(
    *,
    relay_id: str,
    direction: str,
    input_vl1_digest: str,
    output_vl1_digest: str,
    input_vlkc_digest: str,
    output_vlkc_digest: str,
    vlkc_wire_sha256: str | None,
    delta_steps: int,
    interpreter_used: str,
    signed_verified: bool,
    hop_count: int,
    workspace_anchors: Sequence[Mapping[str, Any]] = (),
    max_local_bytes: int = 65_536,
    peak_resident_bytes: int = 0,
) -> dict[str, Any]:
    """Construct a deterministic, content-addressed `vl.gcpu-relay.v1` receipt."""
    if not isinstance(relay_id, str) or not relay_id.strip():
        raise AuthorityRefusedError("relay_id must be a non-empty string.")
    if direction not in _VALID_DIRECTIONS:
        raise AuthorityRefusedError(f"Unsupported relay direction {direction!r}.")
    _req_hex64(input_vl1_digest, "input_vl1_digest")
    _req_hex64(output_vl1_digest, "output_vl1_digest")
    _req_hex64(input_vlkc_digest, "input_vlkc_digest")
    _req_hex64(output_vlkc_digest, "output_vlkc_digest")
    if vlkc_wire_sha256 is not None:
        _req_hex64(vlkc_wire_sha256, "vlkc_wire_sha256")
    _req_safe_int(delta_steps, "delta_steps")
    _req_safe_int(hop_count, "hop_count", lo=1)
    mx = _req_safe_int(max_local_bytes, "max_local_bytes", lo=1)
    pk = _req_safe_int(peak_resident_bytes, "peak_resident_bytes", lo=0, hi=mx)
    if type(signed_verified) is not bool:
        raise AuthorityRefusedError("signed_verified must be a boolean.")
    if type(interpreter_used) is not str or not interpreter_used.strip():
        raise AuthorityRefusedError("interpreter_used must be a non-empty string.")

    norm_anchors: list[dict[str, Any]] = []
    for a in workspace_anchors:
        norm_anchors.append(
            {
                "length": _req_safe_int(a["length"], "anchor.length", lo=0),
                "locator": str(a["locator"]),
                "offset": _req_safe_int(a["offset"], "anchor.offset", lo=0),
                "sha256": _req_hex64(a["sha256"], "anchor.sha256"),
                "space_id": str(a["space_id"]),
            }
        )

    body: dict[str, Any] = {
        "delta_steps": delta_steps,
        "direction": direction,
        "hop_count": hop_count,
        "input_vl1_digest": input_vl1_digest,
        "input_vlkc_digest": input_vlkc_digest,
        "interpreter_used": interpreter_used,
        "max_local_bytes": mx,
        "output_vl1_digest": output_vl1_digest,
        "output_vlkc_digest": output_vlkc_digest,
        "peak_resident_bytes": pk,
        "relay_id": relay_id,
        "schema": GCPU_RELAY_RECEIPT_SCHEMA,
        "signed_verified": signed_verified,
        "vlkc_wire_sha256": vlkc_wire_sha256,
        "workspace_anchors": norm_anchors,
    }
    return {
        **body,
        "receipt_digest": domain_digest(GCPU_RELAY_RECEIPT_SCHEMA, body),
    }


def verify_gcpu_relay_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed receiver verification of a `vl.gcpu-relay.v1` receipt."""
    expected_keys = {
        "delta_steps",
        "direction",
        "hop_count",
        "input_vl1_digest",
        "input_vlkc_digest",
        "interpreter_used",
        "max_local_bytes",
        "output_vl1_digest",
        "output_vlkc_digest",
        "peak_resident_bytes",
        "receipt_digest",
        "relay_id",
        "schema",
        "signed_verified",
        "vlkc_wire_sha256",
        "workspace_anchors",
    }
    if not isinstance(receipt, Mapping) or set(receipt.keys()) != expected_keys:
        raise AuthorityRefusedError("Malformed vl.gcpu-relay.v1 top-level keys.")
    if receipt["schema"] != GCPU_RELAY_RECEIPT_SCHEMA:
        raise AuthorityRefusedError(f"Invalid relay receipt schema {receipt['schema']!r}.")
    if type(receipt["relay_id"]) is not str or not receipt["relay_id"].strip():
        raise AuthorityRefusedError("relay_id must be a non-empty string.")
    if receipt["direction"] not in _VALID_DIRECTIONS:
        raise AuthorityRefusedError(f"Invalid direction {receipt['direction']!r}.")
    _req_hex64(receipt["input_vl1_digest"], "input_vl1_digest")
    _req_hex64(receipt["output_vl1_digest"], "output_vl1_digest")
    _req_hex64(receipt["input_vlkc_digest"], "input_vlkc_digest")
    _req_hex64(receipt["output_vlkc_digest"], "output_vlkc_digest")
    if receipt["vlkc_wire_sha256"] is not None:
        _req_hex64(receipt["vlkc_wire_sha256"], "vlkc_wire_sha256")
    _req_safe_int(receipt["delta_steps"], "delta_steps")
    hop_count = _req_safe_int(receipt["hop_count"], "hop_count", lo=1)
    mx = _req_safe_int(receipt["max_local_bytes"], "max_local_bytes", lo=1)
    pk = _req_safe_int(receipt["peak_resident_bytes"], "peak_resident_bytes", lo=0, hi=mx)
    if type(receipt["signed_verified"]) is not bool:
        raise AuthorityRefusedError("signed_verified must be a boolean.")
    if type(receipt["interpreter_used"]) is not str or not receipt["interpreter_used"].strip():
        raise AuthorityRefusedError("interpreter_used must be a non-empty string.")

    anchors = receipt["workspace_anchors"]
    if not isinstance(anchors, list):
        raise AuthorityRefusedError("workspace_anchors must be a list.")
    anchor_keys = {"length", "locator", "offset", "sha256", "space_id"}
    for idx, a in enumerate(anchors):
        if not isinstance(a, Mapping) or set(a.keys()) != anchor_keys:
            raise AuthorityRefusedError(f"workspace_anchors[{idx}] malformed.")
        if type(a["space_id"]) is not str or not a["space_id"].strip():
            raise AuthorityRefusedError(f"workspace_anchors[{idx}].space_id invalid.")
        if type(a["locator"]) is not str or not a["locator"].strip():
            raise AuthorityRefusedError(f"workspace_anchors[{idx}].locator invalid.")
        _req_safe_int(a["offset"], f"workspace_anchors[{idx}].offset", lo=0)
        _req_safe_int(a["length"], f"workspace_anchors[{idx}].length", lo=0)
        _req_hex64(a["sha256"], f"workspace_anchors[{idx}].sha256")

    decl_dg = _req_hex64(receipt["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    exp_dg = domain_digest(GCPU_RELAY_RECEIPT_SCHEMA, body)
    if decl_dg != exp_dg:
        raise AuthorityRefusedError("vl.gcpu-relay.v1 receipt_digest mismatch!")

    return {
        "anchors_verified": len(anchors),
        "bounded_ram_ok": pk <= mx,
        "hop_count": hop_count,
        "receipt_digest": exp_dg,
        "signed_verified": bool(receipt["signed_verified"]),
        "status": "PASS",
    }


def step_vl1_capsule(
    token: str,
    *,
    worker_node_id: str,
    delta_steps: int | None = None,
    worker_substrate: str = "vl-core-hybrid",
    interpreter: str = "auto",
    worker_seed32_hex: str | None = None,
    trusted_sender_pubkeys: Mapping[str, str] | None = None,
    verify_parity: bool = False,
    include_wasm_parity: bool = False,
    relay_id: str = "gcpu.relay.step",
) -> dict[str, Any]:
    """Decode a `VL1:` intent token -> `KeyStateCapsule`, step via `vl-core`/Python/WASM,
    re-encode as a causally chained `VL1:` receipt token, and emit a verified `vl.gcpu-relay.v1` receipt."""
    t0 = time.perf_counter()
    in_ksc, in_vl1 = vl1_to_key_state_capsule(
        token,
        trusted_pubkeys=trusted_sender_pubkeys,
        require_signed=(trusted_sender_pubkeys is not None),
    )
    steps = int(in_vl1["payload"].get("delta_steps", 0)) if delta_steps is None else int(delta_steps)
    next_ksc, nav_report = in_ksc.navigate(steps, interpreter=interpreter)
    parity_report: dict[str, Any] | None = None
    if verify_parity:
        parity_report = verify_cross_interpreter_parity(
            in_ksc,
            steps,
            include_wasm=include_wasm_parity,
        )

    hops = list(in_vl1.get("hop_trace", []))
    hops.append(
        {
            "action": f"STEP_VLKC:{nav_report['interpreter_used']}",
            "delta_steps": steps,
            "hop": len(hops),
            "node_id": worker_node_id,
            "substrate": worker_substrate,
        }
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    out_vl1, out_tok = key_state_capsule_to_vl1(
        next_ksc,
        node_id=worker_node_id,
        substrate=worker_substrate,
        seed32_hex=worker_seed32_hex,
        parent_vl1_digest=in_vl1["capsule_digest"],
        delta_steps=steps,
        capsule_type="RECEIPT_CAPSULE",
        hop_trace=hops,
    )
    receipt = build_gcpu_relay_receipt(
        relay_id=relay_id,
        direction="vl1_step_roundtrip",
        input_vl1_digest=in_vl1["capsule_digest"],
        output_vl1_digest=out_vl1["capsule_digest"],
        input_vlkc_digest=in_ksc.capsule_digest,
        output_vlkc_digest=next_ksc.capsule_digest,
        vlkc_wire_sha256=nav_report["wire_sha256"],
        delta_steps=steps,
        interpreter_used=nav_report["interpreter_used"],
        signed_verified=bool(in_vl1.get("signature") is not None and out_vl1.get("signature") is not None),
        hop_count=len(hops),
        workspace_anchors=[
            {
                "length": a.length,
                "locator": f"anchor://{a.space_id}",
                "offset": a.offset,
                "sha256": a.sha256,
                "space_id": a.space_id,
            }
            for a in next_ksc.external_anchors
        ],
        max_local_bytes=next_ksc.local_memory_budget.max_local_bytes,
        peak_resident_bytes=next_ksc.local_memory_budget.resident_bytes,
    )
    ver = verify_gcpu_relay_receipt(receipt)
    return {
        "elapsed_ms": elapsed_ms,
        "input_vl1": in_vl1,
        "navigation": nav_report,
        "next_capsule": next_ksc,
        "output_vl1": out_vl1,
        "output_vl1_token": out_tok,
        "parity": parity_report,
        "receipt": receipt,
        "verification": ver,
    }
