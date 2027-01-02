r"""Zero-Import Standalone Python Auditor for **The Virtual Layer** (`verifiers/audit.py`).

CRITICAL ARCHITECTURAL INVARIANT:
This file MUST NEVER import `vl` or load `vl_core`. It uses ONLY Python standard library modules
(`fractions`, `hashlib`, `hmac`, `json`, `math`, `re`, `struct`, `sys`) to independently verify:
  1. `canonical-metadata-v1` (all 30 conformance rules: safe ints, ASCII keys, single LF, no floats/-0/BOM).
  2. `temporal-coordinate-v2` (arbitrary ints, 16-hex IEEE-754 binary64, chemical tau, unit chronon phase).
  3. RFC 8032 Ed25519 signatures, $2q > N$ Quorum Certificates, and Genesis-bound Continuity Chains.
  4. E-Graph algebraic rewrite proof chains (`vl.rewrite-proof.v1`).
  5. Cellular Sheaf $H^1$ global sections & $O(N_1)$ Fredholm dual 1-cocycle witnesses (`vl.sheaf-bundle.v1`).
  6. `SNC-001` / `COE-002` whole-line exact rational ReLU hinge capsules (`vl.snc-capsule.v1`).
  7. `NCR-007` non-linear Boolean ANF Koopman pullback closure packets (`vl.koopman-bundle.v1`) & `PFG-001` (`vl.pfg001-flow.v1`).
  8. Wedge B `vl.vi-consensus.v1`, `vl.precision-enclosure.v1`, and `TCN-002` `vl.symplectic-ray.v1`.
  9. Stage 5/6 `vl.lift-receipt.v1` and `vl.model-state-snapshot.v2` through Stage 17 `vl.internet-vi.v1` (24 total bundle schemas).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import struct
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

GENESIS_DIGEST: str = "0" * 64
MAX_SAFE_INTEGER: int = (1 << 53) - 1
_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z")
_UINT_DEC_RE = re.compile(r"\A(?:0|[1-9][0-9]{0,999})\Z")
_RAT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)(?:/[1-9][0-9]*)?\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{16}\Z")
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_LIFT_TIERS: dict[int, str] = {
    0: "TIER0_CAS_RESULT_PIN",
    1: "TIER1_FIBER_QUOTIENT",
    2: "TIER2_HANKEL_REALIZATION",
    3: "TIER3_SUBSPACE_OPERATOR",
    4: "TIER4_TEACHER_FALLBACK",
}
_STATE_KINDS: frozenset[str] = frozenset(
    {"recurrent", "kv-cache", "attention-cache", "convolution", "hidden-intermediate", "custom"}
)
_STATE_DTYPE_BITS: dict[str, int] = {
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "F4": 4,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "I64": 64,
    "U64": 64,
    "F64": 64,
}
_STATE_PAGE_BYTES: int = 4096


class AuditError(ValueError):
    """Raised when an artifact, signature, proof step, sheaf witness, or capsule fails standalone audit."""


# ============================================================================
# 1. Zero-Import RFC 8032 Ed25519 Verifier
# ============================================================================

_ED_P: int = (1 << 255) - 19
_ED_L: int = (1 << 252) + 27742317777372353535851937790883648493
_ED_D: int = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_2D: int = (2 * _ED_D) % _ED_P
_ED_SQRT_M1: int = pow(2, (_ED_P - 1) // 4, _ED_P)


def _ed_recover_x(y: int, sign: int) -> int:
    if y < 0 or y >= _ED_P:
        raise AuditError("Ed25519 y out of range.")
    y2 = (y * y) % _ED_P
    u = (y2 - 1) % _ED_P
    v = (_ED_D * y2 + 1) % _ED_P
    v3 = (v * v * v) % _ED_P
    v7 = (v3 * v3 * v) % _ED_P
    x = (u * v3 * pow((u * v7) % _ED_P, (_ED_P - 5) // 8, _ED_P)) % _ED_P
    vx2 = (v * x * x) % _ED_P
    if vx2 == u:
        pass
    elif vx2 == (_ED_P - u) % _ED_P:
        x = (x * _ED_SQRT_M1) % _ED_P
    else:
        raise AuditError("Point not on Ed25519 curve.")
    if x == 0 and sign == 1:
        raise AuditError("Negative zero x on Ed25519.")
    if (x & 1) != sign:
        x = _ED_P - x
    return x


_ED_BY: int = (4 * pow(5, _ED_P - 2, _ED_P)) % _ED_P
_ED_BX: int = _ed_recover_x(_ED_BY, 0)
_ED_BASE: tuple[int, int, int, int] = (_ED_BX, _ED_BY, 1, (_ED_BX * _ED_BY) % _ED_P)


def _ed_add(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _ED_P
    b = ((y1 + x1) * (y2 + x2)) % _ED_P
    c = (t1 * _ED_2D * t2) % _ED_P
    d = (z1 * 2 * z2) % _ED_P
    e = (b - a) % _ED_P
    f = (d - c) % _ED_P
    g = (d + c) % _ED_P
    h = (b + a) % _ED_P
    return ((e * f) % _ED_P, (g * h) % _ED_P, (f * g) % _ED_P, (e * h) % _ED_P)


def _ed_mul(scalar: int, pt: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    res = (0, 1, 1, 0)
    cur = pt
    k = scalar
    while k > 0:
        if k & 1:
            res = _ed_add(res, cur)
        cur = _ed_add(cur, cur)
        k >>= 1
    return res


def _ed_decode_strict(raw: bytes) -> tuple[int, int, int, int]:
    if len(raw) != 32:
        raise AuditError("Ed25519 point must be 32 bytes.")
    val = int.from_bytes(raw, "little")
    sign = (val >> 255) & 1
    y = val & ((1 << 255) - 1)
    x = _ed_recover_x(y, sign)
    if (y | ((x & 1) << 255)).to_bytes(32, "little") != raw:
        raise AuditError("Non-canonical Ed25519 point.")
    return (x, y, 1, (x * y) % _ED_P)


def verify_ed25519(public_key_hex: str, message: bytes, signature_hex: str) -> bool:
    try:
        if len(public_key_hex) != 64 or len(signature_hex) != 128:
            return False
        if any(c not in "0123456789abcdef" for c in public_key_hex + signature_hex):
            return False
        pub_b = bytes.fromhex(public_key_hex)
        sig_b = bytes.fromhex(signature_hex)
        r_enc = sig_b[:32]
        s_int = int.from_bytes(sig_b[32:], "little")
        if s_int >= _ED_L:
            return False
        a_pt = _ed_decode_strict(pub_b)
        r_pt = _ed_decode_strict(r_enc)
        k = int.from_bytes(hashlib.sha512(r_enc + pub_b + message).digest(), "little") % _ED_L
        lhs = _ed_mul(8 * s_int, _ED_BASE)
        rhs = _ed_add(_ed_mul(8, r_pt), _ed_mul(8 * k, a_pt))
        return ((lhs[0] * rhs[2] - rhs[0] * lhs[2]) % _ED_P == 0) and (
            (lhs[1] * rhs[2] - rhs[1] * lhs[2]) % _ED_P == 0
        )
    except (AuditError, TypeError, ValueError):
        return False


# ============================================================================
# 2. Canonical JSON, `canonical-metadata-v1` & `temporal-coordinate-v2`
# ============================================================================

def _clean(val: Any, depth: int = 0) -> Any:
    if depth > 32:
        raise AuditError("JSON depth > 32.")
    if val is None or type(val) is bool or type(val) is int:
        return val
    if type(val) is float:
        if not math.isfinite(val):
            raise AuditError("Non-finite float.")
        return 0.0 if val == 0.0 else val
    if type(val) is str:
        try:
            val.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise AuditError("Lone UTF-16 surrogate.") from exc
        return val
    if isinstance(val, (list, tuple)):
        return [_clean(x, depth + 1) for x in val]
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        for k, v in val.items():
            if type(k) is not str:
                raise AuditError("Non-string key.")
            try:
                k.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise AuditError("Lone UTF-16 surrogate in key.") from exc
            out[k] = _clean(v, depth + 1)
        return out
    raise AuditError(f"Unsupported type {type(val).__name__}.")


def canonical_bytes(val: Any) -> bytes:
    return json.dumps(
        _clean(val),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8", errors="strict")


def domain_digest(domain: str, payload: Any) -> str:
    if not domain or "\x00" in domain:
        raise AuditError("Invalid domain tag.")
    h = hashlib.sha256()
    h.update(domain.encode("utf-8"))
    h.update(b"\x00")
    h.update(canonical_bytes(payload))
    return h.hexdigest()


def parse_strict_json(raw: bytes | str) -> Any:
    if isinstance(raw, (bytes, bytearray)):
        if raw.startswith(b"\xef\xbb\xbf"):
            raise AuditError("UTF-8 BOM rejected.")
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise AuditError("Invalid UTF-8.") from exc
    elif type(raw) is str:
        if raw.startswith("\ufeff"):
            raise AuditError("UTF-8 BOM rejected.")
        text = raw
    else:
        raise AuditError("Expected bytes or str.")

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, v in pairs:
            if k in d:
                raise AuditError(f"Duplicate key {k!r}.")
            d[k] = v
        return d

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_dups,
            parse_constant=lambda c: (_ for _ in ()).throw(AuditError(f"Constant {c!r} forbidden.")),
        )
    except AuditError:
        raise
    except Exception as exc:
        raise AuditError(f"JSON decode failed: {exc}") from exc
    return _clean(parsed)


def audit_canonical_metadata_v1(raw: bytes) -> tuple[dict[str, Any], str]:
    """Audit raw bytes against `canonical-metadata-v1`, returning `(decoded_dict, sha256_hex)`."""
    if type(raw) is not bytes:
        raise AuditError("Expected bytes.")
    if raw.startswith(b"\xef\xbb\xbf"):
        raise AuditError("BOM forbidden.")
    if not raw.endswith(b"\n") or raw.endswith((b"\n\n", b"\r\n")):
        raise AuditError("Must end in single LF.")
    doc = parse_strict_json(raw[:-1])
    if type(doc) is not dict:
        raise AuditError("Root must be JSON object.")

    def _check_v1(v: Any) -> None:
        if v is None or type(v) is bool or type(v) is str:
            return
        if type(v) is int:
            if abs(v) > MAX_SAFE_INTEGER:
                raise AuditError("Unsafe integer.")
            return
        if type(v) is float:
            raise AuditError("Float forbidden in canonical-metadata-v1.")
        if type(v) is list:
            for item in v:
                _check_v1(item)
            return
        if type(v) is dict:
            for k, m in v.items():
                if not k.isascii():
                    raise AuditError("Non-ASCII key forbidden.")
                _check_v1(m)
            return
        raise AuditError("Unsupported v1 value.")

    _check_v1(doc)
    expected = canonical_bytes(doc) + b"\n"
    if expected != raw:
        raise AuditError("Non-canonical byte encoding.")
    return doc, hashlib.sha256(raw[:-1]).hexdigest()


def audit_temporal_int(token: str) -> int:
    if type(token) is not str or _INT_RE.fullmatch(token) is None:
        raise AuditError(f"Invalid temporal integer {token!r}.")
    return int(token, 10)


def audit_temporal_binary64(be_hex: str) -> float:
    if type(be_hex) is not str or _HEX64_RE.fullmatch(be_hex) is None:
        raise AuditError(f"Invalid binary64 hex {be_hex!r}.")
    val = struct.unpack(">d", bytes.fromhex(be_hex))[0]
    if not math.isfinite(val):
        raise AuditError("Non-finite binary64.")
    return val


# ============================================================================
# 3. Quorum Certificates & Genesis-Bound Continuity Chains
# ============================================================================

def audit_quorum_certificate(
    cert: Mapping[str, Any],
    *,
    member_ids: Sequence[str] | None = None,
    member_public_keys: Mapping[str, str] | None = None,
    member_secrets: Mapping[str, bytes] | None = None,
) -> dict[str, Any]:
    mem = cert["membership"]
    prop = cert["proposal"]
    raw_members = list(member_ids) if member_ids is not None else list(mem["member_ids"])
    members_sorted = sorted({str(m) for m in raw_members})
    if not members_sorted or len(members_sorted) != len(raw_members):
        raise AuditError("Invalid or duplicate quorum member_ids.")
    q_min = (len(members_sorted) // 2) + 1
    scheme = str(mem.get("signature_scheme", "ed25519-rfc8032"))

    if scheme == "ed25519-rfc8032":
        raw_pks = mem.get("member_public_keys")
        if not isinstance(raw_pks, Mapping) or sorted(str(k) for k in raw_pks) != members_sorted:
            raise AuditError("Missing complete member_public_keys.")
        pks = {k: str(raw_pks[k]) for k in members_sorted}
        if member_public_keys is not None and {str(k): str(v) for k, v in member_public_keys.items()} != pks:
            raise AuditError("Pinned Ed25519 public keys mismatch.")
        exp_mem_dg = domain_digest(
            "vl.quorum-membership.v1",
            {
                "lineage_id": str(prop["lineage_id"]),
                "member_ids": members_sorted,
                "member_public_keys": pks,
                "signature_scheme": "ed25519-rfc8032",
            },
        )
    elif scheme == "hmac-sha256":
        pks = {}
        if member_public_keys is not None:
            raise AuditError("Expected ed25519-rfc8032, got hmac-sha256.")
        exp_mem_dg = domain_digest(
            "vl.quorum-membership.v1",
            {
                "lineage_id": str(prop["lineage_id"]),
                "member_ids": members_sorted,
                "signature_scheme": "hmac-sha256",
            },
        )
    else:
        raise AuditError(f"Unsupported signature_scheme {scheme!r}.")

    if mem.get("membership_digest") != exp_mem_dg or prop.get("membership_digest") != exp_mem_dg:
        raise AuditError("membership_digest mismatch.")
    if int(mem.get("quorum_size", -1)) != q_min:
        raise AuditError("Invalid quorum_size.")

    prop_body = {
        "lineage_id": str(prop["lineage_id"]),
        "membership_digest": exp_mem_dg,
        "operation_id": str(prop["operation_id"]),
        "predecessor_manifest_digest": str(prop["predecessor_manifest_digest"]),
        "proposer_id": str(prop["proposer_id"]),
        "schema": "vl.quorum-proposal.v1",
        "slot": int(prop["slot"]),
        "state_manifest_digest": str(prop["state_manifest_digest"]),
        "term": int(prop["term"]),
    }
    prop_dg = domain_digest("vl.quorum-proposal.v1", prop_body)
    if prop.get("proposal_digest") != prop_dg:
        raise AuditError("proposal_digest mismatch.")

    votes = list(cert["votes"])
    if len(votes) < q_min:
        raise AuditError(f"Insufficient votes ({len(votes)} < {q_min}).")
    seen: set[str] = set()
    norm_votes: list[dict[str, Any]] = []
    for v in votes:
        vid = str(v["voter_id"])
        if vid not in members_sorted or vid in seen:
            raise AuditError(f"Invalid or duplicate voter {vid!r}.")
        seen.add(vid)
        if (
            v.get("proposal_digest") != prop_dg
            or str(v.get("lineage_id")) != prop_body["lineage_id"]
            or int(v.get("slot", -1)) != prop_body["slot"]
            or int(v.get("term", -1)) != prop_body["term"]
        ):
            raise AuditError("Vote coordinate mismatch.")
        vote_msg = canonical_bytes(
            {
                "domain": "vl.quorum-vote.v1",
                "lineage_id": prop_body["lineage_id"],
                "proposal_digest": prop_dg,
                "slot": prop_body["slot"],
                "term": prop_body["term"],
                "voter_id": vid,
            }
        )
        if scheme == "ed25519-rfc8032":
            sig_hex = str(v.get("signature", ""))
            if not verify_ed25519(pks[vid], vote_msg, sig_hex):
                raise AuditError(f"Ed25519 signature invalid for voter {vid!r}.")
        else:
            if member_secrets is None or vid not in member_secrets:
                raise AuditError(f"Missing HMAC secret for voter {vid!r}.")
            exp_mac = hmac.new(member_secrets[vid], vote_msg, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(str(v.get("signature", "")), exp_mac):
                raise AuditError(f"HMAC signature invalid for voter {vid!r}.")
        norm_votes.append(
            {
                "lineage_id": prop_body["lineage_id"],
                "proposal_digest": prop_dg,
                "signature": str(v["signature"]),
                "signature_scheme": scheme,
                "slot": prop_body["slot"],
                "term": prop_body["term"],
                "voter_id": vid,
            }
        )
    norm_votes.sort(key=lambda item: item["voter_id"])
    exp_cert_dg = domain_digest(
        "vl.quorum-certificate.v1",
        {
            "proposal_digest": prop_dg,
            "quorum_size": q_min,
            "schema": "vl.quorum-certificate.v1",
            "votes": norm_votes,
        },
    )
    if cert.get("certificate_digest") != exp_cert_dg:
        raise AuditError("certificate_digest mismatch.")
    return {"certificate_digest": exp_cert_dg, "proposal_digest": prop_dg, "votes_verified": len(norm_votes)}


def audit_continuity_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify a genesis-bound 7-invariant continuity chain (`vl.continuity-bundle.v1`)."""
    if bundle.get("schema") != "vl.continuity-bundle.v1":
        raise AuditError("Invalid continuity bundle schema.")
    pipeline_id = str(bundle["pipeline_id"])
    initial_input = bundle["initial_input"]
    receipts = list(bundle["receipts"])
    if not receipts:
        raise AuditError("Empty continuity receipt list.")
    member_ids = list(bundle["quorum_member_ids"])
    pks = bundle.get("quorum_member_public_keys")

    prev_ground_fp = domain_digest(
        "vl.pipeline-genesis.v1",
        {"initial_input": initial_input, "pipeline_id": pipeline_id},
    )
    prev_cont_dg = GENESIS_DIGEST
    prev_manifest_dg = GENESIS_DIGEST
    expected_stages = bundle.get("expected_stages")

    if expected_stages is not None and len(receipts) != len(expected_stages):
        raise AuditError(f"Continuity receipt count {len(receipts)} != expected_stages {len(expected_stages)}.")

    for idx, rcpt in enumerate(receipts):
        if rcpt.get("pipeline_id") != pipeline_id or int(rcpt.get("stage_index", -1)) != idx:
            raise AuditError(f"Stage {idx} identity/index mismatch.")
        if rcpt.get("prev_continuity_digest") != prev_cont_dg:
            raise AuditError(f"Stage {idx} broken prev_continuity_digest chain.")
        if rcpt.get("source_ground_fingerprint") != prev_ground_fp:
            raise AuditError(f"Stage {idx} broken source_ground_fingerprint genesis lineage.")
        if expected_stages is not None:
            if idx >= len(expected_stages):
                raise AuditError("More receipts than expected_stages.")
            exp_st = expected_stages[idx]
            if (
                rcpt.get("stage_id") != exp_st.get("stage_id")
                or rcpt.get("target_ground_fingerprint") != exp_st.get("target_ground_fingerprint")
            ):
                raise AuditError(f"Stage {idx} forged stage_id or target_ground_fingerprint.")

        q_cert = rcpt["quorum_certificate"]
        audit_quorum_certificate(q_cert, member_ids=member_ids, member_public_keys=pks)
        prop = q_cert["proposal"]
        if int(prop["slot"]) != idx + 1 or prop["predecessor_manifest_digest"] != prev_manifest_dg:
            raise AuditError(f"Stage {idx} quorum slot/predecessor_manifest_digest broken.")

        manifest_dg = domain_digest(
            "vl.stage-manifest.v1",
            {
                "output_digest": str(rcpt["output_digest"]),
                "pipeline_id": pipeline_id,
                "prev_continuity_digest": prev_cont_dg,
                "source_ground_fingerprint": prev_ground_fp,
                "stage_id": str(rcpt["stage_id"]),
                "stage_index": idx,
                "target_ground_fingerprint": str(rcpt["target_ground_fingerprint"]),
            },
        )
        if prop["state_manifest_digest"] != manifest_dg:
            raise AuditError(f"Stage {idx} quorum state_manifest_digest does not bind stage manifest.")

        cont_dg = domain_digest(
            "vl.continuity-receipt.v1",
            {
                "certificate_digest": str(q_cert["certificate_digest"]),
                "manifest_digest": manifest_dg,
                "pipeline_id": pipeline_id,
                "stage_index": idx,
            },
        )
        if rcpt.get("continuity_digest") != cont_dg:
            raise AuditError(f"Stage {idx} continuity_digest mismatch.")

        prev_ground_fp = str(rcpt["target_ground_fingerprint"])
        prev_cont_dg = cont_dg
        prev_manifest_dg = manifest_dg

    return {
        "final_continuity_digest": prev_cont_dg,
        "final_ground_fingerprint": prev_ground_fp,
        "stages_verified": len(receipts),
        "status": "PASS",
    }


# ============================================================================
# 4. E-Graph Algebraic Rewrite Proof Verifier (`vl.rewrite-proof.v1`)
# ============================================================================

def _match_pattern(pat: Any, expr: Any, bindings: dict[str, Any]) -> bool:
    if type(pat) is str and pat.startswith("?"):
        if pat in bindings:
            return bindings[pat] == expr
        bindings[pat] = expr
        return True
    if type(pat) is not type(expr):
        return False
    if type(pat) in (int, str, bool) or pat is None:
        return pat == expr
    if type(pat) is list:
        if len(pat) != len(expr):
            return False
        return all(_match_pattern(p, e, bindings) for p, e in zip(pat, expr))
    return False


def _instantiate_pattern(pat: Any, bindings: dict[str, Any]) -> Any:
    if type(pat) is str and pat.startswith("?"):
        if pat not in bindings:
            raise AuditError(f"Unbound pattern variable {pat!r} in RHS.")
        return bindings[pat]
    if type(pat) is list:
        return [_instantiate_pattern(p, bindings) for p in pat]
    return pat


def _replace_at_path(expr: Any, path: Sequence[int], new_sub: Any) -> tuple[Any, Any]:
    if not path:
        return expr, new_sub
    if type(expr) is not list or not (0 <= path[0] < len(expr)):
        raise AuditError("Invalid AST path in rewrite step.")
    idx = path[0]
    old_sub, replaced_child = _replace_at_path(expr[idx], path[1:], new_sub)
    out = list(expr)
    out[idx] = replaced_child
    return old_sub, out


def _collect_pat_vars(pat: Any, out: set[str]) -> None:
    if type(pat) is str and pat.startswith("?"):
        out.add(pat)
    elif type(pat) is list:
        if not pat or type(pat[0]) is not str:
            raise AuditError("Malformed AST pattern list.")
        for item in pat[1:]:
            _collect_pat_vars(item, out)


def _eval_word32_rule_pat(expr: Any, env: Mapping[str, int]) -> int:
    mask = 0xFFFF_FFFF
    if type(expr) is int:
        return expr & mask
    if type(expr) is str:
        if expr not in env:
            raise AuditError(f"Unexpected free symbol {expr!r} in rewrite rule.")
        return env[expr] & mask
    if type(expr) is list and expr:
        op = expr[0]
        if op == "add" and len(expr) == 3:
            return (_eval_word32_rule_pat(expr[1], env) + _eval_word32_rule_pat(expr[2], env)) & mask
        if op == "sub" and len(expr) == 3:
            return (_eval_word32_rule_pat(expr[1], env) - _eval_word32_rule_pat(expr[2], env)) & mask
        if op == "mul" and len(expr) == 3:
            return (_eval_word32_rule_pat(expr[1], env) * _eval_word32_rule_pat(expr[2], env)) & mask
        if op == "xor" and len(expr) == 3:
            return _eval_word32_rule_pat(expr[1], env) ^ _eval_word32_rule_pat(expr[2], env)
        if op == "and" and len(expr) == 3:
            return _eval_word32_rule_pat(expr[1], env) & _eval_word32_rule_pat(expr[2], env)
        if op == "shl1" and len(expr) == 2:
            return (_eval_word32_rule_pat(expr[1], env) << 1) & mask
    raise AuditError(f"Unsupported word32 rule pattern node {expr!r}.")


def _audit_rule_soundness(rule: Mapping[str, Any]) -> None:
    lhs, rhs = rule["lhs"], rule["rhs"]
    lhs_vars: set[str] = set()
    rhs_vars: set[str] = set()
    _collect_pat_vars(lhs, lhs_vars)
    _collect_pat_vars(rhs, rhs_vars)
    all_vars = sorted(lhs_vars | rhs_vars)
    if len(all_vars) > 3:
        raise AuditError("Admitted rewrite rule exceeds 3-variable audit bound.")
    sample_vals = (0, 1, 2, 7, 0xFFFF, 0x8000_0000, 0xDEAD_BEEF, 0xFFFF_FFFF)
    from itertools import product as _prod
    for tup in _prod(sample_vals, repeat=len(all_vars)):
        env = dict(zip(all_vars, tup))
        if _eval_word32_rule_pat(lhs, env) != _eval_word32_rule_pat(rhs, env):
            raise AuditError(f"Unsound admitted rewrite rule {rule.get('rule_id')!r} falsified at {env}!")


def audit_rewrite_proof(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify every AST rewrite step AND semantic soundness of all declared rules."""
    if bundle.get("schema") != "vl.rewrite-proof.v1":
        raise AuditError("Invalid rewrite proof schema.")
    rules: dict[str, Mapping[str, Any]] = {}
    for r in bundle["admitted_rules"]:
        rid = str(r["rule_id"])
        if rid in rules:
            raise AuditError(f"Duplicate rule_id {rid!r}.")
        _audit_rule_soundness(r)
        rules[rid] = r
    cur = bundle["source_expr"]
    steps = list(bundle["steps"])
    for idx, st in enumerate(steps):
        rid = str(st["rule_id"])
        if rid not in rules:
            raise AuditError(f"Step {idx} uses unadmitted rule {rid!r}.")
        rule = rules[rid]
        direction = str(st.get("direction", "ltr"))
        if direction not in ("ltr", "rtl"):
            raise AuditError(f"Step {idx} invalid direction {direction!r}.")
        lhs_pat = rule["lhs"] if direction == "ltr" else rule["rhs"]
        rhs_pat = rule["rhs"] if direction == "ltr" else rule["lhs"]
        path = [int(p) for p in st["path"]]
        old_sub, _ = _replace_at_path(cur, path, None)
        bindings: dict[str, Any] = {}
        if not _match_pattern(lhs_pat, old_sub, bindings):
            raise AuditError(f"Step {idx} pattern {lhs_pat!r} failed to match subexpression {old_sub!r}.")
        new_sub = _instantiate_pattern(rhs_pat, bindings)
        _, next_expr = _replace_at_path(cur, path, new_sub)
        if next_expr != st["after_expr"]:
            raise AuditError(f"Step {idx} after_expr mismatch.")
        cur = next_expr
    if cur != bundle["target_expr"]:
        raise AuditError("Final rewrite expression does not match target_expr.")
    exp_dg = domain_digest(
        "vl.rewrite-proof.v1",
        {
            "admitted_rules": bundle["admitted_rules"],
            "source_expr": bundle["source_expr"],
            "steps": steps,
            "target_expr": bundle["target_expr"],
        },
    )
    if bundle.get("proof_digest") != exp_dg:
        raise AuditError("rewrite proof_digest mismatch.")
    return {"proof_digest": exp_dg, "steps_verified": len(steps), "status": "PASS"}


# ============================================================================
# 5. Cellular Sheaf $H^1$ Global Section & Fredholm Obstruction Verifier
# ============================================================================

def _parse_rat(tok: str | int) -> Fraction:
    if type(tok) is int:
        return Fraction(tok, 1)
    if type(tok) is not str or _RAT_RE.fullmatch(tok) is None:
        raise AuditError(f"Invalid rational token {tok!r}.")
    f = Fraction(tok)
    if str(f) != tok:
        raise AuditError(f"Non-canonical unreduced rational token {tok!r}.")
    return f


def _is_prime_audit(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _mod_p_rat(val: Fraction, p: int) -> int:
    if val.denominator % p == 0:
        raise AuditError(f"Denominator {val.denominator} is non-invertible mod {p}.")
    return (val.numerator * pow(val.denominator, -1, p)) % p


def audit_sheaf_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify `vl.sheaf-bundle.v1` in $O(N_1)$ operations:
    - Verify `bundle_digest` integrity.
    - If `consistent == True`: verify $\delta^0 x^* = c$.
    - If `consistent == False`: verify Fredholm dual 1-cocycle $(\delta^0)^\top y = \mathbf{0} \land \langle y, c \rangle \neq 0$.
    """
    if bundle.get("schema") != "vl.sheaf-bundle.v1":
        raise AuditError("Invalid sheaf bundle schema.")
    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    exp_dg = domain_digest("vl.sheaf-bundle.v1", body)
    if bundle.get("bundle_digest") != exp_dg:
        raise AuditError("Sheaf bundle_digest mismatch.")
    n0 = int(bundle["n0_dim"])
    n1 = int(bundle["n1_dim"])
    if n0 <= 0 or n1 < 0:
        raise AuditError("Invalid sheaf dimensions.")
    modulus = bundle.get("modulus")
    p_mod: int | None = None
    if modulus is not None:
        if type(modulus) is not int or not _is_prime_audit(modulus):
            raise AuditError(f"Sheaf modulus must be a prime integer >= 2, got {modulus!r}.")
        p_mod = modulus
    delta0_raw = bundle["delta0"]  # list of [row, col, val] sparse entries
    c_vec = [_parse_rat(v) for v in bundle["cochain_c"]]
    if len(c_vec) != n1:
        raise AuditError("cochain_c length != n1_dim.")

    entries: list[tuple[int, int, Fraction]] = []
    for r, col, val in delta0_raw:
        ri, ci = int(r), int(col)
        if not (0 <= ri < n1 and 0 <= ci < n0):
            raise AuditError("delta0 index out of bounds.")
        entries.append((ri, ci, _parse_rat(val)))

    if type(bundle.get("consistent")) is not bool:
        raise AuditError("Sheaf consistent field must be a JSON boolean.")
    consistent = bundle["consistent"]
    if consistent:
        sec = [_parse_rat(v) for v in bundle["global_section"]]
        if len(sec) != n0:
            raise AuditError("global_section length != n0_dim.")
        if p_mod is not None:
            sec_p = [_mod_p_rat(v, p_mod) for v in sec]
            c_p = [_mod_p_rat(v, p_mod) for v in c_vec]
            lhs_p = [0] * n1
            for ri, ci, val in entries:
                lhs_p[ri] = (lhs_p[ri] + _mod_p_rat(val, p_mod) * sec_p[ci]) % p_mod
            for ri in range(n1):
                if lhs_p[ri] != c_p[ri]:
                    raise AuditError(f"Sheaf section fails mod {p_mod} at row {ri}.")
        else:
            lhs = [Fraction(0, 1) for _ in range(n1)]
            for ri, ci, val in entries:
                lhs[ri] += val * sec[ci]
            for ri in range(n1):
                if lhs[ri] != c_vec[ri]:
                    raise AuditError(f"Sheaf section fails over Q at row {ri}: {lhs[ri]} != {c_vec[ri]}.")
        return {"consistent": True, "status": "PASS"}

    witness_y = [_parse_rat(v) for v in bundle["obstruction_witness_y"]]
    if len(witness_y) != n1:
        raise AuditError("obstruction_witness_y length != n1_dim.")
    if p_mod is not None:
        y_p = [_mod_p_rat(v, p_mod) for v in witness_y]
        c_p = [_mod_p_rat(v, p_mod) for v in c_vec]
        dt_y_p = [0] * n0
        for ri, ci, val in entries:
            dt_y_p[ci] = (dt_y_p[ci] + _mod_p_rat(val, p_mod) * y_p[ri]) % p_mod
        dot_yc_p = sum(y_p[i] * c_p[i] for i in range(n1)) % p_mod
        if any(v != 0 for v in dt_y_p):
            raise AuditError("Fredholm witness fails (delta^0)^T y == 0 mod p.")
        if dot_yc_p == 0:
            raise AuditError("Fredholm witness fails <y, c> != 0 mod p.")
        supp = [i for i, v in enumerate(y_p) if v != 0]
    else:
        dt_y = [Fraction(0, 1) for _ in range(n0)]
        for ri, ci, val in entries:
            dt_y[ci] += val * witness_y[ri]
        dot_yc = sum((witness_y[i] * c_vec[i] for i in range(n1)), Fraction(0, 1))
        if any(v != 0 for v in dt_y):
            raise AuditError("Fredholm witness fails (delta^0)^T y == 0 over Q.")
        if dot_yc == 0:
            raise AuditError("Fredholm witness fails <y, c> != 0 over Q.")
        supp = [i for i, v in enumerate(witness_y) if v != 0]
    return {"consistent": False, "support_size": len(supp), "status": "PASS"}


# ============================================================================
# 6. `SNC-001` / `COE-002` Rational Piecewise-Affine ReLU Capsule Verifier
# ============================================================================

def audit_snc_capsule(capsule: Mapping[str, Any]) -> dict[str, Any]:
    """Verify exact whole-line `( -inf, +inf )` equivalence of a two-layer rational ReLU network."""
    if capsule.get("schema") != "vl.snc-capsule.v1":
        raise AuditError("Invalid SNC capsule schema.")
    atlas = list(capsule["semantic_atlas"])
    if not atlas:
        raise AuditError("Empty semantic atlas.")
    w1 = [[_parse_rat(x) for x in row] for row in capsule["hidden_weights"]]
    b1 = [_parse_rat(x) for x in capsule["hidden_biases"]]
    w2 = [[_parse_rat(x) for x in row] for row in capsule["output_weights"]]
    b2 = [_parse_rat(x) for x in capsule["output_biases"]]
    n_hid = len(b1)
    n_out = len(b2)
    if len(w1) != n_hid or any(len(r) != 1 for r in w1):
        raise AuditError("Hidden layer must be 1D -> n_hid.")
    if len(w2) != n_out or any(len(r) != n_hid for r in w2):
        raise AuditError("Output layer dimension mismatch.")

    # Collect all critical ReLU hinge points -b1[j]/w1[j] + atlas breakpoints
    hinges: set[Fraction] = set()
    for j in range(n_hid):
        if w1[j][0] != 0:
            hinges.add(-b1[j] / w1[j][0])
    atlas_breaks: list[Fraction] = []
    prev_right: Fraction | None = None
    for idx, cell in enumerate(atlas):
        l_tok, r_tok = str(cell["left"]), str(cell["right"])
        left = None if l_tok == "-inf" else _parse_rat(l_tok)
        right = None if r_tok == "+inf" else _parse_rat(r_tok)
        if (left is None) != (idx == 0) or (right is None) != (idx == len(atlas) - 1):
            raise AuditError("Atlas must span (-inf, +inf).")
        if left is not None and right is not None and left >= right:
            raise AuditError("Empty/inverted atlas interval.")
        if idx > 0 and left != prev_right:
            raise AuditError("Gap or overlap in semantic atlas.")
        if left is not None:
            atlas_breaks.append(left)
            hinges.add(left)
        prev_right = right

    sorted_pts = sorted(hinges)
    # Build elementary sub-intervals partitioning (-inf, +inf)
    test_cells: list[tuple[Fraction | None, Fraction | None, Fraction]] = []
    if not sorted_pts:
        test_cells.append((None, None, Fraction(0, 1)))
    else:
        test_cells.append((None, sorted_pts[0], sorted_pts[0] - 1))
        for i in range(len(sorted_pts) - 1):
            mid = (sorted_pts[i] + sorted_pts[i + 1]) / 2
            test_cells.append((sorted_pts[i], sorted_pts[i + 1], mid))
        test_cells.append((sorted_pts[-1], None, sorted_pts[-1] + 1))

    def _find_atlas_affines(x_pt: Fraction) -> list[tuple[Fraction, Fraction]]:
        for cell in atlas:
            l_tok, r_tok = str(cell["left"]), str(cell["right"])
            lo = None if l_tok == "-inf" else _parse_rat(l_tok)
            hi = None if r_tok == "+inf" else _parse_rat(r_tok)
            if (lo is None or x_pt >= lo) and (hi is None or x_pt <= hi):
                return [(_parse_rat(pair[0]), _parse_rat(pair[1])) for pair in cell["affines"]]
        raise AuditError("Point not covered by atlas.")

    # On every elementary sub-interval, network is strictly affine: verify exact (slope, offset)!
    for lo, hi, sample_x in test_cells:
        active = [(w1[j][0] * sample_x + b1[j]) > 0 for j in range(n_hid)]
        expected_aff = _find_atlas_affines(sample_x)
        if len(expected_aff) != n_out:
            raise AuditError("Output arity mismatch.")
        for ch in range(n_out):
            net_slope = sum((w2[ch][j] * w1[j][0] for j in range(n_hid) if active[j]), Fraction(0, 1))
            net_offset = b2[ch] + sum((w2[ch][j] * b1[j] for j in range(n_hid) if active[j]), Fraction(0, 1))
            if (net_slope, net_offset) != expected_aff[ch]:
                raise AuditError(
                    f"Capsule affine mismatch on ({lo}, {hi}) ch={ch}: {(net_slope, net_offset)} != {expected_aff[ch]}"
                )

    # Check continuity at every breakpoint
    for idx in range(1, len(atlas)):
        bp = _parse_rat(str(atlas[idx]["left"]))
        left_aff = [(_parse_rat(p[0]), _parse_rat(p[1])) for p in atlas[idx - 1]["affines"]]
        right_aff = [(_parse_rat(p[0]), _parse_rat(p[1])) for p in atlas[idx]["affines"]]
        for (m1, c1), (m2, c2) in zip(left_aff, right_aff):
            if m1 * bp + c1 != m2 * bp + c2:
                raise AuditError(f"Discontinuous atlas at breakpoint {bp}.")

    exp_dg = domain_digest(
        "vl.snc-capsule.v1",
        {
            "hidden_biases": capsule["hidden_biases"],
            "hidden_weights": capsule["hidden_weights"],
            "output_biases": capsule["output_biases"],
            "output_weights": capsule["output_weights"],
            "semantic_atlas": capsule["semantic_atlas"],
        },
    )
    if capsule.get("capsule_digest") != exp_dg:
        raise AuditError("capsule_digest mismatch.")
    return {"capsule_digest": exp_dg, "elementary_cells_verified": len(test_cells), "status": "PASS"}


# ============================================================================
# 7. `NCR-007` Non-Linear Boolean ANF Koopman Pullback Verifier
# ============================================================================

def _parse_canonical_anf(raw_poly: Sequence[Any], width: int) -> tuple[int, ...]:
    limit = 1 << width
    out: list[int] = []
    for m in raw_poly:
        if type(m) is not int or not (0 <= m < limit):
            raise AuditError(f"Invalid ANF monomial mask {m!r} for width={width}.")
        if out and m <= out[-1]:
            raise AuditError("ANF monomials must be strictly sorted without duplicates.")
        out.append(m)
    return tuple(out)


def _anf_mul(left: tuple[int, ...], right: tuple[int, ...], *, max_terms: int | None = None) -> tuple[int, ...]:
    total_pairs = len(left) * len(right)
    if max_terms is not None and total_pairs > max(max_terms * 64, 262_144):
        raise AuditError("ANF product pair budget exceeded during audit.")
    prod: set[int] = set()
    rem = total_pairs
    for a in left:
        for b in right:
            rem -= 1
            m = a | b
            if m in prod:
                prod.remove(m)
            else:
                prod.add(m)
                if max_terms is not None and len(prod) - rem > max_terms:
                    raise AuditError("ANF product term budget exceeded during audit.")
    if max_terms is not None and len(prod) > max_terms:
        raise AuditError("ANF product term budget exceeded during audit.")
    return tuple(sorted(prod))


def _anf_pullback(poly: tuple[int, ...], op_rows: Sequence[tuple[int, ...]]) -> tuple[int, ...]:
    width = len(op_rows)
    limit = 1 << width
    res: set[int] = set()
    for mask in poly:
        if not (0 <= mask < limit):
            raise AuditError("Monomial mask out of bounds in pullback.")
        term: tuple[int, ...] = (0,)
        bits = mask
        while bits:
            lsb = bits & -bits
            idx = lsb.bit_length() - 1
            term = _anf_mul(term, op_rows[idx])
            bits ^= lsb
            if not term:
                break
        res.symmetric_difference_update(term)
    return tuple(sorted(res))


def audit_koopman_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify exact Boolean ANF Koopman pullback closure $(q_i \circ T_a)(x) = \bigoplus_j M_a[i,j] q_j(x)$."""
    if bundle.get("schema") != "vl.koopman-bundle.v1":
        raise AuditError("Invalid Koopman bundle schema.")
    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    exp_dg = domain_digest("vl.koopman-bundle.v1", body)
    if bundle.get("bundle_digest") != exp_dg:
        raise AuditError("Koopman bundle_digest mismatch.")
    width = int(bundle["width"])
    if type(width) is not int or width < 2:
        raise AuditError("Koopman width must be >= 2.")
    basis = [_parse_canonical_anf(poly, width) for poly in bundle["basis_anf"]]
    operators = [
        [_parse_canonical_anf(row, width) for row in op]
        for op in bundle["operators_anf"]
    ]
    matrices = bundle["koopman_matrices"]
    if len(operators) != len(matrices):
        raise AuditError("Operator/matrix count mismatch.")
    m_dim = len(basis)
    for op_idx, (op_rows, mat) in enumerate(zip(operators, matrices)):
        if len(op_rows) != width or len(mat) != m_dim:
            raise AuditError("Dimension mismatch in Koopman operator.")
        for i in range(m_dim):
            actual_pb = _anf_pullback(basis[i], op_rows)
            comb: set[int] = set()
            row_bits = mat[i]
            if len(row_bits) != m_dim:
                raise AuditError("Invalid Koopman matrix row length.")
            for j, bit in enumerate(row_bits):
                if int(bit) not in (0, 1):
                    raise AuditError("Koopman matrix entries must be in {0, 1}.")
                if int(bit) == 1:
                    comb.symmetric_difference_update(basis[j])
            if tuple(sorted(comb)) != actual_pb:
                raise AuditError(f"Koopman pullback closure failed on operator {op_idx}, basis {i}.")
    return {"basis_dim": m_dim, "operators_verified": len(operators), "status": "PASS"}


def audit_pfg001_flow_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify `PFG-001` observable polynomial flow $U^r h = \bigoplus_{j=0}^{r-1} c_j U^j h$ and $\mathbb{F}_2$ independence."""
    if bundle.get("schema") != "vl.pfg001-flow.v1":
        raise AuditError("Invalid PFG-001 bundle schema.")
    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    exp_dg = domain_digest("vl.pfg001-flow.v1", body)
    if bundle.get("bundle_digest") != exp_dg:
        raise AuditError("PFG-001 bundle_digest mismatch.")

    width = int(bundle["width"])
    if width < 2:
        raise AuditError("PFG-001 width must be >= 2.")
    op_rows = [_parse_canonical_anf(row, width) for row in bundle["operator_anf"]]
    h_poly = _parse_canonical_anf(bundle["observer_anf"], width)
    basis = [_parse_canonical_anf(p, width) for p in bundle["krylov_basis_anf"]]
    coeffs = [int(c) for c in bundle["minimal_poly_coeffs"]]
    r = len(basis)
    if len(op_rows) != width or r < 1 or len(coeffs) != r or any(c not in (0, 1) for c in coeffs):
        raise AuditError("Malformed PFG-001 dimensions or coefficients.")
    if not h_poly or basis[0] != h_poly:
        raise AuditError("PFG-001 basis[0] must equal non-zero observer_anf.")

    # Verify Krylov recurrence g_{k+1} == U(g_k) AND linear independence of {g_0, ..., g_{r-1}}
    pivots: dict[int, set[int]] = {}
    for k in range(r):
        if k > 0:
            exp_gk = _anf_pullback(basis[k - 1], op_rows)
            if basis[k] != exp_gk:
                raise AuditError(f"PFG-001 Krylov iterate mismatch at index {k}.")
        rem = set(basis[k])
        while rem:
            lead = max(rem)
            if lead not in pivots:
                break
            rem.symmetric_difference_update(pivots[lead])
        if not rem:
            raise AuditError(f"PFG-001 basis not minimal: dependency already occurred at index {k} < {r}!")
        pivots[max(rem)] = rem

    g_r = _anf_pullback(basis[r - 1], op_rows)
    rhs: set[int] = set()
    for j, cj in enumerate(coeffs):
        if cj == 1:
            rhs.symmetric_difference_update(basis[j])
    if tuple(sorted(rhs)) != g_r:
        raise AuditError("PFG-001 minimal polynomial identity U^r h == sum_{j<r} c_j U^j h FAILED!")
    return {"rank": r, "status": "PASS", "width": width}


# ============================================================================
# 7B. Wedge B Standalone Auditors (`vl.vi-consensus.v1`, `vl.precision-enclosure.v1`,
#     `vl.symplectic-ray.v1`)
# ============================================================================

def audit_vi_consensus_bundle(
    bundle: Mapping[str, Any],
    *,
    validator_public_keys: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    r"""Verify a Wedge B multi-VI sheaf-audited consensus bundle (`vl.vi-consensus.v1`):
    1. Canonical `bundle_digest`
    2. Strict uniqueness, sorting, and partition of `active_agents`, `honest_agents`, `quarantined_agents`
       with strict majority ($2q > N$) of honest agents
    3. Every participating VI agent's `vl.vi-claim.v1` digest and RFC 8032 Ed25519 signature, plus exact
       value agreement (`honest` == `consensus_value`, `quarantined` != `consensus_value`)
    4. Exact binding of the embedded $\mathbb{Q}$ `CellularSheaf` (`n0_dim`, `n1_dim`, `delta0`, `cochain_c`)
       to the signed claims + $H^1$ section or Fredholm dual cocycle verification
    5. `consensus_manifest_digest` binding, Ed25519-only multi-member $2q > N$ quorum certificate,
       and `cas_epoch` == quorum proposal `slot`
    """
    if bundle.get("schema") != "vl.vi-consensus.v1":
        raise AuditError("Invalid VI consensus bundle schema.")
    if bundle.get("decision") == "REFUSED_NO_QUORUM":
        raise AuditError("Refused consensus round (REFUSED_NO_QUORUM) is not a certified consensus bundle.")
    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    exp_dg = domain_digest("vl.vi-consensus.v1", body)
    if bundle.get("bundle_digest") != exp_dg:
        raise AuditError("VI consensus bundle_digest mismatch.")

    raw_active = bundle["active_agents"]
    raw_honest = bundle["honest_agents"]
    raw_quar = bundle["quarantined_agents"]
    if not (isinstance(raw_active, list) and isinstance(raw_honest, list) and isinstance(raw_quar, list)):
        raise AuditError("Agent lists must be JSON arrays.")
    if any(type(a) is not str for a in raw_active + raw_honest + raw_quar):
        raise AuditError("Agent IDs must be strings.")
    active = list(raw_active)
    honest = list(raw_honest)
    quarantined = list(raw_quar)
    if "__consensus_ref__" in active:
        raise AuditError("Reserved agent_id '__consensus_ref__' forbidden.")
    if len(set(active)) != len(active) or active != sorted(active):
        raise AuditError("active_agents must be strictly sorted and unique.")
    if len(set(honest)) != len(honest) or honest != sorted(honest):
        raise AuditError("honest_agents must be strictly sorted and unique.")
    if len(set(quarantined)) != len(quarantined) or quarantined != sorted(quarantined):
        raise AuditError("quarantined_agents must be strictly sorted and unique.")
    if len(active) < 2 or len(honest) * 2 <= len(active):
        raise AuditError("VI consensus lacks strict majority (2q > N) of honest agents.")
    if sorted(set(honest) | set(quarantined)) != active or (set(honest) & set(quarantined)):
        raise AuditError("Honest and quarantined agents do not partition active_agents.")

    raw_pks = bundle["agent_public_keys"]
    if not isinstance(raw_pks, Mapping):
        raise AuditError("agent_public_keys must be a JSON object.")
    pks = {str(k): str(v) for k, v in raw_pks.items()}
    if sorted(pks.keys()) != active:
        raise AuditError("agent_public_keys must exactly match active_agents.")

    claims = list(bundle["claims"])
    if len(claims) != len(active):
        raise AuditError("Claim count must match active_agents.")
    seen_agents: set[str] = set()
    claim_val_keys: dict[str, str] = {}
    for cl in claims:
        if not isinstance(cl, Mapping) or cl.get("schema") != "vl.vi-claim.v1":
            raise AuditError("Invalid embedded VI claim schema.")
        aid = cl.get("agent_id")
        if type(aid) is not str or aid not in pks or aid in seen_agents:
            raise AuditError(f"Unknown or duplicate claim agent {aid!r}.")
        seen_agents.add(aid)
        if cl.get("topic") != bundle["topic"]:
            raise AuditError("Embedded claim topic mismatch.")
        cl_body = {
            "agent_id": aid,
            "claim_id": str(cl["claim_id"]),
            "epistemic_status": str(cl["epistemic_status"]),
            "ground_fingerprint": str(cl.get("ground_fingerprint", "")),
            "page_refs": [str(p) for p in cl.get("page_refs", [])],
            "parent_claim_digests": [str(p) for p in cl.get("parent_claim_digests", [])],
            "receipt_digest": str(cl.get("receipt_digest", "")),
            "schema": "vl.vi-claim.v1",
            "topic": str(cl["topic"]),
            "value": cl["value"],
        }
        exp_cl_dg = domain_digest("vl.vi-claim.v1", cl_body)
        if cl.get("claim_digest") != exp_cl_dg:
            raise AuditError(f"Tampered claim_digest for agent {aid!r}.")
        if str(cl.get("public_key_hex")) != pks[aid]:
            raise AuditError(f"Claim public_key_hex mismatch for agent {aid!r}.")
        sig_msg = canonical_bytes(
            {"agent_id": aid, "claim_digest": exp_cl_dg, "domain": "vl.vi-claim-sig.v1"}
        )
        if not verify_ed25519(pks[aid], sig_msg, str(cl.get("signature_hex", ""))):
            raise AuditError(f"Invalid Ed25519 signature on VI claim from {aid!r}.")
        claim_val_keys[aid] = domain_digest("vl.vi-val.v1", cl["value"])

    if seen_agents != set(active):
        raise AuditError("Embedded claims do not cover exact active_agents set.")

    # Verify honest/quarantined sets match actual signed claim values against consensus_value!
    consensus_val_key = domain_digest("vl.vi-val.v1", bundle["consensus_value"])
    for aid in honest:
        if claim_val_keys[aid] != consensus_val_key:
            raise AuditError(f"Honest agent {aid!r} signed claim disagrees with consensus_value!")
    for aid in quarantined:
        if claim_val_keys[aid] == consensus_val_key:
            raise AuditError(f"Quarantined agent {aid!r} actually agreed with consensus_value!")

    # Verify embedded CellularSheaf matches exact claim equivalence-class discrepancies over Q!
    sheaf_b = bundle["sheaf_bundle"]
    sheaf_res = audit_sheaf_bundle(sheaf_b)
    if sheaf_b.get("modulus") is not None:
        raise AuditError("VI consensus sheaf must be over exact Q (modulus=null).")
    expected_consistent = len(quarantined) == 0
    if bool(sheaf_res["consistent"]) != expected_consistent:
        raise AuditError("Sheaf consistency disagrees with quarantined_agents emptiness.")
    exp_decision = "CONSENSUS_CERTIFIED" if expected_consistent else "CONSENSUS_CERTIFIED_WITH_QUARANTINE"
    if bundle.get("decision") != exp_decision:
        raise AuditError("VI consensus decision disagrees with sheaf consistency.")

    unique_val_keys = sorted(set(claim_val_keys.values()))
    key_to_code = {k: idx for idx, k in enumerate(unique_val_keys)}
    maj_code = key_to_code[consensus_val_key]
    stalk_order = sorted(["__consensus_ref__", *active])
    ref_col = stalk_order.index("__consensus_ref__")
    exp_n0 = len(stalk_order)
    exp_n1 = 2 * len(active)
    if int(sheaf_b["n0_dim"]) != exp_n0 or int(sheaf_b["n1_dim"]) != exp_n1:
        raise AuditError("Sheaf dimensions do not match active_agents graph.")
    exp_delta0: list[list[Any]] = []
    exp_c: list[str] = []
    for i, u in enumerate(active):
        u_col = stalk_order.index(u)
        pair_cols = sorted(((ref_col, "-1"), (u_col, "1")), key=lambda item: item[0])
        # ref->u edge (row 2*i)
        for col_idx, coeff in pair_cols:
            exp_delta0.append([2 * i, col_idx, coeff])
        exp_c.append("0")
        # obs->u edge (row 2*i + 1)
        for col_idx, coeff in pair_cols:
            exp_delta0.append([2 * i + 1, col_idx, coeff])
        exp_c.append(str(key_to_code[claim_val_keys[u]] - maj_code))
    if list(sheaf_b["delta0"]) != exp_delta0 or list(sheaf_b["cochain_c"]) != exp_c:
        raise AuditError("Embedded sheaf_bundle delta0/cochain_c does not encode the verified VI claims!")

    exp_manifest_dg = domain_digest(
        "vl.vi-consensus-manifest.v1",
        {
            "active_agents": active,
            "consensus_value": bundle["consensus_value"],
            "honest_agents": honest,
            "prev_state_digest": str(bundle["prev_state_digest"]),
            "quarantined_agents": quarantined,
            "sheaf_consistent": expected_consistent,
            "topic": str(bundle["topic"]),
        },
    )
    if bundle.get("consensus_manifest_digest") != exp_manifest_dg:
        raise AuditError("consensus_manifest_digest mismatch.")

    cas_epoch = bundle.get("cas_epoch")
    if type(cas_epoch) is not int or cas_epoch < 1:
        raise AuditError("cas_epoch must be a positive integer.")

    q_cert = bundle["quorum_certificate"]
    q_mem = q_cert.get("membership", {})
    if q_mem.get("signature_scheme") != "ed25519-rfc8032":
        raise AuditError("VI consensus quorum_certificate must use ed25519-rfc8032.")
    q_members = q_mem.get("member_ids", [])
    if not isinstance(q_members, list) or len(q_members) < 2:
        raise AuditError("VI consensus quorum_certificate requires >= 2 distinct Ed25519 validators.")
    q_res = audit_quorum_certificate(
        q_cert,
        member_ids=(list(validator_public_keys.keys()) if validator_public_keys is not None else None),
        member_public_keys=validator_public_keys,
    )
    prop = q_cert["proposal"]
    if prop["state_manifest_digest"] != exp_manifest_dg:
        raise AuditError("Quorum proposal does not bind consensus_manifest_digest.")
    if prop["predecessor_manifest_digest"] != str(bundle["prev_state_digest"]):
        raise AuditError("Quorum proposal predecessor_manifest_digest mismatch.")
    if int(prop["slot"]) != cas_epoch:
        raise AuditError("Quorum proposal slot disagrees with cas_epoch.")

    return {
        "agents_verified": len(claims),
        "bundle_digest": exp_dg,
        "quorum_votes_verified": q_res["votes_verified"],
        "sheaf_consistent": sheaf_res["consistent"],
        "status": "PASS",
    }


def audit_precision_enclosure_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify exact rational `vl.precision-enclosure.v1` propagation and top-1 invariance verdict."""
    if bundle.get("schema") != "vl.precision-enclosure.v1":
        raise AuditError("Invalid precision enclosure schema.")
    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    exp_dg = domain_digest("vl.precision-enclosure.v1", body)
    if bundle.get("bundle_digest") != exp_dg:
        raise AuditError("Precision enclosure bundle_digest mismatch.")

    eps = _parse_rat(bundle["initial_error_radius"])
    if eps < 0:
        raise AuditError("initial_error_radius must be >= 0.")
    steps_raw = bundle["steps"]
    if not isinstance(steps_raw, list):
        raise AuditError("Precision enclosure steps must be a list.")
    for st in steps_raw:
        lip = _parse_rat(st["lipschitz_upper"])
        eta = _parse_rat(st["local_error_radius"])
        if lip < 0 or eta < 0:
            raise AuditError("Negative Lipschitz or local_error_radius.")
        eps = lip * eps + eta
    term_eps = _parse_rat(bundle["terminal_error_radius"])
    if term_eps < eps:
        raise AuditError("Declared terminal_error_radius under-approximates propagated bound!")

    obs_gap = _parse_rat(bundle["observed_gap"])
    diff_n = _parse_rat(bundle["rival_diff_norm_upper"])
    head_p = _parse_rat(bundle["rival_head_perturbation_upper"])
    if obs_gap < 0 or diff_n < 0 or head_p < 0:
        raise AuditError("Negative observed_gap, norm, or head perturbation bound.")
    expected_margin = obs_gap - diff_n * term_eps - head_p
    declared_margin = _parse_rat(bundle["certified_lower_margin"])
    if declared_margin != expected_margin:
        raise AuditError("certified_lower_margin mismatch with exact rational formula.")
    expected_inv = expected_margin > 0
    if type(bundle.get("certified_invariant")) is not bool:
        raise AuditError("certified_invariant must be a JSON boolean.")
    if bundle["certified_invariant"] != expected_inv:
        raise AuditError("certified_invariant flag disagrees with sign of certified_lower_margin.")
    expected_dec = "CERTIFIED_TOP1_INVARIANT" if expected_inv else "AMBIGUOUS_MARGIN_ESCALATE"
    if bundle.get("decision") != expected_dec:
        raise AuditError("decision string disagrees with certified_invariant.")
    return {
        "bundle_digest": exp_dg,
        "certified_invariant": expected_inv,
        "decision": expected_dec,
        "status": "PASS",
    }


def _sl2_mul_mod(m1: tuple[tuple[int, int], tuple[int, int]], m2: tuple[tuple[int, int], tuple[int, int]], p: int) -> tuple[tuple[int, int], tuple[int, int]]:
    return (
        ((m1[0][0] * m2[0][0] + m1[0][1] * m2[1][0]) % p, (m1[0][0] * m2[0][1] + m1[0][1] * m2[1][1]) % p),
        ((m1[1][0] * m2[0][0] + m1[1][1] * m2[1][0]) % p, (m1[1][0] * m2[0][1] + m1[1][1] * m2[1][1]) % p),
    )


def audit_symplectic_ray_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify exact `SL(2, F_p)` quadratic Fourier transfer receipt (`vl.symplectic-ray.v1`)."""
    if bundle.get("schema") != "vl.symplectic-ray.v1":
        raise AuditError("Invalid symplectic ray schema.")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_dg = domain_digest("vl.symplectic-ray.v1", body)
    if bundle.get("receipt_digest") != exp_dg:
        raise AuditError("Symplectic receipt_digest mismatch.")
    p = bundle["field_modulus"]
    if type(p) is not int or p < 3 or not _is_prime_audit(p):
        raise AuditError("field_modulus must be an odd prime integer.")
    raw_steps = bundle["steps_decimal"]
    if type(raw_steps) is not str or _UINT_DEC_RE.fullmatch(raw_steps) is None:
        raise AuditError("Invalid canonical steps_decimal.")
    steps = int(raw_steps, 10)
    raw_pat = bundle["pattern"]
    if not isinstance(raw_pat, list) or not raw_pat or len(raw_pat) > 256 or any(type(a) is not int for a in raw_pat):
        raise AuditError("Invalid symplectic pattern.")
    pattern = [a % p for a in raw_pat]

    def _step_m(a: int) -> tuple[tuple[int, int], tuple[int, int]]:
        return ((0, p - 1), (1, (-2 * a) % p))

    q, r = divmod(steps, len(pattern))
    ident = ((1, 0), (0, 1))
    cyc = ident
    for a in pattern:
        cyc = _sl2_mul_mod(_step_m(a), cyc, p)
    power = ident
    base = cyc
    e = q
    while e > 0:
        if e & 1:
            power = _sl2_mul_mod(base, power, p)
        base = _sl2_mul_mod(base, base, p)
        e >>= 1
    for a in pattern[:r]:
        power = _sl2_mul_mod(_step_m(a), power, p)

    decl_mat = bundle["matrix"]
    if [[power[0][0], power[0][1]], [power[1][0], power[1][1]]] != decl_mat:
        raise AuditError("SL(2, F_p) recomputed matrix mismatch.")
    if (power[0][0] * power[1][1] - power[0][1] * power[1][0]) % p != 1:
        raise AuditError("Symplectic matrix determinant != 1 mod p.")
    raw_src = bundle["source"]
    if type(raw_src) is not int:
        raise AuditError("Symplectic source must be an integer.")
    src = raw_src % p
    ray = bundle["ray"]
    if power[0][1] % p == 0:
        exp_ray = {"a": None, "b": None, "global_phase": "unobserved", "kind": "delta", "p": p, "site": (power[0][0] * src) % p}
    else:
        inv_b = pow(power[0][1], -1, p)
        inv_2 = pow(2, -1, p)
        exp_ray = {
            "a": (power[1][1] * inv_b * inv_2) % p,
            "b": (-src * inv_b) % p,
            "global_phase": "unobserved",
            "kind": "flat",
            "p": p,
            "site": None,
        }
    if dict(ray) != exp_ray:
        raise AuditError("Symplectic ray parameters disagree with SL(2, F_p) matrix.")
    return {"field_modulus": p, "ray_kind": exp_ray["kind"], "receipt_digest": exp_dg, "status": "PASS"}


# ============================================================================
# 7C. Stage 5/6 Standalone Auditors (`vl.lift-receipt.v1`, `vl.model-state-snapshot.v2`)
# ============================================================================


def _require_sha256_hex(val: Any, label: str) -> str:
    if type(val) is not str or _SHA256_HEX_RE.fullmatch(val) is None:
        raise AuditError(f"{label} must be a 64-char lowercase hex digest.")
    return val


def audit_lift_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify a Five-Tier Model-to-VL lifting execution receipt (`vl.lift-receipt.v1`)."""
    expected_keys = {
        "input_digest",
        "intention_id",
        "lifted",
        "model_id",
        "output_digest",
        "receipt_digest",
        "refusal_reason",
        "schema",
        "teacher_called",
        "tier_name",
        "tier_used",
    }
    if not isinstance(bundle, Mapping) or set(bundle.keys()) != expected_keys:
        raise AuditError("Lift receipt has missing or unexpected fields.")
    if bundle["schema"] != "vl.lift-receipt.v1":
        raise AuditError("Invalid lift receipt schema.")
    model_id = bundle["model_id"]
    intention_id = bundle["intention_id"]
    if type(model_id) is not str or not model_id.strip():
        raise AuditError("Lift receipt model_id must be a non-empty string.")
    if type(intention_id) is not str or not intention_id.strip():
        raise AuditError("Lift receipt intention_id must be a non-empty string.")
    _require_sha256_hex(bundle["input_digest"], "input_digest")
    _require_sha256_hex(bundle["output_digest"], "output_digest")
    decl_dg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")

    tier_used = bundle["tier_used"]
    if type(tier_used) is not int or tier_used not in _LIFT_TIERS:
        raise AuditError(f"Lift receipt tier_used must be an integer in 0..4, got {tier_used!r}.")
    tier_name = bundle["tier_name"]
    if type(tier_name) is not str or tier_name != _LIFT_TIERS[tier_used]:
        raise AuditError(f"Lift receipt tier_name {tier_name!r} disagrees with tier_used {tier_used}.")
    lifted = bundle["lifted"]
    teacher_called = bundle["teacher_called"]
    if type(lifted) is not bool or type(teacher_called) is not bool:
        raise AuditError("Lift receipt lifted and teacher_called must be JSON booleans.")
    refusal_reason = bundle["refusal_reason"]
    if tier_used < 4:
        if not lifted or teacher_called or refusal_reason is not None:
            raise AuditError("Tiers 0..3 lift receipt must have lifted=true, teacher_called=false, refusal_reason=null.")
    else:
        if lifted or not teacher_called or type(refusal_reason) is not str or not refusal_reason.strip():
            raise AuditError(
                "Tier 4 fallback receipt must have lifted=false, teacher_called=true, and non-empty refusal_reason."
            )

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_dg = domain_digest("vl.lift-receipt.v1", body)
    if decl_dg != exp_dg:
        raise AuditError("Lift receipt receipt_digest mismatch.")
    return {"lifted": lifted, "receipt_digest": exp_dg, "status": "PASS", "tier_used": tier_used}


def audit_model_state_snapshot_v2(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify a CAS-backed causal model-state snapshot (`vl.model-state-snapshot.v2`)."""
    expected_keys = {
        "input_prefix_digest",
        "model_ground_digest",
        "parent_snapshot_digest",
        "position",
        "realizer_id",
        "runtime_cursor",
        "schema",
        "sequence_id",
        "snapshot_digest",
        "state_kind",
        "tensors",
    }
    if not isinstance(bundle, Mapping) or set(bundle.keys()) != expected_keys:
        raise AuditError("ModelStateSnapshotV2 has missing or unexpected fields.")
    if bundle["schema"] != "vl.model-state-snapshot.v2":
        raise AuditError("Invalid ModelStateSnapshotV2 schema.")
    model_ground_dg = _require_sha256_hex(bundle["model_ground_digest"], "model_ground_digest")
    input_prefix_dg = _require_sha256_hex(bundle["input_prefix_digest"], "input_prefix_digest")
    decl_dg = _require_sha256_hex(bundle["snapshot_digest"], "snapshot_digest")

    sequence_id = bundle["sequence_id"]
    realizer_id = bundle["realizer_id"]
    if type(sequence_id) is not str or not sequence_id.strip():
        raise AuditError("ModelStateSnapshotV2 sequence_id must be a non-empty string.")
    if type(realizer_id) is not str or not realizer_id.strip():
        raise AuditError("ModelStateSnapshotV2 realizer_id must be a non-empty string.")
    state_kind = bundle["state_kind"]
    if type(state_kind) is not str or state_kind not in _STATE_KINDS:
        raise AuditError(f"Unsupported ModelStateSnapshotV2 state_kind {state_kind!r}.")

    pos = bundle["position"]
    if type(pos) is not int or pos < 0:
        raise AuditError("ModelStateSnapshotV2 position must be a non-negative integer.")
    parent_dg = bundle["parent_snapshot_digest"]
    if pos == 0:
        if parent_dg is not None:
            raise AuditError("Genesis ModelStateSnapshotV2 (position=0) must have parent_snapshot_digest=null.")
    else:
        _require_sha256_hex(parent_dg, "parent_snapshot_digest")

    runtime_cursor = bundle["runtime_cursor"]
    if type(runtime_cursor) is not dict:
        raise AuditError("ModelStateSnapshotV2 runtime_cursor must be a JSON object.")

    tensors_raw = bundle["tensors"]
    if type(tensors_raw) is not list:
        raise AuditError("ModelStateSnapshotV2 tensors must be a JSON array.")
    tensor_keys = {"byte_length", "content_sha256", "dtype", "name", "page_digests", "shape"}
    seen_names: set[str] = set()
    norm_tensors: list[dict[str, Any]] = []
    for t in tensors_raw:
        if type(t) is not dict or set(t.keys()) != tensor_keys:
            raise AuditError("Malformed tensor entry in ModelStateSnapshotV2.")
        t_name = t["name"]
        if type(t_name) is not str or not t_name.strip():
            raise AuditError("State tensor name must be a non-empty string.")
        if t_name in seen_names:
            raise AuditError(f"Duplicate state tensor name {t_name!r} in ModelStateSnapshotV2.")
        seen_names.add(t_name)

        t_dtype = t["dtype"]
        if type(t_dtype) is not str or t_dtype not in _STATE_DTYPE_BITS:
            raise AuditError(f"Unsupported state tensor dtype {t_dtype!r}.")
        t_shape = t["shape"]
        if type(t_shape) is not list or any(type(d) is not int or d < 0 for d in t_shape):
            raise AuditError(f"State tensor {t_name!r} shape must be a list of non-negative integers.")
        t_blen = t["byte_length"]
        if type(t_blen) is not int or t_blen < 0:
            raise AuditError(f"State tensor {t_name!r} byte_length must be a non-negative integer.")
        total_bits = math.prod(t_shape) * _STATE_DTYPE_BITS[t_dtype]
        if total_bits % 8 != 0 or (total_bits // 8) != t_blen:
            raise AuditError(
                f"State tensor {t_name!r} byte_length {t_blen} mismatches dtype {t_dtype} shape {t_shape}."
            )
        _require_sha256_hex(t["content_sha256"], f"tensors[{t_name}].content_sha256")
        t_pages = t["page_digests"]
        exp_pages = 1 if t_blen == 0 else ((t_blen + _STATE_PAGE_BYTES - 1) // _STATE_PAGE_BYTES)
        if type(t_pages) is not list or len(t_pages) != exp_pages:
            raise AuditError(
                f"State tensor {t_name!r} page_digests length must equal {exp_pages}."
            )
        for p_dg in t_pages:
            _require_sha256_hex(p_dg, f"tensors[{t_name}].page_digests[]")
        norm_tensors.append(t)

    sorted_tensors = sorted(norm_tensors, key=lambda item: item["name"])
    payload_dg = domain_digest("vl.model-state-payload.v2", {"tensors": sorted_tensors})
    exp_dg = domain_digest(
        "vl.model-state-snapshot.v2",
        {
            "input_prefix_digest": input_prefix_dg,
            "model_ground_digest": model_ground_dg,
            "parent_snapshot_digest": parent_dg,
            "payload_digest": payload_dg,
            "position": pos,
            "realizer_id": realizer_id,
            "runtime_cursor": runtime_cursor,
            "sequence_id": sequence_id,
            "state_kind": state_kind,
        },
    )
    if decl_dg != exp_dg:
        raise AuditError("ModelStateSnapshotV2 snapshot_digest mismatch.")
    return {
        "position": pos,
        "snapshot_digest": exp_dg,
        "state_kind": state_kind,
        "status": "PASS",
        "tensor_count": len(norm_tensors),
    }


def audit_procedural_model_genome(bundle: Any) -> dict[str, Any]:
    """Independently verify a `vl.procedural-model-genome.v1` certificate in exact Q arithmetic."""
    req_keys = (
        "architecture",
        "compression_ratio_den",
        "compression_ratio_num",
        "dense_bytes_total",
        "genome_digest",
        "max_rel_frob_error_den",
        "max_rel_frob_error_num",
        "model_id",
        "procedural_bytes_total",
        "schema",
        "seed_digest",
        "synthesis_mode",
        "tensors",
    )
    if not isinstance(bundle, dict) or set(bundle.keys()) != set(req_keys):
        raise AuditError("Malformed vl.procedural-model-genome.v1 key set.")
    if bundle["schema"] != "vl.procedural-model-genome.v1":
        raise AuditError(f"Expected schema 'vl.procedural-model-genome.v1', got {bundle['schema']!r}.")
    model_id = bundle["model_id"]
    if not isinstance(model_id, str) or not model_id.strip():
        raise AuditError("model_id must be a non-empty string.")
    mode = bundle["synthesis_mode"]
    if mode not in ("compiled_from_teacher", "procedural_seed"):
        raise AuditError(f"Unsupported synthesis_mode {mode!r}.")
    seed_dg = bundle["seed_digest"]
    if mode == "procedural_seed":
        _require_sha256_hex(seed_dg, "seed_digest")
    elif seed_dg is not None:
        raise AuditError("compiled_from_teacher genome must have seed_digest=null.")
    arch = bundle["architecture"]
    if not isinstance(arch, dict):
        raise AuditError("architecture must be a JSON object.")

    def _req_int(v: Any, field: str, lo: int = 0) -> int:
        if isinstance(v, bool) or not isinstance(v, int) or v < lo:
            raise AuditError(f"Field {field!r} must be an integer >= {lo}.")
        return v

    decl_dense = _req_int(bundle["dense_bytes_total"], "dense_bytes_total", 1)
    decl_proc = _req_int(bundle["procedural_bytes_total"], "procedural_bytes_total", 1)
    comp_num = _req_int(bundle["compression_ratio_num"], "compression_ratio_num", 1)
    comp_den = _req_int(bundle["compression_ratio_den"], "compression_ratio_den", 1)
    if comp_num != decl_dense or comp_den != decl_proc:
        raise AuditError("compression_ratio_(num/den) must equal (dense_bytes_total, procedural_bytes_total).")
    decl_max_num = _req_int(bundle["max_rel_frob_error_num"], "max_rel_frob_error_num", 0)
    decl_max_den = _req_int(bundle["max_rel_frob_error_den"], "max_rel_frob_error_den", 1)
    decl_dg = _require_sha256_hex(bundle["genome_digest"], "genome_digest")

    tensors = bundle["tensors"]
    if not isinstance(tensors, list) or not tensors:
        raise AuditError("tensors must be a non-empty list.")
    t_keys = {
        "dense_bytes",
        "factor_digest",
        "frob_err_den",
        "frob_err_num",
        "has_diag",
        "kind",
        "name",
        "orbit_len",
        "procedural_bytes",
        "rank",
        "rel_frob_err_den",
        "rel_frob_err_num",
        "shape",
        "sparse_nnz",
    }
    prev_name: str | None = None
    sum_dense = 0
    sum_proc = 0
    max_rel_q = Fraction(0)

    for idx, t in enumerate(tensors):
        if not isinstance(t, dict) or set(t.keys()) != t_keys:
            raise AuditError(f"Malformed tensor record at index {idx}.")
        t_name = t["name"]
        if not isinstance(t_name, str) or not t_name.strip():
            raise AuditError(f"Invalid tensor name at index {idx}.")
        if prev_name is not None and not (prev_name < t_name):
            raise AuditError("tensors must be strictly sorted by unique name.")
        prev_name = t_name
        kind = t["kind"]
        if kind not in ("structural_2d", "dense_vector"):
            raise AuditError(f"Unsupported tensor kind {kind!r} for {t_name!r}.")
        shape = t["shape"]
        if not isinstance(shape, list) or not shape:
            raise AuditError(f"shape must be non-empty list for {t_name!r}.")
        prod = 1
        for d in shape:
            prod *= _req_int(d, f"tensors[{t_name}].shape[]", 1)
        has_diag = t["has_diag"]
        if not isinstance(has_diag, bool):
            raise AuditError(f"has_diag must be boolean for {t_name!r}.")
        orbit_len = _req_int(t["orbit_len"], f"tensors[{t_name}].orbit_len", 0)
        rank = _req_int(t["rank"], f"tensors[{t_name}].rank", 0)
        sparse_nnz = _req_int(t["sparse_nnz"], f"tensors[{t_name}].sparse_nnz", 0)
        t_dense = _req_int(t["dense_bytes"], f"tensors[{t_name}].dense_bytes", 1)
        t_proc = _req_int(t["procedural_bytes"], f"tensors[{t_name}].procedural_bytes", 0)
        f_num = _req_int(t["frob_err_num"], f"tensors[{t_name}].frob_err_num", 0)
        f_den = _req_int(t["frob_err_den"], f"tensors[{t_name}].frob_err_den", 1)
        r_num = _req_int(t["rel_frob_err_num"], f"tensors[{t_name}].rel_frob_err_num", 0)
        r_den = _req_int(t["rel_frob_err_den"], f"tensors[{t_name}].rel_frob_err_den", 1)
        _require_sha256_hex(t["factor_digest"], f"tensors[{t_name}].factor_digest")

        if t_dense != 4 * prod:
            raise AuditError(f"dense_bytes mismatch for {t_name!r}: {t_dense} != {4 * prod}.")
        if kind == "structural_2d":
            if len(shape) != 2:
                raise AuditError(f"structural_2d tensor {t_name!r} must have 2D shape.")
            rows, cols = shape[0], shape[1]
            if rank > min(rows, cols) or sparse_nnz > rows * cols:
                raise AuditError(f"Invalid rank/sparse_nnz bounds for {t_name!r}.")
            exp_proc = (4 * min(rows, cols) if has_diag else 0) + 4 * orbit_len + 4 * rank * (rows + cols) + 12 * sparse_nnz
            if t_proc != exp_proc:
                raise AuditError(f"procedural_bytes mismatch for {t_name!r}: {t_proc} != {exp_proc}.")
        else:
            if has_diag or orbit_len != 0 or rank != 0 or sparse_nnz != 0 or f_num != 0 or r_num != 0:
                raise AuditError(f"dense_vector tensor {t_name!r} must have zero structural/error params.")
            if t_proc != t_dense:
                raise AuditError(f"dense_vector procedural_bytes must equal dense_bytes for {t_name!r}.")
        if mode == "procedural_seed" and (f_num != 0 or r_num != 0):
            raise AuditError(f"procedural_seed genome tensor {t_name!r} must have exact 0 error.")
        if (f_num == 0) != (r_num == 0):
            raise AuditError(
                f"Inconsistent Frobenius error for {t_name!r}: frob_err_num==0 iff rel_frob_err_num==0."
            )
        _ = f_den  # validated positive int
        q_rel = Fraction(r_num, r_den)
        max_rel_q = max(max_rel_q, q_rel)
        sum_dense += t_dense
        sum_proc += t_proc

    if sum_dense != decl_dense or sum_proc != decl_proc:
        raise AuditError("Total dense/procedural byte sums do not match tensor records.")
    if Fraction(decl_max_num, decl_max_den) != max_rel_q:
        raise AuditError("max_rel_frob_error exact rational does not equal max across tensors.")

    body = {k: v for k, v in bundle.items() if k != "genome_digest"}
    exp_dg = domain_digest("vl.procedural-model-genome.v1", body)
    if decl_dg != exp_dg:
        raise AuditError("ProceduralModelGenome genome_digest mismatch.")
    d_num = decl_dense * 10000
    q_ratio, rem_ratio = divmod(d_num, decl_proc)
    twice_rem = rem_ratio * 2
    if twice_rem > decl_proc or (twice_rem == decl_proc and (q_ratio & 1) == 1):
        q_ratio += 1
    return {
        "compression_ratio": q_ratio / 10000,
        "genome_digest": exp_dg,
        "model_id": model_id,
        "status": "PASS",
        "synthesis_mode": mode,
        "tensor_count": len(tensors),
    }


_CAPSULE_ANCHOR_SCOPES: frozenset[str] = frozenset(
    {"COMPLETE", "PARTIAL_CAPTURE", "OBSERVED_RANGE", "VERIFIED_RANGE", "SYNTHETIC"}
)
_CAPSULE_STREAM_MODALITIES: frozenset[str] = frozenset(
    {"bytes", "text", "json", "html", "table", "http", "rv32_code"}
)
_CAPSULE_STREAM_ROUTES: frozenset[str] = frozenset({"WARMUP", "ROUTINE", "INSPECT", "NOVEL"})
_CAPSULE_JUMPABLE: frozenset[str] = frozenset(
    {
        "lcg_mod",
        "cubic_shear_u32",
        "affine_z32",
        "gf2_affine",
        "carleman_fp",
        "rv32_block_z32",
        "rv32_block_gf2",
    }
)
_CAPSULE_ALL: frozenset[str] = _CAPSULE_JUMPABLE | frozenset(
    {"stream_observer", "external_window", "procedural_operator", "gtns_container", "vdnat_strand"}
)
_CAPSULE_VALID_SEAL_TAGS: frozenset[str] = frozenset(
    {"istar8_2i_u64", "sl2_z32_lane8", "arx_involution_u32x8", "vl_holonomy_envelope_v1"}
)
_CAPSULE_UINT_RE = re.compile(r"\A(?:0|[1-9][0-9]{0,20})\Z")


def _has_exact_keys(obj: Any, expected: set[str]) -> bool:
    return isinstance(obj, Mapping) and set(obj.keys()) == expected


def audit_key_state_capsule(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently audit a `vl.key-state-capsule.v1` universal key-state capsule."""
    expected_keys = {
        "capsule_digest",
        "capsule_id",
        "epistemic_status",
        "external_anchors",
        "intention_scope",
        "law",
        "local_memory_budget",
        "observable_time",
        "parent_capsule_digest",
        "schema",
        "state",
        "substrate",
    }
    if not _has_exact_keys(bundle, expected_keys):
        raise AuditError("KeyStateCapsule missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.key-state-capsule.v1":
        raise AuditError("Invalid KeyStateCapsule schema.")
    cid = bundle["capsule_id"]
    if type(cid) is not str or not cid.strip():
        raise AuditError("KeyStateCapsule capsule_id must be a non-empty string.")
    intent = bundle["intention_scope"]
    if type(intent) is not str or not intent.strip():
        raise AuditError("KeyStateCapsule intention_scope must be a non-empty string.")
    decl_dg = _require_sha256_hex(bundle["capsule_digest"], "capsule_digest")
    parent_dg = bundle["parent_capsule_digest"]
    if parent_dg is not None:
        _require_sha256_hex(parent_dg, "parent_capsule_digest")

    substrate = bundle["substrate"]
    ep = bundle["epistemic_status"]
    if substrate not in _CAPSULE_ALL:
        raise AuditError(f"Unsupported KeyStateCapsule substrate {substrate!r}.")
    if substrate in _CAPSULE_JUMPABLE:
        if ep != "certified_ground":
            raise AuditError(f"Jumpable capsule substrate {substrate!r} requires certified_ground.")
    elif ep not in ("certified_ground", "observed"):
        raise AuditError(f"Refused epistemic_status {ep!r} on KeyStateCapsule.")

    def _req_i(val: Any, label: str, lo: int | None = None, hi: int | None = None) -> int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise AuditError(f"{label} must be an integer (not bool).")
        if abs(val) > MAX_SAFE_INTEGER:
            raise AuditError(f"{label} exceeds safe integer range.")
        if lo is not None and val < lo:
            raise AuditError(f"{label} must be >= {lo}.")
        if hi is not None and val > hi:
            raise AuditError(f"{label} must be <= {hi}.")
        return val

    def _req_u64_dec(val: Any, label: str) -> int:
        if type(val) is not str or _CAPSULE_UINT_RE.fullmatch(val) is None:
            raise AuditError(f"{label} must be a canonical non-negative decimal string.")
        iv = int(val, 10)
        if not (0 <= iv <= (1 << 64) - 1):
            raise AuditError(f"{label} out of uint64 bounds.")
        return iv

    ot = bundle["observable_time"]
    if not _has_exact_keys(ot, {"clock_id", "origin", "stride", "tick"}):
        raise AuditError("Malformed observable_time coordinate frame.")
    if type(ot["clock_id"]) is not str or not ot["clock_id"].strip():
        raise AuditError("observable_time.clock_id must be a non-empty string.")
    origin = _req_i(ot["origin"], "observable_time.origin")
    stride = _req_i(ot["stride"], "observable_time.stride", 1)
    tick = _req_i(ot["tick"], "observable_time.tick")
    if (tick - origin) % stride != 0:
        raise AuditError("observable_time tick violates (origin, stride) coordinate frame.")

    lmb = bundle["local_memory_budget"]
    if not _has_exact_keys(lmb, {"max_local_bytes", "resident_bytes"}):
        raise AuditError("Malformed local_memory_budget.")
    max_b = _req_i(lmb["max_local_bytes"], "local_memory_budget.max_local_bytes", 1)
    res_b = _req_i(lmb["resident_bytes"], "local_memory_budget.resident_bytes", 0, max_b)

    anchors = bundle["external_anchors"]
    if not isinstance(anchors, list):
        raise AuditError("external_anchors must be a list.")
    for idx, anc in enumerate(anchors):
        if not _has_exact_keys(anc, {"length", "offset", "scope", "sha256", "space_id"}):
            raise AuditError(f"Malformed external_anchors[{idx}].")
        if type(anc["space_id"]) is not str or not anc["space_id"].strip():
            raise AuditError(f"Invalid space_id on external_anchors[{idx}].")
        _req_i(anc["offset"], f"external_anchors[{idx}].offset", 0)
        _req_i(anc["length"], f"external_anchors[{idx}].length", 0)
        _require_sha256_hex(anc["sha256"], f"external_anchors[{idx}].sha256")
        if anc["scope"] not in _CAPSULE_ANCHOR_SCOPES:
            raise AuditError(f"Invalid scope on external_anchors[{idx}].")

    st = bundle["state"]
    law = bundle["law"]
    if not isinstance(st, Mapping) or not isinstance(law, Mapping):
        raise AuditError("KeyStateCapsule state and law must be objects.")

    if substrate == "lcg_mod":
        if not _has_exact_keys(st, {"x_dec"}) or not _has_exact_keys(law, {"a_dec", "c_dec", "modulus_dec"}):
            raise AuditError("Malformed lcg_mod capsule state/law.")
        _req_u64_dec(law["a_dec"], "law.a_dec")
        _req_u64_dec(law["c_dec"], "law.c_dec")
        mod = _req_u64_dec(law["modulus_dec"], "law.modulus_dec")
        x = _req_u64_dec(st["x_dec"], "state.x_dec")
        if mod < 2 or x >= mod:
            raise AuditError("lcg_mod requires modulus >= 2 and 0 <= x < modulus.")
    elif substrate == "cubic_shear_u32":
        if not _has_exact_keys(st, {"x"}) or not _has_exact_keys(law, {"k"}):
            raise AuditError("Malformed cubic_shear_u32 capsule state/law.")
        _req_i(st["x"], "state.x", 0, 0xFFFF_FFFF)
        k = _req_i(law["k"], "law.k", 0, 0xFFFF_FFFF)
        if (k & 0xFFFF) != 0:
            raise AuditError("cubic_shear_u32 requires 65536 | k.")
    elif substrate in ("affine_z32", "rv32_block_z32"):
        req_s = {"values"} if substrate == "affine_z32" else {"cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "values"}
        if not _has_exact_keys(st, req_s) or not _has_exact_keys(law, {"dim", "matrix"}):
            raise AuditError(f"Malformed {substrate} capsule state/law.")
        dim = _req_i(law["dim"], "law.dim", 1)
        vals = st["values"]
        mat = law["matrix"]
        if not isinstance(vals, list) or len(vals) != dim:
            raise AuditError("affine_z32 values length mismatch.")
        for v in vals:
            _req_i(v, "state.values[]", 0, 0xFFFF_FFFF)
        if not isinstance(mat, list) or len(mat) != dim:
            raise AuditError("affine_z32 matrix rows mismatch.")
        for row in mat:
            if not isinstance(row, list) or len(row) != dim:
                raise AuditError("affine_z32 matrix cols mismatch.")
            for mv in row:
                _req_i(mv, "law.matrix[][]", 0, 0xFFFF_FFFF)
        if substrate == "rv32_block_z32":
            if dim < 2:
                raise AuditError("rv32_block_z32 requires dim >= 2.")
            _req_i(st["cnt_reg"], "state.cnt_reg", 1, 31)
            _req_i(st["loop_pc"], "state.loop_pc", 0, 0xFFFF_FFFF)
            _req_i(st["trips_remaining"], "state.trips_remaining", 0)
            rids = st["reg_ids"]
            if not isinstance(rids, list) or len(rids) != dim - 1:
                raise AuditError("rv32_block_z32 reg_ids length mismatch.")
            seen_rids: set[int] = set()
            for r in rids:
                ir = _req_i(r, "state.reg_ids[]", 1, 31)
                if ir in seen_rids:
                    raise AuditError("rv32_block_z32 duplicate reg_id.")
                seen_rids.add(ir)
            if vals[-1] != 1:
                raise AuditError("rv32_block_z32 homogeneous coordinate must be 1.")
    elif substrate in ("gf2_affine", "rv32_block_gf2"):
        req_s = {"words_dec"} if substrate == "gf2_affine" else {"cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "words_dec"}
        if not _has_exact_keys(st, req_s) or not _has_exact_keys(law, {"a_cols_hex", "b_words_dec", "n_words"}):
            raise AuditError(f"Malformed {substrate} capsule state/law.")
        nw = _req_i(law["n_words"], "law.n_words", 1)
        words = st["words_dec"]
        bw = law["b_words_dec"]
        if not isinstance(words, list) or len(words) != nw or not isinstance(bw, list) or len(bw) != nw:
            raise AuditError("gf2_affine words length mismatch.")
        for w in words:
            _req_u64_dec(w, "state.words_dec[]")
        for w in bw:
            _req_u64_dec(w, "law.b_words_dec[]")
        ah = law["a_cols_hex"]
        exp_hex = 2 * 8 * 64 * nw * nw
        if type(ah) is not str or len(ah) != exp_hex or ah != ah.lower():
            raise AuditError("gf2_affine a_cols_hex invalid length/case.")
        try:
            bytes.fromhex(ah)
        except ValueError as exc:
            raise AuditError("gf2_affine a_cols_hex invalid hex.") from exc
        if substrate == "rv32_block_gf2":
            _req_i(st["cnt_reg"], "state.cnt_reg", 1, 31)
            _req_i(st["loop_pc"], "state.loop_pc", 0, 0xFFFF_FFFF)
            _req_i(st["trips_remaining"], "state.trips_remaining", 0)
            rids = st["reg_ids"]
            if not isinstance(rids, list) or not (1 <= len(rids) <= 31):
                raise AuditError("rv32_block_gf2 reg_ids invalid.")
            if len(rids) * 32 > 64 * nw:
                raise AuditError("rv32_block_gf2 reg_ids exceed 64 * n_words bits.")
            seen_rids_gf2: set[int] = set()
            for r in rids:
                ir = _req_i(r, "state.reg_ids[]", 1, 31)
                if ir in seen_rids_gf2:
                    raise AuditError("rv32_block_gf2 duplicate reg_id.")
                seen_rids_gf2.add(ir)
    elif substrate == "carleman_fp":
        if not _has_exact_keys(st, {"values"}) or not _has_exact_keys(law, {"dim", "matrix", "modulus_p"}):
            raise AuditError("Malformed carleman_fp capsule state/law.")
        dim = _req_i(law["dim"], "law.dim", 1)
        mod_p = _req_i(law["modulus_p"], "law.modulus_p", 2, 0x7FFF_FFFF)
        if not _is_prime_int(mod_p):
            raise AuditError("carleman_fp law.modulus_p must be prime.")
        vals = st["values"]
        mat = law["matrix"]
        if not isinstance(vals, list) or len(vals) != dim:
            raise AuditError("carleman_fp values length mismatch.")
        for v in vals:
            _req_i(v, "state.values[]", 0, mod_p - 1)
        if not isinstance(mat, list) or len(mat) != dim:
            raise AuditError("carleman_fp matrix rows mismatch.")
        for row in mat:
            if not isinstance(row, list) or len(row) != dim:
                raise AuditError("carleman_fp matrix cols mismatch.")
            for mv in row:
                _req_i(mv, "law.matrix[][]", 0, mod_p - 1)
    elif substrate == "stream_observer":
        req_s = {"byte_offset", "last_modality", "last_route", "sequence", "state_digest", "window_digest"}
        req_l = {"dimension", "inspect_count", "law_hits", "novel_count", "routine_count", "stream_id", "window_size"}
        if not _has_exact_keys(st, req_s) or not _has_exact_keys(law, req_l):
            raise AuditError("Malformed stream_observer capsule state/law.")
        _req_i(st["byte_offset"], "state.byte_offset", 0)
        seq = _req_i(st["sequence"], "state.sequence", 0)
        if type(st["last_modality"]) is not str or st["last_modality"] not in _CAPSULE_STREAM_MODALITIES:
            raise AuditError("Invalid stream_observer last_modality.")
        if type(st["last_route"]) is not str or st["last_route"] not in _CAPSULE_STREAM_ROUTES:
            raise AuditError("Invalid stream_observer last_route.")
        _require_sha256_hex(st["state_digest"], "state.state_digest")
        _require_sha256_hex(st["window_digest"], "state.window_digest")
        if type(law["stream_id"]) is not str or not law["stream_id"].strip():
            raise AuditError("Invalid stream_observer stream_id.")
        _req_i(law["dimension"], "law.dimension", 1)
        _req_i(law["window_size"], "law.window_size", 1)
        ins_c = _req_i(law["inspect_count"], "law.inspect_count", 0)
        law_h = _req_i(law["law_hits"], "law.law_hits", 0)
        nov_c = _req_i(law["novel_count"], "law.novel_count", 0)
        rou_c = _req_i(law["routine_count"], "law.routine_count", 0)
        if rou_c + ins_c + nov_c > seq or law_h > seq:
            raise AuditError("stream_observer counters exceed sequence.")
    elif substrate == "external_window":
        if not _has_exact_keys(st, {"length", "offset", "space_id", "window_sha256"}) or not _has_exact_keys(
            law, {"locator", "total_external_bytes"}
        ):
            raise AuditError("Malformed external_window capsule state/law.")
        if type(st["space_id"]) is not str or not st["space_id"].strip():
            raise AuditError("Invalid external_window space_id.")
        if type(law["locator"]) is not str or not law["locator"].strip():
            raise AuditError("Invalid external_window locator.")
        off = _req_i(st["offset"], "state.offset", 0)
        ln = _req_i(st["length"], "state.length", 0)
        tot = _req_i(law["total_external_bytes"], "law.total_external_bytes", 0)
        _require_sha256_hex(st["window_sha256"], "state.window_sha256")
        if off + ln > tot:
            raise AuditError("external_window exceeds total_external_bytes.")
    elif substrate == "procedural_operator":
        req_l = {
            "compression_ratio_den",
            "compression_ratio_num",
            "genome_digest",
            "model_id",
            "synthesis_mode",
            "tensor_count",
        }
        if not _has_exact_keys(st, {"position", "state_digest"}) or not _has_exact_keys(law, req_l):
            raise AuditError("Malformed procedural_operator capsule state/law.")
        _req_i(st["position"], "state.position", 0)
        if type(law["model_id"]) is not str or not law["model_id"].strip():
            raise AuditError("Invalid procedural_operator model_id.")
        if type(law["synthesis_mode"]) is not str or not law["synthesis_mode"].strip():
            raise AuditError("Invalid procedural_operator synthesis_mode.")
        _require_sha256_hex(st["state_digest"], "state.state_digest")
        _require_sha256_hex(law["genome_digest"], "law.genome_digest")
        _req_i(law["compression_ratio_num"], "law.compression_ratio_num", 1)
        _req_i(law["compression_ratio_den"], "law.compression_ratio_den", 1)
        _req_i(law["tensor_count"], "law.tensor_count", 1)
    elif substrate == "vdnat_strand":
        req_s = {"atp_used", "conflict_h1", "k3_status", "lineage_hi32", "lineage_lo32", "state_digest"}
        req_l = {"profile", "seal_tag", "strand_length", "strand_sha256"}
        if not _has_exact_keys(st, req_s) or not _has_exact_keys(law, req_l):
            raise AuditError("Malformed vdnat_strand capsule state/law.")
        _req_i(st["atp_used"], "state.atp_used", 0)
        _req_i(st["lineage_hi32"], "state.lineage_hi32", 0, 0xFFFF_FFFF)
        _req_i(st["lineage_lo32"], "state.lineage_lo32", 0, 0xFFFF_FFFF)
        if type(st["conflict_h1"]) is not bool:
            raise AuditError("vdnat_strand state.conflict_h1 must be a strict bool.")
        if st["k3_status"] not in ("false", "unknown", "true"):
            raise AuditError("vdnat_strand state.k3_status must be 'false'|'unknown'|'true'.")
        if st["conflict_h1"] and st["k3_status"] != "unknown":
            raise AuditError("vdnat_strand conflict_h1=True requires k3_status='unknown'.")
        _require_sha256_hex(st["state_digest"], "state.state_digest")
        if law["profile"] not in ("A", "B", "C"):
            raise AuditError("vdnat_strand law.profile must be 'A'|'B'|'C'.")
        if law["seal_tag"] not in _CAPSULE_VALID_SEAL_TAGS:
            raise AuditError(f"vdnat_strand law.seal_tag {law['seal_tag']!r} not in canonical seal tags.")
        _req_i(law["strand_length"], "law.strand_length", 1)
        _require_sha256_hex(law["strand_sha256"], "law.strand_sha256")
    elif substrate == "gtns_container":
        req_s = {"conflict_h1", "k3_status", "rho_ppm", "state_digest"}
        req_l = {"codec_profile", "container_version", "five_adic_bucket", "seal_tag", "triple_seal_digest"}
        if not _has_exact_keys(st, req_s) or not _has_exact_keys(law, req_l):
            raise AuditError("Malformed gtns_container capsule state/law.")
        _req_i(st["rho_ppm"], "state.rho_ppm", 0)
        if type(st["conflict_h1"]) is not bool:
            raise AuditError("gtns_container state.conflict_h1 must be a strict bool.")
        if st["k3_status"] not in ("false", "unknown", "true"):
            raise AuditError("gtns_container state.k3_status must be 'false'|'unknown'|'true'.")
        if st["conflict_h1"] and st["k3_status"] != "unknown":
            raise AuditError("gtns_container conflict_h1=True requires k3_status='unknown'.")
        _require_sha256_hex(st["state_digest"], "state.state_digest")
        if type(law["codec_profile"]) is not str or not law["codec_profile"].strip():
            raise AuditError("Invalid gtns_container law.codec_profile.")
        if type(law["container_version"]) is not str or not law["container_version"].strip():
            raise AuditError("Invalid gtns_container law.container_version.")
        _req_i(law["five_adic_bucket"], "law.five_adic_bucket", 0, 24)
        if law["seal_tag"] not in _CAPSULE_VALID_SEAL_TAGS:
            raise AuditError(f"gtns_container law.seal_tag {law['seal_tag']!r} not in canonical seal tags.")
        _require_sha256_hex(law["triple_seal_digest"], "law.triple_seal_digest")

    body = {k: v for k, v in bundle.items() if k != "capsule_digest"}
    exp_dg = domain_digest("vl.key-state-capsule.v1", body)
    if decl_dg != exp_dg:
        raise AuditError("KeyStateCapsule capsule_digest mismatch.")
    return {
        "capsule_digest": exp_dg,
        "capsule_id": cid,
        "resident_bytes": res_b,
        "status": "PASS",
        "substrate": substrate,
        "tick": tick,
    }


_PATH_HOP_ROLES: frozenset[str] = frozenset({"l2_carrier", "l3_transform", "relay_compute"})


def audit_path_compute_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently audit a `vl.path-compute-receipt.v1` multi-hop active path-compute chain."""
    expected_keys = {
        "external_bytes_total",
        "final_hop_digest",
        "final_output_digest",
        "hops",
        "local_bytes_received",
        "pipeline_id",
        "receipt_digest",
        "schema",
    }
    if not _has_exact_keys(bundle, expected_keys):
        raise AuditError("PathComputeReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.path-compute-receipt.v1":
        raise AuditError("Invalid PathComputeReceipt schema.")
    pid = bundle["pipeline_id"]
    if type(pid) is not str or not pid.strip():
        raise AuditError("PathComputeReceipt pipeline_id must be non-empty string.")
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    decl_fhdg = _require_sha256_hex(bundle["final_hop_digest"], "final_hop_digest")
    decl_fodg = _require_sha256_hex(bundle["final_output_digest"], "final_output_digest")

    def _req_i(val: Any, label: str, lo: int | None = None, hi: int | None = None) -> int:
        if isinstance(val, bool) or not isinstance(val, int) or abs(val) > MAX_SAFE_INTEGER:
            raise AuditError(f"{label} must be a safe integer (not bool).")
        if lo is not None and val < lo:
            raise AuditError(f"{label} must be >= {lo}.")
        if hi is not None and val > hi:
            raise AuditError(f"{label} must be <= {hi}.")
        return val

    decl_ext = _req_i(bundle["external_bytes_total"], "external_bytes_total", 0)
    decl_rx = _req_i(bundle["local_bytes_received"], "local_bytes_received", 0)

    hops = bundle["hops"]
    if not isinstance(hops, list) or not hops:
        raise AuditError("PathComputeReceipt hops must be a non-empty list.")

    hop_keys = {
        "delta_ttl",
        "emitted_bytes",
        "external_bytes_scanned",
        "hop_digest",
        "hop_id",
        "hop_index",
        "input_digest",
        "op",
        "output_digest",
        "prev_hop_digest",
        "role",
    }
    prev_hop_dg = GENESIS_DIGEST
    prev_out_dg: str | None = None
    sum_ext = 0

    for idx, hop in enumerate(hops):
        if not _has_exact_keys(hop, hop_keys):
            raise AuditError(f"PathComputeReceipt hop {idx} missing or unexpected keys.")
        hidx = _req_i(hop["hop_index"], f"hops[{idx}].hop_index", 0)
        if hidx != idx:
            raise AuditError(f"PathComputeReceipt hop {idx} non-sequential hop_index={hidx}.")
        if type(hop["hop_id"]) is not str or not hop["hop_id"].strip():
            raise AuditError(f"PathComputeReceipt hop {idx} hop_id invalid.")
        if type(hop["op"]) is not str or not hop["op"].strip():
            raise AuditError(f"PathComputeReceipt hop {idx} op invalid.")
        role = hop["role"]
        if role not in _PATH_HOP_ROLES:
            raise AuditError(f"PathComputeReceipt hop {idx} invalid role {role!r}.")
        d_ttl = hop["delta_ttl"]
        if d_ttl is not None:
            d_ttl = _req_i(d_ttl, f"hops[{idx}].delta_ttl", -255, 255)
        if role == "l2_carrier" and d_ttl != 0:
            raise AuditError(f"Hop {idx} role='l2_carrier' requires delta_ttl == 0.")
        if role == "l3_transform" and (d_ttl is None or d_ttl >= 0):
            raise AuditError(f"Hop {idx} role='l3_transform' requires delta_ttl < 0.")
        if role == "relay_compute" and d_ttl is not None and d_ttl > 0:
            raise AuditError(f"Hop {idx} role='relay_compute' forbids positive delta_ttl.")

        ext_b = _req_i(hop["external_bytes_scanned"], f"hops[{idx}].external_bytes_scanned", 0)
        emit_b = _req_i(hop["emitted_bytes"], f"hops[{idx}].emitted_bytes", 0)
        in_dg = _require_sha256_hex(hop["input_digest"], f"hops[{idx}].input_digest")
        out_dg = _require_sha256_hex(hop["output_digest"], f"hops[{idx}].output_digest")
        p_dg = _require_sha256_hex(hop["prev_hop_digest"], f"hops[{idx}].prev_hop_digest")
        h_dg = _require_sha256_hex(hop["hop_digest"], f"hops[{idx}].hop_digest")
        if p_dg != prev_hop_dg:
            raise AuditError(f"Hop {idx} prev_hop_digest breaks continuity chain.")
        if prev_out_dg is not None and in_dg != prev_out_dg:
            raise AuditError(f"Hop {idx} input_digest disagrees with previous hop output_digest.")
        hop_body = {k: v for k, v in hop.items() if k != "hop_digest"}
        exp_hdg = domain_digest("vl.path-hop.v1", hop_body)
        if h_dg != exp_hdg:
            raise AuditError(f"Hop {idx} hop_digest mismatch.")

        sum_ext += ext_b
        prev_hop_dg = exp_hdg
        prev_out_dg = out_dg
        _ = emit_b

    if sum_ext != decl_ext:
        raise AuditError("external_bytes_total does not match sum of hop scans.")
    if int(hops[-1]["emitted_bytes"]) != decl_rx:
        raise AuditError("local_bytes_received does not match final hop emitted_bytes.")
    if decl_fhdg != prev_hop_dg or decl_fodg != prev_out_dg:
        raise AuditError("final_hop_digest or final_output_digest mismatch.")

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.path-compute-receipt.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("PathComputeReceipt receipt_digest mismatch.")
    return {
        "external_bytes_total": sum_ext,
        "hops_verified": len(hops),
        "local_bytes_received": decl_rx,
        "pipeline_id": pid,
        "receipt_digest": exp_rdg,
        "status": "PASS",
    }


# ============================================================================
# 7D. Stage 11 Standalone Auditors (`vl.gcpu-relay.v1`,
#     `vl.workspace-coherence.v1`, `vl.hardware-realizer.v1`)
# ============================================================================

_GCPU_RELAY_DIRECTIONS: frozenset[str] = frozenset(
    {"vlkc_to_vl1", "vl1_to_vlkc", "vl1_step_roundtrip", "workspace_path_hop"}
)
_COHERENCE_SOURCE_MODES: frozenset[str] = frozenset({"live_readonly", "offline_fixture"})
_HARDWARE_BACKEND_MODES: frozenset[str] = frozenset({"wsl", "native"})
_EXACT_POS_RAT_RE = re.compile(r"\A[1-9][0-9]*(?:/[1-9][0-9]*)?\Z")


def _req_stage11_int(val: Any, label: str, lo: int | None = None, hi: int | None = None) -> int:
    if type(val) is not int or abs(val) > MAX_SAFE_INTEGER:
        raise AuditError(f"{label} must be a safe integer (not bool).")
    if lo is not None and val < lo:
        raise AuditError(f"{label} must be >= {lo}, got {val}.")
    if hi is not None and val > hi:
        raise AuditError(f"{label} must be <= {hi}, got {val}.")
    return val


def audit_gcpu_relay_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify `vl.gcpu-relay.v1`: G-CPU <-> VL-E bidirectional transport receipt with bounded RAM."""
    if not isinstance(bundle, Mapping):
        raise AuditError("GcpuRelayReceipt must be a JSON object.")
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
    if set(bundle.keys()) != expected_keys:
        raise AuditError("GcpuRelayReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.gcpu-relay.v1":
        raise AuditError("Invalid GcpuRelayReceipt schema.")
    relay_id = bundle["relay_id"]
    if type(relay_id) is not str or not relay_id.strip():
        raise AuditError("GcpuRelayReceipt relay_id must be a non-empty string.")
    direction = bundle["direction"]
    if type(direction) is not str or direction not in _GCPU_RELAY_DIRECTIONS:
        raise AuditError(f"GcpuRelayReceipt unsupported direction {direction!r}.")
    interp = bundle["interpreter_used"]
    if type(interp) is not str or not interp.strip():
        raise AuditError("GcpuRelayReceipt interpreter_used must be a non-empty string.")
    if type(bundle["signed_verified"]) is not bool:
        raise AuditError("GcpuRelayReceipt signed_verified must be a boolean.")

    _req_stage11_int(bundle["delta_steps"], "delta_steps")
    hop_count = _req_stage11_int(bundle["hop_count"], "hop_count", lo=1)
    max_local = _req_stage11_int(bundle["max_local_bytes"], "max_local_bytes", lo=1)
    peak_res = _req_stage11_int(bundle["peak_resident_bytes"], "peak_resident_bytes", lo=0, hi=max_local)

    for df in ("input_vl1_digest", "output_vl1_digest", "input_vlkc_digest", "output_vlkc_digest"):
        _require_sha256_hex(bundle[df], df)
    wire_sha = bundle["vlkc_wire_sha256"]
    if wire_sha is not None:
        _require_sha256_hex(wire_sha, "vlkc_wire_sha256")
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")

    anchors = bundle["workspace_anchors"]
    if not isinstance(anchors, list):
        raise AuditError("GcpuRelayReceipt workspace_anchors must be a list.")
    anchor_keys = {"length", "locator", "offset", "sha256", "space_id"}
    for idx, anc in enumerate(anchors):
        if not isinstance(anc, Mapping) or set(anc.keys()) != anchor_keys:
            raise AuditError(f"GcpuRelayReceipt workspace_anchors[{idx}] invalid keys.")
        if type(anc["space_id"]) is not str or not anc["space_id"].strip():
            raise AuditError(f"workspace_anchors[{idx}].space_id must be non-empty string.")
        if type(anc["locator"]) is not str or not anc["locator"].strip():
            raise AuditError(f"workspace_anchors[{idx}].locator must be non-empty string.")
        _req_stage11_int(anc["offset"], f"workspace_anchors[{idx}].offset", lo=0)
        _req_stage11_int(anc["length"], f"workspace_anchors[{idx}].length", lo=0)
        _require_sha256_hex(anc["sha256"], f"workspace_anchors[{idx}].sha256")

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.gcpu-relay.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("GcpuRelayReceipt receipt_digest mismatch.")
    return {
        "direction": direction,
        "hop_count": hop_count,
        "peak_resident_bytes": peak_res,
        "receipt_digest": exp_rdg,
        "relay_id": relay_id,
        "status": "PASS",
    }


def audit_workspace_coherence_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify `vl.workspace-coherence.v1`: cross-cloud exact-Q CellularSheaf coherence receipt."""
    if not isinstance(bundle, Mapping):
        raise AuditError("WorkspaceCoherenceReceipt must be a JSON object.")
    expected_keys = {
        "coalesce_plan",
        "coherent",
        "constraint_count",
        "h1_obstruction_count",
        "integrity_alu_verdict",
        "local_git_heads",
        "missing_registry_tabs",
        "obstructions",
        "quarantined_surfaces",
        "receipt_digest",
        "registry_tab_count",
        "schema",
        "sheaf_bundle",
        "source_mode",
        "stale_clock_actor_count",
        "surface_count",
        "surfaces",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("WorkspaceCoherenceReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.workspace-coherence.v1":
        raise AuditError("Invalid WorkspaceCoherenceReceipt schema.")
    source_mode = bundle["source_mode"]
    if type(source_mode) is not str or source_mode not in _COHERENCE_SOURCE_MODES:
        raise AuditError(f"Unsupported source_mode {source_mode!r}.")
    coherent = bundle["coherent"]
    if type(coherent) is not bool:
        raise AuditError("coherent must be a boolean.")
    if type(bundle["integrity_alu_verdict"]) is not str:
        raise AuditError("integrity_alu_verdict must be a string.")

    surface_count = _req_stage11_int(bundle["surface_count"], "surface_count", lo=0)
    constraint_count = _req_stage11_int(bundle["constraint_count"], "constraint_count", lo=0)
    h1_count = _req_stage11_int(bundle["h1_obstruction_count"], "h1_obstruction_count", lo=0)
    _req_stage11_int(bundle["registry_tab_count"], "registry_tab_count", lo=0)
    _req_stage11_int(bundle["stale_clock_actor_count"], "stale_clock_actor_count", lo=0)
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")

    for list_field in ("missing_registry_tabs", "quarantined_surfaces"):
        vals = bundle[list_field]
        if not isinstance(vals, list) or not all(type(x) is str for x in vals):
            raise AuditError(f"{list_field} must be a list of strings.")

    git_heads = bundle["local_git_heads"]
    if not isinstance(git_heads, Mapping) or not all(
        type(k) is str and type(v) is str for k, v in git_heads.items()
    ):
        raise AuditError("local_git_heads must be a mapping of string -> string.")

    surfaces = bundle["surfaces"]
    if not isinstance(surfaces, list) or len(surfaces) != surface_count:
        raise AuditError("surfaces length must equal surface_count.")
    surface_keys = {"detail", "generation", "lamport_tick", "plane", "state_digest", "status", "surface_id"}
    for idx, surf in enumerate(surfaces):
        if not isinstance(surf, Mapping) or set(surf.keys()) != surface_keys:
            raise AuditError(f"surfaces[{idx}] invalid keys.")
        if type(surf["surface_id"]) is not str or not surf["surface_id"].strip():
            raise AuditError(f"surfaces[{idx}].surface_id must be non-empty string.")
        _req_stage11_int(surf["generation"], f"surfaces[{idx}].generation", lo=0)
        _req_stage11_int(surf["lamport_tick"], f"surfaces[{idx}].lamport_tick", lo=0)
        if type(surf["state_digest"]) is not str:
            raise AuditError(f"surfaces[{idx}].state_digest must be a string.")

    obstructions = bundle["obstructions"]
    if not isinstance(obstructions, list) or len(obstructions) != h1_count:
        raise AuditError("obstructions length must equal h1_obstruction_count.")
    obs_keys = {
        "description",
        "dst_generation",
        "dst_state_digest",
        "dst_surface",
        "edge_id",
        "enforce_digest",
        "fredholm_pairing",
        "generation_delta",
        "obstruction_witness_y",
        "src_generation",
        "src_state_digest",
        "src_surface",
    }
    for idx, ob in enumerate(obstructions):
        if not isinstance(ob, Mapping) or set(ob.keys()) != obs_keys:
            raise AuditError(f"obstructions[{idx}] invalid keys.")
        if type(ob["enforce_digest"]) is not bool:
            raise AuditError(f"obstructions[{idx}].enforce_digest must be a boolean.")
        if not isinstance(ob["obstruction_witness_y"], list):
            raise AuditError(f"obstructions[{idx}].obstruction_witness_y must be a list.")

    plan = bundle["coalesce_plan"]
    plan_keys = {
        "missing_registry_tabs",
        "requires_ed25519_signing",
        "step_count",
        "steps",
        "target_generation",
        "unsealed_proposal_count",
        "unsealed_proposals",
    }
    if not isinstance(plan, Mapping) or set(plan.keys()) != plan_keys:
        raise AuditError("coalesce_plan invalid keys.")
    if type(plan["requires_ed25519_signing"]) is not bool:
        raise AuditError("coalesce_plan.requires_ed25519_signing must be a boolean.")
    step_count = _req_stage11_int(plan["step_count"], "coalesce_plan.step_count", lo=0)
    _req_stage11_int(plan["target_generation"], "coalesce_plan.target_generation", lo=0)
    unsealed_cnt = _req_stage11_int(plan["unsealed_proposal_count"], "coalesce_plan.unsealed_proposal_count", lo=0)
    if not isinstance(plan["steps"], list) or len(plan["steps"]) != step_count:
        raise AuditError("coalesce_plan.steps length mismatch.")
    if not isinstance(plan["unsealed_proposals"], list) or len(plan["unsealed_proposals"]) != unsealed_cnt:
        raise AuditError("coalesce_plan.unsealed_proposals length mismatch.")

    # Exact-Q CellularSheaf verification
    sheaf_b = bundle["sheaf_bundle"]
    if not isinstance(sheaf_b, Mapping):
        raise AuditError("sheaf_bundle must be a JSON object.")
    if sheaf_b.get("modulus") is not None:
        raise AuditError("WorkspaceCoherenceReceipt sheaf_bundle must be over exact Q (modulus=null).")
    sheaf_res = audit_sheaf_bundle(sheaf_b)
    if bool(sheaf_res["consistent"]) != coherent:
        raise AuditError("WorkspaceCoherenceReceipt coherent flag disagrees with exact-Q sheaf_bundle.")
    if coherent and h1_count != 0:
        raise AuditError("Coherent receipt cannot declare non-zero h1_obstruction_count.")
    if not coherent and h1_count < 1:
        raise AuditError("Incoherent receipt must declare at least one h1 obstruction.")

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.workspace-coherence.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("WorkspaceCoherenceReceipt receipt_digest mismatch.")
    return {
        "coherent": coherent,
        "constraint_count": constraint_count,
        "h1_obstruction_count": h1_count,
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "surface_count": surface_count,
    }


def audit_hardware_realizer_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify `vl.hardware-realizer.v1`: zero-float RTL & multi-interpreter hardware parity receipt."""
    if not isinstance(bundle, Mapping):
        raise AuditError("HardwareRealizerReceipt must be a JSON object.")
    if bundle.get("schema") != "vl.hardware-realizer.v1":
        raise AuditError("Invalid HardwareRealizerReceipt schema.")
    kind = bundle.get("artifact_kind")
    if kind == "moore_quotient":
        expected_keys = {
            "artifact_kind",
            "backend_mode",
            "bit_identical",
            "compression_ratio",
            "cycles_verified",
            "epistemic_status",
            "interpreters_verified",
            "module_name",
            "quotient_fingerprint",
            "quotient_states",
            "receipt_digest",
            "register_bits",
            "rtl_sha256",
            "schema",
            "source_fingerprint",
            "source_states",
            "substrate",
            "tb_sha256",
            "trace_digest",
            "verified_pairs",
        }
        digest_fields = (
            "quotient_fingerprint",
            "receipt_digest",
            "rtl_sha256",
            "source_fingerprint",
            "tb_sha256",
            "trace_digest",
        )
    elif kind == "vlkc_capsule":
        expected_keys = {
            "artifact_kind",
            "backend_mode",
            "bit_identical",
            "capsule_digest_in",
            "capsule_digest_out",
            "cycles_verified",
            "epistemic_status",
            "interpreters_verified",
            "module_name",
            "receipt_digest",
            "rtl_sha256",
            "schema",
            "steps",
            "substrate",
            "tb_sha256",
            "trace_digest",
            "wire_sha256_out",
        }
        digest_fields = (
            "capsule_digest_in",
            "capsule_digest_out",
            "receipt_digest",
            "rtl_sha256",
            "tb_sha256",
            "trace_digest",
            "wire_sha256_out",
        )
    else:
        raise AuditError(f"Unsupported HardwareRealizerReceipt artifact_kind {kind!r}.")

    if set(bundle.keys()) != expected_keys:
        raise AuditError("HardwareRealizerReceipt missing or unexpected top-level keys.")
    if bundle["backend_mode"] not in _HARDWARE_BACKEND_MODES:
        raise AuditError(f"Invalid backend_mode {bundle['backend_mode']!r}.")
    if bundle["bit_identical"] is not True:
        raise AuditError("HardwareRealizerReceipt bit_identical must be true.")
    if bundle["epistemic_status"] != "certified_ground":
        raise AuditError("HardwareRealizerReceipt epistemic_status must be 'certified_ground'.")
    if type(bundle["module_name"]) is not str or not bundle["module_name"].strip():
        raise AuditError("HardwareRealizerReceipt module_name must be non-empty string.")
    if type(bundle["substrate"]) is not str or not bundle["substrate"].strip():
        raise AuditError("HardwareRealizerReceipt substrate must be non-empty string.")

    interps = bundle["interpreters_verified"]
    if not isinstance(interps, list) or not all(type(x) is str for x in interps):
        raise AuditError("HardwareRealizerReceipt interpreters_verified must be a list of strings.")
    if "verilog_iverilog" not in interps:
        raise AuditError("HardwareRealizerReceipt interpreters_verified must include 'verilog_iverilog'.")

    cycles = _req_stage11_int(bundle["cycles_verified"], "cycles_verified", lo=1)
    for df in digest_fields:
        _require_sha256_hex(bundle[df], df)

    if kind == "moore_quotient":
        src_s = _req_stage11_int(bundle["source_states"], "source_states", lo=1)
        quot_s = _req_stage11_int(bundle["quotient_states"], "quotient_states", lo=1)
        _req_stage11_int(bundle["register_bits"], "register_bits", lo=1)
        _req_stage11_int(bundle["verified_pairs"], "verified_pairs", lo=0)
        cr = bundle["compression_ratio"]
        if type(cr) is not str or _EXACT_POS_RAT_RE.fullmatch(cr) is None:
            raise AuditError("HardwareRealizerReceipt compression_ratio must be a zero-float exact rational string.")
        if Fraction(cr) != Fraction(src_s, quot_s):
            raise AuditError("HardwareRealizerReceipt compression_ratio disagrees with source_states/quotient_states.")
    else:
        steps = _req_stage11_int(bundle["steps"], "steps", lo=0)
        if cycles != steps + 1:
            raise AuditError("HardwareRealizerReceipt cycles_verified must equal steps + 1.")

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.hardware-realizer.v1", body)
    if bundle["receipt_digest"] != exp_rdg:
        raise AuditError("HardwareRealizerReceipt receipt_digest mismatch.")
    return {
        "artifact_kind": kind,
        "cycles_verified": cycles,
        "interpreters_verified": list(interps),
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "substrate": bundle["substrate"],
    }


# ============================================================================
# 7E. Stage 12 Standalone Auditor (`vl.fleet-dispatch.v1`)
# ============================================================================

_FLEET_SOURCE_CHANNELS: frozenset[str] = frozenset(
    {
        "gdrive_mailbox",
        "gsheets_queue",
        "gcalendar_event",
        "gdocs_directive",
        "gmail_inbox",
        "http_daemon",
        "local_file",
    }
)
_FLEET_TASK_KINDS: frozenset[str] = frozenset(
    {
        "vlkc_step",
        "sheaf_audit",
        "verilog_synth",
        "gcpu_hop",
        "agent_build",
        "status_sync",
        "custom_directive",
        "eg2_online_expand",
    }
)
_FLEET_TASK_STATUSES: frozenset[str] = frozenset({"EXECUTED", "DEDUPLICATED", "REFUSED"})
_FLEET_SINK_STATUSES: frozenset[str] = frozenset({"SYNCED", "SKIPPED", "FAILED"})


def audit_fleet_dispatch_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify `vl.fleet-dispatch.v1`: deterministic continuous fleet dispatch receipt."""
    if not isinstance(bundle, Mapping):
        raise AuditError("FleetDispatchReceipt must be a JSON object.")
    expected_keys = {
        "fleet_id",
        "receipt_digest",
        "schema",
        "sink_channels",
        "sink_receipts",
        "source_channels",
        "task_results",
        "tasks_deduplicated",
        "tasks_executed",
        "tasks_ingested",
        "tasks_refused",
        "tick_seq",
        "wal_entry_count",
        "wal_head_digest",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("FleetDispatchReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.fleet-dispatch.v1":
        raise AuditError("Invalid FleetDispatchReceipt schema.")
    fleet_id = bundle["fleet_id"]
    if type(fleet_id) is not str or not fleet_id.strip():
        raise AuditError("FleetDispatchReceipt fleet_id must be a non-empty string.")

    tick_seq = _req_stage11_int(bundle["tick_seq"], "tick_seq", lo=0)
    tasks_ingested = _req_stage11_int(bundle["tasks_ingested"], "tasks_ingested", lo=0)
    tasks_deduplicated = _req_stage11_int(bundle["tasks_deduplicated"], "tasks_deduplicated", lo=0)
    tasks_executed = _req_stage11_int(bundle["tasks_executed"], "tasks_executed", lo=0)
    tasks_refused = _req_stage11_int(bundle["tasks_refused"], "tasks_refused", lo=0)
    wal_entry_count = _req_stage11_int(bundle["wal_entry_count"], "wal_entry_count", lo=0)

    _require_sha256_hex(bundle["wal_head_digest"], "wal_head_digest")
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")

    for ch_field in ("source_channels", "sink_channels"):
        ch_list = bundle[ch_field]
        if not isinstance(ch_list, list) or not all(type(x) is str and x.strip() for x in ch_list):
            raise AuditError(f"FleetDispatchReceipt {ch_field} must be a list of non-empty strings.")
        if ch_list != sorted(ch_list):
            raise AuditError(f"FleetDispatchReceipt {ch_field} must be sorted.")

    task_results = bundle["task_results"]
    if not isinstance(task_results, list):
        raise AuditError("FleetDispatchReceipt task_results must be a list.")
    tr_keys = {"kind", "output_digest", "source_channel", "status", "task_id"}
    cnt_exec = 0
    cnt_dedup = 0
    cnt_ref = 0
    for idx, tr in enumerate(task_results):
        if not isinstance(tr, Mapping) or set(tr.keys()) != tr_keys:
            raise AuditError(f"FleetDispatchReceipt task_results[{idx}] invalid keys.")
        if type(tr["task_id"]) is not str or not tr["task_id"].strip():
            raise AuditError(f"task_results[{idx}].task_id must be a non-empty string.")
        if type(tr["source_channel"]) is not str or tr["source_channel"] not in _FLEET_SOURCE_CHANNELS:
            raise AuditError(f"task_results[{idx}].source_channel invalid: {tr['source_channel']!r}.")
        if type(tr["kind"]) is not str or tr["kind"] not in _FLEET_TASK_KINDS:
            raise AuditError(f"task_results[{idx}].kind invalid: {tr['kind']!r}.")
        st = tr["status"]
        if type(st) is not str or st not in _FLEET_TASK_STATUSES:
            raise AuditError(f"task_results[{idx}].status invalid: {st!r}.")
        _require_sha256_hex(tr["output_digest"], f"task_results[{idx}].output_digest")
        if st == "EXECUTED":
            cnt_exec += 1
        elif st == "DEDUPLICATED":
            cnt_dedup += 1
        else:
            cnt_ref += 1

    if cnt_exec != tasks_executed:
        raise AuditError(f"tasks_executed mismatch: declared {tasks_executed} != counted {cnt_exec}.")
    if cnt_dedup != tasks_deduplicated:
        raise AuditError(f"tasks_deduplicated mismatch: declared {tasks_deduplicated} != counted {cnt_dedup}.")
    if cnt_ref != tasks_refused:
        raise AuditError(f"tasks_refused mismatch: declared {tasks_refused} != counted {cnt_ref}.")
    if tasks_ingested != len(task_results):
        raise AuditError(f"tasks_ingested mismatch: declared {tasks_ingested} != len(task_results) {len(task_results)}.")

    sink_receipts = bundle["sink_receipts"]
    if not isinstance(sink_receipts, list):
        raise AuditError("FleetDispatchReceipt sink_receipts must be a list.")
    sr_keys = {"content_sha256", "sink_channel", "status", "target_ref"}
    for idx, sr in enumerate(sink_receipts):
        if not isinstance(sr, Mapping) or set(sr.keys()) != sr_keys:
            raise AuditError(f"FleetDispatchReceipt sink_receipts[{idx}] invalid keys.")
        if type(sr["sink_channel"]) is not str or not sr["sink_channel"].strip():
            raise AuditError(f"sink_receipts[{idx}].sink_channel must be a non-empty string.")
        if type(sr["target_ref"]) is not str:
            raise AuditError(f"sink_receipts[{idx}].target_ref must be a string.")
        if type(sr["status"]) is not str or sr["status"] not in _FLEET_SINK_STATUSES:
            raise AuditError(f"sink_receipts[{idx}].status invalid: {sr['status']!r}.")
        _require_sha256_hex(sr["content_sha256"], f"sink_receipts[{idx}].content_sha256")

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.fleet-dispatch.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("FleetDispatchReceipt receipt_digest mismatch.")
    return {
        "fleet_id": fleet_id,
        "receipt_digest": exp_rdg,
        "sink_receipts_count": len(sink_receipts),
        "status": "PASS",
        "tasks_deduplicated": tasks_deduplicated,
        "tasks_executed": tasks_executed,
        "tasks_ingested": tasks_ingested,
        "tasks_refused": tasks_refused,
        "tick_seq": tick_seq,
        "wal_entry_count": wal_entry_count,
    }


# ============================================================================
# 7F. Stage 13 Standalone Auditor (`vl.eg2-fleet-expansion.v1`)
# ============================================================================

_EG2_EXPANSION_KINDS: frozenset[str] = frozenset(
    {
        "rank_growth",
        "mrl_lift",
        "specialist_spawn",
        "wh_superpose",
        "online_lora_train",
    }
)


def audit_eg2_fleet_expansion_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify `vl.eg2-fleet-expansion.v1`: EmbeddingGemma procedural safetensors expansion receipt."""
    if not isinstance(bundle, Mapping):
        raise AuditError("Eg2FleetExpansionReceipt must be a JSON object.")
    expected_keys = {
        "base_header_sha256",
        "expansion_kind",
        "fleet_id",
        "loss_after_ppm",
        "loss_before_ppm",
        "mrl_dims",
        "rank_after",
        "rank_before",
        "receipt_digest",
        "safetensors_bytes",
        "safetensors_sha256",
        "schema",
        "specialist_count_after",
        "specialist_count_before",
        "tensor_count",
        "wh_min_cosine_ppm",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("Eg2FleetExpansionReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.eg2-fleet-expansion.v1":
        raise AuditError("Invalid Eg2FleetExpansionReceipt schema.")

    fleet_id = bundle["fleet_id"]
    if type(fleet_id) is not str or not fleet_id.strip():
        raise AuditError("Eg2FleetExpansionReceipt fleet_id must be a non-empty string.")

    _require_sha256_hex(bundle["base_header_sha256"], "base_header_sha256")
    expansion_kind = bundle["expansion_kind"]
    if type(expansion_kind) is not str or expansion_kind not in _EG2_EXPANSION_KINDS:
        raise AuditError(f"Eg2FleetExpansionReceipt invalid expansion_kind: {expansion_kind!r}.")

    spec_before = _req_stage11_int(bundle["specialist_count_before"], "specialist_count_before", lo=1)
    spec_after = _req_stage11_int(bundle["specialist_count_after"], "specialist_count_after", lo=spec_before)
    rank_before = _req_stage11_int(bundle["rank_before"], "rank_before", lo=1)
    rank_after = _req_stage11_int(bundle["rank_after"], "rank_after", lo=rank_before)

    mrl_dims = bundle["mrl_dims"]
    if not isinstance(mrl_dims, list) or len(mrl_dims) == 0:
        raise AuditError("Eg2FleetExpansionReceipt mrl_dims must be a non-empty list of positive integers.")
    checked_dims: list[int] = []
    for idx, dim in enumerate(mrl_dims):
        checked_dims.append(_req_stage11_int(dim, f"mrl_dims[{idx}]", lo=1))
    if checked_dims != sorted(checked_dims):
        raise AuditError("Eg2FleetExpansionReceipt mrl_dims must be sorted.")

    loss_before_ppm = _req_stage11_int(bundle["loss_before_ppm"], "loss_before_ppm", lo=0)
    loss_after_ppm = _req_stage11_int(bundle["loss_after_ppm"], "loss_after_ppm", lo=0)
    wh_min_cosine_ppm = _req_stage11_int(
        bundle["wh_min_cosine_ppm"], "wh_min_cosine_ppm", lo=0, hi=1_000_000
    )

    st_sha256 = _require_sha256_hex(bundle["safetensors_sha256"], "safetensors_sha256")
    st_bytes = _req_stage11_int(bundle["safetensors_bytes"], "safetensors_bytes", lo=16)
    tensor_count = _req_stage11_int(bundle["tensor_count"], "tensor_count", lo=1)
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.eg2-fleet-expansion.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("Eg2FleetExpansionReceipt receipt_digest mismatch.")
    return {
        "expansion_kind": expansion_kind,
        "fleet_id": fleet_id,
        "loss_after_ppm": loss_after_ppm,
        "loss_before_ppm": loss_before_ppm,
        "rank_after": rank_after,
        "rank_before": rank_before,
        "receipt_digest": exp_rdg,
        "safetensors_bytes": st_bytes,
        "safetensors_sha256": st_sha256,
        "specialist_count_after": spec_after,
        "specialist_count_before": spec_before,
        "status": "PASS",
        "tensor_count": tensor_count,
        "wh_min_cosine_ppm": wh_min_cosine_ppm,
    }


# ============================================================================
# 7G. Stage 14 Standalone Auditor (`vl.fab16m-mesh.v1`)
# ============================================================================

_FAB16M_ADDRESS_SPACE_SIZE: int = 16_777_216
_FAB16M_ALLOWED_REALIZERS: frozenset[str] = frozenset(
    {
        "browser_wasm",
        "node_wasm",
        "rust_native",
        "python_exact",
        "wsl2_loopback",
        "gpu_cuda",
        "gcpu_drive",
        "remote_peer",
    }
)


def audit_fab16m_mesh_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify `vl.fab16m-mesh.v1`: 16,777,216-locus sparse VM conversational mesh receipt."""
    if not isinstance(bundle, Mapping):
        raise AuditError("Fab16mMeshReceipt must be a JSON object.")
    expected_keys = {
        "address_space_size",
        "answer_digest",
        "bit_identical",
        "hot_vm_count",
        "max_hot_vms",
        "merge_order_err_ppm",
        "mesh_id",
        "mrl_coarse_dim",
        "mrl_fine_dim",
        "online_delta_applied",
        "query_digest",
        "realizers_used",
        "receipt_digest",
        "routed_loci",
        "schema",
        "vm_steps_verified",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("Fab16mMeshReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.fab16m-mesh.v1":
        raise AuditError("Invalid Fab16mMeshReceipt schema.")

    mesh_id = bundle["mesh_id"]
    if type(mesh_id) is not str or not mesh_id.strip():
        raise AuditError("Fab16mMeshReceipt mesh_id must be a non-empty string.")

    addr_space = _req_stage11_int(
        bundle["address_space_size"],
        "address_space_size",
        lo=_FAB16M_ADDRESS_SPACE_SIZE,
        hi=_FAB16M_ADDRESS_SPACE_SIZE,
    )

    routed_loci = bundle["routed_loci"]
    if not isinstance(routed_loci, list) or len(routed_loci) == 0:
        raise AuditError("Fab16mMeshReceipt routed_loci must be a non-empty list of integers.")
    checked_loci: list[int] = []
    for idx, loc in enumerate(routed_loci):
        checked_loci.append(
            _req_stage11_int(loc, f"routed_loci[{idx}]", lo=0, hi=_FAB16M_ADDRESS_SPACE_SIZE - 1)
        )
    if checked_loci != sorted(checked_loci):
        raise AuditError("Fab16mMeshReceipt routed_loci must be sorted.")

    hot_vm_count = _req_stage11_int(bundle["hot_vm_count"], "hot_vm_count", lo=1)
    max_hot_vms = _req_stage11_int(bundle["max_hot_vms"], "max_hot_vms", lo=hot_vm_count)

    realizers_used = bundle["realizers_used"]
    if not isinstance(realizers_used, list) or len(realizers_used) == 0:
        raise AuditError("Fab16mMeshReceipt realizers_used must be a non-empty list of strings.")
    for idx, r in enumerate(realizers_used):
        if type(r) is not str or r not in _FAB16M_ALLOWED_REALIZERS:
            raise AuditError(f"Fab16mMeshReceipt realizers_used[{idx}] invalid: {r!r}.")
    if realizers_used != sorted(realizers_used):
        raise AuditError("Fab16mMeshReceipt realizers_used must be sorted.")

    vm_steps_verified = _req_stage11_int(bundle["vm_steps_verified"], "vm_steps_verified", lo=1)

    bit_identical = bundle["bit_identical"]
    if type(bit_identical) is not bool or bit_identical is not True:
        raise AuditError("Fab16mMeshReceipt bit_identical must be true.")

    mrl_coarse_dim = _req_stage11_int(bundle["mrl_coarse_dim"], "mrl_coarse_dim", lo=1)
    mrl_fine_dim = _req_stage11_int(bundle["mrl_fine_dim"], "mrl_fine_dim", lo=mrl_coarse_dim)
    merge_order_err_ppm = _req_stage11_int(
        bundle["merge_order_err_ppm"], "merge_order_err_ppm", lo=0, hi=1000
    )

    online_delta_applied = bundle["online_delta_applied"]
    if type(online_delta_applied) is not bool:
        raise AuditError("Fab16mMeshReceipt online_delta_applied must be a boolean.")

    _require_sha256_hex(bundle["query_digest"], "query_digest")
    _require_sha256_hex(bundle["answer_digest"], "answer_digest")
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.fab16m-mesh.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("Fab16mMeshReceipt receipt_digest mismatch.")

    return {
        "address_space_size": addr_space,
        "bit_identical": True,
        "hot_vm_count": hot_vm_count,
        "max_hot_vms": max_hot_vms,
        "merge_order_err_ppm": merge_order_err_ppm,
        "mesh_id": mesh_id,
        "mrl_coarse_dim": mrl_coarse_dim,
        "mrl_fine_dim": mrl_fine_dim,
        "online_delta_applied": online_delta_applied,
        "realizers_used": list(realizers_used),
        "receipt_digest": exp_rdg,
        "routed_loci_count": len(checked_loci),
        "status": "PASS",
        "vm_steps_verified": vm_steps_verified,
    }


# ============================================================================
# 7H. Stage 15 Standalone Auditor (`vl.vllang-execution.v1`)
# ============================================================================

_VLLANG_ALLOWED_STAGES: frozenset[str] = frozenset({"ground", "locus", "exec", "cert", "lower"})
_VLLANG_ALLOWED_TARGETS: frozenset[str] = frozenset({"vlkc", "wasm", "verilog_rtl"})


def audit_vllang_execution_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify `vl.vllang-execution.v1`: deterministic VL-Lang unified calculus execution receipt."""
    if not isinstance(bundle, Mapping):
        raise AuditError("VllangExecutionReceipt must be a JSON object.")
    expected_keys = {
        "bit_identical",
        "causal_ticks",
        "energy_ratio_ppm",
        "idle_wakes_avoided",
        "lowered_targets",
        "morphogenesis_triggered",
        "output_digest",
        "program_sha256",
        "rank_expanded",
        "receipt_digest",
        "routed_locus_count",
        "schema",
        "sheaf_h1_after",
        "sheaf_h1_before",
        "stages_executed",
        "statement_count",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("VllangExecutionReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.vllang-execution.v1":
        raise AuditError("Invalid VllangExecutionReceipt schema.")

    program_sha256 = _require_sha256_hex(bundle["program_sha256"], "program_sha256")
    statement_count = _req_stage11_int(bundle["statement_count"], "statement_count", lo=1)

    stages_executed = bundle["stages_executed"]
    if not isinstance(stages_executed, list) or len(stages_executed) == 0:
        raise AuditError("VllangExecutionReceipt stages_executed must be a non-empty list of strings.")
    for idx, stg in enumerate(stages_executed):
        if type(stg) is not str or stg not in _VLLANG_ALLOWED_STAGES:
            raise AuditError(f"VllangExecutionReceipt stages_executed[{idx}] invalid: {stg!r}.")

    routed_locus_count = _req_stage11_int(bundle["routed_locus_count"], "routed_locus_count", lo=0)
    sheaf_h1_before = _req_stage11_int(bundle["sheaf_h1_before"], "sheaf_h1_before", lo=0)
    sheaf_h1_after = _req_stage11_int(bundle["sheaf_h1_after"], "sheaf_h1_after", lo=0)

    rank_expanded = bundle["rank_expanded"]
    if type(rank_expanded) is not bool:
        raise AuditError("VllangExecutionReceipt rank_expanded must be a boolean.")

    morphogenesis_triggered = bundle["morphogenesis_triggered"]
    if type(morphogenesis_triggered) is not bool:
        raise AuditError("VllangExecutionReceipt morphogenesis_triggered must be a boolean.")

    lowered_targets = bundle["lowered_targets"]
    if not isinstance(lowered_targets, list):
        raise AuditError("VllangExecutionReceipt lowered_targets must be a list of strings.")
    for idx, tgt in enumerate(lowered_targets):
        if type(tgt) is not str or tgt not in _VLLANG_ALLOWED_TARGETS:
            raise AuditError(f"VllangExecutionReceipt lowered_targets[{idx}] invalid: {tgt!r}.")
    if lowered_targets != sorted(lowered_targets):
        raise AuditError("VllangExecutionReceipt lowered_targets must be sorted.")

    bit_identical = bundle["bit_identical"]
    if type(bit_identical) is not bool or bit_identical is not True:
        raise AuditError("VllangExecutionReceipt bit_identical must be true.")

    causal_ticks = _req_stage11_int(bundle["causal_ticks"], "causal_ticks", lo=0)
    idle_wakes_avoided = _req_stage11_int(bundle["idle_wakes_avoided"], "idle_wakes_avoided", lo=0)
    energy_ratio_ppm = _req_stage11_int(
        bundle["energy_ratio_ppm"], "energy_ratio_ppm", lo=0, hi=1_000_000
    )

    output_digest = _require_sha256_hex(bundle["output_digest"], "output_digest")
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.vllang-execution.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("VllangExecutionReceipt receipt_digest mismatch.")

    return {
        "bit_identical": True,
        "causal_ticks": causal_ticks,
        "energy_ratio_ppm": energy_ratio_ppm,
        "idle_wakes_avoided": idle_wakes_avoided,
        "lowered_targets": list(lowered_targets),
        "morphogenesis_triggered": morphogenesis_triggered,
        "output_digest": output_digest,
        "program_sha256": program_sha256,
        "rank_expanded": rank_expanded,
        "receipt_digest": exp_rdg,
        "routed_locus_count": routed_locus_count,
        "sheaf_h1_after": sheaf_h1_after,
        "sheaf_h1_before": sheaf_h1_before,
        "stages_executed": list(stages_executed),
        "statement_count": statement_count,
        "status": "PASS",
    }


# ============================================================================
# 7I. Stage 16 Standalone Auditors (`vl.workbench-session.v1`,
#     `vl.obstruction-route.v1`)
# ============================================================================

_WORKBENCH_ADMISSION_MODES: frozenset[str] = frozenset(
    {"task_sufficient", "transition_congruent", "refused"}
)
_WORKBENCH_FRESHNESS_POLICIES: frozenset[str] = frozenset({"snapshot", "current"})
_OBSTRUCTION_DOMAIN_KINDS: frozenset[str] = frozenset(
    {"sat_cnf", "csp", "bqp_circuit", "affine_ground"}
)
_OBSTRUCTION_STRATIFICATIONS: frozenset[str] = frozenset(
    {"navigated_p", "quotient_reduced", "obstruction_certified", "indeterminate"}
)
_OBSTRUCTION_VERDICTS: frozenset[str] = frozenset(
    {"SAT", "UNSAT", "EXACT", "OBSTRUCTED", "UNKNOWN"}
)
_OBSTRUCTION_DECISIVE_VERDICTS: frozenset[str] = frozenset(
    {"SAT", "UNSAT", "EXACT", "OBSTRUCTED"}
)


def audit_workbench_session_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify `vl.workbench-session.v1`: crash-safe persistent workbench session receipt."""
    if not isinstance(bundle, Mapping):
        raise AuditError("WorkbenchSessionReceipt must be a JSON object.")
    expected_keys = {
        "admission_mode",
        "calibrator_observations",
        "freshness_policy",
        "implication_edges",
        "journal_frame_count",
        "journal_head_digest",
        "lineage_generation",
        "lineage_verified",
        "mounted_handle_count",
        "operations_committed",
        "operations_published",
        "receipt_digest",
        "schema",
        "session_id",
        "strong_pin_count",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("WorkbenchSessionReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.workbench-session.v1":
        raise AuditError("Invalid WorkbenchSessionReceipt schema.")

    session_id = bundle["session_id"]
    if type(session_id) is not str or not session_id.strip():
        raise AuditError("WorkbenchSessionReceipt session_id must be a non-empty string.")

    lineage_generation = _req_stage11_int(bundle["lineage_generation"], "lineage_generation", lo=0)
    journal_frame_count = _req_stage11_int(bundle["journal_frame_count"], "journal_frame_count", lo=0)
    journal_head_digest = _require_sha256_hex(bundle["journal_head_digest"], "journal_head_digest")

    mounted_handle_count = _req_stage11_int(bundle["mounted_handle_count"], "mounted_handle_count", lo=0)
    strong_pin_count = _req_stage11_int(
        bundle["strong_pin_count"], "strong_pin_count", lo=0, hi=mounted_handle_count
    )

    operations_committed = _req_stage11_int(bundle["operations_committed"], "operations_committed", lo=0)
    operations_published = _req_stage11_int(
        bundle["operations_published"], "operations_published", lo=0, hi=operations_committed
    )

    admission_mode = bundle["admission_mode"]
    if type(admission_mode) is not str or admission_mode not in _WORKBENCH_ADMISSION_MODES:
        raise AuditError(f"WorkbenchSessionReceipt invalid admission_mode: {admission_mode!r}.")

    freshness_policy = bundle["freshness_policy"]
    if type(freshness_policy) is not str or freshness_policy not in _WORKBENCH_FRESHNESS_POLICIES:
        raise AuditError(f"WorkbenchSessionReceipt invalid freshness_policy: {freshness_policy!r}.")

    calibrator_observations = _req_stage11_int(
        bundle["calibrator_observations"], "calibrator_observations", lo=0
    )
    implication_edges = _req_stage11_int(bundle["implication_edges"], "implication_edges", lo=0)

    lineage_verified = bundle["lineage_verified"]
    if type(lineage_verified) is not bool:
        raise AuditError("WorkbenchSessionReceipt lineage_verified must be a boolean.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.workbench-session.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("WorkbenchSessionReceipt receipt_digest mismatch.")

    return {
        "admission_mode": admission_mode,
        "calibrator_observations": calibrator_observations,
        "freshness_policy": freshness_policy,
        "implication_edges": implication_edges,
        "journal_frame_count": journal_frame_count,
        "journal_head_digest": journal_head_digest,
        "lineage_generation": lineage_generation,
        "lineage_verified": lineage_verified,
        "mounted_handle_count": mounted_handle_count,
        "operations_committed": operations_committed,
        "operations_published": operations_published,
        "receipt_digest": exp_rdg,
        "session_id": session_id,
        "status": "PASS",
        "strong_pin_count": strong_pin_count,
    }


def audit_obstruction_route_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify `vl.obstruction-route.v1`: Q* obstruction-to-quotient routing & verification receipt."""
    if not isinstance(bundle, Mapping):
        raise AuditError("ObstructionRouteReceipt must be a JSON object.")
    expected_keys = {
        "calibrator_score_ppm",
        "coupling_order_kappa",
        "domain_kind",
        "global_rank_or_backdoor",
        "independent_verified",
        "local_h1_blind",
        "problem_digest",
        "qstar_promoted",
        "receipt_digest",
        "route_id",
        "schema",
        "solver_backend",
        "source_pin_digest",
        "stratification",
        "verdict",
        "witness_digest",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("ObstructionRouteReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.obstruction-route.v1":
        raise AuditError("Invalid ObstructionRouteReceipt schema.")

    route_id = bundle["route_id"]
    if type(route_id) is not str or not route_id.strip():
        raise AuditError("ObstructionRouteReceipt route_id must be a non-empty string.")

    domain_kind = bundle["domain_kind"]
    if type(domain_kind) is not str or domain_kind not in _OBSTRUCTION_DOMAIN_KINDS:
        raise AuditError(f"ObstructionRouteReceipt invalid domain_kind: {domain_kind!r}.")

    stratification = bundle["stratification"]
    if type(stratification) is not str or stratification not in _OBSTRUCTION_STRATIFICATIONS:
        raise AuditError(f"ObstructionRouteReceipt invalid stratification: {stratification!r}.")

    verdict = bundle["verdict"]
    if type(verdict) is not str or verdict not in _OBSTRUCTION_VERDICTS:
        raise AuditError(f"ObstructionRouteReceipt invalid verdict: {verdict!r}.")

    solver_backend = bundle["solver_backend"]
    if type(solver_backend) is not str or not solver_backend.strip():
        raise AuditError("ObstructionRouteReceipt solver_backend must be a non-empty string.")

    independent_verified = bundle["independent_verified"]
    if type(independent_verified) is not bool:
        raise AuditError("ObstructionRouteReceipt independent_verified must be a boolean.")
    if verdict in _OBSTRUCTION_DECISIVE_VERDICTS and independent_verified is not True:
        raise AuditError(
            f"ObstructionRouteReceipt verdict {verdict!r} requires independent_verified == true."
        )

    qstar_promoted = bundle["qstar_promoted"]
    if type(qstar_promoted) is not bool:
        raise AuditError("ObstructionRouteReceipt qstar_promoted must be a boolean.")

    coupling_order_kappa = _req_stage11_int(
        bundle["coupling_order_kappa"], "coupling_order_kappa", lo=1
    )

    local_h1_blind = bundle["local_h1_blind"]
    if type(local_h1_blind) is not bool:
        raise AuditError("ObstructionRouteReceipt local_h1_blind must be a boolean.")

    global_rank_or_backdoor = _req_stage11_int(
        bundle["global_rank_or_backdoor"], "global_rank_or_backdoor", lo=0
    )
    calibrator_score_ppm = _req_stage11_int(
        bundle["calibrator_score_ppm"], "calibrator_score_ppm", lo=0
    )

    source_pin_digest = _require_sha256_hex(bundle["source_pin_digest"], "source_pin_digest")
    problem_digest = _require_sha256_hex(bundle["problem_digest"], "problem_digest")
    witness_digest = _require_sha256_hex(bundle["witness_digest"], "witness_digest")
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.obstruction-route.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("ObstructionRouteReceipt receipt_digest mismatch.")

    return {
        "calibrator_score_ppm": calibrator_score_ppm,
        "coupling_order_kappa": coupling_order_kappa,
        "domain_kind": domain_kind,
        "global_rank_or_backdoor": global_rank_or_backdoor,
        "independent_verified": independent_verified,
        "local_h1_blind": local_h1_blind,
        "problem_digest": problem_digest,
        "qstar_promoted": qstar_promoted,
        "receipt_digest": exp_rdg,
        "route_id": route_id,
        "solver_backend": solver_backend,
        "source_pin_digest": source_pin_digest,
        "status": "PASS",
        "stratification": stratification,
        "verdict": verdict,
        "witness_digest": witness_digest,
    }


# ============================================================================
# 7J. Stage 17 Standalone Auditor (`vl.internet-vi.v1`)
# ============================================================================

_INTERNET_VI_SOURCE_MODES: frozenset[str] = frozenset({"live_internet", "offline_fixture"})
_INTERNET_VI_TOKENIZER_KINDS: frozenset[str] = frozenset({"sentencepiece_eg2", "byte_fallback"})


def audit_internet_vi_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify `vl.internet-vi.v1`: SSRF-pinned bounded-RAM Internet-as-Dataset VI receipt."""
    if not isinstance(bundle, Mapping):
        raise AuditError("InternetViReceipt must be a JSON object.")
    expected_keys = {
        "bytes_fetched",
        "conditional_304_hits",
        "corpus_digest",
        "max_local_bytes",
        "mrr_after_ppm",
        "mrr_before_ppm",
        "peak_resident_bytes",
        "receipt_digest",
        "schema",
        "source_mode",
        "strong_pins_verified",
        "surgery_h1_after",
        "tokenizer_kind",
        "tokens_indexed",
        "urls_observed",
        "vi_session_id",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("InternetViReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.internet-vi.v1":
        raise AuditError("Invalid InternetViReceipt schema.")

    vi_session_id = bundle["vi_session_id"]
    if type(vi_session_id) is not str or not vi_session_id.strip():
        raise AuditError("InternetViReceipt vi_session_id must be a non-empty string.")

    source_mode = bundle["source_mode"]
    if type(source_mode) is not str or source_mode not in _INTERNET_VI_SOURCE_MODES:
        raise AuditError(f"InternetViReceipt invalid source_mode: {source_mode!r}.")

    urls_observed = _req_stage11_int(bundle["urls_observed"], "urls_observed", lo=1)
    strong_pins_verified = _req_stage11_int(
        bundle["strong_pins_verified"], "strong_pins_verified", lo=0, hi=urls_observed
    )
    conditional_304_hits = _req_stage11_int(
        bundle["conditional_304_hits"], "conditional_304_hits", lo=0
    )
    bytes_fetched = _req_stage11_int(bundle["bytes_fetched"], "bytes_fetched", lo=0)
    max_local_bytes = _req_stage11_int(bundle["max_local_bytes"], "max_local_bytes", lo=1)
    peak_resident_bytes = _req_stage11_int(
        bundle["peak_resident_bytes"], "peak_resident_bytes", lo=0, hi=max_local_bytes
    )

    tokenizer_kind = bundle["tokenizer_kind"]
    if type(tokenizer_kind) is not str or tokenizer_kind not in _INTERNET_VI_TOKENIZER_KINDS:
        raise AuditError(f"InternetViReceipt invalid tokenizer_kind: {tokenizer_kind!r}.")

    tokens_indexed = _req_stage11_int(bundle["tokens_indexed"], "tokens_indexed", lo=1)
    mrr_before_ppm = _req_stage11_int(
        bundle["mrr_before_ppm"], "mrr_before_ppm", lo=0, hi=1_000_000
    )
    mrr_after_ppm = _req_stage11_int(
        bundle["mrr_after_ppm"], "mrr_after_ppm", lo=0, hi=1_000_000
    )
    surgery_h1_after = _req_stage11_int(bundle["surgery_h1_after"], "surgery_h1_after", lo=0)

    corpus_digest = _require_sha256_hex(bundle["corpus_digest"], "corpus_digest")
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.internet-vi.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("InternetViReceipt receipt_digest mismatch.")

    return {
        "bytes_fetched": bytes_fetched,
        "conditional_304_hits": conditional_304_hits,
        "corpus_digest": corpus_digest,
        "max_local_bytes": max_local_bytes,
        "mrr_after_ppm": mrr_after_ppm,
        "mrr_before_ppm": mrr_before_ppm,
        "peak_resident_bytes": peak_resident_bytes,
        "receipt_digest": exp_rdg,
        "source_mode": source_mode,
        "status": "PASS",
        "strong_pins_verified": strong_pins_verified,
        "surgery_h1_after": surgery_h1_after,
        "tokenizer_kind": tokenizer_kind,
        "tokens_indexed": tokens_indexed,
        "urls_observed": urls_observed,
        "vi_session_id": vi_session_id,
    }


def audit_benchmark_scorecard_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed standalone verification for Stage 18 `vl.benchmark-scorecard.v1` receipts."""
    if not isinstance(bundle, Mapping):
        raise AuditError("BenchmarkScorecardReceipt must be a JSON object.")
    expected_keys = {
        "all_checks_passed",
        "bqp64_collapse_ms",
        "bqp8_hankel_ms",
        "fwht_rust_speedup_milli",
        "internet_vi_mrr_gain_ppm",
        "php21_unsat_ms",
        "platform",
        "receipt_digest",
        "rust_native_loaded",
        "schema",
        "scorecard_id",
        "vlkc_jump_us",
        "wan_relay_refused_tampered",
        "wan_relay_verified_slices",
        "wasm_zero_import_verified",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("BenchmarkScorecardReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.benchmark-scorecard.v1":
        raise AuditError("Invalid BenchmarkScorecardReceipt schema.")

    scorecard_id = bundle["scorecard_id"]
    if type(scorecard_id) is not str or not scorecard_id.strip():
        raise AuditError("BenchmarkScorecardReceipt scorecard_id must be a non-empty string.")

    platform_name = bundle["platform"]
    if type(platform_name) is not str or not platform_name.strip():
        raise AuditError("BenchmarkScorecardReceipt platform must be a non-empty string.")

    rust_native_loaded = bundle["rust_native_loaded"]
    if type(rust_native_loaded) is not bool:
        raise AuditError("BenchmarkScorecardReceipt rust_native_loaded must be boolean.")

    wasm_zero_import_verified = bundle["wasm_zero_import_verified"]
    if type(wasm_zero_import_verified) is not bool:
        raise AuditError("BenchmarkScorecardReceipt wasm_zero_import_verified must be boolean.")

    all_checks_passed = bundle["all_checks_passed"]
    if type(all_checks_passed) is not bool:
        raise AuditError("BenchmarkScorecardReceipt all_checks_passed must be boolean.")

    vlkc_jump_us = _req_stage11_int(bundle["vlkc_jump_us"], "vlkc_jump_us", lo=0)
    fwht_rust_speedup_milli = _req_stage11_int(
        bundle["fwht_rust_speedup_milli"], "fwht_rust_speedup_milli", lo=0
    )
    php21_unsat_ms = _req_stage11_int(bundle["php21_unsat_ms"], "php21_unsat_ms", lo=0)
    bqp64_collapse_ms = _req_stage11_int(bundle["bqp64_collapse_ms"], "bqp64_collapse_ms", lo=0)
    bqp8_hankel_ms = _req_stage11_int(bundle["bqp8_hankel_ms"], "bqp8_hankel_ms", lo=0)
    wan_relay_verified_slices = _req_stage11_int(
        bundle["wan_relay_verified_slices"], "wan_relay_verified_slices", lo=0
    )
    wan_relay_refused_tampered = _req_stage11_int(
        bundle["wan_relay_refused_tampered"], "wan_relay_refused_tampered", lo=0
    )
    internet_vi_mrr_gain_ppm = _req_stage11_int(
        bundle["internet_vi_mrr_gain_ppm"],
        "internet_vi_mrr_gain_ppm",
        lo=-1_000_000,
        hi=1_000_000,
    )

    if not rust_native_loaded and fwht_rust_speedup_milli != 0:
        raise AuditError(
            "BenchmarkScorecardReceipt fwht_rust_speedup_milli must be 0 when rust_native_loaded is false."
        )
    if all_checks_passed:
        if wan_relay_verified_slices < 1:
            raise AuditError(
                "BenchmarkScorecardReceipt all_checks_passed=true requires wan_relay_verified_slices >= 1."
            )
        if wan_relay_refused_tampered < 1:
            raise AuditError(
                "BenchmarkScorecardReceipt all_checks_passed=true requires wan_relay_refused_tampered >= 1."
            )
        if internet_vi_mrr_gain_ppm < 0:
            raise AuditError(
                "BenchmarkScorecardReceipt all_checks_passed=true requires internet_vi_mrr_gain_ppm >= 0."
            )

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.benchmark-scorecard.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("BenchmarkScorecardReceipt receipt_digest mismatch.")

    return {
        "all_checks_passed": all_checks_passed,
        "bqp64_collapse_ms": bqp64_collapse_ms,
        "bqp8_hankel_ms": bqp8_hankel_ms,
        "fwht_rust_speedup_milli": fwht_rust_speedup_milli,
        "internet_vi_mrr_gain_ppm": internet_vi_mrr_gain_ppm,
        "php21_unsat_ms": php21_unsat_ms,
        "platform": platform_name,
        "receipt_digest": exp_rdg,
        "rust_native_loaded": rust_native_loaded,
        "scorecard_id": scorecard_id,
        "status": "PASS",
        "vlkc_jump_us": vlkc_jump_us,
        "wan_relay_refused_tampered": wan_relay_refused_tampered,
        "wan_relay_verified_slices": wan_relay_verified_slices,
        "wasm_zero_import_verified": wasm_zero_import_verified,
    }


def audit_bootstrap_manifest_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed standalone verification for Stage 19 `vl.bootstrap-manifest.v1` receipts."""
    if not isinstance(bundle, Mapping):
        raise AuditError("BootstrapManifest must be a JSON object.")
    expected_keys = {
        "active_nucleus",
        "boot_epoch",
        "boot_id",
        "chat_turns_count",
        "daemon_url",
        "external_spaces_count",
        "fleet_wal_entries",
        "memory_grounds_count",
        "mesh_registered_nodes",
        "receipt_digest",
        "registered_hooks",
        "resumed",
        "schema",
        "substrates_available",
        "wasm_sha256",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("BootstrapManifest key set mismatch.")
    if bundle.get("schema") != "vl.bootstrap-manifest.v1":
        raise AuditError("BootstrapManifest schema must be 'vl.bootstrap-manifest.v1'.")

    boot_id = bundle["boot_id"]
    if type(boot_id) is not str or not re.fullmatch(r"[A-Za-z0-9._:@/-]{1,128}", boot_id):
        raise AuditError("BootstrapManifest invalid boot_id.")
    boot_epoch = _req_stage11_int(bundle["boot_epoch"], "boot_epoch", lo=1)
    if type(bundle["resumed"]) is not bool:
        raise AuditError("BootstrapManifest resumed must be a strict bool.")
    active_nucleus = bundle["active_nucleus"]
    if active_nucleus not in ("rust_native", "wasm_zero_import", "python_exact"):
        raise AuditError(f"BootstrapManifest invalid active_nucleus {active_nucleus!r}.")
    subs = bundle["substrates_available"]
    if not isinstance(subs, list) or not subs or any(type(s) is not str or not s.strip() for s in subs):
        raise AuditError("BootstrapManifest substrates_available must be a non-empty list of strings.")
    wasm_sha = _require_sha256_hex(bundle["wasm_sha256"], "wasm_sha256")
    if type(bundle["daemon_url"]) is not str:
        raise AuditError("BootstrapManifest daemon_url must be a string.")
    for k in (
        "fleet_wal_entries",
        "mesh_registered_nodes",
        "memory_grounds_count",
        "external_spaces_count",
        "chat_turns_count",
    ):
        _req_stage11_int(bundle[k], k, lo=0)
    hooks = bundle["registered_hooks"]
    if not isinstance(hooks, Mapping) or any(type(k) is not str or type(v) is not str for k, v in hooks.items()):
        raise AuditError("BootstrapManifest registered_hooks must be a string-to-string object.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.bootstrap-manifest.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("BootstrapManifest receipt_digest mismatch.")
    return {
        "active_nucleus": active_nucleus,
        "boot_epoch": boot_epoch,
        "boot_id": boot_id,
        "receipt_digest": exp_rdg,
        "resumed": bundle["resumed"],
        "status": "PASS",
        "wasm_sha256": wasm_sha,
    }


def audit_chat_turn_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed standalone verification for Stage 19 `vl.chat-turn.v1` receipts."""
    if not isinstance(bundle, Mapping):
        raise AuditError("ChatTurnReceipt must be a JSON object.")
    expected_keys = {
        "epistemic_status",
        "execution_receipt_digest",
        "genomic_bucket_5adic",
        "genomic_hook",
        "intent_kind",
        "observer_hook",
        "prev_digest",
        "prompt_sha256",
        "receipt_digest",
        "response_sha256",
        "ribosome_hook",
        "schema",
        "session_id",
        "target_engine",
        "turn_seq",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("ChatTurnReceipt key set mismatch.")
    if bundle.get("schema") != "vl.chat-turn.v1":
        raise AuditError("ChatTurnReceipt schema must be 'vl.chat-turn.v1'.")

    session_id = bundle["session_id"]
    if type(session_id) is not str or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", session_id) or ".." in session_id:
        raise AuditError("ChatTurnReceipt invalid session_id.")
    turn_seq = _req_stage11_int(bundle["turn_seq"], "turn_seq", lo=1)
    for hf in ("prev_digest", "prompt_sha256", "execution_receipt_digest", "response_sha256"):
        _require_sha256_hex(bundle[hf], hf)
    intent_kind = bundle["intent_kind"]
    if intent_kind not in (
        "vllang_exec",
        "sequence_navigate",
        "ca_navigate",
        "capsule_navigate",
        "vdna_strand",
        "genomic_encode",
        "system_inspect",
        "nl_observe",
    ):
        raise AuditError(f"ChatTurnReceipt invalid intent_kind {intent_kind!r}.")
    epistemic_status = bundle["epistemic_status"]
    if epistemic_status not in ("certified_ground", "hypothesis", "refused"):
        raise AuditError(f"ChatTurnReceipt invalid epistemic_status {epistemic_status!r}.")
    bucket = _req_stage11_int(bundle["genomic_bucket_5adic"], "genomic_bucket_5adic", lo=0, hi=24)
    for sf in ("target_engine", "observer_hook", "genomic_hook", "ribosome_hook"):
        if type(bundle[sf]) is not str or not bundle[sf].strip():
            raise AuditError(f"ChatTurnReceipt {sf} must be a non-empty string.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.chat-turn.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("ChatTurnReceipt receipt_digest mismatch.")
    return {
        "epistemic_status": epistemic_status,
        "genomic_bucket_5adic": bucket,
        "intent_kind": intent_kind,
        "receipt_digest": exp_rdg,
        "session_id": session_id,
        "status": "PASS",
        "turn_seq": turn_seq,
    }


def audit_cross_wave_evidence_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed standalone verification for Stage 20 `vl.cross-wave-evidence.v1` receipts."""
    if not isinstance(bundle, Mapping):
        raise AuditError("CrossWaveEvidence must be a JSON object.")
    expected_keys = {
        "admitted",
        "contains_float",
        "ecpu_qualification",
        "filevisor_constraints",
        "ifs_structural_evidence",
        "receipt_digest",
        "repos_composed",
        "schema",
        "source_binding",
        "status",
        "temp_model_graph",
        "vl_capsule_parity",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("CrossWaveEvidence key set mismatch.")
    if bundle.get("schema") != "vl.cross-wave-evidence.v1":
        raise AuditError("CrossWaveEvidence schema must be 'vl.cross-wave-evidence.v1'.")
    if bundle.get("contains_float") is not False:
        raise AuditError("CrossWaveEvidence must declare contains_float=false.")
    admitted = bundle.get("admitted")
    if type(admitted) is not bool:
        raise AuditError("CrossWaveEvidence admitted must be boolean.")
    verdict = bundle.get("status")
    valid_statuses = {
        "ADMITTED_AND_PARITY_VERIFIED",
        "REFUSED_OBSTRUCTION",
        "REFUSED_UNIDENTIFIED",
        "REFUSED_ECPU_GATE",
        "REFUSED_EXCEEDS_VLKC_WIDTH",
        "REFUSED_KOOPMAN_DIMENSION_WALL",
    }
    if verdict not in valid_statuses:
        raise AuditError(f"CrossWaveEvidence invalid status {verdict!r}.")
    if admitted != (verdict == "ADMITTED_AND_PARITY_VERIFIED"):
        raise AuditError("CrossWaveEvidence admitted/status contradiction.")
    repos = bundle.get("repos_composed")
    if not isinstance(repos, list) or len(repos) < 6 or not all(type(r) is str and bool(r.strip()) for r in repos):
        raise AuditError("CrossWaveEvidence repos_composed must list >= 6 live repositories.")
    sb = bundle.get("source_binding")
    ifs = bundle.get("ifs_structural_evidence")
    fv = bundle.get("filevisor_constraints")
    ecpu = bundle.get("ecpu_qualification")
    tmg = bundle.get("temp_model_graph")
    vlp = bundle.get("vl_capsule_parity")
    if not (
        isinstance(sb, Mapping)
        and isinstance(ifs, Mapping)
        and isinstance(fv, Mapping)
        and isinstance(ecpu, Mapping)
        and isinstance(tmg, Mapping)
        and isinstance(vlp, Mapping)
    ):
        raise AuditError("CrossWaveEvidence sub-blocks must be JSON objects.")
    _require_sha256_hex(sb.get("revision_sha256"), "source_binding.revision_sha256")
    if type(fv.get("consistent")) is not bool:
        raise AuditError("CrossWaveEvidence filevisor_constraints.consistent must be boolean.")
    ecpu_adm = ecpu.get("admission_status")
    if type(ecpu_adm) is not str or not ecpu_adm.strip():
        raise AuditError("CrossWaveEvidence ecpu_qualification.admission_status must be non-empty string.")
    if vlp.get("lifted") is not admitted:
        raise AuditError("CrossWaveEvidence vl_capsule_parity.lifted must match admitted.")
    gv = tmg.get("gate_verdict")
    if not isinstance(gv, Mapping) or gv.get("admitted") is not admitted:
        raise AuditError("CrossWaveEvidence temp_model_graph.gate_verdict.admitted must match admitted.")
    if admitted:
        if fv.get("consistent") is not True:
            raise AuditError("CrossWaveEvidence admitted receipt must have consistent filevisor_constraints.")
        if ecpu_adm != "WINDOW_VERIFIED_ONLY":
            raise AuditError("CrossWaveEvidence admitted receipt must have ecpu admission_status=WINDOW_VERIFIED_ONLY.")
        if vlp.get("ie_vlkc_bit_exact_match") is not True:
            raise AuditError("CrossWaveEvidence admitted receipt must prove ie_vlkc_bit_exact_match=true.")
    elif verdict == "REFUSED_OBSTRUCTION" and fv.get("consistent") is not False:
        raise AuditError("CrossWaveEvidence REFUSED_OBSTRUCTION must have filevisor_constraints.consistent=false.")
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.cross-wave-evidence.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("CrossWaveEvidence receipt_digest mismatch.")
    return {
        "admitted": admitted,
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "verdict": verdict,
    }


def audit_compounding_loop_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed standalone verification for Stage 20 `vl.compounding-loop.v1` receipts."""
    if not isinstance(bundle, Mapping):
        raise AuditError("CompoundingLoopReceipt must be a JSON object.")
    expected_keys = {
        "admissible_domains",
        "adversarial_injected",
        "adversarial_refused",
        "cold_start_solve_rate_ppm",
        "cold_start_solved",
        "cold_start_total_evals",
        "compounding_gain_ppm",
        "compounding_solve_rate_ppm",
        "compounding_solved",
        "compounding_total_evals",
        "contains_float",
        "cycles",
        "final_gtnd_bytes",
        "final_gtnd_sha256",
        "final_library_digest",
        "forgetting_checks_total",
        "forgetting_regressions",
        "lean_contracts_verified",
        "lean_modules_sha256",
        "library_digest_preserved_on_refusals",
        "nonlinear_koopman_lifted_count",
        "receipt_digest",
        "repos_composed",
        "schema",
        "total_cycles",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("CompoundingLoopReceipt key set mismatch.")
    if bundle.get("schema") != "vl.compounding-loop.v1":
        raise AuditError("CompoundingLoopReceipt schema must be 'vl.compounding-loop.v1'.")
    if bundle.get("contains_float") is not False:
        raise AuditError("CompoundingLoopReceipt must declare contains_float=false.")
    for bf in ("lean_contracts_verified", "library_digest_preserved_on_refusals"):
        if bundle.get(bf) is not True:
            raise AuditError(f"CompoundingLoopReceipt {bf} must be true.")
    adm = _req_stage11_int(bundle["admissible_domains"], "admissible_domains", lo=1)
    cold_s = _req_stage11_int(bundle["cold_start_solved"], "cold_start_solved", lo=0, hi=adm)
    comp_s = _req_stage11_int(bundle["compounding_solved"], "compounding_solved", lo=0, hi=adm)
    cold_ppm = _req_stage11_int(bundle["cold_start_solve_rate_ppm"], "cold_start_solve_rate_ppm", lo=0, hi=1_000_000)
    comp_ppm = _req_stage11_int(bundle["compounding_solve_rate_ppm"], "compounding_solve_rate_ppm", lo=0, hi=1_000_000)
    gain_ppm = _req_stage11_int(bundle["compounding_gain_ppm"], "compounding_gain_ppm", lo=-1_000_000, hi=1_000_000)
    if cold_ppm != (cold_s * 1_000_000) // adm:
        raise AuditError("CompoundingLoopReceipt cold_start_solve_rate_ppm mismatch.")
    if comp_ppm != (comp_s * 1_000_000) // adm:
        raise AuditError("CompoundingLoopReceipt compounding_solve_rate_ppm mismatch.")
    if gain_ppm != comp_ppm - cold_ppm:
        raise AuditError("CompoundingLoopReceipt compounding_gain_ppm mismatch.")
    adv_inj = _req_stage11_int(bundle["adversarial_injected"], "adversarial_injected", lo=0)
    adv_ref = _req_stage11_int(bundle["adversarial_refused"], "adversarial_refused", lo=0, hi=adv_inj)
    if adv_ref != adv_inj:
        raise AuditError("CompoundingLoopReceipt must refuse all adversarial injections.")
    _req_stage11_int(bundle["cold_start_total_evals"], "cold_start_total_evals", lo=0)
    _req_stage11_int(bundle["compounding_total_evals"], "compounding_total_evals", lo=0)
    _req_stage11_int(bundle["final_gtnd_bytes"], "final_gtnd_bytes", lo=0)
    f_checks = _req_stage11_int(bundle["forgetting_checks_total"], "forgetting_checks_total", lo=0)
    f_reg = _req_stage11_int(bundle["forgetting_regressions"], "forgetting_regressions", lo=0, hi=f_checks)
    if f_reg != 0:
        raise AuditError("CompoundingLoopReceipt must have forgetting_regressions=0.")
    _req_stage11_int(bundle["nonlinear_koopman_lifted_count"], "nonlinear_koopman_lifted_count", lo=0, hi=adm)
    tot_c = _req_stage11_int(bundle["total_cycles"], "total_cycles", lo=1)
    if adm + adv_inj != tot_c:
        raise AuditError("CompoundingLoopReceipt admissible_domains + adversarial_injected must equal total_cycles.")
    cycles = bundle.get("cycles")
    if not isinstance(cycles, list) or len(cycles) != tot_c:
        raise AuditError("CompoundingLoopReceipt cycles length mismatch.")
    for c_idx, c_item in enumerate(cycles):
        if not isinstance(c_item, Mapping):
            raise AuditError(f"CompoundingLoopReceipt cycles[{c_idx}] must be a JSON object.")
        _req_stage11_int(c_item.get("cycle_index"), f"cycles[{c_idx}].cycle_index", lo=1)
    repos = bundle.get("repos_composed")
    if not isinstance(repos, list) or len(repos) < 6 or not all(type(r) is str and bool(r.strip()) for r in repos):
        raise AuditError("CompoundingLoopReceipt repos_composed must list >= 6 repos.")
    _require_sha256_hex(bundle["final_gtnd_sha256"], "final_gtnd_sha256")
    _require_sha256_hex(bundle["final_library_digest"], "final_library_digest")
    lean_mods = bundle.get("lean_modules_sha256")
    if not isinstance(lean_mods, Mapping) or not lean_mods:
        raise AuditError("CompoundingLoopReceipt lean_modules_sha256 must be non-empty object.")
    for k, v in lean_mods.items():
        if type(k) is not str or not k.strip():
            raise AuditError("CompoundingLoopReceipt invalid lean module key.")
        _require_sha256_hex(v, f"lean_modules_sha256.{k}")
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.compounding-loop.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("CompoundingLoopReceipt receipt_digest mismatch.")
    return {
        "compounding_gain_ppm": gain_ppm,
        "forgetting_regressions": f_reg,
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "total_cycles": tot_c,
    }


def _is_prime_int(n: int) -> bool:
    if n < 2 or n > 0x7FFF_FFFF:
        return False
    if n in (2, 3):
        return True
    if (n & 1) == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def audit_factored_koopman_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed standalone verification for Stage 21 `vl.factored-koopman.v1` (#30)."""
    if not isinstance(bundle, Mapping):
        raise AuditError("FactoredKoopmanReceipt must be a JSON object.")
    expected_keys = {
        "admitted",
        "combinator_anf",
        "contains_float",
        "decomposition_kind",
        "factor_count",
        "factor_dims",
        "flat_wall_exceeded",
        "horizon_steps",
        "interpreters_verified",
        "lean_module_sha256",
        "max_capsule_dim",
        "parity_verified",
        "predicted_bit",
        "receipt_digest",
        "schema",
        "state_width",
        "status",
        "total_factored_dim",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("FactoredKoopmanReceipt key set mismatch.")
    if bundle.get("schema") != "vl.factored-koopman.v1":
        raise AuditError("FactoredKoopmanReceipt schema must be 'vl.factored-koopman.v1'.")
    if bundle.get("contains_float") is not False:
        raise AuditError("FactoredKoopmanReceipt must declare contains_float=false.")
    admitted = bundle.get("admitted")
    if type(admitted) is not bool:
        raise AuditError("FactoredKoopmanReceipt admitted must be bool.")
    verdict = bundle.get("status")
    if verdict not in ("ADMITTED_FACTORED_KOOPMAN", "REFUSED_IRREDUCIBLE_KOOPMAN_WALL"):
        raise AuditError(f"FactoredKoopmanReceipt invalid status {verdict!r}.")
    if admitted != (verdict == "ADMITTED_FACTORED_KOOPMAN"):
        raise AuditError("FactoredKoopmanReceipt admitted/status contradiction.")
    if type(bundle.get("flat_wall_exceeded")) is not bool:
        raise AuditError("FactoredKoopmanReceipt flat_wall_exceeded must be bool.")
    parity_ok = bundle.get("parity_verified")
    if type(parity_ok) is not bool or parity_ok is not admitted:
        raise AuditError("FactoredKoopmanReceipt parity_verified must match admitted.")
    _req_stage11_int(bundle["state_width"], "state_width", lo=2)
    max_dim = _req_stage11_int(bundle["max_capsule_dim"], "max_capsule_dim", lo=1)
    _req_stage11_int(bundle["horizon_steps"], "horizon_steps", lo=0)
    f_count = _req_stage11_int(bundle["factor_count"], "factor_count", lo=0)
    tot_dim = _req_stage11_int(bundle["total_factored_dim"], "total_factored_dim", lo=0)
    f_dims = bundle["factor_dims"]
    if not isinstance(f_dims, list) or len(f_dims) != f_count:
        raise AuditError("FactoredKoopmanReceipt factor_dims length must equal factor_count.")
    sum_dims = 0
    for idx, d in enumerate(f_dims):
        dv = _req_stage11_int(d, f"factor_dims[{idx}]", lo=1, hi=max_dim)
        sum_dims += dv
    if sum_dims != tot_dim:
        raise AuditError("FactoredKoopmanReceipt total_factored_dim must equal sum(factor_dims).")
    dkind = bundle["decomposition_kind"]
    valid_dkinds = (
        "single_capsule",
        "invariant_closure_product",
        "skew_product_fiber",
        "additive_split",
        "refused_irreducible",
    )
    if dkind not in valid_dkinds:
        raise AuditError(f"FactoredKoopmanReceipt invalid decomposition_kind {dkind!r}.")
    comb = bundle["combinator_anf"]
    if not isinstance(comb, list):
        raise AuditError("FactoredKoopmanReceipt combinator_anf must be a list.")
    for idx, m in enumerate(comb):
        _req_stage11_int(m, f"combinator_anf[{idx}]", lo=0)
    interps = bundle["interpreters_verified"]
    if not isinstance(interps, list) or not all(type(x) is str and x.strip() for x in interps):
        raise AuditError("FactoredKoopmanReceipt interpreters_verified must be list of strings.")
    if interps != sorted(set(interps)):
        raise AuditError("FactoredKoopmanReceipt interpreters_verified must be strictly sorted unique.")
    pred_bit = _req_stage11_int(bundle["predicted_bit"], "predicted_bit", lo=-1, hi=1)
    if admitted:
        if f_count < 1 or dkind == "refused_irreducible":
            raise AuditError("Admitted FactoredKoopmanReceipt requires >= 1 factor and non-refused decomposition_kind.")
        if pred_bit not in (0, 1):
            raise AuditError("Admitted FactoredKoopmanReceipt predicted_bit must be 0 or 1.")
        if "python" not in interps:
            raise AuditError("Admitted FactoredKoopmanReceipt must include 'python' in interpreters_verified.")
    else:
        if f_count != 0 or dkind != "refused_irreducible" or pred_bit != -1 or interps != [] or comb != []:
            raise AuditError("Refused FactoredKoopmanReceipt must have zero factors, predicted_bit=-1, and empty combinator/interpreters.")
    _require_sha256_hex(bundle["lean_module_sha256"], "lean_module_sha256")
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.factored-koopman.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("FactoredKoopmanReceipt receipt_digest mismatch.")
    return {
        "admitted": admitted,
        "factor_count": f_count,
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "total_factored_dim": tot_dim,
        "verdict": verdict,
    }


def audit_carleman_fp_capsule_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed standalone verification for Stage 21 `vl.carleman-fp-capsule.v1` (#31)."""
    if not isinstance(bundle, Mapping):
        raise AuditError("CarlemanFpCapsuleReceipt must be a JSON object.")
    expected_keys = {
        "admitted",
        "carleman_dim",
        "contains_float",
        "degree",
        "discovery_method",
        "horizon_steps",
        "initial_capsule_digest",
        "interpreters_verified",
        "jumped_capsule_digest",
        "lean_module_sha256",
        "modulus_p",
        "predicted_state",
        "receipt_digest",
        "schema",
        "status",
        "three_way_parity_verified",
        "variety_verified",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("CarlemanFpCapsuleReceipt key set mismatch.")
    if bundle.get("schema") != "vl.carleman-fp-capsule.v1":
        raise AuditError("CarlemanFpCapsuleReceipt schema must be 'vl.carleman-fp-capsule.v1'.")
    if bundle.get("contains_float") is not False:
        raise AuditError("CarlemanFpCapsuleReceipt must declare contains_float=false.")
    admitted = bundle.get("admitted")
    if type(admitted) is not bool:
        raise AuditError("CarlemanFpCapsuleReceipt admitted must be bool.")
    verdict = bundle.get("status")
    valid_statuses = (
        "ADMITTED_CARLEMAN_FP",
        "REFUSED_CARLEMAN_DIMENSION_WALL",
        "REFUSED_UNIDENTIFIED_FP_LAW",
    )
    if verdict not in valid_statuses:
        raise AuditError(f"CarlemanFpCapsuleReceipt invalid status {verdict!r}.")
    if admitted != (verdict == "ADMITTED_CARLEMAN_FP"):
        raise AuditError("CarlemanFpCapsuleReceipt admitted/status contradiction.")
    mod_p = _req_stage11_int(bundle["modulus_p"], "modulus_p", lo=3, hi=0x7FFF_FFFF)
    if not _is_prime_int(mod_p):
        raise AuditError("CarlemanFpCapsuleReceipt modulus_p must be an odd prime.")
    cdim = _req_stage11_int(bundle["carleman_dim"], "carleman_dim", lo=0)
    deg = _req_stage11_int(bundle["degree"], "degree", lo=0)
    _req_stage11_int(bundle["horizon_steps"], "horizon_steps", lo=0)
    dmethod = bundle["discovery_method"]
    if dmethod not in ("observed_unique_fit", "declared_polynomial", "refused"):
        raise AuditError(f"CarlemanFpCapsuleReceipt invalid discovery_method {dmethod!r}.")
    interps = bundle["interpreters_verified"]
    if not isinstance(interps, list) or not all(type(x) is str and x.strip() for x in interps):
        raise AuditError("CarlemanFpCapsuleReceipt interpreters_verified must be list of strings.")
    if interps != sorted(set(interps)):
        raise AuditError("CarlemanFpCapsuleReceipt interpreters_verified must be strictly sorted unique.")
    pred_state = bundle["predicted_state"]
    if not isinstance(pred_state, list):
        raise AuditError("CarlemanFpCapsuleReceipt predicted_state must be a list.")
    for idx, v in enumerate(pred_state):
        _req_stage11_int(v, f"predicted_state[{idx}]", lo=0, hi=mod_p - 1)
    twp = bundle["three_way_parity_verified"]
    vv = bundle["variety_verified"]
    if type(twp) is not bool or type(vv) is not bool:
        raise AuditError("CarlemanFpCapsuleReceipt parity/variety flags must be bool.")
    if admitted:
        if cdim < 1 or deg < 2 or dmethod == "refused" or len(pred_state) == 0:
            raise AuditError("Admitted CarlemanFpCapsuleReceipt requires carleman_dim>=1, degree>=2, non-empty predicted_state.")
        if vv is not True:
            raise AuditError("Admitted CarlemanFpCapsuleReceipt requires variety_verified=true.")
        exp_twp = all(k in interps for k in ("python", "rust", "wasm"))
        if twp is not exp_twp:
            raise AuditError("CarlemanFpCapsuleReceipt three_way_parity_verified disagrees with interpreters_verified.")
        if "python" not in interps:
            raise AuditError("Admitted CarlemanFpCapsuleReceipt must include 'python' in interpreters_verified.")
    else:
        if cdim != 0 or deg != 0 or dmethod != "refused" or pred_state != [] or interps != [] or twp or vv:
            raise AuditError("Refused CarlemanFpCapsuleReceipt must have zeroed dimensions and false parity/variety flags.")
    for hf in ("initial_capsule_digest", "jumped_capsule_digest", "lean_module_sha256"):
        _require_sha256_hex(bundle[hf], hf)
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.carleman-fp-capsule.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("CarlemanFpCapsuleReceipt receipt_digest mismatch.")
    return {
        "admitted": admitted,
        "carleman_dim": cdim,
        "modulus_p": mod_p,
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "three_way_parity_verified": twp,
        "verdict": verdict,
    }


# ============================================================================
# 7M. Stage 22 Standalone Auditor (`vl.silicon-skill-receipt.v1`, #32)
# ============================================================================

_SILICON_SKILL_STATUSES: frozenset[str] = frozenset({
    "VERIFIED_FOUR_WAY_SILICON_PARITY",
    "REFUSED_PARITY_MISMATCH",
    "REFUSED_FLOAT_CONTAMINATION",
    "REFUSED_SIMULATOR_UNAVAILABLE",
})
_SILICON_SKILL_ACTIVATIONS: frozenset[str] = frozenset({
    "linear",
    "relu",
    "step",
    "hard_tanh",
    "pwl_tanh",
})
_SILICON_YOSYS_STATUSES: frozenset[str] = frozenset({
    "VERIFIED_ZERO_FP_CELLS",
    "NOT_INSTALLED_STATIC_AST_AUDITED",
})


def audit_silicon_skill_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verifier for Stage 22 `vl.silicon-skill-receipt.v1` (Q16->vDNA->WASM0->RTL)."""
    if not isinstance(bundle, Mapping):
        raise AuditError("SiliconSkillReceipt must be a JSON object.")
    expected_keys = {
        "activations",
        "contains_float",
        "four_way_parity",
        "input_size",
        "layer_count",
        "lean_soundness",
        "module_name",
        "network_digest",
        "output_size",
        "receipt_digest",
        "schema",
        "skill_name",
        "status",
        "total_macs",
        "vdna_wasm",
        "verilog_rtl",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("SiliconSkillReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.silicon-skill-receipt.v1":
        raise AuditError("SiliconSkillReceipt schema must be vl.silicon-skill-receipt.v1.")
    if bundle["contains_float"] is not False:
        raise AuditError("SiliconSkillReceipt must declare contains_float == false.")

    skill_name = bundle["skill_name"]
    if type(skill_name) is not str or not skill_name.strip():
        raise AuditError("SiliconSkillReceipt skill_name must be a non-empty string.")
    module_name = bundle["module_name"]
    if type(module_name) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", module_name):
        raise AuditError("SiliconSkillReceipt module_name must be a valid Verilog identifier.")

    verdict = bundle["status"]
    if type(verdict) is not str or verdict not in _SILICON_SKILL_STATUSES:
        raise AuditError(f"SiliconSkillReceipt invalid status: {verdict!r}.")

    input_size = _req_stage11_int(bundle["input_size"], "input_size", lo=1, hi=16)
    output_size = _req_stage11_int(bundle["output_size"], "output_size", lo=1, hi=16)
    layer_count = _req_stage11_int(bundle["layer_count"], "layer_count", lo=1, hi=64)
    _req_stage11_int(bundle["total_macs"], "total_macs", lo=0)

    acts = bundle["activations"]
    if not isinstance(acts, list) or len(acts) != layer_count:
        raise AuditError("SiliconSkillReceipt activations length must equal layer_count.")
    for a in acts:
        if type(a) is not str or a not in _SILICON_SKILL_ACTIVATIONS:
            raise AuditError(f"SiliconSkillReceipt invalid activation: {a!r}.")

    _require_sha256_hex(bundle["network_digest"], "network_digest")

    lean = bundle["lean_soundness"]
    if not isinstance(lean, Mapping) or set(lean.keys()) != {
        "lean_file_sha256",
        "module",
        "theorem",
        "zero_sorry_verified",
    }:
        raise AuditError("SiliconSkillReceipt invalid lean_soundness object.")
    _require_sha256_hex(lean["lean_file_sha256"], "lean_file_sha256")
    if lean["module"] != "VDNA.Q16LoweringSoundness":
        raise AuditError("SiliconSkillReceipt lean_soundness.module must be VDNA.Q16LoweringSoundness.")
    if type(lean["theorem"]) is not str or not lean["theorem"].startswith("VDNA.Q16LoweringSoundness."):
        raise AuditError("SiliconSkillReceipt invalid lean_soundness.theorem.")
    if type(lean["zero_sorry_verified"]) is not bool:
        raise AuditError("SiliconSkillReceipt zero_sorry_verified must be bool.")

    vw = bundle["vdna_wasm"]
    if not isinstance(vw, Mapping) or set(vw.keys()) != {
        "vdna_strand_sha256",
        "wasm_imports",
        "wasm_sha256",
    }:
        raise AuditError("SiliconSkillReceipt invalid vdna_wasm object.")
    _require_sha256_hex(vw["vdna_strand_sha256"], "vdna_strand_sha256")
    _require_sha256_hex(vw["wasm_sha256"], "wasm_sha256")
    wasm_imports = _req_stage11_int(vw["wasm_imports"], "wasm_imports", lo=0)

    vrtl = bundle["verilog_rtl"]
    if not isinstance(vrtl, Mapping) or set(vrtl.keys()) != {
        "iverilog_compiled",
        "iverilog_zero_warnings",
        "verilog_bytes",
        "verilog_sha256",
        "yosys_available",
        "yosys_status",
        "zero_float_audit",
    }:
        raise AuditError("SiliconSkillReceipt invalid verilog_rtl object.")
    _require_sha256_hex(vrtl["verilog_sha256"], "verilog_sha256")
    _req_stage11_int(vrtl["verilog_bytes"], "verilog_bytes", lo=1)
    if type(vrtl["iverilog_compiled"]) is not bool or type(vrtl["iverilog_zero_warnings"]) is not bool:
        raise AuditError("SiliconSkillReceipt iverilog flags must be bool.")
    if type(vrtl["yosys_available"]) is not bool:
        raise AuditError("SiliconSkillReceipt yosys_available must be bool.")
    if type(vrtl["yosys_status"]) is not str or vrtl["yosys_status"] not in _SILICON_YOSYS_STATUSES:
        raise AuditError(f"SiliconSkillReceipt invalid yosys_status: {vrtl['yosys_status']!r}.")
    if vrtl["yosys_available"] is False and vrtl["yosys_status"] == "VERIFIED_ZERO_FP_CELLS":
        raise AuditError("SiliconSkillReceipt yosys_status=VERIFIED_ZERO_FP_CELLS contradicts yosys_available=false.")
    zfa = vrtl["zero_float_audit"]
    if not isinstance(zfa, Mapping) or set(zfa.keys()) != {
        "contains_float",
        "fp_violation_count",
        "status",
    }:
        raise AuditError("SiliconSkillReceipt invalid zero_float_audit object.")
    if type(zfa["contains_float"]) is not bool:
        raise AuditError("SiliconSkillReceipt zero_float_audit.contains_float must be bool.")
    fp_vc = _req_stage11_int(zfa["fp_violation_count"], "fp_violation_count", lo=0)
    if zfa["status"] not in ("PASS", "FAIL_FLOAT_LEAK"):
        raise AuditError("SiliconSkillReceipt invalid zero_float_audit.status.")
    if (zfa["status"] == "PASS") != (fp_vc == 0 and zfa["contains_float"] is False):
        raise AuditError("SiliconSkillReceipt zero_float_audit internal contradiction.")

    fwp = bundle["four_way_parity"]
    if not isinstance(fwp, Mapping) or set(fwp.keys()) != {
        "all_four_substrates_bit_identical",
        "extreme_i32_vectors_included",
        "mismatches_py_vs_vdna_py",
        "mismatches_py_vs_verilog_rtl",
        "mismatches_py_vs_wasm0",
        "output_trace_digest",
        "vectors_tested",
    }:
        raise AuditError("SiliconSkillReceipt invalid four_way_parity object.")
    vectors_tested = _req_stage11_int(fwp["vectors_tested"], "vectors_tested", lo=1)
    mm_vp = _req_stage11_int(fwp["mismatches_py_vs_vdna_py"], "mismatches_py_vs_vdna_py", lo=0, hi=vectors_tested)
    mm_w0 = _req_stage11_int(fwp["mismatches_py_vs_wasm0"], "mismatches_py_vs_wasm0", lo=0, hi=vectors_tested)
    mm_rtl = _req_stage11_int(fwp["mismatches_py_vs_verilog_rtl"], "mismatches_py_vs_verilog_rtl", lo=0, hi=vectors_tested)
    if type(fwp["extreme_i32_vectors_included"]) is not bool or type(fwp["all_four_substrates_bit_identical"]) is not bool:
        raise AuditError("SiliconSkillReceipt parity flags must be bool.")
    _require_sha256_hex(fwp["output_trace_digest"], "output_trace_digest")

    if verdict == "VERIFIED_FOUR_WAY_SILICON_PARITY":
        if (
            fwp["all_four_substrates_bit_identical"] is not True
            or mm_vp != 0
            or mm_w0 != 0
            or mm_rtl != 0
            or wasm_imports != 0
            or vrtl["iverilog_compiled"] is not True
            or vrtl["iverilog_zero_warnings"] is not True
            or zfa["status"] != "PASS"
            or lean["zero_sorry_verified"] is not True
        ):
            raise AuditError("VERIFIED_FOUR_WAY_SILICON_PARITY contradicts parity/WASM0/RTL/Lean invariants.")
    else:
        if fwp["all_four_substrates_bit_identical"] is not False:
            raise AuditError("Refused SiliconSkillReceipt must have all_four_substrates_bit_identical == false.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.silicon-skill-receipt.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("SiliconSkillReceipt receipt_digest mismatch.")
    return {
        "all_four_substrates_bit_identical": fwp["all_four_substrates_bit_identical"],
        "input_size": input_size,
        "layer_count": layer_count,
        "output_size": output_size,
        "receipt_digest": exp_rdg,
        "skill_name": skill_name,
        "status": "PASS",
        "vectors_tested": vectors_tested,
        "verdict": verdict,
    }


# ============================================================================
# 7N. Stage 23 Standalone Auditor (`vl.online-compounding.v1`, #33)
# ============================================================================

_ONLINE_COMPOUNDING_STATUSES: frozenset[str] = frozenset({
    "VERIFIED_ONLINE_COMPOUNDING",
    "REFUSED_ONLINE_COMPOUNDING",
})


def audit_online_compounding_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verifier for Stage 23 `vl.online-compounding.v1` (HTTP-206 + EG2 + Cold-Start)."""
    if not isinstance(bundle, Mapping):
        raise AuditError("OnlineCompoundingReceipt must be a JSON object.")
    expected_keys = {
        "cell0_federation",
        "cold_start_continuity",
        "contains_float",
        "eg2_gtnd_compounding",
        "http206_virtualization",
        "receipt_digest",
        "schema",
        "status",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("OnlineCompoundingReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.online-compounding.v1":
        raise AuditError("OnlineCompoundingReceipt schema must be vl.online-compounding.v1.")
    if bundle["contains_float"] is not False:
        raise AuditError("OnlineCompoundingReceipt must declare contains_float == false.")

    verdict = bundle["status"]
    if type(verdict) is not str or verdict not in _ONLINE_COMPOUNDING_STATUSES:
        raise AuditError(f"OnlineCompoundingReceipt invalid status: {verdict!r}.")

    hv = bundle["http206_virtualization"]
    if not isinstance(hv, Mapping) or set(hv.keys()) != {
        "external_total_bytes",
        "http_206_requests",
        "http_412_drift_refused",
        "http_412_server_responses",
        "library_uncorrupted_on_412",
        "local_bytes_transferred",
        "matroid_selected_sensor_count",
        "matroid_total_cost",
        "virtualization_ratio_x",
    }:
        raise AuditError("OnlineCompoundingReceipt invalid http206_virtualization object.")
    ext_b = _req_stage11_int(hv["external_total_bytes"], "external_total_bytes", lo=1)
    loc_b = _req_stage11_int(hv["local_bytes_transferred"], "local_bytes_transferred", lo=1)
    vratio = _req_stage11_int(hv["virtualization_ratio_x"], "virtualization_ratio_x", lo=0)
    if vratio != ext_b // loc_b:
        raise AuditError("OnlineCompoundingReceipt virtualization_ratio_x must equal external // local.")
    _req_stage11_int(hv["http_206_requests"], "http_206_requests", lo=1)
    h412_n = _req_stage11_int(hv["http_412_server_responses"], "http_412_server_responses", lo=0)
    _req_stage11_int(hv["matroid_selected_sensor_count"], "matroid_selected_sensor_count", lo=1)
    _req_stage11_int(hv["matroid_total_cost"], "matroid_total_cost", lo=0)
    if type(hv["http_412_drift_refused"]) is not bool or type(hv["library_uncorrupted_on_412"]) is not bool:
        raise AuditError("OnlineCompoundingReceipt http_412 flags must be bool.")

    eg = bundle["eg2_gtnd_compounding"]
    if not isinstance(eg, Mapping) or set(eg.keys()) != {
        "avg_margin_gain_ppm",
        "domains_compounded",
        "final_gtnd_bytes",
        "final_gtnd_sha256",
        "max_base_lsb_drift",
        "max_prior_domain_lsb_drift",
        "recall_after_ppm",
        "recall_before_ppm",
        "sheaf_h1_ppm",
    }:
        raise AuditError("OnlineCompoundingReceipt invalid eg2_gtnd_compounding object.")
    doms = _req_stage11_int(eg["domains_compounded"], "domains_compounded", lo=1)
    _req_stage11_int(eg["final_gtnd_bytes"], "final_gtnd_bytes", lo=64)
    _require_sha256_hex(eg["final_gtnd_sha256"], "final_gtnd_sha256")
    rb = _req_stage11_int(eg["recall_before_ppm"], "recall_before_ppm", lo=0, hi=1_000_000)
    ra = _req_stage11_int(eg["recall_after_ppm"], "recall_after_ppm", lo=0, hi=1_000_000)
    mg = _req_stage11_int(eg["avg_margin_gain_ppm"], "avg_margin_gain_ppm", lo=-2_000_000, hi=2_000_000)
    base_drift = _req_stage11_int(eg["max_base_lsb_drift"], "max_base_lsb_drift", lo=0)
    prior_drift = _req_stage11_int(eg["max_prior_domain_lsb_drift"], "max_prior_domain_lsb_drift", lo=0)
    h1_ppm = _req_stage11_int(eg["sheaf_h1_ppm"], "sheaf_h1_ppm", lo=0)

    cs = bundle["cold_start_continuity"]
    if not isinstance(cs, Mapping) or set(cs.keys()) != {
        "cold_start_distinct_pid",
        "holonomy_chain_verified_on_resume",
        "lineage_generation_after",
        "reorder_tamper_refused",
        "rollback_tamper_refused",
        "torn_tail_detected_and_truncated",
        "total_epochs_committed",
    }:
        raise AuditError("OnlineCompoundingReceipt invalid cold_start_continuity object.")
    for bf in (
        "cold_start_distinct_pid",
        "holonomy_chain_verified_on_resume",
        "reorder_tamper_refused",
        "rollback_tamper_refused",
        "torn_tail_detected_and_truncated",
    ):
        if type(cs[bf]) is not bool:
            raise AuditError(f"OnlineCompoundingReceipt cold_start_continuity.{bf} must be bool.")
    _req_stage11_int(cs["lineage_generation_after"], "lineage_generation_after", lo=1)
    epochs = _req_stage11_int(cs["total_epochs_committed"], "total_epochs_committed", lo=1)

    c0 = bundle["cell0_federation"]
    if not isinstance(c0, Mapping) or set(c0.keys()) != {
        "atlas_digest",
        "capabilities_published",
        "public_safe",
    }:
        raise AuditError("OnlineCompoundingReceipt invalid cell0_federation object.")
    _require_sha256_hex(c0["atlas_digest"], "atlas_digest")
    _req_stage11_int(c0["capabilities_published"], "capabilities_published", lo=1)
    if type(c0["public_safe"]) is not bool:
        raise AuditError("OnlineCompoundingReceipt cell0_federation.public_safe must be bool.")

    if verdict == "VERIFIED_ONLINE_COMPOUNDING" and (
        vratio < 1000
        or hv["http_412_drift_refused"] is not True
        or h412_n < 1
        or hv["library_uncorrupted_on_412"] is not True
        or ra <= rb
        or mg <= 0
        or base_drift != 0
        or prior_drift != 0
        or h1_ppm != 0
        or cs["cold_start_distinct_pid"] is not True
        or cs["torn_tail_detected_and_truncated"] is not True
        or cs["holonomy_chain_verified_on_resume"] is not True
        or cs["reorder_tamper_refused"] is not True
        or cs["rollback_tamper_refused"] is not True
        or epochs != doms
        or c0["public_safe"] is not True
    ):
        raise AuditError("VERIFIED_ONLINE_COMPOUNDING contradicts Stage 23 invariants.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.online-compounding.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("OnlineCompoundingReceipt receipt_digest mismatch.")
    return {
        "avg_margin_gain_ppm": mg,
        "domains_compounded": doms,
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "verdict": verdict,
        "virtualization_ratio_x": vratio,
    }


# ============================================================================
# 7O. Stage 24 Standalone Auditor (`vl.ontology-extension.v1`, #34)
# ============================================================================

_ONTOLOGY_EXTENSION_STATUSES: frozenset[str] = frozenset({
    "COVERING_EXTENSION_SYNTHESIZED",
    "IRREDUCIBLE_CONTRADICTION",
    "ALREADY_FLAT_CONSISTENT",
})


def audit_ontology_extension_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verifier for Stage 24 `vl.ontology-extension.v1` (U2.1 Covering Extensions)."""
    if not isinstance(bundle, Mapping):
        raise AuditError("OntologyExtensionReceipt must be a JSON object.")
    expected_keys = {
        "contains_float",
        "irreducible_control",
        "lean_proof",
        "linear_covering_extension",
        "receipt_digest",
        "schema",
        "sheaf_covering_extensions",
        "status",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("OntologyExtensionReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.ontology-extension.v1":
        raise AuditError("OntologyExtensionReceipt schema must be vl.ontology-extension.v1.")
    if bundle["contains_float"] is not False:
        raise AuditError("OntologyExtensionReceipt must declare contains_float == false.")

    verdict = bundle["status"]
    if type(verdict) is not str or verdict not in _ONTOLOGY_EXTENSION_STATUSES:
        raise AuditError(f"OntologyExtensionReceipt invalid status: {verdict!r}.")

    lp = bundle["lean_proof"]
    if not isinstance(lp, Mapping) or set(lp.keys()) != {
        "lean_file_sha256",
        "module",
        "zero_sorry_verified",
    }:
        raise AuditError("OntologyExtensionReceipt invalid lean_proof object.")
    _require_sha256_hex(lp["lean_file_sha256"], "lean_file_sha256")
    if lp["module"] != "VLMath.Core.ObstructionCoveringExtension":
        raise AuditError("OntologyExtensionReceipt invalid lean_proof.module.")
    if type(lp["zero_sorry_verified"]) is not bool:
        raise AuditError("OntologyExtensionReceipt zero_sorry_verified must be bool.")

    ic = bundle["irreducible_control"]
    if not isinstance(ic, Mapping) or set(ic.keys()) != {
        "contradiction_refused",
        "lifted_consistent",
        "status",
    }:
        raise AuditError("OntologyExtensionReceipt invalid irreducible_control object.")
    if type(ic["contradiction_refused"]) is not bool or type(ic["lifted_consistent"]) is not bool:
        raise AuditError("OntologyExtensionReceipt irreducible_control flags must be bool.")
    if type(ic["status"]) is not str or ic["status"] not in _ONTOLOGY_EXTENSION_STATUSES:
        raise AuditError("OntologyExtensionReceipt invalid irreducible_control.status.")

    lc = bundle["linear_covering_extension"]
    if not isinstance(lc, Mapping) or set(lc.keys()) != {
        "base_augmented_rank",
        "base_rank",
        "extended_rank",
        "extension_dims_added",
        "flat_consistent",
        "lam_dot_latent_col_nonzero",
        "lifted_consistent",
        "prior_subsystem_max_drift",
        "q16_network_digest",
        "q16_regime_mismatches",
        "status",
        "vlkc_capsule_digest",
    }:
        raise AuditError("OntologyExtensionReceipt invalid linear_covering_extension object.")
    br = _req_stage11_int(lc["base_rank"], "base_rank", lo=0)
    bar = _req_stage11_int(lc["base_augmented_rank"], "base_augmented_rank", lo=br)
    er = _req_stage11_int(lc["extended_rank"], "extended_rank", lo=br)
    dims_added = _req_stage11_int(lc["extension_dims_added"], "extension_dims_added", lo=0)
    prior_drift = _req_stage11_int(lc["prior_subsystem_max_drift"], "prior_subsystem_max_drift", lo=0)
    q16_mm = _req_stage11_int(lc["q16_regime_mismatches"], "q16_regime_mismatches", lo=0)
    _require_sha256_hex(lc["q16_network_digest"], "q16_network_digest")
    _require_sha256_hex(lc["vlkc_capsule_digest"], "vlkc_capsule_digest")
    for bf in ("flat_consistent", "lam_dot_latent_col_nonzero", "lifted_consistent"):
        if type(lc[bf]) is not bool:
            raise AuditError(f"OntologyExtensionReceipt linear_covering_extension.{bf} must be bool.")
    if type(lc["status"]) is not str or lc["status"] not in _ONTOLOGY_EXTENSION_STATUSES:
        raise AuditError("OntologyExtensionReceipt invalid linear_covering_extension.status.")

    sce = bundle["sheaf_covering_extensions"]
    if not isinstance(sce, Mapping) or set(sce.keys()) != {"additive_cycle_p5", "mobius_cycle_p7"}:
        raise AuditError("OntologyExtensionReceipt invalid sheaf_covering_extensions object.")
    for kname, expected_triv in (("additive_cycle_p5", 0), ("mobius_cycle_p7", 1)):
        sc = sce[kname]
        if not isinstance(sc, Mapping) or set(sc.keys()) != {
            "base_patch_max_drift",
            "cover_sheets",
            "flat_h1_nonzero",
            "lifted_h1_zero",
            "monodromy_flat",
            "monodromy_lifted",
            "status",
        }:
            raise AuditError(f"OntologyExtensionReceipt invalid sheaf_covering_extensions.{kname}.")
        sheets = _req_stage11_int(sc["cover_sheets"], f"{kname}.cover_sheets", lo=1)
        bp_drift = _req_stage11_int(sc["base_patch_max_drift"], f"{kname}.base_patch_max_drift", lo=0)
        mflat = _req_stage11_int(sc["monodromy_flat"], f"{kname}.monodromy_flat", lo=0)
        mlift = _req_stage11_int(sc["monodromy_lifted"], f"{kname}.monodromy_lifted", lo=0)
        if type(sc["flat_h1_nonzero"]) is not bool or type(sc["lifted_h1_zero"]) is not bool:
            raise AuditError(f"OntologyExtensionReceipt {kname} h1 flags must be bool.")
        if type(sc["status"]) is not str or sc["status"] not in _ONTOLOGY_EXTENSION_STATUSES:
            raise AuditError(f"OntologyExtensionReceipt invalid {kname}.status.")
        if verdict == "COVERING_EXTENSION_SYNTHESIZED" and (
            sc["flat_h1_nonzero"] is not True
            or sc["lifted_h1_zero"] is not True
            or sheets < 2
            or bp_drift != 0
            or mflat == expected_triv
            or mlift != expected_triv
            or sc["status"] != "COVERING_EXTENSION_SYNTHESIZED"
        ):
            raise AuditError(f"OntologyExtensionReceipt {kname} violates covering trivialization.")

    if verdict == "COVERING_EXTENSION_SYNTHESIZED":
        if (
            lp["zero_sorry_verified"] is not True
            or ic["contradiction_refused"] is not True
            or ic["lifted_consistent"] is not False
            or ic["status"] != "IRREDUCIBLE_CONTRADICTION"
            or lc["flat_consistent"] is not False
            or bar <= br
            or dims_added < 1
            or er < bar
            or lc["lam_dot_latent_col_nonzero"] is not True
            or lc["lifted_consistent"] is not True
            or prior_drift != 0
            or q16_mm != 0
            or lc["status"] != "COVERING_EXTENSION_SYNTHESIZED"
        ):
            raise AuditError("COVERING_EXTENSION_SYNTHESIZED contradicts Stage 24 invariants.")
    elif verdict == "IRREDUCIBLE_CONTRADICTION" and lc["lifted_consistent"] is not False:
        raise AuditError("IRREDUCIBLE_CONTRADICTION must have linear_covering_extension.lifted_consistent=false.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.ontology-extension.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("OntologyExtensionReceipt receipt_digest mismatch.")
    return {
        "extension_dims_added": dims_added,
        "irreducible_refused": ic["contradiction_refused"],
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "verdict": verdict,
    }


# ============================================================================
# 7P. Stage 25 Standalone Auditor (`vl.intention-navigation.v1`, #35)
# ============================================================================

_INTENTION_NAV_STATUSES: frozenset[str] = frozenset({
    "ADMITTED_ACTION_SUFFICIENT_REFRAMING",
    "REFUSED_LOSSY_REFRAMING",
})
_INTENTION_NAV_TRANSFORMS: frozenset[str] = frozenset({
    "Krawtchouk_symmetrization",
    "cofactor_split",
    "dual_polar_reframe",
    "fiber_quotient",
    "invertible_GF2_basis",
})


def audit_intention_navigation_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verifier for Stage 25 `vl.intention-navigation.v1` (U2.2 Intention Manifold)."""
    if not isinstance(bundle, Mapping):
        raise AuditError("IntentionNavigationReceipt must be a JSON object.")
    expected_keys = {
        "contains_float",
        "family1_entangled_nfsr",
        "family2_xor_sat_krawtchouk",
        "family3_temp_cofactor_quotient",
        "lean_proof",
        "lossy_reframing_refused",
        "receipt_digest",
        "schema",
        "status",
        "transforms_verified",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("IntentionNavigationReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.intention-navigation.v1":
        raise AuditError("IntentionNavigationReceipt schema must be vl.intention-navigation.v1.")
    if bundle["contains_float"] is not False:
        raise AuditError("IntentionNavigationReceipt must declare contains_float == false.")

    verdict = bundle["status"]
    if type(verdict) is not str or verdict not in _INTENTION_NAV_STATUSES:
        raise AuditError(f"IntentionNavigationReceipt invalid status: {verdict!r}.")
    if type(bundle["lossy_reframing_refused"]) is not bool:
        raise AuditError("IntentionNavigationReceipt lossy_reframing_refused must be bool.")

    tv = bundle["transforms_verified"]
    if not isinstance(tv, list) or not tv or sorted(set(tv)) != tv:
        raise AuditError("IntentionNavigationReceipt transforms_verified must be sorted unique non-empty list.")
    for t in tv:
        if type(t) is not str or t not in _INTENTION_NAV_TRANSFORMS:
            raise AuditError(f"IntentionNavigationReceipt invalid transform: {t!r}.")

    lp = bundle["lean_proof"]
    if not isinstance(lp, Mapping) or set(lp.keys()) != {
        "lean_file_sha256",
        "module",
        "zero_sorry_verified",
    }:
        raise AuditError("IntentionNavigationReceipt invalid lean_proof object.")
    _require_sha256_hex(lp["lean_file_sha256"], "lean_file_sha256")
    if lp["module"] != "VLMath.Core.IntentionReframingSoundness":
        raise AuditError("IntentionNavigationReceipt invalid lean_proof.module.")
    if type(lp["zero_sorry_verified"]) is not bool:
        raise AuditError("IntentionNavigationReceipt zero_sorry_verified must be bool.")

    f1 = bundle["family1_entangled_nfsr"]
    if not isinstance(f1, Mapping) or set(f1.keys()) != {
        "anf_monomials_after",
        "anf_monomials_before",
        "core_subspace_dim",
        "external_checker_verified",
        "horizon_predicted_bit",
        "horizon_steps",
        "koopman_dim_after",
        "koopman_dim_before_cap",
        "naive_hit_koopman_wall",
        "state_width",
        "status",
        "transform",
    }:
        raise AuditError("IntentionNavigationReceipt invalid family1_entangled_nfsr object.")
    k_after = _req_stage11_int(f1["koopman_dim_after"], "koopman_dim_after", lo=1, hi=512)
    k_before = _req_stage11_int(f1["koopman_dim_before_cap"], "koopman_dim_before_cap", lo=1)
    _req_stage11_int(f1["anf_monomials_after"], "anf_monomials_after", lo=0)
    _req_stage11_int(f1["anf_monomials_before"], "anf_monomials_before", lo=0)
    _req_stage11_int(f1["core_subspace_dim"], "core_subspace_dim", lo=1)
    _req_stage11_int(f1["horizon_predicted_bit"], "horizon_predicted_bit", lo=0, hi=1)
    _req_stage11_int(f1["horizon_steps"], "horizon_steps", lo=0)
    _req_stage11_int(f1["state_width"], "state_width", lo=1)
    if type(f1["external_checker_verified"]) is not bool or type(f1["naive_hit_koopman_wall"]) is not bool:
        raise AuditError("IntentionNavigationReceipt family1 bool flags invalid.")
    if type(f1["status"]) is not str or f1["status"] not in _INTENTION_NAV_STATUSES:
        raise AuditError("IntentionNavigationReceipt family1 invalid status.")
    if type(f1["transform"]) is not str or f1["transform"] not in _INTENTION_NAV_TRANSFORMS:
        raise AuditError("IntentionNavigationReceipt family1 invalid transform.")

    f2 = bundle["family2_xor_sat_krawtchouk"]
    if not isinstance(f2, Mapping) or set(f2.keys()) != {
        "dual_polar_external_verified",
        "dual_polar_naive_nodes",
        "dual_polar_naive_status",
        "dual_polar_pivot_steps",
        "dual_polar_vars",
        "krawtchouk_naive_states",
        "krawtchouk_orbits_checked",
        "krawtchouk_unsat_certified",
        "status",
        "transforms",
    }:
        raise AuditError("IntentionNavigationReceipt invalid family2_xor_sat_krawtchouk object.")
    pivots = _req_stage11_int(f2["dual_polar_pivot_steps"], "dual_polar_pivot_steps", lo=1)
    naive_nodes = _req_stage11_int(f2["dual_polar_naive_nodes"], "dual_polar_naive_nodes", lo=1)
    _req_stage11_int(f2["dual_polar_vars"], "dual_polar_vars", lo=1)
    orbits = _req_stage11_int(f2["krawtchouk_orbits_checked"], "krawtchouk_orbits_checked", lo=1)
    naive_states = _req_stage11_int(f2["krawtchouk_naive_states"], "krawtchouk_naive_states", lo=2)
    if type(f2["dual_polar_external_verified"]) is not bool or type(f2["krawtchouk_unsat_certified"]) is not bool:
        raise AuditError("IntentionNavigationReceipt family2 bool flags invalid.")
    if type(f2["dual_polar_naive_status"]) is not str or not f2["dual_polar_naive_status"].strip():
        raise AuditError("IntentionNavigationReceipt family2 invalid dual_polar_naive_status.")
    if type(f2["status"]) is not str or f2["status"] not in _INTENTION_NAV_STATUSES:
        raise AuditError("IntentionNavigationReceipt family2 invalid status.")
    if not isinstance(f2["transforms"], list) or not all(
        type(t) is str and t in _INTENTION_NAV_TRANSFORMS for t in f2["transforms"]
    ):
        raise AuditError("IntentionNavigationReceipt family2 invalid transforms.")

    f3 = bundle["family3_temp_cofactor_quotient"]
    if not isinstance(f3, Mapping) or set(f3.keys()) != {
        "cofactor_slice_cardinality",
        "dropped_irrelevant_dims",
        "external_checker_verified",
        "lifted_mismatches",
        "lossy_collision_witness",
        "lossy_reframing_refused",
        "naive_best_correct_of_16",
        "naive_monolithic_solved",
        "navigable_compute_fibre_states",
        "original_domain_cardinality",
        "q16_network_digest",
        "quotient_cardinality",
        "status",
        "transforms",
    }:
        raise AuditError("IntentionNavigationReceipt invalid family3_temp_cofactor_quotient object.")
    orig_card = _req_stage11_int(f3["original_domain_cardinality"], "original_domain_cardinality", lo=2)
    quot_card = _req_stage11_int(f3["quotient_cardinality"], "quotient_cardinality", lo=1)
    cof_card = _req_stage11_int(f3["cofactor_slice_cardinality"], "cofactor_slice_cardinality", lo=1)
    lifted_mm = _req_stage11_int(f3["lifted_mismatches"], "lifted_mismatches", lo=0)
    _req_stage11_int(f3["naive_best_correct_of_16"], "naive_best_correct_of_16", lo=0, hi=16)
    _req_stage11_int(f3["navigable_compute_fibre_states"], "navigable_compute_fibre_states", lo=1)
    _require_sha256_hex(f3["q16_network_digest"], "q16_network_digest")
    if (
        type(f3["external_checker_verified"]) is not bool
        or type(f3["lossy_reframing_refused"]) is not bool
        or type(f3["naive_monolithic_solved"]) is not bool
    ):
        raise AuditError("IntentionNavigationReceipt family3 bool flags invalid.")
    if not isinstance(f3["dropped_irrelevant_dims"], list) or not all(
        type(d) is int and d >= 0 for d in f3["dropped_irrelevant_dims"]
    ):
        raise AuditError("IntentionNavigationReceipt family3 dropped_irrelevant_dims invalid.")
    if f3["lossy_collision_witness"] is not None and (
        not isinstance(f3["lossy_collision_witness"], list)
        or len(f3["lossy_collision_witness"]) != 2
        or not all(type(x) is int and x >= 0 for x in f3["lossy_collision_witness"])
    ):
        raise AuditError("IntentionNavigationReceipt family3 lossy_collision_witness invalid.")
    if type(f3["status"]) is not str or f3["status"] not in _INTENTION_NAV_STATUSES:
        raise AuditError("IntentionNavigationReceipt family3 invalid status.")
    if not isinstance(f3["transforms"], list) or not all(
        type(t) is str and t in _INTENTION_NAV_TRANSFORMS for t in f3["transforms"]
    ):
        raise AuditError("IntentionNavigationReceipt family3 invalid transforms.")

    if verdict == "ADMITTED_ACTION_SUFFICIENT_REFRAMING":
        if (
            lp["zero_sorry_verified"] is not True
            or bundle["lossy_reframing_refused"] is not True
            or f1["external_checker_verified"] is not True
            or f1["naive_hit_koopman_wall"] is not True
            or k_after >= k_before
            or f2["dual_polar_external_verified"] is not True
            or pivots >= naive_nodes
            or f2["krawtchouk_unsat_certified"] is not True
            or orbits >= naive_states
            or f3["external_checker_verified"] is not True
            or f3["lossy_reframing_refused"] is not True
            or lifted_mm != 0
            or not (cof_card < quot_card < orig_card)
        ):
            raise AuditError("ADMITTED_ACTION_SUFFICIENT_REFRAMING contradicts Stage 25 invariants.")
    elif bundle["lossy_reframing_refused"] is not True:
        raise AuditError("REFUSED_LOSSY_REFRAMING must have lossy_reframing_refused=true.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.intention-navigation.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("IntentionNavigationReceipt receipt_digest mismatch.")
    return {
        "koopman_dim_after": k_after,
        "lossy_reframing_refused": bundle["lossy_reframing_refused"],
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "transforms_count": len(tv),
        "verdict": verdict,
    }


# ============================================================================
# 7Q. Stage 26 Standalone Auditor (`vl.polyphonic-bridge.v1`, #36)
# ============================================================================

_POLYPHONIC_STATUSES: frozenset[str] = frozenset({
    "VERIFIED_POLYPHONIC_COMMONS",
    "REFUSED_POLYPHONIC_COMMONS",
})
_K5_2I_CLASSES: frozenset[str] = frozenset({
    "CLASS_0_FLAT_TRIVIAL",
    "CLASS_1_SPINOR_FLIP_Z2",
    "CLASS_2_QUATERNION_ORDER4",
    "CLASS_3_TRIADIC_TWIST_ORDER3_6",
    "CLASS_4_ICOSAHEDRAL_PENTAGON_ORDER5_10",
})


def audit_polyphonic_bridge_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verifier for Stage 26 `vl.polyphonic-bridge.v1` (Polyphonic Commons)."""
    if not isinstance(bundle, Mapping):
        raise AuditError("PolyphonicBridgeReceipt must be a JSON object.")
    expected_keys = {
        "byzantine_defense",
        "commons_merge",
        "contains_float",
        "holonomy_sealing",
        "perspective_bridge",
        "receipt_digest",
        "schema",
        "status",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("PolyphonicBridgeReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.polyphonic-bridge.v1":
        raise AuditError("PolyphonicBridgeReceipt schema must be vl.polyphonic-bridge.v1.")
    if bundle["contains_float"] is not False:
        raise AuditError("PolyphonicBridgeReceipt must declare contains_float == false.")

    verdict = bundle["status"]
    if type(verdict) is not str or verdict not in _POLYPHONIC_STATUSES:
        raise AuditError(f"PolyphonicBridgeReceipt invalid status: {verdict!r}.")

    cm = bundle["commons_merge"]
    if not isinstance(cm, Mapping) or set(cm.keys()) != {
        "base_lsb_drift",
        "commons_gtnd_bytes",
        "commons_gtnd_sha256",
        "distinct_worker_pids",
        "honest_minds_count",
        "honest_sheaf_h1_ppm",
        "max_honest_local_forgetting_lsb",
    }:
        raise AuditError("PolyphonicBridgeReceipt invalid commons_merge object.")
    honest_n = _req_stage11_int(cm["honest_minds_count"], "honest_minds_count", lo=1)
    _req_stage11_int(cm["commons_gtnd_bytes"], "commons_gtnd_bytes", lo=64)
    _require_sha256_hex(cm["commons_gtnd_sha256"], "commons_gtnd_sha256")
    h1_hon = _req_stage11_int(cm["honest_sheaf_h1_ppm"], "honest_sheaf_h1_ppm", lo=0)
    max_forg = _req_stage11_int(cm["max_honest_local_forgetting_lsb"], "max_honest_local_forgetting_lsb", lo=0)
    base_d = _req_stage11_int(cm["base_lsb_drift"], "base_lsb_drift", lo=0)
    if type(cm["distinct_worker_pids"]) is not bool:
        raise AuditError("PolyphonicBridgeReceipt distinct_worker_pids must be bool.")

    hs = bundle["holonomy_sealing"]
    if not isinstance(hs, Mapping) or set(hs.keys()) != {
        "encounters_sealed",
        "holonomy_reorder_refused",
        "istar8_seal_digest",
    }:
        raise AuditError("PolyphonicBridgeReceipt invalid holonomy_sealing object.")
    _req_stage11_int(hs["encounters_sealed"], "encounters_sealed", lo=2)
    _require_sha256_hex(hs["istar8_seal_digest"], "istar8_seal_digest")
    if type(hs["holonomy_reorder_refused"]) is not bool:
        raise AuditError("PolyphonicBridgeReceipt holonomy_reorder_refused must be bool.")

    pb = bundle["perspective_bridge"]
    if not isinstance(pb, Mapping) or set(pb.keys()) != {
        "best_single_mind_accuracy_ppm",
        "bridge_accuracy_gain_ppm",
        "bridge_joint_accuracy_ppm",
        "extension_dims_added",
        "flat_consistent",
        "lifted_consistent",
        "prior_projection_max_drift",
    }:
        raise AuditError("PolyphonicBridgeReceipt invalid perspective_bridge object.")
    bsm = _req_stage11_int(pb["best_single_mind_accuracy_ppm"], "best_single_mind_accuracy_ppm", lo=0, hi=1_000_000)
    bja = _req_stage11_int(pb["bridge_joint_accuracy_ppm"], "bridge_joint_accuracy_ppm", lo=0, hi=1_000_000)
    bg = _req_stage11_int(pb["bridge_accuracy_gain_ppm"], "bridge_accuracy_gain_ppm", lo=-1_000_000, hi=1_000_000)
    if bg != bja - bsm:
        raise AuditError("PolyphonicBridgeReceipt bridge_accuracy_gain_ppm != joint - single.")
    _req_stage11_int(pb["extension_dims_added"], "extension_dims_added", lo=1)
    proj_drift = _req_stage11_int(pb["prior_projection_max_drift"], "prior_projection_max_drift", lo=0)
    if type(pb["flat_consistent"]) is not bool or type(pb["lifted_consistent"]) is not bool:
        raise AuditError("PolyphonicBridgeReceipt bridge consistency flags must be bool.")

    bd = bundle["byzantine_defense"]
    if not isinstance(bd, Mapping) or set(bd.keys()) != {
        "attacks_injected",
        "attacks_refused",
        "commons_gtnd_uncorrupted",
        "k5_conflict_receipt",
    }:
        raise AuditError("PolyphonicBridgeReceipt invalid byzantine_defense object.")
    att_in = _req_stage11_int(bd["attacks_injected"], "attacks_injected", lo=1)
    att_ref = _req_stage11_int(bd["attacks_refused"], "attacks_refused", lo=0, hi=att_in)
    if type(bd["commons_gtnd_uncorrupted"]) is not bool:
        raise AuditError("PolyphonicBridgeReceipt commons_gtnd_uncorrupted must be bool.")
    k5 = bd["k5_conflict_receipt"]
    if not isinstance(k5, Mapping) or set(k5.keys()) != {
        "accused_mind_id",
        "conflict_digest",
        "contradiction_refused",
        "gtnd_collision_refused",
        "gtnd_h1_obstruction_ppm",
        "k5_2i_class",
        "k5_2i_monodromy_elem",
        "k5_twist_refused",
        "schema",
    } or k5["schema"] != "savce.k5-conflict-receipt.v1":
        raise AuditError("PolyphonicBridgeReceipt invalid k5_conflict_receipt.")
    if type(k5["accused_mind_id"]) is not str or not k5["accused_mind_id"].strip():
        raise AuditError("PolyphonicBridgeReceipt invalid k5 accused_mind_id.")
    k5_h1_ppm = _req_stage11_int(k5["gtnd_h1_obstruction_ppm"], "gtnd_h1_obstruction_ppm", lo=0)
    k5_elem = _req_stage11_int(k5["k5_2i_monodromy_elem"], "k5_2i_monodromy_elem", lo=0, hi=119)
    for k5bf in ("contradiction_refused", "gtnd_collision_refused", "k5_twist_refused"):
        if type(k5[k5bf]) is not bool:
            raise AuditError(f"PolyphonicBridgeReceipt k5_conflict_receipt.{k5bf} must be bool.")
    k5_cls = k5["k5_2i_class"]
    if type(k5_cls) is not str or k5_cls not in _K5_2I_CLASSES:
        raise AuditError(f"PolyphonicBridgeReceipt invalid k5_2i_class: {k5_cls!r}.")
    k5_decl = _require_sha256_hex(k5["conflict_digest"], "conflict_digest")
    k5_body = {k: v for k, v in k5.items() if k != "conflict_digest"}
    if k5_decl != domain_digest("savce.k5-conflict-receipt.v1", k5_body):
        raise AuditError("PolyphonicBridgeReceipt k5_conflict_receipt digest mismatch.")

    if verdict == "VERIFIED_POLYPHONIC_COMMONS" and (
        honest_n < 3
        or cm["distinct_worker_pids"] is not True
        or h1_hon != 0
        or max_forg != 0
        or base_d != 0
        or hs["holonomy_reorder_refused"] is not True
        or pb["flat_consistent"] is not False
        or pb["lifted_consistent"] is not True
        or proj_drift != 0
        or bg <= 0
        or att_ref != att_in
        or bd["commons_gtnd_uncorrupted"] is not True
        or k5_cls == "CLASS_0_FLAT_TRIVIAL"
        or k5_elem == 0
        or k5_h1_ppm <= 0
        or k5["contradiction_refused"] is not True
        or k5["gtnd_collision_refused"] is not True
        or k5["k5_twist_refused"] is not True
    ):
        raise AuditError("VERIFIED_POLYPHONIC_COMMONS contradicts Stage 26 invariants.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.polyphonic-bridge.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("PolyphonicBridgeReceipt receipt_digest mismatch.")
    return {
        "attacks_refused": att_ref,
        "bridge_accuracy_gain_ppm": bg,
        "honest_minds_count": honest_n,
        "max_honest_local_forgetting_lsb": max_forg,
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "verdict": verdict,
    }


# ============================================================================
# 7R. Stage 27 Standalone Auditor (`vl.epistemic-physics.v1`, #37)
# ============================================================================

_EPISTEMIC_PHYSICS_STATUSES: frozenset[str] = frozenset({
    "VERIFIED_FIVE_SUBSTRATE_EPISTEMIC_PHYSICS",
    "REFUSED_EPISTEMIC_PHYSICS",
})


def audit_epistemic_physics_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verifier for Stage 27 `vl.epistemic-physics.v1` (5-Substrate Epistemic Physics)."""
    if not isinstance(bundle, Mapping):
        raise AuditError("EpistemicPhysicsReceipt must be a JSON object.")
    expected_keys = {
        "contains_float",
        "obstruction_and_u2_lift",
        "receipt_digest",
        "schema",
        "status",
        "substrate1_lean4_spine",
        "substrate2_wasm0_nuclei",
        "substrate3_verilog_rtl",
        "substrate4_acoustic_wav_qpsk",
        "substrate5_vdna_crn_wgsl",
        "substrates_verified_count",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("EpistemicPhysicsReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.epistemic-physics.v1":
        raise AuditError("EpistemicPhysicsReceipt schema must be vl.epistemic-physics.v1.")
    if bundle["contains_float"] is not False:
        raise AuditError("EpistemicPhysicsReceipt must declare contains_float == false.")

    verdict = bundle["status"]
    if type(verdict) is not str or verdict not in _EPISTEMIC_PHYSICS_STATUSES:
        raise AuditError(f"EpistemicPhysicsReceipt invalid status: {verdict!r}.")
    sub_cnt = _req_stage11_int(bundle["substrates_verified_count"], "substrates_verified_count", lo=0, hi=5)

    ob = bundle["obstruction_and_u2_lift"]
    if not isinstance(ob, Mapping) or set(ob.keys()) != {
        "compensated_q16_decoded_exact",
        "flat_gate_naive_admitted",
        "flat_gate_obstructed",
        "q16_compensator_digest",
        "stage24_covering_status",
        "stage24_prior_drift",
        "stage25_reframing_status",
    }:
        raise AuditError("EpistemicPhysicsReceipt invalid obstruction_and_u2_lift.")
    _require_sha256_hex(ob["q16_compensator_digest"], "q16_compensator_digest")
    naive_adm = _req_stage11_int(ob["flat_gate_naive_admitted"], "flat_gate_naive_admitted", lo=0)
    s24_drift = _req_stage11_int(ob["stage24_prior_drift"], "stage24_prior_drift", lo=0)
    if type(ob["flat_gate_obstructed"]) is not bool or type(ob["compensated_q16_decoded_exact"]) is not bool:
        raise AuditError("EpistemicPhysicsReceipt obstruction bool flags invalid.")
    if type(ob["stage24_covering_status"]) is not str or not ob["stage24_covering_status"].strip():
        raise AuditError("EpistemicPhysicsReceipt stage24_covering_status must be non-empty string.")
    if type(ob["stage25_reframing_status"]) is not str or not ob["stage25_reframing_status"].strip():
        raise AuditError("EpistemicPhysicsReceipt stage25_reframing_status must be non-empty string.")

    s1 = bundle["substrate1_lean4_spine"]
    if not isinstance(s1, Mapping) or set(s1.keys()) != {"all_four_modules_zero_sorry_zero_axiom", "modules_sha256"}:
        raise AuditError("EpistemicPhysicsReceipt invalid substrate1_lean4_spine.")
    if type(s1["all_four_modules_zero_sorry_zero_axiom"]) is not bool:
        raise AuditError("EpistemicPhysicsReceipt substrate1 bool flag invalid.")
    mods = s1["modules_sha256"]
    if not isinstance(mods, Mapping) or set(mods.keys()) != {
        "CrossWaveCompanion",
        "IntentionReframingSoundness",
        "ObstructionCoveringExtension",
        "Q16LoweringSoundness",
    }:
        raise AuditError("EpistemicPhysicsReceipt substrate1 requires exact 4 Lean modules.")
    for mname, msha in mods.items():
        _require_sha256_hex(msha, f"modules_sha256.{mname}")

    s2 = bundle["substrate2_wasm0_nuclei"]
    if not isinstance(s2, Mapping) or set(s2.keys()) != {
        "vdna_wasm0_imports",
        "vdna_wasm0_mismatches",
        "vdna_wasm0_sha256",
        "vl_wasm0_imports",
        "vl_wasm0_verified",
    }:
        raise AuditError("EpistemicPhysicsReceipt invalid substrate2_wasm0_nuclei.")
    vdna_imp = _req_stage11_int(s2["vdna_wasm0_imports"], "vdna_wasm0_imports", lo=0)
    vdna_mm = _req_stage11_int(s2["vdna_wasm0_mismatches"], "vdna_wasm0_mismatches", lo=0)
    vl_imp = _req_stage11_int(s2["vl_wasm0_imports"], "vl_wasm0_imports", lo=-1)
    _require_sha256_hex(s2["vdna_wasm0_sha256"], "vdna_wasm0_sha256")
    if type(s2["vl_wasm0_verified"]) is not bool:
        raise AuditError("EpistemicPhysicsReceipt vl_wasm0_verified must be bool.")

    s3 = bundle["substrate3_verilog_rtl"]
    if not isinstance(s3, Mapping) or set(s3.keys()) != {
        "iverilog_compiled",
        "iverilog_zero_warnings",
        "mismatches_py_vs_verilog_rtl",
        "silicon_receipt_digest",
        "vectors_tested",
        "verilog_sha256",
        "zero_float_audit_pass",
    }:
        raise AuditError("EpistemicPhysicsReceipt invalid substrate3_verilog_rtl.")
    rtl_mm = _req_stage11_int(s3["mismatches_py_vs_verilog_rtl"], "mismatches_py_vs_verilog_rtl", lo=0)
    _req_stage11_int(s3["vectors_tested"], "vectors_tested", lo=1)
    _require_sha256_hex(s3["silicon_receipt_digest"], "silicon_receipt_digest")
    _require_sha256_hex(s3["verilog_sha256"], "verilog_sha256")
    for bf in ("iverilog_compiled", "iverilog_zero_warnings", "zero_float_audit_pass"):
        if type(s3[bf]) is not bool:
            raise AuditError(f"EpistemicPhysicsReceipt substrate3.{bf} must be bool.")

    s4 = bundle["substrate4_acoustic_wav_qpsk"]
    if not isinstance(s4, Mapping) or set(s4.keys()) != {
        "empirical_18khz_wav_decoded_4_of_4",
        "high_noise_low_snr_admitted",
        "high_noise_rayleigh_refused_4_of_4",
        "synthetic_qpsk_wav_decoded_4_of_4",
    }:
        raise AuditError("EpistemicPhysicsReceipt invalid substrate4_acoustic_wav_qpsk.")
    low_adm = _req_stage11_int(s4["high_noise_low_snr_admitted"], "high_noise_low_snr_admitted", lo=0)
    for bf in (
        "empirical_18khz_wav_decoded_4_of_4",
        "high_noise_rayleigh_refused_4_of_4",
        "synthetic_qpsk_wav_decoded_4_of_4",
    ):
        if type(s4[bf]) is not bool:
            raise AuditError(f"EpistemicPhysicsReceipt substrate4.{bf} must be bool.")

    s5 = bundle["substrate5_vdna_crn_wgsl"]
    if not isinstance(s5, Mapping) or set(s5.keys()) != {
        "base_wgsl_sha256",
        "emitted_wgsl_bytes",
        "emitted_wgsl_sha256",
        "vdnat_length_chars",
        "vdnat_sha256",
        "wgsl_zero_float",
    }:
        raise AuditError("EpistemicPhysicsReceipt invalid substrate5_vdna_crn_wgsl.")
    _require_sha256_hex(s5["base_wgsl_sha256"], "base_wgsl_sha256")
    _require_sha256_hex(s5["emitted_wgsl_sha256"], "emitted_wgsl_sha256")
    _require_sha256_hex(s5["vdnat_sha256"], "vdnat_sha256")
    _req_stage11_int(s5["emitted_wgsl_bytes"], "emitted_wgsl_bytes", lo=1)
    _req_stage11_int(s5["vdnat_length_chars"], "vdnat_length_chars", lo=1)
    if type(s5["wgsl_zero_float"]) is not bool:
        raise AuditError("EpistemicPhysicsReceipt wgsl_zero_float must be bool.")

    if verdict == "VERIFIED_FIVE_SUBSTRATE_EPISTEMIC_PHYSICS":
        if (
            sub_cnt != 5
            or ob["flat_gate_obstructed"] is not True
            or naive_adm != 0
            or ob["compensated_q16_decoded_exact"] is not True
            or ob["stage24_covering_status"] != "COVERING_EXTENSION_SYNTHESIZED"
            or ob["stage25_reframing_status"] != "ADMITTED_ACTION_SUFFICIENT_REFRAMING"
            or s24_drift != 0
            or s1["all_four_modules_zero_sorry_zero_axiom"] is not True
            or vdna_imp != 0
            or vdna_mm != 0
            or vl_imp != 0
            or s2["vl_wasm0_verified"] is not True
            or s3["iverilog_compiled"] is not True
            or s3["iverilog_zero_warnings"] is not True
            or s3["zero_float_audit_pass"] is not True
            or rtl_mm != 0
            or s4["synthetic_qpsk_wav_decoded_4_of_4"] is not True
            or s4["empirical_18khz_wav_decoded_4_of_4"] is not True
            or s4["high_noise_rayleigh_refused_4_of_4"] is not True
            or low_adm != 0
            or s5["wgsl_zero_float"] is not True
        ):
            raise AuditError("VERIFIED_FIVE_SUBSTRATE_EPISTEMIC_PHYSICS contradicts Stage 27 invariants.")
    elif sub_cnt == 5:
        raise AuditError("REFUSED_EPISTEMIC_PHYSICS must have substrates_verified_count < 5.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.epistemic-physics.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("EpistemicPhysicsReceipt receipt_digest mismatch.")
    return {
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "substrates_verified_count": sub_cnt,
        "verdict": verdict,
    }


def _sha256_dimacs_stream_py(n_vars: int, clauses: Sequence[Any], label: str) -> str:
    """Validate DIMACS clause list and compute canonical little-endian int32 0-terminated SHA-256."""
    if not isinstance(clauses, list):
        raise AuditError(f"{label} must be a JSON list of clauses.")
    h = hashlib.sha256()
    for c_idx, cl in enumerate(clauses):
        if not isinstance(cl, list):
            raise AuditError(f"{label}[{c_idx}] must be a list of non-zero int literals.")
        for l_idx, lit in enumerate(cl):
            if type(lit) is not int or lit == 0 or abs(lit) > n_vars:
                raise AuditError(f"{label}[{c_idx}][{l_idx}] invalid literal {lit!r} for n_vars={n_vars}.")
            h.update(struct.pack("<i", lit))
        h.update(b"\x00\x00\x00\x00")
    return h.hexdigest()


_STAGE30_ASCII_NONEMPTY_RE = re.compile(r"\A[\x20-\x7e]*[\x21-\x7e][\x20-\x7e]*\Z")
_STAGE30_VERILOG_IDENT_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_$]{0,255}\Z")
_STAGE30_VALID_RUP_LEAN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("VLMath.Core.Stage30ComputationSoundness", "VLMath.Stage30ComputationSoundness.rup_proof_unsat_sound"),
        ("VLMath.Core.Stage30WitnessBridge", "VLMath.Stage30WitnessBridge.checkHintedRUP_unsat_sound"),
        ("VLMath.Core.Stage30WitnessBridge", "VLMath.Stage30WitnessBridge.checkTreeRUP_unsat_sound"),
    }
)


def _normalize_rup_clause_compact_py(
    raw_lits: Sequence[int], n_vars: int, var_map: dict[int, int]
) -> list[int] | None:
    if not raw_lits:
        return []
    enc: list[int] = []
    for d in raw_lits:
        if type(d) is not int or d == 0 or abs(d) > n_vars:
            raise AuditError(f"Invalid RUP literal {d!r} for n_vars={n_vars}.")
        av = abs(d)
        v = var_map.get(av)
        if v is None:
            v = len(var_map)
            var_map[av] = v
        enc.append((v << 1) | (1 if d < 0 else 0))
    enc = sorted(set(enc))
    for i in range(len(enc) - 1):
        if (enc[i] ^ 1) == enc[i + 1]:
            return None
    return enc


def _verify_rup_standalone_py(
    n_vars: int,
    formula_clauses: Sequence[Sequence[int]],
    proof_clauses: Sequence[Sequence[int]],
) -> tuple[bool, str]:
    """Zero-import standalone 2-watched-literal RUP verifier with L0-2WL watch invariant
    and O(total_literals) compact variable remapping (immune to sparse huge-n_vars DoS).
    """
    if not proof_clauses:
        return False, "empty_proof"
    var_map: dict[int, int] = {}
    norm_formula: list[list[int] | None] = [
        _normalize_rup_clause_compact_py(raw, n_vars, var_map) for raw in formula_clauses
    ]
    norm_proof: list[list[int] | None] = [
        _normalize_rup_clause_compact_py(raw, n_vars, var_map) for raw in proof_clauses
    ]
    n_active = len(var_map)
    assigns = [-1] * n_active
    watches: list[list[int]] = [[] for _ in range(2 * n_active)]
    clauses_db: list[list[int]] = []
    trail: list[int] = []

    def lit_val(lit: int) -> int:
        v = assigns[lit >> 1]
        if v == -1:
            return -1
        return 1 if v == (1 - (lit & 1)) else 0

    def bcp(qhead: int) -> bool:
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            false_lit = p ^ 1
            ws = watches[p]
            i = 0
            j = 0
            wlen = len(ws)
            conflict = False
            while i < wlen:
                cid = ws[i]
                cl = clauses_db[cid]
                if cl[0] == false_lit:
                    cl[0], cl[1] = cl[1], cl[0]
                first = cl[0]
                fv = lit_val(first)
                if fv == 1:
                    ws[j] = cid
                    j += 1
                    i += 1
                    continue
                found = False
                for k in range(2, len(cl)):
                    if lit_val(cl[k]) != 0:
                        cl[1], cl[k] = cl[k], cl[1]
                        watches[cl[1] ^ 1].append(cid)
                        found = True
                        break
                if found:
                    i += 1
                    continue
                ws[j] = cid
                j += 1
                i += 1
                if fv == 0:
                    conflict = True
                    while i < wlen:
                        ws[j] = ws[i]
                        j += 1
                        i += 1
                    break
                assigns[first >> 1] = 1 - (first & 1)
                trail.append(first)
            del ws[j:]
            if conflict:
                return True
        return False

    base_unsat = False
    for lits in norm_formula:
        if lits is None:
            continue
        cid = len(clauses_db)
        clauses_db.append(lits)
        if base_unsat:
            continue
        if not lits:
            base_unsat = True
        elif len(lits) == 1:
            l0 = lits[0]
            lv = lit_val(l0)
            if lv == 0:
                base_unsat = True
            elif lv == -1:
                assigns[l0 >> 1] = 1 - (l0 & 1)
                trail.append(l0)
        else:
            watches[lits[0] ^ 1].append(cid)
            watches[lits[1] ^ 1].append(cid)

    if not base_unsat and bcp(0):
        base_unsat = True
    base_len = len(trail)

    derived_empty = False
    n_steps = len(norm_proof)
    for idx, lits in enumerate(norm_proof):
        is_last = idx + 1 == n_steps
        if lits is None:
            if is_last:
                return False, "missing_empty_clause"
            continue
        if not base_unsat:
            rup_ok = False
            for l_enc in lits:
                neg = l_enc ^ 1
                lv = lit_val(neg)
                if lv == 0:
                    rup_ok = True
                    break
                if lv == -1:
                    assigns[neg >> 1] = 1 - (neg & 1)
                    trail.append(neg)
            if not rup_ok:
                rup_ok = bcp(base_len)
            while len(trail) > base_len:
                tlit = trail.pop()
                assigns[tlit >> 1] = -1
            if not rup_ok:
                return False, f"rup_step_failed:{idx}"
        if not lits:
            derived_empty = True
            if not is_last:
                return False, "trailing_clauses_after_empty"
            break
        cid = len(clauses_db)
        clauses_db.append(lits)
        if not base_unsat:
            satisfied_l0 = False
            undef_count = 0
            for k in range(len(lits)):
                lv = lit_val(lits[k])
                if lv == 1:
                    satisfied_l0 = True
                    break
                if lv == -1:
                    lits[undef_count], lits[k] = lits[k], lits[undef_count]
                    undef_count += 1
            if not satisfied_l0:
                if undef_count == 0:
                    base_unsat = True
                elif undef_count == 1:
                    u = lits[0]
                    assigns[u >> 1] = 1 - (u & 1)
                    trail.append(u)
                    if bcp(base_len):
                        base_unsat = True
                    base_len = len(trail)
                else:
                    watches[lits[0] ^ 1].append(cid)
                    watches[lits[1] ^ 1].append(cid)

    if not derived_empty:
        return False, "missing_empty_clause"
    return True, "ok"


def audit_rup_certificate_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Audit Stage 30 `vl.rup-certificate.v1` (#38): zero-float RUP UNSAT / SAT witness receipt.

    In `INLINE_WITNESS` mode, executes full zero-import standalone RUP replay (or raw SAT model
    evaluation) and recomputes canonical little-endian int32 stream SHA-256 digests from scratch.
    """
    if not isinstance(bundle, Mapping):
        raise AuditError("RupCertificateReceipt must be a JSON object.")
    expected_keys = {
        "contains_float",
        "core_formula_clauses",
        "formula_sha256",
        "inline_witness",
        "lean_soundness",
        "n_clauses",
        "n_vars",
        "problem_id",
        "proof_mode",
        "proof_sha256",
        "raw_proof_steps",
        "receipt_digest",
        "schema",
        "status",
        "trimmed_proof_steps",
        "verifiers_passed",
        "wasm_imports",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("RupCertificateReceipt key set mismatch.")
    if bundle["schema"] != "vl.rup-certificate.v1":
        raise AuditError("RupCertificateReceipt schema must be vl.rup-certificate.v1.")
    if bundle["contains_float"] is not False:
        raise AuditError("RupCertificateReceipt must declare contains_float=false.")
    problem_id = bundle["problem_id"]
    if type(problem_id) is not str or len(problem_id) > 256 or _STAGE30_ASCII_NONEMPTY_RE.fullmatch(problem_id) is None:
        raise AuditError("RupCertificateReceipt problem_id must be a non-empty printable ASCII string (<=256 chars).")
    verdict = bundle["status"]
    if verdict not in ("CERTIFIED_UNSAT_RUP", "CERTIFIED_SAT_MODEL", "REFUSED_INVALID_PROOF"):
        raise AuditError(f"RupCertificateReceipt invalid status {verdict!r}.")
    proof_mode = bundle["proof_mode"]
    if proof_mode not in ("INLINE_WITNESS", "EXTERNAL_DIGEST_3WAY"):
        raise AuditError(f"RupCertificateReceipt invalid proof_mode {proof_mode!r}.")

    n_vars = _req_stage11_int(bundle["n_vars"], "n_vars", lo=1, hi=0x7FFF_FFFF)
    n_clauses = _req_stage11_int(bundle["n_clauses"], "n_clauses", lo=1)
    raw_steps = _req_stage11_int(bundle["raw_proof_steps"], "raw_proof_steps", lo=0)
    trim_steps = _req_stage11_int(bundle["trimmed_proof_steps"], "trimmed_proof_steps", lo=0)
    core_cls = _req_stage11_int(bundle["core_formula_clauses"], "core_formula_clauses", lo=0, hi=n_clauses)
    wasm_imp = _req_stage11_int(bundle["wasm_imports"], "wasm_imports", lo=-1)
    formula_sha = _require_sha256_hex(bundle["formula_sha256"], "formula_sha256")
    proof_sha = _require_sha256_hex(bundle["proof_sha256"], "proof_sha256")

    vp = bundle["verifiers_passed"]
    valid_verifiers = {"lean4", "python", "rust", "wasm0"}
    if not isinstance(vp, list) or not all(type(v) is str and v in valid_verifiers for v in vp):
        raise AuditError("RupCertificateReceipt invalid verifiers_passed.")
    if vp != sorted(set(vp)):
        raise AuditError("RupCertificateReceipt verifiers_passed must be sorted and unique.")
    if "wasm0" in vp and wasm_imp != 0:
        raise AuditError("RupCertificateReceipt wasm0 verifier requires wasm_imports == 0.")

    ls = bundle["lean_soundness"]
    if not isinstance(ls, Mapping) or set(ls.keys()) != {
        "lean_file_sha256",
        "module",
        "theorem",
        "zero_sorry_verified",
    }:
        raise AuditError("RupCertificateReceipt invalid lean_soundness.")
    _require_sha256_hex(ls["lean_file_sha256"], "lean_file_sha256")
    if (ls["module"], ls["theorem"]) not in _STAGE30_VALID_RUP_LEAN_PAIRS:
        raise AuditError("RupCertificateReceipt invalid (lean_soundness.module, theorem) pair.")
    if type(ls["zero_sorry_verified"]) is not bool:
        raise AuditError("RupCertificateReceipt zero_sorry_verified must be bool.")
    if "lean4" in vp and (ls["module"] != "VLMath.Core.Stage30WitnessBridge" or ls["zero_sorry_verified"] is not True):
        raise AuditError("RupCertificateReceipt lean4 verifier requires Stage30WitnessBridge + zero_sorry_verified.")

    iw = bundle["inline_witness"]
    inline_replayed = False
    if proof_mode == "INLINE_WITNESS":
        if not isinstance(iw, Mapping) or set(iw.keys()) != {"formula_clauses", "model", "proof_clauses"}:
            raise AuditError("RupCertificateReceipt INLINE_WITNESS requires inline_witness object.")
        f_cls = iw["formula_clauses"]
        if not isinstance(f_cls, list) or len(f_cls) != n_clauses:
            raise AuditError("RupCertificateReceipt inline formula_clauses length != n_clauses.")
        calc_f_sha = _sha256_dimacs_stream_py(n_vars, f_cls, "formula_clauses")
        if calc_f_sha != formula_sha:
            raise AuditError("RupCertificateReceipt inline formula_clauses SHA-256 mismatch.")

        if verdict == "CERTIFIED_UNSAT_RUP":
            if iw["model"] is not None:
                raise AuditError("CERTIFIED_UNSAT_RUP must have inline_witness.model == null.")
            p_cls = iw["proof_clauses"]
            if not isinstance(p_cls, list) or len(p_cls) == 0 or len(p_cls) != trim_steps:
                raise AuditError("CERTIFIED_UNSAT_RUP inline proof_clauses length != trimmed_proof_steps.")
            if trim_steps > raw_steps or core_cls < 1 or ls["zero_sorry_verified"] is not True or not vp:
                raise AuditError("CERTIFIED_UNSAT_RUP violates step/core/Lean/verifier bounds.")
            calc_p_sha = _sha256_dimacs_stream_py(n_vars, p_cls, "proof_clauses")
            if calc_p_sha != proof_sha:
                raise AuditError("CERTIFIED_UNSAT_RUP inline proof_clauses SHA-256 mismatch.")
            ok_rup, err_rup = _verify_rup_standalone_py(n_vars, f_cls, p_cls)
            if not ok_rup:
                raise AuditError(f"CERTIFIED_UNSAT_RUP failed standalone zero-import RUP replay: {err_rup}.")
            inline_replayed = True
        elif verdict == "CERTIFIED_SAT_MODEL":
            if iw["proof_clauses"] is not None or raw_steps != 0 or trim_steps != 0 or core_cls != 0:
                raise AuditError("CERTIFIED_SAT_MODEL must have proof_clauses=null and zero RUP counts.")
            if (
                not vp
                or any(v not in ("python", "rust") for v in vp)
                or wasm_imp != -1
                or ls["zero_sorry_verified"] is not True
            ):
                raise AuditError("CERTIFIED_SAT_MODEL requires python/rust verifiers, wasm_imports=-1, zero_sorry.")
            model = iw["model"]
            if not isinstance(model, list) or len(model) != n_vars or not all(type(b) is int and b in (0, 1) for b in model):
                raise AuditError("CERTIFIED_SAT_MODEL invalid inline model.")
            calc_m_sha = hashlib.sha256(bytes(model)).hexdigest()
            if calc_m_sha != proof_sha:
                raise AuditError("CERTIFIED_SAT_MODEL model SHA-256 mismatch.")
            for c_idx, cl in enumerate(f_cls):
                if not any((lit > 0 and model[lit - 1] == 1) or (lit < 0 and model[-lit - 1] == 0) for lit in cl):
                    raise AuditError(f"CERTIFIED_SAT_MODEL model falsifies clause {c_idx}.")
            inline_replayed = True
        else:
            if vp or core_cls != 0 or trim_steps > raw_steps:
                raise AuditError("REFUSED_INVALID_PROOF must have empty verifiers_passed, core=0, trim<=raw.")
            has_proof = iw["proof_clauses"] is not None
            has_model = iw["model"] is not None
            if has_proof == has_model:
                raise AuditError("REFUSED_INVALID_PROOF INLINE_WITNESS requires exclusively proof_clauses or model.")
            if has_proof:
                p_cls = iw["proof_clauses"]
                if not isinstance(p_cls, list) or len(p_cls) != trim_steps:
                    raise AuditError("REFUSED_INVALID_PROOF proof_clauses must be list matching trimmed_proof_steps.")
                calc_p_sha = _sha256_dimacs_stream_py(n_vars, p_cls, "proof_clauses")
                if calc_p_sha != proof_sha:
                    raise AuditError("REFUSED_INVALID_PROOF inline proof_clauses SHA-256 mismatch.")
                ok_rup, _ = _verify_rup_standalone_py(n_vars, f_cls, p_cls)
                if ok_rup:
                    raise AuditError("REFUSED_INVALID_PROOF falsely refuses a valid RUP proof.")
                inline_replayed = True
            else:
                if raw_steps != 0 or trim_steps != 0:
                    raise AuditError("REFUSED_INVALID_PROOF model refusal requires zero RUP counts.")
                model = iw["model"]
                if not isinstance(model, list) or len(model) != n_vars or not all(type(b) is int and b in (0, 1) for b in model):
                    raise AuditError("REFUSED_INVALID_PROOF invalid inline model.")
                calc_m_sha = hashlib.sha256(bytes(model)).hexdigest()
                if calc_m_sha != proof_sha:
                    raise AuditError("REFUSED_INVALID_PROOF inline model SHA-256 mismatch.")
                all_sat = all(
                    any((lit > 0 and model[lit - 1] == 1) or (lit < 0 and model[-lit - 1] == 0) for lit in cl)
                    for cl in f_cls
                )
                if all_sat:
                    raise AuditError("REFUSED_INVALID_PROOF falsely refuses a valid SAT model.")
                inline_replayed = True
    else:
        if iw is not None:
            raise AuditError("EXTERNAL_DIGEST_3WAY must have inline_witness == null.")
        if verdict == "CERTIFIED_UNSAT_RUP":
            if (
                ls["zero_sorry_verified"] is not True
                or "rust" not in vp
                or "wasm0" not in vp
                or wasm_imp != 0
                or trim_steps < 1
                or trim_steps > raw_steps
                or core_cls < 1
            ):
                raise AuditError("EXTERNAL_DIGEST_3WAY CERTIFIED_UNSAT_RUP contradicts multi-substrate invariants.")
        elif verdict == "CERTIFIED_SAT_MODEL":
            if (
                raw_steps != 0
                or trim_steps != 0
                or core_cls != 0
                or not vp
                or any(v not in ("python", "rust") for v in vp)
                or wasm_imp != -1
                or ls["zero_sorry_verified"] is not True
            ):
                raise AuditError("EXTERNAL_DIGEST_3WAY CERTIFIED_SAT_MODEL contradicts SAT invariants.")
        elif vp or core_cls != 0 or trim_steps > raw_steps:
            raise AuditError("REFUSED_INVALID_PROOF must have empty verifiers_passed, core=0, trim<=raw.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.rup-certificate.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("RupCertificateReceipt receipt_digest mismatch.")
    return {
        "inline_replayed": inline_replayed,
        "n_clauses": n_clauses,
        "n_vars": n_vars,
        "problem_id": problem_id,
        "receipt_digest": exp_rdg,
        "status": "PASS",
        "trimmed_proof_steps": trim_steps,
        "verdict": verdict,
    }


def _reconstruct_handwritten_q16_manifest_py(
    network_name: str,
    n_states: int,
    n_act: int,
    obs_dim: int,
    obs_rows: Sequence[Sequence[int]],
    tr_rows: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Deterministically reconstruct the canonical `tempsynth.q16-network.v1` sparse 2-layer manifest."""
    q16_scale = 65536
    l1_conns = [[[q, q16_scale], [n_states + a, q16_scale]] for q in range(n_states) for a in range(n_act)]
    l1_biases = [-q16_scale] * (n_states * n_act)
    state_rows: list[list[list[int]]] = [[] for _ in range(n_states)]
    obs_out_rows: list[list[list[int]]] = [[] for _ in range(obs_dim)]
    for q in range(n_states):
        for a in range(n_act):
            h_idx = q * n_act + a
            nxt_q = tr_rows[q][a]
            state_rows[nxt_q].append([h_idx, q16_scale])
            for d_i, val in enumerate(obs_rows[nxt_q]):
                if val != 0:
                    obs_out_rows[d_i].append([h_idx, val * q16_scale])
    return {
        "contains_float": False,
        "input_size": n_states + n_act,
        "layers": [
            {
                "activation": "relu",
                "biases": l1_biases,
                "connections": l1_conns,
                "input_size": n_states + n_act,
                "kind": "sparse_q16",
            },
            {
                "activation": "linear",
                "biases": [0] * (n_states + obs_dim),
                "connections": state_rows + obs_out_rows,
                "input_size": n_states * n_act,
                "kind": "sparse_q16",
            },
        ],
        "name": network_name,
        "scale": q16_scale,
        "schema": "tempsynth.q16-network.v1",
    }


def audit_handwritten_ai_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Audit Stage 30 `vl.handwritten-ai.v1` (#39): zero-SGD handwritten Q16/vDNA/Verilog AI receipt.

    Replays from first principles with zero imports:
    1. Automaton schema, `state_prefixes` reachability (`delta*(q0, p_q) == q`), & Moore minimality.
    2. Exact zero-SGD 2-layer Q16.16 ReLU bilinear network reconstruction, `nnz` count,
       cryptographic `tempsynth.q16-network.v1` `network_digest` binding, and exhaustive 0-LSB
       forward-pass replay across all `|Q| * |Sigma|` transitions.
    3. Nested `tempsynth.handwritten-q16-automaton.v1` cross-repo artifact digest binding.
    4. Exact replay of `drift_witness` from `initial_state` confirming `v2_actual_obs != v1_predicted_obs`.
    5. Exact verdict partition: `VERIFIED_HANDWRITTEN_SILICON_AI` iff all invariants pass,
       `REFUSED_HANDWRITTEN_AI` iff at least one invariant fails.
    """
    if not isinstance(bundle, Mapping):
        raise AuditError("HandwrittenAiReceipt must be a JSON object.")
    expected_keys = {
        "automaton",
        "contains_float",
        "drift_adaptation",
        "handwritten_artifact_digest",
        "lean_soundness",
        "network_digest",
        "network_input_size",
        "network_name",
        "network_nonzero_weights",
        "network_output_size",
        "receipt_digest",
        "schema",
        "status",
        "vdna_lowering",
        "verilog_rtl",
        "vlmath_crosscheck",
    }
    if set(bundle.keys()) != expected_keys:
        raise AuditError("HandwrittenAiReceipt key set mismatch.")
    if bundle["schema"] != "vl.handwritten-ai.v1":
        raise AuditError("HandwrittenAiReceipt schema must be vl.handwritten-ai.v1.")
    if bundle["contains_float"] is not False:
        raise AuditError("HandwrittenAiReceipt must declare contains_float=false.")
    verdict = bundle["status"]
    if verdict not in ("VERIFIED_HANDWRITTEN_SILICON_AI", "REFUSED_HANDWRITTEN_AI"):
        raise AuditError(f"HandwrittenAiReceipt invalid status {verdict!r}.")

    net_dg = _require_sha256_hex(bundle["network_digest"], "network_digest")
    art_dg = _require_sha256_hex(bundle["handwritten_artifact_digest"], "handwritten_artifact_digest")
    net_name = bundle["network_name"]
    if type(net_name) is not str or len(net_name) > 256 or _STAGE30_ASCII_NONEMPTY_RE.fullmatch(net_name) is None:
        raise AuditError("HandwrittenAiReceipt network_name must be a non-empty printable ASCII string (<=256 chars).")
    net_in = _req_stage11_int(bundle["network_input_size"], "network_input_size", lo=2)
    net_out = _req_stage11_int(bundle["network_output_size"], "network_output_size", lo=2)
    net_nnz = _req_stage11_int(bundle["network_nonzero_weights"], "network_nonzero_weights", lo=1)

    aut = bundle["automaton"]
    if not isinstance(aut, Mapping) or set(aut.keys()) != {
        "actions",
        "distinguishing_suffixes",
        "initial_state",
        "observations",
        "state_count",
        "state_prefixes",
        "transitions",
    }:
        raise AuditError("HandwrittenAiReceipt invalid automaton manifest.")
    actions = aut["actions"]
    if (
        not isinstance(actions, list)
        or not actions
        or not all(type(a) is str and bool(a) for a in actions)
        or len(set(actions)) != len(actions)
    ):
        raise AuditError("HandwrittenAiReceipt automaton.actions must be non-empty unique strings.")
    act_idx_map = {a: i for i, a in enumerate(actions)}
    n_act = len(actions)
    n_states = _req_stage11_int(aut["state_count"], "state_count", lo=1, hi=256)
    init_st = _req_stage11_int(aut["initial_state"], "initial_state", lo=0, hi=n_states - 1)

    obs_rows = aut["observations"]
    if not isinstance(obs_rows, list) or len(obs_rows) != n_states:
        raise AuditError("HandwrittenAiReceipt automaton.observations length mismatch.")
    obs_dim = -1
    for q, row in enumerate(obs_rows):
        if not isinstance(row, list) or not row:
            raise AuditError(f"HandwrittenAiReceipt observations[{q}] must be non-empty int list.")
        if obs_dim == -1:
            obs_dim = len(row)
        elif len(row) != obs_dim:
            raise AuditError("HandwrittenAiReceipt inconsistent observation dimension.")
        for val in row:
            _req_stage11_int(val, f"observations[{q}]", lo=-32767, hi=32767)

    tr_rows = aut["transitions"]
    if not isinstance(tr_rows, list) or len(tr_rows) != n_states:
        raise AuditError("HandwrittenAiReceipt automaton.transitions length mismatch.")
    for q, row in enumerate(tr_rows):
        if not isinstance(row, list) or len(row) != n_act:
            raise AuditError(f"HandwrittenAiReceipt transitions[{q}] length mismatch.")
        for nxt in row:
            _req_stage11_int(nxt, f"transitions[{q}]", lo=0, hi=n_states - 1)

    st_prefs = aut["state_prefixes"]
    if not isinstance(st_prefs, list) or len(st_prefs) != n_states:
        raise AuditError("HandwrittenAiReceipt automaton.state_prefixes length mismatch.")
    for w in st_prefs:
        if not isinstance(w, list) or not all(type(a) is str and a in act_idx_map for a in w):
            raise AuditError("HandwrittenAiReceipt invalid word in state_prefixes.")

    dist_sufs = aut["distinguishing_suffixes"]
    if not isinstance(dist_sufs, list) or not dist_sufs:
        raise AuditError("HandwrittenAiReceipt automaton.distinguishing_suffixes must be non-empty.")
    for w in dist_sufs:
        if not isinstance(w, list) or not all(type(a) is str and a in act_idx_map for a in w):
            raise AuditError("HandwrittenAiReceipt invalid word in distinguishing_suffixes.")

    def _run_aut(start_q: int, word: Sequence[str]) -> tuple[int, list[int]]:
        st = start_q
        for a in word:
            st = tr_rows[st][act_idx_map[a]]
        return st, obs_rows[st]

    # 1. Verify state_prefixes reachability (`delta*(q0, p_q) == q`) & Moore minimality
    for q in range(n_states):
        reached_q, _ = _run_aut(init_st, st_prefs[q])
        if reached_q != q:
            raise AuditError(
                f"HandwrittenAiReceipt state_prefixes[{q}] reaches state {reached_q}, expected {q}."
            )
    sigs: set[tuple[tuple[int, ...], ...]] = set()
    for q in range(n_states):
        sig = tuple(tuple(_run_aut(q, suf)[1]) for suf in dist_sufs)
        sigs.add(sig)
    automaton_minimal = len(sigs) == n_states

    # 2. Reconstruct & cryptographically verify exact zero-SGD Q16.16 ReLU circuit + 0-LSB replay
    if net_in != n_states + n_act or net_out != n_states + obs_dim:
        raise AuditError("HandwrittenAiReceipt network_input_size/network_output_size mismatch.")
    q16_scale = 65536
    exp_nnz = 3 * n_states * n_act
    for q in range(n_states):
        for a in range(n_act):
            nxt_q = tr_rows[q][a]
            exp_nnz += sum(1 for v in obs_rows[nxt_q] if v != 0)
    if net_nnz != exp_nnz:
        raise AuditError(f"HandwrittenAiReceipt network_nonzero_weights {net_nnz} != analytic {exp_nnz}.")

    net_manifest = _reconstruct_handwritten_q16_manifest_py(net_name, n_states, n_act, obs_dim, obs_rows, tr_rows)
    exp_net_dg = domain_digest("tempsynth.q16-network.v1", net_manifest)
    if net_dg != exp_net_dg:
        raise AuditError("HandwrittenAiReceipt network_digest mismatch against analytic Q16Network manifest.")

    for q in range(n_states):
        for a in range(n_act):
            z = [q16_scale if i == q else 0 for i in range(n_states)] + [
                q16_scale if j == a else 0 for j in range(n_act)
            ]
            h_vec = [
                max(0, z[s] + z[n_states + b] - q16_scale)
                for s in range(n_states)
                for b in range(n_act)
            ]
            out_st = [0] * n_states
            out_obs = [0] * obs_dim
            for s in range(n_states):
                for b in range(n_act):
                    hv = h_vec[s * n_act + b]
                    if hv != 0:
                        tgt = tr_rows[s][b]
                        out_st[tgt] += (q16_scale * hv) >> 16
                        for d_i, ov in enumerate(obs_rows[tgt]):
                            if ov != 0:
                                out_obs[d_i] += ((ov * q16_scale) * hv) >> 16
            exp_tgt = tr_rows[q][a]
            exp_st = [q16_scale if i == exp_tgt else 0 for i in range(n_states)]
            exp_obs = [ov * q16_scale for ov in obs_rows[exp_tgt]]
            if out_st != exp_st or out_obs != exp_obs:
                raise AuditError(f"HandwrittenAiReceipt Q16 ReLU replay failed on (q={q}, a={a}).")

    # 3. Verify nested cross-repo artifact digest (`tempsynth.handwritten-q16-automaton.v1`)
    exp_art_dg = domain_digest(
        "tempsynth.handwritten-q16-automaton.v1",
        {"automaton": dict(aut), "network_digest": net_dg, "schema": "tempsynth.handwritten-q16-automaton.v1"},
    )
    if art_dg != exp_art_dg:
        raise AuditError("HandwrittenAiReceipt handwritten_artifact_digest mismatch.")

    # 4. Drift adaptation replay
    da = bundle["drift_adaptation"]
    if not isinstance(da, Mapping) or set(da.keys()) != {
        "drift_witness",
        "monotone_suffix_retention",
        "v1_predicted_obs",
        "v1_state_count",
        "v1_suffix_count",
        "v2_actual_obs",
        "v2_state_count",
        "v2_suffix_count",
    }:
        raise AuditError("HandwrittenAiReceipt invalid drift_adaptation.")
    v1_sc = _req_stage11_int(da["v1_state_count"], "v1_state_count", lo=1)
    v2_sc = _req_stage11_int(da["v2_state_count"], "v2_state_count", lo=1)
    v1_suf = _req_stage11_int(da["v1_suffix_count"], "v1_suffix_count", lo=1)
    v2_suf = _req_stage11_int(da["v2_suffix_count"], "v2_suffix_count", lo=1)
    if type(da["monotone_suffix_retention"]) is not bool:
        raise AuditError("HandwrittenAiReceipt monotone_suffix_retention must be bool.")
    dw = da["drift_witness"]
    if not isinstance(dw, list) or not all(type(a) is str and a in act_idx_map for a in dw):
        raise AuditError("HandwrittenAiReceipt invalid drift_witness.")
    v1_obs = da["v1_predicted_obs"]
    v2_obs = da["v2_actual_obs"]
    if (
        not isinstance(v1_obs, list)
        or not isinstance(v2_obs, list)
        or len(v1_obs) != obs_dim
        or len(v2_obs) != obs_dim
    ):
        raise AuditError("HandwrittenAiReceipt drift observation vectors dimension mismatch.")
    for val in v1_obs:
        _req_stage11_int(val, "v1_predicted_obs", lo=-32767, hi=32767)
    for val in v2_obs:
        _req_stage11_int(val, "v2_actual_obs", lo=-32767, hi=32767)
    if v2_sc != n_states:
        raise AuditError("HandwrittenAiReceipt v2_state_count != automaton.state_count.")
    _, replayed_dw_obs = _run_aut(init_st, dw)
    if replayed_dw_obs != v2_obs:
        raise AuditError("HandwrittenAiReceipt drift_witness replay disagreed with v2_actual_obs.")

    # 5. VL-Math cross-check, vDNA lowering, Verilog RTL, and Lean soundness
    vm = bundle["vlmath_crosscheck"]
    if not isinstance(vm, Mapping) or set(vm.keys()) != {
        "agrees_with_active_lstar",
        "vlmath_class_count",
        "vlmath_refinement_rounds",
        "witness_moore_bounded",
    }:
        raise AuditError("HandwrittenAiReceipt invalid vlmath_crosscheck.")
    vm_cc = _req_stage11_int(vm["vlmath_class_count"], "vlmath_class_count", lo=1)
    vm_rounds = _req_stage11_int(vm["vlmath_refinement_rounds"], "vlmath_refinement_rounds", lo=0)
    if type(vm["agrees_with_active_lstar"]) is not bool or type(vm["witness_moore_bounded"]) is not bool:
        raise AuditError("HandwrittenAiReceipt vlmath_crosscheck bools invalid.")

    vd = bundle["vdna_lowering"]
    if not isinstance(vd, Mapping) or set(vd.keys()) != {
        "all_transitions_exact",
        "ecc",
        "tile_count",
        "transitions_verified_0_lsb",
    }:
        raise AuditError("HandwrittenAiReceipt invalid vdna_lowering.")
    _req_stage11_int(vd["tile_count"], "tile_count", lo=1)
    vd_ver = _req_stage11_int(vd["transitions_verified_0_lsb"], "transitions_verified_0_lsb", lo=0)
    if vd["ecc"] != "rs32_28" or type(vd["all_transitions_exact"]) is not bool:
        raise AuditError("HandwrittenAiReceipt invalid vdna_lowering ecc or flag.")

    vr = bundle["verilog_rtl"]
    if not isinstance(vr, Mapping) or set(vr.keys()) != {
        "iverilog_0_lsb_exact",
        "iverilog_simulated",
        "module_name",
        "verilog_bytes",
        "verilog_sha256",
        "zero_float_audit_pass",
    }:
        raise AuditError("HandwrittenAiReceipt invalid verilog_rtl.")
    if type(vr["module_name"]) is not str or _STAGE30_VERILOG_IDENT_RE.fullmatch(vr["module_name"]) is None:
        raise AuditError("HandwrittenAiReceipt verilog_rtl.module_name must be a valid Verilog-2001 identifier.")
    _req_stage11_int(vr["verilog_bytes"], "verilog_bytes", lo=64)
    _require_sha256_hex(vr["verilog_sha256"], "verilog_sha256")
    for bf in ("iverilog_0_lsb_exact", "iverilog_simulated", "zero_float_audit_pass"):
        if type(vr[bf]) is not bool:
            raise AuditError(f"HandwrittenAiReceipt verilog_rtl.{bf} must be bool.")

    ls = bundle["lean_soundness"]
    if not isinstance(ls, Mapping) or set(ls.keys()) != {
        "lean_file_sha256",
        "module",
        "theorem",
        "zero_sorry_verified",
    }:
        raise AuditError("HandwrittenAiReceipt invalid lean_soundness.")
    _require_sha256_hex(ls["lean_file_sha256"], "lean_file_sha256")
    if ls["module"] != "VLMath.Core.Stage30ComputationSoundness":
        raise AuditError("HandwrittenAiReceipt invalid lean_soundness.module.")
    if ls["theorem"] != "VLMath.Stage30ComputationSoundness.q16_handwritten_automaton_readout_exact":
        raise AuditError("HandwrittenAiReceipt invalid lean_soundness.theorem.")
    if type(ls["zero_sorry_verified"]) is not bool:
        raise AuditError("HandwrittenAiReceipt zero_sorry_verified must be bool.")

    all_verified = (
        automaton_minimal
        and len(dw) >= 1
        and v1_obs != v2_obs
        and da["monotone_suffix_retention"] is True
        and v2_suf >= v1_suf
        and v1_sc >= 1
        and vm["agrees_with_active_lstar"] is True
        and vm_cc == n_states
        and vm_rounds <= max(0, n_states - 1)
        and vm["witness_moore_bounded"] is True
        and vd["all_transitions_exact"] is True
        and vd_ver == n_states * n_act
        and vr["zero_float_audit_pass"] is True
        and vr["iverilog_simulated"] is True
        and vr["iverilog_0_lsb_exact"] is True
        and ls["zero_sorry_verified"] is True
    )
    if verdict == "VERIFIED_HANDWRITTEN_SILICON_AI":
        if not all_verified:
            raise AuditError("VERIFIED_HANDWRITTEN_SILICON_AI contradicts Stage 30 handwritten silicon invariants.")
    elif all_verified:
        raise AuditError("REFUSED_HANDWRITTEN_AI falsely refuses a fully verified Stage 30 handwritten AI receipt.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.handwritten-ai.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("HandwrittenAiReceipt receipt_digest mismatch.")
    return {
        "network_nonzero_weights": net_nnz,
        "q16_transitions_replayed": n_states * n_act,
        "receipt_digest": exp_rdg,
        "state_count": n_states,
        "status": "PASS",
        "verdict": verdict,
        "verilog_0_lsb_exact": vr["iverilog_0_lsb_exact"],
    }


_PSLM_MOTION_REQUIRED_KEYS: frozenset[str] = frozenset({
    "axiom_bytes",
    "axiom_count_admitted",
    "axiom_count_blocked_poison",
    "axiom_count_in",
    "axiom_count_pruned_mdl",
    "conditional_304_hits",
    "crawl_pages_blocked",
    "crawl_pages_fetched",
    "drift_rejections",
    "entailed_prop_count",
    "external_bytes_fetched",
    "hallucination_ppm",
    "injection_sanitized_count",
    "manifold_bytes",
    "manifold_dim",
    "max_local_bytes",
    "mdl_ratio_ppm",
    "peak_resident_bytes",
    "prev_receipt_sha256",
    "receipt_digest",
    "receipt_version",
    "schema",
    "seq",
    "ssrf_blocks",
    "status",
    "total_state_bytes",
})
_PSLM_MOTION_EXTENDED_KEYS: frozenset[str] = _PSLM_MOTION_REQUIRED_KEYS | frozenset({
    "memory_accounting_scope",
    "whole_process_memory_bound",
    "peak_accounted_bytes",
    "provenance_pin_count",
    "provenance_reference_count",
    "provenance_orphan_count",
    "provenance_bytes",
})


def audit_pslm_motion_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify canonical zero-float In-Motion PSLM receipt (`vl.pslm-motion.v1`)."""
    if not isinstance(bundle, Mapping):
        raise AuditError("PslmMotionReceipt must be a JSON object.")
    keys = set(bundle.keys())
    extended = keys == _PSLM_MOTION_EXTENDED_KEYS
    if not extended and keys != _PSLM_MOTION_REQUIRED_KEYS:
        raise AuditError("PslmMotionReceipt key set mismatch.")
    if bundle["schema"] != "vl.pslm-motion.v1":
        raise AuditError("PslmMotionReceipt schema must be vl.pslm-motion.v1.")
    for k, v in bundle.items():
        if isinstance(v, (float, bool)):
            raise AuditError(f"PslmMotionReceipt forbidden float/bool in {k!r}.")

    def _req_i(key: str, lo: int = 0, hi: int = MAX_SAFE_INTEGER) -> int:
        val = bundle[key]
        if type(val) is not int or val < lo or val > hi:
            raise AuditError(f"PslmMotionReceipt invalid integer {key!r}: {val!r}.")
        return val

    rv = _req_i("receipt_version", 1, 1)
    seq = _req_i("seq", 1)
    status = bundle["status"]
    if type(status) is not str or status not in ("OK", "DEGRADED", "REFUSED"):
        raise AuditError(f"PslmMotionReceipt invalid status {status!r}.")

    _req_i("axiom_count_in", 0)
    ax_adm = _req_i("axiom_count_admitted", 0)
    _req_i("axiom_count_blocked_poison", 0)
    _req_i("axiom_count_pruned_mdl", 0)
    ent = _req_i("entailed_prop_count", 0)
    ax_b = _req_i("axiom_bytes", 0)
    _req_i("manifold_dim", 1)
    man_b = _req_i("manifold_bytes", 0)
    tot_b = _req_i("total_state_bytes", 0)
    _req_i("mdl_ratio_ppm", 0)
    _req_i("external_bytes_fetched", 0)
    _req_i("crawl_pages_fetched", 0)
    _req_i("crawl_pages_blocked", 0)
    _req_i("conditional_304_hits", 0)
    _req_i("ssrf_blocks", 0)
    _req_i("drift_rejections", 0)
    _req_i("injection_sanitized_count", 0)
    peak_b = _req_i("peak_resident_bytes", 0)
    max_b = _req_i("max_local_bytes", 1)
    hall_ppm = _req_i("hallucination_ppm", 0, 1_000_000)
    _require_sha256_hex(bundle["prev_receipt_sha256"], "prev_receipt_sha256")
    if extended:
        accounted_b = _req_i("peak_accounted_bytes", 0)
        pin_count = _req_i("provenance_pin_count", 0)
        reference_count = _req_i("provenance_reference_count", 0)
        orphan_count = _req_i("provenance_orphan_count", 0)
        _req_i("provenance_bytes", 0)
        if type(bundle["memory_accounting_scope"]) is not str or not bundle["memory_accounting_scope"]:
            raise AuditError("PslmMotionReceipt invalid memory_accounting_scope.")
        if bundle["whole_process_memory_bound"] != "not_claimed":
            raise AuditError("PslmMotionReceipt must not claim a whole-process memory bound.")
        if accounted_b != peak_b:
            raise AuditError("PslmMotionReceipt peak_accounted_bytes != peak_resident_bytes.")
        if reference_count < pin_count:
            raise AuditError("PslmMotionReceipt provenance references below live pin count.")
        if status == "OK" and orphan_count != 0:
            raise AuditError("PslmMotionReceipt OK status contains orphaned provenance pins.")

    if tot_b != ax_b + man_b:
        raise AuditError("PslmMotionReceipt total_state_bytes != axiom_bytes + manifold_bytes.")
    if status == "OK" and peak_b > max_b:
        raise AuditError("PslmMotionReceipt OK status violates peak_resident_bytes <= max_local_bytes.")
    if status == "OK" and hall_ppm != 0:
        raise AuditError("PslmMotionReceipt OK status requires hallucination_ppm == 0.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.pslm-motion.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("PslmMotionReceipt receipt_digest mismatch.")
    return {
        "axiom_count_admitted": ax_adm,
        "entailed_prop_count": ent,
        "receipt_digest": exp_rdg,
        "receipt_version": rv,
        "seq": seq,
        "status": "PASS",
        "verdict": status,
    }


_CONSTRAINT_MOTION_REQUIRED_KEYS: frozenset[str] = frozenset({
    "assignment_sha256",
    "certificate_sha256",
    "certified_automorphisms",
    "clauses",
    "decided_by_stage",
    "dpll_nodes",
    "f2_xors_extracted",
    "receipt_digest",
    "receipt_version",
    "schema",
    "source_digest",
    "status",
    "unsatisfied",
    "variables",
    "verified_flips",
    "weight_events",
    "z_adders_lifted",
})


_CONSTRAINT_MOTION_STAGE_RE = re.compile(r"\A[\x21-\x7e](?:[\x20-\x7e]*[\x21-\x7e])?\Z")


def audit_constraint_motion_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify canonical zero-float, zero-bool Lifted Constraint Engine receipt (`vl.constraint-motion.v1`)."""
    if not isinstance(bundle, Mapping):
        raise AuditError("ConstraintMotionReceipt must be a JSON object.")
    if set(bundle.keys()) != _CONSTRAINT_MOTION_REQUIRED_KEYS:
        raise AuditError("ConstraintMotionReceipt key set mismatch.")
    if bundle["schema"] != "vl.constraint-motion.v1":
        raise AuditError("ConstraintMotionReceipt schema must be vl.constraint-motion.v1.")
    for k, v in bundle.items():
        if isinstance(v, (float, bool)):
            raise AuditError(f"ConstraintMotionReceipt forbidden float/bool in {k!r}.")

    def _req_i(key: str, lo: int = 0, hi: int = MAX_SAFE_INTEGER) -> int:
        val = bundle[key]
        if type(val) is not int or val < lo or val > hi:
            raise AuditError(f"ConstraintMotionReceipt invalid integer {key!r}: {val!r}.")
        return val

    rv = _req_i("receipt_version", 1, 1)
    status = bundle["status"]
    if type(status) is not str or status not in ("SAT", "UNSAT", "UNRESOLVED"):
        raise AuditError(f"ConstraintMotionReceipt invalid status {status!r}.")
    stage = bundle["decided_by_stage"]
    if type(stage) is not str or _CONSTRAINT_MOTION_STAGE_RE.match(stage) is None:
        raise AuditError("ConstraintMotionReceipt decided_by_stage must be a non-empty printable ASCII string.")

    variables = _req_i("variables", 0)
    clauses = _req_i("clauses", 0)
    unsatisfied = _req_i("unsatisfied", 0)
    if unsatisfied > clauses:
        raise AuditError("ConstraintMotionReceipt unsatisfied cannot exceed clauses.")
    _req_i("verified_flips", 0)
    _req_i("weight_events", 0)
    _req_i("dpll_nodes", 0)
    _req_i("f2_xors_extracted", 0)
    _req_i("z_adders_lifted", 0)
    _req_i("certified_automorphisms", 0)

    _require_sha256_hex(bundle["source_digest"], "source_digest")
    assign_sha = _require_sha256_hex(bundle["assignment_sha256"], "assignment_sha256")
    cert_sha = _require_sha256_hex(bundle["certificate_sha256"], "certificate_sha256")
    if cert_sha == GENESIS_DIGEST:
        raise AuditError("ConstraintMotionReceipt requires non-zero certificate_sha256.")

    if status == "SAT":
        if unsatisfied != 0:
            raise AuditError("ConstraintMotionReceipt SAT status requires unsatisfied == 0.")
        if assign_sha == GENESIS_DIGEST:
            raise AuditError("ConstraintMotionReceipt SAT status requires non-zero assignment_sha256.")
    elif status == "UNSAT":
        if clauses < 1 or unsatisfied < 1:
            raise AuditError("ConstraintMotionReceipt UNSAT status requires clauses >= 1 and unsatisfied >= 1.")
        if assign_sha != GENESIS_DIGEST:
            raise AuditError("ConstraintMotionReceipt UNSAT status requires zero assignment_sha256.")
    elif status == "UNRESOLVED":
        if clauses < 1 or unsatisfied < 1:
            raise AuditError("ConstraintMotionReceipt UNRESOLVED status requires clauses >= 1 and unsatisfied >= 1.")

    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.constraint-motion.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("ConstraintMotionReceipt receipt_digest mismatch.")
    return {
        "clauses": clauses,
        "decided_by_stage": stage,
        "receipt_digest": exp_rdg,
        "receipt_version": rv,
        "status": "PASS",
        "unsatisfied": unsatisfied,
        "variables": variables,
        "verdict": status,
    }


# ============================================================================
# 8. Built-in Conformance Self-Test & CLI Entrypoint
# ============================================================================

def run_selftest(vectors_path: Path | None = None) -> dict[str, Any]:
    checks = 0
    if vectors_path is not None and vectors_path.is_file():
        spec = json.loads(vectors_path.read_text(encoding="utf-8"))
        for vec in spec["vectors"]:
            body = vec["input_json"].encode("utf-8")
            le = vec["line_ending"]
            suffix = b"\n" if le == "lf" else (b"\n\n" if le == "double_lf" else (b"\r\n" if le == "crlf" else b""))
            prefix = b"\xef\xbb\xbf" if vec.get("prefix_bom") else b""
            raw = prefix + body + suffix
            if vec["accept"]:
                _, dg = audit_canonical_metadata_v1(raw)
                if dg != vec["canonical_sha256"]:
                    raise AuditError(f"Vector {vec['id']} digest mismatch: {dg} != {vec['canonical_sha256']}")
            else:
                try:
                    audit_canonical_metadata_v1(raw)
                except AuditError:
                    pass
                else:
                    raise AuditError(f"Negative vector {vec['id']} unexpectedly accepted!")
            checks += 1
    else:
        # Embedded core vectors
        _, dg = audit_canonical_metadata_v1(b"{}\n")
        assert dg == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
        for bad in (b"{}", b"{}\n\n", b"{}\r\n", b"\xef\xbb\xbf{}\n", b'{"v":-0}\n', b'{"a":1,"a":2}\n', b'{"z":1,"a":2}\n'):
            try:
                audit_canonical_metadata_v1(bad)
            except AuditError:
                checks += 1
            else:
                raise AuditError(f"Bad vector {bad!r} accepted!")

    # RFC 8032 Test Vector 1 (empty message)
    pk1 = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    sig1 = (
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    if not verify_ed25519(pk1, b"", sig1):
        raise AuditError("RFC 8032 test vector 1 failed.")
    if verify_ed25519(pk1, b"x", sig1):
        raise AuditError("RFC 8032 tampered message accepted.")
    checks += 2

    # Stage 5/6 selftest: `vl.lift-receipt.v1` positive + negative forgery controls
    stage56_checks = 0
    lift_body: dict[str, Any] = {
        "input_digest": "a" * 64,
        "intention_id": "selftest-intent",
        "lifted": True,
        "model_id": "selftest-model",
        "output_digest": "b" * 64,
        "refusal_reason": None,
        "schema": "vl.lift-receipt.v1",
        "teacher_called": False,
        "tier_name": "TIER3_SUBSPACE_OPERATOR",
        "tier_used": 3,
    }
    lift_ok = {**lift_body, "receipt_digest": domain_digest("vl.lift-receipt.v1", lift_body)}
    assert audit_lift_receipt(lift_ok)["status"] == "PASS"
    stage56_checks += 1
    for bad_lift in (
        {**lift_ok, "receipt_digest": "0" * 64},
        {**lift_ok, "tier_used": True},
        {**lift_ok, "tier_name": "TIER0_CAS_RESULT_PIN"},
        {**lift_ok, "tier_used": 4, "tier_name": "TIER4_TEACHER_FALLBACK", "lifted": False, "teacher_called": True, "refusal_reason": None},
    ):
        try:
            audit_lift_receipt(bad_lift)
        except AuditError:
            stage56_checks += 1
        else:
            raise AuditError("Forged vl.lift-receipt.v1 unexpectedly accepted!")

    # Stage 5/6 selftest: `vl.model-state-snapshot.v2` positive + negative forgery controls
    t0 = {
        "byte_length": 16,
        "content_sha256": "c" * 64,
        "dtype": "F32",
        "name": "layer.0.gdn_state",
        "page_digests": ["d" * 64],
        "shape": [2, 2],
    }
    p_dg = domain_digest("vl.model-state-payload.v2", {"tensors": [t0]})
    snap_dg = domain_digest(
        "vl.model-state-snapshot.v2",
        {
            "input_prefix_digest": "e" * 64,
            "model_ground_digest": "f" * 64,
            "parent_snapshot_digest": None,
            "payload_digest": p_dg,
            "position": 0,
            "realizer_id": "vl.selftest.v2",
            "runtime_cursor": {"step": 0},
            "sequence_id": "seq-selftest",
            "state_kind": "recurrent",
        },
    )
    snap_ok: dict[str, Any] = {
        "input_prefix_digest": "e" * 64,
        "model_ground_digest": "f" * 64,
        "parent_snapshot_digest": None,
        "position": 0,
        "realizer_id": "vl.selftest.v2",
        "runtime_cursor": {"step": 0},
        "schema": "vl.model-state-snapshot.v2",
        "sequence_id": "seq-selftest",
        "snapshot_digest": snap_dg,
        "state_kind": "recurrent",
        "tensors": [t0],
    }
    assert audit_model_state_snapshot_v2(snap_ok)["status"] == "PASS"
    stage56_checks += 1
    for bad_snap in (
        {**snap_ok, "snapshot_digest": "0" * 64},
        {**snap_ok, "parent_snapshot_digest": "1" * 64},
        {**snap_ok, "position": 1},
        {**snap_ok, "position": False},
        {**snap_ok, "tensors": [t0, t0]},
        {**snap_ok, "tensors": [{**t0, "byte_length": 12}]},
    ):
        try:
            audit_model_state_snapshot_v2(bad_snap)
        except AuditError:
            stage56_checks += 1
        else:
            raise AuditError("Forged vl.model-state-snapshot.v2 unexpectedly accepted!")

    # Stage 7 selftest: `vl.procedural-model-genome.v1` positive + negative forgery controls
    stage7_checks = 0
    pt0 = {
        "dense_bytes": 1024,
        "factor_digest": "a" * 64,
        "frob_err_den": 1000,
        "frob_err_num": 1,
        "has_diag": True,
        "kind": "structural_2d",
        "name": "model.layers.0.q_proj",
        "orbit_len": 4,
        "procedural_bytes": 64 + 16 + 256 + 24,
        "rank": 2,
        "rel_frob_err_den": 1000,
        "rel_frob_err_num": 2,
        "shape": [16, 16],
        "sparse_nnz": 2,
    }
    gen_body = {
        "architecture": {"hidden_size": 16, "num_hidden_layers": 1},
        "compression_ratio_den": 360,
        "compression_ratio_num": 1024,
        "dense_bytes_total": 1024,
        "max_rel_frob_error_den": 500,
        "max_rel_frob_error_num": 1,
        "model_id": "selftest-proc",
        "procedural_bytes_total": 360,
        "schema": "vl.procedural-model-genome.v1",
        "seed_digest": None,
        "synthesis_mode": "compiled_from_teacher",
        "tensors": [pt0],
    }
    gen_ok = {**gen_body, "genome_digest": domain_digest("vl.procedural-model-genome.v1", gen_body)}
    assert audit_procedural_model_genome(gen_ok)["status"] == "PASS"
    stage7_checks += 1
    for bad_gen in (
        {**gen_ok, "genome_digest": "0" * 64},
        {**gen_ok, "procedural_bytes_total": 359, "compression_ratio_den": 359},
        {**gen_ok, "max_rel_frob_error_num": 0},
        {**gen_ok, "tensors": [{**pt0, "procedural_bytes": 356}]},
        {**gen_ok, "synthesis_mode": "procedural_seed", "seed_digest": "b" * 64},
    ):
        try:
            audit_procedural_model_genome(bad_gen)
        except AuditError:
            stage7_checks += 1
        else:
            raise AuditError("Forged vl.procedural-model-genome.v1 unexpectedly accepted!")

    # Stage 9 selftest: `vl.key-state-capsule.v1` positive + negative forgery controls
    stage9_checks = 0
    cap_body: dict[str, Any] = {
        "capsule_id": "selftest-lcg",
        "epistemic_status": "certified_ground",
        "external_anchors": [
            {
                "length": 64,
                "offset": 0,
                "scope": "OBSERVED_RANGE",
                "sha256": "a" * 64,
                "space_id": "ext:selftest",
            }
        ],
        "intention_scope": "orbit:exact",
        "law": {"a_dec": "1103515245", "c_dec": "12345", "modulus_dec": "2147483648"},
        "local_memory_budget": {"max_local_bytes": 4096, "resident_bytes": 96},
        "observable_time": {"clock_id": "obs.selftest", "origin": 100, "stride": 2, "tick": 140},
        "parent_capsule_digest": None,
        "schema": "vl.key-state-capsule.v1",
        "state": {"x_dec": "42"},
        "substrate": "lcg_mod",
    }
    cap_ok = {**cap_body, "capsule_digest": domain_digest("vl.key-state-capsule.v1", cap_body)}
    assert audit_key_state_capsule(cap_ok)["status"] == "PASS"
    stage9_checks += 1
    bad_so_body: dict[str, Any] = {
        "capsule_id": "selftest-bad-so",
        "epistemic_status": "observed",
        "external_anchors": [],
        "intention_scope": "stream:selftest",
        "law": {
            "dimension": 64,
            "inspect_count": "HACKED",
            "law_hits": 0,
            "novel_count": 0,
            "routine_count": 0,
            "stream_id": "s",
            "window_size": 512,
        },
        "local_memory_budget": {"max_local_bytes": 4096, "resident_bytes": 128},
        "observable_time": {"clock_id": "obs.s", "origin": 0, "stride": 1, "tick": 0},
        "parent_capsule_digest": None,
        "schema": "vl.key-state-capsule.v1",
        "state": {
            "byte_offset": 0,
            "last_modality": "bytes",
            "last_route": "WARMUP",
            "sequence": 0,
            "state_digest": "a" * 64,
            "window_digest": "b" * 64,
        },
        "substrate": "stream_observer",
    }
    bad_so = {**bad_so_body, "capsule_digest": domain_digest("vl.key-state-capsule.v1", bad_so_body)}
    for bad_cap in (
        {**cap_ok, "capsule_digest": "0" * 64},
        {**cap_ok, "epistemic_status": "fitted"},
        {**cap_ok, "observable_time": {"clock_id": "obs.selftest", "origin": 100, "stride": 2, "tick": 141}},
        {**cap_ok, "local_memory_budget": {"max_local_bytes": 64, "resident_bytes": 96}},
        {**cap_ok, "state": {"x_dec": "2147483648"}},
        bad_so,
    ):
        try:
            audit_key_state_capsule(bad_cap)
        except AuditError:
            stage9_checks += 1
        else:
            raise AuditError("Forged vl.key-state-capsule.v1 unexpectedly accepted!")

    # Stage 9 M9.3 selftest: `vl.path-compute-receipt.v1` positive + negative tamper/spoof controls
    h0_body: dict[str, Any] = {
        "delta_ttl": -1,
        "emitted_bytes": 128,
        "external_bytes_scanned": 65536,
        "hop_id": "hop-l3-router",
        "hop_index": 0,
        "input_digest": "a" * 64,
        "op": "kernel_l3_ttl_hop",
        "output_digest": "b" * 64,
        "prev_hop_digest": GENESIS_DIGEST,
        "role": "l3_transform",
    }
    h0 = {**h0_body, "hop_digest": domain_digest("vl.path-hop.v1", h0_body)}
    pr_body: dict[str, Any] = {
        "external_bytes_total": 65536,
        "final_hop_digest": h0["hop_digest"],
        "final_output_digest": "b" * 64,
        "hops": [h0],
        "local_bytes_received": 128,
        "pipeline_id": "selftest-path",
        "schema": "vl.path-compute-receipt.v1",
    }
    pr_ok = {**pr_body, "receipt_digest": domain_digest("vl.path-compute-receipt.v1", pr_body)}
    assert audit_path_compute_receipt(pr_ok)["status"] == "PASS"
    stage9_checks += 1
    spoof_h0_body = {**h0_body, "delta_ttl": 0}  # L3 transform claiming delta_ttl=0 MUST fail!
    spoof_h0 = {**spoof_h0_body, "hop_digest": domain_digest("vl.path-hop.v1", spoof_h0_body)}
    spoof_pr_body = {**pr_body, "final_hop_digest": spoof_h0["hop_digest"], "hops": [spoof_h0]}
    spoof_pr = {**spoof_pr_body, "receipt_digest": domain_digest("vl.path-compute-receipt.v1", spoof_pr_body)}
    for bad_pr in (
        {**pr_ok, "receipt_digest": "0" * 64},
        {**pr_ok, "external_bytes_total": 999999},
        spoof_pr,
    ):
        try:
            audit_path_compute_receipt(bad_pr)
        except AuditError:
            stage9_checks += 1
        else:
            raise AuditError("Forged vl.path-compute-receipt.v1 unexpectedly accepted!")

    # Stage 11 selftest: vl.gcpu-relay.v1, vl.workspace-coherence.v1, vl.hardware-realizer.v1
    stage11_checks = 0
    gcpu_body: dict[str, Any] = {
        "delta_steps": 100,
        "direction": "vl1_step_roundtrip",
        "hop_count": 2,
        "input_vl1_digest": "a" * 64,
        "input_vlkc_digest": "b" * 64,
        "interpreter_used": "rust-vl-core",
        "max_local_bytes": 4096,
        "output_vl1_digest": "c" * 64,
        "output_vlkc_digest": "d" * 64,
        "peak_resident_bytes": 512,
        "relay_id": "selftest-gcpu-relay",
        "schema": "vl.gcpu-relay.v1",
        "signed_verified": True,
        "vlkc_wire_sha256": "e" * 64,
        "workspace_anchors": [
            {
                "length": 128,
                "locator": "gdrive://file/selftest",
                "offset": 0,
                "sha256": "f" * 64,
                "space_id": "gcpu:selftest",
            }
        ],
    }
    gcpu_ok = {**gcpu_body, "receipt_digest": domain_digest("vl.gcpu-relay.v1", gcpu_body)}
    assert audit_gcpu_relay_receipt(gcpu_ok)["status"] == "PASS"
    stage11_checks += 1
    for bad_gcpu in (
        {**gcpu_ok, "receipt_digest": "0" * 64},
        {**gcpu_ok, "peak_resident_bytes": 8192},
    ):
        try:
            audit_gcpu_relay_receipt(bad_gcpu)
        except AuditError:
            stage11_checks += 1
        else:
            raise AuditError("Forged vl.gcpu-relay.v1 unexpectedly accepted!")

    sheaf_body_s11: dict[str, Any] = {
        "cochain_c": ["0"],
        "consistent": True,
        "delta0": [[0, 0, "-1"], [0, 1, "1"]],
        "global_section": ["20", "20"],
        "modulus": None,
        "n0_dim": 2,
        "n1_dim": 1,
        "obstruction_y": None,
        "schema": "vl.sheaf-bundle.v1",
    }
    sheaf_s11 = {**sheaf_body_s11, "bundle_digest": domain_digest("vl.sheaf-bundle.v1", sheaf_body_s11)}
    coh_body: dict[str, Any] = {
        "coalesce_plan": {
            "missing_registry_tabs": [],
            "requires_ed25519_signing": False,
            "step_count": 0,
            "steps": [],
            "target_generation": 25,
            "unsealed_proposal_count": 0,
            "unsealed_proposals": [],
        },
        "coherent": True,
        "constraint_count": 1,
        "h1_obstruction_count": 0,
        "integrity_alu_verdict": "ALL_INVARIANTS_GREEN",
        "local_git_heads": {"VL-E": "a236518"},
        "missing_registry_tabs": [],
        "obstructions": [],
        "quarantined_surfaces": [],
        "registry_tab_count": 14,
        "schema": "vl.workspace-coherence.v1",
        "sheaf_bundle": sheaf_s11,
        "source_mode": "offline_fixture",
        "stale_clock_actor_count": 0,
        "surface_count": 2,
        "surfaces": [
            {
                "detail": "ok",
                "generation": 20,
                "lamport_tick": 100,
                "plane": "registry",
                "state_digest": "a" * 64,
                "status": "OK",
                "surface_id": "s0",
            },
            {
                "detail": "ok",
                "generation": 20,
                "lamport_tick": 100,
                "plane": "manifest",
                "state_digest": "a" * 64,
                "status": "OK",
                "surface_id": "s1",
            },
        ],
    }
    coh_ok = {**coh_body, "receipt_digest": domain_digest("vl.workspace-coherence.v1", coh_body)}
    assert audit_workspace_coherence_receipt(coh_ok)["status"] == "PASS"
    stage11_checks += 1
    for bad_coh in (
        {**coh_ok, "receipt_digest": "0" * 64},
        {**coh_ok, "coherent": False},
    ):
        try:
            audit_workspace_coherence_receipt(bad_coh)
        except AuditError:
            stage11_checks += 1
        else:
            raise AuditError("Forged vl.workspace-coherence.v1 unexpectedly accepted!")

    hw_body: dict[str, Any] = {
        "artifact_kind": "moore_quotient",
        "backend_mode": "wsl",
        "bit_identical": True,
        "compression_ratio": "4",
        "cycles_verified": 9,
        "epistemic_status": "certified_ground",
        "interpreters_verified": ["python_quotient", "python_source", "verilog_iverilog"],
        "module_name": "vl_moore_parity",
        "quotient_fingerprint": "a" * 64,
        "quotient_states": 2,
        "register_bits": 1,
        "rtl_sha256": "b" * 64,
        "schema": "vl.hardware-realizer.v1",
        "source_fingerprint": "c" * 64,
        "source_states": 8,
        "substrate": "moore_quotient",
        "tb_sha256": "d" * 64,
        "trace_digest": "e" * 64,
        "verified_pairs": 28,
    }
    hw_ok = {**hw_body, "receipt_digest": domain_digest("vl.hardware-realizer.v1", hw_body)}
    assert audit_hardware_realizer_receipt(hw_ok)["status"] == "PASS"
    stage11_checks += 1
    for bad_hw in (
        {**hw_ok, "receipt_digest": "0" * 64},
        {**hw_ok, "interpreters_verified": "verilog_iverilog"},
        {**hw_ok, "compression_ratio": 4.0},
    ):
        try:
            audit_hardware_realizer_receipt(bad_hw)
        except AuditError:
            stage11_checks += 1
        else:
            raise AuditError("Forged vl.hardware-realizer.v1 unexpectedly accepted!")

    # Stage 12 selftest: `vl.fleet-dispatch.v1` positive + negative forgery controls
    stage12_checks = 0
    fd_body: dict[str, Any] = {
        "fleet_id": "selftest-fleet",
        "schema": "vl.fleet-dispatch.v1",
        "sink_channels": ["local_status"],
        "sink_receipts": [
            {
                "content_sha256": "a" * 64,
                "sink_channel": "local_status",
                "status": "SYNCED",
                "target_ref": "fleet_status.json",
            }
        ],
        "source_channels": ["http_daemon", "local_file"],
        "task_results": [
            {
                "kind": "status_sync",
                "output_digest": "b" * 64,
                "source_channel": "http_daemon",
                "status": "EXECUTED",
                "task_id": "t-001",
            },
            {
                "kind": "status_sync",
                "output_digest": "b" * 64,
                "source_channel": "http_daemon",
                "status": "DEDUPLICATED",
                "task_id": "t-002",
            },
        ],
        "tasks_deduplicated": 1,
        "tasks_executed": 1,
        "tasks_ingested": 2,
        "tasks_refused": 0,
        "tick_seq": 1,
        "wal_entry_count": 1,
        "wal_head_digest": "c" * 64,
    }
    fd_ok = {**fd_body, "receipt_digest": domain_digest("vl.fleet-dispatch.v1", fd_body)}
    assert audit_fleet_dispatch_receipt(fd_ok)["status"] == "PASS"
    stage12_checks += 1
    for bad_fd in (
        {**fd_ok, "receipt_digest": "0" * 64},
        {**fd_ok, "tasks_executed": 2},
        {**fd_ok, "tasks_ingested": 1},
        {**fd_ok, "wal_head_digest": "not-a-hex64"},
        {**fd_ok, "source_channels": ["local_file", "http_daemon"]},
        {**fd_ok, "task_results": [{**fd_body["task_results"][0], "status": "BOGUS"}, fd_body["task_results"][1]]},
        {**fd_ok, "sink_receipts": [{**fd_body["sink_receipts"][0], "status": "BOGUS"}]},
    ):
        try:
            audit_fleet_dispatch_receipt(bad_fd)
        except AuditError:
            stage12_checks += 1
        else:
            raise AuditError("Forged vl.fleet-dispatch.v1 unexpectedly accepted!")

    # Stage 13 selftest: `vl.eg2-fleet-expansion.v1` positive + negative forgery controls
    stage13_checks = 0
    eg2_body: dict[str, Any] = {
        "base_header_sha256": "a" * 64,
        "expansion_kind": "rank_growth",
        "fleet_id": "selftest-eg2-fleet",
        "loss_after_ppm": 240_000,
        "loss_before_ppm": 680_000,
        "mrl_dims": [128, 256],
        "rank_after": 12,
        "rank_before": 8,
        "safetensors_bytes": 4560,
        "safetensors_sha256": "b" * 64,
        "schema": "vl.eg2-fleet-expansion.v1",
        "specialist_count_after": 4,
        "specialist_count_before": 2,
        "tensor_count": 4,
        "wh_min_cosine_ppm": 999_950,
    }
    eg2_ok = {**eg2_body, "receipt_digest": domain_digest("vl.eg2-fleet-expansion.v1", eg2_body)}
    assert audit_eg2_fleet_expansion_receipt(eg2_ok)["status"] == "PASS"
    stage13_checks += 1

    def _forged_eg2(**overrides: Any) -> dict[str, Any]:
        b = {**eg2_body, **overrides}
        return {**b, "receipt_digest": domain_digest("vl.eg2-fleet-expansion.v1", b)}

    for bad_eg2 in (
        {**eg2_ok, "receipt_digest": "0" * 64},
        _forged_eg2(rank_after=4),
        _forged_eg2(specialist_count_after=1),
        _forged_eg2(wh_min_cosine_ppm=1_000_001),
        _forged_eg2(loss_after_ppm=240_000.5),
        _forged_eg2(expansion_kind="bogus_kind"),
        _forged_eg2(mrl_dims=[256, 128]),
        _forged_eg2(safetensors_bytes=15),
        _forged_eg2(tensor_count=0),
    ):
        try:
            audit_eg2_fleet_expansion_receipt(bad_eg2)
        except AuditError:
            stage13_checks += 1
        else:
            raise AuditError("Forged vl.eg2-fleet-expansion.v1 unexpectedly accepted!")

    # Stage 14 selftest: `vl.fab16m-mesh.v1` positive + negative forgery controls
    stage14_checks = 0
    fab_body: dict[str, Any] = {
        "address_space_size": 16_777_216,
        "answer_digest": "b" * 64,
        "bit_identical": True,
        "hot_vm_count": 4,
        "max_hot_vms": 64,
        "merge_order_err_ppm": 0,
        "mesh_id": "selftest-fab16m-mesh",
        "mrl_coarse_dim": 128,
        "mrl_fine_dim": 256,
        "online_delta_applied": True,
        "query_digest": "a" * 64,
        "realizers_used": ["browser_wasm", "rust_native"],
        "routed_loci": [42, 1024, 16_777_215],
        "schema": "vl.fab16m-mesh.v1",
        "vm_steps_verified": 4000,
    }
    fab_ok = {**fab_body, "receipt_digest": domain_digest("vl.fab16m-mesh.v1", fab_body)}
    assert audit_fab16m_mesh_receipt(fab_ok)["status"] == "PASS"
    stage14_checks += 1

    def _forged_fab(**overrides: Any) -> dict[str, Any]:
        b = {**fab_body, **overrides}
        return {**b, "receipt_digest": domain_digest("vl.fab16m-mesh.v1", b)}

    for bad_fab in (
        {**fab_ok, "receipt_digest": "0" * 64},
        _forged_fab(address_space_size=65536),
        _forged_fab(routed_loci=[]),
        _forged_fab(routed_loci=[1024, 42]),
        _forged_fab(routed_loci=[16_777_216]),
        _forged_fab(hot_vm_count=65, max_hot_vms=64),
        _forged_fab(realizers_used=["bogus_substrate"]),
        _forged_fab(realizers_used=["rust_native", "browser_wasm"]),
        _forged_fab(bit_identical=False),
        _forged_fab(mrl_coarse_dim=256, mrl_fine_dim=128),
        _forged_fab(merge_order_err_ppm=1001),
        _forged_fab(merge_order_err_ppm=0.5),
        _forged_fab(online_delta_applied="yes"),
    ):
        try:
            audit_fab16m_mesh_receipt(bad_fab)
        except AuditError:
            stage14_checks += 1
        else:
            raise AuditError("Forged vl.fab16m-mesh.v1 unexpectedly accepted!")

    # Stage 15 selftest: `vl.vllang-execution.v1` positive + negative forgery controls
    stage15_checks = 0
    vl_body: dict[str, Any] = {
        "bit_identical": True,
        "causal_ticks": 12,
        "energy_ratio_ppm": 250_000,
        "idle_wakes_avoided": 48,
        "lowered_targets": ["verilog_rtl", "vlkc", "wasm"],
        "morphogenesis_triggered": True,
        "output_digest": "b" * 64,
        "program_sha256": "a" * 64,
        "rank_expanded": True,
        "routed_locus_count": 4,
        "schema": "vl.vllang-execution.v1",
        "sheaf_h1_after": 0,
        "sheaf_h1_before": 1,
        "stages_executed": ["ground", "locus", "exec", "cert", "lower"],
        "statement_count": 5,
    }
    vl_ok = {**vl_body, "receipt_digest": domain_digest("vl.vllang-execution.v1", vl_body)}
    assert audit_vllang_execution_receipt(vl_ok)["status"] == "PASS"
    stage15_checks += 1

    def _forged_vl(**overrides: Any) -> dict[str, Any]:
        b = {**vl_body, **overrides}
        return {**b, "receipt_digest": domain_digest("vl.vllang-execution.v1", b)}

    for bad_vl in (
        {**vl_ok, "receipt_digest": "0" * 64},
        _forged_vl(statement_count=0),
        _forged_vl(stages_executed=[]),
        _forged_vl(stages_executed=["ground", "bogus_stage"]),
        _forged_vl(routed_locus_count=-1),
        _forged_vl(sheaf_h1_before=-1),
        _forged_vl(sheaf_h1_after=-1),
        _forged_vl(rank_expanded="yes"),
        _forged_vl(morphogenesis_triggered=1),
        _forged_vl(lowered_targets=["vlkc", "verilog_rtl"]),
        _forged_vl(lowered_targets=["bogus_target"]),
        _forged_vl(bit_identical=False),
        _forged_vl(causal_ticks=-1),
        _forged_vl(idle_wakes_avoided=-1),
        _forged_vl(energy_ratio_ppm=1_000_001),
        _forged_vl(energy_ratio_ppm=0.5),
        _forged_vl(program_sha256="not-hex"),
        _forged_vl(output_digest="not-hex"),
    ):
        try:
            audit_vllang_execution_receipt(bad_vl)
        except AuditError:
            stage15_checks += 1
        else:
            raise AuditError("Forged vl.vllang-execution.v1 unexpectedly accepted!")

    # Stage 16 selftest: `vl.workbench-session.v1` + `vl.obstruction-route.v1` positive & negative controls
    stage16_checks = 0
    ws_body: dict[str, Any] = {
        "admission_mode": "transition_congruent",
        "calibrator_observations": 5,
        "freshness_policy": "current",
        "implication_edges": 3,
        "journal_frame_count": 12,
        "journal_head_digest": "a" * 64,
        "lineage_generation": 2,
        "lineage_verified": True,
        "mounted_handle_count": 3,
        "operations_committed": 4,
        "operations_published": 4,
        "schema": "vl.workbench-session.v1",
        "session_id": "selftest-session",
        "strong_pin_count": 2,
    }
    ws_ok = {**ws_body, "receipt_digest": domain_digest("vl.workbench-session.v1", ws_body)}
    assert audit_workbench_session_receipt(ws_ok)["status"] == "PASS"
    stage16_checks += 1

    ws_zero_body: dict[str, Any] = {
        "admission_mode": "refused",
        "calibrator_observations": 0,
        "freshness_policy": "snapshot",
        "implication_edges": 0,
        "journal_frame_count": 0,
        "journal_head_digest": GENESIS_DIGEST,
        "lineage_generation": 0,
        "lineage_verified": False,
        "mounted_handle_count": 0,
        "operations_committed": 0,
        "operations_published": 0,
        "schema": "vl.workbench-session.v1",
        "session_id": "selftest-session-zero",
        "strong_pin_count": 0,
    }
    ws_zero_ok = {**ws_zero_body, "receipt_digest": domain_digest("vl.workbench-session.v1", ws_zero_body)}
    assert audit_workbench_session_receipt(ws_zero_ok)["status"] == "PASS"
    stage16_checks += 1

    def _forged_ws(**overrides: Any) -> dict[str, Any]:
        b = {**ws_body, **overrides}
        return {**b, "receipt_digest": domain_digest("vl.workbench-session.v1", b)}

    for bad_ws in (
        {**ws_ok, "receipt_digest": "0" * 64},
        _forged_ws(session_id="   "),
        _forged_ws(lineage_generation=-1),
        _forged_ws(journal_frame_count=-1),
        _forged_ws(journal_head_digest="not-hex"),
        _forged_ws(mounted_handle_count=2, strong_pin_count=3),
        _forged_ws(operations_committed=3, operations_published=4),
        _forged_ws(admission_mode="bogus_mode"),
        _forged_ws(freshness_policy="stale"),
        _forged_ws(calibrator_observations=-1),
        _forged_ws(implication_edges=-1),
        _forged_ws(lineage_verified=1),
        _forged_ws(calibrator_observations=1.5),
        _forged_ws(mounted_handle_count=True),
        {**ws_ok, "extra": 1},
    ):
        try:
            audit_workbench_session_receipt(bad_ws)
        except AuditError:
            stage16_checks += 1
        else:
            raise AuditError("Forged vl.workbench-session.v1 unexpectedly accepted!")

    or_body: dict[str, Any] = {
        "calibrator_score_ppm": 1_250_000,
        "coupling_order_kappa": 2,
        "domain_kind": "sat_cnf",
        "global_rank_or_backdoor": 4,
        "independent_verified": True,
        "local_h1_blind": True,
        "problem_digest": "b" * 64,
        "qstar_promoted": True,
        "route_id": "selftest-route-01",
        "schema": "vl.obstruction-route.v1",
        "solver_backend": "delsarte_krawtchouk",
        "source_pin_digest": "a" * 64,
        "stratification": "obstruction_certified",
        "verdict": "UNSAT",
        "witness_digest": "c" * 64,
    }
    or_ok = {**or_body, "receipt_digest": domain_digest("vl.obstruction-route.v1", or_body)}
    assert audit_obstruction_route_receipt(or_ok)["status"] == "PASS"
    stage16_checks += 1

    or_unk_body: dict[str, Any] = {
        "calibrator_score_ppm": 0,
        "coupling_order_kappa": 1,
        "domain_kind": "bqp_circuit",
        "global_rank_or_backdoor": 0,
        "independent_verified": False,
        "local_h1_blind": False,
        "problem_digest": "d" * 64,
        "qstar_promoted": False,
        "route_id": "selftest-route-unknown",
        "schema": "vl.obstruction-route.v1",
        "solver_backend": "hankel_profiler",
        "source_pin_digest": "e" * 64,
        "stratification": "indeterminate",
        "verdict": "UNKNOWN",
        "witness_digest": "f" * 64,
    }
    or_unk_ok = {**or_unk_body, "receipt_digest": domain_digest("vl.obstruction-route.v1", or_unk_body)}
    assert audit_obstruction_route_receipt(or_unk_ok)["status"] == "PASS"
    stage16_checks += 1

    def _forged_or(**overrides: Any) -> dict[str, Any]:
        b = {**or_body, **overrides}
        return {**b, "receipt_digest": domain_digest("vl.obstruction-route.v1", b)}

    for bad_or in (
        {**or_ok, "receipt_digest": "0" * 64},
        _forged_or(route_id=""),
        _forged_or(domain_kind="quantum_magic"),
        _forged_or(stratification="bogus_strat"),
        _forged_or(verdict="MAYBE"),
        _forged_or(solver_backend="  "),
        _forged_or(verdict="UNSAT", independent_verified=False),
        _forged_or(verdict="SAT", independent_verified=False),
        _forged_or(verdict="EXACT", independent_verified=False),
        _forged_or(verdict="OBSTRUCTED", independent_verified=False),
        _forged_or(independent_verified=1),
        _forged_or(qstar_promoted="yes"),
        _forged_or(coupling_order_kappa=0),
        _forged_or(local_h1_blind=0),
        _forged_or(global_rank_or_backdoor=-1),
        _forged_or(calibrator_score_ppm=-1),
        _forged_or(calibrator_score_ppm=12.5),
        _forged_or(source_pin_digest="bad"),
        _forged_or(problem_digest="bad"),
        _forged_or(witness_digest="bad"),
        {**or_ok, "extra": 1},
    ):
        try:
            audit_obstruction_route_receipt(bad_or)
        except AuditError:
            stage16_checks += 1
        else:
            raise AuditError("Forged vl.obstruction-route.v1 unexpectedly accepted!")

    # Stage 17 selftest: `vl.internet-vi.v1` positive & negative controls
    stage17_checks = 0
    ivi_body: dict[str, Any] = {
        "bytes_fetched": 16_384,
        "conditional_304_hits": 2,
        "corpus_digest": "a" * 64,
        "max_local_bytes": 65_536,
        "mrr_after_ppm": 925_000,
        "mrr_before_ppm": 650_000,
        "peak_resident_bytes": 12_288,
        "schema": "vl.internet-vi.v1",
        "source_mode": "live_internet",
        "strong_pins_verified": 3,
        "surgery_h1_after": 0,
        "tokenizer_kind": "sentencepiece_eg2",
        "tokens_indexed": 1024,
        "urls_observed": 3,
        "vi_session_id": "selftest-internet-vi",
    }
    ivi_ok = {**ivi_body, "receipt_digest": domain_digest("vl.internet-vi.v1", ivi_body)}
    assert audit_internet_vi_receipt(ivi_ok)["status"] == "PASS"
    stage17_checks += 1

    ivi_off_body: dict[str, Any] = {
        "bytes_fetched": 0,
        "conditional_304_hits": 0,
        "corpus_digest": "b" * 64,
        "max_local_bytes": 1,
        "mrr_after_ppm": 1_000_000,
        "mrr_before_ppm": 0,
        "peak_resident_bytes": 0,
        "schema": "vl.internet-vi.v1",
        "source_mode": "offline_fixture",
        "strong_pins_verified": 0,
        "surgery_h1_after": 1,
        "tokenizer_kind": "byte_fallback",
        "tokens_indexed": 1,
        "urls_observed": 1,
        "vi_session_id": "selftest-internet-vi-offline",
    }
    ivi_off_ok = {**ivi_off_body, "receipt_digest": domain_digest("vl.internet-vi.v1", ivi_off_body)}
    assert audit_internet_vi_receipt(ivi_off_ok)["status"] == "PASS"
    stage17_checks += 1

    def _forged_ivi(**overrides: Any) -> dict[str, Any]:
        b = {**ivi_body, **overrides}
        return {**b, "receipt_digest": domain_digest("vl.internet-vi.v1", b)}

    for bad_ivi in (
        {**ivi_ok, "receipt_digest": "0" * 64},
        {**ivi_ok, "extra": 1},
        {k: v for k, v in ivi_ok.items() if k != "corpus_digest"},
        _forged_ivi(vi_session_id=""),
        _forged_ivi(vi_session_id="   "),
        _forged_ivi(source_mode="cached_proxy"),
        _forged_ivi(urls_observed=0),
        _forged_ivi(urls_observed=True),
        _forged_ivi(strong_pins_verified=-1),
        _forged_ivi(urls_observed=2, strong_pins_verified=3),
        _forged_ivi(conditional_304_hits=-1),
        _forged_ivi(bytes_fetched=-1),
        _forged_ivi(bytes_fetched=(1 << 53)),
        _forged_ivi(max_local_bytes=0),
        _forged_ivi(peak_resident_bytes=-1),
        _forged_ivi(max_local_bytes=4096, peak_resident_bytes=4097),
        _forged_ivi(tokenizer_kind="gpt4_tiktoken"),
        _forged_ivi(tokens_indexed=0),
        _forged_ivi(mrr_before_ppm=-1),
        _forged_ivi(mrr_before_ppm=1_000_001),
        _forged_ivi(mrr_after_ppm=1_000_001),
        _forged_ivi(mrr_after_ppm=925_000.5),
        _forged_ivi(surgery_h1_after=-1),
        _forged_ivi(corpus_digest="not-hex"),
    ):
        try:
            audit_internet_vi_receipt(bad_ivi)
        except AuditError:
            stage17_checks += 1
        else:
            raise AuditError("Forged vl.internet-vi.v1 unexpectedly accepted!")

    # Stage 18 selftest: `vl.benchmark-scorecard.v1` positive & negative controls
    stage18_checks = 0
    bs_body: dict[str, Any] = {
        "all_checks_passed": True,
        "bqp64_collapse_ms": 5,
        "bqp8_hankel_ms": 63,
        "fwht_rust_speedup_milli": 2_067,
        "internet_vi_mrr_gain_ppm": 125_000,
        "php21_unsat_ms": 84,
        "platform": "win32-amd64",
        "rust_native_loaded": True,
        "schema": "vl.benchmark-scorecard.v1",
        "scorecard_id": "selftest-bench-01",
        "vlkc_jump_us": 7,
        "wan_relay_refused_tampered": 1,
        "wan_relay_verified_slices": 2,
        "wasm_zero_import_verified": True,
    }
    bs_ok = {**bs_body, "receipt_digest": domain_digest("vl.benchmark-scorecard.v1", bs_body)}
    assert audit_benchmark_scorecard_receipt(bs_ok)["status"] == "PASS"
    stage18_checks += 1

    bs_fail_body: dict[str, Any] = {
        "all_checks_passed": False,
        "bqp64_collapse_ms": 0,
        "bqp8_hankel_ms": 0,
        "fwht_rust_speedup_milli": 0,
        "internet_vi_mrr_gain_ppm": -50_000,
        "php21_unsat_ms": 0,
        "platform": "linux-x86_64",
        "rust_native_loaded": False,
        "schema": "vl.benchmark-scorecard.v1",
        "scorecard_id": "selftest-bench-partial",
        "vlkc_jump_us": 0,
        "wan_relay_refused_tampered": 0,
        "wan_relay_verified_slices": 0,
        "wasm_zero_import_verified": False,
    }
    bs_fail_ok = {**bs_fail_body, "receipt_digest": domain_digest("vl.benchmark-scorecard.v1", bs_fail_body)}
    assert audit_benchmark_scorecard_receipt(bs_fail_ok)["status"] == "PASS"
    stage18_checks += 1

    def _forged_bs(**overrides: Any) -> dict[str, Any]:
        b = {**bs_body, **overrides}
        return {**b, "receipt_digest": domain_digest("vl.benchmark-scorecard.v1", b)}

    for bad_bs in (
        {**bs_ok, "receipt_digest": "0" * 64},
        {**bs_ok, "extra": 1},
        {k: v for k, v in bs_ok.items() if k != "scorecard_id"},
        _forged_bs(schema="vl.benchmark-scorecard.v2"),
        _forged_bs(scorecard_id=""),
        _forged_bs(scorecard_id="   "),
        _forged_bs(platform=""),
        _forged_bs(rust_native_loaded=1),
        _forged_bs(wasm_zero_import_verified="true"),
        _forged_bs(all_checks_passed=0),
        _forged_bs(vlkc_jump_us=-1),
        _forged_bs(vlkc_jump_us=True),
        _forged_bs(vlkc_jump_us=7.5),
        _forged_bs(vlkc_jump_us=(1 << 53)),
        _forged_bs(fwht_rust_speedup_milli=-1),
        _forged_bs(rust_native_loaded=False, fwht_rust_speedup_milli=1500),
        _forged_bs(php21_unsat_ms=-1),
        _forged_bs(bqp64_collapse_ms=-1),
        _forged_bs(bqp8_hankel_ms=-1),
        _forged_bs(internet_vi_mrr_gain_ppm=1_000_001),
        _forged_bs(internet_vi_mrr_gain_ppm=-1_000_001),
        _forged_bs(all_checks_passed=True, wan_relay_verified_slices=0),
        _forged_bs(all_checks_passed=True, wan_relay_refused_tampered=0),
        _forged_bs(all_checks_passed=True, internet_vi_mrr_gain_ppm=-1),
    ):
        try:
            audit_benchmark_scorecard_receipt(bad_bs)
        except AuditError:
            stage18_checks += 1
        else:
            raise AuditError("Forged vl.benchmark-scorecard.v1 unexpectedly accepted!")

    # Stage 19 selftest: `vl.bootstrap-manifest.v1` & `vl.chat-turn.v1` positive & negative controls
    stage19_checks = 0
    zero64 = "0" * 64
    bm_body: dict[str, Any] = {
        "active_nucleus": "rust_native",
        "boot_epoch": 1,
        "boot_id": "vl-boot-selftest0001",
        "chat_turns_count": 0,
        "daemon_url": "http://127.0.0.1:7331",
        "external_spaces_count": 0,
        "fleet_wal_entries": 0,
        "memory_grounds_count": 0,
        "mesh_registered_nodes": 1,
        "registered_hooks": {"genomic": "none", "observer": "builtin.observer.v1", "ribosome": "none"},
        "resumed": False,
        "schema": "vl.bootstrap-manifest.v1",
        "substrates_available": ["rust_native", "python_exact"],
        "wasm_sha256": zero64,
    }
    bm_ok = {**bm_body, "receipt_digest": domain_digest("vl.bootstrap-manifest.v1", bm_body)}
    assert audit_bootstrap_manifest_receipt(bm_ok)["status"] == "PASS"
    stage19_checks += 1
    for bad_bm in (
        {**bm_ok, "boot_epoch": 2},
        {**bm_body, "boot_epoch": 1.5, "receipt_digest": bm_ok["receipt_digest"]},
        {**bm_body, "active_nucleus": "unknown_cpu", "receipt_digest": bm_ok["receipt_digest"]},
    ):
        try:
            audit_bootstrap_manifest_receipt(bad_bm)
        except AuditError:
            stage19_checks += 1
        else:
            raise AuditError("Forged vl.bootstrap-manifest.v1 unexpectedly accepted!")

    ct_body: dict[str, Any] = {
        "epistemic_status": "certified_ground",
        "execution_receipt_digest": zero64,
        "genomic_bucket_5adic": 17,
        "genomic_hook": "vld-genomic.gtn-v2.2",
        "intent_kind": "sequence_navigate",
        "observer_hook": "vl-observer.v0.5",
        "prev_digest": zero64,
        "prompt_sha256": zero64,
        "response_sha256": zero64,
        "ribosome_hook": "vdna-lang.ribosome-v0.4",
        "schema": "vl.chat-turn.v1",
        "session_id": "selftest",
        "target_engine": "vl.ir.VLRouter",
        "turn_seq": 1,
    }
    ct_ok = {**ct_body, "receipt_digest": domain_digest("vl.chat-turn.v1", ct_body)}
    assert audit_chat_turn_receipt(ct_ok)["status"] == "PASS"
    stage19_checks += 1
    for bad_ct in (
        {**ct_ok, "turn_seq": 2},
        {**ct_body, "genomic_bucket_5adic": 25, "receipt_digest": ct_ok["receipt_digest"]},
        {**ct_body, "genomic_bucket_5adic": 1.5, "receipt_digest": ct_ok["receipt_digest"]},
        {**ct_body, "epistemic_status": "fitted", "receipt_digest": ct_ok["receipt_digest"]},
    ):
        try:
            audit_chat_turn_receipt(bad_ct)
        except AuditError:
            stage19_checks += 1
        else:
            raise AuditError("Forged vl.chat-turn.v1 unexpectedly accepted!")

    # Stage 20 selftest: `vl.cross-wave-evidence.v1` & `vl.compounding-loop.v1` positive & negative controls
    stage20_checks = 0
    cw_body: dict[str, Any] = {
        "admitted": True,
        "contains_float": False,
        "ecpu_qualification": {"admission_status": "WINDOW_VERIFIED_ONLY"},
        "filevisor_constraints": {"consistent": True},
        "ifs_structural_evidence": {"prefix_ranks": [0, 1]},
        "repos_composed": ["In-Formation-Space", "FileVisor", "E-CPU", "temp", "Intelligent-Emulation", "The-Virtual-Layer"],
        "schema": "vl.cross-wave-evidence.v1",
        "source_binding": {"revision_sha256": zero64},
        "status": "ADMITTED_AND_PARITY_VERIFIED",
        "temp_model_graph": {"gate_verdict": {"admitted": True}},
        "vl_capsule_parity": {"ie_vlkc_bit_exact_match": True, "lifted": True},
    }
    cw_ok = {**cw_body, "receipt_digest": domain_digest("vl.cross-wave-evidence.v1", cw_body)}
    assert audit_cross_wave_evidence_receipt(cw_ok)["status"] == "PASS"
    stage20_checks += 1
    for bad_cw_body in (
        {**cw_body, "admitted": False},
        {**cw_body, "contains_float": True},
        {**cw_body, "status": "REFUSED_OBSTRUCTION"},
        {**cw_body, "ecpu_qualification": {"admission_status": "BLOCKED_INCONSISTENT"}},
        {**cw_body, "vl_capsule_parity": {"ie_vlkc_bit_exact_match": False, "lifted": True}},
        {**cw_body, "source_binding": None},
    ):
        bad_cw = {**bad_cw_body, "receipt_digest": domain_digest("vl.cross-wave-evidence.v1", bad_cw_body)}
        try:
            audit_cross_wave_evidence_receipt(bad_cw)
        except AuditError:
            stage20_checks += 1
        else:
            raise AuditError("Forged vl.cross-wave-evidence.v1 unexpectedly accepted!")

    cl_body: dict[str, Any] = {
        "admissible_domains": 1,
        "adversarial_injected": 1,
        "adversarial_refused": 1,
        "cold_start_solve_rate_ppm": 0,
        "cold_start_solved": 0,
        "cold_start_total_evals": 30,
        "compounding_gain_ppm": 1_000_000,
        "compounding_solve_rate_ppm": 1_000_000,
        "compounding_solved": 1,
        "compounding_total_evals": 25,
        "contains_float": False,
        "cycles": [{"cycle_index": 1}, {"cycle_index": 2}],
        "final_gtnd_bytes": 2048,
        "final_gtnd_sha256": zero64,
        "final_library_digest": zero64,
        "forgetting_checks_total": 50,
        "forgetting_regressions": 0,
        "lean_contracts_verified": True,
        "lean_modules_sha256": {"CrossWaveCompanion": zero64},
        "library_digest_preserved_on_refusals": True,
        "nonlinear_koopman_lifted_count": 1,
        "repos_composed": ["Structural-Vision", "FileVisor", "In-Formation-Space", "temp", "V.I.P", "The-Virtual-Layer"],
        "schema": "vl.compounding-loop.v1",
        "total_cycles": 2,
    }
    cl_ok = {**cl_body, "receipt_digest": domain_digest("vl.compounding-loop.v1", cl_body)}
    assert audit_compounding_loop_receipt(cl_ok)["status"] == "PASS"
    stage20_checks += 1
    for bad_cl_body in (
        {**cl_body, "total_cycles": 3},
        {**cl_body, "compounding_gain_ppm": 500_000},
        {**cl_body, "forgetting_regressions": 1},
        {**cl_body, "adversarial_refused": 0},
        {**cl_body, "lean_contracts_verified": False},
        {**cl_body, "cycles": [123, {"cycle_index": 2}]},
    ):
        bad_cl = {**bad_cl_body, "receipt_digest": domain_digest("vl.compounding-loop.v1", bad_cl_body)}
        try:
            audit_compounding_loop_receipt(bad_cl)
        except AuditError:
            stage20_checks += 1
        else:
            raise AuditError("Forged vl.compounding-loop.v1 unexpectedly accepted!")

    # Stage 21 selftest: `vl.factored-koopman.v1` (#30) & `vl.carleman-fp-capsule.v1` (#31)
    stage21_checks = 0
    fk_body: dict[str, Any] = {
        "admitted": True,
        "combinator_anf": [3],
        "contains_float": False,
        "decomposition_kind": "invariant_closure_product",
        "factor_count": 2,
        "factor_dims": [24, 24],
        "flat_wall_exceeded": True,
        "horizon_steps": 1_000_000_000,
        "interpreters_verified": ["python", "rust", "wasm"],
        "lean_module_sha256": zero64,
        "max_capsule_dim": 512,
        "parity_verified": True,
        "predicted_bit": 1,
        "schema": "vl.factored-koopman.v1",
        "state_width": 12,
        "status": "ADMITTED_FACTORED_KOOPMAN",
        "total_factored_dim": 48,
    }
    fk_ok = {**fk_body, "receipt_digest": domain_digest("vl.factored-koopman.v1", fk_body)}
    assert audit_factored_koopman_receipt(fk_ok)["status"] == "PASS"
    stage21_checks += 1
    fk_ref_body: dict[str, Any] = {
        "admitted": False,
        "combinator_anf": [],
        "contains_float": False,
        "decomposition_kind": "refused_irreducible",
        "factor_count": 0,
        "factor_dims": [],
        "flat_wall_exceeded": True,
        "horizon_steps": 1000,
        "interpreters_verified": [],
        "lean_module_sha256": zero64,
        "max_capsule_dim": 512,
        "parity_verified": False,
        "predicted_bit": -1,
        "schema": "vl.factored-koopman.v1",
        "state_width": 10,
        "status": "REFUSED_IRREDUCIBLE_KOOPMAN_WALL",
        "total_factored_dim": 0,
    }
    fk_ref_ok = {**fk_ref_body, "receipt_digest": domain_digest("vl.factored-koopman.v1", fk_ref_body)}
    assert audit_factored_koopman_receipt(fk_ref_ok)["status"] == "PASS"
    stage21_checks += 1
    for bad_fk_body in (
        {**fk_body, "admitted": False},
        {**fk_body, "contains_float": True},
        {**fk_body, "factor_dims": [513, 24], "total_factored_dim": 537},
        {**fk_body, "total_factored_dim": 47},
        {**fk_body, "parity_verified": False},
        {**fk_body, "predicted_bit": -1},
    ):
        bad_fk = {**bad_fk_body, "receipt_digest": domain_digest("vl.factored-koopman.v1", bad_fk_body)}
        try:
            audit_factored_koopman_receipt(bad_fk)
        except AuditError:
            stage21_checks += 1
        else:
            raise AuditError("Forged vl.factored-koopman.v1 unexpectedly accepted!")

    cfp_body: dict[str, Any] = {
        "admitted": True,
        "carleman_dim": 5,
        "contains_float": False,
        "degree": 3,
        "discovery_method": "observed_unique_fit",
        "horizon_steps": 1_000_000_000,
        "initial_capsule_digest": zero64,
        "interpreters_verified": ["python", "rust", "wasm"],
        "jumped_capsule_digest": zero64,
        "lean_module_sha256": zero64,
        "modulus_p": 257,
        "predicted_state": [12, 34],
        "schema": "vl.carleman-fp-capsule.v1",
        "status": "ADMITTED_CARLEMAN_FP",
        "three_way_parity_verified": True,
        "variety_verified": True,
    }
    cfp_ok = {**cfp_body, "receipt_digest": domain_digest("vl.carleman-fp-capsule.v1", cfp_body)}
    assert audit_carleman_fp_capsule_receipt(cfp_ok)["status"] == "PASS"
    stage21_checks += 1
    for bad_cfp_body in (
        {**cfp_body, "modulus_p": 9},
        {**cfp_body, "degree": 1},
        {**cfp_body, "predicted_state": [257, 0]},
        {**cfp_body, "interpreters_verified": ["python", "rust"], "three_way_parity_verified": True},
        {**cfp_body, "variety_verified": False},
        {**cfp_body, "carleman_dim": 0},
    ):
        bad_cfp = {**bad_cfp_body, "receipt_digest": domain_digest("vl.carleman-fp-capsule.v1", bad_cfp_body)}
        try:
            audit_carleman_fp_capsule_receipt(bad_cfp)
        except AuditError:
            stage21_checks += 1
        else:
            raise AuditError("Forged vl.carleman-fp-capsule.v1 unexpectedly accepted!")

    # Stage 22 selftest: `vl.silicon-skill-receipt.v1` (#32)
    stage22_checks = 0
    ss_body: dict[str, Any] = {
        "activations": ["pwl_tanh", "hard_tanh", "relu", "step", "linear"],
        "contains_float": False,
        "four_way_parity": {
            "all_four_substrates_bit_identical": True,
            "extreme_i32_vectors_included": True,
            "mismatches_py_vs_vdna_py": 0,
            "mismatches_py_vs_verilog_rtl": 0,
            "mismatches_py_vs_wasm0": 0,
            "output_trace_digest": zero64,
            "vectors_tested": 24,
        },
        "input_size": 3,
        "layer_count": 5,
        "lean_soundness": {
            "lean_file_sha256": zero64,
            "module": "VDNA.Q16LoweringSoundness",
            "theorem": "VDNA.Q16LoweringSoundness.emitNetwork_sound",
            "zero_sorry_verified": True,
        },
        "module_name": "vl_q16_skill_tile",
        "network_digest": zero64,
        "output_size": 1,
        "schema": "vl.silicon-skill-receipt.v1",
        "skill_name": "five_act_stress",
        "status": "VERIFIED_FOUR_WAY_SILICON_PARITY",
        "total_macs": 19,
        "vdna_wasm": {
            "vdna_strand_sha256": zero64,
            "wasm_imports": 0,
            "wasm_sha256": zero64,
        },
        "verilog_rtl": {
            "iverilog_compiled": True,
            "iverilog_zero_warnings": True,
            "verilog_bytes": 4096,
            "verilog_sha256": zero64,
            "yosys_available": False,
            "yosys_status": "NOT_INSTALLED_STATIC_AST_AUDITED",
            "zero_float_audit": {
                "contains_float": False,
                "fp_violation_count": 0,
                "status": "PASS",
            },
        },
    }
    ss_ok = {**ss_body, "receipt_digest": domain_digest("vl.silicon-skill-receipt.v1", ss_body)}
    assert audit_silicon_skill_receipt(ss_ok)["status"] == "PASS"
    stage22_checks += 1
    ss_ref_body = {
        **ss_body,
        "status": "REFUSED_PARITY_MISMATCH",
        "four_way_parity": {
            **ss_body["four_way_parity"],
            "all_four_substrates_bit_identical": False,
            "mismatches_py_vs_verilog_rtl": 1,
        },
    }
    ss_ref_ok = {**ss_ref_body, "receipt_digest": domain_digest("vl.silicon-skill-receipt.v1", ss_ref_body)}
    assert audit_silicon_skill_receipt(ss_ref_ok)["status"] == "PASS"
    stage22_checks += 1
    for bad_ss_body in (
        {**ss_body, "contains_float": True},
        {**ss_body, "vdna_wasm": {**ss_body["vdna_wasm"], "wasm_imports": 1}},
        {**ss_body, "lean_soundness": {**ss_body["lean_soundness"], "zero_sorry_verified": False}},
        {**ss_body, "four_way_parity": {**ss_body["four_way_parity"], "mismatches_py_vs_verilog_rtl": 1}},
        {**ss_body, "verilog_rtl": {**ss_body["verilog_rtl"], "iverilog_compiled": False}},
        {
            **ss_body,
            "verilog_rtl": {
                **ss_body["verilog_rtl"],
                "zero_float_audit": {"contains_float": True, "fp_violation_count": 1, "status": "FAIL_FLOAT_LEAK"},
            },
        },
    ):
        bad_ss = {**bad_ss_body, "receipt_digest": domain_digest("vl.silicon-skill-receipt.v1", bad_ss_body)}
        try:
            audit_silicon_skill_receipt(bad_ss)
        except AuditError:
            stage22_checks += 1
        else:
            raise AuditError("Forged vl.silicon-skill-receipt.v1 unexpectedly accepted!")

    # Stage 23 selftest: `vl.online-compounding.v1` (#33)
    stage23_checks = 0
    oc_body: dict[str, Any] = {
        "cell0_federation": {
            "atlas_digest": zero64,
            "capabilities_published": 4,
            "public_safe": True,
        },
        "cold_start_continuity": {
            "cold_start_distinct_pid": True,
            "holonomy_chain_verified_on_resume": True,
            "lineage_generation_after": 2,
            "reorder_tamper_refused": True,
            "rollback_tamper_refused": True,
            "torn_tail_detected_and_truncated": True,
            "total_epochs_committed": 4,
        },
        "contains_float": False,
        "eg2_gtnd_compounding": {
            "avg_margin_gain_ppm": 350000,
            "domains_compounded": 4,
            "final_gtnd_bytes": 1856,
            "final_gtnd_sha256": zero64,
            "max_base_lsb_drift": 0,
            "max_prior_domain_lsb_drift": 0,
            "recall_after_ppm": 1000000,
            "recall_before_ppm": 0,
            "sheaf_h1_ppm": 0,
        },
        "http206_virtualization": {
            "external_total_bytes": 1488915288,
            "http_206_requests": 27,
            "http_412_drift_refused": True,
            "http_412_server_responses": 1,
            "library_uncorrupted_on_412": True,
            "local_bytes_transferred": 982312,
            "matroid_selected_sensor_count": 3,
            "matroid_total_cost": 8,
            "virtualization_ratio_x": 1515,
        },
        "schema": "vl.online-compounding.v1",
        "status": "VERIFIED_ONLINE_COMPOUNDING",
    }
    oc_ok = {**oc_body, "receipt_digest": domain_digest("vl.online-compounding.v1", oc_body)}
    assert audit_online_compounding_receipt(oc_ok)["status"] == "PASS"
    stage23_checks += 1
    for bad_oc_body in (
        {**oc_body, "contains_float": True},
        {**oc_body, "http206_virtualization": {**oc_body["http206_virtualization"], "virtualization_ratio_x": 999}},
        {**oc_body, "http206_virtualization": {**oc_body["http206_virtualization"], "http_412_drift_refused": False}},
        {**oc_body, "eg2_gtnd_compounding": {**oc_body["eg2_gtnd_compounding"], "max_prior_domain_lsb_drift": 1}},
        {**oc_body, "eg2_gtnd_compounding": {**oc_body["eg2_gtnd_compounding"], "recall_after_ppm": 0}},
        {**oc_body, "cold_start_continuity": {**oc_body["cold_start_continuity"], "reorder_tamper_refused": False}},
        {**oc_body, "cold_start_continuity": {**oc_body["cold_start_continuity"], "torn_tail_detected_and_truncated": False}},
    ):
        bad_oc = {**bad_oc_body, "receipt_digest": domain_digest("vl.online-compounding.v1", bad_oc_body)}
        try:
            audit_online_compounding_receipt(bad_oc)
        except AuditError:
            stage23_checks += 1
        else:
            raise AuditError("Forged vl.online-compounding.v1 unexpectedly accepted!")

    # Stage 24 selftest: `vl.ontology-extension.v1` (#34)
    stage24_checks = 0
    oe_body: dict[str, Any] = {
        "contains_float": False,
        "irreducible_control": {
            "contradiction_refused": True,
            "lifted_consistent": False,
            "status": "IRREDUCIBLE_CONTRADICTION",
        },
        "lean_proof": {
            "lean_file_sha256": zero64,
            "module": "VLMath.Core.ObstructionCoveringExtension",
            "zero_sorry_verified": True,
        },
        "linear_covering_extension": {
            "base_augmented_rank": 4,
            "base_rank": 3,
            "extended_rank": 4,
            "extension_dims_added": 1,
            "flat_consistent": False,
            "lam_dot_latent_col_nonzero": True,
            "lifted_consistent": True,
            "prior_subsystem_max_drift": 0,
            "q16_network_digest": zero64,
            "q16_regime_mismatches": 0,
            "status": "COVERING_EXTENSION_SYNTHESIZED",
            "vlkc_capsule_digest": zero64,
        },
        "schema": "vl.ontology-extension.v1",
        "sheaf_covering_extensions": {
            "additive_cycle_p5": {
                "base_patch_max_drift": 0,
                "cover_sheets": 5,
                "flat_h1_nonzero": True,
                "lifted_h1_zero": True,
                "monodromy_flat": 3,
                "monodromy_lifted": 0,
                "status": "COVERING_EXTENSION_SYNTHESIZED",
            },
            "mobius_cycle_p7": {
                "base_patch_max_drift": 0,
                "cover_sheets": 2,
                "flat_h1_nonzero": True,
                "lifted_h1_zero": True,
                "monodromy_flat": 6,
                "monodromy_lifted": 1,
                "status": "COVERING_EXTENSION_SYNTHESIZED",
            },
        },
        "status": "COVERING_EXTENSION_SYNTHESIZED",
    }
    oe_ok = {**oe_body, "receipt_digest": domain_digest("vl.ontology-extension.v1", oe_body)}
    assert audit_ontology_extension_receipt(oe_ok)["status"] == "PASS"
    stage24_checks += 1
    for bad_oe_body in (
        {**oe_body, "contains_float": True},
        {**oe_body, "irreducible_control": {**oe_body["irreducible_control"], "contradiction_refused": False}},
        {**oe_body, "lean_proof": {**oe_body["lean_proof"], "zero_sorry_verified": False}},
        {**oe_body, "linear_covering_extension": {**oe_body["linear_covering_extension"], "prior_subsystem_max_drift": 1}},
        {**oe_body, "linear_covering_extension": {**oe_body["linear_covering_extension"], "lam_dot_latent_col_nonzero": False}},
        {
            **oe_body,
            "sheaf_covering_extensions": {
                **oe_body["sheaf_covering_extensions"],
                "mobius_cycle_p7": {**oe_body["sheaf_covering_extensions"]["mobius_cycle_p7"], "monodromy_lifted": 6},
            },
        },
    ):
        bad_oe = {**bad_oe_body, "receipt_digest": domain_digest("vl.ontology-extension.v1", bad_oe_body)}
        try:
            audit_ontology_extension_receipt(bad_oe)
        except AuditError:
            stage24_checks += 1
        else:
            raise AuditError("Forged vl.ontology-extension.v1 unexpectedly accepted!")

    # Stage 25 selftest: `vl.intention-navigation.v1` (#35)
    stage25_checks = 0
    in_body: dict[str, Any] = {
        "contains_float": False,
        "family1_entangled_nfsr": {
            "anf_monomials_after": 11,
            "anf_monomials_before": 58,
            "core_subspace_dim": 3,
            "external_checker_verified": True,
            "horizon_predicted_bit": 1,
            "horizon_steps": 1_000_000_000,
            "koopman_dim_after": 6,
            "koopman_dim_before_cap": 33,
            "naive_hit_koopman_wall": True,
            "state_width": 8,
            "status": "ADMITTED_ACTION_SUFFICIENT_REFRAMING",
            "transform": "invertible_GF2_basis",
        },
        "family2_xor_sat_krawtchouk": {
            "dual_polar_external_verified": True,
            "dual_polar_naive_nodes": 263,
            "dual_polar_naive_status": "BUDGET_EXHAUSTED",
            "dual_polar_pivot_steps": 15,
            "dual_polar_vars": 16,
            "krawtchouk_naive_states": 4096,
            "krawtchouk_orbits_checked": 13,
            "krawtchouk_unsat_certified": True,
            "status": "ADMITTED_ACTION_SUFFICIENT_REFRAMING",
            "transforms": ["dual_polar_reframe", "Krawtchouk_symmetrization"],
        },
        "family3_temp_cofactor_quotient": {
            "cofactor_slice_cardinality": 4,
            "dropped_irrelevant_dims": [3],
            "external_checker_verified": True,
            "lifted_mismatches": 0,
            "lossy_collision_witness": [1, 3],
            "lossy_reframing_refused": True,
            "naive_best_correct_of_16": 14,
            "naive_monolithic_solved": False,
            "navigable_compute_fibre_states": 8,
            "original_domain_cardinality": 16,
            "q16_network_digest": zero64,
            "quotient_cardinality": 8,
            "status": "ADMITTED_ACTION_SUFFICIENT_REFRAMING",
            "transforms": ["fiber_quotient", "cofactor_split"],
        },
        "lean_proof": {
            "lean_file_sha256": zero64,
            "module": "VLMath.Core.IntentionReframingSoundness",
            "zero_sorry_verified": True,
        },
        "lossy_reframing_refused": True,
        "schema": "vl.intention-navigation.v1",
        "status": "ADMITTED_ACTION_SUFFICIENT_REFRAMING",
        "transforms_verified": [
            "Krawtchouk_symmetrization",
            "cofactor_split",
            "dual_polar_reframe",
            "fiber_quotient",
            "invertible_GF2_basis",
        ],
    }
    in_ok = {**in_body, "receipt_digest": domain_digest("vl.intention-navigation.v1", in_body)}
    assert audit_intention_navigation_receipt(in_ok)["status"] == "PASS"
    stage25_checks += 1
    for bad_in_body in (
        {**in_body, "contains_float": True},
        {**in_body, "lossy_reframing_refused": False},
        {**in_body, "lean_proof": {**in_body["lean_proof"], "zero_sorry_verified": False}},
        {**in_body, "family1_entangled_nfsr": {**in_body["family1_entangled_nfsr"], "koopman_dim_after": 33}},
        {**in_body, "family2_xor_sat_krawtchouk": {**in_body["family2_xor_sat_krawtchouk"], "dual_polar_external_verified": False}},
        {**in_body, "family3_temp_cofactor_quotient": {**in_body["family3_temp_cofactor_quotient"], "lifted_mismatches": 1}},
    ):
        bad_in = {**bad_in_body, "receipt_digest": domain_digest("vl.intention-navigation.v1", bad_in_body)}
        try:
            audit_intention_navigation_receipt(bad_in)
        except AuditError:
            stage25_checks += 1
        else:
            raise AuditError("Forged vl.intention-navigation.v1 unexpectedly accepted!")

    # Stage 26 selftest: `vl.polyphonic-bridge.v1` (#36)
    stage26_checks = 0
    k5_body_st: dict[str, Any] = {
        "accused_mind_id": "vi_byzantine_corruptor",
        "contradiction_refused": True,
        "gtnd_collision_refused": True,
        "gtnd_h1_obstruction_ppm": 1_000_000,
        "k5_2i_class": "CLASS_4_ICOSAHEDRAL_PENTAGON_ORDER5_10",
        "k5_2i_monodromy_elem": 37,
        "k5_twist_refused": True,
        "schema": "savce.k5-conflict-receipt.v1",
    }
    k5_ok_st = {**k5_body_st, "conflict_digest": domain_digest("savce.k5-conflict-receipt.v1", k5_body_st)}
    pb_body: dict[str, Any] = {
        "byzantine_defense": {
            "attacks_injected": 3,
            "attacks_refused": 3,
            "commons_gtnd_uncorrupted": True,
            "k5_conflict_receipt": k5_ok_st,
        },
        "commons_merge": {
            "base_lsb_drift": 0,
            "commons_gtnd_bytes": 1472,
            "commons_gtnd_sha256": zero64,
            "distinct_worker_pids": True,
            "honest_minds_count": 3,
            "honest_sheaf_h1_ppm": 0,
            "max_honest_local_forgetting_lsb": 0,
        },
        "contains_float": False,
        "holonomy_sealing": {
            "encounters_sealed": 3,
            "holonomy_reorder_refused": True,
            "istar8_seal_digest": zero64,
        },
        "perspective_bridge": {
            "best_single_mind_accuracy_ppm": 500_000,
            "bridge_accuracy_gain_ppm": 500_000,
            "bridge_joint_accuracy_ppm": 1_000_000,
            "extension_dims_added": 1,
            "flat_consistent": False,
            "lifted_consistent": True,
            "prior_projection_max_drift": 0,
        },
        "schema": "vl.polyphonic-bridge.v1",
        "status": "VERIFIED_POLYPHONIC_COMMONS",
    }
    pb_ok = {**pb_body, "receipt_digest": domain_digest("vl.polyphonic-bridge.v1", pb_body)}
    assert audit_polyphonic_bridge_receipt(pb_ok)["status"] == "PASS"
    stage26_checks += 1
    for bad_pb_body in (
        {**pb_body, "contains_float": True},
        {**pb_body, "commons_merge": {**pb_body["commons_merge"], "max_honest_local_forgetting_lsb": 1}},
        {**pb_body, "holonomy_sealing": {**pb_body["holonomy_sealing"], "holonomy_reorder_refused": False}},
        {**pb_body, "byzantine_defense": {**pb_body["byzantine_defense"], "attacks_refused": 2}},
        {**pb_body, "perspective_bridge": {**pb_body["perspective_bridge"], "bridge_accuracy_gain_ppm": 0, "bridge_joint_accuracy_ppm": 500_000}},
        {**pb_body, "byzantine_defense": {**pb_body["byzantine_defense"], "commons_gtnd_uncorrupted": False}},
    ):
        bad_pb = {**bad_pb_body, "receipt_digest": domain_digest("vl.polyphonic-bridge.v1", bad_pb_body)}
        try:
            audit_polyphonic_bridge_receipt(bad_pb)
        except AuditError:
            stage26_checks += 1
        else:
            raise AuditError("Forged vl.polyphonic-bridge.v1 unexpectedly accepted!")

    # Stage 27 selftest: `vl.epistemic-physics.v1` (#37)
    stage27_checks = 0
    ep_body: dict[str, Any] = {
        "contains_float": False,
        "obstruction_and_u2_lift": {
            "compensated_q16_decoded_exact": True,
            "flat_gate_naive_admitted": 0,
            "flat_gate_obstructed": True,
            "q16_compensator_digest": zero64,
            "stage24_covering_status": "COVERING_EXTENSION_SYNTHESIZED",
            "stage24_prior_drift": 0,
            "stage25_reframing_status": "ADMITTED_ACTION_SUFFICIENT_REFRAMING",
        },
        "schema": "vl.epistemic-physics.v1",
        "status": "VERIFIED_FIVE_SUBSTRATE_EPISTEMIC_PHYSICS",
        "substrate1_lean4_spine": {
            "all_four_modules_zero_sorry_zero_axiom": True,
            "modules_sha256": {
                "CrossWaveCompanion": zero64,
                "IntentionReframingSoundness": zero64,
                "ObstructionCoveringExtension": zero64,
                "Q16LoweringSoundness": zero64,
            },
        },
        "substrate2_wasm0_nuclei": {
            "vdna_wasm0_imports": 0,
            "vdna_wasm0_mismatches": 0,
            "vdna_wasm0_sha256": zero64,
            "vl_wasm0_imports": 0,
            "vl_wasm0_verified": True,
        },
        "substrate3_verilog_rtl": {
            "iverilog_compiled": True,
            "iverilog_zero_warnings": True,
            "mismatches_py_vs_verilog_rtl": 0,
            "silicon_receipt_digest": zero64,
            "vectors_tested": 28,
            "verilog_sha256": zero64,
            "zero_float_audit_pass": True,
        },
        "substrate4_acoustic_wav_qpsk": {
            "empirical_18khz_wav_decoded_4_of_4": True,
            "high_noise_low_snr_admitted": 0,
            "high_noise_rayleigh_refused_4_of_4": True,
            "synthetic_qpsk_wav_decoded_4_of_4": True,
        },
        "substrate5_vdna_crn_wgsl": {
            "base_wgsl_sha256": zero64,
            "emitted_wgsl_bytes": 768,
            "emitted_wgsl_sha256": zero64,
            "vdnat_length_chars": 1279,
            "vdnat_sha256": zero64,
            "wgsl_zero_float": True,
        },
        "substrates_verified_count": 5,
    }
    ep_ok = {**ep_body, "receipt_digest": domain_digest("vl.epistemic-physics.v1", ep_body)}
    assert audit_epistemic_physics_receipt(ep_ok)["status"] == "PASS"
    stage27_checks += 1
    for bad_ep_body in (
        {**ep_body, "contains_float": True},
        {**ep_body, "substrate1_lean4_spine": {**ep_body["substrate1_lean4_spine"], "all_four_modules_zero_sorry_zero_axiom": False}},
        {**ep_body, "substrate2_wasm0_nuclei": {**ep_body["substrate2_wasm0_nuclei"], "vl_wasm0_imports": 1}},
        {**ep_body, "substrate3_verilog_rtl": {**ep_body["substrate3_verilog_rtl"], "mismatches_py_vs_verilog_rtl": 1}},
        {**ep_body, "substrate4_acoustic_wav_qpsk": {**ep_body["substrate4_acoustic_wav_qpsk"], "high_noise_low_snr_admitted": 1}},
        {**ep_body, "substrate5_vdna_crn_wgsl": {**ep_body["substrate5_vdna_crn_wgsl"], "wgsl_zero_float": False}},
    ):
        bad_ep = {**bad_ep_body, "receipt_digest": domain_digest("vl.epistemic-physics.v1", bad_ep_body)}
        try:
            audit_epistemic_physics_receipt(bad_ep)
        except AuditError:
            stage27_checks += 1
        else:
            raise AuditError("Forged vl.epistemic-physics.v1 unexpectedly accepted!")

    # Stage 30 selftest: `vl.rup-certificate.v1` (#38) & `vl.handwritten-ai.v1` (#39)
    stage30_checks = 0
    rup_f_l0 = [[-1], [-2], [1, 3, 4], [1, 3, -4], [2, -3, 5], [2, -3, -5]]
    rup_p_l0 = [[1, 3], []]
    rup_f_sha = _sha256_dimacs_stream_py(5, rup_f_l0, "selftest_f")
    rup_p_sha = _sha256_dimacs_stream_py(5, rup_p_l0, "selftest_p")
    rup_body: dict[str, Any] = {
        "contains_float": False,
        "core_formula_clauses": 6,
        "formula_sha256": rup_f_sha,
        "inline_witness": {
            "formula_clauses": rup_f_l0,
            "model": None,
            "proof_clauses": rup_p_l0,
        },
        "lean_soundness": {
            "lean_file_sha256": zero64,
            "module": "VLMath.Core.Stage30WitnessBridge",
            "theorem": "VLMath.Stage30WitnessBridge.checkTreeRUP_unsat_sound",
            "zero_sorry_verified": True,
        },
        "n_clauses": 6,
        "n_vars": 5,
        "problem_id": "selftest_l0_2wl_unsat",
        "proof_mode": "INLINE_WITNESS",
        "proof_sha256": rup_p_sha,
        "raw_proof_steps": 2,
        "schema": "vl.rup-certificate.v1",
        "status": "CERTIFIED_UNSAT_RUP",
        "trimmed_proof_steps": 2,
        "verifiers_passed": ["lean4", "python", "rust", "wasm0"],
        "wasm_imports": 0,
    }
    rup_ok = {**rup_body, "receipt_digest": domain_digest("vl.rup-certificate.v1", rup_body)}
    assert audit_rup_certificate_receipt(rup_ok)["status"] == "PASS"
    stage30_checks += 1

    # Sparse max-i32 n_vars (2^31-1) inline replay MUST verify in O(|clauses|) without OOM/overflow
    rup_hi_f = [[0x7FFF_FFFF], [-0x7FFF_FFFF]]
    rup_hi_p: list[list[int]] = [[]]
    rup_hi_body: dict[str, Any] = {
        **rup_body,
        "core_formula_clauses": 2,
        "formula_sha256": _sha256_dimacs_stream_py(0x7FFF_FFFF, rup_hi_f, "selftest_hi_f"),
        "inline_witness": {"formula_clauses": rup_hi_f, "model": None, "proof_clauses": rup_hi_p},
        "n_clauses": 2,
        "n_vars": 0x7FFF_FFFF,
        "problem_id": "selftest_sparse_i32max_unsat",
        "proof_sha256": _sha256_dimacs_stream_py(0x7FFF_FFFF, rup_hi_p, "selftest_hi_p"),
        "raw_proof_steps": 1,
        "trimmed_proof_steps": 1,
    }
    rup_hi_ok = {**rup_hi_body, "receipt_digest": domain_digest("vl.rup-certificate.v1", rup_hi_body)}
    assert audit_rup_certificate_receipt(rup_hi_ok)["status"] == "PASS"
    stage30_checks += 1

    rup_sat_f = [[1, 2], [-1, 3], [-2, -3]]
    rup_sat_m = [1, 0, 1]
    rup_sat_body: dict[str, Any] = {
        "contains_float": False,
        "core_formula_clauses": 0,
        "formula_sha256": _sha256_dimacs_stream_py(3, rup_sat_f, "selftest_sat_f"),
        "inline_witness": {
            "formula_clauses": rup_sat_f,
            "model": rup_sat_m,
            "proof_clauses": None,
        },
        "lean_soundness": {
            "lean_file_sha256": zero64,
            "module": "VLMath.Core.Stage30ComputationSoundness",
            "theorem": "VLMath.Stage30ComputationSoundness.rup_proof_unsat_sound",
            "zero_sorry_verified": True,
        },
        "n_clauses": 3,
        "n_vars": 3,
        "problem_id": "selftest_sat_3cnf",
        "proof_mode": "INLINE_WITNESS",
        "proof_sha256": hashlib.sha256(bytes(rup_sat_m)).hexdigest(),
        "raw_proof_steps": 0,
        "schema": "vl.rup-certificate.v1",
        "status": "CERTIFIED_SAT_MODEL",
        "trimmed_proof_steps": 0,
        "verifiers_passed": ["python", "rust"],
        "wasm_imports": -1,
    }
    rup_sat_ok = {**rup_sat_body, "receipt_digest": domain_digest("vl.rup-certificate.v1", rup_sat_body)}
    assert audit_rup_certificate_receipt(rup_sat_ok)["status"] == "PASS"
    stage30_checks += 1

    rup_ext_body: dict[str, Any] = {
        **rup_body,
        "inline_witness": None,
        "lean_soundness": {
            "lean_file_sha256": zero64,
            "module": "VLMath.Core.Stage30ComputationSoundness",
            "theorem": "VLMath.Stage30ComputationSoundness.rup_proof_unsat_sound",
            "zero_sorry_verified": True,
        },
        "problem_id": "selftest_external_deep_unsat",
        "proof_mode": "EXTERNAL_DIGEST_3WAY",
        "raw_proof_steps": 100780,
        "trimmed_proof_steps": 96850,
        "verifiers_passed": ["python", "rust", "wasm0"],
    }
    rup_ext_ok = {**rup_ext_body, "receipt_digest": domain_digest("vl.rup-certificate.v1", rup_ext_body)}
    assert audit_rup_certificate_receipt(rup_ext_ok)["status"] == "PASS"
    stage30_checks += 1

    rup_ref_p = [[]]
    rup_ref_body: dict[str, Any] = {
        **rup_body,
        "core_formula_clauses": 0,
        "inline_witness": {
            "formula_clauses": rup_f_l0,
            "model": None,
            "proof_clauses": rup_ref_p,
        },
        "lean_soundness": {
            "lean_file_sha256": zero64,
            "module": "VLMath.Core.Stage30ComputationSoundness",
            "theorem": "VLMath.Stage30ComputationSoundness.rup_proof_unsat_sound",
            "zero_sorry_verified": True,
        },
        "problem_id": "selftest_refused_bogus_empty",
        "proof_sha256": _sha256_dimacs_stream_py(5, rup_ref_p, "selftest_ref_p"),
        "raw_proof_steps": 1,
        "status": "REFUSED_INVALID_PROOF",
        "trimmed_proof_steps": 1,
        "verifiers_passed": [],
        "wasm_imports": 0,
    }
    rup_ref_ok = {**rup_ref_body, "receipt_digest": domain_digest("vl.rup-certificate.v1", rup_ref_body)}
    assert audit_rup_certificate_receipt(rup_ref_ok)["status"] == "PASS"
    stage30_checks += 1

    bad_rup_trail = [[1, 3], [], [1]]
    bad_rup_missing_empty = [[1, 3]]
    bad_rup_bogus = [[]]
    bad_sat_m = [0, 0, 1]
    for bad_rup_b in (
        {**rup_body, "contains_float": True},
        {**rup_body, "wasm_imports": 1},
        {**rup_body, "problem_id": "\u0085"},
        {**rup_body, "problem_id": "\ufeff"},
        {**rup_body, "lean_soundness": {**rup_body["lean_soundness"], "zero_sorry_verified": False}},
        {
            **rup_body,
            "lean_soundness": {
                "lean_file_sha256": zero64,
                "module": "VLMath.Core.Stage30ComputationSoundness",
                "theorem": "VLMath.Stage30WitnessBridge.checkHintedRUP_unsat_sound",
                "zero_sorry_verified": True,
            },
        },
        {
            **rup_body,
            "inline_witness": {**rup_body["inline_witness"], "proof_clauses": bad_rup_bogus},
            "proof_sha256": _sha256_dimacs_stream_py(5, bad_rup_bogus, "bad_bogus"),
            "trimmed_proof_steps": 1,
        },
        {
            **rup_body,
            "inline_witness": {**rup_body["inline_witness"], "proof_clauses": bad_rup_trail},
            "proof_sha256": _sha256_dimacs_stream_py(5, bad_rup_trail, "bad_trail"),
            "raw_proof_steps": 3,
            "trimmed_proof_steps": 3,
        },
        {
            **rup_body,
            "inline_witness": {**rup_body["inline_witness"], "proof_clauses": bad_rup_missing_empty},
            "proof_sha256": _sha256_dimacs_stream_py(5, bad_rup_missing_empty, "bad_no_empty"),
            "trimmed_proof_steps": 1,
        },
        {
            **rup_sat_body,
            "inline_witness": {**rup_sat_body["inline_witness"], "model": bad_sat_m},
            "proof_sha256": hashlib.sha256(bytes(bad_sat_m)).hexdigest(),
        },
        {**rup_sat_body, "verifiers_passed": ["wasm0"], "wasm_imports": 0},
        {**rup_ext_body, "verifiers_passed": ["python", "rust"], "wasm_imports": -1},
        {**rup_body, "core_formula_clauses": 0, "status": "REFUSED_INVALID_PROOF", "verifiers_passed": []},
        {
            **rup_ref_body,
            "inline_witness": {"formula_clauses": rup_f_l0, "model": "bad", "proof_clauses": None},
        },
    ):
        bad_rup = {**bad_rup_b, "receipt_digest": domain_digest("vl.rup-certificate.v1", bad_rup_b)}
        try:
            audit_rup_certificate_receipt(bad_rup)
        except AuditError:
            stage30_checks += 1
        else:
            raise AuditError("Forged vl.rup-certificate.v1 unexpectedly accepted!")

    hw_aut: dict[str, Any] = {
        "actions": ["key", "go", "reset"],
        "distinguishing_suffixes": [[], ["go"], ["key", "go"]],
        "initial_state": 0,
        "observations": [[0, 0], [0, 0], [1, 0], [0, 0]],
        "state_count": 4,
        "state_prefixes": [[], ["key"], ["key", "go"], ["go"]],
        "transitions": [[1, 3, 0], [1, 2, 0], [2, 2, 0], [3, 3, 0]],
    }
    hw_net_name = "self-improving-q16-ai-v2"
    hw_net_dg = domain_digest(
        "tempsynth.q16-network.v1",
        _reconstruct_handwritten_q16_manifest_py(
            hw_net_name, 4, 3, 2, hw_aut["observations"], hw_aut["transitions"]
        ),
    )
    hw_art_dg = domain_digest(
        "tempsynth.handwritten-q16-automaton.v1",
        {"automaton": hw_aut, "network_digest": hw_net_dg, "schema": "tempsynth.handwritten-q16-automaton.v1"},
    )
    hw_body: dict[str, Any] = {
        "automaton": hw_aut,
        "contains_float": False,
        "drift_adaptation": {
            "drift_witness": ["go", "key", "go"],
            "monotone_suffix_retention": True,
            "v1_predicted_obs": [1, 0],
            "v1_state_count": 3,
            "v1_suffix_count": 3,
            "v2_actual_obs": [0, 0],
            "v2_state_count": 4,
            "v2_suffix_count": 4,
        },
        "handwritten_artifact_digest": hw_art_dg,
        "lean_soundness": {
            "lean_file_sha256": zero64,
            "module": "VLMath.Core.Stage30ComputationSoundness",
            "theorem": "VLMath.Stage30ComputationSoundness.q16_handwritten_automaton_readout_exact",
            "zero_sorry_verified": True,
        },
        "network_digest": hw_net_dg,
        "network_input_size": 7,
        "network_name": hw_net_name,
        "network_nonzero_weights": 39,
        "network_output_size": 6,
        "schema": "vl.handwritten-ai.v1",
        "status": "VERIFIED_HANDWRITTEN_SILICON_AI",
        "vdna_lowering": {
            "all_transitions_exact": True,
            "ecc": "rs32_28",
            "tile_count": 18,
            "transitions_verified_0_lsb": 12,
        },
        "verilog_rtl": {
            "iverilog_0_lsb_exact": True,
            "iverilog_simulated": True,
            "module_name": "vl_handwritten_ai_v2_tile",
            "verilog_bytes": 12602,
            "verilog_sha256": zero64,
            "zero_float_audit_pass": True,
        },
        "vlmath_crosscheck": {
            "agrees_with_active_lstar": True,
            "vlmath_class_count": 4,
            "vlmath_refinement_rounds": 2,
            "witness_moore_bounded": True,
        },
    }
    hw_ok = {**hw_body, "receipt_digest": domain_digest("vl.handwritten-ai.v1", hw_body)}
    assert audit_handwritten_ai_receipt(hw_ok)["status"] == "PASS"
    stage30_checks += 1

    # Valid REFUSED_HANDWRITTEN_AI when RTL simulation failed
    hw_ref_body = {
        **hw_body,
        "status": "REFUSED_HANDWRITTEN_AI",
        "verilog_rtl": {**hw_body["verilog_rtl"], "iverilog_0_lsb_exact": False},
    }
    hw_ref_ok = {**hw_ref_body, "receipt_digest": domain_digest("vl.handwritten-ai.v1", hw_ref_body)}
    assert audit_handwritten_ai_receipt(hw_ref_ok)["status"] == "PASS"
    stage30_checks += 1

    non_min_aut = {**hw_aut, "distinguishing_suffixes": [[]]}
    non_min_dg = domain_digest(
        "tempsynth.handwritten-q16-automaton.v1",
        {"automaton": non_min_aut, "network_digest": hw_net_dg, "schema": "tempsynth.handwritten-q16-automaton.v1"},
    )
    bad_pref_aut = {**hw_aut, "state_prefixes": [[], [], [], []]}
    bad_pref_dg = domain_digest(
        "tempsynth.handwritten-q16-automaton.v1",
        {"automaton": bad_pref_aut, "network_digest": hw_net_dg, "schema": "tempsynth.handwritten-q16-automaton.v1"},
    )
    bad_net_art_dg = domain_digest(
        "tempsynth.handwritten-q16-automaton.v1",
        {"automaton": hw_aut, "network_digest": zero64, "schema": "tempsynth.handwritten-q16-automaton.v1"},
    )
    for bad_hw_b in (
        {**hw_body, "contains_float": True},
        {**hw_body, "status": "REFUSED_HANDWRITTEN_AI"},
        {**hw_body, "network_digest": zero64, "handwritten_artifact_digest": bad_net_art_dg},
        {**hw_body, "automaton": bad_pref_aut, "handwritten_artifact_digest": bad_pref_dg},
        {**hw_body, "automaton": non_min_aut, "handwritten_artifact_digest": non_min_dg},
        {**hw_body, "network_nonzero_weights": 38},
        {**hw_body, "drift_adaptation": {**hw_body["drift_adaptation"], "v1_predicted_obs": [0, 0]}},
        {**hw_body, "drift_adaptation": {**hw_body["drift_adaptation"], "v2_actual_obs": [1, 0]}},
        {**hw_body, "drift_adaptation": {**hw_body["drift_adaptation"], "v2_suffix_count": 2}},
        {**hw_body, "vdna_lowering": {**hw_body["vdna_lowering"], "transitions_verified_0_lsb": 11}},
        {**hw_body, "verilog_rtl": {**hw_body["verilog_rtl"], "iverilog_0_lsb_exact": False}},
        {**hw_body, "verilog_rtl": {**hw_body["verilog_rtl"], "module_name": "\u0085"}},
        {**hw_body, "lean_soundness": {**hw_body["lean_soundness"], "zero_sorry_verified": False}},
    ):
        bad_hw = {**bad_hw_b, "receipt_digest": domain_digest("vl.handwritten-ai.v1", bad_hw_b)}
        try:
            audit_handwritten_ai_receipt(bad_hw)
        except AuditError:
            stage30_checks += 1
        else:
            raise AuditError("Forged vl.handwritten-ai.v1 unexpectedly accepted!")

    # In-Motion PSLM selftest (`vl.pslm-motion.v1`)
    pslm_body: dict[str, Any] = {
        "axiom_bytes": 1000,
        "axiom_count_admitted": 42,
        "axiom_count_blocked_poison": 2,
        "axiom_count_in": 49,
        "axiom_count_pruned_mdl": 5,
        "conditional_304_hits": 1,
        "crawl_pages_blocked": 1,
        "crawl_pages_fetched": 3,
        "drift_rejections": 1,
        "entailed_prop_count": 88,
        "external_bytes_fetched": 4096,
        "hallucination_ppm": 0,
        "injection_sanitized_count": 1,
        "manifold_bytes": 912,
        "manifold_dim": 12,
        "max_local_bytes": 65536,
        "mdl_ratio_ppm": 244140,
        "peak_resident_bytes": 1912,
        "prev_receipt_sha256": zero64,
        "receipt_version": 1,
        "schema": "vl.pslm-motion.v1",
        "seq": 1,
        "ssrf_blocks": 1,
        "status": "OK",
        "total_state_bytes": 1912,
    }
    pslm_ok = {**pslm_body, "receipt_digest": domain_digest("vl.pslm-motion.v1", pslm_body)}
    assert audit_pslm_motion_receipt(pslm_ok)["status"] == "PASS"
    stage30_checks += 1
    for bad_pb in (
        {**pslm_body, "total_state_bytes": 1913},
        {**pslm_body, "peak_resident_bytes": 70000},
        {**pslm_body, "hallucination_ppm": 1},
        {**pslm_body, "manifold_dim": 0},
    ):
        bad_p = {**bad_pb, "receipt_digest": domain_digest("vl.pslm-motion.v1", bad_pb)}
        try:
            audit_pslm_motion_receipt(bad_p)
        except AuditError:
            stage30_checks += 1
        else:
            raise AuditError("Forged vl.pslm-motion.v1 unexpectedly accepted!")

    # Lifted Constraint Engine selftest (`vl.constraint-motion.v1`)
    cm_sat_body: dict[str, Any] = {
        "assignment_sha256": "1" * 64,
        "certificate_sha256": "2" * 64,
        "certified_automorphisms": 0,
        "clauses": 6,
        "decided_by_stage": "1_F2_RREF",
        "dpll_nodes": 0,
        "f2_xors_extracted": 3,
        "receipt_version": 1,
        "schema": "vl.constraint-motion.v1",
        "source_digest": "3" * 64,
        "status": "SAT",
        "unsatisfied": 0,
        "variables": 4,
        "verified_flips": 0,
        "weight_events": 0,
        "z_adders_lifted": 0,
    }
    cm_sat_ok = {**cm_sat_body, "receipt_digest": domain_digest("vl.constraint-motion.v1", cm_sat_body)}
    assert audit_constraint_motion_receipt(cm_sat_ok)["status"] == "PASS"
    stage30_checks += 1
    cm_unsat_body: dict[str, Any] = {
        **cm_sat_body,
        "assignment_sha256": zero64,
        "status": "UNSAT",
        "unsatisfied": 1,
    }
    cm_unsat_ok = {**cm_unsat_body, "receipt_digest": domain_digest("vl.constraint-motion.v1", cm_unsat_body)}
    assert audit_constraint_motion_receipt(cm_unsat_ok)["status"] == "PASS"
    stage30_checks += 1
    cm_unres_body: dict[str, Any] = {
        **cm_sat_body,
        "decided_by_stage": "4_DPLL",
        "status": "UNRESOLVED",
        "unsatisfied": 2,
    }
    cm_unres_ok = {**cm_unres_body, "receipt_digest": domain_digest("vl.constraint-motion.v1", cm_unres_body)}
    assert audit_constraint_motion_receipt(cm_unres_ok)["status"] == "PASS"
    stage30_checks += 1
    for bad_cb in (
        {**cm_sat_body, "unsatisfied": 1},
        {**cm_sat_body, "assignment_sha256": zero64},
        {**cm_sat_body, "certificate_sha256": zero64},
        {**cm_sat_body, "decided_by_stage": "\u0085"},
        {**cm_unsat_body, "assignment_sha256": "1" * 64},
        {**cm_unsat_body, "certificate_sha256": zero64},
        {**cm_unsat_body, "unsatisfied": 0},
        {**cm_unsat_body, "unsatisfied": 99},
        {**cm_unres_body, "unsatisfied": 0},
    ):
        bad_c = {**bad_cb, "receipt_digest": domain_digest("vl.constraint-motion.v1", bad_cb)}
        try:
            audit_constraint_motion_receipt(bad_c)
        except AuditError:
            stage30_checks += 1
        else:
            raise AuditError("Forged vl.constraint-motion.v1 unexpectedly accepted!")

    return {
        "checks": checks,
        "stage11_checks": stage11_checks,
        "stage12_checks": stage12_checks,
        "stage13_checks": stage13_checks,
        "stage14_checks": stage14_checks,
        "stage15_checks": stage15_checks,
        "stage16_checks": stage16_checks,
        "stage17_checks": stage17_checks,
        "stage18_checks": stage18_checks,
        "stage19_checks": stage19_checks,
        "stage20_checks": stage20_checks,
        "stage21_checks": stage21_checks,
        "stage22_checks": stage22_checks,
        "stage23_checks": stage23_checks,
        "stage24_checks": stage24_checks,
        "stage25_checks": stage25_checks,
        "stage26_checks": stage26_checks,
        "stage27_checks": stage27_checks,
        "stage30_checks": stage30_checks,
        "stage56_checks": stage56_checks,
        "stage7_checks": stage7_checks,
        "stage9_checks": stage9_checks,
        "status": "PASS",
        "verifier": "audit.py",
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] == "--selftest":
        vpath = Path(args[1]) if len(args) > 1 else None
        res = run_selftest(vpath)
        print(json.dumps(res, sort_keys=True))
        return 0
    if args[0] == "--bundle":
        raw_bytes = Path(args[1]).read_bytes()
        bundle = parse_strict_json(raw_bytes)
        if not isinstance(bundle, Mapping):
            raise AuditError("Bundle root must be a JSON object.")
        schema = bundle.get("schema", "")
        if schema in (
            "vl.workbench-session.v1",
            "vl.obstruction-route.v1",
            "vl.internet-vi.v1",
            "vl.benchmark-scorecard.v1",
            "vl.bootstrap-manifest.v1",
            "vl.chat-turn.v1",
            "vl.cross-wave-evidence.v1",
            "vl.compounding-loop.v1",
            "vl.factored-koopman.v1",
            "vl.carleman-fp-capsule.v1",
            "vl.silicon-skill-receipt.v1",
            "vl.online-compounding.v1",
            "vl.ontology-extension.v1",
            "vl.intention-navigation.v1",
            "vl.polyphonic-bridge.v1",
            "vl.epistemic-physics.v1",
            "vl.rup-certificate.v1",
            "vl.handwritten-ai.v1",
            "vl.pslm-motion.v1",
            "vl.constraint-motion.v1",
        ):
            def _no_neg_zero(tok: str) -> int:
                if tok == "-0":
                    raise AuditError("Negative zero (-0) forbidden in canonical-metadata-v1.")
                return int(tok)

            def _no_float_tok(tok: str) -> float:
                raise AuditError(f"Float token {tok!r} forbidden in canonical-metadata-v1.")

            json.loads(
                raw_bytes.decode("utf-8", errors="strict"),
                parse_int=_no_neg_zero,
                parse_float=_no_float_tok,
            )
        if schema == "vl.continuity-bundle.v1":
            res = audit_continuity_bundle(bundle)
        elif schema == "vl.rewrite-proof.v1":
            res = audit_rewrite_proof(bundle)
        elif schema == "vl.sheaf-bundle.v1":
            res = audit_sheaf_bundle(bundle)
        elif schema == "vl.snc-capsule.v1":
            res = audit_snc_capsule(bundle)
        elif schema == "vl.koopman-bundle.v1":
            res = audit_koopman_bundle(bundle)
        elif schema == "vl.pfg001-flow.v1":
            res = audit_pfg001_flow_bundle(bundle)
        elif schema == "vl.vi-consensus.v1":
            res = audit_vi_consensus_bundle(bundle)
        elif schema == "vl.precision-enclosure.v1":
            res = audit_precision_enclosure_bundle(bundle)
        elif schema == "vl.symplectic-ray.v1":
            res = audit_symplectic_ray_bundle(bundle)
        elif schema == "vl.lift-receipt.v1":
            res = audit_lift_receipt(bundle)
        elif schema == "vl.model-state-snapshot.v2":
            res = audit_model_state_snapshot_v2(bundle)
        elif schema == "vl.procedural-model-genome.v1":
            res = audit_procedural_model_genome(bundle)
        elif schema == "vl.key-state-capsule.v1":
            res = audit_key_state_capsule(bundle)
        elif schema == "vl.path-compute-receipt.v1":
            res = audit_path_compute_receipt(bundle)
        elif schema == "vl.gcpu-relay.v1":
            res = audit_gcpu_relay_receipt(bundle)
        elif schema == "vl.workspace-coherence.v1":
            res = audit_workspace_coherence_receipt(bundle)
        elif schema == "vl.hardware-realizer.v1":
            res = audit_hardware_realizer_receipt(bundle)
        elif schema == "vl.fleet-dispatch.v1":
            res = audit_fleet_dispatch_receipt(bundle)
        elif schema == "vl.eg2-fleet-expansion.v1":
            res = audit_eg2_fleet_expansion_receipt(bundle)
        elif schema == "vl.fab16m-mesh.v1":
            res = audit_fab16m_mesh_receipt(bundle)
        elif schema == "vl.vllang-execution.v1":
            res = audit_vllang_execution_receipt(bundle)
        elif schema == "vl.workbench-session.v1":
            res = audit_workbench_session_receipt(bundle)
        elif schema == "vl.obstruction-route.v1":
            res = audit_obstruction_route_receipt(bundle)
        elif schema == "vl.internet-vi.v1":
            res = audit_internet_vi_receipt(bundle)
        elif schema == "vl.benchmark-scorecard.v1":
            res = audit_benchmark_scorecard_receipt(bundle)
        elif schema == "vl.bootstrap-manifest.v1":
            res = audit_bootstrap_manifest_receipt(bundle)
        elif schema == "vl.chat-turn.v1":
            res = audit_chat_turn_receipt(bundle)
        elif schema == "vl.cross-wave-evidence.v1":
            res = audit_cross_wave_evidence_receipt(bundle)
        elif schema == "vl.compounding-loop.v1":
            res = audit_compounding_loop_receipt(bundle)
        elif schema == "vl.factored-koopman.v1":
            res = audit_factored_koopman_receipt(bundle)
        elif schema == "vl.carleman-fp-capsule.v1":
            res = audit_carleman_fp_capsule_receipt(bundle)
        elif schema == "vl.silicon-skill-receipt.v1":
            res = audit_silicon_skill_receipt(bundle)
        elif schema == "vl.online-compounding.v1":
            res = audit_online_compounding_receipt(bundle)
        elif schema == "vl.ontology-extension.v1":
            res = audit_ontology_extension_receipt(bundle)
        elif schema == "vl.intention-navigation.v1":
            res = audit_intention_navigation_receipt(bundle)
        elif schema == "vl.polyphonic-bridge.v1":
            res = audit_polyphonic_bridge_receipt(bundle)
        elif schema == "vl.epistemic-physics.v1":
            res = audit_epistemic_physics_receipt(bundle)
        elif schema == "vl.rup-certificate.v1":
            res = audit_rup_certificate_receipt(bundle)
        elif schema == "vl.handwritten-ai.v1":
            res = audit_handwritten_ai_receipt(bundle)
        elif schema == "vl.pslm-motion.v1":
            res = audit_pslm_motion_receipt(bundle)
        elif schema == "vl.constraint-motion.v1":
            res = audit_constraint_motion_receipt(bundle)
        else:
            raise AuditError(f"Unknown bundle schema {schema!r}.")
        print(json.dumps(res, sort_keys=True))
        return 0
    raise SystemExit("Usage: python audit.py [--selftest [vectors.json] | --bundle <bundle.json>]")


if __name__ == "__main__":
    raise SystemExit(main())
