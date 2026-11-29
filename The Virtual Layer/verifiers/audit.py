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
  7. `NCR-007` non-linear Boolean ANF Koopman pullback closure packets (`vl.koopman-bundle.v1`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any

GENESIS_DIGEST: str = "0" * 64
MAX_SAFE_INTEGER: int = (1 << 53) - 1
_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z")
_RAT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)(?:/[1-9][0-9]*)?\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{16}\Z")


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
    except Exception:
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
    if not raw.endswith(b"\n") or raw.endswith(b"\n\n") or raw.endswith(b"\r\n"):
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
    members_sorted = sorted(set(str(m) for m in raw_members))
    if not members_sorted or len(members_sorted) != len(raw_members):
        raise AuditError("Invalid or duplicate quorum member_ids.")
    q_min = (len(members_sorted) // 2) + 1
    scheme = str(mem.get("signature_scheme", "ed25519-rfc8032"))

    if scheme == "ed25519-rfc8032":
        raw_pks = mem.get("member_public_keys")
        if not isinstance(raw_pks, Mapping) or sorted(str(k) for k in raw_pks.keys()) != members_sorted:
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


def audit_rewrite_proof(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify every AST rewrite step against declared sound algebraic rule schemas."""
    if bundle.get("schema") != "vl.rewrite-proof.v1":
        raise AuditError("Invalid rewrite proof schema.")
    rules = {str(r["rule_id"]): r for r in bundle["admitted_rules"]}
    cur = bundle["source_expr"]
    steps = list(bundle["steps"])
    for idx, st in enumerate(steps):
        rid = str(st["rule_id"])
        if rid not in rules:
            raise AuditError(f"Step {idx} uses unadmitted rule {rid!r}.")
        rule = rules[rid]
        direction = str(st.get("direction", "ltr"))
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


def audit_sheaf_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify `vl.sheaf-bundle.v1` in $O(N_1)$ operations:
    - If `consistent == True`: verify $\delta^0 x^* = c$.
    - If `consistent == False`: verify Fredholm dual 1-cocycle $(\delta^0)^\top y = \mathbf{0} \land \langle y, c \rangle \neq 0$.
    """
    if bundle.get("schema") != "vl.sheaf-bundle.v1":
        raise AuditError("Invalid sheaf bundle schema.")
    n0 = int(bundle["n0_dim"])
    n1 = int(bundle["n1_dim"])
    modulus = bundle.get("modulus")
    delta0_raw = bundle["delta0"]  # list of [row, col, val] sparse entries or dense rows
    c_vec = [_parse_rat(v) for v in bundle["cochain_c"]]
    if len(c_vec) != n1:
        raise AuditError("cochain_c length != n1_dim.")

    entries: list[tuple[int, int, Fraction]] = []
    for r, col, val in delta0_raw:
        ri, ci = int(r), int(col)
        if not (0 <= ri < n1 and 0 <= ci < n0):
            raise AuditError("delta0 index out of bounds.")
        entries.append((ri, ci, _parse_rat(val)))

    consistent = bool(bundle["consistent"])
    if consistent:
        sec = [_parse_rat(v) for v in bundle["global_section"]]
        if len(sec) != n0:
            raise AuditError("global_section length != n0_dim.")
        lhs = [Fraction(0, 1) for _ in range(n1)]
        for ri, ci, val in entries:
            lhs[ri] += val * sec[ci]
        for ri in range(n1):
            diff = lhs[ri] - c_vec[ri]
            if modulus is not None:
                p = int(modulus)
                if (diff.numerator % p) != 0:
                    raise AuditError(f"Sheaf section fails mod {p} at row {ri}.")
            elif diff != 0:
                raise AuditError(f"Sheaf section fails over Q at row {ri}: {lhs[ri]} != {c_vec[ri]}.")
        return {"consistent": True, "status": "PASS"}

    witness_y = [_parse_rat(v) for v in bundle["obstruction_witness_y"]]
    if len(witness_y) != n1:
        raise AuditError("obstruction_witness_y length != n1_dim.")
    dt_y = [Fraction(0, 1) for _ in range(n0)]
    for ri, ci, val in entries:
        dt_y[ci] += val * witness_y[ri]
    dot_yc = sum((witness_y[i] * c_vec[i] for i in range(n1)), Fraction(0, 1))

    if modulus is not None:
        p = int(modulus)
        if any((v.numerator % p) != 0 for v in dt_y):
            raise AuditError("Fredholm witness fails (delta^0)^T y == 0 mod p.")
        if (dot_yc.numerator % p) == 0:
            raise AuditError("Fredholm witness fails <y, c> != 0 mod p.")
    else:
        if any(v != 0 for v in dt_y):
            raise AuditError("Fredholm witness fails (delta^0)^T y == 0 over Q.")
        if dot_yc == 0:
            raise AuditError("Fredholm witness fails <y, c> != 0 over Q.")
    supp = [i for i, v in enumerate(witness_y) if (v.numerator % int(modulus) != 0 if modulus else v != 0)]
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

def _anf_mul(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    prod: set[int] = set()
    for a in left:
        for b in right:
            m = a | b
            if m in prod:
                prod.remove(m)
            else:
                prod.add(m)
    return tuple(sorted(prod))


def _anf_pullback(poly: tuple[int, ...], op_rows: Sequence[tuple[int, ...]]) -> tuple[int, ...]:
    res: set[int] = set()
    for mask in poly:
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
    width = int(bundle["width"])
    basis = [tuple(sorted(int(m) for m in poly)) for poly in bundle["basis_anf"]]
    operators = [
        [tuple(sorted(int(m) for m in row)) for row in op]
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
                if int(bit) & 1:
                    comb.symmetric_difference_update(basis[j])
            if tuple(sorted(comb)) != actual_pb:
                raise AuditError(f"Koopman pullback closure failed on operator {op_idx}, basis {i}.")
    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    exp_dg = domain_digest("vl.koopman-bundle.v1", body)
    if bundle.get("bundle_digest") != exp_dg:
        raise AuditError("Koopman bundle_digest mismatch.")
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
    op_rows = [tuple(sorted(set(int(m) for m in row))) for row in bundle["operator_anf"]]
    h_poly = tuple(sorted(set(int(m) for m in bundle["observer_anf"])))
    basis = [tuple(sorted(set(int(m) for m in p))) for p in bundle["krylov_basis_anf"]]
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
    return {"checks": checks, "status": "PASS", "verifier": "audit.py"}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] == "--selftest":
        vpath = Path(args[1]) if len(args) > 1 else None
        res = run_selftest(vpath)
        print(json.dumps(res, sort_keys=True))
        return 0
    if args[0] == "--bundle":
        bundle = parse_strict_json(Path(args[1]).read_bytes())
        schema = bundle.get("schema", "")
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
        else:
            raise AuditError(f"Unknown bundle schema {schema!r}.")
        print(json.dumps(res, sort_keys=True))
        return 0
    raise SystemExit("Usage: python audit.py [--selftest [vectors.json] | --bundle <bundle.json>]")


if __name__ == "__main__":
    raise SystemExit(main())
