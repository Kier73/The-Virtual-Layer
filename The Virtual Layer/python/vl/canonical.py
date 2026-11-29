r"""Canonical serialization, domain-separated digests, `canonical-metadata-v1`,
`temporal-coordinate-v2`, and zero-dependency RFC 8032 Ed25519 cryptography.

Strict Layer 0 of **The Virtual Layer** (`vl.canonical`): imports ONLY Python stdlib.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
import struct
from typing import Any

MAX_SAFE_INTEGER: int = (1 << 53) - 1
MAX_JSON_DEPTH: int = 32
GENESIS_DIGEST: str = "0" * 64

_TEMPORAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{16}\Z")


class CanonicalError(ValueError):
    """Raised when a value or byte sequence violates canonical representation rules."""


# ============================================================================
# 1. General Canonical JSON & Domain-Separated SHA-256
# ============================================================================

def _clean_general_value(val: Any, depth: int = 0) -> Any:
    if depth > MAX_JSON_DEPTH:
        raise CanonicalError(f"JSON nesting depth exceeds limit ({MAX_JSON_DEPTH}).")
    if val is None or type(val) is bool or type(val) is int:
        return val
    if type(val) is float:
        if not math.isfinite(val):
            raise CanonicalError("Non-finite float (NaN/Inf) rejected.")
        return 0.0 if val == 0.0 else val
    if type(val) is str:
        try:
            val.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise CanonicalError("Lone UTF-16 surrogate rejected in string.") from exc
        return val
    if isinstance(val, (list, tuple)):
        return [_clean_general_value(item, depth + 1) for item in val]
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        for k, v in val.items():
            if type(k) is not str:
                raise CanonicalError("JSON object keys must be exact strings.")
            try:
                k.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise CanonicalError("Lone UTF-16 surrogate rejected in object key.") from exc
            out[k] = _clean_general_value(v, depth + 1)
        return out
    raise CanonicalError(f"Unsupported canonical type: {type(val).__name__}")


def canonical_bytes(value: Any) -> bytes:
    """Serialize `value` into deterministic compact sorted UTF-8 JSON bytes."""
    cleaned = _clean_general_value(value, 0)
    return json.dumps(
        cleaned,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8", errors="strict")


def canonical_json(value: Any) -> str:
    """Return canonical UTF-8 JSON string representation of `value`."""
    return canonical_bytes(value).decode("utf-8", errors="strict")


def parse_strict_json(raw: str | bytes, *, max_depth: int = MAX_JSON_DEPTH) -> Any:
    """Parse JSON strictly: reject duplicate keys, NaN/Inf, lone surrogates, BOM, and excessive depth."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw)
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            raise CanonicalError("UTF-8 BOM rejected.")
        try:
            text = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise CanonicalError("Invalid UTF-8 byte sequence.") from exc
    elif type(raw) is str:
        if raw.startswith("\ufeff"):
            raise CanonicalError("UTF-8 BOM rejected.")
        try:
            raw.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise CanonicalError("Lone UTF-16 surrogate in input string.") from exc
        text = raw
    else:
        raise CanonicalError(f"Expected str or bytes, got {type(raw).__name__}.")

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise CanonicalError(f"Duplicate JSON object key: {k!r}")
            obj[k] = v
        return obj

    def _no_constants(token: str) -> Any:
        raise CanonicalError(f"Forbidden non-finite JSON token: {token!r}")

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_dup_pairs,
            parse_constant=_no_constants,
        )
    except CanonicalError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise CanonicalError(f"Invalid strict JSON: {exc}") from exc

    def _check_depth_and_strings(v: Any, d: int) -> Any:
        if d > max_depth:
            raise CanonicalError(f"JSON depth exceeds limit ({max_depth}).")
        if type(v) is str:
            try:
                v.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise CanonicalError("Decoded string contains lone UTF-16 surrogate.") from exc
            return v
        if type(v) is list:
            for item in v:
                _check_depth_and_strings(item, d + 1)
            return v
        if type(v) is dict:
            for k, val in v.items():
                try:
                    k.encode("utf-8", errors="strict")
                except UnicodeEncodeError as exc:
                    raise CanonicalError("Decoded key contains lone UTF-16 surrogate.") from exc
                _check_depth_and_strings(val, d + 1)
            return v
        return v

    return _check_depth_and_strings(parsed, 0)


def sha256_hex(data: bytes) -> str:
    """Return lowercase 64-hex FIPS 180-4 SHA-256 digest."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise CanonicalError("sha256_hex requires bytes-like input.")
    return hashlib.sha256(data).hexdigest()


def domain_digest(domain: str, payload: Any) -> str:
    r"""Compute domain-separated digest $\mathrm{SHA256}(\text{domain} \parallel \texttt{0x00} \parallel \mathrm{canonical\_bytes}(\text{payload}))$."""
    if type(domain) is not str or not domain or "\x00" in domain:
        raise CanonicalError("Invalid domain tag.")
    h = hashlib.sha256()
    h.update(domain.encode("utf-8", errors="strict"))
    h.update(b"\x00")
    h.update(canonical_bytes(payload))
    return h.hexdigest()


# ============================================================================
# 2. Canonical Metadata Profile v1 (`canonical-metadata-v1` Interop Standard)
# ============================================================================

def validate_canonical_metadata_v1(value: Any, field: str = "$", seen: set[int] | None = None) -> None:
    """Validate strict `canonical-metadata-v1` value domain (safe ints, no floats, ASCII keys, valid UTF-8)."""
    if value is None or type(value) is bool:
        return
    if type(value) is str:
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise CanonicalError(f"{field}: invalid Unicode scalar string.") from exc
        return
    if type(value) is int:
        if abs(value) > MAX_SAFE_INTEGER:
            raise CanonicalError(f"{field}: integer outside IEEE-754 safe range (+/- 2^53 - 1).")
        return
    if type(value) is float:
        raise CanonicalError(f"{field}: floating-point numbers are forbidden in canonical-metadata-v1.")

    if seen is None:
        seen = set()
    if isinstance(value, (list, tuple, Mapping)):
        ident = id(value)
        if ident in seen:
            raise CanonicalError(f"{field}: cyclic container rejected.")
        seen.add(ident)
        try:
            if isinstance(value, Mapping):
                for k, v in value.items():
                    if type(k) is not str:
                        raise CanonicalError(f"{field}: object keys must be strings.")
                    try:
                        k.encode("utf-8", errors="strict")
                    except UnicodeEncodeError as exc:
                        raise CanonicalError(f"{field}: invalid Unicode key.") from exc
                    if not k.isascii():
                        raise CanonicalError(f"{field}: object keys must be ASCII in canonical-metadata-v1.")
                    validate_canonical_metadata_v1(v, f"{field}.{k}", seen)
            else:
                for idx, item in enumerate(value):
                    validate_canonical_metadata_v1(item, f"{field}[{idx}]", seen)
        finally:
            seen.remove(ident)
        return
    raise CanonicalError(f"{field}: unsupported type {type(value).__name__}.")


def encode_canonical_metadata_v1(doc: Mapping[str, Any]) -> bytes:
    """Encode a root object into canonical-metadata-v1 bytes terminated by a single LF."""
    if not isinstance(doc, Mapping):
        raise CanonicalError("canonical-metadata-v1 root must be a JSON object.")
    validate_canonical_metadata_v1(doc)
    body = json.dumps(
        doc,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8", errors="strict")
    return body + b"\n"


def canonical_metadata_v1_digest(doc: Mapping[str, Any]) -> str:
    """SHA-256 of canonical-metadata-v1 bytes excluding the trailing LF."""
    encoded = encode_canonical_metadata_v1(doc)
    return hashlib.sha256(encoded[:-1]).hexdigest()


def decode_canonical_metadata_v1(raw: bytes) -> dict[str, Any]:
    """Decode and byte-exact verify a `canonical-metadata-v1` document ending in exactly one LF."""
    if not isinstance(raw, bytes):
        raise CanonicalError("raw canonical-metadata-v1 artifact must be bytes.")
    if raw.startswith(b"\xef\xbb\xbf"):
        raise CanonicalError("UTF-8 BOM is forbidden.")
    if not raw.endswith(b"\n") or raw.endswith(b"\n\n") or raw.endswith(b"\r\n"):
        raise CanonicalError("Artifact must end in exactly one LF byte.")
    parsed = parse_strict_json(raw[:-1])
    if type(parsed) is not dict:
        raise CanonicalError("canonical-metadata-v1 root must be an object.")
    validate_canonical_metadata_v1(parsed)
    reencoded = encode_canonical_metadata_v1(parsed)
    if reencoded != raw:
        raise CanonicalError("Non-canonical JSON byte encoding (whitespace, key order, or escape mismatch).")
    return parsed


# ============================================================================
# 3. Temporal Coordinate v2 (`in-formation.temporal-numeric/2.0`)
# ============================================================================

def encode_temporal_int(value: int) -> str:
    """Encode arbitrary-precision integer as canonical base-10 string (`0` or `-?[1-9][0-9]*`)."""
    if type(value) is not int:
        raise CanonicalError("Temporal integer must be exact int.")
    return str(value)


def decode_temporal_int(token: str) -> int:
    """Decode canonical base-10 integer string, rejecting `-0`, `+1`, leading zeros, decimals, exponents."""
    if type(token) is not str or _TEMPORAL_INT_RE.fullmatch(token) is None:
        raise CanonicalError(f"Invalid temporal-coordinate-v2 integer token: {token!r}")
    return int(token, 10)


def encode_binary64_hex(value: float) -> str:
    """Encode finite IEEE-754 binary64 float as 16 lowercase big-endian hex characters (preserving -0.0)."""
    if type(value) is not float or not math.isfinite(value):
        raise CanonicalError("Temporal binary64 value must be a finite float.")
    return struct.pack(">d", value).hex()


def decode_binary64_hex(be_hex: str) -> float:
    """Decode 16-char lowercase big-endian IEEE-754 binary64 hex, rejecting NaN and +/-Infinity."""
    if type(be_hex) is not str or _HEX64_RE.fullmatch(be_hex) is None:
        raise CanonicalError(f"Invalid binary64 hex token: {be_hex!r}")
    val = struct.unpack(">d", bytes.fromhex(be_hex))[0]
    if not math.isfinite(val):
        raise CanonicalError("Non-finite IEEE-754 binary64 value rejected.")
    return val


def validate_chemical_tau_hex(be_hex: str) -> float:
    """Validate non-negative finite chemical tau binary64 token (+/-0.0 accepted, negative rejected)."""
    val = decode_binary64_hex(be_hex)
    if val < 0.0:
        raise CanonicalError("Chemical tau must be >= 0.")
    return val


def validate_chronon_phase_hex(real_be_hex: str, imag_be_hex: str, *, tol: float = 1e-12) -> tuple[float, float]:
    """Validate unit-circle complex phase pair `(re, im)` with `|re^2 + im^2 - 1| <= tol`."""
    re_v = decode_binary64_hex(real_be_hex)
    im_v = decode_binary64_hex(imag_be_hex)
    norm_sq = re_v * re_v + im_v * im_v
    if abs(norm_sq - 1.0) > tol:
        raise CanonicalError(f"Chronon phase off unit circle: |z|^2 = {norm_sq}")
    return re_v, im_v


@dataclass(frozen=True)
class TemporalCoordinateV2:
    """Exact cross-language temporal coordinate (`origin`, `stride`, `tick`, `domain_id`)."""

    domain_id: str
    origin: int
    stride: int
    tick: int

    def __post_init__(self) -> None:
        if type(self.domain_id) is not str or not self.domain_id.strip():
            raise CanonicalError("domain_id must be a non-empty string.")
        if type(self.origin) is not int or type(self.stride) is not int or type(self.tick) is not int:
            raise CanonicalError("origin, stride, and tick must be exact ints.")
        if self.stride <= 0:
            raise CanonicalError("stride must be strictly positive.")
        if (self.tick - self.origin) % self.stride != 0:
            raise CanonicalError(
                f"Tick {self.tick} is not aligned with origin {self.origin} under stride {self.stride}."
            )

    @property
    def step_index(self) -> int:
        return (self.tick - self.origin) // self.stride

    def to_dict(self) -> dict[str, str]:
        return {
            "domain_id": self.domain_id,
            "origin": encode_temporal_int(self.origin),
            "schema": "vl.temporal-coordinate.v2",
            "stride": encode_temporal_int(self.stride),
            "tick": encode_temporal_int(self.tick),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TemporalCoordinateV2":
        if raw.get("schema") != "vl.temporal-coordinate.v2":
            raise CanonicalError("Invalid temporal coordinate schema.")
        return cls(
            domain_id=str(raw["domain_id"]),
            origin=decode_temporal_int(raw["origin"]),
            stride=decode_temporal_int(raw["stride"]),
            tick=decode_temporal_int(raw["tick"]),
        )


# ============================================================================
# 4. Zero-Dependency RFC 8032 Ed25519 Public-Key Cryptography
# ============================================================================

_ED_P: int = (1 << 255) - 19
_ED_L: int = (1 << 252) + 27742317777372353535851937790883648493
_ED_D: int = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_2D: int = (2 * _ED_D) % _ED_P
_ED_SQRT_M1: int = pow(2, (_ED_P - 1) // 4, _ED_P)


def _ed_recover_x(y: int, sign: int) -> int:
    if y < 0 or y >= _ED_P:
        raise CanonicalError("Ed25519 y out of range.")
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
        raise CanonicalError("Point is not on Ed25519 curve.")
    if x == 0 and sign == 1:
        raise CanonicalError("Invalid negative zero x on Ed25519.")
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


def _ed_encode_point(pt: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = pt
    zi = pow(z, _ED_P - 2, _ED_P)
    xp = (x * zi) % _ED_P
    yp = (y * zi) % _ED_P
    return (yp | ((xp & 1) << 255)).to_bytes(32, "little")


def _ed_decode_point_strict(raw: bytes) -> tuple[int, int, int, int]:
    if len(raw) != 32:
        raise CanonicalError("Ed25519 encoded point must be 32 bytes.")
    val = int.from_bytes(raw, "little")
    sign = (val >> 255) & 1
    y = val & ((1 << 255) - 1)
    x = _ed_recover_x(y, sign)
    if (y | ((x & 1) << 255)).to_bytes(32, "little") != raw:
        raise CanonicalError("Non-canonical Ed25519 point encoding.")
    return (x, y, 1, (x * y) % _ED_P)


@dataclass(frozen=True)
class Ed25519Keypair:
    """RFC 8032 Ed25519 32-byte seed and derived 32-byte public key."""

    seed_hex: str
    public_key_hex: str

    @classmethod
    def from_seed(cls, seed: bytes | None = None) -> "Ed25519Keypair":
        raw_seed = os.urandom(32) if seed is None else bytes(seed)
        if len(raw_seed) != 32:
            raise CanonicalError("Ed25519 seed must be exactly 32 bytes.")
        h = hashlib.sha512(raw_seed).digest()
        a = int.from_bytes(h[:32], "little")
        a &= (1 << 254) - 8
        a |= 1 << 254
        pub = _ed_encode_point(_ed_mul(a, _ED_BASE))
        return cls(seed_hex=raw_seed.hex(), public_key_hex=pub.hex())

    def sign(self, message: bytes) -> str:
        return ed25519_sign(self.seed_hex, message)


def ed25519_sign(seed_hex: str, message: bytes) -> str:
    """Sign `message` using RFC 8032 deterministic Ed25519, returning 128 lowercase hex chars."""
    seed = bytes.fromhex(seed_hex)
    if len(seed) != 32:
        raise CanonicalError("Ed25519 seed must be 32 bytes.")
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    prefix = h[32:]
    pub = _ed_encode_point(_ed_mul(a, _ED_BASE))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _ED_L
    r_enc = _ed_encode_point(_ed_mul(r, _ED_BASE))
    k = int.from_bytes(hashlib.sha512(r_enc + pub + message).digest(), "little") % _ED_L
    s = (r + k * a) % _ED_L
    return (r_enc + s.to_bytes(32, "little")).hex()


def ed25519_verify(public_key_hex: str, message: bytes, signature_hex: str) -> bool:
    """Verify RFC 8032 §5.1.7 cofactored non-malleable (`S < L`) Ed25519 signature."""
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
        a_pt = _ed_decode_point_strict(pub_b)
        r_pt = _ed_decode_point_strict(r_enc)
        k = int.from_bytes(hashlib.sha512(r_enc + pub_b + message).digest(), "little") % _ED_L
        lhs = _ed_mul(8 * s_int, _ED_BASE)
        rhs = _ed_add(_ed_mul(8, r_pt), _ed_mul(8 * k, a_pt))
        return ((lhs[0] * rhs[2] - rhs[0] * lhs[2]) % _ED_P == 0) and (
            (lhs[1] * rhs[2] - rhs[1] * lhs[2]) % _ED_P == 0
        )
    except Exception:
        return False
