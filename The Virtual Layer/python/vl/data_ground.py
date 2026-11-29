r"""`DATA-GROUND-001` Raw Byte Ground $(\mathbb{Z}/256\mathbb{Z})^n$ and Partial Lenses.

Every finite byte window ($n \le 65{,}536$) is unconditionally an element of $(\mathbb{Z}/256\mathbb{Z})^n$.
Partial lenses (`opaque`, `uint-be`, `uint-le`, `utf8`, `json` -> exact $\mathbb{Q}$, `ipv4-datagram`)
validate strict domain membership, verify round-trip $\Lambda^{-1}(\Lambda(b)) = b$ where invertible,
and preserve multi-view ambiguity (`interpretation_selected = None`) unless a single lens is requested.

Strict Layer 2 of **The Virtual Layer** (`vl.data_ground`): imports ONLY `vl.canonical`, `vl.triad`, stdlib.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
from typing import Any, Sequence

from vl.canonical import MAX_JSON_DEPTH, domain_digest, sha256_hex

MAX_WINDOW: int = 65_536
SUPPORTED_LENSES: tuple[str, ...] = (
    "opaque",
    "uint-be",
    "uint-le",
    "utf8",
    "json",
    "ipv4-datagram",
)


class DataGroundRefused(ValueError):
    """Raised when raw bytes exceed window bounds or violate a requested partial lens."""


@dataclass(frozen=True)
class LensView:
    """Typed partial-lens projection of a finite byte window."""

    lens: str
    invertible: bool
    roundtrip_verified: bool
    value: Any
    summary: dict[str, Any]


@dataclass(frozen=True)
class DataGroundEnvelope:
    r"""Admitted finite byte window $b \in (\mathbb{Z}/256\mathbb{Z})^n$ with candidate partial views."""

    byte_length: int
    raw_sha256: str
    residues: tuple[int, ...]
    candidate_views: dict[str, LensView]
    interpretation_selected: str | None
    envelope_digest: str


def _ones_complement_checksum16(header: bytes) -> int:
    """Compute 16-bit one's-complement sum over an even-length IPv4 header."""
    if len(header) % 2 != 0:
        header = header + b"\x00"
    acc = 0
    for idx in range(0, len(header), 2):
        word = (header[idx] << 8) | header[idx + 1]
        acc += word
        acc = (acc & 0xFFFF) + (acc >> 16)
    acc = (acc & 0xFFFF) + (acc >> 16)
    return acc & 0xFFFF


def build_ipv4_datagram(
    payload: bytes,
    *,
    src_ip: tuple[int, int, int, int] = (127, 0, 0, 1),
    dst_ip: tuple[int, int, int, int] = (127, 0, 0, 1),
    protocol: int = 17,
    ttl: int = 64,
    ident: int = 0x1234,
) -> bytes:
    """Construct a valid minimal 20-byte-header IPv4 datagram with exact RFC 1071 checksum."""
    total_len = 20 + len(payload)
    if total_len > 65535 or not (0 <= ttl <= 255) or not (0 <= protocol <= 255):
        raise DataGroundRefused("Invalid IPv4 header parameters.")
    hdr_no_csum = bytes([
        0x45, 0x00,
        (total_len >> 8) & 0xFF, total_len & 0xFF,
        (ident >> 8) & 0xFF, ident & 0xFF,
        0x40, 0x00,
        ttl, protocol,
        0x00, 0x00,
        *src_ip,
        *dst_ip,
    ])
    csum = (~_ones_complement_checksum16(hdr_no_csum)) & 0xFFFF
    return hdr_no_csum[:10] + bytes([(csum >> 8) & 0xFF, csum & 0xFF]) + hdr_no_csum[12:] + payload


def _parse_json_exact_rational(raw: bytes) -> tuple[Any, dict[str, Any]]:
    """Parse UTF-8 JSON into exact `Fraction` (`Q`) numbers, rejecting NaN/Inf/duplicates/surrogates/depth>32."""
    if raw.startswith(b"\xef\xbb\xbf"):
        raise DataGroundRefused("UTF-8 BOM rejected in JSON lens.")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise DataGroundRefused("Invalid UTF-8 in JSON lens.") from exc

    def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise DataGroundRefused(f"Duplicate JSON key {k!r} rejected.")
            out[k] = v
        return out

    def _parse_float(tok: str) -> Fraction:
        try:
            dec = Decimal(tok)
        except InvalidOperation as exc:
            raise DataGroundRefused(f"Invalid JSON decimal token {tok!r}.") from exc
        if not dec.is_finite():
            raise DataGroundRefused(f"Non-finite JSON decimal {tok!r} rejected.")
        return Fraction(dec)

    def _parse_int(tok: str) -> Fraction:
        if len(tok) > 4096:
            raise DataGroundRefused("Integer token exceeds 4096 digits.")
        return Fraction(int(tok, 10), 1)

    def _parse_const(tok: str) -> Any:
        raise DataGroundRefused(f"Forbidden non-finite JSON constant {tok!r}.")

    try:
        val = json.loads(
            text,
            object_pairs_hook=_pairs_hook,
            parse_float=_parse_float,
            parse_int=_parse_int,
            parse_constant=_parse_const,
        )
    except DataGroundRefused:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise DataGroundRefused(f"Malformed JSON: {exc}") from exc

    def _validate(v: Any, depth: int) -> Any:
        if depth > MAX_JSON_DEPTH:
            raise DataGroundRefused(f"JSON nesting depth > {MAX_JSON_DEPTH}.")
        if type(v) is str:
            try:
                v.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise DataGroundRefused("Lone UTF-16 surrogate in JSON string.") from exc
            return {"type": "str", "value": v}
        if isinstance(v, Fraction):
            return {"type": "q", "num": str(v.numerator), "den": str(v.denominator)}
        if type(v) is bool or v is None:
            return {"type": "lit", "value": v}
        if type(v) is list:
            return [_validate(x, depth + 1) for x in v]
        if type(v) is dict:
            out: dict[str, Any] = {}
            for k, item in v.items():
                try:
                    k.encode("utf-8", errors="strict")
                except UnicodeEncodeError as exc:
                    raise DataGroundRefused("Lone UTF-16 surrogate in JSON key.") from exc
                out[k] = _validate(item, depth + 1)
            return out
        raise DataGroundRefused(f"Unexpected JSON value type {type(v).__name__}.")

    summary = _validate(val, 0)
    return val, {"normalized_q_tree": summary}


def apply_lens(raw: bytes, lens: str) -> LensView:
    r"""Apply partial lens $D_L: \mathcal{B} \rightharpoonup M_L$, raising `DataGroundRefused` outside $\mathrm{dom}(D_L)$."""
    if type(raw) is not bytes:
        raise DataGroundRefused(f"DataGround requires exact bytes, got {type(raw).__name__}.")
    n = len(raw)
    if n > MAX_WINDOW:
        raise DataGroundRefused(f"Byte window {n} exceeds MAX_WINDOW ({MAX_WINDOW}).")
    if lens not in SUPPORTED_LENSES:
        raise DataGroundRefused(f"Unsupported lens {lens!r}.")

    if lens == "opaque":
        val = tuple(raw)
        inv = bytes(val)
        if inv != raw:
            raise DataGroundRefused("Opaque round-trip failure.")
        return LensView("opaque", True, True, val, {"length": n})

    if lens == "uint-be":
        if n == 0:
            raise DataGroundRefused("uint-be requires n >= 1 byte.")
        val_i = int.from_bytes(raw, "big", signed=False)
        inv = val_i.to_bytes(n, "big", signed=False)
        if inv != raw:
            raise DataGroundRefused("uint-be round-trip failure.")
        return LensView("uint-be", True, True, val_i, {"byte_width": n, "decimal": str(val_i)})

    if lens == "uint-le":
        if n == 0:
            raise DataGroundRefused("uint-le requires n >= 1 byte.")
        val_i = int.from_bytes(raw, "little", signed=False)
        inv = val_i.to_bytes(n, "little", signed=False)
        if inv != raw:
            raise DataGroundRefused("uint-le round-trip failure.")
        return LensView("uint-le", True, True, val_i, {"byte_width": n, "decimal": str(val_i)})

    if lens == "utf8":
        try:
            text = raw.decode("utf-8", errors="strict")
            inv = text.encode("utf-8", errors="strict")
        except UnicodeError as exc:
            raise DataGroundRefused("Invalid UTF-8 or lone UTF-16 surrogate.") from exc
        if inv != raw:
            raise DataGroundRefused("UTF-8 round-trip failure.")
        return LensView("utf8", True, True, text, {"codepoints": len(text)})

    if lens == "json":
        if n == 0:
            raise DataGroundRefused("Empty byte window is not valid JSON.")
        val_q, summary = _parse_json_exact_rational(raw)
        # JSON whitespace/formatting is many-to-one, so lens is partial non-invertible without canonical profile
        return LensView("json", False, False, val_q, summary)

    if lens == "ipv4-datagram":
        if n < 20:
            raise DataGroundRefused("IPv4 datagram requires at least 20 bytes.")
        version = raw[0] >> 4
        ihl_words = raw[0] & 0x0F
        ihl_bytes = ihl_words * 4
        if version != 4 or ihl_bytes < 20 or ihl_bytes > n:
            raise DataGroundRefused("Invalid IPv4 version or IHL.")
        total_length = (raw[2] << 8) | raw[3]
        if total_length != n:
            raise DataGroundRefused(f"IPv4 total_length ({total_length}) != window length ({n}).")
        if _ones_complement_checksum16(raw[:ihl_bytes]) != 0xFFFF:
            raise DataGroundRefused("IPv4 header one's-complement checksum failed (!= 0xFFFF).")
        src = ".".join(str(b) for b in raw[12:16])
        dst = ".".join(str(b) for b in raw[16:20])
        info = {
            "dst": dst,
            "ihl_bytes": ihl_bytes,
            "payload_bytes": n - ihl_bytes,
            "protocol": raw[9],
            "src": src,
            "ttl": raw[8],
        }
        return LensView("ipv4-datagram", False, False, info, info)

    raise DataGroundRefused(f"Unhandled lens {lens!r}.")


def admit_byte_window(
    raw: bytes,
    *,
    requested_lens: str | None = None,
    probe_lenses: Sequence[str] = SUPPORTED_LENSES,
) -> DataGroundEnvelope:
    """Admit `raw` into `DATA-GROUND-001`.

    - If `requested_lens` is given, strictly require `raw` to satisfy `requested_lens` (or raise `DataGroundRefused`),
      setting `interpretation_selected = requested_lens`.
    - Otherwise probe `probe_lenses`, collect all valid partial views, and leave `interpretation_selected = None`
      whenever `len(views) != 1` (preserving multi-view ambiguity without guessing).
    """
    if type(raw) is not bytes:
        raise DataGroundRefused(f"Expected bytes, got {type(raw).__name__}.")
    if len(raw) > MAX_WINDOW:
        raise DataGroundRefused(f"Byte window {len(raw)} exceeds MAX_WINDOW ({MAX_WINDOW}).")

    views: dict[str, LensView] = {}
    if requested_lens is not None:
        v = apply_lens(raw, requested_lens)
        views[requested_lens] = v
        selected: str | None = requested_lens
    else:
        for lens_name in probe_lenses:
            try:
                views[lens_name] = apply_lens(raw, lens_name)
            except DataGroundRefused:
                continue
        selected = next(iter(views)) if len(views) == 1 else None

    raw_dg = sha256_hex(raw)
    env_dg = domain_digest(
        "vl.data-ground.v1",
        {
            "byte_length": len(raw),
            "candidate_lenses": sorted(views.keys()),
            "interpretation_selected": selected,
            "raw_sha256": raw_dg,
            "view_summaries": {k: views[k].summary for k in sorted(views.keys())},
        },
    )
    return DataGroundEnvelope(
        byte_length=len(raw),
        raw_sha256=raw_dg,
        residues=tuple(raw),
        candidate_views=views,
        interpretation_selected=selected,
        envelope_digest=env_dg,
    )
