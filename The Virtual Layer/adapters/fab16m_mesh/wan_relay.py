r"""Stage 18 Pillar 3 — NAT-Proof Outbound-Only WAN Mesh Inversion Relay (`adapters.fab16m_mesh.wan_relay`).

Governing Equations:
1. **Symmetric-NAT Inversion Topology (Zero Inbound Ports):**
   Neither coordinator $C$ (behind strict NAT $N_C$) nor worker $W$ (behind strict NAT $N_W$)
   exposes any listening socket. Both dial **outbound-only** to a stateless rendezvous relay $\mathcal{R}$:
   $$C \xrightarrow[\text{outbound}]{\mathrm{publish}(E_{\text{task}})} \mathcal{R}
     \xleftarrow[\text{outbound}]{\mathrm{poll}(w)} W, \qquad
     W \xrightarrow[\text{outbound}]{\mathrm{submit}(E_{\text{res}})} \mathcal{R}
     \xleftarrow[\text{outbound}]{\mathrm{collect}()} C.$$

2. **Sub-MTU Signed `VL1:` Envelope Algebra (`RelayEnvelope`):**
   $$E = \texttt{VL1:}\operatorname{b64url}\!\left(\operatorname{zlib}_9\!\left(\operatorname{canon\_json}(P)\right)\right),
     \qquad |E| \le \mathrm{MTU}_{\text{safe}} = 1400\text{ B}$$
   carrying domain-separated SHA-256 `envelope_digest`, RFC 8032 Ed25519 signature (`S < L`),
   128-bit cryptographic replay `nonce`, strict integer `issued_at_unix` + `ttl_seconds`,
   and binary `VLKC` wire payload + SHA-256 binding.

3. **Zero-Trust Coordinator Verification Invariant:**
   For every collected result $E_{\text{res}}$ referencing published task $T = (s, \ell, w_{\text{in}}, \Delta t, d_{\text{task}})$,
   the coordinator independently computes $(w_{\text{exp}}, h_{\text{exp}}) = \mathrm{VLKC\_Step}(w_{\text{in}}, \Delta t)$
   and admits $E_{\text{res}}$ **if and only if**:
   $$\mathrm{VerifySig}(E_{\text{res}}) \land \mathrm{FreshTTL}(E_{\text{res}}) \land \mathrm{UniqueNonce}(E_{\text{res}})
     \land (w_{\text{sub}} = w_{\text{exp}}) \land (\mathrm{SHA256}(w_{\text{sub}}) = h_{\text{exp}}).$$
   Every tampered, forged, replayed, expired, or mismatched submission is **REFUSED** (`refused_tampered += 1`).
"""

from __future__ import annotations

import base64
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import hmac
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import ssl
import subprocess
import tempfile
import threading
import time
import urllib.parse
from typing import Any, Protocol, runtime_checkable
import zlib

from vl.accel import BRIDGE
from vl.authority import AuthorityRefusedError
from vl.canonical import (
    MAX_SAFE_INTEGER,
    Ed25519Keypair,
    canonical_bytes,
    domain_digest,
    ed25519_sign,
    ed25519_verify,
    parse_strict_json,
    sha256_hex,
)
from vl.capsule import CapsuleError, decode_vlkc_binary
from vl.net_guard import pinned_http_request

WAN_RELAY_ENVELOPE_SCHEMA: str = "vl.wan-relay-envelope.v1"
VL1_PREFIX: str = "VL1:"
DEFAULT_SUB_MTU_BYTES: int = 1400
DEFAULT_MAX_DECOMPRESSED_BYTES: int = 262_144
DEFAULT_TTL_SECONDS: int = 300
MAX_TTL_SECONDS: int = 86_400
DEFAULT_MAX_CLOCK_SKEW_SECONDS: int = 300
MESH_ADDRESS_SPACE_SIZE: int = 16_777_216
DEFAULT_GCPU_MAILBOX_FOLDER_ID: str = "1XP5BkvVKjnwEq0IBZXS2btZPLlAfdP4s"

_SAFE_ID_RE = re.compile(r"\A[A-Za-z0-9._:@/-]{1,128}\Z")
_SAFE_CHANNEL_RE = re.compile(r"\A[A-Za-z0-9._-]{1,64}\Z")
_SAFE_FILENAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_WORKSPACE_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{7,127}\Z")
_EMAIL_RE = re.compile(r"\A[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\Z")
_NONCE_RE = re.compile(r"\A[0-9a-f]{16,64}\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_HEX128_RE = re.compile(r"\A[0-9a-f]{128}\Z")

_DRIVE_ALLOWED_READONLY_SUBCMDS: frozenset[str] = frozenset({"ls", "download", "info"})
_DRIVE_ALLOWED_MUTATE_SUBCMDS: frozenset[str] = frozenset({"upload"})
_DRIVE_FORBIDDEN_SUBCMDS: frozenset[str] = frozenset(
    {"delete", "trash", "empty-trash", "share", "remove-permission", "clear"}
)

DriveCLIRunner = Callable[[str, Sequence[str], float, str | None], tuple[int, str, str]]


class WanRelayError(ValueError):
    """Raised on malformed WAN relay arguments, transport errors, or envelope framing violations."""


def _validate_safe_id(val: Any, label: str) -> str:
    if type(val) is not str or _SAFE_ID_RE.fullmatch(val) is None or ".." in val:
        raise WanRelayError(f"{label} must be 1..128 safe ASCII characters without '..'.")
    return val


def _validate_channel(val: Any) -> str:
    if type(val) is not str or _SAFE_CHANNEL_RE.fullmatch(val) is None or ".." in val:
        raise WanRelayError("channel must be 1..64 safe ASCII characters [A-Za-z0-9._-] without '..'.")
    return val


def _req_int(val: Any, label: str, *, lo: int, hi: int = MAX_SAFE_INTEGER) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise WanRelayError(f"{label} must be an integer in [{lo}, {hi}].")
    return val


def _validate_drive_id(val: Any, label: str = "folder_id") -> str:
    if type(val) is not str or _WORKSPACE_ID_RE.fullmatch(val) is None:
        raise AuthorityRefusedError(f"Invalid Google Drive {label}: {val!r}.")
    return val


def _validate_account(account: str | None) -> str | None:
    if account is None:
        return None
    if type(account) is not str or _EMAIL_RE.fullmatch(account) is None:
        raise AuthorityRefusedError(f"Invalid AGY_ACCOUNT email: {account!r}.")
    return account


def _sanitize_file_component(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    if not cleaned:
        cleaned = "slice"
    return cleaned[:48]


def _validate_safe_filename(name: str) -> str:
    if type(name) is not str or _SAFE_FILENAME_RE.fullmatch(name) is None or ".." in name:
        raise AuthorityRefusedError(f"Invalid Drive filename: {name!r}.")
    return name


# ============================================================================
# 1. Replay Nonce Guard & Sub-MTU Ed25519 Signed `VL1:` Relay Envelope
# ============================================================================


class ReplayNonceGuard:
    """Thread-safe bounded replay-nonce cache with automatic TTL expiry pruning."""

    def __init__(self, *, max_entries: int = 16_384) -> None:
        self._max_entries = _req_int(max_entries, "max_entries", lo=16, hi=1_000_000)
        self._lock = threading.RLock()
        self._seen: dict[tuple[str, str], int] = {}

    def check_and_record(
        self,
        sender_id: str,
        nonce: str,
        *,
        expires_at_unix: int,
        now_unix: int | None = None,
    ) -> None:
        now = int(time.time()) if now_unix is None else int(now_unix)
        key = (sender_id, nonce)
        with self._lock:
            if len(self._seen) >= self._max_entries:
                expired = [k for k, exp in self._seen.items() if exp < now]
                for k in expired:
                    self._seen.pop(k, None)
                if len(self._seen) >= self._max_entries:
                    # Evict oldest expiry entries deterministically if still full
                    for k, _ in sorted(self._seen.items(), key=lambda kv: kv[1])[: max(1, len(self._seen) // 8)]:
                        self._seen.pop(k, None)
            if key in self._seen:
                raise AuthorityRefusedError(
                    f"ERELAY_REPLAY_NONCE: duplicate nonce {nonce!r} from sender {sender_id!r}."
                )
            self._seen[key] = int(expires_at_unix)

    def seen_count(self) -> int:
        with self._lock:
            return len(self._seen)


@dataclass(frozen=True)
class RelayEnvelope:
    """Sub-MTU `VL1:` Ed25519-signed WAN relay task or result envelope."""

    schema: str
    kind: str  # "task" | "result"
    slice_id: str
    locus_id: int
    delta_steps: int
    sender_id: str
    nonce: str
    issued_at_unix: int
    ttl_seconds: int
    vlkc_wire_b64: str
    vlkc_wire_sha256: str
    task_envelope_digest: str | None
    envelope_digest: str
    pubkey_hex: str
    sig_hex: str

    def core_dict(self) -> dict[str, Any]:
        return {
            "delta_steps": self.delta_steps,
            "issued_at_unix": self.issued_at_unix,
            "kind": self.kind,
            "locus_id": self.locus_id,
            "nonce": self.nonce,
            "schema": self.schema,
            "sender_id": self.sender_id,
            "slice_id": self.slice_id,
            "task_envelope_digest": self.task_envelope_digest,
            "ttl_seconds": self.ttl_seconds,
            "vlkc_wire_b64": self.vlkc_wire_b64,
            "vlkc_wire_sha256": self.vlkc_wire_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.core_dict(),
            "envelope_digest": self.envelope_digest,
            "pubkey_hex": self.pubkey_hex,
            "sig_hex": self.sig_hex,
        }

    def vlkc_wire_bytes(self) -> bytes:
        return base64.b64decode(self.vlkc_wire_b64.encode("ascii"), validate=True)

    @property
    def expires_at_unix(self) -> int:
        return self.issued_at_unix + self.ttl_seconds

    @classmethod
    def create(
        cls,
        *,
        kind: str,
        slice_id: str,
        locus_id: int,
        delta_steps: int,
        sender_id: str,
        keypair: Ed25519Keypair,
        vlkc_wire_bytes: bytes,
        task_envelope_digest: str | None = None,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        nonce: str | None = None,
        issued_at_unix: int | None = None,
        validate_vlkc: bool = True,
    ) -> "RelayEnvelope":
        if kind not in ("task", "result"):
            raise WanRelayError(f"RelayEnvelope kind must be 'task' or 'result', got {kind!r}.")
        sid = _validate_safe_id(slice_id, "slice_id")
        snd = _validate_safe_id(sender_id, "sender_id")
        loc = _req_int(locus_id, "locus_id", lo=0, hi=MESH_ADDRESS_SPACE_SIZE - 1)
        steps = _req_int(delta_steps, "delta_steps", lo=1, hi=MAX_SAFE_INTEGER)
        ttl = _req_int(ttl_seconds, "ttl_seconds", lo=1, hi=MAX_TTL_SECONDS)
        issued = int(time.time()) if issued_at_unix is None else _req_int(issued_at_unix, "issued_at_unix", lo=0)
        if not isinstance(vlkc_wire_bytes, (bytes, bytearray)) or not vlkc_wire_bytes:
            raise WanRelayError("vlkc_wire_bytes must be non-empty bytes.")
        wire = bytes(vlkc_wire_bytes)
        if validate_vlkc:
            decode_vlkc_binary(wire)
        wire_b64 = base64.b64encode(wire).decode("ascii")
        wire_sha = sha256_hex(wire)

        if kind == "task":
            if task_envelope_digest is not None:
                raise WanRelayError("task_envelope_digest must be None for kind='task'.")
            task_dg: str | None = None
        else:
            if type(task_envelope_digest) is not str or _HEX64_RE.fullmatch(task_envelope_digest) is None:
                raise WanRelayError("kind='result' requires 64-char hex task_envelope_digest.")
            task_dg = task_envelope_digest

        nonce_val = secrets.token_hex(16) if nonce is None else nonce
        if type(nonce_val) is not str or _NONCE_RE.fullmatch(nonce_val) is None:
            raise WanRelayError("nonce must be 16..64 lowercase hex characters.")

        core = {
            "delta_steps": steps,
            "issued_at_unix": issued,
            "kind": kind,
            "locus_id": loc,
            "nonce": nonce_val,
            "schema": WAN_RELAY_ENVELOPE_SCHEMA,
            "sender_id": snd,
            "slice_id": sid,
            "task_envelope_digest": task_dg,
            "ttl_seconds": ttl,
            "vlkc_wire_b64": wire_b64,
            "vlkc_wire_sha256": wire_sha,
        }
        env_digest = domain_digest(WAN_RELAY_ENVELOPE_SCHEMA, core)
        sig_hex = ed25519_sign(keypair.seed_hex, env_digest.encode("ascii"))
        return cls(
            schema=WAN_RELAY_ENVELOPE_SCHEMA,
            kind=kind,
            slice_id=sid,
            locus_id=loc,
            delta_steps=steps,
            sender_id=snd,
            nonce=nonce_val,
            issued_at_unix=issued,
            ttl_seconds=ttl,
            vlkc_wire_b64=wire_b64,
            vlkc_wire_sha256=wire_sha,
            task_envelope_digest=task_dg,
            envelope_digest=env_digest,
            pubkey_hex=keypair.public_key_hex,
            sig_hex=sig_hex,
        )

    def encode_token(
        self,
        *,
        max_token_bytes: int = DEFAULT_SUB_MTU_BYTES,
        enforce_sub_mtu: bool = True,
    ) -> str:
        """Encode signed envelope into a compact `VL1:` sub-MTU ASCII transport token."""
        raw = canonical_bytes(self.to_dict())
        comp = zlib.compress(raw, level=9)
        token = VL1_PREFIX + base64.urlsafe_b64encode(comp).decode("ascii").rstrip("=")
        if enforce_sub_mtu and len(token.encode("ascii")) > int(max_token_bytes):
            raise WanRelayError(
                f"ERELAY_EXCEEDS_MTU: encoded VL1 token ({len(token)} B) exceeds sub-MTU budget ({max_token_bytes} B)."
            )
        return token

    @classmethod
    def from_dict_verified(
        cls,
        obj: Mapping[str, Any],
        *,
        expected_kind: str | None = None,
        trusted_pubkeys: Mapping[str, str] | None = None,
        now_unix: int | None = None,
        max_clock_skew_s: int = DEFAULT_MAX_CLOCK_SKEW_SECONDS,
        nonce_guard: ReplayNonceGuard | None = None,
        validate_vlkc: bool = True,
    ) -> "RelayEnvelope":
        """Fail-closed validate schema, canonical digest, Ed25519 signature, TTL, replay nonce, and VLKC framing."""
        if not isinstance(obj, Mapping):
            raise AuthorityRefusedError("ERELAY_BAD_OBJECT: envelope must be a JSON object.")
        expected_keys = {
            "delta_steps",
            "envelope_digest",
            "issued_at_unix",
            "kind",
            "locus_id",
            "nonce",
            "pubkey_hex",
            "schema",
            "sender_id",
            "sig_hex",
            "slice_id",
            "task_envelope_digest",
            "ttl_seconds",
            "vlkc_wire_b64",
            "vlkc_wire_sha256",
        }
        if set(obj.keys()) != expected_keys:
            raise AuthorityRefusedError("ERELAY_BAD_KEYS: envelope missing or unexpected top-level keys.")
        if obj["schema"] != WAN_RELAY_ENVELOPE_SCHEMA:
            raise AuthorityRefusedError(f"ERELAY_BAD_SCHEMA: {obj['schema']!r}.")

        kind = obj["kind"]
        if kind not in ("task", "result"):
            raise AuthorityRefusedError(f"ERELAY_BAD_KIND: {kind!r}.")
        if expected_kind is not None and kind != expected_kind:
            raise AuthorityRefusedError(f"ERELAY_UNEXPECTED_KIND: expected {expected_kind!r}, got {kind!r}.")

        try:
            slice_id = _validate_safe_id(obj["slice_id"], "slice_id")
            sender_id = _validate_safe_id(obj["sender_id"], "sender_id")
            locus_id = _req_int(obj["locus_id"], "locus_id", lo=0, hi=MESH_ADDRESS_SPACE_SIZE - 1)
            delta_steps = _req_int(obj["delta_steps"], "delta_steps", lo=1, hi=MAX_SAFE_INTEGER)
            issued_at = _req_int(obj["issued_at_unix"], "issued_at_unix", lo=0)
            ttl = _req_int(obj["ttl_seconds"], "ttl_seconds", lo=1, hi=MAX_TTL_SECONDS)
        except WanRelayError as exc:
            raise AuthorityRefusedError(f"ERELAY_BAD_FIELD: {exc}") from exc

        nonce = obj["nonce"]
        if type(nonce) is not str or _NONCE_RE.fullmatch(nonce) is None:
            raise AuthorityRefusedError("ERELAY_BAD_NONCE: nonce must be 16..64 lowercase hex chars.")

        task_dg = obj["task_envelope_digest"]
        if kind == "task":
            if task_dg is not None:
                raise AuthorityRefusedError("ERELAY_BAD_TASK_DIGEST: task envelope must have task_envelope_digest=null.")
        else:
            if type(task_dg) is not str or _HEX64_RE.fullmatch(task_dg) is None:
                raise AuthorityRefusedError("ERELAY_BAD_TASK_DIGEST: result envelope requires 64-hex task_envelope_digest.")

        wire_b64 = obj["vlkc_wire_b64"]
        wire_sha = obj["vlkc_wire_sha256"]
        if type(wire_b64) is not str or not wire_b64:
            raise AuthorityRefusedError("ERELAY_BAD_WIRE_B64: vlkc_wire_b64 must be non-empty string.")
        if type(wire_sha) is not str or _HEX64_RE.fullmatch(wire_sha) is None:
            raise AuthorityRefusedError("ERELAY_BAD_WIRE_SHA256: vlkc_wire_sha256 must be 64-hex.")
        try:
            raw_wire = base64.b64decode(wire_b64.encode("ascii"), validate=True)
        except Exception as exc:
            raise AuthorityRefusedError(f"ERELAY_BAD_WIRE_B64: {exc}") from exc
        if not hmac.compare_digest(sha256_hex(raw_wire), wire_sha):
            raise AuthorityRefusedError("ERELAY_WIRE_DIGEST_MISMATCH: vlkc_wire_b64 does not match vlkc_wire_sha256.")
        if validate_vlkc:
            try:
                decode_vlkc_binary(raw_wire)
            except (CapsuleError, ValueError) as exc:
                raise AuthorityRefusedError(f"ERELAY_INVALID_VLKC: {exc}") from exc

        env_dg = obj["envelope_digest"]
        pubkey_hex = obj["pubkey_hex"]
        sig_hex = obj["sig_hex"]
        if type(env_dg) is not str or _HEX64_RE.fullmatch(env_dg) is None:
            raise AuthorityRefusedError("ERELAY_BAD_ENVELOPE_DIGEST.")
        if type(pubkey_hex) is not str or _HEX64_RE.fullmatch(pubkey_hex) is None:
            raise AuthorityRefusedError("ERELAY_BAD_PUBKEY_HEX.")
        if type(sig_hex) is not str or _HEX128_RE.fullmatch(sig_hex) is None:
            raise AuthorityRefusedError("ERELAY_BAD_SIG_HEX.")

        core = {
            "delta_steps": delta_steps,
            "issued_at_unix": issued_at,
            "kind": kind,
            "locus_id": locus_id,
            "nonce": nonce,
            "schema": WAN_RELAY_ENVELOPE_SCHEMA,
            "sender_id": sender_id,
            "slice_id": slice_id,
            "task_envelope_digest": task_dg,
            "ttl_seconds": ttl,
            "vlkc_wire_b64": wire_b64,
            "vlkc_wire_sha256": wire_sha,
        }
        recomputed_dg = domain_digest(WAN_RELAY_ENVELOPE_SCHEMA, core)
        if not hmac.compare_digest(recomputed_dg, env_dg):
            raise AuthorityRefusedError("ERELAY_ENVELOPE_DIGEST_MISMATCH.")

        if trusted_pubkeys is not None:
            expected_pk = trusted_pubkeys.get(sender_id)
            if not expected_pk or not hmac.compare_digest(expected_pk.lower(), pubkey_hex):
                raise AuthorityRefusedError(f"ERELAY_UNTRUSTED_SENDER: {sender_id!r}.")

        if not ed25519_verify(pubkey_hex, recomputed_dg.encode("ascii"), sig_hex):
            raise AuthorityRefusedError(f"ERELAY_BAD_ED25519_SIGNATURE: sender={sender_id!r}.")

        # TTL and clock-skew freshness enforcement
        now = int(time.time()) if now_unix is None else int(now_unix)
        if now > issued_at + ttl:
            raise AuthorityRefusedError(
                f"ERELAY_EXPIRED: envelope expired at {issued_at + ttl} (now={now})."
            )
        if issued_at > now + int(max_clock_skew_s):
            raise AuthorityRefusedError(
                f"ERELAY_FUTURE_TIMESTAMP: issued_at={issued_at} exceeds now+skew={now + int(max_clock_skew_s)}."
            )

        if nonce_guard is not None:
            nonce_guard.check_and_record(
                sender_id,
                nonce,
                expires_at_unix=issued_at + ttl,
                now_unix=now,
            )

        return cls(
            schema=WAN_RELAY_ENVELOPE_SCHEMA,
            kind=kind,
            slice_id=slice_id,
            locus_id=locus_id,
            delta_steps=delta_steps,
            sender_id=sender_id,
            nonce=nonce,
            issued_at_unix=issued_at,
            ttl_seconds=ttl,
            vlkc_wire_b64=wire_b64,
            vlkc_wire_sha256=wire_sha,
            task_envelope_digest=task_dg,
            envelope_digest=recomputed_dg,
            pubkey_hex=pubkey_hex,
            sig_hex=sig_hex,
        )

    @classmethod
    def decode_token(
        cls,
        token: str,
        *,
        expected_kind: str | None = None,
        trusted_pubkeys: Mapping[str, str] | None = None,
        max_token_bytes: int = DEFAULT_SUB_MTU_BYTES,
        enforce_sub_mtu: bool = True,
        max_decompressed_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES,
        now_unix: int | None = None,
        max_clock_skew_s: int = DEFAULT_MAX_CLOCK_SKEW_SECONDS,
        nonce_guard: ReplayNonceGuard | None = None,
        validate_vlkc: bool = True,
    ) -> "RelayEnvelope":
        """Fail-closed decode & verify a `VL1:` compressed envelope token (zip-bomb & MTU protected)."""
        if type(token) is not str:
            raise AuthorityRefusedError("ERELAY_BAD_TOKEN: token must be a string.")
        s = token.strip()
        if not s.startswith(VL1_PREFIX):
            raise AuthorityRefusedError("ERELAY_BAD_PREFIX: expected 'VL1:' prefix.")
        if enforce_sub_mtu and len(s.encode("ascii", errors="replace")) > int(max_token_bytes):
            raise AuthorityRefusedError(
                f"ERELAY_EXCEEDS_MTU: token length {len(s)} exceeds limit {max_token_bytes}."
            )
        payload = s[len(VL1_PREFIX) :]
        if not payload:
            raise AuthorityRefusedError("ERELAY_EMPTY_PAYLOAD.")
        pad = "=" * ((4 - (len(payload) % 4)) % 4)
        try:
            comp = base64.urlsafe_b64decode((payload + pad).encode("ascii"))
        except Exception as exc:
            raise AuthorityRefusedError(f"ERELAY_BAD_BASE64: {exc}") from exc

        dobj = zlib.decompressobj()
        try:
            raw = dobj.decompress(comp, max_decompressed_bytes + 1)
            if len(raw) > max_decompressed_bytes or dobj.unconsumed_tail:
                raise AuthorityRefusedError("ERELAY_ZIP_BOMB: decompressed envelope exceeds byte ceiling.")
            tail = dobj.flush(max_decompressed_bytes + 1 - len(raw))
            raw += tail
            if len(raw) > max_decompressed_bytes or not dobj.eof:
                raise AuthorityRefusedError("ERELAY_ZIP_BOMB: truncated or oversized zlib stream.")
        except AuthorityRefusedError:
            raise
        except zlib.error as exc:
            raise AuthorityRefusedError(f"ERELAY_BAD_ZLIB: {exc}") from exc

        try:
            doc = parse_strict_json(raw)
        except Exception as exc:
            raise AuthorityRefusedError(f"ERELAY_BAD_JSON: {exc}") from exc
        if not isinstance(doc, Mapping):
            raise AuthorityRefusedError("ERELAY_BAD_JSON: decoded root must be an object.")

        return cls.from_dict_verified(
            doc,
            expected_kind=expected_kind,
            trusted_pubkeys=trusted_pubkeys,
            now_unix=now_unix,
            max_clock_skew_s=max_clock_skew_s,
            nonce_guard=nonce_guard,
            validate_vlkc=validate_vlkc,
        )


# ============================================================================
# 2. Stateless Outbound-Only Inversion Relay Protocol & 3 Transports
# ============================================================================


@runtime_checkable
class InversionRelayTransport(Protocol):
    """Outbound-only rendezvous mailbox interface shared by InMemory, HTTP, and Drive relays."""

    def publish(self, token: str, *, channel: str = "default", now_unix: int | None = None) -> dict[str, Any]: ...

    def poll(
        self,
        worker_id: str,
        *,
        channel: str = "default",
        max_items: int = 1,
        now_unix: int | None = None,
    ) -> dict[str, Any]: ...

    def submit(self, token: str, *, channel: str = "default", now_unix: int | None = None) -> dict[str, Any]: ...

    def collect(
        self,
        *,
        channel: str = "default",
        slice_id: str | None = None,
        max_items: int = 32,
        now_unix: int | None = None,
    ) -> dict[str, Any]: ...

    def status(self, *, channel: str | None = None) -> dict[str, Any]: ...


class InMemoryInversionRelay:
    """Thread-safe stateless in-memory Inversion Relay (used for deterministic tests & `VLDaemon /v1/relay/*`)."""

    def __init__(
        self,
        *,
        max_token_bytes: int = DEFAULT_SUB_MTU_BYTES,
        enforce_sub_mtu: bool = True,
        verify_envelopes: bool = True,
        max_queue_per_channel: int = 4096,
    ) -> None:
        self._max_token_bytes = _req_int(max_token_bytes, "max_token_bytes", lo=256, hi=65_536)
        self._enforce_sub_mtu = bool(enforce_sub_mtu)
        self._verify_envelopes = bool(verify_envelopes)
        self._max_queue = _req_int(max_queue_per_channel, "max_queue_per_channel", lo=1, hi=100_000)
        self._lock = threading.RLock()
        self._nonce_guard = ReplayNonceGuard()
        self._tasks: dict[str, deque[dict[str, Any]]] = {}
        self._results: dict[str, deque[dict[str, Any]]] = {}
        self._published_total: int = 0
        self._polled_total: int = 0
        self._submitted_total: int = 0
        self._collected_total: int = 0
        self._rejected_total: int = 0

    def _validate_incoming(
        self,
        token: str,
        *,
        expected_kind: str,
        now_unix: int | None,
    ) -> RelayEnvelope | None:
        if type(token) is not str or not token.strip().startswith(VL1_PREFIX):
            with self._lock:
                self._rejected_total += 1
            raise AuthorityRefusedError("ERELAY_BAD_TOKEN: expected 'VL1:' envelope token.")
        if not self._verify_envelopes:
            return None
        try:
            return RelayEnvelope.decode_token(
                token,
                expected_kind=expected_kind,
                max_token_bytes=self._max_token_bytes,
                enforce_sub_mtu=self._enforce_sub_mtu,
                now_unix=now_unix,
                nonce_guard=self._nonce_guard,
                validate_vlkc=False,  # Relay stays compute-agnostic; coordinator runs full VLKC verification
            )
        except AuthorityRefusedError:
            with self._lock:
                self._rejected_total += 1
            raise

    def publish(self, token: str, *, channel: str = "default", now_unix: int | None = None) -> dict[str, Any]:
        ch = _validate_channel(channel)
        env = self._validate_incoming(token, expected_kind="task", now_unix=now_unix)
        now = int(time.time()) if now_unix is None else int(now_unix)
        item = {
            "channel": ch,
            "envelope_digest": env.envelope_digest if env else sha256_hex(token.encode("ascii")),
            "expires_at_unix": env.expires_at_unix if env else now + DEFAULT_TTL_SECONDS,
            "locus_id": env.locus_id if env else 0,
            "slice_id": env.slice_id if env else "opaque",
            "token": token.strip(),
        }
        with self._lock:
            q = self._tasks.setdefault(ch, deque())
            if len(q) >= self._max_queue:
                self._rejected_total += 1
                raise WanRelayError(f"Relay task queue for channel {ch!r} is full ({self._max_queue}).")
            q.append(item)
            self._published_total += 1
            return {
                "channel": ch,
                "envelope_digest": item["envelope_digest"],
                "pending_tasks": len(q),
                "published": True,
                "slice_id": item["slice_id"],
                "token_bytes": len(item["token"]),
            }

    def poll(
        self,
        worker_id: str,
        *,
        channel: str = "default",
        max_items: int = 1,
        now_unix: int | None = None,
    ) -> dict[str, Any]:
        wid = _validate_safe_id(worker_id, "worker_id")
        ch = _validate_channel(channel)
        limit = _req_int(max_items, "max_items", lo=1, hi=64)
        now = int(time.time()) if now_unix is None else int(now_unix)
        popped: list[dict[str, Any]] = []
        with self._lock:
            q = self._tasks.setdefault(ch, deque())
            while q and len(popped) < limit:
                item = q.popleft()
                if now > int(item["expires_at_unix"]):
                    continue
                popped.append(
                    {
                        "envelope_digest": item["envelope_digest"],
                        "slice_id": item["slice_id"],
                        "token": item["token"],
                    }
                )
            self._polled_total += len(popped)
            return {
                "channel": ch,
                "items": popped,
                "remaining_tasks": len(q),
                "worker_id": wid,
            }

    def submit(self, token: str, *, channel: str = "default", now_unix: int | None = None) -> dict[str, Any]:
        ch = _validate_channel(channel)
        env = self._validate_incoming(token, expected_kind="result", now_unix=now_unix)
        now = int(time.time()) if now_unix is None else int(now_unix)
        item = {
            "channel": ch,
            "envelope_digest": env.envelope_digest if env else sha256_hex(token.encode("ascii")),
            "expires_at_unix": env.expires_at_unix if env else now + DEFAULT_TTL_SECONDS,
            "slice_id": env.slice_id if env else "opaque",
            "token": token.strip(),
        }
        with self._lock:
            q = self._results.setdefault(ch, deque())
            if len(q) >= self._max_queue:
                self._rejected_total += 1
                raise WanRelayError(f"Relay result queue for channel {ch!r} is full ({self._max_queue}).")
            q.append(item)
            self._submitted_total += 1
            return {
                "channel": ch,
                "envelope_digest": item["envelope_digest"],
                "pending_results": len(q),
                "slice_id": item["slice_id"],
                "submitted": True,
                "token_bytes": len(item["token"]),
            }

    def collect(
        self,
        *,
        channel: str = "default",
        slice_id: str | None = None,
        max_items: int = 32,
        now_unix: int | None = None,
    ) -> dict[str, Any]:
        ch = _validate_channel(channel)
        if slice_id is not None:
            _validate_safe_id(slice_id, "slice_id")
        limit = _req_int(max_items, "max_items", lo=1, hi=256)
        now = int(time.time()) if now_unix is None else int(now_unix)
        collected: list[dict[str, Any]] = []
        with self._lock:
            q = self._results.setdefault(ch, deque())
            kept: deque[dict[str, Any]] = deque()
            while q:
                item = q.popleft()
                if now > int(item["expires_at_unix"]):
                    continue
                if len(collected) < limit and (slice_id is None or item["slice_id"] == slice_id):
                    collected.append(
                        {
                            "envelope_digest": item["envelope_digest"],
                            "slice_id": item["slice_id"],
                            "token": item["token"],
                        }
                    )
                else:
                    kept.append(item)
            self._results[ch] = kept
            self._collected_total += len(collected)
            return {
                "channel": ch,
                "items": collected,
                "remaining_results": len(kept),
            }

    def inject_raw_result(self, token: str, *, channel: str = "default", slice_id: str = "forged") -> None:
        """Adversarial test helper simulating a compromised relay injecting a raw/tampered result token."""
        ch = _validate_channel(channel)
        with self._lock:
            self._results.setdefault(ch, deque()).append(
                {
                    "channel": ch,
                    "envelope_digest": sha256_hex(token.encode("utf-8")),
                    "expires_at_unix": int(time.time()) + 3600,
                    "slice_id": slice_id,
                    "token": token,
                }
            )

    def status(self, *, channel: str | None = None) -> dict[str, Any]:
        with self._lock:
            channels = sorted(set(self._tasks.keys()) | set(self._results.keys()))
            if channel is not None:
                ch = _validate_channel(channel)
                return {
                    "channel": ch,
                    "collected_total": self._collected_total,
                    "pending_results": len(self._results.get(ch, ())),
                    "pending_tasks": len(self._tasks.get(ch, ())),
                    "polled_total": self._polled_total,
                    "published_total": self._published_total,
                    "rejected_total": self._rejected_total,
                    "submitted_total": self._submitted_total,
                }
            return {
                "channels": channels,
                "collected_total": self._collected_total,
                "pending_results": sum(len(q) for q in self._results.values()),
                "pending_tasks": sum(len(q) for q in self._tasks.values()),
                "polled_total": self._polled_total,
                "published_total": self._published_total,
                "rejected_total": self._rejected_total,
                "seen_nonces": self._nonce_guard.seen_count(),
                "submitted_total": self._submitted_total,
            }


class HttpInversionRelay:
    """Outbound-only HTTPS/Bearer Inversion Relay client over IP-pinned `vl.net_guard`."""

    def __init__(
        self,
        base_url: str,
        *,
        auth_token: str | None = None,
        allowed_hosts: Sequence[str] | None = None,
        timeout_seconds: float = 30.0,
        ca_file: str | Path | None = None,
        ssl_context: ssl.SSLContext | None = None,
        client_certfile: str | Path | None = None,
        client_keyfile: str | Path | None = None,
        allow_private_dns_ips: bool = False,
    ) -> None:
        if type(base_url) is not str or not base_url.strip():
            raise WanRelayError("HttpInversionRelay requires a non-empty base_url.")
        self.base_url = base_url.strip().rstrip("/")
        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.scheme not in ("http", "https"):
            raise AuthorityRefusedError(f"Unsupported relay URL scheme {parsed.scheme!r}.")
        host = (parsed.hostname or "").strip().lower().strip("[]")
        if not host:
            raise WanRelayError(f"Invalid relay base_url: {base_url!r}.")
        self._allowed_hosts: tuple[str, ...] = (
            tuple(h.strip().lower() for h in allowed_hosts) if allowed_hosts is not None else (host,)
        )
        self.auth_token = auth_token
        self.timeout_seconds = float(timeout_seconds)
        self.ca_file = ca_file
        self.ssl_context = ssl_context
        self.client_certfile = client_certfile
        self.client_keyfile = client_keyfile
        self.allow_private_dns_ips = bool(allow_private_dns_ips)

    def _req(self, method: str, path: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body, sort_keys=True, allow_nan=False).encode("utf-8")
        headers: dict[str, str] = {"Accept": "application/json", "User-Agent": "VLWanRelay/1.0"}
        if self.auth_token is not None:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        if data is not None:
            headers["Content-Type"] = "application/json"
        try:
            resp = pinned_http_request(
                f"{self.base_url}{path}",
                method=method,
                headers=headers,
                body=data,
                allowed_hosts=self._allowed_hosts,
                timeout_seconds=self.timeout_seconds,
                refuse_redirects=True,
                ca_file=self.ca_file,
                ssl_context=self.ssl_context,
                client_certfile=self.client_certfile,
                client_keyfile=self.client_keyfile,
                allow_private_dns_ips=self.allow_private_dns_ips,
            )
        except AuthorityRefusedError:
            raise
        except ssl.SSLError as exc:
            raise AuthorityRefusedError(f"Relay TLS verification failed: {exc}") from exc
        except (http.client.HTTPException, OSError) as exc:
            raise WanRelayError(f"Relay HTTP transport error on {path}: {exc}") from exc

        raw_txt = resp.body.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw_txt) if raw_txt else {}
        except json.JSONDecodeError:
            parsed = {"error": raw_txt}
        if 200 <= resp.status < 300:
            if not isinstance(parsed, dict):
                raise WanRelayError(f"Unexpected non-object relay response on {path}.")
            return parsed
        err_msg = str(parsed.get("error", raw_txt)) if isinstance(parsed, dict) else raw_txt
        if resp.status in (401, 403):
            raise AuthorityRefusedError(f"HTTP {resp.status}: {err_msg}")
        raise WanRelayError(f"HTTP {resp.status}: {err_msg}")

    def publish(self, token: str, *, channel: str = "default", now_unix: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"channel": _validate_channel(channel), "token": token}
        if now_unix is not None:
            payload["now_unix"] = int(now_unix)
        return self._req("POST", "/v1/relay/publish", payload)

    def poll(
        self,
        worker_id: str,
        *,
        channel: str = "default",
        max_items: int = 1,
        now_unix: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "channel": _validate_channel(channel),
            "max_items": _req_int(max_items, "max_items", lo=1, hi=64),
            "worker_id": _validate_safe_id(worker_id, "worker_id"),
        }
        if now_unix is not None:
            payload["now_unix"] = int(now_unix)
        return self._req("POST", "/v1/relay/poll", payload)

    def submit(self, token: str, *, channel: str = "default", now_unix: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"channel": _validate_channel(channel), "token": token}
        if now_unix is not None:
            payload["now_unix"] = int(now_unix)
        return self._req("POST", "/v1/relay/submit", payload)

    def collect(
        self,
        *,
        channel: str = "default",
        slice_id: str | None = None,
        max_items: int = 32,
        now_unix: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "channel": _validate_channel(channel),
            "max_items": _req_int(max_items, "max_items", lo=1, hi=256),
        }
        if slice_id is not None:
            payload["slice_id"] = _validate_safe_id(slice_id, "slice_id")
        if now_unix is not None:
            payload["now_unix"] = int(now_unix)
        return self._req("POST", "/v1/relay/collect", payload)

    def status(self, *, channel: str | None = None) -> dict[str, Any]:
        if channel is not None:
            q = urllib.parse.urlencode({"channel": _validate_channel(channel)})
            return self._req("GET", f"/v1/relay/status?{q}")
        return self._req("GET", "/v1/relay/status")


def _default_gdrive_runner(
    cli_name: str,
    args: Sequence[str],
    timeout_seconds: float,
    account: str | None,
) -> tuple[int, str, str]:
    """Invoke `gdrive` CLI strictly with `shell=False`."""
    if cli_name != "gdrive":
        raise AuthorityRefusedError(f"Refused CLI executable {cli_name!r}; only 'gdrive' is permitted.")
    exe = shutil.which("gdrive")
    if not exe:
        return (127, "", "CLI 'gdrive' not found on PATH.")
    env = dict(os.environ)
    if account is not None:
        _validate_account(account)
        env["AGY_ACCOUNT"] = account
    proc = subprocess.run(
        [exe, *[str(a) for a in args]],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=float(timeout_seconds),
        shell=False,
        env=env,
    )
    return (proc.returncode, proc.stdout or "", proc.stderr or "")


def _guarded_gdrive_call(
    args: Sequence[str],
    *,
    allow_mutate: bool,
    timeout_seconds: float,
    account: str | None,
    cli_runner: DriveCLIRunner | None,
) -> tuple[int, str, str]:
    arg_list = [str(a) for a in args]
    if len(arg_list) < 2:
        raise AuthorityRefusedError(f"Refused malformed gdrive command: {arg_list!r}.")
    ns, sub = arg_list[0], arg_list[1]
    if sub in _DRIVE_FORBIDDEN_SUBCMDS:
        raise AuthorityRefusedError(f"Refused destructive gdrive subcommand: {sub!r}.")
    if ns == "readonly":
        if sub not in _DRIVE_ALLOWED_READONLY_SUBCMDS:
            raise AuthorityRefusedError(f"Refused non-allowlisted gdrive readonly subcommand: {sub!r}.")
    elif ns == "mutate":
        if not allow_mutate or sub not in _DRIVE_ALLOWED_MUTATE_SUBCMDS:
            raise AuthorityRefusedError(f"Refused non-allowlisted gdrive mutate subcommand: {sub!r}.")
    else:
        raise AuthorityRefusedError(f"Refused non-namespaced gdrive invocation: {arg_list!r}.")
    _validate_account(account)
    runner = cli_runner if cli_runner is not None else _default_gdrive_runner
    return runner("gdrive", arg_list, float(timeout_seconds), account)


class DriveInversionRelay:
    """Outbound-only Google Drive `/G-CPU/00_mailboxes/` `shell=False` `gdrive` Inversion Relay.

    Non-destructive mailbox protocol:
    - Coordinator uploads `vl_relay_task_<ch>_<slice>_<hash8>.vl1` via `gdrive mutate upload`.
    - Workers poll `gdrive readonly ls` + `gdrive readonly download` (zero inbound ports).
    - Workers upload `vl_relay_result_<ch>_<slice>_<hash8>.vl1` via `gdrive mutate upload`.
    - Coordinator collects via `gdrive readonly ls` + `gdrive readonly download`.
    """

    def __init__(
        self,
        folder_id: str = DEFAULT_GCPU_MAILBOX_FOLDER_ID,
        *,
        max_items: int = 50,
        max_file_bytes: int = 16_384,
        max_token_bytes: int = DEFAULT_SUB_MTU_BYTES,
        enforce_sub_mtu: bool = True,
        timeout_seconds: float = 25.0,
        account: str | None = None,
        cli_runner: DriveCLIRunner | None = None,
    ) -> None:
        self.folder_id = _validate_drive_id(folder_id, "folder_id")
        self.max_items = _req_int(max_items, "max_items", lo=1, hi=200)
        self.max_file_bytes = _req_int(max_file_bytes, "max_file_bytes", lo=256, hi=262_144)
        self.max_token_bytes = _req_int(max_token_bytes, "max_token_bytes", lo=256, hi=65_536)
        self.enforce_sub_mtu = bool(enforce_sub_mtu)
        self.timeout_seconds = float(timeout_seconds)
        self.account = _validate_account(account)
        self._cli_runner = cli_runner
        self._lock = threading.RLock()
        self._claimed_task_file_ids: set[str] = set()
        self._collected_result_file_ids: set[str] = set()
        self._published_total: int = 0
        self._submitted_total: int = 0

    def _upload_token(self, prefix: str, channel: str, token: str) -> dict[str, Any]:
        ch = _validate_channel(channel)
        tok = token.strip()
        if not tok.startswith(VL1_PREFIX):
            raise AuthorityRefusedError("ERELAY_BAD_TOKEN: DriveInversionRelay requires a 'VL1:' token.")
        if self.enforce_sub_mtu and len(tok.encode("ascii", errors="replace")) > self.max_token_bytes:
            raise AuthorityRefusedError("ERELAY_EXCEEDS_MTU: token exceeds DriveInversionRelay MTU cap.")
        env = RelayEnvelope.decode_token(
            tok,
            expected_kind="task" if prefix == "task" else "result",
            max_token_bytes=self.max_token_bytes,
            enforce_sub_mtu=self.enforce_sub_mtu,
            validate_vlkc=False,
        )
        safe_slice = _sanitize_file_component(env.slice_id)
        fname = _validate_safe_filename(
            f"vl_relay_{prefix}_{ch}_{safe_slice}_{env.envelope_digest[:8]}.vl1"
        )
        with tempfile.TemporaryDirectory(prefix="vl_wan_drive_up_") as tmpdir:
            fpath = Path(tmpdir) / fname
            fpath.write_text(tok + "\n", encoding="utf-8")
            rc, stdout, stderr = _guarded_gdrive_call(
                ["mutate", "upload", str(fpath), "--parent", self.folder_id, "--mime-type", "text/plain"],
                allow_mutate=True,
                timeout_seconds=self.timeout_seconds,
                account=self.account,
                cli_runner=self._cli_runner,
            )
        if rc != 0:
            raise WanRelayError(f"gdrive mutate upload failed (rc={rc}): {(stderr or stdout).strip()}")
        file_id = ""
        try:
            parsed = json.loads(stdout)
            if isinstance(parsed, Mapping):
                file_id = str(parsed.get("id") or parsed.get("fileId") or "")
        except json.JSONDecodeError:
            pass
        if not file_id:
            m = re.search(r"\b([A-Za-z0-9_-]{12,64})\b", stdout)
            if m:
                file_id = m.group(1)
        return {
            "channel": ch,
            "envelope_digest": env.envelope_digest,
            "file_id": file_id,
            "filename": fname,
            "folder_id": self.folder_id,
            "slice_id": env.slice_id,
            "token_bytes": len(tok),
        }

    def _list_and_download(
        self,
        prefix: str,
        *,
        channel: str,
        seen_ids: set[str],
        max_items: int,
        slice_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        ch = _validate_channel(channel)
        name_prefix = f"vl_relay_{prefix}_{ch}_"
        rc, stdout, stderr = _guarded_gdrive_call(
            ["readonly", "ls", self.folder_id, "--max", str(self.max_items), "--json"],
            allow_mutate=False,
            timeout_seconds=self.timeout_seconds,
            account=self.account,
            cli_runner=self._cli_runner,
        )
        if rc != 0:
            raise WanRelayError(f"gdrive readonly ls failed (rc={rc}): {(stderr or stdout).strip()}")
        entries = json.loads(stdout) if stdout.strip() else []
        if not isinstance(entries, list):
            return []

        out: list[dict[str, Any]] = []
        safe_slice_prefix = f"{name_prefix}{_sanitize_file_component(slice_filter)}_" if slice_filter else name_prefix
        for item in entries:
            if len(out) >= max_items:
                break
            if not isinstance(item, Mapping):
                continue
            fid = str(item.get("id") or "")
            name = str(item.get("name") or "")
            if not fid or _WORKSPACE_ID_RE.fullmatch(fid) is None:
                continue
            if not name.startswith(safe_slice_prefix) or not name.endswith(".vl1"):
                continue
            with self._lock:
                if fid in seen_ids:
                    continue
            with tempfile.TemporaryDirectory(prefix="vl_wan_drive_dl_") as tmpdir:
                out_path = Path(tmpdir) / f"{fid}.vl1"
                dl_rc, _dl_out, _dl_err = _guarded_gdrive_call(
                    ["readonly", "download", fid, "--out", str(out_path)],
                    allow_mutate=False,
                    timeout_seconds=self.timeout_seconds,
                    account=self.account,
                    cli_runner=self._cli_runner,
                )
                if dl_rc != 0 or not out_path.is_file():
                    continue
                if out_path.stat().st_size > self.max_file_bytes:
                    continue
                tok = out_path.read_text(encoding="utf-8", errors="replace").strip()
            if not tok.startswith(VL1_PREFIX):
                continue
            with self._lock:
                seen_ids.add(fid)
            out.append(
                {
                    "envelope_digest": sha256_hex(tok.encode("ascii", errors="replace")),
                    "file_id": fid,
                    "filename": name,
                    "token": tok,
                }
            )
        return out

    def publish(self, token: str, *, channel: str = "default", now_unix: int | None = None) -> dict[str, Any]:
        del now_unix
        res = self._upload_token("task", channel, token)
        with self._lock:
            self._published_total += 1
        return {**res, "published": True}

    def poll(
        self,
        worker_id: str,
        *,
        channel: str = "default",
        max_items: int = 1,
        now_unix: int | None = None,
    ) -> dict[str, Any]:
        del now_unix
        wid = _validate_safe_id(worker_id, "worker_id")
        limit = _req_int(max_items, "max_items", lo=1, hi=64)
        items = self._list_and_download(
            "task",
            channel=channel,
            seen_ids=self._claimed_task_file_ids,
            max_items=limit,
        )
        return {"channel": _validate_channel(channel), "items": items, "worker_id": wid}

    def submit(self, token: str, *, channel: str = "default", now_unix: int | None = None) -> dict[str, Any]:
        del now_unix
        res = self._upload_token("result", channel, token)
        with self._lock:
            self._submitted_total += 1
        return {**res, "submitted": True}

    def collect(
        self,
        *,
        channel: str = "default",
        slice_id: str | None = None,
        max_items: int = 32,
        now_unix: int | None = None,
    ) -> dict[str, Any]:
        del now_unix
        if slice_id is not None:
            _validate_safe_id(slice_id, "slice_id")
        limit = _req_int(max_items, "max_items", lo=1, hi=256)
        items = self._list_and_download(
            "result",
            channel=channel,
            seen_ids=self._collected_result_file_ids,
            max_items=limit,
            slice_filter=slice_id,
        )
        return {"channel": _validate_channel(channel), "items": items}

    def status(self, *, channel: str | None = None) -> dict[str, Any]:
        with self._lock:
            return {
                "channel": channel or "default",
                "claimed_task_files": len(self._claimed_task_file_ids),
                "collected_result_files": len(self._collected_result_file_ids),
                "folder_id": self.folder_id,
                "published_total": self._published_total,
                "submitted_total": self._submitted_total,
                "transport": "gdrive_mailbox",
            }


# ============================================================================
# 3. Zero-Trust Coordinator & Outbound-Only Worker Drivers
# ============================================================================


class WanRelayCoordinator:
    """Zero-trust outbound-only coordinator: publishes signed `VL1:` tasks and independently
    re-executes every original `VLKC` binary to accept bit-identical results and REFUSE tampered ones."""

    def __init__(
        self,
        relay: InversionRelayTransport,
        *,
        coordinator_id: str = "vl-coordinator",
        keypair: Ed25519Keypair | None = None,
        trusted_worker_pubkeys: Mapping[str, str] | None = None,
        channel: str = "default",
        max_token_bytes: int = DEFAULT_SUB_MTU_BYTES,
        enforce_sub_mtu: bool = True,
    ) -> None:
        self.relay = relay
        self.coordinator_id = _validate_safe_id(coordinator_id, "coordinator_id")
        self.keypair = keypair if keypair is not None else Ed25519Keypair.from_seed(secrets.token_bytes(32))
        self.trusted_worker_pubkeys: dict[str, str] | None = (
            {str(k): str(v).lower() for k, v in trusted_worker_pubkeys.items()}
            if trusted_worker_pubkeys is not None
            else None
        )
        self.channel = _validate_channel(channel)
        self.max_token_bytes = int(max_token_bytes)
        self.enforce_sub_mtu = bool(enforce_sub_mtu)
        self._nonce_guard = ReplayNonceGuard()
        self._published: dict[str, dict[str, Any]] = {}
        self._verified: dict[str, dict[str, Any]] = {}
        self._refusals: list[dict[str, Any]] = []
        self.verified_slices: int = 0
        self.refused_tampered: int = 0

    def publish_slice(
        self,
        *,
        slice_id: str,
        locus_id: int,
        vlkc_wire_bytes: bytes,
        delta_steps: int,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        issued_at_unix: int | None = None,
        nonce: str | None = None,
    ) -> dict[str, Any]:
        """Sign a `VL1:` task envelope and publish it outbound to the relay."""
        if slice_id in self._published:
            raise WanRelayError(f"Duplicate published slice_id {slice_id!r}.")
        env = RelayEnvelope.create(
            kind="task",
            slice_id=slice_id,
            locus_id=locus_id,
            delta_steps=delta_steps,
            sender_id=self.coordinator_id,
            keypair=self.keypair,
            vlkc_wire_bytes=vlkc_wire_bytes,
            ttl_seconds=ttl_seconds,
            issued_at_unix=issued_at_unix,
            nonce=nonce,
        )
        token = env.encode_token(
            max_token_bytes=self.max_token_bytes,
            enforce_sub_mtu=self.enforce_sub_mtu,
        )
        pub_resp = self.relay.publish(token, channel=self.channel, now_unix=issued_at_unix)
        self._published[env.slice_id] = {
            "delta_steps": env.delta_steps,
            "locus_id": env.locus_id,
            "orig_wire": bytes(vlkc_wire_bytes),
            "slice_id": env.slice_id,
            "task_envelope_digest": env.envelope_digest,
            "token_bytes": len(token),
        }
        return {
            "envelope": env.to_dict(),
            "relay_response": pub_resp,
            "token": token,
            "token_bytes": len(token),
        }

    def verify_result_token(self, token: str, *, now_unix: int | None = None) -> dict[str, Any]:
        """Independently verify one collected `VL1:` result token against the original `VLKC` binary."""
        try:
            env = RelayEnvelope.decode_token(
                token,
                expected_kind="result",
                trusted_pubkeys=self.trusted_worker_pubkeys,
                max_token_bytes=self.max_token_bytes,
                enforce_sub_mtu=self.enforce_sub_mtu,
                now_unix=now_unix,
                nonce_guard=self._nonce_guard,
                validate_vlkc=True,
            )
        except AuthorityRefusedError as exc:
            self.refused_tampered += 1
            rec = {"reason": str(exc), "status": "REFUSED", "verified": False}
            self._refusals.append(rec)
            return rec

        task = self._published.get(env.slice_id)
        if task is None:
            self.refused_tampered += 1
            rec = {
                "reason": f"ERELAY_UNKNOWN_SLICE: {env.slice_id!r}.",
                "slice_id": env.slice_id,
                "status": "REFUSED",
                "verified": False,
            }
            self._refusals.append(rec)
            return rec

        if (
            not hmac.compare_digest(str(env.task_envelope_digest or ""), str(task["task_envelope_digest"]))
            or env.locus_id != int(task["locus_id"])
            or env.delta_steps != int(task["delta_steps"])
        ):
            self.refused_tampered += 1
            rec = {
                "reason": "ERELAY_TASK_BINDING_MISMATCH: result metadata does not match published task.",
                "slice_id": env.slice_id,
                "status": "REFUSED",
                "verified": False,
            }
            self._refusals.append(rec)
            return rec

        # Zero-trust independent VLKC binary step on original input wire
        expected_wire, expected_sha = BRIDGE.capsule_step_binary(
            task["orig_wire"], int(task["delta_steps"]), force_python=False
        )
        submitted_wire = env.vlkc_wire_bytes()
        submitted_sha = sha256_hex(submitted_wire)

        is_exact = (
            submitted_wire == expected_wire
            and hmac.compare_digest(submitted_sha, expected_sha)
            and hmac.compare_digest(env.vlkc_wire_sha256, expected_sha)
        )
        if not is_exact:
            self.refused_tampered += 1
            rec = {
                "expected_wire_sha256": expected_sha,
                "locus_id": env.locus_id,
                "reason": "ERELAY_VLKC_TAMPERED: submitted output does not match independent VLKC step.",
                "slice_id": env.slice_id,
                "status": "REFUSED",
                "submitted_wire_sha256": submitted_sha,
                "verified": False,
                "worker_id": env.sender_id,
            }
            self._refusals.append(rec)
            return rec

        if env.slice_id not in self._verified:
            self.verified_slices += 1
        rec = {
            "expected_wire_sha256": expected_sha,
            "locus_id": env.locus_id,
            "output_wire_b64": base64.b64encode(expected_wire).decode("ascii"),
            "slice_id": env.slice_id,
            "status": "VERIFIED",
            "submitted_wire_sha256": submitted_sha,
            "verified": True,
            "worker_id": env.sender_id,
        }
        self._verified[env.slice_id] = rec
        return rec

    def collect_and_verify(
        self,
        *,
        slice_id: str | None = None,
        max_items: int = 32,
        now_unix: int | None = None,
    ) -> dict[str, Any]:
        """Collect result tokens outbound from relay and zero-trust verify every single one."""
        resp = self.relay.collect(
            channel=self.channel,
            slice_id=slice_id,
            max_items=max_items,
            now_unix=now_unix,
        )
        items = resp.get("items", [])
        outcomes: list[dict[str, Any]] = []
        for item in items:
            tok = str(item.get("token", "")) if isinstance(item, Mapping) else str(item)
            outcomes.append(self.verify_result_token(tok, now_unix=now_unix))
        return {
            "collected_count": len(items),
            "outcomes": outcomes,
            "refused_tampered": self.refused_tampered,
            "verified_slices": self.verified_slices,
        }

    def stats(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "coordinator_id": self.coordinator_id,
            "published_slices": len(self._published),
            "refused_tampered": self.refused_tampered,
            "verified_slices": self.verified_slices,
        }


class WanRelayWorker:
    """Outbound-only NAT-proof compute worker polling signed `VL1:` tasks and submitting signed results."""

    def __init__(
        self,
        relay: InversionRelayTransport,
        *,
        worker_id: str = "vl-worker",
        keypair: Ed25519Keypair | None = None,
        trusted_coordinator_pubkeys: Mapping[str, str] | None = None,
        channel: str = "default",
        max_token_bytes: int = DEFAULT_SUB_MTU_BYTES,
        enforce_sub_mtu: bool = True,
        stepper: Callable[[bytes, int], tuple[bytes, str]] | None = None,
    ) -> None:
        self.relay = relay
        self.worker_id = _validate_safe_id(worker_id, "worker_id")
        self.keypair = keypair if keypair is not None else Ed25519Keypair.from_seed(secrets.token_bytes(32))
        self.trusted_coordinator_pubkeys: dict[str, str] | None = (
            {str(k): str(v).lower() for k, v in trusted_coordinator_pubkeys.items()}
            if trusted_coordinator_pubkeys is not None
            else None
        )
        self.channel = _validate_channel(channel)
        self.max_token_bytes = int(max_token_bytes)
        self.enforce_sub_mtu = bool(enforce_sub_mtu)
        self._stepper = stepper
        self._nonce_guard = ReplayNonceGuard()
        self.tasks_executed: int = 0

    def poll_and_execute_once(
        self,
        *,
        tamper_output: bool = False,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        now_unix: int | None = None,
    ) -> dict[str, Any] | None:
        """Poll one task outbound, verify coordinator signature, step `VLKC`, sign & submit result outbound."""
        resp = self.relay.poll(self.worker_id, channel=self.channel, max_items=1, now_unix=now_unix)
        items = resp.get("items", [])
        if not items:
            return None
        first = items[0]
        tok = str(first.get("token", "")) if isinstance(first, Mapping) else str(first)
        task_env = RelayEnvelope.decode_token(
            tok,
            expected_kind="task",
            trusted_pubkeys=self.trusted_coordinator_pubkeys,
            max_token_bytes=self.max_token_bytes,
            enforce_sub_mtu=self.enforce_sub_mtu,
            now_unix=now_unix,
            nonce_guard=self._nonce_guard,
            validate_vlkc=True,
        )
        in_wire = task_env.vlkc_wire_bytes()
        if self._stepper is not None:
            out_wire, _ = self._stepper(in_wire, task_env.delta_steps)
        else:
            out_wire, _ = BRIDGE.capsule_step_binary(in_wire, task_env.delta_steps, force_python=False)

        if tamper_output:
            # Forge a syntactically valid VLKC wire (wrong step count) and re-sign with worker's key
            # so only zero-trust coordinator VLKC re-execution catches and refuses it!
            forged_wire, _ = BRIDGE.capsule_step_binary(in_wire, task_env.delta_steps + 1, force_python=False)
            if forged_wire == out_wire:
                mut = bytearray(out_wire)
                mut[-1] ^= 0x01
                forged_wire = bytes(mut)
            out_wire = forged_wire

        res_env = RelayEnvelope.create(
            kind="result",
            slice_id=task_env.slice_id,
            locus_id=task_env.locus_id,
            delta_steps=task_env.delta_steps,
            sender_id=self.worker_id,
            keypair=self.keypair,
            vlkc_wire_bytes=out_wire,
            task_envelope_digest=task_env.envelope_digest,
            ttl_seconds=ttl_seconds,
            issued_at_unix=now_unix,
            validate_vlkc=True,
        )
        res_token = res_env.encode_token(
            max_token_bytes=self.max_token_bytes,
            enforce_sub_mtu=self.enforce_sub_mtu,
        )
        sub_resp = self.relay.submit(res_token, channel=self.channel, now_unix=now_unix)
        self.tasks_executed += 1
        return {
            "envelope": res_env.to_dict(),
            "relay_response": sub_resp,
            "slice_id": task_env.slice_id,
            "tampered": bool(tamper_output),
            "token": res_token,
            "token_bytes": len(res_token),
        }


__all__ = [
    "DEFAULT_GCPU_MAILBOX_FOLDER_ID",
    "DEFAULT_MAX_CLOCK_SKEW_SECONDS",
    "DEFAULT_MAX_DECOMPRESSED_BYTES",
    "DEFAULT_SUB_MTU_BYTES",
    "DEFAULT_TTL_SECONDS",
    "MAX_TTL_SECONDS",
    "MESH_ADDRESS_SPACE_SIZE",
    "VL1_PREFIX",
    "WAN_RELAY_ENVELOPE_SCHEMA",
    "DriveInversionRelay",
    "HttpInversionRelay",
    "InMemoryInversionRelay",
    "InversionRelayTransport",
    "RelayEnvelope",
    "ReplayNonceGuard",
    "WanRelayCoordinator",
    "WanRelayError",
    "WanRelayWorker",
]
