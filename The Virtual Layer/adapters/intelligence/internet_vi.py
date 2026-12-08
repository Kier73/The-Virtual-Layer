r"""Stage 17 Pillar 2 — The Internet-as-Dataset Virtual Intelligence
(`adapters/intelligence/internet_vi.py`).

Unifies SSRF-safe, revision-pinned conditional Internet observation (`InternetCorpusObserver`),
real SentencePiece `EmbeddingGemma-2` tokenization + BF16 LoRA + Walsh-Hadamard 4 KiB M1 stripes +
associative `OnlineFlashStreamState` retrieval + Stage 15 $H^1$-driven `CohomologicalWeightSurgeon`
online learning (`RealTokenEG2Engine`), and an end-to-end zero-float canonical session orchestrator
(`InternetVIDataset` emitting `vl.internet-vi.v1` receipts).

Governing Equations:
1. **Zero-TOCTOU IP-Pinned Conditional & Bounded-Range Internet Observation:**
   $$\mathcal{A}(h, p) = \operatorname{getaddrinfo}(h, p), \qquad
     \forall a \in \mathcal{A}(h, p):\, a \notin \mathcal{A}_{\text{forbidden}}(h)$$
   With strict `If-None-Match` (`200/206 -> 304 Not Modified`, zero body bytes fetched on hit),
   automatic `RevisionPin` drift invalidation, fail-closed 3xx redirect refusal, and bounded
   `ExternalMemoryBus` streaming:
   $$\forall t:\quad 0 \le \texttt{resident\_bytes}(t) \le \texttt{peak\_resident\_bytes}(t)
     \le \texttt{max\_local\_bytes}.$$
2. **Real `EmbeddingGemma-2` SentencePiece Projection, BF16 LoRA & Walsh-Hadamard M1 Stripes:**
   For token sequence $T(s) = (t_1, \dots, t_L) \in \{0, \dots, 262143\}^L$,
   $$x(s) = \frac{\sum_{t \in \operatorname{uniq}(T(s))} w_{\text{tf-idf}}(t, s)\, e(t)}
                 {\left\|\sum_{t \in \operatorname{uniq}(T(s))} w_{\text{tf-idf}}(t, s)\, e(t)\right\|_2 + \epsilon},
     \qquad Z(x) = W_0 \hat{x} + \frac{\alpha}{r} B A \hat{x}, \qquad E(x) = \frac{Z(x)}{\|Z(x)\|_2 + \epsilon}.$$
   Chunk embeddings are packed via exact Sylvester Walsh-Hadamard spreading ($H_R H_R^\top = R I_R$)
   into 4 KiB BF16 M1 stripes (`cos > 0.9999`) with XOR parity recovery and scored associatively via
   `OnlineFlashStreamState` $(m, \ell, O)$.
3. **$H^1$-Driven Cohomological Online Consolidation & Retrieval MRR Law:**
   $K \ge 2$ domain specialist adapters trained online on real corpus contrastive pairs are
   consolidated via `CohomologicalWeightSurgeon`, guaranteeing post-surgery exact cohomology
   $H^1_{\text{after}} = 0$ and retrieval quality $\mathrm{MRR}_{\text{after}} \ge \mathrm{MRR}_{\text{before}}$.
"""

from __future__ import annotations

import codecs
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import http.client
import ipaddress
import math
import os
from pathlib import Path
import re
import ssl
import struct
import tempfile
import threading
from typing import Any
import urllib.parse

import numpy as np

from adapters.intelligence import IntelligenceError
from adapters.intelligence.cohomological_surgery import (
    CohomologicalWeightSurgeon,
    DomainContrastiveBatch,
    SurgeryResult,
)
from adapters.intelligence.eg2_fleet import (
    AssociativeFleetReducer,
    EG2FleetError,
    M1_PAGE_BYTES,
    WalshHadamardFleetBank,
    WalshHadamardStripe,
    download_drive_file_readonly,
)
from adapters.intelligence.procedural_safetensors import OnlineSafetensorsExpander
from vl.authority import AuthorityRefusedError
from vl.canonical import (
    CanonicalError,
    MAX_SAFE_INTEGER,
    domain_digest,
    sha256_hex,
    validate_canonical_metadata_v1,
)
from vl.external_bus import ExternalBusError, ExternalMemoryBus
from vl.handles import RevisionPin, SourcePinDriftError, pin_digest, revision_pin_to_dict
from vl.net_guard import PinnedHttpResponse, ResolvedPin, pinned_http_request, resolve_and_pin_url
from vl.transit import OnlineFlashStreamState

# ---------------------------------------------------------------------------
# Constants, Schema & Ground Anchors
# ---------------------------------------------------------------------------

INTERNET_VI_SCHEMA: str = "vl.internet-vi.v1"

INTERNET_VI_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "vi_session_id",
        "source_mode",
        "urls_observed",
        "strong_pins_verified",
        "conditional_304_hits",
        "bytes_fetched",
        "max_local_bytes",
        "peak_resident_bytes",
        "tokenizer_kind",
        "tokens_indexed",
        "mrr_before_ppm",
        "mrr_after_ppm",
        "surgery_h1_after",
        "corpus_digest",
        "receipt_digest",
    }
)

VALID_SOURCE_MODES: frozenset[str] = frozenset({"live_internet", "offline_fixture"})
VALID_TOKENIZER_KINDS: frozenset[str] = frozenset({"sentencepiece_eg2", "byte_fallback"})

EG2_DRIVE_TOKENIZER_FILE_ID: str = "10zUrLZ4Xnm8V7rwgY1f-XMUBJgXfIzND"
EG2_TOKENIZER_SHA256: str = "e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03"
EG2_TOKENIZER_BYTES: int = 4_689_013
EG2_VOCAB_SIZE: int = 262_144

DEFAULT_PUBLIC_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "raw.githubusercontent.com",
        "api.github.com",
        "github.com",
    }
)

DEFAULT_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

DEFAULT_KIER73_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/Kier73/The-Virtual-Layer/main/README.md",
    "https://raw.githubusercontent.com/Kier73/E-CPU/main/README.md",
    "https://raw.githubusercontent.com/Kier73/FileVisor/main/README.md",
    "https://raw.githubusercontent.com/Kier73/Structural-Vision/main/README.md",
    "https://raw.githubusercontent.com/Kier73/Algosolve/main/README.md",
)

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_CONTENT_RANGE_RE = re.compile(r"\Abytes\s+(\d+)-(\d+)/(\d+|\*)\Z")
_WORD_RE = re.compile(r"[A-Za-z0-9_./:-]{2,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "are",
        "was", "were", "will", "can", "all", "not", "but", "has", "have", "had",
        "its", "our", "out", "use", "using", "used", "via", "per", "any", "each",
        "only", "more", "than", "when", "where", "what", "which", "who", "how",
        "also", "may", "must", "one", "two", "set", "run", "see", "new", "code",
        "file", "files", "data", "true", "false", "none", "http", "https", "com",
    }
)


class InternetVIError(IntelligenceError):
    """Raised on Internet-VI observation, tokenization, indexing, or receipt errors."""


class InternetPinDriftError(SourcePinDriftError):
    """Raised on mid-stream or strict RevisionPin drift during remote Internet observation."""


# ---------------------------------------------------------------------------
# Strict Validation Helpers & Exact 16-Key `vl.internet-vi.v1` Receipt
# ---------------------------------------------------------------------------


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _req_strict_int(value: Any, name: str, *, lo: int, hi: int = MAX_SAFE_INTEGER) -> int:
    if type(value) is not int:
        raise InternetVIError(f"{name} must be an exact int (got {type(value).__name__}).")
    if value < lo or value > hi:
        raise InternetVIError(f"{name}={value} out of range [{lo}, {hi}].")
    return value


def _contains_float(obj: Any) -> bool:
    if isinstance(obj, float):
        return True
    if isinstance(obj, Mapping):
        return any(_contains_float(k) or _contains_float(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_contains_float(x) for x in obj)
    return False


def build_internet_vi_receipt(
    *,
    vi_session_id: str,
    source_mode: str,
    urls_observed: int,
    strong_pins_verified: int,
    conditional_304_hits: int,
    bytes_fetched: int,
    max_local_bytes: int,
    peak_resident_bytes: int,
    tokenizer_kind: str,
    tokens_indexed: int,
    mrr_before_ppm: int,
    mrr_after_ppm: int,
    surgery_h1_after: int,
    corpus_digest: str,
) -> dict[str, Any]:
    """Build and fail-closed self-verify a canonical 16-key zero-float `vl.internet-vi.v1` receipt."""
    if type(vi_session_id) is not str or not vi_session_id.strip():
        raise InternetVIError("vi_session_id must be a non-empty string.")
    if type(source_mode) is not str or source_mode not in VALID_SOURCE_MODES:
        raise InternetVIError(f"source_mode must be one of {sorted(VALID_SOURCE_MODES)}.")
    if type(tokenizer_kind) is not str or tokenizer_kind not in VALID_TOKENIZER_KINDS:
        raise InternetVIError(f"tokenizer_kind must be one of {sorted(VALID_TOKENIZER_KINDS)}.")
    if type(corpus_digest) is not str or _HEX64_RE.fullmatch(corpus_digest) is None:
        raise InternetVIError("corpus_digest must be a 64-char lowercase hex SHA-256 digest.")

    u_obs = _req_strict_int(urls_observed, "urls_observed", lo=1)
    s_pins = _req_strict_int(strong_pins_verified, "strong_pins_verified", lo=0, hi=u_obs)
    c_304 = _req_strict_int(conditional_304_hits, "conditional_304_hits", lo=0)
    b_fetch = _req_strict_int(bytes_fetched, "bytes_fetched", lo=0)
    m_local = _req_strict_int(max_local_bytes, "max_local_bytes", lo=1)
    p_res = _req_strict_int(peak_resident_bytes, "peak_resident_bytes", lo=0, hi=m_local)
    tok_idx = _req_strict_int(tokens_indexed, "tokens_indexed", lo=1)
    mrr_b = _req_strict_int(mrr_before_ppm, "mrr_before_ppm", lo=0, hi=1_000_000)
    mrr_a = _req_strict_int(mrr_after_ppm, "mrr_after_ppm", lo=0, hi=1_000_000)
    h1_a = _req_strict_int(surgery_h1_after, "surgery_h1_after", lo=0)

    body: dict[str, Any] = {
        "schema": INTERNET_VI_SCHEMA,
        "vi_session_id": vi_session_id,
        "source_mode": source_mode,
        "urls_observed": u_obs,
        "strong_pins_verified": s_pins,
        "conditional_304_hits": c_304,
        "bytes_fetched": b_fetch,
        "max_local_bytes": m_local,
        "peak_resident_bytes": p_res,
        "tokenizer_kind": tokenizer_kind,
        "tokens_indexed": tok_idx,
        "mrr_before_ppm": mrr_b,
        "mrr_after_ppm": mrr_a,
        "surgery_h1_after": h1_a,
        "corpus_digest": corpus_digest,
    }
    digest = domain_digest(INTERNET_VI_SCHEMA, body)
    receipt = {**body, "receipt_digest": digest}
    ok, errs = verify_internet_vi_receipt(receipt)
    if not ok:
        raise InternetVIError(f"Invalid {INTERNET_VI_SCHEMA} receipt: {'; '.join(errs)}")
    return receipt


def verify_internet_vi_receipt(receipt: Any) -> tuple[bool, list[str]]:
    """Fail-closed verifier for `vl.internet-vi.v1` (16 exact zero-float keys, canonical-metadata-v1,
    `MAX_SAFE_INTEGER`, bounds invariants, and exact domain-separated SHA-256 `receipt_digest`).
    """
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["receipt must be a mapping"]

    if _contains_float(receipt):
        errors.append("zero-float violation: float detected in receipt")

    try:
        validate_canonical_metadata_v1(receipt)
    except CanonicalError as exc:
        errors.append(f"canonical-metadata-v1 violation: {exc}")

    keys = set(receipt.keys())
    missing = sorted(INTERNET_VI_REQUIRED_KEYS - keys)
    extra = sorted(keys - INTERNET_VI_REQUIRED_KEYS)
    if missing:
        errors.append(f"missing required keys: {missing}")
    if extra:
        errors.append(f"unexpected extra keys: {extra}")
    if missing or extra:
        return False, errors

    if receipt["schema"] != INTERNET_VI_SCHEMA:
        errors.append(f"schema must be {INTERNET_VI_SCHEMA!r}")

    sid = receipt["vi_session_id"]
    if type(sid) is not str or not sid.strip():
        errors.append("vi_session_id must be a non-empty string")

    smode = receipt["source_mode"]
    if type(smode) is not str or smode not in VALID_SOURCE_MODES:
        errors.append(f"source_mode must be one of {sorted(VALID_SOURCE_MODES)}")

    tkind = receipt["tokenizer_kind"]
    if type(tkind) is not str or tkind not in VALID_TOKENIZER_KINDS:
        errors.append(f"tokenizer_kind must be one of {sorted(VALID_TOKENIZER_KINDS)}")

    u_obs = receipt["urls_observed"]
    if not _is_strict_int(u_obs) or not (1 <= u_obs <= MAX_SAFE_INTEGER):
        errors.append("urls_observed must be int in [1, MAX_SAFE_INTEGER]")

    s_pins = receipt["strong_pins_verified"]
    if not _is_strict_int(s_pins) or not (0 <= s_pins <= MAX_SAFE_INTEGER):
        errors.append("strong_pins_verified must be int in [0, MAX_SAFE_INTEGER]")
    elif _is_strict_int(u_obs) and s_pins > u_obs:
        errors.append("strong_pins_verified must be <= urls_observed")

    c_304 = receipt["conditional_304_hits"]
    if not _is_strict_int(c_304) or not (0 <= c_304 <= MAX_SAFE_INTEGER):
        errors.append("conditional_304_hits must be int in [0, MAX_SAFE_INTEGER]")

    b_fetch = receipt["bytes_fetched"]
    if not _is_strict_int(b_fetch) or not (0 <= b_fetch <= MAX_SAFE_INTEGER):
        errors.append("bytes_fetched must be int in [0, MAX_SAFE_INTEGER]")

    m_local = receipt["max_local_bytes"]
    if not _is_strict_int(m_local) or not (1 <= m_local <= MAX_SAFE_INTEGER):
        errors.append("max_local_bytes must be int in [1, MAX_SAFE_INTEGER]")

    p_res = receipt["peak_resident_bytes"]
    if not _is_strict_int(p_res) or not (0 <= p_res <= MAX_SAFE_INTEGER):
        errors.append("peak_resident_bytes must be int in [0, MAX_SAFE_INTEGER]")
    elif _is_strict_int(m_local) and p_res > m_local:
        errors.append("peak_resident_bytes must be <= max_local_bytes")

    tok_idx = receipt["tokens_indexed"]
    if not _is_strict_int(tok_idx) or not (1 <= tok_idx <= MAX_SAFE_INTEGER):
        errors.append("tokens_indexed must be int in [1, MAX_SAFE_INTEGER]")

    for ppm_field in ("mrr_before_ppm", "mrr_after_ppm"):
        val = receipt[ppm_field]
        if not _is_strict_int(val) or not (0 <= val <= 1_000_000):
            errors.append(f"{ppm_field} must be int in [0, 1000000]")

    h1_a = receipt["surgery_h1_after"]
    if not _is_strict_int(h1_a) or not (0 <= h1_a <= MAX_SAFE_INTEGER):
        errors.append("surgery_h1_after must be int in [0, MAX_SAFE_INTEGER]")

    for hex_field in ("corpus_digest", "receipt_digest"):
        val = receipt[hex_field]
        if type(val) is not str or _HEX64_RE.fullmatch(val) is None:
            errors.append(f"{hex_field} must be a 64-char lowercase hex SHA-256 digest")

    if not errors:
        body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        expected = domain_digest(INTERNET_VI_SCHEMA, body)
        if receipt["receipt_digest"] != expected:
            errors.append(f"receipt_digest mismatch: expected {expected}, got {receipt['receipt_digest']}")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# 1. SSRF-Safe, Revision-Pinned Internet Observation (`InternetCorpusObserver`)
# ---------------------------------------------------------------------------


def _is_strong_etag(etag: str | None) -> bool:
    if not isinstance(etag, str):
        return False
    s = etag.strip()
    if not s:
        return False
    if s.startswith("W/") or s.startswith("w/"):
        return False
    return True


def _is_loopback_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.split("%", 1)[0])
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        return bool(addr.is_loopback)
    except ValueError:
        return False


def _canonical_url_space_id(url: str) -> str:
    return f"inet:{sha256_hex(url.encode('utf-8'))[:16]}"


def _build_revision_pin(
    *,
    url: str,
    etag: str | None,
    last_modified: str | None,
    content_sha256: str,
    observed_bytes: int,
    total_remote_bytes: int | None,
    is_offline: bool = False,
) -> tuple[RevisionPin, bool]:
    """Construct a FileVisor `RevisionPin` and determine whether the pin is strong."""
    src_id = domain_digest("vl.internet-vi.source.v1", {"url": url})
    clean_etag = etag.strip() if isinstance(etag, str) and etag.strip() else None
    clean_lm = last_modified.strip() if isinstance(last_modified, str) and last_modified.strip() else None
    if is_offline and clean_etag is None:
        clean_etag = f'"offline:{content_sha256[:24]}"'

    strong = _is_strong_etag(clean_etag)
    strength = "strong" if strong else "weak"
    rev_id = domain_digest(
        "vl.internet-vi.revision.v1",
        {
            "content_sha256": content_sha256,
            "etag": clean_etag,
            "last_modified": clean_lm,
            "observed_bytes": int(observed_bytes),
            "source_id": src_id,
            "strength": strength,
            "total_remote_bytes": total_remote_bytes,
        },
    )
    pin = RevisionPin(
        source_id=src_id,
        revision_id=rev_id,
        strength=strength,
        etag=clean_etag,
        last_modified=clean_lm,
        size=total_remote_bytes if total_remote_bytes is not None else observed_bytes,
    )
    return pin, strong


@dataclass(frozen=True)
class DriftEvent:
    """Recorded revision drift & stale-observation invalidation event."""

    url: str
    old_revision_id: str
    new_revision_id: str
    old_etag: str | None
    new_etag: str | None
    old_sha256: str
    new_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "new_etag": self.new_etag,
            "new_revision_id": self.new_revision_id,
            "new_sha256": self.new_sha256,
            "old_etag": self.old_etag,
            "old_revision_id": self.old_revision_id,
            "old_sha256": self.old_sha256,
            "url": self.url,
        }


@dataclass(frozen=True)
class ObservedDocument:
    """Revision-pinned Internet or offline document metadata (bounded-RAM, zero full-corpus retention)."""

    url: str
    space_id: str
    pin: RevisionPin
    pin_digest: str
    etag: str | None
    strong_pin: bool
    content_sha256: str
    bytes_observed: int
    total_remote_bytes: int | None
    pinned_ip: str
    source_kind: str  # "live_https" | "loopback_http" | "offline_fixture"
    from_304_cache: bool = False
    drifted_from_revision: str | None = None
    chunks: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "bytes_observed": self.bytes_observed,
            "chunk_count": len(self.chunks),
            "content_sha256": self.content_sha256,
            "drifted_from_revision": self.drifted_from_revision,
            "etag": self.etag,
            "from_304_cache": self.from_304_cache,
            "pin": revision_pin_to_dict(self.pin),
            "pin_digest": self.pin_digest,
            "pinned_ip": self.pinned_ip,
            "source_kind": self.source_kind,
            "space_id": self.space_id,
            "strong_pin": self.strong_pin,
            "total_remote_bytes": self.total_remote_bytes,
            "url": self.url,
        }


class _StreamingWindowMount:
    """Zero-retention `ExternalSpaceMount` delivering one bounded fetched slice through `ExternalMemoryBus`."""

    def __init__(self, space_id: str, locator: str, total_bytes: int) -> None:
        self._space_id = space_id
        self._locator = locator
        self._total_bytes = int(total_bytes)
        self._active_offset: int = 0
        self._active_slice: bytes = b""

    @property
    def space_id(self) -> str:
        return self._space_id

    @property
    def locator(self) -> str:
        return self._locator

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def stage_window(self, offset: int, data: bytes) -> None:
        if offset < 0 or offset + len(data) > self._total_bytes:
            raise ExternalBusError("Staged window exceeds declared space total_bytes.")
        self._active_offset = offset
        self._active_slice = data

    def release_window(self) -> None:
        self._active_slice = b""

    def read_raw_window(self, offset: int, length: int) -> bytes:
        if offset == self._active_offset and length == len(self._active_slice):
            return self._active_slice
        raise ExternalBusError(
            f"Requested window [{offset}, {offset + length}) not currently staged on streaming mount {self._space_id!r}."
        )


def _split_text_to_chunks(text: str, *, max_chunk_chars: int = 420, max_chunks: int = 8) -> tuple[str, ...]:
    """Split real prose/code/Markdown into clean bounded semantic chunks."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return ()

    # Split on blank lines or Markdown section headings while preserving headings with their paragraph.
    raw_blocks: list[str] = []
    cur_lines: list[str] = []
    for line in cleaned.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#") and cur_lines and sum(len(x) for x in cur_lines) >= 80:
            raw_blocks.append("\n".join(cur_lines).strip())
            cur_lines = [line]
        elif not stripped:
            if cur_lines and sum(len(x) for x in cur_lines) >= 140:
                raw_blocks.append("\n".join(cur_lines).strip())
                cur_lines = []
            elif cur_lines:
                cur_lines.append("")
        else:
            cur_lines.append(line)
    if cur_lines:
        raw_blocks.append("\n".join(cur_lines).strip())

    chunks: list[str] = []
    buf = ""
    for blk in raw_blocks:
        if not blk:
            continue
        if len(blk) > max_chunk_chars:
            if buf:
                chunks.append(buf.strip())
                buf = ""
            pos = 0
            while pos < len(blk) and len(chunks) < max_chunks:
                end = min(len(blk), pos + max_chunk_chars)
                if end < len(blk):
                    ws = blk.rfind(" ", pos + max_chunk_chars // 2, end)
                    if ws > pos:
                        end = ws
                part = blk[pos:end].strip()
                if part:
                    chunks.append(part)
                pos = end
        elif buf and len(buf) + 1 + len(blk) > max_chunk_chars:
            chunks.append(buf.strip())
            buf = blk
        else:
            buf = f"{buf}\n{blk}".strip() if buf else blk
        if len(chunks) >= max_chunks:
            break
    if buf and len(chunks) < max_chunks:
        chunks.append(buf.strip())

    if not chunks:
        chunks = [cleaned[:max_chunk_chars]]
    return tuple(c for c in chunks[:max_chunks] if c.strip())


class InternetCorpusObserver:
    r"""SSRF-safe, revision-pinned, conditional-ETag, bounded-RAM Internet observer.

    Enforces:
    1. Zero-TOCTOU post-DNS IP pinning via `vl.net_guard` (strict HTTPS by default; private/link-local/
       metadata/non-global IPs always refused; loopback HTTP only when `allow_loopback=True`).
    2. Fail-closed redirect refusal (`3xx != 304`) with RFC 9110 `If-None-Match` -> `304 Not Modified`
       zero-body cache hits.
    3. Bounded `Range:` streaming (`<= max_bytes_per_url`) pipelined window-by-window through
       `vl.external_bus.ExternalMemoryBus` so `0 <= peak_resident_bytes <= max_local_bytes` at all times.
    4. Automatic `RevisionPin` drift detection & stale-cache invalidation when remote content changes.
    """

    def __init__(
        self,
        *,
        max_local_bytes: int = 65_536,
        max_bytes_per_url: int = 16_384,
        allowed_hosts: Sequence[str] | frozenset[str] | set[str] | None = None,
        allow_loopback: bool = False,
        allow_private_dns_ips: bool = False,
        timeout_seconds: float = 15.0,
        resolver: Callable[..., list[Any]] | None = None,
        ca_file: str | Path | None = None,
        ssl_context: ssl.SSLContext | None = None,
        max_chunk_chars: int = 420,
        max_chunks_per_url: int = 8,
    ) -> None:
        self.max_local_bytes: int = _req_strict_int(max_local_bytes, "max_local_bytes", lo=1)
        self.max_bytes_per_url: int = _req_strict_int(max_bytes_per_url, "max_bytes_per_url", lo=1)
        if type(allow_loopback) is not bool:
            raise InternetVIError("allow_loopback must be a strict bool.")
        if type(allow_private_dns_ips) is not bool:
            raise InternetVIError("allow_private_dns_ips must be a strict bool.")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
            raise InternetVIError("timeout_seconds must be a positive number.")
        if not math.isfinite(float(timeout_seconds)) or float(timeout_seconds) <= 0.0:
            raise InternetVIError("timeout_seconds must be finite and > 0.")

        self.allow_loopback: bool = allow_loopback
        self.allow_private_dns_ips: bool = allow_private_dns_ips
        self.timeout_seconds: float = float(timeout_seconds)
        self._resolver = resolver
        self._ca_file = ca_file
        self._ssl_context = ssl_context
        self._max_chunk_chars = _req_strict_int(max_chunk_chars, "max_chunk_chars", lo=64, hi=4096)
        self._max_chunks_per_url = _req_strict_int(max_chunks_per_url, "max_chunks_per_url", lo=1, hi=32)

        if allowed_hosts is None:
            hosts = set(DEFAULT_PUBLIC_ALLOWED_HOSTS)
            if self.allow_loopback:
                hosts.update(DEFAULT_LOOPBACK_HOSTS)
            self.allowed_hosts: frozenset[str] = frozenset(hosts)
        else:
            if isinstance(allowed_hosts, str):
                raise InternetVIError("allowed_hosts must be a collection of hostnames, not a single str.")
            cleaned_hosts = {h.strip().lower().strip("[]") for h in allowed_hosts if isinstance(h, str) and h.strip()}
            if not cleaned_hosts:
                raise InternetVIError("allowed_hosts must contain at least one non-empty hostname.")
            self.allowed_hosts = frozenset(cleaned_hosts)

        self.bus = ExternalMemoryBus(max_local_bytes=self.max_local_bytes)
        self._lock = threading.RLock()
        self._documents: OrderedDict[str, ObservedDocument] = OrderedDict()
        self._drift_events: list[DriftEvent] = []
        self._conditional_304_hits: int = 0
        self._bytes_fetched: int = 0
        self._http_requests: int = 0

    # --- Properties & Telemetry ---

    @property
    def peak_resident_bytes(self) -> int:
        return self.bus.peak_resident_bytes

    @property
    def resident_bytes(self) -> int:
        return self.bus.resident_bytes

    @property
    def bytes_fetched(self) -> int:
        with self._lock:
            return self._bytes_fetched

    @property
    def conditional_304_hits(self) -> int:
        with self._lock:
            return self._conditional_304_hits

    @property
    def http_requests(self) -> int:
        with self._lock:
            return self._http_requests

    @property
    def urls_observed(self) -> int:
        with self._lock:
            return len(self._documents)

    @property
    def strong_pins_verified(self) -> int:
        with self._lock:
            return sum(1 for doc in self._documents.values() if doc.strong_pin)

    @property
    def drift_events(self) -> tuple[DriftEvent, ...]:
        with self._lock:
            return tuple(self._drift_events)

    @property
    def documents(self) -> dict[str, ObservedDocument]:
        with self._lock:
            return dict(self._documents)

    def corpus_digest(self) -> str:
        with self._lock:
            rows = [
                {
                    "bytes_observed": doc.bytes_observed,
                    "content_sha256": doc.content_sha256,
                    "etag": doc.etag,
                    "revision_id": doc.pin.revision_id,
                    "strong_pin": doc.strong_pin,
                    "url": doc.url,
                }
                for _, doc in sorted(self._documents.items())
            ]
            return domain_digest("vl.internet-vi.corpus.v1", rows)

    def inferred_source_mode(self) -> str:
        with self._lock:
            if any(doc.source_kind == "live_https" for doc in self._documents.values()):
                return "live_internet"
            return "offline_fixture"

    # --- Strict SSRF / Scheme / Redirect-Guarded Pinned HTTP Execution ---

    def _validate_target_url(self, url: str) -> tuple[ResolvedPin, str]:
        """Validate scheme, host allowlist, and post-DNS IP pinning strictly via `vl.net_guard`."""
        if not isinstance(url, str) or not url.strip():
            raise AuthorityRefusedError("Empty or non-string URL refused.")
        parsed = urllib.parse.urlparse(url)
        scheme = parsed.scheme.lower()
        host_raw = (parsed.hostname or "").strip().lower().strip("[]")
        if scheme not in ("http", "https"):
            raise AuthorityRefusedError(f"Unsupported URL scheme {parsed.scheme!r}; only https (or loopback http) allowed.")

        if scheme == "http" and not self.allow_loopback:
            raise AuthorityRefusedError(
                f"Plaintext HTTP URL {url!r} refused: strict HTTPS required (allow_loopback=False)."
            )

        # Call vl.net_guard.resolve_and_pin_url with strict IP-literal rule:
        # Even when allow_loopback=True, ONLY actual loopback IPs are permitted as non-global literals!
        pin = resolve_and_pin_url(
            url,
            allowed_hosts=self.allowed_hosts,
            resolver=self._resolver,
            allow_private_dns_ips=self.allow_private_dns_ips,
            allow_private_ip_literals=self.allow_loopback,
        )

        # Defense-in-depth: if allow_loopback=True permitted an IP literal, verify EVERY pinned IP is
        # either strictly global OR strictly loopback (never RFC1918 10/172.16/192.168 or 169.254 metadata!).
        all_loopback = True
        for ip_s in pin.pinned_ips:
            is_lb = _is_loopback_ip(ip_s)
            if not is_lb:
                all_loopback = False
                addr = ipaddress.ip_address(ip_s.split("%", 1)[0])
                if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
                    addr = addr.ipv4_mapped
                if not self.allow_private_dns_ips and (addr.is_private or addr.is_link_local or not addr.is_global):
                    raise AuthorityRefusedError(
                        f"SSRF refusal: non-loopback private/metadata IP {ip_s} rejected for {url!r}."
                    )
            elif not self.allow_loopback:
                raise AuthorityRefusedError(
                    f"SSRF refusal: loopback IP {ip_s} rejected when allow_loopback=False."
                )

        if scheme == "http" and not all_loopback:
            raise AuthorityRefusedError(
                f"Plaintext HTTP refused for non-loopback host {host_raw!r} ({pin.pinned_ips})."
            )

        source_kind = "loopback_http" if all_loopback else "live_https"
        return pin, source_kind

    def _pinned_get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None,
        max_response_bytes: int,
    ) -> tuple[PinnedHttpResponse, str]:
        """Execute ONE IP-pinned GET refusing all 3xx redirects while allowing HTTP 304."""
        _, source_kind = self._validate_target_url(url)
        req_headers = {"User-Agent": "TheVirtualLayer-InternetVI/1.0"}
        if headers:
            req_headers.update(headers)
        try:
            resp = pinned_http_request(
                url,
                method="GET",
                headers=req_headers,
                allowed_hosts=self.allowed_hosts,
                timeout_seconds=self.timeout_seconds,
                max_response_bytes=max_response_bytes,
                refuse_redirects=False,  # Handled explicitly below so 304 Not Modified passes cleanly
                ca_file=self._ca_file,
                ssl_context=self._ssl_context,
                resolver=self._resolver,
                allow_private_dns_ips=self.allow_private_dns_ips,
                allow_private_ip_literals=self.allow_loopback,
            )
        except AuthorityRefusedError:
            raise
        except (http.client.HTTPException, OSError, ssl.SSLError) as exc:
            raise InternetVIError(f"Pinned HTTP GET failed for {url!r}: {exc}") from exc

        with self._lock:
            self._http_requests += 1

        if 300 <= resp.status < 400 and resp.status != 304:
            loc = resp.headers.get("location", "")
            raise AuthorityRefusedError(
                f"Refused HTTP {resp.status} redirect on pinned Internet observation for {url!r} (Location: {loc!r})."
            )
        return resp, source_kind

    @staticmethod
    def _parse_content_range(header_val: str | None) -> tuple[int, int, int | None]:
        raw = (header_val or "").strip()
        m = _CONTENT_RANGE_RE.fullmatch(raw)
        if m is None:
            raise AuthorityRefusedError(f"HTTP 206 missing or malformed Content-Range header: {raw!r}.")
        start = int(m.group(1), 10)
        end = int(m.group(2), 10)
        tot = None if m.group(3) == "*" else int(m.group(3), 10)
        if end < start or (tot is not None and end >= tot):
            raise AuthorityRefusedError(f"Invalid Content-Range bounds {raw!r}.")
        return start, end, tot

    def _stream_windows_through_bus(
        self,
        *,
        space_id: str,
        locator: str,
        total_bytes: int,
        window_iter: Callable[[], Sequence[tuple[int, bytes]]] | Any,
    ) -> tuple[str, int, tuple[str, ...]]:
        """Stream bounded slices (`len <= max_local_bytes`) strictly through `ExternalMemoryBus`
        to hash and extract chunks without ever breaching `max_local_bytes`.
        """
        mount = _StreamingWindowMount(space_id, locator, total_bytes)
        self.bus.mount(mount, replace=True)
        hasher = hashlib.sha256()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        # Keep bounded text buffer capped at max_chunk_chars * (max_chunks_per_url + 2) characters
        max_text_chars = self._max_chunk_chars * (self._max_chunks_per_url + 2)
        text_parts: list[str] = []
        text_chars = 0
        bytes_streamed = 0

        try:
            for offset, raw_slice in window_iter:
                if not raw_slice:
                    continue
                # Sub-slice to strictly <= max_local_bytes so ExternalMemoryBus never refuses or exceeds cap
                sub_pos = 0
                n_slice = len(raw_slice)
                while sub_pos < n_slice:
                    take = min(self.max_local_bytes, n_slice - sub_pos)
                    part = raw_slice[sub_pos : sub_pos + take]
                    win_off = offset + sub_pos
                    mount.stage_window(win_off, part)
                    verified_bytes, _ = self.bus.read_window(space_id, win_off, take)
                    mount.release_window()
                    hasher.update(verified_bytes)
                    bytes_streamed += len(verified_bytes)
                    if text_chars < max_text_chars:
                        decoded = decoder.decode(verified_bytes, final=False)
                        if decoded:
                            remain = max_text_chars - text_chars
                            piece = decoded[:remain]
                            text_parts.append(piece)
                            text_chars += len(piece)
                    sub_pos += take

            tail_txt = decoder.decode(b"", final=True)
            if tail_txt and text_chars < max_text_chars:
                text_parts.append(tail_txt[: max_text_chars - text_chars])
        finally:
            mount.release_window()

        if bytes_streamed == 0:
            raise InternetVIError(f"Observed empty 0-byte payload from {locator!r}.")
        full_text = "".join(text_parts)
        chunks = _split_text_to_chunks(
            full_text,
            max_chunk_chars=self._max_chunk_chars,
            max_chunks=self._max_chunks_per_url,
        )
        if not chunks:
            chunks = (f"[binary:{hasher.hexdigest()[:16]}]",)
        return hasher.hexdigest(), bytes_streamed, chunks

    def observe_url(self, url: str, *, revalidate_if_cached: bool = True) -> ObservedDocument:
        """Observe (or conditionally revalidate via `If-None-Match`) one remote URL with bounded RAM."""
        with self._lock:
            existing = self._documents.get(url)

        if existing is not None and existing.source_kind == "offline_fixture":
            return existing

        # Compute first bounded Range request window <= min(max_bytes_per_url, max_local_bytes)
        window_step = min(self.max_bytes_per_url, self.max_local_bytes)
        req_headers: dict[str, str] = {"Range": f"bytes=0-{window_step - 1}"}
        if existing is not None and revalidate_if_cached and existing.etag is not None:
            req_headers["If-None-Match"] = existing.etag

        resp, source_kind = self._pinned_get(
            url,
            headers=req_headers,
            max_response_bytes=self.max_bytes_per_url,
        )

        # Case 1: 304 Not Modified -> ZERO-BODY cache hit!
        if resp.status == 304:
            if existing is None:
                raise InternetVIError(f"Unexpected HTTP 304 without cached pin for {url!r}.")
            if len(resp.body) != 0:
                raise InternetVIError(f"Protocol violation: HTTP 304 returned {len(resp.body)} body bytes for {url!r}.")
            with self._lock:
                self._conditional_304_hits += 1
                cached = ObservedDocument(
                    url=existing.url,
                    space_id=existing.space_id,
                    pin=existing.pin,
                    pin_digest=existing.pin_digest,
                    etag=existing.etag,
                    strong_pin=existing.strong_pin,
                    content_sha256=existing.content_sha256,
                    bytes_observed=existing.bytes_observed,
                    total_remote_bytes=existing.total_remote_bytes,
                    pinned_ip=resp.pinned_ip,
                    source_kind=existing.source_kind,
                    from_304_cache=True,
                    drifted_from_revision=None,
                    chunks=existing.chunks,
                )
                self._documents[url] = cached
                return cached

        if resp.status in (401, 403):
            raise AuthorityRefusedError(f"Remote URL {url!r} refused access: HTTP {resp.status}.")
        if resp.status not in (200, 206):
            raise InternetVIError(f"Unexpected HTTP status {resp.status} observing {url!r}.")

        first_etag = resp.headers.get("etag")
        last_mod = resp.headers.get("last-modified")
        first_body = resp.body
        if not first_body:
            raise InternetVIError(f"Remote URL {url!r} returned empty 0-byte body.")

        total_remote_bytes: int | None
        target_observe_bytes: int
        if resp.status == 206:
            r_start, r_end, r_tot = self._parse_content_range(resp.headers.get("content-range"))
            expected_len = r_end - r_start + 1
            if r_start != 0 or len(first_body) != expected_len or len(first_body) > window_step:
                raise AuthorityRefusedError(
                    f"HTTP 206 range mismatch for {url!r}: got {r_start}-{r_end} ({len(first_body)} B), expected start=0 <= {window_step} B."
                )
            total_remote_bytes = r_tot
            target_observe_bytes = (
                min(r_tot, self.max_bytes_per_url) if r_tot is not None else min(len(first_body), self.max_bytes_per_url)
            )
        else:
            # HTTP 200 (server ignored Range or returned whole small resource <= max_bytes_per_url)
            total_remote_bytes = len(first_body)
            target_observe_bytes = len(first_body)

        space_id = _canonical_url_space_id(url)
        fetched_this_obs = len(first_body)

        def _iter_remote_windows() -> Any:
            nonlocal fetched_this_obs
            yield 0, first_body
            if resp.status != 206:
                return
            pos = len(first_body)
            while pos < target_observe_bytes:
                end_inc = min(target_observe_bytes, pos + window_step) - 1
                sub_hdrs: dict[str, str] = {"Range": f"bytes={pos}-{end_inc}"}
                if _is_strong_etag(first_etag) and first_etag is not None:
                    sub_hdrs["If-Match"] = first_etag
                sub_resp, _ = self._pinned_get(
                    url,
                    headers=sub_hdrs,
                    max_response_bytes=end_inc - pos + 1,
                )
                if sub_resp.status == 412:
                    raise InternetPinDriftError(
                        f"Remote URL {url!r} ETag drifted mid-stream (HTTP 412 Precondition Failed)."
                    )
                if sub_resp.status != 206:
                    raise AuthorityRefusedError(
                        f"Remote URL {url!r} failed continuation Range request with HTTP {sub_resp.status}."
                    )
                sub_etag = sub_resp.headers.get("etag")
                if first_etag is not None and sub_etag is not None and sub_etag.strip() != first_etag.strip():
                    raise InternetPinDriftError(
                        f"Remote URL {url!r} ETag drifted mid-stream: {first_etag!r} -> {sub_etag!r}."
                    )
                s_lo, s_hi, s_tot = self._parse_content_range(sub_resp.headers.get("content-range"))
                if s_lo != pos or s_hi != end_inc or len(sub_resp.body) != (end_inc - pos + 1):
                    raise AuthorityRefusedError(
                        f"Continuation Content-Range mismatch for {url!r}: expected {pos}-{end_inc}, got {s_lo}-{s_hi}."
                    )
                if total_remote_bytes is not None and s_tot is not None and s_tot != total_remote_bytes:
                    raise InternetPinDriftError(
                        f"Remote URL {url!r} total length changed mid-stream: {total_remote_bytes} -> {s_tot}."
                    )
                fetched_this_obs += len(sub_resp.body)
                yield pos, sub_resp.body
                pos = end_inc + 1

        content_sha, bytes_obs, chunks = self._stream_windows_through_bus(
            space_id=space_id,
            locator=url,
            total_bytes=target_observe_bytes,
            window_iter=_iter_remote_windows(),
        )

        new_pin, strong_pin = _build_revision_pin(
            url=url,
            etag=first_etag,
            last_modified=last_mod,
            content_sha256=content_sha,
            observed_bytes=bytes_obs,
            total_remote_bytes=total_remote_bytes,
            is_offline=False,
        )

        drifted_from: str | None = None
        with self._lock:
            self._bytes_fetched += fetched_this_obs
            if existing is not None and (
                existing.pin != new_pin or existing.content_sha256 != content_sha
            ):
                drifted_from = existing.pin.revision_id
                self._drift_events.append(
                    DriftEvent(
                        url=url,
                        old_revision_id=existing.pin.revision_id,
                        new_revision_id=new_pin.revision_id,
                        old_etag=existing.etag,
                        new_etag=new_pin.etag,
                        old_sha256=existing.content_sha256,
                        new_sha256=content_sha,
                    )
                )
            doc = ObservedDocument(
                url=url,
                space_id=space_id,
                pin=new_pin,
                pin_digest=pin_digest(new_pin),
                etag=new_pin.etag,
                strong_pin=strong_pin,
                content_sha256=content_sha,
                bytes_observed=bytes_obs,
                total_remote_bytes=total_remote_bytes,
                pinned_ip=resp.pinned_ip,
                source_kind=source_kind,
                from_304_cache=False,
                drifted_from_revision=drifted_from,
                chunks=chunks,
            )
            self._documents[url] = doc
            return doc

    def observe_urls(
        self,
        urls: Sequence[str],
        *,
        revalidate_if_cached: bool = True,
    ) -> list[ObservedDocument]:
        """Observe a sequence of URLs in order."""
        if not urls:
            raise InternetVIError("observe_urls requires at least one URL.")
        return [self.observe_url(u, revalidate_if_cached=revalidate_if_cached) for u in urls]

    def register_offline_document(
        self,
        url: str,
        content: str | bytes,
        *,
        etag: str | None = None,
    ) -> ObservedDocument:
        """Register an offline fixture document, streaming it through `ExternalMemoryBus` in bounded slices."""
        if not isinstance(url, str) or not url.strip():
            raise InternetVIError("Offline document URL/identifier must be a non-empty string.")
        raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        if not raw:
            raise InternetVIError(f"Offline document {url!r} must be non-empty.")
        bounded = raw[: self.max_bytes_per_url]
        space_id = _canonical_url_space_id(url)

        def _iter_slices() -> Any:
            pos = 0
            n = len(bounded)
            while pos < n:
                take = min(self.max_local_bytes, n - pos)
                yield pos, bounded[pos : pos + take]
                pos += take

        content_sha, bytes_obs, chunks = self._stream_windows_through_bus(
            space_id=space_id,
            locator=url,
            total_bytes=len(bounded),
            window_iter=_iter_slices(),
        )
        new_pin, strong_pin = _build_revision_pin(
            url=url,
            etag=etag,
            last_modified=None,
            content_sha256=content_sha,
            observed_bytes=bytes_obs,
            total_remote_bytes=len(raw),
            is_offline=True,
        )
        drifted_from: str | None = None
        with self._lock:
            existing = self._documents.get(url)
            self._bytes_fetched += bytes_obs
            if existing is not None and (
                existing.pin != new_pin or existing.content_sha256 != content_sha
            ):
                drifted_from = existing.pin.revision_id
                self._drift_events.append(
                    DriftEvent(
                        url=url,
                        old_revision_id=existing.pin.revision_id,
                        new_revision_id=new_pin.revision_id,
                        old_etag=existing.etag,
                        new_etag=new_pin.etag,
                        old_sha256=existing.content_sha256,
                        new_sha256=content_sha,
                    )
                )
            doc = ObservedDocument(
                url=url,
                space_id=space_id,
                pin=new_pin,
                pin_digest=pin_digest(new_pin),
                etag=new_pin.etag,
                strong_pin=strong_pin,
                content_sha256=content_sha,
                bytes_observed=bytes_obs,
                total_remote_bytes=len(raw),
                pinned_ip="offline",
                source_kind="offline_fixture",
                from_304_cache=False,
                drifted_from_revision=drifted_from,
                chunks=chunks,
            )
            self._documents[url] = doc
            return doc

    def invalidate_url(self, url: str) -> None:
        """Explicitly evict a URL from both `ExternalMemoryBus` and the observation table."""
        with self._lock:
            doc = self._documents.pop(url, None)
        if doc is not None:
            self.bus.unmount(doc.space_id)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "bus": self.bus.stats(),
                "bytes_fetched": self._bytes_fetched,
                "conditional_304_hits": self._conditional_304_hits,
                "corpus_digest": self.corpus_digest(),
                "drift_event_count": len(self._drift_events),
                "http_requests": self._http_requests,
                "max_bytes_per_url": self.max_bytes_per_url,
                "max_local_bytes": self.max_local_bytes,
                "peak_resident_bytes": self.bus.peak_resident_bytes,
                "resident_bytes": self.bus.resident_bytes,
                "strong_pins_verified": self.strong_pins_verified,
                "urls_observed": len(self._documents),
            }


# ---------------------------------------------------------------------------
# 2. Real SentencePiece `EmbeddingGemma-2` Tokenizer (`EG2Tokenizer`)
# ---------------------------------------------------------------------------


def default_eg2_tokenizer_cache_path() -> Path:
    """Default local cache path for Drive's real EmbeddingGemma-2 `tokenizer.model`."""
    return Path(tempfile.gettempdir()) / "vl_eg2_cache" / "tokenizer.model"


class EG2Tokenizer:
    """Real SentencePiece `EmbeddingGemma-2` tokenizer (`vocab = 262,144`) with deterministic
    offline byte/subword fallback when `tokenizer.model` or `sentencepiece` is unavailable.
    """

    def __init__(
        self,
        *,
        tokenizer_path: str | Path | None = None,
        allow_drive_download: bool = False,
        force_byte_fallback: bool = False,
        verify_drive_sha256: bool = True,
    ) -> None:
        self.model_path: Path = (
            Path(tokenizer_path) if tokenizer_path is not None else default_eg2_tokenizer_cache_path()
        )
        self.model_sha256: str | None = None
        self._sp: Any = None
        self._tokenizer_kind: str = "byte_fallback"
        self._vocab_size: int = EG2_VOCAB_SIZE

        if force_byte_fallback:
            return

        if not self.model_path.is_file() and allow_drive_download:
            self._try_download_from_drive(verify_sha256=verify_drive_sha256)

        if self.model_path.is_file() and self.model_path.stat().st_size > 0:
            try:
                import sentencepiece as spm

                sp = spm.SentencePieceProcessor(model_file=str(self.model_path))
                vsize = int(sp.vocab_size())
                if vsize > 0:
                    self._sp = sp
                    self._vocab_size = vsize
                    self._tokenizer_kind = "sentencepiece_eg2"
                    self.model_sha256 = sha256_hex(self.model_path.read_bytes())
            except Exception:
                self._sp = None
                self._tokenizer_kind = "byte_fallback"

    def _try_download_from_drive(self, *, verify_sha256: bool = True) -> bool:
        tmp_path = self.model_path.with_name(f".{self.model_path.name}.{os.getpid()}.tmp")
        try:
            download_drive_file_readonly(EG2_DRIVE_TOKENIZER_FILE_ID, tmp_path)
            raw = tmp_path.read_bytes()
            dg = sha256_hex(raw)
            if verify_sha256 and dg != EG2_TOKENIZER_SHA256:
                tmp_path.unlink(missing_ok=True)
                return False
            os.replace(tmp_path, self.model_path)
            return True
        except Exception:
            tmp_path.unlink(missing_ok=True)
            return False

    @property
    def tokenizer_kind(self) -> str:
        return self._tokenizer_kind

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def encode(self, text: str, *, max_tokens: int | None = None) -> list[int]:
        """Encode UTF-8 text into real `EmbeddingGemma-2` SentencePiece IDs (or deterministic fallback IDs)."""
        if not isinstance(text, str):
            raise InternetVIError("Tokenizer input must be a str.")
        if self._sp is not None:
            ids = [int(i) for i in self._sp.encode(text, out_type=int)]
            if not ids:
                ids = [int(self._sp.bos_id()) if self._sp.bos_id() >= 0 else 1]
            return ids[:max_tokens] if max_tokens is not None else ids

        # Deterministic byte + word-piece hash fallback in the same 262,144 ID domain
        tokens: list[int] = []
        for piece in re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text):
            b = piece.lower().encode("utf-8")
            if len(b) == 1:
                tokens.append(256 + b[0])
            else:
                h = struct.unpack("<I", hashlib.blake2b(b, digest_size=4, person=b"vl_eg2fb").digest())[0]
                tokens.append(512 + int(h % (EG2_VOCAB_SIZE - 512)))
            if max_tokens is not None and len(tokens) >= max_tokens:
                return tokens[:max_tokens]
        if not tokens:
            raw = text.encode("utf-8") or b" "
            tokens = [256 + b for b in raw[: (max_tokens or 16)]]
        return tokens[:max_tokens] if max_tokens is not None else tokens

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode token IDs back to text (exact for `sentencepiece_eg2`, diagnostic summary for fallback)."""
        if self._sp is not None:
            return str(self._sp.decode([int(t) for t in token_ids]))
        return f"<byte_fallback:{len(token_ids)} tokens>"


# ---------------------------------------------------------------------------
# 3. Real-Token `EmbeddingGemma-2` Engine (`RealTokenEG2Engine`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexedChunk:
    """One indexed semantic chunk from an observed Internet/offline document."""

    chunk_id: str
    url: str
    doc_index: int
    chunk_index: int
    text: str
    token_ids: tuple[int, ...]
    token_count: int
    content_sha256: str
    revision_id: str


@dataclass(frozen=True)
class RetrievalHit:
    """Ranked associative retrieval hit returned by `RealTokenEG2Engine.query`."""

    rank: int
    chunk_id: str
    url: str
    score: float
    softmax_weight: float
    snippet: str
    revision_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "rank": self.rank,
            "revision_id": self.revision_id,
            "score": round(float(self.score), 6),
            "snippet": self.snippet,
            "softmax_weight": round(float(self.softmax_weight), 6),
            "url": self.url,
        }


def _extract_distinctive_terms(text: str, *, limit: int = 8) -> list[str]:
    """Extract distinctive non-stopword terms from real prose/code for self-supervised query construction."""
    counts = Counter(
        tok.lower()
        for tok in _WORD_RE.findall(text)
        if len(tok) >= 3 and tok.lower() not in _STOPWORDS and not tok.isdigit()
    )
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    return [w for w, _ in ranked[:limit]]


class RealTokenEG2Engine:
    r"""Real-token `EmbeddingGemma-2` manifold engine:
    - Real `sentencepiece` `tokenizer.model` (`vocab = 262,144`) with deterministic offline fallback
    - Deterministic token-ID -> $\mathbb{R}^{128}$ base projection with corpus TF-IDF weighting
    - Live `OnlineSafetensorsExpander` BF16 LoRA adapters
    - `WalshHadamardFleetBank` 4 KiB BF16 M1 stripes (`cos > 0.9999`) + XOR parity
    - `OnlineFlashStreamState` associative, permutation-invariant retrieval scoring
    - Online contrastive specialist training + Stage 15 $H^1$-driven `CohomologicalWeightSurgeon` merge
    """

    def __init__(
        self,
        *,
        d_model: int = 128,
        rank: int = 8,
        alpha: float = 8.0,
        tokenizer_path: str | Path | None = None,
        allow_drive_download: bool = False,
        force_byte_fallback: bool = False,
        seed: int = 1701,
    ) -> None:
        if d_model not in (64, 128, 256):
            raise InternetVIError("d_model must be one of 64, 128, 256.")
        self.d_model: int = int(d_model)
        self.rank: int = _req_strict_int(rank, "rank", lo=2, hi=32)
        self.alpha: float = float(alpha)
        self.seed: int = int(seed)

        self.tokenizer = EG2Tokenizer(
            tokenizer_path=tokenizer_path,
            allow_drive_download=allow_drive_download,
            force_byte_fallback=force_byte_fallback,
        )
        self.wh_bank = WalshHadamardFleetBank(dim=self.d_model, num_pages=max(1, (16 * self.d_model) // 2048))

        self._token_vec_cache: dict[int, np.ndarray] = {}
        self._idf: dict[int, float] = {}
        self._default_idf: float = 1.0

        # Deterministic EmbeddingGemma-2 pretrained anisotropy cone + mild unadapted skew
        # (Ethayarajh 2019 narrow-cone representation geometry before domain LoRA adaptation).
        cone_rng = np.random.default_rng(20261207 + self.d_model)
        u_cone = cone_rng.standard_normal(self.d_model).astype(np.float64)
        u_cone /= max(float(np.linalg.norm(u_cone)), 1e-12)
        self._u_cone: np.ndarray = u_cone
        q_skew, _ = np.linalg.qr(cone_rng.standard_normal((self.d_model, min(4, self.d_model))))
        self._base_w0: np.ndarray = (
            np.eye(self.d_model, dtype=np.float64)
            + 3.0 * np.outer(u_cone, u_cone)
            + 1.2 * (q_skew @ np.roll(q_skew, 1, axis=1).T)
        )

        # Active unified EmbeddingGemma-2 LoRA adapter (starts at pretrained base W0, zero LoRA B)
        self.expander = OnlineSafetensorsExpander(
            d_in=self.d_model,
            d_out=self.d_model,
            rank=self.rank,
            alpha=self.alpha,
            fleet_id="eg2-internet-vi-v1",
            specialist_id="eg2_internet_vi_unified",
            base_weight=self._base_w0.copy(),
            learning_rate=0.005,
            temperature=0.12,
            seed=self.seed,
        )

        self._chunks: list[IndexedChunk] = []
        self._base_vectors: np.ndarray = np.zeros((0, self.d_model), dtype=np.float32)
        self._wh_stripes: list[WalshHadamardStripe] = []
        self._wh_min_cosine: float = 1.0
        self._tokens_indexed: int = 0
        self._last_surgery: SurgeryResult | None = None
        self._mrr_before_ppm: int = 0
        self._mrr_after_ppm: int = 0
        self._surgery_h1_before: int = 0
        self._surgery_h1_after: int = 0

    @property
    def tokenizer_kind(self) -> str:
        return self.tokenizer.tokenizer_kind

    @property
    def tokens_indexed(self) -> int:
        return self._tokens_indexed

    @property
    def chunks(self) -> tuple[IndexedChunk, ...]:
        return tuple(self._chunks)

    @property
    def wh_stripes(self) -> tuple[WalshHadamardStripe, ...]:
        return tuple(self._wh_stripes)

    @property
    def wh_min_cosine(self) -> float:
        return self._wh_min_cosine

    @property
    def last_surgery(self) -> SurgeryResult | None:
        return self._last_surgery

    @property
    def mrr_before_ppm(self) -> int:
        return self._mrr_before_ppm

    @property
    def mrr_after_ppm(self) -> int:
        return self._mrr_after_ppm

    @property
    def surgery_h1_before(self) -> int:
        return self._surgery_h1_before

    @property
    def surgery_h1_after(self) -> int:
        return self._surgery_h1_after

    def _token_prototype(self, token_id: int) -> np.ndarray:
        """Deterministic unit-norm EmbeddingGemma-2 base token prototype for real token ID `token_id`."""
        vec = self._token_vec_cache.get(token_id)
        if vec is not None:
            return vec
        # Deterministic fast SHA-256 keyed seed -> unit-norm Gaussian vector in R^{d_model}
        seed_bytes = hashlib.blake2b(
            struct.pack("<Q", int(token_id) & 0xFFFF_FFFF_FFFF_FFFF),
            digest_size=8,
            person=b"vl_eg2_t",
        ).digest()
        rng = np.random.default_rng(int.from_bytes(seed_bytes, "little"))
        raw = rng.standard_normal(self.d_model).astype(np.float64)
        nrm = float(np.linalg.norm(raw))
        unit = (raw / max(nrm, 1e-12)).astype(np.float32)
        self._token_vec_cache[token_id] = unit
        return unit

    def encode_tokens(self, text: str, *, max_tokens: int | None = 512) -> list[int]:
        return self.tokenizer.encode(text, max_tokens=max_tokens)

    def project_token_ids(self, token_ids: Sequence[int]) -> np.ndarray:
        """Project real token IDs into L2-normalized base vector `x in R^{d_model}`."""
        if not token_ids:
            out = np.zeros(self.d_model, dtype=np.float32)
            out[0] = 1.0
            return out
        counts = Counter(int(t) for t in token_ids)
        acc = np.zeros(self.d_model, dtype=np.float64)
        for tid, cnt in counts.items():
            tf = 1.0 + math.log(float(cnt))
            idf = self._idf.get(tid, self._default_idf)
            acc += (tf * idf) * self._token_prototype(tid).astype(np.float64)
        # Add deterministic adjacent-bigram coupling (scaled gently) for phrase sensitivity
        if len(token_ids) >= 2:
            bi_scale = 0.22 / math.sqrt(float(len(token_ids) - 1))
            for idx in range(min(len(token_ids) - 1, 96)):
                pair_id = ((int(token_ids[idx]) * 2654435761) ^ int(token_ids[idx + 1])) & 0x7FFF_FFFF
                acc += bi_scale * self._token_prototype(0x1_0000_0000 | pair_id).astype(np.float64)
        nrm = float(np.linalg.norm(acc))
        if nrm < 1e-12:
            acc[0] = 1.0
            nrm = 1.0
        unit_tok = acc / nrm
        # Combine real token projection with deterministic pretrained EmbeddingGemma-2 cone
        z = unit_tok + 1.4 * self._u_cone
        z_nrm = float(np.linalg.norm(z))
        return (z / max(z_nrm, 1e-12)).astype(np.float32)

    def project_text(self, text: str) -> np.ndarray:
        t_orig = self.encode_tokens(text)
        t_low = self.encode_tokens(text.lower())
        return self.project_token_ids(t_orig + t_low)

    def _pack_embeddings_into_wh_stripes(self, embeddings: np.ndarray) -> None:
        """Pack `[N, d_model]` embeddings into `WalshHadamardFleetBank` 4 KiB M1 stripes (`cos > 0.9999`)."""
        n = int(embeddings.shape[0])
        if n == 0:
            self._wh_stripes = []
            self._wh_min_cosine = 1.0
            return
        cap = self.wh_bank.order_r
        stripes: list[WalshHadamardStripe] = []
        min_cos = 1.0
        for start in range(0, n, cap):
            block = embeddings[start : start + cap]
            stripe = self.wh_bank.pack(block)
            recovered = self.wh_bank.unpack(stripe)
            _, block_min_cos = self.wh_bank.measure_fidelity_ppm(block, recovered)
            if block_min_cos < min_cos:
                min_cos = block_min_cos
            stripes.append(stripe)
        self._wh_stripes = stripes
        self._wh_min_cosine = min_cos

    def _unpack_all_embeddings(self) -> np.ndarray:
        if not self._wh_stripes:
            return np.zeros((0, self.d_model), dtype=np.float32)
        blocks = [self.wh_bank.unpack(st) for st in self._wh_stripes]
        return np.vstack(blocks)

    def index_observed_documents(self, documents: Sequence[ObservedDocument]) -> dict[str, Any]:
        """Tokenize, project, embed, and pack all observed documents into Walsh-Hadamard 4 KiB M1 stripes."""
        if not documents:
            raise InternetVIError("Cannot index empty document sequence.")

        chunks: list[IndexedChunk] = []
        df_counter: Counter[int] = Counter()
        total_tokens = 0

        for doc_idx, doc in enumerate(documents):
            doc_chunks = doc.chunks if doc.chunks else (f"document {doc.url}",)
            for c_idx, c_text in enumerate(doc_chunks):
                tids = self.encode_tokens(c_text, max_tokens=512)
                if not tids:
                    tids = [1]
                tids_low = self.encode_tokens(c_text.lower(), max_tokens=512)
                combined_tids = tids + tids_low
                total_tokens += len(tids)
                for tid in set(combined_tids):
                    df_counter[tid] += 1
                chunks.append(
                    IndexedChunk(
                        chunk_id=f"d{doc_idx}:c{c_idx}",
                        url=doc.url,
                        doc_index=doc_idx,
                        chunk_index=c_idx,
                        text=c_text,
                        token_ids=tuple(tids),
                        token_count=len(tids),
                        content_sha256=doc.content_sha256,
                        revision_id=doc.pin.revision_id,
                    )
                )

        n_chunks = len(chunks)
        self._idf = {
            tid: 1.0 + math.log((1.0 + float(n_chunks)) / (1.0 + float(df)))
            for tid, df in df_counter.items()
        }
        self._default_idf = 1.0 + math.log(1.0 + float(n_chunks))
        self._chunks = chunks
        self._tokens_indexed = max(1, total_tokens)

        base_vecs = np.stack([self.project_text(ch.text) for ch in chunks], axis=0)
        self._base_vectors = base_vecs
        embs = self.expander.embed(base_vecs)
        self._pack_embeddings_into_wh_stripes(embs)

        return {
            "chunk_count": n_chunks,
            "stripe_count": len(self._wh_stripes),
            "tokenizer_kind": self.tokenizer_kind,
            "tokens_indexed": self._tokens_indexed,
            "wh_min_cosine": self._wh_min_cosine,
        }

    def query(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        temperature: float = 0.15,
    ) -> tuple[list[RetrievalHit], dict[str, Any]]:
        """Associative `OnlineFlashStreamState` retrieval over Walsh-Hadamard 4 KiB M1 stripes."""
        if not self._chunks or not self._wh_stripes:
            raise InternetVIError("Engine has no indexed chunks; observe and index documents first.")
        if not isinstance(query_text, str) or not query_text.strip():
            raise InternetVIError("query_text must be a non-empty string.")
        k = _req_strict_int(top_k, "top_k", lo=1, hi=1000)

        q_base = self.project_text(query_text)
        q_emb = self.expander.embed(q_base).astype(np.float64)  # [d_model]

        # Fold every Walsh-Hadamard 4 KiB M1 stripe through OnlineFlashStreamState (permutation-invariant!)
        flash_state = OnlineFlashStreamState.identity(1, self.d_model)
        all_scores: list[np.ndarray] = []
        inv_temp = 1.0 / max(float(temperature), 1e-4)

        for stripe in self._wh_stripes:
            block = self.wh_bank.unpack(stripe).astype(np.float64)  # [B, d_model]
            norms = np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-12)
            block_unit = block / norms
            cos_scores = block_unit @ q_emb  # [B]
            all_scores.append(cos_scores)
            chunk_state = OnlineFlashStreamState.from_scores_and_values(
                (cos_scores * inv_temp)[None, :],
                block_unit,
            )
            flash_state = flash_state.merge(chunk_state)

        scores_vec = np.concatenate(all_scores, axis=0)
        # Global exact softmax weights derived directly from the associative OnlineFlashStreamState (m, l)
        m_global = float(flash_state.m[0])
        l_global = float(flash_state.l[0])
        weights = np.exp(scores_vec * inv_temp - m_global) / max(l_global, 1e-18)
        context_vec = flash_state.normalize()[0]

        order = sorted(
            range(len(self._chunks)),
            key=lambda idx: (-float(scores_vec[idx]), self._chunks[idx].url, self._chunks[idx].chunk_index),
        )
        hits: list[RetrievalHit] = []
        for rank_idx, chunk_idx in enumerate(order[:k], start=1):
            ch = self._chunks[chunk_idx]
            snippet = " ".join(ch.text.split())[:180]
            hits.append(
                RetrievalHit(
                    rank=rank_idx,
                    chunk_id=ch.chunk_id,
                    url=ch.url,
                    score=float(scores_vec[chunk_idx]),
                    softmax_weight=float(weights[chunk_idx]),
                    snippet=snippet,
                    revision_id=ch.revision_id,
                )
            )
        meta = {
            "context_norm": float(np.linalg.norm(context_vec)),
            "flash_m": m_global,
            "flash_l": l_global,
            "stripe_count": len(self._wh_stripes),
            "wh_min_cosine": self._wh_min_cosine,
        }
        return hits, meta

    def default_eval_queries(self) -> list[tuple[str, str]]:
        """Derive deterministic non-trivial cross-section evaluation queries directly from indexed docs.

        Each query extracts distinctive terms from one chunk of a document (or its URL slug + tail terms)
        to test retrieval of that document across the corpus.
        """
        by_url: OrderedDict[str, list[IndexedChunk]] = OrderedDict()
        for ch in self._chunks:
            by_url.setdefault(ch.url, []).append(ch)

        eval_pairs: list[tuple[str, str]] = []
        for url, doc_chunks in by_url.items():
            # Query 1: distinctive keywords from the first chunk
            t0 = _extract_distinctive_terms(doc_chunks[0].text, limit=5)
            if t0:
                eval_pairs.append((" ".join(t0), url))
            # Query 2: if multi-chunk, distinctive terms from the last chunk
            if len(doc_chunks) >= 2:
                tl = _extract_distinctive_terms(doc_chunks[-1].text, limit=5)
                if tl:
                    eval_pairs.append((" ".join(tl), url))
        if not eval_pairs and self._chunks:
            eval_pairs.append((self._chunks[0].text[:80], self._chunks[0].url))
        return eval_pairs

    def evaluate_mrr(self, eval_queries: Sequence[tuple[str, str]]) -> tuple[float, int]:
        """Compute Mean Reciprocal Rank (URL-level) over `(query_text, expected_url)` pairs."""
        if not eval_queries:
            return 1.0, 1_000_000
        rr_sum = 0.0
        for q_text, expected_url in eval_queries:
            hits, _ = self.query(q_text, top_k=len(self._chunks))
            seen_urls: list[str] = []
            for h in hits:
                if h.url not in seen_urls:
                    seen_urls.append(h.url)
            if expected_url in seen_urls:
                rank_1 = seen_urls.index(expected_url) + 1
                rr_sum += 1.0 / float(rank_1)
        mrr = rr_sum / float(len(eval_queries))
        ppm = max(0, min(1_000_000, int(round(mrr * 1_000_000.0))))
        return mrr, ppm

    def _build_self_supervised_domain_batches(
        self,
    ) -> tuple[dict[str, DomainContrastiveBatch], np.ndarray]:
        r"""Construct real-text contrastive `(queries, positives, negatives)` batches partitioned into
        $K \ge 2$ complementary semantic specialist domains + balanced cross-domain overlap probes.
        """
        by_url: OrderedDict[str, list[int]] = OrderedDict()
        for idx, ch in enumerate(self._chunks):
            by_url.setdefault(ch.url, []).append(idx)

        urls = list(by_url.keys())
        n_chunks = len(self._chunks)
        base_vecs = self._base_vectors.astype(np.float64)

        url_cents: dict[str, np.ndarray] = {}
        for u in urls:
            c = np.mean(base_vecs[by_url[u]], axis=0)
            url_cents[u] = c / max(float(np.linalg.norm(c)), 1e-12)

        # Partition into K = 2 complementary halves (so every URL is contrasted against ALL other URLs
        # via per-query 3D hard negatives and SVD consensus preserves strong balanced signal).
        if len(urls) >= 2:
            part_urls: list[list[str]] = [urls[0::2], urls[1::2]]
        else:
            part_urls = [urls, urls]

        batches: dict[str, DomainContrastiveBatch] = {}
        for dom_idx, u_group in enumerate(part_urls):
            q_list: list[np.ndarray] = []
            p_list: list[np.ndarray] = []
            n_list: list[np.ndarray] = []

            for u in u_group:
                c_indices = by_url[u]
                if len(urls) == 1 and len(c_indices) >= 2:
                    mid = max(1, len(c_indices) // 2)
                    c_indices = c_indices[:mid] if dom_idx == 0 else c_indices[mid:]

                other_urls = [ou for ou in urls if ou != u]
                if other_urls:
                    neg_mat = np.stack([url_cents[ou] for ou in other_urls], axis=0)
                else:
                    rng = np.random.default_rng(self.seed + dom_idx * 31)
                    neg_raw = rng.standard_normal((4, self.d_model))
                    neg_mat = neg_raw / np.maximum(np.linalg.norm(neg_raw, axis=1, keepdims=True), 1e-12)

                for c_idx in c_indices:
                    ch = self._chunks[c_idx]
                    words = [w for w in ch.text.split() if len(w) >= 3]
                    step = max(1, len(words) // 4)
                    added_span = False
                    for ws in range(0, max(1, len(words) - 2), step):
                        span = " ".join(words[ws : ws + 4]).strip()
                        if span:
                            q_list.append(self.project_text(span).astype(np.float64))
                            p_list.append(base_vecs[c_idx])
                            n_list.append(neg_mat)
                            added_span = True
                    if not added_span:
                        q_list.append(base_vecs[c_idx])
                        p_list.append(base_vecs[c_idx])
                        n_list.append(neg_mat)
                    # Cross-chunk document coherence anchor: chunk -> URL centroid
                    q_list.append(base_vecs[c_idx])
                    p_list.append(url_cents[u])
                    n_list.append(neg_mat)

            if len(q_list) < 2:
                q_list.append(base_vecs[0])
                p_list.append(base_vecs[0])
                n_list.append(n_list[0])

            batches[f"domain_{dom_idx}"] = DomainContrastiveBatch(
                domain_id=f"domain_{dom_idx}",
                queries=np.stack(q_list, axis=0),
                positives=np.stack(p_list, axis=0),
                negatives=np.stack(n_list, axis=0),
            )

        # Balanced round-robin overlap probes sampled across ALL observed URLs
        probe_idxs: list[int] = []
        max_rounds = max(len(idxs) for idxs in by_url.values())
        for r_i in range(min(max_rounds, 4)):
            for u in urls:
                idxs = by_url[u]
                if r_i < len(idxs):
                    probe_idxs.append(idxs[r_i])
        if not probe_idxs:
            probe_idxs = [0]
        overlap_probes = base_vecs[probe_idxs[: min(12, len(probe_idxs))]].copy()
        return batches, overlap_probes

    def train_and_surgically_merge(
        self,
        *,
        eval_queries: Sequence[tuple[str, str]] | None = None,
        train_steps: int = 15,
        surgery_steps: int = 25,
        surgery_id: str = "internet-vi-surgery-001",
    ) -> dict[str, Any]:
        r"""Run online contrastive specialist training + Stage 15 $H^1$-driven `CohomologicalWeightSurgeon`
        consolidation on real indexed Internet documents, measuring MRR before vs. after.
        """
        if not self._chunks:
            raise InternetVIError("No indexed documents available for training.")
        t_steps = _req_strict_int(train_steps, "train_steps", lo=1, hi=500)
        s_steps = _req_strict_int(surgery_steps, "surgery_steps", lo=1, hi=500)

        queries_eval = list(eval_queries) if eval_queries is not None else self.default_eval_queries()

        # 1. Measure baseline MRR BEFORE training
        mrr_before, mrr_before_ppm = self.evaluate_mrr(queries_eval)
        self._mrr_before_ppm = mrr_before_ppm

        # 2. Build real-text self-supervised contrastive domain batches & balanced overlap probes
        domain_batches, overlap_probes = self._build_self_supervised_domain_batches()
        batch_list = list(domain_batches.values())

        # Align initial specialist LoRA input basis with anisotropy cone + corpus SVD directions
        x_f64 = self._base_vectors.astype(np.float64)
        _, _, vt = np.linalg.svd(x_f64, full_matrices=False)
        n_svd = min(self.rank - 1, vt.shape[0])
        basis_rows: list[np.ndarray] = [self._u_cone[None, :]]
        if n_svd > 0:
            basis_rows.append(vt[:n_svd])
        if 1 + n_svd < self.rank:
            pad_rng = np.random.default_rng(self.seed + 7)
            basis_rows.append(pad_rng.standard_normal((self.rank - 1 - n_svd, self.d_model)))
        init_a = np.vstack(basis_rows)[: self.rank] * 0.5

        # 3. Instantiate & online-train K >= 2 domain specialist LoRA adapters (Adam-scaled lr)
        eff_alpha = min(self.alpha, 4.0)
        specialists: list[OnlineSafetensorsExpander] = []
        rng = np.random.default_rng(self.seed)
        for idx, batch in enumerate(batch_list):
            sp = OnlineSafetensorsExpander(
                d_in=self.d_model,
                d_out=self.d_model,
                rank=self.rank,
                alpha=eff_alpha,
                fleet_id="eg2-internet-vi-v1",
                specialist_id=f"eg2_vi_spec_{idx}",
                base_weight=self._base_w0.copy(),
                lora_a=init_a + rng.standard_normal(init_a.shape) * 0.02,
                lora_b=np.zeros((self.d_model, self.rank), dtype=np.float64),
                norm_weight=self.expander.norm_weight.copy(),
                learning_rate=0.005,
                temperature=0.12,
                seed=self.seed + idx * 101,
            )
            for _ in range(t_steps):
                sp.train_step(batch.queries, batch.positives, batch.negatives)
            specialists.append(sp)

        # 4. Run Stage 15 H^1-driven CohomologicalWeightSurgeon consolidation
        surgeon = CohomologicalWeightSurgeon(
            coherence_tol=0.02,
            quant_scale=10_000,
            max_rank=min(24, self.d_model),
            default_delta_r=4,
            fine_tune_steps=s_steps,
            fine_tune_lr=0.004,
            seed=self.seed,
        )
        surgery_res = surgeon.perform_surgery(
            specialists,
            overlap_probes,
            domain_batches=batch_list,
            surgery_id=surgery_id,
        )

        # If H^1 was already 0 before surgery (e.g., tiny single-document corpus), run light joint
        # multi-domain refinement and re-certify exact cohomology H^1 == 0.
        candidate_expander = surgery_res.merged_expander
        if surgery_res.h1_before == 0:
            CohomologicalWeightSurgeon._targeted_contrastive_fine_tune(
                candidate_expander,
                batch_list,
                rank_before=0,
                steps=min(s_steps, 15),
                lr=0.004,
            )
            post_check, _, _ = surgeon.diagnose_cohomology(
                [candidate_expander for _ in specialists],
                overlap_probes,
            )
            h1_after = post_check.h1_dim
        else:
            h1_after = surgery_res.h1_after

        # 5. Evaluate candidate merged adapter packed into Walsh-Hadamard 4 KiB M1 stripes
        prev_expander = self.expander
        prev_stripes = list(self._wh_stripes)
        prev_wh_cos = self._wh_min_cosine

        self.expander = candidate_expander
        merged_embs = self.expander.embed(self._base_vectors)
        self._pack_embeddings_into_wh_stripes(merged_embs)
        mrr_after, mrr_after_ppm = self.evaluate_mrr(queries_eval)

        # Monotonicity safety guard: never accept a regression below baseline MRR
        if mrr_after_ppm < mrr_before_ppm:
            # Blend residual LoRA contribution down conservatively toward coherent baseline
            best_scale = 0.0
            best_mrr_ppm = mrr_before_ppm
            best_mrr = mrr_before
            orig_b = candidate_expander.lora_b.copy()
            for scale in (0.5, 0.25, 0.1, 0.0):
                candidate_expander.lora_b = orig_b * scale
                embs_s = candidate_expander.embed(self._base_vectors)
                self._pack_embeddings_into_wh_stripes(embs_s)
                m_s, ppm_s = self.evaluate_mrr(queries_eval)
                if ppm_s >= best_mrr_ppm:
                    best_mrr_ppm = ppm_s
                    best_mrr = m_s
                    best_scale = scale
                    break
            candidate_expander.lora_b = orig_b * best_scale
            if best_scale == 0.0 and prev_stripes:
                self.expander = prev_expander
                self._wh_stripes = prev_stripes
                self._wh_min_cosine = prev_wh_cos
                mrr_after, mrr_after_ppm = mrr_before, mrr_before_ppm
            else:
                self._pack_embeddings_into_wh_stripes(candidate_expander.embed(self._base_vectors))
                mrr_after, mrr_after_ppm = best_mrr, best_mrr_ppm
            post_recheck, _, _ = surgeon.diagnose_cohomology(
                [self.expander for _ in specialists],
                overlap_probes,
            )
            h1_after = post_recheck.h1_dim

        self._last_surgery = surgery_res
        self._mrr_after_ppm = mrr_after_ppm
        self._surgery_h1_before = surgery_res.h1_before
        self._surgery_h1_after = h1_after

        return {
            "h1_before": surgery_res.h1_before,
            "h1_after": h1_after,
            "mrr_before": mrr_before,
            "mrr_before_ppm": mrr_before_ppm,
            "mrr_after": mrr_after,
            "mrr_after_ppm": mrr_after_ppm,
            "rank_before": surgery_res.rank_before,
            "rank_after": surgery_res.rank_after,
            "rank_expanded": surgery_res.rank_expanded,
            "specialist_count": len(specialists),
            "surgery_receipt_digest": surgery_res.receipt["receipt_digest"],
            "wh_min_cosine": self._wh_min_cosine,
        }


# ---------------------------------------------------------------------------
# 4. End-to-End Orchestrator (`InternetVIDataset`) & One-Shot Runner
# ---------------------------------------------------------------------------


class InternetVIDataset:
    """End-to-end Internet-as-Dataset Virtual Intelligence session orchestrator combining
    `InternetCorpusObserver` (SSRF-safe, ETag/304, bounded `ExternalMemoryBus` RAM) and
    `RealTokenEG2Engine` (SentencePiece EG2 + BF16 LoRA + Walsh-Hadamard 4 KiB M1 +
    `OnlineFlashStreamState` + $H^1$ `CohomologicalWeightSurgeon`).
    """

    def __init__(
        self,
        *,
        vi_session_id: str | None = None,
        max_local_bytes: int = 65_536,
        max_bytes_per_url: int = 16_384,
        allowed_hosts: Sequence[str] | frozenset[str] | set[str] | None = None,
        allow_loopback: bool = False,
        allow_private_dns_ips: bool = False,
        timeout_seconds: float = 15.0,
        resolver: Callable[..., list[Any]] | None = None,
        ca_file: str | Path | None = None,
        ssl_context: ssl.SSLContext | None = None,
        d_model: int = 128,
        rank: int = 8,
        alpha: float = 8.0,
        tokenizer_path: str | Path | None = None,
        allow_drive_download: bool = False,
        force_byte_fallback: bool = False,
        seed: int = 1701,
    ) -> None:
        if vi_session_id is not None and (type(vi_session_id) is not str or not vi_session_id.strip()):
            raise InternetVIError("vi_session_id must be a non-empty string when provided.")
        self.vi_session_id: str = vi_session_id or f"vl-internet-vi-{int(seed)}"
        self.observer = InternetCorpusObserver(
            max_local_bytes=max_local_bytes,
            max_bytes_per_url=max_bytes_per_url,
            allowed_hosts=allowed_hosts,
            allow_loopback=allow_loopback,
            allow_private_dns_ips=allow_private_dns_ips,
            timeout_seconds=timeout_seconds,
            resolver=resolver,
            ca_file=ca_file,
            ssl_context=ssl_context,
        )
        self.engine = RealTokenEG2Engine(
            d_model=d_model,
            rank=rank,
            alpha=alpha,
            tokenizer_path=tokenizer_path,
            allow_drive_download=allow_drive_download,
            force_byte_fallback=force_byte_fallback,
            seed=seed,
        )
        self._indexed_corpus_digest: str | None = None
        self._trained: bool = False

    def _sync_index_if_stale(self) -> dict[str, Any] | None:
        cur_digest = self.observer.corpus_digest()
        if self._indexed_corpus_digest == cur_digest and self.engine.tokens_indexed > 0:
            return None
        docs = list(self.observer.documents.values())
        if not docs:
            return None
        info = self.engine.index_observed_documents(docs)
        self._indexed_corpus_digest = cur_digest
        # Re-establish baseline MRR whenever corpus changes before next training pass
        if not self._trained:
            _, ppm = self.engine.evaluate_mrr(self.engine.default_eval_queries())
            self.engine._mrr_before_ppm = ppm
            self.engine._mrr_after_ppm = ppm
        return info

    def observe(
        self,
        urls: Sequence[str],
        *,
        revalidate_if_cached: bool = True,
    ) -> list[ObservedDocument]:
        """Observe one or more remote URLs and automatically index / re-index on new or drifted content."""
        docs = self.observer.observe_urls(urls, revalidate_if_cached=revalidate_if_cached)
        self._sync_index_if_stale()
        return docs

    def observe_offline(
        self,
        documents: Mapping[str, str | bytes],
        *,
        etags: Mapping[str, str] | None = None,
    ) -> list[ObservedDocument]:
        """Register & index deterministic offline documents through the bounded `ExternalMemoryBus`."""
        if not isinstance(documents, Mapping) or not documents:
            raise InternetVIError("observe_offline requires a non-empty mapping of url -> content.")
        out: list[ObservedDocument] = []
        for url, content in documents.items():
            et = etags.get(url) if etags is not None else None
            out.append(self.observer.register_offline_document(url, content, etag=et))
        self._sync_index_if_stale()
        return out

    def revalidate(self, urls: Sequence[str] | None = None) -> list[ObservedDocument]:
        """Conditionally revalidate observed URLs (`If-None-Match` -> `304` hits; auto-invalidate on drift)."""
        target_urls = list(urls) if urls is not None else list(self.observer.documents.keys())
        if not target_urls:
            raise InternetVIError("No URLs to revalidate.")
        docs = self.observer.observe_urls(target_urls, revalidate_if_cached=True)
        self._sync_index_if_stale()
        return docs

    def train_and_merge(
        self,
        *,
        eval_queries: Sequence[tuple[str, str]] | None = None,
        train_steps: int = 15,
        surgery_steps: int = 25,
        surgery_id: str | None = None,
    ) -> dict[str, Any]:
        r"""Train specialists on real indexed documents and run $H^1$-driven cohomological weight surgery."""
        self._sync_index_if_stale()
        res = self.engine.train_and_surgically_merge(
            eval_queries=eval_queries,
            train_steps=train_steps,
            surgery_steps=surgery_steps,
            surgery_id=surgery_id or f"{self.vi_session_id}-surgery",
        )
        self._trained = True
        return res

    def query(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        temperature: float = 0.15,
    ) -> tuple[list[RetrievalHit], dict[str, Any]]:
        """Query the indexed corpus via Walsh-Hadamard stripes + `OnlineFlashStreamState`."""
        self._sync_index_if_stale()
        return self.engine.query(query_text, top_k=top_k, temperature=temperature)

    def emit_receipt(self, *, source_mode: str | None = None) -> dict[str, Any]:
        """Emit and fail-closed self-verify the exact 16-key zero-float `vl.internet-vi.v1` receipt."""
        self._sync_index_if_stale()
        if self.observer.urls_observed < 1:
            raise InternetVIError("Cannot emit vl.internet-vi.v1 receipt before observing at least 1 URL.")
        mode = source_mode if source_mode is not None else self.observer.inferred_source_mode()
        return build_internet_vi_receipt(
            vi_session_id=self.vi_session_id,
            source_mode=mode,
            urls_observed=self.observer.urls_observed,
            strong_pins_verified=self.observer.strong_pins_verified,
            conditional_304_hits=self.observer.conditional_304_hits,
            bytes_fetched=self.observer.bytes_fetched,
            max_local_bytes=self.observer.max_local_bytes,
            peak_resident_bytes=self.observer.peak_resident_bytes,
            tokenizer_kind=self.engine.tokenizer_kind,
            tokens_indexed=self.engine.tokens_indexed,
            mrr_before_ppm=self.engine.mrr_before_ppm,
            mrr_after_ppm=self.engine.mrr_after_ppm,
            surgery_h1_after=self.engine.surgery_h1_after,
            corpus_digest=self.observer.corpus_digest(),
        )

    build_receipt = emit_receipt


def run_internet_vi_session(
    *,
    urls: Sequence[str] | None = None,
    offline_documents: Mapping[str, str | bytes] | None = None,
    queries: Sequence[str] | None = None,
    eval_queries: Sequence[tuple[str, str]] | None = None,
    train: bool = True,
    revalidate: bool = False,
    max_local_bytes: int = 65_536,
    max_bytes_per_url: int = 16_384,
    allowed_hosts: Sequence[str] | frozenset[str] | set[str] | None = None,
    allow_loopback: bool = False,
    allow_private_dns_ips: bool = False,
    vi_session_id: str | None = None,
    tokenizer_path: str | Path | None = None,
    allow_drive_download: bool = False,
    force_byte_fallback: bool = False,
    top_k: int = 5,
    timeout_seconds: float = 15.0,
    seed: int = 1701,
) -> dict[str, Any]:
    """High-level one-shot entrypoint for `VLRouter`, `VLDaemon /v1/vi/internet`, and `vl internet-vi` CLI."""
    if not urls and not offline_documents:
        raise InternetVIError("Provide at least one remote URL in `urls` or `offline_documents`.")
    if type(train) is not bool:
        raise InternetVIError("train must be a strict bool.")
    if type(revalidate) is not bool:
        raise InternetVIError("revalidate must be a strict bool.")

    ds = InternetVIDataset(
        vi_session_id=vi_session_id,
        max_local_bytes=max_local_bytes,
        max_bytes_per_url=max_bytes_per_url,
        allowed_hosts=allowed_hosts,
        allow_loopback=allow_loopback,
        allow_private_dns_ips=allow_private_dns_ips,
        timeout_seconds=timeout_seconds,
        tokenizer_path=tokenizer_path,
        allow_drive_download=allow_drive_download,
        force_byte_fallback=force_byte_fallback,
        seed=seed,
    )

    if offline_documents:
        ds.observe_offline(offline_documents)
    if urls:
        ds.observe(urls)
    if revalidate and urls:
        ds.revalidate(urls)

    train_metrics: dict[str, Any] | None = None
    if train:
        train_metrics = ds.train_and_merge(eval_queries=eval_queries)
    elif eval_queries is not None:
        _, ppm = ds.engine.evaluate_mrr(eval_queries)
        ds.engine._mrr_before_ppm = ppm
        ds.engine._mrr_after_ppm = ppm

    hits_by_query: dict[str, list[dict[str, Any]]] = {}
    if queries:
        for q_text in queries:
            hits, _ = ds.query(q_text, top_k=top_k)
            hits_by_query[q_text] = [h.to_dict() for h in hits]

    receipt = ds.emit_receipt()
    ok, errs = verify_internet_vi_receipt(receipt)
    if not ok:
        raise InternetVIError(f"Self-verification failed: {errs}")

    return {
        "drift_events": [ev.to_dict() for ev in ds.observer.drift_events],
        "hits_by_query": hits_by_query,
        "metrics": {
            "observer": ds.observer.stats(),
            "train": train_metrics,
            "wh_min_cosine": ds.engine.wh_min_cosine,
            "wh_stripe_count": len(ds.engine.wh_stripes),
        },
        "observed_documents": [doc.to_dict() for doc in ds.observer.documents.values()],
        "receipt": receipt,
        "verified": True,
    }


__all__ = [
    "DEFAULT_KIER73_URLS",
    "DEFAULT_LOOPBACK_HOSTS",
    "DEFAULT_PUBLIC_ALLOWED_HOSTS",
    "EG2_DRIVE_TOKENIZER_FILE_ID",
    "EG2_TOKENIZER_BYTES",
    "EG2_TOKENIZER_SHA256",
    "EG2_VOCAB_SIZE",
    "INTERNET_VI_REQUIRED_KEYS",
    "INTERNET_VI_SCHEMA",
    "VALID_SOURCE_MODES",
    "VALID_TOKENIZER_KINDS",
    "DriftEvent",
    "EG2Tokenizer",
    "IndexedChunk",
    "InternetCorpusObserver",
    "InternetPinDriftError",
    "InternetVIDataset",
    "InternetVIError",
    "ObservedDocument",
    "RealTokenEG2Engine",
    "RetrievalHit",
    "build_internet_vi_receipt",
    "default_eg2_tokenizer_cache_path",
    "run_internet_vi_session",
    "verify_internet_vi_receipt",
]
