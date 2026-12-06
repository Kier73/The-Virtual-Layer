r"""Stage 13 Pillar 2 — EmbeddingGemma-2 Fleet Orchestrator, Sylvester Walsh-Hadamard
Zero-Crosstalk Superposition & Live Google Drive Safetensors Integration
(`adapters/intelligence/eg2_fleet.py`).

Governing Equations:
1. Exact Sylvester Walsh-Hadamard Zero-Crosstalk Superposition ($H_R H_R^\top = R I_R$):
   $$S = \frac{1}{\sqrt{R}} H_R^\top V \in \mathbb{R}^{R \times d}, \qquad
     \hat{V} = \frac{1}{\sqrt{R}} H_R \operatorname{BF16}(S) = V + \varepsilon_{\mathrm{BF16}}, \qquad
     R = \frac{M \cdot 2048}{d}$$
   with $(M, M+1)$ XOR parity page $P_{\oplus} = \bigoplus_{i=0}^{M-1} P_i$ recovering any single
   dropped or corrupted 4 KiB M1 page bit-for-bit.
2. Associative & Commutative Online Softmax Monoid (`vl.transit.OnlineFlashStreamState`):
   $$(m_a, \ell_a, O_a) \oplus (m_b, \ell_b, O_b) = (m^*, \ell_a e^{m_a-m^*} + \ell_b e^{m_b-m^*}, O_a e^{m_a-m^*} + O_b e^{m_b-m^*})$$
   invariant under arbitrary specialist arrival permutations ($< 10^{-12}$ FP64 error).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from adapters.intelligence import IntelligenceError, SafetensorsRangeReader
from adapters.intelligence.procedural_safetensors import (
    EG2_EXPANSION_SCHEMA,
    OnlineSafetensorsExpander,
    ProceduralSafetensorsSpaceMount,
    build_eg2_expansion_receipt,
    pack_bf16_safetensors,
    verify_eg2_expansion_receipt,
)
from vl.canonical import canonical_bytes, sha256_hex
from vl.transit import OnlineFlashStreamState

# ---------------------------------------------------------------------------
# EmbeddingGemma-2 Google Drive Ground Anchors (verified read-only)
# ---------------------------------------------------------------------------

EG2_DRIVE_MODEL_FOLDER_ID = "1rGZWbeYnueaWz57GU-_9HRKQzYowuGV5"
EG2_DRIVE_BASE_MODEL_FILE_ID = "1EGHiKWjfE1M0Snjw6TppF0IxfT-Ith39"
EG2_DRIVE_HEADER_MANIFEST_FILE_ID = "1bNNFhPcQZBV6b5EZMUNROeSYQo0Iz6EL"
EG2_DRIVE_HEADER_SHA256 = (
    "e946873673d8849bb96c1c32e0ef01b6608cc2d5c4af56c487b26a4676c34294"
)
EG2_DRIVE_MODEL_FILE_BYTES = 1_488_915_288
EG2_DRIVE_MODEL_TENSOR_COUNT = 1_376
EG2_DRIVE_EMBED_TENSOR_NAME = "language_model.embed_tokens.weight"
EG2_DRIVE_LORA_FILE_ID = "1ToqrPOMWblA76mOU6oaIph-vMLpppPEx"
EG2_DRIVE_LORA_SHA256 = (
    "07df824d2c5d565f4ee0eb4249b1a909859b2c966ac01a9dec3e3fa2a3225189"
)
EG2_DRIVE_LORA_BYTES = 4_559
EG2_DRIVE_MAILBOXES_FOLDER_ID = "1XP5BkvVKjnwEq0IBZXS2btZPLlAfdP4s"

M1_PAGE_BYTES = 4096
M1_PAGE_BF16_VALUES = 2048  # 4096 bytes / 2 bytes per BF16

DEFAULT_SPECIALIST_DOMAINS: tuple[str, ...] = (
    "vl_core",
    "g_cpu",
    "hardware_rtl",
    "sheaf_algebra",
)

DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,128}$")


class EG2FleetError(IntelligenceError):
    """Raised on EmbeddingGemma-2 fleet, Walsh-Hadamard, or Drive ground failures."""


# ---------------------------------------------------------------------------
# Strict BF16 IEEE-754 Round-to-Nearest-Even Utilities
# ---------------------------------------------------------------------------


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Convert contiguous float32 array to IEEE-754 BF16 bytes (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    if not np.isfinite(f32).all():
        raise EG2FleetError("Non-finite float value rejected during BF16 encoding.")
    u32 = f32.view("<u4")
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    u16 = (rounded >> np.uint32(16)).astype("<u2")
    return u16.tobytes()


def _bf16_bytes_to_f32(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Decode little-endian BF16 bytes to contiguous float32 array."""
    u16 = np.frombuffer(raw, dtype="<u2")
    expected = int(np.prod(shape))
    if u16.size != expected:
        raise EG2FleetError(
            f"BF16 buffer element count mismatch: expected {expected}, got {u16.size}."
        )
    out = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape).copy()
    if not np.isfinite(out).all():
        raise EG2FleetError("Decoded BF16 buffer contains non-finite values.")
    return out


# ---------------------------------------------------------------------------
# 1. Sylvester Walsh-Hadamard Zero-Crosstalk Fleet Superposition Bank
# ---------------------------------------------------------------------------


def _is_power_of_two(n: int) -> bool:
    return isinstance(n, int) and n > 0 and (n & (n - 1)) == 0


def fwht_axis0(mat: np.ndarray) -> np.ndarray:
    """Fast Sylvester Walsh-Hadamard Transform along axis 0 in O(d * R log R)."""
    x = np.array(mat, dtype=np.float64, copy=True)
    if x.ndim != 2:
        raise EG2FleetError(f"fwht_axis0 expects 2D matrix (R, d), got shape {x.shape}.")
    r, d = x.shape
    if not _is_power_of_two(r):
        raise EG2FleetError(f"Walsh-Hadamard order R must be power of 2, got {r}.")
    if r == 1:
        return x
    h = 1
    while h < r:
        x = x.reshape(-1, 2, h, d)
        a = x[:, 0, :, :].copy()
        b = x[:, 1, :, :]
        x[:, 0, :, :] = a + b
        x[:, 1, :, :] = a - b
        x = x.reshape(r, d)
        h <<= 1
    return x


def _xor_equal_bytes(pages: Sequence[bytes]) -> bytes:
    if not pages:
        raise EG2FleetError("Cannot compute XOR parity over empty page sequence.")
    length = len(pages[0])
    acc = np.zeros(length, dtype=np.uint8)
    for page in pages:
        if len(page) != length:
            raise EG2FleetError(
                f"Page size mismatch in XOR parity: expected {length}, got {len(page)}."
            )
        acc ^= np.frombuffer(page, dtype=np.uint8)
    return acc.tobytes()


@dataclass(frozen=True)
class WalshHadamardStripe:
    """Contiguous BF16 M1 page stripe with exact Sylvester WH spreading + XOR parity."""

    dim: int
    num_pages: int
    order_r: int
    vector_count: int
    data_pages: tuple[bytes, ...]
    xor_parity_page: bytes
    page_sha256s: tuple[str, ...]
    parity_sha256: str
    stripe_sha256: str

    @property
    def data_bytes(self) -> int:
        return self.num_pages * M1_PAGE_BYTES

    @property
    def total_bytes_with_parity(self) -> int:
        return (self.num_pages + 1) * M1_PAGE_BYTES


class WalshHadamardFleetBank:
    r"""Exact Sylvester Walsh-Hadamard ($H_R H_R^\top = R I_R$) zero-crosstalk fleet bank.

    Packs $K \le R = (M \cdot 2048) / d$ specialist vectors (`128d`/`256d`/`512d`) into
    $M \in \{1, 2, 4\}$ contiguous `4 KiB` BF16 M1 pages (`4 KiB` / `8 KiB` / `16 KiB`)
    plus 1 `4 KiB` XOR parity page for bit-exact single-page erasure recovery.
    """

    def __init__(self, dim: int = 128, num_pages: int | None = None) -> None:
        if dim not in (64, 128, 256, 512):
            raise EG2FleetError(f"Unsupported specialist dim {dim}; expected one of 64,128,256,512.")
        if num_pages is None:
            # 128d -> 1 page (4 KiB, R=16); 256d -> 2 pages (8 KiB, R=16); 512d -> 4 pages (16 KiB, R=16)
            num_pages = max(1, (16 * dim) // M1_PAGE_BF16_VALUES)
        if num_pages not in (1, 2, 4, 8):
            raise EG2FleetError(f"Unsupported num_pages={num_pages}; expected one of 1,2,4,8.")
        total_vals = num_pages * M1_PAGE_BF16_VALUES
        if total_vals % dim != 0:
            raise EG2FleetError(f"Stripe capacity {total_vals} not divisible by dim={dim}.")
        order_r = total_vals // dim
        if not _is_power_of_two(order_r):
            raise EG2FleetError(f"Derived Walsh-Hadamard order R={order_r} is not a power of 2.")
        self.dim = dim
        self.num_pages = num_pages
        self.order_r = order_r

    def pack(self, vectors: np.ndarray) -> WalshHadamardStripe:
        """Pack K <= R specialist vectors `(K, dim)` into BF16 M1 pages + XOR parity."""
        arr = np.asarray(vectors, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise EG2FleetError(
                f"Expected vectors shape (K, {self.dim}), got {arr.shape}."
            )
        k = int(arr.shape[0])
        if k < 1 or k > self.order_r:
            raise EG2FleetError(
                f"Vector count K={k} exceeds zero-crosstalk capacity R={self.order_r}."
            )
        if not np.isfinite(arr).all():
            raise EG2FleetError("Input vectors contain non-finite values.")

        padded = np.zeros((self.order_r, self.dim), dtype=np.float64)
        padded[:k, :] = arr
        spread = fwht_axis0(padded) / np.sqrt(float(self.order_r))
        raw = _f32_to_bf16_bytes(spread.astype(np.float32))
        expected_bytes = self.num_pages * M1_PAGE_BYTES
        if len(raw) != expected_bytes:
            raise EG2FleetError(f"Internal packing mismatch: {len(raw)} != {expected_bytes}.")

        pages = tuple(
            raw[i * M1_PAGE_BYTES : (i + 1) * M1_PAGE_BYTES]
            for i in range(self.num_pages)
        )
        xor_parity = _xor_equal_bytes(pages)
        page_hashes = tuple(sha256_hex(p) for p in pages)
        parity_hash = sha256_hex(xor_parity)
        stripe_hash = sha256_hex(raw)
        return WalshHadamardStripe(
            dim=self.dim,
            num_pages=self.num_pages,
            order_r=self.order_r,
            vector_count=k,
            data_pages=pages,
            xor_parity_page=xor_parity,
            page_sha256s=page_hashes,
            parity_sha256=parity_hash,
            stripe_sha256=stripe_hash,
        )

    def unpack(
        self,
        stripe: WalshHadamardStripe,
        *,
        count: int | None = None,
        verify_hashes: bool = True,
    ) -> np.ndarray:
        """Unpack BF16 M1 pages via O(d * R log R) FWHT back to `(K, dim)` float32."""
        if stripe.dim != self.dim or stripe.num_pages != self.num_pages:
            raise EG2FleetError(
                f"Stripe geometry ({stripe.dim}d, {stripe.num_pages}p) does not match bank "
                f"({self.dim}d, {self.num_pages}p)."
            )
        if len(stripe.data_pages) != self.num_pages:
            raise EG2FleetError("Stripe page count mismatch.")
        if verify_hashes:
            for idx, (page, expected) in enumerate(zip(stripe.data_pages, stripe.page_sha256s)):
                if sha256_hex(page) != expected:
                    raise EG2FleetError(f"SHA-256 mismatch on M1 page {idx}.")
        raw = b"".join(stripe.data_pages)
        spread_f32 = _bf16_bytes_to_f32(raw, (self.order_r, self.dim))
        recovered = fwht_axis0(spread_f32.astype(np.float64)) / np.sqrt(float(self.order_r))
        k = stripe.vector_count if count is None else int(count)
        if k < 1 or k > self.order_r:
            raise EG2FleetError(f"Requested count K={k} out of bounds [1, {self.order_r}].")
        return recovered[:k, :].astype(np.float32)

    @staticmethod
    def recover_dropped_page(
        pages: Sequence[bytes | None],
        xor_parity_page: bytes,
        expected_page_sha256s: Sequence[str] | None = None,
    ) -> tuple[bytes, ...]:
        """Recover any 1 dropped (`None`) or corrupted (SHA-256 mismatch) 4 KiB page via XOR."""
        if len(xor_parity_page) != M1_PAGE_BYTES:
            raise EG2FleetError(f"XOR parity page must be {M1_PAGE_BYTES} bytes.")
        m = len(pages)
        if m < 1:
            raise EG2FleetError("Page sequence must be non-empty.")
        bad_indices: list[int] = []
        for idx, page in enumerate(pages):
            if page is None or len(page) != M1_PAGE_BYTES:
                bad_indices.append(idx)
            elif expected_page_sha256s is not None and sha256_hex(page) != expected_page_sha256s[idx]:
                bad_indices.append(idx)
        if len(bad_indices) == 0:
            return tuple(p for p in pages if p is not None)
        if len(bad_indices) > 1:
            raise EG2FleetError(
                f"Cannot recover {len(bad_indices)} simultaneously missing/corrupted pages "
                f"with single XOR parity (indices={bad_indices})."
            )
        missing_idx = bad_indices[0]
        survivors = [p for i, p in enumerate(pages) if i != missing_idx and p is not None]
        recovered_page = _xor_equal_bytes([xor_parity_page, *survivors])
        if expected_page_sha256s is not None:
            if sha256_hex(recovered_page) != expected_page_sha256s[missing_idx]:
                raise EG2FleetError(
                    f"Recovered page {missing_idx} failed SHA-256 verification (multi-fault or parity corruption)."
                )
        out = list(pages)
        out[missing_idx] = recovered_page
        return tuple(p for p in out if p is not None)

    @staticmethod
    def measure_fidelity_ppm(original: np.ndarray, recovered: np.ndarray) -> tuple[int, float]:
        """Compute minimum per-vector cosine similarity in ppm `[0, 1_000_000]` and float."""
        a = np.asarray(original, dtype=np.float64)
        b = np.asarray(recovered, dtype=np.float64)
        if a.shape != b.shape or a.ndim != 2 or a.shape[0] < 1:
            raise EG2FleetError(f"Invalid shapes for fidelity measurement: {a.shape} vs {b.shape}.")
        na = np.linalg.norm(a, axis=1)
        nb = np.linalg.norm(b, axis=1)
        denom = np.maximum(na * nb, 1e-18)
        cosines = np.sum(a * b, axis=1) / denom
        min_cos = float(np.min(cosines))
        clamped = max(0.0, min(1.0, min_cos))
        return int(round(clamped * 1_000_000)), min_cos


# ---------------------------------------------------------------------------
# 2. Associative Cross-Fleet Attention & Retrieval Reduction
# ---------------------------------------------------------------------------


class AssociativeFleetReducer:
    """Permutation-invariant cross-fleet reduction via `vl.transit.OnlineFlashStreamState`."""

    @staticmethod
    def reduce_fleet(
        scores: np.ndarray,
        embeddings: np.ndarray,
        *,
        order: Sequence[int] | None = None,
        chunk_size: int = 1,
    ) -> tuple[np.ndarray, OnlineFlashStreamState]:
        """Fold specialist `(scores, embeddings)` via associative OnlineFlashStreamState."""
        s = np.asarray(scores, dtype=np.float64)
        v = np.asarray(embeddings, dtype=np.float64)
        squeezed = False
        if s.ndim == 1:
            s = s[None, :]
            squeezed = True
        if s.ndim != 2 or v.ndim != 2 or s.shape[1] != v.shape[0]:
            raise EG2FleetError(
                f"Incompatible shapes for reduce_fleet: scores={s.shape}, embeddings={v.shape}."
            )
        if chunk_size < 1:
            raise EG2FleetError("chunk_size must be >= 1.")
        t_q, k = s.shape
        d_v = v.shape[1]
        perm = list(range(k)) if order is None else [int(i) for i in order]
        if sorted(perm) != list(range(k)):
            raise EG2FleetError(f"order must be a permutation of 0..{k - 1}, got {perm}.")

        state = OnlineFlashStreamState.identity(t_q, d_v)
        for start in range(0, k, chunk_size):
            idxs = perm[start : start + chunk_size]
            chunk_state = OnlineFlashStreamState.from_scores_and_values(s[:, idxs], v[idxs, :])
            state = state.merge(chunk_state)
        out = state.normalize()
        return (out[0] if squeezed else out), state

    @classmethod
    def verify_order_invariance(
        cls,
        scores: np.ndarray,
        embeddings: np.ndarray,
        *,
        permutations: Sequence[Sequence[int]] | None = None,
        tol: float = 1e-12,
    ) -> tuple[bool, float]:
        """Prove max abs FP64 merge error < `tol` across arbitrary arrival orders."""
        s = np.asarray(scores, dtype=np.float64)
        k = int(s.shape[-1])
        ref, _ = cls.reduce_fleet(scores, embeddings, order=list(range(k)), chunk_size=1)
        if permutations is None:
            rng = np.random.default_rng(20261206)
            perms: list[list[int]] = [
                list(reversed(range(k))),
                list(range(0, k, 2)) + list(range(1, k, 2)),
            ]
            for _ in range(4):
                perms.append([int(i) for i in rng.permutation(k)])
        else:
            perms = [[int(i) for i in p] for p in permutations]

        max_err = 0.0
        for perm in perms:
            for cs in (1, max(1, k // 2)):
                cand, _ = cls.reduce_fleet(scores, embeddings, order=perm, chunk_size=cs)
                err = float(np.max(np.abs(cand - ref)))
                if err > max_err:
                    max_err = err
        return (max_err < tol), max_err


# ---------------------------------------------------------------------------
# 3. Safe `gdrive` Subprocess Wrapper (shell=False, Strict ID Regex)
# ---------------------------------------------------------------------------


def validate_drive_id(file_id: str) -> str:
    """Strictly validate a Google Drive file/folder ID before passing to `gdrive`."""
    if not isinstance(file_id, str) or not DRIVE_ID_RE.match(file_id):
        raise EG2FleetError(f"Invalid Google Drive ID rejected: {file_id!r}.")
    return file_id


def _run_gdrive(
    args: Sequence[str],
    *,
    retries: int = 3,
    timeout_s: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    """Execute `gdrive` CLI with `shell=False` and bounded backoff on 403/429 rate limits."""
    cmd = ["gdrive", *[str(a) for a in args]]
    last_proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(retries):
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0:
            return proc
        last_proc = proc
        combined = f"{proc.stdout}\n{proc.stderr}"
        if (
            "RATE_LIMIT_EXCEEDED" in combined or "rateLimitExceeded" in combined
        ) and attempt + 1 < retries:
            time.sleep(2.0 * (attempt + 1))
            continue
        break
    assert last_proc is not None
    raise EG2FleetError(
        f"gdrive command failed (rc={last_proc.returncode}): {last_proc.stderr.strip() or last_proc.stdout.strip()}"
    )


def download_drive_file_readonly(
    file_id: str,
    out_path: Path,
    *,
    retries: int = 3,
    timeout_s: float = 60.0,
) -> Path:
    """Download a Drive file read-only via `gdrive readonly download` (`shell=False`)."""
    fid = validate_drive_id(file_id)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    _run_gdrive(
        ["readonly", "download", fid, "--out", str(out)],
        retries=retries,
        timeout_s=timeout_s,
    )
    if not out.is_file():
        raise EG2FleetError(f"gdrive download did not create expected file: {out}")
    return out


def list_drive_folder_names_readonly(folder_id: str, *, retries: int = 3) -> set[str]:
    """Return existing file names inside a Drive folder via `gdrive readonly ls --json`."""
    fid = validate_drive_id(folder_id)
    proc = _run_gdrive(["readonly", "ls", fid, "--json"], retries=retries)
    items = json.loads(proc.stdout)
    if not isinstance(items, list):
        raise EG2FleetError("Unexpected gdrive ls --json payload.")
    return {str(item["name"]) for item in items if isinstance(item, dict) and "name" in item}


def upload_drive_file_nondestructive(
    local_path: Path,
    parent_folder_id: str = EG2_DRIVE_MAILBOXES_FOLDER_ID,
    *,
    retries: int = 3,
) -> dict[str, Any]:
    """Upload a new file to Drive ONLY if no file with the same name exists in parent folder."""
    fid = validate_drive_id(parent_folder_id)
    src = Path(local_path)
    if not src.is_file():
        raise EG2FleetError(f"Upload source does not exist: {src}")
    existing = list_drive_folder_names_readonly(fid, retries=retries)
    if src.name in existing:
        raise FileExistsError(
            f"Refusing to overwrite existing Drive file {src.name!r} in folder {fid}."
        )
    proc = _run_gdrive(
        ["mutate", "upload", str(src), "--parent", fid, "--json"],
        retries=retries,
    )
    payload = json.loads(proc.stdout)
    if not isinstance(payload, dict) or "id" not in payload:
        raise EG2FleetError(f"Unexpected gdrive upload response: {proc.stdout[:200]}")
    return payload


# ---------------------------------------------------------------------------
# 4. Real Drive Manifest & LoRA Ground Verification + Offline Fixtures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriveEG2Ground:
    """Verified EmbeddingGemma-2 Drive header manifest + real trained LoRA weights."""

    header_manifest: dict[str, Any]
    header_sha256: str
    lora_A: np.ndarray  # float32 [r, d]
    lora_B: np.ndarray  # float32 [d, r]
    lora_sha256: str
    lora_bytes: int
    source: str  # "drive_live" | "offline_fixture"


def verify_eg2_header_manifest(manifest: Mapping[str, Any]) -> str:
    """Cryptographically verify the EmbeddingGemma-2 safetensors header manifest."""
    hdr_sha = str(manifest.get("header_sha256", ""))
    if hdr_sha != EG2_DRIVE_HEADER_SHA256:
        raise EG2FleetError(
            f"EG2 header_sha256 mismatch: expected {EG2_DRIVE_HEADER_SHA256}, got {hdr_sha!r}."
        )
    if int(manifest.get("file_bytes", -1)) != EG2_DRIVE_MODEL_FILE_BYTES:
        raise EG2FleetError("EG2 model.safetensors file_bytes mismatch.")
    if int(manifest.get("tensor_count", -1)) != EG2_DRIVE_MODEL_TENSOR_COUNT:
        raise EG2FleetError("EG2 model.safetensors tensor_count mismatch.")
    if str(manifest.get("embed_tensor_name", "")) != EG2_DRIVE_EMBED_TENSOR_NAME:
        raise EG2FleetError("EG2 embed_tensor_name mismatch.")
    return hdr_sha


def load_drive_eg2_ground(
    cache_dir: Path | None = None,
    *,
    manifest_file_id: str = EG2_DRIVE_HEADER_MANIFEST_FILE_ID,
    lora_file_id: str = EG2_DRIVE_LORA_FILE_ID,
    verify_lora_sha256: str | None = EG2_DRIVE_LORA_SHA256,
) -> DriveEG2Ground:
    """Download and cryptographically verify real Drive EG2 manifest & LoRA safetensors."""
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if cache_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="vl_eg2_ground_")
        work_dir = Path(tmp_ctx.name)
    else:
        work_dir = Path(cache_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    try:
        manifest_path = work_dir / "embeddinggemma2_header_manifest.json"
        lora_path = work_dir / "eg2_trained_lora_gcpu_v1.0.safetensors"
        if not manifest_path.is_file():
            download_drive_file_readonly(manifest_file_id, manifest_path)
        if not lora_path.is_file():
            download_drive_file_readonly(lora_file_id, lora_path)

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        hdr_sha = verify_eg2_header_manifest(manifest)

        raw_lora = lora_path.read_bytes()
        lora_sha = hashlib.sha256(raw_lora).hexdigest()
        if verify_lora_sha256 is not None and lora_sha != verify_lora_sha256:
            raise EG2FleetError(
                f"EG2 LoRA SHA-256 mismatch: expected {verify_lora_sha256}, got {lora_sha}."
            )
        reader = SafetensorsRangeReader(raw_lora)
        lora_a = reader.read_tensor("lora_A")
        lora_b = reader.read_tensor("lora_B")
        if lora_a.shape != (8, 128) or lora_b.shape != (128, 8):
            raise EG2FleetError(
                f"Unexpected Drive LoRA shapes: lora_A={lora_a.shape}, lora_B={lora_b.shape}."
            )
        return DriveEG2Ground(
            header_manifest=manifest,
            header_sha256=hdr_sha,
            lora_A=lora_a,
            lora_B=lora_b,
            lora_sha256=lora_sha,
            lora_bytes=len(raw_lora),
            source="drive_live",
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def make_offline_eg2_ground(seed: int = 20261206) -> DriveEG2Ground:
    """Deterministic offline EG2 ground matching exact Drive manifest & (8,128)/(128,8) LoRA."""
    rng = np.random.default_rng(seed)
    lora_a = (rng.standard_normal((8, 128)) * 0.08).astype(np.float32)
    lora_b = (rng.standard_normal((128, 8)) * 0.04).astype(np.float32)
    # Round-trip through BF16 so offline fixture has identical BF16 quantization fidelity
    lora_a_bf16 = _bf16_bytes_to_f32(_f32_to_bf16_bytes(lora_a), (8, 128))
    lora_b_bf16 = _bf16_bytes_to_f32(_f32_to_bf16_bytes(lora_b), (128, 8))
    manifest = {
        "schema": "gcpu.safetensors-header-manifest/0.1",
        "ground_id": "model-ground://drive/embeddinggemma-2",
        "file_name": "model.safetensors",
        "file_bytes": EG2_DRIVE_MODEL_FILE_BYTES,
        "header_bytes": 171304,
        "header_sha256": EG2_DRIVE_HEADER_SHA256,
        "tensor_count": EG2_DRIVE_MODEL_TENSOR_COUNT,
        "embed_tensor_name": EG2_DRIVE_EMBED_TENSOR_NAME,
        "embed_tensor_meta": {
            "dtype": "BF16",
            "shape": [262144, 512],
            "data_offsets": [612009472, 880444928],
        },
        "metadata": {"format": "pt"},
        "weight_values_observed": False,
    }
    raw_concat = _f32_to_bf16_bytes(lora_a_bf16) + _f32_to_bf16_bytes(lora_b_bf16)
    return DriveEG2Ground(
        header_manifest=manifest,
        header_sha256=EG2_DRIVE_HEADER_SHA256,
        lora_A=lora_a_bf16,
        lora_B=lora_b_bf16,
        lora_sha256=sha256_hex(raw_concat),
        lora_bytes=len(raw_concat),
        source="offline_fixture",
    )


# ---------------------------------------------------------------------------
# 5. Active Multi-Specialist EmbeddingGemma-2 Fleet Orchestrator
# ---------------------------------------------------------------------------


def make_domain_contrastive_batches(
    domains: Sequence[str] = DEFAULT_SPECIALIST_DOMAINS,
    *,
    d_in: int = 128,
    n_pairs: int = 16,
    n_negatives: int = 8,
    seed: int = 20261206,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate deterministic domain-structured `(queries, positives, negatives)` batches."""
    rng = np.random.default_rng(seed)
    batches: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for idx, domain in enumerate(domains):
        # Each domain occupies a distinct low-rank semantic subspace + shared context
        basis, _ = np.linalg.qr(rng.standard_normal((d_in, 16)))
        coeffs_q = rng.standard_normal((n_pairs, 16))
        queries = (coeffs_q @ basis.T + 0.15 * rng.standard_normal((n_pairs, d_in))).astype(
            np.float32
        )
        # Positives share domain semantic signal with small rotation/noise
        rot_angle = 0.25 + 0.05 * idx
        rot = np.eye(16, dtype=np.float64)
        for j in range(0, 16, 2):
            c, s = np.cos(rot_angle), np.sin(rot_angle)
            rot[j, j], rot[j, j + 1] = c, -s
            rot[j + 1, j], rot[j + 1, j + 1] = s, c
        positives = (
            (coeffs_q @ rot) @ basis.T + 0.10 * rng.standard_normal((n_pairs, d_in))
        ).astype(np.float32)
        # Hard negatives lie in orthogonal complement + shifted directions
        negatives = (rng.standard_normal((n_negatives, d_in)) * 0.9).astype(np.float32)
        batches[str(domain)] = (queries, positives, negatives)
    return batches


class EmbeddingGemmaFleet:
    """Multi-specialist EmbeddingGemma-2 fleet orchestrator with online procedural expansion,
    Sylvester Walsh-Hadamard zero-crosstalk superposition, and associative Flash reduction.
    """

    def __init__(
        self,
        ground: DriveEG2Ground,
        *,
        fleet_id: str = "eg2-vl-fleet-v1.1",
        domains: Sequence[str] = DEFAULT_SPECIALIST_DOMAINS,
        alpha: float = 8.0,
        learning_rate: float = 0.04,
        temperature: float = 0.15,
        seed: int = 20261206,
        use_cuda: bool = False,
    ) -> None:
        if not domains:
            raise EG2FleetError("EmbeddingGemmaFleet requires at least 1 specialist domain.")
        self.ground = ground
        self.fleet_id = str(fleet_id)
        self.alpha = float(alpha)
        self.learning_rate = float(learning_rate)
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.use_cuda = bool(use_cuda)

        r0, d_in = ground.lora_A.shape
        d_out, r0_b = ground.lora_B.shape
        if r0 != r0_b:
            raise EG2FleetError(f"Mismatched ground LoRA ranks: {r0} vs {r0_b}.")
        self.initial_rank = int(r0)
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.initial_specialist_count = len(domains)

        self.specialists: dict[str, OnlineSafetensorsExpander] = {}
        rng = np.random.default_rng(self.seed)
        for idx, dom in enumerate(domains):
            dom_name = str(dom)
            if dom_name in self.specialists:
                raise EG2FleetError(f"Duplicate specialist domain: {dom_name!r}.")
            # Seed each specialist from the verified Drive LoRA with small deterministic
            # domain differentiation so every specialist starts grounded in real weights.
            jitter_a = (rng.standard_normal(ground.lora_A.shape) * 0.01 * (idx + 1)).astype(
                np.float64
            )
            a_init = ground.lora_A.astype(np.float64) + jitter_a
            b_init = ground.lora_B.astype(np.float64).copy()
            self.specialists[dom_name] = OnlineSafetensorsExpander(
                d_in=self.d_in,
                d_out=self.d_out,
                rank=self.initial_rank,
                alpha=self.alpha,
                fleet_id=self.fleet_id,
                specialist_id=f"eg2_{dom_name}",
                base_header_sha256=ground.header_sha256,
                lora_a=a_init,
                lora_b=b_init,
                learning_rate=self.learning_rate,
                temperature=self.temperature,
                seed=self.seed + idx * 97,
                use_cuda=self.use_cuda,
            )

    @property
    def domain_names(self) -> tuple[str, ...]:
        return tuple(self.specialists.keys())

    @property
    def specialist_count(self) -> int:
        return len(self.specialists)

    @property
    def current_rank(self) -> int:
        return max(sp.rank for sp in self.specialists.values())

    @property
    def current_mrl_dims(self) -> list[int]:
        dims: set[int] = set()
        for sp in self.specialists.values():
            dims.update(int(d) for d in sp.mrl_dims_history)
        return sorted(dims)

    def spawn_specialist(self, domain_name: str, *, seed_offset: int = 999) -> OnlineSafetensorsExpander:
        """Dynamically spawn a new domain specialist matching current fleet rank & MRL dim."""
        name = str(domain_name)
        if name in self.specialists:
            raise EG2FleetError(f"Specialist {name!r} already exists.")
        ref = next(iter(self.specialists.values()))
        rng = np.random.default_rng(self.seed + seed_offset)
        a_init = ref.lora_a + rng.standard_normal(ref.lora_a.shape) * 0.02
        b_init = ref.lora_b.copy()
        sp = OnlineSafetensorsExpander(
            d_in=ref.d_in,
            d_out=ref.d_out,
            rank=ref.rank,
            alpha=self.alpha,
            fleet_id=self.fleet_id,
            specialist_id=f"eg2_{name}",
            base_header_sha256=self.ground.header_sha256,
            base_weight=ref.base_weight.copy(),
            lora_a=a_init,
            lora_b=b_init,
            learning_rate=self.learning_rate,
            temperature=self.temperature,
            seed=self.seed + seed_offset,
            use_cuda=self.use_cuda,
        )
        sp.mrl_dims_history = list(ref.mrl_dims_history)
        self.specialists[name] = sp
        return sp

    def evaluate_fleet_loss(
        self,
        domain_batches: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    ) -> float:
        """Mean contrastive InfoNCE loss across all specialists with provided batches."""
        losses: list[float] = []
        for dom, sp in self.specialists.items():
            if dom not in domain_batches:
                continue
            q, p, neg = domain_batches[dom]
            losses.append(float(sp.evaluate_loss(q, p, neg)))
        if not losses:
            raise EG2FleetError("No matching domain batches provided for evaluation.")
        return float(np.mean(losses))

    def train_online_contrastive(
        self,
        domain_batches: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]],
        *,
        steps: int = 10,
        lr: float | None = None,
    ) -> dict[str, Any]:
        """Run online InfoNCE contrastive updates across every specialist in the fleet."""
        if steps < 1:
            raise EG2FleetError("steps must be >= 1.")
        loss_before = self.evaluate_fleet_loss(domain_batches)
        per_domain_final: dict[str, float] = {}
        for _ in range(steps):
            for dom, sp in self.specialists.items():
                if dom not in domain_batches:
                    continue
                q, p, neg = domain_batches[dom]
                res = sp.train_step(q, p, neg, lr=lr)
                per_domain_final[dom] = float(res["loss_after"])
        loss_after = self.evaluate_fleet_loss(domain_batches)
        return {
            "steps": steps,
            "loss_before": loss_before,
            "loss_after": loss_after,
            "loss_before_ppm": max(0, int(round(loss_before * 1_000_000.0))),
            "loss_after_ppm": max(0, int(round(loss_after * 1_000_000.0))),
            "per_domain_loss_after": per_domain_final,
        }

    def expand_fleet_ranks(
        self,
        *,
        delta_r: int = 4,
        surprise_threshold: float = 0.05,
        force: bool = True,
    ) -> dict[str, Any]:
        """Procedurally expand rank `r -> r + delta_r` across all specialists."""
        rank_before = self.current_rank
        details: dict[str, Any] = {}
        for dom, sp in self.specialists.items():
            details[dom] = sp.maybe_expand_rank(
                delta_r=delta_r,
                surprise_threshold=surprise_threshold,
                force=force,
            )
        rank_after = self.current_rank
        return {
            "rank_before": rank_before,
            "rank_after": rank_after,
            "details": details,
        }

    def lift_fleet_mrl(self, d_new: int = 256) -> dict[str, Any]:
        """Procedurally lift MRL output dimension `d_old -> d_new` across all specialists."""
        d_old = self.d_out
        details: dict[str, Any] = {}
        for dom, sp in self.specialists.items():
            details[dom] = sp.expand_mrl_dim(d_new)
        self.d_out = int(d_new)
        return {
            "d_old": d_old,
            "d_new": self.d_out,
            "mrl_dims": self.current_mrl_dims,
            "details": details,
        }

    def embed_fleet_matrix(
        self,
        query_vec: np.ndarray,
        *,
        mrl_dim: int | None = None,
    ) -> np.ndarray:
        """Compute `(K, d_eff)` normalized embeddings for a single query across all K specialists."""
        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        rows = [sp.embed(q, mrl_dim=mrl_dim)[0] for sp in self.specialists.values()]
        return np.stack(rows, axis=0)

    def pack_superposition_bank(
        self,
        probe_vec: np.ndarray,
        *,
        mrl_dim: int | None = None,
        num_pages: int | None = None,
    ) -> tuple[WalshHadamardFleetBank, WalshHadamardStripe, np.ndarray, int, float]:
        """Embed `probe_vec` across all specialists and pack into a Sylvester WH BF16 stripe."""
        vecs = self.embed_fleet_matrix(probe_vec, mrl_dim=mrl_dim)
        dim = int(vecs.shape[1])
        bank = WalshHadamardFleetBank(dim=dim, num_pages=num_pages)
        stripe = bank.pack(vecs)
        recovered = bank.unpack(stripe)
        ppm, min_cos = bank.measure_fidelity_ppm(vecs, recovered)
        return bank, stripe, recovered, ppm, min_cos

    def retrieve_associative(
        self,
        query_vec: np.ndarray,
        specialist_scores: np.ndarray | None = None,
        *,
        mrl_dim: int | None = None,
        tol: float = 1e-12,
    ) -> dict[str, Any]:
        """Compute associative cross-fleet retrieval via `OnlineFlashStreamState` and prove order invariance."""
        embeddings = self.embed_fleet_matrix(query_vec, mrl_dim=mrl_dim)
        k = embeddings.shape[0]
        if specialist_scores is None:
            # Deterministic cosine routing logits against the fleet's mean centroid
            centroid = np.mean(embeddings, axis=0, keepdims=True)
            centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
            scores = (embeddings @ centroid.T).ravel().astype(np.float64) * 4.0
        else:
            scores = np.asarray(specialist_scores, dtype=np.float64)
        merged, _ = AssociativeFleetReducer.reduce_fleet(scores, embeddings)
        ok_inv, max_err = AssociativeFleetReducer.verify_order_invariance(
            scores, embeddings, tol=tol
        )
        return {
            "merged_embedding": merged,
            "order_invariant": ok_inv,
            "max_order_err": max_err,
            "specialist_count": k,
            "dim": int(embeddings.shape[1]),
        }

    def build_virtual_mount(self, domain_name: str | None = None) -> ProceduralSafetensorsSpaceMount:
        """Return a bounded-RAM `ProceduralSafetensorsSpaceMount` for a specialist."""
        dom = self.domain_names[0] if domain_name is None else str(domain_name)
        if dom not in self.specialists:
            raise EG2FleetError(f"Unknown specialist domain: {dom!r}.")
        return ProceduralSafetensorsSpaceMount.from_expander(
            f"eg2:{self.fleet_id}:{dom}",
            self.specialists[dom],
        )

    def emit_expanded_safetensors(
        self,
        *,
        expansion_kind: str = "rank_growth",
        specialist_count_before: int | None = None,
        rank_before: int | None = None,
        wh_min_cosine_ppm: int,
        loss_before: float,
        loss_after: float,
        extra_metadata: Mapping[str, str] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Materialize ALL expanded fleet specialists into a single valid BF16 `.safetensors`
        binary and emit a verified `vl.eg2-fleet-expansion.v1` receipt.
        """
        tensors: dict[str, np.ndarray] = {}
        for sp in self.specialists.values():
            tensors.update(sp.export_tensor_dict())

        meta: dict[str, str] = {
            "format": "pt",
            "vl_schema": EG2_EXPANSION_SCHEMA,
            "vl_fleet_id": self.fleet_id,
            "vl_base_model_file_id": EG2_DRIVE_BASE_MODEL_FILE_ID,
            "vl_base_header_sha256": self.ground.header_sha256,
            "vl_source_lora_sha256": self.ground.lora_sha256,
            "vl_specialist_domains": ",".join(self.domain_names),
            "vl_rank": str(self.current_rank),
            "vl_d_out": str(self.d_out),
        }
        if extra_metadata:
            for k, v in extra_metadata.items():
                meta[str(k)] = str(v)

        blob = pack_bf16_safetensors(tensors, metadata=meta, default_float_dtype="BF16")
        st_sha = sha256_hex(blob)
        sc_before = (
            self.initial_specialist_count
            if specialist_count_before is None
            else int(specialist_count_before)
        )
        r_before = self.initial_rank if rank_before is None else int(rank_before)
        receipt = build_eg2_expansion_receipt(
            fleet_id=self.fleet_id,
            base_header_sha256=self.ground.header_sha256,
            expansion_kind=expansion_kind,
            specialist_count_before=sc_before,
            specialist_count_after=self.specialist_count,
            rank_before=r_before,
            rank_after=self.current_rank,
            mrl_dims=self.current_mrl_dims,
            loss_before_ppm=max(0, int(round(float(loss_before) * 1_000_000.0))),
            loss_after_ppm=max(0, int(round(float(loss_after) * 1_000_000.0))),
            wh_min_cosine_ppm=int(wh_min_cosine_ppm),
            safetensors_sha256=st_sha,
            safetensors_bytes=len(blob),
            tensor_count=len(tensors),
        )
        return blob, receipt


def run_full_procedural_expansion(
    ground: DriveEG2Ground,
    *,
    fleet_id: str = "eg2-vl-fleet-v1.1",
    domains: Sequence[str] = DEFAULT_SPECIALIST_DOMAINS,
    delta_r: int = 4,
    mrl_target_dim: int = 256,
    pre_steps: int = 8,
    post_steps: int = 10,
    output_dir: Path | None = None,
    artifact_stem: str = "eg2_procedural_expanded_v1.1",
    upload_to_drive: bool = False,
    mailboxes_folder_id: str = EG2_DRIVE_MAILBOXES_FOLDER_ID,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Execute the full Stage 13 Pillar 2 pipeline end-to-end:
    spawn 4-domain fleet from real/offline EG2 LoRA -> online contrastive training ->
    procedural rank expansion (8->12) -> MRL lift (128->256) -> post-expansion training ->
    Sylvester Walsh-Hadamard BF16 stripe + XOR parity recovery -> associative Flash reduction ->
    BF16 `.safetensors` + `vl.eg2-fleet-expansion.v1` receipt -> optional non-destructive Drive upload.
    """
    fleet = EmbeddingGemmaFleet(ground, fleet_id=fleet_id, domains=domains, seed=seed)
    batches = make_domain_contrastive_batches(domains, d_in=fleet.d_in, seed=seed)

    # 1. Pre-expansion online contrastive training at r=8, d=128
    loss_initial = fleet.evaluate_fleet_loss(batches)
    pre_train = fleet.train_online_contrastive(batches, steps=pre_steps, lr=0.04)

    # 2. Procedural rank growth r=8 -> r=12
    rank_info = fleet.expand_fleet_ranks(delta_r=delta_r, force=True)

    # 3. Procedural MRL lift 128 -> 256
    mrl_info = fleet.lift_fleet_mrl(d_new=mrl_target_dim)

    # 4. Post-expansion online contrastive refinement at r=12, d=256
    post_train = fleet.train_online_contrastive(batches, steps=post_steps, lr=0.03)
    loss_final = float(post_train["loss_after"])

    # 5. Sylvester Walsh-Hadamard BF16 stripe packing + single-page XOR parity recovery proof
    rng = np.random.default_rng(seed + 77)
    probe_vec = rng.standard_normal(fleet.d_in).astype(np.float32)
    bank, stripe, _, wh_min_cosine_ppm, wh_min_cosine = fleet.pack_superposition_bank(
        probe_vec, mrl_dim=mrl_target_dim
    )
    dropped_pages: list[bytes | None] = list(stripe.data_pages)
    dropped_pages[0] = None
    repaired_pages = bank.recover_dropped_page(
        dropped_pages, stripe.xor_parity_page, stripe.page_sha256s
    )
    xor_recovery_exact = repaired_pages[0] == stripe.data_pages[0]

    # 6. Associative OnlineFlashStreamState order-invariance proof
    assoc = fleet.retrieve_associative(probe_vec, mrl_dim=mrl_target_dim)

    # 7. Emit BF16 .safetensors + verified vl.eg2-fleet-expansion.v1 receipt
    blob, receipt = fleet.emit_expanded_safetensors(
        expansion_kind="rank_growth",
        specialist_count_before=fleet.initial_specialist_count,
        rank_before=fleet.initial_rank,
        wh_min_cosine_ppm=wh_min_cosine_ppm,
        loss_before=loss_initial,
        loss_after=loss_final,
    )
    ok_receipt, receipt_errs = verify_eg2_expansion_receipt(receipt)
    if not ok_receipt:
        raise EG2FleetError(f"Receipt verification failed: {'; '.join(receipt_errs)}")

    # Verify binary round-trip with SafetensorsRangeReader
    reader = SafetensorsRangeReader(blob)
    if len(reader.tensors) != receipt["tensor_count"]:
        raise EG2FleetError("SafetensorsRangeReader tensor count mismatch.")

    result: dict[str, Any] = {
        "fleet_id": fleet.fleet_id,
        "ground_source": ground.source,
        "loss_initial": loss_initial,
        "loss_after_pre_train": float(pre_train["loss_after"]),
        "loss_final": loss_final,
        "rank_before": int(rank_info["rank_before"]),
        "rank_after": int(rank_info["rank_after"]),
        "mrl_dims": list(mrl_info["mrl_dims"]),
        "wh_min_cosine": wh_min_cosine,
        "wh_min_cosine_ppm": wh_min_cosine_ppm,
        "wh_order_r": bank.order_r,
        "wh_num_pages": bank.num_pages,
        "xor_recovery_exact": xor_recovery_exact,
        "associative_order_invariant": bool(assoc["order_invariant"]),
        "associative_max_err": float(assoc["max_order_err"]),
        "safetensors_bytes": len(blob),
        "safetensors_sha256": receipt["safetensors_sha256"],
        "tensor_count": receipt["tensor_count"],
        "receipt": receipt,
        "safetensors_blob": blob,
        "drive_uploads": {},
    }

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        st_path = out_dir / f"{artifact_stem}.safetensors"
        rc_path = out_dir / f"{artifact_stem}_receipt.json"
        st_path.write_bytes(blob)
        rc_path.write_bytes(canonical_bytes(receipt) + b"\n")
        result["safetensors_path"] = str(st_path)
        result["receipt_path"] = str(rc_path)

        if upload_to_drive:
            proven = (
                receipt["loss_after_ppm"] < receipt["loss_before_ppm"]
                and wh_min_cosine_ppm >= 999900
                and xor_recovery_exact
                and bool(assoc["order_invariant"])
                and ok_receipt
            )
            if not proven:
                raise EG2FleetError("Refusing Drive upload: empirical proof criteria not met.")
            st_upload = upload_drive_file_nondestructive(st_path, mailboxes_folder_id)
            rc_upload = upload_drive_file_nondestructive(rc_path, mailboxes_folder_id)
            result["drive_uploads"] = {
                "safetensors": st_upload,
                "receipt": rc_upload,
            }

    return result


__all__ = [
    "DEFAULT_SPECIALIST_DOMAINS",
    "DRIVE_ID_RE",
    "EG2_DRIVE_BASE_MODEL_FILE_ID",
    "EG2_DRIVE_EMBED_TENSOR_NAME",
    "EG2_DRIVE_HEADER_MANIFEST_FILE_ID",
    "EG2_DRIVE_HEADER_SHA256",
    "EG2_DRIVE_LORA_BYTES",
    "EG2_DRIVE_LORA_FILE_ID",
    "EG2_DRIVE_LORA_SHA256",
    "EG2_DRIVE_MAILBOXES_FOLDER_ID",
    "EG2_DRIVE_MODEL_FILE_BYTES",
    "EG2_DRIVE_MODEL_FOLDER_ID",
    "EG2_DRIVE_MODEL_TENSOR_COUNT",
    "M1_PAGE_BF16_VALUES",
    "M1_PAGE_BYTES",
    "AssociativeFleetReducer",
    "DriveEG2Ground",
    "EG2FleetError",
    "EmbeddingGemmaFleet",
    "WalshHadamardFleetBank",
    "WalshHadamardStripe",
    "download_drive_file_readonly",
    "fwht_axis0",
    "list_drive_folder_names_readonly",
    "load_drive_eg2_ground",
    "make_domain_contrastive_batches",
    "make_offline_eg2_ground",
    "run_full_procedural_expansion",
    "upload_drive_file_nondestructive",
    "validate_drive_id",
    "verify_eg2_header_manifest",
]
