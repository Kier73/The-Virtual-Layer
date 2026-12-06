r"""Stage 13 Pillar 1 — Procedural In-Motion Safetensors Manifold & Online Trainer
(`adapters/intelligence/procedural_safetensors.py`).

Governing Equations:
1. **IEEE-754 Round-to-Nearest-Even FP32 -> BF16 Packing:**
   $$b(u) = \begin{cases} (u \gg 16) \mid \text{0x0040} & \text{if } \operatorname{isNaN}(u), \\
   (u + \text{0x7FFF} + ((u \gg 16) \mathbin{\&} 1)) \gg 16 & \text{otherwise.} \end{cases}$$
2. **Bounded-RAM Procedural Safetensors Space Mount (`ExternalSpaceMount`):**
   $$\mathcal{S}(o, \ell) = \operatorname{Slice}_{[o, o+\ell)}\!\left(\langle 8\text{-B len}\rangle \,\|\, \text{HDR} \,\|\, \big\|_{k} \operatorname{Pack}_{\text{BF16}}(W_k(\theta))\right), \qquad M_{\text{bus}}(t) \le B_{\text{bus}}.$$
3. **Online Contrastive LoRA + Zero-Disruption Rank Growth + Exact MRL Lift:**
   $$Z(x) = \hat{x} W_0^\top + \frac{\alpha}{r}(\hat{x} A^\top) B^\top, \qquad
     \hat{x} = \operatorname{CenteredRMSNorm}(x; \gamma, \varepsilon), \qquad
     E(x) = \frac{Z(x)}{\|Z(x)\|_2 + \epsilon}.$$
   - Rank growth $r \to r + \Delta r$: $A' = \begin{bmatrix} A \\ A_\perp \end{bmatrix}$ (orthogonal Oja/SVD surprise basis),
     $B' = \begin{bmatrix} \frac{r'}{r} B & 0 \end{bmatrix} \implies Z'(x) \equiv Z(x)$ identically before next step.
   - MRL lift $d_{\text{old}} \to d_{\text{new}}$: $W_0' = \begin{bmatrix} W_0 \\ 0 \end{bmatrix}$,
     $B' = \begin{bmatrix} B \\ 0 \end{bmatrix} \implies \langle E'(x)_{[:d_{\text{old}}]}, E'(y)_{[:d_{\text{old}}]} \rangle = \langle E(x), E(y) \rangle$ exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import re
import struct
from typing import Any

import numpy as np

from adapters.intelligence import IntelligenceError, SafetensorsRangeReader
from adapters.intelligence.weight_store import (
    ProceduralGroundWeightProvider,
    ProceduralModelGenome,
    StructuralLinearOperator,
)
from vl.accel import BRIDGE
from vl.canonical import domain_digest, sha256_hex
from vl.external_bus import ExternalBusError

try:
    from adapters.cuda import CUDA_BRIDGE
except Exception:  # pragma: no cover - optional CUDA bridge
    CUDA_BRIDGE = None  # type: ignore[assignment]

EG2_EXPANSION_SCHEMA: str = "vl.eg2-fleet-expansion.v1"

VALID_EXPANSION_KINDS: frozenset[str] = frozenset(
    {
        "rank_growth",
        "mrl_lift",
        "specialist_spawn",
        "wh_superpose",
        "online_lora_train",
    }
)

EG2_EXPANSION_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "fleet_id",
        "base_header_sha256",
        "expansion_kind",
        "specialist_count_before",
        "specialist_count_after",
        "rank_before",
        "rank_after",
        "mrl_dims",
        "loss_before_ppm",
        "loss_after_ppm",
        "wh_min_cosine_ppm",
        "safetensors_sha256",
        "safetensors_bytes",
        "tensor_count",
        "receipt_digest",
    }
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_SAFETENSORS_DTYPE_WIDTH: dict[str, int] = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I32": 4,
    "I64": 8,
    "U8": 1,
}


# ============================================================================
# 1. Exact IEEE-754 RNE FP32 <-> BF16 & Standard Safetensors Binary Packer
# ============================================================================


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert a float32-compatible NumPy array into little-endian uint16 BF16 bits
    using exact IEEE-754 round-to-nearest-even (preserving NaN as quiet NaN).
    """
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    exp_mask = np.uint32(0x7F80_0000)
    mant_mask = np.uint32(0x007F_FFFF)
    is_nan = ((u32 & exp_mask) == exp_mask) & ((u32 & mant_mask) != np.uint32(0))
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Mask NaN lanes before addition to avoid unsigned wraparound into non-NaN
    safe_u32 = np.where(is_nan, np.uint32(0), u32)
    rounded = ((safe_u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    qnan = (((u32 >> np.uint32(16)) | np.uint32(0x0040)) & np.uint32(0xFFFF)).astype("<u2")
    return np.ascontiguousarray(np.where(is_nan, qnan, rounded), dtype="<u2")


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Decode little-endian uint16 BF16 bits into contiguous float32."""
    raw_u16 = np.ascontiguousarray(u16, dtype="<u2")
    u32 = raw_u16.astype("<u4") << np.uint32(16)
    return np.ascontiguousarray(u32.view("<f4"), dtype=np.float32)


def _infer_safetensors_dtype(arr: np.ndarray, default_float_dtype: str = "BF16") -> str:
    dt = arr.dtype
    if dt in (np.dtype("float32"), np.dtype("float64"), np.dtype("float16")):
        if default_float_dtype not in ("BF16", "F32", "F16", "F64"):
            raise IntelligenceError(f"Unsupported default_float_dtype {default_float_dtype!r}.")
        return default_float_dtype
    if dt == np.dtype("int32"):
        return "I32"
    if dt == np.dtype("int64"):
        return "I64"
    if dt == np.dtype("uint8"):
        return "U8"
    raise IntelligenceError(f"Unsupported array dtype {dt} for safetensors packing.")


def encode_tensor_bytes(arr: np.ndarray, dtype_code: str) -> bytes:
    """Encode a NumPy array into little-endian raw safetensors payload bytes."""
    dt = dtype_code.upper()
    if dt not in _SAFETENSORS_DTYPE_WIDTH:
        raise IntelligenceError(f"Unsupported safetensors dtype {dtype_code!r}.")
    if dt == "BF16":
        f32 = np.ascontiguousarray(arr, dtype="<f4")
        if not np.isfinite(f32).all():
            raise IntelligenceError("Non-finite float encountered while packing BF16 safetensors.")
        return f32_to_bf16_u16(f32).tobytes()
    if dt == "F32":
        f32 = np.ascontiguousarray(arr, dtype="<f4")
        if not np.isfinite(f32).all():
            raise IntelligenceError("Non-finite float encountered while packing F32 safetensors.")
        return f32.tobytes()
    if dt == "F64":
        f64 = np.ascontiguousarray(arr, dtype="<f8")
        if not np.isfinite(f64).all():
            raise IntelligenceError("Non-finite float encountered while packing F64 safetensors.")
        return f64.tobytes()
    if dt == "F16":
        f16 = np.ascontiguousarray(arr, dtype="<f2")
        if not np.isfinite(f16).all():
            raise IntelligenceError("Non-finite float encountered while packing F16 safetensors.")
        return f16.tobytes()
    if dt == "I32":
        return np.ascontiguousarray(arr, dtype="<i4").tobytes()
    if dt == "I64":
        return np.ascontiguousarray(arr, dtype="<i8").tobytes()
    if dt == "U8":
        return np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
    raise IntelligenceError(f"Unsupported safetensors dtype {dtype_code!r}.")


def pack_bf16_safetensors(
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, str] | None = None,
    *,
    default_float_dtype: str = "BF16",
    tensor_dtypes: Mapping[str, str] | None = None,
) -> bytes:
    """Pack a mapping of NumPy arrays into a 100% standard `.safetensors` binary
    supporting `BF16` (IEEE-754 RNE), `F32`, `I32`, `U8`, and optional `__metadata__`.

    Verified compatible with both `safetensors.safe_open` and `SafetensorsRangeReader`.
    """
    if not tensors:
        raise IntelligenceError("pack_bf16_safetensors requires at least one tensor.")

    header: dict[str, Any] = {}
    if metadata is not None:
        meta_clean: dict[str, str] = {}
        for mk, mv in sorted(metadata.items(), key=lambda kv: str(kv[0])):
            if not isinstance(mk, str) or not isinstance(mv, str):
                raise IntelligenceError("Safetensors __metadata__ keys and values must be strings.")
            meta_clean[mk] = mv
        if meta_clean:
            header["__metadata__"] = meta_clean

    dtype_overrides = {str(k): str(v).upper() for k, v in (tensor_dtypes or {}).items()}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise IntelligenceError(f"Invalid safetensors tensor name {name!r}.")
        arr = np.asarray(tensors[name])
        dt_code = dtype_overrides.get(name, _infer_safetensors_dtype(arr, default_float_dtype))
        raw = encode_tensor_bytes(arr, dt_code)
        header[name] = {
            "data_offsets": [offset, offset + len(raw)],
            "dtype": dt_code,
            "shape": [int(s) for s in arr.shape],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs)


# ============================================================================
# 2. Bounded-RAM Virtual Safetensors Mount (`ProceduralSafetensorsSpaceMount`)
# ============================================================================


@dataclass(frozen=True)
class _VirtualTensorEntry:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data_lo: int  # relative to data_base
    data_hi: int  # relative to data_base
    full_synth: Callable[[], np.ndarray]
    row_synth: Callable[[int, int], np.ndarray] | None = None


def _compose_lora_rows(
    base_op: np.ndarray | StructuralLinearOperator,
    lora_stack: Sequence[tuple[np.ndarray, np.ndarray, float]],
    r0: int,
    r1: int,
) -> np.ndarray:
    """Materialize ONLY rows `[r0, r1)` of `W_base + sum_k scale_k * (B_k @ A_k)`."""
    if isinstance(base_op, StructuralLinearOperator):
        # Materialize full dense only if needed; StructuralLinearOperator rows are compact
        base_rows = base_op.materialize_dense()[r0:r1].astype(np.float64)
    else:
        base_rows = np.asarray(base_op[r0:r1], dtype=np.float64).copy()
    for lora_a, lora_b, scale in lora_stack:
        b_slice = np.asarray(lora_b[r0:r1], dtype=np.float64)
        a_mat = np.asarray(lora_a, dtype=np.float64)
        base_rows = base_rows + float(scale) * (b_slice @ a_mat)
    return np.ascontiguousarray(base_rows, dtype=np.float32)


class ProceduralSafetensorsSpaceMount:
    r"""Bounded-RAM virtual `.safetensors` `ExternalSpaceMount` for `ExternalMemoryBus`.

    Precomputes ONLY the compact `[0, 8+H)` JSON header and byte-span index; synthesizes
    exact requested tensor/row byte windows on demand from a live procedural weight graph
    (`base_genome` / base tensors + online LoRA stack `(A_k, B_k)` + MRL projection heads)
    without ever materializing the full safetensors binary in RAM.
    """

    def __init__(
        self,
        space_id: str,
        entries: Sequence[tuple[str, tuple[int, ...], str, Callable[[], np.ndarray], Callable[[int, int], np.ndarray] | None]],
        *,
        metadata: Mapping[str, str] | None = None,
        locator: str | None = None,
    ) -> None:
        if not space_id or not entries:
            raise IntelligenceError("ProceduralSafetensorsSpaceMount requires non-empty space_id and entries.")
        self._space_id = str(space_id)
        self._locator = locator or f"proc-safetensors://{self._space_id}"

        header: dict[str, Any] = {}
        if metadata:
            header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items(), key=lambda kv: str(kv[0]))}

        built: list[_VirtualTensorEntry] = []
        offset = 0
        for name, shape, dtype_code, full_fn, row_fn in sorted(entries, key=lambda e: e[0]):
            dt = str(dtype_code).upper()
            if dt not in _SAFETENSORS_DTYPE_WIDTH:
                raise IntelligenceError(f"Unsupported virtual safetensors dtype {dt!r} for {name!r}.")
            shp = tuple(int(s) for s in shape)
            n_bytes = math.prod(shp) * _SAFETENSORS_DTYPE_WIDTH[dt]
            lo, hi = offset, offset + n_bytes
            header[name] = {
                "data_offsets": [lo, hi],
                "dtype": dt,
                "shape": list(shp),
            }
            built.append(_VirtualTensorEntry(name, dt, shp, lo, hi, full_fn, row_fn))
            offset = hi

        hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
        self._header_blob = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
        self._data_base = len(self._header_blob)
        self._entries: tuple[_VirtualTensorEntry, ...] = tuple(built)
        self._total_bytes = self._data_base + offset
        self.header_sha256: str = sha256_hex(self._header_blob)
        self.windows_synthesized: int = 0
        self.rows_synthesized: int = 0

    @classmethod
    def from_procedural_graph(
        cls,
        space_id: str,
        *,
        base_genome: ProceduralModelGenome | ProceduralGroundWeightProvider | None = None,
        base_tensors: Mapping[str, np.ndarray | StructuralLinearOperator] | None = None,
        lora_stacks: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray, float]]] | None = None,
        mrl_heads: Mapping[str, np.ndarray] | None = None,
        default_float_dtype: str = "BF16",
        metadata: Mapping[str, str] | None = None,
    ) -> ProceduralSafetensorsSpaceMount:
        """Build a virtual safetensors mount directly from a live procedural weight graph."""
        tensors_map: dict[str, np.ndarray | StructuralLinearOperator] = {}
        if isinstance(base_genome, ProceduralModelGenome):
            for k, op in base_genome.operators.items():
                tensors_map[k] = op
            for k, vec in base_genome.vectors.items():
                tensors_map[k] = vec
        elif isinstance(base_genome, ProceduralGroundWeightProvider):
            for k, op in base_genome._ops.items():
                tensors_map[k] = op
            for k, vec in base_genome._vectors.items():
                tensors_map[k] = vec
        if base_tensors:
            for k, v in base_tensors.items():
                tensors_map[str(k)] = v

        lora_map = {str(k): list(v) for k, v in (lora_stacks or {}).items()}
        entries: list[
            tuple[str, tuple[int, ...], str, Callable[[], np.ndarray], Callable[[int, int], np.ndarray] | None]
        ] = []

        for name, obj in sorted(tensors_map.items()):
            stack = lora_map.get(name, [])
            if isinstance(obj, StructuralLinearOperator):
                shp = (obj.rows, obj.cols)
                dt = default_float_dtype

                def _make_op_fns(
                    op_ref: StructuralLinearOperator = obj,
                    st_ref: list[tuple[np.ndarray, np.ndarray, float]] = stack,
                ) -> tuple[Callable[[], np.ndarray], Callable[[int, int], np.ndarray]]:
                    def _full() -> np.ndarray:
                        return _compose_lora_rows(op_ref, st_ref, 0, op_ref.rows)

                    def _rows(r0: int, r1: int) -> np.ndarray:
                        return _compose_lora_rows(op_ref, st_ref, r0, r1)

                    return _full, _rows

                f_fn, r_fn = _make_op_fns()
                entries.append((name, shp, dt, f_fn, r_fn))
            else:
                arr = np.asarray(obj)
                shp = tuple(int(s) for s in arr.shape)
                dt = _infer_safetensors_dtype(arr, default_float_dtype)
                if arr.ndim == 2:

                    def _make_2d_fns(
                        arr_ref: np.ndarray = arr,
                        st_ref: list[tuple[np.ndarray, np.ndarray, float]] = stack,
                    ) -> tuple[Callable[[], np.ndarray], Callable[[int, int], np.ndarray]]:
                        def _full() -> np.ndarray:
                            return _compose_lora_rows(arr_ref, st_ref, 0, arr_ref.shape[0])

                        def _rows(r0: int, r1: int) -> np.ndarray:
                            return _compose_lora_rows(arr_ref, st_ref, r0, r1)

                        return _full, _rows

                    f_fn, r_fn = _make_2d_fns()
                    entries.append((name, shp, dt, f_fn, r_fn))
                else:

                    def _make_nd_fn(arr_ref: np.ndarray = arr) -> Callable[[], np.ndarray]:
                        return lambda: arr_ref

                    entries.append((name, shp, dt, _make_nd_fn(), None))

        # Expose standalone LoRA adapters for keys not merged into a base tensor
        for name, stack in sorted(lora_map.items()):
            if name in tensors_map:
                continue
            for idx, (a_mat, b_mat, _sc) in enumerate(stack):
                a_arr = np.ascontiguousarray(a_mat, dtype=np.float32)
                b_arr = np.ascontiguousarray(b_mat, dtype=np.float32)
                suffix = "" if len(stack) == 1 else f".{idx}"
                entries.append(
                    (
                        f"{name}{suffix}.lora_A",
                        tuple(int(s) for s in a_arr.shape),
                        default_float_dtype,
                        (lambda m=a_arr: m),
                        (lambda r0, r1, m=a_arr: m[r0:r1]),
                    )
                )
                entries.append(
                    (
                        f"{name}{suffix}.lora_B",
                        tuple(int(s) for s in b_arr.shape),
                        default_float_dtype,
                        (lambda m=b_arr: m),
                        (lambda r0, r1, m=b_arr: m[r0:r1]),
                    )
                )

        for head_name, head_arr in sorted((mrl_heads or {}).items()):
            h = np.asarray(head_arr)
            dt = _infer_safetensors_dtype(h, default_float_dtype)
            r_fn = (lambda r0, r1, m=h: m[r0:r1]) if h.ndim == 2 else None
            entries.append((str(head_name), tuple(int(s) for s in h.shape), dt, (lambda m=h: m), r_fn))

        return cls(space_id, entries, metadata=metadata)

    @classmethod
    def from_expander(
        cls,
        space_id: str,
        expander: OnlineSafetensorsExpander,
        *,
        default_float_dtype: str = "BF16",
    ) -> ProceduralSafetensorsSpaceMount:
        """Mount a live `OnlineSafetensorsExpander` directly as a virtual `.safetensors` space."""
        tensors = expander.export_tensor_dict()
        meta = {
            "format": "pt",
            "vl_fleet_id": expander.fleet_id,
            "vl_rank": str(expander.rank),
            "vl_mrl_dim": str(expander.d_out),
            "vl_step": str(expander.train_steps),
        }
        return cls.from_procedural_graph(
            space_id,
            base_tensors=tensors,
            default_float_dtype=default_float_dtype,
            metadata=meta,
        )

    @property
    def space_id(self) -> str:
        return self._space_id

    @property
    def locator(self) -> str:
        return self._locator

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def tensor_count(self) -> int:
        return len(self._entries)

    def read_raw_window(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self._total_bytes:
            raise ExternalBusError(
                f"Range [{offset}, {offset + length}) exceeds virtual safetensors space {self._space_id!r} ({self._total_bytes} B)."
            )
        if length == 0:
            return b""
        self.windows_synthesized += 1
        out = bytearray()
        pos = offset
        end = offset + length

        # 1. Header overlap [0, data_base)
        if pos < self._data_base:
            h_end = min(end, self._data_base)
            out.extend(self._header_blob[pos:h_end])
            pos = h_end

        if pos >= end:
            return bytes(out)

        # 2. Tensor payload overlap [data_base, total_bytes)
        rel_pos = pos - self._data_base
        rel_end = end - self._data_base
        for entry in self._entries:
            if entry.data_hi <= rel_pos:
                continue
            if entry.data_lo >= rel_end:
                break
            seg_lo = max(rel_pos, entry.data_lo) - entry.data_lo
            seg_hi = min(rel_end, entry.data_hi) - entry.data_lo

            # Row-sliced synthesis for 2D tensors to keep transient memory minimal
            if entry.row_synth is not None and len(entry.shape) == 2:
                width = _SAFETENSORS_DTYPE_WIDTH[entry.dtype]
                row_bytes = entry.shape[1] * width
                r0 = seg_lo // row_bytes
                r1 = (seg_hi + row_bytes - 1) // row_bytes
                self.rows_synthesized += max(0, r1 - r0)
                sub_arr = entry.row_synth(r0, r1)
                sub_raw = encode_tensor_bytes(sub_arr, entry.dtype)
                local_lo = seg_lo - r0 * row_bytes
                local_hi = seg_hi - r0 * row_bytes
                out.extend(sub_raw[local_lo:local_hi])
            else:
                full_arr = entry.full_synth()
                full_raw = encode_tensor_bytes(full_arr, entry.dtype)
                out.extend(full_raw[seg_lo:seg_hi])

        if len(out) != length:
            raise ExternalBusError(f"Short virtual safetensors synthesis: expected {length}, got {len(out)}.")
        return bytes(out)


# ============================================================================
# 3. `vl.eg2-fleet-expansion.v1` Canonical Zero-Float Receipt & Verifier
# ============================================================================


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _contains_float(obj: Any) -> bool:
    if isinstance(obj, float):
        return True
    if isinstance(obj, Mapping):
        return any(_contains_float(k) or _contains_float(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_contains_float(x) for x in obj)
    return False


def build_eg2_expansion_receipt(
    *,
    fleet_id: str,
    base_header_sha256: str,
    expansion_kind: str,
    specialist_count_before: int,
    specialist_count_after: int,
    rank_before: int,
    rank_after: int,
    mrl_dims: Sequence[int],
    loss_before_ppm: int,
    loss_after_ppm: int,
    wh_min_cosine_ppm: int,
    safetensors_sha256: str,
    safetensors_bytes: int,
    tensor_count: int,
) -> dict[str, Any]:
    """Build a canonical zero-float `vl.eg2-fleet-expansion.v1` receipt with exact 16 keys."""
    dims_sorted = sorted(int(d) for d in mrl_dims)
    body: dict[str, Any] = {
        "schema": EG2_EXPANSION_SCHEMA,
        "fleet_id": str(fleet_id),
        "base_header_sha256": str(base_header_sha256),
        "expansion_kind": str(expansion_kind),
        "specialist_count_before": int(specialist_count_before),
        "specialist_count_after": int(specialist_count_after),
        "rank_before": int(rank_before),
        "rank_after": int(rank_after),
        "mrl_dims": dims_sorted,
        "loss_before_ppm": int(loss_before_ppm),
        "loss_after_ppm": int(loss_after_ppm),
        "wh_min_cosine_ppm": int(wh_min_cosine_ppm),
        "safetensors_sha256": str(safetensors_sha256),
        "safetensors_bytes": int(safetensors_bytes),
        "tensor_count": int(tensor_count),
    }
    digest = domain_digest(EG2_EXPANSION_SCHEMA, body)
    receipt = {**body, "receipt_digest": digest}
    ok, errs = verify_eg2_expansion_receipt(receipt)
    if not ok:
        raise IntelligenceError(f"Invalid vl.eg2-fleet-expansion.v1 receipt: {'; '.join(errs)}")
    return receipt


def verify_eg2_expansion_receipt(receipt: Any) -> tuple[bool, list[str]]:
    """Fail-closed verifier for `vl.eg2-fleet-expansion.v1` (exact 16 keys, zero floats, exact digest)."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["receipt must be a mapping"]

    if _contains_float(receipt):
        errors.append("zero-float violation: float detected in receipt")

    keys = set(receipt.keys())
    missing = sorted(EG2_EXPANSION_REQUIRED_KEYS - keys)
    extra = sorted(keys - EG2_EXPANSION_REQUIRED_KEYS)
    if missing:
        errors.append(f"missing required keys: {missing}")
    if extra:
        errors.append(f"unexpected extra keys: {extra}")
    if missing or extra:
        return False, errors

    if receipt["schema"] != EG2_EXPANSION_SCHEMA:
        errors.append(f"schema must be {EG2_EXPANSION_SCHEMA!r}")

    fleet_id = receipt["fleet_id"]
    if not isinstance(fleet_id, str) or not fleet_id.strip():
        errors.append("fleet_id must be a non-empty string")

    for hex_field in ("base_header_sha256", "safetensors_sha256", "receipt_digest"):
        val = receipt[hex_field]
        if not isinstance(val, str) or not _HEX64_RE.match(val):
            errors.append(f"{hex_field} must be a 64-char lowercase hex SHA-256 digest")

    kind = receipt["expansion_kind"]
    if not isinstance(kind, str) or kind not in VALID_EXPANSION_KINDS:
        errors.append(f"expansion_kind {kind!r} not in {sorted(VALID_EXPANSION_KINDS)}")

    sc_b = receipt["specialist_count_before"]
    sc_a = receipt["specialist_count_after"]
    if not _is_strict_int(sc_b) or sc_b < 1:
        errors.append("specialist_count_before must be int >= 1")
    if not _is_strict_int(sc_a) or (_is_strict_int(sc_b) and sc_a < sc_b) or sc_a < 1:
        errors.append("specialist_count_after must be int >= specialist_count_before")

    r_b = receipt["rank_before"]
    r_a = receipt["rank_after"]
    if not _is_strict_int(r_b) or r_b < 1:
        errors.append("rank_before must be int >= 1")
    if not _is_strict_int(r_a) or (_is_strict_int(r_b) and r_a < r_b) or r_a < 1:
        errors.append("rank_after must be int >= rank_before")

    mrl = receipt["mrl_dims"]
    if not isinstance(mrl, list) or len(mrl) == 0:
        errors.append("mrl_dims must be a non-empty list[int]")
    else:
        if not all(_is_strict_int(d) and d > 0 for d in mrl):
            errors.append("mrl_dims entries must all be strict ints > 0")
        elif mrl != sorted(mrl):
            errors.append("mrl_dims must be sorted ascending")

    lb = receipt["loss_before_ppm"]
    la = receipt["loss_after_ppm"]
    if not _is_strict_int(lb) or lb < 0:
        errors.append("loss_before_ppm must be int >= 0")
    if not _is_strict_int(la) or la < 0:
        errors.append("loss_after_ppm must be int >= 0")

    wh_cos = receipt["wh_min_cosine_ppm"]
    if not _is_strict_int(wh_cos) or not (0 <= wh_cos <= 1_000_000):
        errors.append("wh_min_cosine_ppm must be int in [0, 1000000]")

    st_bytes = receipt["safetensors_bytes"]
    if not _is_strict_int(st_bytes) or st_bytes < 16:
        errors.append("safetensors_bytes must be int >= 16")

    t_cnt = receipt["tensor_count"]
    if not _is_strict_int(t_cnt) or t_cnt < 1:
        errors.append("tensor_count must be int >= 1")

    if not errors:
        body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        expected = domain_digest(EG2_EXPANSION_SCHEMA, body)
        if receipt["receipt_digest"] != expected:
            errors.append(f"receipt_digest mismatch: expected {expected}, got {receipt['receipt_digest']}")

    return len(errors) == 0, errors


# ============================================================================
# 4. Online In-Motion Contrastive LoRA Trainer, Rank Growth & MRL Dim Lift
# ============================================================================


def gemma_unit_offset_rms_norm(
    x: np.ndarray,
    weight: np.ndarray,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Gemma unit-offset centered RMSNorm backed by Rust `vl-core` `BRIDGE.centered_rms_norm_f32`
    with deterministic float64-accumulated NumPy fallback.
    """
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    w32 = np.ascontiguousarray(weight, dtype=np.float32)
    if BRIDGE.is_native_loaded:
        return np.ascontiguousarray(
            BRIDGE.centered_rms_norm_f32(x32, w32, eps=eps, unit_offset=True),
            dtype=np.float32,
        )
    x64 = x32.astype(np.float64)
    centered = x64 - np.mean(x64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + float(eps))
    return np.ascontiguousarray(centered * inv_rms * (1.0 + w32.astype(np.float64)), dtype=np.float32)


def _fast_matmul_f32(a: np.ndarray, b: np.ndarray, *, use_cuda: bool = False) -> np.ndarray:
    if use_cuda and CUDA_BRIDGE is not None and CUDA_BRIDGE.available:
        a32 = np.ascontiguousarray(a, dtype=np.float32)
        b32 = np.ascontiguousarray(b, dtype=np.float32)
        return CUDA_BRIDGE.tiled_matmul_f32(a32, b32)
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64), dtype=np.float32)


def _orthonormalize_against(candidates: np.ndarray, existing_rows: np.ndarray) -> np.ndarray:
    """Two-pass Modified Gram-Schmidt orthonormalizing `candidates [k, d]` against `existing_rows [r, d]`."""
    k, d = candidates.shape
    basis: list[np.ndarray] = []
    # Normalize existing rows for projection
    q_exist: list[np.ndarray] = []
    for row in existing_rows:
        v = row.astype(np.float64).copy()
        for q in q_exist:
            v -= float(np.dot(q, v)) * q
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-12:
            q_exist.append(v / nrm)

    for i in range(k):
        v = candidates[i].astype(np.float64).copy()
        for _pass in range(2):
            for q in q_exist:
                v -= float(np.dot(q, v)) * q
            for q in basis:
                v -= float(np.dot(q, v)) * q
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-10:
            basis.append(v / nrm)

    # If rank-deficient, fill remaining rows from deterministic canonical basis vectors
    col_idx = 0
    while len(basis) < k and col_idx < d:
        e = np.zeros(d, dtype=np.float64)
        e[col_idx] = 1.0
        col_idx += 1
        for _pass in range(2):
            for q in q_exist:
                e -= float(np.dot(q, e)) * q
            for q in basis:
                e -= float(np.dot(q, e)) * q
        nrm = float(np.linalg.norm(e))
        if nrm > 1e-10:
            basis.append(e / nrm)

    if not basis:
        return np.zeros((0, d), dtype=np.float64)
    return np.stack(basis, axis=0)


class OnlineSafetensorsExpander:
    r"""Online in-motion LoRA trainer, procedural rank expander, MRL dimension lifter,
    and live BF16 `.safetensors` emitter for EmbeddingGemma specialist heads.
    """

    def __init__(
        self,
        *,
        d_in: int = 128,
        d_out: int = 128,
        rank: int = 4,
        alpha: float = 8.0,
        fleet_id: str = "eg2-procedural-fleet",
        specialist_id: str = "eg2_spec_000",
        base_header_sha256: str | None = None,
        base_weight: np.ndarray | None = None,
        lora_a: np.ndarray | None = None,
        lora_b: np.ndarray | None = None,
        norm_weight: np.ndarray | None = None,
        learning_rate: float = 0.05,
        temperature: float = 0.15,
        eps: float = 1e-6,
        seed: int = 1337,
        use_cuda: bool = False,
    ) -> None:
        if d_in < 2 or d_out < 2 or rank < 1:
            raise IntelligenceError("d_in >= 2, d_out >= 2, and rank >= 1 are required.")
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise IntelligenceError("alpha must be finite and > 0.")
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise IntelligenceError("temperature must be finite and > 0.")

        self.fleet_id = str(fleet_id)
        self.specialist_id = str(specialist_id)
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.learning_rate = float(learning_rate)
        self.temperature = float(temperature)
        self.eps = float(eps)
        self.use_cuda = bool(use_cuda)
        self._rng = np.random.default_rng(int(seed))

        # Base projection W0 [d_out, d_in]: default identity-padded orthogonal projection
        if base_weight is not None:
            w0 = np.ascontiguousarray(base_weight, dtype=np.float64)
            if w0.shape != (self.d_out, self.d_in) or not np.isfinite(w0).all():
                raise IntelligenceError(f"base_weight must be finite ({self.d_out}, {self.d_in}).")
            self.base_weight = w0
        else:
            w0 = np.zeros((self.d_out, self.d_in), dtype=np.float64)
            m = min(self.d_out, self.d_in)
            w0[np.arange(m), np.arange(m)] = 1.0
            self.base_weight = w0

        # Input Gemma unit-offset RMSNorm weight (0-init -> 1 + w == 1.0)
        if norm_weight is not None:
            nw = np.ascontiguousarray(norm_weight, dtype=np.float32).ravel()
            if nw.shape != (self.d_in,) or not np.isfinite(nw).all():
                raise IntelligenceError(f"norm_weight must be finite 1D length {self.d_in}.")
            self.norm_weight = nw
        else:
            self.norm_weight = np.zeros(self.d_in, dtype=np.float32)

        # LoRA A [rank, d_in] (orthonormal init) and B [d_out, rank] (small or zero init)
        if lora_a is not None:
            a0 = np.ascontiguousarray(lora_a, dtype=np.float64)
            if a0.shape != (self.rank, self.d_in) or not np.isfinite(a0).all():
                raise IntelligenceError(f"lora_a must be finite ({self.rank}, {self.d_in}).")
            self.lora_a = a0
        else:
            raw_a = self._rng.standard_normal((self.rank, self.d_in))
            self.lora_a = _orthonormalize_against(raw_a, np.zeros((0, self.d_in), dtype=np.float64)) * 0.25

        if lora_b is not None:
            b0 = np.ascontiguousarray(lora_b, dtype=np.float64)
            if b0.shape != (self.d_out, self.rank) or not np.isfinite(b0).all():
                raise IntelligenceError(f"lora_b must be finite ({self.d_out}, {self.rank}).")
            self.lora_b = b0
        else:
            self.lora_b = np.zeros((self.d_out, self.rank), dtype=np.float64)

        self.base_header_sha256: str = (
            str(base_header_sha256)
            if base_header_sha256 is not None
            else sha256_hex(f"eg2-base:{self.fleet_id}:{self.d_in}:{self.d_out}".encode("utf-8"))
        )

        # Adam optimizer state (resized cleanly on rank growth / MRL lift)
        self._m_a = np.zeros_like(self.lora_a)
        self._v_a = np.zeros_like(self.lora_a)
        self._m_b = np.zeros_like(self.lora_b)
        self._v_b = np.zeros_like(self.lora_b)
        self.train_steps: int = 0

        # Streaming residual surprise buffer for procedural rank expansion
        self._residual_buffer: list[np.ndarray] = []
        self._max_residual_buffer: int = 128
        self.mrl_dims_history: list[int] = [self.d_out]
        self.initial_loss: float | None = None
        self.last_loss: float | None = None
        self.initial_rank: int = self.rank

    @property
    def lora_scale(self) -> float:
        return self.alpha / float(self.rank)

    def _norm_inputs(self, x: np.ndarray) -> np.ndarray:
        return gemma_unit_offset_rms_norm(x, self.norm_weight, eps=self.eps).astype(np.float64)

    def forward_pre_norm(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(x_hat, h_a, z_unnorm)` for batch `x [N, d_in]`."""
        x_arr = np.asarray(x, dtype=np.float64)
        single = x_arr.ndim == 1
        x2 = x_arr[None, :] if single else x_arr
        if x2.ndim != 2 or x2.shape[1] != self.d_in:
            raise IntelligenceError(f"Expected input width {self.d_in}, got {x_arr.shape}.")
        x_hat = self._norm_inputs(x2)
        h_a = x_hat @ self.lora_a.T  # [N, r]
        if self.use_cuda and CUDA_BRIDGE is not None and CUDA_BRIDGE.available:
            base_out = _fast_matmul_f32(x_hat, self.base_weight.T, use_cuda=True).astype(np.float64)
        else:
            base_out = x_hat @ self.base_weight.T
        z = base_out + self.lora_scale * (h_a @ self.lora_b.T)
        return x_hat, h_a, z

    def embed(self, x: np.ndarray, *, mrl_dim: int | None = None) -> np.ndarray:
        """Compute L2-normalized embedding `E(x)` (optionally truncated to Matryoshka prefix `mrl_dim`)."""
        x_arr = np.asarray(x, dtype=np.float64)
        single = x_arr.ndim == 1
        _, _, z = self.forward_pre_norm(x_arr)
        if mrl_dim is not None:
            d = int(mrl_dim)
            if not (1 <= d <= self.d_out):
                raise IntelligenceError(f"mrl_dim={d} out of bounds [1, {self.d_out}].")
            z = z[:, :d]
        norms = np.sqrt(np.sum(z * z, axis=-1, keepdims=True) + 1e-12)
        emb = (z / norms).astype(np.float32)
        return emb[0] if single else emb

    def compute_residual_surprise(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Measure off-subspace residual energy of normalized inputs relative to `rowspan(lora_A)`.

        Returns `(mean_rel_residual, residual_vectors [N, d_in])`.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        x2 = x_arr[None, :] if x_arr.ndim == 1 else x_arr
        x_hat = self._norm_inputs(x2)
        # Orthonormal basis Q of rowspan(lora_a) via thin SVD
        _, s_vals, vt = np.linalg.svd(self.lora_a, full_matrices=False)
        keep = s_vals > 1e-10
        if np.any(keep):
            q_mat = vt[keep]  # [r_eff, d_in]
            proj = (x_hat @ q_mat.T) @ q_mat
            res = x_hat - proj
        else:
            res = x_hat.copy()
        x_norms = np.maximum(np.linalg.norm(x_hat, axis=-1), 1e-12)
        r_norms = np.linalg.norm(res, axis=-1)
        return float(np.mean(r_norms / x_norms)), res

    def _contrastive_loss_and_grads(
        self,
        queries: np.ndarray,
        positives: np.ndarray,
        negatives: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Exact analytic InfoNCE / cosine contrastive loss and `(grad_A, grad_B)`."""
        q_in = np.asarray(queries, dtype=np.float64)
        p_in = np.asarray(positives, dtype=np.float64)
        if q_in.ndim != 2 or p_in.ndim != 2 or q_in.shape != p_in.shape or q_in.shape[1] != self.d_in:
            raise IntelligenceError(f"queries and positives must both have shape [N, {self.d_in}].")
        n_batch = int(q_in.shape[0])
        if n_batch < 1:
            raise IntelligenceError("Contrastive batch must be non-empty.")

        q_hat, q_ha, q_z = self.forward_pre_norm(q_in)
        p_hat, p_ha, p_z = self.forward_pre_norm(p_in)

        q_rho = np.sqrt(np.sum(q_z * q_z, axis=-1, keepdims=True) + 1e-12)
        p_rho = np.sqrt(np.sum(p_z * p_z, axis=-1, keepdims=True) + 1e-12)
        q_e = q_z / q_rho
        p_e = p_z / p_rho

        inv_tau = 1.0 / self.temperature
        scale = self.lora_scale

        if negatives is None:
            if n_batch < 2:
                raise IntelligenceError("In-batch InfoNCE requires N >= 2 when negatives is None.")
            # Logits [N, N]: diag is positive
            logits = (q_e @ p_e.T) * inv_tau
            logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
            exp_l = np.exp(logits_shift)
            probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
            loss = float(-np.mean(np.log(np.maximum(np.diag(probs), 1e-15))))

            d_logits = probs.copy()
            d_logits[np.arange(n_batch), np.arange(n_batch)] -= 1.0
            d_logits /= float(n_batch)

            g_qe = (d_logits @ p_e) * inv_tau
            g_pe = (d_logits.T @ q_e) * inv_tau

            g_qz = (g_qe - np.sum(g_qe * q_e, axis=-1, keepdims=True) * q_e) / q_rho
            g_pz = (g_pe - np.sum(g_pe * p_e, axis=-1, keepdims=True) * p_e) / p_rho

            grad_b = scale * (g_qz.T @ q_ha + g_pz.T @ p_ha)
            grad_a = scale * ((g_qz @ self.lora_b).T @ q_hat + (g_pz @ self.lora_b).T @ p_hat)
            return loss, grad_a, grad_b

        neg_arr = np.asarray(negatives, dtype=np.float64)
        if neg_arr.ndim == 2:
            # Shared negatives [M, d_in] -> broadcast to [N, M, d_in]
            if neg_arr.shape[1] != self.d_in or neg_arr.shape[0] < 1:
                raise IntelligenceError(f"2D negatives must have shape [M>=1, {self.d_in}].")
            neg_3d = np.broadcast_to(neg_arr[None, :, :], (n_batch, neg_arr.shape[0], self.d_in)).copy()
        elif neg_arr.ndim == 3:
            if neg_arr.shape[0] != n_batch or neg_arr.shape[2] != self.d_in or neg_arr.shape[1] < 1:
                raise IntelligenceError(f"3D negatives must have shape [{n_batch}, M>=1, {self.d_in}].")
            neg_3d = neg_arr
        else:
            raise IntelligenceError("negatives must be 2D [M, d_in] or 3D [N, M, d_in].")

        m_neg = int(neg_3d.shape[1])
        neg_flat = neg_3d.reshape(n_batch * m_neg, self.d_in)
        n_hat, n_ha, n_z = self.forward_pre_norm(neg_flat)
        n_rho = np.sqrt(np.sum(n_z * n_z, axis=-1, keepdims=True) + 1e-12)
        n_e = (n_z / n_rho).reshape(n_batch, m_neg, self.d_out)

        # Candidates per query: [N, 1 + M, d_out]
        cand_e = np.concatenate([p_e[:, None, :], n_e], axis=1)
        logits = np.einsum("nd,nkd->nk", q_e, cand_e) * inv_tau
        logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits_shift)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        loss = float(-np.mean(np.log(np.maximum(probs[:, 0], 1e-15))))

        d_logits = probs.copy()
        d_logits[:, 0] -= 1.0
        d_logits /= float(n_batch)

        g_qe = np.einsum("nk,nkd->nd", d_logits, cand_e) * inv_tau
        g_cand_e = d_logits[:, :, None] * q_e[:, None, :] * inv_tau
        g_pe = g_cand_e[:, 0, :]
        g_ne = g_cand_e[:, 1:, :].reshape(n_batch * m_neg, self.d_out)
        n_e_flat = n_e.reshape(n_batch * m_neg, self.d_out)

        g_qz = (g_qe - np.sum(g_qe * q_e, axis=-1, keepdims=True) * q_e) / q_rho
        g_pz = (g_pe - np.sum(g_pe * p_e, axis=-1, keepdims=True) * p_e) / p_rho
        g_nz = (g_ne - np.sum(g_ne * n_e_flat, axis=-1, keepdims=True) * n_e_flat) / n_rho

        grad_b = scale * (g_qz.T @ q_ha + g_pz.T @ p_ha + g_nz.T @ n_ha)
        grad_a = scale * (
            (g_qz @ self.lora_b).T @ q_hat
            + (g_pz @ self.lora_b).T @ p_hat
            + (g_nz @ self.lora_b).T @ n_hat
        )
        return loss, grad_a, grad_b

    def evaluate_loss(
        self,
        queries: np.ndarray,
        positives: np.ndarray,
        negatives: np.ndarray | None = None,
    ) -> float:
        """Evaluate current InfoNCE contrastive loss without mutating parameters."""
        loss, _, _ = self._contrastive_loss_and_grads(queries, positives, negatives)
        return loss

    def train_step(
        self,
        queries: np.ndarray,
        positives: np.ndarray,
        negatives: np.ndarray | None = None,
        *,
        lr: float | None = None,
        beta1: float = 0.9,
        beta2: float = 0.999,
        adam_eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> dict[str, Any]:
        """Execute one online contrastive Adam step on `(lora_A, lora_B)` and record residual surprise."""
        loss_before, grad_a, grad_b = self._contrastive_loss_and_grads(queries, positives, negatives)
        if self.initial_loss is None:
            self.initial_loss = loss_before

        # Track streaming residual surprise on queries + positives for procedural rank expansion
        surp_q, res_q = self.compute_residual_surprise(queries)
        surp_p, res_p = self.compute_residual_surprise(positives)
        mean_surprise = 0.5 * (surp_q + surp_p)
        for row in np.vstack([res_q, res_p]):
            if float(np.linalg.norm(row)) > 1e-8:
                self._residual_buffer.append(row.copy())
        if len(self._residual_buffer) > self._max_residual_buffer:
            self._residual_buffer = self._residual_buffer[-self._max_residual_buffer :]

        self.train_steps += 1
        step_lr = self.learning_rate if lr is None else float(lr)
        if weight_decay > 0.0:
            grad_a = grad_a + weight_decay * self.lora_a
            grad_b = grad_b + weight_decay * self.lora_b

        t = self.train_steps
        self._m_a = beta1 * self._m_a + (1.0 - beta1) * grad_a
        self._v_a = beta2 * self._v_a + (1.0 - beta2) * (grad_a * grad_a)
        m_a_hat = self._m_a / (1.0 - beta1**t)
        v_a_hat = self._v_a / (1.0 - beta2**t)
        self.lora_a = self.lora_a - step_lr * m_a_hat / (np.sqrt(v_a_hat) + adam_eps)

        self._m_b = beta1 * self._m_b + (1.0 - beta1) * grad_b
        self._v_b = beta2 * self._v_b + (1.0 - beta2) * (grad_b * grad_b)
        m_b_hat = self._m_b / (1.0 - beta1**t)
        v_b_hat = self._v_b / (1.0 - beta2**t)
        self.lora_b = self.lora_b - step_lr * m_b_hat / (np.sqrt(v_b_hat) + adam_eps)

        loss_after = self.evaluate_loss(queries, positives, negatives)
        self.last_loss = loss_after
        return {
            "step": self.train_steps,
            "rank": self.rank,
            "d_out": self.d_out,
            "loss_before": loss_before,
            "loss_after": loss_after,
            "residual_surprise": mean_surprise,
            "grad_a_norm": float(np.linalg.norm(grad_a)),
            "grad_b_norm": float(np.linalg.norm(grad_b)),
        }

    def maybe_expand_rank(
        self,
        *,
        delta_r: int = 4,
        surprise_threshold: float = 0.25,
        max_rank: int = 64,
        probe_inputs: np.ndarray | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Monitor streaming residual surprise and procedurally expand rank `r -> r + delta_r`
        with **zero-disruption forward continuity** via orthogonal Oja/SVD `A_new` + zero-init `B_new`.
        """
        if delta_r < 1:
            raise IntelligenceError("delta_r must be >= 1.")
        if probe_inputs is not None:
            surprise, res_vecs = self.compute_residual_surprise(probe_inputs)
            for row in res_vecs:
                if float(np.linalg.norm(row)) > 1e-8:
                    self._residual_buffer.append(row.copy())
            if len(self._residual_buffer) > self._max_residual_buffer:
                self._residual_buffer = self._residual_buffer[-self._max_residual_buffer :]
        elif self._residual_buffer:
            mat = np.stack(self._residual_buffer, axis=0)
            surprise = float(np.mean(np.linalg.norm(mat, axis=-1)))
        else:
            surprise = 0.0

        rank_before = self.rank
        allowed_delta = min(int(delta_r), max(0, min(int(max_rank), self.d_in) - rank_before))
        if allowed_delta <= 0 or (not force and surprise < float(surprise_threshold)):
            return {
                "expanded": False,
                "rank_before": rank_before,
                "rank_after": rank_before,
                "residual_surprise": surprise,
            }

        # Extract top-delta_r principal directions from streaming residual buffer via SVD
        if self._residual_buffer:
            res_mat = np.stack(self._residual_buffer, axis=0)
            _, _, vt = np.linalg.svd(res_mat, full_matrices=False)
            n_svd = min(allowed_delta, vt.shape[0])
            cands = vt[:n_svd]
            if n_svd < allowed_delta:
                extra = self._rng.standard_normal((allowed_delta - n_svd, self.d_in))
                cands = np.vstack([cands, extra])
        else:
            cands = self._rng.standard_normal((allowed_delta, self.d_in))

        a_perp = _orthonormalize_against(cands, self.lora_a)
        eff_delta = int(a_perp.shape[0])
        if eff_delta == 0:
            return {
                "expanded": False,
                "rank_before": rank_before,
                "rank_after": rank_before,
                "residual_surprise": surprise,
            }

        rank_after = rank_before + eff_delta
        # Exact zero-disruption continuity:
        # (alpha / rank_after) * (B_old * (rank_after / rank_before)) @ A_old == (alpha / rank_before) * B_old @ A_old
        scale_ratio = float(rank_after) / float(rank_before)
        self.lora_a = np.vstack([self.lora_a, a_perp])
        self.lora_b = np.hstack([self.lora_b * scale_ratio, np.zeros((self.d_out, eff_delta), dtype=np.float64)])
        self.rank = rank_after

        # Expand Adam moments seamlessly
        self._m_a = np.vstack([self._m_a, np.zeros((eff_delta, self.d_in), dtype=np.float64)])
        self._v_a = np.vstack([self._v_a, np.zeros((eff_delta, self.d_in), dtype=np.float64)])
        self._m_b = np.hstack([self._m_b * scale_ratio, np.zeros((self.d_out, eff_delta), dtype=np.float64)])
        self._v_b = np.hstack([self._v_b * (scale_ratio**2), np.zeros((self.d_out, eff_delta), dtype=np.float64)])
        self._residual_buffer.clear()

        return {
            "expanded": True,
            "rank_before": rank_before,
            "rank_after": rank_after,
            "delta_r": eff_delta,
            "residual_surprise": surprise,
        }

    def expand_mrl_dim(self, d_new: int) -> dict[str, Any]:
        """Procedurally lift specialist head dimension `d_old -> d_new` (e.g. `128 -> 256 -> 512`)
        via zero-padded orthogonal lift so inner products on `[:d_old]` AND full cosine similarities
        are **preserved exactly** while opening `[d_old : d_new]` for subsequent online training.
        """
        target = int(d_new)
        if target <= self.d_out:
            raise IntelligenceError(f"expand_mrl_dim requires d_new ({target}) > current d_out ({self.d_out}).")
        d_old = self.d_out
        pad = target - d_old

        self.base_weight = np.vstack([self.base_weight, np.zeros((pad, self.d_in), dtype=np.float64)])
        self.lora_b = np.vstack([self.lora_b, np.zeros((pad, self.rank), dtype=np.float64)])
        self._m_b = np.vstack([self._m_b, np.zeros((pad, self.rank), dtype=np.float64)])
        self._v_b = np.vstack([self._v_b, np.zeros((pad, self.rank), dtype=np.float64)])
        self.d_out = target
        if target not in self.mrl_dims_history:
            self.mrl_dims_history = sorted({*self.mrl_dims_history, target})

        return {
            "d_old": d_old,
            "d_new": target,
            "mrl_dims": list(self.mrl_dims_history),
        }

    def export_tensor_dict(self) -> dict[str, np.ndarray]:
        """Return the live specialist weight dictionary ready for BF16 `.safetensors` packing."""
        pfx = self.specialist_id
        return {
            f"{pfx}.base_weight": np.ascontiguousarray(self.base_weight, dtype=np.float32),
            f"{pfx}.lora_A": np.ascontiguousarray(self.lora_a, dtype=np.float32),
            f"{pfx}.lora_B": np.ascontiguousarray(self.lora_b, dtype=np.float32),
            f"{pfx}.norm.weight": np.ascontiguousarray(self.norm_weight, dtype=np.float32),
        }

    def emit_safetensors_bytes(
        self,
        *,
        expansion_kind: str = "online_lora_train",
        specialist_count_before: int = 1,
        specialist_count_after: int = 1,
        rank_before: int | None = None,
        wh_min_cosine_ppm: int = 1_000_000,
        loss_before: float | None = None,
        loss_after: float | None = None,
        extra_metadata: Mapping[str, str] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Materialize live expanded specialist weights as a valid BF16 `.safetensors` binary
        and emit a verified canonical `vl.eg2-fleet-expansion.v1` receipt.
        """
        tensors = self.export_tensor_dict()
        meta: dict[str, str] = {
            "format": "pt",
            "vl_schema": EG2_EXPANSION_SCHEMA,
            "vl_fleet_id": self.fleet_id,
            "vl_specialist_id": self.specialist_id,
            "vl_rank": str(self.rank),
            "vl_d_in": str(self.d_in),
            "vl_d_out": str(self.d_out),
            "vl_lora_alpha": f"{self.alpha:.6g}",
        }
        if extra_metadata:
            for k, v in extra_metadata.items():
                meta[str(k)] = str(v)

        blob = pack_bf16_safetensors(tensors, metadata=meta, default_float_dtype="BF16")
        st_sha = sha256_hex(blob)

        lb_val = loss_before if loss_before is not None else (self.initial_loss if self.initial_loss is not None else 0.0)
        la_val = loss_after if loss_after is not None else (self.last_loss if self.last_loss is not None else lb_val)
        lb_ppm = max(0, int(round(float(lb_val) * 1_000_000.0)))
        la_ppm = max(0, int(round(float(la_val) * 1_000_000.0)))

        r_b = self.initial_rank if rank_before is None else int(rank_before)
        receipt = build_eg2_expansion_receipt(
            fleet_id=self.fleet_id,
            base_header_sha256=self.base_header_sha256,
            expansion_kind=expansion_kind,
            specialist_count_before=specialist_count_before,
            specialist_count_after=specialist_count_after,
            rank_before=r_b,
            rank_after=self.rank,
            mrl_dims=self.mrl_dims_history,
            loss_before_ppm=lb_ppm,
            loss_after_ppm=la_ppm,
            wh_min_cosine_ppm=wh_min_cosine_ppm,
            safetensors_sha256=st_sha,
            safetensors_bytes=len(blob),
            tensor_count=len(tensors),
        )
        return blob, receipt


__all__ = [
    "EG2_EXPANSION_REQUIRED_KEYS",
    "EG2_EXPANSION_SCHEMA",
    "OnlineSafetensorsExpander",
    "ProceduralSafetensorsSpaceMount",
    "VALID_EXPANSION_KINDS",
    "bf16_u16_to_f32",
    "build_eg2_expansion_receipt",
    "encode_tensor_bytes",
    "f32_to_bf16_u16",
    "gemma_unit_offset_rms_norm",
    "pack_bf16_safetensors",
    "verify_eg2_expansion_receipt",
]
