r"""Comm-to-Compute & Streaming Transit Substrates (`vl.transit`):
1. **M1 `QueueBackend` vs `ReferenceMailBackend`**: 10-opcode MailCPU storing registers in single-cell transport queues (`|Q| <= 1`).
2. **M2 `DelayLoopEngine` + RRNS CRT**: Redundant Residue Number System circulating 64-byte `!HHIQ` frames,
   recovering $V$ from any $\ge k$ surviving coprime slots, scrubbing lost slots, and switching across
   `memory`, `sensor` ($\Delta_{\text{slot}} = \max(1.0, \gamma \sigma_{\text{jitter}})$), and `processor`.
3. **`OnlineFlashStreamState`**: Exact associative log-sum-exp monoid $(m_A, \ell_A, O_A) \otimes (m_B, \ell_B, O_B)$.
4. **`VirtualMemoryMovementView`**: Contravariant index pullback reducing $\Theta(N)$ copies to $O(k + |D|)$ descriptor bytes.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import ctypes
from dataclasses import dataclass
import math
import struct
from typing import Any

from vl.accel import BRIDGE
from vl.canonical import domain_digest


class TransitSubstrateError(RuntimeError):
    """Raised on queue invariant violation, insufficient RRNS quorum, or invalid view bounds."""


# ============================================================================
# 1. M1 Queue-State Execution (`QueueBackend` vs `ReferenceMailBackend`)
# ============================================================================

@dataclass(frozen=True)
class MailInstruction:
    op: str  # LOAD_IMM, MOVE, ADD, SUB, MUL, XOR, AND, CMP_EQ, JMP_IF, HALT
    dst: str = ""
    a: str | int = 0
    b: str | int = 0


class ReferenceMailBackend:
    """Conventional dictionary-backed 10-opcode reference interpreter (64-bit unsigned words)."""

    MASK = (1 << 64) - 1

    def run(self, program: Sequence[MailInstruction], initial_regs: Mapping[str, int] | None = None) -> dict[str, int]:
        regs: dict[str, int] = {k: int(v) & self.MASK for k, v in (initial_regs or {}).items()}
        pc = 0
        steps = 0
        while 0 <= pc < len(program):
            if steps > 100_000:
                raise TransitSubstrateError("MailCPU step budget exceeded.")
            steps += 1
            ins = program[pc]
            op = ins.op
            if op == "LOAD_IMM":
                regs[ins.dst] = int(ins.a) & self.MASK
                pc += 1
            elif op == "MOVE":
                regs[ins.dst] = regs.get(str(ins.a), 0)
                pc += 1
            elif op == "ADD":
                regs[ins.dst] = (regs.get(str(ins.a), 0) + regs.get(str(ins.b), 0)) & self.MASK
                pc += 1
            elif op == "SUB":
                regs[ins.dst] = (regs.get(str(ins.a), 0) - regs.get(str(ins.b), 0)) & self.MASK
                pc += 1
            elif op == "MUL":
                regs[ins.dst] = (regs.get(str(ins.a), 0) * regs.get(str(ins.b), 0)) & self.MASK
                pc += 1
            elif op == "XOR":
                regs[ins.dst] = regs.get(str(ins.a), 0) ^ regs.get(str(ins.b), 0)
                pc += 1
            elif op == "AND":
                regs[ins.dst] = regs.get(str(ins.a), 0) & regs.get(str(ins.b), 0)
                pc += 1
            elif op == "CMP_EQ":
                regs[ins.dst] = 1 if regs.get(str(ins.a), 0) == regs.get(str(ins.b), 0) else 0
                pc += 1
            elif op == "JMP_IF":
                cond = regs.get(str(ins.a), 0)
                pc = int(ins.b) if cond != 0 else (pc + 1)
            elif op == "HALT":
                break
            else:
                raise TransitSubstrateError(f"Unknown MailCPU opcode {op!r}.")
        return regs


class QueueBackend:
    r"""M1 transport-mailbox interpreter: every register lives solely in a single-cell queue `|Q["reg:"+r]| <= 1`."""

    MASK = (1 << 64) - 1

    def __init__(self) -> None:
        self._mailboxes: dict[str, deque[int]] = {}

    def _box(self, reg: str) -> deque[int]:
        key = f"reg:{reg}"
        q = self._mailboxes.setdefault(key, deque())
        if len(q) > 1:
            raise TransitSubstrateError(f"QueueBackend invariant |Q[{key}]| <= 1 violated!")
        return q

    def _read_reg(self, reg: str) -> int:
        q = self._box(reg)
        if not q:
            return 0
        val = q.popleft()  # Destructive transport dequeue
        q.append(val)      # Re-circulate single token back into transit queue
        if len(q) > 1:
            raise TransitSubstrateError("QueueBackend single-cell invariant violated on recirculate.")
        return val

    def _write_reg(self, reg: str, val: int) -> None:
        q = self._box(reg)
        q.clear()
        q.append(int(val) & self.MASK)
        if len(q) != 1:
            raise TransitSubstrateError("QueueBackend single-cell invariant violated on write.")

    def run(self, program: Sequence[MailInstruction], initial_regs: Mapping[str, int] | None = None) -> dict[str, int]:
        self._mailboxes.clear()
        for k, v in (initial_regs or {}).items():
            self._write_reg(k, v)
        pc = 0
        steps = 0
        while 0 <= pc < len(program):
            if steps > 100_000:
                raise TransitSubstrateError("QueueBackend step budget exceeded.")
            steps += 1
            ins = program[pc]
            op = ins.op
            if op == "LOAD_IMM":
                self._write_reg(ins.dst, int(ins.a))
                pc += 1
            elif op == "MOVE":
                self._write_reg(ins.dst, self._read_reg(str(ins.a)))
                pc += 1
            elif op == "ADD":
                self._write_reg(ins.dst, self._read_reg(str(ins.a)) + self._read_reg(str(ins.b)))
                pc += 1
            elif op == "SUB":
                self._write_reg(ins.dst, self._read_reg(str(ins.a)) - self._read_reg(str(ins.b)))
                pc += 1
            elif op == "MUL":
                self._write_reg(ins.dst, self._read_reg(str(ins.a)) * self._read_reg(str(ins.b)))
                pc += 1
            elif op == "XOR":
                self._write_reg(ins.dst, self._read_reg(str(ins.a)) ^ self._read_reg(str(ins.b)))
                pc += 1
            elif op == "AND":
                self._write_reg(ins.dst, self._read_reg(str(ins.a)) & self._read_reg(str(ins.b)))
                pc += 1
            elif op == "CMP_EQ":
                self._write_reg(ins.dst, 1 if self._read_reg(str(ins.a)) == self._read_reg(str(ins.b)) else 0)
                pc += 1
            elif op == "JMP_IF":
                pc = int(ins.b) if self._read_reg(str(ins.a)) != 0 else (pc + 1)
            elif op == "HALT":
                break
            else:
                raise TransitSubstrateError(f"Unknown opcode {op!r}.")
        return {k[4:]: q[0] for k, q in self._mailboxes.items() if q}


# ============================================================================
# 2. M2 Delay-Line RRNS Path Memory, Jitter Sensor & In-Transit Processor
# ============================================================================

DEFAULT_RRNS_MODULI: tuple[int, ...] = (251, 257, 263, 269, 271, 277)
FRAME_STRUCT = struct.Struct("!HHIQ48s")  # 64-byte circulating delay-line frame


def encode_rrns(value: int, moduli: Sequence[int] = DEFAULT_RRNS_MODULI, k_required: int = 4) -> list[bytes]:
    if not (1 <= k_required <= len(moduli)):
        raise TransitSubstrateError("Invalid RRNS k_required.")
    for i in range(len(moduli)):
        for j in range(i + 1, len(moduli)):
            if math.gcd(moduli[i], moduli[j]) != 1:
                raise TransitSubstrateError("RRNS moduli must be pairwise coprime.")
    dynamic_range = math.prod(sorted(moduli)[:k_required])
    if not (0 <= value < dynamic_range):
        raise TransitSubstrateError(f"Value {value} outside RRNS k-slot dynamic range [0, {dynamic_range}).")
    frames: list[bytes] = []
    for slot_idx, m in enumerate(moduli):
        r = value % m
        frames.append(FRAME_STRUCT.pack(slot_idx, m, k_required, r, b"\x00" * 48))
    return frames


def recover_rrns(surviving_frames: Sequence[bytes], *, full_moduli: Sequence[int] = DEFAULT_RRNS_MODULI) -> tuple[int, list[bytes]]:
    """Recover `V` via CRT from `>= k` surviving 64-byte RRNS frames and scrub/regenerate all `n` slots."""
    parsed: dict[int, tuple[int, int, int]] = {}
    k_req: int | None = None
    for raw in surviving_frames:
        if len(raw) != 64:
            raise TransitSubstrateError("RRNS circulating frame must be exactly 64 bytes.")
        slot_idx, m, k, r, _ = FRAME_STRUCT.unpack(raw)
        if k_req is None:
            k_req = k
        elif k != k_req:
            raise TransitSubstrateError("Inconsistent k_required across RRNS slots.")
        parsed[slot_idx] = (m, k, r % m)

    if k_req is None or len(parsed) < k_req:
        raise TransitSubstrateError(
            f"RRNS erasure threshold exceeded: only {len(parsed)} surviving slots (< k={k_req})."
        )

    # Use first k_req surviving coprime slots for exact CRT reconstruction, then cross-check remaining surviving slots!
    chosen = [parsed[idx] for idx in sorted(parsed.keys())[:k_req]]
    big_m = math.prod(m for m, _, _ in chosen)
    acc = 0
    for m_i, _, r_i in chosen:
        m_hat = big_m // m_i
        inv = pow(m_hat, -1, m_i)
        acc = (acc + r_i * m_hat * inv) % big_m

    # Verify any redundant (> k_req) surviving slots agree (detects silent residue corruption!)
    for idx, (m_j, _, r_j) in parsed.items():
        if (acc % m_j) != r_j:
            raise TransitSubstrateError(f"RRNS syndrome mismatch on slot {idx}: {acc % m_j} != {r_j}.")

    scrubbed = encode_rrns(acc, full_moduli, k_req)
    return acc, scrubbed


class DelayLoopEngine:
    """Multi-mode delay-line path engine switching cleanly across `memory`, `sensor`, and `processor`."""

    def __init__(self, moduli: Sequence[int] = DEFAULT_RRNS_MODULI, k_required: int = 4) -> None:
        self.moduli = tuple(moduli)
        self.k_required = k_required
        self._frames: list[bytes] = []

    def write_memory(self, value: int) -> list[bytes]:
        self._frames = encode_rrns(value, self.moduli, self.k_required)
        return list(self._frames)

    def read_and_scrub(self, drop_indices: set[int] | None = None) -> int:
        surviving = [f for i, f in enumerate(self._frames) if not drop_indices or i not in drop_indices]
        val, scrubbed = recover_rrns(surviving, full_moduli=self.moduli)
        self._frames = scrubbed
        return val

    @staticmethod
    def calibrate_sensor_slot_ms(rtt_samples_ms: Sequence[float], gamma: float = 4.0) -> dict[str, float]:
        r"""Sensor mode: $\Delta_{\text{slot}} = \max(1.0\text{ ms},\; \gamma \cdot \sigma_{\text{jitter}})$."""
        if len(rtt_samples_ms) < 2:
            raise TransitSubstrateError("Sensor calibration requires >= 2 RTT samples.")
        mean = sum(rtt_samples_ms) / len(rtt_samples_ms)
        var = sum((x - mean) ** 2 for x in rtt_samples_ms) / len(rtt_samples_ms)
        sigma = math.sqrt(var)
        slot_ms = max(1.0, gamma * sigma)
        return {"mean_rtt_ms": mean, "sigma_jitter_ms": sigma, "slot_width_ms": slot_ms}

    @staticmethod
    def in_transit_process(op: str, left: int, right: int = 0, word_mask: int = (1 << 64) - 1) -> int:
        if op == "identity":
            return left & word_mask
        if op == "add":
            return (left + right) & word_mask
        if op == "sub":
            return (left - right) & word_mask
        if op == "mul":
            return (left * right) & word_mask
        if op == "xor":
            return (left ^ right) & word_mask
        if op == "and":
            return (left & right) & word_mask
        if op == "or":
            return (left | right) & word_mask
        raise TransitSubstrateError(f"Unsupported processor mode op {op!r}.")


# ============================================================================
# 3. Online Flash-Stream Commutative/Associative Log-Sum-Exp Monoid
# ============================================================================

class OnlineFlashStreamState:
    r"""Associative online softmax monoid $(m, \ell, O)$ with $4 T_q (2 + d_v)$-byte transit frames."""

    def __init__(self, m_max: Any, l_sum: Any, out_acc: Any) -> None:
        import numpy as np
        self.m = np.ascontiguousarray(m_max, dtype=np.float64)
        self.l = np.ascontiguousarray(l_sum, dtype=np.float64)
        self.o = np.ascontiguousarray(out_acc, dtype=np.float64)

    @classmethod
    def identity(cls, n_queries: int, d_val: int) -> "OnlineFlashStreamState":
        import numpy as np
        return cls(
            np.full((n_queries,), -np.inf, dtype=np.float64),
            np.zeros((n_queries,), dtype=np.float64),
            np.zeros((n_queries, d_val), dtype=np.float64),
        )

    @classmethod
    def from_scores_and_values(cls, scores_qk: Any, values_kv: Any) -> "OnlineFlashStreamState":
        """Lift one `(Q @ K^T / sqrt(d))` score block `[T_q, T_k]` and `V` `[T_k, d_v]` into monoid state.

        Safely maps causal-masked all-`-inf` query rows to the exact monoid identity `(-inf, 0.0, 0.0)`
        without `-inf - (-inf) = NaN` subtraction poisoning, while rejecting `NaN` and `+inf`.
        """
        import numpy as np
        s = np.asarray(scores_qk, dtype=np.float64)
        v = np.asarray(values_kv, dtype=np.float64)
        if s.ndim != 2 or v.ndim != 2 or s.shape[1] != v.shape[0]:
            raise TransitSubstrateError("Invalid shapes for OnlineFlashStreamState.from_scores_and_values.")
        if np.isnan(s).any() or np.isposinf(s).any() or not np.isfinite(v).all():
            raise TransitSubstrateError("OnlineFlashStreamState rejects NaN/+Inf scores and non-finite values.")
        if s.shape[1] == 0:
            return cls.identity(int(s.shape[0]), int(v.shape[1]))
        m = np.max(s, axis=-1)
        safe_m = np.where(np.isneginf(m), 0.0, m)
        w = np.where(np.isneginf(s), 0.0, np.exp(s - safe_m[:, None]))
        l_sum = np.sum(w, axis=-1)
        o_acc = w @ v
        return cls(m, l_sum, o_acc)

    def merge(self, other: "OnlineFlashStreamState") -> "OnlineFlashStreamState":
        import numpy as np
        if self.o.ndim != 2 or other.o.ndim != 2 or self.o.shape != other.o.shape:
            raise TransitSubstrateError("Mismatched out_acc shapes in OnlineFlashStreamState.merge.")
        n_q, d_v = int(self.o.shape[0]), int(self.o.shape[1])
        if d_v == 0:
            raise TransitSubstrateError("d_val must be >= 1 in OnlineFlashStreamState.merge.")
        if (
            self.m.shape != (n_q,)
            or self.l.shape != (n_q,)
            or other.m.shape != (n_q,)
            or other.l.shape != (n_q,)
        ):
            raise TransitSubstrateError("Mismatched m/l shapes in OnlineFlashStreamState.merge.")
        m_out = self.m.copy()
        l_out = self.l.copy()
        o_out = self.o.copy()
        if BRIDGE.is_native_loaded and BRIDGE._lib is not None:
            c_f64_p = ctypes.POINTER(ctypes.c_double)
            rc = BRIDGE._lib.vl_online_flash_merge_f64(
                n_q,
                d_v,
                ctypes.cast(m_out.ctypes.data, c_f64_p) if n_q > 0 else ctypes.cast(0, c_f64_p),
                ctypes.cast(l_out.ctypes.data, c_f64_p) if n_q > 0 else ctypes.cast(0, c_f64_p),
                ctypes.cast(o_out.ctypes.data, c_f64_p) if n_q > 0 else ctypes.cast(0, c_f64_p),
                ctypes.cast(other.m.ctypes.data, c_f64_p) if n_q > 0 else ctypes.cast(0, c_f64_p),
                ctypes.cast(other.l.ctypes.data, c_f64_p) if n_q > 0 else ctypes.cast(0, c_f64_p),
                ctypes.cast(other.o.ctypes.data, c_f64_p) if n_q > 0 else ctypes.cast(0, c_f64_p),
            )
            if rc != 0:
                raise TransitSubstrateError(f"vl_online_flash_merge_f64 failed (rc={rc}).")
            return OnlineFlashStreamState(m_out, l_out, o_out)

        if (
            not np.isfinite(o_out).all()
            or not np.isfinite(other.o).all()
            or np.isnan(m_out).any()
            or np.isnan(other.m).any()
            or np.isposinf(m_out).any()
            or np.isposinf(other.m).any()
            or not np.isfinite(l_out).all()
            or not np.isfinite(other.l).all()
            or (l_out < 0.0).any()
            or (other.l < 0.0).any()
            or not (np.isneginf(m_out) == (l_out == 0.0)).all()
            or not (np.isneginf(other.m) == (other.l == 0.0)).all()
        ):
            raise TransitSubstrateError("Invalid non-finite or malformed identity state in OnlineFlashStreamState.merge.")

        m_new = np.maximum(m_out, other.m)
        safe_m_new = np.where(np.isneginf(m_new), 0.0, m_new)
        wa = np.where(np.isneginf(m_out), 0.0, np.exp(m_out - safe_m_new))
        wb = np.where(np.isneginf(other.m), 0.0, np.exp(other.m - safe_m_new))
        l_merged = wa * l_out + wb * other.l
        o_merged = wa[:, None] * o_out + wb[:, None] * other.o
        if not np.isfinite(l_merged).all() or not np.isfinite(o_merged).all():
            raise TransitSubstrateError("Merged OnlineFlashStreamState overflowed float64.")
        return OnlineFlashStreamState(m_new, l_merged, o_merged)

    def normalize(self) -> Any:
        import numpy as np
        denom = np.where(self.l[:, None] > 0.0, self.l[:, None], 1.0)
        return np.where(self.l[:, None] > 0.0, self.o / denom, 0.0)

    @property
    def transit_frame_bytes(self) -> int:
        n_q, d_v = int(self.o.shape[0]), int(self.o.shape[1])
        return 4 * n_q * (2 + d_v)


# ============================================================================
# 4. Contravariant `VirtualMemoryMovementView` (Zero Intermediate Materialization)
# ============================================================================

@dataclass(frozen=True)
class VirtualMemoryMovementView:
    r"""Contravariant index pullback $V_{\sigma}(A)[i] = A[\sigma(i)]$ where $\sigma(i) = \text{offset} + \text{stride} \cdot i$.

    Composes slice, reverse, and strided subviews in $O(1)$ descriptor updates ($O(k + |D|)$ bytes)
    without copying or materializing the underlying $\Theta(N)$ backing buffer.
    """

    base_array: Any
    length: int
    offset: int = 0
    stride: int = 1
    transform_depth: int = 0

    def __post_init__(self) -> None:
        if self.length < 0:
            raise TransitSubstrateError("VirtualMemoryMovementView length must be >= 0.")
        if self.length > 0:
            first = self.offset
            last = self.offset + (self.length - 1) * self.stride
            n_base = len(self.base_array)
            if not (0 <= first < n_base and 0 <= last < n_base):
                raise TransitSubstrateError("Pullback index range exceeds base_array bounds.")

    @classmethod
    def wrap(cls, base_array: Any) -> "VirtualMemoryMovementView":
        return cls(base_array=base_array, length=len(base_array), offset=0, stride=1, transform_depth=0)

    def reverse(self) -> "VirtualMemoryMovementView":
        if self.length == 0:
            return self
        new_off = self.offset + (self.length - 1) * self.stride
        return VirtualMemoryMovementView(
            base_array=self.base_array,
            length=self.length,
            offset=new_off,
            stride=-self.stride,
            transform_depth=self.transform_depth + 1,
        )

    def slice_step(self, start: int = 0, stop: int | None = None, step: int = 1) -> "VirtualMemoryMovementView":
        if step == 0:
            raise TransitSubstrateError("step cannot be 0.")
        rng = range(self.length)[start:stop:step]
        new_len = len(rng)
        if new_len == 0:
            return VirtualMemoryMovementView(self.base_array, 0, 0, 1, self.transform_depth + 1)
        new_off = self.offset + rng.start * self.stride
        new_stride = self.stride * rng.step
        return VirtualMemoryMovementView(
            base_array=self.base_array,
            length=new_len,
            offset=new_off,
            stride=new_stride,
            transform_depth=self.transform_depth + 1,
        )

    @property
    def descriptor_bytes(self) -> int:
        raw = domain_digest(
            "vl.vmm-descriptor.v1",
            {"depth": self.transform_depth, "length": self.length, "offset": self.offset, "stride": self.stride},
        )
        # Compact 32-byte structural descriptor (3x int64 + depth)
        _ = raw
        return 32

    def read_at(self, virtual_idx: int) -> Any:
        if not (0 <= virtual_idx < self.length):
            raise IndexError("virtual_idx out of range.")
        return self.base_array[self.offset + virtual_idx * self.stride]

    def reduce_weighted_sum(self, sparse_indices: Sequence[int], weights: Sequence[float] | None = None) -> float:
        """Evaluate sparse linear functional over virtual coordinates in `O(|sparse_indices|)` reads."""
        total = 0.0
        for pos, v_idx in enumerate(sparse_indices):
            val = float(self.read_at(v_idx))
            w = 1.0 if weights is None else float(weights[pos])
            total += w * val
        return total

    def reduce_full_sum(self) -> float:
        """Exact contiguous/strided zero-copy NumPy view sum without intermediate copies."""
        import numpy as np
        if isinstance(self.base_array, np.ndarray):
            if self.length == 0:
                return 0.0
            stop_idx = self.offset + self.length * self.stride
            # Python slice stop=-1 when stride < 0 and stop_idx == -1 requires None!
            stop_arg = None if (self.stride < 0 and stop_idx < 0) else stop_idx
            view = self.base_array[self.offset:stop_arg:self.stride]
            assert view.base is self.base_array or self.base_array.base is not None
            return float(np.sum(view, dtype=np.float64))
        return math.fsum(float(self.read_at(i)) for i in range(self.length))
