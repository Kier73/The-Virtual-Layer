r"""Stage 14 Pillar 1 — 24-Bit Virtual Locus Bijection, Rendezvous Hashing & Sparse VM Cell
(`adapters/fab16m_mesh/locus.py`).

Governing Equations:
1. Full 24-bit Virtual Address Space & Usable IPv4 `/8` Loopback Bijection:
   $$|\mathcal{V}| = 2^{24} = 16{,}777{,}216, \qquad \mathcal{V}_{\mathrm{lo}} = [1, 16{,}777{,}214],$$
   $$\phi(v) = \text{``127.}\lfloor v / 2^{16}\rfloor.\lfloor (v \bmod 2^{16}) / 2^8\rfloor.(v \bmod 2^8)\text{''}, \qquad
     \phi^{-1}(\text{127.}a.b.c) = (a \ll 16) \mid (b \ll 8) \mid c.$$
2. Deterministic Rendezvous Hashing (Highest Random Weight, HRW):
   $$r^*(v) = \arg\max_{r \in \mathcal{R}}
     \operatorname{SHA256}\!\bigl(\text{``vl.fab16m.hrw.v1''} \parallel \texttt{0x00} \parallel \operatorname{u32be}(v) \parallel \texttt{0x00} \parallel \operatorname{utf8}(r)\bigr).$$
3. Sparse Algebraic Jump Clock ($O(1)$ Dormant Wake):
   $$\tau_{k+1} = \tau_k + \Delta_k \cdot s, \qquad \mathbf{s}(\tau_{k+1}) = \mathcal{L}^{(\Delta_k)}(\mathbf{s}(\tau_k)).$$
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import re
import struct
from typing import Any

import numpy as np

from vl.capsule import KeyStateCapsule

ADDRESS_SPACE_SIZE: int = 1 << 24  # 16,777,216
MIN_LOOPBACK_LOCUS: int = 1
MAX_LOOPBACK_LOCUS: int = ADDRESS_SPACE_SIZE - 2  # 16,777,214 (127.255.255.254)

# Deterministic LCG modulus (large prime < 2^63) for locus-seeded VLKC capsules
_LOCUS_LCG_MODULUS: int = (1 << 61) - 1  # Mersenne prime 2^61 - 1
_LOCUS_LCG_A_BASE: int = 6364136223846793005 % _LOCUS_LCG_MODULUS
_LOCUS_LCG_C_BASE: int = 1442695040888963407 % _LOCUS_LCG_MODULUS

_IPV4_STRICT_RE = re.compile(r"\A127\.(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,2})\Z")


class Fab16MLocusError(ValueError):
    """Raised on invalid 24-bit locus IDs, loopback IPv4 addresses, or HRW inputs."""


def _req_strict_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise Fab16MLocusError(f"{label} must be a strict int (not bool), got {type(value).__name__}.")
    return value


def validate_locus_id(locus_id: int) -> int:
    """Validate that `locus_id` is a strict integer in `[0, 16_777_215]`."""
    v = _req_strict_int(locus_id, "locus_id")
    if not (0 <= v < ADDRESS_SPACE_SIZE):
        raise Fab16MLocusError(
            f"locus_id={v} out of 24-bit address space [0, {ADDRESS_SPACE_SIZE - 1}]."
        )
    return v


def locus_to_loopback_ipv4(v: int) -> str:
    """Bijectively map `v in [1, 16_777_214]` to canonical IPv4 loopback `'127.a.b.c'`."""
    iv = _req_strict_int(v, "v")
    if not (MIN_LOOPBACK_LOCUS <= iv <= MAX_LOOPBACK_LOCUS):
        raise Fab16MLocusError(
            f"Loopback locus v={iv} outside usable /8 range [{MIN_LOOPBACK_LOCUS}, {MAX_LOOPBACK_LOCUS}]."
        )
    a = (iv >> 16) & 0xFF
    b = (iv >> 8) & 0xFF
    c = iv & 0xFF
    return f"127.{a}.{b}.{c}"


def loopback_ipv4_to_locus(ip: str) -> int:
    """Bijectively invert canonical IPv4 loopback `'127.a.b.c'` back to `v in [1, 16_777_214]`."""
    if type(ip) is not str:
        raise Fab16MLocusError(f"ip must be a str, got {type(ip).__name__}.")
    m = _IPV4_STRICT_RE.fullmatch(ip)
    if m is None:
        raise Fab16MLocusError(f"Invalid canonical 127.a.b.c loopback IPv4 address: {ip!r}.")
    a, b, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (0 <= a <= 255 and 0 <= b <= 255 and 0 <= c <= 255):
        raise Fab16MLocusError(f"IPv4 octet out of [0, 255] range in {ip!r}.")
    v = (a << 16) | (b << 8) | c
    if not (MIN_LOOPBACK_LOCUS <= v <= MAX_LOOPBACK_LOCUS):
        raise Fab16MLocusError(
            f"Reserved loopback address {ip!r} (locus={v}) outside [{MIN_LOOPBACK_LOCUS}, {MAX_LOOPBACK_LOCUS}]."
        )
    return v


def _hrw_weight(locus_id: int, realizer: str) -> bytes:
    h = hashlib.sha256()
    h.update(b"vl.fab16m.hrw.v1\x00")
    h.update(struct.pack("!I", locus_id))
    h.update(b"\x00")
    h.update(realizer.encode("utf-8", errors="strict"))
    return h.digest()


def select_realizer(locus_id: int, realizers: Sequence[str]) -> str:
    """Deterministically select one realizer for `locus_id` via Rendezvous Hashing (HRW).

    Order-independent across `realizers` and minimally disruptive (only 1/|R| loci remap on
    membership changes).
    """
    v = validate_locus_id(locus_id)
    if not realizers:
        raise Fab16MLocusError("select_realizer requires a non-empty realizers sequence.")
    unique_realizers: list[str] = []
    seen: set[str] = set()
    for r in realizers:
        if type(r) is not str or not r.strip():
            raise Fab16MLocusError(f"Invalid realizer identifier: {r!r}.")
        if r not in seen:
            seen.add(r)
            unique_realizers.append(r)

    best_realizer = unique_realizers[0]
    best_key = (_hrw_weight(v, best_realizer), best_realizer)
    for r in unique_realizers[1:]:
        cand_key = (_hrw_weight(v, r), r)
        if cand_key > best_key:
            best_key = cand_key
            best_realizer = r
    return best_realizer


def rank_realizers(locus_id: int, realizers: Sequence[str]) -> list[str]:
    """Return all unique `realizers` sorted descending by Rendezvous Hashing weight for `locus_id`."""
    v = validate_locus_id(locus_id)
    if not realizers:
        raise Fab16MLocusError("rank_realizers requires a non-empty realizers sequence.")
    seen: set[str] = set()
    unique: list[str] = []
    for r in realizers:
        if type(r) is not str or not r.strip():
            raise Fab16MLocusError(f"Invalid realizer identifier: {r!r}.")
        if r not in seen:
            seen.add(r)
            unique.append(r)
    return sorted(unique, key=lambda r: (_hrw_weight(v, r), r), reverse=True)


@dataclass
class SparseClock:
    """Algebraic jump clock for sparse virtual loci.

    Dormant VMs consume zero CPU; waking advances `current_tick` in O(1) via
    `current_tick += delta_steps * stride`.
    """

    origin: int = 0
    stride: int = 1
    current_tick: int = 0
    total_jumped_steps: int = 0
    wake_count: int = 0
    last_jump_delta: int = 0

    def __post_init__(self) -> None:
        _req_strict_int(self.origin, "SparseClock.origin")
        _req_strict_int(self.stride, "SparseClock.stride")
        _req_strict_int(self.current_tick, "SparseClock.current_tick")
        _req_strict_int(self.total_jumped_steps, "SparseClock.total_jumped_steps")
        _req_strict_int(self.wake_count, "SparseClock.wake_count")
        _req_strict_int(self.last_jump_delta, "SparseClock.last_jump_delta")
        if self.stride < 1:
            raise Fab16MLocusError("SparseClock.stride must be >= 1.")

    def jump(self, delta_steps: int) -> int:
        """Advance clock by `delta_steps` in O(1) and return the new `current_tick`."""
        delta = _req_strict_int(delta_steps, "delta_steps")
        if delta < 0:
            raise Fab16MLocusError("SparseClock.jump requires delta_steps >= 0.")
        self.current_tick += delta * self.stride
        self.total_jumped_steps += delta
        self.wake_count += 1
        self.last_jump_delta = delta
        return self.current_tick

    def clone(self) -> SparseClock:
        return SparseClock(
            origin=self.origin,
            stride=self.stride,
            current_tick=self.current_tick,
            total_jumped_steps=self.total_jumped_steps,
            wake_count=self.wake_count,
            last_jump_delta=self.last_jump_delta,
        )


def build_locus_capsule(locus_id: int, *, tick: int = 0) -> KeyStateCapsule:
    """Deterministically synthesize a jumpable `lcg_mod` `KeyStateCapsule` for any 24-bit locus."""
    v = validate_locus_id(locus_id)
    seed_digest = hashlib.sha256(b"vl.fab16m.locus-seed.v1\x00" + struct.pack("!I", v)).digest()
    x0_raw, a_off, c_off = struct.unpack("!QQQ", seed_digest[:24])
    m = _LOCUS_LCG_MODULUS
    # Keep multiplier odd & >= 3 so orbit is non-degenerate
    a = ((_LOCUS_LCG_A_BASE ^ (a_off & 0xFFFF_FFFF)) | 1) % m
    if a < 3:
        a = 3
    c = ((_LOCUS_LCG_C_BASE + (c_off & 0xFFFF_FFFF)) | 1) % m
    x0 = (x0_raw + v + 1) % m
    return KeyStateCapsule.from_lcg(
        capsule_id=f"fab16m:locus:{v:08x}",
        a=a,
        c=c,
        modulus=m,
        x0=x0,
        clock_id=f"obs.fab16m.{v:08x}",
        origin=0,
        stride=1,
        tick=tick,
        intention_scope=f"fab16m:vm:{v}",
    )


def synthesize_locus_vector(locus_id: int, dim: int) -> np.ndarray:
    """Deterministically synthesize a unit-norm `dim`-dimensional semantic anchor for `locus_id`.

    Uses a Matryoshka-compatible prefix construction so the first `d_coarse` coordinates
    are independent of `dim >= d_coarse`.
    """
    v = validate_locus_id(locus_id)
    d = _req_strict_int(dim, "dim")
    if d < 1:
        raise Fab16MLocusError("dim must be >= 1.")
    # Generate 32-byte blocks deterministically by block index so prefixes are exact
    vals = np.empty(d, dtype=np.float64)
    n_blocks = (d + 7) // 8
    idx = 0
    for blk in range(n_blocks):
        digest = hashlib.sha256(
            b"vl.fab16m.locus-vec.v1\x00" + struct.pack("!II", v, blk)
        ).digest()
        words = struct.unpack("!8i", digest)
        for w in words:
            if idx >= d:
                break
            # Map signed int32 to [-1, 1]
            vals[idx] = float(w) / 2147483648.0
            idx += 1
    norm = float(np.linalg.norm(vals))
    if norm > 1e-12:
        vals /= norm
    return vals.astype(np.float32)


@dataclass
class SparseVMCell:
    """Lightweight copy-on-write VM cell for one 24-bit virtual locus.

    Dormant cells are never instantiated in RAM; on wake, a `SparseVMCell` carries its
    `KeyStateCapsule` (`VLKC`), `SparseClock`, specialist/LoRA handle, and copy-on-write
    semantic vector.
    """

    locus_id: int
    vlkc_capsule: KeyStateCapsule
    virtual_clock: SparseClock = field(default_factory=SparseClock)
    specialist_handle: str = "vl_core"
    specialist_vector: np.ndarray | None = None
    realizer_hint: str = "python_exact"
    dirty: bool = False
    _cow_shared: bool = True

    def __post_init__(self) -> None:
        validate_locus_id(self.locus_id)
        if self.specialist_vector is not None:
            vec = self.specialist_vector
            if not (isinstance(vec, np.ndarray) and vec.dtype == np.float32 and vec.ndim == 1):
                vec = np.asarray(vec, dtype=np.float32).ravel()
            if vec.flags.writeable:
                vec.setflags(write=False)
            self.specialist_vector = vec

    @property
    def loopback_ipv4(self) -> str | None:
        """Return `'127.a.b.c'` if `locus_id` is in `[1, 16_777_214]`, else `None`."""
        if MIN_LOOPBACK_LOCUS <= self.locus_id <= MAX_LOOPBACK_LOCUS:
            return locus_to_loopback_ipv4(self.locus_id)
        return None

    @classmethod
    def spawn(
        cls,
        locus_id: int,
        *,
        specialist_handle: str = "vl_core",
        specialist_vector: np.ndarray | None = None,
        realizer_hint: str = "python_exact",
        dim: int = 256,
    ) -> SparseVMCell:
        v = validate_locus_id(locus_id)
        cap = build_locus_capsule(v, tick=0)
        vec = (
            synthesize_locus_vector(v, dim)
            if specialist_vector is None
            else np.asarray(specialist_vector, dtype=np.float32).ravel()
        )
        return cls(
            locus_id=v,
            vlkc_capsule=cap,
            virtual_clock=SparseClock(origin=0, stride=1, current_tick=0),
            specialist_handle=str(specialist_handle),
            specialist_vector=vec,
            realizer_hint=str(realizer_hint),
            dirty=False,
            _cow_shared=True,
        )

    def copy_on_write_update_vector(self, new_vector: np.ndarray) -> None:
        """Copy-on-write mutation of `specialist_vector`, detaching from any shared buffer."""
        vec = np.array(new_vector, dtype=np.float32, copy=True).ravel()
        vec.setflags(write=False)
        self.specialist_vector = vec
        self._cow_shared = False
        self.dirty = True

    def wake_and_jump(
        self,
        delta_steps: int,
        *,
        interpreter: str = "auto",
    ) -> dict[str, Any]:
        """Wake this sparse VM and algebraically jump `delta_steps` in O(1)."""
        delta = _req_strict_int(delta_steps, "delta_steps")
        if delta < 0:
            raise Fab16MLocusError("delta_steps must be >= 0.")
        next_cap, nav_report = self.vlkc_capsule.navigate(delta, interpreter=interpreter)
        self.vlkc_capsule = next_cap
        new_tick = self.virtual_clock.jump(delta)
        self.dirty = True
        return {
            **nav_report,
            "locus_id": self.locus_id,
            "virtual_tick": new_tick,
            "wake_count": self.virtual_clock.wake_count,
        }

    def snapshot_cow(self) -> SparseVMCell:
        """Create an O(1) copy-on-write clone sharing immutable capsule and read-only vector."""
        return SparseVMCell(
            locus_id=self.locus_id,
            vlkc_capsule=self.vlkc_capsule,
            virtual_clock=self.virtual_clock.clone(),
            specialist_handle=self.specialist_handle,
            specialist_vector=self.specialist_vector,
            realizer_hint=self.realizer_hint,
            dirty=False,
            _cow_shared=True,
        )


__all__ = [
    "ADDRESS_SPACE_SIZE",
    "MAX_LOOPBACK_LOCUS",
    "MIN_LOOPBACK_LOCUS",
    "Fab16MLocusError",
    "SparseClock",
    "SparseVMCell",
    "build_locus_capsule",
    "locus_to_loopback_ipv4",
    "loopback_ipv4_to_locus",
    "rank_realizers",
    "select_realizer",
    "synthesize_locus_vector",
    "validate_locus_id",
]
