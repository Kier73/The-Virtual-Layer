r"""Causal Kernel Navigation (`CKN-001`, refactored from `In-Formation-Space-main/experiments/CKN-001`):
*Invest memory into causality.*

Four mathematically distinct tiers united under a single operational law:
1. **Tier A (`Rule90FrobeniusKernel`)**: Algebraic sparse causal kernel over $\mathbb{F}_2[S]$ where
   $$(S + S^{-1})^{2^k} = S^{2^k} + S^{-2^k}$$
   jumps $N = 1{,}000{,}003$ cells across $t = 10^{18}$ ticks in $\operatorname{popcount}(t) = 24$ native
   Rust XOR passes (verified against direct iteration, Lucas/Kummer binomial submasks, and semigroup law).
2. **Tier B (`RhoOrbitAtlas`)**: Zero-algebra complete functional-graph decomposition $(h, \lambda, \text{entry}, \text{pos})$
   built in single-pass $O(N)$ native Rust (`vl_rho_atlas_build_i32`), supporting $O(1)$ arbitrary-horizon
   forward jumps ($t = 10^{18}$) AND $O(\log \lambda)$ exact inverse queries *"smallest $t$ where $O(f^t(x)) = y$"*
   including mathematical proofs of `"never"`.
3. **Tier C (`causality_anf_profile` — Putnam Guard)**: Measures exact light-cone ANF degree and monomial
   growth across Elementary Cellular Automata rules to separate compact navigable pockets (Rules 90, 150)
   from exponential/universal chaotic rules (Rules 30, 110).
4. **Tier D (`CausalStreamMonoid`)**: Late-binding associative DFA/KMP segment transfer monoid
   $$(A \otimes B)[q] = \bigl(B.\text{end}[A.\text{end}[q]],\; A.\text{cnt}[q] + B.\text{cnt}[A.\text{end}[q]]\bigr)$$
   proving that out-of-order segment arrival yields exact results when composed by causal index, and
   fails deterministically if composed in arrival order.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vl.accel import BRIDGE
from vl.canonical import domain_digest, sha256_hex


def _np() -> Any:
    import numpy as np

    return np


class CausalKernelError(ValueError):
    """Raised on invalid cellular state, out-of-bounds transition, or chaotic kernel refusal."""


# ============================================================================
# Tier A — Sparse Frobenius Algebraic Kernel (Rule 90 on Ring Z/nZ)
# ============================================================================


@dataclass(frozen=True)
class Rule90NavigationReceipt:
    cells: int
    steps: int
    popcount: int
    nav_seconds: float
    bit_ops_navigate: int
    bit_ops_iterate: int
    result_digest: str


def rule90_step(x: Any) -> Any:
    """Single direct Rule 90 tick on a binary ring."""
    np = _np()
    arr = np.asarray(x, dtype=np.uint8)
    return np.roll(arr, 1) ^ np.roll(arr, -1)


def rule90_navigate(x0: Any, steps: int) -> tuple[Any, Rule90NavigationReceipt]:
    """Jump binary ring `x0` forward by `steps` ticks using `vl-core` Frobenius expansion."""
    np = _np()
    arr = np.ascontiguousarray(x0, dtype=np.uint8)
    t0 = time.perf_counter()
    y = BRIDGE.rule90_navigate_u8(arr, steps)
    dt = time.perf_counter() - t0
    n_cells = int(arr.size)
    pop = int(steps.bit_count())
    receipt = Rule90NavigationReceipt(
        cells=n_cells,
        steps=steps,
        popcount=pop,
        nav_seconds=dt,
        bit_ops_navigate=pop * n_cells,
        bit_ops_iterate=steps * n_cells,
        result_digest=domain_digest(
            "vl.ckn001.rule90.v1",
            {"cells": n_cells, "sha": sha256_hex(y.tobytes()), "steps": str(steps)},
        ),
    )
    return y, receipt


def rule90_lucas_oracle_cell(x0: Any, steps: int, cell_index: int) -> tuple[int, int]:
    r"""Independent Lucas/Kummer binomial-parity oracle for a single cell $f^t(x_0)_i$:
    $$f^t(x_0)_i = \bigoplus_{j \preceq_{\text{bit}} t} x_0\bigl[(i + t - 2j) \bmod n\bigr].$$
    Returns `(bit_value, submask_count)`. Requires `steps.bit_count() <= 24`.
    """
    np = _np()
    arr = np.asarray(x0, dtype=np.uint8)
    n = int(arr.size)
    pop = int(steps.bit_count())
    if pop > 24:
        raise CausalKernelError(f"Lucas submask oracle requires popcount(steps) <= 24 (got {pop}).")
    sub = np.zeros(1, dtype=np.int64)
    rem = steps
    bit = 0
    while rem:
        if rem & 1:
            sub = np.concatenate([sub, sub + (1 << bit)])
        rem >>= 1
        bit += 1
    base = (int(cell_index) + (steps % n)) % n
    indices = (base - (2 * sub) % n) % n
    return int(np.bitwise_xor.reduce(arr[indices])), int(sub.size)


# ============================================================================
# Tier B — Zero-Algebra Functional Graph Rho-Orbit Atlas (Forward + Inverse + "Never")
# ============================================================================


def build_ckn_nonlinear_vm_map(*, reg_bits: int = 9) -> tuple[Any, int]:
    r"""Build the 16-instruction branching, non-linear, non-invertible CKN-001 Tier B VM transition map.

    State packs `(A, B, pc)` where `A, B in [0, 2^reg_bits)` and `pc in [0, 16)`:
    - Default `reg_bits = 9` gives the full 22-bit (`4,194,304`-state) CKN-001 VM (`B <- B^2 + 1`).
    - Smaller `reg_bits = 6` (`65,536` states) or `7` (`262,144` states) runs in milliseconds for fast tests.
    Returns `(f_next_int32, obs_modulus)` where observer projection is `O(s) = A = s & (2^reg_bits - 1)`.
    """
    np = _np()
    if not (3 <= reg_bits <= 10):
        raise CausalKernelError("reg_bits must be in [3, 10].")
    m_mask = (1 << reg_bits) - 1
    n_states = 1 << (2 * reg_bits + 4)
    s = np.arange(n_states, dtype=np.int64)
    reg_a = s & m_mask
    reg_b = (s >> reg_bits) & m_mask
    pc = (s >> (2 * reg_bits)) & 15

    rot_l = min(2, reg_bits - 1)
    rot_r = reg_bits - rot_l
    rot_b = ((reg_b << rot_l) | (reg_b >> rot_r)) & m_mask

    na, nb, npc = reg_a.copy(), reg_b.copy(), (pc + 1) & 15
    c = [pc == k for k in range(16)]
    na = np.where(c[0], (reg_a + reg_b) & m_mask, na)
    nb = np.where(c[1], rot_b ^ reg_a, nb)
    npc = np.where(c[2] & ((reg_a & 1) == 1), 5, npc)
    na = np.where(c[3], (reg_a * 5 + 3) & m_mask, na)
    npc = np.where(c[4], 7, npc)
    nb = np.where(c[5], (reg_b + 77) & m_mask, nb)
    na = np.where(c[6], reg_a ^ (reg_b >> min(3, reg_bits - 1)), na)
    npc = np.where(c[7] & (reg_a > reg_b), 10, npc)
    nb = np.where(c[8], (reg_b * reg_b + 1) & m_mask, nb)
    npc = np.where(c[9], 11, npc)
    na = np.where(c[10], (reg_a - reg_b) & m_mask, na)
    nb = np.where(c[11], reg_b ^ (0x155 & m_mask), nb)
    npc = np.where(c[12] & (((reg_a ^ reg_b) & 7) == 0), 0, npc)
    na = np.where(c[13], (reg_a >> 1) | ((reg_b & 1) << (reg_bits - 1)), na)
    nb = np.where(c[14], (reg_b + reg_a) & m_mask, nb)
    npc = np.where(c[15], 0, npc)
    f_next = (na | (nb << reg_bits) | (npc << (2 * reg_bits))).astype(np.int32)
    return f_next, 1 << reg_bits


class RhoOrbitAtlas:
    r"""Complete functional-graph orbit atlas $(h, \lambda, \text{entry}, \text{pos})$ for arbitrary finite maps.

    Answers:
    - `forward(x, t)` for arbitrary $t \in \mathbb{N}$ (e.g. $t = 10^{18}$) in $O(1)$ once on cycle (or $O(t)$ on tail).
    - `forward_all(t)` for all $N$ states simultaneously (when $t \ge \max h$) in $O(N)$.
    - `first_hit(x, target_obs) -> int | None`: exact first tick $t \ge 0$ where $O(f^t(x)) = \text{target\_obs}$,
      or `None` as a complete mathematical proof that `target_obs` is **never** reached for any $t \ge 0$.
    """

    def __init__(
        self,
        f_next: Any,
        obs_values: Any,
        obs_modulus: int,
        *,
        height: Any,
        entry: Any,
        cyc_id: Any,
        pos: Any,
        cycle_order: Any,
        cycle_starts: Any,
        cycle_lens: Any,
        inv_key: Any,
        inv_pos: Any,
        build_seconds: float,
    ) -> None:
        self.f_next = f_next
        self.obs_values = obs_values
        self.obs_modulus = obs_modulus
        self.n_states = int(f_next.size)
        self.height = height
        self.entry = entry
        self.cyc_id = cyc_id
        self.pos = pos
        self.cycle_order = cycle_order
        self.cycle_starts = cycle_starts
        self.cycle_lens = cycle_lens
        self.inv_key = inv_key
        self.inv_pos = inv_pos
        self.build_seconds = build_seconds
        self.max_tail = int(height.max())
        self.n_cycles = int(cycle_lens.size)

    @classmethod
    def build(
        cls,
        f_next: Any,
        *,
        observer_mask: int | None = None,
        observer_values: Any | None = None,
        observer_modulus: int | None = None,
    ) -> RhoOrbitAtlas:
        """Build complete Rho-Orbit Atlas via `vl-core`'s single-pass `O(N)` native Rust builder."""
        np = _np()
        t0 = time.perf_counter()
        f_arr = np.ascontiguousarray(f_next, dtype=np.int32)
        n = int(f_arr.size)
        height, entry, cyc_id, pos, n_cycles = BRIDGE.rho_atlas_build_i32(f_arr)

        cyc_nodes = np.flatnonzero(height == 0)
        cyc_cids = cyc_id[cyc_nodes]
        cyc_positions = pos[cyc_nodes]
        # Lex-sort cyclic states by (cyc_id, pos) so each cycle occupies a contiguous slice in `cycle_order`!
        ord_idx = np.lexsort((cyc_positions, cyc_cids))
        cycle_order = cyc_nodes[ord_idx].astype(np.int32)
        cycle_lens = np.bincount(cyc_cids, minlength=n_cycles).astype(np.int64)
        cycle_starts = np.zeros(n_cycles, dtype=np.int64)
        if n_cycles > 1:
            np.cumsum(cycle_lens[:-1], out=cycle_starts[1:])

        if observer_values is not None:
            obs = np.ascontiguousarray(observer_values, dtype=np.int64)
            if obs.shape != (n,):
                raise CausalKernelError("observer_values length must match f_next.")
            obs_mod = int(observer_modulus if observer_modulus is not None else int(obs.max()) + 1)
        elif observer_mask is not None:
            obs = (np.arange(n, dtype=np.int64) & int(observer_mask))
            obs_mod = int(observer_mask) + 1
        else:
            obs = np.arange(n, dtype=np.int64)
            obs_mod = n

        kc = cyc_id[cycle_order].astype(np.int64)
        ko = obs[cycle_order].astype(np.int64)
        kp = pos[cycle_order].astype(np.int64)
        inv_srt = np.lexsort((kp, ko, kc))
        inv_key = kc[inv_srt] * obs_mod + ko[inv_srt]
        inv_pos = kp[inv_srt]
        dt = time.perf_counter() - t0
        return cls(
            f_arr,
            obs,
            obs_mod,
            height=height,
            entry=entry,
            cyc_id=cyc_id,
            pos=pos,
            cycle_order=cycle_order,
            cycle_starts=cycle_starts,
            cycle_lens=cycle_lens,
            inv_key=inv_key,
            inv_pos=inv_pos,
            build_seconds=dt,
        )

    def forward(self, state: int, steps: int) -> int:
        """Evaluate exact $f^{\text{steps}}(\text{state})$ for arbitrary non-negative integer `steps`."""
        if not (0 <= state < self.n_states) or steps < 0:
            raise CausalKernelError("Invalid state or negative step count.")
        h = int(self.height[state])
        if steps < h:
            u = int(state)
            f_arr = self.f_next
            for _ in range(steps):
                u = int(f_arr[u])
            return u
        ent = int(self.entry[state])
        cid = int(self.cyc_id[ent])
        lam = int(self.cycle_lens[cid])
        p0 = int(self.pos[ent])
        idx = int(self.cycle_starts[cid]) + ((p0 + (steps - h)) % lam)
        return int(self.cycle_order[idx])

    def forward_all_post_tail(self, steps: int) -> Any:
        r"""Vectorized exact $f^{\text{steps}}(x)$ across all $N$ states simultaneously (requires `steps >= max_tail`)."""
        np = _np()
        if steps < self.max_tail:
            raise CausalKernelError(f"steps={steps} < max_tail={self.max_tail} for vectorized post-tail jump.")
        cid = self.cyc_id[self.entry]
        lens = self.cycle_lens[cid]
        if steps < (1 << 62):
            rem = (steps - self.height.astype(np.int64)) % lens
        else:
            rem = np.array([(steps - int(h)) % int(lam) for h, lam in zip(self.height.tolist(), lens.tolist())], dtype=np.int64)
        p0 = self.pos[self.entry].astype(np.int64)
        return self.cycle_order[self.cycle_starts[cid] + ((p0 + rem) % lens)]

    def first_hit(self, state: int, target_obs: int) -> int | None:
        r"""Return smallest $t \ge 0$ such that $O(f^t(\text{state})) = \text{target\_obs}$, or `None` proving NEVER."""
        np = _np()
        if not (0 <= state < self.n_states):
            raise CausalKernelError("State out of bounds.")
        if not (0 <= target_obs < self.obs_modulus):
            return None
        u = int(state)
        h = int(self.height[u])
        f_arr = self.f_next
        obs = self.obs_values
        for t in range(h):
            if int(obs[u]) == target_obs:
                return t
            u = int(f_arr[u])
        cid = int(self.cyc_id[u])
        p0 = int(self.pos[u])
        lam = int(self.cycle_lens[cid])
        key = cid * self.obs_modulus + target_obs
        lo = int(np.searchsorted(self.inv_key, key, side="left"))
        hi = int(np.searchsorted(self.inv_key, key, side="right"))
        if lo == hi:
            return None
        ps = self.inv_pos[lo:hi]
        j = int(np.searchsorted(ps, p0, side="left"))
        target_p = int(ps[j]) if j < int(ps.size) else int(ps[0])
        return h + ((target_p - p0) % lam)

    def summary(self) -> dict[str, Any]:
        np = _np()
        basins = np.bincount(self.cyc_id, minlength=self.n_cycles).tolist()
        return {
            "basin_sizes": sorted(basins, reverse=True),
            "build_seconds": round(self.build_seconds, 6),
            "cycle_lengths": sorted(self.cycle_lens.tolist(), reverse=True),
            "cyclic_states": int(self.cycle_order.size),
            "max_tail": self.max_tail,
            "n_cycles": self.n_cycles,
            "states": self.n_states,
        }


# ============================================================================
# Tier C — Causality Size / Putnam Guard (Light-Cone ANF Growth Diagnostic)
# ============================================================================


def _eca_lightcone_truth_table(rule: int, steps: int) -> tuple[Any, int]:
    np = _np()
    width = 2 * steps + 1
    cfg = ((np.arange(1 << width, dtype=np.uint32)[:, None] >> np.arange(width, dtype=np.uint32)) & 1).astype(np.uint8)
    tab = np.array([(rule >> k) & 1 for k in range(8)], dtype=np.uint8)
    for _ in range(steps):
        cfg = tab[(cfg[:, :-2] << 2) | (cfg[:, 1:-1] << 1) | cfg[:, 2:]]
    return cfg[:, 0], width


def _mobius_anf(truth_table: Any, width: int) -> Any:
    a = truth_table.copy()
    for i in range(width):
        a = a.reshape(-1, 2, 1 << i)
        a[:, 1, :] ^= a[:, 0, :]
        a = a.reshape(-1)
    return a


def causality_anf_profile(rule: int, max_t: int = 6, *, max_monomial_budget: int = 64) -> dict[str, Any]:
    """Tier C Putnam Guard: compute exact ANF degree & monomial growth over $(2t+1)$-bit light cones.

    Classifies linear/compact rules (e.g. Rules 90, 150) as `COMPACT_ALGEBRAIC_KERNEL` and
    chaotic/universal rules (e.g. Rules 30, 110) as `REFUSED_CHAOTIC_GROWTH`.
    """
    np = _np()
    if not (0 <= rule <= 255) or not (1 <= max_t <= 8):
        raise CausalKernelError("rule must be in [0, 255] and max_t in [1, 8].")
    rows: list[dict[str, int]] = []
    max_deg = 0
    max_mono = 0
    for t in range(1, max_t + 1):
        tt, w = _eca_lightcone_truth_table(rule, t)
        nz = np.flatnonzero(_mobius_anf(tt, w))
        deg = max((int(int(idx).bit_count()) for idx in nz.tolist()), default=0)
        mono = int(nz.size)
        max_deg = max(max_deg, deg)
        max_mono = max(max_mono, mono)
        rows.append({"cone_bits": w, "degree": deg, "monomials": mono, "t": t})
    admitted = max_deg <= 1 and max_mono <= max_monomial_budget
    return {
        "admitted_for_sparse_kernel": admitted,
        "decision": "COMPACT_ALGEBRAIC_KERNEL" if admitted else "REFUSED_CHAOTIC_GROWTH",
        "max_degree": max_deg,
        "max_monomials": max_mono,
        "rows": rows,
        "rule": rule,
    }


# ============================================================================
# Tier D — Late-Binding Associative Causal Stream Monoid (Out-of-Order DFA/KMP)
# ============================================================================


@dataclass(frozen=True)
class SegmentTransferSummary:
    """Late-bound transfer function `(end_state[q], match_count[q])` for every start state `q`."""

    causal_index: int
    end_state: Any
    match_count: Any


class CausalStreamMonoid:
    r"""Late-binding KMP automaton segment monoid (`CKN-001` Tier D):
    $$(A \otimes B)[q] = \bigl(B.\text{end}[A.\text{end}[q]],\; A.\text{cnt}[q] + B.\text{cnt}[A.\text{end}[q]]\bigr).$$
    Composes out-of-order stream segments in $O(\log K)$ critical-path depth by `causal_index`.
    """

    def __init__(self, pattern: str, alphabet: str) -> None:
        np = _np()
        if not pattern or not alphabet or any(ch not in alphabet for ch in pattern):
            raise CausalKernelError("Pattern must be non-empty and over the declared alphabet.")
        self.pattern = pattern
        self.alphabet = alphabet
        self.char_to_id = {ch: idx for idx, ch in enumerate(alphabet)}
        m = len(pattern)
        fail = [0] * m
        k = 0
        for i in range(1, m):
            while k and pattern[i] != pattern[k]:
                k = fail[k - 1]
            if pattern[i] == pattern[k]:
                k += 1
            fail[i] = k
        n_states = m + 1
        trans = np.zeros((n_states, len(alphabet)), dtype=np.int64)
        for q in range(n_states):
            for ci, ch in enumerate(alphabet):
                s = q if q < m else fail[m - 1]
                while s and pattern[s] != ch:
                    s = fail[s - 1]
                trans[q, ci] = s + 1 if pattern[s] == ch else 0
        self.n_states = n_states
        self.accept_state = m
        self.trans = trans

    def encode_text(self, text: str) -> Any:
        np = _np()
        return np.array([self.char_to_id[ch] for ch in text], dtype=np.int64)

    def summarize_segments(self, codes: Any, num_segments: int) -> list[SegmentTransferSummary]:
        """Compute per-segment transfer summaries across all `Q` start states independently."""
        np = _np()
        arr = np.asarray(codes, dtype=np.int64)
        if num_segments <= 0 or arr.size % num_segments != 0:
            raise CausalKernelError("Stream length must be divisible by num_segments > 0.")
        seg_len = int(arr.size // num_segments)
        segs = arr.reshape(num_segments, seg_len)
        states = np.tile(np.arange(self.n_states, dtype=np.int64), (num_segments, 1))
        counts = np.zeros((num_segments, self.n_states), dtype=np.int64)
        trans = self.trans
        acc = self.accept_state
        for j in range(seg_len):
            states = trans[states, segs[:, j][:, None]]
            counts += (states == acc)
        return [
            SegmentTransferSummary(causal_index=idx, end_state=states[idx].copy(), match_count=counts[idx].copy())
            for idx in range(num_segments)
        ]

    @staticmethod
    def compose(left: SegmentTransferSummary, right: SegmentTransferSummary) -> SegmentTransferSummary:
        """Associative monoid product `(left then right)`."""
        return SegmentTransferSummary(
            causal_index=left.causal_index,
            end_state=right.end_state[left.end_state],
            match_count=left.match_count + right.match_count[left.end_state],
        )

    @classmethod
    def compose_by_causal_index(cls, shuffled_segments: Sequence[SegmentTransferSummary]) -> SegmentTransferSummary:
        """Balanced binary-tree reduction ordered strictly by `causal_index` (immune to network reorder!)."""
        ordered = sorted(shuffled_segments, key=lambda seg: seg.causal_index)
        if not ordered:
            raise CausalKernelError("Cannot compose empty segment list.")

        def _tree(lo: int, hi: int) -> SegmentTransferSummary:
            if hi - lo == 1:
                return ordered[lo]
            mid = (lo + hi) // 2
            return cls.compose(_tree(lo, mid), _tree(mid, hi))

        return _tree(0, len(ordered))

    @classmethod
    def compose_in_arrival_order(cls, arrival_segments: Sequence[SegmentTransferSummary]) -> SegmentTransferSummary:
        """Negative-control fold in raw arrival order (corrupts seam-straddling matches when reordered)."""
        if not arrival_segments:
            raise CausalKernelError("Cannot compose empty segment list.")
        acc = arrival_segments[0]
        for seg in arrival_segments[1:]:
            acc = cls.compose(acc, seg)
        return acc

    def sequential_count(self, codes: Any, *, initial_state: int = 0) -> int:
        """Direct sequential reference oracle from any `initial_state` (verifies late binding)."""
        np = _np()
        tl = self.trans.tolist()
        s = int(initial_state)
        acc = self.accept_state
        total = 0
        for code in np.asarray(codes, dtype=np.int64).tolist():
            s = tl[s][code]
            if s == acc:
                total += 1
        return total


def run_benchmark_with_fn(fn: Callable[[], Any]) -> tuple[Any, float]:
    t0 = time.perf_counter()
    res = fn()
    return res, time.perf_counter() - t0
