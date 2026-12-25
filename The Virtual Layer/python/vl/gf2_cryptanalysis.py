r"""Stage 29 F11 — Exact $\mathbb{F}_2$ Algebraic-Immunity Annihilator Solver &
Black-Box Berlekamp–Massey Krylov Minimal Polynomial $\to$ `VLKC gf2_affine` Compiler
(`vl.gf2_cryptanalysis`).

Breaks the dense $O(2^{3n})$ Koopman mixing barrier discovered in Stage 28 F1c:
1. **Exact Algebraic Immunity $\operatorname{AI}(f)$ & Annihilator Nullspace:**
   For $f: \mathbb{F}_2^n \to \mathbb{F}_2$ and degree bound $d$, solves the exact
   $\mathbb{F}_2$ system over the $M(n, d) = \sum_{k=0}^d \binom{n}{k}$ monomials:
   $$g(x) \cdot f(x) = 0 \quad \forall x \in \mathbb{F}_2^n \quad (\deg(g) \le d)$$
   via early-exit incremental bit-packed $\mathbb{F}_2$ RREF and right-nullspace extraction,
   with exact verification over the full Boolean cube $\mathbb{F}_2^n$.
2. **Exact Bit-Packed Berlekamp–Massey over $\mathbb{F}_2$:**
   Recovers the exact shortest linear recurrence $C(D) = 1 + \sum_{k=1}^L c_k D^k$
   of any black-box binary stream $s_0, \dots, s_{T-1} \in \mathbb{F}_2$ in $O(T \cdot L)$
   word operations, and compiles the exact companion matrix $(A_C, 0)$ into a portable
   arbitrary-width `VLKC gf2_affine` capsule for $N = 10^{12}$ state jumping across
   Python, native Rust (`vl-core`), and 0-import WebAssembly (`vl_wasm.wasm`).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vl.canonical import domain_digest


@dataclass(frozen=True)
class AnnihilatorReport:
    n_vars: int
    max_degree: int
    target_value: int
    basis_size: int
    support_size: int
    evaluated_points: int
    matrix_rank: int
    nullspace_dim: int
    annihilators: tuple[tuple[tuple[int, ...], ...], ...]
    verified_exact: bool


@dataclass(frozen=True)
class AlgebraicImmunityReport:
    n_vars: int
    max_checked_degree: int
    algebraic_immunity: int | None
    witness_target_value: int | None
    witness_annihilator: tuple[tuple[int, ...], ...] | None
    per_degree_ranks: tuple[dict[str, Any], ...]
    verified_exact: bool


@dataclass(frozen=True)
class BerlekampMasseyResult:
    linear_complexity: int
    connection_poly_taps: tuple[int, ...]  # k in [1..L] where c_k == 1
    connection_poly_mask: int  # bit 0 = 1, bit k = c_k
    sequence_length: int
    recurrence_verified_exact: bool


def monomial_basis_gf2(n_vars: int, max_degree: int) -> tuple[tuple[int, ...], ...]:
    if type(n_vars) is not int or n_vars < 1:
        raise ValueError("n_vars must be a positive integer")
    if type(max_degree) is not int or max_degree < 0 or max_degree > n_vars:
        raise ValueError("max_degree must be in [0, n_vars]")
    basis: list[tuple[int, ...]] = []
    for d in range(max_degree + 1):
        basis.extend(itertools.combinations(range(n_vars), d))
    return tuple(basis)


def evaluate_anf_int(monomials: Sequence[tuple[int, ...]], state_int: int) -> int:
    """Evaluate a GF(2) ANF polynomial on bit-packed integer state (bit i = x_i)."""
    acc = 0
    for term in monomials:
        ok = True
        for bit in term:
            if not ((state_int >> bit) & 1):
                ok = False
                break
        if ok:
            acc ^= 1
    return acc


def _monomial_eval_mask_int(state_int: int, term_masks: Sequence[int]) -> int:
    """Bitmask of degree-<=d monomial evaluations on bit-packed state_int."""
    row = 0
    for idx, tmask in enumerate(term_masks):
        if (state_int & tmask) == tmask:
            row |= 1 << idx
    return row


def find_gf2_annihilators(
    n_vars: int,
    truth_fn: Callable[[int], int],
    max_degree: int,
    *,
    target_value: int = 1,
    max_annihilators: int = 8,
    verify: bool = True,
) -> AnnihilatorReport:
    """Find exact nonzero degree-<=max_degree annihilators g of f (target_value=1) or 1+f (0).

    Uses incremental bit-packed GF(2) RREF with immediate early exit once rank == M(n, d)
    (proving zero nonzero annihilators exist at this degree without scanning the remaining cube).
    """
    if target_value not in (0, 1):
        raise ValueError("target_value must be 0 or 1")
    if type(max_annihilators) is not int or max_annihilators < 0:
        raise ValueError("max_annihilators must be a non-negative integer")
    basis = monomial_basis_gf2(n_vars, max_degree)
    m_size = len(basis)
    term_masks = [sum(1 << i for i in term) for term in basis]

    pivots: dict[int, int] = {}
    support_size = 0
    evaluated = 0
    domain = 1 << n_vars

    for x in range(domain):
        evaluated += 1
        val = truth_fn(x) & 1
        if val != target_value:
            continue
        support_size += 1
        row = _monomial_eval_mask_int(x, term_masks)
        while row:
            p = row.bit_length() - 1
            piv_row = pivots.get(p)
            if piv_row is None:
                pivots[p] = row
                break
            row ^= piv_row
        if len(pivots) == m_size:
            # Full column rank => kernel is {0}; early exit!
            break

    rank = len(pivots)
    null_dim = m_size - rank
    if null_dim == 0:
        return AnnihilatorReport(
            n_vars=n_vars,
            max_degree=max_degree,
            target_value=target_value,
            basis_size=m_size,
            support_size=support_size,
            evaluated_points=evaluated,
            matrix_rank=rank,
            nullspace_dim=0,
            annihilators=(),
            verified_exact=True,
        )

    # Reduced row echelon form (eliminate upward so every pivot column has a unique 1)
    sorted_pivots = sorted(pivots.keys())
    for p in sorted_pivots:
        prow = pivots[p]
        for other_p in sorted_pivots:
            if other_p > p and ((pivots[other_p] >> p) & 1):
                pivots[other_p] ^= prow

    pivot_set = set(sorted_pivots)
    free_cols = [c for c in range(m_size) if c not in pivot_set]

    annihilators: list[tuple[tuple[int, ...], ...]] = []
    for fcol in free_cols[:max_annihilators]:
        vec_mask = 1 << fcol
        for p, prow in pivots.items():
            if (prow >> fcol) & 1:
                vec_mask |= 1 << p
        terms = tuple(basis[c] for c in range(m_size) if (vec_mask >> c) & 1)
        annihilators.append(terms)

    verified = True
    if verify:
        for terms in annihilators:
            if not terms:
                verified = False
                break
            ann_masks = [sum(1 << i for i in t) for t in terms]
            for x in range(domain):
                if (truth_fn(x) & 1) == target_value:
                    acc = 0
                    for am in ann_masks:
                        if (x & am) == am:
                            acc ^= 1
                    if acc != 0:
                        verified = False
                        break
            if not verified:
                break

    return AnnihilatorReport(
        n_vars=n_vars,
        max_degree=max_degree,
        target_value=target_value,
        basis_size=m_size,
        support_size=support_size,
        evaluated_points=evaluated,
        matrix_rank=rank,
        nullspace_dim=null_dim,
        annihilators=tuple(annihilators),
        verified_exact=verified,
    )


def compute_algebraic_immunity(
    n_vars: int,
    truth_fn: Callable[[int], int],
    *,
    max_degree: int | None = None,
) -> AlgebraicImmunityReport:
    """Compute exact Algebraic Immunity AI(f) = min{deg(g) : g != 0, g*f = 0 or g*(1+f) = 0}."""
    if max_degree is not None and (type(max_degree) is not int or max_degree < 0):
        raise ValueError("max_degree must be a non-negative integer")
    cap = (n_vars + 1) // 2 if max_degree is None else min(max_degree, n_vars)
    per_deg: list[dict[str, Any]] = []
    for d in range(cap + 1):
        rep1 = find_gf2_annihilators(n_vars, truth_fn, d, target_value=1, max_annihilators=4, verify=True)
        rep0 = find_gf2_annihilators(n_vars, truth_fn, d, target_value=0, max_annihilators=4, verify=True)
        per_deg.append({
            "degree": d,
            "basis_size": rep1.basis_size,
            "rank_f1": rep1.matrix_rank,
            "nullspace_f1": rep1.nullspace_dim,
            "rank_f0": rep0.matrix_rank,
            "nullspace_f0": rep0.nullspace_dim,
        })
        if rep1.nullspace_dim > 0:
            return AlgebraicImmunityReport(
                n_vars=n_vars,
                max_checked_degree=d,
                algebraic_immunity=d,
                witness_target_value=1,
                witness_annihilator=rep1.annihilators[0],
                per_degree_ranks=tuple(per_deg),
                verified_exact=rep1.verified_exact,
            )
        if rep0.nullspace_dim > 0:
            return AlgebraicImmunityReport(
                n_vars=n_vars,
                max_checked_degree=d,
                algebraic_immunity=d,
                witness_target_value=0,
                witness_annihilator=rep0.annihilators[0],
                per_degree_ranks=tuple(per_deg),
                verified_exact=rep0.verified_exact,
            )
    return AlgebraicImmunityReport(
        n_vars=n_vars,
        max_checked_degree=cap,
        algebraic_immunity=None,
        witness_target_value=None,
        witness_annihilator=None,
        per_degree_ranks=tuple(per_deg),
        verified_exact=True,
    )


def berlekamp_massey_gf2(bits: Sequence[int]) -> BerlekampMasseyResult:
    """Exact bit-packed Berlekamp–Massey over GF(2) in O(T * L) word operations.

    Recovers minimal connection polynomial C(D) = 1 + sum_{k=1..L} c_k D^k such that
    bits[t] = XOR_{k=1..L} c_k * bits[t - k] for all L <= t < len(bits).
    """
    n = len(bits)
    if n == 0:
        return BerlekampMasseyResult(0, (), 1, 0, True)
    seq = [int(b) & 1 for b in bits]

    # Bit-packed polynomials: bit k is coefficient of D^k.
    c_poly = 1  # C(D) = 1
    b_poly = 1  # B(D) = 1
    L = 0
    m = 1

    # Maintain reversed sliding window of recent bits for O(1)-word dot product:
    # window bit k holds seq[idx - k] for k >= 1 (shifted left each step)
    window = 0
    for idx in range(n):
        bit = seq[idx]
        # Discrepancy d = bit XOR sum_{k=1..L} c_k * seq[idx - k]
        # c_poly >> 1 aligns c_k with bit (k-1) of window (which holds seq[idx - k])
        disc = bit ^ (((c_poly >> 1) & window).bit_count() & 1)
        if disc:
            temp = c_poly
            c_poly ^= b_poly << m
            if 2 * L <= idx:
                L = idx + 1 - L
                b_poly = temp
                m = 1
            else:
                m += 1
        else:
            m += 1
        window = (window << 1) | bit

    taps = tuple(k for k in range(1, L + 1) if (c_poly >> k) & 1)
    # Independently verify recurrence over all t in [L..n-1]
    ok = True
    for t in range(L, n):
        pred = 0
        for k in taps:
            pred ^= seq[t - k]
        if pred != seq[t]:
            ok = False
            break
    return BerlekampMasseyResult(
        linear_complexity=L,
        connection_poly_taps=taps,
        connection_poly_mask=c_poly,
        sequence_length=n,
        recurrence_verified_exact=ok,
    )


def compile_bm_to_vlkc_gf2_affine(
    bits: Sequence[int],
    bm: BerlekampMasseyResult | None = None,
    *,
    capsule_id: str = "vl-bm-gf2-companion",
) -> dict[str, Any]:
    """Compile a Berlekamp–Massey GF(2) minimal recurrence directly into a KeyStateCapsule (VLKC gf2_affine).

    Companion operator on x_t = (s_t, s_{t+1}, ..., s_{t+L-1}):
      (A x)_i     = x_{i+1}                         for 0 <= i < L - 1
      (A x)_{L-1} = XOR_{k in taps} x_{L - k}
    In column-major a_cols layout, column j has bit dst set iff A[dst, j] == 1:
      - for j in 1..L-1: dst = j - 1
      - for k in taps:   j = L - k has dst = L - 1
    Guarantees (A^N x_0)_0 == s_N for ALL N >= 0 with arbitrary L (no 512-bit ceiling).
    """
    if bm is None:
        bm = berlekamp_massey_gf2(bits)
    L = bm.linear_complexity
    if L == 0:
        L = 1
        taps: tuple[int, ...] = ()
        init_bits = [0]
    else:
        taps = bm.connection_poly_taps
        init_bits = [int(bits[i]) & 1 for i in range(L)]

    n_words = max(1, (L + 63) // 64)
    width = n_words * 64
    a_cols = [0] * (width * n_words)
    for j in range(1, L):
        dst = j - 1
        a_cols[j * n_words + (dst >> 6)] |= 1 << (dst & 63)
    dst_fb = L - 1
    for k in taps:
        j = L - k
        a_cols[j * n_words + (dst_fb >> 6)] |= 1 << (dst_fb & 63)

    x_words = [0] * n_words
    for i, b in enumerate(init_bits):
        if b:
            x_words[i >> 6] |= 1 << (i & 63)
    b_words = [0] * n_words

    from vl.capsule import KeyStateCapsule

    cap = KeyStateCapsule.from_gf2_affine(
        capsule_id=capsule_id,
        n_words=n_words,
        x_words=x_words,
        b_words=b_words,
        a_cols=a_cols,
    )
    wire = cap.to_vlkc_binary()
    return {
        "schema": "vl.gf2-berlekamp-massey-capsule.v1",
        "linear_complexity": bm.linear_complexity,
        "connection_poly_taps": list(bm.connection_poly_taps),
        "n_words": n_words,
        "capsule_bits": width,
        "capsule": cap,
        "wire": wire,
        "wire_len": len(wire),
        "wire_sha256": domain_digest("vlkc.wire", {"hex": wire.hex()}),
        "recurrence_verified_exact": bm.recurrence_verified_exact,
    }


__all__ = [
    "AlgebraicImmunityReport",
    "AnnihilatorReport",
    "BerlekampMasseyResult",
    "berlekamp_massey_gf2",
    "compile_bm_to_vlkc_gf2_affine",
    "compute_algebraic_immunity",
    "evaluate_anf_int",
    "find_gf2_annihilators",
    "monomial_basis_gf2",
]
