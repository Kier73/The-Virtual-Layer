r"""Unified Non-Linear Computation Engine (`vl.nonlinear`):
Consolidates six exact/certified non-linear mechanisms across the research corpus:
1. **`NCR-007` Boolean ANF Koopman Pullback Closure**: $\mathcal{B}_n = \mathbb{F}_2[x_0,\dots,x_{n-1}]/(x_i^2-x_i)$,
   accelerating $N$-step non-linear Boolean evolution via `vl-core` Four-Russians GF(2) powering without enumerating $2^n$ states.
2. **`GEOMETRY-FIRST-002` Finite-Field Polynomial Carleman Lift**: Exhaustively certified degree-$d$ ($d \le 3$) monomial lift
   over $\mathbb{F}_p^2$ ($p \le 257$), jumping $t$ non-linear ticks in $O(m^3 \log t)$.
3. **Word32 Reversible Cubic Shear & Involutive Toffoli/Fredkin Gate Algebra**: $O(1)$ closed-form forward/inverse
   $E_k^{(t)}(x) = x + (tk)(x \mathbin{\&} \text{0xFFFF})^3 \pmod{2^{32}}$ ($2^{16} \mid k$) + $G \circ G = I$ circuits.
4. **`NOC-001` Observer-First Non-Linear SiLU/SwiGLU MLP Cut**: Pullback $b = D^\top a$ + Cauchy/L1 channel bounds
   deciding $\mathrm{sign}(\langle a, u + D(\mathrm{SiLU}(Gx)\odot Px)\rangle)$ while skipping uninformative channels.
5. **`SNC-001` / `COE-002` Exact Rational ReLU Hinge Compilation**: Piecewise-affine $\mathbb{Q}$ atlas -> 2-layer ReLU capsule.
6. **`PFG-001` Exact Observable Polynomial Flow & Representation Revision**: Minimal polynomial $p(U)h = 0$ over $\mathcal{B}_n$,
   jumping $t \ge 0$ in $O(r^2 \log(t+1))$ via $z^t \bmod p(z)$ and routing exponential-rank refusals to $\mathbb{Z}/2^n\mathbb{Z}$.
"""

from __future__ import annotations

from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any

from vl.accel import BRIDGE
from vl.canonical import domain_digest


class NonlinearLiftRefused(ValueError):
    """Raised when a non-linear system violates closure budgets, bijectivity, continuity, or variety invariants."""


# ============================================================================
# 1. `NCR-007`: Boolean ANF Koopman Pullback Closure (`F_2[x]/(x_i^2 - x_i)`)
# ============================================================================

def anf_eval(poly: tuple[int, ...], state_bits: int) -> int:
    """Evaluate Boolean ANF polynomial (sorted tuple of monomial bitmasks; `0` is constant `1`) on `state_bits`."""
    acc = 0
    for mask in poly:
        if (state_bits & mask) == mask:
            acc ^= 1
    return acc


def _normalize_anf_poly(poly: Sequence[int], width: int) -> tuple[int, ...]:
    """Normalize an ANF polynomial over `F_2[x_0..x_{width-1}]/(x_i^2 - x_i)` with XOR cancellation and domain bounds."""
    limit = 1 << width
    acc: set[int] = set()
    for raw_m in poly:
        if type(raw_m) is bool or not isinstance(raw_m, int) or not (0 <= raw_m < limit):
            raise NonlinearLiftRefused(f"ANF monomial bitmask {raw_m!r} outside [0, 2^{width}).")
        m = int(raw_m)
        if m in acc:
            acc.remove(m)
        else:
            acc.add(m)
    return tuple(sorted(acc))


def anf_mul(
    left: tuple[int, ...],
    right: tuple[int, ...],
    *,
    max_terms: int = 2048,
    max_pair_ops: int | None = None,
) -> tuple[int, ...]:
    total_pairs = len(left) * len(right)
    pair_budget = max(max_terms * 64, 262_144) if max_pair_ops is None else max_pair_ops
    if total_pairs > pair_budget:
        raise NonlinearLiftRefused("Boolean ANF product exceeded pair-operation budget before expansion.")
    prod: set[int] = set()
    remaining = total_pairs
    for a in left:
        if a < 0:
            raise NonlinearLiftRefused("Negative monomial bitmask in ANF product.")
        for b in right:
            if b < 0:
                raise NonlinearLiftRefused("Negative monomial bitmask in ANF product.")
            remaining -= 1
            m = a | b  # x_i^2 == x_i in B_n
            if m in prod:
                prod.remove(m)
            else:
                prod.add(m)
                # Exact lower bound: |P_final| >= |prod| - remaining, since each remaining pair removes <= 1 term!
                if len(prod) - remaining > max_terms:
                    raise NonlinearLiftRefused("Boolean ANF product exceeded monomial term budget.")
    if len(prod) > max_terms:
        raise NonlinearLiftRefused("Boolean ANF product exceeded monomial term budget.")
    return tuple(sorted(prod))


def anf_pullback(
    poly: tuple[int, ...],
    operator_anf_rows: Sequence[tuple[int, ...]],
    *,
    max_terms: int = 2048,
) -> tuple[int, ...]:
    """Compute exact ANF of `poly(T(x))` where bit `i` of `T(x)` has ANF `operator_anf_rows[i]`."""
    width = len(operator_anf_rows)
    limit = 1 << width
    res: set[int] = set()
    for mask in poly:
        if type(mask) is bool or not isinstance(mask, int) or not (0 <= mask < limit):
            raise NonlinearLiftRefused(f"ANF monomial bitmask {mask!r} outside [0, 2^{width}).")
        term: tuple[int, ...] = (0,)
        bits = int(mask)
        while bits:
            lsb = bits & -bits
            idx = lsb.bit_length() - 1
            term = anf_mul(term, operator_anf_rows[idx], max_terms=max_terms)
            bits ^= lsb
            if not term:
                break
        res.symmetric_difference_update(term)
        if len(res) > max_terms:
            raise NonlinearLiftRefused("Boolean ANF pullback exceeded monomial term budget.")
    return tuple(sorted(res))


@dataclass(frozen=True)
class BooleanKoopmanLift:
    r"""Exact linear Koopman pullback subspace $V = \mathrm{span}_{\mathbb{F}_2}(q_0, \dots, q_{m-1}) \subset \mathcal{B}_n$."""

    width: int
    observer_count: int
    basis_anf: tuple[tuple[int, ...], ...]
    operators_anf: tuple[tuple[tuple[int, ...], ...], ...]
    koopman_matrices: tuple[tuple[tuple[int, ...], ...], ...]  # [op][i][j] in {0,1}

    @classmethod
    def construct(
        cls,
        width: int,
        operators_anf: Sequence[Sequence[Sequence[int]]],
        observers_anf: Sequence[Sequence[int]],
        *,
        max_basis_dim: int = 256,
    ) -> "BooleanKoopmanLift":
        if not (2 <= width <= 128) or not operators_anf or not observers_anf:
            raise NonlinearLiftRefused("Require width in 2..128 and non-empty operators/observers.")
        for op in operators_anf:
            if len(op) != width:
                raise NonlinearLiftRefused("Operator row count must equal state width.")
        ops_norm = tuple(
            tuple(_normalize_anf_poly(row, width) for row in op)
            for op in operators_anf
        )
        obs_norm = [_normalize_anf_poly(poly, width) for poly in observers_anf]

        # Incrementally close linear span over F_2 using echelon pivot map {msb_monomial: (basis_vec, coords_mask)}
        basis_list: list[tuple[int, ...]] = []
        pivots: dict[int, tuple[set[int], int]] = {}  # pivot_monomial -> (reduced_poly_set, decomposition_mask_in_basis)

        def _reduce_in_span(poly_tup: tuple[int, ...]) -> tuple[set[int], int]:
            rem = set(poly_tup)
            comb_mask = 0
            while rem:
                lead = max(rem)
                if lead not in pivots:
                    break
                piv_set, piv_comb = pivots[lead]
                rem.symmetric_difference_update(piv_set)
                comb_mask ^= piv_comb
            return rem, comb_mask

        def _try_insert(poly_tup: tuple[int, ...]) -> None:
            rem, comb_mask = _reduce_in_span(poly_tup)
            if not rem:
                return
            if len(basis_list) >= max_basis_dim:
                raise NonlinearLiftRefused(f"Koopman pullback closure exceeded max_basis_dim={max_basis_dim}.")
            idx = len(basis_list)
            basis_list.append(poly_tup)
            lead = max(rem)
            pivots[lead] = (rem, comb_mask ^ (1 << idx))

        for obs_p in obs_norm:
            _try_insert(obs_p)

        cursor = 0
        while cursor < len(basis_list):
            q = basis_list[cursor]
            for op in ops_norm:
                pb = anf_pullback(q, op)
                _try_insert(pb)
            cursor += 1

        m_dim = len(basis_list)
        if m_dim == 0:
            # Constant zero observer trivial basis
            basis_list.append(())
            m_dim = 1

        matrices: list[tuple[tuple[int, ...], ...]] = []
        for op in ops_norm:
            rows_op: list[tuple[int, ...]] = []
            for i in range(m_dim):
                pb = anf_pullback(basis_list[i], op)
                rem, comb_mask = _reduce_in_span(pb)
                if rem:
                    raise NonlinearLiftRefused("Pullback failed exact F_2 span decomposition.")
                rows_op.append(tuple((comb_mask >> j) & 1 for j in range(m_dim)))
            matrices.append(tuple(rows_op))

        return cls(
            width=width,
            observer_count=len(obs_norm),
            basis_anf=tuple(basis_list),
            operators_anf=ops_norm,
            koopman_matrices=tuple(matrices),
        )

    def _observer_decompositions(self, observers_anf: Sequence[Sequence[int]]) -> list[int]:
        # Reconstruct each observer polynomial as linear combination of basis_anf
        pivots: dict[int, tuple[set[int], int]] = {}
        for idx, bpoly in enumerate(self.basis_anf):
            rem = set(bpoly)
            cm = 1 << idx
            while rem:
                lead = max(rem)
                if lead not in pivots:
                    pivots[lead] = (rem, cm)
                    break
                ps, pcm = pivots[lead]
                rem.symmetric_difference_update(ps)
                cm ^= pcm
        out_masks: list[int] = []
        for opoly in observers_anf:
            rem = set(_normalize_anf_poly(opoly, self.width))
            cm = 0
            while rem:
                lead = max(rem)
                if lead not in pivots:
                    raise NonlinearLiftRefused("Requested observer polynomial lies outside Koopman basis span.")
                ps, pcm = pivots[lead]
                rem.symmetric_difference_update(ps)
                cm ^= pcm
            out_masks.append(cm)
        return out_masks

    def jump_single_operator(
        self, op_index: int, state_bits: int, steps: int, observers_anf: Sequence[Sequence[int]]
    ) -> int:
        r"""Evaluate $O(T_{\text{op}}^{\text{steps}}(x))$ in $O(m^2 \log \text{steps})$ using `vl-core` Four-Russians GF(2)!"""
        if steps < 0 or not (0 <= op_index < len(self.koopman_matrices)):
            raise NonlinearLiftRefused("Require steps >= 0 and valid op_index.")
        m_dim = len(self.basis_anf)
        n_words = max(1, (m_dim + 63) // 64)
        w_pad = 64 * n_words
        mat = self.koopman_matrices[op_index]

        # Build column-major a_cols for `vl-core`: q_{t+1}[i] = sum_j M[i][j] * q_t[j]
        # So column j has bit i set iff M[i][j] == 1!
        a_cols = array("Q", [0]) * (w_pad * n_words)
        for j in range(m_dim):
            for i in range(m_dim):
                if mat[i][j]:
                    a_cols[j * n_words + (i >> 6)] |= 1 << (i & 63)
        b_zero = array("Q", [0]) * n_words

        # Evaluate initial lifted feature vector q(x_0)
        q0 = array("Q", [0]) * n_words
        for i, poly in enumerate(self.basis_anf):
            if anf_eval(poly, state_bits):
                q0[i >> 6] |= 1 << (i & 63)

        qt = BRIDGE.gf2_affine_pow_u64(a_cols, b_zero, q0, n_words, steps)
        qt_mask = sum(int(qt[u]) << (64 * u) for u in range(n_words))

        obs_masks = self._observer_decompositions(observers_anf)
        out_bits = 0
        for bit_idx, om in enumerate(obs_masks):
            if ((om & qt_mask).bit_count() & 1) == 1:
                out_bits |= 1 << bit_idx
        return out_bits

    def to_audit_bundle(self) -> dict[str, Any]:
        bundle = {
            "basis_anf": [[int(m) for m in p] for p in self.basis_anf],
            "koopman_matrices": [[list(r) for r in mat] for mat in self.koopman_matrices],
            "operators_anf": [[[int(m) for m in row] for row in op] for op in self.operators_anf],
            "schema": "vl.koopman-bundle.v1",
            "width": self.width,
        }
        bundle["bundle_digest"] = domain_digest("vl.koopman-bundle.v1", bundle)
        return bundle


# ============================================================================
# 2. `GEOMETRY-FIRST-002`: Finite-Field F_p Polynomial Carleman Feature Lift
# ============================================================================

def _is_prime(p: int) -> bool:
    if p < 2:
        return False
    if p in (2, 3):
        return True
    if p % 2 == 0:
        return False
    d = 3
    while d * d <= p:
        if p % d == 0:
            return False
        d += 2
    return True


def _fp_mat_mul(a: list[list[int]], b: list[list[int]], p: int) -> list[list[int]]:
    n = len(a)
    out = [[0] * n for _ in range(n)]
    for i in range(n):
        row_a = a[i]
        row_o = out[i]
        for k in range(n):
            aik = row_a[k]
            if aik:
                row_b = b[k]
                for j in range(n):
                    row_o[j] = (row_o[j] + aik * row_b[j]) % p
    return out


def _fp_solve_linear(mat: list[list[int]], rhs_cols: list[list[int]], p: int) -> list[list[int]]:
    """Solve `mat * X = rhs_cols` over `F_p` where `mat` is `m x m` and `rhs_cols` is `m x r`."""
    m = len(mat)
    r = len(rhs_cols[0])
    aug = [(list(mat[i]) + list(rhs_cols[i])) for i in range(m)]
    for col in range(m):
        piv = next((row for row in range(col, m) if aug[row][col] % p != 0), None)
        if piv is None:
            raise NonlinearLiftRefused("Singular monomial Vandermonde system over F_p.")
        aug[col], aug[piv] = aug[piv], aug[col]
        inv = pow(aug[col][col] % p, -1, p)
        aug[col] = [(v * inv) % p for v in aug[col]]
        for row in range(m):
            if row != col and aug[row][col] % p != 0:
                fac = aug[row][col] % p
                aug[row] = [(aug[row][k] - fac * aug[col][k]) % p for k in range(m + r)]
    return [aug[i][m:] for i in range(m)]


@dataclass(frozen=True)
class FiniteFieldPolynomialLift:
    r"""Certified degree-$d$ monomial feature lift over $\mathbb{F}_p^2$ ($p \le 257$ prime, $d \le 3$)."""

    modulus_p: int
    degree: int
    monomials: tuple[tuple[int, int], ...]  # includes (0, 0) constant 1 at index 0, (1, 0) at 1, (0, 1) at 2
    transition_matrix: tuple[tuple[int, ...], ...]  # m x m linear operator on homogeneous monomial vector
    verified_edges: int
    certificate_digest: str

    @classmethod
    def discover_and_certify(
        cls,
        modulus_p: int,
        step_fn: Any,
        *,
        max_degree: int = 3,
    ) -> "FiniteFieldPolynomialLift":
        if not (3 <= modulus_p <= 257) or not _is_prime(modulus_p):
            raise NonlinearLiftRefused("Polynomial Carleman lift requires prime modulus p in 3..257.")
        if not (1 <= max_degree <= 3) or max_degree >= modulus_p:
            raise NonlinearLiftRefused("Require 1 <= max_degree <= 3 and max_degree < p.")

        # Capture full p^2 transition snapshot
        snapshot: list[tuple[int, int]] = []
        for x in range(modulus_p):
            for y in range(modulus_p):
                nx, ny = step_fn(x, y)
                snapshot.append((int(nx) % modulus_p, int(ny) % modulus_p))

        # Allowed ambient monomial dictionary up to total degree `max_degree`
        allowed: list[tuple[int, int]] = [(0, 0), (1, 0), (0, 1)]
        for deg in range(2, max_degree + 1):
            for ax in range(deg, -1, -1):
                allowed.append((ax, deg - ax))
        m_all = len(allowed)

        def _eval_basis(basis: Sequence[tuple[int, int]], x: int, y: int) -> list[int]:
            return [(pow(x, ax, modulus_p) * pow(y, by, modulus_p)) % modulus_p for ax, by in basis]

        # Select m_all linearly independent probe states over F_p for unique polynomial interpolation
        probe_coords: list[tuple[int, int]] = []
        probe_rows: list[list[int]] = []
        for s_idx in range(modulus_p * modulus_p):
            x, y = divmod(s_idx, modulus_p)
            cand = _eval_basis(allowed, x, y)
            test_mat = [list(r) for r in probe_rows] + [list(cand)]
            rank = 0
            for c in range(m_all):
                piv = next((r for r in range(rank, len(test_mat)) if test_mat[r][c] % modulus_p != 0), None)
                if piv is None:
                    continue
                test_mat[rank], test_mat[piv] = test_mat[piv], test_mat[rank]
                inv = pow(test_mat[rank][c], -1, modulus_p)
                test_mat[rank] = [(v * inv) % modulus_p for v in test_mat[rank]]
                for r in range(rank + 1, len(test_mat)):
                    fac = test_mat[r][c] % modulus_p
                    if fac:
                        test_mat[r] = [(test_mat[r][k] - fac * test_mat[rank][k]) % modulus_p for k in range(m_all)]
                rank += 1
            if rank == len(probe_rows) + 1:
                probe_coords.append((x, y))
                probe_rows.append(cand)
                if len(probe_rows) == m_all:
                    break

        if len(probe_rows) < m_all:
            raise NonlinearLiftRefused("Insufficient independent states on F_p^2 for monomial dictionary.")

        # Close pullback subspace starting from {(0,0), (1,0), (0,1)} inside `allowed`!
        features: list[tuple[int, int]] = [(0, 0), (1, 0), (0, 1)]
        coeff_in_allowed: dict[tuple[int, int], list[int]] = {}
        cursor = 0
        while cursor < len(features):
            feat = features[cursor]
            ax, by = feat
            # Interpolate (feat o T)(x, y) in `allowed`
            rhs_col = []
            for px, py in probe_coords:
                nx, ny = snapshot[px * modulus_p + py]
                val = (pow(nx, ax, modulus_p) * pow(ny, by, modulus_p)) % modulus_p
                rhs_col.append([val])
            sol = _fp_solve_linear(probe_rows, rhs_col, modulus_p)
            coeffs = [sol[i][0] % modulus_p for i in range(m_all)]

            # Exhaustively verify (feat o T)(x, y) == sum_i coeffs[i] * allowed[i](x, y) across ALL p^2 edges!
            for s_idx, (nx, ny) in enumerate(snapshot):
                x, y = divmod(s_idx, modulus_p)
                actual = (pow(nx, ax, modulus_p) * pow(ny, by, modulus_p)) % modulus_p
                all_vals = _eval_basis(allowed, x, y)
                pred = sum(coeffs[i] * all_vals[i] for i in range(m_all)) % modulus_p
                if pred != actual:
                    raise NonlinearLiftRefused(
                        f"Pullback of monomial {feat} leaves degree-{max_degree} algebra at {(x, y)}."
                    )

            coeff_in_allowed[feat] = coeffs
            for i, cval in enumerate(coeffs):
                if cval != 0 and allowed[i] not in features:
                    features.append(allowed[i])
            cursor += 1

        m = len(features)
        idx_in_allowed = [allowed.index(f) for f in features]
        t_mat = [
            [coeff_in_allowed[features[r]][idx_in_allowed[c]] % modulus_p for c in range(m)]
            for r in range(m)
        ]

        # Final end-to-end exhaustive check on the closed `m`-dimensional subspace
        for s_idx, (nx, ny) in enumerate(snapshot):
            x, y = divmod(s_idx, modulus_p)
            phi_s = _eval_basis(features, x, y)
            phi_next_actual = _eval_basis(features, nx, ny)
            phi_next_pred = [sum(t_mat[r][c] * phi_s[c] for c in range(m)) % modulus_p for r in range(m)]
            if phi_next_pred != phi_next_actual:
                raise NonlinearLiftRefused(f"Subspace lift verification failed at {(x, y)}.")

        monomials = features

        t_tup = tuple(tuple(row) for row in t_mat)
        dg = domain_digest(
            "vl.fp-poly-lift.v1",
            {
                "degree": max_degree,
                "modulus_p": modulus_p,
                "monomials": [list(mn) for mn in monomials],
                "transition_matrix": [list(r) for r in t_tup],
                "verified_edges": len(snapshot),
            },
        )
        return cls(
            modulus_p=modulus_p,
            degree=max_degree,
            monomials=tuple(monomials),
            transition_matrix=t_tup,
            verified_edges=len(snapshot),
            certificate_digest=dg,
        )

    def navigate(self, x0: int, y0: int, ticks: int) -> tuple[int, int]:
        """Jump `(x0, y0)` forward by `ticks` non-linear steps in `O(m^3 log ticks)` with variety check."""
        if ticks < 0:
            raise NonlinearLiftRefused("ticks must be >= 0.")
        p = self.modulus_p
        m = len(self.monomials)
        acc = [[1 if i == j else 0 for j in range(m)] for i in range(m)]
        cur = [list(r) for r in self.transition_matrix]
        n = ticks
        while n > 0:
            if n & 1:
                acc = _fp_mat_mul(cur, acc, p)
            n >>= 1
            if n > 0:
                cur = _fp_mat_mul(cur, cur, p)

        phi0 = [(pow(x0 % p, ax, p) * pow(y0 % p, by, p)) % p for ax, by in self.monomials]
        phit = [sum(acc[r][c] * phi0[c] for c in range(m)) % p for r in range(m)]
        xt, yt = phit[1], phit[2]
        # Runtime algebraic variety check: verify higher monomials match xt^a * yt^b!
        expected_variety = [(pow(xt, ax, p) * pow(yt, by, p)) % p for ax, by in self.monomials]
        if phit != expected_variety:
            raise NonlinearLiftRefused("Powered feature vector left the Veronese monomial variety!")
        return xt, yt


# ============================================================================
# 3. Word32 Reversible Cubic Shear & Involutive Toffoli/Fredkin Gate Algebra
# ============================================================================

def jump_reversible_cubic_shear_u32(x0: int, k: int, steps: int) -> int:
    r"""Evaluate $t$ iterations of $E_k(x) = (x + k(x \mathbin{\&} \text{0xFFFF})^3) \bmod 2^{32}$ ($2^{16} \mid k$) in $O(1)$."""
    try:
        return BRIDGE.reversible_shear_jump_u32(x0, k, steps)
    except ValueError as exc:
        raise NonlinearLiftRefused(str(exc)) from exc


@dataclass(frozen=True)
class InvolutiveGate:
    """Reversible Toffoli (`X`) or Fredkin (`SWAP`) gate satisfying `G(G(tape)) == tape`."""

    kind: str  # "X" or "SWAP"
    pos_mask: int
    neg_mask: int
    t1: int
    t2: int = -1

    def __post_init__(self) -> None:
        if self.pos_mask < 0 or self.neg_mask < 0 or (self.pos_mask & self.neg_mask) != 0:
            raise NonlinearLiftRefused("Contradictory or negative gate control masks.")
        if self.kind == "X":
            if self.t1 < 0 or ((self.pos_mask | self.neg_mask) & (1 << self.t1)):
                raise NonlinearLiftRefused("Toffoli target overlaps control mask.")
        elif self.kind == "SWAP":
            if self.t1 < 0 or self.t2 < 0 or self.t1 == self.t2:
                raise NonlinearLiftRefused("Fredkin SWAP requires distinct non-negative targets.")
            if (self.pos_mask | self.neg_mask) & ((1 << self.t1) | (1 << self.t2)):
                raise NonlinearLiftRefused("Fredkin targets overlap control mask.")
        else:
            raise NonlinearLiftRefused(f"Unknown reversible gate kind {self.kind!r}.")

    def apply(self, tape: int) -> tuple[int, bool]:
        if (tape & self.pos_mask) != self.pos_mask or (tape & self.neg_mask) != 0:
            return tape, False
        if self.kind == "X":
            return tape ^ (1 << self.t1), True
        b1 = (tape >> self.t1) & 1
        b2 = (tape >> self.t2) & 1
        if b1 != b2:
            return tape ^ ((1 << self.t1) | (1 << self.t2)), True
        return tape, False


def run_involutive_circuit(tape: int, gates: Sequence[InvolutiveGate]) -> tuple[int, int, complex]:
    r"""Execute reversible gate sequence, returning `(final_tape, active_count, geometric_phase)`."""
    cur = tape
    active = 0
    for g in gates:
        cur, fired = g.apply(cur)
        if fired:
            active += 1
    phase = (1.0 + 0.0j, 0.0 - 1.0j, -1.0 + 0.0j, 0.0 + 1.0j)[active & 3]
    return cur, active, phase


# ============================================================================
# 4. `NOC-001`: Observer-First Non-Linear SiLU/SwiGLU MLP Cut
# ============================================================================

@dataclass(frozen=True)
class CompiledNonlinearMlpCut:
    readout_a: Any
    pullback_b: Any
    gate_w: Any
    up_w: Any
    g_l2: Any
    p_l2: Any
    g_l1: Any
    p_l1: Any


def _silu_scalar(t: float) -> float:
    if t >= 0.0:
        return t / (1.0 + math.exp(-t))
    e = math.exp(t)
    return (t * e) / (1.0 + e)


def compile_nonlinear_mlp_cut(readout_a: Any, down_w: Any, gate_w: Any, up_w: Any) -> CompiledNonlinearMlpCut:
    import numpy as np
    a = np.asarray(readout_a, dtype=np.float64)
    d = np.asarray(down_w, dtype=np.float64)
    g = np.asarray(gate_w, dtype=np.float64)
    p = np.asarray(up_w, dtype=np.float64)
    if a.ndim != 1 or d.shape[0] != len(a) or g.shape != (d.shape[1], len(a)) or p.shape != g.shape:
        raise NonlinearLiftRefused("Incompatible MLP cut dimensions.")
    b = d.T @ a
    g_l2 = np.linalg.norm(g, axis=1)
    p_l2 = np.linalg.norm(p, axis=1)
    g_l1 = np.sum(np.abs(g), axis=1)
    p_l1 = np.sum(np.abs(p), axis=1)
    return CompiledNonlinearMlpCut(a, b, g, p, g_l2, p_l2, g_l1, p_l1)


def evaluate_nonlinear_mlp_cut(
    compiled: CompiledNonlinearMlpCut, x: Any, residual_u: Any, *, numerical_guard: float = 0.0
) -> dict[str, Any]:
    r"""Settle $\mathrm{sign}(\langle a, u + D(\mathrm{SiLU}(Gx)\odot Px)\rangle)$ with bounded channel evaluations."""
    import numpy as np
    xv = np.asarray(x, dtype=np.float64)
    uv = np.asarray(residual_u, dtype=np.float64)
    expected_dim = len(compiled.readout_a)
    if xv.shape != (expected_dim,) or uv.shape != (expected_dim,):
        raise NonlinearLiftRefused("Input x or residual_u dimension mismatch in evaluate_nonlinear_mlp_cut.")
    if not np.isfinite(xv).all() or not np.isfinite(uv).all() or not math.isfinite(numerical_guard):
        raise NonlinearLiftRefused("Non-finite float in evaluate_nonlinear_mlp_cut.")
    x2 = float(np.linalg.norm(xv))
    xinf = float(np.max(np.abs(xv))) if len(xv) else 0.0
    g_bnd = np.minimum(compiled.g_l2 * x2, compiled.g_l1 * xinf)
    p_bnd = np.minimum(compiled.p_l2 * x2, compiled.p_l1 * xinf)
    chan_bnd = np.abs(compiled.pullback_b) * g_bnd * p_bnd * (1.0 + 1e-10)

    n_ch = len(chan_bnd)
    order = sorted(range(n_ch), key=lambda k: (-float(chan_bnd[k]), k))
    base = float(compiled.readout_a @ uv)
    terms: list[float] = []
    remaining = math.fsum(float(v) for v in chan_bnd)

    for idx in range(n_ch + 1):
        partial = math.fsum((base, *terms))
        env = float(numerical_guard) + 128.0 * 2.220446049250313e-16 * (
            abs(base) + math.fsum(abs(t) for t in terms) + 1.0
        )
        if abs(partial) > remaining + env:
            return {
                "channels_evaluated": idx,
                "channels_total": n_ch,
                "dot_products_avoided": 2 * (n_ch - idx),
                "partial_score": partial,
                "remaining_bound": remaining,
                "sign": 1 if partial > 0.0 else -1,
                "status": "DECIDED_REAL_ARITHMETIC",
            }
        if idx == n_ch:
            break
        k = order[idx]
        gv = float(compiled.gate_w[k] @ xv)
        pv = float(compiled.up_w[k] @ xv)
        terms.append(float(compiled.pullback_b[k]) * _silu_scalar(gv) * pv)
        remaining = max(0.0, math.fsum(float(chan_bnd[j]) for j in order[idx + 1:]))

    return {
        "channels_evaluated": n_ch,
        "channels_total": n_ch,
        "dot_products_avoided": 0,
        "partial_score": math.fsum((base, *terms)),
        "remaining_bound": 0.0,
        "sign": None,
        "status": "UNRESOLVED_NUMERICAL_MARGIN",
    }


# ============================================================================
# 5. `SNC-001` / `COE-002`: Exact Rational Piecewise-Affine ReLU Hinge Compiler
# ============================================================================

def compile_snc_relu_capsule(atlas: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    r"""Compile a continuous full-line piecewise-affine $\mathbb{Q}$ atlas into an exact 2-layer ReLU capsule:
    $$f_c(x) = b_{0,c} + m_{0,c}(\mathrm{ReLU}(x) - \mathrm{ReLU}(-x)) + \sum_{i=1}^k (m_{i,c} - m_{i-1,c})\mathrm{ReLU}(x - t_i).$$
    """
    if not atlas or len(atlas) > 64:
        raise NonlinearLiftRefused("SNC-001 requires 1..64 semantic regions.")
    parsed_cells: list[tuple[Fraction | None, Fraction | None, list[tuple[Fraction, Fraction]]]] = []
    arity: int | None = None
    for idx, raw in enumerate(atlas):
        l_tok, r_tok = str(raw["left"]), str(raw["right"])
        lo = None if l_tok == "-inf" else Fraction(l_tok)
        hi = None if r_tok == "+inf" else Fraction(r_tok)
        if (lo is None) != (idx == 0) or (hi is None) != (idx == len(atlas) - 1):
            raise NonlinearLiftRefused("Atlas must span (-inf, +inf).")
        if lo is not None and hi is not None and lo >= hi:
            raise NonlinearLiftRefused("Empty or inverted region in atlas.")
        affs = [(Fraction(pair[0]), Fraction(pair[1])) for pair in raw["affines"]]
        if not affs or (arity is not None and len(affs) != arity):
            raise NonlinearLiftRefused("Inconsistent or empty output arity.")
        arity = len(affs)
        if parsed_cells:
            prev_lo, prev_hi, prev_affs = parsed_cells[-1]
            _ = prev_lo
            if prev_hi != lo:
                raise NonlinearLiftRefused("Gap or overlap between adjacent atlas regions.")
            if prev_affs == affs:
                raise NonlinearLiftRefused("Redundant adjacent regions with identical affine law.")
            assert lo is not None
            for (m1, c1), (m2, c2) in zip(prev_affs, affs):
                if m1 * lo + c1 != m2 * lo + c2:
                    raise NonlinearLiftRefused(f"Discontinuous piecewise-affine specification at breakpoint {lo}.")
        parsed_cells.append((lo, hi, affs))

    assert arity is not None
    hinges: list[Fraction] = [cell[0] for cell in parsed_cells[1:] if cell[0] is not None]
    w1: list[list[str]] = [["1"], ["-1"]] + [["1"] for _ in hinges]
    b1: list[str] = ["0", "0"] + [str(-h) for h in hinges]

    w2: list[list[str]] = []
    b2: list[str] = []
    for ch in range(arity):
        m0, c0 = parsed_cells[0][2][ch]
        slopes = [cell[2][ch][0] for cell in parsed_cells]
        row = [str(m0), str(-m0)] + [str(cur - prev) for prev, cur in zip(slopes, slopes[1:])]
        w2.append(row)
        b2.append(str(c0))

    norm_atlas = [
        {
            "affines": [[str(m), str(c)] for m, c in affs],
            "left": "-inf" if lo is None else str(lo),
            "right": "+inf" if hi is None else str(hi),
        }
        for lo, hi, affs in parsed_cells
    ]
    body = {
        "hidden_biases": b1,
        "hidden_weights": w1,
        "output_biases": b2,
        "output_weights": w2,
        "semantic_atlas": norm_atlas,
    }
    dg = domain_digest("vl.snc-capsule.v1", body)
    return {
        **body,
        "capsule_digest": dg,
        "schema": "vl.snc-capsule.v1",
    }


def evaluate_snc_capsule_rational(capsule: Mapping[str, Any], x: int | Fraction) -> list[Fraction]:
    xv = Fraction(x)
    w1 = [[Fraction(v) for v in r] for r in capsule["hidden_weights"]]
    b1 = [Fraction(v) for v in capsule["hidden_biases"]]
    w2 = [[Fraction(v) for v in r] for r in capsule["output_weights"]]
    b2 = [Fraction(v) for v in capsule["output_biases"]]
    hid = [max(Fraction(0, 1), w1[j][0] * xv + b1[j]) for j in range(len(b1))]
    return [
        b2[ch] + sum((w2[ch][j] * hid[j] for j in range(len(b1))), Fraction(0, 1))
        for ch in range(len(b2))
    ]


# ============================================================================
# 6. `PFG-001`: Exact Observable Polynomial Flow & Representation-Revision Router
#    p(U)h = 0 in GF(2)[x_0,...,x_{n-1}]/(x_i^2 - x_i) => z^t mod p(z) in O(r^2 log(t+1))
# ============================================================================

def _f2_poly_mul_mod(a: int, b: int, rank: int, p_low: int) -> int:
    """Multiply two polynomials `a(z), b(z)` of degree `< rank` modulo `z^rank + p_low(z)` over `F_2[z]`."""
    res = 0
    cur = a
    top_bit = 1 << (rank - 1)
    mask_r = (1 << rank) - 1
    rem_b = b
    while rem_b:
        if rem_b & 1:
            res ^= cur
        rem_b >>= 1
        if rem_b:
            carry = cur & top_bit
            cur = (cur << 1) & mask_r
            if carry:
                cur ^= p_low
    return res


def _f2_poly_pow_z_mod(exp_t: int, rank: int, p_low: int) -> int:
    """Compute `z^{exp_t} mod (z^rank + p_low(z))` over `F_2[z]` in `O(rank^2 log(exp_t + 1))`."""
    if exp_t < 0:
        raise NonlinearLiftRefused("PFG-001 requires non-negative time coordinate t >= 0.")
    if exp_t < rank:
        return 1 << exp_t
    if rank == 1:
        # z + c0 == 0 => z^t == c0^t == c0 for all t >= 1
        return p_low & 1
    acc = 1       # z^0
    base = 2      # z^1 (since rank >= 2)
    n = exp_t
    while n > 0:
        if n & 1:
            acc = _f2_poly_mul_mod(acc, base, rank, p_low)
        n >>= 1
        if n > 0:
            base = _f2_poly_mul_mod(base, base, rank, p_low)
    return acc


@dataclass(frozen=True)
class ObservablePolynomialFlow:
    r"""`PFG-001`: Exact scalar observable minimal polynomial $p(U)h = 0$ over $\mathcal{B}_n = \mathbb{F}_2[x]/(x_i^2-x_i)$.

    Generates Krylov iterates $g_k = U^k h = h \circ F^k$ until the first exact linear dependency
    $U^r h = \bigoplus_{j=0}^{r-1} c_j U^j h$. Evaluates $(U^t h)(x)$ for arbitrarily huge $t \ge 0$
    in $O(r^2 \log(t+1))$ via $z^t \bmod p(z)$ without enumerating $2^n$ states.
    """

    width: int
    operator_anf: tuple[tuple[int, ...], ...]
    observer_anf: tuple[int, ...]
    krylov_basis_anf: tuple[tuple[int, ...], ...]
    minimal_poly_coeffs: tuple[int, ...]  # (c_0, ..., c_{r-1}) where z^r + sum_{j<r} c_j z^j == 0

    @property
    def rank(self) -> int:
        return len(self.krylov_basis_anf)

    @classmethod
    def construct(
        cls,
        width: int,
        operator_anf: Sequence[Sequence[int]],
        observer_anf: Sequence[int],
        *,
        max_rank: int = 256,
        max_terms: int = 16384,
    ) -> "ObservablePolynomialFlow":
        if not (2 <= width <= 64) or len(operator_anf) != width or max_rank < 1:
            raise NonlinearLiftRefused("PFG-001 requires 2 <= width <= 64, len(operator_anf) == width, max_rank >= 1.")
        op_norm = tuple(_normalize_anf_poly(row, width) for row in operator_anf)
        h_norm = _normalize_anf_poly(observer_anf, width)
        if not h_norm:
            # Identically zero observer refused per PFG-001 non-triviality contract unless rank-1 zero
            raise NonlinearLiftRefused("Zero observer polynomial has rank 0; refused by PFG-001 contract.")

        krylov: list[tuple[int, ...]] = []
        pivots: dict[int, tuple[set[int], int]] = {}  # lead_monomial -> (reduced_set, comb_mask_in_krylov)

        cur_poly = h_norm
        for step_idx in range(max_rank + 1):
            rem = set(cur_poly)
            comb_mask = 0
            while rem:
                lead = max(rem)
                if lead not in pivots:
                    break
                piv_set, piv_comb = pivots[lead]
                rem.symmetric_difference_update(piv_set)
                comb_mask ^= piv_comb

            if not rem:
                # Exact first linear dependency found: U^r h == sum_{j < r} c_j U^j h!
                r = len(krylov)
                coeffs = tuple((comb_mask >> j) & 1 for j in range(r))
                return cls(
                    width=width,
                    operator_anf=op_norm,
                    observer_anf=h_norm,
                    krylov_basis_anf=tuple(krylov),
                    minimal_poly_coeffs=coeffs,
                )

            if step_idx == max_rank:
                raise NonlinearLiftRefused(
                    f"PFG-001 observable rank exceeded max_rank={max_rank} (representation-revision signal)."
                )

            idx = len(krylov)
            krylov.append(cur_poly)
            pivots[max(rem)] = (rem, comb_mask ^ (1 << idx))
            cur_poly = anf_pullback(cur_poly, op_norm, max_terms=max_terms)

        raise NonlinearLiftRefused("Unreachable PFG-001 termination.")

    def evaluate_at_time(self, state_bits: int, t: int) -> int:
        r"""Evaluate $(U^t h)(\text{state\_bits})$ in $O(r^2 \log(t+1))$ via $z^t \bmod p(z)$."""
        r = self.rank
        p_low = sum((c & 1) << j for j, c in enumerate(self.minimal_poly_coeffs))
        rem_mask = _f2_poly_pow_z_mod(t, r, p_low)
        out = 0
        bits = rem_mask
        while bits:
            lsb = bits & -bits
            j = lsb.bit_length() - 1
            out ^= anf_eval(self.krylov_basis_anf[j], state_bits)
            bits ^= lsb
        return out

    def to_audit_bundle(self) -> dict[str, Any]:
        body = {
            "krylov_basis_anf": [[int(m) for m in p] for p in self.krylov_basis_anf],
            "minimal_poly_coeffs": [int(c) for c in self.minimal_poly_coeffs],
            "observer_anf": [int(m) for m in self.observer_anf],
            "operator_anf": [[int(m) for m in row] for row in self.operator_anf],
            "schema": "vl.pfg001-flow.v1",
            "width": self.width,
        }
        body["bundle_digest"] = domain_digest("vl.pfg001-flow.v1", body)
        return body


def build_binary_increment_anf(width: int) -> tuple[tuple[int, ...], ...]:
    r"""Build exact Boolean ANF of $n$-bit modular increment $F(x) = (x + 1) \bmod 2^n$:
    $x_0' = x_0 \oplus 1$, and $x_k' = x_k \oplus \prod_{j=0}^{k-1} x_j$ for $k \ge 1$."""
    if not (2 <= width <= 64):
        raise ValueError("Require 2 <= width <= 64.")
    rows: list[tuple[int, ...]] = [(0, 1)]
    for k in range(1, width):
        carry_monomial = (1 << k) - 1
        rows.append(tuple(sorted((1 << k, carry_monomial))))
    return tuple(rows)


def _anf_xor(p: Sequence[int], q: Sequence[int]) -> tuple[int, ...]:
    acc: set[int] = set(p)
    for m in q:
        if m in acc:
            acc.remove(m)
        else:
            acc.add(m)
    return tuple(sorted(acc))


def _anf_mul(p: Sequence[int], q: Sequence[int]) -> tuple[int, ...]:
    acc: set[int] = set()
    for m1 in p:
        for m2 in q:
            m = m1 | m2
            if m in acc:
                acc.remove(m)
            else:
                acc.add(m)
    return tuple(sorted(acc))


def build_z2n_affine_anf(width: int, a: int, c: int) -> tuple[tuple[int, ...], ...]:
    r"""Build exact Boolean ANF of $F(x) = (a \cdot x + c) \bmod 2^n$ via symbolic ripple-carry arithmetic."""
    if not (2 <= width <= 64):
        raise ValueError("Require 2 <= width <= 64.")
    mask_n = (1 << width) - 1
    a_mod = a & mask_n
    c_mod = c & mask_n
    if a_mod == 1 and c_mod == 1:
        return build_binary_increment_anf(width)

    # Start accumulator with constant c
    acc: list[tuple[int, ...]] = [((0,) if ((c_mod >> k) & 1) else ()) for k in range(width)]

    # Add shifted copies of x for each set bit of a
    for shift in range(width):
        if not ((a_mod >> shift) & 1):
            continue
        carry: tuple[int, ...] = ()
        for k in range(shift, width):
            xb: tuple[int, ...] = (1 << (k - shift),)
            ab = acc[k]
            s1 = _anf_xor(ab, xb)
            new_sum = _anf_xor(s1, carry)
            c1 = _anf_mul(ab, xb)
            c2 = _anf_mul(s1, carry) if carry else ()
            carry = _anf_xor(c1, c2)
            acc[k] = new_sum
    return tuple(_normalize_anf_poly(row, width) for row in acc)


def _jump_z2n_affine(state_bits: int, a: int, c: int, steps: int, width: int) -> int:
    r"""Exact $O(\log t)$ affine jump for $F(x) = (a \cdot x + c) \bmod 2^n$."""
    mask_n = (1 << width) - 1
    acc_a = 1
    acc_c = 0
    cur_a = a & mask_n
    cur_c = c & mask_n
    n = steps
    while n > 0:
        if n & 1:
            acc_a = (cur_a * acc_a) & mask_n
            acc_c = (cur_a * acc_c + cur_c) & mask_n
        cur_c = (cur_a * cur_c + cur_c) & mask_n
        cur_a = (cur_a * cur_a) & mask_n
        n >>= 1
    return (acc_a * (state_bits & mask_n) + acc_c) & mask_n


def _eval_anf_vector(op_norm: Sequence[Sequence[int]], state_bits: int) -> int:
    out = 0
    for k, poly in enumerate(op_norm):
        if anf_eval(poly, state_bits):
            out |= 1 << k
    return out


def route_observable_with_representation_revision(
    width: int,
    operator_anf: Sequence[Sequence[int]],
    observer_anf: Sequence[int],
    state_bits: int,
    steps: int,
    *,
    max_pfg_rank: int = 16,
) -> dict[str, Any]:
    r"""Attempt `PFG-001` observable polynomial flow within `max_pfg_rank`; if rank budget is refused,
    recover any $\mathbb{Z}/2^n\mathbb{Z}$ affine map $F(x) = (a \cdot x + c) \bmod 2^n$ (Frontier Doc 15 fix)
    via 2-probe Klimov–Shamir / symbolic carry-chain ANF certification and jump in $O(\log t)$!"""
    try:
        flow = ObservablePolynomialFlow.construct(width, operator_anf, observer_anf, max_rank=max_pfg_rank)
        return {
            "rank": flow.rank,
            "result": flow.evaluate_at_time(state_bits, steps),
            "route": "pfg001-observable-polynomial-flow",
        }
    except NonlinearLiftRefused as exc:
        if steps < 0 or len(operator_anf) != width:
            raise
        op_norm = tuple(_normalize_anf_poly(row, width) for row in operator_anf)
        obs_norm = _normalize_anf_poly(observer_anf, width)
        mask_n = (1 << width) - 1
        # Fast-path for x + 1 mod 2^n (any width <= 64)
        if op_norm == build_binary_increment_anf(width):
            jumped_state = (state_bits + steps) & mask_n
            return {
                "obstruction_reason": str(exc),
                "result": anf_eval(obs_norm, jumped_state),
                "route": "revised-z2n-coordinate-arithmetic",
            }
        # General Klimov-Shamir 2-probe Z/2^nZ affine recovery: c = F(0), a = (F(1) - c) mod 2^n
        c_cand = _eval_anf_vector(op_norm, 0)
        a_cand = (_eval_anf_vector(op_norm, 1) - c_cand) & mask_n
        if width <= 16 and op_norm == build_z2n_affine_anf(width, a_cand, c_cand):
            jumped_state = _jump_z2n_affine(state_bits, a_cand, c_cand, steps, width)
            return {
                "affine_a": a_cand,
                "affine_c": c_cand,
                "obstruction_reason": str(exc),
                "result": anf_eval(obs_norm, jumped_state),
                "route": "revised-z2n-coordinate-arithmetic",
            }
        raise
