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
    max_terms: int | None = None,
    max_pair_ops: int | None = None,
) -> tuple[int, ...]:
    total_pairs = len(left) * len(right)
    if max_pair_ops is not None and total_pairs > max_pair_ops:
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
                if max_terms is not None and len(prod) - remaining > max_terms:
                    raise NonlinearLiftRefused("Boolean ANF product exceeded monomial term budget.")
    if max_terms is not None and len(prod) > max_terms:
        raise NonlinearLiftRefused("Boolean ANF product exceeded monomial term budget.")
    return tuple(sorted(prod))


def anf_pullback(
    poly: tuple[int, ...],
    operator_anf_rows: Sequence[tuple[int, ...]],
    *,
    max_terms: int | None = None,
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
        if max_terms is not None and len(res) > max_terms:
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
        max_basis_dim: int | None = None,
        max_terms: int | None = None,
    ) -> "BooleanKoopmanLift":
        if type(width) is not int or width < 2 or not operators_anf or not observers_anf:
            raise NonlinearLiftRefused("Require width >= 2 and non-empty operators/observers.")
        if max_basis_dim is not None and (type(max_basis_dim) is not int or max_basis_dim < 1):
            raise NonlinearLiftRefused("max_basis_dim must be a positive integer or None.")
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
            if max_basis_dim is not None and len(basis_list) >= max_basis_dim:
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
                pb = anf_pullback(q, op, max_terms=max_terms)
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
                pb = anf_pullback(basis_list[i], op, max_terms=max_terms)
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
        if modulus_p < 3 or not _is_prime(modulus_p):
            raise NonlinearLiftRefused("Polynomial Carleman lift requires odd prime modulus p >= 3.")
        if max_degree < 1 or max_degree >= modulus_p:
            raise NonlinearLiftRefused("Require 1 <= max_degree < p.")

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
        max_rank: int | None = None,
        max_terms: int | None = None,
    ) -> "ObservablePolynomialFlow":
        if type(width) is not int or width < 2 or len(operator_anf) != width:
            raise NonlinearLiftRefused("PFG-001 requires width >= 2 and len(operator_anf) == width.")
        if max_rank is not None and (type(max_rank) is not int or max_rank < 1):
            raise NonlinearLiftRefused("PFG-001 max_rank must be a positive integer or None.")
        if max_terms is not None and (type(max_terms) is not int or max_terms < 1):
            raise NonlinearLiftRefused("PFG-001 max_terms must be a positive integer or None.")
        op_norm = tuple(_normalize_anf_poly(row, width) for row in operator_anf)
        h_norm = _normalize_anf_poly(observer_anf, width)
        if not h_norm:
            # Identically zero observer refused per PFG-001 non-triviality contract unless rank-1 zero
            raise NonlinearLiftRefused("Zero observer polynomial has rank 0; refused by PFG-001 contract.")

        krylov: list[tuple[int, ...]] = []
        pivots: dict[int, tuple[set[int], int]] = {}  # lead_monomial -> (reduced_set, comb_mask_in_krylov)

        cur_poly = h_norm
        step_idx = 0
        while max_rank is None or step_idx <= max_rank:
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

            if max_rank is not None and step_idx == max_rank:
                raise NonlinearLiftRefused(
                    f"PFG-001 observable rank exceeded max_rank={max_rank} (representation-revision signal)."
                )

            idx = len(krylov)
            krylov.append(cur_poly)
            pivots[max(rem)] = (rem, comb_mask ^ (1 << idx))
            cur_poly = anf_pullback(cur_poly, op_norm, max_terms=max_terms)
            step_idx += 1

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
    if type(width) is not int or width < 2:
        raise ValueError("Require width >= 2.")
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
    if type(width) is not int or width < 2:
        raise ValueError("Require width >= 2.")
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


# ============================================================================
# 7. Stage 21 (`U_{1.1}`): Factored Multi-Capsule Koopman (`K_1 ⋊ ... ⋊ K_r`)
#    & Exact Prime-Field F_p Polynomial Carleman Discovery + VLKC Kind 5 Lift
# ============================================================================


def _anf_vars_in_poly(poly: Sequence[int]) -> set[int]:
    used: set[int] = set()
    for mask in poly:
        bits = int(mask)
        while bits:
            lsb = bits & -bits
            used.add(lsb.bit_length() - 1)
            bits ^= lsb
    return used


def _dependency_closures(operator_anf: Sequence[tuple[int, ...]]) -> list[frozenset[int]]:
    """Compute exact backward causal dependency closure D(v) for each variable v in 0..n-1."""
    n = len(operator_anf)
    direct = [_anf_vars_in_poly(row) for row in operator_anf]
    closures: list[frozenset[int]] = []
    for v in range(n):
        seen: set[int] = {v}
        stack = [v]
        while stack:
            cur = stack.pop()
            for dep in direct[cur]:
                if dep not in seen:
                    seen.add(dep)
                    stack.append(dep)
        closures.append(frozenset(seen))
    return closures


def _remap_anf_to_subset(
    poly: Sequence[int], subset_sorted: Sequence[int]
) -> tuple[int, ...]:
    """Remap monomial bitmasks from ambient indices to local indices `0..len(subset_sorted)-1`."""
    pos = {v: idx for idx, v in enumerate(subset_sorted)}
    out: set[int] = set()
    for mask in poly:
        bits = int(mask)
        new_m = 0
        while bits:
            lsb = bits & -bits
            v = lsb.bit_length() - 1
            if v not in pos:
                raise NonlinearLiftRefused(f"Variable {v} outside invariant factor subset {subset_sorted}.")
            new_m |= 1 << pos[v]
            bits ^= lsb
        if new_m in out:
            out.remove(new_m)
        else:
            out.add(new_m)
    return tuple(sorted(out))


@dataclass(frozen=True)
class KoopmanFactorSpec:
    """Single bounded-dimension invariant Koopman factor (`dim <= max_capsule_dim <= 512`)."""

    factor_index: int
    var_indices: tuple[int, ...]
    local_observers_anf: tuple[tuple[int, ...], ...]
    lift: BooleanKoopmanLift
    readout_masks: tuple[int, ...]  # bitmask over `lift.basis_anf` per local observer

    @property
    def koopman_dim(self) -> int:
        return len(self.lift.basis_anf)

    def project_state(self, ambient_state: int) -> int:
        local = 0
        for idx, v in enumerate(self.var_indices):
            if (ambient_state >> v) & 1:
                local |= 1 << idx
        return local

    def to_vlkc_capsule(
        self,
        *,
        capsule_id: str,
        ambient_state: int,
        clock_id: str = "stage21.factored_koopman",
        intention_scope: str = "stage21:factored_koopman_factor",
        external_anchors: Sequence[Any] = (),
    ) -> Any:
        from vl.capsule import KeyStateCapsule

        m_dim = self.koopman_dim
        if m_dim < 1:
            raise NonlinearLiftRefused(f"Factor Koopman dim {m_dim} must be >= 1.")
        n_words = (m_dim + 63) // 64
        width = 64 * n_words
        mask64 = (1 << 64) - 1
        k_mat = self.lift.koopman_matrices[0]
        a_cols = [0] * (width * n_words)
        for j in range(m_dim):
            col_int = 0
            for i in range(m_dim):
                if k_mat[i][j]:
                    col_int |= 1 << i
            base_off = j * n_words
            for u in range(n_words):
                a_cols[base_off + u] = (col_int >> (64 * u)) & mask64

        local_s = self.project_state(ambient_state)
        x_int = 0
        for i, poly in enumerate(self.lift.basis_anf):
            if anf_eval(poly, local_s):
                x_int |= 1 << i
        x_words = [(x_int >> (64 * u)) & mask64 for u in range(n_words)]
        return KeyStateCapsule.from_gf2_affine(
            capsule_id=capsule_id,
            n_words=n_words,
            x_words=x_words,
            b_words=[0] * n_words,
            a_cols=a_cols,
            clock_id=clock_id,
            origin=0,
            stride=1,
            tick=0,
            intention_scope=intention_scope,
            external_anchors=external_anchors,
            max_local_bytes=65536,
        )

    def read_outputs_from_words(self, words: Sequence[int]) -> tuple[int, ...]:
        q_mask = sum(int(words[u]) << (64 * u) for u in range(len(words)))
        return tuple((rm & q_mask).bit_count() & 1 for rm in self.readout_masks)


@dataclass(frozen=True)
class FactoredBooleanKoopmanLift:
    r"""Exact Factored Multi-Capsule Koopman Decomposition ($K_1 \ltimes K_2 \ltimes \dots \ltimes K_r$).

    Breaks past the 512-bit single-capsule VLKC wall on coupled nonlinear Boolean systems by
    discovering exact $T$-invariant dependency closures $S_1, \dots, S_r$, lifting each factor
    into a verified `VLKC` (`gf2_affine`, $\dim(K_j) \le 512$), and linking their outputs through
    an exact Boolean ANF readout combinator $C(y_0, \dots, y_{K-1})$.
    Fails closed with `NonlinearLiftRefused("REFUSED_IRREDUCIBLE_KOOPMAN_WALL: ...")` whenever no
    valid factorization exists within budget.
    """

    width: int
    operator_anf: tuple[tuple[int, ...], ...]
    observer_anf: tuple[int, ...]
    factors: tuple[KoopmanFactorSpec, ...]
    combinator_anf: tuple[int, ...]  # ANF over concatenated factor outputs y_0..y_{K-1}
    decomposition_kind: str  # "single_capsule" | "invariant_closure_product" | "skew_product_fiber" | "additive_split"
    max_capsule_dim: int

    @property
    def factor_dims(self) -> tuple[int, ...]:
        return tuple(f.koopman_dim for f in self.factors)

    @property
    def total_factored_dim(self) -> int:
        return sum(self.factor_dims)

    @classmethod
    def construct(
        cls,
        width: int,
        operator_anf: Sequence[Sequence[int]],
        observer_anf: Sequence[int],
        *,
        max_capsule_dim: int | None = None,
        max_factors: int | None = None,
        skip_flat_attempt: bool = False,
    ) -> "FactoredBooleanKoopmanLift":
        if type(width) is not int or width < 2 or len(operator_anf) != width:
            raise NonlinearLiftRefused("FactoredBooleanKoopmanLift requires width >= 2 matching operator rows.")
        if max_capsule_dim is not None and (type(max_capsule_dim) is not int or max_capsule_dim < 1):
            raise NonlinearLiftRefused("max_capsule_dim must be a positive integer or None.")
        if max_factors is not None and (type(max_factors) is not int or max_factors < 1):
            raise NonlinearLiftRefused("max_factors must be a positive integer or None.")

        op_norm = tuple(_normalize_anf_poly(row, width) for row in operator_anf)
        obs_norm = _normalize_anf_poly(observer_anf, width)

        # Fast path 0: single flat capsule fits directly within max_capsule_dim (or unbounded when None)
        if not skip_flat_attempt:
            try:
                flat_lift = BooleanKoopmanLift.construct(
                    width=width,
                    operators_anf=(op_norm,),
                    observers_anf=(obs_norm,),
                    max_basis_dim=max_capsule_dim,
                )
                rmasks = tuple(flat_lift._observer_decompositions((obs_norm,)))
                fac = KoopmanFactorSpec(
                    factor_index=0,
                    var_indices=tuple(range(width)),
                    local_observers_anf=(obs_norm,),
                    lift=flat_lift,
                    readout_masks=rmasks,
                )
                return cls(
                    width=width,
                    operator_anf=op_norm,
                    observer_anf=obs_norm,
                    factors=(fac,),
                    combinator_anf=(1,),
                    decomposition_kind="single_capsule",
                    max_capsule_dim=max_capsule_dim if max_capsule_dim is not None else fac.koopman_dim,
                )
            except NonlinearLiftRefused:
                pass

        # Strategy 1: Exact invariant dependency-closure factorization (covers disjoint products AND
        # overlapping triangular/semidirect skew-products K_B ⋊ K_1, K_B ⋊ K_2!)
        closures = _dependency_closures(op_norm)
        obs_vars = sorted(_anf_vars_in_poly(obs_norm))
        closure_groups: dict[frozenset[int], list[int]] = {}
        for v in obs_vars:
            cset = closures[v]
            closure_groups.setdefault(cset, []).append(v)

        # Deterministic canonical order of distinct invariant closures
        ordered_closures = sorted(closure_groups.keys(), key=lambda s: (len(s), sorted(s)))
        if len(ordered_closures) >= 2:
            # Map each ambient variable in obs_vars to its closure group index
            var_to_group: dict[int, int] = {}
            for g_idx, cset in enumerate(ordered_closures):
                for v in closure_groups[cset]:
                    var_to_group[v] = g_idx

            # Decompose each monomial m in obs_norm into product of per-group local monomials
            group_submonomials: list[list[tuple[int, ...]]] = [[] for _ in ordered_closures]
            group_sub_idx: list[dict[tuple[int, ...], int]] = [{} for _ in ordered_closures]
            monomial_factor_refs: list[list[tuple[int, int]]] = []
            has_const_one = False

            for m in obs_norm:
                if m == 0:
                    has_const_one = True
                    continue
                per_group_mask: dict[int, int] = {}
                bits = m
                while bits:
                    lsb = bits & -bits
                    v = lsb.bit_length() - 1
                    g_idx = var_to_group[v]
                    per_group_mask[g_idx] = per_group_mask.get(g_idx, 0) | lsb
                    bits ^= lsb
                refs: list[tuple[int, int]] = []
                for g_idx in sorted(per_group_mask.keys()):
                    sub_sorted = sorted(ordered_closures[g_idx])
                    local_poly = _remap_anf_to_subset((per_group_mask[g_idx],), sub_sorted)
                    if local_poly not in group_sub_idx[g_idx]:
                        group_sub_idx[g_idx][local_poly] = len(group_submonomials[g_idx])
                        group_submonomials[g_idx].append(local_poly)
                    refs.append((g_idx, group_sub_idx[g_idx][local_poly]))
                monomial_factor_refs.append(refs)

            # Build bounded Koopman capsules per invariant closure (splitting local observers if needed)
            factors: list[KoopmanFactorSpec] = []
            ref_to_out_bit: dict[tuple[int, int], int] = {}
            out_bit_cursor = 0
            closure_ok = True

            for g_idx, cset in enumerate(ordered_closures):
                sub_sorted = tuple(sorted(cset))
                sub_op = tuple(_remap_anf_to_subset(op_norm[v], sub_sorted) for v in sub_sorted)
                local_obs = tuple(group_submonomials[g_idx])
                if not local_obs:
                    continue
                # Pad 1-bit invariant subset to width 2 with inert dummy variable if needed by BooleanKoopmanLift
                eff_vars = sub_sorted
                eff_op = sub_op
                if len(eff_vars) == 1:
                    eff_op = (sub_op[0], (2,))
                try:
                    lift = BooleanKoopmanLift.construct(
                        width=max(2, len(eff_vars)),
                        operators_anf=(eff_op,),
                        observers_anf=local_obs,
                        max_basis_dim=max_capsule_dim,
                    )
                    rmasks = tuple(lift._observer_decompositions(local_obs))
                    factors.append(
                        KoopmanFactorSpec(
                            factor_index=len(factors),
                            var_indices=eff_vars,
                            local_observers_anf=local_obs,
                            lift=lift,
                            readout_masks=rmasks,
                        )
                    )
                    for l_idx in range(len(local_obs)):
                        ref_to_out_bit[(g_idx, l_idx)] = out_bit_cursor
                        out_bit_cursor += 1
                except NonlinearLiftRefused:
                    # Try splitting local observers into individual capsules on the same invariant closure
                    for l_idx, single_obs in enumerate(local_obs):
                        try:
                            lift = BooleanKoopmanLift.construct(
                                width=max(2, len(eff_vars)),
                                operators_anf=(eff_op,),
                                observers_anf=(single_obs,),
                                max_basis_dim=max_capsule_dim,
                            )
                        except NonlinearLiftRefused:
                            closure_ok = False
                            break
                        rmasks = tuple(lift._observer_decompositions((single_obs,)))
                        factors.append(
                            KoopmanFactorSpec(
                                factor_index=len(factors),
                                var_indices=eff_vars,
                                local_observers_anf=(single_obs,),
                                lift=lift,
                                readout_masks=rmasks,
                            )
                        )
                        ref_to_out_bit[(g_idx, l_idx)] = out_bit_cursor
                        out_bit_cursor += 1
                    if not closure_ok:
                        break

            if (
                closure_ok
                and len(factors) >= 1
                and (max_factors is None or len(factors) <= max_factors)
                and out_bit_cursor <= 52
            ):
                comb_set: set[int] = set()
                if has_const_one:
                    comb_set.add(0)
                for refs in monomial_factor_refs:
                    cmask = 0
                    for ref in refs:
                        cmask |= 1 << ref_to_out_bit[ref]
                    if cmask in comb_set:
                        comb_set.remove(cmask)
                    else:
                        comb_set.add(cmask)
                # Detect disjoint product vs overlapping triangular skew-product
                has_overlap = any(
                    bool(set(ordered_closures[i]) & set(ordered_closures[j]))
                    for i in range(len(ordered_closures))
                    for j in range(i + 1, len(ordered_closures))
                )
                kind = "skew_product_fiber" if has_overlap else "invariant_closure_product"
                eff_max_dim = (
                    max_capsule_dim
                    if max_capsule_dim is not None
                    else max(f.koopman_dim for f in factors)
                )
                return cls(
                    width=width,
                    operator_anf=op_norm,
                    observer_anf=obs_norm,
                    factors=tuple(factors),
                    combinator_anf=tuple(sorted(comb_set)),
                    decomposition_kind=kind,
                    max_capsule_dim=eff_max_dim,
                )

        # Strategy 2: Additive XOR split across individual non-constant monomials of obs_norm
        non_const = [m for m in obs_norm if m != 0]
        if len(non_const) >= 2 and (max_factors is None or len(non_const) <= max_factors):
            add_factors: list[KoopmanFactorSpec] = []
            add_ok = True
            for m in non_const:
                m_vars = _anf_vars_in_poly((m,))
                cset: set[int] = set()
                for v in m_vars:
                    cset.update(closures[v])
                sub_sorted = tuple(sorted(cset))
                sub_op = tuple(_remap_anf_to_subset(op_norm[v], sub_sorted) for v in sub_sorted)
                local_m = _remap_anf_to_subset((m,), sub_sorted)
                eff_op = (sub_op[0], (2,)) if len(sub_sorted) == 1 else sub_op
                try:
                    lift = BooleanKoopmanLift.construct(
                        width=max(2, len(sub_sorted)),
                        operators_anf=(eff_op,),
                        observers_anf=(local_m,),
                        max_basis_dim=max_capsule_dim,
                    )
                except NonlinearLiftRefused:
                    add_ok = False
                    break
                rmasks = tuple(lift._observer_decompositions((local_m,)))
                add_factors.append(
                    KoopmanFactorSpec(
                        factor_index=len(add_factors),
                        var_indices=sub_sorted,
                        local_observers_anf=(local_m,),
                        lift=lift,
                        readout_masks=rmasks,
                    )
                )
            if add_ok and (max_factors is None or len(add_factors) <= max_factors):
                comb_terms = [1 << i for i in range(len(add_factors))]
                if 0 in obs_norm:
                    comb_terms.insert(0, 0)
                eff_max_dim = (
                    max_capsule_dim
                    if max_capsule_dim is not None
                    else max(f.koopman_dim for f in add_factors)
                )
                return cls(
                    width=width,
                    operator_anf=op_norm,
                    observer_anf=obs_norm,
                    factors=tuple(add_factors),
                    combinator_anf=tuple(sorted(comb_terms)),
                    decomposition_kind="additive_split",
                    max_capsule_dim=eff_max_dim,
                )

        raise NonlinearLiftRefused(
            f"REFUSED_IRREDUCIBLE_KOOPMAN_WALL: no factored multi-capsule decomposition exists "
            f"within max_capsule_dim={max_capsule_dim} and max_factors={max_factors}."
        )

    def evaluate_direct(self, state_bits: int, steps: int) -> int:
        """Direct state evolution with cycle detection (for exact oracle cross-checking)."""
        if steps < 0:
            raise NonlinearLiftRefused("steps must be >= 0.")
        cur = int(state_bits) & ((1 << self.width) - 1)
        seen: dict[int, int] = {cur: 0}
        hist: list[int] = [cur]
        for s in range(1, steps + 1):
            nxt = 0
            for i, row in enumerate(self.operator_anf):
                if anf_eval(row, cur):
                    nxt |= 1 << i
            cur = nxt
            if cur in seen:
                c0 = seen[cur]
                clen = s - c0
                cur = hist[c0 + ((steps - c0) % clen)]
                break
            seen[cur] = s
            hist.append(cur)
        return anf_eval(self.observer_anf, cur)

    def jump_with_parity(
        self,
        state_bits: int,
        steps: int,
        *,
        include_wasm: bool = True,
        capsule_prefix: str = "stage21-fk",
    ) -> dict[str, Any]:
        """Step all factor VLKC capsules independently across Python/Rust/WASM and combine via C."""
        from vl.capsule import verify_cross_interpreter_parity

        if steps < 0:
            raise NonlinearLiftRefused("steps must be >= 0.")
        packed_outputs = 0
        out_cursor = 0
        factor_reports: list[dict[str, Any]] = []
        interps_common: set[str] | None = None

        for fac in self.factors:
            cap = fac.to_vlkc_capsule(
                capsule_id=f"{capsule_prefix}-f{fac.factor_index}",
                ambient_state=state_bits,
            )
            parity = verify_cross_interpreter_parity(cap, steps, include_wasm=include_wasm)
            next_words = [int(w, 10) for w in parity["next_capsule"]["state"]["words_dec"]]
            outs = fac.read_outputs_from_words(next_words)
            for bit in outs:
                if bit:
                    packed_outputs |= 1 << out_cursor
                out_cursor += 1
            iset = set(parity["interpreters_verified"])
            interps_common = iset if interps_common is None else (interps_common & iset)
            factor_reports.append(
                {
                    "factor_index": fac.factor_index,
                    "initial_capsule_digest": cap.capsule_digest,
                    "interpreters_verified": list(parity["interpreters_verified"]),
                    "jumped_capsule_digest": parity["capsule_digest"],
                    "koopman_dim": fac.koopman_dim,
                    "var_indices": list(fac.var_indices),
                    "vlkc_n_words": int(cap.law["n_words"]),
                    "wire_sha256": parity["wire_sha256"],
                }
            )

        predicted_bit = anf_eval(self.combinator_anf, packed_outputs)
        return {
            "combinator_anf": list(self.combinator_anf),
            "decomposition_kind": self.decomposition_kind,
            "factor_count": len(self.factors),
            "factor_reports": factor_reports,
            "interpreters_verified": sorted(interps_common or set()),
            "predicted_bit": int(predicted_bit),
            "steps": int(steps),
            "total_factored_dim": self.total_factored_dim,
        }


# ============================================================================
# 8. Stage 21 (`U_{1.1}`): General Prime-Field F_p Polynomial Carleman Discovery
#    & Portable VLKC Kind 5 (`carleman_fp`) Lift
# ============================================================================

FpPoly = dict[tuple[int, ...], int]


def _fp_reduce_exp(exp: tuple[int, ...], p: int) -> tuple[int, ...]:
    """Fermat's Little Theorem reduction in F_p[x_0..x_{k-1}]/(x_i^p - x_i)."""
    pm1 = p - 1
    return tuple(0 if e == 0 else (1 + ((e - 1) % pm1)) for e in exp)


def _fp_poly_add(a: FpPoly, b: FpPoly, p: int) -> FpPoly:
    out = dict(a)
    for exp, coeff in b.items():
        nv = (out.get(exp, 0) + coeff) % p
        if nv:
            out[exp] = nv
        else:
            out.pop(exp, None)
    return out


def _fp_poly_scale(a: FpPoly, scalar: int, p: int) -> FpPoly:
    s = scalar % p
    if s == 0:
        return {}
    return {exp: (c * s) % p for exp, c in a.items() if (c * s) % p != 0}


def _fp_poly_mul(a: FpPoly, b: FpPoly, p: int, *, max_terms: int | None = None) -> FpPoly:
    if not a or not b:
        return {}
    out: FpPoly = {}
    for ea, ca in a.items():
        for eb, cb in b.items():
            ec = _fp_reduce_exp(tuple(x + y for x, y in zip(ea, eb)), p)
            nv = (out.get(ec, 0) + ca * cb) % p
            if nv:
                out[ec] = nv
            else:
                out.pop(ec, None)
            if max_terms is not None and len(out) > max_terms:
                raise NonlinearLiftRefused("F_p polynomial product exceeded term budget.")
    return out


def _fp_poly_pow(base: FpPoly, exp_n: int, k: int, p: int, *, max_terms: int | None = None) -> FpPoly:
    zero_exp = (0,) * k
    acc: FpPoly = {zero_exp: 1}
    cur = dict(base)
    n = exp_n
    while n > 0:
        if n & 1:
            acc = _fp_poly_mul(acc, cur, p, max_terms=max_terms)
        n >>= 1
        if n > 0:
            cur = _fp_poly_mul(cur, cur, p, max_terms=max_terms)
    return acc


def _fp_poly_eval(poly: FpPoly, state: Sequence[int], p: int) -> int:
    acc = 0
    for exp, coeff in poly.items():
        term = coeff
        for xi, ei in zip(state, exp):
            if ei:
                term = (term * pow(xi % p, ei, p)) % p
                if term == 0:
                    break
        acc = (acc + term) % p
    return acc


def _fp_poly_pullback(
    poly: FpPoly, transition_polys: Sequence[FpPoly], p: int, *, max_terms: int | None = None
) -> FpPoly:
    k = len(transition_polys)
    zero_exp = (0,) * k
    out: FpPoly = {}
    for exp, coeff in poly.items():
        term: FpPoly = {zero_exp: coeff % p}
        for var_i, ei in enumerate(exp):
            if ei:
                pw = _fp_poly_pow(transition_polys[var_i], ei, k, p, max_terms=max_terms)
                term = _fp_poly_mul(term, pw, p, max_terms=max_terms)
                if not term:
                    break
        out = _fp_poly_add(out, term, p)
        if max_terms is not None and len(out) > max_terms:
            raise NonlinearLiftRefused("F_p polynomial pullback exceeded term budget.")
    return out


def _fp_monomial_exponents(k: int, max_degree: int, p: int) -> list[tuple[int, ...]]:
    """Enumerate canonical exponent tuples of total degree <= max_degree with each e_i < p."""
    res: list[tuple[int, ...]] = []

    def _gen(idx: int, rem: int, cur: list[int]) -> None:
        if idx == k:
            if rem == 0:
                res.append(tuple(cur))
            return
        max_e = min(rem, p - 1)
        for e in range(max_e, -1, -1):
            cur.append(e)
            _gen(idx + 1, rem - e, cur)
            cur.pop()

    for deg in range(0, max_degree + 1):
        _gen(0, deg, [])
    return res


def _fp_solve_overdetermined_unique(
    rows: Sequence[Sequence[int]], rhs: Sequence[int], width: int, p: int
) -> list[int] | None:
    """Solve `A x = b (mod p)` returning unique solution iff full column rank and exact consistency."""
    if len(rows) < width:
        return None
    aug = [([v % p for v in rows[r]] + [rhs[r] % p]) for r in range(len(rows))]
    piv_row = 0
    piv_cols: list[int] = []
    for col in range(width):
        sel = next((r for r in range(piv_row, len(aug)) if aug[r][col] != 0), None)
        if sel is None:
            return None  # Rank deficient -> not uniquely determined!
        aug[piv_row], aug[sel] = aug[sel], aug[piv_row]
        inv = pow(aug[piv_row][col], -1, p)
        aug[piv_row] = [(v * inv) % p for v in aug[piv_row]]
        for r in range(len(aug)):
            if r != piv_row and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [(aug[r][c] - fac * aug[piv_row][c]) % p for c in range(width + 1)]
        piv_cols.append(col)
        piv_row += 1
    if len(piv_cols) != width:
        return None
    for r in range(piv_row, len(aug)):
        if aug[r][width] != 0:
            return None  # Inconsistent equation!
    return [aug[i][width] for i in range(width)]


@dataclass(frozen=True)
class FpCarlemanRecurrenceLift:
    r"""Exact prime-field $\mathbb{F}_p$ polynomial Carleman lift compiled to portable `VLKC` Kind 5.

    Satisfies $\Phi_{\mathbb{F}_p}(T_{\text{poly}}^{[N]}(x_0)) \equiv M_p^N \Phi_{\mathbb{F}_p}(x_0) \pmod p$
    for all horizons $N \in \mathbb{N}$ (Lean 4 certified in `VLMath.Core.FactoredKoopman`).
    """

    modulus_p: int
    state_dim: int
    degree: int
    transition_polys: tuple[FpPoly, ...]
    basis_polys: tuple[FpPoly, ...]  # index 0 is constant 1; indices 1..state_dim are x_0..x_{k-1}
    carleman_matrix: tuple[tuple[int, ...], ...]  # m x m exact matrix mod p
    discovery_method: str  # "observed_unique_fit" | "declared_polynomial"
    holdout_verified: int

    @property
    def carleman_dim(self) -> int:
        return len(self.basis_polys)

    def step_state(self, state: Sequence[int]) -> tuple[int, ...]:
        s = tuple(int(v) % self.modulus_p for v in state)
        return tuple(_fp_poly_eval(poly, s, self.modulus_p) for poly in self.transition_polys)

    def evaluate_direct(self, x0: Sequence[int], steps: int) -> tuple[int, ...]:
        if steps < 0:
            raise NonlinearLiftRefused("steps must be >= 0.")
        cur = tuple(int(v) % self.modulus_p for v in x0)
        seen: dict[tuple[int, ...], int] = {cur: 0}
        hist: list[tuple[int, ...]] = [cur]
        for s in range(1, steps + 1):
            cur = self.step_state(cur)
            if cur in seen:
                c0 = seen[cur]
                clen = s - c0
                return hist[c0 + ((steps - c0) % clen)]
            seen[cur] = s
            hist.append(cur)
        return cur

    def eval_basis(self, state: Sequence[int]) -> list[int]:
        s = tuple(int(v) % self.modulus_p for v in state)
        return [_fp_poly_eval(bp, s, self.modulus_p) for bp in self.basis_polys]

    @classmethod
    def from_polynomials(
        cls,
        modulus_p: int,
        transition_polys: Sequence[Mapping[tuple[int, ...], int]],
        *,
        max_carleman_dim: int | None = None,
        discovery_method: str = "declared_polynomial",
        holdout_verified: int = 0,
    ) -> "FpCarlemanRecurrenceLift":
        if not BRIDGE._is_prime_u32(modulus_p) or modulus_p < 3:
            raise NonlinearLiftRefused(f"Requires odd prime modulus p in [3, 2^31-1], got {modulus_p!r}.")
        k = len(transition_polys)
        if k < 1:
            raise NonlinearLiftRefused("Require state_dim >= 1.")
        if max_carleman_dim is not None and (type(max_carleman_dim) is not int or max_carleman_dim < 1):
            raise NonlinearLiftRefused("max_carleman_dim must be a positive integer or None.")

        norm_trans: list[FpPoly] = []
        max_deg = 0
        for poly in transition_polys:
            cleaned: FpPoly = {}
            for exp, coeff in poly.items():
                if len(exp) != k or any(type(e) is not int or e < 0 for e in exp):
                    raise NonlinearLiftRefused("Invalid exponent tuple in F_p transition polynomial.")
                rexp = _fp_reduce_exp(tuple(exp), modulus_p)
                nv = (cleaned.get(rexp, 0) + int(coeff)) % modulus_p
                if nv:
                    cleaned[rexp] = nv
                else:
                    cleaned.pop(rexp, None)
            for exp in cleaned:
                max_deg = max(max_deg, sum(exp))
            norm_trans.append(cleaned)

        # Exact row-echelon Carleman closure over F_p[x]/(x_i^p - x_i)
        basis_list: list[FpPoly] = []
        pivots: dict[tuple[int, ...], tuple[FpPoly, dict[int, int]]] = {}

        def _lead_key(poly: FpPoly) -> tuple[int, ...]:
            return max(poly.keys(), key=lambda e: (sum(e), e))

        def _reduce(poly: FpPoly) -> tuple[FpPoly, dict[int, int]]:
            rem = dict(poly)
            coords: dict[int, int] = {}
            while rem:
                lk = _lead_key(rem)
                if lk not in pivots:
                    break
                p_poly, p_coords = pivots[lk]
                fac = rem[lk]  # p_poly is monic at lk
                # rem -= fac * p_poly
                for e, cv in p_poly.items():
                    nv = (rem.get(e, 0) - fac * cv) % modulus_p
                    if nv:
                        rem[e] = nv
                    else:
                        rem.pop(e, None)
                # coords += fac * p_coords
                for b_idx, bv in p_coords.items():
                    nc = (coords.get(b_idx, 0) + fac * bv) % modulus_p
                    if nc:
                        coords[b_idx] = nc
                    else:
                        coords.pop(b_idx, None)
            return rem, coords

        def _insert(poly: FpPoly) -> None:
            rem, coords = _reduce(poly)
            if not rem:
                return
            if max_carleman_dim is not None and len(basis_list) >= max_carleman_dim:
                raise NonlinearLiftRefused(
                    f"REFUSED_CARLEMAN_DIMENSION_WALL: F_p Carleman closure exceeded max_carleman_dim={max_carleman_dim}."
                )
            idx = len(basis_list)
            basis_list.append(poly)
            lk = _lead_key(rem)
            inv = pow(rem[lk], -1, modulus_p)
            monic = _fp_poly_scale(rem, inv, modulus_p)
            # monic = inv * (poly - sum_{j} coords[j] * basis[j])
            piv_coords: dict[int, int] = {idx: inv}
            for b_idx, bv in coords.items():
                nv = (-inv * bv) % modulus_p
                if nv:
                    piv_coords[b_idx] = nv
            pivots[lk] = (monic, piv_coords)

        # Seed basis with constant 1 followed by coordinates x_0..x_{k-1}
        _insert({(0,) * k: 1})
        for i in range(k):
            unit = tuple(1 if j == i else 0 for j in range(k))
            _insert({unit: 1})

        cursor = 0
        while cursor < len(basis_list):
            pb = _fp_poly_pullback(basis_list[cursor], norm_trans, modulus_p)
            _insert(pb)
            cursor += 1

        m = len(basis_list)
        mat_rows: list[tuple[int, ...]] = []
        for i in range(m):
            pb = _fp_poly_pullback(basis_list[i], norm_trans, modulus_p)
            rem, coords = _reduce(pb)
            if rem:
                raise NonlinearLiftRefused("F_p Carleman pullback failed exact span decomposition.")
            mat_rows.append(tuple(coords.get(j, 0) % modulus_p for j in range(m)))

        return cls(
            modulus_p=modulus_p,
            state_dim=k,
            degree=max(1, max_deg),
            transition_polys=tuple(norm_trans),
            basis_polys=tuple(basis_list),
            carleman_matrix=tuple(mat_rows),
            discovery_method=discovery_method,
            holdout_verified=holdout_verified,
        )

    @classmethod
    def discover_from_transitions(
        cls,
        modulus_p: int,
        transitions: Sequence[tuple[Sequence[int], Sequence[int]]],
        *,
        max_degree: int = 3,
        holdout: int = 6,
        max_carleman_dim: int | None = None,
    ) -> "FpCarlemanRecurrenceLift":
        """Discover unique degree-d polynomial dynamics over F_p from observed `(s_t, s_{t+1})` pairs,
        verify 100% holdout exactness, and lift to exact modular Carleman matrix M_p (VLKC Kind 5).
        """
        if not BRIDGE._is_prime_u32(modulus_p) or modulus_p < 3:
            raise NonlinearLiftRefused("Requires odd prime modulus p in [3, 2^31-1].")
        if type(max_degree) is not int or max_degree < 2:
            raise NonlinearLiftRefused("Require max_degree >= 2.")
        if type(holdout) is not int or holdout < 1:
            raise NonlinearLiftRefused("holdout must be a positive integer >= 1.")
        if len(transitions) <= holdout + 2:
            raise NonlinearLiftRefused("Insufficient transition observations for unique discovery + holdout.")
        k = len(transitions[0][0])
        if k < 1:
            raise NonlinearLiftRefused("Require state_dim >= 1 for F_p polynomial discovery.")

        norm_pairs = [
            (tuple(int(v) % modulus_p for v in s), tuple(int(v) % modulus_p for v in ns))
            for s, ns in transitions
        ]
        if any(len(s) != k or len(ns) != k for s, ns in norm_pairs):
            raise NonlinearLiftRefused("Inconsistent state tuple width in transitions.")

        train = norm_pairs[:-holdout]
        held = norm_pairs[-holdout:]

        discovered_polys: list[FpPoly] = []
        max_found_deg = 0
        for coord in range(k):
            found: FpPoly | None = None
            max_eff_deg = min(max_degree, k * (modulus_p - 1))
            for deg in range(1, max_eff_deg + 1):
                mons = _fp_monomial_exponents(k, deg, modulus_p)
                design = [
                    [
                        math.prod(pow(s[j], e[j], modulus_p) for j in range(k)) % modulus_p
                        for e in mons
                    ]
                    for s, _ in train
                ]
                rhs = [ns[coord] for _, ns in train]
                sol = _fp_solve_overdetermined_unique(design, rhs, len(mons), modulus_p)
                if sol is None:
                    continue
                poly: FpPoly = {mons[idx]: sol[idx] for idx in range(len(mons)) if sol[idx] != 0}
                if all(_fp_poly_eval(poly, s, modulus_p) == ns[coord] for s, ns in held):
                    found = poly
                    max_found_deg = max(max_found_deg, max((sum(e) for e in poly), default=0))
                    break
            if found is None:
                raise NonlinearLiftRefused(
                    f"REFUSED_UNIDENTIFIED_FP_LAW: coordinate {coord} has no unique degree<={max_degree} law mod {modulus_p}."
                )
            discovered_polys.append(found)

        if max_found_deg < 2:
            raise NonlinearLiftRefused(
                "REFUSED_UNIDENTIFIED_FP_LAW: discovered law is purely affine (degree < 2)."
            )

        return cls.from_polynomials(
            modulus_p=modulus_p,
            transition_polys=discovered_polys,
            max_carleman_dim=max_carleman_dim,
            discovery_method="observed_unique_fit",
            holdout_verified=len(held),
        )

    def to_vlkc_capsule(
        self,
        *,
        capsule_id: str,
        x0: Sequence[int],
        clock_id: str = "stage21.carleman_fp",
        intention_scope: str = "stage21:carleman_fp_lift",
        external_anchors: Sequence[Any] = (),
    ) -> Any:
        from vl.capsule import KeyStateCapsule

        phi0 = self.eval_basis(x0)
        return KeyStateCapsule.from_carleman_fp(
            capsule_id=capsule_id,
            modulus_p=self.modulus_p,
            values=phi0,
            matrix=[list(r) for r in self.carleman_matrix],
            clock_id=clock_id,
            origin=0,
            stride=1,
            tick=0,
            intention_scope=intention_scope,
            external_anchors=external_anchors,
            max_local_bytes=65536,
        )

    def jump_with_parity(
        self,
        x0: Sequence[int],
        steps: int,
        *,
        include_wasm: bool = True,
        capsule_id: str = "stage21-carleman-fp",
    ) -> dict[str, Any]:
        from vl.capsule import verify_cross_interpreter_parity

        cap = self.to_vlkc_capsule(capsule_id=capsule_id, x0=x0)
        parity = verify_cross_interpreter_parity(cap, steps, include_wasm=include_wasm)
        jumped_vals = list(parity["next_capsule"]["state"]["values"])
        predicted_state = tuple(int(jumped_vals[1 + i]) for i in range(self.state_dim))
        # Runtime Veronese / algebraic variety check on ALL basis polynomials!
        expected_basis = self.eval_basis(predicted_state)
        if jumped_vals != expected_basis:
            raise NonlinearLiftRefused("Carleman F_p jumped vector left the polynomial feature variety!")
        return {
            "carleman_dim": self.carleman_dim,
            "degree": self.degree,
            "initial_capsule_digest": cap.capsule_digest,
            "interpreters_verified": list(parity["interpreters_verified"]),
            "jumped_capsule_digest": parity["capsule_digest"],
            "modulus_p": self.modulus_p,
            "predicted_state": list(predicted_state),
            "steps": int(steps),
            "variety_verified": True,
            "wire_sha256": parity["wire_sha256"],
        }

