r"""Observer-Relative Exact-Rational Hankel Predictive Law (`PBG-005`),
refactored from `VL-I-main/src/vli/source_hankel_ground.py`.

Zero third-party dependencies — operates strictly over $\mathbb{Q}$ (`fractions.Fraction`).
Given ONLY a black-box trace probe $P: \Sigma^* \to \mathbb{Q}$ (zero access to hidden transition
matrices), builds the Hankel matrix $H_{u, v} = P(u \cdot v)$, selects a minimal independent
prefix/suffix basis $(B_P, B_S)$ of rank $r$, extracts the exact finite linear representation
$(\alpha, \{A_\sigma\}_{\sigma \in \Sigma}, \beta)$ satisfying:
$$P(\sigma_1 \cdots \sigma_k) = \alpha^\top A_{\sigma_1} \cdots A_{\sigma_k} \beta,$$
supports monotone counterexample-driven basis expansion, and provides exact source commutation
certification.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from vl.canonical import domain_digest


class HankelLawError(ValueError):
    """Raised on inconsistent Hankel basis, rank budget overflow, or commutation mismatch."""


def _q_solve(matrix: Sequence[Sequence[Fraction]], rhs: Sequence[Fraction]) -> tuple[Fraction, ...]:
    n = len(matrix)
    if n == 0 or len(rhs) != n or any(len(row) != n for row in matrix):
        raise HankelLawError("Square non-empty rational matrix required.")
    aug = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            raise HankelLawError("Singular Hankel basis matrix.")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        inv = Fraction(1, 1) / aug[col][col]
        aug[col] = [v * inv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [a - fac * b for a, b in zip(aug[r], aug[col])]
    return tuple(row[-1] for row in aug)


def _q_rank(rows: Sequence[Sequence[Fraction]]) -> int:
    if not rows:
        return 0
    ncols = len(rows[0])
    mat = [list(r) for r in rows]
    rank = 0
    for c in range(ncols):
        piv = next((r for r in range(rank, len(mat)) if mat[r][c] != 0), None)
        if piv is None:
            continue
        mat[rank], mat[piv] = mat[piv], mat[rank]
        inv = Fraction(1, 1) / mat[rank][c]
        mat[rank] = [v * inv for v in mat[rank]]
        for r in range(rank + 1, len(mat)):
            if mat[r][c] != 0:
                fac = mat[r][c]
                mat[r] = [a - fac * b for a, b in zip(mat[r], mat[rank])]
        rank += 1
    return rank


def _q_matvec(mat: Sequence[Sequence[Fraction]], vec: Sequence[Fraction]) -> tuple[Fraction, ...]:
    return tuple(sum((a * b for a, b in zip(row, vec)), Fraction(0, 1)) for row in mat)


def _q_rowmat(row: Sequence[Fraction], mat: Sequence[Sequence[Fraction]]) -> tuple[Fraction, ...]:
    if not mat:
        return ()
    ncols = len(mat[0])
    return tuple(sum((row[k] * mat[k][j] for k in range(len(row))), Fraction(0, 1)) for j in range(ncols))


def _q_matmul(left: Sequence[Sequence[Fraction]], right: Sequence[Sequence[Fraction]]) -> tuple[tuple[Fraction, ...], ...]:
    ncols = len(right[0])
    return tuple(
        tuple(sum((left[i][k] * right[k][j] for k in range(len(left[0]))), Fraction(0, 1)) for j in range(ncols))
        for i in range(len(left))
    )


def _to_q(val: int | str | Fraction) -> Fraction:
    if isinstance(val, bool) or not isinstance(val, (int, str, Fraction)):
        raise HankelLawError(f"Exact rational (int/str/Fraction) required, got {type(val).__name__}.")
    return Fraction(val)


@dataclass(frozen=True)
class HankelPredictiveLaw:
    """Minimal exact-rational finite linear representation `(alpha, transitions, beta)` learned from probes."""

    alphabet: tuple[str, ...]
    prefixes: tuple[str, ...]
    suffixes: tuple[str, ...]
    alpha: tuple[Fraction, ...]
    transitions: dict[str, tuple[tuple[Fraction, ...], ...]]
    beta: tuple[Fraction, ...]
    probes_used: int
    law_digest: str

    @property
    def rank(self) -> int:
        return len(self.prefixes)

    def predict(self, word: str) -> Fraction:
        """Predict exact rational trace weight $P(w) = \\alpha^\\top A_{w_1} \\cdots A_{w_k} \\beta$."""
        if self.rank == 0:
            return Fraction(0, 1)
        vec = self.alpha
        for sym in word:
            if sym not in self.transitions:
                raise HankelLawError(f"Symbol {sym!r} outside law alphabet {self.alphabet!r}.")
            vec = _q_rowmat(vec, self.transitions[sym])
        return sum((a * b for a, b in zip(vec, self.beta)), Fraction(0, 1))

    def verify_on_words(self, probe_fn: Callable[[str], int | str | Fraction], words: Sequence[str]) -> list[str]:
        """Return list of counterexample words where `predict(w) != probe_fn(w)`."""
        return [w for w in words if self.predict(w) != _to_q(probe_fn(w))]

    def certify_commutation_against_linear_source(
        self,
        source_alpha: Sequence[Fraction],
        source_transitions: dict[str, Sequence[Sequence[Fraction]]],
        source_beta: Sequence[Fraction],
    ) -> dict[str, Any]:
        """Source-native infinite-horizon commutation audit: verifies `alpha_L = alpha_S * S_mat`,
        `A_L[a] * S_mat_right == ...` via exact basis embedding matrices over Q.
        """
        # Build prefix-state rows U[i] = alpha_S * A_S(p_i) and suffix columns V[j] = A_S(s_j) * beta_S
        r = self.rank
        u_rows: list[tuple[Fraction, ...]] = []
        for p in self.prefixes:
            v = tuple(source_alpha)
            for sym in p:
                v = _q_rowmat(v, source_transitions[sym])
            u_rows.append(v)
        v_cols: list[tuple[Fraction, ...]] = []
        for s in self.suffixes:
            v = tuple(source_beta)
            for sym in reversed(s):
                v = _q_matvec(source_transitions[sym], v)
            v_cols.append(v)
        # Check U * V == H (the basis Gram matrix) and U * A_S[sym] * V == H_sym == H * A_L[sym]
        dim = len(source_alpha)
        v_mat = tuple(tuple(v_cols[j][i] for j in range(r)) for i in range(dim))
        h_mat = _q_matmul(u_rows, v_mat)
        # Verify A_L[sym]: H * A_L[sym] == U * A_S[sym] * V (right-action form used in learn_hankel_law)
        for sym in self.alphabet:
            lhs = _q_matmul(self.transitions[sym], h_mat)
            rhs = _q_matmul(_q_matmul(u_rows, source_transitions[sym]), v_mat)
            if lhs != rhs:
                return {"certified": False, "failed_symbol": sym}
        # Verify initial/final vectors: alpha_L * H == alpha_S * V and beta_L == U * beta_S
        rhs_init = _q_rowmat(source_alpha, v_mat)
        lhs_init = _q_rowmat(self.alpha, h_mat)
        rhs_final = tuple(sum((u_rows[i][k] * source_beta[k] for k in range(dim)), Fraction(0, 1)) for i in range(r))
        if lhs_init != rhs_init or self.beta != rhs_final:
            return {"certified": False, "failed_symbol": "boundary"}
        return {
            "certified": True,
            "law_digest": self.law_digest,
            "rank": r,
            "status": "CERTIFIED_INFINITE_HORIZON_COMMUTATION",
        }


def learn_hankel_predictive_law(
    alphabet: Sequence[str],
    probe_fn: Callable[[str], int | str | Fraction],
    *,
    max_depth: int = 3,
    max_rank: int = 16,
    counterexamples: Sequence[str] = (),
) -> HankelPredictiveLaw:
    """Learn exact minimal rational Hankel predictive law from black-box probes `probe_fn(word)`."""
    alpha_t = tuple(alphabet)
    if not alpha_t or len(alpha_t) > 12:
        raise HankelLawError("Alphabet must contain 1..12 symbols.")

    cache: dict[str, Fraction] = {}

    def _probe(w: str) -> Fraction:
        if w not in cache:
            cache[w] = _to_q(probe_fn(w))
        return cache[w]

    # Candidate prefixes and suffixes up to `max_depth`, plus all prefixes/suffixes of supplied counterexamples
    cand_p: list[str] = [""]
    cand_s: list[str] = [""]
    frontier = [""]
    for _ in range(max_depth):
        nxt: list[str] = []
        for w in frontier:
            for sym in alpha_t:
                nw = w + sym
                nxt.append(nw)
                cand_p.append(nw)
                cand_s.append(nw)
        frontier = nxt
    for cx in counterexamples:
        for i in range(len(cx) + 1):
            p = cx[:i]
            s = cx[i:]
            if p not in cand_p:
                cand_p.append(p)
            if s not in cand_s:
                cand_s.append(s)

    # Greedily grow an invertible square basis `(prefixes, suffixes)` with rank increasing strictly by 1
    prefixes: list[str] = []
    suffixes: list[str] = []
    for p in cand_p:
        if len(prefixes) >= max_rank:
            break
        for s in cand_s:
            if s in suffixes:
                continue
            trial_p = [*prefixes, p]
            trial_s = [*suffixes, s]
            h_trial = [[_probe(u + v) for v in trial_s] for u in trial_p]
            if _q_rank(h_trial) == len(trial_p):
                prefixes = trial_p
                suffixes = trial_s
                break

    if not prefixes:
        # Zero trace everywhere on observed words
        dg = domain_digest("vl.hankel.pbg005.v1", {"alphabet": list(alpha_t), "rank": 0})
        return HankelPredictiveLaw(alpha_t, (), (), (), {a: () for a in alpha_t}, (), len(cache), dg)

    r = len(prefixes)
    h_basis = [[_probe(u + v) for v in suffixes] for u in prefixes]
    # Solve `alpha^T H = [P(s_0), ..., P(s_{r-1})]` <=> `H^T alpha = [P(s_j)]`
    h_t = [[h_basis[i][j] for i in range(r)] for j in range(r)]
    init_rhs = [_probe(s) for s in suffixes]
    alpha_vec = _q_solve(h_t, init_rhs)
    beta_vec = tuple(_probe(p) for p in prefixes)

    # For each symbol a, solve `A_a * H = H_a` where `(H_a)_{i,j} = P(p_i + a + s_j)`
    # Equivalently for row i of A_a: `H^T (A_a[i]^T) = H_a[i]^T`!
    transitions: dict[str, tuple[tuple[Fraction, ...], ...]] = {}
    for sym in alpha_t:
        rows_a: list[tuple[Fraction, ...]] = []
        for p in prefixes:
            rhs_row = [_probe(p + sym + s) for s in suffixes]
            rows_a.append(_q_solve(h_t, rhs_row))
        transitions[sym] = tuple(rows_a)

    dg = domain_digest(
        "vl.hankel.pbg005.v1",
        {
            "alphabet": list(alpha_t),
            "alpha": [str(q) for q in alpha_vec],
            "beta": [str(q) for q in beta_vec],
            "prefixes": prefixes,
            "suffixes": suffixes,
        },
    )
    return HankelPredictiveLaw(
        alphabet=alpha_t,
        prefixes=tuple(prefixes),
        suffixes=tuple(suffixes),
        alpha=alpha_vec,
        transitions=transitions,
        beta=beta_vec,
        probes_used=len(cache),
        law_digest=dg,
    )
