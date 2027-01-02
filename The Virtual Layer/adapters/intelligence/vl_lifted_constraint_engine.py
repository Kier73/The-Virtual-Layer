"""vl_lifted_constraint_engine

Consolidates all verified algorithmic layers developed across the Virtual Layer (`VL-E`),
external-peer Ground/Receipt audit, and tandem geometric-potential threads:

  Stage [0A]  Exact Z-Polynomial / Adder & Backward Grobner Lifter (v2.1):
              - Template-free semantic gate extraction (all 256 d<=3 gates, Maj3/MUX/AIG)
              - Exact integer Mobius inversion over Z[x]/(x^2 - x)
              - Top-down (MSB -> LSB) frontier-safe backward Grobner rewriting + full-ideal
                reconvergent-sharing fallback
              - Signed rank-1 bilinear factoring supporting unsigned (arbitrary polarity
                inversions), two's-complement signed / Booth multipliers, and modular
                truncated multipliers (P * Q == R mod 2^k via Hensel lifting)
  Stage [0B]  Exact Z-Cutting-Plane Clique Lifter (zero-symmetry Farkas 0 >= 1 UNSAT certs)
  Stage [1]   Exact F2 Parity Extractor + RREF (bitmask GF(2), LIFO undo stack, 0 = 1 certs)
  Stage [2]   Relational Factoring + 2-SAT SCC + Certified Automorphisms
              (hash proposes, canonical equality certifies)
  Stage [3]   Exact Zero-Float Dyadic S_fast (gamma = 1/16, exact `==` predict-before-flip
              potential check, separated PAWS integer weight events, floor-safe restarts)
  Stage [4]   Exact DPLL + Dynamic In-Search F2 (certifies residual nonlinear SAT/UNSAT &
              dynamic-linearized PRGs)

Receipt schema: "vl.constraint-motion.v1" (strictly zero-float, zero-bool; does NOT collide
with `pslm_core.PSLM_MOTION_SCHEMA = "vl.pslm-motion.v1"`).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations, product
import json
import math
import random
from typing import Any, Mapping, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    from vl_structural_constraint_search import ConstraintFormula  # type: ignore[import-not-found]
except Exception:
    @dataclass(frozen=True)
    class ConstraintFormula:  # type: ignore[no-redef]
        """Exact compatible zero-dependency Ground container for raw CNF."""

        n_variables: int
        clauses: tuple[tuple[tuple[int, int], ...], ...]
        n_clauses: int
        clause_lengths: tuple[int, ...]
        incidence: tuple[tuple[int, ...], ...]
        positive_occurrences: tuple[int, ...]
        negative_occurrences: tuple[int, ...]
        source_digest: str

        @classmethod
        def from_clauses(
            cls,
            n_variables: int,
            raw_clauses: Sequence[Sequence[tuple[int, int]]],
        ) -> "ConstraintFormula":
            n = int(n_variables)
            norm_clauses: list[tuple[tuple[int, int], ...]] = []
            inc: list[list[int]] = [[] for _ in range(n)]
            pos = [0] * n
            neg = [0] * n
            for cl in raw_clauses:
                seen: dict[int, int] = {}
                taut = False
                for v, s in cl:
                    vi = int(v)
                    si = 1 if int(s) > 0 else -1
                    prev = seen.get(vi)
                    if prev is None:
                        seen[vi] = si
                    elif prev != si:
                        taut = True
                        break
                if taut:
                    continue
                row = tuple(sorted(seen.items()))
                ci = len(norm_clauses)
                norm_clauses.append(row)
                for vi, si in row:
                    inc[vi].append(ci)
                    if si > 0:
                        pos[vi] += 1
                    else:
                        neg[vi] += 1
            payload = json.dumps(
                {"n": n, "clauses": [list(c) for c in norm_clauses]},
                separators=(",", ":"),
            ).encode("utf-8")
            digest = sha256(b"VL-CONSTRAINT-FORMULA\0" + payload).hexdigest()
            return cls(
                n_variables=n,
                clauses=tuple(norm_clauses),
                n_clauses=len(norm_clauses),
                clause_lengths=tuple(len(c) for c in norm_clauses),
                incidence=tuple(tuple(r) for r in inc),
                positive_occurrences=tuple(pos),
                negative_occurrences=tuple(neg),
                source_digest=digest,
            )

        @classmethod
        def from_arrays(
            cls,
            V: Any,
            C: Any,
            n_variables: int | None = None,
        ) -> "ConstraintFormula":
            v_rows = V.tolist() if hasattr(V, "tolist") else [list(r) for r in V]
            c_rows = C.tolist() if hasattr(C, "tolist") else [list(r) for r in C]
            if n_variables is None:
                n = max((max(r) + 1 for r in v_rows if r), default=0)
            else:
                n = int(n_variables)
            raw = [
                [(v, s) for v, s in zip(vr, cr) if int(s) != 0]
                for vr, cr in zip(v_rows, c_rows)
            ]
            return cls.from_clauses(n, raw)

        def connected_components(
            self,
        ) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
            vis_v = [False] * self.n_variables
            vis_c = [False] * self.n_clauses
            comps: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
            for start in range(self.n_variables):
                if vis_v[start] or not self.incidence[start]:
                    continue
                q_v: deque[int] = deque([start])
                vis_v[start] = True
                cv: list[int] = []
                cc: list[int] = []
                while q_v:
                    u = q_v.popleft()
                    cv.append(u)
                    for ci in self.incidence[u]:
                        if vis_c[ci]:
                            continue
                        vis_c[ci] = True
                        cc.append(ci)
                        for nxt, _ in self.clauses[ci]:
                            if not vis_v[nxt]:
                                vis_v[nxt] = True
                                q_v.append(nxt)
                comps.append((tuple(sorted(cv)), tuple(sorted(cc))))
            for ci in range(self.n_clauses):
                if not vis_c[ci]:
                    comps.append(((), (ci,)))
            return tuple(comps)


CONSTRAINT_MOTION_SCHEMA = "vl.constraint-motion.v1"
Clause = tuple[tuple[int, int], ...]


# ============================================================================
# Canonical Zero-Float Verification & Receipts
# ============================================================================


def count_unsatisfied(formula: ConstraintFormula, assignment: Sequence[int]) -> int:
    """Independent zero-float CNF verifier strictly requiring integer {-1, +1} assignments."""
    if len(assignment) != formula.n_variables:
        raise ValueError("assignment length mismatch")
    for val in assignment:
        if isinstance(val, bool) or int(val) not in (-1, 1):
            raise ValueError("assignment entries must be exact integers in {-1, +1}")
    return sum(
        not any(int(assignment[v]) * s > 0 for v, s in clause)
        for clause in formula.clauses
    )


def hash_f64_le(domain: bytes, values: Sequence[float]) -> str:
    """Cross-runtime canonical IEEE-754 little-endian float64 buffer digest."""
    if np is not None:
        arr = np.asarray(values, dtype="<f8")
        if not np.all(np.isfinite(arr)):
            raise ValueError("non-finite float in digest payload")
        raw = arr.tobytes()
    else:
        import struct

        for v in values:
            if not math.isfinite(v):
                raise ValueError("non-finite float in digest payload")
        raw = struct.pack(f"<{len(values)}d", *values)
    return sha256(domain + b"\x00" + raw).hexdigest()


@dataclass(frozen=True)
class AutomorphismCert:
    source_digest: str
    kind: str
    pair: tuple[int, int]
    component_size: int
    verified: int  # 1 = exact canonical clause equality verified


@dataclass(frozen=True)
class ConstraintMotionReceipt:
    """Zero-float, zero-bool canonical receipt (`vl.constraint-motion.v1`)."""

    schema: str
    receipt_version: int
    source_digest: str
    status: str  # "SAT" | "UNSAT" | "UNRESOLVED"
    decided_by_stage: str
    variables: int
    clauses: int
    unsatisfied: int
    verified_flips: int
    weight_events: int
    dpll_nodes: int
    f2_xors_extracted: int
    z_adders_lifted: int
    certified_automorphisms: int
    assignment_sha256: str
    certificate_sha256: str
    receipt_digest: str

    def payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "receipt_version": self.receipt_version,
            "source_digest": self.source_digest,
            "status": self.status,
            "decided_by_stage": self.decided_by_stage,
            "variables": self.variables,
            "clauses": self.clauses,
            "unsatisfied": self.unsatisfied,
            "verified_flips": self.verified_flips,
            "weight_events": self.weight_events,
            "dpll_nodes": self.dpll_nodes,
            "f2_xors_extracted": self.f2_xors_extracted,
            "z_adders_lifted": self.z_adders_lifted,
            "certified_automorphisms": self.certified_automorphisms,
            "assignment_sha256": self.assignment_sha256,
            "certificate_sha256": self.certificate_sha256,
        }

    def verify(
        self,
        formula: ConstraintFormula,
        assignment: Sequence[int] | None = None,
    ) -> bool:
        if self.schema != CONSTRAINT_MOTION_SCHEMA or self.receipt_version != 1:
            raise ValueError("invalid schema or receipt_version")
        if formula.source_digest != self.source_digest:
            raise ValueError("source_digest mismatch")
        p = self.payload()
        for k, v in p.items():
            if isinstance(v, (float, bool)):
                raise ValueError(
                    f"forbidden float/bool in canonical receipt field {k!r}"
                )
        expected = sha256(
            (CONSTRAINT_MOTION_SCHEMA + "\x00").encode("utf-8")
            + json.dumps(p, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if expected != self.receipt_digest:
            raise AssertionError("receipt_digest mismatch")
        if self.status == "SAT":
            if assignment is None:
                raise ValueError("SAT receipt verification requires assignment")
            actual = count_unsatisfied(formula, assignment)
            if actual != 0 or self.unsatisfied != 0:
                raise AssertionError(
                    f"SAT receipt failed independent CNF check: unsat={actual}"
                )
            a_hex = sha256(
                b"VL-CONSTRAINT-ASSIGNMENT\0"
                + json.dumps([int(v) for v in assignment], separators=(",", ":")).encode(
                    "utf-8"
                )
            ).hexdigest()
            if a_hex != self.assignment_sha256:
                raise AssertionError("assignment_sha256 mismatch")
        return True


def _build_receipt(
    *,
    formula: ConstraintFormula,
    status: str,
    stage: str,
    unsatisfied: int,
    assignment: Sequence[int] | None,
    certificate: Mapping[str, Any],
    verified_flips: int = 0,
    weight_events: int = 0,
    dpll_nodes: int = 0,
    f2_xors: int = 0,
    z_adders: int = 0,
    automorphisms: int = 0,
) -> ConstraintMotionReceipt:
    if assignment is not None:
        a_hex = sha256(
            b"VL-CONSTRAINT-ASSIGNMENT\0"
            + json.dumps([int(v) for v in assignment], separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
    else:
        a_hex = "0" * 64
    c_hex = sha256(
        b"VL-CONSTRAINT-CERT\0"
        + json.dumps(certificate, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    base = ConstraintMotionReceipt(
        schema=CONSTRAINT_MOTION_SCHEMA,
        receipt_version=1,
        source_digest=formula.source_digest,
        status=status,
        decided_by_stage=stage,
        variables=formula.n_variables,
        clauses=formula.n_clauses,
        unsatisfied=int(unsatisfied),
        verified_flips=int(verified_flips),
        weight_events=int(weight_events),
        dpll_nodes=int(dpll_nodes),
        f2_xors_extracted=int(f2_xors),
        z_adders_lifted=int(z_adders),
        certified_automorphisms=int(automorphisms),
        assignment_sha256=a_hex,
        certificate_sha256=c_hex,
        receipt_digest="",
    )
    digest = sha256(
        (CONSTRAINT_MOTION_SCHEMA + "\x00").encode("utf-8")
        + json.dumps(base.payload(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return ConstraintMotionReceipt(**{**base.payload(), "receipt_digest": digest})


# ============================================================================
# STAGE [0A] v2.1: Template-Free Backward Grobner Lifter
# (Unsigned + Inverted + Two's-Complement Signed/Booth + Modular P*Q mod 2^k
#  + Reconvergent-Sharing Full-Ideal Fallback)
# ============================================================================


def _pollard_brent(N: int, seed: int = 1) -> int:
    if N % 2 == 0:
        return 2
    rng = random.Random(seed)
    while True:
        c = rng.randrange(1, N)
        y = rng.randrange(1, N)
        m, g, r, q = 128, 1, 1, 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % N
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % N
                    q = (q * abs(x - y)) % N
                g = math.gcd(q, N)
                k += m
            r <<= 1
        if g == N:
            while True:
                ys = (ys * ys + c) % N
                g = math.gcd(abs(x - ys), N)
                if g > 1:
                    break
        if 1 < g < N:
            return g


def _is_prime_mr(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _factor_positive_int(N: int) -> list[int]:
    pf: list[int] = []

    def fac(n: int) -> None:
        if n <= 1:
            return
        if _is_prime_mr(n):
            pf.append(n)
            return
        d = _pollard_brent(n)
        fac(d)
        fac(n // d)

    fac(N)
    return pf


def _fits_bit_spec(
    val: int,
    bits: int,
    is_signed: bool,
    fixed: Mapping[int, int],
) -> bool:
    if is_signed:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lo, hi = 0, (1 << bits) - 1
    if not (lo <= val <= hi):
        return False
    return all(((val >> k) & 1) == v for k, v in fixed.items())


def _solve_lifted_ring(
    N: int,
    b_p: int,
    b_q: int,
    P_fixed: Mapping[int, int],
    Q_fixed: Mapping[int, int],
    *,
    p_signed: bool = False,
    q_signed: bool = False,
) -> tuple[int, int] | None:
    """Solve P * Q = N over Z with unsigned or two's-complement signed bounds & fixed bits."""
    if N == 0:
        if _fits_bit_spec(0, b_p, p_signed, P_fixed):
            q_val = sum((v << k) for k, v in Q_fixed.items() if k < b_q - (1 if q_signed else 0))
            if q_signed and Q_fixed.get(b_q - 1, 0) == 1:
                q_val -= 1 << (b_q - 1)
            if _fits_bit_spec(q_val, b_q, q_signed, Q_fixed):
                return (0, q_val)
        if _fits_bit_spec(0, b_q, q_signed, Q_fixed):
            p_val = sum((v << k) for k, v in P_fixed.items() if k < b_p - (1 if p_signed else 0))
            if p_signed and P_fixed.get(b_p - 1, 0) == 1:
                p_val -= 1 << (b_p - 1)
            if _fits_bit_spec(p_val, b_p, p_signed, P_fixed):
                return (p_val, 0)
        return None

    abs_N = abs(N)
    pf = _factor_positive_int(abs_N)
    divs = {1}
    for p in pf:
        divs |= {d * p for d in divs}

    sign_pairs = ((1, 1), (-1, -1)) if N > 0 else ((1, -1), (-1, 1))
    for d in sorted(divs):
        q_abs = abs_N // d
        for sp, sq in sign_pairs:
            P_cand = sp * d
            Q_cand = sq * q_abs
            if _fits_bit_spec(P_cand, b_p, p_signed, P_fixed) and _fits_bit_spec(
                Q_cand, b_q, q_signed, Q_fixed
            ):
                return (P_cand, Q_cand)
    return None


def _solve_lifted_modular_ring(
    R_mod: int,
    mod_bits: int,
    b_p: int,
    b_q: int,
    P_fixed: Mapping[int, int],
    Q_fixed: Mapping[int, int],
    *,
    max_nodes: int = 20000,
) -> tuple[int, int] | None:
    """Exact bit-by-bit Hensel lifting solver for P * Q == R_mod (mod 2^mod_bits)."""
    mask_full = (1 << mod_bits) - 1
    R_target = R_mod & mask_full
    nodes = [0]

    def dfs(bit: int, p_acc: int, q_acc: int) -> tuple[int, int] | None:
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return None
        if bit == mod_bits:
            if ((p_acc * q_acc) & mask_full) == R_target:
                return (p_acc, q_acc)
            return None
        p_opts = (
            (0,)
            if bit >= b_p
            else ((P_fixed[bit],) if bit in P_fixed else (1, 0))
        )
        q_opts = (
            (0,)
            if bit >= b_q
            else ((Q_fixed[bit],) if bit in Q_fixed else (1, 0))
        )
        step_mask = (1 << (bit + 1)) - 1
        r_slice = R_target & step_mask
        for pb in p_opts:
            np_acc = p_acc | (pb << bit)
            for qb in q_opts:
                nq_acc = q_acc | (qb << bit)
                if ((np_acc * nq_acc) & step_mask) == r_slice:
                    res = dfs(bit + 1, np_acc, nq_acc)
                    if res is not None:
                        return res
        return None

    return dfs(0, 0, 0)


def mobius_poly_from_truth_table(
    inputs: tuple[int, ...],
    tt_bits: list[int],
) -> dict[int, int]:
    """Exact integer Mobius transform over Z[u]/(u^2 - u) -> dict[monomial_bitmask, coeff]."""
    d = len(inputs)
    c = list(tt_bits)
    for i in range(d):
        bit = 1 << i
        for m in range(1 << d):
            if m & bit:
                c[m] -= c[m ^ bit]
    poly: dict[int, int] = {}
    for m, coeff in enumerate(c):
        if coeff == 0:
            continue
        gm = 0
        for i in range(d):
            if (m >> i) & 1:
                gm |= 1 << inputs[i]
        poly[gm] = coeff
    return poly


def extract_all_semantic_gates(
    clauses: Sequence[Clause],
    n_vars: int,
) -> dict[str, Any] | None:
    """Template-free extractor for all d<=3 Boolean gates + topological DAG orientation."""
    cls_set = {tuple(sorted(c)) for c in clauses}
    units: dict[int, int] = {}
    by_support: dict[tuple[int, ...], list[Clause]] = defaultdict(list)
    var_to_clauses: dict[int, list[Clause]] = defaultdict(list)
    for c in cls_set:
        k = len(c)
        if k == 1:
            v, s = c[0]
            units[v] = 1 if s > 0 else 0
        elif 2 <= k <= 4:
            vkey = tuple(v for v, _ in c)
            by_support[vkey].append(c)
            for v in vkey:
                var_to_clauses[v].append(c)

    def check_functional_def(z: int, U: tuple[int, ...]) -> list[int] | None:
        d = len(U)
        S_set = set(U) | {z}
        rel = [c for c in var_to_clauses[z] if all(v in S_set for v, _ in c)]
        if len(rel) < 2:
            return None
        tt = [0] * (1 << d)
        pos_u = {u: i for i, u in enumerate(U)}
        for mask in range(1 << d):
            allow0 = allow1 = True
            for c in rel:
                other_sat = False
                z_sign = 0
                for v, s in c:
                    if v == z:
                        z_sign = s
                    else:
                        bit = (mask >> pos_u[v]) & 1
                        if (bit == 1 and s == 1) or (bit == 0 and s == -1):
                            other_sat = True
                            break
                if not other_sat:
                    if z_sign == 1:
                        allow0 = False
                    else:
                        allow1 = False
                    if not allow0 and not allow1:
                        return None
            if allow0 == allow1:
                return None
            tt[mask] = 1 if allow1 else 0
        for i in range(d):
            bit = 1 << i
            if all(tt[m] == tt[m ^ bit] for m in range(1 << d)):
                return None
        return tt

    tested = {S for S in by_support if len(S) in (2, 3, 4)}
    for z in range(n_vars):
        nc: dict[int, int] = defaultdict(int)
        for c in var_to_clauses[z]:
            if len(c) == 3:
                for v, _ in c:
                    if v != z:
                        nc[v] += 1
        strong = sorted(v for v, cnt in nc.items() if cnt >= 2)
        if len(strong) == 3:
            tested.add(tuple(sorted(strong + [z])))
        elif 3 < len(strong) <= 8:
            for i in range(len(strong)):
                for j in range(i + 1, len(strong)):
                    for k in range(j + 1, len(strong)):
                        tested.add(tuple(sorted((strong[i], strong[j], strong[k], z))))

    asym_gates: dict[int, tuple[tuple[int, ...], list[int]]] = {}
    sym_groups: list[tuple[tuple[int, ...], dict[int, tuple[tuple[int, ...], list[int]]]]] = []
    for S in sorted(tested, key=len):
        defs: dict[int, tuple[tuple[int, ...], list[int]]] = {}
        for z in S:
            U = tuple(v for v in S if v != z)
            tt = check_functional_def(z, U)
            if tt is not None:
                defs[z] = (U, tt)
        if len(defs) == 1:
            z = next(iter(defs))
            if z not in asym_gates or len(defs[z][0]) < len(asym_gates[z][0]):
                asym_gates[z] = defs[z]
        elif len(defs) > 1:
            sym_groups.append((S, defs))

    oriented = dict(asym_gates)
    asym_in: dict[int, int] = defaultdict(int)
    for z, (U, _) in asym_gates.items():
        for u in U:
            asym_in[u] += 1
    sym_vars = {v for S, _ in sym_groups for v in S}
    ready = {
        v
        for v in range(n_vars)
        if v not in asym_gates and (v not in sym_vars or asym_in[v] >= 3)
    }

    rem_sym, ch = list(sym_groups), True
    while ch:
        ch = False
        for z, (U, _) in oriented.items():
            if z not in ready and all(u in ready for u in U):
                ready.add(z)
                ch = True
        nxt = []
        for S, defs in rem_sym:
            nr = [v for v in S if v not in ready and v not in oriented]
            if len(nr) == 1 and nr[0] in defs:
                z = nr[0]
                oriented[z] = defs[z]
                ready.add(z)
                ch = True
            else:
                nxt.append((S, defs))
        rem_sym = nxt
    for S, defs in rem_sym:
        uo = [v for v in S if v not in oriented]
        if len(uo) == 1 and uo[0] in defs:
            oriented[uo[0]] = defs[uo[0]]

    ind = {z: 0 for z in oriented}
    chld: dict[int, list[int]] = defaultdict(list)
    for z, (U, _) in oriented.items():
        for u in U:
            if u in oriented:
                ind[z] += 1
                chld[u].append(z)
    topo: list[int] = []
    q = deque(sorted(z for z, d in ind.items() if d == 0))
    while q:
        u = q.popleft()
        topo.append(u)
        for c in chld[u]:
            ind[c] -= 1
            if ind[c] == 0:
                q.append(c)
    if len(topo) != len(oriented):
        return None
    gpolys = {z: mobius_poly_from_truth_table(U, tt) for z, (U, tt) in oriented.items()}
    return {
        "units": units,
        "oriented": oriented,
        "topo": topo,
        "gate_polys": gpolys,
        "children": chld,
    }


def _rewrite_gates_indexed(
    p_init: dict[int, int],
    gates_to_rewrite: Any,
    topo_pos: Mapping[int, int],
    gpolys: Mapping[int, dict[int, int]],
    *,
    mod_mask: int | None = None,
    max_terms: int = 6000,
) -> dict[int, int] | None:
    """In-place exact Z[x]/(x^2-x) backward Grobner rewrite touching only incident monomials."""
    p = dict(p_init)
    target_set = set(gates_to_rewrite)
    target_mask = 0
    for z in target_set:
        target_mask |= 1 << z
    var_to_mons: dict[int, list[int]] = defaultdict(list)
    for m in p:
        tm = m & target_mask
        while tm:
            lb = tm & -tm
            var_to_mons[lb.bit_length() - 1].append(m)
            tm ^= lb

    for z in sorted(target_set, key=lambda v: topo_pos[v], reverse=True):
        mons = var_to_mons.pop(z, None)
        if not mons:
            continue
        zb, vpoly, seen = 1 << z, gpolys[z], set()
        for m in mons:
            if m in seen:
                continue
            seen.add(m)
            coeff = p.pop(m, 0)
            if coeff == 0:
                continue
            base = m ^ zb
            for vm, vc in vpoly.items():
                nm = base | vm
                old = p.get(nm, 0)
                nv = old + coeff * vc
                if mod_mask is not None:
                    nv &= mod_mask
                if nv == 0:
                    p.pop(nm, None)
                else:
                    p[nm] = nv
                    if old == 0:
                        tm = nm & target_mask
                        while tm:
                            lb = tm & -tm
                            vz = lb.bit_length() - 1
                            if vz != z:
                                var_to_mons[vz].append(nm)
                            tm ^= lb
        if len(p) > max_terms:
            return None
    return p


def _expected_offset_for_factor(
    vars_list: Sequence[int],
    pows: Mapping[int, int],
    signs: Mapping[int, int],
    is_signed: bool,
) -> int:
    max_e = max(pows[v] for v in vars_list)
    total = 0
    for v in vars_list:
        e = pows[v]
        if is_signed and e == max_e:
            if signs[v] > 0:
                total -= 1 << e
        else:
            if signs[v] < 0:
                total += 1 << e
    return total


def _build_factor_map(
    vars_list: Sequence[int],
    pows: Mapping[int, int],
    signs: Mapping[int, int],
    is_signed: bool,
    units: Mapping[int, int],
) -> tuple[dict[int, tuple[int, int]], dict[int, int]]:
    """Map bit position -> (var_id, polarity_sign) where polarity_sign=+1 means uninverted wire."""
    max_e = max(pows[v] for v in vars_list)
    vmap: dict[int, tuple[int, int]] = {}
    fixed: dict[int, int] = {}
    for v in vars_list:
        e = pows[v]
        if is_signed and e == max_e:
            # In two's complement, uninverted MSB has negative weight (-2^e -> signs[v] < 0)
            wire_pol = 1 if signs[v] < 0 else -1
        else:
            wire_pol = 1 if signs[v] > 0 else -1
        vmap[e] = (v, wire_pol)
        if v in units:
            fixed[e] = units[v] if wire_pol > 0 else (1 - units[v])
    return vmap, fixed


def _factor_signed_bilinear(
    poly: dict[int, int],
    N_acc: int,
    prim_mask: int,
    units: Mapping[int, int],
    oriented: Mapping[int, Any],
    ext: dict[str, Any],
) -> dict[str, Any] | None:
    """Exact rank-1 bilinear factoring for unsigned, inverted, and two's-complement signed/Booth."""
    N_target = N_acc - poly.get(0, 0)
    quad_terms: dict[tuple[int, int], int] = {}
    lin_terms: dict[int, int] = {}
    for m, c in poly.items():
        if m == 0:
            continue
        if (m & prim_mask) != m or m.bit_count() > 2:
            return None
        if m.bit_count() == 1:
            lin_terms[m.bit_length() - 1] = c
        else:
            lb = m & -m
            quad_terms[(lb.bit_length() - 1, (m ^ lb).bit_length() - 1)] = c
    if not quad_terms:
        return None

    q_adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (u, v), c in quad_terms.items():
        q_adj[u].append((v, c))
        q_adj[v].append((u, c))
    color = {next(iter(q_adj)): 0}
    bfs = list(color)
    while bfs:
        u = bfs.pop()
        for v, _ in q_adj[u]:
            if v in color:
                if color[v] == color[u]:
                    return None
            else:
                color[v] = 1 - color[u]
                bfs.append(v)

    P_vars = sorted(v for v, c in color.items() if c == 0)
    Q_vars = sorted(v for v, c in color.items() if c == 1)
    if len(quad_terms) != len(P_vars) * len(Q_vars):
        return None

    p_pow: dict[int, int] = {}
    q_pow: dict[int, int] = {}
    for p in P_vars:
        mv = min(abs(c) for _, c in q_adj[p])
        if mv == 0 or (mv & (mv - 1)) != 0:
            return None
        p_pow[p] = mv.bit_length() - 1
    for q in Q_vars:
        mv = min(abs(c) for _, c in q_adj[q])
        if mv == 0 or (mv & (mv - 1)) != 0:
            return None
        q_pow[q] = mv.bit_length() - 1

    p0, q0 = P_vars[0], Q_vars[0]
    s_p = {p0: 1}
    s_q = {q: (1 if c > 0 else -1) for q, c in q_adj[p0]}
    for p, c in q_adj[q0]:
        s_p[p] = (1 if c > 0 else -1) * s_q[q0]
    for (u, v), c in quad_terms.items():
        pv, qv = (u, v) if color[u] == 0 else (v, u)
        if c != (s_p[pv] * (1 << p_pow[pv])) * (s_q[qv] * (1 << q_pow[qv])):
            return None

    Cq_s: set[int] = set()
    Cp_s: set[int] = set()
    for p in P_vars:
        ap = s_p[p] * (1 << p_pow[p])
        lp = lin_terms.get(p, 0)
        if lp % ap != 0:
            return None
        Cq_s.add(lp // ap)
    for q in Q_vars:
        bq = s_q[q] * (1 << q_pow[q])
        lq = lin_terms.get(q, 0)
        if lq % bq != 0:
            return None
        Cp_s.add(lq // bq)
    if len(Cq_s) != 1 or len(Cp_s) != 1:
        return None
    C_p, C_q = next(iter(Cp_s)), next(iter(Cq_s))
    N_exact = N_target + C_p * C_q

    # Try unsigned first, then two's-complement signed/Booth combinations
    sign_orientations = (
        (s_p, s_q, C_p, C_q),
        ({p: -v for p, v in s_p.items()}, {q: -v for q, v in s_q.items()}, -C_p, -C_q),
    )
    signed_modes = (
        (False, False, "unsigned"),
        (True, True, "signed_twos_complement"),
        (True, False, "signed_mixed_p"),
        (False, True, "signed_mixed_q"),
    )
    for p_sig, q_sig, mode_name in signed_modes:
        for sp_try, sq_try, cp_try, cq_try in sign_orientations:
            exp_p = _expected_offset_for_factor(P_vars, p_pow, sp_try, p_sig)
            exp_q = _expected_offset_for_factor(Q_vars, q_pow, sq_try, q_sig)
            if cp_try == exp_p and cq_try == exp_q:
                P_map, P_fixed = _build_factor_map(P_vars, p_pow, sp_try, p_sig, units)
                Q_map, Q_fixed = _build_factor_map(Q_vars, q_pow, sq_try, q_sig, units)
                return {
                    "kind": mode_name,
                    "N": N_exact if (p_sig or q_sig) else abs(N_exact),
                    "b_p": max(p_pow.values()) + 1,
                    "b_q": max(q_pow.values()) + 1,
                    "p_signed": p_sig,
                    "q_signed": q_sig,
                    "P_map": P_map,
                    "Q_map": Q_map,
                    "P_fixed": P_fixed,
                    "Q_fixed": Q_fixed,
                    "gates_lifted": len(oriented),
                    "ext": ext,
                }
    return None


def _factor_modular_bilinear(
    poly: dict[int, int],
    R_acc: int,
    mod_bits: int,
    prim_mask: int,
    units: Mapping[int, int],
    oriented: Mapping[int, Any],
    ext: dict[str, Any],
) -> dict[str, Any] | None:
    """Factor truncated modular multiplier P * Q == R (mod 2^mod_bits) from triangular bilinear form."""
    if mod_bits < 3:
        return None
    mod_val = 1 << mod_bits
    mod_mask = mod_val - 1
    R_target = (R_acc - poly.get(0, 0)) & mod_mask

    quad_terms: dict[tuple[int, int], int] = {}
    lin_terms: dict[int, int] = {}
    for m, c in poly.items():
        if m == 0:
            continue
        cm = c & mod_mask
        if cm == 0:
            continue
        if (m & prim_mask) != m or m.bit_count() > 2:
            return None
        if m.bit_count() == 1:
            lin_terms[m.bit_length() - 1] = cm
        else:
            lb = m & -m
            quad_terms[(lb.bit_length() - 1, (m ^ lb).bit_length() - 1)] = cm
    if not quad_terms:
        return None

    # Bipartite split on quadratic adjacency graph
    q_adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (u, v), c in quad_terms.items():
        q_adj[u].append((v, c))
        q_adj[v].append((u, c))
    color = {next(iter(q_adj)): 0}
    bfs = list(color)
    while bfs:
        u = bfs.pop()
        for v, _ in q_adj[u]:
            if v in color:
                if color[v] == color[u]:
                    return None
            else:
                color[v] = 1 - color[u]
                bfs.append(v)

    P_vars = sorted(v for v, c in color.items() if c == 0)
    Q_vars = sorted(v for v, c in color.items() if c == 1)

    # Infer bit positions from minimum 2-adic valuation of incident coefficients
    def v2(x: int) -> int:
        return (x & -x).bit_length() - 1

    p_pow: dict[int, int] = {}
    q_pow: dict[int, int] = {}
    for p in P_vars:
        p_pow[p] = min(v2(c) for _, c in q_adj[p])
    for q in Q_vars:
        q_pow[q] = min(v2(c) for _, c in q_adj[q])

    # Every pair (p, q) with p_pow[p] + q_pow[q] < mod_bits must appear with coeff == +/- 2^(e+f) mod 2^k
    # Check uninverted / inverted polarities directly via sign propagation from LSBs
    if 0 not in p_pow.values() or 0 not in q_pow.values():
        return None
    p0 = next(p for p in P_vars if p_pow[p] == 0)
    q0 = next(q for q in Q_vars if q_pow[q] == 0)

    def sign_from_mod(c: int, shift: int) -> int | None:
        pw = 1 << shift
        if c == pw:
            return 1
        if c == ((mod_val - pw) & mod_mask):
            return -1
        return None

    # For bit shift == mod_bits - 1, +2^(k-1) == -2^(k-1) (mod 2^k), so check both signs if needed
    s_p: dict[int, int] = {p0: 1}
    s_q: dict[int, int] = {}
    for q in Q_vars:
        if q_pow[q] < mod_bits:
            c = quad_terms.get((min(p0, q), max(p0, q)), 0)
            sg = sign_from_mod(c, q_pow[q])
            if sg is None:
                return None
            s_q[q] = sg
    for p in P_vars:
        if p == p0:
            continue
        if p_pow[p] < mod_bits:
            c = quad_terms.get((min(p, q0), max(p, q0)), 0)
            sg = sign_from_mod(c, p_pow[p])
            if sg is None:
                return None
            s_p[p] = sg * s_q[q0]

    # Verify all quadratic terms match (mod 2^mod_bits)
    expected_quads = 0
    for p in P_vars:
        for q in Q_vars:
            sh = p_pow[p] + q_pow[q]
            if sh < mod_bits:
                expected_quads += 1
                exp_c = (s_p[p] * s_q[q] * (1 << sh)) & mod_mask
                got_c = quad_terms.get((min(p, q), max(p, q)), 0)
                if got_c != exp_c:
                    return None
    if len(quad_terms) != expected_quads:
        return None

    # Check linear terms and recover constant offsets C_p, C_q mod 2^mod_bits.
    # For MSB variables (bit position == mod_bits - 1), +2^(k-1) == -2^(k-1) (mod 2^k),
    # so quadratic coefficients alone cannot distinguish their polarity; enumerate both signs.
    msb_p = [p for p in P_vars if p_pow[p] == mod_bits - 1]
    msb_q = [q for q in Q_vars if q_pow[q] == mod_bits - 1]
    for orient in (1, -1):
        for p_flips in product((1, -1), repeat=len(msb_p)):
            for q_flips in product((1, -1), repeat=len(msb_q)):
                sp_try = {p: orient * v for p, v in s_p.items()}
                sq_try = {q: orient * v for q, v in s_q.items()}
                for p_m, fl in zip(msb_p, p_flips):
                    sp_try[p_m] *= fl
                for q_m, fl in zip(msb_q, q_flips):
                    sq_try[q_m] *= fl
                C_p = sum((1 << p_pow[p]) for p in P_vars if sp_try[p] < 0) & mod_mask
                C_q = sum((1 << q_pow[q]) for q in Q_vars if sq_try[q] < 0) & mod_mask
                ok = True
                for p in P_vars:
                    exp_lp = (sp_try[p] * (1 << p_pow[p]) * C_q) & mod_mask
                    if lin_terms.get(p, 0) != exp_lp:
                        ok = False
                        break
                if ok:
                    for q in Q_vars:
                        exp_lq = (sq_try[q] * (1 << q_pow[q]) * C_p) & mod_mask
                        if lin_terms.get(q, 0) != exp_lq:
                            ok = False
                            break
                if ok:
                    R_exact = (R_target + C_p * C_q) & mod_mask
                    P_map, P_fixed = _build_factor_map(P_vars, p_pow, sp_try, False, units)
                    Q_map, Q_fixed = _build_factor_map(Q_vars, q_pow, sq_try, False, units)
                    return {
                        "kind": "modular_pow2",
                        "R_mod": R_exact,
                        "mod_bits": mod_bits,
                        "b_p": max(p_pow.values()) + 1,
                        "b_q": max(q_pow.values()) + 1,
                        "p_signed": False,
                        "q_signed": False,
                        "P_map": P_map,
                        "Q_map": Q_map,
                        "P_fixed": P_fixed,
                        "Q_fixed": Q_fixed,
                        "gates_lifted": len(oriented),
                        "ext": ext,
                    }
    return None


def backward_grobner_lift_v2(
    clauses: Sequence[Clause],
    n_vars: int,
) -> dict[str, Any] | None:
    """Stage [0A] v2.1: Top-down (MSB->LSB) backward Grobner lifter + modular & reconvergent fallback."""
    ext = extract_all_semantic_gates(clauses, n_vars)
    if ext is None:
        return None
    units = ext["units"]
    oriented = ext["oriented"]
    topo = ext["topo"]
    gpolys = ext["gate_polys"]
    chld = ext["children"]
    topo_pos = {v: i for i, v in enumerate(topo)}
    sinks = [z for z in topo if z in units and len(chld[z]) == 0]
    if len(sinks) < 4:
        return None
    primary_vars = {u for _, (U, _) in oriented.items() for u in U if u not in oriented}
    if len(primary_vars) < 4:
        return None
    prim_mask = 0
    for pv in primary_vars:
        prim_mask |= 1 << pv

    sink_cone: dict[int, set[int]] = {}
    for s in sinks:
        cone: set[int] = set()
        stk = [s]
        while stk:
            u = stk.pop()
            if u in cone or u not in oriented:
                continue
            cone.add(u)
            for inp in oriented[u][0]:
                if inp in oriented:
                    stk.append(inp)
        sink_cone[s] = cone

    live_gates: set[int] = set().union(*sink_cone.values())

    by_sz: dict[int, list[int]] = defaultdict(list)
    for s in sinks:
        by_sz[len(sink_cone[s])].append(s)
    strata_topdown = [
        sorted(by_sz[sz], key=lambda v: topo_pos[v])
        for sz in sorted(by_sz, reverse=True)
    ]

    def poly_add(p1: dict[int, int], p2: dict[int, int], scale: int = 1) -> dict[int, int]:
        out = dict(p1)
        for m, c in p2.items():
            nv = out.get(m, 0) + scale * c
            if nv == 0:
                out.pop(m, None)
            else:
                out[m] = nv
        return out

    def try_topdown(
        init_pol_sign: int,
        *,
        mod_mask: int | None = None,
        second_pol_sign: int | None = None,
    ) -> dict[str, Any] | None:
        if any(len(st) > 3 for st in strata_topdown):
            return None
        poly: dict[int, int] = {}
        N_acc = 0
        k_top = len(sinks) - 1
        sec_bit = len(sinks) - 2
        rewritten: set[int] = set()
        rem_sinks = set(sinks)
        term_cap = 20000 if mod_mask is not None else 6000

        for st_idx, st in enumerate(strata_topdown[:-1]):
            r = len(st)
            slots = [k_top - i for i in range(r)]
            rem_after = rem_sinks - set(st)
            ready_set: set[int] = set()
            q_rev = deque(st)
            cand = set(st)
            while q_rev:
                u = q_rev.popleft()
                ready_set.add(u)
                for inp in oriented[u][0]:
                    if (
                        inp in oriented
                        and inp not in rewritten
                        and inp not in rem_after
                        and inp not in cand
                    ):
                        if all(
                            (c not in live_gates or c in rewritten or c in ready_set)
                            for c in chld[inp]
                        ):
                            cand.add(inp)
                            q_rev.append(inp)
            sec_idx = slots.index(sec_bit) if (second_pol_sign is not None and sec_bit in slots) else -1
            best = None
            for perm in permutations(st):
                for pols in product((1, -1), repeat=r):
                    if st_idx == 0 and pols[0] != init_pol_sign:
                        continue
                    if sec_idx >= 0 and pols[sec_idx] != second_pol_sign:
                        continue
                    p_try, n_try = dict(poly), N_acc
                    for sv, bk, pl in zip(perm, slots, pols):
                        pw = 1 << bk
                        if pl == 1:
                            p_try = poly_add(p_try, {1 << sv: 1}, scale=pw)
                            n_try += pw * units[sv]
                        else:
                            p_try = poly_add(p_try, {0: 1, 1 << sv: -1}, scale=pw)
                            n_try += pw * (1 - units[sv])
                    p_red = _rewrite_gates_indexed(
                        p_try, ready_set, topo_pos, gpolys, mod_mask=mod_mask, max_terms=term_cap
                    )
                    if p_red is None:
                        continue
                    deg3 = sum(1 for m in p_red if m.bit_count() >= 3)
                    int_q = sum(
                        1
                        for m in p_red
                        if m.bit_count() == 2 and (m & prim_mask) != m
                    )
                    sc = (deg3, int_q, len(p_red))
                    if best is None or sc < best[0]:
                        best = (sc, p_red, n_try)
            if best is None:
                return None
            _, poly, N_acc = best
            rewritten.update(ready_set)
            rem_sinks = rem_after
            k_top -= r

        # Final isolated LSB stratum: check all polarities against exact Z or modular factoring
        last_st = strata_topdown[-1]
        slots = [k_top - i for i in range(len(last_st))]
        rem_g = [z for z in topo if z not in rewritten]
        for perm in permutations(last_st):
            for pols in product((1, -1), repeat=len(last_st)):
                p_try, n_try = dict(poly), N_acc
                for sv, bk, pl in zip(perm, slots, pols):
                    pw = 1 << bk
                    if pl == 1:
                        p_try = poly_add(p_try, {1 << sv: 1}, scale=pw)
                        n_try += pw * units[sv]
                    else:
                        p_try = poly_add(p_try, {0: 1, 1 << sv: -1}, scale=pw)
                        n_try += pw * (1 - units[sv])
                p_fin = _rewrite_gates_indexed(
                    p_try, rem_g, topo_pos, gpolys, mod_mask=mod_mask, max_terms=term_cap
                )
                if p_fin is None:
                    continue
                if mod_mask is None:
                    res = _factor_signed_bilinear(
                        p_fin, n_try, prim_mask, units, oriented, ext
                    )
                    if res is not None:
                        return res
                mod_bits = len(sinks)
                res_mod = _factor_modular_bilinear(
                    p_fin, n_try, mod_bits, prim_mask, units, oriented, ext
                )
                if res_mod is not None:
                    return res_mod
        return None

    for root_pol in (1, -1):
        res = try_topdown(root_pol)
        if res is not None:
            return res

    # Top-down modular pass: mod 2^k makes MSB sign free (+2^(k-1) == -2^(k-1)) and makes
    # MSB-1 carry cancellation sign-symmetric, so branch on second_pol_sign in (1, -1).
    mod_mask_td = (1 << len(sinks)) - 1
    for sec_pol in (1, -1):
        res_m = try_topdown(1, mod_mask=mod_mask_td, second_pol_sign=sec_pol)
        if res_m is not None:
            return res_m

    # Full-ideal fallback for cross-column reconvergent sharing & modular circuits
    sinks_by_cone = [s for st in reversed(strata_topdown) for s in st]
    mod_bits = len(sinks_by_cone)
    mod_mask = (1 << mod_bits) - 1
    p_init_pos: dict[int, int] = {}
    n_pos = 0
    for bit_i, sv in enumerate(sinks_by_cone):
        pw = 1 << bit_i
        p_init_pos[1 << sv] = pw
        n_pos += pw * units[sv]

    p_full = _rewrite_gates_indexed(p_init_pos, topo, topo_pos, gpolys, max_terms=6000)
    if p_full is not None:
        res_exact = _factor_signed_bilinear(
            p_full, n_pos, prim_mask, units, oriented, ext
        )
        if res_exact is not None:
            return res_exact
        res_mod = _factor_modular_bilinear(
            p_full, n_pos, mod_bits, prim_mask, units, oriented, ext
        )
        if res_mod is not None:
            return res_mod

    p_full_mod = _rewrite_gates_indexed(
        p_init_pos, topo, topo_pos, gpolys, mod_mask=mod_mask, max_terms=6000
    )
    if p_full_mod is not None:
        res_mod2 = _factor_modular_bilinear(
            p_full_mod, n_pos, mod_bits, prim_mask, units, oriented, ext
        )
        if res_mod2 is not None:
            return res_mod2

    return None


def reconstruct_from_grobner_lift(
    lift: Mapping[str, Any],
    P_int: int,
    Q_int: int,
    n_vars: int,
) -> list[int]:
    """Exact topological forward evaluation through recovered semantic truth tables."""
    bits: dict[int, int] = {}
    for bp, (v, sp) in lift["P_map"].items():
        b = (P_int >> bp) & 1
        bits[v] = b if sp > 0 else (1 - b)
    for bq, (v, sq) in lift["Q_map"].items():
        b = (Q_int >> bq) & 1
        bits[v] = b if sq > 0 else (1 - b)
    ext = lift["ext"]
    for z in ext["topo"]:
        U, tt = ext["oriented"][z]
        mask = 0
        for i, u in enumerate(U):
            if bits.get(u, 0):
                mask |= 1 << i
        bits[z] = tt[mask]
    return [1 if bits.get(v, 0) == 1 else -1 for v in range(n_vars)]


# ============================================================================
# STAGE [0B]: Exact Z-Cutting-Plane / Clique Refuter (Zero Symmetry Required)
# ============================================================================


def pb_cutting_plane_refute_raw_cnf(
    clauses: Sequence[Clause],
) -> tuple[str, dict[str, Any]]:
    """Refutes counting contradictions via exact Z-Farkas sum of >=1 clauses minus <=1 mutex cliques."""
    ge_rows: list[frozenset[int]] = []
    neg_adj: dict[int, set[int]] = defaultdict(set)
    for cl in clauses:
        if all(s == 1 for _, s in cl):
            ge_rows.append(frozenset(v for v, _ in cl))
        elif len(cl) == 2 and cl[0][1] == -1 and cl[1][1] == -1:
            u, v = cl[0][0], cl[1][0]
            neg_adj[u].add(v)
            neg_adj[v].add(u)

    if not ge_rows or not neg_adj:
        return "NOT_REFUTED", {}

    used: set[int] = set()
    le_cliques: list[frozenset[int]] = []
    for u in sorted(neg_adj, key=lambda x: len(neg_adj[x]), reverse=True):
        if u in used:
            continue
        clique = [u]
        for v in sorted(neg_adj[u] - used):
            if all(v in neg_adj[w] for w in clique):
                clique.append(v)
        if len(clique) >= 2:
            le_cliques.append(frozenset(clique))
            used.update(clique)

    net: dict[int, int] = defaultdict(int)
    for r in ge_rows:
        for v in r:
            net[v] += 1
    for c in le_cliques:
        for v in c:
            net[v] -= 1
    rhs = len(ge_rows) - len(le_cliques)
    if rhs >= 1 and all(val <= 0 for val in net.values()):
        return "UNSAT_PB_CUTTING_PLANE", {
            "kind": "z_farkas_clique",
            "ge_rows": len(ge_rows),
            "le_cliques": len(le_cliques),
            "rhs": rhs,
            "proved": f"0 >= {rhs}",
        }
    return "NOT_REFUTED", {}


# ============================================================================
# STAGE [1]: Exact F2 Parity Extractor + Bitmask RREF + LIFO Undo Stack
# ============================================================================


def extract_f2_xors_from_cnf(
    clauses: Sequence[Clause],
) -> tuple[list[tuple[tuple[int, ...], int, tuple[int, ...]]], list[Clause], bool]:
    by_vars: dict[tuple[int, ...], list[tuple[tuple[int, ...], int]]] = {}
    for ci, cl in enumerate(clauses):
        if not cl:
            return [], [], True
        norm = tuple(sorted(cl))
        if len(norm) <= 4:
            vkey = tuple(v for v, _ in norm)
            fbits = tuple(1 if s == -1 else 0 for _, s in norm)
            by_vars.setdefault(vkey, []).append((fbits, ci))

    xors: list[tuple[tuple[int, ...], int, tuple[int, ...]]] = []
    consumed: set[int] = set()
    for vkey, entries in by_vars.items():
        need = 1 << (len(vkey) - 1)
        par: dict[int, dict[tuple[int, ...], int]] = {0: {}, 1: {}}
        for fb, ci in entries:
            par[sum(fb) & 1].setdefault(fb, ci)
        for p_bad in (0, 1):
            if len(par[p_bad]) == need:
                c_idxs = tuple(par[p_bad].values())
                xors.append((vkey, 1 - p_bad, c_idxs))
                consumed.update(c_idxs)
    return xors, [cl for ci, cl in enumerate(clauses) if ci not in consumed], False


def gf2_rref_with_certificate(
    xors: Sequence[tuple[tuple[int, ...], int, tuple[int, ...]]],
) -> tuple[str, dict[int, tuple[int, int]], tuple[int, ...]]:
    m = len(xors)
    if m == 0:
        return "SAT_LINEAR", {}, ()
    piv_rows: list[list[int]] = []
    for idx, (vkey, rhs, _) in enumerate(xors):
        vm = 0
        for v in vkey:
            vm ^= 1 << v
        rb, prov = rhs & 1, 1 << idx
        for pv, pvm, prhs, pprov in piv_rows:
            if (vm >> pv) & 1:
                vm ^= pvm
                rb ^= prhs
                prov ^= pprov
        if vm == 0:
            if rb == 1:
                cert = tuple(i for i in range(m) if (prov >> i) & 1)
                chk_v = chk_r = 0
                for ci in cert:
                    for v in xors[ci][0]:
                        chk_v ^= 1 << v
                    chk_r ^= xors[ci][1]
                if chk_v != 0 or chk_r != 1:
                    raise AssertionError("F2 UNSAT certificate self-check failed")
                return "UNSAT_F2_CERTIFIED", {}, cert
            continue
        pv = vm.bit_length() - 1
        for pr in piv_rows:
            if (pr[1] >> pv) & 1:
                pr[1] ^= vm
                pr[2] ^= rb
                pr[3] ^= prov
        piv_rows.append([pv, vm, rb, prov])
    return (
        "SAT_LINEAR",
        {pv: (vm ^ (1 << pv), rb) for pv, vm, rb, _ in piv_rows},
        (),
    )


# ============================================================================
# STAGE [2]: 2-SAT Tarjan SCC + Certified Automorphisms
# ============================================================================


def tarjan_2sat_scc(
    clauses: Sequence[Clause],
) -> tuple[str, dict[int, tuple[int, int]]]:
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    active: set[int] = set()
    for cl in clauses:
        if len(cl) == 2:
            (v1, s1), (v2, s2) = cl
            active.add(v1)
            active.add(v2)
            adj.setdefault((v1, -s1), []).append((v2, s2))
            adj.setdefault((v2, -s2), []).append((v1, s1))
    if not adj:
        return "OK", {}

    nodes = set(adj.keys())
    for dests in adj.values():
        nodes.update(dests)

    idx_c = 0
    indices: dict[tuple[int, int], int] = {}
    low: dict[tuple[int, int], int] = {}
    stack: list[tuple[int, int]] = []
    on_stack: set[tuple[int, int]] = set()
    sccs: list[list[tuple[int, int]]] = []

    for start in sorted(nodes):
        if start in indices:
            continue
        call = [(start, iter(adj.get(start, ())))]
        indices[start] = low[start] = idx_c
        idx_c += 1
        stack.append(start)
        on_stack.add(start)
        while call:
            u, it = call[-1]
            try:
                w = next(it)
                if w not in indices:
                    indices[w] = low[w] = idx_c
                    idx_c += 1
                    stack.append(w)
                    on_stack.add(w)
                    call.append((w, iter(adj.get(w, ()))))
                elif w in on_stack and indices[w] < low[u]:
                    low[u] = indices[w]
            except StopIteration:
                call.pop()
                if call:
                    par = call[-1][0]
                    if low[u] < low[par]:
                        low[par] = low[u]
                if low[u] == indices[u]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == u:
                            break
                    sccs.append(comp)

    cid_map = {lit: cid for cid, comp in enumerate(sccs) for lit in comp}
    for v in active:
        cp, cn = cid_map.get((v, 1)), cid_map.get((v, -1))
        if cp is not None and cp == cn:
            return "UNSAT_2SAT_SCC", {}

    equiv: dict[int, tuple[int, int]] = {}
    for comp in sccs:
        if len(comp) < 2:
            continue
        rep_v, rep_s = min(comp, key=lambda ls: (ls[0], ls[1]))
        for v, s in comp:
            if v != rep_v and v not in equiv:
                equiv[v] = (rep_v, s * rep_s)  # pv > rep_v strictly (DAG!)
    return "OK", equiv


def find_certified_automorphisms(
    formula: ConstraintFormula,
    max_component_vars: int = 64,
    max_bucket_size: int = 16,
) -> tuple[list[AutomorphismCert], int]:
    """Structural hash proposes variable transpositions; exact canonical clause equality certifies."""

    def canon(cls: Sequence[Clause]) -> tuple[Clause, ...]:
        return tuple(sorted(tuple(sorted(c)) for c in cls))

    certs: list[AutomorphismCert] = []
    rejected = 0
    for c_vars, c_clauses in formula.connected_components():
        if not (2 <= len(c_vars) <= max_component_vars):
            continue
        sub = [formula.clauses[j] for j in c_clauses]
        canon_orig = canon(sub)
        buckets: dict[tuple[Any, ...], list[int]] = {}
        for v in c_vars:
            widths = tuple(
                sorted(formula.clause_lengths[j] for j in formula.incidence[v])
            )
            sig = (
                formula.positive_occurrences[v],
                formula.negative_occurrences[v],
                widths,
            )
            buckets.setdefault(sig, []).append(v)
        for grp in buckets.values():
            if len(grp) > max_bucket_size:
                continue
            for a in range(len(grp)):
                for b in range(a + 1, len(grp)):
                    u, v = grp[a], grp[b]
                    swapped = [
                        tuple(
                            (v if x == u else (u if x == v else x), s)
                            for x, s in cl
                        )
                        for cl in sub
                    ]
                    if canon(swapped) == canon_orig:
                        certs.append(
                            AutomorphismCert(
                                formula.source_digest,
                                "transposition",
                                (u, v),
                                len(c_vars),
                                1,
                            )
                        )
                    else:
                        rejected += 1
    return certs, rejected


def simplify_f2_and_scc(
    clauses: Sequence[Clause],
) -> tuple[str, list[Clause], list[tuple[Any, ...]], dict[str, Any], int]:
    """Combined exact fixpoint Stage [1] (F2 RREF) + Stage [2] (Tarjan 2-SAT SCC) with LIFO undo."""
    cur = list(dict.fromkeys(tuple(sorted(cl)) for cl in clauses))
    undo_stack: list[tuple[Any, ...]] = []
    total_xors = 0

    while True:
        if not cur:
            return "SOLVED_PURE_F2", [], undo_stack, {}, total_xors
        new_units: dict[int, int] = {}
        new_equiv: dict[int, tuple[int, int]] = {}

        xors, rem, has_empty = extract_f2_xors_from_cnf(cur)
        if has_empty:
            return (
                "UNSAT_EMPTY_CLAUSE",
                [],
                undo_stack,
                {"kind": "empty_clause"},
                total_xors,
            )
        if xors:
            total_xors += len(xors)
            status, pivots, cert = gf2_rref_with_certificate(xors)
            if status == "UNSAT_F2_CERTIFIED":
                return (
                    "UNSAT_F2_CERTIFIED",
                    [],
                    undo_stack,
                    {"kind": "f2_h1_unsat", "xor_indices": list(cert)},
                    total_xors,
                )
            if not rem:
                undo_stack.append(("pivots", pivots))
                return "SOLVED_PURE_F2", [], undo_stack, {}, total_xors
            for pv, (fm, rhs) in pivots.items():
                if fm == 0:
                    new_units[pv] = 1 if rhs == 1 else -1
                elif (fm & (fm - 1)) == 0:
                    new_equiv[pv] = (fm.bit_length() - 1, 1 if rhs == 0 else -1)

        if not new_units and not new_equiv:
            st_scc, scc_eq = tarjan_2sat_scc(cur)
            if st_scc == "UNSAT_2SAT_SCC":
                return (
                    "UNSAT_2SAT_SCC",
                    [],
                    undo_stack,
                    {"kind": "2sat_scc_contradiction"},
                    total_xors,
                )
            new_equiv.update(scc_eq)

        if not new_units and not new_equiv:
            break
        undo_stack.append(("units_equiv", new_units, new_equiv))

        next_cls: list[Clause] = []
        for cl in cur:
            sat, lits = False, {}
            for v, s in cl:
                while v in new_equiv:
                    tv, mult = new_equiv[v]
                    v, s = tv, s * mult
                if v in new_units:
                    if new_units[v] * s > 0:
                        sat = True
                        break
                    continue
                prev = lits.get(v)
                if prev is None:
                    lits[v] = s
                elif prev != s:
                    sat = True
                    break
            if sat:
                continue
            if not lits:
                return (
                    "UNSAT_UNIT_PROP",
                    [],
                    undo_stack,
                    {"kind": "unit_propagation"},
                    total_xors,
                )
            next_cls.append(tuple(sorted(lits.items())))
        cur = list(dict.fromkeys(next_cls))

    return "REDUCED", cur, undo_stack, {}, total_xors


def reconstruct_lifo(
    free_x: Sequence[int],
    undo_stack: Sequence[tuple[Any, ...]],
) -> list[int]:
    x = list(free_x)
    for item in reversed(undo_stack):
        if item[0] == "pivots":
            for pv in sorted(item[1]):
                fmask, rhs = item[1][pv]
                bit, fm = rhs, fmask
                while fm:
                    lb = fm & -fm
                    bit ^= 1 if x[lb.bit_length() - 1] > 0 else 0
                    fm ^= lb
                x[pv] = 1 if bit == 1 else -1
        else:
            _, nu, ne = item
            for v, val in nu.items():
                x[v] = val
            for pv in sorted(ne):
                tv, mult = ne[pv]
                x[pv] = x[tv] * mult
    return x


# ============================================================================
# STAGE [3]: Exact Zero-Float Dyadic Integer S_fast (gamma = 1/16, `==` Verified)
# ============================================================================


def solve_exact_dyadic_sfast(
    clauses: Sequence[Clause],
    n_vars: int,
    *,
    max_steps: int = 25000,
    shift: int = 4,
    rec: float = 0.55,
    rec_decay: float = 0.80,
    max_inc: int = 15,
    restart_mult: int = 6,
    seed: int = 0,
) -> dict[str, Any]:
    """Zero-float integer dyadic potential (gamma = 2^-shift = 1/16) with exact `==` per flip."""
    m = len(clauses)
    if m == 0:
        return {
            "solved": True,
            "x": [1] * n_vars,
            "unsat": 0,
            "verified_flips": 0,
            "weight_events": 0,
        }
    k = max(len(c) for c in clauses)
    dPhi = [1 << (shift * (k - i)) if i <= k else 0 for i in range(k + 2)]
    Phi_cl = [0] * (k + 3)
    for r in range(1, k + 3):
        Phi_cl[r] = Phi_cl[r - 1] + dPhi[r - 1]

    pos_cl: list[list[int]] = [[] for _ in range(n_vars)]
    neg_cl: list[list[int]] = [[] for _ in range(n_vars)]
    cl_lits: list[Clause] = list(clauses)
    for ci, lits in enumerate(cl_lits):
        for v, s in lits:
            (pos_cl if s > 0 else neg_cl)[v].append(ci)

    rng = random.Random(seed)
    x = [1] * n_vars
    w = [1] * m
    sat_cnt = [0] * m
    crit_xor = [0] * m
    score = [0] * n_vars
    u_make = [0] * n_vars
    u_brk = [0] * n_vars
    unsat: list[int] = []
    unsat_pos = [-1] * m
    weighted_cl: list[int] = []
    total_phi = 0
    dec_lut = [rec_decay**i for i in range(64)]
    last_flip = [-10**9] * n_vars
    flip_heat = [0.0] * n_vars
    verified_flips = 0
    weight_events = 0

    def build_state() -> None:
        nonlocal score, u_make, u_brk, unsat, unsat_pos, weighted_cl, total_phi
        score = [0] * n_vars
        u_make = [0] * n_vars
        u_brk = [0] * n_vars
        unsat = []
        unsat_pos = [-1] * m
        weighted_cl = []
        total_phi = 0
        for ci, lits in enumerate(cl_lits):
            wi = w[ci]
            if wi > 1:
                weighted_cl.append(ci)
            cnt = cx = 0
            for v, s in lits:
                if x[v] == s:
                    cnt += 1
                    cx ^= v
            sat_cnt[ci] = cnt
            crit_xor[ci] = cx
            total_phi += wi * Phi_cl[cnt]
            df = wi * dPhi[cnt]
            dt = -wi * dPhi[cnt - 1] if cnt > 0 else 0
            for v, s in lits:
                score[v] += dt if x[v] == s else df
            if cnt == 0:
                unsat_pos[ci] = len(unsat)
                unsat.append(ci)
                for v, _ in lits:
                    u_make[v] += 1
            elif cnt == 1:
                u_brk[cx] += 1

    def flip_var(q: int, step: int) -> None:
        nonlocal total_phi, verified_flips
        pred_dphi = score[q]  # Predict exact integer delta BEFORE mutation
        old_phi = total_phi
        ox = x[q]
        x[q] = -ox
        ds = step - last_flip[q]
        flip_heat[q] = (flip_heat[q] * dec_lut[ds] if ds < 64 else 0.0) + 1.0
        last_flip[q] = step
        dec_cl, inc_cl = (
            (pos_cl[q], neg_cl[q]) if ox > 0 else (neg_cl[q], pos_cl[q])
        )
        for ci in dec_cl:
            sc = sat_cnt[ci]
            wi = w[ci]
            cx = crit_xor[ci] ^ q
            crit_xor[ci] = cx
            lits = cl_lits[ci]
            total_phi -= wi * dPhi[sc - 1]
            if sc == 1:
                u_brk[q] -= 1
                for u, _ in lits:
                    u_make[u] += 1
                unsat_pos[ci] = len(unsat)
                unsat.append(ci)
            elif sc == 2:
                u_brk[cx] += 1
            score[q] += 2 * wi * dPhi[sc - 1]
            df = wi * (dPhi[sc - 1] - dPhi[sc])
            dt = wi * (dPhi[sc - 1] - dPhi[sc - 2]) if sc >= 2 else 0
            for u, s in lits:
                if u != q:
                    score[u] += dt if x[u] == s else df
            sat_cnt[ci] = sc - 1
        for ci in inc_cl:
            sc = sat_cnt[ci]
            wi = w[ci]
            cx = crit_xor[ci] ^ q
            crit_xor[ci] = cx
            lits = cl_lits[ci]
            total_phi += wi * dPhi[sc]
            if sc == 0:
                for u, _ in lits:
                    u_make[u] -= 1
                u_brk[q] += 1
                pos = unsat_pos[ci]
                last = unsat.pop()
                if pos < len(unsat):
                    unsat[pos] = last
                    unsat_pos[last] = pos
                unsat_pos[ci] = -1
            elif sc == 1:
                u_brk[cx ^ q] -= 1
            score[q] -= 2 * wi * dPhi[sc]
            df = wi * (dPhi[sc + 1] - dPhi[sc])
            dt = wi * (dPhi[sc - 1] - dPhi[sc]) if sc >= 1 else 0
            for u, s in lits:
                if u != q:
                    score[u] += dt if x[u] == s else df
            sat_cnt[ci] = sc + 1
        if pred_dphi != (total_phi - old_phi):
            raise AssertionError(
                f"Exact dyadic potential delta mismatch: {pred_dphi} != {total_phi - old_phi}"
            )
        verified_flips += 1

    def add_w(ci: int, dw: int) -> None:
        nonlocal total_phi
        w[ci] += dw
        sc = sat_cnt[ci]
        total_phi += dw * Phi_cl[sc]
        df = dw * dPhi[sc]
        dt = -dw * dPhi[sc - 1] if sc > 0 else 0
        for u, s in cl_lits[ci]:
            score[u] += dt if x[u] == s else df

    build_state()
    best_h = len(unsat)
    stag = inc_cnt = 0
    restart_stag = max(1500, restart_mult * n_vars) if restart_mult else 0
    scale_unit = float(dPhi[0])

    for step in range(max_steps):
        nu = len(unsat)
        if nu == 0:
            break
        if nu < best_h:
            best_h, stag = nu, 0
        else:
            stag += 1
            if restart_stag and stag >= restart_stag:
                for v in range(n_vars):
                    if rng.random() < 0.25:
                        x[v] = -x[v]
                # Exact integer floor-safe smoothing (eliminates w < 1.0 underflow)
                for ci in weighted_cl:
                    w[ci] = 1 + (3 * (w[ci] - 1)) // 10
                build_state()
                best_h, stag = len(unsat), 0
                last_flip = [-10**9] * n_vars
                flip_heat = [0.0] * n_vars
                weight_events += 1
                continue

        best_sc, best_vs, seen, sol_v = -1e18, [], set(), -1
        for ci in unsat:
            for v, _ in cl_lits[ci]:
                if v not in seen:
                    seen.add(v)
                    if u_make[v] == nu and u_brk[v] == 0:
                        sol_v = v
                        break
                    sc = score[v] / scale_unit
                    ds = step - last_flip[v]
                    if ds < 64:
                        sc -= rec * flip_heat[v] * dec_lut[ds]
                    if sc > best_sc + 1e-9:
                        best_sc, best_vs = sc, [v]
                    elif abs(sc - best_sc) <= 1e-9:
                        best_vs.append(v)
            if sol_v != -1:
                break
        if sol_v != -1:
            flip_var(sol_v, step)
            break
        if not seen:
            break
        if best_sc > 1e-9:
            flip_var(
                best_vs[0]
                if len(best_vs) == 1
                else best_vs[rng.randrange(len(best_vs))],
                step,
            )
        else:
            for ci in unsat:
                if w[ci] == 1:
                    weighted_cl.append(ci)
                add_w(ci, 1)
            inc_cnt += 1
            weight_events += 1
            if inc_cnt >= max_inc:
                inc_cnt = 0
                new_wcl = []
                for ci in weighted_cl:
                    if w[ci] > 1:
                        add_w(ci, -1)
                        if w[ci] > 1:
                            new_wcl.append(ci)
                weighted_cl = new_wcl
            best_sc, best_vs = -1e18, []
            for v in seen:
                sc = score[v] / scale_unit
                ds = step - last_flip[v]
                if ds < 64:
                    sc -= rec * flip_heat[v] * dec_lut[ds]
                if sc > best_sc + 1e-9:
                    best_sc, best_vs = sc, [v]
                elif abs(sc - best_sc) <= 1e-9:
                    best_vs.append(v)
            flip_var(
                best_vs[0]
                if len(best_vs) == 1
                else best_vs[rng.randrange(len(best_vs))],
                step,
            )

    return {
        "solved": len(unsat) == 0,
        "x": x,
        "unsat": len(unsat),
        "verified_flips": verified_flips,
        "weight_events": weight_events,
    }


# ============================================================================
# STAGE [4]: Exact DPLL + Dynamic In-Search F2 Backstop
# ============================================================================


def _unit_prop(
    clauses: Sequence[Clause],
) -> tuple[str, list[Clause], dict[int, int]]:
    cls = list(clauses)
    fixed: dict[int, int] = {}
    while True:
        units: dict[int, int] = {}
        for c in cls:
            if not c:
                return "UNSAT", [], fixed
            if len(c) == 1:
                v, s = c[0]
                if v in units and units[v] != s:
                    return "UNSAT", [], fixed
                units[v] = s
        if not units:
            return "OK", cls, fixed
        fixed.update(units)
        nxt = []
        for c in cls:
            sat = False
            nc = []
            for v, s in c:
                if v in units:
                    if units[v] == s:
                        sat = True
                        break
                else:
                    nc.append((v, s))
            if sat:
                continue
            if not nc:
                return "UNSAT", [], fixed
            nxt.append(tuple(nc))
        cls = nxt


def exact_dpll_backstop(
    clauses: Sequence[Clause],
    *,
    max_nodes: int = 10000,
    in_search_f2: bool = True,
) -> tuple[str, dict[int, int] | None, int]:
    nodes = [0]

    def solve(
        cls: Sequence[Clause],
        assign: dict[int, int],
        depth: int,
    ) -> tuple[dict[int, int] | None, str]:
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return None, "BUDGET"
        st, cls_p, u_fix = _unit_prop(cls)
        if st == "UNSAT":
            return None, "UNSAT"
        a = dict(assign)
        a.update(u_fix)
        if not cls_p:
            return a, "SAT"

        if in_search_f2 and depth > 0 and (depth % 4 == 0):
            xors, _, he = extract_f2_xors_from_cnf(cls_p)
            if he:
                return None, "UNSAT"
            if len(xors) >= 3:
                sg, pivs, _ = gf2_rref_with_certificate(xors)
                if sg == "UNSAT_F2_CERTIFIED":
                    return None, "UNSAT"
                fu = [
                    ((pv, 1 if r == 1 else -1),)
                    for pv, (fm, r) in pivs.items()
                    if fm == 0
                ]
                if fu:
                    st2, cls_p, u2 = _unit_prop(cls_p + fu)
                    if st2 == "UNSAT":
                        return None, "UNSAT"
                    a.update(u2)
                    if not cls_p:
                        return a, "SAT"

        ml = min(len(c) for c in cls_p)
        cnts: dict[int, int] = {}
        for c in cls_p:
            if len(c) == ml:
                for v, _ in c:
                    cnts[v] = cnts.get(v, 0) + 1
        bv = max(cnts, key=cnts.__getitem__)
        for val in (1, -1):
            a2 = dict(a)
            a2[bv] = val
            c2, conf = [], False
            for c in cls_p:
                if (bv, val) in c:
                    continue
                nc = tuple((v, s) for v, s in c if v != bv)
                if not nc:
                    conf = True
                    break
                c2.append(nc)
            if not conf:
                res, st_r = solve(c2, a2, depth + 1)
                if st_r in ("SAT", "BUDGET"):
                    return res, st_r
        return None, "UNSAT"

    res, st = solve(clauses, {}, 0)
    return st, res, nodes[0]


# ============================================================================
# UNIFIED 6-LAYER ORCHESTRATOR (`solve_lifted_cnf`)
# ============================================================================


@dataclass(frozen=True)
class LiftedSolveResult:
    status: str  # "SAT" | "UNSAT" | "UNRESOLVED"
    decided_by_stage: str
    assignment: tuple[int, ...] | None
    certificate: dict[str, Any]
    automorphisms: tuple[AutomorphismCert, ...]
    receipt: ConstraintMotionReceipt

    def verify(self, formula: ConstraintFormula) -> bool:
        return self.receipt.verify(formula, self.assignment)


def solve_lifted_cnf(
    formula: ConstraintFormula,
    *,
    sfast_steps: int = 35000,
    dpll_max_nodes: int = 10000,
    check_automorphisms: bool = True,
    seed: int = 0,
) -> LiftedSolveResult:
    """Execute fail-closed Stages [0A] -> [0B] -> [1+2] -> [3] -> [4] and emit verified receipt."""
    clauses = formula.clauses
    n = formula.n_variables

    # --- STAGE [0A] v2.1: Template-Free Backward Grobner Lifter ---
    lift = backward_grobner_lift_v2(clauses, n)
    if lift is not None:
        PQ: tuple[int, int] | None = None
        if lift["kind"] == "modular_pow2":
            PQ = _solve_lifted_modular_ring(
                lift["R_mod"],
                lift["mod_bits"],
                lift["b_p"],
                lift["b_q"],
                lift["P_fixed"],
                lift["Q_fixed"],
            )
        else:
            PQ = _solve_lifted_ring(
                lift["N"],
                lift["b_p"],
                lift["b_q"],
                lift["P_fixed"],
                lift["Q_fixed"],
                p_signed=lift["p_signed"],
                q_signed=lift["q_signed"],
            )
        if PQ is not None:
            x_full = reconstruct_from_grobner_lift(lift, PQ[0], PQ[1], n)
            if count_unsatisfied(formula, x_full) == 0:
                cert: dict[str, Any] = {
                    "kind": f"z_grobner_{lift['kind']}",
                    "P": PQ[0],
                    "Q": PQ[1],
                    "gates_lifted": lift["gates_lifted"],
                }
                if lift["kind"] == "modular_pow2":
                    cert["R_mod"] = lift["R_mod"]
                    cert["mod_bits"] = lift["mod_bits"]
                else:
                    cert["N"] = lift["N"]
                rec = _build_receipt(
                    formula=formula,
                    status="SAT",
                    stage="0A_Z_GROBNER_V2",
                    unsatisfied=0,
                    assignment=x_full,
                    certificate=cert,
                    z_adders=lift["gates_lifted"],
                )
                rec.verify(formula, x_full)
                return LiftedSolveResult(
                    "SAT", "0A_Z_GROBNER_V2", tuple(x_full), cert, (), rec
                )

    # --- STAGE [0B]: Exact Z-Cutting-Plane Clique Refutation ---
    pb_st, pb_cert = pb_cutting_plane_refute_raw_cnf(clauses)
    if pb_st == "UNSAT_PB_CUTTING_PLANE":
        rec = _build_receipt(
            formula=formula,
            status="UNSAT",
            stage="0B_Z_CUTTING_PLANE",
            unsatisfied=1,
            assignment=None,
            certificate=pb_cert,
        )
        rec.verify(formula, None)
        return LiftedSolveResult(
            "UNSAT", "0B_Z_CUTTING_PLANE", None, pb_cert, (), rec
        )

    # --- STAGE [1] + [2]: Exact F2 Parity RREF + 2-SAT Tarjan SCC + Certified Automorphisms ---
    aut_certs = (
        tuple(find_certified_automorphisms(formula)[0])
        if check_automorphisms
        else ()
    )
    st1, rem_cls, undo, cert1, n_xors = simplify_f2_and_scc(clauses)
    if st1 == "SOLVED_PURE_F2":
        x_full = reconstruct_lifo([1] * n, undo)
        if count_unsatisfied(formula, x_full) != 0:
            raise AssertionError("Stage [1] pure-F2 reconstruction failed CNF check")
        rec = _build_receipt(
            formula=formula,
            status="SAT",
            stage="1_F2_RREF",
            unsatisfied=0,
            assignment=x_full,
            certificate={"kind": "pure_f2_rref", "xors": n_xors},
            f2_xors=n_xors,
            automorphisms=len(aut_certs),
        )
        rec.verify(formula, x_full)
        return LiftedSolveResult(
            "SAT", "1_F2_RREF", tuple(x_full), {"kind": "pure_f2_rref"}, aut_certs, rec
        )

    if st1.startswith("UNSAT"):
        stage_lbl = "2_SCC" if st1 == "UNSAT_2SAT_SCC" else "1_F2_RREF"
        rec = _build_receipt(
            formula=formula,
            status="UNSAT",
            stage=stage_lbl,
            unsatisfied=1,
            assignment=None,
            certificate=cert1,
            f2_xors=n_xors,
            automorphisms=len(aut_certs),
        )
        rec.verify(formula, None)
        return LiftedSolveResult("UNSAT", stage_lbl, None, cert1, aut_certs, rec)

    # --- STAGE [2] Component Decomposition -> STAGE [3] Dyadic S_fast -> STAGE [4] DPLL ---
    rem_formula = ConstraintFormula.from_clauses(n, rem_cls)
    comps = rem_formula.connected_components()
    comp_x = [1] * n
    tot_flips = tot_wev = tot_nodes = 0
    used_dpll = False

    for ci_idx, (c_vars, c_cls) in enumerate(comps):
        if not c_vars:
            rec = _build_receipt(
                formula=formula,
                status="UNSAT",
                stage="2_SCC",
                unsatisfied=1,
                assignment=None,
                certificate={"kind": "empty_component_clause"},
                f2_xors=n_xors,
            )
            return LiftedSolveResult(
                "UNSAT",
                "2_SCC",
                None,
                {"kind": "empty_component_clause"},
                aut_certs,
                rec,
            )

        vmap = {v: i for i, v in enumerate(c_vars)}
        sub_cls = [
            tuple(sorted((vmap[v], s) for v, s in rem_formula.clauses[j]))
            for j in c_cls
        ]

        # Try Stage [3] Exact Zero-Float Dyadic S_fast first
        s3 = solve_exact_dyadic_sfast(
            sub_cls, len(c_vars), max_steps=sfast_steps, seed=seed + ci_idx
        )
        tot_flips += s3["verified_flips"]
        tot_wev += s3["weight_events"]
        if s3["solved"]:
            for li, gv in enumerate(c_vars):
                comp_x[gv] = s3["x"][li]
            continue

        # Fall back to Stage [4] Exact DPLL + Dynamic In-Search F2
        used_dpll = True
        st4, assign4, nds4 = exact_dpll_backstop(
            sub_cls, max_nodes=dpll_max_nodes, in_search_f2=True
        )
        tot_nodes += nds4
        if st4 == "SAT" and assign4 is not None:
            for li, gv in enumerate(c_vars):
                comp_x[gv] = assign4.get(li, 1)
            continue
        if st4 == "UNSAT":
            cert4 = {
                "kind": "dpll_dynamic_f2_unsat",
                "component": ci_idx,
                "nodes": nds4,
            }
            rec = _build_receipt(
                formula=formula,
                status="UNSAT",
                stage="4_DPLL",
                unsatisfied=1,
                assignment=None,
                certificate=cert4,
                verified_flips=tot_flips,
                weight_events=tot_wev,
                dpll_nodes=tot_nodes,
                f2_xors=n_xors,
                automorphisms=len(aut_certs),
            )
            rec.verify(formula, None)
            return LiftedSolveResult("UNSAT", "4_DPLL", None, cert4, aut_certs, rec)

        # Unresolved within budgets
        x_try = reconstruct_lifo(comp_x, undo)
        u_try = count_unsatisfied(formula, x_try)
        rec = _build_receipt(
            formula=formula,
            status="UNRESOLVED",
            stage="4_DPLL",
            unsatisfied=u_try,
            assignment=x_try,
            certificate={"kind": "budget_exhausted"},
            verified_flips=tot_flips,
            weight_events=tot_wev,
            dpll_nodes=tot_nodes,
            f2_xors=n_xors,
            automorphisms=len(aut_certs),
        )
        rec.verify(formula, x_try)
        return LiftedSolveResult(
            "UNRESOLVED",
            "4_DPLL",
            tuple(x_try),
            {"kind": "budget_exhausted"},
            aut_certs,
            rec,
        )

    x_full = reconstruct_lifo(comp_x, undo)
    if count_unsatisfied(formula, x_full) != 0:
        raise AssertionError("Final reconstructed assignment violated original CNF")
    stage_win = "4_DPLL" if used_dpll else "3_DYADIC_SFAST"
    cert_win = {
        "kind": "component_solved",
        "components": len(comps),
        "verified_flips": tot_flips,
        "dpll_nodes": tot_nodes,
    }
    rec = _build_receipt(
        formula=formula,
        status="SAT",
        stage=stage_win,
        unsatisfied=0,
        assignment=x_full,
        certificate=cert_win,
        verified_flips=tot_flips,
        weight_events=tot_wev,
        dpll_nodes=tot_nodes,
        f2_xors=n_xors,
        automorphisms=len(aut_certs),
    )
    rec.verify(formula, x_full)
    return LiftedSolveResult("SAT", stage_win, tuple(x_full), cert_win, aut_certs, rec)
