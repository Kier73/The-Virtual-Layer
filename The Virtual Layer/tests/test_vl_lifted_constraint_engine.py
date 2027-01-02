"""Comprehensive verification suite for vl_lifted_constraint_engine (v2.1) & InMotionPSLM integration."""

from __future__ import annotations

import random
import pytest

from adapters.intelligence.pslm_core import (
    InMotionPSLM,
    verify_pslm_motion_receipt,
)
from adapters.intelligence.vl_lifted_constraint_engine import (
    CONSTRAINT_MOTION_SCHEMA,
    ConstraintFormula,
    backward_grobner_lift_v2,
    count_unsatisfied,
    find_certified_automorphisms,
    solve_exact_dyadic_sfast,
    solve_lifted_cnf,
)
from vl.triad import K3


# ============================================================================
# Helpers: Exact Tseitin Encoders for Adversarial Circuit Families
# ============================================================================


class _CircuitBuilder:
    def __init__(self, inv_prob: float = 0.0, seed: int = 0) -> None:
        self.n = 0
        self.clauses: list[list[tuple[int, int]]] = []
        self.rng = random.Random(seed)
        self.inv_prob = inv_prob
        self.inv: dict[int, int] = {}

    def new_var(self, allow_inv: bool = True) -> int:
        v = self.n
        self.n += 1
        self.inv[v] = 1 if (allow_inv and self.rng.random() < self.inv_prob) else 0
        return v

    def _lit(self, v: int, val: int) -> tuple[int, int]:
        eff = val ^ self.inv[v]
        return (v, 1 if eff == 1 else -1)

    def add_unit(self, v: int, val: int) -> None:
        self.clauses.append([self._lit(v, val)])

    def add_and(self, a: int, b: int) -> int:
        z = self.new_var()
        # z <=> a & b
        self.clauses.append([self._lit(a, 0), self._lit(b, 0), self._lit(z, 1)])
        self.clauses.append([self._lit(a, 1), self._lit(z, 0)])
        self.clauses.append([self._lit(b, 1), self._lit(z, 0)])
        return z

    def add_signed_and(self, a: int, sa: int, b: int, sb: int, sz: int = 0) -> int:
        """Pure AIG node: (z ^ sz) <=> (a ^ sa) & (b ^ sb) in 3 clauses (no NOT buffers)."""
        z = self.new_var()
        self.clauses.append([self._lit(a, sa), self._lit(b, sb), self._lit(z, 1 ^ sz)])
        self.clauses.append([self._lit(a, 1 ^ sa), self._lit(z, sz)])
        self.clauses.append([self._lit(b, 1 ^ sb), self._lit(z, sz)])
        return z

    def add_not(self, a: int) -> int:
        z = self.new_var()
        self.clauses.append([self._lit(a, 1), self._lit(z, 1)])
        self.clauses.append([self._lit(a, 0), self._lit(z, 0)])
        return z

    def add_aig_or(self, a: int, b: int) -> int:
        # a | b == ~((~a) & (~b))
        return self.add_signed_and(a, 1, b, 1, sz=1)

    def add_aig_xor(self, a: int, b: int) -> int:
        # a ^ b == (a | b) & ~(a & b)
        o = self.add_aig_or(a, b)
        ab = self.add_and(a, b)
        return self.add_signed_and(o, 0, ab, 1, sz=0)

    def add_xor(self, a: int, b: int) -> int:
        z = self.new_var()
        for va in (0, 1):
            for vb in (0, 1):
                vz = va ^ vb
                self.clauses.append(
                    [self._lit(a, 1 - va), self._lit(b, 1 - vb), self._lit(z, vz)]
                )
        return z

    def add_or(self, a: int, b: int) -> int:
        z = self.new_var()
        self.clauses.append([self._lit(a, 1), self._lit(b, 1), self._lit(z, 0)])
        self.clauses.append([self._lit(a, 0), self._lit(z, 1)])
        self.clauses.append([self._lit(b, 0), self._lit(z, 1)])
        return z

    def add_ha(self, a: int, b: int, *, aig: bool = False) -> tuple[int, int]:
        s = self.add_aig_xor(a, b) if aig else self.add_xor(a, b)
        c = self.add_and(a, b)
        return s, c

    def add_fa(self, a: int, b: int, cin: int, *, aig: bool = False) -> tuple[int, int]:
        s1, c1 = self.add_ha(a, b, aig=aig)
        s, c2 = self.add_ha(s1, cin, aig=aig)
        cout = self.add_aig_or(c1, c2) if aig else self.add_or(c1, c2)
        return s, cout

    def add_const_xor_1(self, a: int) -> int:
        return self.add_not(a)

    def finalize_shuffled(self, seed: int = 7) -> ConstraintFormula:
        rng = random.Random(seed)
        perm = list(range(self.n))
        rng.shuffle(perm)
        shuf_cls = [
            [(perm[v], s) for v, s in cl] for cl in self.clauses
        ]
        rng.shuffle(shuf_cls)
        return ConstraintFormula.from_clauses(self.n, shuf_cls)


def _build_unsigned_multiplier_cnf(
    b: int, P: int, Q: int, *, aig: bool = True, inv_prob: float = 0.5, seed: int = 1
) -> ConstraintFormula:
    cb = _CircuitBuilder(inv_prob=inv_prob, seed=seed)
    p_vars = [cb.new_var() for _ in range(b)]
    q_vars = [cb.new_var() for _ in range(b)]
    cols: list[list[int]] = [[] for _ in range(2 * b)]
    for i in range(b):
        for j in range(b):
            cols[i + j].append(cb.add_and(p_vars[i], q_vars[j]))
    outs: list[int] = []
    for k in range(2 * b):
        col = cols[k]
        while len(col) >= 3:
            a, b1, c = col.pop(0), col.pop(0), col.pop(0)
            s, cout = cb.add_fa(a, b1, c, aig=aig)
            col.append(s)
            if k + 1 < 2 * b:
                cols[k + 1].append(cout)
        if len(col) == 2:
            s, cout = cb.add_ha(col[0], col[1], aig=aig)
            outs.append(s)
            if k + 1 < 2 * b:
                cols[k + 1].append(cout)
        elif len(col) == 1:
            outs.append(col[0])
    N = P * Q
    for k, ov in enumerate(outs):
        cb.add_unit(ov, (N >> k) & 1)
    return cb.finalize_shuffled(seed=seed + 100)


def _build_signed_twos_complement_multiplier_cnf(
    b: int, P_signed: int, Q_signed: int, *, inv_prob: float = 0.5, seed: int = 2
) -> ConstraintFormula:
    """Baugh-Wooley exact signed b-bit x b-bit -> 2b-bit two's-complement multiplier."""
    cb = _CircuitBuilder(inv_prob=inv_prob, seed=seed)
    p_vars = [cb.new_var() for _ in range(b)]
    q_vars = [cb.new_var() for _ in range(b)]
    cols: list[list[int]] = [[] for _ in range(2 * b)]
    for i in range(b):
        for j in range(b):
            pp = cb.add_and(p_vars[i], q_vars[j])
            if (i == b - 1) ^ (j == b - 1):
                # Negated partial product in Baugh-Wooley
                cols[i + j].append(cb.add_not(pp))
            else:
                cols[i + j].append(pp)
    # Baugh-Wooley adds +2^b and +2^(2b-1): inject constant-1 bits via unit-pinned wires
    # Better: fold constant +1 into column b and column 2b-1 by inverting one carry or adding constant wire
    # Add two unit-1 wires so the circuit is pure combinational CNF with fixed output bits
    one_b = cb.new_var(allow_inv=False)
    cb.add_unit(one_b, 1)
    cols[b].append(one_b)
    one_top = cb.new_var(allow_inv=False)
    cb.add_unit(one_top, 1)
    cols[2 * b - 1].append(one_top)

    outs: list[int] = []
    for k in range(2 * b):
        col = cols[k]
        while len(col) >= 3:
            a, b1, c = col.pop(0), col.pop(0), col.pop(0)
            s, cout = cb.add_fa(a, b1, c, aig=False)
            col.append(s)
            if k + 1 < 2 * b:
                cols[k + 1].append(cout)
        if len(col) == 2:
            s, cout = cb.add_ha(col[0], col[1], aig=False)
            outs.append(s)
            if k + 1 < 2 * b:
                cols[k + 1].append(cout)
        elif len(col) == 1:
            outs.append(col[0])
    N_signed = P_signed * Q_signed
    # Two's complement bits of N_signed in 2b bits
    N_twos = N_signed & ((1 << (2 * b)) - 1)
    for k, ov in enumerate(outs):
        cb.add_unit(ov, (N_twos >> k) & 1)
    return cb.finalize_shuffled(seed=seed + 200)


def _build_modular_multiplier_cnf(
    b: int, P: int, Q: int, *, inv_prob: float = 0.0, seed: int = 3
) -> ConstraintFormula:
    """Truncated modular multiplier computing P * Q (mod 2^b) with b output bits."""
    cb = _CircuitBuilder(inv_prob=inv_prob, seed=seed)
    p_vars = [cb.new_var() for _ in range(b)]
    q_vars = [cb.new_var() for _ in range(b)]
    cols: list[list[int]] = [[] for _ in range(b)]
    for i in range(b):
        for j in range(b):
            if i + j < b:
                cols[i + j].append(cb.add_and(p_vars[i], q_vars[j]))
    outs: list[int] = []
    for k in range(b):
        col = cols[k]
        while len(col) >= 3:
            a, b1, c = col.pop(0), col.pop(0), col.pop(0)
            s, cout = cb.add_fa(a, b1, c, aig=False)
            col.append(s)
            if k + 1 < b:
                cols[k + 1].append(cout)
        if len(col) == 2:
            s, cout = cb.add_ha(col[0], col[1], aig=False)
            outs.append(s)
            if k + 1 < b:
                cols[k + 1].append(cout)
        elif len(col) == 1:
            outs.append(col[0])
    R_mod = (P * Q) & ((1 << b) - 1)
    for k, ov in enumerate(outs):
        cb.add_unit(ov, (R_mod >> k) & 1)
    return cb.finalize_shuffled(seed=seed + 300)


# ============================================================================
# Stage [0A] v2.1 Tests
# ============================================================================


def test_stage_0a_v2_unsigned_aig_inverted_multiplier() -> None:
    formula = _build_unsigned_multiplier_cnf(6, 43, 53, aig=True, inv_prob=0.5, seed=11)
    res = solve_lifted_cnf(formula)
    assert res.status == "SAT"
    assert res.decided_by_stage == "0A_Z_GROBNER_V2"
    assert res.verify(formula) is True
    assert res.certificate["P"] * res.certificate["Q"] == 43 * 53


def test_stage_0a_v2_modular_pow2_multiplier() -> None:
    # 6-bit truncated modular multiplier: P * Q == R (mod 64)
    formula = _build_modular_multiplier_cnf(6, 29, 37, inv_prob=0.0, seed=17)
    res = solve_lifted_cnf(formula)
    assert res.status == "SAT"
    assert res.decided_by_stage == "0A_Z_GROBNER_V2"
    assert res.certificate["kind"] == "z_grobner_modular_pow2"
    assert (res.certificate["P"] * res.certificate["Q"]) % 64 == (29 * 37) % 64
    assert res.verify(formula) is True


def test_stage_0a_v2_signed_twos_complement_factoring() -> None:
    # Direct unit test of _factor_signed_bilinear + _solve_lifted_ring for signed two's-complement
    from adapters.intelligence.vl_lifted_constraint_engine import (
        _factor_signed_bilinear,
        _solve_lifted_ring,
    )

    # 4-bit signed P = p0 + 2*p1 + 4*p2 - 8*p3, 4-bit signed Q = q0 + 2*q1 + 4*q2 - 8*q3
    # Target: P = -5, Q = 7 => N = -35
    p_vars = [0, 1, 2, 3]
    q_vars = [4, 5, 6, 7]
    p_w = [1, 2, 4, -8]
    q_w = [1, 2, 4, -8]
    poly: dict[int, int] = {}
    for i, pv in enumerate(p_vars):
        for j, qv in enumerate(q_vars):
            poly[(1 << pv) | (1 << qv)] = p_w[i] * q_w[j]
    prim_mask = (1 << 8) - 1
    lift = _factor_signed_bilinear(poly, -35, prim_mask, {}, {}, {})
    assert lift is not None
    assert lift["kind"] == "signed_twos_complement"
    assert lift["p_signed"] is True and lift["q_signed"] is True
    pq = _solve_lifted_ring(
        lift["N"],
        lift["b_p"],
        lift["b_q"],
        lift["P_fixed"],
        lift["Q_fixed"],
        p_signed=True,
        q_signed=True,
    )
    assert pq is not None
    assert pq[0] * pq[1] == -35
    assert -8 <= pq[0] <= 7 and -8 <= pq[1] <= 7


def test_stage_0a_v2_fail_closed_on_random_3sat() -> None:
    rng = random.Random(42)
    n, m = 40, 170
    sol = [rng.choice((-1, 1)) for _ in range(n)]
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(n), 3)
        sgn = [rng.choice((-1, 1)) for _ in range(3)]
        if not any(sol[v] == s for v, s in zip(vs, sgn)):
            sgn[0] = sol[vs[0]]
        clauses.append(list(zip(vs, sgn)))
    formula = ConstraintFormula.from_clauses(n, clauses)
    assert backward_grobner_lift_v2(formula.clauses, n) is None
    res = solve_lifted_cnf(formula, seed=1)
    assert res.status == "SAT"
    assert res.decided_by_stage in ("3_DYADIC_SFAST", "4_DPLL")
    assert res.verify(formula) is True


# ============================================================================
# Stages [0B], [1], [2], [3], [4] Tests
# ============================================================================


def test_stage_0b_pigeonhole_cutting_plane_unsat() -> None:
    # PHP(4, 3): 4 pigeons, 3 holes -> 12 variables v(p, h) = 3*p + h
    clauses: list[list[tuple[int, int]]] = []
    for p in range(4):
        clauses.append([(3 * p + h, 1) for h in range(3)])
    for h in range(3):
        for p1 in range(4):
            for p2 in range(p1 + 1, 4):
                clauses.append([(3 * p1 + h, -1), (3 * p2 + h, -1)])
    formula = ConstraintFormula.from_clauses(12, clauses)
    res = solve_lifted_cnf(formula)
    assert res.status == "UNSAT"
    assert res.decided_by_stage == "0B_Z_CUTTING_PLANE"
    assert res.certificate["proved"] == "0 >= 1"
    assert res.verify(formula) is True


def test_stage_1_f2_rref_sat_and_unsat() -> None:
    # 3-var XOR x0 ^ x1 ^ x2 = 0 (4 clauses forbidding odd parity)
    def xor3_clauses(a: int, b: int, c: int, rhs: int) -> list[list[tuple[int, int]]]:
        out = []
        for va in (0, 1):
            for vb in (0, 1):
                for vc in (0, 1):
                    if (va ^ vb ^ vc) != rhs:
                        out.append(
                            [
                                (a, -1 if va else 1),
                                (b, -1 if vb else 1),
                                (c, -1 if vc else 1),
                            ]
                        )
        return out

    sat_f = ConstraintFormula.from_clauses(3, xor3_clauses(0, 1, 2, 1))
    res_sat = solve_lifted_cnf(sat_f)
    assert res_sat.status == "SAT"
    assert res_sat.decided_by_stage == "1_F2_RREF"
    assert res_sat.verify(sat_f) is True

    unsat_f = ConstraintFormula.from_clauses(
        3, xor3_clauses(0, 1, 2, 0) + xor3_clauses(0, 1, 2, 1)
    )
    res_unsat = solve_lifted_cnf(unsat_f)
    assert res_unsat.status == "UNSAT"
    assert res_unsat.decided_by_stage == "1_F2_RREF"
    assert res_unsat.certificate["kind"] == "f2_h1_unsat"
    assert res_unsat.verify(unsat_f) is True


def test_stage_2_tarjan_2sat_scc_and_certified_automorphisms() -> None:
    # Pure non-XOR 2-SAT implication cycle: (x0 -> x1 -> x2 -> -x0) and (-x0 -> x3 -> x4 -> x0)
    f_unsat = ConstraintFormula.from_clauses(
        5,
        [
            [(0, -1), (1, 1)],
            [(1, -1), (2, 1)],
            [(2, -1), (0, -1)],
            [(0, 1), (3, 1)],
            [(3, -1), (4, 1)],
            [(4, -1), (0, 1)],
        ],
    )
    res = solve_lifted_cnf(f_unsat)
    assert res.status == "UNSAT"
    assert res.decided_by_stage == "2_SCC"
    assert res.verify(f_unsat) is True

    # Symmetric formula on (0, 1) with certified transposition
    f_sym = ConstraintFormula.from_clauses(
        3, [[(0, 1), (2, 1)], [(1, 1), (2, 1)], [(0, -1), (1, -1)]]
    )
    certs, _ = find_certified_automorphisms(f_sym)
    assert any(c.pair == (0, 1) and c.verified == 1 for c in certs)


def test_stage_3_dyadic_sfast_exact_equality_and_floor_safe_restarts() -> None:
    rng = random.Random(20270101)
    n, m = 100, 426
    sol = [rng.choice((-1, 1)) for _ in range(n)]
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(n), 3)
        sgn = [rng.choice((-1, 1)) for _ in range(3)]
        if not any(sol[v] == s for v, s in zip(vs, sgn)):
            sgn[0] = sol[vs[0]]
        clauses.append(tuple(sorted(zip(vs, sgn))))
    f = ConstraintFormula.from_clauses(n, clauses)
    s3 = solve_exact_dyadic_sfast(f.clauses, n, max_steps=15000, seed=0)
    assert s3["solved"] is True
    assert s3["verified_flips"] > 0
    assert count_unsatisfied(f, s3["x"]) == 0


# ============================================================================
# InMotionPSLM Integration Tests
# ============================================================================


def test_in_motion_pslm_lifted_constraint_integration_and_dual_receipts() -> None:
    pslm = InMotionPSLM(max_local_bytes=16_384)
    pslm.ingest_payload(
        "https://fixture.local/taxonomy",
        b"A penguin is a bird. A bird is an animal. A penguin can swim. A whale is a mammal.",
        media_type="text/plain",
    )

    # 1. Consistent Horn + mutex + relational constraint audit -> K3.TRUE
    audit_sat = pslm.audit_horn_constraints(
        mutex_groups=[
            (("penguin", "is_a", "bird"), ("penguin", "is_a", "reptile")),
        ],
        extra_clauses=[
            [(("penguin", "is_a", "reptile"), -1), (("whale", "is_a", "mammal"), 1)],
        ],
    )
    assert audit_sat["k3"] is K3.TRUE
    assert audit_sat["status"] == "SAT"
    assert audit_sat["receipt"]["schema"] == CONSTRAINT_MOTION_SCHEMA

    # 2. Contradictory mutex over two entailed Horn facts -> K3.FALSE
    audit_unsat = pslm.audit_horn_constraints(
        mutex_groups=[
            (("penguin", "is_a", "bird"), ("penguin", "is_a", "animal")),
        ],
    )
    assert audit_unsat["k3"] is K3.FALSE
    assert audit_unsat["status"] == "UNSAT"

    # 3. Direct solve_constraints on an obfuscated multiplier through InMotionPSLM
    mult_f = _build_unsigned_multiplier_cnf(5, 17, 19, aig=True, inv_prob=0.5, seed=9)
    mult_res = pslm.solve_constraints(mult_f)
    assert mult_res.status == "SAT"
    assert mult_res.decided_by_stage == "0A_Z_GROBNER_V2"
    assert len(pslm.constraint_receipts) == 3

    # 4. Verify vl.pslm-motion.v1 receipt remains 100% schema-isolated & valid
    pslm_receipt = pslm.emit_receipt(status="OK")
    assert verify_pslm_motion_receipt(pslm_receipt) is True
    assert pslm_receipt["schema"] == "vl.pslm-motion.v1"
    assert all(
        r["schema"] == "vl.constraint-motion.v1" for r in pslm.constraint_receipts
    )


def test_patched_contested_fiber_isolation_snapshot_and_modular_inv() -> None:
    from adapters.intelligence.pslm_runtime import PSLMCapsuleCodec

    # 1. Contested CONTEXT_SURGERY fiber must stay K3.UNKNOWN and out of unconditioned Horn/constraints
    pslm = InMotionPSLM(max_local_bytes=16_384)
    u_a = "fixture.local/a"
    u_b = "fixture.local/b"
    pslm.ingest_payload(
        u_a,
        b"A penguin is a bird. A penguin is warm-blooded.",
        context_id="ctx_a",
    )
    pslm.ingest_payload(
        u_b,
        b"A penguin is cold-blooded.",
        context_id="ctx_b",
        corroborated=True,
        allow_context_split=True,
    )
    assert ("penguin", "is_a", "cold-blooded") not in pslm.horn.derived
    k3_wb, reason_wb, _ = pslm.sheaf.eval_k3("penguin", "is_a", "warm-blooded")
    assert k3_wb is K3.UNKNOWN and reason_wb == "CONTESTED_MULTI_CONTEXT"

    audit = pslm.audit_horn_constraints(
        mutex_groups=[(("penguin", "is_a", "warm-blooded"), ("penguin", "is_a", "cold-blooded"))]
    )
    assert audit["k3"] is K3.TRUE
    assert audit["contested_triples_excluded"] >= 1

    # 2. PSLMCapsuleCodec snapshot round-trip preserves constraint_receipts AND contested sheaf fibers
    snap = PSLMCapsuleCodec.export_snapshot(pslm)
    restored = PSLMCapsuleCodec.restore_snapshot(snap)
    assert len(restored.constraint_receipts) == len(pslm.constraint_receipts) == 1
    assert restored.constraint_receipts[0]["receipt_digest"] == pslm.constraint_receipts[0]["receipt_digest"]
    k3_post, reason_post, _ = restored.sheaf.eval_k3("penguin", "is_a", "warm-blooded")
    assert k3_post is K3.UNKNOWN and reason_post == "CONTESTED_MULTI_CONTEXT"
    audit_post = restored.audit_horn_constraints(
        mutex_groups=[(("penguin", "is_a", "warm-blooded"), ("penguin", "is_a", "cold-blooded"))]
    )
    assert audit_post["k3"] is K3.TRUE and audit_post["contested_triples_excluded"] >= 1

    # 3. Inverted modular multiplier P*Q == R (mod 2^6) lifted directly by Stage [0A] v2.1
    f_mod_inv = _build_modular_multiplier_cnf(6, 29, 37, inv_prob=0.5, seed=2006)
    res_mod = solve_lifted_cnf(f_mod_inv, check_automorphisms=False)
    assert res_mod.status == "SAT"
    assert res_mod.decided_by_stage == "0A_Z_GROBNER_V2"
    assert res_mod.verify(f_mod_inv) is True
    assert (res_mod.certificate["P"] * res_mod.certificate["Q"]) % 64 == (29 * 37) % 64
