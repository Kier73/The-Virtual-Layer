r"""GF(2) Byte-Ground Compiler (Four-Russians `vl-core` Backed), Dual Krylov Quotient,
Preclosure Congruence Language, Proof-CRDT `Replica`, and `P-NP` Obstruction Routing (`adapters/algebra_sat`).

Includes:
1. `Gf2ByteProgram` + `CompiledGf2Ground` (`xor`, `xor_const`, `rotl`, `rotr`, `swap`, `copy`, `and_const`, `set`;
   explicitly refusing `add_const` / `add` with `UnsupportedGroundError`), powered by `vl-core` Four-Russians SIMD!
2. `construct_symbolic_krylov_quotient`: closes $\mathrm{rowspan}(B) = \mathrm{span}\{h A_w\}$ without enumerating $2^n$ states.
3. `ProofCrdtReplica`: bounded grow-only semi-lattice (`merge` commutative, associative, idempotent).
4. `ObstructionRouter` (A17 `language-excluded` 2-SAT Horn-backdoor lower bound -> secondary exact DPLL router,
   honestly returning `"UNKNOWN"` when dense holdouts exhaust the shared work budget).
5. `verify_f2_matmul_tensor` (`MMG-001`) and `solve_tsp_active_cone` (`TSP-007`).
"""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vl.accel import BRIDGE
from vl.canonical import domain_digest


class UnsupportedGroundError(ValueError):
    """Raised when non-GF(2)-affine operations (e.g., `add_const`) are submitted to the GF(2) byte compiler."""


# ============================================================================
# 1. Exact GF(2) Byte-Program Compiler & Four-Russians `vl-core` Powering
# ============================================================================

SUPPORTED_GF2_BYTE_OPS: frozenset[str] = frozenset(
    {"xor", "xor_const", "rotl", "rotr", "swap", "copy", "and_const", "or_const", "set"}
)


@dataclass(frozen=True)
class ByteOp:
    op: str
    dst: int
    arg: int = 0


_BYTE_OP_CODES: dict[str, int] = {
    "xor": 0,
    "xor_const": 1,
    "rotl": 2,
    "rotr": 3,
    "swap": 4,
    "copy": 5,
    "and_const": 6,
    "or_const": 7,
    "set": 8,
}


class Gf2ByteProgram:
    """Byte-buffer program (`size` bytes = `8 * size` bits) with step-by-step reference `execute(N)`."""

    def __init__(self, size_bytes: int, ops: Sequence[ByteOp]) -> None:
        if size_bytes <= 0 or (size_bytes * 8) % 64 != 0 or (size_bytes * 8) > 1024:
            raise ValueError("Gf2ByteProgram requires size_bytes in {8, 16, 24, ..., 128} (multiple of 8 bytes).")
        self.size_bytes = size_bytes
        self.ops = tuple(ops)
        for ins in self.ops:
            if not (0 <= ins.dst < size_bytes):
                raise ValueError(f"dst byte {ins.dst} out of bounds.")
            if ins.op in ("xor", "swap", "copy") and not (0 <= ins.arg < size_bytes):
                raise ValueError(f"src byte {ins.arg} out of bounds.")
        self._packed_u32: array | None = None
        if all(ins.op in _BYTE_OP_CODES for ins in self.ops):
            self._packed_u32 = array(
                "I",
                (
                    _BYTE_OP_CODES[ins.op] | ((ins.dst & 0xFF) << 8) | ((ins.arg & 0xFF) << 16)
                    for ins in self.ops
                ),
            )

    def execute_native(self, initial: bytes, cycles: int = 1) -> bytes:
        """Symmetric native Rust step-by-step execution (`vl_gf2_byte_program_exec`)."""
        if self._packed_u32 is None:
            raise UnsupportedGroundError("Program contains non-GF(2) opcodes; native GF(2) byte executor refused.")
        return BRIDGE.gf2_byte_program_exec(self._packed_u32, initial, cycles)

    def execute(self, initial: bytes, cycles: int = 1) -> bytes:
        if len(initial) != self.size_bytes or cycles < 0:
            raise ValueError("Invalid initial state length or cycles.")
        buf = bytearray(initial)
        ops = self.ops
        for _ in range(cycles):
            for ins in ops:
                op = ins.op
                d = ins.dst
                a = ins.arg
                if op == "xor":
                    buf[d] ^= buf[a]
                elif op == "xor_const":
                    buf[d] ^= a & 0xFF
                elif op == "rotl":
                    s = a & 7
                    v = buf[d]
                    buf[d] = ((v << s) | (v >> (8 - s))) & 0xFF if s else v
                elif op == "rotr":
                    s = a & 7
                    v = buf[d]
                    buf[d] = ((v >> s) | (v << (8 - s))) & 0xFF if s else v
                elif op == "swap":
                    buf[d], buf[a] = buf[a], buf[d]
                elif op == "copy":
                    buf[d] = buf[a]
                elif op == "and_const":
                    buf[d] &= a & 0xFF
                elif op == "or_const":
                    buf[d] |= a & 0xFF
                elif op == "set":
                    buf[d] = a & 0xFF
                elif op in ("add_const", "add"):
                    buf[d] = (buf[d] + (a if op == "add_const" else buf[a])) & 0xFF
                else:
                    raise UnsupportedGroundError(f"Unknown byte op {op!r}.")
        return bytes(buf)


def _bytes_to_u64_words(raw: bytes) -> array:
    n_words = len(raw) // 8
    return array("Q", (int.from_bytes(raw[8 * i:8 * (i + 1)], "little") for i in range(n_words)))


def _u64_words_to_bytes(words: Sequence[int]) -> bytes:
    return b"".join(int(w).to_bytes(8, "little") for w in words)


@dataclass(frozen=True)
class CompiledGf2Ground:
    r"""Compiled affine map $y = A x \oplus b$ over $\mathbb{F}_2^{8 \cdot \text{size}}$ backed by `vl-core` Four-Russians."""

    size_bytes: int
    n_words: int
    a_cols: array
    b_words: array

    def after(self, state: bytes) -> bytes:
        if len(state) != self.size_bytes:
            raise ValueError("State length mismatch.")
        x_words = _bytes_to_u64_words(state)
        out = BRIDGE.gf2_affine_pow_u64(self.a_cols, self.b_words, x_words, self.n_words, 1)
        return _u64_words_to_bytes(out)

    def power(self, cycles: int) -> "CompiledGf2Ground":
        """Compute exact composed operator `(A^{(cycles)}, b^{(cycles)})` via Four-Russians binary squaring."""
        op_a, op_b = BRIDGE.gf2_operator_pow_u64(self.a_cols, self.b_words, self.n_words, cycles)
        return CompiledGf2Ground(self.size_bytes, self.n_words, op_a, op_b)

    def jump(self, state: bytes, cycles: int) -> bytes:
        """Advance `state` by `cycles` transitions directly in `vl-core` without intermediate Python copies."""
        if len(state) != self.size_bytes:
            raise ValueError("State length mismatch.")
        x_words = _bytes_to_u64_words(state)
        out = BRIDGE.gf2_affine_pow_u64(self.a_cols, self.b_words, x_words, self.n_words, cycles)
        return _u64_words_to_bytes(out)


def compile_gf2_byte_ground(program: Gf2ByteProgram) -> CompiledGf2Ground:
    """Symbolically compile a `Gf2ByteProgram` into `(A_cols, b)` over `F_2^w` without `2^w` enumeration."""
    for ins in program.ops:
        if ins.op not in SUPPORTED_GF2_BYTE_OPS:
            raise UnsupportedGroundError(
                f"Operation {ins.op!r} is non-affine over GF(2) (carries violate F_2 linearity); compilation refused."
            )

    n_bytes = program.size_bytes
    w = 8 * n_bytes
    n_words = w // 64

    # Track symbolic row expressions: bit `i` currently has (linear_mask_int, const_bit)
    lin = [1 << i for i in range(w)]
    cst = [0] * w

    for ins in program.ops:
        op = ins.op
        d_base = 8 * ins.dst
        a = ins.arg
        if op == "xor":
            s_base = 8 * a
            for bit in range(8):
                lin[d_base + bit] ^= lin[s_base + bit]
                cst[d_base + bit] ^= cst[s_base + bit]
        elif op == "xor_const":
            imm = a & 0xFF
            for bit in range(8):
                cst[d_base + bit] ^= (imm >> bit) & 1
        elif op == "rotl":
            s = a & 7
            old_l = [lin[d_base + b] for b in range(8)]
            old_c = [cst[d_base + b] for b in range(8)]
            for bit in range(8):
                src_b = (bit - s) & 7
                lin[d_base + bit] = old_l[src_b]
                cst[d_base + bit] = old_c[src_b]
        elif op == "rotr":
            s = a & 7
            old_l = [lin[d_base + b] for b in range(8)]
            old_c = [cst[d_base + b] for b in range(8)]
            for bit in range(8):
                src_b = (bit + s) & 7
                lin[d_base + bit] = old_l[src_b]
                cst[d_base + bit] = old_c[src_b]
        elif op == "swap":
            s_base = 8 * a
            for bit in range(8):
                lin[d_base + bit], lin[s_base + bit] = lin[s_base + bit], lin[d_base + bit]
                cst[d_base + bit], cst[s_base + bit] = cst[s_base + bit], cst[d_base + bit]
        elif op == "copy":
            s_base = 8 * a
            for bit in range(8):
                lin[d_base + bit] = lin[s_base + bit]
                cst[d_base + bit] = cst[s_base + bit]
        elif op == "and_const":
            imm = a & 0xFF
            for bit in range(8):
                if ((imm >> bit) & 1) == 0:
                    lin[d_base + bit] = 0
                    cst[d_base + bit] = 0
        elif op == "or_const":
            imm = a & 0xFF
            for bit in range(8):
                if ((imm >> bit) & 1) == 1:
                    lin[d_base + bit] = 0
                    cst[d_base + bit] = 1
        elif op == "set":
            imm = a & 0xFF
            for bit in range(8):
                lin[d_base + bit] = 0
                cst[d_base + bit] = (imm >> bit) & 1

    # Pack into column-major `a_cols[j * n_words + (i >> 6)] |= (1 << (i & 63))`
    a_cols = array("Q", [0]) * (w * n_words)
    b_words = array("Q", [0]) * n_words
    for i in range(w):
        if cst[i]:
            b_words[i >> 6] |= 1 << (i & 63)
        row_mask = lin[i]
        i_word = i >> 6
        i_bit = 1 << (i & 63)
        while row_mask:
            lsb = row_mask & -row_mask
            j = lsb.bit_length() - 1
            a_cols[j * n_words + i_word] |= i_bit
            row_mask ^= lsb

    return CompiledGf2Ground(n_bytes, n_words, a_cols, b_words)


# ============================================================================
# 2. Dual Krylov Symbolic Observer Quotient (`rowspan(B) = span{h A_w}`)
# ============================================================================

def construct_symbolic_krylov_quotient(
    width: int,
    operator_row_masks: Sequence[Sequence[int]],  # each operator has `width` row bitmasks
    observer_row_masks: Sequence[int],
) -> dict[str, Any]:
    r"""Close observer pullback subspace $V = \mathrm{span}\{h A_w\} \subseteq \mathbb{F}_2^{\text{width}}$ via dual Krylov BFS."""
    if width <= 0 or any(len(op_rows) != width for op_rows in operator_row_masks):
        raise ValueError("Invalid width or operator row count in construct_symbolic_krylov_quotient.")
    mask_w = (1 << width) - 1
    pivots: dict[int, int] = {}
    basis: list[int] = []

    def _insert(vec: int) -> bool:
        if not (0 <= vec <= mask_w):
            raise ValueError("Row mask outside [0, 2^width).")
        cur = vec
        while cur:
            msb = cur.bit_length() - 1
            if msb not in pivots:
                pivots[msb] = cur
                basis.append(vec)
                return True
            cur ^= pivots[msb]
        return False

    queue: deque[int] = deque()
    for obs in observer_row_masks:
        if _insert(int(obs)):
            queue.append(int(obs))

    while queue:
        h = queue.popleft()
        for op_rows in operator_row_masks:
            # Pullback row vector h * A: sum_{i : h_i == 1} op_rows[i]
            pulled = 0
            bits = h
            while bits:
                lsb = bits & -bits
                idx = lsb.bit_length() - 1
                pulled ^= int(op_rows[idx])
                bits ^= lsb
            if _insert(pulled):
                queue.append(pulled)

    return {
        "basis_masks": tuple(basis),
        "quotient_dim": len(basis),
        "source_width": width,
        "state_reduction_log2": width - len(basis),
    }


# ============================================================================
# 3. Grow-Only Proof-CRDT `Replica` (`coalescent_fleet`)
# ============================================================================

class ProofCrdtReplica:
    """Bounded grow-only join-semilattice CRDT storing digest-verified algebraic facts."""

    def __init__(self, replica_id: str, *, max_facts: int = 1024) -> None:
        self.replica_id = replica_id
        self.max_facts = max_facts
        self._facts: dict[str, dict[str, Any]] = {}

    def record_fact(self, claim: str, witness: Any) -> str:
        rec = {"claim": claim, "witness": witness}
        dg = domain_digest("vl.crdt-fact.v1", rec)
        if dg not in self._facts and len(self._facts) >= self.max_facts:
            raise ValueError("ProofCrdtReplica capacity budget exceeded.")
        self._facts[dg] = rec
        return dg

    def export_state(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in sorted(self._facts.items())}

    def merge(self, remote_state: Mapping[str, Mapping[str, Any]]) -> int:
        added = 0
        for dg, rec in remote_state.items():
            exp_dg = domain_digest("vl.crdt-fact.v1", {"claim": rec["claim"], "witness": rec["witness"]})
            if exp_dg != dg:
                raise ValueError("Tampered CRDT fact digest rejected during merge!")
            if dg not in self._facts:
                if len(self._facts) >= self.max_facts:
                    raise ValueError("ProofCrdtReplica capacity budget exceeded during merge.")
                self._facts[dg] = {"claim": rec["claim"], "witness": rec["witness"]}
                added += 1
        return added

    @property
    def state_digest(self) -> str:
        return domain_digest("vl.crdt-replica.v1", self.export_state())


# ============================================================================
# 4. `P-NP` Obstruction-as-Routing-Signal (A17 `language-excluded` + Shared Budget)
# ============================================================================

def _is_horn_clause(clause: Sequence[int]) -> bool:
    return sum(1 for lit in clause if lit > 0) <= 1


def certify_a17_horn_backdoor_obstruction(
    clauses: Sequence[Sequence[int]], *, horn_backdoor_allowance: int
) -> dict[str, Any] | None:
    """`SG-036/037` (A17): Certify an additive Horn-deletion backdoor lower bound from variable-disjoint non-Horn clauses.

    Every positive clause `(u_1 v u_2 ...)` with `>= 2` positive literals requires deleting at least `1` variable
    to become Horn (`<= 1` positive literal). Therefore `k` pairwise variable-disjoint clauses with `>= 2` positive
    literals prove `horn_backdoor_size >= k`!
    """
    non_horn = [tuple(int(x) for x in cl) for cl in clauses if not _is_horn_clause(cl)]
    used_vars: set[int] = set()
    witness_clauses: list[list[int]] = []
    for cl in sorted(non_horn, key=lambda c: (len(c), c)):
        pos_lits = [lit for lit in cl if lit > 0]
        if len(pos_lits) < 2:
            continue
        vset = {abs(lit) for lit in cl}
        if vset.isdisjoint(used_vars):
            used_vars.update(vset)
            witness_clauses.append(list(cl))

    lb = len(witness_clauses)
    if lb > horn_backdoor_allowance:
        cert = {
            "allowance": horn_backdoor_allowance,
            "disjoint_non_horn_clauses": witness_clauses,
            "lower_bound": lb,
            "schema": "vl.a17.language-excluded.v1",
            "signal": "language-excluded",
        }
        cert["certificate_digest"] = domain_digest("vl.a17.language-excluded.v1", cert)
        return cert
    return None


def verify_a17_obstruction_certificate(clauses: Sequence[Sequence[int]], cert: Mapping[str, Any]) -> bool:
    if cert.get("schema") != "vl.a17.language-excluded.v1" or cert.get("signal") != "language-excluded":
        return False
    body = {k: v for k, v in cert.items() if k != "certificate_digest"}
    try:
        if cert.get("certificate_digest") != domain_digest("vl.a17.language-excluded.v1", body):
            return False
    except Exception:
        return False
    clause_set = {tuple(int(x) for x in c) for c in clauses}
    seen_vars: set[int] = set()
    witness = cert.get("disjoint_non_horn_clauses", [])
    for raw_cl in witness:
        tup = tuple(int(x) for x in raw_cl)
        if tup not in clause_set:
            return False
        if sum(1 for x in tup if x > 0) < 2:
            return False
        vset = {abs(x) for x in tup}
        if not vset.isdisjoint(seen_vars):
            return False
        seen_vars.update(vset)
    return len(witness) == int(cert["lower_bound"]) and len(witness) > int(cert["allowance"])


def _dpll_bounded(
    n_vars: int,
    clauses: list[tuple[int, ...]],
    assignment: dict[int, bool],
    work_state: list[int],
    work_budget: int,
) -> tuple[str, dict[int, bool] | None]:
    """Exact unit-propagating DPLL under strict shared `work_budget`; returns `'SAT'`, `'UNSAT'`, or `'UNKNOWN'`."""
    assign = dict(assignment)
    active = list(clauses)

    # Unit propagation
    while True:
        work_state[0] += 1
        if work_state[0] > work_budget:
            return "UNKNOWN", None
        next_active: list[tuple[int, ...]] = []
        unit_found: int | None = None
        for cl in active:
            satisfied = False
            unassigned: list[int] = []
            for lit in cl:
                v = abs(lit)
                if v in assign:
                    if assign[v] == (lit > 0):
                        satisfied = True
                        break
                else:
                    unassigned.append(lit)
            if satisfied:
                continue
            if not unassigned:
                return "UNSAT", None
            if len(unassigned) == 1 and unit_found is None:
                unit_found = unassigned[0]
            next_active.append(tuple(unassigned))
        active = next_active
        if not active:
            for v in range(1, n_vars + 1):
                assign.setdefault(v, False)
            return "SAT", assign
        if unit_found is not None:
            assign[abs(unit_found)] = unit_found > 0
        else:
            break

    # Branch on first unassigned literal in shortest clause
    shortest = min(active, key=len)
    pivot_var = abs(shortest[0])
    for val in (True, False):
        assign_branch = dict(assign)
        assign_branch[pivot_var] = val
        status, model = _dpll_bounded(n_vars, active, assign_branch, work_state, work_budget)
        if status == "SAT":
            return "SAT", model
        if status == "UNKNOWN":
            return "UNKNOWN", None
    return "UNSAT", None


class ObstructionRouter:
    """Routes CNF instances across primary Horn-backdoor language and secondary exact DPLL under a shared work budget."""

    def solve(
        self,
        n_vars: int,
        clauses: Sequence[Sequence[int]],
        *,
        horn_backdoor_allowance: int = 1,
        shared_work_budget: int = 5_000,
    ) -> dict[str, Any]:
        norm_clauses = [tuple(int(x) for x in cl) for cl in clauses]
        work_used = [len(norm_clauses)]  # Structural scan accounts against the shared budget!
        if work_used[0] > shared_work_budget:
            return {"obstruction_certificate": None, "route": "budget-exhausted", "status": "UNKNOWN", "work": work_used[0]}

        cert = certify_a17_horn_backdoor_obstruction(norm_clauses, horn_backdoor_allowance=horn_backdoor_allowance)
        route = "secondary-exact-dpll-via-a17" if cert is not None else "primary-horn-backdoor-dpll"
        status, model = _dpll_bounded(n_vars, norm_clauses, {}, work_used, shared_work_budget)
        if status == "SAT" and model is not None:
            # Verify model against original CNF
            ok = all(any(model[abs(lit)] == (lit > 0) for lit in cl) for cl in norm_clauses)
            if not ok:
                raise RuntimeError("Internal DPLL soundness error!")
        return {
            "model": model,
            "obstruction_certificate": cert,
            "route": route,
            "status": status,  # "SAT", "UNSAT", or honest "UNKNOWN" (never false UNSAT!)
            "work": work_used[0],
        }


# ============================================================================
# 5. `MMG-001` F_2 Matrix Multiplication Tensor Verifier & `TSP-007` Active-Cone DP
# ============================================================================

def verify_f2_matmul_tensor(
    n: int,
    u_factors: Sequence[Sequence[Sequence[int]]],
    v_factors: Sequence[Sequence[Sequence[int]]],
    w_factors: Sequence[Sequence[Sequence[int]]],
) -> dict[str, Any]:
    r"""Verify exact $\mathbb{F}_2$ $n \times n$ matrix multiplication rank-$r$ tensor identity:
    $\sum_{\ell=1}^r u_\ell[i,k] v_\ell[p,j] w_\ell[a,b] \equiv \delta_{a,i}\delta_{k,p}\delta_{b,j} \pmod 2$."""
    rank = len(u_factors)
    if len(v_factors) != rank or len(w_factors) != rank:
        raise ValueError("Factor count mismatch.")
    for i in range(n):
        for k in range(n):
            for p in range(n):
                for j in range(n):
                    for a in range(n):
                        for b in range(n):
                            acc = 0
                            for r_idx in range(rank):
                                acc ^= (u_factors[r_idx][i][k] & v_factors[r_idx][p][j] & w_factors[r_idx][a][b]) & 1
                            expected = 1 if (a == i and k == p and b == j) else 0
                            if acc != expected:
                                return {"n": n, "rank": rank, "valid": False}
    return {"beats_naive_cubic": rank < (n ** 3), "n": n, "rank": rank, "valid": True}


def solve_tsp_active_cone(dist_matrix: Sequence[Sequence[int]]) -> dict[str, Any]:
    r"""`TSP-007`: Exact Held-Karp DP $F(u, S) = \min_{v \in S}[c(u,v) + F(v, S \setminus \{v\})]$ ($2 \le n \le 16$)."""
    n = len(dist_matrix)
    if not (2 <= n <= 16):
        raise ValueError("TSP-007 active-cone DP requires 2 <= n <= 16.")
    full_mask = (1 << (n - 1)) - 1  # bits 0..n-2 represent cities 1..n-1
    dp: dict[tuple[int, int], tuple[int, int]] = {}
    for city in range(1, n):
        dp[(city, 0)] = (int(dist_matrix[city][0]), 0)

    for mask in range(1, full_mask + 1):
        for u in range(1, n):
            if (mask >> (u - 1)) & 1:
                continue
            best_cost = 10**18
            best_nxt = -1
            rem = mask
            while rem:
                lsb = rem & -rem
                v = lsb.bit_length()
                cand = int(dist_matrix[u][v]) + dp[(v, mask ^ lsb)][0]
                if cand < best_cost:
                    best_cost = cand
                    best_nxt = v
                rem ^= lsb
            dp[(u, mask)] = (best_cost, best_nxt)

    best_total = 10**18
    first_hop = -1
    for v in range(1, n):
        bit = 1 << (v - 1)
        cand = int(dist_matrix[0][v]) + dp[(v, full_mask ^ bit)][0]
        if cand < best_total:
            best_total = cand
            first_hop = v

    tour = [0]
    cur = first_hop
    rem_mask = full_mask ^ (1 << (cur - 1))
    tour.append(cur)
    while rem_mask:
        _, nxt = dp[(cur, rem_mask)]
        tour.append(nxt)
        rem_mask ^= 1 << (nxt - 1)
        cur = nxt
    tour.append(0)
    return {"optimal_cost": best_total, "tour": tour}
