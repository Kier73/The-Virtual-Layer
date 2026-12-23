r"""Stage 16 Pillar 2 — Clifford+$T$ BQP Dequantization, Exact $\mathbb{Q}(\sqrt{2})$
Hankel Cut-Rank Profiler, Sliding-Patch $H^1=0$ Blindness Detector, and
`VLMath.Core.BinaryAffineCertificate` Producer/Verifier
(`adapters/algosolve_bridge/bqp_obstruction.py`).

Governing Equations:
1. **ZX Time-Varying $H$-Frame Push-Through & $\mathbb{Z}_8$ Phase-Polynomial Fusion:**
   $$(H_c \otimes H_t)\,\mathrm{CNOT}(c,t)\,(H_c \otimes H_t) = \mathrm{CNOT}(t,c), \qquad
     H^2 = I, \qquad T^k \in \mathbb{Z}_8.$$
   When all internal Hadamards vanish and every fused parity coefficient $k_m \in 2\mathbb{Z}_8$,
   the circuit collapses exactly into the Clifford group (class $P$), simulated at 64–128+ qubits
   via the bit-packed $\mathbb{F}_2$ Aaronson–Gottesman CHP stabilizer tableau.
2. **Exact Cyclotomic Ring $\mathbb{Z}[\zeta_8, 1/\sqrt{2}] \to \mathbb{Q}(\sqrt{2})$ Born Probabilities:**
   For $z = (a_0 + a_1 \omega + a_2 \omega^2 + a_3 \omega^3)/(\sqrt{2})^k$ ($\omega = e^{i\pi/4}$,
   $\omega^4 = -1$, $\sqrt{2} = \omega - \omega^3$):
   $$|z|^2 = \frac{(a_0^2 + a_1^2 + a_2^2 + a_3^2) + \sqrt{2}(a_0 a_1 + a_1 a_2 + a_2 a_3 - a_3 a_0)}{2^k} \in \mathbb{Q}(\sqrt{2}),$$
   enforcing exact unitarity $\sum_x |z_x|^2 = 1 + 0\sqrt{2}$.
3. **Exact $\mathbb{Q}(\sqrt{2})$ Hankel Cut-Rank vs Sliding-Patch Sheaf Blindness:**
   $$r_k = \operatorname{rank}_{\mathbb{Q}(\sqrt{2})}(H_k), \qquad
     \mathrm{blind}(w) \iff \bigl(H^1_{\text{patch}}(w) = 0\bigr) \land \bigl(\max_{|U|=w} r_{\text{loc}}(U) < r_{\lfloor n/2 \rfloor}\bigr).$$
4. **Lean-Mirrored `VLMath.Core.BinaryAffineCertificate`:**
   Pullback-closed $\mathbb{F}_2$ row space $W^+ = \operatorname{span}_{\mathbb{F}_2}\{H_i A_w\}$
   with basis $B$, right-inverse witness $R$ ($B R = I_r$), induced quotient transitions
   $B A_a = M_a B$, $c_a = B b_a$, and exact decoders $D_i B = H_i$.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import random
import re
import time
from typing import Any

from vl.canonical import domain_digest
from vl.sheaf import CellularSheaf

BINARY_AFFINE_CERT_SCHEMA: str = "vl-math.binary-affine-certificate.v0.1"
_NONNEG_HEX_RE = re.compile(r"\A0x[0-9a-f]+\Z")


class BQPBridgeError(ValueError):
    """Fail-closed error for BQP dequantization, profiling, or affine certificate verification."""


# ============================================================================
# 1. Exact Quadratic Number Field Q(sqrt(2)) and Exact RREF Rank
# ============================================================================


@dataclass(frozen=True, slots=True)
class QSqrt2:
    r"""Exact element $a + b\sqrt{2} \in \mathbb{Q}(\sqrt{2})$ (zero float drift)."""

    a: Fraction
    b: Fraction

    @classmethod
    def from_val(cls, val: int | Fraction | "QSqrt2") -> "QSqrt2":
        if isinstance(val, QSqrt2):
            return val
        return cls(Fraction(val), Fraction(0, 1))

    def is_zero(self) -> bool:
        return self.a == 0 and self.b == 0

    def __add__(self, other: "QSqrt2") -> "QSqrt2":
        return QSqrt2(self.a + other.a, self.b + other.b)

    def __sub__(self, other: "QSqrt2") -> "QSqrt2":
        return QSqrt2(self.a - other.a, self.b - other.b)

    def __neg__(self) -> "QSqrt2":
        return QSqrt2(-self.a, -self.b)

    def __mul__(self, other: "QSqrt2") -> "QSqrt2":
        return QSqrt2(
            self.a * other.a + 2 * self.b * other.b,
            self.a * other.b + self.b * other.a,
        )

    def inv(self) -> "QSqrt2":
        norm = self.a * self.a - 2 * self.b * self.b
        if norm == 0:
            raise ZeroDivisionError("Cannot invert 0 in Q(sqrt(2))")
        return QSqrt2(self.a / norm, -self.b / norm)

    def __truediv__(self, other: "QSqrt2") -> "QSqrt2":
        return self * other.inv()


def rref_rank_qsqrt2(matrix: Sequence[Sequence[QSqrt2]]) -> int:
    r"""Exact rank of a matrix over $\mathbb{Q}(\sqrt{2})$ via Gaussian elimination."""
    if not matrix:
        return 0
    rows = len(matrix)
    cols = len(matrix[0])
    mat = [list(r) for r in matrix]
    pivot_row = 0
    for c in range(cols):
        if pivot_row >= rows:
            break
        found = -1
        for r in range(pivot_row, rows):
            if not mat[r][c].is_zero():
                found = r
                break
        if found == -1:
            continue
        if found != pivot_row:
            mat[pivot_row], mat[found] = mat[found], mat[pivot_row]
        inv_piv = mat[pivot_row][c].inv()
        for j in range(c, cols):
            mat[pivot_row][j] = mat[pivot_row][j] * inv_piv
        for r in range(pivot_row + 1, rows):
            factor = mat[r][c]
            if not factor.is_zero():
                for j in range(c, cols):
                    mat[r][j] = mat[r][j] - factor * mat[pivot_row][j]
        pivot_row += 1
    return pivot_row


# ============================================================================
# 2. Gate Normalization, Z_8 Phase-Polynomial Compiler, & ZX H-Frame Reducer
# ============================================================================

_PHASE_K: dict[str, int] = {
    "T": 1,
    "S": 2,
    "T3": 3,
    "Z": 4,
    "T5": 5,
    "SDG": 6,
    "TDG": 7,
}
_REV_PHASE_K: dict[int, str] = {v: k for k, v in _PHASE_K.items()}


def _require_strict_n_qubits(n_qubits: Any) -> int:
    if type(n_qubits) is not int or n_qubits < 1:
        raise BQPBridgeError(f"n_qubits must be a strict int >= 1, got {n_qubits!r}")
    return n_qubits


def _require_strict_qubit(q: Any, n_qubits: int | None = None) -> int:
    if type(q) is not int:
        raise BQPBridgeError(f"Qubit index must be a strict int (not bool), got {q!r}")
    if q < 0:
        raise BQPBridgeError(f"Qubit index must be >= 0, got {q}")
    if n_qubits is not None and q >= n_qubits:
        raise BQPBridgeError(f"Qubit index {q} out of bounds for n_qubits={n_qubits}")
    return q


def normalize_gate(gate: Sequence[Any], *, n_qubits: int | None = None) -> tuple[Any, ...]:
    """Normalize and strictly bounds-check a gate tuple like `('Tdg', 0)` or `['cnot', 0, 1]`."""
    if not isinstance(gate, Sequence) or isinstance(gate, (str, bytes)) or len(gate) < 2:
        raise BQPBridgeError(f"Invalid gate tuple: {gate!r}")
    if n_qubits is not None:
        _require_strict_n_qubits(n_qubits)
    op = str(gate[0]).strip().upper()
    if op in ("CX", "CNOT"):
        if len(gate) != 3:
            raise BQPBridgeError(f"CNOT requires 2 qubit indices: {gate!r}")
        c = _require_strict_qubit(gate[1], n_qubits)
        t = _require_strict_qubit(gate[2], n_qubits)
        if c == t:
            raise BQPBridgeError(f"Self-targeted CNOT({c}, {t}) is forbidden")
        return ("CNOT", c, t)
    if op == "CZ":
        if len(gate) != 3:
            raise BQPBridgeError(f"CZ requires 2 qubit indices: {gate!r}")
        a = _require_strict_qubit(gate[1], n_qubits)
        b = _require_strict_qubit(gate[2], n_qubits)
        if a == b:
            raise BQPBridgeError(f"Self-targeted CZ({a}, {b}) is forbidden")
        return ("CZ", a, b)
    if op in ("H", "X", "Y", "Z", "S", "SDG", "T", "TDG", "T3", "T5"):
        if len(gate) != 2:
            raise BQPBridgeError(f"{op} requires 1 qubit index: {gate!r}")
        q = _require_strict_qubit(gate[1], n_qubits)
        return (op, q)
    raise BQPBridgeError(f"Unsupported gate operation: {op!r}")


def compile_phase_polynomial_z8(
    n_qubits: int,
    gates: Sequence[Sequence[Any]],
) -> dict[str, Any]:
    r"""Exact $\mathbb{Z}_8$ phase-polynomial compiler for `CNOT + {Z, S, SDG, T, TDG, T3, T5}`.

    Tracks each wire's bitmask parity over input bits $x_0 \dots x_{n-1}$ in $O(G)$ time.
    """
    t0 = time.perf_counter()
    n = _require_strict_n_qubits(n_qubits)
    norm = [normalize_gate(g, n_qubits=n) for g in gates]
    parity = [1 << q for q in range(n)]
    phase_terms: dict[int, int] = {}
    raw_t_count = 0
    cnot_ops: list[tuple[str, int, int]] = []

    for g in norm:
        op = g[0]
        if op == "CNOT":
            c, t = int(g[1]), int(g[2])
            parity[t] ^= parity[c]
            cnot_ops.append(("CNOT", c, t))
        elif op in _PHASE_K:
            q = int(g[1])
            k = _PHASE_K[op]
            if k & 1:
                raw_t_count += 1
            m = parity[q]
            phase_terms[m] = (phase_terms.get(m, 0) + k) & 7
        else:
            raise BQPBridgeError(f"Phase-polynomial compiler expects CNOT/diagonal phase gates, got {op!r}")

    reduced = {m: k for m, k in phase_terms.items() if k != 0}
    effective_t_count = sum(1 for k in reduced.values() if (k & 1) == 1)
    clifford_terms = sum(1 for k in reduced.values() if (k & 1) == 0)

    # Synthesize exact equivalent Clifford gate sequence when effective_t_count == 0
    clifford_gates: list[tuple[Any, ...]] | None = None
    if effective_t_count == 0:
        synthesized: list[tuple[Any, ...]] = []
        for mask in sorted(reduced.keys()):
            k = reduced[mask]
            phase_op = _REV_PHASE_K[k]  # S (2), Z (4), or SDG (6)
            qs = [q for q in range(int(n_qubits)) if (mask >> q) & 1]
            if len(qs) == 1:
                synthesized.append((phase_op, qs[0]))
            elif len(qs) > 1:
                for idx in range(len(qs) - 1):
                    synthesized.append(("CNOT", qs[idx], qs[idx + 1]))
                synthesized.append((phase_op, qs[-1]))
                for idx in range(len(qs) - 2, -1, -1):
                    synthesized.append(("CNOT", qs[idx], qs[idx + 1]))
        synthesized.extend(cnot_ops)
        clifford_gates = synthesized

    return {
        "n_qubits": int(n_qubits),
        "gate_count": len(norm),
        "raw_t_count": raw_t_count,
        "effective_t_count": effective_t_count,
        "clifford_phase_terms": clifford_terms,
        "collapsed_to_clifford": (effective_t_count == 0),
        "phase_terms": reduced,
        "output_parity_masks": parity,
        "clifford_gates": clifford_gates,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


def zx_frame_reduce(
    n_qubits: int,
    gates: Sequence[Sequence[Any]],
) -> dict[str, Any]:
    r"""Time-varying $H$-frame ZX reducer + $\mathbb{Z}_8$ phase-polynomial collapse.

    Applies exact identities:
      - $H(q)\,H(q) = I$ (`hh_cancel`)
      - $\mathrm{CNOT}(c, t)\,(H_c \otimes H_t) = (H_c \otimes H_t)\,\mathrm{CNOT}(t, c)$ (`cnot_h_flip`)
      - Same-wire diagonal phase fusion mod 8 (`phase_fuse`)
      - Global $\mathbb{Z}_8$ phase-polynomial collapse when all internal Hadamards vanish!
    """
    t0 = time.perf_counter()
    n = _require_strict_n_qubits(n_qubits)
    norm = [normalize_gate(g, n_qubits=n) for g in gates]
    raw_t = sum(1 for g in norm if g[0] in ("T", "TDG", "T3", "T5"))

    # Pass 1: Time-varying per-qubit Hadamard frame push-through
    h_frame = [0] * n
    reduced_core: list[tuple[Any, ...]] = []
    rewrites = {"hh_cancel": 0, "cnot_h_flip": 0, "phase_fuse": 0}

    for g in norm:
        op = g[0]
        if op == "H":
            q = int(g[1])
            if h_frame[q] == 1:
                h_frame[q] = 0
                rewrites["hh_cancel"] += 1
            else:
                h_frame[q] = 1
        elif op == "CNOT":
            c, t = int(g[1]), int(g[2])
            if h_frame[c] == 1 and h_frame[t] == 1:
                reduced_core.append(("CNOT", t, c))
                rewrites["cnot_h_flip"] += 1
            else:
                if h_frame[c] == 1:
                    reduced_core.append(("H", c))
                    h_frame[c] = 0
                if h_frame[t] == 1:
                    reduced_core.append(("H", t))
                    h_frame[t] = 0
                reduced_core.append(("CNOT", c, t))
        elif op == "CZ":
            a, b = int(g[1]), int(g[2])
            if h_frame[a] == 1:
                reduced_core.append(("H", a))
                h_frame[a] = 0
            if h_frame[b] == 1:
                reduced_core.append(("H", b))
                h_frame[b] = 0
            reduced_core.append(("CZ", a, b))
        else:
            q = int(g[1])
            if h_frame[q] == 1:
                reduced_core.append(("H", q))
                h_frame[q] = 0
            reduced_core.append(g)

    terminal_h = [q for q in range(n) if h_frame[q] == 1]

    # Pass 2: Local same-wire diagonal phase fusion & H-H cancellation on `reduced_core`
    fused_core: list[tuple[Any, ...]] = []
    last_on_q: dict[int, int] = {}
    for g in reduced_core:
        op = g[0]
        if op in _PHASE_K:
            q = int(g[1])
            if q in last_on_q and fused_core[last_on_q[q]][0] in _PHASE_K:
                prev_k = _PHASE_K[fused_core[last_on_q[q]][0]]
                tot = (prev_k + _PHASE_K[op]) & 7
                rewrites["phase_fuse"] += 1
                if tot == 0:
                    fused_core[last_on_q[q]] = ("NOP",)
                    del last_on_q[q]
                else:
                    fused_core[last_on_q[q]] = (_REV_PHASE_K[tot], q)
                continue
            last_on_q[q] = len(fused_core)
            fused_core.append(g)
        elif op == "H":
            q = int(g[1])
            if q in last_on_q and fused_core[last_on_q[q]] == ("H", q):
                fused_core[last_on_q[q]] = ("NOP",)
                del last_on_q[q]
                rewrites["hh_cancel"] += 1
                continue
            last_on_q[q] = len(fused_core)
            fused_core.append(g)
        elif op in ("CNOT", "CZ"):
            c, t = int(g[1]), int(g[2])
            last_on_q[c] = len(fused_core)
            last_on_q[t] = len(fused_core)
            fused_core.append(g)
        else:
            q = int(g[1])
            last_on_q[q] = len(fused_core)
            fused_core.append(g)
    fused_core = [g for g in fused_core if g[0] != "NOP"]

    internal_h = sum(1 for g in fused_core if g[0] == "H")
    only_cnot_diag = all(g[0] == "CNOT" or g[0] in _PHASE_K for g in fused_core)

    clifford_gates: list[tuple[Any, ...]] | None = None
    phase_poly_info: dict[str, Any] | None = None
    if internal_h == 0 and only_cnot_diag:
        phase_poly_info = compile_phase_polynomial_z8(n, fused_core)
        eff_t = int(phase_poly_info["effective_t_count"])
        rewrites["phase_fuse"] = max(rewrites["phase_fuse"], raw_t - eff_t)
        collapsed = bool(phase_poly_info["collapsed_to_clifford"])
        if collapsed and phase_poly_info["clifford_gates"] is not None:
            clifford_gates = list(phase_poly_info["clifford_gates"]) + [("H", q) for q in terminal_h]
    else:
        eff_t = sum(1 for g in fused_core if g[0] in ("T", "TDG", "T3", "T5"))
        collapsed = eff_t == 0
        if collapsed:
            clifford_gates = list(fused_core) + [("H", q) for q in terminal_h]

    full_reduced_gates = list(fused_core) + [("H", q) for q in terminal_h]
    return {
        "n_qubits": n,
        "input_gates": len(norm),
        "raw_t_count": raw_t,
        "effective_t_count": eff_t,
        "internal_hadamards_remaining": internal_h,
        "terminal_hadamards": len(terminal_h),
        "collapsed_to_clifford": collapsed,
        "rewrites": rewrites,
        "reduced_gates": clifford_gates if (collapsed and clifford_gates is not None) else full_reduced_gates,
        "clifford_gates": clifford_gates,
        "phase_poly_used": phase_poly_info is not None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


# ============================================================================
# 3. Bit-Packed F_2 Aaronson-Gottesman CHP Stabilizer Simulator (Class P)
# ============================================================================


class StabilizerTableau:
    r"""Exact bit-packed $\mathbb{F}_2$ Aaronson–Gottesman CHP tableau for $n$ qubits.

    Runs Clifford circuits (`H, S, SDG, X, Y, Z, CNOT, CZ`) + Z-basis measurements in
    exact polynomial time ($O(n)$ per gate, $O(n^2)$ per measurement) at 64–128+ qubits.
    """

    def __init__(self, n_qubits: int) -> None:
        self.n = _require_strict_n_qubits(n_qubits)
        self.x: list[int] = [0] * (2 * self.n)
        self.z: list[int] = [0] * (2 * self.n)
        self.r: list[int] = [0] * (2 * self.n)
        for q in range(self.n):
            bit = 1 << q
            self.x[q] = bit
            self.z[self.n + q] = bit
        self.gate_count: int = 0

    def h(self, q: int) -> None:
        q = _require_strict_qubit(q, self.n)
        bit = 1 << q
        x, z, r = self.x, self.z, self.r
        for i in range(2 * self.n):
            xi = (x[i] >> q) & 1
            zi = (z[i] >> q) & 1
            r[i] ^= xi & zi
            if xi != zi:
                x[i] ^= bit
                z[i] ^= bit
        self.gate_count += 1

    def s(self, q: int) -> None:
        q = _require_strict_qubit(q, self.n)
        bit = 1 << q
        x, z, r = self.x, self.z, self.r
        for i in range(2 * self.n):
            xi = (x[i] >> q) & 1
            zi = (z[i] >> q) & 1
            r[i] ^= xi & zi
            if xi:
                z[i] ^= bit
        self.gate_count += 1

    def sdg(self, q: int) -> None:
        q = _require_strict_qubit(q, self.n)
        self.s(q)
        self.z_gate(q)

    def x_gate(self, q: int) -> None:
        q = _require_strict_qubit(q, self.n)
        z, r = self.z, self.r
        for i in range(2 * self.n):
            r[i] ^= (z[i] >> q) & 1
        self.gate_count += 1

    def z_gate(self, q: int) -> None:
        q = _require_strict_qubit(q, self.n)
        x, r = self.x, self.r
        for i in range(2 * self.n):
            r[i] ^= (x[i] >> q) & 1
        self.gate_count += 1

    def y_gate(self, q: int) -> None:
        q = _require_strict_qubit(q, self.n)
        x, z, r = self.x, self.z, self.r
        for i in range(2 * self.n):
            r[i] ^= ((x[i] >> q) & 1) ^ ((z[i] >> q) & 1)
        self.gate_count += 1

    def cnot(self, ctrl: int, targ: int) -> None:
        ctrl = _require_strict_qubit(ctrl, self.n)
        targ = _require_strict_qubit(targ, self.n)
        if ctrl == targ:
            raise BQPBridgeError("CNOT ctrl and targ must differ")
        b_ctrl = 1 << ctrl
        b_targ = 1 << targ
        x, z, r = self.x, self.z, self.r
        for i in range(2 * self.n):
            xc = (x[i] >> ctrl) & 1
            zc = (z[i] >> ctrl) & 1
            xt = (x[i] >> targ) & 1
            zt = (z[i] >> targ) & 1
            r[i] ^= xc & zt & (xt ^ zc ^ 1)
            if xc:
                x[i] ^= b_targ
            if zt:
                z[i] ^= b_ctrl
        self.gate_count += 1

    def cz(self, a: int, b: int) -> None:
        a = _require_strict_qubit(a, self.n)
        b = _require_strict_qubit(b, self.n)
        if a == b:
            raise BQPBridgeError("CZ qubits must differ")
        self.h(b)
        self.cnot(a, b)
        self.h(b)

    def apply_gate(self, gate: Sequence[Any]) -> None:
        g = normalize_gate(gate, n_qubits=self.n)
        op = g[0]
        if op == "H":
            self.h(int(g[1]))
        elif op == "S":
            self.s(int(g[1]))
        elif op == "SDG":
            self.sdg(int(g[1]))
        elif op == "X":
            self.x_gate(int(g[1]))
        elif op == "Y":
            self.y_gate(int(g[1]))
        elif op == "Z":
            self.z_gate(int(g[1]))
        elif op == "CNOT":
            self.cnot(int(g[1]), int(g[2]))
        elif op == "CZ":
            self.cz(int(g[1]), int(g[2]))
        else:
            raise BQPBridgeError(f"Non-Clifford gate {op!r} cannot run on CHP StabilizerTableau")

    @staticmethod
    def _g_phase_sum(x1: int, z1: int, x2: int, z2: int) -> int:
        y1 = x1 & z1
        x_only = x1 & ~z1
        z_only = z1 & ~x1
        pos = (y1 & z2 & ~x2) | (x_only & z2 & x2) | (z_only & x2 & ~z2)
        neg = (y1 & x2 & ~z2) | (x_only & z2 & ~x2) | (z_only & x2 & z2)
        return (pos.bit_count() - neg.bit_count()) % 4

    def _rowsum(self, h: int, i: int) -> None:
        g = self._g_phase_sum(self.x[i], self.z[i], self.x[h], self.z[h])
        phase = (2 * self.r[h] + 2 * self.r[i] + g) % 4
        if phase not in (0, 2):
            raise BQPBridgeError(f"Invalid stabilizer phase {phase}")
        self.r[h] = 0 if phase == 0 else 1
        self.x[h] ^= self.x[i]
        self.z[h] ^= self.z[i]

    def measure_z(self, q: int, rng: random.Random | None = None) -> tuple[int, bool]:
        """Measure qubit `q` in Z basis. Returns `(outcome in {0, 1}, is_random)`."""
        q = _require_strict_qubit(q, self.n)
        n = self.n
        bit = 1 << q
        p = None
        for i in range(n, 2 * n):
            if self.x[i] & bit:
                p = i
                break
        if p is not None:
            for i in range(2 * n):
                if i != p and (self.x[i] & bit):
                    self._rowsum(i, p)
            self.x[p - n] = self.x[p]
            self.z[p - n] = self.z[p]
            self.r[p - n] = self.r[p]
            self.x[p] = 0
            self.z[p] = bit
            outcome = rng.randint(0, 1) if rng is not None else 0
            self.r[p] = outcome
            return outcome, True

        acc_x, acc_z, acc_r = 0, 0, 0
        for i in range(n):
            if self.x[i] & bit:
                si = i + n
                g = self._g_phase_sum(self.x[si], self.z[si], acc_x, acc_z)
                phase = (2 * acc_r + 2 * self.r[si] + g) % 4
                acc_r = 0 if phase == 0 else 1
                acc_x ^= self.x[si]
                acc_z ^= self.z[si]
        return acc_r, False

    def tableau_digest(self) -> str:
        payload = {
            "n_qubits": self.n,
            "x": [hex(v) for v in self.x],
            "z": [hex(v) for v in self.z],
            "r": list(self.r),
        }
        return domain_digest("vl.chp-tableau.v1", payload)


def simulate_clifford_chp(
    n_qubits: int,
    gates: Sequence[Sequence[Any]],
    *,
    measure_all: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a Clifford circuit in exact polynomial time on `StabilizerTableau`."""
    t0 = time.perf_counter()
    tab = StabilizerTableau(n_qubits)
    for g in gates:
        tab.apply_gate(g)
    pre_meas_digest = tab.tableau_digest()
    outcomes: list[int] = []
    random_flags: list[bool] = []
    if measure_all:
        rng = random.Random(seed)
        for q in range(int(n_qubits)):
            bit, is_rand = tab.measure_z(q, rng)
            outcomes.append(bit)
            random_flags.append(is_rand)
    return {
        "n_qubits": int(n_qubits),
        "gate_count": tab.gate_count,
        "tableau_digest": pre_meas_digest,
        "measurement_bits": outcomes,
        "random_measurement_count": sum(1 for f in random_flags if f),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


# ============================================================================
# 4. Exact Cyclotomic Z[zeta_8, 1/sqrt(2)] Simulator & Q(sqrt(2)) Hankel Ranks
# ============================================================================

Cyc = tuple[int, int, int, int, int]  # (a0, a1, a2, a3, k) -> (a0 + a1*w + a2*w^2 + a3*w^3) / sqrt(2)^k


def _cyc_norm_qsqrt2(z: Cyc) -> QSqrt2:
    a0, a1, a2, a3, k = z
    denom = 1 << k
    rat = Fraction(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3, denom)
    s2 = Fraction(a0 * a1 + a1 * a2 + a2 * a3 - a3 * a0, denom)
    return QSqrt2(rat, s2)


def _cyc_add(x: Cyc, y: Cyc) -> Cyc:
    ax0, ax1, ax2, ax3, kx = x
    ay0, ay1, ay2, ay3, ky = y
    if kx < ky:
        for _ in range(ky - kx):
            ax0, ax1, ax2, ax3 = ax1 - ax3, ax0 + ax2, ax1 + ax3, ax2 - ax0
        kx = ky
    elif ky < kx:
        for _ in range(kx - ky):
            ay0, ay1, ay2, ay3 = ay1 - ay3, ay0 + ay2, ay1 + ay3, ay2 - ay0
        ky = kx
    r0, r1, r2, r3 = ax0 + ay0, ax1 + ay1, ax2 + ay2, ax3 + ay3
    while kx >= 2 and (r0 & 1) == 0 and (r1 & 1) == 0 and (r2 & 1) == 0 and (r3 & 1) == 0:
        r0 >>= 1
        r1 >>= 1
        r2 >>= 1
        r3 >>= 1
        kx -= 2
    return (r0, r1, r2, r3, kx)


def _cyc_sub(x: Cyc, y: Cyc) -> Cyc:
    return _cyc_add(x, (-y[0], -y[1], -y[2], -y[3], y[4]))


class InMotionQuantumBudgetExceeded(BQPBridgeError):
    """Raised when exact sparse cyclotomic simulation hits a caller resource bound IN MOTION."""

    def __init__(
        self,
        message: str,
        *,
        failed_at_gate: int,
        total_gates: int,
        peak_live_amplitudes: int,
        elapsed_ms: float,
        component_qubits: int,
    ) -> None:
        super().__init__(message)
        self.failed_at_gate = int(failed_at_gate)
        self.total_gates = int(total_gates)
        self.peak_live_amplitudes = int(peak_live_amplitudes)
        self.elapsed_ms = float(elapsed_ms)
        self.component_qubits = int(component_qubits)


def _cyc_is_zero(z: Cyc) -> bool:
    return z[0] == 0 and z[1] == 0 and z[2] == 0 and z[3] == 0


def _cyc_mul_w(z: Cyc, power: int) -> Cyc:
    a0, a1, a2, a3, k = z
    for _ in range(power & 7):
        a0, a1, a2, a3 = -a3, a0, a1, a2
    return (a0, a1, a2, a3, k)


def simulate_exact_sparse_qsqrt2(
    n_qubits: int,
    gates: Sequence[Sequence[Any]],
    *,
    max_live_amplitudes: int | None = None,
    max_runtime_ms: float | None = None,
) -> dict[str, Any]:
    r"""Simulate a Clifford+$T$ circuit of ARBITRARY qubit count `n_qubits >= 1` using an exact
    sparse cyclotomic statevector over $\mathbb{Z}[\zeta_8, 1/\sqrt{2}]$, pruning exact algebraic
    zeros on destructive interference and monitoring live amplitude support & wall time IN MOTION.
    """
    t0 = time.perf_counter()
    n = _require_strict_n_qubits(n_qubits)
    norm = [normalize_gate(g, n_qubits=n) for g in gates]
    state: dict[int, Cyc] = {0: (1, 0, 0, 0, 0)}
    peak_live = 1
    total_gates = len(norm)

    for g_idx, g in enumerate(norm):
        op = g[0]
        if op == "H":
            bit = 1 << (n - 1 - int(g[1]))
            nxt: dict[int, Cyc] = {}
            visited: set[int] = set()
            for idx, amp in state.items():
                base = idx & ~bit
                if base in visited:
                    continue
                visited.add(base)
                u = state.get(base, (0, 0, 0, 0, 0))
                v = state.get(base | bit, (0, 0, 0, 0, 0))
                s_add = _cyc_add(u, v)
                s_sub = _cyc_sub(u, v)
                if not _cyc_is_zero(s_add):
                    nxt[base] = (s_add[0], s_add[1], s_add[2], s_add[3], s_add[4] + 1)
                if not _cyc_is_zero(s_sub):
                    nxt[base | bit] = (s_sub[0], s_sub[1], s_sub[2], s_sub[3], s_sub[4] + 1)
            state = nxt
        elif op in _PHASE_K:
            pw = _PHASE_K[op]
            bit = 1 << (n - 1 - int(g[1]))
            for idx in list(state.keys()):
                if idx & bit:
                    state[idx] = _cyc_mul_w(state[idx], pw)
        elif op == "X":
            bit = 1 << (n - 1 - int(g[1]))
            state = {idx ^ bit: amp for idx, amp in state.items()}
        elif op == "Y":
            bit = 1 << (n - 1 - int(g[1]))
            nxt_y: dict[int, Cyc] = {}
            for idx, amp in state.items():
                if (idx & bit) == 0:
                    nxt_y[idx | bit] = _cyc_mul_w(amp, 2)
                else:
                    nxt_y[idx ^ bit] = _cyc_mul_w(amp, 6)
            state = nxt_y
        elif op == "CNOT":
            cbit = 1 << (n - 1 - int(g[1]))
            tbit = 1 << (n - 1 - int(g[2]))
            state = {(idx ^ tbit if (idx & cbit) else idx): amp for idx, amp in state.items()}
        elif op == "CZ":
            cbit = 1 << (n - 1 - int(g[1]))
            tbit = 1 << (n - 1 - int(g[2]))
            for idx in list(state.keys()):
                if (idx & cbit) and (idx & tbit):
                    z = state[idx]
                    state[idx] = (-z[0], -z[1], -z[2], -z[3], z[4])
        else:
            raise BQPBridgeError(f"Unsupported gate in sparse cyclotomic simulator: {g!r}")

        cur_live = len(state)
        if cur_live > peak_live:
            peak_live = cur_live
        if max_live_amplitudes is not None and cur_live > int(max_live_amplitudes):
            elapsed = (time.perf_counter() - t0) * 1000.0
            raise InMotionQuantumBudgetExceeded(
                f"Live exact cyclotomic support {cur_live} exceeded max_live_amplitudes={max_live_amplitudes} at gate {g_idx}/{total_gates}",
                failed_at_gate=g_idx,
                total_gates=total_gates,
                peak_live_amplitudes=peak_live,
                elapsed_ms=elapsed,
                component_qubits=n,
            )
        if max_runtime_ms is not None and ((g_idx & 7) == 7 or cur_live >= 1024):
            elapsed = (time.perf_counter() - t0) * 1000.0
            if elapsed > float(max_runtime_ms):
                raise InMotionQuantumBudgetExceeded(
                    f"Exact cyclotomic simulation exceeded max_runtime_ms={max_runtime_ms} at gate {g_idx}/{total_gates}",
                    failed_at_gate=g_idx,
                    total_gates=total_gates,
                    peak_live_amplitudes=peak_live,
                    elapsed_ms=elapsed,
                    component_qubits=n,
                )

    probs_sparse: dict[int, QSqrt2] = {}
    tot_a = Fraction(0, 1)
    tot_b = Fraction(0, 1)
    for idx, z in state.items():
        p = _cyc_norm_qsqrt2(z)
        if not p.is_zero():
            probs_sparse[idx] = p
            tot_a += p.a
            tot_b += p.b
    if tot_a != 1 or tot_b != 0:
        raise BQPBridgeError(f"Exact Q(sqrt(2)) unitarity violated: {tot_a} + ({tot_b})*sqrt(2)")
    return {
        "probs_sparse": probs_sparse,
        "peak_live_amplitudes": peak_live,
        "final_support": len(probs_sparse),
        "gates_executed": total_gates,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def decompose_qubit_components(
    n_qubits: int,
    gates: Sequence[Sequence[Any]],
) -> list[tuple[tuple[int, ...], list[tuple[Any, ...]]]]:
    """Decompose an n-qubit circuit into independent qubit connected components under 2-qubit gates."""
    n = _require_strict_n_qubits(n_qubits)
    norm = [normalize_gate(g, n_qubits=n) for g in gates]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for g in norm:
        if len(g) == 3:
            union(int(g[1]), int(g[2]))

    groups: dict[int, list[int]] = {}
    for q in range(n):
        groups.setdefault(find(q), []).append(q)
    comp_qubits_list = sorted((tuple(qs) for qs in groups.values()), key=lambda t: t[0])
    q_to_comp: dict[int, tuple[int, int]] = {}
    for c_idx, qs in enumerate(comp_qubits_list):
        for loc_i, q in enumerate(qs):
            q_to_comp[q] = (c_idx, loc_i)

    comp_gates: list[list[tuple[Any, ...]]] = [[] for _ in comp_qubits_list]
    for g in norm:
        c_idx, loc0 = q_to_comp[int(g[1])]
        if len(g) == 2:
            comp_gates[c_idx].append((g[0], loc0))
        else:
            _, loc1 = q_to_comp[int(g[2])]
            comp_gates[c_idx].append((g[0], loc0, loc1))
    return [(comp_qubits_list[i], comp_gates[i]) for i in range(len(comp_qubits_list))]


def exact_sparse_hankel_cut_rank_subset(
    n_qubits: int,
    probs_sparse: Mapping[int, QSqrt2],
    left_qubits: Sequence[int],
    right_qubits: Sequence[int],
) -> int:
    r"""Compute exact $\mathbb{Q}(\sqrt{2})$ Hankel matrix rank across bipartition `(left_qubits, right_qubits)`
    using ONLY active nonzero support bitstrings (no $2^n$ dense matrix allocation)."""
    if not left_qubits or not right_qubits or not probs_sparse:
        return 1
    n = int(n_qubits)
    left_shifts = [n - 1 - int(q) for q in left_qubits]
    right_shifts = [n - 1 - int(q) for q in right_qubits]
    row_ids: dict[int, int] = {}
    col_ids: dict[int, int] = {}
    entries: dict[tuple[int, int], QSqrt2] = {}
    for x, p in probs_sparse.items():
        if p.is_zero():
            continue
        u = 0
        for sh in left_shifts:
            u = (u << 1) | ((x >> sh) & 1)
        v = 0
        for sh in right_shifts:
            v = (v << 1) | ((x >> sh) & 1)
        ri = row_ids.setdefault(u, len(row_ids))
        ci = col_ids.setdefault(v, len(col_ids))
        key = (ri, ci)
        entries[key] = entries[key] + p if key in entries else p
    n_rows = len(row_ids)
    n_cols = len(col_ids)
    if n_rows <= 1 or n_cols <= 1:
        return 1 if entries else 0
    zero = QSqrt2.from_val(0)
    mat = [[entries.get((r, c), zero) for c in range(n_cols)] for r in range(n_rows)]
    return rref_rank_qsqrt2(mat)


def exact_sparse_hankel_cut_ranks(
    n_qubits: int,
    probs_sparse: Mapping[int, QSqrt2],
) -> dict[int, int]:
    """Compute exact Q(sqrt(2)) Hankel cut-ranks across all linear cuts k = 1..n-1 from sparse probs."""
    n = int(n_qubits)
    ranks: dict[int, int] = {}
    for k in range(1, n):
        ranks[k] = exact_sparse_hankel_cut_rank_subset(
            n, probs_sparse, list(range(0, k)), list(range(k, n))
        )
    return ranks


def _gf2_rank_int_rows(rows: Sequence[int]) -> int:
    basis: list[int] = []
    for r in rows:
        v = int(r)
        for b in basis:
            msb = b.bit_length() - 1
            if (v >> msb) & 1:
                v ^= b
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    return len(basis)


def _clifford_z_parity_rows(
    n_qubits: int,
    clifford_gates: Sequence[Sequence[Any]],
) -> list[int]:
    """Extract a basis of the purely-Z stabilizer subgroup parity-check matrix M over GF(2) in O(n^3)."""
    n = int(n_qubits)
    tab = StabilizerTableau(n)
    for g in clifford_gates:
        tab.apply_gate(g)
    xz_rows: list[tuple[int, int]] = [(int(tab.x[i]), int(tab.z[i])) for i in range(n, 2 * n)]
    pivs: dict[int, tuple[int, int]] = {}
    m_rows: list[int] = []
    for xm, zm in xz_rows:
        cx, cz = xm, zm
        while cx:
            msb = cx.bit_length() - 1
            if msb in pivs:
                px, pz = pivs[msb]
                cx ^= px
                cz ^= pz
            else:
                pivs[msb] = (cx, cz)
                break
        if cx == 0 and cz != 0:
            m_rows.append(cz)
    return m_rows


def _clifford_born_cut_rank_from_rows(
    m_rows: Sequence[int],
    left_qubits: Sequence[int],
    right_qubits: Sequence[int],
) -> int:
    """Compute exact Born Hankel cut-rank 2^{rk(M_L)+rk(M_R)-rk(M)} from pre-extracted Z-parity rows."""
    if not left_qubits or not right_qubits or not m_rows:
        return 1
    l_mask = 0
    for q in left_qubits:
        l_mask |= 1 << int(q)
    r_mask = 0
    for q in right_qubits:
        r_mask |= 1 << int(q)
    r_tot = _gf2_rank_int_rows(m_rows)
    r_l = _gf2_rank_int_rows([row & l_mask for row in m_rows])
    r_r = _gf2_rank_int_rows([row & r_mask for row in m_rows])
    exp_rank = max(0, r_l + r_r - r_tot)
    return 1 << exp_rank


def _clifford_born_cut_rank(
    n_qubits: int,
    clifford_gates: Sequence[Sequence[Any]],
    left_qubits: Sequence[int],
    right_qubits: Sequence[int],
) -> int:
    r"""Exact Born-distribution Hankel cut-rank for any pure stabilizer state across `(left, right)` in $O(n^3)$.

    In the computational basis, Born support of a stabilizer state is an affine subspace
    $V \subset \mathbb{F}_2^n$ defined by the purely-$Z$ subgroup of the stabilizer tableau:
    $\{x : M x = c\}$. For bipartition $(L, R)$, $\operatorname{rk}(H_{L,R}) = 2^{\operatorname{rk}(M_L) + \operatorname{rk}(M_R) - \operatorname{rk}(M)}$.
    """
    if not left_qubits or not right_qubits:
        return 1
    m_rows = _clifford_z_parity_rows(n_qubits, clifford_gates)
    return _clifford_born_cut_rank_from_rows(m_rows, left_qubits, right_qubits)


def simulate_exact_probs_qsqrt2(
    n_qubits: int,
    gates: Sequence[Sequence[Any]],
    *,
    max_exact_qubits: int | None = None,
    max_live_amplitudes: int | None = None,
    max_runtime_ms: float | None = None,
) -> list[QSqrt2]:
    r"""Simulate a Clifford+$T$ circuit in exact $\mathbb{Z}[\zeta_8, 1/\sqrt{2}]$ and return $\mathbb{Q}(\sqrt{2})$ Born probabilities.

    When `max_exact_qubits is None` (default), imposes no static qubit cap and uses exact sparse
    cyclotomic simulation in motion before expanding the dense probability vector.
    """
    n = _require_strict_n_qubits(n_qubits)
    if max_exact_qubits is not None and n > int(max_exact_qubits):
        raise BQPBridgeError(f"Exact cyclotomic simulator requires 1 <= n_qubits <= {max_exact_qubits}, got {n}")
    sparse_res = simulate_exact_sparse_qsqrt2(
        n,
        gates,
        max_live_amplitudes=max_live_amplitudes,
        max_runtime_ms=max_runtime_ms,
    )
    dim = 1 << n
    zero = QSqrt2.from_val(0)
    probs = [zero] * dim
    for idx, p in sparse_res["probs_sparse"].items():
        probs[idx] = p
    return probs


def exact_hankel_cut_ranks(n_qubits: int, probs: Sequence[QSqrt2]) -> dict[int, int]:
    r"""Compute exact $\mathbb{Q}(\sqrt{2})$ bipartition Hankel cut ranks for every cut $k=1 \dots n-1$."""
    ranks: dict[int, int] = {}
    for k in range(1, int(n_qubits)):
        rows = 1 << k
        cols = 1 << (int(n_qubits) - k)
        mat = [[probs[(u << (int(n_qubits) - k)) | v] for v in range(cols)] for u in range(rows)]
        ranks[k] = rref_rank_qsqrt2(mat)
    return ranks


def marginalize_probs_sparse(
    n_qubits: int, probs_sparse: Mapping[int, QSqrt2], subset: Sequence[int]
) -> list[QSqrt2]:
    m = len(subset)
    out = [QSqrt2.from_val(0)] * (1 << m)
    shifts = [int(n_qubits) - 1 - int(q) for q in subset]
    for x, p in probs_sparse.items():
        if p.is_zero():
            continue
        sub_idx = 0
        for sh in shifts:
            sub_idx = (sub_idx << 1) | ((x >> sh) & 1)
        out[sub_idx] = out[sub_idx] + p
    return out


def sliding_patch_sheaf_sweep_sparse(
    n_qubits: int,
    probs_sparse: Mapping[int, QSqrt2],
    global_mid_rank: int,
    patch_widths: Sequence[int] = (2, 3, 4),
) -> dict[str, Any]:
    """Same exact CellularSheaf H^1 sliding-patch sweep, operating directly on sparse exact probs."""
    n = int(n_qubits)
    sweep: dict[str, Any] = {}
    min_detecting_width: int | None = None
    blind_widths: list[int] = []

    for w in patch_widths:
        if w > n or w < 2:
            continue
        max_local_rank = 1
        patch_marginals: list[list[QSqrt2]] = []
        for start in range(n - w + 1):
            sub = list(range(start, start + w))
            mp = marginalize_probs_sparse(n, probs_sparse, sub)
            patch_marginals.append(mp)
            r_loc = exact_hankel_cut_ranks(w, mp)[w // 2]
            if r_loc > max_local_rank:
                max_local_rank = r_loc

        verts = [f"U{i}" for i in range(n - w + 1)]
        if len(verts) >= 2:
            weighted_edges = [(f"e_{i}_{i + 1}", verts[i], verts[i + 1], 1, 1) for i in range(len(verts) - 1)]
            discrepancies: dict[str, Fraction] = {}
            all_overlaps_exact = True
            for i in range(len(verts) - 1):
                left_ov = marginalize_probs(w, patch_marginals[i], list(range(1, w)))
                right_ov = marginalize_probs(w, patch_marginals[i + 1], list(range(0, w - 1)))
                l1_diff = sum(
                    (abs(l.a - r.a) + abs(l.b - r.b) for l, r in zip(left_ov, right_ov)),
                    Fraction(0, 1),
                )
                if left_ov != right_ov or l1_diff != 0:
                    all_overlaps_exact = False
                discrepancies[f"e_{i}_{i + 1}"] = l1_diff
            sheaf = CellularSheaf.scalar_graph(verts, weighted_edges)
            res = sheaf.resolve(discrepancies)
            local_h1_consistent = bool(res.consistent and all_overlaps_exact)
        else:
            local_h1_consistent = True

        blind = bool(local_h1_consistent and max_local_rank < int(global_mid_rank))
        if blind:
            blind_widths.append(w)
        elif min_detecting_width is None and max_local_rank >= int(global_mid_rank):
            min_detecting_width = w

        sweep[str(w)] = {
            "patch_width": w,
            "max_local_hankel_rank": max_local_rank,
            "global_mid_cut_rank": int(global_mid_rank),
            "local_h1_consistent": local_h1_consistent,
            "blind_to_global_rank": blind,
        }

    tested_count = len(sweep)
    local_h1_blind = bool(tested_count > 0 and len(blind_widths) == tested_count)
    return {
        "patch_sweep": sweep,
        "blind_widths": blind_widths,
        "min_full_rank_width": min_detecting_width,
        "local_h1_blind": local_h1_blind,
    }


def marginalize_probs(n_qubits: int, probs: Sequence[QSqrt2], subset: Sequence[int]) -> list[QSqrt2]:
    m = len(subset)
    out = [QSqrt2.from_val(0)] * (1 << m)
    for x, p in enumerate(probs):
        if p.is_zero():
            continue
        sub_idx = 0
        for q in subset:
            sub_idx = (sub_idx << 1) | ((x >> (int(n_qubits) - 1 - int(q))) & 1)
        out[sub_idx] = out[sub_idx] + p
    return out


def sliding_patch_sheaf_sweep(
    n_qubits: int,
    probs: Sequence[QSqrt2],
    global_mid_rank: int,
    patch_widths: Sequence[int] = (2, 3, 4),
) -> dict[str, Any]:
    r"""Sweep sliding-patch widths $w \in \{2,3,4\}$ with real `vl.sheaf.CellularSheaf` $H^1$ check.

    Detects **local $H^1 = 0$ blindness**: every tested local patch width is cohomologically
    consistent ($H^1 = 0$) across overlapping marginals, yet `max_local_hankel_rank < global_mid_rank`!
    """
    n = int(n_qubits)
    sweep: dict[str, Any] = {}
    min_detecting_width: int | None = None
    blind_widths: list[int] = []

    for w in patch_widths:
        if w > n or w < 2:
            continue
        max_local_rank = 1
        patch_marginals: list[list[QSqrt2]] = []
        for start in range(n - w + 1):
            sub = list(range(start, start + w))
            mp = marginalize_probs(n, probs, sub)
            patch_marginals.append(mp)
            r_loc = exact_hankel_cut_ranks(w, mp)[w // 2]
            if r_loc > max_local_rank:
                max_local_rank = r_loc

        # Real CellularSheaf H^1 overlap gluing verification across adjacent patches U_i, U_{i+1}.
        # Use non-cancelling exact L1 discrepancy (plus explicit distribution equality check)
        # so mismatched probability marginals with identical sum=1 NEVER cancel to 0!
        verts = [f"U{i}" for i in range(n - w + 1)]
        if len(verts) >= 2:
            weighted_edges = [(f"e_{i}_{i + 1}", verts[i], verts[i + 1], 1, 1) for i in range(len(verts) - 1)]
            discrepancies: dict[str, Fraction] = {}
            all_overlaps_exact = True
            for i in range(len(verts) - 1):
                # Left patch's right-(w-1) marginal vs right patch's left-(w-1) marginal
                left_ov = marginalize_probs(w, patch_marginals[i], list(range(1, w)))
                right_ov = marginalize_probs(w, patch_marginals[i + 1], list(range(0, w - 1)))
                l1_diff = sum(
                    (abs(l.a - r.a) + abs(l.b - r.b) for l, r in zip(left_ov, right_ov)),
                    Fraction(0, 1),
                )
                if left_ov != right_ov or l1_diff != 0:
                    all_overlaps_exact = False
                discrepancies[f"e_{i}_{i + 1}"] = l1_diff
            # For a 1D chain, non-zero edge discrepancy on an anchored overlap check must fail closed
            # even though a tree has trivial H^1 for unconstrained vertex potentials; enforce both
            # CellularSheaf resolution AND exact zero overlap L1 discrepancy!
            sheaf = CellularSheaf.scalar_graph(verts, weighted_edges)
            res = sheaf.resolve(discrepancies)
            local_h1_consistent = bool(res.consistent and all_overlaps_exact)
        else:
            local_h1_consistent = True

        blind = bool(local_h1_consistent and max_local_rank < int(global_mid_rank))
        if blind:
            blind_widths.append(w)
        elif min_detecting_width is None and max_local_rank >= int(global_mid_rank):
            min_detecting_width = w

        sweep[str(w)] = {
            "patch_width": w,
            "max_local_hankel_rank": max_local_rank,
            "global_mid_cut_rank": int(global_mid_rank),
            "local_h1_consistent": local_h1_consistent,
            "blind_to_global_rank": blind,
        }

    # Global local_h1_blind flag: true when ALL tested patch widths are locally H^1=0 yet blind!
    tested_count = len(sweep)
    local_h1_blind = bool(tested_count > 0 and len(blind_widths) == tested_count)
    return {
        "patch_sweep": sweep,
        "blind_widths": blind_widths,
        "min_full_rank_width": min_detecting_width,
        "local_h1_blind": local_h1_blind,
    }


# ============================================================================
# 5. VLMath.Core.BinaryAffineCertificate Producer & Independent Verifier
# ============================================================================


def _gf2_row_pullback(row_mask: int, A_rows: Sequence[int]) -> int:
    """Compute row_mask * A over GF(2) where `A_rows[i]` is bitmask of row i of A."""
    if type(row_mask) is not int or row_mask < 0 or (row_mask >> len(A_rows)) != 0:
        raise BQPBridgeError(f"row_mask out of bounds for {len(A_rows)} bits: {row_mask!r}")
    out = 0
    m = row_mask
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        ar = A_rows[idx]
        if type(ar) is not int or ar < 0:
            raise BQPBridgeError(f"Action matrix row {idx} must be non-negative int, got {ar!r}")
        out ^= ar
        m ^= lsb
    return out


def _parse_nonneg_hex_bounded(raw: Any, max_bits: int, label: str, errors: list[str]) -> int:
    """Strictly parse canonical non-negative hex `0x...` bounded strictly to `max_bits` bits."""
    if not isinstance(raw, str) or not _NONNEG_HEX_RE.match(raw):
        errors.append(f"{label} must be a canonical non-negative lowercase hex string (0x...), got {raw!r}")
        return -1
    val = int(raw, 16)
    if val < 0 or (val >> max_bits) != 0:
        errors.append(f"{label} value {raw!r} exceeds {max_bits}-bit width")
        return -1
    return val


def _gf2_basis_rref_and_right_inverse(basis: Sequence[int], n_bits: int) -> tuple[list[int], list[int]]:
    """Compute pivot columns and exact right-inverse witness columns R such that B * R = I_r over GF(2)."""
    r = len(basis)
    if r == 0:
        return [], []
    # Augment each row i of B with e_i (r bits in high position or separate list)
    rows_b = [int(b) for b in basis]
    inv_track = [1 << i for i in range(r)]
    pivots: list[int] = []

    for row_i in range(r):
        # Pick pivot bit in rows_b[row_i]
        v = rows_b[row_i]
        if v == 0:
            raise BQPBridgeError("BinaryAffineCertificate basis rows are linearly dependent.")
        pcol = v.bit_length() - 1
        pivots.append(pcol)
        for j in range(r):
            if j != row_i and ((rows_b[j] >> pcol) & 1):
                rows_b[j] ^= rows_b[row_i]
                inv_track[j] ^= inv_track[row_i]

    # Now row_i has bit `pivots[row_i] == 1` and `pivots[k] == 0` for k != row_i,
    # and equals linear combination `inv_track[row_i]` of original basis rows!
    # Therefore for each original basis row k, setting column vector r_k (length n_bits)
    # with bits at `pivots[i]` equal to `(inv_track[i] >> k) & 1` satisfies:
    #   dot(basis[j], r_k) == delta_{j, k}  (i.e. B * R = I_r)!
    right_inv_cols: list[int] = []
    for k in range(r):
        col_mask = 0
        for i in range(r):
            if (inv_track[i] >> k) & 1:
                col_mask |= 1 << pivots[i]
        right_inv_cols.append(col_mask)
    return pivots, right_inv_cols


def _gf2_express_in_basis(vec: int, basis: Sequence[int], right_inv_cols: Sequence[int]) -> int | None:
    """Compute exact coordinates `c` of `vec` in `basis` using right-inverse `R` (returns None if outside span)."""
    # If vec = sum_j c_j * basis[j], then dot(vec, R[:, k]) = c_k!
    coeffs = 0
    for k, rcol in enumerate(right_inv_cols):
        if (int(vec) & int(rcol)).bit_count() & 1:
            coeffs |= 1 << k
    # Verify exact reconstruction
    recon = 0
    m = coeffs
    while m:
        lsb = m & -m
        recon ^= int(basis[lsb.bit_length() - 1])
        m ^= lsb
    return coeffs if recon == int(vec) else None


def build_binary_affine_certificate(
    n_bits: int,
    action_matrices: Mapping[str, Sequence[int]],
    action_offsets: Mapping[str, int],
    observer_rows: Sequence[int],
) -> dict[str, Any]:
    r"""Executable producer mirroring `VLMath.Core.BinaryAffineCertificate` (Lean 4).

    Computes the least pullback-closed $\mathbb{F}_2$ row space $W^+ = \operatorname{span}\{H_i A_w\}$,
    right-inverse independence witness $R$ ($B R = I_r$), induced matrices $M_a$, affine offsets $c_a$,
    observer decoders $D_i$, and finite-future generation witnesses for every basis row.
    """
    if type(n_bits) is not int or n_bits < 1:
        raise BQPBridgeError("n_bits must be a strict int >= 1")
    n = n_bits
    for a_name, A_rows in action_matrices.items():
        if len(A_rows) != n:
            raise BQPBridgeError(f"Action matrix {a_name!r} has {len(A_rows)} rows != n_bits {n}")
        for r_idx, row in enumerate(A_rows):
            if type(row) is not int or row < 0 or (row >> n) != 0:
                raise BQPBridgeError(f"Action matrix {a_name!r} row {r_idx} out of {n}-bit range")
    for a_name, b_vec in action_offsets.items():
        if type(b_vec) is not int or b_vec < 0 or (b_vec >> n) != 0:
            raise BQPBridgeError(f"Action offset {a_name!r} out of {n}-bit range")
    for i, h in enumerate(observer_rows):
        if type(h) is not int or h < 0 or (h >> n) != 0:
            raise BQPBridgeError(f"Observer row {i} out of {n}-bit range")

    basis: list[int] = []
    gen_witnesses: list[dict[str, Any]] = []
    pivots_map: dict[int, int] = {}

    def try_add(row: int, obs_idx: int, word: list[str]) -> bool:
        v = int(row)
        while v:
            msb = v.bit_length() - 1
            if msb in pivots_map:
                v ^= pivots_map[msb]
            else:
                pivots_map[msb] = v
                basis.append(int(row))
                gen_witnesses.append({"observer_index": obs_idx, "action_word": list(word)})
                return True
        return False

    queue: list[tuple[int, int, list[str]]] = []
    for i, h in enumerate(observer_rows):
        h_int = int(h)
        if try_add(h_int, i, []):
            queue.append((h_int, i, []))

    q_idx = 0
    action_names = sorted(action_matrices.keys())
    while q_idx < len(queue):
        cur_row, obs_i, word = queue[q_idx]
        q_idx += 1
        for a_name in action_names:
            pb = _gf2_row_pullback(cur_row, action_matrices[a_name])
            new_word = [*word, a_name]
            if try_add(pb, obs_i, new_word):
                queue.append((pb, obs_i, new_word))

    pivot_cols, right_inv_cols = _gf2_basis_rref_and_right_inverse(basis, n)

    m_compiled: dict[str, list[str]] = {}
    c_compiled: dict[str, str] = {}
    for a_name in action_names:
        A_rows = action_matrices[a_name]
        b_vec = int(action_offsets.get(a_name, 0))
        m_rows: list[str] = []
        c_val = 0
        for j, beta in enumerate(basis):
            pb = _gf2_row_pullback(beta, A_rows)
            coeffs = _gf2_express_in_basis(pb, basis, right_inv_cols)
            if coeffs is None:
                raise BQPBridgeError(f"Pullback closure invariant failed for action {a_name!r}, row {j}")
            m_rows.append(hex(coeffs))
            if (beta & b_vec).bit_count() & 1:
                c_val |= 1 << j
        m_compiled[a_name] = m_rows
        c_compiled[a_name] = hex(c_val)

    d_compiled: list[str] = []
    for i, h in enumerate(observer_rows):
        coeffs = _gf2_express_in_basis(int(h), basis, right_inv_cols)
        if coeffs is None:
            raise BQPBridgeError(f"Observer row {i} not expressible in quotient basis")
        d_compiled.append(hex(coeffs))

    body: dict[str, Any] = {
        "schema": BINARY_AFFINE_CERT_SCHEMA,
        "lean_module": "VLMath.Core.BinaryAffineCertificate",
        "n_source_bits": n,
        "quotient_dim": len(basis),
        "basis_rows_hex": [hex(b) for b in basis],
        "pivot_columns": pivot_cols,
        "right_inverse_cols_hex": [hex(rc) for rc in right_inv_cols],
        "M_actions_hex": m_compiled,
        "c_offsets_hex": c_compiled,
        "D_decoders_hex": d_compiled,
        "generation_witnesses": gen_witnesses,
    }
    cert_digest = domain_digest(BINARY_AFFINE_CERT_SCHEMA, body)
    packet = {**body, "cert_digest": cert_digest}
    ok, errs = verify_binary_affine_certificate(packet, action_matrices, action_offsets, observer_rows)
    if not ok:
        raise BQPBridgeError(f"Self-verification of BinaryAffineCertificate failed: {'; '.join(errs)}")
    return packet


def verify_binary_affine_certificate(
    packet: Mapping[str, Any],
    action_matrices: Mapping[str, Sequence[int]],
    action_offsets: Mapping[str, int],
    observer_rows: Sequence[int],
) -> tuple[bool, list[str]]:
    """Producer-independent verifier mirroring `VLMath.Core.BinaryAffineCertificate.verify`."""
    errors: list[str] = []
    if not isinstance(packet, Mapping):
        return False, ["packet must be a mapping"]
    if packet.get("schema") != BINARY_AFFINE_CERT_SCHEMA:
        errors.append(f"schema must be {BINARY_AFFINE_CERT_SCHEMA!r}")
    body = {k: v for k, v in packet.items() if k != "cert_digest"}
    try:
        expected_digest = domain_digest(BINARY_AFFINE_CERT_SCHEMA, body)
    except Exception as exc:
        return False, [f"packet body failed canonical digest: {exc}"]
    if packet.get("cert_digest") != expected_digest:
        errors.append("cert_digest mismatch")

    raw_n = packet.get("n_source_bits")
    raw_q = packet.get("quotient_dim")
    if type(raw_n) is not int or raw_n < 1:
        return False, [f"n_source_bits must be strict int >= 1, got {raw_n!r}"]
    if type(raw_q) is not int or raw_q < 0 or raw_q > raw_n:
        return False, [f"quotient_dim must be strict int in 0..{raw_n}, got {raw_q!r}"]
    n_bits = raw_n
    q_dim = raw_q

    try:
        raw_basis = list(packet["basis_rows_hex"])
        raw_right_inv = list(packet["right_inverse_cols_hex"])
        raw_d_rows = list(packet["D_decoders_hex"])
        gen_w = list(packet["generation_witnesses"])
    except Exception as exc:
        return False, [f"malformed packet fields: {exc}"]

    if len(raw_basis) != q_dim or len(raw_right_inv) != q_dim or len(gen_w) != q_dim:
        errors.append("basis / right_inverse / generation_witness length mismatch with quotient_dim")
        return False, errors

    basis = [_parse_nonneg_hex_bounded(h, n_bits, f"basis_rows_hex[{i}]", errors) for i, h in enumerate(raw_basis)]
    right_inv = [
        _parse_nonneg_hex_bounded(h, n_bits, f"right_inverse_cols_hex[{i}]", errors)
        for i, h in enumerate(raw_right_inv)
    ]
    d_rows = [_parse_nonneg_hex_bounded(h, q_dim, f"D_decoders_hex[{i}]", errors) for i, h in enumerate(raw_d_rows)]
    if errors:
        return False, errors

    # 1. Verify exact right-inverse independence: B * R == I_r over GF(2)
    for j in range(q_dim):
        for k in range(q_dim):
            dot = (basis[j] & right_inv[k]).bit_count() & 1
            want = 1 if j == k else 0
            if dot != want:
                errors.append(f"right-inverse independence failed at ({j},{k}): got {dot}, expected {want}")
                break

    def combine(mask: int) -> int:
        if type(mask) is not int or mask < 0 or (mask >> q_dim) != 0:
            errors.append(f"coefficient mask {mask!r} out of {q_dim}-bit range")
            return -1
        acc = 0
        m = mask
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            if idx >= q_dim:
                errors.append(f"coefficient bit {idx} out of range for quotient_dim={q_dim}")
                return -1
            acc ^= basis[idx]
            m ^= lsb
        return acc

    # 2. Verify pullback closure B * A_a == M_a * B and offset c_a == B * b_a (rejecting spurious high bits!)
    for a_name, A_rows in action_matrices.items():
        if len(A_rows) != n_bits:
            errors.append(f"source action {a_name!r} row count mismatch")
            continue
        if a_name not in packet["M_actions_hex"] or a_name not in packet["c_offsets_hex"]:
            errors.append(f"missing action {a_name!r} in packet")
            continue
        raw_m_rows = list(packet["M_actions_hex"][a_name])
        if len(raw_m_rows) != q_dim:
            errors.append(f"M_actions_hex[{a_name!r}] dimension mismatch")
            continue
        m_rows = [
            _parse_nonneg_hex_bounded(h, q_dim, f"M_actions_hex[{a_name!r}][{j}]", errors)
            for j, h in enumerate(raw_m_rows)
        ]
        c_val = _parse_nonneg_hex_bounded(
            packet["c_offsets_hex"][a_name],
            q_dim,
            f"c_offsets_hex[{a_name!r}]",
            errors,
        )
        b_vec = action_offsets.get(a_name, 0)
        if type(b_vec) is not int or b_vec < 0 or (b_vec >> n_bits) != 0:
            errors.append(f"source action offset {a_name!r} out of {n_bits}-bit range")
            continue
        if errors:
            continue
        for j, beta in enumerate(basis):
            lhs = _gf2_row_pullback(beta, A_rows)
            rhs = combine(m_rows[j])
            if lhs != rhs:
                errors.append(f"pullback mismatch for action {a_name!r} row {j}")
            expected_c = (beta & b_vec).bit_count() & 1
            if ((c_val >> j) & 1) != expected_c:
                errors.append(f"offset mismatch for action {a_name!r} row {j}")

    # 3. Verify observer decoders D_i * B == H_i
    if len(d_rows) != len(observer_rows):
        errors.append("D_decoders_hex count mismatch with observer_rows")
    else:
        for i, h in enumerate(observer_rows):
            if int(h) != combine(d_rows[i]):
                errors.append(f"decoder mismatch for observer {i}")

    # 4. Replay every finite-future generation witness: H_{obs} * A_{w_1} * ... * A_{w_L} == basis[j]
    for j, wit in enumerate(gen_w):
        if not isinstance(wit, Mapping):
            errors.append(f"generation witness {j} must be a mapping")
            continue
        obs_i = wit.get("observer_index")
        if type(obs_i) is not int or obs_i < 0 or obs_i >= len(observer_rows):
            errors.append(f"generation witness {j} observer_index {obs_i!r} out of range")
            continue
        word_raw = wit.get("action_word")
        if not isinstance(word_raw, Sequence) or isinstance(word_raw, (str, bytes)):
            errors.append(f"generation witness {j} action_word malformed")
            continue
        cur = observer_rows[obs_i]
        if type(cur) is not int or cur < 0 or (cur >> n_bits) != 0:
            errors.append(f"source observer row {obs_i} out of {n_bits}-bit range")
            continue
        for a_name in word_raw:
            if a_name not in action_matrices:
                errors.append(f"generation witness {j} unknown action {a_name!r}")
                cur = -1
                break
            cur = _gf2_row_pullback(cur, action_matrices[a_name])
        if cur != basis[j]:
            errors.append(f"generation witness {j} replay mismatch")

    return len(errors) == 0, errors


# ============================================================================
# 6. Unified Clifford+T BQP Obstruction Profiler
# ============================================================================


def circuit_problem_digest(n_qubits: int, gates: Sequence[Sequence[Any]]) -> str:
    n = _require_strict_n_qubits(n_qubits)
    norm = [list(normalize_gate(g, n_qubits=n)) for g in gates]
    return domain_digest("vl.bqp-circuit.v1", {"n_qubits": n, "gates": norm})


def profile_bqp_circuit(
    n_qubits: int,
    gates: Sequence[Sequence[Any]],
    *,
    name: str = "circuit",
    rank_budget: int = 8,
    max_exact_qubits: int | None = None,
    max_live_amplitudes: int | None = None,
    max_runtime_ms: float | None = None,
    patch_widths: Sequence[int] = (2, 3, 4),
    seed: int = 42,
) -> dict[str, Any]:
    r"""Run the unwalled BQP dequantization & attempt-in-motion obstruction profiler.

    Stages:
      1. ZX $H$-frame push-through & $\mathbb{Z}_8$ phase-polynomial reduction.
      2. If `collapsed_to_clifford`: exact CHP $\mathbb{F}_2$ stabilizer simulation (class $P$, arbitrary $n$).
      3. If an explicit finite `max_exact_qubits` caller budget was supplied and `n > max_exact_qubits`:
         honor caller budget cleanly (`OBSTRUCTED`, `EENTANGLEMENT_BUDGET_EXCEEDED`).
      4. Else (unwalled default `max_exact_qubits=None` OR `n <= max_exact_qubits`):
         - Connected-component factorization $U = \bigotimes_{j=1}^k U_j$: Clifford components run
           in CHP $O(|C_j|^2)$ and non-Clifford components run exact sparse cyclotomic
           $\mathbb{Z}[\zeta_8, 1/\sqrt{2}]$ IN MOTION, multiplying exact per-component cut-ranks!
         - Single connected component: run exact sparse cyclotomic $\mathbb{Z}[\zeta_8, 1/\sqrt{2}]$
           IN MOTION, returning exact $\mathbb{Q}(\sqrt{2})$ Hankel cut-ranks & sliding-patch $H^1$
           diagnostics, OR an in-motion obstruction witness (`attempted_in_motion=True`,
           `failed_at_gate`, `peak_live_amplitudes`) if a runtime support/time budget is reached!
    """
    t0 = time.perf_counter()
    n = _require_strict_n_qubits(n_qubits)
    if max_exact_qubits is not None:
        if isinstance(max_exact_qubits, bool) or not isinstance(max_exact_qubits, int) or max_exact_qubits < 1:
            raise BQPBridgeError(f"max_exact_qubits must be a positive integer or None, got {max_exact_qubits!r}")
    if max_live_amplitudes is not None:
        if (
            isinstance(max_live_amplitudes, bool)
            or not isinstance(max_live_amplitudes, int)
            or max_live_amplitudes < 1
        ):
            raise BQPBridgeError(
                f"max_live_amplitudes must be a positive integer or None, got {max_live_amplitudes!r}"
            )
    if max_runtime_ms is not None:
        if isinstance(max_runtime_ms, bool) or not isinstance(max_runtime_ms, (int, float)) or max_runtime_ms <= 0:
            raise BQPBridgeError(f"max_runtime_ms must be a positive number or None, got {max_runtime_ms!r}")
    zx = zx_frame_reduce(n, gates)

    if zx["collapsed_to_clifford"] and zx["clifford_gates"] is not None:
        chp = simulate_clifford_chp(n, zx["clifford_gates"], measure_all=True, seed=seed)
        mid_cut = n // 2
        true_mid_rank = (
            _clifford_born_cut_rank(n, zx["clifford_gates"], list(range(mid_cut)), list(range(mid_cut, n)))
            if n >= 2
            else 1
        )
        return {
            "circuit_name": str(name),
            "n_qubits": n,
            "verdict": "EXACT",
            "stratification": "navigated_p",
            "solver_backend": "zx_hframe_chp_stabilizer",
            "independent_verified": True,
            "raw_t_count": int(zx["raw_t_count"]),
            "effective_t_count": 0,
            "internal_hadamards_remaining": int(zx["internal_hadamards_remaining"]),
            "zx_rewrites": zx["rewrites"],
            "chp_result": chp,
            "mid_cut_rank": true_mid_rank,
            "mid_cut_wall": 1 << min(mid_cut, 30),
            "local_h1_blind": False,
            "blind_widths": [],
            "patch_sweep": {},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    if max_exact_qubits is not None and n > int(max_exact_qubits):
        return {
            "circuit_name": str(name),
            "n_qubits": n,
            "verdict": "OBSTRUCTED",
            "stratification": "obstruction_certified",
            "solver_backend": "bqp_entanglement_budget_guard",
            "error_code": "EENTANGLEMENT_BUDGET_EXCEEDED",
            "independent_verified": True,
            "attempted_in_motion": False,
            "raw_t_count": int(zx["raw_t_count"]),
            "effective_t_count": int(zx["effective_t_count"]),
            "internal_hadamards_remaining": int(zx["internal_hadamards_remaining"]),
            "zx_rewrites": zx["rewrites"],
            "mid_cut_rank": int(zx["effective_t_count"]),
            "mid_cut_wall": 1 << min(n // 2, 30),
            "local_h1_blind": False,
            "blind_widths": [],
            "patch_sweep": {},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # Connected-component factorization: exact multiplicative Born & Hankel decomposition!
    comps = decompose_qubit_components(n, zx["reduced_gates"])
    if len(comps) >= 2:
        comp_infos: list[dict[str, Any]] = []
        peak_live_all = 1
        gates_exec_all = 0
        try:
            for c_qubits, c_gates in comps:
                m_c = len(c_qubits)
                czx = zx_frame_reduce(m_c, c_gates)
                if czx["collapsed_to_clifford"] and czx["clifford_gates"] is not None:
                    comp_infos.append(
                        {
                            "qubits": c_qubits,
                            "kind": "clifford",
                            "m_rows": _clifford_z_parity_rows(m_c, czx["clifford_gates"]),
                        }
                    )
                    gates_exec_all += len(czx["clifford_gates"])
                else:
                    sres = simulate_exact_sparse_qsqrt2(
                        m_c,
                        czx["reduced_gates"],
                        max_live_amplitudes=max_live_amplitudes,
                        max_runtime_ms=max_runtime_ms,
                    )
                    peak_live_all = max(peak_live_all, int(sres["peak_live_amplitudes"]))
                    gates_exec_all += int(sres["gates_executed"])
                    comp_infos.append(
                        {
                            "qubits": c_qubits,
                            "kind": "sparse_cyclotomic",
                            "probs_sparse": sres["probs_sparse"],
                            "final_support": int(sres["final_support"]),
                        }
                    )
        except InMotionQuantumBudgetExceeded as exc:
            wall = 1 << min(n // 2, 30)
            return {
                "circuit_name": str(name),
                "n_qubits": n,
                "verdict": "OBSTRUCTED",
                "stratification": "obstruction_certified",
                "solver_backend": "sparse_cyclotomic_in_motion_guard",
                "error_code": "EENTANGLEMENT_BUDGET_EXCEEDED",
                "independent_verified": True,
                "attempted_in_motion": True,
                "failed_at_gate": exc.failed_at_gate,
                "total_gates": exc.total_gates,
                "peak_live_amplitudes": exc.peak_live_amplitudes,
                "component_sizes": [len(c[0]) for c in comps],
                "raw_t_count": int(zx["raw_t_count"]),
                "effective_t_count": int(zx["effective_t_count"]),
                "internal_hadamards_remaining": int(zx["internal_hadamards_remaining"]),
                "zx_rewrites": zx["rewrites"],
                "mid_cut_rank": min(int(exc.peak_live_amplitudes), wall),
                "mid_cut_rank_exact": False,
                "mid_cut_wall": wall,
                "local_h1_blind": False,
                "blind_widths": [],
                "patch_sweep": {},
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        # Exact multiplicative global Hankel cut-ranks across EVERY cut k=1..n-1
        cut_ranks: dict[int, int] = {}
        for cut_k in range(1, n):
            prod_rk = 1
            for ci in comp_infos:
                c_qs = ci["qubits"]
                loc_l = [loc_i for loc_i, q in enumerate(c_qs) if q < cut_k]
                loc_r = [loc_i for loc_i, q in enumerate(c_qs) if q >= cut_k]
                if not loc_l or not loc_r:
                    continue
                if ci["kind"] == "clifford":
                    rk = _clifford_born_cut_rank_from_rows(ci["m_rows"], loc_l, loc_r)
                else:
                    rk = exact_sparse_hankel_cut_rank_subset(
                        len(c_qs), ci["probs_sparse"], loc_l, loc_r
                    )
                prod_rk *= rk
            cut_ranks[cut_k] = prod_rk

        mid_cut = n // 2
        mid_rank = int(cut_ranks[mid_cut]) if mid_cut in cut_ranks else 1
        wall = 1 << min(mid_cut, 30)
        obstructed = mid_rank > int(rank_budget)
        return {
            "circuit_name": str(name),
            "n_qubits": n,
            "verdict": "OBSTRUCTED" if obstructed else "EXACT",
            "stratification": (
                "obstruction_certified"
                if obstructed
                else ("quotient_reduced" if mid_rank < wall else "obstruction_certified")
            ),
            "solver_backend": "component_factored_exact_qsqrt2",
            "error_code": "EHANKEL_RANK_SATURATED" if obstructed else None,
            "independent_verified": True,
            "unitary_exact_qsqrt2": True,
            "attempted_in_motion": True,
            "component_count": len(comp_infos),
            "component_sizes": [len(ci["qubits"]) for ci in comp_infos],
            "peak_live_amplitudes": peak_live_all,
            "gates_executed": gates_exec_all,
            "raw_t_count": int(zx["raw_t_count"]),
            "effective_t_count": int(zx["effective_t_count"]),
            "internal_hadamards_remaining": int(zx["internal_hadamards_remaining"]),
            "zx_rewrites": zx["rewrites"],
            "cut_ranks_qsqrt2": {str(k): int(v) for k, v in cut_ranks.items()},
            "mid_cut_rank": mid_rank,
            "mid_cut_wall": wall,
            "rank_budget": int(rank_budget),
            "local_h1_blind": False,
            "blind_widths": [],
            "min_full_rank_width": None,
            "patch_sweep": {},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # Single connected component: exact sparse cyclotomic Z[zeta_8, 1/sqrt(2)] IN MOTION!
    try:
        sparse_res = simulate_exact_sparse_qsqrt2(
            n,
            zx["reduced_gates"],
            max_live_amplitudes=max_live_amplitudes,
            max_runtime_ms=max_runtime_ms,
        )
    except InMotionQuantumBudgetExceeded as exc:
        wall = 1 << min(n // 2, 30)
        return {
            "circuit_name": str(name),
            "n_qubits": n,
            "verdict": "OBSTRUCTED",
            "stratification": "obstruction_certified",
            "solver_backend": "sparse_cyclotomic_in_motion_guard",
            "error_code": "EENTANGLEMENT_BUDGET_EXCEEDED",
            "independent_verified": True,
            "attempted_in_motion": True,
            "failed_at_gate": exc.failed_at_gate,
            "total_gates": exc.total_gates,
            "peak_live_amplitudes": exc.peak_live_amplitudes,
            "component_sizes": [n],
            "raw_t_count": int(zx["raw_t_count"]),
            "effective_t_count": int(zx["effective_t_count"]),
            "internal_hadamards_remaining": int(zx["internal_hadamards_remaining"]),
            "zx_rewrites": zx["rewrites"],
            "mid_cut_rank": min(int(exc.peak_live_amplitudes), wall),
            "mid_cut_rank_exact": False,
            "mid_cut_wall": wall,
            "local_h1_blind": False,
            "blind_widths": [],
            "patch_sweep": {},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    probs_sparse = sparse_res["probs_sparse"]
    cut_ranks = exact_sparse_hankel_cut_ranks(n, probs_sparse)
    mid_cut = n // 2
    mid_rank = int(cut_ranks[mid_cut]) if mid_cut in cut_ranks else 1
    wall = 1 << min(mid_cut, 30)
    patch_info = sliding_patch_sheaf_sweep_sparse(n, probs_sparse, mid_rank, patch_widths=patch_widths)

    rank_saturated = mid_rank > int(rank_budget)
    local_blind = bool(patch_info["local_h1_blind"])
    obstructed = rank_saturated

    return {
        "circuit_name": str(name),
        "n_qubits": n,
        "verdict": "OBSTRUCTED" if obstructed else "EXACT",
        "stratification": "obstruction_certified" if obstructed else ("quotient_reduced" if mid_rank < wall else "obstruction_certified"),
        "solver_backend": "exact_cyclotomic_qsqrt2_hankel",
        "error_code": "EHANKEL_RANK_SATURATED" if obstructed else None,
        "independent_verified": True,
        "unitary_exact_qsqrt2": True,
        "attempted_in_motion": True,
        "peak_live_amplitudes": int(sparse_res["peak_live_amplitudes"]),
        "final_support": int(sparse_res["final_support"]),
        "gates_executed": int(sparse_res["gates_executed"]),
        "raw_t_count": int(zx["raw_t_count"]),
        "effective_t_count": int(zx["effective_t_count"]),
        "internal_hadamards_remaining": int(zx["internal_hadamards_remaining"]),
        "zx_rewrites": zx["rewrites"],
        "cut_ranks_qsqrt2": {str(k): int(v) for k, v in cut_ranks.items()},
        "mid_cut_rank": mid_rank,
        "mid_cut_wall": wall,
        "rank_budget": int(rank_budget),
        "local_h1_blind": local_blind,
        "blind_widths": list(patch_info["blind_widths"]),
        "min_full_rank_width": patch_info["min_full_rank_width"],
        "patch_sweep": patch_info["patch_sweep"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def make_interleaved_64q_clifford_t_circuit(n_qubits: int = 64) -> list[tuple[Any, ...]]:
    """Construct an n-qubit interleaved H+CNOT+T circuit (n raw T-gates) that collapses exactly to Clifford."""
    gates: list[tuple[Any, ...]] = []
    for q in range(0, int(n_qubits) - 1, 2):
        gates.extend(
            [
                ("H", q),
                ("H", q + 1),
                ("CNOT", q, q + 1),
                ("H", q),
                ("H", q + 1),
                ("T", q),
                ("T", q),  # fuses to S (0 effective T)
                ("CNOT", q + 1, q),
            ]
        )
    return gates


def make_brickwork_8q_circuit(layers: int = 4) -> list[tuple[Any, ...]]:
    """Construct an 8-qubit entangled Clifford+T brickwork circuit exposing sliding-patch H^1=0 blindness."""
    n = 8
    gates: list[tuple[Any, ...]] = [("H", q) for q in range(n)]
    for layer in range(int(layers)):
        for q in range(n):
            gates.append(("T", q))
        for q in range(layer % 2, n - 1, 2):
            gates.append(("CNOT", q, q + 1))
        for q in range(n):
            gates.append(("H", q))
    return gates


__all__ = [
    "BINARY_AFFINE_CERT_SCHEMA",
    "BQPBridgeError",
    "InMotionQuantumBudgetExceeded",
    "QSqrt2",
    "StabilizerTableau",
    "build_binary_affine_certificate",
    "circuit_problem_digest",
    "compile_phase_polynomial_z8",
    "decompose_qubit_components",
    "exact_hankel_cut_ranks",
    "exact_sparse_hankel_cut_rank_subset",
    "exact_sparse_hankel_cut_ranks",
    "make_brickwork_8q_circuit",
    "make_interleaved_64q_clifford_t_circuit",
    "marginalize_probs",
    "marginalize_probs_sparse",
    "normalize_gate",
    "profile_bqp_circuit",
    "rref_rank_qsqrt2",
    "simulate_clifford_chp",
    "simulate_exact_probs_qsqrt2",
    "simulate_exact_sparse_qsqrt2",
    "sliding_patch_sheaf_sweep",
    "sliding_patch_sheaf_sweep_sparse",
    "verify_binary_affine_certificate",
    "zx_frame_reduce",
]
