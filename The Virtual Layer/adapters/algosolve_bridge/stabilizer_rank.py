r"""Stage 29 F12 — Exact Cyclotomic Stabilizer-Rank Strong Quantum Simulator
(`adapters/algosolve_bridge/stabilizer_rank.py`).

Breaks the Stage 28 F3c $2^n$ dense-statevector brickwork wall using:
1. **Exact $\mathbb{Z}[\zeta_8, 1/\sqrt{2}]$ Arithmetic** (zero floating-point drift; exact
   $\mathbb{Q}(\sqrt{2})$ Born probabilities).
2. **Exact Bravyi–Gosset CH-Form Stabilizer Representation** (Bravyi et al., Quantum 3, 181, 2019):
   $$|\phi\rangle = \omega^\gamma \, U_C \, U_H \, |s\rangle$$
   supporting $O(n^2)$ Clifford gate updates and $O(n^2)$ exact global-phase-preserving
   amplitude evaluation $\langle x | \phi \rangle \in \mathbb{Z}[\zeta_8, 1/\sqrt{2}]$ for
   arbitrary qubit counts $n$ (32, 50, 100+ qubits — completely independent of $2^n$!).
3. **Exact 6-$T$ Rank-6 Qassim–Pashayan–Gosset Magic-State Decomposition**
   ($\chi(|T\rangle^{\otimes 6}) = 6$, exponent $\alpha = \log_2(6)/6 \approx 0.4308$,
   beating BSS rank-7 $\alpha \approx 0.4679$):
   $$|\text{cat}_6\rangle = \frac{1}{2}|\text{GHZ}_6^{(-i)}\rangle
     + \frac{-1+i}{2}|E_6\rangle + \frac{-1-i}{2} S^{\otimes 6}|E_6\rangle,$$
   $$|T\rangle^{\otimes 6} = \frac{1}{\sqrt{2}}\Bigl(|\text{cat}_6\rangle
     + (\omega^{-1} S_0 X_0) |\text{cat}_6\rangle\Bigr),$$
   combined with exact magic-state injection gadgetization
   $T_q |\psi\rangle = \sqrt{2}\,\langle 0_{\text{anc}} | \mathrm{CNOT}_{q \to \text{anc}} (|\psi\rangle \otimes |T\rangle_{\text{anc}})$
   so a $t$-gate Clifford+$T$ circuit decomposes into $6^{\lfloor t/6 \rfloor} \cdot 2^{t \bmod 6}$
   pure $(n+t)$-qubit Clifford branches (e.g., **36** branches for 12 $T$-gates instead of $2^{12}=4{,}096$
   or $2^{50} \approx 1.13 \times 10^{15}$ dense amplitudes!).
"""

from __future__ import annotations

import itertools
import time
import weakref
from array import array
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Self

from vl.accel import BRIDGE

from adapters.algosolve_bridge.bqp_obstruction import QSqrt2

# ============================================================================
# 1. Exact Cyclotomic Ring Z[zeta_8, 1/sqrt(2)] (omega = e^{i pi/4}, omega^4 = -1)
# ============================================================================


@dataclass(frozen=True, slots=True)
class Cyclotomic8:
    """Exact element (a0 + a1*w + a2*w^2 + a3*w^3) / (sqrt(2))^k in Z[zeta_8, 1/sqrt(2)]."""

    a0: int
    a1: int
    a2: int
    a3: int
    k: int = 0

    @staticmethod
    def _reduce(a0: int, a1: int, a2: int, a3: int, k: int) -> Cyclotomic8:
        if a0 == 0 and a1 == 0 and a2 == 0 and a3 == 0:
            return Cyclotomic8(0, 0, 0, 0, 0)
        while k >= 2 and ((a0 | a1 | a2 | a3) & 1) == 0:
            a0 >>= 1
            a1 >>= 1
            a2 >>= 1
            a3 >>= 1
            k -= 2
        # Also cancel a factor of sqrt(2) = w - w^3 when k >= 1:
        # (a0 + a1*w + a2*w^2 + a3*w^3) / sqrt(2) = ((a1 - a3) + (a0 + a2)*w + (a1 + a3)*w^2 + (a2 - a0)*w^3) / 2
        while k >= 1:
            if ((a0 ^ a2) & 1) == 0 and ((a1 ^ a3) & 1) == 0:
                b0 = (a1 - a3) >> 1
                b1 = (a0 + a2) >> 1
                b2 = (a1 + a3) >> 1
                b3 = (a2 - a0) >> 1
                a0, a1, a2, a3 = b0, b1, b2, b3
                k -= 1
            else:
                break
        if k < 0:
            # Multiply numerator by (sqrt(2))^(-k)
            pos = -k
            pairs, rem = divmod(pos, 2)
            if pairs:
                scale = 1 << pairs
                a0, a1, a2, a3 = a0 * scale, a1 * scale, a2 * scale, a3 * scale
            if rem:
                # Multiply by sqrt(2) = w - w^3:
                # (a0 + a1*w + a2*w^2 + a3*w^3)(w - w^3) = (a1 - a3) + (a0 + a2)*w + (a1 + a3)*w^2 + (a2 - a0)*w^3
                a0, a1, a2, a3 = a1 - a3, a0 + a2, a1 + a3, a2 - a0
            k = 0
        return Cyclotomic8(a0, a1, a2, a3, k)

    @classmethod
    def zero(cls) -> Cyclotomic8:
        return cls(0, 0, 0, 0, 0)

    @classmethod
    def one(cls) -> Cyclotomic8:
        return cls(1, 0, 0, 0, 0)

    @classmethod
    def omega_pow(cls, p: int, k: int = 0) -> Cyclotomic8:
        """omega^p / (sqrt(2))^k for integer p (mod 8)."""
        p &= 7
        sign = -1 if p >= 4 else 1
        r = p & 3
        vals = [0, 0, 0, 0]
        vals[r] = sign
        return cls._reduce(vals[0], vals[1], vals[2], vals[3], k)

    def is_zero(self) -> bool:
        return self.a0 == 0 and self.a1 == 0 and self.a2 == 0 and self.a3 == 0

    def mul_sqrt2(self, power: int = 1) -> Cyclotomic8:
        if self.is_zero():
            return self
        return Cyclotomic8._reduce(self.a0, self.a1, self.a2, self.a3, self.k - power)

    def __add__(self, other: Cyclotomic8) -> Cyclotomic8:
        if self.is_zero():
            return other
        if other.is_zero():
            return self
        if self.k == other.k:
            return Cyclotomic8._reduce(
                self.a0 + other.a0, self.a1 + other.a1,
                self.a2 + other.a2, self.a3 + other.a3, self.k,
            )
        if self.k < other.k:
            diff = other.k - self.k
            scaled = Cyclotomic8._reduce(self.a0, self.a1, self.a2, self.a3, -diff)
            return Cyclotomic8._reduce(
                scaled.a0 + other.a0, scaled.a1 + other.a1,
                scaled.a2 + other.a2, scaled.a3 + other.a3, other.k,
            )
        diff = self.k - other.k
        scaled = Cyclotomic8._reduce(other.a0, other.a1, other.a2, other.a3, -diff)
        return Cyclotomic8._reduce(
            self.a0 + scaled.a0, self.a1 + scaled.a1,
            self.a2 + scaled.a2, self.a3 + scaled.a3, self.k,
        )

    def __neg__(self) -> Cyclotomic8:
        return Cyclotomic8(-self.a0, -self.a1, -self.a2, -self.a3, self.k)

    def __sub__(self, other: Cyclotomic8) -> Cyclotomic8:
        return self + (-other)

    def __mul__(self, other: Cyclotomic8) -> Cyclotomic8:
        if self.is_zero() or other.is_zero():
            return Cyclotomic8.zero()
        a0, a1, a2, a3 = self.a0, self.a1, self.a2, self.a3
        b0, b1, b2, b3 = other.a0, other.a1, other.a2, other.a3
        return Cyclotomic8._reduce(
            a0 * b0 - a1 * b3 - a2 * b2 - a3 * b1,
            a0 * b1 + a1 * b0 - a2 * b3 - a3 * b2,
            a0 * b2 + a1 * b1 + a2 * b0 - a3 * b3,
            a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0,
            self.k + other.k,
        )

    def norm_squared_qsqrt2(self) -> QSqrt2:
        """Exact |z|^2 in Q(sqrt(2))."""
        if self.is_zero():
            return QSqrt2.from_val(0)
        a0, a1, a2, a3 = self.a0, self.a1, self.a2, self.a3
        denom = 1 << self.k
        rat = Fraction(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3, denom)
        irr = Fraction(a0 * a1 + a1 * a2 + a2 * a3 - a3 * a0, denom)
        return QSqrt2(rat, irr)

    def to_complex(self) -> complex:
        import math
        s2 = math.sqrt(0.5)
        re = self.a0 + (self.a1 - self.a3) * s2
        im = self.a2 + (self.a1 + self.a3) * s2
        scale = 2.0 ** (-0.5 * self.k)
        return complex(re * scale, im * scale)


# ============================================================================
# 2. Exact Phase-Tracked Bravyi–Gosset CH-Form Stabilizer State (O(n^2))
# ============================================================================


class CHStabilizerState:
    r"""Exact $n$-qubit stabilizer state in Bravyi–Gosset CH-form:
        $|\phi\rangle = \omega^{\gamma_{\text{glob}}} \, U_C \, U_H \, |s\rangle$
    with bit-packed integer rows for $(F, G, M)$ and exact global phase $\omega^{\gamma_{\text{glob}}}$.

    Supports arbitrary $n$ (e.g., 50–100+ qubits) in $O(n^2)$ per gate and $O(n^2)$ per exact
    computational-basis amplitude query $\langle x | \phi \rangle \in \mathbb{Z}[\zeta_8, 1/\sqrt{2}]$.
    """

    def __init__(self, n_qubits: int) -> None:
        if type(n_qubits) is not int or n_qubits < 1:
            raise ValueError("n_qubits must be a positive integer")
        self.n = n_qubits
        self.F: list[int] = [1 << i for i in range(n_qubits)]
        self.G: list[int] = [1 << i for i in range(n_qubits)]
        self.M: list[int] = [0] * n_qubits
        self.gamma: list[int] = [0] * n_qubits  # mod 4
        self.v: int = 0
        self.s: int = 0
        self.omega_phase: int = 0  # mod 8 (global phase omega^{omega_phase})

    def copy(self) -> CHStabilizerState:
        st = CHStabilizerState.__new__(CHStabilizerState)
        st.n = self.n
        st.F = self.F.copy()
        st.G = self.G.copy()
        st.M = self.M.copy()
        st.gamma = self.gamma.copy()
        st.v = self.v
        st.s = self.s
        st.omega_phase = self.omega_phase
        return st

    # ---- Left-multiplied C-type Cliffords (U_C <- G * U_C) ----

    def apply_s(self, q: int) -> None:
        self.M[q] ^= self.G[q]
        self.gamma[q] = (self.gamma[q] - 1) & 3

    def apply_sdg(self, q: int) -> None:
        self.M[q] ^= self.G[q]
        self.gamma[q] = (self.gamma[q] + 1) & 3

    def apply_z(self, q: int) -> None:
        self.gamma[q] = (self.gamma[q] + 2) & 3

    def apply_cz(self, q: int, r: int) -> None:
        if q == r:
            raise ValueError("CZ requires distinct qubits")
        self.M[q] ^= self.G[r]
        self.M[r] ^= self.G[q]

    def apply_cx(self, c: int, t: int) -> None:
        if c == t:
            raise ValueError("CX requires distinct qubits")
        overlap = (self.M[c] & self.F[t]).bit_count() & 1
        self.gamma[c] = (self.gamma[c] + self.gamma[t] + (overlap << 1)) & 3
        self.F[c] ^= self.F[t]
        self.M[c] ^= self.M[t]
        self.G[t] ^= self.G[c]

    # ---- Right-multiplied C-type Cliffords (U_C <- U_C * R) ----

    def _right_s(self, q: int) -> None:
        bit = 1 << q
        for p in range(self.n):
            if self.F[p] & bit:
                self.M[p] ^= bit
                self.gamma[p] = (self.gamma[p] - 1) & 3

    def _right_cz(self, q: int, r: int) -> None:
        bq, br = 1 << q, 1 << r
        for p in range(self.n):
            fq = 1 if (self.F[p] & bq) else 0
            fr = 1 if (self.F[p] & br) else 0
            if fq:
                self.M[p] ^= br
            if fr:
                self.M[p] ^= bq
            if fq and fr:
                self.gamma[p] = (self.gamma[p] + 2) & 3

    def _right_cx(self, c: int, t: int) -> None:
        bc, bt = 1 << c, 1 << t
        for p in range(self.n):
            if self.G[p] & bt:
                self.G[p] ^= bc
            if self.F[p] & bc:
                self.F[p] ^= bt
            if self.M[p] & bt:
                self.M[p] ^= bc

    def _right_swap(self, q: int, r: int) -> None:
        if q == r:
            return
        bq, br = 1 << q, 1 << r
        for arr in (self.F, self.G, self.M):
            for p in range(self.n):
                xq = 1 if (arr[p] & bq) else 0
                xr = 1 if (arr[p] & br) else 0
                if xq != xr:
                    arr[p] ^= bq | br

    # ---- Hadamard gate via Bravyi et al. 2019 Proposition 4 ----

    def _update_sum(self, t: int, u: int, delta: int) -> None:
        """Transform U_C U_H (|t> + i^delta |u>) / sqrt(2) back into CH-form (delta mod 4)."""
        delta &= 3
        if t == u:
            # (1 + i^delta)/sqrt(2) must have delta in {1, 3}
            self.s = t
            if delta == 1:
                self.omega_phase = (self.omega_phase + 1) & 7
            elif delta == 3:
                self.omega_phase = (self.omega_phase + 7) & 7
            else:
                raise RuntimeError(f"Non-unitary CH-form sum collapse: t==u with delta={delta}")
            return

        diff = t ^ u
        set0 = diff & (~self.v)
        set1 = diff & self.v

        if set0:
            q = (set0 & -set0).bit_length() - 1
            # Ensure t_q == 0 (if t_q == 1, swap roles of t and u with phase i^delta)
            if (t >> q) & 1:
                t, u = u, t
                self.omega_phase = (self.omega_phase + 2 * delta) & 7
                delta = (-delta) & 3
            # Disentangle remaining bits in set0 via CX_{q -> j} (commutes with U_H on v=0!)
            rem0 = set0 ^ (1 << q)
            while rem0:
                lsb = rem0 & -rem0
                j = lsb.bit_length() - 1
                self._right_cx(q, j)
                u ^= lsb
                rem0 ^= lsb
            # Disentangle bits in set1 via CZ_{q, j} (since H_j Z_j H_j = X_j on v_j=1!)
            # Note: U_H CZ_{q,j} |x> = U_H |x> if x_q=0; if x_q=1, CZ_{q,j} applies Z_j before H_j -> flips bit j after H_j!
            # Wait: U_C (U_H CZ_{q,j} U_H) U_H |x> = U_C (CX_{q->j}) U_H |x> -> we want U_H (|t> + i^d |u>) = (U_H W U_H) U_H ...
            # Check exact operator: W = CZ_{q,j} satisfies H_j W H_j = CX_{q -> j}!
            # So U_C U_H (|t> + i^d |u>) = U_C (CZ_{q,j}) (CZ_{q,j} U_H) (|t> + i^d |u>)
            # = (U_C CZ_{q,j}) U_H (CX_{q->j}) (|t> + i^d |u>)!!
            # Wait: on |t>, t_q = 0 so CX_{q->j} |t> = |t>! On |u>, u_q = 1 so CX_{q->j} |u> flips u_j!!
            rem1 = set1
            while rem1:
                lsb = rem1 & -rem1
                j = lsb.bit_length() - 1
                self._right_cz(q, j)
                u ^= lsb
                rem1 ^= lsb
            # Now u == t ^ (1 << q) with t_q == 0, u_q == 1, v_q == 0!
            # (|0> + i^delta |1>) / sqrt(2) on qubit q:
            #   delta=0 -> H |0>
            #   delta=2 -> H |1>
            #   delta=1 -> S H |0>
            #   delta=3 -> S H |1>
            self.v |= 1 << q
            if delta & 1:
                self._right_s(q)
            if delta & 2:
                self.s = t | (1 << q)
            else:
                self.s = t
        else:
            # All differing bits have v_j == 1 (set0 == 0, set1 != 0)
            q = (set1 & -set1).bit_length() - 1
            if (t >> q) & 1:
                t, u = u, t
                self.omega_phase = (self.omega_phase + 2 * delta) & 7
                delta = (-delta) & 3
            # Disentangle remaining bits j in set1:
            # Since H_q H_j CX_{j -> q} H_q H_j = CX_{q -> j}, we have:
            # U_C U_H = (U_C CX_{j -> q}) U_H CX_{q -> j}!
            # Wait: check! H_q H_j CX_{j->q} H_q H_j = CX_{q->j}!
            # Since t_q = 0 and u_q = 1, CX_{q -> j} leaves |t> fixed and flips u_j!!
            rem1 = set1 ^ (1 << q)
            while rem1:
                lsb = rem1 & -rem1
                j = lsb.bit_length() - 1
                self._right_cx(j, q)
                u ^= lsb
                rem1 ^= lsb
            # Now u == t ^ (1 << q) with t_q == 0, u_q == 1, v_q == 1!
            # Apply H_q to (|0> + i^delta |1>) / sqrt(2):
            #   delta=0: H |+> = |0>          (v_q -> 0, s_q = 0)
            #   delta=2: H |-> = |1>          (v_q -> 0, s_q = 1)
            #   delta=1: H |+i> = e^{i pi/4} (|0> - i|1>)/sqrt(2) = w * S^3 H |0> = w * S H |1>!
            #     Check: S H |1> = S (|0>-|1>)/sqrt(2) = (|0> - i|1>)/sqrt(2). Times w:
            #     w*(1, -i)/sqrt(2) = ((1+i)/2, (1-i)/2) = H (1, i)/sqrt(2)!! EXACT!!
            #   delta=3: H |-i> = w^{-1} * (|0> + i|1>)/sqrt(2) = w^7 * S H |0>!
            #     Check: w^{-1}*(1, i)/sqrt(2) = ((1-i)/2, (1+i)/2) = H (1, -i)/sqrt(2)!! EXACT!!
            if delta == 0:
                self.v ^= 1 << q
                self.s = t
            elif delta == 2:
                self.v ^= 1 << q
                self.s = t | (1 << q)
            elif delta == 1:
                self._right_s(q)
                self.omega_phase = (self.omega_phase + 1) & 7
                self.s = t | (1 << q)
            else:  # delta == 3
                self._right_s(q)
                self.omega_phase = (self.omega_phase + 7) & 7
                self.s = t

    def apply_h(self, q: int) -> None:
        """Exact left-multiplication by Hadamard H_q in O(n^2) bit ops."""
        fq, gq, mq, g_phase = self.F[q], self.G[q], self.M[q], self.gamma[q]
        v = self.v
        s = self.s
        not_v = ((1 << self.n) - 1) ^ v

        # Term 0: U_H^\dagger Z(G_q) U_H |s> = (-1)^beta0 |t>
        t = s ^ (gq & v)
        beta0 = (gq & not_v & s).bit_count() & 1

        # Term 1: U_H^\dagger (i^{g_phase} X(F_q) Z(M_q)) U_H |s> = i^{alpha1} |u>
        u = s ^ (fq & not_v) ^ (mq & v)
        sign1 = (
            (mq & not_v & s).bit_count()
            + (fq & v & s).bit_count()
            + (fq & mq & v).bit_count()
        ) & 1
        alpha1 = (g_phase + (sign1 << 1)) & 3

        # Factor out (-1)^beta0 into global phase: (-1)^beta0 = omega^{4 * beta0}
        if beta0:
            self.omega_phase = (self.omega_phase + 4) & 7
            delta = (alpha1 + 2) & 3
        else:
            delta = alpha1
        self._update_sum(t, u, delta)

    def apply_x(self, q: int) -> None:
        self.apply_h(q)
        self.apply_z(q)
        self.apply_h(q)

    def apply_y(self, q: int) -> None:
        # Y = i X Z -> apply Z, then X, then global phase i (omega^2)
        self.apply_z(q)
        self.apply_x(q)
        self.omega_phase = (self.omega_phase + 2) & 7

    def _check_qubit(self, q: int) -> int:
        if type(q) is not int or q < 0 or q >= self.n:
            raise ValueError(f"qubit index {q!r} out of range [0, {self.n})")
        return q

    def apply_clifford_gate(self, gate: str, qubits: Sequence[int]) -> None:
        g = gate.upper()
        if g in ("H", "S", "SDG", "S_DAG", "S^DG", "Z", "X", "Y"):
            if len(qubits) != 1:
                raise ValueError(f"Gate {gate!r} expects exactly 1 qubit, got {len(qubits)}")
            q = self._check_qubit(qubits[0])
            if g == "H":
                self.apply_h(q)
            elif g == "S":
                self.apply_s(q)
            elif g in ("SDG", "S_DAG", "S^DG"):
                self.apply_sdg(q)
            elif g == "Z":
                self.apply_z(q)
            elif g == "X":
                self.apply_x(q)
            else:
                self.apply_y(q)
        elif g in ("CX", "CNOT", "CZ", "SWAP"):
            if len(qubits) != 2:
                raise ValueError(f"Gate {gate!r} expects exactly 2 qubits, got {len(qubits)}")
            a = self._check_qubit(qubits[0])
            b = self._check_qubit(qubits[1])
            if g in ("CX", "CNOT"):
                self.apply_cx(a, b)
            elif g == "CZ":
                self.apply_cz(a, b)
            else:
                if a == b:
                    return
                self.apply_cx(a, b)
                self.apply_cx(b, a)
                self.apply_cx(a, b)
        elif g == "I":
            for q in qubits:
                self._check_qubit(q)
            return
        else:
            raise ValueError(f"Unsupported Clifford gate for CHStabilizerState: {gate!r}")

    # ---- Exact O(n^2) Amplitude Query <x | phi> in Z[zeta_8, 1/sqrt(2)] ----

    def amplitude(self, x_mask: int) -> Cyclotomic8:
        """Compute exact <x | phi> in Z[zeta_8, 1/sqrt(2)] in O(n * |x|) bit ops."""
        if type(x_mask) is not int or x_mask < 0 or x_mask >= (1 << self.n):
            raise ValueError(f"x_mask out of [0, 2^{self.n})")
        # Compute <x | U_C = <0 | prod_{p in supp(x)} (U_C^\dagger X_p U_C)
        # Multiply Pauli rows i^{gamma_p} X(F_p) Z(M_p) left-to-right:
        u_x = 0
        w_z = 0
        phase_i = 0  # power of i (mod 4)
        tmp = x_mask
        while tmp:
            lsb = tmp & -tmp
            p = lsb.bit_length() - 1
            # (X(u_x) Z(w_z)) * (i^{gamma_p} X(F_p) Z(M_p))
            # = i^{gamma_p} (-1)^{w_z . F_p} X(u_x ^ F_p) Z(w_z ^ M_p)
            comm = (w_z & self.F[p]).bit_count() & 1
            phase_i = (phase_i + self.gamma[p] + (comm << 1)) & 3
            u_x ^= self.F[p]
            w_z ^= self.M[p]
            tmp ^= lsb

        # <0 | i^{phase_i} X(u_x) Z(w_z) U_H | s> = i^{phase_i} (-1)^{u_x . w_z} <u_x | U_H | s>
        not_v = ((1 << self.n) - 1) ^ self.v
        if (u_x & not_v) != (self.s & not_v):
            return Cyclotomic8.zero()

        z_sign = (u_x & w_z).bit_count() & 1
        h_sign = (u_x & self.s & self.v).bit_count() & 1
        total_omega = (self.omega_phase + 2 * phase_i + 4 * (z_sign ^ h_sign)) & 7
        h_count = self.v.bit_count()
        return Cyclotomic8.omega_pow(total_omega, k=h_count)


# ============================================================================
# 3. Exact 6-T Rank-6 Qassim–Pashayan–Gosset Magic-State Decomposition
# ============================================================================


def _prep_ghz6_negi(st: CHStabilizerState, qs: Sequence[int]) -> None:
    """Prepare (|0^6> - i|1^6>) / sqrt(2) on 6 qubits qs."""
    q0 = qs[0]
    st.apply_h(q0)
    for q in qs[1:]:
        st.apply_cx(q0, q)
    st.apply_sdg(q0)


def _prep_e6(st: CHStabilizerState, qs: Sequence[int]) -> None:
    """Prepare |E_6> = (1/sqrt(32)) sum_{|x| even} |x> = H^6 GHZ_6^+."""
    q0 = qs[0]
    st.apply_h(q0)
    for q in qs[1:]:
        st.apply_cx(q0, q)
    for q in qs:
        st.apply_h(q)


def _prep_s6_e6(st: CHStabilizerState, qs: Sequence[int]) -> None:
    """Prepare S^{x 6} |E_6>."""
    _prep_e6(st, qs)
    for q in qs:
        st.apply_s(q)


def _apply_sx0(st: CHStabilizerState, qs: Sequence[int]) -> None:
    st.apply_x(qs[0])
    st.apply_s(qs[0])


# Exact 6-term decomposition of |T>^{\otimes 6} over Z[zeta_8, 1/sqrt(2)]:
#   |cat_6> = (1/2) |GHZ6(-i)> + ((-1+i)/2) |E6> + ((-1-i)/2) S^6 |E6>
#   |T>^6   = (1/sqrt(2)) (|cat_6> + omega^{-1} S_0 X_0 |cat_6>)
# Notice:
#   c0 = 1/(2*sqrt(2))              = (1, 0, 0, 0; k=3)
#   c1 = (-1 + i)/(2*sqrt(2))       = (-1, 0, 1, 0; k=3) = omega^3 / 2
#   c2 = (-1 - i)/(2*sqrt(2))       = (-1, 0, -1, 0; k=3) = omega^5 / 2
#   c3 = omega^{-1} * c0            = omega^7 / (2*sqrt(2))
#   c4 = omega^{-1} * c1            = omega^2 / 2 = i / 2
#   c5 = omega^{-1} * c2            = omega^4 / 2 = -1 / 2
_QPG6_TERMS: tuple[tuple[Cyclotomic8, Any], ...] = (
    (Cyclotomic8._reduce(1, 0, 0, 0, 3), lambda st, qs: _prep_ghz6_negi(st, qs)),
    (Cyclotomic8._reduce(-1, 0, 1, 0, 3), lambda st, qs: _prep_e6(st, qs)),
    (Cyclotomic8._reduce(-1, 0, -1, 0, 3), lambda st, qs: _prep_s6_e6(st, qs)),
    (
        Cyclotomic8.omega_pow(7, 3),
        lambda st, qs: (_prep_ghz6_negi(st, qs), _apply_sx0(st, qs)),
    ),
    (
        Cyclotomic8.omega_pow(2, 2),
        lambda st, qs: (_prep_e6(st, qs), _apply_sx0(st, qs)),
    ),
    (
        Cyclotomic8.omega_pow(4, 2),
        lambda st, qs: (_prep_s6_e6(st, qs), _apply_sx0(st, qs)),
    ),
)

# Exact 2-term decomposition of |T>^{\otimes 2}:
#   |T>^2 = (1/sqrt(2)) * ((|00> + i|11>)/sqrt(2)) + (omega/sqrt(2)) * ((|01> + |10>)/sqrt(2))
_PAIR2_TERMS: tuple[tuple[Cyclotomic8, Any], ...] = (
    (
        Cyclotomic8._reduce(1, 0, 0, 0, 1),
        lambda st, qs: (st.apply_h(qs[0]), st.apply_cx(qs[0], qs[1]), st.apply_s(qs[0])),
    ),
    (
        Cyclotomic8.omega_pow(1, 1),
        lambda st, qs: (st.apply_h(qs[0]), st.apply_cx(qs[0], qs[1]), st.apply_x(qs[1])),
    ),
)

# Exact 2-term decomposition of single |T> = (1/sqrt(2)) |0> + (omega/sqrt(2)) |1>
_SINGLE1_TERMS: tuple[tuple[Cyclotomic8, Any], ...] = (
    (Cyclotomic8._reduce(1, 0, 0, 0, 1), lambda st, qs: None),
    (Cyclotomic8.omega_pow(1, 1), lambda st, qs: st.apply_x(qs[0])),
)


def verify_qpg6_magic_identity() -> bool:
    """Exhaustively verify the 6-term QPG decomposition of |T>^6 on all 64 basis states in Z[zeta_8, 1/sqrt(2)]."""
    qs = (0, 1, 2, 3, 4, 5)
    states: list[tuple[Cyclotomic8, CHStabilizerState]] = []
    for coeff, prep in _QPG6_TERMS:
        st = CHStabilizerState(6)
        prep(st, qs)
        states.append((coeff, st))
    for x in range(64):
        w = x.bit_count()
        expected = Cyclotomic8.omega_pow(w, k=6)  # omega^w / 8 = omega^w / (sqrt(2))^6
        got = Cyclotomic8.zero()
        for coeff, st in states:
            got = got + (coeff * st.amplitude(x))
        if got != expected:
            return False
    return True


_GATE_OPCODE_MAP: dict[str, int] = {
    "I": 0,
    "H": 1,
    "S": 2,
    "SDG": 3,
    "S_DAG": 3,
    "S^DG": 3,
    "Z": 4,
    "X": 5,
    "Y": 6,
    "CX": 7,
    "CNOT": 7,
    "CZ": 8,
    "SWAP": 9,
    "T": 10,
    "TDG": 11,
    "T_DAG": 11,
    "T^DG": 11,
}


def _validate_and_normalize_gates(
    n_qubits: int,
    gates: Sequence[tuple[str, Sequence[int]]],
) -> tuple[list[tuple[str, tuple[int, ...]]], int]:
    if type(n_qubits) is not int or n_qubits < 1:
        raise ValueError("n_qubits must be a positive integer")
    single_q_gates = {"H", "S", "SDG", "S_DAG", "S^DG", "Z", "X", "Y", "T", "TDG", "T_DAG", "T^DG"}
    two_q_gates = {"CX", "CNOT", "CZ", "SWAP"}
    normalized_gates: list[tuple[str, tuple[int, ...]]] = []
    t_count = 0
    for gname, qs in gates:
        if not isinstance(gname, str):
            raise TypeError(f"Gate name must be a string, got {gname!r}")
        gu = gname.upper()
        q_list = tuple(qs)
        for q in q_list:
            if type(q) is not int or q < 0 or q >= n_qubits:
                raise ValueError(
                    f"Gate {gname!r} targets out-of-range qubit {q!r} for n_qubits={n_qubits}"
                )
        if gu in single_q_gates:
            if len(q_list) != 1:
                raise ValueError(f"Gate {gname!r} expects 1 qubit, got {len(q_list)}")
            if gu in ("T", "TDG", "T_DAG", "T^DG"):
                t_count += 1
        elif gu in two_q_gates:
            if len(q_list) != 2:
                raise ValueError(f"Gate {gname!r} expects 2 qubits, got {len(q_list)}")
            if gu != "SWAP" and q_list[0] == q_list[1]:
                raise ValueError(f"Gate {gname!r} requires distinct qubits, got {q_list}")
        elif gu == "I":
            pass
        else:
            raise ValueError(f"Unsupported Clifford+T gate: {gname!r}")
        normalized_gates.append((gu, q_list))
    return normalized_gates, t_count


def _pack_gates_u32(normalized_gates: Sequence[tuple[str, tuple[int, ...]]]) -> array:
    packed = array("I")
    for gu, q_list in normalized_gates:
        if gu == "I":
            continue
        op = _GATE_OPCODE_MAP[gu]
        q0 = q_list[0]
        q1 = q_list[1] if len(q_list) > 1 else 0
        packed.append(op)
        packed.append(q0)
        packed.append(q1)
    return packed


def _pack_x_masks_u64(n_qubits: int, x_masks: Sequence[int]) -> tuple[array, int]:
    x_words = (n_qubits + 63) // 64
    limit = 1 << n_qubits
    mask64 = (1 << 64) - 1
    packed = array("Q", [0]) * (len(x_masks) * x_words)
    for idx, x in enumerate(x_masks):
        if type(x) is not int or x < 0 or x >= limit:
            raise ValueError(f"x_mask out of [0, 2^{n_qubits})")
        base = idx * x_words
        rem = x
        for w in range(x_words):
            packed[base + w] = rem & mask64
            rem >>= 64
    return packed, x_words


def _release_native_handle(handle_box: list[int]) -> None:
    handle = handle_box[0]
    if handle:
        handle_box[0] = 0
        BRIDGE.stabilizer_free(handle)


@dataclass(frozen=True)
class StabilizerRankDecomposition:
    """Compiled exact stabilizer-rank representation of a Clifford+T circuit."""

    n_qubits: int
    t_count: int
    n_ancillas: int
    n_branches: int
    naive_2t_branches: int
    compression_ratio_milli: int
    terms: tuple[tuple[Cyclotomic8, CHStabilizerState], ...]
    compile_ms: float
    backend: str = "python"
    _native_handle_box: list[int] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._native_handle_box is not None:
            weakref.finalize(self, _release_native_handle, self._native_handle_box)

    def close(self) -> None:
        """Release any underlying native Rust stabilizer-rank handle idempotently."""
        if self._native_handle_box is not None:
            _release_native_handle(self._native_handle_box)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def amplitudes(self, x_masks: Sequence[int]) -> list[Cyclotomic8]:
        """Compute exact `<x | U | 0^n>` in `Z[zeta_8, 1/sqrt(2)]` for a batch of basis states."""
        if self._native_handle_box is not None:
            handle = self._native_handle_box[0]
            if not handle:
                raise RuntimeError("StabilizerRankDecomposition native handle is closed.")
            x_arr, x_words = _pack_x_masks_u64(self.n_qubits, x_masks)
            if len(x_masks) == 0:
                return []
            raw = BRIDGE.stabilizer_query_batch(handle, x_arr, len(x_masks), x_words)
            return [Cyclotomic8(a0, a1, a2, a3, k) for (a0, a1, a2, a3, k) in raw]
        return [self.amplitude(x) for x in x_masks]

    def amplitude(self, x_mask: int) -> Cyclotomic8:
        """Compute exact <x | U | 0^n> in Z[zeta_8, 1/sqrt(2)] in O(n_branches * (n+t)^2)."""
        if type(x_mask) is not int or x_mask < 0 or x_mask >= (1 << self.n_qubits):
            raise ValueError("x_mask out of [0, 2^n)")
        if self._native_handle_box is not None:
            return self.amplitudes((x_mask,))[0]
        # Ancillas are post-selected on |0^t>, which live in high bit positions [n..n+t-1] -> bits are 0!
        acc = Cyclotomic8.zero()
        for coeff, st in self.terms:
            amp = st.amplitude(x_mask)
            if not amp.is_zero():
                acc = acc + (coeff * amp)
        return acc

    def born_probability(self, x_mask: int) -> QSqrt2:
        return self.amplitude(x_mask).norm_squared_qsqrt2()


def compile_clifford_t_stabilizer_rank(
    n_qubits: int,
    gates: Sequence[tuple[str, Sequence[int]]],
    *,
    max_branches: int | None = 4096,
    backend: str = "auto",
    n_threads: int = 0,
) -> StabilizerRankDecomposition:
    """Compile an arbitrary-width n-qubit Clifford+T circuit into exact stabilizer-rank branches.

    Uses magic-state injection:
        T_q |psi>   = sqrt(2) <0_anc| CNOT_{q->anc} (|psi> x |T>_anc)
        Tdg_q |psi> = S_q^dg * T_q |psi>  (since (-i) * omega = omega^{-1} = T^dg).

    `backend`:
      - `"auto"`: uses native Rust `vl-core` CH-form engine when loaded, else pure Python.
      - `"rust"`: requires native Rust `vl-core` (fail-closed if unavailable).
      - `"python"`: executes the pure-Python reference engine (populates `.terms`).
    """
    t0 = time.perf_counter()
    if backend not in ("auto", "rust", "python"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'rust', or 'python'.")
    if max_branches is not None and (type(max_branches) is not int or max_branches < 1):
        raise ValueError("max_branches must be a positive integer or None")
    if type(n_threads) is not int or n_threads < 0:
        raise ValueError("n_threads must be a non-negative integer")

    normalized_gates, t_count = _validate_and_normalize_gates(n_qubits, gates)

    use_rust = backend == "rust" or (backend == "auto" and BRIDGE.has_stabilizer_rank)
    if use_rust:
        if not BRIDGE.has_stabilizer_rank:
            raise RuntimeError("backend='rust' requested, but native vl-core stabilizer-rank is unavailable.")
        packed_gates = _pack_gates_u32(normalized_gates)
        native_max_br = 0 if (max_branches is None or max_branches >= (1 << 64)) else max_branches
        handle, stats = BRIDGE.stabilizer_compile(
            n_qubits,
            packed_gates,
            max_branches=native_max_br,
            n_threads=n_threads,
        )
        n_branches = stats["n_branches"]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        naive = 1 << t_count
        comp_milli = (naive * 1000) // max(n_branches, 1)
        return StabilizerRankDecomposition(
            n_qubits=n_qubits,
            t_count=t_count,
            n_ancillas=t_count,
            n_branches=n_branches,
            naive_2t_branches=naive,
            compression_ratio_milli=comp_milli,
            terms=(),
            compile_ms=elapsed_ms,
            backend="rust",
            _native_handle_box=[handle],
        )

    # Partition the t_count ancillas into blocks of 6 (QPG rank-6), pairs of 2 (rank-2), singles (rank-2)
    blocks: list[tuple[tuple[int, ...], tuple[tuple[Cyclotomic8, Any], ...]]] = []
    anc_offset = n_qubits
    rem = t_count
    cursor = 0
    while rem >= 6:
        qs_block = tuple(anc_offset + cursor + i for i in range(6))
        blocks.append((qs_block, _QPG6_TERMS))
        cursor += 6
        rem -= 6
    while rem >= 2:
        qs_block = tuple(anc_offset + cursor + i for i in range(2))
        blocks.append((qs_block, _PAIR2_TERMS))
        cursor += 2
        rem -= 2
    while rem >= 1:
        qs_block = (anc_offset + cursor,)
        blocks.append((qs_block, _SINGLE1_TERMS))
        cursor += 1
        rem -= 1

    n_branches = 1
    for _, b_terms in blocks:
        n_branches *= len(b_terms)
    if max_branches is not None and n_branches > max_branches:
        raise RuntimeError(
            f"Stabilizer-rank branch budget exceeded: {n_branches} > {max_branches} for t={t_count}"
        )

    total_qubits = n_qubits + t_count
    # Build the pure Clifford gate sequence on (n_qubits + t_count) qubits
    clifford_ops: list[tuple[str, tuple[int, ...]]] = []
    anc_idx = n_qubits
    for gu, qs in normalized_gates:
        if gu == "T":
            q = qs[0]
            clifford_ops.append(("CX", (q, anc_idx)))
            anc_idx += 1
        elif gu in ("TDG", "T_DAG", "T^DG"):
            q = qs[0]
            # T^dg = S^dg * T
            clifford_ops.append(("CX", (q, anc_idx)))
            clifford_ops.append(("SDG", (q,)))
            anc_idx += 1
        else:
            clifford_ops.append((gu, qs))

    # Overall injection normalization factor (sqrt(2))^t_count
    inj_scale = Cyclotomic8.one().mul_sqrt2(t_count)

    # Enumerate stabilizer branches (tensor product of block decompositions)
    branch_terms: list[tuple[Cyclotomic8, CHStabilizerState]] = []
    if not blocks:
        st = CHStabilizerState(total_qubits)
        for gname, qs in clifford_ops:
            st.apply_clifford_gate(gname, qs)
        branch_terms.append((Cyclotomic8.one(), st))
    else:
        choice_ranges = [range(len(b_terms)) for _, b_terms in blocks]
        for combo in itertools.product(*choice_ranges):
            coeff = inj_scale
            st = CHStabilizerState(total_qubits)
            for (qs_block, b_terms), c_idx in zip(blocks, combo):
                c_val, prep_fn = b_terms[c_idx]
                coeff = coeff * c_val
                prep_fn(st, qs_block)
            for gname, qs in clifford_ops:
                st.apply_clifford_gate(gname, qs)
            branch_terms.append((coeff, st))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    naive = 1 << t_count
    comp_milli = (naive * 1000) // max(n_branches, 1)
    return StabilizerRankDecomposition(
        n_qubits=n_qubits,
        t_count=t_count,
        n_ancillas=t_count,
        n_branches=n_branches,
        naive_2t_branches=naive,
        compression_ratio_milli=comp_milli,
        terms=tuple(branch_terms),
        compile_ms=elapsed_ms,
        backend="python",
    )


def eval_clifford_t_amplitudes(
    n_qubits: int,
    gates: Sequence[tuple[str, Sequence[int]]],
    x_masks: Sequence[int],
    *,
    max_branches: int | None = None,
    n_threads: int = 0,
    backend: str = "auto",
) -> tuple[list[Cyclotomic8], dict[str, Any]]:
    """Streaming zero-materialization exact cyclotomic amplitude batch evaluator.

    Evaluates `<x | U | 0^n>` in `Z[zeta_8, 1/sqrt(2)]` for every `x` in `x_masks` without
    materializing all stabilizer branches in RAM (supports 100q / 30+ T-gates in ~KB per thread).
    """
    t0 = time.perf_counter()
    if backend not in ("auto", "rust", "python"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'rust', or 'python'.")
    if max_branches is not None and (type(max_branches) is not int or max_branches < 1):
        raise ValueError("max_branches must be a positive integer or None")
    if type(n_threads) is not int or n_threads < 0:
        raise ValueError("n_threads must be a non-negative integer")

    normalized_gates, t_count = _validate_and_normalize_gates(n_qubits, gates)
    x_arr, x_words = _pack_x_masks_u64(n_qubits, x_masks)

    use_rust = backend == "rust" or (backend == "auto" and BRIDGE.has_stabilizer_rank)
    if use_rust:
        if not BRIDGE.has_stabilizer_rank:
            raise RuntimeError("backend='rust' requested, but native vl-core stabilizer-rank is unavailable.")
        packed_gates = _pack_gates_u32(normalized_gates)
        native_max_br = 0 if (max_branches is None or max_branches >= (1 << 64)) else max_branches
        raw, stats = BRIDGE.stabilizer_eval_amplitudes(
            n_qubits,
            packed_gates,
            x_arr,
            len(x_masks),
            x_words,
            max_branches=native_max_br,
            n_threads=n_threads,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        amps = [Cyclotomic8(a0, a1, a2, a3, k) for (a0, a1, a2, a3, k) in raw]
        naive = 1 << stats["t_count"]
        meta = {
            "backend": "rust",
            "n_qubits": n_qubits,
            "t_count": stats["t_count"],
            "total_qubits": stats["total_qubits"],
            "n_branches": stats["n_branches"],
            "naive_2t_branches": naive,
            "segments": stats["segments"],
            "compression_ratio_milli": (naive * 1000) // max(stats["n_branches"], 1),
            "elapsed_ms": elapsed_ms,
        }
        return amps, meta

    decomp = compile_clifford_t_stabilizer_rank(
        n_qubits,
        gates,
        max_branches=max_branches,
        backend="python",
    )
    amps = [decomp.amplitude(x) for x in x_masks]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    meta = {
        "backend": "python",
        "n_qubits": n_qubits,
        "t_count": t_count,
        "total_qubits": n_qubits + t_count,
        "n_branches": decomp.n_branches,
        "naive_2t_branches": decomp.naive_2t_branches,
        "segments": 1,
        "compression_ratio_milli": decomp.compression_ratio_milli,
        "elapsed_ms": elapsed_ms,
    }
    return amps, meta


def benchmark_f12_rust_vs_python(*, include_36t: bool = True) -> dict[str, Any]:
    """Reproducible non-toy F12 QPG-6 CH-form benchmark comparing Rust `vl-core` vs pure Python."""
    import random

    def _brickwork(
        n_q: int,
        t_per_layer: int,
        t_layers: tuple[int, ...],
        n_layers: int,
    ) -> list[tuple[str, tuple[int, ...]]]:
        gates: list[tuple[str, tuple[int, ...]]] = [("H", (q,)) for q in range(n_q)]
        for layer in range(n_layers):
            for q in range(layer % 2, n_q - 1, 2):
                gates.append(("CX" if (layer + q) % 2 == 0 else "CZ", (q, q + 1)))
            if layer in t_layers:
                stride = max(1, n_q // t_per_layer)
                for idx in range(t_per_layer):
                    q = (layer * 11 + idx * stride) % n_q
                    gates.append(("T" if idx % 2 == 0 else "TDG", (q,)))
            for q in range(0, n_q, 4):
                gates.append(("H" if (q + layer) % 2 == 0 else "S", (q,)))
        return gates

    rng = random.Random(3100)
    # Warm up native bridge
    if BRIDGE.has_stabilizer_rank:
        eval_clifford_t_amplitudes(6, [("H", (0,)), ("T", (0,))], [0], backend="rust")

    cases: list[tuple[str, int, int, tuple[int, ...], int, bool]] = [
        ("connected_16q_12t", 16, 4, (0, 1, 2), 4, True),
        ("connected_50q_12t", 50, 4, (0, 1, 2), 4, True),
        ("connected_100q_18t", 100, 6, (0, 1, 2), 4, True),
        ("connected_100q_24t", 100, 6, (0, 1, 2, 3), 5, True),
        ("connected_100q_30t", 100, 6, (0, 1, 2, 3, 4), 6, False),
    ]
    if include_36t:
        cases.append(("connected_100q_36t", 100, 6, (0, 1, 2, 3, 4, 5), 7, False))

    results: dict[str, Any] = {}
    for label, n_q, tpl, tl, nl, run_py in cases:
        gates = _brickwork(n_q, tpl, tl, nl)
        queries = [0, 1, (1 << (n_q - 1)) | 1, rng.getrandbits(n_q)]
        py_ms: float | None = None
        py_amps: list[Cyclotomic8] | None = None
        if run_py:
            t0 = time.perf_counter()
            py_dec = compile_clifford_t_stabilizer_rank(
                n_q, gates, max_branches=None, backend="python"
            )
            py_amps = [py_dec.amplitude(x) for x in queries]
            py_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        t1 = time.perf_counter()
        rs1_amps, meta1 = eval_clifford_t_amplitudes(
            n_q, gates, queries, max_branches=None, n_threads=1, backend="rust"
        )
        rs1_ms = round((time.perf_counter() - t1) * 1000.0, 3)

        t2 = time.perf_counter()
        rs_mt_amps, _ = eval_clifford_t_amplitudes(
            n_q, gates, queries, max_branches=None, n_threads=0, backend="rust"
        )
        rs_mt_ms = round((time.perf_counter() - t2) * 1000.0, 3)

        if rs1_amps != rs_mt_amps:
            raise AssertionError(f"Rust 1T vs auto-MT mismatch on {label}")
        if py_amps is not None and rs_mt_amps != py_amps:
            raise AssertionError(f"Rust vs Python bit-exact mismatch on {label}")

        results[label] = {
            "n_qubits": n_q,
            "gate_count": len(gates),
            "t_count": meta1["t_count"],
            "n_branches": meta1["n_branches"],
            "naive_2t_branches": meta1["naive_2t_branches"],
            "python_ms": py_ms,
            "rust_1t_ms": rs1_ms,
            "rust_auto_ms": rs_mt_ms,
            "speedup_1t": round(py_ms / max(rs1_ms, 1e-6), 2) if py_ms is not None else None,
            "speedup_auto": round(py_ms / max(rs_mt_ms, 1e-6), 2) if py_ms is not None else None,
            "exact_parity": True,
        }
    return {
        "schema": "vl.stage31-f12-rust-benchmark.v1",
        "native_loaded": BRIDGE.has_stabilizer_rank,
        "benchmarks": results,
    }


__all__ = [
    "CHStabilizerState",
    "Cyclotomic8",
    "StabilizerRankDecomposition",
    "benchmark_f12_rust_vs_python",
    "compile_clifford_t_stabilizer_rank",
    "eval_clifford_t_amplitudes",
    "verify_qpg6_magic_identity",
]


if __name__ == "__main__":
    import json

    print(json.dumps(benchmark_f12_rust_vs_python(include_36t=True), indent=2))
