r"""Six-Rung Generative Law Certifier, Dual-Derivation Orbit Navigation,
Inverse Coordinate Search, and Explicit-Stride Realizer (`vl.law`).

Six-Rung Ladder:
1. `int`:    $x_t \equiv x_0 + \delta \cdot t \pmod M$, $O(1)$
2. `lcg`:    $x_t \equiv a^t x_0 + c \sum_{k=0}^{t-1} a^k \pmod M$, $O(\log t)$ dual-derivation
3. `gf2`:    Berlekamp-Massey LFSR + companion-matrix $A^t$ over $\mathbb{F}_2$, $O(L^3 \log t)$
4. `fgraph`: Tail-cycle $(\mu, \lambda)$ functional decomposition, $O(1)$ jump
5. `kreg`:   $k$-regular decimation recurrence
6. `lens64` / `tape`: Structural piecewise lens (`CERTIFIED_GROUND` when declared) vs `tape` (`OBSERVED`/`FITTED`, refused by StructuralMemory)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

from vl.accel import BRIDGE
from vl.canonical import domain_digest
from vl.ground import CoordinateDomainError, CoordinateFrame, DualDerivationMismatchError
from vl.triad import EpistemicStatus


class HorizonExceededError(RuntimeError):
    """Raised when querying a prefix-bounded law at or beyond its first falsified coordinate (`first_bad`)."""


class LawCertificationError(ValueError):
    """Raised when law parameters or inverse queries are invalid."""


# ============================================================================
# Rung 1 & 2: Modular Arithmetic & Dual-Derivation Affine Orbit Law (`int` / `lcg`)
# ============================================================================

@dataclass(frozen=True)
class CertifiedLaw:
    """Unified certified/fitted sequence law with epistemic status and optional prefix horizon."""

    rung: int
    family: str
    status: EpistemicStatus
    params: dict[str, Any]
    first_bad: int | None = None

    @property
    def fingerprint(self) -> str:
        return domain_digest(
            "vl.law.v1",
            {
                "family": self.family,
                "first_bad": self.first_bad,
                "params": self.params,
                "rung": self.rung,
                "status": self.status.value,
            },
        )

    def evaluate_step(self, step: int) -> int:
        if type(step) is not int or step < 0:
            raise LawCertificationError("step must be a non-negative integer.")
        if self.first_bad is not None and step >= self.first_bad:
            raise HorizonExceededError(
                f"Step {step} >= prefix horizon first_bad={self.first_bad} (uncertainty never extrapolates)."
            )
        fam = self.family
        p = self.params
        if fam == "int":
            x0, delta, m = int(p["x0"]), int(p["delta"]), p.get("modulus")
            val = x0 + delta * step
            return val % int(m) if m is not None else val
        if fam == "lcg":
            return lcg_navigate_dual(int(p["a"]), int(p["c"]), int(p["modulus"]), int(p["x0"]), step)
        if fam == "gf2":
            return gf2_lfsr_jump(tuple(p["taps"]), tuple(p["init_bits"]), step)
        if fam == "fgraph":
            orbit: list[int] = list(p["orbit"])
            mu = int(p["mu"])
            lam = int(p["lambda"])
            if step < mu:
                return orbit[step]
            return orbit[mu + ((step - mu) % lam)]
        if fam == "kreg":
            # 2-regular sequence x_{2n} = a0*x_n + b0, x_{2n+1} = a1*x_n + b1
            return _eval_2regular(int(p["x0"]), int(p["a0"]), int(p["b0"]), int(p["a1"]), int(p["b1"]), step)
        if fam == "lens64":
            mask = (1 << 64) - 1
            x0, mul, xor_c = int(p["x0"]) & mask, int(p["mul"]) & mask, int(p["xor_const"]) & mask
            if xor_c == 0:
                return (x0 * pow(mul, step, 1 << 64)) & mask
            if mul == 1:
                return (x0 ^ xor_c) if (step & 1) else x0
            if step > 100_000:
                raise LawCertificationError("Non-linear mixed lens64 step > 100,000 requires bounded orbit table.")
            cur = x0
            for _ in range(step):
                cur = (((cur * mul) & mask) ^ xor_c) & mask
            return cur
        if fam == "tape":
            tape = p["values"]
            if step >= len(tape):
                raise HorizonExceededError(f"Tape length {len(tape)} exceeded at step {step}.")
            return int(tape[step])
        raise LawCertificationError(f"Unknown law family {fam!r}.")


def _eval_2regular(x0: int, a0: int, b0: int, a1: int, b1: int, n: int) -> int:
    if n == 0:
        return x0
    bits: list[int] = []
    cur = n
    while cur > 0:
        bits.append(cur & 1)
        cur >>= 1
    # Evaluate from MSB down using x_1 = a1*x0 + b1 (if 0->a0*x0+b0 fixed point check)
    val = x0
    for bit in reversed(bits):
        val = (a1 * val + b1) if bit else (a0 * val + b0)
    return val


def lcg_navigate_dual(a: int, c: int, modulus: int, x0: int, steps: int) -> int:
    """Compute `x_{steps} = (a * x_{t-1} + c) mod m` via two independent derivations + Rust C-ABI check."""
    if modulus < 2 or steps < 0:
        raise LawCertificationError("Require modulus >= 2 and steps >= 0.")
    # Derivation 1: Functional monoid (a2, b2) o (a1, b1)
    acc_a, acc_b = 1, 0
    cur_a, cur_b = a % modulus, c % modulus
    n = steps
    while n > 0:
        if n & 1:
            acc_a = (cur_a * acc_a) % modulus
            acc_b = (cur_a * acc_b + cur_b) % modulus
        cur_b = (cur_a * cur_b + cur_b) % modulus
        cur_a = (cur_a * cur_a) % modulus
        n >>= 1
    y_monoid = (acc_a * (x0 % modulus) + acc_b) % modulus

    # Derivation 2: 2x2 Homogeneous matrix [[a, c], [0, 1]]^steps
    r00, r01 = 1, 0
    m00, m01 = a % modulus, c % modulus
    n2 = steps
    while n2 > 0:
        if n2 & 1:
            r00, r01 = (r00 * m00) % modulus, (r00 * m01 + r01) % modulus
        m00, m01 = (m00 * m00) % modulus, (m00 * m01 + m01) % modulus
        n2 >>= 1
    y_matrix = (r00 * (x0 % modulus) + r01) % modulus

    if y_monoid != y_matrix:
        raise DualDerivationMismatchError(f"Monoid ({y_monoid}) != Matrix ({y_matrix}).")

    if modulus < (1 << 64) and steps < (1 << 64) and BRIDGE.is_native_loaded:
        y_rust = BRIDGE.lcg_jump_u64(a, c, modulus, x0, steps)
        if y_rust != y_monoid:
            raise DualDerivationMismatchError(f"Rust ({y_rust}) != Python ({y_monoid}).")
    return y_monoid


def find_coordinate_int(x0: int, delta: int, modulus: int, target: int) -> int | None:
    r"""Solve $x_0 + \delta \cdot t \equiv \text{target} \pmod M$ for minimal $t \ge 0$ in $O(\log M)$."""
    if modulus < 2:
        raise LawCertificationError("modulus must be >= 2.")
    rhs = (target - x0) % modulus
    d = delta % modulus
    if rhs == 0:
        return 0
    if d == 0:
        return None
    g = math.gcd(d, modulus)
    if rhs % g != 0:
        return None
    m_red = modulus // g
    d_red = d // g
    rhs_red = rhs // g
    inv = pow(d_red, -1, m_red)
    return (rhs_red * inv) % m_red


def find_coordinate_lcg(a: int, c: int, modulus: int, x0: int, target: int) -> int | None:
    r"""Invert $x_t \equiv \text{target} \pmod M$:
    - Uses $O(\log_2 M)$ 2-adic Hensel bit lifting when $M = 2^r$, $a \equiv 1 \pmod 4$, $c$ odd;
    - Otherwise uses Baby-Step Giant-Step (BSGS) in $O(\sqrt{M})$ for bounded $M \le 2^{24}$.
    """
    if modulus < 2:
        raise LawCertificationError("modulus must be >= 2.")
    target_mod = target % modulus
    x0_mod = x0 % modulus
    if x0_mod == target_mod:
        return 0

    # Fast exact O(log2 M) 2-adic bit-lifting path when M = 2^r, a == 1 (mod 4), c odd
    if (modulus & (modulus - 1)) == 0 and (a % 4 == 1) and (c % 2 == 1):
        r = modulus.bit_length() - 1
        t = 0
        for k in range(1, r + 1):
            mod_k = 1 << k
            val = lcg_navigate_dual(a, c, mod_k, x0_mod, t)
            if (val % mod_k) != (target_mod % mod_k):
                t |= 1 << (k - 1)
                val2 = lcg_navigate_dual(a, c, mod_k, x0_mod, t)
                if (val2 % mod_k) != (target_mod % mod_k):
                    return None
        return t

    if modulus > (1 << 24):
        raise LawCertificationError("General non-dyadic BSGS inversion bounded to modulus <= 2^24.")

    step_m = math.isqrt(modulus) + 1
    # Baby steps: store S_j(target) or forward x_j for j = 0..step_m-1 when gcd(a, M) == 1
    if math.gcd(a, modulus) != 1:
        cur = x0_mod
        for t in range(1, modulus + 1):
            cur = (a * cur + c) % modulus
            if cur == target_mod:
                return t
        return None

    # Forward baby steps: table[x_j] = j for j in 0..step_m-1 (keep smallest j)
    baby: dict[int, int] = {}
    cur = x0_mod
    for j in range(step_m):
        if cur not in baby:
            baby[cur] = j
        cur = (a * cur + c) % modulus

    # Giant step inverse: T^{-step_m}(y). If T^{step_m}(x) = A*x + B, then T^{-step_m}(y) = A^{-1}*(y - B)
    big_a = pow(a, step_m, modulus)
    # B = T^{step_m}(0)
    big_b = lcg_navigate_dual(a, c, modulus, 0, step_m)
    inv_big_a = pow(big_a, -1, modulus)

    giant_y = target_mod
    for i in range(step_m + 1):
        if giant_y in baby:
            cand = i * step_m + baby[giant_y]
            if lcg_navigate_dual(a, c, modulus, x0_mod, cand) == target_mod:
                return cand
        giant_y = (inv_big_a * (giant_y - big_b)) % modulus
    return None


# ============================================================================
# Rung 3: GF(2) Berlekamp-Massey LFSR + Companion Matrix Binary Powering
# ============================================================================

def berlekamp_massey_gf2(bits: Sequence[int]) -> tuple[int, ...]:
    r"""Synthesize minimal-degree LFSR connection polynomial $C(D) = 1 + \sum_{j=1}^L c_j D^j$ over $\mathbb{F}_2$."""
    seq = [int(b) & 1 for b in bits]
    n = len(seq)
    c = [1] + [0] * n
    b = [1] + [0] * n
    l_deg = 0
    m = -1
    for i in range(n):
        d = seq[i]
        for j in range(1, l_deg + 1):
            d ^= c[j] & seq[i - j]
        if d == 1:
            t = list(c)
            shift = i - m
            for j in range(n - shift):
                c[j + shift] ^= b[j]
            if 2 * l_deg <= i:
                l_deg = i + 1 - l_deg
                m = i
                b = t
    return tuple(c[1:l_deg + 1])


def gf2_lfsr_jump(taps: Sequence[int], init_bits: Sequence[int], step: int) -> int:
    """Evaluate `step`-th bit of an `L`-bit GF(2) LFSR in `O(L^3 log step)` via companion matrix powering."""
    l_deg = len(taps)
    if l_deg == 0:
        return 0
    if step < l_deg:
        return int(init_bits[step]) & 1

    # State vector s_t = [x_{t}, x_{t+1}, ..., x_{t+L-1}]^T
    # Next state s_{t+1} = M s_t where row 0..L-2 shift up, row L-1 has reversed taps:
    # x_{t+L} = taps[0]*x_{t+L-1} ^ taps[1]*x_{t+L-2} ^ ... ^ taps[L-1]*x_t
    def _mat_mul(m1: list[int], m2: list[int]) -> list[int]:
        # Each row is an L-bit int mask; pretranspose m2 columns
        cols2 = [0] * l_deg
        for r in range(l_deg):
            row = m2[r]
            for c_idx in range(l_deg):
                if (row >> c_idx) & 1:
                    cols2[c_idx] |= 1 << r
        out = [0] * l_deg
        for r in range(l_deg):
            row = m1[r]
            res_row = 0
            for c_idx in range(l_deg):
                if ((row & cols2[c_idx]).bit_count() & 1) == 1:
                    res_row |= 1 << c_idx
            out[r] = res_row
        return out

    mat = [0] * l_deg
    for r in range(l_deg - 1):
        mat[r] = 1 << (r + 1)
    last_row = 0
    for j in range(l_deg):
        if taps[j] & 1:
            last_row |= 1 << (l_deg - 1 - j)
    mat[l_deg - 1] = last_row

    acc = [1 << i for i in range(l_deg)]
    cur = mat
    p = step
    while p > 0:
        if p & 1:
            acc = _mat_mul(cur, acc)
        p >>= 1
        if p > 0:
            cur = _mat_mul(cur, cur)

    init_mask = sum((int(init_bits[i]) & 1) << i for i in range(l_deg))
    return (acc[0] & init_mask).bit_count() & 1


def find_coordinate_gf2(
    taps: Sequence[int],
    init_bits: Sequence[int],
    target_window: Sequence[int],
    *,
    max_steps: int = 65_536,
) -> int | None:
    """Locate minimal coordinate `t >= 0` (`t <= max_steps`) where `L`-bit LFSR window equals `target_window`."""
    l_deg = len(taps)
    if l_deg == 0 or len(init_bits) < l_deg or len(target_window) != l_deg or max_steps < 0:
        raise LawCertificationError("Invalid LFSR degree, init_bits, or target_window length.")
    target_mask = sum((int(b) & 1) << i for i, b in enumerate(target_window))
    state = sum((int(init_bits[i]) & 1) << i for i in range(l_deg))
    fb_mask = 0
    for j in range(l_deg):
        if taps[j] & 1:
            fb_mask |= 1 << (l_deg - 1 - j)
    for t in range(max_steps + 1):
        if state == target_mask:
            return t
        next_bit = (state & fb_mask).bit_count() & 1
        state = (state >> 1) | (next_bit << (l_deg - 1))
    return None


# ============================================================================
# Six-Rung Law Certifier (Enforcing Wrap Witness & `FITTED != CERTIFIED`)
# ============================================================================

def certify_sequence_law(
    samples: Sequence[int],
    *,
    declared_modulus: int | None = None,
    first_bad: int | None = None,
) -> CertifiedLaw:
    r"""Classify and certify a finite integer trace across the 6-rung ladder.

    Admissibility Invariant:
    - Without `declared_modulus`, an arithmetic progression with zero modular wraps is NEVER promoted
      to `CERTIFIED_GROUND` — it remains `EpistemicStatus.FITTED` (`HYPOTHESIS != CERTIFIED_GROUND`),
      because an unwrapped prefix cannot distinguish $\mathbb{Z}$ from $\mathbb{Z}/M\mathbb{Z}$ for $M > \max(x_t)$.
    - Exact modular wrap witness (`N >= 4`, unique inferred $m = x_{t^*} + \delta - x_{t^*+1} > \max(x)$ verified across all samples)
      promotes Rung 1 (`int`) to `CERTIFIED_GROUND` (or `HYPOTHESIS` if `first_bad` is set).
    """
    vals = [int(v) for v in samples]
    n = len(vals)
    if n == 0:
        raise LawCertificationError("Cannot certify empty sample trace.")
    if n < 4:
        return CertifiedLaw(6, "tape", EpistemicStatus.OBSERVED, {"values": vals}, first_bad=first_bad)

    # 1. Rung 1 (`int`): Constant step mod M
    if declared_modulus is not None:
        if declared_modulus < 2:
            raise LawCertificationError("declared_modulus must be >= 2.")
        m = int(declared_modulus)
        delta = (vals[1] - vals[0]) % m
        if all(((vals[0] + delta * i) % m) == (vals[i] % m) for i in range(n)):
            st = EpistemicStatus.HYPOTHESIS if first_bad is not None else EpistemicStatus.CERTIFIED_GROUND
            return CertifiedLaw(1, "int", st, {"delta": delta, "modulus": m, "x0": vals[0] % m}, first_bad=first_bad)
    else:
        diffs = [vals[i + 1] - vals[i] for i in range(n - 1)]
        pos_diffs = {d for d in diffs if d >= 0}
        neg_diffs = {d for d in diffs if d < 0}
        if len( set(diffs) ) == 1:
            # Unwrapped monotonic sequence! Strictly FITTED, NEVER CERTIFIED_GROUND!
            return CertifiedLaw(
                1,
                "int",
                EpistemicStatus.FITTED,
                {"delta": diffs[0], "modulus": None, "wrap_witness": False, "x0": vals[0]},
                first_bad=first_bad,
            )
        if len(pos_diffs) == 1 and len(neg_diffs) == 1:
            delta_pos = next(iter(pos_diffs))
            delta_neg = next(iter(neg_diffs))
            inferred_m = delta_pos - delta_neg
            if inferred_m > max(vals) and min(vals) >= 0:
                if all(((vals[0] + delta_pos * i) % inferred_m) == vals[i] for i in range(n)):
                    st = EpistemicStatus.HYPOTHESIS if first_bad is not None else EpistemicStatus.CERTIFIED_GROUND
                    return CertifiedLaw(
                        1,
                        "int",
                        st,
                        {"delta": delta_pos, "modulus": inferred_m, "wrap_witness": True, "x0": vals[0]},
                        first_bad=first_bad,
                    )

    # 2. Rung 2 (`lcg`): x_{t+1} = (a * x_t + c) mod M (requires declared_modulus and >= 2*2 + 2 = 6 samples)
    if declared_modulus is not None and n >= 6:
        m = int(declared_modulus)
        # Solve (vals[2] - vals[1]) == a * (vals[1] - vals[0]) mod m
        for i in range(n - 2):
            dx0 = (vals[i + 1] - vals[i]) % m
            dx1 = (vals[i + 2] - vals[i + 1]) % m
            g = math.gcd(dx0, m)
            if g == 1:
                a_cand = (dx1 * pow(dx0, -1, m)) % m
                c_cand = (vals[i + 1] - a_cand * vals[i]) % m
                if all(lcg_navigate_dual(a_cand, c_cand, m, vals[0], t) == (vals[t] % m) for t in range(n)):
                    st = EpistemicStatus.HYPOTHESIS if first_bad is not None else EpistemicStatus.CERTIFIED_GROUND
                    return CertifiedLaw(
                        2,
                        "lcg",
                        st,
                        {"a": a_cand, "c": c_cand, "modulus": m, "x0": vals[0] % m},
                        first_bad=first_bad,
                    )
                break

    # 3. Rung 3 (`gf2`): Binary sequence with LFSR degree L <= n // 3 (overdetermined by >= 3x)
    if set(vals).issubset({0, 1}) and n >= 12:
        taps = berlekamp_massey_gf2(vals)
        l_deg = len(taps)
        if 1 <= l_deg <= n // 3:
            init = vals[:l_deg]
            if all(gf2_lfsr_jump(taps, init, t) == vals[t] for t in range(n)):
                st = EpistemicStatus.HYPOTHESIS if first_bad is not None else EpistemicStatus.CERTIFIED_GROUND
                return CertifiedLaw(
                    3,
                    "gf2",
                    st,
                    {"degree": l_deg, "init_bits": init, "taps": list(taps)},
                    first_bad=first_bad,
                )

    # 4. Rung 4 (`fgraph`): Deterministic finite state functional orbit (verified over >= 2 full periods)
    seen_pos: dict[int, int] = {}
    for idx, v in enumerate(vals):
        if v in seen_pos:
            mu = seen_pos[v]
            lam = idx - mu
            if lam >= 1 and (n - mu) >= 2 * lam:
                orbit = vals[:mu + lam]
                if all(vals[t] == orbit[mu + ((t - mu) % lam)] for t in range(mu, n)):
                    # Check determinism: every state in prefix maps to unique successor
                    det_ok = True
                    succ_map: dict[int, int] = {}
                    for t in range(n - 1):
                        if vals[t] in succ_map and succ_map[vals[t]] != vals[t + 1]:
                            det_ok = False
                            break
                        succ_map[vals[t]] = vals[t + 1]
                    if det_ok:
                        st = EpistemicStatus.HYPOTHESIS if first_bad is not None else EpistemicStatus.CERTIFIED_GROUND
                        return CertifiedLaw(
                            4,
                            "fgraph",
                            st,
                            {"lambda": lam, "mu": mu, "orbit": orbit},
                            first_bad=first_bad,
                        )
            break
        seen_pos[v] = idx

    # 5. Rung 5 (`kreg`): Exact 2-regular binary-digit recurrence
    #    x_{2m} = a0 * x_m + b0,  x_{2m+1} = a1 * x_m + b1  (requiring >= 12 samples -> >= 6 even + >= 5 odd eqs)
    if n >= 12:
        even_limit = (n - 1) // 2
        odd_limit = (n - 2) // 2
        distinct_pair: tuple[int, int] | None = None
        for m1 in range(odd_limit + 1):
            for m2 in range(m1 + 1, odd_limit + 1):
                if vals[m1] != vals[m2]:
                    distinct_pair = (m1, m2)
                    break
            if distinct_pair is not None:
                break
        if distinct_pair is not None:
            m1, m2 = distinct_pair
            dx = vals[m2] - vals[m1]
            dy_even = vals[2 * m2] - vals[2 * m1]
            dy_odd = vals[2 * m2 + 1] - vals[2 * m1 + 1]
            if dy_even % dx == 0 and dy_odd % dx == 0:
                a0 = dy_even // dx
                b0 = vals[2 * m1] - a0 * vals[m1]
                a1 = dy_odd // dx
                b1 = vals[2 * m1 + 1] - a1 * vals[m1]
                if (a0 * vals[0] + b0) == vals[0] and all(
                    _eval_2regular(vals[0], a0, b0, a1, b1, t) == vals[t] for t in range(n)
                ) and any((a0 * vals[m] + b0) == vals[2 * m] for m in range(even_limit + 1)):
                    st = EpistemicStatus.HYPOTHESIS if first_bad is not None else EpistemicStatus.CERTIFIED_GROUND
                    return CertifiedLaw(
                        5,
                        "kreg",
                        st,
                        {"a0": a0, "a1": a1, "b0": b0, "b1": b1, "k": 2, "x0": vals[0]},
                        first_bad=first_bad,
                    )

    # 6. Fallback Rung 6 (`tape`): Strictly OBSERVED/FITTED, never CERTIFIED_GROUND
    return CertifiedLaw(6, "tape", EpistemicStatus.FITTED, {"values": vals}, first_bad=first_bad)


# ============================================================================
# Explicit-Stride Observed Orbit Realizer (Fixes `observed_orbit_pipeline.py:1307`)
# ============================================================================

@dataclass(frozen=True)
class RealizedOrbitNavigator:
    """Binds a `CoordinateFrame(origin, stride, domain_id)` to a `CertifiedLaw` for safe non-unit-stride jumps."""

    frame: CoordinateFrame
    law: CertifiedLaw

    def __post_init__(self) -> None:
        self.law.status.require_certified("RealizedOrbitNavigator")

    @classmethod
    def from_timed_trace(
        cls,
        logical_times: Sequence[int],
        values: Sequence[int],
        *,
        domain_id: str = "logical_time.v1",
        declared_modulus: int | None = None,
    ) -> "RealizedOrbitNavigator":
        if len(logical_times) != len(values) or len(logical_times) < 4:
            raise LawCertificationError("Timed trace requires >= 4 (time, value) samples.")
        origin = int(logical_times[0])
        stride = int(logical_times[1]) - origin
        if stride <= 0:
            raise CoordinateDomainError(f"Non-positive trace stride {stride}.")
        frame = CoordinateFrame(origin=origin, stride=stride, domain_id=domain_id)
        for idx, t in enumerate(logical_times):
            if frame.step_index(int(t), expected_domain=domain_id) != idx:
                raise CoordinateDomainError("Timed trace does not have uniform stride.")
        law = certify_sequence_law(values, declared_modulus=declared_modulus)
        return cls(frame=frame, law=law)

    def realize_at_tick(
        self,
        target_tick: int,
        *,
        query_stride: int | None = None,
        query_domain: str | None = None,
    ) -> int:
        if query_stride is not None and query_stride != self.frame.stride:
            raise CoordinateDomainError(
                f"Scheduler stride mismatch: query stride {query_stride} != trace stride {self.frame.stride}."
            )
        step = self.frame.step_index(target_tick, expected_domain=query_domain)
        return self.law.evaluate_step(step)


def exhaustive_channel_capacity_certify(
    transmit_fn: Callable[[int], int], modulus: int, *, x0: int = 0
) -> CertifiedLaw:
    r"""`CAPACITY-001`: Exhaustively probe opaque `transmit(x)` over $\mathbb{Z}/m\mathbb{Z}$ ($m \le 257$)
    and certify exact affine law $T(x) \equiv a x + b \pmod m$ for 0-packet orbit jumps."""
    if not (2 <= modulus <= 257):
        raise LawCertificationError("CAPACITY-001 exhaustive certification requires 2 <= modulus <= 257.")
    outputs = [int(transmit_fn(x)) % modulus for x in range(modulus)]
    b = outputs[0]
    a = (outputs[1] - b) % modulus
    if all(((a * x + b) % modulus) == outputs[x] for x in range(modulus)):
        return CertifiedLaw(
            2,
            "lcg",
            EpistemicStatus.CERTIFIED_GROUND,
            {"a": a, "c": b, "modulus": modulus, "x0": x0 % modulus},
        )
    return CertifiedLaw(6, "tape", EpistemicStatus.FITTED, {"values": outputs})
