r"""Finite-Field Symplectic Quadratic Transfer (`TCN-002`) & Theta-Cayley Discovery (`TCN-001`),
refactored from `In-Formation-Space-main/experiments/{quadratic_transfer_grounds,theta_cayley_navigation}`.

Governing Equations:
1. **Weil / Metaplectic Projective Representation (`TCN-002`):**
   Over an odd prime field $\mathbb{F}_p$ with $\omega = e^{2\pi i / p}$, the unitary Fourier transform
   $(Fv)(y) = p^{-1/2}\sum_x \omega^{xy} v(x)$ and quadratic chirp $(D_a v)(y) = \omega^{a y^2} v(y)$
   generate $T_a = D_a F \longleftrightarrow A_a = \begin{pmatrix} 0 & -1 \\ 1 & -2a \end{pmatrix} \in \mathrm{SL}(2, \mathbb{F}_p)$.
   A periodic schedule $(a_0, \dots, a_{L-1})$ advances $n = qL + r$ steps via $A(n) = P_r C^q$ in
   $O(L + \log n)$ $2\times 2$ modular matrix products, recovering exact projective rays, rational
   probabilities, Tonelli-Shanks phase-goal roots, and earliest-time inverse coordinates via BSGS in $\mathrm{SL}(2, \mathbb{F}_p)$.
2. **Theta-Cayley Partial-Observation Discovery (`TCN-001`):**
   Dechirping partial complex phasor observations $\psi(x) = e^{2\pi i (a x^2 + b x + c)/p}$ across all
   $p$ curvatures + FFT recovers $(a, b, c)$, calibrates look-elsewhere permutation-null significance
   (refusing noise AND constant streams), and advances via the skew-Hermitian Cayley generator
   $S = (1 - U)/(1 + U),\; U = (1 - S)/(1 + S)$.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from vl.canonical import domain_digest


class SymplecticGroundError(ValueError):
    """Raised on non-prime modulus, non-symplectic matrix, or refused Theta-Cayley navigation."""


def _np() -> Any:
    import numpy as np

    return np


def is_odd_prime(p: int) -> bool:
    return (
        type(p) is int
        and p >= 3
        and p % 2 == 1
        and all(p % d != 0 for d in range(3, math.isqrt(p) + 1, 2))
    )


def tonelli_shanks_sqrt(n: int, p: int) -> int | None:
    """Exact modular square root modulo odd prime `p`; returns `None` for quadratic nonresidues."""
    n %= p
    if n == 0:
        return 0
    if pow(n, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(n, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    c = pow(z, q, p)
    x = pow(n, (q + 1) // 2, p)
    t = pow(n, q, p)
    m = s
    while t != 1:
        i, tt = 0, t
        while tt != 1 and i < m:
            tt = (tt * tt) % p
            i += 1
        if i >= m:
            raise ArithmeticError("Tonelli-Shanks invariant violated.")
        b = pow(c, 1 << (m - i - 1), p)
        x = (x * b) % p
        t = (t * b * b) % p
        c = (b * b) % p
        m = i
    return x


Mat2 = tuple[tuple[int, int], tuple[int, int]]
_IDENTITY_2X2: Mat2 = ((1, 0), (0, 1))


def _sl2_mul(x: Mat2, y: Mat2, p: int) -> Mat2:
    a, b = x[0]
    c, d = x[1]
    e, f = y[0]
    g, h = y[1]
    return (((a * e + b * g) % p, (a * f + b * h) % p), ((c * e + d * g) % p, (c * f + d * h) % p))


def _sl2_pow(mat: Mat2, exp: int, p: int) -> tuple[Mat2, int]:
    out = _IDENTITY_2X2
    base = mat
    products = 0
    rem = exp
    while rem:
        if rem & 1:
            out = _sl2_mul(out, base, p)
            products += 1
        rem >>= 1
        if rem:
            base = _sl2_mul(base, base, p)
            products += 1
    return out, products


def _sl2_inv(mat: Mat2, p: int) -> Mat2:
    a, b = mat[0]
    c, d = mat[1]
    return ((d % p, (-b) % p), ((-c) % p, a % p))


def _prime_factors(n: int) -> list[int]:
    factors: list[int] = []
    cand = 2
    rem = n
    while cand * cand <= rem:
        if rem % cand == 0:
            factors.append(cand)
            while rem % cand == 0:
                rem //= cand
        cand += 1 if cand == 2 else 2
    if rem > 1:
        factors.append(rem)
    return factors


def sl2_matrix_order(mat: Mat2, p: int) -> int:
    """Exact multiplicative order of `mat` in `SL(2, F_p)` via trace discriminant classification."""
    tr = (mat[0][0] + mat[1][1]) % p
    disc = (tr * tr - 4) % p
    if disc == 0:
        bound = p if tr == (2 % p) else 2 * p
    elif pow(disc, (p - 1) // 2, p) == 1:
        bound = p - 1
    else:
        bound = p + 1
    order = bound
    for pf in _prime_factors(bound):
        while order % pf == 0:
            red, _ = _sl2_pow(mat, order // pf, p)
            if red != _IDENTITY_2X2:
                break
            order //= pf
    chk, _ = _sl2_pow(mat, order, p)
    if chk != _IDENTITY_2X2:
        raise SymplecticGroundError("Invalid SL(2, F_p) matrix order bound.")
    return order


def _sl2_bsgs(generator: Mat2, target: Mat2, order: int, p: int) -> int | None:
    """Baby-step giant-step discrete log in `<generator> <= SL(2, F_p)` (`O(sqrt(order))`)."""
    width = math.isqrt(order) + 1
    babies: dict[Mat2, int] = {}
    cur = _IDENTITY_2X2
    for j in range(width):
        babies.setdefault(cur, j)
        cur = _sl2_mul(generator, cur, p)
    giant_step, _ = _sl2_pow(_sl2_inv(generator, p), width, p)
    cur = target
    for i in range(width + 1):
        j = babies.get(cur)
        if j is not None and i * width + j < order:
            return i * width + j
        cur = _sl2_mul(giant_step, cur, p)
    return None


@dataclass(frozen=True)
class SymplecticRay:
    """Projective wavefunction ray over `F_p` (exact up to one common global phase)."""

    p: int
    kind: str
    site: int | None = None
    a: int | None = None
    b: int | None = None

    def __post_init__(self) -> None:
        if not is_odd_prime(self.p):
            raise SymplecticGroundError("SymplecticRay requires odd prime p.")
        if self.kind == "delta":
            if type(self.site) is not int or self.a is not None or self.b is not None:
                raise SymplecticGroundError("Delta ray requires integer site and no (a, b).")
            object.__setattr__(self, "site", self.site % self.p)
        elif self.kind == "flat":
            if self.site is not None or type(self.a) is not int or type(self.b) is not int:
                raise SymplecticGroundError("Flat ray requires integer (a, b) and no site.")
            object.__setattr__(self, "a", self.a % self.p)
            object.__setattr__(self, "b", self.b % self.p)
        else:
            raise SymplecticGroundError(f"Unsupported ray kind {self.kind!r}.")

    def probability(self, coordinate: int) -> Fraction:
        y = int(coordinate) % self.p
        if self.kind == "delta":
            return Fraction(1 if y == self.site else 0, 1)
        return Fraction(1, self.p)

    def relative_phase_residue(self, x: int, y: int = 0) -> int | None:
        if self.kind == "delta":
            return 0 if (x % self.p == self.site and y % self.p == self.site) else None
        assert self.a is not None and self.b is not None
        xm, ym = x % self.p, y % self.p
        return (self.a * (xm * xm - ym * ym) + self.b * (xm - ym)) % self.p

    def relative_profile(self) -> Any:
        np = _np()
        if self.kind == "delta":
            v = np.zeros(self.p, dtype=np.complex128)
            assert self.site is not None
            v[self.site] = 1.0
            return v
        assert self.a is not None and self.b is not None
        x = np.arange(self.p, dtype=np.int64)
        exp_mod = (self.a * (x * x % self.p) + self.b * x) % self.p
        return np.exp(2j * np.pi * exp_mod / self.p) / math.sqrt(self.p)

    def goal_coordinates(self, target_residue: int) -> tuple[int, ...]:
        """Solve `a*x^2 + b*x == target_residue (mod p)` via Tonelli-Shanks."""
        if self.kind == "delta":
            raise SymplecticGroundError("Delta ray has no flat relative-phase equation; inspect support.")
        assert self.a is not None and self.b is not None
        p, a, b, h = self.p, self.a, self.b, int(target_residue) % self.p
        if a == 0:
            if b == 0:
                return tuple(range(p)) if h == 0 else ()
            return ((h * pow(b, -1, p)) % p,)
        disc = (b * b + 4 * a * h) % p
        root = tonelli_shanks_sqrt(disc, p)
        if root is None:
            return ()
        inv_2a = pow(2 * a, -1, p)
        return tuple(sorted({((-b + root) * inv_2a) % p, ((-b - root) * inv_2a) % p}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "a": self.a,
            "b": self.b,
            "global_phase": "unobserved",
            "kind": self.kind,
            "p": self.p,
            "site": self.site,
        }


def ray_from_sl2_matrix(p: int, mat: Mat2, source: int = 0) -> SymplecticRay:
    if not is_odd_prime(p) or type(source) is not int:
        raise SymplecticGroundError("Odd prime p and integer source required.")
    a, b = mat[0]
    c, d = mat[1]
    if (a * d - b * c) % p != 1:
        raise SymplecticGroundError("Matrix determinant must equal 1 mod p.")
    if b % p == 0:
        return SymplecticRay(p, "delta", site=(a * source) % p)
    inv_b = pow(b, -1, p)
    inv_2 = pow(2, -1, p)
    return SymplecticRay(p, "flat", a=(d * inv_b * inv_2) % p, b=(-source * inv_b) % p)


@dataclass(frozen=True)
class SymplecticTransferGround:
    """Exact periodic quadratic Fourier/chirp transfer Ground over `SL(2, F_p)` (`TCN-002`)."""

    p: int
    pattern: tuple[int, ...]

    def __post_init__(self) -> None:
        if not is_odd_prime(self.p):
            raise SymplecticGroundError("p must be an odd prime.")
        if not self.pattern or len(self.pattern) > 256 or any(type(a) is not int for a in self.pattern):
            raise SymplecticGroundError("pattern must be 1..256 integers.")
        object.__setattr__(self, "pattern", tuple(a % self.p for a in self.pattern))

    def _step_matrix(self, chirp_a: int) -> Mat2:
        return ((0, self.p - 1), (1, (-2 * chirp_a) % self.p))

    def cycle_matrix(self) -> Mat2:
        cyc = _IDENTITY_2X2
        for a in self.pattern:
            cyc = _sl2_mul(self._step_matrix(a), cyc, self.p)
        return cyc

    def advance_matrix(self, steps: int) -> tuple[Mat2, int]:
        if type(steps) is not int or steps < 0:
            raise SymplecticGroundError("steps must be a non-negative integer.")
        q, r = divmod(steps, len(self.pattern))
        products = 0
        if q:
            cyc = _IDENTITY_2X2
            for a in self.pattern:
                cyc = _sl2_mul(self._step_matrix(a), cyc, self.p)
                products += 1
            power, p_cnt = _sl2_pow(cyc, q, self.p)
            products += p_cnt
        else:
            power = _IDENTITY_2X2
        for a in self.pattern[:r]:
            power = _sl2_mul(self._step_matrix(a), power, self.p)
            products += 1
        return power, products

    def navigate(self, steps: int, source: int = 0) -> tuple[SymplecticRay, Mat2, int]:
        mat, products = self.advance_matrix(steps)
        return ray_from_sl2_matrix(self.p, mat, source), mat, products

    def operator_period_bound(self) -> int:
        return len(self.pattern) * sl2_matrix_order(self.cycle_matrix(), self.p)

    def find_operator_coordinate(self, target: Mat2) -> int | None:
        """Exact earliest step `n >= 0` whose symplectic matrix equals `target`, or `None` if unreachable."""
        tgt: Mat2 = (
            (int(target[0][0]) % self.p, int(target[0][1]) % self.p),
            (int(target[1][0]) % self.p, int(target[1][1]) % self.p),
        )
        if (tgt[0][0] * tgt[1][1] - tgt[0][1] * tgt[1][0]) % self.p != 1:
            raise SymplecticGroundError("target matrix must have determinant 1 mod p.")
        cyc = self.cycle_matrix()
        order = sl2_matrix_order(cyc, self.p)
        prefix = _IDENTITY_2X2
        best: int | None = None
        for r, chirp_a in enumerate(self.pattern):
            rhs = _sl2_mul(_sl2_inv(prefix, self.p), tgt, self.p)
            q = _sl2_bsgs(cyc, rhs, order, self.p)
            if q is not None:
                coord = len(self.pattern) * q + r
                if best is None or coord < best:
                    best = coord
            prefix = _sl2_mul(self._step_matrix(chirp_a), prefix, self.p)
        return best

    def receipt(self, steps: int, source: int = 0) -> dict[str, Any]:
        ray, mat, products = self.navigate(steps, source)
        body: dict[str, Any] = {
            "field_modulus": self.p,
            "matrix": [list(mat[0]), list(mat[1])],
            "matrix_products": products,
            "pattern": list(self.pattern),
            "ray": ray.to_dict(),
            "schema": "vl.symplectic-ray.v1",
            "source": source % self.p,
            "steps_decimal": str(steps),
        }
        body["receipt_digest"] = domain_digest("vl.symplectic-ray.v1", body)
        return body


def verify_symplectic_receipt(record: Mapping[str, Any]) -> bool:
    """Deterministic recomputation check for `vl.symplectic-ray.v1`."""
    try:
        raw_steps = record["steps_decimal"]
        if type(raw_steps) is not str or not raw_steps.isdigit() or len(raw_steps) > 1000:
            return False
        g = SymplecticTransferGround(int(record["field_modulus"]), tuple(int(a) for a in record["pattern"]))
        expected = g.receipt(int(raw_steps), int(record["source"]))
        return dict(record) == expected
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return False


def direct_quadratic_transfer(p: int, pattern: Sequence[int], steps: int, source: int = 0) -> Any:
    """Independent `O(steps * p log p)` complex-FFT unitary oracle for `TCN-002` verification."""
    np = _np()
    if not is_odd_prime(p) or steps < 0:
        raise SymplecticGroundError("Odd prime p and non-negative steps required.")
    v = np.zeros(p, dtype=np.complex128)
    v[source % p] = 1.0
    x = np.arange(p, dtype=np.int64)
    pat = [int(a) % p for a in pattern]
    scale = math.sqrt(p)
    for n in range(steps):
        v = np.fft.ifft(v) * scale
        residues = (pat[n % len(pat)] * (x * x % p)) % p
        v *= np.exp(2j * np.pi * residues / p)
    return v


def ray_fidelity(ray: SymplecticRay, actual_vec: Any) -> float:
    """Phase-insensitive fidelity `|<ray | actual>|^2 in [0, 1]`."""
    np = _np()
    v = np.asarray(actual_vec, dtype=np.complex128)
    norm = float(np.linalg.norm(v))
    if v.shape != (ray.p,) or not np.isfinite(v).all() or norm < 1e-12:
        raise SymplecticGroundError("Finite non-zero p-vector required for fidelity.")
    return float(min(1.0, abs(np.vdot(ray.relative_profile(), v / norm)) ** 2))


# ============================================================================
# TCN-001 — Theta-Cayley Partial-Observation Quadratic-Phase Discovery
# ============================================================================


def _tc_phase(p: int, a: int, b: int, c: int, indices: Sequence[int]) -> Any:
    np = _np()
    v = np.asarray([int(i) % p for i in indices], dtype=np.int64)
    residues = (a * (v * v % p) + b * v + c) % p
    return np.exp(2j * np.pi * residues / p)


def _tc_peak_scan(p: int, x: Any, phasors: Any) -> tuple[int, int, float, float]:
    np = _np()
    a = np.arange(p, dtype=np.int64)[:, None]
    xx = (x * x) % p
    chirp = np.exp(-2j * np.pi * ((a * xx[None, :]) % p) / p)
    padded = np.zeros((p, p), dtype=np.complex128)
    padded[:, x] = chirp * phasors[None, :]
    fourier = np.fft.fft(padded, axis=1)
    ai, bi = np.unravel_index(int(np.abs(fourier).argmax()), fourier.shape)
    coeff = fourier[ai, bi] / len(x)
    return int(ai), int(bi), float(abs(coeff)), float(np.angle(coeff))


@dataclass(frozen=True)
class ThetaCayleyGround:
    """Fitted & permutation-null calibrated quadratic-phase Ground (`TCN-001`)."""

    p: int
    a: int
    b: int
    c: int
    decision: str
    training_coherence: float
    permutation_pvalue: float
    validation_rmse: float
    baseline_rmse: float
    validation_skill: float
    observed_digest: str

    def cayley_generator(self) -> complex:
        lam = complex(math.cos(2.0 * math.pi * self.b / self.p), math.sin(2.0 * math.pi * self.b / self.p))
        return (1.0 - lam) / (1.0 + lam)

    def navigate_cayley(self, start: int, steps: int, *, allow_unwitnessed: bool = False) -> tuple[complex, int]:
        if self.decision != "qualified" and not allow_unwitnessed:
            raise SymplecticGroundError("Theta-Cayley ground refused by permutation-null / skill gate.")
        if steps < 0:
            raise SymplecticGroundError("steps must be >= 0.")
        s = self.cayley_generator()
        unit = (1.0 - s) / (1.0 + s)
        rem = steps % self.p
        power = complex(1.0, 0.0)
        products = 0
        while rem:
            if rem & 1:
                power *= unit
                products += 1
            rem >>= 1
            if rem:
                unit *= unit
                products += 1
        dest = (start + steps) % self.p
        z0 = complex(_tc_phase(self.p, 0, self.b, self.c, [start])[0])
        chirp = complex(_tc_phase(self.p, self.a, 0, 0, [dest])[0])
        return chirp * power * z0, products

    def goal_coordinates(self, target_residue: int) -> tuple[int, ...]:
        if self.decision != "qualified":
            raise SymplecticGroundError("Refused ground cannot answer goal_coordinates.")
        return SymplecticRay(self.p, "flat", a=self.a, b=self.b).goal_coordinates(target_residue)


def admit_theta_cayley(
    p: int,
    train_indices: Sequence[int],
    train_values: Any,
    val_indices: Sequence[int],
    val_values: Any,
    *,
    null_trials: int = 39,
    seed: int = 2031,
    coherence_floor: float = 0.65,
    validation_ceiling: float = 0.65,
    improvement_floor: float = 0.30,
    significance: float = 0.05,
) -> ThetaCayleyGround:
    """Scan all `p^2` quadratic characters, calibrate look-elsewhere permutation null, and admit or refuse."""
    np = _np()
    if not is_odd_prime(p) or p > 1021:
        raise SymplecticGroundError("Odd prime p in [3, 1021] required.")
    if null_trials < 19:
        raise SymplecticGroundError("At least 19 permutation null trials required.")
    tx = np.asarray(train_indices, dtype=np.int64)
    ty = np.asarray(train_values, dtype=np.complex128)
    vx = np.asarray(val_indices, dtype=np.int64)
    vy = np.asarray(val_values, dtype=np.complex128)
    if tx.ndim != 1 or vx.ndim != 1 or len(tx) != len(ty) or len(vx) != len(vy):
        raise SymplecticGroundError("Matched 1D training and validation arrays required.")
    if len(tx) < max(16, p // 3) or len(vx) < max(8, p // 12):
        raise SymplecticGroundError("Insufficient partial observations for Theta-Cayley admission.")
    if set(tx.tolist()).intersection(vx.tolist()):
        raise SymplecticGroundError("Validation indices must be disjoint from training indices.")
    ty = ty / np.abs(ty)
    vy = vy / np.abs(vy)

    a, b, peak, angle = _tc_peak_scan(p, tx, ty)
    c = int(round(angle * p / (2.0 * math.pi))) % p
    obs_dg = hashlib.sha256(
        tx.astype("<i8").tobytes() + ty.astype("<c16").tobytes() + vx.astype("<i8").tobytes() + vy.astype("<c16").tobytes()
    ).hexdigest()
    rng = np.random.default_rng(seed)
    nulls = [_tc_peak_scan(p, tx, rng.permutation(ty))[2] for _ in range(null_trials)]
    pval = (1 + sum(z >= peak - 1e-12 for z in nulls)) / float(null_trials + 1)

    pred = _tc_phase(p, a, b, c, vx.tolist())
    val_rmse = float(np.sqrt(np.mean(np.abs(pred - vy) ** 2)))
    const = np.exp(1j * np.angle(np.mean(ty)))
    base_rmse = float(np.sqrt(np.mean(np.abs(np.full(len(vx), const) - vy) ** 2)))
    skill = 1.0 - val_rmse / max(base_rmse, 1e-12)
    decision = (
        "qualified"
        if (peak >= coherence_floor and pval <= significance and val_rmse <= validation_ceiling and skill >= improvement_floor)
        else "refused"
    )
    return ThetaCayleyGround(
        p=p,
        a=a,
        b=b,
        c=c,
        decision=decision,
        training_coherence=peak,
        permutation_pvalue=pval,
        validation_rmse=val_rmse,
        baseline_rmse=base_rmse,
        validation_skill=skill,
        observed_digest=obs_dg,
    )
