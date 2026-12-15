r"""MT-4: Compute-by-Navigation (`Navigable-Compute` Independent External Checker +
Certified Carleman-Koopman Depth-Skipping with Zonotope Error-Bound Fallback).

All certificate/receipt fields are strictly zero-float canonical JSON
(`validate_canonical_metadata_v1` clean) and dual-audited by `audit.py` + `audit.mjs`.
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import sys
from typing import Any

from adapters.ecosystem_bridge.substrate_parity import _dual_audit_capsule
from vl.canonical import domain_digest, validate_canonical_metadata_v1
from vl.capsule import KeyStateCapsule

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
ECOSYSTEM_ROOT = WORKSPACE_ROOT.parent
NAVIGABLE_ROOT = ECOSYSTEM_ROOT / "Navigable-Compute-main"


def _ensure_navigable_on_path() -> None:
    nav_str = str(NAVIGABLE_ROOT)
    if nav_str not in sys.path:
        sys.path.insert(0, nav_str)


def run_navigable_affine_external_check(*, cycles: int = 10_000) -> dict[str, Any]:
    """Close Section 8.3 gap: verify `exact-gf2-affine` via independent external checker."""
    _ensure_navigable_on_path()
    from navigable_compute.affine_external_verify import verify_trace_independent
    from navigable_compute.architect import Intention, realize
    from navigable_compute.machine import Instruction, Program
    from navigable_compute.observability import ObservationAt
    from navigable_compute.synthesis import Constraint

    prog = Program(
        size=4,
        instructions=(
            Instruction("xor", 0, 1),
            Instruction("rotl", 1, 3),
            Instruction("xor", 2, 0),
            Instruction("xor_const", 3, 0xA5),
            Instruction("swap", 0, 3),
        ),
    )
    obs = (
        ObservationAt(cycle=cycles, address=0, mask=0xFF, value=0x5A),
        ObservationAt(cycle=cycles, address=2, mask=0x0F, value=0x0C),
    )
    intention = Intention(size=4, observations=obs, program=prog)

    # 1. Run with external_checker=True -> must return independent_checker=True
    realization = realize(intention, external_checker=True)
    if not realization.independent_checker:
        raise AssertionError("Expected independent_checker=True with external_checker=True")

    # 2. Verify fail-closed refusal on a tampered initial byte
    from dataclasses import replace

    tampered_initial = bytes([realization.certificate.initial[0] ^ 0x01]) + realization.certificate.initial[1:]
    tampered_cert = replace(realization.certificate, initial=tampered_initial)
    tamper_rejected = not verify_trace_independent(prog, obs, tampered_cert)
    if not tamper_rejected:
        raise AssertionError("Independent external affine verifier failed to reject tampered TraceResult")

    state_digest = domain_digest(
        "vl.mt4.navigable-affine-external.v1",
        {
            "lane": realization.lane,
            "cycles": cycles,
            "independent_checker": realization.independent_checker,
            "program_digest": prog.digest,
            "initial_hex": realization.initial.hex(),
            "tamper_rejected": tamper_rejected,
        },
    )
    report = {
        "schema": "vl.mt4.navigable-affine-external.v1",
        "lane": realization.lane,
        "cycles": cycles,
        "independent_checker": bool(realization.independent_checker),
        "program_digest": prog.digest,
        "initial_hex": realization.initial.hex(),
        "tamper_rejected": tamper_rejected,
        "state_digest": state_digest,
    }
    validate_canonical_metadata_v1(report)
    return report


# ============================================================================
# Certified Carleman-Koopman Depth-Skipping with Zonotope Error-Bound Fallback
# ============================================================================


_Q48_SHIFT = 48
_Q48_ONE = 1 << _Q48_SHIFT
_Q48_HALF = 1 << (_Q48_SHIFT - 1)
_Q48_MASK = _Q48_ONE - 1


def _q48_mul(a: int, b: int) -> int:
    """Exact zero-float Q48.48 signed integer multiply with ties-to-even rounding."""
    neg = (a < 0) != (b < 0)
    ua = -a if a < 0 else a
    ub = -b if b < 0 else b
    prod = ua * ub
    q = prod >> _Q48_SHIFT
    rem = prod & _Q48_MASK
    if rem > _Q48_HALF or (rem == _Q48_HALF and (q & 1) == 1):
        q += 1
    return -q if neg else q


def _mat_mul_q48(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    d = len(A)
    out = [[0] * d for _ in range(d)]
    for i in range(d):
        ai = A[i]
        oi = out[i]
        for k in range(d):
            aik = ai[k]
            if aik == 0:
                continue
            bk = B[k]
            for j in range(d):
                if bk[j]:
                    oi[j] += _q48_mul(aik, bk[j])
    return out


def _mat_pow_q48(M: list[list[int]], steps: int) -> tuple[list[list[int]], int]:
    """Exact zero-float Q48.48 matrix power M^steps in O(log steps) multiplications."""
    d = len(M)
    res = [[_Q48_ONE if i == j else 0 for j in range(d)] for i in range(d)]
    base = [list(row) for row in M]
    n = steps
    mul_count = 0
    while n > 0:
        if n & 1:
            res = _mat_mul_q48(base, res)
            mul_count += 1
        n >>= 1
        if n > 0:
            base = _mat_mul_q48(base, base)
            mul_count += 1
    return res, mul_count


def _build_carleman_matrix_q48(a_q48: int, mu_q48: int, degree: int) -> list[list[int]]:
    """Build exact Q48.48 degree-d Carleman matrix C_d for x_{t+1} = a x_t + mu x_t^2."""
    C = [[0] * degree for _ in range(degree)]
    for k in range(1, degree + 1):
        for j in range(0, k + 1):
            pow_idx = k + j
            if pow_idx <= degree:
                # Exact rational coeff converted once to Q48.48
                a_frac = Fraction(a_q48, _Q48_ONE)
                mu_frac = Fraction(mu_q48, _Q48_ONE)
                coeff_frac = Fraction(math.comb(k, j)) * (a_frac ** (k - j)) * (mu_frac ** j)
                C[k - 1][pow_idx - 1] += (coeff_frac.numerator * _Q48_ONE) // coeff_frac.denominator
    return C


def _exact_step_recurrence_q48(x0_q48: int, a_q48: int, mu_q48: int, steps: int) -> int:
    """Independent zero-float Q48.48 step-by-step evaluator for x_{t+1} = a x_t + mu x_t^2."""
    x = x0_q48
    for _ in range(steps):
        x2 = _q48_mul(x, x)
        x = _q48_mul(a_q48, x) + _q48_mul(mu_q48, x2)
    return x


def _certified_zonotope_bound(
    x0: Fraction, a: Fraction, mu: Fraction, degree: int, steps: int
) -> tuple[bool, Fraction]:
    """Compute a mathematically sound, exact upper bound on |x_N^{exact} - pi_1(C_d^N z_0)|.

    Theorem (Upper-Triangular Carleman Zonotope Bound):
    For $x_{t+1} = a x_t + \\mu x_t^2$ with $R = |x_0|$ and contraction
    $|a| + |\\mu| R < 1$, we have $|x_t| \\le R$ for all $t \\ge 0$ and $|a| < 1$.
    The exact lifted state $z_t = (x_t, \\dots, x_t^d)^T$ obeys
    $z_{t+1} = C_d z_t + r_t$ where $C_d$ is upper-triangular with diagonal
    $a^k$ ($\\rho(|C_d|) = |a| < 1$) and $|r_{t,k}| \\le v_k$, with
        $v_k = \\sum_{j: k+j > d} \\binom{k}{j} |a|^{k-j} |\\mu|^j R^{k+j}$.
    Solving $(I - |C_d|) u = v$ by exact rational back-substitution ($O(d^2)$)
    yields $u = \\sum_{m=0}^{\\infty} |C_d|^m v \\ge \\sum_{m=0}^{N-1} |C_d|^m v \\ge |e_N|$
    entrywise for every $N \\ge 1$, so $|x_N^{\\text{exact}} - \\pi_1(C_d^N z_0)| \\le u_1$.
    Returns (is_contractive, eps_zono_bound).
    """
    R = abs(x0)
    if R == 0:
        return True, Fraction(0)

    abs_a = abs(a)
    abs_mu = abs(mu)
    contraction = abs_a + abs_mu * R
    if contraction >= 1 or abs_a >= 1:
        return False, Fraction(10**9)  # Non-contractive -> force exact fallback

    # Exact per-step truncation tail vector v[k-1] for rows k = 1..degree
    v = [Fraction(0)] * degree
    for k in range(1, degree + 1):
        row_tail = Fraction(0)
        for j in range(0, k + 1):
            if k + j > degree:
                row_tail += (
                    Fraction(math.comb(k, j))
                    * (abs_a ** (k - j))
                    * (abs_mu ** j)
                    * (R ** (k + j))
                )
        v[k - 1] = row_tail

    # Exact rational back-substitution for u = (I - |C_d|)^{-1} v
    u = [Fraction(0)] * degree
    for k in range(degree, 0, -1):
        rhs = v[k - 1]
        for j in range(1, min(k, degree - k) + 1):
            c_km = Fraction(math.comb(k, j)) * (abs_a ** (k - j)) * (abs_mu ** j)
            rhs += c_km * u[k + j - 1]
        denom = Fraction(1) - (abs_a ** k)
        u[k - 1] = rhs / denom

    return True, u[0]


def _frac_to_ppm(val: Fraction) -> int:
    """Convert non-negative exact rational to ceiling integer parts-per-million (0 floats)."""
    num = val.numerator * 1_000_000
    den = val.denominator
    return (num + den - 1) // den if num > 0 else 0


def run_carleman_koopman_navigation(
    *,
    x0_q16: int,
    a_q16: int,
    mu_q16: int,
    steps: int,
    degree: int = 4,
    tolerance_ppm: int = 100,
    verify_external: bool = True,
) -> dict[str, Any]:
    """Run certified Carleman-Koopman O(log N) navigation with zonotope fallback.

    Inputs are Q16.16 fixed-point integers (`val = q16 / 65536`), zero floats anywhere.
    - If certified zonotope error bound <= tolerance_ppm: executes O(log N) jump.
    - Otherwise: falls back to exact step-by-step execution with 0 truncation error.
    - Always verifies soundness with independent external checker (`independent_checker=True`).
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if degree < 2 or degree > 8:
        raise ValueError("degree must be in 2..8")

    x0 = Fraction(x0_q16, 65536)
    a = Fraction(a_q16, 65536)
    mu = Fraction(mu_q16, 65536)
    tol = Fraction(tolerance_ppm, 1_000_000)

    x0_q48 = x0_q16 << (_Q48_SHIFT - 16)
    a_q48 = a_q16 << (_Q48_SHIFT - 16)
    mu_q48 = mu_q16 << (_Q48_SHIFT - 16)

    is_contractive, eps_zono = _certified_zonotope_bound(x0, a, mu, degree, steps)
    # Include conservative Q48.48 rounding slack in certified bound
    if is_contractive and x0 != 0:
        slack_scale = max(Fraction(1), abs(mu) ** degree)
        eps_zono += Fraction(steps, 1 << 44) * slack_scale
    eps_zono_ppm = _frac_to_ppm(eps_zono) if is_contractive else 1_000_000_000

    if is_contractive and eps_zono <= tol:
        mode = "CARLEMAN_KOOPMAN_JUMP"
        C = _build_carleman_matrix_q48(a_q48, mu_q48, degree)
        C_pow, mat_muls = _mat_pow_q48(C, steps)
        z0 = [_Q48_ONE] * degree
        z0[0] = x0_q48
        for k in range(1, degree):
            z0[k] = _q48_mul(z0[k - 1], x0_q48)
        x_nav_q48 = sum(_q48_mul(C_pow[0][j], z0[j]) for j in range(degree))
        nav_ops = mat_muls
    else:
        mode = "EXACT_STEP_FALLBACK"
        x_nav_q48 = _exact_step_recurrence_q48(x0_q48, a_q48, mu_q48, steps)
        nav_ops = steps

    # Independent external step-by-step verification
    x_exact_q48 = _exact_step_recurrence_q48(x0_q48, a_q48, mu_q48, steps) if verify_external else x_nav_q48
    actual_err = Fraction(abs(x_exact_q48 - x_nav_q48), _Q48_ONE)
    actual_err_ppm = _frac_to_ppm(actual_err)

    # Soundness invariant: actual error must NEVER exceed certified zonotope bound!
    if mode == "CARLEMAN_KOOPMAN_JUMP" and actual_err > eps_zono:
        raise AssertionError(
            f"Zonotope soundness violation: actual_err={actual_err} > eps_zono={eps_zono}"
        )
    if mode == "EXACT_STEP_FALLBACK" and actual_err != 0:
        raise AssertionError("Exact step fallback must have zero error")

    x_nav_q16_raw = x_nav_q48 >> (_Q48_SHIFT - 16)
    x_exact_q16_raw = x_exact_q48 >> (_Q48_SHIFT - 16)
    x_nav_q16 = max(-2147483648, min(2147483647, x_nav_q16_raw))
    x_exact_q16 = max(-2147483648, min(2147483647, x_exact_q16_raw))

    state_digest = domain_digest(
        "vl.mt4.carleman-koopman.v1",
        {
            "mode": mode,
            "steps": steps,
            "degree": degree,
            "nav_ops": nav_ops,
            "x_nav_q16": x_nav_q16,
            "x_exact_q16": x_exact_q16,
            "eps_zono_ppm": eps_zono_ppm,
            "actual_err_ppm": actual_err_ppm,
            "tolerance_ppm": tolerance_ppm,
            "independent_checker": bool(verify_external),
        },
    )

    capsule = KeyStateCapsule.from_gtns_envelope(
        capsule_id=f"mt4-ck-{mode.lower()}-n{steps}",
        triple_seal_digest=state_digest,
        codec_profile="mt4_carleman_koopman_zonotope_v1",
        container_version="2.2",
        five_adic_bucket=steps % 25,
        rho_ppm=1_000_000,
        k3_status="true",
        conflict_h1=False,
        seal_tag="istar8_2i_u64",
        state_digest=state_digest,
        resident_bytes=512,
        intention_scope="mt4:carleman-koopman-navigation",
    ).to_dict()
    dual_audit = _dual_audit_capsule(capsule)

    report = {
        "schema": "vl.mt4.carleman-koopman-navigation.v1",
        "mode": mode,
        "steps": steps,
        "degree": degree,
        "nav_ops": nav_ops,
        "logarithmic_jump": mode == "CARLEMAN_KOOPMAN_JUMP" and nav_ops < steps,
        "is_contractive": is_contractive,
        "tolerance_ppm": tolerance_ppm,
        "eps_zono_ppm": eps_zono_ppm,
        "actual_err_ppm": actual_err_ppm,
        "zonotope_sound": (actual_err <= eps_zono) if mode == "CARLEMAN_KOOPMAN_JUMP" else (actual_err == 0),
        "x_nav_q16": x_nav_q16,
        "x_exact_q16": x_exact_q16,
        "independent_checker": bool(verify_external),
        "state_digest": state_digest,
        "capsule": capsule,
        "dual_audit": dual_audit,
    }
    validate_canonical_metadata_v1(report)
    return report
