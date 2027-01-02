"""Stage 29 — External Frontier v3 Certified Kernels Tests (VeriPB v3.0, Exact-Q Dixon/Schur,
Clifford+T Magic Barrier Diagnostic, and Overlapping-Fault L1 Sheaf Localizer).
"""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
for rel in ("The Virtual Layer/python", "The Virtual Layer"):
    p = str(WORKSPACE_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from adapters.ecosystem_bridge.external_frontier_v3_kernels import (
    VeriPBKernel,
    certify_php_veripb,
    certify_psd_exact_q_ldl,
    certify_ramsey_degree_parity_veripb,
    diagnose_clifford_t_magic_barrier,
    dixon_padic_solve_exact,
    localize_overlapping_sheaf_faults_l1,
    pb_from_clause,
)


def test_veripb_v3_php_and_ramsey_certificates_and_fail_closed_tamper() -> None:
    php = certify_php_veripb(31, 30)
    assert php["contradiction_verified"] is True
    assert php["derived_deg"] == 1
    assert php["n_vars"] == 930
    assert php["n_axioms"] == 13981

    r34 = certify_ramsey_degree_parity_veripb(9, 3, 4, r_prev_red=4, r_prev_blue=6)
    r35 = certify_ramsey_degree_parity_veripb(14, 3, 5, r_prev_red=5, r_prev_blue=9)
    r44 = certify_ramsey_degree_parity_veripb(18, 4, 4, r_prev_red=9, r_prev_blue=9)
    assert r34["contradiction_verified"] is True
    assert r35["contradiction_verified"] is True
    assert r44["contradiction_verified"] is True

    # Fail-closed negative check: RUP on non-implied clause must raise ValueError
    kernel = VeriPBKernel([pb_from_clause([1, 2]), pb_from_clause([-1, 2])])
    with pytest.raises(ValueError):
        kernel.rup_step(pb_from_clause([1]))


def test_dixon_padic_exact_q_and_schur_psd_boundary_certifier() -> None:
    A = [[3, 2, 1], [1, 4, 2], [2, 1, 5]]
    b = [10, 13, 17]
    x = dixon_padic_solve_exact(A, b)
    for i in range(3):
        assert sum(A[i][j] * x[j] for j in range(3)) == Fraction(b[i], 1)

    # Singular boundary PSD matrix (rank 2 in 4x4) must pass exact Schur LDL^T
    L = [
        [Fraction(1, 1), Fraction(0, 1)],
        [Fraction(1, 2), Fraction(1, 3)],
        [Fraction(2, 1), Fraction(-1, 2)],
        [Fraction(3, 2), Fraction(-1, 6)],
    ]
    M_sing = [[sum(L[i][k] * L[j][k] for k in range(2)) for j in range(4)] for i in range(4)]
    ok_s, _, rk_s = certify_psd_exact_q_ldl(M_sing)
    assert ok_s is True
    assert rk_s == 2

    # Indefinite boundary trap (-10^-8 perturbation) must fail closed
    M_bad = [row[:] for row in M_sing]
    M_bad[3][3] -= Fraction(1, 100_000_000)
    ok_b, reason_b, _ = certify_psd_exact_q_ldl(M_bad)
    assert ok_b is False
    assert "negative_pivot" in reason_b


def test_clifford_t_magic_barrier_diagnostic_for_vle_f3c() -> None:
    # Low-T 16q circuit (t=6) beats dense 2^16 statevector via sparsification
    low_t = diagnose_clifford_t_magic_barrier(16, 6, delta=0.05)
    assert low_t["sparsification_beats_dense"] is True
    assert low_t["log2_stabilizer_extent"] < 2.0

    # Deep VL-E F3c 16q brickwork (t=64) exceeds dense 2^16 when delta=0.05
    deep_f3c = diagnose_clifford_t_magic_barrier(16, 64, delta=0.05)
    assert deep_f3c["sparsification_beats_dense"] is False
    assert deep_f3c["log2_stabilizer_extent"] > 14.0


def test_overlapping_sheaf_l1_localizer_shared_plaquette() -> None:
    # 5x5 grid: 40 edges, 16 plaquettes; inject 2 Byzantine faults sharing plaquette (1,1)
    n = 5
    edges = []
    eidx = {}
    for r in range(n):
        for c in range(n - 1):
            eidx[((r, c), (r, c + 1))] = len(edges)
            edges.append(((r, c), (r, c + 1)))
    for r in range(n - 1):
        for c in range(n):
            eidx[((r, c), (r + 1, c))] = len(edges)
            edges.append(((r, c), (r + 1, c)))
    m = len(edges)
    B2 = np.zeros(((n - 1) ** 2, m), dtype=np.float64)
    pid = 0
    for r in range(n - 1):
        for c in range(n - 1):
            B2[pid, eidx[((r, c), (r, c + 1))]] = 1.0
            B2[pid, eidx[((r, c + 1), (r + 1, c + 1))]] = 1.0
            B2[pid, eidx[((r + 1, c), (r + 1, c + 1))]] = -1.0
            B2[pid, eidx[((r, c), (r + 1, c))]] = -1.0
            pid += 1
    rng = np.random.default_rng(99)
    x = rng.uniform(-3.0, 3.0, size=(n, n))
    theta = np.array([x[v] - x[u] for u, v in edges], dtype=np.float64)
    e1 = eidx[((1, 1), (1, 2))]  # top of plaquette (1,1)
    e2 = eidx[((1, 2), (2, 2))]  # right of plaquette (1,1) — overlapping!
    theta[e1] += 3.5
    theta[e2] -= 2.1

    out = localize_overlapping_sheaf_faults_l1(B2, theta)
    assert out["flagged_edge_indices"] == sorted([e1, e2])
    assert out["repaired_flat"] is True
