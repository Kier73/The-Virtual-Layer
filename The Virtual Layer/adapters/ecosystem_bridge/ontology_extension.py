"""Stage 24 (U2.1): Obstruction-Driven Ontology Creation (H^1 != 0 -> Verified Covering Extensions).

Governing Equations (formally proven in `VL-Math/VLMath/Core/ObstructionCoveringExtension.lean`):
  1. Given an obstructed linear system `A x = b` with dual witness `lambda^T A = 0, lambda^T b != 0`:
     - If same-row & same-fiber contradiction (`A_i = A_j, fiber(i) = fiber(j), b_i != b_j`):
         REFUSE FAIL-CLOSED (`IRREDUCIBLE_CONTRADICTION`, Theorem 1b).
     - Otherwise (distinct fiber regimes): synthesize minimal latent column `c_[omega]` with
         `lambda^T c_[omega] != 0`, `rank_Q([A | c_[omega]]) == rank_Q([A | c_[omega] | b])`,
         and 0-LSB preservation on every prior consistent subsystem `S_0` (Theorem 1c).
  2. Given a frustrated cellular sheaf 1-cocycle `[omega] in H^1(X, F) \\ {0}` on a k-cycle:
     - Construct the minimal d-sheeted covering complex `pi : X_tilde_[omega] -> X` where `W^d = 1`,
       trivializing `pi*([omega]) = 0` (`H^1(X_tilde, pi*F) = 0`) while faithfully embedding
       every locally consistent base-sheet open-patch section at 0 LSB (Theorem 2b).

Emits canonical dual-audited schema #34: `vl.ontology-extension.v1` (`contains_float = false`).
"""
from __future__ import annotations

import hashlib
import re
import sys
from collections.abc import Sequence
from fractions import Fraction
from math import gcd
from pathlib import Path
from typing import Any

_VL_PY = str(Path(__file__).resolve().parents[2] / "python")
if _VL_PY not in sys.path:
    sys.path.insert(0, _VL_PY)

from vl.canonical import domain_digest
from vl.capsule import KeyStateCapsule
from vl.sheaf import CellularSheaf, SheafEdge

ONTOLOGY_EXTENSION_SCHEMA: str = "vl.ontology-extension.v1"
STATUS_COVERING_SYNTHESIZED: str = "COVERING_EXTENSION_SYNTHESIZED"
STATUS_IRREDUCIBLE_CONTRADICTION: str = "IRREDUCIBLE_CONTRADICTION"
STATUS_ALREADY_CONSISTENT: str = "ALREADY_FLAT_CONSISTENT"


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _ensure_stage24_paths(ws: Path | None = None) -> dict[str, Path]:
    root = ws or _workspace_root()
    paths = {
        "ifs_bsd": root / "In-Formation-Space-main" / "experiments" / "bsd-structural-transfer",
        "structural_vision": root / "Structural-Vision-main" / "src",
        "temp": root / "temp-main",
        "vl_math": root / "VL-Math" / "VLMath" / "Core",
    }
    for key in ("ifs_bsd", "structural_vision", "temp"):
        p = paths[key]
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)
    return paths


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // gcd(a, b) if a and b else 0


def _fractions_to_primitive_ints(vec: Sequence[Fraction]) -> list[int]:
    """Scale a rational vector by its exact LCM denominator so all entries are strict integers."""
    den = 1
    for q in vec:
        den = _lcm(den, q.denominator)
    ints = [int(q * den) for q in vec]
    g = 0
    for v in ints:
        g = gcd(g, abs(v))
    if g > 1:
        ints = [v // g for v in ints]
    return ints


def _solve_exact_linear_system(
    rows: Sequence[Sequence[int | Fraction]],
    rhs: Sequence[int | Fraction],
) -> tuple[bool, list[Fraction] | None]:
    """Exact Gaussian elimination over Q (`Fraction`) returning one particular solution if consistent."""
    m = len(rows)
    if m == 0:
        return True, []
    n = len(rows[0])
    aug = [[Fraction(x) for x in r] + [Fraction(b)] for r, b in zip(rows, rhs)]
    pivots: list[tuple[int, int]] = []
    r_idx = 0
    for c in range(n):
        piv = None
        for r in range(r_idx, m):
            if aug[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        aug[r_idx], aug[piv] = aug[piv], aug[r_idx]
        pv = aug[r_idx][c]
        aug[r_idx] = [v / pv for v in aug[r_idx]]
        for r in range(m):
            if r != r_idx and aug[r][c] != 0:
                fac = aug[r][c]
                aug[r] = [aug[r][k] - fac * aug[r_idx][k] for k in range(n + 1)]
        pivots.append((r_idx, c))
        r_idx += 1
        if r_idx == m:
            break
    for r in range(r_idx, m):
        if aug[r][n] != 0:
            return False, None
    sol = [Fraction(0)] * n
    for r, c in pivots:
        sol[c] = aug[r][n]
    return True, sol


def _find_dual_obstruction_witness(
    rows: Sequence[Sequence[int | Fraction]],
    rhs: Sequence[int | Fraction],
) -> list[int] | None:
    """Compute exact integer dual witness `lam` with `lam^T A = 0` and `lam^T b != 0`."""
    m = len(rows)
    n = len(rows[0]) if m else 0
    # Perform row ops on [A | b | I_m] over Q; any zero row in A with nonzero b gives lam!
    mat = [
        [Fraction(x) for x in rows[i]]
        + [Fraction(rhs[i])]
        + [Fraction(1 if i == j else 0) for j in range(m)]
        for i in range(m)
    ]
    r_idx = 0
    for c in range(n):
        piv = None
        for r in range(r_idx, m):
            if mat[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        mat[r_idx], mat[piv] = mat[piv], mat[r_idx]
        pv = mat[r_idx][c]
        mat[r_idx] = [v / pv for v in mat[r_idx]]
        for r in range(m):
            if r != r_idx and mat[r][c] != 0:
                fac = mat[r][c]
                mat[r] = [mat[r][k] - fac * mat[r_idx][k] for k in range(n + 1 + m)]
        r_idx += 1
        if r_idx == m:
            break
    for r in range(r_idx, m):
        if mat[r][n] != 0:
            lam_q = mat[r][n + 1 :]
            return _fractions_to_primitive_ints(lam_q)
    return None


# ============================================================================
# 1. Obstruction-Driven Linear Ontology Extension Engine (Theorem 1b & 1c)
# ============================================================================


def extend_obstructed_linear_system(
    coefficients: Sequence[Sequence[int]],
    rhs: Sequence[int],
    fiber_tags: Sequence[str],
    *,
    consistent_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Classify an obstructed linear ground and synthesize a minimal covering latent column if resolvable.

    Directly invokes `In-Formation-Space` `analyze_constraints` before and after extension.
    Refuses fail-closed (`IRREDUCIBLE_CONTRADICTION`) on any same-row, same-fiber contradiction.
    """
    _ensure_stage24_paths()
    import structural_evidence as se

    m = len(coefficients)
    if m == 0 or len(rhs) != m or len(fiber_tags) != m:
        raise ValueError("coefficients, rhs, and fiber_tags must be non-empty of equal length")
    n = len(coefficients[0])

    flat_rep = se.analyze_constraints(coefficients, rhs)
    if flat_rep.consistent:
        return {
            "base_rank": int(flat_rep.coefficient_rank),
            "dual_witness": [],
            "extended_rank": int(flat_rep.coefficient_rank),
            "extension_dims_added": 0,
            "flat_consistent": True,
            "lifted_consistent": True,
            "prior_subsystem_max_drift": 0,
            "status": STATUS_ALREADY_CONSISTENT,
        }

    # Extract exact dual obstruction witness (lam^T A = 0, lam^T b != 0)
    lam = _find_dual_obstruction_witness(coefficients, rhs)
    assert lam is not None
    # Independently verify dual witness algebraically
    for col in range(n):
        assert sum(lam[i] * coefficients[i][col] for i in range(m)) == 0
    lam_dot_b = sum(lam[i] * rhs[i] for i in range(m))
    assert lam_dot_b != 0

    # Gate 1 (Theorem 1b): detect irreducible same-row & same-fiber contradictions (e.g. x=1 & x=2)
    seen_row_fiber: dict[tuple[tuple[int, ...], str], tuple[int, int]] = {}
    for i in range(m):
        key = (tuple(int(v) for v in coefficients[i]), str(fiber_tags[i]))
        if key in seen_row_fiber:
            prev_i, prev_b = seen_row_fiber[key]
            if int(rhs[i]) != prev_b:
                return {
                    "base_augmented_rank": int(flat_rep.augmented_rank),
                    "base_rank": int(flat_rep.coefficient_rank),
                    "contradiction_pair": [prev_i, i],
                    "dual_witness": lam,
                    "extended_rank": int(flat_rep.coefficient_rank),
                    "extension_dims_added": 0,
                    "flat_consistent": False,
                    "lifted_consistent": False,
                    "prior_subsystem_max_drift": 0,
                    "status": STATUS_IRREDUCIBLE_CONTRADICTION,
                }
        else:
            seen_row_fiber[key] = (i, int(rhs[i]))

    # Gate 2: verify each fiber is internally consistent (no intra-fiber contradiction!)
    by_fiber: dict[str, list[int]] = {}
    for i, ftag in enumerate(fiber_tags):
        by_fiber.setdefault(str(ftag), []).append(i)
    for ftag, idxs in by_fiber.items():
        sub_rep = se.analyze_constraints([coefficients[i] for i in idxs], [rhs[i] for i in idxs])
        if not sub_rep.consistent:
            return {
                "base_augmented_rank": int(flat_rep.augmented_rank),
                "base_rank": int(flat_rep.coefficient_rank),
                "contradiction_fiber": ftag,
                "dual_witness": lam,
                "extended_rank": int(flat_rep.coefficient_rank),
                "extension_dims_added": 0,
                "flat_consistent": False,
                "lifted_consistent": False,
                "prior_subsystem_max_drift": 0,
                "status": STATUS_IRREDUCIBLE_CONTRADICTION,
            }

    # Gate 3 (Theorem 1c): construct maximal consistent base subsystem S_0 & minimal latent column c_[omega]
    if consistent_indices is not None:
        s0_idxs = list(consistent_indices)
    else:
        first_fiber = str(fiber_tags[0])
        s0_idxs = list(by_fiber[first_fiber])
    ok_s0, x0 = _solve_exact_linear_system(
        [coefficients[i] for i in s0_idxs],
        [rhs[i] for i in s0_idxs],
    )
    if not ok_s0 or x0 is None:
        return {
            "base_augmented_rank": int(flat_rep.augmented_rank),
            "base_rank": int(flat_rep.coefficient_rank),
            "dual_witness": lam,
            "extended_rank": int(flat_rep.coefficient_rank),
            "extension_dims_added": 0,
            "flat_consistent": False,
            "lifted_consistent": False,
            "prior_subsystem_max_drift": 0,
            "status": STATUS_IRREDUCIBLE_CONTRADICTION,
        }

    # Residual vector r_i = b_i - A_i . x0 (identically 0 on S_0!)
    residuals_q = [
        Fraction(rhs[i]) - sum(Fraction(coefficients[i][j]) * x0[j] for j in range(n))
        for i in range(m)
    ]

    # Check fiber-respecting invariant (Lean Theorem 1b): fiber(p) == fiber(q) => c(p) == c(q).
    # Case 1 (pure fiber offset): residuals_q is constant within every fiber -> 1 latent column suffices!
    # Case 2 (slope/rotation regime shift): residuals vary within a fiber -> NEVER leak `b_i` into
    # features; instead synthesize minimal fiber-gated covering basis columns `1[fiber==f] * A[:, j]`
    # constructed purely from `(A, fiber)`!
    fiber_constant = all(
        len({residuals_q[i] for i in idxs}) == 1 for idxs in by_fiber.values()
    )

    s0_set = set(s0_idxs)
    if fiber_constant:
        c_int = _fractions_to_primitive_ints(residuals_q)
        added_columns: list[list[int]] = [c_int]
        extension_mode = "fiber_constant_latent_column"
    else:
        added_columns = []
        cur_rows = [list(coefficients[i]) for i in range(m)]
        cur_rep = se.analyze_constraints(cur_rows, rhs)
        # Deterministic fiber order excluding fibers fully inside S_0
        for ftag in sorted(by_fiber.keys()):
            f_idxs = [i for i in by_fiber[ftag] if i not in s0_set]
            if not f_idxs:
                continue
            for col_j in range(n):
                if cur_rep.consistent:
                    break
                cand_col = [
                    int(coefficients[i][col_j]) if (str(fiber_tags[i]) == ftag and i not in s0_set) else 0
                    for i in range(m)
                ]
                if not any(v != 0 for v in cand_col):
                    continue
                trial_rows = [cur_rows[i] + [cand_col[i]] for i in range(m)]
                trial_rep = se.analyze_constraints(trial_rows, rhs)
                if trial_rep.coefficient_rank > cur_rep.coefficient_rank:
                    cur_rows = trial_rows
                    cur_rep = trial_rep
                    added_columns.append(cand_col)
            if cur_rep.consistent:
                break
        c_int = added_columns[0]
        extension_mode = "fiber_gated_covering_basis"

    extended_rows = [
        list(coefficients[i]) + [col[i] for col in added_columns]
        for i in range(m)
    ]
    lifted_rep = se.analyze_constraints(extended_rows, rhs)
    assert lifted_rep.consistent
    assert lifted_rep.coefficient_rank == lifted_rep.augmented_rank

    # Verify Theorem 1c(1): dual obstruction witness lam is strictly annihilated by the covering columns
    lam_dots = [sum(lam[i] * col[i] for i in range(m)) for col in added_columns]
    lam_dot_c = next((v for v in lam_dots if v != 0), 0)
    assert lam_dot_c != 0

    # Verify Theorem 1c(3): 0-LSB preservation of S_0 under pullback (x0, 0, ..., 0)
    max_drift = 0
    for i in s0_idxs:
        val_q = sum(Fraction(extended_rows[i][j]) * x0[j] for j in range(n))
        drift = abs((val_q - Fraction(rhs[i])).numerator)
        max_drift = max(max_drift, drift)
        for col in added_columns:
            assert col[i] == 0

    # Exact lifted solution verified over Q
    ok_ext, x_ext = _solve_exact_linear_system(extended_rows, rhs)
    assert ok_ext and x_ext is not None

    return {
        "base_augmented_rank": int(flat_rep.augmented_rank),
        "base_rank": int(flat_rep.coefficient_rank),
        "dual_witness": lam,
        "extended_coefficients": extended_rows,
        "extended_rank": int(lifted_rep.coefficient_rank),
        "extension_dims_added": len(added_columns),
        "extension_mode": extension_mode,
        "fiber_respecting": True,
        "flat_consistent": False,
        "lam_dot_b": int(lam_dot_b),
        "lam_dot_latent_col": int(lam_dot_c),
        "latent_column": c_int,
        "latent_columns": added_columns,
        "lifted_consistent": True,
        "lifted_solution_num_den": [[int(q.numerator), int(q.denominator)] for q in x_ext],
        "prior_subsystem_indices": s0_idxs,
        "prior_subsystem_max_drift": max_drift,
        "status": STATUS_COVERING_SYNTHESIZED,
    }


# ============================================================================
# 2. Frustrated Cellular Sheaf 1-Cocycle -> Sheeted Covering Extension (Thm 2)
# ============================================================================


def extend_frustrated_cycle_sheaf(
    edge_transitions: Sequence[int],
    *,
    modulus_p: int,
    mode: str = "additive",
) -> dict[str, Any]:
    """Lift a frustrated cellular sheaf 1-cocycle on a k-cycle onto its minimal d-sheeted cover.

    Supports both:
      - `mode="additive"` over F_p: edge equation `s(v_{i+1}) - s(v_i) = c_i (mod p)`.
        Monodromy `W = sum(c_i) mod p`; if `W != 0`, `H^1 != 0` and minimal cover has `d = p` sheets!
      - `mode="multiplicative"` over F_p^*: edge equation `s(v_{i+1}) - g_i * s(v_i) = 0 (mod p)`
        pinned at base root `s(v_0) = 1`. Monodromy `W = prod(g_i) mod p`; if `W != 1`, `H^1 != 0`
        and minimal cover has `d = ord_{F_p^*}(W)` sheets (e.g. `d = 2` for Mobius -1)!
    """
    k = len(edge_transitions)
    if k < 2:
        raise ValueError("Cycle sheaf requires k >= 2 edges")
    if mode not in ("additive", "multiplicative"):
        raise ValueError(f"Unsupported sheaf cycle mode: {mode!r}")

    verts = [f"v{i}" for i in range(k)]
    if mode == "additive":
        flat_sheaf = CellularSheaf.scalar_graph(
            verts,
            [(f"e{i}", f"v{i}", f"v{(i + 1) % k}", 1, 1) for i in range(k)],
            modulus=modulus_p,
        )
        discs = {f"e{i}": int(edge_transitions[i]) % modulus_p for i in range(k)}
        flat_res = flat_sheaf.resolve(discs)
        monodromy = sum(int(x) for x in edge_transitions) % modulus_p
        if monodromy == 0:
            return {
                "cover_sheets": 1,
                "cycle_length": k,
                "flat_h1_nonzero": False,
                "lifted_h1_zero": True,
                "mode": mode,
                "modulus_p": modulus_p,
                "monodromy_flat": 0,
                "monodromy_lifted": 0,
                "status": STATUS_ALREADY_CONSISTENT,
            }
        assert not flat_res.consistent

        # Minimal sheet count d = p // gcd(p, monodromy) = p (since p is prime)
        d = modulus_p // gcd(modulus_p, monodromy)
        n_cov = d * k
        cov_verts = [f"c{v}" for v in range(n_cov)]
        cov_sheaf = CellularSheaf.scalar_graph(
            cov_verts,
            [(f"ce{v}", f"c{v}", f"c{(v + 1) % n_cov}", 1, 1) for v in range(n_cov)],
            modulus=modulus_p,
        )
        cov_discs = {f"ce{v}": int(edge_transitions[v % k]) % modulus_p for v in range(n_cov)}
        cov_res = cov_sheaf.resolve(cov_discs)
        assert cov_res.consistent

        # Compute explicit base-sheet open-patch transport section s_patch(i) rooted at s_0 = 0
        # and verify 0-LSB embedding after aligning c0's constant gauge offset!
        assert cov_res.global_section is not None
        sec_cov = [
            int(cov_res.global_section[cov_sheaf.stalk_offsets[f"c{v}"]]) % modulus_p
            for v in range(n_cov)
        ]
        offset = sec_cov[0]
        aligned_sec = [(val - offset) % modulus_p for val in sec_cov]
        # Verify EVERY edge coboundary on the covering cycle
        for v in range(n_cov):
            lhs = (aligned_sec[(v + 1) % n_cov] - aligned_sec[v]) % modulus_p
            assert lhs == cov_discs[f"ce{v}"]
        # Verify 0-LSB base-sheet embedding against local open-patch transport
        cur = 0
        base_patch_drift = 0
        for i in range(k):
            base_patch_drift = max(base_patch_drift, abs(aligned_sec[i] - cur))
            cur = (cur + int(edge_transitions[i])) % modulus_p
        assert base_patch_drift == 0

        lifted_monodromy = (monodromy * d) % modulus_p
        assert lifted_monodromy == 0
        return {
            "base_patch_max_drift": base_patch_drift,
            "cover_sheets": d,
            "cover_vertices": n_cov,
            "cycle_length": k,
            "flat_h1_nonzero": True,
            "lifted_h1_zero": True,
            "lifted_section": aligned_sec,
            "mode": mode,
            "modulus_p": modulus_p,
            "monodromy_flat": monodromy,
            "monodromy_lifted": lifted_monodromy,
            "status": STATUS_COVERING_SYNTHESIZED,
        }

    # Multiplicative gauge sheaf over F_p^*: s(v_{i+1}) - g_i * s(v_i) = 0, pinned s(v_0) = 1
    g_list = [int(x) % modulus_p for x in edge_transitions]
    if any(g == 0 for g in g_list):
        raise ValueError("Multiplicative gauge transitions must be non-zero mod p")
    monodromy = 1
    for g in g_list:
        monodromy = (monodromy * g) % modulus_p

    # Express flat sheaf with pinned root constraint (0*v0 + 1*v0 = 1) using CellularSheaf
    flat_edges = [
        SheafEdge(
            edge_id=f"e{i}",
            src_stalk=f"v{i}",
            dst_stalk=f"v{(i + 1) % k}",
            src_map=((Fraction(g_list[i]),),),
            dst_map=((Fraction(1),),),
        )
        for i in range(k)
    ] + [
        SheafEdge(
            edge_id="pin_root",
            src_stalk="v0",
            dst_stalk="v0",
            src_map=((Fraction(0),),),
            dst_map=((Fraction(1),),),
        )
    ]
    flat_sheaf = CellularSheaf({f"v{i}": 1 for i in range(k)}, flat_edges, modulus=modulus_p)
    flat_discs = {f"e{i}": 0 for i in range(k)}
    flat_discs["pin_root"] = 1
    flat_res = flat_sheaf.resolve(flat_discs)
    if monodromy == 1:
        assert flat_res.consistent
        return {
            "cover_sheets": 1,
            "cycle_length": k,
            "flat_h1_nonzero": False,
            "lifted_h1_zero": True,
            "mode": mode,
            "modulus_p": modulus_p,
            "monodromy_flat": 1,
            "monodromy_lifted": 1,
            "status": STATUS_ALREADY_CONSISTENT,
        }
    assert not flat_res.consistent

    # Exact multiplicative order d = ord_{F_p^*}(monodromy)
    d = 1
    pwr = monodromy
    while pwr != 1:
        pwr = (pwr * monodromy) % modulus_p
        d += 1
        if d > modulus_p:
            raise RuntimeError("Multiplicative order exceeded group order")

    n_cov = d * k
    cov_edges = [
        SheafEdge(
            edge_id=f"ce{v}",
            src_stalk=f"c{v}",
            dst_stalk=f"c{(v + 1) % n_cov}",
            src_map=((Fraction(g_list[v % k]),),),
            dst_map=((Fraction(1),),),
        )
        for v in range(n_cov)
    ] + [
        SheafEdge(
            edge_id="pin_root",
            src_stalk="c0",
            dst_stalk="c0",
            src_map=((Fraction(0),),),
            dst_map=((Fraction(1),),),
        )
    ]
    cov_sheaf = CellularSheaf({f"c{v}": 1 for v in range(n_cov)}, cov_edges, modulus=modulus_p)
    cov_discs = {f"ce{v}": 0 for v in range(n_cov)}
    cov_discs["pin_root"] = 1
    cov_res = cov_sheaf.resolve(cov_discs)
    assert cov_res.consistent

    assert cov_res.global_section is not None
    sec_cov = [
        int(cov_res.global_section[cov_sheaf.stalk_offsets[f"c{v}"]]) % modulus_p
        for v in range(n_cov)
    ]
    for v in range(n_cov):
        assert (sec_cov[(v + 1) % n_cov] - g_list[v % k] * sec_cov[v]) % modulus_p == 0
    assert sec_cov[0] == 1

    # Verify 0-LSB embedding on base sheet v = 0..k-1
    cur = 1
    base_patch_drift = 0
    for i in range(k):
        base_patch_drift = max(base_patch_drift, abs(sec_cov[i] - cur))
        cur = (cur * g_list[i]) % modulus_p
    assert base_patch_drift == 0

    return {
        "base_patch_max_drift": base_patch_drift,
        "cover_sheets": d,
        "cover_vertices": n_cov,
        "cycle_length": k,
        "flat_h1_nonzero": True,
        "lifted_h1_zero": True,
        "lifted_section": sec_cov,
        "mode": mode,
        "modulus_p": modulus_p,
        "monodromy_flat": monodromy,
        "monodromy_lifted": pow(monodromy, d, modulus_p),
        "status": STATUS_COVERING_SYNTHESIZED,
    }


# ============================================================================
# 3. End-to-End Stage 24 Ontology Creation Benchmark + Q16 & VLKC Synthesis
# ============================================================================


def run_stage24_ontology_extension_benchmark(workspace_root: Path | None = None) -> dict[str, Any]:
    """Run the full Stage 24 (U2.1) Obstruction-Driven Ontology Creation benchmark (schema #34)."""
    ws = workspace_root or _workspace_root()
    paths = _ensure_stage24_paths(ws)

    from tempsynth.q16 import Q16_SCALE, Q16Layer, Q16Network

    # Scenario A: Hidden-mode switching affine system (flat Stage 20 refuses; Stage 24 invents latent z!)
    # Features [x0, x1, bias=1]:
    #   Regime 0 ("mode_0"): y = 1*x0 + 2*x1 + 0  (internally consistent: w = (1, 2, 0))
    #   Regime 1 ("mode_1"): y = 1*x0 + 2*x1 + 3  (internally consistent: w = (1, 2, 3), hidden shift +3!)
    lin_A = [
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ]
    lin_b = [1, 2, 3, 4, 5, 6]
    lin_fibers = ["mode_0", "mode_0", "mode_0", "mode_1", "mode_1", "mode_1"]
    lin_ext = extend_obstructed_linear_system(lin_A, lin_b, lin_fibers, consistent_indices=[0, 1, 2])
    assert lin_ext["status"] == STATUS_COVERING_SYNTHESIZED
    assert lin_ext["flat_consistent"] is False
    assert lin_ext["lifted_consistent"] is True
    assert lin_ext["prior_subsystem_max_drift"] == 0

    # Synthesize exact zero-float Q16Network on the extended 3-D ontology (x0, x1, z_latent)!
    # Solution from lin_ext: x0_w = 1, x1_w = 2, z_w = 1 (with latent_column = [0,0,0,1,1,1] * 3 -> w_z = 3!)
    ext_rows = lin_ext["extended_coefficients"]
    sol_nd = lin_ext["lifted_solution_num_den"]
    # Verify exact integer weights for Q16Network
    w_q16 = tuple((num * Q16_SCALE) // den for num, den in sol_nd)
    q16_net = Q16Network(
        input_size=len(w_q16),
        layers=(Q16Layer(weights=(w_q16,), biases=(0,), activation="linear"),),
        name="stage24_lifted_hidden_mode",
    )
    q16_mismatches = 0
    for row_ext, target_y in zip(ext_rows, lin_b):
        out_q16 = q16_net.run_q16([v * Q16_SCALE for v in row_ext])[0]
        if out_q16 != target_y * Q16_SCALE:
            q16_mismatches += 1
    assert q16_mismatches == 0

    # Also lift the extended 2-regime dynamics into an exact VLKC affine_z32 capsule & verify jump!
    # Homogeneous state [x0, x1, z_latent, 1] over Z_{2^32}: x0 += 1, x1 += 2, z_latent = 3
    cap = KeyStateCapsule.from_affine_z32(
        capsule_id="stage24-lifted-hidden-mode",
        values=[0, 0, 3, 1],
        matrix=[
            [1, 0, 0, 1],
            [0, 1, 0, 2],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
    )
    cap_jumped, _ = cap.navigate(1000)
    assert list(cap_jumped.state["values"]) == [1000, 2000, 3, 1]

    # Scenario B1: Frustrated additive 3-cycle sheaf over F_5 (monodromy 3 != 0 -> 5-sheet cover)
    sheaf_add = extend_frustrated_cycle_sheaf([1, 1, 1], modulus_p=5, mode="additive")
    assert sheaf_add["status"] == STATUS_COVERING_SYNTHESIZED
    assert sheaf_add["cover_sheets"] == 5 and sheaf_add["lifted_h1_zero"] is True

    # Scenario B2: Frustrated Mobius multiplicative 3-cycle gauge sheaf over F_7 (W = -1 = 6 -> 2-sheet double cover!)
    sheaf_mul = extend_frustrated_cycle_sheaf([1, 1, 6], modulus_p=7, mode="multiplicative")
    assert sheaf_mul["status"] == STATUS_COVERING_SYNTHESIZED
    assert sheaf_mul["cover_sheets"] == 2 and sheaf_mul["lifted_h1_zero"] is True

    # Scenario C: Irreducible same-state, same-fiber contradiction (x = 1 AND x = 2 on same fiber!) -> MUST STAY REFUSED!
    irr_res = extend_obstructed_linear_system(
        [[1, 0], [1, 0]],
        [1, 2],
        ["same_fiber", "same_fiber"],
    )
    assert irr_res["status"] == STATUS_IRREDUCIBLE_CONTRADICTION
    assert irr_res["lifted_consistent"] is False

    # Lean 4.36.0 formal proof anchor
    lean_file = paths["vl_math"] / "ObstructionCoveringExtension.lean"
    lean_txt = lean_file.read_text(encoding="utf-8")
    lean_code = re.sub(r"/-.*?-/", "", lean_txt, flags=re.DOTALL)
    lean_code = re.sub(r"--[^\n]*", "", lean_code)
    lean_verified = (
        re.search(r"\bsorry\b", lean_code) is None
        and re.search(r"\baxiom\b", lean_code) is None
        and "theorem latent_column_trivializes_linear_obstruction" in lean_code
        and "theorem sheaf_covering_trivializes_cocycle" in lean_code
        and "theorem same_fiber_contradiction_irreducible" in lean_code
    )
    lean_sha256 = hashlib.sha256(lean_file.read_bytes()).hexdigest()

    body: dict[str, Any] = {
        "contains_float": False,
        "irreducible_control": {
            "contradiction_refused": irr_res["status"] == STATUS_IRREDUCIBLE_CONTRADICTION,
            "lifted_consistent": bool(irr_res["lifted_consistent"]),
            "status": str(irr_res["status"]),
        },
        "lean_proof": {
            "lean_file_sha256": lean_sha256,
            "module": "VLMath.Core.ObstructionCoveringExtension",
            "zero_sorry_verified": lean_verified,
        },
        "linear_covering_extension": {
            "base_augmented_rank": int(lin_ext["base_augmented_rank"]),
            "base_rank": int(lin_ext["base_rank"]),
            "extended_rank": int(lin_ext["extended_rank"]),
            "extension_dims_added": int(lin_ext["extension_dims_added"]),
            "flat_consistent": bool(lin_ext["flat_consistent"]),
            "lam_dot_latent_col_nonzero": int(lin_ext["lam_dot_latent_col"]) != 0,
            "lifted_consistent": bool(lin_ext["lifted_consistent"]),
            "prior_subsystem_max_drift": int(lin_ext["prior_subsystem_max_drift"]),
            "q16_network_digest": q16_net.fingerprint,
            "q16_regime_mismatches": q16_mismatches,
            "status": str(lin_ext["status"]),
            "vlkc_capsule_digest": cap_jumped.capsule_digest,
        },
        "schema": ONTOLOGY_EXTENSION_SCHEMA,
        "sheaf_covering_extensions": {
            "additive_cycle_p5": {
                "base_patch_max_drift": int(sheaf_add["base_patch_max_drift"]),
                "cover_sheets": int(sheaf_add["cover_sheets"]),
                "flat_h1_nonzero": bool(sheaf_add["flat_h1_nonzero"]),
                "lifted_h1_zero": bool(sheaf_add["lifted_h1_zero"]),
                "monodromy_flat": int(sheaf_add["monodromy_flat"]),
                "monodromy_lifted": int(sheaf_add["monodromy_lifted"]),
                "status": str(sheaf_add["status"]),
            },
            "mobius_cycle_p7": {
                "base_patch_max_drift": int(sheaf_mul["base_patch_max_drift"]),
                "cover_sheets": int(sheaf_mul["cover_sheets"]),
                "flat_h1_nonzero": bool(sheaf_mul["flat_h1_nonzero"]),
                "lifted_h1_zero": bool(sheaf_mul["lifted_h1_zero"]),
                "monodromy_flat": int(sheaf_mul["monodromy_flat"]),
                "monodromy_lifted": int(sheaf_mul["monodromy_lifted"]),
                "status": str(sheaf_mul["status"]),
            },
        },
        "status": STATUS_COVERING_SYNTHESIZED,
    }
    receipt = {**body, "receipt_digest": domain_digest(ONTOLOGY_EXTENSION_SCHEMA, body)}
    return {
        "linear_extension": lin_ext,
        "q16_network": q16_net,
        "receipt": receipt,
        "sheaf_additive": sheaf_add,
        "sheaf_mobius": sheaf_mul,
    }
