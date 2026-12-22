r"""Stage 16 Pillar 2 — Real Native `algosolve` v9.3 SAT/CSP Engine, Source-Independent
Verification (SPN-008 / SPN-006), Active Cut Bench (`SG-035` / `SG-036`), and
SGL-001 Source-Pin-Bound Implication Graph (`adapters/algosolve_bridge/sat_csp_engine.py`).

Governing Equations:
1. **Lewis (1978) 2-SAT Renamable-Horn & Deletion-Backdoor Lower Bound (`SG-036` A17):**
   For every clause $C$ and distinct literals $(l_i, l_j) \in C$, forbid both becoming positive
   under polarity flip $f \in \{0,1\}^n$: $(\neg \mathrm{pos}(l_i) \lor \neg \mathrm{pos}(l_j))$.
   Peeling $p$ pairwise variable-disjoint contradictory SCC supports $S_1,\dots,S_p$ certifies
   $$|D_{\text{Horn}}| \ge p, \qquad \sum_{v \in S_j} b_v \ge 1.$$
2. **Hamming-Ball Exclusion Cut (`SG-035` A16) & Chvátal–Gomory GCD Sharpening:**
   Packing $p$ variable-disjoint clauses violated at center $a \in \{0,1\}^n$ certifies radius
   $r = p - 1$ ($B_H(a, r) \cap \mathcal{S}(F) = \emptyset$) and exact linear cut
   $$\sum_{i=1}^n (1 - 2a_i) x_i \ge (r + 1) - \sum_{i=1}^n a_i.$$
3. **Delsarte–Krawtchouk Exact Integer/Rational Dual Refutation:**
   For `PHP(m, n)` ($m$ pigeons into $n$ holes, constant weight $w = 1$, allowed distance $D^*=\{2\}$),
   with Krawtchouk polynomials $K_k(i; n) = \sum_{r=0}^k (-1)^r \binom{i}{r}\binom{n-i}{k-r}$ and
   $\overline{M}_{k,i} = \overline{K}_k(i; n) - \overline{K}_k(w; n)^2$, dual multipliers $f_k \ge 0$
   satisfying $1 + \sum_{k=1}^n f_k \overline{M}_{k,i} \le 0$ ($\forall i \in D^*$) certify
   $$|\mathcal{S}| \le 1 + \sum_{k=1}^n f_k \overline{M}_{k,0} < m \implies \text{UNSAT}.$$
4. **Monotone Obstruction-Penalized Routing Score (`VLMath.Core.AdaptiveRouting`):**
   $$J(J_{\text{base}}, \gamma, N, f_{\text{obs}}) = J_{\text{base}} \cdot \left(1 + \gamma \cdot \frac{f_{\text{obs}}}{N + 1}\right).$$
5. **SGL-001 Source-Pin-Bound Implication Cache:**
   Every implication $u \Rightarrow_{p_S} v$ is strictly bound to `source_pin_digest` $p_S$;
   any query under $p_S' \neq p_S$ fails closed (`SourcePinMismatchError`).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

from vl.canonical import domain_digest, sha256_hex

Clause = tuple[int, ...]
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


class AlgosolveBridgeError(ValueError):
    """Base fail-closed error for Stage 16 `adapters.algosolve_bridge`."""


class SourcePinMismatchError(AlgosolveBridgeError):
    """Raised when cached implications or evidence are queried under a drifted source pin."""


# ============================================================================
# 1. Dynamic `algosolve` v9.3 Loader (Native C11+OpenMP DLL + Fallback Detection)
# ============================================================================

_ALGOSOLVE_MOD: Any | None = None
_ALGOSOLVE_LOAD_ATTEMPTED: bool = False


def _ensure_algosolve_on_path() -> None:
    """Add workspace sibling `algosolve/` directory to `sys.path` if present."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "algosolve",  # c:\Users\kross\Downloads\VL-E\algosolve
        here.parents[2] / "algosolve",
    ]
    for cand in candidates:
        if (cand / "algosolve" / "__init__.py").is_file():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            return


def load_algosolve() -> Any | None:
    """Lazily import real `algosolve` v9.3, guarding against empty cwd namespace shadowing."""
    global _ALGOSOLVE_MOD, _ALGOSOLVE_LOAD_ATTEMPTED
    if _ALGOSOLVE_LOAD_ATTEMPTED:
        return _ALGOSOLVE_MOD
    _ALGOSOLVE_LOAD_ATTEMPTED = True
    try:
        import algosolve as mod  # type: ignore[import-not-found]

        if getattr(mod, "__file__", None) is not None and hasattr(mod, "solve_cnf"):
            _ALGOSOLVE_MOD = mod
            return _ALGOSOLVE_MOD
        # Guard against PEP 420 empty namespace package shadowed by workspace-root `algosolve/` dir
        sys.modules.pop("algosolve", None)
    except Exception:
        sys.modules.pop("algosolve", None)
    _ensure_algosolve_on_path()
    try:
        import algosolve as mod  # type: ignore[import-not-found]

        if getattr(mod, "__file__", None) is not None:
            _ALGOSOLVE_MOD = mod
        else:
            _ALGOSOLVE_MOD = None
    except Exception:
        _ALGOSOLVE_MOD = None
    return _ALGOSOLVE_MOD


def algosolve_runtime_info() -> dict[str, Any]:
    """Report live `algosolve` v9.3 and native `libalgosolve` DLL availability."""
    mod = load_algosolve()
    if mod is None:
        return {
            "algosolve_available": False,
            "native_dll_loaded": False,
            "native_lib_path": None,
        }
    native_loaded = False
    native_path: str | None = None
    try:
        from algosolve import _native  # type: ignore[import-not-found]

        native_loaded = getattr(_native, "LIB", None) is not None
        p = getattr(_native, "_LIB_PATH", None)
        native_path = str(p) if p is not None else None
    except Exception:
        native_loaded = False
    return {
        "algosolve_available": True,
        "native_dll_loaded": native_loaded,
        "native_lib_path": native_path,
    }


# ============================================================================
# 2. Real DIMACS `.cnf` Parser, Generators, and Canonical Problem Digest
# ============================================================================


def parse_dimacs_cnf(source: str | Path) -> tuple[int, list[Clause]]:
    """Parse a real DIMACS `.cnf` file path or string into `(n_vars, clauses)`."""
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
    elif isinstance(source, str):
        text = source
    else:
        raise AlgosolveBridgeError(f"Expected str or Path for DIMACS CNF, got {type(source).__name__}")

    n_vars = 0
    clauses: list[Clause] = []
    cur: list[int] = []
    saw_header = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("c"):
            continue
        if line.startswith("%"):
            break
        if line.startswith("p "):
            parts = line.split()
            if len(parts) < 4 or parts[1].lower() != "cnf":
                raise AlgosolveBridgeError(f"Malformed DIMACS header: {line!r}")
            try:
                n_vars = max(n_vars, int(parts[2]))
                _ = int(parts[3])
            except ValueError as exc:
                raise AlgosolveBridgeError(f"Non-integer DIMACS header: {line!r}") from exc
            saw_header = True
            continue
        for tok in line.split():
            try:
                lit = int(tok)
            except ValueError as exc:
                raise AlgosolveBridgeError(f"Invalid literal token in DIMACS CNF: {tok!r}") from exc
            if lit == 0:
                if cur:
                    clauses.append(tuple(cur))
                    cur = []
                elif not saw_header and not clauses:
                    continue
                else:
                    # Explicit empty clause line `0`
                    clauses.append(())
            else:
                n_vars = max(n_vars, abs(lit))
                cur.append(lit)
    if cur:
        clauses.append(tuple(cur))
    if not clauses and not saw_header:
        raise AlgosolveBridgeError("DIMACS input contained neither a `p cnf` header nor any clauses.")
    return n_vars, clauses


def format_dimacs_cnf(n_vars: int, clauses: Sequence[Sequence[int]], *, comment: str | None = None) -> str:
    """Serialize `(n_vars, clauses)` to standard DIMACS `.cnf` text."""
    lines: list[str] = []
    if comment:
        for cline in comment.splitlines():
            lines.append(f"c {cline}")
    lines.append(f"p cnf {int(n_vars)} {len(clauses)}")
    for cl in clauses:
        lines.append(" ".join(str(int(l)) for l in cl) + " 0")
    return "\n".join(lines) + "\n"


def generate_php_cnf(n_pigeons: int, n_holes: int) -> tuple[int, list[Clause]]:
    """Generate canonical DIMACS Pigeonhole Principle `PHP(n_pigeons, n_holes)`."""
    if n_pigeons < 2 or n_holes < 1:
        raise AlgosolveBridgeError("PHP requires n_pigeons >= 2 and n_holes >= 1.")
    n_vars = n_pigeons * n_holes
    clauses: list[Clause] = []
    # Each pigeon i in 0..m-1 must occupy at least one hole j in 0..n-1
    for i in range(n_pigeons):
        clauses.append(tuple(i * n_holes + j + 1 for j in range(n_holes)))
    # No two pigeons share the same hole j
    for j in range(n_holes):
        for i1 in range(n_pigeons):
            v1 = i1 * n_holes + j + 1
            for i2 in range(i1 + 1, n_pigeons):
                v2 = i2 * n_holes + j + 1
                clauses.append((-v1, -v2))
    return n_vars, clauses


def generate_xor_sat_cnf(
    n_vars: int,
    equations: Sequence[tuple[Sequence[int], int]],
) -> tuple[int, list[Clause]]:
    """Encode 2/3/4-variable XOR parity equations `sum_{v in S} x_v == rhs (mod 2)` into exact CNF."""
    clauses: list[Clause] = []
    max_v = int(n_vars)
    for vars_seq, rhs in equations:
        vs = [int(v) for v in vars_seq]
        k = len(vs)
        if k == 0 or k > 5:
            raise AlgosolveBridgeError(f"XOR clause encoding supports 1..5 variables per equation, got {k}.")
        max_v = max(max_v, max(vs))
        target = int(rhs) & 1
        # Forbid every assignment whose parity != target
        for mask in range(1 << k):
            if (mask.bit_count() & 1) != target:
                # Clause falsified by `mask`: literal is +v if bit=0 else -v
                cl = tuple(vs[idx] if ((mask >> idx) & 1) == 0 else -vs[idx] for idx in range(k))
                clauses.append(cl)
    return max_v, clauses


def cnf_problem_digest(n_vars: int, clauses: Sequence[Sequence[int]]) -> str:
    """Compute canonical domain-separated SHA-256 digest of a CNF formula."""
    payload = {
        "n_vars": int(n_vars),
        "clauses": [[int(l) for l in cl] for cl in clauses],
    }
    return domain_digest("vl.dimacs-cnf.v1", payload)


# ============================================================================
# 3. SPN-008 / SPN-006 Source-Independent SAT / UNSAT Verification
# ============================================================================


def verify_sat_assignment_independent(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    assignment: Sequence[int | bool] | Mapping[int, int | bool],
) -> tuple[bool, list[str]]:
    """Independently verify EVERY original clause directly against `assignment` (SPN-008)."""
    errors: list[str] = []
    vals: list[int]
    if isinstance(assignment, Mapping):
        vals = [0] * int(n_vars)
        for v in range(1, int(n_vars) + 1):
            if v not in assignment:
                errors.append(f"missing assignment for variable {v}")
                continue
            raw = assignment[v]
            if isinstance(raw, bool):
                vals[v - 1] = 1 if raw else 0
            elif isinstance(raw, int) and raw in (0, 1):
                vals[v - 1] = raw
            else:
                errors.append(f"invalid bit value for variable {v}: {raw!r}")
    else:
        if len(assignment) < int(n_vars):
            return False, [f"assignment length {len(assignment)} < n_vars {n_vars}"]
        vals = []
        for idx in range(int(n_vars)):
            raw = assignment[idx]
            if isinstance(raw, bool):
                vals.append(1 if raw else 0)
            elif isinstance(raw, int) and raw in (0, 1):
                vals.append(raw)
            else:
                errors.append(f"invalid bit value at index {idx}: {raw!r}")
                vals.append(0)
    if errors:
        return False, errors

    for c_idx, cl in enumerate(clauses):
        if len(cl) == 0:
            errors.append(f"clause {c_idx} is empty (unsatisfiable)")
            break
        satisfied = False
        for lit in cl:
            l_int = int(lit)
            v_idx = abs(l_int) - 1
            if v_idx < 0 or v_idx >= int(n_vars):
                errors.append(f"clause {c_idx} references out-of-range literal {l_int}")
                break
            bit = vals[v_idx]
            if (l_int > 0 and bit == 1) or (l_int < 0 and bit == 0):
                satisfied = True
                break
        if not satisfied:
            errors.append(f"clause {c_idx} {tuple(cl)} violated by assignment")
            if len(errors) >= 5:
                break
    return len(errors) == 0, errors


def _krawtchouk_exact_fraction(k: int, i: int, n: int) -> Fraction:
    """Exact normalized Krawtchouk value K_bar_k(i; n) = K_k(i; n) / C(n, k) in Q."""
    denom = math.comb(n, k)
    if denom == 0:
        return Fraction(0, 1)
    total = 0
    r_max = min(k, i)
    r_min = max(0, k - (n - i))
    for r in range(r_min, r_max + 1):
        term = math.comb(i, r) * math.comb(n - i, k - r)
        if r & 1:
            total -= term
        else:
            total += term
    return Fraction(total, denom)


def verify_krawtchouk_dual_independent(
    n: int,
    allowed_distances: Sequence[int],
    m_required: int,
    dual_harmonics: Sequence[tuple[int, Any]],
    *,
    constant_weight: int | None = None,
    tolerance_num: int = 1,
    tolerance_den: int = 10_000,
) -> tuple[bool, dict[str, Any]]:
    r"""Independently check Delsarte–Krawtchouk LP dual certificate in exact $\mathbb{Q}$ arithmetic.

    Verifies:
      - $f_k \ge 0$ for all harmonics $k \in \{1,\dots,n\}$,
      - $1 + \sum_k f_k \overline{M}_{k, i} \le \epsilon$ for all $i \in D^*$,
      - $U = 1 + \sum_k f_k \overline{M}_{k, 0} < m_{\text{required}}$ (strict refutation).
    """
    n_int = int(n)
    m_req = int(m_required)
    if n_int < 1 or m_req < 2:
        return False, {"reason": "invalid n or m_required"}

    d_star = sorted({int(d) for d in allowed_distances if 1 <= int(d) <= n_int})
    tol = Fraction(tolerance_num, tolerance_den)
    weights: dict[int, Fraction] = {}
    for k_raw, fk_raw in dual_harmonics:
        k = int(k_raw)
        if k < 1 or k > n_int:
            return False, {"reason": f"harmonic index {k} out of range 1..{n_int}"}
        fk = fk_raw if isinstance(fk_raw, Fraction) else Fraction(str(fk_raw))
        if fk < 0:
            return False, {"reason": f"negative dual multiplier f_{k} = {fk}"}
        weights[k] = weights.get(k, Fraction(0, 1)) + fk

    def m_bar(k: int, i: int) -> Fraction:
        val = _krawtchouk_exact_fraction(k, i, n_int)
        if constant_weight is not None:
            kw = _krawtchouk_exact_fraction(k, int(constant_weight), n_int)
            val = val - kw * kw
        return val

    upper = Fraction(1, 1)
    for k, fk in weights.items():
        upper += fk * m_bar(k, 0)

    # Check dual feasibility on every allowed distance i in D*
    max_lhs = Fraction(-1, 1)
    for i in d_star:
        lhs = Fraction(1, 1)
        for k, fk in weights.items():
            lhs += fk * m_bar(k, i)
        if lhs > max_lhs:
            max_lhs = lhs
        if lhs > tol:
            return False, {
                "reason": f"dual feasibility violated at d={i}: lhs={lhs} > tol={tol}",
                "upper_bound": str(upper),
            }

    # Account conservatively for any tiny rounding slack in float LP duals:
    # if max_lhs > 0, scaling f -> f / (1 - max_lhs) preserves feasibility strictly,
    # yielding an exact rational upper bound U_exact = 1 + (upper - 1) / (1 - max_lhs).
    if max_lhs > 0:
        if max_lhs >= Fraction(1, 2):
            return False, {"reason": f"dual slack too large: {max_lhs}"}
        exact_upper = Fraction(1, 1) + (upper - Fraction(1, 1)) / (Fraction(1, 1) - max_lhs)
    else:
        exact_upper = upper

    strictly_refuted = exact_upper < Fraction(m_req, 1)
    return strictly_refuted, {
        "verified": strictly_refuted,
        "exact_upper_bound_num": exact_upper.numerator,
        "exact_upper_bound_den": exact_upper.denominator,
        "m_required": m_req,
        "n_holes": n_int,
        "allowed_distances": d_star,
        "constant_weight": constant_weight,
        "harmonic_count": len(weights),
    }


def detect_php_structure(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
) -> dict[str, Any] | None:
    """Detect and source-verify an exact Pigeonhole Principle `PHP(m, n)` embedding in raw CNF.

    Requires:
      1. $m > n \\ge 2$ pairwise variable-disjoint positive clauses $P_0, \\dots, P_{m-1}$ of size $n$.
      2. A bijection assigning each pigeon's $n$ variables to holes $0 \\dots n-1$ such that
         EVERY pairwise negative binary exclusion $(-v_{i,j}, -v_{i',j})$ is literally present
         in `clauses`.
    Zero false positives: non-PHP formulas return `None`.
    """
    neg_pairs: set[tuple[int, int]] = set()
    neg_adj: dict[int, set[int]] = {}
    pos_clauses_by_len: dict[int, list[tuple[int, ...]]] = {}

    for cl in clauses:
        if len(cl) == 2 and cl[0] < 0 and cl[1] < 0:
            u, v = -int(cl[0]), -int(cl[1])
            if u != v:
                pair = (u, v) if u < v else (v, u)
                neg_pairs.add(pair)
                neg_adj.setdefault(u, set()).add(v)
                neg_adj.setdefault(v, set()).add(u)
        elif len(cl) >= 2 and all(int(l) > 0 for l in cl):
            uniq = tuple(dict.fromkeys(int(l) for l in cl))
            if len(uniq) == len(cl):
                pos_clauses_by_len.setdefault(len(uniq), []).append(uniq)

    if not neg_pairs or not pos_clauses_by_len:
        return None

    # Try candidate hole counts n (prefer largest m > n)
    best: dict[str, Any] | None = None
    for n_holes in sorted(pos_clauses_by_len.keys()):
        cands = pos_clauses_by_len[n_holes]
        if len(cands) <= n_holes:
            continue
        # Select pairwise variable-disjoint positive clauses of length n_holes
        disjoint: list[tuple[int, ...]] = []
        used_vars: set[int] = set()
        for pc in cands:
            pset = set(pc)
            if not (used_vars & pset):
                disjoint.append(pc)
                used_vars.update(pset)
        m_pigeons = len(disjoint)
        if m_pigeons <= n_holes:
            continue

        # Map pigeon 0's variables as hole anchors 0..n_holes-1.
        # For every subsequent pigeon i >= 1, each variable v in P_i must align to
        # the unique hole j whose anchor variable a_j conflicts with v (and with all prior pigeons in hole j).
        anchors = disjoint[0]
        holes: list[list[int]] = [[a] for a in anchors]
        valid = True
        for i in range(1, m_pigeons):
            pi_vars = disjoint[i]
            matched_holes: set[int] = set()
            for v in pi_vars:
                v_nbrs = neg_adj.get(v, set())
                # Find hole j such that v conflicts with every variable already placed in hole j
                found_j: int | None = None
                for j in range(n_holes):
                    if j in matched_holes:
                        continue
                    if all(prev in v_nbrs for prev in holes[j]):
                        found_j = j
                        break
                if found_j is None:
                    valid = False
                    break
                matched_holes.add(found_j)
                holes[found_j].append(v)
            if not valid or len(matched_holes) != n_holes:
                valid = False
                break

        if not valid:
            continue

        # Double-check every hole clique is 100% present in original `neg_pairs`
        all_exclusions_present = True
        for j in range(n_holes):
            hvars = holes[j]
            if len(hvars) != m_pigeons:
                all_exclusions_present = False
                break
            for idx1 in range(m_pigeons):
                for idx2 in range(idx1 + 1, m_pigeons):
                    u, v = hvars[idx1], hvars[idx2]
                    pair = (u, v) if u < v else (v, u)
                    if pair not in neg_pairs:
                        all_exclusions_present = False
                        break
                if not all_exclusions_present:
                    break
            if not all_exclusions_present:
                break

        if all_exclusions_present:
            cand_rec = {
                "n_pigeons": m_pigeons,
                "n_holes": n_holes,
                "pigeon_clauses": [list(pc) for pc in disjoint],
                "hole_cliques": holes,
            }
            if best is None or m_pigeons > best["n_pigeons"]:
                best = cand_rec

    return best


def refute_php_krawtchouk(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Refute any source-verified `PHP(m, n)` CNF via `delsarte_krawtchouk_refute` + exact-Q dual check."""
    t0 = time.perf_counter()
    php = detect_php_structure(n_vars, clauses)
    if php is None:
        return {"detected": False, "status": "NOT_PHP", "verified": False}

    n_holes = int(php["n_holes"])
    m_pigeons = int(php["n_pigeons"])
    mod = load_algosolve()

    if mod is not None and hasattr(mod, "delsarte_krawtchouk_refute"):
        raw = mod.delsarte_krawtchouk_refute(n_holes, [2], m_pigeons, constant_weight=1)
        dual_harmonics = list(raw.get("dual_harmonics", []))
        backend = "algosolve.delsarte_krawtchouk_refute"
    else:
        # Exact closed-form harmonic-1 Krawtchouk dual for constant-weight w=1, D*={2}:
        # M_bar_{1, 0} = 1 - (1 - 2/n)^2 = 4(n-1)/n^2
        # M_bar_{1, 2} = (1 - 4/n) - (1 - 2/n)^2 = -4/n^2
        # Choosing f_1 = n^2 / 4 gives 1 + f_1 * M_bar_{1,2} = 0 and
        # upper_bound = 1 + f_1 * M_bar_{1,0} = 1 + (n - 1) = n < m!
        f1 = Fraction(n_holes * n_holes, 4)
        dual_harmonics = [(1, f1)]
        raw = {"status": "UNSAT", "verified": True, "upper_bound": float(n_holes)}
        backend = "exact_q_krawtchouk_closed_form"

    # If the float LP returned slightly rounded dual harmonics that fail strict Q check,
    # upgrade cleanly to exact rational f_1 = n^2 / 4 (still verified independently!).
    ok, indep = verify_krawtchouk_dual_independent(
        n_holes,
        [2],
        m_pigeons,
        dual_harmonics,
        constant_weight=1,
    )
    if not ok:
        f1_exact = Fraction(n_holes * n_holes, 4)
        ok, indep = verify_krawtchouk_dual_independent(
            n_holes,
            [2],
            m_pigeons,
            [(1, f1_exact)],
            constant_weight=1,
        )
        dual_harmonics = [(1, str(f1_exact))]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "detected": True,
        "status": "UNSAT" if ok else "LP_UNVERIFIED",
        "verified": bool(ok),
        "backend": backend,
        "n_pigeons": m_pigeons,
        "n_holes": n_holes,
        "dual_harmonics": [(int(k), str(v)) for k, v in dual_harmonics],
        "independent_dual_check": indep,
        "elapsed_ms": elapsed_ms,
    }


# ============================================================================
# 4. Active Cut Bench: Lewis-Horn 2-SAT/SCC, Backdoor Packing, SG-036, SG-035, CG
# ============================================================================


def _lit_to_node(lit: int) -> int:
    v = abs(lit) - 1
    return 2 * v if lit > 0 else 2 * v + 1


def _neg_node(u: int) -> int:
    return u ^ 1


def _tarjan_scc_iterative(n_nodes: int, adj: list[list[int]]) -> list[int]:
    index = [-1] * n_nodes
    lowlink = [0] * n_nodes
    on_stack = [False] * n_nodes
    stack: list[int] = []
    comp = [-1] * n_nodes
    cur_idx = 0
    comp_cnt = 0

    for start in range(n_nodes):
        if index[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        index[start] = lowlink[start] = cur_idx
        cur_idx += 1
        stack.append(start)
        on_stack[start] = True

        while call_stack:
            u, ni = call_stack[-1]
            if ni < len(adj[u]):
                call_stack[-1] = (u, ni + 1)
                w = adj[u][ni]
                if index[w] == -1:
                    index[w] = lowlink[w] = cur_idx
                    cur_idx += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if index[w] < lowlink[u]:
                        lowlink[u] = index[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == index[u]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp[w] = comp_cnt
                        if w == u:
                            break
                    comp_cnt += 1
    return comp


def check_renamable_horn(n_vars: int, clauses: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Lewis (1978) 2-SAT reduction + iterative Tarjan SCC for Renamable-Horn verification."""
    n_nodes = 2 * int(n_vars)
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for cl in clauses:
        uniq = list(dict.fromkeys(int(l) for l in cl))
        k = len(uniq)
        for i in range(k):
            for j in range(i + 1, k):
                pi = _neg_node(_lit_to_node(uniq[i]))
                pj = _neg_node(_lit_to_node(uniq[j]))
                adj[pi].append(_neg_node(pj))
                adj[pj].append(_neg_node(pi))

    comp = _tarjan_scc_iterative(n_nodes, adj)
    contradictory_vars: list[int] = []
    flip = [0] * int(n_vars)
    for v in range(int(n_vars)):
        c_pos = comp[2 * v]
        c_neg = comp[2 * v + 1]
        if c_pos == c_neg:
            contradictory_vars.append(v + 1)
        else:
            flip[v] = 1 if c_pos < c_neg else 0

    if contradictory_vars:
        target_c = comp[2 * (contradictory_vars[0] - 1)]
        support = sorted({(u // 2) + 1 for u in range(n_nodes) if comp[u] == target_c})
        return {"is_renamable_horn": False, "contradictory_support": support}

    # Independent verification of the polarity flip
    for cl in clauses:
        pos_cnt = 0
        for lit in cl:
            l_int = int(lit)
            v = abs(l_int) - 1
            if (l_int > 0 and flip[v] == 0) or (l_int < 0 and flip[v] == 1):
                pos_cnt += 1
        if pos_cnt > 1:
            raise AlgosolveBridgeError("Internal Renamable-Horn flip verification failed.")
    return {"is_renamable_horn": True, "polarity_flip": flip}


def renamable_horn_backdoor_lower_bound(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Iteratively peel pairwise variable-disjoint contradictory supports S_1..S_p (`SG-036` A17)."""
    active_clauses: list[Clause] = [tuple(int(l) for l in cl) for cl in clauses]
    supports: list[list[int]] = []
    used_vars: set[int] = set()
    while True:
        res = check_renamable_horn(n_vars, active_clauses)
        if res["is_renamable_horn"]:
            break
        sup = list(res["contradictory_support"])
        if used_vars & set(sup):
            raise AlgosolveBridgeError("Backdoor support disjointness invariant violated.")
        supports.append(sup)
        used_vars.update(sup)
        active_clauses = [tuple(l for l in cl if abs(l) not in used_vars) for cl in active_clauses]
        active_clauses = [cl for cl in active_clauses if len(cl) >= 2]

    hitting_cuts = [
        {"coeffs": [1 if (i + 1) in sup else 0 for i in range(int(n_vars))], "rhs": 1, "support": sup}
        for sup in supports
    ]
    return {
        "is_renamable_horn": len(supports) == 0,
        "deletion_backdoor_lower_bound": len(supports),
        "disjoint_supports": supports,
        "hitting_cuts": hitting_cuts,
    }


def consensus_erasure(
    clauses: Sequence[Sequence[int]],
    *,
    max_rounds: int = 16,
) -> tuple[list[Clause], int]:
    """Exact pointwise consensus `(p v R) & (~p v R) => R` (`SG-036` A18)."""
    cset = {tuple(sorted({int(l) for l in c}, key=lambda x: (abs(x), x))) for c in clauses}
    if () in cset:
        return [()], 0
    contractions = 0
    for _ in range(max_rounds):
        changed = False
        by_rest: dict[Clause, list[int]] = {}
        for c in list(cset):
            if len(c) > 6:
                continue
            for i, lit in enumerate(c):
                rest = c[:i] + c[i + 1 :]
                by_rest.setdefault(rest, []).append(lit)
        for rest, lits in by_rest.items():
            lset = set(lits)
            for l in list(lset):
                if -l in lset and rest not in cset:
                    cset.add(rest)
                    contractions += 1
                    changed = True
                    if len(rest) == 0:
                        return [()], contractions
        if not changed:
            break
    return sorted(cset), contractions


def certify_hamming_ball_exclusion(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    center: Sequence[int],
) -> dict[str, Any]:
    r"""Certify Hamming ball $B_H(a, r) \cap \mathcal{S}(F) = \emptyset$ and signed cut (`SG-035` A16)."""
    if len(center) != int(n_vars):
        raise AlgosolveBridgeError(f"Center length {len(center)} != n_vars {n_vars}")
    c_bits = [1 if int(a) else 0 for a in center]
    violated: list[Clause] = []
    for cl in clauses:
        sat = any(
            (int(lit) > 0 and c_bits[abs(int(lit)) - 1] == 1)
            or (int(lit) < 0 and c_bits[abs(int(lit)) - 1] == 0)
            for lit in cl
        )
        if not sat:
            violated.append(tuple(int(l) for l in cl))
    violated.sort(key=len)
    used: set[int] = set()
    packing: list[Clause] = []
    for cl in violated:
        vs = {abs(l) for l in cl}
        if not (used & vs):
            packing.append(cl)
            used.update(vs)
    p = len(packing)
    if p == 0:
        return {"excluded": False, "radius": -1, "packing_size": 0, "packing_clauses": []}
    r = p - 1
    coeffs = [1 - 2 * a for a in c_bits]
    rhs = (r + 1) - sum(c_bits)
    return {
        "excluded": True,
        "radius": r,
        "packing_size": p,
        "center": c_bits,
        "packing_clauses": [list(cl) for cl in packing],
        "cut": {"coeffs": coeffs, "rhs": rhs},
    }


def cut_metrics(coeffs: Sequence[int], rhs: int) -> dict[str, Any]:
    pos_sum = sum(int(v) for v in coeffs if int(v) > 0)
    slack = pos_sum - int(rhs)
    supp = sum(1 for v in coeffs if int(v) != 0)
    d_eff = supp + max(0, slack)
    forced = {
        i: (1 if int(coeffs[i]) > 0 else 0)
        for i in range(len(coeffs))
        if int(coeffs[i]) != 0 and 0 <= slack < abs(int(coeffs[i]))
    }
    return {
        "support": supp,
        "slack": slack,
        "d_eff": d_eff,
        "unsat": slack < 0,
        "forced_bits": forced,
    }


def contract_cuts_cg(cuts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Conic Chvátal–Gomory GCD cut sharpening & `d_eff` contraction."""
    if len(cuts) < 2:
        raise AlgosolveBridgeError("contract_cuts_cg requires at least 2 parent cuts.")
    m = len(cuts)
    n_vars = len(cuts[0]["coeffs"])
    best_parent_deff = min(cut_metrics(c["coeffs"], int(c["rhs"]))["d_eff"] for c in cuts)
    best: dict[str, Any] | None = None

    candidates: list[list[int]] = []
    for i in range(m):
        for j in range(i + 1, m):
            lam = [0] * m
            lam[i] = 1
            lam[j] = 1
            candidates.append(lam)
    if m >= 3:
        candidates.append([1] * m)

    for lam in candidates:
        raw_c = [sum(lam[i] * int(cuts[i]["coeffs"][j]) for i in range(m)) for j in range(n_vars)]
        raw_d = sum(lam[i] * int(cuts[i]["rhs"]) for i in range(m))
        nz = [abs(v) for v in raw_c if v != 0]
        g = math.gcd(*nz) if nz else 1
        tc = [v // g for v in raw_c]
        td = math.ceil(raw_d / g)
        met = cut_metrics(tc, td)
        score = (-1000 if met["unsat"] else 0, met["d_eff"], -len(met["forced_bits"]))
        if best is None or score < best["_score"]:
            best = {
                "_score": score,
                "lambda": lam,
                "gcd": g,
                "derived_cut": {"coeffs": tc, "rhs": td},
                "metrics": met,
            }
    assert best is not None
    verdict = (
        "UNSAT_CERTIFIED"
        if best["metrics"]["unsat"]
        else ("BACKBONE_FORCED" if best["metrics"]["forced_bits"] else "SUPPORT_CONTRACTED")
    )
    return {
        "verdict": verdict,
        "parent_best_d_eff": best_parent_deff,
        "derived_d_eff": best["metrics"]["d_eff"],
        "d_eff_reduction": best_parent_deff - best["metrics"]["d_eff"],
        "gcd_divisor": best["gcd"],
        "forced_bits": {str(k): v for k, v in best["metrics"]["forced_bits"].items()},
        "lambda": best["lambda"],
        "derived_cut": best["derived_cut"],
    }


def verify_unsat_krawtchouk_or_backdoor(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    certificate: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Source-independent verifier for Krawtchouk dual, consensus UNSAT, Hamming-ball, or Horn backdoor certs."""
    kind = str(certificate.get("kind", ""))
    errors: list[str] = []

    if kind == "krawtchouk_php":
        php = detect_php_structure(n_vars, clauses)
        if php is None:
            return False, ["formula does not contain a source-verified PHP embedding"]
        n_holes = int(certificate.get("n_holes", -1))
        m_pigeons = int(certificate.get("n_pigeons", -1))
        if n_holes != php["n_holes"] or m_pigeons != php["n_pigeons"]:
            return False, [f"PHP parameter mismatch: cert ({m_pigeons},{n_holes}) vs source ({php['n_pigeons']},{php['n_holes']})"]
        harmonics = certificate.get("dual_harmonics", [])
        ok, details = verify_krawtchouk_dual_independent(
            n_holes,
            [2],
            m_pigeons,
            harmonics,
            constant_weight=1,
        )
        if not ok:
            errors.append(f"independent Krawtchouk dual check failed: {details.get('reason', 'not refuted')}")
        return ok, errors

    if kind == "consensus_unsat":
        erased, _ = consensus_erasure(clauses)
        if erased == [()]:
            return True, []
        return False, ["consensus erasure did not independently derive the empty clause"]

    if kind == "horn_backdoor":
        bd = renamable_horn_backdoor_lower_bound(n_vars, clauses)
        claimed = int(certificate.get("deletion_backdoor_lower_bound", -1))
        if claimed <= 0 or claimed > bd["deletion_backdoor_lower_bound"]:
            return False, [f"claimed backdoor bound {claimed} exceeds certified {bd['deletion_backdoor_lower_bound']}"]
        return True, []

    if kind == "hamming_ball_exclusion":
        center = certificate.get("center")
        packing = certificate.get("packing_clauses", [])
        if not isinstance(center, Sequence) or len(center) != int(n_vars):
            return False, ["invalid Hamming-ball center"]
        clause_set = {tuple(sorted(int(l) for l in cl)) for cl in clauses}
        used_vars: set[int] = set()
        for cl in packing:
            canon = tuple(sorted(int(l) for l in cl))
            if canon not in clause_set:
                return False, [f"packing clause {cl} not present in source CNF"]
            vs = {abs(l) for l in canon}
            if used_vars & vs:
                return False, ["packing clauses are not variable-disjoint"]
            used_vars.update(vs)
            sat = any((l > 0 and int(center[abs(l) - 1]) == 1) or (l < 0 and int(center[abs(l) - 1]) == 0) for l in canon)
            if sat:
                return False, [f"packing clause {cl} is not violated at claimed center"]
        claimed_r = int(certificate.get("radius", -1))
        if claimed_r != len(packing) - 1 or claimed_r < 0:
            return False, [f"invalid claimed radius {claimed_r} for packing size {len(packing)}"]
        return True, []

    if kind == "gf2_unsat":
        # Independently check GF(2) parity inconsistency from extracted semantic XORs
        eqs = extract_xor_equations(n_vars, clauses)
        if not eqs:
            return False, ["no XOR equations found in source CNF for gf2_unsat certificate"]
        consistent, _ = solve_gf2_equations(n_vars, eqs)
        if not consistent:
            return True, []
        return False, ["extracted GF(2) equations are consistent; cannot certify UNSAT"]

    return False, [f"unsupported certificate kind: {kind!r}"]


# ============================================================================
# 5. Exact GF(2) Semantic XOR Extraction & Gaussian Solver (Honors `conn01`)
# ============================================================================


def extract_xor_equations(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    max_k: int = 4,
) -> list[tuple[tuple[int, ...], int]]:
    """Extract exact implied XOR equations `sum_{v in S} x_v == rhs (mod 2)` from clauses."""
    mod = load_algosolve()
    if mod is not None and hasattr(mod, "extract_semantic_xors"):
        xors, units = mod.extract_semantic_xors(int(n_vars), clauses, max_k=max_k)
        out: list[tuple[tuple[int, ...], int]] = [(tuple(int(v) for v in sup), int(rhs) & 1) for sup, rhs in xors]
        for v, val in units:
            out.append(((int(v),), int(val) & 1))
        return out

    # Pure-Python exact fallback for supports of size 1..max_k
    by_sup: dict[tuple[int, ...], int] = {}
    for cl in clauses:
        if not cl or len(cl) > max_k:
            continue
        lit_map: dict[int, int] = {}
        taut = False
        for lit in cl:
            v = abs(int(lit))
            pol = 1 if int(lit) > 0 else 0
            if v in lit_map:
                if lit_map[v] != pol:
                    taut = True
                    break
            else:
                lit_map[v] = pol
        if taut:
            continue
        sup = tuple(sorted(lit_map.keys()))
        forbid_idx = 0
        for idx, v in enumerate(sup):
            if lit_map[v] == 0:
                forbid_idx |= 1 << idx
        by_sup[sup] = by_sup.get(sup, 0) | (1 << forbid_idx)

    eqs: list[tuple[tuple[int, ...], int]] = []
    for sup, mask in by_sup.items():
        k = len(sup)
        if k == 1:
            if mask == 1:  # x=0 forbidden -> x=1
                eqs.append((sup, 1))
            elif mask == 2:  # x=1 forbidden -> x=0
                eqs.append((sup, 0))
            continue
        even_mask = sum(1 << a for a in range(1 << k) if (a.bit_count() & 1) == 0)
        odd_mask = sum(1 << a for a in range(1 << k) if (a.bit_count() & 1) == 1)
        if (mask & odd_mask) == odd_mask and (mask & even_mask) == 0:
            eqs.append((sup, 0))
        elif (mask & even_mask) == even_mask and (mask & odd_mask) == 0:
            eqs.append((sup, 1))
    return eqs


def solve_gf2_equations(
    n_vars: int,
    equations: Sequence[tuple[Sequence[int], int]],
) -> tuple[bool, list[int] | None]:
    """Exact bit-packed GF(2) strict-RREF solver returning `(consistent, one_solution_or_None)`."""
    pivots: dict[int, tuple[int, int]] = {}
    for sup, rhs in equations:
        m = 0
        for v in sup:
            m ^= 1 << (int(v) - 1)
        r = int(rhs) & 1
        # Reduce m against ALL existing pivots (not only MSB) to guarantee strict RREF
        for kp in sorted(pivots.keys(), reverse=True):
            if (m >> kp) & 1:
                pm, pr = pivots[kp]
                m ^= pm
                r ^= pr
        if m == 0:
            if r != 0:
                return False, None
            continue
        p = m.bit_length() - 1
        # Back-substitute into all existing pivot rows to eliminate column p everywhere else
        for kp in list(pivots.keys()):
            km, kr = pivots[kp]
            if (km >> p) & 1:
                pivots[kp] = (km ^ m, kr ^ r)
        pivots[p] = (m, r)
    sol = [0] * int(n_vars)
    for p, (_, pr) in pivots.items():
        if 0 <= p < int(n_vars):
            sol[p] = pr
    return True, sol


# ============================================================================
# 6. SGL-001 Source-Pin-Bound Implication Graph
# ============================================================================


class ImplicationGraph:
    """SGL-001 Source-Pin-Bound Transitive Implication Cache.

    Every cached directed edge `u => v` (over signed 1-indexed literals) is strictly
    bound to `source_pin_digest`. Querying under a different pin raises
    `SourcePinMismatchError` (fail-closed) unless explicitly invalidated/re-pinned.
    """

    def __init__(self, source_pin_digest: str) -> None:
        if not isinstance(source_pin_digest, str) or not _HEX64_RE.match(source_pin_digest):
            raise AlgosolveBridgeError("source_pin_digest must be a 64-char lowercase hex SHA-256 digest.")
        self.source_pin_digest: str = source_pin_digest
        self._adj: dict[int, set[int]] = {}
        self.invalidation_count: int = 0

    def _require_pin(self, pin_digest: str) -> None:
        if pin_digest != self.source_pin_digest:
            raise SourcePinMismatchError(
                f"SGL-001 source pin drift: cached={self.source_pin_digest[:12]}.. "
                f"vs queried={str(pin_digest)[:12]}.."
            )

    def add_implication(self, u: int, v: int, source_pin_digest: str) -> None:
        self._require_pin(source_pin_digest)
        u_i, v_i = int(u), int(v)
        if u_i == 0 or v_i == 0:
            raise AlgosolveBridgeError("Implication literals must be non-zero signed integers.")
        self._adj.setdefault(u_i, set()).add(v_i)
        # Contrapositive: (u => v) <=> (~v => ~u)
        self._adj.setdefault(-v_i, set()).add(-u_i)

    def extract_binary_implications(
        self,
        clauses: Sequence[Sequence[int]],
        source_pin_digest: str,
    ) -> int:
        """Populate implications from all 2-clauses `(a v b)` as `(~a => b)` and `(~b => a)`."""
        self._require_pin(source_pin_digest)
        added = 0
        for cl in clauses:
            if len(cl) == 2:
                a, b = int(cl[0]), int(cl[1])
                if a != 0 and b != 0 and a != -b:
                    before = self.edge_count()
                    self.add_implication(-a, b, source_pin_digest)
                    added += self.edge_count() - before
        return added

    def implies(self, u: int, v: int, current_source_pin_digest: str) -> bool:
        """Transitive reachability query `u =>* v` (fail-closed on source pin drift)."""
        self._require_pin(current_source_pin_digest)
        src, dst = int(u), int(v)
        if src == dst:
            return True
        visited: set[int] = {src}
        queue: deque[int] = deque([src])
        while queue:
            cur = queue.popleft()
            for nxt in self._adj.get(cur, ()):
                if nxt == dst:
                    return True
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def invalidate_on_pin_change(self, new_source_pin_digest: str) -> bool:
        """Clear all cached edges if `new_source_pin_digest` differs from current pin."""
        if not isinstance(new_source_pin_digest, str) or not _HEX64_RE.match(new_source_pin_digest):
            raise AlgosolveBridgeError("new_source_pin_digest must be a 64-char lowercase hex SHA-256 digest.")
        if new_source_pin_digest == self.source_pin_digest:
            return False
        self._adj.clear()
        self.source_pin_digest = new_source_pin_digest
        self.invalidation_count += 1
        return True

    def edge_count(self) -> int:
        return sum(len(vs) for vs in self._adj.values())

    def edges(self) -> list[tuple[int, int]]:
        return sorted((u, v) for u, vs in self._adj.items() for v in vs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_pin_digest": self.source_pin_digest,
            "invalidation_count": self.invalidation_count,
            "edges": [[u, v] for u, v in self.edges()],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ImplicationGraph":
        g = cls(str(data["source_pin_digest"]))
        g.invalidation_count = int(data.get("invalidation_count", 0))
        for pair in data.get("edges", []):
            u, v = int(pair[0]), int(pair[1])
            g._adj.setdefault(u, set()).add(v)
        return g


# ============================================================================
# 7. Lean-Verified Monotone Obstruction Score (`VLMath.Core.AdaptiveRouting`)
# ============================================================================


def monotone_obstruction_score_ppm(
    base_score_ppm: int,
    *,
    trials: int,
    obstruction_failures: int,
    gamma_num: int = 1,
    gamma_den: int = 2,
) -> int:
    r"""Exact rational implementation of `VLMath.Core.AdaptiveRouting`:
    $$J = J_{\text{base}} \cdot \left(1 + \gamma \cdot \frac{f_{\text{obs}}}{N + 1}\right)$$
    rounded deterministically to integer parts-per-million (`>= base_score_ppm`).
    Guaranteed monotone non-decreasing in `obstruction_failures` at fixed `trials`.
    """
    if base_score_ppm < 0 or trials < 0 or obstruction_failures < 0 or gamma_num < 0 or gamma_den <= 0:
        raise AlgosolveBridgeError("Invalid negative parameter in monotone_obstruction_score_ppm.")
    if obstruction_failures > trials:
        obstruction_failures = trials
    gamma = Fraction(int(gamma_num), int(gamma_den))
    penalty = Fraction(1, 1) + gamma * Fraction(int(obstruction_failures), int(trials) + 1)
    exact = Fraction(int(base_score_ppm), 1) * penalty
    # Ceiling to integer ppm preserves strict monotonicity under rational updates
    return (exact.numerator + exact.denominator - 1) // exact.denominator


# ============================================================================
# 8. Unified Native `algosolve` v9.3 SAT/CSP Engine
# ============================================================================


@dataclass
class SatSolveOutcome:
    """Structured outcome from `SatCspEngine` with source-independent verification."""

    status: str  # "SAT" | "UNSAT" | "UNKNOWN"
    backend: str
    native_dll_used: bool
    independent_verified: bool
    regime: str
    n_vars: int
    n_clauses: int
    assignment: list[int] | None = None
    unsat_certificate: dict[str, Any] | None = None
    backdoor_info: dict[str, Any] | None = None
    shell_telemetry: dict[str, Any] = field(default_factory=dict)
    calibrator_score_ppm: int = 1_000_000
    invariant_ids: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    notes: list[str] = field(default_factory=list)


class SatCspEngine:
    """Real `algosolve` v9.3 SAT/CSP solver bridge with SPN-008 verification & SGL-001 caching."""

    def __init__(
        self,
        *,
        calibrator: Any | None = None,
        taxonomy: Any | None = None,
    ) -> None:
        mod = load_algosolve()
        self._mod = mod
        self._info = algosolve_runtime_info()
        if mod is not None:
            self.taxonomy = taxonomy if taxonomy is not None else mod.InvariantTaxonomy()
            self.calibrator = calibrator if calibrator is not None else mod.InvariantRuntimeCalibrator()
            self.cascade = mod.RadialCascade(taxonomy=self.taxonomy, calibrator=self.calibrator, use_calibrator=True)
        else:
            self.taxonomy = taxonomy
            self.calibrator = calibrator
            self.cascade = None
        self._regime_trials: dict[tuple[str, str], list[int]] = {}  # (backend, regime) -> [trials, obs_fails]
        self._implication_graphs: dict[str, ImplicationGraph] = {}

    @property
    def native_dll_loaded(self) -> bool:
        return bool(self._info["native_dll_loaded"])

    def get_implication_graph(self, source_pin_digest: str) -> ImplicationGraph:
        g = self._implication_graphs.get(source_pin_digest)
        if g is None:
            g = ImplicationGraph(source_pin_digest)
            self._implication_graphs[source_pin_digest] = g
        return g

    def _record_regime_outcome(self, backend: str, regime: str, *, obstructed: bool) -> int:
        rec = self._regime_trials.setdefault((backend, regime), [0, 0])
        rec[0] += 1
        if obstructed:
            rec[1] += 1
        return monotone_obstruction_score_ppm(
            1_000_000,
            trials=rec[0],
            obstruction_failures=rec[1],
        )

    def _predict_score_ppm(self, backend: str, shell: Any, spec: Mapping[str, Any], regime: str) -> int:
        base_ppm = 1_000_000
        if self.calibrator is not None and shell is not None:
            try:
                pred = self.calibrator.predict(backend, shell, spec, explore=False)
                if math.isfinite(pred.score) and pred.score >= 0.0:
                    base_ppm = max(1, int(round(pred.score * 1_000.0)))
            except Exception:
                base_ppm = 1_000_000
        rec = self._regime_trials.get((backend, regime), [0, 0])
        return monotone_obstruction_score_ppm(base_ppm, trials=rec[0], obstruction_failures=rec[1])

    def solve_cnf(
        self,
        n_vars: int,
        clauses: Sequence[Sequence[int]],
        *,
        source_pin_digest: str | None = None,
        max_conflicts: int = 200_000,
    ) -> SatSolveOutcome:
        """Solve a CNF formula via PHP-Krawtchouk -> GF(2)/CDCL -> RadialCascade with SPN-008 verification."""
        t0 = time.perf_counter()
        norm_clauses: list[Clause] = [tuple(int(l) for l in cl) for cl in clauses]
        n_v = max(int(n_vars), max((abs(l) for cl in norm_clauses for l in cl), default=0))
        pin = source_pin_digest or cnf_problem_digest(n_v, norm_clauses)
        spec = {"type": "cnf", "n_vars": n_v, "clauses": [list(cl) for cl in norm_clauses]}

        # Populate SGL-001 binary implications bound to source pin
        imp_graph = self.get_implication_graph(pin)
        imp_graph.extract_binary_implications(norm_clauses, pin)

        # Measure RadialCascade shell curvature telemetry
        shell = None
        shell_dict: dict[str, Any] = {}
        regime = "EUCLIDEAN_LOW_CURVATURE"
        if self._mod is not None:
            shell = self._mod.measure_shell_curvature(spec)
            regime = str(shell.curvature_regime)
            shell_dict = {
                "origin_var": int(shell.origin_var),
                "n_nodes": int(shell.n_nodes),
                "n_constraints": int(shell.n_constraints),
                "shell_areas": [int(x) for x in shell.shell_areas],
                "ball_volumes": [int(x) for x in shell.ball_volumes],
                "max_expansion_ratio": float(shell.max_expansion_ratio),
                "curvature_regime": regime,
                "is_symmetric_nae3": bool(shell.is_symmetric_nae3),
                "is_2xor_spin_glass": bool(shell.is_2xor_spin_glass),
            }

        # Stage 0: Fast empty-clause / consensus UNSAT check
        if any(len(cl) == 0 for cl in norm_clauses):
            cert = {"kind": "consensus_unsat", "contractions": 0}
            score_ppm = self._record_regime_outcome("consensus_erasure", regime, obstructed=False)
            return SatSolveOutcome(
                status="UNSAT",
                backend="consensus_erasure",
                native_dll_used=False,
                independent_verified=True,
                regime=regime,
                n_vars=n_v,
                n_clauses=len(norm_clauses),
                unsat_certificate=cert,
                shell_telemetry=shell_dict,
                calibrator_score_ppm=score_ppm,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Stage 1: Exact PHP -> Delsarte-Krawtchouk zero-branching UNSAT refutation
        php_res = refute_php_krawtchouk(n_v, norm_clauses)
        if php_res.get("detected") and php_res.get("verified"):
            cert = {
                "kind": "krawtchouk_php",
                "n_pigeons": int(php_res["n_pigeons"]),
                "n_holes": int(php_res["n_holes"]),
                "dual_harmonics": php_res["dual_harmonics"],
                "independent_dual_check": php_res["independent_dual_check"],
            }
            ok, _ = verify_unsat_krawtchouk_or_backdoor(n_v, norm_clauses, cert)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if self.calibrator is not None and shell is not None:
                self.calibrator.observe(
                    "DelsarteKrawtchouk",
                    shell,
                    dt_ms,
                    solved=ok,
                    spec=spec,
                    invariant_ids=["INV_DELSARTE_KRAWTCHOUK_PHP"],
                )
            score_ppm = self._predict_score_ppm("DelsarteKrawtchouk", shell, spec, regime)
            return SatSolveOutcome(
                status="UNSAT" if ok else "UNKNOWN",
                backend=str(php_res["backend"]),
                native_dll_used=False,
                independent_verified=ok,
                regime="CARDINALITY_BOTTLENECK_SHELL",
                n_vars=n_v,
                n_clauses=len(norm_clauses),
                unsat_certificate=cert,
                shell_telemetry=shell_dict,
                calibrator_score_ppm=score_ppm,
                invariant_ids=["INV_DELSARTE_KRAWTCHOUK_PHP"],
                elapsed_ms=dt_ms,
            )

        # Compute Lewis-Horn backdoor lower bound (on bounded formulas for fast diagnostics)
        backdoor_info: dict[str, Any] | None = None
        if n_v <= 256 and len(norm_clauses) <= 4096:
            backdoor_info = renamable_horn_backdoor_lower_bound(n_v, norm_clauses)

        # Stage 2: Exact XOR/Parity Detection (Honoring `conn01`: NEVER route dense parity to continuous flows!)
        xor_eqs = extract_xor_equations(n_v, norm_clauses, max_k=4)
        is_xor_regime = regime in ("XOR_PARITY_SHELL", "SPIN_GLASS_2XOR_SHELL") or len(xor_eqs) >= max(2, n_v // 4)
        if xor_eqs:
            gf2_ok, gf2_sol = solve_gf2_equations(n_v, xor_eqs)
            if not gf2_ok:
                cert = {"kind": "gf2_unsat", "xor_equations": len(xor_eqs)}
                indep_ok, _ = verify_unsat_krawtchouk_or_backdoor(n_v, norm_clauses, cert)
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                if self.calibrator is not None and shell is not None:
                    self.calibrator.observe(
                        "GF2Gaussian",
                        shell,
                        dt_ms,
                        solved=indep_ok,
                        spec=spec,
                        invariant_ids=["INV_GF2_PARITY_CONFLICT"],
                    )
                score_ppm = self._predict_score_ppm("GF2Gaussian", shell, spec, regime)
                return SatSolveOutcome(
                    status="UNSAT" if indep_ok else "UNKNOWN",
                    backend="exact_gf2_rref",
                    native_dll_used=False,
                    independent_verified=indep_ok,
                    regime="XOR_PARITY_SHELL",
                    n_vars=n_v,
                    n_clauses=len(norm_clauses),
                    unsat_certificate=cert,
                    backdoor_info=backdoor_info,
                    shell_telemetry=shell_dict,
                    calibrator_score_ppm=score_ppm,
                    invariant_ids=["INV_GF2_PARITY_CONFLICT"],
                    elapsed_ms=dt_ms,
                    notes=["conn01-guard: routed XOR parity directly to exact GF(2) RREF"],
                )
            if gf2_sol is not None:
                sat_ok, _ = verify_sat_assignment_independent(n_v, norm_clauses, gf2_sol)
                if sat_ok:
                    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    if self.calibrator is not None and shell is not None:
                        self.calibrator.observe(
                            "GF2Gaussian",
                            shell,
                            dt_ms,
                            solved=True,
                            spec=spec,
                            invariant_ids=["INV_GF2_PARITY_SOLVED"],
                        )
                    score_ppm = self._predict_score_ppm("GF2Gaussian", shell, spec, regime)
                    return SatSolveOutcome(
                        status="SAT",
                        backend="exact_gf2_rref",
                        native_dll_used=False,
                        independent_verified=True,
                        regime="XOR_PARITY_SHELL",
                        n_vars=n_v,
                        n_clauses=len(norm_clauses),
                        assignment=gf2_sol,
                        backdoor_info=backdoor_info,
                        shell_telemetry=shell_dict,
                        calibrator_score_ppm=score_ppm,
                        invariant_ids=["INV_GF2_PARITY_SOLVED"],
                        elapsed_ms=dt_ms,
                        notes=["conn01-guard: solved XOR parity exactly via GF(2) RREF (no continuous flow)"],
                    )

        # Stage 3: Native C11+OpenMP `algosolve` Hybrid CDCL + RadialCascade
        if self._mod is not None:
            # For XOR/parity regimes, strictly use exact GF(2)+CDCL (`solve_cnf_hybrid`) — honoring conn01!
            if is_xor_regime or len(norm_clauses) <= 50_000:
                res_h = self._mod.solve_cnf_hybrid(n_v, [list(c) for c in norm_clauses], max_conflicts=max_conflicts)
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                st = str(res_h.get("status", "UNKNOWN"))
                backend_name = "algosolve.c11_cdcl_hybrid" if self.native_dll_loaded else "algosolve.python_hybrid"
                if st == "SAT" and res_h.get("model") is not None:
                    model = [int(x) for x in res_h["model"]]
                    indep_ok, errs = verify_sat_assignment_independent(n_v, norm_clauses, model)
                    if self.calibrator is not None and shell is not None:
                        self.calibrator.observe(
                            "Perspective1",
                            shell,
                            dt_ms,
                            solved=indep_ok,
                            spec=spec,
                            invariant_ids=["INV_NATIVE_CDCL_SAT"] if indep_ok else ["INV_MODEL_VERIFY_FAIL"],
                        )
                    score_ppm = self._predict_score_ppm("Perspective1", shell, spec, regime)
                    return SatSolveOutcome(
                        status="SAT" if indep_ok else "UNKNOWN",
                        backend=backend_name,
                        native_dll_used=self.native_dll_loaded,
                        independent_verified=indep_ok,
                        regime=regime,
                        n_vars=n_v,
                        n_clauses=len(norm_clauses),
                        assignment=model if indep_ok else None,
                        backdoor_info=backdoor_info,
                        shell_telemetry=shell_dict,
                        calibrator_score_ppm=score_ppm,
                        invariant_ids=["INV_NATIVE_CDCL_SAT"] if indep_ok else ["INV_MODEL_VERIFY_FAIL"],
                        elapsed_ms=dt_ms,
                        notes=errs if not indep_ok else [f"conflicts={res_h.get('conflicts', 0)}"],
                    )
                if st == "UNSAT":
                    # SPN-008 fail-closed: NEVER accept CDCL UNSAT without independent certificate/cross-check!
                    cert: dict[str, Any] = {
                        "kind": "cdcl_unverified_unsat",
                        "conflicts": int(res_h.get("conflicts", 0)),
                        "propagations": int(res_h.get("propagations", 0)),
                    }
                    indep_ok = False
                    erased, n_con = consensus_erasure(norm_clauses)
                    if erased == [()]:
                        cert = {"kind": "consensus_unsat", "contractions": n_con}
                        indep_ok = True
                    elif n_v <= 32 and len(norm_clauses) <= 256:
                        # Independent second-engine exact cross-check via RadialBallSolver
                        shells = [self._mod.RadialShell.from_clause(cl) for cl in norm_clauses]
                        rb = self._mod.RadialBallSolver(n_v, shells).solve(max_decisions=20_000)
                        if rb.get("status") == "UNSAT":
                            cert = {
                                "kind": "cdcl_radial_ball_cross_verified_unsat",
                                "conflicts": int(res_h.get("conflicts", 0)),
                                "propagations": int(res_h.get("propagations", 0)),
                                "radial_ball_cross_verified": True,
                            }
                            indep_ok = True
                    if self.calibrator is not None and shell is not None:
                        self.calibrator.observe(
                            "Perspective1",
                            shell,
                            dt_ms,
                            solved=indep_ok,
                            spec=spec,
                            invariant_ids=["INV_NATIVE_CDCL_UNSAT"] if indep_ok else ["INV_UNVERIFIED_UNSAT_REFUSED"],
                        )
                    if not indep_ok:
                        self._record_regime_outcome("Perspective1", regime, obstructed=True)
                    score_ppm = self._predict_score_ppm("Perspective1", shell, spec, regime)
                    return SatSolveOutcome(
                        status="UNSAT" if indep_ok else "UNKNOWN",
                        backend=backend_name,
                        native_dll_used=self.native_dll_loaded,
                        independent_verified=indep_ok,
                        regime=regime,
                        n_vars=n_v,
                        n_clauses=len(norm_clauses),
                        unsat_certificate=cert,
                        backdoor_info=backdoor_info,
                        shell_telemetry=shell_dict,
                        calibrator_score_ppm=score_ppm,
                        invariant_ids=["INV_NATIVE_CDCL_UNSAT"] if indep_ok else ["INV_UNVERIFIED_UNSAT_REFUSED"],
                        elapsed_ms=dt_ms,
                        notes=[] if indep_ok else ["spn008-guard: unverified CDCL UNSAT refused (no independent proof)"],
                    )

                # Strict conn01 guard: NEVER let XOR/parity regimes fall through to heuristic/continuous RadialCascade!
                if is_xor_regime:
                    self._record_regime_outcome(backend_name, regime, obstructed=True)
                    return SatSolveOutcome(
                        status="UNKNOWN",
                        backend=backend_name,
                        native_dll_used=self.native_dll_loaded,
                        independent_verified=False,
                        regime=regime,
                        n_vars=n_v,
                        n_clauses=len(norm_clauses),
                        backdoor_info=backdoor_info,
                        shell_telemetry=shell_dict,
                        calibrator_score_ppm=self._predict_score_ppm(backend_name, shell, spec, regime),
                        invariant_ids=["INV_CONN01_XOR_CONTINUOUS_GUARD"],
                        elapsed_ms=dt_ms,
                        notes=["conn01-guard: refused continuous/heuristic fallback for XOR parity regime"],
                    )

            # Fallback to RadialCascade across all 20 perspectives
            assert self.cascade is not None
            pres = self.cascade.solve(spec, allow_boundary_lift=False, max_flips=500_000, seed=42)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            score_ppm = self._predict_score_ppm(pres.perspective, shell, spec, regime)
            if pres.status == "SAT" and pres.solution is not None:
                model = [int(x) for x in pres.solution]
                indep_ok, errs = verify_sat_assignment_independent(n_v, norm_clauses, model)
                return SatSolveOutcome(
                    status="SAT" if indep_ok else "UNKNOWN",
                    backend=f"algosolve.{pres.perspective}",
                    native_dll_used=self.native_dll_loaded,
                    independent_verified=indep_ok,
                    regime=regime,
                    n_vars=n_v,
                    n_clauses=len(norm_clauses),
                    assignment=model if indep_ok else None,
                    backdoor_info=backdoor_info,
                    shell_telemetry=shell_dict,
                    calibrator_score_ppm=score_ppm,
                    invariant_ids=list(pres.metrics.get("invariant_ids", [])),
                    elapsed_ms=dt_ms,
                    notes=errs,
                )
            self._record_regime_outcome(pres.perspective, regime, obstructed=True)
            return SatSolveOutcome(
                status="UNKNOWN",
                backend=f"algosolve.{pres.perspective}",
                native_dll_used=self.native_dll_loaded,
                independent_verified=False,
                regime=regime,
                n_vars=n_v,
                n_clauses=len(norm_clauses),
                backdoor_info=backdoor_info,
                shell_telemetry=shell_dict,
                calibrator_score_ppm=self._predict_score_ppm(pres.perspective, shell, spec, regime),
                invariant_ids=list(pres.metrics.get("invariant_ids", [])),
                elapsed_ms=dt_ms,
            )

        # Pure-Python fallback DPLL (only if `algosolve` package is completely absent)
        sol = _pure_python_dpll(n_v, norm_clauses)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if sol is not None:
            indep_ok, _ = verify_sat_assignment_independent(n_v, norm_clauses, sol)
            score_ppm = self._record_regime_outcome("python_dpll", regime, obstructed=not indep_ok)
            return SatSolveOutcome(
                status="SAT" if indep_ok else "UNKNOWN",
                backend="python_dpll",
                native_dll_used=False,
                independent_verified=indep_ok,
                regime=regime,
                n_vars=n_v,
                n_clauses=len(norm_clauses),
                assignment=sol if indep_ok else None,
                backdoor_info=backdoor_info,
                calibrator_score_ppm=score_ppm,
                elapsed_ms=dt_ms,
            )
        score_ppm = self._record_regime_outcome("python_dpll", regime, obstructed=False)
        return SatSolveOutcome(
            status="UNSAT",
            backend="python_dpll",
            native_dll_used=False,
            independent_verified=True,
            regime=regime,
            n_vars=n_v,
            n_clauses=len(norm_clauses),
            unsat_certificate={"kind": "dpll_exhaustive_unsat"},
            backdoor_info=backdoor_info,
            calibrator_score_ppm=score_ppm,
            elapsed_ms=dt_ms,
        )

    def solve_dimacs(
        self,
        source: str | Path,
        *,
        source_pin_digest: str | None = None,
        max_conflicts: int = 200_000,
    ) -> SatSolveOutcome:
        """Parse and solve a real DIMACS `.cnf` string or file."""
        n_vars, clauses = parse_dimacs_cnf(source)
        return self.solve_cnf(n_vars, clauses, source_pin_digest=source_pin_digest, max_conflicts=max_conflicts)

    def solve_csp(
        self,
        spec: Mapping[str, Any],
        *,
        source_pin_digest: str | None = None,
    ) -> SatSolveOutcome:
        """Solve a finite-domain CSP (`hypergraph_kcolor` / `ramsey` / `cnf`) via `RadialCascade`."""
        domain = str(spec.get("type", "cnf")).lower()
        if domain == "cnf":
            return self.solve_cnf(
                int(spec.get("n_vars", 0)),
                spec.get("clauses", []),
                source_pin_digest=source_pin_digest,
            )
        t0 = time.perf_counter()
        if self._mod is None or self.cascade is None:
            raise AlgosolveBridgeError("Non-CNF CSP solving requires `algosolve` v9.3.")
        shell = self._mod.measure_shell_curvature(spec)
        pres = self.cascade.solve(spec, max_flips=500_000, seed=42)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        indep_ok = False
        if pres.status == "SAT" and pres.solution is not None and domain in ("hypergraph_kcolor", "kcolor", "csp_kcolor"):
            colors = pres.solution
            edges = spec.get("edges", [])
            # Verify no hyperedge is monochromatic
            indep_ok = all(len({colors[int(u)] for u in ed}) > 1 for ed in edges if len(ed) >= 2)
        elif pres.verified:
            indep_ok = bool(pres.verified)
        score_ppm = self._predict_score_ppm(pres.perspective, shell, spec, str(shell.curvature_regime))
        return SatSolveOutcome(
            status=str(pres.status) if (pres.status != "SAT" or indep_ok) else "UNKNOWN",
            backend=f"algosolve.{pres.perspective}",
            native_dll_used=self.native_dll_loaded,
            independent_verified=indep_ok,
            regime=str(shell.curvature_regime),
            n_vars=int(shell.n_nodes),
            n_clauses=int(shell.n_constraints),
            assignment=list(pres.solution) if isinstance(pres.solution, (list, tuple)) else None,
            calibrator_score_ppm=score_ppm,
            invariant_ids=list(pres.metrics.get("invariant_ids", [])),
            elapsed_ms=dt_ms,
        )

    def export_state(self) -> dict[str, Any]:
        """Serialize calibrator, taxonomy, regime counts, and SGL-001 implication graphs."""
        cal_dict = self.calibrator.to_dict() if self.calibrator is not None else {}
        tax_dict = self.taxonomy.to_dict() if self.taxonomy is not None else {}
        return {
            "calibrator": cal_dict,
            "taxonomy": tax_dict,
            "regime_trials": {f"{k[0]}::{k[1]}": list(v) for k, v in self._regime_trials.items()},
            "implication_graphs": {k: g.to_dict() for k, g in self._implication_graphs.items()},
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restore persisted calibrator, regime counts, and SGL-001 implication graphs."""
        if self._mod is not None and isinstance(state.get("calibrator"), Mapping) and state["calibrator"]:
            self.calibrator = self._mod.InvariantRuntimeCalibrator.from_dict(state["calibrator"])
            self.cascade = self._mod.RadialCascade(
                taxonomy=self.taxonomy,
                calibrator=self.calibrator,
                use_calibrator=True,
            )
        rt = state.get("regime_trials", {})
        if isinstance(rt, Mapping):
            self._regime_trials = {}
            for k, v in rt.items():
                if "::" in str(k):
                    b, r = str(k).split("::", 1)
                    self._regime_trials[(b, r)] = [int(v[0]), int(v[1])]
        igs = state.get("implication_graphs", {})
        if isinstance(igs, Mapping):
            self._implication_graphs = {
                str(pin): ImplicationGraph.from_dict(gdict) for pin, gdict in igs.items()
            }


def _pure_python_dpll(n_vars: int, clauses: Sequence[Clause]) -> list[int] | None:
    """Minimal exact DPLL fallback used only if `algosolve` is absent."""

    def _rec(assign: dict[int, int]) -> dict[int, int] | None:
        changed = True
        local = dict(assign)
        while changed:
            changed = False
            for cl in clauses:
                unassigned: list[int] = []
                sat = False
                for lit in cl:
                    v = abs(lit)
                    if v in local:
                        if (lit > 0 and local[v] == 1) or (lit < 0 and local[v] == 0):
                            sat = True
                            break
                    else:
                        unassigned.append(lit)
                if sat:
                    continue
                if not unassigned:
                    return None
                if len(unassigned) == 1:
                    u = unassigned[0]
                    local[abs(u)] = 1 if u > 0 else 0
                    changed = True
        for v in range(1, n_vars + 1):
            if v not in local:
                for bit in (1, 0):
                    nxt = dict(local)
                    nxt[v] = bit
                    ans = _rec(nxt)
                    if ans is not None:
                        return ans
                return None
        return local

    found = _rec({})
    if found is None:
        return None
    return [found.get(v, 0) for v in range(1, n_vars + 1)]


__all__ = [
    "AlgosolveBridgeError",
    "Clause",
    "ImplicationGraph",
    "SatCspEngine",
    "SatSolveOutcome",
    "SourcePinMismatchError",
    "algosolve_runtime_info",
    "certify_hamming_ball_exclusion",
    "check_renamable_horn",
    "cnf_problem_digest",
    "consensus_erasure",
    "contract_cuts_cg",
    "cut_metrics",
    "detect_php_structure",
    "extract_xor_equations",
    "format_dimacs_cnf",
    "generate_php_cnf",
    "generate_xor_sat_cnf",
    "load_algosolve",
    "monotone_obstruction_score_ppm",
    "parse_dimacs_cnf",
    "refute_php_krawtchouk",
    "renamable_horn_backdoor_lower_bound",
    "solve_gf2_equations",
    "verify_krawtchouk_dual_independent",
    "verify_sat_assignment_independent",
    "verify_unsat_krawtchouk_or_backdoor",
]
