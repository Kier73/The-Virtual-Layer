r"""Stage 17 Pillar 3 — Live `Structural-Vision-main` (`bbf236e8`) Bridge into `The Virtual Layer`
(`adapters/ecosystem_bridge/structural_vision_bridge.py`).

Dynamically discovers the freshly synced `Structural-Vision-main` repository (`bbf236e8`,
zero mocks / zero vendoring) and exposes its 3 newest exact finite-field breakthroughs
directly inside `The Virtual Layer`:

1. **Exact Affine Dual Obstruction Witnesses (`affine_observer.py` + `affine_obstruction.py`):**
   Computes the smallest pullback-closed row space $B$ over $\mathbb{F}_p$ ($B A_a = M_a B$,
   $c_a = B b_a$, $H = D B$) and produces exact normalized dual witnesses $v \in \mathbb{F}_p^n$
   for every requested target row $r \notin \operatorname{Row}(B)$:
   $$B v = 0 \;\land\; r^\top v = 1 \pmod p$$
   inducing the necessary sensor acquisition condition $\exists c_{\text{new}}:\, c_{\text{new}}^\top v \neq 0$.

2. **Direct-Sum Weighted-Matroid Linear Acquisition (`linear_acquisition_engine.py`):**
   Partitions candidate response rows by action into a direct sum of represented linear matroids
   $M = \bigoplus_a M_a$ over $\mathbb{F}_p^{d_a}$, running exact cost-ordered greedy rank growth
   against the right kernel ($K_a r \neq 0$) to find a minimum-cost independent basis in polynomial
   time — completely eliminating $2^n$ subset search!

3. **Iterative Polynomial Hypothesis Frontier (`polynomial_hypothesis_frontier.py`):**
   Traverses nested reduced-polynomial degree classes $D_0 \to \dots \to D_{\text{term}} \le d(p-1)$
   bound to a `DataGround` source receipt, certifying:
   $$\text{status} = \begin{cases} \texttt{EXACT} & D_{\text{term}} = d(p-1) \land \text{unique}(D_{\text{term}}) \\ \texttt{INDETERMINATE} & \text{otherwise (added nullity or step cap).} \end{cases}$$
   Maps cleanly to `vl.triad.EpistemicStatus` so `INDETERMINATE` frontiers are NEVER promoted
   to `CERTIFIED_GROUND`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from vl.canonical import domain_digest, validate_canonical_metadata_v1
from vl.triad import EpistemicStatus as VLEpistemicStatus

_SV_SRC_ROOT: Path | None = None
_SV_REPO_ROOT: Path | None = None
_SV_MODULES: dict[str, Any] | None = None


class StructuralVisionBridgeError(ValueError):
    """Fail-closed discovery, parameter, or verification error in `structural_vision_bridge`."""


# ============================================================================
# 1. Dynamic Discovery & Live Import of `Structural-Vision-main` (`bbf236e8`)
# ============================================================================


def discover_structural_vision_repo(explicit_root: str | Path | None = None) -> tuple[Path, Path]:
    """Dynamically locate `(repo_root, src_root)` for sibling `Structural-Vision-main`."""
    candidates: list[Path] = []
    if explicit_root is not None:
        candidates.append(Path(explicit_root))
    env_root = os.environ.get("STRUCTURAL_VISION_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    here = Path(__file__).resolve()
    for idx in (3, 2, 4):
        if len(here.parents) > idx:
            candidates.append(here.parents[idx] / "Structural-Vision-main")
            candidates.append(here.parents[idx] / "Structural-Vision")

    for cand in candidates:
        resolved = cand.resolve()
        src = resolved / "src"
        pkg = src / "structural_vision"
        if (
            (pkg / "__init__.py").is_file()
            and (pkg / "affine_obstruction.py").is_file()
            and (pkg / "linear_acquisition_engine.py").is_file()
            and (pkg / "polynomial_hypothesis_frontier.py").is_file()
        ):
            return resolved, src
    raise ImportError(
        "Unable to discover synced Structural-Vision-main (bbf236e8) with affine_obstruction.py, "
        "linear_acquisition_engine.py, and polynomial_hypothesis_frontier.py."
    )


def load_structural_vision_modules(explicit_root: str | Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Import live `structural_vision` breakthrough modules directly from the synced repo."""
    global _SV_REPO_ROOT, _SV_SRC_ROOT, _SV_MODULES
    if explicit_root is None and _SV_MODULES is not None and _SV_REPO_ROOT is not None:
        return _SV_REPO_ROOT, _SV_MODULES

    repo_root, src_root = discover_structural_vision_repo(explicit_root)
    src_str = str(src_root)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    import importlib

    names = (
        "structural_vision",
        "structural_vision.affine_observer",
        "structural_vision.affine_obstruction",
        "structural_vision.linear_acquisition_engine",
        "structural_vision.polynomial_hypothesis_frontier",
        "structural_vision.polynomial_trace_ground",
        "structural_vision.data_ground",
        "structural_vision.contracts",
    )
    loaded: dict[str, Any] = {}
    for name in names:
        mod = importlib.import_module(name)
        mod_file = Path(getattr(mod, "__file__", "")).resolve()
        try:
            mod_file.relative_to(src_root)
        except ValueError as exc:
            raise StructuralVisionBridgeError(
                f"Imported module {name!r} ({mod_file}) does not reside inside synced {src_root}"
            ) from exc
        loaded[name.split(".")[-1]] = mod

    if explicit_root is None:
        _SV_REPO_ROOT = repo_root
        _SV_SRC_ROOT = src_root
        _SV_MODULES = loaded
    return repo_root, loaded


def structural_vision_runtime_info(explicit_root: str | Path | None = None) -> dict[str, Any]:
    """Return discovery info, git HEAD commit, and module availability for `Structural-Vision-main`."""
    repo_root, mods = load_structural_vision_modules(explicit_root)
    head_commit: str | None = None
    if (repo_root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            shell=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            head_commit = proc.stdout.strip()
    return {
        "available": True,
        "repo_root": str(repo_root),
        "head_commit": head_commit,
        "has_affine_obstruction": hasattr(mods["affine_obstruction"], "obstruct_affine_observations"),
        "has_linear_acquisition_engine": hasattr(mods["linear_acquisition_engine"], "LinearAcquisitionEngine"),
        "has_polynomial_hypothesis_frontier": hasattr(
            mods["polynomial_hypothesis_frontier"], "PolynomialHypothesisFrontierEngine"
        ),
    }


# ============================================================================
# 2. Breakthrough 1: Exact Affine Dual Obstruction Witnesses (B v = 0, r^T v = 1)
# ============================================================================


@dataclass(frozen=True)
class AffineObstructionAnalysis:
    """Result of constructing a minimal affine quotient and exact dual obstructions over GF(p)."""

    prime: int
    state_dimension: int
    observable_dimension: int
    quotient: Any
    obstructions: tuple[Any, ...]
    all_required_observable: bool
    verified: bool
    receipt: dict[str, Any]


def analyze_affine_obstructions(
    *,
    prime: int,
    observation_rows: Sequence[Sequence[int]],
    actions: Sequence[tuple[str, Sequence[Sequence[int]], Sequence[int]]],
    required_rows: Sequence[Sequence[int]],
    repo_root: str | Path | None = None,
) -> AffineObstructionAnalysis:
    r"""Build minimal affine quotient $B$ via `affine_observable_quotient` and compute exact dual
    obstructions $v \in \mathbb{F}_p^n$ satisfying $B v = 0 \land r^\top v = 1 \pmod p$.
    """
    _, mods = load_structural_vision_modules(repo_root)
    ao = mods["affine_observer"]
    aob = mods["affine_obstruction"]

    affine_actions = tuple(
        ao.AffineAction(name=name, matrix=matrix, bias=bias) for name, matrix, bias in actions
    )
    quotient = ao.affine_observable_quotient(observation_rows, affine_actions, prime=prime)
    obstructions = aob.obstruct_affine_observations(quotient, required_rows)

    # Independent verification of quotient AND every dual witness B*v == 0 and r*v == 1 (mod p).
    verified = bool(quotient.verify())
    for obs in obstructions:
        if not obs.verify(quotient):
            verified = False
            break
        v = obs.invisible_direction
        for b_row in quotient.basis:
            if sum(a * b for a, b in zip(b_row, v)) % prime != 0:
                verified = False
                break
        if sum(a * b for a, b in zip(obs.target_row, v)) % prime != 1:
            verified = False
            break

    if not verified:
        raise StructuralVisionBridgeError("Affine quotient or dual obstruction witness failed independent replay.")

    all_obs = len(obstructions) == 0
    body: dict[str, Any] = {
        "all_required_observable": all_obs,
        "observable_dimension": int(quotient.observable_dimension),
        "obstruction_count": len(obstructions),
        "prime": int(quotient.prime),
        "required_row_count": len(required_rows),
        "schema": "vl.sv-affine-obstruction.v1",
        "state_dimension": int(quotient.state_dimension),
        "verified": verified,
    }
    validate_canonical_metadata_v1(body)
    receipt = {**body, "receipt_digest": domain_digest("vl.sv-affine-obstruction.v1", body)}
    return AffineObstructionAnalysis(
        prime=int(quotient.prime),
        state_dimension=int(quotient.state_dimension),
        observable_dimension=int(quotient.observable_dimension),
        quotient=quotient,
        obstructions=obstructions,
        all_required_observable=all_obs,
        verified=verified,
        receipt=receipt,
    )


def verify_affine_obstruction_witness(
    quotient: Any,
    obstruction: Any,
    *,
    repo_root: str | Path | None = None,
) -> bool:
    """Fail-closed verifier for a single `AffineObservationObstruction` against an `AffineObservableQuotient`."""
    _, mods = load_structural_vision_modules(repo_root)
    ao = mods["affine_observer"]
    aob = mods["affine_obstruction"]
    if not isinstance(quotient, ao.AffineObservableQuotient):
        return False
    if not isinstance(obstruction, aob.AffineObservationObstruction):
        return False
    if not quotient.verify() or not obstruction.verify(quotient):
        return False
    p = quotient.prime
    v = obstruction.invisible_direction
    if not any(v):
        return False
    if any(sum(a * b for a, b in zip(row, v)) % p != 0 for row in quotient.basis):
        return False
    return (sum(a * b for a, b in zip(obstruction.target_row, v)) % p) == 1


# ============================================================================
# 3. Breakthrough 2: Direct-Sum Weighted-Matroid Linear Acquisition
# ============================================================================


@dataclass(frozen=True)
class MatroidAcquisitionResult:
    """Result of exact cost-ordered greedy acquisition on a direct sum of GF(p) vector matroids."""

    prime: int
    complete: bool
    selected_names: tuple[str, ...]
    redundant_names: tuple[str, ...]
    total_cost: Fraction
    work_units: int
    report: Any
    verified: bool
    receipt: dict[str, Any]


def plan_weighted_matroid_acquisition(
    *,
    prime: int,
    coefficient_dimensions: Mapping[str, int],
    candidates: Sequence[tuple[str, str, Sequence[int], int | Fraction | str]],
    max_candidates: int = 16_384,
    max_work_units: int = 50_000_000,
    repo_root: str | Path | None = None,
) -> MatroidAcquisitionResult:
    r"""Solve minimum-cost independent experiment selection via live `LinearAcquisitionEngine`
    (direct sum of represented vector matroids $M = \bigoplus_a M_a$, eliminating $2^n$ search).
    """
    _, mods = load_structural_vision_modules(repo_root)
    lae = mods["linear_acquisition_engine"]

    cand_objs = tuple(
        lae.LinearAcquisitionCandidate(
            name=name,
            action=action,
            response=tuple(response),
            cost=cost,
        )
        for name, action, response, cost in candidates
    )
    engine = lae.LinearAcquisitionEngine(
        prime=prime,
        coefficient_dimensions=dict(coefficient_dimensions),
        max_candidates=max_candidates,
        max_work_units=max_work_units,
    )
    report = engine.analyze(cand_objs)
    verified = bool(report.verify())
    if not verified:
        raise StructuralVisionBridgeError("LinearAcquisitionEngine report failed exact replay verification.")

    total_cost = Fraction(report.total_cost)
    selected = tuple(report.selected_names)
    redundant = tuple(item.candidate.name for item in report.redundant_candidates)

    body: dict[str, Any] = {
        "action_count": len(report.action_insights),
        "candidate_count": int(report.candidate_count),
        "complete": bool(report.complete),
        "prime": int(report.prime),
        "redundant_count": len(redundant),
        "schema": "vl.sv-matroid-acquisition.v1",
        "selected_count": int(report.selected_count),
        "total_cost_den": int(total_cost.denominator),
        "total_cost_num": int(total_cost.numerator),
        "verified": verified,
        "work_units": int(report.work_units),
    }
    validate_canonical_metadata_v1(body)
    receipt = {**body, "receipt_digest": domain_digest("vl.sv-matroid-acquisition.v1", body)}
    return MatroidAcquisitionResult(
        prime=int(report.prime),
        complete=bool(report.complete),
        selected_names=selected,
        redundant_names=redundant,
        total_cost=total_cost,
        work_units=int(report.work_units),
        report=report,
        verified=verified,
        receipt=receipt,
    )


# ============================================================================
# 4. Breakthrough 3: Iterative Polynomial Hypothesis Frontier (`EXACT` vs `INDETERMINATE`)
# ============================================================================


@dataclass(frozen=True)
class PolynomialFrontierAnalysis:
    """Source-bound polynomial degree-cap traversal certifying `EXACT` vs `INDETERMINATE`."""

    prime: int
    state_dimension: int
    base_degree: int
    maximum_degree: int
    terminal_degree: int
    complete: bool
    stop_reason: str
    sv_epistemic_status: str  # "exact" | "indeterminate"
    vl_epistemic_status: VLEpistemicStatus  # CERTIFIED_GROUND iff exact else HYPOTHESIS
    added_nullity: int
    terminal_nullity: int
    distinguishing_states: tuple[tuple[str, tuple[int, ...]], ...]
    document: Any
    base_identification: Any
    frontier_result: Any
    verified: bool
    receipt: dict[str, Any]


def analyze_polynomial_hypothesis_frontier(
    *,
    prime: int,
    state_dimension: int,
    max_total_degree: int,
    action_names: Sequence[str],
    samples: Sequence[Mapping[str, Any]],
    max_degree_steps: int = 32,
    ground_id: str = "vl-poly-frontier",
    source_id: str = "vl-poly-trace-source",
    revision: str = "1",
    repo_root: str | Path | None = None,
) -> PolynomialFrontierAnalysis:
    r"""Traverse nested finite-field polynomial degree hypotheses via live
    `PolynomialHypothesisFrontierEngine`, certifying `EXACT` iff $D_{\text{term}} = d(p-1)$
    AND terminal identification is unique, and failing closed to `INDETERMINATE` otherwise.
    """
    _, mods = load_structural_vision_modules(repo_root)
    dg_mod = mods["data_ground"]
    ptg = mods["polynomial_trace_ground"]
    phf = mods["polynomial_hypothesis_frontier"]

    payload = {
        "schema": ptg.POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": str(ground_id),
        "revision": str(revision),
        "prime": prime,
        "state_dimension": state_dimension,
        "max_total_degree": max_total_degree,
        "action_names": list(action_names),
        "samples": [
            {
                "action": str(s["action"]),
                "state": list(s["state"]),
                "next_state": list(s["next_state"]),
            }
            for s in samples
        ],
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    source = dg_mod.DataGround.from_bytes(raw, source_id=str(source_id), revision=str(revision))
    document = ptg.PolynomialTraceGroundDocument.from_data_ground(source)
    base_ident = document.identify()
    engine = phf.PolynomialHypothesisFrontierEngine(max_degree_steps=max_degree_steps)
    frontier = engine.analyze(document, base_ident)

    verified = bool(frontier.verify(document) and frontier.receipt.verify())
    if not verified:
        raise StructuralVisionBridgeError("PolynomialHypothesisFrontier result failed source-bound replay.")

    sv_status = str(frontier.receipt.status.value)  # "exact" | "indeterminate"
    # Fail-closed epistemic mapping: ONLY a complete, unique ("exact") frontier may be
    # promoted to VL's CERTIFIED_GROUND; an "indeterminate" frontier stays HYPOTHESIS.
    vl_status = (
        VLEpistemicStatus.CERTIFIED_GROUND
        if sv_status == "exact" and frontier.complete and frontier.terminal_nullity == 0
        else VLEpistemicStatus.HYPOTHESIS
    )

    rep = frontier.frontier_report
    body: dict[str, Any] = {
        "added_nullity": int(frontier.added_nullity),
        "base_degree": int(rep.base_degree),
        "complete": bool(frontier.complete),
        "distinguishing_state_count": len(set(frontier.distinguishing_states)),
        "maximum_degree": int(rep.maximum_degree),
        "prime": int(document.prime),
        "schema": "vl.sv-polynomial-frontier.v1",
        "state_dimension": int(document.state_dimension),
        "step_count": len(rep.steps),
        "stop_reason": str(rep.stop_reason),
        "sv_epistemic_status": sv_status,
        "terminal_degree": int(rep.terminal_degree),
        "terminal_nullity": int(frontier.terminal_nullity),
        "verified": verified,
        "vl_epistemic_status": vl_status.value,
    }
    validate_canonical_metadata_v1(body)
    receipt = {**body, "receipt_digest": domain_digest("vl.sv-polynomial-frontier.v1", body)}
    return PolynomialFrontierAnalysis(
        prime=int(document.prime),
        state_dimension=int(document.state_dimension),
        base_degree=int(rep.base_degree),
        maximum_degree=int(rep.maximum_degree),
        terminal_degree=int(rep.terminal_degree),
        complete=bool(frontier.complete),
        stop_reason=str(rep.stop_reason),
        sv_epistemic_status=sv_status,
        vl_epistemic_status=vl_status,
        added_nullity=int(frontier.added_nullity),
        terminal_nullity=int(frontier.terminal_nullity),
        distinguishing_states=tuple(frontier.distinguishing_states),
        document=document,
        base_identification=base_ident,
        frontier_result=frontier,
        verified=verified,
        receipt=receipt,
    )


__all__ = [
    "AffineObstructionAnalysis",
    "MatroidAcquisitionResult",
    "PolynomialFrontierAnalysis",
    "StructuralVisionBridgeError",
    "analyze_affine_obstructions",
    "analyze_polynomial_hypothesis_frontier",
    "discover_structural_vision_repo",
    "load_structural_vision_modules",
    "plan_weighted_matroid_acquisition",
    "structural_vision_runtime_info",
    "verify_affine_obstruction_witness",
]
