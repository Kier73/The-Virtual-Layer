r"""Stage 16 Pillar 2 — $\mathcal{Q}^*(G, \mathcal{W}^*)$ Dual-Induced Quotient Engine
and Canonical Zero-Float `vl.obstruction-route.v1` Receipt
(`adapters/algosolve_bridge/qstar_loop.py`).

Governing Equations:
1. **Dual-Induced Quotient Functor $\mathcal{Q}^*(G, \mathcal{W}^*)$:**
   Rather than discarding certified dual obstructions $\mathcal{W}^* \subset \mathcal{D}^*(G)$
   at a binary refusal gate, $\mathcal{Q}^*$ promotes $\mathcal{W}^*$ (Krawtchouk LP duals,
   Lewis–Horn deletion-backdoor hitting cuts, `SG-035` Hamming-ball exclusion cuts sharpened by
   Chvátal–Gomory GCD, global $\mathbb{Q}(\sqrt{2})$ Hankel cut-rank walls under local $H^1=0$
   blindness, and `VLMath.Core.BinaryAffineCertificate` pullback bases) directly into the next
   Ground, escalating coupling order $\kappa \mapsto \kappa + 1$ whenever local order-$(\kappa-1)$
   probes saturate blind.
2. **Closed-Loop Monotone Calibration (`VLMath.Core.AdaptiveRouting`):**
   $$J_k = J_{\text{base}} \cdot \left(1 + \gamma \cdot \frac{f_{\text{obs}}}{N + 1}\right)$$
   persisted alongside `InvariantTaxonomy` and `SGL-001` source-pin-bound `ImplicationGraph`s.
3. **Fail-Closed 16-Key Zero-Float Receipt (`vl.obstruction-route.v1`):**
   Every decisive verdict (`SAT`, `UNSAT`, `EXACT`, `OBSTRUCTED`) MUST satisfy
   `independent_verified == True` and exact `domain_digest("vl.obstruction-route.v1", body)`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from adapters.algosolve_bridge.bqp_obstruction import (
    build_binary_affine_certificate,
    circuit_problem_digest,
    profile_bqp_circuit,
    verify_binary_affine_certificate,
)
from adapters.algosolve_bridge.sat_csp_engine import (
    AlgosolveBridgeError,
    ImplicationGraph,
    SatCspEngine,
    certify_hamming_ball_exclusion,
    cnf_problem_digest,
    contract_cuts_cg,
    monotone_obstruction_score_ppm,
    parse_dimacs_cnf,
    verify_unsat_krawtchouk_or_backdoor,
)
from vl.canonical import (
    CanonicalError,
    MAX_SAFE_INTEGER,
    domain_digest,
    parse_strict_json,
    validate_canonical_metadata_v1,
)

OBSTRUCTION_ROUTE_SCHEMA: str = "vl.obstruction-route.v1"

OBSTRUCTION_ROUTE_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "route_id",
        "domain_kind",
        "stratification",
        "verdict",
        "solver_backend",
        "independent_verified",
        "qstar_promoted",
        "coupling_order_kappa",
        "local_h1_blind",
        "global_rank_or_backdoor",
        "calibrator_score_ppm",
        "source_pin_digest",
        "problem_digest",
        "witness_digest",
        "receipt_digest",
    }
)

VALID_DOMAIN_KINDS: frozenset[str] = frozenset({"sat_cnf", "csp", "bqp_circuit", "affine_ground"})
VALID_STRATIFICATIONS: frozenset[str] = frozenset(
    {"navigated_p", "quotient_reduced", "obstruction_certified", "indeterminate"}
)
VALID_VERDICTS: frozenset[str] = frozenset({"SAT", "UNSAT", "EXACT", "OBSTRUCTED", "UNKNOWN"})
DECISIVE_VERDICTS: frozenset[str] = frozenset({"SAT", "UNSAT", "EXACT", "OBSTRUCTED"})

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _contains_float(obj: Any) -> bool:
    if isinstance(obj, float):
        return True
    if isinstance(obj, Mapping):
        return any(_contains_float(k) or _contains_float(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_contains_float(x) for x in obj)
    return False


# ============================================================================
# 1. Exact 16-Key Zero-Float Receipt Builder & Fail-Closed Verifier
# ============================================================================


def build_obstruction_route_receipt(
    *,
    route_id: str,
    domain_kind: str,
    stratification: str,
    verdict: str,
    solver_backend: str,
    independent_verified: bool,
    qstar_promoted: bool,
    coupling_order_kappa: int,
    local_h1_blind: bool,
    global_rank_or_backdoor: int,
    calibrator_score_ppm: int,
    source_pin_digest: str,
    problem_digest: str,
    witness_digest: str,
) -> dict[str, Any]:
    """Build and self-verify a canonical 16-key zero-float `vl.obstruction-route.v1` receipt."""
    body: dict[str, Any] = {
        "schema": OBSTRUCTION_ROUTE_SCHEMA,
        "route_id": str(route_id),
        "domain_kind": str(domain_kind),
        "stratification": str(stratification),
        "verdict": str(verdict),
        "solver_backend": str(solver_backend),
        "independent_verified": bool(independent_verified),
        "qstar_promoted": bool(qstar_promoted),
        "coupling_order_kappa": int(coupling_order_kappa),
        "local_h1_blind": bool(local_h1_blind),
        "global_rank_or_backdoor": int(global_rank_or_backdoor),
        "calibrator_score_ppm": int(calibrator_score_ppm),
        "source_pin_digest": str(source_pin_digest),
        "problem_digest": str(problem_digest),
        "witness_digest": str(witness_digest),
    }
    digest = domain_digest(OBSTRUCTION_ROUTE_SCHEMA, body)
    receipt = {**body, "receipt_digest": digest}
    ok, errs = verify_obstruction_route_receipt(receipt)
    if not ok:
        raise AlgosolveBridgeError(f"Invalid {OBSTRUCTION_ROUTE_SCHEMA} receipt: {'; '.join(errs)}")
    return receipt


def verify_obstruction_route_receipt(receipt: Any) -> tuple[bool, list[str]]:
    """Fail-closed verifier for `vl.obstruction-route.v1` (exact 16 keys, zero floats, exact digest)."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["receipt must be a mapping"]

    if _contains_float(receipt):
        errors.append("zero-float violation: float detected in receipt")

    try:
        validate_canonical_metadata_v1(receipt)
    except CanonicalError as exc:
        errors.append(f"canonical-metadata-v1 violation: {exc}")

    keys = set(receipt.keys())
    missing = sorted(OBSTRUCTION_ROUTE_REQUIRED_KEYS - keys)
    extra = sorted(keys - OBSTRUCTION_ROUTE_REQUIRED_KEYS)
    if missing:
        errors.append(f"missing required keys: {missing}")
    if extra:
        errors.append(f"unexpected extra keys: {extra}")
    if missing or extra:
        return False, errors

    if receipt["schema"] != OBSTRUCTION_ROUTE_SCHEMA:
        errors.append(f"schema must be {OBSTRUCTION_ROUTE_SCHEMA!r}")

    for sfield in ("route_id", "solver_backend"):
        sv = receipt[sfield]
        if not isinstance(sv, str) or not sv.strip():
            errors.append(f"{sfield} must be a non-empty string")

    if receipt["domain_kind"] not in VALID_DOMAIN_KINDS:
        errors.append(f"invalid domain_kind: {receipt['domain_kind']!r}")
    if receipt["stratification"] not in VALID_STRATIFICATIONS:
        errors.append(f"invalid stratification: {receipt['stratification']!r}")
    if receipt["verdict"] not in VALID_VERDICTS:
        errors.append(f"invalid verdict: {receipt['verdict']!r}")

    for bfield in ("independent_verified", "qstar_promoted", "local_h1_blind"):
        if not isinstance(receipt[bfield], bool):
            errors.append(f"{bfield} must be bool")

    if isinstance(receipt["independent_verified"], bool) and receipt["verdict"] in DECISIVE_VERDICTS:
        if not receipt["independent_verified"]:
            errors.append(
                f"verdict {receipt['verdict']!r} requires independent_verified == True"
            )

    kappa = receipt["coupling_order_kappa"]
    if not _is_strict_int(kappa) or kappa < 1 or kappa > MAX_SAFE_INTEGER:
        errors.append(f"coupling_order_kappa must be safe int in 1..{MAX_SAFE_INTEGER}")

    for ifield in ("global_rank_or_backdoor", "calibrator_score_ppm"):
        iv = receipt[ifield]
        if not _is_strict_int(iv) or iv < 0 or iv > MAX_SAFE_INTEGER:
            errors.append(f"{ifield} must be safe int in 0..{MAX_SAFE_INTEGER}")

    for hfield in ("source_pin_digest", "problem_digest", "witness_digest", "receipt_digest"):
        hv = receipt[hfield]
        if not isinstance(hv, str) or not _HEX64_RE.match(hv):
            errors.append(f"{hfield} must be a 64-char lowercase hex SHA-256 digest")

    if not errors:
        body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        expected = domain_digest(OBSTRUCTION_ROUTE_SCHEMA, body)
        if receipt["receipt_digest"] != expected:
            errors.append(f"receipt_digest mismatch: expected {expected}, got {receipt['receipt_digest']}")

    return len(errors) == 0, errors


# ============================================================================
# 2. Q*(G, W*) Dual-Induced Quotient Navigator
# ============================================================================


@dataclass
class QStarRouteResult:
    """Complete verified navigation outcome from `QStarNavigator`."""

    receipt: dict[str, Any]
    domain_kind: str
    stratification: str
    verdict: str
    solver_backend: str
    independent_verified: bool
    qstar_promoted: bool
    coupling_order_kappa: int
    local_h1_blind: bool
    global_rank_or_backdoor: int
    calibrator_score_ppm: int
    witness: dict[str, Any] = field(default_factory=dict)
    promoted_obstructions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt": dict(self.receipt),
            "domain_kind": self.domain_kind,
            "stratification": self.stratification,
            "verdict": self.verdict,
            "solver_backend": self.solver_backend,
            "independent_verified": self.independent_verified,
            "qstar_promoted": self.qstar_promoted,
            "coupling_order_kappa": self.coupling_order_kappa,
            "local_h1_blind": self.local_h1_blind,
            "global_rank_or_backdoor": self.global_rank_or_backdoor,
            "calibrator_score_ppm": self.calibrator_score_ppm,
            "witness": self.witness,
            "promoted_obstructions": self.promoted_obstructions,
        }


def _strip_floats_for_digest(obj: Any) -> Any:
    """Convert any nested floats into exact string tokens before canonical digesting."""
    if isinstance(obj, float):
        return f"{obj:.12g}"
    if isinstance(obj, Mapping):
        return {str(k): _strip_floats_for_digest(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strip_floats_for_digest(x) for x in obj]
    if isinstance(obj, (int, bool, str)) or obj is None:
        return obj
    return str(obj)


class QStarNavigator:
    r"""Unified $\mathcal{Q}^*(G, \mathcal{W}^*)$ Closed-Loop Navigation & Obstruction Engine.

    Stratifies incoming SAT/CNF, CSP, Clifford+$T$ BQP circuits, and $\mathbb{F}_2$ affine Grounds
    into `{"navigated_p", "quotient_reduced", "obstruction_certified", "indeterminate"}`,
    promotes certified obstructions $\mathcal{W}^*$ into next-Ground coordinates/cuts with
    coupling-order escalation $\kappa \mapsto \kappa + 1$, updates the persisted
    `InvariantRuntimeCalibrator` + `InvariantTaxonomy`, and emits tamper-proof 16-key
    `vl.obstruction-route.v1` receipts.
    """

    def __init__(
        self,
        *,
        sat_engine: SatCspEngine | None = None,
    ) -> None:
        self.sat_engine: SatCspEngine = sat_engine if sat_engine is not None else SatCspEngine()
        self._route_seq: int = 0
        self._bqp_trials: dict[str, list[int]] = {}  # backend -> [trials, obs_fails]
        self._promoted_history: list[dict[str, Any]] = []

    @property
    def calibrator(self) -> Any:
        return self.sat_engine.calibrator

    @property
    def taxonomy(self) -> Any:
        return self.sat_engine.taxonomy

    @property
    def calibrator_observations(self) -> int:
        cal_obs = 0
        if self.sat_engine.calibrator is not None:
            cal_obs = int(getattr(self.sat_engine.calibrator, "_total_updates", 0))
        bqp_obs = sum(v[0] for v in self._bqp_trials.values())
        return cal_obs + bqp_obs

    def _next_route_id(self, prefix: str) -> str:
        self._route_seq += 1
        return f"{prefix}-{self._route_seq:04d}"

    def _record_taxonomy_obstruction(
        self,
        *,
        domain: str,
        name: str,
        signature: Mapping[str, Any],
    ) -> None:
        tax = self.sat_engine.taxonomy
        if tax is None:
            return
        try:
            tax.classify_or_hypothesize(
                domain=domain,
                signature=dict(signature),
                suggested_name=name,
                evidence={"source": "QStarNavigator"},
            )
        except Exception:
            pass

    def _record_bqp_trial(self, backend: str, *, obstructed: bool, base_ppm: int = 1_000_000) -> int:
        rec = self._bqp_trials.setdefault(backend, [0, 0])
        rec[0] += 1
        if obstructed:
            rec[1] += 1
        return monotone_obstruction_score_ppm(base_ppm, trials=rec[0], obstruction_failures=rec[1])

    def get_implication_graph(self, source_pin_digest: str) -> ImplicationGraph:
        return self.sat_engine.get_implication_graph(source_pin_digest)

    # ------------------------------------------------------------------
    # Domain 1: SAT / DIMACS CNF Navigation + Q* Promotion
    # ------------------------------------------------------------------

    def navigate_sat(
        self,
        n_vars: int,
        clauses: Sequence[Sequence[int]],
        *,
        source_pin_digest: str | None = None,
        route_id: str | None = None,
        probe_centers: Sequence[Sequence[int]] | None = None,
        max_conflicts: int = 200_000,
    ) -> QStarRouteResult:
        rid = route_id or self._next_route_id("qstar-sat")
        norm_clauses = [tuple(int(l) for l in cl) for cl in clauses]
        n_v = max(int(n_vars), max((abs(l) for cl in norm_clauses for l in cl), default=0))
        prob_digest = cnf_problem_digest(n_v, norm_clauses)
        pin = source_pin_digest or prob_digest

        promoted: list[dict[str, Any]] = []
        kappa = 1
        global_metric = 0

        # Optional SG-035 Hamming-ball exclusion probe centers -> Q* cut promotion + CG sharpening
        hamming_cuts: list[dict[str, Any]] = []
        if probe_centers:
            for center in probe_centers:
                hb = certify_hamming_ball_exclusion(n_v, norm_clauses, center)
                if hb.get("excluded"):
                    hb_cert = {"kind": "hamming_ball_exclusion", **hb}
                    ok_hb, _ = verify_unsat_krawtchouk_or_backdoor(n_v, norm_clauses, hb_cert)
                    if ok_hb:
                        hamming_cuts.append(hb["cut"])
                        promoted.append(hb_cert)
                        global_metric = max(global_metric, int(hb["radius"]) + 1)
            if len(hamming_cuts) >= 2:
                cg = contract_cuts_cg(hamming_cuts)
                promoted.append({"kind": "cg_sharpened_cut", **cg})
                kappa = max(kappa, 2)

        outcome = self.sat_engine.solve_cnf(
            n_v,
            norm_clauses,
            source_pin_digest=pin,
            max_conflicts=max_conflicts,
        )

        # Promote Horn deletion-backdoor lower bound or Krawtchouk / GF(2) dual obstruction via Q*
        if outcome.backdoor_info and int(outcome.backdoor_info.get("deletion_backdoor_lower_bound", 0)) > 0:
            bd_lb = int(outcome.backdoor_info["deletion_backdoor_lower_bound"])
            global_metric = max(global_metric, bd_lb)
            promoted.append(
                {
                    "kind": "horn_backdoor",
                    "deletion_backdoor_lower_bound": bd_lb,
                    "disjoint_supports": outcome.backdoor_info["disjoint_supports"],
                }
            )
            kappa = max(kappa, 2)

        if outcome.unsat_certificate is not None:
            promoted.append(dict(outcome.unsat_certificate))
            if outcome.unsat_certificate.get("kind") == "krawtchouk_php":
                global_metric = max(global_metric, int(outcome.unsat_certificate["n_pigeons"]))
                kappa = max(kappa, 2)
                self._record_taxonomy_obstruction(
                    domain="cnf",
                    name="DELSARTE_KRAWTCHOUK_PHP_OBSTRUCTION",
                    signature={"kind": "krawtchouk_php", "n_holes": outcome.unsat_certificate["n_holes"]},
                )
            elif outcome.unsat_certificate.get("kind") == "gf2_unsat":
                kappa = max(kappa, 2)
                self._record_taxonomy_obstruction(
                    domain="cnf",
                    name="GF2_PARITY_OBSTRUCTION",
                    signature={"kind": "gf2_unsat", "xor_equations": outcome.unsat_certificate.get("xor_equations", 0)},
                )

        qstar_promoted = len(promoted) > 0
        if qstar_promoted:
            self._promoted_history.append({"route_id": rid, "domain_kind": "sat_cnf", "count": len(promoted)})

        if outcome.status == "UNSAT" and outcome.independent_verified:
            verdict = "UNSAT"
            strat = "obstruction_certified"
        elif outcome.status == "SAT" and outcome.independent_verified:
            verdict = "SAT"
            strat = "quotient_reduced" if (qstar_promoted or outcome.backend == "exact_gf2_rref") else "navigated_p"
        else:
            verdict = "UNKNOWN"
            strat = "indeterminate"

        witness_payload = {
            "status": outcome.status,
            "backend": outcome.backend,
            "native_dll_used": outcome.native_dll_used,
            "regime": outcome.regime,
            "assignment": outcome.assignment,
            "unsat_certificate": outcome.unsat_certificate,
            "promoted_obstructions": promoted,
        }
        witness_digest = domain_digest("vl.obstruction-witness.v1", _strip_floats_for_digest(witness_payload))

        receipt = build_obstruction_route_receipt(
            route_id=rid,
            domain_kind="sat_cnf",
            stratification=strat,
            verdict=verdict,
            solver_backend=outcome.backend,
            independent_verified=bool(outcome.independent_verified),
            qstar_promoted=qstar_promoted,
            coupling_order_kappa=kappa,
            local_h1_blind=False,
            global_rank_or_backdoor=global_metric,
            calibrator_score_ppm=int(outcome.calibrator_score_ppm),
            source_pin_digest=pin,
            problem_digest=prob_digest,
            witness_digest=witness_digest,
        )
        return QStarRouteResult(
            receipt=receipt,
            domain_kind="sat_cnf",
            stratification=strat,
            verdict=verdict,
            solver_backend=outcome.backend,
            independent_verified=bool(outcome.independent_verified),
            qstar_promoted=qstar_promoted,
            coupling_order_kappa=kappa,
            local_h1_blind=False,
            global_rank_or_backdoor=global_metric,
            calibrator_score_ppm=int(outcome.calibrator_score_ppm),
            witness=witness_payload,
            promoted_obstructions=promoted,
        )

    def navigate_dimacs(
        self,
        source: str | Path,
        *,
        source_pin_digest: str | None = None,
        route_id: str | None = None,
        probe_centers: Sequence[Sequence[int]] | None = None,
        max_conflicts: int = 200_000,
    ) -> QStarRouteResult:
        n_vars, clauses = parse_dimacs_cnf(source)
        return self.navigate_sat(
            n_vars,
            clauses,
            source_pin_digest=source_pin_digest,
            route_id=route_id,
            probe_centers=probe_centers,
            max_conflicts=max_conflicts,
        )

    # ------------------------------------------------------------------
    # Domain 2: CSP Navigation
    # ------------------------------------------------------------------

    def navigate_csp(
        self,
        spec: Mapping[str, Any],
        *,
        source_pin_digest: str | None = None,
        route_id: str | None = None,
    ) -> QStarRouteResult:
        rid = route_id or self._next_route_id("qstar-csp")
        prob_digest = domain_digest("vl.csp-spec.v1", _strip_floats_for_digest(spec))
        pin = source_pin_digest or prob_digest
        outcome = self.sat_engine.solve_csp(spec, source_pin_digest=pin)

        if outcome.status == "SAT" and outcome.independent_verified:
            verdict, strat = "SAT", "navigated_p"
        elif outcome.status == "UNSAT" and outcome.independent_verified:
            verdict, strat = "UNSAT", "obstruction_certified"
        else:
            verdict, strat = "UNKNOWN", "indeterminate"

        witness_payload = {
            "status": outcome.status,
            "backend": outcome.backend,
            "regime": outcome.regime,
            "assignment": outcome.assignment,
        }
        witness_digest = domain_digest("vl.obstruction-witness.v1", _strip_floats_for_digest(witness_payload))
        receipt = build_obstruction_route_receipt(
            route_id=rid,
            domain_kind="csp",
            stratification=strat,
            verdict=verdict,
            solver_backend=outcome.backend,
            independent_verified=bool(outcome.independent_verified),
            qstar_promoted=False,
            coupling_order_kappa=1,
            local_h1_blind=False,
            global_rank_or_backdoor=0,
            calibrator_score_ppm=int(outcome.calibrator_score_ppm),
            source_pin_digest=pin,
            problem_digest=prob_digest,
            witness_digest=witness_digest,
        )
        return QStarRouteResult(
            receipt=receipt,
            domain_kind="csp",
            stratification=strat,
            verdict=verdict,
            solver_backend=outcome.backend,
            independent_verified=bool(outcome.independent_verified),
            qstar_promoted=False,
            coupling_order_kappa=1,
            local_h1_blind=False,
            global_rank_or_backdoor=0,
            calibrator_score_ppm=int(outcome.calibrator_score_ppm),
            witness=witness_payload,
            promoted_obstructions=[],
        )

    # ------------------------------------------------------------------
    # Domain 3: Clifford+T BQP Profiling + Local H^1 Blindness -> kappa+1
    # ------------------------------------------------------------------

    def navigate_bqp(
        self,
        n_qubits: int,
        gates: Sequence[Sequence[Any]],
        *,
        name: str = "circuit",
        source_pin_digest: str | None = None,
        route_id: str | None = None,
        rank_budget: int = 8,
        max_exact_qubits: int | None = None,
        max_live_amplitudes: int | None = None,
        max_runtime_ms: float | None = None,
        patch_widths: Sequence[int] = (2, 3, 4),
        seed: int = 42,
    ) -> QStarRouteResult:
        rid = route_id or self._next_route_id("qstar-bqp")
        prob_digest = circuit_problem_digest(n_qubits, gates)
        pin = source_pin_digest or prob_digest

        prof = profile_bqp_circuit(
            n_qubits,
            gates,
            name=name,
            rank_budget=rank_budget,
            max_exact_qubits=max_exact_qubits,
            max_live_amplitudes=max_live_amplitudes,
            max_runtime_ms=max_runtime_ms,
            patch_widths=patch_widths,
            seed=seed,
        )

        local_blind = bool(prof["local_h1_blind"])
        mid_rank = int(prof["mid_cut_rank"])
        blind_widths = list(prof.get("blind_widths", []))
        promoted: list[dict[str, Any]] = []

        # Coupling-order escalation: if local patches (w=2,3,4) are H^1=0 yet blind to global rank,
        # escalate kappa from 1 -> max(blind_widths) + 1 (at least 2) and promote global cut-rank obstruction!
        kappa = 1
        if local_blind:
            kappa = max(2, (max(blind_widths) + 1) if blind_widths else 2)
            promoted.append(
                {
                    "kind": "local_h1_blindness_global_hankel_escalation",
                    "blind_patch_widths": blind_widths,
                    "global_mid_cut_rank": mid_rank,
                    "escalated_kappa": kappa,
                }
            )
            self._record_taxonomy_obstruction(
                domain="bqp_circuit",
                name="LOCAL_H1_BLIND_GLOBAL_HANKEL_WALL",
                signature={"n_qubits": int(n_qubits), "mid_cut_rank": mid_rank, "blind_widths": blind_widths},
            )
        if prof["verdict"] == "OBSTRUCTED":
            kappa = max(kappa, 2)
            promoted.append(
                {
                    "kind": "bqp_obstruction",
                    "error_code": prof.get("error_code", "EHANKEL_RANK_SATURATED"),
                    "mid_cut_rank": mid_rank,
                    "rank_budget": int(rank_budget),
                }
            )

        qstar_promoted = len(promoted) > 0
        if qstar_promoted:
            self._promoted_history.append({"route_id": rid, "domain_kind": "bqp_circuit", "count": len(promoted)})

        obstructed_for_cal = (prof["verdict"] == "OBSTRUCTED") or local_blind
        score_ppm = self._record_bqp_trial(str(prof["solver_backend"]), obstructed=obstructed_for_cal)

        verdict = str(prof["verdict"])
        strat = str(prof["stratification"])
        if local_blind and strat == "navigated_p":
            strat = "quotient_reduced"

        witness_digest = domain_digest("vl.obstruction-witness.v1", _strip_floats_for_digest(prof))
        receipt = build_obstruction_route_receipt(
            route_id=rid,
            domain_kind="bqp_circuit",
            stratification=strat,
            verdict=verdict,
            solver_backend=str(prof["solver_backend"]),
            independent_verified=bool(prof["independent_verified"]),
            qstar_promoted=qstar_promoted,
            coupling_order_kappa=kappa,
            local_h1_blind=local_blind,
            global_rank_or_backdoor=mid_rank,
            calibrator_score_ppm=score_ppm,
            source_pin_digest=pin,
            problem_digest=prob_digest,
            witness_digest=witness_digest,
        )
        return QStarRouteResult(
            receipt=receipt,
            domain_kind="bqp_circuit",
            stratification=strat,
            verdict=verdict,
            solver_backend=str(prof["solver_backend"]),
            independent_verified=bool(prof["independent_verified"]),
            qstar_promoted=qstar_promoted,
            coupling_order_kappa=kappa,
            local_h1_blind=local_blind,
            global_rank_or_backdoor=mid_rank,
            calibrator_score_ppm=score_ppm,
            witness=prof,
            promoted_obstructions=promoted,
        )

    # ------------------------------------------------------------------
    # Domain 4: VLMath.Core.BinaryAffineCertificate Quotient Navigation
    # ------------------------------------------------------------------

    def navigate_affine_ground(
        self,
        n_bits: int,
        action_matrices: Mapping[str, Sequence[int]],
        action_offsets: Mapping[str, int],
        observer_rows: Sequence[int],
        *,
        source_pin_digest: str | None = None,
        route_id: str | None = None,
    ) -> QStarRouteResult:
        rid = route_id or self._next_route_id("qstar-affine")
        prob_digest = domain_digest(
            "vl.affine-ground.v1",
            {
                "n_bits": int(n_bits),
                "actions": {str(k): [int(r) for r in v] for k, v in sorted(action_matrices.items())},
                "offsets": {str(k): int(v) for k, v in sorted(action_offsets.items())},
                "observers": [int(h) for h in observer_rows],
            },
        )
        pin = source_pin_digest or prob_digest

        packet = build_binary_affine_certificate(n_bits, action_matrices, action_offsets, observer_rows)
        ok, errs = verify_binary_affine_certificate(packet, action_matrices, action_offsets, observer_rows)
        q_dim = int(packet["quotient_dim"])
        compressed = q_dim < int(n_bits)
        score_ppm = self._record_bqp_trial("vlmath_binary_affine_cert", obstructed=not ok)

        verdict = "EXACT" if ok else "UNKNOWN"
        strat = "quotient_reduced" if (ok and compressed) else ("navigated_p" if ok else "indeterminate")
        promoted = [{"kind": "binary_affine_quotient", "quotient_dim": q_dim, "n_bits": int(n_bits)}] if compressed else []

        receipt = build_obstruction_route_receipt(
            route_id=rid,
            domain_kind="affine_ground",
            stratification=strat,
            verdict=verdict,
            solver_backend="vlmath_binary_affine_cert",
            independent_verified=ok,
            qstar_promoted=compressed,
            coupling_order_kappa=1,
            local_h1_blind=False,
            global_rank_or_backdoor=q_dim,
            calibrator_score_ppm=score_ppm,
            source_pin_digest=pin,
            problem_digest=prob_digest,
            witness_digest=str(packet["cert_digest"]),
        )
        return QStarRouteResult(
            receipt=receipt,
            domain_kind="affine_ground",
            stratification=strat,
            verdict=verdict,
            solver_backend="vlmath_binary_affine_cert",
            independent_verified=ok,
            qstar_promoted=compressed,
            coupling_order_kappa=1,
            local_h1_blind=False,
            global_rank_or_backdoor=q_dim,
            calibrator_score_ppm=score_ppm,
            witness={"packet": packet, "errors": errs},
            promoted_obstructions=promoted,
        )

    # ------------------------------------------------------------------
    # Auto-Dispatch Helper (for CLI / Daemon / VLRouter)
    # ------------------------------------------------------------------

    def navigate_auto(
        self,
        payload: str | Path | Mapping[str, Any],
        *,
        kind: str = "auto",
        source_pin_digest: str | None = None,
        route_id: str | None = None,
        rank_budget: int = 8,
        max_exact_qubits: int | None = None,
        max_live_amplitudes: int | None = None,
        max_runtime_ms: float | None = None,
    ) -> QStarRouteResult:
        """Auto-detect and navigate a `.cnf` file/string, BQP circuit JSON/dict, CSP dict, or affine Ground."""
        k = str(kind).strip().lower()
        data: Any = payload
        if isinstance(payload, Path):
            raw = payload.read_text(encoding="utf-8")
            if k == "sat" or (k == "auto" and payload.suffix.lower() == ".cnf"):
                return self.navigate_dimacs(raw, source_pin_digest=source_pin_digest, route_id=route_id)
            if raw.lstrip().startswith("{"):
                data = parse_strict_json(raw)
            else:
                return self.navigate_dimacs(raw, source_pin_digest=source_pin_digest, route_id=route_id)
        elif isinstance(payload, str):
            stripped = payload.lstrip()
            if k == "sat" or (k == "auto" and not stripped.startswith("{")):
                return self.navigate_dimacs(payload, source_pin_digest=source_pin_digest, route_id=route_id)
            data = parse_strict_json(payload)

        if not isinstance(data, Mapping):
            raise AlgosolveBridgeError(f"Unsupported payload type for navigate_auto: {type(data).__name__}")

        if k == "bqp" or (k == "auto" and "gates" in data and "n_qubits" in data):
            raw_meq = data.get("max_exact_qubits", max_exact_qubits)
            eff_meq = None if raw_meq is None else int(raw_meq)
            raw_mla = data.get("max_live_amplitudes", max_live_amplitudes)
            eff_mla = None if raw_mla is None else int(raw_mla)
            raw_mrt = data.get("max_runtime_ms", max_runtime_ms)
            eff_mrt = None if raw_mrt is None else float(raw_mrt)
            return self.navigate_bqp(
                int(data["n_qubits"]),
                data["gates"],
                name=str(data.get("name", "circuit")),
                source_pin_digest=source_pin_digest,
                route_id=route_id,
                rank_budget=int(data.get("rank_budget", rank_budget)),
                max_exact_qubits=eff_meq,
                max_live_amplitudes=eff_mla,
                max_runtime_ms=eff_mrt,
            )
        if k == "affine" or (k == "auto" and "action_matrices" in data and "observer_rows" in data):
            return self.navigate_affine_ground(
                int(data["n_bits"]),
                data["action_matrices"],
                data.get("action_offsets", {}),
                data["observer_rows"],
                source_pin_digest=source_pin_digest,
                route_id=route_id,
            )
        if k == "sat" or (k == "auto" and "clauses" in data):
            return self.navigate_sat(
                int(data.get("n_vars", 0)),
                data["clauses"],
                source_pin_digest=source_pin_digest,
                route_id=route_id,
                probe_centers=data.get("probe_centers"),
            )
        if k == "csp" or (k == "auto" and "type" in data):
            return self.navigate_csp(data, source_pin_digest=source_pin_digest, route_id=route_id)
        raise AlgosolveBridgeError(f"Could not infer domain kind={kind!r} from payload keys {sorted(data.keys())}")

    # ------------------------------------------------------------------
    # State Persistence (Calibrator + Taxonomy + SGL-001 Implications)
    # ------------------------------------------------------------------

    def export_state(self) -> dict[str, Any]:
        return {
            "route_seq": self._route_seq,
            "bqp_trials": {k: list(v) for k, v in self._bqp_trials.items()},
            "promoted_history": list(self._promoted_history),
            "sat_engine": self.sat_engine.export_state(),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        self._route_seq = int(state.get("route_seq", 0))
        bt = state.get("bqp_trials", {})
        if isinstance(bt, Mapping):
            self._bqp_trials = {str(k): [int(v[0]), int(v[1])] for k, v in bt.items()}
        self._promoted_history = list(state.get("promoted_history", []))
        se = state.get("sat_engine")
        if isinstance(se, Mapping):
            self.sat_engine.load_state(se)

    def save_state(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.export_state(), indent=2, sort_keys=True), encoding="utf-8")

    def load_state_file(self, path: str | Path) -> None:
        raw = parse_strict_json(Path(path).read_text(encoding="utf-8"))
        self.load_state(raw)


__all__ = [
    "DECISIVE_VERDICTS",
    "OBSTRUCTION_ROUTE_REQUIRED_KEYS",
    "OBSTRUCTION_ROUTE_SCHEMA",
    "QStarNavigator",
    "QStarRouteResult",
    "VALID_DOMAIN_KINDS",
    "VALID_STRATIFICATIONS",
    "VALID_VERDICTS",
    "build_obstruction_route_receipt",
    "verify_obstruction_route_receipt",
]
