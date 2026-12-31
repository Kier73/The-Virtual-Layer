r"""PSLM Wave-2 Frontier Engines (`adapters.intelligence.pslm_frontiers`).

Machine-readable, zero-float, deterministic extensions composing `InMotionPSLM`
directly with live Virtual Layer (`vl.*`) formal verification & runtime engines:

  1. `PSLMRupProofEngine`        — Certified Horn-to-RUP UNSAT contradiction proofs (`vl.rup_proof`)
  2. `PolyphonicPSLMSwarm`       — Multi-agent cellular sheaf consensus + Byzantine quarantine (`vl.sheaf`)
  3. `IntentionPSLMReframer`     — Action-sufficient pre-fetch quotient pruning + CEGAR refusal (`vl.perception`)
  4. `PSLMHankelDynamicsMonitor` — Exact-Q Hankel predictive law + regime-shift detector (`vl.hankel`)
  5. `PSLMQ16Lowerer`            — Deterministic Q16 fixed-point silicon lowering (`int32` scale 2^16)
  6. `PSLMWorkbenchBridge`       — Crash-safe `VLWorkbenchSession` persistence + drift invalidation (`vl.session`)

All wire receipts are strictly zero-float, integer-bounded (`|v| <= 2^53 - 1`), and
sealed with `vl.canonical.domain_digest`.
"""

from __future__ import annotations

import hashlib
import json
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from vl.canonical import MAX_SAFE_INTEGER, canonical_bytes, domain_digest, sha256_hex
from vl.hankel import HankelLawError, HankelPredictiveLaw, learn_hankel_predictive_law
from vl.nonlinear import FiniteFieldPolynomialLift, NonlinearLiftRefused, ObservablePolynomialFlow
from vl.perception import check_action_sufficiency, check_fiber_factorization
from vl.rup_proof import encode_clauses_to_stream, stream_sha256, verify_rup_python
from vl.session import VLWorkbenchSession
from vl.sheaf import CellularSheaf, SheafEdge

from adapters.intelligence.pslm_core import (
    InMotionPSLM,
    K3,
    MeaningSpace,
    SheafTruthAuditor,
    TypedProp,
    verify_pslm_motion_receipt,
)
from adapters.intelligence.pslm_runtime import PSLMCapsuleCodec, ProvenanceGroundedRealizer

RUP_CERT_SCHEMA = "vl.pslm-rup-certificate.v1"
SWARM_ROUND_SCHEMA = "vl.pslm-swarm-round.v1"
REFRAME_SCHEMA = "vl.pslm-reframe.v1"
HANKEL_DYNAMICS_SCHEMA = "vl.pslm-hankel-dynamics.v1"
REGIME_SHIFT_SCHEMA = "vl.pslm-regime-shift.v1"
Q16_BUNDLE_SCHEMA = "vl.pslm-q16-bundle.v1"
VERILOG_TILE_SCHEMA = "vl.pslm-verilog-tile.v1"
WORKBENCH_CHECKPOINT_SCHEMA = "vl.pslm-workbench-checkpoint.v1"
COMPOUNDING_TICK_SCHEMA = "vl.pslm-compounding-tick.v1"
SURGERY_BATCH_SCHEMA = "vl.pslm-surgery-batch.v1"
WAN_DELTA_SCHEMA = "vl.pslm-delta.v1"


def _assert_zero_float(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        raise ValueError(f"Float forbidden on PSLM frontier wire at {path}: {obj!r}")
    if isinstance(obj, int) and not isinstance(obj, bool):
        if abs(obj) > MAX_SAFE_INTEGER:
            raise ValueError(f"Integer exceeds MAX_SAFE_INTEGER at {path}: {obj}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_zero_float(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_zero_float(v, f"{path}[{i}]")


def _seal(schema: str, payload: dict[str, Any], digest_key: str = "receipt_digest") -> dict[str, Any]:
    body = {k: v for k, v in payload.items() if k != digest_key}
    _assert_zero_float(body)
    body[digest_key] = domain_digest(schema, body)
    return body


# =============================================================================
# 1. Certified Horn-to-RUP UNSAT Contradiction Proofs (`vl.rup_proof`)
# =============================================================================


class PSLMRupProofEngine:
    """Encodes PSLM poisoned-axiom blocks & sheaf H^1 conflicts as DIMACS CNF + RUP UNSAT certs."""

    @staticmethod
    def _render_dimacs(n_vars: int, clauses: Sequence[Sequence[int]]) -> bytes:
        lines = [f"p cnf {n_vars} {len(clauses)}"]
        for cl in clauses:
            lines.append(" ".join(str(lit) for lit in cl) + " 0")
        return ("\n".join(lines) + "\n").encode("utf-8")

    @classmethod
    def _collect_proof_dag(
        cls,
        derived: Mapping[tuple[str, str, str], tuple[int, Any]],
        target: tuple[str, str, str],
        seen: set[tuple[str, str, str]],
        ordered_axioms: list[tuple[str, str, str]],
        ordered_rules: list[tuple[str, tuple[tuple[str, str, str], ...], tuple[str, str, str]]],
    ) -> None:
        if target in seen or target not in derived:
            return
        seen.add(target)
        depth, proof = derived[target]
        if depth == 0 or proof is None or proof == "axiom":
            ordered_axioms.append(target)
            return
        if isinstance(proof, tuple) and len(proof) >= 2:
            tag = str(proof[0])
            premises = tuple(p for p in proof[1:] if isinstance(p, tuple) and len(p) == 3)
            for p in premises:
                cls._collect_proof_dag(derived, p, seen, ordered_axioms, ordered_rules)
            ordered_rules.append((tag, premises, target))
        else:
            ordered_axioms.append(target)

    @classmethod
    def certify_poisoned_axiom(
        cls,
        pslm: InMotionPSLM,
        candidate: tuple[str, str, str],
        *,
        context_id: str = "default",
    ) -> dict[str, Any]:
        """Compile a rejected candidate axiom against `pslm.horn` into a verified RUP UNSAT certificate."""
        s_p, r_p, o_p = (
            MeaningSpace._norm(candidate[0]),
            MeaningSpace._norm(candidate[1]),
            MeaningSpace._norm(candidate[2]),
        )
        cand = (s_p, r_p, o_p)
        derived = pslm.horn.derived

        rival: tuple[str, str, str] | None = None
        goal_kind = ""
        for a, b in MeaningSpace.MUTEX:
            if r_p == a and (s_p, b, o_p) in derived:
                rival = (s_p, b, o_p)
                goal_kind = "goal:mutex"
                break
        if rival is None and r_p == "is_a":
            for a, b in MeaningSpace.OPPOSITES:
                if o_p == a and (s_p, "is_a", b) in derived:
                    rival = (s_p, "is_a", b)
                    goal_kind = "goal:opposite"
                    break
        if rival is None and r_p == "causes" and (o_p, "causes", s_p) in derived:
            rival = (o_p, "causes", s_p)
            goal_kind = "goal:causes_cycle"
        if rival is None:
            raise ValueError(f"Candidate {cand!r} does not contradict current Horn closure.")

        seen: set[tuple[str, str, str]] = set()
        ordered_axioms: list[tuple[str, str, str]] = []
        ordered_rules: list[tuple[str, tuple[tuple[str, str, str], ...], tuple[str, str, str]]] = []
        cls._collect_proof_dag(derived, rival, seen, ordered_axioms, ordered_rules)

        all_atoms = sorted(
            set(ordered_axioms)
            | {cand, rival}
            | {c for _, _, c in ordered_rules}
            | {p for _, ps, _ in ordered_rules for p in ps}
        )
        var_of = {atom: idx + 1 for idx, atom in enumerate(all_atoms)}
        var_table = [[var_of[a], a[0], a[1], a[2]] for a in all_atoms]

        clauses: list[list[int]] = []
        roles: list[str] = []
        for ax in sorted(set(ordered_axioms)):
            clauses.append([var_of[ax]])
            roles.append("axiom")
        clauses.append([var_of[cand]])
        roles.append("candidate_poison")

        rup_proof: list[list[int]] = []
        for tag, premises, concl in ordered_rules:
            cl = sorted({-var_of[p] for p in premises}) + [var_of[concl]]
            clauses.append(cl)
            roles.append(f"rule:{tag}")
            rup_proof.append([var_of[concl]])

        goal_cl = sorted([-var_of[cand], -var_of[rival]])
        clauses.append(goal_cl)
        roles.append(goal_kind)
        rup_proof.append([])

        return cls._build_and_verify_cert(
            kind="poisoned_axiom_block",
            subject_slot=[s_p, r_p, o_p],
            context_id=context_id,
            var_table=var_table,
            clauses=clauses,
            clause_roles=roles,
            rup_proof=rup_proof,
            sheaf_bundle_digest=None,
        )

    @classmethod
    def certify_sheaf_h1_conflict(
        cls,
        slot: tuple[str, str, str],
        stalk_signs: Mapping[str, int],
        *,
        sheaf_bundle_digest: str | None = None,
    ) -> dict[str, Any]:
        """Compile an inconsistent stalk-sign assignment (+1 vs -1) into a 2-CNF RUP UNSAT certificate."""
        stalks = sorted(stalk_signs.keys())
        if len(stalks) < 2:
            raise ValueError("Sheaf H^1 conflict requires at least 2 stalks.")
        var_of = {st: idx + 1 for idx, st in enumerate(stalks)}
        var_table = [[var_of[st], slot[0], slot[1], f"{slot[2]}@{st}"] for st in stalks]

        clauses: list[list[int]] = []
        roles: list[str] = []
        for st in stalks:
            sgn = int(stalk_signs[st])
            if sgn not in (-1, 1):
                raise ValueError(f"Stalk sign must be -1 or +1, got {sgn}")
            clauses.append([var_of[st] if sgn > 0 else -var_of[st]])
            roles.append(f"stalk_anchor:{st}")

        for i in range(len(stalks)):
            u = stalks[i]
            v = stalks[(i + 1) % len(stalks)]
            if u == v:
                continue
            clauses.append([-var_of[u], var_of[v]])
            roles.append(f"agree_fwd:{u}->{v}")
            clauses.append([var_of[u], -var_of[v]])
            roles.append(f"agree_rev:{v}->{u}")

        rup_proof: list[list[int]] = [[]]
        return cls._build_and_verify_cert(
            kind="sheaf_h1_obstruction",
            subject_slot=[slot[0], slot[1], slot[2]],
            context_id="sheaf_consensus",
            var_table=var_table,
            clauses=clauses,
            clause_roles=roles,
            rup_proof=rup_proof,
            sheaf_bundle_digest=sheaf_bundle_digest,
        )

    @classmethod
    def _build_and_verify_cert(
        cls,
        *,
        kind: str,
        subject_slot: list[str],
        context_id: str,
        var_table: list[list[Any]],
        clauses: list[list[int]],
        clause_roles: list[str],
        rup_proof: list[list[int]],
        sheaf_bundle_digest: str | None,
    ) -> dict[str, Any]:
        n_vars = len(var_table)
        formula_stream = encode_clauses_to_stream(n_vars, clauses)
        proof_stream = encode_clauses_to_stream(n_vars, rup_proof)
        verdict = verify_rup_python(n_vars, clauses, rup_proof)
        if not bool(verdict.get("valid", False)):
            raise ValueError(f"Generated RUP proof failed independent verification: {verdict}")
        dimacs_bytes = cls._render_dimacs(n_vars, clauses)
        payload = {
            "schema": RUP_CERT_SCHEMA,
            "cert_version": 1,
            "kind": kind,
            "subject_slot": subject_slot,
            "context_id": context_id,
            "num_vars": n_vars,
            "num_clauses": len(clauses),
            "rup_steps": len(rup_proof),
            "var_map_digest": domain_digest("vl.pslm-varmap.v1", {"vars": var_table}),
            "var_table": var_table,
            "clauses": clauses,
            "clause_roles": clause_roles,
            "rup_proof": rup_proof,
            "formula_stream_sha256": stream_sha256(formula_stream),
            "proof_stream_sha256": stream_sha256(proof_stream),
            "dimacs_sha256": sha256_hex(dimacs_bytes),
            "rup_verified_python": 1,
            "sheaf_bundle_digest": sheaf_bundle_digest,
        }
        return _seal(RUP_CERT_SCHEMA, payload, digest_key="cert_digest")

    @classmethod
    def verify_certificate(cls, cert: Mapping[str, Any]) -> bool:
        """Independently re-verify digest, DIMACS hash, and 2-watched-literal RUP proof."""
        try:
            _assert_zero_float(cert)
            if cert.get("schema") != RUP_CERT_SCHEMA or cert.get("cert_version") != 1:
                return False
            preimage = {k: v for k, v in cert.items() if k != "cert_digest"}
            if domain_digest(RUP_CERT_SCHEMA, preimage) != cert.get("cert_digest"):
                return False
            n_vars = int(cert["num_vars"])
            clauses = cert["clauses"]
            rup_proof = cert["rup_proof"]
            if sha256_hex(cls._render_dimacs(n_vars, clauses)) != cert.get("dimacs_sha256"):
                return False
            res = verify_rup_python(n_vars, clauses, rup_proof)
            return bool(res.get("valid", False))
        except Exception:
            return False


# =============================================================================
# 2. Polyphonic Multi-Agent PSLM Swarm (`vl.sheaf.CellularSheaf`)
# =============================================================================


@dataclass(frozen=True)
class SwarmClaim:
    agent_id: str
    subject: str
    relation: str
    obj: str
    context_id: str = "global"
    polarity: str = "POS"


class PolyphonicPSLMSwarm:
    """Byzantine-resilient polyphonic consensus across multiple PSLM agents using exact-Q cellular sheaves."""

    def __init__(self, *, quorum_size: int = 2) -> None:
        self.quorum_size = max(1, int(quorum_size))
        self.quarantined_agents: set[str] = set()
        self._round_seq = 0

    @staticmethod
    def _build_slot_sheaf(agent_signs: Mapping[str, int]) -> tuple[CellularSheaf, dict[str, Fraction]]:
        agents = sorted(agent_signs.keys())
        stalk_dims = {"__consensus__": 1, **{a: 1 for a in agents}}
        edges: list[SheafEdge] = []
        discrepancies: dict[str, Fraction] = {}
        one = ((Fraction(1, 1),),)
        for a in agents:
            eid = f"anchor_{a}"
            edges.append(SheafEdge(eid, "__consensus__", a, one, one))
            discrepancies[eid] = Fraction(int(agent_signs[a]), 1)
        if len(agents) >= 2:
            for i in range(len(agents)):
                u = agents[i]
                v = agents[(i + 1) % len(agents)]
                if u == v:
                    continue
                eid = f"cycle_{u}_{v}"
                edges.append(SheafEdge(eid, u, v, one, one))
                discrepancies[eid] = Fraction(0, 1)
        return CellularSheaf(stalk_dims, edges), discrepancies

    def resolve_round(self, claims: Sequence[SwarmClaim]) -> dict[str, Any]:
        """Run one polyphonic swarm consensus round with equivocation detection & leave-one-out localization."""
        self._round_seq += 1
        by_slot: dict[tuple[str, str, str], list[tuple[str, int, str]]] = {}
        for c in claims:
            if c.agent_id in self.quarantined_agents:
                continue
            prop = TypedProp(
                s=MeaningSpace._norm(c.subject),
                rel=MeaningSpace._norm(c.relation),
                o=MeaningSpace._norm(c.obj),
                polarity="NEG" if c.polarity == "NEG" else "POS",
            )
            slot, sgn = SheafTruthAuditor._canonical_slot(prop)
            by_slot.setdefault(slot, []).append((c.agent_id, sgn, c.context_id))

        admitted: list[dict[str, Any]] = []
        context_splits: list[dict[str, Any]] = []
        newly_quarantined: set[str] = set()
        rup_cert_digests: list[str] = []

        for slot in sorted(by_slot.keys()):
            entries = by_slot[slot]
            # Step 1: Detect same-agent equivocation BEFORE collapsing by agent_id
            per_agent_signs: dict[str, set[int]] = {}
            per_agent_ctx: dict[str, str] = {}
            for aid, sgn, ctx in entries:
                per_agent_signs.setdefault(aid, set()).add(sgn)
                per_agent_ctx[aid] = ctx
            equivocators = sorted(aid for aid, sgns in per_agent_signs.items() if len(sgns) > 1)
            for eq in equivocators:
                newly_quarantined.add(eq)
                self.quarantined_agents.add(eq)

            clean_signs = {
                aid: next(iter(sgns))
                for aid, sgns in per_agent_signs.items()
                if aid not in newly_quarantined and len(sgns) == 1
            }
            if not clean_signs:
                continue

            sheaf, disc = self._build_slot_sheaf(clean_signs)
            res = sheaf.resolve(disc)
            if res.consistent:
                consensus_sign = next(iter(clean_signs.values()))
                if len(clean_signs) >= self.quorum_size:
                    admitted.append(
                        {
                            "slot": list(slot),
                            "sign": consensus_sign,
                            "quorum_agents": sorted(clean_signs.keys()),
                            "action": "ADMIT",
                        }
                    )
                continue

            # Step 2: Sheaf H^1 > 0 -> emit RUP certificate & run leave-one-out localization
            cert = PSLMRupProofEngine.certify_sheaf_h1_conflict(
                slot,
                clean_signs,
                sheaf_bundle_digest=str(res.bundle.get("bundle_digest", "")),
            )
            rup_cert_digests.append(cert["cert_digest"])

            unique_contexts = {per_agent_ctx[a] for a in clean_signs}
            culprits: list[str] = []
            for cand_agent in sorted(clean_signs.keys()):
                sub_signs = {a: s for a, s in clean_signs.items() if a != cand_agent}
                if len(sub_signs) < 2:
                    continue
                sub_sheaf, sub_disc = self._build_slot_sheaf(sub_signs)
                if sub_sheaf.resolve(sub_disc).consistent:
                    culprits.append(cand_agent)

            if len(culprits) == 1 and len(clean_signs) >= 3:
                # Unique Byzantine outlier identified via leave-one-out sub-sheaf consistency
                byz = culprits[0]
                newly_quarantined.add(byz)
                self.quarantined_agents.add(byz)
                honest = {a: s for a, s in clean_signs.items() if a != byz}
                if len(honest) >= self.quorum_size:
                    admitted.append(
                        {
                            "slot": list(slot),
                            "sign": next(iter(honest.values())),
                            "quorum_agents": sorted(honest.keys()),
                            "quarantined_byzantine": byz,
                            "action": "BYZANTINE_QUARANTINE",
                        }
                    )
            elif len(unique_contexts) > 1:
                context_splits.append(
                    {
                        "slot": list(slot),
                        "contexts": sorted(unique_contexts),
                        "action": "CONTEXT_SURGERY",
                        "inconsistent_edges": list(res.inconsistent_edge_ids),
                    }
                )
            else:
                # Symmetric split (anti-framing: do not arbitrarily blame one agent when beta_1 >= 2 or 1v1 tie)
                context_splits.append(
                    {
                        "slot": list(slot),
                        "contexts": sorted(unique_contexts),
                        "action": "REFUSED_AMBIGUOUS_SPLIT",
                        "inconsistent_edges": list(res.inconsistent_edge_ids),
                    }
                )

        return _seal(
            SWARM_ROUND_SCHEMA,
            {
                "schema": SWARM_ROUND_SCHEMA,
                "round_seq": self._round_seq,
                "claims_in": len(claims),
                "admitted_count": len(admitted),
                "context_split_count": len(context_splits),
                "newly_quarantined": sorted(newly_quarantined),
                "total_quarantined": sorted(self.quarantined_agents),
                "admitted": admitted,
                "splits": context_splits,
                "rup_cert_digests": rup_cert_digests,
            },
        )


# =============================================================================
# 3. Intention-Driven Action-Sufficient Pre-Fetch Reframing (`vl.perception`)
# =============================================================================


class IntentionPSLMReframer:
    """Compiles a high-level goal into an action-sufficient quotient projection BEFORE fetching bytes."""

    @staticmethod
    def _extract_features(url: str, target_terms: set[str]) -> dict[str, Any]:
        low = url.lower()
        host = low.split("://", 1)[-1].split("/", 1)[0]
        path = low.split("://", 1)[-1].split("/", 1)[1] if "/" in low.split("://", 1)[-1] else ""
        tokens = {t for t in path.replace("-", "/").replace("_", "/").replace(".", "/").split("/") if len(t) >= 3}
        overlap = len(tokens & target_terms)
        return {
            "host": host,
            "has_target_token": 1 if overlap > 0 else 0,
            "overlap_bucket": min(overlap, 2),
            "is_index": 1 if (not path or path.endswith("index.html")) else 0,
            "path_len_bucket": 0 if len(path) < 24 else 1,
        }

    @classmethod
    def reframe_frontier(
        cls,
        candidate_urls: Sequence[str],
        target_query: str,
        *,
        initial_fields: Sequence[str] = ("has_target_token",),
        allow_cegar_refine: bool = True,
    ) -> dict[str, Any]:
        """Audit whether `initial_fields` is action-sufficient; prune irrelevant URLs or return collision witness."""
        target_terms = {
            MeaningSpace._norm(tok)
            for tok in target_query.replace("_", " ").split()
            if len(tok) >= 3
        }
        urls = list(dict.fromkeys(str(u) for u in candidate_urls))
        feats = {u: cls._extract_features(u, target_terms) for u in urls}

        def valid_actions(u: str) -> tuple[str, ...]:
            f = feats[u]
            if f["has_target_token"] > 0 or f["is_index"] == 1:
                return ("FETCH",)
            return ("SKIP_PRUNED",)

        def target_fn(u: str) -> str:
            return valid_actions(u)[0]

        all_fields = ("has_target_token", "is_index", "overlap_bucket", "host", "path_len_bucket")
        active_fields = list(initial_fields)
        refinement_steps = 0
        collision_witness: dict[str, Any] | None = None

        while True:
            def observe_fn(u: str) -> tuple[Any, ...]:
                return tuple(feats[u][k] for k in active_fields)

            ff = check_fiber_factorization(urls, observe_fn, target_fn)
            asf = check_action_sufficiency(urls, observe_fn, valid_actions)

            if ff["sufficient"] and asf["sufficient"]:
                policy = asf["policy"]
                retained = [u for u in urls if policy[observe_fn(u)] == "FETCH"]
                pruned = [u for u in urls if policy[observe_fn(u)] == "SKIP_PRUNED"]
                return _seal(
                    REFRAME_SCHEMA,
                    {
                        "schema": REFRAME_SCHEMA,
                        "status": "CERTIFIED_ACTION_SUFFICIENT",
                        "target_query": target_query,
                        "intended_fields": active_fields,
                        "refinement_steps": refinement_steps,
                        "fiber_count": int(asf["fiber_count"]),
                        "retained_urls": retained,
                        "pruned_urls": pruned,
                        "pruned_count": len(pruned),
                        "retained_count": len(retained),
                        "collision_witness": collision_witness,
                    },
                )

            ce = ff.get("counterexample")
            collision_witness = {
                "failing_observation": list(asf["failing_observation"]) if asf.get("failing_observation") is not None else None,
                "conflicting_states": list(asf.get("conflicting_states", ())),
                "state_a": ce["state_a"] if ce else None,
                "state_b": ce["state_b"] if ce else None,
                "target_a": ce["target_a"] if ce else None,
                "target_b": ce["target_b"] if ce else None,
            }
            if not allow_cegar_refine or ce is None:
                return _seal(
                    REFRAME_SCHEMA,
                    {
                        "schema": REFRAME_SCHEMA,
                        "status": "REFUSED_LOSSY_COLLISION",
                        "target_query": target_query,
                        "intended_fields": active_fields,
                        "refinement_steps": refinement_steps,
                        "fiber_count": int(asf["fiber_count"]),
                        "retained_urls": urls,
                        "pruned_urls": [],
                        "pruned_count": 0,
                        "retained_count": len(urls),
                        "collision_witness": collision_witness,
                    },
                )

            sa, sb = ce["state_a"], ce["state_b"]
            sep = next((f for f in all_fields if f not in active_fields and feats[sa][f] != feats[sb][f]), None)
            if sep is None:
                return _seal(
                    REFRAME_SCHEMA,
                    {
                        "schema": REFRAME_SCHEMA,
                        "status": "REFUSED_LOSSY_COLLISION",
                        "target_query": target_query,
                        "intended_fields": active_fields,
                        "refinement_steps": refinement_steps,
                        "fiber_count": int(asf["fiber_count"]),
                        "retained_urls": urls,
                        "pruned_urls": [],
                        "pruned_count": 0,
                        "retained_count": len(urls),
                        "collision_witness": collision_witness,
                    },
                )
            active_fields.append(sep)
            refinement_steps += 1


# =============================================================================
# 4. Exact-Q Hankel Regime-Shift & Drift Detector (`vl.hankel`)
# =============================================================================


class PSLMHankelDynamicsMonitor:
    """Learns an exact-Q Hankel predictive law over PSLM observation event streams and detects drift."""

    @staticmethod
    def fit_and_audit_regime(
        alphabet: Sequence[str],
        baseline_probe: Mapping[str, int | Fraction],
        live_observations: Mapping[str, int | Fraction],
        *,
        max_depth: int = 3,
        max_rank: int = 6,
    ) -> dict[str, Any]:
        """Fit exact-Q Hankel law from `baseline_probe` and compute exact residuals on `live_observations`."""
        def _probe_fn(w: str) -> Fraction:
            val = baseline_probe.get(w, 0)
            return val if isinstance(val, Fraction) else Fraction(int(val), 1)

        law: HankelPredictiveLaw = learn_hankel_predictive_law(
            tuple(alphabet),
            _probe_fn,
            max_depth=max_depth,
            max_rank=max_rank,
        )
        drifted_words: list[dict[str, Any]] = []
        exact_matches = 0
        for w in sorted(live_observations.keys()):
            obs = live_observations[w]
            obs_q = obs if isinstance(obs, Fraction) else Fraction(int(obs), 1)
            pred_q = law.predict(w)
            if obs_q == pred_q:
                exact_matches += 1
            else:
                diff = obs_q - pred_q
                drifted_words.append(
                    {
                        "word": w,
                        "predicted_q": f"{pred_q.numerator}/{pred_q.denominator}",
                        "observed_q": f"{obs_q.numerator}/{obs_q.denominator}",
                        "residual_q": f"{diff.numerator}/{diff.denominator}",
                    }
                )
        return _seal(
            HANKEL_DYNAMICS_SCHEMA,
            {
                "schema": HANKEL_DYNAMICS_SCHEMA,
                "alphabet": list(law.alphabet),
                "hankel_rank": int(law.rank),
                "probes_used": int(law.probes_used),
                "law_digest": law.law_digest,
                "live_words_checked": len(live_observations),
                "exact_matches": exact_matches,
                "drift_count": len(drifted_words),
                "regime_shift_detected": 1 if drifted_words else 0,
                "drifted_words": drifted_words,
            },
        )

    @staticmethod
    def evaluate_koopman_hankel_regime(
        *,
        epoch: int,
        alphabet: Sequence[str],
        baseline_probe: Mapping[str, int | Fraction],
        live_probe: Mapping[str, int | Fraction],
        frontier_words: Sequence[str],
        pfg_args: tuple[int, Sequence[Sequence[int]], Sequence[int]] | None = None,
        carleman_lift: FiniteFieldPolynomialLift | None = None,
        carleman_state: tuple[int, int] | None = None,
        carleman_ticks: int = 0,
        max_depth: int = 3,
        max_hankel_rank: int = 8,
        max_pfg_rank: int = 32,
    ) -> dict[str, Any]:
        """Unified 3-action Koopman/Carleman + Hankel regime controller (`HOLD` | `EXPAND_BASIS` | `REFORAGE`)."""
        def _base_fn(w: str) -> Fraction:
            val = baseline_probe.get(w, 0)
            return val if isinstance(val, Fraction) else Fraction(int(val), 1)

        def _live_fn(w: str) -> Fraction:
            val = live_probe.get(w, baseline_probe.get(w, 0))
            return val if isinstance(val, Fraction) else Fraction(int(val), 1)

        base_law = learn_hankel_predictive_law(
            tuple(alphabet), _base_fn, max_depth=max_depth, max_rank=max_hankel_rank
        )
        r0 = int(base_law.rank)
        r1: int | None = r0
        reasons: list[str] = []
        hankel_failed = False
        counterexamples = base_law.verify_on_words(_live_fn, frontier_words)
        active_law = base_law
        if counterexamples:
            try:
                expanded = learn_hankel_predictive_law(
                    tuple(alphabet),
                    _live_fn,
                    max_depth=max_depth,
                    max_rank=max_hankel_rank,
                    counterexamples=tuple(counterexamples),
                )
                active_law = expanded
                r1 = int(expanded.rank)
                if r1 > r0:
                    reasons.append(f"hankel_cut_rank_jump:{r0}->{r1}")
            except HankelLawError as exc:
                r1 = None
                hankel_failed = True
                reasons.append(f"hankel_rank_overflow:{exc}")

        koopman_rank: int | None = None
        koopman_failed = False
        if pfg_args is not None:
            width, op_anf, obs_anf = pfg_args
            try:
                flow = ObservablePolynomialFlow.construct(width, op_anf, obs_anf, max_rank=max_pfg_rank)
                koopman_rank = int(flow.rank)
            except NonlinearLiftRefused as exc:
                koopman_failed = True
                reasons.append(f"pfg001_rank_refused:{exc}")

        carleman_edges: int | None = None
        carleman_failed = False
        if carleman_lift is not None and carleman_state is not None:
            carleman_edges = int(carleman_lift.verified_edges)
            try:
                carleman_lift.navigate(carleman_state[0], carleman_state[1], carleman_ticks)
            except NonlinearLiftRefused as exc:
                carleman_failed = True
                reasons.append(f"carleman_variety_break:{exc}")

        if hankel_failed or koopman_failed or carleman_failed:
            action = "REFORAGE"
        elif counterexamples and r1 is not None and r1 > r0:
            action = "EXPAND_BASIS"
        elif counterexamples:
            action = "REFORAGE"
            reasons.append("counterexample_without_rank_gain")
        else:
            action = "HOLD"

        return _seal(
            REGIME_SHIFT_SCHEMA,
            {
                "schema": REGIME_SHIFT_SCHEMA,
                "epoch": int(epoch),
                "action": action,
                "reasons": reasons,
                "hankel_rank_before": r0,
                "hankel_rank_after": r1,
                "counterexample_count": len(counterexamples),
                "koopman_rank": koopman_rank,
                "carleman_verified_edges": carleman_edges,
                "law_digest": active_law.law_digest,
            },
        )


# =============================================================================
# 5. Deterministic Q16 Fixed-Point Silicon Lowering (`int32`, scale 2^16)
# =============================================================================


class PSLMQ16Lowerer:
    """Lowers `InMotionPSLM` spectral embeddings & Horn truth vectors to deterministic Q16 int32 tensors."""

    Q16_SCALE = 1 << 16  # 65536
    MODE1_SAFE_CLAMP = 268_435_455  # floor(sqrt((2^63 - 1) / 128)) for overflow-free i64 unshifted sum

    @classmethod
    def lower_manifold(cls, pslm: InMotionPSLM) -> dict[str, Any]:
        """Quantize `pslm.manifold.emb` into deterministic Q16 signed int32 arrays with SHA-256 parity."""
        entities = sorted(pslm.manifold.entities)
        dim = int(pslm.manifold.dim)
        flat_q16 = array("i")
        entity_norms_q16: dict[str, int] = {}

        for ent in entities:
            vec = pslm.manifold.emb.get(ent)
            row_sq = 0
            for j in range(dim):
                val = float(vec[j]) if vec is not None and j < len(vec) else 0.0
                q = int(round(val * cls.Q16_SCALE))
                # Saturate to overflow-safe signed int32 range
                q = max(-cls.MODE1_SAFE_CLAMP, min(cls.MODE1_SAFE_CLAMP, q))
                flat_q16.append(q)
                row_sq += (q * q) >> 16
            entity_norms_q16[ent] = row_sq

        raw_bytes = flat_q16.tobytes()
        return _seal(
            Q16_BUNDLE_SCHEMA,
            {
                "schema": Q16_BUNDLE_SCHEMA,
                "q16_scale": cls.Q16_SCALE,
                "entity_count": len(entities),
                "manifold_dim": dim,
                "total_int32_elems": len(flat_q16),
                "buffer_bytes": len(raw_bytes),
                "buffer_sha256": sha256_hex(raw_bytes),
                "entities": entities,
                "entity_l2_sq_q16": entity_norms_q16,
            },
        )

    @classmethod
    def dot_q16(cls, a: Sequence[int], b: Sequence[int], *, mode: int = 0) -> int:
        """Exact Q16 fixed-point inner product.

        mode=0: per-term arithmetic right shift `sum((x * y) >> 16)` (0-LSB Python/Rust/Verilog parity).
        mode=1: unshifted i64 accumulator with single final RTN shift `(acc + 32768) >> 16` (<= 0.5 LSB drift).
        """
        if len(a) != len(b):
            raise ValueError("Q16 vectors must have identical length.")
        if mode == 0:
            acc = 0
            for x, y in zip(a, b):
                acc += (int(x) * int(y)) >> 16
            return acc
        if mode == 1:
            if len(a) > 128:
                raise ValueError("mode=1 unshifted i64 accumulator supports dim <= 128.")
            acc = 0
            for x, y in zip(a, b):
                ix, iy = int(x), int(y)
                if abs(ix) > cls.MODE1_SAFE_CLAMP or abs(iy) > cls.MODE1_SAFE_CLAMP:
                    raise ValueError(f"Q16 operand exceeds mode=1 safe clamp {cls.MODE1_SAFE_CLAMP}.")
                acc += ix * iy
            return (acc + 32768) >> 16
        raise ValueError(f"Unsupported Q16 dot mode {mode!r}; expected 0 or 1.")

    @classmethod
    def emit_verilog_k3_tile(cls, module_name: str = "pslm_k3_q16_tile") -> dict[str, Any]:
        """Emit a deterministic, latch-free Verilog-2001 K3 LUT + Q16 signed arithmetic-shift MAC tile."""
        verilog_src = "\n".join(
            [
                f"module {module_name} (",
                "    input  wire [1:0]  k3_op,",
                "    input  wire [1:0]  k3_a,",
                "    input  wire [1:0]  k3_b,",
                "    output reg  [1:0]  k3_y,",
                "    input  wire signed [31:0] q16_a,",
                "    input  wire signed [31:0] q16_b,",
                "    input  wire signed [47:0] acc_in,",
                "    output wire signed [47:0] acc_out",
                ");",
                "    wire signed [63:0] prod64;",
                "    wire signed [47:0] term_q16;",
                "    assign prod64 = q16_a * q16_b;",
                "    assign term_q16 = prod64 >>> 16;",
                "    assign acc_out = acc_in + term_q16;",
                "    always @(*) begin",
                "        k3_y = 2'b11;",
                "        if (k3_a <= 2'd2 && (k3_op == 2'd0 || k3_b <= 2'd2)) begin",
                "            case (k3_op)",
                "                2'd0: k3_y = 2'd2 - k3_a;",
                "                2'd1: k3_y = (k3_a < k3_b) ? k3_a : k3_b;",
                "                2'd2: k3_y = (k3_a > k3_b) ? k3_a : k3_b;",
                "                default: k3_y = 2'b11;",
                "            endcase",
                "        end",
                "    end",
                "endmodule",
                "",
            ]
        )
        raw = verilog_src.encode("utf-8")
        return _seal(
            VERILOG_TILE_SCHEMA,
            {
                "schema": VERILOG_TILE_SCHEMA,
                "module_name": module_name,
                "q16_scale": cls.Q16_SCALE,
                "byte_length": len(raw),
                "verilog_sha256": sha256_hex(raw),
                "verilog_source": verilog_src,
            },
        )


# =============================================================================
# 6. Crash-Safe Persistent Workbench Bridge (`vl.session.VLWorkbenchSession`)
# =============================================================================


class PSLMWorkbenchBridge:
    """Binds `InMotionPSLM` snapshots & provenance implications into a crash-safe `VLWorkbenchSession`."""

    def __init__(self, session_dir: str | Path, *, session_id: str = "pslm-workbench") -> None:
        self.session_dir = Path(session_dir)
        self.session_id = session_id
        self.session = VLWorkbenchSession.open(self.session_dir, session_id=session_id)

    def commit_pslm_checkpoint(self, pslm: InMotionPSLM, *, key: str = "latest") -> dict[str, Any]:
        """Persist `InMotionPSLM` snapshot via 3-phase idempotent operation + seal `VLWorkbenchSession`."""
        receipt = pslm.emit_receipt(status="OK")
        if not verify_pslm_motion_receipt(receipt):
            raise ValueError("Refusing to checkpoint unverified vl.pslm-motion.v1 receipt.")

        snap = PSLMCapsuleCodec.export_snapshot(pslm)
        snap_bytes = canonical_bytes(snap)
        snap_digest = sha256_hex(snap_bytes)

        # Record PSLM Horn axioms as SGL-001 session implications keyed by source pin digest
        recorded_edges = 0
        for triple in sorted(pslm.horn.axioms):
            pins = pslm.pins_for_triple(triple)
            pin_dg = pins[0].payload_sha256 if pins else snap_digest
            self.session.record_implication(
                pin_dg,
                f"{triple[0]}:{triple[1]}",
                triple[2],
                proof_digest=receipt["receipt_digest"],
            )
            recorded_edges += 1

        op_state, _payload, replayed = self.session.execute_idempotent(
            "pslm.snapshot",
            f"{key}:{receipt['seq']}:{snap_digest[:16]}",
            lambda: snap_bytes,
            descriptor={
                "snapshot_digest": snap_digest,
                "receipt_digest": receipt["receipt_digest"],
                "seq": int(receipt["seq"]),
            },
            publish=True,
        )
        cp = self.session.checkpoint()
        return _seal(
            WORKBENCH_CHECKPOINT_SCHEMA,
            {
                "schema": WORKBENCH_CHECKPOINT_SCHEMA,
                "session_id": self.session_id,
                "operation_id": str(op_state.operation_id),
                "replayed": 1 if replayed else 0,
                "snapshot_digest": snap_digest,
                "pslm_receipt_digest": receipt["receipt_digest"],
                "implication_edges_recorded": recorded_edges,
                "lineage_generation": int(cp.get("lineage_generation", 0)),
                "journal_frame_count": int(cp.get("journal_frame_count", 0)),
            },
        )

    def restore_from_operation(self, operation_id: str) -> InMotionPSLM:
        """Restore `InMotionPSLM` deterministically from a committed `VLWorkbenchSession` artifact."""
        raw = self.session.read_committed_result(operation_id)
        snap = json.loads(raw.decode("utf-8"))
        return PSLMCapsuleCodec.restore_snapshot(snap)

    def propagate_source_drift(self, pslm: InMotionPSLM, source_pin_digest: str, drifted_url: str) -> dict[str, Any]:
        """Propagate a `RevisionPin` drift invalidation simultaneously to `VLWorkbenchSession` and `InMotionPSLM`."""
        invalidated_edges = int(
            self.session.invalidate_implications(source_pin_digest, reason="pslm_revision_pin_drift")
        )
        drifted_pids = pslm.provenance.mark_url_drifted(drifted_url)
        pslm._stats["drift_rejections"] = int(pslm._stats.get("drift_rejections", 0)) + 1
        return {
            "source_pin_digest": source_pin_digest,
            "drifted_url": drifted_url,
            "session_implications_invalidated": invalidated_edges,
            "pslm_drifted_pin_count": len(drifted_pids),
            "pslm_drift_rejections": int(pslm._stats["drift_rejections"]),
        }

    def close(self) -> None:
        self.session.close()


# =============================================================================
# 7. Self-Compounding In-Motion PSLM Loop (`vl.pslm-compounding-tick.v1`)
# =============================================================================


class SelfCompoundingPSLMLoop:
    """Continuous observe -> audit -> lift -> anti-forgetting gate -> checkpoint/rollback loop."""

    MRL_LADDER: tuple[int, ...] = (12, 32, 128)

    def __init__(
        self,
        pslm: InMotionPSLM,
        bridge: PSLMWorkbenchBridge,
        *,
        anchor_triples: Sequence[tuple[str, str, str]] = (),
    ) -> None:
        self.pslm = pslm
        self.bridge = bridge
        self.anchor_triples: list[tuple[str, str, str]] = list(anchor_triples)
        self._tick = 0
        self._last_op_id: str | None = None

    def _snapshot_anchor_truths(self) -> dict[tuple[str, str, str], K3]:
        out: dict[tuple[str, str, str], K3] = {}
        for s, r, o in self.anchor_triples:
            t, _ = self.pslm.query_k3(s, r, o)
            out[(s, r, o)] = t
        return out

    def step(
        self,
        *,
        source_url: str,
        raw_bytes: bytes,
        swarm_claims: Sequence[SwarmClaim] = (),
        trigger_mrl_lift: bool = False,
    ) -> dict[str, Any]:
        """Execute one bounded self-compounding tick with monotonic anti-forgetting & automatic rollback."""
        self._tick += 1
        pre_snapshot = PSLMCapsuleCodec.export_snapshot(self.pslm)
        pre_truths = self._snapshot_anchor_truths()

        swarm_receipt: dict[str, Any] | None = None
        if swarm_claims:
            swarm = PolyphonicPSLMSwarm(quorum_size=2)
            swarm_receipt = swarm.resolve_round(swarm_claims)

        ingest_res = self.pslm.ingest_payload(source_url, raw_bytes)

        lifted_to_dim: int | None = None
        cur_dim = int(self.pslm.manifold.dim)
        if trigger_mrl_lift and cur_dim < self.MRL_LADDER[-1]:
            next_dim = next((d for d in self.MRL_LADDER if d > cur_dim), self.MRL_LADDER[-1])
            if hasattr(self.pslm.manifold, "lift_dim"):
                self.pslm.manifold.lift_dim(next_dim)
            else:
                self.pslm.manifold.dim = next_dim
            lifted_to_dim = int(self.pslm.manifold.dim)

        regressions = 0
        realizer = ProvenanceGroundedRealizer(self.pslm)
        for triple, prev_k3 in pre_truths.items():
            if prev_k3 == K3.UNKNOWN:
                continue
            ans = realizer.answer_triple(*triple)
            if ans.truth != prev_k3:
                regressions += 1

        if regressions > 0:
            self.pslm = PSLMCapsuleCodec.restore_snapshot(pre_snapshot)
            return _seal(
                COMPOUNDING_TICK_SCHEMA,
                {
                    "schema": COMPOUNDING_TICK_SCHEMA,
                    "tick": self._tick,
                    "status": "ROLLED_BACK_REGRESSION",
                    "regressions": regressions,
                    "axioms_admitted": 0,
                    "lifted_to_dim": None,
                    "checkpoint_operation_id": self._last_op_id,
                    "swarm_quarantined_count": len(swarm_receipt["newly_quarantined"]) if swarm_receipt else 0,
                },
            )

        cp = self.bridge.commit_pslm_checkpoint(self.pslm, key=f"tick_{self._tick}")
        self._last_op_id = cp["operation_id"]
        q16 = PSLMQ16Lowerer.lower_manifold(self.pslm)
        return _seal(
            COMPOUNDING_TICK_SCHEMA,
            {
                "schema": COMPOUNDING_TICK_SCHEMA,
                "tick": self._tick,
                "status": "COMMITTED",
                "regressions": 0,
                "axioms_admitted": int(ingest_res.get("admitted", 0)),
                "lifted_to_dim": lifted_to_dim,
                "manifold_dim": int(self.pslm.manifold.dim),
                "q16_buffer_sha256": q16["buffer_sha256"],
                "checkpoint_operation_id": cp["operation_id"],
                "swarm_quarantined_count": len(swarm_receipt["newly_quarantined"]) if swarm_receipt else 0,
            },
        )


# =============================================================================
# 8. PSLM-Guided Cohomological Weight Surgery Bridge (`vl.pslm-surgery-batch.v1`)
# =============================================================================


class PSLMCohomologicalSurgeryBridge:
    """Builds certified K3.TRUE / K3.FALSE contrastive surgery batches & reversible rollback digests."""

    @staticmethod
    def _is_horn_contradicted(pslm: InMotionPSLM, triple: tuple[str, str, str]) -> bool:
        s, r, o = triple
        derived = pslm.horn.derived
        for a, b in MeaningSpace.MUTEX:
            if r == a and (s, b, o) in derived:
                return True
        if r == "is_a":
            for a, b in MeaningSpace.OPPOSITES:
                if o == a and (s, "is_a", b) in derived:
                    return True
        if r == "causes" and (o, "causes", s) in derived:
            return True
        return False

    @classmethod
    def build_contrastive_batch(
        cls,
        pslm: InMotionPSLM,
        candidate_triples: Sequence[tuple[str, str, str]],
        *,
        quarantined_triples: Sequence[tuple[str, str, str]] = (),
    ) -> dict[str, Any]:
        """Select strictly K3.TRUE positives & K3.FALSE / Horn-contradicted negatives (excluding K3.UNKNOWN & quarantined)."""
        quar_set = {(MeaningSpace._norm(s), MeaningSpace._norm(r), MeaningSpace._norm(o)) for s, r, o in quarantined_triples}
        positives: list[list[str]] = []
        hard_negatives: list[list[str]] = []
        excluded_unknown = 0
        excluded_quarantined = 0

        for s, r, o in candidate_triples:
            t = (MeaningSpace._norm(s), MeaningSpace._norm(r), MeaningSpace._norm(o))
            if t in quar_set:
                excluded_quarantined += 1
                continue
            truth, _ = pslm.query_k3(*t)
            if truth == K3.TRUE:
                positives.append(list(t))
            elif truth == K3.FALSE or cls._is_horn_contradicted(pslm, t):
                hard_negatives.append(list(t))
            else:
                excluded_unknown += 1

        rollback_snap = PSLMCapsuleCodec.export_snapshot(pslm)
        rollback_digest = sha256_hex(canonical_bytes(rollback_snap))
        q16 = PSLMQ16Lowerer.lower_manifold(pslm)
        return _seal(
            SURGERY_BATCH_SCHEMA,
            {
                "schema": SURGERY_BATCH_SCHEMA,
                "positive_count": len(positives),
                "hard_negative_count": len(hard_negatives),
                "excluded_unknown_count": excluded_unknown,
                "excluded_quarantined_count": excluded_quarantined,
                "positives": positives,
                "hard_negatives": hard_negatives,
                "rollback_snapshot_digest": rollback_digest,
                "pre_surgery_q16_sha256": q16["buffer_sha256"],
            },
        )


# =============================================================================
# 9. Zero-Trust WAN Delta Mesh Codec (`vl.pslm-delta.v1`, <= 4096 B envelopes)
# =============================================================================


class PSLMWanDeltaMeshCodec:
    """Compiles bounded (<= 4096 B) zero-float PSLM delta envelopes for arrival-order-invariant WAN merge."""

    MAX_ENVELOPE_BYTES = 4096

    @classmethod
    def encode_delta(
        cls,
        node_id: str,
        epoch: int,
        admitted_triples: Sequence[tuple[str, str, str]],
        *,
        source_pin_sha256: str,
    ) -> dict[str, Any]:
        norm_triples = sorted(
            {
                (MeaningSpace._norm(s), MeaningSpace._norm(r), MeaningSpace._norm(o))
                for s, r, o in admitted_triples
            }
        )
        env = _seal(
            WAN_DELTA_SCHEMA,
            {
                "schema": WAN_DELTA_SCHEMA,
                "node_id": str(node_id),
                "epoch": int(epoch),
                "source_pin_sha256": str(source_pin_sha256),
                "triples": [list(t) for t in norm_triples],
                "triple_count": len(norm_triples),
            },
            digest_key="delta_digest",
        )
        wire_len = len(canonical_bytes(env))
        if wire_len > cls.MAX_ENVELOPE_BYTES:
            raise ValueError(f"WAN delta envelope {wire_len} B exceeds {cls.MAX_ENVELOPE_BYTES} B bound.")
        return env

    @classmethod
    def verify_delta(cls, env: Mapping[str, Any]) -> bool:
        try:
            _assert_zero_float(env)
            if env.get("schema") != WAN_DELTA_SCHEMA:
                return False
            if len(canonical_bytes(env)) > cls.MAX_ENVELOPE_BYTES:
                return False
            pre = {k: v for k, v in env.items() if k != "delta_digest"}
            return domain_digest(WAN_DELTA_SCHEMA, pre) == env.get("delta_digest")
        except Exception:
            return False

    @classmethod
    def merge_deltas(cls, deltas: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Commutative, associative, idempotent merge of verified WAN delta envelopes."""
        merged_triples: set[tuple[str, str, str]] = set()
        verified_digests: set[str] = set()
        for d in deltas:
            if not cls.verify_delta(d):
                raise ValueError("Refusing to merge unverified vl.pslm-delta.v1 envelope.")
            verified_digests.add(str(d["delta_digest"]))
            for t in d["triples"]:
                merged_triples.add((str(t[0]), str(t[1]), str(t[2])))
        ordered = [list(t) for t in sorted(merged_triples)]
        return _seal(
            "vl.pslm-delta-merge.v1",
            {
                "schema": "vl.pslm-delta-merge.v1",
                "delta_count": len(verified_digests),
                "delta_digests": sorted(verified_digests),
                "merged_triple_count": len(ordered),
                "merged_triples": ordered,
            },
        )
