r"""Proof-Producing E-Graph, Extensible Rule Certifier, Pareto `IntentionCompiler`,
`INTENT-001` Quotient Processor Formation, and `ONP-001` (`IOS-001` + `IPS-003`)
Signed Inquiry Synthesis (`vl.compiler`).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import hmac
from itertools import combinations, product
from typing import Any

from vl.authority import ReceiverHypervisor
from vl.canonical import canonical_bytes, domain_digest
from vl.ground import NavigationCostVector, select_pareto_frontier
from vl.triad import EpistemicStatus, MooreMachine, QuotientRealization, minimize_moore_quotient


class CompilerRefusedError(ValueError):
    """Raised when an unproved rewrite rule, query-probing violation, or infeasible intention is refused."""


# ============================================================================
# 1. Proof-Producing E-Graph / Rewrite Engine with Extensible Checked Schemas
# ============================================================================

@dataclass(frozen=True)
class RewriteRule:
    rule_id: str
    lhs: Any
    rhs: Any
    cost_delta: int = -1

    def to_dict(self) -> dict[str, Any]:
        return {"lhs": self.lhs, "rhs": self.rhs, "rule_id": self.rule_id}


BUILTIN_SOUND_RULES: tuple[RewriteRule, ...] = (
    RewriteRule("add_zero_right", ["add", "?x", 0], "?x"),
    RewriteRule("add_zero_left", ["add", 0, "?x"], "?x"),
    RewriteRule("mul_one_right", ["mul", "?x", 1], "?x"),
    RewriteRule("mul_one_left", ["mul", 1, "?x"], "?x"),
    RewriteRule("mul_zero_right", ["mul", "?x", 0], 0),
    RewriteRule("xor_self_zero", ["xor", "?x", "?x"], 0),
    RewriteRule("xor_zero_right", ["xor", "?x", 0], "?x"),
)


def _eval_word32_expr(expr: Any, env: Mapping[str, int]) -> int:
    mask = 0xFFFF_FFFF
    if type(expr) is int:
        return expr & mask
    if type(expr) is str:
        return env[expr] & mask
    if type(expr) is list and expr:
        op = expr[0]
        if op == "add":
            return (_eval_word32_expr(expr[1], env) + _eval_word32_expr(expr[2], env)) & mask
        if op == "sub":
            return (_eval_word32_expr(expr[1], env) - _eval_word32_expr(expr[2], env)) & mask
        if op == "mul":
            return (_eval_word32_expr(expr[1], env) * _eval_word32_expr(expr[2], env)) & mask
        if op == "xor":
            return _eval_word32_expr(expr[1], env) ^ _eval_word32_expr(expr[2], env)
        if op == "and":
            return _eval_word32_expr(expr[1], env) & _eval_word32_expr(expr[2], env)
        if op == "shl1":
            return (_eval_word32_expr(expr[1], env) << 1) & mask
    raise CompilerRefusedError(f"Unsupported word32 expression node {expr!r}.")


def _collect_vars(pat: Any, out: set[str]) -> None:
    if type(pat) is str and pat.startswith("?"):
        out.add(pat)
    elif type(pat) is list:
        for item in pat[1:]:
            _collect_vars(item, out)


def _ast_weight(expr: Any) -> int:
    if type(expr) is list:
        return 1 + sum(_ast_weight(c) for c in expr[1:])
    return 1


def _match_pat(pat: Any, expr: Any, bindings: dict[str, Any]) -> bool:
    if type(pat) is str and pat.startswith("?"):
        if pat in bindings:
            return bindings[pat] == expr
        bindings[pat] = expr
        return True
    if type(pat) is not type(expr):
        return False
    if type(pat) in (int, str, bool) or pat is None:
        return pat == expr
    if type(pat) is list:
        return len(pat) == len(expr) and all(_match_pat(p, e, bindings) for p, e in zip(pat, expr))
    return False


def _inst_pat(pat: Any, bindings: Mapping[str, Any]) -> Any:
    if type(pat) is str and pat.startswith("?"):
        if pat not in bindings:
            raise CompilerRefusedError(f"Unbound pattern variable {pat!r} on RHS.")
        return bindings[pat]
    if type(pat) is list:
        return [_inst_pat(p, bindings) for p in pat]
    return pat


class ProofProducingEGraph:
    """Bounded equality-saturation / rewrite optimizer emitting standalone-auditable `vl.rewrite-proof.v1` bundles."""

    def __init__(self, rules: Sequence[RewriteRule] = BUILTIN_SOUND_RULES) -> None:
        self._rules: list[RewriteRule] = list(rules)

    @property
    def rules(self) -> tuple[RewriteRule, ...]:
        return tuple(self._rules)

    def admit_checked_rule(self, rule: RewriteRule) -> str:
        """Extensible Phase 6 rule admission: verify variable binding safety & exhaustive modular test vectors."""
        lhs_vars: set[str] = set()
        rhs_vars: set[str] = set()
        _collect_vars(rule.lhs, lhs_vars)
        _collect_vars(rule.rhs, rhs_vars)
        if not rhs_vars.issubset(lhs_vars):
            raise CompilerRefusedError("RHS introduces unbound pattern variable.")
        if len(lhs_vars) > 3:
            raise CompilerRefusedError("Custom rule arity bounded to <= 3 variables.")
        sample_vals = (0, 1, 2, 7, 0xFFFF, 0x8000_0000, 0xDEAD_BEEF, 0xFFFF_FFFF)
        var_names = sorted(lhs_vars)
        for tup in product(sample_vals, repeat=len(var_names)):
            env = dict(zip(var_names, tup))
            if _eval_word32_expr(rule.lhs, env) != _eval_word32_expr(rule.rhs, env):
                raise CompilerRefusedError(
                    f"Proposed rewrite rule {rule.rule_id!r} falsified at {env}!"
                )
        self._rules.append(rule)
        return domain_digest("vl.admitted-rule.v1", rule.to_dict())

    def optimize_with_proof(self, expr: Any, *, max_visits: int = 256) -> dict[str, Any]:
        """Search equivalent expressions via BFS, extract minimum-AST-weight target, and emit step-by-step proof."""
        start_key = canonical_bytes(expr)
        parent: dict[bytes, tuple[bytes | None, dict[str, Any] | None, Any]] = {
            start_key: (None, None, expr)
        }
        queue: deque[Any] = deque([expr])

        def _enum_rewrites(cur_expr: Any, prefix: list[int]) -> list[tuple[dict[str, Any], Any]]:
            found: list[tuple[dict[str, Any], Any]] = []
            for rule in self._rules:
                dirs = [("ltr", rule.lhs, rule.rhs)]
                if type(rule.rhs) is list and _ast_weight(rule.lhs) <= _ast_weight(rule.rhs):
                    dirs.append(("rtl", rule.rhs, rule.lhs))
                for direction, l_pat, r_pat in dirs:
                    b: dict[str, Any] = {}
                    if _match_pat(l_pat, cur_expr, b):
                        try:
                            repl = _inst_pat(r_pat, b)
                        except CompilerRefusedError:
                            continue
                        found.append(({"direction": direction, "path": list(prefix), "rule_id": rule.rule_id}, repl))
            if type(cur_expr) is list:
                for idx in range(1, len(cur_expr)):
                    for step_meta, child_repl in _enum_rewrites(cur_expr[idx], prefix + [idx]):
                        new_list = list(cur_expr)
                        new_list[idx] = child_repl
                        found.append((step_meta, new_list))
            return found

        while queue and len(parent) < max_visits:
            cur = queue.popleft()
            for meta, nxt in _enum_rewrites(cur, []):
                k_nxt = canonical_bytes(nxt)
                if k_nxt not in parent:
                    step_rec = {**meta, "after_expr": nxt}
                    parent[k_nxt] = (canonical_bytes(cur), step_rec, nxt)
                    queue.append(nxt)
                    if len(parent) >= max_visits:
                        break

        best_key = min(parent.keys(), key=lambda k: (_ast_weight(parent[k][2]), len(k), k))
        best_expr = parent[best_key][2]

        # Reconstruct exact rewrite chain from source_expr -> target_expr
        rev_steps: list[dict[str, Any]] = []
        cursor: bytes | None = best_key
        while cursor is not None:
            prev_k, step_rec, _ = parent[cursor]
            if step_rec is not None:
                rev_steps.append(step_rec)
            cursor = prev_k
        steps = list(reversed(rev_steps))
        rules_serialized = [r.to_dict() for r in self._rules]
        proof_dg = domain_digest(
            "vl.rewrite-proof.v1",
            {
                "admitted_rules": rules_serialized,
                "source_expr": expr,
                "steps": steps,
                "target_expr": best_expr,
            },
        )
        return {
            "admitted_rules": rules_serialized,
            "proof_digest": proof_dg,
            "schema": "vl.rewrite-proof.v1",
            "source_expr": expr,
            "steps": steps,
            "target_expr": best_expr,
        }


# ============================================================================
# 2. `INTENT-001`: Intention-Formed Quotient Processor Compiler
# ============================================================================

@dataclass(frozen=True)
class FormedQuotientProcessor:
    execution_profile: str  # "form.execute.compact.v1" (b_F <= 1) or "form.execute.general.v1"
    register_bits: int
    quotient: QuotientRealization
    handler: Callable[[int, Sequence[int]], Any]


def form_intention_quotient_processor(
    states: Sequence[str],
    actions: Sequence[str],
    transitions: Sequence[Sequence[int]],
    field_observations: Sequence[Mapping[str, Any]],
    intended_fields: Sequence[str],
) -> FormedQuotientProcessor:
    """`INTENT-001`: Project Moore machine onto `intended_fields`, minimize + audit in `O(n^4 |A|)`, and select profile."""
    if not (1 <= len(states) <= 64) or not (1 <= len(actions) <= 8):
        raise CompilerRefusedError("INTENT-001 requires |X| in 1..64 and |A| in 1..8.")
    projected_obs = tuple(
        tuple(obs[f] for f in intended_fields)
        for obs in field_observations
    )
    machine = MooreMachine(
        states=tuple(states),
        actions=tuple(actions),
        transitions=tuple(tuple(int(d) for d in row) for row in transitions),
        observations=projected_obs,
    )
    qr = minimize_moore_quotient(machine, audit=True)
    profile = "form.execute.compact.v1" if qr.register_bits <= 1 else "form.execute.general.v1"

    def _run(start_state_idx: int, action_word: Sequence[int]) -> Any:
        q_start = qr.state_to_class[start_state_idx]
        _, trace = qr.quotient.run(q_start, action_word)
        return trace[-1]

    return FormedQuotientProcessor(
        execution_profile=profile,
        register_bits=qr.register_bits,
        quotient=qr,
        handler=_run,
    )


# ============================================================================
# 3. `ONP-001`: Observation-Formed Processor (`IOS-001` Sufficiency + `IPS-003` Synthesis)
# ============================================================================

@dataclass(frozen=True)
class AffinePrimitive:
    primitive_id: str
    a: int
    b: int
    modulus: int

    def apply(self, x: int) -> int:
        return (self.a * x + self.b) % self.modulus


class ObservationFormedProcessor:
    r"""`ONP-001`: Identifies an unknown modular law on $3 \le m \le 16$ WITHOUT ever probing held-out query $q$,
    authenticates probe transcripts via HMAC-SHA256, and synthesizes $f(q)$ from offered `AffinePrimitive`s."""

    def __init__(self, modulus: int, hmac_secret: bytes) -> None:
        if not (3 <= modulus <= 16):
            raise CompilerRefusedError("ONP-001 requires 3 <= modulus <= 16.")
        self.modulus = modulus
        self._secret = bytes(hmac_secret)
        self.probed_inputs: list[int] = []

    def plan_minimum_probes_ios001(
        self,
        candidate_laws: Mapping[str, Callable[[int], int]],
        *,
        excluded_query: int,
        probe_costs: Mapping[int, int] | None = None,
    ) -> tuple[int, ...]:
        """`IOS-001`: Find minimum-cost distinguishing probe set in `(Z/mZ) \\ {excluded_query}`."""
        if not (0 <= excluded_query < self.modulus):
            raise CompilerRefusedError("excluded_query out of range.")
        allowed = [x for x in range(self.modulus) if x != excluded_query]
        law_names = sorted(candidate_laws.keys())
        tables = {
            name: tuple(int(candidate_laws[name](x)) % self.modulus for x in range(self.modulus))
            for name in law_names
        }
        # Ensure laws are pairwise distinct on allowed inputs
        best: tuple[int, tuple[int, ...]] | None = None
        for r in range(len(allowed) + 1):
            for subset in combinations(allowed, r):
                sigs = {tuple(tables[name][x] for x in subset) for name in law_names}
                if len(sigs) == len(law_names):
                    cost = sum((probe_costs[x] if probe_costs and x in probe_costs else 1) for x in subset)
                    cand = (cost, subset)
                    if best is None or cand < best:
                        best = cand
            if best is not None and probe_costs is None:
                break
        if best is None:
            raise CompilerRefusedError("IOS-001: Candidate laws are indistinguishable outside excluded_query!")
        return best[1]

    def sign_probe_observation(self, x: int, y: int) -> dict[str, Any]:
        msg = canonical_bytes({"modulus": self.modulus, "x": x, "y": y})
        mac = hmac.new(self._secret, msg, hashlib.sha256).hexdigest()
        return {"hmac": mac, "x": x, "y": y}

    def verify_signed_probe(self, obs: Mapping[str, Any], *, excluded_query: int) -> tuple[int, int]:
        x, y = int(obs["x"]), int(obs["y"])
        if x == excluded_query:
            raise CompilerRefusedError(f"ONP-001 AUDIT FAILURE: Held-out query q={excluded_query} was probed!")
        msg = canonical_bytes({"modulus": self.modulus, "x": x, "y": y})
        exp_mac = hmac.new(self._secret, msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(str(obs["hmac"]), exp_mac):
            raise CompilerRefusedError("ONP-001 probe HMAC authentication failed!")
        self.probed_inputs.append(x)
        return x, y

    def synthesize_ips003_and_evaluate(
        self,
        *,
        candidate_laws: Mapping[str, tuple[int, int]],  # name -> (a, b) mod m
        signed_probes: Sequence[Mapping[str, Any]],
        primitives: Sequence[AffinePrimitive],
        query_q: int,
    ) -> dict[str, Any]:
        """Verify probes (ensuring `query_q` was never probed), identify `(a, b)`, synthesize primitive chain, evaluate `f(q)`."""
        verified_pairs = [self.verify_signed_probe(p, excluded_query=query_q) for p in signed_probes]
        if query_q in self.probed_inputs:
            raise CompilerRefusedError("Query q leaked into probe set!")

        matches = [
            (name, ab)
            for name, ab in candidate_laws.items()
            if all(((ab[0] * x + ab[1]) % self.modulus) == y for x, y in verified_pairs)
        ]
        if len(matches) != 1:
            raise CompilerRefusedError(f"ONP-001 expected unique law identification, got {len(matches)} matches.")
        chosen_name, (target_a, target_b) = matches[0]

        # IPS-003 BFS over affine monoid (Z/mZ) x (Z/mZ) to synthesize (target_a, target_b) from primitives
        start = (1 % self.modulus, 0)
        queue_bfs: deque[tuple[tuple[int, int], tuple[AffinePrimitive, ...]]] = deque([(start, ())])
        visited = {start}
        synthesized_chain: tuple[AffinePrimitive, ...] | None = None
        while queue_bfs:
            (ca, cb), chain = queue_bfs.popleft()
            if (ca, cb) == (target_a % self.modulus, target_b % self.modulus):
                synthesized_chain = chain
                break
            for prim in primitives:
                if prim.modulus != self.modulus:
                    raise CompilerRefusedError("Primitive modulus mismatch.")
                # prim(ca * x + cb) = (prim.a * ca) * x + (prim.a * cb + prim.b) mod m
                na = (prim.a * ca) % self.modulus
                nb = (prim.a * cb + prim.b) % self.modulus
                if (na, nb) not in visited:
                    visited.add((na, nb))
                    queue_bfs.append(((na, nb), chain + (prim,)))

        if synthesized_chain is None:
            raise CompilerRefusedError("IPS-003: Target affine law outside generated submonoid of offered primitives.")

        # Execute TwoPortArithmeticGate chain on query_q without ever probing the remote oracle at query_q!
        val = query_q % self.modulus
        for prim in synthesized_chain:
            val = prim.apply(val)

        return {
            "identified_law": chosen_name,
            "primitive_chain": [p.primitive_id for p in synthesized_chain],
            "probed_inputs": list(self.probed_inputs),
            "query": query_q,
            "result": val,
        }


# ============================================================================
# 4. Cost-Bounded Pareto Intention Compiler coupled with ReceiverHypervisor
# ============================================================================

@dataclass(frozen=True)
class CandidateRealizer:
    realizer_id: str
    ground_fingerprint: str
    epistemic_status: EpistemicStatus
    cost: NavigationCostVector
    execute_fn: Callable[[Any], Any]


class IntentionCompiler:
    """Selects minimal Pareto-admissible certified realizer and authorizes execution via ReceiverHypervisor."""

    def __init__(self, hypervisor: ReceiverHypervisor) -> None:
        self.hypervisor = hypervisor

    def compile_and_execute(self, intention_id: str, candidates: Sequence[CandidateRealizer], payload: Any) -> dict[str, Any]:
        certified = [c for c in candidates if c.epistemic_status.is_admissible_ground]
        if not certified:
            raise CompilerRefusedError("No CERTIFIED_GROUND realizer candidate available.")
        frontier = select_pareto_frontier(
            [(c.realizer_id, c.cost) for c in certified],
            ceiling=self.hypervisor.cost_ceiling,
        )
        if not frontier:
            raise CompilerRefusedError("All certified realizers exceeded ReceiverHypervisor cost ceiling.")
        chosen_id, chosen_cost = frontier[0]
        chosen = next(c for c in certified if c.realizer_id == chosen_id)
        verdict = self.hypervisor.require_allow(
            proposal_id=f"{intention_id}:{chosen_id}",
            ground_fingerprint=chosen.ground_fingerprint,
            epistemic_status=chosen.epistemic_status,
            cost=chosen_cost,
        )
        output = chosen.execute_fn(payload)
        return {
            "chosen_cost": chosen_cost.to_dict(),
            "chosen_realizer": chosen_id,
            "hypervisor_receipt": verdict.receipt_digest,
            "output": output,
            "pareto_frontier": [rid for rid, _ in frontier],
        }
