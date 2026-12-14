r"""Kleene $\mathcal{K}_3$ three-valued logic, epistemic admission lattice,
Myhill-Nerode / Moore quotient minimization with $O(n^4 |A|)$ audit, and erasure entropy.

Strict Layer 1 of **The Virtual Layer** (`vl.triad`): imports ONLY `vl.canonical` and stdlib.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum, IntEnum
import math
from typing import Any, Sequence

from vl.canonical import domain_digest


class AmbiguousGuardError(RuntimeError):
    """Raised when an indeterminate (`K3.UNKNOWN`) guard is forced to branch."""


class EpistemicAdmissionError(PermissionError):
    """Raised when uncertified (`OBSERVED`/`HYPOTHESIS`/`FITTED`) data claims `CERTIFIED_GROUND`."""


class K3(IntEnum):
    r"""Kleene strong three-valued logic $\mathcal{K}_3 = \{0, 1, 2\}$ where `1` (`UNKNOWN`) never guesses."""

    FALSE = 0
    UNKNOWN = 1
    TRUE = 2

    def __invert__(self) -> "K3":
        return K3(2 - int(self))

    def __and__(self, other: "K3") -> "K3":
        if not isinstance(other, K3):
            return NotImplemented
        return K3(min(int(self), int(other)))

    def __or__(self, other: "K3") -> "K3":
        if not isinstance(other, K3):
            return NotImplemented
        return K3(max(int(self), int(other)))

    def implies(self, other: "K3") -> "K3":
        return (~self) | other

    def require_decided(self, context: str = "guard") -> bool:
        """Convert decided truth value to Python `bool`, trapping on `K3.UNKNOWN`."""
        if self is K3.UNKNOWN:
            raise AmbiguousGuardError(f"Indeterminate K3 guard in {context}: uncertainty never guesses.")
        return self is K3.TRUE

    @staticmethod
    def guard_interval(lo: float, hi: float, tau: float) -> "K3":
        r"""Evaluate `[lo, hi] <= tau` in $\mathcal{K}_3$: TRUE if `hi <= tau`, FALSE if `lo > tau`, else UNKNOWN."""
        if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(tau)) or lo > hi:
            raise ValueError(f"Invalid guard interval [{lo}, {hi}] vs {tau}.")
        if hi <= tau:
            return K3.TRUE
        if lo > tau:
            return K3.FALSE
        return K3.UNKNOWN


VALID_K3_WIRE_STRINGS: frozenset[str] = frozenset({"false", "unknown", "true"})


def k3_to_wire_str(val: K3) -> str:
    """Canonical lowercase wire string for K3 (`false`|`unknown`|`true`), immune to C/Python enum swaps."""
    if val is K3.FALSE:
        return "false"
    if val is K3.UNKNOWN:
        return "unknown"
    if val is K3.TRUE:
        return "true"
    raise ValueError(f"Invalid K3 value: {val!r}")


def k3_from_wire_str(raw: str) -> K3:
    """Parse canonical wire string (`false`|`unknown`|`true`, plus VLD alias `indeterminate`, case-insensitive) into `K3`."""
    if type(raw) is not str:
        raise ValueError(f"K3 wire string must be str, got {type(raw).__name__}.")
    norm = raw.strip().lower()
    if norm == "false":
        return K3.FALSE
    if norm in ("unknown", "indeterminate"):
        return K3.UNKNOWN
    if norm == "true":
        return K3.TRUE
    raise ValueError(
        f"Invalid K3 wire string {raw!r}; expected 'false', 'unknown' (or 'indeterminate'), or 'true'."
    )


def savce_k3_int_to_vl(code: int) -> K3:
    """Convert SAVCE C11 `savce_k3_t` (`FALSE=0, TRUE=1, UNKNOWN=2`) to `vl.triad.K3`
    (`FALSE=0, UNKNOWN=1, TRUE=2`) without swapping TRUE <-> UNKNOWN."""
    if isinstance(code, bool) or not isinstance(code, int):
        raise ValueError(f"SAVCE K3 code must be int (0|1|2), got {code!r}.")
    if code == 0:
        return K3.FALSE
    if code == 1:
        return K3.TRUE
    if code == 2:
        return K3.UNKNOWN
    raise ValueError(f"Invalid SAVCE K3 code {code!r}; expected 0 (FALSE), 1 (TRUE), or 2 (UNKNOWN).")


def vl_k3_to_savce_int(val: K3) -> int:
    """Convert `vl.triad.K3` (`FALSE=0, UNKNOWN=1, TRUE=2`) to SAVCE `savce_k3_t` (`FALSE=0, TRUE=1, UNKNOWN=2`)."""
    if val is K3.FALSE:
        return 0
    if val is K3.TRUE:
        return 1
    if val is K3.UNKNOWN:
        return 2
    raise ValueError(f"Invalid K3 value: {val!r}")


@dataclass(frozen=True)
class OperationalEvidence:
    r"""4-valued evidence `(supported, refuted) \in \mathbb{B}^2` matching `VLMath.Core.OperationalLogic`
    and `VLMath.Core.OperationalLTS.toKleene3WithConflict_injective`:
    $$\Phi(s, r) = (\pi_{\mathcal{K}_3}(s, r),\, s \land r) \in \{\texttt{"false"}, \texttt{"unknown"}, \texttt{"true"}\} \times \mathbb{B}.$$
    """

    supported: bool
    refuted: bool

    def __post_init__(self) -> None:
        if type(self.supported) is not bool or type(self.refuted) is not bool:
            raise ValueError("OperationalEvidence.supported and .refuted must be strict bools.")

    @property
    def is_conflict(self) -> bool:
        return self.supported and self.refuted

    @property
    def is_accepted(self) -> bool:
        return self.supported and not self.refuted

    def to_k3(self) -> K3:
        if self.supported and not self.refuted:
            return K3.TRUE
        if not self.supported and self.refuted:
            return K3.FALSE
        return K3.UNKNOWN

    def to_k3_with_conflict(self) -> tuple[str, bool]:
        """Injective 4-valued wire projection `(k3_status, conflict_h1)`."""
        return k3_to_wire_str(self.to_k3()), self.is_conflict

    def join_knowledge(self, other: "OperationalEvidence") -> "OperationalEvidence":
        r"""Knowledge-order join $\sqcup_k$: componentwise OR (preserves conflict veto)."""
        return OperationalEvidence(
            supported=self.supported or other.supported,
            refuted=self.refuted or other.refuted,
        )

    @classmethod
    def from_k3_with_conflict(cls, k3_status: str | K3, conflict_h1: bool = False) -> "OperationalEvidence":
        if type(conflict_h1) is not bool:
            raise ValueError("conflict_h1 must be a strict bool.")
        k3 = k3_status if isinstance(k3_status, K3) else k3_from_wire_str(k3_status)
        if conflict_h1:
            if k3 is not K3.UNKNOWN:
                raise ValueError("conflict_h1=True is only valid with k3_status='unknown'.")
            return cls(supported=True, refuted=True)
        if k3 is K3.TRUE:
            return cls(supported=True, refuted=False)
        if k3 is K3.FALSE:
            return cls(supported=False, refuted=True)
        return cls(supported=False, refuted=False)


def normalize_k3_and_conflict(k3_val: str | K3 | int, *, conflict_h1: bool = False, from_savce_int: bool = False) -> tuple[str, bool]:
    """Normalize any K3 representation into canonical `(k3_status: 'false'|'unknown'|'true', conflict_h1: bool)`."""
    if type(conflict_h1) is not bool:
        raise ValueError("conflict_h1 must be a strict bool.")
    if isinstance(k3_val, K3):
        k3 = k3_val
    elif type(k3_val) is str:
        k3 = k3_from_wire_str(k3_val)
    elif from_savce_int:
        k3 = savce_k3_int_to_vl(k3_val)
    else:
        raise ValueError("Raw integer K3 codes are ambiguous across repos; pass string K3, K3 enum, or from_savce_int=True.")
    if conflict_h1:
        return "unknown", True
    return k3_to_wire_str(k3), False


class EpistemicStatus(str, Enum):
    """Strict epistemic status lattice: `fitted != certified`."""

    OBSERVED = "observed"
    HYPOTHESIS = "hypothesis"
    FITTED = "fitted"
    CERTIFIED_GROUND = "certified_ground"
    REFUSED = "refused"

    @property
    def is_admissible_ground(self) -> bool:
        return self is EpistemicStatus.CERTIFIED_GROUND

    def require_certified(self, label: str = "Ground admission") -> None:
        if not self.is_admissible_ground:
            raise EpistemicAdmissionError(
                f"{label} requires CERTIFIED_GROUND, got {self.value!r} (fitted != certified)."
            )


# ============================================================================
# Deterministic Moore Machine Quotient & Independent O(n^4 |A|) Minimality Audit
# ============================================================================

@dataclass(frozen=True)
class MooreMachine:
    r"""Finite deterministic Moore machine $M = (X, A, \delta, O)$."""

    states: tuple[str, ...]
    actions: tuple[str, ...]
    transitions: tuple[tuple[int, ...], ...]  # shape: [n_states][n_actions] -> state_idx
    observations: tuple[Any, ...]             # shape: [n_states] ->projected observation

    def __post_init__(self) -> None:
        n = len(self.states)
        m = len(self.actions)
        if n == 0 or n > 4096:
            raise ValueError("MooreMachine requires 1..4096 states.")
        if m == 0 or m > 64:
            raise ValueError("MooreMachine requires 1..64 actions.")
        if len(set(self.states)) != n or len(set(self.actions)) != m:
            raise ValueError("States and actions must be unique.")
        if len(self.transitions) != n or len(self.observations) != n:
            raise ValueError("Transitions and observations must match state count.")
        for row in self.transitions:
            if len(row) != m or any(type(dst) is not int or not (0 <= dst < n) for dst in row):
                raise ValueError("Invalid transition row in MooreMachine.")

    @property
    def fingerprint(self) -> str:
        return domain_digest(
            "vl.moore-machine.v1",
            {
                "actions": list(self.actions),
                "observations": list(self.observations),
                "states": list(self.states),
                "transitions": [list(r) for r in self.transitions],
            },
        )

    def step(self, state_idx: int, action_idx: int) -> int:
        return self.transitions[state_idx][action_idx]

    def run(self, start_idx: int, word: Sequence[int]) -> tuple[int, tuple[Any, ...]]:
        cur = start_idx
        trace = [self.observations[cur]]
        for a in word:
            cur = self.transitions[cur][a]
            trace.append(self.observations[cur])
        return cur, tuple(trace)


@dataclass(frozen=True)
class QuotientRealization:
    r"""Minimal observer quotient $Q_F = X / {\sim_F}$ with register width $b_F = \lceil \log_2 |Q_F| \rceil$."""

    quotient: MooreMachine
    state_to_class: tuple[int, ...]
    register_bits: int
    erasure_entropy_bits: float
    minimality_verified: bool
    receipt_digest: str


def compute_distinguishability_matrix(machine: MooreMachine) -> tuple[tuple[bool, ...], ...]:
    r"""Independent $O(n^4 |A|)$ fixed-point distinguishability oracle $D_*(x, y)$."""
    n = len(machine.states)
    m = len(machine.actions)
    dist = [[machine.observations[i] != machine.observations[j] for j in range(n)] for i in range(n)]
    changed = True
    while changed:
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                if not dist[i][j]:
                    for a in range(m):
                        ni = machine.transitions[i][a]
                        nj = machine.transitions[j][a]
                        if dist[ni][nj]:
                            dist[i][j] = True
                            dist[j][i] = True
                            changed = True
                            break
    return tuple(tuple(row) for row in dist)


def erasure_entropy(partition_labels: Sequence[Any]) -> float:
    r"""Compute Shannon entropy $H(P) = -\sum_c \frac{|c|}{N} \log_2 \frac{|c|}{N}$ of an observer projection."""
    total = len(partition_labels)
    if total <= 1:
        return 0.0
    counts = Counter(partition_labels)
    ent = 0.0
    for c in counts.values():
        p = c / total
        if p > 0.0:
            ent -= p * math.log2(p)
    return ent


def minimize_moore_quotient(machine: MooreMachine, *, audit: bool = True) -> QuotientRealization:
    """Compute canonical minimal Moore quotient and optionally verify via independent fixed-point audit."""
    n = len(machine.states)
    m = len(machine.actions)

    # Partition refinement
    obs_map: dict[Any, int] = {}
    classes: list[int] = []
    for obs in machine.observations:
        key = domain_digest("vl.obs.v1", obs)
        if key not in obs_map:
            obs_map[key] = len(obs_map)
        classes.append(obs_map[key])

    while True:
        sig_map: dict[tuple[int, tuple[int, ...]], int] = {}
        new_classes: list[int] = []
        for s in range(n):
            sig = (classes[s], tuple(classes[machine.transitions[s][a]] for a in range(m)))
            if sig not in sig_map:
                sig_map[sig] = len(sig_map)
            new_classes.append(sig_map[sig])
        if len(sig_map) == len(set(classes)):
            classes = new_classes
            break
        classes = new_classes

    num_q = len(set(classes))
    reps = [classes.index(c) for c in range(num_q)]
    q_states = tuple(f"q{c}" for c in range(num_q))
    q_trans = tuple(
        tuple(classes[machine.transitions[reps[c]][a]] for a in range(m))
        for c in range(num_q)
    )
    q_obs = tuple(machine.observations[reps[c]] for c in range(num_q))
    q_machine = MooreMachine(
        states=q_states,
        actions=machine.actions,
        transitions=q_trans,
        observations=q_obs,
    )

    verified = False
    if audit:
        # Independent O(n^4 |A|) check on original states AND reduced quotient states
        orig_dist = compute_distinguishability_matrix(machine)
        for i in range(n):
            for j in range(i + 1, n):
                same_class = classes[i] == classes[j]
                if same_class and orig_dist[i][j]:
                    raise RuntimeError("Quotient unsound: distinguishable states merged!")
                if (not same_class) and (not orig_dist[i][j]):
                    raise RuntimeError("Quotient non-minimal: indistinguishable states left split!")
        q_dist = compute_distinguishability_matrix(q_machine)
        for c1 in range(num_q):
            for c2 in range(c1 + 1, num_q):
                if not q_dist[c1][c2]:
                    raise RuntimeError("Quotient machine failed pairwise distinguishability!")
        verified = True

    reg_bits = 0 if num_q <= 1 else (num_q - 1).bit_length()
    ent = erasure_entropy(classes)
    receipt = domain_digest(
        "vl.quotient-realization.v1",
        {
            "minimality_verified": verified,
            "quotient_fp": q_machine.fingerprint,
            "register_bits": reg_bits,
            "source_fp": machine.fingerprint,
            "state_to_class": classes,
        },
    )
    return QuotientRealization(
        quotient=q_machine,
        state_to_class=tuple(classes),
        register_bits=reg_bits,
        erasure_entropy_bits=ent,
        minimality_verified=verified,
        receipt_digest=receipt,
    )
