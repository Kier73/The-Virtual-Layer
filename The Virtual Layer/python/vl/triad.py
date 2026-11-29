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
