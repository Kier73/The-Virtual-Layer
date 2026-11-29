r"""8-Tuple Computational Ground, Explicit-Stride Semantic Address, Pareto Cost Algebra,
and Structural Memory Admission (`vl.ground`).

Governing equations:
1. $G = (\mathcal{L}, \Sigma_G, \Delta_G, \mathcal{I}_G, \mathcal{O}_G, \mathcal{C}_G, \mathcal{E}_G, \nu_G)$
2. $A = (G_s, G_c, P, \theta, x, (\tau_0, s, \text{domain}), \tau, O)$ with exact step $k = \frac{\tau - \tau_0}{s}$
3. $\mathbf{C}(r_1) \prec \mathbf{C}(r_2) \iff (\forall i:\, C_i(r_1) \le C_i(r_2)) \land (\exists j:\, C_j(r_1) < C_j(r_2))$
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from vl.canonical import domain_digest
from vl.triad import EpistemicAdmissionError, EpistemicStatus


class CoordinateDomainError(ValueError):
    """Raised when a target tick violates origin/stride alignment or crosses incompatible scheduler domains."""


class DualDerivationMismatchError(RuntimeError):
    """Raised when two independent mathematical derivations disagree on an orbit jump."""


@dataclass(frozen=True)
class VirtualGroundSpec:
    r"""Immutable 8-tuple Computational Ground $G = (\mathcal{L}, \Sigma_G, \Delta_G, \mathcal{I}_G, \mathcal{O}_G, \mathcal{C}_G, \mathcal{E}_G, \nu_G)$."""

    ground_id: str
    version: str
    law_class: str                         # L: logical/algebraic law class
    state_domain: str                      # Sigma_G
    transitions: tuple[str, ...]           # Delta_G
    invariants: tuple[str, ...]            # I_G
    observers: tuple[str, ...]             # O_G
    constraints: tuple[str, ...] = ("finite-window", "deterministic")  # C_G
    evidence_scope: str = "certified-specification"                    # E_G

    def __post_init__(self) -> None:
        for fname, val in (
            ("ground_id", self.ground_id),
            ("version", self.version),
            ("law_class", self.law_class),
            ("state_domain", self.state_domain),
            ("evidence_scope", self.evidence_scope),
        ):
            if type(val) is not str or not val.strip():
                raise ValueError(f"{fname} must be a non-empty string.")
        for sname in ("transitions", "invariants", "observers", "constraints"):
            seq = getattr(self, sname)
            if isinstance(seq, (str, bytes)) or not hasattr(seq, "__iter__"):
                raise ValueError(f"{sname} must be a tuple of strings.")
            tup = tuple(seq)
            if not tup or any(type(x) is not str or not x.strip() for x in tup):
                raise ValueError(f"{sname} must be non-empty strings.")
            object.__setattr__(self, sname, tup)

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraints": list(self.constraints),
            "evidence_scope": self.evidence_scope,
            "ground_id": self.ground_id,
            "invariants": list(self.invariants),
            "law_class": self.law_class,
            "observers": list(self.observers),
            "state_domain": self.state_domain,
            "transitions": list(self.transitions),
            "version": self.version,
        }

    @property
    def fingerprint(self) -> str:
        r"""Canonical fingerprint $\nu_G = \mathrm{SHA256}(\text{domain} \parallel \mathrm{canonical\_json}(G))$."""
        return domain_digest("vl.ground-spec.v1", self.to_dict())


@dataclass(frozen=True)
class CoordinateFrame:
    """Indivisible `(origin, stride, domain_id)` coordinate chart preventing stride-mismatch bugs."""

    origin: int = 0
    stride: int = 1
    domain_id: str = "ordinal.step.v1"

    def __post_init__(self) -> None:
        if type(self.origin) is not int or type(self.stride) is not int:
            raise CoordinateDomainError("origin and stride must be exact integers.")
        if self.stride <= 0:
            raise CoordinateDomainError("stride must be >= 1.")
        if type(self.domain_id) is not str or not self.domain_id.strip():
            raise CoordinateDomainError("domain_id must be a non-empty string.")

    def step_index(self, target_coordinate: int, *, expected_domain: str | None = None) -> int:
        r"""Resolve ordinal step $k = (\tau - \tau_0) / s$, enforcing exact divisibility and domain identity."""
        if type(target_coordinate) is not int:
            raise CoordinateDomainError("target_coordinate must be an exact integer.")
        if expected_domain is not None and expected_domain != self.domain_id:
            raise CoordinateDomainError(
                f"Coordinate domain mismatch: query domain {expected_domain!r} != frame {self.domain_id!r}."
            )
        delta = target_coordinate - self.origin
        if delta < 0:
            raise CoordinateDomainError(
                f"Target coordinate {target_coordinate} precedes origin {self.origin} without inverse license."
            )
        if delta % self.stride != 0:
            raise CoordinateDomainError(
                f"Target coordinate {target_coordinate} misaligned with origin={self.origin}, stride={self.stride}."
            )
        return delta // self.stride

    def coordinate_at_step(self, step: int) -> int:
        if type(step) is not int or step < 0:
            raise CoordinateDomainError("step must be a non-negative integer.")
        return self.origin + step * self.stride

    def to_dict(self) -> dict[str, Any]:
        return {"domain_id": self.domain_id, "origin": self.origin, "stride": self.stride}


@dataclass(frozen=True)
class SemanticAddress:
    r"""Semantic Address $A = (G_s, G_c, P, \theta, x, \text{frame}, \tau, O)$."""

    source_ground: VirtualGroundSpec
    context_ground: VirtualGroundSpec | None
    program: str
    params: dict[str, Any]
    input_key: str
    frame: CoordinateFrame
    coordinate: int
    observer: str

    def __post_init__(self) -> None:
        if not isinstance(self.source_ground, VirtualGroundSpec):
            raise TypeError("source_ground must be VirtualGroundSpec.")
        if self.context_ground is not None and not isinstance(self.context_ground, VirtualGroundSpec):
            raise TypeError("context_ground must be VirtualGroundSpec or None.")
        if not isinstance(self.frame, CoordinateFrame):
            raise TypeError("frame must be CoordinateFrame.")
        # Validate coordinate alignment at construction time!
        self.frame.step_index(self.coordinate)
        if self.observer not in self.source_ground.observers:
            raise ValueError(f"Observer {self.observer!r} not declared on source_ground.")

    @property
    def ordinal_steps(self) -> int:
        return self.frame.step_index(self.coordinate)

    def advance_to_coordinate(self, new_coordinate: int, *, domain_id: str | None = None, stride: int | None = None) -> "SemanticAddress":
        if stride is not None and stride != self.frame.stride:
            raise CoordinateDomainError(
                f"Scheduler stride mismatch: {stride} != base ground stride {self.frame.stride}."
            )
        self.frame.step_index(new_coordinate, expected_domain=domain_id)
        return SemanticAddress(
            source_ground=self.source_ground,
            context_ground=self.context_ground,
            program=self.program,
            params=dict(self.params),
            input_key=self.input_key,
            frame=self.frame,
            coordinate=new_coordinate,
            observer=self.observer,
        )

    @property
    def fingerprint(self) -> str:
        return domain_digest(
            "vl.semantic-address.v1",
            {
                "context_ground_fp": self.context_ground.fingerprint if self.context_ground else None,
                "coordinate": self.coordinate,
                "frame": self.frame.to_dict(),
                "input_key": self.input_key,
                "observer": self.observer,
                "params": self.params,
                "program": self.program,
                "source_ground_fp": self.source_ground.fingerprint,
            },
        )


# ============================================================================
# Uncollapsed Multi-Dimensional Pareto Cost Vector
# ============================================================================

@dataclass(frozen=True)
class NavigationCostVector:
    r"""Uncollapsed 6D path cost vector $\mathbf{C} = (L, W, B, V, Q, R)$."""

    latency_ms: float = 0.0
    compute_ops: float = 0.0
    bytes_moved: float = 0.0
    verification_ops: float = 0.0
    probe_count: float = 0.0
    fallback_risk: float = 0.0

    def __post_init__(self) -> None:
        for name in ("latency_ms", "compute_ops", "bytes_moved", "verification_ops", "probe_count", "fallback_risk"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Cost dimension {name} must be finite and >= 0, got {val}.")
            object.__setattr__(self, name, val)

    def as_tuple(self) -> tuple[float, float, float, float, float, float]:
        return (
            self.latency_ms,
            self.compute_ops,
            self.bytes_moved,
            self.verification_ops,
            self.probe_count,
            self.fallback_risk,
        )

    def __add__(self, other: "NavigationCostVector") -> "NavigationCostVector":
        return NavigationCostVector(
            latency_ms=self.latency_ms + other.latency_ms,
            compute_ops=self.compute_ops + other.compute_ops,
            bytes_moved=self.bytes_moved + other.bytes_moved,
            verification_ops=self.verification_ops + other.verification_ops,
            probe_count=self.probe_count + other.probe_count,
            fallback_risk=min(1.0, self.fallback_risk + other.fallback_risk),
        )

    def scale(self, factor: float) -> "NavigationCostVector":
        if not math.isfinite(factor) or factor < 0.0:
            raise ValueError("Scale factor must be finite and >= 0.")
        return NavigationCostVector(
            latency_ms=self.latency_ms * factor,
            compute_ops=self.compute_ops * factor,
            bytes_moved=self.bytes_moved * factor,
            verification_ops=self.verification_ops * factor,
            probe_count=self.probe_count * factor,
            fallback_risk=min(1.0, self.fallback_risk * factor),
        )

    def within_ceilings(self, ceiling: "NavigationCostVector") -> bool:
        return all(a <= b for a, b in zip(self.as_tuple(), ceiling.as_tuple()))

    def pareto_dominates(self, other: "NavigationCostVector") -> bool:
        a, b = self.as_tuple(), other.as_tuple()
        return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))

    def to_dict(self) -> dict[str, float]:
        return {
            "bytes_moved": self.bytes_moved,
            "compute_ops": self.compute_ops,
            "fallback_risk": self.fallback_risk,
            "latency_ms": self.latency_ms,
            "probe_count": self.probe_count,
            "verification_ops": self.verification_ops,
        }


def select_pareto_frontier(candidates: Sequence[tuple[str, NavigationCostVector]], ceiling: NavigationCostVector | None = None) -> list[tuple[str, NavigationCostVector]]:
    """Filter candidates within `ceiling` and return the non-dominated Pareto frontier."""
    admissible = [
        (cid, cost) for cid, cost in candidates if (ceiling is None or cost.within_ceilings(ceiling))
    ]
    frontier: list[tuple[str, NavigationCostVector]] = []
    for i, (cid_i, c_i) in enumerate(admissible):
        dominated = any(
            c_j.pareto_dominates(c_i) for j, (_, c_j) in enumerate(admissible) if j != i
        )
        if not dominated:
            frontier.append((cid_i, c_i))
    frontier.sort(key=lambda item: (item[1].as_tuple(), item[0]))
    return frontier


# ============================================================================
# Structural Memory E0 Admission Gate (Refuses TAPE / FITTED / HYPOTHESIS)
# ============================================================================

class StructuralMemory:
    """Receiver-admitted Structural Memory storing ONLY certified generative Ground laws (`E0` gate)."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}

    def admit(self, record_id: str, *, law_family: str, status: EpistemicStatus, spec: Mapping[str, Any]) -> str:
        if type(record_id) is not str or not record_id.strip():
            raise ValueError("record_id must be a non-empty string.")
        status.require_certified("StructuralMemory E0 admission")
        if law_family in ("tape", "fitted", "raw_tape"):
            raise EpistemicAdmissionError(
                f"StructuralMemory refuses uncertified fallback family {law_family!r}."
            )
        dg = domain_digest(
            "vl.structural-memory.v1",
            {"law_family": law_family, "record_id": record_id, "spec": dict(spec), "status": status.value},
        )
        self._records[record_id] = {
            "digest": dg,
            "law_family": law_family,
            "spec": dict(spec),
            "status": status.value,
        }
        return dg

    def get(self, record_id: str) -> dict[str, Any]:
        if record_id not in self._records:
            raise KeyError(f"Unknown StructuralMemory record {record_id!r}.")
        return dict(self._records[record_id])

    def __len__(self) -> int:
        return len(self._records)
