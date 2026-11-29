r"""Observer-Covariant Signal Backends (`Signal8` $\mathbb{Z}/8\mathbb{Z}$ Phasors,
`ModularRing` $\mathbb{Z}/2^w\mathbb{Z}$, `ExactRational` $\mathbb{Q}$), Deferred-Decode VM,
and Exhaustive 4,772-Case Verification Suite (`vl.signal`).

Governing equations:
1. $\chi_u(k) = e^{2\pi i u k / 8}, \quad u \in (\mathbb{Z}/8\mathbb{Z})^\times = \{1,3,5,7\}$, never storing $k \in \mathbb{Z}$ inside runtime state!
2. Observer reframing $u \to v$: $m = v u^{-1} \bmod 8$, $(z, u, \epsilon) \mapsto (z^m / |z^m|,\, v,\, \min(\pi, m\epsilon))$.
3. Three-valued branch guard: traps atomically (`AmbiguousBranchError`) with zero state mutation when
   $[d - \epsilon, d + \epsilon]$ straddles $\tau$.
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import math
from typing import Any, Generic, Mapping, Protocol, Sequence, TypeVar, runtime_checkable

from vl.canonical import domain_digest
from vl.ground import VirtualGroundSpec
from vl.triad import K3

SIGNAL8_OBSERVERS: tuple[int, ...] = (1, 3, 5, 7)
TAU_2PI: float = 2.0 * math.pi
V = TypeVar("V")


class SignalDomainError(ValueError):
    """Raised on invalid observer, non-unit phasor, or out-of-domain signal parameters."""


class AmbiguousObservationError(SignalDomainError):
    """Raised when terminal symbol observation overlaps multiple decision sectors."""


class AmbiguousBranchError(RuntimeError):
    """Raised atomically (with zero VM state mutation) when an interval guard is `K3.UNKNOWN`."""


SIGNAL8_GROUND = VirtualGroundSpec(
    ground_id="vl.signal.phase.z8",
    version="1.0.0",
    law_class="cyclic-character-phasor-z8",
    state_domain="S^1 x (Z/8Z)^* x [0, pi]",
    transitions=("LOAD", "MOVE", "REFRAME", "ADD", "SUB", "BRANCH_IDENTITY", "JUMP", "EMIT", "HALT"),
    invariants=("unit-phasor-norm", "deferred-decode", "k3-atomic-branch-guard"),
    observers=("obs.1", "obs.3", "obs.5", "obs.7"),
)


@dataclass(frozen=True)
class GuardEvaluation:
    disposition: K3
    distance: float
    uncertainty: float
    tolerance: float


@runtime_checkable
class ComputationalBackend(Protocol[V]):
    @property
    def domain_id(self) -> str: ...
    def identity_value(self, observer: int) -> V: ...
    def reframe(self, value: V, target_observer: int) -> V: ...
    def add(self, left: V, right: V) -> V: ...
    def sub(self, left: V, right: V) -> V: ...
    def compare_identity(self, value: V, tolerance: float) -> GuardEvaluation: ...


# ============================================================================
# 1. Deferred-Decode Signal8 Phasor Backend (Z/8Z)
# ============================================================================

@dataclass(frozen=True, slots=True)
class SignalPhasorValue:
    """Unit complex phasor `(z, u, eps)` with zero integer symbol stored inside runtime state."""

    phasor: complex
    observer: int = 1
    phase_error_bound: float = 0.0

    def __post_init__(self) -> None:
        if type(self.observer) is not int or self.observer not in SIGNAL8_OBSERVERS:
            raise SignalDomainError(f"Observer must be in {SIGNAL8_OBSERVERS}, got {self.observer!r}.")
        err = float(self.phase_error_bound)
        if not math.isfinite(err) or not (0.0 <= err <= math.pi):
            raise SignalDomainError(f"phase_error_bound must be in [0, pi], got {err}.")
        z = complex(self.phasor)
        if not (math.isfinite(z.real) and math.isfinite(z.imag)) or abs(abs(z) - 1.0) > 1e-7:
            raise SignalDomainError("SignalPhasorValue requires a finite unit-magnitude complex phasor.")
        object.__setattr__(self, "phasor", z)
        object.__setattr__(self, "phase_error_bound", err)


class Signal8Backend:
    domain_id: str = "signal.phase.cyclic.z8.v1"

    @staticmethod
    def _norm(z: complex) -> complex:
        m = abs(z)
        if m <= 1e-12 or not math.isfinite(m):
            raise SignalDomainError("Degenerate zero phasor.")
        return z / m

    def encode_symbol(self, symbol: int, observer: int = 1, phase_error_bound: float = 0.0) -> SignalPhasorValue:
        if type(symbol) is not int:
            raise SignalDomainError("symbol must be int.")
        if observer not in SIGNAL8_OBSERVERS:
            raise SignalDomainError(f"Invalid observer {observer}.")
        angle = TAU_2PI * ((observer * (symbol % 8)) % 8) / 8.0
        return SignalPhasorValue(complex(math.cos(angle), math.sin(angle)), observer, phase_error_bound)

    def identity_value(self, observer: int = 1) -> SignalPhasorValue:
        return SignalPhasorValue(1.0 + 0.0j, observer, 0.0)

    def reframe(self, value: SignalPhasorValue, target_observer: int) -> SignalPhasorValue:
        if target_observer not in SIGNAL8_OBSERVERS:
            raise SignalDomainError(f"Invalid target observer {target_observer}.")
        if value.observer == target_observer:
            return value
        # In (Z/8Z)* = {1,3,5,7}, every element is self-inverse (u^2 == 1 mod 8)!
        m = (target_observer * value.observer) % 8
        z_new = self._norm(value.phasor ** m)
        eps_new = min(math.pi, m * value.phase_error_bound)
        return SignalPhasorValue(z_new, target_observer, eps_new)

    def add(self, left: SignalPhasorValue, right: SignalPhasorValue) -> SignalPhasorValue:
        r_aligned = self.reframe(right, left.observer)
        z = self._norm(left.phasor * r_aligned.phasor)
        eps = min(math.pi, left.phase_error_bound + r_aligned.phase_error_bound)
        return SignalPhasorValue(z, left.observer, eps)

    def sub(self, left: SignalPhasorValue, right: SignalPhasorValue) -> SignalPhasorValue:
        r_aligned = self.reframe(right, left.observer)
        z = self._norm(left.phasor * r_aligned.phasor.conjugate())
        eps = min(math.pi, left.phase_error_bound + r_aligned.phase_error_bound)
        return SignalPhasorValue(z, left.observer, eps)

    def compare_identity(self, value: SignalPhasorValue, tolerance: float = 0.02) -> GuardEvaluation:
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise SignalDomainError("Invalid tolerance.")
        dist = abs(cmath.phase(value.phasor))
        unc = value.phase_error_bound
        lo = max(0.0, dist - unc)
        hi = dist + unc
        disp = K3.guard_interval(lo, hi, tolerance)
        return GuardEvaluation(disp, dist, unc, tolerance)

    def observe_symbol(self, value: SignalPhasorValue) -> int:
        """Terminal boundary decode into `0..7`, refusing if uncertainty overlaps Voronoi sector boundary `pi/8`."""
        sector_half = math.pi / 8.0
        candidates: list[int] = []
        for k in range(8):
            target = self.encode_symbol(k, value.observer)
            diff = abs(cmath.phase(value.phasor * target.phasor.conjugate()))
            if diff - value.phase_error_bound <= sector_half + 1e-12:
                # Check if interval can enter Voronoi cell of k
                if diff + value.phase_error_bound < sector_half - 1e-12:
                    return k
                if diff <= sector_half + value.phase_error_bound + 1e-12:
                    candidates.append(k)
        if len(candidates) == 1 and value.phase_error_bound < sector_half - 1e-9:
            return candidates[0]
        raise AmbiguousObservationError(f"Ambiguous terminal Signal8 decode across {candidates} (eps={value.phase_error_bound}).")


# ============================================================================
# 2. ModularRingBackend (Z/2^w Z) & ExactRationalBackend (Q)
# ============================================================================

@dataclass(frozen=True, slots=True)
class ModularRingValue:
    residue: int
    modulus: int
    observer: int = 1
    lee_error_bound: int = 0


class ModularRingBackend:
    def __init__(self, bit_width: int = 3) -> None:
        if not (1 <= bit_width <= 64):
            raise SignalDomainError("bit_width must be in 1..64.")
        self.bit_width = bit_width
        self.modulus = 1 << bit_width
        self.domain_id = f"signal.ring.z2_{bit_width}.v1"

    def encode_symbol(self, x: int, observer: int = 1, lee_error_bound: int = 0) -> ModularRingValue:
        if observer % 2 == 0:
            raise SignalDomainError("Dyadic ring observer must be odd unit.")
        return ModularRingValue((observer * x) % self.modulus, self.modulus, observer % self.modulus, lee_error_bound)

    def identity_value(self, observer: int = 1) -> ModularRingValue:
        return self.encode_symbol(0, observer, 0)

    def reframe(self, value: ModularRingValue, target_observer: int) -> ModularRingValue:
        if target_observer % 2 == 0:
            raise SignalDomainError("Target observer must be odd.")
        u_tgt = target_observer % self.modulus
        if value.observer == u_tgt:
            return value
        inv_u = pow(value.observer, -1, self.modulus)
        m = (u_tgt * inv_u) % self.modulus
        scale = min(m, self.modulus - m)
        return ModularRingValue(
            (m * value.residue) % self.modulus,
            self.modulus,
            u_tgt,
            min(self.modulus // 2, scale * value.lee_error_bound),
        )

    def add(self, left: ModularRingValue, right: ModularRingValue) -> ModularRingValue:
        r = self.reframe(right, left.observer)
        return ModularRingValue(
            (left.residue + r.residue) % self.modulus,
            self.modulus,
            left.observer,
            min(self.modulus // 2, left.lee_error_bound + r.lee_error_bound),
        )

    def sub(self, left: ModularRingValue, right: ModularRingValue) -> ModularRingValue:
        r = self.reframe(right, left.observer)
        return ModularRingValue(
            (left.residue - r.residue) % self.modulus,
            self.modulus,
            left.observer,
            min(self.modulus // 2, left.lee_error_bound + r.lee_error_bound),
        )

    def compare_identity(self, value: ModularRingValue, tolerance: float = 0.0) -> GuardEvaluation:
        raw = value.residue % self.modulus
        lee_dist = float(min(raw, self.modulus - raw))
        unc = float(value.lee_error_bound)
        lo = max(0.0, lee_dist - unc)
        hi = lee_dist + unc
        return GuardEvaluation(K3.guard_interval(lo, hi, tolerance), lee_dist, unc, tolerance)

    def observe_symbol(self, value: ModularRingValue) -> int:
        if value.lee_error_bound > 0:
            raise AmbiguousObservationError("Non-zero Lee error in exact ring decode.")
        inv_u = pow(value.observer, -1, self.modulus)
        return (value.residue * inv_u) % self.modulus


@dataclass(frozen=True, slots=True)
class ExactRationalValue:
    scaled: Fraction
    observer: Fraction
    error_bound: Fraction = Fraction(0, 1)


class ExactRationalBackend:
    domain_id: str = "signal.rational.q.v1"

    def encode_symbol(self, x: int | Fraction, observer: int = 1, error_bound: Fraction = Fraction(0, 1)) -> ExactRationalValue:
        u = Fraction(observer)
        if u <= 0:
            raise SignalDomainError("Rational scale observer must be > 0.")
        return ExactRationalValue(u * Fraction(x), u, Fraction(error_bound))

    def identity_value(self, observer: int = 1) -> ExactRationalValue:
        return self.encode_symbol(0, observer)

    def reframe(self, value: ExactRationalValue, target_observer: int) -> ExactRationalValue:
        u_tgt = Fraction(target_observer)
        if u_tgt <= 0:
            raise SignalDomainError("Target rational observer must be > 0.")
        ratio = u_tgt / value.observer
        return ExactRationalValue(value.scaled * ratio, u_tgt, value.error_bound * ratio)

    def add(self, left: ExactRationalValue, right: ExactRationalValue) -> ExactRationalValue:
        r = self.reframe(right, int(left.observer) if left.observer.denominator == 1 else 1)
        if r.observer != left.observer:
            ratio = left.observer / right.observer
            r = ExactRationalValue(right.scaled * ratio, left.observer, right.error_bound * ratio)
        return ExactRationalValue(left.scaled + r.scaled, left.observer, left.error_bound + r.error_bound)

    def sub(self, left: ExactRationalValue, right: ExactRationalValue) -> ExactRationalValue:
        ratio = left.observer / right.observer
        r_scaled = right.scaled * ratio
        r_err = right.error_bound * ratio
        return ExactRationalValue(left.scaled - r_scaled, left.observer, left.error_bound + r_err)

    def compare_identity(self, value: ExactRationalValue, tolerance: float = 0.0) -> GuardEvaluation:
        sem_dist = float(abs(value.scaled / value.observer))
        sem_unc = float(value.error_bound / value.observer)
        lo = max(0.0, sem_dist - sem_unc)
        hi = sem_dist + sem_unc
        return GuardEvaluation(K3.guard_interval(lo, hi, tolerance), sem_dist, sem_unc, tolerance)

    def observe_rational(self, value: ExactRationalValue) -> Fraction:
        if value.error_bound != 0:
            raise AmbiguousObservationError("Non-zero rational error bound at exact decode.")
        return value.scaled / value.observer


# ============================================================================
# 3. Signal IR, TaskCompiler & Atomic-Rollback VirtualGroundInterpreter
# ============================================================================

@dataclass(frozen=True)
class SignalInstruction:
    opcode: str
    operands: dict[str, Any]


@dataclass(frozen=True)
class SignalProgram:
    program_id: str
    instructions: tuple[SignalInstruction, ...]

    @property
    def fingerprint(self) -> str:
        return domain_digest(
            "vl.signal-program.v1",
            {
                "instructions": [{"op": i.opcode, "args": i.operands} for i in self.instructions],
                "program_id": self.program_id,
            },
        )


@dataclass(frozen=True)
class ExecutionResult(Generic[V]):
    outputs: dict[str, V]
    steps_executed: int
    program_fingerprint: str


class SignalInterpreter(Generic[V]):
    """Executes `SignalProgram` over any `ComputationalBackend`, rolling back atomically on indeterminate branches."""

    def __init__(self, backend: ComputationalBackend[V], *, max_steps: int = 10_000) -> None:
        self.backend = backend
        self.max_steps = max_steps
        self.last_committed_registers: dict[str, V] = {}

    def execute(self, program: SignalProgram, inputs: Mapping[str, V]) -> ExecutionResult[V]:
        snapshot_before = dict(self.last_committed_registers)
        regs: dict[str, V] = dict(snapshot_before)
        emitted: dict[str, V] = {}
        pc = 0
        steps = 0
        insts = program.instructions
        try:
            while 0 <= pc < len(insts):
                if steps >= self.max_steps:
                    raise RuntimeError("SignalInterpreter step budget exceeded.")
                ins = insts[pc]
                op = ins.opcode
                args = ins.operands
                steps += 1

                if op == "LOAD":
                    regs[args["dst"]] = inputs[args["address"]]
                    pc += 1
                elif op == "MOVE":
                    regs[args["dst"]] = regs[args["src"]]
                    pc += 1
                elif op == "REFRAME":
                    regs[args["dst"]] = self.backend.reframe(regs[args["src"]], int(args["observer"]))
                    pc += 1
                elif op == "ADD":
                    regs[args["dst"]] = self.backend.add(regs[args["left"]], regs[args["right"]])
                    pc += 1
                elif op == "SUB":
                    regs[args["dst"]] = self.backend.sub(regs[args["left"]], regs[args["right"]])
                    pc += 1
                elif op == "BRANCH_IDENTITY":
                    ev = self.backend.compare_identity(regs[args["src"]], float(args.get("tolerance_rad", 0.02)))
                    if ev.disposition is K3.UNKNOWN:
                        raise AmbiguousBranchError(
                            f"Indeterminate branch at pc={pc}: dist={ev.distance:.4f}, unc={ev.uncertainty:.4f}, tol={ev.tolerance:.4f}"
                        )
                    pc = int(args["target"]) if ev.disposition is K3.TRUE else (pc + 1)
                elif op == "JUMP":
                    pc = int(args["target"])
                elif op == "EMIT":
                    emitted[args["label"]] = regs[args["src"]]
                    pc += 1
                elif op == "HALT":
                    break
                else:
                    raise SignalDomainError(f"Unknown SignalIR opcode {op!r}.")
        except AmbiguousBranchError:
            # Atomic trap: zero mutation to committed state!
            self.last_committed_registers = snapshot_before
            raise

        self.last_committed_registers = regs
        return ExecutionResult(outputs=emitted, steps_executed=steps, program_fingerprint=program.fingerprint)


# Expression AST for TaskCompiler
@dataclass(frozen=True)
class InputExpr:
    address: str


@dataclass(frozen=True)
class AddExpr:
    left: Any
    right: Any


@dataclass(frozen=True)
class SubExpr:
    left: Any
    right: Any


@dataclass(frozen=True)
class ReframeExpr:
    expr: Any
    observer: int


@dataclass(frozen=True)
class IdentityGuardExpr:
    expr: Any
    tolerance: float
    when_true: Any
    when_false: Any


def compile_signal_task(task_id: str, label: str, root_expr: Any) -> SignalProgram:
    insts: list[SignalInstruction] = []
    counter = 0

    def _fresh() -> str:
        nonlocal counter
        counter += 1
        return f"r{counter}"

    def _emit(node: Any) -> str:
        if isinstance(node, InputExpr):
            dst = _fresh()
            insts.append(SignalInstruction("LOAD", {"address": node.address, "dst": dst}))
            return dst
        if isinstance(node, AddExpr):
            l_reg = _emit(node.left)
            r_reg = _emit(node.right)
            dst = _fresh()
            insts.append(SignalInstruction("ADD", {"dst": dst, "left": l_reg, "right": r_reg}))
            return dst
        if isinstance(node, SubExpr):
            l_reg = _emit(node.left)
            r_reg = _emit(node.right)
            dst = _fresh()
            insts.append(SignalInstruction("SUB", {"dst": dst, "left": l_reg, "right": r_reg}))
            return dst
        if isinstance(node, ReframeExpr):
            s_reg = _emit(node.expr)
            dst = _fresh()
            insts.append(SignalInstruction("REFRAME", {"dst": dst, "observer": node.observer, "src": s_reg}))
            return dst
        if isinstance(node, IdentityGuardExpr):
            cond_reg = _emit(node.expr)
            out_reg = _fresh()
            br_idx = len(insts)
            insts.append(SignalInstruction("BRANCH_IDENTITY", {"src": cond_reg, "target": -1, "tolerance_rad": node.tolerance}))
            f_reg = _emit(node.when_false)
            insts.append(SignalInstruction("MOVE", {"dst": out_reg, "src": f_reg}))
            jmp_idx = len(insts)
            insts.append(SignalInstruction("JUMP", {"target": -1}))
            true_pc = len(insts)
            t_reg = _emit(node.when_true)
            insts.append(SignalInstruction("MOVE", {"dst": out_reg, "src": t_reg}))
            end_pc = len(insts)
            insts[br_idx] = SignalInstruction("BRANCH_IDENTITY", {"src": cond_reg, "target": true_pc, "tolerance_rad": node.tolerance})
            insts[jmp_idx] = SignalInstruction("JUMP", {"target": end_pc})
            return out_reg
        raise SignalDomainError(f"Unsupported expression node {type(node).__name__}.")

    final_reg = _emit(root_expr)
    insts.append(SignalInstruction("EMIT", {"label": label, "src": final_reg}))
    insts.append(SignalInstruction("HALT", {}))
    return SignalProgram(task_id, tuple(insts))


# ============================================================================
# 4. Exhaustive 4,772-Case Signal8 Suite & Differential Tri-Backend Verifier
# ============================================================================

def verify_signal8_exhaustive() -> dict[str, Any]:
    r"""Execute all 4,772 finite $\mathbb{Z}/8\mathbb{Z}$ signal-algebra & IR verification cases."""
    backend = Signal8Backend()
    interp = SignalInterpreter(backend)
    counts = {
        "encode_observe": 0,
        "reframe_round_trip": 0,
        "binary_arithmetic": 0,
        "observer_naturality": 0,
        "two_operation_composition": 0,
        "conditional_paths": 0,
        "compiled_task_paths": 0,
    }
    errors: list[str] = []

    # 1. 4 * 8 = 32
    for u in SIGNAL8_OBSERVERS:
        for k in range(8):
            counts["encode_observe"] += 1
            if backend.observe_symbol(backend.encode_symbol(k, u)) != k:
                errors.append(f"encode_observe u={u}, k={k}")

    # 2. 4 * 4 * 8 = 128
    for u, v, k in product(SIGNAL8_OBSERVERS, SIGNAL8_OBSERVERS, range(8)):
        counts["reframe_round_trip"] += 1
        rt = backend.reframe(backend.reframe(backend.encode_symbol(k, u), v), u)
        if backend.observe_symbol(rt) != k or rt.observer != u:
            errors.append(f"reframe {u}->{v}->{u} k={k}")

    # 3. 4 * 8 * 8 * 2 = 512
    for u, a, b in product(SIGNAL8_OBSERVERS, range(8), range(8)):
        la, rb = backend.encode_symbol(a, u), backend.encode_symbol(b, u)
        for op, exp in (("ADD", (a + b) % 8), ("SUB", (a - b) % 8)):
            counts["binary_arithmetic"] += 1
            out = backend.add(la, rb) if op == "ADD" else backend.sub(la, rb)
            if backend.observe_symbol(out) != exp:
                errors.append(f"{op} u={u} a={a} b={b}")

    # 4. 4 * 4 * 8 * 8 * 2 = 2,048
    for u, v, a, b in product(SIGNAL8_OBSERVERS, SIGNAL8_OBSERVERS, range(8), range(8)):
        sa, sb = backend.encode_symbol(a, u), backend.encode_symbol(b, u)
        ma, mb = backend.reframe(sa, v), backend.reframe(sb, v)
        for op in ("ADD", "SUB"):
            counts["observer_naturality"] += 1
            before = backend.add(sa, sb) if op == "ADD" else backend.sub(sa, sb)
            after = backend.add(ma, mb) if op == "ADD" else backend.sub(ma, mb)
            if backend.observe_symbol(backend.reframe(before, v)) != backend.observe_symbol(after):
                errors.append(f"naturality {op} {u}->{v} ({a},{b})")

    # 5. 4 * 8^3 = 2,048
    for op1, op2 in (("ADD", "ADD"), ("ADD", "SUB"), ("SUB", "ADD"), ("SUB", "SUB")):
        for a, b, c in product(range(8), repeat=3):
            ua, ub, uc = SIGNAL8_OBSERVERS[a % 4], SIGNAL8_OBSERVERS[b % 4], SIGNAL8_OBSERVERS[c % 4]
            va, vb, vc = backend.encode_symbol(a, ua), backend.encode_symbol(b, ub), backend.encode_symbol(c, uc)
            mid = backend.add(va, vb) if op1 == "ADD" else backend.sub(va, vb)
            mid = backend.reframe(mid, SIGNAL8_OBSERVERS[(a + b + c) % 4])
            out = backend.add(mid, vc) if op2 == "ADD" else backend.sub(mid, vc)
            part = (a + b) % 8 if op1 == "ADD" else (a - b) % 8
            exp = (part + c) % 8 if op2 == "ADD" else (part - c) % 8
            counts["two_operation_composition"] += 1
            if backend.observe_symbol(out) != exp:
                errors.append(f"comp {op1},{op2} ({a},{b},{c})")

    # 6. 2 raw IR + 2 compiled task paths = 4 -> Total = 4,772
    raw_prog = SignalProgram(
        "cond-select",
        (
            SignalInstruction("LOAD", {"dst": "a", "address": "input.a"}),
            SignalInstruction("LOAD", {"dst": "b", "address": "input.b"}),
            SignalInstruction("ADD", {"dst": "sum", "left": "a", "right": "b"}),
            SignalInstruction("BRANCH_IDENTITY", {"src": "sum", "target": 6, "tolerance_rad": 0.02}),
            SignalInstruction("MOVE", {"dst": "sel", "src": "a"}),
            SignalInstruction("JUMP", {"target": 7}),
            SignalInstruction("MOVE", {"dst": "sel", "src": "b"}),
            SignalInstruction("EMIT", {"src": "sel", "label": "selected"}),
            SignalInstruction("HALT", {}),
        ),
    )
    for a, b, exp in ((3, 5, 5), (3, 4, 3)):
        counts["conditional_paths"] += 1
        res = interp.execute(raw_prog, {"input.a": backend.encode_symbol(a, 1), "input.b": backend.encode_symbol(b, 7)})
        if backend.observe_symbol(res.outputs["selected"]) != exp:
            errors.append(f"raw cond ({a},{b})")

    compiled = compile_signal_task(
        "compiled-cond",
        "selected",
        IdentityGuardExpr(AddExpr(InputExpr("input.a"), InputExpr("input.b")), 0.02, InputExpr("input.b"), InputExpr("input.a")),
    )
    for a, b, exp in ((3, 5, 5), (3, 4, 3)):
        counts["compiled_task_paths"] += 1
        res = interp.execute(compiled, {"input.a": backend.encode_symbol(a, 1), "input.b": backend.encode_symbol(b, 7)})
        if backend.observe_symbol(res.outputs["selected"]) != exp:
            errors.append(f"compiled cond ({a},{b})")

    return {
        "counts": counts,
        "errors": errors,
        "ground_fingerprint": SIGNAL8_GROUND.fingerprint,
        "status": "PASS" if not errors else "FAIL",
        "total_cases": sum(counts.values()),
    }


def verify_differential_backends() -> dict[str, Any]:
    """Run identical compiled program across Signal8, ModularRing(2^3), ExactRational(Q), and direct integer oracle."""
    prog = compile_signal_task(
        "tri-backend-diff",
        "out",
        IdentityGuardExpr(
            SubExpr(InputExpr("x"), InputExpr("y")),
            1e-6,
            ReframeExpr(AddExpr(InputExpr("x"), InputExpr("z")), 3),
            SubExpr(InputExpr("x"), InputExpr("z")),
        ),
    )
    b_sig = Signal8Backend()
    b_ring = ModularRingBackend(bit_width=3)
    b_rat = ExactRationalBackend()
    i_sig, i_ring, i_rat = SignalInterpreter(b_sig), SignalInterpreter(b_ring), SignalInterpreter(b_rat)

    checked = 0
    for x, y, z in product(range(8), repeat=3):
        checked += 1
        oracle_mod8 = ((x + z) % 8) if (x == y) else ((x - z) % 8)
        oracle_q = Fraction(x + z if x == y else x - z, 1)

        r_sig = i_sig.execute(prog, {"x": b_sig.encode_symbol(x, 1), "y": b_sig.encode_symbol(y, 5), "z": b_sig.encode_symbol(z, 7)})
        r_ring = i_ring.execute(prog, {"x": b_ring.encode_symbol(x, 1), "y": b_ring.encode_symbol(y, 5), "z": b_ring.encode_symbol(z, 7)})
        r_rat = i_rat.execute(prog, {"x": b_rat.encode_symbol(x, 1), "y": b_rat.encode_symbol(y, 2), "z": b_rat.encode_symbol(z, 4)})

        if b_sig.observe_symbol(r_sig.outputs["out"]) != oracle_mod8:
            raise AssertionError(f"Signal8 differential mismatch at {(x,y,z)}")
        if b_ring.observe_symbol(r_ring.outputs["out"]) != oracle_mod8:
            raise AssertionError(f"ModularRing differential mismatch at {(x,y,z)}")
        if b_rat.observe_rational(r_rat.outputs["out"]) != oracle_q:
            raise AssertionError(f"ExactRational differential mismatch at {(x,y,z)}")
    return {"cases_checked": checked, "program_fingerprint": prog.fingerprint, "status": "PASS"}
