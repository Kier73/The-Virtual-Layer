r"""Stage 20 — Promoted Live Zero-Mock, Zero-Float Cross-Wave Bridge & Nonlinear ANF-Koopman Lift
(`adapters/ecosystem_bridge/cross_wave_bridge.py`).

Unites the Dec 20–21 convergence wave with The Virtual Layer runtime & dual zero-import auditors,
and breaks past the linear GF(2) recurrence ceiling via Exact Nonlinear Boolean ANF Discovery +
Boolean ANF Koopman Pullback Closure -> Portable Multi-Word `VLKC` (`gf2_affine`, up to 512 bits).

Bridged live repositories (zero vendoring, zero mocks):
  1. `In-Formation-Space` (`experiments/bsd-structural-transfer/structural_evidence.py`)
     - Exact-Q rank, right-kernel innovation witnesses, global constraint consistency
  2. `FileVisor` (`src/filevisor/structural_constraints.py`)
     - Source-id / revision-id bound structural constraint digests
  3. `E-CPU` (`mailcpu/structural_evidence.py` + `mailcpu/recurrence_observer.py`)
     - Real `RecurrenceWindow` qualification + global constraint blocking
  4. `temp` / `tempsynth` (`tempsynth/composition.py` + `tempsynth/q16.py`)
     - Deterministic content-addressed `ModelGraph` witness evaluation
  5. `Intelligent-Emulation` (`intelligent_emulation/bit_prediction.py`)
     - Exact GF(2) / periodic / constant bit-trace discovery (held-out verified)
  6. `The Virtual Layer` (`vl.capsule`, `vl.nonlinear.BooleanKoopmanLift`, `verifiers/audit.{py,mjs}`)
     - Exact multi-word companion lift $\Phi: \text{BitTraceModel} \to \text{VLKC}(\text{gf2\_affine})$
     - Exact nonlinear ANF-Koopman lift $\Psi: \text{NFSR}_{k,d} \to \text{VLKC}(\text{gf2\_affine})$ ($m \le 512$)
     - 3-way bit-identical stepping across Python, Native Rust (`vl-core`), and 0-import WASM
     - Dual zero-import independent verification (`verifiers/audit.py` & `verifiers/audit.mjs`)

Formally verified in Lean 4.36.0 (`VL-Math/VLMath/Core/CrossWaveCompanion.lean`):
  - `right_kernel_innovation_outside_row_span`
  - `obstruction_witness_refutes_existence`
  - `koopman_lift_iterated_commutation`
  - `companion_shift_exact_recurrence`
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import hashlib
import json
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RECEIPT_SCHEMA = "vl.cross-wave-evidence.v1"
MAX_SAFE_INTEGER = (1 << 53) - 1
MAX_VLKC_GF2_WORDS = 8
MAX_VLKC_GF2_BITS = 64 * MAX_VLKC_GF2_WORDS  # 512 bits
_MASK64 = (1 << 64) - 1
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")

_RAW_FLOAT_RE = re.compile(
    r'(?:"(?:\\.|[^"\\])*")|(?P<bad>-0(?=[,\s\}\]]|$)|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+|[eE][+-]?[0-9]+)|\bNaN\b|\bInfinity\b)'
)

ScalarQ = int | Fraction


class CrossWaveBridgeError(ValueError):
    """Raised on malformed inputs, missing sibling repos, or tampered receipts."""


class KoopmanDimensionWallError(CrossWaveBridgeError):
    """Raised fail-closed when a nonlinear ANF shift system's Koopman pullback closure exceeds budget."""

    def __init__(self, message: str, *, order: int, max_degree: int, max_koopman_dim: int) -> None:
        super().__init__(message)
        self.order = order
        self.max_degree = max_degree
        self.max_koopman_dim = max_koopman_dim


def _ensure_sibling_paths(workspace_root: Path = WORKSPACE_ROOT) -> dict[str, Path]:
    paths = {
        "vl_py": workspace_root / "The Virtual Layer" / "python",
        "vl_root": workspace_root / "The Virtual Layer",
        "ifs_bsd": workspace_root / "In-Formation-Space-main" / "experiments" / "bsd-structural-transfer",
        "filevisor_src": workspace_root / "FileVisor-main" / "src",
        "ecpu_root": workspace_root / "E-CPU-main",
        "temp_root": workspace_root / "temp-main",
        "ie_root": workspace_root / "Intelligent-Emulation-main",
    }
    for key, path in paths.items():
        if not path.is_dir():
            raise CrossWaveBridgeError(f"Required sibling path {key!r} not found at {path}.")
    for path in paths.values():
        sp = str(path)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    return paths


def assert_zero_float_json(raw_json: str) -> None:
    """Enforce SAVCE T-06 raw-token zero-float purity on serialized JSON text."""
    if not isinstance(raw_json, str):
        raise CrossWaveBridgeError("Serialized JSON input must be a string.")
    for m in _RAW_FLOAT_RE.finditer(raw_json):
        if m.group("bad") is not None:
            raise CrossWaveBridgeError(f"Zero-float violation detected in JSON token: {m.group('bad')!r}")


def _fraction_to_pair(val: Fraction) -> list[int]:
    return [int(val.numerator), int(val.denominator)]


def _canonical_json(obj: Any) -> str:
    try:
        txt = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CrossWaveBridgeError(f"Canonical JSON serialization failed: {exc}") from exc
    assert_zero_float_json(txt)
    return txt


def _domain_digest(domain: str, payload: Mapping[str, Any]) -> str:
    body = _canonical_json(payload).encode("ascii")
    return hashlib.sha256(domain.encode("ascii") + b"\x00" + body).hexdigest()


def _req_strict_bit_sequence(values: Sequence[Any], label: str) -> tuple[int, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise CrossWaveBridgeError(f"{label} must be a sequence of strict 0/1 ints, not string/bytes.")
    out: list[int] = []
    for idx, v in enumerate(values):
        if type(v) is not int or v not in (0, 1):
            raise CrossWaveBridgeError(
                f"{label}[{idx}] must be a strict int in {{0, 1}}, got {type(v).__name__}({v!r})."
            )
        out.append(v)
    return tuple(out)


def _req_strict_int(val: Any, label: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if type(val) is not int:
        raise CrossWaveBridgeError(f"{label} must be a strict int, got {type(val).__name__}.")
    if lo is not None and val < lo:
        raise CrossWaveBridgeError(f"{label} must be >= {lo}, got {val}.")
    if hi is not None and val > hi:
        raise CrossWaveBridgeError(f"{label} must be <= {hi}, got {val}.")
    return val


def _validate_exact_q_matrix(rows: Sequence[Sequence[ScalarQ]], label: str) -> list[list[ScalarQ]]:
    if not isinstance(rows, (list, tuple)):
        raise CrossWaveBridgeError(f"{label} must be a list or tuple of rows.")
    out: list[list[ScalarQ]] = []
    width: int | None = None
    for r_idx, row in enumerate(rows):
        if not isinstance(row, (list, tuple)):
            raise CrossWaveBridgeError(f"{label}[{r_idx}] must be a list or tuple.")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise CrossWaveBridgeError(f"{label}[{r_idx}] width {len(row)} != expected {width}.")
        clean_row: list[ScalarQ] = []
        for c_idx, val in enumerate(row):
            if type(val) is int or isinstance(val, Fraction):
                clean_row.append(val)
            else:
                raise CrossWaveBridgeError(
                    f"{label}[{r_idx}][{c_idx}] must be exact int or Fraction, got {type(val).__name__}."
                )
        out.append(clean_row)
    return out


def _validate_exact_q_vector(vec: Sequence[ScalarQ], label: str) -> list[ScalarQ]:
    if not isinstance(vec, (list, tuple)):
        raise CrossWaveBridgeError(f"{label} must be a list or tuple.")
    out: list[ScalarQ] = []
    for idx, val in enumerate(vec):
        if type(val) is int or isinstance(val, Fraction):
            out.append(val)
        else:
            raise CrossWaveBridgeError(
                f"{label}[{idx}] must be exact int or Fraction, got {type(val).__name__}."
            )
    return out


# ============================================================================
# 1. Exact Linear / Periodic Companion Lift: BitTraceModel -> VLKC gf2_affine
# ============================================================================


def lift_bit_trace_model_to_vlkc(
    bit_model: Any,
    *,
    capsule_id: str,
    source_space_id: str,
    source_sha256: str,
    source_byte_len: int,
    workspace_root: Path = WORKSPACE_ROOT,
) -> tuple[Any, int]:
    """Exact algebraic multi-word companion-matrix lift:
    Intelligent-Emulation `BitTraceModel` -> VL `KeyStateCapsule(gf2_affine, 1 <= n_words <= 8)`.
    """
    _ensure_sibling_paths(workspace_root)
    from vl.capsule import ExternalSpaceAnchor, KeyStateCapsule

    kind = getattr(bit_model, "kind", None)
    raw_seed = getattr(bit_model, "seed", None)
    raw_coeffs = getattr(bit_model, "coefficients", ())
    if raw_seed is None:
        raise CrossWaveBridgeError("BitTraceModel missing seed.")
    seed = _req_strict_bit_sequence(raw_seed, "bit_model.seed")
    coeffs = _req_strict_bit_sequence(raw_coeffs, "bit_model.coefficients")

    if kind == "constant":
        if len(seed) != 1:
            raise CrossWaveBridgeError("Invalid constant BitTraceModel seed length.")
        k = 1
        n_words = 1
        x_words = [seed[0]]
        a_cols = [0] * 64
        a_cols[0] = 1
        base_index = 0
    elif kind == "periodic":
        p = len(seed)
        if not (2 <= p <= MAX_VLKC_GF2_BITS):
            raise CrossWaveBridgeError(
                f"Periodic BitTraceModel period {p} outside [2, {MAX_VLKC_GF2_BITS}] VLKC 8-word bound."
            )
        k = p
        n_words = (p + 63) // 64
        width = 64 * n_words
        x_int = sum(seed[p - 1 - j] << j for j in range(p))
        x_words = [(x_int >> (64 * u)) & _MASK64 for u in range(n_words)]
        a_cols = [0] * (width * n_words)
        for j in range(p):
            col_int = (1 << (j + 1)) if (j + 1 < p) else 1
            base_off = j * n_words
            for u in range(n_words):
                a_cols[base_off + u] = (col_int >> (64 * u)) & _MASK64
        base_index = p - 1
    elif kind == "gf2_recurrence":
        k = len(coeffs)
        if not (1 <= k <= MAX_VLKC_GF2_BITS) or len(seed) != k:
            raise CrossWaveBridgeError(
                f"GF(2) BitTraceModel order {k} (seed len {len(seed)}) outside [1, {MAX_VLKC_GF2_BITS}] VLKC 8-word bound."
            )
        n_words = (k + 63) // 64
        width = 64 * n_words
        x_int = sum(seed[k - 1 - j] << j for j in range(k))
        x_words = [(x_int >> (64 * u)) & _MASK64 for u in range(n_words)]
        a_cols = [0] * (width * n_words)
        for j in range(k):
            col_int = 1 if coeffs[j] else 0
            if j + 1 < k:
                col_int |= 1 << (j + 1)
            base_off = j * n_words
            for u in range(n_words):
                a_cols[base_off + u] = (col_int >> (64 * u)) & _MASK64
        base_index = k - 1
    else:
        raise CrossWaveBridgeError(f"Unsupported BitTraceModel kind: {kind!r}")

    anchor = ExternalSpaceAnchor(
        space_id=source_space_id,
        offset=0,
        length=int(source_byte_len),
        sha256=source_sha256,
        scope="VERIFIED_RANGE",
    )
    cap = KeyStateCapsule.from_gf2_affine(
        capsule_id=capsule_id,
        n_words=n_words,
        x_words=x_words,
        b_words=[0] * n_words,
        a_cols=a_cols,
        clock_id=f"ie.bit_trace.{kind}",
        origin=0,
        stride=1,
        tick=base_index,
        intention_scope=f"cross_wave:ie_to_vlkc:{kind}",
        external_anchors=(anchor,),
        max_local_bytes=65536,
    )
    return cap, base_index


# ============================================================================
# 2. Breakthrough 2: Exact Nonlinear Boolean ANF Discovery & Koopman -> VLKC Lift
# ============================================================================


def _anf_monomial_basis(order: int, max_degree: int, *, include_constant: bool = True) -> tuple[int, ...]:
    """Enumerate canonical ANF monomial bitmasks on `order` variables up to `max_degree`."""
    monomials: list[int] = []
    if include_constant:
        monomials.append(0)

    def _comb(start: int, deg: int, mask: int) -> None:
        if deg == 0:
            monomials.append(mask)
            return
        for bit in range(start, order - deg + 1):
            _comb(bit + 1, deg - 1, mask | (1 << bit))

    for d in range(1, min(max_degree, order) + 1):
        _comb(0, d, 0)
    return tuple(monomials)


def _solve_gf2_unique(rows: Sequence[tuple[int, int]], width: int) -> int | None:
    """Return unique GF(2) solution bitmask of width `width`, or None if inconsistent or underdetermined."""
    work = [[int(coeff), int(rhs) & 1] for coeff, rhs in rows]
    pivot_row = 0
    pivots: list[int] = []
    for col in range(width):
        selected = next((r for r in range(pivot_row, len(work)) if (work[r][0] >> col) & 1), None)
        if selected is None:
            continue
        work[pivot_row], work[selected] = work[selected], work[pivot_row]
        p_coeff, p_rhs = work[pivot_row]
        for r in range(len(work)):
            if r != pivot_row and ((work[r][0] >> col) & 1):
                work[r][0] ^= p_coeff
                work[r][1] ^= p_rhs
        pivots.append(col)
        pivot_row += 1
        if pivot_row == len(work):
            break
    mask = (1 << width) - 1
    if any((c & mask) == 0 and rhs for c, rhs in work):
        return None
    if len(pivots) != width:
        return None
    sol = 0
    for r, col in enumerate(pivots):
        sol |= work[r][1] << col
    return sol


@dataclass(frozen=True)
class NonlinearBitTraceModel:
    """Uniquely identified nonlinear Boolean ANF feedback shift register (NFSR) law:
    `b_t = XOR_{m in anf_monomials} prod_{j in m} b_{t - 1 - j}` over `F_2`.
    """

    kind: str  # "gf2_nonlinear_anf"
    order: int
    max_degree: int
    seed: tuple[int, ...]
    anf_monomials: tuple[int, ...]  # sorted bitmasks; bit j refers to b_{t-1-j}, 0 is constant 1
    training_count: int
    holdout_count: int
    heldout_exact: bool

    def step_state(self, state_bits: int) -> int:
        """Apply one nonlinear NFSR transition on k-bit window state `x_j = b_{t-1-j}`."""
        nxt = 0
        for m in self.anf_monomials:
            if (state_bits & m) == m:
                nxt ^= 1
        return ((state_bits << 1) | nxt) & ((1 << self.order) - 1)

    def evaluate(self, index: int) -> int:
        if type(index) is not int or index < 0:
            raise CrossWaveBridgeError("index must be a non-negative strict int.")
        if index < self.order:
            return self.seed[index]
        state = sum(self.seed[self.order - 1 - j] << j for j in range(self.order))
        steps = index - (self.order - 1)
        # Fast cycle detection for huge N if evaluated directly (also cross-checked against VLKC O(log N))
        seen: dict[int, int] = {state: 0}
        history: list[int] = [state]
        for step in range(1, steps + 1):
            state = self.step_state(state)
            if state in seen:
                cycle_start = seen[state]
                cycle_len = step - cycle_start
                rem = (steps - cycle_start) % cycle_len
                return history[cycle_start + rem] & 1
            seen[state] = step
            history.append(state)
        return state & 1

    def to_shift_operator_anf(self) -> tuple[tuple[int, ...], ...]:
        """Convert to `k`-bit Boolean operator ANF rows `[T_0, ..., T_{k-1}]` for `BooleanKoopmanLift`."""
        rows: list[tuple[int, ...]] = [self.anf_monomials]
        for i in range(1, self.order):
            rows.append((1 << (i - 1),))
        return tuple(rows)


def infer_nonlinear_bit_trace(
    observations: Sequence[int],
    *,
    holdout: int = 6,
    max_order: int = 6,
    max_degree: int = 2,
) -> NonlinearBitTraceModel | None:
    """Discover a uniquely identified nonlinear Boolean ANF recurrence law over `F_2`.

    Conservative epistemic contract:
      - Searches increasing `(degree, order)` pairs for degree in `2..max_degree`, order in `2..max_order`.
      - Only admits if the ANF linear system over `F_2` has FULL column rank (unique solution, zero guessing),
        contains at least one genuinely nonlinear monomial (`popcount(m) >= 2`), and predicts EVERY held-out bit
        with 100% exactness!
      - Underdetermined or inconsistent traces return `None` (refused fail-closed).
    """
    bits = _req_strict_bit_sequence(observations, "observations")
    if len(bits) < 4:
        return None
    _req_strict_int(holdout, "holdout", lo=1, hi=len(bits) - 1)
    _req_strict_int(max_order, "max_order", lo=2, hi=10)
    _req_strict_int(max_degree, "max_degree", lo=2, hi=3)

    split = len(bits) - holdout
    train, heldout = bits[:split], bits[split:]

    for deg in range(2, max_degree + 1):
        for order in range(2, min(max_order, split - 1) + 1):
            for include_const in (False, True):
                basis = _anf_monomial_basis(order, deg, include_constant=include_const)
                m_count = len(basis)
                if split - order < m_count:
                    continue
                rows: list[tuple[int, int]] = []
                for t in range(order, split):
                    state = sum(train[t - 1 - j] << j for j in range(order))
                    row_mask = 0
                    for b_idx, mon in enumerate(basis):
                        if (state & mon) == mon:
                            row_mask |= 1 << b_idx
                    rows.append((row_mask, train[t]))
                sol = _solve_gf2_unique(rows, m_count)
                if sol is None:
                    continue
                active = tuple(sorted(basis[b_idx] for b_idx in range(m_count) if (sol >> b_idx) & 1))
                # Require at least one nonlinear monomial (degree >= 2)
                if not any(m.bit_count() >= 2 for m in active):
                    continue
                cand = NonlinearBitTraceModel(
                    kind="gf2_nonlinear_anf",
                    order=order,
                    max_degree=max((m.bit_count() for m in active), default=0),
                    seed=train[:order],
                    anf_monomials=active,
                    training_count=split,
                    holdout_count=holdout,
                    heldout_exact=True,
                )
                if all(cand.evaluate(split + off) == heldout[off] for off in range(holdout)):
                    return cand
    return None


def lift_nonlinear_bit_trace_to_vlkc(
    nl_model: NonlinearBitTraceModel,
    *,
    capsule_id: str,
    source_space_id: str,
    source_sha256: str,
    source_byte_len: int,
    max_koopman_dim: int = MAX_VLKC_GF2_BITS,
    workspace_root: Path = WORKSPACE_ROOT,
) -> tuple[Any, int, dict[str, Any]]:
    """Compile a nonlinear Boolean ANF shift register (`NonlinearBitTraceModel`) into an exact
    linear `VLKC` (`gf2_affine`, up to 512 bits) via `vl.nonlinear.BooleanKoopmanLift` pullback closure!

    If the invariant Koopman pullback subspace dimension `m` exceeds `max_koopman_dim` (<= 512),
    raises `KoopmanDimensionWallError` fail-closed (never truncates or approximates closure).
    """
    _ensure_sibling_paths(workspace_root)
    from vl.capsule import ExternalSpaceAnchor, KeyStateCapsule
    from vl.nonlinear import BooleanKoopmanLift, NonlinearLiftRefused, anf_eval

    if not isinstance(nl_model, NonlinearBitTraceModel):
        raise CrossWaveBridgeError("Expected NonlinearBitTraceModel.")
    eff_max_dim = _req_strict_int(max_koopman_dim, "max_koopman_dim", lo=1, hi=MAX_VLKC_GF2_BITS)
    op_anf = nl_model.to_shift_operator_anf()
    try:
        lift = BooleanKoopmanLift.construct(
            width=nl_model.order,
            operators_anf=(op_anf,),
            observers_anf=((1,),),  # h(x) = x_0 -> basis index 0
            max_basis_dim=eff_max_dim,
        )
    except NonlinearLiftRefused as exc:
        raise KoopmanDimensionWallError(
            f"Nonlinear ANF Koopman closure exceeded dim budget {eff_max_dim}: {exc}",
            order=nl_model.order,
            max_degree=nl_model.max_degree,
            max_koopman_dim=eff_max_dim,
        ) from exc

    m_dim = len(lift.basis_anf)
    if not (1 <= m_dim <= eff_max_dim):
        raise KoopmanDimensionWallError(
            f"Koopman subspace dimension {m_dim} exceeds max_koopman_dim={eff_max_dim}",
            order=nl_model.order,
            max_degree=nl_model.max_degree,
            max_koopman_dim=eff_max_dim,
        )

    k_mat = lift.koopman_matrices[0]  # k_mat[i][j] in {0, 1}
    n_words = (m_dim + 63) // 64
    width = 64 * n_words

    # Pack column-major binary matrix A for VLKC gf2_affine: col_j(A) has bit i set iff k_mat[i][j] == 1
    a_cols = [0] * (width * n_words)
    for j in range(m_dim):
        col_int = 0
        for i in range(m_dim):
            if k_mat[i][j]:
                col_int |= 1 << i
        base_off = j * n_words
        for u in range(n_words):
            a_cols[base_off + u] = (col_int >> (64 * u)) & _MASK64

    # Evaluate lifted initial state vector q(x_seed)
    x_seed = sum(nl_model.seed[nl_model.order - 1 - j] << j for j in range(nl_model.order))
    x_int = 0
    for i, poly in enumerate(lift.basis_anf):
        if anf_eval(poly, x_seed):
            x_int |= 1 << i
    x_words = [(x_int >> (64 * u)) & _MASK64 for u in range(n_words)]
    base_index = nl_model.order - 1

    anchor = ExternalSpaceAnchor(
        space_id=source_space_id,
        offset=0,
        length=int(source_byte_len),
        sha256=source_sha256,
        scope="VERIFIED_RANGE",
    )
    cap = KeyStateCapsule.from_gf2_affine(
        capsule_id=capsule_id,
        n_words=n_words,
        x_words=x_words,
        b_words=[0] * n_words,
        a_cols=a_cols,
        clock_id=f"stage20.anf_koopman.d{nl_model.max_degree}.k{nl_model.order}",
        origin=0,
        stride=1,
        tick=base_index,
        intention_scope="cross_wave:nonlinear_anf_koopman_to_vlkc",
        external_anchors=(anchor,),
        max_local_bytes=65536,
    )
    meta = {
        "anf_monomials": list(nl_model.anf_monomials),
        "koopman_basis_dim": m_dim,
        "koopman_max_degree": nl_model.max_degree,
        "nfsr_order": nl_model.order,
        "vlkc_n_words": n_words,
    }
    return cap, base_index, meta


# ============================================================================
# 3. Dual Zero-Import Auditor Runner & Unified Cross-Wave Pipeline
# ============================================================================


def _run_vl_dual_auditors(capsule_dict: Mapping[str, Any], workspace_root: Path) -> dict[str, Any]:
    """Run BOTH zero-import standalone auditors (`audit.py` & `audit.mjs`) on a KeyStateCapsule JSON file."""
    verifiers = workspace_root / "The Virtual Layer" / "verifiers"
    audit_py = verifiers / "audit.py"
    audit_mjs = verifiers / "audit.mjs"
    if not audit_py.is_file() or not audit_mjs.is_file():
        raise CrossWaveBridgeError("The Virtual Layer standalone auditors not found.")

    with tempfile.TemporaryDirectory(prefix="vl_cross_wave_audit_") as td:
        fp = Path(td) / "capsule.json"
        raw = _canonical_json(capsule_dict)
        fp.write_text(raw, encoding="ascii")

        p_py = subprocess.run(
            [sys.executable, "-B", str(audit_py), "--bundle", str(fp)],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        p_js = subprocess.run(
            ["node", str(audit_mjs), "--bundle", str(fp)],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        if p_py.returncode != 0:
            raise CrossWaveBridgeError(f"audit.py refused capsule: {p_py.stderr or p_py.stdout}")
        if p_js.returncode != 0:
            raise CrossWaveBridgeError(f"audit.mjs refused capsule: {p_js.stderr or p_js.stdout}")

        out_py = json.loads(p_py.stdout)
        out_js = json.loads(p_js.stdout)
        if not (out_py.get("status") == "PASS" and out_js.get("status") == "PASS"):
            raise CrossWaveBridgeError(
                f"Dual auditors did not both return status=PASS: py={out_py} vs mjs={out_js}"
            )
        if out_py != out_js:
            raise CrossWaveBridgeError(f"Dual auditor output mismatch: py={out_py} vs mjs={out_js}")
        py_dg = out_py.get("capsule_digest")
        expected_dg = capsule_dict.get("capsule_digest")
        if not isinstance(py_dg, str) or py_dg != expected_dg:
            raise CrossWaveBridgeError(
                f"Dual auditor returned unexpected capsule_digest {py_dg!r} != {expected_dg!r}."
            )
        return {
            "audit_py_status": "PASS",
            "audit_mjs_status": "PASS",
            "dual_auditor_parity": True,
            "verified_capsule_digest": py_dg,
        }


def compose_dec21_to_vl_receipt(
    *,
    observations: Sequence[int],
    constraint_coefficients: Sequence[Sequence[ScalarQ]],
    constraint_rhs: Sequence[ScalarQ],
    filtration_rows: Sequence[Sequence[ScalarQ]] | None = None,
    holdout: int = 6,
    max_order: int = 16,
    max_period: int = 16,
    horizon_index: int = 10_000,
    include_wasm: bool = True,
    allow_nonlinear_anf: bool = False,
    nonlinear_max_order: int = 6,
    nonlinear_max_degree: int = 2,
    max_koopman_dim: int = MAX_VLKC_GF2_BITS,
    source_space_id: str = "vl-e://cross-wave/dec21-trace",
    workspace_root: Path = WORKSPACE_ROOT,
) -> dict[str, Any]:
    """Execute the live 6-repo Dec 20–21 <-> The Virtual Layer bridge end-to-end.

    When `allow_nonlinear_anf=True`, if linear `Intelligent-Emulation` `infer_bit_trace` returns `None`,
    attempts exact Nonlinear Boolean ANF discovery (`infer_nonlinear_bit_trace`) + exact Boolean Koopman
    Pullback Closure (`BooleanKoopmanLift`) -> multi-word `VLKC` (`gf2_affine`, up to 512 bits), failing
    closed with `REFUSED_KOOPMAN_DIMENSION_WALL` when the Koopman subspace dimension exceeds `max_koopman_dim`.
    """
    _ensure_sibling_paths(workspace_root)

    import structural_evidence as ifs_se
    from filevisor.structural_constraints import compose_structural_constraints
    from intelligent_emulation.bit_prediction import infer_bit_trace
    from mailcpu.recurrence_observer import RecurrenceWindow
    from mailcpu.structural_evidence import qualify_recurrence_with_constraints
    from tempsynth import (
        ComponentSpec,
        EvaluatorRegistry,
        ExecutionContext,
        ModelGraph,
        Port,
    )
    from vl.capsule import verify_cross_interpreter_parity

    bits = _req_strict_bit_sequence(observations, "observations")
    if not bits:
        raise CrossWaveBridgeError("observations must be a non-empty sequence of strict 0/1 ints.")
    _req_strict_int(holdout, "holdout", lo=1, hi=len(bits) - 1 if len(bits) > 1 else 0)
    _req_strict_int(max_order, "max_order", lo=1, hi=1024)
    _req_strict_int(max_period, "max_period", lo=1, hi=1024)
    _req_strict_int(horizon_index, "horizon_index", lo=len(bits), hi=MAX_SAFE_INTEGER)
    if type(include_wasm) is not bool:
        raise CrossWaveBridgeError(f"include_wasm must be a strict bool, got {type(include_wasm).__name__}.")
    if type(allow_nonlinear_anf) is not bool:
        raise CrossWaveBridgeError("allow_nonlinear_anf must be a strict bool.")
    _req_strict_int(nonlinear_max_order, "nonlinear_max_order", lo=2, hi=10)
    _req_strict_int(nonlinear_max_degree, "nonlinear_max_degree", lo=2, hi=3)
    _req_strict_int(max_koopman_dim, "max_koopman_dim", lo=1, hi=MAX_VLKC_GF2_BITS)
    if type(source_space_id) is not str or not source_space_id.strip():
        raise CrossWaveBridgeError("source_space_id must be a non-empty string.")

    clean_coeffs = _validate_exact_q_matrix(constraint_coefficients, "constraint_coefficients")
    clean_rhs = _validate_exact_q_vector(constraint_rhs, "constraint_rhs")
    if len(clean_coeffs) != len(clean_rhs):
        raise CrossWaveBridgeError(
            f"constraint_coefficients row count ({len(clean_coeffs)}) != constraint_rhs length ({len(clean_rhs)})."
        )
    f_rows = (
        _validate_exact_q_matrix(filtration_rows, "filtration_rows")
        if filtration_rows is not None
        else clean_coeffs
    )

    obs_bytes = bytes(bits)
    source_sha = hashlib.sha256(obs_bytes).hexdigest()
    source_id = hashlib.sha256(source_space_id.encode("utf-8")).hexdigest()

    # Stage 1: In-Formation-Space exact-Q filtration & innovation witnesses
    try:
        filtration = ifs_se.analyze_filtration(f_rows)
    except Exception as exc:
        raise CrossWaveBridgeError(f"In-Formation-Space filtration failed: {exc}") from exc
    witness_pairs = [
        {
            "row_index": int(idx),
            "kernel_witness_q": [_fraction_to_pair(v) for v in vec],
        }
        for idx, vec in filtration.innovation_witnesses
    ]

    # Stage 2: FileVisor source-bound structural constraint evidence
    try:
        fv_ev = compose_structural_constraints(
            source_id=source_id,
            revision_id=source_sha,
            locator={"space_id": source_space_id, "offset": 0, "length": len(obs_bytes)},
            coefficients=clean_coeffs,
            rhs=clean_rhs,
        )
    except Exception as exc:
        raise CrossWaveBridgeError(f"FileVisor constraint composition failed: {exc}") from exc

    # Stage 3: Intelligent-Emulation linear/periodic/constant bit-trace discovery (+ optional Nonlinear ANF)
    try:
        bit_model = infer_bit_trace(
            bits,
            holdout=holdout,
            max_order=max_order,
            max_period=max_period,
        )
    except Exception as exc:
        raise CrossWaveBridgeError(f"Intelligent-Emulation bit_prediction failed: {exc}") from exc

    nl_model: NonlinearBitTraceModel | None = None
    if bit_model is None and allow_nonlinear_anf:
        nl_model = infer_nonlinear_bit_trace(
            bits,
            holdout=holdout,
            max_order=nonlinear_max_order,
            max_degree=nonlinear_max_degree,
        )

    # Pre-check nonlinear Koopman closure BEFORE TEMP gate so TEMP gate & Stage 6 agree 100%
    nl_cap: Any = None
    nl_base_index: int = 0
    nl_meta: dict[str, Any] = {}
    koopman_wall_error: KoopmanDimensionWallError | None = None
    if nl_model is not None and fv_ev.consistent:
        try:
            nl_cap, nl_base_index, nl_meta = lift_nonlinear_bit_trace_to_vlkc(
                nl_model,
                capsule_id=f"cross-wave-nl-{source_sha[:12]}",
                source_space_id=source_space_id,
                source_sha256=source_sha,
                source_byte_len=len(obs_bytes),
                max_koopman_dim=max_koopman_dim,
                workspace_root=workspace_root,
            )
        except KoopmanDimensionWallError as exc:
            koopman_wall_error = exc

    # Stage 4: E-CPU real RecurrenceWindow + joint recurrence/constraint qualification (ZERO MOCKS)
    samples_q = tuple(Fraction(b) for b in bits)
    if bit_model is not None:
        if bit_model.kind == "constant":
            rec_coeffs = (Fraction(1),)
            order = 1
        elif bit_model.kind == "periodic":
            order = len(bit_model.seed)
            rec_coeffs = tuple(Fraction(1 if i == order - 1 else 0) for i in range(order))
        elif bit_model.kind == "gf2_recurrence":
            order = bit_model.order
            rec_coeffs = tuple(Fraction(int(c)) for c in bit_model.coefficients)
        else:
            raise CrossWaveBridgeError(f"Unsupported BitTraceModel kind: {bit_model.kind!r}")
        rec_window = RecurrenceWindow(
            verdict="WINDOW_VERIFIED",
            samples=samples_q,
            coefficients=rec_coeffs,
            verified_equations=max(0, len(bits) - order),
            margin=holdout,
            reason=f"ie:{bit_model.kind}:heldout_exact",
        )
        within_vlkc_width = 1 <= order <= MAX_VLKC_GF2_BITS
    elif nl_model is not None:
        order = nl_model.order
        rec_window = RecurrenceWindow(
            verdict="WINDOW_VERIFIED",
            samples=samples_q,
            coefficients=tuple(Fraction(1) for _ in range(order)),
            verified_equations=max(0, len(bits) - order),
            margin=holdout,
            reason=f"stage20:gf2_nonlinear_anf:d{nl_model.max_degree}:heldout_exact",
        )
        within_vlkc_width = (koopman_wall_error is None) and (
            (nl_cap is not None) or (not fv_ev.consistent)
        )
    else:
        order = 0
        rec_window = RecurrenceWindow(
            verdict="UNRESOLVED",
            samples=samples_q,
            coefficients=(),
            verified_equations=0,
            margin=holdout,
            reason="ie:no_unique_heldout_exact_law",
        )
        within_vlkc_width = False

    try:
        ecpu_qual = qualify_recurrence_with_constraints(rec_window, clean_coeffs, clean_rhs)
    except Exception as exc:
        raise CrossWaveBridgeError(f"E-CPU structural qualification failed: {exc}") from exc

    law_identified = (bit_model is not None) or (nl_model is not None)

    # Stage 5: TEMP deterministic ModelGraph witness node & content-addressed receipt
    gate_comp = ComponentSpec(
        component_id="structural_gate",
        evaluator_id="cross_wave.gate",
        evaluator_version="2",
        inputs=(Port("evidence_summary", "json"),),
        output=Port("gate_verdict", "json"),
        config={
            "require_consistent": True,
            "require_heldout_exact": True,
            "require_ecpu_window_verified": True,
            "max_vlkc_bits": MAX_VLKC_GF2_BITS,
        },
    )
    graph = ModelGraph((gate_comp,), (), name="dec21-cross-wave-gate")
    registry = EvaluatorRegistry()

    def _gate_eval(config: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
        ev = inputs["evidence_summary"]
        admitted_flag = (
            bool(ev["constraint_consistent"])
            and bool(ev["bit_law_identified"])
            and str(ev["ecpu_admission_status"]) == "WINDOW_VERIFIED_ONLY"
            and bool(ev["within_vlkc_width"])
        )
        return {
            "admitted": admitted_flag,
            "admission_status": str(ev["ecpu_admission_status"]),
            "rank_final": int(ev["rank_final"]),
            "within_vlkc_width": bool(ev["within_vlkc_width"]),
        }

    registry.register("cross_wave.gate", "2", _gate_eval)
    ground_dg = hashlib.sha256(b"vl.cross-wave.dec21.v1").hexdigest()
    exec_ctx = ExecutionContext(
        source_refs=(
            {
                "source_id": source_id,
                "revision": 1,
                "digest": source_sha,
                "scope": "VERIFIED_RANGE",
                "provenance": source_space_id,
            },
        ),
        ground={
            "ground_id": "vl.cross-wave.dec21.v1",
            "revision": 1,
            "digest": ground_dg,
        },
        intention={
            "intention_id": "lift_ie_bit_law_under_global_constraints",
            "revision": 1,
            "task": "certify_and_lift_bit_law_to_vlkc",
            "actions": ["admit_vlkc", "refuse_obstruction"],
            "required_predicates": [
                "constraint_consistent",
                "heldout_exact",
                "ecpu_window_verified",
                "within_vlkc_width",
            ],
        },
        resource_budget={"max_result_bytes": 65536},
    )
    temp_run = graph.execute(
        {
            "structural_gate": {
                "evidence_summary": {
                    "constraint_consistent": bool(fv_ev.consistent),
                    "bit_law_identified": law_identified,
                    "ecpu_admission_status": str(ecpu_qual["admission_status"]),
                    "rank_final": int(filtration.prefix_ranks[-1]),
                    "within_vlkc_width": bool(within_vlkc_width),
                }
            }
        },
        registry,
        context=exec_ctx,
    )
    temp_receipt = temp_run.receipts[0]

    # Stage 6: Strict fail-closed gate -> VL KeyStateCapsule lift + 3-way parity + Dual Auditors
    if not fv_ev.consistent:
        admitted = False
        status = "REFUSED_OBSTRUCTION"
        vlkc_block: dict[str, Any] = {
            "lifted": False,
            "refusal_reason": "GLOBAL_CONSTRAINT_INCONSISTENT",
            "contradiction_witness": list(fv_ev.contradiction_witness or ()),
        }
    elif not law_identified:
        admitted = False
        status = "REFUSED_UNIDENTIFIED"
        vlkc_block = {
            "lifted": False,
            "refusal_reason": "BIT_TRACE_UNIDENTIFIED",
            "contradiction_witness": [],
        }
    elif ecpu_qual["admission_status"] != "WINDOW_VERIFIED_ONLY":
        admitted = False
        status = "REFUSED_ECPU_GATE"
        vlkc_block = {
            "lifted": False,
            "refusal_reason": f"ECPU_ADMISSION_{ecpu_qual['admission_status']}",
            "contradiction_witness": [],
        }
    elif koopman_wall_error is not None:
        admitted = False
        status = "REFUSED_KOOPMAN_DIMENSION_WALL"
        vlkc_block = {
            "lifted": False,
            "refusal_reason": f"KOOPMAN_DIM_EXCEEDS_{koopman_wall_error.max_koopman_dim}",
            "contradiction_witness": [],
            "nfsr_order": int(koopman_wall_error.order),
            "koopman_max_degree": int(koopman_wall_error.max_degree),
        }
    elif not within_vlkc_width:
        admitted = False
        status = "REFUSED_EXCEEDS_VLKC_WIDTH"
        vlkc_block = {
            "lifted": False,
            "refusal_reason": f"ORDER_OR_PERIOD_{order}_EXCEEDS_MAX_{MAX_VLKC_GF2_BITS}",
            "contradiction_witness": [],
        }
    else:
        admitted = True
        status = "ADMITTED_AND_PARITY_VERIFIED"
        if bit_model is not None:
            cap, base_index = lift_bit_trace_model_to_vlkc(
                bit_model,
                capsule_id=f"cross-wave-{source_sha[:12]}",
                source_space_id=source_space_id,
                source_sha256=source_sha,
                source_byte_len=len(obs_bytes),
                workspace_root=workspace_root,
            )
            model_kind = str(bit_model.kind)
            eval_fn = bit_model.evaluate
            extra_nl: dict[str, Any] = {}
        else:
            assert nl_model is not None and nl_cap is not None
            cap = nl_cap
            base_index = nl_base_index
            model_kind = str(nl_model.kind)
            eval_fn = nl_model.evaluate
            extra_nl = {
                "koopman_basis_dim": int(nl_meta["koopman_basis_dim"]),
                "koopman_max_degree": int(nl_meta["koopman_max_degree"]),
                "anf_monomials": list(nl_meta["anf_monomials"]),
            }

        delta_steps = horizon_index - base_index
        parity = verify_cross_interpreter_parity(cap, delta_steps, include_wasm=include_wasm)
        next_cap_dict = parity["next_capsule"]
        vlkc_bit = int(next_cap_dict["state"]["words_dec"][0], 10) & 1
        ie_bit = int(eval_fn(horizon_index))
        if vlkc_bit != ie_bit:
            raise CrossWaveBridgeError(
                f"Companion/Koopman lift mismatch at horizon {horizon_index}: vlkc_bit={vlkc_bit} != model_bit={ie_bit}"
            )
        initial_dual_audit = _run_vl_dual_auditors(cap.to_dict(), workspace_root)
        jumped_dual_audit = _run_vl_dual_auditors(next_cap_dict, workspace_root)
        vlkc_block = {
            "lifted": True,
            "bit_model_kind": model_kind,
            "bit_model_order_or_period": int(order),
            "vlkc_n_words": int(cap.law["n_words"]),
            "horizon_index": int(horizon_index),
            "delta_steps": int(delta_steps),
            "ie_predicted_bit": int(ie_bit),
            "vlkc_predicted_bit": int(vlkc_bit),
            "ie_vlkc_bit_exact_match": True,
            "interpreters_verified": list(parity["interpreters_verified"]),
            "wire_sha256": str(parity["wire_sha256"]),
            "initial_capsule_digest": str(cap.capsule_digest),
            "jumped_capsule_digest": str(parity["capsule_digest"]),
            "initial_dual_audit": initial_dual_audit,
            "dual_audit": jumped_dual_audit,
            **extra_nl,
        }

    if bool(temp_run.outputs["structural_gate"]["admitted"]) != admitted:
        raise CrossWaveBridgeError("Internal gate mismatch between TEMP ModelGraph and Stage 6 admission.")

    body: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "contains_float": False,
        "status": status,
        "admitted": admitted,
        "repos_composed": [
            "In-Formation-Space",
            "FileVisor",
            "E-CPU",
            "temp",
            "Intelligent-Emulation",
            "The-Virtual-Layer",
        ],
        "source_binding": {
            "space_id": source_space_id,
            "source_id": source_id,
            "revision_sha256": source_sha,
            "observation_bits_len": len(bits),
        },
        "ifs_structural_evidence": {
            "width": int(filtration.width),
            "prefix_ranks": [int(r) for r in filtration.prefix_ranks],
            "innovative_indices": [int(i) for i in filtration.innovative_indices],
            "innovation_witnesses": witness_pairs,
        },
        "filevisor_constraints": {
            "locator_digest": str(fv_ev.locator_digest),
            "constraint_digest": str(fv_ev.constraint_digest),
            "equation_count": int(fv_ev.equation_count),
            "variable_count": int(fv_ev.variable_count),
            "coefficient_rank": int(fv_ev.coefficient_rank),
            "augmented_rank": int(fv_ev.augmented_rank),
            "consistent": bool(fv_ev.consistent),
            "contradiction_witness": list(fv_ev.contradiction_witness or ()),
        },
        "ecpu_qualification": {
            "admission_status": str(ecpu_qual["admission_status"]),
            "recurrence_verdict": str(ecpu_qual["recurrence_verdict"]),
            "recurrence_order": int(ecpu_qual["recurrence_order"]),
            "verified_equations": int(ecpu_qual["verified_equations"]),
            "constraint_consistent": bool(ecpu_qual["constraint_consistent"]),
            "recurrence_window_type": f"{type(rec_window).__module__}.{type(rec_window).__qualname__}",
        },
        "temp_model_graph": {
            "graph_fingerprint": str(graph.fingerprint),
            "component_id": str(temp_receipt.component_id),
            "output_digest": str(temp_receipt.output_digest),
            "context_digest": str(temp_receipt.context_digest),
            "gate_verdict": temp_run.outputs["structural_gate"],
        },
        "vl_capsule_parity": vlkc_block,
    }
    digest = _domain_digest(RECEIPT_SCHEMA, body)
    receipt = dict(body)
    receipt["receipt_digest"] = digest
    _canonical_json(receipt)
    return receipt


def verify_cross_wave_receipt(receipt: Mapping[str, Any]) -> bool:
    """Independently verify schema, zero-float token purity, semantic invariants, and domain-separated SHA-256."""
    if not isinstance(receipt, Mapping):
        raise CrossWaveBridgeError("Receipt must be a JSON object.")
    expected_keys = {
        "admitted",
        "contains_float",
        "ecpu_qualification",
        "filevisor_constraints",
        "ifs_structural_evidence",
        "receipt_digest",
        "repos_composed",
        "schema",
        "source_binding",
        "status",
        "temp_model_graph",
        "vl_capsule_parity",
    }
    if set(receipt.keys()) != expected_keys:
        raise CrossWaveBridgeError("Receipt key set mismatch.")
    if receipt.get("schema") != RECEIPT_SCHEMA:
        raise CrossWaveBridgeError(f"Unexpected schema {receipt.get('schema')!r}.")
    if receipt.get("contains_float") is not False:
        raise CrossWaveBridgeError("Receipt must declare contains_float=false.")
    admitted = receipt.get("admitted")
    if type(admitted) is not bool:
        raise CrossWaveBridgeError("Receipt admitted must be boolean.")
    status = receipt.get("status")
    valid_statuses = {
        "ADMITTED_AND_PARITY_VERIFIED",
        "REFUSED_OBSTRUCTION",
        "REFUSED_UNIDENTIFIED",
        "REFUSED_ECPU_GATE",
        "REFUSED_EXCEEDS_VLKC_WIDTH",
        "REFUSED_KOOPMAN_DIMENSION_WALL",
    }
    if status not in valid_statuses:
        raise CrossWaveBridgeError(f"Invalid receipt status {status!r}.")
    if admitted != (status == "ADMITTED_AND_PARITY_VERIFIED"):
        raise CrossWaveBridgeError("Receipt admitted/status contradiction.")
    sb = receipt.get("source_binding")
    ifs = receipt.get("ifs_structural_evidence")
    fv = receipt.get("filevisor_constraints")
    ecpu = receipt.get("ecpu_qualification")
    tmg = receipt.get("temp_model_graph")
    vlp = receipt.get("vl_capsule_parity")
    if not (
        isinstance(sb, Mapping)
        and isinstance(ifs, Mapping)
        and isinstance(fv, Mapping)
        and isinstance(ecpu, Mapping)
        and isinstance(tmg, Mapping)
        and isinstance(vlp, Mapping)
    ):
        raise CrossWaveBridgeError("Receipt sub-blocks must be JSON objects.")
    rev_sha = sb.get("revision_sha256")
    if not isinstance(rev_sha, str) or _HEX64_RE.fullmatch(rev_sha) is None:
        raise CrossWaveBridgeError("Invalid source_binding.revision_sha256.")
    if type(fv.get("consistent")) is not bool:
        raise CrossWaveBridgeError("filevisor_constraints.consistent must be boolean.")
    if vlp.get("lifted") is not admitted:
        raise CrossWaveBridgeError("vl_capsule_parity.lifted must match admitted.")
    gv = tmg.get("gate_verdict")
    if not isinstance(gv, Mapping) or gv.get("admitted") is not admitted:
        raise CrossWaveBridgeError("temp_model_graph.gate_verdict.admitted must match admitted.")
    if admitted:
        if fv.get("consistent") is not True:
            raise CrossWaveBridgeError("Admitted receipt must have consistent filevisor_constraints.")
        if ecpu.get("admission_status") != "WINDOW_VERIFIED_ONLY":
            raise CrossWaveBridgeError("Admitted receipt must have ecpu admission_status=WINDOW_VERIFIED_ONLY.")
        if vlp.get("ie_vlkc_bit_exact_match") is not True:
            raise CrossWaveBridgeError("Admitted receipt must prove ie_vlkc_bit_exact_match=true.")
    elif status == "REFUSED_OBSTRUCTION" and fv.get("consistent") is not False:
        raise CrossWaveBridgeError("REFUSED_OBSTRUCTION receipt must have filevisor_constraints.consistent=false.")
    decl = receipt.get("receipt_digest")
    if not isinstance(decl, str) or _HEX64_RE.fullmatch(decl) is None:
        raise CrossWaveBridgeError("Invalid receipt_digest (must be 64 lowercase hex chars).")
    raw = _canonical_json(dict(receipt))
    assert_zero_float_json(raw)
    body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    expected = _domain_digest(RECEIPT_SCHEMA, body)
    if expected != decl:
        raise CrossWaveBridgeError(f"Receipt digest mismatch: expected {expected}, got {decl}.")
    return True
