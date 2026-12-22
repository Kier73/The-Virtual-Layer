r"""Stage 20 — Unified Multi-Cycle Recursive Compounding Capability Loop & Benchmark
(`adapters/ecosystem_bridge/compounding_loop.py`).

Closes the full autonomous G6/G7 capability loop across 11 live VL-E repositories (ZERO mocks,
strict SAVCE T-06 zero-float purity, dual-audited `vl.compounding-loop.v1`):

  Observe (Structural-Vision + FileVisor)
    -> Synthesize (temp zero-float Q16 CEGIS + Intelligent-Emulation + Stage 20 ANF-Koopman + V.I.P)
    -> Obstruct / Certify (In-Formation-Space + VLD Genomic-Algebra Sheaf H^1 + VL-Math Lean 4.36.0)
    -> Compile / Realize (.gtnd polyploid cartridge + VLKC 3-way Python/Rust/WASM + vDNA-Lang .vdnat)
    -> Self-Expand (compounding skill library M_{t+1} = M_t U {C_t} accelerating future CEGIS with 0 forgetting)

Governing Equations:
  1. Epistemic Admission Gate:
       Admit(C_t) <=> Consistent_Q(A, b) & (H^1_ppm(M_t U {C_t}) <= tau)
                      & CEGIS_Exact(Q16_t) & Ribosome_0LSB(vDNA_t)
                      & VLKC_3WayParity(K_t) & (contains_float == False)
  2. Monotonic Capability Compounding:
       SolveRate(Compounding | budget B) > SolveRate(ColdStart | budget B)
  3. Zero Catastrophic Forgetting:
       forall t, forall i < t: ReplayError(Skill_i | M_t) == 0 LSB
  4. Adversarial Fail-Closed Immunity:
       Refused(Adv_k) => Digest(M_{after}) == Digest(M_{before})
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from adapters.ecosystem_bridge.cross_wave_bridge import (
    CrossWaveBridgeError,
    KoopmanDimensionWallError,
    MAX_VLKC_GF2_BITS,
    assert_zero_float_json,
    compose_dec21_to_vl_receipt,
    verify_cross_wave_receipt,
)
from adapters.ecosystem_bridge.structural_vision_bridge import (
    analyze_affine_obstructions,
    plan_weighted_matroid_acquisition,
)
from adapters.ecosystem_bridge.vlmath_bridge import (
    discover_vlmath_repo,
    inspect_lean_module,
)
from vl.canonical import domain_digest, validate_canonical_metadata_v1
from vl.capsule import KeyStateCapsule

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
COMPOUNDING_LOOP_SCHEMA = "vl.compounding-loop.v1"
GTND_POLYPLOID_DIM = 512
GTND_SLICE_WIDTH = 64  # 8 disjoint orthogonal domain slots * 64 = 512


class CompoundingLoopError(ValueError):
    """Raised on invalid compounding loop configurations, missing live repos, or tampered receipts."""


def _ensure_all_sibling_paths(workspace_root: Path = WORKSPACE_ROOT) -> dict[str, Path]:
    paths = {
        "vl_py": workspace_root / "The Virtual Layer" / "python",
        "vl_root": workspace_root / "The Virtual Layer",
        "sv_src": workspace_root / "Structural-Vision-main" / "src",
        "fv_src": workspace_root / "FileVisor-main" / "src",
        "ifs_bsd": workspace_root / "In-Formation-Space-main" / "experiments" / "bsd-structural-transfer",
        "ecpu_root": workspace_root / "E-CPU-main",
        "temp_root": workspace_root / "temp-main",
        "ie_root": workspace_root / "Intelligent-Emulation-main",
        "vip_src": workspace_root / "V.I.P" / "src",
        "vld_ga_src": workspace_root / "VLD Genomic-Algebra" / "src",
        "vdna_stage1": workspace_root / "vDNA-Lang" / "reference" / "stage1",
        "vlmath_root": workspace_root / "VL-Math",
    }
    for key, p in paths.items():
        if not p.is_dir():
            raise CompoundingLoopError(f"Required live sibling path {key!r} missing at {p}.")
    for key, p in paths.items():
        if key in ("vl_root", "vlmath_root"):
            continue
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    return paths


def _load_vdna_ref(workspace_root: Path) -> Any:
    p = workspace_root / "vDNA-Lang" / "reference" / "stage1" / "vdna_ref.py"
    name = "_vl_stage20_live_vdna_ref"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise CompoundingLoopError(f"Unable to load vdna_ref.py from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _dual_audit_json(payload: Mapping[str, Any], workspace_root: Path) -> dict[str, Any]:
    """Run BOTH zero-import standalone auditors (`audit.py` & `audit.mjs`) on any supported bundle."""
    verifiers = workspace_root / "The Virtual Layer" / "verifiers"
    audit_py = verifiers / "audit.py"
    audit_mjs = verifiers / "audit.mjs"
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    assert_zero_float_json(raw)
    with tempfile.TemporaryDirectory(prefix="vl_stage20_audit_") as td:
        fp = Path(td) / "bundle.json"
        fp.write_text(raw, encoding="ascii")
        p_py = subprocess.run(
            [sys.executable, "-B", str(audit_py), "--bundle", str(fp)],
            capture_output=True, text=True, check=False, timeout=20,
        )
        p_js = subprocess.run(
            ["node", str(audit_mjs), "--bundle", str(fp)],
            capture_output=True, text=True, check=False, timeout=20,
        )
        if p_py.returncode != 0:
            raise CompoundingLoopError(f"audit.py failed: {p_py.stderr or p_py.stdout}")
        if p_js.returncode != 0:
            raise CompoundingLoopError(f"audit.mjs failed: {p_js.stderr or p_js.stdout}")
        out_py = json.loads(p_py.stdout)
        out_js = json.loads(p_js.stdout)
        if out_py != out_js or out_py.get("status") != "PASS":
            raise CompoundingLoopError(f"Dual auditor parity failure: py={out_py} vs js={out_js}")
        return out_py


# ============================================================================
# 1. Exact Q16.16 Compositional Circuit Algebra (Zero-Float Skill Reuse)
# ============================================================================


def _compose_binary_skill_on_inputs(
    sub_net: Any,
    in_dim: int,
    wire_a: int,
    wire_b: int,
    passthrough_wires: tuple[int, ...],
    combiner_net: Any,
    name: str,
) -> Any:
    """Algebraically compose two verified Q16Networks into a single zero-float multi-layer Q16Network:
    computes `h = sub_net(x[wire_a], x[wire_b])` in parallel with exact identity passthrough wires,
    then feeds `(h, x[passthrough...])` into `combiner_net` (0 approximation error, exact Q16.16!).
    """
    from tempsynth.q16 import Q16Layer, Q16Network, Q16_SCALE

    # Build routing + sub_net layers while preserving passthrough bits unchanged (all Boolean inputs are {0, S},
    # and step(x - S/2) == x identically on {0, S}!).
    layers = []
    # Layer 0..len(sub_net.layers)-1: run sub_net on (wire_a, wire_b) while carrying passthrough wires
    cur_width = in_dim
    pt_indices = list(passthrough_wires)

    for l_idx, sl in enumerate(sub_net.layers):
        if sl.activation not in ("linear", "relu", "step", "hard_tanh"):
            raise CompoundingLoopError(
                f"Passthrough composition requires {{0, S}}-preserving activation, got {sl.activation!r}."
            )
        n_pt = len(pt_indices)
        rows = []
        biases = []
        # Sub-net rows
        for r_idx, b_val in enumerate(sl.biases):
            row = [0] * cur_width
            if l_idx == 0:
                if hasattr(sl, "weights"):
                    row[wire_a] = sl.weights[r_idx][0]
                    row[wire_b] = sl.weights[r_idx][1]
                else:
                    for c_i, w in sl.connections[r_idx]:
                        row[wire_a if c_i == 0 else wire_b] = w
            else:
                if hasattr(sl, "weights"):
                    for c_i, w in enumerate(sl.weights[r_idx]):
                        row[c_i] = w
                else:
                    for c_i, w in sl.connections[r_idx]:
                        row[c_i] = w
            rows.append(tuple(row))
            biases.append(b_val)
        # Passthrough identity rows (step(x - S/2) preserves {0, S} identically!)
        for k_pt, src_col in enumerate(pt_indices):
            row = [0] * cur_width
            row[src_col] = Q16_SCALE
            rows.append(tuple(row))
            biases.append(-32768 if sl.activation == "step" else 0)
        layers.append(Q16Layer(weights=tuple(rows), biases=tuple(biases), activation=sl.activation))
        sub_out = sl.output_size
        cur_width = sub_out + n_pt
        pt_indices = list(range(sub_out, cur_width))

    # Append combiner_net layers operating on [sub_out_0, pt_0, ...]
    for cl in combiner_net.layers:
        if hasattr(cl, "weights"):
            layers.append(cl)
        else:
            dense = [[0] * cl.input_size for _ in range(cl.output_size)]
            for r_i, terms in enumerate(cl.connections):
                for c_i, w in terms:
                    dense[r_i][c_i] = w
            layers.append(Q16Layer(weights=tuple(tuple(r) for r in dense), biases=cl.biases, activation=cl.activation))

    return Q16Network(input_size=in_dim, layers=tuple(layers), name=name)


def _compose_parallel_pair_into_combiner(
    left_net: Any,
    right_net: Any,
    combiner_net: Any,
    name: str,
) -> Any:
    """Compose two verified 2-input Q16Networks in parallel on `(x0,x1)` and `(x2,x3)` into `combiner_net`."""
    from tempsynth.q16 import Q16Layer, Q16Network

    if len(left_net.layers) != len(right_net.layers):
        raise CompoundingLoopError(
            f"Parallel pair composition requires equal layer depth ({len(left_net.layers)} != {len(right_net.layers)})."
        )
    layers = []
    for l_idx, (ll, rl) in enumerate(zip(left_net.layers, right_net.layers)):
        if ll.activation != rl.activation:
            raise CompoundingLoopError(
                f"Parallel pair layer {l_idx} activation mismatch ({ll.activation!r} != {rl.activation!r})."
            )
        lw = ll.weights if hasattr(ll, "weights") else _sparse_to_dense(ll)
        rw = rl.weights if hasattr(rl, "weights") else _sparse_to_dense(rl)
        l_in, r_in = ll.input_size, rl.input_size
        rows = []
        for r in lw:
            rows.append(tuple(r) + (0,) * r_in)
        for r in rw:
            rows.append((0,) * l_in + tuple(r))
        biases = tuple(ll.biases) + tuple(rl.biases)
        layers.append(Q16Layer(weights=tuple(rows), biases=biases, activation=ll.activation))
    for cl in combiner_net.layers:
        cw = cl.weights if hasattr(cl, "weights") else _sparse_to_dense(cl)
        layers.append(Q16Layer(weights=cw, biases=cl.biases, activation=cl.activation))
    return Q16Network(input_size=4, layers=tuple(layers), name=name)


def _sparse_to_dense(layer: Any) -> tuple[tuple[int, ...], ...]:
    dense = [[0] * layer.input_size for _ in range(layer.output_size)]
    for r_i, terms in enumerate(layer.connections):
        for c_i, w in terms:
            dense[r_i][c_i] = w
    return tuple(tuple(r) for r in dense)


def _make_q16_graph(net: Any, comp_id: str = "skill_q16") -> Any:
    from tempsynth import ComponentSpec, ModelGraph, Port

    comp = ComponentSpec(
        component_id=comp_id,
        evaluator_id="q16_network",
        evaluator_version="1",
        inputs=(Port("values_q16", "number_vector"),),
        output=Port("out_q16", "number_vector"),
        config={"model": net.manifest(), "model_fingerprint": net.fingerprint},
    )
    return ModelGraph((comp,), (), name=net.name)


# ============================================================================
# 2. Compounding Skill Cartridge Library & Multi-Cycle Curriculum
# ============================================================================


@dataclass(frozen=True)
class CompiledSkillCartridge:
    """Verified multi-artifact skill cartridge persisted in the Compounding Skill Library."""

    domain: str
    cycle_index: int
    slot_index: int
    q16_network: Any
    vdna_artifact: Any
    cross_wave_receipt: dict[str, Any]
    vip_genome_cert: dict[str, Any]
    gtnd_delta_record: dict[str, Any]
    expected_adapted_embedding_q16: tuple[int, ...]
    truth_table_cases: tuple[tuple[tuple[int, ...], int], ...]
    cartridge_digest: str


@dataclass(frozen=True)
class DomainCycleSpec:
    """Specification of one autonomous Observe -> Synthesize -> Obstruct -> Compile cycle."""

    cycle_index: int
    domain: str
    adversarial_kind: str | None  # None | "contradictory_constraints" | "sheaf_h1_collision" | "koopman_wall"
    input_bits: int
    oracle_fn: Callable[[tuple[int, ...]], int]
    bit_trace: tuple[int, ...]
    constraint_coefficients: tuple[tuple[int, ...], ...]
    constraint_rhs: tuple[int, ...]
    sv_prime: int
    sv_obs_rows: tuple[tuple[int, ...], ...]
    sv_required_rows: tuple[tuple[int, ...], ...]
    horizon_index: int
    max_koopman_dim: int = MAX_VLKC_GF2_BITS


def _generate_lfsr_trace(seed: tuple[int, ...], taps: tuple[int, ...], length: int) -> tuple[int, ...]:
    bits = list(seed)
    k = len(seed)
    while len(bits) < length:
        nxt = 0
        for j, c in enumerate(taps):
            if c:
                nxt ^= bits[-1 - j]
        bits.append(nxt & 1)
    return tuple(bits)


def _generate_nfsr_trace(seed: tuple[int, ...], anf_monomials: tuple[int, ...], length: int) -> tuple[int, ...]:
    bits = list(seed)
    k = len(seed)
    while len(bits) < length:
        state = sum(bits[-1 - j] << j for j in range(k))
        nxt = 0
        for m in anf_monomials:
            if (state & m) == m:
                nxt ^= 1
        bits.append(nxt & 1)
    return tuple(bits)


def default_compounding_curriculum() -> tuple[DomainCycleSpec, ...]:
    """8-cycle curriculum: 5 admissible progressively compositional domains + 3 adversarial injections.

    Admissible domains (each combining Structural-Vision F_p geometry + Q16.16 circuit + linear/nonlinear trace):
      1. `skill_conjunction_lfsr`:     f(x0,x1) = x0 & x1               + 4-bit linear LFSR
      2. `skill_parity_nfsr`:          f(x0,x1) = x0 ^ x1               + 3-bit quadratic NFSR b_t = b_{t-1} ^ (b_{t-2} & b_{t-3})
      3. `skill_gated_parity_fusion`:  f(x0,x1,x2) = (x0 ^ x1) & x2     + 4-bit quadratic NFSR (reuses skills 1 & 2!)
      4. `skill_majority_cascade`:     f(x0,x1,x2) = (x0 & x1) ^ x2     + 5-bit linear LFSR (reuses skills 1 & 2!)
      5. `skill_4bit_parity_tree`:     f(x0..x3) = x0 ^ x1 ^ x2 ^ x3    + 3-bit quadratic NFSR (depth-2 tree reusing skill 2!)

    Adversarial refusal controls (interleaved to prove library immunity):
      - A1 (`adv_contradictory_constraints`): Globally inconsistent rational system -> REFUSED_OBSTRUCTION
      - A2 (`adv_sheaf_h1_collision`):        Overlapping polyploid adapter delta -> SHEAF_H1_OBSTRUCTION_REFUSED
      - A3 (`adv_koopman_wall`):              Nonlinear 4-bit NFSR under tight Koopman dim budget -> REFUSED_KOOPMAN_DIMENSION_WALL
    """
    # Trace 1: 4-bit primitive LFSR b_t = b_{t-1} ^ b_{t-4}
    tr_lfsr4 = _generate_lfsr_trace((1, 0, 1, 1), (1, 0, 0, 1), 32)
    # Trace 2: 4-bit nonlinear quadratic NFSR b_t = b_{t-1} ^ b_{t-4} ^ (b_{t-1} & b_{t-3}) -> (1, 5, 8)
    # Empirically defeats linear/periodic IE up to order=8, period=8; exact 10-D Koopman closure!
    tr_nfsr3 = _generate_nfsr_trace((0, 0, 0, 1), (1, 5, 8), 40)
    # Trace 3: 4-bit nonlinear quadratic NFSR b_t = b_{t-1} ^ b_{t-2} ^ b_{t-4} ^ (b_{t-1} & b_{t-2}) -> (1, 2, 3, 8)
    # Defeats linear/periodic IE up to order=8, period=8; exact 14-D Koopman closure!
    tr_nfsr3_b = _generate_nfsr_trace((0, 0, 0, 1), (1, 2, 3, 8), 40)
    # Trace 4: 5-bit LFSR b_t = b_{t-2} ^ b_{t-5}
    tr_lfsr5 = _generate_lfsr_trace((1, 0, 1, 0, 1), (0, 1, 0, 0, 1), 36)
    # Trace 5: 4-bit nonlinear quadratic NFSR b_t = b_{t-1} ^ b_{t-2} ^ b_{t-4} ^ (b_{t-1} & b_{t-3}) -> (1, 2, 5, 8)
    # Defeats linear/periodic IE up to order=8, period=8; exact 12-D Koopman closure!
    tr_nfsr3_c = _generate_nfsr_trace((0, 0, 0, 1), (1, 2, 5, 8), 40)

    return (
        DomainCycleSpec(
            cycle_index=1,
            domain="skill_conjunction_lfsr",
            adversarial_kind=None,
            input_bits=2,
            oracle_fn=lambda xs: xs[0] & xs[1],
            bit_trace=tr_lfsr4,
            constraint_coefficients=((1, 0, 1), (0, 1, 1)),
            constraint_rhs=(1, 1),
            sv_prime=5,
            sv_obs_rows=((1, 0, 0),),
            sv_required_rows=((0, 1, 0),),
            horizon_index=50_000,
        ),
        DomainCycleSpec(
            cycle_index=2,
            domain="skill_parity_nfsr",
            adversarial_kind=None,
            input_bits=2,
            oracle_fn=lambda xs: xs[0] ^ xs[1],
            bit_trace=tr_nfsr3,
            constraint_coefficients=((2, 1, 0), (0, 1, 3)),
            constraint_rhs=(3, 4),
            sv_prime=5,
            sv_obs_rows=((1, 0, 0),),
            sv_required_rows=((0, 0, 1),),
            horizon_index=100_000,
        ),
        DomainCycleSpec(
            cycle_index=3,
            domain="adv_contradictory_constraints",
            adversarial_kind="contradictory_constraints",
            input_bits=2,
            oracle_fn=lambda xs: xs[0] | xs[1],
            bit_trace=tr_lfsr4,
            constraint_coefficients=((1, 1, 0), (1, 1, 0)),
            constraint_rhs=(1, 2),
            sv_prime=5,
            sv_obs_rows=((1, 0, 0),),
            sv_required_rows=((1, 0, 0),),
            horizon_index=10_000,
        ),
        DomainCycleSpec(
            cycle_index=4,
            domain="skill_gated_parity_fusion",
            adversarial_kind=None,
            input_bits=3,
            oracle_fn=lambda xs: (xs[0] ^ xs[1]) & xs[2],
            bit_trace=tr_nfsr3_b,
            constraint_coefficients=((1, 0, 2), (0, 1, 1), (1, 1, 1)),
            constraint_rhs=(3, 2, 4),
            sv_prime=5,
            sv_obs_rows=((1, 0, 0),),
            sv_required_rows=((0, 1, 1),),
            horizon_index=250_000,
        ),
        DomainCycleSpec(
            cycle_index=5,
            domain="adv_sheaf_h1_collision",
            adversarial_kind="sheaf_h1_collision",
            input_bits=2,
            oracle_fn=lambda xs: xs[0] & xs[1],
            bit_trace=tr_lfsr4,
            constraint_coefficients=((1, 0, 0), (0, 1, 0)),
            constraint_rhs=(1, 1),
            sv_prime=5,
            sv_obs_rows=((1, 0, 0),),
            sv_required_rows=((1, 0, 0),),
            horizon_index=10_000,
        ),
        DomainCycleSpec(
            cycle_index=6,
            domain="skill_majority_cascade",
            adversarial_kind=None,
            input_bits=3,
            oracle_fn=lambda xs: (xs[0] & xs[1]) ^ xs[2],
            bit_trace=tr_lfsr5,
            constraint_coefficients=((1, 2, 0), (0, 1, 2), (2, 0, 1)),
            constraint_rhs=(3, 3, 3),
            sv_prime=5,
            sv_obs_rows=((1, 0, 0),),
            sv_required_rows=((1, 1, 0),),
            horizon_index=500_000,
        ),
        DomainCycleSpec(
            cycle_index=7,
            domain="adv_koopman_wall",
            adversarial_kind="koopman_wall",
            input_bits=2,
            oracle_fn=lambda xs: xs[0] ^ xs[1],
            bit_trace=tr_nfsr3,
            constraint_coefficients=((1, 0, 0), (0, 1, 0)),
            constraint_rhs=(1, 1),
            sv_prime=5,
            sv_obs_rows=((1, 0, 0),),
            sv_required_rows=((1, 0, 0),),
            horizon_index=10_000,
            max_koopman_dim=3,  # Tight Koopman wall below actual 10-D pullback closure -> MUST fail closed!
        ),
        DomainCycleSpec(
            cycle_index=8,
            domain="skill_4bit_parity_tree",
            adversarial_kind=None,
            input_bits=4,
            oracle_fn=lambda xs: xs[0] ^ xs[1] ^ xs[2] ^ xs[3],
            bit_trace=tr_nfsr3_c,
            constraint_coefficients=((1, 0, 0, 1), (0, 1, 1, 0), (1, 1, 0, 0)),
            constraint_rhs=(1, 1, 2),
            sv_prime=7,
            sv_obs_rows=((1, 0, 0),),
            sv_required_rows=((0, 1, 0),),
            horizon_index=1_000_000,
        ),
    )


def _run_q16_cegis_synthesis(
    spec: DomainCycleSpec,
    skill_library: Mapping[str, CompiledSkillCartridge],
    *,
    max_rounds: int = 3,
    max_candidates_per_round: int = 8,
) -> dict[str, Any]:
    """Run real `tempsynth` `CounterexampleGuidedEvolution` over zero-float `Q16Network` graphs.

    Both Cold-Start (`skill_library == {}`) and Compounding (`skill_library` non-empty) run under
    the EXACT SAME `(max_rounds, max_candidates_per_round)` compute budget:
      - Atomic template pool (always available): 1-layer threshold gates (AND/OR/NAND/NOR/projections)
        plus 2-layer 2-input parity templates. (Note: 1-layer threshold gates CANNOT solve 3-input or
        4-input parity-coupled functions!)
      - Compositional skill pool (unlocked ONLY by verified `Q16Network` cartridges already admitted
        in `skill_library`): composes verified 2-input skills sequentially or in parallel trees!
    """
    from tempsynth import (
        CandidateProposal,
        CounterexampleGuidedEvolution,
        EvaluatorRegistry,
        ExperimentCase,
        Q16Layer,
        Q16Network,
        Q16_SCALE,
        SynthesisLab,
        SynthesisPolicy,
        register_core_evaluators,
    )

    registry = EvaluatorRegistry()
    register_core_evaluators(registry)

    in_bits = spec.input_bits
    truth_inputs = [
        tuple((mask >> i) & 1 for i in range(in_bits))
        for mask in range(1 << in_bits)
    ]
    cases = [
        ExperimentCase(
            case_id=f"{spec.domain}_c{idx}",
            external_inputs={"skill_q16": {"values_q16": [b * Q16_SCALE for b in bits]}},
            critical=True,
        )
        for idx, bits in enumerate(truth_inputs)
    ]

    def oracle(case: ExperimentCase) -> list[int]:
        vals = case.external_inputs["skill_q16"]["values_q16"]
        bits = tuple(1 if v >= 32768 else 0 for v in vals)
        return [spec.oracle_fn(bits) * Q16_SCALE]

    lab = SynthesisLab(registry, oracle, oracle_id=f"stage20.{spec.domain}", oracle_version="1")

    # Initial trivial constant-0 Q16 candidate
    init_net = Q16Network(
        input_size=in_bits,
        layers=(Q16Layer(weights=((0,) * in_bits,), biases=(-32768,), activation="step"),),
        name=f"{spec.domain}-init",
    )
    init_prop = CandidateProposal("init-zero", _make_q16_graph(init_net), "skill_q16", "initial constant-0")

    # Track candidate nets by graph fingerprint so we can return the exact winning Q16Network
    nets_by_fp: dict[str, Any] = {init_prop.graph.fingerprint: init_net}
    total_evals = 1

    # Pre-build deterministic compositional skill queue paginated across rounds (prevents starvation when |library| >= 3)
    comp_queue: list[tuple[str, Any, str]] = []
    if skill_library:
        two_input_skills = [
            (name, cart.q16_network)
            for name, cart in skill_library.items()
            if cart.q16_network.input_size == 2 and cart.q16_network.output_size == 1
        ]
        if in_bits == 3 and len(two_input_skills) >= 2:
            for n1, s1 in two_input_skills:
                for n2, s2 in two_input_skills:
                    comp_net = _compose_binary_skill_on_inputs(
                        s1, 3, 0, 1, (2,), s2, name=f"comp-{n1}-into-{n2}"
                    )
                    comp_queue.append((f"lib-{n1}-{n2}", comp_net, f"compose verified Q16 skills {n1} -> {n2}"))
        elif in_bits == 4 and two_input_skills:
            for n1, s1 in two_input_skills:
                for n2, s2 in two_input_skills:
                    tree_net = _compose_parallel_pair_into_combiner(
                        s1, s1, s2, name=f"tree-{n1}-into-{n2}"
                    )
                    comp_queue.append((f"lib-tree-{n1}-{n2}", tree_net, f"tree compose {n1} || {n1} -> {n2}"))
    comp_cursor = 0

    def propose(parent: CandidateProposal, counterexamples: tuple[Any, ...], rnd: int) -> list[CandidateProposal]:
        nonlocal total_evals, comp_cursor
        cands: list[CandidateProposal] = []
        seen_fps: set[str] = {parent.graph.fingerprint}

        def _add(cid: str, net: Any, rationale: str) -> None:
            if len(cands) >= max_candidates_per_round:
                return
            g = _make_q16_graph(net)
            if g.fingerprint in seen_fps:
                return
            seen_fps.add(g.fingerprint)
            nets_by_fp[g.fingerprint] = net
            cands.append(
                CandidateProposal(
                    candidate_id=cid,
                    graph=g,
                    output_component="skill_q16",
                    rationale=rationale,
                    parent_graph_fingerprint=parent.graph.fingerprint,
                )
            )

        # Phase A: Pull paginated verified compositional Q16 circuits while reserving atomic slots on round 1
        if comp_cursor < len(comp_queue):
            atomic_reserve = 4 if (rnd == 1 and max_candidates_per_round >= 6) else 0
            comp_quota = max(1, max_candidates_per_round - atomic_reserve)
            while comp_cursor < len(comp_queue) and len(cands) < comp_quota:
                cid_base, comp_net, rationale = comp_queue[comp_cursor]
                comp_cursor += 1
                _add(f"{cid_base}-r{rnd}", comp_net, rationale)

        # Phase B: Atomic single-layer threshold gates (round 1) and 2-input 2-layer templates (round 2)
        if rnd == 1:
            # All-AND, All-OR, Majority, First-bit, Last-bit single-layer Q16 threshold gates
            _add(
                f"atom-and-r{rnd}",
                Q16Network(
                    in_bits,
                    (Q16Layer(weights=(tuple([Q16_SCALE] * in_bits),), biases=(-in_bits * Q16_SCALE + 32768,), activation="step"),),
                    name=f"{spec.domain}-atom-and",
                ),
                "atomic Q16 conjunction threshold",
            )
            _add(
                f"atom-or-r{rnd}",
                Q16Network(
                    in_bits,
                    (Q16Layer(weights=(tuple([Q16_SCALE] * in_bits),), biases=(-32768,), activation="step"),),
                    name=f"{spec.domain}-atom-or",
                ),
                "atomic Q16 disjunction threshold",
            )
            _add(
                f"atom-maj-r{rnd}",
                Q16Network(
                    in_bits,
                    (Q16Layer(weights=(tuple([Q16_SCALE] * in_bits),), biases=(-(in_bits // 2 + 1) * Q16_SCALE + 32768,), activation="step"),),
                    name=f"{spec.domain}-atom-maj",
                ),
                "atomic Q16 majority threshold",
            )
            _add(
                f"atom-signed-r{rnd}",
                Q16Network(
                    in_bits,
                    (Q16Layer(weights=(tuple([Q16_SCALE if i % 2 == 0 else -Q16_SCALE for i in range(in_bits)]),), biases=(-32768,), activation="step"),),
                    name=f"{spec.domain}-atom-signed",
                ),
                "atomic Q16 signed linear separator",
            )
        elif rnd == 2:
            if in_bits == 2:
                # 2-input 2-layer XOR & XNOR atomic templates
                _add(
                    f"atom-xor-r{rnd}",
                    Q16Network(
                        2,
                        (
                            Q16Layer(weights=((Q16_SCALE, Q16_SCALE), (Q16_SCALE, Q16_SCALE)), biases=(-32768, -98304), activation="step"),
                            Q16Layer(weights=((Q16_SCALE, -2 * Q16_SCALE),), biases=(-32768,), activation="step"),
                        ),
                        name=f"{spec.domain}-atom-xor",
                    ),
                    "atomic 2-input Q16 XOR",
                )
                _add(
                    f"atom-xnor-r{rnd}",
                    Q16Network(
                        2,
                        (
                            Q16Layer(weights=((Q16_SCALE, Q16_SCALE), (Q16_SCALE, Q16_SCALE)), biases=(-32768, -98304), activation="step"),
                            Q16Layer(weights=((-Q16_SCALE, 2 * Q16_SCALE),), biases=(32768,), activation="step"),
                        ),
                        name=f"{spec.domain}-atom-xnor",
                    ),
                    "atomic 2-input Q16 XNOR",
                )
            else:
                # Without skill library on >=3 inputs, atomic search tries linear-separator threshold perturbations
                for k_shift in (1, 2, 3):
                    w_row = tuple(Q16_SCALE if ((i + k_shift) & 1) == 0 else -Q16_SCALE for i in range(in_bits))
                    _add(
                        f"atom-sep-{k_shift}-r{rnd}",
                        Q16Network(in_bits, (Q16Layer(weights=(w_row,), biases=(-k_shift * 32768,), activation="step"),), name=f"sep-{k_shift}"),
                        f"atomic threshold separator shift {k_shift}",
                    )
        total_evals += len(cands)
        return cands

    cegis = CounterexampleGuidedEvolution(
        lab,
        propose,
        lambda p, r, rnd: (),
        max_rounds=max_rounds,
        max_candidates_per_round=max_candidates_per_round,
    )
    run = cegis.run(f"cegis-{spec.domain}", init_prop, cases, policy=SynthesisPolicy())
    assert run.verify()

    winner_net = None
    best_acc_ppm = 0
    for rnd in run.rounds:
        for rep in rnd.run.reports:
            if rep.accuracy_ppm > best_acc_ppm:
                best_acc_ppm = rep.accuracy_ppm
            if run.accepted_candidate_id is not None and rep.candidate_id == run.accepted_candidate_id:
                winner_net = nets_by_fp[rep.graph_fingerprint]

    return {
        "solved": winner_net is not None,
        "accepted_candidate_id": run.accepted_candidate_id,
        "rounds_used": len(run.rounds),
        "candidates_evaluated": total_evals,
        "best_accuracy_ppm": int(best_acc_ppm),
        "trace_digest": str(run.trace_digest),
        "winner_network": winner_net,
        "truth_table_cases": tuple((bits, spec.oracle_fn(bits)) for bits in truth_inputs),
    }


def _make_orthogonal_domain_delta(domain: str, slot_index: int, seed_hex: str) -> dict[str, Any]:
    """Build an exact zero-float Q16.16 orthogonal delta record occupying slice `slot_index`."""
    start = slot_index * GTND_SLICE_WIDTH
    if start + GTND_SLICE_WIDTH > GTND_POLYPLOID_DIM:
        raise CompoundingLoopError(f"Polyploid slot {slot_index} exceeds dim {GTND_POLYPLOID_DIM}.")
    delta = [0] * GTND_POLYPLOID_DIM
    seed_int = int(seed_hex[:16], 16)
    for k in range(GTND_SLICE_WIDTH):
        sign = 1 if (((seed_int >> (k & 31)) ^ (slot_index + k)) & 1) == 0 else -1
        delta[start + k] = sign * (16384 + ((k * 137 + slot_index * 29) % 8192))
    return {
        "domain_id": slot_index,
        "domain": domain,
        "rank": 8,
        "slice_start": start,
        "slice_len": GTND_SLICE_WIDTH,
        "delta_vec": delta,
        "contradiction_ppm": 0,
    }


def run_compounding_capability_benchmark(
    *,
    curriculum: Sequence[DomainCycleSpec] | None = None,
    include_wasm: bool = True,
    workspace_root: Path = WORKSPACE_ROOT,
) -> dict[str, Any]:
    """Execute the full multi-cycle Cold-Start vs. Compounding benchmark across 11 live VL-E repos.

    Returns a strictly zero-float, domain-digested `vl.compounding-loop.v1` receipt verified by
    BOTH `verifiers/audit.py` and `verifiers/audit.mjs`.
    """
    _ensure_all_sibling_paths(workspace_root)
    vdna_ref = _load_vdna_ref(workspace_root)

    from tempsynth.lowering import lower_q16_to_procedural_genome_cert, lower_q16_to_vdna
    from tempsynth.q16 import Q16_SCALE
    from vip_gpm.adapters.vl_stage17_bridge import emit_procedural_seed_genome_cert
    from vip_gpm.schemas import GeometricSeed
    from vld_genomic_algebra.gtn_container import clamp_i32 as vld_clamp_i32
    from vld_genomic_algebra.gtn_delta_adapter import (
        apply_grafted_adapter_q16,
        pack_polyploid_gtnd_adapter,
        verify_and_graft_gtnd,
    )
    from vld_genomic_algebra.vld_vision_ribosome import q16_mul as vld_q16_mul

    specs = tuple(curriculum) if curriculum is not None else default_compounding_curriculum()
    if not specs:
        raise CompoundingLoopError("Curriculum must be non-empty.")

    # Step 0: Live VL-Math Lean 4.36.0 contract verification (including Stage 20 CrossWaveCompanion.lean!)
    vlmath_root = discover_vlmath_repo(workspace_root / "VL-Math")
    lean_specs = {
        "BinaryAffineCertificate": inspect_lean_module(vlmath_root, "VLMath/Core/BinaryAffineCertificate.lean"),
        "FiniteAffineCertificate": inspect_lean_module(vlmath_root, "VLMath/Core/FiniteAffineCertificate.lean"),
        "CrossWaveCompanion": inspect_lean_module(vlmath_root, "VLMath/Core/CrossWaveCompanion.lean"),
    }
    lean_contracts_ok = all(s.verified for s in lean_specs.values())
    if not lean_contracts_ok:
        raise CompoundingLoopError("Live VL-Math Lean 4 contract verification failed.")

    base_gtn_sha256 = hashlib.sha256(b"vl.stage20.frozen-base-gtn.v1").hexdigest()
    base_embedding_q16 = [((i * 257) % 32768) - 16384 for i in range(GTND_POLYPLOID_DIM)]

    skill_library: dict[str, CompiledSkillCartridge] = {}
    gtnd_records: list[dict[str, Any]] = []
    latest_gtnd_bytes: bytes | None = None
    latest_gtnd_sha256: str = "0" * 64

    def _library_digest() -> str:
        return domain_digest(
            "vl.stage20.skill-library.v1",
            {
                "cartridges": [
                    {"digest": c.cartridge_digest, "domain": c.domain, "slot": c.slot_index}
                    for c in skill_library.values()
                ],
                "gtnd_sha256": latest_gtnd_sha256,
            },
        )

    cold_solved = 0
    comp_solved = 0
    cold_total_evals = 0
    comp_total_evals = 0
    admissible_domains = 0
    adversarial_injected = 0
    adversarial_refused = 0
    forgetting_checks_total = 0
    forgetting_regressions = 0
    library_digest_preserved_on_all_refusals = True
    nonlinear_koopman_lifted_count = 0
    cycle_reports: list[dict[str, Any]] = []

    for spec in specs:
        lib_digest_before = _library_digest()

        # ------------------------------------------------------------------
        # Stage 1: Observe (Structural-Vision affine obstruction + matroid acquisition)
        # ------------------------------------------------------------------
        p = spec.sv_prime
        sv_actions = (("shift", ((1, 1, 0), (0, 1, 0), (0, 0, 1)), (0, 0, 0)),)
        sv_obs = analyze_affine_obstructions(
            prime=p,
            observation_rows=spec.sv_obs_rows,
            actions=sv_actions,
            required_rows=spec.sv_required_rows,
            repo_root=workspace_root / "Structural-Vision-main",
        )
        matroid_selected = 0
        if not sv_obs.all_required_observable:
            matroid_res = plan_weighted_matroid_acquisition(
                prime=p,
                coefficient_dimensions={"probe": 3},
                candidates=(
                    ("s0", "probe", (1, 0, 0), 1),
                    ("s1", "probe", (0, 1, 0), 2),
                    ("s2", "probe", (0, 0, 1), 3),
                    ("s_red", "probe", (1, 1, 0), 5),
                ),
                repo_root=workspace_root / "Structural-Vision-main",
            )
            assert matroid_res.complete and matroid_res.verified
            matroid_selected = len(matroid_res.selected_names)

        # ------------------------------------------------------------------
        # Stage 2: Cross-Wave Dynamics + Exact-Q Obstruction Gate (IFS + FileVisor + E-CPU + IE/ANF-Koopman + VLKC)
        # ------------------------------------------------------------------
        cw_receipt = compose_dec21_to_vl_receipt(
            observations=spec.bit_trace,
            constraint_coefficients=spec.constraint_coefficients,
            constraint_rhs=spec.constraint_rhs,
            holdout=6,
            max_order=8,
            max_period=8,
            horizon_index=spec.horizon_index,
            include_wasm=include_wasm,
            allow_nonlinear_anf=True,
            nonlinear_max_order=4,
            nonlinear_max_degree=2,
            max_koopman_dim=spec.max_koopman_dim,
            source_space_id=f"vl-e://stage20/{spec.domain}",
            workspace_root=workspace_root,
        )
        assert verify_cross_wave_receipt(cw_receipt) is True

        # Handle Adversarial Cycles strictly fail-closed
        if spec.adversarial_kind is not None:
            adversarial_injected += 1
            if spec.adversarial_kind in ("contradictory_constraints", "koopman_wall"):
                refused = not cw_receipt["admitted"]
                refusal_status = str(cw_receipt["status"])
            elif spec.adversarial_kind == "sheaf_h1_collision":
                # Attempt to graft a conflicting non-orthogonal delta onto slot 0!
                assert len(gtnd_records) >= 1
                conflicting_rec = dict(gtnd_records[0])
                conflicting_rec["domain"] = spec.domain
                conflicting_rec["domain_id"] = len(gtnd_records)
                pack_attempt = pack_polyploid_gtnd_adapter(
                    base_gtn_sha256,
                    [*gtnd_records, conflicting_rec],
                    dim=GTND_POLYPLOID_DIM,
                    rank=8,
                    max_overlap_ppm=50000,
                )
                refused = (not pack_attempt["ok"]) and (pack_attempt["status"] == "SHEAF_H1_OBSTRUCTION_REFUSED")
                refusal_status = str(pack_attempt["status"])
            else:
                raise CompoundingLoopError(f"Unknown adversarial_kind {spec.adversarial_kind!r}")

            if refused:
                adversarial_refused += 1
            lib_digest_after = _library_digest()
            preserved = lib_digest_after == lib_digest_before
            if not preserved:
                library_digest_preserved_on_all_refusals = False
            cycle_reports.append({
                "admitted": False,
                "adversarial": True,
                "adversarial_kind": spec.adversarial_kind,
                "cold_start_solved": False,
                "compounding_solved": False,
                "cross_wave_status": str(cw_receipt["status"]),
                "cycle_index": spec.cycle_index,
                "domain": spec.domain,
                "library_digest_unchanged": preserved,
                "refusal_status": refusal_status,
                "sv_obstructions_found": len(sv_obs.obstructions),
            })
            continue

        # ------------------------------------------------------------------
        # Stage 3: Admissible Cycle — Cold-Start vs. Compounding Zero-Float Q16 CEGIS
        # ------------------------------------------------------------------
        admissible_domains += 1
        if not cw_receipt["admitted"]:
            raise CompoundingLoopError(
                f"Admissible domain {spec.domain!r} failed cross-wave gate: {cw_receipt['status']}"
            )
        if cw_receipt["vl_capsule_parity"].get("bit_model_kind") == "gf2_nonlinear_anf":
            nonlinear_koopman_lifted_count += 1

        # 3a. Cold-Start Baseline (empty skill library, identical compute budget)
        cold_res = _run_q16_cegis_synthesis(spec, {}, max_rounds=3, max_candidates_per_round=8)
        cold_total_evals += cold_res["candidates_evaluated"]
        if cold_res["solved"]:
            cold_solved += 1

        # 3b. Compounding Mode (live verified skill library M_t)
        comp_res = _run_q16_cegis_synthesis(spec, skill_library, max_rounds=3, max_candidates_per_round=8)
        comp_total_evals += comp_res["candidates_evaluated"]
        if not comp_res["solved"] or comp_res["winner_network"] is None:
            raise CompoundingLoopError(f"Compounding CEGIS failed to solve admissible domain {spec.domain!r}")
        comp_solved += 1
        win_net = comp_res["winner_network"]

        # ------------------------------------------------------------------
        # Stage 4: Compile & Realize -> vDNA-Lang Ribosome (0 LSB) + V.I.P Genome + .gtnd Polyploid Cartridge
        # ------------------------------------------------------------------
        vdna_art = lower_q16_to_vdna(win_net, ecc_rs32_28=True, motif_id=spec.cycle_index)
        for bits_in, exp_bit in comp_res["truth_table_cases"]:
            q_in = [b * Q16_SCALE for b in bits_in]
            r_exec = vdna_ref.execute_strand(vdna_art.strand_bytes, atp_budget=1_000_000, init_slots=q_in)
            if r_exec.status != "OK" or r_exec.stack != [exp_bit * Q16_SCALE]:
                raise CompoundingLoopError(
                    f"Live vDNA ribosome 0-LSB check failed on {spec.domain} input {bits_in}: {r_exec.status} {r_exec.stack}"
                )

        # V.I.P GeometricSeed -> dual-audited vl.procedural-model-genome.v1
        vip_seed = GeometricSeed(
            seed_id=f"stage20.{spec.domain}",
            cx=0.25,
            cy=0.5,
            zoom=1.0,
            aperture="vogel_phi",
            spectral_gamma_ppm=300_000,
            target_rho_ppm=950_000,
        )
        temp_genome = lower_q16_to_procedural_genome_cert(win_net, model_id=f"stage20.q16.{spec.domain}")
        vip_genome = emit_procedural_seed_genome_cert(
            vip_seed,
            model_id=f"stage20.vip.{spec.domain}",
            architecture={
                "cycle_index": spec.cycle_index,
                "domain": spec.domain,
                "q16_fingerprint": win_net.fingerprint,
                "vdna_strand_sha256": vdna_art.strand_sha256,
            },
            tensors=[
                {
                    "name": t["name"],
                    "kind": t["kind"],
                    "shape": t["shape"],
                    "has_diag": t["has_diag"],
                    "orbit_len": t["orbit_len"],
                    "rank": t["rank"],
                    "sparse_nnz": t["sparse_nnz"],
                    "factor_digest": t["factor_digest"],
                }
                for t in temp_genome["tensors"]
            ],
        )
        _dual_audit_json(vip_genome, workspace_root)

        # Orthogonal .gtnd Polyploid Skill Cartridge Grafting (Sheaf H^1 == 0 enforced live)
        slot_idx = len(gtnd_records)
        delta_rec = _make_orthogonal_domain_delta(spec.domain, slot_idx, win_net.fingerprint)
        next_records = [*gtnd_records, delta_rec]
        packed_gtnd = pack_polyploid_gtnd_adapter(
            base_gtn_sha256,
            next_records,
            dim=GTND_POLYPLOID_DIM,
            rank=8,
            max_overlap_ppm=50000,
        )
        if not packed_gtnd["ok"] or packed_gtnd["sheaf_h1_ppm"] != 0:
            raise CompoundingLoopError(f"Polyploid .gtnd packing failed for {spec.domain}: {packed_gtnd}")
        grafted = verify_and_graft_gtnd(packed_gtnd["gtnd_bytes"], base_gtn_sha256)
        if not grafted["ok"] or grafted["sheaf_h1_ppm"] != 0:
            raise CompoundingLoopError(f"Polyploid .gtnd verification failed for {spec.domain}: {grafted}")

        gtnd_records = next_records
        latest_gtnd_bytes = packed_gtnd["gtnd_bytes"]
        latest_gtnd_sha256 = str(packed_gtnd["gtnd_sha256"])

        cart_body = {
            "cross_wave_digest": cw_receipt["receipt_digest"],
            "cycle_index": spec.cycle_index,
            "domain": spec.domain,
            "gtnd_sha256": latest_gtnd_sha256,
            "q16_fingerprint": win_net.fingerprint,
            "slot_index": slot_idx,
            "vdna_strand_sha256": vdna_art.strand_sha256,
            "vip_genome_digest": vip_genome["genome_digest"],
        }
        expected_adapted = tuple(apply_grafted_adapter_q16(base_embedding_q16, grafted, spec.domain))
        cart = CompiledSkillCartridge(
            domain=spec.domain,
            cycle_index=spec.cycle_index,
            slot_index=slot_idx,
            q16_network=win_net,
            vdna_artifact=vdna_art,
            cross_wave_receipt=cw_receipt,
            vip_genome_cert=vip_genome,
            gtnd_delta_record=delta_rec,
            expected_adapted_embedding_q16=expected_adapted,
            truth_table_cases=comp_res["truth_table_cases"],
            cartridge_digest=domain_digest("vl.stage20.skill-cartridge.v1", cart_body),
        )
        skill_library[spec.domain] = cart

        # ------------------------------------------------------------------
        # Stage 5: Exhaustive Zero-Forgetting Replay Across ALL Admitted Skills <= t
        # ------------------------------------------------------------------
        # 5a. Base embedding unmodified (exact 0 LSB forgetting)
        forgetting_checks_total += 1
        if apply_grafted_adapter_q16(base_embedding_q16, grafted, None) != base_embedding_q16:
            forgetting_regressions += 1

        # Compute full simultaneous multi-domain polyploid superposition (VLDGenomicAlgebra Thm 3(d2))
        superposed_q16 = [
            vld_clamp_i32(
                base_embedding_q16[k] + sum(vld_q16_mul(d["delta_vec"][k], 32768) for d in grafted["domains"])
            )
            for k in range(GTND_POLYPLOID_DIM)
        ]

        for prior in skill_library.values():
            # 5b. Exact 0-LSB .gtnd replay against admission-time embedding + simultaneous superposition invariance
            forgetting_checks_total += 1
            adapted = apply_grafted_adapter_q16(base_embedding_q16, grafted, prior.domain)
            s0 = prior.slot_index * GTND_SLICE_WIDTH
            s1 = s0 + GTND_SLICE_WIDTH
            exact_admission_match = (adapted == list(prior.expected_adapted_embedding_q16))
            outside_unchanged = (adapted[:s0] == base_embedding_q16[:s0]) and (adapted[s1:] == base_embedding_q16[s1:])
            inside_active = adapted[s0:s1] != base_embedding_q16[s0:s1]
            superposition_exact = (superposed_q16[s0:s1] == list(prior.expected_adapted_embedding_q16[s0:s1]))
            if not (exact_admission_match and outside_unchanged and inside_active and superposition_exact):
                forgetting_regressions += 1

            # 5c. Exact 0-LSB vDNA ribosome replay on ALL truth-table vertices of every prior skill
            for bits_in, exp_bit in prior.truth_table_cases:
                forgetting_checks_total += 1
                res_p = vdna_ref.execute_strand(
                    prior.vdna_artifact.strand_bytes,
                    atp_budget=1_000_000,
                    init_slots=[b * Q16_SCALE for b in bits_in],
                )
                if res_p.status != "OK" or res_p.stack != [exp_bit * Q16_SCALE]:
                    forgetting_regressions += 1

        cycle_reports.append({
            "admitted": True,
            "adversarial": False,
            "bit_model_kind": str(cw_receipt["vl_capsule_parity"]["bit_model_kind"]),
            "cold_start_evals": int(cold_res["candidates_evaluated"]),
            "cold_start_rounds": int(cold_res["rounds_used"]),
            "cold_start_solved": bool(cold_res["solved"]),
            "compounding_evals": int(comp_res["candidates_evaluated"]),
            "compounding_rounds": int(comp_res["rounds_used"]),
            "compounding_solved": bool(comp_res["solved"]),
            "cross_wave_receipt_digest": str(cw_receipt["receipt_digest"]),
            "cycle_index": spec.cycle_index,
            "domain": spec.domain,
            "gtnd_num_domains": int(grafted["num_domains"]),
            "gtnd_sha256": latest_gtnd_sha256,
            "gtnd_sheaf_h1_ppm": int(grafted["sheaf_h1_ppm"]),
            "matroid_sensors_acquired": int(matroid_selected),
            "q16_fingerprint": str(win_net.fingerprint),
            "q16_layer_count": len(win_net.layers),
            "sv_obstructions_found": len(sv_obs.obstructions),
            "vdna_strand_bytes": len(vdna_art.strand_bytes),
            "vdna_strand_sha256": str(vdna_art.strand_sha256),
            "vip_genome_digest": str(vip_genome["genome_digest"]),
            "vlkc_n_words": int(cw_receipt["vl_capsule_parity"]["vlkc_n_words"]),
        })

    cold_rate_ppm = (cold_solved * 1_000_000) // max(1, admissible_domains)
    comp_rate_ppm = (comp_solved * 1_000_000) // max(1, admissible_domains)
    gain_ppm = comp_rate_ppm - cold_rate_ppm

    body: dict[str, Any] = {
        "admissible_domains": admissible_domains,
        "adversarial_injected": adversarial_injected,
        "adversarial_refused": adversarial_refused,
        "cold_start_solve_rate_ppm": cold_rate_ppm,
        "cold_start_solved": cold_solved,
        "cold_start_total_evals": cold_total_evals,
        "compounding_gain_ppm": gain_ppm,
        "compounding_solve_rate_ppm": comp_rate_ppm,
        "compounding_solved": comp_solved,
        "compounding_total_evals": comp_total_evals,
        "contains_float": False,
        "cycles": cycle_reports,
        "final_gtnd_bytes": len(latest_gtnd_bytes) if latest_gtnd_bytes is not None else 0,
        "final_gtnd_sha256": latest_gtnd_sha256,
        "final_library_digest": _library_digest(),
        "forgetting_checks_total": forgetting_checks_total,
        "forgetting_regressions": forgetting_regressions,
        "lean_contracts_verified": lean_contracts_ok,
        "lean_modules_sha256": {k: v.sha256 for k, v in lean_specs.items()},
        "library_digest_preserved_on_refusals": library_digest_preserved_on_all_refusals,
        "nonlinear_koopman_lifted_count": nonlinear_koopman_lifted_count,
        "repos_composed": [
            "Structural-Vision",
            "FileVisor",
            "In-Formation-Space",
            "E-CPU",
            "Intelligent-Emulation",
            "temp",
            "V.I.P",
            "VLD-Genomic-Algebra",
            "vDNA-Lang",
            "VL-Math",
            "The-Virtual-Layer",
        ],
        "schema": COMPOUNDING_LOOP_SCHEMA,
        "total_cycles": len(specs),
    }
    validate_canonical_metadata_v1(body)
    receipt = {**body, "receipt_digest": domain_digest(COMPOUNDING_LOOP_SCHEMA, body)}
    return receipt


def verify_compounding_loop_receipt(receipt: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Independently verify schema, zero-float purity, invariants, and domain-separated SHA-256."""
    errs: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["Receipt must be a JSON object."]
    if receipt.get("schema") != COMPOUNDING_LOOP_SCHEMA:
        errs.append(f"Unexpected schema {receipt.get('schema')!r}.")
    if receipt.get("contains_float") is not False:
        errs.append("Receipt must declare contains_float=false.")
    try:
        raw = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        assert_zero_float_json(raw)
    except Exception as exc:  # noqa: BLE001
        errs.append(f"Zero-float check failed: {exc}")
    decl = receipt.get("receipt_digest")
    if not isinstance(decl, str) or len(decl) != 64:
        errs.append("Missing or malformed receipt_digest.")
    else:
        body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        if domain_digest(COMPOUNDING_LOOP_SCHEMA, body) != decl:
            errs.append("receipt_digest mismatch.")
    if receipt.get("lean_contracts_verified") is not True:
        errs.append("lean_contracts_verified must be True.")
    if receipt.get("library_digest_preserved_on_refusals") is not True:
        errs.append("library_digest_preserved_on_refusals must be True.")
    adm = receipt.get("admissible_domains")
    adv_inj = receipt.get("adversarial_injected")
    tot_c = receipt.get("total_cycles")
    cycles = receipt.get("cycles")
    if (
        type(adm) is not int or type(adv_inj) is not int or type(tot_c) is not int
        or adm + adv_inj != tot_c
        or not isinstance(cycles, list) or len(cycles) != tot_c
    ):
        errs.append("Cycle count / admissible_domains + adversarial_injected accounting mismatch.")
    if receipt.get("forgetting_regressions") != 0:
        errs.append(f"Non-zero forgetting regressions: {receipt.get('forgetting_regressions')!r}.")
    if receipt.get("adversarial_refused") != receipt.get("adversarial_injected"):
        errs.append("Not all adversarial injections were refused.")
    return len(errs) == 0, errs
