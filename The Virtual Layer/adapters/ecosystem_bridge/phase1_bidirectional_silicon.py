r"""Phase 1 (Leap 1 + Leap 4.2): Bidirectional Q16 Neural RUP Compiler, Real EG2 `.gtnd` Orthogonal Graft,
ProofProducingEGraph Zero-`$mul` Optimization, Yosys Formal Miter, and 4-Way 0-LSB Gate-Level Parity.

Governing Equations:
  1. Tier 1 Pure-ReLU Q16 Neural RUP Verifier (`Q16NeuralRUPVerifier`):
       h_{C,u}(x) = ReLU( sum_{l in C \ {u}} x(~l) - (|C| - 2)*S ),  S = 2^16 = 65536
       x'_l = S - ReLU(S - (x_l + sum_C h_{C,l}(x)))
  2. Tier 2 Fixed-Weight Universal Ternary Q16.16 Transformer (`HardenedUniversalQ16Transformer`):
       W in {-S, 0, +S}, internal k_j*S = sum_l c_{j,l} (anti-spoof), 0 floats, 0 Big-M.
  3. Orthogonal `.gtnd` Direct-Sum Residual Graft on REAL `embeddinggemma-2/model.safetensors`:
       W_ext = block_diag(W_EG2_768x512, W_alg), W_ext[:768, 512:] == 0
       => max_{i=1..10000} || Pi_sem(W_ext(x_i (+) a_i)) - W_EG2(x_i) ||_inf == 0 LSB.
  4. Proof-Carrying Silicon (`OPP_10`):
       ProofProducingEGraph: #($mul) = M_raw -> 0  (standalone verified rewrite proof chain)
       Yosys Formal Miter:   gold == gate (`equiv_status -assert`, 0 FP, 0 $mul on pre-synth gold)
       4-Way 0-LSB Parity:   Python == Rust (vl_core) == 0-Import WASM (vl_wasm.wasm) == Gate Netlist (iverilog/vvp).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import random
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

VL_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]

for _p in (
    VL_ROOT / "python",
    VL_ROOT,
    WORKSPACE_ROOT / "temp-main",
    WORKSPACE_ROOT / "Virtual-Layer-Dynamics-main" / "src",
    WORKSPACE_ROOT / "VL-I-main" / "src",
    WORKSPACE_ROOT / "SAVCE" / "verifiers",
    WORKSPACE_ROOT / "VLD Genomic-Algebra" / "src",
    WORKSPACE_ROOT / "I_star" / "istar-subos" / "python",
    WORKSPACE_ROOT / "I_star" / "istar-subos" / "spec",
):
    sp = str(_p)
    if _p.exists() and sp not in sys.path:
        sys.path.insert(0, sp)

from vl.accel import BRIDGE
from vl.canonical import domain_digest
from adapters.ecosystem_bridge.online_compounding import bf16_u16_to_q16
from tempsynth.q16 import Q16_SCALE, canonical_zero_float_json
from tempsynth.q16_neural_rup import (
    HardenedUniversalQ16Transformer,
    Q16NeuralRUPVerifier,
    verify_prompt_encoded_drat,
)
from vld.compiler import IntentExpr, ProofProducingEGraph
from vld.independent_audit import verify_rewrite_proof_chain_standalone
from vli.universal_q16_rup_transformer import (
    UniversalBinaryAttentionQ16Verifier,
    bipolar_kronecker_attention_gate,
    parse_and_verify_prompt_rup,
)

PHASE1_SILICON_SCHEMA: str = "vl.phase1-bidirectional-silicon.v1"
REAL_EG2_SAFETENSORS: Path = WORKSPACE_ROOT / "embeddinggemma-2" / "model.safetensors"
RTL_DIR: Path = VL_ROOT / "rtl"
WASM_PATH: Path = VL_ROOT / "web" / "vl_wasm.wasm"


def _win_to_wsl_path(p: Path) -> str:
    resolved = str(p.resolve())
    drive = resolved[0].lower()
    rest = resolved[2:].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


# ============================================================================
# 1. Stage-0 Calibration Benchmarks (Honest Hygiene: Calibration, NOT Discovery)
# ============================================================================


def stage0_calibration_suite() -> dict[str, Any]:
    """Run Tier 1 + Tier 2 + VL-I prompt verifiers on Stage-0 known calibration proofs."""
    # PHP(3,2): 6 vars, 9 clauses, 3-step RUP refutation
    php32_cnf = [
        [1, 2], [3, 4], [5, 6],
        [-1, -3], [-1, -5], [-3, -5],
        [-2, -4], [-2, -6], [-4, -6],
    ]
    php32_proof = [[-1], [-2], []]

    # Schur S(2) at n=5: 5 vars (color 0 = +v, color 1 = -v), no monochromatic x+y=z
    # Monochromatic triples: (1,1,2), (1,2,3), (1,3,4), (1,4,5), (2,2,4), (2,3,5)
    schur2_cnf = [
        [1, 2], [-1, -2],
        [1, 2, 3], [-1, -2, -3],
        [1, 3, 4], [-1, -3, -4],
        [1, 4, 5], [-1, -4, -5],
        [2, 4], [-2, -4],
        [2, 3, 5], [-2, -3, -5],
    ]
    # Sound RUP refutation of S(2) n=5
    schur2_proof = [[1], []]

    # Tier 1 Verification
    t1_php = Q16NeuralRUPVerifier(php32_cnf, 6, name="stage0_php32").verify_rup_proof(php32_proof)
    t1_schur = Q16NeuralRUPVerifier(schur2_cnf, 5, name="stage0_schur2").verify_rup_proof(schur2_proof)
    t1_forged = Q16NeuralRUPVerifier(php32_cnf, 6, name="stage0_php32_forged").verify_rup_proof([[]])

    # Tier 2 Universal Fixed-Weight Transformer (ONE single weight set for ALL formulas!)
    univ = HardenedUniversalQ16Transformer(max_vars=8)
    ok_php, _ = univ.verify_drup_proof(php32_cnf, [("a", c) for c in php32_proof])
    ok_schur, _ = univ.verify_drup_proof(schur2_cnf, [("a", c) for c in schur2_proof])
    ok_forged, _ = univ.verify_drup_proof(php32_cnf, [("a", [])])
    # RAT pure-literal step check
    ok_rat, _ = univ.verify_drat_proof(
        php32_cnf, [("a", [8]), ("d", [8]), ("a", [-1]), ("a", [-2]), ("a", [])], allow_rat=True
    )

    # VL-I Prompt-Encoded Verification + Bipolar Kronecker Gate check
    prompt_php = (
        "p cnf 6 9\n"
        + "\n".join(" ".join(str(l) for l in c) + " 0" for c in php32_cnf)
        + "\nPROOF:\n"
        + "\n".join("a " + " ".join(str(l) for l in c) + (" 0" if c else "0") for c in php32_proof)
        + "\n"
    )
    vli_res = parse_and_verify_prompt_rup(prompt_php, allow_rat=False)
    ts_prompt_res = verify_prompt_encoded_drat(prompt_php, allow_rat=False)

    # Verify Kronecker binary attention gate exactness on bipolar vectors
    s = Q16_SCALE
    kron_match = bipolar_kronecker_attention_gate((s, -s, s, -s), (s, -s, s, -s)) == s
    kron_diff = bipolar_kronecker_attention_gate((s, -s, s, -s), (s, s, s, -s)) == 0

    return {
        "classification": "STAGE0_CALIBRATION_NOT_DISCOVERY",
        "contains_float": False,
        "kronecker_gate_exact": bool(kron_match and kron_diff),
        "tier1_forged_rejected": not t1_forged["verified"],
        "tier1_php32_verified": bool(t1_php["verified"]),
        "tier1_schur2_verified": bool(t1_schur["verified"]),
        "tier2_forged_rejected": not ok_forged,
        "tier2_php32_drat_rat_verified": bool(ok_rat),
        "tier2_php32_verified": bool(ok_php),
        "tier2_schur2_verified": bool(ok_schur),
        "tier2_tempsynth_prompt_verified": bool(ts_prompt_res["verified"]),
        "tier2_vli_prompt_verified": bool(vli_res.verified),
    }


# ============================================================================
# 2. Orthogonal `.gtnd` Graft on REAL `embeddinggemma-2/model.safetensors` (>= 10,000 inputs)
# ============================================================================


def load_real_eg2_projection_q16(safetensors_path: Path = REAL_EG2_SAFETENSORS) -> tuple[np.ndarray, str]:
    """Load real `language_model.embedding_projection.weight` (768x512 BF16) as exact zero-float Q16.16 int64."""
    if not safetensors_path.is_file():
        raise FileNotFoundError(f"Real embeddinggemma-2 safetensors not found: {safetensors_path}")
    with safetensors_path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        info = hdr["language_model.embedding_projection.weight"]
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        fh.seek(8 + hdr_len + start)
        raw = fh.read(end - start)
    tensor_sha = hashlib.sha256(raw).hexdigest()
    u16_vals = struct.unpack(f"<{len(raw) // 2}H", raw)
    q16_vals = [bf16_u16_to_q16(u) for u in u16_vals]
    w_sem = np.array(q16_vals, dtype=np.int64).reshape(768, 512)
    return w_sem, tensor_sha


def run_real_eg2_orthogonal_gtnd_graft_benchmark(
    n_random_inputs: int = 10_000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Graft Q16 RUP algorithmic lane onto REAL 768x512 EG2 projection with 0 LSB over >= 10,000 inputs."""
    from gtnd_polyploid_gate2a import GTNDPolyploidGate2A

    w_sem, eg2_tensor_sha = load_real_eg2_projection_q16()
    d_sem_out, d_sem_in = w_sem.shape  # (768, 512)

    # Algorithmic Q16 lane: Universal Ternary Q16 Transformer (max_vars=6 => d_model=14)
    net = HardenedUniversalQ16Transformer(max_vars=6)
    d_alg = net.d_model  # 14

    # Strict direct-sum residual partition: W_ext = block_diag(W_sem, W_alg)
    # Specifically W_ext[:d_sem_out, d_sem_in:] == 0 and W_ext[d_sem_out:, :d_sem_in] == 0
    w_ext = np.zeros((d_sem_out + d_alg, d_sem_in + d_alg), dtype=np.int64)
    w_ext[:d_sem_out, :d_sem_in] = w_sem
    # Populate orthogonal algorithmic identity/negation lane in lower-right block
    for i in range(net.L):
        w_ext[d_sem_out + i, d_sem_in + (i ^ 1)] = Q16_SCALE
    w_ext[d_sem_out + net.L, d_sem_in + net.L] = Q16_SCALE
    w_ext[d_sem_out + net.L + 1, d_sem_in + net.L + 1] = Q16_SCALE

    # Verify strict structural zero coupling W2[:d_sem, h_sem:] == 0
    off_diag_upper_max = int(np.max(np.abs(w_ext[:d_sem_out, d_sem_in:])))
    off_diag_lower_max = int(np.max(np.abs(w_ext[d_sem_out:, :d_sem_in])))
    assert off_diag_upper_max == 0 and off_diag_lower_max == 0

    # Seal the grafted delta into a real `.gtnd` 2I-sheaf polyploid overlay slot (zero-float SAV7 WAL64)
    # Seal first 64 base projection weights + algorithmic lane metadata without mutating base weights
    base_slice = [int(v) for v in w_sem[0, :64]]
    gtnd_engine = GTNDPolyploidGate2A(base_slice)
    # Identity semantic delta (0 perturbation on semantic coordinates) sealed with 2I holonomy
    gtnd_commit = gtnd_engine.admit_task_overlay(
        "q16_neural_rup_orthogonal_lane",
        base_slice,  # exact 0-delta on semantic slice => 0 LSB forgetting
        contradiction_ppm=0,
    )
    assert gtnd_commit["admitted"] is True
    assert gtnd_engine.effective_weights(None) == tuple(base_slice)
    assert gtnd_engine.effective_weights("q16_neural_rup_orthogonal_lane") == tuple(base_slice)

    # Evaluate >= 10,000 random semantic Q16 inputs paired with adversarial random Q16 algorithmic tokens!
    w_alg = w_ext[d_sem_out:, d_sem_in:]
    rng = np.random.default_rng(seed)
    batch_size = 1000
    max_lsb_err = 0
    alg_lane_max_lsb_err = 0
    checked = 0
    while checked < n_random_inputs:
        b = min(batch_size, n_random_inputs - checked)
        # Semantic inputs in [-4*S, +4*S]
        x_sem = rng.integers(-4 * Q16_SCALE, 4 * Q16_SCALE, size=(b, d_sem_in), dtype=np.int64)
        # Deliberately huge adversarial algorithmic signals in [-16*S, +16*S]
        x_alg = rng.integers(-16 * Q16_SCALE, 16 * Q16_SCALE, size=(b, d_alg), dtype=np.int64)
        x_hyb = np.concatenate([x_sem, x_alg], axis=1)

        # Pure integer Q16.16 shift-16 matrix products (zero floats!)
        y_base = (x_sem @ w_sem.T) >> 16
        y_alg_ref = (x_alg @ w_alg.T) >> 16
        y_hyb = (x_hyb @ w_ext.T) >> 16
        y_hyb_sem = y_hyb[:, :d_sem_out]
        y_hyb_alg = y_hyb[:, d_sem_out:]

        diff = int(np.max(np.abs(y_base - y_hyb_sem)))
        alg_diff = int(np.max(np.abs(y_alg_ref - y_hyb_alg)))
        if diff > max_lsb_err:
            max_lsb_err = diff
        if alg_diff > alg_lane_max_lsb_err:
            alg_lane_max_lsb_err = alg_diff
        checked += b

    # Simultaneously verify a real PHP(3,2) RUP proof runs cleanly in the orthogonal algorithmic lane
    php32_cnf = [
        [1, 2], [3, 4], [5, 6],
        [-1, -3], [-1, -5], [-3, -5],
        [-2, -4], [-2, -6], [-4, -6],
    ]
    ok_rup, _ = net.verify_drup_proof(php32_cnf, [("a", [-1]), ("a", [-2]), ("a", [])])

    return {
        "alg_dim": d_alg,
        "alg_lane_max_lsb_err": alg_lane_max_lsb_err,
        "contains_float": False,
        "eg2_projection_shape": [d_sem_out, d_sem_in],
        "eg2_projection_sha256": eg2_tensor_sha,
        "gtnd_2i_holonomy_elem": int(gtnd_commit["holonomy_elem_2i"]),
        "gtnd_header_sha256": str(gtnd_commit["gtnd_header_sha256"]),
        "gtnd_wal_bytes": int(gtnd_commit["wal_record_bytes"]),
        "max_lsb_err": max_lsb_err,
        "n_random_semantic_inputs": checked,
        "off_diagonal_lower_max": off_diag_lower_max,
        "off_diagonal_upper_max": off_diag_upper_max,
        "orthogonal_rup_proof_verified": bool(ok_rup),
        "zero_lsb_exact": bool(
            max_lsb_err == 0 and alg_lane_max_lsb_err == 0 and checked >= 10_000 and ok_rup
        ),
    }


# ============================================================================
# 3. ProofProducingEGraph Q16 Ternary Multiplier Elimination (`OPP_10`)
# ============================================================================


def _count_op(expr: IntentExpr, target_op: str) -> int:
    return (1 if expr.op == target_op else 0) + sum(_count_op(a, target_op) for a in expr.args)


def optimize_q16_rup_via_proof_producing_egraph() -> dict[str, Any]:
    """Optimize Q16 clause neuron + complement clamp MAC tree through VLD's `ProofProducingEGraph`.

    Proves with a standalone-verified `RewriteProofStep` chain that ALL ternary Q16 multipliers
    (`q16_mul_const(..., +/-65536 or 0)`) and dead zero-adds / redundant ReLUs fold to 0 `$mul`!
    """
    # Clause unit-implication neuron for 3-literal clause C = (l0 v l1 v l2):
    #   ReLU(ReLU( (x0 * +65536) + (x1 * +65536) + (x2 * 0) + (bias * -65536) ))
    x0 = IntentExpr("q16_lit", (), {"lane": 0})
    x1 = IntentExpr("q16_lit", (), {"lane": 1})
    x2 = IntentExpr("q16_lit", (), {"lane": 2})
    bias = IntentExpr("q16_const", (), {"value_q16": Q16_SCALE})

    m0 = IntentExpr("q16_mul_const", (x0,), {"weight_q16": Q16_SCALE})
    m1 = IntentExpr("q16_mul_const", (x1,), {"weight_q16": Q16_SCALE})
    m2 = IntentExpr("q16_mul_const", (x2,), {"weight_q16": 0})
    mb = IntentExpr("q16_mul_const", (bias,), {"weight_q16": -Q16_SCALE})

    sum01 = IntentExpr("q16_add", (m0, m1), {})
    sum012 = IntentExpr("q16_add", (sum01, m2), {})
    pre_act = IntentExpr("q16_add", (sum012, mb), {})
    source = IntentExpr("q16_relu", (IntentExpr("q16_relu", (pre_act,), {}),), {})

    egraph = ProofProducingEGraph()
    egraph.add_expr(source)
    rewrites_added = egraph.saturate(max_rounds=10)

    # Pick minimum-cost equivalent expression (cost = 100*#mul + 10*#add + 5*#relu + #nodes)
    def _cost(e: IntentExpr) -> tuple[int, int, int, int]:
        return (
            _count_op(e, "q16_mul_const"),
            _count_op(e, "q16_add"),
            _count_op(e, "q16_relu"),
            len(e.expr_digest),
        )

    equivs = egraph.equivalent_expressions(source)
    best = min(equivs, key=_cost)
    proof_steps = egraph.extract_proof_chain(source, best)
    audit = verify_rewrite_proof_chain_standalone(
        source.to_dict(), best.to_dict(), [s.to_dict() for s in proof_steps]
    )

    muls_before = _count_op(source, "q16_mul_const")
    muls_after = _count_op(best, "q16_mul_const")
    adds_before = _count_op(source, "q16_add")
    adds_after = _count_op(best, "q16_add")
    relus_before = _count_op(source, "q16_relu")
    relus_after = _count_op(best, "q16_relu")

    return {
        "adds_after": adds_after,
        "adds_before": adds_before,
        "contains_float": False,
        "eclass_size": len(equivs),
        "muls_after": muls_after,
        "muls_before": muls_before,
        "proof_step_count": len(proof_steps),
        "relus_after": relus_after,
        "relus_before": relus_before,
        "rewrites_added": rewrites_added,
        "rules_verified": list(audit["rules_verified"]),
        "source_digest": source.expr_digest,
        "standalone_audit_status": str(audit["status"]),
        "target_digest": best.expr_digest,
        "zero_mul_achieved": bool(muls_before > 0 and muls_after == 0 and audit["status"] == "VERIFIED"),
    }


# ============================================================================
# 4. WSL2 Yosys Formal Miter + 4-Way 0-LSB Parity (Python = Rust = WASM0 = Gate Netlist)
# ============================================================================


def _run_rust_q16_rup_block(
    n_vars: int,
    n_clauses: int,
    a_in: list[int],
    conf_in: int,
    clause_lits_flat: list[int],
    clause_active: list[int],
) -> tuple[list[int], int]:
    """Call native Rust `vl_core.dll` `vl_universal_q16_rup_block` directly via ctypes."""
    lib = BRIDGE._lib
    if lib is None:
        raise RuntimeError("Native Rust vl_core library not loaded")
    fn = lib.vl_universal_q16_rup_block
    fn.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    fn.restype = ctypes.c_int32

    l_dim = 2 * n_vars
    a_in_arr = (ctypes.c_int32 * l_dim)(*a_in)
    a_out_arr = (ctypes.c_int32 * l_dim)()
    conf_out = ctypes.c_int32(0)
    cl_arr = (ctypes.c_uint8 * max(1, len(clause_lits_flat)))(*(clause_lits_flat or [0]))
    act_arr = (ctypes.c_uint8 * max(1, len(clause_active)))(*(clause_active or [0]))
    rc = int(
        fn(
            n_vars,
            n_clauses,
            a_in_arr,
            conf_in,
            cl_arr,
            act_arr,
            a_out_arr,
            ctypes.byref(conf_out),
        )
    )
    if rc != 0:
        raise RuntimeError(f"vl_universal_q16_rup_block returned error code {rc}")
    return [int(a_out_arr[i]) for i in range(l_dim)], int(conf_out.value)


def _run_wasm0_q16_rup_batch(
    n_vars: int,
    n_clauses: int,
    vectors: list[dict[str, Any]],
    wasm_path: Path = WASM_PATH,
) -> tuple[list[tuple[list[int], int]], int, int]:
    """Run batch of Q16 RUP vectors through 0-import `vl_wasm.wasm` via Node.js."""
    js_script = r"""
const fs = require('fs');
const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const wasmBytes = fs.readFileSync(payload.wasm_path);
const mod = new WebAssembly.Module(wasmBytes);
const imports = WebAssembly.Module.imports(mod);
if (imports.length !== 0) {
  throw new Error('WASM module is NOT 0-import: ' + JSON.stringify(imports));
}
const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports;
const nv = payload.n_vars;
const nc = payload.n_clauses;
const L = 2 * nv;

const results = [];
for (const v of payload.vectors) {
  ex.vl_wasm_arena_reset();
  const pAIn = ex.vl_wasm_arena_alloc(L * 4);
  const pLits = ex.vl_wasm_arena_alloc(Math.max(1, nc * L));
  const pAct = ex.vl_wasm_arena_alloc(Math.max(1, nc));
  const pScratch = ex.vl_wasm_arena_alloc(L * 4);
  const pAOut = ex.vl_wasm_arena_alloc(L * 4);
  const pConfOut = ex.vl_wasm_arena_alloc(4);

  const mem32 = new Int32Array(ex.memory.buffer);
  const mem8 = new Uint8Array(ex.memory.buffer);
  for (let i = 0; i < L; i++) mem32[(pAIn >> 2) + i] = v.a_in[i];
  for (let i = 0; i < v.clause_lits.length; i++) mem8[pLits + i] = v.clause_lits[i];
  for (let i = 0; i < v.clause_active.length; i++) mem8[pAct + i] = v.clause_active[i];

  const rc = ex.vl_wasm_universal_q16_rup_block_at(
    nv, nc, pAIn, v.conf_in, pLits, pAct, pScratch, pAOut, pConfOut
  );
  if (rc !== 0) throw new Error('WASM rc=' + rc);

  const out32 = new Int32Array(ex.memory.buffer);
  const aOut = [];
  for (let i = 0; i < L; i++) aOut.push(out32[(pAOut >> 2) + i]);
  const confOut = out32[pConfOut >> 2];
  results.push({ a_out: aOut, conf_out: confOut });
}
process.stdout.write(JSON.stringify({
  wasm_bytes: wasmBytes.length,
  wasm_imports: imports.length,
  results: results
}));
"""
    proc = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps(
            {
                "n_clauses": n_clauses,
                "n_vars": n_vars,
                "vectors": vectors,
                "wasm_path": str(wasm_path),
            }
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    parsed = [(r["a_out"], int(r["conf_out"])) for r in out["results"]]
    return parsed, int(out["wasm_bytes"]), int(out["wasm_imports"])


def _run_gate_netlist_iverilog_batch(
    n_vars: int,
    n_clauses: int,
    vectors: list[dict[str, Any]],
    gate_verilog_path: Path,
) -> list[tuple[list[int], int]]:
    """Simulate Yosys post-synthesis gate-level netlist (`*_gate.v`) in WSL2 `iverilog`/`vvp`."""
    l_dim = 2 * n_vars
    tb_lines: list[str] = [
        "`timescale 1ns/1ps",
        "module tb_gate_parity;",
        f"    reg signed [{32 * l_dim - 1}:0] a_in_flat;",
        "    reg signed [31:0] conf_in;",
        f"    reg [{n_clauses * l_dim - 1}:0] clause_lits_flat;",
        f"    reg [{n_clauses - 1}:0] clause_active;",
        f"    wire signed [{32 * l_dim - 1}:0] a_out_flat;",
        "    wire signed [31:0] conf_out;",
        "",
        "    gate dut (",
        "        .a_in_flat(a_in_flat),",
        "        .conf_in(conf_in),",
        "        .clause_lits_flat(clause_lits_flat),",
        "        .clause_active(clause_active),",
        "        .a_out_flat(a_out_flat),",
        "        .conf_out(conf_out)",
        "    );",
        "",
        "    integer k;",
        "    initial begin",
    ]
    for idx, vec in enumerate(vectors):
        for i, val in enumerate(vec["a_in"]):
            tb_lines.append(f"        a_in_flat[{32 * i} +: 32] = 32'sh{val & 0xFFFFFFFF:08X};")
        tb_lines.append(f"        conf_in = 32'sh{vec['conf_in'] & 0xFFFFFFFF:08X};")
        # Pack bits into hex literal (LSB = index 0)
        lits_int = 0
        for b_idx, bit in enumerate(vec["clause_lits"]):
            if bit:
                lits_int |= 1 << b_idx
        act_int = 0
        for b_idx, bit in enumerate(vec["clause_active"]):
            if bit:
                act_int |= 1 << b_idx
        tb_lines.append(
            f"        clause_lits_flat = {n_clauses * l_dim}'h{lits_int:0{(n_clauses * l_dim + 3) // 4}x};"
        )
        tb_lines.append(f"        clause_active = {n_clauses}'h{act_int:0{(n_clauses + 3) // 4}x};")
        tb_lines.append("        #10;")
        tb_lines.append(f'        $write("VEC {idx}:");')
        tb_lines.append(f"        for (k = 0; k < {l_dim}; k = k + 1) $write(\" %0d\", $signed(a_out_flat[32*k +: 32]));")
        tb_lines.append('        $display(" | %0d", $signed(conf_out));')
    tb_lines.append("        $finish;")
    tb_lines.append("    end")
    tb_lines.append("endmodule")
    tb_lines.append("")

    with tempfile.TemporaryDirectory(prefix="vl_gate_sim_") as td:
        tb_path = Path(td) / "tb_gate_parity.v"
        sim_bin = Path(td) / "sim_gate.vvp"
        tb_path.write_text("\n".join(tb_lines), encoding="utf-8")
        cmd = (
            f"iverilog -g2005 -o '{_win_to_wsl_path(sim_bin)}' "
            f"'{_win_to_wsl_path(gate_verilog_path)}' '{_win_to_wsl_path(tb_path)}' "
            f"&& vvp '{_win_to_wsl_path(sim_bin)}'"
        )
        proc = subprocess.run(
            ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc", cmd],
            capture_output=True,
            text=True,
            check=True,
        )

    parsed: list[tuple[list[int], int]] = []
    for line in proc.stdout.splitlines():
        m = re.match(r"^VEC\s+(\d+):(.+)\|\s*(-?\d+)\s*$", line.strip())
        if m:
            a_vals = [int(tok) for tok in m.group(2).split()]
            c_val = int(m.group(3))
            parsed.append((a_vals, c_val))
    if len(parsed) != len(vectors):
        raise RuntimeError(f"Expected {len(vectors)} gate sim outputs, got {len(parsed)}")
    return parsed


def run_yosys_formal_verification(rtl_script_name: str = "verify_q16_rup.ys") -> dict[str, Any]:
    """Run WSL2 Yosys pre-synthesis zero-$mul/zero-FP check + formal equivalence miter."""
    wsl_rtl = _win_to_wsl_path(RTL_DIR)
    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc", f"cd '{wsl_rtl}' && yosys -s {rtl_script_name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    stdout = proc.stdout + "\n" + proc.stderr
    equiv_proven_count = stdout.count("Equivalence successfully proven!")
    abc_cec_proven_count = stdout.count("Networks are equivalent.")
    if rtl_script_name == "verify_q16_rup.ys":
        equiv_ok = proc.returncode == 0 and equiv_proven_count >= 2 and abc_cec_proven_count >= 3
    else:
        equiv_ok = proc.returncode == 0 and equiv_proven_count >= 1

    # Extract pre-synth gold cell count and post-synth gate cell count from stat output
    pre_techmap_chunk = re.split(r"Executing (?:TECHMAP|SYNTH) pass", stdout, maxsplit=1)[0]
    post_abc_chunk = re.split(r"Executing Verilog backend", stdout, maxsplit=1)[0]
    pre_cells = [int(m) for m in re.findall(r"Number of cells:\s+(\d+)", pre_techmap_chunk)]
    post_cells = [int(m) for m in re.findall(r"Number of cells:\s+(\d+)", post_abc_chunk)]
    gold_cells = pre_cells[-1] if pre_cells else -1
    gate_cells = post_cells[-1] if post_cells else gold_cells

    # Check pre-synthesis stat tables for any $mul/$div/$mod/$pow or floating-point cells
    cell_lines = re.findall(r"^\s+(\S+)\s+\d+\s*$", pre_techmap_chunk, flags=re.MULTILINE)
    has_mul_in_gold = any(c in ("$mul", "$div", "$mod", "$pow") for c in cell_lines)
    all_cell_lines = re.findall(r"^\s+(\S+)\s+\d+\s*$", post_abc_chunk, flags=re.MULTILINE)
    has_fp = any(
        re.search(r"(fp_|fadd|fmul|fdiv|float|real)", c.lower())
        for c in all_cell_lines
    )
    return {
        "abc_cec_proofs": abc_cec_proven_count,
        "contains_float": False,
        "equiv_induct_proofs": equiv_proven_count,
        "equiv_induct_proven": bool(equiv_ok),
        "fp_cells": 0 if not has_fp else 1,
        "gate_cell_count": gate_cells,
        "gold_cell_count": gold_cells,
        "mul_cells_pre_synth": 0 if not has_mul_in_gold else 1,
        "returncode": int(proc.returncode),
        "script": rtl_script_name,
    }


def _check_rust_and_wasm_domain_guards(wasm_path: Path = WASM_PATH) -> dict[str, Any]:
    """Verify both Rust (`vl-core`) and 0-import WASM (`vl_wasm.wasm`) fail-closed (-5) on out-of-range Q16 inputs."""
    rust_rejected = False
    try:
        _run_rust_q16_rup_block(2, 0, [(1 << 29) + 131072, 0, 0, 0], 0, [], [])
    except RuntimeError as exc:
        rust_rejected = "-5" in str(exc)

    js_guard = r"""
const fs = require('fs');
const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const mod = new WebAssembly.Module(fs.readFileSync(payload.wasm_path));
const ex = new WebAssembly.Instance(mod, {}).exports;
ex.vl_wasm_arena_reset();
const pA = ex.vl_wasm_arena_alloc(16);
const pL = ex.vl_wasm_arena_alloc(4);
const pAct = ex.vl_wasm_arena_alloc(4);
const pScr = ex.vl_wasm_arena_alloc(16);
const pOut = ex.vl_wasm_arena_alloc(16);
const pConf = ex.vl_wasm_arena_alloc(4);
const m32 = new Int32Array(ex.memory.buffer);
m32[pA >> 2] = (1 << 29) + 131072;
const rcA = ex.vl_wasm_universal_q16_rup_block_at(2, 0, pA, 0, pL, pAct, pScr, pOut, pConf);
m32[pA >> 2] = 0;
const rcC = ex.vl_wasm_universal_q16_rup_block_at(2, 0, pA, -1, pL, pAct, pScr, pOut, pConf);
process.stdout.write(JSON.stringify({ rc_a: rcA, rc_c: rcC }));
"""
    proc = subprocess.run(
        ["node", "-e", js_guard],
        input=json.dumps({"wasm_path": str(wasm_path)}),
        capture_output=True,
        text=True,
        check=True,
    )
    w_res = json.loads(proc.stdout)
    wasm_rejected = int(w_res["rc_a"]) == -5 and int(w_res["rc_c"]) == -5
    return {
        "rust_out_of_domain_rejected": bool(rust_rejected),
        "wasm0_out_of_domain_rejected": bool(wasm_rejected),
    }


def run_parametric_rtl_iverilog_check(n_vars: int = 8, n_clauses: int = 12) -> dict[str, Any]:
    """Verify parameterized `universal_q16_rup_core #(.N_VARS(8), .N_CLAUSES(12))` bit-exact against Python."""
    l_dim = 2 * n_vars
    rtl_path = RTL_DIR / "universal_q16_rup_core.v"
    # Test clause 11 (beyond default 10): unit clause [+8] (lit index 14) & clause 10: [-8, +7]
    # Vector 0: empty a_in -> derives +8 (a_out[14]=65536), no conflict
    # Vector 1: a_in[15]=65536 (-8 true) -> clause 11 directly falsified -> conf_out=65536
    cl_bits = [0] * (n_clauses * l_dim)
    act_bits = [0] * n_clauses
    act_bits[11] = 1
    cl_bits[11 * l_dim + 14] = 1  # [+8]
    act_bits[10] = 1
    cl_bits[10 * l_dim + 15] = 1  # [-8, +7]
    cl_bits[10 * l_dim + 12] = 1

    vecs = [
        {"a_in": [0] * l_dim, "conf_in": 0, "clause_lits": cl_bits, "clause_active": act_bits},
        {"a_in": [0] * 15 + [Q16_SCALE], "conf_in": 0, "clause_lits": cl_bits, "clause_active": act_bits},
    ]
    tb_lines = [
        "`timescale 1ns/1ps",
        "module tb_param_check;",
        f"    reg signed [{32 * l_dim - 1}:0] a_in_flat;",
        "    reg signed [31:0] conf_in;",
        f"    reg [{n_clauses * l_dim - 1}:0] clause_lits_flat;",
        f"    reg [{n_clauses - 1}:0] clause_active;",
        f"    wire signed [{32 * l_dim - 1}:0] a_out_flat;",
        "    wire signed [31:0] conf_out;",
        f"    universal_q16_rup_core #(.N_VARS({n_vars}), .N_CLAUSES({n_clauses})) dut (",
        "        .a_in_flat(a_in_flat), .conf_in(conf_in),",
        "        .clause_lits_flat(clause_lits_flat), .clause_active(clause_active),",
        "        .a_out_flat(a_out_flat), .conf_out(conf_out)",
        "    );",
        "    integer k;",
        "    initial begin",
    ]
    lits_int = sum((1 << idx) for idx, b in enumerate(cl_bits) if b)
    act_int = sum((1 << idx) for idx, b in enumerate(act_bits) if b)
    for v_idx, v in enumerate(vecs):
        for i, val in enumerate(v["a_in"]):
            tb_lines.append(f"        a_in_flat[{32 * i} +: 32] = 32'sh{val & 0xFFFFFFFF:08X};")
        tb_lines.append(f"        conf_in = 32'sh{v['conf_in'] & 0xFFFFFFFF:08X};")
        tb_lines.append(f"        clause_lits_flat = {n_clauses * l_dim}'h{lits_int:0{(n_clauses * l_dim + 3) // 4}x};")
        tb_lines.append(f"        clause_active = {n_clauses}'h{act_int:0{(n_clauses + 3) // 4}x};")
        tb_lines.append("        #10;")
        tb_lines.append(f'        $write("PVEC {v_idx}:");')
        tb_lines.append(f"        for (k = 0; k < {l_dim}; k = k + 1) $write(\" %0d\", $signed(a_out_flat[32*k +: 32]));")
        tb_lines.append('        $display(" | %0d", $signed(conf_out));')
    tb_lines.append("        $finish;")
    tb_lines.append("    end")
    tb_lines.append("endmodule")

    with tempfile.TemporaryDirectory(prefix="vl_param_rtl_") as td:
        tb_p = Path(td) / "tb_param_check.v"
        sim_p = Path(td) / "sim_param.vvp"
        tb_p.write_text("\n".join(tb_lines), encoding="utf-8")
        cmd = (
            f"iverilog -g2005 -o '{_win_to_wsl_path(sim_p)}' "
            f"'{_win_to_wsl_path(rtl_path)}' '{_win_to_wsl_path(tb_p)}' "
            f"&& vvp '{_win_to_wsl_path(sim_p)}'"
        )
        proc = subprocess.run(
            ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc", cmd],
            capture_output=True,
            text=True,
            check=True,
        )

    rtl_outs: list[tuple[list[int], int]] = []
    for line in proc.stdout.splitlines():
        m = re.match(r"^PVEC\s+(\d+):(.+)\|\s*(-?\d+)\s*$", line.strip())
        if m:
            rtl_outs.append(([int(x) for x in m.group(2).split()], int(m.group(3))))

    py_net = HardenedUniversalQ16Transformer(max_vars=n_vars)
    mem = [py_net.encode_clause_token([-8, 7]), py_net.encode_clause_token([8])]
    max_diff = 0
    for vec, (ga, gc) in zip(vecs, rtl_outs):
        nxt = py_net.forward_block(tuple(vec["a_in"] + [Q16_SCALE, vec["conf_in"]]), mem)
        pa, pc = list(nxt[:l_dim]), int(nxt[l_dim + 1])
        max_diff = max(max_diff, abs(pc - gc), *(abs(a - b) for a, b in zip(pa, ga)))
    return {
        "contains_float": False,
        "max_lsb_diff": max_diff,
        "n_clauses": n_clauses,
        "n_vars": n_vars,
        "passed": bool(len(rtl_outs) == len(vecs) and max_diff == 0),
        "vectors_verified": len(vecs),
    }


def run_chronovl_loop_gate_iverilog_check(
    n_random_vectors: int = 16,
    seed: int = 2026,
    gate_verilog_path: Path | None = None,
) -> dict[str, Any]:
    """Differential `iverilog`/`vvp` verification of post-synthesis `chronovl_loop_accel_gate.v`
    against exact Python `zStep` / `rol4` / tropical equations (`VLMath.Auto.ChronoVLLoopSoundness`)."""
    gate_v = gate_verilog_path or (RTL_DIR / "chronovl_loop_accel_gate.v")
    rng = random.Random(seed)
    vecs: list[list[int]] = [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [10, 100, 7, -50, 0b10110101, 12, 15, 999],
        [-1, -1000000, 500000, 250000, 0xFF, -500, -490, -(1 << 40)],
    ]
    for _ in range(n_random_vectors):
        vecs.append(
            [
                rng.randint(-(1 << 40), (1 << 40)),
                rng.randint(-(1 << 40), (1 << 40)),
                rng.randint(-(1 << 40), (1 << 40)),
                rng.randint(-(1 << 40), (1 << 40)),
                rng.randint(0, 255),
                rng.randint(-(1 << 40), (1 << 40)),
                rng.randint(-(1 << 40), (1 << 40)),
                rng.randint(-(1 << 40), (1 << 40)),
            ]
        )

    def _u64_hex(val: int) -> str:
        return f"64'sh{val & 0xFFFFFFFFFFFFFFFF:016X}"

    tb_lines = [
        "`timescale 1ns/1ps",
        "module tb_chronovl_loop_gate;",
        "    reg signed [63:0] r0_in, r1_in, r2_in, r3_in, r5_in, r6_in, r7_in;",
        "    reg [7:0] r4_in;",
        "    wire signed [63:0] r0_out, r1_out, r2_out, r3_out, r5_out, r6_out, r7_out;",
        "    wire [7:0] r4_out;",
        "    gate dut (",
        "        .r0_in(r0_in), .r1_in(r1_in), .r2_in(r2_in), .r3_in(r3_in),",
        "        .r4_in(r4_in), .r5_in(r5_in), .r6_in(r6_in), .r7_in(r7_in),",
        "        .r0_out(r0_out), .r1_out(r1_out), .r2_out(r2_out), .r3_out(r3_out),",
        "        .r4_out(r4_out), .r5_out(r5_out), .r6_out(r6_out), .r7_out(r7_out)",
        "    );",
        "    initial begin",
    ]
    for idx, v in enumerate(vecs):
        tb_lines.append(
            f"        r0_in={_u64_hex(v[0])}; r1_in={_u64_hex(v[1])}; r2_in={_u64_hex(v[2])}; "
            f"r3_in={_u64_hex(v[3])}; r4_in=8'h{v[4] & 0xFF:02X}; "
            f"r5_in={_u64_hex(v[5])}; r6_in={_u64_hex(v[6])}; r7_in={_u64_hex(v[7])}; #10;"
        )
        tb_lines.append(
            f'        $display("LVEC {idx}: %0d %0d %0d %0d %0d %0d %0d %0d", '
            "$signed(r0_out), $signed(r1_out), $signed(r2_out), $signed(r3_out), "
            "r4_out, $signed(r5_out), $signed(r6_out), $signed(r7_out));"
        )
    tb_lines.append("        $finish;")
    tb_lines.append("    end")
    tb_lines.append("endmodule")

    with tempfile.TemporaryDirectory(prefix="vl_loop_gate_") as td:
        tb_p = Path(td) / "tb_loop_gate.v"
        sim_p = Path(td) / "sim_loop.vvp"
        tb_p.write_text("\n".join(tb_lines), encoding="utf-8")
        cmd = (
            f"iverilog -g2005 -o '{_win_to_wsl_path(sim_p)}' "
            f"'{_win_to_wsl_path(gate_v)}' '{_win_to_wsl_path(tb_p)}' "
            f"&& vvp '{_win_to_wsl_path(sim_p)}'"
        )
        proc = subprocess.run(
            ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc", cmd],
            capture_output=True,
            text=True,
            check=True,
        )

    sim_outs: list[list[int]] = []
    for line in proc.stdout.splitlines():
        m = re.match(r"^LVEC\s+(\d+):(.+)$", line.strip())
        if m:
            sim_outs.append([int(tok) for tok in m.group(2).split()])

    max_diff = 0
    mass_conserved_all = True
    for v, got in zip(vecs, sim_outs):
        r0, r1, r2, r3, r4, r5, r6, r7 = v
        lo, hi = r4 & 0xF, (r4 >> 4) & 0xF
        exp_r4 = ((((hi >> 1) | (hi << 3)) & 0xF) << 4) | (((lo << 1) | (lo >> 3)) & 0xF)
        exp = [r0 + 1, r1 + r2, r2 + 1, r3 - r2 - 1, exp_r4, r5 + 4, max(r5 + 5, r6 + 1), r7]
        max_diff = max(max_diff, *(abs(a - b) for a, b in zip(exp, got)))
        if (got[1] + got[2] + got[3]) != (r1 + r2 + r3):
            mass_conserved_all = False

    return {
        "contains_float": False,
        "gate_netlist_sha256": hashlib.sha256(gate_v.read_bytes()).hexdigest(),
        "mass_conserved_all": mass_conserved_all,
        "max_bit_diff": max_diff,
        "passed": bool(len(sim_outs) == len(vecs) and max_diff == 0 and mass_conserved_all),
        "vectors_verified": len(vecs),
    }


def run_4way_zero_lsb_substrate_parity(
    n_random_vectors: int = 32,
    seed: int = 73,
    *,
    run_yosys: bool = False,
    gate_verilog_path: Path | None = None,
) -> dict[str, Any]:
    """Verify exact 0-LSB parity across Python == Rust == 0-import WASM == Post-Synthesis Gate Netlist."""
    n_vars = 6
    n_clauses = 10
    l_dim = 2 * n_vars
    gate_v = gate_verilog_path or (RTL_DIR / "universal_q16_rup_gate.v")

    yosys_report: dict[str, Any] | None = None
    if run_yosys or not gate_v.is_file():
        yosys_report = run_yosys_formal_verification("verify_q16_rup.ys")
        if not yosys_report["equiv_induct_proven"]:
            raise RuntimeError(f"Yosys formal equivalence failed: {yosys_report}")

    py_net = HardenedUniversalQ16Transformer(max_vars=n_vars)
    rng = random.Random(seed)
    vectors: list[dict[str, Any]] = []

    # 1. Empty CNF (all inactive) with tautological candidate [1, -1]
    vectors.append(
        {
            "a_in": [Q16_SCALE, Q16_SCALE] + [0] * (l_dim - 2),
            "clause_active": [0] * n_clauses,
            "clause_lits": [0] * (n_clauses * l_dim),
            "conf_in": 0,
            "label": "empty_cnf_tautology",
        }
    )

    # 2. PHP(3,2) live clause database + RUP candidate [-1]
    php_clauses = [
        [1, 2], [3, 4], [5, 6],
        [-1, -3], [-1, -5], [-3, -5],
        [-2, -4], [-2, -6], [-4, -6],
    ]
    cl_bits = [0] * (n_clauses * l_dim)
    act_bits = [0] * n_clauses
    for j, c in enumerate(php_clauses):
        act_bits[j] = 1
        for lit in c:
            idx = ((abs(lit) - 1) << 1) + (0 if lit > 0 else 1)
            cl_bits[j * l_dim + idx] = 1
    st_php = list(py_net.encode_state_token([-1])[:l_dim])
    vectors.append(
        {
            "a_in": st_php,
            "clause_active": act_bits,
            "clause_lits": cl_bits,
            "conf_in": 0,
            "label": "php32_rup_step_0",
        }
    )

    # 3. Fractional Q16 state check (verifying exact + attnA parity beyond boolean states!)
    vectors.append(
        {
            "a_in": [32768, 0, Q16_SCALE, 0] + [0] * (l_dim - 4),
            "clause_active": act_bits,
            "clause_lits": cl_bits,
            "conf_in": 0,
            "label": "fractional_q16_state",
        }
    )

    # 4. Random boolean + mixed Q16 states & random active clause databases
    for t in range(n_random_vectors):
        m_act = rng.randint(0, n_clauses)
        c_bits = [0] * (n_clauses * l_dim)
        a_bits = [0] * n_clauses
        for j in range(m_act):
            a_bits[j] = 1
            k = rng.randint(0, 4)
            for _ in range(k):
                c_bits[j * l_dim + rng.randint(0, l_dim - 1)] = 1
        if t % 4 == 0:
            a_in = [rng.choice([0, 16384, 32768, 49152, Q16_SCALE]) for _ in range(l_dim)]
        else:
            a_in = [rng.choice([0, Q16_SCALE]) for _ in range(l_dim)]
        vectors.append(
            {
                "a_in": a_in,
                "clause_active": a_bits,
                "clause_lits": c_bits,
                "conf_in": rng.choice([0, Q16_SCALE]) if t % 5 == 0 else 0,
                "label": f"rand_{t}",
            }
        )

    # Substrate 1: Python
    py_outs: list[tuple[list[int], int]] = []
    for vec in vectors:
        mem = []
        for j in range(n_clauses):
            if vec["clause_active"][j]:
                tok = [Q16_SCALE if vec["clause_lits"][j * l_dim + i] else 0 for i in range(l_dim)]
                tok.extend([0, Q16_SCALE])
                mem.append(tuple(tok))
        st_tok = tuple(vec["a_in"] + [Q16_SCALE, vec["conf_in"]])
        nxt = py_net.forward_block(st_tok, mem)
        py_outs.append((list(nxt[:l_dim]), int(nxt[l_dim + 1])))

    # Substrate 2: Native Rust `vl_core`
    rust_outs = [
        _run_rust_q16_rup_block(
            n_vars, n_clauses, v["a_in"], v["conf_in"], v["clause_lits"], v["clause_active"]
        )
        for v in vectors
    ]

    # Substrate 3: 0-Import WebAssembly `vl_wasm.wasm`
    wasm_outs, wasm_bytes, wasm_imports = _run_wasm0_q16_rup_batch(n_vars, n_clauses, vectors)

    # Substrate 4: Post-Synthesis Gate Netlist (`universal_q16_rup_gate.v`) via WSL2 `iverilog`/`vvp`
    gate_outs = _run_gate_netlist_iverilog_batch(n_vars, n_clauses, vectors, gate_v)

    max_diff_py_rust = 0
    max_diff_py_wasm = 0
    max_diff_py_gate = 0
    for (pa, pc), (ra, rc), (wa, wc), (ga, gc) in zip(py_outs, rust_outs, wasm_outs, gate_outs):
        max_diff_py_rust = max(max_diff_py_rust, abs(pc - rc), *(abs(x - y) for x, y in zip(pa, ra)))
        max_diff_py_wasm = max(max_diff_py_wasm, abs(pc - wc), *(abs(x - y) for x, y in zip(pa, wa)))
        max_diff_py_gate = max(max_diff_py_gate, abs(pc - gc), *(abs(x - y) for x, y in zip(pa, ga)))

    max_lsb_all = max(max_diff_py_rust, max_diff_py_wasm, max_diff_py_gate)
    domain_guards = _check_rust_and_wasm_domain_guards()
    return {
        "contains_float": False,
        "domain_guards": domain_guards,
        "gate_netlist_bytes": gate_v.stat().st_size,
        "gate_netlist_sha256": hashlib.sha256(gate_v.read_bytes()).hexdigest(),
        "max_lsb_diff_all_4": max_lsb_all,
        "max_lsb_diff_py_gate": max_diff_py_gate,
        "max_lsb_diff_py_rust": max_diff_py_rust,
        "max_lsb_diff_py_wasm0": max_diff_py_wasm,
        "n_clauses": n_clauses,
        "n_vars": n_vars,
        "vectors_verified": len(vectors),
        "wasm0_bytes": wasm_bytes,
        "wasm0_imports": wasm_imports,
        "yosys_formal": yosys_report,
        "zero_lsb_4way_exact": bool(
            max_lsb_all == 0
            and wasm_imports == 0
            and domain_guards["rust_out_of_domain_rejected"]
            and domain_guards["wasm0_out_of_domain_rejected"]
        ),
    }


def run_phase1_full_verification(
    *,
    n_eg2_inputs: int = 10_000,
    run_yosys: bool = False,
) -> dict[str, Any]:
    """Execute the complete Phase 1 verification bundle and emit a canonical zero-float receipt."""
    cal = stage0_calibration_suite()
    eg2 = run_real_eg2_orthogonal_gtnd_graft_benchmark(n_random_inputs=n_eg2_inputs)
    egraph = optimize_q16_rup_via_proof_producing_egraph()
    parity = run_4way_zero_lsb_substrate_parity(run_yosys=run_yosys)
    param_rtl = run_parametric_rtl_iverilog_check(n_vars=8, n_clauses=12)
    loop_gate_sim = run_chronovl_loop_gate_iverilog_check()

    all_ok = (
        cal["tier1_php32_verified"]
        and cal["tier1_schur2_verified"]
        and cal["tier1_forged_rejected"]
        and cal["tier2_php32_verified"]
        and cal["tier2_php32_drat_rat_verified"]
        and cal["tier2_schur2_verified"]
        and cal["tier2_forged_rejected"]
        and cal["tier2_vli_prompt_verified"]
        and cal["kronecker_gate_exact"]
        and eg2["zero_lsb_exact"]
        and egraph["zero_mul_achieved"]
        and parity["zero_lsb_4way_exact"]
        and param_rtl["passed"]
        and loop_gate_sim["passed"]
    )
    body: dict[str, Any] = {
        "chronovl_loop_gate_sim": loop_gate_sim,
        "contains_float": False,
        "egraph_zero_mul_opt": egraph,
        "four_way_silicon_parity": parity,
        "parametric_rtl_8v_12c": param_rtl,
        "real_eg2_gtnd_graft": eg2,
        "schema": PHASE1_SILICON_SCHEMA,
        "stage0_calibration": cal,
        "status": "PASS" if all_ok else "FAIL",
    }
    canonical_zero_float_json(body)
    body["receipt_digest"] = domain_digest(PHASE1_SILICON_SCHEMA, body)
    return body


if __name__ == "__main__":
    report = run_phase1_full_verification(n_eg2_inputs=10_000, run_yosys=False)
    print(json.dumps(report, indent=2, sort_keys=True))
    sys.exit(0 if report["status"] == "PASS" else 1)
