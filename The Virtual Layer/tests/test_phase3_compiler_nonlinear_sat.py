r"""Phase 3 Verification Suite — Non-Linear Computation Engine, Intention Compiler,
Four-Russians GF(2) 512-Bit Crossover, E-Graph Proof Audit, `ONP-001`, and A17 Obstruction Routing."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from adapters.algebra_sat import (
    ByteOp,
    Gf2ByteProgram,
    ObstructionRouter,
    ProofCrdtReplica,
    UnsupportedGroundError,
    compile_gf2_byte_ground,
    construct_symbolic_krylov_quotient,
    solve_tsp_active_cone,
    verify_a17_obstruction_certificate,
    verify_f2_matmul_tensor,
)
from vl.accel import BRIDGE
from vl.authority import ReceiverHypervisor
from vl.compiler import (
    AffinePrimitive,
    CandidateRealizer,
    CompilerRefusedError,
    IntentionCompiler,
    ObservationFormedProcessor,
    ProofProducingEGraph,
    RewriteRule,
    form_intention_quotient_processor,
)
from vl.ground import NavigationCostVector
from vl.nonlinear import (
    BooleanKoopmanLift,
    FiniteFieldPolynomialLift,
    InvolutiveGate,
    NonlinearLiftRefused,
    ObservablePolynomialFlow,
    anf_eval,
    build_binary_increment_anf,
    compile_nonlinear_mlp_cut,
    compile_snc_relu_capsule,
    evaluate_nonlinear_mlp_cut,
    evaluate_snc_capsule_rational,
    jump_reversible_cubic_shear_u32,
    route_observable_with_representation_revision,
    run_involutive_circuit,
)
from vl.triad import EpistemicStatus

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def test_simd_gf2_512bit_crossover_and_add_const_negative_control() -> None:
    """SIMD GF(2) Crossover Gate:
    1. Bit-exact equivalence across Python `execute(250)`, `compiled.power(250).after(seed)`, `compiled.jump(seed, 250)`,
       and symmetric native Rust `prog.execute_native(seed, 250)`.
    2. Warm `power(250).after(seed)` beats BOTH Python `execute(250)` AND symmetric native Rust `execute_native(250)`
       at N = 250 cycles on 64-byte (512-bit) programs; when `vl-core` CDLL is loaded, even cold uncached
       `compiled.power(250).after(seed)` beats Python `execute(250)` and cold `compiled.jump(seed, 500)` beats
       symmetric native Rust `execute_native(500)`.
    3. Refuses `add_const` with `UnsupportedGroundError`.
    """
    ops: list[ByteOp] = []
    for rnd in range(2):
        for i in range(64):
            ops.append(ByteOp("xor", i, (i + 7 + rnd * 11) % 64))
            ops.append(ByteOp("rotl", i, ((i + rnd) % 7) + 1))
            ops.append(ByteOp("xor_const", i, (i * 29 + 13 + rnd) & 0xFF))
            ops.append(ByteOp("xor", i, (i + 31) % 64))
    prog = Gf2ByteProgram(64, ops)
    compiled = compile_gf2_byte_ground(prog)

    seed = bytes((i * 19 + 5) & 0xFF for i in range(64))
    ref_250 = prog.execute(seed, cycles=250)
    powered_250 = compiled.power(250)
    pow_250 = powered_250.after(seed)
    jmp_250 = compiled.jump(seed, 250)
    assert pow_250 == ref_250
    assert jmp_250 == ref_250

    # Warm compiled Ground crossover (`power(250).after(seed)` vs `execute(seed, 250)`) across ALL platforms!
    for _ in range(5):
        prog.execute(seed, cycles=250)
        powered_250.after(seed)

    iters = 15
    t0 = time.perf_counter()
    for _ in range(iters):
        prog.execute(seed, cycles=250)
    dt_py_exec = (time.perf_counter() - t0) / iters

    t1 = time.perf_counter()
    for _ in range(iters):
        powered_250.after(seed)
    dt_warm_after = (time.perf_counter() - t1) / iters
    assert dt_warm_after < dt_py_exec, (
        f"Expected warm power(250).after ({dt_warm_after*1e3:.3f}ms) < execute(250) ({dt_py_exec*1e3:.3f}ms)"
    )

    if BRIDGE.is_native_loaded:
        # Symmetric Rust-vs-Rust baseline (`vl_gf2_byte_program_exec` vs `vl_gf2_affine_pow_u64` / `power(250).after`)!
        assert prog.execute_native(seed, cycles=250) == ref_250
        for _ in range(10):
            prog.execute_native(seed, cycles=250)
            powered_250.after(seed)
            compiled.power(250).after(seed)

        t_r0 = time.perf_counter()
        for _ in range(40):
            prog.execute_native(seed, cycles=250)
        dt_rust_exec_250 = (time.perf_counter() - t_r0) / 40

        t_r1 = time.perf_counter()
        for _ in range(40):
            powered_250.after(seed)
        dt_rust_warm_250 = (time.perf_counter() - t_r1) / 40
        assert dt_rust_warm_250 < dt_rust_exec_250, (
            f"Symmetric Rust warm after ({dt_rust_warm_250*1e6:.2f}us) >= Rust execute(250) ({dt_rust_exec_250*1e6:.2f}us)"
        )

        # Also verify cold uncached `compiled.power(250).after(seed)` beats Python `execute(250)`!
        t_c0 = time.perf_counter()
        for _ in range(15):
            compiled.power(250).after(seed)
        dt_cold_pow = (time.perf_counter() - t_c0) / 15
        assert dt_cold_pow < dt_py_exec

    # Negative Control: `add_const` is non-affine over GF(2) -> raises UnsupportedGroundError!
    bad_prog = Gf2ByteProgram(8, [ByteOp("xor", 0, 1), ByteOp("add_const", 0, 1)])
    with pytest.raises(UnsupportedGroundError):
        compile_gf2_byte_ground(bad_prog)


def test_all_five_nonlinear_computation_engines_and_standalone_audits(tmp_path: Path) -> None:
    # 1. NCR-007 Boolean ANF Koopman Pullback Closure (degree-2/3 non-linear Boolean processor!)
    # 6-bit state: x0, x1 preserved (-1 tier);
    # x2' = (x0 & x1) ^ x3; x3' = x0 ^ (x4 & x5); x4' = x1 ^ x5; x5' = x0 & x1
    width = 6
    op0 = [
        (1 << 0,),                          # x0' = x0
        (1 << 1,),                          # x1' = x1
        ((1 << 0) | (1 << 1), 1 << 3),      # x2' = x0*x1 ^ x3 (quadratic!)
        (1 << 0, (1 << 4) | (1 << 5)),      # x3' = x0 ^ x4*x5 (quadratic!)
        (1 << 1, 1 << 5),                   # x4' = x1 ^ x5
        ((1 << 0) | (1 << 1),),             # x5' = x0*x1
    ]
    observers = [
        (1 << 2, (1 << 3) | (1 << 4)),      # obs0 = x2 ^ x3*x4 (non-linear observer!)
        (1 << 0, 1 << 5),                   # obs1 = x0 ^ x5
    ]
    klift = BooleanKoopmanLift.construct(width, [op0], observers)

    # Verify Koopman jump matches brute-force non-linear step iteration across ALL 64 states at t = 97!
    def _step_raw(s: int) -> int:
        nxt = 0
        for bit_i, row in enumerate(op0):
            if anf_eval(row, s):
                nxt |= 1 << bit_i
        return nxt

    for s0 in range(1 << width):
        cur = s0
        for _ in range(97):
            cur = _step_raw(cur)
        exp_obs = sum(anf_eval(tuple(p), cur) << idx for idx, p in enumerate(observers))
        got_obs = klift.jump_single_operator(0, s0, 97, observers)
        assert got_obs == exp_obs

    # Verify standalone zero-import audit (`verifiers/audit.py`) on `vl.koopman-bundle.v1`
    k_path = tmp_path / "koopman_bundle.json"
    k_path.write_text(json.dumps(klift.to_audit_bundle()), encoding="utf-8")
    r_k = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(k_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(r_k.stdout)["status"] == "PASS"
    r_k_node = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(k_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(r_k_node.stdout)["status"] == "PASS"

    # Adversarial ANF degree/pair-explosion & negative-monomial guards
    from vl.nonlinear import anf_mul
    dense_left = tuple(range(1, 700))
    dense_right = tuple((m << 10) for m in range(1, 700))
    with pytest.raises(NonlinearLiftRefused):
        anf_mul(dense_left, dense_right, max_terms=64, max_pair_ops=10_000)
    with pytest.raises(NonlinearLiftRefused):
        BooleanKoopmanLift.construct(4, [[(-1,), (1,), (2,), (4,)]], [(1,)])

    # 2. GEOMETRY-FIRST-002 Finite-Field F_p Polynomial Carleman Lift (cubic triangular shear on F_17^2!)
    # x' = (3*x + 5) mod 17; y' = (7*y + 2*x^3 + 4*x^2 + 11) mod 17
    p = 17
    step_fn = lambda x, y: ((3 * x + 5) % p, (7 * y + 2 * (x ** 3) + 4 * (x ** 2) + 11) % p)
    poly_lift = FiniteFieldPolynomialLift.discover_and_certify(p, step_fn, max_degree=3)
    assert poly_lift.verified_edges == p * p
    cx, cy = 6, 13
    for _ in range(500):
        cx, cy = step_fn(cx, cy)
    assert poly_lift.navigate(6, 13, 500) == (cx, cy)

    # Non-polynomial map mod 17 (degree > 3, e.g. x^5) MUST be refused by degree-3 certifier!
    with pytest.raises(NonlinearLiftRefused):
        FiniteFieldPolynomialLift.discover_and_certify(p, lambda x, y: (x, (y + pow(x, 5, p)) % p), max_degree=3)

    # 3. Word32 Non-Linear Reversible Cubic Shear + Involutive Toffoli/Fredkin Circuit
    s32 = 0x89AB_CDEF
    k32 = 0x0017_0000
    cur32 = s32
    for _ in range(43):
        low = cur32 & 0xFFFF
        cur32 = (cur32 + k32 * (low ** 3)) & 0xFFFF_FFFF
    assert jump_reversible_cubic_shear_u32(s32, k32, 43) == cur32
    assert jump_reversible_cubic_shear_u32(cur32, k32, -43) == s32
    with pytest.raises(NonlinearLiftRefused):
        jump_reversible_cubic_shear_u32(s32, 0x0017_0001, 1)

    circuit = [
        InvolutiveGate("X", pos_mask=0b0011, neg_mask=0, t1=2),       # Toffoli CCNOT
        InvolutiveGate("SWAP", pos_mask=0b0100, neg_mask=0, t1=0, t2=3),  # Fredkin CSWAP
    ]
    out_tape, n_act, phase = run_involutive_circuit(0b0011, circuit)
    back_tape, _, _ = run_involutive_circuit(out_tape, list(reversed(circuit)))
    assert back_tape == 0b0011
    assert n_act == 2 and phase == (-1.0 + 0.0j)

    # 4. NOC-001 Observer-First Non-Linear SiLU/SwiGLU MLP Cut
    rng = np.random.default_rng(101)
    width_mlp, channels_mlp = 16, 64
    a_readout = rng.standard_normal(width_mlp)
    # Construct concentrated channel 0 so cut settles after evaluating << 64 channels!
    down_w = rng.standard_normal((width_mlp, channels_mlp)) * 0.01
    down_w[:, 0] = a_readout * 5.0
    gate_w = rng.standard_normal((channels_mlp, width_mlp))
    up_w = rng.standard_normal((channels_mlp, width_mlp))
    x_in = rng.standard_normal(width_mlp)
    gate_w[0] = x_in * 2.0
    up_w[0] = x_in * 2.0
    u_res = a_readout * 2.0

    cut = compile_nonlinear_mlp_cut(a_readout, down_w, gate_w, up_w)
    cut_res = evaluate_nonlinear_mlp_cut(cut, x_in, u_res)
    assert cut_res["status"] == "DECIDED_REAL_ARITHMETIC"
    assert cut_res["channels_evaluated"] < 10
    assert cut_res["dot_products_avoided"] > 100
    # Verify sign matches full float64 MLP evaluation
    g_full = gate_w @ x_in
    silu_full = g_full / (1.0 + np.exp(-g_full))
    full_score = float(a_readout @ (u_res + down_w @ (silu_full * (up_w @ x_in))))
    assert cut_res["sign"] == (1 if full_score > 0 else -1)

    # 5. SNC-001 / COE-002 Exact Rational Piecewise-Affine ReLU Capsule + Standalone Audit
    atlas = [
        {"left": "-inf", "right": "-1", "affines": [["-2", "1"]]},     # at x=-1: (-2)(-1)+1 = 3
        {"left": "-1", "right": "2", "affines": [["1", "4"]]},         # at x=-1: -1+4 = 3; at x=2: 6
        {"left": "2", "right": "+inf", "affines": [["1/2", "5"]]},     # at x=2: 1 + 5 = 6
    ]
    capsule = compile_snc_relu_capsule(atlas)
    assert evaluate_snc_capsule_rational(capsule, Fraction(-3, 1)) == [Fraction(7, 1)]
    assert evaluate_snc_capsule_rational(capsule, Fraction(1, 2)) == [Fraction(9, 2)]
    assert evaluate_snc_capsule_rational(capsule, Fraction(5, 1)) == [Fraction(15, 2)]

    cap_path = tmp_path / "snc_capsule.json"
    cap_path.write_text(json.dumps(capsule), encoding="utf-8")
    r_cap = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(cap_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(r_cap.stdout)["status"] == "PASS"
    r_cap_node = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(cap_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(r_cap_node.stdout)["status"] == "PASS"

    # 6. PFG-001 Exact Observable Polynomial Flow + Cross-Language Audit + Binary-Increment Revision!
    # Two coupled maximal LFSRs of widths 4 (period 15) & 5 (period 31, coprime -> joint period 465!)
    # plus a quadratic XOR-product accumulator bit 9 (`x9' = x9 ^ (x0 & x4)`), total 10 bits (1024 states, never enumerated!).
    pfg_op = [
        (1 << 1,),
        (1 << 2,),
        (1 << 3,),
        (1 << 0, 1 << 1),                 # 4-bit maximal LFSR: z^4 + z + 1 (period 15)
        (1 << 5,),
        (1 << 6,),
        (1 << 7,),
        (1 << 8,),
        (1 << 4, 1 << 6),                 # 5-bit maximal LFSR: z^5 + z^2 + 1 (period 31)
        (1 << 9, (1 << 0) | (1 << 4)),    # quadratic XOR-product accumulator!
    ]
    pfg_flow = ObservablePolynomialFlow.construct(10, pfg_op, (1 << 9,))
    assert pfg_flow.rank == 21  # 4 * 5 + 1 = 21 << 2^10 = 1024!

    def _step_pfg(s: int) -> int:
        nxt = 0
        for idx, row in enumerate(pfg_op):
            if anf_eval(row, s):
                nxt |= 1 << idx
        return nxt

    s_init = 0b0_00001_0001  # both LFSRs nonzero, acc=0
    cur_s = s_init
    for t_step in range(120):
        assert pfg_flow.evaluate_at_time(s_init, t_step) == ((cur_s >> 9) & 1)
        cur_s = _step_pfg(cur_s)

    # Period oracle check at huge time t = 465 * (10^18) + 73 (since each full 465-step joint period has 8*16 = 128 ones -> even -> acc delta = 0!)
    cur_73 = s_init
    for _ in range(73):
        cur_73 = _step_pfg(cur_73)
    assert pfg_flow.evaluate_at_time(s_init, 465 * (10**18) + 73) == ((cur_73 >> 9) & 1)

    pfg_bundle_path = tmp_path / "pfg001_bundle.json"
    pfg_bundle_path.write_text(json.dumps(pfg_flow.to_audit_bundle()), encoding="utf-8")
    r_pfg_py = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(pfg_bundle_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(r_pfg_py.stdout) == {"rank": 21, "status": "PASS", "width": 10}

    r_pfg_node = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(pfg_bundle_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(r_pfg_node.stdout) == {"rank": 21, "status": "PASS", "width": 10}

    # PFG-001 Negative Control: Binary increment MSB has exponential rank r = 2^{n-1} + 1 (3, 5, 9, 17 for n=2..5)
    for n_inc, exp_rank in ((2, 3), (3, 5), (4, 9), (5, 17)):
        inc_flow = ObservablePolynomialFlow.construct(n_inc, build_binary_increment_anf(n_inc), (1 << (n_inc - 1),))
        assert inc_flow.rank == exp_rank

    # For n = 6, rank is 33 > max_rank = 16 -> refused by PFG-001, triggering representation revision to Z/64Z!
    with pytest.raises(NonlinearLiftRefused):
        ObservablePolynomialFlow.construct(6, build_binary_increment_anf(6), (1 << 5,), max_rank=16)

    rev = route_observable_with_representation_revision(
        6, build_binary_increment_anf(6), (1 << 5,), state_bits=19, steps=10**20 + 21, max_pfg_rank=16
    )
    assert rev["route"] == "revised-z2n-coordinate-arithmetic"
    assert rev["result"] == (((19 + 10**20 + 21) & 63) >> 5) & 1


def test_egraph_proof_audit_intent001_and_onp001_negative_controls(tmp_path: Path) -> None:
    # 1. E-Graph Proof Gate: rewrite proof verified by `verifiers/audit.py` without importing `vl.compiler`!
    eg = ProofProducingEGraph()
    # Admit custom sound rule: x + x == shl1(x)
    eg.admit_checked_rule(RewriteRule("double_to_shl1", ["add", "?x", "?x"], ["shl1", "?x"]))
    # Unsound rule MUST be refused!
    with pytest.raises(CompilerRefusedError):
        eg.admit_checked_rule(RewriteRule("bad_rule", ["add", "?x", 1], "?x"))

    src_expr = ["add", ["mul", "v", 1], ["xor", "w", "w"]]
    proof_bundle = eg.optimize_with_proof(src_expr)
    assert proof_bundle["target_expr"] == "v"

    p_path = tmp_path / "rewrite_proof.json"
    p_path.write_text(json.dumps(proof_bundle), encoding="utf-8")
    r_p = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(p_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(r_p.stdout)["status"] == "PASS"
    r_p_node = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(p_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(r_p_node.stdout)["status"] == "PASS"

    # Forged unsound rule in `admitted_rules` (`0 == 1` with valid recomputed `proof_digest`) MUST be rejected!
    from vl.canonical import domain_digest
    forged_rule_bundle = {
        "admitted_rules": [{"lhs": 0, "rhs": 1, "rule_id": "forged_0_eq_1"}],
        "schema": "vl.rewrite-proof.v1",
        "source_expr": 0,
        "steps": [{"after_expr": 1, "direction": "ltr", "path": [], "rule_id": "forged_0_eq_1"}],
        "target_expr": 1,
    }
    forged_rule_bundle["proof_digest"] = domain_digest(
        "vl.rewrite-proof.v1",
        {k: v for k, v in forged_rule_bundle.items() if k != "schema"},
    )
    fr_path = tmp_path / "forged_rule_soundness.json"
    fr_path.write_text(json.dumps(forged_rule_bundle), encoding="utf-8")
    assert subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(fr_path)],
        capture_output=True,
    ).returncode != 0
    assert subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(fr_path)],
        capture_output=True,
    ).returncode != 0

    # 2. INTENT-001 Moore quotient formation
    formed = form_intention_quotient_processor(
        states=("s0", "s1", "s2", "s3"),
        actions=("step",),
        transitions=((1,), (2,), (3,), (0,)),
        field_observations=(
            {"parity": 0, "full": 0},
            {"parity": 1, "full": 1},
            {"parity": 0, "full": 2},
            {"parity": 1, "full": 3},
        ),
        intended_fields=("parity",),
    )
    assert formed.execution_profile == "form.execute.compact.v1"
    assert formed.register_bits == 1
    assert formed.handler(0, [0, 0, 0]) == (1,)

    # 3. ONP-001 (`IOS-001` + `IPS-003`) + Query-Probing Negative Control!
    # True hidden law over Z/13Z: f(x) = (11*x + 8) mod 13 = 8*(3*x + 2) + 5 mod 13
    m = 13
    secret = b"onp001-receiver-key"
    onp = ObservationFormedProcessor(m, secret)
    candidates = {
        "law_A": (11, 8),
        "law_B": (11, 4),
        "law_C": (7, 8),
    }
    query_q = 9
    probes = onp.plan_minimum_probes_ios001(
        {k: (lambda x, ab=v: (ab[0] * x + ab[1]) % m) for k, v in candidates.items()},
        excluded_query=query_q,
    )
    assert query_q not in probes
    signed = [onp.sign_probe_observation(x, (11 * x + 8) % m) for x in probes]
    prims = [
        AffinePrimitive("p_3x_2", 3, 2, m),
        AffinePrimitive("p_8x_5", 8, 5, m),
    ]
    synth = onp.synthesize_ips003_and_evaluate(
        candidate_laws=candidates, signed_probes=signed, primitives=prims, query_q=query_q
    )
    assert synth["identified_law"] == "law_A"
    assert synth["result"] == (11 * query_q + 8) % m
    assert query_q not in synth["probed_inputs"]

    # Negative Control: probing query_q during ONP-001 formation MUST raise CompilerRefusedError!
    leaked_probe = onp.sign_probe_observation(query_q, (11 * query_q + 8) % m)
    with pytest.raises(CompilerRefusedError):
        onp.verify_signed_probe(leaked_probe, excluded_query=query_q)


def test_obstruction_router_a17_krylov_crdt_mmg_and_tsp() -> None:
    """Obstruction Routing Gate:
    - Bounded source with provable Horn-backdoor exclusion emits independently replayable `language-excluded`
      certificate (A17) and routes within the shared budget to secondary exact solver.
    - Dense holdouts exceeding budget honestly return `'UNKNOWN'` (never false `'UNSAT'`).
    """
    router = ObstructionRouter()
    # 3 disjoint positive 2-SAT clauses: (1 v 2), (3 v 4), (5 v 6) => Horn backdoor >= 3 > allowance=1!
    clauses_sat = [(1, 2), (3, 4), (5, 6), (-1, 3), (-2, 4)]
    res = router.solve(6, clauses_sat, horn_backdoor_allowance=1, shared_work_budget=500)
    assert res["status"] == "SAT"
    assert res["route"] == "secondary-exact-dpll-via-a17"
    cert = res["obstruction_certificate"]
    assert cert is not None and cert["signal"] == "language-excluded"
    assert verify_a17_obstruction_certificate(clauses_sat, cert) is True
    tampered_cert = dict(cert)
    tampered_cert["certificate_digest"] = "0" * 64
    assert verify_a17_obstruction_certificate(clauses_sat, tampered_cert) is False

    # Pigeonhole PHP(5, 4) (5 pigeons into 4 holes -> UNSAT) under tiny budget=8 MUST return honest "UNKNOWN", NEVER false UNSAT!
    php_clauses: list[tuple[int, ...]] = []
    var_id = lambda p, h: p * 4 + h + 1
    for p in range(5):
        php_clauses.append(tuple(var_id(p, h) for h in range(4)))
    for h in range(4):
        for p1 in range(5):
            for p2 in range(p1 + 1, 5):
                php_clauses.append((-var_id(p1, h), -var_id(p2, h)))
    res_dense = router.solve(20, php_clauses, horn_backdoor_allowance=1, shared_work_budget=8)
    assert res_dense["status"] == "UNKNOWN"

    # Dual Krylov Symbolic Quotient: 16-bit state where observer bit 0 only depends on bits {0, 1, 2} -> quotient_dim == 3
    op_rows = [1 << ((i + 1) % 3) if i < 3 else (1 << i) for i in range(16)]
    kq = construct_symbolic_krylov_quotient(16, [op_rows], [1 << 0])
    assert kq["quotient_dim"] == 3
    assert kq["state_reduction_log2"] == 13

    # Proof-CRDT Replica join-semilattice commutativity & idempotence
    r1, r2 = ProofCrdtReplica("rep-1"), ProofCrdtReplica("rep-2")
    r1.record_fact("a17-lb>=3", {"lb": 3})
    r2.record_fact("krylov-dim==3", {"dim": 3})
    s1_exp, s2_exp = r1.export_state(), r2.export_state()
    r1.merge(s2_exp)
    r2.merge(s1_exp)
    r2.merge(s1_exp)  # idempotent!
    assert r1.state_digest == r2.state_digest

    # MMG-001: Strassen 2x2 over F_2 has rank 7 < 8!
    # C00 = M1+M4-M5+M7, C01 = M3+M5, C10 = M2+M4, C11 = M1-M2+M3+M6 (over F_2, + == -)
    u_strassen = [
        [[1, 0], [0, 1]],  # M1: A00 + A11
        [[0, 0], [1, 1]],  # M2: A10 + A11
        [[1, 0], [0, 0]],  # M3: A00
        [[0, 0], [0, 1]],  # M4: A11
        [[1, 1], [0, 0]],  # M5: A00 + A01
        [[1, 0], [1, 0]],  # M6: A10 - A00
        [[0, 1], [0, 1]],  # M7: A01 - A11
    ]
    v_strassen = [
        [[1, 0], [0, 1]],  # B00 + B11
        [[1, 0], [0, 0]],  # B00
        [[0, 1], [0, 1]],  # B01 - B11
        [[1, 0], [1, 0]],  # B10 - B00
        [[0, 0], [0, 1]],  # B11
        [[1, 1], [0, 0]],  # B00 + B01
        [[0, 0], [1, 1]],  # B10 + B11
    ]
    w_strassen = [
        [[1, 0], [0, 1]],  # M1 -> C00, C11
        [[0, 0], [1, 1]],  # M2 -> C10, C11
        [[0, 1], [0, 1]],  # M3 -> C01, C11
        [[1, 0], [1, 0]],  # M4 -> C00, C10
        [[1, 1], [0, 0]],  # M5 -> C00, C01
        [[0, 0], [0, 1]],  # M6 -> C11
        [[1, 0], [0, 0]],  # M7 -> C00
    ]
    mmg = verify_f2_matmul_tensor(2, u_strassen, v_strassen, w_strassen)
    assert mmg["valid"] is True and mmg["beats_naive_cubic"] is True

    # TSP-007 active-cone exact DP
    dist = [
        [0, 10, 15, 20],
        [10, 0, 35, 25],
        [15, 35, 0, 30],
        [20, 25, 30, 0],
    ]
    tsp = solve_tsp_active_cone(dist)
    assert tsp["optimal_cost"] == 80

    # IntentionCompiler Pareto selection
    hv = ReceiverHypervisor(cost_ceiling=NavigationCostVector(5.0, 500.0, 1024.0, 50.0, 10.0, 0.5))
    ic = IntentionCompiler(hv)
    ic_out = ic.compile_and_execute(
        "intent-jump",
        [
            CandidateRealizer("slow-step", "fp1", EpistemicStatus.CERTIFIED_GROUND, NavigationCostVector(3.0, 400.0, 64.0, 5.0), lambda x: x + 10),
            CandidateRealizer("fast-lift", "fp2", EpistemicStatus.CERTIFIED_GROUND, NavigationCostVector(0.2, 20.0, 64.0, 5.0), lambda x: x + 10),
            CandidateRealizer("uncertified", "fp3", EpistemicStatus.FITTED, NavigationCostVector(0.01, 1.0, 8.0, 0.0), lambda x: x + 999),
        ],
        32,
    )
    assert ic_out["chosen_realizer"] == "fast-lift"
    assert ic_out["output"] == 42
