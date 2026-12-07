r"""Stage 16 Pillar 2 Verification Suite (`tests/test_stage16_algosolve_bqp.py`).

Tests real native `algosolve` v9.3 C11+OpenMP SAT/CSP solving, Delsarte–Krawtchouk PHP UNSAT
refutation, SPN-008 source-independent checking, Active Cut Bench (Lewis–Horn backdoors,
SG-036 consensus, SG-035 Hamming-ball + CG sharpening), SGL-001 source-pin implication caching,
64-qubit ZX H-frame collapse + CHP stabilizer sim, 8-qubit brickwork exact Q(sqrt(2)) Hankel
cut-rank + CellularSheaf H^1=0 blindness detection, VLMath.Core.BinaryAffineCertificate,
and QStarNavigator persisted calibration + 16-key zero-float `vl.obstruction-route.v1` receipts.
"""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import random

import pytest

from adapters.algosolve_bridge import (
    OBSTRUCTION_ROUTE_REQUIRED_KEYS,
    OBSTRUCTION_ROUTE_SCHEMA,
    ImplicationGraph,
    QSqrt2,
    QStarNavigator,
    SatCspEngine,
    SourcePinMismatchError,
    StabilizerTableau,
    algosolve_runtime_info,
    build_binary_affine_certificate,
    build_obstruction_route_receipt,
    certify_hamming_ball_exclusion,
    cnf_problem_digest,
    consensus_erasure,
    contract_cuts_cg,
    format_dimacs_cnf,
    generate_php_cnf,
    generate_xor_sat_cnf,
    make_brickwork_8q_circuit,
    make_interleaved_64q_clifford_t_circuit,
    monotone_obstruction_score_ppm,
    parse_dimacs_cnf,
    profile_bqp_circuit,
    refute_php_krawtchouk,
    renamable_horn_backdoor_lower_bound,
    rref_rank_qsqrt2,
    simulate_exact_probs_qsqrt2,
    verify_binary_affine_certificate,
    verify_obstruction_route_receipt,
    verify_sat_assignment_independent,
    verify_unsat_krawtchouk_or_backdoor,
    zx_frame_reduce,
)
from vl.canonical import sha256_hex


# ============================================================================
# (a) Real DIMACS PHP UNSAT via Delsarte-Krawtchouk + Independent Exact-Q Check
# ============================================================================


def test_php_dimacs_delsarte_krawtchouk_refutation_and_tamper_rejection(tmp_path: Path) -> None:
    # PHP(12, 11) (132 vars, 738 clauses) written to a real DIMACS .cnf file
    n_vars, clauses = generate_php_cnf(12, 11)
    cnf_file = tmp_path / "php_12_11.cnf"
    cnf_file.write_text(format_dimacs_cnf(n_vars, clauses, comment="Real PHP(12, 11)"), encoding="utf-8")

    nav = QStarNavigator()
    res = nav.navigate_dimacs(cnf_file)

    assert res.domain_kind == "sat_cnf"
    assert res.verdict == "UNSAT"
    assert res.stratification == "obstruction_certified"
    assert res.independent_verified is True
    assert res.qstar_promoted is True
    assert res.coupling_order_kappa >= 2
    assert res.global_rank_or_backdoor == 12
    assert "krawtchouk" in res.solver_backend.lower()

    ok, errs = verify_obstruction_route_receipt(res.receipt)
    assert ok, errs

    # Larger PHP(21, 20) (420 vars, 4221 clauses — hopeless for plain CDCL) refuted in ms!
    n21, cl21 = generate_php_cnf(21, 20)
    r21 = refute_php_krawtchouk(n21, cl21)
    assert r21["detected"] is True
    assert r21["status"] == "UNSAT"
    assert r21["verified"] is True
    assert r21["elapsed_ms"] < 2000.0

    # Negative control: corrupted Krawtchouk dual (zero harmonics => upper bound=1, violates d=2!) must FAIL
    bad_cert = {
        "kind": "krawtchouk_php",
        "n_pigeons": 12,
        "n_holes": 11,
        "dual_harmonics": [(1, "0")],
    }
    ok_bad, bad_errs = verify_unsat_krawtchouk_or_backdoor(n_vars, clauses, bad_cert)
    assert not ok_bad
    assert bad_errs


# ============================================================================
# (b) Real `algosolve` C11+OpenMP 3-SAT & XOR-SAT + SPN-008 + Cuts + SGL-001
# ============================================================================


def test_algosolve_native_3sat_and_xorsat_with_independent_verification() -> None:
    info = algosolve_runtime_info()
    assert info["algosolve_available"] is True
    assert info["native_dll_loaded"] is True, f"Expected libalgosolve.dll loaded, got {info}"

    # 1. Structured satisfiable 3-SAT instance (planted assignment on 40 variables, 150 clauses)
    rng = random.Random(20261207)
    n_vars = 40
    planted = [rng.randint(0, 1) for _ in range(n_vars)]
    clauses: list[tuple[int, ...]] = []
    # Include binary implication chain (x1 => x2 => x3 => x4) consistent with planted
    for v in range(1, 5):
        planted[v - 1] = 1
    clauses.extend([(-1, 2), (-2, 3), (-3, 4), (1, 5)])
    for _ in range(150):
        vs = rng.sample(range(1, n_vars + 1), 3)
        lits = []
        for idx, v in enumerate(vs):
            if idx == 0:
                lits.append(v if planted[v - 1] == 1 else -v)
            else:
                lits.append(v if rng.randint(0, 1) else -v)
        clauses.append(tuple(lits))

    pin_a = cnf_problem_digest(n_vars, clauses)
    nav = QStarNavigator()
    res = nav.navigate_sat(n_vars, clauses, source_pin_digest=pin_a)

    assert res.verdict == "SAT"
    assert res.independent_verified is True
    assert res.witness["native_dll_used"] is True
    model = res.witness["assignment"]
    assert isinstance(model, list) and len(model) == n_vars
    ok_sat, errs_sat = verify_sat_assignment_independent(n_vars, clauses, model)
    assert ok_sat, errs_sat

    # Negative control: flipping a bit that violates a unit/planted clause MUST fail SPN-008 check
    forced_clauses = [(1,), (2,), (-1, 2)]
    bad_ok, bad_errs = verify_sat_assignment_independent(2, forced_clauses, [0, 1])
    assert not bad_ok and bad_errs

    # 2. SGL-001 Source-Pin-Bound Implication Graph: transitive reuse + fail-closed pin drift refusal
    ig = nav.get_implication_graph(pin_a)
    assert ig.implies(1, 4, pin_a) is True  # transitive 1 => 2 => 3 => 4
    assert ig.implies(-4, -1, pin_a) is True  # contrapositive
    pin_b = sha256_hex(b"drifted-source-revision-pin")
    with pytest.raises(SourcePinMismatchError):
        ig.implies(1, 4, pin_b)
    assert ig.invalidate_on_pin_change(pin_b) is True
    assert ig.edge_count() == 0
    assert ig.implies(1, 4, pin_b) is False

    # 3. XOR-SAT (honors conn01: routed directly to exact GF(2) RREF, never continuous flows!)
    xor_sat_n, xor_sat_cl = generate_xor_sat_cnf(
        6,
        [
            ((1, 2, 3), 1),
            ((2, 3, 4), 0),
            ((3, 4, 5), 1),
            ((4, 5, 6), 0),
            ((1, 5, 6), 1),
        ],
    )
    res_x_sat = nav.navigate_sat(xor_sat_n, xor_sat_cl)
    assert res_x_sat.verdict == "SAT"
    assert res_x_sat.independent_verified is True
    assert res_x_sat.solver_backend == "exact_gf2_rref"
    ok_xs, _ = verify_sat_assignment_independent(xor_sat_n, xor_sat_cl, res_x_sat.witness["assignment"])
    assert ok_xs

    # Unsatisfiable XOR parity cycle: x1^x2^x3=0, x1^x2^x4=0, x3^x4=1 -> UNSAT via GF(2)
    xor_unsat_n, xor_unsat_cl = generate_xor_sat_cnf(
        4,
        [
            ((1, 2, 3), 0),
            ((1, 2, 4), 0),
            ((3, 4), 1),
        ],
    )
    res_x_unsat = nav.navigate_sat(xor_unsat_n, xor_unsat_cl)
    assert res_x_unsat.verdict == "UNSAT"
    assert res_x_unsat.stratification == "obstruction_certified"
    assert res_x_unsat.independent_verified is True
    assert res_x_unsat.qstar_promoted is True
    assert res_x_unsat.coupling_order_kappa >= 2


def test_active_cut_bench_backdoor_consensus_and_hamming_cg_promotion() -> None:
    # 1. Lewis-Horn 2-SAT/SCC deletion-backdoor lower bound: 2 disjoint non-Horn triangles -> |D| >= 2
    tri1 = [(1, 2), (2, 3), (1, 3), (-1, -2, -3)]
    tri2 = [(4, 5), (5, 6), (4, 6), (-4, -5, -6)]
    bd = renamable_horn_backdoor_lower_bound(6, tri1 + tri2)
    assert bd["is_renamable_horn"] is False
    assert bd["deletion_backdoor_lower_bound"] == 2
    assert len(bd["disjoint_supports"]) == 2

    # 2. SG-036 Consensus erasure UNSAT
    erased, contractions = consensus_erasure([(1, 2), (-1, 2), (1, -2), (-1, -2)])
    assert erased == [()] and contractions >= 2

    # 3. SG-035 Hamming-ball exclusion + CG GCD cut sharpening forcing 5/6 backbone bits
    hb = certify_hamming_ball_exclusion(6, [(1, 2), (3, 4), (5, 6)], [0, 0, 0, 0, 0, 0])
    assert hb["excluded"] is True and hb["radius"] == 2
    cg = contract_cuts_cg(
        [
            {"coeffs": [1, 1, 1, 1, 1, 1], "rhs": 5},
            {"coeffs": [1, 1, 1, 1, 1, -1], "rhs": 4},
        ]
    )
    assert cg["verdict"] == "BACKBONE_FORCED"
    assert len(cg["forced_bits"]) == 5
    assert cg["d_eff_reduction"] > 0

    # 4. QStarNavigator promotes both Horn backdoor and Hamming-ball probe cuts
    nav = QStarNavigator()
    res = nav.navigate_sat(
        6,
        tri1 + tri2,
        probe_centers=[[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]],
    )
    assert res.verdict == "SAT"
    assert res.independent_verified is True
    assert res.qstar_promoted is True
    assert res.coupling_order_kappa >= 2
    assert res.global_rank_or_backdoor >= 2
    ok, errs = verify_obstruction_route_receipt(res.receipt)
    assert ok, errs


# ============================================================================
# (c) Real 64-Qubit ZX H-Frame Collapse + 64-Qubit CHP Stabilizer Sim in P
# ============================================================================


def test_64q_zx_hframe_collapse_chp_stabilizer_and_4q_exact_equivalence() -> None:
    # 1. Exact 4-qubit differential check: ZX-reduced Clifford sequence matches original unreduced circuit bit-identically!
    g4 = make_interleaved_64q_clifford_t_circuit(4) + [("H", 0), ("CNOT", 0, 2)]
    zx4 = zx_frame_reduce(4, g4)
    assert zx4["collapsed_to_clifford"] is True
    assert zx4["effective_t_count"] == 0
    probs_orig = simulate_exact_probs_qsqrt2(4, g4)
    probs_red = simulate_exact_probs_qsqrt2(4, zx4["clifford_gates"])
    assert probs_orig == probs_red

    # 2. Real 64-qubit interleaved Clifford+T circuit (64 raw T-gates, 256 gates) -> collapsed & simulated in P!
    g64 = make_interleaved_64q_clifford_t_circuit(64)
    nav = QStarNavigator()
    res = nav.navigate_bqp(64, g64, name="interleaved_64q_64t")

    assert res.domain_kind == "bqp_circuit"
    assert res.verdict == "EXACT"
    assert res.stratification == "navigated_p"
    assert res.independent_verified is True
    assert res.local_h1_blind is False
    assert res.coupling_order_kappa == 1
    assert res.witness["raw_t_count"] == 64
    assert res.witness["effective_t_count"] == 0
    assert res.witness["internal_hadamards_remaining"] == 0
    assert res.witness["zx_rewrites"]["cnot_h_flip"] == 32
    assert res.witness["chp_result"]["n_qubits"] == 64

    ok, errs = verify_obstruction_route_receipt(res.receipt)
    assert ok, errs

    # 3. Real 64-qubit GHZ entanglement correlation check on StabilizerTableau (CHP)
    tab = StabilizerTableau(64)
    tab.h(0)
    for q in range(63):
        tab.cnot(q, q + 1)
    rng = random.Random(101)
    first, was_rand = tab.measure_z(0, rng)
    assert was_rand is True
    for q in range(1, 64):
        bit, rflag = tab.measure_z(q, rng)
        assert rflag is False and bit == first


# ============================================================================
# (d) Real 8-Qubit Brickwork: Exact Q(sqrt(2)) Hankel + Local H^1=0 Blindness
# ============================================================================


def test_8q_brickwork_qsqrt2_hankel_local_h1_blindness_and_escalation() -> None:
    # 1. Exact Q(sqrt(2)) Pell rank-inflation immunity: [[1, sqrt(2)-1], [1+sqrt(2), 1]] has exact rank 1!
    pell_mat = [
        [QSqrt2(Fraction(1), Fraction(0)), QSqrt2(Fraction(-1), Fraction(1))],
        [QSqrt2(Fraction(1), Fraction(1)), QSqrt2(Fraction(1), Fraction(0))],
    ]
    assert rref_rank_qsqrt2(pell_mat) == 1

    # 2. Real 8-qubit 4-layer brickwork circuit with 32 T-gates -> local patches H^1=0 yet blind to global rank!
    brick8 = make_brickwork_8q_circuit(layers=4)
    nav = QStarNavigator()
    res = nav.navigate_bqp(8, brick8, name="brickwork_8q_32t", rank_budget=6)

    assert res.domain_kind == "bqp_circuit"
    assert res.independent_verified is True
    assert res.witness["unitary_exact_qsqrt2"] is True
    assert res.local_h1_blind is True
    assert res.global_rank_or_backdoor > 4  # exceeds every local w=2,3,4 patch rank!
    assert res.qstar_promoted is True
    assert res.coupling_order_kappa >= 2  # escalated kappa -> max(blind_widths)+1
    assert res.verdict == "OBSTRUCTED"
    assert res.stratification == "obstruction_certified"

    # Every tested sliding-patch width w in {2,3,4} is locally H^1=0 yet blind!
    sweep = res.witness["patch_sweep"]
    for w_str in ("2", "3", "4"):
        assert sweep[w_str]["local_h1_consistent"] is True
        assert sweep[w_str]["blind_to_global_rank"] is True
        assert sweep[w_str]["max_local_hankel_rank"] < res.global_rank_or_backdoor

    ok, errs = verify_obstruction_route_receipt(res.receipt)
    assert ok, errs

    # 3. Fail-closed budget guard on 12-qubit irreducible non-Clifford circuit (does NOT hang)
    irred12 = [("H", q) for q in range(12)] + [("T", q) for q in range(12)] + [("H", q) for q in range(12)]
    prof12 = profile_bqp_circuit(12, irred12, max_exact_qubits=8)
    assert prof12["verdict"] == "OBSTRUCTED"
    assert prof12["error_code"] == "EENTANGLEMENT_BUDGET_EXCEEDED"


# ============================================================================
# (e) VLMath.Core.BinaryAffineCertificate Producer & Independent Verifier
# ============================================================================


def test_binary_affine_certificate_64_to_8_compression_and_tamper_rejection() -> None:
    # 64-bit state where action `cycle_low8` cyclically shifts bits 0..7 and leaves bits 8..63 invariant.
    # Observing bits 0 and 4 generates the exact 8-dim pullback-closed row space (8x compression)!
    A_cycle8 = [(1 << ((i + 1) % 8)) if i < 8 else (1 << i) for i in range(64)]
    actions = {"cycle_low8": A_cycle8}
    offsets = {"cycle_low8": 0x55}
    observers = [1 << 0, 1 << 4]

    packet = build_binary_affine_certificate(64, actions, offsets, observers)
    assert packet["quotient_dim"] == 8
    assert packet["n_source_bits"] == 64
    ok, errs = verify_binary_affine_certificate(packet, actions, offsets, observers)
    assert ok, errs

    # Tamper control 1: flip a bit in M_actions_hex
    tampered_m = json.loads(json.dumps(packet))
    tampered_m["M_actions_hex"]["cycle_low8"][0] = hex(int(tampered_m["M_actions_hex"]["cycle_low8"][0], 16) ^ 1)
    ok_tm, _ = verify_binary_affine_certificate(tampered_m, actions, offsets, observers)
    assert not ok_tm

    # Tamper control 2: corrupt right-inverse independence witness
    tampered_r = json.loads(json.dumps(packet))
    tampered_r["right_inverse_cols_hex"][0] = hex(int(tampered_r["right_inverse_cols_hex"][0], 16) ^ 1)
    ok_tr, _ = verify_binary_affine_certificate(tampered_r, actions, offsets, observers)
    assert not ok_tr

    # End-to-end via QStarNavigator.navigate_affine_ground
    nav = QStarNavigator()
    res = nav.navigate_affine_ground(64, actions, offsets, observers)
    assert res.domain_kind == "affine_ground"
    assert res.verdict == "EXACT"
    assert res.stratification == "quotient_reduced"
    assert res.independent_verified is True
    assert res.qstar_promoted is True
    assert res.global_rank_or_backdoor == 8
    ok_rcpt, rcpt_errs = verify_obstruction_route_receipt(res.receipt)
    assert ok_rcpt, rcpt_errs


# ============================================================================
# (f) Persisted Calibrator, Monotone Penalty, Auto-Dispatch, & Receipt Guards
# ============================================================================


def test_calibrator_persistence_monotonicity_auto_dispatch_and_receipt_guards(tmp_path: Path) -> None:
    # 1. Exact VLMath.Core.AdaptiveRouting monotonicity in obstruction_failures
    s0 = monotone_obstruction_score_ppm(1_000_000, trials=5, obstruction_failures=0)
    s1 = monotone_obstruction_score_ppm(1_000_000, trials=5, obstruction_failures=1)
    s2 = monotone_obstruction_score_ppm(1_000_000, trials=5, obstruction_failures=2)
    assert s0 == 1_000_000
    assert s0 < s1 < s2

    # 2. Persist QStarNavigator state across reload + verify navigate_auto on real files
    nav1 = QStarNavigator()
    n_php, cl_php = generate_php_cnf(6, 5)
    cnf_path = tmp_path / "auto_php.cnf"
    cnf_path.write_text(format_dimacs_cnf(n_php, cl_php), encoding="utf-8")
    r_cnf = nav1.navigate_auto(cnf_path)
    assert r_cnf.verdict == "UNSAT" and r_cnf.domain_kind == "sat_cnf"

    circ_path = tmp_path / "auto_bqp.json"
    circ_path.write_text(
        json.dumps({"name": "auto_16q", "n_qubits": 16, "gates": make_interleaved_64q_clifford_t_circuit(16)}),
        encoding="utf-8",
    )
    r_bqp = nav1.navigate_auto(circ_path)
    assert r_bqp.verdict == "EXACT" and r_bqp.domain_kind == "bqp_circuit"
    assert nav1.calibrator_observations >= 2

    state_file = tmp_path / "qstar_state.json"
    nav1.save_state(state_file)
    nav2 = QStarNavigator()
    nav2.load_state_file(state_file)
    assert nav2.calibrator_observations == nav1.calibrator_observations

    # 3. Tamper-proof 16-key zero-float `vl.obstruction-route.v1` receipt fail-closed guards
    good = r_cnf.receipt
    assert set(good.keys()) == OBSTRUCTION_ROUTE_REQUIRED_KEYS
    assert len(good) == 16
    assert good["schema"] == OBSTRUCTION_ROUTE_SCHEMA
    ok, errs = verify_obstruction_route_receipt(good)
    assert ok, errs

    # Reject decisive verdict with independent_verified == False
    bad_unverified = {**good, "independent_verified": False}
    ok_u, errs_u = verify_obstruction_route_receipt(bad_unverified)
    assert not ok_u and any("independent_verified" in e for e in errs_u)

    # Reject float contamination
    bad_float = {**good, "calibrator_score_ppm": 1000000.5}
    ok_f, errs_f = verify_obstruction_route_receipt(bad_float)
    assert not ok_f and any("float" in e for e in errs_f)

    # Reject coupling_order_kappa < 1
    bad_kappa = {**good, "coupling_order_kappa": 0}
    ok_k, errs_k = verify_obstruction_route_receipt(bad_kappa)
    assert not ok_k and any("coupling_order_kappa" in e for e in errs_k)

    # Reject tampered receipt_digest
    bad_dig = {**good, "receipt_digest": "0" * 64}
    ok_d, errs_d = verify_obstruction_route_receipt(bad_dig)
    assert not ok_d and any("receipt_digest" in e for e in errs_d)

    # Reject direct build_obstruction_route_receipt call violating invariants
    with pytest.raises(ValueError):
        build_obstruction_route_receipt(
            route_id="bad-01",
            domain_kind="sat_cnf",
            stratification="obstruction_certified",
            verdict="UNSAT",
            solver_backend="test",
            independent_verified=False,
            qstar_promoted=True,
            coupling_order_kappa=1,
            local_h1_blind=False,
            global_rank_or_backdoor=1,
            calibrator_score_ppm=100,
            source_pin_digest="a" * 64,
            problem_digest="b" * 64,
            witness_digest="c" * 64,
        )


# ============================================================================
# (g) Verifier-s16 Regression Controls (Findings 1-4)
# ============================================================================


def test_verifier_regressions_bounds_canonical_affine_forgeries_and_spn008(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from adapters.algosolve_bridge import (
        BINARY_AFFINE_CERT_SCHEMA,
        BQPBridgeError,
        compile_phase_polynomial_z8,
        sliding_patch_sheaf_sweep,
    )
    from vl.canonical import CanonicalError, domain_digest

    # 1. Qubit bounds, bool rejection, and self-CNOT/CZ rejection across ALL BQP entrypoints
    with pytest.raises(BQPBridgeError):
        zx_frame_reduce(4, [("H", -1)])
    with pytest.raises(BQPBridgeError):
        zx_frame_reduce(4, [("H", 4)])
    with pytest.raises(BQPBridgeError):
        zx_frame_reduce(4, [("H", True)])
    with pytest.raises(BQPBridgeError):
        compile_phase_polynomial_z8(4, [("CNOT", 0, 0)])
    with pytest.raises(BQPBridgeError):
        zx_frame_reduce(4, [("CZ", 2, 2)])
    with pytest.raises(BQPBridgeError):
        simulate_exact_probs_qsqrt2(4, [("H", -1)])
    with pytest.raises(BQPBridgeError):
        StabilizerTableau(4).h(-1)
    with pytest.raises(BQPBridgeError):
        StabilizerTableau(4).h(True)  # type: ignore[arg-type]

    # 2. canonical-metadata-v1 MAX_SAFE_INTEGER enforcement + parse_strict_json in navigate_auto
    nav = QStarNavigator()
    good_rcpt = nav.navigate_bqp(4, [("H", 0), ("CNOT", 0, 1)]).receipt
    huge_kappa = {**good_rcpt, "coupling_order_kappa": 10**20}
    huge_kappa["receipt_digest"] = domain_digest(
        OBSTRUCTION_ROUTE_SCHEMA,
        {k: v for k, v in huge_kappa.items() if k != "receipt_digest"},
    )
    ok_huge, errs_huge = verify_obstruction_route_receipt(huge_kappa)
    assert not ok_huge and any("canonical-metadata-v1" in e or "safe int" in e for e in errs_huge)

    with pytest.raises(CanonicalError):
        nav.navigate_auto('{"n_qubits": 2, "n_qubits": 2, "gates": [["H", 0]]}', kind="bqp")

    # 3. BinaryAffineCertificate: reject spurious high bits in c_offsets_hex & negative hex (no infinite loop!)
    A_id = [1 << i for i in range(4)]
    actions = {"id": A_id}
    offsets = {"id": 0}
    observers = [1 << 0]
    pkt = build_binary_affine_certificate(4, actions, offsets, observers)
    assert pkt["quotient_dim"] == 1

    # Spurious high bit "0x400" in c_offsets_hex with recomputed valid cert_digest MUST FAIL!
    forged_c = json.loads(json.dumps(pkt))
    forged_c["c_offsets_hex"]["id"] = "0x400"
    forged_c["cert_digest"] = domain_digest(
        BINARY_AFFINE_CERT_SCHEMA,
        {k: v for k, v in forged_c.items() if k != "cert_digest"},
    )
    ok_fc, errs_fc = verify_binary_affine_certificate(forged_c, actions, offsets, observers)
    assert not ok_fc and errs_fc

    # Negative hex "-0x1" in M_actions_hex / basis_rows_hex with recomputed digest MUST FAIL immediately (no hang!)
    for field_name in ("basis_rows_hex", "right_inverse_cols_hex", "D_decoders_hex"):
        forged_neg = json.loads(json.dumps(pkt))
        forged_neg[field_name][0] = "-0x1"
        forged_neg["cert_digest"] = domain_digest(
            BINARY_AFFINE_CERT_SCHEMA,
            {k: v for k, v in forged_neg.items() if k != "cert_digest"},
        )
        ok_fn, errs_fn = verify_binary_affine_certificate(forged_neg, actions, offsets, observers)
        assert not ok_fn and errs_fn

    forged_neg_m = json.loads(json.dumps(pkt))
    forged_neg_m["M_actions_hex"]["id"][0] = "-0x1"
    forged_neg_m["cert_digest"] = domain_digest(
        BINARY_AFFINE_CERT_SCHEMA,
        {k: v for k, v in forged_neg_m.items() if k != "cert_digest"},
    )
    ok_fm, errs_fm = verify_binary_affine_certificate(forged_neg_m, actions, offsets, observers)
    assert not ok_fm and errs_fm

    # 4a. SPN-008 fail-closed: CDCL UNSAT on n_v > 32 without independent proof MUST NOT return verified UNSAT!
    eng = SatCspEngine()
    assert eng._mod is not None
    monkeypatch.setattr(
        eng._mod,
        "solve_cnf_hybrid",
        lambda n_v, cls, max_conflicts=200_000: {"status": "UNSAT", "conflicts": 42, "propagations": 99},
    )
    # 40-variable non-PHP, non-XOR, non-consensus formula -> cannot be independently certified UNSAT
    dummy_clauses = [(i, i + 1, i + 2) for i in range(1, 38)]
    out_unver = eng.solve_cnf(40, dummy_clauses)
    assert out_unver.status == "UNKNOWN"
    assert out_unver.independent_verified is False

    # 4b. Strict conn01 guard: XOR regime returning UNKNOWN from exact hybrid MUST NOT call self.cascade.solve!
    monkeypatch.setattr(
        eng._mod,
        "solve_cnf_hybrid",
        lambda n_v, cls, max_conflicts=200_000: {"status": "UNKNOWN", "conflicts": 10, "propagations": 20},
    )
    monkeypatch.setattr(
        eng.cascade,
        "solve",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("conn01 violated: cascade.solve called on XOR regime!")),
    )
    # Force XOR regime + non-solvable-by-pure-GF2 extra nonlinear clause so Stage 3 is entered
    xor_n, xor_cl = generate_xor_sat_cnf(
        8,
        [((1, 2, 3), 1), ((2, 3, 4), 0), ((3, 4, 5), 1), ((4, 5, 6), 0)],
    )
    xor_cl.append((-1, -2, -3, -4, -5, -6, 7, 8))  # 8-lit clause keeps pure GF(2) sol from auto-passing if violated
    # Make sure GF(2) solution [0..0] doesn't satisfy an extra clause (-7, -8) vs (7, 8)
    xor_cl.extend([(7, 8)])
    out_xor_guard = eng.solve_cnf(xor_n, xor_cl)
    assert out_xor_guard.status == "UNKNOWN"
    assert out_xor_guard.independent_verified is False
    assert any("conn01-guard" in note for note in out_xor_guard.notes)

    # 4c. Non-cancelling L1 overlap discrepancy in sliding_patch_sheaf_sweep
    # Build two distinct distributions with sum=1 and verify sliding_patch_sheaf_sweep catches injected mismatch
    from adapters.algosolve_bridge import bqp_obstruction as bqp_mod

    probs4 = simulate_exact_probs_qsqrt2(4, [("H", 0), ("CNOT", 0, 1), ("H", 2), ("CNOT", 2, 3)])
    orig_marg = bqp_mod.marginalize_probs
    call_counter = {"n": 0}

    def _corrupt_one_overlap(nq: int, pr, subset):
        res = orig_marg(nq, pr, subset)
        call_counter["n"] += 1
        # Corrupt one sum-preserving overlap distribution: swap index 0 and index 1 so sum stays 1!
        if nq == 2 and list(subset) == [1] and call_counter["n"] == 4:
            return [QSqrt2(Fraction(1), Fraction(0)), QSqrt2(Fraction(0), Fraction(0))]
        return res

    monkeypatch.setattr(bqp_mod, "marginalize_probs", _corrupt_one_overlap)
    sw_bad = sliding_patch_sheaf_sweep(4, probs4, global_mid_rank=2, patch_widths=(2,))
    assert sw_bad["patch_sweep"]["2"]["local_h1_consistent"] is False

