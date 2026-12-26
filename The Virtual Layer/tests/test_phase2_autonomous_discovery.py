"""Comprehensive & adversarial test suite for Phase 2 (Leap 2): Autonomous Open Math Discovery.

Covers:
1. Linear-time LRAT 3-way verification (Rust `vl-core` + 0-import `vl_wasm.wasm` + pure Python)
   and adversarial LRAT hint tamper rejection across all 3 substrates.
2. Parallel Cube-and-Conquer + LRAT 3-way verification on Stage-0 `W(2;3,7)=46` AND fail-closed
   rejection of non-tautological cube partitions.
3. Multi-Regime Busy Beaver Decider Synthesizer (`BB(2,5)` & `BB(6)`):
   - All 4 regimes (`REGULAR_RLE_TRIE_CTL`, `REGULAR_SUFFIX_CTL`, `WEIGHTED_FSA_MODULAR_CTL`,
     `TRANSLATED_CYCLER_INDUCTIVE_MACRO`, `CRYPTID_2ADIC_LEAN4_REDUCTION`) + honest holdout `Bonus`.
   - Strict Weighted-FSA capability separation on `BB6_Parity_WeightedFSA`.
   - Adversarial CTL and Translated-Cycler certificate tamper rejection.
   - RLE macro-tape accelerator exact bit-for-bit match against raw `tm_step_cfg`.
4. Lean 4.36.0 witness bridge emitters for LRATTree, CTL, TranslatedCycler, and `D_mono` primal/dual
   certificates (zero `sorry`, zero `native_decide`, fail-closed pre-emission validation).
5. End-to-end `run_phase2_autonomous_discovery` receipt integrity & zero-float enforcement.
"""

from __future__ import annotations

import array
import sys
from pathlib import Path

import pytest

VL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = VL_ROOT.parent
for _p in (WORKSPACE_ROOT / "algosolve", VL_ROOT, VL_ROOT / "python"):
    sp = str(_p)
    if _p.exists():
        if sp in sys.path:
            sys.path.remove(sp)
        sys.path.insert(0, sp)

if "algosolve" in sys.modules and getattr(sys.modules["algosolve"], "__file__", None) is None:
    del sys.modules["algosolve"]

from algosolve.dmono_checkerboard import (
    extract_exact_dual_upper_certificate,
    get_certified_lower_certificate,
)
from vl.busy_beaver_2adic import (
    BB6_PARITY_WEIGHTED_FSA_STANDARD,
    BB6_TRANSCYCLER_STANDARD,
    BB25_BOUNCER_CTL_STANDARD,
    BB25_TRANSCYCLER_STANDARD,
    CTLCertificate,
    RLETapeAccelerator,
    TranslatedCyclerCertificate,
    TwoAdicHydraAccelerator,
    parse_general_tm,
    prove_translated_cycler_non_halting,
    run_phase2_multi_regime_bb_suite,
    synthesize_ctl_non_halting_proof,
    tm_run_cfg,
    verify_ctl_certificate,
    verify_translated_cycler_certificate,
)
from vl.lean_witness_bridge import (
    LeanWitnessBridgeError,
    emit_lean_ctl_non_halting_block,
    emit_lean_dmono_lower_block,
    emit_lean_dmono_upper_block,
    emit_lean_lrat_tree_unsat_block,
    emit_lean_translated_cycler_non_halting_block,
)
from vl.rup_proof import (
    RupProofError,
    cube_and_conquer_certify_3way,
    decode_lrat_stream,
    emit_and_certify_lrat_3way,
    encode_clauses_to_stream,
    solve_and_certify_cnf_3way,
    verify_lrat_python,
    verify_lrat_rust,
    verify_lrat_wasm,
)

from adapters.ecosystem_bridge.phase2_autonomous_discovery import (
    _contains_float,
    make_php_cnf,
    make_vdw_cnf,
    run_phase2_autonomous_discovery,
)


def test_lrat_3way_and_adversarial_hint_tamper_rejected_all_substrates() -> None:
    nv, clauses = make_php_cnf(4, 3)
    rup = solve_and_certify_cnf_3way(nv, clauses, return_trimmed_clauses=True)
    assert rup["status"] == "UNSAT"
    assert rup["rup_verified_3way"] is True

    lrat = emit_and_certify_lrat_3way(
        nv, clauses, encode_clauses_to_stream(nv, rup["trimmed_clauses"]), include_wasm=True
    )
    assert lrat["lrat_verified_3way"] is True
    assert lrat["wasm_imports"] == 0

    # Tamper first hint ID in LRAT stream -> MUST fail on Rust, 0-import WASM, AND Python!
    f_stream = encode_clauses_to_stream(nv, clauses)
    tampered = array.array("i", lrat["lrat_stream"])
    zeros = 0
    mutated = False
    for idx in range(1, len(tampered)):
        if tampered[idx] == 0:
            zeros += 1
        elif zeros == 1:
            tampered[idx] = 1 if tampered[idx] != 1 else 2
            mutated = True
            break
    assert mutated
    assert verify_lrat_rust(nv, f_stream, tampered)["valid"] is False
    assert verify_lrat_python(nv, clauses, tampered)["valid"] is False
    assert verify_lrat_wasm(nv, f_stream, tampered)["valid"] is False

    # Adversarial LRAT 3-way exact error-code parity (Rust == 0-import WASM == Python)
    f2 = [[1, 2], [-1, 2], [1, -2], [-1, -2]]
    fs2 = encode_clauses_to_stream(2, f2)
    adversarial_cases = [
        (2, f2, fs2, [], False, -4),  # empty proof
        (2, f2, fs2, [4, 0, 1, 0], False, -3),  # non-monotonic step ID
        (2, f2, fs2, [5, 0, 5, 0], False, -3),  # self-referential hint
        (2, f2, fs2, [5, 0, 6, 0], False, -3),  # future hint
        (2, f2, fs2, [10, 0, 7, 0], False, -3),  # gap hint (4 < 7 < 10)
        (2, f2, fs2, [-2147483648, 0, 1, 0], False, -3),  # i32::MIN step_id
        (2, f2, fs2, [5, -2147483648, 0, 1, 0], False, -3),  # i32::MIN literal
        (2, f2, fs2, [5, 0, -2147483648, 0], False, -3),  # i32::MIN hint
        (2, f2, fs2, [5, 3, 0, 1, 0], False, -3),  # out-of-range variable literal
        (2, f2, fs2, [5, 1], False, -3),  # truncated clause
        (2, f2, fs2, [5, 1, 0, 1], False, -3),  # truncated hints
        (2, f2, fs2, [5, 0, 0], False, -5),  # empty hint list
        (2, f2, fs2, [5, 1, -1, 0, 9999, 0, 6, 2, 0, 1, 2, 0, 7, 0, 6, 3, 4, 0], False, -3),  # bogus hint on tautology
        (0, [[]], encode_clauses_to_stream(0, [[]]), [2, 0, 1, 0], True, 1),  # valid n_vars=0 empty clause
    ]
    for a_nv, a_cl, a_fs, lvec, exp_valid, exp_rc in adversarial_cases:
        ls = array.array("i", lvec)
        r_ru = verify_lrat_rust(a_nv, a_fs, ls)
        r_wa = verify_lrat_wasm(a_nv, a_fs, ls)
        r_py = verify_lrat_python(a_nv, a_cl, ls)
        assert r_ru["valid"] is exp_valid and r_ru["rc"] == exp_rc
        assert r_wa["valid"] is exp_valid and r_wa["rc"] == exp_rc
        assert r_py["valid"] is exp_valid


def test_cube_and_conquer_rejects_non_tautological_partition() -> None:
    nv, clauses = make_vdw_cnf(18, 3, 4)
    # Complete 4-cube partition over vars (9, 10) succeeds
    full_cubes = [[-9, -10], [-9, 10], [9, -10], [9, 10]]
    ok_res = cube_and_conquer_certify_3way(nv, clauses, full_cubes, max_workers=2, include_wasm=True)
    assert ok_res["status"] == "UNSAT"
    assert ok_res["tautological_partition_certified"] is True
    assert ok_res["rup_verified_3way"] is True
    assert ok_res["lrat"]["lrat_verified_3way"] is True

    # Dropping one cube breaks tautology -> MUST fail closed by raising RupProofError!
    incomplete_cubes = [[-9, -10], [-9, 10], [9, -10]]
    with pytest.raises(RupProofError, match="NOT a tautological partition"):
        cube_and_conquer_certify_3way(
            nv, clauses, incomplete_cubes, max_workers=2, include_wasm=False
        )

    # Edge cases: empty cube covers `[[]]`, `[[], [1]]`, `[[1], []]`, and `n_vars=0` empty clause
    f2 = [[1, 2], [-1, 2], [1, -2], [-1, -2]]
    for edge_cubes in ([[]], [[], [1]], [[1], []]):
        edge_res = cube_and_conquer_certify_3way(2, f2, edge_cubes, max_workers=2, include_wasm=True)
        assert edge_res["status"] == "UNSAT"
        assert edge_res["rup_verified_3way"] is True
        assert edge_res["lrat"]["lrat_verified_3way"] is True
    n0_res = cube_and_conquer_certify_3way(0, [[]], [[]], max_workers=1, include_wasm=True)
    assert n0_res["status"] == "UNSAT" and n0_res["lrat"]["lrat_verified_3way"] is True
    with pytest.raises(RupProofError, match="Invalid literal"):
        cube_and_conquer_certify_3way(2, f2, [[99]], max_workers=1, include_wasm=False)


def test_multi_regime_bb_weighted_fsa_strict_separation_and_tamper_rejection() -> None:
    # Strict capability separation: BB6_Parity_WeightedFSA defeats Regular-only CTL!
    tm_par = parse_general_tm(BB6_PARITY_WEIGHTED_FSA_STANDARD, name="BB6_Parity_WeightedFSA")
    assert synthesize_ctl_non_halting_proof(tm_par, allow_weighted_fsa=False) is None
    wfsa_cert = synthesize_ctl_non_halting_proof(tm_par, allow_weighted_fsa=True)
    assert wfsa_cert is not None
    assert wfsa_cert.regime == "WEIGHTED_FSA_MODULAR_CTL"
    assert verify_ctl_certificate(tm_par, wfsa_cert) is True

    # Adversarial CTL tamper 1: drop one invariant triple
    tampered_inv = CTLCertificate(
        regime=wfsa_cert.regime,
        num_l=wfsa_cert.num_l,
        init_l=wfsa_cert.init_l,
        delta_l=wfsa_cert.delta_l,
        num_r=wfsa_cert.num_r,
        init_r=wfsa_cert.init_r,
        delta_r=wfsa_cert.delta_r,
        invariant_triples=wfsa_cert.invariant_triples[1:],
        entry_step=wfsa_cert.entry_step,
    )
    assert verify_ctl_certificate(tm_par, tampered_inv) is False

    # Adversarial CTL tamper 2: violate blank-invariance `deltaL[initL][0] == initL`
    bad_delta_l = list(wfsa_cert.delta_l)
    bad_row0 = list(bad_delta_l[wfsa_cert.init_l])
    bad_row0[0] = (wfsa_cert.init_l + 1) % wfsa_cert.num_l
    bad_delta_l[wfsa_cert.init_l] = tuple(bad_row0)
    tampered_blank = CTLCertificate(
        regime=wfsa_cert.regime,
        num_l=wfsa_cert.num_l,
        init_l=wfsa_cert.init_l,
        delta_l=tuple(bad_delta_l),
        num_r=wfsa_cert.num_r,
        init_r=wfsa_cert.init_r,
        delta_r=wfsa_cert.delta_r,
        invariant_triples=wfsa_cert.invariant_triples,
        entry_step=wfsa_cert.entry_step,
    )
    assert verify_ctl_certificate(tm_par, tampered_blank) is False

    # Adversarial CTL tamper 3: negative entry_step MUST be rejected (not silently treated as 0!)
    tampered_neg_entry = CTLCertificate(
        regime=wfsa_cert.regime,
        num_l=wfsa_cert.num_l,
        init_l=wfsa_cert.init_l,
        delta_l=wfsa_cert.delta_l,
        num_r=wfsa_cert.num_r,
        init_r=wfsa_cert.init_r,
        delta_r=wfsa_cert.delta_r,
        invariant_triples=wfsa_cert.invariant_triples,
        entry_step=-1,
    )
    assert verify_ctl_certificate(tm_par, tampered_neg_entry) is False
    with pytest.raises(ValueError):
        tm_run_cfg(tm_par, -1)

    # Hydra 2-adic accelerator exact oracle parity (including intra-block max_b peaks & halting!)
    acc_h = TwoAdicHydraAccelerator(k=16)
    for m0, b0, st in ((3, 0, 2048), (4, 1, 50), (15, 5, 500), (2, 0, 50)):
        assert acc_h.cross_check_exact_oracle(m0, b0, steps=st) is True

    # Translated Cycler valid & adversarial tamper rejection
    tm_tc = parse_general_tm(BB6_TRANSCYCLER_STANDARD, name="BB6_TransCycler")
    tc_cert = prove_translated_cycler_non_halting(tm_tc)
    assert tc_cert is not None
    assert verify_translated_cycler_certificate(tm_tc, tc_cert) is True

    bad_period = TranslatedCyclerCertificate(
        entry_step=tc_cert.entry_step,
        period=0,
        win_left=tc_cert.win_left,
        tail_left=tc_cert.tail_left,
        state=tc_cert.state,
        right_tape=tc_cert.right_tape,
        delta_left=tc_cert.delta_left,
    )
    assert verify_translated_cycler_certificate(tm_tc, bad_period) is False

    bad_delta = TranslatedCyclerCertificate(
        entry_step=tc_cert.entry_step,
        period=tc_cert.period,
        win_left=tc_cert.win_left,
        tail_left=tc_cert.tail_left,
        state=tc_cert.state,
        right_tape=tc_cert.right_tape,
        delta_left=tc_cert.delta_left + (1,),
    )
    assert verify_translated_cycler_certificate(tm_tc, bad_delta) is False

    # RLE accelerator matches raw single-step simulation bit-for-bit
    rle_res = RLETapeAccelerator.run_accelerated(tm_par, max_macro_ops=500, max_raw_steps=300)
    raw_cfg = tm_run_cfg(tm_par, 300)
    assert raw_cfg is not None
    assert rle_res["halted"] is False
    assert rle_res["config"] == raw_cfg

    # Full 8-machine suite verdict partition
    suite = run_phase2_multi_regime_bb_suite()
    assert len(suite["proved_non_halting"]) == 5
    assert set(suite["cryptids_lean4_reduced"]) == {"BB25_Hydra_Cryptid", "BB6_Antihydra_Cryptid"}
    assert suite["open_holdouts_honest"] == ["BB25_Bonus_Cryptid"]


def test_lean_witness_bridge_phase2_emitters_zero_sorry_and_fail_closed() -> None:
    # 1. LRATTree emitter
    nv, clauses = make_php_cnf(4, 3)
    rup = solve_and_certify_cnf_3way(nv, clauses, return_trimmed_clauses=True)
    lrat = emit_and_certify_lrat_3way(
        nv, clauses, encode_clauses_to_stream(nv, rup["trimmed_clauses"]), include_wasm=False
    )
    steps = decode_lrat_stream(lrat["lrat_stream"])
    src_lrat, meta_lrat = emit_lean_lrat_tree_unsat_block(
        def_prefix="testPhp43",
        theorem_name="test_php43_lrat",
        clauses=clauses,
        lrat_steps=steps,
    )
    assert "sorry" not in src_lrat and "native_decide" not in src_lrat
    assert "checkLRATTree_unsat_sound" in src_lrat
    assert meta_lrat["lrat_step_count"] == len(steps)

    # 2. CTL emitter + fail-closed rejection on bad cert
    tm_b = parse_general_tm(BB25_BOUNCER_CTL_STANDARD, name="BB25_Bouncer")
    c_b = synthesize_ctl_non_halting_proof(tm_b)
    assert c_b is not None
    src_ctl, _ = emit_lean_ctl_non_halting_block(
        def_prefix="testBb25B", theorem_name="test_bb25_b_ctl", tm=tm_b, cert=c_b
    )
    assert "sorry" not in src_ctl and "native_decide" not in src_ctl
    assert "checkCTLCert_non_halting_sound" in src_ctl
    bad_ctl = CTLCertificate(
        regime=c_b.regime,
        num_l=c_b.num_l,
        init_l=c_b.init_l,
        delta_l=c_b.delta_l,
        num_r=c_b.num_r,
        init_r=c_b.init_r,
        delta_r=c_b.delta_r,
        invariant_triples=(),
        entry_step=c_b.entry_step,
    )
    with pytest.raises(LeanWitnessBridgeError):
        emit_lean_ctl_non_halting_block(
            def_prefix="badCtl", theorem_name="bad_ctl", tm=tm_b, cert=bad_ctl
        )

    # 3. Translated Cycler emitter
    tm_tc = parse_general_tm(BB25_TRANSCYCLER_STANDARD, name="BB25_TC")
    c_tc = prove_translated_cycler_non_halting(tm_tc)
    assert c_tc is not None
    src_tc, _ = emit_lean_translated_cycler_non_halting_block(
        def_prefix="testBb25Tc", theorem_name="test_bb25_tc", tm=tm_tc, cert=c_tc
    )
    assert "checkTranslatedCyclerCert_non_halting_sound" in src_tc

    # 4. D_mono lower & upper emitters
    lc = get_certified_lower_certificate(32, 0)
    uc = extract_exact_dual_upper_certificate(32, 0, max_slope=1)
    src_lb, meta_lb = emit_lean_dmono_lower_block(
        def_prefix="testDm32L", theorem_name="test_dm32_lb", n=32, parity=0, points=lc.points
    )
    src_ub, meta_ub = emit_lean_dmono_upper_block(
        def_prefix="testDm32U",
        theorem_name="test_dm32_ub",
        n=32,
        parity=0,
        scale=uc.scale,
        lines_abcw=[(d.a, d.b, d.c, d.weight) for d in uc.lines],
    )
    assert meta_lb["lower_bound"] == 46 and "checkDMonoLowerCert_sound" in src_lb
    assert meta_ub["upper_bound"] == 50 and "checkDMonoUpperCert_sound" in src_ub
    assert "sorry" not in src_lb and "sorry" not in src_ub

    # 5. Fail-closed pre-emission rejection on invalid LRAT, D_mono lower, and D_mono upper witnesses
    with pytest.raises(LeanWitnessBridgeError):
        emit_lean_lrat_tree_unsat_block(
            def_prefix="badLrat",
            theorem_name="bad_lrat",
            clauses=[[1, 2], [-1, 2]],
            lrat_steps=[(3, [], [1])],
        )
    with pytest.raises(LeanWitnessBridgeError):
        emit_lean_dmono_lower_block(
            def_prefix="badDmL",
            theorem_name="bad_dm_l",
            n=10,
            parity=0,
            points=[(0, 0), (2, 2), (4, 4)],
        )
    with pytest.raises(LeanWitnessBridgeError):
        emit_lean_dmono_upper_block(
            def_prefix="badDmU",
            theorem_name="bad_dm_u",
            n=4,
            parity=0,
            scale=2,
            lines_abcw=[(1, 0, 0, 1)],
        )


def test_phase2_autonomous_discovery_end_to_end_zero_float_receipt() -> None:
    receipt = run_phase2_autonomous_discovery(include_wasm=True)
    assert receipt["all_passed"] is True
    assert not _contains_float(receipt)
    assert len(receipt["receipt_sha256"]) == 64

    cal = receipt["stage0_calibration_sat_lrat"]
    assert cal["classification"] == "STAGE0_CALIBRATION_NOT_DISCOVERY"
    assert cal["w237_n46_lrat_3way_verified"] is True
    assert cal["w237_n46_lrat_wasm_imports"] == 0
    assert cal["w237_n46_lrat_tamper_rejected_all3"] is True
    assert cal["w237_n46_cnc_8cube_verified_3way"] is True
    assert cal["r37_n23_cube_c4_unsat_3way_verified"] is True
    assert cal["pnp_k3_ground_bridge_verified"] is True

    bb = receipt["leap2a_multi_regime_bb"]
    assert bb["weighted_fsa_strict_separation_verified"] is True
    assert bb["f14_antihydra_correspondence_exact"] is True

    dm = receipt["leap2b_open_dmono_checkerboard"]
    assert dm["all_certificates_verified"] is True
    assert dm["open_frontier_n32_to_n36"]["D_mono(32)"]["certified_lower_bound"] == 46
    assert dm["open_frontier_n32_to_n36"]["D_mono(32)"]["certified_upper_bound"] == 50
    assert dm["open_frontier_n32_to_n36"]["D_mono(36)"]["certified_lower_bound"] == 52
    assert dm["open_frontier_n32_to_n36"]["D_mono(36)"]["certified_upper_bound"] == 56
