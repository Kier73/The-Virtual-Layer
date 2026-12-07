"""Stage 15 Pillar 3 Tests — Hot Polymorphic Silicon Morphogenesis (Frontier IV) &
VL-Lang Unified Calculus Compiler/Runtime (Frontier VI).
"""

from __future__ import annotations

import pytest

from adapters.hardware_synth.morphogenesis import (
    HotMorphogenesisEngine,
    MorphogenesisError,
    REALIZER_PYTHON_SOFTWARE,
    REALIZER_VERILOG_RTL_CERTIFIED,
    REALIZER_VLKC_WASM_CERTIFIED,
    build_default_locus_automaton,
)
from adapters.hardware_synth.rtl_verify import (
    detect_iverilog_backend,
    verify_hardware_realizer_receipt,
)
from vl.vl_lang import (
    VLLANG_EXECUTION_REQUIRED_KEYS,
    VLLANG_EXECUTION_SCHEMA,
    VLLangError,
    VLLangLexer,
    VLLangParser,
    VLLangRuntime,
    VLLangRuntimeError,
    VLLangSyntaxError,
    run_vl_program,
    verify_vllang_receipt,
)

FULL_VLLANG_PROGRAM = """
// Stage 15 Unified Calculus 5-Statement End-to-End Program
ground g := mount("hf://google/embeddinggemma-300m") ⊕ lora_online(rank: 4, mrl: [128, 256])
locus  l := fab16m.route(g, query: "verify cohomological obstruction", mrl: 128 -> 256, top_k: 4)
exec   e := l |> dispatch(python_exact | rust_native) |> fold(softmax_monoid)
cert   c := sheaf.H1(e) == 0 ? commit(g) : expand_rank(g, witness: sheaf.fredholm(e))
lower  h := intent(c, proj: parity) -> { vlkc, wasm, verilog_rtl }
"""


# ============================================================================
# 1. Hot Polymorphic Silicon Morphogenesis (`HotMorphogenesisEngine`)
# ============================================================================


def test_hot_morphogenesis_stays_software_below_threshold() -> None:
    machine, proj = build_default_locus_automaton("locus_cold", projection_field="parity", num_states=8)
    engine = HotMorphogenesisEngine(heat_threshold=5, verify_vlkc_rtl=False)
    engine.register_locus("locus_cold", machine, proj)

    actions = [0, 1, 0, 1]  # 4 calls < threshold 5
    res = engine.execute_trace("locus_cold", actions)

    assert res["bit_identical"] is True
    assert res["heat"] == 4
    assert res["morphogenesis_triggered"] is False
    assert res["final_realizer"] == REALIZER_PYTHON_SOFTWARE
    assert res["hardware_receipt"] is None

    # Exact observation parity against source Moore machine replay
    sw_trace = machine.replay(actions, intention_fields=proj)
    for idx, step in enumerate(res["steps"]):
        assert step["realizer"] == REALIZER_PYTHON_SOFTWARE
        assert step["morphed_on_this_step"] is False
        assert step["obs"] == sw_trace[idx + 1]["obs"]


def test_hot_morphogenesis_auto_swaps_to_live_iverilog_rtl() -> None:
    backend = detect_iverilog_backend()
    machine, proj = build_default_locus_automaton("locus_hot", projection_field="parity", num_states=8)
    engine = HotMorphogenesisEngine(heat_threshold=4, verify_vlkc_rtl=True, vlkc_verify_steps=4)
    engine.register_locus("locus_hot", machine, proj)

    # 3 calls in software, morph on call 4, then 5 more calls in certified RTL
    actions = [0, 1, 1, 0, 1, 0, 0, 1, 1]
    res = engine.execute_trace("locus_hot", actions)
    status = engine.get_locus_status("locus_hot")

    assert res["bit_identical"] is True
    assert res["morphogenesis_triggered"] is True
    assert res["morph_step"] == 4
    assert status["source_states"] == 8
    assert status["quotient_states"] == 2
    assert status["register_bits"] == 1
    assert status["compression_ratio"] == 4.0
    assert status["vlkc_parity_verified"] is True
    assert status["rtl_sha256"] is not None and len(status["rtl_sha256"]) == 64

    # Steps 1..3 stay in python_software; step 4 triggers morph; steps 4..9 run on certified realizer
    for s in res["steps"][:3]:
        assert s["realizer"] == REALIZER_PYTHON_SOFTWARE
        assert s["morphed_on_this_step"] is False
    assert res["steps"][3]["morphed_on_this_step"] is True

    if backend["available"]:
        assert res["final_realizer"] == REALIZER_VERILOG_RTL_CERTIFIED
        assert status["hardware_receipt"] is not None
        verified = verify_hardware_realizer_receipt(status["hardware_receipt"])
        assert verified["valid"] is True
        assert "verilog_iverilog" in verified["interpreters_verified"]
        assert status["vlkc_hardware_receipt"] is not None
        assert verify_hardware_realizer_receipt(status["vlkc_hardware_receipt"])["valid"] is True
    else:
        assert res["final_realizer"] == REALIZER_VLKC_WASM_CERTIFIED

    # Bit-identical trace continuity across the software -> hardware hot-swap boundary
    sw_trace = machine.replay(actions, intention_fields=proj)
    for idx, step in enumerate(res["steps"]):
        assert step["obs"] == sw_trace[idx + 1]["obs"]


def test_hot_morphogenesis_graceful_fallback_when_iverilog_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import adapters.hardware_synth.morphogenesis as morph_mod

    monkeypatch.setattr(
        morph_mod,
        "detect_iverilog_backend",
        lambda **kwargs: {"available": False, "mode": "unavailable"},
    )
    machine, proj = build_default_locus_automaton("locus_fb", projection_field="parity", num_states=8)
    engine = HotMorphogenesisEngine(heat_threshold=2, allow_iverilog_fallback=True)
    engine.register_locus("locus_fb", machine, proj)

    res = engine.execute_trace("locus_fb", [1, 0, 1, 1])
    assert res["morphogenesis_triggered"] is True
    assert res["final_realizer"] == REALIZER_VLKC_WASM_CERTIFIED
    assert res["bit_identical"] is True

    # Fail-closed when fallback is explicitly disabled
    strict_engine = HotMorphogenesisEngine(heat_threshold=1, allow_iverilog_fallback=False)
    strict_engine.register_locus("locus_strict", machine, proj)
    with pytest.raises(MorphogenesisError, match="unavailable"):
        strict_engine.step_locus("locus_strict", 0)


def test_hot_morphogenesis_fail_closed_invalid_inputs() -> None:
    with pytest.raises(MorphogenesisError):
        HotMorphogenesisEngine(heat_threshold=0)
    engine = HotMorphogenesisEngine(heat_threshold=2)
    with pytest.raises(MorphogenesisError, match="Unknown locus_id"):
        engine.step_locus("nonexistent", 0)

    machine, proj = build_default_locus_automaton("locus_err")
    engine.register_locus("locus_err", machine, proj)
    with pytest.raises(MorphogenesisError, match="out of range"):
        engine.step_locus("locus_err", 99)


# ============================================================================
# 2. VL-Lang Lexer, Parser, Runtime, and `vl.vllang-execution.v1` Receipt
# ============================================================================


def test_vllang_full_5_statement_e2e_with_h1_surgery_and_live_rtl() -> None:
    runtime = VLLangRuntime()
    result = runtime.execute_source(FULL_VLLANG_PROGRAM, options={"seed": 42, "inject_h1_obstruction": True})
    receipt = result.receipt

    assert receipt["schema"] == VLLANG_EXECUTION_SCHEMA
    assert set(receipt.keys()) == VLLANG_EXECUTION_REQUIRED_KEYS
    assert verify_vllang_receipt(receipt)["valid"] is True

    assert receipt["statement_count"] == 5
    assert receipt["stages_executed"] == ["ground", "locus", "exec", "cert", "lower"]
    assert receipt["routed_locus_count"] == 4
    assert receipt["sheaf_h1_before"] == 1
    assert receipt["sheaf_h1_after"] == 0
    assert receipt["rank_expanded"] is True
    assert receipt["morphogenesis_triggered"] is True
    assert receipt["lowered_targets"] == ["verilog_rtl", "vlkc", "wasm"]
    assert receipt["bit_identical"] is True
    assert receipt["causal_ticks"] >= 5
    assert receipt["idle_wakes_avoided"] > 0
    assert 0 <= receipt["energy_ratio_ppm"] <= 1_000_000

    # Verify rank actually expanded on OnlineSafetensorsExpander
    cert_art = result.artifacts["certs"]["c"]
    assert cert_art["rank_after"] > cert_art["rank_before"]

    # Verify live RTL morphogenesis ran during lower stage
    morph_art = result.artifacts["lowers"]["h"]["morphogenesis"]
    assert morph_art["source_states"] == 8
    assert morph_art["quotient_states"] == 2
    if detect_iverilog_backend()["available"]:
        assert morph_art["realizer"] == REALIZER_VERILOG_RTL_CERTIFIED


def test_vllang_deterministic_receipt_across_runs() -> None:
    r1 = run_vl_program(FULL_VLLANG_PROGRAM, options={"seed": 1337})
    r2 = run_vl_program(FULL_VLLANG_PROGRAM, options={"seed": 1337})
    assert r1 == r2
    assert verify_vllang_receipt(r1)["valid"] is True


def test_vllang_h1_zero_commit_branch() -> None:
    receipt = run_vl_program(
        FULL_VLLANG_PROGRAM,
        options={"seed": 77, "inject_h1_obstruction": False},
    )
    assert verify_vllang_receipt(receipt)["valid"] is True
    assert receipt["sheaf_h1_before"] == 0
    assert receipt["sheaf_h1_after"] == 0
    assert receipt["rank_expanded"] is False
    assert receipt["morphogenesis_triggered"] is True


def test_vllang_fail_closed_syntax_and_runtime_errors() -> None:
    # Empty / comment-only program
    with pytest.raises(VLLangSyntaxError):
        VLLangParser.parse_source("// just a comment\n   ")

    # Unknown statement keyword
    with pytest.raises(VLLangSyntaxError, match="Unknown VL-Lang statement keyword"):
        VLLangParser.parse_source('deploy x := mount("hf://foo")')

    # Unterminated string literal
    with pytest.raises(VLLangSyntaxError, match="Unterminated string"):
        VLLangLexer('ground g := mount("hf://unterminated').tokenize()

    # Unknown lowering target
    bad_target_prog = FULL_VLLANG_PROGRAM.replace("verilog_rtl", "cuda_ptx")
    with pytest.raises(VLLangSyntaxError, match="Unknown lowering target"):
        run_vl_program(bad_target_prog)

    # Unknown dispatch realizer
    bad_realizer_prog = FULL_VLLANG_PROGRAM.replace("rust_native", "quantum_magic")
    with pytest.raises(VLLangSyntaxError, match="Unknown dispatch realizer"):
        run_vl_program(bad_realizer_prog)

    # Undefined variable reference at runtime
    undef_prog = 'locus l := fab16m.route(missing_g, query: "hi", mrl: 128 -> 256, top_k: 2)'
    with pytest.raises(VLLangRuntimeError, match="Undefined ground reference"):
        run_vl_program(undef_prog)


def test_vllang_receipt_verifier_fail_closed_tampering() -> None:
    valid = run_vl_program(FULL_VLLANG_PROGRAM, options={"seed": 99})
    assert verify_vllang_receipt(valid)["valid"] is True

    # 1. Tampered field without recomputing digest
    t1 = dict(valid)
    t1["sheaf_h1_after"] = 1
    with pytest.raises(VLLangError, match="receipt_digest mismatch"):
        verify_vllang_receipt(t1)

    # 2. bit_identical = False
    t2 = dict(valid)
    t2["bit_identical"] = False
    with pytest.raises(VLLangError, match="bit_identical"):
        verify_vllang_receipt(t2)

    # 3. Extra unexpected key
    t3 = dict(valid)
    t3["extra_key"] = 123
    with pytest.raises(VLLangError, match="key mismatch"):
        verify_vllang_receipt(t3)

    # 4. Float value violates canonical-metadata-v1
    t4 = dict(valid)
    t4["energy_ratio_ppm"] = 12.5
    with pytest.raises(VLLangError, match="canonical-metadata-v1"):
        verify_vllang_receipt(t4)

    # 5. Unsorted lowered_targets
    t5 = dict(valid)
    t5["lowered_targets"] = ["wasm", "vlkc"]
    with pytest.raises(VLLangError, match="lowered_targets"):
        verify_vllang_receipt(t5)
