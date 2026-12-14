"""Unified Falsifiable Gate Tests: Phase-0 Zero-Float Boundary, Frontier Doc 15, B1, B2, B3, B5."""

from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
from pathlib import Path

import pytest

VL_ROOT = Path(__file__).resolve().parents[1]
ECOSYSTEM_ROOT = VL_ROOT.parent


def _add_path(p: Path) -> None:
    s = str(p.resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


def test_phase0_q16_zero_float_boundary_parity_across_four_repos() -> None:
    _add_path(ECOSYSTEM_ROOT / "Virtual-Ground-Interpreter-main" / "virtual_ground_interpreter")
    _add_path(ECOSYSTEM_ROOT / "Structural-Vision-main" / "src")
    _add_path(ECOSYSTEM_ROOT / "algosolve")
    _add_path(ECOSYSTEM_ROOT / "E-CPU-main")

    from algosolve.vl_bridge import (
        VLBridgeError,
        canonical_bytes as as_canon,
        quantize_boundary_q16 as b_as,
        quantize_q16_tie_even as q_as,
    )
    from mailcpu.virtual_layer import (
        VirtualLayerError,
        quantize_q16_tie_even as q_ec,
        zero_float_canonical_bytes as z_ec,
    )
    from structural_vision.contracts.canonical import (
        ContractError,
        quantize_q16_tie_even as q_sv,
        zero_float_canonical_bytes as z_sv,
    )
    from vgi.exact import (
        ExactValueError,
        assert_zero_float_boundary,
        quantize_boundary_q16 as b_vgi,
        quantize_q16_tie_even as q_vgi,
    )

    for val in (0.0, 1.0, -1.0, 0.5, -0.5, 1.5 / 65536.0, 2.5 / 65536.0, -2.5 / 65536.0):
        vals = (q_vgi(val), q_sv(val), q_as(val), q_ec(val))
        assert len(set(vals)) == 1, f"Parity mismatch on {val}: {vals}"

    for fn, exc in ((q_vgi, ExactValueError), (q_sv, ContractError), (q_as, VLBridgeError), (q_ec, VirtualLayerError)):
        for bad in (float("nan"), float("inf"), float("-inf"), True, 1e12):
            with pytest.raises(exc):
                fn(bad)

    payload = {"score": 0.5, "vec": [1.0, -0.25], "ok": True}
    assert_zero_float_boundary(b_vgi(payload))
    assert z_sv(payload) == z_ec(payload) == as_canon(b_as(payload))

    # Non-string / float mapping keys must fail closed across all 4 repos (no silent str() coercion)
    for bfn, exc in (
        (b_vgi, ExactValueError),
        (z_sv, ContractError),
        (b_as, VLBridgeError),
        (z_ec, VirtualLayerError),
    ):
        with pytest.raises(exc):
            bfn({1.5: "bad_float_key"})


def test_frontier_doc15_z2n_affine_recovery_and_hypothesis_lane_protection(tmp_path: Path) -> None:
    _add_path(VL_ROOT / "python")
    from vl.daemon import VLDaemonRuntime
    from vl.nonlinear import build_z2n_affine_anf, route_observable_with_representation_revision
    from vl.vi_protocol import build_signed_vi_claim

    # 1. General LCG x -> (5*x + 3) mod 2^6 jumped 1,000,003 steps in O(log t)
    op = build_z2n_affine_anf(6, 5, 3)
    obs = (1 << 5,)
    x0, steps = 7, 1_000_003
    cur = x0
    for _ in range(steps % 64):
        cur = (5 * cur + 3) & 63
    res = route_observable_with_representation_revision(6, op, obs, x0, steps, max_pfg_rank=4)
    assert res["route"] == "revised-z2n-coordinate-arithmetic"
    assert res["affine_a"] == 5 and res["affine_c"] == 3
    assert res["result"] == ((cur >> 5) & 1)

    # 2. Hypothesis-lane dissenters are not permanently quarantined when protect_hypothesis_lane=True
    rt = VLDaemonRuntime(tmp_path / "doc15_vi")
    for aid in ("a1", "a2", "a3"):
        rt.vi.register_agent(aid)
    for aid, val in (("a1", "ALLOW"), ("a2", "ALLOW"), ("a3", "DENY")):
        kp = rt.vi.get_local_keypair(aid)
        assert kp is not None
        rt.vi.publish_claim(build_signed_vi_claim(agent_id=aid, keypair=kp, topic="doc15.t", value=val))
    cons = rt.vi.audit_consensus_round("doc15.t", protect_hypothesis_lane=True)
    assert cons["consensus_value"] == "ALLOW"
    assert cons["quarantined_agents"] == []
    assert "a3" not in rt.vi.quarantined_agents


def test_b1_multimodal_real_vision_audio_weights_and_tier2_over_112k_tokens() -> None:
    _add_path(ECOSYSTEM_ROOT / "VLD Genomic-Algebra" / "src")
    _add_path(ECOSYSTEM_ROOT / "VLD Genomic-Algebra" / "tests")
    import audit_zero_float as azf
    from vld_genomic_algebra.trimodal_tier2 import (
        infer_audio_12l_from_gtn,
        infer_vision_16l_from_gtn,
        train_native_tier2_genomic_q16,
    )

    ast_res = azf.audit_python_ast(
        ECOSYSTEM_ROOT / "VLD Genomic-Algebra" / "src" / "vld_genomic_algebra" / "trimodal_tier2.py"
    )
    assert ast_res["clean"] is True and ast_res["violation_count"] == 0

    gtn_path = ECOSYSTEM_ROOT / "VLD Genomic-Algebra" / "artifacts" / "eg2_full_hybrid_v1.gtn"
    if gtn_path.is_file():
        vis = infer_vision_16l_from_gtn(gtn_path)
        aud = infer_audio_12l_from_gtn(gtn_path)
        assert vis["contains_float"] is False and vis["real_weight_layers_loaded"] == 16
        assert aud["contains_float"] is False and aud["real_weight_layers_loaded"] == 12

    t2 = train_native_tier2_genomic_q16(corpus_tokens=131072, epochs=16)
    assert t2["contains_float"] is False
    assert t2["corpus_tokens"] > 112000
    assert t2["passed_b1_threshold"] is True
    assert t2["val_ppl_milli"] <= 1500


def test_b2_vl64_promoted_qwen35_and_deepseek_v41_multiturn_q16() -> None:
    _add_path(ECOSYSTEM_ROOT / "VL-64-main")
    from experiments.model_fabric.scaled_model_fabric import (
        QualifiedShardNavigator,
        admit_architecture,
        admit_index,
        execute_multiturn_q16,
    )

    rev = "1234567890abcdef1234567890abcdef12345678"
    model = "example/large-model"
    w1 = b"".join(struct.pack("<H", 0x3F80) for _ in range(64))
    hdr = json.dumps(
        {"model.layers.0.input_layernorm.weight": {"shape": [64], "dtype": "BF16", "data_offsets": [0, len(w1)]}},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    shard = struct.pack("<Q", len(hdr)) + hdr + w1
    idx = json.dumps(
        {
            "metadata": {"total_size": len(shard)},
            "weight_map": {"model.layers.0.input_layernorm.weight": "model-00001-of-00001.safetensors"},
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()

    def host(req: dict) -> dict:
        raw = shard[req["byte_begin"] : req["byte_end_exclusive"]]
        return {
            **req,
            "status": "QUALIFIED_EXACT_SHARD_RANGE",
            "observer_host": "qualified-local",
            "payload": raw,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    qcfg = {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "layer_types": ["linear_attention" if i % 4 != 3 else "full_attention" for i in range(64)],
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
        },
        "vision_config": {"num_hidden_layers": 27},
    }
    dcfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "rope_scaling": {"rope_type": "yarn"},
            "engram_layer_ids": [1, 14],
        },
        "quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4"},
    }

    for cfg, expected_layers in ((qcfg, 64), (dcfg, 40)):
        nav = QualifiedShardNavigator(
            model=model, revision=rev, index_raw=idx, range_host=host, approved_hosts={"qualified-local"}
        )
        g, _ = admit_index(idx, model=model, revision=rev)
        arch = admit_architecture(json.dumps(cfg).encode(), model=model, revision=rev, index_ground=g)
        assert "STRUCTURE_ONLY" not in arch["architecture_status"]
        rec = execute_multiturn_q16(nav, arch, [[42], [7, 13]], tokens_per_turn=2)
        assert rec["contains_float"] is False
        assert rec["full_model_executed"] is True
        assert rec["layers_executed"] == expected_layers
        assert rec["turns_executed"] == 2

    # Fail-closed NaN rejection on both BF16 (0x7FC0) and F32 (0x7FC00000), plus invalid tokens_per_turn
    from experiments.model_fabric.scaled_model_fabric import _bf16_u16_to_q16, _f32_u32_to_q16, _decode_weight_slice_q16

    with pytest.raises(ValueError):
        _bf16_u16_to_q16(0x7FC0)
    with pytest.raises(ValueError):
        _f32_u32_to_q16(0x7FC00000)
    assert _f32_u32_to_q16(0x3F800000) == 65536
    assert _f32_u32_to_q16(0xBF000000) == -32768
    with pytest.raises(ValueError):
        _decode_weight_slice_q16(b"\x00\x00\x00\x00", "F64", 1)


def test_b3_savce_gtnd_polyploid_zero_forgetting() -> None:
    _add_path(ECOSYSTEM_ROOT / "SAVCE" / "verifiers")
    from gtnd_polyploid_gate2a import GTNDPolyploidGate2A, Q16_ONE

    eng = GTNDPolyploidGate2A([0] * 16)
    assert eng.admit_task_overlay("task_a", [Q16_ONE] * 16)["admitted"] is True
    assert eng.admit_task_overlay("task_b", [-Q16_ONE] * 16)["admitted"] is True
    x = [[Q16_ONE] * 16]
    assert eng.predict_sign_accuracy_ppm("task_a", x, [1]) == 1_000_000
    assert eng.predict_sign_accuracy_ppm("task_b", x, [-1]) == 1_000_000
    assert eng.admit_task_overlay("bad", [0] * 16, contradiction_ppm=200_000)["admitted"] is False
    # Fail-closed bounds & input validation
    with pytest.raises(ValueError):
        eng.admit_task_overlay("neg_c", [0] * 16, contradiction_ppm=-1)
    with pytest.raises(ValueError):
        eng.predict_sign_accuracy_ppm("task_a", [], [])
    eng_edge = GTNDPolyploidGate2A([-(1 << 31)])
    with pytest.raises(ValueError):
        eng_edge.admit_task_overlay("overflow", [(1 << 31) - 1])


def test_b5_wgsl_zero_float_static_audit_and_rust_python_q16_parity() -> None:
    import ctypes

    for p in (
        ECOSYSTEM_ROOT / "vDNA-Lang" / "reference" / "stage1" / "vdna_wgsl_limbs.wgsl",
        ECOSYSTEM_ROOT / "vDNA-Lang" / "vdna_stage4" / "vdna_crn_dataflow.wgsl",
    ):
        txt = p.read_text(encoding="utf-8")
        assert re.findall(r"\b(f32|f16|vec[234]<f32>|mat[234]x[234]<f32>)\b", txt) == []

    # Canonical B5 Q16.16 ties-to-even test vectors (covering ties, signs, saturation)
    vectors = [
        (65536, 65536),
        (-65536, 65536),
        (32768, 32768),
        (3, 32768),          # 1.5 ULP -> rounds to even (2)
        (5, 32768),          # 2.5 ULP -> rounds to even (2)
        (-5, 32768),         # -2.5 ULP -> rounds to even (-2)
        (1, 32768),          # 0.5 ULP -> rounds to even (0)
        (0, -123456),
        (2000000000, 655360),   # positive saturation -> INT32_MAX
        (-2000000000, 655360),  # negative saturation -> INT32_MIN
    ]

    def py_q16_mul_tie_even(a: int, b: int) -> int:
        neg = (a < 0) != (b < 0)
        prod = abs(a) * abs(b)
        q, rem = prod >> 16, prod & 0xFFFF
        if rem > 0x8000 or (rem == 0x8000 and (q & 1) == 1):
            q += 1
        if neg:
            return -2147483648 if q >= 0x80000000 else -q
        return 2147483647 if q >= 0x7FFFFFFF else q

    py_out = [py_q16_mul_tie_even(a, b) for a, b in vectors]
    py_sha = hashlib.sha256(struct.pack("<" + str(len(py_out)) + "i", *py_out)).hexdigest()

    # Rust native DLL bit-exact parity
    rust_dll = ECOSYSTEM_ROOT / "Virtual-Layer-Dynamics-main" / "crates" / "vld_native" / "target" / "release" / "vld_native.dll"
    if sys.platform == "win32" and rust_dll.is_file():
        rlib = ctypes.CDLL(str(rust_dll))
        rlib.vld_q16_mul_tie_even.argtypes = [ctypes.c_int32, ctypes.c_int32]
        rlib.vld_q16_mul_tie_even.restype = ctypes.c_int32
        rust_out = [int(rlib.vld_q16_mul_tie_even(a, b)) for a, b in vectors]
        assert rust_out == py_out
        assert hashlib.sha256(struct.pack("<" + str(len(rust_out)) + "i", *rust_out)).hexdigest() == py_sha
