r"""Phase 8 (Stage 4: Wedge A + Wedge B Together) Verification Suite:
- Wedge A: Crash-safe on-disk `DiskPageSpace` (4 KiB M1 pages + atomic `.vlpack` segments + persistent range index),
  `PersistentStructuralMemory` (E0 gate on live admit & disk replay + cross-session compounding),
  `PersistentCasRegister`, unified `VL-IR` `VLRouter` (auto-routing all 10 pockets + Putnam/epistemic/mixed-ring refusals
  + cross-session GF(2) & sequence cache hits + Rust/CUDA/WASM routing), `VLDaemonHTTPServer`, and real MCP JSON-RPC 2.0
  stdio subprocess server (`python -m vl mcp`).
- Wedge B: RTX CUDA VRAM-resident FP32 & per-row INT8 linear kernels with exact Cauchy-Schwarz error bounds,
  `ShardedSafetensorsRangeMemory` (single-file & multi-shard + row-sliced embedding fetch + 0-byte disk CAS reload),
  multi-layer KV-cached dense inference + `ErrorEnclosureCertificate` adaptive precision & certified early exit with
  deferred KV synchronization, sparse Top-K MoE multi-shard streaming, `LocalModelVIAgent`, `CognitiveSubstrate`
  signed Ground DAG + `CellularSheaf` $H^1$ Byzantine quarantine + $2q>N$ Ed25519 quorum (`vl.vi-consensus.v1`),
  cross-model double-centered Linear CKA (`d_A != d_B`) with permutation-null control, and zero-import cross-language
  verification via BOTH `verifiers/audit.py` and `verifiers/audit.mjs` on `vl.vi-consensus.v1`,
  `vl.precision-enclosure.v1`, and `vl.symplectic-ray.v1`.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import http.client
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from adapters.cuda import CUDA_BRIDGE
from adapters.intelligence import IntelligenceError
from adapters.intelligence.inference import (
    LocalModelVIAgent,
    PrecisionStep,
    ShardedSafetensorsRangeMemory,
    SimpleBpeTokenizer,
    StreamingTransformerEngine,
    build_precision_enclosure_bundle,
)
from adapters.rv32_boot import rv_enc_b, rv_enc_i, rv_enc_r
from vl.authority import AuthorityRefusedError, Ed25519QuorumCluster, EffectLedger
from vl.canonical import CanonicalError, Ed25519Keypair, domain_digest, sha256_hex
from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime
from vl.ir import VLRouterError
from vl.mcp_server import VLMcpServer
from vl.sheaf import CellularSheaf
from vl.store import DiskPageSpace, PersistentCasRegister, PersistentStructuralMemory, advisory_file_lock
from vl.triad import EpistemicAdmissionError, EpistemicStatus
from vl.vi_protocol import (
    CenteredGramRelationalSketch,
    build_signed_vi_claim,
    compare_relational_sketches,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def _pack_bf16_safetensors(tensors: dict[str, np.ndarray]) -> bytes:
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        bf16_u16 = (arr.view(np.uint32) >> np.uint32(16)).astype("<u2")
        raw = bf16_u16.tobytes()
        header[name] = {
            "data_offsets": [offset, offset + len(raw)],
            "dtype": "BF16",
            "shape": list(arr.shape),
        }
        blobs.append(raw)
        offset += len(raw)
    hdr = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + b"".join(blobs)


def _audit_both_languages(bundle: dict[str, object], tmp_path: Path, name: str) -> tuple[dict[str, object], dict[str, object]]:
    bf = tmp_path / f"{name}.json"
    bf.write_text(json.dumps(bundle), encoding="utf-8")
    r_py = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(bf)],
        check=True,
        capture_output=True,
        text=True,
    )
    r_js = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(bf)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(r_py.stdout), json.loads(r_js.stdout)


def _assert_both_reject(bundle: dict[str, object], tmp_path: Path, name: str) -> None:
    bf = tmp_path / f"{name}.json"
    bf.write_text(json.dumps(bundle), encoding="utf-8")
    r_py = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(bf)],
        check=False,
        capture_output=True,
        text=True,
    )
    r_js = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(bf)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_py.returncode != 0, f"audit.py unexpectedly accepted tampered {name}!"
    assert r_js.returncode != 0, f"audit.mjs unexpectedly accepted tampered {name}!"


def _build_synthetic_dense_model(seed: int = 11, n_layers: int = 3, hidden: int = 32, inter: int = 64, vocab: int = 48) -> tuple[dict[str, object], bytes]:
    rng = np.random.default_rng(seed)
    cfg = {
        "eos_token_id": vocab - 1,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "model_type": "llama",
        "num_attention_heads": 4,
        "num_hidden_layers": n_layers,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
        "vocab_size": vocab,
    }
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab, hidden)) * 0.2).astype(np.float32),
        "model.norm.weight": (np.ones(hidden, dtype=np.float32) + rng.standard_normal(hidden).astype(np.float32) * 0.05),
    }
    for l_idx in range(n_layers):
        p = f"model.layers.{l_idx}"
        tensors[f"{p}.input_layernorm.weight"] = np.ones(hidden, dtype=np.float32)
        tensors[f"{p}.post_attention_layernorm.weight"] = np.ones(hidden, dtype=np.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((hidden, hidden)) * 0.08).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((hidden // 2, hidden)) * 0.08).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((hidden // 2, hidden)) * 0.08).astype(np.float32)
        tensors[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((hidden, hidden)) * 0.08).astype(np.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.08).astype(np.float32)
        tensors[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.08).astype(np.float32)
        tensors[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((hidden, inter)) * 0.08).astype(np.float32)
    return cfg, _pack_bf16_safetensors(tensors)


def test_disk_pagespace_pack_segments_and_persistent_structural_memory(tmp_path: Path) -> None:
    # 1. DiskPageSpace M1 4 KiB pages + pack segments + tamper detection across fresh reload
    ps1 = DiskPageSpace(tmp_path / "ps")
    dg1 = ps1.put_page(b"virtual-layer-m1-page-payload")
    dg_empty = ps1.put_page(b"")
    with pytest.raises(AuthorityRefusedError):
        ps1.put_page(b"x" * 4097)
    with pytest.raises(AuthorityRefusedError):
        ps1.get_page("not-a-hex-digest")

    big_blob = bytes((i * 37 + 13) & 0xFF for i in range(65_536))
    pack_sha, n_pages = ps1.put_pack_blob(big_blob)
    assert n_pages == 16

    # Reload from scratch (cold disk read)
    ps2 = DiskPageSpace(tmp_path / "ps")
    assert ps2.get_page(dg1) == b"virtual-layer-m1-page-payload"
    assert ps2.get_page(dg_empty) == b""
    assert ps2.get_pack_blob(pack_sha, expected_len=len(big_blob)) == big_blob
    assert ps2.verify_all_pages()["pages_verified"] == 2

    # Adversarial on-disk corruption MUST be caught!
    ps2.corrupt_for_adversarial_test(dg1, b"corrupted-payload")
    with pytest.raises(AuthorityRefusedError):
        ps2.get_page(dg1, bypass_cache=True)

    pack_file = ps2._pack_path(pack_sha)
    raw_pack = bytearray(pack_file.read_bytes())
    raw_pack[100] ^= 0xFF
    pack_file.write_bytes(bytes(raw_pack))
    with pytest.raises(AuthorityRefusedError):
        ps2.get_pack_blob(pack_sha)

    # 2. PersistentStructuralMemory E0 gate + cross-session compounding + tamper refusal
    ps_clean = DiskPageSpace(tmp_path / "ps_clean")
    mem1 = PersistentStructuralMemory(tmp_path / "mem", page_space=ps_clean)
    assert mem1.stats()["session_count"] == 1
    with pytest.raises(EpistemicAdmissionError):
        mem1.admit("bad.fitted", law_family="int", status=EpistemicStatus.FITTED, spec={"delta": 3})
    with pytest.raises(EpistemicAdmissionError):
        mem1.admit("bad.tape", law_family="tape", status=EpistemicStatus.CERTIFIED_GROUND, spec={"values": [1, 2]})

    g_dg = mem1.admit(
        "orbit.test.1",
        law_family="lcg",
        status=EpistemicStatus.CERTIFIED_GROUND,
        spec={"a": 17, "c": 29, "modulus": 257, "x0": 5},
        signature_key="sig-orbit-1",
    )
    mem1.record_cache_hit(ops_saved=10_000.0)

    mem2 = PersistentStructuralMemory(tmp_path / "mem", page_space=ps_clean)
    assert mem2.stats()["session_count"] == 2
    assert mem2.stats()["lifetime_hits"] == 1
    assert mem2.stats()["grounds_admitted"] == 1
    found = mem2.find_by_signature("sig-orbit-1")
    assert found is not None and found[0] == "orbit.test.1" and found[1]["digest"] == g_dg

    # Tampering ledger on disk MUST refuse replay!
    ledger_txt = (tmp_path / "mem" / "structural_memory.jsonl").read_text(encoding="utf-8")
    (tmp_path / "mem" / "structural_memory.jsonl").write_text(ledger_txt.replace('"a":17', '"a":19'), encoding="utf-8")
    with pytest.raises(AuthorityRefusedError):
        PersistentStructuralMemory(tmp_path / "mem", page_space=ps_clean)

    # 3. PersistentCasRegister monotonic epoch + stale refusal + tamper refusal
    cas1 = PersistentCasRegister(tmp_path / "cas.json")
    st0 = cas1.state_digest
    st1 = domain_digest("vl.test", "epoch1")
    assert cas1.cas_advance(expected_epoch=0, expected_state_digest=st0, new_state_digest=st1) == 1
    cas2 = PersistentCasRegister(tmp_path / "cas.json")
    assert cas2.epoch == 1 and cas2.state_digest == st1
    with pytest.raises(AuthorityRefusedError):
        cas2.cas_advance(expected_epoch=0, expected_state_digest=st0, new_state_digest=domain_digest("vl.test", "stale"))


def test_vl_ir_unified_self_router_and_cross_session_compounding(tmp_path: Path) -> None:
    # Session 1
    rt1 = VLDaemonRuntime(tmp_path / "rt")

    # 1. Sequence navigation (certified LCG + cross-session cache hit + unwrapped FITTED refusal)
    a, c, m, x0 = 17, 29, 257, 5
    seq = [x0]
    for _ in range(11):
        seq.append((a * seq[-1] + c) % m)
    r_seq1 = rt1.route_task({"kind": "auto", "payload": {"modulus": m, "samples": seq, "target_step": 10**12 + 7, "target_value": seq[5]}})
    assert r_seq1["lift_applied"] is True and r_seq1["cache_hit"] is False
    assert r_seq1["result"]["family"] == "lcg" and r_seq1["result"]["inverse_coordinate"] == 5

    # Unwrapped monotonic prefix MUST refuse extrapolation!
    r_fit = rt1.route_task({"kind": "auto", "payload": {"samples": [10, 13, 16, 19, 22, 25], "target_step": 100}})
    assert r_fit["hypervisor_decision"] == "REFUSE" and r_fit["lift_applied"] is False
    assert r_fit["result"]["refused_extrapolation"] is True
    # In-window query returns observed value without claiming certification
    r_obs = rt1.route_task({"kind": "auto", "payload": {"samples": [10, 13, 16, 19, 22, 25], "target_step": 3}})
    assert r_obs["hypervisor_decision"] == "ALLOW" and r_obs["result"]["value"] == 19 and r_obs["lift_applied"] is False

    # 2. CA navigation: Rule 90 lifts to Rust Frobenius; Rule 30 fails Putnam Guard -> bounded fallback or budget refusal!
    r_ca90 = rt1.route_task({"kind": "auto", "payload": {"cells": 509, "rule": 90, "steps": 10**18}})
    assert r_ca90["lift_applied"] is True and r_ca90["result"]["lucas_checked"] is True
    r_ca30_small = rt1.route_task({"kind": "auto", "payload": {"cells": 31, "rule": 30, "steps": 10}})
    assert r_ca30_small["lift_applied"] is False and r_ca30_small["route_chosen"] == "fallback:ca.direct_step_after_putnam"
    r_ca30_huge = rt1.route_task({"kind": "auto", "payload": {"cells": 1000, "rule": 30, "steps": 10**9}})
    assert r_ca30_huge["hypervisor_decision"] == "REFUSE"

    # 3. Finite map -> native Rust O(N) Rho-Orbit Atlas
    r_rho = rt1.route_task({"kind": "auto", "payload": {"state0": 3, "steps": 10**18, "target_obs": 7, "vm_reg_bits": 4}})
    assert r_rho["lift_applied"] is True and isinstance(r_rho["result"]["forward_state"], int)

    # 4. GF(2) byte program: below crossover (native Rust step) vs above crossover (Four-Russians persisted to DiskPageSpace) vs non-affine fallback
    ops_aff = [{"dst": i, "op": "xor", "src": (i + 1) % 8} for i in range(8)]
    in_hex = b"VL-IR-01".hex()
    r_gf2_low = rt1.route_task({"kind": "auto", "payload": {"cycles": 10, "input_hex": in_hex, "ops": ops_aff, "size_bytes": 8}})
    assert r_gf2_low["route_chosen"] == "native:gf2.rust_step_below_crossover"
    r_gf2_hi = rt1.route_task({"kind": "auto", "payload": {"cycles": 400, "input_hex": in_hex, "ops": ops_aff, "size_bytes": 8}})
    assert r_gf2_hi["lift_applied"] is True and r_gf2_hi["cache_hit"] is False
    r_gf2_nonaff = rt1.route_task(
        {"kind": "auto", "payload": {"cycles": 200, "input_hex": in_hex, "ops": [{"arg": 7, "dst": 0, "op": "add_const"}], "size_bytes": 8}}
    )
    assert r_gf2_nonaff["lift_applied"] is False and r_gf2_nonaff["route_chosen"] == "fallback:byte_exec_non_affine_refused"

    # 5. RV32IM automatic basic-block lifting vs MUL fallback
    rv_words = [
        rv_enc_i(0x13, 10, 0, 0, 7),
        rv_enc_i(0x13, 5, 0, 0, 500),
        rv_enc_i(0x13, 10, 0, 10, 3),
        rv_enc_i(0x13, 5, 0, 5, -1),
        rv_enc_b(0x63, 1, 5, 0, -8),
        rv_enc_i(0x13, 17, 0, 0, 93),
        0x00000073,
    ]
    r_rv = rt1.route_task({"kind": "auto", "payload": {"rv32_words": rv_words}})
    assert r_rv["lift_applied"] is True and r_rv["result"]["registers"][10] == 7 + 500 * 3

    rv_mul_words = [
        rv_enc_i(0x13, 10, 0, 0, 3),
        rv_enc_i(0x13, 11, 0, 0, 5),
        rv_enc_i(0x13, 5, 0, 0, 4),
        rv_enc_r(0x33, 10, 0, 10, 11, 0x01),  # MUL -> non-affine, must refuse lifting!
        rv_enc_i(0x13, 5, 0, 5, -1),
        rv_enc_b(0x63, 1, 5, 0, -8),
        rv_enc_i(0x13, 17, 0, 0, 93),
        0x00000073,
    ]
    r_rv_mul = rt1.route_task({"kind": "auto", "payload": {"rv32_words": rv_mul_words}})
    assert r_rv_mul["lift_applied"] is False and r_rv_mul["result"]["registers"][10] == 3 * (5**4)

    # 6. Symplectic SL(2, F_p) + zero-import audit.py & audit.mjs + tampered rejection!
    r_sym = rt1.route_task({"kind": "auto", "payload": {"find_inverse": True, "p": 101, "pattern": [3, 7, 11], "source": 4, "steps": 10**18 + 7}})
    assert r_sym["lift_applied"] is True and r_sym["result"]["earliest_inverse_step"] is not None
    sym_rcpt = r_sym["result"]["symplectic_receipt"]
    py_sym, js_sym = _audit_both_languages(sym_rcpt, tmp_path, "symplectic_ok")
    assert py_sym["status"] == "PASS" and js_sym["status"] == "PASS"
    _assert_both_reject({**sym_rcpt, "steps_decimal": "12345"}, tmp_path, "symplectic_bad")

    # 7. SAT A17 obstruction router
    r_sat = rt1.route_task({"kind": "auto", "payload": {"clauses": [[1, 2], [3, 4], [-1, 3], [-2, -4]], "n_vars": 4}})
    assert r_sat["result"]["status"] == "SAT" and r_sat["result"]["obstruction_certificate"] is not None

    # 8. Tensor Pareto routing (`rms_norm` & `matmul`)
    r_rms = rt1.route_task({"kind": "auto", "payload": {"tensor_op": "rms_norm", "weight": [1.0, 1.0, 1.0, 1.0], "x": [[1.0, 2.0, 3.0, 4.0]]}})
    assert r_rms["hypervisor_decision"] == "ALLOW" and r_rms["result"]["output_shape"] == [1, 4]
    r_mm = rt1.route_task({"kind": "auto", "payload": {"a": [[1.0, 2.0], [3.0, 4.0]], "b": [[5.0, 6.0], [7.0, 8.0]], "tensor_op": "matmul"}})
    assert r_mm["result"]["sample"] == [19.0, 22.0, 43.0, 50.0]

    # 9. Import-free WASM routing (when vl_wasm.wasm & node exist)
    wasm_path = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
    if wasm_path.is_file():
        r_wasm = rt1.route_task({"kind": "auto", "payload": {"a": a, "c": c, "modulus": m, "steps": 10**12 + 7, "wasm_op": "lcg_jump", "x0": x0}})
        assert r_wasm["backend_used"] == "wasm-vl-wasm" and r_wasm["result"]["imports_count"] == 0
        assert r_wasm["result"]["value"] == r_seq1["result"]["value"]

    # 10. DATA-GROUND-001 admission & negative control (duplicate JSON keys refused!)
    r_dg_ok = rt1.route_task({"kind": "auto", "payload": {"lens": "json", "utf8": '{"alpha": 1, "beta": 2}'}})
    assert r_dg_ok["hypervisor_decision"] == "ALLOW" and len(r_dg_ok["result"]["page_digests"]) == 1
    r_dg_bad = rt1.route_task({"kind": "auto", "payload": {"lens": "json", "utf8": '{"a": 1, "a": 2}'}})
    assert r_dg_bad["hypervisor_decision"] == "REFUSE"

    # Negative controls: malformed VL-IR payloads
    with pytest.raises(VLRouterError):
        rt1.route_task({"kind": "auto", "payload": {"unknown_key": 123}})
    with pytest.raises(VLRouterError):
        rt1.route_task({"kind": "sequence_navigate", "payload": {"samples": []}})

    # --- Session 2 on SAME data_dir: prove durable cross-session compounding (cache_hit == True, bit-exact parity)! ---
    rt2 = VLDaemonRuntime(tmp_path / "rt")
    assert rt2.memory.stats()["session_count"] == 2
    r_seq2 = rt2.route_task({"kind": "auto", "payload": {"modulus": m, "samples": seq, "target_step": 10**12 + 7}})
    assert r_seq2["cache_hit"] is True and r_seq2["result"]["value"] == r_seq1["result"]["value"]
    assert r_seq2["cost_vector"]["probe_count"] == 0.0

    r_gf2_2 = rt2.route_task({"kind": "auto", "payload": {"cycles": 400, "input_hex": in_hex, "ops": ops_aff, "size_bytes": 8}})
    assert r_gf2_2["cache_hit"] is True and r_gf2_2["result"]["output_hex"] == r_gf2_hi["result"]["output_hex"]
    assert rt2.memory.stats()["lifetime_hits"] >= 2


def test_vl_daemon_http_and_real_mcp_jsonrpc_stdio(tmp_path: Path) -> None:
    rt = VLDaemonRuntime(tmp_path / "daemon_data")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0)
    base_url = srv.start_background()
    try:
        client = VLDaemonClient(base_url)
        st = client.status()
        assert st["status"] == "OK"

        # HTTP M1 PageSpace put/get roundtrip
        p_put = client.put_page_b64(base64.b64encode(b"hello-vl-daemon").decode("ascii"))
        p_get = client.get_page_b64(p_put["page_digest"])
        assert base64.b64decode(p_get["data_b64"]) == b"hello-vl-daemon"

        # Real child MCP JSON-RPC 2.0 stdio subprocess bridged to the live HTTP VL-Daemon!
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{os.pathsep}{WORKSPACE_ROOT}"
        mcp_messages = [
            {"id": 1, "jsonrpc": "2.0", "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"id": 2, "jsonrpc": "2.0", "method": "ping"},
            {"id": 3, "jsonrpc": "2.0", "method": "tools/list"},
            {"id": 4, "jsonrpc": "2.0", "method": "resources/list"},
            {"id": 5, "jsonrpc": "2.0", "method": "resources/read", "params": {"uri": "vl://status"}},
            {
                "id": 6,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {
                    "arguments": {"kind": "auto", "payload": {"cells": 127, "rule": 90, "steps": 10**12}},
                    "name": "vl_route_task",
                },
            },
            # Negative control: CERTIFIED_GROUND claim WITHOUT receipt_digest MUST be refused (`isError: true`)!
            {
                "id": 7,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {
                    "arguments": {
                        "agent_id": "mcp-rogue",
                        "epistemic_status": "certified_ground",
                        "topic": "math.pi",
                        "value": 3,
                    },
                    "name": "vl_vi_publish_claim",
                },
            },
            # Publish 3 honest + 1 Byzantine claim over MCP and run sheaf consensus + standalone audit over MCP!
            {
                "id": 8,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"arguments": {"agent_id": "mcp-a1", "topic": "ans.42", "value": 42}, "name": "vl_vi_publish_claim"},
            },
            {
                "id": 9,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"arguments": {"agent_id": "mcp-a2", "topic": "ans.42", "value": 42}, "name": "vl_vi_publish_claim"},
            },
            {
                "id": 10,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"arguments": {"agent_id": "mcp-a3", "topic": "ans.42", "value": 42}, "name": "vl_vi_publish_claim"},
            },
            {
                "id": 11,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"arguments": {"agent_id": "mcp-byz", "topic": "ans.42", "value": 999}, "name": "vl_vi_publish_claim"},
            },
            {
                "id": 12,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"arguments": {"topic": "ans.42"}, "name": "vl_vi_consensus_audit"},
            },
            {"id": 13, "jsonrpc": "2.0", "method": "nonexistent/method"},
        ]
        stdin_blob = "\n".join(json.dumps(m) for m in mcp_messages) + "\n{broken json\n"
        proc = subprocess.run(
            [sys.executable, "-W", "error::RuntimeWarning", "-W", "error::SyntaxWarning", "-m", "vl", "mcp", "--daemon-url", base_url],
            input=stdin_blob,
            capture_output=True,
            text=True,
            check=True,
            env=env,
            timeout=30,
        )
        lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        # Notification `notifications/initialized` emits NO response -> 13 requests + 1 broken JSON = 14 responses
        assert len(lines) == 14
        by_id = {m["id"]: m for m in lines if m["id"] is not None}
        assert by_id[1]["result"]["protocolVersion"] == "2024-11-05"
        assert by_id[2]["result"] == {}
        assert len(by_id[3]["result"]["tools"]) >= 9
        assert len(by_id[4]["result"]["resources"]) == 3
        assert json.loads(by_id[5]["result"]["contents"][0]["text"])["status"] == "OK"
        assert by_id[6]["result"]["structuredContent"]["lift_applied"] is True
        assert by_id[7]["result"]["isError"] is True  # Refused uncertified certified_ground claim!
        consensus_out = by_id[12]["result"]["structuredContent"]
        assert consensus_out["decision"] == "CONSENSUS_CERTIFIED_WITH_QUARANTINE"
        assert consensus_out["consensus_value"] == 42
        assert consensus_out["quarantined_agents"] == ["mcp-byz"]
        assert by_id[13]["error"]["code"] == -32601
        parse_errs = [m for m in lines if m["id"] is None]
        assert len(parse_errs) == 1 and parse_errs[0]["error"]["code"] == -32700

        # Audit MCP-emitted consensus bundle via BOTH zero-import auditors!
        py_aud, js_aud = _audit_both_languages(consensus_out, tmp_path, "mcp_consensus")
        assert py_aud["status"] == "PASS" and js_aud["status"] == "PASS"
        assert py_aud["bundle_digest"] == js_aud["bundle_digest"]
    finally:
        srv.stop()


def test_cuda_resident_fp32_int8_weights_and_streaming_dense_moe_inference(tmp_path: Path) -> None:
    rng = np.random.default_rng(73)

    # 1. CUDA VRAM-resident FP32 & per-row INT8 linear kernels + exact Cauchy-Schwarz error verification
    if CUDA_BRIDGE.supports_resident_weights:
        w = (rng.standard_normal((128, 64)) * 0.1).astype(np.float32)
        hf, n_out, _ = CUDA_BRIDGE.upload_weight_f32(w)
        hi, _, _, frob_err, row_l2_err = CUDA_BRIDGE.upload_weight_i8(w)
        try:
            for m_rows in (1, 3, 12):  # Covers BOTH warp-GEMV (M<=4) AND 16x16 tiled GEMM (M>4)!
                x = (rng.standard_normal((m_rows, 64)) * 0.5).astype(np.float32)
                y_f32 = CUDA_BRIDGE.linear_resident(hf, n_out, x)
                y_i8 = CUDA_BRIDGE.linear_resident(hi, n_out, x)
                y_ref = x.astype(np.float64) @ w.astype(np.float64).T
                assert float(np.max(np.abs(y_f32.astype(np.float64) - y_ref))) <= 1e-5
                # Rigorous Cauchy-Schwarz check on EVERY output element!
                x_norms = np.linalg.norm(x.astype(np.float64), axis=1)[:, None]
                cs_bound = x_norms * row_l2_err[None, :] + 1e-4
                assert np.all(np.abs(y_i8.astype(np.float64) - y_ref) <= cs_bound)
            with pytest.raises(ValueError):
                CUDA_BRIDGE.upload_weight_f32(np.array([[np.nan, 1.0]], dtype=np.float32))
        finally:
            CUDA_BRIDGE.free_weight(hf)
            CUDA_BRIDGE.free_weight(hi)
        # Freed handle MUST be rejected!
        with pytest.raises(ValueError):
            CUDA_BRIDGE.linear_resident(hf, n_out, np.ones((1, 64), dtype=np.float32))

    # 2. Synthetic 3-layer BF16 dense transformer backed by DiskPageSpace:
    #    - Row-sliced embeddings (< 15% of embed table)
    #    - Adaptive Precision (`CERTIFIED_TOP1_INVARIANT` & `AMBIGUOUS_MARGIN_ESCALATE`) audited by audit.py & audit.mjs
    #    - Certified Early Exit with deferred KV synchronization
    #    - 0-byte network reuse on second cold session!
    cfg, blob = _build_synthetic_dense_model(seed=17, n_layers=3, hidden=32, inter=64, vocab=48)
    cfg_bytes = json.dumps(cfg).encode("utf-8")

    def _file_fetch(fn: str) -> bytes:
        if fn == "config.json":
            return cfg_bytes
        raise FileNotFoundError(fn)

    def _shard_fetch(shard: str, lo: int, hi: int) -> tuple[bytes, int | None]:
        assert shard == "model.safetensors"
        return blob[lo:hi], len(blob)

    ps = DiskPageSpace(tmp_path / "dense_ps")
    mem1 = ShardedSafetensorsRangeMemory("offline/synth-dense", page_space=ps, file_fetcher=_file_fetch, shard_range_fetcher=_shard_fetch)
    rows_arr, rows_meta = mem1.fetch_tensor_rows("model.embed_tokens.weight", [1, 5, 5, 9])
    assert rows_arr.shape == (4, 32) and rows_meta["unique_rows_fetched"] == 3
    assert rows_meta["bytes_sliced"] < rows_meta["full_tensor_bytes"] * 0.15

    with StreamingTransformerEngine(mem1, use_cuda=CUDA_BRIDGE.supports_resident_weights) as eng1:
        out_f32 = eng1.generate_dense("hello", max_new_tokens=4, adaptive_precision=False)
        out_adapt = eng1.generate_dense("hello", max_new_tokens=4, adaptive_precision=True)
        # Adaptive precision MUST produce the EXACT same argmax tokens as full FP32 (certified OR escalated)!
        assert out_adapt["generated_token_ids"] == out_f32["generated_token_ids"]
        assert out_adapt["sample_precision_bundle"] is not None
        py_p, js_p = _audit_both_languages(out_adapt["sample_precision_bundle"], tmp_path, "prec_ok")
        assert py_p["status"] == "PASS" and js_p["status"] == "PASS"
        _assert_both_reject(
            {**out_adapt["sample_precision_bundle"], "certified_invariant": not out_adapt["sample_precision_bundle"]["certified_invariant"]},
            tmp_path,
            "prec_bad",
        )

        # Certified Early Exit with tiny explicit eps -> proves deferred KV sync runs cleanly across steps!
        out_ee = eng1.generate_dense(
            "hello", max_new_tokens=3, adaptive_precision=False, early_exit=True, early_exit_layer=1, early_exit_residual_eps=Fraction(1, 10**6)
        )
        assert out_ee["status"] == "PASS" and len(out_ee["generated_token_ids"]) == 3

    # Prove standalone PrecisionEnclosureBundle distinguishes wide-gap (CERTIFIED) vs tight-gap (ESCALATE)
    w_head = np.eye(8, dtype=np.float32)
    b_cert = build_precision_enclosure_bundle(
        trajectory_id="t.wide",
        approx_logits=np.array([10.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        lm_head_weight=w_head,
        initial_eps=Fraction(1, 100),
        layer_steps=[PrecisionStep("L0", Fraction(11, 10), Fraction(1, 1000))],
    )
    assert b_cert["certified_invariant"] is True and b_cert["decision"] == "CERTIFIED_TOP1_INVARIANT"
    py_c, js_c = _audit_both_languages(b_cert, tmp_path, "prec_wide")
    assert py_c["certified_invariant"] is True and js_c["certified_invariant"] is True

    b_esc = build_precision_enclosure_bundle(
        trajectory_id="t.tight",
        approx_logits=np.array([5.0, 4.99, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        lm_head_weight=w_head,
        initial_eps=Fraction(1, 10),
        layer_steps=[PrecisionStep("L0", Fraction(1, 1), Fraction(1, 100))],
    )
    assert b_esc["certified_invariant"] is False and b_esc["decision"] == "AMBIGUOUS_MARGIN_ESCALATE"
    py_e, js_e = _audit_both_languages(b_esc, tmp_path, "prec_tight")
    assert py_e["certified_invariant"] is False and js_e["certified_invariant"] is False

    # Session 2 on SAME DiskPageSpace MUST fetch 0 network bytes!
    def _forbid_network(*args: object) -> object:
        raise AssertionError("Network should NOT be touched on warm DiskPageSpace replay!")

    mem2 = ShardedSafetensorsRangeMemory("offline/synth-dense", page_space=ps, file_fetcher=_forbid_network, shard_range_fetcher=_forbid_network)  # type: ignore[arg-type]
    with StreamingTransformerEngine(mem2, use_cuda=CUDA_BRIDGE.supports_resident_weights) as eng2:
        out2 = eng2.generate_dense("hello", max_new_tokens=4, adaptive_precision=True)
    assert out2["generated_token_ids"] == out_f32["generated_token_ids"]
    assert out2["range_memory_stats"]["network_bytes_fetched"] == 0
    assert out2["range_memory_stats"]["disk_cas_hits"] > 0

    # 3. Synthetic 2-shard, 16-expert Top-2 MoE model: verify ONLY active experts streamed + f64 parity + 0-byte reload!
    h_moe, inter_moe, n_exp = 32, 48, 16
    moe_cfg = {
        "head_dim": 8,
        "hidden_size": h_moe,
        "model_type": "qwen3_moe",
        "moe_intermediate_size": inter_moe,
        "norm_topk_prob": True,
        "num_attention_heads": 4,
        "num_experts": n_exp,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 100000.0,
        "vocab_size": 32,
    }
    shard0_t: dict[str, np.ndarray] = {"model.embed_tokens.weight": (rng.standard_normal((32, h_moe)) * 0.2).astype(np.float32)}
    shard1_t: dict[str, np.ndarray] = {}
    for l_idx in range(2):
        tgt = shard0_t if l_idx == 0 else shard1_t
        p = f"model.layers.{l_idx}"
        tgt[f"{p}.input_layernorm.weight"] = np.ones(h_moe, dtype=np.float32)
        tgt[f"{p}.post_attention_layernorm.weight"] = np.ones(h_moe, dtype=np.float32)
        tgt[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((h_moe, h_moe)) * 0.08).astype(np.float32)
        tgt[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((h_moe // 2, h_moe)) * 0.08).astype(np.float32)
        tgt[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((h_moe // 2, h_moe)) * 0.08).astype(np.float32)
        tgt[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((h_moe, h_moe)) * 0.08).astype(np.float32)
        tgt[f"{p}.self_attn.q_norm.weight"] = np.ones(8, dtype=np.float32)
        tgt[f"{p}.self_attn.k_norm.weight"] = np.ones(8, dtype=np.float32)
        tgt[f"{p}.mlp.gate.weight"] = (rng.standard_normal((n_exp, h_moe)) * 0.3).astype(np.float32)
        for e in range(n_exp):
            tgt[f"{p}.mlp.experts.{e}.gate_proj.weight"] = (rng.standard_normal((inter_moe, h_moe)) * 0.08).astype(np.float32)
            tgt[f"{p}.mlp.experts.{e}.up_proj.weight"] = (rng.standard_normal((inter_moe, h_moe)) * 0.08).astype(np.float32)
            tgt[f"{p}.mlp.experts.{e}.down_proj.weight"] = (rng.standard_normal((h_moe, inter_moe)) * 0.08).astype(np.float32)
    s0_bytes = _pack_bf16_safetensors(shard0_t)
    s1_bytes = _pack_bf16_safetensors(shard1_t)
    wmap = {k: "model-00001-of-00002.safetensors" for k in shard0_t}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in shard1_t})
    idx_bytes = json.dumps({"metadata": {"total_size": len(s0_bytes) + len(s1_bytes)}, "weight_map": wmap}).encode("utf-8")
    moe_cfg_bytes = json.dumps(moe_cfg).encode("utf-8")

    def _moe_file(fn: str) -> bytes:
        if fn == "config.json":
            return moe_cfg_bytes
        if fn == "model.safetensors.index.json":
            return idx_bytes
        raise FileNotFoundError(fn)

    def _moe_shard(shard: str, lo: int, hi: int) -> tuple[bytes, int | None]:
        src = s0_bytes if shard == "model-00001-of-00002.safetensors" else s1_bytes
        return src[lo:hi], len(src)

    ps_moe = DiskPageSpace(tmp_path / "moe_ps")
    mem_moe = ShardedSafetensorsRangeMemory("offline/synth-moe", page_space=ps_moe, file_fetcher=_moe_file, shard_range_fetcher=_moe_shard)
    with StreamingTransformerEngine(mem_moe, use_cuda=CUDA_BRIDGE.supports_resident_weights) as eng_moe:
        moe_res = eng_moe.run_sparse_moe_layers("ab", n_layers=2)
    assert moe_res["status"] == "PASS"
    assert moe_res["experts_fetched_fraction"] <= 0.35  # Majority of 16 experts NEVER fetched!
    assert moe_res["layer0_moe_f64_max_diff"] is not None and moe_res["layer0_moe_f64_max_diff"] <= 1e-5

    # Warm replay fetches 0 network bytes!
    mem_moe2 = ShardedSafetensorsRangeMemory("offline/synth-moe", page_space=ps_moe, file_fetcher=_forbid_network, shard_range_fetcher=_forbid_network)  # type: ignore[arg-type]
    with StreamingTransformerEngine(mem_moe2, use_cuda=CUDA_BRIDGE.supports_resident_weights) as eng_moe2:
        moe_res2 = eng_moe2.run_sparse_moe_layers("ab", n_layers=2)
    assert moe_res2["range_memory_stats"]["network_bytes_fetched"] == 0
    assert moe_res2["layers"] == moe_res["layers"]


def test_vi_cognitive_substrate_sheaf_consensus_cross_language_audit_and_cka(tmp_path: Path) -> None:
    rt = VLDaemonRuntime(tmp_path / "vi_rt")

    # 1. Connect a LocalModelVIAgent running our synthetic 3-layer model directly into CognitiveSubstrate!
    cfg, blob = _build_synthetic_dense_model(seed=23, n_layers=2, hidden=32, inter=64, vocab=48)
    cfg_bytes = json.dumps(cfg).encode("utf-8")
    mem = ShardedSafetensorsRangeMemory(
        "offline/local-vi-model",
        page_space=rt.page_space,
        file_fetcher=lambda fn: cfg_bytes if fn == "config.json" else (_ for _ in ()).throw(FileNotFoundError(fn)),
        shard_range_fetcher=lambda sh, lo, hi: (blob[lo:hi], len(blob)),
    )
    with StreamingTransformerEngine(mem, use_cuda=False) as eng:
        model_agent = LocalModelVIAgent("vi-local-model", eng, rt.vi)
        pub_m = model_agent.infer_and_publish_claim(
            topic="route.verdict",
            prompt="hello",
            max_new_tokens=2,
            value_extractor=lambda _inf: "ALLOW",
        )
    assert pub_m["published"]["lane"] == "certified"

    # 2. Register 3 more agents with explicit Ed25519 keys
    k_sym = Ed25519Keypair.from_seed(bytes(range(1, 33)))
    k_mcp = Ed25519Keypair.from_seed(bytes(range(33, 65)))
    k_byz = Ed25519Keypair.from_seed(bytes(range(65, 97)))
    rt.vi.register_agent("vi-symbolic", agent_kind="symbolic_router", public_key_hex=k_sym.public_key_hex)
    rt.vi.register_agent("vi-mcp", agent_kind="mcp_external", public_key_hex=k_mcp.public_key_hex)
    rt.vi.register_agent("vi-byz", agent_kind="mcp_external", public_key_hex=k_byz.public_key_hex)

    # Negative controls: forged signature, dangling parent DAG digest, missing page_ref, unreceipted certified claim
    good_sym = build_signed_vi_claim(
        agent_id="vi-symbolic",
        keypair=k_sym,
        topic="route.verdict",
        value="ALLOW",
        epistemic_status=EpistemicStatus.OBSERVED,
        parent_claim_digests=(pub_m["published"]["claim_digest"],),
    )
    forged = {**good_sym, "value": "TAMPERED"}
    with pytest.raises(AuthorityRefusedError):
        rt.vi.publish_claim(forged)
    dangling = build_signed_vi_claim(
        agent_id="vi-symbolic", keypair=k_sym, topic="route.verdict", value="ALLOW", parent_claim_digests=("0" * 64,)
    )
    with pytest.raises(AuthorityRefusedError):
        rt.vi.publish_claim(dangling)
    missing_page = build_signed_vi_claim(
        agent_id="vi-symbolic", keypair=k_sym, topic="route.verdict", value="ALLOW", page_refs=("f" * 64,)
    )
    with pytest.raises(AuthorityRefusedError):
        rt.vi.publish_claim(missing_page)

    # Publish honest + Byzantine claims
    rec_sym = rt.vi.publish_claim(good_sym)
    assert rec_sym["lane"] == "hypothesis" and rec_sym["memory_digest"] is None
    rt.vi.publish_claim(build_signed_vi_claim(agent_id="vi-mcp", keypair=k_mcp, topic="route.verdict", value="ALLOW"))
    rt.vi.publish_claim(build_signed_vi_claim(agent_id="vi-byz", keypair=k_byz, topic="route.verdict", value="DENY"))

    # Tie topic (2 vs 2) MUST refuse to guess (`REFUSED_NO_QUORUM`)!
    rt.vi.publish_claim(build_signed_vi_claim(agent_id="vi-symbolic", keypair=k_sym, topic="tie.topic", value="X"))
    rt.vi.publish_claim(build_signed_vi_claim(agent_id="vi-mcp", keypair=k_mcp, topic="tie.topic", value="Y"))
    tie_res = rt.vi.audit_consensus_round("tie.topic")
    assert tie_res["decision"] == "REFUSED_NO_QUORUM" and rt.cas_register.epoch == 0

    # 3-honest vs 1-Byzantine consensus -> quarantines `vi-byz` & advances CAS epoch!
    cons = rt.vi.audit_consensus_round("route.verdict")
    assert cons["decision"] == "CONSENSUS_CERTIFIED_WITH_QUARANTINE"
    assert cons["consensus_value"] == "ALLOW"
    assert cons["quarantined_agents"] == ["vi-byz"]
    assert rt.cas_register.epoch == 1

    # Quarantined agent MUST be refused on future publications (even across a fresh daemon reload)!
    rt_reloaded = VLDaemonRuntime(tmp_path / "vi_rt")
    assert "vi-byz" in rt_reloaded.vi.quarantined_agents
    with pytest.raises(AuthorityRefusedError):
        rt_reloaded.vi.publish_claim(
            build_signed_vi_claim(agent_id="vi-byz", keypair=k_byz, topic="new.topic", value="SNEAK")
        )

    # Standalone zero-import verification via BOTH audit.py AND audit.mjs + tamper rejection!
    py_c, js_c = _audit_both_languages(cons, tmp_path, "vi_consensus_ok")
    assert py_c["status"] == "PASS" and js_c["status"] == "PASS"
    assert py_c["agents_verified"] == 4 and js_c["agents_verified"] == 4
    tampered_claims = list(cons["claims"])
    tampered_claims[0] = {**tampered_claims[0], "signature_hex": "00" * 64}
    _assert_both_reject({**cons, "claims": tampered_claims}, tmp_path, "vi_consensus_bad_sig")

    # 3. Cross-model basis-invariant Linear CKA (d_A = 32 != d_B = 96, structured geometry + permutation null!)
    rng = np.random.default_rng(99)
    # Build non-isotropic clustered representation (2 distinct semantic clusters of 4 statements each)
    c1 = rng.standard_normal(32) * 3.0
    c2 = rng.standard_normal(32) * 3.0
    h_a = np.vstack([c1 + rng.standard_normal((4, 32)) * 0.25, c2 + rng.standard_normal((4, 32)) * 0.25])
    # Embed h_a isometrically into R^96 via random orthogonal columns Q (Q^T Q = I_32)
    q_mat, _ = np.linalg.qr(rng.standard_normal((96, 32)))
    h_b_aligned = h_a @ q_mat.T
    # Independent structured representation with DIFFERENT cluster geometry
    d1, d2 = rng.standard_normal(96) * 3.0, rng.standard_normal(96) * 3.0
    h_b_unaligned = np.vstack(
        [(d1 if i % 2 == 0 else d2) + rng.standard_normal(96) * 0.25 for i in range(8)]
    )

    sk_a = CenteredGramRelationalSketch.from_hidden_states("model-d32", h_a.tolist())
    sk_b_ok = CenteredGramRelationalSketch.from_hidden_states("model-d96-aligned", h_b_aligned.tolist())
    sk_b_rand = CenteredGramRelationalSketch.from_hidden_states("model-d96-unaligned", h_b_unaligned.tolist())

    rep_aligned = compare_relational_sketches(sk_a, sk_b_ok, num_permutations=32)
    rep_unaligned = compare_relational_sketches(sk_a, sk_b_rand, num_permutations=32)
    assert rep_aligned["linear_cka"] > 0.9999 and rep_aligned["exceeds_permutation_null"] is True
    assert rep_unaligned["exceeds_permutation_null"] is False
    assert rep_unaligned["linear_cka"] < 0.5


def test_phase8_hardening_adversarial_concurrency_cuda_and_auditors(tmp_path: Path) -> None:
    """Regression suite covering CUDA DMA stream sync & (K,N) bounds, cross-language auditor
    forgery defenses, EffectLedger/HTTP concurrency, Higham FP32 precision soundness,
    WASM uint64 sign handling, VLRouter budget/validation gates, and CognitiveSubstrate integrity."""

    # 1. CUDA Stream-0 vs NonBlocking DMA race + (K, N) bounds check + concurrent GPU stress
    if CUDA_BRIDGE.supports_resident_weights:
        rng = np.random.default_rng(2026)
        for _ in range(10):
            w_big = (rng.standard_normal((128, 4096)) * 0.5).astype(np.float32)  # 2 MiB VRAM upload
            x_big = (rng.standard_normal((1, 4096)) * 1.0).astype(np.float32)
            hf, n_out, _ = CUDA_BRIDGE.upload_weight_f32(w_big)
            y_f32 = CUDA_BRIDGE.linear_resident(hf, n_out, x_big)[0]
            hi, _, _, _, row_err = CUDA_BRIDGE.upload_weight_i8(w_big)
            y_i8 = CUDA_BRIDGE.linear_resident(hi, n_out, x_big)[0]
            CUDA_BRIDGE.free_weight(hf)
            CUDA_BRIDGE.free_weight(hi)
            y_ref = (x_big.astype(np.float64) @ w_big.astype(np.float64).T)[0]
            assert float(np.max(np.abs(y_f32.astype(np.float64) - y_ref))) < 1e-3
            x_n = float(np.linalg.norm(x_big.astype(np.float64)))
            assert np.all(np.abs(y_i8.astype(np.float64) - y_ref) <= x_n * row_err + 1e-2)

        w_small = np.ones((4, 8), dtype=np.float32)
        hs, _, _ = CUDA_BRIDGE.upload_weight_f32(w_small)
        try:
            for bad_n, bad_x in (
                (4, np.ones((1, 16), dtype=np.float32)),
                (4, np.ones((1, 4), dtype=np.float32)),
                (2, np.ones((1, 8), dtype=np.float32)),
                (8, np.ones((1, 8), dtype=np.float32)),
            ):
                with pytest.raises(ValueError):
                    CUDA_BRIDGE.linear_resident(hs, bad_n, bad_x)
        finally:
            CUDA_BRIDGE.free_weight(hs)

        def _gpu_worker(tid: int) -> None:
            lrng = np.random.default_rng(500 + tid)
            for _ in range(5):
                wm = (lrng.standard_normal((64, 512)) * 0.2).astype(np.float32)
                xm = (lrng.standard_normal((2, 512)) * 0.5).astype(np.float32)
                hw, nw, _ = CUDA_BRIDGE.upload_weight_f32(wm)
                try:
                    ym = CUDA_BRIDGE.linear_resident(hw, nw, xm)
                finally:
                    CUDA_BRIDGE.free_weight(hw)
                ref = xm.astype(np.float64) @ wm.astype(np.float64).T
                assert float(np.max(np.abs(ym.astype(np.float64) - ref))) < 1e-4

        with ThreadPoolExecutor(max_workers=6) as pool:
            for fut in [pool.submit(_gpu_worker, i) for i in range(6)]:
                fut.result()

    # 2. Cross-language standalone auditor forgery resistance (audit.py & audit.mjs)
    rt = VLDaemonRuntime(tmp_path / "aud_rt")
    keys = [Ed25519Keypair.from_seed(bytes([i] * 32)) for i in range(1, 5)]
    for i, k in enumerate(keys):
        rt.vi.register_agent(f"a{i}", public_key_hex=k.public_key_hex)
    for i in range(3):
        rt.vi.publish_claim(build_signed_vi_claim(agent_id=f"a{i}", keypair=keys[i], topic="aud", value="Paris"))
    rt.vi.publish_claim(build_signed_vi_claim(agent_id="a3", keypair=keys[3], topic="aud", value="Atlantis"))
    cons = rt.vi.audit_consensus_round("aud")
    py_ok, js_ok = _audit_both_languages(cons, tmp_path, "hard_cons_ok")
    assert py_ok["status"] == "PASS" and js_ok["status"] == "PASS"

    def _resign(b: dict[str, object], q_cluster: Ed25519QuorumCluster) -> dict[str, object]:
        out = {k: v for k, v in b.items() if k != "bundle_digest"}
        m_dg = domain_digest(
            "vl.vi-consensus-manifest.v1",
            {
                "active_agents": out["active_agents"],
                "consensus_value": out["consensus_value"],
                "honest_agents": out["honest_agents"],
                "prev_state_digest": out["prev_state_digest"],
                "quarantined_agents": out["quarantined_agents"],
                "sheaf_consistent": out["sheaf_bundle"]["consistent"],  # type: ignore[index]
                "topic": out["topic"],
            },
        )
        out["consensus_manifest_digest"] = m_dg
        out["quorum_certificate"] = q_cluster.certify_slot(
            slot=int(out["cas_epoch"]),  # type: ignore[arg-type]
            term=1,
            proposer_id=q_cluster.member_ids[0],
            operation_id="forged",
            predecessor_manifest_digest=str(out["prev_state_digest"]),
            state_manifest_digest=m_dg,
        )
        out["bundle_digest"] = domain_digest("vl.vi-consensus.v1", out)
        return out

    def _q3(tag: str) -> Ed25519QuorumCluster:
        return Ed25519QuorumCluster(
            f"q3-{tag}", {f"v{i}": Ed25519Keypair.from_seed(bytes([30 + i] * 32)) for i in range(3)}
        )

    dummy_sheaf = CellularSheaf.scalar_graph(["x", "y"], [("e0", "x", "y", 1, 1)]).resolve({"e0": 0}).bundle
    q1 = Ed25519QuorumCluster("q1", {"solo": Ed25519Keypair.from_seed(b"Z" * 32)})

    _assert_both_reject(
        _resign({**cons, "honest_agents": ["a0", "a0", "a0"], "quarantined_agents": ["a1", "a2", "a3"]}, _q3("dup")),
        tmp_path,
        "cons_dup_honest",
    )
    _assert_both_reject(
        _resign({**cons, "consensus_value": "FORGED_VALUE"}, _q3("val")),
        tmp_path,
        "cons_forged_val",
    )
    _assert_both_reject(_resign(cons, q1), tmp_path, "cons_solo_quorum")
    _assert_both_reject(
        _resign({**cons, "sheaf_bundle": dummy_sheaf}, _q3("sheaf")),
        tmp_path,
        "cons_dummy_sheaf",
    )

    # Boolean type confusion on precision_enclosure & sheaf_bundle + leading-zero symplectic steps
    bad_pe = {
        "certified_invariant": "false",
        "certified_lower_margin": "1",
        "decision": "CERTIFIED_TOP1_INVARIANT",
        "initial_error_radius": "0",
        "observed_gap": "1",
        "rival_diff_norm_upper": "1",
        "rival_head_perturbation_upper": "0",
        "rival_token": 1,
        "schema": "vl.precision-enclosure.v1",
        "steps": [],
        "terminal_error_radius": "0",
        "top1_token": 0,
        "trajectory_id": "t",
    }
    bad_pe["bundle_digest"] = domain_digest("vl.precision-enclosure.v1", bad_pe)
    _assert_both_reject(bad_pe, tmp_path, "pe_str_bool")

    bad_sheaf = {k: v for k, v in dummy_sheaf.items() if k != "bundle_digest"}
    bad_sheaf["consistent"] = "true"
    bad_sheaf["bundle_digest"] = domain_digest("vl.sheaf-bundle.v1", bad_sheaf)
    _assert_both_reject(bad_sheaf, tmp_path, "sheaf_str_bool")

    r_sym0 = rt.route_task({"kind": "auto", "payload": {"p": 101, "pattern": [3, 7], "source": 4, "steps": 0}})
    bad_sym = {k: v for k, v in r_sym0["result"]["symplectic_receipt"].items() if k != "receipt_digest"}
    bad_sym["steps_decimal"] = "000"
    bad_sym["receipt_digest"] = domain_digest("vl.symplectic-ray.v1", bad_sym)
    _assert_both_reject(bad_sym, tmp_path, "sym_leading_zero")

    # 3. Higham-Cauchy-Schwarz FP32 precision soundness + index tamper refusal + empty prompt guard
    rng_h = np.random.default_rng(7)
    w_4k = (rng_h.standard_normal((4, 4096)) * 0.5).astype(np.float32)
    b_4k = build_precision_enclosure_bundle(
        trajectory_id="higham-4k",
        approx_logits=np.array([10.0003, 10.0, 0.0, 0.0], dtype=np.float32),
        lm_head_weight=w_4k,
        initial_eps=Fraction(0),
        hidden_l2_norm=100.0,
    )
    assert b_4k["certified_invariant"] is False
    py_h, js_h = _audit_both_languages(b_4k, tmp_path, "higham_4k")
    assert py_h["status"] == "PASS" and js_h["status"] == "PASS"

    ps_idx = DiskPageSpace(tmp_path / "ps_idx")
    cfg_idx = json.dumps({"hidden_size": 8, "num_attention_heads": 2, "num_hidden_layers": 1}).encode("utf-8")
    idx_raw = json.dumps({"weight_map": {"a": "s0.safetensors"}}).encode("utf-8")

    def _ff_idx(fn: str) -> bytes:
        if fn == "config.json":
            return cfg_idx
        if fn == "model.safetensors.index.json":
            return idx_raw
        raise FileNotFoundError(fn)

    ShardedSafetensorsRangeMemory("offline/idx-tamper", page_space=ps_idx, file_fetcher=_ff_idx)
    for dg in ps_idx.list_pages():
        if b"weight_map" in ps_idx.get_page(dg):
            ps_idx.corrupt_for_adversarial_test(dg, b"tampered-index")
    with pytest.raises(AuthorityRefusedError):
        ShardedSafetensorsRangeMemory("offline/idx-tamper", page_space=ps_idx, file_fetcher=_ff_idx)

    cfg_e, blob_e = _build_synthetic_dense_model(seed=5, n_layers=1, hidden=16, inter=32, vocab=16)
    cfg_eb = json.dumps(cfg_e).encode("utf-8")
    mem_e = ShardedSafetensorsRangeMemory(
        "offline/empty-prompt",
        page_space=DiskPageSpace(tmp_path / "ps_empty"),
        file_fetcher=lambda fn: cfg_eb if fn == "config.json" else (_ for _ in ()).throw(FileNotFoundError(fn)),
        shard_range_fetcher=lambda sh, lo, hi: (blob_e[lo:hi], len(blob_e)),
    )

    class _ZeroTok:
        def encode(self, text: str) -> object:
            class _R:
                ids: list[int] = []

            return _R()

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return ""

    with StreamingTransformerEngine(mem_e, use_cuda=False) as eng_e:
        eng_e.tokenizer = SimpleBpeTokenizer(hf_tokenizer=_ZeroTok(), vocab_size=16)
        with pytest.raises(IntelligenceError):
            eng_e.generate_dense("", max_new_tokens=2, adaptive_precision=False)

    # 4. VLRouter hardening: WASM bit-63 uint64, cost_ceiling enforcement, validation, no duplicate ledger rows
    wasm_path = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
    if wasm_path.is_file():
        m63 = (1 << 63) + 101
        x63 = (1 << 63) + 50
        rw = rt.route_task(
            {"kind": "auto", "payload": {"a": 1, "c": 1, "modulus": m63, "steps": 5, "wasm_op": "lcg_jump", "x0": x63}}
        )
        assert rw["result"]["value"] == x63 + 5

    with pytest.raises(AuthorityRefusedError):
        rt.route_task(
            {
                "cost_ceiling": {"compute_ops": 0.0001},
                "kind": "tensor_op",
                "payload": {"a": [[1.0, 2.0]], "b": [[3.0], [4.0]], "tensor_op": "matmul"},
            }
        )
    for bad_tp in (
        {"a": [1.0, 2.0], "b": [3.0, 4.0], "tensor_op": "matmul"},
        {"a": [[float("nan"), 1.0]], "b": [[1.0], [1.0]], "tensor_op": "matmul"},
        {"eps": 0.0, "tensor_op": "rms_norm", "weight": [1.0, 1.0], "x": [[1.0, 2.0]]},
    ):
        with pytest.raises((VLRouterError, CanonicalError)):
            rt.route_task({"kind": "tensor_op", "payload": bad_tp})
    with pytest.raises(VLRouterError):
        rt.route_task({"kind": "auto", "payload": {"initial_bits": [], "rule": 30, "steps": 1}})
    r_gf2_huge = rt.route_task(
        {"kind": "auto", "payload": {"cycles": 10**9, "input_hex": "00" * 8, "ops": [{"arg": 1, "dst": 0, "op": "add_const"}], "size_bytes": 8}}
    )
    assert r_gf2_huge["hypervisor_decision"] == "REFUSE"

    led_path = tmp_path / "aud_rt" / "memory" / "structural_memory.jsonl"
    n_before = len(led_path.read_text(encoding="utf-8").splitlines()) if led_path.exists() else 0
    for _ in range(5):
        rt.route_task({"kind": "auto", "payload": {"f_next": [1, 2, 0], "state0": 0, "steps": 10}})
    assert len(led_path.read_text(encoding="utf-8").splitlines()) - n_before == 1

    # 5. CognitiveSubstrate state-integrity: no keypair leak on refused register + ghost agent refused on reload
    rt.vi.register_agent("ext-alice", public_key_hex=keys[0].public_key_hex)
    with pytest.raises(AuthorityRefusedError):
        rt.vi.register_agent("ext-alice", seed_bytes=b"B" * 32)
    assert rt.vi.get_local_keypair("ext-alice") is None

    ghost_kp = Ed25519Keypair.from_seed(b"G" * 32)
    ghost_cl = build_signed_vi_claim(agent_id="ghost-unregistered", keypair=ghost_kp, topic="t-ghost", value="X")
    with (tmp_path / "aud_rt" / "vi" / "vi_claims.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {"claim": ghost_cl, "claim_digest": ghost_cl["claim_digest"], "claim_pages": [], "lane": "hypothesis", "memory_digest": None}
            )
            + "\n"
        )
    with pytest.raises(AuthorityRefusedError):
        VLDaemonRuntime(tmp_path / "aud_rt")

    # 6. 12-thread EffectLedger + 12-thread VLDaemonHTTPServer concurrency + HTTP/MCP adversarial fuzzing
    wal_led = EffectLedger(tmp_path / "conc_wal.jsonl")

    def _wal_worker(tid: int) -> None:
        for j in range(15):
            wal_led.execute_idempotent(f"op-{tid}-{j}", {"j": j, "tid": tid}, lambda: {"ok": True})

    with ThreadPoolExecutor(max_workers=12) as pool:
        for fut in [pool.submit(_wal_worker, i) for i in range(12)]:
            fut.result()
    assert len(EffectLedger(tmp_path / "conc_wal.jsonl")._committed) == 12 * 15

    rt_conc = VLDaemonRuntime(tmp_path / "conc_rt")
    srv = VLDaemonHTTPServer(rt_conc, host="127.0.0.1", port=0)
    url = srv.start_background()
    try:
        # Malformed Content-Length and chunked Transfer-Encoding -> HTTP 400
        for hdrs in ({"Content-Length": "-5"}, {"Content-Length": "abc"}, {"Transfer-Encoding": "chunked"}):
            conn = http.client.HTTPConnection("127.0.0.1", srv.bound_port, timeout=5)
            conn.request("POST", "/v1/route", body=b"", headers=hdrs)
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
            assert resp.status == 400

        # URL-encoded topic with spaces & slashes
        rt_conc.publish_vi_claim({"agent_id": "sp1", "topic": "a/b c", "value": 7})
        got_sp = VLDaemonClient(url).get_vi_topic_claims("a/b c")
        assert len(got_sp["claims"]) == 1

        # MCP strict JSON fuzzing (NaN, duplicate keys, depth > 32 -> -32700)
        mcp = VLMcpServer(rt_conc)
        deep = "[" * 64 + "1" + "]" * 64
        buf_in = io.StringIO(
            '{"id":1,"jsonrpc":"2.0","method":"ping","params":{"x":NaN}}\n'
            '{"id":2,"id":3,"jsonrpc":"2.0","method":"ping"}\n'
            f'{{"id":4,"jsonrpc":"2.0","method":"ping","params":{{"x":{deep}}}}}\n'
        )
        buf_out = io.StringIO()
        mcp.serve_stdio(stdin=buf_in, stdout=buf_out)
        resps = [json.loads(ln) for ln in buf_out.getvalue().splitlines() if ln.strip()]
        assert len(resps) == 3 and all(r["error"]["code"] == -32700 for r in resps)

        # 12-thread concurrent HTTP route + publish + consensus stress
        for i in range(4):
            rt_conc.publish_vi_claim({"agent_id": f"vote-{i}", "topic": "conc-topic", "value": "OK"})

        def _http_worker(tid: int) -> None:
            cl = VLDaemonClient(url, timeout_seconds=30.0)
            r_ca = cl.route_task({"kind": "auto", "payload": {"cells": 61, "rule": 90, "steps": 100 + tid}})
            assert r_ca["lift_applied"] is True
            cl.publish_vi_claim({"agent_id": f"w-{tid}", "topic": f"wt-{tid}", "value": tid})
            r_cons = cl.audit_vi_consensus({"topic": "conc-topic"})
            assert r_cons["decision"] == "CONSENSUS_CERTIFIED"

        with ThreadPoolExecutor(max_workers=12) as pool:
            for fut in [pool.submit(_http_worker, i) for i in range(12)]:
                fut.result()
        assert rt_conc.cas_register.epoch == 12
        rt_conc_reload = VLDaemonRuntime(tmp_path / "conc_rt")
        assert rt_conc_reload.cas_register.epoch == 12
        assert rt_conc_reload.vi.stats()["consensus_rounds"] == 12
    finally:
        srv.stop()


def test_workspace_salt_key_isolation_and_persistence(tmp_path: Path) -> None:
    """Verify per-workspace random 32-byte salt isolates Ed25519 quorum & managed agent keys
    across distinct workspaces while remaining deterministic across restarts of the SAME workspace."""
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    rt_a = VLDaemonRuntime(ws_a)
    rt_b = VLDaemonRuntime(ws_b)

    # Both CognitiveSubstrate dirs share identical basename ("vi"), yet salts & keys MUST differ!
    salt_a_path = ws_a / "vi" / ".workspace_salt"
    salt_b_path = ws_b / "vi" / ".workspace_salt"
    assert salt_a_path.is_file() and salt_b_path.is_file()
    salt_a = salt_a_path.read_bytes()
    salt_b = salt_b_path.read_bytes()
    assert len(salt_a) == 32 and len(salt_b) == 32 and salt_a != salt_b
    if os.name != "nt":
        assert (salt_a_path.stat().st_mode & 0o777) == 0o600
        assert (salt_b_path.stat().st_mode & 0o777) == 0o600

    # Validator quorum keys MUST differ across distinct workspaces
    assert rt_a.vi.quorum.public_keys != rt_b.vi.quorum.public_keys
    for vid in rt_a.vi.quorum.member_ids:
        assert rt_a.vi.quorum.public_keys[vid] != rt_b.vi.quorum.public_keys[vid]

    # Daemon-managed agent keys for the SAME agent_id MUST differ across distinct workspaces
    ident_a, kp_a = rt_a.vi.register_agent("shared-agent")
    ident_b, kp_b = rt_b.vi.register_agent("shared-agent")
    assert kp_a is not None and kp_b is not None
    assert ident_a.public_key_hex != ident_b.public_key_hex

    # Secret salt MUST NOT leak in status or agent listings
    salt_a_hex = salt_a.hex()
    assert salt_a_hex not in json.dumps(rt_a.status())
    assert salt_a_hex not in json.dumps(rt_a.list_vi_agents())

    # Reloading the SAME workspace MUST preserve identical validator & agent keys
    rt_a.publish_vi_claim({"agent_id": "shared-agent", "topic": "persist.salt", "value": "before-restart"})
    rt_a_reload = VLDaemonRuntime(ws_a)
    assert rt_a_reload.vi.quorum.public_keys == rt_a.vi.quorum.public_keys
    ident_a2, kp_a2 = rt_a_reload.vi.register_agent("shared-agent")
    assert kp_a2 is not None and ident_a2.public_key_hex == ident_a.public_key_hex
    rt_a_reload.publish_vi_claim({"agent_id": "shared-agent", "topic": "persist.salt", "value": "after-restart"})
    assert len(rt_a_reload.vi.get_topic_claims("persist.salt")) == 2

    # Corrupted/truncated or deleted .workspace_salt in an existing workspace MUST fail closed
    ws_corrupt = tmp_path / "ws_corrupt"
    rt_corrupt = VLDaemonRuntime(ws_corrupt)
    rt_corrupt.vi.register_agent("existing-agent")
    (ws_corrupt / "vi" / ".workspace_salt").write_bytes(b"short-salt")
    with pytest.raises(AuthorityRefusedError):
        VLDaemonRuntime(ws_corrupt)
    (ws_corrupt / "vi" / ".workspace_salt").unlink()
    with pytest.raises(AuthorityRefusedError):
        VLDaemonRuntime(ws_corrupt)

    # Deleted .workspace_salt when ONLY vi_quarantine.json exists MUST also fail closed
    ws_qonly = tmp_path / "ws_qonly"
    VLDaemonRuntime(ws_qonly)
    (ws_qonly / "vi" / "vi_quarantine.json").write_text('{"quarantined_agents":["bad-peer"]}\n', encoding="utf-8")
    (ws_qonly / "vi" / ".workspace_salt").unlink()
    with pytest.raises(AuthorityRefusedError):
        VLDaemonRuntime(ws_qonly)

    # Non-regular directory or POSIX symlink at .workspace_salt MUST fail closed with AuthorityRefusedError
    ws_saltdir = tmp_path / "ws_saltdir"
    (ws_saltdir / "vi" / ".workspace_salt").mkdir(parents=True)
    with pytest.raises(AuthorityRefusedError):
        VLDaemonRuntime(ws_saltdir)
    if os.name != "nt":
        ws_sym = tmp_path / "ws_sym"
        (ws_sym / "vi").mkdir(parents=True)
        os.symlink(salt_a_path, ws_sym / "vi" / ".workspace_salt")
        with pytest.raises(AuthorityRefusedError):
            VLDaemonRuntime(ws_sym)


def test_http_bearer_auth_and_non_loopback_bind_guard(tmp_path: Path) -> None:
    """Verify non-loopback bind refusal without auth_token and constant-time Bearer enforcement."""
    rt = VLDaemonRuntime(tmp_path / "auth_rt")

    # 1. Non-loopback hosts MUST be refused unless auth_token is configured
    for bad_host in ("0.0.0.0", "::", "", "192.168.1.50", "10.0.0.1", "example.com"):
        with pytest.raises(AuthorityRefusedError):
            VLDaemonHTTPServer(rt, host=bad_host, port=0)
    with pytest.raises(ValueError):
        VLDaemonHTTPServer(rt, host=None, port=0)  # type: ignore[arg-type]

    # Empty, whitespace-padded, control-char, header-injecting, or non-ASCII tokens MUST be rejected
    for bad_tok in (
        "",
        "   ",
        "secret ",
        " secret",
        "sec\tret",
        "sec\x00ret",
        "tok\r\nX-Inject: 1",
        "tok\nnext",
        "secr\xe9t",
        "secret-\U0001f511",
    ):
        with pytest.raises(ValueError):
            VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=bad_tok)
        with pytest.raises(ValueError):
            VLDaemonClient("http://127.0.0.1:7331", auth_token=bad_tok)

    # Explicit auth_token permits constructing a non-loopback server, and mutating token away still fails bind()
    non_lb = VLDaemonHTTPServer(rt, host="0.0.0.0", port=0, auth_token="non-loopback-secret")
    non_lb.auth_token = None
    with pytest.raises(AuthorityRefusedError):
        non_lb.bind()

    # Loopback `localhost` and IPv6 `::1` bind & round-trip cleanly (including bracketed IPv6 URL)
    lb_srv = VLDaemonHTTPServer(rt, host="localhost", port=0)
    try:
        lb_url = lb_srv.start_background()
        assert VLDaemonClient(lb_url).status()["status"] == "OK"
    finally:
        lb_srv.stop()

    if socket.has_ipv6:
        v6_srv = VLDaemonHTTPServer(rt, host="::1", port=0, auth_token="v6-loopback-secret")
        try:
            v6_url = v6_srv.start_background()
            assert v6_url.startswith("http://[::1]:")
            with pytest.raises(AuthorityRefusedError):
                VLDaemonClient(v6_url).status()
            assert VLDaemonClient(v6_url, auth_token="v6-loopback-secret").status()["status"] == "OK"
        finally:
            v6_srv.stop()

    # CLI `vl daemon --host 0.0.0.0` without token MUST refuse to start
    env_no_tok = {k: v for k, v in os.environ.items() if k != "VL_DAEMON_TOKEN"}
    env_no_tok["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{os.pathsep}{WORKSPACE_ROOT}"
    proc_refuse = subprocess.run(
        [sys.executable, "-m", "vl", "daemon", "--host", "0.0.0.0", "--port", "0", "--data-dir", str(tmp_path / "cli_refuse")],
        capture_output=True,
        text=True,
        check=False,
        env=env_no_tok,
        timeout=15,
    )
    assert proc_refuse.returncode != 0

    # CLI `vl daemon` honors VL_DAEMON_TOKEN without leaking the secret to stdout
    cli_env_secret = "vl-cli-env-secret-99"
    proc_env_daemon = subprocess.Popen(
        [sys.executable, "-m", "vl", "daemon", "--host", "127.0.0.1", "--port", "0", "--data-dir", str(tmp_path / "cli_env_d")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**env_no_tok, "VL_DAEMON_TOKEN": cli_env_secret},
    )
    try:
        assert proc_env_daemon.stdout is not None
        startup_line = proc_env_daemon.stdout.readline().strip()
        startup_info = json.loads(startup_line)
        assert startup_info["auth_enabled"] is True
        assert cli_env_secret not in startup_line
        with pytest.raises(AuthorityRefusedError):
            VLDaemonClient(startup_info["listen"]).status()
        assert VLDaemonClient(startup_info["listen"], auth_token=cli_env_secret).status()["status"] == "OK"
    finally:
        proc_env_daemon.terminate()
        proc_env_daemon.wait(timeout=10)

    # 2. Loopback server WITH auth_token enforces Bearer auth on GET & POST before parsing body
    secret = "vl-bearer-secret-73"
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=secret)
    url = srv.start_background()
    try:
        # Missing, malformed, wrong, and non-ASCII Authorization headers -> HTTP 401 + WWW-Authenticate: Bearer
        for method, route, hdrs in (
            ("GET", "/v1/status", {}),
            ("GET", "/health", {"Authorization": "Basic dXNlcjpwYXNz"}),
            ("GET", "/v1/unknown-route", {"Authorization": "Bearer wrong"}),
            ("GET", "/v1/status", {"Authorization": "Bearer"}),
            ("POST", "/v1/route", {"Authorization": "Bearer vl-bearer-secret-74", "Content-Length": "2"}),
            ("GET", "/v1/status", {"Authorization": "Bearer vl-béarer-secret-73"}),
        ):
            conn = http.client.HTTPConnection("127.0.0.1", srv.bound_port, timeout=5)
            conn.request(method, route, body=(b"{}" if method == "POST" else None), headers=hdrs)
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
            assert resp.status == 401
            assert resp.getheader("WWW-Authenticate") == "Bearer"

        # Duplicate conflicting Authorization headers MUST be refused with HTTP 401
        with socket.create_connection(("127.0.0.1", srv.bound_port), timeout=5) as sock:
            raw_req = (
                f"GET /v1/status HTTP/1.1\r\n"
                f"Host: 127.0.0.1\r\n"
                f"Authorization: Bearer {secret}\r\n"
                f"Authorization: Bearer wrong-second\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            sock.sendall(raw_req)
            raw_resp = b""
            while chunk := sock.recv(4096):
                raw_resp += chunk
        resp_text = raw_resp.decode("utf-8", errors="replace")
        assert resp_text.startswith(("HTTP/1.0 401 ", "HTTP/1.1 401 "))
        assert "WWW-Authenticate: Bearer" in resp_text

        # VLDaemonClient without token or with wrong token -> AuthorityRefusedError
        with pytest.raises(AuthorityRefusedError):
            VLDaemonClient(url).status()
        with pytest.raises(AuthorityRefusedError):
            VLDaemonClient(url, auth_token="wrong-token").status()

        # VLDaemonClient with valid token succeeds across GET & POST routes
        authed = VLDaemonClient(url, auth_token=secret)
        assert authed.status()["status"] == "OK"
        put_res = authed.put_page_b64(base64.b64encode(b"authed-page").decode("ascii"))
        assert base64.b64decode(authed.get_page_b64(put_res["page_digest"])["data_b64"]) == b"authed-page"
        route_res = authed.route_task({"kind": "auto", "payload": {"cells": 31, "rule": 90, "steps": 8}})
        assert route_res["lift_applied"] is True

        # CLI `vl route` & `vl mcp` enforce --auth-token and VL_DAEMON_TOKEN
        task_arg = json.dumps({"kind": "auto", "payload": {"cells": 31, "rule": 90, "steps": 16}})
        p_fail = subprocess.run(
            [sys.executable, "-m", "vl", "route", "--daemon-url", url, "--json", task_arg],
            capture_output=True,
            text=True,
            check=False,
            env=env_no_tok,
            timeout=15,
        )
        assert p_fail.returncode != 0

        p_cli_tok = subprocess.run(
            [sys.executable, "-m", "vl", "route", "--daemon-url", url, "--auth-token", secret, "--json", task_arg],
            capture_output=True,
            text=True,
            check=True,
            env=env_no_tok,
            timeout=15,
        )
        assert json.loads(p_cli_tok.stdout)["lift_applied"] is True

        env_with_tok = {**env_no_tok, "VL_DAEMON_TOKEN": secret}
        mcp_req = json.dumps({"id": 1, "jsonrpc": "2.0", "method": "resources/read", "params": {"uri": "vl://status"}}) + "\n"
        p_mcp = subprocess.run(
            [sys.executable, "-m", "vl", "mcp", "--daemon-url", url],
            input=mcp_req,
            capture_output=True,
            text=True,
            check=True,
            env=env_with_tok,
            timeout=15,
        )
        mcp_out = json.loads(p_mcp.stdout.strip())
        assert json.loads(mcp_out["result"]["contents"][0]["text"])["status"] == "OK"
    finally:
        srv.stop()


def test_multiprocess_shared_data_dir_advisory_locking(tmp_path: Path) -> None:
    """Verify cross-platform advisory_file_lock mutual exclusion & zero WAL/JSONL/CAS corruption
    when two independent Python processes concurrently mutate the same --data-dir."""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{os.pathsep}{WORKSPACE_ROOT}"

    # 1. Re-entrancy + cross-process lock contention timeout verification
    lock_file = tmp_path / "contention.lock"
    with advisory_file_lock(lock_file), advisory_file_lock(lock_file):
        pass

    holder_code = (
        "import sys, time\n"
        "from vl.store import advisory_file_lock\n"
        "with advisory_file_lock(sys.argv[1]):\n"
        "    print('LOCKED', flush=True)\n"
        "    time.sleep(0.35)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(lock_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert holder.stdout is not None
        ready = holder.stdout.readline().strip()
        assert ready == "LOCKED"
        with pytest.raises(TimeoutError):
            with advisory_file_lock(lock_file, timeout_seconds=0.05):
                pass
        with advisory_file_lock(lock_file, timeout_seconds=5.0):
            pass
    finally:
        _, err = holder.communicate(timeout=10)
        assert holder.returncode == 0, err

    # 2. Two independent Python processes hammering the SAME --data-dir concurrently across all 5 stores
    shared_dir = tmp_path / "shared_mp_data"
    n_iters = 8
    worker_code = (
        "import hashlib, json, sys\n"
        "from vl.canonical import domain_digest, sha256_hex\n"
        "from vl.daemon import VLDaemonRuntime\n"
        "from vl.triad import EpistemicStatus\n"
        "data_dir, wid, n_iters = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])\n"
        "rt = VLDaemonRuntime(data_dir)\n"
        "url_dg = sha256_hex(b'shared-multiprocess-range-url')\n"
        "for k in range(n_iters):\n"
        "    payload = f'mp-page-{wid}-{k}'.encode()\n"
        "    pg = rt.page_space.put_page(payload)\n"
        "    rt.page_space.record_range_entry(\n"
        "        url_dg, lo=wid * 1000 + k * 10, hi=wid * 1000 + k * 10 + len(payload),\n"
        "        page_digests=(pg,), byte_len=len(payload), raw_sha256=sha256_hex(payload),\n"
        "        total_shard_bytes=100000, storage_mode='pages',\n"
        "    )\n"
        "    rt.memory.admit(\n"
        "        f'mp.ground.{wid}.{k}', law_family='lcg', status=EpistemicStatus.CERTIFIED_GROUND,\n"
        "        spec={'a': 17, 'c': 29, 'k': k, 'modulus': 257, 'wid': wid}, signature_key=f'sig-{wid}-{k}',\n"
        "    )\n"
        "    rt.memory.record_cache_hit(ops_saved=10.0)\n"
        "    rt.effect_ledger.execute_idempotent(f'mp-op-{wid}-{k}', {'wid': wid, 'k': k}, lambda w=wid, i=k: {'w': w, 'i': i})\n"
        "    rt.effect_ledger.execute_idempotent(f'mp-shared-op-{k}', {'shared': k}, lambda i=k: {'shared': i})\n"
        "    topic = f'mp-topic-{wid}-{k}'\n"
        "    rt.publish_vi_claim({'agent_id': f'mp-a-{wid}-{k}', 'topic': topic, 'value': f'v-{wid}-{k}'})\n"
        "    rt.publish_vi_claim({'agent_id': f'mp-b-{wid}-{k}', 'topic': topic, 'value': f'v-{wid}-{k}'})\n"
        "    rt.vi.audit_consensus_round(topic)\n"
        "print(json.dumps({'quorum_keys': rt.vi.quorum.public_keys}), flush=True)\n"
    )
    p0 = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(shared_dir), "0", str(n_iters)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(shared_dir), "1", str(n_iters)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    out0, err0 = p0.communicate(timeout=60)
    out1, err1 = p1.communicate(timeout=60)
    assert p0.returncode == 0, f"Worker 0 failed:\n{err0}"
    assert p1.returncode == 0, f"Worker 1 failed:\n{err1}"

    # Both processes racing on fresh --data-dir MUST agree on identical .workspace_salt & quorum public keys!
    qk0 = json.loads(out0.strip())["quorum_keys"]
    qk1 = json.loads(out1.strip())["quorum_keys"]
    assert qk0 == qk1

    # Fresh third process reload MUST succeed with zero WAL/JSONL/CAS corruption and full merged state!
    rt_check = VLDaemonRuntime(shared_dir)
    assert rt_check.vi.quorum.public_keys == qk0
    assert rt_check.page_space.verify_all_pages()["status"] == "PASS"

    ranges, _ = rt_check.page_space.load_range_index(sha256_hex(b"shared-multiprocess-range-url"))
    assert len(ranges) == 2 * n_iters

    mem_stats = rt_check.memory.stats()
    assert mem_stats["session_count"] == 3
    assert mem_stats["lifetime_hits"] == 2 * n_iters
    # 2*n_iters direct admits + 2*n_iters consensus admits
    assert mem_stats["grounds_admitted"] == 4 * n_iters

    # EffectLedger has all 2*n_iters distinct ops + n_iters shared ops with zero WAL invariant violations
    assert len(rt_check.effect_ledger._committed) == 3 * n_iters

    # CAS register monotonically advanced across every consensus round of both processes
    assert rt_check.cas_register.epoch == 2 * n_iters
    # Cross-instance M4 CAS linearizability: stale advance from a second handle MUST be refused
    cas_a = PersistentCasRegister(tmp_path / "mp_cas.json")
    cas_b = PersistentCasRegister(tmp_path / "mp_cas.json")
    s0 = cas_a.state_digest
    s1 = domain_digest("vl.mp-cas", 1)
    assert cas_a.cas_advance(expected_epoch=0, expected_state_digest=s0, new_state_digest=s1) == 1
    with pytest.raises(AuthorityRefusedError):
        cas_b.cas_advance(expected_epoch=0, expected_state_digest=s0, new_state_digest=domain_digest("vl.mp-cas", 2))
    assert cas_b.epoch == 1 and cas_b.state_digest == s1
    vi_stats = rt_check.vi.stats()
    assert vi_stats["registered_agents"] == 4 * n_iters
    assert vi_stats["claims_total"] == 4 * n_iters
    assert vi_stats["consensus_rounds"] == 2 * n_iters

    # Verify consensus epochs form an unbroken permutation of 1..2*n_iters and audit sample bundles cross-language
    consensus_lines = (shared_dir / "vi" / "vi_consensus.jsonl").read_text(encoding="utf-8").splitlines()
    bundles = [json.loads(ln) for ln in consensus_lines if ln.strip()]
    assert [b["cas_epoch"] for b in bundles] == list(range(1, 2 * n_iters + 1))
    py_a, js_a = _audit_both_languages(bundles[0], tmp_path, "mp_cons_first")
    py_b, js_b = _audit_both_languages(bundles[-1], tmp_path, "mp_cons_last")
    assert py_a["status"] == "PASS" and js_a["status"] == "PASS"
    assert py_b["status"] == "PASS" and js_b["status"] == "PASS"


def test_jsonl_unicode_framing_lock_timeouts_memory_sync_and_byzantine_mp_race(tmp_path: Path) -> None:
    """Verify LF-only JSONL framing with U+2028/U+2029/U+0085, advisory_file_lock timeout validation
    & intra-process thread deadlines, PersistentStructuralMemory cross-handle get()/len()/rollback/ops precision,
    truncated JSONL fail-closed recovery, and 4-process same-topic Byzantine consensus racing."""
    # 1. advisory_file_lock timeout validation + intra-process thread timeout enforcement
    lp = tmp_path / "timeout_val.lock"
    for bad_to in (float("nan"), float("inf"), float("-inf"), -0.1, True):
        with pytest.raises(ValueError):
            with advisory_file_lock(lp, timeout_seconds=bad_to):  # type: ignore[arg-type]
                pass

    entered = threading.Event()
    release = threading.Event()

    def _hold_lock() -> None:
        with advisory_file_lock(lp, timeout_seconds=5.0):
            entered.set()
            release.wait(2.0)

    holder_t = threading.Thread(target=_hold_lock)
    holder_t.start()
    try:
        assert entered.wait(2.0)
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            with advisory_file_lock(lp, timeout_seconds=0.05):
                pass
        assert time.monotonic() - t0 < 0.75
    finally:
        release.set()
        holder_t.join(timeout=5.0)

    # 2. Legal Unicode line separators (U+2028, U+2029, U+0085) MUST round-trip cleanly across all JSONL stores
    for idx, ch in enumerate(("\u2028", "\u2029", "\x85")):
        u_dir = tmp_path / f"unicode_sep_{idx}"
        rt_u = VLDaemonRuntime(u_dir)
        val_str = f"prefix{ch}suffix"
        rt_u.effect_ledger.execute_idempotent("u-op", {"msg": val_str}, lambda s=val_str: {"out": s})
        rt_u.memory.admit(
            "u-ground",
            law_family="lcg",
            status=EpistemicStatus.CERTIFIED_GROUND,
            spec={"note": val_str},
            signature_key=f"u-sig-{idx}",
        )
        pg = rt_u.page_space.put_page(b"unicode-range-page")
        rt_u.page_space.record_range_entry(
            sha256_hex(f"u-range-{idx}".encode()),
            lo=0,
            hi=18,
            page_digests=(pg,),
            byte_len=18,
            raw_sha256=sha256_hex(b"unicode-range-page"),
            total_shard_bytes=18,
            storage_mode=f"pages{ch}meta",
        )
        rt_u.publish_vi_claim({"agent_id": "u-a1", "topic": f"u-topic-{idx}", "value": val_str})
        rt_u.publish_vi_claim({"agent_id": "u-a2", "topic": f"u-topic-{idx}", "value": val_str})
        rt_u.vi.audit_consensus_round(f"u-topic-{idx}")

        rt_u2 = VLDaemonRuntime(u_dir)
        assert rt_u2.effect_ledger.get_committed_result("u-op") == {"out": val_str}
        assert rt_u2.memory.get("u-ground")["spec"]["note"] == val_str
        r_loaded, _ = rt_u2.page_space.load_range_index(sha256_hex(f"u-range-{idx}".encode()))
        assert r_loaded[(0, 18)][3] == f"pages{ch}meta"
        assert rt_u2.vi.get_topic_claims(f"u-topic-{idx}")[0]["claim"]["value"] == val_str
        assert rt_u2.vi.stats()["consensus_rounds"] == 1

    # 3. PersistentStructuralMemory get()/len() cross-handle sync, atomic rollback on failure, & ops precision
    m_dir = tmp_path / "mem_sync_atomic"
    mem_a = PersistentStructuralMemory(m_dir)
    mem_b = PersistentStructuralMemory(m_dir)
    mem_a.admit("sync-g1", law_family="lcg", status=EpistemicStatus.CERTIFIED_GROUND, spec={"a": 3})
    assert len(mem_b) == 1
    assert mem_b.get("sync-g1")["spec"] == {"a": 3}

    for _ in range(10):
        mem_a.record_cache_hit(ops_saved=0.0004)
    assert mem_b.stats()["lifetime_ops_saved"] == pytest.approx(0.004, abs=1e-6)
    with pytest.raises(ValueError):
        mem_a.record_cache_hit(ops_saved=float("nan"))

    class _FailingPageSpace:
        def put_blob(self, data: bytes) -> tuple[str, tuple[str, ...]]:
            raise OSError("simulated disk full")

    mem_fail = PersistentStructuralMemory(tmp_path / "mem_rollback", page_space=_FailingPageSpace())  # type: ignore[arg-type]
    with pytest.raises(OSError):
        mem_fail.admit("ghost-ground", law_family="lcg", status=EpistemicStatus.CERTIFIED_GROUND, spec={"a": 1})
    assert len(mem_fail) == 0
    with pytest.raises(KeyError):
        mem_fail.get("ghost-ground")

    # 4. Truncated trailing JSONL line MUST fail closed cleanly without corrupting state
    wal_trunc = tmp_path / "trunc_wal.jsonl"
    el = EffectLedger(wal_trunc)
    el.execute_idempotent("ok-op", {"x": 1}, lambda: 42)
    with wal_trunc.open("ab") as fh:
        fh.write(b'{"op_id":"partial","phase":"INT')
    with pytest.raises(CanonicalError):
        el.is_committed("ok-op")

    # 5. 4-process same-topic concurrent Byzantine consensus race + cross-language audit of all rounds
    byz_dir = tmp_path / "same_topic_byz_mp"
    rt_byz = VLDaemonRuntime(byz_dir)
    for aid in ("honest-1", "honest-2", "honest-3"):
        rt_byz.publish_vi_claim({"agent_id": aid, "topic": "shared.byz.topic", "value": "TRUTH"})
    rt_byz.publish_vi_claim({"agent_id": "byz-peer", "topic": "shared.byz.topic", "value": "FORGERY"})

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{os.pathsep}{WORKSPACE_ROOT}"
    byz_worker = (
        "import json, sys\n"
        "from vl.daemon import VLDaemonRuntime\n"
        "rt = VLDaemonRuntime(sys.argv[1])\n"
        "bundle = rt.vi.audit_consensus_round('shared.byz.topic')\n"
        "print(json.dumps({'decision': bundle['decision'], 'epoch': bundle['cas_epoch'], 'quarantined': bundle['quarantined_agents']}), flush=True)\n"
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", byz_worker, str(byz_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for _ in range(4)
    ]
    worker_res: list[dict[str, object]] = []
    for p in procs:
        out, err = p.communicate(timeout=45)
        assert p.returncode == 0, err
        worker_res.append(json.loads(out.strip()))
    worker_res.sort(key=lambda item: int(item["epoch"]))  # type: ignore[arg-type]
    assert [int(r["epoch"]) for r in worker_res] == [1, 2, 3, 4]  # type: ignore[arg-type]
    assert worker_res[0]["decision"] == "CONSENSUS_CERTIFIED_WITH_QUARANTINE"
    assert worker_res[0]["quarantined"] == ["byz-peer"]
    for later in worker_res[1:]:
        assert later["decision"] == "CONSENSUS_CERTIFIED"
        assert later["quarantined"] == []

    rt_byz_reload = VLDaemonRuntime(byz_dir)
    assert rt_byz_reload.cas_register.epoch == 4
    assert rt_byz_reload.vi.quarantined_agents == ("byz-peer",)
    raw_bundles = [
        json.loads(ln)
        for ln in (byz_dir / "vi" / "vi_consensus.jsonl").read_bytes().split(b"\n")
        if ln.strip()
    ]
    assert len(raw_bundles) == 4
    for i, bundle in enumerate(raw_bundles):
        py_ok, js_ok = _audit_both_languages(bundle, tmp_path, f"byz_mp_round_{i}")
        assert py_ok["status"] == "PASS" and js_ok["status"] == "PASS"
