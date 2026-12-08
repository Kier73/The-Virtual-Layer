r"""Stage 18 Pillar 1 — Native Rust + Zero-Import Neural `vl_wasm.wasm` Upgrade Test Suite.

Governing Equations Verified Across 3 Independent Substrates (Rust `vl-core` <-> Python/NumPy <-> Node `vl_wasm.wasm`):
1. Exact Sylvester Walsh-Hadamard Transform ($O(d R \log R)$ along axis 0):
   $$H_1 = [1], \qquad H_{2h} = \begin{pmatrix} H_h & H_h \\ H_h & -H_h \end{pmatrix}, \qquad H_R H_R^\top = R I_R.$$
2. Exact Associative Online Flash-Stream Softmax Monoid in FP64:
   $$(m_A, \ell_A, O_A) \otimes (m_B, \ell_B, O_B) = \bigl(m_{AB},\; e^{m_A - m_{AB}}\ell_A + e^{m_B - m_{AB}}\ell_B,\; e^{m_A - m_{AB}} O_A + e^{m_B - m_{AB}} O_B\bigr).$$
3. Deterministic 24-Bit `FAB-16M` Highest-Random-Weight (HRW) Rendezvous Selection:
   $$i^*(v) = \arg\max_{0 \le i < N} \operatorname{SHA256}\!\bigl(\text{``vl.fab16m.hrw.v1''} \parallel \texttt{0x00} \parallel \operatorname{u32be}(v) \parallel \texttt{0x00} \parallel p_i\bigr), \quad v \in [0, 2^{24}).$$
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import pytest

from adapters.intelligence.eg2_fleet import fwht_axis0
from vl.accel import BRIDGE
from vl.capsule import KeyStateCapsule, encode_vlkc_binary
from vl.transit import OnlineFlashStreamState, TransitSubstrateError

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
TARGET_WASM_PATH = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
WEB_WASM_PATH = WORKSPACE_ROOT / "web" / "vl_wasm.wasm"
WORKER_JS_PATH = WORKSPACE_ROOT / "web" / "vl_worker_node.mjs"


def _run_node_json(script: str, *args: str, timeout: int = 30) -> dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin is not None, "node must be installed for Stage 18 WASM verification"
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script, *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return json.loads(proc.stdout)


def test_stage18_cargo_test_and_wasm_zero_import_binary_guards() -> None:
    """(a) Verify `cargo test` passes 100%, `vl_wasm.wasm` has `imports === 0` & `< 48 KiB`, and zero-import JS."""
    cargo_bin = shutil.which("cargo")
    assert cargo_bin is not None, "cargo must be installed"
    proc = subprocess.run(
        [cargo_bin, "test", "-p", "vl-core", "-p", "vl-wasm"],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"cargo test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "test_stage18_fwht_f32_sylvester_roundtrip_and_guards ... ok" in proc.stdout
    assert "test_stage18_fab16m_hrw_select_determinism_and_bounds ... ok" in proc.stdout
    assert "test_det_exp_neg_f64_accuracy ... ok" in proc.stdout
    assert "test_wasm_neural_exports_unit ... ok" in proc.stdout

    assert BRIDGE.is_native_loaded, "Native vl_core.dll must be loaded by vl.accel.BRIDGE"
    assert hasattr(BRIDGE._lib, "vl_fwht_f32"), "vl_core must export vl_fwht_f32"
    assert hasattr(BRIDGE._lib, "vl_fab16m_hrw_select"), "vl_core must export vl_fab16m_hrw_select"

    # Both target/wasm32-unknown-unknown/release/vl_wasm.wasm and web/vl_wasm.wasm exist and are identical
    assert TARGET_WASM_PATH.is_file(), "target vl_wasm.wasm must be built"
    assert WEB_WASM_PATH.is_file(), "web/vl_wasm.wasm must be synced"
    wasm_bytes = WEB_WASM_PATH.read_bytes()
    assert wasm_bytes == TARGET_WASM_PATH.read_bytes(), "web/vl_wasm.wasm must match release build byte-for-byte"
    assert len(wasm_bytes) < 48 * 1024, f"vl_wasm.wasm must stay lean (< 48 KiB), got {len(wasm_bytes)} B"

    # Zero-import static guard on web/vl_worker_node.mjs
    js_src = WORKER_JS_PATH.read_text(encoding="utf-8")
    assert "\nimport " not in f"\n{js_src}", "vl_worker_node.mjs must have ZERO import statements"
    assert "node:" not in js_src, "vl_worker_node.mjs must have ZERO Node built-in references"
    assert "require(" not in js_src, "vl_worker_node.mjs must not use CommonJS require"
    assert "http://" not in js_src and "https://" not in js_src, "vl_worker_node.mjs must not reference URLs"

    # Verify strict WebAssembly.Module.imports(mod).length === 0 and all legacy + Stage 18 exports
    meta = _run_node_json(
        "import fs from 'node:fs';\n"
        "const b = fs.readFileSync(process.argv[1]);\n"
        "const mod = await WebAssembly.compile(b);\n"
        "console.log(JSON.stringify({\n"
        "  bytes: b.length,\n"
        "  imports: WebAssembly.Module.imports(mod),\n"
        "  exports: WebAssembly.Module.exports(mod).map((e) => e.name),\n"
        "}));\n",
        str(WEB_WASM_PATH),
    )
    assert meta["imports"] == [], f"Zero-import invariant violated: {meta['imports']}"
    assert meta["bytes"] == len(wasm_bytes)
    required_exports = {
        "memory",
        "vl_wasm_scratch_in_ptr",
        "vl_wasm_scratch_out_ptr",
        "vl_wasm_capsule_out_ptr",
        "vl_wasm_k3_eval",
        "vl_wasm_lcg_jump_u64",
        "vl_wasm_reversible_shear_u32",
        "vl_wasm_sha256",
        "vl_wasm_sha256_init",
        "vl_wasm_sha256_update",
        "vl_wasm_sha256_finish",
        "vl_wasm_capsule_step",
        "vl_wasm_neural_f32_ptr",
        "vl_wasm_neural_f32_cap",
        "vl_wasm_fwht_f32",
        "vl_wasm_flash_m_a_ptr",
        "vl_wasm_flash_l_a_ptr",
        "vl_wasm_flash_o_a_ptr",
        "vl_wasm_flash_m_b_ptr",
        "vl_wasm_flash_l_b_ptr",
        "vl_wasm_flash_o_b_ptr",
        "vl_wasm_flash_max_queries",
        "vl_wasm_flash_max_o_elems",
        "vl_wasm_online_flash_merge_f64",
        "vl_wasm_fab16m_hrw_select",
    }
    missing = required_exports - set(meta["exports"])
    assert not missing, f"Missing required WASM exports: {sorted(missing)}"


def test_stage18_three_way_fwht_parity_and_guards(tmp_path: Path) -> None:
    """(b) Prove 3-way Rust <-> Python <-> Node WASM parity for Sylvester FWHT (< 1e-5 on 16x128 & 32x256)."""
    rng = np.random.default_rng(20261208)
    cases: list[dict[str, Any]] = []
    ground_truth: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]] = []

    for rows, cols in ((16, 128), (32, 256)):
        mat = rng.uniform(-1.0, 1.0, size=(rows, cols)).astype(np.float32)
        for normalize in (False, True):
            rust_out = BRIDGE.fwht_f32(mat, normalize=normalize, force_python=False)
            py_out = BRIDGE.fwht_f32(mat, normalize=normalize, force_python=True)
            ref64 = fwht_axis0(mat.astype(np.float64))
            if normalize:
                ref64 = ref64 / np.sqrt(float(rows))
            ref32 = ref64.astype(np.float32)

            # Rust <-> Python NumPy fallback parity (< 1e-5, in fact bit-identical)
            assert np.max(np.abs(rust_out - py_out)) < 1e-5
            assert np.array_equal(rust_out, py_out)
            # Rust <-> FP64 Sylvester reference parity (< 1e-5)
            assert np.max(np.abs(rust_out - ref32)) < 1e-5

            # Exact H_R H_R^T = R I_R round-trip (< 1e-6)
            rt_mat = BRIDGE.fwht_f32(rust_out, normalize=normalize, force_python=False)
            recovered = rt_mat if normalize else (rt_mat / np.float32(rows))
            assert np.max(np.abs(recovered - mat)) < 1e-6

            cases.append(
                {
                    "rows": rows,
                    "cols": cols,
                    "normalize": normalize,
                    "input_b64": base64.b64encode(mat.tobytes()).decode("ascii"),
                    "expected_sha256": hashlib.sha256(rust_out.tobytes()).hexdigest(),
                }
            )
            ground_truth.append((mat, rust_out, py_out, ref32, normalize))

    # In-place zero-copy test on BRIDGE.fwht_f32
    ip_mat = rng.uniform(-1.0, 1.0, size=(16, 128)).astype(np.float32)
    ip_copy = ip_mat.copy()
    ip_ret = BRIDGE.fwht_f32(ip_mat, normalize=True, in_place=True, force_python=False)
    assert ip_ret is ip_mat
    assert np.array_equal(ip_mat, BRIDGE.fwht_f32(ip_copy, normalize=True, force_python=True))

    # Execute all cases + error guards inside Node zero-import vl_wasm.wasm via executeNeuralFwht
    vec_path = tmp_path / "fwht_cases.json"
    vec_path.write_text(json.dumps(cases), encoding="utf-8")

    node_res = _run_node_json(
        "import fs from 'node:fs';\n"
        "import { pathToFileURL } from 'node:url';\n"
        "const mod = await import(pathToFileURL(process.argv[1]).href);\n"
        "const rt = await mod.instantiateMeshWasm(new Uint8Array(fs.readFileSync(process.argv[2])));\n"
        "const cases = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));\n"
        "const results = cases.map((c) => {\n"
        "  const raw = mod.base64ToBytes(c.input_b64);\n"
        "  const f32 = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);\n"
        "  const out = mod.executeNeuralFwht(rt, f32, c.rows, c.cols, { normalize: c.normalize });\n"
        "  const outBytes = new Uint8Array(out.data.buffer, out.data.byteOffset, out.data.byteLength);\n"
        "  return {\n"
        "    rows: out.rows,\n"
        "    cols: out.cols,\n"
        "    normalize: out.normalize,\n"
        "    output_b64: mod.bytesToBase64(outBytes),\n"
        "    output_sha256: out.output_sha256,\n"
        "  };\n"
        "});\n"
        "// Adversarial WASM guard checks: non-power-of-2 rows and NaN input MUST throw MeshWorkerError\n"
        "let badDimRefused = false;\n"
        "try { mod.executeNeuralFwht(rt, new Float32Array(6), 3, 2); }\n"
        "catch (e) { if (e instanceof mod.MeshWorkerError) badDimRefused = true; }\n"
        "let nanRefused = false;\n"
        "try { mod.executeNeuralFwht(rt, new Float32Array([1.0, Number.NaN, 2.0, 3.0]), 2, 2); }\n"
        "catch (e) { if (e instanceof mod.MeshWorkerError) nanRefused = true; }\n"
        "console.log(JSON.stringify({ imports: rt.importsCount, results, badDimRefused, nanRefused }));\n",
        str(WORKER_JS_PATH),
        str(WEB_WASM_PATH),
        str(vec_path),
    )
    assert node_res["imports"] == 0
    assert node_res["badDimRefused"] is True
    assert node_res["nanRefused"] is True
    assert len(node_res["results"]) == len(ground_truth)

    for got, case, (_mat, rust_out, py_out, ref32, normalize) in zip(
        node_res["results"], cases, ground_truth
    ):
        assert got["rows"] == case["rows"]
        assert got["cols"] == case["cols"]
        assert got["normalize"] is normalize
        wasm_arr = np.frombuffer(base64.b64decode(got["output_b64"]), dtype="<f4").reshape(
            case["rows"], case["cols"]
        )
        assert np.max(np.abs(wasm_arr - rust_out)) < 1e-5
        assert np.max(np.abs(wasm_arr - py_out)) < 1e-5
        assert np.max(np.abs(wasm_arr - ref32)) < 1e-5
        assert got["output_sha256"] == case["expected_sha256"]

    # Python/Rust fail-closed bounds
    with pytest.raises(ValueError):
        BRIDGE.fwht_f32(np.zeros((3, 8), dtype=np.float32))
    with pytest.raises(ValueError):
        BRIDGE.fwht_f32(np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        BRIDGE.fwht_f32(np.zeros((4, 4), dtype=np.float32), normalize=2)  # type: ignore[arg-type]


def test_stage18_three_way_online_flash_merge_parity(tmp_path: Path) -> None:
    """(c) Prove 3-way Rust <-> Python <-> Node WASM associative OnlineFlashStreamState merge parity (< 1e-12)."""
    rng = np.random.default_rng(181818)
    n_q, d_v = 8, 16
    s1 = rng.normal(loc=0.0, scale=4.0, size=(n_q, 12))
    s2 = rng.normal(loc=2.5, scale=4.0, size=(n_q, 10))
    s3 = rng.normal(loc=-3.0, scale=4.0, size=(n_q, 14))
    # Include causal-masked all-(-inf) identity query rows + huge score-gap rows!
    s1[0, :] = -np.inf  # A is identity on row 0
    s2[1, :] = -np.inf  # B is identity on row 1
    s1[2, :] = -np.inf
    s2[2, :] = -np.inf  # both A & B identity on row 2
    s1[3, :] -= 400.0   # extreme gap |m_A - m_B| ~ 400 (subnormal-adjacent exp)
    s2[4, :] -= 900.0   # extreme gap |m_A - m_B| ~ 900 (exp underflows cleanly to 0)

    v1 = rng.normal(size=(12, d_v))
    v2 = rng.normal(size=(10, d_v))
    v3 = rng.normal(size=(14, d_v))

    st_a = OnlineFlashStreamState.from_scores_and_values(s1, v1)
    st_b = OnlineFlashStreamState.from_scores_and_values(s2, v2)
    st_c = OnlineFlashStreamState.from_scores_and_values(s3, v3)

    # Full concatenated exact softmax ground truth
    st_full = OnlineFlashStreamState.from_scores_and_values(
        np.concatenate([s1, s2, s3], axis=1),
        np.concatenate([v1, v2, v3], axis=0),
    )

    # 1. Rust native vl_online_flash_merge_f64 via OnlineFlashStreamState.merge
    rust_ab = st_a.merge(st_b)
    rust_abc_left = rust_ab.merge(st_c)
    rust_abc_right = st_a.merge(st_b.merge(st_c))

    # 2. Pure-Python NumPy fallback (temporarily bypass native lib)
    saved_lib = BRIDGE._lib
    try:
        BRIDGE._lib = None
        py_ab = st_a.merge(st_b)
        py_abc_left = py_ab.merge(st_c)
    finally:
        BRIDGE._lib = saved_lib

    def _encode_state(st: OnlineFlashStreamState) -> dict[str, Any]:
        return {
            "n_queries": int(st.o.shape[0]),
            "d_val": int(st.o.shape[1]),
            "m_b64": base64.b64encode(np.ascontiguousarray(st.m, dtype="<f8").tobytes()).decode("ascii"),
            "l_b64": base64.b64encode(np.ascontiguousarray(st.l, dtype="<f8").tobytes()).decode("ascii"),
            "o_b64": base64.b64encode(np.ascontiguousarray(st.o, dtype="<f8").tobytes()).decode("ascii"),
        }

    payload_path = tmp_path / "flash_states.json"
    payload_path.write_text(
        json.dumps({"a": _encode_state(st_a), "b": _encode_state(st_b), "c": _encode_state(st_c)}),
        encoding="utf-8",
    )

    node_res = _run_node_json(
        "import fs from 'node:fs';\n"
        "import { pathToFileURL } from 'node:url';\n"
        "const mod = await import(pathToFileURL(process.argv[1]).href);\n"
        "const rt = await mod.instantiateMeshWasm(new Uint8Array(fs.readFileSync(process.argv[2])));\n"
        "const raw = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));\n"
        "const decF64 = (b64) => {\n"
        "  const u8 = mod.base64ToBytes(b64);\n"
        "  return new Float64Array(u8.buffer, u8.byteOffset, u8.byteLength / 8);\n"
        "};\n"
        "const encF64 = (arr) => mod.bytesToBase64(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));\n"
        "const unpack = (s) => ({ n_queries: s.n_queries, d_val: s.d_val, m: decF64(s.m_b64), l: decF64(s.l_b64), o: decF64(s.o_b64) });\n"
        "const A = unpack(raw.a), B = unpack(raw.b), C = unpack(raw.c);\n"
        "const ab = mod.executeFlashMerge(rt, A, B);\n"
        "const abcLeft = mod.executeFlashMerge(rt, ab, C);\n"
        "const bc = mod.executeFlashMerge(rt, B, C);\n"
        "const abcRight = mod.executeFlashMerge(rt, A, bc);\n"
        "// Adversarial: NaN & malformed identity (m != -Inf while l === 0) MUST throw MeshWorkerError\n"
        "let nanRefused = false;\n"
        "try {\n"
        "  mod.executeFlashMerge(rt, { m: [0.0], l: [1.0], o: [1.0, 2.0] }, { m: [0.0], l: [1.0], o: [Number.NaN, 2.0] });\n"
        "} catch (e) { if (e instanceof mod.MeshWorkerError) nanRefused = true; }\n"
        "let badIdRefused = false;\n"
        "try {\n"
        "  mod.executeFlashMerge(rt, { m: [0.0], l: [1.0], o: [1.0, 2.0] }, { m: [5.0], l: [0.0], o: [0.0, 0.0] });\n"
        "} catch (e) { if (e instanceof mod.MeshWorkerError) badIdRefused = true; }\n"
        "const pack = (r) => ({ m_b64: encF64(r.m), l_b64: encF64(r.l), o_b64: encF64(r.o), norm_b64: encF64(r.normalized) });\n"
        "console.log(JSON.stringify({\n"
        "  imports: rt.importsCount,\n"
        "  ab: pack(ab),\n"
        "  abcLeft: pack(abcLeft),\n"
        "  abcRight: pack(abcRight),\n"
        "  nanRefused,\n"
        "  badIdRefused,\n"
        "}));\n",
        str(WORKER_JS_PATH),
        str(WEB_WASM_PATH),
        str(payload_path),
    )
    assert node_res["imports"] == 0
    assert node_res["nanRefused"] is True
    assert node_res["badIdRefused"] is True

    def _decode_wasm_res(entry: dict[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m = np.frombuffer(base64.b64decode(entry["m_b64"]), dtype="<f8")
        l = np.frombuffer(base64.b64decode(entry["l_b64"]), dtype="<f8")
        o = np.frombuffer(base64.b64decode(entry["o_b64"]), dtype="<f8").reshape(n_q, d_v)
        norm = np.frombuffer(base64.b64decode(entry["norm_b64"]), dtype="<f8").reshape(n_q, d_v)
        return m, l, o, norm

    w_ab_m, w_ab_l, w_ab_o, w_ab_norm = _decode_wasm_res(node_res["ab"])
    w_left_m, w_left_l, w_left_o, w_left_norm = _decode_wasm_res(node_res["abcLeft"])
    w_right_m, w_right_l, w_right_o, w_right_norm = _decode_wasm_res(node_res["abcRight"])

    def _assert_m_close(a: np.ndarray, b: np.ndarray) -> None:
        assert np.array_equal(np.isneginf(a), np.isneginf(b))
        fin = ~np.isneginf(a)
        if fin.any():
            assert np.max(np.abs(a[fin] - b[fin])) < 1e-12

    # 3-way parity on A (x) B (< 1e-12)
    _assert_m_close(w_ab_m, rust_ab.m)
    _assert_m_close(py_ab.m, rust_ab.m)
    assert np.max(np.abs(w_ab_l - rust_ab.l)) < 1e-12
    assert np.max(np.abs(py_ab.l - rust_ab.l)) < 1e-12
    assert np.max(np.abs(w_ab_o - rust_ab.o)) < 1e-12
    assert np.max(np.abs(py_ab.o - rust_ab.o)) < 1e-12
    assert np.max(np.abs(w_ab_norm - rust_ab.normalize())) < 1e-12

    # Associativity ((A (x) B) (x) C == A (x) (B (x) C) == full concat) across all 3 substrates (< 1e-12)
    for m_got, l_got, o_got, norm_got in (
        (w_left_m, w_left_l, w_left_o, w_left_norm),
        (w_right_m, w_right_l, w_right_o, w_right_norm),
        (rust_abc_left.m, rust_abc_left.l, rust_abc_left.o, rust_abc_left.normalize()),
        (rust_abc_right.m, rust_abc_right.l, rust_abc_right.o, rust_abc_right.normalize()),
        (py_abc_left.m, py_abc_left.l, py_abc_left.o, py_abc_left.normalize()),
    ):
        _assert_m_close(m_got, st_full.m)
        assert np.max(np.abs(l_got - st_full.l)) < 1e-12
        assert np.max(np.abs(o_got - st_full.o)) < 1e-12
        assert np.max(np.abs(norm_got - st_full.normalize())) < 1e-12

    # Native Python/Rust malformed identity rejection parity
    bad_st = OnlineFlashStreamState([5.0], [0.0], [[0.0, 0.0]])
    ok_st = OnlineFlashStreamState([0.0], [1.0], [[1.0, 2.0]])
    with pytest.raises(TransitSubstrateError):
        ok_st.merge(bad_st)


def test_stage18_three_way_fab16m_hrw_bit_identical_parity(tmp_path: Path) -> None:
    """(d) Prove 3-way Rust <-> Python <-> Node WASM bit-identical parity for 24-bit FAB-16M HRW."""
    peer_ids = [f"vl-mesh-peer-{i:02d}" for i in range(12)]
    peer_hashes = [hashlib.sha256(pid.encode("utf-8")).digest() for pid in peer_ids]
    packed_peers = b"".join(peer_hashes)

    loci = [0, 1, 2, 42, 255, 256, 65535, 1_000_000, 8_388_608, 12_345_678, 16_777_214, 16_777_215]
    # Add 52 deterministic spread loci across the full 2^24 address space
    loci.extend(((k * 319_993 + 17) & 0x00FF_FFFF) for k in range(52))

    rust_winners: list[int] = []
    for locus in loci:
        w_rust = BRIDGE.fab16m_hrw_select(locus, peer_hashes, force_python=False)
        w_rust_flat = BRIDGE.fab16m_hrw_select(locus, packed_peers, force_python=False)
        w_py = BRIDGE.fab16m_hrw_select(locus, peer_hashes, force_python=True)
        assert w_rust == w_rust_flat == w_py
        assert 0 <= w_rust < len(peer_hashes)
        # Reversed peer ordering MUST pick the exact same winning peer digest
        w_rev = BRIDGE.fab16m_hrw_select(locus, list(reversed(peer_hashes)), force_python=False)
        assert peer_hashes[w_rust] == peer_hashes[len(peer_hashes) - 1 - w_rev]
        rust_winners.append(w_rust)

    # Execute all 64 loci + adversarial bounds inside Node zero-import vl_wasm.wasm
    hrw_path = tmp_path / "hrw_vectors.json"
    hrw_path.write_text(
        json.dumps(
            {
                "loci": loci,
                "packed_peers_b64": base64.b64encode(packed_peers).decode("ascii"),
            }
        ),
        encoding="utf-8",
    )
    node_res = _run_node_json(
        "import fs from 'node:fs';\n"
        "import { pathToFileURL } from 'node:url';\n"
        "const mod = await import(pathToFileURL(process.argv[1]).href);\n"
        "const rt = await mod.instantiateMeshWasm(new Uint8Array(fs.readFileSync(process.argv[2])));\n"
        "const vec = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));\n"
        "const packed = mod.base64ToBytes(vec.packed_peers_b64);\n"
        "const winners = vec.loci.map((loc) => mod.executeFab16mHrwSelect(rt, loc, packed).winning_index);\n"
        "let oobRefused = false;\n"
        "try { mod.executeFab16mHrwSelect(rt, 16777216, packed); }\n"
        "catch (e) { if (e instanceof mod.MeshWorkerError) oobRefused = true; }\n"
        "let emptyRefused = false;\n"
        "try { mod.executeFab16mHrwSelect(rt, 0, new Uint8Array(0)); }\n"
        "catch (e) { if (e instanceof mod.MeshWorkerError) emptyRefused = true; }\n"
        "console.log(JSON.stringify({ imports: rt.importsCount, winners, oobRefused, emptyRefused }));\n",
        str(WORKER_JS_PATH),
        str(WEB_WASM_PATH),
        str(hrw_path),
    )
    assert node_res["imports"] == 0
    assert node_res["oobRefused"] is True
    assert node_res["emptyRefused"] is True
    assert node_res["winners"] == rust_winners

    # Python/Rust fail-closed bounds
    with pytest.raises(ValueError):
        BRIDGE.fab16m_hrw_select(16_777_216, peer_hashes)
    with pytest.raises(ValueError):
        BRIDGE.fab16m_hrw_select(-1, peer_hashes)
    with pytest.raises(ValueError):
        BRIDGE.fab16m_hrw_select(0, [])
    with pytest.raises(ValueError):
        BRIDGE.fab16m_hrw_select(0, b"\x00" * 31)


def test_stage18_wasm_neural_and_vlkc_coexistence_no_regression() -> None:
    """(e) Verify neural FWHT/FlashMerge/HRW and legacy VLKC/SHA-256 coexist cleanly on one runtime."""
    cap = KeyStateCapsule.from_lcg(
        capsule_id="s18.coexist.lcg",
        a=1103515245,
        c=12345,
        modulus=2147483648,
        x0=77,
        origin=0,
        stride=1,
        tick=0,
    )
    raw_in = encode_vlkc_binary(cap)
    exp_bytes, exp_sha = BRIDGE.capsule_step_binary(raw_in, 500, force_python=False)
    mat = np.arange(16 * 8, dtype=np.float32).reshape(16, 8) * np.float32(0.01)
    exp_fwht_sha = hashlib.sha256(BRIDGE.fwht_f32(mat, normalize=True).tobytes()).hexdigest()

    node_res = _run_node_json(
        "import fs from 'node:fs';\n"
        "import { pathToFileURL } from 'node:url';\n"
        "const mod = await import(pathToFileURL(process.argv[1]).href);\n"
        "const rt = await mod.instantiateMeshWasm(new Uint8Array(fs.readFileSync(process.argv[2])));\n"
        "const vlkcIn = mod.base64ToBytes(process.argv[3]);\n"
        "const f32Bytes = mod.base64ToBytes(process.argv[4]);\n"
        "const f32 = new Float32Array(f32Bytes.buffer, f32Bytes.byteOffset, f32Bytes.byteLength / 4);\n"
        "// Interleave FWHT, FlashMerge, HRW, and VLKC binary stepping on the same WASM instance!\n"
        "const fw1 = mod.executeNeuralFwht(rt, f32, 16, 8, { normalize: true });\n"
        "const fm = mod.executeFlashMerge(rt, { m: [1.0], l: [1.0], o: [2.0, 3.0] }, { m: [1.0], l: [1.0], o: [4.0, 5.0] });\n"
        "const hrw = mod.executeFab16mHrwSelect(rt, 42, [new Uint8Array(32).fill(1), new Uint8Array(32).fill(2)]);\n"
        "const step = mod.executeMeshSlice(rt, {\n"
        "  slice_id: 's18-coexist',\n"
        "  locus_id: 42,\n"
        "  delta_steps: 500,\n"
        "  vlkc_wire_b64: mod.bytesToBase64(vlkcIn),\n"
        "});\n"
        "const fw2 = mod.executeNeuralFwht(rt, f32, 16, 8, { normalize: true });\n"
        "console.log(JSON.stringify({\n"
        "  imports: rt.importsCount,\n"
        "  fw1_sha: fw1.output_sha256,\n"
        "  fw2_sha: fw2.output_sha256,\n"
        "  fm_l: Array.from(fm.l),\n"
        "  fm_o: Array.from(fm.o),\n"
        "  hrw_idx: hrw.winning_index,\n"
        "  vlkc_sha: step.output_wire_sha256,\n"
        "  vlkc_b64: step.output_wire_b64,\n"
        "}));\n",
        str(WORKER_JS_PATH),
        str(WEB_WASM_PATH),
        base64.b64encode(raw_in).decode("ascii"),
        base64.b64encode(mat.tobytes()).decode("ascii"),
    )
    assert node_res["imports"] == 0
    assert node_res["fw1_sha"] == exp_fwht_sha
    assert node_res["fw2_sha"] == exp_fwht_sha
    assert node_res["fm_l"] == [2.0]
    assert node_res["fm_o"] == [6.0, 8.0]
    assert node_res["hrw_idx"] in (0, 1)
    assert node_res["vlkc_sha"] == exp_sha
    assert base64.b64decode(node_res["vlkc_b64"]) == exp_bytes
