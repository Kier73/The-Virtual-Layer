r"""Stage 18 Pillar 4 — Adversarial Reproducible Benchmark Harness (`vl.bench`).

Executes real empirical timings and zero-trust verification probes across the live Virtual Layer stack:
1. `VLKC` $10^{12}$-step binary jump latency (`vlkc_jump_us`) + Rust/Python bit-identical parity.
2. Native Rust vs Python Sylvester FWHT speedup (`fwht_rust_speedup_milli`) when `BRIDGE.fwht_f32` is present.
3. Real DIMACS `PHP(21, 20)` Delsarte-Krawtchouk UNSAT refutation latency (`php21_unsat_ms`).
4. Real 64-qubit ZX $H$-frame Clifford collapse (`bqp64_collapse_ms`) & 8-qubit brickwork
   $\mathbb{Q}(\sqrt{2})$ Hankel cut-rank + sliding-patch $H^1=0$ blindness latency (`bqp8_hankel_ms`).
5. NAT-proof outbound-only WAN Inversion Relay (`HttpInversionRelay` over Bearer-gated `VLDaemonHTTPServer`)
   zero-trust verification (`wan_relay_verified_slices`, `wan_relay_refused_tampered`).
6. Real-token `InternetVIDataset` online contrastive learning + Stage 15 $H^1$ surgery MRR gain
   (`internet_vi_mrr_gain_ppm`).

Emits and independently verifies the exact 15-key zero-float canonical schema
`vl.benchmark-scorecard.v1` (25th schema across `verifiers/audit.py` and `verifiers/audit.mjs`).
"""

from __future__ import annotations

from collections.abc import Mapping
import inspect
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from vl.accel import BRIDGE
from vl.authority import AuthorityRefusedError
from vl.canonical import MAX_SAFE_INTEGER, Ed25519Keypair, domain_digest
from vl.capsule import KeyStateCapsule, encode_vlkc_binary

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_SCORECARD_SCHEMA: str = "vl.benchmark-scorecard.v1"

BENCHMARK_SCORECARD_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "scorecard_id",
        "platform",
        "rust_native_loaded",
        "wasm_zero_import_verified",
        "vlkc_jump_us",
        "fwht_rust_speedup_milli",
        "php21_unsat_ms",
        "bqp64_collapse_ms",
        "bqp8_hankel_ms",
        "wan_relay_verified_slices",
        "wan_relay_refused_tampered",
        "internet_vi_mrr_gain_ppm",
        "all_checks_passed",
        "receipt_digest",
    }
)

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _ensure_workspace_root() -> None:
    ws = str(WORKSPACE_ROOT)
    if ws not in sys.path:
        sys.path.insert(0, ws)
    algo_root = WORKSPACE_ROOT.parent / "algosolve"
    if (algo_root / "algosolve" / "__init__.py").is_file():
        algo_str = str(algo_root)
        if algo_str not in sys.path:
            sys.path.insert(0, algo_str)
        existing = sys.modules.get("algosolve")
        if existing is not None and not hasattr(existing, "InvariantTaxonomy"):
            sys.modules.pop("algosolve", None)


def _req_strict_bool(val: Any, label: str) -> bool:
    if type(val) is not bool:
        raise AuthorityRefusedError(f"{label} must be a strict boolean.")
    return val


def _req_safe_int(val: Any, label: str, *, lo: int, hi: int = MAX_SAFE_INTEGER) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise AuthorityRefusedError(f"{label} must be a canonical safe integer in [{lo}, {hi}].")
    return val


def _req_nonempty_str(val: Any, label: str) -> str:
    if type(val) is not str or not val.strip():
        raise AuthorityRefusedError(f"{label} must be a non-empty string.")
    return val


# ============================================================================
# 1. Canonical 15-Key `vl.benchmark-scorecard.v1` Builder & Verifier
# ============================================================================


def build_benchmark_scorecard(
    *,
    scorecard_id: str,
    platform_name: str,
    rust_native_loaded: bool,
    wasm_zero_import_verified: bool,
    vlkc_jump_us: int,
    fwht_rust_speedup_milli: int,
    php21_unsat_ms: int,
    bqp64_collapse_ms: int,
    bqp8_hankel_ms: int,
    wan_relay_verified_slices: int,
    wan_relay_refused_tampered: int,
    internet_vi_mrr_gain_ppm: int,
    all_checks_passed: bool,
) -> dict[str, Any]:
    """Build and self-verify an exact 15-key zero-float `vl.benchmark-scorecard.v1` receipt."""
    body: dict[str, Any] = {
        "all_checks_passed": _req_strict_bool(all_checks_passed, "all_checks_passed"),
        "bqp64_collapse_ms": _req_safe_int(bqp64_collapse_ms, "bqp64_collapse_ms", lo=0),
        "bqp8_hankel_ms": _req_safe_int(bqp8_hankel_ms, "bqp8_hankel_ms", lo=0),
        "fwht_rust_speedup_milli": _req_safe_int(fwht_rust_speedup_milli, "fwht_rust_speedup_milli", lo=0),
        "internet_vi_mrr_gain_ppm": _req_safe_int(
            internet_vi_mrr_gain_ppm, "internet_vi_mrr_gain_ppm", lo=-1_000_000, hi=1_000_000
        ),
        "php21_unsat_ms": _req_safe_int(php21_unsat_ms, "php21_unsat_ms", lo=0),
        "platform": _req_nonempty_str(platform_name, "platform"),
        "rust_native_loaded": _req_strict_bool(rust_native_loaded, "rust_native_loaded"),
        "schema": BENCHMARK_SCORECARD_SCHEMA,
        "scorecard_id": _req_nonempty_str(scorecard_id, "scorecard_id"),
        "vlkc_jump_us": _req_safe_int(vlkc_jump_us, "vlkc_jump_us", lo=0),
        "wan_relay_refused_tampered": _req_safe_int(
            wan_relay_refused_tampered, "wan_relay_refused_tampered", lo=0
        ),
        "wan_relay_verified_slices": _req_safe_int(
            wan_relay_verified_slices, "wan_relay_verified_slices", lo=0
        ),
        "wasm_zero_import_verified": _req_strict_bool(
            wasm_zero_import_verified, "wasm_zero_import_verified"
        ),
    }
    receipt = {**body, "receipt_digest": domain_digest(BENCHMARK_SCORECARD_SCHEMA, body)}
    ok, errs = verify_benchmark_scorecard(receipt)
    if not ok:
        raise AuthorityRefusedError(f"Invalid benchmark scorecard: {'; '.join(errs)}")
    return receipt


def verify_benchmark_scorecard(receipt: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed verifier matching `verifiers/audit.py` and `verifiers/audit.mjs` semantics."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["receipt must be a mapping"]
    if set(receipt.keys()) != BENCHMARK_SCORECARD_REQUIRED_KEYS:
        return False, ["missing or unexpected top-level keys for vl.benchmark-scorecard.v1"]
    if receipt.get("schema") != BENCHMARK_SCORECARD_SCHEMA:
        errors.append(f"invalid schema: {receipt.get('schema')!r}")

    for sfield in ("scorecard_id", "platform"):
        val = receipt.get(sfield)
        if type(val) is not str or not val.strip():
            errors.append(f"{sfield} must be a non-empty string")

    for bfield in ("rust_native_loaded", "wasm_zero_import_verified", "all_checks_passed"):
        if type(receipt.get(bfield)) is not bool:
            errors.append(f"{bfield} must be a strict boolean")

    for ifield in (
        "vlkc_jump_us",
        "fwht_rust_speedup_milli",
        "php21_unsat_ms",
        "bqp64_collapse_ms",
        "bqp8_hankel_ms",
        "wan_relay_verified_slices",
        "wan_relay_refused_tampered",
    ):
        val = receipt.get(ifield)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > MAX_SAFE_INTEGER:
            errors.append(f"{ifield} must be a safe non-negative integer")

    mrr_gain = receipt.get("internet_vi_mrr_gain_ppm")
    if isinstance(mrr_gain, bool) or not isinstance(mrr_gain, int) or not (-1_000_000 <= mrr_gain <= 1_000_000):
        errors.append("internet_vi_mrr_gain_ppm must be an integer in [-1000000, 1000000]")

    decl_dg = receipt.get("receipt_digest")
    if type(decl_dg) is not str or _HEX64_RE.fullmatch(decl_dg) is None:
        errors.append("receipt_digest must be a 64-char lowercase hex SHA-256 digest")

    if errors:
        return False, errors

    if not receipt["rust_native_loaded"] and receipt["fwht_rust_speedup_milli"] != 0:
        errors.append("fwht_rust_speedup_milli must be 0 when rust_native_loaded is false")
    if receipt["all_checks_passed"]:
        if receipt["wan_relay_verified_slices"] < 1:
            errors.append("all_checks_passed=true requires wan_relay_verified_slices >= 1")
        if receipt["wan_relay_refused_tampered"] < 1:
            errors.append("all_checks_passed=true requires wan_relay_refused_tampered >= 1")
        if receipt["internet_vi_mrr_gain_ppm"] < 0:
            errors.append("all_checks_passed=true requires internet_vi_mrr_gain_ppm >= 0")

    body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    exp_dg = domain_digest(BENCHMARK_SCORECARD_SCHEMA, body)
    if decl_dg != exp_dg:
        errors.append("receipt_digest mismatch")

    return len(errors) == 0, errors


# ============================================================================
# 2. Pure-Python + Optional Node Zero-Import WASM Verification
# ============================================================================


def _read_leb128_u32(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf) and shift < 35:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return result, pos
        shift += 7
    raise ValueError("Truncated or malformed LEB128 u32 in WASM binary.")


def verify_wasm_zero_imports(wasm_path: Path | None = None) -> tuple[bool, dict[str, Any]]:
    """Verify `vl_wasm.wasm` exists, is valid WebAssembly v1, and declares ZERO imports."""
    candidates = (
        [wasm_path]
        if wasm_path is not None
        else [
            WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm",
            WORKSPACE_ROOT / "web" / "vl_wasm.wasm",
        ]
    )
    found: Path | None = next((p for p in candidates if p is not None and p.is_file()), None)
    if found is None:
        return False, {"found": False, "imports": None, "wasm_bytes": 0}

    raw = found.read_bytes()
    if len(raw) < 8 or raw[:8] != b"\x00asm\x01\x00\x00\x00":
        return False, {"found": True, "path": str(found), "reason": "bad_wasm_magic", "wasm_bytes": len(raw)}

    import_count = 0
    pos = 8
    try:
        while pos < len(raw):
            sec_id = raw[pos]
            pos += 1
            sec_size, pos = _read_leb128_u32(raw, pos)
            if pos + sec_size > len(raw):
                return False, {"found": True, "path": str(found), "reason": "truncated_section", "wasm_bytes": len(raw)}
            if sec_id == 2:  # WASM Import Section
                cnt, _ = _read_leb128_u32(raw, pos)
                import_count += cnt
            pos += sec_size
    except ValueError as exc:
        return False, {"found": True, "path": str(found), "reason": str(exc), "wasm_bytes": len(raw)}

    node_verified: bool | None = None
    node_bin = shutil.which("node")
    if node_bin is not None:
        try:
            proc = subprocess.run(
                [
                    node_bin,
                    "-e",
                    (
                        "const fs=require('node:fs');"
                        "const m=new WebAssembly.Module(fs.readFileSync(process.argv[1]));"
                        "console.log(JSON.stringify({imports:WebAssembly.Module.imports(m).length,"
                        "exports:WebAssembly.Module.exports(m).length}));"
                    ),
                    str(found),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                node_info = json.loads(proc.stdout)
                node_verified = int(node_info.get("imports", -1)) == 0
                if not node_verified:
                    import_count = max(import_count, int(node_info.get("imports", 1)))
        except Exception:
            node_verified = None

    ok = import_count == 0 and (node_verified is not False)
    return ok, {
        "found": True,
        "imports": import_count,
        "node_cross_verified": node_verified,
        "path": str(found),
        "wasm_bytes": len(raw),
    }


# ============================================================================
# 3. Live Empirical Stack Benchmarks
# ============================================================================


def _bench_vlkc_jump(*, steps: int = 10**12, reps: int = 25) -> dict[str, Any]:
    cap = KeyStateCapsule.from_lcg(
        capsule_id="bench.vlkc.1e12",
        a=1103515245,
        c=12345,
        modulus=1 << 31,
        x0=42,
        origin=0,
        stride=1,
        tick=0,
    )
    raw_in = encode_vlkc_binary(cap)
    out_native, sha_native = BRIDGE.capsule_step_binary(raw_in, steps, force_python=False)
    out_py, sha_py = BRIDGE.capsule_step_binary(raw_in, steps, force_python=True)
    bit_identical = (out_native == out_py) and (sha_native == sha_py)

    # Timed benchmark over `reps` 10^12-step jumps
    t0 = time.perf_counter_ns()
    for _ in range(reps):
        BRIDGE.capsule_step_binary(raw_in, steps, force_python=False)
    elapsed_ns = time.perf_counter_ns() - t0
    avg_us = max(1, int(round((elapsed_ns / reps) / 1000.0))) if elapsed_ns > 0 else 0
    return {
        "bit_identical": bit_identical,
        "reps": reps,
        "steps": steps,
        "vlkc_jump_us": avg_us,
        "wire_sha256": sha_native,
    }


def _invoke_bridge_fwht(mat_f32: Any, *, force_python: bool | None = None) -> Any:
    """Gracefully invoke `BRIDGE.fwht_f32` regardless of exact keyword conventions."""
    import numpy as np

    fn = getattr(BRIDGE, "fwht_f32")
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {}
    if "normalize" in sig.parameters:
        kwargs["normalize"] = True
    if "in_place" in sig.parameters:
        kwargs["in_place"] = False
    if force_python is not None and "force_python" in sig.parameters:
        kwargs["force_python"] = force_python
    res = fn(mat_f32, **kwargs)
    return np.asarray(res, dtype=np.float32)


def _bench_fwht_speedup(*, rows: int = 64, cols: int = 256, reps: int = 20) -> dict[str, Any]:
    _ensure_workspace_root()
    import numpy as np
    from adapters.intelligence.eg2_fleet import fwht_axis0

    rng = np.random.default_rng(1801)
    mat = np.ascontiguousarray(rng.standard_normal((rows, cols)), dtype=np.float32)
    scale = np.float64(1.0 / np.sqrt(rows))

    # Reference Python/NumPy Sylvester FWHT
    ref = (fwht_axis0(mat) * scale).astype(np.float32)

    if not BRIDGE.is_native_loaded or not hasattr(BRIDGE, "fwht_f32"):
        return {
            "fwht_rust_speedup_milli": 0,
            "native_fwht_available": False,
            "parity_ok": True,
            "shape": [rows, cols],
        }

    lib = getattr(BRIDGE, "_lib", None)
    if lib is None or not hasattr(lib, "vl_fwht_f32"):
        return {
            "fwht_rust_speedup_milli": 0,
            "native_fwht_available": False,
            "parity_ok": True,
            "shape": [rows, cols],
        }

    # Warmup & numerical parity verification
    rust_out = _invoke_bridge_fwht(mat, force_python=False)
    max_err = float(np.max(np.abs(rust_out - ref)))
    parity_ok = max_err < 1e-4

    # Benchmark Python/NumPy baseline vs native Rust `vl_fwht_f32`
    t0_py = time.perf_counter_ns()
    for _ in range(reps):
        _ = fwht_axis0(mat) * scale
    py_ns = max(1, time.perf_counter_ns() - t0_py)

    t0_rs = time.perf_counter_ns()
    for _ in range(reps):
        _ = _invoke_bridge_fwht(mat, force_python=False)
    rs_ns = max(1, time.perf_counter_ns() - t0_rs)

    speedup_milli = max(1, int(round(1000.0 * (py_ns / rs_ns))))
    return {
        "fwht_rust_speedup_milli": speedup_milli,
        "max_abs_err": round(max_err, 8),
        "native_fwht_available": True,
        "parity_ok": parity_ok,
        "python_us": round((py_ns / reps) / 1000.0, 2),
        "rust_us": round((rs_ns / reps) / 1000.0, 2),
        "shape": [rows, cols],
    }


def _bench_php21_unsat() -> dict[str, Any]:
    _ensure_workspace_root()
    from adapters.algosolve_bridge import QStarNavigator, format_dimacs_cnf, generate_php_cnf

    n_vars, clauses = generate_php_cnf(21, 20)
    dimacs = format_dimacs_cnf(n_vars, clauses, comment="Stage 18 Benchmark PHP(21,20)")
    nav = QStarNavigator()
    t0 = time.perf_counter()
    res = nav.navigate_dimacs(dimacs)
    elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
    ok = (res.verdict == "UNSAT") and bool(res.independent_verified)
    return {
        "clauses": len(clauses),
        "independent_verified": bool(res.independent_verified),
        "n_vars": n_vars,
        "ok": ok,
        "php21_unsat_ms": elapsed_ms,
        "solver_backend": str(res.receipt.get("solver_backend", "")),
        "verdict": res.verdict,
    }


def _bench_bqp_circuits() -> dict[str, Any]:
    _ensure_workspace_root()
    from adapters.algosolve_bridge import (
        make_brickwork_8q_circuit,
        make_interleaved_64q_clifford_t_circuit,
        profile_bqp_circuit,
    )

    gates64 = make_interleaved_64q_clifford_t_circuit(64)
    t0_64 = time.perf_counter()
    res64 = profile_bqp_circuit(64, gates64, name="bench-64q-zx", seed=42)
    ms_64 = max(0, int(round((time.perf_counter() - t0_64) * 1000.0)))
    ok_64 = (
        res64.get("verdict") == "EXACT"
        and int(res64.get("effective_t_count", -1)) == 0
        and bool(res64.get("independent_verified"))
    )

    gates8 = make_brickwork_8q_circuit(layers=4)
    t0_8 = time.perf_counter()
    res8 = profile_bqp_circuit(
        8,
        gates8,
        name="bench-8q-brickwork",
        rank_budget=6,
        max_exact_qubits=8,
        patch_widths=(2, 3, 4),
        seed=42,
    )
    ms_8 = max(0, int(round((time.perf_counter() - t0_8) * 1000.0)))
    ok_8 = (
        res8.get("verdict") == "OBSTRUCTED"
        and bool(res8.get("local_h1_blind"))
        and bool(res8.get("independent_verified"))
    )

    return {
        "bqp64_collapse_ms": ms_64,
        "bqp64_ok": ok_64,
        "bqp64_verdict": res64.get("verdict"),
        "bqp8_hankel_ms": ms_8,
        "bqp8_local_h1_blind": bool(res8.get("local_h1_blind")),
        "bqp8_mid_cut_rank": int(res8.get("mid_cut_rank", 0)),
        "bqp8_ok": ok_8,
        "bqp8_verdict": res8.get("verdict"),
    }


def _bench_wan_relay() -> dict[str, Any]:
    _ensure_workspace_root()
    from adapters.fab16m_mesh.wan_relay import (
        HttpInversionRelay,
        WanRelayCoordinator,
        WanRelayWorker,
    )
    from vl.daemon import VLDaemonHTTPServer, VLDaemonRuntime

    cap_lcg = KeyStateCapsule.from_lcg(
        capsule_id="bench.wan.lcg",
        a=1103515245,
        c=12345,
        modulus=1 << 31,
        x0=42,
        origin=0,
        stride=1,
        tick=10,
    )
    cap_z32 = KeyStateCapsule.from_affine_z32(
        capsule_id="bench.wan.z32",
        values=[7, 13, 1],
        matrix=[[1, 1, 3], [0, 1, 5], [0, 0, 1]],
        origin=0,
        stride=1,
        tick=5,
    )
    cap_lcg2 = KeyStateCapsule.from_lcg(
        capsule_id="bench.wan.lcg2",
        a=1664525,
        c=1013904223,
        modulus=1 << 31,
        x0=99,
        origin=0,
        stride=1,
        tick=20,
    )

    coord_kp = Ed25519Keypair.from_seed(bytes.fromhex("11" * 32))
    honest_kp = Ed25519Keypair.from_seed(bytes.fromhex("22" * 32))
    rogue_kp = Ed25519Keypair.from_seed(bytes.fromhex("33" * 32))

    token = "stage18-bench-relay-token"
    with tempfile.TemporaryDirectory(prefix="vl_bench_relay_") as tmpdir:
        rt = VLDaemonRuntime(Path(tmpdir) / "daemon")
        srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
        base_url = srv.start_background()
        try:
            relay_client = HttpInversionRelay(base_url, auth_token=token, allowed_hosts=("127.0.0.1",))
            coord = WanRelayCoordinator(
                relay_client,
                coordinator_id="bench-coord",
                keypair=coord_kp,
                trusted_worker_pubkeys={
                    "honest-worker": honest_kp.public_key_hex,
                    "rogue-worker": rogue_kp.public_key_hex,
                },
                channel="bench",
            )
            honest = WanRelayWorker(
                relay_client,
                worker_id="honest-worker",
                keypair=honest_kp,
                trusted_coordinator_pubkeys={"bench-coord": coord_kp.public_key_hex},
                channel="bench",
            )
            rogue = WanRelayWorker(
                relay_client,
                worker_id="rogue-worker",
                keypair=rogue_kp,
                trusted_coordinator_pubkeys={"bench-coord": coord_kp.public_key_hex},
                channel="bench",
            )

            p1 = coord.publish_slice(
                slice_id="bench-s1", locus_id=42, vlkc_wire_bytes=encode_vlkc_binary(cap_lcg), delta_steps=1000
            )
            p2 = coord.publish_slice(
                slice_id="bench-s2", locus_id=8_388_608, vlkc_wire_bytes=encode_vlkc_binary(cap_z32), delta_steps=500
            )
            p3 = coord.publish_slice(
                slice_id="bench-s3", locus_id=16_777_215, vlkc_wire_bytes=encode_vlkc_binary(cap_lcg2), delta_steps=750
            )
            assert honest.poll_and_execute_once(tamper_output=False) is not None
            assert honest.poll_and_execute_once(tamper_output=False) is not None
            assert rogue.poll_and_execute_once(tamper_output=True) is not None

            summary = coord.collect_and_verify(max_items=10)
            ok = (summary["verified_slices"] == 2) and (summary["refused_tampered"] == 1)
            return {
                "max_token_bytes": max(p1["token_bytes"], p2["token_bytes"], p3["token_bytes"]),
                "ok": ok,
                "wan_relay_refused_tampered": int(summary["refused_tampered"]),
                "wan_relay_verified_slices": int(summary["verified_slices"]),
            }
        finally:
            srv.stop()


def _bench_internet_vi_mrr() -> dict[str, Any]:
    _ensure_workspace_root()
    from adapters.intelligence.internet_vi import run_internet_vi_session

    docs = {
        "https://bench.virtual-layer.local/virtual-layer": (
            "# Virtual Layer\n"
            "The Virtual Layer treats external spaces as bounded virtual memory with canonical zero-float receipts, "
            "exact rational coboundary sheaf cohomology, Fredholm obstruction witnesses, and ReceiverHypervisor authority bounds."
        ),
        "https://bench.virtual-layer.local/filevisor": (
            "# FileVisor\n"
            "FileVisor provides a headless transactional observation runtime with RevisionPin ETag contracts, "
            "crash-safe FVJR binary journaling, SQLite lineage authority, and SourcePinDriftError invalidation."
        ),
        "https://bench.virtual-layer.local/e-cpu": (
            "# E-CPU\n"
            "E-CPU executes active path-encoded transit computation across L2 carriers, L3 TTL hops, "
            "kernel cBPF packet filters, and associative commutative log-sum-exp flash stream reductions."
        ),
        "https://bench.virtual-layer.local/structural-vision": (
            "# Structural Vision\n"
            "Structural Vision observes spreadsheets and documents via inspectable latent structural models, "
            "exact affine dual obstruction certificates, and weighted matroid greedy probe acquisition."
        ),
        "https://bench.virtual-layer.local/algosolve": (
            "# AlgoSolve\n"
            "AlgoSolve combines C11 OpenMP strategies, pigeonhole Krawtchouk dual polynomial refutations, "
            "ZX Hadamard-frame stabilizer collapse, and Q(sqrt(2)) brickwork Hankel cut-rank profiles."
        ),
    }
    eval_queries = [
        ("virtual memory bounded space", "https://bench.virtual-layer.local/virtual-layer"),
        ("rational coboundary witness", "https://bench.virtual-layer.local/virtual-layer"),
        ("transactional runtime ETag", "https://bench.virtual-layer.local/filevisor"),
        ("journal lineage drift", "https://bench.virtual-layer.local/filevisor"),
        ("transit hops packet filter", "https://bench.virtual-layer.local/e-cpu"),
        ("commutative stream reduction", "https://bench.virtual-layer.local/e-cpu"),
        ("spreadsheets latent affine", "https://bench.virtual-layer.local/structural-vision"),
        ("matroid greedy probe", "https://bench.virtual-layer.local/structural-vision"),
        ("pigeonhole dual refutation", "https://bench.virtual-layer.local/algosolve"),
        ("stabilizer brickwork rank", "https://bench.virtual-layer.local/algosolve"),
    ]
    res = run_internet_vi_session(
        offline_documents=docs,
        eval_queries=eval_queries,
        train=True,
        revalidate=False,
        max_local_bytes=4096,
        max_bytes_per_url=8192,
        vi_session_id="bench-stage18-ivi",
        seed=1701,
    )
    rcpt = res["receipt"]
    mrr_before = int(rcpt["mrr_before_ppm"])
    mrr_after = int(rcpt["mrr_after_ppm"])
    gain_ppm = mrr_after - mrr_before
    ok = (int(rcpt["surgery_h1_after"]) == 0) and (gain_ppm >= 0)
    return {
        "internet_vi_mrr_gain_ppm": gain_ppm,
        "mrr_after_ppm": mrr_after,
        "mrr_before_ppm": mrr_before,
        "ok": ok,
        "surgery_h1_after": int(rcpt["surgery_h1_after"]),
        "tokenizer_kind": str(rcpt["tokenizer_kind"]),
        "tokens_indexed": int(rcpt["tokens_indexed"]),
    }


def _bench_pslm_motion() -> dict[str, Any]:
    _ensure_workspace_root()
    from adapters.intelligence.pslm_runtime import run_pslm_motion_benchmark

    return run_pslm_motion_benchmark()


def run_benchmark_suite(
    *,
    scorecard_id: str | None = None,
    vlkc_reps: int = 25,
    fwht_reps: int = 20,
) -> dict[str, Any]:
    """Execute the full Stage 18 empirical benchmark suite and emit a verified `vl.benchmark-scorecard.v1`."""
    t_total = time.perf_counter()
    rust_loaded = bool(BRIDGE.is_native_loaded)
    wasm_ok, wasm_info = verify_wasm_zero_imports()
    vlkc_res = _bench_vlkc_jump(steps=10**12, reps=vlkc_reps)
    fwht_res = _bench_fwht_speedup(rows=64, cols=256, reps=fwht_reps)
    php_res = _bench_php21_unsat()
    bqp_res = _bench_bqp_circuits()
    wan_res = _bench_wan_relay()
    ivi_res = _bench_internet_vi_mrr()
    pslm_res = _bench_pslm_motion()

    all_passed = bool(
        vlkc_res["bit_identical"]
        and fwht_res["parity_ok"]
        and php_res["ok"]
        and bqp_res["bqp64_ok"]
        and bqp_res["bqp8_ok"]
        and wan_res["ok"]
        and ivi_res["ok"]
        and pslm_res["ok"]
    )
    plat = f"{sys.platform}-{platform.machine() or 'unknown'}".lower()
    sc_id = scorecard_id or f"vl-bench-{plat}"

    receipt = build_benchmark_scorecard(
        scorecard_id=sc_id,
        platform_name=plat,
        rust_native_loaded=rust_loaded,
        wasm_zero_import_verified=wasm_ok,
        vlkc_jump_us=int(vlkc_res["vlkc_jump_us"]),
        fwht_rust_speedup_milli=int(fwht_res["fwht_rust_speedup_milli"]),
        php21_unsat_ms=int(php_res["php21_unsat_ms"]),
        bqp64_collapse_ms=int(bqp_res["bqp64_collapse_ms"]),
        bqp8_hankel_ms=int(bqp_res["bqp8_hankel_ms"]),
        wan_relay_verified_slices=int(wan_res["wan_relay_verified_slices"]),
        wan_relay_refused_tampered=int(wan_res["wan_relay_refused_tampered"]),
        internet_vi_mrr_gain_ppm=int(ivi_res["internet_vi_mrr_gain_ppm"]),
        all_checks_passed=all_passed,
    )

    return {
        "details": {
            "bqp": bqp_res,
            "fwht": fwht_res,
            "internet_vi": ivi_res,
            "php21": php_res,
            "pslm_motion": pslm_res,
            "total_elapsed_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
            "vlkc": vlkc_res,
            "wan_relay": wan_res,
            "wasm": wasm_info,
        },
        "receipt": receipt,
        "status": "PASS" if all_passed else "FAIL",
    }


def format_scorecard_markdown(
    scorecard: Mapping[str, Any],
    details: Mapping[str, Any] | None = None,
) -> str:
    """Format a verified `vl.benchmark-scorecard.v1` receipt as a clean Markdown table."""
    speedup_x = (
        f"{int(scorecard['fwht_rust_speedup_milli']) / 1000.0:.3f}x"
        if int(scorecard["fwht_rust_speedup_milli"]) > 0
        else "n/a (fallback)"
    )
    lines = [
        "# The Virtual Layer — Reproducible Benchmark Scorecard (`vl.benchmark-scorecard.v1`)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Scorecard ID | `{scorecard['scorecard_id']}` |",
        f"| Platform | `{scorecard['platform']}` |",
        f"| Native Rust `vl-core` Loaded | `{scorecard['rust_native_loaded']}` |",
        f"| Zero-Import `vl_wasm.wasm` Verified | `{scorecard['wasm_zero_import_verified']}` |",
        f"| `VLKC` $10^{{12}}$-step Jump Latency | `{scorecard['vlkc_jump_us']} us` |",
        f"| Rust vs Python Sylvester FWHT Speedup | `{scorecard['fwht_rust_speedup_milli']} milli ({speedup_x})` |",
        f"| DIMACS `PHP(21,20)` Krawtchouk UNSAT | `{scorecard['php21_unsat_ms']} ms` |",
        f"| 64-Qubit ZX $H$-Frame Collapse | `{scorecard['bqp64_collapse_ms']} ms` |",
        f"| 8-Qubit Brickwork $\\mathbb{{Q}}(\\sqrt{{2}})$ Hankel | `{scorecard['bqp8_hankel_ms']} ms` |",
        f"| WAN Relay Verified Slices | `{scorecard['wan_relay_verified_slices']}` |",
        f"| WAN Relay Tampered Refused | `{scorecard['wan_relay_refused_tampered']}` |",
        f"| `InternetVIDataset` MRR Gain | `{scorecard['internet_vi_mrr_gain_ppm']} ppm` |",
        f"| All Checks Passed | `{scorecard['all_checks_passed']}` |",
        f"| Canonical Receipt Digest | `{scorecard['receipt_digest']}` |",
    ]
    if details and "pslm_motion" in details:
        pm = details["pslm_motion"]
        lines.append(
            f"| In-Motion `PSLM` Axioms / Entailed / Runtime | `{pm['axiom_count_admitted']} / {pm['entailed_prop_count']} / {pm['elapsed_ms']} ms` |"
        )
    if details and "total_elapsed_ms" in details:
        lines.append(f"| Total Harness Runtime | `{details['total_elapsed_ms']} ms` |")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "BENCHMARK_SCORECARD_REQUIRED_KEYS",
    "BENCHMARK_SCORECARD_SCHEMA",
    "_bench_pslm_motion",
    "build_benchmark_scorecard",
    "format_scorecard_markdown",
    "run_benchmark_suite",
    "verify_benchmark_scorecard",
    "verify_wasm_zero_imports",
]
