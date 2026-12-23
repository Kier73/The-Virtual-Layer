"""Stage 22 (U1.2): Proof-Carrying Silicon — Q16Network -> vDNA -> WASM0 -> Verilog RTL.

Compiles any verified `Q16Network` skill cartridge directly into synthesizable zero-float
Verilog-2001 RTL (`vl_q16_skill_tile.v`) + deterministic testbench, and executes a strict
4-way bit-exact parity audit across:
  1. Python reference `tempsynth.q16.Q16Network.run_q16`
  2. Python vDNA-Lang ribosome `vdna_ref.execute_strand`
  3. Node.js 0-import WebAssembly micro-VM `vdna_vm_v3.wasm` (`imports == 0`)
  4. Hardware RTL simulation via `iverilog -g2001 -Wall` + `vvp` (native or WSL2)
     plus optional Yosys zero-FP cell verification & mandatory static zero-FP AST/token audit.

Emits canonical dual-audited schema #32: `vl.silicon-skill-receipt.v1` (`contains_float = false`).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vl.canonical import domain_digest, sha256_hex

from .rtl_verify import _windows_to_wsl_path, detect_iverilog_backend

SILICON_SKILL_RECEIPT_SCHEMA: str = "vl.silicon-skill-receipt.v1"
STATUS_VERIFIED: str = "VERIFIED_FOUR_WAY_SILICON_PARITY"
STATUS_REFUSED_PARITY: str = "REFUSED_PARITY_MISMATCH"
STATUS_REFUSED_FLOAT: str = "REFUSED_FLOAT_CONTAMINATION"
STATUS_REFUSED_SIMULATOR: str = "REFUSED_SIMULATOR_UNAVAILABLE"

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
_VEC_LINE_RE = re.compile(r"\AVEC\s+(\d+):\s+([-\d\s]+)\Z")


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _ensure_sibling_imports() -> tuple[Path, Path]:
    ws = _workspace_root()
    temp_root = ws / "temp-main"
    vdna_stage1 = ws / "vDNA-Lang" / "reference" / "stage1"
    for p in (str(temp_root), str(vdna_stage1)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return temp_root, ws / "vDNA-Lang"


def extreme_i32_stress_vectors(input_size: int) -> list[list[int]]:
    """Deterministic extreme Int32 & ties-to-even Q16.16 stress vectors for any input width."""
    if type(input_size) is not int or input_size < 1:
        raise ValueError(f"input_size must be a positive int, got {input_size!r}")
    anchors = [
        0,
        1,
        -1,
        32768,      # +0.5 (exact half-LSB tie trigger)
        -32768,     # -0.5
        65536,      # +1.0
        -65536,     # -1.0
        98304,      # +1.5 (pwl_tanh knee)
        -98304,     # -1.5
        _I32_MAX,   # +2147483647 (saturation boundary)
        _I32_MIN,   # -2147483648 (2's complement asymmetry boundary)
        3,          # odd tie trigger (3 * 32768 -> 2)
        -3,         # negative odd tie trigger (-3 * 32768 -> -2)
        131072,     # +2.0
        -131072,    # -2.0
    ]
    vecs: list[list[int]] = []
    # Diagonal constant extreme vectors
    for v in (0, 1, -1, 32768, -32768, 65536, -65536, _I32_MAX, _I32_MIN):
        vecs.append([v] * input_size)
    # Mixed rotating anchor vectors (guaranteed to test cross-term asymmetry)
    for shift in range(len(anchors)):
        vecs.append([anchors[(shift + j) % len(anchors)] for j in range(input_size)])
    # Deduplicate preserving deterministic order
    seen: set[tuple[int, ...]] = set()
    unique: list[list[int]] = []
    for vec in vecs:
        key = tuple(vec)
        if key not in seen:
            seen.add(key)
            unique.append(vec)
    return unique


def _build_self_contained_orf(payload_bytes: bytes, vec: Sequence[int]) -> bytes:
    """Prepend `OP_IMM_32 x_i; OP_SLOT_SET i` inside the ORF right after the 13-byte ORF header."""
    if len(payload_bytes) < 14 or payload_bytes[0] != 0x03:
        raise ValueError("Invalid vDNA-Lang ORF payload header")
    preamble = bytearray()
    for i, x in enumerate(vec):
        preamble.append(0x18)  # OP_IMM_32
        preamble.extend(struct.pack("<i", int(x)))
        preamble.append(0x25)  # OP_SLOT_SET
        preamble.append(i & 31)
    hdr = bytearray(payload_bytes[:13])
    old_atp = struct.unpack_from("<I", hdr, 9)[0]
    new_atp = min(0xFFFF_FFFF, old_atp + len(vec) * 8 + 64)
    struct.pack_into("<I", hdr, 9, new_atp)
    return bytes(hdr) + bytes(preamble) + payload_bytes[13:]


def run_vdna_wasm0_batch(
    wasm_path: Path,
    payload_bytes: bytes,
    output_slots: Sequence[int],
    vectors: Sequence[Sequence[int]],
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Execute all vectors in one Node.js 0-import `vdna_vm_v3.wasm` instantiation."""
    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("node runtime not found on PATH for 0-import WASM verification")
    orfs_hex = [_build_self_contained_orf(payload_bytes, vec).hex() for vec in vectors]
    js_driver = r"""
import fs from 'fs';
const wasmPath = process.argv[1];
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const wasmBytes = fs.readFileSync(wasmPath);
const mod = await WebAssembly.compile(wasmBytes);
const imports = WebAssembly.Module.imports(mod).length;
if (imports !== 0) {
  console.log(JSON.stringify({error: 'NON_ZERO_WASM_IMPORTS', imports}));
  process.exit(2);
}
const results = [];
for (const hex of req.orfs) {
  const inst = await WebAssembly.instantiate(mod, {});
  const ex = inst.exports;
  const mem = new Uint8Array(ex.memory.buffer);
  const dv = new DataView(ex.memory.buffer);
  const orf = Buffer.from(hex, 'hex');
  mem.set(orf, 0x8000);
  const rc = ex.vdna_exec_payload(0x8000, orf.length, 1000000, 0, 0);
  if (rc !== 0) {
    console.log(JSON.stringify({error: 'WASM_EXEC_FAILED', rc, index: results.length}));
    process.exit(3);
  }
  const vals = req.output_slots.map((s) => Number(dv.getBigInt64(0x6000 + s * 8, true)));
  results.push(vals);
}
console.log(JSON.stringify({imports, outputs: results}));
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", js_driver, str(wasm_path)],
        input=json.dumps({"orfs": orfs_hex, "output_slots": list(output_slots)}),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"0-import vdna_vm_v3.wasm execution failed (rc={proc.returncode}): "
            f"{proc.stdout.strip()} {proc.stderr.strip()}"
        )
    parsed = json.loads(proc.stdout.strip())
    if parsed.get("imports") != 0:
        raise RuntimeError(f"Expected 0 WASM imports, got {parsed.get('imports')}")
    return parsed


def _check_yosys_backend(mode: str, *, timeout_s: float = 10.0) -> tuple[bool, str | None]:
    if mode == "native":
        yb = shutil.which("yosys")
        return (yb is not None, yb)
    if os.name == "nt":
        wsl_bin = shutil.which("wsl")
        if wsl_bin:
            proc = subprocess.run(
                [wsl_bin, "-e", "which", "yosys"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return (True, proc.stdout.strip().splitlines()[0])
    return (False, None)


def run_verilog_rtl_simulation(
    verilog_source: str,
    tb_source: str,
    expected_vector_count: int,
    output_size: int,
    *,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Compile and simulate Verilog-2001 RTL via `iverilog -g2001 -Wall` + `vvp` (native or WSL2)."""
    backend = detect_iverilog_backend(timeout_s=15.0)
    if not backend.get("available"):
        return {"available": False, "compiled": False, "outputs": []}

    mode = str(backend["mode"])
    yosys_avail, _ = _check_yosys_backend(mode)

    with tempfile.TemporaryDirectory(prefix="vl_q16_rtl_") as tmpdir:
        tdir = Path(tmpdir)
        rtl_file = tdir / "vl_q16_skill_tile.v"
        tb_file = tdir / "vl_q16_skill_tile_tb.v"
        vvp_file = tdir / "sim.vvp"
        rtl_file.write_text(verilog_source, encoding="utf-8", newline="\n")
        tb_file.write_text(tb_source, encoding="utf-8", newline="\n")

        if mode == "native":
            compile_cmd = [
                str(backend["iverilog"]), "-g2001", "-Wall",
                "-o", str(vvp_file), str(rtl_file), str(tb_file),
            ]
            run_cmd = [str(backend["vvp"]), str(vvp_file)]
        else:
            wsl_bin = str(backend["wsl"])
            compile_cmd = [
                wsl_bin, "-e", "iverilog", "-g2001", "-Wall",
                "-o", _windows_to_wsl_path(vvp_file),
                _windows_to_wsl_path(rtl_file),
                _windows_to_wsl_path(tb_file),
            ]
            run_cmd = [wsl_bin, "-e", "vvp", _windows_to_wsl_path(vvp_file)]

        comp = subprocess.run(
            compile_cmd, capture_output=True, text=True, timeout=timeout_s, check=False
        )
        if comp.returncode != 0:
            raise RuntimeError(
                f"iverilog compilation failed (rc={comp.returncode}): "
                f"{comp.stdout.strip()} {comp.stderr.strip()}"
            )
        warnings_text = (comp.stdout + "\n" + comp.stderr).strip()
        zero_warnings = len(warnings_text) == 0

        sim = subprocess.run(
            run_cmd, capture_output=True, text=True, timeout=timeout_s, check=False
        )
        if sim.returncode != 0:
            raise RuntimeError(
                f"vvp simulation failed (rc={sim.returncode}): "
                f"{sim.stdout.strip()} {sim.stderr.strip()}"
            )

        outputs: dict[int, list[int]] = {}
        saw_done = False
        for raw_line in sim.stdout.splitlines():
            line = raw_line.strip()
            if line == "DONE":
                saw_done = True
                continue
            m = _VEC_LINE_RE.fullmatch(line)
            if m is not None:
                idx = int(m.group(1))
                vals = [int(tok) for tok in m.group(2).split()]
                if len(vals) != output_size:
                    raise RuntimeError(
                        f"RTL output width mismatch at vector {idx}: got {len(vals)} != {output_size}"
                    )
                outputs[idx] = vals
        if not saw_done or len(outputs) != expected_vector_count:
            raise RuntimeError(
                f"Incomplete RTL simulation output: got {len(outputs)}/{expected_vector_count}, "
                f"saw_done={saw_done}"
            )
        ordered = [outputs[i] for i in range(expected_vector_count)]

        yosys_status = "NOT_INSTALLED_STATIC_AST_AUDITED"
        if yosys_avail:
            yosys_script = f"read_verilog { _windows_to_wsl_path(rtl_file) if mode != 'native' else str(rtl_file) }; proc; opt; stat"
            ycmd = (
                ["yosys", "-q", "-p", yosys_script]
                if mode == "native"
                else [str(backend["wsl"]), "-e", "yosys", "-q", "-p", yosys_script]
            )
            yp = subprocess.run(ycmd, capture_output=True, text=True, timeout=timeout_s, check=False)
            if yp.returncode == 0 and "$fp" not in yp.stdout.lower():
                yosys_status = "VERIFIED_ZERO_FP_CELLS"

        return {
            "available": True,
            "compiled": True,
            "iverilog_mode": mode,
            "iverilog_zero_warnings": zero_warnings,
            "outputs": ordered,
            "yosys_available": yosys_avail,
            "yosys_status": yosys_status,
        }


def compile_and_verify_q16_skill_to_silicon(
    network: Any,
    *,
    skill_name: str | None = None,
    module_name: str | None = None,
    extra_vectors: Sequence[Sequence[int]] = (),
    include_extreme_i32: bool = True,
    write_rtl_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile a verified `Q16Network` to Verilog-2001 RTL and prove 4-way bit-exact parity.

    Substrates verified:
      1. Python `Q16Network.run_q16`
      2. Python `vdna_ref.execute_strand`
      3. Node.js 0-import `vdna_vm_v3.wasm`
      4. `iverilog`/`vvp` Verilog-2001 RTL simulation (+ static zero-FP audit / Yosys if present)
    """
    _, vdna_root = _ensure_sibling_imports()
    import vdna_ref
    from tempsynth.lowering import lower_q16_to_vdna
    from tempsynth.rtl_lowering import emit_q16_verilog_testbench, lower_q16_to_verilog

    sname = skill_name or str(network.name)
    mname = module_name or f"vl_q16_{re.sub(r'[^A-Za-z0-9_]', '_', sname)}"

    # 1. Lower to synthesizable Verilog-2001 RTL
    rtl_art = lower_q16_to_verilog(network, module_name=mname)

    # 2. Lower to vDNA-Lang binary strand (ECC=False so raw ORF starts at byte 64)
    vdna_art = lower_q16_to_vdna(network, ecc_rs32_28=False)
    payload_bytes = vdna_art.strand_bytes[64:]
    vdna_strand_sha256 = sha256_hex(vdna_art.strand_bytes)

    # 3. Assemble test vectors
    vectors: list[list[int]] = []
    if include_extreme_i32:
        vectors.extend(extreme_i32_stress_vectors(network.input_size))
    for vec in extra_vectors:
        vectors.append([int(v) for v in vec])
    if not vectors:
        vectors.append([0] * network.input_size)

    # 4. Substrate 1: Python Q16Network
    py_outputs = [list(network.run_q16(vec)) for vec in vectors]

    # 5. Substrate 2: Python vdna_ref ribosome
    vdna_py_outputs: list[list[int]] = []
    for vec in vectors:
        res = vdna_ref.execute_strand(vdna_art.strand_bytes, init_slots=vec, atp_budget=1_000_000)
        if res.status not in (0, "OK"):
            raise RuntimeError(f"vdna_ref execution failed on vector {vec}: status={res.status}")
        vdna_py_outputs.append([int(res.slots[s]) for s in vdna_art.output_slots])

    # 6. Substrate 3: Node.js 0-import vdna_vm_v3.wasm
    wasm_path = vdna_root / "vdna_stage4" / "vdna_vm_v3.wasm"
    wasm_sha256 = hashlib.sha256(wasm_path.read_bytes()).hexdigest()
    wasm_res = run_vdna_wasm0_batch(wasm_path, payload_bytes, vdna_art.output_slots, vectors)
    wasm_outputs: list[list[int]] = wasm_res["outputs"]

    # 7. Substrate 4: Verilog-2001 RTL simulation via iverilog/vvp
    tb_source = emit_q16_verilog_testbench(rtl_art, vectors)
    if write_rtl_dir is not None:
        write_rtl_dir.mkdir(parents=True, exist_ok=True)
        (write_rtl_dir / f"{rtl_art.module_name}.v").write_text(
            rtl_art.verilog_source, encoding="utf-8", newline="\n"
        )
        (write_rtl_dir / f"{rtl_art.module_name}_tb.v").write_text(
            tb_source, encoding="utf-8", newline="\n"
        )
    rtl_sim = run_verilog_rtl_simulation(
        rtl_art.verilog_source, tb_source, len(vectors), network.output_size
    )

    # 8. Lean 4.36.0 proof anchor digest
    lean_file = vdna_root / "vdna_stage4" / "lean4" / "VDNA" / "Q16LoweringSoundness.lean"
    lean_text = lean_file.read_text(encoding="utf-8")
    lean_code = re.sub(r"/-.*?-/", "", lean_text, flags=re.DOTALL)
    lean_code = re.sub(r"--[^\n]*", "", lean_code)
    zero_sorry = (
        re.search(r"\bsorry\b", lean_code) is None
        and re.search(r"\baxiom\b", lean_code) is None
        and re.search(r"\bFloat\b", lean_code) is None
        and "theorem emitNetwork_sound" in lean_code
    )
    lean_sha256 = hashlib.sha256(lean_file.read_bytes()).hexdigest()

    # 9. Compute exact 4-way mismatches
    mm_vdna_py = sum(1 for a, b in zip(py_outputs, vdna_py_outputs) if a != b)
    mm_wasm0 = sum(1 for a, b in zip(py_outputs, wasm_outputs) if a != b)
    if rtl_sim.get("available"):
        rtl_outputs: list[list[int]] = rtl_sim["outputs"]
        mm_rtl = sum(1 for a, b in zip(py_outputs, rtl_outputs) if a != b)
    else:
        rtl_outputs = []
        mm_rtl = len(vectors)

    all_identical = (
        bool(rtl_sim.get("available"))
        and bool(rtl_sim.get("compiled"))
        and rtl_art.zero_float_audit["status"] == "PASS"
        and mm_vdna_py == 0
        and mm_wasm0 == 0
        and mm_rtl == 0
        and zero_sorry
    )

    if rtl_art.zero_float_audit["status"] != "PASS":
        status = STATUS_REFUSED_FLOAT
    elif not rtl_sim.get("available"):
        status = STATUS_REFUSED_SIMULATOR
    elif all_identical:
        status = STATUS_VERIFIED
    else:
        status = STATUS_REFUSED_PARITY

    trace_digest = domain_digest(
        "vl.silicon-skill-trace.v1",
        {"inputs": vectors, "outputs": py_outputs},
    )

    body: dict[str, Any] = {
        "activations": list(rtl_art.activations),
        "contains_float": False,
        "four_way_parity": {
            "all_four_substrates_bit_identical": all_identical,
            "extreme_i32_vectors_included": bool(include_extreme_i32),
            "mismatches_py_vs_vdna_py": mm_vdna_py,
            "mismatches_py_vs_verilog_rtl": mm_rtl,
            "mismatches_py_vs_wasm0": mm_wasm0,
            "output_trace_digest": trace_digest,
            "vectors_tested": len(vectors),
        },
        "input_size": network.input_size,
        "layer_count": len(network.layers),
        "lean_soundness": {
            "lean_file_sha256": lean_sha256,
            "module": "VDNA.Q16LoweringSoundness",
            "theorem": "VDNA.Q16LoweringSoundness.emitNetwork_sound",
            "zero_sorry_verified": zero_sorry,
        },
        "module_name": rtl_art.module_name,
        "network_digest": rtl_art.network_digest,
        "output_size": network.output_size,
        "schema": SILICON_SKILL_RECEIPT_SCHEMA,
        "skill_name": sname,
        "status": status,
        "total_macs": rtl_art.total_macs,
        "vdna_wasm": {
            "vdna_strand_sha256": vdna_strand_sha256,
            "wasm_imports": int(wasm_res["imports"]),
            "wasm_sha256": wasm_sha256,
        },
        "verilog_rtl": {
            "iverilog_compiled": bool(rtl_sim.get("compiled", False)),
            "iverilog_zero_warnings": bool(rtl_sim.get("iverilog_zero_warnings", False)),
            "verilog_bytes": len(rtl_art.verilog_source.encode("utf-8")),
            "verilog_sha256": rtl_art.verilog_sha256,
            "yosys_available": bool(rtl_sim.get("yosys_available", False)),
            "yosys_status": str(rtl_sim.get("yosys_status", "NOT_INSTALLED_STATIC_AST_AUDITED")),
            "zero_float_audit": {
                "contains_float": bool(rtl_art.zero_float_audit["contains_float"]),
                "fp_violation_count": int(rtl_art.zero_float_audit["fp_violation_count"]),
                "status": str(rtl_art.zero_float_audit["status"]),
            },
        },
    }
    receipt = dict(body)
    receipt["receipt_digest"] = domain_digest(SILICON_SKILL_RECEIPT_SCHEMA, body)
    return {
        "receipt": receipt,
        "verilog_source": rtl_art.verilog_source,
        "tb_source": tb_source,
        "outputs": {
            "python_q16": py_outputs,
            "vdna_py_ref": vdna_py_outputs,
            "vdna_wasm0": wasm_outputs,
            "verilog_rtl": rtl_outputs,
        },
    }
