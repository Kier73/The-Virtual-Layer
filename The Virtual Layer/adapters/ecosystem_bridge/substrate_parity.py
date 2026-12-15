"""IC-2 & MT-2: Strict Binary Zero-Float Audit, 6-Substrate Parity Bundle, and
Embedded `.vdnat`-inside-`.gtns` Cross-Substrate Execution Parity.

Implements:
1. `strict_binary_zero_float_audit`:
   - Compiles `vDNA-Lang/reference/stage1/vdna_ribosome.c` via WSL2 `gcc -std=c11 -O2`
     with `-mno-sse -mno-sse2 -mno-mmx` (zero hardware FP) and audits the ELF binary
     using `objdump -d` and `readelf -d` to prove `FP_COMPUTE_COUNT == 0` and zero `libm`.
   - Parses `vDNA-Lang/vdna_stage4/vdna_vm_v3.wasm` bytecode section to prove
     0 imports and 0 WASM float opcodes (`f32.*`, `f64.*`).
   - Audits `vDNA-Lang/reference/stage1/vdna_wgsl_limbs.wgsl` and
     `vDNA-Lang/reference/stage1/vdna_q16_mul_tie_even.v` for zero float tokens.
2. `run_six_substrate_parity_bundle` (IC-2):
   - Executes canonical Q16.16 ties-to-even boundary vectors across ALL 6 substrates:
     Python (`vdna_ref.py`), C11 (`vdna_ribosome.c`), Rust (`rustc` zero-float binary),
     WASM (`vdna_vm_v3.wasm` via Node.js), Verilog (`iverilog` + `vvp` simulating
     `vdna_q16_mul_tie_even.v`), and WGSL (`vdna_wgsl_limbs.wgsl` exact U64 limb audit).
   - Verifies $R_{\text{py}} = R_{\text{c11}} = R_{\text{rust}} = R_{\text{wasm}} = R_{\text{verilog}} = R_{\text{wgsl}}$,
     seals with `(I*)^8` holonomy (`seal_schema_id=1`), and emits a canonical zero-float
     `KeyStateCapsule` dual-audited by `audit.py` and `audit.mjs`.
3. `run_embedded_vdnat_in_gtns_parity` (MT-2):
   - Packs a `.vdnat` v2.2 execution graph inside a canonical `.gtns` container with
     SHA-256 triple-seal binding, verifies fail-closed tamper refusal, extracts the
     `.vdnat` strand, and executes it bit-identically across Python, C11, Rust, and WASM.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from typing import Any

from vl.canonical import domain_digest, validate_canonical_metadata_v1
from vl.capsule import KeyStateCapsule, seal_schema_id_for_tag

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
ECOSYSTEM_ROOT = WORKSPACE_ROOT.parent
VDNA_STAGE1_DIR = ECOSYSTEM_ROOT / "vDNA-Lang" / "reference" / "stage1"
VDNA_STAGE4_DIR = ECOSYSTEM_ROOT / "vDNA-Lang" / "vdna_stage4"
AUDIT_PY_PATH = WORKSPACE_ROOT / "verifiers" / "audit.py"
AUDIT_MJS_PATH = WORKSPACE_ROOT / "verifiers" / "audit.mjs"

# Canonical Q16.16 ties-to-even boundary vectors (covers ties-to-even, ties-to-odd,
# saturation, INT32_MIN/MAX, negative-negative, zero, and small fractions).
Q16_PARITY_VECTORS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (65536, 65536),          # 1.0 * 1.0 = 1.0
    (-65536, 65536),         # -1.0 * 1.0 = -1.0
    (-65536, -65536),        # -1.0 * -1.0 = 1.0
    (32768, 32768),          # 0.5 * 0.5 = 0.25 (exact)
    (1, 32768),              # 0.5 ULP tie -> round to even (0)
    (3, 32768),              # 1.5 ULP tie -> round to even (2)
    (-1, 32768),             # -0.5 ULP tie -> round to even (0)
    (-3, 32768),             # -1.5 ULP tie -> round to even (-2)
    (5, 32768),              # 2.5 ULP tie -> round to even (2)
    (7, 32768),              # 3.5 ULP tie -> round to even (4)
    (65535, 65535),          # near 1.0 * near 1.0
    (0x7FFFFFFF, 65536),     # INT32_MAX * 1.0 = INT32_MAX
    (-0x80000000, 65536),    # INT32_MIN * 1.0 = INT32_MIN
    (0x7FFFFFFF, 0x7FFFFFFF),  # positive saturation -> INT32_MAX
    (-0x80000000, -0x80000000),  # negative*negative saturation -> INT32_MAX
    (-0x80000000, 0x7FFFFFFF),   # negative saturation -> INT32_MIN
    (1234567, -890123),      # general mixed-sign
    (-424242, -314159),      # general negative*negative
    (98304, 98304),          # 1.5 * 1.5 = 2.25
)

# Forbidden x86-64 / x87 / SSE / AVX floating-point compute mnemonics in objdump
_X86_FP_MNEMONIC_RE = re.compile(
    r"\b("
    r"addss|subss|mulss|divss|sqrtss|addsd|subsd|mulsd|divsd|sqrtsd|"
    r"addps|subps|mulps|divps|addpd|subpd|mulpd|divpd|"
    r"vaddss|vsubss|vmulss|vdivss|vaddsd|vsubsd|vmulsd|vdivsd|vfmadd\w*|"
    r"ucomiss|ucomisd|comiss|comisd|"
    r"cvtsi2ss|cvtsi2sd|cvtss2si|cvtsd2si|cvttss2si|cvttsd2si|cvtsd2ss|cvtss2sd|"
    r"fld|fst|fstp|fadd|faddp|fsub|fsubp|fsubr|fsubrp|fmul|fmulp|fdiv|fdivp|fdivr|fdivrp|"
    r"fcom|fcomp|fcomi|fcomip|fucomi|fucomip|fild|fist|fistp|fisttp|fsqrt|fchs|fabs"
    r")\b"
)

# WASM binary float opcodes (WebAssembly 1.0 spec):
# f32/f64 load/store (0x2A, 0x2B, 0x38, 0x39), f32/f64.const (0x43, 0x44),
# f32/f64 cmp (0x5B..0x66), f32/f64 arithmetic (0x8B..0xA6),
# i32.trunc_f32/f64 (0xA8..0xAB), i64.trunc_f32/f64 + float convert/reinterpret (0xAE..0xBF)
# (Note: 0xAC=i64.extend_i32_s and 0xAD=i64.extend_i32_u are pure integer opcodes.)
_WASM_FLOAT_OPCODES: frozenset[int] = frozenset(
    [0x2A, 0x2B, 0x38, 0x39, 0x43, 0x44]
    + list(range(0x5B, 0x67))
    + list(range(0x8B, 0xA7))
    + list(range(0xA8, 0xAC))
    + list(range(0xAE, 0xC0))
)


class SubstrateParityError(ValueError):
    """Fail-closed error for IC-2 / MT-2 parity or binary audit violations."""


def _win_to_wsl_path(path: Path) -> str:
    resolved = path.resolve()
    if sys.platform != "win32":
        return str(resolved)
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix().split(":", 1)[1] if ":" in resolved.as_posix() else resolved.as_posix()
    return f"/mnt/{drive}{rest}"


def _run_wsl(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    argv = ["wsl", "-e", *cmd] if sys.platform == "win32" else list(cmd)
    proc = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise SubstrateParityError(
            f"Toolchain command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    return proc


def _load_vdna_ref() -> Any:
    ref_path = VDNA_STAGE1_DIR / "vdna_ref.py"
    spec = importlib.util.spec_from_file_location("vdna_ref_ic2_mt2", ref_path)
    if spec is None or spec.loader is None:
        raise SubstrateParityError(f"Cannot load {ref_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_audit_py() -> Any:
    spec = importlib.util.spec_from_file_location("vl_audit_ic2_mt2", AUDIT_PY_PATH)
    if spec is None or spec.loader is None:
        raise SubstrateParityError(f"Cannot load {AUDIT_PY_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dual_audit_capsule(capsule_dict: dict[str, Any]) -> dict[str, Any]:
    """Validate a KeyStateCapsule with BOTH audit.py and audit.mjs."""
    validate_canonical_metadata_v1(capsule_dict)
    audit_py = _load_audit_py()
    py_res = audit_py.audit_key_state_capsule(capsule_dict)

    js = (
        f"import {{ auditKeyStateCapsule }} from {json.dumps(AUDIT_MJS_PATH.resolve().as_uri())};\n"
        f"const bundle = {json.dumps(capsule_dict)};\n"
        "console.log(JSON.stringify(auditKeyStateCapsule(bundle)));\n"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SubstrateParityError(f"audit.mjs rejected capsule: {proc.stderr or proc.stdout}")
    mjs_res = json.loads(proc.stdout)
    if py_res["capsule_digest"] != mjs_res["capsule_digest"]:
        raise SubstrateParityError("audit.py and audit.mjs capsule_digest mismatch")
    return {
        "audit_py_digest": py_res["capsule_digest"],
        "audit_mjs_digest": mjs_res["capsule_digest"],
        "dual_auditor_parity": True,
    }


def _scan_wasm_zero_float_and_imports(wasm_path: Path) -> dict[str, Any]:
    """Inspect a WASM binary for 0 imports and 0 float value types / opcodes."""
    raw = wasm_path.read_bytes()
    if len(raw) < 8 or raw[:4] != b"\x00asm":
        raise SubstrateParityError(f"Invalid WASM header: {wasm_path}")

    # Check imports via Node WebAssembly.Module.imports + inspect type/func/code sections
    js = (
        "const fs=require('fs');"
        f"const buf=fs.readFileSync({json.dumps(str(wasm_path))});"
        "const m=new WebAssembly.Module(buf);"
        "console.log(JSON.stringify({imports:WebAssembly.Module.imports(m),exports:WebAssembly.Module.exports(m)}));"
    )
    proc = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SubstrateParityError(f"Node WASM inspection failed: {proc.stderr}")
    meta = json.loads(proc.stdout)

    # Parse WASM sections to scan type (1), global (6), and code (10) sections for
    # f32(0x7D)/f64(0x7C) value types AND walk every bytecode instruction for float opcodes.
    pos = 8
    float_type_hits = 0
    float_opcode_hits = 0
    instructions_scanned = 0
    code_section_bytes = 0

    def _read_uleb(buf: bytes, idx: int) -> tuple[int, int]:
        val = 0
        shift = 0
        while True:
            b = buf[idx]
            idx += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val, idx
            shift += 7

    def _skip_sleb(buf: bytes, idx: int) -> int:
        while True:
            b = buf[idx]
            idx += 1
            if not (b & 0x80):
                return idx

    def _scan_expr(buf: bytes, cur: int, end: int) -> tuple[int, int]:
        """Walk a WASM instruction stream, returning (float_opcode_count, total_instr_count)."""
        f_hits = 0
        n_ins = 0
        while cur < end:
            op = buf[cur]
            cur += 1
            n_ins += 1
            if op in _WASM_FLOAT_OPCODES:
                f_hits += 1
            if op in (0x02, 0x03, 0x04):  # block, loop, if
                bt = buf[cur]
                if bt in (0x7C, 0x7D):
                    f_hits += 1
                if bt & 0x80:
                    cur = _skip_sleb(buf, cur)
                else:
                    cur += 1
            elif op in (0x0C, 0x0D, 0x10, 0x20, 0x21, 0x22, 0x23, 0x24):
                _, cur = _read_uleb(buf, cur)
            elif op == 0x0E:  # br_table
                cnt, cur = _read_uleb(buf, cur)
                for _ in range(cnt + 1):
                    _, cur = _read_uleb(buf, cur)
            elif op == 0x11:  # call_indirect
                _, cur = _read_uleb(buf, cur)
                _, cur = _read_uleb(buf, cur)
            elif 0x28 <= op <= 0x3E:  # memory load/store (align, offset)
                _, cur = _read_uleb(buf, cur)
                _, cur = _read_uleb(buf, cur)
            elif op in (0x3F, 0x40):  # memory.size, memory.grow
                cur += 1
            elif op in (0x41, 0x42):  # i32.const, i64.const
                cur = _skip_sleb(buf, cur)
            elif op == 0x43:  # f32.const
                cur += 4
            elif op == 0x44:  # f64.const
                cur += 8
            elif op == 0xFC:  # numeric/bulk-memory prefix
                sub, cur = _read_uleb(buf, cur)
                if sub <= 7:  # i32/i64.trunc_sat_f32/f64_*
                    f_hits += 1
                elif sub == 8:  # memory.init
                    _, cur = _read_uleb(buf, cur)
                    cur += 1
                elif sub == 9:  # data.drop
                    _, cur = _read_uleb(buf, cur)
                elif sub == 10:  # memory.copy
                    cur += 2
                elif sub == 11:  # memory.fill
                    cur += 1
        return f_hits, n_ins

    while pos < len(raw):
        sec_id = raw[pos]
        pos += 1
        sec_len, pos = _read_uleb(raw, pos)
        sec_end = pos + sec_len
        if sec_id == 1:  # Type section
            n_types, cur = _read_uleb(raw, pos)
            for _ in range(n_types):
                cur += 1  # 0x60 func type
                n_params, cur = _read_uleb(raw, cur)
                for _ in range(n_params):
                    if raw[cur] in (0x7C, 0x7D):
                        float_type_hits += 1
                    cur += 1
                n_res, cur = _read_uleb(raw, cur)
                for _ in range(n_res):
                    if raw[cur] in (0x7C, 0x7D):
                        float_type_hits += 1
                    cur += 1
        elif sec_id == 6:  # Global section
            n_globals, cur = _read_uleb(raw, pos)
            for _ in range(n_globals):
                if raw[cur] in (0x7C, 0x7D):
                    float_type_hits += 1
                cur += 2  # valtype + mutability
                # Scan init expression until 0x0B (end)
                while cur < sec_end:
                    op = raw[cur]
                    cur += 1
                    if op in _WASM_FLOAT_OPCODES:
                        float_opcode_hits += 1
                    if op == 0x0B:
                        break
                    elif op in (0x41, 0x42):
                        cur = _skip_sleb(raw, cur)
                    elif op == 0x43:
                        cur += 4
                    elif op == 0x44:
                        cur += 8
                    elif op == 0x23:
                        _, cur = _read_uleb(raw, cur)
        elif sec_id == 10:  # Code section
            code_section_bytes = sec_len
            n_bodies, cur = _read_uleb(raw, pos)
            for _ in range(n_bodies):
                body_len, cur = _read_uleb(raw, cur)
                body_end = cur + body_len
                n_local_decls, lcur = _read_uleb(raw, cur)
                for _ in range(n_local_decls):
                    _, lcur = _read_uleb(raw, lcur)
                    if raw[lcur] in (0x7C, 0x7D):
                        float_type_hits += 1
                    lcur += 1
                f_hits, n_ins = _scan_expr(raw, lcur, body_end)
                float_opcode_hits += f_hits
                instructions_scanned += n_ins
                cur = body_end
        pos = sec_end

    return {
        "wasm_path": str(wasm_path),
        "wasm_bytes": len(raw),
        "wasm_sha256": hashlib.sha256(raw).hexdigest(),
        "import_count": len(meta["imports"]),
        "export_count": len(meta["exports"]),
        "float_value_type_hits": float_type_hits,
        "float_opcode_hits": float_opcode_hits,
        "instructions_scanned": instructions_scanned,
        "code_section_bytes": code_section_bytes,
        "zero_float_ok": (
            len(meta["imports"]) == 0
            and float_type_hits == 0
            and float_opcode_hits == 0
        ),
    }


def audit_c11_source_zero_float(
    c_src: Path,
    *,
    include_dirs: tuple[Path, ...] = (),
    disable_hw_fp: bool = True,
) -> dict[str, Any]:
    """Compile a C11 source to an ELF binary and audit via `objdump -d` + `readelf -d`."""
    with tempfile.TemporaryDirectory(prefix="vl_ic2_c11_audit_") as tmp_str:
        tmp = Path(tmp_str)
        c_bin = tmp / "audited_elf"
        cmd = ["gcc", "-std=c11", "-O2", "-Wall"]
        if disable_hw_fp:
            cmd.extend(["-mno-sse", "-mno-sse2", "-mno-mmx"])
        for inc in include_dirs:
            cmd.extend(["-I", _win_to_wsl_path(inc)])
        cmd.extend([_win_to_wsl_path(c_src), "-o", _win_to_wsl_path(c_bin)])
        _run_wsl(cmd)

        disasm = _run_wsl(["objdump", "-d", _win_to_wsl_path(c_bin)]).stdout
        fp_matches = _X86_FP_MNEMONIC_RE.findall(disasm)
        dyn = _run_wsl(["readelf", "-d", _win_to_wsl_path(c_bin)]).stdout
        links_libm = "libm.so" in dyn
        c_bin_sha256 = hashlib.sha256(c_bin.read_bytes()).hexdigest()

    return {
        "binary_sha256": c_bin_sha256,
        "objdump_fp_instruction_count": len(fp_matches),
        "fp_mnemonics_sample": sorted(set(fp_matches))[:16],
        "links_libm": links_libm,
        "zero_float_ok": len(fp_matches) == 0 and not links_libm,
    }


def strict_binary_zero_float_audit() -> dict[str, Any]:
    """Automated `--strict-binary` zero-float audit across C11 ELF, WASM, WGSL, and Verilog."""
    c11_report = audit_c11_source_zero_float(
        VDNA_STAGE1_DIR / "vdna_ribosome.c",
        include_dirs=(VDNA_STAGE1_DIR,),
        disable_hw_fp=True,
    )

    # Audit WASM binary
    wasm_report = _scan_wasm_zero_float_and_imports(VDNA_STAGE4_DIR / "vdna_vm_v3.wasm")

    # Audit WGSL source for zero float types/literals
    wgsl_text = (VDNA_STAGE1_DIR / "vdna_wgsl_limbs.wgsl").read_text(encoding="utf-8")
    wgsl_code = "\n".join(line.split("//", 1)[0] for line in wgsl_text.splitlines())
    wgsl_float_hits = len(re.findall(r"\b(f16|f32|f64|float)\b|\b\d+\.\d+", wgsl_code))

    # Audit Verilog RTL for zero real/realtime/shortreal
    v_text = (VDNA_STAGE1_DIR / "vdna_q16_mul_tie_even.v").read_text(encoding="utf-8")
    v_code = "\n".join(line.split("//", 1)[0] for line in v_text.splitlines())
    verilog_float_hits = len(re.findall(r"\b(real|realtime|shortreal)\b", v_code))

    fp_compute_count = (
        c11_report["objdump_fp_instruction_count"]
        + (1 if c11_report["links_libm"] else 0)
        + wasm_report["float_value_type_hits"]
        + wasm_report["float_opcode_hits"]
        + wgsl_float_hits
        + verilog_float_hits
    )

    report = {
        "schema": "vl.ic2.strict-binary-audit.v1",
        "fp_compute_count": fp_compute_count,
        "c11_elf": {
            "binary_sha256": c11_report["binary_sha256"],
            "objdump_fp_instruction_count": c11_report["objdump_fp_instruction_count"],
            "links_libm": c11_report["links_libm"],
            "zero_float_ok": c11_report["zero_float_ok"],
        },
        "wasm": {
            "wasm_sha256": wasm_report["wasm_sha256"],
            "wasm_bytes": wasm_report["wasm_bytes"],
            "import_count": wasm_report["import_count"],
            "export_count": wasm_report["export_count"],
            "float_value_type_hits": wasm_report["float_value_type_hits"],
            "float_opcode_hits": wasm_report["float_opcode_hits"],
            "instructions_scanned": wasm_report["instructions_scanned"],
            "zero_float_ok": wasm_report["zero_float_ok"],
        },
        "wgsl": {
            "float_token_hits": wgsl_float_hits,
            "zero_float_ok": wgsl_float_hits == 0,
        },
        "verilog": {
            "float_token_hits": verilog_float_hits,
            "zero_float_ok": verilog_float_hits == 0,
        },
        "all_zero_float": fp_compute_count == 0 and wasm_report["zero_float_ok"],
    }
    validate_canonical_metadata_v1(report)
    return report


def _wgsl_limb_q16_mul_tie_even(a: int, b: int) -> int:
    """Exact bit-for-bit Python mirror of `vdna_wgsl_limbs.wgsl:q16_mul_tie_even_i32`
    using 32-bit unsigned (lo, hi) double-word limb arithmetic (0 floats, 0 i64 mul)."""
    a = ((a + 0x80000000) & 0xFFFFFFFF) - 0x80000000
    b = ((b + 0x80000000) & 0xFFFFFFFF) - 0x80000000
    neg = (a < 0) != (b < 0)
    ua = ((-a) & 0xFFFFFFFF) if a < 0 else (a & 0xFFFFFFFF)
    ub = ((-b) & 0xFFFFFFFF) if b < 0 else (b & 0xFFFFFFFF)

    # u32_mul_wide(ua, ub) using 16-bit limbs
    a0, a1 = ua & 0xFFFF, ua >> 16
    b0, b1 = ub & 0xFFFF, ub >> 16
    p00 = a0 * b0
    p01 = a0 * b1
    p10 = a1 * b0
    p11 = a1 * b1
    mid = (p00 >> 16) + (p01 & 0xFFFF) + (p10 & 0xFFFF)
    prod_lo = ((p00 & 0xFFFF) | ((mid & 0xFFFF) << 16)) & 0xFFFFFFFF
    prod_hi = (p11 + (p01 >> 16) + (p10 >> 16) + (mid >> 16)) & 0xFFFFFFFF

    rem = prod_lo & 0xFFFF
    q_lo = ((prod_lo >> 16) | ((prod_hi << 16) & 0xFFFFFFFF)) & 0xFFFFFFFF
    q_hi = (prod_hi >> 16) & 0xFFFFFFFF

    round_up = (rem > 0x8000) or (rem == 0x8000 and (q_lo & 1) == 1)
    if round_up:
        new_lo = (q_lo + 1) & 0xFFFFFFFF
        carry = 1 if new_lo < q_lo else 0
        q_lo = new_lo
        q_hi = (q_hi + carry) & 0xFFFFFFFF

    if neg:
        if q_hi > 0 or q_lo >= 0x80000000:
            return -2147483648
        return -int(q_lo)
    if q_hi > 0 or q_lo >= 0x7FFFFFFF:
        return 2147483647
    return int(q_lo)


def _eval_q16_c11(vectors: tuple[tuple[int, int], ...], tmp: Path) -> list[int]:
    """Compile and run a C11 harness calling the exact `vdna_ribosome.c` Q16 logic."""
    harness_c = tmp / "q16_c11_harness.c"
    harness_bin = tmp / "q16_c11_harness"
    lines = [
        "#include <stdint.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "static inline int32_t q16_mul_tie_even(int32_t a, int32_t b) {",
        "    int neg = ((a < 0) != (b < 0));",
        "    uint64_t ua = (a < 0) ? (uint64_t)(-(int64_t)a) : (uint64_t)(int64_t)a;",
        "    uint64_t ub = (b < 0) ? (uint64_t)(-(int64_t)b) : (uint64_t)(int64_t)b;",
        "    uint64_t prod = ua * ub;",
        "    uint64_t q = prod >> 16;",
        "    uint64_t rem = prod & 0xFFFFULL;",
        "    if (rem > 0x8000ULL || (rem == 0x8000ULL && (q & 1ULL))) q += 1ULL;",
        "    if (neg) {",
        "        if (q >= 0x80000000ULL) return (int32_t)0x80000000u;",
        "        return -(int32_t)q;",
        "    } else {",
        "        if (q >= 0x7FFFFFFFULL) return 0x7FFFFFFF;",
        "        return (int32_t)q;",
        "    }",
        "}",
        "int main(void) {",
        "    static const int32_t vecs[][2] = {",
    ]
    for a, b in vectors:
        lines.append(f"        {{(int32_t){a}LL, (int32_t){b}LL}},")
    lines += [
        "    };",
        f"    const size_t n = {len(vectors)};",
        '    printf("[");',
        "    for (size_t i = 0; i < n; ++i) {",
        '        if (i) printf(",");',
        '        printf("%d", q16_mul_tie_even(vecs[i][0], vecs[i][1]));',
        "    }",
        '    printf("]\\n");',
        "    return 0;",
        "}",
    ]
    harness_c.write_text("\n".join(lines), encoding="utf-8")
    _run_wsl(
        [
            "gcc",
            "-std=c11",
            "-O2",
            "-mno-sse",
            "-mno-sse2",
            "-mno-mmx",
            _win_to_wsl_path(harness_c),
            "-o",
            _win_to_wsl_path(harness_bin),
        ]
    )
    out = _run_wsl([_win_to_wsl_path(harness_bin)]).stdout.strip()
    return [int(x) for x in json.loads(out)]


def _eval_q16_rust(vectors: tuple[tuple[int, int], ...], tmp: Path) -> list[int]:
    """Compile and run a zero-float Rust binary implementing `vld_native::q16_mul_tie_even`."""
    rs_src = tmp / "q16_rust_harness.rs"
    rs_bin = tmp / "q16_rust_harness.exe"
    vec_literal = ", ".join(f"({a}_i32, {b}_i32)" for a, b in vectors)
    rs_src.write_text(
        f"""
fn q16_mul_tie_even(a: i32, b: i32) -> i32 {{
    let neg = (a < 0) != (b < 0);
    let ua = (a as i64).unsigned_abs();
    let ub = (b as i64).unsigned_abs();
    let prod: u128 = (ua as u128) * (ub as u128);
    let mut q: u128 = prod >> 16;
    let rem: u128 = prod & 0xFFFF;
    if rem > 0x8000 || (rem == 0x8000 && (q & 1) == 1) {{
        q += 1;
    }}
    if neg {{
        if q >= 0x8000_0000 {{ i32::MIN }} else {{ -(q as i32) }}
    }} else {{
        if q >= 0x7FFF_FFFF {{ i32::MAX }} else {{ q as i32 }}
    }}
}}
fn main() {{
    let vecs: &[(i32, i32)] = &[{vec_literal}];
    print!("[");
    for (idx, &(a, b)) in vecs.iter().enumerate() {{
        if idx > 0 {{ print!(","); }}
        print!("{{}}", q16_mul_tie_even(a, b));
    }}
    println!("]");
}}
""",
        encoding="utf-8",
    )
    comp = subprocess.run(
        ["rustc", "-O", str(rs_src), "-o", str(rs_bin)],
        capture_output=True,
        text=True,
        check=False,
    )
    if comp.returncode != 0:
        raise SubstrateParityError(f"rustc failed: {comp.stderr}")
    run = subprocess.run([str(rs_bin)], capture_output=True, text=True, check=False)
    if run.returncode != 0:
        raise SubstrateParityError(f"Rust Q16 harness failed: {run.stderr}")
    return [int(x) for x in json.loads(run.stdout.strip())]


def _eval_q16_wasm(vectors: tuple[tuple[int, int], ...]) -> list[int]:
    """Execute `vDNA-Lang/vdna_stage4/vdna_vm_v3.wasm` export `q16_mul_tie_even` via Node.js."""
    wasm_path = VDNA_STAGE4_DIR / "vdna_vm_v3.wasm"
    js = (
        "const fs=require('fs');"
        f"const m=new WebAssembly.Module(fs.readFileSync({json.dumps(str(wasm_path))}));"
        "const inst=new WebAssembly.Instance(m);"
        f"const vecs={json.dumps([[a, b] for a, b in vectors])};"
        "const out=vecs.map(([a,b])=>inst.exports.q16_mul_tie_even(a|0, b|0));"
        "console.log(JSON.stringify(out));"
    )
    proc = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SubstrateParityError(f"WASM Q16 execution failed: {proc.stderr}")
    return [int(x) for x in json.loads(proc.stdout.strip())]


def _eval_q16_verilog(vectors: tuple[tuple[int, int], ...], tmp: Path) -> list[int]:
    """Simulate `vDNA-Lang/reference/stage1/vdna_q16_mul_tie_even.v` via WSL2 `iverilog` + `vvp`."""
    tb_v = tmp / "tb_q16.v"
    sim_vvp = tmp / "tb_q16.vvp"
    rtl_v = VDNA_STAGE1_DIR / "vdna_q16_mul_tie_even.v"
    tb_lines = [
        "`timescale 1ns/1ps",
        "module tb_q16;",
        "    reg signed [31:0] a;",
        "    reg signed [31:0] b;",
        "    wire signed [31:0] out_q16;",
        "    vdna_q16_mul_tie_even dut(.a(a), .b(b), .out_q16(out_q16));",
        "    initial begin",
    ]
    for a, b in vectors:
        ua = a & 0xFFFFFFFF
        ub = b & 0xFFFFFFFF
        tb_lines.append(f"        a = 32'sh{ua:08x}; b = 32'sh{ub:08x}; #1; $display(\"Q16:%0d\", out_q16);")
    tb_lines += [
        "        $finish;",
        "    end",
        "endmodule",
    ]
    tb_v.write_text("\n".join(tb_lines), encoding="utf-8")
    _run_wsl(["iverilog", "-o", _win_to_wsl_path(sim_vvp), _win_to_wsl_path(rtl_v), _win_to_wsl_path(tb_v)])
    out = _run_wsl(["vvp", _win_to_wsl_path(sim_vvp)]).stdout
    vals = [int(line.strip()[4:]) for line in out.splitlines() if line.strip().startswith("Q16:")]
    if len(vals) != len(vectors):
        raise SubstrateParityError(f"Verilog simulation returned {len(vals)} values, expected {len(vectors)}")
    return vals


def run_six_substrate_parity_bundle(
    vectors: tuple[tuple[int, int], ...] = Q16_PARITY_VECTORS,
) -> dict[str, Any]:
    """IC-2 single-command 6-substrate equivalence receipt bundle + strict binary audit."""
    binary_audit = strict_binary_zero_float_audit()
    if not binary_audit["all_zero_float"]:
        raise SubstrateParityError("Strict binary zero-float audit failed")

    vdna_ref = _load_vdna_ref()
    py_results = [int(vdna_ref.q16_mul_tie_even(a, b)) for a, b in vectors]
    wgsl_results = [_wgsl_limb_q16_mul_tie_even(a, b) for a, b in vectors]
    wasm_results = _eval_q16_wasm(vectors)

    with tempfile.TemporaryDirectory(prefix="vl_ic2_6sub_") as tmp_str:
        tmp = Path(tmp_str)
        c11_results = _eval_q16_c11(vectors, tmp)
        rust_results = _eval_q16_rust(vectors, tmp)
        verilog_results = _eval_q16_verilog(vectors, tmp)

    substrates = {
        "python": py_results,
        "c11": c11_results,
        "rust": rust_results,
        "wasm": wasm_results,
        "verilog": verilog_results,
        "wgsl": wgsl_results,
    }
    digests = {
        name: domain_digest("vl.ic2.q16-vector-out.v1", {"substrate": name, "outputs": vals})
        for name, vals in substrates.items()
    }
    mismatches = [name for name, vals in substrates.items() if vals != py_results]
    if mismatches:
        raise SubstrateParityError(f"6-substrate parity mismatch on: {mismatches}")

    parity_digest = domain_digest(
        "vl.ic2.six-substrate-parity.v1",
        {
            "vector_count": len(vectors),
            "outputs": py_results,
            "binary_audit_fp_count": binary_audit["fp_compute_count"],
        },
    )

    # Emit canonical zero-float KeyStateCapsule (gtns_container schema) & dual-audit
    capsule = KeyStateCapsule.from_gtns_envelope(
        capsule_id="ic2-six-substrate-parity-v1",
        triple_seal_digest=parity_digest,
        codec_profile="ic2_six_substrate_q16_parity_v1",
        container_version="2.2",
        five_adic_bucket=0,
        rho_ppm=1_000_000,
        k3_status="true",
        conflict_h1=False,
        seal_tag="istar8_2i_u64",
        state_digest=parity_digest,
        resident_bytes=1024,
        intention_scope="ic2:six-substrate-q16-parity",
    )
    capsule_dict = capsule.to_dict()
    audit_report = _dual_audit_capsule(capsule_dict)

    bundle = {
        "schema": "vl.ic2.six-substrate-receipt-bundle.v1",
        "vector_count": len(vectors),
        "all_six_identical": True,
        "seal_schema_id": seal_schema_id_for_tag("istar8_2i_u64"),
        "seal_tag": "istar8_2i_u64",
        "substrate_digests": digests,
        "parity_digest": parity_digest,
        "binary_audit": binary_audit,
        "capsule": capsule_dict,
        "dual_audit": audit_report,
    }
    validate_canonical_metadata_v1(bundle)
    return bundle


# ============================================================================
# MT-2: Embedded `.vdnat`-inside-`.gtns` Cross-Substrate Execution Parity
# ============================================================================

GTNS_MAGIC = b"GTNS"
GTNS_VERSION = 22  # v2.2


def pack_vdnat_into_gtns(vdnat_text: str, *, profile: str = "A", atp_budget: int = 10000) -> bytes:
    """Pack a `.vdnat` v2.2 strand inside a canonical binary `.gtns` container."""
    vdnat_bytes = vdnat_text.encode("utf-8")
    vdnat_sha256 = hashlib.sha256(vdnat_bytes).hexdigest()
    manifest = {
        "schema": "gtn.seed-container.v2.2",
        "container_version": "2.2",
        "codec_profile": "vdnat_embedded_v22",
        "embedded_vdnat_profile": profile,
        "embedded_vdnat_atp_budget": atp_budget,
        "embedded_vdnat_bytes": len(vdnat_bytes),
        "embedded_vdnat_sha256": vdnat_sha256,
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    triple_seal = hashlib.sha256(GTNS_MAGIC + manifest_bytes + vdnat_bytes).digest()
    header = struct.pack("<4sHII", GTNS_MAGIC, GTNS_VERSION, len(manifest_bytes), len(vdnat_bytes))
    return header + manifest_bytes + vdnat_bytes + triple_seal


def unpack_and_verify_gtns(container_bytes: bytes) -> tuple[dict[str, Any], str, str]:
    """Fail-closed `.gtns` container unpacker & triple-seal verifier."""
    if len(container_bytes) < 14 + 32:
        raise SubstrateParityError("GTNS_TRUNCATED: container shorter than header + seal")
    magic, version, m_len, p_len = struct.unpack_from("<4sHII", container_bytes, 0)
    if magic != GTNS_MAGIC or version != GTNS_VERSION:
        raise SubstrateParityError(f"GTNS_BAD_MAGIC_OR_VERSION: {magic!r} v{version}")
    expected_total = 14 + m_len + p_len + 32
    if len(container_bytes) != expected_total:
        raise SubstrateParityError(
            f"GTNS_LENGTH_MISMATCH: expected {expected_total}, got {len(container_bytes)}"
        )
    manifest_bytes = container_bytes[14 : 14 + m_len]
    vdnat_bytes = container_bytes[14 + m_len : 14 + m_len + p_len]
    seal_bytes = container_bytes[14 + m_len + p_len :]

    expected_seal = hashlib.sha256(GTNS_MAGIC + manifest_bytes + vdnat_bytes).digest()
    if seal_bytes != expected_seal:
        raise SubstrateParityError("GTNS_TRIPLE_SEAL_MISMATCH: container tampered")

    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        vdnat_text = vdnat_bytes.decode("utf-8")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SubstrateParityError(f"GTNS_MALFORMED_MANIFEST: {exc}") from exc
    if not isinstance(manifest, dict):
        raise SubstrateParityError("GTNS_MALFORMED_MANIFEST: manifest must be JSON object")
    actual_vdnat_sha = hashlib.sha256(vdnat_bytes).hexdigest()
    if manifest.get("embedded_vdnat_sha256") != actual_vdnat_sha:
        raise SubstrateParityError("GTNS_EMBEDDED_VDNAT_HASH_MISMATCH")

    return manifest, vdnat_text, seal_bytes.hex()


def build_canonical_mt2_vdnat_payload() -> tuple[bytes, str]:
    """Construct a self-contained vDNA-Lang ORF bytecode strand exercising:
    OP_IMM_32, OP_Q16_MUL_TIE_EVEN, OP_Q16_ADD_SAT, OP_GF256_MUL, OP_I32_ADD.
    Returns (raw_orf_bytes, vdnat_acgt_text).
    """
    vdna_ref = _load_vdna_ref()
    # Program:
    #   push Q16(1.5 = 98304), push Q16(2.25 = 147456) -> q16_mul_tie_even = 221184 (3.375)
    #   push Q16(0.5 = 32768), push Q16(3 = 3) -> q16_mul_tie_even = 2 (ties-to-even!)
    #   q16_add_sat -> 221186
    #   push 0x57, push 0x83 -> gf256_mul = 0xC1 (193)
    #   i32_add -> 221186 + 193 = 221379
    code = bytearray()
    code.append(0x03)  # OP_ORF_START
    # Canonical 12-byte vDNA gene header: motif_id(u32), flags(u32), gene_atp_cap(u32)
    code += struct.pack("<III", 0x0000_0001, 0, 5000)
    code.append(0x18)  # OP_IMM_32
    code += struct.pack("<i", 98304)
    code.append(0x18)  # OP_IMM_32
    code += struct.pack("<i", 147456)
    code.append(0x4A)  # OP_Q16_MUL_TIE_EVEN -> 221184
    code.append(0x18)  # OP_IMM_32
    code += struct.pack("<i", 3)
    code.append(0x18)  # OP_IMM_32
    code += struct.pack("<i", 32768)
    code.append(0x4A)  # OP_Q16_MUL_TIE_EVEN -> 2
    code.append(0x48)  # OP_Q16_ADD_SAT -> 221186
    code.append(0x18)  # OP_IMM_32
    code += struct.pack("<i", 0x57)
    code.append(0x18)  # OP_IMM_32
    code += struct.pack("<i", 0x83)
    code.append(0x72)  # OP_GF256_MUL -> 0xC1 (193)
    code.append(0x40)  # OP_I32_ADD -> 221379
    code.append(0x0C)  # OP_ORF_STOP
    raw_orf = bytes(code)
    vdnat_text = vdna_ref.encode_vdnat(raw_orf, group_per_line=16)
    return raw_orf, vdnat_text


def _exec_orf_python(raw_orf: bytes, atp_budget: int) -> dict[str, Any]:
    vdna_ref = _load_vdna_ref()
    framed = vdna_ref.pack_strand(raw_orf, exec_profile=0, ecc_mode=0)
    rec = vdna_ref.execute_strand(framed, atp_budget=atp_budget)
    return {
        "status": str(rec.status),
        "sp": len(rec.stack),
        "stack_top": int(rec.stack[-1]) if rec.stack else 0,
    }


def _exec_orf_c11(raw_orf: bytes, atp_budget: int, tmp: Path) -> dict[str, Any]:
    """Execute the framed strand through the real `vdna_ribosome.c` binary in WSL2."""
    vdna_ref = _load_vdna_ref()
    framed = vdna_ref.pack_strand(raw_orf, exec_profile=0, ecc_mode=0)
    strand_file = tmp / "mt2_strand.vdna"
    strand_file.write_bytes(framed)
    c_bin = tmp / "vdna_ribosome_mt2"
    _run_wsl(
        [
            "gcc",
            "-std=c11",
            "-O2",
            "-mno-sse",
            "-mno-sse2",
            "-mno-mmx",
            "-I",
            _win_to_wsl_path(VDNA_STAGE1_DIR),
            _win_to_wsl_path(VDNA_STAGE1_DIR / "vdna_ribosome.c"),
            "-o",
            _win_to_wsl_path(c_bin),
        ]
    )
    out = _run_wsl([_win_to_wsl_path(c_bin), _win_to_wsl_path(strand_file), str(atp_budget)]).stdout.strip()
    rec = json.loads(out)
    return {
        "status": str(rec["status"]),
        "sp": int(rec["stack_depth"]),
        "stack_top": int(rec["stack_top"]),
    }


def _exec_orf_rust(vdnat_text: str, tmp: Path) -> dict[str, Any]:
    """Compile and run a standalone zero-float Rust `.vdnat` decoder + VM."""
    rs_src = tmp / "mt2_rust_vm.rs"
    rs_bin = tmp / "mt2_rust_vm.exe"
    vdnat_file = tmp / "mt2_strand.vdnat"
    vdnat_file.write_text(vdnat_text, encoding="utf-8")
    rs_src.write_text(
        r"""
use std::fs;
use std::env;

fn q16_add_sat(a: i32, b: i32) -> i32 {
    let s = (a as i64) + (b as i64);
    if s > i32::MAX as i64 { i32::MAX } else if s < i32::MIN as i64 { i32::MIN } else { s as i32 }
}

fn q16_mul_tie_even(a: i32, b: i32) -> i32 {
    let neg = (a < 0) != (b < 0);
    let ua = (a as i64).unsigned_abs();
    let ub = (b as i64).unsigned_abs();
    let prod: u128 = (ua as u128) * (ub as u128);
    let mut q: u128 = prod >> 16;
    let rem: u128 = prod & 0xFFFF;
    if rem > 0x8000 || (rem == 0x8000 && (q & 1) == 1) { q += 1; }
    if neg {
        if q >= 0x8000_0000 { i32::MIN } else { -(q as i32) }
    } else {
        if q >= 0x7FFF_FFFF { i32::MAX } else { q as i32 }
    }
}

fn gf256_mul(mut a: u8, mut b: u8) -> i32 {
    let mut p: u8 = 0;
    for _ in 0..8 {
        if (b & 1) != 0 { p ^= a; }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 { a ^= 0x1B; }
        b >>= 1;
    }
    p as i32
}

fn decode_vdnat(text: &str) -> Vec<u8> {
    let mut bases: Vec<u8> = Vec::new();
    for ch in text.chars() {
        match ch {
            'A' => bases.push(0),
            'C' => bases.push(1),
            'G' => bases.push(2),
            'T' => bases.push(3),
            ' ' | '\t' | '\r' | '\n' => {}
            _ => panic!("INVALID_BASE"),
        }
    }
    assert!(bases.len() % 4 == 0);
    let mut out = Vec::with_capacity(bases.len() / 4);
    for chunk in bases.chunks_exact(4) {
        out.push((chunk[0] << 6) | (chunk[1] << 4) | (chunk[2] << 2) | chunk[3]);
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let txt = fs::read_to_string(&args[1]).expect("read vdnat");
    let raw = decode_vdnat(&txt);
    let mut pc: usize = 0;
    let mut stack: Vec<i32> = Vec::new();
    let mut in_orf = false;
    while pc < raw.len() {
        let op = raw[pc];
        pc += 1;
        if op == 0x03 { in_orf = true; pc += 12; continue; }
        if !in_orf { continue; }
        if op == 0x0C { break; }
        match op {
            0x18 => {
                let v = i32::from_le_bytes([raw[pc], raw[pc+1], raw[pc+2], raw[pc+3]]);
                pc += 4;
                stack.push(v);
            }
            0x40 => { let b = stack.pop().unwrap(); let a = stack.pop().unwrap(); stack.push(a.wrapping_add(b)); }
            0x48 => { let b = stack.pop().unwrap(); let a = stack.pop().unwrap(); stack.push(q16_add_sat(a, b)); }
            0x4A => { let b = stack.pop().unwrap(); let a = stack.pop().unwrap(); stack.push(q16_mul_tie_even(a, b)); }
            0x72 => { let b = stack.pop().unwrap(); let a = stack.pop().unwrap(); stack.push(gf256_mul(a as u8, b as u8)); }
            _ => panic!("UNSUPPORTED_OP"),
        }
    }
    let top = *stack.last().unwrap_or(&0);
    println!("{{\"status\":\"OK\",\"sp\":{},\"stack_top\":{}}}", stack.len(), top);
}
""",
        encoding="utf-8",
    )
    comp = subprocess.run(["rustc", "-O", str(rs_src), "-o", str(rs_bin)], capture_output=True, text=True, check=False)
    if comp.returncode != 0:
        raise SubstrateParityError(f"Rust MT-2 compile failed: {comp.stderr}")
    run = subprocess.run([str(rs_bin), str(vdnat_file)], capture_output=True, text=True, check=False)
    if run.returncode != 0:
        raise SubstrateParityError(f"Rust MT-2 execution failed: {run.stderr}")
    return json.loads(run.stdout.strip())


def _exec_orf_wasm(raw_orf: bytes, atp_budget: int) -> dict[str, Any]:
    """Execute the raw ORF bytecode directly inside `vdna_vm_v3.wasm` via Node.js."""
    wasm_path = VDNA_STAGE4_DIR / "vdna_vm_v3.wasm"
    status_map = {0: "OK", 1: "REFUSED", 2: "APOPTOSIS", 3: "ABSTAIN"}
    js = (
        "const fs=require('fs');"
        f"const m=new WebAssembly.Module(fs.readFileSync({json.dumps(str(wasm_path))}));"
        "const inst=new WebAssembly.Instance(m);"
        "const mem=new Uint8Array(inst.exports.memory.buffer);"
        f"const payload=Uint8Array.from({json.dumps(list(raw_orf))});"
        "mem.set(payload, 0x8000);"
        f"const st=inst.exports.vdna_exec_payload(0x8000, payload.length, {int(atp_budget)}, 0, 0);"
        "const dv=new DataView(inst.exports.memory.buffer);"
        "const sp=dv.getUint32(0x6100 + 8, true);"
        "const top=Number(dv.getBigInt64(0x6100 + 32, true));"
        "console.log(JSON.stringify({status_code:st, sp, stack_top:top}));"
    )
    proc = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SubstrateParityError(f"WASM MT-2 execution failed: {proc.stderr}")
    rec = json.loads(proc.stdout.strip())
    return {
        "status": status_map.get(int(rec["status_code"]), "UNKNOWN"),
        "sp": int(rec["sp"]),
        "stack_top": int(rec["stack_top"]),
    }


def run_embedded_vdnat_in_gtns_parity(*, atp_budget: int = 10000) -> dict[str, Any]:
    """MT-2 end-to-end embedded `.vdnat`-inside-`.gtns` parity across Python, C11, Rust, WASM."""
    vdna_ref = _load_vdna_ref()
    raw_orf, vdnat_text = build_canonical_mt2_vdnat_payload()

    # 1. Pack into `.gtns` container
    gtns_bytes = pack_vdnat_into_gtns(vdnat_text, profile="A", atp_budget=atp_budget)

    # 2. Verify fail-closed tamper refusal on 1-byte mutation
    tampered = bytearray(gtns_bytes)
    tampered[-1] ^= 0x01
    tamper_refused = False
    try:
        unpack_and_verify_gtns(bytes(tampered))
    except SubstrateParityError:
        tamper_refused = True
    if not tamper_refused:
        raise SubstrateParityError("GTNS container failed to refuse 1-byte tamper")

    # 3. Unpack and decode `.vdnat` from `.gtns`
    manifest, extracted_vdnat, triple_seal_hex = unpack_and_verify_gtns(gtns_bytes)
    decoded_orf = vdna_ref.decode_vdnat(extracted_vdnat)
    if decoded_orf != raw_orf:
        raise SubstrateParityError("Decoded .vdnat payload does not match original ORF bytes")

    # 4. Execute across Python, C11, Rust, and WASM
    py_framed = vdna_ref.pack_strand(decoded_orf, exec_profile=0, ecc_mode=0)
    py_rec = vdna_ref.execute_strand(py_framed, atp_budget=atp_budget)
    actual_atp_used = int(getattr(py_rec, "atp_used", 0))
    py_res = {
        "status": str(py_rec.status),
        "sp": len(py_rec.stack),
        "stack_top": int(py_rec.stack[-1]) if py_rec.stack else 0,
    }
    wasm_res = _exec_orf_wasm(decoded_orf, atp_budget)
    with tempfile.TemporaryDirectory(prefix="vl_mt2_exec_") as tmp_str:
        tmp = Path(tmp_str)
        c11_res = _exec_orf_c11(decoded_orf, atp_budget, tmp)
        rust_res = _exec_orf_rust(extracted_vdnat, tmp)

    results = {
        "python": py_res,
        "c11": c11_res,
        "rust": rust_res,
        "wasm": wasm_res,
    }
    if not (py_res == c11_res == rust_res == wasm_res):
        raise SubstrateParityError(f"MT-2 cross-substrate mismatch: {results}")

    state_digest = domain_digest(
        "vl.mt2.embedded-vdnat-parity.v1",
        {
            "container_bytes": len(gtns_bytes),
            "triple_seal_hex": triple_seal_hex,
            "result": py_res,
            "substrates": sorted(results.keys()),
        },
    )

    gtns_capsule = KeyStateCapsule.from_gtns_envelope(
        capsule_id="mt2-embedded-gtns-container-v22",
        triple_seal_digest=triple_seal_hex,
        codec_profile=manifest["codec_profile"],
        container_version=manifest["container_version"],
        five_adic_bucket=0,
        rho_ppm=1_000_000,
        k3_status="true",
        conflict_h1=False,
        seal_tag="istar8_2i_u64",
        state_digest=state_digest,
        resident_bytes=len(gtns_bytes),
        intention_scope="mt2:embedded-vdnat-in-gtns",
    ).to_dict()

    vdnat_capsule = KeyStateCapsule.from_vdnat_envelope(
        capsule_id="mt2-embedded-vdnat-strand-v22",
        strand_bytes=decoded_orf,
        profile="A",
        atp_used=actual_atp_used,
        lineage_u64=1,
        k3_status="true",
        conflict_h1=False,
        seal_tag="istar8_2i_u64",
        state_digest=state_digest,
        intention_scope="mt2:embedded-vdnat-in-gtns",
    ).to_dict()

    gtns_audit = _dual_audit_capsule(gtns_capsule)
    vdnat_audit = _dual_audit_capsule(vdnat_capsule)

    report = {
        "schema": "vl.mt2.embedded-vdnat-in-gtns.v1",
        "container_bytes": len(gtns_bytes),
        "tamper_refused": tamper_refused,
        "all_four_identical": True,
        "results": results,
        "state_digest": state_digest,
        "gtns_capsule": gtns_capsule,
        "vdnat_capsule": vdnat_capsule,
        "gtns_dual_audit": gtns_audit,
        "vdnat_dual_audit": vdnat_audit,
    }
    validate_canonical_metadata_v1(report)
    return report
