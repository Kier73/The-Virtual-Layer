r"""LT-2 — Floating-Point-Free Silicon (`lt2_fpfree_silicon.py`).

Verifies a complete synthesizable deterministic RTL compute tile (`rtl/vl_fpfree_silicon_core.v`)
combining:
  1. Multiplier-free 8-point Sylvester FWHT ($H_8 = H_2^{\otimes 3}$, 0 multipliers, 0 floats,
     exact involution $H_8(H_8(x)) = 8x$).
  2. Multiplier-free 8-lane ternary MAC ($w_i \in \{-1, 0, +1\}$, 0 multipliers, 0 floats) +
     canonical Q16.16 ties-to-even scaling (`vdna_q16_mul_tie_even.v`).
  3. 16 KiB L1 BRAM Cayley LUT ($128 \times 128 \times 1\text{ B} = 16,384\text{ B}$) for
     the binary icosahedral group $2I$ (`istar_ct_alu.v` + `istar_cayley_128x128.hex`),
     verifying 1-cycle non-Abelian order sensitivity ($ab \neq ba$) and sticky trap absorption.

Proves bit-exact 3-substrate parity $R_{\text{py}} = R_{\text{c11}} = R_{\text{rtl}}$ via:
  - Python exact integer reference (0 floats),
  - C11 compiled with WSL2 `gcc -std=c11 -O2 -mno-sse -mno-sse2 -mno-mmx` + `objdump -d` /
    `readelf -d` proving `FP_COMPUTE_COUNT == 0` and zero `libm`,
  - Verilog-2001 RTL compiled & simulated with WSL2 `iverilog -g2001` + `vvp`,
  - Static RTL audit confirming zero floating-point tokens and zero `*` multipliers in
    `vl_sylvester_fwht8` and `vl_ternary_mac8`.
"""

from __future__ import annotations

import hashlib
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vl.canonical import domain_digest, validate_canonical_metadata_v1
from vl.capsule import KeyStateCapsule

from adapters.ecosystem_bridge.substrate_parity import (
    _X86_FP_MNEMONIC_RE,
    _dual_audit_capsule,
    _run_wsl,
    _win_to_wsl_path,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
ECOSYSTEM_ROOT = WORKSPACE_ROOT.parent
RTL_CORE_PATH = WORKSPACE_ROOT / "rtl" / "vl_fpfree_silicon_core.v"
VDNA_Q16_RTL_PATH = ECOSYSTEM_ROOT / "vDNA-Lang" / "reference" / "stage1" / "vdna_q16_mul_tie_even.v"
ISTAR_ALU_RTL_PATH = (
    ECOSYSTEM_ROOT / "I_star" / "istar_v0.9.0" / "track4_hw_kernel_formal" / "istar_ct_alu.v"
)
ISTAR_CAYLEY_HEX_PATH = (
    ECOSYSTEM_ROOT / "I_star" / "istar_v0.9.0" / "track4_hw_kernel_formal" / "istar_cayley_128x128.hex"
)

_I32_MIN = -0x80000000
_I32_MAX = 0x7FFFFFFF


class LT2SiliconError(ValueError):
    """Fail-closed error in LT-2 Floating-Point-Free Silicon verification."""


def _wrap_i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v


def _sat_i32(v: int) -> int:
    if v > _I32_MAX:
        return _I32_MAX
    if v < _I32_MIN:
        return _I32_MIN
    return v


def sylvester_fwht8_py(x: Sequence[int]) -> list[int]:
    """Multiplier-free 8-point Sylvester FWHT in exact 32-bit two's-complement integer arithmetic."""
    if len(x) != 8:
        raise LT2SiliconError(f"Expected 8 elements for FWHT8, got {len(x)}")
    a = [_wrap_i32(int(v)) for v in x]
    # Stage 1 (stride 1)
    s1 = [
        _wrap_i32(a[0] + a[1]), _wrap_i32(a[0] - a[1]),
        _wrap_i32(a[2] + a[3]), _wrap_i32(a[2] - a[3]),
        _wrap_i32(a[4] + a[5]), _wrap_i32(a[4] - a[5]),
        _wrap_i32(a[6] + a[7]), _wrap_i32(a[6] - a[7]),
    ]
    # Stage 2 (stride 2)
    s2 = [
        _wrap_i32(s1[0] + s1[2]), _wrap_i32(s1[1] + s1[3]),
        _wrap_i32(s1[0] - s1[2]), _wrap_i32(s1[1] - s1[3]),
        _wrap_i32(s1[4] + s1[6]), _wrap_i32(s1[5] + s1[7]),
        _wrap_i32(s1[4] - s1[6]), _wrap_i32(s1[5] - s1[7]),
    ]
    # Stage 3 (stride 4)
    return [
        _wrap_i32(s2[0] + s2[4]), _wrap_i32(s2[1] + s2[5]),
        _wrap_i32(s2[2] + s2[6]), _wrap_i32(s2[3] + s2[7]),
        _wrap_i32(s2[0] - s2[4]), _wrap_i32(s2[1] - s2[5]),
        _wrap_i32(s2[2] - s2[6]), _wrap_i32(s2[3] - s2[7]),
    ]


def pack_ternary_weights(weights: Sequence[int]) -> int:
    """Pack 8 ternary weights in {-1, 0, +1} into 16 bits (00=0, 01=+1, 11=-1)."""
    if len(weights) != 8:
        raise LT2SiliconError(f"Expected 8 ternary weights, got {len(weights)}")
    packed = 0
    for i, w in enumerate(weights):
        if w == 0:
            code = 0b00
        elif w == 1:
            code = 0b01
        elif w == -1:
            code = 0b11
        else:
            raise LT2SiliconError(f"Ternary weight must be in {{-1, 0, +1}}, got {w!r}")
        packed |= code << (2 * i)
    return packed


def ternary_mac8_py(y: Sequence[int], w_packed: int) -> int:
    """Multiplier-free 8-lane ternary MAC matching `vl_ternary_mac8` bit-for-bit."""
    acc = 0
    for i in range(8):
        code = (w_packed >> (2 * i)) & 0x3
        yi = _wrap_i32(int(y[i]))
        if code == 0b01:
            acc += yi
        elif code == 0b11:
            acc -= yi
    return _sat_i32(acc)


def q16_mul_tie_even_py(a: int, b: int) -> int:
    """Exact Q16.16 ties-to-even saturating multiply matching `vdna_q16_mul_tie_even.v`."""
    a = _wrap_i32(a)
    b = _wrap_i32(b)
    neg = (a < 0) ^ (b < 0)
    ua = -a if a < 0 else a
    ub = -b if b < 0 else b
    prod = ua * ub
    q = prod >> 16
    rem = prod & 0xFFFF
    if rem > 0x8000 or (rem == 0x8000 and (q & 1) == 1):
        q += 1
    if neg:
        if q >= 0x80000000:
            return _I32_MIN
        return -q
    if q >= 0x7FFFFFFF:
        return _I32_MAX
    return q


def load_istar_cayley_lut(hex_path: Path = ISTAR_CAYLEY_HEX_PATH) -> list[int]:
    """Load the 16,384-entry (16 KiB) 128x128 binary icosahedral (2I) Cayley table."""
    if not hex_path.is_file():
        raise LT2SiliconError(f"Missing 16 KiB Cayley LUT hex file: {hex_path}")
    entries = [int(line.strip(), 16) for line in hex_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(entries) != 16384:
        raise LT2SiliconError(f"Expected 16384 Cayley LUT entries (16 KiB), got {len(entries)}")
    return entries


def _strip_verilog_comments(src: str) -> str:
    """Strip both `/* ... */` block comments and `// ...` line comments."""
    no_block = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    return re.sub(r"//.*", "", no_block)


def audit_rtl_zero_float_and_multiplier_free() -> dict[str, Any]:
    """Static audit of LT-2 RTL modules:
    - Zero `real` / `shortreal` / `realtime` floating-point declarations across all 3 RTL files.
    - Zero `*` multiplier operators inside `vl_sylvester_fwht8` and `vl_ternary_mac8`.
    """
    rtl_files = (RTL_CORE_PATH, VDNA_Q16_RTL_PATH, ISTAR_ALU_RTL_PATH)
    fp_token_re = re.compile(r"\b(real|shortreal|realtime)\b")
    fp_hits: list[str] = []
    file_digests: dict[str, str] = {}

    for path in rtl_files:
        if not path.is_file():
            raise LT2SiliconError(f"Missing RTL source: {path}")
        src = path.read_text(encoding="utf-8")
        file_digests[path.name] = hashlib.sha256(src.encode("utf-8")).hexdigest()
        code_only = _strip_verilog_comments(src)
        for m in fp_token_re.finditer(code_only):
            fp_hits.append(f"{path.name}:{m.group(0)}")

    core_src = RTL_CORE_PATH.read_text(encoding="utf-8")
    core_no_comments = _strip_verilog_comments(core_src)
    # Extract `vl_sylvester_fwht8` and `vl_ternary_mac8` bodies and prove 0 `*` operators
    # (excluding `always @(*)` sensitivity wildcard)
    mul_hits: list[str] = []
    for mod_name in ("vl_sylvester_fwht8", "vl_ternary_mac8"):
        m = re.search(rf"module\s+{mod_name}\b(.*?)endmodule", core_no_comments, re.DOTALL)
        if not m:
            raise LT2SiliconError(f"Module {mod_name} not found in {RTL_CORE_PATH}")
        body = m.group(1).replace("@(*)", "")
        if "*" in body:
            mul_hits.append(mod_name)

    return {
        "rtl_zero_float": len(fp_hits) == 0,
        "fp_hits": fp_hits,
        "fwht_and_ternary_multiplier_free": len(mul_hits) == 0,
        "multiplier_hits": mul_hits,
        "rtl_file_digests": file_digests,
    }


# Canonical test vectors covering FWHT involution, ternary MAC, Q16.16 ties-to-even,
# saturation, non-Abelian 2I Cayley pairs (a*b != b*a), and sticky trap absorption.
LT2_SILICON_VECTORS: tuple[dict[str, Any], ...] = (
    {
        "name": "basic_impulse_non_abelian_ab",
        "x": [65536, 0, 0, 0, 0, 0, 0, 0],
        "weights": [1, 1, -1, 0, 1, -1, 0, 1],
        "scale_q16": 65536,
        "istar_a": 2,
        "istar_b": 12,
    },
    {
        "name": "basic_impulse_non_abelian_ba",
        "x": [65536, 0, 0, 0, 0, 0, 0, 0],
        "weights": [1, 1, -1, 0, 1, -1, 0, 1],
        "scale_q16": 65536,
        "istar_a": 12,
        "istar_b": 2,
    },
    {
        "name": "mixed_signed_ties_to_even",
        "x": [1024, -2048, 3072, -4096, 512, -256, 128, -64],
        "weights": [1, -1, 1, -1, 0, 1, -1, 0],
        "scale_q16": 32768,  # 0.5 in Q16.16 -> tests half-ULP ties-to-even
        "istar_a": 5,
        "istar_b": 17,
    },
    {
        "name": "odd_tie_rounding_negative",
        "x": [3, 0, 0, 0, 0, 0, 0, 0],
        "weights": [-1, 0, 0, 0, 0, 0, 0, 0],
        "scale_q16": 32768,  # -3 * 0.5 = -1.5 -> ties-to-even -> -2
        "istar_a": 23,
        "istar_b": 41,
    },
    {
        "name": "sticky_trap_absorption",
        "x": [100000, -50000, 25000, -12500, 6250, -3125, 1562, -781],
        "weights": [1, 1, 1, 1, -1, -1, -1, -1],
        "scale_q16": 98304,  # 1.5 in Q16.16
        "istar_a": 121,      # sticky trap code (>= 120)
        "istar_b": 7,
    },
    {
        "name": "high_magnitude_saturation",
        "x": [500000000, 500000000, 500000000, 500000000, 0, 0, 0, 0],
        "weights": [1, 1, 1, 1, 1, 1, 1, 1],
        "scale_q16": 131072,  # 2.0 in Q16.16 -> saturates to INT32_MAX
        "istar_a": 0,         # identity element in 2I
        "istar_b": 119,
    },
)


def _run_c11_silicon_reference(
    vectors: Sequence[dict[str, Any]],
    cayley_lut: Sequence[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile and run a strict-zero-float C11 reference (`-mno-sse -mno-sse2 -mno-mmx`)
    in WSL2, auditing its ELF binary via `objdump -d` and `readelf -d`.
    """
    c_lines = [
        "#include <stdint.h>",
        "#include <stdio.h>",
        "",
        "static const uint8_t CAYLEY_LUT[16384] = {",
        ",".join(str(v) for v in cayley_lut),
        "};",
        "",
        "static inline int32_t add32(int32_t a, int32_t b) {",
        "  return (int32_t)((uint32_t)a + (uint32_t)b);",
        "}",
        "static inline int32_t sub32(int32_t a, int32_t b) {",
        "  return (int32_t)((uint32_t)a - (uint32_t)b);",
        "}",
        "",
        "static void fwht8(const int32_t x[8], int32_t y[8]) {",
        "  int32_t s1[8], s2[8];",
        "  s1[0]=add32(x[0],x[1]); s1[1]=sub32(x[0],x[1]); s1[2]=add32(x[2],x[3]); s1[3]=sub32(x[2],x[3]);",
        "  s1[4]=add32(x[4],x[5]); s1[5]=sub32(x[4],x[5]); s1[6]=add32(x[6],x[7]); s1[7]=sub32(x[6],x[7]);",
        "  s2[0]=add32(s1[0],s1[2]); s2[1]=add32(s1[1],s1[3]); s2[2]=sub32(s1[0],s1[2]); s2[3]=sub32(s1[1],s1[3]);",
        "  s2[4]=add32(s1[4],s1[6]); s2[5]=add32(s1[5],s1[7]); s2[6]=sub32(s1[4],s1[6]); s2[7]=sub32(s1[5],s1[7]);",
        "  y[0]=add32(s2[0],s2[4]); y[1]=add32(s2[1],s2[5]); y[2]=add32(s2[2],s2[6]); y[3]=add32(s2[3],s2[7]);",
        "  y[4]=sub32(s2[0],s2[4]); y[5]=sub32(s2[1],s2[5]); y[6]=sub32(s2[2],s2[6]); y[7]=sub32(s2[3],s2[7]);",
        "}",
        "",
        "static int32_t tmac8(const int32_t y[8], uint16_t wp) {",
        "  int64_t acc = 0;",
        "  for (int i = 0; i < 8; ++i) {",
        "    uint16_t c = (wp >> (2 * i)) & 3u;",
        "    if (c == 1u) acc += (int64_t)y[i];",
        "    else if (c == 3u) acc -= (int64_t)y[i];",
        "  }",
        "  if (acc > 2147483647LL) return 2147483647;",
        "  if (acc < -2147483648LL) return (int32_t)(-2147483647 - 1);",
        "  return (int32_t)acc;",
        "}",
        "",
        "static int32_t q16_mul_tie_even(int32_t a, int32_t b) {",
        "  int neg = ((a < 0) ^ (b < 0));",
        "  uint64_t ua = (a < 0) ? (uint64_t)(-(int64_t)a) : (uint64_t)a;",
        "  uint64_t ub = (b < 0) ? (uint64_t)(-(int64_t)b) : (uint64_t)b;",
        "  uint64_t prod = ua * ub;",
        "  uint64_t q = prod >> 16;",
        "  uint64_t rem = prod & 0xFFFFu;",
        "  if (rem > 0x8000u || (rem == 0x8000u && (q & 1u))) q += 1u;",
        "  if (neg) {",
        "    if (q >= 0x80000000ULL) return (int32_t)(-2147483647 - 1);",
        "    return -(int32_t)q;",
        "  }",
        "  if (q >= 0x7FFFFFFFULL) return 2147483647;",
        "  return (int32_t)q;",
        "}",
        "",
        "int main(void) {",
    ]
    def _c_i32(v: int) -> str:
        iv = _wrap_i32(int(v))
        return "(int32_t)(-2147483647 - 1)" if iv == _I32_MIN else str(iv)

    for idx, vec in enumerate(vectors):
        wp = pack_ternary_weights(vec["weights"])
        xs = ",".join(_c_i32(v) for v in vec["x"])
        c_lines.append(f"  {{ int32_t x[8]={{{xs}}}; int32_t y[8]; fwht8(x, y);")
        c_lines.append(f"    int32_t tacc = tmac8(y, {wp}u);")
        c_lines.append(f"    int32_t qout = q16_mul_tie_even(tacc, {_c_i32(vec['scale_q16'])});")
        c_lines.append(f"    uint8_t iy = CAYLEY_LUT[(({int(vec['istar_a'])} & 127) << 7) | ({int(vec['istar_b'])} & 127)];")
        c_lines.append("    int trap = (iy >= 120) ? 1 : 0;")
        c_lines.append(
            f'    printf("{idx}:%d,%d,%d,%d,%d,%d,%d,%d|%d|%d|%u|%d\\n",'
            " y[0],y[1],y[2],y[3],y[4],y[5],y[6],y[7], tacc, qout, (unsigned)iy, trap); }"
        )
    c_lines.append("  return 0;\n}")

    with tempfile.TemporaryDirectory(prefix="vl_lt2_c11_") as td:
        td_path = Path(td)
        src_path = td_path / "lt2_ref.c"
        bin_path = td_path / "lt2_ref.elf"
        src_path.write_text("\n".join(c_lines), encoding="utf-8")

        wsl_src = _win_to_wsl_path(src_path)
        wsl_bin = _win_to_wsl_path(bin_path)

        _run_wsl(["gcc", "-std=c11", "-O2", "-mno-sse", "-mno-sse2", "-mno-mmx", wsl_src, "-o", wsl_bin])
        run_proc = _run_wsl([wsl_bin])
        obj_proc = _run_wsl(["objdump", "-d", wsl_bin])
        elf_proc = _run_wsl(["readelf", "-d", wsl_bin])

        fp_mnemonics = _X86_FP_MNEMONIC_RE.findall(obj_proc.stdout)
        has_libm = "libm.so" in elf_proc.stdout

        results: list[dict[str, Any]] = []
        for line in run_proc.stdout.strip().splitlines():
            _, rest = line.split(":", 1)
            fwht_s, tacc_s, qout_s, iy_s, trap_s = rest.split("|")
            results.append(
                {
                    "fwht": [int(v) for v in fwht_s.split(",")],
                    "ternary_acc": int(tacc_s),
                    "q16_scaled_out": int(qout_s),
                    "istar_y": int(iy_s),
                    "istar_trap": bool(int(trap_s)),
                }
            )
        audit = {
            "fp_compute_count": len(fp_mnemonics),
            "libm_linked": has_libm,
            "zero_float_binary_verified": len(fp_mnemonics) == 0 and not has_libm,
        }
        return results, audit


def _run_verilog_rtl_simulation(vectors: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compile and simulate `vl_fpfree_silicon_core.v` + `vdna_q16_mul_tie_even.v` +
    `istar_ct_alu.v` with real WSL2 `iverilog -g2001` and `vvp`.
    """
    with tempfile.TemporaryDirectory(prefix="vl_lt2_rtl_") as td:
        td_path = Path(td)
        tb_path = td_path / "tb_lt2_silicon.v"
        vvp_path = td_path / "tb_lt2_silicon.vvp"
        wsl_hex = _win_to_wsl_path(ISTAR_CAYLEY_HEX_PATH)

        tb_lines = [
            "`timescale 1ns/1ps",
            "module tb_lt2_silicon;",
            "  reg clk, rst_n, en;",
            "  reg signed [31:0] x0, x1, x2, x3, x4, x5, x6, x7, scale_q16;",
            "  reg [15:0] w_packed;",
            "  reg [6:0] istar_a, istar_b;",
            "  wire signed [31:0] fwht_y0, fwht_y1, fwht_y2, fwht_y3, fwht_y4, fwht_y5, fwht_y6, fwht_y7;",
            "  wire signed [31:0] ternary_acc, q16_scaled_out;",
            "  wire [6:0] istar_y;",
            "  wire istar_trap, istar_valid;",
            "",
            f'  vl_fpfree_silicon_tile #(.CAYLEY_HEX_FILE("{wsl_hex}")) dut (',
            "    .clk(clk), .rst_n(rst_n), .en(en),",
            "    .x0(x0), .x1(x1), .x2(x2), .x3(x3), .x4(x4), .x5(x5), .x6(x6), .x7(x7),",
            "    .w_packed(w_packed), .scale_q16(scale_q16),",
            "    .istar_a(istar_a), .istar_b(istar_b),",
            "    .fwht_y0(fwht_y0), .fwht_y1(fwht_y1), .fwht_y2(fwht_y2), .fwht_y3(fwht_y3),",
            "    .fwht_y4(fwht_y4), .fwht_y5(fwht_y5), .fwht_y6(fwht_y6), .fwht_y7(fwht_y7),",
            "    .ternary_acc(ternary_acc), .q16_scaled_out(q16_scaled_out),",
            "    .istar_y(istar_y), .istar_trap(istar_trap), .istar_valid(istar_valid)",
            "  );",
            "",
            "  always #5 clk = ~clk;",
            "  initial begin",
            "    clk = 0; rst_n = 0; en = 0;",
            "    #12; rst_n = 1; en = 1;",
        ]
        def _v_i32(v: int) -> str:
            iv = _wrap_i32(int(v))
            if iv == _I32_MIN:
                return "32'sh80000000"
            return f"32'sd{iv}" if iv >= 0 else f"-32'sd{-iv}"

        for idx, vec in enumerate(vectors):
            wp = pack_ternary_weights(vec["weights"])
            for i in range(8):
                tb_lines.append(f"    x{i} = {_v_i32(vec['x'][i])};")
            tb_lines.append(f"    w_packed = 16'd{wp};")
            tb_lines.append(f"    scale_q16 = {_v_i32(vec['scale_q16'])};")
            tb_lines.append(f"    istar_a = 7'd{int(vec['istar_a'])}; istar_b = 7'd{int(vec['istar_b'])};")
            tb_lines.append("    @(posedge clk); #1;")
            tb_lines.append(
                f'    $display("{idx}:%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d|%0d|%0d|%0d|%0d",'
                " fwht_y0,fwht_y1,fwht_y2,fwht_y3,fwht_y4,fwht_y5,fwht_y6,fwht_y7,"
                " ternary_acc, q16_scaled_out, istar_y, istar_trap);"
            )
        tb_lines.append("    $finish;\n  end\nendmodule")
        tb_path.write_text("\n".join(tb_lines), encoding="utf-8")

        _run_wsl(
            [
                "iverilog",
                "-g2001",
                "-o",
                _win_to_wsl_path(vvp_path),
                _win_to_wsl_path(VDNA_Q16_RTL_PATH),
                _win_to_wsl_path(ISTAR_ALU_RTL_PATH),
                _win_to_wsl_path(RTL_CORE_PATH),
                _win_to_wsl_path(tb_path),
            ]
        )
        vvp_proc = _run_wsl(["vvp", _win_to_wsl_path(vvp_path)])

        results: list[dict[str, Any]] = []
        for line in vvp_proc.stdout.strip().splitlines():
            if ":" not in line or "|" not in line:
                continue
            _, rest = line.split(":", 1)
            fwht_s, tacc_s, qout_s, iy_s, trap_s = rest.split("|")
            results.append(
                {
                    "fwht": [int(v) for v in fwht_s.split(",")],
                    "ternary_acc": int(tacc_s),
                    "q16_scaled_out": int(qout_s),
                    "istar_y": int(iy_s),
                    "istar_trap": bool(int(trap_s)),
                }
            )
        if len(results) != len(vectors):
            raise LT2SiliconError(f"RTL simulation produced {len(results)} outputs, expected {len(vectors)}")
        return results


def run_lt2_fpfree_silicon_verification(
    vectors: Sequence[dict[str, Any]] = LT2_SILICON_VECTORS,
) -> dict[str, Any]:
    """Run full LT-2 Floating-Point-Free Silicon verification:
    - Static RTL zero-float + multiplier-free FWHT/ternary audit,
    - 16 KiB L1 Cayley LUT verification (size == 16384 B, non-Abelian ab != ba, sticky trap),
    - FWHT involution H_8(H_8(x)) == 8x check,
    - Bit-exact 3-substrate parity across Python, C11 (`FP_COMPUTE_COUNT == 0`), and Verilog RTL (`iverilog`/`vvp`),
    - Canonical zero-float `KeyStateCapsule` dual-audited by `audit.py` + `audit.mjs`.
    """
    rtl_audit = audit_rtl_zero_float_and_multiplier_free()
    cayley_lut = load_istar_cayley_lut()

    # 1. Python exact integer reference
    py_results: list[dict[str, Any]] = []
    fwht_involution_all_exact = True
    for vec in vectors:
        y = sylvester_fwht8_py(vec["x"])
        y2 = sylvester_fwht8_py(y)
        if any(y2[i] != _wrap_i32(8 * int(vec["x"][i])) for i in range(8)):
            fwht_involution_all_exact = False
        wp = pack_ternary_weights(vec["weights"])
        tacc = ternary_mac8_py(y, wp)
        qout = q16_mul_tie_even_py(tacc, int(vec["scale_q16"]))
        iy = cayley_lut[((int(vec["istar_a"]) & 0x7F) << 7) | (int(vec["istar_b"]) & 0x7F)]
        py_results.append(
            {
                "fwht": y,
                "ternary_acc": tacc,
                "q16_scaled_out": qout,
                "istar_y": iy,
                "istar_trap": iy >= 120,
            }
        )

    # 2. C11 zero-float binary + objdump/readelf audit
    c11_results, c11_audit = _run_c11_silicon_reference(vectors, cayley_lut)

    # 3. Verilog-2001 RTL simulation via iverilog + vvp
    rtl_results = _run_verilog_rtl_simulation(vectors)

    py_digest = domain_digest("vl.lt2.silicon-outputs.v1", {"outputs": py_results})
    c11_digest = domain_digest("vl.lt2.silicon-outputs.v1", {"outputs": c11_results})
    rtl_digest = domain_digest("vl.lt2.silicon-outputs.v1", {"outputs": rtl_results})
    all_three_identical = (py_digest == c11_digest == rtl_digest) and (py_results == c11_results == rtl_results)

    # Verify algebraic properties directly on RTL outputs by inspecting actual vector pairs/inputs:
    # 1. Non-Abelian 2I: exists swapped pair (a, b) and (b, a) in `vectors` with rtl(a*b) != rtl(b*a).
    pair_outputs: dict[tuple[int, int], int] = {
        (int(vec["istar_a"]) & 0x7F, int(vec["istar_b"]) & 0x7F): int(res["istar_y"])
        for vec, res in zip(vectors, rtl_results, strict=True)
    }
    rtl_non_abelian_verified = any(
        (b, a) in pair_outputs and pair_outputs[(a, b)] != pair_outputs[(b, a)]
        for (a, b) in pair_outputs
        if a != b
    )
    # 2. Sticky trap absorption: at least one trap input (a >= 120 or b >= 120) was tested,
    #    and EVERY trap input produced `istar_trap is True` and `istar_y >= 120`.
    trap_results = [
        res
        for vec, res in zip(vectors, rtl_results, strict=True)
        if (int(vec["istar_a"]) & 0x7F) >= 120 or (int(vec["istar_b"]) & 0x7F) >= 120
    ]
    rtl_sticky_trap_verified = bool(trap_results) and all(
        res["istar_trap"] is True and int(res["istar_y"]) >= 120 for res in trap_results
    )

    capsule_state_digest = domain_digest(
        "vl.lt2.silicon-tile.v1",
        {
            "py_digest": py_digest,
            "c11_digest": c11_digest,
            "rtl_digest": rtl_digest,
            "cayley_lut_bytes": len(cayley_lut),
            "c11_fp_compute_count": c11_audit["fp_compute_count"],
        },
    )
    capsule = KeyStateCapsule.from_gtns_envelope(
        capsule_id="lt2-fpfree-silicon-tile-v1",
        triple_seal_digest=capsule_state_digest,
        codec_profile="lt2_fwht8_ternary_q16_istar_lut16k_v1",
        container_version="2.2",
        five_adic_bucket=len(vectors) % 25,
        rho_ppm=1_000_000,
        k3_status="true",
        conflict_h1=False,
        seal_tag="istar8_2i_u64",
        state_digest=capsule_state_digest,
        resident_bytes=len(cayley_lut),
        max_local_bytes=32768,
        intention_scope="lt2:floating-point-free-silicon-rtl",
    ).to_dict()
    dual_audit = _dual_audit_capsule(capsule)

    report = {
        "schema": "vl.lt2.fpfree-silicon.receipt.v1",
        "vector_count": len(vectors),
        "cayley_lut_bytes": len(cayley_lut),
        "fwht_involution_exact": fwht_involution_all_exact,
        "rtl_audit": rtl_audit,
        "c11_binary_audit": c11_audit,
        "substrate_digests": {
            "python": py_digest,
            "c11": c11_digest,
            "verilog_rtl": rtl_digest,
        },
        "all_three_identical": all_three_identical,
        "rtl_non_abelian_2i_verified": rtl_non_abelian_verified,
        "rtl_sticky_trap_verified": rtl_sticky_trap_verified,
        "capsule_digest": capsule_state_digest,
        "dual_audit": dual_audit,
    }
    validate_canonical_metadata_v1(report)
    return report
