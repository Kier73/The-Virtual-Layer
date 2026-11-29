r"""Phase 4 Verification Suite — RV32IM Basic-Block Ground Lifting (`Z/2^32Z` vs `F_2^32`),
Mixed-Ring & `MULR` Negative Controls, `SparseClock`, `ROPool` COW, and C11/QEMU Multiboot Parity."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

from adapters.rv32_boot import (
    ROPool,
    Rv32Machine,
    SparseClock,
    build_rv32_elf,
    rv_enc_b,
    rv_enc_i,
    rv_enc_r,
    rv_enc_s,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RV32_BOOT_DIR = WORKSPACE_ROOT / "adapters" / "rv32_boot"


def test_rv32im_elf_differential_lifting_affine_and_f2() -> None:
    """Differential equivalence: run unmodified RV32IM ELFs in both step-by-step and lifted Ground mode,
    verifying identical final registers, memory SHA-256 digests, exit codes, and W_ground < W_ref."""
    # Register numbers: a0=10, a1=11, a2=12, t0=5, t1=6, a7=17, zero=0
    # 1. Pure Z/2^32Z Affine Countdown Loop (n = 2000 iterations)
    elf_affine = build_rv32_elf([
        rv_enc_i(0x13, 10, 0, 0, 7),         # addi a0, x0, 7
        rv_enc_i(0x13, 11, 0, 0, 3),         # addi a1, x0, 3
        rv_enc_i(0x13, 5, 0, 0, 2000),       # addi t0, x0, 2000
        # loop_pc (offset 12):
        rv_enc_i(0x13, 12, 1, 10, 2),        # slli a2, a0, 2
        rv_enc_r(0x33, 10, 0, 12, 11, 0x00), # add  a0, a2, a1
        rv_enc_i(0x13, 10, 0, 10, 5),        # addi a0, a0, 5
        rv_enc_i(0x13, 11, 0, 11, 9),        # addi a1, a1, 9
        rv_enc_i(0x13, 5, 0, 5, -1),         # addi t0, t0, -1
        rv_enc_b(0x63, 1, 5, 0, -20),        # bne  t0, x0, -20
        # store & exit
        rv_enc_i(0x13, 6, 0, 0, 0x400),      # addi t1, x0, 0x400
        rv_enc_s(0x23, 2, 6, 10, 0),         # sw   a0, 0(t1)
        rv_enc_i(0x13, 17, 0, 0, 93),        # addi a7, x0, 93
        0x00000073,                          # ecall
    ])
    rep_step = Rv32Machine(elf_affine).run(enable_lifting=False)
    rep_lift = Rv32Machine(elf_affine).run(enable_lifting=True)

    assert rep_lift.registers == rep_step.registers
    assert rep_lift.mem_sha256 == rep_step.mem_sha256
    assert rep_lift.exit_code == rep_step.exit_code
    assert rep_lift.insn_retired == rep_step.insn_retired
    assert rep_lift.lifts_applied == 1
    assert rep_lift.last_lift_status == "LIFTED_Z2_32_AFFINE"
    assert rep_lift.work_units < rep_step.work_units

    # 2. Pure F_2^32 Bit-Linear Loop (Xorshift-style bit mixer, n = 2000 iterations -> `vl-core` Four-Russians!)
    elf_f2 = build_rv32_elf([
        rv_enc_i(0x13, 10, 0, 0, 0x35A),     # addi a0, x0, 0x35A
        rv_enc_i(0x13, 5, 0, 0, 2000),       # addi t0, x0, 2000
        # loop_pc:
        rv_enc_i(0x13, 10, 1, 10, 5),        # slli a0, a0, 5
        rv_enc_i(0x13, 10, 4, 10, 0x5A),     # xori a0, a0, 0x5A
        rv_enc_i(0x13, 10, 5, 10, 3),        # srli a0, a0, 3
        rv_enc_i(0x13, 10, 4, 10, 0x33),     # xori a0, a0, 0x33
        rv_enc_i(0x13, 5, 0, 5, -1),         # addi t0, t0, -1
        rv_enc_b(0x63, 1, 5, 0, -20),        # bne  t0, x0, -20
        # store & exit
        rv_enc_i(0x13, 6, 0, 0, 0x400),
        rv_enc_s(0x23, 2, 6, 10, 0),
        rv_enc_i(0x13, 17, 0, 0, 93),
        0x00000073,
    ])
    f2_step = Rv32Machine(elf_f2).run(enable_lifting=False)
    f2_lift = Rv32Machine(elf_f2).run(enable_lifting=True)
    assert f2_lift.registers == f2_step.registers
    assert f2_lift.mem_sha256 == f2_step.mem_sha256
    assert f2_lift.lifts_applied == 1
    assert f2_lift.last_lift_status == "LIFTED_F2_LINEAR"
    assert f2_lift.work_units < f2_step.work_units


def test_rv32im_negative_controls_nonaffine_mul_and_mixed_ring() -> None:
    """Negative Control: Loops containing `MULR` or mixed `Z/2^32Z`+`F_2` operations MUST refuse lifting
    and execute via fallback interpreter with zero semantic divergence."""
    # 1. Dynamic MULR loop
    elf_mul = build_rv32_elf([
        rv_enc_i(0x13, 10, 0, 0, 5),
        rv_enc_i(0x13, 11, 0, 0, 13),
        rv_enc_i(0x13, 5, 0, 0, 300),
        rv_enc_r(0x33, 10, 0, 10, 11, 0x01),  # mul a0, a0, a1 (RV32M!)
        rv_enc_i(0x13, 10, 0, 10, 7),
        rv_enc_i(0x13, 5, 0, 5, -1),
        rv_enc_b(0x63, 1, 5, 0, -12),
        rv_enc_i(0x13, 17, 0, 0, 93),
        0x00000073,
    ])
    m_step = Rv32Machine(elf_mul).run(enable_lifting=False)
    m_lift = Rv32Machine(elf_mul).run(enable_lifting=True)
    assert m_lift.lifts_applied == 0
    assert m_lift.lifts_refused >= 1
    assert m_lift.last_lift_status == "REFUSED_NONAFFINE_MUL"
    assert m_lift.registers == m_step.registers
    assert m_lift.mem_sha256 == m_step.mem_sha256

    # 2. Mixed Z/2^32Z (ADDI) + F_2 (XORI) loop
    elf_mixed = build_rv32_elf([
        rv_enc_i(0x13, 10, 0, 0, 42),
        rv_enc_i(0x13, 5, 0, 0, 300),
        rv_enc_i(0x13, 10, 0, 10, 17),        # addi (Z/2^32Z)
        rv_enc_i(0x13, 10, 4, 10, 0x55),      # xori (F_2)
        rv_enc_i(0x13, 5, 0, 5, -1),
        rv_enc_b(0x63, 1, 5, 0, -12),
        rv_enc_i(0x13, 17, 0, 0, 93),
        0x00000073,
    ])
    mx_step = Rv32Machine(elf_mixed).run(enable_lifting=False)
    mx_lift = Rv32Machine(elf_mixed).run(enable_lifting=True)
    assert mx_lift.lifts_applied == 0
    assert mx_lift.lifts_refused >= 1
    assert mx_lift.last_lift_status == "REFUSED_MIXED_RING"
    assert mx_lift.registers == mx_step.registers
    assert mx_lift.mem_sha256 == mx_step.mem_sha256


def test_sparse_clock_and_ropool_cow_semantics() -> None:
    sc = SparseClock(
        period_m=64,
        base_a=5,
        base_b=3,
        exceptions={7: (9, 11), 31: (13, 1), 50: (1, 99)},
    )
    assert sc.advance(17, 5000) == sc.step_reference(17, 5000)
    assert sc.advance(17, 5033) == sc.step_reference(17, 5033)

    pool = ROPool()
    p_parent = pool.alloc_space(4)
    pool.write_u32(p_parent, 16, 0xCAFE_BABE)
    p_child = pool.fork_space(p_parent)
    assert pool.cow_splits == 0
    pool.write_u32(p_child, 16, 0xDEAD_BEEF)
    assert pool.cow_splits == 1
    assert pool.read_u32(p_parent, 16) == 0xCAFE_BABE
    assert pool.read_u32(p_child, 16) == 0xDEAD_BEEF


def test_c11_and_qemu_multiboot_when_linux_toolchain_present() -> None:
    if sys.platform == "linux" and shutil.which("clang") and shutil.which("qemu-system-i386"):
        subprocess.run(["make", "-C", str(RV32_BOOT_DIR), "test"], check=True, capture_output=True)
        subprocess.run(["make", "-C", str(RV32_BOOT_DIR), "boot-test"], check=True, capture_output=True)
        subprocess.run(["make", "-C", str(RV32_BOOT_DIR), "clean"], check=True, capture_output=True)
