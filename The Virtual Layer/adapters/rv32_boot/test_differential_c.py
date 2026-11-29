"""Verify C11 RV32IM step-by-step vs lifted Ground differential equivalence across all 4 guest ELFs."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
RUNNER = ROOT / "build" / "vl-rv32-runner"


def run_elf(name: str) -> dict:
    proc = subprocess.run([str(RUNNER), str(ROOT / "build" / name)], check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def main() -> None:
    r_aff = run_elf("affine_loop.elf")
    assert r_aff["status"] == "PASS" and r_aff["lifts_applied"] == 1 and r_aff["last_lift_kind"] == 1
    assert r_aff["work_lift"] < r_aff["work_step"] // 50

    r_f2 = run_elf("xorshift_loop.elf")
    assert r_f2["status"] == "PASS" and r_f2["lifts_applied"] == 1 and r_f2["last_lift_kind"] == 2
    assert r_f2["work_lift"] < r_f2["work_step"] // 50

    r_mul = run_elf("nonaffine_mul.elf")
    assert r_mul["status"] == "PASS" and r_mul["lifts_applied"] == 0 and r_mul["lifts_refused"] >= 1
    assert r_mul["last_lift_kind"] == 4  # VL_LIFT_REFUSED_NONAFFINE

    r_mix = run_elf("mixed_ring.elf")
    assert r_mix["status"] == "PASS" and r_mix["lifts_applied"] == 0 and r_mix["lifts_refused"] >= 1
    assert r_mix["last_lift_kind"] == 3  # VL_LIFT_REFUSED_MIXED_RING

    print(json.dumps({"affine": r_aff, "f2": r_f2, "mixed_refused": r_mix, "mul_refused": r_mul, "status": "PASS"}))


if __name__ == "__main__":
    main()
