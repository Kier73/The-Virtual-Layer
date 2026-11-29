"""Real QEMU i386 Multiboot bare-metal boot + embedded RV32IM Ground-lifting parity test."""
import os
from pathlib import Path
import select
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
KERNEL = ROOT / "build" / "vl-boot.elf"


def main() -> None:
    qemu = shutil.which("qemu-system-i386") or shutil.which("qemu-system-x86_64")
    if not qemu:
        raise SystemExit("qemu-system-i386 not found")
    proc = subprocess.Popen(
        [
            qemu, "-machine", "pc", "-m", "32M",
            "-display", "none", "-monitor", "none", "-serial", "stdio",
            "-no-reboot", "-no-shutdown", "-kernel", str(KERNEL),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    transcript = bytearray()

    def wait_for(marker: bytes, timeout_s: float = 15.0) -> None:
        deadline = time.monotonic() + timeout_s
        while marker not in transcript:
            rem = deadline - time.monotonic()
            if rem <= 0 or not select.select([proc.stdout], [], [], rem)[0]:
                raise AssertionError(f"Timed out waiting for {marker!r}; got: {bytes(transcript)!r}")
            assert proc.stdout is not None
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                raise AssertionError(f"EOF waiting for {marker!r}; got: {bytes(transcript)!r}")
            transcript.extend(chunk)

    try:
        wait_for(b"vl-boot> ")
        assert b"THE VIRTUAL LAYER MULTIBOOT KERNEL ONLINE" in transcript
        assert b"VL-BOOT LIFT PARITY PASS" in transcript
        assert proc.stdin is not None
        proc.stdin.write(b"h\n")
        proc.stdin.flush()
        wait_for(b"HALTED_CLEAN")
        print('{"status":"PASS","qemu_multiboot":true,"rv32_bare_metal_lift_parity":true}')
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    main()
