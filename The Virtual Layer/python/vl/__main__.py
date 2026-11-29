r"""Command-Line Interface for **The Virtual Layer** (`python -m vl`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

from vl.accel import BRIDGE
from vl.continuous import dogfood_virtual_layer_workspace
from vl.signal import verify_differential_backends, verify_signal8_exhaustive

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def _ensure_workspace_root() -> None:
    ws = str(WORKSPACE_ROOT)
    if ws not in sys.path:
        sys.path.insert(0, ws)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "status"

    if cmd == "status":
        _ensure_workspace_root()
        from adapters.linux_net import probe_linux_net_capabilities

        cuda_info: dict[str, Any] = {"available": False}
        try:
            from adapters.cuda import CUDA_BRIDGE

            cuda_info = CUDA_BRIDGE.device_info
        except Exception:
            cuda_info = {"available": False}

        wasm_path = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
        print(
            json.dumps(
                {
                    "cuda": cuda_info,
                    "linux_net": probe_linux_net_capabilities(),
                    "native_vl_core_loaded": BRIDGE.is_native_loaded,
                    "platform": sys.platform,
                    "python_version": sys.version.split()[0],
                    "wasm_built": wasm_path.is_file(),
                    "wasm_bytes": wasm_path.stat().st_size if wasm_path.is_file() else 0,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if cmd == "verify":
        sig8 = verify_signal8_exhaustive()
        diff = verify_differential_backends()
        r_py = subprocess.run(
            [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--selftest"],
            check=True,
            capture_output=True,
            text=True,
        )
        out = {
            "audit_py": json.loads(r_py.stdout),
            "differential_backends_cases": diff["cases_checked"],
            "signal8_cases": sig8["total_cases"],
            "status": "PASS" if sig8["status"] == "PASS" and diff["status"] == "PASS" else "FAIL",
        }
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out["status"] == "PASS" else 1

    if cmd == "dogfood":
        res = dogfood_virtual_layer_workspace()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["status"] == "PASS" else 1

    print("Usage: python -m vl [status|verify|dogfood]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
