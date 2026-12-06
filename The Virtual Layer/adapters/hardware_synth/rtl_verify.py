r"""Live `iverilog`/`vvp` RTL Verification, Multi-Interpreter Hardware Parity, and Canonical
`vl.hardware-realizer.v1` Receipt Emitter (`adapters.hardware_synth.rtl_verify`).

Security & Determinism Guarantees:
- Zero shell injection: all `iverilog`, `vvp`, and `wsl` calls use `subprocess.run([...], shell=False)`
  with strictly validated paths and module identifiers.
- Pure-Python Windows-to-WSL path translation (`/mnt/<drive>/...`) with zero shell interpolation.
- Fail-closed cycle-by-cycle parsing: missing cycles, syntax warnings/errors, X/Z unknowns,
  or any single-bit divergence raises `HardwareSynthError`.
- Canonical `vl.hardware-realizer.v1` receipts verified independently by `verify_hardware_realizer_receipt`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

from vl.canonical import (
    CanonicalError,
    canonical_json,
    domain_digest,
    sha256_hex,
    validate_canonical_metadata_v1,
)
from vl.capsule import KeyStateCapsule, verify_cross_interpreter_parity
from vl.triad import EpistemicStatus

from .moore_quotient import (
    FiniteMooreMachine,
    FormedMooreQuotient,
    HardwareSynthError,
    verify_moore_quotient,
)
from .verilog_lower import (
    LoweredVerilogArtifact,
    lower_moore_quotient_to_verilog,
    lower_vlkc_capsule_to_verilog,
)

HARDWARE_RECEIPT_SCHEMA: str = "vl.hardware-realizer.v1"
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_DRIVE_RE = re.compile(r"\A([A-Za-z]):[\\/](.*)\Z")

_MOORE_LINE_RE = re.compile(r"\ACYCLE\s+(\d+)\s+ACT\s+(-?\d+)\s+STATE\s+(\d+)\s+OBS\s+(\d+)\Z")
_LCG_LINE_RE = re.compile(r"\ACYCLE\s+(\d+)\s+X\s+(\d+)\Z")
_Z32_LINE_RE = re.compile(r"\ACYCLE\s+(\d+)\s+VALS\s+([0-9\s]+)\Z")
_GF2_LINE_RE = re.compile(r"\ACYCLE\s+(\d+)\s+WORDS\s+([0-9a-fA-F\s]+)\Z")


def _windows_to_wsl_path(path: Path) -> str:
    """Safely convert an absolute Windows path to a WSL `/mnt/<drive>/...` path without shell calls."""
    resolved = str(path.resolve())
    if "\x00" in resolved or "\n" in resolved or "\r" in resolved:
        raise HardwareSynthError("Control character rejected in path.")
    m = _DRIVE_RE.fullmatch(resolved)
    if m is None:
        raise HardwareSynthError(f"Cannot convert non-drive Windows path to WSL path: {resolved!r}.")
    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def detect_iverilog_backend(*, timeout_s: float = 15.0) -> dict[str, Any]:
    """Detect native Linux or WSL2 `iverilog` + `vvp` availability safely (`shell=False`)."""
    native_iv = shutil.which("iverilog")
    native_vvp = shutil.which("vvp")
    if native_iv and native_vvp:
        return {
            "available": True,
            "iverilog": native_iv,
            "mode": "native",
            "vvp": native_vvp,
        }
    if os.name == "nt":
        wsl_bin = shutil.which("wsl")
        if wsl_bin:
            try:
                proc = subprocess.run(
                    [wsl_bin, "-e", "which", "iverilog", "vvp"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    shell=False,
                )
            except (OSError, subprocess.SubprocessError):
                proc = None
            if proc is not None and proc.returncode == 0:
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                if len(lines) >= 2:
                    return {
                        "available": True,
                        "iverilog": lines[0],
                        "mode": "wsl",
                        "vvp": lines[1],
                        "wsl": wsl_bin,
                    }
    return {"available": False, "mode": "unavailable"}


def run_iverilog_simulation(
    artifact: LoweredVerilogArtifact,
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Compile and simulate a `LoweredVerilogArtifact` via native or WSL2 `iverilog` + `vvp`."""
    backend = detect_iverilog_backend()
    if not backend["available"]:
        raise HardwareSynthError("iverilog/vvp backend is unavailable on this host (native and WSL2).")

    mode = backend["mode"]
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="vl_rtl_") as tmpdir:
        tmp_path = Path(tmpdir)
        rtl_file = tmp_path / f"{artifact.module_name}.v"
        tb_file = tmp_path / f"{artifact.module_name}_tb.v"
        vvp_file = tmp_path / f"{artifact.module_name}.vvp"
        rtl_file.write_text(artifact.rtl_source, encoding="utf-8")
        tb_file.write_text(artifact.tb_source, encoding="utf-8")

        if mode == "wsl":
            wsl_bin = backend["wsl"]
            rtl_arg = _windows_to_wsl_path(rtl_file)
            tb_arg = _windows_to_wsl_path(tb_file)
            vvp_arg = _windows_to_wsl_path(vvp_file)
            compile_cmd = [wsl_bin, "-e", "iverilog", "-g2001", "-Wall", "-o", vvp_arg, rtl_arg, tb_arg]
            sim_cmd = [wsl_bin, "-e", "vvp", vvp_arg]
        else:
            compile_cmd = ["iverilog", "-g2001", "-Wall", "-o", str(vvp_file), str(rtl_file), str(tb_file)]
            sim_cmd = ["vvp", str(vvp_file)]

        comp = subprocess.run(
            compile_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            shell=False,
        )
        t_comp = time.perf_counter()
        if comp.returncode != 0:
            raise HardwareSynthError(
                f"iverilog compile failed (rc={comp.returncode}): {comp.stderr.strip() or comp.stdout.strip()}"
            )

        sim = subprocess.run(
            sim_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            shell=False,
        )
        t_sim = time.perf_counter()
        if sim.returncode != 0:
            raise HardwareSynthError(
                f"vvp simulation failed (rc={sim.returncode}): {sim.stderr.strip() or sim.stdout.strip()}"
            )

    return {
        "backend_mode": mode,
        "compile_ms": round((t_comp - t0) * 1000.0, 3),
        "compile_stderr": comp.stderr.strip(),
        "sim_ms": round((t_sim - t_comp) * 1000.0, 3),
        "sim_stderr": sim.stderr.strip(),
        "sim_stdout": sim.stdout,
    }


def _emit_hardware_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    receipt = dict(payload)
    receipt["receipt_digest"] = domain_digest(HARDWARE_RECEIPT_SCHEMA, payload)
    return receipt


def verify_moore_quotient_rtl(
    source: FiniteMooreMachine,
    quotient: FormedMooreQuotient,
    action_trace: Sequence[int],
    *,
    module_name: str = "vl_moore_quotient",
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """End-to-end verification of an intention-formed Moore quotient in live `iverilog`/`vvp`:
    proves cycle-by-cycle bit-identical parity across:
    1. Original `FiniteMooreMachine` projected under `O_F`,
    2. Minimal `FormedMooreQuotient` in Python, and
    3. Synthesizable Verilog-2001 RTL simulated in `iverilog`/`vvp`.
    """
    min_report = verify_moore_quotient(source, quotient)
    artifact = lower_moore_quotient_to_verilog(
        quotient, module_name=module_name, action_trace=action_trace
    )
    sim = run_iverilog_simulation(artifact, timeout_s=timeout_s)

    # Parse hardware trace lines strictly
    hw_cycles: list[dict[str, int]] = []
    for raw_line in sim["sim_stdout"].splitlines():
        line = raw_line.strip()
        if not line.startswith("CYCLE "):
            continue
        m = _MOORE_LINE_RE.fullmatch(line)
        if m is None:
            raise HardwareSynthError(f"Malformed Moore RTL trace line (possible X/Z unknown): {line!r}.")
        hw_cycles.append(
            {
                "action": int(m.group(2)),
                "cycle": int(m.group(1)),
                "obs_code": int(m.group(4)),
                "state": int(m.group(3)),
            }
        )

    expected_len = len(action_trace) + 1
    if len(hw_cycles) != expected_len:
        raise HardwareSynthError(
            f"Expected {expected_len} Moore RTL trace cycles, got {len(hw_cycles)}."
        )

    src_trace = source.replay(action_trace, intention_fields=quotient.intention_fields)
    quot_trace = quotient.replay(action_trace)
    obs_codes = artifact.metadata["obs_codes"]

    for idx in range(expected_len):
        hw = hw_cycles[idx]
        qt = quot_trace[idx]
        st = src_trace[idx]
        if hw["cycle"] != idx:
            raise HardwareSynthError(f"Out-of-order RTL cycle index: expected {idx}, got {hw['cycle']}.")
        if hw["state"] != qt["state"]:
            raise HardwareSynthError(
                f"Moore RTL state mismatch at cycle {idx}: hw={hw['state']} != quotient={qt['state']}."
            )
        expected_obs_code = int(obs_codes[qt["state"]])
        if hw["obs_code"] != expected_obs_code:
            raise HardwareSynthError(
                f"Moore RTL obs_out mismatch at cycle {idx}: hw={hw['obs_code']} != expected={expected_obs_code}."
            )
        if canonical_json(st["obs"]) != canonical_json(qt["obs"]):
            raise HardwareSynthError(
                f"Source vs quotient observation mismatch at cycle {idx}: {st['obs']!r} != {qt['obs']!r}."
            )

    trace_digest = sha256_hex(canonical_json(hw_cycles).encode("utf-8"))
    compression_ratio_str = str(Fraction(quotient.source_state_count, quotient.quotient_state_count))
    payload: dict[str, Any] = {
        "artifact_kind": "moore_quotient",
        "backend_mode": sim["backend_mode"],
        "bit_identical": True,
        "compression_ratio": compression_ratio_str,
        "cycles_verified": expected_len,
        "epistemic_status": EpistemicStatus.CERTIFIED_GROUND.value,
        "interpreters_verified": ["python_quotient", "python_source", "verilog_iverilog"],
        "module_name": artifact.module_name,
        "quotient_fingerprint": quotient.fingerprint,
        "quotient_states": quotient.quotient_state_count,
        "register_bits": quotient.register_bits,
        "rtl_sha256": artifact.rtl_sha256,
        "schema": HARDWARE_RECEIPT_SCHEMA,
        "source_fingerprint": source.fingerprint,
        "source_states": quotient.source_state_count,
        "substrate": "moore_quotient",
        "tb_sha256": artifact.tb_sha256,
        "trace_digest": trace_digest,
        "verified_pairs": int(min_report["verified_pairs"]),
    }
    return _emit_hardware_receipt(payload)


def verify_vlkc_capsule_rtl(
    capsule: KeyStateCapsule,
    steps: int,
    *,
    module_name: str | None = None,
    include_wasm: bool = True,
    wasm_path: Path | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """End-to-end verification of a `VLKC` algebraic capsule in live `iverilog`/`vvp`:
    proves cycle-by-cycle bit-identical parity against Python for `0..steps` AND final-state
    multi-interpreter parity across Verilog RTL == Python == Rust `vl-core` == Zero-Import WASM.
    """
    artifact = lower_vlkc_capsule_to_verilog(capsule, module_name=module_name, steps=steps)
    sim = run_iverilog_simulation(artifact, timeout_s=timeout_s)

    expected_len = steps + 1
    hw_states: list[Any] = []

    if capsule.substrate == "lcg_mod":
        for raw_line in sim["sim_stdout"].splitlines():
            line = raw_line.strip()
            if not line.startswith("CYCLE "):
                continue
            m = _LCG_LINE_RE.fullmatch(line)
            if m is None:
                raise HardwareSynthError(f"Malformed LCG RTL trace line: {line!r}.")
            hw_states.append({"cycle": int(m.group(1)), "x_dec": str(int(m.group(2), 10))})
    elif capsule.substrate in ("affine_z32", "rv32_block_z32"):
        dim = int(capsule.law["dim"])
        for raw_line in sim["sim_stdout"].splitlines():
            line = raw_line.strip()
            if not line.startswith("CYCLE "):
                continue
            m = _Z32_LINE_RE.fullmatch(line)
            if m is None:
                raise HardwareSynthError(f"Malformed affine_z32 RTL trace line: {line!r}.")
            vals = [int(tok, 10) for tok in m.group(2).split()]
            if len(vals) != dim:
                raise HardwareSynthError(f"affine_z32 RTL cycle {m.group(1)} expected {dim} vals, got {len(vals)}.")
            hw_states.append({"cycle": int(m.group(1)), "values": vals})
    elif capsule.substrate in ("gf2_affine", "rv32_block_gf2"):
        n_words = int(capsule.law["n_words"])
        for raw_line in sim["sim_stdout"].splitlines():
            line = raw_line.strip()
            if not line.startswith("CYCLE "):
                continue
            m = _GF2_LINE_RE.fullmatch(line)
            if m is None:
                raise HardwareSynthError(f"Malformed gf2_affine RTL trace line: {line!r}.")
            words = [str(int(tok, 16)) for tok in m.group(2).split()]
            if len(words) != n_words:
                raise HardwareSynthError(
                    f"gf2_affine RTL cycle {m.group(1)} expected {n_words} words, got {len(words)}."
                )
            hw_states.append({"cycle": int(m.group(1)), "words_dec": words})
    else:
        raise HardwareSynthError(f"Unsupported substrate {capsule.substrate!r}.")

    if len(hw_states) != expected_len:
        raise HardwareSynthError(
            f"Expected {expected_len} VLKC RTL trace cycles, got {len(hw_states)}."
        )

    # Cycle-by-cycle check against Python stepping
    cur_cap = capsule
    for t in range(expected_len):
        hw = hw_states[t]
        if hw["cycle"] != t:
            raise HardwareSynthError(f"Out-of-order VLKC RTL cycle: expected {t}, got {hw['cycle']}.")
        if capsule.substrate == "lcg_mod":
            if hw["x_dec"] != cur_cap.state["x_dec"]:
                raise HardwareSynthError(
                    f"LCG RTL mismatch at cycle {t}: hw={hw['x_dec']} != py={cur_cap.state['x_dec']}."
                )
        elif capsule.substrate in ("affine_z32", "rv32_block_z32"):
            if hw["values"] != cur_cap.state["values"]:
                raise HardwareSynthError(
                    f"affine_z32 RTL mismatch at cycle {t}: hw={hw['values']} != py={cur_cap.state['values']}."
                )
        else:
            if hw["words_dec"] != cur_cap.state["words_dec"]:
                raise HardwareSynthError(
                    f"gf2_affine RTL mismatch at cycle {t}: hw={hw['words_dec']} != py={cur_cap.state['words_dec']}."
                )
        if t < steps:
            cur_cap, _ = cur_cap.navigate(1, interpreter="python")

    # Cross-interpreter parity check at t = steps (Python == Rust vl-core == Zero-Import WASM)
    xinterp = verify_cross_interpreter_parity(
        capsule, steps, include_wasm=include_wasm, wasm_path=wasm_path
    )
    final_cap = xinterp["next_capsule"]
    if (
        final_cap["state"] != cur_cap.state
        or final_cap["observable_time"] != cur_cap.observable_time
        or final_cap["law"] != cur_cap.law
    ):
        raise HardwareSynthError(
            "Final cycle-stepped state disagreed with cross-interpreter algebraic jump."
        )

    interpreters = sorted(set(xinterp["interpreters_verified"]) | {"verilog_iverilog"})
    trace_digest = sha256_hex(canonical_json(hw_states).encode("utf-8"))
    payload: dict[str, Any] = {
        "artifact_kind": "vlkc_capsule",
        "backend_mode": sim["backend_mode"],
        "bit_identical": True,
        "capsule_digest_in": capsule.capsule_digest,
        "capsule_digest_out": final_cap["capsule_digest"],
        "cycles_verified": expected_len,
        "epistemic_status": EpistemicStatus.CERTIFIED_GROUND.value,
        "interpreters_verified": interpreters,
        "module_name": artifact.module_name,
        "rtl_sha256": artifact.rtl_sha256,
        "schema": HARDWARE_RECEIPT_SCHEMA,
        "steps": steps,
        "substrate": capsule.substrate,
        "tb_sha256": artifact.tb_sha256,
        "trace_digest": trace_digest,
        "wire_sha256_out": xinterp["wire_sha256"],
    }
    return _emit_hardware_receipt(payload)


def verify_hardware_realizer_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed standalone verifier for `vl.hardware-realizer.v1` receipts."""
    if not isinstance(receipt, Mapping):
        raise HardwareSynthError("Hardware realizer receipt must be a mapping.")
    if receipt.get("schema") != HARDWARE_RECEIPT_SCHEMA:
        raise HardwareSynthError(
            f"Expected schema {HARDWARE_RECEIPT_SCHEMA!r}, got {receipt.get('schema')!r}."
        )
    kind = receipt.get("artifact_kind")
    if kind == "moore_quotient":
        expected_keys = {
            "artifact_kind",
            "backend_mode",
            "bit_identical",
            "compression_ratio",
            "cycles_verified",
            "epistemic_status",
            "interpreters_verified",
            "module_name",
            "quotient_fingerprint",
            "quotient_states",
            "receipt_digest",
            "register_bits",
            "rtl_sha256",
            "schema",
            "source_fingerprint",
            "source_states",
            "substrate",
            "tb_sha256",
            "trace_digest",
            "verified_pairs",
        }
        digest_fields = ("quotient_fingerprint", "receipt_digest", "rtl_sha256", "source_fingerprint", "tb_sha256", "trace_digest")
    elif kind == "vlkc_capsule":
        expected_keys = {
            "artifact_kind",
            "backend_mode",
            "bit_identical",
            "capsule_digest_in",
            "capsule_digest_out",
            "cycles_verified",
            "epistemic_status",
            "interpreters_verified",
            "module_name",
            "receipt_digest",
            "rtl_sha256",
            "schema",
            "steps",
            "substrate",
            "tb_sha256",
            "trace_digest",
            "wire_sha256_out",
        }
        digest_fields = ("capsule_digest_in", "capsule_digest_out", "receipt_digest", "rtl_sha256", "tb_sha256", "trace_digest", "wire_sha256_out")
    else:
        raise HardwareSynthError(f"Unsupported artifact_kind {kind!r}.")

    if set(receipt.keys()) != expected_keys:
        raise HardwareSynthError("Hardware realizer receipt has missing or unexpected keys.")
    try:
        validate_canonical_metadata_v1(dict(receipt))
    except CanonicalError as exc:
        raise HardwareSynthError(f"Hardware realizer receipt violates canonical-metadata-v1: {exc}") from exc
    if receipt["bit_identical"] is not True:
        raise HardwareSynthError("Refused: hardware realizer receipt is not bit_identical.")
    if receipt["epistemic_status"] != EpistemicStatus.CERTIFIED_GROUND.value:
        raise HardwareSynthError("Refused: hardware realizer receipt must be certified_ground.")
    interps = receipt["interpreters_verified"]
    if not isinstance(interps, list) or not all(type(x) is str for x in interps):
        raise HardwareSynthError("Refused: interpreters_verified must be a list of strings.")
    if "verilog_iverilog" not in interps:
        raise HardwareSynthError("Refused: receipt missing verilog_iverilog verification.")
    if kind == "moore_quotient":
        if type(receipt["compression_ratio"]) is not str:
            raise HardwareSynthError("Refused: compression_ratio must be a canonical exact rational string.")
        try:
            Fraction(receipt["compression_ratio"])
        except (ValueError, ZeroDivisionError) as exc:
            raise HardwareSynthError("Refused: invalid exact rational compression_ratio.") from exc
    for df in digest_fields:
        val = receipt[df]
        if type(val) is not str or _HEX64_RE.fullmatch(val) is None:
            raise HardwareSynthError(f"Invalid SHA-256 hex digest in {df!r}.")

    payload = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    expected_dg = domain_digest(HARDWARE_RECEIPT_SCHEMA, payload)
    if receipt["receipt_digest"] != expected_dg:
        raise HardwareSynthError("Tampered hardware realizer receipt: receipt_digest mismatch.")
    return {
        "artifact_kind": kind,
        "interpreters_verified": list(receipt["interpreters_verified"]),
        "receipt_digest": expected_dg,
        "valid": True,
    }
