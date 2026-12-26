r"""Zero-Trust 3-Way Certified RUP Proof Engine (`vl.rup_proof`).

Provides:
1. Native Rust `vl-core` 2-watched-literal CDCL solver with live RUP proof emission
   (`solve_cnf_rup_rust`) and independent backward-trimming RUP verifier (`verify_and_trim_rup_rust`).
2. Completely independent zero-dependency pure-Python 2-watched-literal RUP proof verifier
   (`verify_rup_python`).
3. Completely independent zero-import WebAssembly (`vl_wasm.wasm`, `imports === 0`) RUP proof
   verifier (`verify_rup_wasm`).
4. Unified 3-way zero-trust certifier (`solve_and_certify_cnf_3way`) verifying every `SAT` model
   against raw clauses and every `UNSAT` RUP proof bit-identically across Python, Native Rust,
   and 0-import WebAssembly.

Governing Soundness Equation (formally proved in `VLMath.Core.Stage30ComputationSoundness`):
$$\mathrm{UP}\bigl(F \cup \{C_1,\dots,C_{i-1}\} \cup \{\neg\ell : \ell \in C_i\}\bigr) \vdash \bot
  \;\Longrightarrow\; F \models C_i, \qquad C_m = \emptyset \;\Longrightarrow\; \neg\operatorname{SAT}(F).$$
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import subprocess
import time
from array import array
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from vl.accel import BRIDGE

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


class RupProofError(ValueError):
    """Raised when a CNF stream or RUP proof is malformed or fails verification."""


def encode_clauses_to_stream(n_vars: int, clauses: Sequence[Sequence[int]]) -> array:
    """Encode DIMACS clauses into a canonical flat 0-terminated `int32` stream."""
    if type(n_vars) is not int or n_vars < 0 or n_vars > 0x7FFF_FFFF:
        raise RupProofError(f"n_vars must be an int in [0, 2^31 - 1], got {n_vars!r}")
    out = array("i")
    for cl in clauses:
        for lit in cl:
            if type(lit) is not int or lit == 0 or abs(lit) > n_vars:
                raise RupProofError(f"Invalid literal {lit!r} for n_vars={n_vars}")
            out.append(lit)
        out.append(0)
    return out


def decode_stream_to_clauses(stream: Sequence[int]) -> list[list[int]]:
    """Decode a flat 0-terminated `int32` stream back into clause lists."""
    clauses: list[list[int]] = []
    cur: list[int] = []
    for tok in stream:
        itok = int(tok)
        if itok == 0:
            clauses.append(cur)
            cur = []
        else:
            cur.append(itok)
    if cur:
        raise RupProofError("Unterminated clause at end of 0-terminated DIMACS stream")
    return clauses


def stream_sha256(stream: array) -> str:
    """Compute canonical little-endian int32 SHA-256 digest of a DIMACS stream."""
    buf = array("i", stream)
    if buf.itemsize != 4:
        raise RupProofError("Expected 4-byte int32 array")
    import sys

    if sys.byteorder != "little":
        buf.byteswap()
    return hashlib.sha256(buf.tobytes()).hexdigest()


def verify_cnf_model_raw(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    model: Sequence[int],
) -> bool:
    """Independently verify a 0/1 model assignment against every clause."""
    if len(model) != n_vars:
        return False
    for cl in clauses:
        sat = False
        for lit in cl:
            v = abs(lit) - 1
            if v < 0 or v >= n_vars:
                return False
            val = model[v]
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                sat = True
                break
        if not sat:
            return False
    return True


def _normalize_lits_py(raw_lits: Sequence[int], n_vars: int) -> list[int] | None:
    """Convert DIMACS clause to deduplicated internal u32-encoded literals; None if tautology."""
    if not raw_lits:
        return []
    enc: list[int] = []
    for d in raw_lits:
        if type(d) is not int or d == 0 or abs(d) > n_vars:
            raise RupProofError(f"Invalid literal {d!r} for n_vars={n_vars}")
        v = abs(d) - 1
        enc.append((v << 1) | (1 if d < 0 else 0))
    enc = sorted(set(enc))
    for i in range(len(enc) - 1):
        if (enc[i] ^ 1) == enc[i + 1]:
            return None
    return enc


def verify_rup_python(
    n_vars: int,
    formula_clauses: Sequence[Sequence[int]],
    proof_clauses: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Completely independent zero-dependency pure-Python 2-watched-literal RUP verifier."""
    t0 = time.perf_counter()
    if type(n_vars) is not int or n_vars < 0 or n_vars > 0x7FFF_FFFF:
        return {"valid": False, "error": "invalid_n_vars", "elapsed_ms": 0.0}
    if not proof_clauses:
        return {"valid": False, "error": "empty_proof", "elapsed_ms": 0.0}

    assigns = [-1] * n_vars  # -1 undef, 0 false, 1 true
    watches: list[list[int]] = [[] for _ in range(2 * n_vars)]
    clauses_db: list[list[int]] = []
    trail: list[int] = []

    def lit_val(lit: int) -> int:
        v = assigns[lit >> 1]
        if v == -1:
            return -1
        return 1 if v == (1 - (lit & 1)) else 0

    def bcp(qhead: int) -> bool:
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            false_lit = p ^ 1
            ws = watches[p]
            i = 0
            j = 0
            wlen = len(ws)
            conflict = False
            while i < wlen:
                cid = ws[i]
                cl = clauses_db[cid]
                if cl[0] == false_lit:
                    cl[0], cl[1] = cl[1], cl[0]
                first = cl[0]
                fv = lit_val(first)
                if fv == 1:
                    ws[j] = cid
                    j += 1
                    i += 1
                    continue
                found = False
                for k in range(2, len(cl)):
                    if lit_val(cl[k]) != 0:
                        cl[1], cl[k] = cl[k], cl[1]
                        watches[cl[1] ^ 1].append(cid)
                        found = True
                        break
                if found:
                    i += 1
                    continue
                ws[j] = cid
                j += 1
                i += 1
                if fv == 0:
                    conflict = True
                    while i < wlen:
                        ws[j] = ws[i]
                        j += 1
                        i += 1
                    break
                assigns[first >> 1] = 1 - (first & 1)
                trail.append(first)
            del ws[j:]
            if conflict:
                return True
        return False

    base_unsat = False
    try:
        for raw in formula_clauses:
            lits = _normalize_lits_py(raw, n_vars)
            if lits is None:
                continue
            cid = len(clauses_db)
            clauses_db.append(lits)
            if base_unsat:
                continue
            if not lits:
                base_unsat = True
            elif len(lits) == 1:
                l0 = lits[0]
                lv = lit_val(l0)
                if lv == 0:
                    base_unsat = True
                elif lv == -1:
                    assigns[l0 >> 1] = 1 - (l0 & 1)
                    trail.append(l0)
            else:
                watches[lits[0] ^ 1].append(cid)
                watches[lits[1] ^ 1].append(cid)

        if not base_unsat and bcp(0):
            base_unsat = True
        base_len = len(trail)

        derived_empty = False
        n_steps = len(proof_clauses)
        for idx, raw in enumerate(proof_clauses):
            is_last = idx + 1 == n_steps
            lits = _normalize_lits_py(raw, n_vars)
            if lits is None:
                if is_last:
                    return {
                        "valid": False,
                        "error": "missing_empty_clause",
                        "failed_step": idx,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    }
                continue

            if not base_unsat:
                rup_ok = False
                for l_enc in lits:
                    neg = l_enc ^ 1
                    lv = lit_val(neg)
                    if lv == 0:
                        rup_ok = True
                        break
                    if lv == -1:
                        assigns[neg >> 1] = 1 - (neg & 1)
                        trail.append(neg)
                if not rup_ok:
                    rup_ok = bcp(base_len)
                while len(trail) > base_len:
                    tlit = trail.pop()
                    assigns[tlit >> 1] = -1
                if not rup_ok:
                    return {
                        "valid": False,
                        "error": "rup_step_failed",
                        "failed_step": idx,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    }

            if not lits:
                derived_empty = True
                if not is_last:
                    return {
                        "valid": False,
                        "error": "trailing_clauses_after_empty",
                        "failed_step": idx,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    }
                break

            cid = len(clauses_db)
            clauses_db.append(lits)
            if not base_unsat:
                # Maintain 2-watched-literal invariant against already-propagated level-0 units:
                # partition UNDEF literals to the front; promote to L0 unit if exactly 1 UNDEF!
                satisfied_l0 = False
                undef_count = 0
                for k in range(len(lits)):
                    lv = lit_val(lits[k])
                    if lv == 1:
                        satisfied_l0 = True
                        break
                    if lv == -1:
                        lits[undef_count], lits[k] = lits[k], lits[undef_count]
                        undef_count += 1
                if not satisfied_l0:
                    if undef_count == 0:
                        base_unsat = True
                    elif undef_count == 1:
                        u = lits[0]
                        assigns[u >> 1] = 1 - (u & 1)
                        trail.append(u)
                        if bcp(base_len):
                            base_unsat = True
                        base_len = len(trail)
                    else:
                        watches[lits[0] ^ 1].append(cid)
                        watches[lits[1] ^ 1].append(cid)
    except RupProofError as exc:
        return {
            "valid": False,
            "error": str(exc),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    if not derived_empty:
        return {
            "valid": False,
            "error": "missing_empty_clause",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    return {
        "valid": True,
        "steps_verified": len(proof_clauses),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def _bind_rust_rup(lib: ctypes.CDLL) -> None:
    if getattr(lib, "_vl_rup_bound", False):
        return
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_sz_p = ctypes.POINTER(ctypes.c_size_t)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.vl_cdcl_solve_rup.argtypes = [
        ctypes.c_uint32,
        c_i32_p,
        ctypes.c_size_t,
        ctypes.c_uint64,
        c_i8_p,
        c_i32_p,
        ctypes.c_size_t,
        c_sz_p,
        c_u64_p,
        c_u64_p,
    ]
    lib.vl_cdcl_solve_rup.restype = ctypes.c_int32

    lib.vl_rup_verify_and_trim.argtypes = [
        ctypes.c_uint32,
        c_i32_p,
        ctypes.c_size_t,
        c_i32_p,
        ctypes.c_size_t,
        c_i32_p,
        ctypes.c_size_t,
        c_sz_p,
        c_u64_p,
        c_u64_p,
    ]
    lib.vl_rup_verify_and_trim.restype = ctypes.c_int32

    if hasattr(lib, "vl_lrat_emit_from_rup"):
        lib.vl_lrat_emit_from_rup.argtypes = [
            ctypes.c_uint32,
            c_i32_p,
            ctypes.c_size_t,
            c_i32_p,
            ctypes.c_size_t,
            c_i32_p,
            ctypes.c_size_t,
            c_sz_p,
            c_u64_p,
            c_u64_p,
            c_u64_p,
        ]
        lib.vl_lrat_emit_from_rup.restype = ctypes.c_int32

    if hasattr(lib, "vl_lrat_verify"):
        lib.vl_lrat_verify.argtypes = [
            ctypes.c_uint32,
            c_i32_p,
            ctypes.c_size_t,
            c_i32_p,
            ctypes.c_size_t,
        ]
        lib.vl_lrat_verify.restype = ctypes.c_int32

    lib._vl_rup_bound = True  # type: ignore[attr-defined]


def solve_cnf_rup_rust(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    *,
    max_conflicts: int = 500_000,
    initial_proof_cap: int = 2_000_000,
) -> dict[str, Any]:
    """Solve CNF with native Rust `vl-core` 2-watched-literal CDCL + live RUP proof emission."""
    lib = BRIDGE._lib
    if lib is None:
        raise RupProofError("Native vl-core library is not loaded")
    _bind_rust_rup(lib)

    t0 = time.perf_counter()
    fstream = encode_clauses_to_stream(n_vars, clauses)
    f_arr = (ctypes.c_int32 * max(1, len(fstream))).from_buffer(
        fstream if len(fstream) > 0 else array("i", [0])
    )
    model_buf = (ctypes.c_int8 * max(1, n_vars))()
    proof_cap = max(1024, initial_proof_cap)
    proof_arr = array("i", [0]) * proof_cap
    proof_len_out = ctypes.c_size_t(0)
    confl_out = ctypes.c_uint64(0)
    props_out = ctypes.c_uint64(0)

    while True:
        p_c = (ctypes.c_int32 * len(proof_arr)).from_buffer(proof_arr)
        rc = lib.vl_cdcl_solve_rup(
            n_vars,
            f_arr,
            len(fstream),
            max_conflicts,
            model_buf,
            p_c,
            len(proof_arr),
            ctypes.byref(proof_len_out),
            ctypes.byref(confl_out),
            ctypes.byref(props_out),
        )
        if rc == -3 and proof_len_out.value > len(proof_arr):
            proof_arr = array("i", [0]) * (proof_len_out.value + 1024)
            continue
        break

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if rc < 0:
        raise RupProofError(f"vl_cdcl_solve_rup failed with rc={rc}")

    status = "SAT" if rc == 1 else ("UNSAT" if rc == 0 else "UNKNOWN")
    model = [int(model_buf[i]) for i in range(n_vars)] if rc == 1 else None
    rup_stream = proof_arr[: proof_len_out.value] if rc == 0 else None
    if rc == 1 and model is not None and not verify_cnf_model_raw(n_vars, clauses, model):
        raise RupProofError("Rust CDCL SAT model failed independent Python verification")

    return {
        "status": status,
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "model": model,
        "rup_stream": rup_stream,
        "rup_stream_ints": len(rup_stream) if rup_stream is not None else 0,
        "conflicts": int(confl_out.value),
        "propagations": int(props_out.value),
        "elapsed_ms": dt_ms,
    }


def verify_and_trim_rup_rust(
    n_vars: int,
    formula_stream: array,
    proof_stream: array,
) -> dict[str, Any]:
    """Independently verify & backward-trim a RUP proof using native Rust `vl-core`."""
    lib = BRIDGE._lib
    if lib is None:
        raise RupProofError("Native vl-core library is not loaded")
    _bind_rust_rup(lib)

    t0 = time.perf_counter()
    f_c = (ctypes.c_int32 * max(1, len(formula_stream))).from_buffer(
        formula_stream if len(formula_stream) > 0 else array("i", [0])
    )
    p_c = (ctypes.c_int32 * max(1, len(proof_stream))).from_buffer(
        proof_stream if len(proof_stream) > 0 else array("i", [0])
    )
    trim_arr = array("i", [0]) * max(16, len(proof_stream) + 16)
    trim_len_out = ctypes.c_size_t(0)
    core_out = ctypes.c_uint64(0)
    steps_out = ctypes.c_uint64(0)

    while True:
        t_c = (ctypes.c_int32 * len(trim_arr)).from_buffer(trim_arr)
        rc = lib.vl_rup_verify_and_trim(
            n_vars,
            f_c,
            len(formula_stream),
            p_c,
            len(proof_stream),
            t_c,
            len(trim_arr),
            ctypes.byref(trim_len_out),
            ctypes.byref(core_out),
            ctypes.byref(steps_out),
        )
        if rc == -8 and trim_len_out.value > len(trim_arr):
            trim_arr = array("i", [0]) * (trim_len_out.value + 64)
            continue
        break

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if rc != 1:
        return {
            "valid": False,
            "error_code": int(rc),
            "elapsed_ms": dt_ms,
        }
    trimmed = trim_arr[: trim_len_out.value]
    return {
        "valid": True,
        "core_formula_clauses": int(core_out.value),
        "active_proof_steps": int(steps_out.value),
        "trimmed_stream": trimmed,
        "trimmed_stream_ints": len(trimmed),
        "elapsed_ms": dt_ms,
    }


def verify_rup_wasm(
    n_vars: int,
    formula_stream: array,
    proof_stream: array,
    *,
    wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Independently verify a RUP proof inside Node.js zero-import `vl_wasm.wasm` (`imports === 0`)."""
    wp = wasm_path
    if wp is None:
        cand_web = WORKSPACE_ROOT / "web" / "vl_wasm.wasm"
        cand_tgt = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
        wp = cand_web if cand_web.is_file() else cand_tgt
    if not wp.is_file():
        raise RupProofError(f"Zero-import vl_wasm.wasm not found at {wp}")

    import sys

    f_le = array("i", formula_stream)
    p_le = array("i", proof_stream)
    if sys.byteorder != "little":
        f_le.byteswap()
        p_le.byteswap()
    f_bytes = f_le.tobytes()
    p_bytes = p_le.tobytes()
    payload = (
        int(n_vars).to_bytes(4, "little")
        + len(formula_stream).to_bytes(4, "little")
        + len(proof_stream).to_bytes(4, "little")
        + f_bytes
        + p_bytes
    )

    js = (
        "const fs=require('fs');"
        f"const wp={json.dumps(str(wp))};"
        "const wbuf=fs.readFileSync(wp);"
        "const mod=new WebAssembly.Module(wbuf);"
        "const imps=WebAssembly.Module.imports(mod);"
        "if(imps.length!==0){process.stderr.write('non-zero imports: '+imps.length);process.exit(2);}"
        "const inst=new WebAssembly.Instance(mod,{});"
        "const exp=inst.exports;"
        "const chunks=[];"
        "process.stdin.on('data',c=>chunks.push(c));"
        "process.stdin.on('end',()=>{"
        "  const inp=Buffer.concat(chunks);"
        "  const nVars=inp.readUInt32LE(0);"
        "  const fLen=inp.readUInt32LE(4);"
        "  const pLen=inp.readUInt32LE(8);"
        "  const fBytes=inp.subarray(12,12+fLen*4);"
        "  const pBytes=inp.subarray(12+fLen*4,12+fLen*4+pLen*4);"
        "  const t0=process.hrtime.bigint();"
        "  const fPtr=exp.vl_wasm_arena_alloc(Math.max(4,fBytes.length));"
        "  const pPtr=exp.vl_wasm_arena_alloc(Math.max(4,pBytes.length));"
        "  if(!fPtr||!pPtr){process.stderr.write('arena alloc failed');process.exit(3);}"
        "  const mem=new Uint8Array(exp.memory.buffer);"
        "  mem.set(fBytes,fPtr);"
        "  mem.set(pBytes,pPtr);"
        "  const rc=exp.vl_wasm_rup_verify_at(nVars,fPtr,fLen,pPtr,pLen);"
        "  const dtMs=Number(process.hrtime.bigint()-t0)/1e6;"
        "  exp.vl_wasm_arena_reset();"
        "  process.stdout.write(JSON.stringify({rc,imports:imps.length,wasm_bytes:wbuf.length,elapsed_ms:Math.round(dtMs*1000)/1000}));"
        "});"
    )
    proc = subprocess.run(
        ["node", "-e", js],
        input=payload,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RupProofError(
            f"WASM RUP verifier host error (rc={proc.returncode}): {proc.stderr.decode('utf-8', 'replace').strip()}"
        )
    res = json.loads(proc.stdout.decode("utf-8"))
    rc = int(res["rc"])
    return {
        "valid": rc == 1,
        "rc": rc,
        "wasm_imports": int(res["imports"]),
        "wasm_bytes": int(res["wasm_bytes"]),
        "elapsed_ms": float(res["elapsed_ms"]),
    }


def solve_and_certify_cnf_3way(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    *,
    raw_clause_count: int | None = None,
    max_conflicts: int = 500_000,
    include_wasm: bool = True,
    return_trimmed_clauses: bool = False,
) -> dict[str, Any]:
    """Solve CNF in native Rust CDCL and independently certify:
    - SAT: verify model against all raw clauses (and full clauses).
    - UNSAT: 3-way verify RUP proof across Native Rust (with core trim), Pure Python,
      and 0-import WebAssembly (`vl_wasm.wasm`, `imports === 0`).
    """
    fstream = encode_clauses_to_stream(n_vars, clauses)
    solved = solve_cnf_rup_rust(n_vars, clauses, max_conflicts=max_conflicts)
    out: dict[str, Any] = {
        "status": solved["status"],
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "conflicts": solved["conflicts"],
        "propagations": solved["propagations"],
        "solve_ms": solved["elapsed_ms"],
        "formula_sha256": stream_sha256(fstream),
    }

    if solved["status"] == "SAT":
        model = solved["model"]
        assert model is not None
        raw_slice = clauses[:raw_clause_count] if raw_clause_count is not None else clauses
        raw_ok = verify_cnf_model_raw(n_vars, raw_slice, model)
        full_ok = verify_cnf_model_raw(n_vars, clauses, model)
        if not (raw_ok and full_ok):
            raise RupProofError("SAT witness failed independent raw/full clause check")
        out.update(
            {
                "certified": True,
                "raw_verified": raw_ok,
                "model": model,
            }
        )
        return out

    if solved["status"] == "UNSAT":
        rup_stream = solved["rup_stream"]
        assert rup_stream is not None
        raw_steps = rup_stream.count(0)

        # 1. Native Rust independent verifier + backward core trimmer
        rust_ver = verify_and_trim_rup_rust(n_vars, fstream, rup_stream)
        if not rust_ver["valid"]:
            raise RupProofError(f"Rust RUP verifier rejected solver proof: {rust_ver}")
        trimmed_stream = rust_ver["trimmed_stream"]

        # 1b. Re-verify the trimmed proof itself in Rust
        rust_recheck = verify_and_trim_rup_rust(n_vars, fstream, trimmed_stream)
        if not rust_recheck["valid"]:
            raise RupProofError(f"Rust RUP re-check rejected trimmed proof: {rust_recheck}")

        # 2. Pure-Python independent verifier on the trimmed RUP proof
        trimmed_clauses = decode_stream_to_clauses(trimmed_stream)
        py_ver = verify_rup_python(n_vars, clauses, trimmed_clauses)
        if not py_ver["valid"]:
            raise RupProofError(f"Python RUP verifier rejected trimmed proof: {py_ver}")

        verifiers = ["rust", "python"]
        wasm_info: dict[str, Any] | None = None
        # 3. 0-import WebAssembly independent verifier on the trimmed RUP proof
        if include_wasm:
            wasm_info = verify_rup_wasm(n_vars, fstream, trimmed_stream)
            if not wasm_info["valid"] or wasm_info["wasm_imports"] != 0:
                raise RupProofError(f"0-import WASM RUP verifier rejected trimmed proof: {wasm_info}")
            verifiers.append("wasm0")

        out.update(
            {
                "certified": True,
                "rup_verified_3way": include_wasm and len(verifiers) == 3,
                "verifiers_passed": verifiers,
                "raw_proof_steps": raw_steps,
                "trimmed_proof_steps": rust_ver["active_proof_steps"],
                "core_formula_clauses": rust_ver["core_formula_clauses"],
                "trimmed_proof_sha256": stream_sha256(trimmed_stream),
                "rust_verify_trim_ms": rust_ver["elapsed_ms"],
                "python_verify_ms": py_ver["elapsed_ms"],
                "wasm_verify_ms": wasm_info["elapsed_ms"] if wasm_info else None,
                "wasm_imports": wasm_info["wasm_imports"] if wasm_info else None,
            }
        )
        if return_trimmed_clauses:
            out["trimmed_clauses"] = trimmed_clauses
        return out

    out["certified"] = False
    return out


def decode_lrat_stream(lrat_stream: Sequence[int]) -> list[tuple[int, list[int], list[int]]]:
    """Decode a flat `i32` LRAT stream into `[(step_id, clause_lits, hint_ids), ...]`."""
    steps: list[tuple[int, list[int], list[int]]] = []
    pos = 0
    total = len(lrat_stream)
    while pos < total:
        raw_sid = lrat_stream[pos]
        if isinstance(raw_sid, bool):
            raise RupProofError(f"Invalid boolean LRAT step_id {raw_sid!r}")
        sid = int(raw_sid)
        pos += 1
        if sid <= 0:
            raise RupProofError(f"Invalid LRAT step_id {sid}")
        cl: list[int] = []
        saw_cl_z = False
        while pos < total:
            raw_tok = lrat_stream[pos]
            if isinstance(raw_tok, bool):
                raise RupProofError(f"Invalid boolean LRAT literal {raw_tok!r}")
            tok = int(raw_tok)
            pos += 1
            if tok == 0:
                saw_cl_z = True
                break
            cl.append(tok)
        if not saw_cl_z:
            raise RupProofError("Unterminated LRAT clause")
        hints: list[int] = []
        saw_h_z = False
        while pos < total:
            raw_tok = lrat_stream[pos]
            if isinstance(raw_tok, bool):
                raise RupProofError(f"Invalid boolean LRAT hint_id {raw_tok!r}")
            tok = int(raw_tok)
            pos += 1
            if tok == 0:
                saw_h_z = True
                break
            if tok <= 0:
                raise RupProofError(f"Invalid LRAT hint_id {tok}")
            hints.append(tok)
        if not saw_h_z:
            raise RupProofError("Unterminated LRAT hint list")
        steps.append((sid, cl, hints))
    return steps


def verify_lrat_python(
    n_vars: int,
    formula_clauses: Sequence[Sequence[int]],
    lrat_stream: Sequence[int],
) -> dict[str, Any]:
    """Completely independent zero-dependency pure-Python linear-time `O(sum |hints|)` LRAT verifier."""
    t0 = time.perf_counter()
    if type(n_vars) is not int or n_vars < 0 or n_vars > 0x7FFF_FFFF:
        return {"valid": False, "error": "invalid_n_vars", "elapsed_ms": 0.0}
    if not lrat_stream:
        return {"valid": False, "error": "empty_lrat", "elapsed_ms": 0.0}

    try:
        db: dict[int, list[int] | None] = {}
        for idx, raw in enumerate(formula_clauses, start=1):
            db[idx] = _normalize_lits_py(raw, n_vars)
        max_id = len(formula_clauses)

        assigns = [-1] * n_vars
        trail: list[int] = []
        steps = decode_lrat_stream(lrat_stream)
        if not steps:
            return {"valid": False, "error": "empty_lrat", "elapsed_ms": 0.0}

        derived_empty = False
        total_hints = 0
        for step_idx, (sid, raw_cl, hints) in enumerate(steps):
            if derived_empty:
                return {
                    "valid": False,
                    "error": "trailing_after_empty",
                    "failed_step": step_idx,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            if sid <= max_id:
                return {
                    "valid": False,
                    "error": "non_monotonic_step_id",
                    "failed_step": step_idx,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            lits = _normalize_lits_py(raw_cl, n_vars)
            if lits is None:
                # Even on a tautological non-final clause, reject out-of-range/forward/gap hint IDs fail-closed.
                for hid in hints:
                    if hid <= 0 or hid > max_id:
                        return {
                            "valid": False,
                            "error": "invalid_hint_id",
                            "failed_step": step_idx,
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        }
                db[sid] = None
                max_id = sid
                continue

            for l_enc in lits:
                neg = l_enc ^ 1
                v = neg >> 1
                if assigns[v] == -1:
                    assigns[v] = 1 - (neg & 1)
                    trail.append(neg)

            if not hints:
                while trail:
                    assigns[trail.pop() >> 1] = -1
                return {
                    "valid": False,
                    "error": "empty_hints",
                    "failed_step": step_idx,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

            conflict = False
            for h_idx, hid in enumerate(hints):
                total_hints += 1
                if conflict or hid not in db or hid > max_id:
                    while trail:
                        assigns[trail.pop() >> 1] = -1
                    return {
                        "valid": False,
                        "error": "invalid_hint_id",
                        "failed_step": step_idx,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    }
                hcl = db[hid]
                if hcl is None:
                    while trail:
                        assigns[trail.pop() >> 1] = -1
                    return {
                        "valid": False,
                        "error": "tautological_hint",
                        "failed_step": step_idx,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    }
                unit_lit = -1
                undef_cnt = 0
                satisfied = False
                for lit in hcl:
                    v = assigns[lit >> 1]
                    if v == -1:
                        undef_cnt += 1
                        unit_lit = lit
                        if undef_cnt > 1:
                            break
                    elif v == (1 - (lit & 1)):
                        satisfied = True
                        break
                if satisfied or undef_cnt > 1:
                    while trail:
                        assigns[trail.pop() >> 1] = -1
                    return {
                        "valid": False,
                        "error": "non_unit_or_satisfied_hint",
                        "failed_step": step_idx,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    }
                if undef_cnt == 0:
                    if h_idx + 1 != len(hints):
                        while trail:
                            assigns[trail.pop() >> 1] = -1
                        return {
                            "valid": False,
                            "error": "trailing_hints_after_conflict",
                            "failed_step": step_idx,
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        }
                    conflict = True
                else:
                    assigns[unit_lit >> 1] = 1 - (unit_lit & 1)
                    trail.append(unit_lit)

            while trail:
                assigns[trail.pop() >> 1] = -1

            if not conflict:
                return {
                    "valid": False,
                    "error": "no_conflict_derived",
                    "failed_step": step_idx,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

            db[sid] = lits
            max_id = sid
            if not lits:
                derived_empty = True
    except RupProofError as exc:
        return {
            "valid": False,
            "error": str(exc),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    if not derived_empty:
        return {
            "valid": False,
            "error": "missing_empty_clause",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    return {
        "valid": True,
        "steps_verified": len(steps),
        "total_hints": total_hints,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def emit_lrat_from_rup_rust(
    n_vars: int,
    formula_stream: array,
    proof_stream: array,
) -> dict[str, Any]:
    """Convert any valid RUP proof into a minimal linear-time LRAT stream using native Rust `vl-core`."""
    lib = BRIDGE._lib
    if lib is None or not hasattr(lib, "vl_lrat_emit_from_rup"):
        raise RupProofError("Native vl-core library with LRAT support is not loaded")
    _bind_rust_rup(lib)

    t0 = time.perf_counter()
    f_c = (ctypes.c_int32 * max(1, len(formula_stream))).from_buffer(
        formula_stream if len(formula_stream) > 0 else array("i", [0])
    )
    p_c = (ctypes.c_int32 * max(1, len(proof_stream))).from_buffer(
        proof_stream if len(proof_stream) > 0 else array("i", [0])
    )
    lrat_arr = array("i", [0]) * max(64, len(proof_stream) * 4 + 64)
    lrat_len_out = ctypes.c_size_t(0)
    core_out = ctypes.c_uint64(0)
    steps_out = ctypes.c_uint64(0)
    hints_out = ctypes.c_uint64(0)

    while True:
        o_c = (ctypes.c_int32 * len(lrat_arr)).from_buffer(lrat_arr)
        rc = lib.vl_lrat_emit_from_rup(
            n_vars,
            f_c,
            len(formula_stream),
            p_c,
            len(proof_stream),
            o_c,
            len(lrat_arr),
            ctypes.byref(lrat_len_out),
            ctypes.byref(core_out),
            ctypes.byref(steps_out),
            ctypes.byref(hints_out),
        )
        if rc == -8 and lrat_len_out.value > len(lrat_arr):
            lrat_arr = array("i", [0]) * (lrat_len_out.value + 128)
            continue
        break

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if rc != 1:
        return {"valid": False, "error_code": int(rc), "elapsed_ms": dt_ms}
    lrat_stream = lrat_arr[: lrat_len_out.value]
    return {
        "valid": True,
        "core_formula_clauses": int(core_out.value),
        "lrat_steps": int(steps_out.value),
        "total_hints": int(hints_out.value),
        "lrat_stream": lrat_stream,
        "lrat_sha256": stream_sha256(lrat_stream),
        "elapsed_ms": dt_ms,
    }


def verify_lrat_rust(n_vars: int, formula_stream: array, lrat_stream: array) -> dict[str, Any]:
    """Independently verify a linear-time LRAT proof using native Rust `vl-core`."""
    lib = BRIDGE._lib
    if lib is None or not hasattr(lib, "vl_lrat_verify"):
        raise RupProofError("Native vl-core library with LRAT support is not loaded")
    _bind_rust_rup(lib)

    t0 = time.perf_counter()
    f_c = (ctypes.c_int32 * max(1, len(formula_stream))).from_buffer(
        formula_stream if len(formula_stream) > 0 else array("i", [0])
    )
    l_c = (ctypes.c_int32 * max(1, len(lrat_stream))).from_buffer(
        lrat_stream if len(lrat_stream) > 0 else array("i", [0])
    )
    rc = lib.vl_lrat_verify(n_vars, f_c, len(formula_stream), l_c, len(lrat_stream))
    return {
        "valid": int(rc) == 1,
        "rc": int(rc),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def verify_lrat_wasm(
    n_vars: int,
    formula_stream: array,
    lrat_stream: array,
    *,
    wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Independently verify a linear-time LRAT proof in 0-import `vl_wasm.wasm` (`imports === 0`)."""
    wp = wasm_path
    if wp is None:
        cand_web = WORKSPACE_ROOT / "web" / "vl_wasm.wasm"
        cand_tgt = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
        wp = cand_web if cand_web.is_file() else cand_tgt
    if not wp.is_file():
        raise RupProofError(f"Zero-import vl_wasm.wasm not found at {wp}")

    import sys

    f_le = array("i", formula_stream)
    l_le = array("i", lrat_stream)
    if sys.byteorder != "little":
        f_le.byteswap()
        l_le.byteswap()
    f_bytes = f_le.tobytes()
    l_bytes = l_le.tobytes()
    payload = (
        int(n_vars).to_bytes(4, "little")
        + len(formula_stream).to_bytes(4, "little")
        + len(lrat_stream).to_bytes(4, "little")
        + f_bytes
        + l_bytes
    )

    js = (
        "const fs=require('fs');"
        f"const wp={json.dumps(str(wp))};"
        "const wbuf=fs.readFileSync(wp);"
        "const mod=new WebAssembly.Module(wbuf);"
        "const imps=WebAssembly.Module.imports(mod);"
        "if(imps.length!==0){process.stderr.write('non-zero imports: '+imps.length);process.exit(2);}"
        "const inst=new WebAssembly.Instance(mod,{});"
        "const exp=inst.exports;"
        "const chunks=[];"
        "process.stdin.on('data',c=>chunks.push(c));"
        "process.stdin.on('end',()=>{"
        "  const inp=Buffer.concat(chunks);"
        "  const nVars=inp.readUInt32LE(0);"
        "  const fLen=inp.readUInt32LE(4);"
        "  const lLen=inp.readUInt32LE(8);"
        "  const fBytes=inp.subarray(12,12+fLen*4);"
        "  const lBytes=inp.subarray(12+fLen*4,12+fLen*4+lLen*4);"
        "  const t0=process.hrtime.bigint();"
        "  const fPtr=exp.vl_wasm_arena_alloc(Math.max(4,fBytes.length));"
        "  const lPtr=exp.vl_wasm_arena_alloc(Math.max(4,lBytes.length));"
        "  if(!fPtr||!lPtr){process.stderr.write('arena alloc failed');process.exit(3);}"
        "  const mem=new Uint8Array(exp.memory.buffer);"
        "  mem.set(fBytes,fPtr);"
        "  mem.set(lBytes,lPtr);"
        "  const rc=exp.vl_wasm_lrat_verify_at(nVars,fPtr,fLen,lPtr,lLen);"
        "  const dtMs=Number(process.hrtime.bigint()-t0)/1e6;"
        "  exp.vl_wasm_arena_reset();"
        "  process.stdout.write(JSON.stringify({rc,imports:imps.length,wasm_bytes:wbuf.length,elapsed_ms:Math.round(dtMs*1000)/1000}));"
        "});"
    )
    proc = subprocess.run(
        ["node", "-e", js],
        input=payload,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RupProofError(
            f"WASM LRAT verifier host error (rc={proc.returncode}): {proc.stderr.decode('utf-8', 'replace').strip()}"
        )
    res = json.loads(proc.stdout.decode("utf-8"))
    rc = int(res["rc"])
    return {
        "valid": rc == 1,
        "rc": rc,
        "wasm_imports": int(res["imports"]),
        "wasm_bytes": int(res["wasm_bytes"]),
        "elapsed_ms": float(res["elapsed_ms"]),
    }


def emit_and_certify_lrat_3way(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    rup_stream: array,
    *,
    include_wasm: bool = True,
) -> dict[str, Any]:
    """Emit a strictly linear-time LRAT proof from `rup_stream` and independently verify it
    bit-identically across Native Rust, Pure Python, and 0-import `vl_wasm.wasm` (`imports === 0`)."""
    fstream = encode_clauses_to_stream(n_vars, clauses)
    em = emit_lrat_from_rup_rust(n_vars, fstream, rup_stream)
    if not em["valid"]:
        raise RupProofError(f"Rust LRAT emission failed: {em}")
    lstream = em["lrat_stream"]

    rust_v = verify_lrat_rust(n_vars, fstream, lstream)
    if not rust_v["valid"]:
        raise RupProofError(f"Rust LRAT verifier rejected emitted proof: {rust_v}")
    py_v = verify_lrat_python(n_vars, clauses, lstream)
    if not py_v["valid"]:
        raise RupProofError(f"Python LRAT verifier rejected emitted proof: {py_v}")

    verifiers = ["rust", "python"]
    wasm_v: dict[str, Any] | None = None
    if include_wasm:
        wasm_v = verify_lrat_wasm(n_vars, fstream, lstream)
        if not wasm_v["valid"] or wasm_v["wasm_imports"] != 0:
            raise RupProofError(f"0-import WASM LRAT verifier rejected emitted proof: {wasm_v}")
        verifiers.append("wasm0")

    return {
        "lrat_verified_3way": include_wasm and len(verifiers) == 3,
        "verifiers_passed": verifiers,
        "core_formula_clauses": em["core_formula_clauses"],
        "lrat_steps": em["lrat_steps"],
        "total_hints": em["total_hints"],
        "lrat_sha256": em["lrat_sha256"],
        "lrat_stream": lstream,
        "rust_emit_ms": em["elapsed_ms"],
        "rust_verify_ms": rust_v["elapsed_ms"],
        "python_verify_ms": py_v["elapsed_ms"],
        "wasm_verify_ms": wasm_v["elapsed_ms"] if wasm_v else None,
        "wasm_imports": wasm_v["wasm_imports"] if wasm_v else None,
    }


def _weaken_rup_clauses_by_cube(
    leaf_rup_clauses: Sequence[Sequence[int]],
    cube: Sequence[int],
) -> list[list[int]]:
    """Weaken a RUP proof of `F union {[l] : l in cube} |- []` into a valid global RUP derivation
    of `F |- neg(cube)` by adjoining `neg(cube) = [-l for l in cube]` to every non-tautological step."""
    neg_cube = [-int(lit) for lit in cube]
    neg_cube_set = set(neg_cube)
    cube_set = {int(lit) for lit in cube}
    weakened: list[list[int]] = []
    for cl in leaf_rup_clauses:
        # Skip any step containing a literal from `cube` (tautological once `neg_cube` is adjoined!)
        if any(lit in cube_set for lit in cl):
            continue
        merged = list(cl)
        for nl in neg_cube:
            if nl not in merged:
                merged.append(nl)
        weakened.append(merged)
    # Final step of leaf_rup_clauses was `[]`, so weakened[-1] is identically `neg_cube`!
    if not weakened or set(weakened[-1]) != neg_cube_set:
        weakened.append(list(neg_cube))
    return weakened


def cube_and_conquer_certify_3way(
    n_vars: int,
    clauses: Sequence[Sequence[int]],
    cubes: Sequence[Sequence[int]],
    *,
    raw_clause_count: int | None = None,
    max_conflicts_per_cube: int = 500_000,
    max_workers: int = 4,
    include_wasm: bool = True,
    emit_lrat: bool = True,
) -> dict[str, Any]:
    """Parallel Cube-and-Conquer solver with unified zero-trust 3-way RUP & linear-time LRAT proof composition.

    Governing Soundness Equation (formally proved in `VLMath.Core.Phase2DiscoverySoundness`):
    1. First certifies that `cubes` is a tautological cover (`{neg(C_i)}_i` is UNSAT via RUP `Pi_top`).
    2. Solves every cube leaf `F_i = F union {[l] : l in C_i}` in parallel via native Rust CDCL
       (releasing Python GIL across C-ABI threads).
    3. If ANY cube is `SAT`, verifies the model against raw clauses and returns `SAT`.
    4. If ALL cubes are `UNSAT`, weakens each leaf proof `P_i` to `P_i^{or neg(C_i)}` (deriving `neg(C_i)`),
       appends `Pi_top`, and independently verifies the single unified global proof across
       Rust + Pure Python + 0-import `vl_wasm.wasm` (both RUP and linear-time LRAT!).
    5. If any cube hits `max_conflicts_per_cube`, honestly returns `PARTIAL_FRONTIER` with exact
       counts of certified-refuted cubes and remaining open cubes (zero unverified claims).
    """
    if not cubes:
        raise RupProofError("Cube-and-Conquer requires at least one cube")
    t0 = time.perf_counter()

    # Validate cube literals strictly up front
    validated_cubes: list[list[int]] = []
    for c_idx, cube in enumerate(cubes):
        clean_cube: list[int] = []
        for lit in cube:
            if type(lit) is not int or lit == 0 or abs(lit) > n_vars:
                raise RupProofError(f"Invalid literal {lit!r} in cube {c_idx} for n_vars={n_vars}")
            clean_cube.append(lit)
        validated_cubes.append(clean_cube)

    # Step 1: Certify tautological cover (`negated_cubes` MUST be UNSAT!)
    negated_cubes = [[-lit for lit in cube] for cube in validated_cubes]
    top_res = solve_cnf_rup_rust(n_vars, negated_cubes, max_conflicts=50_000)
    if top_res["status"] != "UNSAT" or top_res["rup_stream"] is None:
        raise RupProofError(
            f"Cube set is NOT a tautological partition (negated cubes status={top_res['status']})"
        )
    top_rup_clauses = decode_stream_to_clauses(top_res["rup_stream"])

    # Step 2: Solve all leaf sub-problems in parallel across Rust threads
    base_clauses = [list(cl) for cl in clauses]

    def _solve_leaf(idx: int) -> tuple[int, list[int], dict[str, Any]]:
        cube = validated_cubes[idx]
        leaf_clauses = base_clauses + [[lit] for lit in cube]
        res = solve_cnf_rup_rust(n_vars, leaf_clauses, max_conflicts=max_conflicts_per_cube)
        return idx, cube, res

    workers = max(1, min(int(max_workers), len(validated_cubes)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        leaf_results = list(ex.map(_solve_leaf, range(len(validated_cubes))))

    total_conflicts = sum(int(r["conflicts"]) for _, _, r in leaf_results)
    total_props = sum(int(r["propagations"]) for _, _, r in leaf_results)

    # Check if any cube yielded a raw-verified SAT witness
    for idx, cube, res in leaf_results:
        if res["status"] == "SAT":
            model = res["model"]
            assert model is not None
            raw_slice = clauses[:raw_clause_count] if raw_clause_count is not None else clauses
            if not (verify_cnf_model_raw(n_vars, raw_slice, model) and verify_cnf_model_raw(n_vars, clauses, model)):
                raise RupProofError(f"Cube {idx} SAT model failed independent verification")
            return {
                "status": "SAT",
                "certified": True,
                "winning_cube_index": idx,
                "winning_cube": cube,
                "cubes_total": len(validated_cubes),
                "total_conflicts": total_conflicts,
                "total_propagations": total_props,
                "model": model,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    refuted_indices: list[int] = []
    open_indices: list[int] = []
    unified_rup_clauses: list[list[int]] = []
    direct_empty_proof: list[list[int]] | None = None
    for idx, cube, res in leaf_results:
        if res["status"] == "UNSAT" and res["rup_stream"] is not None:
            refuted_indices.append(idx)
            # Trim leaf proof before weakening to keep unified proof compact
            leaf_fstream = encode_clauses_to_stream(n_vars, base_clauses + [[lit] for lit in cube])
            leaf_trim = verify_and_trim_rup_rust(n_vars, leaf_fstream, res["rup_stream"])
            if not leaf_trim["valid"]:
                raise RupProofError(f"Leaf cube {idx} RUP verification failed: {leaf_trim}")
            leaf_trimmed_cls = decode_stream_to_clauses(leaf_trim["trimmed_stream"])
            if not cube:
                # Empty cube `[]` already proves `F |- []` directly with zero weakening!
                if direct_empty_proof is None:
                    direct_empty_proof = leaf_trimmed_cls
            elif direct_empty_proof is None:
                unified_rup_clauses.extend(_weaken_rup_clauses_by_cube(leaf_trimmed_cls, cube))
        else:
            open_indices.append(idx)

    if open_indices:
        return {
            "status": "PARTIAL_FRONTIER",
            "certified": False,
            "tautological_partition_certified": True,
            "cubes_total": len(validated_cubes),
            "cubes_refuted": len(refuted_indices),
            "cubes_open": len(open_indices),
            "refuted_cube_indices": refuted_indices,
            "open_cube_indices": open_indices,
            "total_conflicts": total_conflicts,
            "total_propagations": total_props,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # Step 3: All cubes refuted -> append top-level partition refutation (unless an empty cube already proved `F |- []`)
    if direct_empty_proof is not None:
        unified_rup_clauses = direct_empty_proof
    else:
        unified_rup_clauses.extend(top_rup_clauses)
    fstream = encode_clauses_to_stream(n_vars, clauses)
    unified_stream = encode_clauses_to_stream(n_vars, unified_rup_clauses)

    rust_ver = verify_and_trim_rup_rust(n_vars, fstream, unified_stream)
    if not rust_ver["valid"]:
        raise RupProofError(f"Unified Cube-and-Conquer RUP proof rejected by Rust: {rust_ver}")
    trimmed_stream = rust_ver["trimmed_stream"]
    trimmed_clauses = decode_stream_to_clauses(trimmed_stream)

    py_ver = verify_rup_python(n_vars, clauses, trimmed_clauses)
    if not py_ver["valid"]:
        raise RupProofError(f"Unified Cube-and-Conquer RUP proof rejected by Python: {py_ver}")
    verifiers = ["rust", "python"]
    wasm_ver: dict[str, Any] | None = None
    if include_wasm:
        wasm_ver = verify_rup_wasm(n_vars, fstream, trimmed_stream)
        if not wasm_ver["valid"] or wasm_ver["wasm_imports"] != 0:
            raise RupProofError(f"Unified Cube-and-Conquer RUP proof rejected by WASM0: {wasm_ver}")
        verifiers.append("wasm0")

    out: dict[str, Any] = {
        "status": "UNSAT",
        "certified": True,
        "tautological_partition_certified": True,
        "cubes_total": len(cubes),
        "cubes_refuted": len(refuted_indices),
        "cubes_open": 0,
        "rup_verified_3way": include_wasm and len(verifiers) == 3,
        "verifiers_passed": verifiers,
        "core_formula_clauses": rust_ver["core_formula_clauses"],
        "trimmed_proof_steps": rust_ver["active_proof_steps"],
        "trimmed_proof_sha256": stream_sha256(trimmed_stream),
        "trimmed_clauses": trimmed_clauses,
        "total_conflicts": total_conflicts,
        "total_propagations": total_props,
        "wasm_imports": wasm_ver["wasm_imports"] if wasm_ver else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }

    if emit_lrat:
        lrat_cert = emit_and_certify_lrat_3way(n_vars, clauses, trimmed_stream, include_wasm=include_wasm)
        out["lrat"] = {
            "lrat_verified_3way": lrat_cert["lrat_verified_3way"],
            "lrat_steps": lrat_cert["lrat_steps"],
            "total_hints": lrat_cert["total_hints"],
            "lrat_sha256": lrat_cert["lrat_sha256"],
            "rust_verify_ms": lrat_cert["rust_verify_ms"],
            "python_verify_ms": lrat_cert["python_verify_ms"],
            "wasm_verify_ms": lrat_cert["wasm_verify_ms"],
            "wasm_imports": lrat_cert["wasm_imports"],
        }
        out["lrat_stream"] = lrat_cert["lrat_stream"]

    return out


__all__ = [
    "RupProofError",
    "cube_and_conquer_certify_3way",
    "decode_lrat_stream",
    "decode_stream_to_clauses",
    "emit_and_certify_lrat_3way",
    "emit_lrat_from_rup_rust",
    "encode_clauses_to_stream",
    "solve_and_certify_cnf_3way",
    "solve_cnf_rup_rust",
    "stream_sha256",
    "verify_and_trim_rup_rust",
    "verify_cnf_model_raw",
    "verify_lrat_python",
    "verify_lrat_rust",
    "verify_lrat_wasm",
    "verify_rup_python",
    "verify_rup_wasm",
]
