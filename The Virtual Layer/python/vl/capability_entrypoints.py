r"""Canonical Executable Capability Entrypoints for **The Virtual Layer** (`vl.capability_entrypoints`).

Provides strictly typed JSON-contract callables and a CLI runner (`python -m vl.capability_entrypoints <id>`)
for `The Virtual Layer`'s exported `vl.capability-envelope.v1` manifests:
- `vl.stabilizer-rank.f12`: Exact cyclotomic $\mathbb{Z}[\zeta_8, 1/\sqrt{2}]$ QPG-6 CH-form Clifford+$T$
  amplitude evaluator (native Rust `vl-core` or exact pure-Python fallback, zero floating-point drift).
- `vl.rup-verifier`: Zero-trust independent RUP UNSAT proof verifier (`vl.rup_proof`) with exact
  DIMACS stream digests.
- `vl.remote-proof-observer`: Composed capability depending on `vl.intention-observer` and `vl.rup-verifier`
  that selectively observes ONLY a targeted proof section from a large remote HTTP-206 strong-ETag
  archive (`bytes_observed << total_bytes`) and independently verifies its RUP UNSAT certificate.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from vl.canonical import canonical_bytes, parse_strict_json, sha256_hex
from vl.intention_runtime import (
    execute_intention_capability,
    verify_intention_observation_receipt,
)
from vl.rup_proof import (
    encode_clauses_to_stream,
    stream_sha256,
    verify_rup_python,
)


def run_stabilizer_rank_f12(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Execute exact F12 QPG-6 CH-form stabilizer-rank amplitude evaluation with zero-float output."""
    from adapters.algosolve_bridge.stabilizer_rank import eval_clifford_t_amplitudes

    n_qubits = int(payload["n_qubits"])
    raw_gates = payload["gates"]
    gates: list[tuple[str, tuple[int, ...]]] = [
        (str(g[0]), tuple(int(q) for q in g[1])) for g in raw_gates
    ]
    basis_states = [int(x) for x in payload["basis_states"]]
    backend = str(payload.get("backend", "auto"))
    n_threads = int(payload.get("n_threads", 1))
    max_branches = int(payload.get("max_branches", 65_536))

    amps, meta = eval_clifford_t_amplitudes(
        n_qubits,
        gates,
        basis_states,
        backend=backend,
        max_branches=max_branches,
        n_threads=n_threads,
    )
    serialized_amps: list[dict[str, Any]] = []
    for x, amp in zip(basis_states, amps, strict=True):
        prob = amp.norm_squared_qsqrt2()
        serialized_amps.append(
            {
                "basis_state": x,
                "cyclotomic8": [amp.a0, amp.a1, amp.a2, amp.a3, amp.k],
                "is_zero": amp.is_zero(),
                "prob_qsqrt2": {
                    "irr_den": int(prob.b.denominator),
                    "irr_num": int(prob.b.numerator),
                    "rat_den": int(prob.a.denominator),
                    "rat_num": int(prob.a.numerator),
                },
            }
        )

    out_body: dict[str, Any] = {
        "amplitudes": serialized_amps,
        "backend": str(meta["backend"]),
        "n_branches": int(meta["n_branches"]),
        "n_qubits": n_qubits,
        "status": "verified",
        "t_count": int(meta["t_count"]),
    }
    rup_obstruction = payload.get("rup_obstruction")
    if rup_obstruction is not None:
        if not isinstance(rup_obstruction, Mapping):
            raise ValueError("rup_obstruction must be a JSON object when provided.")
        rup_res = run_rup_verifier(rup_obstruction)
        out_body["rup_obstruction_verified"] = bool(rup_res["valid"])
        out_body["rup_obstruction_result_sha256"] = str(rup_res["result_sha256"])
        if not rup_res["valid"]:
            out_body["status"] = "refused"
    out_body["result_sha256"] = sha256_hex(canonical_bytes(out_body))
    return out_body


def run_rup_verifier(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Execute independent zero-dependency RUP UNSAT proof verification (`vl.rup_proof.verify_rup_python`)."""
    n_vars = int(payload["n_vars"])
    formula_clauses = [[int(lit) for lit in cl] for cl in payload["formula_clauses"]]
    proof_clauses = [[int(lit) for lit in cl] for cl in payload["proof_clauses"]]

    f_stream = encode_clauses_to_stream(n_vars, formula_clauses)
    p_stream = encode_clauses_to_stream(n_vars, proof_clauses)
    verdict = verify_rup_python(n_vars, formula_clauses, proof_clauses)
    is_valid = bool(verdict.get("valid", False))

    out_body: dict[str, Any] = {
        "error": verdict.get("error"),
        "formula_clause_count": len(formula_clauses),
        "formula_sha256": stream_sha256(f_stream),
        "n_vars": n_vars,
        "proof_clause_count": len(proof_clauses),
        "proof_sha256": stream_sha256(p_stream),
        "status": "verified" if is_valid else "refused",
        "valid": is_valid,
    }
    out_body["result_sha256"] = sha256_hex(canonical_bytes(out_body))
    return out_body


def run_remote_proof_observer(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Selectively observe ONLY a proof section from a remote HTTP-206 strong-ETag archive and verify its RUP proof."""
    obs_payload: dict[str, Any] = {
        "allowed_hosts": list(payload.get("allowed_hosts") or ["127.0.0.1", "localhost", "::1"]),
        "intention": {
            "decode": "json",
            "format": str(payload.get("format", "auto")),
            "kind": "extract_section",
            "section_id": str(payload["section_id"]),
        },
        "require_strong_etag": bool(payload.get("require_strong_etag", True)),
        "url": str(payload["url"]),
    }
    if "budget" in payload:
        obs_payload["budget"] = dict(payload["budget"])

    obs_receipt = execute_intention_capability(obs_payload)
    if not verify_intention_observation_receipt(obs_receipt):
        raise ValueError("Intention observation receipt failed independent verification.")

    proof_doc = obs_receipt["answer"]["content"]
    if not isinstance(proof_doc, Mapping):
        raise TypeError("Observed remote proof section must decode to a JSON object.")

    rup_result = run_rup_verifier(
        {
            "formula_clauses": proof_doc["formula_clauses"],
            "n_vars": proof_doc["n_vars"],
            "proof_clauses": proof_doc["proof_clauses"],
        }
    )

    out_body: dict[str, Any] = {
        "observation_receipt_sha256": str(obs_receipt["receipt_sha256"]),
        "observation_telemetry": dict(obs_receipt["telemetry"]),
        "proof_verdict": rup_result,
        "section_id": str(payload["section_id"]),
        "status": "verified" if rup_result["valid"] else "refused",
        "valid": bool(rup_result["valid"]),
    }
    out_body["result_sha256"] = sha256_hex(canonical_bytes(out_body))
    return out_body


_CLI_DISPATCH = {
    "vl.intention-observer": execute_intention_capability,
    "vl.remote-proof-observer": run_remote_proof_observer,
    "vl.rup-verifier": run_rup_verifier,
    "vl.stabilizer-rank.f12": run_stabilizer_rank_f12,
}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] not in _CLI_DISPATCH:
        sys.stderr.write(f"Usage: python -m vl.capability_entrypoints <{'|'.join(sorted(_CLI_DISPATCH))}>\n")
        return 2
    raw_stdin = sys.stdin.buffer.read()
    payload = parse_strict_json(raw_stdin)
    result = _CLI_DISPATCH[args[0]](payload)
    sys.stdout.write(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
