"""Cross-Repository Canonical Capability Conformance & Resealing Suite.

Verifies Priority #5 of `CORE_SYSTEM_GRADUATION_AUDIT_2026-12-30.md`:
1. Single canonical normalization & deterministic resealing preserves runtime
   JSON-Schema constraints and structured invariants while satisfying BOTH
   `vl.capability_protocol` and `ifs_verify.capability_inheritance`.
2. Fail-closed refusal of floating-point values, JSON-Schema `"number"` wire types,
   and path traversal in executable artifacts.
3. Live workspace-wide dual-validator conformance across all active peer roots:
   0 TVL rejections, 0 IFS quarantines, 0 unresolved dependencies, 0 float refusals.
"""

from __future__ import annotations

import copy
import hashlib
import sys
from pathlib import Path

import pytest

VL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = VL_ROOT.parent
for _p in (str(VL_ROOT / "python"), str(VL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vl.capability_conformance import (
    audit_workspace_conformance,
    canonicalize_and_reseal_envelope,
    normalize_contract_block,
)
from vl.capability_protocol import (
    CapabilityArtifactError,
    CapabilityValidationError,
)


def test_normalize_contract_block_refuses_float_wire_types() -> None:
    with pytest.raises(CapabilityValidationError, match="floating-point"):
        normalize_contract_block(
            {
                "type": "object",
                "properties": {"ratio": {"type": "number", "minimum": 0, "maximum": 1}},
                "required": ["ratio"],
            },
            role="output",
        )
    with pytest.raises(CapabilityValidationError, match="floating-point"):
        normalize_contract_block(
            {
                "type": "object",
                "properties": {"x": {"type": "string", "format": "float"}},
            },
            role="input",
        )


def test_canonicalize_and_reseal_is_idempotent_and_blocks_traversal(tmp_path: Path) -> None:
    mod = tmp_path / "src" / "demo.py"
    mod.parent.mkdir(parents=True)
    src_bytes = b"def run(payload):\n    return {'ok': True}\n"
    mod.write_bytes(src_bytes)

    raw_env = {
        "schema": "vl.capability-envelope.v1",
        "identity": "demo.conformance-probe",
        "version": "1.0.0",
        "source_repository": "demo",
        "source_revision": "a" * 40,
        "intention": {"domain": "demo", "goal": "Verify canonical resealing"},
        "input_contract": {
            "type": "object",
            "properties": {"count": {"type": "integer", "minimum": 1}},
            "required": ["count"],
        },
        "output_contract": {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        },
        "invariants": [
            {"id": "inv.ok_true", "field": "ok", "op": "eq", "value": True},
        ],
        "dependencies": [],
        "executable_artifacts": [
            {
                "artifact_id": "demo_fn",
                "kind": "python_callable",
                "path": "src/demo.py",
                "entrypoint": "demo:run",
                "pythonpath": ["src"],
                "sha256": "0" * 64,
                "size_bytes": 1,
            }
        ],
        "verification_evidence": {
            "status": "verified",
            "passed": True,
            "failed_count": 0,
            "protocol": "unit",
            "suite": "tests/test_demo.py",
        },
        "resource_requirements": {
            "deterministic": True,
            "max_memory_bytes": 1048576,
            "max_wall_seconds": 5,
            "network_policy": "none",
        },
        "compatibility": {
            "envelope_schema": "vl.capability-envelope.v1",
            "platforms": ["linux", "windows", "darwin"],
            "python": ">=3.11",
        },
        "provenance": {
            "author": "Kier73",
            "producer": "demo",
            "created_at": "2027-01-02T00:00:00Z",
            "digest_algorithm": "sha256",
        },
    }

    sealed1 = canonicalize_and_reseal_envelope(raw_env, repo_root=tmp_path)
    sealed2 = canonicalize_and_reseal_envelope(sealed1, repo_root=tmp_path)
    assert sealed1 == sealed2
    assert sealed1["executable_artifacts"][0]["id"] == "demo_fn"
    assert sealed1["executable_artifacts"][0]["sha256"] == hashlib.sha256(src_bytes).hexdigest()
    assert sealed1["executable_artifacts"][0]["size_bytes"] == len(src_bytes)
    assert sealed1["input_contract"]["field_types"] == {"count": "int"}
    assert sealed1["output_contract"]["field_types"] == {"ok": "bool"}

    # Float injection refused fail-closed
    bad_float = copy.deepcopy(sealed1)
    bad_float["resource_requirements"]["max_wall_seconds"] = 5.5
    with pytest.raises(CapabilityValidationError, match="floating-point"):
        canonicalize_and_reseal_envelope(bad_float, repo_root=tmp_path)

    # Path traversal refused fail-closed
    bad_path = copy.deepcopy(sealed1)
    bad_path["executable_artifacts"][0]["path"] = "../escape.py"
    with pytest.raises(CapabilityArtifactError, match="escapes"):
        canonicalize_and_reseal_envelope(bad_path, repo_root=tmp_path)


def test_live_workspace_dual_validator_conformance_zero_quarantines() -> None:
    """Every active repository manifest in VL-E passes BOTH TVL and IFS strict validators."""
    if not (WORKSPACE_ROOT / "In-Formation-Space-main" / "ifs_verify" / "capability_inheritance.py").is_file():
        pytest.skip("Sibling In-Formation-Space-main checkout not present")
    report = audit_workspace_conformance(WORKSPACE_ROOT)
    assert report["tvl_rejected_count"] == 0, report["tvl_rejected"]
    assert report["tvl_valid_count"] >= 47
    ifs = report["ifs_audit"]
    assert ifs is not None
    assert ifs["strict_passed"] is True, ifs["strict_error"]
    assert ifs["quarantined_count"] == 0, ifs["quarantined"]
    assert ifs["unresolved_dependency_count"] == 0, ifs["unresolved_dependencies"]
    assert ifs["contract_refused_count"] == 0, ifs["contract_refused"]
    assert ifs["wcc_count"] == 1
    assert ifs["largest_wcc_count"] == ifs["node_count"] == 47
    assert ifs["largest_wcc_ratio_ppm"] == 1_000_000
    assert report["all_conformance_passed"] is True


def test_stabilizer_rank_f12_live_rup_obstruction_bridge() -> None:
    """Verify `vl.stabilizer-rank.f12` live optional RUP obstruction bridge to `vl.rup-verifier`."""
    from vl.capability_entrypoints import run_stabilizer_rank_f12

    base_req = {
        "n_qubits": 1,
        "gates": [["H", [0]], ["T", [0]]],
        "basis_states": [0, 1],
        "backend": "python",
    }
    valid_res = run_stabilizer_rank_f12(
        {
            **base_req,
            "rup_obstruction": {
                "n_vars": 2,
                "formula_clauses": [[1, 2], [1, -2], [-1, 2], [-1, -2]],
                "proof_clauses": [[1], []],
            },
        }
    )
    assert valid_res["status"] == "verified"
    assert valid_res["rup_obstruction_verified"] is True
    assert len(valid_res["rup_obstruction_result_sha256"]) == 64

    refused_res = run_stabilizer_rank_f12(
        {
            **base_req,
            "rup_obstruction": {
                "n_vars": 2,
                "formula_clauses": [[1, 2]],
                "proof_clauses": [[]],
            },
        }
    )
    assert refused_res["status"] == "refused"
    assert refused_res["rup_obstruction_verified"] is False


def test_validate_contract_payload_accepts_synthetic_derived_json_object_schema() -> None:
    """Synthetic `vl.derived-json-object.v1:<hash>` contract IDs validate typed fields without requiring a wire schema."""
    from vl.capability_protocol import (
        CapabilityContractError,
        validate_contract_payload,
    )

    contract = {
        "schema": "vl.derived-json-object.v1:" + "a" * 64,
        "media_type": "application/json",
        "required_fields": ["artifact_path"],
        "field_types": {"artifact_path": "str", "trace_count": "int"},
        "required_invariants": [],
    }
    validate_contract_payload(contract, {"artifact_path": "demo.json", "trace_count": 5})

    with pytest.raises(CapabilityContractError, match="missing typed contract field"):
        validate_contract_payload(contract, {"trace_count": 5})

    # Non-synthetic concrete wire schemas still enforce exact payload['schema'] matching fail-closed!
    wire_contract = {
        "schema": "nc.affine-reachability-problem.v1",
        "required_fields": ["width"],
        "field_types": {"width": "int"},
    }
    with pytest.raises(CapabilityContractError, match="payload schema"):
        validate_contract_payload(wire_contract, {"width": 4})
    validate_contract_payload(
        wire_contract, {"schema": "nc.affine-reachability-problem.v1", "width": 4}
    )
