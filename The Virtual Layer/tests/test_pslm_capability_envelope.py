import copy
import hashlib
import json
from pathlib import Path

from adapters.intelligence.pslm_agent_ir import execute_pslm_agent_program


REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "The Virtual Layer"
MANIFEST_PATH = REPO_ROOT / "capabilities" / "the-virtual-layer.procedural-semantic-logic-model.capability.json"
EXPECTED_TOP_LEVEL_KEYS = {
    "schema", "identity", "version", "source_repository", "source_revision",
    "intention", "input_contract", "output_contract", "invariants",
    "dependencies", "executable_artifacts", "verification_evidence",
    "resource_requirements", "compatibility", "provenance",
}


def canonical_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def contains_float(value):
    if isinstance(value, float):
        return True
    if isinstance(value, dict):
        return any(contains_float(key) or contains_float(item) for key, item in value.items())
    if isinstance(value, list):
        return any(contains_float(item) for item in value)
    return False


def test_pslm_capability_envelope_has_exact_15_key_wire_shape_and_valid_digest():
    envelope = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert set(envelope) == EXPECTED_TOP_LEVEL_KEYS
    assert len(envelope) == 15
    assert envelope["schema"] == "vl.capability-envelope.v1"
    assert not contains_float(envelope)
    unsigned = copy.deepcopy(envelope)
    unsigned["provenance"].pop("envelope_sha256")
    assert envelope["provenance"]["envelope_sha256"] == sha256(canonical_bytes(unsigned))


def test_pslm_capability_artifacts_are_pinned_to_exact_bytes_and_sizes():
    envelope = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert envelope["executable_artifacts"][0]["pythonpath"] == ["The Virtual Layer"]
    for artifact in envelope["executable_artifacts"]:
        path = REPO_ROOT / artifact["path"]
        payload = path.read_bytes()
        assert len(payload) == artifact["size_bytes"], artifact["path"]
        assert sha256(payload) == artifact["sha256"], artifact["path"]


def test_pslm_verification_evidence_is_recomputable_and_points_to_existing_suites():
    envelope = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    evidence = envelope["verification_evidence"]
    payload = {
        "workflow": evidence["workflow"],
        "workflow_run_id": evidence["workflow_run_id"],
        "source_revision": evidence["source_revision"],
        "result": evidence["result"],
        "passed_tests": evidence["passed_tests"],
        "test_suites": evidence["test_vectors"],
    }
    assert evidence["status"] == "VERIFIED"
    assert evidence["result"] == "success"
    assert evidence["checks_passed"] == evidence["passed_tests"] == 33
    assert evidence["evidence_digest"] == sha256(canonical_bytes(payload))
    for relative in evidence["test_vectors"]:
        assert (REPO_ROOT / relative).is_file()



def test_pslm_capability_entrypoint_executes_typed_program_and_emits_receipt():
    result = execute_pslm_agent_program({
        "schema": "vl.pslm-agent-program.v1",
        "ops": [{"op": "pslm.init", "max_local_bytes": 8192, "init_dim": 8}],
    })
    assert result["schema"] == "vl.pslm-agent-result.v1"
    assert result["status"] == "OK"
    assert result["op_count"] == 1
    assert result["pslm_receipt"]["schema"] == "vl.pslm-motion.v1"
