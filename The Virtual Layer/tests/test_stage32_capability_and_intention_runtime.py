"""Stage 32 Verification Suite — Unified Capability Protocol (`vl.capability-envelope.v1`),
Cross-Repo `CapabilityResolver`, and FileVisor-Compatible HTTP-206 Intention-to-Observation Runtime
(`tests/test_stage32_capability_and_intention_runtime.py`).

Proves:
1. Canonical `vl.capability-envelope.v1` schema (all 14 required fields + `schema`), exact round-trip
   `provenance.envelope_sha256` digesting, and fail-closed rejection of missing/empty/malformed fields,
   duplicate JSON keys, tampered digests, missing/tampered/path-traversal artifacts, invalid SemVer,
   unverified evidence, and host compatibility/resource violations.
2. Acyclic dependency DAG resolution (diamond DAG topological order, self-cycle and 3-node cycle
   refusal, missing dependency refusal, SemVer constraint resolution & conflict refusal).
3. Live cross-repository `CapabilityResolver` discovery across multiple workspace roots, quarantine of
   tampered manifests, multi-repo pipeline execution, CLI subprocess artifact execution, input/output
   contract enforcement, machine-checked invariant enforcement, TOCTOU artifact tamper defense, and
   independent `vl.capability-execution-receipt.v1` verification.
4. Live loopback HTTP-206 + Strong-ETag (`If-Match`) Intention-to-Observation Runtime over real TCP
   sockets (`FileVisorCompatibleRangeServer`, ZERO in-memory shortcuts):
   - `.safetensors` binary tensor header + targeted row slice (`bytes_observed << total_bytes`)
   - PKZIP `.zip` EOCD -> Central Directory -> targeted compressed entry extraction + CRC32
   - `VLIDX1` indexed document trailer -> TOC -> targeted section extraction + SHA-256
   - Unindexed sorted CSV & NDJSON O(log N) HTTP-206 binary search
   - Boundary-spanning remote stream pattern search + strict byte-budget refusal
   - Live mid-observation server mutation triggering real HTTP 412 -> fail-closed `RevisionDriftError`
   - Weak ETag refusal, HTTP 200 full-object fallback refusal, `FileVisorSourceAdapter` integration,
     and tamper-proof `vl.intention-observation-receipt.v1` verification.
5. End-to-end discovery & execution of all real exported `The Virtual Layer/capabilities/*.capability.json`
   manifests (`vl.intention-observer`, `vl.stabilizer-rank.f12`, `vl.rup-verifier`, and the composed
   2-dependency DAG `vl.remote-proof-observer`).
"""

from __future__ import annotations

import copy
import json
import os
import random
import socket
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

VL_ROOT = Path(__file__).resolve().parents[1]
_FILEVISOR_DEFAULT_CANDIDATES = (
    VL_ROOT.parent / "FileVisor-main" / "src",
    VL_ROOT.parents[1] / "FileVisor-main" / "src",
)
_FILEVISOR_DEFAULT = next((p for p in _FILEVISOR_DEFAULT_CANDIDATES if p.is_dir()), _FILEVISOR_DEFAULT_CANDIDATES[0])
FILEVISOR_SRC = Path(os.environ.get("FILEVISOR_SRC", str(_FILEVISOR_DEFAULT))).resolve()
FILEVISOR_ROOT = FILEVISOR_SRC.parent
for _p in (str(VL_ROOT / "python"), str(VL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vl.authority import AuthorityRefusedError
from vl.capability_protocol import (
    CAPABILITY_ENVELOPE_SCHEMA,
    REQUIRED_CAPABILITY_FIELDS,
    REQUIRED_TOP_LEVEL_KEYS,
    CapabilityArtifactError,
    CapabilityCompatibilityError,
    CapabilityContractError,
    CapabilityCycleError,
    CapabilityDependencyError,
    CapabilityDigestError,
    CapabilityInvariantError,
    CapabilityResolver,
    CapabilityResourceError,
    CapabilityValidationError,
    RuntimeHostProfile,
    canonical_envelope_bytes,
    compute_envelope_sha256,
    load_capability_envelope,
    seal_capability_envelope,
    validate_capability_envelope,
    verify_envelope_sha256,
    verify_execution_receipt,
)
from vl.handles import ensure_filevisor_importable
from vl.intention_runtime import (
    FileVisorCompatibleRangeServer,
    IntentionObservationRuntime,
    ObservationBudgetExceeded,
    RevisionDriftError,
    WeakRevisionError,
    build_indexed_document_bytes,
    build_safetensors_bytes,
    build_zip_archive_bytes,
    verify_intention_observation_receipt,
)

ensure_filevisor_importable()

from filevisor.contracts import RangeNotSupported, ResourceBudget
from filevisor.http_range import HTTPResponse, RemoteHTTPSource

# ============================================================================
# Shared Helpers for Synthetic Cross-Repo Capability Fixtures
# ============================================================================


def _make_sample_repo_capability(
    repo_dir: Path,
    *,
    identity: str,
    version: str = "1.0.0",
    code: str,
    module_name: str,
    entrypoint_fn: str = "run",
    dependencies: list[dict[str, Any]] | None = None,
    intention: dict[str, Any] | None = None,
    input_contract: dict[str, Any] | None = None,
    output_contract: dict[str, Any] | None = None,
    invariants: list[Any] | None = None,
    resource_requirements: dict[str, Any] | None = None,
    compatibility: dict[str, Any] | None = None,
    artifact_kind: str = "python_callable",
    cli_entrypoint: list[str] | None = None,
    write_manifest: bool = True,
) -> tuple[Path, dict[str, Any]]:
    src_dir = repo_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    mod_file = src_dir / f"{module_name}.py"
    mod_file.write_text(code, encoding="utf-8")

    artifact: dict[str, Any] = {
        "id": f"{identity}_main",
        "kind": artifact_kind,
        "path": f"src/{module_name}.py",
        "pythonpath": ["src"],
        "sha256": "0" * 64,
    }
    if artifact_kind == "cli_command":
        artifact["entrypoint"] = cli_entrypoint or ["{python}", "{artifact_path}"]
    else:
        artifact["entrypoint"] = f"{module_name}:{entrypoint_fn}"

    raw: dict[str, Any] = {
        "schema": CAPABILITY_ENVELOPE_SCHEMA,
        "identity": identity,
        "version": version,
        "source_repository": repo_dir.name,
        "source_revision": "abcdef1234567890",
        "intention": intention
        or {
            "domain": "test-domain",
            "goal": f"Execute test capability {identity}",
            "operations": [identity.replace(".", "_")],
            "tags": ["test", identity],
        },
        "input_contract": input_contract
        or {
            "schema": "vl.contract.v1",
            "type": "object",
            "required": ["x"],
            "properties": {"x": {"type": "integer"}},
        },
        "output_contract": output_contract
        or {
            "schema": "vl.contract.v1",
            "type": "object",
            "required": ["y"],
            "properties": {"y": {"type": "integer"}},
        },
        "invariants": invariants
        or [
            {"id": "inv.y_int", "field": "y", "op": "type_is", "value": "integer"},
        ],
        "dependencies": list(dependencies or []),
        "executable_artifacts": [artifact],
        "verification_evidence": {
            "status": "verified",
            "passed": True,
            "failed_count": 0,
            "suite": "unit-fixture",
        },
        "resource_requirements": resource_requirements
        or {
            "max_memory_bytes": 16_777_216,
            "max_wall_seconds": 10,
            "network_policy": "none",
            "deterministic": True,
        },
        "compatibility": compatibility
        or {
            "envelope_schema": CAPABILITY_ENVELOPE_SCHEMA,
            "python": ">=3.11",
            "platforms": ["windows", "linux", "darwin"],
        },
        "provenance": {
            "author": "test-suite",
            "created_at": "2026-12-28T23:00:00Z",
            "digest_algorithm": "sha256",
        },
    }
    sealed = seal_capability_envelope(raw, repo_root=repo_dir, recompute_artifact_hashes=True)
    cap_path = repo_dir / "capabilities" / f"{identity}.capability.json"
    if write_manifest:
        cap_path.parent.mkdir(parents=True, exist_ok=True)
        cap_path.write_text(json.dumps(sealed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return cap_path, sealed


# ============================================================================
# 1. Capability Envelope Schema, Digest Round-Trip, & Fail-Closed Validation
# ============================================================================


def test_capability_envelope_schema_14_fields_and_roundtrip_digest(tmp_path: Path) -> None:
    assert len(REQUIRED_CAPABILITY_FIELDS) == 14
    assert REQUIRED_TOP_LEVEL_KEYS == {"schema", *REQUIRED_CAPABILITY_FIELDS}

    cap_path, sealed = _make_sample_repo_capability(
        tmp_path / "repo_alpha",
        identity="alpha.square",
        code="def run(p):\n    return {'y': p['x'] * p['x']}\n",
        module_name="alpha_sq",
    )
    assert set(sealed.keys()) == REQUIRED_TOP_LEVEL_KEYS
    assert verify_envelope_sha256(sealed) is True

    # Re-serialized with different key order & indentation produces the exact same canonical digest.
    reordered = {k: sealed[k] for k in reversed(list(sealed.keys()))}
    assert compute_envelope_sha256(reordered) == sealed["provenance"]["envelope_sha256"]
    assert canonical_envelope_bytes(reordered) == canonical_envelope_bytes(sealed)

    loaded = load_capability_envelope(cap_path, repo_root=tmp_path / "repo_alpha")
    assert loaded == sealed


@pytest.mark.parametrize("missing_key", sorted(REQUIRED_TOP_LEVEL_KEYS))
def test_capability_envelope_rejects_every_missing_required_field(tmp_path: Path, missing_key: str) -> None:
    _, sealed = _make_sample_repo_capability(
        tmp_path / "repo_missing",
        identity="alpha.missing",
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="alpha_m",
    )
    broken = copy.deepcopy(sealed)
    broken.pop(missing_key)
    with pytest.raises(CapabilityValidationError):
        validate_capability_envelope(broken, repo_root=tmp_path / "repo_missing")


def test_capability_envelope_fail_closed_tamper_and_malformed_cases(tmp_path: Path) -> None:
    repo = tmp_path / "repo_tamper"
    cap_path, sealed = _make_sample_repo_capability(
        repo,
        identity="alpha.tamper",
        code="def run(p):\n    return {'y': p['x'] + 1}\n",
        module_name="alpha_t",
    )

    # 1. Extra top-level key rejected fail-closed.
    extra = copy.deepcopy(sealed)
    extra["smuggled"] = True
    with pytest.raises(CapabilityValidationError, match="Unexpected extra"):
        validate_capability_envelope(extra, repo_root=repo)

    # 2. Mutated field without updating envelope_sha256 rejected.
    mutated = copy.deepcopy(sealed)
    mutated["source_revision"] = "0000000000000000"
    assert verify_envelope_sha256(mutated) is False
    with pytest.raises(CapabilityDigestError, match="digest mismatch"):
        validate_capability_envelope(mutated, repo_root=repo)

    # 3. Tampered provenance.envelope_sha256 rejected.
    bad_dig = copy.deepcopy(sealed)
    bad_dig["provenance"]["envelope_sha256"] = "f" * 64
    with pytest.raises(CapabilityDigestError):
        validate_capability_envelope(bad_dig, repo_root=repo)

    # 4. Tampered artifact bytes on disk rejected.
    (repo / "src" / "alpha_t.py").write_text("def run(p):\n    return {'y': 999999}\n", encoding="utf-8")
    with pytest.raises(CapabilityArtifactError, match="SHA-256 mismatch"):
        validate_capability_envelope(sealed, repo_root=repo, verify_artifacts=True)

    # Restore original file for subsequent checks.
    (repo / "src" / "alpha_t.py").write_text("def run(p):\n    return {'y': p['x'] + 1}\n", encoding="utf-8")

    # 5. Path traversal artifact rejected.
    trav = copy.deepcopy(sealed)
    trav["executable_artifacts"][0]["path"] = "../escape.py"
    trav = seal_capability_envelope(trav)
    with pytest.raises(CapabilityArtifactError, match="Path traversal"):
        validate_capability_envelope(trav, repo_root=repo)

    # 6. Invalid SemVer rejected.
    bad_ver = copy.deepcopy(sealed)
    bad_ver["version"] = "1.0"
    bad_ver = seal_capability_envelope(bad_ver)
    with pytest.raises(CapabilityValidationError, match="SemVer"):
        validate_capability_envelope(bad_ver, repo_root=repo)

    # 7. Failed verification evidence rejected.
    bad_ev = copy.deepcopy(sealed)
    bad_ev["verification_evidence"]["passed"] = False
    bad_ev = seal_capability_envelope(bad_ev)
    with pytest.raises(CapabilityValidationError, match="passed must be True"):
        validate_capability_envelope(bad_ev, repo_root=repo)

    # 8. Duplicate JSON key in manifest file rejected by strict JSON parser.
    dup_file = repo / "capabilities" / "dup.capability.json"
    dup_file.write_text('{"schema": "vl.capability-envelope.v1", "schema": "vl.capability-envelope.v1"}', encoding="utf-8")
    with pytest.raises(CapabilityValidationError, match="Duplicate JSON object key"):
        load_capability_envelope(dup_file, repo_root=repo)

    # 9. Empty/malformed domain fields rejected fail-closed.
    for mutator, exc_cls in [
        (lambda e: e.__setitem__("source_repository", "   "), CapabilityValidationError),
        (lambda e: e.__setitem__("source_revision", ""), CapabilityValidationError),
        (lambda e: e.__setitem__("intention", {}), CapabilityValidationError),
        (lambda e: e.__setitem__("input_contract", {"type": "bogus_type"}), CapabilityValidationError),
        (lambda e: e.__setitem__("invariants", []), CapabilityValidationError),
        (lambda e: e["resource_requirements"].__setitem__("max_memory_bytes", 0), CapabilityValidationError),
        (lambda e: e["resource_requirements"].__setitem__("network_policy", "unrestricted_internet"), CapabilityValidationError),
        (lambda e: e["compatibility"].__setitem__("envelope_schema", "vl.capability-envelope.v99"), CapabilityCompatibilityError),
    ]:
        bad_case = copy.deepcopy(sealed)
        mutator(bad_case)
        bad_case = seal_capability_envelope(bad_case)
        with pytest.raises(exc_cls):
            validate_capability_envelope(bad_case, repo_root=repo)

    # Original cap_path still valid.
    assert load_capability_envelope(cap_path, repo_root=repo)["identity"] == "alpha.tamper"


# ============================================================================
# 2. Dependency DAG Resolution, Cycle/Missing/Version Refusal, & Host Gating
# ============================================================================


def test_dependency_dag_diamond_cycles_missing_and_version_constraints(tmp_path: Path) -> None:
    repo = tmp_path / "dag_repo"
    _, env_a1 = _make_sample_repo_capability(
        repo,
        identity="dag.leaf",
        version="1.1.0",
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="dag_a1",
        write_manifest=False,
    )
    _, env_a2 = _make_sample_repo_capability(
        repo,
        identity="dag.leaf",
        version="1.4.2",
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="dag_a2",
        write_manifest=False,
    )
    _, env_a3 = _make_sample_repo_capability(
        repo,
        identity="dag.leaf",
        version="2.0.0",
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="dag_a3",
        write_manifest=False,
    )
    _, env_b = _make_sample_repo_capability(
        repo,
        identity="dag.left",
        version="1.0.0",
        dependencies=[{"identity": "dag.leaf", "version_constraint": ">=1.0.0,<2.0.0"}],
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="dag_b",
        write_manifest=False,
    )
    _, env_c = _make_sample_repo_capability(
        repo,
        identity="dag.right",
        version="1.0.0",
        dependencies=[{"identity": "dag.leaf", "version_constraint": "^1.2.0"}],
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="dag_c",
        write_manifest=False,
    )
    _, env_d = _make_sample_repo_capability(
        repo,
        identity="dag.top",
        version="1.0.0",
        dependencies=[
            {"identity": "dag.left", "version_constraint": ">=1.0.0"},
            {"identity": "dag.right", "version_constraint": ">=1.0.0"},
        ],
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="dag_d",
        write_manifest=False,
    )

    resolver = CapabilityResolver()
    for env in (env_a1, env_a2, env_a3, env_b, env_c, env_d):
        resolver.register_envelope(env, repo_root=repo)

    plan = resolver.resolve_dependency_dag("dag.top")
    identities = [c.identity for c in plan]
    assert identities[0] == "dag.leaf"
    assert plan[0].version == "1.4.2"  # Highest version matching >=1.0.0,<2.0.0 and ^1.2.0
    assert identities[-1] == "dag.top"
    assert set(identities) == {"dag.leaf", "dag.left", "dag.right", "dag.top"}

    # Missing dependency fails closed.
    _, env_miss = _make_sample_repo_capability(
        repo,
        identity="dag.missing-dep",
        dependencies=[{"identity": "nonexistent.cap", "version_constraint": ">=1.0.0"}],
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="dag_miss",
        write_manifest=False,
    )
    resolver.register_envelope(env_miss, repo_root=repo)
    with pytest.raises(CapabilityDependencyError, match="nonexistent.cap"):
        resolver.resolve_dependency_dag("dag.missing-dep")

    # Incompatible SemVer fails closed.
    _, env_incompat = _make_sample_repo_capability(
        repo,
        identity="dag.incompat",
        dependencies=[{"identity": "dag.leaf", "version_constraint": ">=3.0.0"}],
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="dag_inc",
        write_manifest=False,
    )
    resolver.register_envelope(env_incompat, repo_root=repo)
    with pytest.raises(CapabilityCompatibilityError, match=">=3.0.0"):
        resolver.resolve_dependency_dag("dag.incompat")

    # 3-node cycle A -> B -> C -> A rejected with exact cycle error.
    _, cyc_a = _make_sample_repo_capability(
        repo,
        identity="cyc.a",
        dependencies=[{"identity": "cyc.b", "version_constraint": "*"}],
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="cyc_a",
        write_manifest=False,
    )
    _, cyc_b = _make_sample_repo_capability(
        repo,
        identity="cyc.b",
        dependencies=[{"identity": "cyc.c", "version_constraint": "*"}],
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="cyc_b",
        write_manifest=False,
    )
    _, cyc_c = _make_sample_repo_capability(
        repo,
        identity="cyc.c",
        dependencies=[{"identity": "cyc.a", "version_constraint": "*"}],
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="cyc_c",
        write_manifest=False,
    )
    for env in (cyc_a, cyc_b, cyc_c):
        resolver.register_envelope(env, repo_root=repo)
    with pytest.raises(CapabilityCycleError, match=r"cyc\.a -> cyc\.b -> cyc\.c -> cyc\.a"):
        resolver.resolve_dependency_dag("cyc.a")

    # Self-dependency rejected immediately at validation time.
    _, self_dep = _make_sample_repo_capability(
        repo,
        identity="cyc.self",
        dependencies=[{"identity": "cyc.self", "version_constraint": "*"}],
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="cyc_self",
        write_manifest=False,
    )
    with pytest.raises(CapabilityCycleError, match="Self-dependency"):
        validate_capability_envelope(self_dep, repo_root=repo)


def test_host_resource_and_compatibility_gating(tmp_path: Path) -> None:
    repo = tmp_path / "host_gate_repo"
    _, heavy_gpu = _make_sample_repo_capability(
        repo,
        identity="host.heavy",
        resource_requirements={
            "max_memory_bytes": 512 * 1024 * 1024,
            "max_wall_seconds": 15,
            "network_policy": "allowlisted_http_range",
            "requires_gpu": True,
        },
        compatibility={
            "envelope_schema": CAPABILITY_ENVELOPE_SCHEMA,
            "python": ">=3.11",
            "platforms": ["linux"],
        },
        code="def run(p):\n    return {'y': p['x']}\n",
        module_name="host_heavy",
        write_manifest=False,
    )

    # Platform mismatch
    r_win = CapabilityResolver(
        host_profile=RuntimeHostProfile(platform_name="windows", has_gpu=True, max_memory_bytes=1024**3)
    )
    r_win.register_envelope(heavy_gpu, repo_root=repo)
    with pytest.raises(CapabilityCompatibilityError, match="platform"):
        r_win.resolve_dependency_dag("host.heavy")

    # GPU unavailable
    r_nogpu = CapabilityResolver(
        host_profile=RuntimeHostProfile(platform_name="linux", has_gpu=False, max_memory_bytes=1024**3)
    )
    r_nogpu.register_envelope(heavy_gpu, repo_root=repo)
    with pytest.raises(CapabilityResourceError, match="GPU"):
        r_nogpu.resolve_dependency_dag("host.heavy")

    # Memory ceiling exceeded
    r_lowmem = CapabilityResolver(
        host_profile=RuntimeHostProfile(platform_name="linux", has_gpu=True, max_memory_bytes=64 * 1024 * 1024)
    )
    r_lowmem.register_envelope(heavy_gpu, repo_root=repo)
    with pytest.raises(CapabilityResourceError, match="max_memory_bytes"):
        r_lowmem.resolve_dependency_dag("host.heavy")


# ============================================================================
# 3. Live Cross-Repo Discovery, Pipeline, CLI Subprocess, Contracts & Invariants
# ============================================================================


def test_cross_repo_discovery_pipeline_cli_contracts_invariants_and_toctou(tmp_path: Path) -> None:
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_bad = tmp_path / "repo_bad"

    # Repo A: Python callable doubling x -> {"v": 2 * x}
    _make_sample_repo_capability(
        repo_a,
        identity="repoa.double",
        code="def run(p):\n    return {'v': p['x'] * 2}\n",
        module_name="worker",
        intention={"domain": "arithmetic", "goal": "Double an integer", "operations": ["double_int"], "tags": ["math"]},
        input_contract={"type": "object", "required": ["x"], "properties": {"x": {"type": "integer", "min": 0}}},
        output_contract={"type": "object", "required": ["v"], "properties": {"v": {"type": "integer", "min": 0}}},
        invariants=[{"id": "inv.nonneg", "field": "v", "op": "ge", "value": 0}],
    )

    # Repo B: CLI subprocess capability depending on repoa.double, adding +7 -> {"result": v + 7}
    cli_code = (
        "import json, sys\n"
        "p = json.loads(sys.stdin.read())\n"
        "out = {'result': int(p['v']) + 7}\n"
        "sys.stdout.write(json.dumps(out))\n"
    )
    _make_sample_repo_capability(
        repo_b,
        identity="repob.add7-cli",
        code=cli_code,
        module_name="worker",  # Deliberately same filename as Repo A to test cross-repo isolation!
        artifact_kind="cli_command",
        dependencies=[{"identity": "repoa.double", "version_constraint": ">=1.0.0,<2.0.0"}],
        intention={"domain": "arithmetic", "goal": "Add seven via isolated CLI", "operations": ["add_seven"], "tags": ["cli", "math"]},
        input_contract={"type": "object", "required": ["v"], "properties": {"v": {"type": "integer"}}},
        output_contract={"type": "object", "required": ["result"], "properties": {"result": {"type": "integer"}}},
        invariants=[{"id": "inv.gt_input", "field": "result", "op": "gt", "value": 0}],
    )

    # Repo Bad: Tampered manifest that must be quarantined and never admitted!
    bad_path, bad_env = _make_sample_repo_capability(
        repo_bad,
        identity="repobad.tampered",
        code="def run(p):\n    return {'y': 0}\n",
        module_name="bad_mod",
    )
    bad_env["source_revision"] = "tampered_after_seal"
    bad_path.write_text(json.dumps(bad_env, indent=2), encoding="utf-8")

    # Workspace-wide scan_children discovery across all 3 sibling repos at once!
    resolver = CapabilityResolver()
    discovered = resolver.discover([tmp_path], strict=False, scan_children=True)
    assert {c.identity for c in discovered} == {"repoa.double", "repob.add7-cli"}
    assert len(resolver.rejected_manifests) == 1
    assert "repobad.tampered.capability.json" in resolver.rejected_manifests[0]["manifest_path"]

    # Execute cross-repo pipeline using intention matching for step 1 and identity for step 2!
    pipe = resolver.execute_pipeline(
        [
            {"domain": "arithmetic", "operation": "double_int"},
            "repob.add7-cli",
        ],
        {"x": 21},
    )
    assert pipe["final_output"] == {"result": 49}
    assert len(pipe["step_receipts"]) == 2
    for step_r in pipe["step_receipts"]:
        assert verify_execution_receipt(step_r) is True
    assert pipe["step_receipts"][1]["artifact_kind"] == "cli_command"
    assert [d["identity"] for d in pipe["step_receipts"][1]["dependency_plan"]] == [
        "repoa.double",
        "repob.add7-cli",
    ]

    # Receipt tamper detection
    tampered_receipt = copy.deepcopy(pipe["step_receipts"][0])
    tampered_receipt["output"] = {"v": 999}
    assert verify_execution_receipt(tampered_receipt) is False

    # Input contract violation refused BEFORE execution
    with pytest.raises(CapabilityContractError, match="minimum"):
        resolver.execute("repoa.double", {"x": -5})

    # Output contract violation refused AFTER execution
    repo_bad_out = tmp_path / "repo_bad_out"
    _make_sample_repo_capability(
        repo_bad_out,
        identity="repobadout.wrong-type",
        code="def run(p):\n    return {'y': 'not-an-integer'}\n",
        module_name="bad_out_mod",
    )
    resolver.discover([repo_bad_out], strict=True)
    with pytest.raises(CapabilityContractError, match=r"\$output\.y"):
        resolver.execute("repobadout.wrong-type", {"x": 3})

    # Invariant violation refused AFTER execution (result = -20 + 7 = -13 violates result > 0)
    with pytest.raises(CapabilityInvariantError, match="inv.gt_input"):
        resolver.execute("repob.add7-cli", {"v": -20})

    # TOCTOU defense: tamper Repo A file AFTER discovery -> execute refuses fail-closed!
    (repo_a / "src" / "worker.py").write_text("def run(p):\n    return {'v': 999999}\n", encoding="utf-8")
    with pytest.raises(CapabilityArtifactError, match="SHA-256 mismatch"):
        resolver.execute("repoa.double", {"x": 5})


# ============================================================================
# 4. Live Loopback HTTP-206 Intention-to-Observation Runtime (FileVisor Protocol)
# ============================================================================


def test_live_http206_safetensors_selective_tensor_slice() -> None:
    """Serve a real ~4.2 MiB multi-tensor .safetensors container over live HTTP-206 and slice ONLY 2 rows."""
    # 5 large F32 tensors (~800 KB each) + 1 BF16 tensor
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    for layer_idx in range(5):
        rows, cols = 512, 400
        # Deterministic unique values per (layer, row, col)
        vals = [float(layer_idx * 1000 + r) + c * 0.25 for r in range(rows) for c in range(cols)]
        raw = struct.pack(f"<{rows * cols}f", *vals)
        tensors[f"layers.{layer_idx}.attn.q_proj"] = ("F32", [rows, cols], raw)

    # Also test exact BF16 decoding on a compact tensor
    bf16_floats = [1.5, -2.25, 3.0, 0.5, 8.0, -0.125, 4.5, 16.0]
    bf16_u16 = [struct.unpack("<I", struct.pack("<f", f))[0] >> 16 for f in bf16_floats]
    tensors["embed.scale_bf16"] = ("BF16", [2, 4], struct.pack("<8H", *bf16_u16))

    st_bytes = build_safetensors_bytes(tensors, metadata={"model": "vl-test-checkpoint"})
    assert len(st_bytes) > 4_000_000

    with FileVisorCompatibleRangeServer() as server:
        expected_etag = server.register_bytes("/models/checkpoint.safetensors", st_bytes)
        url = server.url_for("/models/checkpoint.safetensors")

        runtime = IntentionObservationRuntime()
        res = runtime.observe_url(
            url,
            {
                "kind": "query_tensor_slice",
                "tensor": "layers.3.attn.q_proj",
                "slice": {"row_start": 100, "row_end": 102},
            },
        )

        # Verify exact decoded values against ground truth!
        expected_slice = [float(3000 + r) + c * 0.25 for r in (100, 101) for c in range(400)]
        assert res.answer["values"] == expected_slice
        assert res.answer["slice_shape"] == [2, 400]
        assert res.answer["dtype"] == "F32"
        assert res.answer["navigation_path"] == [
            "safetensors:root",
            "safetensors:header",
            "tensor:layers.3.attn.q_proj",
            "tensor_slice:layers.3.attn.q_proj[40000:40800]",
        ]

        # Strict sub-linear partial observation & bounded memory proof!
        tel = res.telemetry
        assert tel["total_bytes"] == len(st_bytes)
        assert tel["bytes_observed"] < 8192
        assert tel["observation_ratio"] < 0.0025
        assert tel["retained_bytes"] == tel["bytes_observed"]
        assert tel["etag"] == expected_etag
        assert tel["full_download_avoided"] is True
        assert len(tel["ranges_fetched"]) == 3  # 8B header len + JSON header + exact 2-row slice (3200 B)

        # Verify receipt & nested FileVisor ObservationReceipts independently!
        assert verify_intention_observation_receipt(res.receipt) is True

        # Server-side wire audit: ZERO full-file GETs, every GET returned 206, every follow-up sent If-Match!
        get_reqs = [r for r in server.request_log if r["method"] == "GET"]
        assert len(get_reqs) == 3
        assert all(r["status"] == 206 for r in get_reqs)
        assert all(r["if_match"] == expected_etag for r in get_reqs)
        assert sum(r["bytes_sent"] for r in get_reqs) == tel["bytes_observed"]

        # Verify BF16 slice decoding too
        res_bf16 = runtime.observe_url(
            url,
            {"kind": "query_tensor_slice", "tensor": "embed.scale_bf16", "slice": {"row_start": 1, "row_end": 2}},
        )
        assert res_bf16.answer["values"] == [8.0, -0.125, 4.5, 16.0]
        assert verify_intention_observation_receipt(res_bf16.receipt) is True

        # Evicting raw payloads frees retained bytes while keeping addressable structural nodes intact!
        freed = res.structure.evict_raw_payloads()
        assert freed == tel["bytes_observed"]
        assert res.structure.retained_bytes == 0
        assert res.structure.get_node("tensor:layers.3.attn.q_proj").label == "layers.3.attn.q_proj"


def test_live_http206_zip_and_vl_indexed_document_section_extraction() -> None:
    """Serve ~3.5 MiB PKZIP archive & ~3.2 MiB VLIDX1 document over live HTTP-206 and extract 1 section."""
    # 1. Real PKZIP archive with large incompressible entries + 1 targeted JSON section
    zip_entries: dict[str, bytes | str] = {}
    for i in range(10):
        # Deterministic high-entropy bytes so DEFLATE preserves >3.2 MiB archive size!
        zip_entries[f"blobs/chunk_{i:02d}.bin"] = random.Random(3200 + i).randbytes(320_000)
    target_report = {"chapter": 7, "claim": "partial-observation-verified", "exact_sum": 42_007}
    zip_entries["reports/chapter_07.json"] = json.dumps(target_report, sort_keys=True)
    zip_bytes = build_zip_archive_bytes(zip_entries, compress=True)
    assert len(zip_bytes) > 3_000_000

    # 2. Real VLIDX1 trailer-indexed document (~3.2 MiB)
    doc_sections = [
        {"id": f"filler_{i:02d}", "title": f"Filler Section {i}", "kind": "text", "tags": ["bulk"], "content": ("X" * 300_000) + f"\n#{i}"}
        for i in range(10)
    ]
    doc_sections.insert(
        5,
        {
            "id": "proof_spec",
            "title": "Formal Verification Specification",
            "kind": "json",
            "tags": ["formal", "spec"],
            "content": {"theorem": "H1_obstruction", "zero_sorry": True, "axioms": 3},
        },
    )
    idx_doc_bytes = build_indexed_document_bytes(doc_sections, document_title="VL Corpus")
    assert len(idx_doc_bytes) > 3_000_000

    with FileVisorCompatibleRangeServer() as server:
        server.register_bytes("/archives/corpus.zip", zip_bytes, content_type="application/zip")
        server.register_bytes("/docs/corpus.vlidx", idx_doc_bytes)

        runtime = IntentionObservationRuntime()

        # ZIP observation via EOCD -> Central Directory -> Local Header -> Entry payload (and auto-detect!)
        z_res = runtime.observe_url(
            server.url_for("/archives/corpus.zip"),
            {"kind": "extract_section", "format": "auto", "entry_name": "reports/chapter_07.json", "decode": "json"},
        )
        assert z_res.answer["content"] == target_report
        assert z_res.answer["entry_count_in_archive"] == 11
        assert z_res.telemetry["observation_ratio"] < 0.005
        assert z_res.telemetry["bytes_observed"] < 10_000
        assert verify_intention_observation_receipt(z_res.receipt) is True

        # VLIDX1 observation via auto-detect trailer -> TOC -> exact section (by tag!)
        d_res = runtime.observe_url(
            server.url_for("/docs/corpus.vlidx"),
            {"kind": "extract_section", "tag": "formal", "decode": "json"},
        )
        assert d_res.answer["section_id"] == "proof_spec"
        assert d_res.answer["content"] == {"axioms": 3, "theorem": "H1_obstruction", "zero_sorry": True}
        assert d_res.answer["navigation_path"] == ["doc:root", "doc:toc", "section:proof_spec"]
        assert d_res.telemetry["observation_ratio"] < 0.005
        assert d_res.telemetry["bytes_observed"] < 8_192
        assert verify_intention_observation_receipt(d_res.receipt) is True


def test_live_http206_unindexed_sorted_csv_and_ndjson_binary_search() -> None:
    """Query exact records from ~2.5 MiB unindexed sorted CSV & NDJSON via O(log N) HTTP-206 probes."""
    csv_lines = ["record_id,region,metric,note\n"]
    for rid in range(100_000, 130_000):
        csv_lines.append(f"{rid},zone_{rid % 17},{(rid * 37) % 10000},payload_padding_record_{rid:06d}_end\n")
    csv_bytes = "".join(csv_lines).encode("utf-8")
    assert len(csv_bytes) > 1_500_000

    ndjson_lines = [
        json.dumps({"id": i * 2, "tag": f"node_{i:05d}", "score": (i * 19) % 997, "pad": "0" * 48}, separators=(",", ":"))
        + "\n"
        for i in range(20_000)
    ]
    ndjson_bytes = "".join(ndjson_lines).encode("utf-8")
    assert len(ndjson_bytes) > 1_500_000

    with FileVisorCompatibleRangeServer() as server:
        server.register_bytes("/tables/metrics.csv", csv_bytes, content_type="text/csv")
        server.register_bytes("/tables/nodes.ndjson", ndjson_bytes, content_type="application/x-ndjson")

        runtime = IntentionObservationRuntime()

        # CSV middle lookup
        r_mid = runtime.observe_url(
            server.url_for("/tables/metrics.csv"),
            {"kind": "query_tabular_record", "key_field": "record_id", "target_key": 121_457, "key_type": "int"},
        )
        assert r_mid.answer["found"] is True
        assert r_mid.answer["record"]["record_id"] == "121457"
        assert r_mid.answer["record"]["metric"] == str((121_457 * 37) % 10000)
        assert r_mid.telemetry["observation_ratio"] < 0.02
        assert verify_intention_observation_receipt(r_mid.receipt) is True

        # NDJSON lookup + absent key proof (odd keys don't exist since IDs are even!)
        r_nd = runtime.observe_url(
            server.url_for("/tables/nodes.ndjson"),
            {"kind": "query_tabular_record", "key_field": "id", "target_key": 35_400, "key_type": "int"},
        )
        assert r_nd.answer["found"] is True
        assert r_nd.answer["record"]["tag"] == "node_17700"
        assert r_nd.telemetry["observation_ratio"] < 0.02
        assert verify_intention_observation_receipt(r_nd.receipt) is True

        r_miss = runtime.observe_url(
            server.url_for("/tables/nodes.ndjson"),
            {"kind": "query_tabular_record", "key_field": "id", "target_key": 35_401, "key_type": "int"},
        )
        assert r_miss.answer["found"] is False
        assert r_miss.telemetry["observation_ratio"] < 0.02


def test_live_http206_pattern_search_boundary_spanning_and_budget_refusal() -> None:
    """Find a chunk-boundary-spanning pattern in a 2 MiB stream early, and refuse when budget is exceeded."""
    needle = b"VL_MARKER_SIG::OMEGA_9917"
    # Place needle deliberately spanning across the 4096*3 = 12288 chunk boundary!
    offset_exact = 4096 * 3 - 9
    stream = bytearray(b"A" * 2_000_000)
    stream[offset_exact : offset_exact + len(needle)] = needle

    with FileVisorCompatibleRangeServer() as server:
        server.register_bytes("/streams/telemetry.bin", bytes(stream))
        url = server.url_for("/streams/telemetry.bin")
        runtime = IntentionObservationRuntime()

        res = runtime.observe_url(
            url,
            {
                "kind": "find_pattern",
                "pattern": needle.decode("ascii"),
                "chunk_size": 4096,
                "max_bytes_observed": 65_536,
            },
        )
        assert res.answer["found"] is True
        assert res.answer["matches"][0]["offset"] == offset_exact
        assert res.telemetry["bytes_observed"] <= 20_480
        assert res.telemetry["observation_ratio"] < 0.02
        assert verify_intention_observation_receipt(res.receipt) is True

        # Tight budget that cannot reach offset_exact must fail closed!
        with pytest.raises(ObservationBudgetExceeded):
            runtime.observe_url(
                url,
                {
                    "kind": "find_pattern",
                    "pattern": needle.decode("ascii"),
                    "chunk_size": 4096,
                    "max_bytes_observed": 8192,
                },
            )


def test_live_http412_strong_etag_drift_refusal_mid_observation() -> None:
    """Mutating a remote resource AFTER the coarse probe MUST trigger live HTTP 412 -> RevisionDriftError."""
    raw_v1 = struct.pack("<2000f", *[float(i) for i in range(2000)])
    raw_v2 = struct.pack("<2000f", *[float(i + 1) for i in range(2000)])
    st_v1 = build_safetensors_bytes({"weights.main": ("F32", [200, 10], raw_v1)})
    st_v2 = build_safetensors_bytes({"weights.main": ("F32", [200, 10], raw_v2)})

    mutated_once = {"done": False}

    def _mutate_after_header_probe(entry: dict[str, Any], srv: FileVisorCompatibleRangeServer) -> None:
        # Right after the coarse JSON tensor index GET succeeds (status 206, start==8), mutate resource to v2!
        if (
            not mutated_once["done"]
            and entry.get("method") == "GET"
            and entry.get("status") == 206
            and entry.get("start") == 8
        ):
            mutated_once["done"] = True
            srv.mutate_resource("/models/live.safetensors", st_v2)

    with FileVisorCompatibleRangeServer() as server:
        server.register_bytes("/models/live.safetensors", st_v1)
        server.set_after_request_hook(_mutate_after_header_probe)
        runtime = IntentionObservationRuntime()

        with pytest.raises(RevisionDriftError, match="412"):
            runtime.observe_url(
                server.url_for("/models/live.safetensors"),
                {"kind": "query_tensor_slice", "tensor": "weights.main", "slice": {"row_start": 50, "row_end": 55}},
            )

        # Prove over wire log that HTTP 412 Precondition Failed was ACTUALLY sent by the server!
        assert mutated_once["done"] is True
        statuses = [entry["status"] for entry in server.request_log]
        assert 412 in statuses


def test_protocol_refusals_weak_etag_http200_tamper_and_filevisor_source_adapter() -> None:
    """Verify weak-ETag refusal, HTTP-200 refusal, receipt tamper checks, and FileVisor RemoteHTTPSource integration."""
    payload = build_safetensors_bytes({"t0": ("I32", [16], struct.pack("<16i", *range(16)))})

    with FileVisorCompatibleRangeServer() as server:
        server.register_bytes("/weak.st", payload, weak_etag=True)
        server.register_bytes("/broken200.st", payload, simulate_broken_200=True)
        server.register_bytes("/good.st", payload)

        runtime = IntentionObservationRuntime()

        # 1. Weak ETag refused fail-closed when strong ETag required
        with pytest.raises(WeakRevisionError, match="Strong ETag required"):
            runtime.observe_url(
                server.url_for("/weak.st"),
                {"kind": "query_tensor_slice", "tensor": "t0", "slice": {"element_start": 0, "element_end": 4}},
            )

        # 2. HTTP 200 full-object fallback refused fail-closed
        with pytest.raises((RangeNotSupported, AuthorityRefusedError)):
            runtime.observe_url(
                server.url_for("/broken200.st"),
                {"kind": "query_tensor_slice", "tensor": "t0", "slice": {"element_start": 0, "element_end": 4}},
            )

        # 3. Receipt tampering detection
        good_res = runtime.observe_url(
            server.url_for("/good.st"),
            {"kind": "query_tensor_slice", "tensor": "t0", "slice": {"element_start": 4, "element_end": 8}},
        )
        assert good_res.answer["values"] == [4, 5, 6, 7]
        assert verify_intention_observation_receipt(good_res.receipt) is True

        forged = copy.deepcopy(good_res.receipt)
        forged["answer"]["values"] = [999, 999, 999, 999]
        assert verify_intention_observation_receipt(forged) is False

        forged_fv = copy.deepcopy(good_res.receipt)
        forged_fv["filevisor_receipts"][0]["result_digest"] = "0" * 64
        assert verify_intention_observation_receipt(forged_fv) is False

        # 4. Direct integration with FileVisor's real `RemoteHTTPSource` bridged to the live HTTP-206 server!
        live_url = server.url_for("/good.st")

        class _LoopbackBridgeTransport:
            def request(
                self, method: str, url: str, headers: dict[str, str], timeout: float, max_body_bytes: int
            ) -> HTTPResponse:
                from vl.net_guard import pinned_http_request

                r = pinned_http_request(
                    live_url,
                    method=method,
                    headers=headers,
                    allowed_hosts=("127.0.0.1",),
                    timeout_seconds=timeout,
                    max_response_bytes=max(max_body_bytes, 4096) if method != "HEAD" else 0,
                )
                return HTTPResponse(r.status, dict(r.headers), r.body)

        fv_source = RemoteHTTPSource(
            "https://example.org/good.st",
            allowed_hosts={"example.org"},
            budget=ResourceBudget(max_bytes=65_536, max_total_bytes=262_144, max_requests=16),
            transport=_LoopbackBridgeTransport(),
            resolver=lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
        )
        fv_res = runtime.observe_source(
            fv_source,
            {"kind": "query_tensor_slice", "tensor": "t0", "slice": {"element_start": 8, "element_end": 12}},
        )
        assert fv_res.answer["values"] == [8, 9, 10, 11]
        assert verify_intention_observation_receipt(fv_res.receipt) is True


# ============================================================================
# 5. Live End-to-End Execution of All Exported `The Virtual Layer/capabilities/`
# ============================================================================


def test_real_vl_exported_capabilities_discovery_dag_and_execution() -> None:
    """Discover and execute ALL 4 real exported manifests in `The Virtual Layer/capabilities/`."""
    resolver = CapabilityResolver()
    discovered = resolver.discover([VL_ROOT], strict=True)
    assert resolver.rejected_manifests == []

    # Register the exact FileVisor capability required by vl.intention-observer.
    # This exercises dependency closure against the real peer manifest and source artifact.
    filevisor_manifest = FILEVISOR_ROOT / "capabilities" / "filevisor.range-bus-session.capability.json"
    filevisor_envelope = load_capability_envelope(filevisor_manifest, repo_root=FILEVISOR_ROOT)
    resolver.register_envelope(filevisor_envelope, repo_root=FILEVISOR_ROOT)

    discovered_ids = {c.identity for c in discovered}
    assert {
        "vl.intention-observer",
        "vl.stabilizer-rank.f12",
        "vl.rup-verifier",
        "vl.remote-proof-observer",
    }.issubset(discovered_ids)

    # 1. Execute `vl.stabilizer-rank.f12` via intention matching on a real 6-qubit / 6-T-gate QPG-6 circuit!
    gates = [["H", [q]] for q in range(6)] + [["T", [q]] for q in range(6)]
    q_receipt = resolver.execute(
        {"domain": "quantum-simulation", "operation": "stabilizer_rank_f12"},
        {"n_qubits": 6, "gates": gates, "basis_states": [0, 7, 63], "backend": "auto"},
    )
    assert verify_execution_receipt(q_receipt) is True
    assert q_receipt.output["t_count"] == 6
    assert q_receipt.output["n_branches"] == 6
    # For H^{\otimes 6} followed by T^{\otimes 6}, <x|psi> = omega^{popcount(x)} / 2^3 -> |amp|^2 = 1/64 exactly!
    for entry in q_receipt.output["amplitudes"]:
        assert entry["prob_qsqrt2"] == {"irr_den": 1, "irr_num": 0, "rat_den": 64, "rat_num": 1}

    # 2. Execute `vl.rup-verifier` via BOTH python_callable AND cli_command artifacts on a real UNSAT formula!
    # Classic PHP(2,1) / minimal UNSAT 2-var CNF: (1 v 2), (1 v -2), (-1 v 2), (-1 v -2)
    unsat_cnf = [[1, 2], [1, -2], [-1, 2], [-1, -2]]
    unsat_proof = [[1], []]
    rup_py = resolver.execute(
        "vl.rup-verifier",
        {"n_vars": 2, "formula_clauses": unsat_cnf, "proof_clauses": unsat_proof},
        artifact_id="rup_verifier_callable",
    )
    rup_cli = resolver.execute(
        "vl.rup-verifier",
        {"n_vars": 2, "formula_clauses": unsat_cnf, "proof_clauses": unsat_proof},
        artifact_id="rup_verifier_cli",
    )
    assert verify_execution_receipt(rup_py) is True
    assert verify_execution_receipt(rup_cli) is True
    assert rup_py.output["valid"] is True
    assert rup_cli.output == rup_py.output

    # Forged / SAT proof rejected (`valid == False`, `status == "refused"`)
    sat_check = resolver.execute(
        "vl.rup-verifier",
        {"n_vars": 2, "formula_clauses": [[1, 2], [-1, 2]], "proof_clauses": [[1], []]},
    )
    assert verify_execution_receipt(sat_check) is True
    assert sat_check.output["valid"] is False
    assert sat_check.output["status"] == "refused"

    # 3. Execute `vl.intention-observer` AND composed DAG `vl.remote-proof-observer` against a 2.5 MiB live HTTP-206 archive!
    sections = [
        {"id": f"bulk_{i:02d}", "title": f"Bulk Telemetry {i}", "kind": "text", "content": ("Z" * 250_000) + f"\n{i}"}
        for i in range(10)
    ]
    sections.insert(
        4,
        {
            "id": "php21_unsat_proof",
            "title": "PHP(2,1) Certified RUP Proof",
            "kind": "json",
            "tags": ["rup", "unsat"],
            "content": {"n_vars": 2, "formula_clauses": unsat_cnf, "proof_clauses": unsat_proof},
        },
    )
    archive_bytes = build_indexed_document_bytes(sections, document_title="Remote Proof Archive")
    assert len(archive_bytes) > 2_500_000

    with FileVisorCompatibleRangeServer() as server:
        server.register_bytes("/proofs/corpus.vlidx", archive_bytes)
        url = server.url_for("/proofs/corpus.vlidx")

        # Direct `vl.intention-observer` capability execution
        obs_cap_receipt = resolver.execute(
            {"domain": "intention-to-observation", "operation": "extract_section"},
            {
                "url": url,
                "intention": {"kind": "extract_section", "section_id": "php21_unsat_proof", "decode": "json"},
            },
        )
        assert verify_execution_receipt(obs_cap_receipt) is True
        assert [d["identity"] for d in obs_cap_receipt.data["dependency_plan"]] == [
            "filevisor.range-bus-session",
            "vl.intention-observer",
        ]
        assert obs_cap_receipt.output["telemetry"]["observation_ratio"] < 0.005
        assert verify_intention_observation_receipt(obs_cap_receipt.output) is True

        # Composed DAG `vl.remote-proof-observer` (resolves vl.intention-observer + vl.rup-verifier first!)
        dag_receipt = resolver.execute(
            "vl.remote-proof-observer",
            {"url": url, "section_id": "php21_unsat_proof"},
        )
        assert verify_execution_receipt(dag_receipt) is True
        assert [d["identity"] for d in dag_receipt.data["dependency_plan"]] == [
            "filevisor.range-bus-session",
            "vl.intention-observer",
            "vl.rup-verifier",
            "vl.remote-proof-observer",
        ]
        assert dag_receipt.output["valid"] is True
        assert dag_receipt.output["status"] == "verified"
        assert dag_receipt.output["observation_telemetry"]["bytes_observed"] < 4096
        assert dag_receipt.output["observation_telemetry"]["observation_ratio"] < 0.002
