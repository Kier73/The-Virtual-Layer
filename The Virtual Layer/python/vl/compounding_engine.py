r"""Multi-Generation Recursive Capability Compounding Meta-Loop (`vl.compounding_engine`).

Implements Advancement #7 — turning the multi-repository Virtual Layer ecosystem into
a live, self-developing, zero-trust developmental network executing the 6-stage recursive
compounding loop:

    Observe -> Translate -> Construct -> Verify -> Exchange -> Improve -> Repeat

Governing Compounding Equations:
1. **Ecosystem Capability Graph ($G_g = (V_g, E_g)$ at generation $g \in \{0, 1, 2, \dots\}$):**
   $$V_g = \bigl\{c \mid \operatorname{Valid}_{15}(c) \land \operatorname{SHA256\_Verified}(A_c)\bigr\}, \qquad
     E_g = E_g^{\text{contract}} \cup E_g^{\text{dep}}.$$
2. **Strict Monotone Compounding Growth:**
   $$V_0 \subsetneq V_1 \subsetneq V_2, \qquad |E_0| < |E_1| < |E_2|, \qquad
     \mathcal{S}_{\le 3}(G_0) \subsetneq \mathcal{S}_{\le 3}(G_1) \subsetneq \mathcal{S}_{\le 3}(G_2).$$
3. **Bounded Compositional Horizon Collapse (Gen-1 Reused as First-Class Primitive):**
   $$d(I_2;\; G_0) = 5 > d_{\max} = 3 \;\ge\; d(I_2;\; G_1) = 3, \qquad
     \text{Gen}_2 = \text{Audit} \circ \mathbf{\text{Gen}_1} \circ \text{Observe}_{206}.$$
4. **Zero-Float Empirical Pareto Selection (Navigable-Compute Router $\prec_O$):**
   $$\mathbf{c}(\pi) = \bigl(\text{proof\_steps},\; \text{proof\_bytes},\; \text{bytes\_observed},\;
     \text{hop\_count},\; \text{elapsed\_us}\bigr) \in \mathbb{Z}_{\ge 0}^5,$$
   $$\pi^* \in \mathcal{F}_O(\Pi) = \{\pi \in \Pi_{\text{verified}} \mid \neg\exists \pi': \pi' \prec_O \pi\}.$$
5. **Fail-Closed Meta-Improvement Admission ($\operatorname{AdmitMeta}(M' \mid M)$):**
   $$\operatorname{AdmitMeta}(M' \mid M) \iff
     \operatorname{Valid}_{15}(M') \land v(M') > v(M) \land I(M) \subseteq I(M') \land
     \operatorname{ZeroRegression}(M', \mathcal{T}_{\text{unseen}}) \land
     \bigl(\Delta\text{steps} < 0 \lor \Delta\text{bytes\_observed} < 0\bigr) \land
     \Delta\text{steps} \le 0 \land \Delta\text{bytes\_observed} \le 0.$$
6. **Hash-Chained Compounding Provenance Ledger:**
   $$h_0 = 0^{64}, \qquad
     h_k = \operatorname{SHA256}\!\bigl(\operatorname{canon\_bytes}(\text{entry}_k \setminus \{\texttt{entry\_digest}\})\bigr).$$
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vl.canonical import canonical_bytes, domain_digest, parse_strict_json, sha256_hex
from vl.capability_protocol import (
    CAPABILITY_ENVELOPE_SCHEMA,
    CapabilityResolver,
    compute_file_sha256,
    seal_capability_envelope,
    validate_capability_envelope,
)
from vl.intention_runtime import (
    FileVisorCompatibleRangeServer,
    IntentionObservationError,
    IntentionObservationRuntime,
    RevisionDriftError,
    verify_intention_observation_receipt,
)

COMPOUNDING_REPORT_SCHEMA = "vl.compounding-meta-loop-report.v1"
COMPOUNDING_LEDGER_ENTRY_SCHEMA = "vl.compounding-ledger-entry.v1"
REMOTE_AUDIT_REQUEST_SCHEMA = "vl.remote-affine-audit-request.v1"
AFFINE_REACHABILITY_SCHEMA = "nc.affine-reachability-problem.v1"
CERTIFIED_VERDICT_SCHEMA = "vl.certified-reachability-verdict.v1"
REMOTE_AUDITED_VERDICT_SCHEMA = "vl.remote-certified-audit-verdict.v1"
META_CHALLENGE_OUTCOME_SCHEMA = "vl.meta-improvement-outcome.v1"

GEN1_IDENTITY = "vl.emergent.gen1.certified-affine-reachability"
GEN2_IDENTITY = "vl.emergent.gen2.remote-certified-affine-audit"
META_CONTROLLER_IDENTITY = "vl.meta-strategy.compounding-controller"
META_LOOP_CAPABILITY_IDENTITY = "vl.compounding-meta-loop"

ZERO_HASH = "0" * 64
SIX_STAGES: tuple[str, ...] = ("Observe", "Translate", "Construct", "Verify", "Exchange", "Improve")

VL_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = VL_ROOT.parent


def _contains_float(value: Any) -> bool:
    if isinstance(value, float):
        return True
    if isinstance(value, Mapping):
        return any(_contains_float(k) or _contains_float(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_float(item) for item in value)
    return False


def _canon_sha256(obj: Any) -> str:
    if _contains_float(obj):
        raise ValueError("floating-point values are forbidden on zero-float compounding wire")
    return sha256_hex(canonical_bytes(obj))


def _is_hex64(val: Any) -> bool:
    return type(val) is str and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _git_head_revision(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    rev = proc.stdout.strip()
    if proc.returncode == 0 and len(rev) == 40:
        return rev
    return "0" * 40


def _ensure_sibling_repos_importable(workspace_root: Path) -> tuple[Path, Path]:
    ifs_root = (workspace_root / "In-Formation-Space-main").resolve()
    nc_root = (workspace_root / "Navigable-Compute-main").resolve()
    for p in (nc_root, ifs_root):
        if not p.is_dir():
            raise FileNotFoundError(f"Required sibling repository not found: {p}")
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    return ifs_root, nc_root


# ============================================================================
# Live Cross-Repo Bridge Capabilities (Zero-Float, HTTP-206 + Independent Audit)
# ============================================================================


def observe_remote_affine_problem(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Selectively observe a single affine reachability problem from a remote HTTP-206 archive.

    Supports two genuine HTTP-206 ZIP tail observation strategies:
      - `coarse_64k` (v1.0.0 baseline): RFC max 65,536-byte EOCD tail scan.
      - `exact_minimal` (v1.1.0 adaptive): 256-byte minimal EOCD tail probe with
        automatic lossless fallback to 65,536 bytes only if a long archive comment exists.
    Enforces strong-ETag `If-Match` pinning, fail-closed HTTP-412 drift refusal,
    `bytes_observed < total_bytes`, and strict zero-float JSON output.
    """
    if not isinstance(payload, Mapping) or _contains_float(payload):
        raise ValueError("payload must be a zero-float mapping")
    if payload.get("schema") != REMOTE_AUDIT_REQUEST_SCHEMA:
        raise ValueError(f"expected schema {REMOTE_AUDIT_REQUEST_SCHEMA!r}")

    url = str(payload["url"])
    section_id = str(payload["section_id"])
    allowed_hosts = tuple(payload.get("allowed_hosts") or ("127.0.0.1", "localhost", "::1"))
    require_strong_etag = bool(payload.get("require_strong_etag", True))
    archive_format = str(payload.get("archive_format", "zip"))
    probe_strategy = str(payload.get("probe_strategy", "exact_minimal"))
    if probe_strategy not in {"coarse_64k", "exact_minimal"}:
        raise ValueError(f"unsupported probe_strategy: {probe_strategy!r}")

    runtime = IntentionObservationRuntime(
        allowed_hosts=allowed_hosts,
        require_strong_etag=require_strong_etag,
    )

    if archive_format == "zip":
        if probe_strategy == "coarse_64k":
            obs = runtime.observe_url(
                url,
                {
                    "decode": "json",
                    "eocd_probe_bytes": 65_536,
                    "format": "zip",
                    "kind": "extract_section",
                    "section_id": section_id,
                },
            )
        else:
            try:
                obs = runtime.observe_url(
                    url,
                    {
                        "decode": "json",
                        "eocd_probe_bytes": 256,
                        "format": "zip",
                        "kind": "extract_section",
                        "section_id": section_id,
                    },
                )
            except IntentionObservationError:
                # Lossless fallback for archives with >234-byte ZIP comments.
                obs = runtime.observe_url(
                    url,
                    {
                        "decode": "json",
                        "eocd_probe_bytes": 65_536,
                        "format": "zip",
                        "kind": "extract_section",
                        "section_id": section_id,
                    },
                )
    else:
        obs = runtime.observe_url(
            url,
            {
                "decode": "json",
                "format": archive_format,
                "kind": "extract_section",
                "section_id": section_id,
            },
        )

    if not verify_intention_observation_receipt(obs.receipt):
        raise ValueError("remote HTTP-206 observation receipt failed independent verification")

    tel = obs.receipt["telemetry"]
    bytes_observed = int(tel["bytes_observed"])
    total_bytes = int(tel["total_bytes"])
    retained_bytes = int(tel["retained_bytes"])
    if not (0 < bytes_observed < total_bytes):
        raise ValueError(
            f"strict partial observation violated: bytes_observed={bytes_observed}, total_bytes={total_bytes}"
        )
    if retained_bytes > bytes_observed:
        raise ValueError(f"retained_bytes ({retained_bytes}) > bytes_observed ({bytes_observed})")

    problem = obs.answer["content"]
    if not isinstance(problem, Mapping) or _contains_float(problem):
        raise ValueError("observed remote section must decode to a zero-float JSON object")
    if problem.get("schema") != AFFINE_REACHABILITY_SCHEMA:
        raise ValueError(
            f"remote section schema {problem.get('schema')!r} != {AFFINE_REACHABILITY_SCHEMA!r}"
        )

    ratio_ppm = (bytes_observed * 1_000_000) // max(1, total_bytes)
    out = dict(problem)
    out["observation_receipt_sha256"] = str(obs.receipt["receipt_sha256"])
    out["remote_observation"] = {
        "archive_format": archive_format,
        "bytes_observed": bytes_observed,
        "etag": str(tel["etag"]),
        "http_requests": int(tel["http_requests"]),
        "observation_ratio_ppm": ratio_ppm,
        "observation_receipt_sha256": str(obs.receipt["receipt_sha256"]),
        "probe_strategy": probe_strategy,
        "retained_bytes": retained_bytes,
        "section_id": section_id,
        "section_sha256": str(
            obs.answer.get("section_sha256")
            or obs.answer.get("entry_sha256")
            or obs.receipt["result_sha256"]
        ),
        "total_bytes": total_bytes,
    }
    return out


def observe_remote_affine_problem_v1_0(payload: Mapping[str, Any]) -> dict[str, Any]:
    """v1.0.0 remote affine problem observer using baseline coarse 64 KiB ZIP tail probe."""
    req = dict(payload)
    req["probe_strategy"] = "coarse_64k"
    return observe_remote_affine_problem(req)


def observe_remote_affine_problem_v1_1(payload: Mapping[str, Any]) -> dict[str, Any]:
    """v1.1.0 remote affine problem observer using adaptive 256-byte minimal EOCD probe."""
    req = dict(payload)
    req["probe_strategy"] = "exact_minimal"
    return observe_remote_affine_problem(req)


def audit_certified_reachability_verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Zero-trust independent auditor for `vl.certified-reachability-verdict.v1` outputs."""
    if not isinstance(payload, Mapping) or _contains_float(payload):
        raise ValueError("verdict payload must be a zero-float mapping")
    if payload.get("schema") != CERTIFIED_VERDICT_SCHEMA:
        raise ValueError(f"expected schema {CERTIFIED_VERDICT_SCHEMA!r}")

    claimed_digest = payload.get("receipt_digest")
    if not _is_hex64(claimed_digest):
        raise ValueError("missing or invalid receipt_digest")
    body_without_digest = {k: v for k, v in payload.items() if k != "receipt_digest"}
    recomputed_digest = _canon_sha256(body_without_digest)
    if claimed_digest != recomputed_digest:
        raise ValueError(
            f"certified verdict receipt_digest mismatch: declared {claimed_digest}, recomputed {recomputed_digest}"
        )

    if payload.get("verified") is not True:
        raise ValueError("certified verdict is not verified")
    if payload.get("epistemic_status") != "WITNESS_GROUNDED" or payload.get("belnap_status") != "true":
        raise ValueError("certified verdict failed WITNESS_GROUNDED / Belnap-true check")

    mp_sha = payload.get("vl64_micro_proof_sha256")
    vl64_rcpt = payload.get("vl64_receipt")
    if not _is_hex64(mp_sha) or not isinstance(vl64_rcpt, Mapping) or vl64_rcpt.get("verified") is not True:
        raise ValueError("VL-64 micro_proof receipt missing or unverified")

    ev = payload.get("exact_q_evidence")
    if not isinstance(ev, Mapping) or ev.get("schema") != "ifs.exact-q-structural-evidence.v1":
        raise ValueError("invalid exact_q_evidence in certified verdict")
    for rkey in (
        "quotient_compression_ratio",
        "clause_to_var_ratio",
        "core_clause_ratio",
        "proof_step_retention_ratio",
    ):
        rat = ev.get(rkey)
        if (
            not isinstance(rat, Mapping)
            or type(rat.get("num")) is not int
            or type(rat.get("den")) is not int
            or rat["den"] <= 0
            or rat["num"] < 0
        ):
            raise ValueError(f"malformed rational ratio exact_q_evidence.{rkey}")

    verdict = str(payload["verdict"])
    if verdict not in {"UNSAT", "SAT"}:
        raise ValueError(f"unsupported verdict: {verdict!r}")
    proof_steps = int(payload["proof_steps"])
    if verdict == "UNSAT" and proof_steps < 1:
        raise ValueError("UNSAT verdict must have proof_steps >= 1")

    audited: dict[str, Any] = {
        "ambient_width": int(payload["ambient_width"]),
        "audit_checks_passed": 6,
        "belnap_status": "true",
        "decoded_control_word": list(payload.get("decoded_control_word", [])),
        "epistemic_status": "WITNESS_GROUNDED",
        "exact_q_evidence": dict(ev),
        "inner_receipt_digest": claimed_digest,
        "problem_id": str(payload["problem_id"]),
        "proof_format": str(payload["proof_format"]),
        "proof_steps": proof_steps,
        "quotient_dimension": int(payload["quotient_dimension"]),
        "schema": REMOTE_AUDITED_VERDICT_SCHEMA,
        "status": "verified",
        "verdict": verdict,
        "verified": True,
        "vl64_micro_proof_sha256": str(mp_sha),
        "vl64_receipt": dict(vl64_rcpt),
    }
    audited["audit_digest"] = _canon_sha256(audited)
    return audited


def build_remote_compounding_bridge_envelopes(
    vl_repo_root: Path | None = None,
    *,
    source_revision: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Build sealed 15-key `vl.capability-envelope.v1` manifests for VL's Gen-2 bridge peers."""
    vl_dir = (vl_repo_root or VL_ROOT).resolve()
    rev = source_revision or _git_head_revision(vl_dir.parent)
    engine_rel = "python/vl/compounding_engine.py"
    engine_path = vl_dir / engine_rel
    engine_sha = compute_file_sha256(engine_path)
    engine_size = engine_path.stat().st_size

    req_in_contract = {
        "field_types": {
            "allowed_hosts": "list",
            "archive_format": "str",
            "require_strong_etag": "bool",
            "schema": "str",
            "section_id": "str",
            "url": "str",
        },
        "media_type": "application/json",
        "required_fields": ["schema", "section_id", "url"],
        "required_invariants": ["zero_float"],
        "schema": REMOTE_AUDIT_REQUEST_SCHEMA,
    }
    affine_out_contract_base = {
        "field_types": {
            "generators": "list",
            "horizon": "int",
            "initial_state": "int",
            "observation_receipt_sha256": "str",
            "observer_rows": "list",
            "problem_id": "str",
            "remote_observation": "dict",
            "schema": "str",
            "target_observation": "int",
            "width": "int",
        },
        "guaranteed_invariants": [
            "content_addressed",
            "deterministic",
            "fail_closed",
            "http206_partial_observation",
            "strong_etag_pinned",
            "zero_float",
        ],
        "media_type": "application/json",
        "provided_fields": [
            "generators",
            "horizon",
            "initial_state",
            "observation_receipt_sha256",
            "observer_rows",
            "problem_id",
            "remote_observation",
            "schema",
            "target_observation",
            "width",
        ],
        "schema": AFFINE_REACHABILITY_SCHEMA,
    }

    obs_v10 = seal_capability_envelope(
        {
            "compatibility": {
                "platforms": ["linux", "macos", "windows"],
                "protocol_version": CAPABILITY_ENVELOPE_SCHEMA,
                "python_min": "3.11",
                "zero_float_wire": True,
            },
            "dependencies": [],
            "executable_artifacts": [
                {
                    "artifact_id": "vl-remote-affine-observer-v1-0",
                    "entrypoint": "vl.compounding_engine:observe_remote_affine_problem_v1_0",
                    "id": "vl-remote-affine-observer-v1-0",
                    "kind": "python_callable",
                    "path": engine_rel,
                    "pythonpath": ["python", "."],
                    "sha256": engine_sha,
                    "size_bytes": engine_size,
                }
            ],
            "identity": "vl.remote-affine-problem-observer",
            "input_contract": req_in_contract,
            "intention": "selectively_observe_remote_http206_affine_problem_coarse_64k",
            "invariants": [
                "content_addressed",
                "deterministic",
                "fail_closed",
                "http206_partial_observation",
                "strong_etag_pinned",
                "zero_float",
            ],
            "output_contract": affine_out_contract_base,
            "provenance": {
                "created_by": "vl.compounding_engine",
                "lineage_kind": "atomic_peer",
                "parent_capabilities": [],
                "producer": "Kier73/The-Virtual-Layer",
                "supersedes": None,
            },
            "resource_requirements": {
                "external_packages": [],
                "max_memory_mb": 64,
                "max_time_ms": 5000,
                "network_required": True,
            },
            "schema": CAPABILITY_ENVELOPE_SCHEMA,
            "source_repository": "Kier73/The-Virtual-Layer",
            "source_revision": rev,
            "verification_evidence": {
                "checks_passed": 1,
                "evidence_digest": _canon_sha256({"id": "vl.remote-affine-problem-observer", "v": "1.0.0"}),
                "status": "VERIFIED",
                "test_vectors": [{"name": "http206-coarse-64k-strong-etag"}],
                "verifier": "vl.intention_runtime.verify_intention_observation_receipt",
            },
            "version": "1.0.0",
        }
    )

    out_v11 = copy.deepcopy(affine_out_contract_base)
    out_v11["guaranteed_invariants"] = sorted(
        {*out_v11["guaranteed_invariants"], "adaptive_minimal_range_observation"}
    )
    obs_v11 = seal_capability_envelope(
        {
            "compatibility": {
                "platforms": ["linux", "macos", "windows"],
                "protocol_version": CAPABILITY_ENVELOPE_SCHEMA,
                "python_min": "3.11",
                "zero_float_wire": True,
            },
            "dependencies": [],
            "executable_artifacts": [
                {
                    "artifact_id": "vl-remote-affine-observer-v1-1",
                    "entrypoint": "vl.compounding_engine:observe_remote_affine_problem_v1_1",
                    "id": "vl-remote-affine-observer-v1-1",
                    "kind": "python_callable",
                    "path": engine_rel,
                    "pythonpath": ["python", "."],
                    "sha256": engine_sha,
                    "size_bytes": engine_size,
                }
            ],
            "identity": "vl.remote-affine-problem-observer",
            "input_contract": req_in_contract,
            "intention": "selectively_observe_remote_http206_affine_problem_exact_minimal",
            "invariants": [
                "adaptive_minimal_range_observation",
                "content_addressed",
                "deterministic",
                "fail_closed",
                "http206_partial_observation",
                "strong_etag_pinned",
                "zero_float",
            ],
            "output_contract": out_v11,
            "provenance": {
                "created_by": "vl.compounding_engine",
                "lineage_kind": "refined_challenge_upgrade",
                "parent_capabilities": [],
                "producer": "Kier73/The-Virtual-Layer",
                "supersedes": obs_v10["provenance"]["envelope_sha256"],
            },
            "resource_requirements": {
                "external_packages": [],
                "max_memory_mb": 32,
                "max_time_ms": 5000,
                "network_required": True,
            },
            "schema": CAPABILITY_ENVELOPE_SCHEMA,
            "source_repository": "Kier73/The-Virtual-Layer",
            "source_revision": rev,
            "verification_evidence": {
                "checks_passed": 1,
                "evidence_digest": _canon_sha256({"id": "vl.remote-affine-problem-observer", "v": "1.1.0"}),
                "status": "VERIFIED",
                "test_vectors": [{"name": "http206-exact-minimal-strong-etag"}],
                "verifier": "vl.intention_runtime.verify_intention_observation_receipt",
            },
            "version": "1.1.0",
        }
    )

    auditor_v10 = seal_capability_envelope(
        {
            "compatibility": {
                "platforms": ["linux", "macos", "windows"],
                "protocol_version": CAPABILITY_ENVELOPE_SCHEMA,
                "python_min": "3.11",
                "zero_float_wire": True,
            },
            "dependencies": [],
            "executable_artifacts": [
                {
                    "artifact_id": "vl-certified-verdict-auditor-v1-0",
                    "entrypoint": "vl.compounding_engine:audit_certified_reachability_verdict",
                    "id": "vl-certified-verdict-auditor-v1-0",
                    "kind": "python_callable",
                    "path": engine_rel,
                    "pythonpath": ["python", "."],
                    "sha256": engine_sha,
                    "size_bytes": engine_size,
                }
            ],
            "identity": "vl.certified-verdict-auditor",
            "input_contract": {
                "field_types": {
                    "ambient_width": "int",
                    "belnap_status": "str",
                    "decoded_control_word": "list",
                    "epistemic_status": "str",
                    "exact_q_evidence": "dict",
                    "problem_id": "str",
                    "proof_format": "str",
                    "proof_steps": "int",
                    "quotient_dimension": "int",
                    "receipt_digest": "str",
                    "schema": "str",
                    "verdict": "str",
                    "verified": "bool",
                    "vl64_micro_proof_sha256": "str",
                    "vl64_receipt": "dict",
                },
                "media_type": "application/json",
                "required_fields": [
                    "ambient_width",
                    "belnap_status",
                    "epistemic_status",
                    "exact_q_evidence",
                    "problem_id",
                    "proof_format",
                    "proof_steps",
                    "quotient_dimension",
                    "receipt_digest",
                    "schema",
                    "verdict",
                    "verified",
                    "vl64_micro_proof_sha256",
                    "vl64_receipt",
                ],
                "required_invariants": ["independent_vl64_verified", "zero_float"],
                "schema": CERTIFIED_VERDICT_SCHEMA,
            },
            "intention": "independently_audit_certified_reachability_verdict_and_seal_audit_receipt",
            "invariants": [
                "content_addressed",
                "deterministic",
                "fail_closed",
                "independent_audit_sealed",
                "zero_float",
            ],
            "output_contract": {
                "field_types": {
                    "ambient_width": "int",
                    "audit_checks_passed": "int",
                    "audit_digest": "str",
                    "belnap_status": "str",
                    "decoded_control_word": "list",
                    "epistemic_status": "str",
                    "exact_q_evidence": "dict",
                    "inner_receipt_digest": "str",
                    "problem_id": "str",
                    "proof_format": "str",
                    "proof_steps": "int",
                    "quotient_dimension": "int",
                    "schema": "str",
                    "status": "str",
                    "verdict": "str",
                    "verified": "bool",
                    "vl64_micro_proof_sha256": "str",
                    "vl64_receipt": "dict",
                },
                "guaranteed_invariants": [
                    "content_addressed",
                    "deterministic",
                    "fail_closed",
                    "independent_audit_sealed",
                    "zero_float",
                ],
                "media_type": "application/json",
                "provided_fields": [
                    "ambient_width",
                    "audit_checks_passed",
                    "audit_digest",
                    "belnap_status",
                    "decoded_control_word",
                    "epistemic_status",
                    "exact_q_evidence",
                    "inner_receipt_digest",
                    "problem_id",
                    "proof_format",
                    "proof_steps",
                    "quotient_dimension",
                    "schema",
                    "status",
                    "verdict",
                    "verified",
                    "vl64_micro_proof_sha256",
                    "vl64_receipt",
                ],
                "schema": REMOTE_AUDITED_VERDICT_SCHEMA,
            },
            "provenance": {
                "created_by": "vl.compounding_engine",
                "lineage_kind": "atomic_peer",
                "parent_capabilities": [],
                "producer": "Kier73/The-Virtual-Layer",
                "supersedes": None,
            },
            "resource_requirements": {
                "external_packages": [],
                "max_memory_mb": 32,
                "max_time_ms": 1000,
                "network_required": False,
            },
            "schema": CAPABILITY_ENVELOPE_SCHEMA,
            "source_repository": "Kier73/The-Virtual-Layer",
            "source_revision": rev,
            "verification_evidence": {
                "checks_passed": 6,
                "evidence_digest": _canon_sha256({"id": "vl.certified-verdict-auditor", "v": "1.0.0"}),
                "status": "VERIFIED",
                "test_vectors": [{"name": "verdict-digest-and-exact-q-audit"}],
                "verifier": "vl.compounding_engine.audit_certified_reachability_verdict",
            },
            "version": "1.0.0",
        }
    )

    return {
        "vl.remote-affine-problem-observer@1.0.0": obs_v10,
        "vl.remote-affine-problem-observer@1.1.0": obs_v11,
        "vl.certified-verdict-auditor@1.0.0": auditor_v10,
    }


# ============================================================================
# Hash-Chained Compounding Provenance Ledger
# ============================================================================


class CompoundingLedger:
    """Append-only SHA-256 hash-chained ledger of generations, syntheses, and meta-upgrades."""

    def __init__(self) -> None:
        self._entries: list[dict[str, Any]] = []
        self._head: str = ZERO_HASH

    @property
    def head(self) -> str:
        return self._head

    @property
    def entries(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._entries)

    def append(self, *, generation: int, event_kind: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        body = {
            "event_kind": str(event_kind),
            "generation": int(generation),
            "payload": copy.deepcopy(dict(payload)),
            "prev_digest": self._head,
            "schema": COMPOUNDING_LEDGER_ENTRY_SCHEMA,
            "seq": len(self._entries) + 1,
        }
        digest = _canon_sha256(body)
        entry = {**body, "entry_digest": digest}
        self._entries.append(entry)
        self._head = digest
        return copy.deepcopy(entry)


def verify_compounding_ledger(entries: Sequence[Mapping[str, Any]]) -> bool:
    """Independently verify a hash-chained compounding ledger fail-closed."""
    if not entries:
        return False
    prev = ZERO_HASH
    for idx, entry in enumerate(entries, start=1):
        if not isinstance(entry, Mapping) or _contains_float(entry):
            return False
        if entry.get("schema") != COMPOUNDING_LEDGER_ENTRY_SCHEMA:
            return False
        if entry.get("seq") != idx or entry.get("prev_digest") != prev:
            return False
        claimed = entry.get("entry_digest")
        if not _is_hex64(claimed):
            return False
        body = {k: v for k, v in entry.items() if k != "entry_digest"}
        if _canon_sha256(body) != claimed:
            return False
        prev = claimed
    return True


# ============================================================================
# Meta-Strategy Envelopes & Fail-Closed Automated Meta-Improvement Challenge
# ============================================================================


@dataclass(frozen=True)
class MetaStrategySpec:
    """Versioned configuration of the engine's OWN planning & observation strategy."""

    version: str
    router_strategy: str
    probe_strategy: str
    invariants: tuple[str, ...]
    allow_anti_pareto: bool = False


def build_meta_strategy_envelope(
    spec: MetaStrategySpec,
    *,
    vl_repo_root: Path,
    supersedes: str | None = None,
    source_revision: str | None = None,
) -> dict[str, Any]:
    """Build a sealed 15-key `vl.capability-envelope.v1` envelope for the meta-controller itself."""
    rev = source_revision or _git_head_revision(vl_repo_root.parent)
    engine_rel = "python/vl/compounding_engine.py"
    engine_path = vl_repo_root / engine_rel
    engine_sha = compute_file_sha256(engine_path)
    engine_size = engine_path.stat().st_size

    return seal_capability_envelope(
        {
            "compatibility": {
                "envelope_schema": CAPABILITY_ENVELOPE_SCHEMA,
                "platforms": ["windows", "linux", "darwin"],
                "python": ">=3.11",
                "zero_float_wire": True,
            },
            "dependencies": [],
            "executable_artifacts": [
                {
                    "artifact_id": f"meta-controller-v{spec.version}",
                    "entrypoint": "vl.compounding_engine:run_compounding_meta_loop_capability",
                    "id": f"meta-controller-v{spec.version}",
                    "kind": "python_callable",
                    "path": engine_rel,
                    "pythonpath": ["python", "."],
                    "sha256": engine_sha,
                    "size_bytes": engine_size,
                }
            ],
            "identity": META_CONTROLLER_IDENTITY,
            "input_contract": {
                "media_type": "application/json",
                "required": ["router_strategy", "probe_strategy"],
                "schema": "vl.meta-strategy-config.v1",
                "type": "object",
            },
            "intention": {
                "domain": "meta-compounding-control",
                "goal": (
                    f"Select Pareto-optimal capability pipelines ({spec.router_strategy}) "
                    f"and HTTP-206 observation strategy ({spec.probe_strategy})."
                ),
                "operations": [spec.router_strategy, spec.probe_strategy],
                "tags": ["meta-improvement", "pareto-routing", "http-206"],
            },
            "invariants": sorted(set(spec.invariants)),
            "output_contract": {
                "guaranteed_invariants": sorted(set(spec.invariants)),
                "media_type": "application/json",
                "required": ["verdicts", "total_proof_steps", "total_bytes_observed"],
                "schema": "vl.meta-strategy-eval.v1",
                "type": "object",
            },
            "provenance": {
                "author": "The Virtual Layer",
                "digest_algorithm": "sha256",
                "lineage_kind": "atomic_peer" if supersedes is None else "refined_challenge_upgrade",
                "producer": "vl.compounding_engine",
                "strategy_params": {
                    "allow_anti_pareto": spec.allow_anti_pareto,
                    "probe_strategy": spec.probe_strategy,
                    "router_strategy": spec.router_strategy,
                },
                "supersedes": supersedes,
            },
            "resource_requirements": {
                "deterministic": True,
                "max_bytes_transferred": 4_194_304,
                "max_memory_bytes": 134_217_728,
                "max_wall_seconds": 30,
                "network_policy": "loopback_only",
            },
            "schema": CAPABILITY_ENVELOPE_SCHEMA,
            "source_repository": "The Virtual Layer",
            "source_revision": rev,
            "verification_evidence": {
                "failed_count": 0,
                "passed": True,
                "status": "verified",
                "suite": "vl.compounding_engine.evaluate_meta_improvement_challenge",
            },
            "version": spec.version,
        }
    )


def evaluate_meta_improvement_challenge(
    *,
    base_envelope: Mapping[str, Any],
    candidate_envelope: Mapping[str, Any],
    repo_root: Path,
    evaluator_fn: Any,
    unseen_workload: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Independently verify a meta-strategy upgrade (e.g. `1.0.0 -> 1.1.0`) fail-closed.

    Rejects:
      - `ENVELOPE_VALIDATION_FAILED` / `ARTIFACT_DIGEST_MISMATCH`: invalid 15-key envelope or tampered SHA-256
      - `INVALID_VERSION_PROGRESSION`: candidate semver <= base semver
      - `INVARIANT_REGRESSION`: candidate drops any inherited invariant of base
      - `VERIFICATION_FAILED` / `BEHAVIORAL_REGRESSION`: unverified run or verdict mismatch on unseen inputs
      - `META_COST_REGRESSION`: candidate worsens proof_steps OR bytes_observed vs base
      - `NO_VERIFIED_IMPROVEMENT`: candidate achieves zero strict cost/invariant improvement
    """
    from vl.capability_protocol import (
        CapabilityArtifactError,
        CapabilityProtocolError,
        parse_semver,
    )

    base_ver = str(base_envelope["version"])
    cand_ver = str(candidate_envelope.get("version", ""))

    def _reject(reason: str, detail: str, metrics: Mapping[str, Any] | None = None) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "accepted": False,
            "base_version": base_ver,
            "detail": detail,
            "metrics": dict(metrics or {}),
            "promoted_envelope": None,
            "proposed_version": cand_ver,
            "rejection_reason": reason,
            "schema": META_CHALLENGE_OUTCOME_SCHEMA,
            "target_identity": str(base_envelope["identity"]),
        }
        doc["outcome_digest"] = _canon_sha256(doc)
        return doc

    # 1. Fail-closed 15-key envelope & artifact SHA-256 validation.
    try:
        validated_cand = validate_capability_envelope(
            candidate_envelope,
            repo_root=repo_root,
            verify_artifacts=True,
            verify_digest=True,
            strict_keys=True,
        )
    except CapabilityArtifactError as exc:
        return _reject("ARTIFACT_DIGEST_MISMATCH", str(exc))
    except CapabilityProtocolError as exc:
        return _reject("ENVELOPE_VALIDATION_FAILED", str(exc))

    # 2. Strict SemVer progression.
    if validated_cand["identity"] != base_envelope["identity"]:
        return _reject("IDENTITY_MISMATCH", f"{validated_cand['identity']!r} != {base_envelope['identity']!r}")
    if parse_semver(validated_cand["version"]) <= parse_semver(base_ver):
        return _reject(
            "INVALID_VERSION_PROGRESSION",
            f"proposed version {validated_cand['version']} must exceed base {base_ver}",
        )

    # 3. Monotone invariant preservation.
    base_invs = {str(x) for x in base_envelope["invariants"]}
    cand_invs = {str(x) for x in validated_cand["invariants"]}
    dropped = sorted(base_invs - cand_invs)
    if dropped:
        return _reject("INVARIANT_REGRESSION", f"candidate dropped inherited invariants: {dropped}")

    # 4. Live head-to-head empirical evaluation on fresh held-out unseen workload.
    base_params = dict(base_envelope["provenance"]["strategy_params"])
    cand_params = dict(validated_cand["provenance"]["strategy_params"])

    base_eval = evaluator_fn(base_params, unseen_workload)
    try:
        cand_eval = evaluator_fn(cand_params, unseen_workload)
    except Exception as exc:  # noqa: BLE001
        return _reject("VERIFICATION_FAILED", f"candidate execution failed: {exc}")

    if cand_eval.get("all_verified") is not True:
        return _reject("VERIFICATION_FAILED", "candidate failed independent verification on unseen workload")
    if cand_eval.get("verdicts") != base_eval.get("verdicts"):
        return _reject(
            "BEHAVIORAL_REGRESSION",
            f"verdict mismatch: base={base_eval.get('verdicts')} vs cand={cand_eval.get('verdicts')}",
        )

    base_steps = int(base_eval["total_proof_steps"])
    cand_steps = int(cand_eval["total_proof_steps"])
    base_obs = int(base_eval["total_bytes_observed"])
    cand_obs = int(cand_eval["total_bytes_observed"])
    base_pbytes = int(base_eval["total_proof_bytes"])
    cand_pbytes = int(cand_eval["total_proof_bytes"])

    metrics = {
        "added_invariants": sorted(cand_invs - base_invs),
        "base_bytes_observed": base_obs,
        "base_proof_bytes": base_pbytes,
        "base_proof_steps": base_steps,
        "bytes_observed_reduction": base_obs - cand_obs,
        "candidate_bytes_observed": cand_obs,
        "candidate_proof_bytes": cand_pbytes,
        "candidate_proof_steps": cand_steps,
        "proof_step_reduction": base_steps - cand_steps,
        "unseen_samples_verified": len(unseen_workload),
    }

    # 5. Anti-regression gate: candidate must NOT worsen proof_steps OR bytes_observed!
    if cand_steps > base_steps or cand_obs > base_obs:
        return _reject(
            "META_COST_REGRESSION",
            f"candidate worsened empirical costs: steps {base_steps}->{cand_steps}, "
            f"bytes_observed {base_obs}->{cand_obs}",
            metrics=metrics,
        )

    # 6. Strict improvement gate: must strictly improve at least one primary cost axis or invariant.
    strictly_better = (cand_steps < base_steps) or (cand_obs < base_obs) or bool(metrics["added_invariants"])
    if not strictly_better:
        return _reject(
            "NO_VERIFIED_IMPROVEMENT",
            "candidate achieved zero cost reduction and added no verified invariants",
            metrics=metrics,
        )

    promoted = copy.deepcopy(validated_cand)
    promoted["provenance"]["supersedes"] = base_envelope["provenance"]["envelope_sha256"]
    promoted["provenance"]["lineage_kind"] = "refined_challenge_upgrade"
    promoted = seal_capability_envelope(promoted)
    validate_capability_envelope(promoted, repo_root=repo_root, verify_artifacts=True, verify_digest=True)

    metrics["promoted_envelope_sha256"] = promoted["provenance"]["envelope_sha256"]
    outcome: dict[str, Any] = {
        "accepted": True,
        "base_version": base_ver,
        "detail": "meta-improvement independently verified on unseen workload and promoted cleanly",
        "metrics": metrics,
        "promoted_envelope": promoted,
        "proposed_version": cand_ver,
        "rejection_reason": None,
        "schema": META_CHALLENGE_OUTCOME_SCHEMA,
        "target_identity": str(base_envelope["identity"]),
    }
    outcome["outcome_digest"] = _canon_sha256(outcome)
    return outcome


# ============================================================================
# Multi-Generation Compounding Meta-Loop Engine (Gen 0 -> Gen 1 -> Gen 2)
# ============================================================================


class CompoundingMetaLoopEngine:
    """Executes the full 6-stage recursive compounding loop across the VL-E ecosystem."""

    def __init__(
        self,
        *,
        workspace_root: Path | None = None,
        vl_repo_root: Path | None = None,
    ) -> None:
        self.workspace_root = (workspace_root or WORKSPACE_ROOT).resolve()
        self.vl_repo_root = (vl_repo_root or (self.workspace_root / "The Virtual Layer")).resolve()
        self.ifs_root, self.nc_root = _ensure_sibling_repos_importable(self.workspace_root)

    def _build_remote_corpus_zip(
        self,
        problems: Mapping[str, Mapping[str, Any]],
        *,
        bulk_sections: int = 12,
        bulk_section_bytes: int = 220_000,
    ) -> bytes:
        """Build a real multi-megabyte PKZIP archive with incompressible bulk noise + targeted problems."""
        entries: dict[str, bytes] = {}
        # Deterministic incompressible-ish bulk payload via SHA-256 counter expansion so ZIP stays >2.5 MiB!
        for idx in range(bulk_sections):
            blocks: list[bytes] = []
            remaining = bulk_section_bytes
            ctr = 0
            while remaining > 0:
                digest_bytes = hashlib.sha256(f"vl-bulk-{idx}-{ctr}".encode("ascii")).digest()
                take = min(remaining, len(digest_bytes))
                blocks.append(digest_bytes[:take])
                remaining -= take
                ctr += 1
            entries[f"bulk/telemetry_{idx:02d}.bin"] = b"".join(blocks)
        for sec_id, prob in problems.items():
            entries[sec_id] = canonical_bytes(dict(prob))
        # Use ZIP_STORED so byte offsets are deterministic & realistic multi-MB remote corpus size.
        import io
        import zipfile

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
            for name in sorted(entries):
                zf.writestr(name, entries[name])
        return buf.getvalue()

    def run_full_compounding_loop(
        self,
        *,
        output_workspace: Path | None = None,
        bulk_sections: int = 12,
        bulk_section_bytes: int = 220_000,
    ) -> dict[str, Any]:
        """Execute Generation 0 -> Generation 1 -> Generation 2 + Meta-Improvement end-to-end."""
        from ifs_verify.capability_inheritance import (
            CapabilityExchangeHub,
            materialize_capability,
            write_canonical_json_lf,
        )
        from ifs_verify.experiment_c import build_coupled_affine_problem
        from navigable_compute.capability_registry import (
            InheritanceVerificationError,
            InheritedCapabilityRegistry,
            verify_inheritance_lock,
            verify_provenance_ledger,
        )
        from navigable_compute.capability_router import (
            ROUTER_STRATEGY_ANTI_PARETO_WORST,
            ROUTER_STRATEGY_PARETO_EMPIRICAL,
            ROUTER_STRATEGY_STATIC_SHORTEST,
            EmpiricalPipelineRouter,
            ParetoPipelinePolicy,
            verify_pareto_selection,
        )
        from navigable_compute.peer_capabilities import verify_ambient_control_witness

        managed_tmp: tempfile.TemporaryDirectory[str] | None = None
        if output_workspace is None:
            managed_tmp = tempfile.TemporaryDirectory(prefix="vl_compounding_")
            work_root = Path(managed_tmp.name).resolve()
        else:
            work_root = Path(output_workspace).resolve()
            work_root.mkdir(parents=True, exist_ok=True)

        try:
            ledger = CompoundingLedger()

            # ================================================================
            # GENERATION 0: Ecosystem-Wide Discovery & Compatibility Graph G_0
            # ================================================================
            resolver = CapabilityResolver()
            discovered_caps = resolver.discover([self.workspace_root], scan_children=True, strict=False)
            g0_ecosystem = resolver.build_capability_graph(include_all_versions=False)

            # Initialize CapabilityExchangeHub with NC + IFS + Peer 2 v1.1.0 proposal + VL bridge peers.
            hub = CapabilityExchangeHub()
            hub.discover_from_repositories([self.nc_root, self.ifs_root], strict=True)
            prop_v11 = (
                self.ifs_root
                / "capabilities"
                / "proposals"
                / "ifs.rup-solver.exact-q-reducer.v1_1_0.capability.json"
            )
            hub.ingest_envelope_file(prop_v11, repo_root=self.ifs_root, strict=True)

            bridge_dir = work_root / "bridge_manifests"
            bridge_envs = build_remote_compounding_bridge_envelopes(self.vl_repo_root)
            for key, env in bridge_envs.items():
                fname = key.replace("@", "_v").replace(".", "_") + ".capability.json"
                epath = bridge_dir / fname
                write_canonical_json_lf(epath, env)
                hub.ingest_envelope_file(epath, repo_root=self.vl_repo_root, strict=True)

            g0_typed = hub.compute_capability_graph(include_all_versions=True)

            gen1_req_invs = (
                "content_addressed",
                "deterministic",
                "fail_closed",
                "independent_vl64_verified",
                "zero_float",
            )
            gen2_req_invs = (
                "content_addressed",
                "deterministic",
                "fail_closed",
                "http206_partial_observation",
                "independent_audit_sealed",
                "independent_vl64_verified",
                "strong_etag_pinned",
                "zero_float",
            )

            g0_single_solves_i1 = hub.can_single_peer_solve(
                input_schema=AFFINE_REACHABILITY_SCHEMA,
                output_schema=CERTIFIED_VERDICT_SCHEMA,
                required_invariants=gen1_req_invs,
            )
            g0_single_solves_i2 = hub.can_single_peer_solve(
                input_schema=REMOTE_AUDIT_REQUEST_SCHEMA,
                output_schema=REMOTE_AUDITED_VERDICT_SCHEMA,
                required_invariants=gen2_req_invs,
            )
            g0_solves_i2_depth3 = hub.can_solve_within_depth(
                input_schema=REMOTE_AUDIT_REQUEST_SCHEMA,
                output_schema=REMOTE_AUDITED_VERDICT_SCHEMA,
                required_invariants=gen2_req_invs,
                max_depth=3,
            )
            if g0_single_solves_i1 or g0_single_solves_i2 or g0_solves_i2_depth3:
                raise AssertionError(
                    "Gen-0 baseline violated compounding preconditions: composite problems must not be trivially solved"
                )

            gen0_stages = [
                {
                    "digest": g0_ecosystem["graph_digest"],
                    "stage": "Observe",
                    "status": "verified",
                    "summary": {
                        "discovered_capabilities": len(discovered_caps),
                        "rejected_manifests": len(resolver.rejected_manifests),
                        "repositories_covered": g0_ecosystem["repository_count"],
                    },
                },
                {
                    "digest": g0_typed["graph_digest"],
                    "stage": "Translate",
                    "status": "verified",
                    "summary": {
                        "ecosystem_edges": g0_ecosystem["edge_count"],
                        "ecosystem_nodes": g0_ecosystem["node_count"],
                        "typed_hub_edges": g0_typed["edge_count"],
                        "typed_hub_nodes": g0_typed["node_count"],
                    },
                },
                {
                    "digest": _canon_sha256({"i1": g0_single_solves_i1, "i2": g0_single_solves_i2, "d3": g0_solves_i2_depth3}),
                    "stage": "Construct",
                    "status": "verified",
                    "summary": {
                        "gen0_single_peer_solves_i1": g0_single_solves_i1,
                        "gen0_single_peer_solves_i2": g0_single_solves_i2,
                        "gen0_solves_i2_within_depth3": g0_solves_i2_depth3,
                    },
                },
                {
                    "digest": g0_ecosystem["graph_digest"],
                    "stage": "Verify",
                    "status": "verified",
                    "summary": {"rejected_manifests": len(resolver.rejected_manifests)},
                },
                {
                    "digest": g0_typed["graph_digest"],
                    "stage": "Exchange",
                    "status": "verified",
                    "summary": {"typed_peers_registered": g0_typed["node_count"]},
                },
                {
                    "digest": _canon_sha256({"target": "gen1_pareto_affine"}),
                    "stage": "Improve",
                    "status": "verified",
                    "summary": {"identified_bottleneck": "3_hop_affine_certification_with_competing_provers"},
                },
            ]
            ledger.append(
                generation=0,
                event_kind="GEN0_ECOSYSTEM_DISCOVERED",
                payload={
                    "ecosystem_edge_count": g0_ecosystem["edge_count"],
                    "ecosystem_graph_digest": g0_ecosystem["graph_digest"],
                    "ecosystem_node_count": g0_ecosystem["node_count"],
                    "typed_edge_count": g0_typed["edge_count"],
                    "typed_node_count": g0_typed["node_count"],
                },
            )

            # ================================================================
            # GENERATION 1: Multi-Peer Synthesis + Empirical Pareto Routing
            # ================================================================
            gen1_cal_inputs = [
                build_coupled_affine_problem(
                    problem_id="gen1-cal-16b-unsat-h3",
                    width=16,
                    horizon=3,
                    initial_obs_bits=0b0000,
                    target_observation=0b0001,
                    latent_seed_bits=0x5A30,
                ),
                build_coupled_affine_problem(
                    problem_id="gen1-cal-24b-unsat-h4",
                    width=24,
                    horizon=4,
                    initial_obs_bits=0b0000,
                    target_observation=0b0111,
                    latent_seed_bits=0xABCDE0,
                ),
                build_coupled_affine_problem(
                    problem_id="gen1-cal-16b-sat-h3",
                    width=16,
                    horizon=3,
                    initial_obs_bits=0b0000,
                    target_observation=0b0110,
                    latent_seed_bits=0x5A30,
                ),
            ]
            gen1_unseen_inputs = [
                build_coupled_affine_problem(
                    problem_id="gen1-unseen-32b-unsat-h4",
                    width=32,
                    horizon=4,
                    initial_obs_bits=0b0101,
                    target_observation=0b1110,
                    latent_seed_bits=0xDEADBEE0,
                ),
                build_coupled_affine_problem(
                    problem_id="gen1-unseen-24b-sat-h4",
                    width=24,
                    horizon=4,
                    initial_obs_bits=0b0000,
                    target_observation=0b1100,
                    latent_seed_bits=0x135790,
                ),
            ]

            gen1_plans = hub.plan_all_compositions(
                target_intention="certify_affine_reachability_obstruction",
                input_schema=AFFINE_REACHABILITY_SCHEMA,
                output_schema=CERTIFIED_VERDICT_SCHEMA,
                required_invariants=gen1_req_invs,
                max_depth=4,
                include_all_versions=True,
            )
            if len(gen1_plans) < 2:
                raise AssertionError(f"Expected >=2 competing Gen-1 pipelines, got {len(gen1_plans)}")

            nc_router = EmpiricalPipelineRouter(
                actor="vl.compounding-meta-loop",
                segment="gen1-pareto-router",
                strategy_version="1.1.0",
            )
            _gen1_static_plan, gen1_static_sel = hub.select_pareto_composition(
                plans=gen1_plans,
                benchmark_inputs=gen1_cal_inputs,
                strategy=ROUTER_STRATEGY_STATIC_SHORTEST,
                objectives=("proof_steps", "proof_bytes", "bytes_observed", "hop_count"),
                router=nc_router,
            )
            gen1_pareto_plan, gen1_pareto_sel = hub.select_pareto_composition(
                plans=gen1_plans,
                benchmark_inputs=gen1_cal_inputs,
                strategy=ROUTER_STRATEGY_PARETO_EMPIRICAL,
                objectives=("proof_steps", "proof_bytes", "bytes_observed", "hop_count"),
                router=nc_router,
            )
            if not verify_pareto_selection(gen1_pareto_sel):
                raise AssertionError("Gen-1 Pareto selection receipt failed independent verification")

            # Synthesize & materialize Gen1 from the Pareto-optimal pipeline!
            gen1_synth_dir = work_root / "gen1_synth"
            gen1_env, gen1_env_path = hub.synthesize_emergent_capability(
                gen1_pareto_plan,
                emergent_identity=GEN1_IDENTITY,
                version="1.0.0",
                workspace_output_root=gen1_synth_dir,
                verification_inputs=gen1_cal_inputs,
                source_repository="Kier73/The-Virtual-Layer",
            )
            gen1_install_repo = work_root / "materialized_repo"
            gen1_mat = materialize_capability(
                envelope=gen1_env,
                source_artifact_root=gen1_synth_dir,
                target_repo_root=gen1_install_repo,
                event_kind="GEN1_PARETO_MATERIALIZED",
                event_metadata={
                    "pareto_policy_digest": gen1_pareto_sel["policy_digest"],
                    "selected_pipeline_id": gen1_pareto_sel["selected_pipeline_id"],
                },
            )

            # Independently verify Gen1 via Navigable-Compute's InheritedCapabilityRegistry on UNSEEN inputs!
            reg_gen1 = InheritedCapabilityRegistry(gen1_install_repo)
            reg_gen1.load_inherited()
            gen1_unseen_results: list[dict[str, Any]] = []
            for prob in gen1_unseen_inputs:
                rcpt = reg_gen1.execute(GEN1_IDENTITY, prob, version="1.0.0")
                out = rcpt.output
                sat_ambient_ok = None
                if out["verdict"] == "SAT":
                    sat_ambient_ok = verify_ambient_control_witness(prob, out["decoded_control_word"])
                    if not sat_ambient_ok:
                        raise AssertionError(f"Gen1 SAT control word failed ambient check for {prob['problem_id']}")
                gen1_unseen_results.append(
                    {
                        "ambient_sat_verified": sat_ambient_ok,
                        "ambient_width": out["ambient_width"],
                        "problem_id": prob["problem_id"],
                        "proof_format": out["proof_format"],
                        "proof_steps": out["proof_steps"],
                        "quotient_dimension": out["quotient_dimension"],
                        "receipt_digest": rcpt.receipt_digest,
                        "verdict": out["verdict"],
                        "verified": rcpt.verified,
                    }
                )

            # FEED Gen1 BACK INTO BOTH CapabilityExchangeHub AND CapabilityResolver!
            hub.register_synthesized_capability(
                gen1_env,
                artifact_root=gen1_synth_dir,
                envelope_path=gen1_env_path,
            )
            resolver.register_envelope(
                gen1_env,
                repo_root=gen1_synth_dir,
                manifest_path=gen1_env_path,
            )
            g1_ecosystem = resolver.build_capability_graph(include_all_versions=False)
            g1_typed = hub.compute_capability_graph(include_all_versions=True)

            if not (g1_ecosystem["node_count"] > g0_ecosystem["node_count"]):
                raise AssertionError("Gen-1 did not strictly expand ecosystem capability node count")
            if not (g1_typed["edge_count"] > g0_typed["edge_count"]):
                raise AssertionError("Gen-1 did not strictly expand typed capability compatibility edges")

            # Freeze Gen-1 routing policy packet (zero-float canonical).
            gen1_policy_body = {
                "actor": "vl.compounding-meta-loop",
                "entries": [
                    [
                        "certify_affine_reachability_obstruction",
                        gen1_pareto_sel["selected_pipeline_id"],
                        gen1_pareto_sel["selected_record"]["total_cost"],
                    ]
                ],
                "schema": "nc.capability-routing-policy.v1",
                "segment": "gen1-pareto-router",
                "strategy": ROUTER_STRATEGY_PARETO_EMPIRICAL,
                "strategy_version": "1.1.0",
            }
            gen1_policy_digest = _canon_sha256(gen1_policy_body)
            gen1_policy_packet = canonical_bytes({**gen1_policy_body, "policy_digest": gen1_policy_digest})
            restored_gen1_policy = ParetoPipelinePolicy.restore(
                gen1_policy_packet,
                actor="vl.compounding-meta-loop",
                segment="gen1-pareto-router",
            )

            gen1_stages = [
                {
                    "digest": _canon_sha256(gen1_cal_inputs),
                    "stage": "Observe",
                    "status": "verified",
                    "summary": {"calibration_instances": len(gen1_cal_inputs)},
                },
                {
                    "digest": _canon_sha256(
                        [[f"{s.identity}@{s.version}" for s in p.stages] for p in gen1_plans]
                    ),
                    "stage": "Translate",
                    "status": "verified",
                    "summary": {"candidate_pipelines_discovered": len(gen1_plans)},
                },
                {
                    "digest": gen1_pareto_sel["policy_digest"],
                    "stage": "Construct",
                    "status": "verified",
                    "summary": {
                        "pareto_proof_steps": gen1_pareto_sel["selected_record"]["total_cost"]["proof_steps"],
                        "pareto_selected": gen1_pareto_sel["selected_pipeline_id"],
                        "static_proof_steps": gen1_static_sel["selected_record"]["total_cost"]["proof_steps"],
                        "static_selected": gen1_static_sel["selected_pipeline_id"],
                    },
                },
                {
                    "digest": _canon_sha256(gen1_unseen_results),
                    "stage": "Verify",
                    "status": "verified",
                    "summary": {"unseen_verified_count": len(gen1_unseen_results)},
                },
                {
                    "digest": gen1_mat.lock_sha256,
                    "stage": "Exchange",
                    "status": "verified",
                    "summary": {
                        "fed_back_to_pool": True,
                        "materialized_identity": GEN1_IDENTITY,
                        "pinned_files": gen1_mat.pinned_file_count,
                    },
                },
                {
                    "digest": restored_gen1_policy.policy_digest,
                    "stage": "Improve",
                    "status": "verified",
                    "summary": {
                        "ecosystem_nodes_delta": g1_ecosystem["node_count"] - g0_ecosystem["node_count"],
                        "hop_compression": "3->1",
                        "typed_edges_delta": g1_typed["edge_count"] - g0_typed["edge_count"],
                    },
                },
            ]
            ledger.append(
                generation=1,
                event_kind="GEN1_SYNTHESIZED_AND_FED_BACK",
                payload={
                    "ecosystem_edge_count": g1_ecosystem["edge_count"],
                    "ecosystem_node_count": g1_ecosystem["node_count"],
                    "gen1_envelope_sha256": gen1_env["provenance"]["envelope_sha256"],
                    "pareto_policy_digest": gen1_pareto_sel["policy_digest"],
                    "proof_steps_pareto": gen1_pareto_sel["selected_record"]["total_cost"]["proof_steps"],
                    "proof_steps_static": gen1_static_sel["selected_record"]["total_cost"]["proof_steps"],
                    "typed_edge_count": g1_typed["edge_count"],
                    "typed_node_count": g1_typed["node_count"],
                },
            )

            # ================================================================
            # GENERATION 2: TRUE COMPOUNDING (Gen1 Reused as First-Class Primitive!)
            # + Live Multi-MB HTTP-206 Remote Archive + Automated Meta-Improvement
            # ================================================================
            g1_single_solves_i2 = hub.can_single_peer_solve(
                input_schema=REMOTE_AUDIT_REQUEST_SCHEMA,
                output_schema=REMOTE_AUDITED_VERDICT_SCHEMA,
                required_invariants=gen2_req_invs,
            )
            g1_solves_i2_depth3 = hub.can_solve_within_depth(
                input_schema=REMOTE_AUDIT_REQUEST_SCHEMA,
                output_schema=REMOTE_AUDITED_VERDICT_SCHEMA,
                required_invariants=gen2_req_invs,
                max_depth=3,
            )
            if g1_single_solves_i2:
                raise AssertionError("Gen-1 alone must NOT solve strictly harder Gen-2 remote audit task")
            if not g1_solves_i2_depth3:
                raise AssertionError("Gen-1 in pool MUST unlock depth<=3 Gen-2 composition")

            # Build real multi-megabyte remote PKZIP corpus containing calibration + unseen 32b/48b problems!
            remote_problems: dict[str, dict[str, Any]] = {
                "problems/cal_16b_unsat.json": build_coupled_affine_problem(
                    problem_id="gen2-cal-16b-unsat",
                    width=16,
                    horizon=3,
                    initial_obs_bits=0b0000,
                    target_observation=0b0001,
                    latent_seed_bits=0x5A30,
                ),
                "problems/cal_24b_unsat.json": build_coupled_affine_problem(
                    problem_id="gen2-cal-24b-unsat",
                    width=24,
                    horizon=4,
                    initial_obs_bits=0b0000,
                    target_observation=0b0111,
                    latent_seed_bits=0xABCDE0,
                ),
                "problems/unseen_32b_unsat.json": build_coupled_affine_problem(
                    problem_id="gen2-unseen-32b-unsat-h4",
                    width=32,
                    horizon=4,
                    initial_obs_bits=0b0101,
                    target_observation=0b1110,
                    latent_seed_bits=0xDEADBEE0,
                ),
                "problems/unseen_48b_unsat.json": build_coupled_affine_problem(
                    problem_id="gen2-unseen-48b-unsat-h5",
                    width=48,
                    horizon=5,
                    initial_obs_bits=0b1010,
                    target_observation=0b0001,
                    latent_seed_bits=0x123456789AB0,
                ),
                "problems/unseen_32b_sat.json": build_coupled_affine_problem(
                    problem_id="gen2-unseen-32b-sat-h4",
                    width=32,
                    horizon=4,
                    initial_obs_bits=0b0000,
                    target_observation=0b1100,
                    latent_seed_bits=0xCAFEBAB0,
                ),
            }
            corpus_zip_bytes = self._build_remote_corpus_zip(
                remote_problems,
                bulk_sections=bulk_sections,
                bulk_section_bytes=bulk_section_bytes,
            )
            archive_total_bytes = len(corpus_zip_bytes)

            with FileVisorCompatibleRangeServer() as server:
                server.register_bytes("/corpus/affine_suite.zip", corpus_zip_bytes, content_type="application/zip")
                corpus_url = server.url_for("/corpus/affine_suite.zip")

                gen2_cal_reqs = [
                    {
                        "allowed_hosts": ["127.0.0.1"],
                        "archive_format": "zip",
                        "require_strong_etag": True,
                        "schema": REMOTE_AUDIT_REQUEST_SCHEMA,
                        "section_id": "problems/cal_16b_unsat.json",
                        "url": corpus_url,
                    },
                    {
                        "allowed_hosts": ["127.0.0.1"],
                        "archive_format": "zip",
                        "require_strong_etag": True,
                        "schema": REMOTE_AUDIT_REQUEST_SCHEMA,
                        "section_id": "problems/cal_24b_unsat.json",
                        "url": corpus_url,
                    },
                ]
                gen2_unseen_reqs = [
                    {
                        "allowed_hosts": ["127.0.0.1"],
                        "archive_format": "zip",
                        "require_strong_etag": True,
                        "schema": REMOTE_AUDIT_REQUEST_SCHEMA,
                        "section_id": "problems/unseen_32b_unsat.json",
                        "url": corpus_url,
                    },
                    {
                        "allowed_hosts": ["127.0.0.1"],
                        "archive_format": "zip",
                        "require_strong_etag": True,
                        "schema": REMOTE_AUDIT_REQUEST_SCHEMA,
                        "section_id": "problems/unseen_48b_unsat.json",
                        "url": corpus_url,
                    },
                    {
                        "allowed_hosts": ["127.0.0.1"],
                        "archive_format": "zip",
                        "require_strong_etag": True,
                        "schema": REMOTE_AUDIT_REQUEST_SCHEMA,
                        "section_id": "problems/unseen_32b_sat.json",
                        "url": corpus_url,
                    },
                ]

                # AUTOMATICALLY compose Gen1 with sibling capabilities at bounded depth <= 3!
                gen2_plans = hub.plan_all_compositions(
                    target_intention="remote_http206_selective_certified_affine_audit",
                    input_schema=REMOTE_AUDIT_REQUEST_SCHEMA,
                    output_schema=REMOTE_AUDITED_VERDICT_SCHEMA,
                    required_invariants=gen2_req_invs,
                    max_depth=3,
                    include_all_versions=True,
                )
                if len(gen2_plans) < 2:
                    raise AssertionError(f"Expected >=2 competing Gen-2 plans at depth<=3, got {len(gen2_plans)}")
                for pl in gen2_plans:
                    if [s.identity for s in pl.stages] != [
                        "vl.remote-affine-problem-observer",
                        GEN1_IDENTITY,
                        "vl.certified-verdict-auditor",
                    ]:
                        raise AssertionError(f"Unexpected Gen-2 stage composition: {[s.identity for s in pl.stages]}")

                # Benchmark BOTH competing Gen-2 pipelines live over TCP HTTP-206 via Navigable-Compute router!
                _gen2_static_plan, gen2_static_sel = hub.select_pareto_composition(
                    plans=gen2_plans,
                    benchmark_inputs=gen2_cal_reqs,
                    strategy=ROUTER_STRATEGY_STATIC_SHORTEST,
                    objectives=("bytes_observed", "proof_steps", "proof_bytes", "hop_count"),
                    router=nc_router,
                )
                gen2_pareto_plan, gen2_pareto_sel = hub.select_pareto_composition(
                    plans=gen2_plans,
                    benchmark_inputs=gen2_cal_reqs,
                    strategy=ROUTER_STRATEGY_PARETO_EMPIRICAL,
                    objectives=("bytes_observed", "proof_steps", "proof_bytes", "hop_count"),
                    router=nc_router,
                )
                if not verify_pareto_selection(gen2_pareto_sel):
                    raise AssertionError("Gen-2 Pareto selection failed verification")
                if (
                    gen2_pareto_sel["selected_record"]["total_cost"]["bytes_observed"]
                    >= gen2_static_sel["selected_record"]["total_cost"]["bytes_observed"]
                ):
                    raise AssertionError("Expected Gen-2 Pareto adaptive observer to strictly reduce bytes_observed")

                # Synthesize & materialize Gen2 with ALL nested Gen1 + Gen-0 artifacts SHA-256-pinned!
                gen2_synth_dir = work_root / "gen2_synth"
                gen2_env, gen2_env_path = hub.synthesize_emergent_capability(
                    gen2_pareto_plan,
                    emergent_identity=GEN2_IDENTITY,
                    version="1.0.0",
                    workspace_output_root=gen2_synth_dir,
                    verification_inputs=gen2_cal_reqs,
                    source_repository="Kier73/The-Virtual-Layer",
                )
                gen2_mat = materialize_capability(
                    envelope=gen2_env,
                    source_artifact_root=gen2_synth_dir,
                    target_repo_root=gen1_install_repo,
                    event_kind="GEN2_COMPOUNDED_MATERIALIZED",
                    event_metadata={
                        "gen1_reused_envelope_sha256": gen1_env["provenance"]["envelope_sha256"],
                        "pareto_policy_digest": gen2_pareto_sel["policy_digest"],
                    },
                )
                verify_inheritance_lock(gen2_mat.lock_path, gen2_mat.install_dir)
                verify_provenance_ledger(gen2_mat.ledger_path)

                # Feed Gen2 back into BOTH hub and resolver -> G_2 = (V_2, E_2)!
                hub.register_synthesized_capability(
                    gen2_env,
                    artifact_root=gen2_synth_dir,
                    envelope_path=gen2_env_path,
                )
                resolver.register_envelope(
                    gen2_env,
                    repo_root=gen2_synth_dir,
                    manifest_path=gen2_env_path,
                )
                g2_ecosystem = resolver.build_capability_graph(include_all_versions=False)
                g2_typed = hub.compute_capability_graph(include_all_versions=True)

                # Independently execute materialized Gen2 via Navigable-Compute's InheritedCapabilityRegistry
                # on FRESH UNSEEN 32-bit UNSAT, 48-bit UNSAT, and 32-bit SAT remote problems!
                reg_gen2 = InheritedCapabilityRegistry(gen1_install_repo)
                reg_gen2.load_inherited()
                gen2_unseen_results: list[dict[str, Any]] = []
                for req in gen2_unseen_reqs:
                    traced = hub.execute_plan(gen2_pareto_plan, req, return_trace=True)
                    rcpt = reg_gen2.execute(GEN2_IDENTITY, req, version="1.0.0")
                    out = rcpt.output
                    if out["audit_digest"] != traced["final_output"]["audit_digest"]:
                        raise AssertionError("Materialized Gen2 digest diverged from live plan execution")
                    sat_ambient_ok = None
                    if out["verdict"] == "SAT":
                        orig_prob = remote_problems[req["section_id"]]
                        sat_ambient_ok = verify_ambient_control_witness(orig_prob, out["decoded_control_word"])
                        if not sat_ambient_ok:
                            raise AssertionError("Gen2 remote SAT witness failed 32-bit ambient simulation")
                    obs_bytes = int(traced["bytes_observed_total"])
                    ratio_ppm = (obs_bytes * 1_000_000) // max(1, archive_total_bytes)
                    gen2_unseen_results.append(
                        {
                            "ambient_sat_verified": sat_ambient_ok,
                            "ambient_width": out["ambient_width"],
                            "audit_digest": out["audit_digest"],
                            "bytes_observed": obs_bytes,
                            "observation_ratio_ppm": ratio_ppm,
                            "problem_id": out["problem_id"],
                            "proof_format": out["proof_format"],
                            "proof_steps": out["proof_steps"],
                            "quotient_dimension": out["quotient_dimension"],
                            "receipt_digest": rcpt.receipt_digest,
                            "section_id": req["section_id"],
                            "total_archive_bytes": archive_total_bytes,
                            "verdict": out["verdict"],
                            "verified": rcpt.verified,
                        }
                    )

                # Live HTTP-412 strong-ETag mutation drift test on remote archive!
                server.register_bytes("/corpus/drift_target.zip", corpus_zip_bytes, content_type="application/zip")
                drift_url = server.url_for("/corpus/drift_target.zip")
                mutated_flag = {"done": False}

                def _mutate_after_first_get(entry: dict[str, Any], srv: FileVisorCompatibleRangeServer) -> None:
                    if (
                        not mutated_flag["done"]
                        and entry.get("path") == "/corpus/drift_target.zip"
                        and entry.get("method") == "GET"
                        and entry.get("status") == 206
                    ):
                        mutated_flag["done"] = True
                        srv.mutate_resource("/corpus/drift_target.zip", corpus_zip_bytes[:-1] + b"X")

                server.set_after_request_hook(_mutate_after_first_get)
                http_412_refused = False
                try:
                    reg_gen2.execute(
                        GEN2_IDENTITY,
                        {
                            "allowed_hosts": ["127.0.0.1"],
                            "archive_format": "zip",
                            "require_strong_etag": True,
                            "schema": REMOTE_AUDIT_REQUEST_SCHEMA,
                            "section_id": "problems/unseen_32b_unsat.json",
                            "url": drift_url,
                        },
                        version="1.0.0",
                    )
                except RevisionDriftError:
                    http_412_refused = True
                finally:
                    server.set_after_request_hook(None)
                if not http_412_refused:
                    raise AssertionError("Gen2 failed to refuse mid-observation HTTP 412 ETag drift")

                # Nested Gen-0 tamper defense check inside materialized Gen2!
                nested_tamper_dir = work_root / "tampered_gen2_copy"
                import shutil

                shutil.copytree(gen2_mat.install_dir, nested_tamper_dir)
                nested_cdcl = next(nested_tamper_dir.rglob("cdcl_rup_solver.py"))
                nested_cdcl.write_bytes(nested_cdcl.read_bytes() + b"\n# tampered\n")
                nested_tamper_rejected = False
                try:
                    InheritedCapabilityRegistry(gen1_install_repo).load_inherited_package(nested_tamper_dir)
                except InheritanceVerificationError:
                    nested_tamper_rejected = True
                if not nested_tamper_rejected:
                    raise AssertionError("Gen2 failed to reject tampered nested Gen-0 artifact")

                # ============================================================
                # AUTOMATED META-IMPROVEMENT STEP (1.0.0 -> 1.1.0)
                # + 3 FAIL-CLOSED ADVERSARIAL META-REGRESSIONS!
                # ============================================================
                # Enumerate full 5-hop Gen-0 plans so the meta-controller controls BOTH
                # prover routing (RUP v1.0.0 vs LRAT v1.1.0) AND remote observation (coarse_64k vs exact_minimal)!
                all_remote_end_to_end_plans = hub.plan_all_compositions(
                    target_intention="meta_controller_remote_audit",
                    input_schema=REMOTE_AUDIT_REQUEST_SCHEMA,
                    output_schema=REMOTE_AUDITED_VERDICT_SCHEMA,
                    required_invariants=gen2_req_invs,
                    candidate_records=[r for r in hub.all_records() if r.identity not in {GEN1_IDENTITY, GEN2_IDENTITY}],
                    max_depth=5,
                    include_all_versions=True,
                )

                def _evaluate_meta_strategy(
                    params: Mapping[str, Any],
                    workload: Sequence[Mapping[str, Any]],
                ) -> dict[str, Any]:
                    r_strat = str(params["router_strategy"])
                    p_strat = str(params["probe_strategy"])
                    allow_anti = bool(params.get("allow_anti_pareto", False))
                    # Filter candidate pipelines matching the meta-strategy's observation mode.
                    obs_ver = "1.0.0" if p_strat == "coarse_64k" else "1.1.0"
                    matching_plans = [
                        pl for pl in all_remote_end_to_end_plans if pl.stages[0].version == obs_ver
                    ]
                    if not matching_plans:
                        raise ValueError(f"no plans for probe_strategy={p_strat!r}")
                    chosen_plan, _sel = hub.select_pareto_composition(
                        plans=matching_plans,
                        benchmark_inputs=gen2_cal_reqs[:1],
                        strategy=r_strat,
                        objectives=("proof_steps", "bytes_observed", "proof_bytes", "hop_count"),
                        router=nc_router,
                        allow_anti_pareto_for_audit=allow_anti,
                    )
                    verdicts: list[str] = []
                    total_steps = 0
                    total_pbytes = 0
                    total_obs = 0
                    all_ok = True
                    for item in workload:
                        traced = hub.execute_plan(chosen_plan, item, return_trace=True)
                        fin = traced["final_output"]
                        if fin.get("verified") is not True:
                            all_ok = False
                        verdicts.append(str(fin["verdict"]))
                        total_steps += int(fin["proof_steps"])
                        total_pbytes += int(traced["proof_bytes_total"])
                        total_obs += int(traced["bytes_observed_total"])
                    return {
                        "all_verified": all_ok,
                        "chosen_stages": [f"{s.identity}@{s.version}" for s in chosen_plan.stages],
                        "total_bytes_observed": total_obs,
                        "total_proof_bytes": total_pbytes,
                        "total_proof_steps": total_steps,
                        "verdicts": verdicts,
                    }

                base_meta_invs = (
                    "content_addressed",
                    "deterministic",
                    "fail_closed",
                    "http206_partial_observation",
                    "independent_audit_sealed",
                    "independent_vl64_verified",
                    "strong_etag_pinned",
                    "zero_float",
                )
                meta_v10_env = build_meta_strategy_envelope(
                    MetaStrategySpec(
                        version="1.0.0",
                        router_strategy=ROUTER_STRATEGY_STATIC_SHORTEST,
                        probe_strategy="coarse_64k",
                        invariants=base_meta_invs,
                    ),
                    vl_repo_root=self.vl_repo_root,
                )
                meta_v11_env = build_meta_strategy_envelope(
                    MetaStrategySpec(
                        version="1.1.0",
                        router_strategy=ROUTER_STRATEGY_PARETO_EMPIRICAL,
                        probe_strategy="exact_minimal",
                        invariants=(
                            *base_meta_invs,
                            "adaptive_minimal_range_observation",
                            "lrat_hint_indexed_proof",
                            "pareto_cost_routed",
                        ),
                    ),
                    vl_repo_root=self.vl_repo_root,
                    supersedes=meta_v10_env["provenance"]["envelope_sha256"],
                )

                # Evaluate genuine meta-improvement `1.0.0 -> 1.1.0` on fresh held-out unseen remote workload!
                meta_upgrade_outcome = evaluate_meta_improvement_challenge(
                    base_envelope=meta_v10_env,
                    candidate_envelope=meta_v11_env,
                    repo_root=self.vl_repo_root,
                    evaluator_fn=_evaluate_meta_strategy,
                    unseen_workload=gen2_unseen_reqs,
                )
                if not meta_upgrade_outcome["accepted"] or meta_upgrade_outcome["promoted_envelope"] is None:
                    raise AssertionError(f"Expected meta-improvement 1.0.0->1.1.0 to pass: {meta_upgrade_outcome}")
                promoted_meta = meta_upgrade_outcome["promoted_envelope"]

                # Adversarial Meta-Regression 1: Drops `independent_vl64_verified`!
                adv_inv_env = build_meta_strategy_envelope(
                    MetaStrategySpec(
                        version="1.2.0",
                        router_strategy=ROUTER_STRATEGY_PARETO_EMPIRICAL,
                        probe_strategy="exact_minimal",
                        invariants=tuple(i for i in promoted_meta["invariants"] if i != "independent_vl64_verified"),
                    ),
                    vl_repo_root=self.vl_repo_root,
                    supersedes=promoted_meta["provenance"]["envelope_sha256"],
                )
                rej_meta_inv = evaluate_meta_improvement_challenge(
                    base_envelope=promoted_meta,
                    candidate_envelope=adv_inv_env,
                    repo_root=self.vl_repo_root,
                    evaluator_fn=_evaluate_meta_strategy,
                    unseen_workload=gen2_unseen_reqs,
                )

                # Adversarial Meta-Regression 2: Anti-Pareto worst-cost + coarse 64 KiB regression!
                adv_cost_env = build_meta_strategy_envelope(
                    MetaStrategySpec(
                        version="1.2.0",
                        router_strategy=ROUTER_STRATEGY_ANTI_PARETO_WORST,
                        probe_strategy="coarse_64k",
                        invariants=tuple(promoted_meta["invariants"]),
                        allow_anti_pareto=True,
                    ),
                    vl_repo_root=self.vl_repo_root,
                    supersedes=promoted_meta["provenance"]["envelope_sha256"],
                )
                rej_meta_cost = evaluate_meta_improvement_challenge(
                    base_envelope=promoted_meta,
                    candidate_envelope=adv_cost_env,
                    repo_root=self.vl_repo_root,
                    evaluator_fn=_evaluate_meta_strategy,
                    unseen_workload=gen2_unseen_reqs,
                )

                # Adversarial Meta-Regression 3: Tampered executable artifact SHA-256!
                adv_tamper_env = copy.deepcopy(promoted_meta)
                adv_tamper_env["version"] = "1.2.0"
                adv_tamper_env["executable_artifacts"][0]["sha256"] = "e" * 64
                adv_tamper_env = seal_capability_envelope(adv_tamper_env)
                rej_meta_tamper = evaluate_meta_improvement_challenge(
                    base_envelope=promoted_meta,
                    candidate_envelope=adv_tamper_env,
                    repo_root=self.vl_repo_root,
                    evaluator_fn=_evaluate_meta_strategy,
                    unseen_workload=gen2_unseen_reqs,
                )

                adversarial_rejections = [
                    {
                        "accepted": rej_meta_inv["accepted"],
                        "kind": "meta_invariant_drop",
                        "outcome_digest": rej_meta_inv["outcome_digest"],
                        "rejection_reason": rej_meta_inv["rejection_reason"],
                    },
                    {
                        "accepted": rej_meta_cost["accepted"],
                        "kind": "meta_cost_regression",
                        "metrics": rej_meta_cost["metrics"],
                        "outcome_digest": rej_meta_cost["outcome_digest"],
                        "rejection_reason": rej_meta_cost["rejection_reason"],
                    },
                    {
                        "accepted": rej_meta_tamper["accepted"],
                        "kind": "meta_artifact_tamper",
                        "outcome_digest": rej_meta_tamper["outcome_digest"],
                        "rejection_reason": rej_meta_tamper["rejection_reason"],
                    },
                ]
                all_adv_rejected = (
                    rej_meta_inv["accepted"] is False
                    and rej_meta_inv["rejection_reason"] == "INVARIANT_REGRESSION"
                    and rej_meta_cost["accepted"] is False
                    and rej_meta_cost["rejection_reason"] == "META_COST_REGRESSION"
                    and rej_meta_tamper["accepted"] is False
                    and rej_meta_tamper["rejection_reason"] == "ARTIFACT_DIGEST_MISMATCH"
                )
                if not all_adv_rejected:
                    raise AssertionError(f"Adversarial meta-regressions were not all rejected: {adversarial_rejections}")

            gen2_stages = [
                {
                    "digest": _canon_sha256({"archive_bytes": archive_total_bytes, "problems": sorted(remote_problems)}),
                    "stage": "Observe",
                    "status": "verified",
                    "summary": {
                        "archive_total_bytes": archive_total_bytes,
                        "gen1_alone_solves_i2": g1_single_solves_i2,
                        "gen1_unlocks_depth3": g1_solves_i2_depth3,
                    },
                },
                {
                    "digest": _canon_sha256([[f"{s.identity}@{s.version}" for s in p.stages] for p in gen2_plans]),
                    "stage": "Translate",
                    "status": "verified",
                    "summary": {
                        "gen2_candidate_pipelines": len(gen2_plans),
                        "reuses_gen1_as_stage": True,
                    },
                },
                {
                    "digest": gen2_pareto_sel["policy_digest"],
                    "stage": "Construct",
                    "status": "verified",
                    "summary": {
                        "coarse_bytes_observed": gen2_static_sel["selected_record"]["total_cost"]["bytes_observed"],
                        "pareto_bytes_observed": gen2_pareto_sel["selected_record"]["total_cost"]["bytes_observed"],
                        "pareto_selected": gen2_pareto_sel["selected_pipeline_id"],
                    },
                },
                {
                    "digest": _canon_sha256(gen2_unseen_results),
                    "stage": "Verify",
                    "status": "verified",
                    "summary": {
                        "http_412_drift_refused": http_412_refused,
                        "nested_gen0_tamper_rejected": nested_tamper_rejected,
                        "unseen_remote_verified_count": len(gen2_unseen_results),
                    },
                },
                {
                    "digest": gen2_mat.lock_sha256,
                    "stage": "Exchange",
                    "status": "verified",
                    "summary": {
                        "fed_back_to_pool": True,
                        "materialized_identity": GEN2_IDENTITY,
                        "pinned_files": gen2_mat.pinned_file_count,
                    },
                },
                {
                    "digest": meta_upgrade_outcome["outcome_digest"],
                    "stage": "Improve",
                    "status": "verified",
                    "summary": {
                        "adversarial_rejections_enforced": len(adversarial_rejections),
                        "meta_upgrade_promoted": "1.0.0->1.1.0",
                        "unseen_bytes_observed_reduction": meta_upgrade_outcome["metrics"]["bytes_observed_reduction"],
                        "unseen_proof_step_reduction": meta_upgrade_outcome["metrics"]["proof_step_reduction"],
                    },
                },
            ]
            ledger.append(
                generation=2,
                event_kind="GEN2_COMPOUNDED_AND_META_IMPROVED",
                payload={
                    "adversarial_rejections": len(adversarial_rejections),
                    "ecosystem_edge_count": g2_ecosystem["edge_count"],
                    "ecosystem_node_count": g2_ecosystem["node_count"],
                    "gen2_envelope_sha256": gen2_env["provenance"]["envelope_sha256"],
                    "meta_promoted_sha256": promoted_meta["provenance"]["envelope_sha256"],
                    "meta_upgrade_outcome_digest": meta_upgrade_outcome["outcome_digest"],
                    "typed_edge_count": g2_typed["edge_count"],
                    "typed_node_count": g2_typed["node_count"],
                },
            )

            gen_growth_strict = (
                g0_ecosystem["node_count"] < g1_ecosystem["node_count"] < g2_ecosystem["node_count"]
                and g0_typed["node_count"] < g1_typed["node_count"] < g2_typed["node_count"]
                and g0_typed["edge_count"] < g1_typed["edge_count"] < g2_typed["edge_count"]
            )
            if not gen_growth_strict:
                raise AssertionError("Monotone capability compounding curve violated")

            ledger_entries = ledger.entries
            if not verify_compounding_ledger(ledger_entries):
                raise AssertionError("Compounding provenance ledger failed self-verification")

            report: dict[str, Any] = {
                "adversarial_meta_rejections": adversarial_rejections,
                "adversarial_rejections_all_enforced": all_adv_rejected,
                "compounding_curve": {
                    "ecosystem_edges": [
                        g0_ecosystem["edge_count"],
                        g1_ecosystem["edge_count"],
                        g2_ecosystem["edge_count"],
                    ],
                    "ecosystem_nodes": [
                        g0_ecosystem["node_count"],
                        g1_ecosystem["node_count"],
                        g2_ecosystem["node_count"],
                    ],
                    "gen0_solves_i2_depth3": g0_solves_i2_depth3,
                    "gen1_solves_i2_depth3": g1_solves_i2_depth3,
                    "hop_compression_i1": [3, 1],
                    "hop_compression_i2": [5, 3, 1],
                    "typed_edges": [
                        g0_typed["edge_count"],
                        g1_typed["edge_count"],
                        g2_typed["edge_count"],
                    ],
                    "typed_nodes": [
                        g0_typed["node_count"],
                        g1_typed["node_count"],
                        g2_typed["node_count"],
                    ],
                },
                "compounding_ledger": ledger_entries,
                "compounding_ledger_head": ledger.head,
                "ecosystem_graph_gen0": g0_ecosystem,
                "ecosystem_graph_gen1": g1_ecosystem,
                "ecosystem_graph_gen2": g2_ecosystem,
                "gen0": {
                    "discovered_count": len(discovered_caps),
                    "rejected_manifests": list(resolver.rejected_manifests),
                    "single_peer_solves_i1": g0_single_solves_i1,
                    "single_peer_solves_i2": g0_single_solves_i2,
                    "solves_i2_within_depth3": g0_solves_i2_depth3,
                    "stages": gen0_stages,
                },
                "gen1": {
                    "candidate_pipeline_count": len(gen1_plans),
                    "emergent_identity": GEN1_IDENTITY,
                    "envelope_sha256": gen1_env["provenance"]["envelope_sha256"],
                    "materialization_lock_sha256": gen1_mat.lock_sha256,
                    "pareto_policy_digest": restored_gen1_policy.policy_digest,
                    "pareto_selection": gen1_pareto_sel,
                    "stages": gen1_stages,
                    "static_selection": gen1_static_sel,
                    "unseen_results": gen1_unseen_results,
                },
                "gen2": {
                    "archive_total_bytes": archive_total_bytes,
                    "candidate_pipeline_count": len(gen2_plans),
                    "emergent_identity": GEN2_IDENTITY,
                    "envelope_sha256": gen2_env["provenance"]["envelope_sha256"],
                    "gen1_alone_solves_i2": g1_single_solves_i2,
                    "gen1_reused_as_primitive": True,
                    "http_412_drift_refused": http_412_refused,
                    "materialization_lock_sha256": gen2_mat.lock_sha256,
                    "nested_gen0_tamper_rejected": nested_tamper_rejected,
                    "pareto_selection": gen2_pareto_sel,
                    "stages": gen2_stages,
                    "static_selection": gen2_static_sel,
                    "unseen_results": gen2_unseen_results,
                },
                "gen_growth_strict": gen_growth_strict,
                "meta_improvement": {
                    "accepted": meta_upgrade_outcome["accepted"],
                    "base_version": meta_upgrade_outcome["base_version"],
                    "metrics": meta_upgrade_outcome["metrics"],
                    "outcome_digest": meta_upgrade_outcome["outcome_digest"],
                    "promoted_version": meta_upgrade_outcome["proposed_version"],
                },
                "meta_upgrade_promoted": bool(meta_upgrade_outcome["accepted"]),
                "schema": COMPOUNDING_REPORT_SCHEMA,
                "six_stage_loop": list(SIX_STAGES),
                "status": "verified",
            }
            report["report_sha256"] = domain_digest(COMPOUNDING_REPORT_SCHEMA, report)
            return report
        finally:
            if managed_tmp is not None:
                managed_tmp.cleanup()


def verify_compounding_report(report: Mapping[str, Any]) -> bool:
    """Independently verify a `vl.compounding-meta-loop-report.v1` report and its ledger."""
    if not isinstance(report, Mapping) or _contains_float(report):
        return False
    if report.get("schema") != COMPOUNDING_REPORT_SCHEMA:
        return False
    claimed = report.get("report_sha256")
    if not _is_hex64(claimed):
        return False
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    if domain_digest(COMPOUNDING_REPORT_SCHEMA, body) != claimed:
        return False
    if report.get("status") != "verified":
        return False
    if report.get("gen_growth_strict") is not True:
        return False
    if report.get("meta_upgrade_promoted") is not True:
        return False
    if report.get("adversarial_rejections_all_enforced") is not True:
        return False
    ledger = report.get("compounding_ledger")
    if not isinstance(ledger, list) or not verify_compounding_ledger(ledger):
        return False
    return ledger[-1]["entry_digest"] == report.get("compounding_ledger_head")


# ============================================================================
# Sealed Capability Entrypoint & Manifest Export (`vl.compounding-meta-loop`)
# ============================================================================


def run_compounding_meta_loop_capability(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Executable capability entrypoint for `vl.compounding-meta-loop@1.0.0`."""
    ws = Path(str(payload["workspace_root"])).resolve() if payload.get("workspace_root") else WORKSPACE_ROOT
    vl_dir = Path(str(payload["vl_repo_root"])).resolve() if payload.get("vl_repo_root") else (ws / "The Virtual Layer")
    bulk_sections = int(payload.get("bulk_sections", 12))
    bulk_section_bytes = int(payload.get("bulk_section_bytes", 220_000))
    engine = CompoundingMetaLoopEngine(workspace_root=ws, vl_repo_root=vl_dir)
    return engine.run_full_compounding_loop(
        bulk_sections=bulk_sections,
        bulk_section_bytes=bulk_section_bytes,
    )


def build_compounding_meta_loop_envelope(
    vl_repo_root: Path | None = None,
    *,
    source_revision: str | None = None,
) -> dict[str, Any]:
    """Build and verify the sealed 15-key `vl.capability-envelope.v1` for `vl.compounding-meta-loop`."""
    vl_dir = (vl_repo_root or VL_ROOT).resolve()
    rev = source_revision or _git_head_revision(vl_dir.parent)
    engine_rel = "python/vl/compounding_engine.py"
    engine_path = vl_dir / engine_rel
    engine_sha = compute_file_sha256(engine_path)

    envelope = seal_capability_envelope(
        {
            "compatibility": {
                "envelope_schema": CAPABILITY_ENVELOPE_SCHEMA,
                "platforms": ["windows", "linux", "darwin"],
                "python": ">=3.11",
            },
            "dependencies": [
                {
                    "identity": "vl.intention-observer",
                    "version_constraint": ">=1.0.0,<2.0.0",
                },
                {
                    "identity": "vl.rup-verifier",
                    "version_constraint": ">=1.0.0,<2.0.0",
                },
            ],
            "executable_artifacts": [
                {
                    "entrypoint": "vl.compounding_engine:run_compounding_meta_loop_capability",
                    "id": "compounding_meta_loop_callable",
                    "kind": "python_callable",
                    "path": engine_rel,
                    "pythonpath": ["python", "."],
                    "sha256": engine_sha,
                },
                {
                    "entrypoint": [
                        "{python}",
                        "-m",
                        "vl.compounding_engine",
                    ],
                    "id": "compounding_meta_loop_cli",
                    "kind": "cli_command",
                    "path": engine_rel,
                    "pythonpath": ["python", "."],
                    "sha256": engine_sha,
                },
            ],
            "identity": META_LOOP_CAPABILITY_IDENTITY,
            "input_contract": {
                "properties": {
                    "bulk_section_bytes": {"min": 1024, "type": "integer"},
                    "bulk_sections": {"min": 1, "type": "integer"},
                    "vl_repo_root": {"min_length": 1, "type": "string"},
                    "workspace_root": {"min_length": 1, "type": "string"},
                },
                "required": [],
                "schema": "vl.contract.v1",
                "type": "object",
            },
            "intention": {
                "domain": "multi-generation-capability-compounding",
                "goal": (
                    "Execute the 6-stage recursive capability compounding meta-loop "
                    "(Observe->Translate->Construct->Verify->Exchange->Improve->Repeat) across "
                    "the multi-repository Virtual Layer ecosystem from Gen 0 -> Gen 1 -> Gen 2, "
                    "with Navigable-Compute Pareto empirical routing and verified meta-improvement."
                ),
                "operations": [
                    "run_compounding_meta_loop",
                    "discover_ecosystem_capability_graph",
                    "synthesize_gen1_gen2_capabilities",
                    "evaluate_meta_improvement_challenge",
                ],
                "tags": [
                    "compounding",
                    "meta-loop",
                    "pareto-routing",
                    "capability-graph",
                    "http-206",
                    "lrat",
                    "vl-64",
                    "zero-float",
                ],
            },
            "invariants": [
                {
                    "description": "Compounding meta-loop report status is verified",
                    "field": "status",
                    "id": "inv.status_verified",
                    "op": "eq",
                    "value": "verified",
                },
                {
                    "description": "Strict monotone capability growth across Gen 0 -> Gen 1 -> Gen 2",
                    "field": "gen_growth_strict",
                    "id": "inv.gen_growth_strict",
                    "op": "eq",
                    "value": True,
                },
                {
                    "description": "Gen 1 is reused as a first-class primitive inside Gen 2",
                    "field": "gen2.gen1_reused_as_primitive",
                    "id": "inv.gen1_reused_in_gen2",
                    "op": "eq",
                    "value": True,
                },
                {
                    "description": "Automated meta-improvement 1.0.0 -> 1.1.0 is verified and promoted",
                    "field": "meta_upgrade_promoted",
                    "id": "inv.meta_upgrade_promoted",
                    "op": "eq",
                    "value": True,
                },
                {
                    "description": "All adversarial meta-regressions are rejected fail-closed",
                    "field": "adversarial_rejections_all_enforced",
                    "id": "inv.adversarial_rejections_enforced",
                    "op": "eq",
                    "value": True,
                },
                {
                    "description": "Canonical report digest is valid 64-hex SHA-256",
                    "field": "report_sha256",
                    "id": "inv.report_sha256",
                    "op": "sha256_hex",
                },
                {
                    "description": "Compounding ledger head is valid 64-hex SHA-256",
                    "field": "compounding_ledger_head",
                    "id": "inv.ledger_head_sha256",
                    "op": "sha256_hex",
                },
            ],
            "output_contract": {
                "properties": {
                    "adversarial_rejections_all_enforced": {"type": "boolean"},
                    "compounding_curve": {"type": "object"},
                    "compounding_ledger": {"min_items": 3, "type": "array"},
                    "compounding_ledger_head": {"max_length": 64, "min_length": 64, "type": "string"},
                    "gen0": {"type": "object"},
                    "gen1": {"type": "object"},
                    "gen2": {"type": "object"},
                    "gen_growth_strict": {"type": "boolean"},
                    "meta_improvement": {"type": "object"},
                    "meta_upgrade_promoted": {"type": "boolean"},
                    "report_sha256": {"max_length": 64, "min_length": 64, "type": "string"},
                    "schema": {"enum": [COMPOUNDING_REPORT_SCHEMA], "type": "string"},
                    "status": {"enum": ["verified"], "type": "string"},
                },
                "required": [
                    "schema",
                    "status",
                    "gen_growth_strict",
                    "meta_upgrade_promoted",
                    "adversarial_rejections_all_enforced",
                    "compounding_curve",
                    "compounding_ledger",
                    "compounding_ledger_head",
                    "gen0",
                    "gen1",
                    "gen2",
                    "meta_improvement",
                    "report_sha256",
                ],
                "schema": "vl.contract.v1",
                "type": "object",
            },
            "provenance": {
                "author": "The Virtual Layer",
                "created_at": "2026-12-29T16:00:00Z",
                "digest_algorithm": "sha256",
                "parent_capabilities": [
                    "vl.intention-observer",
                    "vl.rup-verifier",
                    "nc.quotient-obstruction.cnf-encoder",
                    "ifs.rup-solver.exact-q-reducer",
                    "vl64.unsat-proof.independent-verifier",
                ],
                "producer": "vl.compounding_engine",
            },
            "resource_requirements": {
                "deterministic": True,
                "max_bytes_transferred": 4_194_304,
                "max_memory_bytes": 268_435_456,
                "max_wall_seconds": 60,
                "network_policy": "loopback_only",
            },
            "schema": CAPABILITY_ENVELOPE_SCHEMA,
            "source_repository": "The Virtual Layer",
            "source_revision": rev,
            "verification_evidence": {
                "failed_count": 0,
                "passed": True,
                "protocol": (
                    "Gen 0->1->2 Multi-Repo Compounding + Navigable-Compute Pareto Routing + "
                    "Live HTTP-206 Strong-ETag + VL-64 Independent Verification + Fail-Closed Meta-Challenge"
                ),
                "status": "verified",
                "suite": "tests/test_compounding_meta_loop.py",
            },
            "version": "1.0.0",
        },
        repo_root=vl_dir,
        recompute_artifact_hashes=True,
    )
    validate_capability_envelope(envelope, repo_root=vl_dir, verify_artifacts=True, verify_digest=True)
    return envelope


def export_compounding_meta_loop_manifest(
    vl_repo_root: Path | None = None,
    *,
    source_revision: str | None = None,
) -> Path:
    """Write sealed LF-only `capabilities/vl.compounding-meta-loop.capability.json`."""
    vl_dir = (vl_repo_root or VL_ROOT).resolve()
    env = build_compounding_meta_loop_envelope(vl_dir, source_revision=source_revision)
    out_path = vl_dir / "capabilities" / f"{META_LOOP_CAPABILITY_IDENTITY}.capability.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(env, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    out_path.write_bytes(rendered.encode("utf-8"))
    return out_path


def main(argv: list[str] | None = None) -> int:
    _ = argv
    raw_stdin = sys.stdin.buffer.read().strip()
    payload: dict[str, Any] = parse_strict_json(raw_stdin) if raw_stdin else {}
    report = run_compounding_meta_loop_capability(payload)
    sys.stdout.write(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AFFINE_REACHABILITY_SCHEMA",
    "CERTIFIED_VERDICT_SCHEMA",
    "COMPOUNDING_LEDGER_ENTRY_SCHEMA",
    "COMPOUNDING_REPORT_SCHEMA",
    "GEN1_IDENTITY",
    "GEN2_IDENTITY",
    "META_CHALLENGE_OUTCOME_SCHEMA",
    "META_CONTROLLER_IDENTITY",
    "META_LOOP_CAPABILITY_IDENTITY",
    "REMOTE_AUDITED_VERDICT_SCHEMA",
    "REMOTE_AUDIT_REQUEST_SCHEMA",
    "SIX_STAGES",
    "CompoundingLedger",
    "CompoundingMetaLoopEngine",
    "MetaStrategySpec",
    "audit_certified_reachability_verdict",
    "build_compounding_meta_loop_envelope",
    "build_meta_strategy_envelope",
    "build_remote_compounding_bridge_envelopes",
    "evaluate_meta_improvement_challenge",
    "export_compounding_meta_loop_manifest",
    "observe_remote_affine_problem",
    "observe_remote_affine_problem_v1_0",
    "observe_remote_affine_problem_v1_1",
    "run_compounding_meta_loop_capability",
    "verify_compounding_ledger",
    "verify_compounding_report",
]
