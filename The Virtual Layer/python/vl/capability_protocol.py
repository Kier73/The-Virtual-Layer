r"""Unified Capability Protocol & Cross-Repo Resolver (`vl.capability_protocol`).

Implements the canonical `vl.capability-envelope.v1` schema, deterministic canonical
JSON serialization, exact round-trip SHA-256 sealing/verification, strict fail-closed
validation, topological dependency DAG resolution, host resource/compatibility gating,
and provenance-sealed cross-repository capability execution.

Governing Protocol Equations:
1. **Canonical Envelope Domain ($\mathcal{E}$):**
   $$K_{\text{req}} = \{\texttt{schema}\} \cup K_{14}, \qquad |K_{14}| = 14, \qquad
     \mathcal{E}[\texttt{schema}] = \texttt{"vl.capability-envelope.v1"}.$$
2. **Round-Trip Envelope Digest ($\mathcal{H}(\mathcal{E})$):**
   $$d(\mathcal{E}) = \operatorname{SHA256}\!\bigl(\operatorname{canon\_bytes}(\pi_{\setminus \texttt{envelope\_sha256}}(\mathcal{E}))\bigr),$$
   $$\operatorname{valid\_digest}(\mathcal{E}) \iff \mathcal{E}[\texttt{provenance}][\texttt{envelope\_sha256}] = d(\mathcal{E}).$$
3. **Fail-Closed Artifact Integrity:**
   $$\forall a \in \mathcal{E}[\texttt{executable\_artifacts}]:\quad
     \operatorname{resolve}(R, a.\texttt{path}) \subseteq R \;\land\;
     \operatorname{SHA256}\!\bigl(\operatorname{bytes}(R / a.\texttt{path})\bigr) = a.\texttt{sha256}.$$
4. **Acyclic Dependency Resolution ($G = (V, E)$):**
   $$(u \to v) \in E \iff v \in \operatorname{deps}(u), \qquad
     \operatorname{DAG}(G) \;\land\; \forall (u \to v) \in E:\; \operatorname{ver}(v) \models c_{u \to v}.$$
5. **Provenance-Sealed Execution Receipt ($\mathcal{R}$):**
   $$\mathcal{R}.\texttt{receipt\_sha256} = \operatorname{domain\_digest}\!\bigl(
     \texttt{"vl.capability-execution-receipt.v1"},\; \mathcal{R}_{\setminus \texttt{receipt\_sha256}}\bigr).$$
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import importlib
import importlib.util
import math
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vl.canonical import (
    CanonicalError,
    canonical_bytes,
    domain_digest,
    parse_strict_json,
    sha256_hex,
)

CAPABILITY_ENVELOPE_SCHEMA: str = "vl.capability-envelope.v1"
CAPABILITY_EXECUTION_RECEIPT_SCHEMA: str = "vl.capability-execution-receipt.v1"
CONTRACT_SCHEMA_DEFAULT: str = "vl.contract.v1"

REQUIRED_CAPABILITY_FIELDS: tuple[str, ...] = (
    "identity",
    "version",
    "source_repository",
    "source_revision",
    "intention",
    "input_contract",
    "output_contract",
    "invariants",
    "dependencies",
    "executable_artifacts",
    "verification_evidence",
    "resource_requirements",
    "compatibility",
    "provenance",
)

REQUIRED_TOP_LEVEL_KEYS: frozenset[str] = frozenset({"schema", *REQUIRED_CAPABILITY_FIELDS})

VALID_ARTIFACT_KINDS: frozenset[str] = frozenset(
    {
        "python_callable",
        "python_module",
        "cli_command",
        "wasm_module",
        "shared_library",
        "lean_module",
        "data_artifact",
    }
)

VALID_NETWORK_POLICIES: frozenset[str] = frozenset(
    {
        "none",
        "loopback_only",
        "allowlisted_http_range",
        "allowlisted_https_range",
        "allowlisted_network",
    }
)

VALID_CONTRACT_TYPES: frozenset[str] = frozenset(
    {"object", "array", "string", "integer", "number", "boolean", "null", "any"}
)

VALID_INVARIANT_OPS: frozenset[str] = frozenset(
    {
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "in",
        "contains",
        "non_empty",
        "type_is",
        "sha256_hex",
        "field_lt_field",
        "field_le_field",
        "field_eq_field",
        "field_gt_field",
        "field_ge_field",
    }
)

_IDENTITY_RE = re.compile(r"\A[a-z0-9][a-z0-9._-]{1,127}\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_SEMVER_RE = re.compile(
    r"\A(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?\Z"
)
_CONSTRAINT_CLAUSE_RE = re.compile(
    r"\A(\*|==|!=|>=|<=|>|<|\^|~)?\s*([0-9]+(?:\.[0-9]+){0,2}(?:-[0-9A-Za-z.-]+)?)\Z"
)
_CALLABLE_ENTRYPOINT_RE = re.compile(
    r"\A([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*):([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\Z"
)
_NETWORK_RANK: dict[str, int] = {
    "none": 0,
    "loopback_only": 1,
    "allowlisted_http_range": 2,
    "allowlisted_https_range": 2,
    "allowlisted_network": 3,
}


# ============================================================================
# Typed Fail-Closed Exceptions
# ============================================================================


class CapabilityProtocolError(ValueError):
    """Base error for all `vl.capability-envelope.v1` protocol violations."""


class CapabilityValidationError(CapabilityProtocolError):
    """Raised when an envelope fails structural, digest, or semantic validation."""


class CapabilityDigestError(CapabilityValidationError):
    """Raised when `provenance.envelope_sha256` does not match canonical bytes."""


class CapabilityArtifactError(CapabilityValidationError):
    """Raised when an executable artifact is missing, escapes repo root, or fails SHA-256."""


class CapabilityDependencyError(CapabilityProtocolError):
    """Raised when a required dependency is missing or unresolvable."""


class CapabilityCycleError(CapabilityDependencyError):
    """Raised when a dependency cycle is detected in the capability DAG."""


class CapabilityCompatibilityError(CapabilityProtocolError):
    """Raised when version constraints or host compatibility checks fail."""


class CapabilityResourceError(CapabilityProtocolError):
    """Raised when resource requirements exceed the host runtime profile."""


class CapabilityContractError(CapabilityProtocolError):
    """Raised when execution input or output violates its declared contract."""


class CapabilityInvariantError(CapabilityProtocolError):
    """Raised when a machine-checkable invariant fails on capability execution."""


class CapabilityExecutionError(CapabilityProtocolError):
    """Raised when executing a verified capability artifact fails."""


# ============================================================================
# SemVer Parsing & Constraint Matching
# ============================================================================


@dataclass(frozen=True)
class SemVer:
    """Strict SemVer 2.0 version tuple `(major, minor, patch, pre_release)`."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[tuple[int, int | str], ...] = ()
    build: str = ""
    raw: str = ""

    def _cmp_key(self) -> tuple[int, int, int, int, tuple[tuple[int, int | str], ...]]:
        # SemVer 2.0: a release without pre-release has higher precedence than one with pre-release.
        is_final = 1 if not self.prerelease else 0
        return (self.major, self.minor, self.patch, is_final, self.prerelease)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._cmp_key() < other._cmp_key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._cmp_key() <= other._cmp_key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._cmp_key() > other._cmp_key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._cmp_key() >= other._cmp_key()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._cmp_key() == other._cmp_key()

    def __hash__(self) -> int:
        return hash(self._cmp_key())

    def __str__(self) -> str:
        return self.raw or f"{self.major}.{self.minor}.{self.patch}"


def parse_semver(raw: str) -> SemVer:
    """Parse a strict SemVer `MAJOR.MINOR.PATCH[-pre][+build]` string."""
    if type(raw) is not str:
        raise CapabilityValidationError(f"Version must be a string, got {type(raw).__name__}.")
    m = _SEMVER_RE.fullmatch(raw)
    if m is None:
        raise CapabilityValidationError(f"Invalid SemVer version {raw!r}; expected MAJOR.MINOR.PATCH.")
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre_s = m.group(4)
    build_s = m.group(5) or ""
    pre_parts: list[tuple[int, int | str]] = []
    if pre_s:
        for tok in pre_s.split("."):
            if tok.isdigit():
                if len(tok) > 1 and tok.startswith("0"):
                    raise CapabilityValidationError(f"Invalid SemVer numeric pre-release identifier {tok!r}.")
                pre_parts.append((0, int(tok)))
            else:
                pre_parts.append((1, tok))
    return SemVer(major, minor, patch, tuple(pre_parts), build_s, raw)


def _parse_partial_semver(token: str) -> tuple[SemVer, int]:
    """Parse `X`, `X.Y`, or `X.Y.Z[-pre]` for version constraints."""
    pre = ""
    base = token
    if "-" in token:
        base, pre = token.split("-", 1)
    parts = base.split(".")
    if not (1 <= len(parts) <= 3) or any(not p.isdigit() for p in parts):
        raise CapabilityValidationError(f"Invalid version operand {token!r} in version constraint.")
    nums = [int(p) for p in parts]
    while len(nums) < 3:
        nums.append(0)
    full_s = f"{nums[0]}.{nums[1]}.{nums[2]}" + (f"-{pre}" if pre else "")
    return parse_semver(full_s), len(parts)


def validate_version_constraint(constraint: str) -> list[tuple[str, SemVer | None, int]]:
    """Parse and validate a comma-separated SemVer constraint string (e.g. `>=1.0.0,<2.0.0`, `^1.2.0`, `*`)."""
    if type(constraint) is not str or not constraint.strip():
        raise CapabilityValidationError("version_constraint must be a non-empty string.")
    clauses: list[tuple[str, SemVer | None, int]] = []
    for raw_clause in constraint.split(","):
        c = raw_clause.strip()
        if not c:
            raise CapabilityValidationError(f"Empty clause in version_constraint {constraint!r}.")
        if c == "*":
            clauses.append(("*", None, 0))
            continue
        m = _CONSTRAINT_CLAUSE_RE.fullmatch(c)
        if m is None:
            raise CapabilityValidationError(f"Malformed version_constraint clause {c!r} in {constraint!r}.")
        op = m.group(1) or "=="
        if op == "*":
            raise CapabilityValidationError(f"Malformed wildcard clause {c!r}.")
        ver, precision = _parse_partial_semver(m.group(2))
        clauses.append((op, ver, precision))
    return clauses


def version_satisfies(version: str | SemVer, constraint: str) -> bool:
    """Return True iff `version` satisfies every clause of SemVer `constraint`."""
    v = parse_semver(version) if isinstance(version, str) else version
    clauses = validate_version_constraint(constraint)
    for op, target, precision in clauses:
        if op == "*":
            continue
        assert target is not None
        if op == "==":
            if precision == 1:
                if v.major != target.major:
                    return False
            elif precision == 2:
                if (v.major, v.minor) != (target.major, target.minor):
                    return False
            elif v != target:
                return False
        elif op == "!=":
            if v == target:
                return False
        elif op == ">=":
            if not (v >= target):
                return False
        elif op == "<=":
            if not (v <= target):
                return False
        elif op == ">":
            if not (v > target):
                return False
        elif op == "<":
            if not (v < target):
                return False
        elif op == "^":
            if v < target:
                return False
            if target.major > 0:
                upper = SemVer(target.major + 1, 0, 0)
            elif target.minor > 0:
                upper = SemVer(0, target.minor + 1, 0)
            else:
                upper = SemVer(0, 0, target.patch + 1)
            if not (v < upper):
                return False
        elif op == "~":
            if v < target:
                return False
            if precision == 1:
                upper = SemVer(target.major + 1, 0, 0)
            else:
                upper = SemVer(target.major, target.minor + 1, 0)
            if not (v < upper):
                return False
        else:
            raise CapabilityValidationError(f"Unsupported version operator {op!r}.")
    return True


# ============================================================================
# Canonical Envelope Serialization & Digest Sealing
# ============================================================================


def strip_envelope_digest(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of `envelope` with `provenance.envelope_sha256` omitted."""
    if not isinstance(envelope, Mapping):
        raise CapabilityValidationError("Capability envelope must be a JSON object.")
    cloned = copy.deepcopy(dict(envelope))
    prov = cloned.get("provenance")
    if isinstance(prov, Mapping):
        prov_dict = dict(prov)
        prov_dict.pop("envelope_sha256", None)
        cloned["provenance"] = prov_dict
    return cloned


def canonical_envelope_bytes(envelope: Mapping[str, Any], *, exclude_digest: bool = False) -> bytes:
    """Serialize a capability envelope to deterministic compact sorted-key UTF-8 JSON bytes."""
    payload = strip_envelope_digest(envelope) if exclude_digest else dict(envelope)
    try:
        return canonical_bytes(payload)
    except CanonicalError as exc:
        raise CapabilityValidationError(f"Non-canonical envelope value: {exc}") from exc


def canonical_envelope_json(envelope: Mapping[str, Any], *, exclude_digest: bool = False) -> str:
    """Serialize a capability envelope to deterministic compact sorted-key UTF-8 JSON text."""
    return canonical_envelope_bytes(envelope, exclude_digest=exclude_digest).decode("utf-8", errors="strict")


def compute_envelope_sha256(envelope: Mapping[str, Any]) -> str:
    r"""Compute exact round-trip envelope digest:
    $$d(\mathcal{E}) = \operatorname{SHA256}\!\bigl(\operatorname{canon\_bytes}(\pi_{\setminus \texttt{envelope\_sha256}}(\mathcal{E}))\bigr).$$
    """
    return sha256_hex(canonical_envelope_bytes(envelope, exclude_digest=True))


def seal_capability_envelope(
    envelope: Mapping[str, Any],
    *,
    repo_root: str | Path | None = None,
    recompute_artifact_hashes: bool = False,
) -> dict[str, Any]:
    """Seal an envelope with exact artifact SHA-256 hashes (optional) and `provenance.envelope_sha256`."""
    if not isinstance(envelope, Mapping):
        raise CapabilityValidationError("Capability envelope must be a JSON object.")
    sealed = copy.deepcopy(dict(envelope))
    if "schema" not in sealed:
        sealed["schema"] = CAPABILITY_ENVELOPE_SCHEMA

    if recompute_artifact_hashes:
        if repo_root is None:
            raise CapabilityValidationError("repo_root is required when recompute_artifact_hashes=True.")
        root_path = Path(repo_root).resolve()
        arts = sealed.get("executable_artifacts")
        if not isinstance(arts, list) or not arts:
            raise CapabilityValidationError("executable_artifacts must be a non-empty list.")
        for art in arts:
            if not isinstance(art, dict) or not isinstance(art.get("path"), str):
                raise CapabilityValidationError("Each executable artifact must be an object with a relative 'path'.")
            resolved = _resolve_safe_repo_path(root_path, art["path"])
            if not resolved.is_file():
                raise CapabilityArtifactError(f"Artifact file not found: {resolved}")
            art["sha256"] = compute_file_sha256(resolved)

    prov = sealed.get("provenance")
    if not isinstance(prov, dict):
        raise CapabilityValidationError("provenance must be a non-empty JSON object.")
    prov["digest_algorithm"] = "sha256"
    prov["envelope_sha256"] = compute_envelope_sha256(sealed)
    sealed["provenance"] = prov
    return sealed


def verify_envelope_sha256(envelope: Mapping[str, Any]) -> bool:
    """Return True iff `provenance.envelope_sha256` matches the canonical recomputed digest."""
    if not isinstance(envelope, Mapping):
        return False
    prov = envelope.get("provenance")
    if not isinstance(prov, Mapping):
        return False
    declared = prov.get("envelope_sha256")
    if type(declared) is not str or _HEX64_RE.fullmatch(declared) is None:
        return False
    try:
        expected = compute_envelope_sha256(envelope)
    except CapabilityValidationError:
        return False
    return declared == expected


def compute_file_sha256(path: str | Path) -> str:
    """Compute streaming SHA-256 digest of a file on disk without loading huge files at once."""
    p = Path(path)
    if not p.is_file():
        raise CapabilityArtifactError(f"File not found for SHA-256 computation: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_safe_repo_path(repo_root: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `repo_root`, rejecting absolute paths and `..` traversal."""
    if type(rel_path) is not str or not rel_path.strip():
        raise CapabilityArtifactError("Artifact path must be a non-empty relative string.")
    if "\x00" in rel_path:
        raise CapabilityArtifactError("Artifact path contains NUL byte.")
    norm = rel_path.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise CapabilityArtifactError(f"Absolute artifact path refused: {rel_path!r}.")
    parts = [part for part in norm.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise CapabilityArtifactError(f"Path traversal refused in artifact path: {rel_path!r}.")
    root_resolved = repo_root.resolve()
    candidate = (root_resolved / Path(*parts)).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise CapabilityArtifactError(
            f"Artifact path {rel_path!r} escapes repository root {root_resolved}."
        ) from exc
    return candidate


# ============================================================================
# Contract Specification & Payload Validation
# ============================================================================


def _is_non_empty_str(val: Any) -> bool:
    return type(val) is str and bool(val.strip())


def _is_finite_number(val: Any) -> bool:
    return (type(val) is int) or (type(val) is float and math.isfinite(val))


def _check_json_type(val: Any, expected: str) -> bool:
    if expected == "any":
        return True
    if expected == "null":
        return val is None
    if expected == "boolean":
        return type(val) is bool
    if expected == "integer":
        return type(val) is int
    if expected == "number":
        return _is_finite_number(val)
    if expected == "string":
        return type(val) is str
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, Mapping)
    return False


def validate_contract_spec(contract: Any, label: str = "contract") -> None:
    """Validate that an `input_contract` or `output_contract` specification is well-formed."""
    if not isinstance(contract, Mapping) or not contract:
        raise CapabilityValidationError(f"{label} must be a non-empty JSON object.")
    ctype = contract.get("type")
    if ctype is not None:
        if type(ctype) is str:
            if ctype not in VALID_CONTRACT_TYPES:
                raise CapabilityValidationError(f"{label}.type invalid: {ctype!r}.")
        elif isinstance(ctype, list) and ctype and all(type(t) is str and t in VALID_CONTRACT_TYPES for t in ctype):
            pass
        else:
            raise CapabilityValidationError(f"{label}.type must be a valid JSON type or list of types.")

    req = contract.get("required")
    if req is not None and (not isinstance(req, list) or any(not _is_non_empty_str(k) for k in req)):
        raise CapabilityValidationError(f"{label}.required must be a list of non-empty field names.")

    props = contract.get("properties")
    if props is not None:
        if not isinstance(props, Mapping):
            raise CapabilityValidationError(f"{label}.properties must be a JSON object.")
        for pname, pspec in props.items():
            if not _is_non_empty_str(pname):
                raise CapabilityValidationError(f"{label}.properties contains empty key.")
            validate_contract_spec(pspec, f"{label}.properties.{pname}")

    items = contract.get("items")
    if items is not None:
        validate_contract_spec(items, f"{label}.items")

    add_props = contract.get("additional_properties")
    if add_props is not None and type(add_props) is not bool:
        raise CapabilityValidationError(f"{label}.additional_properties must be a bool.")

    enum_vals = contract.get("enum")
    if enum_vals is not None and (not isinstance(enum_vals, list) or not enum_vals):
        raise CapabilityValidationError(f"{label}.enum must be a non-empty list.")

    pattern = contract.get("pattern")
    if pattern is not None:
        if type(pattern) is not str:
            raise CapabilityValidationError(f"{label}.pattern must be a regex string.")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise CapabilityValidationError(f"{label}.pattern invalid regex: {exc}") from exc


def validate_contract_payload(contract: Mapping[str, Any], payload: Any, path: str = "$") -> None:
    """Strictly validate a runtime payload against a `vl.contract.v1` / JSON-Schema-like contract."""
    ctype = contract.get("type")
    if ctype is not None:
        allowed = [ctype] if type(ctype) is str else list(ctype)
        if not any(_check_json_type(payload, t) for t in allowed):
            raise CapabilityContractError(
                f"{path}: expected type {allowed!r}, got {type(payload).__name__}."
            )

    if "enum" in contract and payload not in contract["enum"]:
        raise CapabilityContractError(f"{path}: value {payload!r} not in allowed enum {contract['enum']!r}.")

    if type(payload) is str:
        min_len = contract.get("min_length")
        max_len = contract.get("max_length")
        if min_len is not None and len(payload) < min_len:
            raise CapabilityContractError(f"{path}: string length {len(payload)} < min_length {min_len}.")
        if max_len is not None and len(payload) > max_len:
            raise CapabilityContractError(f"{path}: string length {len(payload)} > max_length {max_len}.")
        pat = contract.get("pattern")
        if pat is not None and re.search(pat, payload) is None:
            raise CapabilityContractError(f"{path}: string {payload!r} does not match pattern {pat!r}.")

    if _is_finite_number(payload):
        min_v = contract.get("min", contract.get("minimum"))
        max_v = contract.get("max", contract.get("maximum"))
        if min_v is not None and payload < min_v:
            raise CapabilityContractError(f"{path}: numeric value {payload} < minimum {min_v}.")
        if max_v is not None and payload > max_v:
            raise CapabilityContractError(f"{path}: numeric value {payload} > maximum {max_v}.")

    if isinstance(payload, list):
        min_items = contract.get("min_items")
        max_items = contract.get("max_items")
        if min_items is not None and len(payload) < min_items:
            raise CapabilityContractError(f"{path}: array length {len(payload)} < min_items {min_items}.")
        if max_items is not None and len(payload) > max_items:
            raise CapabilityContractError(f"{path}: array length {len(payload)} > max_items {max_items}.")
        item_spec = contract.get("items")
        if isinstance(item_spec, Mapping):
            for idx, item in enumerate(payload):
                validate_contract_payload(item_spec, item, f"{path}[{idx}]")

    if isinstance(payload, Mapping):
        req = contract.get("required") or []
        for req_key in req:
            if req_key not in payload:
                raise CapabilityContractError(f"{path}: missing required key {req_key!r}.")
        # Also support IFS/NC typed-schema contracts (`required_fields` / `provided_fields` + `field_types`).
        typed_fields = contract.get("required_fields") or contract.get("provided_fields") or []
        if typed_fields:
            c_schema = contract.get("schema")
            is_synthetic_schema = (
                c_schema == CONTRACT_SCHEMA_DEFAULT
                or (type(c_schema) is str and c_schema.startswith("vl.derived-json-object.v1:"))
            )
            if type(c_schema) is str and not is_synthetic_schema and payload.get("schema") != c_schema:
                raise CapabilityContractError(
                    f"{path}: payload schema {payload.get('schema')!r} != contract schema {c_schema!r}."
                )
            ftypes = contract.get("field_types") or {}
            py_to_json = {"int": "integer", "str": "string", "bool": "boolean", "list": "array", "dict": "object", "any": "any"}
            for fkey in typed_fields:
                if fkey not in payload:
                    raise CapabilityContractError(f"{path}: missing typed contract field {fkey!r}.")
                if isinstance(ftypes, Mapping) and fkey in ftypes:
                    mapped = py_to_json.get(str(ftypes[fkey]), str(ftypes[fkey]))
                    if mapped in VALID_CONTRACT_TYPES and not _check_json_type(payload[fkey], mapped):
                        raise CapabilityContractError(
                            f"{path}.{fkey}: expected type {mapped!r}, got {type(payload[fkey]).__name__}."
                        )
        props = contract.get("properties")
        if isinstance(props, Mapping):
            for k, pspec in props.items():
                if k in payload:
                    validate_contract_payload(pspec, payload[k], f"{path}.{k}")
            if contract.get("additional_properties") is False:
                extras = sorted(set(payload.keys()) - set(props.keys()))
                if extras:
                    raise CapabilityContractError(f"{path}: unexpected additional properties {extras!r}.")


# ============================================================================
# Strict Fail-Closed Envelope Validator
# ============================================================================


def validate_capability_envelope(
    envelope: Any,
    *,
    repo_root: str | Path | None = None,
    verify_artifacts: bool = True,
    verify_digest: bool = True,
    strict_keys: bool = True,
) -> dict[str, Any]:
    """Validate a `vl.capability-envelope.v1` object fail-closed.

    Rejects:
    - Missing/empty/malformed required top-level fields (all 14 + `schema`)
    - Unexpected top-level keys when `strict_keys=True`
    - Non-canonical values (NaN/Inf, lone surrogates, non-string keys)
    - Invalid SemVer `version`, invalid `identity`, self-dependencies, malformed constraints
    - Tampered `provenance.envelope_sha256` (when `verify_digest=True`)
    - Missing artifact files, path traversal, or SHA-256 mismatch (when `repo_root` is supplied and `verify_artifacts=True`)
    - Unverified/failed `verification_evidence`, invalid `resource_requirements`, or schema-incompatible `compatibility`.
    """
    if not isinstance(envelope, Mapping):
        raise CapabilityValidationError(f"Envelope must be a JSON object, got {type(envelope).__name__}.")

    keys = set(envelope.keys())
    missing = sorted(REQUIRED_TOP_LEVEL_KEYS - keys)
    if missing:
        raise CapabilityValidationError(f"Missing required capability envelope field(s): {missing}.")
    if strict_keys:
        extras = sorted(keys - REQUIRED_TOP_LEVEL_KEYS)
        if extras:
            raise CapabilityValidationError(f"Unexpected extra top-level envelope key(s): {extras}.")

    # Ensure full canonical JSON validity (rejects NaN/Inf, lone surrogates, non-JSON types).
    canonical_envelope_bytes(envelope, exclude_digest=False)

    if envelope["schema"] != CAPABILITY_ENVELOPE_SCHEMA:
        raise CapabilityValidationError(
            f"Unsupported envelope schema {envelope['schema']!r}; expected {CAPABILITY_ENVELOPE_SCHEMA!r}."
        )

    identity = envelope["identity"]
    if type(identity) is not str or _IDENTITY_RE.fullmatch(identity) is None:
        raise CapabilityValidationError(
            f"Invalid capability identity {identity!r}; expected lowercase ASCII [a-z0-9][a-z0-9._-]{{1,127}}."
        )

    parse_semver(envelope["version"])

    if not _is_non_empty_str(envelope["source_repository"]):
        raise CapabilityValidationError("source_repository must be a non-empty string.")
    if not _is_non_empty_str(envelope["source_revision"]):
        raise CapabilityValidationError("source_revision must be a non-empty string.")

    # intention: non-empty string OR structured non-empty dict with descriptive field(s)
    intention = envelope["intention"]
    if type(intention) is str:
        if len(intention.strip()) < 3:
            raise CapabilityValidationError("intention string must have at least 3 non-whitespace characters.")
    elif isinstance(intention, Mapping):
        if not intention:
            raise CapabilityValidationError("intention object must not be empty.")
        desc_keys = ("goal", "summary", "description", "action", "domain", "kind")
        if not any(_is_non_empty_str(intention.get(k)) for k in desc_keys):
            raise CapabilityValidationError(
                f"intention object must provide at least one non-empty string among {desc_keys}."
            )
        for list_key in ("tags", "operations"):
            if list_key in intention:
                lv = intention[list_key]
                if not isinstance(lv, list) or any(not _is_non_empty_str(item) for item in lv):
                    raise CapabilityValidationError(f"intention.{list_key} must be a list of non-empty strings.")
    else:
        raise CapabilityValidationError("intention must be a non-empty string or structured object.")

    # input_contract & output_contract
    validate_contract_spec(envelope["input_contract"], "input_contract")
    validate_contract_spec(envelope["output_contract"], "output_contract")

    # invariants: non-empty list of non-empty strings or structured invariant objects
    invariants = envelope["invariants"]
    if not isinstance(invariants, list) or not invariants:
        raise CapabilityValidationError("invariants must be a non-empty list.")
    for idx, inv in enumerate(invariants):
        if type(inv) is str:
            if not inv.strip():
                raise CapabilityValidationError(f"invariants[{idx}] string must be non-empty.")
        elif isinstance(inv, Mapping):
            if not any(_is_non_empty_str(inv.get(k)) for k in ("id", "name", "description", "expression")):
                raise CapabilityValidationError(
                    f"invariants[{idx}] object must include a non-empty 'id'/'name'/'description'/'expression'."
                )
            if "op" in inv:
                op = inv["op"]
                if type(op) is not str or op not in VALID_INVARIANT_OPS:
                    raise CapabilityValidationError(f"invariants[{idx}].op {op!r} is unsupported.")
                if not _is_non_empty_str(inv.get("field")):
                    raise CapabilityValidationError(f"invariants[{idx}] with 'op' requires non-empty 'field'.")
        else:
            raise CapabilityValidationError(f"invariants[{idx}] must be a string or object.")

    # dependencies: list (may be empty) of validated dependency descriptors
    deps = envelope["dependencies"]
    if not isinstance(deps, list):
        raise CapabilityValidationError("dependencies must be a list.")
    seen_deps: set[str] = set()
    for idx, dep in enumerate(deps):
        if not isinstance(dep, Mapping):
            raise CapabilityValidationError(f"dependencies[{idx}] must be a JSON object.")
        dep_id = dep.get("identity")
        if type(dep_id) is not str or _IDENTITY_RE.fullmatch(dep_id) is None:
            raise CapabilityValidationError(f"dependencies[{idx}].identity {dep_id!r} is invalid.")
        if dep_id == identity:
            raise CapabilityCycleError(f"Self-dependency detected: {identity!r} depends on itself.")
        if dep_id in seen_deps:
            raise CapabilityValidationError(f"Duplicate dependency {dep_id!r} in {identity!r}.")
        seen_deps.add(dep_id)
        constraint = dep.get("version_constraint", dep.get("version"))
        validate_version_constraint(constraint)
        if "optional" in dep and type(dep["optional"]) is not bool:
            raise CapabilityValidationError(f"dependencies[{idx}].optional must be a bool.")

    # executable_artifacts: non-empty list of SHA-256-pinned artifacts
    artifacts = envelope["executable_artifacts"]
    if not isinstance(artifacts, list) or not artifacts:
        raise CapabilityValidationError("executable_artifacts must be a non-empty list.")
    root_path = Path(repo_root).resolve() if repo_root is not None else None
    seen_art_ids: set[str] = set()
    for idx, art in enumerate(artifacts):
        if not isinstance(art, Mapping):
            raise CapabilityValidationError(f"executable_artifacts[{idx}] must be a JSON object.")
        art_id = art.get("id", art.get("name", art.get("artifact_id")))
        if not _is_non_empty_str(art_id):
            raise CapabilityValidationError(
                f"executable_artifacts[{idx}] requires non-empty 'id', 'name', or 'artifact_id'."
            )
        if art_id in seen_art_ids:
            raise CapabilityValidationError(f"Duplicate artifact id {art_id!r} in {identity!r}.")
        seen_art_ids.add(art_id)
        kind = art.get("kind")
        if type(kind) is not str or kind not in VALID_ARTIFACT_KINDS:
            raise CapabilityValidationError(
                f"executable_artifacts[{idx}].kind {kind!r} not in {sorted(VALID_ARTIFACT_KINDS)}."
            )
        rel_path = art.get("path")
        if not _is_non_empty_str(rel_path):
            raise CapabilityValidationError(f"executable_artifacts[{idx}].path must be a non-empty string.")
        # Always enforce safe relative path syntax even when repo_root is omitted.
        _validate_relative_path_syntax(rel_path)

        art_sha = art.get("sha256")
        if type(art_sha) is not str or _HEX64_RE.fullmatch(art_sha) is None:
            raise CapabilityArtifactError(
                f"executable_artifacts[{idx}].sha256 must be a 64-char lowercase hex SHA-256 digest."
            )
        ep = art.get("entrypoint")
        if kind == "python_callable":
            if type(ep) is not str or _CALLABLE_ENTRYPOINT_RE.fullmatch(ep) is None:
                raise CapabilityValidationError(
                    f"executable_artifacts[{idx}].entrypoint {ep!r} must match 'module.path:callable'."
                )
        elif kind == "cli_command":
            if not (isinstance(ep, list) and ep and all(_is_non_empty_str(tok) for tok in ep)):
                raise CapabilityValidationError(
                    f"executable_artifacts[{idx}].entrypoint for cli_command must be a non-empty list of strings."
                )
        elif ep is not None and not _is_non_empty_str(ep) and not (
            isinstance(ep, list) and ep and all(_is_non_empty_str(tok) for tok in ep)
        ):
            raise CapabilityValidationError(f"executable_artifacts[{idx}].entrypoint is malformed.")

        if "pythonpath" in art:
            pp = art["pythonpath"]
            if not isinstance(pp, list) or any(not _is_non_empty_str(entry) for entry in pp):
                raise CapabilityValidationError(f"executable_artifacts[{idx}].pythonpath must be a list of relative paths.")
            for entry in pp:
                if entry != ".":
                    _validate_relative_path_syntax(entry)

        if root_path is not None and verify_artifacts:
            resolved = _resolve_safe_repo_path(root_path, rel_path)
            if not resolved.is_file():
                raise CapabilityArtifactError(
                    f"Artifact {art_id!r} missing at {resolved} for capability {identity!r}."
                )
            actual_sha = compute_file_sha256(resolved)
            if actual_sha != art_sha:
                raise CapabilityArtifactError(
                    f"Artifact {art_id!r} SHA-256 mismatch at {rel_path!r}: "
                    f"expected {art_sha}, actual {actual_sha}."
                )

    # verification_evidence: non-empty dict or non-empty list of dicts, must not record failure
    ver_ev = envelope["verification_evidence"]
    ev_items: list[Mapping[str, Any]]
    if isinstance(ver_ev, Mapping):
        if not ver_ev:
            raise CapabilityValidationError("verification_evidence object must not be empty.")
        ev_items = [ver_ev]
    elif isinstance(ver_ev, list) and ver_ev and all(isinstance(x, Mapping) and x for x in ver_ev):
        ev_items = list(ver_ev)
    else:
        raise CapabilityValidationError("verification_evidence must be a non-empty object or list of objects.")

    for idx, ev in enumerate(ev_items):
        status = ev.get("status")
        if status is not None and (
            type(status) is not str or status.lower() not in ("verified", "passed", "pass", "certified")
        ):
            raise CapabilityValidationError(
                f"verification_evidence[{idx}].status {status!r} does not indicate verified passage."
            )
        if "passed" in ev and ev["passed"] is not True:
            raise CapabilityValidationError(f"verification_evidence[{idx}].passed must be True.")
        if "failed_count" in ev and (type(ev["failed_count"]) is not int or ev["failed_count"] != 0):
            raise CapabilityValidationError(f"verification_evidence[{idx}].failed_count must be 0.")
        for dig_key in ("evidence_sha256", "receipt_digest", "receipt_sha256"):
            if dig_key in ev and (type(ev[dig_key]) is not str or _HEX64_RE.fullmatch(ev[dig_key]) is None):
                raise CapabilityValidationError(
                    f"verification_evidence[{idx}].{dig_key} must be a 64-char lowercase hex SHA-256 digest."
                )

    # resource_requirements: non-empty object with positive bounded values
    res = envelope["resource_requirements"]
    if not isinstance(res, Mapping) or not res:
        raise CapabilityValidationError("resource_requirements must be a non-empty object.")
    for int_key in ("max_memory_bytes", "max_bytes_transferred", "max_disk_bytes"):
        if int_key in res:
            val = res[int_key]
            if type(val) is not int or val < 1:
                raise CapabilityValidationError(f"resource_requirements.{int_key} must be a positive integer.")
    if "max_wall_seconds" in res:
        wt = res["max_wall_seconds"]
        if not _is_finite_number(wt) or wt <= 0:
            raise CapabilityValidationError("resource_requirements.max_wall_seconds must be > 0.")
    if "network_policy" in res:
        np_val = res["network_policy"]
        if type(np_val) is not str or np_val not in VALID_NETWORK_POLICIES:
            raise CapabilityValidationError(
                f"resource_requirements.network_policy {np_val!r} not in {sorted(VALID_NETWORK_POLICIES)}."
            )
    for bool_key in ("requires_native_rust", "requires_gpu", "deterministic"):
        if bool_key in res and type(res[bool_key]) is not bool:
            raise CapabilityValidationError(f"resource_requirements.{bool_key} must be a bool.")

    # compatibility: non-empty object with valid version/platform specs
    compat = envelope["compatibility"]
    if not isinstance(compat, Mapping) or not compat:
        raise CapabilityValidationError("compatibility must be a non-empty object.")
    if "envelope_schema" in compat and compat["envelope_schema"] != CAPABILITY_ENVELOPE_SCHEMA:
        raise CapabilityCompatibilityError(
            f"compatibility.envelope_schema {compat['envelope_schema']!r} != {CAPABILITY_ENVELOPE_SCHEMA!r}."
        )
    if "python" in compat:
        validate_version_constraint(compat["python"])
    if "platforms" in compat:
        plats = compat["platforms"]
        if not isinstance(plats, list) or not plats or any(not _is_non_empty_str(p) for p in plats):
            raise CapabilityValidationError("compatibility.platforms must be a non-empty list of strings.")

    # provenance: non-empty object with exact SHA-256 envelope_sha256
    prov = envelope["provenance"]
    if not isinstance(prov, Mapping) or not prov:
        raise CapabilityValidationError("provenance must be a non-empty object.")
    if not any(_is_non_empty_str(prov.get(k)) for k in ("author", "producer", "publisher", "source_repository", "created_by")):
        raise CapabilityValidationError("provenance must identify an author/producer/publisher/created_by.")
    if "digest_algorithm" in prov and prov["digest_algorithm"] != "sha256":
        raise CapabilityValidationError(
            f"Unsupported provenance.digest_algorithm {prov['digest_algorithm']!r}; expected 'sha256'."
        )
    declared_sha = prov.get("envelope_sha256")
    if verify_digest:
        if type(declared_sha) is not str or _HEX64_RE.fullmatch(declared_sha) is None:
            raise CapabilityDigestError("provenance.envelope_sha256 must be a 64-char lowercase hex SHA-256 digest.")
        expected_sha = compute_envelope_sha256(envelope)
        if declared_sha != expected_sha:
            raise CapabilityDigestError(
                f"Envelope digest mismatch for {identity!r}: declared {declared_sha}, computed {expected_sha}."
            )

    return dict(envelope)


def _validate_relative_path_syntax(rel_path: str) -> None:
    if "\x00" in rel_path:
        raise CapabilityArtifactError("Artifact path contains NUL byte.")
    norm = rel_path.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise CapabilityArtifactError(f"Absolute artifact path refused: {rel_path!r}.")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise CapabilityArtifactError(f"Path traversal refused in artifact path: {rel_path!r}.")


def load_capability_envelope(
    path: str | Path,
    *,
    repo_root: str | Path | None = None,
    verify_artifacts: bool = True,
    verify_digest: bool = True,
    strict_keys: bool = True,
) -> dict[str, Any]:
    """Load a `.capability.json` file strictly (rejecting duplicate keys/BOM/NaN) and validate fail-closed."""
    p = Path(path).resolve()
    if not p.is_file():
        raise CapabilityValidationError(f"Capability manifest not found: {p}")
    raw = p.read_bytes()
    try:
        parsed = parse_strict_json(raw)
    except CanonicalError as exc:
        raise CapabilityValidationError(f"Malformed strict JSON in {p}: {exc}") from exc
    inferred_root = Path(repo_root).resolve() if repo_root is not None else _infer_repo_root_from_manifest(p)
    return validate_capability_envelope(
        parsed,
        repo_root=inferred_root,
        verify_artifacts=verify_artifacts,
        verify_digest=verify_digest,
        strict_keys=strict_keys,
    )


def _infer_repo_root_from_manifest(manifest_path: Path) -> Path:
    if manifest_path.parent.name == "capabilities":
        return manifest_path.parent.parent.resolve()
    return manifest_path.parent.resolve()


# ============================================================================
# Host Profile, Invariant Evaluation, and Execution Receipt
# ============================================================================


def _current_platform_name() -> str:
    sys_name = platform.system().lower()
    if sys_name.startswith("win"):
        return "windows"
    if sys_name == "darwin":
        return "darwin"
    if sys_name == "linux":
        return "linux"
    return sys_name or "unknown"


@dataclass(frozen=True)
class RuntimeHostProfile:
    """Host capability envelope for fail-closed resource & compatibility admission."""

    python_version: str = field(
        default_factory=lambda: f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    platform_name: str = field(default_factory=_current_platform_name)
    max_memory_bytes: int = 1024 * 1024 * 1024  # 1 GiB default host limit
    max_wall_seconds: float = 60.0
    max_network_policy: str = "allowlisted_http_range"
    has_native_rust: bool = True
    has_gpu: bool = False

    def __post_init__(self) -> None:
        parse_semver(self.python_version)
        if type(self.max_memory_bytes) is not int or self.max_memory_bytes < 1:
            raise ValueError("max_memory_bytes must be a positive integer.")
        if not _is_finite_number(self.max_wall_seconds) or self.max_wall_seconds <= 0:
            raise ValueError("max_wall_seconds must be positive.")
        if self.max_network_policy not in VALID_NETWORK_POLICIES:
            raise ValueError(f"Unsupported max_network_policy {self.max_network_policy!r}.")


def check_host_compatibility(envelope: Mapping[str, Any], host: RuntimeHostProfile) -> None:
    """Verify `envelope.compatibility` against `host` fail-closed."""
    compat = envelope["compatibility"]
    if "envelope_schema" in compat and compat["envelope_schema"] != CAPABILITY_ENVELOPE_SCHEMA:
        raise CapabilityCompatibilityError(
            f"Incompatible envelope_schema {compat['envelope_schema']!r}."
        )
    if "python" in compat and not version_satisfies(host.python_version, compat["python"]):
        raise CapabilityCompatibilityError(
            f"Host Python {host.python_version} does not satisfy {compat['python']!r} "
            f"required by {envelope['identity']!r}."
        )
    if "platforms" in compat:
        allowed = {str(p).lower() for p in compat["platforms"]}
        if "any" not in allowed and host.platform_name.lower() not in allowed:
            raise CapabilityCompatibilityError(
                f"Host platform {host.platform_name!r} not in supported platforms {sorted(allowed)} "
                f"for {envelope['identity']!r}."
            )


def check_resource_requirements(envelope: Mapping[str, Any], host: RuntimeHostProfile) -> None:
    """Verify `envelope.resource_requirements` against `host` fail-closed."""
    res = envelope["resource_requirements"]
    req_mem = res.get("max_memory_bytes")
    if req_mem is not None and req_mem > host.max_memory_bytes:
        raise CapabilityResourceError(
            f"{envelope['identity']!r} requires max_memory_bytes={req_mem} > host limit {host.max_memory_bytes}."
        )
    req_wall = res.get("max_wall_seconds")
    if req_wall is not None and req_wall > host.max_wall_seconds:
        raise CapabilityResourceError(
            f"{envelope['identity']!r} requires max_wall_seconds={req_wall} > host limit {host.max_wall_seconds}."
        )
    req_net = res.get("network_policy")
    if req_net is not None and _NETWORK_RANK[req_net] > _NETWORK_RANK[host.max_network_policy]:
        raise CapabilityResourceError(
            f"{envelope['identity']!r} requires network_policy={req_net!r}, "
            f"exceeding host policy {host.max_network_policy!r}."
        )
    if res.get("requires_native_rust") is True and not host.has_native_rust:
        raise CapabilityResourceError(f"{envelope['identity']!r} requires native Rust, unavailable on host.")
    if res.get("requires_gpu") is True and not host.has_gpu:
        raise CapabilityResourceError(f"{envelope['identity']!r} requires GPU, unavailable on host.")


def _lookup_dotted_field(obj: Any, dotted: str) -> tuple[bool, Any]:
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return False, None
    return True, cur


def evaluate_invariants(
    invariants: Sequence[Any],
    *,
    output: Any,
    input_payload: Any = None,
) -> list[dict[str, Any]]:
    """Evaluate all declared invariants on execution output/input; raise `CapabilityInvariantError` on any violation."""
    results: list[dict[str, Any]] = []
    for idx, inv in enumerate(invariants):
        if type(inv) is str:
            results.append({"id": f"declared_{idx}", "kind": "declared", "status": "declared", "statement": inv})
            continue
        inv_id = str(inv.get("id") or inv.get("name") or f"inv_{idx}")
        if "op" not in inv:
            results.append(
                {
                    "id": inv_id,
                    "kind": "declared",
                    "status": "declared",
                    "statement": str(inv.get("expression") or inv.get("description") or inv_id),
                }
            )
            continue

        scope = inv.get("scope", "output")
        target_root = input_payload if scope == "input" else output
        field_path = str(inv["field"])
        op = str(inv["op"])
        found, actual = _lookup_dotted_field(target_root, field_path)
        if not found:
            raise CapabilityInvariantError(
                f"Invariant {inv_id!r} failed: field {field_path!r} missing in {scope}."
            )

        passed = False
        detail = ""
        if op == "eq":
            passed = actual == inv.get("value")
            detail = f"{actual!r} == {inv.get('value')!r}"
        elif op == "ne":
            passed = actual != inv.get("value")
            detail = f"{actual!r} != {inv.get('value')!r}"
        elif op in ("lt", "le", "gt", "ge"):
            rhs = inv.get("value")
            if not (_is_finite_number(actual) and _is_finite_number(rhs)):
                raise CapabilityInvariantError(
                    f"Invariant {inv_id!r} requires finite numbers for {op}, got {actual!r} and {rhs!r}."
                )
            passed = (
                actual < rhs
                if op == "lt"
                else actual <= rhs
                if op == "le"
                else actual > rhs
                if op == "gt"
                else actual >= rhs
            )
            detail = f"{actual} {op} {rhs}"
        elif op == "in":
            allowed = inv.get("value")
            passed = isinstance(allowed, list) and actual in allowed
            detail = f"{actual!r} in {allowed!r}"
        elif op == "contains":
            needle = inv.get("value")
            passed = (isinstance(actual, (list, str, Mapping)) and needle in actual)
            detail = f"{needle!r} in {field_path}"
        elif op == "non_empty":
            if type(actual) is str:
                passed = bool(actual.strip())
            elif isinstance(actual, (list, Mapping)):
                passed = len(actual) > 0
            else:
                passed = actual is not None
            detail = f"non_empty({field_path})"
        elif op == "type_is":
            expected_type = str(inv.get("value"))
            passed = _check_json_type(actual, expected_type)
            detail = f"type({field_path}) == {expected_type}"
        elif op == "sha256_hex":
            passed = type(actual) is str and _HEX64_RE.fullmatch(actual) is not None
            detail = f"sha256_hex({field_path})"
        elif op in ("field_lt_field", "field_le_field", "field_eq_field", "field_gt_field", "field_ge_field"):
            rhs_field = str(inv.get("other_field") or inv.get("value") or "")
            rhs_found, rhs_val = _lookup_dotted_field(target_root, rhs_field)
            if not rhs_found:
                raise CapabilityInvariantError(
                    f"Invariant {inv_id!r} failed: other_field {rhs_field!r} missing in {scope}."
                )
            if op == "field_eq_field":
                passed = actual == rhs_val
            else:
                if not (_is_finite_number(actual) and _is_finite_number(rhs_val)):
                    raise CapabilityInvariantError(
                        f"Invariant {inv_id!r} requires finite numeric operands for {op}."
                    )
                passed = (
                    actual < rhs_val
                    if op == "field_lt_field"
                    else actual <= rhs_val
                    if op == "field_le_field"
                    else actual > rhs_val
                    if op == "field_gt_field"
                    else actual >= rhs_val
                )
            detail = f"{actual!r} {op} {rhs_val!r}"
        else:
            raise CapabilityInvariantError(f"Unsupported invariant operator {op!r}.")

        if not passed:
            raise CapabilityInvariantError(
                f"Invariant {inv_id!r} violated on {field_path!r}: {detail}."
            )
        results.append(
            {
                "id": inv_id,
                "kind": "predicate",
                "field": field_path,
                "op": op,
                "status": "passed",
                "detail": detail,
            }
        )
    return results


@dataclass(frozen=True)
class RegisteredCapability:
    """A validated capability envelope bound to its repository root and manifest path."""

    envelope: dict[str, Any]
    repo_root: Path
    manifest_path: Path | None
    semver: SemVer
    envelope_sha256: str

    @property
    def identity(self) -> str:
        return str(self.envelope["identity"])

    @property
    def version(self) -> str:
        return str(self.envelope["version"])


@dataclass(frozen=True)
class CapabilityExecutionReceipt:
    """Provenance-sealed execution receipt returned by `CapabilityResolver.execute`."""

    data: dict[str, Any]

    @property
    def receipt_sha256(self) -> str:
        return str(self.data["receipt_sha256"])

    @property
    def output(self) -> Any:
        return self.data["output"]

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)


def verify_execution_receipt(receipt: Mapping[str, Any] | CapabilityExecutionReceipt) -> bool:
    """Independently verify a `vl.capability-execution-receipt.v1` receipt's canonical digest & seals."""
    doc = receipt.data if isinstance(receipt, CapabilityExecutionReceipt) else receipt
    if not isinstance(doc, Mapping):
        return False
    if doc.get("schema") != CAPABILITY_EXECUTION_RECEIPT_SCHEMA:
        return False
    declared = doc.get("receipt_sha256")
    if type(declared) is not str or _HEX64_RE.fullmatch(declared) is None:
        return False
    body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    try:
        expected = domain_digest(CAPABILITY_EXECUTION_RECEIPT_SCHEMA, body)
        output_sha = sha256_hex(canonical_bytes(doc.get("output")))
    except CanonicalError:
        return False
    if declared != expected:
        return False
    if doc.get("output_sha256") != output_sha:
        return False
    ev = doc.get("verification_evidence")
    if not isinstance(ev, Mapping):
        return False
    required_true = (
        "envelope_digest_verified",
        "artifact_hashes_verified",
        "dependency_dag_acyclic",
        "host_compatible",
        "input_contract_verified",
        "output_contract_verified",
        "invariants_verified",
    )
    return all(ev.get(k) is True for k in required_true)


# ============================================================================
# Cross-Repo CapabilityResolver
# ============================================================================


def _tokenize_intention(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) >= 2}


def _extract_envelope_intention_terms(envelope: Mapping[str, Any]) -> tuple[str, set[str], set[str], set[str]]:
    intent = envelope["intention"]
    domain = ""
    ops: set[str] = set()
    tags: set[str] = set()
    terms: set[str] = set(_tokenize_intention(str(envelope["identity"])))
    if type(intent) is str:
        terms.update(_tokenize_intention(intent))
    elif isinstance(intent, Mapping):
        domain = str(intent.get("domain", "")).strip().lower()
        if domain:
            terms.update(_tokenize_intention(domain))
        for op in intent.get("operations", []) or []:
            ops.add(str(op).strip().lower())
            terms.update(_tokenize_intention(str(op)))
        for tag in intent.get("tags", []) or []:
            tags.add(str(tag).strip().lower())
            terms.update(_tokenize_intention(str(tag)))
        for k in ("goal", "summary", "description", "action", "kind"):
            v = intent.get(k)
            if isinstance(v, str):
                terms.update(_tokenize_intention(v))
    return domain, ops, tags, terms


class CapabilityResolver:
    r"""Cross-repository capability discovery, intention matching, DAG resolution, and verified execution.

    Discovers `capabilities/*.capability.json` across one or more repository roots, rejects any
    tampered/malformed envelopes fail-closed, resolves acyclic version-compatible dependency DAGs,
    verifies host resource/compatibility limits, executes verified artifacts (Python callables or
    CLI commands), enforces input/output contracts & machine-checked invariants, and emits
    cryptographically sealed `vl.capability-execution-receipt.v1` receipts.
    """

    def __init__(
        self,
        *,
        host_profile: RuntimeHostProfile | None = None,
        verify_artifacts: bool = True,
        strict_keys: bool = True,
    ) -> None:
        self.host_profile = host_profile or RuntimeHostProfile()
        self.verify_artifacts = bool(verify_artifacts)
        self.strict_keys = bool(strict_keys)
        self._by_identity: dict[str, list[RegisteredCapability]] = {}
        self.rejected_manifests: list[dict[str, str]] = []

    def register_envelope(
        self,
        envelope: Mapping[str, Any],
        *,
        repo_root: str | Path,
        manifest_path: str | Path | None = None,
    ) -> RegisteredCapability:
        """Validate and register a capability envelope bound to `repo_root`."""
        root_path = Path(repo_root).resolve()
        validated = validate_capability_envelope(
            envelope,
            repo_root=root_path,
            verify_artifacts=self.verify_artifacts,
            verify_digest=True,
            strict_keys=self.strict_keys,
        )
        sv = parse_semver(validated["version"])
        env_sha = str(validated["provenance"]["envelope_sha256"])
        entry = RegisteredCapability(
            envelope=copy.deepcopy(validated),
            repo_root=root_path,
            manifest_path=Path(manifest_path).resolve() if manifest_path is not None else None,
            semver=sv,
            envelope_sha256=env_sha,
        )
        bucket = self._by_identity.setdefault(entry.identity, [])
        for existing in bucket:
            if existing.semver == sv:
                if existing.envelope_sha256 != env_sha:
                    raise CapabilityValidationError(
                        f"Conflicting duplicate capability {entry.identity}@{entry.version}: "
                        f"{existing.envelope_sha256} vs {env_sha}."
                    )
                return existing
        bucket.append(entry)
        bucket.sort(key=lambda item: item.semver, reverse=True)
        return entry

    def discover(
        self,
        repo_roots: Sequence[str | Path],
        *,
        strict: bool = False,
        scan_children: bool = False,
    ) -> list[RegisteredCapability]:
        """Discover and validate `capabilities/*.capability.json` across one or more repo roots.

        If `scan_children=True`, also inspects immediate subdirectories of each root for
        `<subdir>/capabilities/*.capability.json` (enabling single-call workspace-wide discovery).
        """
        candidate_roots: list[Path] = []
        seen_roots: set[Path] = set()
        for raw_root in repo_roots:
            root = Path(raw_root).resolve()
            if not root.is_dir():
                if strict:
                    raise CapabilityValidationError(f"Repository root does not exist: {root}")
                continue
            if root not in seen_roots:
                seen_roots.add(root)
                candidate_roots.append(root)
            if scan_children:
                for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
                    if child.is_dir() and not child.name.startswith("."):
                        resolved_child = child.resolve()
                        if resolved_child not in seen_roots and (resolved_child / "capabilities").is_dir():
                            seen_roots.add(resolved_child)
                            candidate_roots.append(resolved_child)

        discovered: list[RegisteredCapability] = []
        for root in candidate_roots:
            cap_dir = root / "capabilities"
            if not cap_dir.is_dir():
                continue
            for manifest in sorted(cap_dir.glob("*.capability.json"), key=lambda p: p.name.lower()):
                try:
                    env = load_capability_envelope(
                        manifest,
                        repo_root=root,
                        verify_artifacts=self.verify_artifacts,
                        verify_digest=True,
                        strict_keys=self.strict_keys,
                    )
                    reg = self.register_envelope(env, repo_root=root, manifest_path=manifest)
                    discovered.append(reg)
                except CapabilityProtocolError as exc:
                    self.rejected_manifests.append(
                        {"manifest_path": str(manifest), "error": f"{type(exc).__name__}: {exc}"}
                    )
                    if strict:
                        raise
        return discovered

    def list_capabilities(self) -> list[RegisteredCapability]:
        """Return all registered valid capabilities sorted deterministically by `(identity, -semver)`."""
        out: list[RegisteredCapability] = []
        for ident in sorted(self._by_identity.keys()):
            out.extend(self._by_identity[ident])
        return out

    def build_capability_graph(self, *, include_all_versions: bool = False) -> dict[str, Any]:
        r"""Compute the global ecosystem contract-compatibility & dependency graph $G = (V, E)$.

        Includes:
        - `contract_compatible` edges $(u \to v)$ whenever `u.output_contract` satisfies
          `v.input_contract` (exact non-generic payload schema + required fields/types + invariants).
        - `declared_dependency` edges $(u \to v)$ whenever `v` declares `u` in `dependencies`
          with a satisfied SemVer constraint (directed supplier -> consumer).
        """
        caps = (
            self.list_capabilities()
            if include_all_versions
            else [self._by_identity[k][0] for k in sorted(self._by_identity.keys())]
        )

        def _extract_schema(contract: Mapping[str, Any]) -> str:
            raw_s = contract.get("schema")
            if isinstance(raw_s, str) and raw_s and raw_s != CONTRACT_SCHEMA_DEFAULT:
                return raw_s
            props = contract.get("properties")
            if isinstance(props, Mapping):
                sprop = props.get("schema")
                if isinstance(sprop, Mapping):
                    enum_v = sprop.get("enum")
                    if isinstance(enum_v, list) and len(enum_v) == 1 and isinstance(enum_v[0], str):
                        return enum_v[0]
            return str(raw_s or contract.get("type") or "object")

        def _extract_invariants(env: Mapping[str, Any]) -> set[str]:
            out_inv: set[str] = set()
            for item in env.get("invariants") or []:
                if isinstance(item, str):
                    out_inv.add(item)
                elif isinstance(item, Mapping):
                    lbl = item.get("id") or item.get("name")
                    if isinstance(lbl, str):
                        out_inv.add(lbl)
            oc = env.get("output_contract") or {}
            for g in oc.get("guaranteed_invariants") or []:
                if isinstance(g, str):
                    out_inv.add(g)
            return out_inv

        def _contracts_compatible(u_env: Mapping[str, Any], v_env: Mapping[str, Any]) -> tuple[bool, str]:
            u_out = u_env["output_contract"]
            v_in = v_env["input_contract"]
            u_schema = _extract_schema(u_out)
            v_schema = _extract_schema(v_in)
            generic = {CONTRACT_SCHEMA_DEFAULT, "object", "any", ""}
            if u_schema in generic or v_schema in generic or u_schema != v_schema:
                return False, ""
            u_prov = set(u_out.get("provided_fields") or u_out.get("required") or [])
            v_req = set(v_in.get("required_fields") or v_in.get("required") or [])
            if v_req and u_prov and not (v_req <= u_prov):
                return False, ""
            u_ft = u_out.get("field_types")
            v_ft = v_in.get("field_types")
            if isinstance(u_ft, Mapping) and isinstance(v_ft, Mapping):
                for fk in v_req:
                    t_in = v_ft.get(fk)
                    t_out = u_ft.get(fk)
                    if t_in is not None and t_in != "any" and t_out != t_in:
                        return False, ""
            v_req_invs = set(v_in.get("required_invariants") or [])
            if v_req_invs and not (v_req_invs <= _extract_invariants(u_env)):
                return False, ""
            return True, u_schema

        nodes: list[dict[str, Any]] = []
        node_ids: list[str] = []
        adj_undirected: dict[str, set[str]] = {}
        for cap in caps:
            nid = f"{cap.identity}@{cap.version}"
            node_ids.append(nid)
            adj_undirected[nid] = set()
            nodes.append(
                {
                    "dependency_count": len(cap.envelope["dependencies"]),
                    "envelope_sha256": cap.envelope_sha256,
                    "identity": cap.identity,
                    "input_schema": _extract_schema(cap.envelope["input_contract"]),
                    "invariant_count": len(cap.envelope["invariants"]),
                    "node_id": nid,
                    "output_schema": _extract_schema(cap.envelope["output_contract"]),
                    "repo_dir": cap.repo_root.name,
                    "source_repository": str(cap.envelope["source_repository"]),
                    "version": cap.version,
                }
            )

        edges: list[dict[str, Any]] = []
        contract_edge_count = 0
        dep_edge_count = 0
        for u in caps:
            u_id = f"{u.identity}@{u.version}"
            for v in caps:
                if u.identity == v.identity:
                    continue
                v_id = f"{v.identity}@{v.version}"
                ok_c, matched_schema = _contracts_compatible(u.envelope, v.envelope)
                if ok_c:
                    edges.append(
                        {
                            "dst": v_id,
                            "edge_kind": "contract_compatible",
                            "schema": matched_schema,
                            "src": u_id,
                        }
                    )
                    contract_edge_count += 1
                    adj_undirected[u_id].add(v_id)
                    adj_undirected[v_id].add(u_id)
                for dep in v.envelope["dependencies"]:
                    if dep["identity"] == u.identity and version_satisfies(
                        u.semver, dep.get("version_constraint", dep.get("version"))
                    ):
                        edges.append(
                            {
                                "dst": v_id,
                                "edge_kind": "declared_dependency",
                                "schema": str(dep.get("version_constraint", dep.get("version"))),
                                "src": u_id,
                            }
                        )
                        dep_edge_count += 1
                        adj_undirected[u_id].add(v_id)
                        adj_undirected[v_id].add(u_id)

        edges.sort(key=lambda e: (e["src"], e["dst"], e["edge_kind"], e["schema"]))

        # Weakly connected components count.
        visited: set[str] = set()
        components = 0
        for nid in node_ids:
            if nid in visited:
                continue
            components += 1
            stack = [nid]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                stack.extend(adj_undirected[cur] - visited)

        repos = sorted({n["repo_dir"] for n in nodes})
        graph: dict[str, Any] = {
            "contract_edge_count": contract_edge_count,
            "dependency_edge_count": dep_edge_count,
            "edge_count": len(edges),
            "edges": edges,
            "node_count": len(nodes),
            "nodes": nodes,
            "repositories": repos,
            "repository_count": len(repos),
            "schema": "vl.ecosystem-capability-graph.v1",
            "weakly_connected_components": components,
        }
        graph["graph_digest"] = domain_digest("vl.ecosystem-capability-graph.v1", graph)
        return graph

    def get(
        self,
        identity: str,
        *,
        version_constraint: str | None = None,
    ) -> RegisteredCapability:
        """Resolve a capability by exact identity and optional SemVer constraint (highest compatible)."""
        bucket = self._by_identity.get(identity)
        if not bucket:
            raise CapabilityDependencyError(f"Capability {identity!r} not found in resolver registry.")
        if version_constraint is None:
            return bucket[0]
        validate_version_constraint(version_constraint)
        for item in bucket:
            if version_satisfies(item.semver, version_constraint):
                return item
        available = [str(item.semver) for item in bucket]
        raise CapabilityCompatibilityError(
            f"No registered version of {identity!r} satisfies {version_constraint!r} (available: {available})."
        )

    def match_intention(
        self,
        intention: str | Mapping[str, Any],
        *,
        version_constraint: str | None = None,
        require_host_compatible: bool = True,
    ) -> list[tuple[int, RegisteredCapability]]:
        """Rank registered capabilities matching a structured or string `intention` query."""
        q_identity: str | None = None
        q_domain = ""
        q_operation = ""
        q_tags: set[str] = set()
        q_terms: set[str] = set()

        if type(intention) is str:
            s = intention.strip()
            if s in self._by_identity:
                q_identity = s
            q_terms.update(_tokenize_intention(s))
            q_operation = s.lower()
        elif isinstance(intention, Mapping):
            if _is_non_empty_str(intention.get("identity")):
                q_identity = str(intention["identity"]).strip()
            if _is_non_empty_str(intention.get("domain")):
                q_domain = str(intention["domain"]).strip().lower()
                q_terms.update(_tokenize_intention(q_domain))
            if _is_non_empty_str(intention.get("operation")):
                q_operation = str(intention["operation"]).strip().lower()
                q_terms.update(_tokenize_intention(q_operation))
            if _is_non_empty_str(intention.get("kind")):
                q_operation = q_operation or str(intention["kind"]).strip().lower()
                q_terms.update(_tokenize_intention(str(intention["kind"])))
            for t in intention.get("tags", []) or []:
                if _is_non_empty_str(t):
                    q_tags.add(str(t).strip().lower())
                    q_terms.update(_tokenize_intention(str(t)))
            for k in ("goal", "summary", "description", "query"):
                v = intention.get(k)
                if _is_non_empty_str(v):
                    q_terms.update(_tokenize_intention(str(v)))
        else:
            raise CapabilityValidationError("intention query must be a string or mapping.")

        if q_identity is not None:
            reg = self.get(q_identity, version_constraint=version_constraint)
            if require_host_compatible:
                check_host_compatibility(reg.envelope, self.host_profile)
                check_resource_requirements(reg.envelope, self.host_profile)
            return [(10_000, reg)]

        scored: list[tuple[int, RegisteredCapability]] = []
        for reg in self.list_capabilities():
            if version_constraint is not None and not version_satisfies(reg.semver, version_constraint):
                continue
            if require_host_compatible:
                try:
                    check_host_compatibility(reg.envelope, self.host_profile)
                    check_resource_requirements(reg.envelope, self.host_profile)
                except (CapabilityCompatibilityError, CapabilityResourceError):
                    continue
            env_domain, env_ops, env_tags, env_terms = _extract_envelope_intention_terms(reg.envelope)
            score = 0
            if q_domain and q_domain == env_domain:
                score += 50
            if q_operation and q_operation in env_ops:
                score += 100
            tag_hits = len(q_tags & env_tags)
            score += 20 * tag_hits
            term_hits = len(q_terms & env_terms)
            score += 5 * term_hits
            if score > 0:
                scored.append((score, reg))

        scored.sort(key=lambda pair: (-pair[0], pair[1].identity, pair[1].semver))
        # Deduplicate keeping highest-scoring highest-version per identity
        best_by_id: dict[str, tuple[int, RegisteredCapability]] = {}
        for score, reg in scored:
            prev = best_by_id.get(reg.identity)
            if prev is None or (score, reg.semver) > (prev[0], prev[1].semver):
                best_by_id[reg.identity] = (score, reg)
        ranked = sorted(best_by_id.values(), key=lambda pair: (-pair[0], pair[1].identity))
        return ranked

    def resolve_dependency_dag(
        self,
        identity: str,
        *,
        version_constraint: str | None = None,
        check_host: bool = True,
    ) -> list[RegisteredCapability]:
        """Resolve the transitive dependency DAG in topological execution order (leaves first, target last).

        Detects cycles (`CapabilityCycleError`), missing dependencies (`CapabilityDependencyError`),
        version incompatibilities (`CapabilityCompatibilityError`), and host resource/compatibility
        violations (`CapabilityResourceError` / `CapabilityCompatibilityError`).
        """
        root_cap = self.get(identity, version_constraint=version_constraint)
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited
        stack: list[str] = []
        chosen: dict[str, RegisteredCapability] = {}
        order: list[RegisteredCapability] = []

        def dfs(cap: RegisteredCapability) -> None:
            cid = cap.identity
            st = state.get(cid, 0)
            if st == 1:
                cycle_start = stack.index(cid)
                cycle_path = " -> ".join([*stack[cycle_start:], cid])
                raise CapabilityCycleError(f"Dependency cycle detected: {cycle_path}")
            if st == 2:
                return

            if check_host:
                check_host_compatibility(cap.envelope, self.host_profile)
                check_resource_requirements(cap.envelope, self.host_profile)

            state[cid] = 1
            stack.append(cid)
            chosen[cid] = cap

            for dep in cap.envelope["dependencies"]:
                dep_id = dep["identity"]
                dep_constraint = dep.get("version_constraint", dep.get("version"))
                is_optional = bool(dep.get("optional", False))
                if dep_id in state and state[dep_id] == 1:
                    cycle_start = stack.index(dep_id)
                    cycle_path = " -> ".join([*stack[cycle_start:], dep_id])
                    raise CapabilityCycleError(f"Dependency cycle detected: {cycle_path}")
                try:
                    dep_cap = self.get(dep_id, version_constraint=dep_constraint)
                except CapabilityDependencyError:
                    if is_optional:
                        continue
                    raise
                if dep_id in chosen and chosen[dep_id].semver != dep_cap.semver:
                    if not version_satisfies(chosen[dep_id].semver, dep_constraint):
                        raise CapabilityCompatibilityError(
                            f"Conflicting version requirements for {dep_id!r}: "
                            f"already selected {chosen[dep_id].version}, "
                            f"{cid!r} requires {dep_constraint!r}."
                        )
                    dep_cap = chosen[dep_id]
                dfs(dep_cap)

            stack.pop()
            state[cid] = 2
            order.append(cap)

        dfs(root_cap)
        return order

    def _reverify_before_execution(self, plan: Sequence[RegisteredCapability]) -> None:
        """Fail-closed TOCTOU re-verification of every envelope digest & artifact hash in the DAG."""
        for cap in plan:
            validate_capability_envelope(
                cap.envelope,
                repo_root=cap.repo_root,
                verify_artifacts=self.verify_artifacts,
                verify_digest=True,
                strict_keys=self.strict_keys,
            )
            check_host_compatibility(cap.envelope, self.host_profile)
            check_resource_requirements(cap.envelope, self.host_profile)

    def _select_executable_artifact(
        self,
        cap: RegisteredCapability,
        *,
        artifact_id: str | None = None,
    ) -> dict[str, Any]:
        arts = cap.envelope["executable_artifacts"]
        if artifact_id is not None:
            for art in arts:
                if art.get("id", art.get("name", art.get("artifact_id"))) == artifact_id:
                    return dict(art)
            raise CapabilityExecutionError(
                f"Artifact {artifact_id!r} not found in capability {cap.identity!r}."
            )
        for preferred_kind in ("python_callable", "cli_command", "python_module"):
            for art in arts:
                if art.get("kind") == preferred_kind:
                    return dict(art)
        raise CapabilityExecutionError(
            f"Capability {cap.identity!r} has no directly executable python_callable, cli_command, or python_module artifact."
        )

    def _invoke_python_callable(
        self,
        cap: RegisteredCapability,
        artifact: Mapping[str, Any],
        payload: Any,
    ) -> Any:
        ep = str(artifact["entrypoint"])
        m = _CALLABLE_ENTRYPOINT_RE.fullmatch(ep)
        bare_func_name: str | None = None
        if m is None:
            if artifact.get("kind") == "python_module" and re.fullmatch(r"\A[A-Za-z_][A-Za-z0-9_]*\Z", ep):
                bare_func_name = ep
                mod_name = f"_vl_mod_{cap.envelope_sha256[:12]}"
                attr_path = ep
            else:
                raise CapabilityExecutionError(f"Invalid python_callable entrypoint {ep!r}.")
        else:
            mod_name, attr_path = m.group(1), m.group(2)

        added_paths: list[str] = []
        raw_pp = artifact.get("pythonpath")
        if raw_pp is None:
            candidates = [cap.repo_root / "python", cap.repo_root / "src", cap.repo_root]
        else:
            candidates = [
                cap.repo_root if entry == "." else _resolve_safe_repo_path(cap.repo_root, entry)
                for entry in raw_pp
            ]
        for cand in candidates:
            if cand.is_dir():
                s = str(cand.resolve())
                if s not in sys.path:
                    sys.path.insert(0, s)
                    added_paths.append(s)

        expected_art = _resolve_safe_repo_path(cap.repo_root, str(artifact["path"]))
        try:
            if bare_func_name is not None:
                iso_name = f"_vl_cap_mod_{cap.envelope_sha256[:12]}_{expected_art.stem}"
                spec = importlib.util.spec_from_file_location(iso_name, str(expected_art))
                if spec is None or spec.loader is None:
                    raise CapabilityArtifactError(f"Unable to load verified module from {expected_art}.")
                module = importlib.util.module_from_spec(spec)
                sys.modules[iso_name] = module
                spec.loader.exec_module(module)
            else:
                existing = sys.modules.get(mod_name)
                if existing is not None:
                    existing_file = getattr(existing, "__file__", None)
                    if existing_file is not None and Path(existing_file).resolve() == expected_art:
                        module = existing
                    else:
                        # Isolate cross-repo module collision by loading directly from verified artifact file.
                        iso_name = f"_vl_cap_{cap.envelope_sha256[:12]}_{mod_name.replace('.', '_')}"
                        spec = importlib.util.spec_from_file_location(iso_name, str(expected_art))
                        if spec is None or spec.loader is None:
                            raise CapabilityArtifactError(f"Unable to load verified module from {expected_art}.")
                        module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(module)
                else:
                    module = importlib.import_module(mod_name)
                    mod_file = getattr(module, "__file__", None)
                    if mod_file is not None:
                        resolved_mod = Path(mod_file).resolve()
                        if resolved_mod != expected_art:
                            raise CapabilityArtifactError(
                                f"Imported module {mod_name!r} resolved to {resolved_mod}, "
                                f"expected verified artifact {expected_art}."
                            )
            fn: Any = module
            for attr in attr_path.split("."):
                fn = getattr(fn, attr)
            if not callable(fn):
                raise CapabilityExecutionError(f"Entrypoint {ep!r} is not callable.")
            return fn(copy.deepcopy(payload))
        except CapabilityProtocolError:
            raise
        except Exception as exc:
            raise CapabilityExecutionError(
                f"Execution of {cap.identity}@{cap.version} ({ep}) failed: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            for s in added_paths:
                if s in sys.path:
                    sys.path.remove(s)

    def _invoke_cli_command(
        self,
        cap: RegisteredCapability,
        artifact: Mapping[str, Any],
        payload: Any,
        *,
        timeout_seconds: float,
    ) -> Any:
        raw_cmd = list(artifact["entrypoint"])
        cmd: list[str] = []
        for tok in raw_cmd:
            if tok == "{python}":
                cmd.append(sys.executable)
            elif tok == "{artifact_path}":
                cmd.append(str(_resolve_safe_repo_path(cap.repo_root, str(artifact["path"]))))
            else:
                cmd.append(str(tok))

        env = os.environ.copy()
        pp_entries: list[str] = []
        raw_pp = artifact.get("pythonpath")
        if raw_pp is None:
            for sub in ("python", "src", "."):
                cand = (cap.repo_root / sub).resolve()
                if cand.is_dir():
                    pp_entries.append(str(cand))
        else:
            for entry in raw_pp:
                cand = cap.repo_root if entry == "." else _resolve_safe_repo_path(cap.repo_root, entry)
                pp_entries.append(str(cand))
        if env.get("PYTHONPATH"):
            pp_entries.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pp_entries)

        stdin_bytes = canonical_bytes(payload)
        try:
            proc = subprocess.run(
                cmd,
                input=stdin_bytes,
                capture_output=True,
                cwd=str(cap.repo_root),
                env=env,
                timeout=timeout_seconds,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CapabilityExecutionError(
                f"CLI capability {cap.identity}@{cap.version} timed out after {timeout_seconds}s."
            ) from exc
        except OSError as exc:
            raise CapabilityExecutionError(
                f"Failed to spawn CLI capability {cap.identity}@{cap.version}: {exc}"
            ) from exc

        if proc.returncode != 0:
            err_tail = proc.stderr.decode("utf-8", errors="replace").strip()[-500:]
            raise CapabilityExecutionError(
                f"CLI capability {cap.identity}@{cap.version} exited with code {proc.returncode}: {err_tail}"
            )
        try:
            return parse_strict_json(proc.stdout)
        except CanonicalError as exc:
            raise CapabilityExecutionError(
                f"CLI capability {cap.identity}@{cap.version} emitted non-JSON output: {exc}"
            ) from exc

    def execute(
        self,
        target: str | Mapping[str, Any],
        payload: Any,
        *,
        version_constraint: str | None = None,
        artifact_id: str | None = None,
    ) -> CapabilityExecutionReceipt:
        """Resolve `target` (capability identity OR intention query), verify DAG + hashes + contracts,
        execute the verified artifact, enforce invariants, and return a sealed execution receipt.
        """
        t0 = time.perf_counter()

        if type(target) is str and target in self._by_identity:
            resolved_identity = target
        else:
            matches = self.match_intention(target, version_constraint=version_constraint, require_host_compatible=True)
            if not matches:
                raise CapabilityDependencyError(f"No compatible capability matches target/intention {target!r}.")
            resolved_identity = matches[0][1].identity

        plan = self.resolve_dependency_dag(
            resolved_identity,
            version_constraint=version_constraint,
            check_host=True,
        )
        self._reverify_before_execution(plan)
        cap = plan[-1]

        # Enforce input_contract strictly BEFORE executing any artifact code.
        validate_contract_payload(cap.envelope["input_contract"], payload, "$input")
        input_sha = sha256_hex(canonical_bytes(payload))

        artifact = self._select_executable_artifact(cap, artifact_id=artifact_id)
        kind = str(artifact["kind"])
        wall_limit = min(
            float(cap.envelope["resource_requirements"].get("max_wall_seconds", self.host_profile.max_wall_seconds)),
            float(self.host_profile.max_wall_seconds),
        )

        if kind in ("python_callable", "python_module"):
            output = self._invoke_python_callable(cap, artifact, payload)
        elif kind == "cli_command":
            output = self._invoke_cli_command(cap, artifact, payload, timeout_seconds=wall_limit)
        else:
            raise CapabilityExecutionError(f"Artifact kind {kind!r} is not directly executable.")

        # Enforce output_contract strictly AFTER execution.
        validate_contract_payload(cap.envelope["output_contract"], output, "$output")
        output_sha = sha256_hex(canonical_bytes(output))

        # Evaluate all declared / machine-checkable invariants fail-closed.
        inv_report = evaluate_invariants(
            cap.envelope["invariants"],
            output=output,
            input_payload=payload,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        dep_plan_meta = [
            {
                "identity": item.identity,
                "version": item.version,
                "source_repository": str(item.envelope["source_repository"]),
                "envelope_sha256": item.envelope_sha256,
            }
            for item in plan
        ]
        body: dict[str, Any] = {
            "schema": CAPABILITY_EXECUTION_RECEIPT_SCHEMA,
            "capability_identity": cap.identity,
            "capability_version": cap.version,
            "envelope_sha256": cap.envelope_sha256,
            "source_repository": str(cap.envelope["source_repository"]),
            "source_revision": str(cap.envelope["source_revision"]),
            "dependency_plan": dep_plan_meta,
            "artifact_id": str(artifact.get("id", artifact.get("name", artifact.get("artifact_id")))),
            "artifact_kind": kind,
            "artifact_path": str(artifact["path"]),
            "artifact_sha256": str(artifact["sha256"]),
            "input_sha256": input_sha,
            "output_sha256": output_sha,
            "invariants_checked": inv_report,
            "verification_evidence": {
                "envelope_digest_verified": True,
                "artifact_hashes_verified": bool(self.verify_artifacts),
                "dependency_dag_acyclic": True,
                "host_compatible": True,
                "input_contract_verified": True,
                "output_contract_verified": True,
                "invariants_verified": True,
                "dependency_count": len(plan) - 1,
            },
            "executed_at": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_ms": elapsed_ms,
            "output": output,
        }
        body["receipt_sha256"] = domain_digest(CAPABILITY_EXECUTION_RECEIPT_SCHEMA, body)
        return CapabilityExecutionReceipt(body)

    def execute_pipeline(
        self,
        steps: Sequence[str | Mapping[str, Any]],
        initial_payload: Any,
        *,
        adapters: Sequence[Callable[[Any], Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Execute a multi-step capability pipeline, sealing every hop with an execution receipt."""
        if not steps:
            raise CapabilityValidationError("Pipeline requires at least one capability step.")
        if adapters is not None and len(adapters) != len(steps):
            raise CapabilityValidationError("adapters length must match steps length.")

        receipts: list[CapabilityExecutionReceipt] = []
        current_payload = initial_payload
        for idx, step in enumerate(steps):
            if adapters is not None and adapters[idx] is not None:
                current_payload = adapters[idx](current_payload)  # type: ignore[misc]
            receipt = self.execute(step, current_payload)
            receipts.append(receipt)
            current_payload = receipt.output

        pipeline_body = {
            "schema": "vl.capability-pipeline-receipt.v1",
            "step_count": len(receipts),
            "steps": [
                {
                    "identity": r.data["capability_identity"],
                    "version": r.data["capability_version"],
                    "envelope_sha256": r.data["envelope_sha256"],
                    "receipt_sha256": r.receipt_sha256,
                    "output_sha256": r.data["output_sha256"],
                }
                for r in receipts
            ],
            "final_output_sha256": receipts[-1].data["output_sha256"],
            "final_output": receipts[-1].output,
        }
        pipeline_body["pipeline_sha256"] = domain_digest("vl.capability-pipeline-receipt.v1", pipeline_body)
        return {
            "pipeline_receipt": pipeline_body,
            "step_receipts": [r.to_dict() for r in receipts],
            "final_output": receipts[-1].output,
        }


__all__ = [
    "CAPABILITY_ENVELOPE_SCHEMA",
    "CAPABILITY_EXECUTION_RECEIPT_SCHEMA",
    "CONTRACT_SCHEMA_DEFAULT",
    "REQUIRED_CAPABILITY_FIELDS",
    "REQUIRED_TOP_LEVEL_KEYS",
    "VALID_ARTIFACT_KINDS",
    "VALID_CONTRACT_TYPES",
    "VALID_INVARIANT_OPS",
    "VALID_NETWORK_POLICIES",
    "CapabilityArtifactError",
    "CapabilityCompatibilityError",
    "CapabilityContractError",
    "CapabilityCycleError",
    "CapabilityDependencyError",
    "CapabilityDigestError",
    "CapabilityExecutionError",
    "CapabilityExecutionReceipt",
    "CapabilityInvariantError",
    "CapabilityProtocolError",
    "CapabilityResolver",
    "CapabilityResourceError",
    "CapabilityValidationError",
    "RegisteredCapability",
    "RuntimeHostProfile",
    "SemVer",
    "canonical_envelope_bytes",
    "canonical_envelope_json",
    "check_host_compatibility",
    "check_resource_requirements",
    "compute_envelope_sha256",
    "compute_file_sha256",
    "evaluate_invariants",
    "load_capability_envelope",
    "parse_semver",
    "seal_capability_envelope",
    "strip_envelope_digest",
    "validate_capability_envelope",
    "validate_contract_payload",
    "validate_contract_spec",
    "validate_version_constraint",
    "verify_envelope_sha256",
    "verify_execution_receipt",
    "version_satisfies",
]
