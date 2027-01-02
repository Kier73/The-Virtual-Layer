r"""Canonical Cross-Repository Capability Envelope Normalizer, Resealer & Conformance Auditor.

Completes `CORE_SYSTEM_GRADUATION_AUDIT_2026-12-30.md` Priority #5 by providing one
authoritative, zero-float, fail-closed tool that:
  1. Normalizes `vl.capability-envelope.v1` contract metadata so every manifest satisfies
     BOTH `vl.capability_protocol` (runtime JSON-Schema + structured invariants) AND
     `ifs_verify.capability_inheritance` (strict typed `field_types` / `required_fields` /
     `provided_fields` / `media_type` / invariant sets) without stripping runtime invariants.
  2. Refuses any floating-point value or JSON-Schema `"number"` / `"float"` / `"double"`
     wire declaration fail-closed (never coerces or rounds floats).
  3. Recomputes exact artifact SHA-256 digests (and `size_bytes` when present) strictly
     within `repo_root`, deterministically reseals `provenance.envelope_sha256`, and writes
     LF-only canonical UTF-8 JSON.
  4. Audits an entire multi-repository workspace across BOTH `vl.capability_protocol` and
     (when available) `ifs_verify.capability_inheritance` + `ifs_verify.capability_contract_adapter`.

Governing Conformance Invariant:
$$\forall m \in \mathcal{M}_{\text{workspace}}:\quad
  \mathcal{V}_{\text{TVL}}(m) \;\land\; \mathcal{V}_{\text{IFS}}(m) \;\land\;
  \mathcal{V}_{\text{adapter}}(m) \;\land\; \neg\operatorname{has\_float}(m).$$
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vl.capability_protocol import (
    CAPABILITY_ENVELOPE_SCHEMA,
    CONTRACT_SCHEMA_DEFAULT,
    CapabilityArtifactError,
    CapabilityResolver,
    CapabilityValidationError,
    compute_envelope_sha256,
    compute_file_sha256,
    validate_capability_envelope,
)

JSON_SCHEMA_TO_FIELD_TYPE: dict[str, str] = {
    "integer": "int",
    "string": "str",
    "boolean": "bool",
    "array": "list",
    "object": "dict",
    "any": "any",
    "null": "any",
}

VALID_FIELD_TYPES: frozenset[str] = frozenset({"int", "str", "bool", "list", "dict", "any"})


def contains_float(value: Any) -> bool:
    """Return True iff any Python float appears anywhere inside `value`."""
    if isinstance(value, float):
        return True
    if isinstance(value, Mapping):
        return any(contains_float(k) or contains_float(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(contains_float(item) for item in value)
    return False


def _assert_no_float_wire_types(value: Any, label: str, path: str = "$") -> None:
    """Fail closed if any JSON-Schema property permits floating-point numbers."""
    if isinstance(value, Mapping):
        raw_type = value.get("type")
        if raw_type == "number" or (isinstance(raw_type, list) and "number" in raw_type):
            raise CapabilityValidationError(
                f"{label} declares forbidden floating-point wire type at {path}."
            )
        fmt = value.get("format")
        if isinstance(fmt, str) and fmt in {"float", "double"}:
            raise CapabilityValidationError(
                f"{label} declares forbidden floating-point wire format {fmt!r} at {path}."
            )
        for key, child in value.items():
            _assert_no_float_wire_types(child, label, f"{path}.{key}")
    elif isinstance(value, list):
        for idx, child in enumerate(value):
            _assert_no_float_wire_types(child, label, f"{path}[{idx}]")


def _map_property_schema_to_field_type(prop_spec: Any, label: str) -> str:
    """Map a single JSON-Schema property descriptor to a strict IFS/VL `field_types` tag."""
    if not isinstance(prop_spec, Mapping):
        return "any"
    raw_type = prop_spec.get("type")
    if isinstance(raw_type, str):
        if raw_type == "number":
            raise CapabilityValidationError(
                f"{label} uses forbidden floating-point type 'number'."
            )
        if raw_type in JSON_SCHEMA_TO_FIELD_TYPE:
            return JSON_SCHEMA_TO_FIELD_TYPE[raw_type]
        if raw_type in VALID_FIELD_TYPES:
            return raw_type
        raise CapabilityValidationError(f"{label} has unsupported property type {raw_type!r}.")
    if isinstance(raw_type, list):
        if "number" in raw_type:
            raise CapabilityValidationError(
                f"{label} union type permits forbidden 'number'."
            )
        non_null = [t for t in raw_type if t != "null"]
        if len(non_null) == 1 and non_null[0] in JSON_SCHEMA_TO_FIELD_TYPE and "null" not in raw_type:
            return JSON_SCHEMA_TO_FIELD_TYPE[non_null[0]]
        return "any"
    return "any"


def normalize_contract_block(
    contract: Mapping[str, Any],
    *,
    role: str,
    default_schema: str = CONTRACT_SCHEMA_DEFAULT,
) -> dict[str, Any]:
    """Normalize an `input_contract` or `output_contract` without losing runtime constraints."""
    if role not in ("input", "output"):
        raise ValueError(f"role must be 'input' or 'output', got {role!r}")
    label = f"{role}_contract"
    if not isinstance(contract, Mapping) or not contract:
        raise CapabilityValidationError(f"{label} must be a non-empty JSON object.")
    _assert_no_float_wire_types(contract, label)

    out = copy.deepcopy(dict(contract))
    if not isinstance(out.get("schema"), str) or not out["schema"].strip():
        out["schema"] = default_schema
    if not isinstance(out.get("media_type"), str) or not out["media_type"].strip():
        out["media_type"] = "application/json"

    field_key = "required_fields" if role == "input" else "provided_fields"
    inv_key = "required_invariants" if role == "input" else "guaranteed_invariants"

    # Derive canonical field list from existing field_key or JSON-Schema `required` / `properties`.
    props = out.get("properties") if isinstance(out.get("properties"), Mapping) else {}
    existing_fields = out.get(field_key)
    if isinstance(existing_fields, list):
        fields_list = list(dict.fromkeys(str(f) for f in existing_fields if isinstance(f, str) and f))
    elif isinstance(out.get("required"), list):
        fields_list = list(dict.fromkeys(str(f) for f in out["required"] if isinstance(f, str) and f))
    elif role == "output" and props:
        fields_list = sorted(str(k) for k in props)
    else:
        fields_list = []
    out[field_key] = fields_list

    # Derive/merge `field_types` strictly from existing declarations + JSON-Schema `properties`.
    raw_ft = out.get("field_types")
    field_types: dict[str, str] = {}
    if isinstance(raw_ft, Mapping):
        for fname, ftype in raw_ft.items():
            if not isinstance(fname, str) or not fname:
                raise CapabilityValidationError(f"{label}.field_types contains empty key.")
            if ftype not in VALID_FIELD_TYPES:
                raise CapabilityValidationError(
                    f"{label}.field_types[{fname!r}] unsupported type {ftype!r}."
                )
            field_types[fname] = ftype
    for pname, pspec in props.items():
        if str(pname) not in field_types:
            field_types[str(pname)] = _map_property_schema_to_field_type(
                pspec, f"{label}.properties.{pname}"
            )
    for fname in fields_list:
        if fname not in field_types:
            field_types[fname] = "any"
    out["field_types"] = dict(sorted(field_types.items()))

    existing_invs = out.get(inv_key)
    if isinstance(existing_invs, list):
        out[inv_key] = [str(x) for x in existing_invs if isinstance(x, str) and x.strip()]
    else:
        out[inv_key] = []

    return out


def canonicalize_and_reseal_envelope(
    envelope: Mapping[str, Any],
    *,
    repo_root: str | Path,
    refresh_artifacts: bool = True,
    default_input_schema: str = CONTRACT_SCHEMA_DEFAULT,
    default_output_schema: str = CONTRACT_SCHEMA_DEFAULT,
) -> dict[str, Any]:
    """Canonicalize contracts, refresh artifact SHA-256s, and deterministically reseal envelope."""
    if not isinstance(envelope, Mapping):
        raise CapabilityValidationError("Envelope must be a JSON object.")
    if contains_float(envelope):
        raise CapabilityValidationError("Envelope contains forbidden floating-point values.")

    doc = copy.deepcopy(dict(envelope))
    if doc.get("schema") != CAPABILITY_ENVELOPE_SCHEMA:
        raise CapabilityValidationError(f"Unsupported schema: {doc.get('schema')!r}.")

    doc["input_contract"] = normalize_contract_block(
        doc["input_contract"], role="input", default_schema=default_input_schema
    )
    doc["output_contract"] = normalize_contract_block(
        doc["output_contract"], role="output", default_schema=default_output_schema
    )

    root_path = Path(repo_root).resolve()
    if refresh_artifacts:
        arts = doc.get("executable_artifacts")
        if not isinstance(arts, list) or not arts:
            raise CapabilityValidationError("executable_artifacts must be a non-empty list.")
        for idx, art in enumerate(arts):
            if not isinstance(art, dict):
                raise CapabilityValidationError(f"executable_artifacts[{idx}] must be an object.")
            rel_path = art.get("path")
            if not isinstance(rel_path, str) or not rel_path.strip():
                raise CapabilityValidationError(f"executable_artifacts[{idx}].path missing.")
            target = (root_path / rel_path).resolve()
            try:
                target.relative_to(root_path)
            except ValueError as exc:
                raise CapabilityArtifactError(
                    f"Artifact path {rel_path!r} escapes repo root {root_path}."
                ) from exc
            if not target.is_file():
                raise CapabilityArtifactError(f"Artifact file missing: {target}")
            art["sha256"] = compute_file_sha256(target)
            if "size_bytes" in art:
                art["size_bytes"] = target.stat().st_size
            # Ensure both `id` and `artifact_id` consumers stay compatible if `artifact_id` was used alone.
            if "id" not in art and "name" not in art and isinstance(art.get("artifact_id"), str):
                art["id"] = art["artifact_id"]

    prov = doc.get("provenance")
    if not isinstance(prov, dict):
        raise CapabilityValidationError("provenance must be a JSON object.")
    prov.pop("envelope_sha256", None)
    prov["envelope_sha256"] = compute_envelope_sha256(doc)
    doc["provenance"] = prov

    # Validate immediately against canonical TVL validator before returning.
    validate_capability_envelope(doc, repo_root=root_path, verify_artifacts=True)
    return doc


def write_canonical_manifest_lf(path: str | Path, envelope: Mapping[str, Any]) -> None:
    """Write deterministic sorted-key UTF-8 JSON with strict LF line endings."""
    if contains_float(envelope):
        raise CapabilityValidationError("Refusing to write envelope containing floats.")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(envelope, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    p.write_bytes(payload.encode("utf-8"))


def discover_capability_roots(workspace_root: str | Path) -> list[Path]:
    """Discover all repository and nested capability roots under `workspace_root`."""
    root = Path(workspace_root).resolve()
    roots: set[Path] = set()
    repo_dirs = [root] + [
        d for d in sorted(root.iterdir()) if d.is_dir() and (d / ".git").exists()
    ]
    for d in repo_dirs:
        if (d / "capabilities").is_dir():
            roots.add(d.resolve())
        for child in sorted(d.iterdir()):
            if child.is_dir() and not (child / ".git").exists() and (child / "capabilities").is_dir():
                roots.add(child.resolve())
    return sorted(roots)


def audit_workspace_conformance(
    workspace_root: str | Path,
    *,
    ifs_root: str | Path | None = None,
) -> dict[str, Any]:
    """Audit all capability manifests across `workspace_root` against TVL + IFS validators."""
    root = Path(workspace_root).resolve()
    cap_roots = discover_capability_roots(root)

    tvl_resolver = CapabilityResolver()
    tvl_caps = tvl_resolver.discover(cap_roots, strict=False, scan_children=False)
    tvl_rejected = list(tvl_resolver.rejected_manifests)

    ifs_report: dict[str, Any] | None = None
    ifs_dir = Path(ifs_root).resolve() if ifs_root is not None else (root / "In-Formation-Space-main")
    if (ifs_dir / "ifs_verify" / "capability_inheritance.py").is_file():
        ifs_str = str(ifs_dir)
        if ifs_str not in sys.path:
            sys.path.insert(0, ifs_str)
        from ifs_verify.capability_contract_adapter import (
            scan_capability_manifest_roots,
        )
        from ifs_verify.capability_inheritance import CapabilityExchangeHub
        from ifs_verify.ecosystem_capability_graph import weakly_connected_components

        hub = CapabilityExchangeHub()
        strict_err: str | None = None
        try:
            hub.discover_from_repositories(cap_roots, strict=True)
        except (ValueError, TypeError, KeyError, LookupError, OSError, RuntimeError, ImportError) as exc:
            strict_err = f"{type(exc).__name__}: {exc}"
            hub = CapabilityExchangeHub()
            hub.discover_from_repositories(cap_roots, strict=False)
        graph = hub.compute_capability_graph()
        wccs = weakly_connected_components(graph)
        labelled = [
            (str(cr.relative_to(root)) if cr != root else "The-Virtual-Layer", cr)
            for cr in cap_roots
        ]
        # Avoid double-counting nested repo manifests when root scans children:
        # pass each individual capability root directly so each manifest is audited once.
        cgraph = scan_capability_manifest_roots(labelled)
        ifs_report = {
            "strict_passed": strict_err is None and not hub.rejected and not graph.get("unresolved_dependencies"),
            "strict_error": strict_err,
            "node_count": graph["node_count"],
            "edge_count": graph["edge_count"],
            "quarantined_count": len(hub.rejected),
            "quarantined": list(hub.rejected),
            "unresolved_dependency_count": len(graph.get("unresolved_dependencies", [])),
            "unresolved_dependencies": list(graph.get("unresolved_dependencies", [])),
            "wcc_count": len(wccs),
            "largest_wcc_count": len(wccs[0]) if wccs else 0,
            "largest_wcc_ratio_ppm": ((len(wccs[0]) * 1_000_000) // graph["node_count"]) if (wccs and graph["node_count"]) else 0,
            "contract_refused_count": int(cgraph.get("refused_count", 0)),
            "contract_refused": [
                {"identity": r.get("identity"), "reason": r.get("reason")}
                for r in cgraph.get("refused", [])
            ],
            "graph_digest": graph.get("graph_digest", ""),
        }

    all_passed = (
        len(tvl_rejected) == 0
        and (
            ifs_report is None
            or (
                ifs_report["strict_passed"]
                and ifs_report["quarantined_count"] == 0
                and ifs_report["unresolved_dependency_count"] == 0
                and ifs_report["contract_refused_count"] == 0
            )
        )
    )
    summary = {
        "schema": "vl.capability-conformance-audit.v1",
        "workspace_root": str(root),
        "capability_root_count": len(cap_roots),
        "tvl_valid_count": len(tvl_caps),
        "tvl_rejected_count": len(tvl_rejected),
        "tvl_rejected": tvl_rejected,
        "ifs_audit": ifs_report,
        "all_conformance_passed": all_passed,
    }
    summary["audit_digest"] = hashlib.sha256(
        json.dumps(summary, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Canonical VL capability conformance auditor & resealer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="Audit all capability manifests across a workspace.")
    p_audit.add_argument("workspace_root", type=Path)
    p_audit.add_argument("--ifs-root", type=Path, default=None)

    p_reseal = sub.add_parser("reseal", help="Normalize and reseal a capability manifest in place.")
    p_reseal.add_argument("manifest_path", type=Path)
    p_reseal.add_argument("--repo-root", type=Path, required=True)
    p_reseal.add_argument("--no-refresh-artifacts", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "audit":
        report = audit_workspace_conformance(args.workspace_root, ifs_root=args.ifs_root)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["all_conformance_passed"] else 1
    if args.cmd == "reseal":
        raw = json.loads(args.manifest_path.read_text(encoding="utf-8"))
        sealed = canonicalize_and_reseal_envelope(
            raw,
            repo_root=args.repo_root,
            refresh_artifacts=not args.no_refresh_artifacts,
        )
        write_canonical_manifest_lf(args.manifest_path, sealed)
        print(json.dumps({"manifest": str(args.manifest_path), "envelope_sha256": sealed["provenance"]["envelope_sha256"]}))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
