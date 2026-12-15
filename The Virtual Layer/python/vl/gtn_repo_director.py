r"""GitHub Actions GTN Model Director & Audited In-Repo Coder (`vl.gtn_repo_director`).

Standalone zero-float controller that loads the repository-resident 3-model Master-Sealed
GTN pack (`models/gtn_repo_pack/`), communicates with and directs it via CLI or live
GitHub Actions (`workflow_dispatch` / `issue_comment`), and supports **cryptographically
audited in-repo coding** inside the allowlisted `generated_by_gtn/` sandbox.

Security & Verification Gates (Fail-Closed):
  1. Triple Master Seal (`(I*)^8` + 5-adic + SHA-256) verified on all 3 `.gtn` models.
  2. Strict path confinement: generated code is ONLY permitted in `generated_by_gtn/<name>.py`
     where `<name>` matches `^[a-z][a-z0-9_]{1,40}$` (no path traversal, no overwrite outside sandbox).
  3. Non-Abelian `(I*)^8` causal stage order:
     `VERIFY_GTN_SEALS -> ROUTE_AND_SYNTH -> AST_ZERO_FLOAT_AUDIT -> RUN_PYTEST -> SHEAF_H1_CONSENSUS -> DUAL_AUDIT_SEAL`
  4. AST audit: zero syntax errors, zero `SyntaxWarning`, zero `eval`/`exec`, zero float literals.
  5. Real `pytest -W error::SyntaxWarning` execution on the generated test suite.
  6. Dual-auditor sign-off (`verifiers/audit.py` + `verifiers/audit.mjs`) on the emitted `KeyStateCapsule`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Sequence
import warnings

from vl.canonical import domain_digest, validate_canonical_metadata_v1
from vl.capsule import KeyStateCapsule
from vl.gtn_continuous_pipeline import run_continuous_gtn_cycle
from vl.gtn_repo_pack import GTNRepoPackRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACK_DIR = REPO_ROOT / "models" / "gtn_repo_pack"
GENERATED_SANDBOX_DIR = REPO_ROOT / "generated_by_gtn"
AUDIT_PY_PATH = REPO_ROOT / "verifiers" / "audit.py"
AUDIT_MJS_PATH = REPO_ROOT / "verifiers" / "audit.mjs"

_SAFE_MODULE_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
VALID_DIRECTIVES = frozenset(
    {
        "embed_route",
        "score_code",
        "polyploid_compose",
        "synthesize_and_audit_module",
        "continuous_cycle",
    }
)


class DirectorSecurityError(ValueError):
    """Fail-closed security or verification refusal in GTNRepoDirector."""


# ---------------------------------------------------------------------------
# Standalone Dual-Auditor Helper (audit.py + audit.mjs)
# ---------------------------------------------------------------------------
def _load_audit_py() -> Any:
    spec = importlib.util.spec_from_file_location("vl_audit_director", str(AUDIT_PY_PATH))
    if spec is None or spec.loader is None:
        raise DirectorSecurityError(f"Cannot load verifier {AUDIT_PY_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dual_audit_capsule_standalone(capsule_dict: dict[str, Any]) -> dict[str, Any]:
    """Validate a KeyStateCapsule with BOTH verifiers/audit.py and verifiers/audit.mjs."""
    validate_canonical_metadata_v1(capsule_dict)
    audit_py = _load_audit_py()
    py_res = audit_py.audit_key_state_capsule(capsule_dict)

    mjs_digest = ""
    mjs_checked = False
    if AUDIT_MJS_PATH.is_file():
        js = (
            f"import {{ auditKeyStateCapsule }} from {json.dumps(AUDIT_MJS_PATH.resolve().as_uri())};\n"
            f"const bundle = {json.dumps(capsule_dict)};\n"
            "console.log(JSON.stringify(auditKeyStateCapsule(bundle)));\n"
        )
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", js],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise DirectorSecurityError(f"audit.mjs rejected capsule: {proc.stderr or proc.stdout}")
        mjs_res = json.loads(proc.stdout)
        mjs_digest = mjs_res["capsule_digest"]
        mjs_checked = True
        if py_res["capsule_digest"] != mjs_digest:
            raise DirectorSecurityError("audit.py and audit.mjs capsule_digest mismatch")

    return {
        "audit_py_digest": py_res["capsule_digest"],
        "audit_mjs_digest": mjs_digest,
        "audit_mjs_checked": mjs_checked,
        "dual_auditor_parity": mjs_checked and (py_res["capsule_digest"] == mjs_digest),
    }


# ---------------------------------------------------------------------------
# AST Zero-Float & Safety Auditor
# ---------------------------------------------------------------------------
def audit_python_source_strict(src: str, filename: str) -> dict[str, Any]:
    """Verify Python source has zero syntax errors, zero SyntaxWarnings, zero eval/exec, zero float literals."""
    violations: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SyntaxWarning)
            tree = ast.parse(src, filename=filename)
    except SyntaxError as exc:
        return {"ok": False, "violations": [f"SYNTAX_ERROR:{filename}:{exc.lineno}"]}

    for w in caught:
        if issubclass(w.category, SyntaxWarning):
            violations.append(f"SYNTAX_WARNING:{filename}:{w.lineno}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("eval", "exec", "__import__", "compile", "float", "complex"):
                violations.append(f"FORBIDDEN_CALL:{filename}:{node.func.id}:{node.lineno}")
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            violations.append(f"FLOAT_LITERAL:{filename}:{node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            violations.append(f"TRUE_DIV_FLOAT:{filename}:{node.lineno}")
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            violations.append(f"TRUE_DIV_FLOAT:{filename}:{node.lineno}")

    return {"ok": len(violations) == 0, "violations": violations}


# ---------------------------------------------------------------------------
# Domain-Guided Zero-Float Module & Test Synthesizer
# ---------------------------------------------------------------------------
def _synthesize_domain_module_and_test(
    module_name: str,
    domain: str,
    prompt: str,
    route_digest: str,
    base_model_sha256: str,
    *,
    import_prefix: str = "generated_by_gtn.",
) -> tuple[str, str]:
    """Generate a deterministic, strictly zero-float Python module + pytest test suite
    guided by the GTN model's semantic domain routing."""
    safe_prompt = re.sub(r"[^A-Za-z0-9 _.,:/-]", "", prompt)[:120]
    header_doc = (
        f'"""GTN-Directed Zero-Float Module: `{module_name}` (domain: `{domain}`).\n\n'
        f"Directed prompt: {safe_prompt}\n"
        f"GTN route digest: {route_digest}\n"
        f"Bound EG2 GTN SHA-256: {base_model_sha256}\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        "from typing import Sequence\n\n"
        f"GTN_DOMAIN = {domain!r}\n"
        f"GTN_ROUTE_DIGEST = {route_digest!r}\n"
        f"GTN_BASE_SHA256 = {base_model_sha256!r}\n\n"
    )

    if domain == "math_lean":
        mod_body = (
            "def fwht8_int(vec: Sequence[int]) -> list[int]:\n"
            '    """Multiplier-free Sylvester FWHT_8 over Z (satisfies ||H_8 x||^2 = 8 ||x||^2)."""\n'
            "    if len(vec) != 8:\n"
            '        raise ValueError("fwht8_int requires exactly 8 integers")\n'
            "    out = [int(v) for v in vec]\n"
            "    h = 1\n"
            "    while h < 8:\n"
            "        step = h << 1\n"
            "        for i in range(0, 8, step):\n"
            "            for j in range(i, i + h):\n"
            "                a, b = out[j], out[j + h]\n"
            "                out[j] = a + b\n"
            "                out[j + h] = a - b\n"
            "        h = step\n"
            "    return out\n\n"
            "def verify_parseval_and_involution(vec: Sequence[int]) -> dict[str, int | bool]:\n"
            '    """Check exact integer Parseval isometry and involution H_8(H_8(x)) = 8x."""\n'
            "    y = fwht8_int(vec)\n"
            "    z = fwht8_int(y)\n"
            "    norm_x = sum(int(v) * int(v) for v in vec)\n"
            "    norm_y = sum(int(v) * int(v) for v in y)\n"
            "    return {\n"
            '        "parseval_exact": norm_y == 8 * norm_x,\n'
            '        "involution_exact": z == [8 * int(v) for v in vec],\n'
            '        "norm_x_sq": norm_x,\n'
            '        "norm_y_sq": norm_y,\n'
            "    }\n"
        )
        test_body = (
            f"from {import_prefix}{module_name} import fwht8_int, verify_parseval_and_involution\n\n"
            "def test_gtn_generated_fwht8_parseval_and_involution() -> None:\n"
            "    res = verify_parseval_and_involution([3, -7, 11, 0, -5, 13, 2, -1])\n"
            '    assert res["parseval_exact"] is True\n'
            '    assert res["involution_exact"] is True\n'
            "    assert len(fwht8_int([1, 0, 0, 0, 0, 0, 0, 0])) == 8\n"
        )
    elif domain == "crypto_audit":
        mod_body = (
            "import hashlib\n\n"
            "POW5_13 = 1220703125\n\n"
            "def val5_guard(data: bytes) -> int:\n"
            '    """Pure-integer 5-adic polynomial guard modulo 5^13."""\n'
            "    acc = 1\n"
            "    for b in data:\n"
            "        acc = (acc * 257 + b + 1) % POW5_13\n"
            "    return acc\n\n"
            "def dual_integrity_seal(data: bytes) -> dict[str, str | int]:\n"
            '    """Compute deterministic zero-float SHA-256 + 5-adic guard seal."""\n'
            "    return {\n"
            '        "sha256": hashlib.sha256(data).hexdigest(),\n'
            '        "val5_guard": val5_guard(data),\n'
            '        "byte_length": len(data),\n'
            "    }\n"
        )
        test_body = (
            f"from {import_prefix}{module_name} import dual_integrity_seal, val5_guard\n\n"
            "def test_gtn_generated_crypto_seal_tamper_sensitivity() -> None:\n"
            '    s1 = dual_integrity_seal(b"virtual-layer-gtn-seal")\n'
            '    s2 = dual_integrity_seal(b"virtual-layer-gtn-seak")\n'
            '    assert s1["sha256"] != s2["sha256"]\n'
            '    assert s1["val5_guard"] != s2["val5_guard"]\n'
            '    assert val5_guard(b"") == 1\n'
        )
    elif domain == "net_virtual":
        mod_body = (
            "def validate_strong_etag_range(etag: str, start: int, end: int, total: int) -> dict[str, int | bool]:\n"
            '    """Fail-closed strong-ETag & inclusive HTTP 206 byte-range validator (zero floats)."""\n'
            '    strong = (\n'
            '        len(etag) >= 2\n'
            '        and not etag.startswith("W/")\n'
            '        and etag.startswith(\'"\')\n'
            '        and etag.endswith(\'"\')\n'
            '        and all(ord(c) == 0x21 or (0x23 <= ord(c) <= 0x7E) for c in etag[1:-1])\n'
            '    )\n'
            "    bounds_ok = 0 <= start <= end < total\n"
            "    span = (end - start + 1) if bounds_ok else 0\n"
            "    return {\n"
            '        "admitted": strong and bounds_ok,\n'
            '        "strong_etag": strong,\n'
            '        "bounds_ok": bounds_ok,\n'
            '        "span_bytes": span,\n'
            "    }\n"
        )
        test_body = (
            f"from {import_prefix}{module_name} import validate_strong_etag_range\n\n"
            "def test_gtn_generated_strong_etag_range_validator() -> None:\n"
            '    ok = validate_strong_etag_range(\'"abc123"\', 0, 4095, 1000000)\n'
            '    assert ok["admitted"] is True and ok["span_bytes"] == 4096\n'
            '    weak = validate_strong_etag_range(\'W/"abc123"\', 0, 4095, 1000000)\n'
            '    assert weak["admitted"] is False\n'
        )
    else:  # code_synth (default)
        mod_body = (
            "def canonical_q16_dot(a: Sequence[int], b: Sequence[int]) -> int:\n"
            '    """Bit-exact zero-float Q16.16 dot product with deterministic clamping."""\n'
            "    if len(a) != len(b):\n"
            '        raise ValueError("vector length mismatch")\n'
            "    acc = 0\n"
            "    for x, y in zip(a, b):\n"
            "        acc += int(x) * int(y)\n"
            "    res = acc >> 16\n"
            "    if res > 2147483647:\n"
            "        return 2147483647\n"
            "    if res < -2147483648:\n"
            "        return -2147483648\n"
            "    return res\n\n"
            "def exact_polyploid_roundtrip(base: Sequence[int], delta: Sequence[int]) -> bool:\n"
            '    """Verify bit-exact Z^d polyploid mount + revoke zero-forgetting law."""\n'
            "    mounted = [int(b) + int(d) for b, d in zip(base, delta)]\n"
            "    revoked = [m - int(d) for m, d in zip(mounted, delta)]\n"
            "    return revoked == [int(b) for b in base]\n"
        )
        test_body = (
            f"from {import_prefix}{module_name} import canonical_q16_dot, exact_polyploid_roundtrip\n\n"
            "def test_gtn_generated_q16_dot_and_polyploid_roundtrip() -> None:\n"
            "    assert canonical_q16_dot([65536, 32768], [65536, 65536]) == 98304\n"
            "    assert exact_polyploid_roundtrip([16777216, -4096], [1, 777]) is True\n"
        )

    return header_doc + mod_body, test_body


# ---------------------------------------------------------------------------
# Main Director Entrypoint
# ---------------------------------------------------------------------------
def execute_gtn_directive(
    *,
    directive: str,
    prompt: str,
    pack_dir: Path = DEFAULT_PACK_DIR,
    cartridges: Sequence[str] = (),
    target_file: str = "",
    module_name: str = "",
    sandbox_dir: Path = GENERATED_SANDBOX_DIR,
) -> dict[str, Any]:
    """Execute a directed command against the in-repo 3-model GTN pack and emit a dual-audited receipt."""
    if directive not in VALID_DIRECTIVES:
        raise DirectorSecurityError(f"Unsupported directive {directive!r}; allowed={sorted(VALID_DIRECTIVES)}")

    # Stage 1: Load & fail-closed verify Master Seals on all 3 models
    rt = GTNRepoPackRuntime(pack_dir)
    clean_cartridges = [c.strip() for c in cartridges if c.strip() and c.strip().lower() != "none"]

    result_body: dict[str, Any] = {
        "directive": directive,
        "prompt": prompt[:240],
        "pack_total_bytes": int(rt.manifest["total_pack_bytes"]),
        "eg2_spine_sha256": rt.models["eg2_spine"]["container_sha256"],
        "tier2_lm_sha256": rt.models["tier2_code_lm"]["container_sha256"],
        "polyploid_sha256": rt.models["polyploid_cartridges"]["container_sha256"],
        "all_master_seals_verified": True,
    }

    conflict_h1 = False
    status = "COMMITTED"

    if directive == "embed_route":
        sheaf = rt.compose_cartridges_with_sheaf_check(clean_cartridges)
        if not sheaf["ok"]:
            conflict_h1 = True
            status = "REFUSED_H1_CONFLICT"
            result_body["sheaf_check"] = sheaf
        else:
            route = rt.route_domain(prompt, active_cartridges=clean_cartridges)
            lm_score = rt.score_bytes_tier2(prompt.encode("utf-8"))
            gen_hex = rt.generate_bytes_tier2(prompt.encode("utf-8"), length=16).hex()
            result_body.update(
                {
                    "sheaf_check": sheaf,
                    "routing": route,
                    "tier2_prompt_score": lm_score,
                    "tier2_continuation_hex": gen_hex,
                }
            )

    elif directive == "score_code":
        rel = target_file.strip() or "python/vl/gtn_repo_pack.py"
        repo_resolved = REPO_ROOT.resolve()
        candidate = (repo_resolved / rel).resolve()
        if not candidate.is_relative_to(repo_resolved) or not candidate.is_file():
            raise DirectorSecurityError(f"Target file outside repo or missing: {rel!r}")
        raw = candidate.read_bytes()[:16384]
        lm_score = rt.score_bytes_tier2(raw)
        route = rt.route_domain(raw[:512].decode("utf-8", errors="ignore"))
        result_body.update(
            {
                "target_file": rel,
                "tier2_code_score": lm_score,
                "semantic_routing": route,
            }
        )

    elif directive == "polyploid_compose":
        if not clean_cartridges:
            clean_cartridges = ["math_lean", "crypto_audit"]
        sheaf = rt.compose_cartridges_with_sheaf_check(clean_cartridges)
        if not sheaf["ok"]:
            conflict_h1 = True
            status = "REFUSED_H1_CONFLICT"
            result_body["sheaf_check"] = sheaf
        else:
            base_route = rt.route_domain(prompt)
            mounted_route = rt.route_domain(prompt, active_cartridges=clean_cartridges)
            result_body.update(
                {
                    "sheaf_check": sheaf,
                    "base_routing": base_route,
                    "mounted_routing": mounted_route,
                    "revocation_exact_zero": bool(mounted_route["revocation_exact_zero"]),
                }
            )

    elif directive == "synthesize_and_audit_module":
        mname = module_name.strip() or "gtn_directed_kernel"
        if not _SAFE_MODULE_RE.match(mname):
            raise DirectorSecurityError(f"Unsafe module_name {mname!r}: must match {_SAFE_MODULE_RE.pattern}")

        route = rt.route_domain(prompt)
        routed_domain = route["best_domain"]
        mount_list = clean_cartridges if clean_cartridges else [routed_domain]
        sheaf = rt.compose_cartridges_with_sheaf_check(mount_list)
        if not sheaf["ok"]:
            conflict_h1 = True
            status = "REFUSED_H1_CONFLICT"
            result_body["sheaf_check"] = sheaf
        else:
            mounted_route = rt.route_domain(prompt, active_cartridges=mount_list)
            sandbox_resolved = Path(sandbox_dir).resolve()
            in_default_sandbox = sandbox_resolved == GENERATED_SANDBOX_DIR.resolve()
            import_prefix = "generated_by_gtn." if in_default_sandbox else ""

            mod_src, test_src = _synthesize_domain_module_and_test(
                mname,
                routed_domain,
                prompt,
                mounted_route["embedding_digest"],
                rt.models["eg2_spine"]["container_sha256"],
                import_prefix=import_prefix,
            )
            ast_mod = audit_python_source_strict(mod_src, f"{mname}.py")
            ast_test = audit_python_source_strict(test_src, f"test_{mname}.py")
            lm_code_score = rt.score_bytes_tier2(mod_src.encode("utf-8"))

            mod_path = sandbox_resolved / f"{mname}.py"
            test_path = sandbox_resolved / f"test_{mname}.py"

            # Fail-closed security ordering: NEVER write or execute code that fails AST audit
            if not (ast_mod["ok"] and ast_test["ok"]):
                pytest_rc = -1
                pytest_ok = False
                all_agents_ok = False
                conflict_h1 = True
                status = "REFUSED_AST_AUDIT_FAILED"
            else:
                sandbox_resolved.mkdir(parents=True, exist_ok=True)
                if in_default_sandbox:
                    init_file = sandbox_resolved / "__init__.py"
                    if not init_file.exists():
                        init_file.write_text('"""GTN-directed audited modules."""\n', encoding="utf-8")

                mod_path.write_bytes(mod_src.encode("utf-8"))
                test_path.write_bytes(test_src.encode("utf-8"))

                # Run real pytest -W error::SyntaxWarning on the newly generated test file
                env = dict(os.environ)
                py_paths = [str(REPO_ROOT / "python"), str(REPO_ROOT)]
                if not in_default_sandbox:
                    py_paths.insert(0, str(sandbox_resolved))
                env["PYTHONPATH"] = os.pathsep.join(py_paths)
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "-W", "error::SyntaxWarning", str(test_path)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                pytest_rc = int(proc.returncode)
                pytest_ok = pytest_rc == 0
                all_agents_ok = bool(pytest_ok and mounted_route["revocation_exact_zero"])

                if not all_agents_ok:
                    # Fail-closed: remove unverified files
                    mod_path.unlink(missing_ok=True)
                    test_path.unlink(missing_ok=True)
                    conflict_h1 = True
                    status = "REFUSED_AUDIT_FAILED"

            repo_resolved = REPO_ROOT.resolve()
            if all_agents_ok:
                rel_mod = (
                    str(mod_path.relative_to(repo_resolved)).replace("\\", "/")
                    if mod_path.is_relative_to(repo_resolved)
                    else str(mod_path).replace("\\", "/")
                )
                rel_test = (
                    str(test_path.relative_to(repo_resolved)).replace("\\", "/")
                    if test_path.is_relative_to(repo_resolved)
                    else str(test_path).replace("\\", "/")
                )
            else:
                rel_mod = ""
                rel_test = ""

            result_body.update(
                {
                    "module_name": mname,
                    "routed_domain": routed_domain,
                    "mounted_cartridges": mount_list,
                    "routing": mounted_route,
                    "ast_module_audit": ast_mod,
                    "ast_test_audit": ast_test,
                    "tier2_generated_code_score": lm_code_score,
                    "pytest_returncode": pytest_rc,
                    "pytest_passed": pytest_ok,
                    "generated_module_path": rel_mod,
                    "generated_test_path": rel_test,
                    "generated_module_sha256": hashlib.sha256(mod_src.encode("utf-8")).hexdigest() if all_agents_ok else "",
                }
            )

    elif directive == "continuous_cycle":
        repo_resolved = REPO_ROOT.resolve()
        raw_targets = [t.strip() for t in target_file.split(",") if t.strip()] if target_file.strip() else [
            "python/vl/gtn_repo_pack.py",
            "python/vl/gtn_continuous_pipeline.py",
        ]
        resolved_targets: list[Path] = []
        for rel in raw_targets:
            candidate = (repo_resolved / rel).resolve()
            if not candidate.is_relative_to(repo_resolved) or not candidate.is_file():
                raise DirectorSecurityError(f"Continuous cycle target outside repo or missing: {rel!r}")
            resolved_targets.append(candidate)

        cyc = run_continuous_gtn_cycle(
            rt=rt,
            prompt=prompt,
            observe_files=resolved_targets,
            allowlisted_roots=[repo_resolved],
            cartridges=clean_cartridges,
        )
        if not cyc["ok"]:
            conflict_h1 = True
            status = str(cyc["status"])
            result_body["sheaf_check"] = cyc["sheaf_check"]
            result_body["dag_execution_order"] = cyc["dag_execution_order"]
        else:
            summary = cyc["summary"]
            result_body.update(
                {
                    "cycle_digest": cyc["cycle_digest"],
                    "dag_execution_order": summary["dag_execution_order"],
                    "dag_nodes": summary["dag_nodes"],
                    "byte_vision": summary["byte_vision"],
                    "joint_attention": summary["joint_attention"],
                    "sheaf_check": summary["sheaf_check"],
                    "routing": summary["routing"],
                    "tier2_corpus_score": summary["tier2_corpus_score"],
                    "interaction_plan": summary["interaction_plan"],
                    "event_chain_head": summary["event_chain_head"],
                    "event_count": summary["event_count"],
                }
            )

    result_body["status"] = status
    result_body["conflict_h1"] = conflict_h1
    validate_canonical_metadata_v1(result_body)

    digest = domain_digest("vl.gtn-repo-director.receipt.v1", result_body)
    capsule_dict = KeyStateCapsule.from_gtns_envelope(
        capsule_id=f"gtn-director-{directive}-{digest[:12]}",
        triple_seal_digest=digest,
        codec_profile="gtn_repo_pack_3model_v1",
        container_version="2.2",
        five_adic_bucket=int(rt.manifest["total_pack_bytes"]) % 25,
        rho_ppm=1_000_000 if not conflict_h1 else 0,
        k3_status="true" if not conflict_h1 else "unknown",
        conflict_h1=conflict_h1,
        seal_tag="istar8_2i_u64",
        state_digest=digest,
        resident_bytes=int(rt.manifest["total_pack_bytes"]),
        intention_scope=f"github-actions:gtn-director:{directive}",
    ).to_dict()
    dual_audit = dual_audit_capsule_standalone(capsule_dict)

    return {
        "ok": (not conflict_h1) and bool(dual_audit["dual_auditor_parity"]),
        "status": status,
        "capsule_id": capsule_dict["capsule_id"],
        "payload_digest": digest,
        "dual_audit": dual_audit,
        "result": result_body,
    }


def format_markdown_summary(receipt: dict[str, Any]) -> str:
    res = receipt["result"]
    lines = [
        "## GTN Multi-Model Repo Director — Execution Receipt",
        "",
        f"- **Status:** `{receipt['status']}` (`ok={receipt['ok']}`)",
        f"- **Directive:** `{res['directive']}`",
        f"- **Capsule ID:** `{receipt['capsule_id']}`",
        f"- **Payload Digest:** `{receipt['payload_digest']}`",
        f"- **Dual Auditor Parity (`audit.py` + `audit.mjs`):** `{receipt['dual_audit']['dual_auditor_parity']}`",
        f"- **In-Repo GTN Pack Size:** `{res['pack_total_bytes']:,} B` (3 Master-Sealed `.gtn` models verified)",
    ]
    if "routing" in res:
        rt = res["routing"]
        lines.append(f"- **768-D EG2 Semantic Route:** `{rt['best_domain']}` (Q16 score=`{rt['best_score_q16']}`, margin=`{rt['margin_q16']}`, revocation_exact_zero=`{rt['revocation_exact_zero']}`)")
    if "tier2_prompt_score" in res:
        sc = res["tier2_prompt_score"]
        lines.append(f"- **Native Tier-2 Q16.16 LM Score:** `{sc['milli_bpb']} milli-bpb` (`{sc['top1_acc_ppm']} ppm` top-1)")
    if "generated_module_path" in res and res["generated_module_path"]:
        lines.append(f"- **Audited Generated Module:** `{res['generated_module_path']}` (`sha256={res['generated_module_sha256'][:16]}...`)")
        lines.append(f"- **Audited Generated Test:** `{res['generated_test_path']}` (`pytest_passed={res['pytest_passed']}`)")
    if "cycle_digest" in res:
        bv = res["byte_vision"]
        lines.append(f"- **Continuous E-CPU DAG Nodes:** `{len(res['dag_execution_order'])}` (`event_head={res['event_chain_head'][:16]}...`)")
        lines.append(f"- **Byte Vision Windows:** `{bv['window_count']}` (`{bv['observed_byte_count']} B` observed, `mean_entropy={bv['global_mean_features']['entropy_milli_bits']} milli-bits`)")
        if res.get("joint_attention"):
            top = res["joint_attention"][0]
            lines.append(f"- **Top Joint Attention Target:** `{top['window_id']}` (`sv_residual={top['sv_residual_l1']}`, `tier2_milli_bpb={top['tier2_milli_bpb']}`, `joint={top['joint_attention_score']}`)")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Direct the in-repo 3-model GTN pack.")
    parser.add_argument("--directive", required=True, choices=sorted(VALID_DIRECTIVES))
    parser.add_argument("--prompt", default="prove fwht parseval isometry and verify sha256 seal")
    parser.add_argument("--cartridge", default="none", help="Comma-separated cartridge names or 'none'")
    parser.add_argument("--target-file", default="")
    parser.add_argument("--module-name", default="gtn_directed_kernel")
    parser.add_argument("--out-receipt", default="")
    parser.add_argument("--out-summary", default="")
    args = parser.parse_args(argv)

    carts = [c.strip() for c in args.cartridge.split(",") if c.strip()]
    receipt = execute_gtn_directive(
        directive=args.directive,
        prompt=args.prompt,
        cartridges=carts,
        target_file=args.target_file,
        module_name=args.module_name,
    )
    summary_md = format_markdown_summary(receipt)
    print(summary_md)
    print(json.dumps(receipt, indent=2, sort_keys=True))

    if args.out_receipt:
        p = Path(args.out_receipt)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_summary:
        p = Path(args.out_summary)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(summary_md, encoding="utf-8")

    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
