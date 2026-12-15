"""Standalone tests for the GitHub-resident 3-model GTN Repo Pack & Director.

Runs identically on local workstations AND on GitHub Actions (`ubuntu-latest`) with
zero external ML libraries (stdlib + vl + pytest + node for audit.mjs).
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from vl.gtn_repo_director import (
    DEFAULT_PACK_DIR,
    DirectorSecurityError,
    audit_python_source_strict,
    execute_gtn_directive,
)
from vl.gtn_repo_pack import (
    GTNPackError,
    GTNRepoPackRuntime,
    verify_and_unpack_gtn,
)


def test_gtn_repo_pack_fits_github_and_verifies_master_seals() -> None:
    rt = GTNRepoPackRuntime(DEFAULT_PACK_DIR)
    total_bytes = int(rt.manifest["total_pack_bytes"])
    src_bytes = int(rt.manifest["source_checkpoint_bytes"])

    # Well under GitHub's 50 MiB warning threshold and > 500x smaller than 1.49 GB checkpoint
    assert total_bytes < 5 * 1024 * 1024
    assert src_bytes // total_bytes >= 500
    assert len(rt.models) == 3
    for key in ("eg2_spine", "tier2_code_lm", "polyploid_cartridges"):
        assert rt.models[key]["ok"] is True
        assert rt.models[key]["status"] == "MASTER_SEAL_VERIFIED"
        assert rt.models[key]["total_bytes"] % 64 == 0


def test_gtn_repo_pack_1bit_tamper_and_binding_fail_closed(tmp_path: Path) -> None:
    # 1-bit tamper in Model 1 payload must fail closed
    m1_bytes = bytearray((DEFAULT_PACK_DIR / "eg2_real_spine_opt_ternary.gtn").read_bytes())
    m1_bytes[1024] ^= 0x01
    bad = verify_and_unpack_gtn(bytes(m1_bytes))
    assert bad["ok"] is False
    assert bad["status"] == "SEAL_TAMPER_DETECTED"

    # Mutated polyploid_base_sha256 in manifest must fail closed
    bad_pack = tmp_path / "bad_pack"
    shutil.copytree(DEFAULT_PACK_DIR, bad_pack)
    mf_path = bad_pack / "pack_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["polyploid_base_sha256"] = "0" * 64
    mf_path.write_text(json.dumps(mf), encoding="utf-8")
    with pytest.raises(GTNPackError, match="binding mismatch"):
        GTNRepoPackRuntime(bad_pack)


def test_gtn_repo_pack_768d_routing_revocation_and_tier2_scoring() -> None:
    rt = GTNRepoPackRuntime(DEFAULT_PACK_DIR)
    cases = [
        ("prove fwht parseval isometry in lean theorem", "math_lean"),
        ("verify sha256 seal tamper audit capsule holonomy", "crypto_audit"),
        ("synthesize python module with pytest unit tests", "code_synth"),
        ("stream http range etag virtual ground shard", "net_virtual"),
    ]
    for prompt, expected_domain in cases:
        res = rt.route_domain(prompt, active_cartridges=[expected_domain])
        assert res["best_domain"] == expected_domain
        assert res["margin_q16"] > 0
        assert res["revocation_exact_zero"] is True

    # Native Tier-2 Q16.16 LM scores real Python code well below uniform 8.000 bpb
    code_sample = b"def verify_seal(data: bytes) -> bool:\n    return (len(data) % 64) == 0\n"
    sc = rt.score_bytes_tier2(code_sample)
    assert sc["bytes_scored"] == len(code_sample) - 1
    assert sc["milli_bpb"] < 6500
    gen = rt.generate_bytes_tier2(code_sample, length=16)
    assert len(gen) == 16


def test_gtn_repo_director_all_directives_and_audited_in_repo_coding(tmp_path: Path) -> None:
    # 1. embed_route
    r1 = execute_gtn_directive(
        directive="embed_route",
        prompt="prove fwht parseval isometry in lean theorem",
    )
    assert r1["ok"] is True
    assert r1["dual_audit"]["dual_auditor_parity"] is True
    assert r1["result"]["routing"]["best_domain"] == "math_lean"

    # 2. score_code
    r2 = execute_gtn_directive(
        directive="score_code",
        prompt="score gtn_repo_pack",
        target_file="python/vl/gtn_repo_pack.py",
    )
    assert r2["ok"] is True
    assert r2["result"]["tier2_code_score"]["milli_bpb"] < 6000

    # 3. polyploid_compose + unknown cartridge H^1 refusal
    r3 = execute_gtn_directive(
        directive="polyploid_compose",
        prompt="verify sha256 seal and lean proof",
        cartridges=["math_lean", "crypto_audit"],
    )
    assert r3["ok"] is True
    assert r3["result"]["revocation_exact_zero"] is True

    r3_bad = execute_gtn_directive(
        directive="polyploid_compose",
        prompt="bad cartridge",
        cartridges=["nonexistent_cartridge"],
    )
    assert r3_bad["ok"] is False
    assert r3_bad["status"] == "REFUSED_H1_CONFLICT"

    # 4. Audited in-repo coding inside temporary sandbox (actually runs pytest + AST + dual audit!)
    # Note: generated test imports `from generated_by_gtn.<mod> import ...`, so use real sandbox_dir
    # with a unique test module name and clean it up in finally.
    from vl.gtn_repo_director import GENERATED_SANDBOX_DIR

    mname = "gtn_test_ephemeral_kernel"
    try:
        r4 = execute_gtn_directive(
            directive="synthesize_and_audit_module",
            prompt="prove fwht parseval isometry in lean theorem",
            module_name=mname,
            sandbox_dir=GENERATED_SANDBOX_DIR,
        )
        assert r4["ok"] is True
        assert r4["status"] == "COMMITTED"
        assert r4["result"]["routed_domain"] == "math_lean"
        assert r4["result"]["pytest_passed"] is True
        assert r4["result"]["ast_module_audit"]["ok"] is True
        assert r4["dual_audit"]["dual_auditor_parity"] is True
    finally:
        (GENERATED_SANDBOX_DIR / f"{mname}.py").unlink(missing_ok=True)
        (GENERATED_SANDBOX_DIR / f"test_{mname}.py").unlink(missing_ok=True)


def test_gtn_director_security_refusals() -> None:
    # Path traversal in module_name must be rejected fail-closed
    for bad_name in ("../escape", "sub/mod", "123bad", "UPPER", "a;rm -rf /"):
        with pytest.raises(DirectorSecurityError):
            execute_gtn_directive(
                directive="synthesize_and_audit_module",
                prompt="anything",
                module_name=bad_name,
            )

    # Path traversal in target_file must be rejected fail-closed
    with pytest.raises(DirectorSecurityError):
        execute_gtn_directive(
            directive="score_code",
            prompt="escape",
            target_file="../../Windows/win.ini",
        )

    # AST auditor catches float literals and eval()
    bad_float = audit_python_source_strict("x = 1.5\n", "bad.py")
    assert bad_float["ok"] is False
    assert any("FLOAT_LITERAL" in v for v in bad_float["violations"])

    bad_eval = audit_python_source_strict("eval('1+1')\n", "bad.py")
    assert bad_eval["ok"] is False
    assert any("FORBIDDEN_CALL" in v for v in bad_eval["violations"])
