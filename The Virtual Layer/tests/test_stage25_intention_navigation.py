"""Stage 25 (U2.2) Verification: Reflexive Intentional Geometry — Navigating the Manifold of Intentions."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "python"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vl.canonical import domain_digest

from adapters.ecosystem_bridge.intention_navigator import (
    INTENTION_NAVIGATION_SCHEMA,
    STATUS_REFRAMED,
    run_stage25_intention_navigation_benchmark,
)


def _dual_audit_cli(receipt: dict) -> tuple[dict, dict]:
    with tempfile.TemporaryDirectory(prefix="vl_s25_audit_") as td:
        fp = Path(td) / "receipt.json"
        fp.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
        py = subprocess.run(
            [sys.executable, "-B", str(ROOT / "verifiers" / "audit.py"), "--bundle", str(fp)],
            capture_output=True,
            text=True,
            check=False,
        )
        js = subprocess.run(
            ["node", str(ROOT / "verifiers" / "audit.mjs"), "--bundle", str(fp)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert py.returncode == 0, f"audit.py failed: {py.stdout} {py.stderr}"
        assert js.returncode == 0, f"audit.mjs failed: {js.stdout} {js.stderr}"
        py_res = json.loads(py.stdout.strip())
        js_res = json.loads(js.stdout.strip())
        assert py_res == js_res
        return py_res, js_res


def test_stage25_three_hard_wall_collapses_and_lossy_refusal() -> None:
    """Verify all 3 hard-wall collapse benchmarks + lossy refusal control + dual zero-import audit."""
    out = run_stage25_intention_navigation_benchmark()
    r = out["receipt"]
    assert r["schema"] == INTENTION_NAVIGATION_SCHEMA
    assert r["status"] == STATUS_REFRAMED
    assert r["contains_float"] is False
    assert r["lean_proof"]["zero_sorry_verified"] is True
    assert r["lossy_reframing_refused"] is True

    f1 = r["family1_entangled_nfsr"]
    assert f1["naive_hit_koopman_wall"] is True
    assert f1["koopman_dim_after"] < f1["koopman_dim_before_cap"]
    assert f1["anf_monomials_after"] < f1["anf_monomials_before"]
    assert f1["core_subspace_dim"] == 3
    assert f1["external_checker_verified"] is True
    assert f1["horizon_steps"] == 1_000_000_000

    f2 = r["family2_xor_sat_krawtchouk"]
    assert f2["dual_polar_naive_status"] == "BUDGET_EXHAUSTED"
    assert f2["dual_polar_external_verified"] is True
    assert f2["dual_polar_pivot_steps"] < f2["dual_polar_naive_nodes"]
    assert f2["krawtchouk_unsat_certified"] is True
    assert f2["krawtchouk_orbits_checked"] == 13
    assert f2["krawtchouk_naive_states"] == 4096

    f3 = r["family3_temp_cofactor_quotient"]
    assert f3["naive_monolithic_solved"] is False
    assert f3["external_checker_verified"] is True
    assert f3["lifted_mismatches"] == 0
    assert f3["cofactor_slice_cardinality"] < f3["quotient_cardinality"] < f3["original_domain_cardinality"]
    assert f3["dropped_irrelevant_dims"] == [3]
    assert f3["lossy_reframing_refused"] is True

    py_a, js_a = _dual_audit_cli(r)
    assert py_a["status"] == "PASS" and js_a["status"] == "PASS"


def test_stage25_forged_intention_navigation_receipts_refused() -> None:
    """Both zero-import auditors refuse semantically forged Stage 25 receipts even with recomputed digests."""
    base = run_stage25_intention_navigation_benchmark()["receipt"]
    body = {k: v for k, v in base.items() if k != "receipt_digest"}
    forged_variants = [
        {**body, "lossy_reframing_refused": False},
        {**body, "family1_entangled_nfsr": {**body["family1_entangled_nfsr"], "koopman_dim_after": 33}},
        {**body, "family1_entangled_nfsr": {**body["family1_entangled_nfsr"], "injected_extra_key": 1}},
        {**body, "family3_temp_cofactor_quotient": {**body["family3_temp_cofactor_quotient"], "lifted_mismatches": 1}},
    ]
    with tempfile.TemporaryDirectory(prefix="vl_s25_forge_") as td:
        for idx, fb in enumerate(forged_variants):
            forged = {**fb, "receipt_digest": domain_digest(INTENTION_NAVIGATION_SCHEMA, fb)}
            fp = Path(td) / f"forged_{idx}.json"
            fp.write_text(json.dumps(forged, sort_keys=True), encoding="utf-8")
            py = subprocess.run(
                [sys.executable, "-B", str(ROOT / "verifiers" / "audit.py"), "--bundle", str(fp)],
                capture_output=True, text=True, check=False,
            )
            js = subprocess.run(
                ["node", str(ROOT / "verifiers" / "audit.mjs"), "--bundle", str(fp)],
                capture_output=True, text=True, check=False,
            )
            assert py.returncode != 0, f"audit.py failed to reject forged variant {idx}"
            assert js.returncode != 0, f"audit.mjs failed to reject forged variant {idx}"
