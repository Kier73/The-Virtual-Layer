"""Stage 24 (U2.1) Verification: Obstruction-Driven Ontology Creation (H^1 != 0 -> Covering Extensions)."""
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

from adapters.ecosystem_bridge.ontology_extension import (
    ONTOLOGY_EXTENSION_SCHEMA,
    STATUS_ALREADY_CONSISTENT,
    STATUS_COVERING_SYNTHESIZED,
    STATUS_IRREDUCIBLE_CONTRADICTION,
    extend_frustrated_cycle_sheaf,
    extend_obstructed_linear_system,
    run_stage24_ontology_extension_benchmark,
)


def _dual_audit_cli(receipt: dict) -> tuple[dict, dict]:
    with tempfile.TemporaryDirectory(prefix="vl_s24_audit_") as td:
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


def test_stage24_end_to_end_covering_extensions_and_dual_audit() -> None:
    """Verify linear hidden-mode lift + Q16/VLKC + frustrated 3-cycle sheaf covers + irreducible refusal."""
    out = run_stage24_ontology_extension_benchmark()
    r = out["receipt"]
    assert r["schema"] == ONTOLOGY_EXTENSION_SCHEMA
    assert r["status"] == STATUS_COVERING_SYNTHESIZED
    assert r["contains_float"] is False
    assert r["lean_proof"]["zero_sorry_verified"] is True

    lc = r["linear_covering_extension"]
    assert lc["flat_consistent"] is False
    assert lc["lifted_consistent"] is True
    assert lc["extension_dims_added"] == 1
    assert lc["lam_dot_latent_col_nonzero"] is True
    assert lc["prior_subsystem_max_drift"] == 0
    assert lc["q16_regime_mismatches"] == 0

    sce = r["sheaf_covering_extensions"]
    assert sce["additive_cycle_p5"]["cover_sheets"] == 5
    assert sce["additive_cycle_p5"]["monodromy_lifted"] == 0
    assert sce["additive_cycle_p5"]["base_patch_max_drift"] == 0
    assert sce["mobius_cycle_p7"]["cover_sheets"] == 2
    assert sce["mobius_cycle_p7"]["monodromy_lifted"] == 1
    assert sce["mobius_cycle_p7"]["base_patch_max_drift"] == 0

    assert r["irreducible_control"]["contradiction_refused"] is True
    assert r["irreducible_control"]["lifted_consistent"] is False

    py_a, js_a = _dual_audit_cli(r)
    assert py_a["status"] == "PASS" and js_a["status"] == "PASS"


def test_stage24_edge_cases_higher_order_cover_and_indirect_contradictions() -> None:
    """Verify order-4 multiplicative cover, already-consistent fast path, and indirect intra-fiber refusal."""
    # Order-4 multiplicative cycle over F_5: g = [2, 1, 1], W = 2, ord(2 mod 5) = 4 -> 4-sheet cover!
    cov4 = extend_frustrated_cycle_sheaf([2, 1, 1], modulus_p=5, mode="multiplicative")
    assert cov4["status"] == STATUS_COVERING_SYNTHESIZED
    assert cov4["cover_sheets"] == 4
    assert cov4["monodromy_lifted"] == 1
    assert cov4["base_patch_max_drift"] == 0

    # Indirect intra-fiber contradiction: x0=0, x1=0, x0+x1=1 all in same fiber -> MUST stay refused!
    indirect = extend_obstructed_linear_system(
        [[1, 0], [0, 1], [1, 1]],
        [0, 0, 1],
        ["f0", "f0", "f0"],
    )
    assert indirect["status"] == STATUS_IRREDUCIBLE_CONTRADICTION
    assert indirect["lifted_consistent"] is False

    # Already consistent system adds 0 dimensions
    ok_sys = extend_obstructed_linear_system([[1, 0], [0, 1]], [3, 5], ["f0", "f0"])
    assert ok_sys["status"] == STATUS_ALREADY_CONSISTENT
    assert ok_sys["extension_dims_added"] == 0

    # Slope-change regime shift uses pure fiber-gated covering basis (zero target leakage, fiber_respecting=True)
    slope_ext = extend_obstructed_linear_system(
        [[1, 0], [0, 1], [1, 0], [0, 1]],
        [1, 2, 5, 2],
        ["m0", "m0", "m1", "m1"],
    )
    assert slope_ext["status"] == STATUS_COVERING_SYNTHESIZED
    assert slope_ext["extension_mode"] == "fiber_gated_covering_basis"
    assert slope_ext["fiber_respecting"] is True
    assert slope_ext["prior_subsystem_max_drift"] == 0


def test_stage24_forged_ontology_extension_receipts_refused() -> None:
    """Both zero-import auditors refuse semantically forged Stage 24 receipts even with recomputed digests."""
    base = run_stage24_ontology_extension_benchmark()["receipt"]
    body = {k: v for k, v in base.items() if k != "receipt_digest"}
    forged_variants = [
        {**body, "irreducible_control": {**body["irreducible_control"], "contradiction_refused": False}},
        {**body, "linear_covering_extension": {**body["linear_covering_extension"], "prior_subsystem_max_drift": 1}},
        {**body, "lean_proof": {**body["lean_proof"], "zero_sorry_verified": False}},
        {
            **body,
            "sheaf_covering_extensions": {
                **body["sheaf_covering_extensions"],
                "additive_cycle_p5": {**body["sheaf_covering_extensions"]["additive_cycle_p5"], "monodromy_flat": 0},
            },
        },
    ]
    with tempfile.TemporaryDirectory(prefix="vl_s24_forge_") as td:
        for idx, fb in enumerate(forged_variants):
            forged = {**fb, "receipt_digest": domain_digest(ONTOLOGY_EXTENSION_SCHEMA, fb)}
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
