"""Stage 23 (U1.3) Verification: Open-World Online Compounding, EG2 HTTP-206, & Cold-Start Continuity."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "python"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vl.canonical import domain_digest

from adapters.ecosystem_bridge.online_compounding import (
    ONLINE_COMPOUNDING_SCHEMA,
    STATUS_VERIFIED,
    IStar8CausalHolonomyChain,
    bf16_u16_to_q16,
    run_online_compounding_benchmark,
)


def _dual_audit_cli(receipt: dict) -> tuple[dict, dict]:
    with tempfile.TemporaryDirectory(prefix="vl_s23_audit_") as td:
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


def test_stage23_live_http206_eg2_compounding_and_cold_start_continuity() -> None:
    """Full live Stage 23 run over 1.488 GB EG2 safetensors + HTTP 412 + .gtnd 0-LSB + cold-start crash."""
    out = run_online_compounding_benchmark()
    r = out["receipt"]

    assert r["schema"] == ONLINE_COMPOUNDING_SCHEMA
    assert r["status"] == STATUS_VERIFIED
    assert r["contains_float"] is False

    hv = r["http206_virtualization"]
    assert hv["external_total_bytes"] == 1_488_915_288
    assert hv["virtualization_ratio_x"] > 1000
    assert hv["http_206_requests"] >= 10
    assert hv["http_412_drift_refused"] is True
    assert hv["http_412_server_responses"] >= 1
    assert hv["library_uncorrupted_on_412"] is True
    assert hv["matroid_total_cost"] == 8

    eg = r["eg2_gtnd_compounding"]
    assert eg["domains_compounded"] == 4
    assert eg["recall_after_ppm"] > eg["recall_before_ppm"]
    assert eg["avg_margin_gain_ppm"] > 100_000
    assert eg["max_base_lsb_drift"] == 0
    assert eg["max_prior_domain_lsb_drift"] == 0
    assert eg["sheaf_h1_ppm"] == 0

    cs = r["cold_start_continuity"]
    assert cs["cold_start_distinct_pid"] is True
    assert cs["torn_tail_detected_and_truncated"] is True
    assert cs["holonomy_chain_verified_on_resume"] is True
    assert cs["reorder_tamper_refused"] is True
    assert cs["rollback_tamper_refused"] is True
    assert cs["lineage_generation_after"] == 2
    assert cs["total_epochs_committed"] == 4

    c0 = out["cell0_summary"]
    assert c0["public_safe"] is True
    assert len(c0["runtime_capabilities"]["capabilities"]) == 4

    py_a, js_a = _dual_audit_cli(r)
    assert py_a["status"] == "PASS" and js_a["status"] == "PASS"


def test_stage23_pure_integer_bf16_and_nonabelian_istar8_holonomy() -> None:
    """Verify zero-float BF16->Q16.16 bit-unpacking (including NaN/Inf refusal) and (2I)^8 non-Abelianity."""
    # BF16 exact constants: +1.0 = 0x3F80 -> 65536, -0.5 = 0xBF00 -> -32768, 0.0 = 0x0000 -> 0
    assert bf16_u16_to_q16(0x3F80) == 65536
    assert bf16_u16_to_q16(0xBF00) == -32768
    assert bf16_u16_to_q16(0x0000) == 0
    assert bf16_u16_to_q16(0x8000) == 0
    with pytest.raises(ValueError):
        bf16_u16_to_q16(0x7F80)  # +Inf refused fail-closed
    with pytest.raises(ValueError):
        bf16_u16_to_q16(0x7FC0)  # NaN refused fail-closed

    chain = IStar8CausalHolonomyChain()
    e0 = {"epoch_index": 0, "domain": "alpha", "gtnd_sha256": "1" * 64}
    e1 = {"epoch_index": 1, "domain": "beta", "gtnd_sha256": "2" * 64}
    h_fwd = chain.fold_epochs([e0, e1])
    h_rev = chain.fold_epochs([{**e1, "epoch_index": 0}, {**e0, "epoch_index": 1}])
    assert h_fwd != h_rev
    assert chain.verify_chain([e0, e1], h_fwd)[0] is True
    assert chain.verify_chain([{**e1, "epoch_index": 0}, {**e0, "epoch_index": 1}], h_fwd)[0] is False


def test_stage23_forged_online_compounding_receipts_refused() -> None:
    """Both zero-import auditors refuse semantically forged receipts even with recomputed digests."""
    base = run_online_compounding_benchmark()["receipt"]
    body = {k: v for k, v in base.items() if k != "receipt_digest"}
    forged_variants = [
        {**body, "eg2_gtnd_compounding": {**body["eg2_gtnd_compounding"], "max_prior_domain_lsb_drift": 1}},
        {**body, "http206_virtualization": {**body["http206_virtualization"], "http_412_drift_refused": False}},
        {**body, "cold_start_continuity": {**body["cold_start_continuity"], "reorder_tamper_refused": False}},
    ]
    with tempfile.TemporaryDirectory(prefix="vl_s23_forge_") as td:
        for idx, fb in enumerate(forged_variants):
            forged = {**fb, "receipt_digest": domain_digest(ONLINE_COMPOUNDING_SCHEMA, fb)}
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
