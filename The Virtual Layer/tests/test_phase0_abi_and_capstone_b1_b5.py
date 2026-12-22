"""Phase-0 ABI Lock & Minimal Viable Local Capstone Pipeline Verification Suite (B4/B5 Gates)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys

import pytest

from adapters.ecosystem_bridge.capstone_pipeline import (
    ECOSYSTEM_ROOT,
    WORKSPACE_ROOT,
    run_capstone_pipeline,
)
from vl.canonical import validate_canonical_metadata_v1
from vl.capsule import (
    CapsuleError,
    KeyStateCapsule,
    SEAL_SCHEMA_IDS,
    seal_schema_id_for_tag,
    seal_tag_for_schema_id,
)
from vl.triad import (
    K3,
    k3_from_wire_str,
    k3_to_wire_str,
    normalize_k3_and_conflict,
    savce_k3_int_to_vl,
    vl_k3_to_savce_int,
)


def _load_audit_py():
    audit_path = WORKSPACE_ROOT / "verifiers" / "audit.py"
    spec = importlib.util.spec_from_file_location("vl_standalone_audit_test", audit_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_audit_mjs_capsule(capsule_dict: dict) -> subprocess.CompletedProcess[str]:
    audit_mjs = (WORKSPACE_ROOT / "verifiers" / "audit.mjs").resolve()
    js = (
        f"import {{ auditKeyStateCapsule }} from {json.dumps(audit_mjs.as_uri())};\n"
        f"const bundle = {json.dumps(capsule_dict)};\n"
        "const res = auditKeyStateCapsule(bundle);\n"
        "console.log(JSON.stringify(res));\n"
    )
    return subprocess.run(
        ["node", "--input-type=module", "-e", js],
        capture_output=True,
        text=True,
        check=False,
    )


def test_phase0_k3_enum_and_vld_indeterminate_normalization():
    # SAVCE enum: FALSE=0, TRUE=1, UNKNOWN=2 <-> VL K3: FALSE=0, UNKNOWN=1, TRUE=2
    assert savce_k3_int_to_vl(0) is K3.FALSE
    assert savce_k3_int_to_vl(1) is K3.TRUE
    assert savce_k3_int_to_vl(2) is K3.UNKNOWN
    assert vl_k3_to_savce_int(K3.FALSE) == 0
    assert vl_k3_to_savce_int(K3.TRUE) == 1
    assert vl_k3_to_savce_int(K3.UNKNOWN) == 2

    # VLD "indeterminate" alias must normalize cleanly to canonical "unknown"
    assert k3_from_wire_str("indeterminate") is K3.UNKNOWN
    assert k3_from_wire_str("INDETERMINATE") is K3.UNKNOWN
    assert k3_to_wire_str(k3_from_wire_str("indeterminate")) == "unknown"
    assert normalize_k3_and_conflict("indeterminate", conflict_h1=False) == ("unknown", False)
    assert normalize_k3_and_conflict("indeterminate", conflict_h1=True) == ("unknown", True)

    # Confirm savce_v2_bridge.c also normalizes "indeterminate"
    savce_bridge = (ECOSYSTEM_ROOT / "SAVCE" / "libsavce_core" / "src" / "savce_v2_bridge.c").read_text(
        encoding="utf-8"
    )
    assert '"indeterminate"' in savce_bridge


def test_phase0_isa_registry_no_collisions_and_32b_vipc_layout():
    reg_path = ECOSYSTEM_ROOT / "vDNA-Lang" / "isa_registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert reg["schema"] == "vdna.isa-registry.v1"
    assert reg["zero_float"] is True

    # Verify all opcodes have unique byte values and unique mnemonics
    opcodes = reg["opcodes"]
    byte_vals = [int(k, 16) for k in opcodes.keys()]
    mnemonics = [v["mnemonic"] for v in opcodes.values()]
    assert len(byte_vals) == len(set(byte_vals))
    assert len(mnemonics) == len(set(mnemonics))

    # Verify the 4 previously colliding opcodes + v0.1 Bank 3/5/6 preservation (zero new collisions)
    assert opcodes["0x34"]["mnemonic"] == "OP_MEMBRANE_FORK_EVAL"
    assert opcodes["0x4C"]["mnemonic"] == "OP_Q16_DOT4_EXACT"
    assert opcodes["0x4D"]["mnemonic"] == "OP_TERNARY_MAC_SWAR"
    assert opcodes["0xB0"]["mnemonic"] == "OP_LINEAGE_HASH"
    assert opcodes["0xB1"]["mnemonic"] == "OP_TERNARY_DOT_B158"
    assert opcodes["0x60"]["mnemonic"] == "OP_BIT_XOR"
    assert opcodes["0xC0"]["mnemonic"] == "OP_BLOCK_BEGIN"
    assert opcodes["0x56"]["mnemonic"] == "OP_GTN_KOOPMAN_FOLD"
    assert opcodes["0xC9"]["mnemonic"] == "OP_GTN_RING_PREFETCH_206"

    # Verify unified 32-byte vIPC header fields are contiguous and sum to exactly 32 bytes
    vipc = reg["vipc_header_v1"]
    assert vipc["total_bytes"] == 32
    cursor = 0
    for f in vipc["fields"]:
        assert f["offset"] == cursor
        cursor += f["size"]
    assert cursor == 32


def test_phase0_seal_schema_id_1_to_4_cross_repo_interop():
    assert SEAL_SCHEMA_IDS == {
        "istar8_2i_u64": 1,
        "sl2_z32_lane8": 2,
        "arx_involution_u32x8": 3,
        "vl_holonomy_envelope_v1": 4,
    }
    for tag, sid in SEAL_SCHEMA_IDS.items():
        assert seal_schema_id_for_tag(tag) == sid
        assert seal_tag_for_schema_id(sid) == tag

    with pytest.raises(CapsuleError):
        seal_tag_for_schema_id(0)
    with pytest.raises(CapsuleError):
        seal_tag_for_schema_id(5)
    with pytest.raises(CapsuleError):
        seal_tag_for_schema_id(True)

    # Check live sibling repo constants match canonical IDs 1, 2, 3
    istar_h = (ECOSYSTEM_ROOT / "I_star" / "istar-subos" / "c11" / "istar_lane8.h").read_text(encoding="utf-8")
    assert "ISTAR8_SEAL_SCHEMA_ID  ((uint16_t)1u)" in istar_h
    for p in (ECOSYSTEM_ROOT / "I_star" / "istar-subos" / "python", ECOSYSTEM_ROOT / "I_star" / "istar-subos" / "spec"):
        sp = str(p.resolve())
        if sp not in sys.path:
            sys.path.insert(0, sp)
    import istar_subos

    assert istar_subos.SEAL_SCHEMA_ID == 1
    assert istar_subos.SEAL_LANE_SCHEMA == "istar8_2i_u64"

    gtn_src = str((ECOSYSTEM_ROOT / "VLD Genomic-Algebra" / "src").resolve())
    if gtn_src not in sys.path:
        sys.path.insert(0, gtn_src)
    from vld_genomic_algebra import gtn_container, integrity

    assert integrity.SEAL_SCHEMA_ID == 2
    assert integrity.SEAL_LANE_SCHEMA == "sl2_z32_lane8"
    assert gtn_container.SEAL_SCHEMA_ID == 3
    assert gtn_container.SEAL_LANE_SCHEMA == "arx_involution_u32x8"


def test_phase0_workspace_manifest_separates_vld_and_vld64():
    manifest_path = ECOSYSTEM_ROOT / "VL-I-main" / "workspace_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    siblings = manifest["siblings"]
    assert siblings["vl-64"]["package_namespace"] == "vld64"
    assert siblings["vld"]["package_namespace"] == "vld"
    assert "src" in siblings["vld"]["python_paths"]
    # Verify collision-free separation on disk: either VL-64 omits "src" OR VL-64/src has only vld64/ (no vld/)
    vl64_src = ECOSYSTEM_ROOT / "VL-64-main" / "src"
    vld_src = ECOSYSTEM_ROOT / "Virtual-Layer-Dynamics-main" / "src"
    if "src" in siblings["vl-64"]["python_paths"]:
        assert not (vl64_src / "vld").exists(), "VL-64/src/vld still exists and would collide with VLD/src/vld"
        assert (vl64_src / "vld64" / "__init__.py").is_file()
    assert (vld_src / "vld" / "__init__.py").is_file()


def test_phase0_standalone_auditors_accept_gtns_and_vdnat_and_reject_tampered():
    audit_py = _load_audit_py()
    assert "gtns_container" in audit_py._CAPSULE_ALL
    assert "vdnat_strand" in audit_py._CAPSULE_ALL

    gtns = KeyStateCapsule.from_gtns_envelope(
        capsule_id="gtns.test.001",
        triple_seal_digest="a" * 64,
        codec_profile="FWHT_Q4G32",
        container_version="2.2",
        five_adic_bucket=7,
        rho_ppm=120,
        k3_status="true",
        conflict_h1=False,
        seal_tag="arx_involution_u32x8",
    )
    vdnat = KeyStateCapsule.from_vdnat_envelope(
        capsule_id="vdnat.test.001",
        strand_bytes=b"ACGT" * 32,
        atp_used=7,
        lineage_u64=0x0123456789ABCDEF,
        k3_status="unknown",
        conflict_h1=True,
        profile="A",
        seal_tag="istar8_2i_u64",
    )

    # Both Python and Node standalone auditors must PASS
    for cap in (gtns, vdnat):
        d = cap.to_dict()
        py_res = audit_py.audit_key_state_capsule(d)
        assert py_res["status"] == "PASS"
        mjs_proc = _run_audit_mjs_capsule(d)
        assert mjs_proc.returncode == 0, f"audit.mjs failed: {mjs_proc.stderr}"
        mjs_res = json.loads(mjs_proc.stdout)
        assert mjs_res["status"] == "PASS"
        assert mjs_res["capsule_digest"] == py_res["capsule_digest"]

    # Negative test: conflict_h1=True with k3_status="true" must FAIL in BOTH audit.py and audit.mjs
    bad = gtns.to_dict()
    bad["state"]["conflict_h1"] = True
    bad["state"]["k3_status"] = "true"
    with pytest.raises(audit_py.AuditError):
        audit_py.audit_key_state_capsule(bad)
    mjs_bad = _run_audit_mjs_capsule(bad)
    assert mjs_bad.returncode != 0


def test_capstone_pipeline_e2e_committed_and_b5_audit_parity():
    res = run_capstone_pipeline()
    assert res.status == "COMMITTED"
    assert res.k3_status == "true"
    assert res.conflict_h1 is False
    validate_canonical_metadata_v1(res.receipt)

    # Stage 1: FileVisor HTTP 206 + strong ETag
    assert res.receipt["filevisor"]["pin_strength"] == "strong"
    assert res.receipt["filevisor"]["requests"] >= 3
    assert res.receipt["filevisor"]["bytes_transferred"] <= res.receipt["filevisor"]["total_blob_bytes"]

    # Stage 2: VLO Shannon tier classification + resolved H^1
    assert res.receipt["vlo"]["sheaf_status"] == "RESOLVED"
    assert res.receipt["vlo"]["frustrated_triangles"] == 0
    tiers = {d["tensor_name"]: d["assigned_tier"] for d in res.receipt["vlo"]["tier_decisions"]}
    assert tiers["model.norm.weight"] == "TIER_1_STRUCTURED_SPINE"
    assert tiers["model.layers.0.mlp.gate_proj.weight"] == "TIER_0_REMOTE_ORACLE"

    # Stage 3 & 4: GTN v2.2 (exact Q16.16->ppm) + VL CognitiveSubstrate sheaf commit + audit.py/audit.mjs parity (B5)
    q16_rho = res.receipt["gtn"]["accumulated_rho_q16"]
    assert res.receipt["gtn"]["rho_ppm"] == ((q16_rho * 1_000_000 + 32768) >> 16)
    cs = res.receipt["vl"]["cognitive_substrate"]
    assert cs["decision"] == "CONSENSUS_CERTIFIED"
    assert cs["cas_epoch"] >= 1
    assert cs["consensus_value"] == res.receipt["vl"]["gtns_capsule_digest"]
    assert cs["quarantined_agents"] == []
    assert res.receipt["vl"]["gtns_audit_status"] == "PASS"
    assert res.receipt["vl"]["vdnat_audit_status"] == "PASS"
    for cap_key in ("gtns_capsule", "vdnat_capsule"):
        mjs_proc = _run_audit_mjs_capsule(res.receipt["vl"][cap_key])
        assert mjs_proc.returncode == 0, f"audit.mjs parity failure on {cap_key}: {mjs_proc.stderr}"
        mjs_out = json.loads(mjs_proc.stdout)
        assert mjs_out["status"] == "PASS"

    # Stage 5: I*-Swarm holonomy auditor (schema_id=1, untrap)
    assert res.receipt["istar"]["seal_schema_id"] == 1
    assert res.receipt["istar"]["trapped"] is False
    assert 0 <= res.receipt["istar"]["holonomy_elem"] < 120


def test_b4_fail_closed_http_412_etag_drift():
    # Drift on request 2 (when FileVisor sends If-Match: <pinned strong ETag>)
    res = run_capstone_pipeline(drift_on_request=2)
    assert res.status == "REFUSED_HTTP_412"
    assert res.k3_status == "unknown"
    assert res.conflict_h1 is True
    assert res.receipt["stage_failed"] == "filevisor_http206_etag_fence"
    validate_canonical_metadata_v1(res.receipt)


def test_b4_fail_closed_sheaf_h1_contradiction_quarantine():
    res = run_capstone_pipeline(inject_h1_contradiction=True)
    assert res.status == "QUARANTINED_H1_OBSTRUCTION"
    assert res.k3_status == "unknown"
    assert res.conflict_h1 is True
    assert res.receipt["frustrated_triangles"] >= 1
    assert res.receipt["stage_failed"] == "vlo_sheaf_h1_coherence"
    validate_canonical_metadata_v1(res.receipt)


def test_b4_fail_closed_istar_holonomy_sticky_trap():
    res = run_capstone_pipeline(inject_istar_trap=True)
    assert res.status == "TRAP_ISTAR_HOLONOMY"
    assert res.k3_status == "unknown"
    assert res.conflict_h1 is True
    assert res.receipt["istar_trapped"] is True
    assert res.receipt["istar_holonomy_elem"] >= 120
    validate_canonical_metadata_v1(res.receipt)


def test_b4_fail_closed_weak_or_missing_etag_and_custom_url():
    weak_res = run_capstone_pipeline(etag='W/"weak-etag-1"')
    assert weak_res.status == "REFUSED_WEAK_ETAG"
    assert weak_res.k3_status == "unknown"
    assert weak_res.conflict_h1 is True
    validate_canonical_metadata_v1(weak_res.receipt)

    empty_res = run_capstone_pipeline(etag="")
    assert empty_res.status == "REFUSED_WEAK_ETAG"
    assert empty_res.k3_status == "unknown"
    assert empty_res.conflict_h1 is True

    # Custom URL host must work cleanly without hardcoded host failure
    custom_res = run_capstone_pipeline(url="https://hf.vl-capstone.example/shard-0001.safetensors")
    assert custom_res.status == "COMMITTED"
    assert custom_res.receipt["vl"]["cognitive_substrate"]["decision"] == "CONSENSUS_CERTIFIED"


def test_b4_fail_closed_truncated_and_overlapping_safetensors_shards():
    import struct as _struct

    # 1. Truncated blob
    trunc = run_capstone_pipeline(blob=b"123")
    assert trunc.status == "REFUSED_CORRUPT_SHARD"
    assert trunc.k3_status == "unknown"
    assert trunc.conflict_h1 is True

    # 2. Overlapping tensor byte spans must fail closed
    bad_hdr = json.dumps(
        {
            "t0": {"dtype": "BF16", "shape": [8], "data_offsets": [0, 16]},
            "t1": {"dtype": "BF16", "shape": [8], "data_offsets": [8, 24]},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    bad_blob = _struct.pack("<Q", len(bad_hdr)) + bad_hdr + (b"\x00" * 32)
    overlap = run_capstone_pipeline(blob=bad_blob)
    assert overlap.status == "REFUSED_CORRUPT_SHARD"
    assert overlap.k3_status == "unknown"
    assert overlap.conflict_h1 is True
    assert overlap.receipt["stage_failed"] == "filevisor_safetensors_span_audit"
    validate_canonical_metadata_v1(overlap.receipt)
