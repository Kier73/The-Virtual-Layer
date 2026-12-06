"""Stage 11 Pillar 1 tests: Unified G-CPU <-> The Virtual Layer Bidirectional Adapter."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import sys
from pathlib import Path
import zlib

import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from vl.authority import AuthorityRefusedError
from vl.canonical import Ed25519Keypair
from vl.capsule import KeyStateCapsule
from vl.external_bus import ExternalMemoryBus

from adapters.gcpu_workspace import (
    CAPSULE_PREFIX,
    DEFAULT_GCPU_FOLDER_ID,
    DEFAULT_GCPU_REGISTRY_ID,
    DEFAULT_GCPU_RELAY_FILE_ID,
    GCPU_RELAY_RECEIPT_SCHEMA,
    SCHEMA_VL_RELAY_CAPSULE,
    DriveWorkspaceMount,
    GcpuRegistryMount,
    Vl1CodecError,
    decode_vl1_token,
    encode_vl1_token,
    execute_gcpu_workspace_hop,
    gdrive_cli_available,
    gsheets_cli_available,
    key_state_capsule_to_vl1,
    sign_vl1_capsule,
    step_vl1_capsule,
    validate_a1_range,
    validate_drive_id,
    verify_gcpu_relay_receipt,
    verify_vl1_capsule,
    vl1_to_key_state_capsule,
)

SEED_ALPHA_HEX = hashlib.sha256(b"STAGE11_GCPU_NODE_ALPHA_SEED").hexdigest()
SEED_BETA_HEX = hashlib.sha256(b"STAGE11_GCPU_NODE_BETA_SEED").hexdigest()


def _pubkeys() -> dict[str, str]:
    kp_a = Ed25519Keypair.from_seed(bytes.fromhex(SEED_ALPHA_HEX))
    kp_b = Ed25519Keypair.from_seed(bytes.fromhex(SEED_BETA_HEX))
    return {"NODE_ALPHA": kp_a.public_key_hex, "NODE_BETA": kp_b.public_key_hex}


# ============================================================================
# 1. Wire-Compatible G-CPU VL1: Codec & Security Tests
# ============================================================================


def test_vl1_wire_format_ed25519_and_tamper_rejection() -> None:
    core = {
        "capsule_type": "INTENT_CAPSULE",
        "hop_trace": [{"action": "EMIT_INTENT", "hop": 0, "node_id": "NODE_ALPHA", "substrate": "vl-py"}],
        "parent_capsule_digest": None,
        "payload": {"horizon_steps": 10**18 + 7, "prime": 5},
        "task_kind": "affine_intention_nav",
    }
    signed = sign_vl1_capsule(core, node_id="NODE_ALPHA", substrate="vl-py", seed32_hex=SEED_ALPHA_HEX)
    tok = encode_vl1_token(signed)
    assert tok.startswith(CAPSULE_PREFIX)

    decoded = decode_vl1_token(tok)
    assert decoded == signed
    assert decoded["schema"] == SCHEMA_VL_RELAY_CAPSULE

    pubkeys = _pubkeys()
    ok, reason = verify_vl1_capsule(decoded, trusted_pubkeys=pubkeys, require_signed=True)
    assert ok and reason == "OK"

    # 1. Tamper 1 byte in Ed25519 signature -> fail closed
    bad_sig = copy.deepcopy(decoded)
    sig_hex = bad_sig["signature"]["sig_hex"]
    bad_sig["signature"]["sig_hex"] = ("ff" if not sig_hex.startswith("ff") else "00") + sig_hex[2:]
    ok_s, reason_s = verify_vl1_capsule(bad_sig, trusted_pubkeys=pubkeys, require_signed=True)
    assert not ok_s and reason_s.startswith("EBAD_ED25519_SIGNATURE")

    # 2. Tamper payload -> fail closed on digest
    bad_pl = copy.deepcopy(decoded)
    bad_pl["payload"]["prime"] = 7
    ok_p, reason_p = verify_vl1_capsule(bad_pl, trusted_pubkeys=pubkeys, require_signed=True)
    assert not ok_p and reason_p == "EBAD_CAPSULE_DIGEST"

    # 3. Untrusted node -> fail closed
    ok_u, reason_u = verify_vl1_capsule(decoded, trusted_pubkeys={"OTHER_NODE": pubkeys["NODE_BETA"]}, require_signed=True)
    assert not ok_u and reason_u.startswith("EUNTRUSTED_NODE")

    # 4. Unsigned rejected when require_signed=True
    unsigned = sign_vl1_capsule(core, node_id="NODE_ALPHA", substrate="vl-py", seed32_hex=None)
    ok_un, reason_un = verify_vl1_capsule(unsigned, require_signed=True)
    assert not ok_un and reason_un == "EUNSIGNED_CAPSULE"


def test_vl1_zip_bomb_defense() -> None:
    huge = json.dumps({"schema": SCHEMA_VL_RELAY_CAPSULE, "pad": "A" * 100_000}).encode("utf-8")
    comp = zlib.compress(huge, level=9)
    tok = CAPSULE_PREFIX + base64.urlsafe_b64encode(comp).decode("ascii").rstrip("=")
    with pytest.raises(Vl1CodecError, match="ECAPSULE_TOO_LARGE"):
        decode_vl1_token(tok, max_decompressed_bytes=4096)


# ============================================================================
# 2. Lossless Bidirectional VL1: <-> KeyStateCapsule / Binary VLKC Bridge
# ============================================================================


def test_bidirectional_vlkc_vl1_roundtrip_and_tamper_refusal() -> None:
    pubkeys = _pubkeys()
    lcg_cap = KeyStateCapsule.from_lcg(
        capsule_id="cap.gcpu.lcg.v1",
        a=1103515245,
        c=12345,
        modulus=2**31,
        x0=42,
    )
    affine_cap = KeyStateCapsule.from_affine_z32(
        capsule_id="cap.gcpu.z32.v1",
        values=[3, 7, 1],
        matrix=[[1, 2, 0], [0, 1, 5], [0, 0, 1]],
    )
    ext_cap = KeyStateCapsule.from_external_window(
        capsule_id="cap.gcpu.ext.v1",
        space_id="drive.test",
        locator="gdrive://1234567890abcdef",
        offset=0,
        length=64,
        total_external_bytes=1024,
        window_sha256=hashlib.sha256(b"x" * 64).hexdigest(),
        tick=64,
    )

    for cap in (lcg_cap, affine_cap, ext_cap):
        vl1_obj, vl1_tok = key_state_capsule_to_vl1(
            cap,
            node_id="NODE_ALPHA",
            seed32_hex=SEED_ALPHA_HEX,
            delta_steps=100,
        )
        recovered, rec_vl1 = vl1_to_key_state_capsule(
            vl1_tok,
            trusted_pubkeys=pubkeys,
            require_signed=True,
        )
        assert recovered.capsule_digest == cap.capsule_digest
        assert recovered.to_dict() == cap.to_dict()
        assert rec_vl1["capsule_digest"] == vl1_obj["capsule_digest"]
        if cap.is_binary_jumpable:
            assert recovered.to_vlkc_binary() == cap.to_vlkc_binary()

    # Tamper binary VLKC hex relative to JSON KeyStateCapsule -> must fail closed
    tampered_obj, _ = key_state_capsule_to_vl1(lcg_cap, node_id="NODE_ALPHA", seed32_hex=None)
    raw_hex = tampered_obj["payload"]["vlkc_binary_hex"]
    flipped_hex = raw_hex[:-2] + ("00" if raw_hex[-2:] != "00" else "ff")
    tampered_obj["payload"]["vlkc_binary_hex"] = flipped_hex
    re_signed = sign_vl1_capsule(tampered_obj, node_id="NODE_ALPHA", substrate="vl-py", seed32_hex=SEED_ALPHA_HEX)
    with pytest.raises(AuthorityRefusedError, match="EVLKC_JSON_BINARY_MISMATCH"):
        vl1_to_key_state_capsule(re_signed, trusted_pubkeys=pubkeys, require_signed=True)


def test_step_vl1_capsule_with_cross_interpreter_parity_and_receipt_audit() -> None:
    pubkeys = _pubkeys()
    cap = KeyStateCapsule.from_lcg(
        capsule_id="cap.gcpu.orbit.mod16",
        a=5,
        c=3,
        modulus=16,
        x0=1,
    )
    in_vl1, in_tok = key_state_capsule_to_vl1(
        cap,
        node_id="NODE_ALPHA",
        seed32_hex=SEED_ALPHA_HEX,
        delta_steps=4,
    )
    res = step_vl1_capsule(
        in_tok,
        worker_node_id="NODE_BETA",
        worker_seed32_hex=SEED_BETA_HEX,
        trusted_sender_pubkeys=pubkeys,
        verify_parity=True,
        include_wasm_parity=False,
    )
    # Example 3 from G-CPU Plain-Language Audit: x_{t+1} = (5 x_t + 3) mod 16, x_0 = 1 -> x_4 = 5
    assert res["next_capsule"].state["x_dec"] == "5"
    assert res["output_vl1"]["parent_capsule_digest"] == in_vl1["capsule_digest"]
    assert res["parity"]["bit_identical"] is True
    assert res["verification"]["status"] == "PASS"
    assert res["receipt"]["schema"] == GCPU_RELAY_RECEIPT_SCHEMA
    assert res["receipt"]["signed_verified"] is True

    # Determinism check: identical inputs must produce bit-identical VL1 token & receipt_digest
    res2 = step_vl1_capsule(
        in_tok,
        worker_node_id="NODE_BETA",
        worker_seed32_hex=SEED_BETA_HEX,
        trusted_sender_pubkeys=pubkeys,
        verify_parity=False,
    )
    assert res2["output_vl1_token"] == res["output_vl1_token"]
    assert res2["output_vl1"]["capsule_digest"] == res["output_vl1"]["capsule_digest"]
    assert res2["receipt"]["receipt_digest"] == res["receipt"]["receipt_digest"]

    # Tamper receipt -> fail closed
    tampered_receipt = copy.deepcopy(res["receipt"])
    tampered_receipt["delta_steps"] = 999
    with pytest.raises(AuthorityRefusedError, match="receipt_digest mismatch"):
        verify_gcpu_relay_receipt(tampered_receipt)


# ============================================================================
# 3. Bounded-RAM DriveWorkspaceMount & GcpuRegistryMount Security Tests
# ============================================================================


def test_workspace_id_and_a1_range_injection_refusal() -> None:
    assert validate_drive_id(DEFAULT_GCPU_FOLDER_ID) == DEFAULT_GCPU_FOLDER_ID
    assert validate_a1_range("Lineage_HighWater!A1:L25") == "Lineage_HighWater!A1:L25"

    for bad_id in ("--help", "abc;rm -rf /", "../etc/passwd", "short", "id with spaces"):
        with pytest.raises(AuthorityRefusedError):
            validate_drive_id(bad_id)

    for bad_rng in ("--json", "Sheet1!A1;whoami", "Sheet1!A1:B2 && dir", "NoBangRange"):
        with pytest.raises(AuthorityRefusedError):
            validate_a1_range(bad_rng)


def test_bounded_ram_5tb_mock_drive_and_registry_mounts() -> None:
    five_tb = 5_000_000_000_000

    def _virtual_5tb_reader(offset: int, length: int) -> bytes:
        return bytes((offset + i) % 251 for i in range(length))

    drive_mount = DriveWorkspaceMount(
        "gcpu.drive.5tb",
        DEFAULT_GCPU_FOLDER_ID,
        backend="mock",
        max_local_bytes=4096,
        window_reader=_virtual_5tb_reader,
        total_bytes=five_tb,
    )
    reg_mount = GcpuRegistryMount(
        "gcpu.registry.lineage",
        spreadsheet_id=DEFAULT_GCPU_REGISTRY_ID,
        a1_range="Lineage_HighWater!A1:D5",
        backend="mock",
        max_local_bytes=4096,
        mock_rows=[
            ["Generation", "State_Digest", "Stage", "Status"],
            ["20", "7f2e74e6ac2fa891183f1ae82f2084d183be7f9050ceb771df8e16ca090cc633", "sender_acknowledged", "SEALED"],
        ],
    )

    bus = ExternalMemoryBus(max_local_bytes=4096)
    bus.mount(drive_mount)
    bus.mount(reg_mount)

    # Read scattered windows across the 5 TB virtual Drive space
    for off in (0, 612_223_792, 4_945_285_783_552):
        raw, rcpt = bus.read_window("gcpu.drive.5tb", off, 1024)
        assert len(raw) == 1024
        assert rcpt.local_resident_bytes <= 4096

    # Exceeding max_local_bytes must fail closed
    with pytest.raises(AuthorityRefusedError):
        bus.read_window("gcpu.drive.5tb", 0, 4097)

    stats = bus.stats()
    assert stats["peak_resident_bytes"] <= 4096
    assert stats["total_external_bytes"] > five_tb
    assert stats["local_memory_ratio"] < 1e-6


# ============================================================================
# 4. ActivePathComputeFabric G-CPU Hop (Offline Deterministic)
# ============================================================================


def test_active_path_gcpu_workspace_hop_offline() -> None:
    bus = ExternalMemoryBus(max_local_bytes=8192)
    bus.mount(
        DriveWorkspaceMount(
            "gcpu.drive.relay_src",
            DEFAULT_GCPU_RELAY_FILE_ID,
            backend="mock",
            max_local_bytes=8192,
            content_bytes=b"VL1:GCPU_MOCK_DRIVE_PAYLOAD_" * 64,
        )
    )
    bus.mount(
        GcpuRegistryMount(
            "gcpu.registry.integrity",
            spreadsheet_id=DEFAULT_GCPU_REGISTRY_ID,
            a1_range="Integrity_ALU!A1:G12",
            backend="mock",
            max_local_bytes=8192,
            mock_rows=[
                ["Invariant_ID", "Status"],
                ["INV-001", "PASS"],
                ["INV-006", "PASS"],
            ],
        )
    )

    cap = KeyStateCapsule.from_lcg(
        capsule_id="cap.stage11.hop",
        a=6364136223846793005,
        c=1442695040888963407,
        modulus=2**63,
        x0=73,
    )
    out = execute_gcpu_workspace_hop(
        external_bus=bus,
        capsule=cap,
        delta_steps=1_000_000,
        workspace_windows=[
            {"length": 512, "offset": 0, "space_id": "gcpu.drive.relay_src"},
            {"offset": 0, "space_id": "gcpu.registry.integrity"},
        ],
        sender_node_id="NODE_ALPHA",
        worker_node_id="NODE_BETA",
        sender_seed32_hex=SEED_ALPHA_HEX,
        worker_seed32_hex=SEED_BETA_HEX,
        verify_parity=True,
        include_wasm_parity=False,
    )
    assert out["bit_identical_path_and_vl1"] is True
    assert out["path_verification"]["status"] == "PASS"
    assert out["gcpu_relay_verification"]["status"] == "PASS"
    assert out["gcpu_relay_receipt"]["signed_verified"] is True
    assert out["gcpu_relay_receipt"]["peak_resident_bytes"] <= 8192
    assert len(out["gcpu_relay_receipt"]["workspace_anchors"]) == 2
    assert out["parity"]["bit_identical"] is True
    assert out["vl1_intent_token"].startswith(CAPSULE_PREFIX)
    assert out["vl1_receipt_token"].startswith(CAPSULE_PREFIX)


# ============================================================================
# 5. Live READ-ONLY E2E Round-Trip Against Real Google Drive & G-CPU_SYS_REGISTRY
# ============================================================================


@pytest.mark.skipif(
    not (gdrive_cli_available() and gsheets_cli_available()),
    reason="gdrive/gsheets CLIs not available on PATH",
)
def test_live_readonly_e2e_gcpu_workspace_roundtrip() -> None:
    """Live READ-ONLY E2E: Mount real /G-CPU/ + gcpu_vl_relay_v0.1.py + G-CPU_SYS_REGISTRY
    under bounded RAM (16 KiB) and step a workspace-anchored VL1: <-> VLKC capsule."""
    bus = ExternalMemoryBus(max_local_bytes=16_384)
    folder_mount = DriveWorkspaceMount(
        "live.gcpu.folder",
        DEFAULT_GCPU_FOLDER_ID,
        backend="gdrive_cli",
        kind="folder_manifest",
        max_local_bytes=16_384,
        max_list_items=25,
    )
    relay_mount = DriveWorkspaceMount(
        "live.gcpu.relay_py",
        DEFAULT_GCPU_RELAY_FILE_ID,
        backend="gdrive_cli",
        kind="file",
        max_local_bytes=16_384,
    )
    registry_mount = GcpuRegistryMount(
        "live.gcpu.lineage",
        spreadsheet_id=DEFAULT_GCPU_REGISTRY_ID,
        a1_range="Lineage_HighWater!A1:J10",
        backend="gsheets_cli",
        max_local_bytes=16_384,
    )
    bus.mount(folder_mount)
    bus.mount(relay_mount)
    bus.mount(registry_mount)

    assert folder_mount.total_bytes > 0
    assert relay_mount.total_bytes > 10_000
    assert len(registry_mount.rows) >= 5

    cap = KeyStateCapsule.from_lcg(
        capsule_id="cap.live.gcpu.e2e.v1",
        a=5,
        c=3,
        modulus=16,
        x0=1,
    )
    res = execute_gcpu_workspace_hop(
        external_bus=bus,
        capsule=cap,
        delta_steps=10**12,
        workspace_windows=[
            {"length": 1024, "offset": 0, "space_id": "live.gcpu.folder"},
            {"length": 1024, "offset": 0, "space_id": "live.gcpu.relay_py"},
            {"length": min(1024, registry_mount.total_bytes), "offset": 0, "space_id": "live.gcpu.lineage"},
        ],
        sender_node_id="VL_LOCAL_HOST",
        worker_node_id="GCPU_WORKSPACE_RELAY",
        sender_seed32_hex=SEED_ALPHA_HEX,
        worker_seed32_hex=SEED_BETA_HEX,
        verify_parity=True,
        include_wasm_parity=False,
    )
    assert res["bit_identical_path_and_vl1"] is True
    assert res["path_verification"]["status"] == "PASS"
    assert res["gcpu_relay_verification"]["status"] == "PASS"
    assert res["bus_stats"]["peak_resident_bytes"] <= 16_384
    assert len(res["gcpu_relay_receipt"]["workspace_anchors"]) == 3
    assert res["parity"]["bit_identical"] is True
