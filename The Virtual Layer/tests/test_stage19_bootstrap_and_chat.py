"""Tests for continuous hardware-agnostic OS bootstrap (`vl.bootstrap`) and post-bootstrap
Natural-Language Conversation plane (`vl.chat`, `/v1/chat`, `vl boot`, `vl chat`).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

import pytest

from vl.bootstrap import (
    BOOTSTRAP_MANIFEST_SCHEMA,
    VirtualLayerBootstrap,
    probe_substrates,
    verify_bootstrap_manifest,
)
from vl.canonical import GENESIS_DIGEST, domain_digest, validate_canonical_metadata_v1
from vl.chat import (
    CHAT_TURN_SCHEMA,
    ChatPluginRegistry,
    compile_nl_intent,
    verify_chat_turn_receipt,
)
from vl.daemon import VLDaemonClient
from vl.triad import EpistemicStatus

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


class _MockObserverHook:
    hook_id = "vl-observer.v0.5"

    def observe_nl(self, text: str, *, context: Mapping[str, Any]) -> Mapping[str, Any]:
        dg = domain_digest("vlo.obs.v1", {"len": len(text), "text": text})
        return {
            "coordinates": [11, -22, 33, -44],
            "genomic_bucket_5adic": 17,
            "h1_obstruction": 0,
            "hook_id": self.hook_id,
            "observation_digest": dg,
        }


class _MockGenomicHook:
    hook_id = "vld-genomic.gtn-v2.2"

    def __init__(self, *, k3_status: str = "TRUE") -> None:
        self._k3 = k3_status

    def encode_genomic(
        self, text: str, *, coordinates: Sequence[int] | None = None
    ) -> Mapping[str, Any]:
        seal = domain_digest("vld.gtn.seal.v1", {"coords": list(coordinates or []), "text": text})
        return {
            "hook_id": self.hook_id,
            "k3_status": self._k3,
            "rho_ppm": 420,
            "triple_seal_digest": seal,
            "vector_digest": seal,
        }


class _MockRibosomeHook:
    hook_id = "vdna-lang.ribosome-v0.4"

    def __init__(self, *, k3_status: str = "TRUE") -> None:
        self._k3 = k3_status

    def execute_strand(
        self, strand: str, *, profile: str = "C", inputs: Mapping[str, Any] | None = None
    ) -> Mapping[str, Any]:
        out_dg = domain_digest("vdna.exec.v1", {"profile": profile, "strand": strand})
        return {
            "atp_used": 64,
            "hook_id": self.hook_id,
            "k3_status": self._k3,
            "output_digest": out_dg,
            "profile": profile,
        }


def test_probe_substrates_zero_float_and_determinism() -> None:
    report = probe_substrates(WORKSPACE_ROOT)
    d = report.to_dict()
    validate_canonical_metadata_v1(d)
    assert d["python_exact_available"] is True
    assert d["active_nucleus"] in ("rust_native", "wasm_zero_import", "python_exact")
    assert "python_exact" in d["substrates_available"]
    if d["wasm_available"]:
        assert d["wasm_bytes"] > 0
        assert d["wasm_sha256"] != GENESIS_DIGEST


def test_bootstrap_lifecycle_resumable_and_http_status(tmp_path: Path) -> None:
    data_dir = tmp_path / "vl_os_data"
    with VirtualLayerBootstrap(data_dir, host="127.0.0.1", port=0, start_http=True) as boot1:
        res1 = boot1.status()
        assert res1["booted"] is True
        m1 = res1["manifest"]
        ok, errs = verify_bootstrap_manifest(m1)
        assert ok, errs
        assert m1["schema"] == BOOTSTRAP_MANIFEST_SCHEMA
        assert m1["boot_epoch"] == 1
        assert m1["resumed"] is False
        assert m1["mesh_registered_nodes"] >= 1
        assert m1["daemon_url"].startswith("http://127.0.0.1:")

        # Live HTTP client checks against bootstrapped daemon
        client = VLDaemonClient(m1["daemon_url"])
        bs = client.bootstrap_status()
        assert bs["bootstrapped"] is True
        assert bs["manifest"]["boot_id"] == m1["boot_id"]

        # Tamper detection on bootstrap manifest
        tampered = dict(m1)
        tampered["boot_epoch"] = 999
        ok_bad, errs_bad = verify_bootstrap_manifest(tampered)
        assert not ok_bad
        assert any("receipt_digest" in e for e in errs_bad)

    # Second boot against same data_dir must resume monotonically
    with VirtualLayerBootstrap(data_dir, host="127.0.0.1", port=0, start_http=False) as boot2:
        m2 = boot2.status()["manifest"]
        ok2, errs2 = verify_bootstrap_manifest(m2)
        assert ok2, errs2
        assert m2["boot_id"] == m1["boot_id"]
        assert m2["boot_epoch"] == 2
        assert m2["resumed"] is True


def test_nl_chat_plane_certified_routes_and_hypothesis_separation(tmp_path: Path) -> None:
    data_dir = tmp_path / "vl_chat_data"
    with VirtualLayerBootstrap(data_dir, host="127.0.0.1", port=0, start_http=True) as boot:
        url = boot.status()["daemon_url"]
        client = VLDaemonClient(url)

        # 1a. Unwrapped prefix -> honestly REFUSED (Fitted != Certified)
        t1_ref = client.chat("discover 3,10,17,24,31 jump 100", session_id="alpha")
        assert t1_ref["status"] == "OK"
        assert t1_ref["intent"]["kind"] == "sequence_navigate"
        assert t1_ref["epistemic_status"] == EpistemicStatus.REFUSED.value
        ok0, errs0 = verify_chat_turn_receipt(t1_ref["receipt"])
        assert ok0, errs0
        assert t1_ref["receipt"]["schema"] == CHAT_TURN_SCHEMA
        assert t1_ref["receipt"]["turn_seq"] == 1
        assert t1_ref["receipt"]["prev_digest"] == GENESIS_DIGEST

        # 1b. Wrapped modular sequence -> CERTIFIED_GROUND
        t1 = client.chat("discover 1,4,7,10,2,5,8,0,3,6 mod 11 jump 100", session_id="alpha")
        assert t1["status"] == "OK"
        assert t1["intent"]["kind"] == "sequence_navigate"
        assert t1["epistemic_status"] == EpistemicStatus.CERTIFIED_GROUND.value
        ok1, errs1 = verify_chat_turn_receipt(t1["receipt"])
        assert ok1, errs1
        assert t1["receipt"]["turn_seq"] == 2
        assert t1["receipt"]["prev_digest"] == t1_ref["receipt"]["receipt_digest"]

        # 2. Rule 90 CA navigation -> CERTIFIED_GROUND, hash-chained to turn 2
        t2 = client.chat("navigate rule 90 cells 101 steps 500", session_id="alpha")
        assert t2["intent"]["kind"] == "ca_navigate"
        assert t2["epistemic_status"] == EpistemicStatus.CERTIFIED_GROUND.value
        ok2, errs2 = verify_chat_turn_receipt(t2["receipt"])
        assert ok2, errs2
        assert t2["receipt"]["turn_seq"] == 3
        assert t2["receipt"]["prev_digest"] == t1["receipt"]["receipt_digest"]

        # 3. Capsule navigation -> CERTIFIED_GROUND
        t3 = client.chat("capsule lcg_mod steps 2048", session_id="alpha")
        assert t3["intent"]["kind"] == "capsule_navigate"
        assert t3["epistemic_status"] == EpistemicStatus.CERTIFIED_GROUND.value
        assert t3["receipt"]["prev_digest"] == t2["receipt"]["receipt_digest"]

        # 4. General NL utterance -> strictly HYPOTHESIS (Fitted != Certified)
        t4 = client.chat("Tell me what you observe about this session", session_id="alpha")
        assert t4["intent"]["kind"] == "nl_observe"
        assert t4["epistemic_status"] == EpistemicStatus.HYPOTHESIS.value
        ok4, errs4 = verify_chat_turn_receipt(t4["receipt"])
        assert ok4, errs4
        assert t4["receipt"]["turn_seq"] == 5
        assert t4["receipt"]["prev_digest"] == t3["receipt"]["receipt_digest"]

        # 5. Unbound vDNA strand -> fail-closed HYPOTHESIS
        t5 = client.chat("vdna: ACGTACGTACGT profile C", session_id="alpha")
        assert t5["intent"]["kind"] == "vdna_strand"
        assert t5["epistemic_status"] == EpistemicStatus.HYPOTHESIS.value
        assert t5["execution"]["hook_bound"] is False

        # 6. History persistence via GET /v1/chat/history
        hist = client.chat_history(session_id="alpha", limit=10)
        assert hist["total_turns"] == 6
        assert len(hist["turns"]) == 6

        # 7. Receipt tamper detection (including zero-float rejection)
        tampered = dict(t4["receipt"])
        tampered["genomic_bucket_5adic"] = 1.5  # float forbidden
        ok_f, errs_f = verify_chat_turn_receipt(tampered)
        assert not ok_f
        assert errs_f


def test_nl_chat_plane_sibling_plugin_hooks(tmp_path: Path) -> None:
    data_dir = tmp_path / "vl_hooks_data"
    with VirtualLayerBootstrap(
        data_dir,
        start_http=False,
        observer_hook=_MockObserverHook(),
        genomic_hook=_MockGenomicHook(k3_status="TRUE"),
        ribosome_hook=_MockRibosomeHook(k3_status="TRUE"),
    ) as boot:
        manifest = boot.status()["manifest"]
        assert manifest["registered_hooks"] == {
            "genomic": "vld-genomic.gtn-v2.2",
            "observer": "vl-observer.v0.5",
            "ribosome": "vdna-lang.ribosome-v0.4",
        }

        # Genomic-Algebra hook execution -> CERTIFIED_GROUND + bucket from Observer hook
        g_turn = boot.chat("genomic: project neural state space", session_id="hooks")
        assert g_turn["intent"]["kind"] == "genomic_encode"
        assert g_turn["epistemic_status"] == EpistemicStatus.CERTIFIED_GROUND.value
        assert g_turn["receipt"]["genomic_bucket_5adic"] == 17
        assert g_turn["receipt"]["observer_hook"] == "vl-observer.v0.5"
        assert g_turn["receipt"]["genomic_hook"] == "vld-genomic.gtn-v2.2"

        # vDNA-Lang Ribosome hook execution -> CERTIFIED_GROUND
        v_turn = boot.chat("vdna: ACGTACGTACGT profile B", session_id="hooks")
        assert v_turn["intent"]["kind"] == "vdna_strand"
        assert v_turn["epistemic_status"] == EpistemicStatus.CERTIFIED_GROUND.value
        assert v_turn["execution"]["ribosome_result"]["profile"] == "B"
        assert v_turn["execution"]["ribosome_result"]["atp_used"] == 64

        # Fail-closed K3=FALSE refusal from Ribosome hook
        boot.plugins.register_ribosome(_MockRibosomeHook(k3_status="FALSE"))
        r_turn = boot.chat("vdna: TTTTTTTTGGGG", session_id="hooks")
        assert r_turn["epistemic_status"] == EpistemicStatus.REFUSED.value


def test_cli_boot_once_and_chat_e2e(tmp_path: Path) -> None:
    data_dir = tmp_path / "cli_data"
    env = {"PYTHONPATH": f"{WORKSPACE_ROOT / 'python'}{';' if sys.platform == 'win32' else ':'}{WORKSPACE_ROOT}"}
    import os

    full_env = {**os.environ, **env}

    p_boot = subprocess.run(
        [sys.executable, "-m", "vl", "boot", "--once", "--data-dir", str(data_dir)],
        capture_output=True,
        text=True,
        env=full_env,
        timeout=30,
    )
    assert p_boot.returncode == 0, p_boot.stderr
    boot_out = json.loads(p_boot.stdout)
    assert boot_out["status"] == "BOOTED"
    ok, errs = verify_bootstrap_manifest(boot_out["manifest"])
    assert ok, errs

    p_chat = subprocess.run(
        [sys.executable, "-m", "vl", "chat", "status", "--data-dir", str(data_dir), "--session", "cli"],
        capture_output=True,
        text=True,
        env=full_env,
        timeout=30,
    )
    assert p_chat.returncode == 0, p_chat.stderr
    chat_out = json.loads(p_chat.stdout)
    assert chat_out["status"] == "OK"
    assert chat_out["epistemic_status"] == EpistemicStatus.CERTIFIED_GROUND.value
    ok_c, errs_c = verify_chat_turn_receipt(chat_out["receipt"])
    assert ok_c, errs_c


def test_phase3b_operational_evidence_savce_and_vlmath_bridge() -> None:
    from adapters.ecosystem_bridge.vlmath_bridge import verify_operational_lts_against_lean
    from vl.triad import (
        K3,
        OperationalEvidence,
        normalize_k3_and_conflict,
        savce_k3_int_to_vl,
        vl_k3_to_savce_int,
    )

    # Bijection between B^2 and (K3_wire, conflict_h1)
    states = [OperationalEvidence(s, r) for s in (False, True) for r in (False, True)]
    wires = [e.to_k3_with_conflict() for e in states]
    assert len(set(wires)) == 4
    for e, (k3s, c) in zip(states, wires):
        assert OperationalEvidence.from_k3_with_conflict(k3s, c) == e

    # SAVCE enum swap protection: SAVCE TRUE=1 <-> vl.triad TRUE=2, SAVCE UNKNOWN=2 <-> vl.triad UNKNOWN=1
    assert savce_k3_int_to_vl(0) is K3.FALSE
    assert savce_k3_int_to_vl(1) is K3.TRUE
    assert savce_k3_int_to_vl(2) is K3.UNKNOWN
    assert all(savce_k3_int_to_vl(vl_k3_to_savce_int(k)) is k for k in K3)
    assert normalize_k3_and_conflict(1, from_savce_int=True) == ("true", False)
    assert normalize_k3_and_conflict("true", conflict_h1=True) == ("unknown", True)

    # Live VL-Math Lean 4 OperationalLogic + OperationalLTS bridge check
    res = verify_operational_lts_against_lean()
    assert res.passed, res.errors
    assert res.checks_passed == res.checks_total == 6


def test_phase3b_capsule_vdnat_gtns_envelopes_and_u64_folding() -> None:
    from vl.capsule import (
        CapsuleError,
        KeyStateCapsule,
        VALID_HOLONOMY_SEAL_TAGS,
        fold_u64_to_pair,
        unfold_pair_to_u64,
    )

    assert VALID_HOLONOMY_SEAL_TAGS == frozenset({"istar8_2i_u64", "sl2_z32_lane8"})
    big_u64 = (1 << 63) + 0x1234_5678_9ABC_DEF0
    hi32, lo32 = fold_u64_to_pair(big_u64)
    assert hi32 < (1 << 32) and lo32 < (1 << 32)
    assert unfold_pair_to_u64(hi32, lo32) == big_u64

    vdna_cap = KeyStateCapsule.from_vdnat_envelope(
        capsule_id="cap.vdnat.01",
        strand_bytes=b"\x1b\xe4\x90\xff",
        profile="C",
        atp_used=16,
        lineage_u64=big_u64,
        k3_status="true",
        conflict_h1=False,
        seal_tag="istar8_2i_u64",
    )
    validate_canonical_metadata_v1(vdna_cap.to_dict())
    assert vdna_cap.substrate == "vdnat_strand"
    assert unfold_pair_to_u64(vdna_cap.state["lineage_hi32"], vdna_cap.state["lineage_lo32"]) == big_u64

    gtns_cap = KeyStateCapsule.from_gtns_envelope(
        capsule_id="cap.gtns.01",
        triple_seal_digest=vdna_cap.capsule_digest,
        codec_profile="FWHT_Q4G32",
        container_version="2.2",
        five_adic_bucket=11,
        rho_ppm=125,
        k3_status="true",
        conflict_h1=False,
        seal_tag="sl2_z32_lane8",
    )
    validate_canonical_metadata_v1(gtns_cap.to_dict())
    assert gtns_cap.substrate == "gtns_container"
    assert gtns_cap.law["seal_tag"] == "sl2_z32_lane8"

    with pytest.raises(CapsuleError):
        KeyStateCapsule.from_gtns_envelope(
            capsule_id="cap.gtns.bad",
            triple_seal_digest=vdna_cap.capsule_digest,
            seal_tag="ambiguous_tag",
        )


def test_phase3b_auto_discovered_triad_hooks_and_standalone_auditors(tmp_path: Path) -> None:
    data_dir = tmp_path / "vl_phase3b"
    with VirtualLayerBootstrap(data_dir, start_http=False, auto_discover_hooks=True) as boot:
        manifest = boot.status()["manifest"]
        hooks = manifest["registered_hooks"]
        assert hooks["observer"].startswith("vl-observer.")
        assert hooks["genomic"].startswith("vld-genomic.")
        assert hooks["ribosome"].startswith("vdna-lang.")

        g_turn = boot.chat("genomic: encode algebraic manifold", session_id="triad")
        assert g_turn["epistemic_status"] == EpistemicStatus.CERTIFIED_GROUND.value
        assert g_turn["execution"]["genomic_result"]["seal_tag"] == "sl2_z32_lane8"

        v_turn = boot.chat("vdna: ACGTACGTACGTACGT profile C", session_id="triad")
        assert v_turn["epistemic_status"] == EpistemicStatus.CERTIFIED_GROUND.value
        assert v_turn["execution"]["ribosome_result"]["seal_tag"] == "istar8_2i_u64"
        assert v_turn["execution"]["ribosome_result"]["atp_used"] == 16

        # Invalid non-quad strand must fail closed (REFUSED)
        bad_turn = boot.chat("vdna: XYZINVALID", session_id="triad")
        assert bad_turn["epistemic_status"] == EpistemicStatus.REFUSED.value

        # Verify emitted manifests & chat receipts with BOTH standalone zero-import auditors!
        bm_path = tmp_path / "manifest.json"
        ct_path = tmp_path / "chat_turn.json"
        bm_path.write_text(json.dumps(boot.status()["manifest"], sort_keys=True), encoding="utf-8")
        ct_path.write_text(json.dumps(v_turn["receipt"], sort_keys=True), encoding="utf-8")

        for bundle_path in (bm_path, ct_path):
            p_py = subprocess.run(
                [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(bundle_path)],
                capture_output=True,
                text=True,
                timeout=20,
            )
            assert p_py.returncode == 0, p_py.stderr
            assert json.loads(p_py.stdout)["status"] == "PASS"

            p_js = subprocess.run(
                ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(bundle_path)],
                capture_output=True,
                text=True,
                timeout=20,
            )
            assert p_js.returncode == 0, p_js.stderr
            assert json.loads(p_js.stdout)["status"] == "PASS"
