"""Stage 18 Pillars 3 & 4 Tests:
1. NAT-Proof Outbound-Only WAN Mesh Inversion Relay (`adapters/fab16m_mesh/wan_relay.py`):
   - `RelayEnvelope` (`VL1:` sub-MTU signed Ed25519 task/result envelopes, TTL, replay nonce guard, zip-bomb defense)
   - `InMemoryInversionRelay`, `HttpInversionRelay` + Bearer-gated `VLDaemonHTTPServer /v1/relay/*`, and
     `DriveInversionRelay` (`/G-CPU/00_mailboxes/` `shell=False` `gdrive` transport)
   - Zero-trust coordinator verification independently stepping original `VLKC` binary and refusing tampered slices
2. Single-Command Installable PEP 621 Packaging (`pyproject.toml`)
3. Adversarial Reproducible Benchmark Harness (`vl.bench` + `vl bench` 29th CLI command + `vl.benchmark-scorecard.v1`)
4. 25-Schema Zero-Import Standalone Auditors (`verifiers/audit.py` + `verifiers/audit.mjs`) bit-identical parity.
"""

from __future__ import annotations

import ast
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import tomllib
from typing import Any
import zlib

import pytest

from adapters.fab16m_mesh.wan_relay import (
    DEFAULT_SUB_MTU_BYTES,
    DriveInversionRelay,
    HttpInversionRelay,
    InMemoryInversionRelay,
    RelayEnvelope,
    ReplayNonceGuard,
    WanRelayCoordinator,
    WanRelayWorker,
    _guarded_gdrive_call,
)
from vl.authority import AuthorityRefusedError
from vl.bench import (
    BENCHMARK_SCORECARD_REQUIRED_KEYS,
    BENCHMARK_SCORECARD_SCHEMA,
    build_benchmark_scorecard,
    format_scorecard_markdown,
    verify_benchmark_scorecard,
)
from vl.canonical import Ed25519Keypair, domain_digest
from vl.capsule import KeyStateCapsule, encode_vlkc_binary
from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime
from vl.net_guard import pinned_http_request

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PY = WORKSPACE_ROOT / "verifiers" / "audit.py"
AUDIT_MJS = WORKSPACE_ROOT / "verifiers" / "audit.mjs"
PYPROJECT_PATH = WORKSPACE_ROOT / "pyproject.toml"
WAN_RELAY_PATH = WORKSPACE_ROOT / "adapters" / "fab16m_mesh" / "wan_relay.py"

EXPECTED_25_SCHEMAS: frozenset[str] = frozenset(
    {
        "vl.continuity-bundle.v1",
        "vl.rewrite-proof.v1",
        "vl.sheaf-bundle.v1",
        "vl.snc-capsule.v1",
        "vl.koopman-bundle.v1",
        "vl.pfg001-flow.v1",
        "vl.vi-consensus.v1",
        "vl.precision-enclosure.v1",
        "vl.symplectic-ray.v1",
        "vl.lift-receipt.v1",
        "vl.model-state-snapshot.v2",
        "vl.procedural-model-genome.v1",
        "vl.key-state-capsule.v1",
        "vl.path-compute-receipt.v1",
        "vl.gcpu-relay.v1",
        "vl.workspace-coherence.v1",
        "vl.hardware-realizer.v1",
        "vl.fleet-dispatch.v1",
        "vl.eg2-fleet-expansion.v1",
        "vl.fab16m-mesh.v1",
        "vl.vllang-execution.v1",
        "vl.workbench-session.v1",
        "vl.obstruction-route.v1",
        "vl.internet-vi.v1",
        "vl.benchmark-scorecard.v1",
    }
)


def _sample_capsules() -> list[tuple[str, int, bytes, int]]:
    cap_lcg = KeyStateCapsule.from_lcg(
        capsule_id="s18.wan.lcg",
        a=1103515245,
        c=12345,
        modulus=1 << 31,
        x0=42,
        origin=0,
        stride=1,
        tick=10,
    )
    cap_z32 = KeyStateCapsule.from_affine_z32(
        capsule_id="s18.wan.z32",
        values=[7, 13, 1],
        matrix=[[1, 1, 3], [0, 1, 5], [0, 0, 1]],
        origin=0,
        stride=1,
        tick=5,
    )

    def _xs32(v: int) -> int:
        v &= 0xFFFF_FFFF
        v ^= (v << 13) & 0xFFFF_FFFF
        v ^= (v >> 17) & 0xFFFF_FFFF
        v ^= (v << 5) & 0xFFFF_FFFF
        return v & 0xFFFF_FFFF

    a_cols = [_xs32(1 << j) if j < 32 else 0 for j in range(64)]
    cap_gf2 = KeyStateCapsule.from_gf2_affine(
        capsule_id="s18.wan.gf2",
        n_words=1,
        x_words=[0xCAFEBABE],
        b_words=[0],
        a_cols=a_cols,
        origin=0,
        stride=1,
        tick=0,
    )
    return [
        ("s18-slice-lcg", 42, encode_vlkc_binary(cap_lcg), 1000),
        ("s18-slice-z32", 8_388_608, encode_vlkc_binary(cap_z32), 500),
        ("s18-slice-gf2", 16_777_215, encode_vlkc_binary(cap_gf2), 250),
    ]


def _make_valid_scorecard(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "all_checks_passed": True,
        "bqp64_collapse_ms": 6,
        "bqp8_hankel_ms": 65,
        "fwht_rust_speedup_milli": 2_100,
        "internet_vi_mrr_gain_ppm": 45_000,
        "php21_unsat_ms": 85,
        "platform": "win32-amd64",
        "rust_native_loaded": True,
        "schema": BENCHMARK_SCORECARD_SCHEMA,
        "scorecard_id": "s18-test-scorecard",
        "vlkc_jump_us": 8,
        "wan_relay_refused_tampered": 1,
        "wan_relay_verified_slices": 2,
        "wasm_zero_import_verified": True,
    }
    body.update(overrides)
    return {**body, "receipt_digest": domain_digest(BENCHMARK_SCORECARD_SCHEMA, body)}


def _run_auditor_raw(
    cmd: list[str], tmp_path: Path, raw_bytes: bytes | str, name: str
) -> subprocess.CompletedProcess[str]:
    p = tmp_path / name
    if isinstance(raw_bytes, bytes):
        p.write_bytes(raw_bytes)
    else:
        p.write_text(raw_bytes, encoding="utf-8")
    return subprocess.run(
        [*cmd, "--bundle", str(p)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _assert_both_pass_identical(tmp_path: Path, bundle: dict[str, Any], tag: str) -> dict[str, Any]:
    raw = json.dumps(bundle, sort_keys=True, allow_nan=False)
    py_p = _run_auditor_raw([sys.executable, str(AUDIT_PY)], tmp_path, raw, f"{tag}_py.json")
    js_p = _run_auditor_raw(["node", str(AUDIT_MJS)], tmp_path, raw, f"{tag}_js.json")
    assert py_p.returncode == 0, f"audit.py failed on {tag}: {py_p.stderr or py_p.stdout}"
    assert js_p.returncode == 0, f"audit.mjs failed on {tag}: {js_p.stderr or js_p.stdout}"
    py_out = json.loads(py_p.stdout)
    js_out = json.loads(js_p.stdout)
    assert py_out["status"] == "PASS"
    assert py_out == js_out
    assert json.dumps(py_out, sort_keys=True) == json.dumps(js_out, sort_keys=True)
    return py_out


def _assert_both_fail_closed(tmp_path: Path, raw_or_obj: dict[str, Any] | bytes | str, tag: str) -> None:
    raw = (
        json.dumps(raw_or_obj, sort_keys=True, allow_nan=False)
        if isinstance(raw_or_obj, dict)
        else raw_or_obj
    )
    py_p = _run_auditor_raw([sys.executable, str(AUDIT_PY)], tmp_path, raw, f"bad_{tag}_py.json")
    js_p = _run_auditor_raw(["node", str(AUDIT_MJS)], tmp_path, raw, f"bad_{tag}_js.json")
    assert py_p.returncode != 0, f"audit.py unexpectedly accepted {tag}"
    assert js_p.returncode != 0, f"audit.mjs unexpectedly accepted {tag}"


# ============================================================================
# 1. NAT-Proof WAN Relay Envelopes (VL1: Sub-MTU, Ed25519, TTL, Replay, Zip-Bomb)
# ============================================================================


def test_relay_envelope_vl1_sub_mtu_ed25519_ttl_and_replay_guard() -> None:
    kp = Ed25519Keypair.from_seed(bytes.fromhex("ab" * 32))
    other_kp = Ed25519Keypair.from_seed(bytes.fromhex("cd" * 32))
    trusted = {"coord-nat-1": kp.public_key_hex}
    now = int(time.time())
    guard = ReplayNonceGuard()

    # All 3 VLKC substrates pack strictly under 1400B sub-MTU with VL1: prefix & Ed25519 signature
    for sid, locus, wire, steps in _sample_capsules():
        env = RelayEnvelope.create(
            kind="task",
            slice_id=sid,
            locus_id=locus,
            delta_steps=steps,
            sender_id="coord-nat-1",
            keypair=kp,
            vlkc_wire_bytes=wire,
            ttl_seconds=120,
            issued_at_unix=now,
        )
        tok = env.encode_token()
        assert tok.startswith("VL1:")
        assert len(tok.encode("ascii")) <= DEFAULT_SUB_MTU_BYTES

        decoded = RelayEnvelope.decode_token(
            tok,
            expected_kind="task",
            trusted_pubkeys=trusted,
            now_unix=now + 10,
            nonce_guard=guard,
        )
        assert decoded.slice_id == sid
        assert decoded.locus_id == locus
        assert decoded.vlkc_wire_bytes() == wire
        assert decoded.envelope_digest == env.envelope_digest

        # Replay of the exact same nonce MUST fail closed
        with pytest.raises(AuthorityRefusedError, match="ERELAY_REPLAY_NONCE"):
            RelayEnvelope.decode_token(
                tok,
                expected_kind="task",
                trusted_pubkeys=trusted,
                now_unix=now + 11,
                nonce_guard=guard,
            )

    # Adversarial controls on envelope verification
    sid, locus, wire, steps = _sample_capsules()[0]
    env = RelayEnvelope.create(
        kind="task",
        slice_id=sid,
        locus_id=locus,
        delta_steps=steps,
        sender_id="coord-nat-1",
        keypair=kp,
        vlkc_wire_bytes=wire,
        ttl_seconds=60,
        issued_at_unix=now,
    )
    tok = env.encode_token()

    # Expired TTL refused
    with pytest.raises(AuthorityRefusedError, match="ERELAY_EXPIRED"):
        RelayEnvelope.decode_token(tok, trusted_pubkeys=trusted, now_unix=now + 61)

    # Far-future issued_at clock skew refused
    with pytest.raises(AuthorityRefusedError, match="ERELAY_FUTURE_TIMESTAMP"):
        RelayEnvelope.decode_token(tok, trusted_pubkeys=trusted, now_unix=now - 500)

    # Untrusted sender pubkey refused
    with pytest.raises(AuthorityRefusedError, match="ERELAY_UNTRUSTED_SENDER"):
        RelayEnvelope.decode_token(tok, trusted_pubkeys={"coord-nat-1": other_kp.public_key_hex}, now_unix=now)

    # Tampered signature bit refused
    bad_dict = env.to_dict()
    flipped = ("0" if bad_dict["sig_hex"][0] != "0" else "1") + bad_dict["sig_hex"][1:]
    bad_dict["sig_hex"] = flipped
    with pytest.raises(AuthorityRefusedError, match="ERELAY_BAD_ED25519_SIGNATURE"):
        RelayEnvelope.from_dict_verified(bad_dict, now_unix=now)

    # Zip-bomb payload exceeding max_decompressed_bytes refused
    bomb_comp = zlib.compress(b"A" * 100_000, level=9)
    bomb_tok = "VL1:" + base64.urlsafe_b64encode(bomb_comp).decode("ascii").rstrip("=")
    with pytest.raises(AuthorityRefusedError, match="ERELAY_ZIP_BOMB"):
        RelayEnvelope.decode_token(bomb_tok, max_decompressed_bytes=4096)


# ============================================================================
# 2. InMemoryInversionRelay Zero-Trust Coordinator Verification & Tamper Refusal
# ============================================================================


def test_inmemory_inversion_relay_zero_trust_coordinator_refuses_tampered() -> None:
    relay = InMemoryInversionRelay()
    coord_kp = Ed25519Keypair.from_seed(bytes.fromhex("10" * 32))
    honest_kp = Ed25519Keypair.from_seed(bytes.fromhex("20" * 32))
    rogue_kp = Ed25519Keypair.from_seed(bytes.fromhex("30" * 32))

    coord = WanRelayCoordinator(
        relay,
        coordinator_id="nat-coord",
        keypair=coord_kp,
        trusted_worker_pubkeys={
            "worker-honest": honest_kp.public_key_hex,
            "worker-rogue": rogue_kp.public_key_hex,
        },
        channel="stage18",
    )
    honest = WanRelayWorker(
        relay,
        worker_id="worker-honest",
        keypair=honest_kp,
        trusted_coordinator_pubkeys={"nat-coord": coord_kp.public_key_hex},
        channel="stage18",
    )
    rogue = WanRelayWorker(
        relay,
        worker_id="worker-rogue",
        keypair=rogue_kp,
        trusted_coordinator_pubkeys={"nat-coord": coord_kp.public_key_hex},
        channel="stage18",
    )

    for sid, locus, wire, steps in _sample_capsules():
        pub = coord.publish_slice(slice_id=sid, locus_id=locus, vlkc_wire_bytes=wire, delta_steps=steps)
        assert pub["token_bytes"] <= DEFAULT_SUB_MTU_BYTES

    assert honest.poll_and_execute_once(tamper_output=False) is not None
    assert honest.poll_and_execute_once(tamper_output=False) is not None
    assert rogue.poll_and_execute_once(tamper_output=True) is not None
    assert honest.poll_and_execute_once(tamper_output=False) is None

    # Simulate a compromised relay also injecting an invalid raw token
    relay.inject_raw_result("VL1:not-valid-zlib", channel="stage18", slice_id="forged-raw")

    summary = coord.collect_and_verify(max_items=10)
    assert summary["verified_slices"] == 2
    assert summary["refused_tampered"] == 2
    reasons = [o.get("reason", "") for o in summary["outcomes"] if not o["verified"]]
    assert any("ERELAY_VLKC_TAMPERED" in r for r in reasons)
    assert coord.stats()["verified_slices"] == 2
    assert coord.stats()["refused_tampered"] == 2


# ============================================================================
# 3. Live HttpInversionRelay + VLDaemonHTTPServer `/v1/relay/*` Bearer Auth
# ============================================================================


def test_http_inversion_relay_daemon_bearer_auth_and_live_e2e(tmp_path: Path) -> None:
    token = "stage18-wan-relay-secret"
    rt = VLDaemonRuntime(tmp_path / "daemon_relay")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token=token)
    base_url = srv.start_background()
    try:
        # 1. Strict HTTP 401 Bearer auth guard on ALL /v1/relay/* routes
        for method, route, body in (
            ("GET", "/v1/relay/status", None),
            ("POST", "/v1/relay/publish", {"token": "VL1:abc"}),
            ("POST", "/v1/relay/poll", {"worker_id": "w1"}),
            ("POST", "/v1/relay/submit", {"token": "VL1:abc"}),
            ("POST", "/v1/relay/collect", {}),
        ):
            raw_body = None if body is None else json.dumps(body).encode("utf-8")
            hdrs_base = {"Content-Type": "application/json"} if raw_body is not None else {}
            r_no = pinned_http_request(
                f"{base_url}{route}", method=method, headers=hdrs_base, body=raw_body, allowed_hosts=("127.0.0.1",)
            )
            assert r_no.status == 401, f"{method} {route} without token must return 401"
            r_bad = pinned_http_request(
                f"{base_url}{route}",
                method=method,
                headers={**hdrs_base, "Authorization": "Bearer wrong-token"},
                body=raw_body,
                allowed_hosts=("127.0.0.1",),
            )
            assert r_bad.status == 401, f"{method} {route} with wrong token must return 401"

        # 2. Live outbound-only HttpInversionRelay coordinator + honest & Byzantine workers
        relay = HttpInversionRelay(base_url, auth_token=token, allowed_hosts=("127.0.0.1",))
        coord_kp = Ed25519Keypair.from_seed(bytes.fromhex("41" * 32))
        honest_kp = Ed25519Keypair.from_seed(bytes.fromhex("42" * 32))
        rogue_kp = Ed25519Keypair.from_seed(bytes.fromhex("43" * 32))

        coord = WanRelayCoordinator(
            relay,
            coordinator_id="http-coord",
            keypair=coord_kp,
            trusted_worker_pubkeys={
                "http-honest": honest_kp.public_key_hex,
                "http-rogue": rogue_kp.public_key_hex,
            },
            channel="wan-live",
        )
        honest = WanRelayWorker(
            relay,
            worker_id="http-honest",
            keypair=honest_kp,
            trusted_coordinator_pubkeys={"http-coord": coord_kp.public_key_hex},
            channel="wan-live",
        )
        rogue = WanRelayWorker(
            relay,
            worker_id="http-rogue",
            keypair=rogue_kp,
            trusted_coordinator_pubkeys={"http-coord": coord_kp.public_key_hex},
            channel="wan-live",
        )

        # Malformed token rejected at relay boundary (HTTP 403 -> AuthorityRefusedError)
        with pytest.raises(AuthorityRefusedError, match="403"):
            relay.publish("NOT_VL1_TOKEN", channel="wan-live")

        published_tokens: list[str] = []
        for sid, locus, wire, steps in _sample_capsules():
            pub = coord.publish_slice(slice_id=sid, locus_id=locus, vlkc_wire_bytes=wire, delta_steps=steps)
            published_tokens.append(pub["token"])

        # Replaying an already-published task token directly to /v1/relay/publish MUST fail closed (403)
        with pytest.raises(AuthorityRefusedError, match="403"):
            relay.publish(published_tokens[0], channel="wan-live")

        assert honest.poll_and_execute_once(tamper_output=False) is not None
        assert honest.poll_and_execute_once(tamper_output=False) is not None
        assert rogue.poll_and_execute_once(tamper_output=True) is not None

        summary = coord.collect_and_verify(max_items=10)
        assert summary["verified_slices"] == 2
        assert summary["refused_tampered"] == 1

        st = VLDaemonClient(base_url, auth_token=token).relay_status(channel="wan-live")
        assert st["published_total"] == 3
        assert st["submitted_total"] == 3
        assert st["collected_total"] == 3
        assert st["rejected_total"] >= 2
    finally:
        srv.stop()


# ============================================================================
# 4. DriveInversionRelay (`/G-CPU/00_mailboxes/`, `shell=False` & Security Guards)
# ============================================================================


def test_drive_inversion_relay_shell_false_and_security_guards() -> None:
    # Static guard: wan_relay.py MUST NEVER invoke shell=True
    src = WAN_RELAY_PATH.read_text(encoding="utf-8")
    assert "shell=True" not in src
    assert "shell=False" in src

    # Security guards against injection & destructive subcommands
    with pytest.raises(AuthorityRefusedError):
        DriveInversionRelay(folder_id="--delete-all")
    with pytest.raises(AuthorityRefusedError):
        DriveInversionRelay(account="bad email; rm -rf /")
    for bad_cmd in (
        ["mutate", "delete", "1XP5BkvVKjnwEq0IBZXS2btZPLlAfdP4s"],
        ["mutate", "trash", "1XP5BkvVKjnwEq0IBZXS2btZPLlAfdP4s"],
        ["mutate", "share", "1XP5BkvVKjnwEq0IBZXS2btZPLlAfdP4s"],
        ["readonly", "delete", "1XP5BkvVKjnwEq0IBZXS2btZPLlAfdP4s"],
    ):
        with pytest.raises(AuthorityRefusedError):
            _guarded_gdrive_call(
                bad_cmd,
                allow_mutate=True,
                timeout_seconds=5.0,
                account=None,
                cli_runner=None,
            )

    # Full deterministic outbound-only Drive mailbox round-trip via mock gdrive CLI runner
    drive_files: dict[str, dict[str, Any]] = {}
    cli_log: list[list[str]] = []
    next_id = [100]

    def _mock_gdrive(cli_name: str, args: Any, timeout: float, account: str | None) -> tuple[int, str, str]:
        del timeout, account
        assert cli_name == "gdrive"
        alist = list(args)
        cli_log.append(alist)
        if alist[:2] == ["mutate", "upload"]:
            src_path = Path(alist[2])
            next_id[0] += 1
            fid = f"1DriveRelayMockFileID{next_id[0]:04d}"
            drive_files[fid] = {"id": fid, "name": src_path.name, "content": src_path.read_text(encoding="utf-8")}
            return (0, json.dumps({"id": fid, "name": src_path.name}), "")
        if alist[:2] == ["readonly", "ls"]:
            entries = [{"id": f["id"], "name": f["name"]} for f in drive_files.values()]
            return (0, json.dumps(entries), "")
        if alist[:2] == ["readonly", "download"]:
            fid = alist[2]
            out_idx = alist.index("--out") + 1
            Path(alist[out_idx]).write_text(drive_files[fid]["content"], encoding="utf-8")
            return (0, "", "")
        return (1, "", f"unexpected gdrive args: {alist}")

    relay = DriveInversionRelay(cli_runner=_mock_gdrive)
    coord_kp = Ed25519Keypair.from_seed(bytes.fromhex("51" * 32))
    honest_kp = Ed25519Keypair.from_seed(bytes.fromhex("52" * 32))
    rogue_kp = Ed25519Keypair.from_seed(bytes.fromhex("53" * 32))

    coord = WanRelayCoordinator(
        relay,
        coordinator_id="drive-coord",
        keypair=coord_kp,
        trusted_worker_pubkeys={
            "drive-honest": honest_kp.public_key_hex,
            "drive-rogue": rogue_kp.public_key_hex,
        },
        channel="gcpu",
    )
    honest = WanRelayWorker(
        relay,
        worker_id="drive-honest",
        keypair=honest_kp,
        trusted_coordinator_pubkeys={"drive-coord": coord_kp.public_key_hex},
        channel="gcpu",
    )
    rogue = WanRelayWorker(
        relay,
        worker_id="drive-rogue",
        keypair=rogue_kp,
        trusted_coordinator_pubkeys={"drive-coord": coord_kp.public_key_hex},
        channel="gcpu",
    )

    caps = _sample_capsules()[:2]
    for sid, locus, wire, steps in caps:
        coord.publish_slice(slice_id=sid, locus_id=locus, vlkc_wire_bytes=wire, delta_steps=steps)

    assert honest.poll_and_execute_once(tamper_output=False) is not None
    assert rogue.poll_and_execute_once(tamper_output=True) is not None

    summary = coord.collect_and_verify(max_items=10)
    assert summary["verified_slices"] == 1
    assert summary["refused_tampered"] == 1
    assert all(cmd[:2] in (["mutate", "upload"], ["readonly", "ls"], ["readonly", "download"]) for cmd in cli_log)


# ============================================================================
# 5. Single-Command Installable PEP 621 `pyproject.toml` Verification
# ============================================================================


def test_pyproject_toml_pep621_packaging_and_discovery() -> None:
    cfg = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    proj = cfg["project"]
    assert proj["name"] == "the-virtual-layer"
    assert proj["scripts"]["vl"] == "vl.__main__:main"
    opt = proj["optional-dependencies"]
    for extra in ("neural", "cuda", "dev"):
        assert extra in opt and len(opt[extra]) >= 1

    st = cfg["tool"]["setuptools"]
    assert st["package-dir"]["vl"] == "python/vl"
    assert st["package-dir"]["adapters"] == "adapters"
    pkgs = set(st["packages"])
    for required_pkg in (
        "vl",
        "vl.adapters",
        "adapters",
        "adapters.fab16m_mesh",
        "adapters.algosolve_bridge",
        "adapters.intelligence",
        "adapters.ecosystem_bridge",
        "adapters.gcpu_workspace",
        "adapters.fleet_io",
        "adapters.cuda",
    ):
        assert required_pkg in pkgs
    # Every declared package directory must exist on disk
    for pkg in pkgs:
        parts = pkg.split(".")
        base = WORKSPACE_ROOT / st["package-dir"][parts[0]]
        target_dir = base.joinpath(*parts[1:])
        assert target_dir.is_dir(), f"Declared package {pkg!r} directory missing: {target_dir}"

    # Existing pytest configuration preserved intact
    pytest_cfg = cfg["tool"]["pytest"]["ini_options"]
    assert pytest_cfg["testpaths"] == ["tests"]
    assert pytest_cfg["pythonpath"] == ["python", "."]


# ============================================================================
# 6. 25-Schema Zero-Import Standalone Auditors (`audit.py` + `audit.mjs`)
# ============================================================================


def test_auditors_zero_import_exact_25_schemas_and_stage18_parity(tmp_path: Path) -> None:
    # Static zero-external-import guards on both auditors
    py_src = AUDIT_PY.read_text(encoding="utf-8")
    tree = ast.parse(py_src)
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in stdlib
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None
            assert node.module.split(".")[0] in stdlib

    mjs_src = AUDIT_MJS.read_text(encoding="utf-8")
    mjs_imports = re.findall(r'^\s*import\s+.*?from\s+["\']([^"\']+)["\']', mjs_src, flags=re.MULTILINE)
    assert len(mjs_imports) > 0
    assert all(m.startswith("node:") for m in mjs_imports)
    assert re.search(r"\brequire\s*\(", mjs_src) is None

    # Exact 25-schema dispatch parity across Python & Node.js
    py_main_src = py_src[py_src.index("def main(") :]
    py_schemas = set(re.findall(r'schema == "(vl\.[^"]+)"', py_main_src))
    mjs_switch_src = mjs_src[mjs_src.index("export function auditAnyBundle(") : mjs_src.index("const isMain")]
    mjs_schemas = set(re.findall(r'case "(vl\.[^"]+)":', mjs_switch_src))
    assert len(EXPECTED_25_SCHEMAS) == 25
    assert py_schemas == EXPECTED_25_SCHEMAS
    assert mjs_schemas == EXPECTED_25_SCHEMAS

    # Selftest parity across ALL stage counters including stage18_checks
    py_st = subprocess.run(
        [sys.executable, str(AUDIT_PY), "--selftest"], capture_output=True, text=True, check=True, timeout=30
    )
    js_st = subprocess.run(
        ["node", str(AUDIT_MJS), "--selftest"], capture_output=True, text=True, check=True, timeout=30
    )
    py_res = json.loads(py_st.stdout)
    js_res = json.loads(js_st.stdout)
    assert py_res["status"] == "PASS" and js_res["status"] == "PASS"
    assert py_res["stage18_checks"] >= 26
    for k in (
        "stage56_checks",
        "stage7_checks",
        "stage9_checks",
        "stage11_checks",
        "stage12_checks",
        "stage13_checks",
        "stage14_checks",
        "stage15_checks",
        "stage16_checks",
        "stage17_checks",
        "stage18_checks",
    ):
        assert py_res[k] == js_res[k], f"Selftest count mismatch on {k}"

    # Positive parity (passing + partial)
    valid_pass = _make_valid_scorecard()
    out_pass = _assert_both_pass_identical(tmp_path, valid_pass, "scorecard_pass")
    assert out_pass["receipt_digest"] == valid_pass["receipt_digest"]

    valid_partial = _make_valid_scorecard(
        all_checks_passed=False,
        rust_native_loaded=False,
        wasm_zero_import_verified=False,
        fwht_rust_speedup_milli=0,
        wan_relay_verified_slices=0,
        wan_relay_refused_tampered=0,
        internet_vi_mrr_gain_ppm=-10_000,
    )
    _assert_both_pass_identical(tmp_path, valid_partial, "scorecard_partial")

    # Negative forgery & strict zero-float raw-JSON token controls
    raw_valid = json.dumps(valid_pass, sort_keys=True, allow_nan=False)
    for idx, bad in enumerate(
        (
            {**valid_pass, "receipt_digest": "0" * 64},
            {**valid_pass, "extra_field": 1},
            {k: v for k, v in valid_pass.items() if k != "scorecard_id"},
            _make_valid_scorecard(scorecard_id="   "),
            _make_valid_scorecard(platform=""),
            _make_valid_scorecard(rust_native_loaded=1),
            _make_valid_scorecard(wasm_zero_import_verified="true"),
            _make_valid_scorecard(all_checks_passed=0),
            _make_valid_scorecard(vlkc_jump_us=-1),
            _make_valid_scorecard(vlkc_jump_us=True),
            _make_valid_scorecard(vlkc_jump_us=1 << 53),
            _make_valid_scorecard(rust_native_loaded=False, fwht_rust_speedup_milli=1500),
            _make_valid_scorecard(internet_vi_mrr_gain_ppm=1_000_001),
            _make_valid_scorecard(internet_vi_mrr_gain_ppm=-1_000_001),
            _make_valid_scorecard(all_checks_passed=True, wan_relay_verified_slices=0),
            _make_valid_scorecard(all_checks_passed=True, wan_relay_refused_tampered=0),
            _make_valid_scorecard(all_checks_passed=True, internet_vi_mrr_gain_ppm=-1),
            # Raw-JSON zero-float / -0 / BOM / duplicate-key attacks
            raw_valid.replace('"vlkc_jump_us": 8', '"vlkc_jump_us": 8.0'),
            raw_valid.replace('"bqp64_collapse_ms": 6', '"bqp64_collapse_ms": 6e0'),
            raw_valid.replace('"wan_relay_refused_tampered": 1', '"wan_relay_refused_tampered": -0'),
            b"\xef\xbb\xbf" + raw_valid.encode("utf-8"),
            raw_valid[:-1] + ',"vlkc_jump_us": 8}',
        )
    ):
        _assert_both_fail_closed(tmp_path, bad, f"sc_{idx}")


# ============================================================================
# 7. Live `vl bench` CLI (29th Command) + Dual-Audited Empirical Scorecard
# ============================================================================


def test_live_vl_bench_cli_scorecard_dual_audited_and_29_commands(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{os.pathsep}{WORKSPACE_ROOT}"

    # Verify all 29 CLI commands including `bench`
    help_proc = subprocess.run(
        [sys.executable, "-m", "vl", "--help"],
        cwd=str(WORKSPACE_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    m = re.search(r"\{([^}]+)\}", help_proc.stdout)
    assert m is not None
    subcommands = [s.strip() for s in m.group(1).split(",") if s.strip()]
    assert len(subcommands) == 29
    assert "bench" in subcommands

    # Run live `vl bench --out <path>` and dual-audit emitted `vl.benchmark-scorecard.v1`
    out_file = tmp_path / "stage18_scorecard.json"
    proc = subprocess.run(
        [sys.executable, "-m", "vl", "bench", "--out", str(out_file)],
        cwd=str(WORKSPACE_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert proc.returncode == 0, f"vl bench failed: {proc.stderr or proc.stdout}"
    payload = json.loads(proc.stdout)
    assert payload["status"] == "PASS"

    receipt = json.loads(out_file.read_text(encoding="utf-8"))
    assert receipt == payload["receipt"]
    assert set(receipt.keys()) == BENCHMARK_SCORECARD_REQUIRED_KEYS
    assert len(receipt) == 15
    assert receipt["schema"] == BENCHMARK_SCORECARD_SCHEMA
    assert receipt["all_checks_passed"] is True
    assert receipt["rust_native_loaded"] is True
    assert receipt["wasm_zero_import_verified"] is True
    assert receipt["vlkc_jump_us"] >= 0
    assert receipt["fwht_rust_speedup_milli"] > 0
    assert receipt["php21_unsat_ms"] >= 0
    assert receipt["bqp64_collapse_ms"] >= 0
    assert receipt["bqp8_hankel_ms"] >= 0
    assert receipt["wan_relay_verified_slices"] == 2
    assert receipt["wan_relay_refused_tampered"] == 1
    assert receipt["internet_vi_mrr_gain_ppm"] >= 0
    if payload["details"]["internet_vi"]["tokenizer_kind"] == "sentencepiece_eg2":
        assert receipt["internet_vi_mrr_gain_ppm"] > 0

    ok, errs = verify_benchmark_scorecard(receipt)
    assert ok, errs

    # Dual-audit the real empirical scorecard with BOTH audit.py and audit.mjs
    py_a = subprocess.run(
        [sys.executable, str(AUDIT_PY), "--bundle", str(out_file)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    js_a = subprocess.run(
        ["node", str(AUDIT_MJS), "--bundle", str(out_file)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert json.loads(py_a.stdout) == json.loads(js_a.stdout)
    assert json.loads(py_a.stdout)["status"] == "PASS"

    # Markdown formatter sanity check
    md = format_scorecard_markdown(receipt, payload.get("details"))
    assert "vl.benchmark-scorecard.v1" in md
    assert receipt["receipt_digest"] in md

    # Builder fail-closed check
    with pytest.raises(AuthorityRefusedError):
        build_benchmark_scorecard(
            scorecard_id="bad-cross-field",
            platform_name="win32",
            rust_native_loaded=False,
            wasm_zero_import_verified=True,
            vlkc_jump_us=10,
            fwht_rust_speedup_milli=2000,
            php21_unsat_ms=50,
            bqp64_collapse_ms=5,
            bqp8_hankel_ms=50,
            wan_relay_verified_slices=2,
            wan_relay_refused_tampered=1,
            internet_vi_mrr_gain_ppm=1000,
            all_checks_passed=True,
        )
