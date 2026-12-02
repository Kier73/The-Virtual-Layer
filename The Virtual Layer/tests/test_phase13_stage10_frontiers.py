r"""Phase 13 — Stage 10 Remaining Frontiers Verification Suite (`tests/test_phase13_stage10_frontiers.py`).

Covers:
- M10.1: Zero-TOCTOU post-DNS IP-pinning SSRF / DNS-rebinding defense, authenticated TLS & mTLS
         federation (`VLDaemonHTTPServer`/`VLDaemonClient`/`PeerDaemonSpaceMount`/`ActivePathComputeFabric`),
         and real 3-namespace routed WAN-like Linux TLS federation (`ns_edge -> ns_transit -> ns_core`).
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import threading
from typing import Any

import pytest

from adapters.intelligence.lifting_and_distill import _raw_http_fetch_no_redirect
from vl.authority import AuthorityRefusedError
from vl.capsule import ExternalSpaceAnchor, KeyStateCapsule, verify_cross_interpreter_parity
from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime
from vl.external_bus import (
    ActivePathComputeFabric,
    ExternalBusError,
    ExternalMemoryBus,
    HttpRangeSpaceMount,
    PeerDaemonSpaceMount,
    ProceduralExternalSpaceMount,
    SocketStreamSpaceMount,
    SubprocessStreamSpaceMount,
)
from vl.net_guard import pinned_http_request, resolve_and_pin_url
from vl.stream_vision import LiveStreamCapsuleLifter, NativeStreamingVisionObserver

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def _audit_both(bundle: dict[str, Any], tmp_path: Path, stem: str) -> tuple[dict[str, Any], dict[str, Any]]:
    p = tmp_path / f"{stem}.json"
    p.write_text(json.dumps(bundle, sort_keys=True, allow_nan=False), encoding="utf-8")
    r_py = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(p)],
        check=True,
        capture_output=True,
        text=True,
        timeout=25,
    )
    node_bin = shutil.which("node")
    assert node_bin is not None, "node must be installed for cross-language verification"
    r_js = subprocess.run(
        [node_bin, str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(p)],
        check=True,
        capture_output=True,
        text=True,
        timeout=25,
    )
    return json.loads(r_py.stdout), json.loads(r_js.stdout)


def _generate_test_tls_pki(cert_dir: Path) -> dict[str, Path]:
    """Generate an ephemeral RFC-5280-strict CA + server cert (SAN=127.0.0.1,localhost) + client cert (mTLS)."""
    paths = {
        "ca_crt": cert_dir / "ca.crt",
        "srv_crt": cert_dir / "srv.crt",
        "srv_key": cert_dir / "srv.key",
        "cli_crt": cert_dir / "cli.crt",
        "cli_key": cert_dir / "cli.key",
    }
    try:
        import ipaddress

        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    except ImportError:
        openssl_bin = shutil.which("openssl")
        if openssl_bin is None:
            for cand in (
                Path(r"C:\Program Files\Git\usr\bin\openssl.exe"),
                Path(r"C:\Program Files\Git\mingw64\bin\openssl.exe"),
            ):
                if cand.is_file():
                    openssl_bin = str(cand)
                    break
        assert openssl_bin is not None, "Need either cryptography or openssl CLI to generate test PKI"
        ca_key = cert_dir / "ca.key"
        ca_cnf = cert_dir / "ca.cnf"
        ca_cnf.write_text(
            "[req]\ndistinguished_name=dn\nx509_extensions=v3_ca\nprompt=no\n"
            "[dn]\nCN=VL-Stage10-Test-CA\n"
            "[v3_ca]\nbasicConstraints=critical,CA:TRUE\n"
            "keyUsage=critical,digitalSignature,keyCertSign,cRLSign\n"
            "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid:always,issuer\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                openssl_bin, "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-keyout", str(ca_key), "-out", str(paths["ca_crt"]), "-days", "2", "-config", str(ca_cnf),
            ],
            check=True, capture_output=True, text=True, timeout=15,
        )
        for prefix, subj, ext_txt in (
            (
                "srv",
                "/CN=127.0.0.1",
                "subjectAltName=IP:127.0.0.1,DNS:localhost\nextendedKeyUsage=serverAuth\n"
                "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\n"
                "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n",
            ),
            (
                "cli",
                "/CN=vl-federation-client",
                "extendedKeyUsage=clientAuth\nbasicConstraints=critical,CA:FALSE\n"
                "keyUsage=critical,digitalSignature\nsubjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n",
            ),
        ):
            csr_p = cert_dir / f"{prefix}.csr"
            ext_p = cert_dir / f"{prefix}.ext"
            ext_p.write_text(ext_txt, encoding="utf-8")
            subprocess.run(
                [
                    openssl_bin, "req", "-newkey", "rsa:2048", "-nodes",
                    "-keyout", str(paths[f"{prefix}_key"]), "-out", str(csr_p), "-subj", subj,
                ],
                check=True, capture_output=True, text=True, timeout=15,
            )
            subprocess.run(
                [
                    openssl_bin, "x509", "-req", "-in", str(csr_p),
                    "-CA", str(paths["ca_crt"]), "-CAkey", str(ca_key), "-CAcreateserial",
                    "-out", str(paths[f"{prefix}_crt"]), "-days", "2", "-extfile", str(ext_p),
                ],
                check=True, capture_output=True, text=True, timeout=15,
            )
        return paths

    now = datetime.datetime.now(datetime.UTC)

    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "VL-Stage10-Test-CA")])
    ca_ski = x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key())
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(ca_ski, critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    srv_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    srv_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(srv_name)
        .issuer_name(ca_name)
        .public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=True,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(srv_key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski), critical=False)
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                    x509.DNSName("localhost"),
                ]
            ),
            critical=False,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    cli_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    cli_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "vl-federation-client")])
    cli_cert = (
        x509.CertificateBuilder()
        .subject_name(cli_name)
        .issuer_name(ca_name)
        .public_key(cli_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(cli_key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski), critical=False)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    paths = {
        "ca_crt": cert_dir / "ca.crt",
        "srv_crt": cert_dir / "srv.crt",
        "srv_key": cert_dir / "srv.key",
        "cli_crt": cert_dir / "cli.crt",
        "cli_key": cert_dir / "cli.key",
    }
    paths["ca_crt"].write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    paths["srv_crt"].write_bytes(srv_cert.public_bytes(serialization.Encoding.PEM))
    paths["srv_key"].write_bytes(
        srv_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    paths["cli_crt"].write_bytes(cli_cert.public_bytes(serialization.Encoding.PEM))
    paths["cli_key"].write_bytes(
        cli_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    return paths


def test_m101_post_dns_ip_pinning_and_dns_rebinding_ssrf_defense() -> None:
    """Verify post-DNS IP-pinning closes DNS rebinding, dual-record smuggling, IPv4-mapped IPv6, and metadata IPs."""

    def _mk_resolver(ips: list[str]) -> tuple[Any, list[int]]:
        calls = [0]

        def _res(host: str, port: int, family: int = 0, socktype: int = 0) -> list[Any]:
            calls[0] += 1
            out = []
            for ip in ips:
                fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
                sa = (ip, port, 0, 0) if fam == socket.AF_INET6 else (ip, port)
                out.append((fam, socket.SOCK_STREAM, 6, "", sa))
            return out

        return _res, calls

    # 1. Every DNS-rebinding attack vector on an allowlisted hostname MUST fail closed!
    rebinding_vectors = [
        ["127.0.0.1"],
        ["::1"],
        ["169.254.169.254"],
        ["10.0.0.5"],
        ["192.168.1.1"],
        ["172.16.0.1"],
        ["0.0.0.0"],
        ["::ffff:127.0.0.1"],
        ["::ffff:169.254.169.254"],
        ["93.184.216.34", "127.0.0.1"],  # Dual-record split-horizon smuggling!
        ["93.184.216.34", "169.254.169.254"],
    ]
    for bad_ips in rebinding_vectors:
        res_fn, _ = _mk_resolver(bad_ips)
        with pytest.raises(AuthorityRefusedError):
            resolve_and_pin_url(
                "https://rebind.example.test/data.bin",
                allowed_hosts=("rebind.example.test", "127.0.0.1"),
                resolver=res_fn,
            )
        with pytest.raises(AuthorityRefusedError):
            HttpRangeSpaceMount(
                "rebind-http",
                "https://rebind.example.test/data.bin",
                allowed_hosts=("rebind.example.test",),
                total_bytes=1024,
                resolver=res_fn,
            )
        with pytest.raises(AuthorityRefusedError):
            _raw_http_fetch_no_redirect(
                "https://rebind.example.test/page",
                approved_hosts=frozenset({"rebind.example.test"}),
                resolver=res_fn,
            )

    # 2. Even if an attacker tries to allowlist metadata/unspecified/multicast literals directly -> REFUSED!
    for forbidden_lit in ("169.254.169.254", "0.0.0.0", "::", "224.0.0.1", "fe80::1"):
        host_fmt = f"[{forbidden_lit}]" if ":" in forbidden_lit else forbidden_lit
        with pytest.raises(AuthorityRefusedError):
            resolve_and_pin_url(f"http://{host_fmt}/latest", allowed_hosts=(forbidden_lit,))

    # 3. `localhost` resolving to a non-loopback address -> REFUSED!
    bad_lo, _ = _mk_resolver(["169.254.169.254"])
    with pytest.raises(AuthorityRefusedError):
        resolve_and_pin_url("http://localhost:8080/x", allowed_hosts=("localhost",), resolver=bad_lo)

    # 4. Valid public IP pins cleanly on ONE resolver call; flipping DNS on call 2 is never consulted during pin!
    flip_calls = [0]

    def _flip_resolver(host: str, port: int, family: int = 0, socktype: int = 0) -> list[Any]:
        flip_calls[0] += 1
        ip = "93.184.216.34" if flip_calls[0] == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    pin = resolve_and_pin_url(
        "https://api.example.test:8443/v1/x?a=1",
        allowed_hosts=("api.example.test",),
        resolver=_flip_resolver,
    )
    assert pin.pinned_ip == "93.184.216.34"
    assert pin.host_header == "api.example.test:8443"
    assert flip_calls[0] == 1

    # 5. CRLF header injection & unsupported methods refused
    with pytest.raises(AuthorityRefusedError):
        pinned_http_request(
            "http://127.0.0.1:9/x",
            headers={"X-Evil": "ok\r\nX-Injected: yes"},
            allowed_hosts=("127.0.0.1",),
        )
    with pytest.raises(AuthorityRefusedError):
        pinned_http_request("http://127.0.0.1:9/x", method="DELETE", allowed_hosts=("127.0.0.1",))


def test_m101_authenticated_tls_and_mtls_federation(tmp_path: Path) -> None:
    """Verify real HTTPS/TLS + mTLS + Bearer-token federated VLDaemon hops & cross-language path receipt audit."""
    pki = _generate_test_tls_pki(tmp_path)
    tok_a = "vl-m101-tok-alpha"
    tok_b = "vl-m101-tok-beta"
    shard = 1024 * 1024

    rt_a = VLDaemonRuntime(tmp_path / "tls_peer_a", max_external_local_bytes=32_768)
    rt_b = VLDaemonRuntime(tmp_path / "tls_peer_b", max_external_local_bytes=32_768)
    rt_rx = VLDaemonRuntime(
        tmp_path / "tls_rx",
        max_external_local_bytes=32_768,
        tls_ca_file=pki["ca_crt"],
        tls_client_certfile=pki["cli_crt"],
        tls_client_keyfile=pki["cli_key"],
    )
    rt_a.external_bus.mount(ProceduralExternalSpaceMount("tls-shard-a", total_bytes=shard, stride_header=True))
    rt_b.external_bus.mount(ProceduralExternalSpaceMount("tls-shard-b", total_bytes=shard, stride_header=True))

    # Peer A: HTTPS TLS + Bearer token; Peer B: mutual TLS (require_client_cert=True) + Bearer token!
    srv_a = VLDaemonHTTPServer(
        rt_a,
        host="127.0.0.1",
        port=0,
        auth_token=tok_a,
        ssl_certfile=pki["srv_crt"],
        ssl_keyfile=pki["srv_key"],
    )
    srv_b = VLDaemonHTTPServer(
        rt_b,
        host="127.0.0.1",
        port=0,
        auth_token=tok_b,
        ssl_certfile=pki["srv_crt"],
        ssl_keyfile=pki["srv_key"],
        ssl_cafile=pki["ca_crt"],
        require_client_cert=True,
    )
    url_a = srv_a.start_background()
    url_b = srv_b.start_background()
    assert url_a.startswith("https://127.0.0.1:")
    assert url_b.startswith("https://127.0.0.1:")

    try:
        # 1. Fail-closed: untrusted cert (default system CA does NOT trust ephemeral CA) -> refused!
        with pytest.raises(AuthorityRefusedError):
            VLDaemonClient(url_a, auth_token=tok_a).status()

        # 2. Fail-closed: missing or wrong Bearer token over verified TLS -> refused (HTTP 401)!
        with pytest.raises(AuthorityRefusedError):
            VLDaemonClient(url_a, ca_file=pki["ca_crt"]).status()
        with pytest.raises(AuthorityRefusedError):
            VLDaemonClient(url_a, auth_token="wrong-secret", ca_file=pki["ca_crt"]).status()

        # 3. Fail-closed: mTLS peer B rejects client without client certificate!
        with pytest.raises(AuthorityRefusedError):
            VLDaemonClient(url_b, auth_token=tok_b, ca_file=pki["ca_crt"]).status()

        # 4. Authenticated TLS & mTLS status succeeds
        st_a = VLDaemonClient(url_a, auth_token=tok_a, ca_file=pki["ca_crt"]).status()
        assert st_a["status"] == "OK"
        st_b = VLDaemonClient(
            url_b,
            auth_token=tok_b,
            ca_file=pki["ca_crt"],
            client_certfile=pki["cli_crt"],
            client_keyfile=pki["cli_key"],
        ).status()
        assert st_b["status"] == "OK"

        # 5. PeerDaemonSpaceMount over mTLS reads exact bounded window
        rt_rx.external_bus.mount(
            PeerDaemonSpaceMount(
                "mtls-peer-b",
                url_b,
                "tls-shard-b",
                auth_token=tok_b,
                ca_file=pki["ca_crt"],
                client_certfile=pki["cli_crt"],
                client_keyfile=pki["cli_key"],
            )
        )
        raw_win, _ = rt_rx.external_bus.read_window("mtls-peer-b", 512, 1024)
        assert raw_win == ProceduralExternalSpaceMount("ref", total_bytes=shard, stride_header=True).read_raw_window(512, 1024)

        # 6. Caller-supplied `ca_file` over HTTP `/v1/path/execute` is strictly refused!
        with pytest.raises(AuthorityRefusedError):
            rt_rx.execute_path_compute(
                {
                    "hops": [
                        {
                            "ca_file": str(pki["ca_crt"]),
                            "hop_id": "smuggle",
                            "peer_url": url_a,
                            "stage": {"op": "word_xor_checksum", "space_id": "tls-shard-a"},
                        }
                    ]
                }
            )

        # 7. Authenticated 2-hop TLS + mTLS ActivePathComputeFabric reduction across 2 MiB external space!
        pipe_res = rt_rx.execute_path_compute(
            {
                "hops": [
                    {
                        "auth_token": tok_a,
                        "hop_id": "tls-a-xor",
                        "peer_url": url_a,
                        "stage": {"chunk_bytes": 16384, "op": "word_xor_checksum", "space_id": "tls-shard-a"},
                    },
                    {
                        "auth_token": tok_b,
                        "hop_id": "mtls-b-xor",
                        "peer_url": url_b,
                        "stage": {"chunk_bytes": 16384, "op": "word_xor_checksum", "space_id": "tls-shard-b"},
                    },
                ],
                "pipeline_id": "m101-tls-mtls-2hop-xor",
            }
        )
        assert pipe_res["output"]["xor_u64"] == 0
        assert pipe_res["output"]["bytes_folded"] == 2 * shard
        assert pipe_res["verification"]["local_byte_ratio"] < 0.001
        assert rt_a.external_bus.peak_resident_bytes <= 32_768
        assert rt_b.external_bus.peak_resident_bytes <= 32_768
        a_py, a_js = _audit_both(pipe_res["receipt"], tmp_path, "m101_tls_2hop")
        assert a_py["receipt_digest"] == a_js["receipt_digest"]
    finally:
        srv_a.stop()
        srv_b.stop()


@pytest.mark.skipif(sys.platform != "linux", reason="3-namespace routed WAN-like TLS federation requires Linux netns")
def test_m101_linux_federated_3netns_routed_tls_path_compute(tmp_path: Path) -> None:
    """Verify real 3-namespace routed subnets (`ns_edge -> ns_transit -> ns_core`) with authenticated HTTPS/TLS daemons."""
    from adapters.linux_net import probe_linux_net_capabilities, run_federated_netns_tls_path_compute

    caps = probe_linux_net_capabilities()
    if not caps["unprivileged_netns"]:
        pytest.skip("unprivileged Linux network namespaces unavailable")

    res = run_federated_netns_tls_path_compute(shard_bytes=2 * 1024 * 1024, max_local_bytes=32_768, wan_delay_ms=2)
    assert res["untrusted_tls_refused"] is True
    assert res["unauth_refused"] is True
    assert res["wrong_tok_refused"] is True
    assert res["window_exact"] is True
    assert res["xor_oracle_exact"] is True
    assert res["local_peak_resident_bytes"] <= 32_768
    assert res["xor_local_byte_ratio"] < 0.001
    assert res["vision_local_byte_ratio"] < 0.001

    a_py_x, a_js_x = _audit_both(res["xor_receipt"], tmp_path, "m101_netns_xor")
    a_py_v, a_js_v = _audit_both(res["vision_receipt"], tmp_path, "m101_netns_vis")
    assert a_py_x["receipt_digest"] == a_js_x["receipt_digest"]
    assert a_py_v["receipt_digest"] == a_js_v["receipt_digest"]


def _build_m102_test_capsules_and_receipt() -> tuple[list[tuple[KeyStateCapsule, int]], dict[str, Any]]:
    # 1. LCG capsule with non-trivial coordinate frame (origin=100, stride=2) + COMPLETE external anchor
    cap_lcg = KeyStateCapsule.from_lcg(
        capsule_id="m102.lcg",
        a=1103515245,
        c=12345,
        modulus=1 << 31,
        x0=42,
        origin=100,
        stride=2,
        tick=140,
        external_anchors=(
            ExternalSpaceAnchor(
                space_id="ext.m102.anchor",
                offset=0,
                length=512,
                sha256="a" * 64,
                scope="COMPLETE",
            ),
        ),
    )
    # 2. Reversible cubic shear capsule (negative inverse step tested too!)
    cap_shear = KeyStateCapsule.from_cubic_shear(capsule_id="m102.shear", x0=0x12345678, k=0x00070000)
    # 3. RV32 Z/2^32Z affine loop capsule
    cap_z32 = KeyStateCapsule.from_affine_z32(
        capsule_id="m102.rv32_z32",
        values=[5, 7, 1],
        matrix=[[1, 1, 1], [0, 1, 3], [0, 0, 1]],
        rv32_meta={"cnt_reg": 12, "loop_pc": 0x104, "reg_ids": [10, 11], "trips_remaining": 500},
    )
    # 4. RV32 GF(2) xorshift32 capsule
    def _xs32(v: int) -> int:
        v &= 0xFFFF_FFFF
        v ^= (v << 13) & 0xFFFF_FFFF
        v ^= (v >> 17) & 0xFFFF_FFFF
        v ^= (v << 5) & 0xFFFF_FFFF
        return v & 0xFFFF_FFFF

    a_cols = [_xs32(1 << j) if j < 32 else 0 for j in range(64)]
    cap_gf2 = KeyStateCapsule.from_gf2_affine(
        capsule_id="m102.rv32_gf2",
        n_words=1,
        x_words=[0xDEADBEEF],
        b_words=[0],
        a_cols=a_cols,
        rv32_meta={"cnt_reg": 11, "loop_pc": 0x208, "reg_ids": [10], "trips_remaining": 500},
    )

    bus = ExternalMemoryBus(max_local_bytes=16_384)
    bus.mount(ProceduralExternalSpaceMount("m102-space", total_bytes=65_536))
    fab = ActivePathComputeFabric(bus)
    path_res = fab.execute_pipeline(
        [{"hop_id": "m102-xor", "stage": {"chunk_bytes": 8192, "op": "word_xor_checksum", "space_id": "m102-space"}}],
        pipeline_id="m102-browser-audit-path",
    )
    return [(cap_lcg, 1000), (cap_shear, 7777), (cap_z32, 250), (cap_gf2, 250)], path_res["receipt"]


def test_m102_browser_executable_zero_import_wasm_and_auditor(tmp_path: Path) -> None:
    """Verify zero-import `web/vl_browser_runtime.mjs` + `web/index.html` + `vl_wasm.wasm` parity in Node & real headless browser."""
    wasm_path = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
    runtime_js = WORKSPACE_ROOT / "web" / "vl_browser_runtime.mjs"
    index_html = WORKSPACE_ROOT / "web" / "index.html"
    assert wasm_path.is_file(), "vl_wasm.wasm must be built"
    assert runtime_js.is_file() and index_html.is_file()

    # Zero-import static guarantee: web/vl_browser_runtime.mjs has ZERO `import` statements!
    js_src = runtime_js.read_text(encoding="utf-8")
    assert "\nimport " not in f"\n{js_src}"
    assert "node:" not in js_src

    caps_with_steps, path_receipt = _build_m102_test_capsules_and_receipt()

    # Ground-truth Python + Rust + Node-WASM parity for all 4 capsules
    expected_steps: list[dict[str, Any]] = []
    for cap, delta in caps_with_steps:
        par = verify_cross_interpreter_parity(cap, delta)
        assert par["bit_identical"] is True
        nxt_py, nav_py = cap.navigate(delta, interpreter="python")
        expected_steps.append(
            {
                "capsule": cap.to_dict(),
                "delta": delta,
                "expected_digest": nxt_py.capsule_digest,
                "expected_wire_sha256": nav_py["wire_sha256"],
            }
        )

    # Optional 5th runtime (C11 bare-metal vl-rv32-runner) binary VLKC handoff when available on Linux
    c11_vlkc_cases: list[dict[str, Any]] = []
    runner_bin = WORKSPACE_ROOT / "adapters" / "rv32_boot" / "build" / "vl-rv32-runner"
    if sys.platform == "linux" and runner_bin.is_file():
        from vl.accel import BRIDGE

        for elf_name, trips in (("affine_loop.elf", 50000), ("xorshift_loop.elf", 50001)):
            elf_p = WORKSPACE_ROOT / "adapters" / "rv32_boot" / "build" / elf_name
            if not elf_p.is_file():
                continue
            out_vlkc = tmp_path / f"{elf_name}.vlkc"
            subprocess.run(
                [str(runner_bin), str(elf_p), "--emit-capsule", str(out_vlkc)],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            wire_in = out_vlkc.read_bytes()
            _, exp_wire_sha = BRIDGE.capsule_step_binary(wire_in, trips, force_python=False)
            c11_vlkc_cases.append(
                {
                    "delta": trips,
                    "expected_wire_sha256": exp_wire_sha,
                    "name": elf_name,
                    "wire_in_hex": wire_in.hex(),
                }
            )

    # 1. Verify `web/vl_browser_runtime.mjs` directly under Node ES modules (zero Node built-ins inside runtime!)
    node_bin = shutil.which("node")
    assert node_bin is not None
    payload_file = tmp_path / "m102_vectors.json"
    payload_file.write_text(
        json.dumps({"c11_vlkc_cases": c11_vlkc_cases, "cases": expected_steps, "path_receipt": path_receipt}, sort_keys=True),
        encoding="utf-8",
    )
    node_harness = (
        "import fs from 'node:fs';\n"
        "import { pathToFileURL } from 'node:url';\n"
        "const modUrl = pathToFileURL(process.argv[1]).href;\n"
        "const { instantiateVlWasm, BrowserAuditError } = await import(modUrl);\n"
        "const wasmBytes = new Uint8Array(fs.readFileSync(process.argv[2]));\n"
        "const rt = await instantiateVlWasm(wasmBytes);\n"
        "const sv = rt.runSelfVerify();\n"
        "const vec = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));\n"
        "const results = [];\n"
        "for (const c of vec.cases) {\n"
        "  const out = rt.navigateCapsule(c.capsule, c.delta);\n"
        "  if (out.capsule.capsule_digest !== c.expected_digest) throw new Error('capsule_digest mismatch ' + c.capsule.capsule_id);\n"
        "  if (out.navigation.wire_sha256 !== c.expected_wire_sha256) throw new Error('wire_sha256 mismatch ' + c.capsule.capsule_id);\n"
        "  results.push({ id: c.capsule.capsule_id, digest: out.capsule.capsule_digest });\n"
        "}\n"
        "const prAud = rt.auditBundle(vec.path_receipt);\n"
        "let badPathRefused = false;\n"
        "try {\n"
        "  const badPr = JSON.parse(JSON.stringify(vec.path_receipt));\n"
        "  badPr.hops[0].external_bytes_scanned += 1;\n"
        "  rt.auditBundle(badPr);\n"
        "} catch (e) { if (e instanceof BrowserAuditError) badPathRefused = true; }\n"
        "if (!badPathRefused) throw new Error('Failed to refuse tampered path receipt');\n"
        "let badRv32Refused = false;\n"
        "try { rt.navigateCapsule(vec.cases[2].capsule, 501); } catch (e) { if (e instanceof BrowserAuditError) badRv32Refused = true; }\n"
        "if (!badRv32Refused) throw new Error('Failed to refuse RV32 trips_remaining overflow');\n"
        "let dupKeyRefused = false;\n"
        "try { rt.auditJsonText('{\"schema\":\"vl.key-state-capsule.v1\",\"schema\":\"vl.key-state-capsule.v1\"}'); } catch (e) { if (e instanceof BrowserAuditError) dupKeyRefused = true; }\n"
        "if (!dupKeyRefused) throw new Error('Failed to refuse duplicate JSON keys');\n"
        "let unsafeIntRefused = false;\n"
        "try { rt.auditJsonText('{\"n\":9007199254740993}'); } catch (e) { if (e instanceof BrowserAuditError) unsafeIntRefused = true; }\n"
        "if (!unsafeIntRefused) throw new Error('Failed to refuse unsafe JSON integer');\n"
        "const c11Results = [];\n"
        "for (const c11 of (vec.c11_vlkc_cases || [])) {\n"
        "  const raw = new Uint8Array(Buffer.from(c11.wire_in_hex, 'hex'));\n"
        "  const stp = rt.stepVlkcBinary(raw, c11.delta);\n"
        "  if (stp.wireSha256 !== c11.expected_wire_sha256) throw new Error('C11->Browser-WASM VLKC mismatch ' + c11.name);\n"
        "  c11Results.push({ name: c11.name, wire_sha256: stp.wireSha256 });\n"
        "}\n"
        "console.log(JSON.stringify({ badPathRefused, badRv32Refused, c11Results, dupKeyRefused, imports: rt.importsCount, path_digest: prAud.receipt_digest, results, self_verify: sv, unsafeIntRefused, wasm_bytes: rt.wasmBytes }));\n"
    )
    proc_node = subprocess.run(
        [node_bin, "--input-type=module", "-e", node_harness, str(runtime_js), str(wasm_path), str(payload_file)],
        check=True,
        capture_output=True,
        text=True,
        timeout=25,
    )
    node_out = json.loads(proc_node.stdout)
    assert node_out["imports"] == 0
    assert node_out["self_verify"]["status"] == "PASS"
    assert node_out["self_verify"]["sha256_1m_a_exact"] is True
    assert node_out["path_digest"] == path_receipt["receipt_digest"]
    assert len(node_out["results"]) == 4

    # 2. Verify live VLDaemonHTTPServer static serving (`/web/*`), headers, and path-traversal refusal
    rt_srv = VLDaemonRuntime(tmp_path / "web_daemon")
    srv = VLDaemonHTTPServer(rt_srv, host="127.0.0.1", port=0)
    base_url = srv.start_background()
    try:
        r_html = pinned_http_request(f"{base_url}/web/index.html", allowed_hosts=("127.0.0.1",))
        assert r_html.status == 200 and "text/html" in r_html.headers["content-type"]
        assert r_html.headers.get("x-content-type-options") == "nosniff"
        assert "wasm-unsafe-eval" in r_html.headers.get("content-security-policy", "")

        r_js = pinned_http_request(f"{base_url}/web/vl_browser_runtime.mjs", allowed_hosts=("127.0.0.1",))
        assert r_js.status == 200 and "javascript" in r_js.headers["content-type"]

        r_wasm = pinned_http_request(f"{base_url}/web/vl_wasm.wasm", allowed_hosts=("127.0.0.1",))
        assert r_wasm.status == 200 and r_wasm.headers["content-type"] == "application/wasm"
        assert r_wasm.body == wasm_path.read_bytes()

        r_esc = pinned_http_request(f"{base_url}/web/../pyproject.toml", allowed_hosts=("127.0.0.1",))
        assert r_esc.status == 404

        # 3. Execute inside a REAL headless web browser (Playwright Chromium / Edge / Chrome) when available!
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            return

        with sync_playwright() as pw:
            browser = None
            for launch_kw in (
                {"channel": "msedge", "headless": True},
                {"channel": "chrome", "headless": True},
                {"headless": True},
            ):
                try:
                    browser = pw.chromium.launch(**launch_kw)
                    break
                except Exception:  # noqa: BLE001
                    browser = None
            if browser is None:
                pytest.skip("Playwright installed but no Chromium/Edge/Chrome browser binary available")
            try:
                page = browser.new_page()
                page.goto(f"{base_url}/web/index.html", wait_until="networkidle", timeout=20_000)
                page.wait_for_function("() => window.__VL_BROWSER_READY__ === true", timeout=15_000)

                sv_browser = page.evaluate("() => window.__VL_BROWSER_SELF_VERIFY__")
                assert sv_browser["status"] == "PASS"
                assert sv_browser["imports"] == 0
                assert sv_browser["sha256_1m_a_exact"] is True
                assert sv_browser["tamper_refused"] is True

                # Step ALL 4 capsules + audit path receipt + negative tamper control LIVE inside real browser WASM!
                browser_eval = page.evaluate(
                    """(payload) => {
                      const rt = window.__VL_BROWSER_RUNTIME__;
                      const stepped = payload.cases.map((c) => {
                        const res = rt.navigateCapsule(c.capsule, c.delta);
                        return {
                          id: c.capsule.capsule_id,
                          capsule_digest: res.capsule.capsule_digest,
                          wire_sha256: res.navigation.wire_sha256,
                          tick: res.capsule.observable_time.tick,
                        };
                      });
                      const pathAudit = rt.auditBundle(payload.path_receipt);
                      let tamperRefused = false;
                      try {
                        const bad = JSON.parse(JSON.stringify(payload.path_receipt));
                        bad.final_hop_digest = "f".repeat(64);
                        rt.auditBundle(bad);
                      } catch (_e) { tamperRefused = true; }
                      return { stepped, pathAudit, tamperRefused };
                    }""",
                    {"cases": expected_steps, "path_receipt": path_receipt},
                )
                assert browser_eval["tamperRefused"] is True
                assert browser_eval["pathAudit"]["status"] == "PASS"
                assert browser_eval["pathAudit"]["receipt_digest"] == path_receipt["receipt_digest"]
                for got, exp in zip(browser_eval["stepped"], expected_steps):
                    assert got["capsule_digest"] == exp["expected_digest"]
                    assert got["wire_sha256"] == exp["expected_wire_sha256"]

                # Exercise real DOM UI buttons (#btn-step and #btn-audit)
                page.click("#btn-step")
                step_txt = page.locator("#capsule-output").inner_text()
                step_json = json.loads(step_txt)
                assert step_json["navigation"]["interpreter_used"] == "browser-vl-wasm"
                assert step_json["capsule"]["observable_time"]["tick"] == 1000
                page.click("#btn-audit")
                aud_json = json.loads(page.locator("#capsule-output").inner_text())
                assert aud_json["status"] == "PASS"
            finally:
                browser.close()
    finally:
        srv.stop()


def test_m103_live_subprocess_and_socket_stream_mounting_with_realtime_capsule_lifting(tmp_path: Path) -> None:
    """Verify real OS subprocess `stdout` + live TCP socket mounting under strict bounded RAM
    and real-time lifting + honest regime-shift falsification into `vl.key-state-capsule.v1`."""
    # 1. Real OS subprocess streaming > 1 MiB of NDJSON telemetry across TWO distinct algebraic regimes
    #    plus an adversarial oversized (>2 KiB) non-JSON line testing bounded framer RAM safety!
    child_code = (
        "import sys\n"
        "w = sys.stdout.buffer.write\n"
        "x = 1337\n"
        "buf = []\n"
        "for i in range(15000):\n"
        "    buf.append(f'{{\"svc\":\"os-mon\",\"state\":{x},\"pad\":\"0123456789abcdef0123456789abcdef\"}}\\n'.encode())\n"
        "    x = (1664525 * x + 1013904223) & 0xFFFFFFFF\n"
        "    if len(buf) >= 256:\n"
        "        w(b''.join(buf)); buf.clear()\n"
        "if buf:\n"
        "    w(b''.join(buf)); buf.clear()\n"
        "# Adversarial oversized line (> 2048 B) must be discarded cleanly without breaching local RAM cap\n"
        "w(b'{\"junk\":\"' + b'Z' * 3000 + b'\"}\\n')\n"
        "# Abrupt regime shift to pure stride +7919 mod 2^32 (must falsify LCG ground and re-lift!)\n"
        "y = 900001\n"
        "for i in range(5000):\n"
        "    buf.append(f'{{\"svc\":\"os-mon\",\"state\":{y},\"pad\":\"0123456789abcdef0123456789abcdef\"}}\\n'.encode())\n"
        "    y = (y + 7919) & 0xFFFFFFFF\n"
        "    if len(buf) >= 256:\n"
        "        w(b''.join(buf)); buf.clear()\n"
        "if buf:\n"
        "    w(b''.join(buf))\n"
        "sys.stdout.buffer.flush()\n"
    )
    bus = ExternalMemoryBus(max_local_bytes=16_384)
    obs = NativeStreamingVisionObserver(
        stream_id="live.subproc.osmon",
        dimension=64,
        window_size=512,
        max_local_bytes=12_288,
    )
    with SubprocessStreamSpaceMount(
        "live.subproc.osmon",
        [sys.executable, "-u", "-c", child_code],
        ring_capacity_bytes=8_192,
    ) as proc_mount:
        lifter = LiveStreamCapsuleLifter(
            proc_mount,
            bus=bus,
            observer=obs,
            frame_mode="ndjson",
            state_fields=("state",),
            cert_window=4,
            max_record_bytes=1024,
            max_local_bytes=32_768,
        )
        rep = lifter.pump_until_eof(chunk_bytes=4096)

        # Strict bounded-RAM & live ring eviction verification (> 1 MiB streamed, <= 32 KiB local!)
        assert rep["eof"] is True
        assert rep["bytes_streamed"] > 1_000_000
        assert rep["peak_ring_bytes"] <= 8_192
        assert rep["peak_total_local_bytes"] <= 32_768
        assert rep["local_memory_ratio"] < 0.035

        # Evicted historical byte offset MUST fail closed; live tail window MUST read cleanly via ExternalMemoryBus!
        with pytest.raises(ExternalBusError):
            bus.read_window("live.subproc.osmon", 0, 64)
        tail_off = proc_mount.total_bytes - 128
        tail_raw, tail_rec = bus.read_window("live.subproc.osmon", tail_off, 128, bypass_cache=True)
        assert len(tail_raw) == 128 and tail_rec.offset == tail_off

        # Real-time lifting: Regime 1 lifted -> ~14,990 predictions verified -> Regime shift falsified -> Regime 2 re-lifted!
        assert rep["frames_parsed"] == 20_000
        assert rep["total_lifts"] == 2
        assert rep["law_falsifications"] == 1
        assert rep["lifted_predictions_verified"] > 19_900

        cap1 = KeyStateCapsule.from_dict(rep["lifted_capsules"][0])
        cap2 = KeyStateCapsule.from_dict(rep["lifted_capsules"][1])
        obs_cap = KeyStateCapsule.from_dict(rep["final_observer_capsule"])
        assert cap1.substrate == "lcg_mod" and cap1.law["a_dec"] == "1664525" and cap1.law["c_dec"] == "1013904223"
        assert cap2.substrate == "lcg_mod" and cap2.law["a_dec"] == "1" and cap2.law["c_dec"] == "7919"
        assert len(cap1.external_anchors) == 1 and len(cap2.external_anchors) == 1

        # Cross-interpreter parity (Python == Rust == zero-import WASM) + 14-schema audit.py / audit.mjs PASS!
        assert verify_cross_interpreter_parity(cap1, 10_000)["bit_identical"] is True
        assert verify_cross_interpreter_parity(cap2, 4_000)["bit_identical"] is True
        for stem, cdict in (("m103_lcg1", cap1.to_dict()), ("m103_lcg2", cap2.to_dict()), ("m103_obs", obs_cap.to_dict())):
            ap, aj = _audit_both(cdict, tmp_path, stem)
            assert ap["capsule_digest"] == aj["capsule_digest"]

    # 2. Live TCP socket streaming 512 KiB of 2-register coupled affine binary frames (`affine_z32` lift!)
    #    First verify DNS-rebinding SSRF refusal on SocketStreamSpaceMount.connect!
    def _rebind_res(host: str, port: int, family: int = 0, socktype: int = 0) -> list[Any]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))]

    with pytest.raises(AuthorityRefusedError):
        SocketStreamSpaceMount.connect(
            "bad.sock",
            "rebind.example.test",
            9999,
            allowed_hosts=("rebind.example.test",),
            resolver=_rebind_res,
        )

    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(1)
    port = srv_sock.getsockname()[1]

    n_bin_frames = 44_000  # 44,000 * 12 B = 528,000 B (> 512 KiB)
    srv_err: list[BaseException] = []

    def _stream_sender() -> None:
        try:
            conn, _ = srv_sock.accept()
            with conn:
                r0, r1 = 17, 29
                out = bytearray()
                for _ in range(n_bin_frames):
                    out.extend(b"VLFR")
                    out.extend(struct.pack("<II", r0, r1))
                    r0 = (r0 + r1 + 3) & 0xFFFF_FFFF
                    r1 = (r1 + 11) & 0xFFFF_FFFF
                    if len(out) >= 16_384:
                        conn.sendall(out)
                        out.clear()
                if out:
                    conn.sendall(out)
        except BaseException as exc:  # noqa: BLE001
            srv_err.append(exc)
        finally:
            srv_sock.close()

    th = threading.Thread(target=_stream_sender, daemon=True)
    th.start()
    bus_sock = ExternalMemoryBus(max_local_bytes=16_384)
    obs_sock = NativeStreamingVisionObserver(
        stream_id="live.tcp.affine",
        dimension=64,
        window_size=512,
        max_local_bytes=12_288,
    )
    with SocketStreamSpaceMount.connect(
        "live.tcp.affine",
        "127.0.0.1",
        port,
        allowed_hosts=("127.0.0.1",),
        ring_capacity_bytes=8_192,
        timeout_seconds=5.0,
    ) as sock_mount:
        sock_lifter = LiveStreamCapsuleLifter(
            sock_mount,
            bus=bus_sock,
            observer=obs_sock,
            frame_mode="u32_le",
            frame_dim=2,
            frame_magic=b"VLFR",
            cert_window=4,
            max_record_bytes=256,
            max_local_bytes=32_768,
        )
        srep = sock_lifter.pump_until_eof(chunk_bytes=4096)
    th.join(timeout=5.0)
    assert not srv_err

    assert srep["bytes_streamed"] == n_bin_frames * 12
    assert srep["frames_parsed"] == n_bin_frames
    assert srep["peak_ring_bytes"] <= 8_192
    assert srep["peak_total_local_bytes"] <= 32_768
    assert srep["total_lifts"] == 1
    assert srep["law_falsifications"] == 0
    assert srep["lifted_predictions_verified"] > n_bin_frames - 20

    aff_cap = KeyStateCapsule.from_dict(srep["active_law_capsule"])
    assert aff_cap.substrate == "affine_z32"
    assert aff_cap.law["matrix"] == [[1, 1, 3], [0, 1, 11], [0, 0, 1]]
    assert verify_cross_interpreter_parity(aff_cap, 25_000)["bit_identical"] is True
    ap_a, aj_a = _audit_both(aff_cap.to_dict(), tmp_path, "m103_tcp_affine")
    assert ap_a["capsule_digest"] == aj_a["capsule_digest"]


def _write_safetensors_file(path: Path, tensors: dict[str, Any]) -> None:
    import numpy as np

    hdr: dict[str, Any] = {}
    chunks: list[bytes] = []
    off = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        raw = arr.tobytes()
        hdr[name] = {"data_offsets": [off, off + len(raw)], "dtype": "F32", "shape": list(arr.shape)}
        chunks.append(raw)
        off += len(raw)
    hdr_b = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_b)) % 8
    hdr_b = hdr_b + (b" " * pad)
    path.write_bytes(struct.pack("<Q", len(hdr_b)) + hdr_b + b"".join(chunks))


def test_m104_dynamic_hc_lowrank_mhc_f64_oracle_and_full_48layer_external_bus_rtx_checkpoint_resume(
    tmp_path: Path,
) -> None:
    """Verify exact 4-stream dynamic `hc_lowrank` `mHC` Birkhoff mixing against an independent FP64 oracle,
    and execute a FULL 48-layer `qwen4_exp` hybrid (36 GDN + 12 GQA + 4-stream mHC + Top-K MoE + Shared Expert)
    unified onto `ExternalMemoryBus` + `ActivePathComputeFabric` + `VramResidentPool` + `CausalModelStateJournal`!"""
    import numpy as np

    from adapters.cuda import CUDA_BRIDGE, VramResidentPool
    from adapters.intelligence.inference import StreamingTransformerEngine
    from adapters.intelligence.weight_store import (
        ExternalBusSafetensorsWeightProvider,
        realize_dynamic_hc_lowrank_mhc,
    )
    from vl.external_bus import FileRangeSpaceMount
    from vl.perception import CausalModelStateJournal
    from vl.store import DiskPageSpace

    # 1. Independent FP64 oracle for `realize_dynamic_hc_lowrank_mhc` (4-stream Qwen3.8 `attn_hyper_connection`)
    rng = np.random.default_rng(1040)
    t_len, hc, d_dim, hc_r = 3, 4, 16, 8
    sd = hc * d_dim
    x_in = (rng.standard_normal((t_len, hc, d_dim)) * 0.5).astype(np.float32)
    hc_norm = (rng.standard_normal(sd) * 0.25).astype(np.float32)
    w_dn = (rng.standard_normal((hc_r, sd)) * 0.15).astype(np.float32)
    w_up = (rng.standard_normal((sd, hc_r)) * 0.15).astype(np.float32)
    w_inj = (rng.standard_normal((hc, sd)) * 0.15).astype(np.float32)
    w_br = (rng.standard_normal((d_dim, d_dim)) * 0.2).astype(np.float32)

    out_mhc, h_res, diag = realize_dynamic_hc_lowrank_mhc(
        x_in,
        hc_norm,
        w_dn,
        w_up,
        w_inj,
        lambda v: (v.astype(np.float64) @ w_br.astype(np.float64).T).astype(np.float32),
        sinkhorn_iters=20,
        eps=1e-6,
    )
    assert out_mhc.shape == (t_len, hc, d_dim)
    assert h_res.shape == (t_len, hc, hc)
    assert np.all(h_res > 0.0)
    assert diag["birkhoff_max_stochastic_err"] < 1e-5
    # Spectral norm of every doubly-stochastic Birkhoff matrix MUST be <= 1.0!
    for t in range(t_len):
        s_max = float(np.linalg.svd(h_res[t].astype(np.float64), compute_uv=False)[0])
        assert s_max <= 1.0 + 1e-5

    # Pure FP64 reference check
    x64 = x_in.astype(np.float64)
    wn64 = hc_norm.astype(np.float64).reshape(hc, d_dim)
    xh64 = (x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + 1e-6)) * (1.0 + wn64[None, :, :])
    z64 = xh64.reshape(t_len, sd)
    u64 = z64 @ w_dn.astype(np.float64).T
    u64 = u64 / (1.0 + np.exp(-u64))
    g64 = (u64 @ w_up.astype(np.float64).T).reshape(t_len, hc, d_dim)
    inj64 = (z64 @ w_inj.astype(np.float64).T) / float(hc)
    aff64 = np.einsum("tid,tjd->tij", xh64, g64) / np.sqrt(float(d_dim))
    ref_out = np.empty_like(x64)
    for t in range(t_len):
        p_t = 1.0 / (1.0 + np.exp(-np.clip(np.diag(aff64[t]), -20.0, 20.0))) + 1e-6
        q_t = 2.0 / (1.0 + np.exp(-np.clip(inj64[t], -20.0, 20.0)))
        mat = np.exp(np.clip(aff64[t] + 2.0 * np.eye(hc), -20.0, 20.0))
        for _ in range(20):
            mat = mat / (np.sum(mat, axis=1, keepdims=True) + 1e-6)
            mat = mat / (np.sum(mat, axis=0, keepdims=True) + 1e-6)
        b_in = np.einsum("s,sd->d", p_t, xh64[t])
        b_out = b_in @ w_br.astype(np.float64).T
        ref_out[t] = mat @ x64[t] + np.outer(q_t, b_out)
    assert float(np.max(np.abs(out_mhc.astype(np.float64) - ref_out))) < 1e-5

    # 2. Build a FULL 48-layer `qwen4_exp` 4-shard external Safetensors model matching Qwen3.8-Flash-Next-FP8!
    #    36 linear_attention (fused GDN) + 12 full_attention (GQA) = 48 layers, 4-stream dynamic hc_lowrank mHC,
    #    Top-2 of 4 MoE experts + shared expert + hyper_connection_mixer!
    n_layers = 48
    d = 16
    s_hc = 4
    r_hc = 8
    sd_m = s_hc * d
    n_heads, n_kv_heads, head_dim = 4, 2, 4
    nk_gdn, nv_gdn, dk_gdn, dv_gdn = 2, 4, 4, 4
    qkv_gdn = nk_gdn * dk_gdn * 2 + nv_gdn * dv_gdn
    v_gdn = nv_gdn * dv_gdn
    n_exp, top_k, inter = 4, 2, 12
    vocab = 32
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(n_layers)]
    cfg48 = {
        "model_type": "qwen4_exp",
        "text_config": {
            "full_attention_interval": 4,
            "hc_count": s_hc,
            "hc_lowrank": r_hc,
            "hc_sinkhorn_iters": 20,
            "head_dim": head_dim,
            "hidden_size": d,
            "layer_types": layer_types,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": dk_gdn,
            "linear_num_key_heads": nk_gdn,
            "linear_num_value_heads": nv_gdn,
            "linear_value_head_dim": dv_gdn,
            "model_type": "qwen4_exp_text",
            "moe_intermediate_size": inter,
            "num_attention_heads": n_heads,
            "num_experts": n_exp,
            "num_experts_per_tok": top_k,
            "num_hidden_layers": n_layers,
            "num_key_value_heads": n_kv_heads,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000.0},
            "shared_expert_intermediate_size": inter,
            "tie_word_embeddings": True,
            "vocab_size": vocab,
        },
    }

    rng48 = np.random.default_rng(4800)
    pfx_root = "model.language_model."
    shard_dir = tmp_path / "qwen48_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_files: dict[str, Path] = {}
    layers_per_shard = 12
    for sh_idx in range(4):
        sh_name = f"model-{sh_idx + 1:05d}-of-00004.safetensors"
        sh_tensors: dict[str, np.ndarray] = {}
        if sh_idx == 0:
            sh_tensors[f"{pfx_root}embed_tokens.weight"] = (rng48.standard_normal((vocab, d)) * 0.2).astype(np.float32)
        if sh_idx == 3:
            sh_tensors[f"{pfx_root}norm.weight"] = np.ones(d, dtype=np.float32)
            sh_tensors[f"{pfx_root}hyper_connection_mixer.hc_norm.weight"] = (rng48.standard_normal(sd_m) * 0.05).astype(np.float32)
            sh_tensors[f"{pfx_root}hyper_connection_mixer.input_mix_weight_down.weight"] = (rng48.standard_normal((r_hc, sd_m)) * 0.08).astype(np.float32)
            sh_tensors[f"{pfx_root}hyper_connection_mixer.input_mix_weight_up.weight"] = (rng48.standard_normal((sd_m, r_hc)) * 0.08).astype(np.float32)

        for l_idx in range(sh_idx * layers_per_shard, (sh_idx + 1) * layers_per_shard):
            lp = f"{pfx_root}layers.{l_idx}"
            # Exact Qwen3.8 4-stream dynamic hc_lowrank attn_hyper_connection & mlp_hyper_connection!
            for hc_sub in ("attn_hyper_connection", "mlp_hyper_connection"):
                sh_tensors[f"{lp}.{hc_sub}.hc_norm.weight"] = (rng48.standard_normal(sd_m) * 0.05).astype(np.float32)
                sh_tensors[f"{lp}.{hc_sub}.input_mix_weight_down.weight"] = (rng48.standard_normal((r_hc, sd_m)) * 0.08).astype(np.float32)
                sh_tensors[f"{lp}.{hc_sub}.input_mix_weight_up.weight"] = (rng48.standard_normal((sd_m, r_hc)) * 0.08).astype(np.float32)
                sh_tensors[f"{lp}.{hc_sub}.block_inject_weight.weight"] = (rng48.standard_normal((s_hc, sd_m)) * 0.05).astype(np.float32)

            if layer_types[l_idx] == "linear_attention":
                sh_tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = (rng48.standard_normal((qkv_gdn, d)) * 0.1).astype(np.float32)
                sh_tensors[f"{lp}.linear_attn.in_proj_a.weight"] = (rng48.standard_normal((nv_gdn, d)) * 0.1).astype(np.float32)
                sh_tensors[f"{lp}.linear_attn.in_proj_b.weight"] = (rng48.standard_normal((nv_gdn, d)) * 0.1).astype(np.float32)
                sh_tensors[f"{lp}.linear_attn.in_proj_z.weight"] = (rng48.standard_normal((v_gdn, d)) * 0.1).astype(np.float32)
                sh_tensors[f"{lp}.linear_attn.A_log"] = (rng48.standard_normal(nv_gdn) * 0.2 - 1.0).astype(np.float32)
                sh_tensors[f"{lp}.linear_attn.dt_bias"] = (rng48.standard_normal(nv_gdn) * 0.05).astype(np.float32)
                sh_tensors[f"{lp}.linear_attn.conv1d.weight"] = (rng48.standard_normal((qkv_gdn, 1, 4)) * 0.1).astype(np.float32)
                sh_tensors[f"{lp}.linear_attn.norm.weight"] = np.ones(dv_gdn, dtype=np.float32)
                sh_tensors[f"{lp}.linear_attn.out_proj.weight"] = (rng48.standard_normal((d, v_gdn)) * 0.08).astype(np.float32)
            else:
                sh_tensors[f"{lp}.self_attn.q_proj.weight"] = (rng48.standard_normal((n_heads * head_dim, d)) * 0.1).astype(np.float32)
                sh_tensors[f"{lp}.self_attn.k_proj.weight"] = (rng48.standard_normal((n_kv_heads * head_dim, d)) * 0.1).astype(np.float32)
                sh_tensors[f"{lp}.self_attn.v_proj.weight"] = (rng48.standard_normal((n_kv_heads * head_dim, d)) * 0.1).astype(np.float32)
                sh_tensors[f"{lp}.self_attn.o_proj.weight"] = (rng48.standard_normal((d, n_heads * head_dim)) * 0.08).astype(np.float32)
                sh_tensors[f"{lp}.self_attn.q_norm.weight"] = np.ones(head_dim, dtype=np.float32)
                sh_tensors[f"{lp}.self_attn.k_norm.weight"] = np.ones(head_dim, dtype=np.float32)

            sh_tensors[f"{lp}.mlp.gate.weight"] = (rng48.standard_normal((n_exp, d)) * 0.1).astype(np.float32)
            sh_tensors[f"{lp}.mlp.shared_expert.gate_proj.weight"] = (rng48.standard_normal((inter, d)) * 0.08).astype(np.float32)
            sh_tensors[f"{lp}.mlp.shared_expert.up_proj.weight"] = (rng48.standard_normal((inter, d)) * 0.08).astype(np.float32)
            sh_tensors[f"{lp}.mlp.shared_expert.down_proj.weight"] = (rng48.standard_normal((d, inter)) * 0.08).astype(np.float32)
            sh_tensors[f"{lp}.mlp.shared_expert_gate.weight"] = (rng48.standard_normal((1, d)) * 0.1).astype(np.float32)
            for e_idx in range(n_exp):
                sh_tensors[f"{lp}.mlp.experts.{e_idx}.gate_proj.weight"] = (rng48.standard_normal((inter, d)) * 0.08).astype(np.float32)
                sh_tensors[f"{lp}.mlp.experts.{e_idx}.up_proj.weight"] = (rng48.standard_normal((inter, d)) * 0.08).astype(np.float32)
                sh_tensors[f"{lp}.mlp.experts.{e_idx}.down_proj.weight"] = (rng48.standard_normal((d, inter)) * 0.08).astype(np.float32)

        sh_path = shard_dir / sh_name
        _write_safetensors_file(sh_path, sh_tensors)
        shard_files[sh_name] = sh_path

    # Mount all 4 model shards onto ONE strict bounded-RAM `ExternalMemoryBus` (16 KiB ceiling!)
    bus = ExternalMemoryBus(max_local_bytes=16_384)
    shard_spaces: dict[str, str] = {}
    for idx_s, (sh_name, sh_path) in enumerate(sorted(shard_files.items())):
        sid = f"model:qwen48:shard:{idx_s}"
        bus.mount(FileRangeSpaceMount(sid, sh_path))
        shard_spaces[sh_name] = sid

    provider = ExternalBusSafetensorsWeightProvider(
        model_id="vl-external/qwen3.8-48layer-mhc",
        config=cfg48,
        bus=bus,
        shard_spaces=shard_spaces,
    )
    assert provider.arch["axes"]["residual"] == "mhc_birkhoff"
    assert provider.total_model_bytes > 500_000

    # A. Uninterrupted 48-layer run on tokens [1, 5, 9, 13] via ExternalMemoryBus + VramResidentPool (RTX 4060!)
    use_gpu = CUDA_BRIDGE.available
    pool_full = VramResidentPool(max_vram_bytes=64 * 1024 * 1024)
    try:
        with StreamingTransformerEngine(
            provider,
            use_cuda=use_gpu,
            vram_pool=pool_full,
            weight_quant_mode="fp32",
        ) as eng_full:
            res_full = eng_full.run_sparse_moe_layers(
                "48L mHC full",
                n_layers=48,
                token_ids=[1, 5, 9, 13],
                verify_layer0_f64=True,
            )
            h_full = eng_full.last_hidden_state.copy()
    finally:
        pool_full.close()

    assert pool_full.stats()["vram_used_bytes"] == 0
    assert res_full["status"] == "PASS"
    assert res_full["n_layers_executed"] == 48
    assert res_full["use_mhc"] is True
    assert res_full["mhc_streams"] == 4
    assert res_full["mhc_mode"] == "dynamic_hc_lowrank_birkhoff"
    assert res_full["birkhoff_max_stochastic_err"] < 1e-5
    assert res_full["layer0_moe_f64_max_diff"] is not None and res_full["layer0_moe_f64_max_diff"] < 1e-5
    if use_gpu:
        assert res_full["cuda_resident_active"] is True
    assert bus.peak_resident_bytes <= 16_384
    assert provider.stats()["local_memory_ratio"] < 0.05

    # B. Destroy-and-recreate `CausalModelStateJournal` checkpoint/resume across ALL 48 layers (96 causal tensors!)
    journal = CausalModelStateJournal(DiskPageSpace(tmp_path / "qwen48_journal"))
    pool_p1 = VramResidentPool(max_vram_bytes=64 * 1024 * 1024)
    try:
        with StreamingTransformerEngine(
            provider,
            use_cuda=use_gpu,
            vram_pool=pool_p1,
            weight_quant_mode="fp32",
        ) as eng_p1:
            eng_p1.run_sparse_moe_layers("p1", n_layers=48, token_ids=[1, 5], verify_layer0_f64=False)
            ckpt = eng_p1.checkpoint_causal_state(journal, sequence_id="seq-48l-mhc")
            assert ckpt["tensor_count"] == 36 * 2 + 12 * 2  # 36 GDN (conv_hist, gdn_state) + 12 GQA (k, v) = 96!
            ckpt_digest = ckpt["snapshot_digest"]
    finally:
        pool_p1.close()
    assert pool_p1.stats()["vram_used_bytes"] == 0

    pool_p2 = VramResidentPool(max_vram_bytes=64 * 1024 * 1024)
    try:
        with StreamingTransformerEngine(
            provider,
            use_cuda=use_gpu,
            vram_pool=pool_p2,
            weight_quant_mode="fp32",
        ) as eng_p2:
            restored = eng_p2.restore_causal_state(journal, snapshot_digest=ckpt_digest, sequence_id="seq-48l-mhc")
            assert restored["status"] == "PASS" and restored["tensors_restored"] == 96
            res_p2 = eng_p2.run_sparse_moe_layers(
                "p2",
                n_layers=48,
                token_ids=[9, 13],
                continue_from_state=True,
                verify_layer0_f64=False,
            )
            h_resumed = eng_p2.last_hidden_state.copy()
    finally:
        pool_p2.close()
    assert pool_p2.stats()["vram_used_bytes"] == 0
    assert res_p2["causal_position"] == 4
    # Bit-identical continuation across ALL 48 hybrid GDN + GQA + 4-stream dynamic hc_lowrank mHC + MoE layers!
    max_resume_diff = float(np.max(np.abs(h_resumed - h_full[2:])))
    assert max_resume_diff == 0.0

    # C. ActivePathComputeFabric 4-hop Birkhoff composition (`mhc_birkhoff_mix`) over all 4 mounted model shards!
    fab = ActivePathComputeFabric(bus)
    hops = [
        {
            "hop_id": f"mhc-shard-{i}",
            "stage": {"chunk_bytes": 16_384, "op": "mhc_birkhoff_mix", "sinkhorn_iters": 20, "space_id": sid, "streams": 4},
        }
        for i, sid in enumerate(shard_spaces.values())
    ]
    path_res = fab.execute_pipeline(hops, pipeline_id="m104-48layer-mhc-birkhoff-path")
    assert path_res["output"]["streams"] == 4
    assert path_res["output"]["birkhoff_max_stochastic_err"] < 1e-5
    assert path_res["verification"]["local_byte_ratio"] < 0.01
    assert bus.peak_resident_bytes <= 16_384
    ap_m, aj_m = _audit_both(path_res["receipt"], tmp_path, "m104_birkhoff_path")
    assert ap_m["receipt_digest"] == aj_m["receipt_digest"]

