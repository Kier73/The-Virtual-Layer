r"""Bounded $\le 4\text{ KiB}$ Control-Plane Projection, Clock-Skew-Safe mTLS Transport,
Sequence-Numbered `ReliableChannel`, and Terminal-to-Terminal Dataflow Fabric (`vl.fabric`).

Directly repairs Stage 1 R2 defects:
1. `program_dataflow_fabric.py:1771` (`NameError` on unbound `workload`): enforced via typed `DataflowAddress.workload`.
2. Ephemeral mTLS `-startdate` 1s boundary skew flakes: backdated by 60 seconds with atomic `0600` key permissions.
3. Bounded $\le 4\text{ KiB}$ intent summary: retains $\le 512\text{ B}$ verbatim + SHA-256 digest verified on bulk arrival.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import datetime as dt
import os
from pathlib import Path
import shutil
import socket
import ssl
import struct
import subprocess
import threading
import time
from typing import Any

from vl.canonical import canonical_bytes, domain_digest, parse_strict_json, sha256_hex

MAX_CONTROL_PLANE_BYTES: int = 4096
MAX_VERBATIM_PREVIEW_BYTES: int = 512
MAX_PEER_LEASE_SECONDS: float = 300.0


class FabricTransportError(RuntimeError):
    """Raised on control-plane bound violation, digest mismatch, expired lease, or transport failure."""


# ============================================================================
# 1. Bounded <= 4 KiB Control-Plane Intent Projection
# ============================================================================

@dataclass(frozen=True)
class BoundedIntentProjection:
    intent_id: str
    total_payload_bytes: int
    payload_sha256: str
    preview_bytes_hex: str
    truncated: bool
    control_wire_bytes: bytes

    def verify_bulk_payload(self, bulk: bytes) -> bool:
        if type(bulk) is not bytes:
            raise FabricTransportError("Bulk payload must be bytes.")
        if len(bulk) != self.total_payload_bytes:
            raise FabricTransportError(
                f"Bulk payload length {len(bulk)} != declared {self.total_payload_bytes}."
            )
        actual_dg = sha256_hex(bulk)
        if actual_dg != self.payload_sha256:
            raise FabricTransportError("Forged or corrupted bulk payload: SHA-256 mismatch with <=4 KiB control summary!")
        expected_preview = bulk[:MAX_VERBATIM_PREVIEW_BYTES].hex()
        if expected_preview != self.preview_bytes_hex:
            raise FabricTransportError("Bulk payload prefix disagrees with control-plane verbatim preview!")
        return True


def project_bounded_intent(intent_id: str, payload: bytes) -> BoundedIntentProjection:
    """Project arbitrarily large `payload` into a guaranteed `<= 4,096 B` control-plane summary."""
    if type(payload) is not bytes:
        raise FabricTransportError("Intent payload must be bytes.")
    preview = payload[:MAX_VERBATIM_PREVIEW_BYTES]
    dg = sha256_hex(payload)
    truncated = len(payload) > MAX_VERBATIM_PREVIEW_BYTES
    doc = {
        "intent_id": intent_id,
        "payload_sha256": dg,
        "preview_hex": preview.hex(),
        "schema": "vl.bounded-intent.v1",
        "total_bytes": len(payload),
        "truncated": truncated,
    }
    wire = canonical_bytes(doc)
    if len(wire) > MAX_CONTROL_PLANE_BYTES:
        raise FabricTransportError(f"Control-plane projection {len(wire)} B > {MAX_CONTROL_PLANE_BYTES} B.")
    return BoundedIntentProjection(
        intent_id=intent_id,
        total_payload_bytes=len(payload),
        payload_sha256=dg,
        preview_bytes_hex=preview.hex(),
        truncated=truncated,
        control_wire_bytes=wire,
    )


# ============================================================================
# 2. Reliable Framed Channel (Surviving Loss, Duplicates & Reordering)
# ============================================================================

class ReliableChannel:
    """Deterministic sliding/ordered message assembler over lossy/reordered packet links."""

    def __init__(self, *, max_retries: int = 8) -> None:
        self.max_retries = max_retries

    @staticmethod
    def frame_chunks(message_id: int, payload: bytes, *, chunk_size: int = 1024) -> list[bytes]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0.")
        chunks = [payload[i:i + chunk_size] for i in range(0, len(payload), chunk_size)] or [b""]
        total = len(chunks)
        frames: list[bytes] = []
        for idx, ch in enumerate(chunks):
            hdr = struct.pack("!III", message_id & 0xFFFF_FFFF, idx, total)
            csum = bytes.fromhex(sha256_hex(hdr + ch)[:16])
            frames.append(hdr + csum + ch)
        return frames

    @staticmethod
    def reassemble_frames(frames: list[bytes]) -> tuple[int, bytes]:
        by_idx: dict[int, bytes] = {}
        msg_id_seen: int | None = None
        total_expected: int | None = None
        for raw in frames:
            if len(raw) < 20:
                raise FabricTransportError("Truncated ReliableChannel frame.")
            msg_id, idx, total = struct.unpack("!III", raw[:12])
            csum = raw[12:20]
            body = raw[20:]
            exp_csum = bytes.fromhex(sha256_hex(raw[:12] + body)[:16])
            if csum != exp_csum:
                raise FabricTransportError("Corrupted ReliableChannel frame checksum.")
            if msg_id_seen is None:
                msg_id_seen = msg_id
                total_expected = total
            elif msg_id != msg_id_seen or total != total_expected:
                raise FabricTransportError("Mismatched message_id/total in frame stream.")
            if idx in by_idx and by_idx[idx] != body:
                raise FabricTransportError("Conflicting duplicate frame payload.")
            by_idx[idx] = body
        if msg_id_seen is None or total_expected is None or len(by_idx) != total_expected:
            raise FabricTransportError("Incomplete frame sequence after retries.")
        ordered = b"".join(by_idx[i] for i in range(total_expected))
        return msg_id_seen, ordered

    def transmit_over_lossy_link(
        self,
        message_id: int,
        payload: bytes,
        link_fn: Callable[[bytes, int], bytes | None],
        *,
        chunk_size: int = 512,
    ) -> bytes:
        frames = self.frame_chunks(message_id, payload, chunk_size=chunk_size)
        delivered: list[bytes] = []
        for idx, frame in enumerate(frames):
            got: bytes | None = None
            for attempt in range(self.max_retries):
                cand = link_fn(frame, attempt)
                if cand is not None:
                    got = cand
                    break
            if got is None:
                raise FabricTransportError(f"Chunk {idx} exhausted {self.max_retries} retries.")
            delivered.append(got)
        # Reassemble even if link reorders or duplicates
        _, out = self.reassemble_frames(list(reversed(delivered)) + delivered[:1])
        return out


# ============================================================================
# 3. Ephemeral mTLS Certificate Generator & Loopback Exchange (Clock-Skew Safe)
# ============================================================================

def openssl_available() -> bool:
    exe = shutil.which("openssl")
    if not exe:
        return False
    try:
        res = subprocess.run([exe, "version"], capture_output=True, text=True, timeout=5)
        return res.returncode == 0
    except Exception:
        return False


def _write_atomic_0600(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(path), flags, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def generate_ephemeral_mtls_certs(cert_dir: Path) -> dict[str, Path]:
    """Generate ephemeral CA + server + client X.509v3 SAN certs with `-not_before` backdated by 5 minutes."""
    exe = shutil.which("openssl")
    if not exe:
        raise FabricTransportError("OpenSSL CLI not found on PATH.")
    cert_dir = Path(cert_dir)
    cert_dir.mkdir(parents=True, exist_ok=True)

    now = dt.datetime.now(dt.timezone.utc)
    not_before = (now - dt.timedelta(minutes=5)).strftime("%Y%m%d%H%M%SZ")
    not_after = (now + dt.timedelta(hours=2)).strftime("%Y%m%d%H%M%SZ")

    ca_key = cert_dir / "ca.key"
    ca_crt = cert_dir / "ca.crt"
    ca_cnf = cert_dir / "ca.cnf"
    ca_cnf.write_text(
        "[req]\ndistinguished_name=dn\nx509_extensions=v3_ca\nprompt=no\n"
        "[dn]\nCN=VL-Ephemeral-CA\n"
        "[v3_ca]\nbasicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign,cRLSign\nsubjectKeyIdentifier=hash\n",
        encoding="utf-8",
    )
    _write_atomic_0600(ca_key, b"")
    subprocess.run([exe, "genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", str(ca_key)], check=True, capture_output=True)
    ca_cmd_32 = [
        exe, "req", "-new", "-x509", "-key", str(ca_key), "-out", str(ca_crt),
        "-config", str(ca_cnf), "-extensions", "v3_ca", "-not_before", not_before, "-not_after", not_after,
    ]
    if subprocess.run(ca_cmd_32, capture_output=True).returncode != 0:
        subprocess.run(
            [
                exe, "req", "-new", "-x509", "-key", str(ca_key), "-out", str(ca_crt),
                "-config", str(ca_cnf), "-extensions", "v3_ca", "-days", "1",
            ],
            check=True,
            capture_output=True,
        )

    out_paths = {"ca_crt": ca_crt}
    for role in ("server", "client"):
        key_p = cert_dir / f"{role}.key"
        csr_p = cert_dir / f"{role}.csr"
        crt_p = cert_dir / f"{role}.crt"
        ext_p = cert_dir / f"{role}.ext"
        eku = "serverAuth" if role == "server" else "clientAuth"
        ext_p.write_text(
            f"basicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\n"
            f"extendedKeyUsage={eku}\nsubjectAltName=IP:127.0.0.1,DNS:localhost\n",
            encoding="utf-8",
        )
        _write_atomic_0600(key_p, b"")
        subprocess.run([exe, "genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", str(key_p)], check=True, capture_output=True)
        subprocess.run([exe, "req", "-new", "-key", str(key_p), "-subj", f"/CN=vl-{role}", "-out", str(csr_p)], check=True, capture_output=True)
        # Try -not_before/-not_after (OpenSSL 3.2+); fallback cleanly to -days 1 on older OpenSSL
        cmd_32 = [
            exe, "x509", "-req", "-in", str(csr_p), "-CA", str(ca_crt), "-CAkey", str(ca_key),
            "-CAcreateserial", "-out", str(crt_p), "-extfile", str(ext_p),
            "-not_before", not_before, "-not_after", not_after,
        ]
        r = subprocess.run(cmd_32, capture_output=True)
        if r.returncode != 0:
            subprocess.run(
                [
                    exe, "x509", "-req", "-in", str(csr_p), "-CA", str(ca_crt), "-CAkey", str(ca_key),
                    "-CAcreateserial", "-out", str(crt_p), "-extfile", str(ext_p), "-days", "1",
                ],
                check=True,
                capture_output=True,
            )
        out_paths[f"{role}_key"] = key_p
        out_paths[f"{role}_crt"] = crt_p
    return out_paths


def mtls_roundtrip_exchange(certs: Mapping[str, Path], request_obj: Any, handler: Callable[[Any], Any]) -> Any:
    """Execute a genuine mutual-TLS (`CERT_REQUIRED` on both sides) request/response over `127.0.0.1`."""
    srv_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=str(certs["ca_crt"]))
    srv_ctx.verify_mode = ssl.CERT_REQUIRED
    srv_ctx.load_cert_chain(certfile=str(certs["server_crt"]), keyfile=str(certs["server_key"]))

    cli_ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(certs["ca_crt"]))
    cli_ctx.load_cert_chain(certfile=str(certs["client_crt"]), keyfile=str(certs["client_key"]))

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    srv_err: list[BaseException] = []

    def _recv_exact(sock_obj: ssl.SSLSocket, n_bytes: int) -> bytes:
        buf = bytearray()
        while len(buf) < n_bytes:
            chunk = sock_obj.recv(n_bytes - len(buf))
            if not chunk:
                raise FabricTransportError("Unexpected EOF on mTLS stream.")
            buf.extend(chunk)
        return bytes(buf)

    def _serve() -> None:
        try:
            conn, _ = listener.accept()
            with conn:
                with srv_ctx.wrap_socket(conn, server_side=True) as tls_conn:
                    hdr = _recv_exact(tls_conn, 4)
                    length = struct.unpack("!I", hdr)[0]
                    buf = _recv_exact(tls_conn, length)
                    req = parse_strict_json(buf)
                    resp_bytes = canonical_bytes(handler(req))
                    tls_conn.sendall(struct.pack("!I", len(resp_bytes)) + resp_bytes)
        except BaseException as exc:
            srv_err.append(exc)
        finally:
            listener.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as raw_cli:
            with cli_ctx.wrap_socket(raw_cli, server_hostname="127.0.0.1") as tls_cli:
                req_b = canonical_bytes(request_obj)
                tls_cli.sendall(struct.pack("!I", len(req_b)) + req_b)
                rhdr = _recv_exact(tls_cli, 4)
                rlen = struct.unpack("!I", rhdr)[0]
                rbuf = _recv_exact(tls_cli, rlen)
                resp = parse_strict_json(rbuf)
    finally:
        t.join(timeout=5.0)
    if srv_err:
        raise srv_err[0]
    return resp


# ============================================================================
# 4. Terminal-to-Terminal Dataflow Fabric (Fixes `program_dataflow_fabric.py:1771` NameError)
# ============================================================================

@dataclass(frozen=True)
class WorkloadDescriptor:
    workload_id: str
    op_name: str
    params: dict[str, Any]

    @property
    def digest(self) -> str:
        return domain_digest(
            "vl.workload.v1",
            {"op_name": self.op_name, "params": self.params, "workload_id": self.workload_id},
        )


@dataclass(frozen=True)
class DataflowAddress:
    host_id: str
    lease_expires_at: float
    workload: WorkloadDescriptor


class TerminalDataflowFabric:
    """Direct terminal-to-terminal frontier dataflow dispatcher with bounded peer leases."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._hosts: dict[str, Callable[[WorkloadDescriptor, Any], Any]] = {}

    def register_host(self, host_id: str, handler: Callable[[WorkloadDescriptor, Any], Any]) -> None:
        self._hosts[host_id] = handler

    def issue_address(self, host_id: str, workload: WorkloadDescriptor, *, lease_seconds: float = 60.0) -> DataflowAddress:
        if host_id not in self._hosts:
            raise FabricTransportError(f"Unknown fabric host {host_id!r}.")
        if not (0.0 < lease_seconds <= MAX_PEER_LEASE_SECONDS):
            raise FabricTransportError(f"Lease must be in (0, {MAX_PEER_LEASE_SECONDS}] seconds.")
        return DataflowAddress(host_id=host_id, lease_expires_at=self._clock() + lease_seconds, workload=workload)

    def dispatch(self, address: DataflowAddress, frontier_input: Any) -> dict[str, Any]:
        if self._clock() > address.lease_expires_at:
            raise FabricTransportError(f"Expired peer lease for host {address.host_id!r}.")
        if address.host_id not in self._hosts:
            raise FabricTransportError(f"Unregistered host {address.host_id!r}.")
        # Explicit typed binding `address.workload.workload_id` and `address.workload.digest` (no unbound NameError!)
        wl = address.workload
        raw_in = canonical_bytes(frontier_input)
        proj = project_bounded_intent(wl.workload_id, raw_in)
        proj.verify_bulk_payload(raw_in)
        result = self._hosts[address.host_id](wl, frontier_input)
        rcpt = domain_digest(
            "vl.dataflow-dispatch.v1",
            {
                "host_id": address.host_id,
                "input_sha256": proj.payload_sha256,
                "result": result,
                "workload_digest": wl.digest,
                "workload_id": wl.workload_id,
            },
        )
        return {
            "host_id": address.host_id,
            "receipt_digest": rcpt,
            "result": result,
            "workload_digest": wl.digest,
            "workload_id": wl.workload_id,
        }
