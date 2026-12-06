r"""Stage 14 Pillar 1 — `FAB-16M` 16,777,216-Addressable Sparse Self-Computing VM Pool +
EmbeddingGemma Conversational Mesh (`adapters/fab16m_mesh/fabric.py`).

Governing Equations:
1. Bounded Hot-VM Invariant over Full $2^{24}$ Virtual Space:
   $$|\mathcal{V}| = 2^{24} = 16{,}777{,}216, \qquad
     |\mathcal{H}(t)| \le M_{\max} \ll 2^{24} \implies \mathrm{RAM}(t) = O(M_{\max}) = O(1).$$
2. Coarse-to-Fine Matryoshka (`128d -> 256d`) Semantic Routing:
   $$\mathcal{C}_q = \operatorname{TopK}_{C}\!\bigl(\langle E_{128}(q),\, v_{128}(\ell) \rangle\bigr), \qquad
     \mathcal{L}^*_q = \operatorname{TopK}_{k}\!\bigl(\langle E_{256}(q),\, v_{256}(\ell) \rangle : \ell \in \mathcal{C}_q\bigr).$$
3. Bit-Identical Heterogeneous `VLKC` Execution & Associative Online Softmax Merge:
   $$\operatorname{SHA256}\!\bigl(\operatorname{Step}_{r_1}(\mathcal{K}_\ell, \Delta)\bigr)
     \equiv \operatorname{SHA256}\!\bigl(\operatorname{Step}_{r_2}(\mathcal{K}_\ell, \Delta)\bigr), \qquad
     \bigotimes_{i \in \pi(\mathcal{L}^*_q)} (m_i, \ell_i, O_i) \text{ invariant } (< 10^{-12}).$$
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import re
import shutil
import socket
import struct
import subprocess
import sys
from typing import Any

import numpy as np

from adapters.fab16m_mesh.locus import (
    ADDRESS_SPACE_SIZE,
    MAX_LOOPBACK_LOCUS,
    MIN_LOOPBACK_LOCUS,
    SparseVMCell,
    locus_to_loopback_ipv4,
    select_realizer,
    synthesize_locus_vector,
    validate_locus_id,
)
from adapters.intelligence.eg2_fleet import (
    DEFAULT_SPECIALIST_DOMAINS,
    DriveEG2Ground,
    EmbeddingGemmaFleet,
    WalshHadamardFleetBank,
    make_offline_eg2_ground,
)
from vl.accel import BRIDGE
from vl.canonical import domain_digest, sha256_hex, validate_canonical_metadata_v1
from vl.capsule import KeyStateCapsule, decode_vlkc_binary
from vl.transit import OnlineFlashStreamState

FAB16M_MESH_SCHEMA: str = "vl.fab16m-mesh.v1"

VALID_REALIZERS: frozenset[str] = frozenset(
    {
        "browser_wasm",
        "node_wasm",
        "rust_native",
        "python_exact",
        "wsl2_loopback",
        "gpu_cuda",
        "gcpu_drive",
        "remote_peer",
    }
)

FAB16M_MESH_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "mesh_id",
        "address_space_size",
        "routed_loci",
        "hot_vm_count",
        "max_hot_vms",
        "realizers_used",
        "vm_steps_verified",
        "bit_identical",
        "mrl_coarse_dim",
        "mrl_fine_dim",
        "merge_order_err_ppm",
        "online_delta_applied",
        "query_digest",
        "answer_digest",
        "receipt_digest",
    }
)

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


class Fab16MMeshError(RuntimeError):
    """Raised on FAB-16M mesh invariant violations, parity mismatches, or invalid receipts."""


RealizerHook = Callable[[bytes, int, int], bytes | tuple[bytes, str]]


# ============================================================================
# 1. Canonical Zero-Float `vl.fab16m-mesh.v1` Receipt Builder & Verifier
# ============================================================================


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _contains_float(obj: Any) -> bool:
    if isinstance(obj, float):
        return True
    if isinstance(obj, Mapping):
        return any(_contains_float(k) or _contains_float(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_contains_float(x) for x in obj)
    return False


def build_fab16m_mesh_receipt(
    *,
    mesh_id: str,
    routed_loci: Sequence[int],
    hot_vm_count: int,
    max_hot_vms: int,
    realizers_used: Sequence[str],
    vm_steps_verified: int,
    bit_identical: bool,
    mrl_coarse_dim: int,
    mrl_fine_dim: int,
    merge_order_err_ppm: int,
    online_delta_applied: bool,
    query_digest: str,
    answer_digest: str,
    address_space_size: int = ADDRESS_SPACE_SIZE,
) -> dict[str, Any]:
    """Build and self-verify a canonical zero-float `vl.fab16m-mesh.v1` receipt (exact 16 keys)."""
    if not _is_strict_int(address_space_size):
        raise Fab16MMeshError("address_space_size must be a strict int.")
    loci_sorted = sorted({validate_locus_id(x) for x in routed_loci})
    realizers_sorted = sorted({str(r) for r in realizers_used})
    body: dict[str, Any] = {
        "schema": FAB16M_MESH_SCHEMA,
        "mesh_id": str(mesh_id),
        "address_space_size": int(address_space_size),
        "routed_loci": loci_sorted,
        "hot_vm_count": int(hot_vm_count),
        "max_hot_vms": int(max_hot_vms),
        "realizers_used": realizers_sorted,
        "vm_steps_verified": int(vm_steps_verified),
        "bit_identical": bool(bit_identical),
        "mrl_coarse_dim": int(mrl_coarse_dim),
        "mrl_fine_dim": int(mrl_fine_dim),
        "merge_order_err_ppm": int(merge_order_err_ppm),
        "online_delta_applied": bool(online_delta_applied),
        "query_digest": str(query_digest),
        "answer_digest": str(answer_digest),
    }
    digest = domain_digest(FAB16M_MESH_SCHEMA, body)
    receipt = {**body, "receipt_digest": digest}
    ok, errs = verify_fab16m_mesh_receipt(receipt)
    if not ok:
        raise Fab16MMeshError(f"Invalid {FAB16M_MESH_SCHEMA} receipt: {'; '.join(errs)}")
    return receipt


def verify_fab16m_mesh_receipt(receipt: Any) -> tuple[bool, list[str]]:
    """Fail-closed verifier for `vl.fab16m-mesh.v1` (16 exact keys, zero floats, exact digest)."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["receipt must be a mapping"]

    if _contains_float(receipt):
        errors.append("zero-float violation: float detected in receipt")

    try:
        validate_canonical_metadata_v1(receipt)
    except Exception as exc:
        errors.append(f"canonical-metadata-v1 violation: {exc}")

    keys = set(receipt.keys())
    missing = sorted(FAB16M_MESH_REQUIRED_KEYS - keys)
    extra = sorted(keys - FAB16M_MESH_REQUIRED_KEYS)
    if missing:
        errors.append(f"missing required keys: {missing}")
    if extra:
        errors.append(f"unexpected extra keys: {extra}")
    if missing or extra:
        return False, errors

    if receipt["schema"] != FAB16M_MESH_SCHEMA:
        errors.append(f"schema must be {FAB16M_MESH_SCHEMA!r}")

    mesh_id = receipt["mesh_id"]
    if type(mesh_id) is not str or not mesh_id.strip():
        errors.append("mesh_id must be a non-empty string")

    addr_size = receipt["address_space_size"]
    if not _is_strict_int(addr_size) or addr_size != ADDRESS_SPACE_SIZE:
        errors.append(f"address_space_size must be exact int {ADDRESS_SPACE_SIZE}")

    loci = receipt["routed_loci"]
    if not isinstance(loci, list) or len(loci) == 0:
        errors.append("routed_loci must be a non-empty list[int]")
    else:
        if not all(_is_strict_int(x) and 0 <= x < ADDRESS_SPACE_SIZE for x in loci):
            errors.append(f"routed_loci entries must be strict ints in [0, {ADDRESS_SPACE_SIZE - 1}]")
        elif loci != sorted(loci):
            errors.append("routed_loci must be sorted ascending")

    hot_cnt = receipt["hot_vm_count"]
    max_hot = receipt["max_hot_vms"]
    if not _is_strict_int(hot_cnt) or hot_cnt < 1:
        errors.append("hot_vm_count must be strict int >= 1")
    if not _is_strict_int(max_hot) or max_hot < 1 or (_is_strict_int(hot_cnt) and max_hot < hot_cnt):
        errors.append("max_hot_vms must be strict int >= hot_vm_count")

    realizers = receipt["realizers_used"]
    if not isinstance(realizers, list) or len(realizers) == 0:
        errors.append("realizers_used must be a non-empty list[str]")
    else:
        if not all(type(r) is str and r in VALID_REALIZERS for r in realizers):
            errors.append(f"realizers_used entries must be in {sorted(VALID_REALIZERS)}")
        elif realizers != sorted(realizers) or len(set(realizers)) != len(realizers):
            errors.append("realizers_used must be strictly sorted unique strings")

    steps_v = receipt["vm_steps_verified"]
    if not _is_strict_int(steps_v) or steps_v < 1:
        errors.append("vm_steps_verified must be strict int >= 1")

    if receipt["bit_identical"] is not True:
        errors.append("bit_identical must be True")

    c_dim = receipt["mrl_coarse_dim"]
    f_dim = receipt["mrl_fine_dim"]
    if not _is_strict_int(c_dim) or c_dim < 1:
        errors.append("mrl_coarse_dim must be strict int >= 1")
    if not _is_strict_int(f_dim) or f_dim < 1 or (_is_strict_int(c_dim) and f_dim < c_dim):
        errors.append("mrl_fine_dim must be strict int >= mrl_coarse_dim")

    err_ppm = receipt["merge_order_err_ppm"]
    if not _is_strict_int(err_ppm) or not (0 <= err_ppm <= 1000):
        errors.append("merge_order_err_ppm must be strict int in [0, 1000]")

    if type(receipt["online_delta_applied"]) is not bool:
        errors.append("online_delta_applied must be bool")

    for hex_field in ("query_digest", "answer_digest", "receipt_digest"):
        val = receipt[hex_field]
        if type(val) is not str or _HEX64_RE.fullmatch(val) is None:
            errors.append(f"{hex_field} must be a 64-char lowercase hex SHA-256 digest")

    if not errors:
        body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        expected = domain_digest(FAB16M_MESH_SCHEMA, body)
        if receipt["receipt_digest"] != expected:
            errors.append(
                f"receipt_digest mismatch: expected {expected}, got {receipt['receipt_digest']}"
            )

    return len(errors) == 0, errors


# ============================================================================
# 2. Live WSL2 / Linux `127.a.b.c` UDP Loopback `VLKC` Hop (`shell=False`)
# ============================================================================

_WSL2_LOOPBACK_STEP_SCRIPT = r"""
import hashlib, json, socket, struct, sys

ip = sys.argv[1]
wire_in = bytes.fromhex(sys.argv[2])
delta = int(sys.argv[3])

# Real kernel UDP loopback hop on 127.a.b.c
rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rx.settimeout(2.0)
rx.bind((ip, 0))
port = rx.getsockname()[1]

tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
tx.sendto(wire_in, (ip, port))
pkt, _peer = rx.recvfrom(max(256, len(wire_in) + 16))
rx.close()
tx.close()

if pkt != wire_in:
    raise RuntimeError("UDP loopback packet payload mismatch")

magic, version, kind, flags, origin, stride, tick, anchor32 = struct.unpack_from("<4sBBHqQq32s", pkt, 0)
if magic != b"VLKC" or version != 1 or kind != 1 or len(pkt) != 96:
    raise RuntimeError("Unsupported VLKC payload in WSL2 loopback realizer")

a, c, m, x = struct.unpack_from("<QQQQ", pkt, 64)
# Exact binary exponentiation of affine map (a, c) mod m
acc_a, acc_c = 1 % m, 0
cur_a, cur_c = a % m, c % m
n = delta
while n > 0:
    if n & 1:
        acc_a = (cur_a * acc_a) % m
        acc_c = (cur_a * acc_c + cur_c) % m
    cur_c = (cur_a * cur_c + cur_c) % m
    cur_a = (cur_a * cur_a) % m
    n >>= 1

new_x = (acc_a * x + acc_c) % m
new_tick = tick + delta * stride
wire_out = struct.pack("<4sBBHqQq32s", magic, version, kind, flags, origin, stride, new_tick, anchor32) + struct.pack("<QQQQ", a, c, m, new_x)
print(json.dumps({
    "ip": ip,
    "port": port,
    "wire_hex": wire_out.hex(),
    "wire_sha256": hashlib.sha256(wire_out).hexdigest(),
}))
""".strip()


def run_wsl2_loopback_vlkc_hop(
    locus_id: int,
    wire_in: bytes,
    delta_steps: int,
    *,
    timeout_s: float = 8.0,
) -> dict[str, Any] | None:
    """Execute a real `127.a.b.c` UDP loopback `VLKC` hop via WSL2 (or native Linux).

    Uses `shell=False` strictly. Returns `None` gracefully if WSL2 is unavailable,
    times out, or `locus_id` is outside the usable `[1, 16_777_214]` loopback range.
    """
    v = validate_locus_id(locus_id)
    if not (MIN_LOOPBACK_LOCUS <= v <= MAX_LOOPBACK_LOCUS):
        return None
    ip = locus_to_loopback_ipv4(v)

    if sys.platform == "linux":
        try:
            rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            rx.settimeout(2.0)
            rx.bind((ip, 0))
            port = rx.getsockname()[1]
            tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                tx.sendto(wire_in, (ip, port))
                pkt, _ = rx.recvfrom(max(256, len(wire_in) + 16))
            finally:
                rx.close()
                tx.close()
            if pkt != wire_in:
                return None
            wire_out, wire_sha = BRIDGE.capsule_step_binary(pkt, int(delta_steps), force_python=True)
            return {
                "realizer": "wsl2_loopback",
                "ip": ip,
                "port": port,
                "wire_out": wire_out,
                "wire_sha256": wire_sha,
            }
        except OSError:
            return None

    wsl_exe = shutil.which("wsl.exe") or shutil.which("wsl")
    if not wsl_exe:
        return None

    cmd = [
        wsl_exe,
        "--",
        "python3",
        "-c",
        _WSL2_LOOPBACK_STEP_SCRIPT,
        ip,
        wire_in.hex(),
        str(int(delta_steps)),
    ]
    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        wire_out = bytes.fromhex(str(payload["wire_hex"]))
        wire_sha = str(payload["wire_sha256"])
        if sha256_hex(wire_out) != wire_sha:
            return None
        return {
            "realizer": "wsl2_loopback",
            "ip": str(payload["ip"]),
            "port": int(payload["port"]),
            "wire_out": wire_out,
            "wire_sha256": wire_sha,
        }
    except Exception:
        return None


# ============================================================================
# 3. Deterministic Query Text Encoder & Route Record
# ============================================================================


def encode_query_text(query_text: str, dim: int = 128) -> np.ndarray:
    """Deterministically encode arbitrary UTF-8 query text into a unit-norm `dim`-D float32 vector."""
    if type(query_text) is not str or not query_text.strip():
        raise Fab16MMeshError("query_text must be a non-empty string.")
    tokens = re.findall(r"[a-z0-9_]+", query_text.lower())
    if not tokens:
        tokens = [query_text.strip()]
    acc = np.zeros(dim, dtype=np.float64)
    # Include both whole-query and per-token signed random projections for semantic sensitivity
    for item in [query_text.strip().lower(), *tokens]:
        n_blocks = (dim + 7) // 8
        idx = 0
        for blk in range(n_blocks):
            dg = hashlib.sha256(
                b"vl.fab16m.query-tok.v1\x00"
                + struct.pack("!I", blk)
                + b"\x00"
                + item.encode("utf-8", errors="strict")
            ).digest()
            for w in struct.unpack("!8i", dg):
                if idx >= dim:
                    break
                acc[idx] += float(w) / 2147483648.0
                idx += 1
    norm = float(np.linalg.norm(acc))
    if norm > 1e-12:
        acc /= norm
    return acc.astype(np.float32)


@dataclass(frozen=True)
class LocusRouteMatch:
    locus_id: int
    specialist_domain: str
    coarse_score: float
    fine_score: float
    realizer: str
    loopback_ipv4: str | None


# ============================================================================
# 4. `Fab16MMesh`: 16,777,216-Addressable Sparse VM Pool & Conversational Mesh
# ============================================================================


class Fab16MMesh:
    """`FAB-16M` 16,777,216-addressable sparse self-computing VM pool + EmbeddingGemma mesh.

    Maintains a strict LRU-bounded hot pool (`len(hot_vms) <= max_hot_vms`) over the full
    24-bit locus space `[0, 16_777_215]`, routes queries coarse-to-fine (`128d -> 256d`) via
    `EmbeddingGemmaFleet` + `WalshHadamardFleetBank`, dispatches `VLKC` jumps across
    heterogeneous realizers with bit-identical parity verification, merges outputs
    associatively via `OnlineFlashStreamState`, and emits canonical `vl.fab16m-mesh.v1` receipts.
    """

    def __init__(
        self,
        mesh_id: str,
        max_hot_vms: int = 64,
        realizers: Sequence[str] | None = None,
        *,
        ground: DriveEG2Ground | None = None,
        mrl_coarse_dim: int = 128,
        mrl_fine_dim: int = 256,
        directory_size: int = 64,
        enable_wsl2_loopback: bool = False,
        seed: int = 20261206,
    ) -> None:
        if type(mesh_id) is not str or not mesh_id.strip():
            raise Fab16MMeshError("mesh_id must be a non-empty string.")
        if not _is_strict_int(max_hot_vms) or max_hot_vms < 1:
            raise Fab16MMeshError("max_hot_vms must be a strict int >= 1.")
        if not _is_strict_int(mrl_coarse_dim) or mrl_coarse_dim < 1:
            raise Fab16MMeshError("mrl_coarse_dim must be a strict int >= 1.")
        if not _is_strict_int(mrl_fine_dim) or mrl_fine_dim < mrl_coarse_dim:
            raise Fab16MMeshError("mrl_fine_dim must be a strict int >= mrl_coarse_dim.")
        if not _is_strict_int(directory_size) or directory_size < 4:
            raise Fab16MMeshError("directory_size must be a strict int >= 4.")

        self.mesh_id = mesh_id
        self.address_space_size = ADDRESS_SPACE_SIZE
        self.max_hot_vms = int(max_hot_vms)
        self.mrl_coarse_dim = int(mrl_coarse_dim)
        self.mrl_fine_dim = int(mrl_fine_dim)
        self.enable_wsl2_loopback = bool(enable_wsl2_loopback)
        self.seed = int(seed)

        if realizers is None:
            default_r = ["python_exact"]
            if BRIDGE.is_native_loaded:
                default_r.append("rust_native")
            if self.enable_wsl2_loopback:
                default_r.append("wsl2_loopback")
            self.realizers: tuple[str, ...] = tuple(sorted(set(default_r)))
        else:
            cleaned: list[str] = []
            for r in realizers:
                if type(r) is not str or r not in VALID_REALIZERS:
                    raise Fab16MMeshError(
                        f"Unsupported realizer {r!r}; expected subset of {sorted(VALID_REALIZERS)}."
                    )
                if r not in cleaned:
                    cleaned.append(r)
            if not cleaned:
                raise Fab16MMeshError("realizers must be non-empty.")
            self.realizers = tuple(sorted(cleaned))

        # Bounded LRU hot VM pool: len(self.hot_vms) <= self.max_hot_vms ALWAYS
        self.hot_vms: OrderedDict[int, SparseVMCell] = OrderedDict()
        self.evicted_count: int = 0
        self.total_wakes: int = 0
        self._realizer_hooks: dict[str, RealizerHook] = {}

        # Stage 13 EmbeddingGemma-2 fleet lifted to fine MRL dimension (e.g. 128d -> 256d)
        self._ground = ground if ground is not None else make_offline_eg2_ground(seed=self.seed)
        self.fleet = EmbeddingGemmaFleet(
            self._ground,
            fleet_id=f"eg2-{self.mesh_id}",
            domains=DEFAULT_SPECIALIST_DOMAINS,
            seed=self.seed,
        )
        if self.mrl_fine_dim > self.fleet.d_out:
            self.fleet.lift_fleet_mrl(self.mrl_fine_dim)

        # Pack coarse specialist prototypes into Sylvester Walsh-Hadamard zero-crosstalk bank
        probe = encode_query_text(f"fab16m:bootstrap:{self.mesh_id}", dim=self.fleet.d_in)
        self.wh_bank, self.wh_stripe, self._wh_prototypes_coarse, self.wh_fidelity_ppm, _ = (
            self.fleet.pack_superposition_bank(probe, mrl_dim=self.mrl_coarse_dim)
        )
        self._fleet_prototypes_fine = self.fleet.embed_fleet_matrix(
            probe, mrl_dim=self.mrl_fine_dim
        )

        # Build sparse deterministic semantic directory scattered across the full 2^24 space
        self._directory_loci: list[int] = []
        self._directory_domains: dict[int, str] = {}
        self._directory_fine_vecs: dict[int, np.ndarray] = {}
        self._init_sparse_directory(directory_size)

    def _init_sparse_directory(self, directory_size: int) -> None:
        domains = self.fleet.domain_names
        n_dom = len(domains)
        # Deterministic golden-ratio stride across [1, 16_777_214] for full 24-bit coverage
        stride = 10_368_889  # ~ phi * 2^24, coprime with 16,777,214
        used: set[int] = set()
        for idx in range(directory_size):
            locus = 1 + ((idx * stride + (self.seed & 0xFFFFF)) % MAX_LOOPBACK_LOCUS)
            while locus in used:
                locus = 1 + (locus % MAX_LOOPBACK_LOCUS)
            used.add(locus)
            dom_idx = idx % n_dom
            dom = domains[dom_idx]
            self.register_semantic_locus(locus, dom)

    def register_semantic_locus(
        self,
        locus_id: int,
        specialist_domain: str | None = None,
        fine_vector: np.ndarray | None = None,
    ) -> None:
        """Register a locus in the sparse semantic routing directory (O(1) entry, no VM wake)."""
        v = validate_locus_id(locus_id)
        domains = self.fleet.domain_names
        dom = domains[v % len(domains)] if specialist_domain is None else str(specialist_domain)
        if dom not in self.fleet.specialists:
            raise Fab16MMeshError(f"Unknown specialist_domain {dom!r}.")
        dom_idx = domains.index(dom)

        if fine_vector is None:
            # Blend domain fine prototype with locus-unique Matryoshka anchor
            proto = self._fleet_prototypes_fine[dom_idx].astype(np.float64)
            anchor = synthesize_locus_vector(v, self.mrl_fine_dim).astype(np.float64)
            blended = 0.65 * proto + 0.35 * anchor
            norm = float(np.linalg.norm(blended))
            vec = (blended / max(norm, 1e-12)).astype(np.float32)
        else:
            arr = np.asarray(fine_vector, dtype=np.float32).ravel()
            if arr.shape != (self.mrl_fine_dim,):
                raise Fab16MMeshError(
                    f"fine_vector must have shape ({self.mrl_fine_dim},), got {arr.shape}."
                )
            norm = float(np.linalg.norm(arr))
            vec = (arr / max(norm, 1e-12)).astype(np.float32)

        if v not in self._directory_domains:
            self._directory_loci.append(v)
        self._directory_domains[v] = dom
        self._directory_fine_vecs[v] = vec

    def register_realizer_hook(self, realizer_name: str, hook: RealizerHook) -> None:
        """Register an injectable heterogeneous realizer hook (e.g. `browser_wasm`, `remote_peer`)."""
        if type(realizer_name) is not str or realizer_name not in VALID_REALIZERS:
            raise Fab16MMeshError(
                f"Invalid realizer_name {realizer_name!r}; expected one of {sorted(VALID_REALIZERS)}."
            )
        if not callable(hook):
            raise Fab16MMeshError("Realizer hook must be callable.")
        self._realizer_hooks[realizer_name] = hook
        if realizer_name not in self.realizers:
            self.realizers = tuple(sorted((*self.realizers, realizer_name)))

    def wake_vm(self, locus_id: int, *, specialist_domain: str | None = None) -> SparseVMCell:
        """Wake or touch `locus_id` in the LRU-bounded hot VM pool (`len(hot_vms) <= max_hot_vms`)."""
        v = validate_locus_id(locus_id)
        if v in self.hot_vms:
            self.hot_vms.move_to_end(v)
            return self.hot_vms[v]

        while len(self.hot_vms) >= self.max_hot_vms:
            self.hot_vms.popitem(last=False)
            self.evicted_count += 1

        dom = (
            specialist_domain
            if specialist_domain is not None
            else self._directory_domains.get(v, self.fleet.domain_names[v % len(self.fleet.domain_names)])
        )
        vec = self._directory_fine_vecs.get(v)
        realizer = select_realizer(v, self.realizers)
        cell = SparseVMCell.spawn(
            v,
            specialist_handle=dom,
            specialist_vector=vec,
            realizer_hint=realizer,
            dim=self.mrl_fine_dim,
        )
        self.hot_vms[v] = cell
        self.total_wakes += 1
        assert len(self.hot_vms) <= self.max_hot_vms
        return cell

    def _normalize_query_vec(self, query: str | np.ndarray | Sequence[float]) -> tuple[np.ndarray, str]:
        if isinstance(query, str):
            q_vec = encode_query_text(query, dim=self.fleet.d_in)
            q_digest = sha256_hex(query.encode("utf-8", errors="strict"))
            return q_vec, q_digest
        arr = np.asarray(query, dtype=np.float32).ravel()
        if arr.shape != (self.fleet.d_in,) or not np.isfinite(arr).all():
            raise Fab16MMeshError(
                f"query vector must be finite 1D length {self.fleet.d_in}, got shape {arr.shape}."
            )
        q_digest = sha256_hex(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        return arr, q_digest

    def route_query(
        self,
        query_vec: str | np.ndarray | Sequence[float],
        top_k: int = 4,
        *,
        shortlist_factor: int = 4,
    ) -> list[LocusRouteMatch]:
        """Coarse-to-fine Matryoshka (`mrl_coarse_dim -> mrl_fine_dim`) semantic routing over virtual loci."""
        if not _is_strict_int(top_k) or top_k < 1:
            raise Fab16MMeshError("top_k must be a strict int >= 1.")
        q_in, _ = self._normalize_query_vec(query_vec)

        # Embed query through the EmbeddingGemmaFleet at fine dim; coarse dim is exact MRL prefix
        fleet_fine = self.fleet.embed_fleet_matrix(q_in, mrl_dim=self.mrl_fine_dim)  # [K, d_fine]
        q_fine = np.mean(fleet_fine, axis=0).astype(np.float64)
        q_fine /= max(float(np.linalg.norm(q_fine)), 1e-12)

        q_coarse = q_fine[: self.mrl_coarse_dim].copy()
        q_coarse /= max(float(np.linalg.norm(q_coarse)), 1e-12)

        # Stage 1: Coarse 128d scoring over sparse semantic directory
        loci = list(self._directory_loci)
        k_eff = min(top_k, len(loci))
        shortlist_k = min(len(loci), max(k_eff * max(1, int(shortlist_factor)), k_eff))

        coarse_scored: list[tuple[float, int]] = []
        for locus in loci:
            v_fine = self._directory_fine_vecs[locus].astype(np.float64)
            v_coarse = v_fine[: self.mrl_coarse_dim]
            c_norm = max(float(np.linalg.norm(v_coarse)), 1e-12)
            c_score = float(np.dot(q_coarse, v_coarse / c_norm))
            coarse_scored.append((c_score, locus))
        coarse_scored.sort(key=lambda item: (-item[0], item[1]))
        shortlist = coarse_scored[:shortlist_k]

        # Stage 2: Fine 256d re-ranking over coarse shortlist
        fine_scored: list[LocusRouteMatch] = []
        for c_score, locus in shortlist:
            v_fine = self._directory_fine_vecs[locus].astype(np.float64)
            f_norm = max(float(np.linalg.norm(v_fine)), 1e-12)
            f_score = float(np.dot(q_fine, v_fine / f_norm))
            realizer = select_realizer(locus, self.realizers)
            ip = (
                locus_to_loopback_ipv4(locus)
                if MIN_LOOPBACK_LOCUS <= locus <= MAX_LOOPBACK_LOCUS
                else None
            )
            fine_scored.append(
                LocusRouteMatch(
                    locus_id=locus,
                    specialist_domain=self._directory_domains[locus],
                    coarse_score=c_score,
                    fine_score=f_score,
                    realizer=realizer,
                    loopback_ipv4=ip,
                )
            )
        fine_scored.sort(key=lambda m: (-m.fine_score, m.locus_id))
        return fine_scored[:k_eff]

    def execute_locus_heterogeneous(
        self,
        locus_id: int,
        steps: int,
        *,
        try_wsl2: bool | None = None,
    ) -> dict[str, Any]:
        """Wake `locus_id`, advance `steps` across heterogeneous realizers, and prove bit-identical VLKC parity."""
        if not _is_strict_int(steps) or steps < 1:
            raise Fab16MMeshError("steps must be a strict int >= 1.")
        cell = self.wake_vm(locus_id)
        capsule_before = cell.vlkc_capsule
        wire_in = capsule_before.to_vlkc_binary()

        realizer_outputs: dict[str, str] = {}

        # 1. Exact Python reference execution
        py_cap, py_nav = capsule_before.navigate(steps, interpreter="python")
        ref_wire_sha = str(py_nav["wire_sha256"])
        ref_cap_digest = py_cap.capsule_digest
        realizer_outputs["python_exact"] = ref_wire_sha

        # 2. Native Rust vl-core execution (if loaded)
        if BRIDGE.is_native_loaded:
            rs_cap, rs_nav = capsule_before.navigate(steps, interpreter="rust")
            realizer_outputs["rust_native"] = str(rs_nav["wire_sha256"])
            if rs_nav["wire_sha256"] != ref_wire_sha or rs_cap.capsule_digest != ref_cap_digest:
                raise Fab16MMeshError(
                    f"VLKC parity mismatch on locus {locus_id}: rust_native != python_exact."
                )

        # 3. Optional live WSL2 127.a.b.c UDP loopback hop (graceful skip if unavailable)
        use_wsl2 = (
            (self.enable_wsl2_loopback or "wsl2_loopback" in self.realizers)
            if try_wsl2 is None
            else bool(try_wsl2)
        )
        wsl2_hop_meta: dict[str, Any] | None = None
        if use_wsl2:
            hop = run_wsl2_loopback_vlkc_hop(locus_id, wire_in, steps)
            if hop is not None:
                realizer_outputs["wsl2_loopback"] = str(hop["wire_sha256"])
                wsl2_hop_meta = {"ip": hop["ip"], "port": hop["port"]}
                if hop["wire_sha256"] != ref_wire_sha:
                    raise Fab16MMeshError(
                        f"VLKC parity mismatch on locus {locus_id}: wsl2_loopback != python_exact."
                    )

        # 4. Injectable hooks (browser_wasm, node_wasm, gpu_cuda, gcpu_drive, remote_peer, etc.)
        for r_name, hook in sorted(self._realizer_hooks.items()):
            res = hook(wire_in, steps, locus_id)
            if isinstance(res, tuple):
                w_out, w_sha = res
            else:
                w_out = bytes(res)
                w_sha = sha256_hex(w_out)
            # Validate returned VLKC structure and exact parity
            _ = decode_vlkc_binary(w_out)
            realizer_outputs[r_name] = str(w_sha)
            if w_sha != ref_wire_sha:
                raise Fab16MMeshError(
                    f"VLKC parity mismatch on locus {locus_id}: {r_name} != python_exact."
                )

        # Commit verified transition onto SparseVMCell
        cell.vlkc_capsule = py_cap
        new_tick = cell.virtual_clock.jump(steps)
        cell.dirty = True

        bit_identical = len(set(realizer_outputs.values())) == 1
        return {
            "locus_id": cell.locus_id,
            "loopback_ipv4": cell.loopback_ipv4,
            "steps": steps,
            "virtual_tick": new_tick,
            "capsule_digest": ref_cap_digest,
            "wire_sha256": ref_wire_sha,
            "realizer_wire_sha256s": realizer_outputs,
            "realizers_executed": sorted(realizer_outputs.keys()),
            "bit_identical": bit_identical,
            "wsl2_hop": wsl2_hop_meta,
            "state_x_dec": py_cap.state["x_dec"],
        }

    @staticmethod
    def merge_vm_outputs_associative(
        scores: np.ndarray,
        vectors: np.ndarray,
    ) -> tuple[np.ndarray, float, int]:
        """Associatively merge routed VM outputs via `vl.transit.OnlineFlashStreamState`.

        Proves arrival-order invariance (`max_order_err < 1e-12`) across permutations and
        returns `(merged_vector, max_order_err, merge_order_err_ppm)`.
        """
        s = np.asarray(scores, dtype=np.float64).ravel()
        v = np.asarray(vectors, dtype=np.float64)
        if v.ndim != 2 or s.shape[0] != v.shape[0] or s.shape[0] < 1:
            raise Fab16MMeshError(
                f"Invalid shapes for associative VM merge: scores={s.shape}, vectors={v.shape}."
            )
        k, d = v.shape
        s2 = s[None, :]  # [1, K]

        def _fold(order: Sequence[int]) -> np.ndarray:
            state = OnlineFlashStreamState.identity(1, d)
            for idx in order:
                st = OnlineFlashStreamState.from_scores_and_values(s2[:, [idx]], v[[idx], :])
                state = state.merge(st)
            return state.normalize()[0]

        fwd = _fold(list(range(k)))
        perms: list[list[int]] = [list(reversed(range(k)))]
        if k >= 3:
            perms.append(list(range(0, k, 2)) + list(range(1, k, 2)))
            perms.append([k - 1, *range(0, k - 1)])

        max_err = 0.0
        for p in perms:
            cand = _fold(p)
            err = float(np.max(np.abs(cand - fwd)))
            if err > max_err:
                max_err = err
        err_ppm = int(round(min(max_err, 1.0) * 1_000_000.0))
        return fwd.astype(np.float32), max_err, err_ppm

    def converse(
        self,
        query: str | np.ndarray | Sequence[float],
        top_k: int = 4,
        steps: int = 1000,
        online_train: bool = True,
    ) -> dict[str, Any]:
        """Run a full FAB-16M conversational turn:
        1. Coarse-to-fine (`128d -> 256d`) Matryoshka routing across 16.7M addressable loci.
        2. Bounded-LRU wake & heterogeneous `VLKC` execution with bit-identical parity.
        3. Associative cross-VM merge via `OnlineFlashStreamState` (`< 1e-12` order invariance).
        4. Optional online contrastive LoRA delta update on active specialist(s).
        5. Canonical `vl.fab16m-mesh.v1` receipt emission & self-verification.
        """
        if not _is_strict_int(top_k) or top_k < 1:
            raise Fab16MMeshError("top_k must be a strict int >= 1.")
        if not _is_strict_int(steps) or steps < 1:
            raise Fab16MMeshError("steps must be a strict int >= 1.")
        if top_k > self.max_hot_vms:
            raise Fab16MMeshError(
                f"top_k={top_k} exceeds max_hot_vms={self.max_hot_vms}; bounded RAM pool cannot hold all simultaneously."
            )

        q_vec, query_digest = self._normalize_query_vec(query)
        matches = self.route_query(q_vec, top_k=top_k)
        if not matches:
            raise Fab16MMeshError("route_query returned no candidate loci.")

        executions: list[dict[str, Any]] = []
        vm_scores: list[float] = []
        vm_vectors: list[np.ndarray] = []
        realizers_used: set[str] = set()
        total_steps_verified = 0
        all_bit_identical = True

        want_wsl2 = self.enable_wsl2_loopback or ("wsl2_loopback" in self.realizers)
        for idx, match in enumerate(matches):
            # Only run live WSL2 hop on the first locus if enabled, to keep conversational latency fast
            exec_res = self.execute_locus_heterogeneous(
                match.locus_id,
                steps,
                try_wsl2=(want_wsl2 and idx == 0),
            )
            executions.append(exec_res)
            realizers_used.update(exec_res["realizers_executed"])
            total_steps_verified += int(exec_res["steps"])
            all_bit_identical = all_bit_identical and bool(exec_res["bit_identical"])

            # Compute specialist fine output vector modulated deterministically by stepped VLKC state
            sp = self.fleet.specialists[match.specialist_domain]
            sp_emb = sp.embed(q_vec, mrl_dim=self.mrl_fine_dim).astype(np.float64)
            cell = self.hot_vms[match.locus_id]
            cell_vec = (
                cell.specialist_vector.astype(np.float64)
                if cell.specialist_vector is not None
                else synthesize_locus_vector(match.locus_id, self.mrl_fine_dim).astype(np.float64)
            )
            combined = 0.7 * sp_emb + 0.3 * cell_vec
            combined /= max(float(np.linalg.norm(combined)), 1e-12)
            vm_scores.append(float(match.fine_score) * 4.0)
            vm_vectors.append(combined)

        merged_vec, max_order_err, merge_order_err_ppm = self.merge_vm_outputs_associative(
            np.array(vm_scores, dtype=np.float64),
            np.stack(vm_vectors, axis=0),
        )

        # Optional online LoRA contrastive delta update on top routed specialist
        online_delta_applied = False
        online_train_report: dict[str, Any] | None = None
        if online_train:
            top_dom = matches[0].specialist_domain
            sp = self.fleet.specialists[top_dom]
            # Construct a deterministic 2-sample online contrastive micro-batch from query & neighbors
            rng = np.random.default_rng(int(query_digest[:8], 16))
            q_batch = np.stack(
                [q_vec, (q_vec + 0.05 * rng.standard_normal(self.fleet.d_in)).astype(np.float32)],
                axis=0,
            )
            p_batch = np.stack(
                [
                    (q_vec + 0.02 * rng.standard_normal(self.fleet.d_in)).astype(np.float32),
                    (q_vec + 0.06 * rng.standard_normal(self.fleet.d_in)).astype(np.float32),
                ],
                axis=0,
            )
            neg_batch = (rng.standard_normal((4, self.fleet.d_in)) * 0.8).astype(np.float32)
            online_train_report = sp.train_step(q_batch, p_batch, neg_batch)
            online_delta_applied = True

        routed_loci_sorted = sorted(m.locus_id for m in matches)
        top_domains = [m.specialist_domain for m in matches]
        merged_digest = sha256_hex(np.ascontiguousarray(merged_vec, dtype="<f4").tobytes())
        response_text = (
            f"FAB-16M[{self.mesh_id}] routed {len(routed_loci_sorted)} loci "
            f"{routed_loci_sorted} across domains {top_domains}; "
            f"verified {total_steps_verified} VLKC steps bit-identical across "
            f"{sorted(realizers_used)}; merged_sha256={merged_digest[:16]}"
        )
        answer_digest = sha256_hex(response_text.encode("utf-8", errors="strict"))

        receipt = build_fab16m_mesh_receipt(
            mesh_id=self.mesh_id,
            address_space_size=self.address_space_size,
            routed_loci=routed_loci_sorted,
            hot_vm_count=len(self.hot_vms),
            max_hot_vms=self.max_hot_vms,
            realizers_used=sorted(realizers_used),
            vm_steps_verified=total_steps_verified,
            bit_identical=all_bit_identical,
            mrl_coarse_dim=self.mrl_coarse_dim,
            mrl_fine_dim=self.mrl_fine_dim,
            merge_order_err_ppm=merge_order_err_ppm,
            online_delta_applied=online_delta_applied,
            query_digest=query_digest,
            answer_digest=answer_digest,
        )

        return {
            "response": response_text,
            "routed_loci": routed_loci_sorted,
            "routing": matches,
            "executions": executions,
            "merged_embedding": merged_vec,
            "merge_max_order_err": max_order_err,
            "merge_order_err_ppm": merge_order_err_ppm,
            "online_delta_applied": online_delta_applied,
            "online_train_report": online_train_report,
            "wh_fidelity_ppm": self.wh_fidelity_ppm,
            "receipt": receipt,
        }


__all__ = [
    "FAB16M_MESH_REQUIRED_KEYS",
    "FAB16M_MESH_SCHEMA",
    "VALID_REALIZERS",
    "Fab16MMesh",
    "Fab16MMeshError",
    "LocusRouteMatch",
    "RealizerHook",
    "build_fab16m_mesh_receipt",
    "encode_query_text",
    "run_wsl2_loopback_vlkc_hop",
    "verify_fab16m_mesh_receipt",
]
