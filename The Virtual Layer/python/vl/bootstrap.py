r"""Continuous, Hardware-Agnostic OS Bootstrap Lifecycle (`vl.bootstrap`).

Unifies substrate probing (`vl-core` native Rust, zero-import `vl-wasm`, optional CUDA,
and pure-Python exact fallback), bounded external memory (`ExternalMemoryBus`), durable
state (`DiskPageSpace` + `PersistentStructuralMemory` + `EffectLedger`), and the continuous
post-bootstrap control plane (`VLDaemonHTTPServer` + `ContinuousFleetEngine` + `MeshBroker`
+ `ConversationalPlane`) into ONE resumable, zero-float-audited lifecycle.

Governing Bootstrap Equation:
$$\mathcal{B}(D_{\text{data}}, \theta) = \Bigl(
  \underbrace{\operatorname{Probe}(\text{vl-core}, \text{vl-wasm}, \text{CUDA}, \text{Python})}_{\mathcal{N}},
  \; \underbrace{\operatorname{Mount}(\text{ExternalMemoryBus}, \text{StructuralMemory}, \text{PageSpace})}_{\mathcal{M}},
  \; \underbrace{\operatorname{Start}(\text{VLDaemon}, \text{Fleet}, \text{MeshBroker}, \text{ChatPlane})}_{\mathcal{C}}
\Bigr)$$
emitting a zero-float canonical `vl.bootstrap-manifest.v1` receipt persisted at
`<data_dir>/bootstrap_manifest.json` so subsequent boots resume monotonically
(`boot_epoch_{k+1} = boot_epoch_k + 1`, `resumed = True`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any

from vl.accel import BRIDGE
from vl.canonical import (
    GENESIS_DIGEST,
    MAX_SAFE_INTEGER,
    CanonicalError,
    canonical_bytes,
    domain_digest,
    parse_strict_json,
    sha256_hex,
    validate_canonical_metadata_v1,
)
from vl.chat import (
    ChatPluginRegistry,
    GenomicPluginHook,
    ObserverPluginHook,
    RibosomePluginHook,
)
from vl.daemon import (
    DEFAULT_ALLOWED_HOSTS,
    VLDaemonHTTPServer,
    VLDaemonRuntime,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_MANIFEST_SCHEMA: str = "vl.bootstrap-manifest.v1"
BOOTSTRAP_MANIFEST_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "boot_id",
        "boot_epoch",
        "resumed",
        "active_nucleus",
        "substrates_available",
        "wasm_sha256",
        "daemon_url",
        "fleet_wal_entries",
        "mesh_registered_nodes",
        "memory_grounds_count",
        "external_spaces_count",
        "chat_turns_count",
        "registered_hooks",
        "receipt_digest",
    }
)
VALID_NUCLEI: frozenset[str] = frozenset({"rust_native", "wasm_zero_import", "python_exact"})

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_BOOT_ID_RE = re.compile(r"\A[A-Za-z0-9._:@/-]{1,128}\Z")


class BootstrapError(ValueError):
    """Fail-closed error raised on invalid bootstrap configuration or corrupt manifest state."""


def _is_hex64(val: Any) -> bool:
    return type(val) is str and _HEX64_RE.fullmatch(val) is not None


def _is_strict_int(val: Any) -> bool:
    return type(val) is int and 0 <= val <= MAX_SAFE_INTEGER


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)


# ============================================================================
# 1. Hardware-Agnostic Substrate Probe
# ============================================================================


@dataclass(frozen=True)
class SubstrateProbeReport:
    """Zero-float hardware/substrate capability probe emitted at bootstrap time."""

    platform: str
    rust_native_available: bool
    wasm_available: bool
    wasm_bytes: int
    wasm_sha256: str
    cuda_available: bool
    python_exact_available: bool
    active_nucleus: str
    substrates_available: tuple[str, ...]
    sibling_repos_present: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_nucleus": self.active_nucleus,
            "cuda_available": self.cuda_available,
            "platform": self.platform,
            "python_exact_available": self.python_exact_available,
            "rust_native_available": self.rust_native_available,
            "sibling_repos_present": list(self.sibling_repos_present),
            "substrates_available": list(self.substrates_available),
            "wasm_available": self.wasm_available,
            "wasm_bytes": self.wasm_bytes,
            "wasm_sha256": self.wasm_sha256,
        }


def _locate_wasm_binary(workspace_root: Path) -> Path | None:
    for rel in (
        Path("web") / "vl_wasm.wasm",
        Path("target") / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm",
    ):
        cand = workspace_root / rel
        if cand.is_file():
            return cand
    return None


def probe_substrates(workspace_root: Path | str = WORKSPACE_ROOT) -> SubstrateProbeReport:
    """Probe available computational nuclei without mutating host state."""
    ws = Path(workspace_root).resolve()
    rust_ok = bool(BRIDGE.is_native_loaded)

    wasm_path = _locate_wasm_binary(ws)
    wasm_ok = wasm_path is not None
    wasm_bytes = 0
    wasm_sha = GENESIS_DIGEST
    if wasm_path is not None:
        raw = wasm_path.read_bytes()
        wasm_bytes = len(raw)
        wasm_sha = hashlib.sha256(raw).hexdigest()

    cuda_ok = False
    try:
        if str(ws) not in sys.path:
            sys.path.insert(0, str(ws))
        from adapters.cuda import CUDA_BRIDGE

        cuda_ok = bool(CUDA_BRIDGE.device_info.get("available", False))
    except (ImportError, OSError, RuntimeError):
        cuda_ok = False

    substrates: list[str] = []
    if rust_ok:
        substrates.append("rust_native")
    if wasm_ok:
        substrates.append("wasm_zero_import")
    if cuda_ok:
        substrates.append("gpu_cuda")
    substrates.append("python_exact")

    if rust_ok:
        active_nucleus = "rust_native"
    elif wasm_ok:
        active_nucleus = "wasm_zero_import"
    else:
        active_nucleus = "python_exact"

    parent = ws.parent
    tracked_siblings = (
        "Virtual Layer Observer",
        "VLD Genomic-Algebra",
        "vDNA-Lang",
        "FileVisor-main",
        "VL-Math",
        "R-CPU-main",
        "Structural-Vision-main",
        "algosolve",
        "SAVCE",
        "I_star",
        "VL-K-main",
        "VL-64-main",
    )
    siblings_present = tuple(name for name in tracked_siblings if (parent / name).is_dir())

    return SubstrateProbeReport(
        platform=sys.platform,
        rust_native_available=rust_ok,
        wasm_available=wasm_ok,
        wasm_bytes=wasm_bytes,
        wasm_sha256=wasm_sha,
        cuda_available=cuda_ok,
        python_exact_available=True,
        active_nucleus=active_nucleus,
        substrates_available=tuple(substrates),
        sibling_repos_present=siblings_present,
    )


# ============================================================================
# 2. Canonical Zero-Float Bootstrap Manifest & Verifier
# ============================================================================


def build_bootstrap_manifest(
    *,
    boot_id: str,
    boot_epoch: int,
    resumed: bool,
    active_nucleus: str,
    substrates_available: Sequence[str],
    wasm_sha256: str,
    daemon_url: str,
    fleet_wal_entries: int,
    mesh_registered_nodes: int,
    memory_grounds_count: int,
    external_spaces_count: int,
    chat_turns_count: int,
    registered_hooks: Mapping[str, str],
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "active_nucleus": active_nucleus,
        "boot_epoch": boot_epoch,
        "boot_id": boot_id,
        "chat_turns_count": chat_turns_count,
        "daemon_url": daemon_url,
        "external_spaces_count": external_spaces_count,
        "fleet_wal_entries": fleet_wal_entries,
        "memory_grounds_count": memory_grounds_count,
        "mesh_registered_nodes": mesh_registered_nodes,
        "registered_hooks": {str(k): str(v) for k, v in sorted(registered_hooks.items())},
        "resumed": resumed,
        "schema": BOOTSTRAP_MANIFEST_SCHEMA,
        "substrates_available": list(substrates_available),
        "wasm_sha256": wasm_sha256,
    }
    validate_canonical_metadata_v1(body)
    dg = domain_digest(BOOTSTRAP_MANIFEST_SCHEMA, body)
    return {**body, "receipt_digest": dg}


def verify_bootstrap_manifest(manifest: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Independently verify a zero-float `vl.bootstrap-manifest.v1` receipt."""
    errors: list[str] = []
    if not isinstance(manifest, Mapping):
        return False, ["manifest must be a mapping"]
    keys = frozenset(manifest.keys())
    if keys != BOOTSTRAP_MANIFEST_REQUIRED_KEYS:
        missing = sorted(BOOTSTRAP_MANIFEST_REQUIRED_KEYS - keys)
        extra = sorted(keys - BOOTSTRAP_MANIFEST_REQUIRED_KEYS)
        errors.append(f"key mismatch: missing={missing}, extra={extra}")
        return False, errors
    if manifest.get("schema") != BOOTSTRAP_MANIFEST_SCHEMA:
        errors.append(f"schema must be {BOOTSTRAP_MANIFEST_SCHEMA!r}")
    try:
        validate_canonical_metadata_v1(manifest)
    except CanonicalError as exc:
        errors.append(f"canonical metadata invalid (zero-float check): {exc}")
    if not isinstance(manifest.get("boot_id"), str) or _BOOT_ID_RE.fullmatch(manifest["boot_id"]) is None:
        errors.append("invalid boot_id")
    if not _is_strict_int(manifest.get("boot_epoch")) or manifest["boot_epoch"] < 1:
        errors.append("boot_epoch must be an integer >= 1")
    if type(manifest.get("resumed")) is not bool:
        errors.append("resumed must be a strict bool")
    if manifest.get("active_nucleus") not in VALID_NUCLEI:
        errors.append(f"invalid active_nucleus {manifest.get('active_nucleus')!r}")
    subs = manifest.get("substrates_available")
    if not isinstance(subs, list) or not subs or any(type(s) is not str or not s.strip() for s in subs):
        errors.append("substrates_available must be a non-empty list of strings")
    for hex_field in ("wasm_sha256", "receipt_digest"):
        if not _is_hex64(manifest.get(hex_field)):
            errors.append(f"{hex_field} must be a 64-char hex SHA-256 digest")
    if type(manifest.get("daemon_url")) is not str:
        errors.append("daemon_url must be a string")
    for int_field in (
        "fleet_wal_entries",
        "mesh_registered_nodes",
        "memory_grounds_count",
        "external_spaces_count",
        "chat_turns_count",
    ):
        if not _is_strict_int(manifest.get(int_field)):
            errors.append(f"{int_field} must be a non-negative integer")
    hooks = manifest.get("registered_hooks")
    if not isinstance(hooks, Mapping) or any(type(k) is not str or type(v) is not str for k, v in hooks.items()):
        errors.append("registered_hooks must be a string-to-string mapping")
    if not errors:
        body = {k: v for k, v in manifest.items() if k != "receipt_digest"}
        expected = domain_digest(BOOTSTRAP_MANIFEST_SCHEMA, body)
        if manifest["receipt_digest"] != expected:
            errors.append(f"receipt_digest mismatch: expected {expected}, got {manifest['receipt_digest']}")
    return len(errors) == 0, errors


# ============================================================================
# 3. Resumable Continuous OS Bootstrap Lifecycle
# ============================================================================


class VirtualLayerBootstrap:
    """Single resumable lifecycle bringing The Virtual Layer from cold host to live OS + NL plane."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        auth_token: str | None = None,
        max_external_local_bytes: int = 262_144,
        allowed_external_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
        start_http: bool = True,
        fleet_tick_interval_ms: int = 0,
        observer_hook: ObserverPluginHook | None = None,
        genomic_hook: GenomicPluginHook | None = None,
        ribosome_hook: RibosomePluginHook | None = None,
        auto_discover_hooks: bool = False,
    ) -> None:
        if isinstance(fleet_tick_interval_ms, bool) or not isinstance(fleet_tick_interval_ms, int) or fleet_tick_interval_ms < 0:
            raise BootstrapError("fleet_tick_interval_ms must be a non-negative integer.")
        self.data_dir = Path(data_dir)
        self.host = host
        self.port = port
        self.auth_token = auth_token
        self.max_external_local_bytes = max_external_local_bytes
        self.allowed_external_hosts = tuple(allowed_external_hosts)
        self.start_http = bool(start_http)
        self.fleet_tick_interval_ms = fleet_tick_interval_ms

        if auto_discover_hooks:
            try:
                if str(WORKSPACE_ROOT) not in sys.path:
                    sys.path.insert(0, str(WORKSPACE_ROOT))
                from adapters.ecosystem_bridge.triad_hooks import discover_sibling_chat_plugins

                discovered = discover_sibling_chat_plugins(WORKSPACE_ROOT)
                self.plugins = ChatPluginRegistry(
                    observer=observer_hook if observer_hook is not None else discovered.observer,
                    genomic=genomic_hook if genomic_hook is not None else discovered.genomic,
                    ribosome=ribosome_hook if ribosome_hook is not None else discovered.ribosome,
                )
            except Exception:  # noqa: BLE001
                self.plugins = ChatPluginRegistry(
                    observer=observer_hook,
                    genomic=genomic_hook,
                    ribosome=ribosome_hook,
                )
        else:
            self.plugins = ChatPluginRegistry(
                observer=observer_hook,
                genomic=genomic_hook,
                ribosome=ribosome_hook,
            )
        self._manifest_path = self.data_dir / "bootstrap_manifest.json"
        self.probe: SubstrateProbeReport | None = None
        self.runtime: VLDaemonRuntime | None = None
        self.server: VLDaemonHTTPServer | None = None
        self.manifest: dict[str, Any] | None = None
        self._stop_event = threading.Event()
        self._fleet_thread: threading.Thread | None = None
        self._booted: bool = False

    def _load_prior_epoch(self) -> tuple[str, int, bool]:
        if not self._manifest_path.is_file():
            boot_id = "vl-boot-" + sha256_hex(str(self.data_dir.resolve()).encode("utf-8"))[:16]
            return boot_id, 1, False
        raw = parse_strict_json(self._manifest_path.read_text(encoding="utf-8"))
        ok, errs = verify_bootstrap_manifest(raw)
        if not ok:
            raise BootstrapError(f"Corrupt prior bootstrap manifest at {self._manifest_path}: {errs}")
        return str(raw["boot_id"]), int(raw["boot_epoch"]) + 1, True

    def _build_current_manifest(self, *, boot_id: str, boot_epoch: int, resumed: bool) -> dict[str, Any]:
        assert self.probe is not None and self.runtime is not None
        fleet_st = self.runtime.fleet_status()
        mesh_st = self.runtime.mesh_status()
        mem_st = self.runtime.memory.stats()
        bus_st = self.runtime.external_bus.stats()
        daemon_url = self.server.base_url if self.server is not None else "in-process"
        return build_bootstrap_manifest(
            boot_id=boot_id,
            boot_epoch=boot_epoch,
            resumed=resumed,
            active_nucleus=self.probe.active_nucleus,
            substrates_available=self.probe.substrates_available,
            wasm_sha256=self.probe.wasm_sha256,
            daemon_url=daemon_url,
            fleet_wal_entries=int(fleet_st.get("wal_entry_count", 0)),
            mesh_registered_nodes=int(mesh_st.get("registered_nodes", 0)),
            memory_grounds_count=int(mem_st.get("ground_count", 0)),
            external_spaces_count=int(bus_st.get("mounted_spaces", 0)),
            chat_turns_count=self.runtime.chat_plane.ledger.total_turns(),
            registered_hooks=self.plugins.summary(),
        )

    def _fleet_loop(self) -> None:
        interval_s = max(0.05, self.fleet_tick_interval_ms / 1000.0)
        while not self._stop_event.wait(interval_s):
            if self.runtime is not None:
                try:
                    self.runtime.fleet_tick({})
                except Exception:  # noqa: BLE001
                    pass

    def boot(self) -> dict[str, Any]:
        """Probe substrates, mount durable state, launch daemon/fleet/mesh/chat, and persist manifest."""
        if self._booted and self.manifest is not None and self.probe is not None:
            return {
                "daemon_url": self.manifest["daemon_url"],
                "manifest": dict(self.manifest),
                "probe": self.probe.to_dict(),
                "status": "ALREADY_BOOTED",
            }

        self.data_dir.mkdir(parents=True, exist_ok=True)
        boot_id, boot_epoch, resumed = self._load_prior_epoch()
        self.probe = probe_substrates(WORKSPACE_ROOT)

        self.runtime = VLDaemonRuntime(
            self.data_dir,
            max_external_local_bytes=self.max_external_local_bytes,
            allowed_external_hosts=self.allowed_external_hosts,
            chat_plugins=self.plugins,
        )

        # Register the bootstrapped host node inside the zero-trust MeshBroker
        mesh_substrate = "rust_native" if self.probe.rust_native_available else "python_exact"
        self.runtime.mesh_register(
            {
                "capabilities": ["vlkc_step", "vllang", "chat", "fleet"],
                "node_id": f"{boot_id}:host",
                "substrate": mesh_substrate,
            }
        )
        # Initialize ContinuousFleetEngine WAL
        self.runtime.fleet_status()

        if self.start_http:
            self.server = VLDaemonHTTPServer(
                self.runtime,
                host=self.host,
                port=self.port,
                auth_token=self.auth_token,
            )
            self.server.start_background()

        self.manifest = self._build_current_manifest(
            boot_id=boot_id,
            boot_epoch=boot_epoch,
            resumed=resumed,
        )
        self.runtime.set_bootstrap_manifest(self.manifest)
        _atomic_write_bytes(self._manifest_path, canonical_bytes(self.manifest))

        self._stop_event.clear()
        if self.fleet_tick_interval_ms > 0:
            self._fleet_thread = threading.Thread(target=self._fleet_loop, daemon=True)
            self._fleet_thread.start()

        self._booted = True
        return {
            "daemon_url": self.manifest["daemon_url"],
            "manifest": dict(self.manifest),
            "probe": self.probe.to_dict(),
            "status": "BOOTED",
        }

    def chat(self, prompt: str, *, session_id: str = "default") -> dict[str, Any]:
        if not self._booted or self.runtime is None:
            raise BootstrapError("VirtualLayerBootstrap must be booted before calling chat().")
        return self.runtime.chat({"prompt": prompt, "session_id": session_id})

    def status(self) -> dict[str, Any]:
        if not self._booted or self.runtime is None or self.manifest is None or self.probe is None:
            return {"booted": False, "data_dir": str(self.data_dir), "status": "STOPPED"}
        refreshed = self._build_current_manifest(
            boot_id=str(self.manifest["boot_id"]),
            boot_epoch=int(self.manifest["boot_epoch"]),
            resumed=bool(self.manifest["resumed"]),
        )
        self.manifest = refreshed
        self.runtime.set_bootstrap_manifest(refreshed)
        return {
            "booted": True,
            "daemon_url": refreshed["daemon_url"],
            "manifest": refreshed,
            "probe": self.probe.to_dict(),
            "status": "RUNNING",
        }

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._fleet_thread is not None:
            self._fleet_thread.join(timeout=3.0)
            self._fleet_thread = None
        if self.runtime is not None and self.manifest is not None and self.probe is not None:
            try:
                final_manifest = self._build_current_manifest(
                    boot_id=str(self.manifest["boot_id"]),
                    boot_epoch=int(self.manifest["boot_epoch"]),
                    resumed=bool(self.manifest["resumed"]),
                )
                self.manifest = final_manifest
                _atomic_write_bytes(self._manifest_path, canonical_bytes(final_manifest))
            except Exception:  # noqa: BLE001
                pass
        if self.server is not None:
            self.server.stop()
            self.server = None
        if self.runtime is not None:
            self.runtime.close_workbench_sessions()
        self._booted = False

    def __enter__(self) -> VirtualLayerBootstrap:
        self.boot()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()
