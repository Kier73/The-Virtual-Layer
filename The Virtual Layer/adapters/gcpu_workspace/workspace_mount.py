r"""Bounded-RAM Google Drive & G-CPU Registry Mounts (`adapters.gcpu_workspace.workspace_mount`).

Implements `vl.external_bus.ExternalSpaceMount` for Google Workspace primitives:
1. `DriveWorkspaceMount`: Mounts a Google Drive file or folder manifest (`/G-CPU/...`) via
   strictly READ-ONLY `gdrive readonly ...` CLI calls (`shell=False`, strict ID allowlist) or
   a deterministic offline mock/procedural reader for zero-network CI tests.
2. `GcpuRegistryMount`: Mounts any tab/range of `G-CPU_SYS_REGISTRY` (values or live formulas)
   via strictly READ-ONLY `gsheets readonly read ...` CLI calls (`shell=False`, strict A1 range
   allowlist) or a deterministic offline mock backend.

Bounded Local RAM Invariant:
$$\forall r \in \mathrm{Reads}(\mathcal{M}): \quad \mathrm{len}(r) \le B_{\max}, \quad \mathrm{peak\_local\_bytes} \le B_{\max}.$$
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from vl.authority import AuthorityRefusedError
from vl.canonical import canonical_bytes, sha256_hex
from vl.external_bus import ExternalBusError

DEFAULT_GCPU_FOLDER_ID: str = "1DEsA2l0uwWYNhYAPn5qYo00ZLl3nprRI"
DEFAULT_GCPU_REGISTRY_ID: str = "1qIdAqkYiXkjmFMHXjF5kfv26ZVcQYmtvvV8w1xfs0Pg"
DEFAULT_GCPU_RELAY_FILE_ID: str = "1ieJegYcRU8n05oQ1Nj7I7teWG1N4eZFY"

_DRIVE_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{7,127}\Z")
_A1_RANGE_RE = re.compile(
    r"\A(?:'[A-Za-z0-9_ .-]{1,64}'|[A-Za-z0-9_]{1,64})![A-Z]{1,3}[0-9]{1,6}(?::[A-Z]{1,3}[0-9]{1,6})?\Z"
)
_VALID_VALUE_RENDER_OPTIONS: frozenset[str] = frozenset(
    {"FORMATTED_VALUE", "UNFORMATTED_VALUE", "FORMULA"}
)


def validate_drive_id(file_id: str, label: str = "file_id") -> str:
    """Validate a Google Drive / Sheets resource ID against strict allowlist (zero flag/shell injection)."""
    if type(file_id) is not str or _DRIVE_ID_RE.fullmatch(file_id) is None:
        raise AuthorityRefusedError(f"Invalid Google Workspace {label}: {file_id!r}.")
    return file_id


def validate_a1_range(a1_range: str) -> str:
    """Validate a Google Sheets A1 range against strict allowlist (zero flag/shell injection)."""
    if type(a1_range) is not str or _A1_RANGE_RE.fullmatch(a1_range) is None:
        raise AuthorityRefusedError(f"Invalid Google Sheets A1 range: {a1_range!r}.")
    return a1_range


def _req_positive_int(val: Any, label: str, *, lo: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo:
        raise ExternalBusError(f"{label} must be an integer >= {lo}.")
    return val


def _run_readonly_cli(
    cli_name: str,
    args: Sequence[str],
    *,
    timeout_seconds: float = 20.0,
    account: str | None = None,
) -> str:
    """Invoke a Google Workspace CLI (`gdrive` or `gsheets`) in strictly READ-ONLY mode (`shell=False`)."""
    if cli_name not in ("gdrive", "gsheets"):
        raise AuthorityRefusedError(f"Refused CLI executable {cli_name!r}; only gdrive/gsheets allowed.")
    if not args or args[0] != "readonly":
        raise AuthorityRefusedError(f"Refused non-readonly CLI invocation: {cli_name} {list(args)!r}.")
    exe = shutil.which(cli_name)
    if not exe:
        raise ExternalBusError(f"Google Workspace CLI {cli_name!r} not found on PATH.")
    env = dict(os.environ)
    if account:
        if not re.fullmatch(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", account):
            raise AuthorityRefusedError(f"Invalid AGY_ACCOUNT email format: {account!r}.")
        env["AGY_ACCOUNT"] = account
    proc = subprocess.run(
        [exe, *[str(a) for a in args]],
        capture_output=True,
        text=True,
        timeout=float(timeout_seconds),
        shell=False,
        env=env,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise ExternalBusError(f"{cli_name} {' '.join(args[:2])} failed (rc={proc.returncode}): {err}")
    return proc.stdout


def gdrive_cli_available() -> bool:
    return shutil.which("gdrive") is not None


def gsheets_cli_available() -> bool:
    return shutil.which("gsheets") is not None


class DriveWorkspaceMount:
    r"""Bounded-RAM `ExternalSpaceMount` over a Google Drive file or folder manifest.

    Supports:
    - `backend="mock"`: Deterministic offline bytes or O(1)-RAM `window_reader(offset, length)` callback.
    - `backend="gdrive_cli"`: Live READ-ONLY `gdrive readonly` access (`kind="file"` or `kind="folder_manifest"`),
      strictly enforcing `length <= max_local_bytes` on every window read.
    """

    def __init__(
        self,
        space_id: str,
        file_id: str,
        *,
        backend: str = "mock",
        kind: str = "file",
        max_local_bytes: int = 65_536,
        max_download_bytes: int = 4_194_304,
        content_bytes: bytes | None = None,
        window_reader: Callable[[int, int], bytes] | None = None,
        total_bytes: int | None = None,
        max_list_items: int = 50,
        timeout_seconds: float = 20.0,
        account: str | None = None,
    ) -> None:
        if type(space_id) is not str or not space_id.strip():
            raise ExternalBusError("DriveWorkspaceMount space_id must be a non-empty string.")
        self._space_id = space_id
        self._file_id = validate_drive_id(file_id, "file_id")
        if backend not in ("mock", "gdrive_cli"):
            raise ExternalBusError(f"Unsupported DriveWorkspaceMount backend {backend!r}.")
        if kind not in ("file", "folder_manifest"):
            raise ExternalBusError(f"Unsupported DriveWorkspaceMount kind {kind!r}.")
        self._backend = backend
        self._kind = kind
        self._max_local_bytes = _req_positive_int(max_local_bytes, "max_local_bytes", lo=64)
        self._max_download_bytes = _req_positive_int(max_download_bytes, "max_download_bytes", lo=64)
        self._max_list_items = _req_positive_int(max_list_items, "max_list_items", lo=1)
        self._timeout = float(timeout_seconds)
        self._account = account
        self._peak_local_bytes: int = 0
        self._reads_served: int = 0
        self._manifest_bytes: bytes | None = None
        self._window_reader: Callable[[int, int], bytes] | None = None
        self._metadata: dict[str, Any] = {}

        if backend == "mock":
            if window_reader is not None:
                if total_bytes is None:
                    raise ExternalBusError("Mock window_reader requires explicit total_bytes.")
                self._total_bytes = _req_positive_int(total_bytes, "total_bytes", lo=0)
                self._window_reader = window_reader
            elif content_bytes is not None:
                if not isinstance(content_bytes, (bytes, bytearray)):
                    raise ExternalBusError("content_bytes must be bytes or bytearray.")
                buf = bytes(content_bytes)
                self._total_bytes = len(buf)
                self._window_reader = lambda off, ln, _b=buf: _b[off : off + ln]
            else:
                raise ExternalBusError("DriveWorkspaceMount(backend='mock') requires content_bytes or window_reader.")
        else:
            if kind == "folder_manifest":
                raw_json = _run_readonly_cli(
                    "gdrive",
                    ["readonly", "ls", self._file_id, "--max", str(self._max_list_items), "--json"],
                    timeout_seconds=self._timeout,
                    account=self._account,
                )
                parsed = json.loads(raw_json)
                canonical = canonical_bytes(
                    {
                        "entries": parsed,
                        "folder_id": self._file_id,
                        "kind": "gdrive_folder_manifest",
                    }
                )
                if len(canonical) > self._max_local_bytes:
                    raise AuthorityRefusedError(
                        f"Folder manifest size {len(canonical)} B exceeds max_local_bytes={self._max_local_bytes}."
                    )
                self._manifest_bytes = canonical
                self._total_bytes = len(canonical)
                self._peak_local_bytes = max(self._peak_local_bytes, len(canonical))
            else:
                info_raw = _run_readonly_cli(
                    "gdrive",
                    ["readonly", "info", self._file_id, "--json"],
                    timeout_seconds=self._timeout,
                    account=self._account,
                )
                info = json.loads(info_raw)
                self._metadata = info if isinstance(info, dict) else {"raw": info}
                sz = int(self._metadata.get("size", 0) or 0)
                if sz < 0:
                    raise ExternalBusError(f"Invalid Drive file size {sz} for {self._file_id}.")
                self._total_bytes = sz

    @property
    def space_id(self) -> str:
        return self._space_id

    @property
    def file_id(self) -> str:
        return self._file_id

    @property
    def locator(self) -> str:
        scheme = "gdrive-folder" if self._kind == "folder_manifest" else "gdrive"
        return f"{scheme}://{self._file_id}"

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def max_local_bytes(self) -> int:
        return self._max_local_bytes

    @property
    def peak_local_bytes(self) -> int:
        return self._peak_local_bytes

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def read_raw_window(self, offset: int, length: int) -> bytes:
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ExternalBusError("DriveWorkspaceMount offset must be a non-negative integer.")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ExternalBusError("DriveWorkspaceMount length must be a non-negative integer.")
        if length > self._max_local_bytes:
            raise AuthorityRefusedError(
                f"DriveWorkspaceMount read length {length} exceeds max_local_bytes={self._max_local_bytes}."
            )
        if offset + length > self._total_bytes:
            raise ExternalBusError(
                f"Range [{offset}, {offset + length}) exceeds Drive space {self._space_id!r} ({self._total_bytes} B)."
            )
        if length == 0:
            return b""

        if self._backend == "mock":
            assert self._window_reader is not None
            data = bytes(self._window_reader(offset, length))
        elif self._kind == "folder_manifest":
            assert self._manifest_bytes is not None
            data = self._manifest_bytes[offset : offset + length]
        else:
            if self._total_bytes > self._max_download_bytes:
                raise AuthorityRefusedError(
                    f"Drive file {self._file_id} size {self._total_bytes} B exceeds "
                    f"max_download_bytes={self._max_download_bytes} safety cap."
                )
            with tempfile.TemporaryDirectory(prefix="vl_gdrive_") as tmpdir:
                out_path = Path(tmpdir) / "payload.bin"
                _run_readonly_cli(
                    "gdrive",
                    ["readonly", "download", self._file_id, "--out", str(out_path)],
                    timeout_seconds=self._timeout,
                    account=self._account,
                )
                with out_path.open("rb") as fh:
                    fh.seek(offset)
                    data = fh.read(length)

        if len(data) != length:
            raise AuthorityRefusedError(
                f"DriveWorkspaceMount {self._space_id!r} returned {len(data)} B, expected {length} B."
            )
        self._peak_local_bytes = max(self._peak_local_bytes, len(data))
        self._reads_served += 1
        return data


class GcpuRegistryMount:
    r"""Bounded-RAM `ExternalSpaceMount` over a Google Sheets tab/range of `G-CPU_SYS_REGISTRY`.

    Materializes the requested A1 range as deterministic canonical JSON bytes strictly bounded
    by `max_local_bytes`, enabling `ExternalMemoryBus` window reads and SHA-256 anchoring.
    """

    def __init__(
        self,
        space_id: str,
        *,
        spreadsheet_id: str = DEFAULT_GCPU_REGISTRY_ID,
        a1_range: str = "Lineage_HighWater!A1:L25",
        backend: str = "mock",
        value_render_option: str = "FORMATTED_VALUE",
        max_local_bytes: int = 65_536,
        mock_rows: Sequence[Sequence[Any]] | None = None,
        timeout_seconds: float = 20.0,
        account: str | None = None,
    ) -> None:
        if type(space_id) is not str or not space_id.strip():
            raise ExternalBusError("GcpuRegistryMount space_id must be a non-empty string.")
        self._space_id = space_id
        self._spreadsheet_id = validate_drive_id(spreadsheet_id, "spreadsheet_id")
        self._a1_range = validate_a1_range(a1_range)
        if backend not in ("mock", "gsheets_cli"):
            raise ExternalBusError(f"Unsupported GcpuRegistryMount backend {backend!r}.")
        if value_render_option not in _VALID_VALUE_RENDER_OPTIONS:
            raise AuthorityRefusedError(f"Invalid value_render_option {value_render_option!r}.")
        self._backend = backend
        self._value_render_option = value_render_option
        self._max_local_bytes = _req_positive_int(max_local_bytes, "max_local_bytes", lo=64)
        self._timeout = float(timeout_seconds)
        self._account = account

        if backend == "mock":
            if mock_rows is None:
                raise ExternalBusError("GcpuRegistryMount(backend='mock') requires mock_rows.")
            norm_rows = [[str(cell) for cell in row] for row in mock_rows]
        else:
            args = ["readonly", "read", self._spreadsheet_id, self._a1_range, "--json"]
            if self._value_render_option != "FORMATTED_VALUE":
                args.extend(["--value-render-option", self._value_render_option])
            raw_json = _run_readonly_cli(
                "gsheets",
                args,
                timeout_seconds=self._timeout,
                account=self._account,
            )
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict) and "values" in parsed:
                raw_rows = parsed["values"]
            elif isinstance(parsed, list):
                raw_rows = parsed
            else:
                raw_rows = [[str(parsed)]]
            norm_rows = [[str(cell) for cell in row] for row in raw_rows]

        self._rows: tuple[tuple[str, ...], ...] = tuple(tuple(r) for r in norm_rows)
        payload = canonical_bytes(
            {
                "a1_range": self._a1_range,
                "rows": [list(r) for r in self._rows],
                "spreadsheet_id": self._spreadsheet_id,
                "value_render_option": self._value_render_option,
            }
        )
        if len(payload) > self._max_local_bytes:
            raise AuthorityRefusedError(
                f"GcpuRegistryMount snapshot ({len(payload)} B) exceeds max_local_bytes={self._max_local_bytes}."
            )
        self._payload = payload
        self._snapshot_sha256 = sha256_hex(payload)
        self._peak_local_bytes = len(payload)

    @property
    def space_id(self) -> str:
        return self._space_id

    @property
    def locator(self) -> str:
        return f"gsheets://{self._spreadsheet_id}/{self._a1_range}"

    @property
    def total_bytes(self) -> int:
        return len(self._payload)

    @property
    def rows(self) -> tuple[tuple[str, ...], ...]:
        return self._rows

    @property
    def snapshot_sha256(self) -> str:
        return self._snapshot_sha256

    @property
    def max_local_bytes(self) -> int:
        return self._max_local_bytes

    @property
    def peak_local_bytes(self) -> int:
        return self._peak_local_bytes

    def read_raw_window(self, offset: int, length: int) -> bytes:
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ExternalBusError("GcpuRegistryMount offset must be a non-negative integer.")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ExternalBusError("GcpuRegistryMount length must be a non-negative integer.")
        if length > self._max_local_bytes:
            raise AuthorityRefusedError(
                f"GcpuRegistryMount read length {length} exceeds max_local_bytes={self._max_local_bytes}."
            )
        if offset + length > len(self._payload):
            raise ExternalBusError(
                f"Range [{offset}, {offset + length}) exceeds registry snapshot ({len(self._payload)} B)."
            )
        if length == 0:
            return b""
        return self._payload[offset : offset + length]
