r"""Omnichannel Google Workspace, Calendar, Docs, Sheets & Local I/O (`adapters.fleet_io.workspace_io`).

Implements Stage 12 Pillar 2 — strict, zero-dependency, fail-closed I/O adapters bridging
external Workspace & local surfaces to the Stage 12 `vl.fleet.ContinuousFleetEngine`:

$$
\mathcal{I} = \{\mathcal{I}_{\mathrm{drive}}, \mathcal{I}_{\mathrm{cal}},
  \mathcal{I}_{\mathrm{docs}}, \mathcal{I}_{\mathrm{sheets}},
  \mathcal{I}_{\mathrm{local}}, \mathcal{I}_{\mathrm{gmail}}\}
  : \mathcal{E} \to \mathcal{P}(\mathrm{FleetTask})
$$
$$
\mathcal{S} = \{\mathcal{S}_{\mathrm{gdoc}}, \mathcal{S}_{\mathrm{drive}},
  \mathcal{S}_{\mathrm{local}}\}
  : (\mathrm{Snapshot} \times \mathrm{Receipt}) \to \mathrm{SinkReceipt}
$$

Security invariants:
1. Every external CLI call uses `subprocess.run(..., shell=False)` with an allowlisted
   executable (`gdrive`, `gcalendar`, `gdocs`, `gsheets`, `gmail`).
2. All Drive/Doc/Sheet IDs, Calendar IDs, A1 ranges, and filenames are validated against
   strict full-match regular expressions before any CLI invocation.
3. Destructive Workspace subcommands (`delete`, `delete-doc`, `trash`, `empty-trash`,
   `clear`, `share`, `delete-sheet`, `delete-rows`, `delete-cols`) are statically refused.
4. All reads are bounded in both item count and byte size (`max_items`, `max_bytes`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
from typing import Any

from vl.authority import AuthorityRefusedError
from vl.canonical import canonical_bytes, sha256_hex

DEFAULT_GCPU_FOLDER_ID: str = "1DEsA2l0uwWYNhYAPn5qYo00ZLl3nprRI"
DEFAULT_GCPU_MAILBOX_FOLDER_ID: str = "1XP5BkvVKjnwEq0IBZXS2btZPLlAfdP4s"
DEFAULT_GCPU_REGISTRY_ID: str = "1qIdAqkYiXkjmFMHXjF5kfv26ZVcQYmtvvV8w1xfs0Pg"
DEFAULT_SHEETS_QUEUE_RANGE: str = "Mailbox_Queue!A1:H50"

_WORKSPACE_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{7,127}\Z")
_A1_RANGE_RE = re.compile(
    r"\A(?:'[A-Za-z0-9_ .-]{1,64}'|[A-Za-z0-9_]{1,64})![A-Z]{1,3}[0-9]{1,6}(?::[A-Z]{1,3}[0-9]{1,6})?\Z"
)
_EMAIL_OR_CAL_RE = re.compile(r"\A[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\Z")
_SAFE_FILENAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_ISO_DATE_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2}))?\Z")

_ALLOWED_CLIS: frozenset[str] = frozenset({"gdrive", "gcalendar", "gdocs", "gsheets", "gmail"})
_FORBIDDEN_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "delete",
        "delete-doc",
        "delete-comment",
        "delete-tab",
        "delete-sheet",
        "delete-rows",
        "delete-cols",
        "trash",
        "empty-trash",
        "clear",
        "share",
        "remove-permission",
    }
)
_ALLOWED_MUTATE_SUBCOMMANDS: dict[str, frozenset[str]] = {
    "gdocs": frozenset({"create", "import-md", "write", "append"}),
    "gdrive": frozenset({"upload"}),
}

VALID_SOURCE_CHANNELS: frozenset[str] = frozenset(
    {
        "gdrive_mailbox",
        "gsheets_queue",
        "gcalendar_event",
        "gdocs_directive",
        "gmail_inbox",
        "http_daemon",
        "local_file",
    }
)
VALID_TASK_KINDS: frozenset[str] = frozenset(
    {
        "vlkc_step",
        "sheaf_audit",
        "verilog_synth",
        "gcpu_hop",
        "agent_build",
        "status_sync",
        "custom_directive",
    }
)
DEFAULT_PENDING_STATUSES: frozenset[str] = frozenset({"PENDING", "QUEUED", "OPEN"})

CLIRunner = Callable[[str, Sequence[str], float, str | None], tuple[int, str, str]]


@dataclass(frozen=True)
class _FallbackFleetTask:
    """Duck-typed fallback matching `vl.fleet.FleetTask` when imported before `vl.fleet`."""

    task_id: str
    source_channel: str
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    idempotency_key: str = ""
    priority: int = 50
    created_utc: str = ""


def _make_fleet_task(
    *,
    task_id: str,
    source_channel: str,
    kind: str,
    payload: dict[str, Any],
    idempotency_key: str,
    priority: int = 50,
    created_utc: str = "",
) -> Any:
    """Construct `vl.fleet.FleetTask` when available, otherwise duck-typed `_FallbackFleetTask`."""
    try:
        from vl.fleet import FleetTask  # type: ignore[import-not-found]

        return FleetTask(
            task_id=task_id,
            source_channel=source_channel,
            kind=kind,
            payload=payload,
            idempotency_key=idempotency_key,
            priority=priority,
            created_utc=created_utc,
        )
    except ImportError:
        return _FallbackFleetTask(
            task_id=task_id,
            source_channel=source_channel,
            kind=kind,
            payload=payload,
            idempotency_key=idempotency_key,
            priority=priority,
            created_utc=created_utc,
        )


def validate_workspace_id(resource_id: str, label: str = "resource_id") -> str:
    """Strictly validate a Google Drive/Docs/Sheets resource ID (zero injection)."""
    if type(resource_id) is not str or _WORKSPACE_ID_RE.fullmatch(resource_id) is None:
        raise AuthorityRefusedError(f"Invalid Google Workspace {label}: {resource_id!r}.")
    return resource_id


def validate_a1_range(a1_range: str) -> str:
    """Strictly validate a Google Sheets A1 range."""
    if type(a1_range) is not str or _A1_RANGE_RE.fullmatch(a1_range) is None:
        raise AuthorityRefusedError(f"Invalid Google Sheets A1 range: {a1_range!r}.")
    return a1_range


def validate_calendar_id(calendar_id: str) -> str:
    """Strictly validate a Google Calendar ID (`primary` or email/calendar address)."""
    if type(calendar_id) is not str:
        raise AuthorityRefusedError(f"Invalid calendar_id: {calendar_id!r}.")
    if calendar_id == "primary":
        return calendar_id
    if _EMAIL_OR_CAL_RE.fullmatch(calendar_id) is None:
        raise AuthorityRefusedError(f"Invalid Google Calendar ID: {calendar_id!r}.")
    return calendar_id


def validate_account(account: str | None) -> str | None:
    """Validate optional `AGY_ACCOUNT` email."""
    if account is None:
        return None
    if type(account) is not str or _EMAIL_OR_CAL_RE.fullmatch(account) is None:
        raise AuthorityRefusedError(f"Invalid AGY_ACCOUNT email: {account!r}.")
    return account


def validate_safe_filename(name: str) -> str:
    """Validate a simple filename (no path separators or traversal)."""
    if type(name) is not str or _SAFE_FILENAME_RE.fullmatch(name) is None or ".." in name:
        raise AuthorityRefusedError(f"Invalid filename: {name!r}.")
    return name


def _req_bounded_int(val: Any, label: str, *, lo: int = 1, hi: int = 10_000_000) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise AuthorityRefusedError(f"{label} must be an integer in [{lo}, {hi}], got {val!r}.")
    return val


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _default_cli_runner(
    cli_name: str,
    args: Sequence[str],
    timeout_seconds: float,
    account: str | None,
) -> tuple[int, str, str]:
    """Execute an allowlisted Workspace CLI with `subprocess.run(..., shell=False)`."""
    exe = shutil.which(cli_name)
    if not exe:
        return (127, "", f"CLI {cli_name!r} not found on PATH.")
    env = dict(os.environ)
    if account:
        validate_account(account)
        env["AGY_ACCOUNT"] = account
    proc = subprocess.run(
        [exe, *[str(a) for a in args]],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=float(timeout_seconds),
        shell=False,
        env=env,
    )
    return (proc.returncode, proc.stdout or "", proc.stderr or "")


def run_workspace_cli(
    cli_name: str,
    args: Sequence[str],
    *,
    allow_mutate: bool = False,
    timeout_seconds: float = 25.0,
    account: str | None = None,
    cli_runner: CLIRunner | None = None,
) -> tuple[int, str, str]:
    """Guard and execute a Google Workspace CLI command (`shell=False`, non-destructive)."""
    if cli_name not in _ALLOWED_CLIS:
        raise AuthorityRefusedError(f"Refused CLI executable {cli_name!r}.")
    arg_list = [str(a) for a in args]
    if not arg_list:
        raise AuthorityRefusedError(f"Refused empty argument list for {cli_name!r}.")

    first = arg_list[0]
    if first == "--version":
        pass
    elif first == "readonly":
        if len(arg_list) < 2 or arg_list[1] in _FORBIDDEN_SUBCOMMANDS:
            raise AuthorityRefusedError(f"Refused readonly subcommand: {cli_name} {arg_list!r}.")
    elif first == "mutate":
        if not allow_mutate:
            raise AuthorityRefusedError(f"Refused mutate command on readonly path: {cli_name} {arg_list!r}.")
        if len(arg_list) < 2:
            raise AuthorityRefusedError(f"Missing mutate subcommand for {cli_name!r}.")
        sub = arg_list[1]
        if sub in _FORBIDDEN_SUBCOMMANDS or sub not in _ALLOWED_MUTATE_SUBCOMMANDS.get(cli_name, frozenset()):
            raise AuthorityRefusedError(f"Refused non-allowlisted mutate subcommand: {cli_name} mutate {sub!r}.")
    else:
        raise AuthorityRefusedError(f"Refused non-namespaced CLI command: {cli_name} {arg_list!r}.")

    validate_account(account)
    runner = cli_runner if cli_runner is not None else _default_cli_runner
    return runner(cli_name, arg_list, float(timeout_seconds), account)


def _coerce_priority(val: Any, default: int = 50) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, int):
        return max(0, min(1000, val))
    if isinstance(val, str) and val.strip().isdigit():
        return max(0, min(1000, int(val.strip())))
    return default


def _normalize_task_dict(
    raw: Mapping[str, Any],
    *,
    source_channel: str,
    default_task_id: str,
    default_idempotency_key: str,
    fallback_created_utc: str = "",
) -> Any | None:
    """Convert a parsed dict into a `FleetTask`, returning None if structurally invalid."""
    if source_channel not in VALID_SOURCE_CHANNELS:
        return None
    kind = str(raw.get("kind") or "custom_directive").strip()
    if kind not in VALID_TASK_KINDS:
        return None
    task_id = str(raw.get("task_id") or raw.get("id") or default_task_id).strip()
    if not task_id:
        return None
    payload_raw = raw.get("payload", {})
    if isinstance(payload_raw, str):
        try:
            payload_parsed = json.loads(payload_raw)
            payload: dict[str, Any] = payload_parsed if isinstance(payload_parsed, dict) else {"value": payload_parsed}
        except json.JSONDecodeError:
            payload = {"raw": payload_raw}
    elif isinstance(payload_raw, Mapping):
        payload = dict(payload_raw)
    else:
        payload = {"value": payload_raw}

    idem = str(raw.get("idempotency_key") or default_idempotency_key).strip()
    if not idem:
        idem = sha256_hex(f"{source_channel}:{task_id}:{kind}".encode("utf-8"))[:32]
    priority = _coerce_priority(raw.get("priority"), 50)
    created_utc = str(raw.get("created_utc") or fallback_created_utc or "").strip()

    return _make_fleet_task(
        task_id=task_id,
        source_channel=source_channel,
        kind=kind,
        payload=payload,
        idempotency_key=idem,
        priority=priority,
        created_utc=created_utc,
    )


def _decode_vl1_text(text: str) -> dict[str, Any] | None:
    """Decode a `VL1:...` capsule into a task dict when possible."""
    stripped = text.strip()
    if not stripped.startswith("VL1:"):
        return None
    try:
        from adapters.gcpu_workspace.vl1_codec import decode_vl1_capsule

        decoded = decode_vl1_capsule(stripped)
        if isinstance(decoded, Mapping):
            payload = decoded.get("payload")
            if isinstance(payload, Mapping) and ("kind" in payload or "task_id" in payload):
                return dict(payload)
            return {
                "kind": "vlkc_step",
                "task_id": f"vl1-{str(decoded.get('digest', ''))[:12] or 'capsule'}",
                "payload": {"vl1_capsule": stripped, "decoded": dict(decoded)},
            }
    except Exception:
        pass
    # Fallback: treat raw VL1 string as a vlkc_step task capsule
    digest = sha256_hex(stripped.encode("utf-8"))[:16]
    return {
        "kind": "vlkc_step",
        "task_id": f"vl1-{digest}",
        "idempotency_key": f"vl1:{digest}",
        "payload": {"vl1_capsule": stripped},
    }


def _parse_kv_directive(body: str) -> dict[str, Any]:
    """Parse `kind=status_sync id=foo priority=10 payload={...}` or raw JSON."""
    s = body.strip()
    if not s:
        return {}
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Extract trailing `payload={...}` if present so JSON braces aren't split by shlex
    out: dict[str, Any] = {}
    payload_match = re.search(r"\bpayload=(\{.*\})\s*\Z", s)
    if payload_match:
        try:
            out["payload"] = json.loads(payload_match.group(1))
            s = s[: payload_match.start()].strip()
        except json.JSONDecodeError:
            pass
    try:
        tokens = shlex.split(s)
    except ValueError:
        tokens = s.split()
    free_words: list[str] = []
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            k = k.strip().lower()
            v = v.strip()
            if k in ("id", "task_id"):
                out["task_id"] = v
            elif k == "kind":
                out["kind"] = v
            elif k == "priority":
                out["priority"] = _coerce_priority(v, 50)
            elif k in ("key", "idempotency_key"):
                out["idempotency_key"] = v
            elif k == "payload":
                try:
                    out["payload"] = json.loads(v)
                except json.JSONDecodeError:
                    out["payload"] = {"raw": v}
            else:
                out.setdefault("payload", {})
                if isinstance(out["payload"], dict):
                    out["payload"][k] = v
        else:
            free_words.append(tok)
    if free_words:
        out.setdefault("payload", {})
        if isinstance(out["payload"], dict):
            out["payload"]["directive"] = " ".join(free_words)
    return out


def parse_vl_task_directives(
    text: str,
    *,
    source_channel: str,
    default_prefix: str = "task",
    fallback_created_utc: str = "",
) -> list[Any]:
    """Extract `[VL-TASK]` directives from text, skipping fenced code blocks, syntax-help sections, and comments."""
    if not text:
        return []
    tasks: list[Any] = []
    in_fence = False
    in_syntax_help = False
    for idx, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if line.startswith("```") or line.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence or not line or line.startswith("<!--"):
            continue

        # Track headings so the status board's "How to Submit Tasks" syntax help never self-triggers.
        heading_match = re.match(r"\A#{1,6}\s+(.*)\Z", line)
        if heading_match:
            heading_lower = heading_match.group(1).strip().lower()
            in_syntax_help = ("how to submit tasks" in heading_lower) or ("submission syntax" in heading_lower)
            continue
        if line.lower().startswith("how to submit tasks"):
            in_syntax_help = True
            continue
        if line.lower().startswith("active directives"):
            in_syntax_help = False
            continue
        if in_syntax_help:
            continue

        # Strip optional markdown bullet prefix, then require directive to start with `[VL-TASK`
        candidate = re.sub(r"\A(?:[-*+]\s+)", "", line)
        m = re.match(r"\A\[VL-TASK(?:\s+([^\]]+))?\]\s*(.*)\Z", candidate)
        if not m:
            continue
        bracket_args = (m.group(1) or "").strip()
        trailing = (m.group(2) or "").strip()
        combined = f"{bracket_args} {trailing}".strip() if bracket_args else trailing
        parsed = _parse_kv_directive(combined)
        if not parsed:
            parsed = {"kind": "status_sync", "payload": {"raw": candidate}}

        line_hash = sha256_hex(f"{source_channel}:{default_prefix}:{candidate}".encode("utf-8"))[:16]
        task = _normalize_task_dict(
            parsed,
            source_channel=source_channel,
            default_task_id=f"{default_prefix}-{idx}-{line_hash[:8]}",
            default_idempotency_key=f"{source_channel}:{default_prefix}:{line_hash}",
            fallback_created_utc=fallback_created_utc,
        )
        if task is not None:
            tasks.append(task)
    return tasks


# ---------------------------------------------------------------------------
# Ingress Adapters (TaskIngressAdapter)
# ---------------------------------------------------------------------------


class DriveMailboxIngress:
    """Scans `/G-CPU/00_mailboxes/` for `fleet_task_*.json` or `VL1:` task capsules."""

    channel_name: str = "gdrive_mailbox"

    def __init__(
        self,
        folder_id: str = DEFAULT_GCPU_MAILBOX_FOLDER_ID,
        *,
        max_items: int = 50,
        max_file_bytes: int = 262_144,
        timeout_seconds: float = 25.0,
        account: str | None = None,
        cli_runner: CLIRunner | None = None,
        file_downloader: Callable[[str, int], bytes] | None = None,
    ) -> None:
        self._folder_id = validate_workspace_id(folder_id, "folder_id")
        self._max_items = _req_bounded_int(max_items, "max_items", lo=1, hi=200)
        self._max_file_bytes = _req_bounded_int(max_file_bytes, "max_file_bytes", lo=256, hi=4_194_304)
        self._timeout = float(timeout_seconds)
        self._account = validate_account(account)
        self._cli_runner = cli_runner
        self._file_downloader = file_downloader
        self.last_scan_summary: dict[str, Any] = {}

    @property
    def folder_id(self) -> str:
        return self._folder_id

    def _download_bounded(self, file_id: str) -> bytes:
        validate_workspace_id(file_id, "file_id")
        if self._file_downloader is not None:
            data = bytes(self._file_downloader(file_id, self._max_file_bytes))
            if len(data) > self._max_file_bytes:
                raise AuthorityRefusedError(f"Drive file {file_id} exceeds max_file_bytes={self._max_file_bytes}.")
            return data
        with tempfile.TemporaryDirectory(prefix="vl_fleet_drive_") as tmpdir:
            out_path = Path(tmpdir) / f"{file_id}.bin"
            rc, _out, err = run_workspace_cli(
                "gdrive",
                ["readonly", "download", file_id, "--out", str(out_path)],
                allow_mutate=False,
                timeout_seconds=self._timeout,
                account=self._account,
                cli_runner=self._cli_runner,
            )
            if rc != 0 or not out_path.exists():
                raise RuntimeError(f"gdrive download failed for {file_id}: {err.strip()}")
            size = out_path.stat().st_size
            if size > self._max_file_bytes:
                raise AuthorityRefusedError(f"Drive file {file_id} size {size} exceeds max_file_bytes={self._max_file_bytes}.")
            return out_path.read_bytes()

    def poll(self) -> list[Any]:
        rc, stdout, stderr = run_workspace_cli(
            "gdrive",
            ["readonly", "ls", self._folder_id, "--max", str(self._max_items), "--json"],
            allow_mutate=False,
            timeout_seconds=self._timeout,
            account=self._account,
            cli_runner=self._cli_runner,
        )
        if rc != 0:
            self.last_scan_summary = {"status": "error", "error": stderr.strip()}
            return []
        try:
            entries = json.loads(stdout)
        except json.JSONDecodeError:
            self.last_scan_summary = {"status": "error", "error": "invalid json from gdrive ls"}
            return []
        if not isinstance(entries, list):
            return []

        tasks: list[Any] = []
        matched_files = 0
        for item in entries:
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("name") or "")
            file_id = str(item.get("id") or "")
            if not file_id or _WORKSPACE_ID_RE.fullmatch(file_id) is None:
                continue
            is_json_task = name.startswith("fleet_task_") and name.endswith(".json")
            is_vl1_task = (
                name.startswith("fleet_task_") and (name.endswith(".vl1") or name.endswith(".txt"))
            ) or name.startswith("VL1:")
            if not (is_json_task or is_vl1_task):
                continue
            size_raw = item.get("size")
            if size_raw is not None:
                try:
                    if int(size_raw) > self._max_file_bytes:
                        continue
                except (TypeError, ValueError):
                    pass

            matched_files += 1
            modified = str(item.get("modifiedTime") or "")
            try:
                raw_bytes = self._download_bounded(file_id)
            except Exception:
                continue
            text = raw_bytes.decode("utf-8", errors="replace").strip()
            if not text:
                continue

            if text.startswith("VL1:"):
                parsed = _decode_vl1_text(text)
                if parsed:
                    t = _normalize_task_dict(
                        parsed,
                        source_channel=self.channel_name,
                        default_task_id=f"drive-{file_id[:12]}",
                        default_idempotency_key=f"gdrive:{file_id}:{sha256_hex(raw_bytes)[:16]}",
                        fallback_created_utc=modified,
                    )
                    if t is not None:
                        tasks.append(t)
                continue

            try:
                doc = json.loads(text)
            except json.JSONDecodeError:
                continue
            records = doc if isinstance(doc, list) else [doc]
            for idx, rec in enumerate(records):
                if not isinstance(rec, Mapping):
                    continue
                t = _normalize_task_dict(
                    rec,
                    source_channel=self.channel_name,
                    default_task_id=f"drive-{file_id[:12]}-{idx}",
                    default_idempotency_key=f"gdrive:{file_id}:{idx}:{sha256_hex(raw_bytes)[:16]}",
                    fallback_created_utc=modified,
                )
                if t is not None:
                    tasks.append(t)

        self.last_scan_summary = {
            "status": "ok",
            "folder_id": self._folder_id,
            "entries_scanned": len(entries),
            "matched_task_files": matched_files,
            "tasks_emitted": len(tasks),
        }
        return tasks


class CalendarScheduleIngress:
    """Reads upcoming/active `[VL-TASK]` events from Google Calendar (`gcalendar readonly events`)."""

    channel_name: str = "gcalendar_event"

    def __init__(
        self,
        *,
        calendar_id: str = "primary",
        max_events: int = 25,
        start_iso: str | None = None,
        end_iso: str | None = None,
        timeout_seconds: float = 25.0,
        account: str | None = None,
        cli_runner: CLIRunner | None = None,
    ) -> None:
        self._calendar_id = validate_calendar_id(calendar_id)
        self._max_events = _req_bounded_int(max_events, "max_events", lo=1, hi=100)
        if start_iso is not None and _ISO_DATE_RE.fullmatch(start_iso) is None:
            raise AuthorityRefusedError(f"Invalid start_iso: {start_iso!r}.")
        if end_iso is not None and _ISO_DATE_RE.fullmatch(end_iso) is None:
            raise AuthorityRefusedError(f"Invalid end_iso: {end_iso!r}.")
        self._start_iso = start_iso
        self._end_iso = end_iso
        self._timeout = float(timeout_seconds)
        self._account = validate_account(account)
        self._cli_runner = cli_runner
        self.last_scan_summary: dict[str, Any] = {}

    def poll(self) -> list[Any]:
        args: list[str] = ["readonly", "events", "--max", str(self._max_events), "--json"]
        if self._calendar_id != "primary":
            args.extend(["--calendar", self._calendar_id])
        if self._start_iso:
            args.extend(["--start", self._start_iso])
        if self._end_iso:
            args.extend(["--end", self._end_iso])

        rc, stdout, stderr = run_workspace_cli(
            "gcalendar",
            args,
            allow_mutate=False,
            timeout_seconds=self._timeout,
            account=self._account,
            cli_runner=self._cli_runner,
        )
        if rc != 0:
            self.last_scan_summary = {"status": "error", "error": stderr.strip()}
            return []
        try:
            events = json.loads(stdout)
        except json.JSONDecodeError:
            self.last_scan_summary = {"status": "error", "error": "invalid json from gcalendar"}
            return []
        if not isinstance(events, list):
            return []

        tasks: list[Any] = []
        matched_events = 0
        for ev in events:
            if not isinstance(ev, Mapping):
                continue
            if str(ev.get("status") or "").lower() == "cancelled":
                continue
            ev_id = str(ev.get("id") or "").strip()
            summary = str(ev.get("summary") or "")
            desc = str(ev.get("description") or "")
            updated = str(ev.get("updated") or ev.get("created") or "")
            combined_text = f"{summary}\n{desc}"
            if "[VL-TASK" not in combined_text:
                continue
            matched_events += 1
            parsed_tasks = parse_vl_task_directives(
                combined_text,
                source_channel=self.channel_name,
                default_prefix=f"gcal-{ev_id[:16] or 'ev'}",
                fallback_created_utc=updated,
            )
            for idx, task in enumerate(parsed_tasks):
                # Enrich payload with event metadata while preserving idempotency
                payload = dict(task.payload)
                payload.setdefault("calendar_event_id", ev_id)
                payload.setdefault("calendar_summary", summary)
                if ev.get("htmlLink"):
                    payload.setdefault("calendar_link", str(ev["htmlLink"]))
                idem = f"gcal:{ev_id}:{updated}:{idx}" if ev_id else task.idempotency_key
                tasks.append(
                    _make_fleet_task(
                        task_id=task.task_id,
                        source_channel=self.channel_name,
                        kind=task.kind,
                        payload=payload,
                        idempotency_key=idem,
                        priority=task.priority,
                        created_utc=task.created_utc or updated,
                    )
                )

        self.last_scan_summary = {
            "status": "ok",
            "calendar_id": self._calendar_id,
            "events_scanned": len(events),
            "matched_events": matched_events,
            "tasks_emitted": len(tasks),
        }
        return tasks


class DocsDirectiveIngress:
    """Reads structured `[VL-TASK]` directives from a live Google Doc control board."""

    channel_name: str = "gdocs_directive"

    def __init__(
        self,
        doc_id: str,
        *,
        max_bytes: int = 524_288,
        timeout_seconds: float = 25.0,
        account: str | None = None,
        cli_runner: CLIRunner | None = None,
    ) -> None:
        self._doc_id = validate_workspace_id(doc_id, "doc_id")
        self._max_bytes = _req_bounded_int(max_bytes, "max_bytes", lo=256, hi=4_194_304)
        self._timeout = float(timeout_seconds)
        self._account = validate_account(account)
        self._cli_runner = cli_runner
        self.last_scan_summary: dict[str, Any] = {}

    @property
    def doc_id(self) -> str:
        return self._doc_id

    def poll(self) -> list[Any]:
        rc, stdout, stderr = run_workspace_cli(
            "gdocs",
            ["readonly", "read", self._doc_id, "--comments=false"],
            allow_mutate=False,
            timeout_seconds=self._timeout,
            account=self._account,
            cli_runner=self._cli_runner,
        )
        if rc != 0:
            self.last_scan_summary = {"status": "error", "error": stderr.strip()}
            return []
        raw_bytes = stdout.encode("utf-8", errors="replace")
        if len(raw_bytes) > self._max_bytes:
            stdout = raw_bytes[: self._max_bytes].decode("utf-8", errors="ignore")
        tasks = parse_vl_task_directives(
            stdout,
            source_channel=self.channel_name,
            default_prefix=f"gdoc-{self._doc_id[:10]}",
        )
        self.last_scan_summary = {
            "status": "ok",
            "doc_id": self._doc_id,
            "bytes_read": min(len(raw_bytes), self._max_bytes),
            "tasks_emitted": len(tasks),
        }
        return tasks


class SheetsQueueIngress:
    """Reads pending task rows from a Google Sheet tab (`gsheets readonly read`)."""

    channel_name: str = "gsheets_queue"

    def __init__(
        self,
        spreadsheet_id: str = DEFAULT_GCPU_REGISTRY_ID,
        a1_range: str = DEFAULT_SHEETS_QUEUE_RANGE,
        *,
        pending_statuses: frozenset[str] = DEFAULT_PENDING_STATUSES,
        timeout_seconds: float = 25.0,
        account: str | None = None,
        cli_runner: CLIRunner | None = None,
    ) -> None:
        self._spreadsheet_id = validate_workspace_id(spreadsheet_id, "spreadsheet_id")
        self._a1_range = validate_a1_range(a1_range)
        self._pending_statuses = frozenset(s.upper() for s in pending_statuses)
        self._timeout = float(timeout_seconds)
        self._account = validate_account(account)
        self._cli_runner = cli_runner
        self.last_scan_summary: dict[str, Any] = {}

    @property
    def spreadsheet_id(self) -> str:
        return self._spreadsheet_id

    @property
    def a1_range(self) -> str:
        return self._a1_range

    def poll(self) -> list[Any]:
        rc, stdout, stderr = run_workspace_cli(
            "gsheets",
            ["readonly", "read", self._spreadsheet_id, self._a1_range, "--json"],
            allow_mutate=False,
            timeout_seconds=self._timeout,
            account=self._account,
            cli_runner=self._cli_runner,
        )
        if rc != 0:
            self.last_scan_summary = {"status": "error", "error": stderr.strip()}
            return []
        try:
            rows = json.loads(stdout)
        except json.JSONDecodeError:
            self.last_scan_summary = {"status": "error", "error": "invalid json from gsheets"}
            return []
        if not isinstance(rows, list):
            return []

        header_idx: int | None = None
        headers: list[str] = []
        for idx, row in enumerate(rows):
            if not isinstance(row, list):
                continue
            norm = [str(c).strip().lower() for c in row]
            if ("task_id" in norm and "kind" in norm) or ("message_id" in norm and "stage" in norm):
                header_idx = idx
                headers = norm
                break

        tasks: list[Any] = []
        if header_idx is not None:
            for r_idx, row in enumerate(rows[header_idx + 1 :], start=header_idx + 2):
                if not isinstance(row, list) or not any(str(c).strip() for c in row):
                    continue
                rec = {headers[i]: (str(row[i]).strip() if i < len(row) else "") for i in range(len(headers))}
                status_val = (rec.get("status") or rec.get("stage") or "").upper()
                if status_val not in self._pending_statuses:
                    continue

                if "task_id" in rec:
                    raw_task: dict[str, Any] = {
                        "task_id": rec.get("task_id") or f"sheet-row-{r_idx}",
                        "kind": rec.get("kind") or "custom_directive",
                        "payload": rec.get("payload") or {},
                        "priority": rec.get("priority") or 50,
                        "idempotency_key": rec.get("idempotency_key")
                        or f"gsheets:{self._spreadsheet_id}:{self._a1_range}:row{r_idx}:{rec.get('task_id')}",
                        "created_utc": rec.get("created_utc") or "",
                    }
                else:
                    msg_id = rec.get("message_id") or f"msg-row-{r_idx}"
                    raw_task = {
                        "task_id": msg_id,
                        "kind": "gcpu_hop" if rec.get("drive_path") else "custom_directive",
                        "payload": {
                            "channel": rec.get("channel", ""),
                            "sequence": rec.get("sequence", ""),
                            "sender": rec.get("sender", ""),
                            "receiver": rec.get("receiver", ""),
                            "payload_digest": rec.get("payload_digest", ""),
                            "drive_path": rec.get("drive_path", ""),
                        },
                        "idempotency_key": f"gsheets:{self._spreadsheet_id}:msg:{msg_id}:{rec.get('payload_digest', '')}",
                    }
                task = _normalize_task_dict(
                    raw_task,
                    source_channel=self.channel_name,
                    default_task_id=f"sheet-row-{r_idx}",
                    default_idempotency_key=f"gsheets:{self._spreadsheet_id}:row{r_idx}",
                )
                if task is not None:
                    tasks.append(task)

        self.last_scan_summary = {
            "status": "ok",
            "spreadsheet_id": self._spreadsheet_id,
            "a1_range": self._a1_range,
            "rows_scanned": len(rows),
            "tasks_emitted": len(tasks),
        }
        return tasks


class LocalQueueIngress:
    """Reads JSON / JSONL task drops from a local directory (bounded & deterministic)."""

    channel_name: str = "local_file"

    def __init__(
        self,
        queue_dir: str | Path,
        *,
        max_files: int = 100,
        max_file_bytes: int = 262_144,
    ) -> None:
        self._queue_dir = Path(queue_dir)
        self._max_files = _req_bounded_int(max_files, "max_files", lo=1, hi=1000)
        self._max_file_bytes = _req_bounded_int(max_file_bytes, "max_file_bytes", lo=256, hi=4_194_304)
        self.last_scan_summary: dict[str, Any] = {}

    @property
    def queue_dir(self) -> Path:
        return self._queue_dir

    def poll(self) -> list[Any]:
        if not self._queue_dir.exists() or not self._queue_dir.is_dir():
            self.last_scan_summary = {"status": "empty", "files_scanned": 0, "tasks_emitted": 0}
            return []

        files = sorted(
            (p for p in self._queue_dir.iterdir() if p.is_file() and p.suffix.lower() in (".json", ".jsonl")),
            key=lambda p: p.name,
        )[: self._max_files]

        tasks: list[Any] = []
        for path in files:
            try:
                if path.stat().st_size > self._max_file_bytes:
                    continue
                raw_bytes = path.read_bytes()
            except OSError:
                continue
            file_hash = sha256_hex(raw_bytes)[:16]
            text = raw_bytes.decode("utf-8", errors="replace").strip()
            if not text:
                continue

            if path.suffix.lower() == ".jsonl":
                for line_no, line in enumerate(text.splitlines(), start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, Mapping):
                        continue
                    t = _normalize_task_dict(
                        obj,
                        source_channel=self.channel_name,
                        default_task_id=f"local-{path.stem}-{line_no}",
                        default_idempotency_key=f"local:{path.name}:{line_no}:{sha256_hex(line.encode('utf-8'))[:16]}",
                    )
                    if t is not None:
                        tasks.append(t)
            else:
                try:
                    doc = json.loads(text)
                except json.JSONDecodeError:
                    continue
                records = doc if isinstance(doc, list) else [doc]
                for idx, rec in enumerate(records):
                    if not isinstance(rec, Mapping):
                        continue
                    t = _normalize_task_dict(
                        rec,
                        source_channel=self.channel_name,
                        default_task_id=f"local-{path.stem}-{idx}",
                        default_idempotency_key=f"local:{path.name}:{idx}:{file_hash}",
                    )
                    if t is not None:
                        tasks.append(t)

        self.last_scan_summary = {
            "status": "ok",
            "queue_dir": str(self._queue_dir),
            "files_scanned": len(files),
            "tasks_emitted": len(tasks),
        }
        return tasks


class GmailIngress:
    """Plug-and-play Gmail ingress adapter; cleanly reports `auth_required` when unsigned."""

    channel_name: str = "gmail_inbox"

    def __init__(
        self,
        *,
        query: str = "[VL-TASK]",
        max_messages: int = 20,
        timeout_seconds: float = 15.0,
        account: str | None = None,
        cli_runner: CLIRunner | None = None,
    ) -> None:
        self._query = str(query).strip() or "[VL-TASK]"
        self._max_messages = _req_bounded_int(max_messages, "max_messages", lo=1, hi=100)
        self._timeout = float(timeout_seconds)
        self._account = validate_account(account)
        self._cli_runner = cli_runner
        self.last_status: dict[str, Any] = {"available": False, "auth_required": False}

    def check_availability(self) -> dict[str, Any]:
        rc, stdout, stderr = run_workspace_cli(
            "gmail",
            ["--version"],
            allow_mutate=False,
            timeout_seconds=self._timeout,
            account=self._account,
            cli_runner=self._cli_runner,
        )
        combined = f"{stdout}\n{stderr}".strip()
        lower = combined.lower()
        if rc == 0:
            status = {
                "available": True,
                "auth_required": False,
                "provider": "gmail",
                "version": combined.splitlines()[0] if combined else "ok",
            }
        elif "needs authentication" in lower or "not signed in" in lower or "no credentials" in lower:
            status = {
                "available": False,
                "auth_required": True,
                "provider": "gmail",
                "message": "gmail plugin not signed in; connect Gmail in Plugins Manager to activate inbox ingress.",
            }
        else:
            status = {
                "available": False,
                "auth_required": False,
                "provider": "gmail",
                "message": combined or f"gmail unavailable (rc={rc})",
            }
        self.last_status = status
        return dict(status)

    def poll(self) -> list[Any]:
        status = self.check_availability()
        if not status.get("available"):
            return []
        rc, stdout, stderr = run_workspace_cli(
            "gmail",
            ["readonly", "list", "--query", self._query, "--max", str(self._max_messages), "--json"],
            allow_mutate=False,
            timeout_seconds=self._timeout,
            account=self._account,
            cli_runner=self._cli_runner,
        )
        if rc != 0:
            self.last_status = {
                "available": False,
                "auth_required": "needs authentication" in (stdout + stderr).lower(),
                "provider": "gmail",
                "message": (stderr or stdout).strip(),
            }
            return []
        try:
            messages = json.loads(stdout)
        except json.JSONDecodeError:
            return []
        if not isinstance(messages, list):
            return []
        tasks: list[Any] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            msg_id = str(msg.get("id") or "")
            subject = str(msg.get("subject") or "")
            snippet = str(msg.get("snippet") or msg.get("body") or "")
            tasks.extend(
                parse_vl_task_directives(
                    f"{subject}\n{snippet}",
                    source_channel=self.channel_name,
                    default_prefix=f"gmail-{msg_id[:12] or 'msg'}",
                )
            )
        return tasks


# ---------------------------------------------------------------------------
# Egress / Live Status Sinks (StatusEgressSink)
# ---------------------------------------------------------------------------


def render_fleet_status_markdown(
    snapshot: Mapping[str, Any],
    receipt: Mapping[str, Any],
    *,
    generated_utc: str | None = None,
    channel_diagnostics: Mapping[str, Any] | None = None,
) -> str:
    """Render deterministic Markdown for the live Google Doc & local FLEET_STATUS.md board."""
    ts = generated_utc or _utc_now_iso()
    fleet_id = str(snapshot.get("fleet_id") or receipt.get("fleet_id") or "vl-fleet")
    tick_seq = receipt.get("tick_seq", snapshot.get("tick_seq", 0))
    wal_entries = receipt.get("wal_entry_count", snapshot.get("wal_entry_count", 0))
    wal_head = str(receipt.get("wal_head_digest") or snapshot.get("wal_head_digest") or "")
    receipt_digest = str(receipt.get("receipt_digest") or snapshot.get("last_receipt_digest") or "")
    source_channels = receipt.get("source_channels", snapshot.get("source_channels", []))
    sink_channels = receipt.get("sink_channels", snapshot.get("sink_channels", []))
    task_results = receipt.get("task_results", [])

    lines: list[str] = [
        "# VL-E Continuous Fleet — Live Status & I/O Board",
        "",
        "## Fleet Heartbeat",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Fleet ID | `{fleet_id}` |",
        f"| Updated (UTC) | `{ts}` |",
        f"| Tick Sequence | `{tick_seq}` |",
        f"| WAL Entry Count | `{wal_entries}` |",
        f"| WAL Head Digest | `{wal_head}` |",
        f"| Receipt Digest (`vl.fleet-dispatch.v1`) | `{receipt_digest}` |",
        f"| Source Channels | `{', '.join(str(c) for c in source_channels) or 'none'}` |",
        f"| Sink Channels | `{', '.join(str(c) for c in sink_channels) or 'none'}` |",
        f"| Tasks (Ingested / Executed / Deduplicated / Refused) | `{receipt.get('tasks_ingested', 0)} / {receipt.get('tasks_executed', 0)} / {receipt.get('tasks_deduplicated', 0)} / {receipt.get('tasks_refused', 0)}` |",
        "",
        "## Task Results",
        "",
    ]

    if task_results:
        lines.extend(
            [
                "| Task ID | Channel | Kind | Status | Output Digest |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for tr in task_results:
            if not isinstance(tr, Mapping):
                continue
            lines.append(
                f"| `{tr.get('task_id', '')}` | `{tr.get('source_channel', '')}` | `{tr.get('kind', '')}` | **{tr.get('status', '')}** | `{str(tr.get('output_digest', ''))[:16]}...` |"
            )
    else:
        lines.append("_No tasks processed in this tick._")

    if channel_diagnostics:
        lines.extend(
            [
                "",
                "## Channel Diagnostics",
                "",
                "```json",
                json.dumps(dict(channel_diagnostics), indent=2, sort_keys=True),
                "```",
            ]
        )

    lines.extend(
        [
            "",
            "## Canonical Receipt (`vl.fleet-dispatch.v1`)",
            "",
            "```json",
            json.dumps(dict(receipt), indent=2, sort_keys=True),
            "```",
            "",
            "## How to Submit Tasks (`[VL-TASK]` Syntax)",
            "",
            "Paste a directive line under **Active Directives** below (or in a Google Calendar event title/description) using either key-value or JSON syntax:",
            "",
            "```text",
            "EXAMPLE: [VL-TASK] kind=status_sync id=sync-check-1 priority=10",
            "EXAMPLE: [VL-TASK] kind=sheaf_audit id=audit-1 priority=20 payload={\"mode\":\"summary\"}",
            "EXAMPLE: [VL-TASK] {\"task_id\":\"step-1\",\"kind\":\"vlkc_step\",\"priority\":30,\"payload\":{\"program\":\"noop\"}}",
            "```",
            "",
            "## Active Directives",
            "",
            "_Add live `[VL-TASK]` lines below this line for pickup on the next fleet tick._",
            "",
        ]
    )
    return "\n".join(lines)


def create_fleet_status_doc(
    title: str = "VL-E Continuous Fleet — Live Status & I/O Board",
    *,
    folder_id: str = DEFAULT_GCPU_FOLDER_ID,
    timeout_seconds: float = 30.0,
    account: str | None = None,
    cli_runner: CLIRunner | None = None,
) -> tuple[str, str]:
    """Create ONE new Google Doc inside `folder_id` and return `(doc_id, doc_url)`."""
    validate_workspace_id(folder_id, "folder_id")
    clean_title = str(title).strip()
    if not clean_title or len(clean_title) > 200:
        raise AuthorityRefusedError(f"Invalid Google Doc title: {title!r}.")
    rc, stdout, stderr = run_workspace_cli(
        "gdocs",
        ["mutate", "create", "--title", clean_title, "--folder", folder_id, "--json"],
        allow_mutate=True,
        timeout_seconds=timeout_seconds,
        account=account,
        cli_runner=cli_runner,
    )
    if rc != 0:
        raise RuntimeError(f"gdocs mutate create failed (rc={rc}): {(stderr or stdout).strip()}")

    doc_id = ""
    doc_url = ""
    try:
        parsed = json.loads(stdout)
        if isinstance(parsed, Mapping):
            doc_id = str(parsed.get("documentId") or parsed.get("id") or "")
            doc_url = str(parsed.get("url") or parsed.get("link") or "")
    except json.JSONDecodeError:
        pass
    if not doc_id:
        m = re.search(r"/document/d/([A-Za-z0-9_-]{8,128})", stdout)
        if m:
            doc_id = m.group(1)
    validate_workspace_id(doc_id, "created_doc_id")
    if not doc_url:
        doc_url = f"https://docs.google.com/document/d/{doc_id}/edit"
    return (doc_id, doc_url)


class GoogleDocStatusSink:
    """Updates a live Google Doc status dashboard (`gdocs mutate import-md --update` or `write`)."""

    sink_name: str = "gdocs_status_board"

    def __init__(
        self,
        doc_id: str,
        *,
        mode: str = "import-md",
        timeout_seconds: float = 40.0,
        account: str | None = None,
        cli_runner: CLIRunner | None = None,
        channel_diagnostics_fn: Callable[[], Mapping[str, Any]] | None = None,
    ) -> None:
        self._doc_id = validate_workspace_id(doc_id, "doc_id")
        if mode not in ("import-md", "write"):
            raise AuthorityRefusedError(f"Unsupported GoogleDocStatusSink mode: {mode!r}.")
        self._mode = mode
        self._timeout = float(timeout_seconds)
        self._account = validate_account(account)
        self._cli_runner = cli_runner
        self._channel_diagnostics_fn = channel_diagnostics_fn

    @property
    def doc_id(self) -> str:
        return self._doc_id

    @property
    def doc_url(self) -> str:
        return f"https://docs.google.com/document/d/{self._doc_id}/edit"

    def publish(self, snapshot: Mapping[str, Any], receipt: Mapping[str, Any]) -> dict[str, Any]:
        diag = self._channel_diagnostics_fn() if self._channel_diagnostics_fn is not None else None
        md = render_fleet_status_markdown(snapshot, receipt, channel_diagnostics=diag)
        content_sha = sha256_hex(md.encode("utf-8"))

        with tempfile.TemporaryDirectory(prefix="vl_fleet_gdoc_") as tmpdir:
            md_path = Path(tmpdir) / "fleet_status_board.md"
            md_path.write_text(md, encoding="utf-8")
            if self._mode == "import-md":
                args = [
                    "mutate",
                    "import-md",
                    str(md_path),
                    "--update",
                    self._doc_id,
                    "--auto-fit-tables",
                    "--render-diagrams=false",
                    "--render-math=false",
                ]
            else:
                args = ["mutate", "write", self._doc_id, "--file", str(md_path), "--clear"]

            rc, _stdout, _stderr = run_workspace_cli(
                "gdocs",
                args,
                allow_mutate=True,
                timeout_seconds=self._timeout,
                account=self._account,
                cli_runner=self._cli_runner,
            )

        return {
            "sink_channel": self.sink_name,
            "target_ref": self.doc_url,
            "status": "SYNCED" if rc == 0 else "FAILED",
            "content_sha256": content_sha,
        }


class DriveReceiptSink:
    """Uploads canonical `vl.fleet-dispatch.v1` receipts non-destructively into `/G-CPU/00_mailboxes/`."""

    sink_name: str = "gdrive_receipt"

    def __init__(
        self,
        folder_id: str = DEFAULT_GCPU_MAILBOX_FOLDER_ID,
        *,
        filename_prefix: str = "vl_fleet_dispatch",
        timeout_seconds: float = 30.0,
        account: str | None = None,
        cli_runner: CLIRunner | None = None,
    ) -> None:
        self._folder_id = validate_workspace_id(folder_id, "folder_id")
        self._prefix = validate_safe_filename(filename_prefix)
        self._timeout = float(timeout_seconds)
        self._account = validate_account(account)
        self._cli_runner = cli_runner

    @property
    def folder_id(self) -> str:
        return self._folder_id

    def publish(self, snapshot: Mapping[str, Any], receipt: Mapping[str, Any]) -> dict[str, Any]:
        payload_bytes = canonical_bytes(dict(receipt))
        content_sha = sha256_hex(payload_bytes)
        tick_seq = int(receipt.get("tick_seq", snapshot.get("tick_seq", 0)) or 0)
        digest_prefix = str(receipt.get("receipt_digest") or content_sha)[:12]
        filename = validate_safe_filename(f"{self._prefix}_tick{tick_seq:04d}_{digest_prefix}.json")

        with tempfile.TemporaryDirectory(prefix="vl_fleet_drive_up_") as tmpdir:
            file_path = Path(tmpdir) / filename
            file_path.write_bytes(payload_bytes)
            rc, stdout, _stderr = run_workspace_cli(
                "gdrive",
                ["mutate", "upload", str(file_path), "--parent", self._folder_id, "--mime-type", "application/json"],
                allow_mutate=True,
                timeout_seconds=self._timeout,
                account=self._account,
                cli_runner=self._cli_runner,
            )

        target_ref = f"gdrive://{self._folder_id}/{filename}"
        m = re.search(r"\b([A-Za-z0-9_-]{20,64})\b", stdout)
        if rc == 0 and m:
            target_ref = f"https://drive.google.com/file/d/{m.group(1)}/view"

        return {
            "sink_channel": self.sink_name,
            "target_ref": target_ref,
            "status": "SYNCED" if rc == 0 else "FAILED",
            "content_sha256": content_sha,
        }


class LocalStatusSink:
    """Atomically writes `fleet_status.json` + `FLEET_STATUS.md` to a local directory."""

    sink_name: str = "local_status"

    def __init__(self, output_dir: str | Path) -> None:
        self._output_dir = Path(output_dir)

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    def _atomic_write_bytes(self, target: Path, data: bytes) -> None:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".vl_tmp_", dir=str(self._output_dir))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def publish(self, snapshot: Mapping[str, Any], receipt: Mapping[str, Any]) -> dict[str, Any]:
        combined = {
            "schema": "vl.fleet-status-local.v1",
            "snapshot": dict(snapshot),
            "receipt": dict(receipt),
        }
        json_bytes = (json.dumps(combined, indent=2, sort_keys=True) + "\n").encode("utf-8")
        md_bytes = render_fleet_status_markdown(snapshot, receipt).encode("utf-8")

        json_path = self._output_dir / "fleet_status.json"
        md_path = self._output_dir / "FLEET_STATUS.md"
        self._atomic_write_bytes(json_path, json_bytes)
        self._atomic_write_bytes(md_path, md_bytes)

        digest = hashlib.sha256(json_bytes + md_bytes).hexdigest()
        return {
            "sink_channel": self.sink_name,
            "target_ref": str(json_path),
            "status": "SYNCED",
            "content_sha256": digest,
        }
