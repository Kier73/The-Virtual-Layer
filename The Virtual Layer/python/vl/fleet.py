r"""Stage 12 Pillar 1 — Continuous Autonomous Fleet Kernel & Idempotent WAL Task Dispatcher (`vl.fleet`).

Provides the zero-external-dependency core runtime for continuous, omnichannel,
crash-safe task dispatch in **The Virtual Layer**:

1. **Canonical Task Algebra (`FleetTask`)**:
   $$T = (\text{task\_id},\, c_{\text{src}},\, k,\, P,\, \kappa_{\text{idem}},\, p,\, t_{\text{utc}})$$
   with fail-closed validation against `canonical-metadata-v1` (zero floats, safe ints, ASCII keys).

2. **Hash-Chained Append-Only WAL (`PersistentFleetWAL`)**:
   $$H_0 = 0^{64}, \qquad H_n = \mathrm{SHA256}\bigl(\text{"vl.fleet-wal-entry.v1"} \parallel \texttt{0x00} \parallel \mathrm{canonical\_bytes}(B_n)\bigr)$$
   guaranteeing that any previously executed `idempotency_key` is never re-executed across restarts
   (`status = "DEDUPLICATED"`), with atomic flush + fsync and torn-tail crash recovery.

3. **Deterministic Fleet Dispatch Engine (`ContinuousFleetEngine`)**:
   - Pulls from arbitrary `TaskIngressAdapter`s + direct `submit_task()` calls.
   - Executes in deterministic `(priority, task_id, source_channel, idempotency_key)` order.
   - Native executors for `vlkc_step` (`vl.capsule`), `sheaf_audit` (`vl.cloud_coherence`),
     `status_sync`, and spawner-delegated `agent_build` / `custom_directive`.
   - Publishes snapshots and receipts to `StatusEgressSink`s.
   - Emits and verifies canonical 14-key `vl.fleet-dispatch.v1` receipts with conservation law:
     $$\text{tasks\_ingested} = \text{tasks\_executed} + \text{tasks\_deduplicated} + \text{tasks\_refused}.$$
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Any, Protocol, runtime_checkable

from vl.canonical import (
    GENESIS_DIGEST,
    MAX_SAFE_INTEGER,
    CanonicalError,
    canonical_bytes,
    domain_digest,
    parse_strict_json,
    validate_canonical_metadata_v1,
)
from vl.capsule import (
    CapsuleError,
    KeyStateCapsule,
    LocalMemoryBudget,
    decode_vlkc_binary,
)
from vl.cloud_coherence import (
    CloudCoherenceError,
    CoherenceConstraint,
    EXPECTED_REGISTRY_TABS,
    SurfaceState,
    WorkspaceSnapshot,
    audit_workspace_coherence,
    run_live_coherence_audit,
    verify_workspace_coherence_receipt,
)
from vl.triad import EpistemicStatus

FLEET_DISPATCH_SCHEMA: str = "vl.fleet-dispatch.v1"
FLEET_WAL_ENTRY_DOMAIN: str = "vl.fleet-wal-entry.v1"
FLEET_TASK_OUTPUT_DOMAIN: str = "vl.fleet-task-output.v1"
FLEET_TASK_REFUSAL_DOMAIN: str = "vl.fleet-task-refusal.v1"
FLEET_SINK_ERROR_DOMAIN: str = "vl.fleet-sink-error.v1"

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
        "eg2_online_expand",
    }
)

VALID_TASK_STATUSES: frozenset[str] = frozenset({"EXECUTED", "DEDUPLICATED", "REFUSED"})
VALID_SINK_STATUSES: frozenset[str] = frozenset({"SYNCED", "SKIPPED", "FAILED"})

FLEET_DISPATCH_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "fleet_id",
        "tick_seq",
        "source_channels",
        "sink_channels",
        "tasks_ingested",
        "tasks_deduplicated",
        "tasks_executed",
        "tasks_refused",
        "wal_entry_count",
        "wal_head_digest",
        "task_results",
        "sink_receipts",
        "receipt_digest",
    }
)

TASK_RESULT_KEYS: frozenset[str] = frozenset(
    {"task_id", "source_channel", "kind", "status", "output_digest"}
)

SINK_RECEIPT_KEYS: frozenset[str] = frozenset(
    {"sink_channel", "target_ref", "status", "content_sha256"}
)

WAL_ENTRY_KEYS: frozenset[str] = frozenset(
    {
        "seq",
        "prev_digest",
        "idempotency_key",
        "task_id",
        "source_channel",
        "kind",
        "status",
        "output_digest",
        "entry_digest",
    }
)

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


class FleetError(ValueError):
    """Raised on malformed fleet tasks, invalid configuration, or fail-closed dispatch errors."""


class FleetWALError(FleetError):
    """Raised when the persistent fleet WAL is tampered with or violates hash-chain integrity."""


def _is_exact_int(val: Any) -> bool:
    return type(val) is int


def _is_hex64(val: Any) -> bool:
    return type(val) is str and _HEX64_RE.fullmatch(val) is not None


def _check_utf8_str(val: Any, label: str, *, allow_empty: bool = False) -> str:
    if type(val) is not str:
        raise FleetError(f"{label} must be a string, got {type(val).__name__}.")
    if not allow_empty and not val.strip():
        raise FleetError(f"{label} must be a non-empty string.")
    try:
        val.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise FleetError(f"{label} contains invalid UTF-8 scalar values.") from exc
    return val


# ============================================================================
# 1. Canonical FleetTask & Fail-Closed Validator
# ============================================================================

@dataclass(frozen=True)
class FleetTask:
    """Canonical unit of autonomous work dispatched by `ContinuousFleetEngine`."""

    task_id: str
    source_channel: str
    kind: str
    payload: dict[str, Any]
    idempotency_key: str
    priority: int = 50
    created_utc: str = ""

    def __post_init__(self) -> None:
        validate_fleet_task(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "created_utc": self.created_utc,
            "idempotency_key": self.idempotency_key,
            "kind": self.kind,
            "payload": copy.deepcopy(self.payload),
            "priority": self.priority,
            "source_channel": self.source_channel,
            "task_id": self.task_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FleetTask:
        if not isinstance(data, Mapping):
            raise FleetError("FleetTask dictionary must be a mapping.")
        required = {"task_id", "source_channel", "kind", "payload", "idempotency_key"}
        allowed = required | {"priority", "created_utc"}
        keys = set(data.keys())
        missing = sorted(required - keys)
        extra = sorted(keys - allowed)
        if missing:
            raise FleetError(f"FleetTask missing required keys: {missing}.")
        if extra:
            raise FleetError(f"FleetTask has unexpected keys: {extra}.")
        return cls(
            task_id=data["task_id"],
            source_channel=data["source_channel"],
            kind=data["kind"],
            payload=copy.deepcopy(data["payload"]) if isinstance(data["payload"], dict) else data["payload"],
            idempotency_key=data["idempotency_key"],
            priority=data.get("priority", 50),
            created_utc=data.get("created_utc", ""),
        )


def validate_fleet_task(task: FleetTask | Mapping[str, Any]) -> FleetTask:
    """Strictly validate a `FleetTask` (or raw mapping) fail-closed against canonical rules."""
    if isinstance(task, Mapping):
        return FleetTask.from_dict(task)
    if not isinstance(task, FleetTask):
        raise FleetError(f"Expected FleetTask or mapping, got {type(task).__name__}.")

    _check_utf8_str(task.task_id, "FleetTask.task_id", allow_empty=False)
    _check_utf8_str(task.source_channel, "FleetTask.source_channel", allow_empty=False)
    if task.source_channel not in VALID_SOURCE_CHANNELS:
        raise FleetError(
            f"Unsupported FleetTask.source_channel {task.source_channel!r}; "
            f"expected one of {sorted(VALID_SOURCE_CHANNELS)}."
        )
    _check_utf8_str(task.kind, "FleetTask.kind", allow_empty=False)
    if task.kind not in VALID_TASK_KINDS:
        raise FleetError(
            f"Unsupported FleetTask.kind {task.kind!r}; "
            f"expected one of {sorted(VALID_TASK_KINDS)}."
        )
    if type(task.payload) is not dict:
        raise FleetError(f"FleetTask.payload must be a dict, got {type(task.payload).__name__}.")
    try:
        validate_canonical_metadata_v1(task.payload, "FleetTask.payload")
    except CanonicalError as exc:
        raise FleetError(f"FleetTask.payload violates canonical-metadata-v1: {exc}") from exc

    _check_utf8_str(task.idempotency_key, "FleetTask.idempotency_key", allow_empty=False)
    if not _is_exact_int(task.priority) or abs(task.priority) > MAX_SAFE_INTEGER:
        raise FleetError("FleetTask.priority must be a safe integer (not bool).")
    _check_utf8_str(task.created_utc, "FleetTask.created_utc", allow_empty=True)
    return task


# ============================================================================
# 2. Abstract / Protocol Interfaces
# ============================================================================

@runtime_checkable
class TaskIngressAdapter(Protocol):
    """Protocol for any omnichannel task ingress source (Drive, Sheets, Calendar, Docs, Local, Gmail)."""

    channel_name: str

    def poll(self) -> list[FleetTask]:
        """Poll the channel and return newly observed `FleetTask` objects."""
        ...


@runtime_checkable
class StatusEgressSink(Protocol):
    """Protocol for any live status/receipt egress sink (Google Doc, Drive, Local)."""

    sink_name: str

    def publish(self, snapshot: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
        """Publish fleet snapshot and dispatch receipt.

        Must return `{sink_channel, target_ref, status, content_sha256}` with
        `status` in `{"SYNCED", "SKIPPED", "FAILED"}` and `content_sha256` a 64-char hex digest.
        """
        ...


@runtime_checkable
class AgentSpawnerHook(Protocol):
    """Protocol for delegating `agent_build` and `custom_directive` tasks to worker spawners."""

    def spawn(self, task: FleetTask) -> dict[str, Any]:
        """Spawn or dispatch a worker for `task` and return a canonical-metadata-v1 result dict."""
        ...


# ============================================================================
# 3. Persistent Hash-Chained JSONL Write-Ahead Ledger (`PersistentFleetWAL`)
# ============================================================================

class PersistentFleetWAL:
    """Append-only JSONL write-ahead ledger with SHA-256 hash chaining, atomic flush,
    and crash-safe reload.

    Guarantees that once an `idempotency_key` is committed, it is never re-executed
    across engine restarts.
    """

    def __init__(self, wal_path: str | Path, *, recover_torn_tail: bool = True) -> None:
        self._path = Path(wal_path)
        self._entries: list[dict[str, Any]] = []
        self._by_key: dict[str, dict[str, Any]] = {}
        self._head_digest: str = GENESIS_DIGEST
        self._load(recover_torn_tail=recover_torn_tail)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    @property
    def head_digest(self) -> str:
        return self._head_digest

    def has_key(self, idempotency_key: str) -> bool:
        return idempotency_key in self._by_key

    def get(self, idempotency_key: str) -> dict[str, Any] | None:
        entry = self._by_key.get(idempotency_key)
        return copy.deepcopy(entry) if entry is not None else None

    def entries(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._entries)

    def _verify_entry(self, entry: Any, expected_seq: int, expected_prev: str) -> dict[str, Any]:
        if type(entry) is not dict or set(entry.keys()) != WAL_ENTRY_KEYS:
            raise FleetWALError(f"WAL entry at seq {expected_seq} has invalid keys.")
        try:
            validate_canonical_metadata_v1(entry, f"wal[{expected_seq}]")
        except CanonicalError as exc:
            raise FleetWALError(f"WAL entry at seq {expected_seq} violates canonical-metadata-v1: {exc}") from exc
        if entry["seq"] != expected_seq:
            raise FleetWALError(
                f"WAL sequence mismatch: expected {expected_seq}, got {entry['seq']!r}."
            )
        if entry["prev_digest"] != expected_prev:
            raise FleetWALError(
                f"WAL hash-chain broken at seq {expected_seq}: prev_digest mismatch."
            )
        if not _is_hex64(entry["output_digest"]) or not _is_hex64(entry["entry_digest"]):
            raise FleetWALError(f"WAL entry at seq {expected_seq} has invalid hex64 digest.")
        if entry["source_channel"] not in VALID_SOURCE_CHANNELS:
            raise FleetWALError(f"WAL entry at seq {expected_seq} has invalid source_channel.")
        if entry["kind"] not in VALID_TASK_KINDS:
            raise FleetWALError(f"WAL entry at seq {expected_seq} has invalid kind.")
        if entry["status"] not in VALID_TASK_STATUSES:
            raise FleetWALError(f"WAL entry at seq {expected_seq} has invalid status.")
        if type(entry["idempotency_key"]) is not str or not entry["idempotency_key"].strip():
            raise FleetWALError(f"WAL entry at seq {expected_seq} has empty idempotency_key.")
        if type(entry["task_id"]) is not str or not entry["task_id"].strip():
            raise FleetWALError(f"WAL entry at seq {expected_seq} has empty task_id.")

        body = {k: v for k, v in entry.items() if k != "entry_digest"}
        expected_digest = domain_digest(FLEET_WAL_ENTRY_DOMAIN, body)
        if entry["entry_digest"] != expected_digest:
            raise FleetWALError(
                f"WAL entry_digest tamper detected at seq {expected_seq}."
            )
        return entry

    def _load(self, *, recover_torn_tail: bool) -> None:
        if not self._path.exists():
            return
        raw = self._path.read_bytes()
        if not raw:
            return

        lines = raw.splitlines(keepends=True)
        valid_byte_len = 0
        expected_seq = 1
        expected_prev = GENESIS_DIGEST

        for idx, line_bytes in enumerate(lines):
            is_last = idx == len(lines) - 1
            stripped = line_bytes.rstrip(b"\r\n")
            if not stripped:
                if is_last and recover_torn_tail:
                    break
                raise FleetWALError(f"Empty blank line in WAL at line {idx + 1}.")

            try:
                parsed = parse_strict_json(stripped)
            except CanonicalError as exc:
                if is_last and recover_torn_tail and not line_bytes.endswith(b"\n"):
                    # Crash-safe recovery of an unterminated torn tail write.
                    break
                raise FleetWALError(f"Corrupted JSON in WAL at line {idx + 1}: {exc}") from exc

            verified = self._verify_entry(parsed, expected_seq, expected_prev)
            self._entries.append(verified)
            self._by_key[verified["idempotency_key"]] = verified
            expected_prev = verified["entry_digest"]
            expected_seq += 1
            valid_byte_len += len(line_bytes)

        self._head_digest = expected_prev

        # If a torn unterminated tail was dropped, truncate file cleanly to the last valid record.
        if recover_torn_tail and valid_byte_len < len(raw):
            with open(self._path, "r+b") as fh:
                fh.truncate(valid_byte_len)
                fh.flush()
                os.fsync(fh.fileno())

    def append(self, task: FleetTask, status: str, output_digest: str) -> dict[str, Any]:
        """Atomically append a hash-chained WAL entry and fsync it to disk."""
        validate_fleet_task(task)
        if status not in VALID_TASK_STATUSES:
            raise FleetWALError(f"Invalid WAL status {status!r}.")
        if not _is_hex64(output_digest):
            raise FleetWALError("WAL output_digest must be a 64-char lowercase hex string.")
        if task.idempotency_key in self._by_key:
            raise FleetWALError(
                f"Duplicate idempotency_key {task.idempotency_key!r} already committed in WAL."
            )

        body: dict[str, Any] = {
            "idempotency_key": task.idempotency_key,
            "kind": task.kind,
            "output_digest": output_digest,
            "prev_digest": self._head_digest,
            "seq": len(self._entries) + 1,
            "source_channel": task.source_channel,
            "status": status,
            "task_id": task.task_id,
        }
        entry = dict(body)
        entry["entry_digest"] = domain_digest(FLEET_WAL_ENTRY_DOMAIN, body)
        line = canonical_bytes(entry) + b"\n"

        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "ab") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

        self._entries.append(entry)
        self._by_key[task.idempotency_key] = entry
        self._head_digest = entry["entry_digest"]
        return copy.deepcopy(entry)

    def verify_chain(self) -> tuple[bool, list[str]]:
        """Re-verify the entire in-memory WAL hash chain from genesis."""
        errors: list[str] = []
        expected_prev = GENESIS_DIGEST
        for idx, entry in enumerate(self._entries, start=1):
            try:
                self._verify_entry(entry, idx, expected_prev)
                expected_prev = entry["entry_digest"]
            except FleetWALError as exc:
                errors.append(str(exc))
                break
        if not errors and expected_prev != self._head_digest:
            errors.append("WAL head_digest does not match last entry_digest.")
        return (len(errors) == 0, errors)


# ============================================================================
# 4. Canonical `vl.fleet-dispatch.v1` Receipt Verifier
# ============================================================================

def verify_fleet_dispatch_receipt(receipt: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed verifier for `vl.fleet-dispatch.v1` dispatch receipts."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["Receipt must be a JSON object mapping."]

    try:
        validate_canonical_metadata_v1(receipt, "$")
    except CanonicalError as exc:
        errors.append(f"canonical-metadata-v1 violation: {exc}")
        return False, errors

    keys = set(receipt.keys())
    if keys != FLEET_DISPATCH_KEYS:
        missing = sorted(FLEET_DISPATCH_KEYS - keys)
        extra = sorted(keys - FLEET_DISPATCH_KEYS)
        errors.append(f"Receipt key mismatch: missing={missing}, extra={extra}.")
        return False, errors

    if receipt["schema"] != FLEET_DISPATCH_SCHEMA:
        errors.append(
            f"Invalid schema {receipt['schema']!r}; expected {FLEET_DISPATCH_SCHEMA!r}."
        )

    fleet_id = receipt["fleet_id"]
    if type(fleet_id) is not str or not fleet_id.strip():
        errors.append("fleet_id must be a non-empty string.")

    for int_field in (
        "tick_seq",
        "tasks_ingested",
        "tasks_deduplicated",
        "tasks_executed",
        "tasks_refused",
        "wal_entry_count",
    ):
        val = receipt[int_field]
        if not _is_exact_int(val) or val < 0:
            errors.append(f"{int_field} must be a non-negative integer (not bool).")

    for chan_field in ("source_channels", "sink_channels"):
        chans = receipt[chan_field]
        if not isinstance(chans, list) or not all(type(c) is str and c.strip() for c in chans):
            errors.append(f"{chan_field} must be a list of non-empty strings.")
        elif chans != sorted(set(chans)):
            errors.append(f"{chan_field} must be strictly sorted with unique entries.")

    if not _is_hex64(receipt["wal_head_digest"]):
        errors.append("wal_head_digest must be a 64-character lowercase hex string.")
    if not _is_hex64(receipt["receipt_digest"]):
        errors.append("receipt_digest must be a 64-character lowercase hex string.")

    task_results = receipt["task_results"]
    counts = {"EXECUTED": 0, "DEDUPLICATED": 0, "REFUSED": 0}
    if not isinstance(task_results, list):
        errors.append("task_results must be a list.")
    else:
        for idx, item in enumerate(task_results):
            if not isinstance(item, Mapping) or set(item.keys()) != TASK_RESULT_KEYS:
                errors.append(f"task_results[{idx}] has missing or unexpected keys.")
                continue
            if type(item["task_id"]) is not str or not item["task_id"].strip():
                errors.append(f"task_results[{idx}].task_id must be a non-empty string.")
            if item["source_channel"] not in VALID_SOURCE_CHANNELS:
                errors.append(
                    f"task_results[{idx}].source_channel {item['source_channel']!r} is invalid."
                )
            if item["kind"] not in VALID_TASK_KINDS:
                errors.append(f"task_results[{idx}].kind {item['kind']!r} is invalid.")
            st = item["status"]
            if st not in VALID_TASK_STATUSES:
                errors.append(f"task_results[{idx}].status {st!r} is invalid.")
            else:
                counts[st] += 1
            if not _is_hex64(item["output_digest"]):
                errors.append(f"task_results[{idx}].output_digest must be hex64.")

        if _is_exact_int(receipt["tasks_ingested"]) and receipt["tasks_ingested"] != len(task_results):
            errors.append(
                f"tasks_ingested ({receipt['tasks_ingested']}) != len(task_results) ({len(task_results)})."
            )
        if _is_exact_int(receipt["tasks_executed"]) and receipt["tasks_executed"] != counts["EXECUTED"]:
            errors.append(
                f"tasks_executed ({receipt['tasks_executed']}) != EXECUTED count ({counts['EXECUTED']})."
            )
        if _is_exact_int(receipt["tasks_deduplicated"]) and receipt["tasks_deduplicated"] != counts["DEDUPLICATED"]:
            errors.append(
                f"tasks_deduplicated ({receipt['tasks_deduplicated']}) != DEDUPLICATED count ({counts['DEDUPLICATED']})."
            )
        if _is_exact_int(receipt["tasks_refused"]) and receipt["tasks_refused"] != counts["REFUSED"]:
            errors.append(
                f"tasks_refused ({receipt['tasks_refused']}) != REFUSED count ({counts['REFUSED']})."
            )

    sink_receipts = receipt["sink_receipts"]
    if not isinstance(sink_receipts, list):
        errors.append("sink_receipts must be a list.")
    else:
        for idx, item in enumerate(sink_receipts):
            if not isinstance(item, Mapping) or set(item.keys()) != SINK_RECEIPT_KEYS:
                errors.append(f"sink_receipts[{idx}] has missing or unexpected keys.")
                continue
            if type(item["sink_channel"]) is not str or not item["sink_channel"].strip():
                errors.append(f"sink_receipts[{idx}].sink_channel must be a non-empty string.")
            if type(item["target_ref"]) is not str:
                errors.append(f"sink_receipts[{idx}].target_ref must be a string.")
            if item["status"] not in VALID_SINK_STATUSES:
                errors.append(f"sink_receipts[{idx}].status {item['status']!r} is invalid.")
            if not _is_hex64(item["content_sha256"]):
                errors.append(f"sink_receipts[{idx}].content_sha256 must be hex64.")

    body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    try:
        expected_digest = domain_digest(FLEET_DISPATCH_SCHEMA, body)
        if receipt["receipt_digest"] != expected_digest:
            errors.append("receipt_digest mismatch (possible tampering).")
    except (CanonicalError, TypeError, ValueError) as exc:
        errors.append(f"Failed to compute receipt_digest: {exc}")

    return (len(errors) == 0, errors)


# ============================================================================
# 5. Native Task Executors
# ============================================================================

def _execute_vlkc_step(task: FleetTask) -> dict[str, Any]:
    """Execute a `vlkc_step` task via `vl.capsule`."""
    payload = task.payload
    delta_steps = payload.get("delta_steps", 1)
    if not _is_exact_int(delta_steps):
        raise FleetError("vlkc_step requires integer delta_steps.")
    interpreter = payload.get("interpreter", "auto")
    if type(interpreter) is not str:
        raise FleetError("vlkc_step interpreter must be a string.")

    if "capsule" in payload:
        cap_raw = payload["capsule"]
        if not isinstance(cap_raw, Mapping):
            raise FleetError("vlkc_step payload.capsule must be a mapping.")
        capsule = KeyStateCapsule.from_dict(cap_raw)
        next_cap, report = capsule.navigate(delta_steps, interpreter=interpreter)
        return {
            "capsule_digest": next_cap.capsule_digest,
            "delta_steps": delta_steps,
            "interpreter": str(report.get("interpreter", interpreter)),
            "parent_capsule_digest": capsule.capsule_digest,
            "substrate": next_cap.substrate,
            "wire_sha256": str(report["wire_sha256"]),
        }

    if "vlkc_hex" in payload:
        raw_hex = payload["vlkc_hex"]
        if type(raw_hex) is not str or not raw_hex:
            raise FleetError("vlkc_step payload.vlkc_hex must be a non-empty hex string.")
        try:
            raw_bytes = bytes.fromhex(raw_hex)
        except ValueError as exc:
            raise FleetError(f"Invalid vlkc_hex: {exc}") from exc
        decoded = decode_vlkc_binary(raw_bytes)
        from vl.accel import BRIDGE

        out_bytes, wire_sha = BRIDGE.capsule_step_binary(
            raw_bytes,
            delta_steps,
            force_python=(interpreter.strip().lower() == "python"),
        )
        decoded_out = decode_vlkc_binary(out_bytes)
        return {
            "delta_steps": delta_steps,
            "input_substrate": str(decoded["substrate"]),
            "output_substrate": str(decoded_out["substrate"]),
            "wire_len": len(out_bytes),
            "wire_sha256": wire_sha,
        }

    # Shorthand LCG mod specification: {a, c, modulus, x0 (or x)}
    if all(k in payload for k in ("a", "c", "modulus")) and ("x0" in payload or "x" in payload):
        a = payload["a"]
        c = payload["c"]
        modulus = payload["modulus"]
        x0 = payload["x0"] if "x0" in payload else payload["x"]
        for name, val in (("a", a), ("c", c), ("modulus", modulus), ("x0", x0)):
            if not _is_exact_int(val) or val < 0:
                raise FleetError(f"vlkc_step shorthand {name} must be a non-negative integer.")
        cap = KeyStateCapsule(
            capsule_id=str(payload.get("capsule_id", f"fleet-{task.task_id}")),
            substrate="lcg_mod",
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            observable_time={"clock_id": "fleet-step", "origin": 0, "stride": 1, "tick": 0},
            intention_scope=str(payload.get("intention_scope", f"fleet:{task.task_id}")),
            state={"x_dec": str(x0)},
            law={"a_dec": str(a), "c_dec": str(c), "modulus_dec": str(modulus)},
            external_anchors=(),
            local_memory_budget=LocalMemoryBudget(max_local_bytes=4096, resident_bytes=128),
            parent_capsule_digest=GENESIS_DIGEST,
        )
        next_cap, report = cap.navigate(delta_steps, interpreter=interpreter)
        return {
            "capsule_digest": next_cap.capsule_digest,
            "delta_steps": delta_steps,
            "interpreter": str(report.get("interpreter", interpreter)),
            "next_x_dec": str(next_cap.state["x_dec"]),
            "parent_capsule_digest": cap.capsule_digest,
            "substrate": next_cap.substrate,
            "wire_sha256": str(report["wire_sha256"]),
        }

    raise FleetError(
        "vlkc_step requires payload['capsule'], payload['vlkc_hex'], or shorthand {a, c, modulus, x0}."
    )


def _execute_sheaf_audit(task: FleetTask) -> dict[str, Any]:
    """Execute a `sheaf_audit` task via `vl.cloud_coherence`."""
    payload = task.payload

    if payload.get("mode") == "live":
        kwargs: dict[str, Any] = {}
        for key in (
            "vle_root",
            "registry_sheet_id",
            "mailboxes_folder_id",
            "manifests_folder_id",
            "boot_head_file_id",
        ):
            if key in payload and payload[key] is not None:
                if type(payload[key]) is not str:
                    raise FleetError(f"sheaf_audit live parameter {key!r} must be a string.")
                kwargs[key] = payload[key]
        receipt, _ = run_live_coherence_audit(**kwargs)
        return {
            "coherent": bool(receipt["coherent"]),
            "h1_obstruction_count": int(receipt["h1_obstruction_count"]),
            "receipt_digest": str(receipt["receipt_digest"]),
            "source_mode": str(receipt["source_mode"]),
            "surface_count": int(receipt["surface_count"]),
        }

    raw_surfaces = payload.get("surfaces")
    if not isinstance(raw_surfaces, list) or not raw_surfaces:
        raise FleetError(
            "sheaf_audit requires non-empty payload['surfaces'] list or payload['mode'] == 'live'."
        )

    surfaces: list[SurfaceState] = []
    for idx, item in enumerate(raw_surfaces):
        if not isinstance(item, Mapping):
            raise FleetError(f"sheaf_audit surfaces[{idx}] must be a mapping.")
        for req in ("surface_id", "plane", "generation"):
            if req not in item:
                raise FleetError(f"sheaf_audit surfaces[{idx}] missing {req!r}.")
        if type(item["surface_id"]) is not str or not item["surface_id"].strip():
            raise FleetError(f"sheaf_audit surfaces[{idx}].surface_id must be a non-empty string.")
        if type(item["plane"]) is not str or not item["plane"].strip():
            raise FleetError(f"sheaf_audit surfaces[{idx}].plane must be a non-empty string.")
        if not _is_exact_int(item["generation"]):
            raise FleetError(f"sheaf_audit surfaces[{idx}].generation must be an integer.")
        lamport = item.get("lamport_tick", 0)
        if not _is_exact_int(lamport):
            raise FleetError(f"sheaf_audit surfaces[{idx}].lamport_tick must be an integer.")
        surfaces.append(
            SurfaceState(
                surface_id=item["surface_id"],
                plane=item["plane"],
                generation=item["generation"],
                lamport_tick=lamport,
                state_digest=str(item.get("state_digest", "")),
                status=str(item.get("status", "OBSERVED")),
                detail=str(item.get("detail", "")),
            )
        )

    constraints: list[CoherenceConstraint] | None = None
    if "constraints" in payload:
        raw_constraints = payload["constraints"]
        if not isinstance(raw_constraints, list):
            raise FleetError("sheaf_audit constraints must be a list.")
        constraints = []
        for idx, c in enumerate(raw_constraints):
            if not isinstance(c, Mapping):
                raise FleetError(f"sheaf_audit constraints[{idx}] must be a mapping.")
            constraints.append(
                CoherenceConstraint(
                    edge_id=str(c["edge_id"]),
                    src_surface=str(c["src_surface"]),
                    dst_surface=str(c["dst_surface"]),
                    enforce_digest=bool(c.get("enforce_digest", False)),
                    description=str(c.get("description", "")),
                )
            )

    reg_tabs = tuple(payload.get("registry_tabs", EXPECTED_REGISTRY_TABS))
    unsealed = tuple(payload.get("unsealed_proposals", ()))
    snapshot = WorkspaceSnapshot(
        surfaces=tuple(surfaces),
        registry_tabs=reg_tabs,
        unsealed_proposals=unsealed,
        local_git_heads=payload.get("local_git_heads"),
        integrity_alu_verdict=str(payload.get("integrity_alu_verdict", "OBSERVED")),
        stale_clock_actor_count=int(payload.get("stale_clock_actor_count", 0)),
        source_mode=str(payload.get("source_mode", "fleet_payload")),
    )
    receipt = audit_workspace_coherence(snapshot, constraints=constraints)
    ok, errs = verify_workspace_coherence_receipt(receipt)
    if not ok:
        raise FleetError(f"sheaf_audit receipt failed self-verification: {errs}")
    return {
        "coherent": bool(receipt["coherent"]),
        "h1_obstruction_count": int(receipt["h1_obstruction_count"]),
        "receipt_digest": str(receipt["receipt_digest"]),
        "source_mode": str(receipt["source_mode"]),
        "surface_count": int(receipt["surface_count"]),
    }


def _execute_eg2_online_expand(task: FleetTask, fleet_id: str) -> dict[str, Any]:
    """Lazily execute an `eg2_online_expand` task via `adapters.intelligence.procedural_safetensors`."""
    import numpy as np
    from adapters.intelligence.procedural_safetensors import (
        OnlineSafetensorsExpander,
        VALID_EXPANSION_KINDS,
        verify_eg2_expansion_receipt,
    )

    payload = task.payload

    expansion_kind = payload.get("expansion_kind", "rank_growth")
    if type(expansion_kind) is not str or expansion_kind not in VALID_EXPANSION_KINDS:
        raise FleetError(
            f"eg2_online_expand invalid expansion_kind {expansion_kind!r}; "
            f"expected one of {sorted(VALID_EXPANSION_KINDS)}."
        )

    def _req_int_param(key: str, default: int, lo: int, hi: int) -> int:
        val = payload.get(key, default)
        if not _is_exact_int(val) or val < lo or val > hi:
            raise FleetError(f"eg2_online_expand {key} must be an integer in [{lo}, {hi}].")
        return val

    d_in = _req_int_param("d_in", 64, 2, 2048)
    d_out = _req_int_param("d_out", d_in, 2, 2048)
    rank = _req_int_param("rank", min(4, d_in), 1, d_in)
    default_delta_r = min(4, max(0, d_in - rank)) if expansion_kind == "rank_growth" else 0
    delta_r = _req_int_param("delta_r", default_delta_r, 0, max(0, d_in - rank))

    target_mrl_dim: int | None = None
    if "target_mrl_dim" in payload and payload["target_mrl_dim"] is not None:
        target_mrl_dim = _req_int_param("target_mrl_dim", d_out * 2, d_out + 1, 4096)
    elif expansion_kind == "mrl_lift":
        target_mrl_dim = min(4096, d_out * 2)

    steps = _req_int_param("steps", 12, 1, 200)
    batch_size = _req_int_param("batch_size", 8, 2, 128)
    seed = _req_int_param("seed", 1337, 0, MAX_SAFE_INTEGER)
    lr_ppm = _req_int_param("lr_ppm", 50_000, 1, 10_000_000)
    spec_before = _req_int_param("specialist_count_before", 1, 1, 1024)
    default_spec_after = spec_before + 1 if expansion_kind == "specialist_spawn" else spec_before
    spec_after = _req_int_param("specialist_count_after", default_spec_after, spec_before, 1024)
    wh_min_cosine_ppm = _req_int_param("wh_min_cosine_ppm", 1_000_000, 0, 1_000_000)

    specialist_id = payload.get("specialist_id", f"eg2_{task.task_id}")
    _check_utf8_str(specialist_id, "eg2_online_expand.specialist_id", allow_empty=False)

    base_header_sha256: str | None = None
    if "base_header_sha256" in payload and payload["base_header_sha256"] is not None:
        raw_sha = payload["base_header_sha256"]
        if not _is_hex64(raw_sha):
            raise FleetError("eg2_online_expand.base_header_sha256 must be a 64-char hex digest.")
        base_header_sha256 = raw_sha

    expander = OnlineSafetensorsExpander(
        d_in=d_in,
        d_out=d_out,
        rank=rank,
        fleet_id=fleet_id,
        specialist_id=specialist_id,
        base_header_sha256=base_header_sha256,
        learning_rate=lr_ppm / 1_000_000.0,
        seed=seed,
    )

    rng = np.random.default_rng(seed)
    queries = rng.standard_normal((batch_size, d_in)).astype(np.float64)
    # Deterministic structured rotation/shift so initial contrastive loss is non-trivial
    rot_q, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    positives = (queries @ rot_q) + 0.05 * rng.standard_normal((batch_size, d_in))

    pre_steps = max(1, steps // 2) if (delta_r > 0 or target_mrl_dim is not None) else steps
    post_steps = steps - pre_steps

    for _ in range(pre_steps):
        expander.train_step(queries, positives)

    if delta_r > 0:
        expander.maybe_expand_rank(delta_r=delta_r, force=True)
    if target_mrl_dim is not None:
        expander.expand_mrl_dim(target_mrl_dim)

    for _ in range(post_steps):
        expander.train_step(queries, positives)

    _, receipt = expander.emit_safetensors_bytes(
        expansion_kind=expansion_kind,
        specialist_count_before=spec_before,
        specialist_count_after=spec_after,
        rank_before=rank,
        wh_min_cosine_ppm=wh_min_cosine_ppm,
    )
    ok, errs = verify_eg2_expansion_receipt(receipt)
    if not ok:
        raise FleetError(f"eg2_online_expand receipt failed self-verification: {errs}")

    return {
        "expansion_kind": str(receipt["expansion_kind"]),
        "expansion_receipt": receipt,
        "loss_after_ppm": int(receipt["loss_after_ppm"]),
        "loss_before_ppm": int(receipt["loss_before_ppm"]),
        "rank_after": int(receipt["rank_after"]),
        "rank_before": int(receipt["rank_before"]),
        "receipt_digest": str(receipt["receipt_digest"]),
        "safetensors_bytes": int(receipt["safetensors_bytes"]),
        "safetensors_sha256": str(receipt["safetensors_sha256"]),
        "tensor_count": int(receipt["tensor_count"]),
    }


# ============================================================================
# 6. Continuous Autonomous Fleet Engine (`ContinuousFleetEngine`)
# ============================================================================

class ContinuousFleetEngine:
    """Continuous, crash-safe, idempotent task dispatcher for **The Virtual Layer**."""

    def __init__(
        self,
        fleet_id: str,
        wal_path: str | Path,
        ingresses: Sequence[TaskIngressAdapter] | None = None,
        sinks: Sequence[StatusEgressSink] | None = None,
        spawner: AgentSpawnerHook | None = None,
        *,
        handlers: Mapping[str, Callable[[FleetTask], dict[str, Any]]] | None = None,
    ) -> None:
        _check_utf8_str(fleet_id, "fleet_id", allow_empty=False)
        self._fleet_id: str = fleet_id
        self._wal = PersistentFleetWAL(wal_path)
        self._ingresses: list[TaskIngressAdapter] = list(ingresses) if ingresses else []
        self._sinks: list[StatusEgressSink] = list(sinks) if sinks else []
        self._spawner: AgentSpawnerHook | None = spawner
        self._custom_handlers: dict[str, Callable[[FleetTask], dict[str, Any]]] = (
            dict(handlers) if handlers else {}
        )
        self._pending: list[FleetTask] = []
        self._tick_seq: int = 0
        self._last_receipt_digest: str = GENESIS_DIGEST
        self._last_receipt: dict[str, Any] | None = None
        self._task_outputs: dict[str, dict[str, Any]] = {}
        self._last_expansion_receipt: dict[str, Any] | None = None

    @property
    def fleet_id(self) -> str:
        return self._fleet_id

    @property
    def wal(self) -> PersistentFleetWAL:
        return self._wal

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._last_receipt) if self._last_receipt is not None else None

    @property
    def last_expansion_receipt(self) -> dict[str, Any] | None:
        return (
            copy.deepcopy(self._last_expansion_receipt)
            if self._last_expansion_receipt is not None
            else None
        )

    def get_task_output(self, task_id: str) -> dict[str, Any] | None:
        out = self._task_outputs.get(task_id)
        return copy.deepcopy(out) if out is not None else None

    def _source_channels(self, extra_tasks: Sequence[FleetTask] = ()) -> list[str]:
        chans: set[str] = set()
        for ing in self._ingresses:
            cname = getattr(ing, "channel_name", "")
            if type(cname) is str and cname.strip():
                chans.add(cname)
        for t in self._pending:
            chans.add(t.source_channel)
        for t in extra_tasks:
            chans.add(t.source_channel)
        return sorted(chans)

    def _sink_channels(self) -> list[str]:
        chans: set[str] = set()
        for sink in self._sinks:
            sname = getattr(sink, "sink_name", "")
            if type(sname) is str and sname.strip():
                chans.add(sname)
        return sorted(chans)

    def submit_task(self, task: FleetTask | Mapping[str, Any]) -> FleetTask:
        """Validate and enqueue a task directly (HTTP daemon, MCP, CLI, or local caller)."""
        validated = validate_fleet_task(task)
        self._pending.append(validated)
        return validated

    def status_snapshot(self) -> dict[str, Any]:
        """Return canonical fleet status metrics (`canonical-metadata-v1`)."""
        return {
            "fleet_id": self._fleet_id,
            "last_receipt_digest": self._last_receipt_digest,
            "pending_count": len(self._pending),
            "sink_channels": self._sink_channels(),
            "source_channels": self._source_channels(),
            "tick_seq": self._tick_seq,
            "wal_entry_count": self._wal.entry_count,
            "wal_head_digest": self._wal.head_digest,
        }

    def _execute_single(self, task: FleetTask) -> tuple[str, str]:
        """Execute one validated task fail-closed; returns `(status, output_digest)`."""
        # 1. Idempotency check against WAL
        existing = self._wal.get(task.idempotency_key)
        if existing is not None:
            return "DEDUPLICATED", str(existing["output_digest"])

        # 2. Dispatch to native / custom / spawner executor
        try:
            if task.kind in self._custom_handlers:
                output = self._custom_handlers[task.kind](task)
            elif task.kind == "vlkc_step":
                output = _execute_vlkc_step(task)
            elif task.kind == "sheaf_audit":
                output = _execute_sheaf_audit(task)
            elif task.kind == "eg2_online_expand":
                output = _execute_eg2_online_expand(task, self._fleet_id)
            elif task.kind == "status_sync":
                output = {
                    "fleet_id": self._fleet_id,
                    "note": str(task.payload.get("note", "")),
                    "sink_channels": self._sink_channels(),
                    "source_channels": self._source_channels(),
                    "tick_seq": self._tick_seq,
                    "wal_entry_count": self._wal.entry_count,
                    "wal_head_digest": self._wal.head_digest,
                }
            elif task.kind in ("agent_build", "custom_directive"):
                if self._spawner is None:
                    raise FleetError(
                        f"Task kind {task.kind!r} refused: no AgentSpawnerHook configured."
                    )
                output = self._spawner.spawn(task)
            else:
                raise FleetError(
                    f"Task kind {task.kind!r} refused: no handler configured."
                )

            if not isinstance(output, Mapping):
                raise FleetError(
                    f"Executor for {task.kind!r} returned non-mapping result ({type(output).__name__})."
                )
            output_dict = dict(output)
            if output_dict.get("status") == "REFUSED":
                reason = str(output_dict.get("reason", "refused by executor"))
                refusal_digest = domain_digest(
                    FLEET_TASK_REFUSAL_DOMAIN,
                    {"kind": task.kind, "reason": reason, "task_id": task.task_id},
                )
                return "REFUSED", refusal_digest

            validate_canonical_metadata_v1(output_dict, f"task_output[{task.task_id}]")
            out_digest = domain_digest(FLEET_TASK_OUTPUT_DOMAIN, output_dict)
            self._wal.append(task, "EXECUTED", out_digest)
            self._task_outputs[task.task_id] = copy.deepcopy(output_dict)
            exp_rcpt = output_dict.get("expansion_receipt")
            if (
                isinstance(exp_rcpt, Mapping)
                and exp_rcpt.get("schema") == "vl.eg2-fleet-expansion.v1"
            ):
                self._last_expansion_receipt = copy.deepcopy(dict(exp_rcpt))
            return "EXECUTED", out_digest

        except (FleetError, CapsuleError, CloudCoherenceError, CanonicalError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            refusal_digest = domain_digest(
                FLEET_TASK_REFUSAL_DOMAIN,
                {"kind": task.kind, "reason": str(exc), "task_id": task.task_id},
            )
            return "REFUSED", refusal_digest

    def _build_receipt(
        self,
        *,
        tick_seq: int,
        source_channels: list[str],
        sink_channels: list[str],
        task_results: list[dict[str, Any]],
        sink_receipts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        tasks_executed = sum(1 for r in task_results if r["status"] == "EXECUTED")
        tasks_deduplicated = sum(1 for r in task_results if r["status"] == "DEDUPLICATED")
        tasks_refused = sum(1 for r in task_results if r["status"] == "REFUSED")
        body: dict[str, Any] = {
            "fleet_id": self._fleet_id,
            "schema": FLEET_DISPATCH_SCHEMA,
            "sink_channels": sink_channels,
            "sink_receipts": sink_receipts,
            "source_channels": source_channels,
            "task_results": task_results,
            "tasks_deduplicated": tasks_deduplicated,
            "tasks_executed": tasks_executed,
            "tasks_ingested": len(task_results),
            "tasks_refused": tasks_refused,
            "tick_seq": tick_seq,
            "wal_entry_count": self._wal.entry_count,
            "wal_head_digest": self._wal.head_digest,
        }
        validate_canonical_metadata_v1(body, FLEET_DISPATCH_SCHEMA)
        receipt = dict(body)
        receipt["receipt_digest"] = domain_digest(FLEET_DISPATCH_SCHEMA, body)
        return receipt

    def tick(self) -> dict[str, Any]:
        """Execute one deterministic fleet dispatch tick and return a verified `vl.fleet-dispatch.v1` receipt."""
        self._tick_seq += 1
        tick_seq = self._tick_seq

        # 1. Drain directly submitted tasks and poll all ingresses
        batch: list[FleetTask] = list(self._pending)
        self._pending.clear()

        malformed_results: list[dict[str, Any]] = []
        observed_channels: set[str] = set()
        for ing in sorted(self._ingresses, key=lambda x: str(getattr(x, "channel_name", ""))):
            cname = str(getattr(ing, "channel_name", ""))
            if cname.strip():
                observed_channels.add(cname)
            try:
                polled = ing.poll()
            except Exception:
                continue
            if not isinstance(polled, Sequence):
                continue
            for idx, raw_item in enumerate(polled):
                try:
                    batch.append(validate_fleet_task(raw_item))
                except FleetError as exc:
                    fallback_chan = cname if cname in VALID_SOURCE_CHANNELS else "local_file"
                    fallback_id = (
                        str(raw_item.get("task_id", f"malformed-{idx}"))
                        if isinstance(raw_item, Mapping)
                        else f"malformed-{idx}"
                    )
                    if not fallback_id.strip():
                        fallback_id = f"malformed-{idx}"
                    fallback_kind = (
                        str(raw_item.get("kind", "custom_directive"))
                        if isinstance(raw_item, Mapping)
                        and raw_item.get("kind") in VALID_TASK_KINDS
                        else "custom_directive"
                    )
                    malformed_results.append(
                        {
                            "kind": fallback_kind,
                            "output_digest": domain_digest(
                                FLEET_TASK_REFUSAL_DOMAIN,
                                {"reason": str(exc), "task_id": fallback_id},
                            ),
                            "source_channel": fallback_chan,
                            "status": "REFUSED",
                            "task_id": fallback_id,
                        }
                    )

        for t in batch:
            observed_channels.add(t.source_channel)
        source_channels = sorted(observed_channels)
        sink_channels = self._sink_channels()

        # 2. Deterministic ordering: (priority, task_id, source_channel, idempotency_key)
        batch.sort(key=lambda t: (t.priority, t.task_id, t.source_channel, t.idempotency_key))

        # 3. Execute batch with WAL idempotency
        task_results: list[dict[str, Any]] = []
        for task in batch:
            status, out_digest = self._execute_single(task)
            task_results.append(
                {
                    "kind": task.kind,
                    "output_digest": out_digest,
                    "source_channel": task.source_channel,
                    "status": status,
                    "task_id": task.task_id,
                }
            )
        task_results.extend(malformed_results)

        # 4. Build pre-sink canonical receipt (itself valid `vl.fleet-dispatch.v1`) for sink publication
        pre_receipt = self._build_receipt(
            tick_seq=tick_seq,
            source_channels=source_channels,
            sink_channels=sink_channels,
            task_results=task_results,
            sink_receipts=[],
        )
        self._last_receipt_digest = pre_receipt["receipt_digest"]
        snapshot = self.status_snapshot()
        snapshot["source_channels"] = source_channels

        # 5. Publish to all sinks in deterministic sink_name order
        sink_receipts: list[dict[str, Any]] = []
        for sink in sorted(self._sinks, key=lambda s: str(getattr(s, "sink_name", ""))):
            sname = str(getattr(sink, "sink_name", "unknown_sink")) or "unknown_sink"
            try:
                raw_res = sink.publish(copy.deepcopy(snapshot), copy.deepcopy(pre_receipt))
                if (
                    isinstance(raw_res, Mapping)
                    and set(raw_res.keys()) == SINK_RECEIPT_KEYS
                    and type(raw_res["sink_channel"]) is str
                    and raw_res["sink_channel"].strip()
                    and type(raw_res["target_ref"]) is str
                    and raw_res["status"] in VALID_SINK_STATUSES
                    and _is_hex64(raw_res["content_sha256"])
                ):
                    sink_receipts.append(
                        {
                            "content_sha256": raw_res["content_sha256"],
                            "sink_channel": raw_res["sink_channel"],
                            "status": raw_res["status"],
                            "target_ref": raw_res["target_ref"],
                        }
                    )
                else:
                    raise FleetError("Sink returned malformed receipt dictionary.")
            except Exception as exc:
                sink_receipts.append(
                    {
                        "content_sha256": domain_digest(
                            FLEET_SINK_ERROR_DOMAIN,
                            {"error": str(exc), "sink_channel": sname},
                        ),
                        "sink_channel": sname,
                        "status": "FAILED",
                        "target_ref": "",
                    }
                )

        # 6. Finalize receipt with sink_receipts and self-verify fail-closed
        final_receipt = self._build_receipt(
            tick_seq=tick_seq,
            source_channels=source_channels,
            sink_channels=sink_channels,
            task_results=task_results,
            sink_receipts=sink_receipts,
        )
        ok, errs = verify_fleet_dispatch_receipt(final_receipt)
        if not ok:
            raise FleetError(f"Generated fleet dispatch receipt failed self-verification: {errs}")

        self._last_receipt_digest = final_receipt["receipt_digest"]
        self._last_receipt = final_receipt
        return copy.deepcopy(final_receipt)
