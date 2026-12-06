r"""Autonomous Agent Spawners (`adapters.fleet_io.agent_spawner`).

Provides `AgentSpawnerHook` implementations for Stage 12 continuous autonomous workers:
1. `AntigravityConversationSpawner`: spawns & inspects local Antigravity conversations via
   `ConversationService` (`http://<loopback>/product.v1.ConversationService/<Method>`) with
   a strict loopback host guard (`127.0.0.1`, `localhost`, `[::1]`) and CSRF header.
2. `LocalSubprocessSpawner`: launches headless local CLI workers with `shell=False`,
   strict executable allowlist, and bounded timeout/output capture.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any
import urllib.error
import urllib.request

from vl.authority import AuthorityRefusedError
from vl.canonical import sha256_hex

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_CONV_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{3,127}\Z")
_ALLOWED_MODELS: frozenset[str] = frozenset({"flash_lite", "flash", "pro"})

HTTPTransport = Callable[[str, Mapping[str, str], bytes, float], tuple[int, bytes]]


def validate_loopback_address(address: str) -> tuple[str, int]:
    """Strictly parse `host:port` (no scheme/path/userinfo) and enforce loopback-only host."""
    if type(address) is not str:
        raise AuthorityRefusedError(f"ANTIGRAVITY_LS_ADDRESS must be a string, got {type(address).__name__}.")
    raw = address.strip()
    if not raw or "://" in raw or "/" in raw or "?" in raw or "#" in raw or "@" in raw or any(ch.isspace() for ch in raw):
        raise AuthorityRefusedError(f"Refused malformed ConversationService address: {address!r}.")

    if raw.startswith("["):
        m = re.fullmatch(r"\[([0-9a-fA-F:]+)\]:(\d{1,5})", raw)
        if not m:
            raise AuthorityRefusedError(f"Refused invalid IPv6 address: {address!r}.")
        host, port_str = m.group(1).lower(), m.group(2)
    else:
        if raw.count(":") != 1:
            raise AuthorityRefusedError(f"Refused invalid host:port address: {address!r}.")
        host, port_str = raw.split(":", 1)
        host = host.lower()

    if host not in _LOOPBACK_HOSTS:
        raise AuthorityRefusedError(
            f"Refused non-loopback ConversationService host {host!r}; only 127.0.0.1, localhost, or [::1] allowed."
        )
    if not port_str.isdigit():
        raise AuthorityRefusedError(f"Refused non-numeric port in {address!r}.")
    port = int(port_str)
    if port < 1 or port > 65535:
        raise AuthorityRefusedError(f"Refused out-of-range port {port} in {address!r}.")
    return (host, port)


def _format_loopback_url(host: str, port: int, method: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{2,63}", method):
        raise AuthorityRefusedError(f"Invalid ConversationService method name: {method!r}.")
    host_part = f"[{host}]" if ":" in host else host
    return f"http://{host_part}:{port}/product.v1.ConversationService/{method}"


def _default_http_transport(
    url: str,
    headers: Mapping[str, str],
    body_bytes: bytes,
    timeout_seconds: float,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body_bytes, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_seconds)) as resp:
            return (int(resp.status), resp.read(1_048_576))
    except urllib.error.HTTPError as exc:
        return (int(exc.code), exc.read(65_536))


class AntigravityConversationSpawner:
    """`AgentSpawnerHook` backed by the local Antigravity `ConversationService` (loopback-only)."""

    def __init__(
        self,
        *,
        ls_address: str | None = None,
        csrf_token: str | None = None,
        project_id: str | None = None,
        default_model: str = "flash",
        default_tags: Sequence[str] = ("vl-fleet", "autonomous"),
        dry_run: bool = False,
        timeout_seconds: float = 15.0,
        http_transport: HTTPTransport | None = None,
    ) -> None:
        self._ls_address = ls_address if ls_address is not None else os.environ.get("ANTIGRAVITY_LS_ADDRESS", "")
        self._csrf_token = csrf_token if csrf_token is not None else os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "")
        self._project_id = project_id if project_id is not None else os.environ.get("ANTIGRAVITY_PROJECT_ID", "")
        self._default_model = str(default_model).strip() or "flash"
        self._default_tags = tuple(str(t).strip() for t in default_tags if str(t).strip())
        self._dry_run = bool(dry_run)
        self._timeout = float(timeout_seconds)
        self._http_transport = http_transport if http_transport is not None else _default_http_transport

        if self._ls_address:
            validate_loopback_address(self._ls_address)

    def _call(self, method: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not self._ls_address:
            raise AuthorityRefusedError("ANTIGRAVITY_LS_ADDRESS is not set.")
        host, port = validate_loopback_address(self._ls_address)
        if not self._csrf_token:
            raise AuthorityRefusedError("ANTIGRAVITY_CSRF_TOKEN is not set.")

        url = _format_loopback_url(host, port, method)
        body_bytes = json.dumps(dict(payload), sort_keys=True).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": self._csrf_token,
        }
        status, resp_bytes = self._http_transport(url, headers, body_bytes, self._timeout)
        if status < 200 or status >= 300:
            raise RuntimeError(f"ConversationService/{method} failed with HTTP {status}.")
        if not resp_bytes:
            return {}
        parsed = json.loads(resp_bytes.decode("utf-8", errors="replace"))
        return parsed if isinstance(parsed, dict) else {"raw": parsed}

    def spawn(self, task: Any) -> dict[str, Any]:
        """Spawn an autonomous Antigravity worker conversation for `task`."""
        task_id = str(getattr(task, "task_id", "unknown"))
        kind = str(getattr(task, "kind", "agent_build"))
        source_channel = str(getattr(task, "source_channel", "unknown"))
        payload = dict(getattr(task, "payload", {}) or {})

        title = str(payload.get("title") or f"VL-Fleet Worker: {task_id} ({kind})")[:160]
        model = str(payload.get("model") or self._default_model).strip()
        if model not in _ALLOWED_MODELS and not re.fullmatch(r"[A-Za-z0-9._:/-]{2,64}", model):
            raise AuthorityRefusedError(f"Refused invalid model identifier: {model!r}.")
        prompt_text = str(
            payload.get("prompt")
            or payload.get("directive")
            or f"Execute VL-E fleet task {task_id} (kind={kind}, source={source_channel}): {json.dumps(payload, sort_keys=True)}"
        )
        tags = sorted(set(self._default_tags) | {f"kind:{kind}", f"source:{source_channel}"})

        req_body: dict[str, Any] = {
            "title": title,
            "model": model,
            "tags": tags,
            "prompt": [{"text": prompt_text}],
        }
        if self._project_id:
            req_body["projectId"] = self._project_id

        if self._dry_run:
            digest = sha256_hex(json.dumps(req_body, sort_keys=True).encode("utf-8"))
            return {
                "spawner": "antigravity_conversation",
                "status": "DRY_RUN",
                "task_id": task_id,
                "conversation_id": f"dryrun-{digest[:16]}",
                "model": model,
                "title": title,
                "tags": tags,
                "request_digest": digest,
            }

        resp = self._call("CreateConversation", req_body)
        conv = resp.get("conversation", resp) if isinstance(resp, Mapping) else {}
        conv_id = str(conv.get("id") or "") if isinstance(conv, Mapping) else ""
        run_state = ""
        if isinstance(conv, Mapping) and isinstance(conv.get("state"), Mapping):
            run_state = str(conv["state"].get("runState") or "")
        return {
            "spawner": "antigravity_conversation",
            "status": "SPAWNED",
            "task_id": task_id,
            "conversation_id": conv_id,
            "run_state": run_state or "RUN_STATE_RUNNING",
            "model": model,
            "title": title,
            "tags": tags,
        }

    def list_workers(self, *, tags: Sequence[str] | None = None, page_size: int = 20) -> list[dict[str, Any]]:
        """List fleet worker conversations via `ListConversations`."""
        if self._dry_run:
            return []
        body: dict[str, Any] = {
            "pageSize": max(1, min(100, int(page_size))),
            "includeArchived": False,
        }
        if tags:
            body["tags"] = [str(t) for t in tags]
        elif self._default_tags:
            body["tags"] = list(self._default_tags)
        if self._project_id:
            body["projectId"] = self._project_id
        resp = self._call("ListConversations", body)
        convs = resp.get("conversations", [])
        return [dict(c) for c in convs if isinstance(c, Mapping)]

    def get_worker(self, conversation_id: str) -> dict[str, Any]:
        """Inspect a single worker conversation via `GetConversation`."""
        if type(conversation_id) is not str or _CONV_ID_RE.fullmatch(conversation_id) is None:
            raise AuthorityRefusedError(f"Invalid conversation_id: {conversation_id!r}.")
        if self._dry_run:
            return {"id": conversation_id, "state": {"runState": "RUN_STATE_IDLE"}, "dry_run": True}
        return self._call("GetConversation", {"conversationId": conversation_id})


class LocalSubprocessSpawner:
    """Headless local CLI worker spawner (`shell=False`, strict executable allowlist)."""

    def __init__(
        self,
        *,
        allowed_executables: Sequence[str] | None = None,
        cwd: str | Path | None = None,
        timeout_seconds: float = 30.0,
        max_output_bytes: int = 65_536,
        dry_run: bool = False,
    ) -> None:
        base_allowed = {Path(sys.executable).name.lower(), "python", "python3", "python.exe"}
        if allowed_executables is not None:
            base_allowed = {str(e).strip().lower() for e in allowed_executables if str(e).strip()}
        self._allowed = frozenset(base_allowed)
        self._cwd = str(Path(cwd)) if cwd is not None else None
        self._timeout = float(timeout_seconds)
        self._max_output_bytes = max(256, int(max_output_bytes))
        self._dry_run = bool(dry_run)

    def spawn(self, task: Any) -> dict[str, Any]:
        task_id = str(getattr(task, "task_id", "unknown"))
        payload = dict(getattr(task, "payload", {}) or {})
        command = payload.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(c, str) and c for c in command):
            raise AuthorityRefusedError("LocalSubprocessSpawner requires payload.command as a non-empty list[str].")

        exe_raw = command[0]
        exe_name = Path(exe_raw).name.lower()
        if exe_name not in self._allowed:
            raise AuthorityRefusedError(
                f"Refused executable {exe_raw!r}; allowed executables: {sorted(self._allowed)}."
            )

        if self._dry_run:
            return {
                "spawner": "local_subprocess",
                "status": "DRY_RUN",
                "task_id": task_id,
                "command": list(command),
                "returncode": 0,
            }

        resolved = exe_raw if Path(exe_raw).is_file() else (shutil.which(exe_raw) or "")
        if not resolved:
            raise AuthorityRefusedError(f"Executable {exe_raw!r} not found.")

        proc = subprocess.run(
            [resolved, *command[1:]],
            cwd=self._cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self._timeout,
            shell=False,
        )
        stdout = (proc.stdout or "")[: self._max_output_bytes]
        stderr = (proc.stderr or "")[: self._max_output_bytes]
        return {
            "spawner": "local_subprocess",
            "status": "COMPLETED" if proc.returncode == 0 else "FAILED",
            "task_id": task_id,
            "returncode": int(proc.returncode),
            "stdout_sha256": sha256_hex(stdout.encode("utf-8")),
            "stderr_sha256": sha256_hex(stderr.encode("utf-8")),
            "stdout_preview": stdout[:512],
        }
