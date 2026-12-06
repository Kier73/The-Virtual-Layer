"""Stage 12 Pillar 2 Tests — Omnichannel Workspace, Calendar, Docs, Local & Agent-Spawner I/O."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any

import pytest

from adapters.fleet_io.agent_spawner import (
    AntigravityConversationSpawner,
    LocalSubprocessSpawner,
    validate_loopback_address,
)
from adapters.fleet_io.runner import main as runner_main, run_continuous_loop, run_fleet_tick
from adapters.fleet_io.workspace_io import (
    DEFAULT_GCPU_MAILBOX_FOLDER_ID,
    DEFAULT_GCPU_REGISTRY_ID,
    CalendarScheduleIngress,
    DocsDirectiveIngress,
    DriveMailboxIngress,
    DriveReceiptSink,
    GmailIngress,
    GoogleDocStatusSink,
    LocalQueueIngress,
    LocalStatusSink,
    SheetsQueueIngress,
    parse_vl_task_directives,
    render_fleet_status_markdown,
    run_workspace_cli,
    validate_a1_range,
    validate_calendar_id,
    validate_workspace_id,
)
from vl.authority import AuthorityRefusedError
from vl.fleet import (
    AgentSpawnerHook,
    ContinuousFleetEngine,
    FleetTask,
    StatusEgressSink,
    TaskIngressAdapter,
    verify_fleet_dispatch_receipt,
)

LIVE_FLEET_BOARD_DOC_ID = "1OR2hM-SR0Dujf5PwP50GQRKV-npPQFIOMV_C5mWjgL8"


# ---------------------------------------------------------------------------
# 1. Security & Fail-Closed Validation Tests
# ---------------------------------------------------------------------------


def test_workspace_id_and_range_validation_fail_closed() -> None:
    assert validate_workspace_id(DEFAULT_GCPU_MAILBOX_FOLDER_ID) == DEFAULT_GCPU_MAILBOX_FOLDER_ID
    assert validate_a1_range("Mailbox_Queue!A1:H50") == "Mailbox_Queue!A1:H50"
    assert validate_a1_range("'My Tab'!A1:Z100") == "'My Tab'!A1:Z100"
    assert validate_calendar_id("primary") == "primary"
    assert validate_calendar_id("kier73research@gmail.com") == "kier73research@gmail.com"

    for bad_id in ("", "short", "--help", "abc; rm -rf /", "../etc/passwd", "id with spaces"):
        with pytest.raises(AuthorityRefusedError):
            validate_workspace_id(bad_id)

    for bad_range in ("", "Sheet1", "Sheet1!A1;rm", "--flag!A1:B2"):
        with pytest.raises(AuthorityRefusedError):
            validate_a1_range(bad_range)

    for bad_cal in ("", "--calendar", "not an email", "foo@bar;rm"):
        with pytest.raises(AuthorityRefusedError):
            validate_calendar_id(bad_cal)


def test_cli_guard_refuses_destructive_and_non_allowlisted_commands() -> None:
    def _dummy_runner(cli: str, args: Any, timeout: float, account: str | None) -> tuple[int, str, str]:
        return (0, "ok", "")

    with pytest.raises(AuthorityRefusedError):
        run_workspace_cli("bash", ["readonly", "ls"], cli_runner=_dummy_runner)

    with pytest.raises(AuthorityRefusedError):
        run_workspace_cli("gdrive", ["mutate", "upload", "a.json"], allow_mutate=False, cli_runner=_dummy_runner)

    for cli, args in (
        ("gdrive", ["mutate", "trash", DEFAULT_GCPU_MAILBOX_FOLDER_ID]),
        ("gdrive", ["mutate", "empty-trash", "--confirm"]),
        ("gdocs", ["mutate", "delete-doc", LIVE_FLEET_BOARD_DOC_ID]),
        ("gdocs", ["mutate", "delete", LIVE_FLEET_BOARD_DOC_ID]),
        ("gsheets", ["mutate", "clear", DEFAULT_GCPU_REGISTRY_ID, "Sheet1!A1:B2"]),
        ("gcalendar", ["mutate", "delete", "ev123"]),
    ):
        with pytest.raises(AuthorityRefusedError):
            run_workspace_cli(cli, args, allow_mutate=True, cli_runner=_dummy_runner)


def test_loopback_address_guard_fail_closed() -> None:
    assert validate_loopback_address("127.0.0.1:42123") == ("127.0.0.1", 42123)
    assert validate_loopback_address("localhost:8080") == ("localhost", 8080)
    assert validate_loopback_address("[::1]:9000") == ("::1", 9000)

    for bad in (
        "",
        "http://127.0.0.1:8080",
        "192.168.1.5:8080",
        "10.0.0.1:443",
        "evil.example.com:80",
        "127.0.0.1:0",
        "127.0.0.1:70000",
        "127.0.0.1:8080/path",
        "user@127.0.0.1:8080",
    ):
        with pytest.raises(AuthorityRefusedError):
            validate_loopback_address(bad)


# ---------------------------------------------------------------------------
# 2. Offline Unit Tests for All 6 Ingress Adapters
# ---------------------------------------------------------------------------


def test_drive_mailbox_ingress_json_and_vl1_offline() -> None:
    listing = [
        {"id": "1AAAAAAAAAAAAAAA", "name": "fleet_task_001.json", "size": "120", "modifiedTime": "2026-12-06T12:00:00Z"},
        {"id": "1BBBBBBBBBBBBBBB", "name": "fleet_task_002.vl1", "size": "64", "modifiedTime": "2026-12-06T12:01:00Z"},
        {"id": "1CCCCCCCCCCCCCCC", "name": "unrelated_notes.json", "size": "50"},
    ]
    files = {
        "1AAAAAAAAAAAAAAA": json.dumps(
            {
                "task_id": "drive-sync-1",
                "kind": "status_sync",
                "priority": 15,
                "payload": {"note": "from drive"},
            }
        ).encode("utf-8"),
        "1BBBBBBBBBBBBBBB": b"VL1:eyJraW5kIjoic3RhdHVzX3N5bmMifQ",
    }

    def runner(cli: str, args: Any, timeout: float, account: str | None) -> tuple[int, str, str]:
        assert cli == "gdrive" and args[0] == "readonly"
        return (0, json.dumps(listing), "")

    ingress = DriveMailboxIngress(
        DEFAULT_GCPU_MAILBOX_FOLDER_ID,
        cli_runner=runner,
        file_downloader=lambda fid, max_b: files[fid],
    )
    assert isinstance(ingress, TaskIngressAdapter)
    tasks = ingress.poll()
    assert len(tasks) == 2
    assert tasks[0].task_id == "drive-sync-1"
    assert tasks[0].source_channel == "gdrive_mailbox"
    assert tasks[0].kind == "status_sync"
    assert tasks[1].kind == "vlkc_step"
    assert ingress.last_scan_summary["matched_task_files"] == 2


def test_calendar_schedule_ingress_offline() -> None:
    events = [
        {
            "id": "ev001",
            "status": "confirmed",
            "summary": "[VL-TASK] kind=status_sync id=cal-sync-1 priority=5",
            "description": "Scheduled fleet heartbeat",
            "updated": "2026-12-06T10:00:00Z",
            "htmlLink": "https://calendar.google.com/event?eid=ev001",
        },
        {
            "id": "ev002",
            "status": "cancelled",
            "summary": "[VL-TASK] kind=status_sync id=cal-cancelled",
        },
        {
            "id": "ev003",
            "status": "confirmed",
            "summary": "Regular Team Meeting",
            "description": "No directives here",
        },
    ]

    def runner(cli: str, args: Any, timeout: float, account: str | None) -> tuple[int, str, str]:
        assert cli == "gcalendar" and args[:2] == ["readonly", "events"]
        return (0, json.dumps(events), "")

    ingress = CalendarScheduleIngress(cli_runner=runner)
    assert isinstance(ingress, TaskIngressAdapter)
    tasks = ingress.poll()
    assert len(tasks) == 1
    assert tasks[0].task_id == "cal-sync-1"
    assert tasks[0].source_channel == "gcalendar_event"
    assert tasks[0].priority == 5
    assert tasks[0].payload["calendar_event_id"] == "ev001"


def test_docs_directive_ingress_ignores_syntax_help_and_parses_active() -> None:
    doc_text = "\n".join(
        [
            "# VL-E Continuous Fleet — Live Status & I/O Board",
            "## How to Submit Tasks (`[VL-TASK]` Syntax)",
            "[VL-TASK] kind=status_sync id=should-be-ignored-in-help",
            "```text",
            "[VL-TASK] kind=status_sync id=should-be-ignored-in-fence",
            "```",
            "## Active Directives",
            "[VL-TASK] kind=status_sync id=doc-live-1 priority=12 payload={\"note\":\"from doc\"}",
            '- [VL-TASK] {"task_id":"doc-live-2","kind":"agent_build","priority":25,"payload":{"prompt":"build X"}}',
        ]
    )

    def runner(cli: str, args: Any, timeout: float, account: str | None) -> tuple[int, str, str]:
        assert cli == "gdocs" and args[:2] == ["readonly", "read"]
        return (0, doc_text, "")

    ingress = DocsDirectiveIngress(LIVE_FLEET_BOARD_DOC_ID, cli_runner=runner)
    assert isinstance(ingress, TaskIngressAdapter)
    tasks = ingress.poll()
    assert [t.task_id for t in tasks] == ["doc-live-1", "doc-live-2"]
    assert tasks[0].payload["note"] == "from doc"
    assert tasks[1].kind == "agent_build"


def test_sheets_queue_ingress_canonical_and_mailbox_queue_offline() -> None:
    rows = [
        ["task_id", "kind", "status", "priority", "payload"],
        ["sh-1", "status_sync", "PENDING", "10", '{"note":"row1"}'],
        ["sh-2", "status_sync", "DONE", "20", '{"note":"row2"}'],
        ["sh-3", "custom_directive", "QUEUED", "30", '{"directive":"run audit"}'],
    ]

    def runner(cli: str, args: Any, timeout: float, account: str | None) -> tuple[int, str, str]:
        assert cli == "gsheets" and args[:2] == ["readonly", "read"]
        return (0, json.dumps(rows), "")

    ingress = SheetsQueueIngress(DEFAULT_GCPU_REGISTRY_ID, "Mailbox_Queue!A1:E20", cli_runner=runner)
    assert isinstance(ingress, TaskIngressAdapter)
    tasks = ingress.poll()
    assert [t.task_id for t in tasks] == ["sh-1", "sh-3"]
    assert tasks[0].source_channel == "gsheets_queue"


def test_local_queue_ingress_json_and_jsonl(tmp_path: Path) -> None:
    (tmp_path / "a_task.json").write_text(
        json.dumps({"task_id": "loc-1", "kind": "status_sync", "payload": {"note": "json"}}),
        encoding="utf-8",
    )
    (tmp_path / "b_tasks.jsonl").write_text(
        json.dumps({"task_id": "loc-2", "kind": "status_sync", "payload": {"note": "jsonl-1"}})
        + "\n{not valid json}\n"
        + json.dumps({"task_id": "loc-3", "kind": "status_sync", "payload": {"note": "jsonl-2"}})
        + "\n",
        encoding="utf-8",
    )
    ingress = LocalQueueIngress(tmp_path)
    assert isinstance(ingress, TaskIngressAdapter)
    tasks = ingress.poll()
    assert [t.task_id for t in tasks] == ["loc-1", "loc-2", "loc-3"]


def test_gmail_ingress_auth_required_and_signed_in_modes() -> None:
    def unsigned_runner(cli: str, args: Any, timeout: float, account: str | None) -> tuple[int, str, str]:
        return (1, "gmail: gmail/google needs authentication (not signed in).", "")

    gmail_unsigned = GmailIngress(cli_runner=unsigned_runner)
    assert gmail_unsigned.poll() == []
    assert gmail_unsigned.last_status["auth_required"] is True
    assert gmail_unsigned.last_status["available"] is False

    def signed_runner(cli: str, args: Any, timeout: float, account: str | None) -> tuple[int, str, str]:
        if args == ["--version"]:
            return (0, "gmail version 1.0", "")
        return (0, json.dumps([{"id": "m123", "subject": "[VL-TASK] kind=status_sync id=mail-1", "snippet": ""}]), "")

    gmail_signed = GmailIngress(cli_runner=signed_runner)
    tasks = gmail_signed.poll()
    assert len(tasks) == 1
    assert tasks[0].task_id == "mail-1"
    assert tasks[0].source_channel == "gmail_inbox"


# ---------------------------------------------------------------------------
# 3. Egress Sinks & Spawner Offline Tests
# ---------------------------------------------------------------------------


def test_gdoc_drive_and_local_sinks_offline(tmp_path: Path) -> None:
    calls: list[tuple[str, list[str]]] = []

    def mock_runner(cli: str, args: Any, timeout: float, account: str | None) -> tuple[int, str, str]:
        calls.append((cli, list(args)))
        if cli == "gdrive":
            return (0, "Uploaded file ID: 1ZZZZZZZZZZZZZZZZZZZZZZ", "")
        return (0, "Updated document", "")

    snapshot = {"fleet_id": "test-fleet", "tick_seq": 1, "wal_entry_count": 1, "wal_head_digest": "0" * 64}
    receipt = {
        "schema": "vl.fleet-dispatch.v1",
        "fleet_id": "test-fleet",
        "tick_seq": 1,
        "source_channels": ["local_file"],
        "sink_channels": ["gdocs_status_board", "gdrive_receipt", "local_status"],
        "tasks_ingested": 1,
        "tasks_deduplicated": 0,
        "tasks_executed": 1,
        "tasks_refused": 0,
        "wal_entry_count": 1,
        "wal_head_digest": "0" * 64,
        "task_results": [],
        "sink_receipts": [],
        "receipt_digest": "a" * 64,
    }

    gdoc_sink = GoogleDocStatusSink(LIVE_FLEET_BOARD_DOC_ID, cli_runner=mock_runner)
    drive_sink = DriveReceiptSink(DEFAULT_GCPU_MAILBOX_FOLDER_ID, cli_runner=mock_runner)
    local_sink = LocalStatusSink(tmp_path / "status")

    for s in (gdoc_sink, drive_sink, local_sink):
        assert isinstance(s, StatusEgressSink)

    r_doc = gdoc_sink.publish(snapshot, receipt)
    r_drv = drive_sink.publish(snapshot, receipt)
    r_loc = local_sink.publish(snapshot, receipt)

    assert r_doc["status"] == "SYNCED" and len(r_doc["content_sha256"]) == 64
    assert r_drv["status"] == "SYNCED" and "1ZZZZZZZZZZZZZZZZZZZZZZ" in r_drv["target_ref"]
    assert r_loc["status"] == "SYNCED"
    assert (tmp_path / "status" / "fleet_status.json").exists()
    assert (tmp_path / "status" / "FLEET_STATUS.md").exists()

    # Verify rendered markdown does not self-trigger DocsDirectiveIngress
    md = render_fleet_status_markdown(snapshot, receipt)
    assert parse_vl_task_directives(md, source_channel="gdocs_directive") == []
    assert calls[0][0] == "gdocs" and calls[0][1][:2] == ["mutate", "import-md"]
    assert calls[1][0] == "gdrive" and calls[1][1][:2] == ["mutate", "upload"]


def test_agent_spawners_offline_and_loopback_enforced() -> None:
    task = FleetTask(
        task_id="build-worker-1",
        source_channel="local_file",
        kind="agent_build",
        payload={"prompt": "Verify Stage 12 modules", "model": "flash"},
        idempotency_key="spawn-1",
    )

    dry_spawner = AntigravityConversationSpawner(dry_run=True)
    assert isinstance(dry_spawner, AgentSpawnerHook)
    dry_res = dry_spawner.spawn(task)
    assert dry_res["status"] == "DRY_RUN"
    assert dry_res["conversation_id"].startswith("dryrun-")

    captured: dict[str, Any] = {}

    def mock_http(url: str, headers: Any, body: bytes, timeout: float) -> tuple[int, bytes]:
        captured["url"] = url
        captured["headers"] = dict(headers)
        captured["body"] = json.loads(body.decode("utf-8"))
        return (200, json.dumps({"conversation": {"id": "conv-abc-123", "state": {"runState": "RUN_STATE_RUNNING"}}}).encode("utf-8"))

    live_mock_spawner = AntigravityConversationSpawner(
        ls_address="127.0.0.1:45555",
        csrf_token="secret-csrf-token",
        http_transport=mock_http,
    )
    res = live_mock_spawner.spawn(task)
    assert res["status"] == "SPAWNED"
    assert res["conversation_id"] == "conv-abc-123"
    assert captured["url"] == "http://127.0.0.1:45555/product.v1.ConversationService/CreateConversation"
    assert captured["headers"]["Connect-Protocol-Version"] == "1"
    assert captured["headers"]["x-antigravity-csrf-token"] == "secret-csrf-token"
    assert "secret-csrf-token" not in json.dumps(res)

    with pytest.raises(AuthorityRefusedError):
        AntigravityConversationSpawner(ls_address="192.168.0.10:8080", csrf_token="tok")

    sub_spawner = LocalSubprocessSpawner()
    sub_task = FleetTask(
        task_id="py-cli-1",
        source_channel="local_file",
        kind="custom_directive",
        payload={"command": [sys.executable, "-c", "print('hello-vl-fleet')"]},
        idempotency_key="sub-1",
    )
    sub_res = sub_spawner.spawn(sub_task)
    assert sub_res["status"] == "COMPLETED"
    assert sub_res["returncode"] == 0
    assert "hello-vl-fleet" in sub_res["stdout_preview"]

    bad_sub_task = FleetTask(
        task_id="bad-cli-1",
        source_channel="local_file",
        kind="custom_directive",
        payload={"command": ["cmd.exe", "/c", "echo nope"]},
        idempotency_key="sub-bad-1",
    )
    with pytest.raises(AuthorityRefusedError):
        sub_spawner.spawn(bad_sub_task)


# ---------------------------------------------------------------------------
# 4. End-to-End Engine & Runner CLI Integration
# ---------------------------------------------------------------------------


def test_continuous_engine_and_runner_cli_e2e(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    q_dir = tmp_path / "queue"
    s_dir = tmp_path / "status"
    wal_path = tmp_path / "wal.jsonl"
    q_dir.mkdir()

    (q_dir / "01_sync.json").write_text(
        json.dumps({"task_id": "cli-sync-1", "kind": "status_sync", "payload": {"note": "cli tick"}}),
        encoding="utf-8",
    )

    rc = runner_main(
        [
            "--once",
            "--fleet-id",
            "test-cli-fleet",
            "--wal-path",
            str(wal_path),
            "--local-queue-dir",
            str(q_dir),
            "--local-status-dir",
            str(s_dir),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    receipt = json.loads(out)
    ok, errs = verify_fleet_dispatch_receipt(receipt)
    assert ok, f"Receipt verification failed: {errs}"
    assert receipt["tasks_executed"] == 1
    assert receipt["tasks_deduplicated"] == 0

    # Second run against same WAL must deduplicate!
    engine = ContinuousFleetEngine(
        fleet_id="test-cli-fleet",
        wal_path=wal_path,
        ingresses=[LocalQueueIngress(q_dir)],
        sinks=[LocalStatusSink(s_dir)],
    )
    receipts = run_continuous_loop(engine, interval_seconds=0.0, max_ticks=2, sleep_fn=lambda _: None)
    assert len(receipts) == 2
    assert receipts[0]["tasks_deduplicated"] == 1
    assert receipts[0]["tasks_executed"] == 0
    assert run_fleet_tick(engine)["tasks_deduplicated"] == 1


# ---------------------------------------------------------------------------
# 5. Live READ-ONLY Google Workspace Integration Test
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not all(shutil.which(c) for c in ("gdrive", "gcalendar", "gdocs", "gsheets")),
    reason="Google Workspace CLIs not installed on PATH",
)
def test_live_readonly_google_workspace_fleet_tick(tmp_path: Path) -> None:
    drive_in = DriveMailboxIngress(DEFAULT_GCPU_MAILBOX_FOLDER_ID, max_items=15)
    cal_in = CalendarScheduleIngress(max_events=5)
    sheets_in = SheetsQueueIngress(DEFAULT_GCPU_REGISTRY_ID, "Mailbox_Queue!A1:H20")
    docs_in = DocsDirectiveIngress(LIVE_FLEET_BOARD_DOC_ID)
    gmail_in = GmailIngress()
    local_sink = LocalStatusSink(tmp_path / "live_status")

    engine = ContinuousFleetEngine(
        fleet_id="vl-stage12-live-readonly-test",
        wal_path=tmp_path / "live_wal.jsonl",
        ingresses=[drive_in, cal_in, sheets_in, docs_in, gmail_in],
        sinks=[local_sink],
    )
    engine.submit_task(
        FleetTask(
            task_id="live-ro-sync-1",
            source_channel="local_file",
            kind="status_sync",
            payload={"note": "live readonly integration"},
            idempotency_key="live-ro-sync-1",
        )
    )
    receipt = engine.tick()
    ok, errs = verify_fleet_dispatch_receipt(receipt)
    assert ok, f"Live readonly receipt invalid: {errs}"
    assert drive_in.last_scan_summary.get("status") == "ok"
    assert cal_in.last_scan_summary.get("status") == "ok"
    assert sheets_in.last_scan_summary.get("status") == "ok"
    assert docs_in.last_scan_summary.get("status") == "ok"
    assert docs_in.last_scan_summary.get("tasks_emitted") == 0
    assert (tmp_path / "live_status" / "fleet_status.json").exists()
