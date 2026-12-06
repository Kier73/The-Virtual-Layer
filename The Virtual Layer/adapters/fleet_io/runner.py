r"""Continuous Fleet Runner CLI (`adapters.fleet_io.runner`).

Usage:
    python -m adapters.fleet_io.runner --once
    python -m adapters.fleet_io.runner --interval 60 --gdoc-id <DOC_ID>
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
from pathlib import Path
import sys
import time
from typing import Any

from adapters.fleet_io.agent_spawner import AntigravityConversationSpawner
from adapters.fleet_io.workspace_io import (
    DEFAULT_GCPU_MAILBOX_FOLDER_ID,
    DEFAULT_GCPU_REGISTRY_ID,
    DEFAULT_SHEETS_QUEUE_RANGE,
    CalendarScheduleIngress,
    DocsDirectiveIngress,
    DriveMailboxIngress,
    DriveReceiptSink,
    GmailIngress,
    GoogleDocStatusSink,
    LocalQueueIngress,
    LocalStatusSink,
    SheetsQueueIngress,
)


def build_default_engine(
    *,
    fleet_id: str = "vl-continuous-fleet",
    wal_path: str | Path = "fleet_wal.jsonl",
    local_queue_dir: str | Path | None = None,
    local_status_dir: str | Path | None = None,
    drive_mailbox_folder_id: str | None = None,
    gdoc_id: str | None = None,
    gsheets_id: str | None = None,
    gsheets_range: str = DEFAULT_SHEETS_QUEUE_RANGE,
    enable_gcalendar: bool = False,
    enable_gmail: bool = False,
    enable_drive_receipts: bool = False,
    drive_receipt_folder_id: str = DEFAULT_GCPU_MAILBOX_FOLDER_ID,
    enable_spawner_dry_run: bool = True,
    account: str | None = None,
) -> Any:
    """Assemble a `vl.fleet.ContinuousFleetEngine` with the requested omnichannel adapters."""
    from vl.fleet import ContinuousFleetEngine  # type: ignore[import-not-found]

    ingresses: list[Any] = []
    sinks: list[Any] = []

    if local_queue_dir is not None:
        ingresses.append(LocalQueueIngress(local_queue_dir))
    if drive_mailbox_folder_id is not None:
        ingresses.append(DriveMailboxIngress(drive_mailbox_folder_id, account=account))
    if enable_gcalendar:
        ingresses.append(CalendarScheduleIngress(account=account))
    if gdoc_id is not None:
        ingresses.append(DocsDirectiveIngress(gdoc_id, account=account))
    if gsheets_id is not None:
        ingresses.append(SheetsQueueIngress(gsheets_id, gsheets_range, account=account))
    if enable_gmail:
        ingresses.append(GmailIngress(account=account))

    if local_status_dir is not None:
        sinks.append(LocalStatusSink(local_status_dir))
    if gdoc_id is not None:
        sinks.append(GoogleDocStatusSink(gdoc_id, account=account))
    if enable_drive_receipts:
        sinks.append(DriveReceiptSink(drive_receipt_folder_id, account=account))

    spawner = AntigravityConversationSpawner(dry_run=enable_spawner_dry_run)
    return ContinuousFleetEngine(
        fleet_id=fleet_id,
        wal_path=Path(wal_path),
        ingresses=ingresses,
        sinks=sinks,
        spawner=spawner,
    )


def run_fleet_tick(engine: Any, *, extra_tasks: Sequence[Any] | None = None) -> dict[str, Any]:
    """Submit any optional direct tasks and execute a single deterministic fleet tick."""
    if extra_tasks:
        for task in extra_tasks:
            engine.submit_task(task)
    receipt = engine.tick()
    return dict(receipt)


def run_continuous_loop(
    engine: Any,
    *,
    interval_seconds: float = 60.0,
    max_ticks: int | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Run the fleet engine continuously (or for `max_ticks` iterations)."""
    if interval_seconds < 0:
        raise ValueError("interval_seconds must be >= 0.")
    receipts: list[dict[str, Any]] = []
    tick_count = 0
    while True:
        receipts.append(run_fleet_tick(engine))
        tick_count += 1
        if max_ticks is not None and tick_count >= max_ticks:
            break
        sleep_fn(float(interval_seconds))
    return receipts


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m adapters.fleet_io.runner",
        description="VL-E Stage 12 Continuous Fleet Runner (Omnichannel Workspace + Local I/O).",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Run a single fleet tick and exit.")
    mode.add_argument("--interval", type=float, default=60.0, help="Polling interval in seconds (default: 60).")
    p.add_argument("--max-ticks", type=int, default=None, help="Maximum number of ticks before exiting.")
    p.add_argument("--fleet-id", type=str, default="vl-continuous-fleet", help="Fleet identifier.")
    p.add_argument("--wal-path", type=str, default="fleet_wal.jsonl", help="Path to persistent WAL JSONL file.")
    p.add_argument("--local-queue-dir", type=str, default=None, help="Local directory to poll for JSON/JSONL tasks.")
    p.add_argument("--local-status-dir", type=str, default=None, help="Local directory to write fleet_status.json + FLEET_STATUS.md.")
    p.add_argument("--drive-mailbox-folder", type=str, default=None, help="Google Drive mailbox folder ID to scan.")
    p.add_argument("--gdoc-id", type=str, default=None, help="Live Google Doc status & directive board ID.")
    p.add_argument("--gsheets-id", type=str, default=None, help="Google Sheet queue spreadsheet ID.")
    p.add_argument("--gsheets-range", type=str, default=DEFAULT_SHEETS_QUEUE_RANGE, help="Google Sheet A1 range.")
    p.add_argument("--enable-gcalendar", action="store_true", help="Enable Google Calendar [VL-TASK] ingress.")
    p.add_argument("--enable-gmail", action="store_true", help="Enable Gmail [VL-TASK] ingress (stubbed if unsigned).")
    p.add_argument("--enable-drive-receipts", action="store_true", help="Upload canonical dispatch receipts to Drive mailbox.")
    p.add_argument("--drive-receipt-folder", type=str, default=DEFAULT_GCPU_MAILBOX_FOLDER_ID, help="Target Drive folder for receipts.")
    p.add_argument("--account", type=str, default=None, help="Optional AGY_ACCOUNT email override.")
    p.add_argument("--json", action="store_true", help="Print JSON output.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    engine = build_default_engine(
        fleet_id=args.fleet_id,
        wal_path=args.wal_path,
        local_queue_dir=args.local_queue_dir,
        local_status_dir=args.local_status_dir,
        drive_mailbox_folder_id=args.drive_mailbox_folder,
        gdoc_id=args.gdoc_id,
        gsheets_id=args.gsheets_id,
        gsheets_range=args.gsheets_range,
        enable_gcalendar=args.enable_gcalendar,
        enable_gmail=args.enable_gmail,
        enable_drive_receipts=args.enable_drive_receipts,
        drive_receipt_folder_id=args.drive_receipt_folder,
        account=args.account,
    )

    if args.once:
        receipt = run_fleet_tick(engine)
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0

    receipts = run_continuous_loop(
        engine,
        interval_seconds=args.interval,
        max_ticks=args.max_ticks,
    )
    if args.json:
        print(json.dumps(receipts, indent=2, sort_keys=True))
    else:
        for r in receipts:
            print(f"tick={r.get('tick_seq')} digest={r.get('receipt_digest')} executed={r.get('tasks_executed')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
