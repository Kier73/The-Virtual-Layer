"""Stage 12 Pillar 1 tests — Continuous Autonomous Fleet Kernel & Idempotent WAL Dispatcher."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from vl.canonical import GENESIS_DIGEST, domain_digest, sha256_hex
from vl.capsule import KeyStateCapsule, LocalMemoryBudget
from vl.fleet import (
    FLEET_DISPATCH_KEYS,
    FLEET_DISPATCH_SCHEMA,
    AgentSpawnerHook,
    ContinuousFleetEngine,
    FleetError,
    FleetTask,
    FleetWALError,
    PersistentFleetWAL,
    StatusEgressSink,
    TaskIngressAdapter,
    validate_fleet_task,
    verify_fleet_dispatch_receipt,
)
from vl.triad import EpistemicStatus


class _StaticIngress:
    def __init__(self, channel_name: str, tasks: list[Any]) -> None:
        self.channel_name = channel_name
        self._tasks = list(tasks)

    def poll(self) -> list[Any]:
        return list(self._tasks)


class _RecordingSink:
    def __init__(self, sink_name: str, *, target_ref: str = "mem://board") -> None:
        self.sink_name = sink_name
        self.target_ref = target_ref
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def publish(self, snapshot: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((snapshot, receipt))
        return {
            "content_sha256": sha256_hex(f"{self.sink_name}:{receipt['receipt_digest']}".encode("utf-8")),
            "sink_channel": self.sink_name,
            "status": "SYNCED",
            "target_ref": self.target_ref,
        }


class _FailingSink:
    sink_name = "broken_sink"

    def publish(self, snapshot: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("simulated network outage")


class _CountingSpawner:
    def __init__(self, *, refuse_prefix: str = "") -> None:
        self.calls: list[str] = []
        self._refuse_prefix = refuse_prefix

    def spawn(self, task: FleetTask) -> dict[str, Any]:
        self.calls.append(task.task_id)
        if self._refuse_prefix and task.task_id.startswith(self._refuse_prefix):
            return {"reason": "policy refusal", "status": "REFUSED"}
        return {
            "agent_worker": f"worker-{task.task_id}",
            "kind": task.kind,
            "spawned": True,
            "task_id": task.task_id,
        }


def _make_lcg_capsule() -> KeyStateCapsule:
    return KeyStateCapsule(
        capsule_id="cap-stage12-test",
        substrate="lcg_mod",
        epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
        observable_time={"clock_id": "stage12-step", "origin": 0, "stride": 1, "tick": 0},
        intention_scope="stage12:fleet:test",
        state={"x_dec": "7"},
        law={"a_dec": "1103515245", "c_dec": "12345", "modulus_dec": "2147483648"},
        external_anchors=(),
        local_memory_budget=LocalMemoryBudget(max_local_bytes=4096, resident_bytes=128),
        parent_capsule_digest=GENESIS_DIGEST,
    )


# ============================================================================
# 1. FleetTask & Fail-Closed Validation
# ============================================================================

def test_fleet_task_roundtrip_and_protocols() -> None:
    task = FleetTask(
        task_id="t-001",
        source_channel="http_daemon",
        kind="status_sync",
        payload={"note": "heartbeat"},
        idempotency_key="idem-001",
        priority=10,
        created_utc="2026-12-06T21:00:00Z",
    )
    as_dict = task.to_dict()
    rebuilt = FleetTask.from_dict(as_dict)
    assert rebuilt == task
    assert validate_fleet_task(as_dict) == task
    assert isinstance(_StaticIngress("local_file", []), TaskIngressAdapter)
    assert isinstance(_RecordingSink("local_status"), StatusEgressSink)
    assert isinstance(_CountingSpawner(), AgentSpawnerHook)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"task_id": ""},
        {"source_channel": "slack_bot"},
        {"kind": "rm_rf_root"},
        {"payload": {"temp": 3.14}},  # float forbidden in canonical-metadata-v1
        {"payload": {"caf\u00e9": 1}},  # non-ASCII key forbidden
        {"idempotency_key": "   "},
        {"priority": True},  # bool is not exact int
    ],
)
def test_fleet_task_fail_closed_validation(bad_kwargs: dict[str, Any]) -> None:
    base: dict[str, Any] = {
        "task_id": "t-bad",
        "source_channel": "local_file",
        "kind": "status_sync",
        "payload": {},
        "idempotency_key": "idem-bad",
        "priority": 50,
        "created_utc": "",
    }
    base.update(bad_kwargs)
    with pytest.raises(FleetError):
        FleetTask(**base)


# ============================================================================
# 2. PersistentFleetWAL Crash-Restart Deduplication & Tamper Rejection
# ============================================================================

def test_wal_crash_restart_deduplication_and_torn_tail_recovery(tmp_path: Path) -> None:
    wal_path = tmp_path / "fleet.wal.jsonl"
    spawner = _CountingSpawner()
    engine1 = ContinuousFleetEngine("fleet-alpha", wal_path, spawner=spawner)

    t1 = FleetTask(
        task_id="t-build-1",
        source_channel="gdocs_directive",
        kind="agent_build",
        payload={"target": "stage12"},
        idempotency_key="idem-build-1",
        priority=20,
    )
    engine1.submit_task(t1)
    r1 = engine1.tick()

    ok, errs = verify_fleet_dispatch_receipt(r1)
    assert ok, errs
    assert r1["tasks_ingested"] == 1
    assert r1["tasks_executed"] == 1
    assert r1["tasks_deduplicated"] == 0
    assert r1["tasks_refused"] == 0
    assert r1["wal_entry_count"] == 1
    assert r1["wal_head_digest"] != GENESIS_DIGEST
    assert spawner.calls == ["t-build-1"]

    # Simulate a crash that left a torn partial JSON line at EOF (no trailing newline)
    with open(wal_path, "ab") as fh:
        fh.write(b'{"seq":2,"task_id":"torn-crash')

    # Restart a brand-new engine instance on the same WAL path
    spawner2 = _CountingSpawner()
    engine2 = ContinuousFleetEngine("fleet-alpha", wal_path, spawner=spawner2)
    assert engine2.wal.entry_count == 1
    assert engine2.wal.head_digest == r1["wal_head_digest"]

    # Re-submit the exact same idempotency_key -> MUST be DEDUPLICATED and NOT re-executed
    engine2.submit_task(t1)
    r2 = engine2.tick()

    ok2, errs2 = verify_fleet_dispatch_receipt(r2)
    assert ok2, errs2
    assert r2["tasks_ingested"] == 1
    assert r2["tasks_executed"] == 0
    assert r2["tasks_deduplicated"] == 1
    assert r2["tasks_refused"] == 0
    assert r2["wal_entry_count"] == 1
    assert r2["wal_head_digest"] == r1["wal_head_digest"]
    assert r2["task_results"][0]["status"] == "DEDUPLICATED"
    assert r2["task_results"][0]["output_digest"] == r1["task_results"][0]["output_digest"]
    assert spawner2.calls == []  # never re-executed!


def test_wal_rejects_tampered_entry_fail_closed(tmp_path: Path) -> None:
    wal_path = tmp_path / "tampered.wal.jsonl"
    wal = PersistentFleetWAL(wal_path)
    t = FleetTask(
        task_id="t-1",
        source_channel="local_file",
        kind="status_sync",
        payload={},
        idempotency_key="idem-1",
    )
    wal.append(t, "EXECUTED", "a" * 64)
    ok, errs = wal.verify_chain()
    assert ok, errs

    # Tamper with task_id inside the committed WAL line
    raw = wal_path.read_text(encoding="utf-8")
    tampered = raw.replace('"task_id":"t-1"', '"task_id":"t-9"')
    wal_path.write_text(tampered, encoding="utf-8")

    with pytest.raises(FleetWALError):
        PersistentFleetWAL(wal_path)


# ============================================================================
# 3. Native Executors: vlkc_step + sheaf_audit + status_sync + spawner
# ============================================================================

def test_native_vlkc_step_and_sheaf_audit_execution(tmp_path: Path) -> None:
    wal_path = tmp_path / "native.wal.jsonl"
    sink = _RecordingSink("local_status", target_ref=str(tmp_path / "status.json"))
    engine = ContinuousFleetEngine("fleet-native", wal_path, sinks=[sink])

    cap = _make_lcg_capsule()
    # 1. Full capsule dict vlkc_step
    engine.submit_task(
        FleetTask(
            task_id="t-vlkc-capsule",
            source_channel="http_daemon",
            kind="vlkc_step",
            payload={"capsule": cap.to_dict(), "delta_steps": 5, "interpreter": "python"},
            idempotency_key="idem-vlkc-cap",
            priority=10,
        )
    )
    # 2. Shorthand LCG vlkc_step
    engine.submit_task(
        FleetTask(
            task_id="t-vlkc-short",
            source_channel="gdrive_mailbox",
            kind="vlkc_step",
            payload={"a": 1103515245, "c": 12345, "delta_steps": 3, "interpreter": "python", "modulus": 2147483648, "x0": 42},
            idempotency_key="idem-vlkc-short",
            priority=15,
        )
    )
    # 3. Binary vlkc_hex step
    engine.submit_task(
        FleetTask(
            task_id="t-vlkc-hex",
            source_channel="local_file",
            kind="vlkc_step",
            payload={"delta_steps": 2, "interpreter": "python", "vlkc_hex": cap.to_vlkc_binary().hex()},
            idempotency_key="idem-vlkc-hex",
            priority=18,
        )
    )
    # 4. Sheaf audit (split-brain detection via vl.cloud_coherence)
    engine.submit_task(
        FleetTask(
            task_id="t-sheaf",
            source_channel="gsheets_queue",
            kind="sheaf_audit",
            payload={
                "surfaces": [
                    {"generation": 24, "plane": "sheets", "state_digest": "1" * 64, "surface_id": "sheets:Lineage_HighWater"},
                    {"generation": 23, "plane": "drive", "state_digest": "2" * 64, "surface_id": "drive:BOOT_HEAD"},
                ],
                "constraints": [
                    {
                        "description": "HighWater vs BOOT_HEAD generation coherence",
                        "dst_surface": "drive:BOOT_HEAD",
                        "edge_id": "e:hw-boot",
                        "enforce_digest": False,
                        "src_surface": "sheets:Lineage_HighWater",
                    }
                ],
            },
            idempotency_key="idem-sheaf",
            priority=20,
        )
    )
    # 5. status_sync
    engine.submit_task(
        FleetTask(
            task_id="t-sync",
            source_channel="gcalendar_event",
            kind="status_sync",
            payload={"note": "hourly check"},
            idempotency_key="idem-sync",
            priority=30,
        )
    )

    receipt = engine.tick()
    ok, errs = verify_fleet_dispatch_receipt(receipt)
    assert ok, errs
    assert set(receipt.keys()) == FLEET_DISPATCH_KEYS
    assert receipt["schema"] == FLEET_DISPATCH_SCHEMA
    assert receipt["tasks_ingested"] == 5
    assert receipt["tasks_executed"] == 5
    assert receipt["tasks_deduplicated"] == 0
    assert receipt["tasks_refused"] == 0
    assert receipt["wal_entry_count"] == 5
    assert [r["task_id"] for r in receipt["task_results"]] == [
        "t-vlkc-capsule",
        "t-vlkc-short",
        "t-vlkc-hex",
        "t-sheaf",
        "t-sync",
    ]
    assert len(receipt["sink_receipts"]) == 1
    assert receipt["sink_receipts"][0]["status"] == "SYNCED"
    assert len(sink.calls) == 1
    # Verify the pre-sink receipt passed to sink.publish was itself valid
    pre_ok, pre_errs = verify_fleet_dispatch_receipt(sink.calls[0][1])
    assert pre_ok, pre_errs


# ============================================================================
# 4. Fail-Closed Refusals, Failing Sinks, and Deterministic Priority Ordering
# ============================================================================

def test_fail_closed_refusal_and_failing_sink_isolation(tmp_path: Path) -> None:
    wal_path = tmp_path / "refusal.wal.jsonl"
    bad_ingress = _StaticIngress(
        "local_file",
        [
            # Valid unhandled task (no spawner)
            FleetTask(
                task_id="t-agent-no-spawner",
                source_channel="local_file",
                kind="agent_build",
                payload={"goal": "build"},
                idempotency_key="idem-no-spawner",
                priority=5,
            ),
            # Valid malformed vlkc_step payload
            FleetTask(
                task_id="t-vlkc-empty",
                source_channel="local_file",
                kind="vlkc_step",
                payload={},
                idempotency_key="idem-vlkc-empty",
                priority=6,
            ),
            # Unhandled verilog_synth
            FleetTask(
                task_id="t-verilog",
                source_channel="local_file",
                kind="verilog_synth",
                payload={"module": "alu"},
                idempotency_key="idem-verilog",
                priority=7,
            ),
            # Raw malformed dict from ingress (invalid kind)
            {
                "task_id": "t-malformed-ingress",
                "source_channel": "local_file",
                "kind": "not_a_real_kind",
                "payload": {},
                "idempotency_key": "idem-malformed",
            },
        ],
    )
    engine = ContinuousFleetEngine(
        "fleet-refuse",
        wal_path,
        ingresses=[bad_ingress],
        sinks=[_FailingSink()],
        spawner=None,
    )

    receipt = engine.tick()
    ok, errs = verify_fleet_dispatch_receipt(receipt)
    assert ok, errs
    assert receipt["tasks_ingested"] == 4
    assert receipt["tasks_executed"] == 0
    assert receipt["tasks_deduplicated"] == 0
    assert receipt["tasks_refused"] == 4
    assert receipt["wal_entry_count"] == 0
    assert receipt["wal_head_digest"] == GENESIS_DIGEST
    assert receipt["sink_receipts"][0]["sink_channel"] == "broken_sink"
    assert receipt["sink_receipts"][0]["status"] == "FAILED"


def test_deterministic_priority_ordering_and_receipt_reproducibility(tmp_path: Path) -> None:
    def _run_once(subdir: Path) -> dict[str, Any]:
        engine = ContinuousFleetEngine("fleet-det", subdir / "wal.jsonl")
        tasks = [
            FleetTask("t-b", "http_daemon", "status_sync", {"note": "b"}, "k-b", priority=50),
            FleetTask("t-a", "http_daemon", "status_sync", {"note": "a"}, "k-a", priority=50),
            FleetTask("t-z", "local_file", "status_sync", {"note": "z"}, "k-z", priority=10),
        ]
        for t in tasks:
            engine.submit_task(t)
        return engine.tick()

    r1 = _run_once(tmp_path / "run1")
    r2 = _run_once(tmp_path / "run2")
    assert r1 == r2
    assert r1["receipt_digest"] == r2["receipt_digest"]
    assert [x["task_id"] for x in r1["task_results"]] == ["t-z", "t-a", "t-b"]


# ============================================================================
# 5. Tamper Rejection on `vl.fleet-dispatch.v1` Receipts
# ============================================================================

def test_verify_fleet_dispatch_receipt_rejects_tampering(tmp_path: Path) -> None:
    engine = ContinuousFleetEngine("fleet-tamper", tmp_path / "wal.jsonl")
    engine.submit_task(
        FleetTask("t-ok", "http_daemon", "status_sync", {"note": "ok"}, "k-ok")
    )
    receipt = engine.tick()
    ok, errs = verify_fleet_dispatch_receipt(receipt)
    assert ok, errs

    # 1. Tamper receipt_digest
    bad1 = copy.deepcopy(receipt)
    bad1["receipt_digest"] = "0" * 64
    ok1, _ = verify_fleet_dispatch_receipt(bad1)
    assert not ok1

    # 2. Tamper count without matching task_results (even if digest is recomputed!)
    bad2 = copy.deepcopy(receipt)
    bad2["tasks_executed"] = 99
    body2 = {k: v for k, v in bad2.items() if k != "receipt_digest"}
    bad2["receipt_digest"] = domain_digest(FLEET_DISPATCH_SCHEMA, body2)
    ok2, errs2 = verify_fleet_dispatch_receipt(bad2)
    assert not ok2
    assert any("tasks_executed" in e for e in errs2)

    # 3. Unsorted source_channels
    bad3 = copy.deepcopy(receipt)
    bad3["source_channels"] = ["local_file", "http_daemon"]
    body3 = {k: v for k, v in bad3.items() if k != "receipt_digest"}
    bad3["receipt_digest"] = domain_digest(FLEET_DISPATCH_SCHEMA, body3)
    ok3, errs3 = verify_fleet_dispatch_receipt(bad3)
    assert not ok3
    assert any("source_channels" in e for e in errs3)

    # 4. Float injected (violates canonical-metadata-v1)
    bad4 = copy.deepcopy(receipt)
    bad4["tick_seq"] = 1.0  # type: ignore[assignment]
    ok4, _ = verify_fleet_dispatch_receipt(bad4)
    assert not ok4

    # 5. Extra key
    bad5 = copy.deepcopy(receipt)
    bad5["unexpected"] = True
    ok5, _ = verify_fleet_dispatch_receipt(bad5)
    assert not ok5


def test_status_snapshot_tracks_live_metrics(tmp_path: Path) -> None:
    engine = ContinuousFleetEngine(
        "fleet-snap",
        tmp_path / "wal.jsonl",
        ingresses=[_StaticIngress("gdrive_mailbox", [])],
        sinks=[_RecordingSink("gdocs_status")],
    )
    snap0 = engine.status_snapshot()
    assert snap0["fleet_id"] == "fleet-snap"
    assert snap0["tick_seq"] == 0
    assert snap0["wal_entry_count"] == 0
    assert snap0["wal_head_digest"] == GENESIS_DIGEST
    assert snap0["pending_count"] == 0
    assert snap0["last_receipt_digest"] == GENESIS_DIGEST
    assert snap0["source_channels"] == ["gdrive_mailbox"]
    assert snap0["sink_channels"] == ["gdocs_status"]

    engine.submit_task(
        FleetTask("t-snap", "http_daemon", "status_sync", {}, "k-snap")
    )
    assert engine.status_snapshot()["pending_count"] == 1

    r = engine.tick()
    snap1 = engine.status_snapshot()
    assert snap1["tick_seq"] == 1
    assert snap1["wal_entry_count"] == 1
    assert snap1["pending_count"] == 0
    assert snap1["last_receipt_digest"] == r["receipt_digest"]
