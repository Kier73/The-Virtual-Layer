"""Stage 16 Pillar 1 Verification Suite — Crash-Safe Persistent Workbench Sessions & Revision-Pinned Handles.

Proves:
1. Genuine `subprocess.Popen` + `proc.kill()` hard-kill recovery at the post-commit / pre-publish
   cut with `backend_calls == 1` (zero re-execution) and torn journal-tail truncation.
2. SQLite monotonic anti-rollback lineage (`RecoveryLineageConflict` on checkpoint rollback).
3. Stale `RevisionPin` drift refusal (`SourcePinDriftError`) on local & remote handles plus
   automatic `SGL-001` implication-edge invalidation.
4. DCP-002 / DCP-003 3-revision admission law (`task_sufficient` vs `transition_congruent` vs `refused`,
   with hypothesis revision gated strictly on fresh `model_mismatch`, never stale pins or timeouts).
5. Bounded real-file readers (`read_dimacs_cnf`, `read_json_bounded`), `ExternalMemoryBus` mounting,
   offline `RemoteHTTPHandle` retained-range reuse, quiescent artifact GC, and tamper-proof
   15-key zero-float `vl.workbench-session.v1` receipts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any

import pytest

from vl.external_bus import ExternalMemoryBus
from vl.handles import (
    HandleBudgetError,
    HandleError,
    LocalFileHandle,
    RemoteHTTPHandle,
    SessionHandleRegistry,
    SourcePinDriftError,
    ensure_filevisor_importable,
    pin_digest,
    read_dimacs_cnf,
    read_json_bounded,
)
from vl.session import (
    DEFAULT_BACKEND_FINGERPRINT,
    RecoveryLineageConflict,
    SessionAdmissionError,
    SessionRecoveryError,
    VLWorkbenchSession,
    WORKBENCH_SESSION_REQUIRED_KEYS,
    WORKBENCH_SESSION_SCHEMA,
    build_workbench_session_receipt,
    evaluate_admission,
    verify_workbench_session_receipt,
)

ensure_filevisor_importable()
from filevisor.artifacts import ArtifactStoreError  # noqa: E402
from filevisor.contracts import RevisionPin  # noqa: E402
from filevisor.http_range import HTTPResponse  # noqa: E402

VL_ROOT = Path(__file__).resolve().parents[1]
VL_PYTHON_DIR = VL_ROOT / "python"
FILEVISOR_SRC_DIR = VL_ROOT.parent / "FileVisor-main" / "src"


def _make_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    entries = [str(VL_PYTHON_DIR), str(FILEVISOR_SRC_DIR)]
    prev = env.get("PYTHONPATH", "")
    if prev:
        entries.append(prev)
    env["PYTHONPATH"] = os.pathsep.join(entries)
    return env


def _public_resolver(host: str, port: int, type: int = 0) -> list[Any]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


class _MockRangeTransport:
    """In-memory deterministic HTTPS Range transport for offline RemoteHTTPHandle tests."""

    def __init__(self, payload: bytes, *, etag: str = '"rev-v1"') -> None:
        self.payload = payload
        self.etag = etag
        self.requests: list[tuple[str, dict[str, str]]] = []

    def request(
        self, method: str, url: str, headers: dict[str, str], timeout: float, max_body_bytes: int
    ) -> HTTPResponse:
        self.requests.append((method, dict(headers)))
        if method == "HEAD":
            return HTTPResponse(
                200,
                {
                    "accept-ranges": "bytes",
                    "content-encoding": "identity",
                    "content-length": str(len(self.payload)),
                    "content-type": "application/octet-stream",
                    "etag": self.etag,
                },
                b"",
            )
        if_match = headers.get("If-Match")
        if if_match is not None and if_match != self.etag:
            return HTTPResponse(412, {"etag": self.etag}, b"")
        rng = headers.get("Range", "")
        assert rng.startswith("bytes=")
        start_s, end_s = rng[len("bytes="):].split("-", 1)
        start, end = int(start_s), min(int(end_s), len(self.payload) - 1)
        chunk = self.payload[start : end + 1]
        return HTTPResponse(
            206,
            {
                "content-encoding": "identity",
                "content-length": str(len(chunk)),
                "content-range": f"bytes {start}-{end}/{len(self.payload)}",
                "etag": self.etag,
            },
            chunk,
        )


# ============================================================================
# 1. Real Hard-Kill Crash Recovery + Torn Journal Tail Truncation
# ============================================================================


def test_hard_kill_post_commit_pre_publish_zero_reentry_and_torn_tail(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess_crash"
    cnf_path = tmp_path / "sample.cnf"
    cnf_path.write_text("c crash test\np cnf 3 2\n1 2 0\n-2 3 0\n", encoding="utf-8")
    calls_file = tmp_path / "backend.calls"
    marker_file = tmp_path / "ready.marker"

    worker_code = """
import json, sys, time
from pathlib import Path
from vl.session import VLWorkbenchSession

session_dir, cnf_path, calls_file, marker_file = [Path(a) for a in sys.argv[1:5]]
sess = VLWorkbenchSession.open(session_dir, session_id="crash-s16")
h = sess.mount_handle(cnf_path, handle_id="cnf-main")

def expensive_backend():
    prev = int(calls_file.read_text(encoding="utf-8")) if calls_file.exists() else 0
    calls_file.write_text(str(prev + 1), encoding="utf-8")
    return {"answer": 42, "handle_pin": h.pin_digest}

st, raw, ran = sess.execute_idempotent(
    "solve", "cnf-main-k1", expensive_backend,
    descriptor={"task": "solve_cnf"}, publish=False, handle_ids=("cnf-main",),
)
assert ran is True and st.status == "committed"
sess.record_calibrator_update("Perspective1", "EUCLIDEAN_LOW_CURVATURE", 2.5, solved=True)
sess.record_implication(h.pin_digest, 1, 2, handle_id="cnf-main")
sess.record_implication(h.pin_digest, 2, 3, handle_id="cnf-main")
sess.record_invariant("INV_TEST_01", {"family": "cnf", "status": "CERTIFIED"})
cp = sess.checkpoint()
marker_file.write_text(cp["envelope"]["envelope_digest"], encoding="utf-8")
# Hold process alive at post-commit / pre-publish boundary until parent calls proc.kill()
time.sleep(60.0)
"""

    proc = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(session_dir), str(cnf_path), str(calls_file), str(marker_file)],
        cwd=str(VL_ROOT),
        env=_make_subprocess_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not marker_file.exists():
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                pytest.fail(f"Crash worker exited prematurely ({proc.returncode}):\n{out}\n{err}")
            time.sleep(0.05)
        assert marker_file.exists(), "Worker failed to publish durable checkpoint marker."
        assert calls_file.read_text(encoding="utf-8") == "1"

        # Violently hard-kill the worker process before publish()!
        proc.kill()
        proc.wait(timeout=10)
        proc.communicate(timeout=5)
        assert proc.returncode != 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # Inject a torn uncommitted tail into journal.dat to simulate mid-frame crash corruption!
    journal_dat = session_dir / "journal.dat"
    clean_size = journal_dat.stat().st_size
    with journal_dat.open("ab") as fh:
        fh.write(b"\xde\xad\xbe\xef" * 19)
    assert journal_dat.stat().st_size > clean_size

    # Resume in fresh session object: must truncate torn tail, recover committed op, NEVER re-enter backend!
    with VLWorkbenchSession.resume(session_dir) as recovered:
        assert journal_dat.stat().st_size == clean_size
        pending = recovered.pending_publications()
        assert len(pending) == 1
        assert pending[0].status == "committed"

        def forbidden_reentry() -> bytes:
            prev = int(calls_file.read_text(encoding="utf-8"))
            calls_file.write_text(str(prev + 1), encoding="utf-8")
            return b'{"answer":999}'

        st2, raw2, ran2 = recovered.execute_idempotent(
            "solve",
            "cnf-main-k1",
            forbidden_reentry,
            descriptor={"task": "solve_cnf"},
            publish=True,
            handle_ids=("cnf-main",),
        )
        assert ran2 is False
        assert st2.status == "published"
        assert calls_file.read_text(encoding="utf-8") == "1"
        assert json.loads(raw2.decode("utf-8"))["answer"] == 42
        assert len(recovered.pending_publications()) == 0

        # Persisted structural state survived hard-kill!
        cal = recovered.get_calibrator_state()
        assert cal["observations"] == 1
        assert cal["perspectives"]["Perspective1"]["n_solved"] == 1
        tax = recovered.get_invariant_taxonomy()
        assert "INV_TEST_01" in tax["records"]

        h = recovered.get_handle("cnf-main")
        imp = recovered.query_implications(h.pin_digest, 1, 3, handle_id="cnf-main")
        assert imp["implied"] is True
        assert imp["path"] == [1, 2, 3]
        contra = recovered.query_implications(h.pin_digest, -3, -1, handle_id="cnf-main")
        assert contra["implied"] is True
        assert contra["path"] == [-3, -2, -1]

        cp2 = recovered.checkpoint()
        assert cp2["generation"] == 2
        rcpt = cp2["receipt"]
        ok, errs = verify_workbench_session_receipt(rcpt)
        assert ok, errs
        assert rcpt["lineage_generation"] == 2
        assert rcpt["operations_committed"] == 1
        assert rcpt["operations_published"] == 1
        assert rcpt["lineage_verified"] is True


# ============================================================================
# 2. SQLite Anti-Rollback Lineage Enforcement
# ============================================================================


def test_sqlite_anti_rollback_rejects_rolled_back_checkpoint(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess_rollback"
    with VLWorkbenchSession.open(session_dir, session_id="anti-rollback") as sess:
        sess.execute_idempotent("ns", "op1", lambda: b"v1", publish=True)
        cp1 = sess.checkpoint()
        assert cp1["generation"] == 1
        old_cp_bytes = (session_dir / "checkpoint.json").read_bytes()

        sess.execute_idempotent("ns", "op2", lambda: b"v2", publish=True)
        cp2 = sess.checkpoint()
        assert cp2["generation"] == 2
        lin = sess.verify_lineage()
        assert lin["lineage_verified"] is True and lin["generation"] == 2

    # Rollback attack: replace checkpoint.json with older valid gen-1 envelope!
    (session_dir / "checkpoint.json").write_bytes(old_cp_bytes)

    with pytest.raises(RecoveryLineageConflict):
        VLWorkbenchSession.resume(session_dir)

    with pytest.raises(RecoveryLineageConflict):
        VLWorkbenchSession.open(session_dir)


def test_resume_refuses_changed_backend_fingerprint(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess_backend_fp"
    with VLWorkbenchSession.open(session_dir, session_id="fp-check") as sess:
        sess.execute_idempotent("ns", "op1", lambda: b"ok", publish=True)
        sess.checkpoint()

    bad_fp = "f" * 64
    assert bad_fp != DEFAULT_BACKEND_FINGERPRINT
    with pytest.raises(SessionRecoveryError, match="backend fingerprint"):
        VLWorkbenchSession.resume(session_dir, backend_fingerprint=bad_fp)


# ============================================================================
# 3. Stale RevisionPin Drift Refusal + SGL-001 Implication Invalidation
# ============================================================================


def test_stale_revision_pin_drift_refusal_and_sgl001_invalidation(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess_drift"
    cnf_file = tmp_path / "formula.cnf"
    cnf_file.write_text("p cnf 3 2\n1 2 0\n-2 3 0\n", encoding="utf-8")

    with VLWorkbenchSession.open(session_dir, session_id="drift-test") as sess:
        h = sess.mount_handle(cnf_file, handle_id="f1")
        orig_pin_dg = h.pin_digest
        sess.record_implication(orig_pin_dg, 1, 2, handle_id="f1")
        sess.record_implication(orig_pin_dg, 2, 3, handle_id="f1")
        assert sess.implication_edge_count() == 2
        sess.execute_idempotent("solve", "f1-run", lambda: b'{"status":"SAT"}', handle_ids=("f1",))
        sess.checkpoint()

    # Mutate file on disk -> changes size & head/tail hash & mtime_ns
    cnf_file.write_text("p cnf 3 3\n1 2 0\n-2 3 0\n-1 -3 0\n", encoding="utf-8")

    # Strict current-freshness resume MUST fail closed with SourcePinDriftError!
    with pytest.raises(SourcePinDriftError):
        VLWorkbenchSession.resume(session_dir, freshness_policy="current")

    # Explicit snapshot-freshness resume allows inspecting committed facts, auto-purges drifted
    # SGL-001 implications, and still refuses any current-freshness read!
    with VLWorkbenchSession.resume(session_dir, freshness_policy="snapshot") as snap_sess:
        assert snap_sess.implication_edge_count() == 0
        _, committed_raw, ran = snap_sess.execute_idempotent("solve", "f1-run", lambda: b"SHOULD_NOT_RUN")
        assert ran is False and committed_raw == b'{"status":"SAT"}'
        with pytest.raises(SourcePinDriftError):
            snap_sess.read_handle_window("f1", 0, 8, freshness="current")

    # Live in-session drift detection & auto-invalidation on query_implications
    session_dir2 = tmp_path / "sess_live_drift"
    cnf2 = tmp_path / "live.cnf"
    cnf2.write_text("p cnf 2 1\n1 2 0\n", encoding="utf-8")
    with VLWorkbenchSession.open(session_dir2, session_id="live-drift") as s2:
        h2 = s2.mount_handle(cnf2, handle_id="live")
        dg2 = h2.pin_digest
        s2.record_implication(dg2, 1, -2, handle_id="live")
        assert s2.query_implications(dg2, 1, -2, handle_id="live")["implied"] is True

        # Overwrite same length, different bytes!
        cnf2.write_text("p cnf 2 1\n-1 2 0\n"[:-1], encoding="utf-8")
        with pytest.raises(SourcePinDriftError):
            s2.query_implications(dg2, 1, -2, handle_id="live")
        assert s2.implication_edge_count() == 0
        assert s2.emit_receipt()["admission_mode"] == "refused"


# ============================================================================
# 4. DCP-002 / DCP-003 3-Revision Admission Law
# ============================================================================


def test_dcp002_dcp003_admission_law_matrix(tmp_path: Path) -> None:
    f = tmp_path / "data.txt"
    f.write_text("hello virtual layer", encoding="utf-8")
    h = LocalFileHandle(f, handle_id="doc")
    strong_pin = h.pin

    # 1. Exact 3-revision + strong current pin -> transition_congruent
    d1 = evaluate_admission(
        source_pin=strong_pin,
        live_source_pin=strong_pin,
        ground_version=1,
        live_ground_version=1,
        state_rev=3,
        live_state_rev=3,
        intention_rev=2,
        live_intention_rev=2,
        freshness_policy="current",
        require_congruence=True,
    )
    assert d1.admitted is True
    assert d1.mode == "transition_congruent"
    assert d1.allow_hypothesis_revision is False

    # 2. DCP-002 split: state_rev moved, congruence NOT required -> task_sufficient
    d2 = evaluate_admission(
        source_pin=strong_pin,
        live_source_pin=strong_pin,
        ground_version=1,
        live_ground_version=1,
        state_rev=2,
        live_state_rev=3,
        intention_rev=2,
        live_intention_rev=2,
        freshness_policy="current",
        require_congruence=False,
    )
    assert d2.admitted is True and d2.mode == "task_sufficient"

    # 3. Same state_rev drift with require_congruence=True -> refused
    d3 = evaluate_admission(
        source_pin=strong_pin,
        live_source_pin=strong_pin,
        ground_version=1,
        live_ground_version=1,
        state_rev=2,
        live_state_rev=3,
        intention_rev=2,
        live_intention_rev=2,
        freshness_policy="current",
        require_congruence=True,
    )
    assert d3.admitted is False and d3.mode == "refused"

    # 4. Stale pin & timeout MUST refuse and forbid hypothesis revision!
    for bad_outcome in ("stale_pin", "timeout"):
        d_bad = evaluate_admission(
            source_pin=strong_pin,
            live_source_pin=strong_pin,
            ground_version=1,
            live_ground_version=1,
            state_rev=3,
            live_state_rev=3,
            intention_rev=2,
            live_intention_rev=2,
            outcome_kind=bad_outcome,
        )
        assert d_bad.admitted is False
        assert d_bad.mode == "refused"
        assert d_bad.allow_hypothesis_revision is False

    # 5. Genuine model_mismatch against a fresh pin ALLOWS hypothesis revision!
    d_mm = evaluate_admission(
        source_pin=strong_pin,
        live_source_pin=strong_pin,
        ground_version=1,
        live_ground_version=1,
        state_rev=3,
        live_state_rev=3,
        intention_rev=2,
        live_intention_rev=2,
        outcome_kind="model_mismatch",
    )
    assert d_mm.admitted is False
    assert d_mm.mode == "refused"
    assert d_mm.allow_hypothesis_revision is True

    # 6. Snapshot freshness admits task_sufficient, refuses transition_congruence
    d_snap = evaluate_admission(
        source_pin=strong_pin,
        live_source_pin=None,
        ground_version=1,
        live_ground_version=1,
        state_rev=3,
        live_state_rev=3,
        intention_rev=2,
        live_intention_rev=2,
        freshness_policy="snapshot",
        require_congruence=False,
    )
    assert d_snap.admitted is True and d_snap.mode == "task_sufficient"

    d_snap_cong = evaluate_admission(
        source_pin=strong_pin,
        live_source_pin=None,
        ground_version=1,
        live_ground_version=1,
        state_rev=3,
        live_state_rev=3,
        intention_rev=2,
        live_intention_rev=2,
        freshness_policy="snapshot",
        require_congruence=True,
    )
    assert d_snap_cong.admitted is False and d_snap_cong.mode == "refused"

    # 7. Weak & unknown strength pins fail closed unless opted-in
    weak_pin = RevisionPin(strong_pin.source_id, strong_pin.revision_id, "weak", 'W/"1"', None, strong_pin.size)
    unk_pin = RevisionPin(strong_pin.source_id, strong_pin.revision_id, "unknown", None, None, strong_pin.size)
    assert evaluate_admission(
        source_pin=weak_pin, live_source_pin=weak_pin,
        ground_version=1, live_ground_version=1, state_rev=0, live_state_rev=0,
        intention_rev=1, live_intention_rev=1,
    ).admitted is False
    assert evaluate_admission(
        source_pin=weak_pin, live_source_pin=weak_pin,
        ground_version=1, live_ground_version=1, state_rev=0, live_state_rev=0,
        intention_rev=1, live_intention_rev=1, allow_weak_revisions=True,
    ).mode == "task_sufficient"
    assert evaluate_admission(
        source_pin=unk_pin, live_source_pin=unk_pin,
        ground_version=1, live_ground_version=1, state_rev=0, live_state_rev=0,
        intention_rev=1, live_intention_rev=1, allow_weak_revisions=True,
    ).admitted is False

    # 8. Session execute_idempotent refuses drifted handle via DCP-003 admission
    with VLWorkbenchSession.open(tmp_path / "sess_admit", session_id="admit-1") as s:
        s.mount_handle(f, handle_id="doc")
        f.write_text("mutated content!!", encoding="utf-8")
        with pytest.raises(SessionAdmissionError):
            s.execute_idempotent("ns", "k1", lambda: b"x", handle_ids=("doc",))


# ============================================================================
# 5. Handles, ExternalMemoryBus, Bounded Readers, Remote HTTPS & Retained Reuse
# ============================================================================


def test_handles_external_bus_bounded_readers_and_remote_reuse(tmp_path: Path) -> None:
    cnf_file = tmp_path / "php.cnf"
    cnf_file.write_text("c PHP(3,2)\np cnf 6 9\n1 2 0\n3 4 0\n5 6 0\n-1 -3 0\n%\nignored\n", encoding="utf-8")
    json_file = tmp_path / "circuit.json"
    json_file.write_text('{"gates":[["H",0],["T",0]],"n_qubits":1}', encoding="utf-8")

    bus = ExternalMemoryBus(max_local_bytes=4096)
    reg = SessionHandleRegistry(external_bus=bus)
    h_cnf = reg.mount(cnf_file, handle_id="php")
    h_json = reg.mount(json_file, handle_id="circ")

    # ExternalMemoryBus zero-copy bounded window read works directly over LocalFileHandle!
    raw_head, bus_rcpt = bus.read_window("php", 0, 10)
    assert raw_head == b"c PHP(3,2)"
    assert bus_rcpt.total_external_bytes == cnf_file.stat().st_size

    # Resolve URI helpers (`handle://<id>` and `file://...`)
    assert reg.resolve_uri("handle://php").handle_id == "php"
    assert reg.resolve_uri(h_json.locator).handle_id == "circ"

    # Bounded DIMACS CNF & JSON readers
    parsed_cnf = read_dimacs_cnf(h_cnf)
    assert parsed_cnf["n_vars"] == 6
    assert parsed_cnf["clauses"] == [[1, 2], [3, 4], [5, 6], [-1, -3]]
    assert parsed_cnf["source_pin_digest"] == h_cnf.pin_digest

    with pytest.raises(HandleBudgetError):
        read_dimacs_cnf(h_cnf, max_bytes=8)

    parsed_json, jmeta = read_json_bounded(h_json)
    assert parsed_json == {"gates": [["H", 0], ["T", 0]], "n_qubits": 1}
    assert jmeta["source_pin_digest"] == h_json.pin_digest

    with pytest.raises(HandleError):
        reg.mount("http://example.com/insecure.bin", allowed_hosts={"example.com"})

    # Offline RemoteHTTPHandle + FileVisor retained-observation reuse (0 extra GETs!) + ETag drift refusal
    remote_bytes = b"0123456789ABCDEF" * 16
    transport = _MockRangeTransport(remote_bytes, etag='"etag-alpha"')

    with VLWorkbenchSession.open(tmp_path / "sess_http", session_id="http-reuse") as sess:
        rh = sess.mount_handle(
            "https://data.example.org/model/shard.bin",
            handle_id="remote-shard",
            allowed_hosts={"data.example.org"},
            retain=True,
            transport=transport,
            resolver=_public_resolver,
        )
        assert isinstance(rh, RemoteHTTPHandle)
        assert rh.pin.strength == "strong"

        w1 = sess.read_handle_window("remote-shard", 16, 32, retain=True)
        assert w1.data == remote_bytes[16:48]
        assert w1.reused_retained is False
        reqs_after_w1 = len(transport.requests)

        # Second read of overlapping sub-range reuses retained artifact after HEAD pin revalidation!
        w2 = sess.read_handle_window("remote-shard", 20, 16)
        assert w2.data == remote_bytes[20:36]
        assert w2.reused_retained is True
        # Only a HEAD revalidation happened; ZERO extra Range GETs!
        new_methods = [m for m, _ in transport.requests[reqs_after_w1:]]
        assert new_methods == ["HEAD"]

        cp = sess.checkpoint()
        assert cp["generation"] == 1

    # Resume with matching ETag succeeds; mutating remote ETag fails closed!
    with VLWorkbenchSession.resume(
        tmp_path / "sess_http",
        transport_factory=lambda _d: transport,
        resolver_factory=lambda _d: _public_resolver,
    ) as s_ok:
        assert s_ok.get_handle("remote-shard").pin.etag == '"etag-alpha"'

    transport.etag = '"etag-beta"'
    with pytest.raises(SourcePinDriftError):
        VLWorkbenchSession.resume(
            tmp_path / "sess_http",
            transport_factory=lambda _d: transport,
            resolver_factory=lambda _d: _public_resolver,
        )


# ============================================================================
# 6. Quiescent Artifact GC + 15-Key Zero-Float Receipt & Tamper Guards
# ============================================================================


def test_gc_and_15_key_receipt_tamper_guards(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess_gc"
    with VLWorkbenchSession.open(session_dir, session_id="gc-test") as sess:
        sess.execute_idempotent("ns", "op-live", lambda: b"live-payload", publish=True)
        sess.checkpoint()

        # Inject an unreferenced orphan object into the artifact store
        orphan_ref = sess.artifacts.put(b"orphan-garbage-bytes")
        dry = sess.gc(dry_run=True)
        assert dry["dry_run"] is True
        assert dry["candidate_count"] == 1
        assert dry["deleted_count"] == 0

        # Non-dry-run without explicit catalog_complete & caller_asserts_quiescent fails closed!
        with pytest.raises(ArtifactStoreError):
            sess.gc(dry_run=False)

        swept = sess.gc(dry_run=False, catalog_complete=True, caller_asserts_quiescent=True)
        assert swept["deleted_count"] == 1
        assert swept["deleted_bytes"] == orphan_ref.byte_count
        # Live lineage & artifacts remain 100% verifiable!
        assert sess.verify_lineage()["lineage_verified"] is True

        rcpt = sess.emit_receipt()
        assert set(rcpt.keys()) == WORKBENCH_SESSION_REQUIRED_KEYS
        assert len(rcpt) == 15
        assert rcpt["schema"] == WORKBENCH_SESSION_SCHEMA
        ok, errs = verify_workbench_session_receipt(rcpt)
        assert ok, errs

    # Tamper & invariant refusal controls
    bad_float = dict(rcpt)
    bad_float["calibrator_observations"] = 1.0  # type: ignore[assignment]
    ok, _ = verify_workbench_session_receipt(bad_float)
    assert not ok

    bad_bool = dict(rcpt)
    bad_bool["lineage_generation"] = True  # type: ignore[assignment]
    ok, _ = verify_workbench_session_receipt(bad_bool)
    assert not ok

    bad_extra = {**rcpt, "extra_key": 1}
    ok, _ = verify_workbench_session_receipt(bad_extra)
    assert not ok

    bad_digest = {**rcpt, "receipt_digest": "0" * 64}
    ok, _ = verify_workbench_session_receipt(bad_digest)
    assert not ok

    with pytest.raises(Exception):
        build_workbench_session_receipt(
            session_id="s",
            lineage_generation=1,
            journal_frame_count=1,
            journal_head_digest="a" * 64,
            mounted_handle_count=1,
            strong_pin_count=2,  # invalid: > mounted_handle_count
            operations_committed=1,
            operations_published=1,
            admission_mode="task_sufficient",
            freshness_policy="current",
            calibrator_observations=0,
            implication_edges=0,
            lineage_verified=True,
        )

    with pytest.raises(Exception):
        build_workbench_session_receipt(
            session_id="s",
            lineage_generation=1,
            journal_frame_count=1,
            journal_head_digest="a" * 64,
            mounted_handle_count=1,
            strong_pin_count=1,
            operations_committed=1,
            operations_published=2,  # invalid: > operations_committed
            admission_mode="task_sufficient",
            freshness_policy="current",
            calibrator_observations=0,
            implication_edges=0,
            lineage_verified=True,
        )


def test_multi_step_reopen_uncheckpointed_and_clean_tail_replay(tmp_path: Path) -> None:
    """Verify multi-process CLI reopen semantics before and after sealing checkpoints."""
    session_dir = tmp_path / "sess_cli_flow"
    cnf_file = tmp_path / "cli.cnf"
    cnf_file.write_text("p cnf 2 2\n1 2 0\n-1 2 0\n", encoding="utf-8")

    # Step 1: Open fresh, mount file via file:// URI, close WITHOUT checkpointing yet.
    with VLWorkbenchSession.open(session_dir, session_id="cli-flow") as s1:
        h1 = s1.mount_handle(cnf_file.as_uri(), handle_id="cli-cnf")
        pin_dg = h1.pin_digest
        assert s1.emit_receipt()["lineage_generation"] == 0
        assert s1.emit_receipt()["lineage_verified"] is False

    # Step 2: Reopen uncheckpointed session -> handle survives, execute op + checkpoint (gen 1).
    with VLWorkbenchSession.open(session_dir) as s2:
        assert s2.resolve_handle("handle://cli-cnf").pin_digest == pin_dg
        s2.execute_idempotent("solve", "k1", lambda: {"verdict": "SAT"}, handle_ids=("cli-cnf",))
        cp1 = s2.checkpoint()
        assert cp1["generation"] == 1
        assert cp1["receipt"]["lineage_verified"] is True

    # Step 3: Reopen sealed session, append implication WITHOUT checkpointing yet, close cleanly.
    with VLWorkbenchSession.open(session_dir) as s3:
        s3.record_implication(pin_dg, -1, 2, handle_id="cli-cnf")
        assert s3.implication_edge_count() == 1

    # Step 4: Reopen via open() -> clean tail replayed, verify_lineage verifies anchor continuity,
    # and checkpoint seals gen 2!
    with VLWorkbenchSession.open(session_dir) as s4:
        assert s4.implication_edge_count() == 1
        lin = s4.verify_lineage()
        assert lin["lineage_verified"] is True
        assert lin["uncheckpointed_frames"] >= 1
        cp2 = s4.checkpoint()
        assert cp2["generation"] == 2
        assert s4.verify_lineage()["uncheckpointed_frames"] == 0
        ok, errs = verify_workbench_session_receipt(cp2["receipt"])
        assert ok, errs
        assert cp2["receipt"]["implication_edges"] == 1


def test_verifier_regressions_all_four_fixes(tmp_path: Path) -> None:
    """Explicit regression tests for all 4 verifier-s16 findings (#107)."""
    f = tmp_path / "reg.bin"
    f.write_bytes(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" * 4)  # 144 bytes

    # Regression 1: DCP-003 snapshot model_mismatch MUST NOT allow hypothesis revision (nor fabricate live_pin).
    h_tmp = LocalFileHandle(f, handle_id="tmp")
    d_snap_mm = evaluate_admission(
        source_pin=h_tmp.pin,
        live_source_pin=None,
        ground_version=1,
        live_ground_version=1,
        state_rev=0,
        live_state_rev=0,
        intention_rev=1,
        live_intention_rev=1,
        freshness_policy="snapshot",
        outcome_kind="model_mismatch",
    )
    assert d_snap_mm.admitted is False
    assert d_snap_mm.mode == "refused"
    assert d_snap_mm.allow_hypothesis_revision is False

    # Even if live_source_pin happens to match, snapshot freshness still refuses hypothesis revision!
    d_snap_mm2 = evaluate_admission(
        source_pin=h_tmp.pin,
        live_source_pin=h_tmp.pin,
        ground_version=1,
        live_ground_version=1,
        state_rev=0,
        live_state_rev=0,
        intention_rev=1,
        live_intention_rev=1,
        freshness_policy="snapshot",
        outcome_kind="model_mismatch",
    )
    assert d_snap_mm2.allow_hypothesis_revision is False

    with VLWorkbenchSession.open(tmp_path / "sess_r1", session_id="r1") as s1:
        dec_admit = s1.admit(
            source_pin=h_tmp.pin,
            freshness_policy="snapshot",
            outcome_kind="model_mismatch",
        )
        assert dec_admit.admitted is False
        assert dec_admit.allow_hypothesis_revision is False

    # Regression 2: Unmount last handle post-checkpoint + state_rev replay (both uncheckpointed & post-checkpoint)
    sdir2 = tmp_path / "sess_r2"
    with VLWorkbenchSession.open(sdir2, session_id="r2") as s2:
        s2.mount_handle(f, handle_id="only-handle")
        assert s2.state_rev == 1

    # Reopen uncheckpointed: state_rev must replay to 1!
    with VLWorkbenchSession.open(sdir2) as s2_u:
        assert s2_u.state_rev == 1
        assert len(s2_u.handles) == 1
        s2_u.checkpoint()
        assert s2_u.unmount_handle("only-handle") is True
        assert s2_u.state_rev == 2
        assert len(s2_u.handles) == 0

    # Reopen after post-checkpoint unmount of last handle: handle MUST stay unmounted and bus cleared!
    with VLWorkbenchSession.open(sdir2) as s2_after:
        assert len(s2_after.handles) == 0
        assert s2_after.state_rev == 2
        assert "only-handle" not in s2_after.handles.external_bus._mounts

    # Regression 3: Bounded-read max_bytes enforced BEFORE retained ObservationLedger cache hit!
    with VLWorkbenchSession.open(tmp_path / "sess_r3", session_id="r3") as s3:
        s3.mount_handle(f, handle_id="blob", retain=True)
        w1 = s3.read_handle_window("blob", 0, 50, retain=True)
        assert w1.length == 50 and w1.reused_retained is False
        # Sub-range within max_bytes reuses retained cache cleanly:
        w_ok = s3.read_handle_window("blob", 0, 10, max_bytes=10)
        assert w_ok.length == 10 and w_ok.reused_retained is True
        # Request exceeding max_bytes MUST raise HandleBudgetError even though 50 bytes are retained!
        with pytest.raises(HandleBudgetError):
            s3.read_handle_window("blob", 0, 50, max_bytes=10)

    # Regression 4: Uncheckpointed reopen MUST reject changed backend_fingerprint!
    sdir4 = tmp_path / "sess_r4"
    with VLWorkbenchSession.open(sdir4, session_id="r4") as s4:
        s4.mount_handle(f, handle_id="h4")
        # Deliberately no checkpoint()!
    with pytest.raises(SessionRecoveryError, match="backend fingerprint"):
        VLWorkbenchSession.open(sdir4, backend_fingerprint="e" * 64)


