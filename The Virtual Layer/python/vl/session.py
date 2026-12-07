r"""Stage 16 Pillar 1 — Crash-Safe Persistent Workbench Session Runtime (`vl.session`).

Composes `FileVisor-main`'s durable recovery stack (`JournalWriter`/`JournalReader` `FVJR`
receipt chain, `ArtifactStore`, `ObservationLedger`, 3-phase `OperationLedger`,
`SessionCheckpointStore`, `RecoveryEnvelope v2`, `SQLiteRecoveryLineageAuthority`) with
`vl.handles` revision-pinned handles and the **DCP-002 / DCP-003 Admission Law**.

Governing Session & Admission Equations:
1. **Consistent Session Cut ($S_k$ at SQLite lineage generation $k$):**
   $$S_k = \bigl(\mathcal{H}_k,\; \mathcal{J}_k,\; \mathcal{O}_k,\; \mathcal{M}_k,\; \mathcal{C}_k\bigr)$$
   sealed inside `RecoveryEnvelope v2` under `journal.consistent_cut(...)` and monotonically
   anchored by `SQLiteRecoveryLineageAuthority` CAS (`generation = k`, `journal_sequence > k-1`).
2. **DCP-002 / DCP-003 Admission Predicate ($\operatorname{Admit}(e, I, S)$):**
   $$\operatorname{Admit}(e, I, S) \in \{\texttt{transition\_congruent},\; \texttt{task\_sufficient},\; \texttt{refused}\}$$
   evaluating the 3-revision guard `(source_pin, ground_version, state_rev, intention_rev)` and
   `freshness_policy` $\in \{\texttt{current}, \texttt{snapshot}\}$. Stale pins and timeouts
   ALWAYS return `refused` with `allow_hypothesis_revision = False`; hypothesis revision is
   admitted ONLY on genuine verified `model_mismatch` against a fresh pin.
3. **Zero-Float Canonical Session Receipt (`vl.workbench-session.v1`, 15 exact keys):**
   $$\text{receipt\_digest} = \operatorname{domain\_digest}(\texttt{"vl.workbench-session.v1"},\, \mathcal{B}_{\setminus \text{receipt\_digest}}).$$
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

from vl.authority import AuthorityRefusedError
from vl.canonical import (
    CanonicalError,
    MAX_SAFE_INTEGER,
    canonical_bytes,
    domain_digest,
    parse_strict_json,
    sha256_hex,
    validate_canonical_metadata_v1,
)
from vl.external_bus import ExternalMemoryBus
from vl.handles import (
    DEFAULT_MAX_HANDLE_BYTES,
    HandleBudgetError,
    HandleError,
    LocalFileHandle,
    RemoteHTTPHandle,
    SessionHandleRegistry,
    SourcePinDriftError,
    VerifiedWindow,
    VirtualHandle,
    ensure_filevisor_importable,
    pin_digest,
    revision_pin_from_dict,
    revision_pin_to_dict,
)

ensure_filevisor_importable()

from filevisor.artifacts import (  # noqa: E402
    ArtifactRef,
    ArtifactStore,
    ObservationLedger,
    iter_observation_records,
)
from filevisor.contracts import RevisionPin  # noqa: E402
from filevisor.journal import (  # noqa: E402
    ZERO_RECEIPT,
    JournalCheckpoint,
    JournalError,
    JournalReader,
    JournalWriter,
)
from filevisor.lineage import (  # noqa: E402
    RecoveryLineage,
    RecoveryLineageConflict,
    RecoveryLineageError,
    RecoveryLineageHead,
    SQLiteRecoveryLineageAuthority,
)
from filevisor.operations import (  # noqa: E402
    OperationLedger,
    OperationLedgerError,
    OperationState,
    operation_identity,
)
from filevisor.recovery import (  # noqa: E402
    RecoveryEnvelope,
    RecoveryEnvelopeError,
    classify_recovery_obstruction,
)
from filevisor.sessions import (  # noqa: E402
    SessionCheckpointError,
    SessionCheckpointStore,
)

WORKBENCH_SESSION_SCHEMA: str = "vl.workbench-session.v1"
WORKBENCH_SESSION_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "session_id",
        "lineage_generation",
        "journal_frame_count",
        "journal_head_digest",
        "mounted_handle_count",
        "strong_pin_count",
        "operations_committed",
        "operations_published",
        "admission_mode",
        "freshness_policy",
        "calibrator_observations",
        "implication_edges",
        "lineage_verified",
        "receipt_digest",
    }
)
VALID_ADMISSION_MODES: frozenset[str] = frozenset(
    {"task_sufficient", "transition_congruent", "refused"}
)
VALID_FRESHNESS_POLICIES: frozenset[str] = frozenset({"snapshot", "current"})
VALID_OUTCOME_KINDS: frozenset[str] = frozenset(
    {"normal", "model_mismatch", "stale_pin", "timeout"}
)

DEFAULT_BACKEND_FINGERPRINT: str = domain_digest(
    "vl.workbench-session-backend.v1",
    {
        "filevisor_journal_version": 1,
        "protocol": "vl-stage16-workbench.v1",
        "schema": WORKBENCH_SESSION_SCHEMA,
    },
)

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_SESSION_ID_RE = re.compile(r"\A[A-Za-z0-9._:@/-]{1,128}\Z")


class SessionError(ValueError):
    """Base error for workbench session configuration, serialization, or integrity failures."""


class SessionRecoveryError(SessionError):
    """Raised when session checkpoint or lineage recovery fails closed."""


class SessionAdmissionError(AuthorityRefusedError):
    """Raised when DCP-002 / DCP-003 admission refuses an operation or reuse."""


def _is_strict_int(val: Any) -> bool:
    return type(val) is int and 0 <= val <= MAX_SAFE_INTEGER


def _is_hex64(val: Any) -> bool:
    return type(val) is str and _HEX64_RE.fullmatch(val) is not None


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
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.005 * (attempt + 1))


def _atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    _atomic_write_bytes(path, canonical_bytes(obj))


# ============================================================================
# 1. DCP-002 / DCP-003 Admission Law
# ============================================================================


@dataclass(frozen=True)
class AdmissionDecision:
    """Explicit DCP-002 / DCP-003 admission verdict separating sufficiency, congruence, and refusal."""

    admitted: bool
    mode: str  # "task_sufficient" | "transition_congruent" | "refused"
    freshness_policy: str  # "current" | "snapshot"
    allow_hypothesis_revision: bool
    reason: str
    source_pin_digest: str
    ground_version: int
    state_rev: int
    intention_rev: int

    def __post_init__(self) -> None:
        if type(self.admitted) is not bool:
            raise SessionError("AdmissionDecision.admitted must be a strict bool.")
        if self.mode not in VALID_ADMISSION_MODES:
            raise SessionError(f"Invalid admission_mode {self.mode!r}.")
        if self.freshness_policy not in VALID_FRESHNESS_POLICIES:
            raise SessionError(f"Invalid freshness_policy {self.freshness_policy!r}.")
        if (self.mode == "refused") == self.admitted:
            raise SessionError("AdmissionDecision.admitted contradicts mode.")
        if type(self.allow_hypothesis_revision) is not bool:
            raise SessionError("allow_hypothesis_revision must be a strict bool.")
        if not _is_hex64(self.source_pin_digest):
            raise SessionError("source_pin_digest must be a 64-char hex SHA-256 digest.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "allow_hypothesis_revision": self.allow_hypothesis_revision,
            "freshness_policy": self.freshness_policy,
            "ground_version": self.ground_version,
            "intention_rev": self.intention_rev,
            "mode": self.mode,
            "reason": self.reason,
            "source_pin_digest": self.source_pin_digest,
            "state_rev": self.state_rev,
        }


def evaluate_admission(
    *,
    source_pin: RevisionPin,
    live_source_pin: RevisionPin | None,
    ground_version: int,
    live_ground_version: int,
    state_rev: int,
    live_state_rev: int,
    intention_rev: int,
    live_intention_rev: int,
    freshness_policy: str = "current",
    require_congruence: bool = False,
    allow_weak_revisions: bool = False,
    outcome_kind: str = "normal",
) -> AdmissionDecision:
    r"""Evaluate the DCP-002 / DCP-003 3-revision admission predicate $\operatorname{Admit}(e, I, S)$.

    Rules:
    - `stale_pin` and `timeout` outcomes ALWAYS refuse and forbid hypothesis revision so stale
      observations or transient timeouts never corrupt learned Grounds or hypotheses.
    - `model_mismatch` admits hypothesis revision ONLY when the source pin is fresh and valid.
    - `transition_congruent` requires `freshness_policy == "current"`, a matching strong pin,
      and exact agreement on `(ground_version, state_rev, intention_rev)`.
    - `task_sufficient` admits read/query reuse when `(ground_version, intention_rev)` agree
      and the pin satisfies `freshness_policy`, without claiming transition congruence across
      changed `state_rev` or historical `snapshot` pins.
    """
    if freshness_policy not in VALID_FRESHNESS_POLICIES:
        raise SessionError(f"Invalid freshness_policy {freshness_policy!r}.")
    if outcome_kind not in VALID_OUTCOME_KINDS:
        raise SessionError(f"Invalid outcome_kind {outcome_kind!r}.")
    for label, val in (
        ("ground_version", ground_version),
        ("live_ground_version", live_ground_version),
        ("state_rev", state_rev),
        ("live_state_rev", live_state_rev),
        ("intention_rev", intention_rev),
        ("live_intention_rev", live_intention_rev),
    ):
        if not _is_strict_int(val):
            raise SessionError(f"{label} must be a non-negative integer.")

    src_dg = pin_digest(source_pin)

    def _refuse(reason: str, *, allow_rev: bool = False) -> AdmissionDecision:
        return AdmissionDecision(
            admitted=False,
            mode="refused",
            freshness_policy=freshness_policy,
            allow_hypothesis_revision=allow_rev,
            reason=reason,
            source_pin_digest=src_dg,
            ground_version=ground_version,
            state_rev=state_rev,
            intention_rev=intention_rev,
        )

    if outcome_kind == "stale_pin":
        return _refuse("stale_pin_cannot_revise_ground_or_hypothesis", allow_rev=False)
    if outcome_kind == "timeout":
        return _refuse("timeout_cannot_revise_ground_or_hypothesis", allow_rev=False)

    if source_pin.strength == "unknown":
        return _refuse("unknown_revision_strength_refused", allow_rev=False)
    if source_pin.strength == "weak" and not allow_weak_revisions:
        return _refuse("weak_revision_requires_explicit_opt_in", allow_rev=False)

    pin_matches_live = live_source_pin is not None and live_source_pin == source_pin
    if freshness_policy == "current" and not pin_matches_live:
        return _refuse("source_pin_drift_detected", allow_rev=False)

    if outcome_kind == "model_mismatch":
        # Genuine model mismatch gates hypothesis revision ONLY under current freshness with a verified live pin.
        if freshness_policy != "current" or not pin_matches_live:
            return _refuse("mismatch_requires_fresh_current_pin_for_hypothesis_revision", allow_rev=False)
        return _refuse("genuine_model_mismatch_hypothesis_revision_allowed", allow_rev=True)

    if ground_version != live_ground_version:
        return _refuse(
            f"ground_version_mismatch:{ground_version}!={live_ground_version}", allow_rev=False
        )
    if intention_rev != live_intention_rev:
        return _refuse(
            f"intention_rev_mismatch:{intention_rev}!={live_intention_rev}", allow_rev=False
        )

    congruent = (
        freshness_policy == "current"
        and pin_matches_live
        and source_pin.strength == "strong"
        and state_rev == live_state_rev
    )
    if congruent:
        return AdmissionDecision(
            admitted=True,
            mode="transition_congruent",
            freshness_policy=freshness_policy,
            allow_hypothesis_revision=False,
            reason="all_three_revisions_and_strong_current_pin_verified",
            source_pin_digest=src_dg,
            ground_version=ground_version,
            state_rev=state_rev,
            intention_rev=intention_rev,
        )

    if require_congruence:
        if freshness_policy != "current":
            return _refuse("transition_congruence_requires_current_freshness", allow_rev=False)
        if source_pin.strength != "strong":
            return _refuse("transition_congruence_requires_strong_pin", allow_rev=False)
        return _refuse(
            f"state_rev_mismatch_for_congruence:{state_rev}!={live_state_rev}", allow_rev=False
        )

    return AdmissionDecision(
        admitted=True,
        mode="task_sufficient",
        freshness_policy=freshness_policy,
        allow_hypothesis_revision=False,
        reason="ground_and_intention_match_under_declared_freshness_policy",
        source_pin_digest=src_dg,
        ground_version=ground_version,
        state_rev=state_rev,
        intention_rev=intention_rev,
    )


# ============================================================================
# 2. Canonical Zero-Float Receipt (`vl.workbench-session.v1`)
# ============================================================================


def build_workbench_session_receipt(
    *,
    session_id: str,
    lineage_generation: int,
    journal_frame_count: int,
    journal_head_digest: str,
    mounted_handle_count: int,
    strong_pin_count: int,
    operations_committed: int,
    operations_published: int,
    admission_mode: str,
    freshness_policy: str,
    calibrator_observations: int,
    implication_edges: int,
    lineage_verified: bool,
) -> dict[str, Any]:
    """Build and self-verify the exact 15-key zero-float `vl.workbench-session.v1` receipt."""
    body: dict[str, Any] = {
        "admission_mode": admission_mode,
        "calibrator_observations": calibrator_observations,
        "freshness_policy": freshness_policy,
        "implication_edges": implication_edges,
        "journal_frame_count": journal_frame_count,
        "journal_head_digest": journal_head_digest,
        "lineage_generation": lineage_generation,
        "lineage_verified": lineage_verified,
        "mounted_handle_count": mounted_handle_count,
        "operations_committed": operations_committed,
        "operations_published": operations_published,
        "schema": WORKBENCH_SESSION_SCHEMA,
        "session_id": session_id,
        "strong_pin_count": strong_pin_count,
    }
    receipt_digest = domain_digest(WORKBENCH_SESSION_SCHEMA, body)
    receipt = {**body, "receipt_digest": receipt_digest}
    ok, errs = verify_workbench_session_receipt(receipt)
    if not ok:
        raise SessionError(f"Constructed invalid vl.workbench-session.v1 receipt: {errs}")
    return receipt


def verify_workbench_session_receipt(receipt: Any) -> tuple[bool, list[str]]:
    """Fail-closed verifier for the 15-key zero-float `vl.workbench-session.v1` schema."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["receipt must be a JSON object/mapping."]

    try:
        validate_canonical_metadata_v1(receipt)
    except CanonicalError as exc:
        return False, [f"canonical-metadata-v1 violation: {exc}"]

    keys = set(receipt.keys())
    if keys != WORKBENCH_SESSION_REQUIRED_KEYS:
        missing = sorted(WORKBENCH_SESSION_REQUIRED_KEYS - keys)
        extra = sorted(keys - WORKBENCH_SESSION_REQUIRED_KEYS)
        return False, [f"exact 15-key mismatch (missing={missing}, extra={extra})."]

    if receipt["schema"] != WORKBENCH_SESSION_SCHEMA:
        errors.append(f"schema must be {WORKBENCH_SESSION_SCHEMA!r}.")
    if type(receipt["session_id"]) is not str or not receipt["session_id"].strip():
        errors.append("session_id must be a non-empty string.")

    int_fields = (
        "lineage_generation",
        "journal_frame_count",
        "mounted_handle_count",
        "strong_pin_count",
        "operations_committed",
        "operations_published",
        "calibrator_observations",
        "implication_edges",
    )
    for k in int_fields:
        if not _is_strict_int(receipt[k]):
            errors.append(f"{k} must be an integer >= 0 within safe integer range.")

    if not errors:
        if receipt["strong_pin_count"] > receipt["mounted_handle_count"]:
            errors.append("strong_pin_count must be <= mounted_handle_count.")
        if receipt["operations_published"] > receipt["operations_committed"]:
            errors.append("operations_published must be <= operations_committed.")

    if not _is_hex64(receipt["journal_head_digest"]):
        errors.append("journal_head_digest must be a 64-char lowercase hex SHA-256 digest.")
    if receipt["admission_mode"] not in VALID_ADMISSION_MODES:
        errors.append(f"admission_mode must be one of {sorted(VALID_ADMISSION_MODES)}.")
    if receipt["freshness_policy"] not in VALID_FRESHNESS_POLICIES:
        errors.append(f"freshness_policy must be one of {sorted(VALID_FRESHNESS_POLICIES)}.")
    if type(receipt["lineage_verified"]) is not bool:
        errors.append("lineage_verified must be a strict bool.")
    if not _is_hex64(receipt["receipt_digest"]):
        errors.append("receipt_digest must be a 64-char lowercase hex SHA-256 digest.")

    if not errors:
        body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        expected = domain_digest(WORKBENCH_SESSION_SCHEMA, body)
        if receipt["receipt_digest"] != expected:
            errors.append("receipt_digest mismatch (tampered vl.workbench-session.v1 receipt).")

    return (len(errors) == 0), errors


# ============================================================================
# 3. Crash-Safe Persistent Workbench Session (`VLWorkbenchSession`)
# ============================================================================


class VLWorkbenchSession:
    """Crash-safe persistent workbench session composing FileVisor's journal, artifact store,
    3-phase operation ledger, evidence-bound checkpoints, SQLite anti-rollback lineage,
    revision-pinned handles, SGL-001 implication cache, and calibrator telemetry.
    """

    def __init__(
        self,
        *,
        session_dir: Path,
        meta: Mapping[str, Any],
        journal: JournalWriter,
        artifacts: ArtifactStore,
        operation_ledger: OperationLedger,
        observation_ledger: ObservationLedger,
        checkpoint_store: SessionCheckpointStore,
        authority: SQLiteRecoveryLineageAuthority,
        lineage: RecoveryLineage,
        handles: SessionHandleRegistry,
        freshness_policy: str = "current",
        logical_time: int = 0,
        ground_version: int = 1,
        state_rev: int = 0,
        intention_rev: int = 1,
        admission_mode: str = "task_sufficient",
        lineage_verified: bool = False,
        last_envelope: RecoveryEnvelope | None = None,
        last_head: RecoveryLineageHead | None = None,
        calibrator: Mapping[str, Any] | None = None,
        invariant_taxonomy: Mapping[str, Any] | None = None,
        implications: Mapping[str, Any] | None = None,
    ) -> None:
        self.session_dir: Path = Path(session_dir).resolve()
        self._meta: dict[str, Any] = dict(meta)
        self.session_id: str = str(meta["session_id"])
        self.backend_fingerprint: str = str(meta["backend_fingerprint"])
        self.journal: JournalWriter = journal
        self.artifacts: ArtifactStore = artifacts
        self.operation_ledger: OperationLedger = operation_ledger
        self.observation_ledger: ObservationLedger = observation_ledger
        self.checkpoint_store: SessionCheckpointStore = checkpoint_store
        self.authority: SQLiteRecoveryLineageAuthority = authority
        self.lineage: RecoveryLineage = lineage
        self.handles: SessionHandleRegistry = handles

        if freshness_policy not in VALID_FRESHNESS_POLICIES:
            raise SessionError(f"Invalid freshness_policy {freshness_policy!r}.")
        self.freshness_policy: str = freshness_policy
        self._logical_time: int = int(logical_time)
        self.ground_version: int = int(ground_version)
        self.state_rev: int = int(state_rev)
        self.intention_rev: int = int(intention_rev)
        self._admission_mode: str = admission_mode
        self._lineage_verified: bool = bool(lineage_verified)
        self._last_envelope: RecoveryEnvelope | None = last_envelope
        self._last_head: RecoveryLineageHead | None = last_head
        self._closed: bool = False
        self._lock = threading.RLock()

        # Persisted structural state inside RecoveryEnvelope v2
        self._calibrator: dict[str, Any] = (
            json.loads(canonical_bytes(dict(calibrator)).decode("utf-8"))
            if calibrator is not None
            else {"observations": 0, "perspectives": {}, "raw_state": None}
        )
        self._invariant_taxonomy: dict[str, Any] = (
            json.loads(canonical_bytes(dict(invariant_taxonomy)).decode("utf-8"))
            if invariant_taxonomy is not None
            else {"records": {}}
        )
        # source_pin_digest -> {"handle_id": str|None, "edges": [{"a": ..., "b": ..., "proof_digest": ...}]}
        self._implications: dict[str, dict[str, Any]] = (
            json.loads(canonical_bytes(dict(implications)).decode("utf-8"))
            if implications is not None
            else {}
        )

    # --- Paths ---
    @staticmethod
    def _paths(session_dir: Path) -> dict[str, Path]:
        return {
            "artifacts": session_dir / "artifacts",
            "checkpoint": session_dir / "checkpoint.json",
            "journal_dat": session_dir / "journal.dat",
            "journal_idx": session_dir / "journal.idx",
            "lineage_db": session_dir / "lineage.sqlite",
            "meta": session_dir / "meta.json",
        }

    def _next_time(self) -> int:
        self._logical_time += 1
        return self._logical_time

    def _require_open(self) -> None:
        if self._closed:
            raise SessionError(f"VLWorkbenchSession {self.session_id!r} is closed.")

    # --- Lifecycle: open & resume ---
    @classmethod
    def open(
        cls,
        session_dir: str | Path,
        session_id: str | None = None,
        *,
        external_bus: ExternalMemoryBus | None = None,
        freshness_policy: str = "current",
        allow_weak_revisions: bool = False,
        max_object_bytes: int = 16_777_216,
        max_total_bytes: int = 134_217_728,
        backend_fingerprint: str = DEFAULT_BACKEND_FINGERPRINT,
        transport_factory: Callable[[Mapping[str, Any]], Any] | None = None,
        resolver_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> VLWorkbenchSession:
        """Open a new persistent workbench session or cleanly reopen/resume an existing one."""
        if freshness_policy not in VALID_FRESHNESS_POLICIES:
            raise SessionError(f"Invalid freshness_policy {freshness_policy!r}.")
        sdir = Path(session_dir).resolve()
        sdir.mkdir(parents=True, exist_ok=True)
        paths = cls._paths(sdir)

        if paths["meta"].is_file():
            if paths["checkpoint"].is_file():
                # Existing sealed session: verify lineage & resume cleanly; replay any clean
                # post-checkpoint frames written by prior non-checkpointed CLI operations.
                return cls._reopen_existing(
                    sdir,
                    external_bus=external_bus,
                    freshness_policy=freshness_policy,
                    allow_weak_revisions=allow_weak_revisions,
                    max_object_bytes=max_object_bytes,
                    max_total_bytes=max_total_bytes,
                    backend_fingerprint=backend_fingerprint,
                    transport_factory=transport_factory,
                    resolver_factory=resolver_factory,
                    replay_clean_tail=True,
                )
            # Uncheckpointed existing session: recover verified journal prefix and replay session events.
            return cls._reopen_uncheckpointed(
                sdir,
                external_bus=external_bus,
                freshness_policy=freshness_policy,
                max_object_bytes=max_object_bytes,
                max_total_bytes=max_total_bytes,
                backend_fingerprint=backend_fingerprint,
                transport_factory=transport_factory,
                resolver_factory=resolver_factory,
            )

        sid = session_id or f"vl-sess-{sdir.name}"
        if not isinstance(sid, str) or _SESSION_ID_RE.fullmatch(sid) is None:
            raise SessionError(f"Invalid session_id {sid!r}.")
        if not _is_hex64(backend_fingerprint):
            raise SessionError("backend_fingerprint must be a 64-char hex SHA-256 digest.")

        membership_digest = domain_digest("vl.session-membership.v1", {"session_id": sid})
        genesis_digest = domain_digest(
            "vl.session-genesis.v1",
            {"backend_fingerprint": backend_fingerprint, "session_id": sid},
        )
        meta: dict[str, Any] = {
            "backend_fingerprint": backend_fingerprint,
            "genesis_digest": genesis_digest,
            "incarnation": 1,
            "machine_id": f"vl-workbench:{sid}",
            "membership_digest": membership_digest,
            "owner_term": 1,
            "schema": "vl.workbench-session-meta.v1",
            "session_id": sid,
        }

        journal = JournalWriter(paths["journal_dat"], paths["journal_idx"])
        try:
            artifacts = ArtifactStore(
                paths["artifacts"],
                max_object_bytes=max_object_bytes,
                max_total_bytes=max_total_bytes,
            )
            authority = SQLiteRecoveryLineageAuthority(
                paths["lineage_db"],
                machine_id=meta["machine_id"],
                incarnation=meta["incarnation"],
                owner_term=meta["owner_term"],
                membership_digest=meta["membership_digest"],
                genesis_digest=meta["genesis_digest"],
            )
            lineage = RecoveryLineage(
                authority,
                machine_id=meta["machine_id"],
                incarnation=meta["incarnation"],
                owner_term=meta["owner_term"],
                membership_digest=meta["membership_digest"],
                genesis_digest=meta["genesis_digest"],
            )
            op_ledger = OperationLedger(journal, artifacts)
            obs_ledger = ObservationLedger(journal, artifacts)
            cp_store = SessionCheckpointStore(artifacts)
            handles = SessionHandleRegistry(external_bus=external_bus)
            _atomic_write_json(paths["meta"], meta)
        except Exception:
            journal.close()
            raise

        sess = cls(
            session_dir=sdir,
            meta=meta,
            journal=journal,
            artifacts=artifacts,
            operation_ledger=op_ledger,
            observation_ledger=obs_ledger,
            checkpoint_store=cp_store,
            authority=authority,
            lineage=lineage,
            handles=handles,
            freshness_policy=freshness_policy,
            lineage_verified=False,
        )
        # Emit genesis session.opened event so the journal starts with an auditable root frame.
        sess.journal.append(
            sess._next_time(),
            {"kind": "session.opened", "session_id": sid, "freshness_policy": freshness_policy},
        )
        return sess

    @classmethod
    def resume(
        cls,
        session_dir: str | Path,
        *,
        external_bus: ExternalMemoryBus | None = None,
        freshness_policy: str = "current",
        allow_weak_revisions: bool = False,
        max_object_bytes: int = 16_777_216,
        max_total_bytes: int = 134_217_728,
        backend_fingerprint: str | None = None,
        transport_factory: Callable[[Mapping[str, Any]], Any] | None = None,
        resolver_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> VLWorkbenchSession:
        """Crash-safe restore from the authoritative SQLite lineage head and `RecoveryEnvelope v2`.

        Always truncates any torn/uncommitted journal tail past the sealed cut, verifies the
        SQLite anti-rollback head, checks backend fingerprint & live source pins, and reconstructs
        `OperationLedger` without ever re-executing committed operations.
        """
        return cls._reopen_existing(
            Path(session_dir).resolve(),
            external_bus=external_bus,
            freshness_policy=freshness_policy,
            allow_weak_revisions=allow_weak_revisions,
            max_object_bytes=max_object_bytes,
            max_total_bytes=max_total_bytes,
            backend_fingerprint=backend_fingerprint,
            transport_factory=transport_factory,
            resolver_factory=resolver_factory,
            replay_clean_tail=False,
        )

    @classmethod
    def _reopen_existing(
        cls,
        sdir: Path,
        *,
        external_bus: ExternalMemoryBus | None,
        freshness_policy: str,
        allow_weak_revisions: bool,
        max_object_bytes: int,
        max_total_bytes: int,
        backend_fingerprint: str | None,
        transport_factory: Callable[[Mapping[str, Any]], Any] | None,
        resolver_factory: Callable[[Mapping[str, Any]], Any] | None,
        replay_clean_tail: bool,
    ) -> VLWorkbenchSession:
        if freshness_policy not in VALID_FRESHNESS_POLICIES:
            raise SessionError(f"Invalid freshness_policy {freshness_policy!r}.")
        paths = cls._paths(sdir)
        if not paths["meta"].is_file():
            raise SessionRecoveryError(f"Missing session metadata at {paths['meta']}.")
        if not paths["checkpoint"].is_file():
            raise SessionRecoveryError(f"Missing recovery checkpoint at {paths['checkpoint']}.")

        meta = parse_strict_json(paths["meta"].read_bytes())
        if not isinstance(meta, Mapping) or meta.get("schema") != "vl.workbench-session-meta.v1":
            raise SessionRecoveryError("Session metadata schema mismatch.")
        effective_backend_fp = backend_fingerprint or str(meta["backend_fingerprint"])

        authority = SQLiteRecoveryLineageAuthority(
            paths["lineage_db"],
            machine_id=str(meta["machine_id"]),
            incarnation=int(meta["incarnation"]),
            owner_term=int(meta["owner_term"]),
            membership_digest=str(meta["membership_digest"]),
            genesis_digest=str(meta["genesis_digest"]),
        )
        lineage = RecoveryLineage(
            authority,
            machine_id=str(meta["machine_id"]),
            incarnation=int(meta["incarnation"]),
            owner_term=int(meta["owner_term"]),
            membership_digest=str(meta["membership_digest"]),
            genesis_digest=str(meta["genesis_digest"]),
        )
        head = lineage.read_head()
        if head is None:
            raise SessionRecoveryError("No sealed recovery head exists in SQLite lineage authority.")

        raw_env = parse_strict_json(paths["checkpoint"].read_bytes())
        envelope = RecoveryEnvelope.from_dict(raw_env)

        # Anti-rollback check: checkpoint file MUST match authoritative SQLite lineage head!
        if (
            head.envelope_digest != envelope.envelope_digest
            or head.journal_sequence != envelope.session.journal.sequence
            or head.journal_receipt != envelope.session.journal.previous_receipt.hex()
        ):
            raise RecoveryLineageConflict(
                "Checkpoint rollback or mismatch refused: checkpoint.json does not match "
                f"authoritative SQLite lineage head (generation={head.generation})."
            )

        artifacts = ArtifactStore(
            paths["artifacts"],
            max_object_bytes=max_object_bytes,
            max_total_bytes=max_total_bytes,
        )
        cp_store = SessionCheckpointStore(artifacts)

        # Check whether a clean post-checkpoint tail exists when open() is used (never for strict resume()).
        tail_frames: list[Any] = []
        tail_checkpoint: JournalCheckpoint | None = None
        if replay_clean_tail:
            try:
                with JournalReader(paths["journal_dat"], paths["journal_idx"]) as r_check:
                    total_count = r_check.verify()
                    if total_count > envelope.session.journal.sequence:
                        all_frames = list(r_check.frames())
                        # Confirm sealed prefix receipt matches exact anchor
                        anchor_seq = envelope.session.journal.sequence
                        if anchor_seq == 0 or (
                            all_frames[anchor_seq - 1].receipt == envelope.session.journal.previous_receipt
                        ):
                            tail_frames = all_frames[anchor_seq:]
                            tail_checkpoint = JournalCheckpoint.create(
                                paths["journal_dat"].stat().st_size,
                                paths["journal_idx"].stat().st_size,
                                total_count,
                                all_frames[-1].logical_time,
                                all_frames[-1].receipt,
                            )
            except (JournalError, OSError):
                # Torn or corrupt trailing bytes -> fall back to strict truncation at sealed checkpoint!
                tail_frames = []
                tail_checkpoint = None

        resume_cp = tail_checkpoint if tail_checkpoint is not None else envelope.session.journal
        journal = JournalWriter.resume(paths["journal_dat"], paths["journal_idx"], resume_cp)
        try:
            with JournalReader(paths["journal_dat"], paths["journal_idx"]) as reader:
                op_ledger = OperationLedger.recover(reader, journal, artifacts)
                if tail_checkpoint is None:
                    lineage.verify(envelope, reader=reader, ledger=op_ledger)

            # Revalidate source pins before restoring snapshot bytes through FileVisor's SessionCheckpointStore.
            cursor_handles = list(envelope.session.cursors.get("handles", ()))
            if freshness_policy == "current":
                probed_pins = cls._probe_pins_from_descriptors(
                    cursor_handles,
                    transport_factory=transport_factory,
                    resolver_factory=resolver_factory,
                )
            else:
                probed_pins = envelope.session.source_pins

            try:
                snap_bytes = cp_store.restore_snapshot(
                    envelope.session,
                    backend_fingerprint=effective_backend_fp,
                    current_source_pins=probed_pins,
                    allow_weak_revisions=allow_weak_revisions,
                )
            except SessionCheckpointError as exc:
                obs = classify_recovery_obstruction(exc)
                if obs.code in ("SOURCE_REVISION_CHANGED", "SOURCE_DEPENDENCY_SET_CHANGED"):
                    raise SourcePinDriftError(str(exc)) from exc
                raise SessionRecoveryError(str(exc)) from exc

            snap = parse_strict_json(snap_bytes)
            if not isinstance(snap, Mapping):
                raise SessionRecoveryError("Restored session snapshot is not a JSON object.")

            handles = SessionHandleRegistry(external_bus=external_bus)
            handle_statuses = handles.restore_descriptors(
                snap.get("handles", ()),
                strict_pin_check=(freshness_policy == "current"),
                transport_factory=transport_factory,
                resolver_factory=resolver_factory,
            )

            implications = dict(snap.get("implications", {}))
            if freshness_policy == "snapshot":
                # Auto-invalidate any SGL-001 implication edges whose handle drifted!
                drifted_pins = {
                    handles.get(hid).pin_digest
                    for hid, st in handle_statuses.items()
                    if st == "drifted"
                }
                for d_pin in drifted_pins:
                    implications.pop(d_pin, None)

            obs_ledger = ObservationLedger(journal, artifacts)
            sess = cls(
                session_dir=sdir,
                meta=meta,
                journal=journal,
                artifacts=artifacts,
                operation_ledger=op_ledger,
                observation_ledger=obs_ledger,
                checkpoint_store=cp_store,
                authority=authority,
                lineage=lineage,
                handles=handles,
                freshness_policy=freshness_policy,
                logical_time=max(int(snap.get("logical_time", 0)), journal._last_time),
                ground_version=int(snap.get("ground_version", 1)),
                state_rev=int(snap.get("state_rev", 0)),
                intention_rev=int(snap.get("intention_rev", 1)),
                admission_mode=str(snap.get("admission_mode", "task_sufficient")),
                lineage_verified=True,
                last_envelope=envelope,
                last_head=head,
                calibrator=snap.get("calibrator"),
                invariant_taxonomy=snap.get("invariant_taxonomy"),
                implications=implications,
            )
            if tail_frames:
                sess._replay_session_frames(
                    tail_frames,
                    strict_pin_check=(freshness_policy == "current"),
                    transport_factory=transport_factory,
                    resolver_factory=resolver_factory,
                )
            return sess
        except Exception:
            journal.close()
            raise

    @classmethod
    def _reopen_uncheckpointed(
        cls,
        sdir: Path,
        *,
        external_bus: ExternalMemoryBus | None,
        freshness_policy: str,
        max_object_bytes: int,
        max_total_bytes: int,
        backend_fingerprint: str,
        transport_factory: Callable[[Mapping[str, Any]], Any] | None,
        resolver_factory: Callable[[Mapping[str, Any]], Any] | None,
    ) -> VLWorkbenchSession:
        paths = cls._paths(sdir)
        meta = parse_strict_json(paths["meta"].read_bytes())
        if not isinstance(meta, Mapping) or meta.get("schema") != "vl.workbench-session-meta.v1":
            raise SessionRecoveryError("Session metadata schema mismatch.")
        if backend_fingerprint != str(meta["backend_fingerprint"]):
            raise SessionRecoveryError("backend fingerprint changed")

        authority = SQLiteRecoveryLineageAuthority(
            paths["lineage_db"],
            machine_id=str(meta["machine_id"]),
            incarnation=int(meta["incarnation"]),
            owner_term=int(meta["owner_term"]),
            membership_digest=str(meta["membership_digest"]),
            genesis_digest=str(meta["genesis_digest"]),
        )
        lineage = RecoveryLineage(
            authority,
            machine_id=str(meta["machine_id"]),
            incarnation=int(meta["incarnation"]),
            owner_term=int(meta["owner_term"]),
            membership_digest=str(meta["membership_digest"]),
            genesis_digest=str(meta["genesis_digest"]),
        )
        if lineage.read_head() is not None:
            raise RecoveryLineageConflict(
                "SQLite lineage authority holds a sealed head, but checkpoint.json is missing."
            )

        with JournalReader(paths["journal_dat"], paths["journal_idx"]) as reader:
            count = reader.verify()
            frames = list(reader.frames())
            cp = JournalCheckpoint.create(
                paths["journal_dat"].stat().st_size,
                paths["journal_idx"].stat().st_size,
                count,
                frames[-1].logical_time if frames else 0,
                frames[-1].receipt if frames else ZERO_RECEIPT,
            )

        journal = JournalWriter.resume(paths["journal_dat"], paths["journal_idx"], cp)
        try:
            artifacts = ArtifactStore(
                paths["artifacts"],
                max_object_bytes=max_object_bytes,
                max_total_bytes=max_total_bytes,
            )
            with JournalReader(paths["journal_dat"], paths["journal_idx"]) as reader:
                op_ledger = OperationLedger.recover(reader, journal, artifacts)
            obs_ledger = ObservationLedger(journal, artifacts)
            cp_store = SessionCheckpointStore(artifacts)
            handles = SessionHandleRegistry(external_bus=external_bus)
            sess = cls(
                session_dir=sdir,
                meta=meta,
                journal=journal,
                artifacts=artifacts,
                operation_ledger=op_ledger,
                observation_ledger=obs_ledger,
                checkpoint_store=cp_store,
                authority=authority,
                lineage=lineage,
                handles=handles,
                freshness_policy=freshness_policy,
                logical_time=journal._last_time,
                lineage_verified=False,
            )
            sess._replay_session_frames(
                frames,
                strict_pin_check=(freshness_policy == "current"),
                transport_factory=transport_factory,
                resolver_factory=resolver_factory,
            )
            return sess
        except Exception:
            journal.close()
            raise

    @staticmethod
    def _probe_pins_from_descriptors(
        descriptors: Sequence[Mapping[str, Any]],
        *,
        transport_factory: Callable[[Mapping[str, Any]], Any] | None = None,
        resolver_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> tuple[RevisionPin, ...]:
        by_source: dict[str, RevisionPin] = {}
        for desc in descriptors:
            kind = str(desc.get("kind", ""))
            if kind == "local_file":
                exp_pin = revision_pin_from_dict(desc["pin"])
                try:
                    h = LocalFileHandle(
                        desc["path"],
                        handle_id=str(desc["handle_id"]),
                        max_bytes=int(desc.get("max_bytes", DEFAULT_MAX_HANDLE_BYTES)),
                        edge_window_bytes=int(desc.get("edge_window_bytes", 4096)),
                        expected_pin=exp_pin,
                    )
                    live = h.current_pin()
                except HandleError as exc:
                    raise SourcePinDriftError(str(exc)) from exc
                by_source[live.source_id] = live
            elif kind == "remote_https":
                exp_pin = revision_pin_from_dict(desc["pin"])
                transport = transport_factory(desc) if transport_factory is not None else None
                resolver = resolver_factory(desc) if resolver_factory is not None else None
                h_rem = RemoteHTTPHandle(
                    str(desc["url"]),
                    allowed_hosts=list(desc["allowed_hosts"]),
                    handle_id=str(desc["handle_id"]),
                    transport=transport,
                    resolver=resolver,
                    bootstrap=True,
                    expected_pin=exp_pin,
                )
                live = h_rem.current_pin()
                by_source[live.source_id] = live
        return tuple(by_source[k] for k in sorted(by_source.keys()))

    def _replay_session_frames(
        self,
        frames: Sequence[Any],
        *,
        strict_pin_check: bool,
        transport_factory: Callable[[Mapping[str, Any]], Any] | None,
        resolver_factory: Callable[[Mapping[str, Any]], Any] | None,
    ) -> None:
        """Deterministically replay non-operation `session.*` metadata events from the verified journal."""
        mounted_descs: dict[str, dict[str, Any]] = {
            d["handle_id"]: d for d in self.handles.snapshot_descriptors()
        }
        handles_changed = False
        for frame in frames:
            payload = frame.payload
            kind = payload.get("kind")
            if kind == "session.handle.mounted":
                desc = dict(payload["descriptor"])
                mounted_descs[str(desc["handle_id"])] = desc
                handles_changed = True
                if "state_rev" in payload:
                    self.state_rev = max(self.state_rev, int(payload["state_rev"]))
            elif kind == "session.handle.unmounted":
                mounted_descs.pop(str(payload["handle_id"]), None)
                handles_changed = True
                if "state_rev" in payload:
                    self.state_rev = max(self.state_rev, int(payload["state_rev"]))
            elif kind == "session.calibrator.updated":
                self._apply_calibrator_event(payload)
            elif kind == "session.invariant.recorded":
                self._invariant_taxonomy.setdefault("records", {})[str(payload["invariant_id"])] = dict(
                    payload["record"]
                )
            elif kind == "session.implication.recorded":
                self._apply_implication_record(
                    str(payload["source_pin_digest"]),
                    payload["a"],
                    payload["b"],
                    handle_id=payload.get("handle_id"),
                    proof_digest=str(payload["proof_digest"]),
                )
            elif kind == "session.implications.invalidated":
                self._implications.pop(str(payload["source_pin_digest"]), None)
            elif kind == "session.admission.evaluated":
                self._admission_mode = str(payload["mode"])
            elif kind == "session.revision.advanced":
                self.ground_version = int(payload["ground_version"])
                self.state_rev = int(payload["state_rev"])
                self.intention_rev = int(payload["intention_rev"])
        if handles_changed:
            ordered = [mounted_descs[k] for k in sorted(mounted_descs.keys())]
            self.handles.restore_descriptors(
                ordered,
                strict_pin_check=strict_pin_check,
                transport_factory=transport_factory,
                resolver_factory=resolver_factory,
            )

    # --- Handle operations ---
    def mount_handle(
        self,
        uri_or_path: str | Path,
        *,
        handle_id: str | None = None,
        allowed_hosts: set[str] | frozenset[str] | Sequence[str] | None = None,
        max_bytes: int = DEFAULT_MAX_HANDLE_BYTES,
        retain: bool = False,
        transport: Any = None,
        resolver: Any = None,
        replace: bool = True,
    ) -> VirtualHandle:
        """Mount a revision-pinned local file or allowlisted HTTPS source and journal its descriptor."""
        with self._lock:
            self._require_open()
            handle = self.handles.mount(
                uri_or_path,
                handle_id=handle_id,
                allowed_hosts=allowed_hosts,
                max_bytes=max_bytes,
                transport=transport,
                resolver=resolver,
                retain=retain,
                replace=replace,
            )
            self.state_rev += 1
            self.journal.append(
                self._next_time(),
                {
                    "descriptor": handle.to_descriptor(),
                    "handle_id": handle.handle_id,
                    "kind": "session.handle.mounted",
                    "state_rev": self.state_rev,
                },
            )
            return handle

    def unmount_handle(self, handle_id: str) -> bool:
        with self._lock:
            self._require_open()
            removed = self.handles.unmount(handle_id)
            if removed:
                self.state_rev += 1
                self.journal.append(
                    self._next_time(),
                    {"handle_id": handle_id, "kind": "session.handle.unmounted", "state_rev": self.state_rev},
                )
            return removed

    def get_handle(self, handle_id: str) -> VirtualHandle:
        return self.handles.get(handle_id)

    def resolve_handle(self, uri_or_id: str) -> VirtualHandle:
        return self.handles.resolve_uri(uri_or_id)

    def revalidate_handles(self, *, strict: bool = True) -> dict[str, str]:
        """Revalidate all mounted handles; invalidate SGL-001 implications for any drifted pins."""
        with self._lock:
            self._require_open()
            statuses: dict[str, str] = {}
            for desc in self.handles.list_handles():
                hid = desc["handle_id"]
                h = self.handles.get(hid)
                try:
                    h.revalidate()
                    statuses[hid] = "valid"
                except SourcePinDriftError:
                    statuses[hid] = "drifted"
                    self.invalidate_implications(h.pin_digest, reason="handle_pin_drift")
                    self._admission_mode = "refused"
                    if strict:
                        raise
            return statuses

    def read_handle_window(
        self,
        handle_id: str,
        offset: int,
        length: int,
        *,
        freshness: str | None = None,
        retain: bool | None = None,
        max_bytes: int | None = None,
        operation_id: str | None = None,
    ) -> VerifiedWindow:
        """Read a verified bounded window from a mounted handle, reusing retained bytes when revision-valid."""
        with self._lock:
            self._require_open()
            eff_freshness = freshness if freshness is not None else self.freshness_policy
            if eff_freshness not in VALID_FRESHNESS_POLICIES:
                raise HandleError(f"Invalid freshness policy {eff_freshness!r}; expected 'current' or 'snapshot'.")
            if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                raise HandleError("offset must be a non-negative integer.")
            if isinstance(length, bool) or not isinstance(length, int) or length < 0:
                raise HandleError("length must be a non-negative integer.")
            handle = self.handles.get(handle_id)
            if max_bytes is not None and (isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1):
                raise HandleError("max_bytes must be a positive integer.")
            budget_limit = handle.max_bytes if max_bytes is None else min(int(max_bytes), handle.max_bytes)
            if length > budget_limit:
                raise HandleBudgetError(
                    f"Requested window length {length} exceeds handle byte budget {budget_limit}."
                )
            eff_retain = handle.retain if retain is None else bool(retain)

            # Check if verified retained observations already cover [offset, offset+length).
            if length > 0:
                if eff_freshness == "current":
                    try:
                        live_pin = handle.revalidate()
                    except SourcePinDriftError:
                        self.invalidate_implications(handle.pin_digest, reason="read_pin_drift")
                        self._admission_mode = "refused"
                        raise
                else:
                    live_pin = handle.pin

                with JournalReader(self.journal.data_path, self.journal.index_path) as reader:
                    records = list(iter_observation_records(reader))
                if records:
                    covered = ObservationLedger.read_covered_range(
                        records,
                        self.artifacts,
                        path=handle.handle_id,
                        start=offset,
                        length=length,
                        current_revision=live_pin,
                        allow_weak_revision=False,
                    )
                    if covered is not None:
                        raw_bytes, _used = covered
                        content_sha = sha256_hex(raw_bytes)
                        total = handle.total_bytes
                        scope = "complete-object" if (offset == 0 and length == total) else "verified-range"
                        from filevisor.contracts import ObservationReceipt

                        rcpt = ObservationReceipt.create(
                            source_id=live_pin.source_id,
                            revision_id=live_pin.revision_id,
                            locator={
                                "end": offset + length - 1,
                                "path": handle.handle_id,
                                "start": offset,
                                "total_length": total,
                            },
                            result_digest=content_sha,
                            epistemic_status="exact",
                            evidence_scope=scope,
                            revision_strength=live_pin.strength,
                            resources={
                                "bytes_read": len(raw_bytes),
                                "bytes_transferred": 0,
                                "memory_peak_estimate": len(raw_bytes),
                                "requests": 0,
                            },
                        )
                        return VerifiedWindow(
                            handle_id=handle.handle_id,
                            source_id=live_pin.source_id,
                            revision_id=live_pin.revision_id,
                            pin_digest=handle.pin_digest,
                            offset=offset,
                            length=len(raw_bytes),
                            total_bytes=total,
                            data=raw_bytes,
                            sha256=content_sha,
                            scope=scope,
                            receipt=rcpt,
                            reused_retained=True,
                        )

            try:
                win = handle.read_window_verified(
                    offset, length, freshness=eff_freshness, max_bytes=max_bytes
                )
            except SourcePinDriftError:
                self.invalidate_implications(handle.pin_digest, reason="read_pin_drift")
                self._admission_mode = "refused"
                raise

            if win.length > 0:
                self.observation_ledger.record(
                    win.receipt,
                    logical_time=self._next_time(),
                    data=win.data,
                    retain=eff_retain,
                    operation_id=operation_id,
                )
            return win

    # --- DCP-002 / DCP-003 Admission ---
    def admit(
        self,
        *,
        handle_id: str | None = None,
        source_pin: RevisionPin | None = None,
        ground_version: int | None = None,
        state_rev: int | None = None,
        intention_rev: int | None = None,
        freshness_policy: str | None = None,
        require_congruence: bool = False,
        allow_weak_revisions: bool = False,
        outcome_kind: str = "normal",
        record_in_journal: bool = True,
    ) -> AdmissionDecision:
        """Evaluate and optionally journal a DCP-002 / DCP-003 `AdmissionDecision`."""
        with self._lock:
            self._require_open()
            eff_freshness = freshness_policy if freshness_policy is not None else self.freshness_policy
            if handle_id is not None:
                h = self.handles.get(handle_id)
                eff_pin = source_pin if source_pin is not None else h.pin
                try:
                    live_pin: RevisionPin | None = h.current_pin()
                except SourcePinDriftError:
                    live_pin = None
            elif source_pin is not None:
                eff_pin = source_pin
                live_pin = None
            else:
                raise SessionError("admit() requires either handle_id or source_pin.")

            decision = evaluate_admission(
                source_pin=eff_pin,
                live_source_pin=live_pin,
                ground_version=self.ground_version if ground_version is None else ground_version,
                live_ground_version=self.ground_version,
                state_rev=self.state_rev if state_rev is None else state_rev,
                live_state_rev=self.state_rev,
                intention_rev=self.intention_rev if intention_rev is None else intention_rev,
                live_intention_rev=self.intention_rev,
                freshness_policy=eff_freshness,
                require_congruence=require_congruence,
                allow_weak_revisions=allow_weak_revisions,
                outcome_kind=outcome_kind,
            )
            self._admission_mode = decision.mode
            if not decision.admitted and decision.reason in (
                "source_pin_drift_detected",
                "stale_pin_cannot_revise_ground_or_hypothesis",
            ):
                self.invalidate_implications(decision.source_pin_digest, reason=decision.reason)
            if record_in_journal:
                self.journal.append(
                    self._next_time(),
                    {
                        "admitted": decision.admitted,
                        "allow_hypothesis_revision": decision.allow_hypothesis_revision,
                        "freshness_policy": decision.freshness_policy,
                        "kind": "session.admission.evaluated",
                        "mode": decision.mode,
                        "reason": decision.reason,
                        "source_pin_digest": decision.source_pin_digest,
                    },
                )
            return decision

    # --- 3-Phase Idempotent Execution (`prepared -> committed -> published`) ---
    def execute_idempotent(
        self,
        namespace: str,
        key: str,
        fn: Callable[[], bytes | str | Mapping[str, Any] | Sequence[Any]],
        *,
        descriptor: Mapping[str, Any] | None = None,
        publish: bool = True,
        handle_ids: Sequence[str] = (),
        require_congruence: bool = False,
    ) -> tuple[OperationState, bytes, bool]:
        """Execute `fn` at most once for `(namespace, key)` via FileVisor's 3-phase `OperationLedger`.

        Returns `(operation_state, result_bytes, executed_now)`.
        - If already `committed` or `published`: NEVER calls `fn` (`executed_now=False`).
          If `publish=True` and status was `committed`, records `operation.published`.
        - If uncommitted: validates any `handle_ids` under DCP-002/003, prepares the operation,
          runs `fn`, commits the result artifact, and optionally publishes.
        """
        with self._lock:
            self._require_open()
            op_id = operation_identity(namespace, key)
            base_desc: dict[str, Any] = dict(descriptor) if descriptor is not None else {}
            base_desc.setdefault("namespace", namespace)
            base_desc.setdefault("key", key)
            base_desc.setdefault("session_id", self.session_id)

            existing = self.operation_ledger.get_state(op_id)
            if existing is not None and existing.status in ("committed", "published"):
                # Replay committed semantic fact without backend re-entry.
                expected_dg = domain_digest("vl.op-desc-check.v1", base_desc)
                stored_check = existing.descriptor.get("_desc_check")
                if stored_check is not None and stored_check != expected_dg:
                    raise OperationLedgerError(
                        "idempotency key reused for a different operation descriptor"
                    )
                result_bytes = self.operation_ledger.read_committed_result(op_id)
                if publish and existing.status == "committed":
                    existing = self.operation_ledger.publish(op_id, logical_time=self._next_time())
                return existing, result_bytes, False

            # Validate referenced handles under DCP-002/003 before executing uncommitted work.
            pinned_list: list[dict[str, Any]] = []
            for hid in sorted(set(handle_ids)):
                dec = self.admit(
                    handle_id=hid,
                    require_congruence=require_congruence,
                    record_in_journal=False,
                )
                if not dec.admitted:
                    raise SessionAdmissionError(
                        f"Admission refused for handle {hid!r}: {dec.reason}"
                    )
                pinned_list.append(revision_pin_to_dict(self.handles.get(hid).pin))

            full_desc = {
                **base_desc,
                "_desc_check": domain_digest("vl.op-desc-check.v1", base_desc),
                "source_pins": pinned_list,
            }
            prepared = self.operation_ledger.prepare(
                namespace, key, full_desc, logical_time=self._next_time()
            )
            raw_out = fn()
            if isinstance(raw_out, bytes):
                result_bytes = raw_out
            elif isinstance(raw_out, str):
                result_bytes = raw_out.encode("utf-8")
            else:
                result_bytes = canonical_bytes(raw_out)

            committed = self.operation_ledger.commit(
                prepared.operation_id, result_bytes, logical_time=self._next_time()
            )
            if publish:
                published = self.operation_ledger.publish(
                    committed.operation_id, logical_time=self._next_time()
                )
                return published, result_bytes, True
            return committed, result_bytes, True

    def publish_operation(self, operation_id: str) -> OperationState:
        with self._lock:
            self._require_open()
            return self.operation_ledger.publish(operation_id, logical_time=self._next_time())

    def pending_publications(self) -> tuple[OperationState, ...]:
        with self._lock:
            self._require_open()
            return self.operation_ledger.pending_publications()

    def read_committed_result(self, operation_id: str) -> bytes:
        with self._lock:
            self._require_open()
            return self.operation_ledger.read_committed_result(operation_id)

    # --- Calibrator, InvariantTaxonomy, and SGL-001 Implications ---
    def _apply_calibrator_event(self, payload: Mapping[str, Any]) -> None:
        self._calibrator["observations"] = int(self._calibrator.get("observations", 0)) + 1
        persp = str(payload["perspective"])
        regime = str(payload["regime"])
        elapsed_us = int(payload["elapsed_us"])
        solved = bool(payload["solved"])
        p_map = self._calibrator.setdefault("perspectives", {})
        rec = p_map.setdefault(
            persp,
            {"n_obs": 0, "n_solved": 0, "regimes": {}, "total_elapsed_us": 0},
        )
        rec["n_obs"] = int(rec["n_obs"]) + 1
        rec["n_solved"] = int(rec["n_solved"]) + (1 if solved else 0)
        rec["total_elapsed_us"] = int(rec["total_elapsed_us"]) + elapsed_us
        r_map = rec["regimes"]
        r_rec = r_map.setdefault(regime, {"n_obs": 0, "n_solved": 0})
        r_rec["n_obs"] = int(r_rec["n_obs"]) + 1
        r_rec["n_solved"] = int(r_rec["n_solved"]) + (1 if solved else 0)
        if payload.get("calibrator_state") is not None:
            self._calibrator["raw_state"] = payload["calibrator_state"]

    def record_calibrator_update(
        self,
        perspective: str,
        regime: str,
        elapsed_ms: float | int,
        *,
        solved: bool,
        calibrator_state: Mapping[str, Any] | None = None,
        invariant_ids: Sequence[str] = (),
        features: Sequence[float | int] | None = None,
    ) -> dict[str, Any]:
        """Record an online `InvariantRuntimeCalibrator` telemetry update durably in the session."""
        with self._lock:
            self._require_open()
            if not isinstance(perspective, str) or not perspective.strip():
                raise SessionError("perspective must be a non-empty string.")
            if not isinstance(regime, str) or not regime.strip():
                raise SessionError("regime must be a non-empty string.")
            if type(solved) is not bool:
                raise SessionError("solved must be a strict bool.")
            elapsed_us = max(0, int(round(float(elapsed_ms) * 1000.0)))
            event: dict[str, Any] = {
                "calibrator_state": (
                    json.loads(canonical_bytes(dict(calibrator_state)).decode("utf-8"))
                    if calibrator_state is not None
                    else None
                ),
                "elapsed_us": elapsed_us,
                "features": [round(float(x), 6) for x in features] if features is not None else None,
                "invariant_ids": sorted({str(x) for x in invariant_ids if str(x)}),
                "kind": "session.calibrator.updated",
                "perspective": perspective,
                "regime": regime,
                "solved": solved,
            }
            self.journal.append(self._next_time(), event)
            self._apply_calibrator_event(event)
            return dict(self._calibrator)

    def get_calibrator_state(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(canonical_bytes(self._calibrator).decode("utf-8"))

    def record_invariant(
        self,
        invariant_id: str,
        record: Mapping[str, Any],
        *,
        taxonomy_snapshot: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist an `InvariantTaxonomy` record inside the session journal and checkpoint cut."""
        with self._lock:
            self._require_open()
            if not isinstance(invariant_id, str) or not invariant_id.strip():
                raise SessionError("invariant_id must be a non-empty string.")
            clean_rec = json.loads(canonical_bytes(dict(record)).decode("utf-8"))
            self.journal.append(
                self._next_time(),
                {
                    "invariant_id": invariant_id,
                    "kind": "session.invariant.recorded",
                    "record": clean_rec,
                },
            )
            self._invariant_taxonomy.setdefault("records", {})[invariant_id] = clean_rec
            if taxonomy_snapshot is not None:
                self._invariant_taxonomy["snapshot"] = json.loads(
                    canonical_bytes(dict(taxonomy_snapshot)).decode("utf-8")
                )
            return clean_rec

    def get_invariant_taxonomy(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(canonical_bytes(self._invariant_taxonomy).decode("utf-8"))

    def _apply_implication_record(
        self,
        source_pin_digest: str,
        a: int | str,
        b: int | str,
        *,
        handle_id: str | None,
        proof_digest: str,
    ) -> bool:
        bucket = self._implications.setdefault(
            source_pin_digest, {"edges": [], "handle_id": handle_id}
        )
        if handle_id is not None and bucket.get("handle_id") is None:
            bucket["handle_id"] = handle_id
        for edge in bucket["edges"]:
            if edge["a"] == a and edge["b"] == b:
                return False
        bucket["edges"].append({"a": a, "b": b, "proof_digest": proof_digest})
        bucket["edges"].sort(key=lambda e: (str(e["a"]), str(e["b"])))
        return True

    def _find_handle_for_pin(self, source_pin_digest: str, handle_id: str | None) -> VirtualHandle | None:
        if handle_id is not None:
            return self.handles.get(handle_id)
        bucket = self._implications.get(source_pin_digest)
        if bucket is not None and bucket.get("handle_id"):
            try:
                return self.handles.get(str(bucket["handle_id"]))
            except KeyError:
                pass
        for desc in self.handles.list_handles():
            if desc["pin_digest"] == source_pin_digest:
                return self.handles.get(desc["handle_id"])
        return None

    def record_implication(
        self,
        source_pin_digest: str,
        a: int | str,
        b: int | str,
        *,
        handle_id: str | None = None,
        proof_digest: str | None = None,
    ) -> dict[str, Any]:
        """Admit a source-pin-bound `SGL-001` implication edge `a -> b` (auto-refusing drifted pins)."""
        with self._lock:
            self._require_open()
            if not _is_hex64(source_pin_digest):
                raise SessionError("source_pin_digest must be a 64-char hex SHA-256 digest.")
            if type(a) not in (int, str) or type(b) not in (int, str) or isinstance(a, bool) or isinstance(b, bool):
                raise SessionError("Implication endpoints (a, b) must be int literals or strings.")

            h = self._find_handle_for_pin(source_pin_digest, handle_id)
            if h is not None:
                try:
                    live_pin = h.revalidate()
                except SourcePinDriftError:
                    self.invalidate_implications(source_pin_digest, reason="implication_record_pin_drift")
                    self._admission_mode = "refused"
                    raise
                if pin_digest(live_pin) != source_pin_digest:
                    self.invalidate_implications(source_pin_digest, reason="implication_pin_mismatch")
                    self._admission_mode = "refused"
                    raise SourcePinDriftError(
                        f"Handle {h.handle_id!r} live pin differs from implication source_pin_digest."
                    )

            eff_proof = (
                proof_digest
                if proof_digest is not None
                else domain_digest("vl.sgl001-implication.v1", {"a": a, "b": b, "pin": source_pin_digest})
            )
            if not _is_hex64(eff_proof):
                raise SessionError("proof_digest must be a 64-char hex SHA-256 digest.")

            added = self._apply_implication_record(
                source_pin_digest, a, b, handle_id=(h.handle_id if h is not None else handle_id), proof_digest=eff_proof
            )
            if added:
                self.journal.append(
                    self._next_time(),
                    {
                        "a": a,
                        "b": b,
                        "handle_id": h.handle_id if h is not None else handle_id,
                        "kind": "session.implication.recorded",
                        "proof_digest": eff_proof,
                        "source_pin_digest": source_pin_digest,
                    },
                )
            return {
                "a": a,
                "b": b,
                "added": added,
                "proof_digest": eff_proof,
                "source_pin_digest": source_pin_digest,
                "total_implication_edges": self.implication_edge_count(),
            }

    def invalidate_implications(self, source_pin_digest: str, *, reason: str = "source_pin_drift") -> int:
        """Invalidate and journal removal of all SGL-001 implications bound to a drifted source pin."""
        with self._lock:
            self._require_open()
            bucket = self._implications.pop(source_pin_digest, None)
            removed = len(bucket["edges"]) if bucket is not None else 0
            if removed > 0:
                self.journal.append(
                    self._next_time(),
                    {
                        "kind": "session.implications.invalidated",
                        "reason": reason,
                        "removed_edges": removed,
                        "source_pin_digest": source_pin_digest,
                    },
                )
            return removed

    def query_implications(
        self,
        source_pin_digest: str,
        a: int | str,
        b: int | str,
        *,
        handle_id: str | None = None,
    ) -> dict[str, Any]:
        """Compose verified `SGL-001` implication edges `a ->* b` strictly within one valid source pin."""
        with self._lock:
            self._require_open()
            if not _is_hex64(source_pin_digest):
                raise SessionError("source_pin_digest must be a 64-char hex SHA-256 digest.")
            h = self._find_handle_for_pin(source_pin_digest, handle_id)
            if h is not None:
                try:
                    live_pin = h.revalidate()
                except SourcePinDriftError:
                    self.invalidate_implications(source_pin_digest, reason="implication_query_pin_drift")
                    self._admission_mode = "refused"
                    raise
                if pin_digest(live_pin) != source_pin_digest:
                    self.invalidate_implications(source_pin_digest, reason="implication_query_pin_mismatch")
                    self._admission_mode = "refused"
                    raise SourcePinDriftError(
                        f"Refused SGL-001 implication reuse: handle {h.handle_id!r} pin drifted."
                    )

            bucket = self._implications.get(source_pin_digest)
            if bucket is None:
                return {
                    "edge_count": 0,
                    "implied": False,
                    "path": [],
                    "source_pin_digest": source_pin_digest,
                }

            adj: dict[int | str, list[int | str]] = {}
            for edge in bucket["edges"]:
                u, v = edge["a"], edge["b"]
                adj.setdefault(u, []).append(v)
                # Boolean contraposition (-v -> -u) for integer DIMACS literals.
                if type(u) is int and type(v) is int and u != 0 and v != 0:
                    adj.setdefault(-v, []).append(-u)

            q: deque[tuple[int | str, list[int | str]]] = deque([(a, [a])])
            seen: set[int | str] = {a}
            while q:
                cur, path = q.popleft()
                for nxt in adj.get(cur, ()):
                    if nxt == b:
                        return {
                            "edge_count": len(bucket["edges"]),
                            "implied": True,
                            "path": path + [b],
                            "source_pin_digest": source_pin_digest,
                        }
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append((nxt, path + [nxt]))
            return {
                "edge_count": len(bucket["edges"]),
                "implied": False,
                "path": [],
                "source_pin_digest": source_pin_digest,
            }

    def implication_edge_count(self) -> int:
        with self._lock:
            return sum(len(b.get("edges", ())) for b in self._implications.values())

    # --- Consistent-Cut Checkpoint, Lineage Verification, GC, and Canonical Receipt ---
    def _build_snapshot_payload(self) -> bytes:
        snap = {
            "admission_mode": self._admission_mode,
            "calibrator": self._calibrator,
            "freshness_policy": self.freshness_policy,
            "ground_version": self.ground_version,
            "handles": self.handles.snapshot_descriptors(),
            "implications": self._implications,
            "intention_rev": self.intention_rev,
            "invariant_taxonomy": self._invariant_taxonomy,
            "logical_time": self._logical_time,
            "schema": "vl.workbench-session-snapshot.v1",
            "session_id": self.session_id,
            "state_rev": self.state_rev,
        }
        return canonical_bytes(snap)

    def checkpoint(self) -> dict[str, Any]:
        """Seal a consistent `RecoveryEnvelope v2` cut into `SQLiteRecoveryLineageAuthority`."""
        with self._lock:
            self._require_open()
            # Ensure mounted handles are valid under current freshness before sealing!
            if self.freshness_policy == "current":
                self.revalidate_handles(strict=True)

            # If journal has not advanced since last sealed head, emit a canonical checkpoint
            # heartbeat so lineage advances monotonically only when requested or idempotently.
            current_head = self.lineage.read_head()
            if current_head is not None and self.journal._sequence <= current_head.journal_sequence:
                if self._last_envelope is not None and self._last_head is not None:
                    return {
                        "envelope": self._last_envelope.to_dict(),
                        "generation": self._last_head.generation,
                        "head": self._last_head.to_dict(),
                        "idempotent_reuse": True,
                        "receipt": self.emit_receipt(),
                    }
                self.journal.append(
                    self._next_time(),
                    {"kind": "session.checkpoint.mark", "session_id": self.session_id},
                )

            snapshot_bytes = self._build_snapshot_payload()
            pins = self.handles.revision_pins()
            cursors = {
                "ground_version": self.ground_version,
                "handles": self.handles.snapshot_descriptors(),
                "intention_rev": self.intention_rev,
                "state_rev": self.state_rev,
            }
            envelope = RecoveryEnvelope.capture(
                session_store=self.checkpoint_store,
                ledger=self.operation_ledger,
                session_id=self.session_id,
                interpreter="vl.workbench.session",
                backend_fingerprint=self.backend_fingerprint,
                snapshot=snapshot_bytes,
                source_pins=pins,
                cursors=cursors,
                logical_time=self._logical_time,
            )

            with JournalReader(self.journal.data_path, self.journal.index_path) as reader:
                recovered_ledger = OperationLedger.recover(reader, self.journal, self.artifacts)
                head = self.lineage.seal(envelope, reader=reader, ledger=recovered_ledger)

            paths = self._paths(self.session_dir)
            _atomic_write_json(paths["checkpoint"], envelope.to_dict())
            self._last_envelope = envelope
            self._last_head = head
            self._lineage_verified = True
            return {
                "envelope": envelope.to_dict(),
                "generation": head.generation,
                "head": head.to_dict(),
                "idempotent_reuse": False,
                "receipt": self.emit_receipt(),
            }

    def verify_lineage(self) -> dict[str, Any]:
        """Independently verify SQLite lineage head, `checkpoint.json`, `FVJR` journal, ops, and artifacts."""
        with self._lock:
            self._require_open()
            paths = self._paths(self.session_dir)
            head = self.lineage.read_head()
            if head is None:
                with JournalReader(paths["journal_dat"], paths["journal_idx"]) as reader:
                    frame_count = reader.verify()
                self._lineage_verified = False
                return {
                    "generation": 0,
                    "journal_frame_count": frame_count,
                    "lineage_verified": False,
                    "reason": "no_sealed_checkpoint_yet",
                }
            if not paths["checkpoint"].is_file():
                raise SessionRecoveryError("SQLite lineage head exists but checkpoint.json is missing.")
            envelope = RecoveryEnvelope.from_dict(parse_strict_json(paths["checkpoint"].read_bytes()))
            if (
                head.envelope_digest != envelope.envelope_digest
                or head.journal_sequence != envelope.session.journal.sequence
                or head.journal_receipt != envelope.session.journal.previous_receipt.hex()
            ):
                raise RecoveryLineageConflict(
                    "checkpoint.json does not match authoritative SQLite lineage head."
                )
            with JournalReader(paths["journal_dat"], paths["journal_idx"]) as reader:
                frame_count = reader.verify()
                if frame_count < head.journal_sequence:
                    raise RecoveryLineageConflict(
                        "Journal truncated below authoritative SQLite lineage sequence."
                    )
                if frame_count == head.journal_sequence:
                    recovered_ledger = OperationLedger.recover(reader, self.journal, self.artifacts)
                    verified_head = self.lineage.verify(envelope, reader=reader, ledger=recovered_ledger)
                    uncheckpointed = 0
                else:
                    # Verify receipt-chain continuity across the sealed anchor frame.
                    frames = list(reader.frames())
                    if head.journal_sequence > 0:
                        anchor = frames[head.journal_sequence - 1]
                        if anchor.receipt.hex() != head.journal_receipt:
                            raise RecoveryLineageConflict(
                                "Journal diverged from authoritative SQLite lineage receipt anchor."
                            )
                    verified_head = head
                    uncheckpointed = frame_count - head.journal_sequence
            # Verify all artifact roots carried by the envelope exist and match their SHA-256 digests.
            roots = envelope.referenced_artifacts()
            for ref in roots:
                self.artifacts.get(ref)
            self._lineage_verified = True
            self._last_envelope = envelope
            self._last_head = verified_head
            return {
                "artifact_roots_verified": len(roots),
                "envelope_digest": envelope.envelope_digest,
                "generation": verified_head.generation,
                "head_digest": verified_head.head_digest,
                "journal_frame_count": frame_count,
                "lineage_verified": True,
                "uncheckpointed_frames": uncheckpointed,
            }

    def gc(
        self,
        *,
        dry_run: bool = True,
        catalog_complete: bool = False,
        caller_asserts_quiescent: bool = False,
    ) -> dict[str, Any]:
        """Inventory or sweep unreferenced artifacts via FileVisor's fail-closed `ArtifactStore.collect_unreferenced`."""
        with self._lock:
            self._require_open()
            roots: dict[str, ArtifactRef] = {}
            if self._last_envelope is not None:
                for ref in self._last_envelope.referenced_artifacts():
                    roots[ref.sha256] = ref
            for state in self.operation_ledger._states.values():
                if state.result is not None:
                    roots[state.result.sha256] = state.result
            with JournalReader(self.journal.data_path, self.journal.index_path) as reader:
                for obs_rec in iter_observation_records(reader):
                    if obs_rec.artifact is not None:
                        roots[obs_rec.artifact.sha256] = obs_rec.artifact

            report = self.artifacts.collect_unreferenced(
                roots.values(),
                dry_run=dry_run,
                catalog_complete=catalog_complete,
                caller_asserts_quiescent=caller_asserts_quiescent,
            )
            return {
                "caller_asserts_quiescent": report.caller_asserts_quiescent,
                "candidate_bytes": report.candidate_bytes,
                "candidate_count": len(report.candidate_refs),
                "catalog_complete": report.catalog_complete,
                "deleted_bytes": report.deleted_bytes,
                "deleted_count": len(report.deleted_refs),
                "dry_run": report.dry_run,
                "referenced_count": report.referenced_count,
                "used_bytes": self.artifacts.used_bytes,
            }

    def _operation_counts(self) -> tuple[int, int]:
        committed = sum(
            1
            for st in self.operation_ledger._states.values()
            if st.status in ("committed", "published")
        )
        published = sum(
            1 for st in self.operation_ledger._states.values() if st.status == "published"
        )
        return committed, published

    def emit_receipt(self) -> dict[str, Any]:
        """Emit the deterministic 15-key zero-float `vl.workbench-session.v1` receipt."""
        with self._lock:
            self._require_open()
            head = self.lineage.read_head()
            generation = head.generation if head is not None else 0
            committed, published = self._operation_counts()
            return build_workbench_session_receipt(
                session_id=self.session_id,
                lineage_generation=generation,
                journal_frame_count=int(self.journal._sequence),
                journal_head_digest=self.journal._previous_receipt.hex(),
                mounted_handle_count=len(self.handles),
                strong_pin_count=self.handles.strong_pin_count(),
                operations_committed=committed,
                operations_published=published,
                admission_mode=self._admission_mode,
                freshness_policy=self.freshness_policy,
                calibrator_observations=int(self._calibrator.get("observations", 0)),
                implication_edges=self.implication_edge_count(),
                lineage_verified=bool(self._lineage_verified and generation > 0),
            )

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._require_open()
            receipt = self.emit_receipt()
            return {
                "artifact_used_bytes": self.artifacts.used_bytes,
                "calibrator": self.get_calibrator_state(),
                "ground_version": self.ground_version,
                "handles": self.handles.list_handles(),
                "intention_rev": self.intention_rev,
                "invariant_count": len(self._invariant_taxonomy.get("records", {})),
                "pending_publications": len(self.operation_ledger.pending_publications()),
                "receipt": receipt,
                "session_dir": str(self.session_dir),
                "session_id": self.session_id,
                "state_rev": self.state_rev,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self.journal.close()
            self._closed = True

    def __enter__(self) -> VLWorkbenchSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "AdmissionDecision",
    "DEFAULT_BACKEND_FINGERPRINT",
    "RecoveryLineageConflict",
    "RecoveryLineageError",
    "SessionAdmissionError",
    "SessionError",
    "SessionRecoveryError",
    "VALID_ADMISSION_MODES",
    "VALID_FRESHNESS_POLICIES",
    "VALID_OUTCOME_KINDS",
    "VLWorkbenchSession",
    "WORKBENCH_SESSION_REQUIRED_KEYS",
    "WORKBENCH_SESSION_SCHEMA",
    "build_workbench_session_receipt",
    "evaluate_admission",
    "verify_workbench_session_receipt",
]
