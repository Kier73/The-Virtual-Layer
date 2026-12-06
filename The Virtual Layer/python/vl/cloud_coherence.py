r"""Stage 11 Pillar 2 — Cross-Cloud Sheaf Coherence Auditor & Gen-25 Reconciliation Engine (`vl.cloud_coherence`).

Models multi-surface distributed state across Google Workspace (`G-CPU_SYS_REGISTRY` 14 tabs,
`/G-CPU/00_mailboxes/`, `/G-CPU/02_manifests/BOOT_HEAD.json`) and local `VL-E` git repositories
as an exact-$\mathbb{Q}$ 1-dimensional cellular sheaf $G = (V, E)$ via `vl.sheaf.CellularSheaf`.

Governing cohomology equation:
Let each observed surface $v \in V_{\mathrm{obs}}$ carry an exact-$\mathbb{Q}$ state stalk
$s_v = (g_v, d_v) \in \mathbb{Q}^2$ (generation/epoch $g_v$, canonical digest class $d_v$),
pinned to a gauge vertex $\mathrm{anchor}$ by observation edges $x_v - x_{\mathrm{anchor}} = s_v$,
and linked by coherence constraint edges $R_e(x_v - x_u) = 0$.
By the Fredholm Alternative over $\mathbb{Q}$:
  - Global coherence ($H^1 = 0$) holds iff $\exists x^* \in \mathbb{Q}^{N_0}$ with $\delta^0 x^* = c$;
  - Any split-brain edge $e = (u \to v)$ yields an exact dual 1-cocycle witness $y \in \mathbb{Q}^{N_1}$
    satisfying $(\delta^0)^\top y = \mathbf{0} \land \langle y, c \rangle = R_e(s_u - s_v) \neq 0$.

Strict READ-ONLY cloud loaders: uses `gsheets readonly`, `gdrive readonly`, and `git` via
`subprocess.run(..., shell=False)` with strict input validation and bounded local RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

from vl.canonical import (
    CanonicalError,
    domain_digest,
    parse_strict_json,
    validate_canonical_metadata_v1,
)
from vl.sheaf import CellularSheaf, SheafEdge, SheafResolution

WORKSPACE_COHERENCE_SCHEMA: str = "vl.workspace-coherence.v1"

# Default live Google Workspace IDs for G-CPU (kier73research@gmail.com)
DEFAULT_GCPU_REGISTRY_SHEET_ID: str = "1qIdAqkYiXkjmFMHXjF5kfv26ZVcQYmtvvV8w1xfs0Pg"
DEFAULT_GCPU_ROOT_FOLDER_ID: str = "1DEsA2l0uwWYNhYAPn5qYo00ZLl3nprRI"
DEFAULT_GCPU_MAILBOXES_FOLDER_ID: str = "1XP5BkvVKjnwEq0IBZXS2btZPLlAfdP4s"
DEFAULT_GCPU_MANIFESTS_FOLDER_ID: str = "18O8GiJmQsI04ZqopJ-_9oe9HKOGB-xdC"
DEFAULT_GCPU_BOOT_HEAD_FILE_ID: str = "1CWPZ-vNGHDkk36tZI83XzahfBC8SZIh5"

EXPECTED_REGISTRY_TABS: tuple[str, ...] = (
    "Mailbox_Queue",
    "Memory_Map",
    "Clock_Domains",
    "Lineage_HighWater",
    "Integrity_ALU",
    "CPU_Exec",
    "Neural_NPU",
    "Semantic_ALU",
    "Boot_Bridge",
    "VL_IDE",
    "Peer_Blackboard",
    "Peer_Workbench",
    "DAG_Frontier",
    "Horizon10_Modules",
)

_DRIVE_ID_RE = re.compile(r"\A[A-Za-z0-9_-]{8,128}\Z")
_A1_RANGE_RE = re.compile(r"\A[A-Za-z0-9_ '!:$]{1,128}\Z")
_GEN_NUM_RE = re.compile(r"(?:gen|generation|MSG-0*)[_-]?(\d{1,4})", re.IGNORECASE)
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")

MAX_MANIFEST_DOWNLOAD_BYTES: int = 1024 * 1024  # 1 MiB strict local RAM bound


class CloudCoherenceError(ValueError):
    """Raised on invalid identifiers, unsafe inputs, or failed READ-ONLY loaders."""


def _validate_drive_id(file_id: str, label: str = "file_id") -> str:
    if type(file_id) is not str or _DRIVE_ID_RE.fullmatch(file_id) is None:
        raise CloudCoherenceError(f"Invalid {label}: {file_id!r}")
    return file_id


def _validate_a1_range(a1_range: str) -> str:
    if type(a1_range) is not str or _A1_RANGE_RE.fullmatch(a1_range) is None:
        raise CloudCoherenceError(f"Invalid A1 range: {a1_range!r}")
    return a1_range


@dataclass(frozen=True)
class SurfaceState:
    """Observed state of one distributed workspace surface (sheaf vertex)."""

    surface_id: str
    plane: str  # "sheets" | "drive" | "local_git"
    generation: int
    lamport_tick: int = 0
    state_digest: str = ""
    status: str = "OBSERVED"
    detail: str = ""

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "detail": self.detail,
            "generation": int(self.generation),
            "lamport_tick": int(self.lamport_tick),
            "plane": self.plane,
            "state_digest": self.state_digest,
            "status": self.status,
            "surface_id": self.surface_id,
        }


@dataclass(frozen=True)
class CoherenceConstraint:
    """Directed consistency constraint between two surfaces in the cellular sheaf."""

    edge_id: str
    src_surface: str
    dst_surface: str
    enforce_digest: bool = False
    description: str = ""


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """Complete multi-surface snapshot of G-CPU (Drive/Sheets) + local VL-E."""

    surfaces: tuple[SurfaceState, ...]
    registry_tabs: tuple[str, ...] = EXPECTED_REGISTRY_TABS
    unsealed_proposals: tuple[str, ...] = ()
    local_git_heads: Mapping[str, str] | None = None
    integrity_alu_verdict: str = "UNKNOWN"
    stale_clock_actor_count: int = 0
    source_mode: str = "offline_fixture"

    def surface_map(self) -> dict[str, SurfaceState]:
        return {s.surface_id: s for s in self.surfaces}


# ============================================================================
# 1. Safe READ-ONLY CLI Wrappers (Zero Shell Injection, Bounded Local RAM)
# ============================================================================

def _run_readonly_cli(
    exe_name: str,
    args: Sequence[str],
    *,
    cwd: str | Path | None = None,
    timeout_sec: float = 30.0,
) -> str:
    """Invoke a whitelisted read-only CLI executable without shell interpolation."""
    if exe_name not in ("gsheets", "gdrive", "git"):
        raise CloudCoherenceError(f"Refused non-whitelisted executable: {exe_name!r}")
    exe_path = shutil.which(exe_name)
    if exe_path is None:
        raise CloudCoherenceError(f"Required CLI executable not found on PATH: {exe_name}")
    # Enforce strict readonly namespace for Google Workspace CLIs
    if exe_name in ("gsheets", "gdrive"):
        if not args or args[0] != "readonly":
            raise CloudCoherenceError(f"Refused non-readonly {exe_name} command: {args!r}")
    proc = subprocess.run(
        [exe_path, *args],
        cwd=str(cwd) if cwd is not None else None,
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()[:400]
        raise CloudCoherenceError(f"{exe_name} {' '.join(args[:3])} failed (rc={proc.returncode}): {err}")
    return proc.stdout


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip().replace(",", "")
        if re.fullmatch(r"-?\d+", s):
            return int(s)
    return default


def _parse_generation_from_name(name: str) -> int | None:
    m = _GEN_NUM_RE.search(name)
    if not m:
        return None
    return int(m.group(1))


def load_local_git_heads(vle_root: str | Path) -> dict[str, str]:
    """Read local git HEAD commit hashes for VL-E and nested git repos (READ-ONLY)."""
    root = Path(vle_root)
    heads: dict[str, str] = {}
    candidates = [("VL-E", root), ("algosolve", root / "algosolve")]
    for label, repo_dir in candidates:
        if not (repo_dir / ".git").exists():
            continue
        try:
            rev = _run_readonly_cli("git", ["rev-parse", "HEAD"], cwd=repo_dir, timeout_sec=10.0).strip()
            if rev:
                heads[label] = rev
        except CloudCoherenceError:
            continue
    return heads


def load_live_workspace_snapshot(
    *,
    registry_sheet_id: str = DEFAULT_GCPU_REGISTRY_SHEET_ID,
    mailboxes_folder_id: str = DEFAULT_GCPU_MAILBOXES_FOLDER_ID,
    manifests_folder_id: str = DEFAULT_GCPU_MANIFESTS_FOLDER_ID,
    boot_head_file_id: str = DEFAULT_GCPU_BOOT_HEAD_FILE_ID,
    vle_root: str | Path | None = None,
    timeout_sec: float = 30.0,
) -> WorkspaceSnapshot:
    """Load live READ-ONLY multi-surface snapshot from Google Sheets, Google Drive, and local git."""
    sheet_id = _validate_drive_id(registry_sheet_id, "registry_sheet_id")
    mb_id = _validate_drive_id(mailboxes_folder_id, "mailboxes_folder_id")
    mf_id = _validate_drive_id(manifests_folder_id, "manifests_folder_id")
    bh_id = _validate_drive_id(boot_head_file_id, "boot_head_file_id")

    # 1. List all tabs in G-CPU_SYS_REGISTRY
    tabs_raw = _run_readonly_cli("gsheets", ["readonly", "list-sheets", sheet_id, "--json"], timeout_sec=timeout_sec)
    tabs_json = parse_strict_json(tabs_raw)
    registry_tabs = tuple(str(item["title"]) for item in tabs_json if isinstance(item, dict) and "title" in item)

    def _read_sheet(a1_range: str) -> list[list[str]]:
        safe_range = _validate_a1_range(a1_range)
        out = _run_readonly_cli("gsheets", ["readonly", "read", sheet_id, safe_range, "--json"], timeout_sec=timeout_sec)
        parsed = parse_strict_json(out)
        if not isinstance(parsed, list):
            return []
        return [[str(c) for c in row] for row in parsed if isinstance(row, list)]

    # 2. Read Lineage_HighWater
    lh_rows = _read_sheet("Lineage_HighWater!A1:J40")
    lh_gen = 0
    lh_digest = ""
    lh_status = "UNKNOWN"
    for row in lh_rows[6:]:
        if not row:
            continue
        g = _safe_int(row[0], -1)
        if g >= lh_gen:
            lh_gen = g
            lh_digest = row[1].strip() if len(row) > 1 else ""
            lh_status = row[7].strip() if len(row) > 7 else "SEALED"
    if lh_gen == 0 and len(lh_rows) > 3 and lh_rows[3]:
        lh_gen = _safe_int(lh_rows[3][0], 0)

    # 3. Read Clock_Domains
    cd_rows = _read_sheet("Clock_Domains!A1:G30")
    cd_max_epoch = 0
    cd_max_tick = 0
    cd_min_actor_epoch: int | None = None
    stale_actors = 0
    for row in cd_rows[6:]:
        if len(row) < 5:
            continue
        tick = _safe_int(row[3], 0)
        epoch = _safe_int(row[4], 0)
        if epoch > cd_max_epoch:
            cd_max_epoch = epoch
        if tick > cd_max_tick:
            cd_max_tick = tick
        if row[0].strip() != "CAUSAL" and epoch > 0:
            cd_min_actor_epoch = epoch if cd_min_actor_epoch is None else min(cd_min_actor_epoch, epoch)
    for row in cd_rows[6:]:
        if len(row) >= 5 and row[0].strip() != "CAUSAL":
            if _safe_int(row[4], 0) < cd_max_epoch:
                stale_actors += 1

    # 4. Read Mailbox_Queue
    mq_rows = _read_sheet("Mailbox_Queue!A1:J40")
    mq_latest_msg = mq_rows[3][2].strip() if len(mq_rows) > 3 and len(mq_rows[3]) > 2 else ""
    mq_gen = _parse_generation_from_name(mq_latest_msg) or 0
    for row in mq_rows[6:]:
        if row:
            g = _parse_generation_from_name(row[0])
            if g is not None and g > mq_gen:
                mq_gen = g

    # 5. Read Integrity_ALU
    ia_rows = _read_sheet("Integrity_ALU!A1:G15")
    ia_verdict = ia_rows[3][0].strip() if len(ia_rows) > 3 and ia_rows[3] else "UNKNOWN"
    ia_gen = lh_gen
    for row in ia_rows[6:]:
        if len(row) >= 5 and row[0].strip() in ("INV-002", "INV-006"):
            ia_gen = max(ia_gen, _safe_int(row[4], 0))

    # 6. Read Peer_Blackboard
    pb_rows = _read_sheet("Peer_Blackboard!A1:F6")
    pb_gen = _safe_int(pb_rows[3][0], 0) if len(pb_rows) > 3 and pb_rows[3] else 0
    pb_digest = pb_rows[3][1].strip() if len(pb_rows) > 3 and len(pb_rows[3]) > 1 else ""

    # 7. Read DAG_Frontier
    df_rows = _read_sheet("DAG_Frontier!A1:J25")
    df_gen = lh_gen
    for row in df_rows[6:]:
        if row and row[0].startswith("R21-"):
            df_gen = max(df_gen, 21)
        elif row and row[0].startswith("G20-"):
            df_gen = max(df_gen, 20)

    # 8. Download and parse BOOT_HEAD.json (strictly bounded RAM via temp dir)
    with tempfile.TemporaryDirectory(prefix="vl_coherence_") as tmpdir:
        bh_path = Path(tmpdir) / "boot_head.json"
        _run_readonly_cli(
            "gdrive",
            ["readonly", "download", bh_id, "--out", str(bh_path)],
            timeout_sec=timeout_sec,
        )
        with bh_path.open("rb") as fh:
            raw_bytes = fh.read(MAX_MANIFEST_DOWNLOAD_BYTES + 1)
        if len(raw_bytes) > MAX_MANIFEST_DOWNLOAD_BYTES:
            raise CloudCoherenceError(
                f"BOOT_HEAD.json exceeds bounded RAM limit (> {MAX_MANIFEST_DOWNLOAD_BYTES} bytes)."
            )
        boot_head = parse_strict_json(raw_bytes)

    bh_hw = (
        boot_head.get("sealed_high_water")
        or boot_head.get("high_water")
        or {}
        if isinstance(boot_head, dict)
        else {}
    )
    bh_gen = _safe_int(bh_hw.get("generation"), 0)
    bh_tick = _safe_int(bh_hw.get("lamport_tick"), 0)
    bh_digest = str(bh_hw.get("state_digest", ""))
    bh_manifest_path = str(bh_hw.get("manifest_path", ""))
    bh_manifest_gen = _parse_generation_from_name(bh_manifest_path) or bh_gen
    bh_status = str(bh_hw.get("status", "UNKNOWN"))

    # 9. List /G-CPU/00_mailboxes/ for unsealed proposals & Gen-24+ artifacts
    mb_raw = _run_readonly_cli(
        "gdrive", ["readonly", "ls", mb_id, "--max", "100", "--json"], timeout_sec=timeout_sec
    )
    mb_items = parse_strict_json(mb_raw)
    unsealed_proposals: list[str] = []
    if isinstance(mb_items, list):
        for item in mb_items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", ""))
            mod = str(item.get("modifiedTime", ""))
            if (
                name.startswith("frag_eg2_")
                or name.startswith("frag_zero_ui_")
                or name.startswith("frag_port_ground_")
                or name.startswith("frag_gen21_")
                or name.startswith("dogfood_run_20261206")
                or name.startswith("live_e2e_swarm_proof_20261206")
                or (name.startswith("frag_") and mod >= "2026-12-01")
            ):
                unsealed_proposals.append(name)
    unsealed_proposals.sort()

    # 10. List /G-CPU/02_manifests/ to detect Gen-24+ / Dec-6 manifests
    mf_raw = _run_readonly_cli(
        "gdrive", ["readonly", "ls", mf_id, "--max", "100", "--json"], timeout_sec=timeout_sec
    )
    mf_items = parse_strict_json(mf_raw)
    has_dec6_manifests = False
    if isinstance(mf_items, list):
        for item in mf_items:
            if isinstance(item, dict) and "20261206" in str(item.get("name", "")):
                has_dec6_manifests = True
                break

    mailbox_candidate_gen = max(bh_gen, lh_gen)
    if unsealed_proposals or has_dec6_manifests:
        mailbox_candidate_gen = max(mailbox_candidate_gen + 1, 24)

    # 11. Local VL-E git heads
    git_heads = load_local_git_heads(vle_root) if vle_root is not None else {}

    surfaces: list[SurfaceState] = [
        SurfaceState(
            surface_id="sheets:Lineage_HighWater",
            plane="sheets",
            generation=lh_gen,
            lamport_tick=cd_max_tick,
            state_digest=lh_digest,
            status=lh_status,
            detail=f"G-CPU_SYS_REGISTRY Lineage_HighWater pinned at Gen {lh_gen}",
        ),
        SurfaceState(
            surface_id="sheets:Clock_Domains",
            plane="sheets",
            generation=cd_max_epoch,
            lamport_tick=cd_max_tick,
            state_digest="",
            status="STALE_ACTOR_ROWS" if stale_actors > 0 else "COHERENT",
            detail=(
                f"Max epoch={cd_max_epoch}, max tick={cd_max_tick}, "
                f"stale_actor_rows={stale_actors} (min_actor_epoch={cd_min_actor_epoch})"
            ),
        ),
        SurfaceState(
            surface_id="sheets:Mailbox_Queue",
            plane="sheets",
            generation=mq_gen,
            lamport_tick=0,
            state_digest="",
            status="LAGGING" if mq_gen < lh_gen else "ALIGNED",
            detail=f"Latest mailbox message={mq_latest_msg or 'unknown'} (Gen {mq_gen})",
        ),
        SurfaceState(
            surface_id="sheets:Integrity_ALU",
            plane="sheets",
            generation=ia_gen,
            lamport_tick=0,
            state_digest="",
            status=ia_verdict,
            detail=f"Reactive ALU verdict={ia_verdict} at Gen {ia_gen}",
        ),
        SurfaceState(
            surface_id="sheets:Peer_Blackboard",
            plane="sheets",
            generation=pb_gen,
            lamport_tick=0,
            state_digest=pb_digest,
            status="OBSERVED",
            detail=f"Peer_Blackboard high-water Gen {pb_gen}",
        ),
        SurfaceState(
            surface_id="sheets:DAG_Frontier",
            plane="sheets",
            generation=df_gen,
            lamport_tick=0,
            state_digest="",
            status="OBSERVED",
            detail=f"DAG_Frontier max staged/completed stage Gen {df_gen}",
        ),
        SurfaceState(
            surface_id="drive:BOOT_HEAD",
            plane="drive",
            generation=bh_gen,
            lamport_tick=bh_tick,
            state_digest=bh_digest,
            status=bh_status,
            detail=f"BOOT_HEAD.json Gen {bh_gen} (tick {bh_tick}), status={bh_status}",
        ),
        SurfaceState(
            surface_id="drive:manifest_head",
            plane="drive",
            generation=bh_manifest_gen,
            lamport_tick=bh_tick,
            state_digest="",
            status="MISMATCH" if bh_manifest_gen != bh_gen else "ALIGNED",
            detail=f"BOOT_HEAD manifest_path={bh_manifest_path} (Gen {bh_manifest_gen})",
        ),
        SurfaceState(
            surface_id="drive:mailboxes_unsealed",
            plane="drive",
            generation=mailbox_candidate_gen,
            lamport_tick=bh_tick,
            state_digest="",
            status="UNSEALED_PROPOSALS" if unsealed_proposals else "CLEAN",
            detail=f"{len(unsealed_proposals)} unsealed staged proposals in /G-CPU/00_mailboxes/",
        ),
    ]

    if git_heads:
        vle_head = git_heads.get("VL-E", "")
        surfaces.append(
            SurfaceState(
                surface_id="local:vl_e_git",
                plane="local_git",
                generation=lh_gen,
                lamport_tick=0,
                state_digest=vle_head,
                status="UNANCHORED_BRIDGE",
                detail=f"Local VL-E HEAD={vle_head[:12]} (repos={sorted(git_heads.keys())})",
            )
        )

    return WorkspaceSnapshot(
        surfaces=tuple(surfaces),
        registry_tabs=registry_tabs,
        unsealed_proposals=tuple(unsealed_proposals),
        local_git_heads=git_heads,
        integrity_alu_verdict=ia_verdict,
        stale_clock_actor_count=stale_actors,
        source_mode="live_readonly",
    )


# ============================================================================
# 2. Exact-Q Cellular Sheaf Builder & Fredholm Obstruction Isolation
# ============================================================================

def default_coherence_constraints(surface_ids: Sequence[str]) -> tuple[CoherenceConstraint, ...]:
    """Build canonical cross-surface consistency edges for all present surfaces."""
    present = set(surface_ids)
    candidates = [
        CoherenceConstraint(
            edge_id="coh:lineage_vs_clock",
            src_surface="sheets:Lineage_HighWater",
            dst_surface="sheets:Clock_Domains",
            enforce_digest=False,
            description="Lineage_HighWater generation must equal Clock_Domains monotonic epoch",
        ),
        CoherenceConstraint(
            edge_id="coh:lineage_vs_mailbox_queue",
            src_surface="sheets:Lineage_HighWater",
            dst_surface="sheets:Mailbox_Queue",
            enforce_digest=False,
            description="Lineage_HighWater generation must match Mailbox_Queue latest coalesced message",
        ),
        CoherenceConstraint(
            edge_id="coh:clock_vs_mailbox_queue",
            src_surface="sheets:Clock_Domains",
            dst_surface="sheets:Mailbox_Queue",
            enforce_digest=False,
            description="Clock_Domains monotonic epoch must match Mailbox_Queue latest coalesced message",
        ),
        CoherenceConstraint(
            edge_id="coh:lineage_vs_integrity_alu",
            src_surface="sheets:Lineage_HighWater",
            dst_surface="sheets:Integrity_ALU",
            enforce_digest=False,
            description="Lineage_HighWater generation must match Integrity_ALU audited generation",
        ),
        CoherenceConstraint(
            edge_id="coh:lineage_vs_peer_blackboard",
            src_surface="sheets:Lineage_HighWater",
            dst_surface="sheets:Peer_Blackboard",
            enforce_digest=False,
            description="Lineage_HighWater generation must match Peer_Blackboard high-water generation",
        ),
        CoherenceConstraint(
            edge_id="coh:lineage_vs_dag_frontier",
            src_surface="sheets:Lineage_HighWater",
            dst_surface="sheets:DAG_Frontier",
            enforce_digest=False,
            description="Lineage_HighWater generation must match DAG_Frontier completed stage generation",
        ),
        CoherenceConstraint(
            edge_id="coh:lineage_vs_boot_head",
            src_surface="sheets:Lineage_HighWater",
            dst_surface="drive:BOOT_HEAD",
            enforce_digest=True,
            description="Lineage_HighWater and Drive BOOT_HEAD.json must agree on generation AND state_digest",
        ),
        CoherenceConstraint(
            edge_id="coh:boot_head_vs_manifest_head",
            src_surface="drive:BOOT_HEAD",
            dst_surface="drive:manifest_head",
            enforce_digest=False,
            description="BOOT_HEAD.json generation must match its own manifest_path generation",
        ),
        CoherenceConstraint(
            edge_id="coh:boot_head_vs_unsealed_mailboxes",
            src_surface="drive:BOOT_HEAD",
            dst_surface="drive:mailboxes_unsealed",
            enforce_digest=False,
            description="BOOT_HEAD.json must have sealed all staged proposals in /G-CPU/00_mailboxes/",
        ),
        CoherenceConstraint(
            edge_id="coh:lineage_vs_local_vle_git",
            src_surface="sheets:Lineage_HighWater",
            dst_surface="local:vl_e_git",
            enforce_digest=False,
            description="Local VL-E git bridge generation anchor must align with Lineage_HighWater",
        ),
    ]
    return tuple(c for c in candidates if c.src_surface in present and c.dst_surface in present)


def _assign_digest_classes(surfaces: Sequence[SurfaceState]) -> dict[str, int]:
    """Deterministically map distinct non-empty state_digests to integer classes (0 = primary lineage)."""
    primary_digest = ""
    for s in surfaces:
        if s.surface_id == "sheets:Lineage_HighWater" and s.state_digest:
            primary_digest = s.state_digest
            break
    distinct = sorted({s.state_digest for s in surfaces if s.state_digest and s.state_digest != primary_digest})
    mapping: dict[str, int] = {}
    if primary_digest:
        mapping[primary_digest] = 0
        offset = 1
    else:
        offset = 0
    for idx, d in enumerate(distinct):
        mapping[d] = idx + offset
    return mapping


def _build_global_sheaf(
    surfaces: Sequence[SurfaceState],
    constraints: Sequence[CoherenceConstraint],
) -> tuple[CellularSheaf, dict[str, tuple[Fraction, ...]], dict[str, int]]:
    """Construct the exact-Q cellular sheaf and its edge discrepancy cochain `c`."""
    digest_classes = _assign_digest_classes(surfaces)
    stalk_dims: dict[str, int] = {"anchor": 2}
    edges: list[SheafEdge] = []
    discrepancies: dict[str, tuple[Fraction, ...]] = {}

    id2 = ((Fraction(1, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(1, 1)))
    proj_gen = ((Fraction(1, 1), Fraction(0, 1)),)

    for s in sorted(surfaces, key=lambda item: item.surface_id):
        stalk_dims[s.surface_id] = 2
        obs_eid = f"obs:{s.surface_id}"
        edges.append(
            SheafEdge(
                edge_id=obs_eid,
                src_stalk="anchor",
                dst_stalk=s.surface_id,
                src_map=id2,
                dst_map=id2,
            )
        )
        d_cls = digest_classes.get(s.state_digest, 0) if s.state_digest else 0
        discrepancies[obs_eid] = (Fraction(s.generation, 1), Fraction(d_cls, 1))

    for c in constraints:
        rmap = id2 if c.enforce_digest else proj_gen
        edges.append(
            SheafEdge(
                edge_id=c.edge_id,
                src_stalk=c.src_surface,
                dst_stalk=c.dst_surface,
                src_map=rmap,
                dst_map=rmap,
            )
        )
        discrepancies[c.edge_id] = (Fraction(0, 1), Fraction(0, 1)) if c.enforce_digest else (Fraction(0, 1),)

    return CellularSheaf(stalk_dims, edges, modulus=None), discrepancies, digest_classes


def _isolate_edge_obstructions(
    surfaces_by_id: Mapping[str, SurfaceState],
    constraints: Sequence[CoherenceConstraint],
    digest_classes: Mapping[str, int],
) -> list[dict[str, Any]]:
    """Run minimal triangle sub-sheaf RREF on every constraint edge to isolate ALL split-brain edges."""
    id2 = ((Fraction(1, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(1, 1)))
    proj_gen = ((Fraction(1, 1), Fraction(0, 1)),)
    obstructions: list[dict[str, Any]] = []

    for c in constraints:
        u = surfaces_by_id[c.src_surface]
        v = surfaces_by_id[c.dst_surface]
        rmap = id2 if c.enforce_digest else proj_gen
        sub_sheaf = CellularSheaf(
            {"anchor": 2, u.surface_id: 2, v.surface_id: 2},
            [
                SheafEdge(f"obs:{u.surface_id}", "anchor", u.surface_id, id2, id2),
                SheafEdge(f"obs:{v.surface_id}", "anchor", v.surface_id, id2, id2),
                SheafEdge(c.edge_id, u.surface_id, v.surface_id, rmap, rmap),
            ],
            modulus=None,
        )
        u_vec = (Fraction(u.generation, 1), Fraction(digest_classes.get(u.state_digest, 0), 1))
        v_vec = (Fraction(v.generation, 1), Fraction(digest_classes.get(v.state_digest, 0), 1))
        sub_disc = {
            f"obs:{u.surface_id}": u_vec,
            f"obs:{v.surface_id}": v_vec,
            c.edge_id: (Fraction(0, 1), Fraction(0, 1)) if c.enforce_digest else (Fraction(0, 1),),
        }
        res = sub_sheaf.resolve(sub_disc)
        if not res.consistent:
            # Compute exact Fredholm pairing <y, c>
            c_flat: list[Fraction] = list(u_vec) + list(v_vec) + list(sub_disc[c.edge_id])
            assert res.obstruction_witness_y is not None
            pairing = sum((yi * ci for yi, ci in zip(res.obstruction_witness_y, c_flat)), Fraction(0, 1))
            obstructions.append(
                {
                    "description": c.description,
                    "dst_generation": int(v.generation),
                    "dst_state_digest": v.state_digest,
                    "dst_surface": v.surface_id,
                    "edge_id": c.edge_id,
                    "enforce_digest": bool(c.enforce_digest),
                    "fredholm_pairing": str(pairing),
                    "generation_delta": int(v.generation - u.generation),
                    "obstruction_witness_y": [str(val) for val in res.obstruction_witness_y],
                    "src_generation": int(u.generation),
                    "src_state_digest": u.state_digest,
                    "src_surface": u.surface_id,
                }
            )
    return obstructions


# ============================================================================
# 3. Gen-25 Coalesce Plan Generator & Canonical Receipt Emitter
# ============================================================================

def build_gen25_coalesce_plan(
    snapshot: WorkspaceSnapshot,
    obstructions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Generate a deterministic, actionable Gen-25 reconciliation plan from isolated H^1 obstructions."""
    max_gen = max((s.generation for s in snapshot.surfaces), default=0)
    target_gen = max(max_gen + 1, 25) if obstructions or snapshot.unsealed_proposals else max_gen

    missing_tabs = sorted(set(EXPECTED_REGISTRY_TABS) - set(snapshot.registry_tabs))
    steps: list[dict[str, Any]] = []
    step_num = 1

    if missing_tabs:
        steps.append(
            {
                "action": "restore_missing_registry_tabs",
                "details": f"Restore missing G-CPU_SYS_REGISTRY tabs: {', '.join(missing_tabs)}",
                "step": step_num,
                "target_surface": "sheets:G-CPU_SYS_REGISTRY",
            }
        )
        step_num += 1

    for obs in obstructions:
        eid = str(obs["edge_id"])
        src = str(obs["src_surface"])
        dst = str(obs["dst_surface"])
        delta = int(obs["generation_delta"])
        if eid == "coh:lineage_vs_mailbox_queue":
            action = "backfill_mailbox_queue"
            details = f"Advance {dst} (Gen {obs['dst_generation']}) to Gen {target_gen} with coalesced Gen 18..{target_gen} RACK rows."
        elif eid == "coh:lineage_vs_boot_head":
            action = "reconcile_lineage_and_boot_head"
            details = (
                f"Coalesce {src} (Gen {obs['src_generation']}) and {dst} (Gen {obs['dst_generation']}) "
                f"into one canonical Gen {target_gen} state_digest and predecessor chain."
            )
        elif eid == "coh:boot_head_vs_manifest_head":
            action = "emit_aligned_gen_manifest"
            details = (
                f"Emit /G-CPU/02_manifests/gen{target_gen}_manifest.json and "
                f"/G-CPU/03_checkpoints/gen{target_gen}_checkpoint.json matching BOOT_HEAD Gen {target_gen}."
            )
        elif eid == "coh:boot_head_vs_unsealed_mailboxes":
            action = "coalesce_unsealed_mailbox_proposals"
            details = (
                f"NCR-022 coalesce {len(snapshot.unsealed_proposals)} unsealed proposals in /G-CPU/00_mailboxes/ "
                f"into Gen {target_gen} manifest."
            )
        else:
            action = "align_surface_pair"
            details = f"Reconcile {src} (Gen {obs['src_generation']}) <-> {dst} (Gen {obs['dst_generation']}, delta={delta}) to Gen {target_gen}."
        steps.append(
            {
                "action": action,
                "details": details,
                "resolves_edge": eid,
                "step": step_num,
                "target_surface": dst,
            }
        )
        step_num += 1

    if snapshot.stale_clock_actor_count > 0:
        steps.append(
            {
                "action": "sync_stale_clock_actor_rows",
                "details": f"Advance {snapshot.stale_clock_actor_count} lagging actor rows in Clock_Domains to Epoch {target_gen}.",
                "step": step_num,
                "target_surface": "sheets:Clock_Domains",
            }
        )
        step_num += 1

    if obstructions or snapshot.unsealed_proposals:
        steps.append(
            {
                "action": "ed25519_quorum2_seal_and_reaudit",
                "details": (
                    f"Sign Gen {target_gen} manifest with GCPU-CU-01 Ed25519 key, update G-CPU_SYS_REGISTRY + BOOT_HEAD.json "
                    f"atomically, and re-run vl.cloud_coherence until H^1 == 0 and Integrity_ALU == ALL_INVARIANTS_GREEN."
                ),
                "step": step_num,
                "target_surface": "all_surfaces",
            }
        )

    return {
        "missing_registry_tabs": missing_tabs,
        "requires_ed25519_signing": bool(obstructions or snapshot.unsealed_proposals),
        "step_count": len(steps),
        "steps": steps,
        "target_generation": int(target_gen),
        "unsealed_proposal_count": len(snapshot.unsealed_proposals),
        "unsealed_proposals": list(snapshot.unsealed_proposals),
    }


def audit_workspace_coherence(
    snapshot: WorkspaceSnapshot,
    *,
    constraints: Sequence[CoherenceConstraint] | None = None,
) -> dict[str, Any]:
    """Run exact-Q CellularSheaf H^1 coherence audit and emit canonical `vl.workspace-coherence.v1` receipt."""
    if not snapshot.surfaces:
        raise CloudCoherenceError("WorkspaceSnapshot must contain at least one surface.")
    surfaces_by_id = snapshot.surface_map()
    active_constraints = (
        tuple(constraints)
        if constraints is not None
        else default_coherence_constraints(tuple(surfaces_by_id.keys()))
    )

    sheaf, discrepancies, digest_classes = _build_global_sheaf(snapshot.surfaces, active_constraints)
    resolution: SheafResolution = sheaf.resolve(discrepancies)
    obstructions = _isolate_edge_obstructions(surfaces_by_id, active_constraints, digest_classes)

    # Identify sparse faulty stalks (if any single surface explains all discrepancies)
    # Only pass 1D/scalar-compatible check if all edges are 1D; for 2D mixed sheaf we compute
    # exact single-surface leave-one-out consistency directly!
    quarantined_surfaces: list[str] = []
    if not resolution.consistent:
        for cand in sorted(surfaces_by_id.keys()):
            sub_constraints = [
                c for c in active_constraints if c.src_surface != cand and c.dst_surface != cand
            ]
            if not sub_constraints:
                continue
            sub_surfaces = [s for s in snapshot.surfaces if s.surface_id != cand]
            sub_sheaf, sub_disc, _ = _build_global_sheaf(sub_surfaces, sub_constraints)
            if sub_sheaf.resolve(sub_disc).consistent:
                quarantined_surfaces.append(cand)

    coalesce_plan = build_gen25_coalesce_plan(snapshot, obstructions)
    missing_tabs = coalesce_plan["missing_registry_tabs"]

    body: dict[str, Any] = {
        "coalesce_plan": coalesce_plan,
        "coherent": bool(resolution.consistent),
        "constraint_count": len(active_constraints),
        "h1_obstruction_count": len(obstructions),
        "integrity_alu_verdict": snapshot.integrity_alu_verdict,
        "local_git_heads": dict(sorted((snapshot.local_git_heads or {}).items())),
        "missing_registry_tabs": missing_tabs,
        "obstructions": obstructions,
        "quarantined_surfaces": quarantined_surfaces,
        "registry_tab_count": len(snapshot.registry_tabs),
        "schema": WORKSPACE_COHERENCE_SCHEMA,
        "sheaf_bundle": resolution.bundle,
        "source_mode": snapshot.source_mode,
        "stale_clock_actor_count": int(snapshot.stale_clock_actor_count),
        "surface_count": len(snapshot.surfaces),
        "surfaces": [s.to_canonical_dict() for s in sorted(snapshot.surfaces, key=lambda x: x.surface_id)],
    }
    validate_canonical_metadata_v1(body)
    receipt = dict(body)
    receipt["receipt_digest"] = domain_digest(WORKSPACE_COHERENCE_SCHEMA, body)
    return receipt


def _parse_exact_fraction(value: Any) -> Fraction:
    """Strictly parse an exact rational (int or canonical string, rejecting bool/float/NaN/div0)."""
    if type(value) is int:
        return Fraction(value, 1)
    if type(value) is str:
        s = value.strip()
        if not s:
            raise ValueError("Empty rational string.")
        return Fraction(s)
    raise TypeError(f"Unsupported rational token type: {type(value).__name__}")


def verify_workspace_coherence_receipt(receipt: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Fail-closed exact-Q verification of a `vl.workspace-coherence.v1` receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ("Receipt must be a mapping.",)
    if receipt.get("schema") != WORKSPACE_COHERENCE_SCHEMA:
        errors.append(f"Unexpected schema: {receipt.get('schema')!r}")

    claimed_digest = receipt.get("receipt_digest")
    if type(claimed_digest) is not str or _SHA256_RE.fullmatch(claimed_digest) is None:
        errors.append("Missing or malformed receipt_digest.")
    else:
        body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        try:
            validate_canonical_metadata_v1(body)
            expected_digest = domain_digest(WORKSPACE_COHERENCE_SCHEMA, body)
            if claimed_digest != expected_digest:
                errors.append("receipt_digest mismatch (tampered receipt).")
        except (CanonicalError, TypeError, ValueError) as exc:
            errors.append(f"Canonical metadata violation: {exc}")

    # Verify embedded vl.sheaf-bundle.v1 algebraically in exact Q (strictly fail-closed)
    sb = receipt.get("sheaf_bundle")
    if not isinstance(sb, Mapping) or sb.get("schema") != "vl.sheaf-bundle.v1":
        errors.append("Missing or invalid embedded vl.sheaf-bundle.v1.")
    else:
        sb_claimed = sb.get("bundle_digest")
        sb_body = {k: v for k, v in sb.items() if k != "bundle_digest"}
        try:
            if sb_claimed != domain_digest("vl.sheaf-bundle.v1", sb_body):
                errors.append("sheaf_bundle.bundle_digest mismatch.")
        except (CanonicalError, TypeError, ValueError) as exc:
            errors.append(f"sheaf_bundle canonicalization error: {exc}")

        if type(sb.get("consistent")) is not bool or type(receipt.get("coherent")) is not bool:
            errors.append("consistent / coherent flags must be exact booleans.")
        elif sb.get("consistent") != receipt.get("coherent"):
            errors.append("Top-level coherent flag disagrees with sheaf_bundle.consistent.")

        n0_raw = sb.get("n0_dim")
        n1_raw = sb.get("n1_dim")
        if type(n0_raw) is not int or type(n1_raw) is not int or n0_raw < 0 or n1_raw < 0:
            errors.append("sheaf_bundle n0_dim/n1_dim must be non-negative exact integers.")
            return False, tuple(errors)
        n0, n1 = n0_raw, n1_raw

        c_raw = sb.get("cochain_c")
        delta_raw = sb.get("delta0")
        if not isinstance(c_raw, list) or len(c_raw) != n1:
            errors.append("sheaf_bundle cochain_c must be a list of length n1_dim.")
            return False, tuple(errors)
        if not isinstance(delta_raw, list):
            errors.append("sheaf_bundle delta0 must be a list of [row, col, val] triples.")
            return False, tuple(errors)

        try:
            c_vec = [_parse_exact_fraction(x) for x in c_raw]
        except (ValueError, ZeroDivisionError, TypeError) as exc:
            errors.append(f"Invalid rational in sheaf_bundle.cochain_c: {exc}")
            return False, tuple(errors)

        triples: list[tuple[int, int, Fraction]] = []
        for idx, item in enumerate(delta_raw):
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                errors.append(f"Malformed delta0 triple at index {idx}.")
                return False, tuple(errors)
            r_raw, col_raw, val_raw = item
            if type(r_raw) is not int or type(col_raw) is not int:
                errors.append(f"Non-integer delta0 index at triple {idx}.")
                return False, tuple(errors)
            if not (0 <= r_raw < n1) or not (0 <= col_raw < n0):
                errors.append(f"Out-of-bounds delta0 index ({r_raw}, {col_raw}) for ({n1}, {n0}).")
                return False, tuple(errors)
            try:
                triples.append((r_raw, col_raw, _parse_exact_fraction(val_raw)))
            except (ValueError, ZeroDivisionError, TypeError) as exc:
                errors.append(f"Invalid rational in delta0 triple {idx}: {exc}")
                return False, tuple(errors)

        if sb.get("consistent") is True:
            x_raw = sb.get("global_section")
            if not isinstance(x_raw, list) or len(x_raw) != n0:
                errors.append("Missing or malformed global_section on consistent bundle.")
            else:
                try:
                    x_vec = [_parse_exact_fraction(v) for v in x_raw]
                except (ValueError, ZeroDivisionError, TypeError) as exc:
                    errors.append(f"Invalid rational in global_section: {exc}")
                else:
                    lhs = [Fraction(0, 1) for _ in range(n1)]
                    for r, col, val in triples:
                        lhs[r] += val * x_vec[col]
                    if lhs != c_vec:
                        errors.append("Exact-Q global section fails delta0 * x == c.")
        elif sb.get("consistent") is False:
            y_raw = sb.get("obstruction_witness_y")
            if not isinstance(y_raw, list) or len(y_raw) != n1:
                errors.append("Missing or malformed obstruction_witness_y on inconsistent bundle.")
            else:
                try:
                    y_vec = [_parse_exact_fraction(v) for v in y_raw]
                except (ValueError, ZeroDivisionError, TypeError) as exc:
                    errors.append(f"Invalid rational in obstruction_witness_y: {exc}")
                else:
                    # Verify (delta^0)^T y == 0
                    dty = [Fraction(0, 1) for _ in range(n0)]
                    for r, col, val in triples:
                        dty[col] += val * y_vec[r]
                    if any(v != 0 for v in dty):
                        errors.append("Exact-Q Fredholm witness fails (delta0)^T * y == 0.")
                    pairing = sum((yi * ci for yi, ci in zip(y_vec, c_vec)), Fraction(0, 1))
                    if pairing == 0:
                        errors.append("Exact-Q Fredholm witness fails <y, c> != 0.")

    return (len(errors) == 0), tuple(errors)


def render_coalesce_plan_markdown(receipt: Mapping[str, Any]) -> str:
    """Render a human-readable Markdown summary of the coherence audit and Gen-25 Coalesce Plan."""
    plan = receipt.get("coalesce_plan", {})
    obstructions = receipt.get("obstructions", [])
    surfaces = receipt.get("surfaces", [])
    coherent = bool(receipt.get("coherent"))
    target_gen = plan.get("target_generation", 0)

    lines: list[str] = [
        f"# Cross-Cloud Sheaf Coherence Audit & Gen-{target_gen} Coalesce Plan",
        "",
        f"- **Schema:** `{receipt.get('schema')}`",
        f"- **Receipt Digest:** `{receipt.get('receipt_digest', '')}`",
        f"- **Source Mode:** `{receipt.get('source_mode', '')}`",
        f"- **Global Cohomology Verdict:** `{'H^1 = 0 (COHERENT)' if coherent else 'H^1 != 0 (SPLIT_BRAIN)'}`",
        f"- **Surfaces Audited:** {receipt.get('surface_count', 0)} | **Obstruction Edges:** {receipt.get('h1_obstruction_count', 0)} | **Registry Tabs:** {receipt.get('registry_tab_count', 0)}/14",
        f"- **Integrity_ALU Verdict:** `{receipt.get('integrity_alu_verdict', 'UNKNOWN')}` | **Stale Clock Actor Rows:** {receipt.get('stale_clock_actor_count', 0)}",
        "",
        "## 1. Audited Surface Stalks",
        "",
        "| Surface | Plane | Generation | Tick | Status |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for s in surfaces:
        lines.append(
            f"| `{s['surface_id']}` | `{s['plane']}` | {s['generation']} | {s['lamport_tick']} | `{s['status']}` |"
        )

    lines.extend(["", "## 2. Exact-Q Fredholm H^1 Obstruction Edges", ""])
    if not obstructions:
        lines.append("None — global section exists (`H^1 == 0`).")
    else:
        lines.extend(
            [
                "| Edge ID | Src (Gen) | Dst (Gen) | Delta | Fredholm Pairing `<y, c>` |",
                "| --- | --- | --- | ---: | ---: |",
            ]
        )
        for obs in obstructions:
            lines.append(
                f"| `{obs['edge_id']}` | `{obs['src_surface']}` ({obs['src_generation']}) | "
                f"`{obs['dst_surface']}` ({obs['dst_generation']}) | {obs['generation_delta']:+d} | `{obs['fredholm_pairing']}` |"
            )

    lines.extend(["", f"## 3. Gen-{target_gen} Coalesce Plan", ""])
    steps = plan.get("steps", [])
    if not steps:
        lines.append("No reconciliation actions required.")
    else:
        for st in steps:
            lines.append(f"{st['step']}. **`{st['action']}`** (`{st['target_surface']}`): {st['details']}")

    return "\n".join(lines) + "\n"


def run_live_coherence_audit(
    *,
    vle_root: str | Path | None = None,
    registry_sheet_id: str = DEFAULT_GCPU_REGISTRY_SHEET_ID,
    mailboxes_folder_id: str = DEFAULT_GCPU_MAILBOXES_FOLDER_ID,
    manifests_folder_id: str = DEFAULT_GCPU_MANIFESTS_FOLDER_ID,
    boot_head_file_id: str = DEFAULT_GCPU_BOOT_HEAD_FILE_ID,
) -> tuple[dict[str, Any], str]:
    """Convenience entrypoint: load live READ-ONLY workspace state, audit H^1, and render Markdown plan."""
    snapshot = load_live_workspace_snapshot(
        registry_sheet_id=registry_sheet_id,
        mailboxes_folder_id=mailboxes_folder_id,
        manifests_folder_id=manifests_folder_id,
        boot_head_file_id=boot_head_file_id,
        vle_root=vle_root,
    )
    receipt = audit_workspace_coherence(snapshot)
    ok, errs = verify_workspace_coherence_receipt(receipt)
    if not ok:
        raise CloudCoherenceError(f"Self-verification of live receipt failed: {errs}")
    return receipt, render_coalesce_plan_markdown(receipt)
