r"""Continuous Multi-Repo GTN System (`vl.gtn_continuous_pipeline`).

Unifies four zero-float pillars across the interconnected Kier73 repositories into
one deterministic, fail-closed continuous engineering loop:

    S_cont = D_ECPU (Internet/Repo DAG Data Gathering)
          -> V_SV   (Structural-Vision Zero-Float Byte Vision & Active Attention)
          -> G_VL   (3-Model Master-Sealed GTN Pack: EG2 768-D + Tier-2 LM + Polyploid Sheaf)
          -> W_IFS  (Audited In-Repo / In-Formation-Space Project Synthesis & Event-Chain Ledger)

Zero external ML libraries. Zero floating-point arithmetic anywhere in the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

from vl.canonical import domain_digest, validate_canonical_metadata_v1
from vl.gtn_repo_pack import GTNRepoPackRuntime

ZERO_HASH = "0" * 64
Q16_ONE = 65536
_DELIM_BYTES = frozenset(b"{}[]():;=<>")


class ContinuousPipelineError(ValueError):
    """Fail-closed error in E-CPU DAG gathering, byte vision, or continuous cycle."""


# ---------------------------------------------------------------------------
# Pure-Integer Fixed-Point Math (Zero Floats)
# ---------------------------------------------------------------------------
def _log2_q16_ratio(num: int, den: int) -> int:
    """Compute floor(log2(num / den) * 65536) for integers 0 < num <= den using pure integer arithmetic.

    Returns a non-positive Q16.16 integer (0 when num == den).
    """
    if num <= 0 or den <= 0 or num > den:
        raise ContinuousPipelineError(f"invalid ratio for log2_q16: {num}/{den}")
    if num == den:
        return 0
    # Compute +log2(den / num) >= 0, then negate.
    int_part = 0
    a = den
    b = num
    while a >= (b << 1):
        b <<= 1
        int_part += 1
    # Now 1 <= a / b < 2. Extract 16 fractional bits by repeated squaring.
    frac = 0
    for _ in range(16):
        a = a * a
        b = b * b
        frac <<= 1
        if a >= (b << 1):
            b <<= 1
            frac |= 1
        # Keep integers bounded (~64-bit precision) while preserving ratio
        if b.bit_length() > 64:
            shift = b.bit_length() - 64
            a >>= shift
            b >>= shift
            if b == 0:
                b = 1
    return -((int_part << 16) | frac)


def git_blob_sha1(data: bytes) -> str:
    """Compute exact Git blob SHA-1 content identity: SHA1('blob <len>\\0' + data)."""
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def validate_strong_etag(etag: str) -> bool:
    """Fail-closed RFC 9110 strong-ETag predicate (matches E-CPU PATH-GROUND-003).

    Enforces `opaque-tag = DQUOTE *etagc DQUOTE` where `etagc = %x21 / %x23-7E`
    (rejects weak `W/` prefixes, single-quote `"`, internal quotes, spaces, and CR/LF).
    """
    if not etag or etag.startswith("W/") or len(etag) < 2:
        return False
    if not (etag.startswith('"') and etag.endswith('"')):
        return False
    for ch in etag[1:-1]:
        code = ord(ch)
        if not (code == 0x21 or (0x23 <= code <= 0x7E)):
            return False
    return True


# ---------------------------------------------------------------------------
# Append-Only SHA-256 Event Chain (In-Formation-Space ifs_verify compatible)
# ---------------------------------------------------------------------------
def _canon_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


class AppendOnlyEventChain:
    """Append-only SHA-256 hash chain matching In-Formation-Space `ifs_verify` event-chain format."""

    def __init__(self, initial_events: Sequence[dict[str, Any]] = ()) -> None:
        self.events: list[dict[str, Any]] = []
        self.head: str = ZERO_HASH
        for ev in initial_events:
            self._verify_and_load(ev)

    def _verify_and_load(self, ev: dict[str, Any]) -> None:
        expected_seq = len(self.events) + 1
        body = {
            "seq": ev.get("seq"),
            "kind": ev.get("kind"),
            "payload": ev.get("payload"),
            "prev": ev.get("prev"),
        }
        validate_canonical_metadata_v1(body["payload"])
        if body["seq"] != expected_seq or body["prev"] != self.head:
            raise ContinuousPipelineError(f"event chain discontinuity at seq={expected_seq}")
        expected_digest = hashlib.sha256(_canon_json(body).encode("utf-8")).hexdigest()
        if ev.get("digest") != expected_digest:
            raise ContinuousPipelineError(f"event chain digest mismatch at seq={expected_seq}")
        self.events.append({**body, "digest": expected_digest})
        self.head = expected_digest

    def append(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        validate_canonical_metadata_v1(payload)
        body = {
            "seq": len(self.events) + 1,
            "kind": str(kind),
            "payload": payload,
            "prev": self.head,
        }
        digest = hashlib.sha256(_canon_json(body).encode("utf-8")).hexdigest()
        ev = {**body, "digest": digest}
        self.events.append(ev)
        self.head = digest
        return ev

    def verify(self) -> dict[str, Any]:
        prev = ZERO_HASH
        for idx, ev in enumerate(self.events, 1):
            body = {
                "seq": ev.get("seq"),
                "kind": ev.get("kind"),
                "payload": ev.get("payload"),
                "prev": ev.get("prev"),
            }
            validate_canonical_metadata_v1(body["payload"])
            if body["seq"] != idx or body["prev"] != prev:
                raise ContinuousPipelineError(f"event chain broken at seq={idx}")
            dig = hashlib.sha256(_canon_json(body).encode("utf-8")).hexdigest()
            if ev.get("digest") != dig:
                raise ContinuousPipelineError(f"event chain digest tampered at seq={idx}")
            prev = dig
        return {"ok": True, "event_count": len(self.events), "event_head": prev}


# ---------------------------------------------------------------------------
# Stage B: Structural-Vision Zero-Float Byte Vision & Active Attention
# ---------------------------------------------------------------------------
class ByteVisionObserver:
    """Zero-float windowed byte observer with relational neighbor prediction and active attention.

    Mirrors Structural-Vision's `BytesAdapter` + relational residual attention using
    exact Q16.16 integer arithmetic (zero floats).
    """

    def __init__(self, window_size: int = 512, max_bytes: int = 65536) -> None:
        if window_size < 1:
            raise ContinuousPipelineError("window_size must be >= 1")
        if max_bytes < 1:
            raise ContinuousPipelineError("max_bytes must be >= 1")
        self.window_size = int(window_size)
        self.max_bytes = int(max_bytes)

    def _window_features(self, chunk: bytes) -> dict[str, int]:
        n = len(chunk)
        if n == 0:
            return {
                "byte_count": 0,
                "entropy_milli_bits": 0,
                "unique_ratio_q16": 0,
                "printable_ratio_q16": 0,
                "zero_ratio_q16": 0,
                "mean_q16": 0,
                "adjacent_delta_q16": 0,
                "structural_delim_q16": 0,
            }
        counts = [0] * 256
        printable = 0
        delims = 0
        total_val = 0
        for b in chunk:
            counts[b] += 1
            total_val += b
            if (32 <= b <= 126) or b in (9, 10, 13):
                printable += 1
            if b in _DELIM_BYTES:
                delims += 1

        unique = sum(1 for c in counts if c > 0)
        # Entropy in milli-bits: -(1000 / n) * sum(c * log2(c / n))
        # Using log2_q16_ratio(c, n) <= 0:
        ent_acc_q16 = 0
        for c in counts:
            if c > 0:
                ent_acc_q16 += c * (-_log2_q16_ratio(c, n))
        entropy_milli_bits = (ent_acc_q16 * 1000) // (n * Q16_ONE)

        adj_delta = 0
        if n > 1:
            for a, b in zip(chunk, chunk[1:]):
                adj_delta += b - a if b >= a else a - b
            adj_delta_q16 = (adj_delta * Q16_ONE) // (255 * (n - 1))
        else:
            adj_delta_q16 = 0

        return {
            "byte_count": n,
            "entropy_milli_bits": int(entropy_milli_bits),
            "unique_ratio_q16": (unique * Q16_ONE) // 256,
            "printable_ratio_q16": (printable * Q16_ONE) // n,
            "zero_ratio_q16": (counts[0] * Q16_ONE) // n,
            "mean_q16": (total_val * Q16_ONE) // (255 * n),
            "adjacent_delta_q16": int(adj_delta_q16),
            "structural_delim_q16": (delims * Q16_ONE) // n,
        }

    def observe(self, payload: bytes, source: str = "memory") -> dict[str, Any]:
        original_size = len(payload)
        data = payload[: self.max_bytes]
        chunks = [
            data[start : start + self.window_size]
            for start in range(0, len(data), self.window_size)
        ] or [b""]

        feature_keys = (
            "entropy_milli_bits",
            "unique_ratio_q16",
            "printable_ratio_q16",
            "zero_ratio_q16",
            "mean_q16",
            "adjacent_delta_q16",
            "structural_delim_q16",
        )
        raw_windows: list[dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            start = idx * self.window_size
            feats = self._window_features(chunk)
            raw_windows.append(
                {
                    "id": f"window:{idx}",
                    "index": idx,
                    "offset": start,
                    "end": start + len(chunk),
                    "sha256_prefix": hashlib.sha256(chunk).hexdigest()[:16],
                    "features": feats,
                }
            )

        # Global mean feature vector (integer) for fallback when a window has no neighbors
        num_w = len(raw_windows)
        global_mean = {
            k: sum(w["features"][k] for w in raw_windows) // num_w for k in feature_keys
        }

        # Relational prediction from graph neighbors (window i-1, window i+1) + L1 residual
        attention_targets: list[dict[str, Any]] = []
        for idx, w in enumerate(raw_windows):
            neighbors = []
            if idx > 0:
                neighbors.append(raw_windows[idx - 1]["features"])
            if idx + 1 < num_w:
                neighbors.append(raw_windows[idx + 1]["features"])
            if neighbors:
                pred = {
                    k: sum(nb[k] for nb in neighbors) // len(neighbors)
                    for k in feature_keys
                }
            else:
                pred = global_mean
            residual_l1 = sum(abs(w["features"][k] - pred[k]) for k in feature_keys)
            w["residual_l1"] = int(residual_l1)
            attention_targets.append(
                {
                    "window_id": w["id"],
                    "index": idx,
                    "offset": w["offset"],
                    "end": w["end"],
                    "residual_l1": int(residual_l1),
                    "entropy_milli_bits": int(w["features"]["entropy_milli_bits"]),
                    "printable_ratio_q16": int(w["features"]["printable_ratio_q16"]),
                }
            )

        attention_targets.sort(
            key=lambda item: (-item["residual_l1"], -item["entropy_milli_bits"], item["index"])
        )

        return {
            "source": source,
            "sha256": hashlib.sha256(data).hexdigest(),
            "git_blob_sha1": git_blob_sha1(data),
            "original_byte_count": original_size,
            "observed_byte_count": len(data),
            "truncated": original_size > len(data),
            "window_size": self.window_size,
            "window_count": num_w,
            "global_mean_features": global_mean,
            "windows": raw_windows,
            "attention_ranking": attention_targets,
        }


# ---------------------------------------------------------------------------
# Stage A: E-CPU Internet-DAG Data Gathering Engine
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DAGNodeSpec:
    node_id: str
    op: str
    deps: tuple[str, ...]
    params: dict[str, Any]


class ECPUDataGatheringDAG:
    """Deterministic, fail-closed topological DAG executor inspired by E-CPU INTERNET-006/007.

    Supported operations:
      - `repo_file_observe`: read allowlisted local file, emit exact Git blob SHA-1 + SHA-256.
      - `http_etag_observe`: verify strong ETag + inclusive byte range + optional live HTTPS fetch.
      - `byte_vision_scan`: run zero-float ByteVisionObserver on bytes from dependency nodes.
    """

    VALID_OPS = frozenset({"repo_file_observe", "http_etag_observe", "byte_vision_scan"})

    def __init__(self, allowlisted_roots: Sequence[Path]) -> None:
        self.allowlisted_roots = [Path(r).resolve() for r in allowlisted_roots]
        self.nodes: dict[str, DAGNodeSpec] = {}

    def add_node(self, node_id: str, op: str, deps: Sequence[str] = (), params: Mapping[str, Any] | None = None) -> None:
        if not node_id or node_id in self.nodes:
            raise ContinuousPipelineError(f"duplicate or empty DAG node_id: {node_id!r}")
        if op not in self.VALID_OPS:
            raise ContinuousPipelineError(f"unsupported DAG op {op!r}; allowed={sorted(self.VALID_OPS)}")
        self.nodes[node_id] = DAGNodeSpec(
            node_id=node_id,
            op=op,
            deps=tuple(deps),
            params=dict(params or {}),
        )

    def topological_order(self) -> list[str]:
        in_degree: dict[str, int] = {nid: 0 for nid in self.nodes}
        adj: dict[str, list[str]] = {nid: [] for nid in self.nodes}
        for nid, spec in self.nodes.items():
            for dep in spec.deps:
                if dep not in self.nodes:
                    raise ContinuousPipelineError(f"DAG node {nid!r} depends on unknown node {dep!r}")
                adj[dep].append(nid)
                in_degree[nid] += 1

        ready = sorted(nid for nid, deg in in_degree.items() if deg == 0)
        order: list[str] = []
        while ready:
            cur = ready.pop(0)
            order.append(cur)
            for nxt in adj[cur]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    ready.append(nxt)
                    ready.sort()
        if len(order) != len(self.nodes):
            raise ContinuousPipelineError("DAG cycle detected: topological execution refused")
        return order

    def _resolve_allowlisted_file(self, raw_path: str) -> Path:
        p = Path(raw_path).resolve()
        if not any(p.is_relative_to(root) for root in self.allowlisted_roots):
            raise ContinuousPipelineError(f"path outside allowlisted roots: {raw_path!r}")
        if not p.is_file():
            raise ContinuousPipelineError(f"file not found: {raw_path!r}")
        return p

    def execute(self, *, event_chain: AppendOnlyEventChain | None = None) -> dict[str, Any]:
        order = self.topological_order()
        chain = event_chain if event_chain is not None else AppendOnlyEventChain()
        raw_blobs: dict[str, bytes] = {}
        node_results: dict[str, dict[str, Any]] = {}

        for nid in order:
            spec = self.nodes[nid]
            if spec.op == "repo_file_observe":
                max_bytes = int(spec.params.get("max_bytes", 32768))
                if max_bytes < 1:
                    raise ContinuousPipelineError(f"max_bytes must be >= 1, got {max_bytes}")
                fpath = self._resolve_allowlisted_file(str(spec.params["path"]))
                with fpath.open("rb") as fh:
                    data = fh.read(max_bytes)
                raw_blobs[nid] = data
                res = {
                    "node_id": nid,
                    "op": spec.op,
                    "path": str(fpath.name),
                    "byte_length": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "git_blob_sha1": git_blob_sha1(data),
                }
            elif spec.op == "http_etag_observe":
                url = str(spec.params.get("url", ""))
                etag = str(spec.params.get("etag", ""))
                live_fetch = bool(spec.params.get("live_fetch", False))
                allow_local_http = bool(spec.params.get("allow_local_http", False))
                expected_sha256 = str(spec.params.get("expected_sha256", ""))
                max_bytes = int(spec.params.get("max_bytes", 32768))
                if max_bytes < 1:
                    raise ContinuousPipelineError(f"max_bytes must be >= 1, got {max_bytes}")
                if live_fetch:
                    is_local = allow_local_http and (
                        url.startswith("http://127.0.0.1:") or url.startswith("http://localhost:")
                    )
                    if not (url.startswith("https://") or is_local):
                        raise ContinuousPipelineError("live http_etag_observe requires https:// URL")
                    req = urllib.request.Request(url, headers={"User-Agent": "VL-ECPU-DAG/1.0"})
                    if etag:
                        if not validate_strong_etag(etag):
                            raise ContinuousPipelineError(f"weak or invalid ETag refused: {etag!r}")
                        req.add_header("If-None-Match", etag)
                    if "range_start" in spec.params and "range_end" in spec.params:
                        r_start = int(spec.params["range_start"])
                        r_end = int(spec.params["range_end"])
                        if not (0 <= r_start <= r_end):
                            raise ContinuousPipelineError(f"invalid live byte range [{r_start}, {r_end}]")
                        req.add_header("Range", f"bytes={r_start}-{r_end}")
                    try:
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            body = resp.read(max_bytes)
                            resp_etag = str(resp.headers.get("ETag", ""))
                            http_status = int(resp.status)
                    except urllib.error.HTTPError as exc:
                        if exc.code == 304:
                            body = b""
                            resp_etag = str(exc.headers.get("ETag", "")) if exc.headers else ""
                            if not resp_etag:
                                resp_etag = etag
                            http_status = 304
                        else:
                            raise ContinuousPipelineError(f"HTTP observe failed: {exc.code}") from exc
                    except (urllib.error.URLError, TimeoutError, OSError) as exc:
                        raise ContinuousPipelineError(f"HTTP observe transport error: {exc}") from exc
                    if not validate_strong_etag(resp_etag):
                        raise ContinuousPipelineError(f"weak or invalid ETag refused: {resp_etag!r}")
                    raw_blobs[nid] = body
                    sha = hashlib.sha256(body).hexdigest()
                    if expected_sha256 and http_status != 304 and sha != expected_sha256:
                        raise ContinuousPipelineError("live HTTP payload sha256 mismatch")
                    res = {
                        "node_id": nid,
                        "op": spec.op,
                        "http_status": http_status,
                        "strong_etag": True,
                        "byte_length": len(body),
                        "sha256": sha,
                        "git_blob_sha1": git_blob_sha1(body),
                    }
                else:
                    # Deterministic offline strong-ETag & inclusive byte-range contract check
                    start = int(spec.params.get("range_start", 0))
                    end = int(spec.params.get("range_end", 0))
                    total = int(spec.params.get("total_bytes", 1))
                    if not validate_strong_etag(etag):
                        raise ContinuousPipelineError(f"weak or invalid ETag refused: {etag!r}")
                    if not (0 <= start <= end < total):
                        raise ContinuousPipelineError(f"invalid inclusive byte range [{start}, {end}] of {total}")
                    fixture_bytes = str(spec.params.get("fixture_text", "")).encode("utf-8")[:max_bytes]
                    sha = hashlib.sha256(fixture_bytes).hexdigest()
                    if expected_sha256 and sha != expected_sha256:
                        raise ContinuousPipelineError("offline HTTP payload sha256 mismatch")
                    raw_blobs[nid] = fixture_bytes
                    res = {
                        "node_id": nid,
                        "op": spec.op,
                        "http_status": 206,
                        "strong_etag": True,
                        "span_bytes": end - start + 1,
                        "byte_length": len(fixture_bytes),
                        "sha256": sha,
                        "git_blob_sha1": git_blob_sha1(fixture_bytes),
                    }
            else:  # byte_vision_scan
                win_size = int(spec.params.get("window_size", 512))
                obs = ByteVisionObserver(window_size=win_size)
                combined = b"".join(raw_blobs.get(dep, b"") for dep in spec.deps)
                vision = obs.observe(combined, source=f"dag:{nid}")
                top_attn = vision["attention_ranking"][:3]
                res = {
                    "node_id": nid,
                    "op": spec.op,
                    "observed_byte_count": vision["observed_byte_count"],
                    "window_count": vision["window_count"],
                    "sha256": vision["sha256"],
                    "git_blob_sha1": vision["git_blob_sha1"],
                    "global_mean_features": vision["global_mean_features"],
                    "top_attention": top_attn,
                }
                raw_blobs[nid] = combined

            node_results[nid] = res
            chain.append(
                "DAG_NODE_COMMITTED",
                {
                    "node_id": nid,
                    "op": spec.op,
                    "deps": list(spec.deps),
                    "sha256": res["sha256"],
                },
            )

        return {
            "execution_order": order,
            "node_results": node_results,
            "raw_blobs": raw_blobs,
            "event_count": len(chain.events),
            "event_head": chain.head,
        }


# ---------------------------------------------------------------------------
# Stage C + D: Continuous Multi-Modal GTN Cycle + Computer Interaction Plan
# ---------------------------------------------------------------------------
def run_continuous_gtn_cycle(
    *,
    rt: GTNRepoPackRuntime,
    prompt: str,
    observe_files: Sequence[Path],
    allowlisted_roots: Sequence[Path],
    cartridges: Sequence[str] = (),
    window_size: int = 512,
    etag_fixture: str = '"ecpu-dag-v1"',
) -> dict[str, Any]:
    """Execute one full closed-loop continuous cycle:
    E-CPU DAG Gathering -> Byte Vision Active Attention -> 3-Model GTN Routing/Scoring
    -> Joint Attention Computer-Interaction Action Plan -> Append-Only Event Chain.
    """
    chain = AppendOnlyEventChain()
    chain.append(
        "CONTINUOUS_CYCLE_OPENED",
        {
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "file_count": len(observe_files),
            "window_size": int(window_size),
        },
    )

    dag = ECPUDataGatheringDAG(allowlisted_roots=allowlisted_roots)
    file_node_ids: list[str] = []
    for idx, fpath in enumerate(observe_files):
        nid = f"obs_file_{idx}"
        dag.add_node(nid, "repo_file_observe", params={"path": str(fpath), "max_bytes": 16384})
        file_node_ids.append(nid)

    # Add an E-CPU conditional strong-ETag protocol witness node
    dag.add_node(
        "obs_http_etag",
        "http_etag_observe",
        deps=(),
        params={
            "etag": etag_fixture,
            "range_start": 0,
            "range_end": 4095,
            "total_bytes": 65536,
            "fixture_text": prompt,
        },
    )
    all_source_deps = tuple(file_node_ids + ["obs_http_etag"])
    dag.add_node(
        "vision_scan",
        "byte_vision_scan",
        deps=all_source_deps,
        params={"window_size": int(window_size)},
    )

    dag_out = dag.execute(event_chain=chain)
    combined_bytes = dag_out["raw_blobs"]["vision_scan"]
    vision_res = dag_out["node_results"]["vision_scan"]

    # Score top-attention byte windows with Native Tier-2 Q16.16 LM -> Joint Surprise Score
    joint_attention: list[dict[str, Any]] = []
    for target in vision_res["top_attention"]:
        w_slice = combined_bytes[target["offset"] : target["end"]]
        lm_win = rt.score_bytes_tier2(w_slice) if len(w_slice) >= 2 else {"milli_bpb": 0, "top1_acc_ppm": 0, "bytes_scored": 0}
        joint_score = int(target["residual_l1"]) + 64 * int(lm_win["milli_bpb"])
        joint_attention.append(
            {
                "window_id": target["window_id"],
                "offset": int(target["offset"]),
                "end": int(target["end"]),
                "sv_residual_l1": int(target["residual_l1"]),
                "tier2_milli_bpb": int(lm_win["milli_bpb"]),
                "joint_attention_score": joint_score,
            }
        )
    joint_attention.sort(key=lambda item: (-item["joint_attention_score"], item["offset"]))

    # Route prompt + gathered evidence through 768-D EG2 Spine + Polyploid Sheaf
    clean_carts = [c.strip() for c in cartridges if c.strip() and c.strip().lower() != "none"]
    base_route = rt.route_domain(prompt)
    mount_carts = clean_carts if clean_carts else [base_route["best_domain"]]
    sheaf = rt.compose_cartridges_with_sheaf_check(mount_carts)
    if not sheaf["ok"]:
        chain.append("SHEAF_H1_REFUSAL", {"cartridges": mount_carts})
        return {
            "ok": False,
            "status": "REFUSED_H1_CONFLICT",
            "sheaf_check": sheaf,
            "dag_execution_order": dag_out["execution_order"],
            "event_chain": {
                "event_count": len(chain.events),
                "event_head": chain.head,
                "events": chain.events,
            },
        }

    mounted_route = rt.route_domain(prompt, active_cartridges=mount_carts)
    corpus_lm = rt.score_bytes_tier2(combined_bytes[:8192]) if len(combined_bytes) >= 2 else {"milli_bpb": 0, "top1_acc_ppm": 0, "bytes_scored": 0}

    # Computer-Interaction Action Plan ranked by joint attention priority
    top_win = joint_attention[0] if joint_attention else {"window_id": "window:0", "joint_attention_score": 0}
    interaction_plan = [
        {
            "rank": 1,
            "action": "inspect_high_surprise_window",
            "target": top_win["window_id"],
            "priority_score": int(top_win["joint_attention_score"]),
            "admitted": True,
        },
        {
            "rank": 2,
            "action": "mount_polyploid_cartridges",
            "target": ",".join(mount_carts),
            "priority_score": int(mounted_route["best_score_q16"]),
            "admitted": bool(sheaf["ok"] and mounted_route["revocation_exact_zero"]),
        },
        {
            "rank": 3,
            "action": "forge_audited_improvement",
            "target": f"ifs:gtn_forge:{mounted_route['best_domain']}",
            "priority_score": int(corpus_lm["milli_bpb"]),
            "admitted": True,
        },
    ]

    chain.append(
        "GTN_CYCLE_ROUTED",
        {
            "best_domain": mounted_route["best_domain"],
            "mounted_cartridges": mount_carts,
            "revocation_exact_zero": bool(mounted_route["revocation_exact_zero"]),
            "corpus_milli_bpb": int(corpus_lm["milli_bpb"]),
        },
    )
    chain_ver = chain.verify()

    summary_payload = {
        "schema": "vl.gtn-continuous-cycle.v1",
        "dag_execution_order": dag_out["execution_order"],
        "dag_nodes": {
            nid: {
                "op": res["op"],
                "sha256": res["sha256"],
                "git_blob_sha1": res["git_blob_sha1"],
            }
            for nid, res in dag_out["node_results"].items()
        },
        "byte_vision": {
            "observed_byte_count": int(vision_res["observed_byte_count"]),
            "window_count": int(vision_res["window_count"]),
            "global_mean_features": vision_res["global_mean_features"],
        },
        "joint_attention": joint_attention,
        "sheaf_check": sheaf,
        "routing": mounted_route,
        "tier2_corpus_score": corpus_lm,
        "interaction_plan": interaction_plan,
        "event_chain_head": chain_ver["event_head"],
        "event_count": chain_ver["event_count"],
    }
    validate_canonical_metadata_v1(summary_payload)
    cycle_digest = domain_digest("vl.gtn-continuous-cycle.v1", summary_payload)

    return {
        "ok": True,
        "status": "COMMITTED",
        "cycle_digest": cycle_digest,
        "summary": summary_payload,
        "event_chain": {
            "event_count": chain_ver["event_count"],
            "event_head": chain_ver["event_head"],
            "events": chain.events,
        },
    }
