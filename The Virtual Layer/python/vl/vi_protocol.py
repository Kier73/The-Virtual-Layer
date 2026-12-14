r"""Live Persistent Cognitive Substrate & Agent-to-Agent Ground Protocol (`vl.vi_protocol`).

Replaces amnesia-prone raw chat logs between Virtual Intelligences (local open models,
symbolic `VLRouter` engines, and external MCP agents) with:
1. Ed25519-signed, content-addressed `VIGroundClaim` DAG entries stored in `DiskPageSpace`.
2. Strict epistemic lane separation (`CERTIFIED_GROUND` vs `HYPOTHESIS`/`OBSERVED`).
3. Exact $\mathbb{Q}$ `CellularSheaf` $H^1$ cohomology consensus with $O(N_1)$ Fredholm dual
   1-cocycle Byzantine fault isolation, persistent peer quarantine, $2q > N$ Ed25519 quorum
   certification, and atomic M4 `PersistentCasRegister` epoch advancement (`vl.vi-consensus.v1`).
4. Cross-model basis-invariant `CenteredGramRelationalSketch` (double-centered Linear CKA +
   deterministic Fisher-Yates permutation-null control) for heterogeneous VIs ($d_i \neq d_j$).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
import threading
from typing import Any

from vl.authority import (
    AuthorityRefusedError,
    Ed25519QuorumCluster,
    ReceiverHypervisor,
    _iter_jsonl_raw_lines,
)
from vl.canonical import (
    Ed25519Keypair,
    canonical_bytes,
    domain_digest,
    ed25519_verify,
    parse_strict_json,
)
from vl.ground import NavigationCostVector
from vl.sheaf import CellularSheaf
from vl.store import (
    DiskPageSpace,
    PersistentCasRegister,
    PersistentStructuralMemory,
    _atomic_write_bytes,
    advisory_file_lock,
)
from vl.triad import EpistemicStatus


_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class VIAgentIdentity:
    """Sovereign VI agent identity anchored by an RFC 8032 Ed25519 public key."""

    agent_id: str
    agent_kind: str  # "local_model" | "symbolic_router" | "mcp_external" | "validator"
    public_key_hex: str
    capabilities: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if type(self.agent_id) is not str or not self.agent_id.strip():
            raise ValueError("agent_id must be a non-empty string.")
        if self.agent_id == "__consensus_ref__":
            raise ValueError("agent_id '__consensus_ref__' is reserved.")
        if type(self.public_key_hex) is not str or _HEX64_RE.fullmatch(self.public_key_hex) is None:
            raise ValueError("public_key_hex must be a 64-char lowercase hex Ed25519 public key.")
        object.__setattr__(self, "capabilities", tuple(str(c) for c in self.capabilities))
        object.__setattr__(self, "metadata", dict(self.metadata) if self.metadata is not None else {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "agent_kind": self.agent_kind,
            "capabilities": list(self.capabilities),
            "metadata": dict(self.metadata),
            "public_key_hex": self.public_key_hex,
        }


def build_signed_vi_claim(
    *,
    agent_id: str,
    keypair: Ed25519Keypair,
    topic: str,
    value: Any,
    epistemic_status: EpistemicStatus = EpistemicStatus.OBSERVED,
    ground_fingerprint: str = "",
    receipt_digest: str = "",
    page_refs: Sequence[str] = (),
    parent_claim_digests: Sequence[str] = (),
    claim_id: str = "",
) -> dict[str, Any]:
    """Construct and RFC-8032-Ed25519-sign a canonical `vl.vi-claim.v1` packet."""
    if not agent_id or not topic:
        raise ValueError("agent_id and topic must be non-empty.")
    body_without_id = {
        "agent_id": agent_id,
        "epistemic_status": epistemic_status.value,
        "ground_fingerprint": str(ground_fingerprint),
        "page_refs": [str(p) for p in page_refs],
        "parent_claim_digests": [str(p) for p in parent_claim_digests],
        "receipt_digest": str(receipt_digest),
        "schema": "vl.vi-claim.v1",
        "topic": topic,
        "value": value,
    }
    cid = claim_id or ("claim-" + domain_digest("vl.vi-claim-id.v1", body_without_id)[:16])
    body = {**body_without_id, "claim_id": cid}
    claim_dg = domain_digest("vl.vi-claim.v1", body)
    sig_msg = canonical_bytes(
        {"agent_id": agent_id, "claim_digest": claim_dg, "domain": "vl.vi-claim-sig.v1"}
    )
    sig_hex = keypair.sign(sig_msg)
    return {
        **body,
        "claim_digest": claim_dg,
        "public_key_hex": keypair.public_key_hex,
        "signature_hex": sig_hex,
        "signature_scheme": "ed25519-rfc8032",
    }


def verify_signed_vi_claim(claim: Mapping[str, Any], *, expected_public_key: str | None = None) -> str:
    """Independently verify a `vl.vi-claim.v1` packet's digest and RFC 8032 Ed25519 signature."""
    if claim.get("schema") != "vl.vi-claim.v1":
        raise AuthorityRefusedError("Invalid VI claim schema.")
    body = {
        "agent_id": str(claim["agent_id"]),
        "claim_id": str(claim["claim_id"]),
        "epistemic_status": str(claim["epistemic_status"]),
        "ground_fingerprint": str(claim.get("ground_fingerprint", "")),
        "page_refs": [str(p) for p in claim.get("page_refs", [])],
        "parent_claim_digests": [str(p) for p in claim.get("parent_claim_digests", [])],
        "receipt_digest": str(claim.get("receipt_digest", "")),
        "schema": "vl.vi-claim.v1",
        "topic": str(claim["topic"]),
        "value": claim["value"],
    }
    expected_dg = domain_digest("vl.vi-claim.v1", body)
    if claim.get("claim_digest") != expected_dg:
        raise AuthorityRefusedError("VI claim_digest mismatch (tampered claim body).")
    pub_hex = str(claim.get("public_key_hex", ""))
    if expected_public_key is not None and pub_hex != expected_public_key:
        raise AuthorityRefusedError("VI claim public_key_hex does not match registered agent identity.")
    sig_msg = canonical_bytes(
        {"agent_id": body["agent_id"], "claim_digest": expected_dg, "domain": "vl.vi-claim-sig.v1"}
    )
    if not ed25519_verify(pub_hex, sig_msg, str(claim.get("signature_hex", ""))):
        raise AuthorityRefusedError(f"Invalid Ed25519 signature on VI claim from {body['agent_id']!r}!")
    return expected_dg


# ============================================================================
# Cross-Model Basis-Invariant Relational Sketches (`CenteredGramRelationalSketch`)
# ============================================================================

def _double_center(gram: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(gram)
    r_mean = [math.fsum(row) / n for row in gram]
    c_mean = [math.fsum(gram[r][c] for r in range(n)) / n for c in range(n)]
    g_mean = math.fsum(r_mean) / n
    return [[gram[r][c] - r_mean[r] - c_mean[c] + g_mean for c in range(n)] for r in range(n)]


def _frob_inner(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    return math.fsum(a[r][c] * b[r][c] for r in range(len(a)) for c in range(len(a)))


@dataclass(frozen=True)
class CenteredGramRelationalSketch:
    r"""Compact $T \times T$ double-centered token-Gram relational sketch independent of model hidden dimension $d$."""

    model_id: str
    seq_len: int
    source_hidden_dim: int
    centered_gram: tuple[tuple[float, ...], ...]
    frobenius_norm: float
    sketch_digest: str = ""

    def __post_init__(self) -> None:
        dg = domain_digest(
            "vl.relational-gram-sketch.v1",
            {
                "centered_gram": [[round(float(x), 8) for x in row] for row in self.centered_gram],
                "model_id": self.model_id,
                "seq_len": self.seq_len,
                "source_hidden_dim": self.source_hidden_dim,
            },
        )
        object.__setattr__(self, "sketch_digest", dg)

    @classmethod
    def from_hidden_states(cls, model_id: str, hidden_2d: Sequence[Sequence[float]]) -> CenteredGramRelationalSketch:
        t_len = len(hidden_2d)
        if t_len < 2:
            raise ValueError("CenteredGramRelationalSketch requires T >= 2 tokens/statements.")
        d_dim = len(hidden_2d[0])
        if d_dim <= 0 or any(len(r) != d_dim for r in hidden_2d):
            raise ValueError("Malformed hidden_2d dimensions.")
        normed: list[list[float]] = []
        for row in hidden_2d:
            vals = [float(v) for v in row]
            if any(not math.isfinite(v) for v in vals):
                raise ValueError("Non-finite activation in hidden_2d.")
            nrm = math.sqrt(math.fsum(v * v for v in vals))
            denom = nrm if nrm > 1e-12 else 1.0
            normed.append([v / denom for v in vals])
        gram = [
            [math.fsum(normed[r][k] * normed[c][k] for k in range(d_dim)) for c in range(t_len)]
            for r in range(t_len)
        ]
        centered = _double_center(gram)
        f_norm = math.sqrt(max(0.0, _frob_inner(centered, centered)))
        return cls(
            model_id=model_id,
            seq_len=t_len,
            source_hidden_dim=d_dim,
            centered_gram=tuple(tuple(row) for row in centered),
            frobenius_norm=f_norm,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "centered_gram": [[round(float(x), 8) for x in row] for row in self.centered_gram],
            "frobenius_norm": round(self.frobenius_norm, 8),
            "model_id": self.model_id,
            "seq_len": self.seq_len,
            "sketch_digest": self.sketch_digest,
            "source_hidden_dim": self.source_hidden_dim,
        }


def compare_relational_sketches(
    sketch_a: CenteredGramRelationalSketch,
    sketch_b: CenteredGramRelationalSketch,
    *,
    num_permutations: int = 32,
) -> dict[str, Any]:
    r"""Compute double-centered Linear CKA + deterministic permutation-null control between two heterogeneous VIs."""
    if sketch_a.seq_len != sketch_b.seq_len:
        raise ValueError("Relational sketches must share sequence/statement length T.")
    t_len = sketch_a.seq_len
    denom = sketch_a.frobenius_norm * sketch_b.frobenius_norm
    cka = 0.0 if denom <= 1e-18 else _frob_inner(sketch_a.centered_gram, sketch_b.centered_gram) / denom

    # Deterministic Fisher-Yates permutation null
    null_vals: list[float] = []
    if t_len >= 4 and num_permutations > 0:
        gb = sketch_b.centered_gram
        for trial in range(num_permutations):
            perm = list(range(t_len))
            for i in range(t_len - 1, 0, -1):
                h = hashlib.sha256(f"vl.cka-perm.v1:{trial}:{i}".encode()).digest()
                j = int.from_bytes(h[:4], "big") % (i + 1)
                perm[i], perm[j] = perm[j], perm[i]
            if perm == list(range(t_len)):
                perm[0], perm[1] = perm[1], perm[0]
            permuted_b = [[gb[perm[r]][perm[c]] for c in range(t_len)] for r in range(t_len)]
            p_cka = 0.0 if denom <= 1e-18 else _frob_inner(sketch_a.centered_gram, permuted_b) / denom
            null_vals.append(p_cka)

    null_mean = (math.fsum(null_vals) / len(null_vals)) if null_vals else 0.0
    null_max = max(null_vals) if null_vals else 0.0
    return {
        "exceeds_permutation_null": bool(cka > null_max + 1e-9) if null_vals else False,
        "linear_cka": round(cka, 6),
        "model_a": sketch_a.model_id,
        "model_b": sketch_b.model_id,
        "permutation_null_max": round(null_max, 6),
        "permutation_null_mean": round(null_mean, 6),
        "seq_len": t_len,
        "sketch_a_digest": sketch_a.sketch_digest,
        "sketch_b_digest": sketch_b.sketch_digest,
    }


# ============================================================================
# Persistent Multi-VI Cognitive Substrate
# ============================================================================

class CognitiveSubstrate:
    r"""Durable operating substrate for Virtual Intelligence agents.

    Persists:
    - Registered agent Ed25519 identities (`vi_agents.json`)
    - Signed Ground claims DAG (`vi_claims.jsonl` + immutable `DiskPageSpace` copies)
    - Quarantined Byzantine peers (`vi_quarantine.json`)
    - Sheaf-audited $2q > N$ Ed25519 consensus bundles (`vi_consensus.jsonl`)
    """

    def __init__(
        self,
        data_dir: Path | str,
        *,
        page_space: DiskPageSpace,
        structural_memory: PersistentStructuralMemory,
        cas_register: PersistentCasRegister,
        hypervisor: ReceiverHypervisor,
        validator_ids: Sequence[str] = ("val-1", "val-2", "val-3"),
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.page_space = page_space
        self.memory = structural_memory
        self.cas_register = cas_register
        self.hypervisor = hypervisor
        self._lock = threading.RLock()
        self._lock_path = self.data_dir / ".vi.lock"
        self._salt_path = self.data_dir / ".workspace_salt"

        self._agents_path = self.data_dir / "vi_agents.json"
        self._claims_path = self.data_dir / "vi_claims.jsonl"
        self._quarantine_path = self.data_dir / "vi_quarantine.json"
        self._consensus_path = self.data_dir / "vi_consensus.jsonl"

        self._agents: dict[str, VIAgentIdentity] = {}
        self._local_keypairs: dict[str, Ed25519Keypair] = {}
        self._claims_by_digest: dict[str, dict[str, Any]] = {}
        self._claims_by_topic: dict[str, list[dict[str, Any]]] = {}
        self._quarantined: set[str] = set()
        self._consensus_history: list[dict[str, Any]] = []
        self._agents_raw: bytes | None = None
        self._quarantine_raw: bytes | None = None
        self._claims_offset: int = 0
        self._consensus_offset: int = 0

        # Per-workspace secret 256-bit salt: deterministic across restarts of the SAME
        # workspace while cryptographically unique across distinct workspaces.
        self._workspace_salt: bytes = self._load_or_create_workspace_salt()
        seed_base = hashlib.sha256(
            b"vl.vi-quorum.v2:" + self._workspace_salt + b":" + self.data_dir.name.encode()
        ).digest()
        signers = {
            vid: Ed25519Keypair.from_seed(
                hashlib.sha256(seed_base + f":{idx}:{vid}".encode()).digest()
            )
            for idx, vid in enumerate(validator_ids)
        }
        self.quorum = Ed25519QuorumCluster("vl.vi.cognitive-quorum.v1", signers)
        self._reload_from_disk()

    def _load_or_create_workspace_salt(self) -> bytes:
        with self._lock, advisory_file_lock(self._lock_path):
            if self._salt_path.is_symlink():
                raise AuthorityRefusedError(
                    f"Refusing symlink workspace salt at {self._salt_path.name} in VI workspace {self.data_dir!r}."
                )
            if self._salt_path.exists() and not self._salt_path.is_file():
                raise AuthorityRefusedError(
                    f"Invalid non-regular workspace salt path {self._salt_path.name} in VI workspace {self.data_dir!r}."
                )
            if self._salt_path.is_file():
                salt = self._salt_path.read_bytes()
                if len(salt) != 32:
                    raise AuthorityRefusedError(
                        f"Corrupted workspace salt in {self._salt_path.name}: expected 32 bytes, got {len(salt)}."
                    )
                return salt
            if any(
                p.is_file()
                for p in (self._agents_path, self._claims_path, self._quarantine_path, self._consensus_path)
            ):
                raise AuthorityRefusedError(
                    f"Missing {self._salt_path.name} in non-empty VI workspace {self.data_dir!r}; "
                    "refusing to regenerate workspace secret salt."
                )
            salt = os.urandom(32)
            tmp = self._salt_path.with_name(
                f".{self._salt_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
            fd = os.open(os.fspath(tmp), flags, 0o600)
            try:
                try:
                    fh = os.fdopen(fd, "wb")
                except BaseException:
                    os.close(fd)
                    raise
                with fh:
                    fh.write(salt)
                    fh.flush()
                    os.fsync(fh.fileno())
                if os.name != "nt":
                    os.chmod(tmp, 0o600)
                os.replace(tmp, self._salt_path)
                if os.name != "nt":
                    os.chmod(self._salt_path, 0o600)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            return salt

    def _sync_from_disk_locked(self) -> None:
        if self._agents_path.is_file():
            raw_agents = self._agents_path.read_bytes()
            if raw_agents != self._agents_raw:
                doc = parse_strict_json(raw_agents)
                loaded_agents: dict[str, VIAgentIdentity] = {}
                for item in doc.get("agents", []):
                    ident = VIAgentIdentity(
                        agent_id=str(item["agent_id"]),
                        agent_kind=str(item["agent_kind"]),
                        public_key_hex=str(item["public_key_hex"]),
                        capabilities=tuple(item.get("capabilities", [])),
                        metadata=dict(item.get("metadata", {})),
                    )
                    loaded_agents[ident.agent_id] = ident
                self._agents = loaded_agents
                self._agents_raw = raw_agents

        if self._quarantine_path.is_file():
            raw_q = self._quarantine_path.read_bytes()
            if raw_q != self._quarantine_raw:
                qdoc = parse_strict_json(raw_q)
                self._quarantined = {str(a) for a in qdoc.get("quarantined_agents", [])}
                self._quarantine_raw = raw_q

        if self._claims_path.is_file():
            c_size = self._claims_path.stat().st_size
            if c_size < self._claims_offset:
                self._claims_by_digest.clear()
                self._claims_by_topic.clear()
                self._claims_offset = 0
            if c_size > self._claims_offset:
                with self._claims_path.open("rb") as fh:
                    fh.seek(self._claims_offset)
                    chunk = fh.read()
                    new_end = fh.tell()
                parsed_claims: list[tuple[str, str, dict[str, Any]]] = []
                for raw_line in _iter_jsonl_raw_lines(chunk):
                    rec = parse_strict_json(raw_line)
                    claim = rec["claim"]
                    aid = str(claim["agent_id"])
                    if aid not in self._agents:
                        raise AuthorityRefusedError(
                            f"Tampered VI claims ledger: claim references unregistered agent {aid!r}!"
                        )
                    exp_pk = self._agents[aid].public_key_hex
                    dg = verify_signed_vi_claim(claim, expected_public_key=exp_pk)
                    parsed_claims.append((dg, str(claim["topic"]), rec))
                for dg, topic, rec in parsed_claims:
                    if dg not in self._claims_by_digest:
                        self._claims_by_digest[dg] = rec
                        self._claims_by_topic.setdefault(topic, []).append(rec)
                self._claims_offset = new_end

        if self._consensus_path.is_file():
            k_size = self._consensus_path.stat().st_size
            if k_size < self._consensus_offset:
                self._consensus_history.clear()
                self._consensus_offset = 0
            if k_size > self._consensus_offset:
                with self._consensus_path.open("rb") as fh:
                    fh.seek(self._consensus_offset)
                    chunk = fh.read()
                    new_end = fh.tell()
                parsed_bundles: list[dict[str, Any]] = []
                for raw_line in _iter_jsonl_raw_lines(chunk):
                    bundle = parse_strict_json(raw_line)
                    if not isinstance(bundle, dict) or bundle.get("schema") != "vl.vi-consensus.v1":
                        raise AuthorityRefusedError("Malformed consensus bundle in vi_consensus.jsonl!")
                    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
                    if bundle.get("bundle_digest") != domain_digest("vl.vi-consensus.v1", body):
                        raise AuthorityRefusedError("Tampered consensus bundle_digest in vi_consensus.jsonl!")
                    parsed_bundles.append(bundle)
                self._consensus_history.extend(parsed_bundles)
                self._consensus_offset = new_end

    def _reload_from_disk(self) -> None:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()

    def _persist_agents_locked(self) -> None:
        doc = {"agents": [self._agents[k].to_dict() for k in sorted(self._agents.keys())]}
        payload = canonical_bytes(doc) + b"\n"
        _atomic_write_bytes(self._agents_path, payload)
        self._agents_raw = payload

    def _persist_quarantine_locked(self) -> None:
        doc = {"quarantined_agents": sorted(self._quarantined)}
        payload = canonical_bytes(doc) + b"\n"
        _atomic_write_bytes(self._quarantine_path, payload)
        self._quarantine_raw = payload

    def register_agent(
        self,
        agent_id: str,
        *,
        agent_kind: str = "mcp_external",
        public_key_hex: str | None = None,
        capabilities: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
        seed_bytes: bytes | None = None,
    ) -> tuple[VIAgentIdentity, Ed25519Keypair | None]:
        """Register a VI agent identity durably. If `public_key_hex` is omitted, derives an Ed25519 keypair."""
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()
            kp: Ed25519Keypair | None = None
            if public_key_hex is None:
                seed = (
                    seed_bytes
                    if seed_bytes is not None
                    else hashlib.sha256(
                        b"vl.agent-key.v2:" + self._workspace_salt + b":" + agent_id.encode()
                    ).digest()
                )
                kp = Ed25519Keypair.from_seed(seed)
                public_key_hex = kp.public_key_hex

            if agent_id in self._agents:
                existing = self._agents[agent_id]
                if existing.public_key_hex != public_key_hex:
                    raise AuthorityRefusedError(
                        f"Agent {agent_id!r} already registered with a different Ed25519 public key!"
                    )
                if kp is not None:
                    self._local_keypairs[agent_id] = kp
                return existing, kp

            ident = VIAgentIdentity(
                agent_id=agent_id,
                agent_kind=agent_kind,
                public_key_hex=public_key_hex,
                capabilities=tuple(capabilities),
                metadata=metadata,
            )
            self._agents[agent_id] = ident
            if kp is not None:
                self._local_keypairs[agent_id] = kp
            self._persist_agents_locked()
            return ident, kp

    def get_local_keypair(self, agent_id: str) -> Ed25519Keypair | None:
        with self._lock:
            return self._local_keypairs.get(agent_id)

    def list_agents(self) -> list[dict[str, Any]]:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()
            return [
                {**self._agents[k].to_dict(), "quarantined": k in self._quarantined}
                for k in sorted(self._agents.keys())
            ]

    @property
    def quarantined_agents(self) -> tuple[str, ...]:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()
            return tuple(sorted(self._quarantined))

    def publish_claim(self, claim: Mapping[str, Any]) -> dict[str, Any]:
        """Verify Ed25519 signature, check quarantine & epistemic lane, store in `DiskPageSpace`, and persist."""
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()
            aid = str(claim.get("agent_id", ""))
            if aid not in self._agents:
                raise AuthorityRefusedError(f"Unregistered VI agent {aid!r}; call register_agent first.")
            if aid in self._quarantined:
                raise AuthorityRefusedError(f"VI agent {aid!r} is quarantined due to prior H^1 Byzantine fault!")

            dg = verify_signed_vi_claim(claim, expected_public_key=self._agents[aid].public_key_hex)
            if dg in self._claims_by_digest:
                return dict(self._claims_by_digest[dg])

            for parent_dg in claim.get("parent_claim_digests", []):
                if str(parent_dg) not in self._claims_by_digest:
                    raise AuthorityRefusedError(f"Unknown parent_claim_digest {parent_dg!r} in VI claim DAG!")

            for pref in claim.get("page_refs", []):
                if not self.page_space.has_page(str(pref)):
                    raise AuthorityRefusedError(f"Referenced M1 page {pref!r} does not exist in DiskPageSpace!")

            ep = EpistemicStatus(str(claim["epistemic_status"]).strip().lower())
            lane = "hypothesis"
            memory_digest: str | None = None
            if ep.is_admissible_ground:
                rcpt_dg = str(claim.get("receipt_digest", ""))
                if not rcpt_dg:
                    raise AuthorityRefusedError(
                        "CERTIFIED_GROUND claim MUST include a non-empty verifiable receipt_digest!"
                    )
                g_fp = str(claim.get("ground_fingerprint", "")) or dg
                cost = NavigationCostVector(latency_ms=1.0, compute_ops=1.0, verification_ops=1.0)
                self.hypervisor.require_allow(
                    proposal_id=f"vi.claim:{claim['claim_id']}",
                    ground_fingerprint=g_fp,
                    epistemic_status=ep,
                    cost=cost,
                )
                lane = "certified"
                memory_digest = self.memory.admit(
                    f"vi.claim.{dg[:12]}",
                    law_family="vi_ground",
                    status=ep,
                    spec={
                        "agent_id": aid,
                        "claim_digest": dg,
                        "receipt_digest": rcpt_dg,
                        "topic": str(claim["topic"]),
                        "value": claim["value"],
                    },
                    signature_key=dg,
                )

            # Store immutable M1 page copy of the signed claim in DiskPageSpace
            _, claim_pages = self.page_space.put_blob(canonical_bytes(claim))
            record = {
                "claim": dict(claim),
                "claim_digest": dg,
                "claim_pages": list(claim_pages),
                "lane": lane,
                "memory_digest": memory_digest,
            }
            raw_line = canonical_bytes(record) + b"\n"
            with self._claims_path.open("ab") as fh:
                fh.write(raw_line)
                fh.flush()
                os.fsync(fh.fileno())
                self._claims_offset = os.fstat(fh.fileno()).st_size

            self._claims_by_digest[dg] = record
            self._claims_by_topic.setdefault(str(claim["topic"]), []).append(record)
            return dict(record)

    def get_topic_claims(self, topic: str, *, lane: str | None = None) -> list[dict[str, Any]]:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()
            recs = list(self._claims_by_topic.get(topic, []))
            if lane is not None:
                recs = [r for r in recs if r["lane"] == lane]
            return recs

    def audit_consensus_round(
        self,
        topic: str,
        *,
        claim_digests: Sequence[str] | None = None,
        quarantine_dissenters: bool = True,
        protect_hypothesis_lane: bool = False,
    ) -> dict[str, Any]:
        r"""Run exact $\mathbb{Q}$ `CellularSheaf` $H^1$ consensus across VI agents' signed claims on `topic`.

        1. Verifies every participating claim's Ed25519 signature.
        2. Requires strict majority ($2q > N$) among participating non-quarantined agents; refuses to guess on ties.
        3. Resolves exact `CellularSheaf` over $\mathbb{Q}$:
           - $H^1 = 0$: global section certified.
           - $H^1 \neq 0$: emits $O(N_1)$-verifiable Fredholm dual 1-cocycle witness $y$ with
             $(\delta^0)^\top y = \mathbf{0} \land \langle y, c \rangle \neq 0$, quarantines Byzantine dissenters.
        4. Certifies the consensus decision with the $2q > N$ Ed25519 quorum cluster and advances `CasQuantumRegister`.
        5. Emits a standalone-auditable `vl.vi-consensus.v1` bundle verified by `audit.py` and `audit.mjs`.
        """
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()
            if claim_digests is not None:
                recs = [self._claims_by_digest[d] for d in claim_digests if d in self._claims_by_digest]
            else:
                recs = list(self._claims_by_topic.get(topic, []))

            # Keep latest claim per active (non-quarantined) agent on this topic
            latest_by_agent: dict[str, dict[str, Any]] = {}
            for r in recs:
                cl = r["claim"]
                if str(cl["topic"]) != topic:
                    continue
                aid = str(cl["agent_id"])
                if aid in self._quarantined:
                    continue
                verify_signed_vi_claim(cl, expected_public_key=self._agents[aid].public_key_hex)
                latest_by_agent[aid] = cl

            active_agents = sorted(latest_by_agent.keys())
            if len(active_agents) < 2:
                raise AuthorityRefusedError(
                    f"Consensus on topic {topic!r} requires >= 2 active non-quarantined agents, found {len(active_agents)}."
                )

            # Map arbitrary canonical claim values deterministically onto integer equivalence classes
            canonical_val_keys = {
                aid: domain_digest("vl.vi-val.v1", latest_by_agent[aid]["value"]) for aid in active_agents
            }
            unique_keys = sorted(set(canonical_val_keys.values()))
            key_to_code = {k: idx for idx, k in enumerate(unique_keys)}
            counts = Counter(canonical_val_keys.values())
            majority_key, majority_cnt = counts.most_common(1)[0]
            top_two = counts.most_common(2)
            has_strict_majority = (majority_cnt * 2 > len(active_agents)) and (
                len(top_two) == 1 or top_two[0][1] > top_two[1][1]
            )
            if not has_strict_majority:
                return {
                    "active_agents": active_agents,
                    "decision": "REFUSED_NO_QUORUM",
                    "reason": "No strict majority among participating VI agents; refusing to guess.",
                    "schema": "vl.vi-consensus.v1",
                    "topic": topic,
                    "vote_histogram": dict(counts),
                }

            majority_code = key_to_code[majority_key]
            majority_value = next(
                latest_by_agent[aid]["value"] for aid in active_agents if canonical_val_keys[aid] == majority_key
            )

            # Build exact Q CellularSheaf over ["__consensus_ref__", *active_agents]
            vertices = ["__consensus_ref__", *active_agents]
            edges: list[tuple[str, str, str, int, int]] = []
            discrepancies: dict[str, int] = {}
            for u in active_agents:
                e_ref = f"ref->{u}"
                edges.append((e_ref, "__consensus_ref__", u, 1, 1))
                discrepancies[e_ref] = 0
                e_obs = f"obs->{u}"
                edges.append((e_obs, "__consensus_ref__", u, 1, 1))
                discrepancies[e_obs] = key_to_code[canonical_val_keys[u]] - majority_code

            sheaf = CellularSheaf.scalar_graph(vertices, edges)
            sheaf_res = sheaf.resolve(discrepancies)
            sheaf_bundle = dict(sheaf_res.bundle)

            newly_quarantined: list[str] = []
            if not sheaf_res.consistent:
                for u in active_agents:
                    if f"obs->{u}" in sheaf_res.inconsistent_edge_ids or canonical_val_keys[u] != majority_key:
                        if protect_hypothesis_lane and latest_by_agent[u].get("lane", "hypothesis") == "hypothesis":
                            continue
                        newly_quarantined.append(u)
                newly_quarantined.sort()

            honest_agents = [u for u in active_agents if u not in newly_quarantined]
            claims_list = [latest_by_agent[u] for u in active_agents]
            agent_pubkeys = {u: self._agents[u].public_key_hex for u in active_agents}

            cas_snap = self.cas_register.snapshot()
            prev_epoch = int(cas_snap["epoch"])
            prev_state = str(cas_snap["state_digest"])
            consensus_manifest_dg = domain_digest(
                "vl.vi-consensus-manifest.v1",
                {
                    "active_agents": active_agents,
                    "consensus_value": majority_value,
                    "honest_agents": honest_agents,
                    "prev_state_digest": prev_state,
                    "quarantined_agents": newly_quarantined,
                    "sheaf_consistent": sheaf_res.consistent,
                    "topic": topic,
                },
            )
            slot_num = prev_epoch + 1
            q_cert = self.quorum.certify_slot(
                slot=slot_num,
                term=1,
                proposer_id=self.quorum.member_ids[0],
                operation_id=f"vi.consensus:{topic}:{slot_num}",
                predecessor_manifest_digest=prev_state,
                state_manifest_digest=consensus_manifest_dg,
            )
            new_epoch = self.cas_register.cas_advance(
                expected_epoch=prev_epoch,
                expected_state_digest=prev_state,
                new_state_digest=consensus_manifest_dg,
            )

            # Persist Byzantine peer quarantine only after quorum certification & CAS advance commit!
            if quarantine_dissenters and newly_quarantined:
                self._quarantined.update(newly_quarantined)
                self._persist_quarantine_locked()

            # Admit consensus outcome into PersistentStructuralMemory
            mem_dg = self.memory.admit(
                f"vi.consensus.{topic}.{new_epoch}",
                law_family="vi_consensus",
                status=EpistemicStatus.CERTIFIED_GROUND,
                spec={
                    "cas_epoch": new_epoch,
                    "consensus_value": majority_value,
                    "honest_agents": honest_agents,
                    "quarantined_agents": newly_quarantined,
                    "topic": topic,
                },
                signature_key=consensus_manifest_dg,
            )

            bundle_body = {
                "active_agents": active_agents,
                "agent_public_keys": agent_pubkeys,
                "cas_epoch": new_epoch,
                "claims": claims_list,
                "consensus_manifest_digest": consensus_manifest_dg,
                "consensus_value": majority_value,
                "decision": "CONSENSUS_CERTIFIED" if sheaf_res.consistent else "CONSENSUS_CERTIFIED_WITH_QUARANTINE",
                "honest_agents": honest_agents,
                "memory_digest": mem_dg,
                "prev_state_digest": prev_state,
                "quarantined_agents": newly_quarantined,
                "quorum_certificate": q_cert,
                "schema": "vl.vi-consensus.v1",
                "sheaf_bundle": sheaf_bundle,
                "topic": topic,
            }
            bundle = {
                **bundle_body,
                "bundle_digest": domain_digest("vl.vi-consensus.v1", bundle_body),
            }

            raw_line = canonical_bytes(bundle) + b"\n"
            with self._consensus_path.open("ab") as fh:
                fh.write(raw_line)
                fh.flush()
                os.fsync(fh.fileno())
                self._consensus_offset = os.fstat(fh.fileno()).st_size
            self._consensus_history.append(bundle)
            return bundle

    def stats(self) -> dict[str, Any]:
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()
            return {
                "cas_epoch": self.cas_register.epoch,
                "claims_total": len(self._claims_by_digest),
                "consensus_rounds": len(self._consensus_history),
                "quarantined_agents": sorted(self._quarantined),
                "registered_agents": len(self._agents),
                "topics": sorted(self._claims_by_topic.keys()),
            }
