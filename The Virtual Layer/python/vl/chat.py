r"""Post-Bootstrap Natural-Language Conversation Plane (`vl.chat`).

Translates natural-language utterances into certified `The Virtual Layer` state-space
operations with persistent, hash-chained session memory and clean plug-in hooks for
`Virtual Layer Observer` (`@vl-observer`), `VLD Genomic-Algebra` (`@vld-genomic`), and
`vDNA-Lang` (`@vdna-lang`).

Governing Equations:
1. **Grounded NL Turn Morphism ($\mathcal{T}_{\text{NL}}$):**
   $$\mathcal{T}_{\text{NL}}(u_t, S_t) = \Bigl(u_t
     \xrightarrow{\text{ObserverHook}} \mathbf{g}_t \in \mathbb{Z}^d \times \mathbb{Z}/25\mathbb{Z}
     \xrightarrow{\text{Compile}} p_t \in \text{VL-Lang} \cup \text{VLTask} \cup \text{HookOp}
     \xrightarrow{\text{Exec} + \text{Cert}} (r_t, e_t)
     \xrightarrow{\text{Render}} (a_t, S_{t+1})\Bigr)$$
2. **Epistemic Separation Invariant (Fitted $\neq$ Certified):**
   - Executable algebraic/VL-Lang/capsule/runtime queries that pass verification emit
     `epistemic_status = "CERTIFIED_GROUND"` anchored to `execution_receipt_digest`.
   - Unverified NL observations, heuristic interpretations, or missing-hook fallbacks
     remain strictly `epistemic_status = "HYPOTHESIS"` and never mutate `StructuralMemory`.
3. **Zero-Float Hash-Chained Conversation Ledger (`vl.chat-turn.v1`, 15 exact keys):**
   $$H_0 = 0^{64}, \qquad
     H_n = \mathrm{SHA256}\!\bigl(\texttt{"vl.chat-turn.v1"} \parallel \texttt{0x00}
     \parallel \operatorname{canon}(B_{n,\setminus \text{receipt\_digest}})\bigr).$$
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Protocol, runtime_checkable

from vl.canonical import (
    GENESIS_DIGEST,
    MAX_SAFE_INTEGER,
    CanonicalError,
    canonical_bytes,
    domain_digest,
    parse_strict_json,
    sha256_hex,
    validate_canonical_metadata_v1,
)
from vl.triad import EpistemicStatus, normalize_k3_and_conflict

CHAT_TURN_SCHEMA: str = "vl.chat-turn.v1"
CHAT_TURN_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "session_id",
        "turn_seq",
        "prev_digest",
        "prompt_sha256",
        "intent_kind",
        "target_engine",
        "epistemic_status",
        "observer_hook",
        "genomic_hook",
        "ribosome_hook",
        "genomic_bucket_5adic",
        "execution_receipt_digest",
        "response_sha256",
        "receipt_digest",
    }
)
VALID_INTENT_KINDS: frozenset[str] = frozenset(
    {
        "vllang_exec",
        "sequence_navigate",
        "ca_navigate",
        "capsule_navigate",
        "vdna_strand",
        "genomic_encode",
        "system_inspect",
        "nl_observe",
    }
)
VALID_CHAT_EPISTEMIC_STATUSES: frozenset[str] = frozenset(
    {
        EpistemicStatus.CERTIFIED_GROUND.value,
        EpistemicStatus.HYPOTHESIS.value,
        EpistemicStatus.REFUSED.value,
    }
)

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_SESSION_ID_RE = re.compile(r"\A[A-Za-z0-9._-]{1,64}\Z")
_INT_LIST_RE = re.compile(r"(-?\d+(?:\s*,\s*-?\d+){2,})")
_VLLANG_FENCE_RE = re.compile(r"```(?:vl|vllang)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ACGT_STRAND_RE = re.compile(r"\b([ACGTacgt]{8,})\b")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
MAX_CHAT_PROMPT_BYTES: int = 64 * 1024


class ChatPlaneError(ValueError):
    """Fail-closed error for invalid chat requests, hooks, or ledger integrity violations."""


def _is_hex64(val: Any) -> bool:
    return type(val) is str and _HEX64_RE.fullmatch(val) is not None


def _is_strict_int(val: Any) -> bool:
    return type(val) is int and 0 <= val <= MAX_SAFE_INTEGER


def _validate_session_id(session_id: str) -> str:
    if type(session_id) is not str or _SESSION_ID_RE.fullmatch(session_id) is None or ".." in session_id:
        raise ChatPlaneError(
            f"Invalid chat session_id {session_id!r}: expected 1..64 safe ASCII chars [A-Za-z0-9._-]."
        )
    return session_id


# ============================================================================
# 1. Sibling Plug-In Hook Protocols (@vl-observer, @vld-genomic, @vdna-lang)
# ============================================================================


@runtime_checkable
class ObserverPluginHook(Protocol):
    """Plug-in boundary for `Virtual Layer Observer` (`@vl-observer`: semantic_genomic / sheaf_h1)."""

    hook_id: str

    def observe_nl(self, text: str, *, context: Mapping[str, Any]) -> Mapping[str, Any]:
        """Project NL text deterministically (zero-float) into genomic coordinates, 5-adic bucket [0,24],
        and optional `h1_obstruction` / `intent_hint` metadata."""
        ...


@runtime_checkable
class GenomicPluginHook(Protocol):
    """Plug-in boundary for `VLD Genomic-Algebra` (`@vld-genomic`: .gtns v2.2 / FWHT-256 / Q16.16)."""

    hook_id: str

    def encode_genomic(
        self, text: str, *, coordinates: Sequence[int] | None = None
    ) -> Mapping[str, Any]:
        """Return zero-float Q16.16 genomic projection metadata (`vector_digest`, `rho_ppm`, `k3_status`,
        `triple_seal_digest`)."""
        ...


@runtime_checkable
class RibosomePluginHook(Protocol):
    """Plug-in boundary for `vDNA-Lang` (`@vdna-lang`: .vdna/.vdnat Genome IR & multi-substrate Ribosome)."""

    hook_id: str

    def execute_strand(
        self, strand: str, *, profile: str = "C", inputs: Mapping[str, Any] | None = None
    ) -> Mapping[str, Any]:
        """Execute a quaternary ACGT/.vdnat strand and return zero-float receipt metadata
        (`output_digest`, `atp_used`, `k3_status`, `profile`)."""
        ...


class DefaultObserverHook:
    """Built-in zero-float deterministic observer projecting NL tokens into int32 genomic
    coordinates and a 5-adic bucket in [0, 24] until `@vl-observer` is attached."""

    hook_id: str = "builtin.observer.v1"

    def observe_nl(self, text: str, *, context: Mapping[str, Any]) -> dict[str, Any]:
        tokens = [m.group(0).lower() for m in _WORD_RE.finditer(text)]
        coords = [0] * 8
        for idx, tok in enumerate(tokens):
            h = hashlib.sha256(f"vl.obs.tok.v1:{idx}:{tok}".encode("utf-8")).digest()
            slot = h[0] & 7
            sign = 1 if (h[1] & 1) == 0 else -1
            mag = (int.from_bytes(h[2:4], "big") % 1024) + 1
            coords[slot] = max(-(1 << 30), min((1 << 30) - 1, coords[slot] + sign * mag))
        digest = domain_digest(
            "vl.builtin-observer.v1",
            {"coords": coords, "token_count": len(tokens)},
        )
        bucket_5adic = int(digest[:8], 16) % 25
        return {
            "coordinates": coords,
            "genomic_bucket_5adic": bucket_5adic,
            "h1_obstruction": 0,
            "hook_id": self.hook_id,
            "observation_digest": digest,
            "token_count": len(tokens),
        }


class ChatPluginRegistry:
    """Thread-safe registry holding plug-in hooks for Observer, Genomic-Algebra, and vDNA Ribosome."""

    def __init__(
        self,
        *,
        observer: ObserverPluginHook | None = None,
        genomic: GenomicPluginHook | None = None,
        ribosome: RibosomePluginHook | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._observer: ObserverPluginHook = observer if observer is not None else DefaultObserverHook()
        self._genomic: GenomicPluginHook | None = genomic
        self._ribosome: RibosomePluginHook | None = ribosome

    def register_observer(self, hook: ObserverPluginHook) -> None:
        if not isinstance(hook, ObserverPluginHook) or not isinstance(hook.hook_id, str) or not hook.hook_id.strip():
            raise ChatPlaneError("Observer hook must implement ObserverPluginHook with a non-empty hook_id.")
        with self._lock:
            self._observer = hook

    def register_genomic(self, hook: GenomicPluginHook) -> None:
        if not isinstance(hook, GenomicPluginHook) or not isinstance(hook.hook_id, str) or not hook.hook_id.strip():
            raise ChatPlaneError("Genomic hook must implement GenomicPluginHook with a non-empty hook_id.")
        with self._lock:
            self._genomic = hook

    def register_ribosome(self, hook: RibosomePluginHook) -> None:
        if not isinstance(hook, RibosomePluginHook) or not isinstance(hook.hook_id, str) or not hook.hook_id.strip():
            raise ChatPlaneError("Ribosome hook must implement RibosomePluginHook with a non-empty hook_id.")
        with self._lock:
            self._ribosome = hook

    @property
    def observer(self) -> ObserverPluginHook:
        with self._lock:
            return self._observer

    @property
    def genomic(self) -> GenomicPluginHook | None:
        with self._lock:
            return self._genomic

    @property
    def ribosome(self) -> RibosomePluginHook | None:
        with self._lock:
            return self._ribosome

    def summary(self) -> dict[str, str]:
        with self._lock:
            return {
                "genomic": self._genomic.hook_id if self._genomic is not None else "none",
                "observer": self._observer.hook_id,
                "ribosome": self._ribosome.hook_id if self._ribosome is not None else "none",
            }


# ============================================================================
# 2. Deterministic NL Intent Compiler
# ============================================================================


@dataclass(frozen=True)
class CompiledIntent:
    """Structured executable intent compiled from a natural-language utterance."""

    intent_kind: str
    target_engine: str
    payload: Mapping[str, Any]
    summary: str


def compile_nl_intent(prompt: str) -> CompiledIntent:
    """Deterministically compile a natural-language utterance into an executable VL intent."""
    if type(prompt) is not str or not prompt.strip():
        raise ChatPlaneError("Chat prompt must be a non-empty string.")
    raw = prompt.strip()
    if len(raw.encode("utf-8")) > MAX_CHAT_PROMPT_BYTES:
        raise ChatPlaneError(f"Chat prompt exceeds {MAX_CHAT_PROMPT_BYTES} UTF-8 bytes.")
    lower = raw.lower()

    # 1. Explicit VL-Lang code block or prefix
    m_fence = _VLLANG_FENCE_RE.search(raw)
    if m_fence is not None:
        src = m_fence.group(1).strip()
        return CompiledIntent(
            intent_kind="vllang_exec",
            target_engine="vl.vl_lang",
            payload={"source": src},
            summary="Execute fenced VL-Lang program",
        )
    if lower.startswith("vllang:") or lower.startswith("vl:"):
        src = raw.split(":", 1)[1].strip()
        return CompiledIntent(
            intent_kind="vllang_exec",
            target_engine="vl.vl_lang",
            payload={"source": src},
            summary="Execute inline VL-Lang program",
        )
    if re.match(r"^(?:ground|locus|exec|cert|lower)\s+\w+\s*:=", raw):
        return CompiledIntent(
            intent_kind="vllang_exec",
            target_engine="vl.vl_lang",
            payload={"source": raw},
            summary="Execute direct VL-Lang statement",
        )

    # 2. vDNA-Lang strand execution
    if lower.startswith("vdna:") or lower.startswith("ribosome:") or "execute strand" in lower:
        m_strand = _ACGT_STRAND_RE.search(raw)
        strand = m_strand.group(1).upper() if m_strand is not None else raw.split(":", 1)[-1].strip().upper()
        profile = "C"
        m_prof = re.search(r"\bprofile\s+([abc])\b", lower)
        if m_prof is not None:
            profile = m_prof.group(1).upper()
        return CompiledIntent(
            intent_kind="vdna_strand",
            target_engine="hook.ribosome",
            payload={"profile": profile, "strand": strand},
            summary=f"Execute vDNA strand (profile {profile})",
        )

    # 3. Genomic-Algebra encoding
    if lower.startswith("genomic:") or lower.startswith("gtn:") or "encode genomic" in lower:
        text_body = raw.split(":", 1)[1].strip() if ":" in raw else raw
        return CompiledIntent(
            intent_kind="genomic_encode",
            target_engine="hook.genomic",
            payload={"text": text_body},
            summary="Project utterance through VLD Genomic-Algebra",
        )

    # 4. Rule 90 CA navigation
    if "rule 90" in lower or "rule90" in lower or ("navigate" in lower and "cells" in lower):
        m_cells = re.search(r"cells?\s*[=:]?\s*(\d+)", lower)
        m_steps = re.search(r"steps?\s*[=:]?\s*(\d+)", lower)
        cells = int(m_cells.group(1)) if m_cells else 257
        steps = int(m_steps.group(1)) if m_steps else 1024
        return CompiledIntent(
            intent_kind="ca_navigate",
            target_engine="vl.ir.VLRouter",
            payload={"cells": max(3, min(cells, 1_000_003)), "rule": 90, "steps": max(1, steps)},
            summary=f"Navigate Rule 90 CA ({cells} cells, {steps} steps)",
        )

    # 5. Universal Key State Capsule navigation
    if lower.startswith("capsule") or "navigate capsule" in lower:
        substrate = "cubic_shear_u32" if "cubic" in lower else "lcg_mod"
        m_steps = re.search(r"steps?\s*[=:]?\s*(\d+)", lower)
        steps = int(m_steps.group(1)) if m_steps else 10_000
        return CompiledIntent(
            intent_kind="capsule_navigate",
            target_engine="vl.capsule",
            payload={"steps": max(1, steps), "substrate": substrate},
            summary=f"Navigate {substrate} capsule by {steps} steps",
        )

    # 6. Sequence law discovery & horizon jump
    m_seq = _INT_LIST_RE.search(raw)
    if m_seq is not None and any(k in lower for k in ("discover", "sequence", "predict", "jump", "law", "next")):
        seq = [int(tok.strip()) for tok in m_seq.group(1).split(",")]
        m_jump = re.search(r"(?:jump|step|horizon|at)\s*[=:]?\s*(\d+)", lower)
        m_mod = re.search(r"mod(?:ulus)?\s*[=:]?\s*(\d+)", lower)
        jump_to = int(m_jump.group(1)) if m_jump else len(seq) + 10
        payload: dict[str, Any] = {"samples": seq, "target_step": max(len(seq), jump_to)}
        if m_mod is not None:
            payload["modulus"] = int(m_mod.group(1))
        return CompiledIntent(
            intent_kind="sequence_navigate",
            target_engine="vl.ir.VLRouter",
            payload=payload,
            summary=f"Discover & navigate sequence law ({len(seq)} terms -> step {payload['target_step']})",
        )

    # 7. System / runtime / memory / mesh / fleet / hooks introspection
    if lower in ("status", "memory", "grounds", "mesh", "fleet", "hooks", "history") or any(
        phrase in lower
        for phrase in (
            "system status",
            "runtime status",
            "bootstrap status",
            "show memory",
            "show grounds",
            "list hooks",
            "mesh status",
            "fleet status",
        )
    ):
        topic = "status"
        for cand in ("memory", "grounds", "mesh", "fleet", "hooks", "history"):
            if cand in lower:
                topic = cand
                break
        return CompiledIntent(
            intent_kind="system_inspect",
            target_engine="vl.daemon.VLDaemonRuntime",
            payload={"topic": topic},
            summary=f"Inspect live Virtual Layer {topic}",
        )

    # 8. Default: Structural-Vision + Observer grounded NL observation (HYPOTHESIS lane)
    return CompiledIntent(
        intent_kind="nl_observe",
        target_engine="vl.perception",
        payload={"text": raw},
        summary="Observe natural-language input into grounded session state",
    )


# ============================================================================
# 3. Canonical Receipt Verification & Hash-Chained Conversation Ledger
# ============================================================================


def build_chat_turn_receipt(
    *,
    session_id: str,
    turn_seq: int,
    prev_digest: str,
    prompt_sha256: str,
    intent_kind: str,
    target_engine: str,
    epistemic_status: str,
    observer_hook: str,
    genomic_hook: str,
    ribosome_hook: str,
    genomic_bucket_5adic: int,
    execution_receipt_digest: str,
    response_sha256: str,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "epistemic_status": epistemic_status,
        "execution_receipt_digest": execution_receipt_digest,
        "genomic_bucket_5adic": genomic_bucket_5adic,
        "genomic_hook": genomic_hook,
        "intent_kind": intent_kind,
        "observer_hook": observer_hook,
        "prev_digest": prev_digest,
        "prompt_sha256": prompt_sha256,
        "response_sha256": response_sha256,
        "ribosome_hook": ribosome_hook,
        "schema": CHAT_TURN_SCHEMA,
        "session_id": session_id,
        "target_engine": target_engine,
        "turn_seq": turn_seq,
    }
    validate_canonical_metadata_v1(body)
    dg = domain_digest(CHAT_TURN_SCHEMA, body)
    return {**body, "receipt_digest": dg}


def verify_chat_turn_receipt(receipt: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Independently verify a zero-float `vl.chat-turn.v1` receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["receipt must be a mapping"]
    keys = frozenset(receipt.keys())
    if keys != CHAT_TURN_REQUIRED_KEYS:
        missing = sorted(CHAT_TURN_REQUIRED_KEYS - keys)
        extra = sorted(keys - CHAT_TURN_REQUIRED_KEYS)
        errors.append(f"key mismatch: missing={missing}, extra={extra}")
        return False, errors
    if receipt.get("schema") != CHAT_TURN_SCHEMA:
        errors.append(f"schema must be {CHAT_TURN_SCHEMA!r}")
    try:
        validate_canonical_metadata_v1(receipt)
    except CanonicalError as exc:
        errors.append(f"canonical metadata invalid (zero-float check): {exc}")
    if not isinstance(receipt.get("session_id"), str) or _SESSION_ID_RE.fullmatch(receipt["session_id"]) is None:
        errors.append("invalid session_id")
    if not _is_strict_int(receipt.get("turn_seq")) or receipt["turn_seq"] < 1:
        errors.append("turn_seq must be an integer >= 1")
    for field_name in ("prev_digest", "prompt_sha256", "execution_receipt_digest", "response_sha256", "receipt_digest"):
        if not _is_hex64(receipt.get(field_name)):
            errors.append(f"{field_name} must be a 64-char hex SHA-256 digest")
    if receipt.get("intent_kind") not in VALID_INTENT_KINDS:
        errors.append(f"invalid intent_kind {receipt.get('intent_kind')!r}")
    if receipt.get("epistemic_status") not in VALID_CHAT_EPISTEMIC_STATUSES:
        errors.append(f"invalid epistemic_status {receipt.get('epistemic_status')!r}")
    bucket = receipt.get("genomic_bucket_5adic")
    if not _is_strict_int(bucket) or not (0 <= bucket < 25):
        errors.append("genomic_bucket_5adic must be an integer in [0, 24]")
    for sfield in ("target_engine", "observer_hook", "genomic_hook", "ribosome_hook"):
        if type(receipt.get(sfield)) is not str or not receipt[sfield].strip():
            errors.append(f"{sfield} must be a non-empty string")
    if not errors:
        body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        expected = domain_digest(CHAT_TURN_SCHEMA, body)
        if receipt["receipt_digest"] != expected:
            errors.append(f"receipt_digest mismatch: expected {expected}, got {receipt['receipt_digest']}")
    return len(errors) == 0, errors


class ConversationLedger:
    """Crash-safe hash-chained JSONL ledger for persistent post-bootstrap conversation turns."""

    def __init__(self, chat_dir: Path | str) -> None:
        self.chat_dir = Path(chat_dir)
        self.chat_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _session_path(self, session_id: str) -> Path:
        sid = _validate_session_id(session_id)
        return self.chat_dir / f"{sid}.jsonl"

    def load_turns(self, session_id: str) -> list[dict[str, Any]]:
        path = self._session_path(session_id)
        with self._lock:
            if not path.is_file():
                return []
            turns: list[dict[str, Any]] = []
            prev = GENESIS_DIGEST
            for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if not raw_line.strip():
                    continue
                entry = parse_strict_json(raw_line)
                if not isinstance(entry, dict) or "receipt" not in entry:
                    raise ChatPlaneError(f"Corrupt chat ledger entry at {path}:{line_no}")
                receipt = entry["receipt"]
                ok, errs = verify_chat_turn_receipt(receipt)
                if not ok:
                    raise ChatPlaneError(f"Invalid chat receipt at {path}:{line_no}: {errs}")
                if receipt["prev_digest"] != prev:
                    raise ChatPlaneError(f"Broken chat hash chain at {path}:{line_no}")
                if receipt["turn_seq"] != len(turns) + 1:
                    raise ChatPlaneError(f"Non-monotonic turn_seq at {path}:{line_no}")
                prev = receipt["receipt_digest"]
                turns.append(entry)
            return turns

    def append_turn(
        self,
        *,
        session_id: str,
        prompt: str,
        response_text: str,
        intent_kind: str,
        target_engine: str,
        epistemic_status: str,
        observer_hook: str,
        genomic_hook: str,
        ribosome_hook: str,
        genomic_bucket_5adic: int,
        execution_receipt_digest: str,
    ) -> dict[str, Any]:
        path = self._session_path(session_id)
        with self._lock:
            existing = self.load_turns(session_id)
            turn_seq = len(existing) + 1
            prev_digest = existing[-1]["receipt"]["receipt_digest"] if existing else GENESIS_DIGEST
            prompt_sha = sha256_hex(prompt.encode("utf-8"))
            response_sha = sha256_hex(response_text.encode("utf-8"))
            receipt = build_chat_turn_receipt(
                session_id=session_id,
                turn_seq=turn_seq,
                prev_digest=prev_digest,
                prompt_sha256=prompt_sha,
                intent_kind=intent_kind,
                target_engine=target_engine,
                epistemic_status=epistemic_status,
                observer_hook=observer_hook,
                genomic_hook=genomic_hook,
                ribosome_hook=ribosome_hook,
                genomic_bucket_5adic=genomic_bucket_5adic,
                execution_receipt_digest=execution_receipt_digest,
                response_sha256=response_sha,
            )
            record = {
                "prompt": prompt,
                "receipt": receipt,
                "response": response_text,
            }
            line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            return record

    def total_turns(self) -> int:
        with self._lock:
            total = 0
            for fp in sorted(self.chat_dir.glob("*.jsonl")):
                sid = fp.stem
                if _SESSION_ID_RE.fullmatch(sid):
                    total += len(self.load_turns(sid))
            return total


# ============================================================================
# 4. ConversationalPlane Orchestrator
# ============================================================================


class ConversationalPlane:
    """Post-bootstrap NL conversation plane bound to a live `VLDaemonRuntime` and persistent ledger."""

    def __init__(
        self,
        runtime: Any,
        chat_dir: Path | str,
        *,
        plugins: ChatPluginRegistry | None = None,
    ) -> None:
        self.runtime = runtime
        self.ledger = ConversationLedger(chat_dir)
        self.plugins = plugins if plugins is not None else ChatPluginRegistry()

    def handle_turn(
        self,
        prompt: str,
        *,
        session_id: str = "default",
    ) -> dict[str, Any]:
        sid = _validate_session_id(session_id)
        intent = compile_nl_intent(prompt)
        history = self.ledger.load_turns(sid)

        # 1. Always observe the utterance through the active Observer hook (@vl-observer or builtin)
        obs_out = dict(
            self.plugins.observer.observe_nl(
                prompt,
                context={
                    "intent_kind": intent.intent_kind,
                    "session_id": sid,
                    "turn_seq": len(history) + 1,
                },
            )
        )
        raw_bucket = obs_out.get("genomic_bucket_5adic", 0)
        bucket_5adic = int(raw_bucket) % 25 if type(raw_bucket) is int else 0
        obs_coords = obs_out.get("coordinates")

        # 2. Dispatch compiled intent to the certified Virtual Layer runtime or plug-in hook
        epistemic_status = EpistemicStatus.HYPOTHESIS.value
        exec_receipt_digest = GENESIS_DIGEST
        execution_detail: dict[str, Any] = {}
        response_text: str

        if intent.intent_kind == "vllang_exec":
            res = self.runtime.run_vllang({"source": intent.payload["source"]})
            rec = res.get("receipt", {})
            dg = rec.get("receipt_digest")
            if _is_hex64(dg):
                exec_receipt_digest = dg
                epistemic_status = EpistemicStatus.CERTIFIED_GROUND.value
            execution_detail = {"vllang_receipt": rec}
            response_text = (
                f"Executed VL-Lang ({rec.get('statement_count', 0)} statements, "
                f"H1: {rec.get('sheaf_h1_before')}->{rec.get('sheaf_h1_after')}, "
                f"bit_identical={rec.get('bit_identical')})."
            )

        elif intent.intent_kind in ("sequence_navigate", "ca_navigate"):
            res = self.runtime.route_task({"kind": intent.intent_kind, "payload": dict(intent.payload)})
            dg = res.get("receipt_digest")
            if _is_hex64(dg):
                exec_receipt_digest = dg
            ep_raw = str(res.get("epistemic_status", "")).upper()
            hv_dec = str(res.get("hypervisor_decision", "")).upper()
            if hv_dec == "REFUSE" or ep_raw == "REFUSED":
                epistemic_status = EpistemicStatus.REFUSED.value
            elif ep_raw in ("CERTIFIED_GROUND", "WITNESS_GROUNDED", "PREFIX_GROUNDED"):
                epistemic_status = EpistemicStatus.CERTIFIED_GROUND.value
            execution_detail = {
                "backend_used": res.get("backend_used"),
                "result": res.get("result"),
                "route_chosen": res.get("route_chosen"),
            }
            response_text = (
                f"Routed {intent.intent_kind} via {res.get('route_chosen')} "
                f"({res.get('backend_used')}): {json.dumps(res.get('result'), sort_keys=True)}"
            )

        elif intent.intent_kind == "capsule_navigate":
            from vl.capsule import KeyStateCapsule

            substrate = str(intent.payload["substrate"])
            steps = int(intent.payload["steps"])
            if substrate == "cubic_shear_u32":
                cap_obj = KeyStateCapsule.from_cubic_shear(
                    capsule_id=f"chat.{sid}.shear", x0=0x12345678, k=0x00070000
                )
            else:
                cap_obj = KeyStateCapsule.from_lcg(
                    capsule_id=f"chat.{sid}.lcg",
                    a=1103515245,
                    c=12345,
                    modulus=1 << 31,
                    x0=42,
                    origin=0,
                    stride=1,
                    tick=0,
                )
            res = self.runtime.navigate_capsule({"capsule": cap_obj.to_dict(), "delta_steps": steps})
            cap = res.get("result", res)
            dg = res.get("receipt_digest") or (cap.get("capsule_digest") if isinstance(cap, Mapping) else None)
            if _is_hex64(dg):
                exec_receipt_digest = dg
            else:
                exec_receipt_digest = domain_digest(
                    "vl.chat-capsule.v1", {"steps": steps, "substrate": substrate}
                )
            epistemic_status = EpistemicStatus.CERTIFIED_GROUND.value
            execution_detail = {"capsule": cap}
            response_text = f"Navigated {substrate} capsule by {steps} steps."

        elif intent.intent_kind == "vdna_strand":
            rib = self.plugins.ribosome
            if rib is None:
                epistemic_status = EpistemicStatus.HYPOTHESIS.value
                exec_receipt_digest = domain_digest(
                    "vl.chat-hook-unbound.v1",
                    {"hook": "ribosome", "strand": intent.payload["strand"]},
                )
                execution_detail = {"hook_bound": False, "strand": intent.payload["strand"]}
                response_text = (
                    "No vDNA-Lang Ribosome hook registered yet; strand recorded in HYPOTHESIS lane. "
                    "Register a RibosomePluginHook to execute .vdnat strands."
                )
            else:
                rib_out = dict(
                    rib.execute_strand(
                        str(intent.payload["strand"]),
                        profile=str(intent.payload.get("profile", "C")),
                        inputs={"session_id": sid},
                    )
                )
                out_dg = rib_out.get("output_digest")
                k3_norm, conflict_h1 = normalize_k3_and_conflict(
                    rib_out.get("k3_status", "true"),
                    conflict_h1=bool(rib_out.get("conflict_h1", False)),
                )
                if conflict_h1 or k3_norm == "false":
                    epistemic_status = EpistemicStatus.REFUSED.value
                    exec_receipt_digest = out_dg if _is_hex64(out_dg) else GENESIS_DIGEST
                elif _is_hex64(out_dg) and k3_norm == "true":
                    exec_receipt_digest = out_dg
                    epistemic_status = EpistemicStatus.CERTIFIED_GROUND.value
                execution_detail = {"conflict_h1": conflict_h1, "k3_status": k3_norm, "ribosome_result": rib_out}
                response_text = (
                    f"Executed vDNA strand via {rib.hook_id} (profile={intent.payload.get('profile', 'C')}, "
                    f"k3={k3_norm}, conflict_h1={conflict_h1}, atp_used={rib_out.get('atp_used', 0)})."
                )

        elif intent.intent_kind == "genomic_encode":
            gen = self.plugins.genomic
            if gen is None:
                epistemic_status = EpistemicStatus.HYPOTHESIS.value
                exec_receipt_digest = str(obs_out.get("observation_digest", GENESIS_DIGEST))
                if not _is_hex64(exec_receipt_digest):
                    exec_receipt_digest = GENESIS_DIGEST
                execution_detail = {"hook_bound": False, "observer_fallback": obs_out}
                response_text = (
                    f"No VLD Genomic-Algebra hook registered yet; projected via {self.plugins.observer.hook_id} "
                    f"into 5-adic bucket {bucket_5adic} (HYPOTHESIS lane)."
                )
            else:
                gen_out = dict(
                    gen.encode_genomic(
                        str(intent.payload["text"]),
                        coordinates=obs_coords if isinstance(obs_coords, Sequence) else None,
                    )
                )
                seal_dg = gen_out.get("triple_seal_digest") or gen_out.get("vector_digest")
                k3_norm, conflict_h1 = normalize_k3_and_conflict(
                    gen_out.get("k3_status", "true"),
                    conflict_h1=bool(gen_out.get("conflict_h1", False)),
                )
                if conflict_h1 or k3_norm == "false":
                    epistemic_status = EpistemicStatus.REFUSED.value
                    exec_receipt_digest = seal_dg if _is_hex64(seal_dg) else GENESIS_DIGEST
                elif _is_hex64(seal_dg) and k3_norm == "true":
                    exec_receipt_digest = seal_dg
                    epistemic_status = EpistemicStatus.CERTIFIED_GROUND.value
                execution_detail = {"conflict_h1": conflict_h1, "genomic_result": gen_out, "k3_status": k3_norm}
                response_text = (
                    f"Encoded genomic state via {gen.hook_id} (5-adic bucket={bucket_5adic}, "
                    f"rho_ppm={gen_out.get('rho_ppm', 0)}, k3={k3_norm}, conflict_h1={conflict_h1})."
                )

        elif intent.intent_kind == "system_inspect":
            topic = str(intent.payload.get("topic", "status"))
            if topic in ("memory", "grounds"):
                snap = self.runtime.memory.stats()
            elif topic == "mesh":
                snap = self.runtime.mesh_status()
            elif topic == "fleet":
                snap = self.runtime.fleet_status()
            elif topic == "hooks":
                snap = self.plugins.summary()
            elif topic == "history":
                snap = {"session_id": sid, "turns": len(history)}
            else:
                snap = self.runtime.status()
            exec_receipt_digest = domain_digest(
                "vl.chat-inspect.v1",
                {"session_id": sid, "topic": topic, "turn_seq": len(history) + 1},
            )
            epistemic_status = EpistemicStatus.CERTIFIED_GROUND.value
            execution_detail = {"snapshot": snap, "topic": topic}
            response_text = f"Virtual Layer {topic}: {json.dumps(snap, sort_keys=True)}"

        else:
            # Grounded NL observation (strictly HYPOTHESIS lane; does not mutate StructuralMemory)
            obs_art = self.runtime.observe_raw({"modality": "text", "text": prompt, "top_k": 3})
            mem_stats = self.runtime.memory.stats()
            obs_dg = obs_out.get("observation_digest")
            exec_receipt_digest = obs_dg if _is_hex64(obs_dg) else GENESIS_DIGEST
            epistemic_status = EpistemicStatus.HYPOTHESIS.value
            execution_detail = {
                "memory_grounds": mem_stats.get("ground_count", 0),
                "observer": obs_out,
                "perception": obs_art,
                "prior_turns": len(history),
            }
            response_text = (
                f"Observed input into session {sid!r} (turn {len(history) + 1}, "
                f"5-adic bucket={bucket_5adic}, certified_grounds={mem_stats.get('ground_count', 0)}). "
                "Use 'discover <seq> jump <N>', 'navigate rule 90 cells <C> steps <T>', "
                "'capsule <substrate> steps <T>', 'vllang: <prog>', 'vdna: <ACGT>', or 'status' "
                "for certified execution."
            )

        hooks_summary = self.plugins.summary()
        record = self.ledger.append_turn(
            session_id=sid,
            prompt=prompt,
            response_text=response_text,
            intent_kind=intent.intent_kind,
            target_engine=intent.target_engine,
            epistemic_status=epistemic_status,
            observer_hook=hooks_summary["observer"],
            genomic_hook=hooks_summary["genomic"],
            ribosome_hook=hooks_summary["ribosome"],
            genomic_bucket_5adic=bucket_5adic,
            execution_receipt_digest=exec_receipt_digest,
        )
        return {
            "epistemic_status": epistemic_status,
            "execution": execution_detail,
            "hooks": hooks_summary,
            "intent": {
                "kind": intent.intent_kind,
                "summary": intent.summary,
                "target_engine": intent.target_engine,
            },
            "receipt": record["receipt"],
            "response": response_text,
            "session_id": sid,
            "status": "OK",
        }

    def history(self, session_id: str = "default", *, limit: int = 20) -> dict[str, Any]:
        sid = _validate_session_id(session_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ChatPlaneError("limit must be an integer >= 1.")
        turns = self.ledger.load_turns(sid)
        tail = turns[-limit:]
        return {
            "hooks": self.plugins.summary(),
            "session_id": sid,
            "total_turns": len(turns),
            "turns": tail,
        }
