r"""Machine/Agent-Readable In-Motion PSLM JSON-IR, DSL Compiler & VL-Lang Bridge (`adapters.intelligence.pslm_agent_ir`).

Designed strictly for AI/agent consumption:
  - Deterministic, sorted-key JSON-IR (`vl.pslm-agent-program.v1`) and line-oriented DSL (`.vl-pslm`).
  - Zero human-facing prose formatting; every op returns typed machine-readable payloads.
  - Native `pslm.vllang_bridge` op compiles live PSLM state into a 5-stage `VL-Lang` program
    (`ground`, `locus`, `exec`, `cert`, `lower`) executed by `vl.vl_lang.VLLangRuntime`,
    emitting dual verified receipts (`vl.pslm-motion.v1` + `vl.vllang-execution.v1`).
"""

from __future__ import annotations

import base64
import json
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from vl.canonical import sha256_hex
from vl.capsule import KeyStateCapsule
from vl.triad import k3_to_wire_str
from vl.vl_lang import VLLangRuntime

from adapters.intelligence.pslm_core import (
    PSLM_MOTION_SCHEMA,
    InMotionPSLM,
    verify_pslm_motion_receipt,
)
from adapters.intelligence.pslm_runtime import (
    CausalOrderPSLMReducer,
    EpistemicForagingController,
    LiveInternetPSLMBridge,
    ProvenanceGroundedRealizer,
    PSLMCapsuleCodec,
    StreamingVisionPSLMBridge,
)
from verifiers.audit import (
    audit_constraint_motion_receipt,
    audit_vllang_execution_receipt,
)

PSLM_AGENT_PROGRAM_SCHEMA: str = "vl.pslm-agent-program.v1"
PSLM_AGENT_RESULT_SCHEMA: str = "vl.pslm-agent-result.v1"


def get_pslm_agent_schema() -> dict[str, Any]:
    """Return compact, self-describing machine-readable schema for AI/agent discovery."""
    return {
        "schema": "vl.pslm-agent-schema.v1",
        "program_schema": PSLM_AGENT_PROGRAM_SCHEMA,
        "result_schema": PSLM_AGENT_RESULT_SCHEMA,
        "receipt_schemas": [
            PSLM_MOTION_SCHEMA,
            "vl.constraint-motion.v1",
            "vl.vllang-execution.v1",
            "vl.key-state-capsule.v1",
        ],
        "cli": {
            "entrypoint": "python -m vl pslm",
            "subcommands": ["schema", "exec", "forage", "query", "bench", "audit"],
            "stdout_format": "canonical_json",
        },
        "ops": {
            "pslm.init": {
                "args": {
                    "max_local_bytes": "int>=4096 (default 65536)",
                    "init_dim": "int>=2 (default 12)",
                    "allowed_hosts": "list[str] (optional)",
                    "allow_loopback": "bool (default false)",
                    "max_bytes_per_url": "int>=512 (default 16384)",
                },
                "returns": ["max_local_bytes", "init_dim", "allowed_hosts", "allow_loopback"],
            },
            "pslm.ingest_payload": {
                "args": {
                    "url": "str (required)",
                    "text": "str (mutually exclusive with base64)",
                    "base64": "str (mutually exclusive with text)",
                    "media_type": "str (default text/plain)",
                    "etag": "str|null (optional)",
                },
                "returns": ["status", "url", "admitted", "blocked_poison", "sanitized_spans", "peak_resident_bytes"],
            },
            "pslm.observe_url": {
                "args": {
                    "url": "str (required)",
                    "revalidate_if_cached": "bool (default true)",
                },
                "returns": ["url", "status", "from_304_cache", "drifted_from_revision", "bytes_observed", "pinned_ip", "axioms_admitted", "discovered_links"],
            },
            "pslm.forage": {
                "args": {
                    "seed_urls": "list[str] (required)",
                    "target_query": "str (default '')",
                    "max_pages": "int>=1 (default 8)",
                    "max_bytes_total": "int>=1024 (default 131072)",
                    "revalidate_cached": "bool (default true)",
                },
                "returns": ["steps_count", "steps"],
            },
            "pslm.stream_vision": {
                "args": {
                    "chunks": "list[str] (utf-8 text chunks; mutually exclusive with chunks_base64)",
                    "chunks_base64": "list[str] (base64-encoded binary chunks; mutually exclusive with chunks)",
                    "media_type": "str (default text/plain for chunks; application/octet-stream for chunks_base64)",
                    "dimension": "int>=4 (default 16)",
                    "window_size": "int>=16 (default 64)",
                    "max_local_bytes": "int>=4096 (default 16384)",
                    "export_capsule": "bool (default false)",
                    "capsule_id": "str (default pslm-agent-stream-v1)",
                },
                "returns": ["compiled_axioms", "windows_total", "windows_compiled", "resident_bytes", "state_digest", "capsule_digest"],
            },
            "pslm.causal_reduce": {
                "args": {
                    "segments": "list[[causal_index:int, text:str]] (required)",
                    "marker_pattern": "str (default AXIOM)",
                },
                "returns": ["segments", "causal_matches", "canonical_digest", "axioms_added"],
            },
            "pslm.query_k3": {
                "args": {"subject": "str", "relation": "str", "object": "str"},
                "returns": ["triple", "k3", "reason"],
            },
            "pslm.realize": {
                "args": {"subject": "str", "relation": "str", "object": "str"},
                "returns": ["query", "k3", "text", "citations", "entailed_triples", "conflict_detected", "abstained"],
            },
            "pslm.foraging_plan": {
                "args": {"subject": "str", "relation": "str", "object": "str"},
                "returns": ["subgoals"],
            },
            "pslm.snapshot": {
                "args": {"path": "str|null (optional file path to write canonical JSON snapshot)"},
                "returns": ["snapshot_digest", "axiom_count", "path"],
            },
            "pslm.restore": {
                "args": {"path": "str (optional)", "snapshot": "object (optional)"},
                "returns": ["restored", "axiom_count", "entailed_prop_count"],
            },
            "pslm.vllang_bridge": {
                "args": {
                    "uri": "str (default pslm://in-motion/state)",
                    "query": "str (default pslm_state)",
                    "targets": "list[str] subset of [vlkc, wasm, verilog_rtl] (default [vlkc, wasm])",
                },
                "returns": ["vllang_receipt", "stages_executed", "bit_identical"],
            },
            "pslm.solve_constraints": {
                "args": {
                    "clauses": "list[list[[var_index:int, sign:-1|1]]] (required)",
                    "n_variables": "int|null (optional; inferred from clauses if omitted)",
                    "sfast_steps": "int>=1 (default 35000)",
                    "dpll_max_nodes": "int>=1 (default 10000)",
                    "check_automorphisms": "bool (default true)",
                    "seed": "int (default 0)",
                },
                "returns": [
                    "status",
                    "decided_by_stage",
                    "assignment",
                    "certified_automorphisms",
                    "constraint_receipt",
                ],
            },
            "pslm.audit_horn_constraints": {
                "args": {
                    "mutex_groups": "list[list[[s, r, o]]] (optional)",
                    "extra_clauses": "list[list[[[s, r, o], sign:-1|1]]] (optional)",
                    "sfast_steps": "int>=1 (default 35000)",
                    "dpll_max_nodes": "int>=1 (default 10000)",
                    "seed": "int (default 0)",
                },
                "returns": [
                    "k3",
                    "status",
                    "decided_by_stage",
                    "contested_triples_excluded",
                    "constraint_receipt",
                ],
            },
            "pslm.verify_rup_refutation": {
                "args": {
                    "n_vars": "int>=1 (required)",
                    "formula_clauses": "list[list[int]] DIMACS literals (required)",
                    "proof_clauses": "list[list[int]] RUP proof clauses ending with [] (required)",
                },
                "returns": [
                    "status",
                    "valid",
                    "error",
                    "n_vars",
                    "formula_clause_count",
                    "proof_clause_count",
                    "formula_sha256",
                    "proof_sha256",
                    "result_sha256",
                ],
            },
            "pslm.emit_receipt": {
                "args": {"status": "OK|DEGRADED|REFUSED (default OK)"},
                "returns": ["receipt"],
            },
        },
        "dsl_grammar": [
            "init max_local_bytes=65536 init_dim=12 allow_loopback=true allowed_hosts=127.0.0.1",
            "ingest url=<uri> media_type=text/plain text=\"Photon is a boson.\"",
            "observe url=<uri> revalidate=true",
            "forage seed=<uri> query=\"photon force\" max_pages=4",
            "query subject=photon relation=is_a object=boson",
            "realize subject=photon relation=is_a object=boson",
            "vllang uri=pslm://state query=photon_boson targets=vlkc,wasm",
            "snapshot path=state.json",
            "emit status=OK",
        ],
    }


def parse_pslm_dsl(source: str) -> dict[str, Any]:
    """Compile line-oriented `.vl-pslm` agent DSL into canonical `vl.pslm-agent-program.v1` JSON-IR."""
    ops: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(source.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith(("#", "//")):
            continue
        if line.endswith(";"):
            line = line[:-1].strip()
        tokens = shlex.split(line)
        if not tokens:
            continue
        verb = tokens[0].lower()
        kv: dict[str, str] = {}
        for tok in tokens[1:]:
            if "=" not in tok:
                raise ValueError(f"Line {lineno}: expected key=value token, got {tok!r}.")
            k, v = tok.split("=", 1)
            k = k.strip()
            if not k:
                raise ValueError(f"Line {lineno}: empty argument name.")
            if k in kv:
                raise ValueError(f"Line {lineno}: duplicate argument {k!r}.")
            kv[k] = v

        allowed_by_verb = {
            "init": {"max_local_bytes", "init_dim", "allow_loopback", "allowed_hosts", "max_bytes_per_url"},
            "ingest": {"url", "text", "base64", "media_type", "etag"},
            "observe": {"url", "revalidate"},
            "forage": {"seed", "query", "max_pages", "max_bytes_total", "revalidate_cached"},
            "query": {"subject", "relation", "object"},
            "realize": {"subject", "relation", "object"},
            "vllang": {"uri", "query", "targets"},
            "snapshot": {"path"},
            "restore": {"path"},
            "audit_horn": {"seed"},
            "emit": {"status"},
        }
        required_by_verb = {
            "ingest": {"url"},
            "observe": {"url"},
            "forage": {"seed"},
            "query": {"subject", "relation", "object"},
            "realize": {"subject", "relation", "object"},
            "restore": {"path"},
        }
        if verb not in allowed_by_verb:
            raise ValueError(f"Line {lineno}: unknown DSL verb {verb!r}.")
        unknown = set(kv) - allowed_by_verb[verb]
        if unknown:
            raise ValueError(f"Line {lineno}: unknown argument(s) for {verb}: {sorted(unknown)!r}.")
        missing = required_by_verb.get(verb, set()) - set(kv)
        if missing:
            raise ValueError(f"Line {lineno}: missing required argument(s) for {verb}: {sorted(missing)!r}.")

        def _b(val: str, *, _lineno: int = lineno) -> bool:
            normalized = val.lower()
            if normalized not in ("1", "true", "yes", "0", "false", "no"):
                raise ValueError(f"Line {_lineno}: expected boolean value, got {val!r}.")
            return normalized in ("1", "true", "yes")

        if verb == "init":
            op: dict[str, Any] = {"op": "pslm.init"}
            if "max_local_bytes" in kv:
                op["max_local_bytes"] = int(kv["max_local_bytes"])
            if "init_dim" in kv:
                op["init_dim"] = int(kv["init_dim"])
            if "allow_loopback" in kv:
                op["allow_loopback"] = _b(kv["allow_loopback"])
            if "max_bytes_per_url" in kv:
                op["max_bytes_per_url"] = int(kv["max_bytes_per_url"])
            if "allowed_hosts" in kv:
                op["allowed_hosts"] = [h.strip() for h in kv["allowed_hosts"].split(",") if h.strip()]
            ops.append(op)
        elif verb == "ingest":
            if "text" in kv and "base64" in kv:
                raise ValueError(f"Line {lineno}: ingest accepts either text= or base64=, not both.")
            op = {
                "op": "pslm.ingest_payload",
                "url": kv["url"],
                "media_type": kv.get("media_type", "text/plain"),
            }
            if "text" in kv:
                op["text"] = kv["text"]
            if "base64" in kv:
                op["base64"] = kv["base64"]
            if "etag" in kv:
                op["etag"] = kv["etag"]
            ops.append(op)
        elif verb == "observe":
            ops.append(
                {
                    "op": "pslm.observe_url",
                    "url": kv["url"],
                    "revalidate_if_cached": _b(kv.get("revalidate", "true")),
                }
            )
        elif verb == "forage":
            seeds = [s.strip() for s in kv["seed"].split(",") if s.strip()]
            ops.append(
                {
                    "op": "pslm.forage",
                    "seed_urls": seeds,
                    "target_query": kv.get("query", ""),
                    "max_pages": int(kv.get("max_pages", "8")),
                    "max_bytes_total": int(kv.get("max_bytes_total", "131072")),
                    "revalidate_cached": _b(kv.get("revalidate_cached", "true")),
                }
            )
        elif verb == "query":
            ops.append(
                {
                    "op": "pslm.query_k3",
                    "subject": kv["subject"],
                    "relation": kv["relation"],
                    "object": kv["object"],
                }
            )
        elif verb == "realize":
            ops.append(
                {
                    "op": "pslm.realize",
                    "subject": kv["subject"],
                    "relation": kv["relation"],
                    "object": kv["object"],
                }
            )
        elif verb == "vllang":
            targets = [t.strip() for t in kv.get("targets", "vlkc,wasm").split(",") if t.strip()]
            ops.append(
                {
                    "op": "pslm.vllang_bridge",
                    "uri": kv.get("uri", "pslm://in-motion/state"),
                    "query": kv.get("query", "pslm_state"),
                    "targets": targets,
                }
            )
        elif verb == "snapshot":
            ops.append({"op": "pslm.snapshot", "path": kv.get("path")})
        elif verb == "restore":
            ops.append({"op": "pslm.restore", "path": kv["path"]})
        elif verb == "audit_horn":
            op = {"op": "pslm.audit_horn_constraints"}
            if "seed" in kv:
                op["seed"] = int(kv["seed"])
            ops.append(op)
        elif verb == "emit":
            status = kv.get("status", "OK").upper()
            if status not in ("OK", "DEGRADED", "REFUSED"):
                raise ValueError(f"Line {lineno}: invalid receipt status {status!r}.")
            ops.append({"op": "pslm.emit_receipt", "status": status})

    return {"schema": PSLM_AGENT_PROGRAM_SCHEMA, "ops": ops}


class PSLMAgentExecutor:
    """Deterministic machine-readable executor for `vl.pslm-agent-program.v1` JSON-IR."""

    def __init__(self) -> None:
        self.pslm: InMotionPSLM = InMotionPSLM(max_local_bytes=65_536, init_dim=12)
        self._bridge: LiveInternetPSLMBridge | None = None
        self._bridge_cfg: dict[str, Any] = {
            "allowed_hosts": None,
            "allow_loopback": False,
            "max_bytes_per_url": 16_384,
        }
        self._last_observer_capsule: KeyStateCapsule | None = None
        self._last_vllang_receipt: dict[str, Any] | None = None
        self._last_snapshot_digest: str | None = None

    def _get_bridge(self) -> LiveInternetPSLMBridge:
        if self._bridge is None:
            self._bridge = LiveInternetPSLMBridge(
                self.pslm,
                allowed_hosts=self._bridge_cfg["allowed_hosts"],
                allow_loopback=bool(self._bridge_cfg["allow_loopback"]),
                max_bytes_per_url=int(self._bridge_cfg["max_bytes_per_url"]),
            )
        return self._bridge

    def execute_program(self, program: Mapping[str, Any]) -> dict[str, Any]:
        """Execute a `vl.pslm-agent-program.v1` JSON-IR program and emit canonical agent result."""
        if program.get("schema") != PSLM_AGENT_PROGRAM_SCHEMA:
            raise ValueError(f"Program schema must be {PSLM_AGENT_PROGRAM_SCHEMA!r}.")
        ops = program.get("ops")
        if not isinstance(ops, list) or not ops:
            raise ValueError("Program 'ops' must be a non-empty list.")

        prog_sha = sha256_hex(json.dumps(program, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        results: list[dict[str, Any]] = []
        emitted_receipt: dict[str, Any] | None = None
        emitted_receipt_index: int | None = None

        for idx, spec in enumerate(ops):
            if not isinstance(spec, Mapping) or "op" not in spec:
                raise ValueError(f"Op[{idx}] must be an object with an 'op' field.")
            op_name = str(spec["op"])
            out = self._dispatch_op(op_name, spec)
            if op_name == "pslm.emit_receipt":
                emitted_receipt = out["receipt"]
                emitted_receipt_index = idx
            results.append({"index": idx, "op": op_name, "output": out})

        def contains_refusal(value: Any) -> bool:
            if isinstance(value, Mapping):
                status_value = value.get("status")
                if isinstance(status_value, str) and (
                    status_value.startswith(("REFUSED", "ABORT", "ERROR"))
                    or status_value in ("FAILED", "FAIL")
                ):
                    return True
                return any(contains_refusal(v) for v in value.values())
            if isinstance(value, (list, tuple)):
                return any(contains_refusal(v) for v in value)
            return False

        degraded = any(contains_refusal(item["output"]) for item in results)
        result_status = "DEGRADED" if degraded else (
            str(emitted_receipt.get("status", "OK")) if emitted_receipt is not None else "OK"
        )
        if emitted_receipt is None or (degraded and emitted_receipt.get("status") == "OK"):
            emitted_receipt = self.pslm.emit_receipt(status=result_status)
            if emitted_receipt_index is not None:
                results[emitted_receipt_index]["output"] = {"receipt": emitted_receipt}
        verify_pslm_motion_receipt(emitted_receipt)

        return {
            "schema": PSLM_AGENT_RESULT_SCHEMA,
            "status": result_status,
            "program_sha256": prog_sha,
            "op_count": len(ops),
            "results": results,
            "pslm_receipt": emitted_receipt,
            "vllang_receipt": self._last_vllang_receipt,
            "snapshot_digest": self._last_snapshot_digest,
        }

    def execute_dsl(self, source: str) -> dict[str, Any]:
        """Compile and execute a `.vl-pslm` DSL program."""
        return self.execute_program(parse_pslm_dsl(source))

    def _dispatch_op(self, op_name: str, spec: Mapping[str, Any]) -> dict[str, Any]:
        if op_name == "pslm.init":
            max_b = int(spec.get("max_local_bytes", 65_536))
            dim = int(spec.get("init_dim", 12))
            self.pslm = InMotionPSLM(max_local_bytes=max_b, init_dim=dim)
            self._bridge = None
            hosts = spec.get("allowed_hosts")
            self._bridge_cfg = {
                "allowed_hosts": list(hosts) if hosts is not None else None,
                "allow_loopback": bool(spec.get("allow_loopback", False)),
                "max_bytes_per_url": int(spec.get("max_bytes_per_url", 16_384)),
            }
            return {
                "max_local_bytes": max_b,
                "init_dim": dim,
                "allowed_hosts": self._bridge_cfg["allowed_hosts"],
                "allow_loopback": self._bridge_cfg["allow_loopback"],
            }

        if op_name == "pslm.ingest_payload":
            url = str(spec["url"])
            if "base64" in spec and spec["base64"] is not None:
                raw = base64.b64decode(str(spec["base64"]))
            else:
                raw = str(spec.get("text", "")).encode("utf-8")
            return self.pslm.ingest_payload(
                url=url,
                raw_bytes=raw,
                media_type=str(spec.get("media_type", "text/plain")),
                etag=spec.get("etag"),
            )

        if op_name == "pslm.observe_url":
            bridge = self._get_bridge()
            rep = bridge.observe_url(
                str(spec["url"]),
                revalidate_if_cached=bool(spec.get("revalidate_if_cached", True)),
            )
            return {
                "url": rep.url,
                "status": rep.status,
                "from_304_cache": rep.from_304_cache,
                "drifted_from_revision": rep.drifted_from_revision,
                "bytes_observed": rep.bytes_observed,
                "pinned_ip": rep.pinned_ip,
                "content_sha256": rep.content_sha256,
                "axioms_admitted": rep.axioms_admitted,
                "axioms_blocked": rep.axioms_blocked,
                "discovered_links": list(rep.discovered_links),
                "refusal_reason": rep.refusal_reason,
            }

        if op_name == "pslm.forage":
            bridge = self._get_bridge()
            ctrl = EpistemicForagingController(
                bridge,
                max_pages=int(spec.get("max_pages", 8)),
                max_bytes_total=int(spec.get("max_bytes_total", 131_072)),
            )
            steps = ctrl.forage(
                [str(u) for u in spec["seed_urls"]],
                target_query=str(spec.get("target_query", "")),
                revalidate_cached=bool(spec.get("revalidate_cached", True)),
            )
            return {
                "steps_count": len(steps),
                "steps": [
                    {
                        "step": s.step,
                        "url": s.url,
                        "goal_reason": s.goal_reason,
                        "priority_score_ppm": s.priority_score_ppm,
                        "axioms_admitted": s.axioms_admitted,
                        "axioms_blocked": s.axioms_blocked,
                        "from_304_cache": s.from_304_cache,
                        "discovered_links_count": s.discovered_links_count,
                    }
                    for s in steps
                ],
            }

        if op_name == "pslm.stream_vision":
            text_chunks = spec.get("chunks")
            base64_chunks = spec.get("chunks_base64")
            if text_chunks is not None and base64_chunks is not None:
                raise ValueError("pslm.stream_vision accepts chunks or chunks_base64, not both.")
            max_local_bytes = int(spec.get("max_local_bytes", 16_384))
            media_type = str(
                spec.get(
                    "media_type",
                    "application/octet-stream" if base64_chunks is not None else "text/plain",
                )
            )
            sv = StreamingVisionPSLMBridge(
                self.pslm,
                dimension=int(spec.get("dimension", 16)),
                window_size=int(spec.get("window_size", 64)),
                max_local_bytes=max_local_bytes,
            )

            def bounded_chunks() -> Any:
                source_chunks = base64_chunks if base64_chunks is not None else (text_chunks or [])
                for chunk in source_chunks:
                    if base64_chunks is not None:
                        try:
                            data = base64.b64decode(str(chunk), validate=True)
                        except (ValueError, base64.binascii.Error) as exc:
                            raise ValueError("pslm.stream_vision contains invalid base64 chunk data.") from exc
                    else:
                        data = str(chunk).encode("utf-8")
                    if len(data) > max_local_bytes:
                        raise ValueError("pslm.stream_vision chunk exceeds max_local_bytes.")
                    yield data

            res = sv.ingest_stream_chunks(bounded_chunks(), media_type=media_type)
            cap_dg: str | None = None
            if bool(spec.get("export_capsule", False)):
                cap = sv.export_observer_capsule(capsule_id=str(spec.get("capsule_id", "pslm-agent-stream-v1")))
                self._last_observer_capsule = cap
                cap_dg = cap.capsule_digest
            return {
                "compiled_axioms": res["compiled_axioms"],
                "windows_total": res["windows_total"],
                "windows_compiled": res["windows_compiled"],
                "windows_skipped_routine": res["windows_skipped_routine"],
                "windows_skipped_unmapped": res["windows_skipped_unmapped"],
                "resident_bytes": res["resident_bytes"],
                "state_digest": res["state_digest"],
                "capsule_digest": cap_dg,
            }

        if op_name == "pslm.causal_reduce":
            reducer = CausalOrderPSLMReducer(marker_pattern=str(spec.get("marker_pattern", "AXIOM")))
            segs = [(int(item[0]), str(item[1])) for item in spec.get("segments", [])]
            return reducer.reduce_shuffled_segments(segs, self.pslm)

        if op_name == "pslm.query_k3":
            s, r, o = str(spec["subject"]), str(spec["relation"]), str(spec["object"])
            k3, reason = self.pslm.query_k3(s, r, o)
            return {
                "triple": [s, r, o],
                "k3": k3_to_wire_str(k3),
                "reason": reason,
            }

        if op_name == "pslm.realize":
            realizer = ProvenanceGroundedRealizer(self.pslm)
            ans = realizer.answer_triple(str(spec["subject"]), str(spec["relation"]), str(spec["object"]))
            return {
                "query": ans.query,
                "k3": k3_to_wire_str(ans.truth),
                "text": ans.text,
                "citations": list(ans.citations),
                "entailed_triples": [list(t) for t in ans.entailed_triples],
                "conflict_detected": ans.conflict_detected,
                "abstained": ans.abstained,
            }

        if op_name == "pslm.foraging_plan":
            goals = self.pslm.synthesize_foraging_plan(
                str(spec["subject"]), str(spec["relation"]), str(spec["object"])
            )
            return {
                "subgoals": [
                    {
                        "kind": g.kind,
                        "target_triple": list(g.target_triple),
                        "query": g.query,
                        "priority": g.priority,
                    }
                    for g in goals
                ]
            }

        if op_name == "pslm.snapshot":
            snap = PSLMCapsuleCodec.export_snapshot(self.pslm, observer_capsule=self._last_observer_capsule)
            self._last_snapshot_digest = snap["snapshot_digest"]
            out_path = spec.get("path")
            if out_path:
                p = Path(str(out_path))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(snap, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
            return {
                "snapshot_digest": snap["snapshot_digest"],
                "axiom_count": len(snap["axioms"]),
                "path": str(out_path) if out_path else None,
            }

        if op_name == "pslm.restore":
            if "snapshot" in spec and spec["snapshot"] is not None:
                snap_obj = spec["snapshot"]
            elif spec.get("path"):
                snap_obj = json.loads(Path(str(spec["path"])).read_text(encoding="utf-8"))
            else:
                raise ValueError("pslm.restore requires 'path' or 'snapshot'.")
            self.pslm = PSLMCapsuleCodec.restore_snapshot(snap_obj)
            self._bridge = None
            return {
                "restored": True,
                "axiom_count": len(self.pslm.horn.axioms),
                "entailed_prop_count": len(self.pslm.horn.derived),
            }

        if op_name == "pslm.vllang_bridge":
            uri = str(spec.get("uri", "pslm://in-motion/state"))
            query = str(spec.get("query", "pslm_state"))
            targets = [str(t) for t in spec.get("targets", ["vlkc", "wasm"])]
            t_str = ", ".join(targets)
            # Emit canonical 5-stage VL-Lang program using WalshHadamardFleetBank-admissible MRL dims (64 -> 128)
            d_lo, d_hi = 64, 128
            vl_src = (
                f'ground g := mount("{uri}") + lora_online(rank: 4, mrl: [{d_lo}, {d_hi}]);\n'
                f'locus l := fab16m.route(g, query: "{query}", mrl: {d_lo} -> {d_hi}, top_k: 4);\n'
                f"exec e := l |> dispatch(python | rust) |> fold(softmax_monoid);\n"
                f"cert c := sheaf.H1(e) == 0 ? commit(g) : expand_rank(g, witness: sheaf.fredholm(e));\n"
                f"lower h := intent(c, proj: F) -> {{{t_str}}};\n"
            )
            rt = VLLangRuntime()
            v_res = rt.execute_source(vl_src)
            audit_vllang_execution_receipt(v_res.receipt)
            self._last_vllang_receipt = v_res.receipt
            return {
                "vllang_receipt": v_res.receipt,
                "stages_executed": v_res.receipt["stages_executed"],
                "bit_identical": v_res.receipt["bit_identical"],
            }

        if op_name == "pslm.solve_constraints":
            raw_clauses = spec.get("clauses")
            if not isinstance(raw_clauses, list):
                raise ValueError("pslm.solve_constraints requires a 'clauses' list.")
            n_vars_raw = spec.get("n_variables")
            n_vars_val: int | None = None
            if n_vars_raw is not None:
                if type(n_vars_raw) is not int or n_vars_raw < 0:
                    raise ValueError("pslm.solve_constraints n_variables must be a non-negative int.")
                n_vars_val = n_vars_raw
            norm_clauses: list[list[tuple[int, int]]] = []
            for ci, cl in enumerate(raw_clauses):
                if not isinstance(cl, (list, tuple)):
                    raise TypeError(f"pslm.solve_constraints clauses[{ci}] must be a list of [var, sign] pairs.")
                norm_cl: list[tuple[int, int]] = []
                for li, pair in enumerate(cl):
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        raise ValueError(
                            f"pslm.solve_constraints clauses[{ci}][{li}] must be a 2-element [var, sign] pair."
                        )
                    v_raw, s_raw = pair[0], pair[1]
                    if type(v_raw) is not int or v_raw < 0:
                        raise ValueError(
                            f"pslm.solve_constraints clauses[{ci}][{li}] var index must be an int >= 0, got {v_raw!r}."
                        )
                    if type(s_raw) is not int or s_raw not in (-1, 1):
                        raise ValueError(
                            f"pslm.solve_constraints clauses[{ci}][{li}] sign must be -1 or 1, got {s_raw!r}."
                        )
                    if n_vars_val is not None and v_raw >= n_vars_val:
                        raise ValueError(
                            f"pslm.solve_constraints clauses[{ci}][{li}] var {v_raw} >= n_variables {n_vars_val}."
                        )
                    norm_cl.append((v_raw, s_raw))
                norm_clauses.append(norm_cl)
            sfast_steps = spec.get("sfast_steps", 35_000)
            dpll_max_nodes = spec.get("dpll_max_nodes", 10_000)
            check_aut = spec.get("check_automorphisms", True)
            seed_val = spec.get("seed", 0)
            if type(sfast_steps) is not int or sfast_steps < 1:
                raise ValueError("pslm.solve_constraints sfast_steps must be an int >= 1.")
            if type(dpll_max_nodes) is not int or dpll_max_nodes < 1:
                raise ValueError("pslm.solve_constraints dpll_max_nodes must be an int >= 1.")
            if type(check_aut) is not bool:
                raise ValueError("pslm.solve_constraints check_automorphisms must be a bool.")
            if type(seed_val) is not int:
                raise ValueError("pslm.solve_constraints seed must be an int.")
            res = self.pslm.solve_constraints(
                norm_clauses,
                n_variables=n_vars_val,
                sfast_steps=sfast_steps,
                dpll_max_nodes=dpll_max_nodes,
                check_automorphisms=check_aut,
                seed=seed_val,
            )
            receipt_dict = {**res.receipt.payload(), "receipt_digest": res.receipt.receipt_digest}
            audit_constraint_motion_receipt(receipt_dict)
            return {
                "status": res.status,
                "decided_by_stage": res.decided_by_stage,
                "assignment": list(res.assignment) if res.assignment is not None else None,
                "certified_automorphisms": len(res.automorphisms),
                "constraint_receipt": receipt_dict,
            }

        if op_name == "pslm.audit_horn_constraints":
            raw_mutex = spec.get("mutex_groups", ())
            if not isinstance(raw_mutex, (list, tuple)):
                raise ValueError("pslm.audit_horn_constraints mutex_groups must be a list.")
            mutex_groups: list[list[tuple[str, str, str]]] = []
            for gi, grp in enumerate(raw_mutex):
                if not isinstance(grp, (list, tuple)):
                    raise TypeError(f"pslm.audit_horn_constraints mutex_groups[{gi}] must be a list.")
                g_out: list[tuple[str, str, str]] = []
                for ti, t in enumerate(grp):
                    if not isinstance(t, (list, tuple)) or len(t) != 3:
                        raise ValueError(
                            f"pslm.audit_horn_constraints mutex_groups[{gi}][{ti}] must be a 3-element triple."
                        )
                    g_out.append((str(t[0]), str(t[1]), str(t[2])))
                mutex_groups.append(g_out)
            raw_extra = spec.get("extra_clauses", ())
            if not isinstance(raw_extra, (list, tuple)):
                raise ValueError("pslm.audit_horn_constraints extra_clauses must be a list.")
            extra_clauses: list[list[tuple[tuple[str, str, str], int]]] = []
            for ci, cl in enumerate(raw_extra):
                if not isinstance(cl, (list, tuple)):
                    raise TypeError(f"pslm.audit_horn_constraints extra_clauses[{ci}] must be a list.")
                c_out: list[tuple[tuple[str, str, str], int]] = []
                for li, item in enumerate(cl):
                    if (
                        not isinstance(item, (list, tuple))
                        or len(item) != 2
                        or not isinstance(item[0], (list, tuple))
                        or len(item[0]) != 3
                    ):
                        raise ValueError(
                            f"pslm.audit_horn_constraints extra_clauses[{ci}][{li}] must be [[s, r, o], sign]."
                        )
                    s_raw = item[1]
                    if type(s_raw) is not int or s_raw not in (-1, 1):
                        raise ValueError(
                            f"pslm.audit_horn_constraints extra_clauses[{ci}][{li}] sign must be -1 or 1, got {s_raw!r}."
                        )
                    c_out.append(((str(item[0][0]), str(item[0][1]), str(item[0][2])), s_raw))
                extra_clauses.append(c_out)
            sfast_steps = spec.get("sfast_steps", 35_000)
            dpll_max_nodes = spec.get("dpll_max_nodes", 10_000)
            seed_val = spec.get("seed", 0)
            if type(sfast_steps) is not int or sfast_steps < 1:
                raise ValueError("pslm.audit_horn_constraints sfast_steps must be an int >= 1.")
            if type(dpll_max_nodes) is not int or dpll_max_nodes < 1:
                raise ValueError("pslm.audit_horn_constraints dpll_max_nodes must be an int >= 1.")
            if type(seed_val) is not int:
                raise ValueError("pslm.audit_horn_constraints seed must be an int.")
            out = self.pslm.audit_horn_constraints(
                mutex_groups=mutex_groups,
                extra_clauses=extra_clauses,
                sfast_steps=sfast_steps,
                dpll_max_nodes=dpll_max_nodes,
                seed=seed_val,
            )
            receipt_dict = dict(out["receipt"])
            audit_constraint_motion_receipt(receipt_dict)
            return {
                "k3": k3_to_wire_str(out["k3"]),
                "status": out["status"],
                "decided_by_stage": out["decided_by_stage"],
                "contested_triples_excluded": int(out["contested_triples_excluded"]),
                "constraint_receipt": receipt_dict,
            }

        if op_name == "pslm.verify_rup_refutation":
            from vl.capability_entrypoints import run_rup_verifier

            n_vars_rup = spec.get("n_vars")
            formula_raw = spec.get("formula_clauses")
            proof_raw = spec.get("proof_clauses")
            if type(n_vars_rup) is not int or n_vars_rup < 1:
                raise ValueError("pslm.verify_rup_refutation requires n_vars int >= 1.")
            if not isinstance(formula_raw, list) or not isinstance(proof_raw, list):
                raise TypeError("pslm.verify_rup_refutation requires formula_clauses and proof_clauses lists.")
            return run_rup_verifier(
                {
                    "formula_clauses": formula_raw,
                    "n_vars": n_vars_rup,
                    "proof_clauses": proof_raw,
                }
            )

        if op_name == "pslm.emit_receipt":
            status = str(spec.get("status", "OK"))
            rcpt = self.pslm.emit_receipt(status=status)
            verify_pslm_motion_receipt(rcpt)
            return {"receipt": rcpt}

        raise ValueError(f"Unknown PSLM agent op {op_name!r}.")


def execute_pslm_agent_program(program: Mapping[str, Any]) -> dict[str, Any]:
    """Execute one typed PSLM JSON-IR program through the capability entrypoint."""
    if not isinstance(program, Mapping):
        raise TypeError("PSLM capability input must be a mapping.")
    return PSLMAgentExecutor().execute_program(program)


__all__ = [
    "PSLM_AGENT_PROGRAM_SCHEMA",
    "PSLM_AGENT_RESULT_SCHEMA",
    "PSLMAgentExecutor",
    "execute_pslm_agent_program",
    "get_pslm_agent_schema",
    "parse_pslm_dsl",
]
