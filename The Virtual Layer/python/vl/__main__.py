r"""Functional Workbench Command-Line Interface for **The Virtual Layer** (`python -m vl`).

Subcommands:
- `status`      — Probe native Rust `vl-core`, WASM, RTX CUDA stream pool, and Linux kernel substrates.
- `verify`      — Run exhaustive Signal8 (4,772 cases), differential backends, and zero-import `audit.py`.
- `dogfood`     — Self-host The Virtual Layer on its own workspace with 5-stage quorum & cross-language audit.
- `navigate-ca` — Navigate Rule 90 via `CKN-001` Frobenius kernel (e.g. `1,000,003` cells, `t=10^18`) + Lucas oracle.
- `rho-atlas`   — Build native Rust `O(N)` Rho-Orbit Atlas on non-linear branching/squaring VM + inverse/`"never"` queries.
- `symplectic`  — Exact `SL(2, F_p)` quadratic Fourier/chirp jump (`TCN-002`) + earliest inverse + receipt.
- `discover`    — Auto-certify an integer sequence across the 6-rung law ladder (`--seq 3,10,17,24,31` `[--mod M]`).
- `compile-fsm` — Minimize a Moore machine (`INTENT-001`), compile zero-training ReLU net, widen dyadically, verify.
- `inspect-hf`  — Stream real Layer 0 pretrained weights via bounded HTTP `Range:` into `PageSpace` + AVX2/CUDA/NOC-001/SHAPE-010.
- `daemon`      — Start persistent `VL-Daemon` HTTP JSON runtime (`DiskPageSpace` + `PersistentStructuralMemory` + `VLRouter` + `VL-VI`).
- `mcp`         — Start live Model Context Protocol (`MCP` JSON-RPC 2.0 over stdio) server for external VIs / AI agents.
- `route`       — Route any `VL-IR` JSON task (auto-analyzed or explicit) through persistent `VLRouter` & print verified receipt.
- `infer`         — Run real end-to-end multi-layer inference (`SmolLM2-135M-Instruct` etc.) over `DiskPageSpace` + RTX CUDA + `ErrorEnclosureCertificate`.
- `infer-moe`     — Run real sharded sparse Top-K MoE inference (`Qwen/Qwen3-30B-A3B`, `OLMoE`) streaming ONLY active experts over HTTP `Range:`.
- `observe`          — Observe raw HTTP/HTML/JSON/table/text/bytes at face value via active Structural-Vision perception (`vl.perception`).
- `inspect-model`    — Classify any HuggingFace model along 5 orthogonal axes (`Container x WireQuant x TokenMixer x Residual x FFN`) & 8 GB RTX VRAM budget (`--fast` for config-only probe).
- `synthesize-model` — Synthesize & audit a zero-download hybrid `ProceduralModelGenome` (`vl.procedural-model-genome.v1`) and run pure Virtual Layer generation.
- `navigate-raw`     — Execute receiver-governed `AutopoieticRawNavigator` over raw payloads or allowlisted HTTP URLs with `EffectLedger` WAL.
- `capsule`          — Navigate a universal `vl.key-state-capsule.v1` across Rust, Python, and zero-import `vl_wasm.wasm` (`0` imports) with bit-identical parity.
- `stream-bench`     — Benchmark native Rust `vl-core` real-time Streaming Structural Vision vs Python reference under bounded local RAM.
- `path-compute`     — Execute active path computation (multi-hop relays or Linux kernel cBPF/UDP/L3-netns) emitting `vl.path-compute-receipt.v1`.
- `pure-vl-demo`     — Run the Stage 9 M9.4 Simultaneous Live Lifting Showcase (OS/RV32 + live HTTP app + external model + path relays + 100% cross-language audit).
- `session`          — Manage persistent crash-safe VL workbench sessions (`open|status|checkpoint|resume|gc --dir <path>`).
- `mount`            — Mount a revision-pinned local file or allowlisted HTTPS source into a session (`<path|https> --session <dir>`).
- `solve`            — Run `QStarNavigator` (native `algosolve` SAT/CSP + BQP profiler + affine ground) against a file/handle inside a session.
- `run`              — Execute a real `.vl` (`VL-Lang`) script bound to session handles and committed idempotently via `OperationLedger`.
- `audit`            — Independently audit a persistent session directory (SQLite lineage + `FVJR` journal + receipt) or any receipt JSON via `audit.py`/`audit.mjs`.
- `internet-vi`      — Observe revision-pinned Internet URLs under bounded RAM, optionally train with Stage 15 $H^1$ surgery, query via EG2, and emit `vl.internet-vi.v1`.
- `bench`            — Run the reproducible live-stack benchmark suite (`VLKC`, Rust FWHT, `PHP(21,20)`, 64q/8q BQP, WAN Relay, Internet-VI) and emit `vl.benchmark-scorecard.v1`.
- `boot`             — Continuous, hardware-agnostic OS bootstrap (`vl.bootstrap`) probing nuclei, mounting `ExternalMemoryBus` + `PersistentStructuralMemory`, and launching `VLDaemon` + `ContinuousFleetEngine` + `MeshBroker` + NL plane.
- `chat`             — Post-bootstrap Natural-Language Conversation plane (`vl.chat` / `/v1/chat`) translating NL intent -> `VL-Lang`/`VLTask`/hooks -> certified execution -> grounded response.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vl.accel import BRIDGE
from vl.causal_kernel import (
    RhoOrbitAtlas,
    build_ckn_nonlinear_vm_map,
    causality_anf_profile,
    rule90_lucas_oracle_cell,
    rule90_navigate,
)
from vl.continuous import dogfood_virtual_layer_workspace
from vl.law import certify_sequence_law
from vl.signal import verify_differential_backends, verify_signal8_exhaustive
from vl.symplectic import SymplecticTransferGround, verify_symplectic_receipt
from vl.triad import MooreMachine, minimize_moore_quotient

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def _ensure_workspace_root() -> None:
    ws = str(WORKSPACE_ROOT)
    if ws not in sys.path:
        sys.path.insert(0, ws)


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _resolve_auth_token(cli_token: str | None) -> str | None:
    if cli_token is not None:
        return cli_token
    env_tok = os.environ.get("VL_DAEMON_TOKEN")
    return env_tok if env_tok else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vl", description="The Virtual Layer computational workbench.")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("status", help="Probe native Rust, WASM, CUDA stream pool, and Linux net substrates.")
    sub.add_parser("verify", help="Run Signal8 exhaustive check, differential backends, and standalone audit.py.")
    sub.add_parser("dogfood", help="Run the 5-stage self-hosting dogfood pipeline over The Virtual Layer workspace.")

    p_ca = sub.add_parser("navigate-ca", help="Navigate Rule 90 via CKN-001 Frobenius kernel + Lucas oracle.")
    p_ca.add_argument("--cells", type=int, default=1_000_003)
    p_ca.add_argument("--steps", type=int, default=10**18)

    p_rho = sub.add_parser("rho-atlas", help="Build native Rust O(N) Rho-Orbit Atlas on non-linear VM.")
    p_rho.add_argument("--bits", type=int, default=9, help="Register width (3..10; default 9 => 4,194,304 states).")

    p_sym = sub.add_parser("symplectic", help="Navigate SL(2, F_p) quadratic Fourier/chirp transfer ground.")
    p_sym.add_argument("--p", type=int, default=257)
    p_sym.add_argument("--pattern", type=str, default="3,7,11")
    p_sym.add_argument("--steps", type=int, default=10**18 + 7)
    p_sym.add_argument("--source", type=int, default=5)

    p_disc = sub.add_parser("discover", help="Auto-certify an integer sequence across the 6-rung law ladder.")
    p_disc.add_argument("--seq", type=str, required=True, help="Comma-separated integers.")
    p_disc.add_argument("--mod", type=int, default=None, help="Optional declared modulus.")
    p_disc.add_argument("--jump", type=int, default=1_000_000, help="Target horizon step to navigate.")

    sub.add_parser("compile-fsm", help="Compile a minimized Moore machine zero-training into a verified ReLU network.")

    p_hf = sub.add_parser("inspect-hf", help="Live bounded HTTP Range inspection & Layer-0 execution of a HF safetensors model.")
    p_hf.add_argument("--repo", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p_hf.add_argument("--seq-len", type=int, default=8)

    default_data_dir = str(Path.home() / ".virtual_layer")
    p_daemon = sub.add_parser("daemon", help="Start persistent VL-Daemon HTTP JSON runtime.")
    p_daemon.add_argument("--host", type=str, default="127.0.0.1")
    p_daemon.add_argument("--port", type=int, default=7331)
    p_daemon.add_argument("--data-dir", type=str, default=default_data_dir)
    p_daemon.add_argument(
        "--auth-token",
        type=str,
        default=None,
        help="Optional Bearer token required on HTTP requests (falls back to VL_DAEMON_TOKEN). Required for non-loopback --host.",
    )
    p_daemon.add_argument(
        "--allow-internet-vi-loopback",
        action="store_true",
        help="Explicitly permit loopback HTTP URLs on POST /v1/vi/internet (disabled by default for SSRF defense).",
    )

    p_mcp = sub.add_parser("mcp", help="Start MCP JSON-RPC 2.0 stdio server (standalone or bridged to VL-Daemon).")
    p_mcp.add_argument("--data-dir", type=str, default=default_data_dir)
    p_mcp.add_argument("--daemon-url", type=str, default=None, help="Optional running VL-Daemon URL (e.g. http://127.0.0.1:7331).")
    p_mcp.add_argument(
        "--auth-token",
        type=str,
        default=None,
        help="Optional Bearer token for --daemon-url (falls back to VL_DAEMON_TOKEN).",
    )

    p_route = sub.add_parser("route", help="Route a VL-IR JSON task through persistent VLRouter.")
    p_route.add_argument("--json", dest="task_json", type=str, default=None, help="Inline VL-IR JSON task object.")
    p_route.add_argument("--file", dest="task_file", type=str, default=None, help="Path to VL-IR JSON task file.")
    p_route.add_argument("--data-dir", type=str, default=default_data_dir)
    p_route.add_argument("--daemon-url", type=str, default=None)
    p_route.add_argument(
        "--auth-token",
        type=str,
        default=None,
        help="Optional Bearer token for --daemon-url (falls back to VL_DAEMON_TOKEN).",
    )

    p_inf = sub.add_parser("infer", help="Run real multi-layer inference via DiskPageSpace + RTX CUDA + ErrorEnclosureCertificate.")
    p_inf.add_argument("--repo", type=str, default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p_inf.add_argument("--prompt", type=str, default="The capital of France is")
    p_inf.add_argument("--max-new-tokens", type=int, default=12)
    p_inf.add_argument("--max-layers", type=int, default=None)
    p_inf.add_argument("--data-dir", type=str, default=default_data_dir)
    p_inf.add_argument("--no-cuda", action="store_true")
    p_inf.add_argument("--no-adaptive", action="store_true")
    p_inf.add_argument("--early-exit", action="store_true")

    p_moe = sub.add_parser("infer-moe", help="Stream ONLY active Top-K MoE experts of a sharded HF checkpoint via DiskPageSpace + RTX CUDA.")
    p_moe.add_argument("--repo", type=str, default="Qwen/Qwen3-30B-A3B")
    p_moe.add_argument("--prompt", type=str, default="The Virtual Layer navigates state spaces")
    p_moe.add_argument("--layers", type=int, default=2)
    p_moe.add_argument("--data-dir", type=str, default=default_data_dir)
    p_moe.add_argument("--no-cuda", action="store_true")

    p_obs = sub.add_parser("observe", help="Observe raw HTTP/HTML/JSON/table/text/bytes at face value via active Structural-Vision perception.")
    p_obs.add_argument("--file", dest="obs_file", type=str, default=None)
    p_obs.add_argument("--text", dest="obs_text", type=str, default=None)
    p_obs.add_argument("--modality", type=str, default="auto")
    p_obs.add_argument("--top-k", type=int, default=5)
    p_obs.add_argument("--dim", type=int, default=64)

    p_im = sub.add_parser("inspect-model", help="Classify any HF model along 5 orthogonal axes & compute 8 GB RTX VRAM feasibility budget.")
    p_im.add_argument("--repo", type=str, required=True)
    p_im.add_argument("--revision", type=str, default="main")
    p_im.add_argument("--vram-gb", type=float, default=6.8)
    p_im.add_argument("--fast", action="store_true", help="Config-only probe (<30 KB cold, skips shard index download).")
    p_im.add_argument("--data-dir", type=str, default=default_data_dir)

    p_syn = sub.add_parser("synthesize-model", help="Synthesize & audit a zero-download hybrid ProceduralModelGenome and run pure VL generation.")
    p_syn.add_argument("--model-id", type=str, default="vl-procedural/hybrid")
    p_syn.add_argument("--seed", type=str, default="vl-procedural-2026")
    p_syn.add_argument("--layers", type=int, default=3)
    p_syn.add_argument("--hidden-size", type=int, default=32)
    p_syn.add_argument("--rank", type=int, default=4)
    p_syn.add_argument("--mhc", action="store_true")
    p_syn.add_argument("--prompt", type=str, default="The Virtual Layer")
    p_syn.add_argument("--max-new-tokens", type=int, default=4)
    p_syn.add_argument("--data-dir", type=str, default=default_data_dir)

    p_nav = sub.add_parser("navigate-raw", help="Run receiver-governed AutopoieticRawNavigator on a raw payload or allowlisted URL.")
    p_nav.add_argument("--intent", type=str, required=True)
    p_nav.add_argument("--url", type=str, default=None)
    p_nav.add_argument("--text", type=str, default=None)
    p_nav.add_argument("--file", dest="nav_file", type=str, default=None)
    p_nav.add_argument("--allow-host", action="append", default=None)
    p_nav.add_argument("--max-steps", type=int, default=4)
    p_nav.add_argument("--data-dir", type=str, default=default_data_dir)

    p_cap = sub.add_parser("capsule", help="Navigate a universal vl.key-state-capsule.v1 across Rust, Python, and zero-import WASM.")
    p_cap.add_argument("--substrate", choices=["lcg_mod", "cubic_shear_u32"], default="lcg_mod")
    p_cap.add_argument("--steps", type=int, default=1_000_000)
    p_cap.add_argument("--no-wasm", action="store_true")

    p_sb = sub.add_parser("stream-bench", help="Benchmark native Rust Streaming Structural Vision under bounded RAM.")
    p_sb.add_argument("--mb", type=float, default=16.0)
    p_sb.add_argument("--window", type=int, default=512)
    p_sb.add_argument("--max-local-bytes", type=int, default=65_536)

    p_pc = sub.add_parser("path-compute", help="Execute active path computation (kernel cBPF/UDP/L3-netns on Linux, or 2-hop VMM/Flash relay).")
    p_pc.add_argument("--kernel", action="store_true", help="Dispatch Linux kernel cBPF + UDP decimation + 3-netns L3 router hops.")

    p_pvl = sub.add_parser("pure-vl-demo", help="Run Stage 9 M9.4 Simultaneous Multi-Substrate Pure Virtual Layer Showcase.")
    p_pvl.add_argument("--max-local-bytes", type=int, default=32_768)
    p_pvl.add_argument("--bench-mb", type=float, default=4.0)
    p_pvl.add_argument("--no-wasm", action="store_true")

    # Stage 16 Real-Work Persistent Workbench Subcommands (22 existing + 5 new = 27)
    p_sess = sub.add_parser("session", help="Manage crash-safe persistent VL workbench sessions (open|status|checkpoint|resume|gc).")
    p_sess.add_argument("action", choices=["open", "status", "checkpoint", "resume", "gc"])
    p_sess.add_argument("--dir", dest="session_dir", type=str, required=True, help="Persistent session directory path.")
    p_sess.add_argument("--session-id", type=str, default=None, help="Optional explicit session_id (used on open).")
    p_sess.add_argument("--freshness", choices=["current", "snapshot"], default="current")
    p_sess.add_argument("--apply", action="store_true", help="For gc: delete unreferenced artifacts (default is dry-run).")

    p_mnt = sub.add_parser("mount", help="Mount a revision-pinned local file or allowlisted HTTPS URL into a workbench session.")
    p_mnt.add_argument("target", type=str, help="Local file path, file:// URI, or allowlisted https:// URL.")
    p_mnt.add_argument("--session", dest="session_dir", type=str, required=True, help="Persistent session directory path.")
    p_mnt.add_argument("--name", type=str, default=None, help="Optional handle_id alias.")
    p_mnt.add_argument("--allow-host", action="append", default=None, help="Allowlisted HTTPS host (repeatable).")
    p_mnt.add_argument("--retain", action="store_true", help="Retain observed ranges in the session ArtifactStore.")
    p_mnt.add_argument("--max-bytes", type=int, default=4 * 1024 * 1024)

    p_sol = sub.add_parser("solve", help="Run QStarNavigator (SAT/CSP/BQP/affine) on a file or mounted handle inside a persistent session.")
    p_sol.add_argument("target", type=str, help="Path to .cnf/.json file, handle://<id>, or mounted handle id.")
    p_sol.add_argument("--session", dest="session_dir", type=str, required=True, help="Persistent session directory path.")
    p_sol.add_argument("--kind", choices=["auto", "sat", "bqp", "csp", "affine"], default="auto")
    p_sol.add_argument("--freshness", choices=["current", "snapshot"], default="current")
    p_sol.add_argument("--rank-budget", type=int, default=8)
    p_sol.add_argument("--max-exact-qubits", type=int, default=8)
    p_sol.add_argument("--out", type=str, default=None, help="Optional path to write the vl.obstruction-route.v1 receipt JSON.")

    p_run = sub.add_parser("run", help="Execute a real .vl (VL-Lang) script bound to a persistent session's handles and OperationLedger.")
    p_run.add_argument("program", type=str, help="Path to .vl script file.")
    p_run.add_argument("--session", dest="session_dir", type=str, required=True, help="Persistent session directory path.")
    p_run.add_argument("--freshness", choices=["current", "snapshot"], default="current")
    p_run.add_argument("--seed", type=int, default=20261206)
    p_run.add_argument("--no-h1-inject", action="store_true", help="Disable synthetic H^1 obstruction injection.")
    p_run.add_argument("--out", type=str, default=None, help="Optional path to write the vl.vllang-execution.v1 receipt JSON.")

    p_aud = sub.add_parser("audit", help="Verify SQLite recovery lineage + FVJR journal + receipt integrity for a session dir or receipt JSON.")
    p_aud.add_argument("target", type=str, help="Session directory path or receipt JSON file path.")
    p_aud.add_argument("--freshness", choices=["current", "snapshot"], default="current")
    p_aud.add_argument("--node", action="store_true", help="Also cross-verify with node verifiers/audit.mjs and require bit-identical parity.")

    # Stage 17 Internet-as-Dataset Virtual Intelligence Subcommand (27 existing + 1 new = 28)
    p_ivi = sub.add_parser(
        "internet-vi",
        help="Observe revision-pinned Internet URLs under bounded RAM, optionally train with H^1 surgery, and query via EG2.",
    )
    p_ivi.add_argument(
        "--url",
        dest="urls",
        action="extend",
        nargs="+",
        default=None,
        help="Remote URL(s) to observe (repeatable or space-separated, <= 16; defaults to Kier73 public README corpus).",
    )
    p_ivi.add_argument(
        "--query",
        dest="queries",
        action="append",
        default=None,
        help="Associative retrieval query text (repeatable).",
    )
    p_ivi.add_argument("--train", action="store_true", help="Run online contrastive training + Stage 15 H^1 weight surgery.")
    p_ivi.add_argument("--revalidate", action="store_true", help="Run conditional If-None-Match revalidation pass (304 hits).")
    p_ivi.add_argument("--max-local-bytes", type=int, default=65_536)
    p_ivi.add_argument("--max-bytes-per-url", type=int, default=16_384)
    p_ivi.add_argument("--top-k", type=int, default=5)
    p_ivi.add_argument("--session-id", type=str, default=None)
    p_ivi.add_argument("--allow-host", action="append", default=None, help="Explicit allowlisted hostname (repeatable).")
    p_ivi.add_argument("--allow-loopback", action="store_true", help="Allow loopback HTTP URLs (127.0.0.1/localhost/::1).")
    p_ivi.add_argument("--allow-drive-download", action="store_true", help="Permit one-time Drive read-only download of EG2 tokenizer.model.")
    p_ivi.add_argument("--force-byte-fallback", action="store_true", help="Force deterministic byte-level tokenizer fallback.")
    p_ivi.add_argument("--seed", type=int, default=1701)
    p_ivi.add_argument("--out", type=str, default=None, help="Optional path to write the vl.internet-vi.v1 receipt JSON.")
    p_ivi.add_argument("--daemon-url", type=str, default=None, help="Optional running VL-Daemon URL (POST /v1/vi/internet).")
    p_ivi.add_argument(
        "--auth-token",
        type=str,
        default=None,
        help="Optional Bearer token for --daemon-url (falls back to VL_DAEMON_TOKEN).",
    )

    # Stage 18 Reproducible Empirical Benchmark Subcommand (28 existing + 1 new = 29)
    p_bench = sub.add_parser(
        "bench",
        help="Run the live empirical benchmark suite and emit a canonical zero-float vl.benchmark-scorecard.v1 receipt.",
    )
    p_bench.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional path to write the canonical vl.benchmark-scorecard.v1 receipt JSON.",
    )
    p_bench.add_argument(
        "--markdown",
        action="store_true",
        help="Print the formatted Markdown benchmark scorecard table instead of JSON.",
    )
    p_bench.add_argument(
        "--scorecard-id",
        type=str,
        default=None,
        help="Optional explicit scorecard_id.",
    )

    # Continuous Hardware-Agnostic OS Bootstrap & Post-Bootstrap NL Plane (29 existing + 2 new = 31)
    p_boot = sub.add_parser(
        "boot",
        help="Bootstrap The Virtual Layer OS (probe nuclei, mount durable memory, start daemon/fleet/mesh/chat).",
    )
    p_boot.add_argument("--data-dir", type=str, default=default_data_dir)
    p_boot.add_argument("--host", type=str, default="127.0.0.1")
    p_boot.add_argument("--port", type=int, default=7331)
    p_boot.add_argument(
        "--auth-token",
        type=str,
        default=None,
        help="Optional Bearer token (falls back to VL_DAEMON_TOKEN). Required for non-loopback --host.",
    )
    p_boot.add_argument("--max-local-bytes", type=int, default=262_144)
    p_boot.add_argument(
        "--fleet-tick-ms",
        type=int,
        default=0,
        help="Optional background ContinuousFleetEngine tick interval in ms (0 disables auto-tick).",
    )
    p_boot.add_argument(
        "--once",
        action="store_true",
        help="Boot, emit verified vl.bootstrap-manifest.v1 JSON, and shut down cleanly without blocking.",
    )

    p_chat = sub.add_parser(
        "chat",
        help="Interact with the post-bootstrap Natural-Language Conversation plane (standalone or via --daemon-url).",
    )
    p_chat.add_argument("prompt", nargs="?", default=None, help="Single NL utterance to execute (omit with --history or --interactive).")
    p_chat.add_argument("--session", dest="session_id", type=str, default="default")
    p_chat.add_argument("--data-dir", type=str, default=default_data_dir)
    p_chat.add_argument("--daemon-url", type=str, default=None, help="Optional running VL-Daemon URL (POST /v1/chat).")
    p_chat.add_argument(
        "--auth-token",
        type=str,
        default=None,
        help="Optional Bearer token for --daemon-url (falls back to VL_DAEMON_TOKEN).",
    )
    p_chat.add_argument("--history", action="store_true", help="Show persistent conversation ledger history for --session.")
    p_chat.add_argument("--limit", type=int, default=20, help="Maximum history turns to show.")
    p_chat.add_argument("--interactive", action="store_true", help="Run an interactive post-bootstrap NL REPL.")

    p_pslm = sub.add_parser(
        "pslm",
        help="Machine-readable In-Motion PSLM agent interface (schema|exec|forage|query|bench|audit).",
    )
    p_pslm.add_argument("action", choices=("schema", "exec", "forage", "query", "bench", "audit"))
    p_pslm.add_argument("--program", type=str, default=None, help="Path to vl.pslm-agent-program.v1 JSON file (or '-' for stdin).")
    p_pslm.add_argument("--dsl", type=str, default=None, help="Path to .vl-pslm DSL file (or '-' for stdin).")
    p_pslm.add_argument("--seed", action="append", default=[], help="Seed URL for forage (repeatable).")
    p_pslm.add_argument("--allow-host", action="append", default=[], help="Allowlisted host for live foraging (repeatable).")
    p_pslm.add_argument("--allow-loopback", action="store_true", help="Permit loopback HTTP observation.")
    p_pslm.add_argument("--query", type=str, default="", help="Target epistemic foraging query.")
    p_pslm.add_argument("--max-pages", type=int, default=8, help="Maximum pages to fetch during foraging.")
    p_pslm.add_argument("--max-local-bytes", type=int, default=65_536, help="Bounded RAM cap in bytes.")
    p_pslm.add_argument("--snapshot", type=str, default=None, help="Snapshot JSON path for query restore.")
    p_pslm.add_argument("--snapshot-out", type=str, default=None, help="Output path to save verified snapshot JSON.")
    p_pslm.add_argument("--triple", type=str, default=None, help="Comma-separated 'subject,relation,object' triple for query.")
    p_pslm.add_argument(
        "--receipt",
        type=str,
        default=None,
        help="Path to vl.pslm-motion.v1, vl.constraint-motion.v1, or vl.vllang-execution.v1 receipt JSON for audit.",
    )

    ns = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    cmd = ns.cmd or "status"

    if cmd == "status":
        _ensure_workspace_root()
        from adapters.linux_net import probe_linux_net_capabilities

        cuda_info: dict[str, Any] = {"available": False}
        try:
            from adapters.cuda import CUDA_BRIDGE

            cuda_info = CUDA_BRIDGE.device_info
        except (ImportError, OSError, RuntimeError):
            cuda_info = {"available": False}

        wasm_path = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
        _print_json(
            {
                "cuda": cuda_info,
                "linux_net": probe_linux_net_capabilities(),
                "native_vl_core_loaded": BRIDGE.is_native_loaded,
                "platform": sys.platform,
                "python_version": sys.version.split()[0],
                "wasm_built": wasm_path.is_file(),
                "wasm_bytes": wasm_path.stat().st_size if wasm_path.is_file() else 0,
            }
        )
        return 0

    if cmd == "verify":
        sig8 = verify_signal8_exhaustive()
        diff = verify_differential_backends()
        r_py = subprocess.run(
            [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--selftest"],
            check=True,
            capture_output=True,
            text=True,
        )
        out = {
            "audit_py": json.loads(r_py.stdout),
            "differential_backends_cases": diff["cases_checked"],
            "signal8_cases": sig8["total_cases"],
            "status": "PASS" if sig8["status"] == "PASS" and diff["status"] == "PASS" else "FAIL",
        }
        _print_json(out)
        return 0 if out["status"] == "PASS" else 1

    if cmd == "dogfood":
        res = dogfood_virtual_layer_workspace()
        _print_json(res)
        return 0 if res["status"] == "PASS" else 1

    if cmd == "navigate-ca":
        import numpy as np

        rng = np.random.default_rng(90)
        x0 = rng.integers(0, 2, ns.cells, dtype=np.uint8)
        y, rec = rule90_navigate(x0, ns.steps)
        lucas_ok = True
        submasks = 0
        if ns.steps.bit_count() <= 24:
            for c_idx in (0, ns.cells // 2, ns.cells - 1):
                bit, submasks = rule90_lucas_oracle_cell(x0, ns.steps, c_idx)
                lucas_ok = lucas_ok and (bit == int(y[c_idx]))
        putnam = causality_anf_profile(90, max_t=5)
        _print_json(
            {
                "bit_ops_iterate": float(rec.bit_ops_iterate),
                "bit_ops_navigate": rec.bit_ops_navigate,
                "cells": rec.cells,
                "lucas_oracle_exact": lucas_ok,
                "lucas_submasks": submasks,
                "nav_ms": round(rec.nav_seconds * 1e3, 3),
                "popcount": rec.popcount,
                "putnam_guard": putnam["decision"],
                "result_digest": rec.result_digest,
                "status": "PASS" if lucas_ok else "FAIL",
                "steps": str(rec.steps),
            }
        )
        return 0 if lucas_ok else 1

    if cmd == "rho-atlas":
        f_map, obs_mod = build_ckn_nonlinear_vm_map(reg_bits=ns.bits)
        atlas = RhoOrbitAtlas.build(f_map, observer_mask=obs_mod - 1)
        hits, nevers, mismatches = 0, 0, 0
        for s0 in range(0, min(atlas.n_states, 2000), 20):
            tgt = (s0 * 13 + 7) & (obs_mod - 1)
            t_hit = atlas.first_hit(s0, tgt)
            if t_hit is None:
                nevers += 1
            else:
                hits += 1
                if (atlas.forward(s0, t_hit) & (obs_mod - 1)) != tgt:
                    mismatches += 1
        _print_json(
            {
                "atlas": atlas.summary(),
                "inverse_hits": hits,
                "inverse_mismatches": mismatches,
                "inverse_proved_never": nevers,
                "sample_t_1e18_state0": atlas.forward(0, 10**18),
                "status": "PASS" if mismatches == 0 else "FAIL",
            }
        )
        return 0 if mismatches == 0 else 1

    if cmd == "symplectic":
        pat = tuple(int(tok.strip()) for tok in ns.pattern.split(",") if tok.strip())
        ground = SymplecticTransferGround(ns.p, pat)
        receipt = ground.receipt(ns.steps, source=ns.source)
        mat = ((receipt["matrix"][0][0], receipt["matrix"][0][1]), (receipt["matrix"][1][0], receipt["matrix"][1][1]))
        inv_step = ground.find_operator_coordinate(mat)
        verified = verify_symplectic_receipt(receipt) and (inv_step is not None)
        _print_json(
            {
                "earliest_equivalent_step": inv_step,
                "period_bound": ground.operator_period_bound(),
                "receipt": receipt,
                "status": "PASS" if verified else "FAIL",
            }
        )
        return 0 if verified else 1

    if cmd == "discover":
        seq = [int(tok.strip()) for tok in ns.seq.split(",") if tok.strip()]
        law = certify_sequence_law(seq, declared_modulus=ns.mod)
        jumped = law.evaluate_step(ns.jump) if law.family != "tape" else None
        _print_json(
            {
                "epistemic_status": law.status.value,
                "family": law.family,
                "fingerprint": law.fingerprint,
                "horizon_step": ns.jump,
                "jumped_value": jumped,
                "params": dict(law.params),
                "rung": law.rung,
                "status": "PASS",
            }
        )
        return 0

    if cmd == "compile-fsm":
        _ensure_workspace_root()
        import numpy as np

        from adapters.intelligence import (
            compile_fsm_to_neural,
            eval_fsm_neural,
            widen_block_dyadic,
        )

        m_raw = MooreMachine(
            states=("s0", "s1", "s2", "s3"),
            actions=("a0", "a1"),
            transitions=((1, 2), (3, 0), (1, 2), (3, 0)),
            observations=("even", "odd", "even", "odd"),
        )
        q_res = minimize_moore_quotient(m_raw)
        net = compile_fsm_to_neural(q_res.quotient)
        all_exact = True
        for s in range(net.n_states):
            for a in range(net.n_actions):
                ns_idx, no_val = eval_fsm_neural(net, s, a)
                exp_s = q_res.quotient.transitions[s][a]
                if (ns_idx, no_val) != (exp_s, q_res.quotient.observations[exp_s]):
                    all_exact = False
        nw1, nb1, nw2, nb2 = widen_block_dyadic(net.w1, net.b1, net.w2, net.b2, 0)
        rng = np.random.default_rng(1)
        x_probe = rng.standard_normal((8, net.n_states + net.n_actions)).astype(np.float32)
        y0 = np.maximum(0.0, x_probe @ net.w1.T + net.b1) @ net.w2.T + net.b2
        y1 = np.maximum(0.0, x_probe @ nw1.T + nb1) @ nw2.T + nb2
        wide_exact = bool(np.array_equal(y0, y1))
        _print_json(
            {
                "capsule_digest": net.capsule_digest,
                "dyadic_widen_bit_exact": wide_exact,
                "hidden_neurons": int(net.w1.shape[0]),
                "quotient_states": net.n_states,
                "raw_states": len(m_raw.states),
                "register_bits": q_res.register_bits,
                "status": "PASS" if (all_exact and wide_exact) else "FAIL",
                "transitions_exact": all_exact,
            }
        )
        return 0 if (all_exact and wide_exact) else 1

    if cmd == "inspect-hf":
        _ensure_workspace_root()
        from adapters.intelligence import inspect_hf_layer0_live

        res = inspect_hf_layer0_live(repo_id=ns.repo, seq_len=ns.seq_len)
        _print_json(res)
        return 0 if res["status"] == "PASS" else 1

    if cmd == "daemon":
        from vl.daemon import VLDaemonHTTPServer, VLDaemonRuntime

        auth_token = _resolve_auth_token(ns.auth_token)
        rt = VLDaemonRuntime(
            ns.data_dir,
            allow_internet_vi_loopback=bool(ns.allow_internet_vi_loopback),
        )
        srv = VLDaemonHTTPServer(rt, host=ns.host, port=ns.port, auth_token=auth_token)
        listen_url = srv.bind()
        print(
            json.dumps(
                {
                    "auth_enabled": srv.auth_token is not None,
                    "data_dir": str(rt.data_dir),
                    "listen": listen_url,
                    "status": "LISTENING",
                },
                sort_keys=True,
            ),
            flush=True,
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.stop()
        return 0

    if cmd == "mcp":
        from vl.daemon import VLDaemonClient, VLDaemonRuntime
        from vl.mcp_server import VLMcpServer

        auth_token = _resolve_auth_token(ns.auth_token)
        backend: Any = (
            VLDaemonClient(ns.daemon_url, auth_token=auth_token)
            if ns.daemon_url
            else VLDaemonRuntime(ns.data_dir)
        )
        return VLMcpServer(backend).serve_stdio()

    if cmd == "route":
        from vl.daemon import VLDaemonClient, VLDaemonRuntime

        if ns.task_file:
            req_obj = json.loads(Path(ns.task_file).read_text(encoding="utf-8"))
        elif ns.task_json:
            req_obj = json.loads(ns.task_json)
        else:
            raise SystemExit("vl route requires --json <str> or --file <path>.")
        auth_token = _resolve_auth_token(ns.auth_token)
        if ns.daemon_url:
            res = VLDaemonClient(ns.daemon_url, auth_token=auth_token).route_task(req_obj)
        else:
            res = VLDaemonRuntime(ns.data_dir).route_task(req_obj)
        _print_json(res)
        return 0 if res.get("hypervisor_decision") == "ALLOW" else 1

    if cmd == "infer":
        _ensure_workspace_root()
        from adapters.intelligence.inference import run_model_inference_live
        from vl.store import DiskPageSpace

        ps = DiskPageSpace(Path(ns.data_dir) / "pagespace")
        res = run_model_inference_live(
            repo_id=ns.repo,
            prompt=ns.prompt,
            max_new_tokens=ns.max_new_tokens,
            max_layers=ns.max_layers,
            use_cuda=not ns.no_cuda,
            adaptive_precision=not ns.no_adaptive,
            early_exit=ns.early_exit,
            page_space=ps,
            mode="dense",
        )
        _print_json(res)
        return 0 if res["status"] == "PASS" else 1

    if cmd == "infer-moe":
        _ensure_workspace_root()
        from adapters.intelligence.inference import run_model_inference_live
        from vl.store import DiskPageSpace

        ps = DiskPageSpace(Path(ns.data_dir) / "pagespace")
        res = run_model_inference_live(
            repo_id=ns.repo,
            prompt=ns.prompt,
            max_layers=ns.layers,
            use_cuda=not ns.no_cuda,
            page_space=ps,
            mode="moe",
        )
        _print_json(res)
        return 0 if res["status"] == "PASS" else 1

    if cmd == "observe":
        from vl.perception import inspect_raw_artifact

        if ns.obs_file:
            raw_data: bytes | str = Path(ns.obs_file).read_bytes()
            src = ns.obs_file
        elif ns.obs_text is not None:
            raw_data = ns.obs_text
            src = "cli:inline"
        else:
            raise SystemExit("vl observe requires --file <path> or --text <str>.")
        res = inspect_raw_artifact(
            raw_data, source=src, modality=ns.modality, dimension=ns.dim, top_k=ns.top_k
        )
        _print_json(res)
        return 0

    if cmd == "inspect-model":
        _ensure_workspace_root()
        from vl.daemon import VLDaemonRuntime

        rt = VLDaemonRuntime(ns.data_dir)
        res = rt.inspect_model(
            {"fast": ns.fast, "repo_id": ns.repo, "revision": ns.revision, "vram_gb": ns.vram_gb}
        )
        _print_json(res)
        return 0 if res["status"] == "PASS" else 1

    if cmd == "synthesize-model":
        _ensure_workspace_root()
        from vl.daemon import VLDaemonRuntime

        rt = VLDaemonRuntime(ns.data_dir)
        res = rt.synthesize_procedural(
            {
                "hidden_size": ns.hidden_size,
                "max_new_tokens": ns.max_new_tokens,
                "model_id": ns.model_id,
                "n_layers": ns.layers,
                "prompt": ns.prompt,
                "rank": ns.rank,
                "seed": ns.seed,
                "use_mhc": ns.mhc,
            }
        )
        _print_json(res)
        return 0 if res["status"] == "PASS" else 1

    if cmd == "navigate-raw":
        _ensure_workspace_root()
        import base64

        from vl.daemon import VLDaemonRuntime

        rt = VLDaemonRuntime(ns.data_dir)
        req: dict[str, Any] = {
            "approved_hosts": ns.allow_host if ns.allow_host else ["127.0.0.1", "localhost"],
            "intention_tag": ns.intent,
            "max_steps": ns.max_steps,
        }
        if ns.url:
            req["url"] = ns.url
        elif ns.nav_file:
            req["data_b64"] = base64.b64encode(Path(ns.nav_file).read_bytes()).decode("ascii")
        elif ns.text is not None:
            req["text"] = ns.text
        else:
            raise SystemExit("vl navigate-raw requires --url, --file, or --text.")
        res = rt.navigate_raw(req)
        _print_json(res)
        return 0 if res["status"] == "PASS" else 1

    if cmd == "capsule":
        from vl.capsule import KeyStateCapsule, verify_cross_interpreter_parity

        if ns.substrate == "lcg_mod":
            cap = KeyStateCapsule.from_lcg(
                capsule_id="cli.lcg",
                a=1103515245,
                c=12345,
                modulus=1 << 31,
                x0=42,
                origin=100,
                stride=2,
                tick=140,
            )
        else:
            cap = KeyStateCapsule.from_cubic_shear(
                capsule_id="cli.shear", x0=0x12345678, k=0x00070000
            )
        res = verify_cross_interpreter_parity(cap, ns.steps, include_wasm=not ns.no_wasm)
        _print_json(res)
        return 0 if res["bit_identical"] else 1

    if cmd == "stream-bench":
        from vl.stream_vision import benchmark_streaming_vision

        res = benchmark_streaming_vision(
            total_mb=ns.mb, window_size=ns.window, max_local_bytes=ns.max_local_bytes
        )
        _print_json(res)
        return 0 if res["parity_exact"] else 1

    if cmd == "path-compute":
        _ensure_workspace_root()
        from vl.ir import VLRouter

        router = VLRouter()
        if ns.kernel:
            hops = [
                {"hop_id": "kernel-cbpf", "stage": {"op": "kernel_cbpf_byte_add", "a": 137, "b": 89}},
                {"hop_id": "kernel-udp", "stage": {"op": "kernel_udp_decimation", "a": 5, "c": 7, "modulus": 97, "x0": 3}},
                {"hop_id": "kernel-l3-netns", "stage": {"op": "kernel_l3_ttl_hop", "sent_ttl": 47}},
            ]
        else:
            hops = [
                {
                    "hop_id": "hop-flash-0",
                    "stage": {"op": "flash_stream_reduce", "scores": [1.0, 2.0], "values": [[1.0, 0.0], [0.0, 2.0]]},
                },
                {
                    "hop_id": "hop-flash-1",
                    "stage": {"op": "flash_stream_reduce", "scores": [3.0], "values": [[4.0, 4.0]]},
                },
            ]
        rcpt = router.route({"kind": "path_compute", "payload": {"hops": hops, "pipeline_id": "cli.path-compute"}})
        _print_json(rcpt.to_dict())
        return 0 if rcpt.hypervisor_decision == "ALLOW" else 1

    if cmd == "pure-vl-demo":
        from vl.pure_vl import run_pure_vl_multi_substrate_showcase

        res = run_pure_vl_multi_substrate_showcase(
            max_local_bytes=ns.max_local_bytes,
            include_wasm=not ns.no_wasm,
            stream_bench_mb=ns.bench_mb,
        )
        _print_json(res)
        return 0 if res["status"] == "PASS" else 1

    if cmd == "session":
        _ensure_workspace_root()
        from vl.authority import AuthorityRefusedError
        from vl.session import VLWorkbenchSession

        try:
            if ns.action == "open":
                with VLWorkbenchSession.open(
                    ns.session_dir,
                    session_id=ns.session_id,
                    freshness_policy=ns.freshness,
                ) as sess:
                    _print_json({"action": "open", "status": "PASS", **sess.status()})
                return 0
            if ns.action == "status":
                with VLWorkbenchSession.open(
                    ns.session_dir,
                    freshness_policy=ns.freshness,
                ) as sess:
                    _print_json({"action": "status", "status": "PASS", **sess.status()})
                return 0
            if ns.action == "checkpoint":
                with VLWorkbenchSession.open(
                    ns.session_dir,
                    freshness_policy=ns.freshness,
                ) as sess:
                    cp = sess.checkpoint()
                    _print_json({"action": "checkpoint", "session_id": sess.session_id, "status": "PASS", **cp})
                return 0
            if ns.action == "resume":
                with VLWorkbenchSession.resume(
                    ns.session_dir,
                    freshness_policy=ns.freshness,
                ) as sess:
                    lin = sess.verify_lineage()
                    _print_json({"action": "resume", "lineage": lin, "status": "PASS", **sess.status()})
                return 0
            if ns.action == "gc":
                with VLWorkbenchSession.open(
                    ns.session_dir,
                    freshness_policy=ns.freshness,
                ) as sess:
                    rep = sess.gc(
                        dry_run=not ns.apply,
                        catalog_complete=bool(ns.apply),
                        caller_asserts_quiescent=bool(ns.apply),
                    )
                    _print_json({"action": "gc", "gc": rep, "session_id": sess.session_id, "status": "PASS"})
                return 0
        except (AuthorityRefusedError, ValueError, OSError, KeyError) as exc:
            _print_json(
                {
                    "action": ns.action,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "refused": True,
                    "status": "REFUSED",
                }
            )
            print(f"vl session {ns.action} refused: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001
            _print_json(
                {
                    "action": ns.action,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "refused": True,
                    "status": "REFUSED",
                }
            )
            print(f"vl session {ns.action} failed: {exc}", file=sys.stderr)
            return 1

    if cmd == "mount":
        _ensure_workspace_root()
        from vl.authority import AuthorityRefusedError
        from vl.session import VLWorkbenchSession

        try:
            with VLWorkbenchSession.open(ns.session_dir) as sess:
                handle = sess.mount_handle(
                    ns.target,
                    handle_id=ns.name,
                    allowed_hosts=ns.allow_host,
                    max_bytes=ns.max_bytes,
                    retain=bool(ns.retain),
                )
                _print_json(
                    {
                        "descriptor": handle.to_descriptor(),
                        "handle_id": handle.handle_id,
                        "pin_digest": handle.pin_digest,
                        "session_id": sess.session_id,
                        "session_receipt": sess.emit_receipt(),
                        "status": "PASS",
                    }
                )
            return 0
        except (AuthorityRefusedError, ValueError, OSError, KeyError) as exc:
            _print_json(
                {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "refused": True,
                    "status": "REFUSED",
                    "target": ns.target,
                }
            )
            print(f"vl mount refused: {exc}", file=sys.stderr)
            return 1

    if cmd == "solve":
        _ensure_workspace_root()
        from vl.authority import AuthorityRefusedError
        from vl.daemon import workbench_solve_in_session
        from vl.session import VLWorkbenchSession

        try:
            with VLWorkbenchSession.open(ns.session_dir, freshness_policy=ns.freshness) as sess:
                res = workbench_solve_in_session(
                    sess,
                    ns.target,
                    kind=ns.kind,
                    rank_budget=ns.rank_budget,
                    max_exact_qubits=ns.max_exact_qubits,
                )
                if ns.out:
                    Path(ns.out).write_text(
                        json.dumps(res["receipt"], indent=2, sort_keys=True, allow_nan=False) + "\n",
                        encoding="utf-8",
                    )
                _print_json(res)
            return 0
        except (AuthorityRefusedError, ValueError, OSError, KeyError) as exc:
            _print_json(
                {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "refused": True,
                    "status": "REFUSED",
                    "target": ns.target,
                }
            )
            print(f"vl solve refused: {exc}", file=sys.stderr)
            return 1

    if cmd == "run":
        _ensure_workspace_root()
        from vl.authority import AuthorityRefusedError
        from vl.daemon import MAX_VLLANG_SOURCE_BYTES
        from vl.session import VLWorkbenchSession
        from vl.vl_lang import VLLangRuntime, verify_vllang_receipt

        try:
            prog_path = Path(ns.program)
            if not prog_path.is_file():
                raise ValueError(f"VL-Lang program file not found: {prog_path}")
            source = prog_path.read_text(encoding="utf-8")
            if len(source.encode("utf-8")) > MAX_VLLANG_SOURCE_BYTES:
                raise ValueError(f"VL-Lang source exceeds {MAX_VLLANG_SOURCE_BYTES} byte cap.")
            with VLWorkbenchSession.open(ns.session_dir, freshness_policy=ns.freshness) as sess:
                rt = VLLangRuntime()
                exec_res = rt.execute_source(
                    source,
                    options={
                        "inject_h1_obstruction": not ns.no_h1_inject,
                        "seed": ns.seed,
                        "session": sess,
                    },
                )
                verify_vllang_receipt(exec_res.receipt)
                if ns.out:
                    Path(ns.out).write_text(
                        json.dumps(exec_res.receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
                        encoding="utf-8",
                    )
                _print_json(
                    {
                        "artifacts": exec_res.artifacts,
                        "program": str(prog_path.resolve()),
                        "receipt": exec_res.receipt,
                        "session_id": sess.session_id,
                        "session_receipt": sess.emit_receipt(),
                        "status": "PASS",
                    }
                )
            return 0
        except (AuthorityRefusedError, ValueError, OSError, KeyError) as exc:
            _print_json(
                {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "program": ns.program,
                    "refused": True,
                    "status": "REFUSED",
                }
            )
            print(f"vl run refused: {exc}", file=sys.stderr)
            return 1

    if cmd == "audit":
        _ensure_workspace_root()
        import tempfile

        target_path = Path(ns.target)
        audit_py = WORKSPACE_ROOT / "verifiers" / "audit.py"
        audit_mjs = WORKSPACE_ROOT / "verifiers" / "audit.mjs"

        def _run_standalone_auditors(bundle_file: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
            r_py = subprocess.run(
                [sys.executable, str(audit_py), "--bundle", str(bundle_file)],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if r_py.returncode != 0:
                raise ValueError(f"audit.py failed: {(r_py.stderr or r_py.stdout).strip()}")
            py_obj = json.loads(r_py.stdout)
            js_obj: dict[str, Any] | None = None
            if ns.node:
                r_js = subprocess.run(
                    ["node", str(audit_mjs), "--bundle", str(bundle_file)],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if r_js.returncode != 0:
                    raise ValueError(f"audit.mjs failed: {(r_js.stderr or r_js.stdout).strip()}")
                js_obj = json.loads(r_js.stdout)
                if js_obj != py_obj:
                    raise ValueError("audit.py vs audit.mjs output parity mismatch.")
            return py_obj, js_obj

        try:
            if target_path.is_dir():
                from vl.handles import ensure_filevisor_importable
                from vl.session import (
                    VLWorkbenchSession,
                    verify_workbench_session_receipt,
                )

                ensure_filevisor_importable()
                from filevisor.journal import JournalReader

                paths = VLWorkbenchSession._paths(target_path.resolve())
                if not paths["meta"].is_file():
                    raise ValueError(f"Not a VLWorkbenchSession directory (missing meta.json): {target_path}")
                with JournalReader(paths["journal_dat"], paths["journal_idx"]) as reader:
                    journal_frames = reader.verify()
                with VLWorkbenchSession.open(target_path, freshness_policy=ns.freshness) as sess:
                    lin = sess.verify_lineage()
                    receipt = sess.emit_receipt()
                    ok_rec, rec_errs = verify_workbench_session_receipt(receipt)
                    if not ok_rec:
                        raise ValueError(f"Session receipt verification failed: {rec_errs}")
                with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
                    tf.write(json.dumps(receipt, sort_keys=True, allow_nan=False))
                    tmp_bundle = Path(tf.name)
                try:
                    py_out, js_out = _run_standalone_auditors(tmp_bundle)
                finally:
                    tmp_bundle.unlink(missing_ok=True)
                out_doc: dict[str, Any] = {
                    "audit_py": py_out,
                    "journal_frame_count": journal_frames,
                    "journal_verified": True,
                    "lineage": lin,
                    "receipt": receipt,
                    "session_dir": str(target_path.resolve()),
                    "status": "PASS",
                    "target_kind": "session_dir",
                }
                if js_out is not None:
                    out_doc["audit_mjs"] = js_out
                    out_doc["parity_exact"] = py_out == js_out
                _print_json(out_doc)
                return 0

            if target_path.is_file():
                py_out, js_out = _run_standalone_auditors(target_path.resolve())
                out_doc = {
                    "audit_py": py_out,
                    "bundle_path": str(target_path.resolve()),
                    "status": "PASS",
                    "target_kind": "receipt_json",
                }
                if js_out is not None:
                    out_doc["audit_mjs"] = js_out
                    out_doc["parity_exact"] = py_out == js_out
                _print_json(out_doc)
                return 0

            raise ValueError(f"Audit target does not exist: {target_path}")
        except Exception as exc:  # noqa: BLE001
            _print_json(
                {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "refused": True,
                    "status": "FAIL",
                    "target": ns.target,
                }
            )
            print(f"vl audit failed: {exc}", file=sys.stderr)
            return 1

    if cmd == "internet-vi":
        _ensure_workspace_root()
        from vl.authority import AuthorityRefusedError
        from vl.ir import MAX_INTERNET_VI_URLS

        try:
            if ns.daemon_url:
                from vl.daemon import VLDaemonClient

                urls = list(ns.urls) if ns.urls else None
                if not urls:
                    from adapters.intelligence.internet_vi import DEFAULT_KIER73_URLS

                    urls = list(DEFAULT_KIER73_URLS)
                if len(urls) > MAX_INTERNET_VI_URLS:
                    raise ValueError(f"urls count {len(urls)} exceeds maximum {MAX_INTERNET_VI_URLS}.")
                payload: dict[str, Any] = {
                    "allow_drive_download": bool(ns.allow_drive_download),
                    "force_byte_fallback": bool(ns.force_byte_fallback),
                    "max_bytes_per_url": int(ns.max_bytes_per_url),
                    "max_local_bytes": int(ns.max_local_bytes),
                    "revalidate": bool(ns.revalidate),
                    "seed": int(ns.seed),
                    "top_k": int(ns.top_k),
                    "train": bool(ns.train),
                    "urls": urls,
                }
                if ns.queries:
                    payload["queries"] = list(ns.queries)
                if ns.session_id:
                    payload["vi_session_id"] = ns.session_id
                if ns.allow_host:
                    payload["allowed_hosts"] = list(ns.allow_host)
                if ns.allow_loopback:
                    payload["allow_loopback"] = True
                auth_token = _resolve_auth_token(ns.auth_token)
                res = VLDaemonClient(ns.daemon_url, auth_token=auth_token).vi_internet(payload)
            else:
                from adapters.intelligence.internet_vi import (
                    DEFAULT_KIER73_URLS,
                    run_internet_vi_session,
                    verify_internet_vi_receipt,
                )

                urls = list(ns.urls) if ns.urls else list(DEFAULT_KIER73_URLS)
                if len(urls) > MAX_INTERNET_VI_URLS:
                    raise ValueError(f"urls count {len(urls)} exceeds maximum {MAX_INTERNET_VI_URLS}.")
                res = run_internet_vi_session(
                    urls=urls,
                    queries=list(ns.queries) if ns.queries else None,
                    train=bool(ns.train),
                    revalidate=bool(ns.revalidate),
                    max_local_bytes=int(ns.max_local_bytes),
                    max_bytes_per_url=int(ns.max_bytes_per_url),
                    allowed_hosts=list(ns.allow_host) if ns.allow_host else None,
                    allow_loopback=bool(ns.allow_loopback),
                    allow_private_dns_ips=False,
                    vi_session_id=ns.session_id,
                    allow_drive_download=bool(ns.allow_drive_download),
                    force_byte_fallback=bool(ns.force_byte_fallback),
                    top_k=int(ns.top_k),
                    seed=int(ns.seed),
                )
                ok, errs = verify_internet_vi_receipt(res["receipt"])
                if not ok:
                    raise AuthorityRefusedError(f"vl.internet-vi.v1 receipt verification failed: {errs}")
                res = {**res, "status": "PASS"}

            if ns.out:
                Path(ns.out).write_text(
                    json.dumps(res["receipt"], indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            _print_json(res)
            return 0
        except (AuthorityRefusedError, ValueError, OSError, KeyError) as exc:
            _print_json(
                {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "refused": True,
                    "status": "REFUSED",
                }
            )
            print(f"vl internet-vi refused: {exc}", file=sys.stderr)
            return 1

    if cmd == "bench":
        _ensure_workspace_root()
        from vl.bench import (
            format_scorecard_markdown,
            run_benchmark_suite,
            verify_benchmark_scorecard,
        )

        try:
            res = run_benchmark_suite(scorecard_id=ns.scorecard_id)
            ok, errs = verify_benchmark_scorecard(res["receipt"])
            if not ok:
                raise ValueError(f"vl.benchmark-scorecard.v1 self-verification failed: {errs}")
            if ns.out:
                out_path = Path(ns.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(
                    json.dumps(res["receipt"], indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            if ns.markdown:
                print(format_scorecard_markdown(res["receipt"], res.get("details")))
            else:
                _print_json(res)
            return 0 if res["receipt"]["all_checks_passed"] else 1
        except Exception as exc:  # noqa: BLE001
            _print_json(
                {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "refused": True,
                    "status": "FAIL",
                }
            )
            print(f"vl bench failed: {exc}", file=sys.stderr)
            return 1

    if cmd == "boot":
        _ensure_workspace_root()
        from vl.bootstrap import VirtualLayerBootstrap, verify_bootstrap_manifest

        auth_token = _resolve_auth_token(ns.auth_token)
        booter = VirtualLayerBootstrap(
            ns.data_dir,
            host=ns.host,
            port=int(ns.port),
            auth_token=auth_token,
            max_external_local_bytes=int(ns.max_local_bytes),
            start_http=not bool(ns.once),
            fleet_tick_interval_ms=int(ns.fleet_tick_ms),
        )
        try:
            res = booter.boot()
            ok, errs = verify_bootstrap_manifest(res["manifest"])
            if not ok:
                raise ValueError(f"vl.bootstrap-manifest.v1 verification failed: {errs}")
            _print_json(res)
            if ns.once:
                booter.shutdown()
                return 0
            try:
                import time as _time

                while True:
                    _time.sleep(0.5)
            except KeyboardInterrupt:
                booter.shutdown()
                return 0
        except Exception as exc:  # noqa: BLE001
            booter.shutdown()
            _print_json({"error": str(exc), "error_type": type(exc).__name__, "status": "FAIL"})
            print(f"vl boot failed: {exc}", file=sys.stderr)
            return 1

    if cmd == "chat":
        _ensure_workspace_root()
        from vl.daemon import VLDaemonClient, VLDaemonRuntime

        auth_token = _resolve_auth_token(ns.auth_token)
        try:
            if ns.daemon_url:
                client = VLDaemonClient(ns.daemon_url, auth_token=auth_token)
                if ns.history:
                    _print_json(client.chat_history(session_id=ns.session_id, limit=int(ns.limit)))
                    return 0
                if ns.interactive:
                    while True:
                        try:
                            line = input("vl> ").strip()
                        except EOFError:
                            break
                        if not line or line.lower() in ("exit", "quit"):
                            break
                        out = client.chat(line, session_id=ns.session_id)
                        print(f"[{out['epistemic_status']}] {out['response']}")
                    return 0
                if not ns.prompt:
                    raise ValueError("Provide a prompt, --history, or --interactive.")
                _print_json(client.chat(ns.prompt, session_id=ns.session_id))
                return 0

            rt = VLDaemonRuntime(ns.data_dir)
            if ns.history:
                _print_json(rt.chat_history(session_id=ns.session_id, limit=int(ns.limit)))
                return 0
            if ns.interactive:
                while True:
                    try:
                        line = input("vl> ").strip()
                    except EOFError:
                        break
                    if not line or line.lower() in ("exit", "quit"):
                        break
                    out = rt.chat({"prompt": line, "session_id": ns.session_id})
                    print(f"[{out['epistemic_status']}] {out['response']}")
                return 0
            if not ns.prompt:
                raise ValueError("Provide a prompt, --history, or --interactive.")
            _print_json(rt.chat({"prompt": ns.prompt, "session_id": ns.session_id}))
            return 0
        except Exception as exc:  # noqa: BLE001
            _print_json({"error": str(exc), "error_type": type(exc).__name__, "status": "FAIL"})
            print(f"vl chat failed: {exc}", file=sys.stderr)
            return 1

    if cmd == "pslm":
        _ensure_workspace_root()
        from adapters.intelligence.pslm_agent_ir import (
            PSLM_AGENT_PROGRAM_SCHEMA,
            PSLMAgentExecutor,
            get_pslm_agent_schema,
        )
        from adapters.intelligence.pslm_runtime import run_pslm_motion_benchmark
        from verifiers.audit import (
            audit_constraint_motion_receipt,
            audit_pslm_motion_receipt,
            audit_vllang_execution_receipt,
        )

        try:
            act = str(ns.action)
            if act == "schema":
                _print_json(get_pslm_agent_schema())
                return 0
            if act == "bench":
                _print_json(run_pslm_motion_benchmark())
                return 0
            if act == "audit":
                if not ns.receipt:
                    raise ValueError("--receipt is required for 'vl pslm audit'.")
                raw_rcpt = json.loads(Path(ns.receipt).read_text(encoding="utf-8"))
                schema = raw_rcpt.get("schema") if isinstance(raw_rcpt, dict) else None
                if schema == "vl.constraint-motion.v1":
                    _print_json(audit_constraint_motion_receipt(raw_rcpt))
                elif schema == "vl.vllang-execution.v1":
                    _print_json(audit_vllang_execution_receipt(raw_rcpt))
                else:
                    _print_json(audit_pslm_motion_receipt(raw_rcpt))
                return 0
            if act == "exec":
                ex = PSLMAgentExecutor()
                if ns.program:
                    raw_txt = sys.stdin.read() if ns.program == "-" else Path(ns.program).read_text(encoding="utf-8")
                    _print_json(ex.execute_program(json.loads(raw_txt)))
                    return 0
                if ns.dsl:
                    raw_txt = sys.stdin.read() if ns.dsl == "-" else Path(ns.dsl).read_text(encoding="utf-8")
                    _print_json(ex.execute_dsl(raw_txt))
                    return 0
                raise ValueError("Provide --program <json|-> or --dsl <file|-> for 'vl pslm exec'.")
            if act == "forage":
                if not ns.seed:
                    raise ValueError("Provide at least one --seed URL for 'vl pslm forage'.")
                ops: list[dict[str, Any]] = [
                    {
                        "op": "pslm.init",
                        "max_local_bytes": int(ns.max_local_bytes),
                        "allow_loopback": bool(ns.allow_loopback),
                        "allowed_hosts": list(ns.allow_host) if ns.allow_host else None,
                    },
                    {
                        "op": "pslm.forage",
                        "seed_urls": list(ns.seed),
                        "target_query": str(ns.query),
                        "max_pages": int(ns.max_pages),
                    },
                ]
                if ns.snapshot_out:
                    ops.append({"op": "pslm.snapshot", "path": str(ns.snapshot_out)})
                ops.append({"op": "pslm.emit_receipt", "status": "OK"})
                _print_json(PSLMAgentExecutor().execute_program({"schema": PSLM_AGENT_PROGRAM_SCHEMA, "ops": ops}))
                return 0
            if act == "query":
                if not ns.snapshot or not ns.triple:
                    raise ValueError("Provide both --snapshot <path> and --triple 's,r,o' for 'vl pslm query'.")
                parts = [p.strip() for p in str(ns.triple).split(",")]
                if len(parts) != 3:
                    raise ValueError("--triple must have exactly 3 comma-separated fields: subject,relation,object.")
                prog = {
                    "schema": PSLM_AGENT_PROGRAM_SCHEMA,
                    "ops": [
                        {"op": "pslm.restore", "path": str(ns.snapshot)},
                        {"op": "pslm.query_k3", "subject": parts[0], "relation": parts[1], "object": parts[2]},
                        {"op": "pslm.realize", "subject": parts[0], "relation": parts[1], "object": parts[2]},
                        {"op": "pslm.emit_receipt", "status": "OK"},
                    ],
                }
                _print_json(PSLMAgentExecutor().execute_program(prog))
                return 0
            raise ValueError(f"Unsupported pslm action {act!r}.")
        except Exception as exc:  # noqa: BLE001
            _print_json({"error": str(exc), "error_type": type(exc).__name__, "status": "FAIL"})
            return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
