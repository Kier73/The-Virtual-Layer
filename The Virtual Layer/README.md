# The Virtual Layer

The Virtual Layer (`v0.18.0`) implements the flagship multi-language runtime, capability conformance validator, algebraic/neural lifter, and dual zero-import auditor for the Virtual Layer Environment (VL-E).
It maps raw byte streams, HTTP byte ranges, instruction blocks, CNF/algebraic constraints, and external model shards to deterministic receipts and Key State Capsules across Python, Rust (`vl-core`), zero-import WebAssembly (`vl-wasm`), C11, and Verilog-2001 RTL.

| Field | Value |
| --- | --- |
| **Ecosystem role** | Flagship integration runtime, dual zero-import auditor, and capability conformance validator (`Kier73/The-Virtual-Layer`). |
| **Status** | Verified on core/Phase-0/Phase-6/Phase-9/PSLM/Stage 29-32/conformance suites (`148 passed`), Rust workspace (`30 passed`), and dual auditors (`stage30_checks = 51`); 3 legacy test items tracked in `docs/STATUS.md`. |
| **Runtime** | Python >= 3.11 (zero mandatory dependencies), Rust (`vl-core`, `vl-wasm`, `vl-cli`), Node.js >= 18 (`audit.mjs`, WASM harness); optional C11, CUDA, `iverilog`/`vvp`, QEMU, Playwright. |
| **Verification** | `python verifiers/audit.py --selftest`, `node verifiers/audit.mjs --selftest`, `cargo test --workspace`, and targeted/full pytest suites. |
| **Upstream / Downstream** | Consumes `FileVisor-main` (declared), `R-CPU-main`, `Structural-Vision-main`, `VL-Math`, `algosolve`; supplies `VL-64-main`, `Virtual-Ground-Interpreter-main`, `Virtual Layer Observer`, `V.I.P`, and root `VL-E`. |

## Implemented Behavior

- **Portable Key State Capsules (`vl.capsule`, `crates/vl-core`, `crates/vl-wasm`):** Steps `lcg_mod`, `cubic_shear_u32`, `affine_z32`, and `gf2_affine` capsules bit-identically across Python, Rust, and zero-import WASM (`44,870 B`, `0` imports).
- **External Range Memory and Path Compute (`vl.external_bus`, `vl.net_guard`):** Enforces post-DNS IP pinning and strict `max_local_bytes` budgets across file, `mmap`, HTTP `206 Range:`, authenticated TLS/mTLS daemon, and live stream mounts.
- **Persistent Control Plane and PSLM Agent-IR (`vl.daemon`, `vl.session`, `vl.fleet`, `vl.vl_lang`, `adapters/intelligence/pslm_agent_ir.py`):** Provides Bearer-authenticated HTTP endpoints, JSON-RPC 2.0 MCP tools, crash-safe `FileVisor`-backed sessions, `VL-Lang` execution, and PSLM constraint/RUP delegation to `vl.rup-verifier`.
- **Capability Conformance and Stabilizer-Rank Bridges (`vl.capability_conformance`, `vl.capability_entrypoints`):** Validates all workspace `vl.capability-envelope.v1` manifests alongside `In-Formation-Space-main` and wires live optional RUP obstruction checking into `vl.stabilizer-rank.f12`.
- **Zero-Import Dual Auditors (`verifiers/audit.py`, `verifiers/audit.mjs`):** Checks canonical JSON, raw-token float absence, SHA-256 domain digests, and receipt invariants bit-identically in Python and Node.js with zero imports from `vl`.

## Scope and Non-Claims

- Local test passes and auditor checks do not attest third-party network hosts, remote model serving endpoints, or unverified hardware environments.
- Algebraic fast-forwarding (`lcg_mod`, `affine_z32`, `gf2_affine`, Rule 90, Moore quotients) applies only to explicitly admitted structural families; unqualified inputs fail closed.
- Benchmark figures recorded in [docs/STATUS.md](docs/STATUS.md) and [BENCHMARK_CHECKLIST.md](BENCHMARK_CHECKLIST.md) apply only to their named scripts, input sizes, and cached-vs-computed conditions.
- Full-suite pytest currently tracks 3 pre-existing legacy items (`test_phase8_wedge_a_b.py:447`, `test_stage16_workbench.py:607`, `test_stage17_internet_vi.py:610`), documented in [../VL_E_2027_ADVANCEMENT_LOG.md](../VL_E_2027_ADVANCEMENT_LOG.md).

## Verification

Run these commands from `The Virtual Layer/`:

```bash
# 1. Dual zero-import auditors (observed: both PASS, stage30_checks = 51)
python verifiers/audit.py --selftest && node verifiers/audit.mjs --selftest

# 2. Zero-import WASM verifier (observed: PASS, imports = 0, wasm_bytes = 44870, 1000 random cases)
node verifiers/audit.mjs --verify-wasm web/vl_wasm.wasm

# 3. Rust workspace unit tests (observed: 30 passed: 26 vl_core + 4 vl_wasm, 0 failed)
cargo test --workspace

# 4. Core, Phase 0/6/9, PSLM, Stage 29-32, conformance, and compounding suites
# (observed: 148 passed, 0 failed)
python -m pytest -q \
  tests/test_phase0_core.py tests/test_phase0_abi_and_capstone_b1_b5.py \
  tests/test_phase6_continuous_dogfood.py tests/test_phase9_stage5_active_lifting.py \
  tests/test_pslm_core.py tests/test_pslm_runtime_and_audit.py \
  tests/test_pslm_agent_cli_and_vllang.py tests/test_pslm_capability_envelope.py \
  tests/test_pslm_mcp_daemon_and_frontiers.py \
  tests/test_stage29_external_frontier_v3_kernels.py tests/test_stage29_frontier_convergence.py \
  tests/test_stage30_paradigm_convergence.py tests/test_stage31_rust_stabilizer_rank.py \
  tests/test_stage32_capability_and_intention_runtime.py \
  tests/test_capability_conformance.py tests/test_compounding_meta_loop.py

# 5. CLI runtime probe (observed: exit 0, native_vl_core_loaded = true, wasm_built = true)
PYTHONPATH="python:." python -m vl status
```

## Architecture and Entrypoints

| Path | Responsibility | Primary Interface / Output |
| --- | --- | --- |
| `crates/vl-core/` | Zero-dependency Rust native nucleus (`cdylib` + `rlib`) | C-ABI kernels (SHA-256, LCG/shear/GF(2), FWHT, Sinkhorn, stabilizer-rank, `VLKC`, streaming vision) |
| `crates/vl-wasm/` | Import-free `wasm32-unknown-unknown` nucleus | `vl_wasm.wasm` (`44,870 B`, `0` imports) for browser and Node.js capsule/neural/RUP execution |
| `crates/vl-cli/` | Native Rust CLI binary | Selftest and GF(2) benchmark subcommands |
| `python/vl/` | Acyclic stdlib-only Python control plane | `vl` package (`__main__.py` CLI, `daemon.py`, `mcp_server.py`, `capability_conformance.py`, `vl_lang.py`) |
| `adapters/` | Substrate bridges (Linux net, RV32IM, SAT/BQP, intelligence, CUDA, G-CPU, RTL, FAB-16M, sibling repos) | Python adapter modules and capability entrypoints |
| `verifiers/` | Zero-import standalone auditors | `audit.py` and `audit.mjs` (`--selftest`, `--verify-wasm`, receipt audit JSON) |
| `web/` | Zero-dependency browser runtime, mesh worker, and Visual Workbench | `index.html`, `mesh_node.html`, `workbench.html`, `vl_browser_runtime.mjs`, `vl_wasm.wasm` |
| `capabilities/` | Sealed capability envelopes (`vl.intention-observer`, `vl.rup-verifier`, `vl.remote-proof-observer`, `vl.stabilizer-rank.f12`) | `vl.capability-envelope.v1` JSON manifests |
| `tests/` | Phase 0-15 and Stage 11-32 verification suites | `pytest` verification modules |

## Terminology

Selected terms from the canonical VL-E glossary ([docs/TERMINOLOGY.md](docs/TERMINOLOGY.md)):

| Virtual Layer Term | Standard Equivalent | Meaning in This Repo |
| --- | --- | --- |
| **Virtual Ground** | Versioned state-transition specification / abstract machine contract | Content-addressed tuple defining valid states, transitions, observers, invariants, and evidence (`vl.ground`). |
| **Key State Capsule (`VLKC`)** | Portable serialized state-transition closure / deterministic snapshot | Canonical JSON or compact binary record stepped bit-identically across Python, Rust, C11, and WASM (`vl.capsule`). |
| **External Space as Memory** | Out-of-core / range-addressed virtual memory | Bounded-RAM range mounts (`ExternalMemoryBus`) over files, `mmap`, HTTP `206`, and streams. |
| **RevisionPin** | Immutable version-and-content binding (strong ETag + SHA-256 + commit SHA) | Cryptographic version pin that fails closed on source drift (`vl.handles`, `SourcePinDriftError`). |
| **Path Compute** | In-transit / multi-hop streaming reduction pipeline | Multi-hop daemon/kernel reductions (`ActivePathComputeFabric`) emitting `vl.path-compute-receipt.v1`. |
| **Receiver Hypervisor** | Capability-based access control and write-ahead commit gate | Local commit gate (`vl.authority`) requiring certified grounds and hash-chained `EffectLedger` WAL entries. |
| **Fitted != Certified** | Empirical fit vs. verified invariant boundary | Rule blocking `FITTED` / `HYPOTHESIS` records from authoritative state until independently checked. |
| **Sheaf $H^1$ Obstruction** | Global consistency check / cycle-holonomy conflict detector | Exact rational cohomology check (`vl.sheaf`) detecting inconsistent local patches and triggering rank expansion or refusal. |
| **Zero-Float Purity** | Exact integer / rational / fixed-point determinism contract | Receipt rule (`contains_float == False`) enforced by raw-token checks in `audit.py` and `audit.mjs`. |
| **Zero-Import Standalone Auditor** | Independent stdlib verifier (`audit.py` / `audit.mjs`) | Python and Node.js auditors that verify receipts bit-identically with zero imports from `vl`. |

## Related Repositories

- Workspace Ecosystem Map: [../README.md](../README.md) (all 24 local repositories and 4 remote reference forks).
- Theory, Equations, and Pillars: [docs/THEORY.md](docs/THEORY.md) and [docs/TERMINOLOGY.md](docs/TERMINOLOGY.md).
- Milestone Ledger and CLI Reference: [docs/STATUS.md](docs/STATUS.md), [docs/PSLM_CROSS_REPO_INTEGRATION.md](docs/PSLM_CROSS_REPO_INTEGRATION.md), and [../VL_E_2027_ADVANCEMENT_LOG.md](../VL_E_2027_ADVANCEMENT_LOG.md).
- Declared capability peers: `FileVisor-main`, `In-Formation-Space-main`, `Navigable-Compute-main`, `VL-64-main`, `VL-Math`, `algosolve`, `R-CPU-main`, `Structural-Vision-main`, `Virtual Layer Observer`, and `V.I.P`.
