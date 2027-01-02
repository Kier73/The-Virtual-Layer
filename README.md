# The Virtual Layer Environment (VL-E)

The Virtual Layer Environment (VL-E) organizes 24 local repositories that implement verifiable state-space interpreters, zero-float standalone auditors, range-addressed external memory buses, algebraic/combinatorial solvers, and formal Lean 4 proofs.
These repositories map raw byte streams, remote HTTP byte ranges, instruction blocks, CNF/algebraic problems, and neural checkpoints to deterministic zero-float receipts across Python, Rust, C11, zero-import WebAssembly, Verilog-2001 RTL, and Lean 4.

| Field | Value |
| --- | --- |
| **Ecosystem role** | Workspace root and flagship integration repository (`Kier73/The-Virtual-Layer`). |
| **Status** | Active 24-repository workspace; dual-validator capability conformance passes across all 47 admitted manifests (`wcc_count = 1`, `edge_count = 60`, `quarantined = 0`, `unresolved = 0`). |
| **Runtime** | Python >= 3.11, Rust (`vl-core`, `vl-wasm`, `vl-cli`), Node.js >= 18, C11, Lean 4.36.0 (per-repo toolchains). |
| **Verification** | Workspace capability conformance audit, dual zero-import auditors (`audit.py`/`audit.mjs`), Rust workspace tests, and per-repo test suites. |
| **Capability Graph** | 24 local repositories plus 4 uncloned remote reference forks (28 peers total). |

## Ecosystem Map (24 Local Repositories by Layer)

| Layer | Repo | Scaffold | Primary Responsibility | Runtime | Exact Verification Command (repo-root relative) |
| --- | --- | --- | --- | --- | --- |
| Layer 0 | `VL-Math` | V1 | Lean 4.36.0 formalization of affine certificates, routing, and continuity | Lean 4.36.0 (`lake`), Python >= 3.11 | `lake build && python -m pytest -q` |
| Layer 0 | `SAVCE` | V1 | Zero-float fixed-point/sheaf verification laws and dual auditors | Python >= 3.10, Node.js >= 18, C11 | `python -m pytest -q && python verifiers/audit_savce_receipts.py && node verifiers/audit_savce_receipts.mjs` |
| Layer 0 | `P-NP-main` | V3 | Proof-emitting SAT/2-SAT/GF(2) cascade adapters and complexity lab | Python >= 3.10, Node.js >= 22 | `python -m pytest adapters -q && node experiments/fourier_observers.js` |
| Layer 1 | `FileVisor-main` | V1 | Range-addressed HTTP/file virtual I/O, CAS writeback, and crash-safe journals | Python >= 3.11 | `python -m pytest -q` |
| Layer 1 | `R-CPU-main` | V2 | Physical-signal IQ/acoustic phase observations and Rayleigh-ball guards | Python >= 3.10 | `python -m pytest -q` |
| Layer 1 | `I_star` | V1 | Binary icosahedral ($2I$) ALU, holonomy seals, and receipt auditor | Python >= 3.10, C11, Verilog RTL | `python -m unittest discover -s tests -v && python istar-subos/audit_istar.py` |
| Layer 1 | `vDNA-Lang` | V2 | Quaternary $\mathrm{GF}(2^8)$ language, 0-import WASM, and dual auditors | Python >= 3.10, Node.js >= 18, C11 | `python -m unittest discover -s tests -v && python vdna_stage4/vdna_audit.py vdna_stage4/stage4_certification_receipt.json` |
| Layer 2 | `The Virtual Layer` | V1 | Flagship runtime, Rust/WASM nucleus, PSLM Agent-IR, and dual auditors | Python >= 3.11, Rust, Node.js >= 18 | `python verifiers/audit.py --selftest && node verifiers/audit.mjs --selftest && cargo test --workspace` |
| Layer 2 | `E-CPU-main` | V1 | Byzantine DAG fabric, observer-host paths, and federated ground continuity | Python >= 3.11 | `python -m pytest tests/test_byzantine_dag_fabric.py tests/test_public_surface.py -q` |
| Layer 2 | `VL-K-main` | V2 | Compact C11/WASM kernel, RV32IM/COW runtime, and ground history tests | C11, WASM, Python 3, Node.js >= 18 | `python -m pytest compat/unkernel/ground_history_test.py -q` (Linux: `make test`) |
| Layer 2 | `VL-64-main` | V2 | 64 KiB stdlib runtime (`vld64`) and `< 4 KiB` RUP/LRAT verifier | Python >= 3.11 | `PYTHONPATH=src python -m vld64 verify` (isolated Py 3.13 venv: `python -m pytest -q`) |
| Layer 2 | `Virtual-Ground-Interpreter-main` | V2 | Executable finite Grounds, Belnap-4 proof ground, and Signal8 phasors | Python >= 3.10 | `PYTHONPATH=virtual_ground_interpreter python -m unittest discover -s virtual_ground_interpreter/tests -q && PYTHONPATH=virtual_ground_interpreter python -m vgi verify` |
| Layer 2 | `Virtual-Layer-Dynamics-main` | V2 | Virtual Ground dynamics (`vld`), e-graph silicon optimizer, and Rust crate | Python >= 3.11, Rust | `python -m pytest -q && cargo test --manifest-path crates/vld_native/Cargo.toml` |
| Layer 3 | `Structural-Vision-main` | V2 | Modality-agnostic structural memory, active observer, and FileVisor bridge | Python >= 3.11 | `python -m pytest -q` |
| Layer 3 | `Virtual Layer Observer` | V3 | Zero-float observe-read-translate-explore pipeline and spanning-forest $H^1$ | Python >= 3.10 | `python -m pytest tests -q && python vl_observer/cli.py audit-ast && python vl_observer/cli.py run-ci` |
| Layer 3 | `Intelligent-Emulation-main` | V2 | Adaptive interpreter synthesis and read-only cross-repo evidence adapters | Python >= 3.10 | `python -m pytest -q && python -m compileall -q intelligent_emulation` |
| Layer 3 | `temp-main` | V3 | Observation-to-verified-silicon pipeline and multi-repo bridge workbench | Python >= 3.10, optional `iverilog` | `python -m pytest tests/test_observation_to_silicon.py -q` |
| Layer 4 | `algosolve` | V1 | C11+OpenMP SAT/CSP/LRAT proof factory and cubic/circuit solvers | C11 + OpenMP, Python >= 3.10 | `python -m pytest tests/ -q && python algosolve_cli.py selftest` |
| Layer 4 | `Navigable-Compute-main` | V2 | Intention-first GF(2) byte processor, NCR-001..024 quotients, and CNF emitter | Python >= 3.10 | `python -m pytest tests -q` |
| Layer 4 | `In-Formation-Space-main` | V2 | Synaptic Bus capability-exchange hub and Wall-1 affine-hull ER-LRAT prover | Python >= 3.11 | `python -m pytest ifs_verify -q` |
| Layer 5 | `VLD Genomic-Algebra` | V1 | Sealed `.gtn` quantized neural weight container, FWHT-256, and dual auditors | Python >= 3.11, NumPy, Node.js >= 18 | `python -m pytest -q && python tools/update_manifest.py --check` |
| Layer 5 | `VL-I-main` | V2 | Description-native Virtual Layer interpreter and binary attention quotient | Python >= 3.11 | `PYTHONPATH=src python -m pytest tests/test_capability_provider.py tests/test_binary_attention_quotient.py -q` |
| Layer 5 | `V.I.P` | V3 | Connectome, trophic-floored $H^1$, and zero-float operator receipts | Python >= 3.11, NumPy | `python -m pytest -q -W error::SyntaxWarning -W error::RuntimeWarning` |
| Layer 5 | `Agent Improv` | V3 | Teacher-free GTN polyploid continual-adaptation R&D harness | Python >= 3.11, NumPy | `python -m pytest tests/test_teacher_free_gtn_polyploid.py -q && python tests/verify_inverse_eval.py` |

## Remote Reference Forks (Uncloned, Read-Only Provenance)

| Fork | Upstream | Role in VL-E | Local Status and Boundary |
| --- | --- | --- | --- |
| `Kier73/formal-math` | `anthropics/formal-math` | Hilbert-space invariant-subspace and lattice Lean reference reservoir (`VL-Math` study input) | Uncloned remote; not verified locally. |
| `Kier73/formal-papers` | `google-deepmind/formal-papers` | Combinatorics, bisimulation game, and Lean formalization reservoir (`VL-Math` study input; `temp-main` challenge-only peer) | Uncloned remote; not verified locally. |
| `Kier73/math` | `openai/math` | BSD, Tate, and number-theory Lean manuscript reservoir (`VL-Math` study input; `temp-main` challenge-only peer) | Uncloned remote; not verified locally. |
| `Kier73/rea` | REA evidence analyzer | Portable format-2 reverse-engineering evidence schema consumed read-only by `Intelligent-Emulation-main` (`rea_evidence_adapter.py`) | Uncloned remote; untrusted external data boundary. |

## Capability Graph and Workspace Verification

Run these commands from the workspace root (`VL-E/`):

```bash
# 1. Dual-validator workspace capability conformance audit
# Observed: EXIT 0, all_conformance_passed = true, tvl_valid_count = 47, tvl_rejected_count = 0,
# quarantined_count = 0, unresolved_dependency_count = 0, contract_refused_count = 0,
# node_count = 47, edge_count = 60, wcc_count = 1, largest_wcc_count = 47 (1,000,000 ppm)
PYTHONPATH="The Virtual Layer/python:In-Formation-Space-main" python -m vl.capability_conformance audit .

# 2. Flagship dual zero-import auditors and Rust workspace tests (from The Virtual Layer/)
python "The Virtual Layer/verifiers/audit.py" --selftest && node "The Virtual Layer/verifiers/audit.mjs" --selftest
cargo test --manifest-path "The Virtual Layer/Cargo.toml" --workspace
```

Synaptic Bus CI workflows live at [.github/workflows/vl-synapse.yml](.github/workflows/vl-synapse.yml) and [.github/workflows/capability-envelope-strict.yml](.github/workflows/capability-envelope-strict.yml). Root capability manifest: [capabilities/the-virtual-layer.procedural-semantic-logic-model.capability.json](capabilities/the-virtual-layer.procedural-semantic-logic-model.capability.json).

## Scope and Non-Claims

- Local test passes and capability audits do not attest third-party network hosts, physical RF/fiber computation, or the 4 uncloned remote forks.
- Formal proofs in `VL-Math` hold under their declared Lean 4.36.0 and Mathlib axioms and assumptions.
- Benchmark figures apply only to their named scripts, input sizes, and cached-vs-computed execution conditions.
- Capability discovery reads declared manifests and grants no implicit cross-repo execution authority.

## Shared Terminology and Deep Documentation

Selected terms from the shared glossary ([The Virtual Layer/docs/TERMINOLOGY.md](The%20Virtual%20Layer/docs/TERMINOLOGY.md)):

| Virtual Layer Term | Standard CS / Math Equivalent | Concrete Meaning Across VL-E |
| --- | --- | --- |
| **Virtual Ground** | Versioned state-transition specification / abstract machine contract | Content-addressed tuple defining valid states, transitions, observers, invariants, and verification evidence. |
| **Key State Capsule (`VLKC`)** | Portable serialized state-transition closure / deterministic snapshot | Canonical JSON or compact binary record stepped bit-identically across C11, Rust, Python, Node, and browser WASM. |
| **External Space as Memory** | Out-of-core / range-addressed virtual memory | Bounded-RAM range mounts over HTTP `206`, files, `mmap`, and live streams. |
| **Capability Envelope** | Signed, typed cross-repo artifact and RPC manifest | 15-key zero-float `vl.capability-envelope.v1` JSON manifest pinning schemas, invariants, dependencies, and SHA-256 artifacts. |
| **Synaptic Bus** | Event-driven capability discovery and conformance graph | Workflow dispatch plus dual-validator conformance assembling the cross-repo capability DAG without implicit trust. |
| **Zero-Import Standalone Auditor** | Independent stdlib verifier (`audit.py` / `audit.mjs`) | Python and Node.js auditors checking canonical JSON, float absence, and SHA-256 digests with zero runtime imports. |

Deep documentation links:

- [The Virtual Layer/README.md](The%20Virtual%20Layer/README.md): flagship V1 technical specification and audit contract.
- [The Virtual Layer/docs/TERMINOLOGY.md](The%20Virtual%20Layer/docs/TERMINOLOGY.md): full 24-term canonical Virtual Layer glossary.
- [The Virtual Layer/docs/THEORY.md](The%20Virtual%20Layer/docs/THEORY.md): migrated governing cost equations, pipeline equation, and architectural pillars.
- [The Virtual Layer/docs/STATUS.md](The%20Virtual%20Layer/docs/STATUS.md): migrated Stages 9-18 milestone ledger and full CLI command reference.
- [VL_E_2027_ADVANCEMENT_LOG.md](VL_E_2027_ADVANCEMENT_LOG.md): 2027 cross-repo measurement and Round 1-3 advancement log.
- [docs/CORE_SYSTEM_GRADUATION_AUDIT_2026-12-30.md](docs/CORE_SYSTEM_GRADUATION_AUDIT_2026-12-30.md): graduation criteria and CI debt ledger.
