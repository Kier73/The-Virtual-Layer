# The Virtual Layer

**The Virtual Layer** (`v0.1.0`) is a unified, multi-language computational substrate that lifts raw byte windows, modular recurrences, non-linear Boolean/polynomial/ReLU operators, network packet paths, RV32IM machine code, and hosted neural blocks into verifiable, receiver-governed state-space navigation.

## Governing System Equation

$$\text{Raw Bytes / Signals} \xrightarrow{\text{DataGround / Lens}} \text{Typed Evidence} \xrightarrow{\text{Law / Non-Linear Certifier}} \text{Admitted Ground} \xrightarrow{\text{Intention / E-Graph}} \text{Minimal Realizer} \xrightarrow{\text{Hypervisor + } 2q>N \text{ Quorum}} \text{Verified Receipt} \cup \text{Refusal}.$$

Invariants enforced across all rings:
- **Fitted $\neq$ Certified**: Unwrapped prefixes (`FITTED`/`HYPOTHESIS`) are refused by `StructuralMemory` and `ReceiverHypervisor`.
- **Explicit Coordinate Frames**: Every `SemanticAddress` carries `(origin, stride, domain_id)` enforcing $k = (\tau - \tau_0)/s$ (`(tau - origin) % stride == 0`).
- **Zero-Copy Contiguous Native ABI**: `vl-core` accepts contiguous buffer pointers (`ndarray.ctypes.data` / `memoryview`), eliminating `ctypes` list-marshalling overhead.
- **Zero-Import Cross-Language Audit**: `verifiers/audit.py` (Python stdlib) and `verifiers/audit.mjs` (Node built-ins) verify canonical metadata, Ed25519 quorums, continuity chains, e-graph rewrite proofs, sheaf cocycles, `SNC-001` rational ReLU capsules, `NCR-007` Koopman bundles, and `PFG-001` observable polynomial flows with **zero imports** from `vl`.

## Workspace Architecture

- `crates/vl-core/` — Zero-dependency Rust native nucleus (`cdylib` + `rlib`): FIPS 180-4 SHA-256, Kleene $\mathcal{K}_3$, 128-bit dual-derivation LCG jumps, $O(1)$ reversible cubic shear jumps, AVX2 Four-Russians $\mathbb{F}_2$ bit-matrix powering + symmetric native byte-program executor, AVX2+FMA `vl_rms_norm_f32` & `vl_centered_rms_norm_f32`, OCP `F8_E4M3`+`UE8M0` dequantization, Birkhoff `Sinkhorn-Knopp` (`mHC`), and associative online Flash-Stream merges.
- `crates/vl-wasm/` — Import-free `wasm32-unknown-unknown` build (`WebAssembly.Module.imports(mod).length === 0`).
- `crates/vl-cli/` — Native Rust selftest and symmetric GF(2) crossover benchmark CLI.
- `python/vl/` — Acyclic zero-mandatory-dependency control plane:
  - `canonical.py`, `triad.py`, `data_ground.py`, `accel.py`
  - `ground.py`, `law.py`, `signal.py`, `sheaf.py`
  - `nonlinear.py` (`NCR-007` Boolean ANF Koopman pullback closure, `PFG-001` exact observable polynomial flow $p(U)h=0$ & representation-revision router, `GEOMETRY-FIRST-002` finite-field $\mathbb{F}_p$ Carleman subspace lift, Word32 reversible cubic shear & involutive Toffoli/Fredkin gates, `NOC-001` observer-first SwiGLU MLP cut, `SNC-001` exact rational ReLU hinge compiler)
  - `authority.py`, `fabric.py`, `transit.py`, `compiler.py`, `continuous.py`, `__main__.py`
- `adapters/` — Domain & kernel substrates:
  - `linux_net/` — Linux kernel `SO_ATTACH_REUSEPORT_CBPF` (`FAB-008`), connected UDP projection (`PATH-GROUND-002`), `IP_RECVTTL` (`PATH-GROUND-004`), and `tc netem` preflight.
  - `rv32_boot/` — C11 + Python RV32IM VM with automatic basic-block Ground lifting (strictly separating pure $\mathbb{Z}/2^{32}\mathbb{Z}$ from pure $\mathbb{F}_2^{32}$), `SparseClock`, `ROPool` COW, and freestanding i386 Multiboot QEMU kernel (`vl-boot.elf`).
  - `algebra_sat/` — Four-Russians GF(2) byte compiler, dual Krylov quotient, proof-CRDT `Replica`, A17 `language-excluded` 2-SAT obstruction router, `MMG-001`, and `TSP-007`.
  - `intelligence/` — Safetensors `HFR` range reader, `Qwen3`/`Qwen3-MoE`/`Llama`/`Qwen2`/`GLM4`/`DeepSeek-V4.1`/`GLM-5.3` realizers, rational `ErrorEnclosureCertificate`, `SHAPE-007/009` hybrid router, M1 `LoRAMorphism`, and `HostedModelSubagent`.
  - `cuda/` — Optional `nvcc` CUDA 12.4 GPU kernels (`vl_cuda_kernels.cu`: 16x16 shared-memory tiled SGEMM, FP64-accumulated parallel RMSNorm, and tile-streamed associative Online Flash-Stream Monoid).
- `verifiers/` — Standalone zero-import verifiers (`audit.py` and `audit.mjs`).
- `tests/` — Phase 0–6 verification suites.

## Build, CLI & Verification Commands

```bash
# 1. Build & test Rust native nucleus and import-free WASM module
cargo test --manifest-path crates/vl-core/Cargo.toml
cargo build --release -p vl-core -p vl-cli
cargo build --release --target wasm32-unknown-unknown -p vl-wasm

# 2. Run standalone zero-import cross-language verifiers
python verifiers/audit.py --selftest
node verifiers/audit.mjs --selftest
node verifiers/audit.mjs --verify-wasm target/wasm32-unknown-unknown/release/vl_wasm.wasm

# 3. Run live Virtual Layer CLI & self-hosting dogfood pipeline
PYTHONPATH="python:." python -m vl status
PYTHONPATH="python:." python -m vl verify
PYTHONPATH="python:." python -m vl dogfood

# 4. Run complete Phases 0-6 verification suite (zero SyntaxWarnings)
python -W error::SyntaxWarning -m pytest -v

# 5. (Linux / WSL2) Run C11 RV32IM lifter & QEMU i386 Multiboot bare-metal tests
make -C adapters/rv32_boot test boot-test
```
