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

- `crates/vl-core/` — Zero-dependency Rust native nucleus (`cdylib` + `rlib`, native on both Windows `vl_core.dll` and Linux/WSL2 `libvl_core.so`): FIPS 180-4 SHA-256, Kleene $\mathcal{K}_3$, 128-bit dual-derivation LCG jumps, $O(1)$ reversible cubic shear jumps, AVX2 Four-Russians $\mathbb{F}_2$ bit-matrix powering + symmetric native byte-program executor, FP64-widened AVX2 `vl_rms_norm_f32` & `vl_centered_rms_norm_f32`, OCP `F8_E4M3`+`UE8M0` dequantization, Birkhoff `Sinkhorn-Knopp` (`mHC`), atomic online Flash-Stream merges, `CKN-001` Rule 90 Frobenius navigation, and single-pass $O(N)$ Rho-Orbit Atlas construction.
- `crates/vl-wasm/` — Import-free `wasm32-unknown-unknown` build (`WebAssembly.Module.imports(mod).length === 0`).
- `crates/vl-cli/` — Native Rust selftest and symmetric GF(2) crossover benchmark CLI.
- `python/vl/` — Acyclic zero-mandatory-dependency control plane:
  - `canonical.py`, `triad.py`, `data_ground.py`, `accel.py`
  - `ground.py`, `law.py` (6-rung certifier including Rung-5 `kreg` + `find_coordinate_gf2`), `signal.py`, `sheaf.py`
  - `nonlinear.py` (`NCR-007`, `PFG-001`, `GEOMETRY-FIRST-002`, Word32 cubic shear & Toffoli/Fredkin, `NOC-001`, `SNC-001`)
  - `causal_kernel.py` (`CKN-001` Tiers A–D: sparse Frobenius Rule 90 $10^{18}$-step jumps, zero-algebra $O(N)$ Rho-Orbit Atlas with inverse & `"never"` proofs, Tier C Putnam Guard ANF growth, Tier D Late-Binding Causal Stream Monoid)
  - `symplectic.py` (`TCN-002` exact $\mathrm{SL}(2,\mathbb{F}_p)$ Weil/metaplectic quadratic Fourier transfer + BSGS inverse + `TCN-001` Theta-Cayley partial-observation discovery with permutation-null refusal)
  - `hankel.py` (`PBG-005` exact-rational Hankel predictive law from black-box trace probes + infinite-horizon commutation audit)
  - `authority.py`, `fabric.py`, `transit.py`, `compiler.py`, `continuous.py`, `__main__.py`
- `adapters/` — Domain & kernel substrates:
  - `linux_net/` — Linux kernel `SO_ATTACH_REUSEPORT_CBPF` (`FAB-008`), connected UDP projection (`PATH-GROUND-002`), `IP_RECVTTL` (`PATH-GROUND-004`), and `tc netem` preflight.
  - `rv32_boot/` — C11 + Python RV32IM VM with automatic basic-block Ground lifting (strictly separating pure $\mathbb{Z}/2^{32}\mathbb{Z}$ from pure $\mathbb{F}_2^{32}$), `SparseClock`, `ROPool` COW, and freestanding i386 Multiboot QEMU kernel (`vl-boot.elf`).
  - `algebra_sat/` — Four-Russians GF(2) byte compiler, dual Krylov quotient, proof-CRDT `Replica`, A17 `language-excluded` 2-SAT obstruction router, `MMG-001`, and `TSP-007`.
  - `intelligence/` — Local & live HTTP `Range:` `BF16`/`F16`/`F32` Safetensors readers (`HttpSafetensorsRangeMemory` backed by E-CPU `PageSpace` CAS), `Qwen3`/`Qwen3-MoE`/`Llama`/`Qwen2`/`GLM4`/`DeepSeek-V4.1`/`GLM-5.3` realizers, rational `ErrorEnclosureCertificate`, `SHAPE-007/009/010` hybrid & adaptive 3D simplex laws, zero-training `compile_fsm_to_neural` + bit-exact `widen_block_dyadic` / `insert_identity_depth`, M1 `LoRAMorphism`, and `HostedModelSubagent`.
  - `cuda/` — Optional `nvcc` CUDA 12.4 GPU kernels (`vl_cuda_kernels.cu`: 4-stream concurrent arena pool, 2D/1D grid-stride tiled SGEMM, FP64-accumulated parallel RMSNorm, and arbitrary-$D$ causal Online Flash-Stream Monoid).
- `verifiers/` — Standalone zero-import verifiers (`audit.py` and `audit.mjs`).
- `tests/` — Phase 0–7 verification suites.

## Build, CLI Workbench & Verification Commands

```bash
# 1. Build & test Rust native nucleus and import-free WASM module
cargo test --release --workspace
cargo build --release -p vl-core -p vl-cli
cargo build --release --target wasm32-unknown-unknown -p vl-wasm
# (Linux / WSL2 native shared library, collision-free with Windows target/):
cargo build --release --target-dir target/linux -p vl-core -p vl-cli

# 2. Run standalone zero-import cross-language verifiers
python verifiers/audit.py --selftest
node verifiers/audit.mjs --selftest
node verifiers/audit.mjs --verify-wasm target/wasm32-unknown-unknown/release/vl_wasm.wasm

# 3. Live Virtual Layer CLI Workbench
PYTHONPATH="python:." python -m vl status
PYTHONPATH="python:." python -m vl verify
PYTHONPATH="python:." python -m vl dogfood
PYTHONPATH="python:." python -m vl navigate-ca --cells 1000003 --steps 1000000000000000000
PYTHONPATH="python:." python -m vl rho-atlas --bits 9
PYTHONPATH="python:." python -m vl symplectic --p 257 --pattern 3,7,11 --steps 1000000000000000007
PYTHONPATH="python:." python -m vl discover --seq 1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5 --jump 1000000000000000007
PYTHONPATH="python:." python -m vl compile-fsm
PYTHONPATH="python:." python -m vl inspect-hf --repo HuggingFaceTB/SmolLM2-135M

# 4. Run complete Phases 0-7 verification suite (zero warnings)
python -W error::RuntimeWarning -W error::SyntaxWarning -m pytest -v

# 5. (Linux / WSL2) Run C11 RV32IM lifter & QEMU i386 Multiboot bare-metal tests
make -C adapters/rv32_boot clean test boot-test
```
