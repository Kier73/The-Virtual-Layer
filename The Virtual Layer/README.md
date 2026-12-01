# The Virtual Layer

**The Virtual Layer** (`v0.1.0`) is a unified, hardware-agnostic computational substrate built around one essential goal: **computing only the Virtual Layer** — lifting applications, operating systems, network protocols, raw byte streams, algebraic systems, and hosted neural models alike into verifiable, receiver-governed state-space navigation.

## Core Thesis & Governing Equations

The Internet already proved that a hardware-agnostic software layer can persist across heterogeneous physical machines, yet underlying endpoints still carry almost all memory and computation. **The Virtual Layer operates one level up**: external information in motion radiates **Observable Time**, providing the causal clock to continuously translate live external spaces into compact, shareable state-space descriptions — letting **external spaces carry the burden of memory** and turning **communication paths themselves into active computational resources**.

$$\mathbf{C}_{\text{conventional}} = \underbrace{M_{\text{local}}(\text{entire app / OS / model})}_{\text{local memory burden}} \;+\; \underbrace{T_{\text{step}}(N)}_{\text{replay every intermediate step}}$$

$$\mathbf{C}_{\text{VL}} = \underbrace{T_{\text{translate}}(\Delta b_t \to \mathcal{G}_t)}_{\text{real-time Structural Vision}} \;+\; \underbrace{\mathbf{C}_{\text{navigate}}\bigl(\mathcal{G}_t,\, \mathcal{I};\, \mathcal{E}_{\text{external}}\bigr)}_{\text{state-space jump; bulk memory stays external}} \;-\; \underbrace{\mathbf{W}_{\text{path}}\bigl(\mathcal{P}_{\text{net / kernel}}\bigr)}_{\text{compute encoded into communication paths}}$$

Every external byte stream, program, packet path, or model passes through one compositional, receiver-governed pipeline:

$$\text{External Motion } \Delta b_t \xrightarrow{\text{Real-Time Lens / Structural Vision}} \text{Typed Evidence} \xrightarrow{\text{Law / Non-Linear Certifier}} \text{Admitted Ground} \xrightarrow{\text{Intention / Path Compute}} \text{Minimal Realizer} \xrightarrow{\text{Hypervisor + } 2q>N \text{ Quorum}} \text{Verified Receipt} \cup \text{Refusal}.$$

### Core Architectural Pillars & Convergence Status

| Pillar | Built Today in This Workspace | Active Convergence Focus (Next Stage) |
|---|---|---|
| **1. External Space as Memory** | HTTP `Range:` paging, `DiskPageSpace` CAS, row/expert slicing, $O(\text{length})$ bounded state reads. | Generalize beyond Safetensors into a universal zero-local-ownership external memory bus across HTTP, peers, live OS/app memory, and remote disks under strict bounded RAM ceilings. |
| **2. Paths as Compute (`E-CPU` + `VL-K`)** | Linux `SO_ATTACH_REUSEPORT_CBPF` (`FAB-008`), connected UDP projection (`PATH-GROUND-002`), `IP_RECVTTL` (`PATH-GROUND-004`), `TerminalDataflowFabric`, `CellularSheaf` $H^1$ consensus. | Wire kernel/network path-compute and multi-hop distributed transforms directly into `VLRouter` & `VLDaemon` so routing, filtering, and reduction execute *in transit*. |
| **3. Real-Time Continuous Translation (`Structural-Vision`)** | Zero-dependency `vl.perception` raw-format adapters (`http`/`html`/`json`/`table`/`text`/`bytes`), two-timescale `ActiveStreamObserver`, `AttentionPolicy`, `FiberFactorization` / `ActionSufficiency`. | Accelerate continuous stream translation (`Δbytes -> structural units -> surprise/novelty routing -> incremental law lifting`) inside native Rust/SIMD (`vl-core`) for real-time ingestion. |
| **4. Shareable Key State Across All Substrates** | `rv32_boot` RV32IM lifter + Multiboot kernel, `CKN-001`/`TCN-002`/`PBG-005`/`SNC-001` algebraic jumpers, `VirtualLayerModelLifter`, `ProceduralModelGenome`, `vl-wasm` (`5,847 B`, `0` imports). | Unify lifted OS/RV32 blocks, algebraic Grounds, raw structural observations, causal states, and procedural operators into **one portable Key State Capsule** executable identically across Rust, Python, C, and `vl-wasm`. |

### Non-Negotiable Invariants

- **Fitted $\neq$ Certified**: Unwrapped prefixes (`FITTED`/`HYPOTHESIS`) are refused by `StructuralMemory` and `ReceiverHypervisor`.
- **Explicit Coordinate Frames**: Every `SemanticAddress` carries `(origin, stride, domain_id)` enforcing $k = (\tau - \tau_0)/s$ (`(tau - origin) % stride == 0`).
- **Zero-Copy Contiguous Native ABI**: `vl-core` accepts contiguous buffer pointers (`ndarray.ctypes.data` / `memoryview`), eliminating `ctypes` list-marshalling overhead.
- **Zero-Import Cross-Language Audit**: `verifiers/audit.py` (Python stdlib) and `verifiers/audit.mjs` (Node built-ins) verify 12 schemas — canonical metadata, Ed25519 quorums, continuity chains, e-graph rewrite proofs, sheaf cocycles, `SNC-001` rational ReLU capsules, `NCR-007` Koopman bundles, `PFG-001` observable polynomial flows, `TCN-002` `vl.symplectic-ray.v1` receipts, `vl.precision-enclosure.v1` certificates, `vl.vi-consensus.v1` multi-VI sheaf consensus bundles, `vl.lift-receipt.v1` lifting receipts, `vl.model-state-snapshot.v2` CAS causal state snapshots, and `vl.procedural-model-genome.v1` procedural model genomes — with **zero imports** from `vl`.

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
  - `perception.py` — Active Structural-Vision perception core: zero-dependency raw-format face-value adapters (`http`, `html` inert DOM, strict `json`, `table`, `text`, `bytes`, `auto`), deterministic `FeatureHasher` / `LatentField` / `AttentionPolicy`, two-timescale `ActiveStreamObserver` (`WARMUP`/`ROUTINE`/`INSPECT`/`NOVEL`), 4-identity `ModelGroundContract`, $O(\text{length})$ CAS-backed `ModelStateSnapshotV2` & durable LF-framed `CausalModelStateJournal`, and Lean-grounded `check_fiber_factorization` / `check_action_sufficiency`.
  - `authority.py`, `fabric.py`, `transit.py`, `compiler.py`, `continuous.py`
  - **Persistent Self-Routing Runtime**: `store.py` (crash-safe on-disk `DiskPageSpace` 4 KiB M1 pages + atomic `.vlpack` bulk segments + persistent range index, `PersistentStructuralMemory` compounding certified Grounds across sessions, `PersistentCasRegister`), `ir.py` (unified `VL-IR` `VLRouter` automatically probing, lifting, and routing across Rust/CUDA/WASM/CPU), `daemon.py` (`VLDaemonRuntime`, local `VLDaemonHTTPServer`, `VLDaemonClient` including `/v1/observe`, `/v1/inspect-model`, `/v1/procedural/synthesize`, and `/v1/navigate/raw`), and `mcp_server.py` (live MCP JSON-RPC 2.0 stdio server `protocolVersion: "2024-11-05"` exposing `vl_observe_raw`, `vl_inspect_model`, `vl_synthesize_procedural`, and `vl_navigate_raw`).
  - **Live VI Operating Layer (`VL-VI`)**: `vi_protocol.py` (Ed25519-signed `vl.vi-claim.v1` Ground DAG, strict certified-vs-hypothesis lane separation, exact $\mathbb{Q}$ `CellularSheaf` $H^1$ consensus + persistent Byzantine quarantine + $2q>N$ Ed25519 quorum `vl.vi-consensus.v1`, and cross-model double-centered Linear CKA `CenteredGramRelationalSketch` with permutation-null control).
  - `__main__.py` — Live 18-command CLI workbench (`status`, `verify`, `dogfood`, `navigate-ca`, `rho-atlas`, `symplectic`, `discover`, `compile-fsm`, `inspect-hf`, `daemon`, `mcp`, `route`, `infer`, `infer-moe`, `observe`, `inspect-model`, `synthesize-model`, `navigate-raw`).
- `adapters/` — Domain, OS, network, and external-model substrates lifted into the Virtual Layer:
  - `linux_net/` — Linux kernel `SO_ATTACH_REUSEPORT_CBPF` (`FAB-008`), connected UDP projection (`PATH-GROUND-002`), `IP_RECVTTL` (`PATH-GROUND-004`), and `tc netem` preflight.
  - `rv32_boot/` — C11 + Python RV32IM VM with automatic basic-block Ground lifting (strictly separating pure $\mathbb{Z}/2^{32}\mathbb{Z}$ from pure $\mathbb{F}_2^{32}$), `SparseClock`, `ROPool` COW, and freestanding i386 Multiboot QEMU kernel (`vl-boot.elf`).
  - `algebra_sat/` — Four-Russians GF(2) byte compiler, dual Krylov quotient, proof-CRDT `Replica`, A17 `language-excluded` 2-SAT obstruction router, `MMG-001`, and `TSP-007`.
  - `intelligence/` — External model & raw-app substrate:
    - `weight_store.py` — Unified `WeightProvider` protocol (`UniversalHttpWeightProvider` supporting `BF16`/`F16`/`F32`/`FP8`+`_scale_inv`/`UE8M0` raw byte prefetch, `NVFP4`/`MXFP4`, `AWQ`/`GPTQ`, fused 3D MoE expert slicing; `ProceduralGroundWeightProvider` with zero-materialization `StructuralLinearOperator`), `ProceduralModelGenome` (`vl.procedural-model-genome.v1` $\Sigma_X$ activation-weighted SVD + metric coordinate-descent teacher-to-procedural compiler & zero-download seed hybrid synthesizer), 5-axis 2026 frontier architecture registry (`inspect_model_architecture` + 8 GB VRAM feasibility budgeter), and composable `GDN`, `ShortConv`, causal `conv1d`, and `mHC` Birkhoff primitives.
    - `inference.py` — `ShardedSafetensorsRangeMemory` (keep-alive HTTPS pool + `DiskPageSpace` CAS + row-sliced embeddings + raw byte-span prefetch) and `StreamingTransformerEngine` supporting `UniversalHttpWeightProvider` & `ProceduralGroundWeightProvider`, per-layer 2026 hybrid `GQA`/`GDN` (unfused & 2026 Qwen3.5/3.8 fused `in_proj_qkv`+`A_log`/`dt_bias`+`in_proj_z`+`norm`+shared expert)/`ShortConv`/`MLA` + full 24-layer LFM3 partial RoPE/sliding window/per-head sigmoid gating/sandwich norm + `mHC` dispatch, exact-bound inline certified `InlineProjectionLifter` & `InlineMoERouterLifter`, `CausalModelStateJournal` `checkpoint_causal_state`/`restore_causal_state` bit-identical resume, sparse Top-$k$ MoE streaming, rational `vl.precision-enclosure.v1` adaptive escalation & deferred-KV early exit, and `LocalModelVIAgent`.
    - `lifting_and_distill.py` — Five-Tier `VirtualLayerModelLifter` (Tier 0 CAS pin $\to$ Tier 1 Fiber Quotient $\to$ Tier 2 Exact Rational Hankel $\to$ Tier 3 Cross-Axis Certified Subspace $\to$ Tier 4 Certified Teacher Fallback emitting `vl.lift-receipt.v1`), sheaf-audited `MultiModelTraceHarvester`, `RawFormatVLStudent`, dual-head Relational Graph-Attention `RawFormatVLNavigator` (scale-invariant lexical unit-intention alignment features + exact analytical backprop across Action CE + Supervised Bilinear Unit-Pointer CE + Batch Linear CKA + Predictive Latent MSE, atomic-replace RTX CUDA pool mount, CAS-verified `DiskPageSpace` persistence, `ProceduralModelGenome` export), and closed-loop receiver-governed `AutopoieticRawNavigator` over live raw HTTP/HTML/Form-URL-encoded/JSON/CSV/binary workflows with CAS-backed `EffectLedger` POST idempotency.
    - `__init__.py` — `Qwen3`/`Qwen3-MoE`/`Llama`/`Qwen2`/`GLM4`/`DeepSeek-V4.1`/`GLM-5.3` realizers, partial-rotation `apply_rotary_emb`, `SHAPE-007/009/010`, zero-training `compile_fsm_to_neural` + bit-exact `widen_block_dyadic` / `insert_identity_depth`, M1 `LoRAMorphism`, and `HostedModelSubagent`.
  - `cuda/` — Optional `nvcc` CUDA 12.4 GPU kernels (`vl_cuda_kernels.cu`: 4-stream concurrent arena pool, 2D/1D grid-stride tiled SGEMM, FP64-accumulated parallel RMSNorm, arbitrary-$D$ causal Online Flash-Stream Monoid, VRAM-resident FP32, per-row INT8, vectorized group-128 INT4, and native FP4 `E2M1` (`NVFP4`/`MXFP4`) warp-reduced GEMV + tiled GEMM kernels, and thread-safe atomic-replace byte-budgeted LRU `VramResidentPool`).
- `verifiers/` — Standalone zero-import cross-language verifiers (`audit.py` and `audit.mjs`, 12 bundle schemas).
- `tests/` — Phase 0–11 verification suites.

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
PYTHONPATH="python:." python -m vl daemon --host 127.0.0.1 --port 7331
PYTHONPATH="python:." python -m vl mcp --daemon-url http://127.0.0.1:7331
PYTHONPATH="python:." python -m vl route --json '{"kind":"auto","payload":{"cells":1009,"rule":90,"steps":1000000000000000000}}'
PYTHONPATH="python:." python -m vl infer --repo HuggingFaceTB/SmolLM2-135M-Instruct --prompt "The capital of France is" --max-new-tokens 10
PYTHONPATH="python:." python -m vl infer-moe --repo Qwen/Qwen3-30B-A3B --prompt "The Virtual Layer" --layers 2
PYTHONPATH="python:." python -m vl observe --text "<html><body><a href='https://example.com'>Docs</a></body></html>"
PYTHONPATH="python:." python -m vl inspect-model --repo Qwen/Qwen3.8-Flash-Next-FP8 --fast
PYTHONPATH="python:." python -m vl synthesize-model --layers 3 --hidden-size 32 --rank 4 --mhc
PYTHONPATH="python:." python -m vl navigate-raw --intent "extract pricing" --text '{"pricing":{"pro_tier":49}}'

# 4. Run complete Phases 0-11 verification suite (zero warnings)
python -W error::RuntimeWarning -W error::SyntaxWarning -m pytest -v

# 5. (Linux / WSL2) Run C11 RV32IM lifter & QEMU i386 Multiboot bare-metal tests
make -C adapters/rv32_boot clean test boot-test
```
