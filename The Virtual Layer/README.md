# The Virtual Layer

**The Virtual Layer** (`v0.18.0`, Stage 18 + Continuous OS Bootstrap & NL Plane) is a unified, hardware-agnostic Intelligent Operating System and computational substrate built around one essential goal: **computing only the Virtual Layer** — lifting applications, operating systems, network protocols, raw byte streams, algebraic systems, and hosted neural models alike into verifiable, receiver-governed state-space navigation, open post-bootstrap to connection, utilization, computation, and natural-language conversation.

## Core Thesis & Governing Equations

The Internet already proved that a hardware-agnostic software layer can persist across heterogeneous physical machines, yet underlying endpoints still carry almost all memory and computation. **The Virtual Layer operates one level up**: external information in motion radiates **Observable Time**, providing the causal clock to continuously translate live external spaces into compact, shareable state-space descriptions — letting **external spaces carry the burden of memory** and turning **communication paths themselves into active computational resources**.

$$\mathbf{C}_{\text{conventional}} = \underbrace{M_{\text{local}}(\text{entire app / OS / model})}_{\text{local memory burden}} \;+\; \underbrace{T_{\text{step}}(N)}_{\text{replay every intermediate step}}$$

$$\mathbf{C}_{\text{VL}} = \underbrace{T_{\text{translate}}(\Delta b_t \to \mathcal{G}_t)}_{\text{real-time Structural Vision}} \;+\; \underbrace{\mathbf{C}_{\text{navigate}}\bigl(\mathcal{G}_t,\, \mathcal{I};\, \mathcal{E}_{\text{external}}\bigr)}_{\text{state-space jump; bulk memory stays external}} \;-\; \underbrace{\mathbf{W}_{\text{path}}\bigl(\mathcal{P}_{\text{net / kernel}}\bigr)}_{\text{compute encoded into communication paths}}$$

Every external byte stream, program, packet path, or model passes through one compositional, receiver-governed pipeline:

$$\text{External Motion } \Delta b_t \xrightarrow{\text{Real-Time Lens / Structural Vision}} \text{Typed Evidence} \xrightarrow{\text{Law / Non-Linear Certifier}} \text{Admitted Ground} \xrightarrow{\text{Intention / Path Compute}} \text{Minimal Realizer} \xrightarrow{\text{Hypervisor + } 2q>N \text{ Quorum}} \text{Verified Receipt} \cup \text{Refusal}.$$

### Core Architectural Pillars & Verified Stage 9–18 Status

| Pillar | Built & Verified in This Workspace (Stages 1–18) | Verified Measurements |
|---|---|---|
| **1. External Space as Memory** | `ExternalMemoryBus` (`vl.external_bus`) with **8** `ExternalSpaceMount` backends (file ranges, `mmap`, procedural spaces, post-DNS IP-pinned HTTP `Range:`, authenticated TLS/mTLS peer `VLDaemon`s, bounded-ring `LiveStreamSpaceMount`, OS `SubprocessStreamSpaceMount`, IP-pinned `SocketStreamSpaceMount`) under strict `max_local_bytes` eviction, plus `ExternalBusSafetensorsWeightProvider` unifying 48-layer frontier models directly onto `ExternalMemoryBus`. | `32 KiB` peak local RAM over `24.24 MiB` multi-substrate space (**`0.1289%`**); `<= 32 KiB` total local RAM over `>1 MiB` live OS process streams; `16 KiB` bus cap over full 48-layer sharded models (`< 5%` local ratio). |
| **2. Paths as Compute (`E-CPU` + `VL-K`)** | `ActivePathComputeFabric` wired directly into `VLRouter` (Routes 11–14), `VLDaemon` (`/v1/ext/*`, `/v1/path/execute`, TLS/mTLS + Bearer auth), and `MCP` (`vl_path_compute`): authenticated multi-hop TLS/mTLS WAN relays + associative `mhc_birkhoff_mix` Birkhoff monoid stages + Linux `SO_ATTACH_REUSEPORT_CBPF` (`FAB-008`), connected UDP projection (`PATH-GROUND-002`), unprivileged 3-netns L3 IPv4 router (`delta_ttl = -1`), and 3-netns routed WAN TLS federation (`ns_edge -> ns_transit -> ns_core`). | 2-hop daemon & 3-netns TLS relays reduce `4 MiB` external space to **`90 B`** (`0.0021%`, XOR exact oracle) and **`601 B`** (`0.0143%`, vision); 4-hop `mhc_birkhoff_mix` composes doubly-stochastic $\mathcal{B}_4$ with `< 1e-5` error; audited by `audit.py` & `audit.mjs`. |
| **3. Real-Time Continuous Translation (`Structural-Vision`)** | Zero-heap-allocation native Rust `vl_stream_vision_scan` + `vl_active_observer_batch_f64` (`crates/vl-core`) + `NativeStreamingVisionObserver` & `LiveStreamCapsuleLifter` (`vl.stream_vision`) lifting live OS subprocess NDJSON & TCP binary frames into certified `lcg_mod`/`affine_z32` capsules with fail-closed regime-shift falsification, paired with origin-scoped stateful `OriginCookieJar` + `AutopoieticRawNavigator` (`EffectLedger` WAL + CAS replay). | **`153.1 MB/s`** (`100.5x` vs Python, Win 4 MiB) / **`175.3 MB/s`** (`71.8x`, WSL2) / **`247.2 MB/s`** (128 MiB cap); **`0.0` ULP** cross-OS bit-identical `state_digest`; `>19,900` live OS-process & `>43,980` live TCP frames predicted exactly; `0` duplicate POSTs & `0` plaintext secrets in WAL. |
| **4. Shareable Key State Across All Substrates** | `vl.key-state-capsule.v1` canonical JSON + compact binary `VLKC` (`vl.capsule`, `vl-core`, `vl-wasm`, C11 `rv32_vm.c --emit-capsule`, zero-import browser runtime `web/vl_browser_runtime.mjs` + `web/index.html`) + exact 4-stream dynamic `hc_lowrank` `mHC` & gated-Q `self_attn` (`Qwen/Qwen3.8-Flash-Next-FP8` live Layers 0–3 on RTX 4060) & 48-layer `CausalModelStateJournal` resume (`96` causal tensors). | **5-way bit-identical** handoff across bare-metal C11 RV32IM, Rust, Python, Node WASM, and live headless Chromium/Edge browsers (`vl_wasm.wasm` `18,366 B`, `0` imports, streaming `1M * 'a'` SHA-256 exact); live `Qwen3.8` Layers 0–3 `birkhoff_max_stochastic_err = 1.20e-06` (`253.06 MiB` peak VRAM, `0 B` leaked); **`0.0` exact diff** 48-layer `CausalModelStateJournal` resume on both Windows RTX 4060 & WSL2 Linux. |
| **5. Stages 11–18 Real-World Platform & Continuous OS Bootstrap** | Cross-Cloud Exact-$\mathbb{Q}$ Sheaf Coherence (`vl.cloud_coherence`), `ContinuousFleetEngine` WAL (`vl.fleet`), `FAB-16M` 16.7M-locus zero-trust mesh & NAT-proof WAN relay (`adapters.fab16m_mesh`), `VL-Lang` 5-stage calculus & $H^1$ cohomological surgery (`vl.vl_lang`), crash-safe FileVisor sessions & `QStarNavigator` (`vl.session`, `adapters.algosolve_bridge`), live sibling ecosystem bridges (`R-CPU`, `Structural-Vision`, `VL-Math`, `FileVisor`, `algosolve`), zero-import Visual Workbench (`web/workbench.html`), continuous hardware-agnostic `vl.bootstrap` (`vl boot`), and post-bootstrap NL plane (`vl.chat`, `/v1/chat`, `vl chat`) with plug-in hooks for `Virtual Layer Observer`, `VLD Genomic-Algebra`, and `vDNA-Lang`. | **24+ canonical schemas** audited zero-import by `audit.py` & `audit.mjs`; **15/15** Rust unit tests (`vl-core` + `vl-wasm`); **276+ pytest tests** across Stages 1–18; zero-float `vl.bootstrap-manifest.v1` & hash-chained `vl.chat-turn.v1` receipts. |

### Non-Negotiable Invariants

- **Fitted $\neq$ Certified**: Unwrapped prefixes (`FITTED`/`HYPOTHESIS`) are refused by `StructuralMemory` and `ReceiverHypervisor`.
- **Explicit Coordinate Frames**: Every `SemanticAddress` carries `(origin, stride, domain_id)` enforcing $k = (\tau - \tau_0)/s$ (`(tau - origin) % stride == 0`).
- **Zero-Copy Contiguous Native ABI**: `vl-core` accepts contiguous buffer pointers (`ndarray.ctypes.data` / `memoryview`), eliminating `ctypes` list-marshalling overhead.
- **Zero-Import Cross-Language Audit**: `verifiers/audit.py` (Python stdlib) and `verifiers/audit.mjs` (Node built-ins) verify **24+ schemas** across Stages 1–18 — including canonical metadata, Ed25519 quorums, continuity chains, e-graph rewrite proofs, sheaf cocycles, `SNC-001`, `NCR-007`, `PFG-001`, `TCN-002`, `vl.precision-enclosure.v1`, `vl.vi-consensus.v1`, `vl.lift-receipt.v1`, `vl.model-state-snapshot.v2`, `vl.procedural-model-genome.v1`, `vl.key-state-capsule.v1`, `vl.path-compute-receipt.v1`, `vl.gcpu-relay.v1`, `vl.workspace-coherence.v1`, `vl.hardware-realizer.v1`, `vl.fleet-dispatch.v1`, `vl.eg2-fleet-expansion.v1`, `vl.fab16m-mesh.v1`, `vl.vllang-execution.v1`, `vl.workbench-session.v1`, `vl.obstruction-route.v1`, `vl.internet-vi.v1`, and `vl.benchmark-scorecard.v1` — with **zero imports** from `vl`.

## Workspace Architecture

- `crates/vl-core/` — Zero-dependency Rust native nucleus (`cdylib` + `rlib`, native on both Windows `vl_core.dll` and Linux/WSL2 `libvl_core.so`, `11/11` Rust tests): FIPS 180-4 SHA-256, Kleene $\mathcal{K}_3$, 128-bit dual-derivation LCG jumps, $O(1)$ reversible cubic shear jumps, AVX2 Four-Russians $\mathbb{F}_2$ bit-matrix powering + symmetric native byte-program executor, FP64-widened AVX2 `vl_rms_norm_f32` & `vl_centered_rms_norm_f32`, OCP `F8_E4M3`+`UE8M0` dequantization, Birkhoff `Sinkhorn-Knopp` (`mHC`), atomic online Flash-Stream merges, `CKN-001` Rule 90 Frobenius navigation, single-pass $O(N)$ Rho-Orbit Atlas construction, Section 11 binary `VLKC` Key State Capsule stepping (`vl_capsule_step_binary`), and Section 12 zero-heap-allocation streaming Structural Vision (`vl_stream_vision_scan` + `vl_active_observer_batch_f64` with pure IEEE-754 deterministic `det_log2_f64`/`det_ln1p_f64`).
- `crates/vl-wasm/` — Import-free `wasm32-unknown-unknown` build (`18,366 B`, `WebAssembly.Module.imports(mod).length === 0`), supporting all 4 binary `VLKC` capsule kinds (`lcg_mod`, `cubic_shear_u32`, `affine_z32`/`rv32_block_z32`, `gf2_affine`/`rv32_block_gf2`) with strict Observable Time stride enforcement plus arbitrary-length streaming FIPS 180-4 SHA-256 (`vl_wasm_sha256_init`/`update`/`finish`).
- `web/` — Zero-import browser & Node ES module runtime (`web/vl_browser_runtime.mjs` + `web/index.html`) executing `vl_wasm.wasm` Key State Capsule navigation and independent strict-JSON `vl.key-state-capsule.v1` / `vl.path-compute-receipt.v1` auditing live inside web browsers (served over `/web/*` by `VLDaemonHTTPServer` with `X-Content-Type-Options: nosniff` and strict CSP).
- `crates/vl-cli/` — Native Rust selftest and symmetric GF(2) crossover benchmark CLI.
- `python/vl/` — Acyclic zero-mandatory-dependency control plane:
  - `canonical.py`, `triad.py`, `data_ground.py`, `accel.py`
  - `ground.py`, `law.py` (6-rung certifier including Rung-5 `kreg` + `find_coordinate_gf2`), `signal.py`, `sheaf.py`
  - `nonlinear.py` (`NCR-007`, `PFG-001`, `GEOMETRY-FIRST-002`, Word32 cubic shear & Toffoli/Fredkin, `NOC-001`, `SNC-001`)
  - `causal_kernel.py` (`CKN-001` Tiers A–D: sparse Frobenius Rule 90 $10^{18}$-step jumps, zero-algebra $O(N)$ Rho-Orbit Atlas with inverse & `"never"` proofs, Tier C Putnam Guard ANF growth, Tier D Late-Binding Causal Stream Monoid)
  - `symplectic.py` (`TCN-002` exact $\mathrm{SL}(2,\mathbb{F}_p)$ Weil/metaplectic quadratic Fourier transfer + BSGS inverse + `TCN-001` Theta-Cayley partial-observation discovery with permutation-null refusal)
  - `hankel.py` (`PBG-005` exact-rational Hankel predictive law from black-box trace probes + infinite-horizon commutation audit)
  - `perception.py` — Active Structural-Vision perception core: zero-dependency raw-format face-value adapters (`http`, `html` inert DOM, strict `json`, `table`, `text`, `bytes`, `auto`), deterministic `FeatureHasher` / `LatentField` / `AttentionPolicy`, two-timescale `ActiveStreamObserver` (`WARMUP`/`ROUTINE`/`INSPECT`/`NOVEL`), 4-identity `ModelGroundContract`, $O(\text{length})$ CAS-backed `ModelStateSnapshotV2` & durable LF-framed `CausalModelStateJournal`, and Lean-grounded `check_fiber_factorization` / `check_action_sufficiency`.
  - **Stage 9 & Stage 10 Pure Virtual Layer Core**:
    - `net_guard.py` — Zero-TOCTOU post-DNS IP-pinning SSRF / DNS-rebinding defense (`resolve_and_pin_url`, `pinned_http_request`) and strict TLS >= 1.2 / mutual-TLS contexts (`build_client_ssl_context`, `build_server_ssl_context`).
    - `capsule.py` — Universal Shareable Key State Capsule (`vl.key-state-capsule.v1` JSON + compact binary `VLKC` v1) spanning all 9 substrates with `verify_cross_interpreter_parity` across C11/RV32IM, Python, Rust native, Node WASM, and zero-import Browser WASM.
    - `stream_vision.py` — `NativeStreamingVisionObserver`, `benchmark_streaming_vision`, and `LiveStreamCapsuleLifter` driving native Rust `vl_stream_vision_scan` / `vl_active_observer_batch_f64` and real-time algebraic law lifting (`lcg_mod`, `affine_z32`) + honest regime-shift falsification over live OS process and TCP socket streams under strict `max_local_bytes` budgets.
    - `external_bus.py` — `ExternalSpaceMount` protocol (`FileRangeSpaceMount`, `MemoryMapSpaceMount`, `ProceduralExternalSpaceMount`, IP-pinned `HttpRangeSpaceMount`, authenticated TLS/mTLS `PeerDaemonSpaceMount`, and bounded-ring `LiveStreamSpaceMount` / `SubprocessStreamSpaceMount` / `SocketStreamSpaceMount`), strict byte-budgeted `ExternalMemoryBus`, and `ActivePathComputeFabric` (`stream_vision_reduce`, `word_xor_checksum`, `flash_stream_reduce`, `vmm_pullback`, `sheaf_vote_aggregate`, `mhc_birkhoff_mix`, `capsule_step`, plus Linux kernel `kernel_cbpf_byte_add` / `kernel_udp_decimation` / `kernel_l3_ttl_hop`) emitting `vl.path-compute-receipt.v1`.
    - `pure_vl.py` — `PureVirtualLayerEngine` & `run_pure_vl_multi_substrate_showcase` executing OS/RV32IM lifting, raw HTTP/HTML/JSON/CSV apps, external hybrid neural slices, and multi-hop daemon + kernel path compute simultaneously.
  - `authority.py`, `fabric.py`, `transit.py`, `compiler.py`, `continuous.py`
  - **Persistent Self-Routing Runtime**: `store.py` (crash-safe on-disk `DiskPageSpace` 4 KiB M1 pages + atomic `.vlpack` bulk segments + persistent range index, `PersistentStructuralMemory` compounding certified Grounds across sessions, `PersistentCasRegister`), `ir.py` (unified `VL-IR` `VLRouter` with 14 routes including `capsule_navigate`, `stream_vision`, `external_window`, `path_compute`), `daemon.py` (`VLDaemonRuntime`, local `VLDaemonHTTPServer`, `VLDaemonClient` including `/v1/ext/spaces`, `/v1/ext/window`, `/v1/ext/mount`, `/v1/path/execute`, `/v1/capsule/navigate`, `/v1/stream/scan`), and `mcp_server.py` (live MCP JSON-RPC 2.0 stdio server `protocolVersion: "2024-11-05"` including `vl_capsule_navigate`, `vl_stream_vision`, `vl_path_compute`).
  - **Live VI Operating Layer (`VL-VI`)**: `vi_protocol.py` (Ed25519-signed `vl.vi-claim.v1` Ground DAG, strict certified-vs-hypothesis lane separation, exact $\mathbb{Q}$ `CellularSheaf` $H^1$ consensus + persistent Byzantine quarantine + $2q>N$ Ed25519 quorum `vl.vi-consensus.v1`, and cross-model double-centered Linear CKA `CenteredGramRelationalSketch` with permutation-null control).
  - **Continuous OS Bootstrap & Post-Bootstrap NL Plane (`vl.bootstrap` + `vl.chat`)**: Resumable hardware-agnostic `VirtualLayerBootstrap` probing `vl-core`/`vl-wasm`/`CUDA`/`python_exact`, mounting `ExternalMemoryBus` + `PersistentStructuralMemory`, and launching `VLDaemon` + `ContinuousFleetEngine` + `MeshBroker` + `ConversationalPlane` (`/v1/chat`, `/v1/chat/history`, `/v1/bootstrap/status`) with plug-in hooks for `Virtual Layer Observer`, `VLD Genomic-Algebra`, and `vDNA-Lang`.
  - `__main__.py` — Live **31-command** CLI workbench (`status`, `verify`, `dogfood`, `navigate-ca`, `rho-atlas`, `symplectic`, `discover`, `compile-fsm`, `inspect-hf`, `daemon`, `mcp`, `route`, `infer`, `infer-moe`, `observe`, `inspect-model`, `synthesize-model`, `navigate-raw`, `capsule`, `stream-bench`, `path-compute`, `pure-vl-demo`, `session`, `mount`, `solve`, `run`, `audit`, `internet-vi`, `bench`, `boot`, `chat`).
- `adapters/` — Domain, OS, network, and external-model substrates lifted into the Virtual Layer:
  - `linux_net/` — Linux kernel `SO_ATTACH_REUSEPORT_CBPF` (`FAB-008`), connected UDP projection (`PATH-GROUND-002`), `IP_RECVTTL` (`PATH-GROUND-004`), unprivileged 3-namespace L3 IPv4 router hop (`run_unprivileged_l3_router_ttl_hop`, `delta_ttl = -1`), 3-namespace routed WAN-like authenticated TLS federation (`run_federated_netns_tls_path_compute`, `ns_edge -> ns_transit -> ns_core`), and `tc netem` preflight.
  - `rv32_boot/` — C11 + Python RV32IM VM with automatic basic-block Ground lifting (strictly separating pure $\mathbb{Z}/2^{32}\mathbb{Z}$ from pure $\mathbb{F}_2^{32}$) emitting portable binary `VLKC` capsules directly (`--emit-capsule`), `SparseClock`, `ROPool` COW, and freestanding i386 Multiboot QEMU kernel (`vl-boot.elf`).
  - `algebra_sat/` — Four-Russians GF(2) byte compiler, dual Krylov quotient, proof-CRDT `Replica`, A17 `language-excluded` 2-SAT obstruction router, `MMG-001`, and `TSP-007`.
  - `intelligence/` — External model & raw-app substrate:
    - `weight_store.py` — Unified `WeightProvider` protocol (`ExternalBusSafetensorsWeightProvider` unifying sharded models directly onto `ExternalMemoryBus`; `UniversalHttpWeightProvider` supporting `BF16`/`F16`/`F32`/`FP8`+`_scale_inv`/`UE8M0` raw byte prefetch, `NVFP4`/`MXFP4`, `AWQ`/`GPTQ`, fused 3D MoE expert slicing; `ProceduralGroundWeightProvider` with zero-materialization `StructuralLinearOperator`), `ProceduralModelGenome` (`vl.procedural-model-genome.v1` $\Sigma_X$ activation-weighted SVD + metric coordinate-descent teacher-to-procedural compiler & zero-download seed hybrid synthesizer), 5-axis 2026 frontier architecture registry (`inspect_model_architecture` + 8 GB VRAM feasibility budgeter), and composable `GDN`, `ShortConv`, causal `conv1d`, static Birkhoff `mHC`, and exact 4-stream dynamic `hc_lowrank` `mHC` (`realize_dynamic_hc_lowrank_mhc` & `realize_hc_lowrank_mixer_collapse` matching `Qwen/Qwen3.8-Flash-Next-FP8`).
    - `inference.py` — `ShardedSafetensorsRangeMemory` (keep-alive HTTPS pool + `DiskPageSpace` CAS + row-sliced embeddings + raw byte-span prefetch) and `StreamingTransformerEngine` supporting `ExternalBusSafetensorsWeightProvider`, `UniversalHttpWeightProvider`, & `ProceduralGroundWeightProvider`, per-layer 2026 hybrid `GQA`/`GDN` (unfused & 2026 Qwen3.5/3.8 fused `in_proj_qkv`+`A_log`/`dt_bias`+`in_proj_z`+`norm`+shared expert)/`ShortConv`/`MLA` + full 24-layer LFM3 & full 48-layer `qwen4_exp` 4-stream `hc_lowrank` `mHC` dispatch, exact-bound inline certified `InlineProjectionLifter` & `InlineMoERouterLifter`, `CausalModelStateJournal` `checkpoint_causal_state`/`restore_causal_state` bit-identical resume across both dense and 48-layer sparse MoE (`96` causal state tensors), sparse Top-$k$ MoE streaming, rational `vl.precision-enclosure.v1` adaptive escalation & deferred-KV early exit, and `LocalModelVIAgent`.
    - `lifting_and_distill.py` — Five-Tier `VirtualLayerModelLifter` (Tier 0 CAS pin $\to$ Tier 1 Fiber Quotient $\to$ Tier 2 Exact Rational Hankel $\to$ Tier 3 Cross-Axis Certified Subspace $\to$ Tier 4 Certified Teacher Fallback emitting `vl.lift-receipt.v1`), sheaf-audited `MultiModelTraceHarvester`, `RawFormatVLStudent`, dual-head Relational Graph-Attention `RawFormatVLNavigator` (scale-invariant lexical unit-intention alignment features + exact analytical backprop, atomic-replace RTX CUDA pool mount, CAS-verified `DiskPageSpace` persistence, `ProceduralModelGenome` export), strict RFC-6454 origin-scoped `OriginCookieJar`, and closed-loop receiver-governed `AutopoieticRawNavigator` over live multi-hop authenticated CSRF/session raw HTTP/HTML/Form-URL-encoded/JSON/CSV/binary workflows with privacy-preserving `EffectLedger` WAL receipts & zero-duplicate-POST CAS restart replay.
    - `__init__.py` — `Qwen3`/`Qwen3-MoE`/`Llama`/`Qwen2`/`GLM4`/`DeepSeek-V4.1`/`GLM-5.3` realizers, partial-rotation `apply_rotary_emb`, `SHAPE-007/009/010`, zero-training `compile_fsm_to_neural` + bit-exact `widen_block_dyadic` / `insert_identity_depth`, M1 `LoRAMorphism`, and `HostedModelSubagent`.
  - `cuda/` — Optional `nvcc` CUDA 12.4 GPU kernels (`vl_cuda_kernels.cu`: 4-stream concurrent arena pool, 2D/1D grid-stride tiled SGEMM, FP64-accumulated parallel RMSNorm, arbitrary-$D$ causal Online Flash-Stream Monoid, VRAM-resident FP32, per-row INT8, vectorized group-128 INT4, and native FP4 `E2M1` (`NVFP4`/`MXFP4`) warp-reduced GEMV + tiled GEMM kernels, and thread-safe atomic-replace byte-budgeted LRU `VramResidentPool` with batch-size-invariant `SGEMV` CPU fallback).
- `verifiers/` — Standalone zero-import cross-language verifiers (`audit.py` and `audit.mjs`, **14** bundle schemas).
- `tests/` — Phase 0–13 verification suites (`89` passed / `1` platform skip Windows pytest, `89` passed / `1` platform skip WSL2 Linux pytest, `11` Rust tests on both OSes, C11 RV32IM + QEMU Multiboot suite).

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
PYTHONPATH="python:." python -m vl capsule --substrate lcg_mod --steps 1000000
PYTHONPATH="python:." python -m vl stream-bench --mb 16.0 --window 512 --max-local-bytes 65536
PYTHONPATH="python:." python -m vl path-compute
PYTHONPATH="python:." python -m vl pure-vl-demo --bench-mb 4.0
PYTHONPATH="python:." python -m vl boot --once
PYTHONPATH="python:." python -m vl chat "discover 3,10,17,24,31 jump 1000"
PYTHONPATH="python:." python -m vl bench --markdown

# 4. Run complete Phases 0-13 verification suite (zero warnings)
python -W error::RuntimeWarning -W error::SyntaxWarning -m pytest -v

# 5. (Linux / WSL2) Run C11 RV32IM lifter & QEMU i386 Multiboot bare-metal tests
make -C adapters/rv32_boot clean test boot-test
```
