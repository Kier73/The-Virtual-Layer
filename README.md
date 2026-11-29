# The Virtual Layer

**The Virtual Layer** is a hardware-agnostic computational architecture that translates raw byte windows, state-space laws, non-linear operator lifts, and conventional machine execution into verifiable, receiver-governed state-space navigation.

Rather than unconditionally executing every intermediate step or delegating authority to untrusted communication paths, The Virtual Layer separates **observation**, **certified mathematical law**, **cost-bounded intention compilation**, and **receiver-owned execution authority**:

$$\text{Raw Bytes / Signals} \xrightarrow{\text{DataGround / Lens}} \text{Typed Evidence} \xrightarrow{\text{Law / Lift Certifier}} \text{Admitted Ground} \xrightarrow{\text{Intention / E-Graph}} \text{Minimal Realizer} \xrightarrow{\text{Hypervisor + Quorum}} \text{Verified Receipt} \cup \text{Refusal}.$$

## Repository Layout

- [`The Virtual Layer/`](The%20Virtual%20Layer/) — Consolidated multi-language implementation workspace:
  - `crates/vl-core` — Zero-dependency Rust native nucleus (`cdylib` + `rlib`, compiled natively on both Windows `vl_core.dll` and Linux/WSL2 `libvl_core.so`): FIPS 180-4 SHA-256, Kleene $\mathcal{K}_3$, 128-bit dual-derivation LCG jumps, Four-Russians $\mathbb{F}_2$ bit-matrix powering, $O(1)$ reversible cubic shear jumps, contiguous zero-copy FP64-widened AVX2 `rms_norm_f32` / `centered_rms_norm_f32`, `F8_E4M3`+`UE8M0` dequantization, Birkhoff `Sinkhorn-Knopp` (`mHC`), streaming Flash-Attention log-sum-exp monoids, `CKN-001` Rule 90 Frobenius navigation, and single-pass $O(N)$ Rho-Orbit Atlas builder.
  - `crates/vl-wasm` — Import-free `wasm32-unknown-unknown` build of the algebraic/cryptographic nucleus (`imports === 0`).
  - `crates/vl-cli` — Native Rust CLI inspector and benchmark driver.
  - `python/vl/` — Acyclic zero-mandatory-dependency Python control plane (`canonical`, `triad`, `data_ground`, `accel`, `ground`, `law`, `signal`, `sheaf`, `nonlinear`, `causal_kernel` `CKN-001` Tiers A–D, `symplectic` `TCN-001/002` `SL(2, F_p)` Weil transfer & Theta-Cayley discovery, `hankel` `PBG-005` exact-rational Hankel predictive law, `authority`, `fabric`, `transit`, `compiler`, `continuous`, Wedge A `store`/`ir`/`daemon`/`mcp_server`, Wedge B `vi_protocol` persistent VI cognitive substrate, and 14-command `__main__` workbench CLI).
  - `adapters/` — Substrate & domain adapters (`linux_net`, `rv32_boot` C11 RV32IM + Multiboot + Basic-Block Ground Lifter, `algebra_sat`, `intelligence` with single-file/multi-shard `BF16`/`F16` HTTP `Range:` `DiskPageSpace` CAS streaming, real multi-layer dense & Top-K MoE inference, rational `ErrorEnclosureCertificate` adaptive precision & deferred-KV early exit, `LocalModelVIAgent`, `SHAPE-010`, and zero-training FSM-to-ReLU synthesis, and `cuda` 4-stream + VRAM-resident FP32/INT8 RTX CUDA 12.4 kernels).
  - `verifiers/` — Zero-import cross-language standalone auditors (`audit.py` and `audit.mjs`, verifying 9 bundle schemas including `vl.vi-consensus.v1`, `vl.precision-enclosure.v1`, and `vl.symplectic-ray.v1`).
  - `tests/` — Co-located Phase 0–8 unit, differential, crossover, crash-recovery, multi-stream GPU, persistent daemon/MCP, dense/MoE inference, and adversarial verification suites.

