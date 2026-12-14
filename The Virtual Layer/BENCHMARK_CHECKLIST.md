# VLD-GTN-V.I. Capability & Roadmap Benchmark Checklist

> **Canonical Mirror:** Synced with Google Doc [`VLD_GTN_VI_UNIFIED_ARCHITECTURE_AND_BUILD_PLAN.md`](https://docs.google.com/document/d/1V4SaMdO3VfWIf0NqLKxoNb2ojhkcQFKEa82lpiHFmDE/edit) (Section 9) and Google Drive folder [`The Virtual Layer`](https://drive.google.com/drive/folders/1DRPMajOdwmf5hU6hpTD-AxadCZ61pml4).
> **Baseline Sync Commit:** `892dbf1` (2026-12-14) — Phase-0 ABI lock, hardened 5-stage Capstone Pipeline, GTN v2.2 C11 frontier patches (`conn02–conn07`, Doc 15, `B17`), and unified B1–B5 gates (29/29 passing).

Status legend: `[x]` Verified by automated tests | `[~]` Partially verified / hardening in progress | `[ ]` Open build target

---

## 1. Immediate Capabilities

- [x] **IC-1 — Models Distributed as Links, Not Downloads**
  - **Target invariant:** $S_{\text{checkpoint}} \in [500\text{ GB}, 1.5\text{ TB}] \mapsto S_{\text{seed}} \in [20, 180]\text{ KB}$ (Tier-0 `.gtns`) or $[25, 100]\text{ MiB}$ (Tier-1 Hot-Spine), streaming sparse/MoE byte ranges over HTTP 206 with strong-ETag `If-Match` and automatic **HTTP 412 fail-closed refusal** on any 1-byte remote mutation.
  - **Verified evidence:** `The Virtual Layer/tests/test_phase0_abi_and_capstone_b1_b5.py` (`test_b4_fail_closed_http_412_etag_drift`, `test_b4_fail_closed_weak_or_missing_etag_and_custom_url`, `test_b4_fail_closed_truncated_and_overlapping_safetensors_shards`), `VL-64` promoted `qwen3_5` & `deepseek_v41` numeric adapters (`test_b2_vl64_promoted_qwen35_and_deepseek_v41_multiturn_q16`).
  - **Remaining hardening:** Browser WASM tab live demo loading a Tier-0 `.gtns` seed over Range+ETag.

- [~] **IC-2 — Forensically Auditable AI for High-Stakes Domains**
  - **Target invariant:** `FP_COMPUTE_COUNT == 0`, 6-substrate bit-exact parity ($R_{\text{py}} = R_{\text{c11}} = R_{\text{rust}} = R_{\text{wasm}} = R_{\text{verilog}} = R_{\text{wgsl}}$), `(I*)^8` holonomy seals (`seal_schema_id=1..4`), and compact offline-verifiable forensic receipts proving $(M, x) \mapsto y$ deterministically.
  - **Verified evidence:** Zero-float Q16.16 boundary parity across 4 repos, Rust/Python Q16.16 parity, WGSL zero-float static audit, Python + Node.js standalone dual-auditor parity (`audit.py` + `audit.mjs`), `seal_schema_id=1..4` cross-repo interop.
  - **Remaining hardening:** Automated `objdump`/`readelf --strict-binary` CI artifact + single-command 6-substrate equivalence receipt bundle.

- [x] **IC-3 — Honest Refusal Instead of Confident Hallucination**
  - **Target invariant:** Conflicting signals preserved as exact-$\mathbb{Q}$ cellular sheaf $H^1 \neq 0$ obstructions; low-margin states trapped in Kleene $K_3$ (`UNKNOWN`); system isolates the exact dissenting observer/shard and emits the minimal disambiguation observation request needed to drive $H^1 \to 0$.
  - **Verified evidence:** `test_b4_fail_closed_sheaf_h1_contradiction_quarantine`, `test_phase0_k3_enum_and_vld_indeterminate_normalization`, and `test_ic3_h1_quarantine_isolates_dissenting_observers_and_minimal_probe` (`diagnose_h1_obstruction` emitting `dissenting_observers`, `conflicting_edges`, and `minimal_disambiguation_request` in strictly zero-float canonical receipts).

- [x] **IC-4 — Cryptographically Policed Agent Sandboxes**
  - **Target invariant:** Causal execution order packed into a 64-bit $(I^*)^8$ word checked in $\sim 42\text{ ns}$ alongside `seccomp-bpf`; out-of-order tool chains ($g_A g_B \neq g_B g_A$), replayed capabilities, or prompt-injected privilege escalations fail closed before mutating state.
  - **Verified evidence:** `test_b4_fail_closed_istar_holonomy_sticky_trap` and `test_ic4_istar_causal_sandbox_guard_non_abelian_order_and_anti_replay` (`IStarCausalSandboxGuard` proving non-Abelian order sensitivity, `TRAP_ISTAR_ORDER_VIOLATION`, and monotonic capability/epoch anti-replay `TRAP_CAPABILITY_REPLAY` in `run_capstone_pipeline`).

---

## 2. Mid-Term Shifts (Closed Loop & Native Tier-2 Scale)

- [x] **MT-1 — Composable, Zero-Forgetting "Skill Cartridges" (`.gtnd` Overlays)**
  - **Target invariant:** Frozen verified base `.gtn` + mount/unmount of cryptographically bound `.gtnd` domain overlays; $2I$-twisted sheaf superposition verifies $H^1 = 0$ at mount time; clean revocation restores bit-exact base state ($\Delta_{\text{base}} = 0$).
  - **Verified evidence:** `SAVCE/verifiers/gtnd_polyploid_gate2a.py` (`admit_task_overlay`, `compose_overlays`, `revoke_task_overlay`, `verify_base_binding`), `test_b3_savce_gtnd_polyploid_zero_forgetting`, `test_mt1_skill_cartridge_compose_conflict_refusal_and_clean_revocation`, and `test_mt1_cross_repo_skill_cartridge_receipt_zero_float_canonical`.

- [~] **MT-2 — Permanent Software Longevity ("Write Once, Run on Any Silicon")**
  - **Target invariant:** `.vdnat` v2.2 execution graph embedded inside `.gtns` container; zero PyTorch/CUDA/vendor runtime coupling; bit-identical execution across browser WASM, RISC-V, WebGPU, and FPGA.
  - **Verified evidence:** `.gtns` + `.vdnat` dual-auditor schemas (`audit.py` + `audit.mjs`), Verilog Q16.16 tie-to-even RTL (`vdna_q16_mul_tie_even.v`), zero-import WASM (`vdna_vm_v3.wasm`, `vlk.wasm`), WGSL zero-float audit.
  - **Remaining target:** End-to-end embedded `.vdnat`-inside-`.gtns` execution parity test across Python, C11, Rust, and WASM.

- [~] **MT-3 — Autonomous Edge Swarms on Tiny Power Budgets**
  - **Target invariant:** L1/L2-cache-resident Native Tier-2 models; local continual learning via 168-byte CoW deltas (`SAV7 WAL64`); KB-scale `KeyStateCapsules` over low-bandwidth links (`R-CPU`) rejecting poisoned peer updates via sheaf $H^1$.
  - **Verified evidence:** Tri-modal Tier-2 trainer (`VLD Genomic-Algebra/src/vld_genomic_algebra/trimodal_tier2.py`), 168B WAL64 compactor (`SAVCE`), `R-CPU` bridge.
  - **Remaining target:** Multi-node edge swarm simulation exchanging KB `KeyStateCapsules` with injected poisoned peer updates rejected at $H^1 \neq 0$.

- [ ] **MT-4 — Compute-by-Navigation Instead of Brute-Force Replay**
  - **Target invariant:** GTN + `Navigable-Compute` + certified Carleman–Koopman depth-skipping; $O(\log N)$ jumps with zonotope error-bound fallback to exact step-by-step execution and an **independent external checker** (`independent_checker=True`).
  - **Next build target:** Close Section 8.3 gap by wiring an independent external verifier into `Navigable-Compute` synthesis verification + certified Carleman–Koopman zonotope-fallback benchmark test.

---

## 3. How Far It Can Be Taken (Long-Term Frontier)

- [ ] **LT-1 — The Web as One Addressable, Verifiable Computer**
  - `Filevisor` + `VL-64` + `E-CPU` turning public datasets, weight shards, and streams into an ETag-pinned Virtual Ground; lifting verified mathematical laws into local Structural Memory and sharing proof-carrying capsules across peers.
- [ ] **LT-2 — Floating-Point-Free Silicon**
  - Multiplier-free Sylvester FWHT + integer Q16.16/ternary arithmetic + 16 KiB L1 Cayley LUT taped out as deterministic, low-wattage, radiation-tolerant silicon.
- [ ] **LT-3 — Proof-Carrying Intelligence**
  - Closing the loop with `VL-MATH` (Lean 4.36.0, 0 `sorry`/clean `#print axioms`): emitting machine-checkable certificates alongside synthesized code/plans/hypotheses, or an explicit mathematical witness of the missing premise.

---

## 4. Reality Checks & Open Scientific Frontiers

- [ ] **RC-1 — The Shannon Wall Is Real**
  - Tier-0 `.gtns` seeds virtualize high-entropy pretrained weights rather than compressing them beyond Shannon entropy. Benchmark and log the exact WAN-streaming vs. local-NVMe crossover curve for sparse vs. dense repeated generation.
- [ ] **RC-2 — Native Tier-2 Expressivity at Scale**
  - Demonstrate that natively trained genomic-coordinate architectures and $2I$-sheaf polyploid overlays scale from KB-range proofs of concept to broad, messy, multimodal reasoning without losing the generality of dense FP16 models.
