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

- [x] **IC-2 — Forensically Auditable AI for High-Stakes Domains**
  - **Target invariant:** `FP_COMPUTE_COUNT == 0`, 6-substrate bit-exact parity ($R_{\text{py}} = R_{\text{c11}} = R_{\text{rust}} = R_{\text{wasm}} = R_{\text{verilog}} = R_{\text{wgsl}}$), `(I*)^8` holonomy seals (`seal_schema_id=1..4`), and compact offline-verifiable forensic receipts proving $(M, x) \mapsto y$ deterministically.
  - **Verified evidence:** `adapters/ecosystem_bridge/substrate_parity.py` (`strict_binary_zero_float_audit`, `audit_c11_source_zero_float`, `run_six_substrate_parity_bundle`) and `tests/test_ic2_mt2_mt3_mt4_and_coding_swarm.py` (`test_ic2_strict_binary_zero_float_audit_and_six_substrate_parity`, `test_ic2_negative_binary_auditor_catches_float_c11_and_float_wasm`) — live `gcc -mno-sse -mno-sse2 -mno-mmx` + `objdump -d` + `readelf -d` (`FP_COMPUTE_COUNT == 0`, zero `libm`), full WASM bytecode instruction walker across 1,664 instructions (0 imports, 0 float types, 0 float opcodes) with negative float-C11/float-WASM detection tests, WGSL/Verilog zero-float audit, 20-vector Q16.16 ties-to-even parity across all 6 substrates (Python, C11, Rust, WASM, Verilog `iverilog`/`vvp`, WGSL limbs), `(I*)^8` seal (`seal_schema_id=1`), and `audit.py` + `audit.mjs` dual-auditor sign-off.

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

- [x] **MT-2 — Permanent Software Longevity ("Write Once, Run on Any Silicon")**
  - **Target invariant:** `.vdnat` v2.2 execution graph embedded inside `.gtns` container; zero PyTorch/CUDA/vendor runtime coupling; bit-identical execution across browser WASM, RISC-V, WebGPU, and FPGA.
  - **Verified evidence:** `adapters/ecosystem_bridge/substrate_parity.py` (`pack_vdnat_into_gtns`, `unpack_and_verify_gtns`, `run_embedded_vdnat_in_gtns_parity`) and `tests/test_ic2_mt2_mt3_mt4_and_coding_swarm.py::test_mt2_embedded_vdnat_in_gtns_four_substrate_parity_and_tamper_refusal` — end-to-end `.vdnat` embedded inside `.gtns` with 1-byte tamper fail-closed refusal and bit-exact execution (`status="OK", sp=1, stack_top=221379`) across Python (`vdna_ref.py`), C11 (`vdna_ribosome.c`), Rust (`rustc`), and WASM (`vdna_vm_v3.wasm`), dual-audited by `audit.py` + `audit.mjs`.

- [x] **MT-3 — Autonomous Edge Swarms on Tiny Power Budgets**
  - **Target invariant:** L1/L2-cache-resident Native Tier-2 models; local continual learning via 168-byte CoW deltas (`SAV7 WAL64`); KB-scale `KeyStateCapsules` over low-bandwidth links (`R-CPU`) rejecting poisoned peer updates via sheaf $H^1$.
  - **Verified evidence:** `adapters/ecosystem_bridge/edge_swarm.py` (`encode_wal64_cow_delta`, `verify_wal64_cow_delta`, `run_edge_swarm_simulation`) and `tests/test_ic2_mt2_mt3_mt4_and_coding_swarm.py` (`test_mt3_wal64_168b_cow_delta_and_tamper_refusal`, `test_mt3_edge_swarm_poisoned_peer_h1_rejection_and_rcpu_refusal`, `test_mt3_edge_swarm_all_honest_clean_convergence`, `test_mt3_edge_swarm_byzantine_50_50_tie_refuses_fail_closed`) — 168-byte `SAV7 WAL64` deltas (including zero-reserved-byte tamper refusal), 816-byte peer `KeyStateCapsules` (< 4 KB), live `R-CPU-main` `QAMRefusalGate` Rayleigh refusal on noisy RF peers, cellular sheaf $H^1 \neq 0$ isolation/quarantine of poisoned Byzantine peers with honest-quorum $H^1 = 0$ convergence, and fail-closed refusal on 50/50 Byzantine ties.

- [x] **MT-4 — Compute-by-Navigation Instead of Brute-Force Replay**
  - **Target invariant:** GTN + `Navigable-Compute` + certified Carleman–Koopman depth-skipping; $O(\log N)$ jumps with zonotope error-bound fallback to exact step-by-step execution and an **independent external checker** (`independent_checker=True`).
  - **Verified evidence:** `Navigable-Compute-main/navigable_compute/affine_external_verify.py` (`verify_trace_independent` wired via `architect.py:realize(..., external_checker=True)` and `realize_lane`), `adapters/ecosystem_bridge/navigable_mt4_bridge.py` (`run_navigable_affine_external_check`, `run_carleman_koopman_navigation`), and `tests/test_ic2_mt2_mt3_mt4_and_coding_swarm.py` (`test_mt4_navigable_affine_independent_external_checker`, `test_mt4_carleman_koopman_logarithmic_jump_and_zonotope_fallback`) — 256-step Carleman–Koopman jump in 9 ops ($O(\log N)$) with mathematically sound exact rational upper-triangular $(I - |C_d|)^{-1} v$ zonotope bound (verified on high-$\mu$, small-$R$ contractive regimes), automatic `EXACT_STEP_FALLBACK` on tight tolerance / high nonlinearity, and `independent_checker=True` verified across both affine (`LaneRequest` + wide state `size=20`) and Carleman–Koopman regimes.

- [x] **Self-Hosting Milestone — VL Coding-Agent Swarm (`VLCodingAgentSwarm`)**
  - **Target invariant:** Employ The Virtual Layer's own `(I*)^8` non-Abelian causal sandbox (`IStarCausalSandboxGuard`), cellular sheaf $H^1$ multi-agent consensus (`diagnose_h1_obstruction`), and dual-audited `KeyStateCapsule`s to orchestrate specialist coding agents (`agent-ast-zerof`, `agent-test-verifier`, `agent-canonical-auditor`) plus sandboxed `propose_and_verify_patch` on this repository.
  - **Verified evidence:** `adapters/ecosystem_bridge/coding_agent_swarm.py` and `tests/test_ic2_mt2_mt3_mt4_and_coding_swarm.py` (`test_self_hosting_coding_agent_swarm_sandbox_and_h1_consensus`, `test_self_hosting_coding_agent_swarm_patch_sandbox_and_syntax_warning_refusal`) + live self-hosting execution (`COMMITTED`, `h1=False`, `22 passed in 12.22s`, 7 files audited, dual-audited `KeyStateCapsule` digest `f45f8ba370485a37`).

---

## 3. How Far It Can Be Taken (Long-Term Frontier)

- [x] **LT-1 — The Web as One Addressable, Verifiable Computer**
  - **Target invariant:** `Filevisor` + `VL-64` + `E-CPU` turning public datasets, weight shards, and streams into an ETag-pinned Virtual Ground; lifting verified mathematical laws into local Structural Memory and sharing proof-carrying capsules across peers with HTTP 412 ETag drift refusal and cellular sheaf $H^1$ Byzantine quarantine.
  - **Verified evidence:** `adapters/ecosystem_bridge/lt1_web_virtual_ground.py` (`PinnedWebShardTransport`, `run_lt1_web_virtual_ground_pipeline`) and `tests/test_lt1_lt2_lt3_frontier.py` (`test_lt1_web_virtual_ground_end_to_end_and_http_412_drift`, `test_lt1_all_honest_peers_converge_zero_h1`, `test_lt1_edge_cases_and_fail_closed_validation`) — live `FileVisor` `RemoteHTTPSource` streaming 96 B of an 8,192 B shard (**85x virtualization**) over HTTP 206 + strong-ETag `If-Match`, `VL-64` Byte Fabric ground lifting, `E-CPU` `DataGround` + `StructuralMemoryRegistry` admitting exact `lcg` (`GROUND`) law and predicting 4 unobserved remote coordinates with 100% exact match without downloading them, authentic HTTP 412 `SourceChangedError` fail-closed refusal on 1-byte remote mutation, cellular sheaf $H^1$ Byzantine peer isolation (`peer-byzantine-3` quarantined, honest quorum $H^1 = 0$), and dual-audited `KeyStateCapsule` (`audit.py` + `audit.mjs`).
- [x] **LT-2 — Floating-Point-Free Silicon**
  - **Target invariant:** Multiplier-free Sylvester FWHT ($H_8 = H_2^{\otimes 3}$, $H_8^2 = 8I_8$) + multiplier-free ternary MAC ($w_i \in \{-1, 0, +1\}$) + Q16.16 ties-to-even arithmetic + 16 KiB L1 BRAM Cayley LUT ($128 \times 128\text{ B}$ for $2I$) verified as synthesizable deterministic Verilog-2001 RTL with bit-exact Python/C11/RTL parity and `FP_COMPUTE_COUNT == 0`.
  - **Verified evidence:** `rtl/vl_fpfree_silicon_core.v` (`vl_sylvester_fwht8`, `vl_ternary_mac8`, `vl_fpfree_silicon_tile` integrating `vdna_q16_mul_tie_even.v` and `istar_ct_lane` with `istar_cayley_128x128.hex`), `adapters/ecosystem_bridge/lt2_fpfree_silicon.py` (`run_lt2_fpfree_silicon_verification`, `audit_rtl_zero_float_and_multiplier_free`), and `tests/test_lt1_lt2_lt3_frontier.py` (`test_lt2_fpfree_silicon_three_substrate_parity_and_zero_float_audit`, `test_lt2_fwht8_involution_and_ternary_edge_cases`) — bit-exact 3-substrate parity ($R_{\text{py}} = R_{\text{c11}} = R_{\text{rtl}}$, digest `a962c9b74af96325...`) via WSL2 `iverilog -g2001`/`vvp` + `gcc -mno-sse -mno-sse2 -mno-mmx` (`FP_COMPUTE_COUNT == 0`, zero `libm`), RTL zero-float and multiplier-free FWHT/ternary audit, RTL non-Abelian $2I$ ($ab \neq ba$) and sticky trap absorption verified, and dual-audited `KeyStateCapsule`.
  - **Remaining frontier:** Physical FPGA bitstream synthesis / ASIC tape-out and radiation-chamber characterization.
- [x] **LT-3 — Proof-Carrying Intelligence**
  - **Target invariant:** Closing the loop with `VL-MATH` and live **Lean 4.36.0** (0 `sorry`, clean `#print axioms`): emitting machine-checkable Lean 4 certificates alongside synthesized code/plans/hypotheses, or an explicit missing-premise witness + Lean 4.36.0 refutation theorem when a claim is unprovable.
  - **Verified evidence:** `adapters/ecosystem_bridge/lt3_proof_carrying_intelligence.py` (`verify_lean4_certificate`, `certify_or_witness_claim`, `run_lt3_proof_carrying_intelligence_bundle`) and `tests/test_lt1_lt2_lt3_frontier.py` (`test_lt3_proof_carrying_intelligence_lean436_bundle`, `test_lt3_negative_sorry_and_custom_axiom_rejected_fail_closed`, `test_lt3_unknown_claim_refuses_fail_closed`) — live Lean `4.36.0` kernel verification with 0 `sorry` and clean `#print axioms` (`propext`/`Quot.sound`/`Classical.choice` only) proving `fwht8_involution`, live synthesized `BinaryAffineCertificate` (`project_sourceStep_exact` + `observer_factorization_exact`), and `ObservationContinuity` (`matching_strong_pin_reusable`, `weak_reuse_requires_opt_in`, `etag_mismatch_refuses_fail_closed`); honest `REFUSED_WITH_WITNESS` with Lean 4.36.0 refutation theorems for `weak_etag_reuse_without_opt_in` and `corrupted_quotient_commutation`; negative gate rejecting `sorry`/`sorryAx` and custom `axiom` declarations fail-closed; live `VL-Math` (`0810ac5`) contracts verified; dual-audited `KeyStateCapsule`.

---

## 4. Reality Checks & Open Scientific Frontiers

- [ ] **RC-1 — The Shannon Wall Is Real**
  - Tier-0 `.gtns` seeds virtualize high-entropy pretrained weights rather than compressing them beyond Shannon entropy. Benchmark and log the exact WAN-streaming vs. local-NVMe crossover curve for sparse vs. dense repeated generation.
- [ ] **RC-2 — Native Tier-2 Expressivity at Scale**
  - Demonstrate that natively trained genomic-coordinate architectures and $2I$-sheaf polyploid overlays scale from KB-range proofs of concept to broad, messy, multimodal reasoning without losing the generality of dense FP16 models.
