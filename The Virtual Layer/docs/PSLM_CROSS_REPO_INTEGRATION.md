# PSLM cross-repository integration map

**Status:** architecture review completed 2026-12-31. The PSLM core, runtime, agent, MCP, and frontier test suites pass in the pinned FileVisor-enabled CI environment. The integrations below distinguish existing, demonstrated capabilities from proposed adapters; no cross-repository capability is treated as connected merely because its repository is present.

## Integration principle

PSLM should remain a semantic construction and inference layer, not become a universal intermediate language for every Virtual Layer subsystem. Reuse the existing source, observer, procedure, and execution contracts at explicit boundaries. Each boundary must identify:

- source and target representation, schema, and content identity;
- the observation projection whose meaning must be preserved;
- context, preconditions, invariants, and verifier;
- resource limits and receiver-side authority requirements;
- effect and replay classification; and
- evidence scope (one case, a finite domain, or a proved general law).

This follows E-CPU's existing [Semantic Translation Contracts](https://github.com/Kier73/E-CPU/blob/main/docs/SEMANTIC_TRANSLATION.md). A paired observation check proves equality only for its pinned case; it is not a universal translator proof or backend-correctness proof.

## Existing PSLM substrate

The current implementation in [The Virtual Layer](https://github.com/Kier73/The-Virtual-Layer) includes:

- typed semantic propositions and source pins;
- a sheaf truth auditor with K3 true/false/unknown resolution;
- incremental Horn closure and MDL/DRed pruning;
- spectral/manifold representations;
- live bounded web observation and epistemic foraging;
- streaming novelty observation, state capsules, and vision bridge;
- agent IR, line-oriented DSL, MCP surface, and receipt audit;
- frontier experiments including swarms, proof/certificate work, delta exchange, and dynamical monitoring.

The focused CI suite now passes 28 tests with the pinned FileVisor runtime. The agent boundary rejects duplicate/unknown DSL arguments and malformed booleans. Refused or aborted operations propagate to a DEGRADED result and matching receipt. Encoded hostile HTML is sanitized before semantic extraction. Binary vision chunks now default to opaque observation; only explicitly declared textual media is sent to the semantic compiler, with bounded base64 input support.

## High-value connections

### 1. PGI-002: induced procedural vocabulary

Source: [In-Formation-Space PGI-002](https://github.com/Kier73/In-Formation-Space/blob/main/experiments/ground-intelligence/PGI-002.md).

PGI-002 has a typed callable language of observation pullbacks, cross-context motif induction, bounded skill composition, and independent whole-domain checking over admitted mathematical Views. Its reported held-out experiments distinguish learned vocabulary from primitive baselines and explicitly state that repeated demonstrations on one source identity do not create independent support.

**Proposed connection:** use retained PGI skills as candidate observation procedures for PSLM's epistemic foraging controller. A PSLM goal should first be represented as a declared observation intention; a PGI skill may propose a sequence of reads/pullbacks; the receiver then verifies the source View, skill expression, ordinal, and resulting target independently. Only then may the skill be admitted to reusable procedural memory.

Do not convert a PGI skill into an ordinary semantic triple or equate its mathematical proof with truth of a web claim. The bridge needs a typed procedure reference and a translation contract.

### 2. PGT-002: partial-observation discipline

Source: [In-Formation-Space PGT-002](https://github.com/Kier73/In-Formation-Space/blob/main/experiments/procedural_ground_training/PGT-002.md).

PGT-002 deliberately separates the partial observations available to a student from a complete-domain teacher. Its results show that a learned predictor can be useful while still failing to beat the partial symbolic planner in-family. Active counterexamples improve recovery, but a hypothesis grammar can emit incorrect candidate mappings outside its declared class. The implementation correctly marks those as candidates, not receiver-admitted results.

**Proposed connection:** use PGT-002's observation-selection and version-space methods to improve PSLM's read planning, not to promote model predictions into facts. Unknown or ambiguous source claims remain K3 UNKNOWN until a receiver-held proof, qualified source observation, or explicitly bounded finite-domain certificate resolves them.

### 3. PFI-001: problem-formed interpreters

Source: [VL-I PFI-001](https://github.com/Kier73/VL-I/blob/main/docs/PROBLEM_FORMED_INTERPRETER_PFI001.md).

PFI-001 constructs a compact interpreter from an exact binary-affine source and a requested observer, using a minimal future-observer quotient. It independently verifies the generated transition and observer circuits.

**Proposed connection:** when a PSLM task is repeatedly observing a source that has a qualified finite or affine transition model, use PFI-001 to derive a task-specific observer/interpreter instead of repeatedly running a general parser. The adapter must prove that the PSLM observation projection is represented by the PFI observer. Ordinary HTML or natural-language sources are not automatically binary-affine; they need a justified encoding and an independent equivalence check first.

### 4. PIX-002 and Structural Vision: real visual semantics

Source: [In-Formation-Space PIX-002](https://github.com/Kier73/In-Formation-Space/blob/main/experiments/pixel_token_dynamics/README.md).

PIX-002 reuses Structural-Vision's modality-neutral Ground, Representation, Intention, ObservationUnit, Relationship, and receipt contracts, plus V.I.P's adaptive geometry, sheaf, phase-memory, and streaming observers. Its counterfactuals show why identical current pixels can warrant UNKNOWN about hidden velocity or occluded objects until a future observation or declared intervention separates the states.

**Important boundary:** PSLM's StreamingVisionPSLMBridge is a novelty-gated byte observer, not a general image-to-semantics adapter. It now defaults to opaque binary media and compiles only explicitly declared supported textual media. Base64 image chunks can be observed without being decoded as prose. Arbitrary PNG/JPEG bytes must not be treated as visual facts.

**Proposed connection:** Structural Vision should remain the image/scene interpreter. Its source-bound ObservationUnits and Relationships can be translated into PSLM propositions only through an explicit mapping that preserves modality, frame/range identity, temporal scope, and evidence. Use FileVisor range receipts for bounded frame acquisition. Preserve unresolved occlusion and motion hypotheses as unknown until the relevant observation/intervention exists.

### 5. SNC-004: receiver-owned model admission

Source: [In-Formation-Space SNC-004](https://github.com/Kier73/In-Formation-Space/blob/main/experiments/semantic_neural_compilation/SNC-004.md).

SNC-004 demonstrates artifact-mediated federation of a portable mathematical model capsule with receiver-owned policy and independent certificate verification. It explicitly does not claim live inter-host mTLS or that a digest is an issuer signature.

**Proposed connection:** use SNC-style receiver admission when PSLM semantic models, learned procedural vocabularies, or compressed snapshots cross repository/host boundaries. A matching digest establishes content consistency, not source authenticity, semantic correctness, or execution authority. The receiver must pin expected identities, verify the certificate and source scope, and apply its own capability policy.

### 6. FileVisor and E-CPU execution

Sources: [FileVisor](https://github.com/Kier73/FileVisor), [E-CPU Semantic Translation](https://github.com/Kier73/E-CPU/blob/main/docs/SEMANTIC_TRANSLATION.md), [E-CPU Addressable Intelligence](https://github.com/Kier73/E-CPU/blob/main/docs/ADDRESSABLE_INTELLIGENCE_AIG001.md).

Use FileVisor for source-addressed, bounded reads and immutable observation receipts. Use E-CPU's existing DAG, recovery authority, receiver capability resolution, and semantic translation evidence for durable multi-step inquiries. PSLM should persist compact evidence, interpreted regions, and resumable checkpoints—not silently materialize entire remote sources.

Any exported capability must continue to obey the exact vl.capability-envelope.v1 contract and its 15 top-level keys. Translation metadata or a model capsule does not grant authority.

## Known gaps to keep visible

1. **Memory accounting scope:** PSLM's peak_resident_bytes currently counts the raw observation window and provenance pins, then clamps the reported value to max_local_bytes. It does not yet account for all Horn, sheaf, manifold, embedding, cache, Python-object, and native-array allocations. Treat this as an observation/provenance budget, not a proven whole-process RAM ceiling, until full accounting and enforcement exist.
2. **Provenance lifecycle:** MDL/DRed pruning removes Horn axioms, but the current ingestion path does not visibly release all associated source-pin references or distinguish claim provenance from Horn-premise provenance. Audit pin ownership before asserting zero-orphan behavior under long-running churn.
3. **Semantic quality:** deterministic parsing and K3 resolution do not establish that every extracted natural-language relation is true. The current hallucination_ppm receipt field is hard-coded to zero and enforced as zero by the receipt audit; this indicates that the path does not perform free-form generative decoding, not that false-positive semantic extraction has been measured at zero. A future receipt version should distinguish generative output from unsupported/incorrect extracted claims. Measure extraction precision/recall, contradiction handling, scope, negation, attribution, and abstention against independently labelled corpora.
4. **Vision semantics:** the novelty observer is not a visual scene interpreter. The Structural-Vision adapter remains the intended source of typed visual observations.
5. **Distributed trust:** content digests, delta commutativity, and receipt validity do not alone authenticate a remote publisher or grant permission.

## Experimental progression

1. Establish a reproducible PSLM baseline: semantic extraction, K3 answers, abstention, source drift, memory, and throughput.
2. Add adversarial and cross-context tests: encoded markup, quoted/attributed claims, negation, conflicting sources, stale ETags, source identity reuse, and reordered observations.
3. Add a typed PGI procedure-reference adapter with an independent verifier and bounded search accounting.
4. Add PGT-style active observation selection, comparing random, heuristic, symbolic, and learned policies at equal observation bytes and separately reported verifier work.
5. Add a Structural-Vision-to-PSLM adapter over typed ObservationUnits/Relationships and FileVisor frame receipts; test same-frame twins, occlusion, and intervention.
6. Add E-CPU translation-contract records and receiver-owned SNC-style capsule admission for cross-host portability.
7. Only after the adapters pass, connect task-specific PFI interpreter synthesis and durable E-CPU DAG execution.

## Evaluation rules

- Report candidate generation separately from receiver admission.
- Report bytes, verifier work, CPU time, and memory scope separately; never label symbolic cost as physical energy.
- Compare learned policies with exact symbolic and random baselines.
- Use held-out source identities and held-out semantic families, not just held-out rows from the same generator.
- Preserve UNKNOWN where observations do not distinguish hypotheses.
- Every cross-repository result must name the exact source revision, mapping contract, verifier, and evidence scope.


## PSLM capability export and synaptic publication

The procedural semantic logic model now has a producer-owned capability envelope at `capabilities/the-virtual-layer.procedural-semantic-logic-model.capability.json`. It preserves the exact 15 top-level keys of `vl.capability-envelope.v1`, pins the source revision and four executable Python modules by SHA-256 and byte length, and exposes `execute_pslm_agent_program` as the primary callable entrypoint. The agent IR remains the actual execution boundary; the other modules are declared support artifacts.

The envelope's input/output contracts are typed and versioned separately from its source code. Its compatibility declaration does not claim zero-float output for every agent result; the motion receipt itself retains its independently verified zero-float protocol. The manifest's local regression test checks the exact key set, envelope digest, evidence digest, source artifact bytes, and a real one-operation agent execution.

The existing `.github/workflows/vl-synapse.yml` already publishes `capabilities/**` changes to both ecosystem hubs when `VL_SYNAPSE_TOKEN` is available, receives peer dispatches, and runs the local strict envelope validator. The focused PSLM workflow now includes the capability manifest and its regression test, so code and capability exports are validated together.

The exported envelope is the first formal PSLM node in the cross-repository capability graph. Contract-compatible edges remain hypotheses until the receiver independently verifies the source envelope, artifact bindings, typed contracts, and execution receipt.


## Provenance ownership and memory telemetry refinement

The provenance lifecycle now has two explicit owners:

- **Sheaf claim ownership** is derived from the current claim map. Temporal replacement removes the old claim reference; a shared source pin remains alive if another context still uses it.
- **Horn premise ownership** is tracked independently in `_triple_pins`. Each retained Horn premise adds a reference; DRed pruning releases those references without deleting a pin that still supports an active sheaf claim.

`ProvenanceIndex.reconcile_refcounts` recomputes reference counts from these authoritative owner maps after admission, quarantine, temporal replacement, and pruning. This prevents both stale references and premature release of a pin shared by another context. K3 evaluation now reads current claims directly instead of globally filtering a pin ID that may still be active elsewhere.

Motion receipts now report live pin count, reference count, orphan count, provenance payload bytes, and a separately named accounted peak. The old receipt key set remains accepted by both Python and JavaScript auditors; the extended key set is validated when present. The receipt explicitly says that whole-process memory is not claimed. Observation-window/provenance over-budget results are no longer clamped into an apparently valid value.


The capability manifest is stored at the repository root, so its artifact paths are repository-root-relative (including the `The Virtual Layer/` project directory). Its primary agent artifact declares that project directory as a safe Python import path; the strict registry therefore resolves the same bytes and callable that the local PSLM test suite exercises.
