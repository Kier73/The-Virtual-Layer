# Core-System Graduation Audit — 2026-12-30

## Scope and evidence boundary

This is the first evidence-backed tranche of the cross-repository graduation audit. It covers the 24 active repositories in the current Virtual Layer working set, their recent commit activity, exported capability-envelope changes, shared capability dispatch infrastructure, and the currently exposed E-CPU integration/CI failures.

A repository-wide code-search pass for `NotImplementedError`, `TODO/FIXME`, and common mock/stub markers returned very little indexed evidence. That is **not** proof that no stubs exist: GitHub code search is incomplete for this purpose, and a proper inventory must inspect source trees, tests, package metadata, workflow inputs, and reachable call paths. Do not graduate a component based on absence of a keyword match.

## Findings

### 1. Capability exports are now a real cross-repository interface

The active repositories are exporting `vl.capability-envelope.v1` manifests with an exact 15-key top-level shape. The canonical validator in `The Virtual Layer/python/vl/capability_protocol.py` performs strict envelope validation, canonical digest verification, artifact path/hash verification, dependency resolution, and execution receipt validation.

The 2026-12-30 commit wave resealed envelope digests after contract metadata normalization across multiple repositories, including The Virtual Layer, E-CPU, R-CPU, vDNA-Lang, VLD-Genomic-Algebra, FileVisor, S.A.V.C.E., and I_Star. This is a useful integration signal, but it also establishes a shared migration risk: a metadata normalizer must either reseal every affected manifest deterministically or refuse the update. A stale digest must never be tolerated.

**Keep as hard invariants:** exact schema shape, canonical digest verification, artifact content hashes, safe repository-relative paths, strict dependency resolution, and evidence tied to exact source revisions.

**Graduation opportunity:** consolidate envelope normalization/resealing into one canonical tool and have every repository call it, rather than maintaining independent hand-updated digest logic. Add a cross-repository conformance fixture that proves all exported manifests validate against the same canonical implementation.

### 2. Synaptic capability dispatch is implemented, but its live path is credential-dependent

The shared reusable workflow in In-Formation-Space dispatches capability-update events to both In-Formation-Space and The Virtual Layer when `VL_SYNAPSE_TOKEN` is present. The no-secret path explicitly sends no dispatch and leaves the six-hour poll as fallback.

Recent caller workflows in E-CPU, VL-K, VL-I, Virtual-Ground-Interpreter, Virtual-Layer-Observer, V.I.P., Structural-Vision, and Algosolve validate the reusable dispatcher. E-CPU's PR #280 validation workflow succeeded; its push dispatch job was skipped because the run was a pull-request event.

**Do not remove the credential boundary.** A successful validation job proves the reusable workflow can be referenced, not that an authenticated dispatch was delivered. The fallback is a real availability path, but it should emit observable poll freshness and delivery-lag evidence so a missing secret cannot silently look like successful real-time communication.

**Graduation opportunity:** add a common dispatch contract test for event payload schema, deduplication, replay handling, idempotency, source revision verification, and poll-vs-dispatch convergence. Add explicit telemetry for dispatch attempted / delivered / skipped / poll-recovered.

### 3. E-CPU's current CI failures expose both test-substrate gaps and genuine runtime defects

The E-CPU PR #280 head before the latest CI-substrate repairs produced a full run with 2,704 passed, 74 failed, 33 skipped, 5 xfailed, and 44 subtests passed. The package build passed. The capability-caller validation passed. The full verification matrix did not.

Failure classes seen in that run:

- **Missing peer source checkouts:** CIG-017/CIG-020 imports (`global_sufficiency`, `shared_proof`) were unavailable on `PYTHONPATH`; Byzantine-DAG integration tests could not locate the sibling FileVisor `src` tree. These are test-environment wiring defects, not grounds to mock the peer systems.
- **Optional neural dependency classification:** pretrained-layer tests imported Torch without a module-level optional-dependency guard, despite Torch not being a declared base/dev dependency.
- **Missing generated Internet fixture:** multiple Internet graph and native bridge tests expected `reports/internet_002_graph.json`, which was not generated before the suite.
- **Runtime defects requiring real fixes:** a partitioned ADD execution raised `NameError: name 'workload' is not defined`; dependent multihop compare-and-add failed to commit. TLS measurement tests reported incomplete-frame EOF. An HF model-ground test raised `TypeError: 'bool' object is not callable`. An observed-orbit capability assertion disagreed (53 vs 90). A VGI fabric probe refused a missing/unsafe quorum-anchored checkpoint envelope. Bootstrap retention also failed.
- **Conformance debt:** repository conformance reported 1,950 findings across seven checks, including a broad missing-docstring inventory and 76 unresolved local links. The public API audit must describe the exported contract, not every private helper; however, the conformance check must not be weakened to hide actual missing public documentation or stale links.

**Repairs started on E-CPU PR #280 branch `feat/vl-synapse-caller-20261230`:**

1. Added pinned source checkouts for In-Formation-Space CIG proof modules (revision `72cf5353fefc1ab1a34a9982f15c2784b72f1603`) and FileVisor range-bus source (revision `68ba7f50e3718a092774e600f75bb333b953826d`).
2. Added the CIG source directory to the test-suite `PYTHONPATH`.
3. Added `pytest.importorskip("torch")` to the pretrained-layer test module, matching the optional dependency boundary.

These changes have been committed to the PR branch, but a fresh validation result has not yet been observed. They are not considered verified until the resulting matrix runs.

### 4. Existing PRs must be treated as candidate repairs, not proof of graduation

E-CPU has open work around public API documentation (#279), compact intent projection (#278), live network/TLS/capture-time repairs (#276), broader verify-matrix repairs (#272), and synaptic-bus dispatch (#280). Some branches are draft or have unresolved checks. The repair work should be reconciled onto a current base and validated as a whole; do not merge a branch merely because its focused tests passed or because its changes appear in a later branch.

## Graduation rules

A component may be promoted from experimental to trusted only when all of the following are true:

1. **Reachability:** its advertised entrypoint is imported and executed through the real public path, not only tested as a helper.
2. **Substrate authenticity:** integrations use the real peer implementation or a deliberately scoped deterministic test double; a mock cannot stand in for a capability being graduated.
3. **Contract closure:** input/output schemas, invariants, resource bounds, error semantics, and version compatibility are executable and checked.
4. **Evidence binding:** test evidence binds the exact source revision, artifact digest, test suite digest, and workflow run.
5. **Failure semantics:** missing dependencies, stale revisions, incomplete frames, quorum loss, and unavailable peers fail distinctly and predictably.
6. **Cross-platform evidence:** supported OS/Python combinations are green, or a documented capability boundary explains why a combination is unsupported.
7. **No silent downgrade:** a missing credential, unavailable peer, skipped test, or missing fixture is surfaced as such; it is never reported as a successful execution.
8. **Recovery:** restart, replay, duplicate delivery, stale state, and partial failure are covered where the system claims those properties.

## Prioritized next work

1. Finish E-CPU's test-substrate repairs and rerun the complete matrix.
2. Fix the concrete runtime failures without relaxing integrity checks: partitioned ADD binding, TLS complete-frame/EOF handling, HF model-ground API misuse, orbit expectation, and quorum-anchored checkpoint lineage.
3. Make the Internet graph fixture reproducible from pinned inputs as a CI-generated artifact; remove any hidden dependency on a developer-local report.
4. Reconcile E-CPU public-surface and invariant audits with the actual exported API while retaining strictness for all public methods and registered invariants.
5. Build a canonical capability-envelope migration/reseal tool and cross-repository manifest conformance suite.
6. Audit each remaining core repository's actual runtime path and tests, prioritizing FileVisor, Virtual-Ground-Interpreter, In-Formation-Space, R-CPU, VL-64, vDNA-Lang, SAVCE, and Structural-Vision.

## Status

- Cross-repository first-pass inventory: completed for repository metadata, recent commits, open PRs, and indexed blocker markers.
- Canonical capability protocol: inspected.
- Synaptic dispatcher and caller validation path: inspected; live dispatch remains credential-dependent.
- E-CPU test-substrate repair: committed to PR #280 branch; pending fresh validation.
- E-CPU runtime/conformance defects: identified, not yet resolved.
- Full core-system graduation: in progress; no claim is made that all repositories or capabilities are trusted.


## 2026-12-31 continuation — evidence-backed repairs and new boundary finding

### E-CPU PR #280 follow-up

The pinned peer checkout and optional Torch classification changes triggered a fresh workflow cycle. The dedicated HFG-001 pinned-description workflow passed. The dedicated HFG-002 run initially exposed a test/API mismatch: `NavigableComputationDAG.is_complete` is a boolean property, while one test called it as a method. The test was corrected to use the property. The next HFG-002 run's pinned regression and structural checks passed. The separate verify matrix remains in progress and must be checked before PR merge.

The Scheduler/HeadlessOS state-relation workflow still fails its public-surface documentation gate. After changing the gate to inspect the declared package exports rather than every private helper in every source module, it now reports 57 undocumented public members on exported classes (for example, `OperationTimingProbe.start`, `GroundBinding.read_resource`, and `NavigationPlan.direct`). This is not a runtime failure and should not be hidden by relaxing the test further. It is a real documentation backlog: document the public methods/properties or explicitly narrow the exported API with compatibility review. The API documentation PR #279 is still draft; reconcile it with this inventory before marking it ready.

The synaptic capability-update workflow on PR #280 passed. This validates the caller/reusable-workflow contract for the pull-request validation path; it does not prove authenticated push dispatch without the configured secret.

### In-Formation-Space contract-adapter correction

A new correctness issue was found in `ifs_verify/capability_contract_adapter.py`: when a JSON-object contract lacked a schema ID, the adapter assigned every such contract the same generic `vl.json-object.v1` identifier. Even though this was intended as a conservative dialect bridge, it could make unrelated JSON contracts appear schema-compatible when their field shapes happened to overlap.

PR #498 replaces that generic identifier with `vl.derived-json-object.v1:<sha256-of-exact-source-contract>`. Explicit producer schema IDs remain unchanged. This is intentionally conservative: exact identical undeclared contract structures can still match; distinct undeclared structures cannot accidentally share a generic schema identity. A new regression test asserts that unrelated undeclared contracts produce different derived IDs. The source envelope and its 15-key contract remain untouched; the derived adapter view is separate.

PR #498 is open and its Synaptic Bus validation is running. It must pass before merge. No capability edge or trust state is promoted by this change.

### Evidence boundary reinforced

The latest hourly exchange ledger still correctly classifies static handoff candidates as unverified. It includes a promising Agent-Improv → VLD-Genomic-Algebra model-information handoff and a TEMP → Intelligent-Emulation Boolean-ANF handoff, but static schema/signature/workflow observations do not establish payload identity, semantic compatibility, or second-consumer replay. The ANF receipt is content-addressed and independently executed within its finite held-out scope, but its runner remains unattested and its fixture is synthetic. Keep these as high-priority integration candidates, not trusted general capabilities.

### Updated status

- E-CPU peer-source test substrate: repaired on PR #280; dedicated HFG-001 passes.
- E-CPU HFG-002 property/method test mismatch: repaired; next dedicated HFG-002 pinned regression run passed.
- E-CPU public member documentation: 57 concrete gaps remain; not waived.
- E-CPU full verify matrix: pending/in progress at this checkpoint.
- E-CPU synaptic caller validation: passed.
- IFS inferred schema collision: repaired on PR #498; validation pending.
- Cross-repository handoff trust: still gated on real payload flow, exact revision/digest binding, independent consumer replay, and scoped claims.


## 2026-12-31 continuation — adapter correction merged; E-CPU public API documentation repaired

### In-Formation-Space PR #498 merged

The first validation of the derived-schema change correctly failed two existing adapter tests: both fixtures expected a compatibility edge despite omitting a shared schema identifier. This was a fixture assumption, not a reason to restore the unsafe generic fallback. The fixtures were corrected to declare the same explicit `demo.result.v1` schema on provider output and consumer input. The regression for distinct undeclared contracts remains in place.

The complete In-Formation-Space Synaptic Bus validation then passed, including:
- Python compilation of graph/protocol/frontier/adapter modules;
- frontier discovery tests;
- lossless contract-dialect adapter tests;
- strict capability-envelope compatibility tests;
- proof-emitter and independent VL-64 verifier handoff tests;
- frontier-to-artifact joins and opportunity proposal tests;
- WCC, pipeline enumeration, and promotion-gate tests.

PR #498 was merged to main as `f82d3a69661d880944770d9bb53bccc0036450ab`. The merge triggered fresh main-branch Synaptic Bus and Capability Frontier Discovery workflows; their results are pending. The change only improves candidate compatibility correctness; it does not promote capabilities.

### E-CPU public API documentation repaired

The E-CPU public-surface gate had identified 57 undocumented methods/properties on exported classes after the original overly broad private-helper scan was replaced with a declared-API scan. Rather than weakening the gate, docstrings were added to the affected public members across:
- `mailcpu/operation_timing.py`;
- `mailcpu/partitioned_dataflow.py`;
- `mailcpu/observed_orbit_pipeline.py`;
- `mailcpu/monoid_prefix_scan.py`.

These changes are committed to PR #280. A fresh Scheduler/HeadlessOS run and the full eight-cell verify matrix are pending. The public-surface documentation gate must pass before PR #280 can be considered merge-ready.

### Current validation snapshot

- IFS PR #498: merged after all dedicated validation steps passed.
- IFS post-merge Synaptic Bus and Capability Frontier Discovery: queued.
- E-CPU PR #280: open; synaptic caller validation passed; HFG-001 and HFG-002 dedicated runs have passed their semantic/native checks; actual Hugging Face weight exercise remains separately running.
- E-CPU PR #280 full verify matrix: queued/in progress; package build passed in the preceding matrix.
- E-CPU public API documentation: 57 identified gaps have been documented in source; fresh gate result pending.
- E-CPU runtime defects previously identified in partitioned execution, TLS framing, observed-orbit expectations, checkpoint lineage, and Internet fixture generation remain separate until fresh full-matrix evidence proves each is resolved.


## 2026-12-31 continuation — candidate graph measured and research-feed fallback merged

### Dialect-adapted capability frontier

The post-merge Capability Frontier Discovery workflow completed successfully against 50 manifests across the active peer set. Its separate, non-authoritative contract adapter produced:

- 43 adapted manifests and 7 refused manifests;
- 64 contract-compatible candidate handoffs;
- 106 artifact bindings: 11 source-artifact-bound, 2 source-and-callable-bound, 5 unbound, with the remainder not counted as those two strongest binding states;
- 248 deterministic opportunity proposals: 64 handoff evaluations, 35 isolated-capability discoveries, and 149 source-evidence binding backlogs;
- 1,412 source-anchored frontier findings.

The seven contract-adapter refusals were all numeric-safety refusals: two resource wall-time float values, an RPC timeout bound, an observation-ratio bound, and three floating-point domain properties (acceptance radius, density, beta). The adapter did not coerce or round these values.

The 64 handoffs remain candidate-only. All observed handoff records currently report source-revision drift against the current checkout; static artifact digest binding is distinct from source-revision agreement and neither proves runtime execution. The two strongest source-and-callable-bound findings are still not end-to-end execution attestations.

The strict Synaptic graph remains fail-closed. Its run measured 21 admitted capabilities, 18 edges, 17 new multi-hop candidates, 25 quarantined manifests, and a largest weakly connected component of 8/21 (380,952 ppm). Its promotion gate correctly refused the snapshot because the 42-capability threshold, zero-quarantine requirement, >=80% WCC requirement, strict discovery, and dependency closure were not met. The principal strict-resolver failure classes were 19 input-contract required-field dialect gaps, two missing input schema identifiers, and four zero-float refusals. The VGI Belnap-4 dependency on the quarantined E-CPU Byzantine DAG capability remains unresolved. The separate adapter graph is useful for discovery, not a reason to relax strict admission.

### External research acquisition resilience

IFS PR #499 was merged after the repository-exchange PR validation workflow passed its deterministic tests. The collector now retries the second official arXiv API host when the primary host has an HTTP/network availability failure. Both hosts remain allowlisted; size, content-type, redirect, XML declaration, and provenance checks remain enforced. Security/content/parser failures are not treated as ordinary availability failures. Unavailable runs now retain per-endpoint error class and HTTP status, improving observability rather than silently returning an empty research set.

The merge commit is `182371402065e3b75c63e0a07b3a844b8176ee7e`. A subsequent scheduled/live exchange is still needed to demonstrate that the fallback restores real paper acquisition under an upstream primary-host failure; the deterministic test proves fallback behavior under a simulated HTTP 503, not current arXiv service availability.

### E-CPU conformance correction in progress

The 57 public class-member documentation gaps were filled and the focused scheduler/public-surface suite passed (37 tests). The broader repository conformance check then revealed that its old docstring rule required a `Mathematics:` annotation on every function in every package module, including serializers, private helpers, and ordinary property accessors. This generated 1,304 findings and was not a meaningful trust boundary.

The check has now been aligned with the declared public API: exported classes, exported top-level callables, and public callable members of exported classes must have docstrings. Mathematical annotations remain appropriate for proof-critical functions and invariant definitions, but are no longer a blanket requirement for every helper. The link checker was also corrected to ignore fenced code examples and to resolve common package/test/script/example roots, rather than treating every code-fenced filename as a live repository link.

Fresh E-CPU validation for these conformance changes is running. The remaining link and invariant results must be reviewed before merge; no broad check is waived without a corresponding replacement scope.
