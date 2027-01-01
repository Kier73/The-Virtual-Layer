"""Milestone 1 verification suite for In-Motion PSLM (`adapters/intelligence/pslm_core.py`)."""

from __future__ import annotations

import copy
import pytest

from adapters.intelligence.pslm_core import (
    FetchResult,
    InMotionPSLM,
    IncrementalHornEngine,
    IncrementalSpectralManifold,
    MeaningSpace,
    OpenWebSemanticCompiler,
    ProceduralLM,
    Scope,
    SheafTruthAuditor,
    SourcePin,
    TemporalBounds,
    TypedProp,
    verify_pslm_motion_receipt,
)
from vl.triad import K3


def _u(scheme: str, rest: str) -> str:
    return f"{scheme}://{rest}"


BASELINE_CORPUS: list[str] = [
    # Biology & taxonomy
    "A penguin is a bird.",
    "A bird is a vertebrate.",
    "A vertebrate is an animal.",
    "An animal is living.",
    "A bird has feathers.",
    "A bird is warm-blooded.",
    "A bird can fly.",
    "A penguin cannot fly.",
    "A penguin can swim.",
    "A whale is a mammal.",
    "A mammal is a vertebrate.",
    "A mammal is warm-blooded.",
    "A whale can swim.",
    "A bat is a mammal.",
    "A bat can fly.",
    "A reptile is a vertebrate.",
    "A reptile is cold-blooded.",
    # Poisoned contradictions (must be rejected)
    "A penguin is cold-blooded.",
    "A bird cannot fly.",
    # Redundant sentences (must be MDL-pruned)
    "A penguin is an animal.",
    "A penguin is living.",
    "A whale is living.",
    # Computation & agency
    "An algebraic mind uses logic.",
    "An algebraic mind uses compression.",
    "An algebraic mind has bounded memory.",
    "Logic enables deduction.",
    "Deduction enables proof.",
    "Compression enables generalization.",
    "Generalization enables prediction.",
    "Prediction enables planning.",
    "Planning enables agency.",
    "A neural parrot lacks logic.",
    "A neural parrot uses correlation.",
    # Physics / thermodynamics
    "Friction causes heat.",
    "Heat causes entropy.",
    "Entropy opposes order.",
]


def test_s0_baseline_pslm_regression() -> None:
    ms = MeaningSpace(dim=12)
    parsed, pruned, rejected = ms.compile(BASELINE_CORPUS, compress_mdl=True)

    # 2 poisoned contradictions blocked, >=3 redundant sentences MDL-pruned
    assert len(rejected) == 2
    assert len(pruned) >= 3
    assert ("penguin", "is_a", "cold-blooded") not in ms.derived
    assert ("penguin", "is_a", "living") in ms.derived

    plm = ProceduralLM(ms)
    # Non-monotonic exception
    assert plm.ask("Can penguin fly?") == "No (explicit exception): A penguin cannot fly."
    # Multi-hop deduction (depth 3)
    ans_living = plm.ask("Is penguin living?")
    assert ans_living.startswith("Yes (deduced, depth 3):")
    # Geodesic causal chain
    ans_agency = plm.ask("How does compression lead to agency?")
    assert "Compression enables generalization." in ans_agency
    assert "Therefore, compression enables agency." in ans_agency
    # Live learning & antonym contradiction rejection
    assert plm.ask("Learn: A zorblax is a mammal.").startswith("[LEARNED]")
    assert plm.ask("Learn: A zorblax uses compression.").startswith("[LEARNED]")
    rej = plm.ask("Learn: A zorblax is cold-blooded.")
    assert rej.startswith("[REJECTED] Antonym contradiction:")
    ans_z = plm.ask("Does zorblax achieve agency?")
    assert ans_z.startswith("Yes (deduced, depth 4):")


def test_open_web_compiler_html_json_table_and_refusals() -> None:
    compiler = OpenWebSemanticCompiler()
    hostile_html = (
        b"<html><head><script>A penguin is cold-blooded.</script>"
        b"<style>.x{color:red}</style></head><body>"
        b"<!-- A whale can fly. -->"
        b"<div style='display:none'>A bird lacks feathers.</div>"
        b"<p>A dolphin, a mammal, can swim.\xe2\x80\xae</p>"
        b"<p>If water boils, heat causes steam.</p>"
        b"<p>A system cannot not fail.</p>"
        b"<p>Alice claimed that a shark is a mammal.</p>"
        b"<p>A comet may cause impact.</p>"
        b"<table><tr><th>Entity</th><th>can</th><th>habitat</th></tr>"
        b"<tr><td>Otter</td><td>swim</td><td>river</td></tr></table>"
        b"</body></html>"
    )
    props, refusals, sanitized = compiler.compile_payload(
        hostile_html, url=_u("https", "fixture.local/bio"), media_type="text/html", observed_tick=1
    )
    assert sanitized >= 4
    triples = {p.triple for p in props}
    # Hostile script/comment/hidden injections must never appear
    assert ("penguin", "is_a", "cold-blooded") not in triples
    assert ("whale", "can", "fly") not in triples
    assert ("bird", "lacks", "feathers") not in triples
    # Appositive + table facts extracted cleanly
    assert ("dolphin", "is_a", "mammal") in triples
    assert ("dolphin", "can", "swim") in triples
    assert ("otter", "can", "swim") in triples
    assert ("otter", "table_col:habitat", "river") in triples
    # Attribution & hedging are non-Horn
    attr_props = [p for p in props if p.s == "shark"]
    assert attr_props and attr_props[0].modality == "ATTRIBUTED" and not attr_props[0].horn_eligible
    hedge_props = [p for p in props if p.s == "comet"]
    assert hedge_props and hedge_props[0].modality == "POSSIBLE" and not hedge_props[0].horn_eligible
    # Conditional & nested negation refused fail-closed
    ref_codes = {r.reason_code for r in refusals}
    assert "HYPOTHETICAL_CONDITIONAL" in ref_codes
    assert "NESTED_NEGATION" in ref_codes

    # Entity-encoded hostile markup must be removed before prose extraction.
    encoded_hostile = (
        b"<html><body>&lt;script&gt;A penguin is cold-blooded.&lt;/script&gt;"
        b"&lt;div style='display:none'&gt;A bird lacks feathers.&lt;/div&gt;"
        b"<p>A penguin is a bird.</p></body></html>"
    )
    encoded_props, _, _ = compiler.compile_payload(
        encoded_hostile, url=_u("https", "fixture.local/encoded"), media_type="text/html"
    )
    encoded_triples = {p.triple for p in encoded_props}
    assert ("penguin", "is_a", "cold-blooded") not in encoded_triples
    assert ("bird", "lacks", "feathers") not in encoded_triples
    assert ("penguin", "is_a", "bird") in encoded_triples

    # JSON-LD extraction
    json_ld = b'{"@id": "Falcon", "@type": "Bird", "can": "dive", "speed_kph": "320"}'
    jprops, jrefs, _ = compiler.compile_payload(
        json_ld, url=_u("https", "fixture.local/falcon.json"), media_type="application/ld+json", observed_tick=2
    )
    assert not jrefs
    assert any(p.triple == ("falcon", "is_a", "bird") and p.horn_eligible for p in jprops)
    assert any(p.triple == ("falcon", "can", "dive") and p.horn_eligible for p in jprops)
    assert any(p.triple == ("falcon", "json_key:speed_kph", "320") and not p.horn_eligible for p in jprops)


def test_incremental_spectral_manifold_brand_nystrom_and_mrl_lift() -> None:
    ms = MeaningSpace(dim=12)
    ms.compile(BASELINE_CORPUS, compress_mdl=True)

    man = IncrementalSpectralManifold(sketch_dim=128, init_dim=12, reorth_every=64)
    man.rebuild_from_triples(ms.entities, ms.derived)
    assert len(man.emb) == len(ms.entities)
    assert man.orthogonality_error() < 1e-10

    # Nystrom fast path for brand-new entity
    mode_new = man.update_entity_in_motion("otter", {("out", "is_a", "mammal"): 1.0, ("out", "can", "swim"): 1.6})
    assert mode_new == "nystrom_fast"
    assert "otter" in man.emb

    # Brand rank-1 update for existing entity
    mode_upd = man.update_entity_in_motion("penguin", {("out", "is_a", "bird"): 1.0, ("out", "can", "swim"): 2.0})
    assert mode_upd == "brand_rank1"
    assert man.orthogonality_error() <= 1e-4

    # MRL progressive lift 12D -> 24D preserves existing prefix subspace exactly
    u_before = man._U[:, :12].copy()
    s_before = man._S[:12].copy()
    man.lift_mrl_dim(24)
    assert man.dim == 24
    assert man._U.shape[1] >= 12
    assert float(((man._U[:, :12] - u_before) ** 2).max()) < 1e-12
    assert float(((man._S[:12] - s_before) ** 2).max()) < 1e-12

    # Compact int16 quantization
    q_emb, scales = man.quantize_int16()
    assert len(q_emb) == len(man.entities)
    assert len(scales) == len(next(iter(q_emb.values())))


def test_incremental_horn_dred_mdl_pruning() -> None:
    eng = IncrementalHornEngine()
    eng.add_axioms(
        [
            ("penguin", "is_a", "bird"),
            ("bird", "is_a", "animal"),
            ("animal", "is_a", "living"),
            ("penguin", "is_a", "living"),  # redundant via trans_is_a
        ]
    )
    pruned = eng.prune_mdl_budgeted(budget=16)
    assert ("penguin", "is_a", "living") in pruned
    assert ("penguin", "is_a", "living") in eng.derived
    assert ("penguin", "is_a", "bird") in eng.axioms


def test_sheaf_truth_auditor_three_way_resolution_and_k3() -> None:
    auditor = SheafTruthAuditor(max_context_splits=3)
    p1 = TypedProp("pluto", "is_a", "planet", scope=Scope(context_id="iau_1930"), temporal=TemporalBounds(1))
    d1 = auditor.audit_and_admit(p1, pin_id=1)
    assert d1.action == "ADMIT" and d1.h1_after == 0
    k3, reason, _ = auditor.eval_k3("pluto", "is_a", "planet")
    assert k3 is K3.TRUE and reason == "PROVEN_CONSENSUS"

    # Case (a): Uncorroborated outlier -> Byzantine quarantine
    p_poison = TypedProp(
        "pluto", "not_is_a", "planet", polarity="NEG", scope=Scope(context_id="spam_blog"), temporal=TemporalBounds(2)
    )
    d_poison = auditor.audit_and_admit(p_poison, pin_id=2, corroborated=False)
    assert d_poison.action == "BYZANTINE_QUARANTINE"
    assert d_poison.h1_before == 1 and d_poison.h1_after == 0

    # Case (c): Corroborated competing context -> Cohomological Context Surgery (H^1: 1 -> 0)
    p_split = TypedProp(
        "pluto", "not_is_a", "planet", polarity="NEG", scope=Scope(context_id="iau_2006"), temporal=TemporalBounds(3)
    )
    d_split = auditor.audit_and_admit(p_split, pin_id=3, allow_context_split=True, corroborated=True)
    assert d_split.action == "CONTEXT_SURGERY"
    assert d_split.h1_before == 1 and d_split.h1_after == 0
    # Unscoped query must return K3.UNKNOWN (CONTESTED_MULTI_CONTEXT), never silently collapse!
    k3_global, reason_global, fibers = auditor.eval_k3("pluto", "is_a", "planet")
    assert k3_global is K3.UNKNOWN and reason_global == "CONTESTED_MULTI_CONTEXT"
    assert fibers["iau_1930"] == "true" and fibers[d_split.resolved_scope] == "false"
    # Scoped queries return decided K3 values
    assert auditor.eval_k3("pluto", "is_a", "planet", context_id="iau_1930")[0] is K3.TRUE
    assert auditor.eval_k3("pluto", "is_a", "planet", context_id=d_split.resolved_scope)[0] is K3.FALSE

    # Case (b): Temporal supersession within same context
    p_update = TypedProp(
        "pluto", "not_is_a", "planet", polarity="NEG", scope=Scope(context_id="iau_1930"), temporal=TemporalBounds(10)
    )
    d_temp = auditor.audit_and_admit(p_update, pin_id=4)
    assert d_temp.action == "TEMPORAL_SUPERSESSION"
    assert auditor.eval_k3("pluto", "is_a", "planet", context_id="iau_1930")[0] is K3.FALSE


def test_provenance_references_follow_active_claims_and_horn_premises() -> None:
    engine = InMotionPSLM(max_local_bytes=8192)
    pin_a = SourcePin(
        url="https://fixture.test/a",
        payload_sha256="a" * 64,
        media_type="text/plain",
        byte_start=0,
        byte_end=12,
    )
    pid_a = engine.provenance.intern(pin_a)
    prop_a = TypedProp(
        "pluto", "is_a", "planet",
        scope=Scope(context_id="ctx_a"),
        temporal=TemporalBounds(1),
    )
    assert engine.sheaf.audit_and_admit(prop_a, pid_a).action == "ADMIT"
    engine._retain_horn_pin(prop_a.triple, pid_a)
    engine._reconcile_provenance()
    assert engine.provenance.refcount(pid_a) == 2

    # One source pin may support claims in multiple contexts. Superseding one
    # context must not hide or release the still-active claim in another.
    pid_a_other = engine.provenance.intern(pin_a)
    prop_a_other = TypedProp(
        "pluto", "is_a", "planet",
        scope=Scope(context_id="ctx_b"),
        temporal=TemporalBounds(1),
    )
    assert engine.sheaf.audit_and_admit(prop_a_other, pid_a_other).action == "ADMIT"
    engine._retain_horn_pin(prop_a_other.triple, pid_a_other)
    engine._reconcile_provenance()
    assert engine.provenance.refcount(pid_a) == 4

    pin_b = SourcePin(
        url="https://fixture.test/b",
        payload_sha256="b" * 64,
        media_type="text/plain",
        byte_start=0,
        byte_end=13,
    )
    pid_b = engine.provenance.intern(pin_b)
    prop_b = TypedProp(
        "pluto", "not_is_a", "planet", polarity="NEG",
        scope=Scope(context_id="ctx_a"),
        temporal=TemporalBounds(10),
    )
    assert engine.sheaf.audit_and_admit(prop_b, pid_b).action == "TEMPORAL_SUPERSESSION"
    engine._retain_horn_pin(prop_b.triple, pid_b)
    engine._reconcile_provenance()
    assert engine.provenance.refcount(pid_a) == 3  # ctx_b claim + two live Horn references
    assert engine.sheaf.eval_k3("pluto", "is_a", "planet", context_id="ctx_b")[0] is K3.TRUE

    # DRed removes the old Horn premise references, but the independent ctx_b
    # claim keeps the shared source pin alive.
    engine._release_pruned_horn_pins([prop_a.triple])
    assert engine.provenance.refcount(pid_a) == 1
    assert engine.provenance.get(pid_a) is not None

    pin_c = SourcePin(
        url="https://fixture.test/c",
        payload_sha256="c" * 64,
        media_type="text/plain",
        byte_start=0,
        byte_end=14,
    )
    pid_c = engine.provenance.intern(pin_c)
    prop_c = TypedProp(
        "pluto", "not_is_a", "planet", polarity="NEG",
        scope=Scope(context_id="ctx_b"),
        temporal=TemporalBounds(11),
    )
    assert engine.sheaf.audit_and_admit(prop_c, pid_c).action == "TEMPORAL_SUPERSESSION"
    engine._reconcile_provenance()
    assert engine.provenance.get(pid_a) is None
    assert engine.provenance.refcount(pid_b) == 2
    assert engine.provenance.refcount(pid_c) == 1
    assert engine.provenance.orphan_count == 0


def test_in_motion_pslm_bounded_ram_ssrf_304_drift_and_receipt() -> None:
    u_birds = _u("https", "docs.fixture/birds")
    u_mut = _u("https", "docs.fixture/mutating")
    u_ssrf = _u("http", "localhost/internal")
    pages: dict[str, tuple[bytes, str, str]] = {
        u_birds: (
            b"A penguin is a bird. A bird is an animal. A penguin cannot fly. A penguin can swim.",
            "text/plain",
            '"etag-v1"',
        ),
        u_mut: (
            b"A whale is a mammal. A whale can swim.",
            "text/plain",
            '"etag-m1"',
        ),
    }

    def mock_transport(url: str, known_etag: str | None, window_cap: int) -> FetchResult:
        body, mt, etag = pages[url]
        if known_etag == etag:
            return FetchResult(url=url, status_code=304, body=b"", media_type=mt, etag=etag)
        return FetchResult(url=url, status_code=200, body=body[:window_cap], media_type=mt, etag=etag)

    engine = InMotionPSLM(max_local_bytes=8192, transport=mock_transport)

    # 1. SSRF loopback blocked fail-closed
    r_ssrf = engine.observe_url(u_ssrf)
    assert r_ssrf["status"] == "REFUSED_SSRF_BLOCKED"
    assert engine.adaptive_routing_cost_ppm("localhost") > 100_000

    # 2. First fetch admits facts & builds manifold in motion
    r1 = engine.observe_url(u_birds)
    assert r1["status"] == "OK" and r1["admitted"] == 4
    assert r1["peak_resident_bytes"] <= 8192
    assert engine.provenance.orphan_count == 0
    assert all(engine.provenance.get(pid) is not None for pins in engine._triple_pins.values() for pid in pins)

    # 3. Repeat fetch hits 304 Not Modified (zero body bytes)
    r2 = engine.observe_url(u_birds)
    assert r2["status"] == "NOT_MODIFIED_304"

    # 4. Mid-crawl ETag drift aborts fail-closed
    r3 = engine.observe_url(u_mut)
    assert r3["status"] == "OK"
    pages[u_mut] = (b"A whale is a reptile.", "text/plain", '"etag-m2"')
    r4 = engine.observe_url(u_mut)
    assert r4["status"] == "ABORT_DRIFT"

    # 5. Bidirectional foraging plan for unknown claim
    plan = engine.synthesize_foraging_plan("albatross", "can", "fly")
    assert len(plan) == 1 and plan[0].kind == "LEAF_LOOKUP"

    # 6. Zero-float vl.pslm-motion.v1 receipt verification & tamper detection
    receipt = engine.emit_receipt(status="OK")
    assert verify_pslm_motion_receipt(receipt) is True
    assert receipt["ssrf_blocks"] == 1
    assert receipt["conditional_304_hits"] == 1
    assert receipt["drift_rejections"] == 1
    assert receipt["hallucination_ppm"] == 0
    assert receipt["provenance_orphan_count"] == 0
    assert receipt["provenance_reference_count"] >= receipt["provenance_pin_count"]
    assert receipt["peak_accounted_bytes"] == receipt["peak_resident_bytes"]
    assert receipt["whole_process_memory_bound"] == "not_claimed"

    orphaned = copy.deepcopy(receipt)
    orphaned["provenance_orphan_count"] = 1
    with pytest.raises(ValueError, match="orphaned provenance"):
        verify_pslm_motion_receipt(orphaned)

    tampered = copy.deepcopy(receipt)
    tampered["hallucination_ppm"] = 1
    with pytest.raises(ValueError, match="receipt_digest mismatch"):
        verify_pslm_motion_receipt(tampered)

    float_bad = copy.deepcopy(receipt)
    float_bad["mdl_ratio_ppm"] = 0.5
    with pytest.raises(ValueError, match="Forbidden float"):
        verify_pslm_motion_receipt(float_bad)
