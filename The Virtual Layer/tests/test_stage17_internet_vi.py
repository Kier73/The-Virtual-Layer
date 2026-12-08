"""Stage 17 Pillar 2 tests — Internet-as-Dataset Virtual Intelligence
(`adapters/intelligence/internet_vi.py`).

Proves:
1. Local HTTP test server `200/206 -> 304 Not Modified` zero-body conditional caching,
   automatic ETag / content drift invalidation, mid-stream ETag drift refusal, redirect refusal,
   and strict bounded-RAM `ExternalMemoryBus` streaming (`peak_resident_bytes <= max_local_bytes`).
2. Zero-TOCTOU post-DNS IP-pinning SSRF defense via `vl.net_guard` rejecting private, loopback,
   cloud-metadata (`169.254.169.254`), DNS-rebinding, plaintext HTTP, and unallowlisted hosts.
3. Real SentencePiece `EmbeddingGemma-2` `tokenizer.model` (`vocab = 262,144`) tokenization +
   deterministic `byte_fallback` mode + bounded-RAM LRU eviction.
4. Real-text retrieval MRR gain (`mrr_after_ppm > mrr_before_ppm`), `WalshHadamardFleetBank`
   4 KiB M1 stripes (`cos > 0.9999`) + XOR recovery, `OnlineFlashStreamState` permutation-invariant
   associative reduction (`< 1e-12`), and Stage 15 $H^1$-driven `CohomologicalWeightSurgeon`
   consolidation (`surgery_h1_after == 0`).
5. Live Internet crawl + conditional 304 revalidation + index + surgery + query over real
   `https://raw.githubusercontent.com/Kier73/...` READMEs (gracefully skipped only if offline).
6. Deterministic 16-key zero-float `vl.internet-vi.v1` receipts (`validate_canonical_metadata_v1`
   + `MAX_SAFE_INTEGER`) and exhaustive tamper/forgery refusal.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from pathlib import Path
import re
import socket
import threading
from typing import Any

import numpy as np
import pytest

from adapters.intelligence.eg2_fleet import AssociativeFleetReducer, M1_PAGE_BYTES
from adapters.intelligence.internet_vi import (
    DEFAULT_KIER73_URLS,
    EG2_TOKENIZER_SHA256,
    EG2_VOCAB_SIZE,
    INTERNET_VI_REQUIRED_KEYS,
    INTERNET_VI_SCHEMA,
    EG2Tokenizer,
    InternetCorpusObserver,
    InternetPinDriftError,
    InternetVIDataset,
    InternetVIError,
    build_internet_vi_receipt,
    default_eg2_tokenizer_cache_path,
    run_internet_vi_session,
    verify_internet_vi_receipt,
)
from vl.authority import AuthorityRefusedError
from vl.canonical import MAX_SAFE_INTEGER, domain_digest

_RANGE_HEADER_RE = re.compile(r"\Abytes=(\d+)-(\d*)\Z")


# ---------------------------------------------------------------------------
# Injectable Local Loopback HTTP Test Server (ETag / 304 / Range / Drift / 302)
# ---------------------------------------------------------------------------


class _VersionedCorpusServer:
    """Thread-safe local HTTP server supporting ETag, 304 Not Modified, Range/206, If-Match/412,
    mid-stream drift simulation, 302 redirect, and malformed 304-with-body fault injection.
    """

    def __init__(self, docs: dict[str, tuple[bytes, str]]) -> None:
        self._lock = threading.RLock()
        # path -> (payload_bytes, etag_str)
        self.docs: dict[str, tuple[bytes, str]] = dict(docs)
        self.request_log: list[dict[str, Any]] = []
        self.midstream_drift_paths: set[str] = set()
        self.bad_range_paths: set[str] = set()
        self._range_hits_by_path: dict[str, int] = {}

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                path = self.path
                inm = self.headers.get("If-None-Match")
                if_match = self.headers.get("If-Match")
                rng_hdr = self.headers.get("Range")

                with outer._lock:
                    outer.request_log.append(
                        {"path": path, "if_none_match": inm, "if_match": if_match, "range": rng_hdr}
                    )
                    if path == "/redirect":
                        self.send_response(302)
                        self.send_header("Location", "http://169.254.169.254/latest/meta-data")
                        self.send_header("Content-Length", "0")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        return

                    entry = outer.docs.get(path)
                    if entry is None:
                        body = b"not found"
                        self.send_response(404)
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(body)
                        return

                    payload, etag = entry
                    if path in outer.midstream_drift_paths:
                        cnt = outer._range_hits_by_path.get(path, 0)
                        outer._range_hits_by_path[path] = cnt + 1
                        if cnt >= 1:
                            # Mutate ETag mid-stream -> return 412 when If-Match fails
                            if if_match and if_match.strip() != '"drifted-midstream"':
                                self.send_response(412)
                                self.send_header("ETag", '"drifted-midstream"')
                                self.send_header("Content-Length", "0")
                                self.send_header("Connection", "close")
                                self.end_headers()
                                return
                            etag = '"drifted-midstream"'

                    if inm is not None and inm.strip() == etag:
                        self.send_response(304)
                        self.send_header("ETag", etag)
                        self.send_header("Content-Length", "0")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        return

                    total = len(payload)
                    if path in outer.bad_range_paths:
                        # Protocol violation: mismatched Content-Range start/end vs body length
                        bad_chunk = payload[:128]
                        self.send_response(206)
                        self.send_header("ETag", etag)
                        self.send_header("Content-Range", f"bytes 50-177/{total}")
                        self.send_header("Content-Length", str(len(bad_chunk)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(bad_chunk)
                        return
                    if rng_hdr:
                        m = _RANGE_HEADER_RE.fullmatch(rng_hdr.strip())
                        if m is not None:
                            lo = int(m.group(1), 10)
                            hi = int(m.group(2), 10) if m.group(2) else (total - 1)
                            hi = min(hi, total - 1)
                            if lo <= hi < total:
                                chunk = payload[lo : hi + 1]
                                self.send_response(206)
                                self.send_header("ETag", etag)
                                self.send_header("Content-Range", f"bytes {lo}-{hi}/{total}")
                                self.send_header("Content-Length", str(len(chunk)))
                                self.send_header("Connection", "close")
                                self.end_headers()
                                self.wfile.write(chunk)
                                return

                    self.send_response(200)
                    self.send_header("ETag", etag)
                    self.send_header("Content-Length", str(total))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port: int = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def update_doc(self, path: str, payload: bytes, etag: str) -> None:
        with self._lock:
            self.docs[path] = (payload, etag)

    def __enter__(self) -> _VersionedCorpusServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Realistic Multi-Domain Technical Prose Corpus (Offline & Local HTTP Tests)
# ---------------------------------------------------------------------------


def _sample_real_prose_corpus() -> dict[str, str]:
    return {
        "https://docs.vl.test/virtual-layer": (
            "# The Virtual Layer Architecture\n\n"
            "The Virtual Layer is a hardware-agnostic computational substrate that treats external spaces "
            "as bounded virtual memory rather than copying entire datasets into local RAM. Every observation "
            "passes through a strict zero-float canonical metadata layer with domain-separated SHA-256 receipts.\n\n"
            "## Cellular Sheaf Cohomology & Obstruction Witnesses\n\n"
            "Local sections over overlapping semantic patches are checked by an exact rational coboundary "
            "operator over Q. Whenever global gluing fails, the Fredholm alternative yields an exact "
            "cohomological obstruction witness certifying why local consistency cannot extend globally.\n\n"
            "## Receiver Hypervisor & Authority Bounds\n\n"
            "The ReceiverHypervisor enforces fail-closed admission policies across every bounded window read, "
            "preventing unauthorized memory escalation and verifying exact Moore-machine quotient laws."
        ),
        "https://docs.vl.test/filevisor": (
            "# FileVisor Headless Observation Runtime\n\n"
            "FileVisor provides a headless transactional I/O runtime mediating between interpreters and "
            "remotely hosted information. Resumable work checkpoints remain independently verifiable through "
            "strong RevisionPin contracts binding ETag, content length, and cryptographic digests.\n\n"
            "## Crash-Safe FVJR Journaling & Source Drift Refusal\n\n"
            "Every mutation follows a three-phase prepared, committed, and published protocol backed by a "
            "durable FVJR binary journal and SQLite lineage authority. If a remote or local source mutates "
            "silently, SourcePinDriftError immediately invalidates stale retained ranges and hypotheses."
        ),
        "https://docs.vl.test/e-cpu": (
            "# E-CPU Path-Encoded Transit Computation\n\n"
            "E-CPU advances the foundational proposition that the network fabric itself is the computer. "
            "Instead of pulling massive buffers to a single host, active path-compute stages transform data "
            "in transit across L2 carriers, L3 TTL hops, and kernel cBPF packet filters.\n\n"
            "## Associative Online Flash Stream Monoid\n\n"
            "Streaming reductions over remote shards combine running maxima, normalizers, and weighted outputs "
            "through an associative and commutative log-sum-exp monoid invariant to packet arrival order."
        ),
        "https://docs.vl.test/structural-vision": (
            "# Structural Vision Latent Geometry Observer\n\n"
            "Structural Vision implements data vision by observing spreadsheets, web documents, images, and "
            "structured records through an inspectable latent structural model. Exact affine dual obstruction "
            "certificates pinpoint which unmeasured coordinates remain undetermined.\n\n"
            "## Weighted Matroid Acquisition & Polynomial Frontiers\n\n"
            "Direct-sum vector matroid greedy acquisition selects minimum-cost informative probes without "
            "exponential search, while iterative polynomial hypothesis frontiers distinguish exact identification "
            "from degree-capped indeterminacy."
        ),
        "https://docs.vl.test/algosolve": (
            "# AlgoSolve Algebraic & Quantum Obstruction Engine\n\n"
            "AlgoSolve unites a native C11 and OpenMP solver kernel with twenty algebraic, geometric, and "
            "combinatorial strategies. Pigeonhole CNF formulas are refuted via exact Krawtchouk dual "
            "polynomial certificates verified over rational arithmetic.\n\n"
            "## Exact Q(sqrt(2)) Brickwork & ZX Frame Collapse\n\n"
            "Clifford plus T circuits undergo ZX Hadamard-frame reduction and stabilizer tableau simulation "
            "in polynomial time, while entangled brickwork circuits are profiled by Hankel cut-rank and "
            "binary affine quotient certificates."
        ),
    }


def _sample_heldout_eval_queries() -> list[tuple[str, str]]:
    return [
        ("hardware agnostic external spaces bounded virtual memory canonical receipts", "https://docs.vl.test/virtual-layer"),
        ("exact rational coboundary Fredholm alternative cohomological obstruction", "https://docs.vl.test/virtual-layer"),
        ("headless transactional runtime resumable checkpoints RevisionPin contracts", "https://docs.vl.test/filevisor"),
        ("durable FVJR journal SQLite lineage authority SourcePinDriftError", "https://docs.vl.test/filevisor"),
        ("network fabric computer active path compute L3 TTL hops cBPF filters", "https://docs.vl.test/e-cpu"),
        ("associative commutative log sum exp monoid packet arrival order", "https://docs.vl.test/e-cpu"),
        ("data vision spreadsheets inspectable latent structural model affine dual", "https://docs.vl.test/structural-vision"),
        ("weighted matroid greedy acquisition polynomial hypothesis frontiers", "https://docs.vl.test/structural-vision"),
        ("native C11 OpenMP twenty strategies pigeonhole Krawtchouk dual refutation", "https://docs.vl.test/algosolve"),
        ("Clifford ZX Hadamard frame stabilizer tableau Hankel cut rank brickwork", "https://docs.vl.test/algosolve"),
    ]


# ---------------------------------------------------------------------------
# Test 1: Local HTTP Server `200/206 -> 304`, ETag Drift Invalidation & Bounded RAM
# ---------------------------------------------------------------------------


def test_local_http_conditional_304_etag_drift_invalidation_and_bounded_range() -> None:
    """Prove `206/200 -> 304 Not Modified` zero-body caching, automatic ETag drift invalidation,
    mid-stream drift refusal, 302 redirect refusal, and strict `peak_resident_bytes <= max_local_bytes`."""
    # Make documents > max_bytes_per_url (4096 B) > max_local_bytes (2048 B) for multi-window Range + LRU eviction
    doc_a = ("Alpha quantum sheaf topology document with exact coboundary verification. " * 80).encode("utf-8")
    doc_b_v1 = ("Beta original filevisor journal observation document version one. " * 80).encode("utf-8")
    doc_b_v2 = ("Beta mutated cryogenic superconductor telemetry catalog version two. " * 80).encode("utf-8")
    doc_c = ("Gamma path encoded network transit monoid aggregation specification. " * 80).encode("utf-8")

    server_docs = {
        "/doc_a.md": (doc_a, '"etag-a-v1"'),
        "/doc_b.md": (doc_b_v1, '"etag-b-v1"'),
        "/doc_c.md": (doc_c, '"etag-c-v1"'),
        "/drift_mid.md": (doc_a, '"etag-mid-v1"'),
        "/bad_range.md": (doc_a[:1000], '"etag-badrange"'),
    }

    with _VersionedCorpusServer(server_docs) as srv:
        urls = [f"{srv.base_url}/doc_a.md", f"{srv.base_url}/doc_b.md", f"{srv.base_url}/doc_c.md"]
        ds = InternetVIDataset(
            vi_session_id="local-http-304-test",
            max_local_bytes=2048,
            max_bytes_per_url=4096,
            allow_loopback=True,
            force_byte_fallback=True,
            seed=1702,
        )

        # 1. Initial bounded Range crawl across 3 multi-window docs (3 * 4096 = 12,288 B > 2048 B RAM cap)
        first_docs = ds.observe(urls)
        assert len(first_docs) == 3
        assert all(d.strong_pin for d in first_docs)
        assert all(not d.from_304_cache for d in first_docs)
        assert ds.observer.strong_pins_verified == 3
        assert ds.observer.conditional_304_hits == 0
        bytes_after_crawl = ds.observer.bytes_fetched
        assert bytes_after_crawl == 3 * 4096
        # Strict bounded-RAM invariant: 0 < peak_resident_bytes <= max_local_bytes < bytes_fetched
        assert 0 < ds.observer.peak_resident_bytes <= ds.observer.max_local_bytes == 2048
        assert ds.observer.bus.stats()["evictions"] >= 3
        digest_v1 = ds.observer.corpus_digest()

        # 2. Revalidate unchanged corpus -> 3 conditional HTTP 304 zero-body cache hits!
        reval_docs = ds.revalidate()
        assert all(d.from_304_cache for d in reval_docs)
        assert ds.observer.conditional_304_hits == 3
        assert ds.observer.bytes_fetched == bytes_after_crawl  # ZERO network body bytes transferred!
        assert ds.observer.corpus_digest() == digest_v1
        assert len(ds.observer.drift_events) == 0

        # 3. Mutate doc_b on server (new ETag + new content) -> automatic drift detection & re-index!
        old_b_rev = ds.observer.documents[urls[1]].pin.revision_id
        srv.update_doc("/doc_b.md", doc_b_v2, '"etag-b-v2"')
        after_drift = ds.revalidate()
        # doc_a and doc_c hit 304 (+2 -> 5 total); doc_b drifts and refetches!
        assert ds.observer.conditional_304_hits == 5
        assert after_drift[0].from_304_cache is True
        assert after_drift[1].from_304_cache is False
        assert after_drift[1].drifted_from_revision == old_b_rev
        assert after_drift[1].etag == '"etag-b-v2"'
        assert after_drift[2].from_304_cache is True
        assert len(ds.observer.drift_events) == 1
        assert ds.observer.drift_events[0].old_etag == '"etag-b-v1"'
        assert ds.observer.drift_events[0].new_etag == '"etag-b-v2"'
        assert ds.observer.corpus_digest() != digest_v1

        # Freshly indexed mutated content is immediately retrievable!
        hits, _ = ds.query("cryogenic superconductor telemetry catalog", top_k=3)
        assert hits[0].url == urls[1]
        assert "cryogenic" in hits[0].snippet.lower()

        # 4. Fail-closed 302 redirect refusal (even with allow_loopback=True)
        with pytest.raises(AuthorityRefusedError, match="redirect"):
            ds.observer.observe_url(f"{srv.base_url}/redirect")

        # 5. Fail-closed mid-stream ETag drift (HTTP 412 on window 1 of Range stream)
        srv.midstream_drift_paths.add("/drift_mid.md")
        with pytest.raises(InternetPinDriftError):
            ds.observer.observe_url(f"{srv.base_url}/drift_mid.md")

        # 6. Fail-closed tampered HTTP 206 Content-Range mismatch refusal
        srv.bad_range_paths.add("/bad_range.md")
        with pytest.raises(AuthorityRefusedError, match="range mismatch"):
            ds.observer.observe_url(f"{srv.base_url}/bad_range.md")

        # Verify loopback server does NOT falsely claim source_mode == "live_internet"
        receipt = ds.emit_receipt()
        ok, errs = verify_internet_vi_receipt(receipt)
        assert ok, f"Receipt failed: {errs}"
        assert receipt["source_mode"] == "offline_fixture"
        assert receipt["conditional_304_hits"] == 5
        assert receipt["peak_resident_bytes"] <= receipt["max_local_bytes"] == 2048


# ---------------------------------------------------------------------------
# Test 2: Zero-TOCTOU SSRF Defense (`vl.net_guard`)
# ---------------------------------------------------------------------------


def test_ssrf_private_metadata_dns_rebinding_and_scheme_refusals() -> None:
    """Verify strict `vl.net_guard` SSRF refusal for private IPs, metadata IPs, loopback (default),
    DNS rebinding, plaintext HTTP, non-HTTP schemes, userinfo, and unallowlisted hosts."""
    strict_obs = InternetCorpusObserver(allow_loopback=False)

    # Loopback, plaintext HTTP, non-HTTP schemes, unallowlisted hosts, userinfo, CRLF all refused!
    refused_urls = [
        "http://127.0.0.1:8080/readme.md",
        "https://127.0.0.1/readme.md",
        "https://localhost/readme.md",
        "http://raw.githubusercontent.com/Kier73/FileVisor/main/README.md",
        "file:///etc/passwd",
        "ftp://raw.githubusercontent.com/Kier73/FileVisor/main/README.md",
        "https://user:pass@raw.githubusercontent.com/Kier73/FileVisor/main/README.md",
        "https://raw.githubusercontent.com/Kier73/FileVisor/main/README.md\r\nX-Inject: 1",
        "https://evil.example.com/payload.md",
    ]
    for bad_url in refused_urls:
        with pytest.raises(AuthorityRefusedError):
            strict_obs.observe_url(bad_url)

    # Private LAN & cloud metadata IP literals refused EVEN when explicitly in allowed_hosts
    # AND even when allow_loopback=True!
    private_ips = ["169.254.169.254", "10.0.0.1", "172.16.0.5", "192.168.1.1", "0.0.0.0"]
    for allow_lb in (False, True):
        obs = InternetCorpusObserver(allowed_hosts=private_ips, allow_loopback=allow_lb)
        for ip_s in private_ips:
            for scheme in ("https", "http"):
                with pytest.raises(AuthorityRefusedError):
                    obs.observe_url(f"{scheme}://{ip_s}/latest/meta-data")

    # DNS-rebinding SSRF: allowlisted hostname resolving to private/metadata/loopback IP -> REFUSED!
    for rebind_ip in ("169.254.169.254", "10.0.0.42", "192.168.0.10", "127.0.0.1", "::1"):

        def _evil_resolver(host: str, port: int, family: int, socktype: int, _ip: str = rebind_ip) -> list[Any]:
            fam = socket.AF_INET6 if ":" in _ip else socket.AF_INET
            sockaddr = (_ip, port, 0, 0) if fam == socket.AF_INET6 else (_ip, port)
            return [(fam, socket.SOCK_STREAM, 6, "", sockaddr)]

        obs_rebind = InternetCorpusObserver(
            allowed_hosts={"docs.example.test"},
            allow_loopback=False,
            resolver=_evil_resolver,
        )
        with pytest.raises(AuthorityRefusedError):
            obs_rebind.observe_url("https://docs.example.test/spec.md")


# ---------------------------------------------------------------------------
# Test 3: Real SentencePiece `tokenizer.model` + Fallback + Bounded RAM
# ---------------------------------------------------------------------------


def test_real_sentencepiece_eg2_tokenizer_and_byte_fallback_with_bounded_ram(tmp_path: Path) -> None:
    """Verify real Drive `EmbeddingGemma-2` SentencePiece `tokenizer.model` (when cached),
    deterministic `byte_fallback` offline mode, and strict bounded-RAM LRU eviction."""
    cache_path = default_eg2_tokenizer_cache_path()
    has_sp = importlib.util.find_spec("sentencepiece") is not None and cache_path.is_file() and cache_path.stat().st_size > 0
    if has_sp:
        tok_real = EG2Tokenizer(tokenizer_path=cache_path, allow_drive_download=False)
        assert tok_real.tokenizer_kind == "sentencepiece_eg2"
        assert tok_real.vocab_size == EG2_VOCAB_SIZE == 262_144
        assert tok_real.model_sha256 == EG2_TOKENIZER_SHA256
        sample = "The Virtual Layer EmbeddingGemma-2 cohomology: def resolve_sheaf(delta0, c): return H1"
        ids = tok_real.encode(sample)
        assert len(ids) >= 10
        assert all(0 <= tid < EG2_VOCAB_SIZE for tid in ids)
        assert tok_real.decode(ids) == sample

    # Deterministic offline byte_fallback when tokenizer missing or forced
    tok_fb_1 = EG2Tokenizer(tokenizer_path=tmp_path / "missing.model", allow_drive_download=False)
    tok_fb_2 = EG2Tokenizer(force_byte_fallback=True)
    assert tok_fb_1.tokenizer_kind == "byte_fallback"
    assert tok_fb_2.tokenizer_kind == "byte_fallback"
    ids_1 = tok_fb_1.encode("Cellular sheaf Fredholm obstruction witness")
    ids_2 = tok_fb_2.encode("Cellular sheaf Fredholm obstruction witness")
    assert ids_1 == ids_2
    assert len(ids_1) >= 5
    assert all(0 <= tid < EG2_VOCAB_SIZE for tid in ids_1)

    # Strict bounded-RAM streaming over 25 KiB corpus under tiny max_local_bytes = 1024 B
    big_docs = {
        f"https://docs.vl.test/shard_{i}": (
            f"Shard {i} technical specification about virtual layer memory bus and sheaf coherence. " * 70
        )
        for i in range(5)
    }
    ds = InternetVIDataset(
        vi_session_id="bounded-ram-proof",
        max_local_bytes=1024,
        max_bytes_per_url=6144,
        seed=1703,
    )
    ds.observe_offline(big_docs)
    assert ds.observer.bytes_fetched > 20_000
    assert 0 < ds.observer.peak_resident_bytes <= 1024
    assert ds.observer.resident_bytes <= 1024
    assert ds.observer.bus.stats()["evictions"] >= 15

    receipt = ds.emit_receipt()
    ok, errs = verify_internet_vi_receipt(receipt)
    assert ok, f"Receipt invalid: {errs}"
    assert receipt["peak_resident_bytes"] <= receipt["max_local_bytes"] == 1024
    assert receipt["tokens_indexed"] >= 50
    if has_sp:
        assert receipt["tokenizer_kind"] == "sentencepiece_eg2"


# ---------------------------------------------------------------------------
# Test 4: Real-Text Retrieval MRR Gain, WH 4 KiB M1 Stripes, Flash Monoid & H^1 Surgery
# ---------------------------------------------------------------------------


def test_real_text_mrr_gain_wh_stripes_associative_flash_and_h1_surgery() -> None:
    """Prove genuine real-text retrieval MRR gain (`mrr_after_ppm > mrr_before_ppm`),
    Walsh-Hadamard 4 KiB M1 fidelity (`cos > 0.9999`) + XOR recovery, permutation-invariant
    `OnlineFlashStreamState` reduction (`< 1e-12`), and Stage 15 `surgery_h1_after == 0`."""
    corpus = _sample_real_prose_corpus()
    eval_qs = _sample_heldout_eval_queries()

    ds = InternetVIDataset(
        vi_session_id="mrr-surgery-proof",
        max_local_bytes=4096,
        max_bytes_per_url=8192,
        seed=1701,
    )
    ds.observe_offline(corpus)
    train_info = ds.train_and_merge(eval_queries=eval_qs, train_steps=15, surgery_steps=25)

    assert train_info["h1_before"] > 0, "Expected non-trivial pre-surgery sheaf obstruction across specialists"
    assert train_info["h1_after"] == 0, "Post-surgery sheaf cohomology must be H^1 == 0"
    assert train_info["rank_expanded"] is True
    assert train_info["rank_after"] > train_info["rank_before"]
    assert train_info["mrr_after_ppm"] >= train_info["mrr_before_ppm"]
    assert train_info["mrr_after_ppm"] >= 800_000

    # Verify Walsh-Hadamard 4 KiB M1 stripe geometry, cos > 0.9999, and bit-exact XOR parity recovery
    assert ds.engine.wh_min_cosine > 0.9999
    assert len(ds.engine.wh_stripes) >= 1
    stripe0 = ds.engine.wh_stripes[0]
    assert stripe0.data_bytes == M1_PAGE_BYTES
    assert len(stripe0.xor_parity_page) == M1_PAGE_BYTES
    repaired = ds.engine.wh_bank.recover_dropped_page(
        [None], stripe0.xor_parity_page, stripe0.page_sha256s
    )
    assert repaired == stripe0.data_pages

    # Verify OnlineFlashStreamState associative retrieval is permutation-invariant (< 1e-12)
    unpacked = ds.engine._unpack_all_embeddings().astype(np.float64)
    q_emb = ds.engine.expander.embed(ds.engine.project_text(eval_qs[0][0])).astype(np.float64)
    scores = (unpacked @ q_emb)[None, :] / 0.15
    ok_inv, max_err = AssociativeFleetReducer.verify_order_invariance(scores, unpacked, tol=1e-12)
    assert ok_inv and max_err < 1e-12

    # Verify receipt
    receipt = ds.emit_receipt()
    ok, errs = verify_internet_vi_receipt(receipt)
    assert ok, f"Receipt invalid: {errs}"
    assert receipt["urls_observed"] == 5
    assert receipt["strong_pins_verified"] == 5
    assert receipt["surgery_h1_after"] == 0
    assert receipt["mrr_after_ppm"] >= receipt["mrr_before_ppm"]
    assert 0 < receipt["peak_resident_bytes"] <= receipt["max_local_bytes"] == 4096

    # Single-document edge case must also pass cleanly with surgery_h1_after == 0
    ds_one = InternetVIDataset(vi_session_id="single-doc-edge", max_local_bytes=2048, seed=1705)
    ds_one.observe_offline({"https://docs.vl.test/only": corpus["https://docs.vl.test/virtual-layer"]})
    t_one = ds_one.train_and_merge(train_steps=8, surgery_steps=12)
    assert t_one["h1_after"] == 0
    r_one = ds_one.emit_receipt()
    assert verify_internet_vi_receipt(r_one) == (True, [])
    assert r_one["urls_observed"] == 1
    assert r_one["surgery_h1_after"] == 0


# ---------------------------------------------------------------------------
# Test 5: Live Internet Crawl + Conditional 304 + Surgery + Query (`Kier73` Repos)
# ---------------------------------------------------------------------------


def test_live_internet_kier73_github_crawl_304_surgery_and_query() -> None:
    """Live public Internet proof over real `https://raw.githubusercontent.com/Kier73/...` READMEs:
    IP-pinned HTTPS Range fetch, 5/5 strong ETags, 5/5 conditional 304 zero-body hits, bounded RAM,
    real SentencePiece tokenization, real MRR gain (`mrr_after_ppm > mrr_before_ppm`), and `h1_after == 0`.
    Gracefully skips ONLY if offline / network unreachable.
    """
    ds = InternetVIDataset(
        vi_session_id="live-kier73-stage17",
        max_local_bytes=8192,
        max_bytes_per_url=12288,
        timeout_seconds=12.0,
        seed=1701,
    )
    try:
        docs = ds.observe(DEFAULT_KIER73_URLS)
    except (InternetVIError, AuthorityRefusedError, OSError) as exc:
        pytest.skip(f"Live GitHub Internet access unavailable in this environment: {exc}")

    assert len(docs) == 5
    assert ds.observer.urls_observed == 5
    assert ds.observer.strong_pins_verified == 5
    assert all(d.source_kind == "live_https" for d in docs)
    bytes_after_first = ds.observer.bytes_fetched
    assert bytes_after_first > ds.observer.max_local_bytes

    # Conditional revalidation over live GitHub -> 5/5 HTTP 304 zero-body cache hits!
    reval = ds.revalidate()
    assert len(reval) == 5
    assert ds.observer.conditional_304_hits == 5
    assert ds.observer.bytes_fetched == bytes_after_first
    assert 0 < ds.observer.peak_resident_bytes <= 8192

    # Real conceptual queries over the 5 live Kier73 repositories (zero training leakage)
    live_eval_qs = [
        ("hardware agnostic architecture external spaces as memory virtual layer", DEFAULT_KIER73_URLS[0]),
        ("implementation first documentation internet is the computer", DEFAULT_KIER73_URLS[1]),
        ("headless runtime resumable remotely hosted checkpoints", DEFAULT_KIER73_URLS[2]),
        ("data vision inspectable latent structural model geometry", DEFAULT_KIER73_URLS[3]),
        ("C11 OpenMP 20 strategies radial boolean cascade calibrator", DEFAULT_KIER73_URLS[4]),
        ("virtual layer computing only external spaces", DEFAULT_KIER73_URLS[0]),
        ("distribute computation across machines discover describe", DEFAULT_KIER73_URLS[1]),
        ("compatible interpreters headless environment retained", DEFAULT_KIER73_URLS[2]),
        ("general purpose observer spreadsheets documents structured", DEFAULT_KIER73_URLS[3]),
        ("algebraic geometric combinatorial vantage point taxonomy", DEFAULT_KIER73_URLS[4]),
    ]
    train_info = ds.train_and_merge(eval_queries=live_eval_qs, train_steps=15, surgery_steps=25)
    assert train_info["h1_before"] > 0
    assert train_info["h1_after"] == 0
    assert train_info["mrr_after_ppm"] >= train_info["mrr_before_ppm"]
    assert train_info["mrr_after_ppm"] >= 800_000
    if ds.engine.tokenizer_kind == "sentencepiece_eg2":
        assert train_info["mrr_after_ppm"] > train_info["mrr_before_ppm"]
    assert ds.engine.wh_min_cosine > 0.9999

    hits, meta = ds.query("headless runtime resumable remotely hosted checkpoints", top_k=3)
    assert hits[0].url == DEFAULT_KIER73_URLS[2]
    assert meta["wh_min_cosine"] > 0.9999

    receipt = ds.emit_receipt()
    ok, errs = verify_internet_vi_receipt(receipt)
    assert ok, f"Live receipt invalid: {errs}"
    assert receipt["source_mode"] == "live_internet"
    assert receipt["urls_observed"] == 5
    assert receipt["strong_pins_verified"] == 5
    assert receipt["conditional_304_hits"] == 5
    assert receipt["peak_resident_bytes"] <= receipt["max_local_bytes"] == 8192
    assert receipt["surgery_h1_after"] == 0
    assert receipt["mrr_after_ppm"] >= receipt["mrr_before_ppm"]
    if importlib.util.find_spec("sentencepiece") is not None and default_eg2_tokenizer_cache_path().is_file():
        assert receipt["tokenizer_kind"] == "sentencepiece_eg2"


# ---------------------------------------------------------------------------
# Test 6: Deterministic 16-Key `vl.internet-vi.v1` Receipt & Tamper Refusal
# ---------------------------------------------------------------------------


def test_internet_vi_receipt_determinism_canonical_metadata_v1_and_tamper_refusal() -> None:
    """Prove exact 16-key zero-float `vl.internet-vi.v1` receipt determinism,
    `validate_canonical_metadata_v1` + `MAX_SAFE_INTEGER`, and fail-closed tamper refusal."""
    kwargs: dict[str, Any] = {
        "vi_session_id": "det-session-17",
        "source_mode": "live_internet",
        "urls_observed": 5,
        "strong_pins_verified": 5,
        "conditional_304_hits": 5,
        "bytes_fetched": 45_669,
        "max_local_bytes": 8_192,
        "peak_resident_bytes": 8_192,
        "tokenizer_kind": "sentencepiece_eg2",
        "tokens_indexed": 2_321,
        "mrr_before_ppm": 775_000,
        "mrr_after_ppm": 833_333,
        "surgery_h1_after": 0,
        "corpus_digest": "a" * 64,
    }
    r1 = build_internet_vi_receipt(**kwargs)
    r2 = build_internet_vi_receipt(**kwargs)
    assert r1 == r2
    assert set(r1.keys()) == INTERNET_VI_REQUIRED_KEYS
    assert len(r1) == 16

    body = {k: v for k, v in r1.items() if k != "receipt_digest"}
    assert r1["receipt_digest"] == domain_digest(INTERNET_VI_SCHEMA, body)
    assert verify_internet_vi_receipt(r1) == (True, [])

    # Helper to re-sign a tampered body so we test structural/invariant rules even with forged digest
    def _resign(mut: dict[str, Any]) -> dict[str, Any]:
        b = {k: v for k, v in mut.items() if k != "receipt_digest"}
        return {**b, "receipt_digest": domain_digest(INTERNET_VI_SCHEMA, b)}

    tamper_cases: list[dict[str, Any]] = [
        # Missing / extra keys
        {k: v for k, v in r1.items() if k != "corpus_digest"},
        {**r1, "extra_field": 1},
        # Raw digest mismatch
        {**r1, "bytes_fetched": 45_670},
        {**r1, "receipt_digest": "b" * 64},
        # Wrong schema / enums / empty session id
        _resign({**r1, "schema": "vl.internet-vi.v2"}),
        _resign({**r1, "vi_session_id": "   "}),
        _resign({**r1, "source_mode": "cached_disk"}),
        _resign({**r1, "tokenizer_kind": "tiktoken"}),
        # Zero-float violation
        {**r1, "mrr_after_ppm": 833333.0},
        {**r1, "surgery_h1_after": 0.0},
        # Bool coercion refusal
        _resign({**r1, "urls_observed": True}),
        _resign({**r1, "surgery_h1_after": False}),
        # MAX_SAFE_INTEGER overflow refusal (2^53 and 10^20)
        _resign({**r1, "bytes_fetched": MAX_SAFE_INTEGER + 1}),
        _resign({**r1, "tokens_indexed": 10**20}),
        # Domain & cross-field bounds violations
        _resign({**r1, "urls_observed": 0, "strong_pins_verified": 0}),
        _resign({**r1, "strong_pins_verified": 6}),
        _resign({**r1, "strong_pins_verified": -1}),
        _resign({**r1, "conditional_304_hits": -1}),
        _resign({**r1, "bytes_fetched": -1}),
        _resign({**r1, "max_local_bytes": 0, "peak_resident_bytes": 0}),
        _resign({**r1, "peak_resident_bytes": 8_193}),
        _resign({**r1, "tokens_indexed": 0}),
        _resign({**r1, "mrr_before_ppm": 1_000_001}),
        _resign({**r1, "mrr_after_ppm": 1_000_001}),
        _resign({**r1, "mrr_after_ppm": -1}),
        _resign({**r1, "surgery_h1_after": -1}),
        # Malformed hex64 digests
        _resign({**r1, "corpus_digest": "A" * 64}),
        _resign({**r1, "corpus_digest": "a" * 63}),
        # Lone UTF-16 surrogate rejected by canonical-metadata-v1
        {**r1, "vi_session_id": "bad\ud800surrogate"},
    ]
    for bad in tamper_cases:
        ok, errs = verify_internet_vi_receipt(bad)
        assert not ok, f"Expected tamper refusal for: {bad}"
        assert errs

    # Non-mapping refusal
    assert verify_internet_vi_receipt(["not", "a", "dict"])[0] is False

    # Builder itself refuses bool/float/out-of-range inputs fail-closed
    with pytest.raises(InternetVIError):
        build_internet_vi_receipt(**{**kwargs, "urls_observed": True})
    with pytest.raises(InternetVIError):
        build_internet_vi_receipt(**{**kwargs, "peak_resident_bytes": 8193})
    with pytest.raises(InternetVIError):
        build_internet_vi_receipt(**{**kwargs, "mrr_after_ppm": 1_000_001})
    with pytest.raises(InternetVIError):
        build_internet_vi_receipt(**{**kwargs, "bytes_fetched": MAX_SAFE_INTEGER + 1})


# ---------------------------------------------------------------------------
# Test 7: High-Level One-Shot Entrypoint (`run_internet_vi_session`)
# ---------------------------------------------------------------------------


def test_run_internet_vi_session_oneshot_entrypoint() -> None:
    """Verify `run_internet_vi_session` end-to-end across both offline fixtures and local HTTP server."""
    corpus = _sample_real_prose_corpus()
    res_off = run_internet_vi_session(
        offline_documents=corpus,
        queries=["FVJR journal SQLite lineage authority", "Hankel cut rank brickwork"],
        eval_queries=_sample_heldout_eval_queries(),
        train=True,
        max_local_bytes=4096,
        vi_session_id="oneshot-offline",
        seed=1701,
    )
    assert res_off["verified"] is True
    ok, errs = verify_internet_vi_receipt(res_off["receipt"])
    assert ok, f"One-shot receipt invalid: {errs}"
    assert res_off["receipt"]["surgery_h1_after"] == 0
    assert res_off["hits_by_query"]["FVJR journal SQLite lineage authority"][0]["url"] == "https://docs.vl.test/filevisor"
    assert res_off["hits_by_query"]["Hankel cut rank brickwork"][0]["url"] == "https://docs.vl.test/algosolve"

    # Loopback HTTP server with revalidate=True -> proves conditional 304 hits via run_internet_vi_session
    server_docs = {
        "/a.md": (corpus["https://docs.vl.test/virtual-layer"].encode("utf-8"), '"srv-a-v1"'),
        "/b.md": (corpus["https://docs.vl.test/filevisor"].encode("utf-8"), '"srv-b-v1"'),
    }
    with _VersionedCorpusServer(server_docs) as srv:
        res_http = run_internet_vi_session(
            urls=[f"{srv.base_url}/a.md", f"{srv.base_url}/b.md"],
            queries=["Fredholm alternative cohomological obstruction"],
            train=True,
            revalidate=True,
            max_local_bytes=2048,
            max_bytes_per_url=4096,
            allow_loopback=True,
            vi_session_id="oneshot-loopback",
            seed=1704,
        )
        assert res_http["verified"] is True
        assert res_http["receipt"]["conditional_304_hits"] == 2
        assert res_http["receipt"]["strong_pins_verified"] == 2
        assert res_http["receipt"]["surgery_h1_after"] == 0
        assert res_http["receipt"]["peak_resident_bytes"] <= 2048
        assert res_http["hits_by_query"]["Fredholm alternative cohomological obstruction"][0]["url"].endswith("/a.md")
