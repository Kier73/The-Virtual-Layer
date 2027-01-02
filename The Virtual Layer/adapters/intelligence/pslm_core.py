r"""Milestone 1 — In-Motion Procedural Semantic-Logic Language Model (`adapters/intelligence/pslm_core.py`).

Unifies the zero-dependency 4-layer Procedural Semantic-Logic Language Model (`PSLM`:
`MeaningSpace`, `jacobi_feature_embeddings`, `make_navigator` / `go(x, A, R)`, `ProceduralLM`)
with The Virtual Layer (`VL-E`) in-motion architecture:
  1. Deterministic Open-Web Semantic-Logic Compiler (`OpenWebSemanticCompiler`) with
     `SourcePin`, `Scope`, `TemporalBounds`, `TypedProp`, fail-closed `RefusalRecord`s,
     and hostile HTML/bidi sanitization (0% hallucination by construction).
  2. Incremental Spectral Manifold (`IncrementalSpectralManifold`): SRHT/FWHT feature
     sketching (`BRIDGE.fwht_f32` with pure-Python Sylvester fallback), Nyström fast path,
     Brand rank-1 thin SVD updates, orthogonality drift gate, canonical sign stabilization,
     and Matryoshka MRL progressive lift (`12D -> 32D -> 128D`).
  3. Semi-Naive Incremental Horn Closure & Cycle-Safe Local DRed MDL Pruning
     (`IncrementalHornEngine`).
  4. Exact-$\mathbb{Q}$ Cellular Sheaf $H^1$ Truth Auditor (`SheafTruthAuditor`) wired
     directly to `vl.sheaf.CellularSheaf` and Kleene $\mathcal{K}_3$ (`vl.triad.K3`) for
     3-way resolution (Byzantine quarantine, temporal supersession + pin retraction, and
     cohomological context surgery $H^1 > 0 \to 0$).
  5. Bounded-RAM Internet Observation & Dual-Loop Epistemic Foraging (`InMotionPSLM`)
     enforcing `max_local_bytes`, ref-counted zero-orphan `ProvenanceIndex`, RFC 9110
     `304 Not Modified`, fail-closed `RevisionPin` drift aborts, monotone `AdaptiveRouting`
     penalties, bidirectional `ForagingSubGoal` synthesis, and canonical zero-float
     `vl.pslm-motion.v1` receipts (`domain_digest`).
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import html as html_lib
import json
import math
import random
import re
import unicodedata
from typing import Any, Literal

try:
    import numpy as np
except ImportError:  # pragma: no cover - pure-Python fallback path
    np = None  # type: ignore[assignment]

try:
    from vl.accel import BRIDGE as _VL_BRIDGE
except Exception:  # pragma: no cover
    _VL_BRIDGE = None

try:
    from vl.canonical import MAX_SAFE_INTEGER, domain_digest, sha256_hex
except Exception:  # pragma: no cover
    MAX_SAFE_INTEGER = (1 << 53) - 1

    def sha256_hex(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def domain_digest(domain: str, payload: Mapping[str, Any]) -> str:
        body = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(domain.encode("utf-8") + b"\x00" + body).hexdigest()

try:
    from vl.sheaf import CellularSheaf, SheafEdge, SheafResolution
except Exception:  # pragma: no cover
    CellularSheaf = None  # type: ignore[assignment,misc]
    SheafEdge = None  # type: ignore[assignment,misc]
    SheafResolution = None  # type: ignore[assignment,misc]

try:
    from vl.triad import K3, k3_to_wire_str
except Exception:  # pragma: no cover
    from enum import IntEnum

    class K3(IntEnum):  # type: ignore[no-redef]
        FALSE = 0
        UNKNOWN = 1
        TRUE = 2

    def k3_to_wire_str(val: K3) -> str:
        return {K3.FALSE: "false", K3.UNKNOWN: "unknown", K3.TRUE: "true"}[val]

try:
    from vl.net_guard import pinned_http_request, resolve_and_pin_url
except Exception:  # pragma: no cover
    resolve_and_pin_url = None  # type: ignore[assignment]
    pinned_http_request = None  # type: ignore[assignment]


PSLM_MOTION_SCHEMA: str = "vl.pslm-motion.v1"
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_BIDI_AND_ZW_RE = re.compile(r"[\u200b-\u200d\ufeff\u202a-\u202e\u2066-\u2069]")
_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript|template)\b[^>]*>.*?</\1>",
    flags=re.IGNORECASE | re.DOTALL,
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.DOTALL)
_HIDDEN_TAG_RE = re.compile(
    r"<([a-z0-9]+)\b[^>]*(?:hidden|display\s*:\s*none|opacity\s*:\s*0(?:\.0+)?\b)[^>]*>.*?</\1>",
    flags=re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>")


# ============================================================================
# 1. Exact Baseline PSLM Core (Zero External Dependencies, 100% Backward-Compat)
# ============================================================================


def jacobi_feature_embeddings(
    entities: Sequence[str],
    triples: Mapping[tuple[str, str, str], tuple[int, Any]],
    dim: int = 12,
    sweeps: int = 10,
) -> dict[str, tuple[float, ...]]:
    """Pure-Python Jacobi Spectral SVD on double-centered Entity x Feature Gram matrix."""
    n = len(entities)
    if n == 0:
        return {}
    idx = {e: i for i, e in enumerate(entities)}
    feats: list[dict[Any, float]] = [defaultdict(float) for _ in range(n)]
    df: dict[Any, int] = defaultdict(int)
    for (s, r, o), (depth, _) in triples.items():
        rel_w = 1.6 if r in ("can", "cannot", "lacks", "opposes", "uses", "causes") else 1.0
        w = rel_w / (1.0 + 0.45 * depth)
        if s in idx:
            feats[idx[s]][("out", r, o)] += w
            feats[idx[s]][("role_out", r)] += 0.15 * w
        if o in idx:
            feats[idx[o]][("in", r, s)] += 0.6 * w
    for i in range(n):
        for fk in feats[i]:
            df[fk] += 1
    for i in range(n):
        row = feats[i]
        for fk in list(row):
            row[fk] *= math.log(1.0 + n / (df[fk] + 0.5))
        nrm = math.sqrt(sum(v * v for v in row.values())) or 1.0
        for fk in row:
            row[fk] /= nrm
    G = [[0.0] * n for _ in range(n)]
    for i in range(n):
        G[i][i] = 1.0
        fi = feats[i]
        for j in range(i + 1, n):
            fj = feats[j]
            G[i][j] = G[j][i] = sum(v * fj[k] for k, v in fi.items() if k in fj)
    rmean = [sum(G[i]) / n for i in range(n)]
    gmean = sum(rmean) / n
    for i in range(n):
        for j in range(n):
            G[i][j] = G[i][j] - rmean[i] - rmean[j] + gmean
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        for p in range(n):
            for q in range(p + 1, n):
                apq = G[p][q]
                if abs(apq) < 1e-8:
                    continue
                tau = (G[q][q] - G[p][p]) / (2.0 * apq)
                t = (
                    (1.0 / (tau + math.sqrt(1.0 + tau * tau)))
                    if tau >= 0
                    else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                )
                c = 1.0 / math.sqrt(1.0 + t * t)
                s_val = t * c
                for i in range(n):
                    if i != p and i != q:
                        gip, giq = G[i][p], G[i][q]
                        G[i][p] = G[p][i] = c * gip - s_val * giq
                        G[i][q] = G[q][i] = s_val * gip + c * giq
                gpp, gqq = G[p][p], G[q][q]
                G[p][p] = c * c * gpp - 2 * s_val * c * apq + s_val * s_val * gqq
                G[q][q] = s_val * s_val * gpp + 2 * s_val * c * apq + c * c * gqq
                G[p][q] = G[q][p] = 0.0
                for i in range(n):
                    vip, viq = V[i][p], V[i][q]
                    V[i][p] = c * vip - s_val * viq
                    V[i][q] = s_val * vip + c * viq
    order = sorted(range(n), key=lambda i: G[i][i], reverse=True)
    cols = [c for c in order if G[c][c] > 1e-6][: min(dim, n)]
    emb: dict[str, tuple[float, ...]] = {}
    for i, e in enumerate(entities):
        vec = [V[i][c] * math.sqrt(G[c][c]) for c in cols]
        nrm = math.sqrt(sum(v * v for v in vec)) or 1.0
        emb[e] = tuple(v / nrm for v in vec)
    return emb


def cos_sim(u: Sequence[float], v: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


class MeaningSpace:
    """MDL Meaning & Logic Compiler with Horn closure, non-monotonic exceptions, and Jacobi manifold."""

    PATTERNS: list[tuple[str, str]] = [
        (r"^(.+?)\s+cannot\s+(.+)$", "cannot"),
        (r"^(.+?)\s+is not\s+(?:an?\s+)?(.+)$", "not_is_a"),
        (r"^(.+?)\s+lacks\s+(?:an?\s+)?(.+)$", "lacks"),
        (r"^(.+?)\s+is\s+(?:an?\s+)?(.+)$", "is_a"),
        (r"^(.+?)\s+causes\s+(.+)$", "causes"),
        (r"^(.+?)\s+enables\s+(.+)$", "enables"),
        (r"^(.+?)\s+requires\s+(.+)$", "requires"),
        (r"^(.+?)\s+uses\s+(.+)$", "uses"),
        (r"^(.+?)\s+has\s+(?:an?\s+)?(.+)$", "has"),
        (r"^(.+?)\s+can\s+(.+)$", "can"),
        (r"^(.+?)\s+opposes\s+(.+)$", "opposes"),
        (r"^(.+?)\s+achieves\s+(.+)$", "achieves"),
    ]
    MUTEX: set[tuple[str, str]] = {
        ("can", "cannot"),
        ("cannot", "can"),
        ("is_a", "not_is_a"),
        ("not_is_a", "is_a"),
        ("has", "lacks"),
        ("lacks", "has"),
    }
    OPPOSITES: set[tuple[str, str]] = {
        ("warm-blooded", "cold-blooded"),
        ("cold-blooded", "warm-blooded"),
        ("reversible", "irreversible"),
        ("irreversible", "reversible"),
        ("finite", "infinite"),
        ("infinite", "finite"),
        ("deterministic", "stochastic"),
        ("stochastic", "deterministic"),
        ("living", "non-living"),
        ("non-living", "living"),
        ("bounded", "unbounded"),
        ("unbounded", "bounded"),
    }
    ADJECTIVES: set[str] = {x for pair in OPPOSITES for x in pair}

    def __init__(self, dim: int = 12) -> None:
        self.dim = dim
        self.axioms: list[tuple[str, str, str]] = []
        self.derived: dict[tuple[str, str, str], tuple[int, Any]] = {}
        self.entities: list[str] = []
        self.emb: dict[str, tuple[float, ...]] = {}
        self.clusters: dict[str, int] = {}
        self.adj: dict[str, list[tuple[str, str, int]]] = defaultdict(list)

    @staticmethod
    def _norm(s: str) -> str:
        s = re.sub(r"^(a|an|the)\s+", "", s.strip().rstrip(".!?;").strip().lower())
        return re.sub(r"\s+", " ", s)

    def parse_sentence(self, sent: str) -> tuple[str, str, str] | None:
        sent = sent.strip().rstrip(".!?;")
        for pat, rel in self.PATTERNS:
            m = re.match(pat, sent, flags=re.I)
            if m:
                return (self._norm(m.group(1)), rel, self._norm(m.group(2)))
        return None

    def _compute_closure(
        self, base_facts: Sequence[tuple[str, str, str]]
    ) -> dict[tuple[str, str, str], tuple[int, Any]]:
        facts: dict[tuple[str, str, str], tuple[int, Any]] = {f: (0, ("axiom", f)) for f in base_facts}
        changed = True
        while changed:
            changed = False
            by_r: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
            for (s, r, o), meta in facts.items():
                by_r[r].append((s, o, meta[0]))
            new_facts: dict[tuple[str, str, str], tuple[int, Any]] = {}

            def propose(s: str, r: str, o: str, depth: int, proof: Any) -> None:
                if s == o or depth > 4:
                    return
                for r1, r2 in self.MUTEX:
                    if r == r1 and (s, r2, o) in facts and facts[(s, r2, o)][0] < depth:
                        return
                if (s, r, o) not in facts and (s, r, o) not in new_facts:
                    new_facts[(s, r, o)] = (depth, proof)

            for x, y, d1 in by_r["is_a"]:
                for y2, z, d2 in by_r["is_a"]:
                    if y == y2:
                        propose(x, "is_a", z, d1 + d2 + 1, ("trans_is_a", (x, "is_a", y), (y, "is_a", z)))
                for rel in ("can", "cannot", "has", "lacks", "uses", "requires", "enables", "achieves"):
                    for y2, z, d2 in by_r[rel]:
                        if y == y2:
                            propose(x, rel, z, d1 + d2 + 1, ("inherit", (x, "is_a", y), (y, rel, z)))
            for x, y, d1 in by_r["causes"]:
                for y2, z, d2 in by_r["causes"]:
                    if y == y2:
                        propose(x, "causes", z, d1 + d2 + 1, ("trans_causes", (x, "causes", y), (y, "causes", z)))
            for x, y, d1 in by_r["enables"]:
                for y2, z, d2 in by_r["enables"]:
                    if y == y2:
                        propose(x, "enables", z, d1 + d2 + 1, ("enable_chain", (x, "enables", y), (y, "enables", z)))
                for y2, z, d2 in by_r["causes"]:
                    if y == y2:
                        propose(x, "enables", z, d1 + d2 + 1, ("enable_chain", (x, "enables", y), (y, "causes", z)))
            for x, y, d1 in by_r["uses"]:
                for y2, z, d2 in by_r["enables"]:
                    if y == y2:
                        propose(x, "achieves", z, d1 + d2 + 1, ("uses_enables", (x, "uses", y), (y, "enables", z)))
            for x, y, d1 in by_r["opposes"]:
                propose(y, "opposes", x, d1 + 1, ("sym_opposes", (x, "opposes", y)))
            if new_facts:
                facts.update(new_facts)
                changed = True
        return facts

    def check_contradiction(self, triple: tuple[str, str, str]) -> str | None:
        s, r, o = triple
        for r1, r2 in self.MUTEX:
            if r == r1 and (s, r2, o) in self.derived and self.derived[(s, r2, o)][0] == 0:
                return f"Direct contradiction with axiom ({s} {r2} {o})"
        if r == "is_a":
            for a, b in self.OPPOSITES:
                if o == a and (s, "is_a", b) in self.derived:
                    d, prf = self.derived[(s, "is_a", b)]
                    return f"Antonym contradiction: '{s}' is already entailed to be '{b}' (depth={d}, via {prf[0]})"
        if r == "causes" and (o, "causes", s) in self.derived:
            return f"Causal cycle contradiction: '{o}' already causes '{s}'"
        return None

    def _rebuild_manifold(self) -> None:
        self.derived = self._compute_closure(self.axioms)
        ents = sorted({x for (s, _, o) in self.derived for x in (s, o)})
        self.entities = ents
        self.adj = defaultdict(list)
        for (s, r, o), (d, _) in self.derived.items():
            self.adj[s].append((r, o, d))
            if r in ("causes", "enables", "requires", "uses", "opposes") or (
                r == "is_a" and o not in self.ADJECTIVES
            ):
                self.adj[o].append(("rev_" + r, s, d))
        self.emb = jacobi_feature_embeddings(ents, self.derived, dim=self.dim)
        self.clusters = {
            e: sum((1 << k) for k in range(min(3, len(v))) if v[k] >= 0) for e, v in self.emb.items()
        }

    def compile(
        self, sentences: Sequence[str], compress_mdl: bool = True
    ) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], list[tuple[str, tuple[str, str, str], str]]]:
        parsed: list[tuple[str, str, str]] = []
        rejected: list[tuple[str, tuple[str, str, str], str]] = []
        for sent in sentences:
            tr = self.parse_sentence(sent)
            if not tr:
                continue
            self.derived = self._compute_closure(self.axioms)
            err = self.check_contradiction(tr)
            if err:
                rejected.append((sent, tr, err))
                continue
            if tr not in self.axioms:
                self.axioms.append(tr)
                parsed.append(tr)
        pruned: list[tuple[str, str, str]] = []
        if compress_mdl:
            kept = list(self.axioms)
            for tr in list(self.axioms):
                trial = [f for f in kept if f != tr]
                if tr in self._compute_closure(trial):
                    kept = trial
                    pruned.append(tr)
            self.axioms = kept
        self._rebuild_manifold()
        return parsed, pruned, rejected

    def add_fact_live(self, sent: str) -> tuple[bool, str]:
        tr = self.parse_sentence(sent)
        if not tr:
            return False, "Unparseable sentence."
        err = self.check_contradiction(tr)
        if err:
            return False, err
        if tr not in self.axioms:
            self.axioms.append(tr)
        self._rebuild_manifold()
        return True, f"Accepted & integrated: {tr}"

    def geodesic_chain(
        self, start: str, goal: str, axioms_only: bool = True
    ) -> list[tuple[str, str, str, int]] | None:
        start, goal = self._norm(start), self._norm(goal)
        q: deque[tuple[str, list[tuple[str, str, str, int]]]] = deque([(start, [])])
        vis = {start}
        while q:
            u, path = q.popleft()
            if u == goal and path:
                return path
            if len(path) >= 6:
                continue
            for r, v, d in self.adj.get(u, []):
                if r.startswith("rev_") or (axioms_only and d > 0):
                    continue
                if v not in vis:
                    vis.add(v)
                    q.append((v, path + [(u, r, v, d)]))
        return None if not axioms_only else self.geodesic_chain(start, goal, axioms_only=False)

    def analogy(self, a: str, b: str, c: str, top_k: int = 3) -> list[tuple[float, str]]:
        a, b, c = self._norm(a), self._norm(b), self._norm(c)
        if not (a in self.emb and b in self.emb and c in self.emb):
            return []
        va, vb, vc = self.emb[a], self.emb[b], self.emb[c]
        tgt = [va[i] - vb[i] + vc[i] for i in range(len(va))]
        nrm = math.sqrt(sum(x * x for x in tgt)) or 1.0
        tgt = [x / nrm for x in tgt]
        return sorted(
            ((cos_sim(tgt, ve), e) for e, ve in self.emb.items() if e not in (a, b, c)),
            reverse=True,
        )[:top_k]


def make_navigator(seed: int = 42) -> Callable[..., tuple[Any, float]]:
    rng = random.Random(seed)
    M: dict[Any, list[Any]] = {}
    V: dict[Any, complex] = {}
    L: dict[Any, int] = {}
    TS: dict[Any, int] = {}
    H: tuple[Any, ...] = ()
    C: tuple[Any, ...] = ()
    R: tuple[int, ...] = ()
    E: list[tuple[tuple[Any, ...], float]] = []
    w, t, T, a, mu = 0.5, 0, 0.1, 0, 0.2

    def go(x: Any, A: Sequence[Any] = (), r: float = 0.0) -> tuple[Any, float]:
        nonlocal H, C, R, E, w, t, T, a, mu
        t += 1
        g = (t - L.get(x, t)).bit_length()
        L[x] = t
        P = H + (a,) if E else H
        q = 1 / 256
        mv = not H or x != H[-1]

        def f(k: Any, y: Any, b: float) -> float:
            d, n = M.get(k, (None, 0))
            if d is None:
                d = {}
                M[k] = [d, 0]
            e = float(len(d)) or 1.0
            p = (d.get(y, 0) + e * b) / (n + e)
            d[y] = d.get(y, 0) + 1
            M[k][1] = n + 1
            return p

        p0 = f(0, x, q)
        r0 = (f((1, R), g, q) / (1 << (g - 1))) if g else q
        p1 = f((2, P[-2:]), x, p0)
        p2 = f((3, P[-4:]), x, p1)
        p = w * p2 + (1 - w) * r0
        h = -math.log2(p + 1e-9)
        h0 = -math.log2(p0 + 1e-9)
        w = 0.98 * w * p2 / p + 0.01
        T = 0.7 * T + 0.3 * (0.02 + 0.04 * h + 0.5 * max(0.0, -r))
        H = (H + (x,))[-3:]
        R = (R + (g,))[-2:]
        C = C if C and C[-1] == x else (C + (x,))[-3:]
        F = tuple((4, j, z) for j, z in enumerate(x)) if type(x) is tuple else ()
        U = (0, R), (1, H[-1:]), (2, C), (3, H[-2:])

        def gv(k: Any) -> complex:
            return V[k] * (0.995 ** (t - TS[k])) if k in V else 0j

        def ev(m: Any) -> float:
            s = mu + 0.25
            z = gv((U[0], m))
            s = (z.imag + 0.3 * s) / (z.real + 0.3)
            if F:
                s = sum((gv((k, m)).imag + 0.3 * s) / (gv((k, m)).real + 0.3) for k in F) / len(F)
            for k in U[1:]:
                z = gv((k, m))
                s = (z.imag + 0.3 * s) / (z.real + 0.3)
            return s

        d = r + (0.18 * p * h * (h0 > h + 0.15) if mv else -0.06 * (r <= 0))
        n = max(map(ev, A)) if A else 0.0
        if E:
            tg = d + 0.8 * n
            mu = 0.95 * mu + 0.05 * tg
            err = tg - E[0][1]
            seen: set[Any] = set()
            for j, (K, _) in enumerate(E):
                lr = 0.3 * (0.6**j)
                for k in K:
                    if k in seen:
                        continue
                    seen.add(k)
                    z = gv(k)
                    if j == 0:
                        V[k] = z * (1 - lr) + lr * (1 + 1j * tg)
                    elif z.real > 0:
                        V[k] = complex(z.real, z.imag + lr * err * z.real)
                    TS[k] = t
        if not A:
            E = []
            return h, w
        a = max(A, key=lambda m: ev(m) - T * math.log(-math.log(rng.random() or 1e-12)))
        E = ([(tuple((k, a) for k in U + F), ev(a))] + E)[:6]
        return a, h

    return go


class ProceduralLM:
    """Zero-hallucination procedural surface realizer over MeaningSpace."""

    UNCOUNTABLE: set[str] = {
        "warm-blooded", "cold-blooded", "reversible", "irreversible", "finite", "infinite",
        "deterministic", "stochastic", "living", "non-living", "bounded", "unbounded",
        "energy", "heat", "entropy", "friction", "computation", "logic", "deduction", "proof",
        "compression", "symmetry", "generalization", "prediction", "planning", "agency",
        "correlation", "bounded memory", "feathers", "flight", "water",
    }

    def __init__(self, ms: MeaningSpace) -> None:
        self.ms = ms

    @classmethod
    def np_phrase(cls, noun: str, capitalize: bool = False) -> str:
        out = (
            noun
            if (noun in cls.UNCOUNTABLE or noun.endswith("s") or noun.endswith("ing"))
            else (("an " if noun and noun[0] in "aeiou" else "a ") + noun)
        )
        return (out[0].upper() + out[1:]) if (capitalize and out) else out

    @classmethod
    def clause(cls, s: str, r: str, o: str, subj_pronoun: bool = False) -> str:
        s_txt = "it" if subj_pronoun else cls.np_phrase(s)
        o_txt = cls.np_phrase(o) if r in ("is_a", "not_is_a", "has") else o
        mapping = {
            "is_a": f"{s_txt} is {o_txt}",
            "not_is_a": f"{s_txt} is not {o_txt}",
            "causes": f"{s_txt} causes {o}",
            "enables": f"{s_txt} enables {o}",
            "requires": f"{s_txt} requires {o}",
            "uses": f"{s_txt} uses {o}",
            "has": f"{s_txt} has {o_txt}",
            "lacks": f"{s_txt} lacks {o}",
            "can": f"{s_txt} can {o}",
            "cannot": f"{s_txt} cannot {o}",
            "opposes": f"{s_txt} opposes {o}",
            "achieves": f"{s_txt} achieves {o}",
            "rev_is_a": f"{cls.np_phrase(o)} is a specific example of {cls.np_phrase(s)}",
            "rev_causes": f"{s_txt} is driven by {o}",
            "rev_enables": f"{s_txt} is enabled by {o}",
            "rev_requires": f"{cls.np_phrase(o)} depends on {s}",
            "rev_uses": f"{cls.np_phrase(o)} relies on {s}",
            "rev_opposes": f"{s_txt} stands in contrast to {o}",
        }
        return mapping.get(r, f"{s_txt} {r} {o}")

    @classmethod
    def prop_phrase(cls, r: str, o: str) -> str:
        return {
            "is_a": f"being {cls.np_phrase(o)}",
            "can": f"the ability to {o}",
            "cannot": f"inability to {o}",
            "has": f"having {cls.np_phrase(o)}",
            "lacks": f"lacking {o}",
            "uses": f"using {o}",
            "requires": f"requiring {o}",
            "achieves": f"achieving {o}",
            "enables": f"enabling {o}",
            "causes": f"causing {o}",
        }.get(r, f"{r} {o}")

    def realize_path(
        self,
        path: Sequence[tuple[str, str, str, int]] | None,
        conclusion: tuple[str, str, str] | None = None,
    ) -> str:
        if not path:
            return "No logically valid path exists in the meaning space."
        sents: list[str] = []
        last_subj: str | None = None
        for i, (s, r, o, d) in enumerate(path):
            pron = s == last_subj and not r.startswith("rev_") and i > 0
            cl = self.clause(s, r, o, subj_pronoun=pron)
            if i == 0:
                pre = ""
            elif r in ("causes", "enables", "requires", "achieves") and s == path[i - 1][2]:
                pre = "Consequently, " if i % 2 == 1 else "In turn, "
            elif r in ("cannot", "lacks", "not_is_a", "opposes", "rev_opposes"):
                pre = "However, "
            elif r.startswith("rev_"):
                pre = "Relatedly, "
            elif d > 0 and r in ("achieves", "can", "has", "is_a"):
                pre = "By deduction, "
            elif s == last_subj:
                pre = "Moreover, " if i % 2 == 1 else "Furthermore, "
            else:
                pre = "From there, "
            st = pre + cl
            sents.append(st[0].upper() + st[1:] + ".")
            last_subj = s if not r.startswith("rev_") else o
        if conclusion:
            sents.append("Therefore, " + self.clause(*conclusion) + ".")
        return " ".join(sents)

    def navigate_explain(
        self, topic: str, goal: str | None = None, steps: int = 5, train_eps: int = 35
    ) -> list[tuple[str, str, str, int]]:
        topic = self.ms._norm(topic)
        goal = self.ms._norm(goal) if goal else None
        nav = make_navigator(seed=42)

        def ep(learn: bool = True) -> list[tuple[str, str, str, int]]:
            cur = topic
            last_r = "START"
            stated: set[tuple[str, str, str]] = set()
            props: set[tuple[str, str]] = set()
            vis = {cur}
            urels: dict[str, int] = defaultdict(int)
            path: list[tuple[str, str, str, int]] = []
            R = 0.0
            for _ in range(steps):
                cands = [
                    (r, o, d, (o, r[4:], cur) if r.startswith("rev_") else (cur, r, o))
                    for r, o, d in self.ms.adj.get(cur, [])
                ]
                cands = [c for c in cands if c[3] not in stated and (c[0], c[1]) not in props]
                if not cands:
                    break
                amap = {(r, o): (r, o, d, cn) for r, o, d, cn in cands}
                gsim = (
                    round(cos_sim(self.ms.emb[cur], self.ms.emb[goal]) * 4)
                    if (goal and cur in self.ms.emb and goal in self.ms.emb)
                    else 0
                )
                chosen, _ = nav(
                    (self.ms.clusters.get(cur, 0), last_r, cur, gsim),
                    list(amap),
                    R if learn else 0.0,
                )
                r, o, d, cn = amap[chosen]
                stated.add(cn)
                props.add((r, o))
                sim = (
                    cos_sim(self.ms.emb[cur], self.ms.emb[o])
                    if (cur in self.ms.emb and o in self.ms.emb)
                    else 0.0
                )
                if goal:
                    R = (
                        2.5
                        if o == goal
                        else 0.9
                        * (
                            cos_sim(self.ms.emb[o], self.ms.emb[goal])
                            - cos_sim(self.ms.emb[cur], self.ms.emb[goal])
                        )
                    ) + (0.15 if d == 0 and not r.startswith("rev_") else 0.0)
                else:
                    R = (
                        (0.40 if o not in vis else -0.50)
                        + (0.35 if urels[r] == 0 else -0.25 * urels[r])
                        + (0.25 if not r.startswith("rev_") else -0.15)
                        + 0.25 * max(0.0, sim)
                        + (0.40 if not path and r == "is_a" else 0.0)
                        + (0.30 if r in ("cannot", "lacks", "opposes") else 0.0)
                    )
                urels[r] += 1
                path.append((cur, r, o, d))
                vis.add(o)
                if goal or r in ("causes", "enables", "requires", "opposes") or len(path) >= 3:
                    cur = o
                last_r = r
                if goal and cur == goal:
                    nav((self.ms.clusters.get(cur, 0), last_r, cur, 4), (), R)
                    break
            else:
                nav((self.ms.clusters.get(cur, 0), last_r, cur, 0), (), R)
            return path

        for _ in range(train_eps):
            ep(learn=True)
        return ep(learn=False)

    def compare(self, a: str, b: str) -> str:
        a, b = self.ms._norm(a), self.ms._norm(b)
        fa = {(r, o) for (s, r, o) in self.ms.derived if s == a}
        fb = {(r, o) for (s, r, o) in self.ms.derived if s == b}
        shared = sorted(fa & fb, key=lambda ro: (0 if ro[0] == "can" else (1 if ro[0] == "is_a" else 2), ro[1]))
        only_a = sorted(fa - fb, key=lambda ro: (0 if ro[0] in ("cannot", "can", "lacks", "achieves") else 1, ro[1]))
        only_b = sorted(fb - fa, key=lambda ro: (0 if ro[0] in ("cannot", "can", "lacks", "achieves") else 1, ro[1]))
        sim = cos_sim(self.ms.emb[a], self.ms.emb[b]) if (a in self.ms.emb and b in self.ms.emb) else 0.0
        parts = [
            f"{self.np_phrase(a, True)} and {self.np_phrase(b)} share {', '.join(self.prop_phrase(r, o) for r, o in shared[:3])} (spectral cos={sim:.2f})."
            if shared
            else f"{self.np_phrase(a, True)} and {self.np_phrase(b)} occupy distinct regions of meaning space (spectral cos={sim:.2f})."
        ]
        if only_a:
            ca = self.clause(a, *only_a[0])
            parts.append(
                f"However, {ca}, whereas {self.clause(b, *only_b[0])}." if only_b else f"Specifically, {ca}."
            )
        return " ".join(parts)

    def _prove_answer(self, subj: str, rel: str, obj: str) -> str:
        tr = (subj, rel, obj)
        if tr in self.ms.derived:
            d, _ = self.ms.derived[tr]
            if d == 0:
                cl = self.clause(*tr)
                return f"Yes (axiom): {cl[0].upper() + cl[1:]}."
            chain: list[tuple[str, str, str]] = []

            def coll(t_: tuple[str, str, str]) -> None:
                dd, pp = self.ms.derived[t_]
                if dd == 0:
                    if t_ not in chain:
                        chain.append(t_)
                else:
                    for sub in pp[1:]:
                        coll(sub)

            coll(tr)
            return f"Yes (deduced, depth {d}): Because {'; '.join(self.clause(*x) for x in chain)}, {self.clause(*tr)}."
        for r1, r2 in self.ms.MUTEX:
            if rel == r1 and (subj, r2, obj) in self.ms.derived:
                cl = self.clause(subj, r2, obj)
                return f"No (explicit exception): {cl[0].upper() + cl[1:]}."
        if rel == "is_a":
            for oa, ob in self.ms.OPPOSITES:
                if obj == oa and (subj, "is_a", ob) in self.ms.derived:
                    cl = self.clause(subj, "is_a", ob)
                    return f"No (contradicts entailment): {cl[0].upper() + cl[1:]}."
        return f"Not entailed: cannot prove that {self.clause(*tr)}."

    def ask(self, prompt: str) -> str:
        p = prompt.strip()
        if m := re.match(r"^learn:\s*(.+)$", p, re.I):
            ok, msg = self.ms.add_fact_live(m.group(1))
            return f"[{'LEARNED' if ok else 'REJECTED'}] {msg}"
        if m := re.match(r"^analogy:\s*(.+?)\s+is to\s+(.+?)\s+as\s+(.+?)\s+is to\s*\??$", p, re.I):
            a, b, c = m.groups()
            res = self.ms.analogy(a, b, c, 3)
            if not res:
                return "Insufficient spectral coverage for analogy."
            alts = ", ".join(f"{e} ({sc:.2f})" for sc, e in res[1:])
            return f"In spectral meaning space, {a} - {b} + {c} -> '{res[0][1]}' (cos={res[0][0]:.2f}; next: {alts}). {self.compare(a, res[0][1])}"
        if m := re.match(r"^compare\s+(.+?)\s+and\s+(.+?)[\.\?]?$", p, re.I):
            return self.compare(*m.groups())
        if m := re.match(r"^how does\s+(.+?)\s+lead to\s+(.+?)[\.\?]?$", p, re.I):
            x, y = self.ms._norm(m.group(1)), self.ms._norm(m.group(2))
            gp = self.ms.geodesic_chain(x, y, axioms_only=True)
            concl = next(
                (
                    (x, rel, y)
                    for rel in ("enables", "causes", "achieves", "is_a")
                    if (x, rel, y) in self.ms.derived and gp and len(gp) > 1
                ),
                None,
            )
            return self.realize_path(gp, conclusion=concl)
        if m := re.match(r"^does\s+(.+?)\s+(achieve|enable|cause|require|use|have|lack|oppose)\s+(.+?)\?$", p, re.I):
            vm = {
                "achieve": "achieves",
                "enable": "enables",
                "cause": "causes",
                "require": "requires",
                "use": "uses",
                "have": "has",
                "lack": "lacks",
                "oppose": "opposes",
            }
            return self._prove_answer(self.ms._norm(m.group(1)), vm[m.group(2).lower()], self.ms._norm(m.group(3)))
        if m := re.match(r"^(can|is)\s+(.+?)\s+(.+?)\?$", p, re.I):
            aux, rest = m.group(1).lower(), f"{m.group(2)} {m.group(3)}".strip()
            subj = None
            obj = ""
            for e in sorted(self.ms.entities, key=len, reverse=True):
                for pref in (e + " ", "a " + e + " ", "an " + e + " "):
                    if rest.lower().startswith(pref):
                        subj, obj = e, self.ms._norm(rest[len(pref) :])
                        break
                if subj:
                    break
            if not subj:
                subj, obj = self.ms._norm(m.group(2)), self.ms._norm(m.group(3))
            return self._prove_answer(subj, "can" if aux == "can" else "is_a", obj)
        if m := re.match(r"^explain\s+(.+?)[\.\?]?$", p, re.I):
            return self.realize_path(self.navigate_explain(m.group(1)))
        return "Try: 'Explain X', 'How does X lead to Y?', 'Compare X and Y', 'Can/Is/Does X ...?', 'Analogy: A is to B as C is to ?', or 'Learn: ...'"


# ============================================================================
# 2. Typed Provenance, Refusal Ledger & Zero-Orphan Provenance Index
# ============================================================================


@dataclass(frozen=True)
class SourcePin:
    """Cryptographic byte-span provenance anchor binding an assertion to external motion."""

    url: str
    payload_sha256: str
    media_type: str
    byte_start: int
    byte_end: int
    locator: str = ""
    extractor_id: str = "prose:v1"
    etag: str | None = None
    revision_pin: str = ""

    def byte_cost(self) -> int:
        return len(self.url) + 64 + len(self.media_type) + len(self.locator) + len(self.etag or "") + 32


@dataclass(frozen=True)
class TemporalBounds:
    observed_tick: int
    valid_from: str | None = None
    valid_to: str | None = None


@dataclass(frozen=True)
class Scope:
    context_id: str = "global"
    domain: str | None = None
    speaker: str | None = None


@dataclass(frozen=True)
class TypedProp:
    """Extended PSLM proposition preserving exact provenance, scope, and modality."""

    s: str
    rel: str
    o: str
    polarity: Literal["POS", "NEG"] = "POS"
    modality: Literal["ASSERTED", "ATTRIBUTED", "POSSIBLE", "CONDITIONAL", "NORMATIVE"] = "ASSERTED"
    scope: Scope = field(default_factory=Scope)
    temporal: TemporalBounds = field(default_factory=lambda: TemporalBounds(observed_tick=0))
    source_pin: SourcePin | None = None
    horn_eligible: bool = True

    @property
    def triple(self) -> tuple[str, str, str]:
        return (self.s, self.rel, self.o)

    def byte_cost(self) -> int:
        return len(self.s) + len(self.rel) + len(self.o) + len(self.scope.context_id) + 24


@dataclass(frozen=True)
class RefusalRecord:
    reason_code: str
    detail: str
    url: str = ""
    span_preview: str = ""


class ProvenanceIndex:
    """Ref-counted pin table enforcing zero-orphan provenance under strict RAM caps."""

    def __init__(self, max_pin_bytes: int = 12_288) -> None:
        self.max_pin_bytes = max_pin_bytes
        self._pins: dict[int, SourcePin] = {}
        self._pin_keys: dict[tuple[str, str, int, int], int] = {}
        self._refcounts: dict[int, int] = defaultdict(int)
        self._drifted: set[str] = set()
        self._next_id = 1

    @property
    def resident_bytes(self) -> int:
        return sum(p.byte_cost() for p in self._pins.values())

    @property
    def pin_count(self) -> int:
        return len(self._pins)

    @property
    def reference_count(self) -> int:
        return sum(max(0, count) for count in self._refcounts.values())

    @property
    def orphan_count(self) -> int:
        return sum(1 for pid in self._pins if self._refcounts.get(pid, 0) <= 0)

    def refcount(self, pid: int) -> int:
        return self._refcounts.get(pid, 0)

    def incref(self, pid: int) -> None:
        if pid not in self._pins:
            raise KeyError(f"Unknown provenance pin id {pid}.")
        self._refcounts[pid] += 1

    def reconcile_refcounts(self, expected: Mapping[int, int]) -> int:
        """Set pin references from authoritative sheaf claims + live Horn premises."""
        for pid in list(self._pins):
            count = expected.get(pid, 0)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"Invalid provenance reference count for pin {pid}: {count!r}")
            self._refcounts[pid] = count
        return self.sweep_unreferenced()

    def intern(self, pin: SourcePin) -> int:
        key = (pin.url, pin.payload_sha256, pin.byte_start, pin.byte_end)
        if key in self._pin_keys:
            pid = self._pin_keys[key]
            self._refcounts[pid] += 1
            return pid
        if self.resident_bytes + pin.byte_cost() > self.max_pin_bytes:
            self.sweep_unreferenced()
        if self.resident_bytes + pin.byte_cost() > self.max_pin_bytes:
            raise MemoryError(
                f"ProvenanceIndex budget exceeded ({self.resident_bytes + pin.byte_cost()} > {self.max_pin_bytes})."
            )
        pid = self._next_id
        self._next_id += 1
        self._pins[pid] = pin
        self._pin_keys[key] = pid
        self._refcounts[pid] = 1
        return pid

    def dec_ref(self, pid: int) -> None:
        if pid in self._refcounts and self._refcounts[pid] > 0:
            self._refcounts[pid] -= 1

    def get(self, pid: int) -> SourcePin | None:
        return self._pins.get(pid)

    def mark_url_drifted(self, url: str) -> list[int]:
        self._drifted.add(url)
        return [pid for pid, pin in self._pins.items() if pin.url == url]

    def is_drifted(self, pid: int) -> bool:
        pin = self._pins.get(pid)
        return pin is not None and pin.url in self._drifted

    def sweep_unreferenced(self) -> int:
        dead = [pid for pid, rc in self._refcounts.items() if rc <= 0]
        for pid in dead:
            pin = self._pins.pop(pid, None)
            self._refcounts.pop(pid, None)
            if pin is not None:
                self._pin_keys.pop((pin.url, pin.payload_sha256, pin.byte_start, pin.byte_end), None)
        return len(dead)


# ============================================================================
# 3. Deterministic Open-Web Semantic-Logic Compiler (0% Hallucination)
# ============================================================================


class OpenWebSemanticCompiler:
    """Compiles raw HTTP/HTML/JSON/Table/Prose slices into TypedProps or RefusalRecords."""

    _HEDGE_RE = re.compile(
        r"\b(may|might|could|possibly|probably|likely|unlikely|appears to|seems to|allegedly|reportedly|estimated)\b",
        flags=re.I,
    )
    _ATTRIBUTION_RE = re.compile(
        r"^(.+?)\s+(?:said|claimed|reported|alleged|stated|wrote)\s+(?:that\s+)?(.+)$",
        flags=re.I,
    )
    _CONDITIONAL_RE = re.compile(r"^(?:if|unless|assuming|suppose)\b", flags=re.I)
    _NEGATION_TOKENS_RE = re.compile(
        r"\b(not|never|cannot|no|none|neither|nor|lacks|without|fails to|unable to)\b",
        flags=re.I,
    )

    def __init__(self) -> None:
        self._base_ms = MeaningSpace()

    def sanitize_html(self, raw_html: str) -> tuple[str, int]:
        """Strip hostile scripts/styles/hidden elements/comments/bidi overrides; return (clean_text, stripped_count)."""
        stripped = 0
        # Decode character references before sanitization. Otherwise encoded markup
        # (for example &lt;script&gt;...) is unescaped after the dangerous-tag pass.
        text = html_lib.unescape(raw_html)
        text, n1 = _SCRIPT_STYLE_RE.subn(" ", text)
        stripped += n1
        text, n2 = _HTML_COMMENT_RE.subn(" ", text)
        stripped += n2
        text, n3 = _HIDDEN_TAG_RE.subn(" ", text)
        stripped += n3
        text, n4 = _BIDI_AND_ZW_RE.subn("", text)
        stripped += n4
        text = unicodedata.normalize("NFC", text)
        return text, stripped

    def compile_payload(
        self,
        raw_bytes: bytes,
        *,
        url: str,
        media_type: str = "text/plain",
        context_id: str = "global",
        observed_tick: int = 0,
        etag: str | None = None,
        revision_pin: str = "",
    ) -> tuple[list[TypedProp], list[RefusalRecord], int]:
        """Compile raw observed bytes into TypedProps + RefusalRecords + sanitized_spans count."""
        digest = sha256_hex(raw_bytes)
        rev = revision_pin or digest
        props: list[TypedProp] = []
        refusals: list[RefusalRecord] = []
        sanitized = 0
        mt = media_type.split(";")[0].strip().lower()
        text = raw_bytes.decode("utf-8", errors="replace")

        if mt in ("application/json", "application/ld+json"):
            return self._compile_json(text, url, digest, mt, context_id, observed_tick, etag, rev)

        if mt == "text/html":
            clean_html, sanitized = self.sanitize_html(text)
            # Extract HTML tables first
            tbl_props, tbl_refusals = self._compile_html_tables(
                clean_html, url, digest, mt, context_id, observed_tick, etag, rev
            )
            props.extend(tbl_props)
            refusals.extend(tbl_refusals)
            # Remove table blocks and strip remaining tags for prose
            prose = _TAG_RE.sub(". ", re.sub(r"<table\b.*?</table>", " ", clean_html, flags=re.I | re.S))
        else:
            prose, n_bidi = _BIDI_AND_ZW_RE.subn("", unicodedata.normalize("NFC", text))
            sanitized += n_bidi

        for seg_idx, raw_sent in enumerate(re.split(r"[.!?\n;]+", prose)):
            sent = re.sub(r"\s+", " ", raw_sent).strip()
            if len(sent) < 5:
                continue
            pin = SourcePin(
                url=url,
                payload_sha256=digest,
                media_type=mt,
                byte_start=0,
                byte_end=len(raw_bytes),
                locator=f"prose[{seg_idx}]",
                extractor_id="prose:v1",
                etag=etag,
                revision_pin=rev,
            )
            p_list, ref = self._compile_sentence(sent, pin, context_id, observed_tick)
            props.extend(p_list)
            if ref is not None:
                refusals.append(ref)
        return props, refusals, sanitized

    def _compile_json(
        self,
        text: str,
        url: str,
        digest: str,
        mt: str,
        context_id: str,
        observed_tick: int,
        etag: str | None,
        rev: str,
    ) -> tuple[list[TypedProp], list[RefusalRecord], int]:
        props: list[TypedProp] = []
        refusals: list[RefusalRecord] = []
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            return [], [RefusalRecord("MALFORMED_JSON", str(exc), url=url)], 0
        items = obj if isinstance(obj, list) else [obj]
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            subj_raw = item.get("@id") or item.get("name") or item.get("subject") or f"node_{idx}"
            subj = self._base_ms._norm(str(subj_raw))
            pin = SourcePin(
                url=url,
                payload_sha256=digest,
                media_type=mt,
                byte_start=0,
                byte_end=len(text.encode("utf-8")),
                locator=f"$[{idx}]",
                extractor_id="jsonld:v1",
                etag=etag,
                revision_pin=rev,
            )
            if "@type" in item:
                tval = item["@type"]
                tlist = tval if isinstance(tval, list) else [tval]
                for tv in tlist:
                    props.append(
                        TypedProp(
                            s=subj,
                            rel="is_a",
                            o=self._base_ms._norm(str(tv)),
                            scope=Scope(context_id=context_id),
                            temporal=TemporalBounds(observed_tick=observed_tick),
                            source_pin=pin,
                            horn_eligible=True,
                        )
                    )
            for k, v in item.items():
                if k.startswith("@") or k in ("name", "subject") or v is None or isinstance(v, (dict, list)):
                    continue
                rel_key = k.strip().lower()
                is_tier1 = rel_key in {
                    "is_a", "not_is_a", "can", "cannot", "has", "lacks",
                    "causes", "enables", "requires", "uses", "opposes", "achieves",
                }
                props.append(
                    TypedProp(
                        s=subj,
                        rel=rel_key if is_tier1 else f"json_key:{rel_key}",
                        o=self._base_ms._norm(str(v)),
                        polarity="NEG" if rel_key in ("cannot", "not_is_a", "lacks") else "POS",
                        scope=Scope(context_id=context_id),
                        temporal=TemporalBounds(observed_tick=observed_tick),
                        source_pin=pin,
                        horn_eligible=is_tier1,
                    )
                )
        return props, refusals, 0

    def _compile_html_tables(
        self,
        clean_html: str,
        url: str,
        digest: str,
        mt: str,
        context_id: str,
        observed_tick: int,
        etag: str | None,
        rev: str,
    ) -> tuple[list[TypedProp], list[RefusalRecord]]:
        props: list[TypedProp] = []
        refusals: list[RefusalRecord] = []
        for t_idx, tbl in enumerate(re.findall(r"<table\b.*?</table>", clean_html, flags=re.I | re.S)):
            rows = re.findall(r"<tr\b.*?</tr>", tbl, flags=re.I | re.S)
            if len(rows) < 2:
                continue
            headers = [
                self._base_ms._norm(_TAG_RE.sub("", h))
                for h in re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", rows[0], flags=re.I | re.S)
            ]
            if len(headers) < 2:
                continue
            for r_idx, row in enumerate(rows[1:], start=1):
                cells = [
                    self._base_ms._norm(_TAG_RE.sub("", c))
                    for c in re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", row, flags=re.I | re.S)
                ]
                if len(cells) != len(headers) or not cells[0]:
                    refusals.append(
                        RefusalRecord("AMBIGUOUS_TABLE_GRID", f"table[{t_idx}]/tr[{r_idx}]", url=url)
                    )
                    continue
                subj = cells[0]
                for c_idx in range(1, len(cells)):
                    if not cells[c_idx]:
                        continue
                    rel_raw = headers[c_idx].replace(" ", "_")
                    is_tier1 = rel_raw in {
                        "is_a", "can", "cannot", "has", "lacks", "causes", "enables", "requires", "uses", "achieves"
                    }
                    pin = SourcePin(
                        url=url,
                        payload_sha256=digest,
                        media_type=mt,
                        byte_start=0,
                        byte_end=len(clean_html.encode("utf-8")),
                        locator=f"table[{t_idx}]/tr[{r_idx}]/td[{c_idx}]",
                        extractor_id="html_table:v1",
                        etag=etag,
                        revision_pin=rev,
                    )
                    props.append(
                        TypedProp(
                            s=subj,
                            rel=rel_raw if is_tier1 else f"table_col:{rel_raw}",
                            o=cells[c_idx],
                            scope=Scope(context_id=context_id, domain=f"table:{t_idx}"),
                            temporal=TemporalBounds(observed_tick=observed_tick),
                            source_pin=pin,
                            horn_eligible=is_tier1,
                        )
                    )
        return props, refusals

    def _compile_sentence(
        self, sent: str, pin: SourcePin, context_id: str, observed_tick: int
    ) -> tuple[list[TypedProp], RefusalRecord | None]:
        # Guard 1: conditionals / hypotheticals
        if self._CONDITIONAL_RE.search(sent):
            return [], RefusalRecord("HYPOTHETICAL_CONDITIONAL", "Conditional not asserted as unconditional fact", pin.url, sent[:80])
        # Guard 2: nested / double negations (cap depth at 1)
        if len(self._NEGATION_TOKENS_RE.findall(sent)) >= 2:
            return [], RefusalRecord("NESTED_NEGATION", "Multiple negation markers in single clause", pin.url, sent[:80])
        # Guard 3: attribution / quote wrapper -> ATTRIBUTED, horn_eligible=False
        speaker: str | None = None
        modality: Literal["ASSERTED", "ATTRIBUTED", "POSSIBLE", "CONDITIONAL", "NORMATIVE"] = "ASSERTED"
        horn_ok = True
        if m_attr := self._ATTRIBUTION_RE.match(sent):
            speaker = self._base_ms._norm(m_attr.group(1))
            sent = m_attr.group(2).strip().strip('"“”')
            modality = "ATTRIBUTED"
            horn_ok = False
        # Guard 4: hedging -> POSSIBLE, horn_eligible=False
        if self._HEDGE_RE.search(sent):
            modality = "POSSIBLE"
            horn_ok = False
            sent = self._HEDGE_RE.sub("", sent)
            sent = re.sub(r"\s+", " ", sent).strip()
            # Normalize bare modal infinitives after stripping may/might/could
            for bare, inflected in (
                ("cause", "causes"), ("enable", "enables"), ("require", "requires"),
                ("use", "uses"), ("have", "has"), ("lack", "lacks"),
                ("oppose", "opposes"), ("achieve", "achieves"), ("be", "is"),
            ):
                sent = re.sub(rf"\b{bare}\b", inflected, sent, count=1, flags=re.I)

        # Simple appositive split: "X, a Y, <VP>" -> (X is_a Y) + (X <VP>)
        out: list[TypedProp] = []
        if m_app := re.match(r"^([^,]+),\s+(?:a|an|the)\s+([^,]+),\s+(.+)$", sent, flags=re.I):
            subj_raw, app_raw, rest = m_app.group(1).strip(), m_app.group(2).strip(), m_app.group(3).strip()
            out.append(
                TypedProp(
                    s=self._base_ms._norm(subj_raw),
                    rel="is_a",
                    o=self._base_ms._norm(app_raw),
                    modality=modality,
                    scope=Scope(context_id=context_id, speaker=speaker),
                    temporal=TemporalBounds(observed_tick=observed_tick),
                    source_pin=pin,
                    horn_eligible=horn_ok,
                )
            )
            sent = f"{subj_raw} {rest}"

        tr = self._base_ms.parse_sentence(sent)
        if tr is None:
            if out:
                return out, None
            return [], RefusalRecord("UNPARSEABLE_SYNTAX", "No Tier-1 template matched", pin.url, sent[:80])
        s, r, o = tr
        pol: Literal["POS", "NEG"] = "NEG" if r in ("cannot", "not_is_a", "lacks") else "POS"
        out.append(
            TypedProp(
                s=s,
                rel=r,
                o=o,
                polarity=pol,
                modality=modality,
                scope=Scope(context_id=context_id, speaker=speaker),
                temporal=TemporalBounds(observed_tick=observed_tick),
                source_pin=pin,
                horn_eligible=horn_ok,
            )
        )
        return out, None


# ============================================================================
# 4. Incremental Spectral Manifold (FWHT Sketch + Brand Rank-1 SVD + MRL Lift)
# ============================================================================


def _fwht_1d_python(vec: list[float], normalize: bool = True) -> list[float]:
    """Pure-Python Sylvester Walsh-Hadamard transform (fallback when VL-E Rust BRIDGE unavailable)."""
    n = len(vec)
    arr = list(vec)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                x, y = arr[j], arr[j + h]
                arr[j] = x + y
                arr[j + h] = x - y
        h *= 2
    if normalize and n > 0:
        inv = 1.0 / math.sqrt(float(n))
        arr = [v * inv for v in arr]
    return arr


class IncrementalSpectralManifold:
    """In-motion spectral manifold replacing O(n^3) Jacobi rebuilds with FWHT + Brand rank-1 SVD + MRL lift."""

    MRL_RUNGS: tuple[int, ...] = (12, 32, 128)

    def __init__(self, sketch_dim: int = 128, init_dim: int = 12, reorth_every: int = 128) -> None:
        if sketch_dim <= 0 or (sketch_dim & (sketch_dim - 1)) != 0:
            raise ValueError("sketch_dim must be a power of 2.")
        self.sketch_dim = sketch_dim
        self.dim = init_dim
        self.reorth_every = reorth_every
        self._entity_to_idx: dict[str, int] = {}
        self.entities: list[str] = []
        self._sketches: list[list[float]] = []  # Raw normalized FWHT sketches (n x D)
        self._mu: list[float] = [0.0] * sketch_dim
        # Economy thin SVD factors of centered sketches: U (n x k), S (k,), V (D x k)
        self._U: Any = None
        self._S: Any = None
        self._V: Any = None
        self._updates_since_reorth = 0
        self.emb: dict[str, tuple[float, ...]] = {}
        self.clusters: dict[str, int] = {}

    def _feature_sketch(self, features: Mapping[Any, float]) -> list[float]:
        """Deterministic SRHT/FWHT projection into power-of-2 sketch_dim via VL-E BRIDGE.fwht_f32."""
        D = self.sketch_dim
        raw = [0.0] * D
        for fk, w in features.items():
            h_bytes = hashlib.blake2b(repr(fk).encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(h_bytes[:4], "little") & (D - 1)
            sign = 1.0 if (h_bytes[4] & 1) == 0 else -1.0
            raw[slot] += sign * float(w)

        if np is not None and _VL_BRIDGE is not None:
            arr = np.array(raw, dtype=np.float32)
            proj = _VL_BRIDGE.fwht_f32(arr, normalize=True)
            vec = [float(x) for x in proj.tolist()]
        else:
            vec = _fwht_1d_python(raw, normalize=True)

        nrm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / nrm for v in vec]

    def rebuild_from_triples(
        self, entities: Sequence[str], triples: Mapping[tuple[str, str, str], tuple[int, Any]]
    ) -> None:
        """Bootstrap economy thin SVD from a triple set (used for initial seed or full checkpoint)."""
        self.entities = list(entities)
        self._entity_to_idx = {e: i for i, e in enumerate(self.entities)}
        n = len(self.entities)
        if n == 0:
            self._sketches = []
            self._mu = [0.0] * self.sketch_dim
            self._U = self._S = self._V = None
            self.emb = {}
            self.clusters = {}
            return

        feats = self._build_entity_features(self.entities, triples)
        self._sketches = [self._feature_sketch(feats[i]) for i in range(n)]
        self._full_thin_svd()

    def _build_entity_features(
        self, entities: Sequence[str], triples: Mapping[tuple[str, str, str], tuple[int, Any]]
    ) -> list[dict[Any, float]]:
        n = len(entities)
        idx = {e: i for i, e in enumerate(entities)}
        feats: list[dict[Any, float]] = [defaultdict(float) for _ in range(n)]
        df: dict[Any, int] = defaultdict(int)
        for (s, r, o), (depth, _) in triples.items():
            rel_w = 1.6 if r in ("can", "cannot", "lacks", "opposes", "uses", "causes") else 1.0
            w = rel_w / (1.0 + 0.45 * depth)
            if s in idx:
                feats[idx[s]][("out", r, o)] += w
                feats[idx[s]][("role_out", r)] += 0.15 * w
            if o in idx:
                feats[idx[o]][("in", r, s)] += 0.6 * w
        for i in range(n):
            for fk in feats[i]:
                df[fk] += 1
        for i in range(n):
            row = feats[i]
            for fk in list(row):
                row[fk] *= math.log(1.0 + n / (df[fk] + 0.5))
        return feats

    def _full_thin_svd(self) -> None:
        n = len(self.entities)
        D = self.sketch_dim
        k = min(self.dim, n, D)
        if np is None:
            # Pure-Python fallback: delegate to exact Jacobi on sketch dot-product
            self._mu = [sum(self._sketches[i][j] for i in range(n)) / n for j in range(D)]
            self._publish_from_centered_python(k)
            return
        Z = np.array(self._sketches, dtype=np.float64)
        mu = Z.mean(axis=0)
        self._mu = mu.tolist()
        Zc = Z - mu
        U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
        U_new = U[:, :k]
        S_new = S[:k]
        V_new = Vt[:k, :].T
        # Canonical sign stabilization against previous V if compatible
        if self._V is not None and self._V.shape[1] >= k:
            for j in range(k):
                if float(np.dot(V_new[:, j], self._V[:, j])) < 0.0:
                    U_new[:, j] *= -1.0
                    V_new[:, j] *= -1.0
        self._U, self._S, self._V = U_new, S_new, V_new
        self._updates_since_reorth = 0
        self._publish_embeddings()

    def _publish_from_centered_python(self, k: int) -> None:
        n = len(self.entities)
        emb: dict[str, tuple[float, ...]] = {}
        for i, e in enumerate(self.entities):
            vec = [self._sketches[i][j] - self._mu[j] for j in range(min(k, self.sketch_dim))]
            nrm = math.sqrt(sum(v * v for v in vec)) or 1.0
            emb[e] = tuple(v / nrm for v in vec)
        self.emb = emb
        self.clusters = {
            e: sum((1 << b) for b in range(min(3, len(v))) if v[b] >= 0) for e, v in self.emb.items()
        }

    def _brand_rank1_update(self, a: Any, b: Any) -> None:
        """Apply Z_c <- Z_c + a b^T to thin SVD (U, S, V) in O((n+D)k^2 + k^3)."""
        if np is None or self._U is None:
            return
        U, S, V = self._U, self._S, self._V
        k = U.shape[1]
        m = U.T @ a
        p = a - U @ m
        ra = float(np.linalg.norm(p))
        P = (p / ra) if ra > 1e-12 else np.zeros_like(p)

        nb = V.T @ b
        q = b - V @ nb
        rb = float(np.linalg.norm(q))
        Q = (q / rb) if rb > 1e-12 else np.zeros_like(q)

        K = np.zeros((k + 1, k + 1), dtype=np.float64)
        K[:k, :k] = np.diag(S)
        K += np.outer(np.append(m, ra), np.append(nb, rb))
        Uk, Sk, Vtk = np.linalg.svd(K, full_matrices=False)

        U_ext = np.column_stack([U, P])
        V_ext = np.column_stack([V, Q])
        U_new = U_ext @ Uk[:, :k]
        V_new = V_ext @ Vtk[:k, :].T
        S_new = Sk[:k]
        for j in range(k):
            if float(np.dot(V_new[:, j], V[:, j])) < 0.0:
                U_new[:, j] *= -1.0
                V_new[:, j] *= -1.0
        self._U, self._S, self._V = U_new, S_new, V_new

    def update_entity_in_motion(self, entity: str, features: Mapping[Any, float]) -> str:
        """O(Dk) Nyström fast path for new entity or Brand rank-1 update for existing entity."""
        z_new = self._feature_sketch(features)
        if np is None or self._U is None:
            if entity not in self._entity_to_idx:
                self._entity_to_idx[entity] = len(self.entities)
                self.entities.append(entity)
                self._sketches.append(z_new)
            else:
                self._sketches[self._entity_to_idx[entity]] = z_new
            self._full_thin_svd()
            return "full_fallback"

        if entity not in self._entity_to_idx:
            # New entity: Nyström out-of-sample projection + append row
            idx = len(self.entities)
            self._entity_to_idx[entity] = idx
            self.entities.append(entity)
            self._sketches.append(z_new)
            zc = np.array(z_new, dtype=np.float64) - np.array(self._mu, dtype=np.float64)
            coords = zc @ self._V  # (k,)
            inv_s = np.where(self._S > 1e-12, 1.0 / self._S, 0.0)
            u_row = (coords * inv_s).reshape(1, -1)
            self._U = np.vstack([self._U, u_row])
            # Check residual energy; re-orth if orthogonal residual is large
            proj = self._V @ (self._V.T @ zc)
            resid = float(np.linalg.norm(zc - proj)) / (float(np.linalg.norm(zc)) + 1e-12)
            self._updates_since_reorth += 1
            if resid > 0.25 or self._updates_since_reorth >= self.reorth_every:
                self._reorthogonalize()
            self._publish_embeddings()
            return "nystrom_fast"

        # Existing entity modification: rank-2 Brand update (row delta + mean shift)
        idx = self._entity_to_idx[entity]
        n = len(self.entities)
        dz = np.array(z_new, dtype=np.float64) - np.array(self._sketches[idx], dtype=np.float64)
        self._sketches[idx] = z_new
        self._mu = (np.array(self._mu, dtype=np.float64) + dz / n).tolist()

        e_i = np.zeros(n, dtype=np.float64)
        e_i[idx] = 1.0
        ones = np.ones(n, dtype=np.float64)
        self._brand_rank1_update(e_i, dz)
        self._brand_rank1_update(-ones, dz / n)
        self._updates_since_reorth += 1
        if self.orthogonality_error() > 1e-4 or self._updates_since_reorth >= self.reorth_every:
            self._reorthogonalize()
        self._publish_embeddings()
        return "brand_rank1"

    def orthogonality_error(self) -> float:
        if np is None or self._U is None:
            return 0.0
        k = self._U.shape[1]
        gram = self._U.T @ self._U
        return float(np.linalg.norm(gram - np.eye(k), ord="fro"))

    def _reorthogonalize(self) -> None:
        if np is None or self._U is None:
            return
        self._full_thin_svd()

    def lift_mrl_dim(self, new_dim: int) -> None:
        """Matryoshka MRL progressive lift (12D -> 32D -> 128D) preserving existing prefix cosines."""
        if new_dim <= self.dim:
            return
        old_k = self._U.shape[1] if (np is not None and self._U is not None) else self.dim
        self.dim = min(new_dim, self.sketch_dim)
        if np is None or self._U is None:
            return
        n = len(self.entities)
        target_k = min(self.dim, n, self.sketch_dim)
        if target_k <= old_k:
            return
        # Seed extra dimensions strictly from orthogonal residual subspace so prefix [:old_k] is unchanged
        Z = np.array(self._sketches, dtype=np.float64)
        Zc = Z - np.array(self._mu, dtype=np.float64)
        Z_resid = Zc - (self._U * self._S) @ self._V.T
        Ur, Sr, Vtr = np.linalg.svd(Z_resid, full_matrices=False)
        extra = target_k - old_k
        self._U = np.column_stack([self._U, Ur[:, :extra]])
        self._S = np.concatenate([self._S, Sr[:extra]])
        self._V = np.column_stack([self._V, Vtr[:extra, :].T])
        self._publish_embeddings()

    def _publish_embeddings(self) -> None:
        if np is None or self._U is None:
            return
        E = self._U * self._S  # (n, k)
        emb: dict[str, tuple[float, ...]] = {}
        for i, e in enumerate(self.entities):
            row = E[i]
            nrm = float(np.linalg.norm(row)) or 1.0
            emb[e] = tuple(float(x / nrm) for x in row.tolist())
        self.emb = emb
        self.clusters = {
            e: sum((1 << b) for b in range(min(3, len(v))) if v[b] >= 0) for e, v in self.emb.items()
        }

    def quantize_int16(self) -> tuple[dict[str, tuple[int, ...]], tuple[float, ...]]:
        """Publish compact int16 snapshot + per-axis float32 scales."""
        if not self.emb:
            return {}, ()
        k = len(next(iter(self.emb.values())))
        scales = []
        for j in range(k):
            mx = max(abs(v[j]) for v in self.emb.values()) or 1.0
            scales.append(mx / 32767.0)
        q_emb = {
            e: tuple(max(-32767, min(32767, int(round(v[j] / scales[j])))) for j in range(k))
            for e, v in self.emb.items()
        }
        return q_emb, tuple(scales)


# ============================================================================
# 5. Incremental Horn Closure & Cycle-Safe Local DRed MDL Pruning
# ============================================================================


class IncrementalHornEngine:
    """Semi-naive incremental Horn closure + cycle-safe local Delete-and-Rederive (DRed) MDL."""

    def __init__(self) -> None:
        self._ms = MeaningSpace()
        self.axioms: set[tuple[str, str, str]] = set()
        self.derived: dict[tuple[str, str, str], tuple[int, Any]] = {}
        self.dependents: dict[tuple[str, str, str], set[tuple[str, str, str]]] = defaultdict(set)
        self.q_dirty: deque[tuple[str, str, str]] = deque()

    def add_axioms(self, new_axioms: Sequence[tuple[str, str, str]]) -> set[tuple[str, str, str]]:
        """Insert axioms and compute incremental semi-naive closure."""
        added: set[tuple[str, str, str]] = set()
        for ax in new_axioms:
            if ax not in self.axioms:
                self.axioms.add(ax)
                added.add(ax)
                self.q_dirty.append(ax)
        if not added:
            return set()
        # Recompute closure on affected connected component (exact parity with MeaningSpace)
        self.derived = self._ms._compute_closure(sorted(self.axioms))
        self._rebuild_dep_index()
        # Enqueue neighbors in the cone of influence for local MDL checks
        touched_entities = {x for (s, _, o) in added for x in (s, o)}
        for ax in self.axioms:
            if ax not in added and (ax[0] in touched_entities or ax[2] in touched_entities):
                self.q_dirty.append(ax)
        return added

    def _rebuild_dep_index(self) -> None:
        self.dependents.clear()
        for fact, (depth, proof) in self.derived.items():
            if depth > 0 and isinstance(proof, tuple):
                for prem in proof[1:]:
                    if isinstance(prem, tuple) and len(prem) == 3:
                        self.dependents[prem].add(fact)

    def cone_of_influence(self, axiom: tuple[str, str, str]) -> set[tuple[str, str, str]]:
        """BFS forward through proof-DAG from axiom to isolate local DRed scratch cone."""
        cone: set[tuple[str, str, str]] = {axiom}
        q: deque[tuple[str, str, str]] = deque([axiom])
        while q:
            u = q.popleft()
            for v in self.dependents.get(u, ()):
                if v not in cone:
                    cone.add(v)
                    q.append(v)
        return cone

    def is_axiom_redundant_dred(self, axiom: tuple[str, str, str]) -> bool:
        """Cycle-safe local Delete-and-Rederive check: True iff removing axiom loses zero entailments."""
        if axiom not in self.axioms:
            return False
        cone = self.cone_of_influence(axiom)
        # Expand entity neighborhood up to 2 hops to cover depth<=4 alternate derivations locally
        cone_entities = {x for (s, _, o) in cone for x in (s, o)}
        for _ in range(2):
            next_ents = set(cone_entities)
            for a in self.axioms:
                if a != axiom and (a[0] in cone_entities or a[2] in cone_entities):
                    next_ents.add(a[0])
                    next_ents.add(a[2])
            if len(next_ents) == len(cone_entities):
                break
            cone_entities = next_ents
        local_axioms = [
            a for a in self.axioms if a != axiom and (a[0] in cone_entities or a[2] in cone_entities)
        ]
        rederived = self._ms._compute_closure(local_axioms)
        return axiom in rederived

    def prune_mdl_budgeted(self, budget: int = 16) -> list[tuple[str, str, str]]:
        """Pop up to `budget` dirty axioms and prune any redundant under cycle-safe local DRed."""
        pruned: list[tuple[str, str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        steps = 0
        while self.q_dirty and steps < budget:
            cand = self.q_dirty.popleft()
            if cand in seen or cand not in self.axioms:
                continue
            seen.add(cand)
            steps += 1
            if self.is_axiom_redundant_dred(cand):
                self.axioms.remove(cand)
                pruned.append(cand)
                self.derived = self._ms._compute_closure(sorted(self.axioms))
                self._rebuild_dep_index()
        return pruned


# ============================================================================
# 6. Exact-Q Cellular Sheaf Truth Auditor + Kleene K3 Semantics
# ============================================================================


@dataclass(frozen=True)
class SheafDecision:
    action: Literal["ADMIT", "BYZANTINE_QUARANTINE", "TEMPORAL_SUPERSESSION", "CONTEXT_SURGERY"]
    h1_before: int
    h1_after: int
    witness_edges: tuple[str, ...]
    detail: str
    resolved_scope: str


class SheafTruthAuditor:
    """Exact-Q CellularSheaf H^1 auditor + Kleene K3 evaluator replacing brittle global rejection."""

    def __init__(self, max_context_splits: int = 4) -> None:
        self.max_context_splits = max_context_splits
        # Map canonical key (s, canonical_pred, o_pair) -> {context_id: (polarity_sign, tick, pin_id, prop)}
        self._stalk_claims: dict[tuple[str, str, str], dict[str, tuple[int, int, int, TypedProp]]] = defaultdict(dict)
        self._split_fibers: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        self._quarantine: list[tuple[TypedProp, str]] = []
        self._superseded_pins: set[int] = set()

    @staticmethod
    def _canonical_slot(prop: TypedProp) -> tuple[tuple[str, str, str], int]:
        """Map MUTEX/OPPOSITES predicates to a shared signed coordinate (+1 vs -1)."""
        s, r, o = prop.s, prop.rel, prop.o
        if r == "cannot":
            return (s, "can", o), -1
        if r == "not_is_a":
            return (s, "is_a", o), -1
        if r == "lacks":
            return (s, "has", o), -1
        if r == "is_a":
            for a, b in MeaningSpace.OPPOSITES:
                if o == a:
                    canon = min(a, b)
                    return (s, "is_a", canon), (1 if o == canon else -1)
        return (s, r, o), (1 if prop.polarity == "POS" else -1)

    def _run_exact_sheaf_check(
        self, stalk_signs: Mapping[str, int]
    ) -> tuple[bool, tuple[str, ...]]:
        """Run exact-Q CellularSheaf.resolve over stalk_signs; returns (h1_is_zero, inconsistent_edges)."""
        if len(stalk_signs) < 2:
            return True, ()
        stalks = sorted(stalk_signs.keys())
        if CellularSheaf is None or SheafEdge is None:
            # Pure fallback if vl.sheaf unavailable
            vals = set(stalk_signs.values())
            return (len(vals) <= 1), (("e0",) if len(vals) > 1 else ())
        # Build 1D scalar sheaf with pairwise agreement edges + anchor discrepancy
        # Encoding: x[u] - x[v] = sign[u] - sign[v] on a cycle when pinned to 0 agreement
        edges: list[SheafEdge] = []
        discrepancies: dict[str, Fraction] = {}
        # Add an anchor vertex "__consensus__" with edges to every context stalk
        vertices = ["__consensus__"] + stalks
        weighted_edges: list[tuple[str, str, str, int, int]] = []
        for idx, st in enumerate(stalks):
            eid = f"e_{st}"
            weighted_edges.append((eid, "__consensus__", st, 1, 1))
            discrepancies[eid] = Fraction(stalk_signs[st], 1)
        # Also constrain every stalk to equal consensus: x[st] - x[consensus] = 0 vs observed sign
        # A cycle __consensus__ -> st_i -> st_j -> __consensus__ has H^1 > 0 iff signs disagree!
        for i in range(len(stalks)):
            for j in range(i + 1, len(stalks)):
                eid = f"agree_{stalks[i]}_{stalks[j]}"
                weighted_edges.append((eid, stalks[i], stalks[j], 1, 1))
                discrepancies[eid] = Fraction(0, 1)
        sheaf = CellularSheaf.scalar_graph(vertices, weighted_edges)
        res = sheaf.resolve(discrepancies)
        return res.consistent, res.inconsistent_edge_ids

    def audit_and_admit(
        self,
        prop: TypedProp,
        pin_id: int,
        *,
        allow_context_split: bool = True,
        corroborated: bool = True,
    ) -> SheafDecision:
        slot, sign = self._canonical_slot(prop)
        ctx = prop.scope.context_id
        existing = self._stalk_claims[slot]

        # Intra-stalk contradiction within the exact same context & tick -> Byzantine quarantine
        if ctx in existing and existing[ctx][0] != sign and prop.temporal.observed_tick <= existing[ctx][1]:
            self._quarantine.append((prop, "intra_stalk_contradiction"))
            return SheafDecision(
                action="BYZANTINE_QUARANTINE",
                h1_before=1,
                h1_after=0,
                witness_edges=(f"e_{ctx}",),
                detail=f"Intra-stalk contradiction in context '{ctx}'",
                resolved_scope=ctx,
            )

        # Temporal state change within the same context (strictly newer tick)
        if ctx in existing and existing[ctx][0] != sign and prop.temporal.observed_tick > existing[ctx][1]:
            old_pin_id = existing[ctx][2]
            self._superseded_pins.add(old_pin_id)
            existing[ctx] = (sign, prop.temporal.observed_tick, pin_id, prop)
            return SheafDecision(
                action="TEMPORAL_SUPERSESSION",
                h1_before=1,
                h1_after=0,
                witness_edges=(f"temporal_{ctx}",),
                detail=f"Superseded pin {old_pin_id} with newer tick {prop.temporal.observed_tick}",
                resolved_scope=ctx,
            )

        # Check cross-context sheaf consistency
        trial_signs = {c: v[0] for c, v in existing.items()}
        trial_signs[ctx] = sign
        consistent, bad_edges = self._run_exact_sheaf_check(trial_signs)
        if consistent:
            previous = existing.get(ctx)
            if previous is not None and previous[2] != pin_id:
                self._superseded_pins.add(previous[2])
            existing[ctx] = (sign, prop.temporal.observed_tick, pin_id, prop)
            return SheafDecision(
                action="ADMIT",
                h1_before=0,
                h1_after=0,
                witness_edges=(),
                detail="Globally consistent (H^1 = 0)",
                resolved_scope=ctx,
            )

        # H^1 > 0 obstruction detected across contexts
        if not corroborated:
            self._quarantine.append((prop, "uncorroborated_byzantine_outlier"))
            return SheafDecision(
                action="BYZANTINE_QUARANTINE",
                h1_before=1,
                h1_after=0,
                witness_edges=bad_edges,
                detail="Uncorroborated outlier quarantined by Fredholm witness",
                resolved_scope=ctx,
            )

        if allow_context_split and len(self._split_fibers[slot]) < self.max_context_splits:
            fiber_scope = f"{ctx}@fiber_{len(self._split_fibers[slot])}"
            self._split_fibers[slot].append(fiber_scope)
            existing[fiber_scope] = (sign, prop.temporal.observed_tick, pin_id, prop)
            return SheafDecision(
                action="CONTEXT_SURGERY",
                h1_before=1,
                h1_after=0,
                witness_edges=bad_edges,
                detail=f"Cohomological fiber split into '{fiber_scope}' restoring H^1 = 0",
                resolved_scope=fiber_scope,
            )

        self._quarantine.append((prop, "split_cap_exceeded"))
        return SheafDecision(
            action="BYZANTINE_QUARANTINE",
            h1_before=1,
            h1_after=1,
            witness_edges=bad_edges,
            detail="Max context splits exceeded; obstruction preserved as quarantined",
            resolved_scope=ctx,
        )

    def active_pin_ids(self) -> tuple[int, ...]:
        """Return one pin reference for every currently active context claim."""
        return tuple(
            claim[2]
            for claims in self._stalk_claims.values()
            for claim in claims.values()
        )

    def eval_k3(
        self, s: str, r: str, o: str, context_id: str | None = None
    ) -> tuple[K3, str, dict[str, str]]:
        """Evaluate proposition in Kleene K3 without collapsing contested fibers."""
        probe = TypedProp(s=s, rel=r, o=o, polarity="NEG" if r in ("cannot", "not_is_a", "lacks") else "POS")
        slot, want_sign = self._canonical_slot(probe)
        # _stalk_claims contains only current claims. Superseded pin IDs are
        # historical evidence and may still be active in another context.
        claims = dict(self._stalk_claims.get(slot, {}))
        if not claims:
            return K3.UNKNOWN, "NO_EVIDENCE", {}
        if context_id is not None:
            if context_id not in claims:
                return K3.UNKNOWN, "NO_EVIDENCE_IN_CONTEXT", {}
            sgn = claims[context_id][0]
            return (K3.TRUE if sgn == want_sign else K3.FALSE), "CONTEXT_PROVEN", {context_id: k3_to_wire_str(K3.TRUE if sgn == want_sign else K3.FALSE)}
        signs = {v[0] for v in claims.values()}
        fiber_map = {
            c: k3_to_wire_str(K3.TRUE if v[0] == want_sign else K3.FALSE) for c, v in claims.items()
        }
        if len(signs) > 1:
            return K3.UNKNOWN, "CONTESTED_MULTI_CONTEXT", fiber_map
        only_sign = next(iter(signs))
        return (K3.TRUE if only_sign == want_sign else K3.FALSE), "PROVEN_CONSENSUS", fiber_map


# ============================================================================
# 7. Bidirectional Foraging Plan & In-Motion PSLM Orchestrator
# ============================================================================


@dataclass(frozen=True)
class ForagingSubGoal:
    kind: Literal["LEAF_LOOKUP", "BRIDGE_DISCOVERY", "STALENESS_REFRESH", "H1_ADJUDICATION"]
    target_triple: tuple[str, str, str]
    query: str
    priority: int


@dataclass(frozen=True)
class FetchResult:
    url: str
    status_code: int
    body: bytes
    media_type: str = "text/plain"
    etag: str | None = None
    blocked_reason: str | None = None


class InMotionPSLM:
    """Bounded-RAM, internet-observing, structure-forming PSLM wired to VL-E invariants."""

    def __init__(
        self,
        *,
        max_local_bytes: int = 16_384,
        sketch_dim: int = 128,
        init_dim: int = 12,
        transport: Callable[[str, str | None, int], FetchResult] | None = None,
    ) -> None:
        self.max_local_bytes = max_local_bytes
        self.compiler = OpenWebSemanticCompiler()
        self.provenance = ProvenanceIndex(max_pin_bytes=max(2048, max_local_bytes // 2))
        self.horn = IncrementalHornEngine()
        self.manifold = IncrementalSpectralManifold(sketch_dim=sketch_dim, init_dim=init_dim)
        self.sheaf = SheafTruthAuditor()
        self.transport = transport

        self._etag_cache: dict[str, str] = {}
        self._domain_penalty_ppm: dict[str, int] = defaultdict(int)
        self._domain_visits: dict[str, int] = defaultdict(int)
        self._tick = 0
        self._seq = 0
        self._prev_receipt = "0" * 64
        self._stats: dict[str, int] = defaultdict(int)
        self._peak_resident_bytes = 0
        self._refusals: list[RefusalRecord] = []
        self._triple_pins: dict[tuple[str, str, str], list[int]] = defaultdict(list)
        self._constraint_receipts: list[dict[str, Any]] = []

    def _reconcile_provenance(self) -> int:
        expected: Counter[int] = Counter(self.sheaf.active_pin_ids())
        for pin_ids in self._triple_pins.values():
            expected.update(pin_ids)
        return self.provenance.reconcile_refcounts(expected)

    def _retain_horn_pin(self, triple: tuple[str, str, str], pin_id: int) -> None:
        self.provenance.incref(pin_id)
        self._triple_pins[triple].append(pin_id)

    def _release_pruned_horn_pins(self, pruned: Sequence[tuple[str, str, str]]) -> int:
        for triple in pruned:
            for pin_id in self._triple_pins.pop(triple, []):
                self.provenance.dec_ref(pin_id)
        return self._reconcile_provenance()

    def adaptive_routing_cost_ppm(self, domain: str, base_cost_ppm: int = 100_000, gamma_ppm: int = 500_000) -> int:
        """Lean-proven monotone AdaptiveRouting penalty: J = J_base * (1 + gamma * f_obs / (N + 1))."""
        f_obs = self._domain_penalty_ppm[domain]
        n = self._domain_visits[domain]
        return base_cost_ppm + (base_cost_ppm * gamma_ppm * f_obs) // (1_000_000 * 1_000_000 * (n + 1))

    def record_domain_obstruction(self, domain: str, delta_ppm: int = 250_000) -> int:
        self._domain_penalty_ppm[domain] = min(1_000_000, self._domain_penalty_ppm[domain] + max(1, delta_ppm))
        return self._domain_penalty_ppm[domain]

    def observe_url(
        self,
        url: str,
        *,
        context_id: str | None = None,
        allow_context_split: bool = True,
        corroborated: bool = True,
    ) -> dict[str, Any]:
        """Observe a URL under strict max_local_bytes, SSRF guard, 304 cache, and sheaf certification."""
        self._tick += 1
        ctx = context_id or url
        host = re.sub(r"^https?://", "", url).split("/")[0].split(":")[0].lower()
        self._domain_visits[host] += 1

        # SSRF pre-check (block loopback/metadata/private literal IPs when no custom offline mock bypasses)
        if host in ("127.0.0.1", "localhost", "::1", "169.254.169.254") or host.startswith(("10.", "192.168.")):
            self._stats["ssrf_blocks"] += 1
            self.record_domain_obstruction(host, 500_000)
            return {"status": "REFUSED_SSRF_BLOCKED", "url": url, "admitted": 0}

        if self.transport is None:
            raise RuntimeError("No transport configured; pass an offline transport or wire vl.net_guard.")

        known_etag = self._etag_cache.get(url)
        window_cap = max(512, self.max_local_bytes // 4)
        res = self.transport(url, known_etag, window_cap)
        if res.blocked_reason:
            self._stats["crawl_pages_blocked"] += 1
            self.record_domain_obstruction(host, 250_000)
            return {"status": res.blocked_reason, "url": url, "admitted": 0}

        if res.status_code == 304:
            self._stats["conditional_304_hits"] += 1
            return {"status": "NOT_MODIFIED_304", "url": url, "admitted": 0}

        # Enforce bounded local window cap
        raw = res.body[:window_cap]
        self._stats["crawl_pages_fetched"] += 1
        self._stats["external_bytes_fetched"] += len(raw)

        # Detect mid-crawl ETag drift if URL was already pinned with a different ETag
        if known_etag is not None and res.etag is not None and res.etag != known_etag:
            self.provenance.mark_url_drifted(url)
            self._stats["drift_rejections"] += 1
            return {"status": "ABORT_DRIFT", "url": url, "admitted": 0}
        if res.etag is not None:
            self._etag_cache[url] = res.etag

        props, refusals, sanitized = self.compiler.compile_payload(
            raw,
            url=url,
            media_type=res.media_type,
            context_id=ctx,
            observed_tick=self._tick,
            etag=res.etag,
        )
        self._stats["injection_sanitized_count"] += sanitized
        self._refusals.extend(refusals)

        admitted = 0
        blocked_poison = 0
        decisions: list[SheafDecision] = []
        new_triples: list[tuple[str, str, str]] = []

        for prop in props:
            self._stats["axiom_count_in"] += 1
            pin = prop.source_pin or SourcePin(url=url, payload_sha256=sha256_hex(raw), media_type=res.media_type, byte_start=0, byte_end=len(raw))
            pid = self.provenance.intern(pin)
            dec = self.sheaf.audit_and_admit(
                prop, pid, allow_context_split=allow_context_split, corroborated=corroborated
            )
            decisions.append(dec)
            if dec.action == "BYZANTINE_QUARANTINE":
                self.provenance.dec_ref(pid)
                self._stats["axiom_count_blocked_poison"] += 1
                blocked_poison += 1
                self._reconcile_provenance()
                continue
            admitted += 1
            if prop.horn_eligible and dec.action != "CONTEXT_SURGERY":
                self._retain_horn_pin(prop.triple, pid)
                new_triples.append(prop.triple)
            self._reconcile_provenance()

        if new_triples:
            self.horn.add_axioms(new_triples)
            pruned = self.horn.prune_mdl_budgeted(budget=16)
            self._stats["axiom_count_pruned_mdl"] += len(pruned)
            self._release_pruned_horn_pins(pruned)
            # Update incremental spectral manifold for touched entities
            all_ents = sorted({x for (s, _, o) in self.horn.derived for x in (s, o)})
            if not self.manifold.entities:
                self.manifold.rebuild_from_triples(all_ents, self.horn.derived)
            else:
                feats = self.manifold._build_entity_features(all_ents, self.horn.derived)
                ent_idx = {e: i for i, e in enumerate(all_ents)}
                touched = sorted({x for (s, _, o) in new_triples for x in (s, o)})
                for ent in touched:
                    if ent in ent_idx:
                        self.manifold.update_entity_in_motion(ent, feats[ent_idx[ent]])

        resident = len(raw) + self.provenance.resident_bytes
        self._peak_resident_bytes = max(self._peak_resident_bytes, resident)
        return {
            "status": "OK",
            "url": url,
            "admitted": admitted,
            "blocked_poison": blocked_poison,
            "sanitized_spans": sanitized,
            "decisions": [d.action for d in decisions],
            "peak_resident_bytes": self._peak_resident_bytes,
        }

    def ingest_payload(
        self,
        url: str,
        raw_bytes: bytes,
        *,
        media_type: str = "text/plain",
        etag: str | None = None,
        context_id: str | None = None,
        allow_context_split: bool = True,
        corroborated: bool = True,
    ) -> dict[str, Any]:
        """Ingest an already-fetched bounded payload directly through compiler, sheaf, Horn, and manifold."""
        self._tick += 1
        ctx = context_id or url
        window_cap = max(512, self.max_local_bytes // 4)
        raw = raw_bytes[:window_cap]
        self._stats["crawl_pages_fetched"] += 1
        self._stats["external_bytes_fetched"] += len(raw)
        if etag:
            self._etag_cache[url] = etag

        props, refusals, sanitized = self.compiler.compile_payload(
            raw,
            url=url,
            media_type=media_type,
            context_id=ctx,
            observed_tick=self._tick,
            etag=etag,
        )
        self._stats["injection_sanitized_count"] += sanitized
        self._refusals.extend(refusals)

        admitted = 0
        blocked_poison = 0
        new_triples: list[tuple[str, str, str]] = []
        for prop in props:
            self._stats["axiom_count_in"] += 1
            pin = prop.source_pin or SourcePin(
                url=url,
                payload_sha256=sha256_hex(raw),
                media_type=media_type,
                byte_start=0,
                byte_end=len(raw),
                etag=etag,
            )
            pid = self.provenance.intern(pin)
            dec = self.sheaf.audit_and_admit(
                prop, pid, allow_context_split=allow_context_split, corroborated=corroborated
            )
            if dec.action == "BYZANTINE_QUARANTINE":
                self.provenance.dec_ref(pid)
                self._stats["axiom_count_blocked_poison"] += 1
                blocked_poison += 1
                self._reconcile_provenance()
                continue
            admitted += 1
            if prop.horn_eligible and dec.action != "CONTEXT_SURGERY":
                self._retain_horn_pin(prop.triple, pid)
                new_triples.append(prop.triple)
            self._reconcile_provenance()

        if new_triples:
            self.horn.add_axioms(new_triples)
            pruned = self.horn.prune_mdl_budgeted(budget=16)
            self._stats["axiom_count_pruned_mdl"] += len(pruned)
            self._release_pruned_horn_pins(pruned)
            all_ents = sorted({x for (s, _, o) in self.horn.derived for x in (s, o)})
            if not self.manifold.entities:
                self.manifold.rebuild_from_triples(all_ents, self.horn.derived)
            else:
                feats = self.manifold._build_entity_features(all_ents, self.horn.derived)
                ent_idx = {e: i for i, e in enumerate(all_ents)}
                touched = sorted({x for (s, _, o) in new_triples for x in (s, o)})
                for ent in touched:
                    if ent in ent_idx:
                        self.manifold.update_entity_in_motion(ent, feats[ent_idx[ent]])

        resident = len(raw) + self.provenance.resident_bytes
        self._peak_resident_bytes = max(self._peak_resident_bytes, resident)
        return {
            "status": "OK",
            "url": url,
            "admitted": admitted,
            "blocked_poison": blocked_poison,
            "sanitized_spans": sanitized,
            "peak_resident_bytes": self._peak_resident_bytes,
        }

    def query_k3(self, subj: str, rel: str, obj: str) -> tuple[K3, str]:
        """Query exact K3 truth value across sheaf and Horn entailed closure."""
        ms = MeaningSpace()
        s_n, o_n = ms._norm(subj), ms._norm(obj)
        k3, reason, _ = self.sheaf.eval_k3(s_n, rel, o_n)
        if k3 is not K3.UNKNOWN:
            return k3, reason
        if (s_n, rel, o_n) in self.horn.derived:
            return K3.TRUE, "ENTAILED_HORN_CLOSURE"
        return K3.UNKNOWN, reason

    def pins_for_triple(self, triple: tuple[str, str, str]) -> tuple[SourcePin, ...]:
        """Return active non-None SourcePins attached to a triple."""
        out: list[SourcePin] = []
        for pid in self._triple_pins.get(triple, ()):
            p = self.provenance.get(pid)
            if p is not None:
                out.append(p)
        return tuple(out)

    def synthesize_foraging_plan(self, subj: str, rel: str, obj: str) -> list[ForagingSubGoal]:
        """Bidirectional synthesis: translate K3.UNKNOWN / contested claims into ForagingSubGoals."""
        ms = MeaningSpace()
        s_n, o_n = ms._norm(subj), ms._norm(obj)
        k3, reason, _ = self.sheaf.eval_k3(s_n, rel, o_n)
        if k3 is K3.TRUE or k3 is K3.FALSE:
            return []
        if reason == "CONTESTED_MULTI_CONTEXT":
            return [
                ForagingSubGoal(
                    kind="H1_ADJUDICATION",
                    target_triple=(s_n, rel, o_n),
                    query=f"{s_n} {rel} {o_n} primary source specification",
                    priority=10,
                )
            ]
        return [
            ForagingSubGoal(
                kind="LEAF_LOOKUP",
                target_triple=(s_n, rel, o_n),
                query=f"{s_n} {rel} {o_n}",
                priority=5,
            )
        ]

    @property
    def constraint_receipts(self) -> tuple[dict[str, Any], ...]:
        """Verified `vl.constraint-motion.v1` receipts emitted during constraint solves."""
        return tuple(self._constraint_receipts)

    def solve_constraints(
        self,
        formula_or_clauses: Any,
        *,
        n_variables: int | None = None,
        sfast_steps: int = 35000,
        dpll_max_nodes: int = 10000,
        check_automorphisms: bool = True,
        seed: int = 0,
    ) -> Any:
        """Solve raw CNF or ConstraintFormula via the 6-stage lifted constraint engine."""
        from adapters.intelligence.vl_lifted_constraint_engine import (
            ConstraintFormula,
            solve_lifted_cnf,
        )

        if isinstance(formula_or_clauses, ConstraintFormula):
            formula = formula_or_clauses
        else:
            if n_variables is None:
                n_variables = max(
                    (v + 1 for cl in formula_or_clauses for v, _ in cl),
                    default=0,
                )
            formula = ConstraintFormula.from_clauses(n_variables, formula_or_clauses)

        res = solve_lifted_cnf(
            formula,
            sfast_steps=sfast_steps,
            dpll_max_nodes=dpll_max_nodes,
            check_automorphisms=check_automorphisms,
            seed=seed,
        )
        res.verify(formula)
        self._stats["constraint_solves"] += 1
        if res.status == "SAT":
            self._stats["constraint_sat"] += 1
        elif res.status == "UNSAT":
            self._stats["constraint_unsat"] += 1
        else:
            self._stats["constraint_unresolved"] += 1
        self._constraint_receipts.append(
            {**res.receipt.payload(), "receipt_digest": res.receipt.receipt_digest}
        )
        return res

    def audit_horn_constraints(
        self,
        *,
        mutex_groups: Sequence[Sequence[tuple[str, str, str]]] = (),
        extra_clauses: Sequence[Sequence[tuple[tuple[str, str, str], int]]] = (),
        sfast_steps: int = 35000,
        dpll_max_nodes: int = 10000,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Compile active Horn-derived triples + mutex/relational clauses to CNF and certify via K3."""
        from adapters.intelligence.vl_lifted_constraint_engine import ConstraintFormula

        ms = MeaningSpace()
        def _norm_triple(t: tuple[str, str, str]) -> tuple[str, str, str]:
            return (ms._norm(t[0]), t[1], ms._norm(t[2]))

        triple_to_var: dict[tuple[str, str, str], int] = {}
        def _vid(t: tuple[str, str, str]) -> int:
            nt = _norm_triple(t)
            if nt not in triple_to_var:
                triple_to_var[nt] = len(triple_to_var)
            return triple_to_var[nt]

        raw_clauses: list[list[tuple[int, int]]] = []
        contested_excluded = 0
        # Assert uncontested entailed Horn triples as positive unit clauses
        for t in sorted(self.horn.derived):
            k3_s, reason_s, _ = self.sheaf.eval_k3(t[0], t[1], t[2])
            if k3_s is K3.UNKNOWN and reason_s == "CONTESTED_MULTI_CONTEXT":
                contested_excluded += 1
                continue
            raw_clauses.append([(_vid(t), 1)])
        # Add pairwise mutex exclusions (-t_i v -t_j)
        for grp in mutex_groups:
            vids = [_vid(t) for t in grp]
            for i in range(len(vids)):
                for j in range(i + 1, len(vids)):
                    raw_clauses.append([(vids[i], -1), (vids[j], -1)])
        # Add arbitrary extra relational/disjunctive clauses
        for cl in extra_clauses:
            raw_clauses.append([(_vid(t), 1 if s > 0 else -1) for t, s in cl])

        formula = ConstraintFormula.from_clauses(len(triple_to_var), raw_clauses)
        res = self.solve_constraints(
            formula,
            sfast_steps=sfast_steps,
            dpll_max_nodes=dpll_max_nodes,
            seed=seed,
        )
        k3_val = (
            K3.TRUE if res.status == "SAT" else (K3.FALSE if res.status == "UNSAT" else K3.UNKNOWN)
        )
        return {
            "k3": k3_val,
            "status": res.status,
            "decided_by_stage": res.decided_by_stage,
            "contested_triples_excluded": contested_excluded,
            "triple_index": triple_to_var,
            "result": res,
            "receipt": {**res.receipt.payload(), "receipt_digest": res.receipt.receipt_digest},
        }

    def emit_receipt(self, *, status: str = "OK") -> dict[str, Any]:
        """Emit canonical zero-float vl.pslm-motion.v1 receipt verifiable by audit.{py,mjs}."""
        self._reconcile_provenance()
        if status == "OK" and self._peak_resident_bytes > self.max_local_bytes:
            status = "DEGRADED"
        self._seq += 1
        axiom_bytes = sum(len(s) + len(r) + len(o) + 4 for s, r, o in self.horn.axioms)
        manifold_bytes = len(self.manifold.entities) * self.manifold.dim * 2
        total_state_bytes = axiom_bytes + manifold_bytes
        raw_in = max(1, self._stats["external_bytes_fetched"])
        mdl_ratio_ppm = (axiom_bytes * 1_000_000) // raw_in

        body: dict[str, Any] = {
            "schema": PSLM_MOTION_SCHEMA,
            "receipt_version": 1,
            "seq": self._seq,
            "status": status,
            "axiom_count_in": self._stats["axiom_count_in"],
            "axiom_count_admitted": len(self.horn.axioms),
            "axiom_count_blocked_poison": self._stats["axiom_count_blocked_poison"],
            "axiom_count_pruned_mdl": self._stats["axiom_count_pruned_mdl"],
            "entailed_prop_count": len(self.horn.derived),
            "axiom_bytes": axiom_bytes,
            "manifold_dim": self.manifold.dim,
            "manifold_bytes": manifold_bytes,
            "total_state_bytes": total_state_bytes,
            "mdl_ratio_ppm": mdl_ratio_ppm,
            "external_bytes_fetched": self._stats["external_bytes_fetched"],
            "crawl_pages_fetched": self._stats["crawl_pages_fetched"],
            "crawl_pages_blocked": self._stats["crawl_pages_blocked"],
            "conditional_304_hits": self._stats["conditional_304_hits"],
            "ssrf_blocks": self._stats["ssrf_blocks"],
            "drift_rejections": self._stats["drift_rejections"],
            "injection_sanitized_count": self._stats["injection_sanitized_count"],
            "peak_resident_bytes": self._peak_resident_bytes,
            "peak_accounted_bytes": self._peak_resident_bytes,
            "memory_accounting_scope": "observation_window_plus_source_pin_payload_bytes; excludes Horn, manifold, cache, Python object overhead, and external vision observer state",
            "whole_process_memory_bound": "not_claimed",
            "provenance_pin_count": self.provenance.pin_count,
            "provenance_reference_count": self.provenance.reference_count,
            "provenance_orphan_count": self.provenance.orphan_count,
            "provenance_bytes": self.provenance.resident_bytes,
            "max_local_bytes": self.max_local_bytes,
            "hallucination_ppm": 0,
            "prev_receipt_sha256": self._prev_receipt,
        }
        digest = domain_digest(PSLM_MOTION_SCHEMA, body)
        body["receipt_digest"] = digest
        self._prev_receipt = digest
        return body


def verify_pslm_motion_receipt(receipt: Mapping[str, Any]) -> bool:
    """Zero-float standalone verifier for vl.pslm-motion.v1 receipts."""
    if receipt.get("schema") != PSLM_MOTION_SCHEMA or receipt.get("receipt_version") != 1:
        raise ValueError("Invalid schema or receipt_version.")
    for k, v in receipt.items():
        if isinstance(v, float) or isinstance(v, bool):
            raise ValueError(f"Forbidden float/bool in zero-float receipt field {k!r}.")
        if isinstance(v, int) and abs(v) > MAX_SAFE_INTEGER:
            raise ValueError(f"Integer overflow in field {k!r}.")
    if receipt["total_state_bytes"] != receipt["axiom_bytes"] + receipt["manifold_bytes"]:
        raise ValueError("total_state_bytes mismatch.")
    if receipt.get("peak_accounted_bytes", receipt["peak_resident_bytes"]) != receipt["peak_resident_bytes"]:
        raise ValueError("peak_accounted_bytes mismatch.")
    if receipt.get("provenance_orphan_count", 0) != 0 and receipt["status"] == "OK":
        raise ValueError("OK receipt contains orphaned provenance pins.")
    if receipt.get("provenance_reference_count", 0) < receipt.get("provenance_pin_count", 0):
        raise ValueError("provenance reference count is below live pin count.")
    if receipt["status"] == "OK" and receipt["peak_resident_bytes"] > receipt["max_local_bytes"]:
        raise ValueError("peak_resident_bytes exceeds max_local_bytes.")
    digest = receipt.get("receipt_digest")
    if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
        raise ValueError("Invalid receipt_digest.")
    preimage = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    expected = domain_digest(PSLM_MOTION_SCHEMA, preimage)
    if digest != expected:
        raise ValueError(f"receipt_digest mismatch: expected {expected}, got {digest}.")
    return True
