r"""Exact $\mathbb{Q}$ and $\mathbb{F}_p$ Cellular Sheaf $H^1$ Consistency Solver,
$O(N_1)$ Fredholm Dual 1-Cocycle Obstruction Witness, and Sparse Fault Quarantine (`vl.sheaf`).

Governing equation (Fredholm Alternative via Augmented RREF on $[\delta^0 \mid I_{N_1} \mid c]$):
Either there exists a global section $x^* \in \mathbb{K}^{N_0}$ with $\delta^0 x^* = c$,
OR row-reduction yields an exact dual witness $y \in \mathbb{K}^{N_1}$ satisfying:
$$(\delta^0)^\top y = \mathbf{0} \;\land\; \langle y, c \rangle \neq 0,$$
where $\mathrm{supp}(y)$ isolates minimal inconsistent observer cycles in $O(N_1)$ verification ops.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from vl.canonical import domain_digest


@dataclass(frozen=True)
class SheafEdge:
    """Directed restriction constraint `r_dst * x[dst] - r_src * x[src] = offset`."""

    edge_id: str
    src_stalk: str
    dst_stalk: str
    src_map: tuple[tuple[Fraction, ...], ...]  # [edge_dim][src_dim]
    dst_map: tuple[tuple[Fraction, ...], ...]  # [edge_dim][dst_dim]


@dataclass(frozen=True)
class SheafResolution:
    consistent: bool
    n0_dim: int
    n1_dim: int
    global_section: tuple[Fraction, ...] | None
    obstruction_witness_y: tuple[Fraction, ...] | None
    inconsistent_edge_ids: tuple[str, ...]
    bundle: dict[str, Any]


def _is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


class CellularSheaf:
    r"""Finite 1-dimensional cellular sheaf over $\mathbb{Q}$ or prime field $\mathbb{F}_p$."""

    def __init__(self, stalk_dims: Mapping[str, int], edges: Sequence[SheafEdge], *, modulus: int | None = None) -> None:
        if not stalk_dims:
            raise ValueError("CellularSheaf requires at least one vertex stalk.")
        if modulus is not None and (type(modulus) is not int or not _is_prime_int(modulus)):
            raise ValueError("CellularSheaf modulus must be a prime integer >= 2.")
        self.stalk_order = tuple(sorted(stalk_dims.keys()))
        self.stalk_dims = {k: int(stalk_dims[k]) for k in self.stalk_order}
        self.modulus = modulus
        self.edges = tuple(edges)

        offsets: dict[str, int] = {}
        cur = 0
        for s in self.stalk_order:
            offsets[s] = cur
            cur += self.stalk_dims[s]
        self.stalk_offsets = offsets
        self.n0_dim = cur

        edge_offsets: list[tuple[str, int, int]] = []
        cur_e = 0
        for e in self.edges:
            if e.src_stalk not in self.stalk_dims or e.dst_stalk not in self.stalk_dims:
                raise ValueError(f"Edge {e.edge_id} references unknown stalk.")
            edim = len(e.dst_map)
            if edim == 0 or len(e.src_map) != edim:
                raise ValueError(f"Edge {e.edge_id} restriction map dimension mismatch.")
            edge_offsets.append((e.edge_id, cur_e, edim))
            cur_e += edim
        self.edge_slices = tuple(edge_offsets)
        self.n1_dim = cur_e

    @classmethod
    def scalar_graph(
        cls,
        vertices: Sequence[str],
        weighted_edges: Sequence[tuple[str, str, str, int | Fraction, int | Fraction]],
        *,
        modulus: int | None = None,
    ) -> CellularSheaf:
        """Convenience constructor for 1D scalar stalks: `(edge_id, src, dst, src_scale, dst_scale)`."""
        sdims = {v: 1 for v in vertices}
        edges = [
            SheafEdge(
                edge_id=eid,
                src_stalk=u,
                dst_stalk=v,
                src_map=((Fraction(su),),),
                dst_map=((Fraction(sv),),),
            )
            for eid, u, v, su, sv in weighted_edges
        ]
        return cls(sdims, edges, modulus=modulus)

    def _norm(self, val: Fraction) -> Fraction:
        if self.modulus is None:
            return val
        p = self.modulus
        num = (val.numerator * pow(val.denominator, -1, p)) % p
        return Fraction(num, 1)

    def _inv(self, val: Fraction) -> Fraction:
        if self.modulus is None:
            return Fraction(1, 1) / val
        p = self.modulus
        return Fraction(pow(val.numerator % p, -1, p), 1)

    def resolve(self, edge_discrepancies: Mapping[str, Sequence[int | Fraction] | int | Fraction]) -> SheafResolution:
        r"""Solve $\delta^0 x = c$ via exact augmented RREF on $[\delta^0 \mid I_{N_1} \mid c]$."""
        n0, n1 = self.n0_dim, self.n1_dim
        # Build dense delta^0 [n1][n0] and sparse list for portable audit bundle
        delta_dense = [[Fraction(0, 1) for _ in range(n0)] for _ in range(n1)]
        c_vec = [Fraction(0, 1) for _ in range(n1)]

        for edge, (eid, row_start, edim) in zip(self.edges, self.edge_slices):
            u_off = self.stalk_offsets[edge.src_stalk]
            v_off = self.stalk_offsets[edge.dst_stalk]
            raw_c = edge_discrepancies.get(eid, 0)
            c_vals = [Fraction(raw_c)] * edim if isinstance(raw_c, (int, Fraction)) else [Fraction(x) for x in raw_c]
            if len(c_vals) != edim:
                raise ValueError(f"Discrepancy length mismatch on edge {eid}.")
            for r in range(edim):
                row_idx = row_start + r
                c_vec[row_idx] = self._norm(c_vals[r])
                for j, coeff in enumerate(edge.src_map[r]):
                    delta_dense[row_idx][u_off + j] = self._norm(delta_dense[row_idx][u_off + j] - coeff)
                for j, coeff in enumerate(edge.dst_map[r]):
                    delta_dense[row_idx][v_off + j] = self._norm(delta_dense[row_idx][v_off + j] + coeff)

        sparse_triples: list[list[Any]] = []
        for r in range(n1):
            for col in range(n0):
                if delta_dense[r][col] != 0:
                    sparse_triples.append([r, col, str(delta_dense[r][col])])

        # Augmented matrix [delta^0 (n0) | I_{n1} (n1) | c (1)]
        total_cols = n0 + n1 + 1
        aug: list[list[Fraction]] = []
        for r in range(n1):
            ident_row = [Fraction(1 if i == r else 0, 1) for i in range(n1)]
            aug.append(list(delta_dense[r]) + ident_row + [c_vec[r]])

        pivot_cols: list[tuple[int, int]] = []
        rank = 0
        for col in range(n0):
            piv = next((r for r in range(rank, n1) if aug[r][col] != 0), None)
            if piv is None:
                continue
            aug[rank], aug[piv] = aug[piv], aug[rank]
            inv_p = self._inv(aug[rank][col])
            aug[rank] = [self._norm(v * inv_p) for v in aug[rank]]
            for r in range(n1):
                if r != rank and aug[r][col] != 0:
                    factor = aug[r][col]
                    aug[r] = [
                        self._norm(aug[r][k] - factor * aug[rank][k])
                        for k in range(total_cols)
                    ]
            pivot_cols.append((rank, col))
            rank += 1
            if rank == n1:
                break

        # Check zero-rows r in [rank .. n1 - 1]: if RHS aug[r][-1] != 0, we have a Fredholm 1-cocycle obstruction!
        obstruction_row: int | None = None
        for r in range(rank, n1):
            if aug[r][-1] != 0:
                obstruction_row = r
                break

        if obstruction_row is None:
            x_sol = [Fraction(0, 1) for _ in range(n0)]
            for r_idx, col_idx in pivot_cols:
                x_sol[col_idx] = aug[r_idx][-1]
            bundle = {
                "cochain_c": [str(v) for v in c_vec],
                "consistent": True,
                "delta0": sparse_triples,
                "global_section": [str(v) for v in x_sol],
                "modulus": self.modulus,
                "n0_dim": n0,
                "n1_dim": n1,
                "schema": "vl.sheaf-bundle.v1",
            }
            bundle["bundle_digest"] = domain_digest("vl.sheaf-bundle.v1", bundle)
            return SheafResolution(True, n0, n1, tuple(x_sol), None, (), bundle)

        y_witness = tuple(aug[obstruction_row][n0:n0 + n1])
        bad_edges: list[str] = []
        for eid, row_start, edim in self.edge_slices:
            if any(y_witness[row_start + k] != 0 for k in range(edim)):
                bad_edges.append(eid)

        bundle = {
            "cochain_c": [str(v) for v in c_vec],
            "consistent": False,
            "delta0": sparse_triples,
            "inconsistent_edge_ids": bad_edges,
            "modulus": self.modulus,
            "n0_dim": n0,
            "n1_dim": n1,
            "obstruction_witness_y": [str(v) for v in y_witness],
            "schema": "vl.sheaf-bundle.v1",
        }
        bundle["bundle_digest"] = domain_digest("vl.sheaf-bundle.v1", bundle)
        return SheafResolution(False, n0, n1, None, y_witness, tuple(bad_edges), bundle)

    def quarantine_faulty_stalks(self, edge_discrepancies: Mapping[str, int | Fraction]) -> tuple[str, ...]:
        """Syndrome-decode sparse faulty observer stalks participating in minimal inconsistent 1-cocycles."""
        res = self.resolve(edge_discrepancies)
        if res.consistent:
            return ()
        # Count stalk participation across all zero-LHS inconsistent rows in RREF or test single-stalk repair!
        # Exact single-stalk fault test: if freeing one stalk s makes all non-incident edges consistent, s is the sparse fault!
        suspects: list[str] = []
        for cand_stalk in self.stalk_order:
            filtered_edges = [e for e in self.edges if e.src_stalk != cand_stalk and e.dst_stalk != cand_stalk]
            if not filtered_edges:
                continue
            sub_sheaf = CellularSheaf(self.stalk_dims, filtered_edges, modulus=self.modulus)
            sub_disc = {e.edge_id: edge_discrepancies[e.edge_id] for e in filtered_edges if e.edge_id in edge_discrepancies}
            if sub_sheaf.resolve(sub_disc).consistent:
                suspects.append(cand_stalk)
        if suspects:
            return tuple(suspects)

        counts: Counter[str] = Counter()
        bad_set = set(res.inconsistent_edge_ids)
        for e in self.edges:
            if e.edge_id in bad_set:
                counts[e.src_stalk] += 1
                counts[e.dst_stalk] += 1
        return tuple(k for k, _ in counts.most_common(1))


@dataclass(frozen=True)
class FastSheafResolution:
    """Result of O(|V| + |E|) exact-Q / F_p spanning-forest fundamental-cycle H^1 solve."""

    consistent: bool
    n_vertices: int
    n_edges: int
    n_components: int
    betti_1: int
    global_section: dict[str, Fraction] | None
    sparse_obstruction_y: dict[str, Fraction] | None
    violated_chord_ids: tuple[str, ...]
    fredholm_verified: bool


class SpanningForestSheaf:
    r"""Stage 29 F15 — Exact $O(|V| + |E|)$ Spanning-Forest Fundamental-Cycle $H^1$ Cohomology
    and $O(1)$ Dynamic Chord Update Engine over $\mathbb{Q}$ or $\mathbb{F}_p$.

    For any 1D invertible scalar cellular sheaf with edge constraints
    $$r_{e,v} x_v - r_{e,u} x_u = c_e \qquad (r_{e,u}, r_{e,v} \neq 0),$$
    each connected component rooted at $r$ satisfies the exact affine transport parameterization
    $$x_v = \alpha_v x_r + \beta_v$$
    along a BFS spanning tree $T$. Every non-tree chord $e = (a \to b) \in E \setminus T$
    imposes the exact 1-variable holonomy equation $K_e x_r = R_e$ where
    $K_e = r_{e,b}\alpha_b - r_{e,a}\alpha_a$ and $R_e = c_e - (r_{e,b}\beta_b - r_{e,a}\beta_a)$.

    - Consistency check & global section: $O(|V| + |E|)$ (scales to $10^4$–$10^5+$ agents).
    - Non-tree chord measurement update: $O(1)$ exact arithmetic.
    - Obstruction witness: sparse exact Fredholm dual 1-cocycle $y$ with
      $(\delta^0)^\top y = \mathbf{0}$ and $\langle y, c \rangle \neq 0$ in $O(\text{cycle length})$.
    """

    def __init__(
        self,
        vertices: Sequence[str],
        weighted_edges: Sequence[tuple[str, str, str, int | Fraction, int | Fraction]],
        *,
        modulus: int | None = None,
    ) -> None:
        if not vertices:
            raise ValueError("SpanningForestSheaf requires at least one vertex.")
        if modulus is not None and (type(modulus) is not int or not _is_prime_int(modulus)):
            raise ValueError("modulus must be a prime integer >= 2.")
        self.modulus = modulus
        self.vertices = tuple(vertices)
        self.vertex_set = set(self.vertices)
        if len(self.vertex_set) != len(self.vertices):
            raise ValueError("SpanningForestSheaf requires unique vertex identifiers.")
        self.edges: dict[str, tuple[str, str, Fraction, Fraction]] = {}
        self.adj: dict[str, list[tuple[str, str, bool]]] = {v: [] for v in self.vertices}
        for eid, u, v, ru, rv in weighted_edges:
            if u not in self.vertex_set or v not in self.vertex_set:
                raise ValueError(f"Edge {eid} references unknown vertex.")
            if eid in self.edges:
                raise ValueError(f"Duplicate edge id: {eid}")
            fru = self._norm(Fraction(ru))
            frv = self._norm(Fraction(rv))
            if fru == 0 or frv == 0:
                raise ValueError(f"SpanningForestSheaf requires nonzero scalar restrictions on {eid}.")
            self.edges[eid] = (u, v, fru, frv)
            self.adj[u].append((v, eid, True))
            self.adj[v].append((u, eid, False))

        # Build BFS spanning forest once (O(|V| + |E|))
        self.comp_root: dict[str, str] = {}
        self.parent: dict[str, str | None] = {}
        self.parent_edge: dict[str, str | None] = {}
        self.parent_forward: dict[str, bool] = {}  # True if edge is (parent -> child)
        self.depth: dict[str, int] = {}
        self.alpha: dict[str, Fraction] = {}
        self.tree_edges: set[str] = set()
        self.bfs_order: list[str] = []
        self.roots: list[str] = []

        for start in self.vertices:
            if start in self.comp_root:
                continue
            self.roots.append(start)
            self.comp_root[start] = start
            self.parent[start] = None
            self.parent_edge[start] = None
            self.parent_forward[start] = True
            self.depth[start] = 0
            self.alpha[start] = Fraction(1, 1)
            q: deque[str] = deque([start])
            while q:
                cur = q.popleft()
                self.bfs_order.append(cur)
                for nxt, eid, is_fwd in self.adj[cur]:
                    if nxt in self.comp_root:
                        continue
                    _u, _v, ru, rv = self.edges[eid]
                    self.comp_root[nxt] = start
                    self.parent[nxt] = cur
                    self.parent_edge[nxt] = eid
                    self.parent_forward[nxt] = is_fwd
                    self.depth[nxt] = self.depth[cur] + 1
                    # x_v = (ru/rv) x_u + c/rv ; x_u = (rv/ru) x_v - c/ru
                    ratio = self._div(ru, rv) if is_fwd else self._div(rv, ru)
                    self.alpha[nxt] = self._norm(self.alpha[cur] * ratio)
                    self.tree_edges.add(eid)
                    q.append(nxt)

        self.chord_edges: tuple[str, ...] = tuple(eid for eid in self.edges if eid not in self.tree_edges)
        self.betti_1 = len(self.chord_edges)
        # Cached dynamic state from last resolve() for O(1) chord updates
        self._beta: dict[str, Fraction] = {}
        self._root_val: dict[str, Fraction] = {}
        self._root_fixed_by: dict[str, str | None] = {}
        self._discrepancies: dict[str, Fraction] = {}
        self._chord_k: dict[str, Fraction] = {}
        self._chord_implied_root: dict[str, Fraction] = {}
        self._root_value_counts: dict[str, dict[Fraction, int]] = {}
        self._violated_flat_chords: dict[str, set[str]] = {}
        for eid in self.chord_edges:
            u, v, ru, rv = self.edges[eid]
            self._chord_k[eid] = self._norm(rv * self.alpha[v] - ru * self.alpha[u])

    def _norm(self, val: Fraction) -> Fraction:
        if self.modulus is None:
            return val
        p = self.modulus
        return Fraction((val.numerator * pow(val.denominator, -1, p)) % p, 1)

    def _div(self, a: Fraction, b: Fraction) -> Fraction:
        if self.modulus is None:
            return a / b
        p = self.modulus
        return Fraction((a.numerator * pow(a.denominator, -1, p) * pow(b.numerator % p, -1, p) * b.denominator) % p, 1)

    def _tree_trace_to_root(self, vertex: str, init_demand: Fraction, y_acc: dict[str, Fraction]) -> Fraction:
        """Push vertex coboundary demand up to its component root along tree edges; return residual demand at root."""
        cur = vertex
        demand = self._norm(init_demand)
        while self.parent[cur] is not None and demand != 0:
            eid = self.parent_edge[cur]
            assert eid is not None
            _u, _v, ru, rv = self.edges[eid]
            if self.parent_forward[cur]:
                # edge is (parent=u -> cur=v); delta^T at v is +rv*y, at u is -ru*y
                y_delta = self._norm(-self._div(demand, rv))
                y_acc[eid] = self._norm(y_acc.get(eid, Fraction(0, 1)) + y_delta)
                if y_acc[eid] == 0:
                    del y_acc[eid]
                demand = self._norm(-ru * y_delta)
            else:
                # edge is (cur=u -> parent=v); delta^T at u is -ru*y, at v is +rv*y
                y_delta = self._norm(self._div(demand, ru))
                y_acc[eid] = self._norm(y_acc.get(eid, Fraction(0, 1)) + y_delta)
                if y_acc[eid] == 0:
                    del y_acc[eid]
                demand = self._norm(rv * y_delta)
            cur = self.parent[cur]  # type: ignore[assignment]
        return demand

    def _fundamental_cycle_vector(self, chord_id: str) -> tuple[dict[str, Fraction], Fraction]:
        """Construct sparse 1-chain y_e for chord e = (u -> v) satisfying delta^T y = 0 off the root.

        Returns (sparse_y, root_residual) where root_residual == K_e = rv*alpha[v] - ru*alpha[u].
        When K_e == 0, y is an exact cycle (delta^T y == 0 everywhere including root).
        """
        u, v, ru, rv = self.edges[chord_id]
        y: dict[str, Fraction] = {chord_id: Fraction(1, 1)}
        # Chord contributes +rv at v and -ru at u
        res_v = self._tree_trace_to_root(v, rv, y)
        res_u = self._tree_trace_to_root(u, -ru, y)
        return y, self._norm(res_v + res_u)

    def verify_fredholm_witness(
        self,
        sparse_y: Mapping[str, Fraction],
        discrepancies: Mapping[str, Fraction],
    ) -> bool:
        """Independently verify (delta^0)^T y == 0 and <y, c> != 0 in O(|supp(y)|) time."""
        if not sparse_y:
            return False
        vertex_bal: dict[str, Fraction] = {}
        inner = Fraction(0, 1)
        for eid, yval in sparse_y.items():
            if yval == 0:
                continue
            u, v, ru, rv = self.edges[eid]
            vertex_bal[v] = self._norm(vertex_bal.get(v, Fraction(0, 1)) + rv * yval)
            vertex_bal[u] = self._norm(vertex_bal.get(u, Fraction(0, 1)) - ru * yval)
            inner = self._norm(inner + yval * discrepancies.get(eid, Fraction(0, 1)))
        if any(val != 0 for val in vertex_bal.values()):
            return False
        return inner != 0

    def resolve(
        self,
        edge_discrepancies: Mapping[str, int | Fraction],
        *,
        verify_witness: bool = True,
    ) -> FastSheafResolution:
        """Solve delta^0 x = c in exact O(|V| + |E|) time over Q or F_p."""
        disc = {eid: self._norm(Fraction(edge_discrepancies.get(eid, 0))) for eid in self.edges}
        self._discrepancies = disc

        # 1. Propagate tree offsets beta[v] in BFS order: x_v = alpha[v] * x_root + beta[v]
        beta: dict[str, Fraction] = {}
        for v in self.bfs_order:
            p = self.parent[v]
            if p is None:
                beta[v] = Fraction(0, 1)
            else:
                eid = self.parent_edge[v]
                assert eid is not None
                _, _, ru, rv = self.edges[eid]
                c_e = disc[eid]
                if self.parent_forward[v]:
                    beta[v] = self._div(self._norm(c_e + ru * beta[p]), rv)
                else:
                    beta[v] = self._div(self._norm(rv * beta[p] - c_e), ru)
        self._beta = beta

        # 2. Check all non-tree chords: K_e * x_root = R_e
        root_val: dict[str, Fraction] = {}
        root_fixed_by: dict[str, str | None] = {r: None for r in self.roots}
        chord_implied: dict[str, Fraction] = {}
        root_counts: dict[str, dict[Fraction, int]] = {r: {} for r in self.roots}
        violated_flat: dict[str, set[str]] = {r: set() for r in self.roots}
        violated: list[str] = []
        witness_y: dict[str, Fraction] | None = None

        for eid in self.chord_edges:
            u, v, ru, rv = self.edges[eid]
            root = self.comp_root[u]
            k_e = self._chord_k[eid]
            r_e = self._norm(disc[eid] - (rv * beta[v] - ru * beta[u]))
            if k_e == 0:
                if r_e != 0:
                    violated.append(eid)
                    violated_flat[root].add(eid)
                    if witness_y is None:
                        y_vec, _ = self._fundamental_cycle_vector(eid)
                        witness_y = y_vec
            else:
                cand_x = self._div(r_e, k_e)
                chord_implied[eid] = cand_x
                root_counts[root][cand_x] = root_counts[root].get(cand_x, 0) + 1
                if root not in root_val:
                    root_val[root] = cand_x
                    root_fixed_by[root] = eid
                elif root_val[root] != cand_x:
                    violated.append(eid)
                    if witness_y is None:
                        e_first = root_fixed_by[root]
                        assert e_first is not None
                        y1, res1 = self._fundamental_cycle_vector(e_first)
                        y2, res2 = self._fundamental_cycle_vector(eid)
                        # Combine res1 * y2 - res2 * y1 to cancel root demand exactly
                        combined: dict[str, Fraction] = {}
                        for k_id, val in y2.items():
                            combined[k_id] = self._norm(res1 * val)
                        for k_id, val in y1.items():
                            nv = self._norm(combined.get(k_id, Fraction(0, 1)) - res2 * val)
                            if nv == 0:
                                combined.pop(k_id, None)
                            else:
                                combined[k_id] = nv
                        witness_y = combined

        for r in self.roots:
            root_val.setdefault(r, Fraction(0, 1))
        self._root_val = root_val
        self._root_fixed_by = root_fixed_by
        self._chord_implied_root = chord_implied
        self._root_value_counts = root_counts
        self._violated_flat_chords = violated_flat

        if not violated:
            section = {
                v: self._norm(self.alpha[v] * root_val[self.comp_root[v]] + beta[v])
                for v in self.vertices
            }
            return FastSheafResolution(
                consistent=True,
                n_vertices=len(self.vertices),
                n_edges=len(self.edges),
                n_components=len(self.roots),
                betti_1=self.betti_1,
                global_section=section,
                sparse_obstruction_y=None,
                violated_chord_ids=(),
                fredholm_verified=True,
            )

        verified = (
            self.verify_fredholm_witness(witness_y, disc)
            if (verify_witness and witness_y is not None)
            else False
        )
        return FastSheafResolution(
            consistent=False,
            n_vertices=len(self.vertices),
            n_edges=len(self.edges),
            n_components=len(self.roots),
            betti_1=self.betti_1,
            global_section=None,
            sparse_obstruction_y=witness_y,
            violated_chord_ids=tuple(violated),
            fredholm_verified=verified,
        )

    def check_chord_update_o1(self, chord_id: str, new_discrepancy: int | Fraction) -> tuple[bool, Fraction]:
        """O(1) exact holonomy residual check for a live non-tree chord measurement update (flat or twisted)."""
        if chord_id in self.tree_edges or chord_id not in self.edges:
            raise ValueError(f"{chord_id} is not a non-tree chord edge.")
        if not self._beta:
            raise RuntimeError("Call resolve() once before O(1) incremental chord updates.")
        u, v, ru, rv = self.edges[chord_id]
        root = self.comp_root[u]
        c_new = self._norm(Fraction(new_discrepancy))
        self._discrepancies[chord_id] = c_new
        r_e = self._norm(c_new - (rv * self._beta[v] - ru * self._beta[u]))
        k_e = self._chord_k[chord_id]
        if k_e == 0:
            if r_e == 0:
                self._violated_flat_chords[root].discard(chord_id)
            else:
                self._violated_flat_chords[root].add(chord_id)
            return (r_e == 0, r_e)

        # Twisted chord (K_e != 0): maintain exact O(1) multiset of implied component root values
        counts = self._root_value_counts[root]
        old_xi = self._chord_implied_root[chord_id]
        rem_old = counts[old_xi] - 1
        if rem_old <= 0:
            del counts[old_xi]
        else:
            counts[old_xi] = rem_old

        new_xi = self._div(r_e, k_e)
        self._chord_implied_root[chord_id] = new_xi
        counts[new_xi] = counts.get(new_xi, 0) + 1

        if len(counts) == 1:
            self._root_val[root] = new_xi
            return (True, Fraction(0, 1))

        ref_xi = self._root_val[root]
        if ref_xi not in counts or ref_xi == new_xi:
            ref_xi = next(val for val in counts if val != new_xi)
            self._root_val[root] = ref_xi
        residual = self._norm(r_e - k_e * ref_xi)
        return (False, residual)

    def is_consistent_o1(self) -> bool:
        """O(#components) exact global consistency check across all flat and twisted chords."""
        if not self._beta:
            raise RuntimeError("Call resolve() once before querying dynamic consistency.")
        return all(
            not self._violated_flat_chords[r] and len(self._root_value_counts[r]) <= 1
            for r in self.roots
        )
