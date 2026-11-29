r"""Exact $\mathbb{Q}$ and $\mathbb{F}_p$ Cellular Sheaf $H^1$ Consistency Solver,
$O(N_1)$ Fredholm Dual 1-Cocycle Obstruction Witness, and Sparse Fault Quarantine (`vl.sheaf`).

Governing equation (Fredholm Alternative via Augmented RREF on $[\delta^0 \mid I_{N_1} \mid c]$):
Either there exists a global section $x^* \in \mathbb{K}^{N_0}$ with $\delta^0 x^* = c$,
OR row-reduction yields an exact dual witness $y \in \mathbb{K}^{N_1}$ satisfying:
$$(\delta^0)^\top y = \mathbf{0} \;\land\; \langle y, c \rangle \neq 0,$$
where $\mathrm{supp}(y)$ isolates minimal inconsistent observer cycles in $O(N_1)$ verification ops.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Mapping, Sequence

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
    ) -> "CellularSheaf":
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
