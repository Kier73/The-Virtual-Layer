r"""Live Computational Witness -> Lean 4.36.0 Kernel Proof-Term Compiler (`vl.lean_witness_bridge`).

Closes the formal loop between concrete computational witnesses produced by:
1. `vl.rup_proof` (trimmed RUP UNSAT proofs from `vl-core` Rust CDCL + 0-import `vl_wasm.wasm`)
2. `vl.busy_beaver_2adic` (modular closed-invariant non-halting certificates with arbitrary prefix
   length `entry_step`)

and the Lean 4.36.0 kernel via `VLMath.Core.Stage30WitnessBridge` (which reduces directly to
`VLMath.Core.Stage30ComputationSoundness.rup_proof_unsat_sound` and
`VLMath.Core.Stage30ComputationSoundness.modular_closed_invariant_non_halting`):

$$\text{RUP core }(F, P) \xrightarrow{\text{cone-pruned hints}} \text{Lean 4.36.0 (`rfl`)} \vdash \neg\operatorname{SAT}(F),$$
$$\text{Modular cert }(\mathcal{M}, M, t_0, S) \xrightarrow{\text{exact lift check}} \text{Lean 4.36.0 (`rfl`)} \vdash \forall n \in \mathbb{N},\; \neg\operatorname{Halt}_n \land b_n \ge 0.$$

Zero `sorry`, zero `native_decide` (`Lean.ofReduceBool`), zero custom axioms.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vl.busy_beaver_2adic import (
    CTLCertificate,
    GeneralizedCollatzMachine,
    GeneralTM,
    TranslatedCyclerCertificate,
    verify_ctl_certificate,
    verify_modular_non_halting_certificate,
    verify_translated_cycler_certificate,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VLMATH_DIR = WORKSPACE_ROOT / "VL-Math"
ALLOWED_STANDARD_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
_IDENT_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
_AXIOMS_LIST_RE = re.compile(r"'([^']+)' depends on axioms: \[([^\]]*)\]")
_AXIOMS_NONE_RE = re.compile(r"'([^']+)' does not depend on any axioms")
_AXIOM_DECL_RE = re.compile(r"^\s*(?:private\s+|protected\s+)?axiom\b", re.MULTILINE)
_DISALLOWED_SOURCE_RE = re.compile(r"\b(?:sorry|native_decide)\b")
_EVAL_SPOOF_RE = re.compile(r"^\s*#eval\b", re.MULTILINE)


class LeanWitnessBridgeError(ValueError):
    """Raised when witness hint extraction, Lean emission, or live kernel verification fails."""


@dataclass(frozen=True)
class HintStep:
    """One explicit Lean 4 `UPHint` instruction (`unit`, `conflict`, or `contra`)."""

    kind: str  # "unit" | "conflict" | "contra"
    cid: int = 0
    lit: int = 0  # DIMACS signed literal (for "unit" and "contra")
    abs_id: int = 0  # Permanent non-shifting ID: formula[i] -> i, derived[j] -> len(formula) + j


def _validate_ident(name: str, label: str) -> str:
    if not isinstance(name, str) or _IDENT_RE.fullmatch(name) is None:
        raise LeanWitnessBridgeError(f"Invalid Lean identifier for {label}: {name!r}")
    return name


def _dimacs_to_enc(d: int, n_vars: int) -> int:
    if type(d) is not int or d == 0 or abs(d) > n_vars:
        raise LeanWitnessBridgeError(f"Invalid DIMACS literal {d!r} for n_vars={n_vars}")
    return ((abs(d) - 1) << 1) | (1 if d < 0 else 0)


def _enc_to_dimacs(enc: int) -> int:
    v = (enc >> 1) + 1
    return -v if (enc & 1) else v


def _lean_lit(dimacs: int) -> str:
    var = abs(dimacs) - 1
    pos = "true" if dimacs > 0 else "false"
    return f"⟨{var}, {pos}⟩"


def _lean_clause(lits: Sequence[int]) -> str:
    if not lits:
        return "[]"
    return "[" + ", ".join(_lean_lit(lit) for lit in lits) + "]"


def _lean_bin_idx(n: int) -> str:
    """Bijection `Nat -> BinIdx` of depth `floor(log2(n + 1))`."""
    if n < 0:
        raise LeanWitnessBridgeError(f"BinIdx requires non-negative int, got {n!r}")
    parts: list[str] = []
    cur = n
    while cur > 0:
        if (cur & 1) == 1:
            parts.append("BinIdx.bit0")
            cur = (cur - 1) >> 1
        else:
            parts.append("BinIdx.bit1")
            cur = (cur - 2) >> 1
    expr = "BinIdx.root"
    for ctor in reversed(parts):
        expr = f"({ctor} {expr})"
    return expr


def _lean_hint(h: HintStep) -> str:
    if h.kind == "unit":
        return f"UPHint.unit {h.cid} {_lean_lit(h.lit)}"
    if h.kind == "conflict":
        return f"UPHint.conflict {h.cid}"
    if h.kind == "contra":
        return f"UPHint.contra {_lean_lit(h.lit)}"
    raise LeanWitnessBridgeError(f"Unknown HintStep kind {h.kind!r}")


def _lean_tree_hint(h: HintStep) -> str:
    if h.kind == "unit":
        return f"TreeUPHint.unit {_lean_bin_idx(h.abs_id)} {_lean_lit(h.lit)}"
    if h.kind == "conflict":
        return f"TreeUPHint.conflict {_lean_bin_idx(h.abs_id)}"
    if h.kind == "contra":
        return f"TreeUPHint.contra {_lean_lit(h.lit)}"
    raise LeanWitnessBridgeError(f"Unknown HintStep kind {h.kind!r}")


def _render_clause_tree_from_clauses(clauses: Sequence[Sequence[int]]) -> str:
    """Build a balanced `ClauseTree` containing `clauses[i]` at address `_lean_bin_idx(i)`."""
    # Map path tuple (0=left, 1=right) -> clause
    tree_nodes: dict[tuple[int, ...], Sequence[int]] = {}
    for i, cl in enumerate(clauses):
        path: list[int] = []
        cur = i
        while cur > 0:
            if (cur & 1) == 1:
                path.append(0)
                cur = (cur - 1) >> 1
            else:
                path.append(1)
                cur = (cur - 2) >> 1
        tree_nodes[tuple(path)] = cl

    # Collect all needed prefixes so internal nodes exist
    needed: set[tuple[int, ...]] = set()
    for p in tree_nodes:
        for k in range(len(p) + 1):
            needed.add(p[:k])

    def _emit(prefix: tuple[int, ...]) -> str:
        if prefix not in needed:
            return "ClauseTree.empty"
        val_str = f"(some {_lean_clause(tree_nodes[prefix])})" if prefix in tree_nodes else "none"
        left_str = _emit(prefix + (0,))
        right_str = _emit(prefix + (1,))
        return f"(ClauseTree.node {val_str} {left_str} {right_str})"

    return _emit(()) if needed else "ClauseTree.empty"


def _render_balanced_step_tree(
    n_formula: int,
    hinted_steps: Sequence[tuple[list[int], list[HintStep]]],
) -> str:
    """Build a balanced `StepTree` of recursion depth `ceil(log2(|steps|))`."""
    def _emit_range(lo: int, hi: int) -> str:
        if lo >= hi:
            return "StepTree.nil"
        if lo + 1 == hi:
            cl, hs = hinted_steps[lo]
            hs_str = "[" + ", ".join(_lean_tree_hint(h) for h in hs) + "]"
            return f"(StepTree.one {_lean_clause(cl)} {_lean_bin_idx(n_formula + lo)} {hs_str})"
        mid = (lo + hi) // 2
        return f"(StepTree.seq {_emit_range(lo, mid)} {_emit_range(mid, hi)})"

    return _emit_range(0, len(hinted_steps))


def _lean_int(val: int) -> str:
    if type(val) is not int:
        raise LeanWitnessBridgeError(f"Expected strict int, got {type(val).__name__}")
    return f"({val} : Int)" if val < 0 else str(val)


def _normalize_clause_keep_tautology(raw: Sequence[int], n_vars: int) -> tuple[list[int], int | None]:
    """Return `(dedup_encoded_lits, tautology_dimacs_lit_or_None)`."""
    encs = sorted({_dimacs_to_enc(lit, n_vars) for lit in raw})
    for i in range(len(encs) - 1):
        if (encs[i] ^ 1) == encs[i + 1]:
            return encs, _enc_to_dimacs(encs[i])
    return encs, None


def _verify_hints_python_mirror(
    formula_clauses: Sequence[Sequence[int]],
    steps: Sequence[tuple[list[int], list[HintStep]]],
) -> bool:
    """Exact Python mirror of `VLMath.Stage30WitnessBridge.checkHintedRUPSteps`."""
    db: list[list[int]] = [list(cl) for cl in formula_clauses]
    if not steps:
        return False
    for idx, (clause, hints) in enumerate(steps):
        active = {-lit for lit in clause}
        ok = False
        for h in hints:
            if h.kind == "conflict":
                if 0 <= h.cid < len(db) and all((-lit) in active for lit in db[h.cid]):
                    ok = True
                break
            if h.kind == "contra":
                if h.lit in active and (-h.lit) in active:
                    ok = True
                break
            if h.kind == "unit":
                if not (0 <= h.cid < len(db)):
                    break
                target = db[h.cid]
                if h.lit not in target:
                    break
                if not all((lit == h.lit or (-lit) in active) for lit in target):
                    break
                active.add(h.lit)
            else:
                break
        if not ok:
            return False
        if not clause:
            return idx + 1 == len(steps)
        db.insert(0, list(clause))
    return False


def extract_rup_hints(
    n_vars: int,
    formula_clauses: Sequence[Sequence[int]],
    proof_clauses: Sequence[Sequence[int]],
) -> list[tuple[list[int], list[HintStep]]]:
    """Extract minimal cone-of-influence `UPHint` traces for every step of a valid RUP proof.

    Indexing matches `VLMath.Stage30WitnessBridge.checkHintedRUPSteps`:
    at proof step `k` (0-indexed), the active Lean clause list is
    `F_k = [C_{k-1}, ..., C_0, formula_clauses[0], ..., formula_clauses[m-1]]`.
    Thus:
    - original formula clause `i` has `cid = k + i`
    - previously derived proof clause `j` (`0 <= j < k`) has `cid = k - 1 - j`
    """
    if type(n_vars) is not int or n_vars < 0:
        raise LeanWitnessBridgeError(f"n_vars must be non-negative int, got {n_vars!r}")
    if not proof_clauses:
        raise LeanWitnessBridgeError("Cannot extract hints from an empty RUP proof")

    # Store normalized non-tautological clauses with metadata:
    # entry = (norm_lits, is_derived, raw_index)
    # where `raw_index` is formula index `i` if not is_derived, else derived step `j`.
    clauses_db: list[tuple[list[int], bool, int]] = []
    watches: list[list[int]] = [[] for _ in range(2 * n_vars)]
    unit_entries: list[int] = []
    empty_entry: int | None = None

    def register_clause(norm_lits: list[int], is_derived: bool, raw_idx: int) -> None:
        nonlocal empty_entry
        entry_id = len(clauses_db)
        clauses_db.append((list(norm_lits), is_derived, raw_idx))
        if not norm_lits:
            if empty_entry is None:
                empty_entry = entry_id
        elif len(norm_lits) == 1:
            unit_entries.append(entry_id)
        else:
            watches[norm_lits[0] ^ 1].append(entry_id)
            watches[norm_lits[1] ^ 1].append(entry_id)

    for i, raw in enumerate(formula_clauses):
        norm, taut = _normalize_clause_keep_tautology(raw, n_vars)
        if taut is None:
            register_clause(norm, False, i)

    n_formula = len(formula_clauses)

    def lean_cid(entry_id: int, derived_count: int) -> int:
        _, is_derived, raw_idx = clauses_db[entry_id]
        if is_derived:
            return derived_count - 1 - raw_idx
        return derived_count + raw_idx

    def perm_cid(entry_id: int) -> int:
        _, is_derived, raw_idx = clauses_db[entry_id]
        if is_derived:
            return n_formula + raw_idx
        return raw_idx

    assigns = [-1] * n_vars
    reason_entry: list[int] = [-1] * n_vars

    def lit_val(lit: int) -> int:
        v = assigns[lit >> 1]
        if v == -1:
            return -1
        return 1 if v == (1 - (lit & 1)) else 0

    hinted_steps: list[tuple[list[int], list[HintStep]]] = []
    derived_count = 0
    derived_empty = False

    for step_idx, raw_step in enumerate(proof_clauses):
        is_last = step_idx + 1 == len(proof_clauses)
        norm_step, taut_lit = _normalize_clause_keep_tautology(raw_step, n_vars)
        step_dimacs = [_enc_to_dimacs(lit) for lit in norm_step]

        if taut_lit is not None:
            if is_last:
                raise LeanWitnessBridgeError("Final RUP proof step cannot be tautological (must be [])")
            hinted_steps.append((list(raw_step), [HintStep(kind="contra", lit=taut_lit)]))
            derived_count += 1
            continue

        if empty_entry is not None:
            hints = [
                HintStep(
                    kind="conflict",
                    cid=lean_cid(empty_entry, derived_count),
                    abs_id=perm_cid(empty_entry),
                )
            ]
        else:
            trail: list[int] = []
            confl_entry: int | None = None
            contra_lit: int | None = None

            # 1. Seed negated assumptions from `C_k`
            for l_enc in norm_step:
                neg = l_enc ^ 1
                lv = lit_val(neg)
                if lv == 0:
                    contra_lit = _enc_to_dimacs(neg)
                    break
                if lv == -1:
                    v = neg >> 1
                    assigns[v] = 1 - (neg & 1)
                    reason_entry[v] = -1  # assumption from C.map Lit.neg
                    trail.append(neg)

            # 2. Apply all existing unit clauses in `F_k`
            if contra_lit is None:
                for u_eid in unit_entries:
                    u_lit = clauses_db[u_eid][0][0]
                    lv = lit_val(u_lit)
                    if lv == 0:
                        confl_entry = u_eid
                        break
                    if lv == -1:
                        v = u_lit >> 1
                        assigns[v] = 1 - (u_lit & 1)
                        reason_entry[v] = u_eid
                        trail.append(u_lit)

            # 3. 2-Watched-Literal BCP over `F_k`
            qhead = 0
            while confl_entry is None and contra_lit is None and qhead < len(trail):
                p = trail[qhead]
                qhead += 1
                false_lit = p ^ 1
                ws = watches[p]
                i_w = 0
                j_w = 0
                wlen = len(ws)
                while i_w < wlen:
                    eid = ws[i_w]
                    cl = clauses_db[eid][0]
                    if cl[0] == false_lit:
                        cl[0], cl[1] = cl[1], cl[0]
                    first = cl[0]
                    fv = lit_val(first)
                    if fv == 1:
                        ws[j_w] = eid
                        j_w += 1
                        i_w += 1
                        continue
                    found = False
                    for k_w in range(2, len(cl)):
                        if lit_val(cl[k_w]) != 0:
                            cl[1], cl[k_w] = cl[k_w], cl[1]
                            watches[cl[1] ^ 1].append(eid)
                            found = True
                            break
                    if found:
                        i_w += 1
                        continue
                    ws[j_w] = eid
                    j_w += 1
                    i_w += 1
                    if fv == 0:
                        confl_entry = eid
                        while i_w < wlen:
                            ws[j_w] = ws[i_w]
                            j_w += 1
                            i_w += 1
                        break
                    v = first >> 1
                    assigns[v] = 1 - (first & 1)
                    reason_entry[v] = eid
                    trail.append(first)
                del ws[j_w:]

            if contra_lit is not None:
                hints = [HintStep(kind="contra", lit=contra_lit)]
            elif confl_entry is not None:
                # Backward cone-of-influence pruning on `trail`
                needed_vars: set[int] = {lit >> 1 for lit in clauses_db[confl_entry][0]}
                used_trail_indices: list[int] = []
                for t_idx in range(len(trail) - 1, -1, -1):
                    tlit = trail[t_idx]
                    tv = tlit >> 1
                    if tv in needed_vars:
                        r_eid = reason_entry[tv]
                        if r_eid != -1:
                            used_trail_indices.append(t_idx)
                            for rl in clauses_db[r_eid][0]:
                                needed_vars.add(rl >> 1)
                used_trail_indices.reverse()
                hints = [
                    HintStep(
                        kind="unit",
                        cid=lean_cid(reason_entry[trail[t_idx] >> 1], derived_count),
                        lit=_enc_to_dimacs(trail[t_idx]),
                        abs_id=perm_cid(reason_entry[trail[t_idx] >> 1]),
                    )
                    for t_idx in used_trail_indices
                ]
                hints.append(
                    HintStep(
                        kind="conflict",
                        cid=lean_cid(confl_entry, derived_count),
                        abs_id=perm_cid(confl_entry),
                    )
                )
            else:
                # Unwind before raising
                for tlit in trail:
                    v = tlit >> 1
                    assigns[v] = -1
                    reason_entry[v] = -1
                raise LeanWitnessBridgeError(f"RUP step {step_idx} failed BCP conflict derivation")

            # Always unwind trail completely so each step is self-contained for Lean kernel replay
            for tlit in trail:
                v = tlit >> 1
                assigns[v] = -1
                reason_entry[v] = -1

        hinted_steps.append((step_dimacs, hints))
        if not norm_step:
            derived_empty = True
            if not is_last:
                raise LeanWitnessBridgeError(f"Trailing proof clauses after empty clause at step {step_idx}")
            break
        register_clause(norm_step, True, derived_count)
        derived_count += 1

    if not derived_empty:
        raise LeanWitnessBridgeError("RUP proof did not derive the empty clause []")

    if not _verify_hints_python_mirror(formula_clauses, hinted_steps):
        raise LeanWitnessBridgeError("Internal error: extracted Lean UPHint trace failed Python mirror check")

    return hinted_steps


def _render_rup_theorem_block(
    theorem_name: str,
    n_vars: int,
    formula_clauses: Sequence[Sequence[int]],
    proof_clauses: Sequence[Sequence[int]],
    *,
    doc_comment: str = "",
) -> tuple[str, dict[str, Any]]:
    _validate_ident(theorem_name, "theorem_name")
    hinted_steps = extract_rup_hints(n_vars, formula_clauses, proof_clauses)
    total_hints = sum(len(hs) for _, hs in hinted_steps)

    lines: list[str] = []
    if doc_comment:
        lines.append(f"/-- {doc_comment} -/")
    lines.append(f"def {theorem_name}_formula : CNF := [")
    for idx, cl in enumerate(formula_clauses):
        comma = "," if idx + 1 < len(formula_clauses) else ""
        lines.append(f"  {_lean_clause(cl)}{comma}")
    lines.append("]")
    lines.append("")
    lines.append(f"def {theorem_name}_steps : List (Clause × List UPHint) := [")
    for idx, (cl, hs) in enumerate(hinted_steps):
        comma = "," if idx + 1 < len(hinted_steps) else ""
        hs_str = "[" + ", ".join(_lean_hint(h) for h in hs) + "]"
        lines.append(f"  ({_lean_clause(cl)}, {hs_str}){comma}")
    lines.append("]")
    lines.append("")
    lines.append(f"theorem {theorem_name} : ¬ Satisfiable {theorem_name}_formula :=")
    lines.append(f"  checkHintedRUP_unsat_sound (F := {theorem_name}_formula) (steps := {theorem_name}_steps) rfl")

    meta = {
        "theorem_name": theorem_name,
        "mode": "list",
        "n_vars": n_vars,
        "formula_clauses": len(formula_clauses),
        "proof_steps": len(hinted_steps),
        "total_up_hints": total_hints,
    }
    return "\n".join(lines), meta


def _render_tree_rup_theorem_block(
    theorem_name: str,
    n_vars: int,
    formula_clauses: Sequence[Sequence[int]],
    proof_clauses: Sequence[Sequence[int]],
    *,
    doc_comment: str = "",
) -> tuple[str, dict[str, Any]]:
    """Render an `O(log |F| + log V + log |P|)`-depth binary-trie RUP UNSAT theorem."""
    _validate_ident(theorem_name, "theorem_name")
    hinted_steps = extract_rup_hints(n_vars, formula_clauses, proof_clauses)
    total_hints = sum(len(hs) for _, hs in hinted_steps)
    fuel = max(1, (max(1, n_vars) - 1).bit_length())
    tree_expr = _render_clause_tree_from_clauses(formula_clauses)
    steps_expr = _render_balanced_step_tree(len(formula_clauses), hinted_steps)

    lines: list[str] = []
    if doc_comment:
        lines.append(f"/-- {doc_comment} -/")
    lines.append(f"def {theorem_name}_tree : ClauseTree :=")
    lines.append(f"  {tree_expr}")
    lines.append("")
    lines.append(f"def {theorem_name}_steps : StepTree :=")
    lines.append(f"  {steps_expr}")
    lines.append("")
    lines.append(f"theorem {theorem_name} : ¬ Satisfiable {theorem_name}_tree.toCNF :=")
    lines.append(
        f"  checkTreeRUP_unsat_sound (fuel := {fuel}) (T0 := {theorem_name}_tree) "
        f"(steps := {theorem_name}_steps) rfl"
    )

    meta = {
        "theorem_name": theorem_name,
        "mode": "tree",
        "assign_fuel": fuel,
        "n_vars": n_vars,
        "formula_clauses": len(formula_clauses),
        "proof_steps": len(hinted_steps),
        "total_up_hints": total_hints,
    }
    return "\n".join(lines), meta


def _render_modular_theorem_block(
    theorem_name: str,
    machine: GeneralizedCollatzMachine,
    modulus: int,
    entry_step: int,
    invariant_residues: Sequence[int],
    *,
    doc_comment: str = "",
) -> tuple[str, dict[str, Any]]:
    _validate_ident(theorem_name, "theorem_name")
    if not verify_modular_non_halting_certificate(machine, modulus, entry_step, invariant_residues):
        raise LeanWitnessBridgeError(
            f"Modular certificate for {machine.name!r} failed independent verification before Lean emission"
        )
    inv_sorted = sorted({int(r) for r in invariant_residues})
    rules_lean = []
    for r in machine.rules:
        halt_str = "true" if r.is_halt else "false"
        rules_lean.append(
            f"    {{ mul := {_lean_int(r.mul)}, add := {_lean_int(r.add)}, "
            f"deltaB := {_lean_int(r.delta_b)}, isHalt := {halt_str} }}"
        )
    inv_str = "[" + ", ".join(_lean_int(r) for r in inv_sorted) + "]"

    lines: list[str] = []
    if doc_comment:
        lines.append(f"/-- {doc_comment} -/")
    lines.append(f"def {theorem_name}_machine : FiniteModMachine := {{")
    lines.append(f"  divisor := {machine.divisor},")
    lines.append("  rules := [")
    lines.append(",\n".join(rules_lean))
    lines.append("  ]")
    lines.append("}")
    lines.append("")
    lines.append(f"def {theorem_name}_inv : List Int := {inv_str}")
    lines.append("")
    lines.append(f"theorem {theorem_name} :")
    lines.append("    ∀ n : Nat,")
    lines.append(
        f"      let st := fmIterState {theorem_name}_machine n ({_lean_int(machine.a0)}, {_lean_int(machine.b0)})"
    )
    lines.append(f"      fmIsHalt {theorem_name}_machine st.1 = false ∧ 0 ≤ st.2 :=")
    lines.append(
        f"  checkModNonHaltingCert_sound {theorem_name}_machine {modulus} "
        f"{_lean_int(machine.a0)} {_lean_int(machine.b0)} {entry_step} {theorem_name}_inv rfl"
    )

    meta = {
        "theorem_name": theorem_name,
        "machine_name": machine.name,
        "divisor": machine.divisor,
        "modulus": modulus,
        "entry_step": entry_step,
        "invariant_size": len(inv_sorted),
    }
    return "\n".join(lines), meta


def emit_lean_rup_unsat_module(
    theorem_name: str,
    n_vars: int,
    formula_clauses: Sequence[Sequence[int]],
    proof_clauses: Sequence[Sequence[int]],
    *,
    namespace: str = "VLMath.GeneratedWitness",
    include_print_axioms: bool = True,
    doc_comment: str = "",
    mode: str = "auto",
) -> tuple[str, dict[str, Any]]:
    """Emit a standalone Lean 4 module certifying `¬ Satisfiable formula` from a RUP proof.

    `mode`:
    - `"list"`: uses linear `checkHintedRUP_unsat_sound` (`F : CNF`)
    - `"tree"`: uses `O(log |F| + log V + log |P|)`-depth `checkTreeRUP_unsat_sound` (`T0.toCNF`)
    - `"auto"` (default): selects `"tree"` when `len(formula_clauses) + len(proof_clauses) > 128`
      to stay well below Lean 4's default `maxRecDepth` without hacks.
    """
    if mode not in ("auto", "list", "tree"):
        raise LeanWitnessBridgeError(f"Unsupported RUP Lean emission mode {mode!r}")
    use_tree = mode == "tree" or (mode == "auto" and (len(formula_clauses) + len(proof_clauses)) > 128)
    renderer = _render_tree_rup_theorem_block if use_tree else _render_rup_theorem_block
    block, meta = renderer(
        theorem_name, n_vars, formula_clauses, proof_clauses, doc_comment=doc_comment
    )
    parts = [
        "import VLMath.Core.Stage30WitnessBridge",
        "",
        f"namespace {namespace}",
        "open VLMath.Stage30ComputationSoundness",
        "open VLMath.Stage30WitnessBridge",
        "",
        block,
        "",
        f"end {namespace}",
    ]
    if include_print_axioms:
        parts.append(f"#print axioms {namespace}.{theorem_name}")
    src = "\n".join(parts) + "\n"
    meta["lean_source_sha256"] = hashlib.sha256(src.encode("utf-8")).hexdigest()
    meta["full_theorem_name"] = f"{namespace}.{theorem_name}"
    return src, meta


def emit_lean_tree_rup_unsat_module(
    theorem_name: str,
    n_vars: int,
    formula_clauses: Sequence[Sequence[int]],
    proof_clauses: Sequence[Sequence[int]],
    *,
    namespace: str = "VLMath.GeneratedWitness",
    include_print_axioms: bool = True,
    doc_comment: str = "",
) -> tuple[str, dict[str, Any]]:
    """Explicitly emit an `O(log N)`-depth binary-trie Lean 4 RUP UNSAT module."""
    return emit_lean_rup_unsat_module(
        theorem_name,
        n_vars,
        formula_clauses,
        proof_clauses,
        namespace=namespace,
        include_print_axioms=include_print_axioms,
        doc_comment=doc_comment,
        mode="tree",
    )


def emit_lean_modular_non_halting_module(
    theorem_name: str,
    machine: GeneralizedCollatzMachine,
    certificate: dict[str, Any],
    *,
    namespace: str = "VLMath.GeneratedWitness",
    include_print_axioms: bool = True,
    doc_comment: str = "",
) -> tuple[str, dict[str, Any]]:
    """Emit a standalone Lean 4 module certifying infinite non-halting from a modular certificate."""
    if certificate.get("verdict") != "PROVED_NON_HALTING":
        raise LeanWitnessBridgeError(
            f"Expected PROVED_NON_HALTING certificate, got {certificate.get('verdict')!r}"
        )
    modulus = int(certificate["modulus"])
    entry_step = int(certificate["entry_step"])
    inv_res = [int(r) for r in certificate["invariant_residues"]]

    block, meta = _render_modular_theorem_block(
        theorem_name, machine, modulus, entry_step, inv_res, doc_comment=doc_comment
    )
    parts = [
        "import VLMath.Core.Stage30WitnessBridge",
        "",
        f"namespace {namespace}",
        "open VLMath.Stage30ComputationSoundness",
        "open VLMath.Stage30WitnessBridge",
        "",
        block,
        "",
        f"end {namespace}",
    ]
    if include_print_axioms:
        parts.append(f"#print axioms {namespace}.{theorem_name}")
    src = "\n".join(parts) + "\n"
    meta["lean_source_sha256"] = hashlib.sha256(src.encode("utf-8")).hexdigest()
    meta["full_theorem_name"] = f"{namespace}.{theorem_name}"
    return src, meta


def emit_combined_lean_witness_module(
    *,
    rup_specs: Sequence[dict[str, Any]],
    modular_specs: Sequence[dict[str, Any]],
    namespace: str = "VLMath.Examples.Stage30WitnessCertificates",
    header_doc: str = "",
    include_print_axioms: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Emit a combined Lean 4 module containing multiple RUP UNSAT and modular non-halting theorems."""
    blocks: list[str] = []
    rup_metas: list[dict[str, Any]] = []
    mod_metas: list[dict[str, Any]] = []
    all_theorems: list[str] = []

    for spec in rup_specs:
        spec_mode = spec.get("mode", "auto")
        use_tree = spec_mode == "tree" or (
            spec_mode == "auto" and (len(spec["formula_clauses"]) + len(spec["proof_clauses"])) > 128
        )
        renderer = _render_tree_rup_theorem_block if use_tree else _render_rup_theorem_block
        blk, m = renderer(
            spec["theorem_name"],
            spec["n_vars"],
            spec["formula_clauses"],
            spec["proof_clauses"],
            doc_comment=spec.get("doc_comment", ""),
        )
        blocks.append(blk)
        rup_metas.append(m)
        all_theorems.append(spec["theorem_name"])

    for spec in modular_specs:
        cert = spec["certificate"]
        if cert.get("verdict") != "PROVED_NON_HALTING":
            raise LeanWitnessBridgeError(f"Spec {spec['theorem_name']!r} is not PROVED_NON_HALTING")
        blk, m = _render_modular_theorem_block(
            spec["theorem_name"],
            spec["machine"],
            int(cert["modulus"]),
            int(cert["entry_step"]),
            [int(r) for r in cert["invariant_residues"]],
            doc_comment=spec.get("doc_comment", ""),
        )
        blocks.append(blk)
        mod_metas.append(m)
        all_theorems.append(spec["theorem_name"])

    parts: list[str] = ["import VLMath.Core.Stage30WitnessBridge", ""]
    if header_doc:
        parts.append(f"/-!\n{header_doc}\n-/")
        parts.append("")
    parts.extend(
        [
            f"namespace {namespace}",
            "open VLMath.Stage30ComputationSoundness",
            "open VLMath.Stage30WitnessBridge",
            "",
            "\n\n".join(blocks),
            "",
            f"end {namespace}",
        ]
    )
    if include_print_axioms:
        for thm in all_theorems:
            parts.append(f"#print axioms {namespace}.{thm}")

    src = "\n".join(parts) + "\n"
    return src, {
        "namespace": namespace,
        "rup_theorems": rup_metas,
        "modular_theorems": mod_metas,
        "theorem_names": all_theorems,
        "lean_source_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
    }


def _strip_lean_comments(src: str) -> str:
    clean = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return "\n".join(re.sub(r"--.*$", "", ln) for ln in clean.splitlines())


def verify_lean_module_live(
    lean_source: str,
    *,
    vl_math_dir: Path = DEFAULT_VLMATH_DIR,
    expected_theorems: Sequence[str] = (),
    require_axioms_printed: bool = True,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Compile and kernel-check a Lean 4 source file live via `lake env lean` against `VL-Math`.

    Enforces:
    - Exit code `0`
    - Zero `axiom` declarations, `sorry`, `native_decide`, or `#eval` output spoofing in source
    - Zero `sorryAx` / `Lean.ofReduceBool` / `Lean.trustCompiler` / custom axioms in kernel output
    - When `require_axioms_printed=True` (default), at least one `#print axioms` trace must be
      emitted and every printed theorem must depend strictly on `ALLOWED_STANDARD_AXIOMS`.
    """
    t0 = time.perf_counter()
    if not vl_math_dir.is_dir():
        raise LeanWitnessBridgeError(f"VL-Math directory not found: {vl_math_dir}")

    src_sha256 = hashlib.sha256(lean_source.encode("utf-8")).hexdigest()
    stripped_src = _strip_lean_comments(lean_source)
    source_violations: list[str] = []
    if _AXIOM_DECL_RE.search(stripped_src):
        source_violations.append("axiom_declaration_forbidden")
    if _DISALLOWED_SOURCE_RE.search(stripped_src):
        source_violations.append("sorry_or_native_decide_forbidden")
    if _EVAL_SPOOF_RE.search(stripped_src):
        source_violations.append("eval_command_forbidden")

    with tempfile.TemporaryDirectory(prefix="vl_lean_witness_") as td:
        fp = Path(td) / "WitnessCheck.lean"
        fp.write_text(lean_source, encoding="utf-8")
        proc = subprocess.run(
            ["lake", "env", "lean", str(fp)],
            cwd=str(vl_math_dir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    combined = (proc.stdout + "\n" + proc.stderr).strip()

    axioms_by_theorem: dict[str, list[str]] = {}
    for m in _AXIOMS_LIST_RE.finditer(combined):
        thm = m.group(1).strip()
        raw_ax = m.group(2).strip()
        ax_list = [a.strip() for a in raw_ax.split(",") if a.strip()] if raw_ax else []
        axioms_by_theorem[thm] = ax_list
    for m in _AXIOMS_NONE_RE.finditer(combined):
        axioms_by_theorem[m.group(1).strip()] = []

    disallowed: dict[str, list[str]] = {}
    for thm, ax_list in axioms_by_theorem.items():
        bad = [a for a in ax_list if a not in ALLOWED_STANDARD_AXIOMS]
        if bad:
            disallowed[thm] = bad

    has_sorry_warn = "declaration uses 'sorry'" in combined or "sorryAx" in combined
    missing_expected = [t for t in expected_theorems if t not in axioms_by_theorem]
    axioms_present_ok = (not require_axioms_printed) or bool(axioms_by_theorem)
    verified = (
        proc.returncode == 0
        and not source_violations
        and not has_sorry_warn
        and not disallowed
        and not missing_expected
        and axioms_present_ok
    )
    return {
        "verified": verified,
        "returncode": int(proc.returncode),
        "axioms_by_theorem": axioms_by_theorem,
        "disallowed_axioms": disallowed,
        "missing_expected_theorems": missing_expected,
        "source_violations": source_violations,
        "has_sorry_warning": has_sorry_warn,
        "lean_source_sha256": src_sha256,
        "elapsed_ms": dt_ms,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _lean_balanced_lrat_tree(step_exprs: Sequence[str]) -> str:
    """Arrange LRAT step expressions into a balanced `LRATTree` of depth `O(log |steps|)`."""
    if not step_exprs:
        return "LRATTree.nil"
    if len(step_exprs) == 1:
        return f"(LRATTree.one {step_exprs[0]})"
    mid = len(step_exprs) // 2
    left = _lean_balanced_lrat_tree(step_exprs[:mid])
    right = _lean_balanced_lrat_tree(step_exprs[mid:])
    return f"(LRATTree.seq {left} {right})"


def emit_lean_lrat_tree_unsat_block(
    *,
    def_prefix: str,
    theorem_name: str,
    clauses: Sequence[Sequence[int]],
    lrat_steps: Sequence[tuple[int, Sequence[int], Sequence[int]]],
    doc_comment: str = "",
) -> tuple[str, dict[str, Any]]:
    """Emit a pure-kernel `rfl` Lean 4 proof block via `VLMath.Phase2Discovery.checkLRATTree_unsat_sound`.

    Each entry of `lrat_steps` is `(clause_id_1based, clause_dimacs_lits, hint_ids_1based)`.
    IDs `1..len(clauses)` correspond to original formula clauses (`BinIdx` addresses `0..len(clauses)-1`).
    """
    _validate_ident(def_prefix, "def_prefix")
    _validate_ident(theorem_name, "theorem_name")
    if not lrat_steps:
        raise LeanWitnessBridgeError("LRAT proof must contain at least one step")
    max_var = 0
    for cl in clauses:
        for lit in cl:
            if type(lit) is not int or lit == 0:
                raise LeanWitnessBridgeError(f"Invalid DIMACS formula literal {lit!r}")
            max_var = max(max_var, abs(lit))
    flat_lrat: list[int] = []
    for cid_1, cl, hints_1 in lrat_steps:
        if type(cid_1) is not int or cid_1 <= 0:
            raise LeanWitnessBridgeError(f"LRAT clause_id must be positive int, got {cid_1!r}")
        flat_lrat.append(cid_1)
        for lit in cl:
            if type(lit) is not int or lit == 0:
                raise LeanWitnessBridgeError(f"Invalid DIMACS LRAT literal {lit!r}")
            max_var = max(max_var, abs(lit))
            flat_lrat.append(lit)
        flat_lrat.append(0)
        for h in hints_1:
            if type(h) is not int or h <= 0:
                raise LeanWitnessBridgeError(f"LRAT hint_id must be positive int, got {h!r}")
            flat_lrat.append(h)
        flat_lrat.append(0)

    from vl.rup_proof import verify_lrat_python

    lrat_check = verify_lrat_python(max_var, clauses, flat_lrat)
    if not lrat_check.get("valid", False):
        raise LeanWitnessBridgeError(
            f"LRAT witness failed pre-emission verification: {lrat_check.get('error', 'invalid')}"
        )

    fuel = max(1, (max(max_var, 1)).bit_length())

    tree_expr = _render_clause_tree_from_clauses(clauses)
    step_exprs: list[str] = []
    total_hints = 0
    for cid_1, cl, hints_1 in lrat_steps:
        total_hints += len(hints_1)
        hints_str = "[" + ", ".join(_lean_bin_idx(h - 1) for h in hints_1) + "]"
        step_exprs.append(
            f"⟨{_lean_bin_idx(cid_1 - 1)}, {_lean_clause(cl)}, {hints_str}⟩"
        )

    lrat_tree_expr = _lean_balanced_lrat_tree(step_exprs)
    lines: list[str] = []
    if doc_comment:
        lines.append(f"/-- {doc_comment} -/")
    lines.extend(
        [
            f"def {def_prefix}Tree : ClauseTree :=",
            f"  {tree_expr}",
            "",
            f"def {def_prefix}Steps : LRATTree :=",
            f"  {lrat_tree_expr}",
            "",
            f"theorem {theorem_name} : ¬ Satisfiable {def_prefix}Tree.toCNF :=",
            (f"  checkLRATTree_unsat_sound (fuel := {fuel}) (T := {def_prefix}Tree)"
            f" (steps := {def_prefix}Steps) rfl"),
        ]
    )
    return "\n".join(lines), {
        "theorem_name": theorem_name,
        "clause_count": len(clauses),
        "lrat_step_count": len(lrat_steps),
        "total_hints": total_hints,
        "fuel": fuel,
    }


def _emit_general_tm_lean_def(def_name: str, tm: GeneralTM) -> str:
    """Emit a pure-core `VLMath.Phase2Discovery.GeneralTM` Lean 4 definition."""
    _validate_ident(def_name, "def_name")
    arms: list[str] = []
    for s in range(tm.num_states):
        for a in range(tm.num_syms):
            tr = tm.table[(s, a)]
            if tr is None:
                arms.append(f"    | {s}, {a} => none")
            else:
                d_str = ".R" if tr.move == 1 else ".L"
                arms.append(f"    | {s}, {a} => some ⟨{tr.write}, {d_str}, {tr.next_state}⟩")
    arms.append("    | _, _ => none")
    return "\n".join(
        [
            f"def {def_name} : GeneralTM where",
            f"  numStates := {tm.num_states}",
            f"  numSyms := {tm.num_syms}",
            "  delta := fun q a =>",
            "    match q, a with",
            *arms,
        ]
    )


def emit_lean_ctl_non_halting_block(
    *,
    def_prefix: str,
    theorem_name: str,
    tm: GeneralTM,
    cert: CTLCertificate,
    doc_comment: str = "",
) -> tuple[str, dict[str, Any]]:
    """Emit a pure-kernel `rfl` Lean 4 non-halting proof block via `checkCTLCert_non_halting_sound`."""
    _validate_ident(def_prefix, "def_prefix")
    _validate_ident(theorem_name, "theorem_name")
    if not verify_ctl_certificate(tm, cert):
        raise LeanWitnessBridgeError(f"CTLCertificate failed pre-emission verification for {tm.name}")

    def _emit_delta(rows: Sequence[Sequence[int]]) -> str:
        arms: list[str] = []
        for s_idx, row in enumerate(rows):
            for a_idx, nxt in enumerate(row):
                arms.append(f"      | {s_idx}, {a_idx} => {nxt}")
        arms.append("      | _, _ => 0")
        return "\n".join(arms)

    inv_arms = [f"      | {sl}, {q}, {sr} => true" for sl, q, sr in cert.invariant_triples]
    inv_arms.append("      | _, _, _ => false")

    lines: list[str] = []
    if doc_comment:
        lines.append(f"/-- {doc_comment} -/")
    lines.extend(
        [
            _emit_general_tm_lean_def(f"{def_prefix}TM", tm),
            "",
            f"def {def_prefix}Cert : CTLCert where",
            f"  numL := {cert.num_l}",
            f"  initL := {cert.init_l}",
            "  deltaL := fun s a =>",
            "    match s, a with",
            _emit_delta(cert.delta_l),
            f"  numR := {cert.num_r}",
            f"  initR := {cert.init_r}",
            "  deltaR := fun s a =>",
            "    match s, a with",
            _emit_delta(cert.delta_r),
            "  inv := fun sL q sR =>",
            "    match sL, q, sR with",
            *inv_arms,
            f"  entryStep := {cert.entry_step}",
            "",
            f"theorem {theorem_name} : ∀ t : Nat, tmRun {def_prefix}TM t ≠ none :=",
            f"  checkCTLCert_non_halting_sound {def_prefix}TM {def_prefix}Cert rfl",
        ]
    )
    return "\n".join(lines), {
        "theorem_name": theorem_name,
        "regime": cert.regime,
        "num_l": cert.num_l,
        "num_r": cert.num_r,
        "invariant_size": len(cert.invariant_triples),
        "entry_step": cert.entry_step,
    }


def emit_lean_translated_cycler_non_halting_block(
    *,
    def_prefix: str,
    theorem_name: str,
    tm: GeneralTM,
    cert: TranslatedCyclerCertificate,
    doc_comment: str = "",
) -> tuple[str, dict[str, Any]]:
    """Emit a pure-kernel `rfl` Lean 4 non-halting proof block via `checkTranslatedCyclerCert_non_halting_sound`."""
    _validate_ident(def_prefix, "def_prefix")
    _validate_ident(theorem_name, "theorem_name")
    if not verify_translated_cycler_certificate(tm, cert):
        raise LeanWitnessBridgeError(
            f"TranslatedCyclerCertificate failed pre-emission verification for {tm.name}"
        )

    def _nat_list(xs: Sequence[int]) -> str:
        return "[" + ", ".join(str(int(x)) for x in xs) + "]"

    lines: list[str] = []
    if doc_comment:
        lines.append(f"/-- {doc_comment} -/")
    lines.extend(
        [
            _emit_general_tm_lean_def(f"{def_prefix}TM", tm),
            "",
            f"def {def_prefix}Cert : TranslatedCyclerCert where",
            f"  entryStep := {cert.entry_step}",
            f"  period := {cert.period}",
            f"  winLeft := {_nat_list(cert.win_left)}",
            f"  tailLeft := {_nat_list(cert.tail_left)}",
            f"  state := {cert.state}",
            f"  rightTape := {_nat_list(cert.right_tape)}",
            f"  deltaLeft := {_nat_list(cert.delta_left)}",
            "",
            f"theorem {theorem_name} : ∀ t : Nat, tmRun {def_prefix}TM t ≠ none :=",
            f"  checkTranslatedCyclerCert_non_halting_sound {def_prefix}TM {def_prefix}Cert rfl",
        ]
    )
    return "\n".join(lines), {
        "theorem_name": theorem_name,
        "entry_step": cert.entry_step,
        "period": cert.period,
        "delta_len": len(cert.delta_left),
    }


def emit_lean_dmono_lower_block(
    *,
    def_prefix: str,
    theorem_name: str,
    n: int,
    parity: int,
    points: Sequence[tuple[int, int]],
    doc_comment: str = "",
) -> tuple[str, dict[str, Any]]:
    """Emit a pure-kernel `rfl` Lean 4 primal lower-bound proof block (`ValidDMonoSet n parity pts`)."""
    _validate_ident(def_prefix, "def_prefix")
    _validate_ident(theorem_name, "theorem_name")
    if type(n) is not int or n <= 0:
        raise LeanWitnessBridgeError(f"D_mono board size n must be positive int, got {n!r}")
    if type(parity) is not int or parity not in (0, 1):
        raise LeanWitnessBridgeError(f"D_mono parity must be 0 or 1, got {parity!r}")
    seen: set[tuple[int, int]] = set()
    clean_pts: list[tuple[int, int]] = []
    for pt in points:
        if len(pt) != 2 or type(pt[0]) is not int or type(pt[1]) is not int:
            raise LeanWitnessBridgeError(f"Invalid D_mono point {pt!r}")
        x, y = pt
        if not (0 <= x < n and 0 <= y < n):
            raise LeanWitnessBridgeError(f"D_mono point {(x, y)} out of bounds for n={n}")
        if (x + y) % 2 != parity:
            raise LeanWitnessBridgeError(f"D_mono point {(x, y)} has wrong parity for parity={parity}")
        if (x, y) in seen:
            raise LeanWitnessBridgeError(f"Duplicate D_mono point {(x, y)}")
        seen.add((x, y))
        clean_pts.append((x, y))
    m_pts = len(clean_pts)
    for i in range(m_pts):
        x1, y1 = clean_pts[i]
        for j in range(i + 1, m_pts):
            dx12, dy12 = clean_pts[j][0] - x1, clean_pts[j][1] - y1
            for k in range(j + 1, m_pts):
                if dx12 * (clean_pts[k][1] - y1) == dy12 * (clean_pts[k][0] - x1):
                    raise LeanWitnessBridgeError(
                        f"Collinear triple detected pre-emission: {clean_pts[i]}, {clean_pts[j]}, {clean_pts[k]}"
                    )

    pts_str = "[" + ", ".join(f"({x}, {y})" for x, y in clean_pts) + "]"
    lines: list[str] = []
    if doc_comment:
        lines.append(f"/-- {doc_comment} -/")
    lines.extend(
        [
            f"def {def_prefix}Pts : List GridPt :=",
            f"  {pts_str}",
            "",
            f"theorem {theorem_name} : ValidDMonoSet {n} {parity} {def_prefix}Pts ∧ {def_prefix}Pts.length = {m_pts} :=",
            f"  ⟨checkDMonoLowerCert_sound {n} {parity} {def_prefix}Pts rfl, rfl⟩",
        ]
    )
    return "\n".join(lines), {
        "theorem_name": theorem_name,
        "n": n,
        "parity": parity,
        "lower_bound": m_pts,
    }


def _line_abc_to_dir_intercept(a: int, b: int, c: int) -> tuple[int, int]:
    """Map canonical 4-direction line `a*x + b*y == c` to Lean `DualLine (dir, intercept)`."""
    if a == 0 and b == 1:
        return 0, c
    if a == 1 and b == 0:
        return 1, c
    if a == 1 and b == -1:
        return 2, c
    if a == 1 and b == 1:
        return 3, c
    raise LeanWitnessBridgeError(
        f"DualLine in Phase2DiscoveryDefs supports 4 cardinal/diagonal directions, got {(a, b, c)}"
    )


def emit_lean_dmono_upper_block(
    *,
    def_prefix: str,
    theorem_name: str,
    n: int,
    parity: int,
    scale: int,
    lines_abcw: Sequence[tuple[int, int, int, int]],
    doc_comment: str = "",
) -> tuple[str, dict[str, Any]]:
    """Emit a pure-kernel `rfl` Lean 4 whole-number dual upper-bound proof block via `checkDMonoUpperCert_sound`."""
    _validate_ident(def_prefix, "def_prefix")
    _validate_ident(theorem_name, "theorem_name")
    if type(n) is not int or n <= 0:
        raise LeanWitnessBridgeError(f"D_mono board size n must be positive int, got {n!r}")
    if type(parity) is not int or parity not in (0, 1):
        raise LeanWitnessBridgeError(f"D_mono parity must be 0 or 1, got {parity!r}")
    if type(scale) is not int or scale <= 0:
        raise LeanWitnessBridgeError(f"Dual scale must be positive int, got {scale!r}")

    dl_exprs: list[str] = []
    parsed_lines: list[tuple[int, int, int, int]] = []
    total_w = 0
    for row in lines_abcw:
        if len(row) != 4 or any(type(v) is not int for v in row):
            raise LeanWitnessBridgeError(f"Invalid DualLine tuple {row!r}")
        a, b, c, w = row
        if w < 0:
            raise LeanWitnessBridgeError(f"Dual weight must be non-negative, got {w}")
        d, intercept = _line_abc_to_dir_intercept(a, b, c)
        ic_str = f"({intercept} : Int)" if intercept < 0 else str(intercept)
        dl_exprs.append(f"⟨{d}, {ic_str}, {w}⟩")
        parsed_lines.append((a, b, c, w))
        total_w += w

    # Fail-closed exact integer coverage check across every point in B_{n, parity}
    for x in range(n):
        for y in range(n):
            if (x + y) % 2 != parity:
                continue
            cov = sum(w for a, b, c, w in parsed_lines if a * x + b * y == c)
            if cov < scale:
                raise LeanWitnessBridgeError(
                    f"Dual cover under-covered at {(x, y)}: cov={cov} < scale={scale}"
                )

    ub = (2 * total_w) // scale

    lines_out: list[str] = []
    if doc_comment:
        lines_out.append(f"/-- {doc_comment} -/")
    lines_out.extend(
        [
            f"def {def_prefix}Lines : List DualLine :=",
            "  [" + ", ".join(dl_exprs) + "]",
            "",
            f"theorem {theorem_name} : ∀ pts : List GridPt, ValidDMonoSet {n} {parity} pts → pts.length ≤ {ub} :=",
            f"  checkDMonoUpperCert_sound {n} {parity} {scale} {def_prefix}Lines rfl",
        ]
    )
    return "\n".join(lines_out), {
        "theorem_name": theorem_name,
        "n": n,
        "parity": parity,
        "scale": scale,
        "line_count": len(lines_abcw),
        "total_weight": total_w,
        "upper_bound": ub,
    }


__all__ = [
    "ALLOWED_STANDARD_AXIOMS",
    "DEFAULT_VLMATH_DIR",
    "HintStep",
    "LeanWitnessBridgeError",
    "emit_combined_lean_witness_module",
    "emit_lean_ctl_non_halting_block",
    "emit_lean_dmono_lower_block",
    "emit_lean_dmono_upper_block",
    "emit_lean_lrat_tree_unsat_block",
    "emit_lean_modular_non_halting_module",
    "emit_lean_rup_unsat_module",
    "emit_lean_translated_cycler_non_halting_block",
    "emit_lean_tree_rup_unsat_module",
    "extract_rup_hints",
    "verify_lean_module_live",
]
