//! Zero-dependency native Rust 2-Watched-Literal CDCL SAT Solver with Live RUP Proof Logging
//! and Independent 2-Watched-Literal RUP Proof Verifier & Backward Core Trimmer.
//!
//! Mathematical Guarantees (formally mirrored in `VLMath.Core.Stage30ComputationSoundness`):
//! - Every learned 1-UIP clause `C` emitted on `UNSAT` satisfies Reverse Unit Propagation (RUP):
//!   `UP(F ∪ {C_1, ..., C_{i-1}} ∪ {¬l : l ∈ C}) ⊢ ⊥`, hence `F ⊨ C`.
//! - By induction, a valid RUP proof terminating in the empty clause `[]` certifies `¬Satisfiable(F)`.
//! - Backward antecedent cone-of-influence trimming extracts a self-contained minimal RUP core
//!   (`core_formula_clauses`, `trimmed_proof`) that independently re-verifies with zero solver trust.

use core::slice;

const UNDEF: i8 = -1;
const FALSE_V: i8 = 0;
const TRUE_V: i8 = 1;
const NO_REASON: u32 = u32::MAX;

#[inline]
fn lit_var(lit: u32) -> usize {
    (lit >> 1) as usize
}

#[inline]
fn lit_neg(lit: u32) -> u32 {
    lit ^ 1
}

#[inline]
fn lit_sign(lit: u32) -> i8 {
    if (lit & 1) == 0 { TRUE_V } else { FALSE_V }
}

#[inline]
fn dimacs_to_lit(d: i32, n_vars: u32) -> Option<u32> {
    if d == 0 || d == i32::MIN {
        return None;
    }
    let v = d.unsigned_abs();
    if v == 0 || v > n_vars {
        return None;
    }
    let idx = v - 1;
    Some((idx << 1) | if d < 0 { 1 } else { 0 })
}

#[inline]
fn lit_to_dimacs(lit: u32) -> i32 {
    let v = ((lit >> 1) + 1) as i32;
    if (lit & 1) == 0 { v } else { -v }
}

fn parse_dimacs_stream(n_vars: u32, stream: &[i32]) -> Result<Vec<Vec<u32>>, i32> {
    let mut clauses: Vec<Vec<u32>> = Vec::new();
    let mut cur: Vec<u32> = Vec::new();
    for &tok in stream {
        if tok == 0 {
            clauses.push(core::mem::take(&mut cur));
        } else {
            let Some(lit) = dimacs_to_lit(tok, n_vars) else {
                return Err(-2);
            };
            cur.push(lit);
        }
    }
    if !cur.is_empty() {
        return Err(-2);
    }
    Ok(clauses)
}

/// Normalize a clause: sort & deduplicate literals, returning `None` if tautological (`x ∨ ¬x`).
fn normalize_clause(raw: &[u32]) -> Option<Vec<u32>> {
    if raw.is_empty() {
        return Some(Vec::new());
    }
    let mut lits = raw.to_vec();
    lits.sort_unstable();
    lits.dedup();
    for i in 0..lits.len() {
        if i + 1 < lits.len() && (lits[i] ^ 1) == lits[i + 1] {
            return None;
        }
    }
    Some(lits)
}

/// Binary max-heap keyed by VSIDS activity score (`f64`).
struct VarHeap {
    heap: Vec<usize>,
    pos: Vec<usize>,
}

const NOT_IN_HEAP: usize = usize::MAX;

impl VarHeap {
    fn new(n_vars: usize) -> Self {
        let mut heap = Vec::with_capacity(n_vars);
        let mut pos = Vec::with_capacity(n_vars);
        for v in 0..n_vars {
            heap.push(v);
            pos.push(v);
        }
        Self { heap, pos }
    }

    fn contains(&self, v: usize) -> bool {
        self.pos[v] != NOT_IN_HEAP
    }

    fn sift_up(&mut self, mut i: usize, act: &[f64]) {
        let v = self.heap[i];
        let av = act[v];
        while i > 0 {
            let p = (i - 1) >> 1;
            let pv = self.heap[p];
            if av > act[pv] || (av == act[pv] && v < pv) {
                self.heap[i] = pv;
                self.pos[pv] = i;
                i = p;
            } else {
                break;
            }
        }
        self.heap[i] = v;
        self.pos[v] = i;
    }

    fn sift_down(&mut self, mut i: usize, act: &[f64]) {
        let n = self.heap.len();
        let v = self.heap[i];
        let av = act[v];
        loop {
            let l = (i << 1) + 1;
            if l >= n {
                break;
            }
            let r = l + 1;
            let best = if r < n
                && (act[self.heap[r]] > act[self.heap[l]]
                    || (act[self.heap[r]] == act[self.heap[l]] && self.heap[r] < self.heap[l]))
            {
                r
            } else {
                l
            };
            let bv = self.heap[best];
            if act[bv] > av || (act[bv] == av && bv < v) {
                self.heap[i] = bv;
                self.pos[bv] = i;
                i = best;
            } else {
                break;
            }
        }
        self.heap[i] = v;
        self.pos[v] = i;
    }

    fn insert(&mut self, v: usize, act: &[f64]) {
        if !self.contains(v) {
            let idx = self.heap.len();
            self.heap.push(v);
            self.pos[v] = idx;
            self.sift_up(idx, act);
        }
    }

    fn increase(&mut self, v: usize, act: &[f64]) {
        if self.contains(v) {
            let idx = self.pos[v];
            self.sift_up(idx, act);
        }
    }

    fn pop_max(&mut self, act: &[f64]) -> Option<usize> {
        let top = *self.heap.first()?;
        self.pos[top] = NOT_IN_HEAP;
        let last = self.heap.pop().unwrap();
        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.pos[last] = 0;
            self.sift_down(0, act);
        }
        Some(top)
    }
}

struct Clause {
    lits: Vec<u32>,
    learnt: bool,
    lbd: u32,
    deleted: bool,
}

#[derive(Clone, Copy)]
struct Watch {
    blocker: u32,
    cid: u32,
}

fn luby(mut i: u64) -> u64 {
    let mut size: u64 = 1;
    let mut seq: u64 = 0;
    while size < i + 1 {
        seq += 1;
        size = 2 * size + 1;
    }
    while size - 1 != i {
        size = (size - 1) >> 1;
        seq -= 1;
        i %= size;
    }
    1u64 << seq
}

pub struct CdclSolveResult {
    /// `1` = SAT, `0` = UNSAT, `2` = UNKNOWN
    pub status: i32,
    pub model: Vec<i8>,
    /// Flat 0-terminated DIMACS RUP proof stream (non-empty iff `status == 0`).
    pub rup_proof: Vec<i32>,
    pub conflicts: u64,
    pub propagations: u64,
}

pub fn cdcl_solve_with_rup(
    n_vars_u32: u32,
    formula_stream: &[i32],
    max_conflicts: u64,
) -> Result<CdclSolveResult, i32> {
    if n_vars_u32 > (i32::MAX as u32) {
        return Err(-2);
    }
    let raw_clauses = parse_dimacs_stream(n_vars_u32, formula_stream)?;
    let n_vars = n_vars_u32 as usize;

    let mut clauses: Vec<Clause> = Vec::with_capacity(raw_clauses.len() + 256);
    let mut watches: Vec<Vec<Watch>> = vec![Vec::new(); 2 * n_vars];
    let mut assigns: Vec<i8> = vec![UNDEF; n_vars];
    let mut phase: Vec<i8> = vec![FALSE_V; n_vars];
    let mut level: Vec<u32> = vec![0; n_vars];
    let mut reason: Vec<u32> = vec![NO_REASON; n_vars];
    let mut trail: Vec<u32> = Vec::with_capacity(n_vars);
    let mut trail_lim: Vec<usize> = Vec::new();
    let mut qhead: usize = 0;

    let mut act: Vec<f64> = vec![0.0; n_vars];
    let mut var_inc: f64 = 1.0;
    let var_decay: f64 = 0.95;
    let mut heap = VarHeap::new(n_vars);

    let mut seen: Vec<bool> = vec![false; n_vars];
    let mut lbd_mark: Vec<u32> = vec![0; n_vars + 2];
    let mut lbd_stamp: u32 = 0;

    let mut proof_log: Vec<i32> = Vec::new();
    let mut conflicts: u64 = 0;
    let mut propagations: u64 = 0;

    let lit_val = |assigns: &[i8], lit: u32| -> i8 {
        let v = assigns[lit_var(lit)];
        if v == UNDEF {
            UNDEF
        } else if v == lit_sign(lit) {
            TRUE_V
        } else {
            FALSE_V
        }
    };

    // Ingest formula clauses
    for raw in &raw_clauses {
        let Some(lits) = normalize_clause(raw) else {
            continue;
        };
        if lits.is_empty() {
            proof_log.push(0);
            return Ok(CdclSolveResult {
                status: 0,
                model: Vec::new(),
                rup_proof: proof_log,
                conflicts: 0,
                propagations: 0,
            });
        }
        if lits.len() == 1 {
            let l = lits[0];
            let lv = lit_val(&assigns, l);
            if lv == FALSE_V {
                proof_log.push(0);
                return Ok(CdclSolveResult {
                    status: 0,
                    model: Vec::new(),
                    rup_proof: proof_log,
                    conflicts: 0,
                    propagations: 0,
                });
            }
            if lv == UNDEF {
                let v = lit_var(l);
                assigns[v] = lit_sign(l);
                phase[v] = assigns[v];
                level[v] = 0;
                reason[v] = NO_REASON;
                trail.push(l);
            }
            continue;
        }
        let cid = clauses.len() as u32;
        let l0 = lits[0];
        let l1 = lits[1];
        clauses.push(Clause {
            lits,
            learnt: false,
            lbd: 0,
            deleted: false,
        });
        watches[lit_neg(l0) as usize].push(Watch { blocker: l1, cid });
        watches[lit_neg(l1) as usize].push(Watch { blocker: l0, cid });
    }

    let propagate = |clauses: &mut [Clause],
                     watches: &mut [Vec<Watch>],
                     assigns: &mut [i8],
                     phase: &mut [i8],
                     level: &mut [u32],
                     reason: &mut [u32],
                     trail: &mut Vec<u32>,
                     qhead: &mut usize,
                     cur_level: u32,
                     propagations: &mut u64|
     -> Option<u32> {
        while *qhead < trail.len() {
            let p = trail[*qhead];
            *qhead += 1;
            *propagations += 1;

            let p_idx = p as usize;
            let false_lit = lit_neg(p);
            let mut i = 0usize;
            let mut j = 0usize;
            let mut confl: Option<u32> = None;

            // Take watch list out to avoid aliasing while mutating other watch lists.
            let mut ws = core::mem::take(&mut watches[p_idx]);
            let wlen = ws.len();
            while i < wlen {
                let w = ws[i];
                let cid = w.cid;
                let cl = &mut clauses[cid as usize];
                if cl.deleted {
                    i += 1;
                    continue;
                }
                if lit_val(assigns, w.blocker) == TRUE_V {
                    ws[j] = w;
                    j += 1;
                    i += 1;
                    continue;
                }
                if cl.lits[0] == false_lit {
                    cl.lits.swap(0, 1);
                }
                let first = cl.lits[0];
                let new_w = Watch { blocker: first, cid };
                if lit_val(assigns, first) == TRUE_V {
                    ws[j] = new_w;
                    j += 1;
                    i += 1;
                    continue;
                }
                let mut found = false;
                for k in 2..cl.lits.len() {
                    if lit_val(assigns, cl.lits[k]) != FALSE_V {
                        cl.lits.swap(1, k);
                        let new_watch_lit = cl.lits[1];
                        watches[lit_neg(new_watch_lit) as usize].push(new_w);
                        found = true;
                        break;
                    }
                }
                if found {
                    i += 1;
                    continue;
                }
                ws[j] = new_w;
                j += 1;
                i += 1;
                if lit_val(assigns, first) == FALSE_V {
                    confl = Some(cid);
                    while i < wlen {
                        ws[j] = ws[i];
                        j += 1;
                        i += 1;
                    }
                    *qhead = trail.len();
                    break;
                } else {
                    let v = lit_var(first);
                    assigns[v] = lit_sign(first);
                    phase[v] = assigns[v];
                    level[v] = cur_level;
                    reason[v] = cid;
                    trail.push(first);
                }
            }
            ws.truncate(j);
            watches[p_idx] = ws;
            if confl.is_some() {
                return confl;
            }
        }
        None
    };

    let mut restart_seq: u64 = 1;
    let mut next_restart: u64 = 100 * luby(restart_seq);
    let mut next_reduce: u64 = 2000;
    let mut learnt_live: usize = 0;

    let mut learnt_buf: Vec<u32> = Vec::with_capacity(64);
    let mut seen_vars: Vec<usize> = Vec::with_capacity(64);

    loop {
        let cur_level = trail_lim.len() as u32;
        if let Some(mut confl_cid) = propagate(
            &mut clauses,
            &mut watches,
            &mut assigns,
            &mut phase,
            &mut level,
            &mut reason,
            &mut trail,
            &mut qhead,
            cur_level,
            &mut propagations,
        ) {
            conflicts += 1;
            if cur_level == 0 {
                proof_log.push(0);
                return Ok(CdclSolveResult {
                    status: 0,
                    model: Vec::new(),
                    rup_proof: proof_log,
                    conflicts,
                    propagations,
                });
            }
            if conflicts > max_conflicts {
                return Ok(CdclSolveResult {
                    status: 2,
                    model: Vec::new(),
                    rup_proof: Vec::new(),
                    conflicts,
                    propagations,
                });
            }

            // 1-UIP conflict analysis
            learnt_buf.clear();
            learnt_buf.push(0); // placeholder for asserting literal
            seen_vars.clear();
            let mut path_c: u32 = 0;
            let mut p_opt: Option<u32> = None;
            let mut trail_idx = trail.len();

            loop {
                let start_k = if p_opt.is_some() { 1 } else { 0 };
                let cl_len = clauses[confl_cid as usize].lits.len();
                for k in start_k..cl_len {
                    let q = clauses[confl_cid as usize].lits[k];
                    let v = lit_var(q);
                    if !seen[v] && level[v] > 0 {
                        seen[v] = true;
                        seen_vars.push(v);
                        act[v] += var_inc;
                        if act[v] > 1e100 {
                            for a in &mut act {
                                *a *= 1e-100;
                            }
                            var_inc *= 1e-100;
                        }
                        heap.increase(v, &act);
                        if level[v] == cur_level {
                            path_c += 1;
                        } else {
                            learnt_buf.push(q);
                        }
                    }
                }
                loop {
                    trail_idx -= 1;
                    let tlit = trail[trail_idx];
                    let tv = lit_var(tlit);
                    if seen[tv] {
                        p_opt = Some(tlit);
                        seen[tv] = false;
                        path_c -= 1;
                        confl_cid = reason[tv];
                        break;
                    }
                }
                if path_c == 0 {
                    break;
                }
            }
            let uip_lit = lit_neg(p_opt.unwrap());
            learnt_buf[0] = uip_lit;

            // Local 1-level clause minimization (preserves RUP!)
            let mut out_idx = 1usize;
            for i in 1..learnt_buf.len() {
                let l = learnt_buf[i];
                let v = lit_var(l);
                let r = reason[v];
                let mut redundant = false;
                if r != NO_REASON {
                    let rlits = &clauses[r as usize].lits;
                    redundant = true;
                    for &rl in &rlits[1..] {
                        let rv = lit_var(rl);
                        if !seen[rv] && level[rv] > 0 {
                            redundant = false;
                            break;
                        }
                    }
                }
                if !redundant {
                    learnt_buf[out_idx] = l;
                    out_idx += 1;
                }
            }
            learnt_buf.truncate(out_idx);

            for &v in &seen_vars {
                seen[v] = false;
            }
            var_inc /= var_decay;

            // Compute backtrack level & move a bt_level literal into index 1
            let bt_level = if learnt_buf.len() == 1 {
                0
            } else {
                let mut max_i = 1usize;
                let mut max_l = level[lit_var(learnt_buf[1])];
                for i in 2..learnt_buf.len() {
                    let lv = level[lit_var(learnt_buf[i])];
                    if lv > max_l {
                        max_l = lv;
                        max_i = i;
                    }
                }
                learnt_buf.swap(1, max_i);
                max_l
            };

            // Compute LBD
            lbd_stamp = lbd_stamp.wrapping_add(1);
            if lbd_stamp == 0 {
                lbd_mark.fill(0);
                lbd_stamp = 1;
            }
            let mut lbd: u32 = 0;
            for &l in &learnt_buf {
                let lv = level[lit_var(l)] as usize;
                if lv < lbd_mark.len() && lbd_mark[lv] != lbd_stamp {
                    lbd_mark[lv] = lbd_stamp;
                    lbd += 1;
                }
            }

            // Emit learned 1-UIP clause into RUP proof log!
            for &l in &learnt_buf {
                proof_log.push(lit_to_dimacs(l));
            }
            proof_log.push(0);

            // Backtrack to bt_level
            while trail_lim.len() > bt_level as usize {
                let lim = trail_lim.pop().unwrap();
                while trail.len() > lim {
                    let tlit = trail.pop().unwrap();
                    let tv = lit_var(tlit);
                    assigns[tv] = UNDEF;
                    reason[tv] = NO_REASON;
                    heap.insert(tv, &act);
                }
            }
            qhead = trail.len();

            if learnt_buf.len() == 1 {
                let l0 = learnt_buf[0];
                let v0 = lit_var(l0);
                assigns[v0] = lit_sign(l0);
                phase[v0] = assigns[v0];
                level[v0] = 0;
                reason[v0] = NO_REASON;
                trail.push(l0);
            } else {
                let new_cid = clauses.len() as u32;
                let l0 = learnt_buf[0];
                let l1 = learnt_buf[1];
                clauses.push(Clause {
                    lits: learnt_buf.clone(),
                    learnt: true,
                    lbd,
                    deleted: false,
                });
                learnt_live += 1;
                watches[lit_neg(l0) as usize].push(Watch { blocker: l1, cid: new_cid });
                watches[lit_neg(l1) as usize].push(Watch { blocker: l0, cid: new_cid });
                let v0 = lit_var(l0);
                assigns[v0] = lit_sign(l0);
                phase[v0] = assigns[v0];
                level[v0] = bt_level;
                reason[v0] = new_cid;
                trail.push(l0);
            }

            // Periodic learned-clause DB reduction (keeping glue lbd<=2, binary, and locked reasons)
            if conflicts >= next_reduce && learnt_live > 1000 {
                next_reduce = conflicts + 2000 + (learnt_live as u64) / 2;
                let mut candidates: Vec<(u32, usize, u32)> = Vec::new();
                for (idx, cl) in clauses.iter().enumerate() {
                    if cl.learnt && !cl.deleted && cl.lits.len() > 2 && cl.lbd > 2 {
                        let v0 = lit_var(cl.lits[0]);
                        let locked = assigns[v0] != UNDEF && reason[v0] == idx as u32;
                        if !locked {
                            candidates.push((cl.lbd, cl.lits.len(), idx as u32));
                        }
                    }
                }
                candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
                let to_drop = candidates.len() / 2;
                for &(_, _, cid) in candidates.iter().take(to_drop) {
                    clauses[cid as usize].deleted = true;
                    learnt_live = learnt_live.saturating_sub(1);
                }
            }
        } else {
            // Luby restart check
            if conflicts >= next_restart {
                restart_seq += 1;
                next_restart = conflicts + 100 * luby(restart_seq);
                while !trail_lim.is_empty() {
                    let lim = trail_lim.pop().unwrap();
                    while trail.len() > lim {
                        let tlit = trail.pop().unwrap();
                        let tv = lit_var(tlit);
                        assigns[tv] = UNDEF;
                        reason[tv] = NO_REASON;
                        heap.insert(tv, &act);
                    }
                }
                qhead = trail.len();
            }

            // Pick next decision variable
            let mut next_var: Option<usize> = None;
            while let Some(v) = heap.pop_max(&act) {
                if assigns[v] == UNDEF {
                    next_var = Some(v);
                    break;
                }
            }
            let Some(v) = next_var else {
                // SAT! Independently verify all original clauses before returning.
                for raw in &raw_clauses {
                    let ok = raw.iter().any(|&l| lit_val(&assigns, l) == TRUE_V);
                    if !ok {
                        return Err(-9);
                    }
                }
                return Ok(CdclSolveResult {
                    status: 1,
                    model: assigns,
                    rup_proof: Vec::new(),
                    conflicts,
                    propagations,
                });
            };
            trail_lim.push(trail.len());
            let new_lv = trail_lim.len() as u32;
            let dec_lit = ((v as u32) << 1) | if phase[v] == TRUE_V { 0 } else { 1 };
            assigns[v] = lit_sign(dec_lit);
            level[v] = new_lv;
            reason[v] = NO_REASON;
            trail.push(dec_lit);
        }
    }
}

pub struct RupVerifyResult {
    pub valid: bool,
    pub error_code: i32,
    pub core_formula_clauses: u64,
    pub active_proof_steps: u64,
    pub trimmed_proof: Vec<i32>,
}

/// Completely independent 2-watched-literal RUP proof verifier + backward cone-of-influence trimmer.
/// Shares ZERO solver state. Every proof step `C_i` is checked via unit propagation of `¬C_i`
/// against `formula ∪ {C_1, ..., C_{i-1}}`, recording exact clause antecedents to trim the core.
pub fn rup_verify_and_trim(
    n_vars_u32: u32,
    formula_stream: &[i32],
    proof_stream: &[i32],
) -> RupVerifyResult {
    let fail = |code: i32| RupVerifyResult {
        valid: false,
        error_code: code,
        core_formula_clauses: 0,
        active_proof_steps: 0,
        trimmed_proof: Vec::new(),
    };

    if n_vars_u32 > (i32::MAX as u32) {
        return fail(-2);
    }
    let Ok(formula_raw) = parse_dimacs_stream(n_vars_u32, formula_stream) else {
        return fail(-2);
    };
    let Ok(proof_raw) = parse_dimacs_stream(n_vars_u32, proof_stream) else {
        return fail(-3);
    };
    if proof_raw.is_empty() {
        return fail(-4);
    }

    let n_vars = n_vars_u32 as usize;
    let mut clauses: Vec<Vec<u32>> = Vec::with_capacity(formula_raw.len() + proof_raw.len());
    // Store provenance: formula clauses have id `0..n_formula`, proof clauses have `n_formula..`
    let mut is_formula: Vec<bool> = Vec::with_capacity(formula_raw.len() + proof_raw.len());
    let mut watches: Vec<Vec<Watch>> = vec![Vec::new(); 2 * n_vars];
    let mut assigns: Vec<i8> = vec![UNDEF; n_vars];
    let mut reason: Vec<u32> = vec![NO_REASON; n_vars];
    let mut trail: Vec<u32> = Vec::with_capacity(n_vars);

    let lit_val = |assigns: &[i8], lit: u32| -> i8 {
        let v = assigns[lit_var(lit)];
        if v == UNDEF {
            UNDEF
        } else if v == lit_sign(lit) {
            TRUE_V
        } else {
            FALSE_V
        }
    };

    let bcp = |clauses: &mut [Vec<u32>],
               watches: &mut [Vec<Watch>],
               assigns: &mut [i8],
               reason: &mut [u32],
               trail: &mut Vec<u32>,
               qhead: &mut usize|
     -> Option<u32> {
        while *qhead < trail.len() {
            let p = trail[*qhead];
            *qhead += 1;
            let p_idx = p as usize;
            let false_lit = lit_neg(p);
            let mut ws = core::mem::take(&mut watches[p_idx]);
            let wlen = ws.len();
            let mut i = 0usize;
            let mut j = 0usize;
            let mut confl: Option<u32> = None;

            while i < wlen {
                let w = ws[i];
                let cid = w.cid;
                if lit_val(assigns, w.blocker) == TRUE_V {
                    ws[j] = w;
                    j += 1;
                    i += 1;
                    continue;
                }
                let cl = &mut clauses[cid as usize];
                if cl[0] == false_lit {
                    cl.swap(0, 1);
                }
                let first = cl[0];
                let new_w = Watch { blocker: first, cid };
                if lit_val(assigns, first) == TRUE_V {
                    ws[j] = new_w;
                    j += 1;
                    i += 1;
                    continue;
                }
                let mut found = false;
                for k in 2..cl.len() {
                    if lit_val(assigns, cl[k]) != FALSE_V {
                        cl.swap(1, k);
                        let nw = cl[1];
                        watches[lit_neg(nw) as usize].push(new_w);
                        found = true;
                        break;
                    }
                }
                if found {
                    i += 1;
                    continue;
                }
                ws[j] = new_w;
                j += 1;
                i += 1;
                if lit_val(assigns, first) == FALSE_V {
                    confl = Some(cid);
                    while i < wlen {
                        ws[j] = ws[i];
                        j += 1;
                        i += 1;
                    }
                    *qhead = trail.len();
                    break;
                } else {
                    let v = lit_var(first);
                    assigns[v] = lit_sign(first);
                    reason[v] = cid;
                    trail.push(first);
                }
            }
            ws.truncate(j);
            watches[p_idx] = ws;
            if confl.is_some() {
                return confl;
            }
        }
        None
    };

    // Collect antecedent clause IDs involved in deriving a conflict on `confl_cid` (or direct contradiction on `contra_var`)
    let collect_antecedents = |clauses: &[Vec<u32>],
                               reason: &[u32],
                               trail: &[u32],
                               confl_cid: Option<u32>,
                               contra_var: Option<usize>|
     -> Vec<u32> {
        let mut mark_var = vec![false; n_vars];
        let mut ants: Vec<u32> = Vec::new();
        if let Some(cid) = confl_cid {
            ants.push(cid);
            for &l in &clauses[cid as usize] {
                mark_var[lit_var(l)] = true;
            }
        }
        if let Some(v) = contra_var {
            mark_var[v] = true;
        }
        for &tlit in trail.iter().rev() {
            let tv = lit_var(tlit);
            if mark_var[tv] {
                let r = reason[tv];
                if r != NO_REASON {
                    ants.push(r);
                    for &l in &clauses[r as usize] {
                        mark_var[lit_var(l)] = true;
                    }
                }
            }
        }
        ants
    };

    let mut base_unsat = false;
    let mut base_confl_ants: Vec<u32> = Vec::new();
    let mut qhead: usize = 0;

    // Load formula clauses into verifier DB
    for raw in &formula_raw {
        let Some(lits) = normalize_clause(raw) else {
            continue;
        };
        let cid = clauses.len() as u32;
        clauses.push(lits.clone());
        is_formula.push(true);
        if base_unsat {
            continue;
        }
        if lits.is_empty() {
            base_unsat = true;
            base_confl_ants = vec![cid];
        } else if lits.len() == 1 {
            let l = lits[0];
            let lv = lit_val(&assigns, l);
            if lv == FALSE_V {
                base_unsat = true;
                base_confl_ants = collect_antecedents(&clauses, &reason, &trail, Some(cid), Some(lit_var(l)));
            } else if lv == UNDEF {
                let v = lit_var(l);
                assigns[v] = lit_sign(l);
                reason[v] = cid;
                trail.push(l);
            }
        } else {
            let l0 = lits[0];
            let l1 = lits[1];
            watches[lit_neg(l0) as usize].push(Watch { blocker: l1, cid });
            watches[lit_neg(l1) as usize].push(Watch { blocker: l0, cid });
        }
    }

    if !base_unsat {
        if let Some(cid) = bcp(&mut clauses, &mut watches, &mut assigns, &mut reason, &mut trail, &mut qhead) {
            base_unsat = true;
            base_confl_ants = collect_antecedents(&clauses, &reason, &trail, Some(cid), None);
        }
    }
    let base_trail_len = trail.len();
    let mut base_len = base_trail_len;

    // Antecedent graph for backward core trimming: `step_ants[cid]` = antecedent clause IDs used to verify `cid`
    let mut step_ants: Vec<Vec<u32>> = vec![Vec::new(); clauses.len()];
    let mut derived_empty_cid: Option<u32> = None;

    for (step_idx, raw) in proof_raw.iter().enumerate() {
        let is_last = step_idx + 1 == proof_raw.len();
        let Some(lits) = normalize_clause(raw) else {
            // Tautological proof step is vacuously RUP (cannot be the final empty clause).
            if is_last {
                return fail(-6);
            }
            continue;
        };

        let ants_for_step: Vec<u32>;
        if base_unsat {
            ants_for_step = base_confl_ants.clone();
        } else {
            // Assume ¬l for every l ∈ lits on top of permanent base trail
            let mut step_confl_cid: Option<u32> = None;
            let mut step_contra_var: Option<usize> = None;
            let mut rup_ok = false;

            for &l in &lits {
                let neg = lit_neg(l);
                let lv = lit_val(&assigns, neg);
                if lv == FALSE_V {
                    // `l` was already implied TRUE at base level!
                    rup_ok = true;
                    step_contra_var = Some(lit_var(l));
                    break;
                }
                if lv == UNDEF {
                    let v = lit_var(neg);
                    assigns[v] = lit_sign(neg);
                    reason[v] = NO_REASON; // assumption
                    trail.push(neg);
                }
            }

            if !rup_ok {
                let mut local_qhead = base_len;
                if let Some(cid) = bcp(
                    &mut clauses,
                    &mut watches,
                    &mut assigns,
                    &mut reason,
                    &mut trail,
                    &mut local_qhead,
                ) {
                    rup_ok = true;
                    step_confl_cid = Some(cid);
                }
            }

            if !rup_ok {
                return fail(-5); // RUP check FAILED!
            }
            ants_for_step = collect_antecedents(&clauses, &reason, &trail, step_confl_cid, step_contra_var);

            // Unwind assumption trail back to permanent base level
            while trail.len() > base_len {
                let tlit = trail.pop().unwrap();
                let tv = lit_var(tlit);
                assigns[tv] = UNDEF;
                reason[tv] = NO_REASON;
            }
        }

        let cid = clauses.len() as u32;
        clauses.push(lits.clone());
        is_formula.push(false);
        step_ants.push(ants_for_step);

        if lits.is_empty() {
            derived_empty_cid = Some(cid);
            if !is_last {
                // Reject trailing unverified garbage after empty clause
                return fail(-7);
            }
            break;
        }

        if !base_unsat {
            // Preserve the 2-watched-literal invariant against already-propagated level-0 units:
            // never place watches on literals that are already FALSE at level 0!
            let cl_mut = &mut clauses[cid as usize];
            let mut satisfied_l0 = false;
            let mut undef_count = 0usize;
            for k in 0..cl_mut.len() {
                let lv = lit_val(&assigns, cl_mut[k]);
                if lv == TRUE_V {
                    satisfied_l0 = true;
                    break;
                }
                if lv == UNDEF {
                    cl_mut.swap(undef_count, k);
                    undef_count += 1;
                }
            }

            if !satisfied_l0 {
                if undef_count == 0 {
                    // Every literal in this newly derived clause is already FALSE at level 0!
                    base_unsat = true;
                    base_confl_ants =
                        collect_antecedents(&clauses, &reason, &trail, Some(cid), None);
                } else if undef_count == 1 {
                    // Immediate level-0 unit propagation (works for both 1-lit and multi-lit clauses!)
                    let u = clauses[cid as usize][0];
                    let v = lit_var(u);
                    assigns[v] = lit_sign(u);
                    reason[v] = cid;
                    trail.push(u);
                    let mut bq = base_len;
                    if let Some(ccid) = bcp(
                        &mut clauses,
                        &mut watches,
                        &mut assigns,
                        &mut reason,
                        &mut trail,
                        &mut bq,
                    ) {
                        base_unsat = true;
                        base_confl_ants =
                            collect_antecedents(&clauses, &reason, &trail, Some(ccid), None);
                    }
                    base_len = trail.len();
                } else {
                    let l0 = clauses[cid as usize][0];
                    let l1 = clauses[cid as usize][1];
                    watches[lit_neg(l0) as usize].push(Watch { blocker: l1, cid });
                    watches[lit_neg(l1) as usize].push(Watch { blocker: l0, cid });
                }
            }
        }
    }

    let Some(final_cid) = derived_empty_cid else {
        return fail(-6); // Proof did not terminate in empty clause `[]`
    };

    // Backward BFS from `final_cid` to compute minimal used formula core & trimmed proof!
    let mut used = vec![false; clauses.len()];
    let mut stack = vec![final_cid];
    used[final_cid as usize] = true;
    while let Some(u) = stack.pop() {
        for &ant in &step_ants[u as usize] {
            if !used[ant as usize] {
                used[ant as usize] = true;
                stack.push(ant);
            }
        }
    }

    let mut core_formula_clauses: u64 = 0;
    let mut active_proof_steps: u64 = 0;
    let mut trimmed_proof: Vec<i32> = Vec::new();
    for (idx, &u) in used.iter().enumerate() {
        if !u {
            continue;
        }
        if is_formula[idx] {
            core_formula_clauses += 1;
        } else {
            active_proof_steps += 1;
            for &l in &clauses[idx] {
                trimmed_proof.push(lit_to_dimacs(l));
            }
            trimmed_proof.push(0);
        }
    }

    RupVerifyResult {
        valid: true,
        error_code: 0,
        core_formula_clauses,
        active_proof_steps,
        trimmed_proof,
    }
}

/// C-ABI export: Native Rust 2-watched-literal CDCL solver with live RUP proof logging.
///
/// Returns:
/// - `1` = SAT (`model_out[0..n_vars]` populated with `0`/`1`)
/// - `0` = UNSAT (`proof_out[0..*proof_len_out]` populated with 0-terminated DIMACS RUP proof)
/// - `2` = UNKNOWN (reached `max_conflicts`)
/// - `-3` = UNSAT proof exceeded `proof_cap` (`*proof_len_out` set to required length)
/// - `< 0` = malformed input or internal verification refusal
#[no_mangle]
pub unsafe extern "C" fn vl_cdcl_solve_rup(
    n_vars: u32,
    formula_ptr: *const i32,
    formula_len: usize,
    max_conflicts: u64,
    model_out: *mut i8,
    proof_out: *mut i32,
    proof_cap: usize,
    proof_len_out: *mut usize,
    conflicts_out: *mut u64,
    propagations_out: *mut u64,
) -> i32 {
    if formula_len > 0 && formula_ptr.is_null() {
        return -1;
    }
    if formula_len.checked_mul(4).map_or(true, |b| b > isize::MAX as usize) {
        return -1;
    }
    let fslice = if formula_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(formula_ptr, formula_len)
    };
    let res = match cdcl_solve_with_rup(n_vars, fslice, max_conflicts) {
        Ok(r) => r,
        Err(code) => return code,
    };
    if !conflicts_out.is_null() {
        *conflicts_out = res.conflicts;
    }
    if !propagations_out.is_null() {
        *propagations_out = res.propagations;
    }
    if res.status == 1 {
        if n_vars > 0 && !model_out.is_null() {
            let mslice = slice::from_raw_parts_mut(model_out, n_vars as usize);
            mslice.copy_from_slice(&res.model);
        }
        if !proof_len_out.is_null() {
            *proof_len_out = 0;
        }
        return 1;
    }
    if res.status == 0 {
        let needed = res.rup_proof.len();
        if !proof_len_out.is_null() {
            *proof_len_out = needed;
        }
        if needed > proof_cap {
            return -3;
        }
        if needed > 0 {
            if proof_out.is_null() {
                return -1;
            }
            let pslice = slice::from_raw_parts_mut(proof_out, needed);
            pslice.copy_from_slice(&res.rup_proof);
        }
        return 0;
    }
    2
}

/// C-ABI export: Independent zero-trust RUP proof verifier & backward core trimmer.
///
/// Returns:
/// - `1` = VALID UNSAT RUP PROOF (trimmed proof written if `trimmed_out` fits)
/// - `-8` = VALID proof, but `trimmed_out` buffer smaller than `*trimmed_len_out`
/// - `< 0` = INVALID / REJECTED proof
#[no_mangle]
pub unsafe extern "C" fn vl_rup_verify_and_trim(
    n_vars: u32,
    formula_ptr: *const i32,
    formula_len: usize,
    proof_ptr: *const i32,
    proof_len: usize,
    trimmed_out: *mut i32,
    trimmed_cap: usize,
    trimmed_len_out: *mut usize,
    core_clauses_out: *mut u64,
    active_steps_out: *mut u64,
) -> i32 {
    if (formula_len > 0 && formula_ptr.is_null()) || (proof_len > 0 && proof_ptr.is_null()) {
        return -1;
    }
    if formula_len.checked_mul(4).map_or(true, |b| b > isize::MAX as usize)
        || proof_len.checked_mul(4).map_or(true, |b| b > isize::MAX as usize)
    {
        return -1;
    }
    let fslice = if formula_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(formula_ptr, formula_len)
    };
    let pslice = if proof_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(proof_ptr, proof_len)
    };
    let res = rup_verify_and_trim(n_vars, fslice, pslice);
    if !res.valid {
        return res.error_code;
    }
    if !core_clauses_out.is_null() {
        *core_clauses_out = res.core_formula_clauses;
    }
    if !active_steps_out.is_null() {
        *active_steps_out = res.active_proof_steps;
    }
    let needed = res.trimmed_proof.len();
    if !trimmed_len_out.is_null() {
        *trimmed_len_out = needed;
    }
    if !trimmed_out.is_null() {
        if needed > trimmed_cap {
            return -8;
        }
        if needed > 0 {
            let tslice = slice::from_raw_parts_mut(trimmed_out, needed);
            tslice.copy_from_slice(&res.trimmed_proof);
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cdcl_rup_php43_and_tamper_rejection() {
        // PHP(4, 3): 4 pigeons into 3 holes (12 vars) -> UNSAT with non-trivial RUP proof!
        let mut f: Vec<i32> = Vec::new();
        for p in 0..4 {
            for h in 0..3 {
                f.push((p * 3 + h + 1) as i32);
            }
            f.push(0);
        }
        for h in 0..3 {
            for p1 in 0..4 {
                for p2 in (p1 + 1)..4 {
                    f.push(-((p1 * 3 + h + 1) as i32));
                    f.push(-((p2 * 3 + h + 1) as i32));
                    f.push(0);
                }
            }
        }
        let solved = cdcl_solve_with_rup(12, &f, 50_000).expect("solve ok");
        assert_eq!(solved.status, 0, "PHP(4,3) must be UNSAT");
        assert!(!solved.rup_proof.is_empty());

        // Independent verification & backward core trim
        let ver = rup_verify_and_trim(12, &f, &solved.rup_proof);
        assert!(ver.valid, "RUP proof failed independent verification: {}", ver.error_code);
        assert!(ver.core_formula_clauses > 0 && ver.active_proof_steps > 0);

        // Re-verify the trimmed proof itself!
        let ver2 = rup_verify_and_trim(12, &f, &ver.trimmed_proof);
        assert!(ver2.valid, "Trimmed RUP proof failed re-verification: {}", ver2.error_code);

        // Adversarial tamper test: claim empty clause immediately without derivation -> MUST FAIL!
        let bad = rup_verify_and_trim(12, &f, &[0]);
        assert!(!bad.valid && bad.error_code == -5);

        // Adversarial tamper test: flip a literal in a proof clause -> MUST FAIL!
        if solved.rup_proof.len() > 2 && solved.rup_proof[0] != 0 {
            let mut tampered = solved.rup_proof.clone();
            tampered[0] = -tampered[0];
            let bad2 = rup_verify_and_trim(12, &f, &tampered);
            assert!(!bad2.valid, "Tampered RUP proof must be rejected!");
        }
    }

    #[test]
    fn test_cdcl_sat_verified_and_fail_closed_bad_lit() {
        // Satisfiable 3-SAT
        let f = vec![1, 2, 0, -1, 3, 0, -2, -3, 0];
        let solved = cdcl_solve_with_rup(3, &f, 1000).expect("solve ok");
        assert_eq!(solved.status, 1);
        assert_eq!(solved.model.len(), 3);
        // Any alleged RUP proof on a SAT formula MUST be rejected!
        assert!(!rup_verify_and_trim(3, &f, &[1, 0, 0]).valid);
        // Out-of-range variable literal fails closed
        assert_eq!(cdcl_solve_with_rup(2, &[3, 0], 100).err(), Some(-2));
        assert!(!rup_verify_and_trim(2, &[3, 0], &[0]).valid);
        assert_eq!(cdcl_solve_with_rup(u32::MAX, &[], 10).err(), Some(-2));
        assert!(!rup_verify_and_trim(u32::MAX, &[0], &[0]).valid);
    }

    #[test]
    fn test_rup_level0_watch_invariant_multi_lit_proof_clauses() {
        // Case A: 2-literal proof clause [1, 3] where 1 is ALREADY FALSE at level 0 ->
        // MUST immediately promote to level-0 unit +3 and cascade BCP to conflict!
        let f_a = vec![
            -1, 0, -2, 0, 1, 3, 4, 0, 1, 3, -4, 0, 2, -3, 5, 0, 2, -3, -5, 0,
        ];
        let p_a = vec![1, 3, 0, 0];
        let ver_a = rup_verify_and_trim(5, &f_a, &p_a);
        assert!(ver_a.valid, "2-lit L0-unit RUP proof rejected: {}", ver_a.error_code);
        assert_eq!(ver_a.core_formula_clauses, 6);
        assert_eq!(ver_a.active_proof_steps, 2);
        let ver_a2 = rup_verify_and_trim(5, &f_a, &ver_a.trimmed_proof);
        assert!(ver_a2.valid, "Trimmed L0-unit RUP proof failed re-check: {}", ver_a2.error_code);

        // Case B: 4-literal proof clause [1, 2, 3, 4] where first TWO literals (1, 2) are
        // ALREADY FALSE at level 0 and (3, 4) are UNDEF -> watches MUST attach to (3, 4)!
        let f_b = vec![
            -1, 0, -2, 0,
            1, 2, 3, 4, 5, 0, 1, 2, 3, 4, -5, 0,
            -3, 4, 6, 0, -3, 4, -6, 0,
            -4, 7, 0, -4, -7, 0,
        ];
        let p_b = vec![1, 2, 3, 4, 0, 4, 0, 0];
        let ver_b = rup_verify_and_trim(7, &f_b, &p_b);
        assert!(ver_b.valid, "4-lit (2 false at L0) RUP proof rejected: {}", ver_b.error_code);
        let ver_b2 = rup_verify_and_trim(7, &f_b, &ver_b.trimmed_proof);
        assert!(ver_b2.valid, "Trimmed 4-lit RUP proof failed re-check: {}", ver_b2.error_code);
    }
}
