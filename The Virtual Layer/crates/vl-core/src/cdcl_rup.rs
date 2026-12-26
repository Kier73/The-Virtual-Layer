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

/// Result of converting a RUP UNSAT proof into a minimal, strictly linear-time LRAT proof.
pub struct LratEmitResult {
    pub valid: bool,
    pub error_code: i32,
    pub core_formula_clauses: u64,
    pub lrat_steps: u64,
    pub total_hints: u64,
    /// Flat `i32` LRAT stream: repeated `[step_id, lit_1, ..., lit_m, 0, hint_1, ..., hint_r, 0]`.
    pub lrat_stream: Vec<i32>,
}

/// Independent strictly linear-time `O(sum |hints|)` zero-watch-list LRAT proof verifier.
///
/// Format of `lrat_stream`: repeated records
///   `[step_id, lit_1, ..., lit_m, 0, hint_id_1, ..., hint_id_r, 0]`
/// where original formula clauses occupy 1-based IDs `1..=n_formula` (preserving exact ID alignment
/// even if a formula clause is tautological) and derived steps have strictly increasing IDs
/// `> n_formula`. Every hint ID must reference an active existing non-tautological clause that is
/// strictly unit (`1` unassigned literal, `0` satisfied literals) under the current step's negated
/// assumptions + earlier hint propagations, except the FINAL hint which MUST be strictly falsified
/// (`0` unassigned, `0` satisfied -> conflict!). The final step MUST derive the empty clause `[]`.
///
/// Return codes:
/// -  `1`: VALID LRAT UNSAT proof deriving `[]` as final step
/// - `-2`: malformed formula stream or `n_vars` out of range
/// - `-3`: malformed LRAT stream (bad step_id, literal, hint_id, or unterminated record)
/// - `-4`: empty LRAT proof
/// - `-5`: LRAT step verification failed (non-unit/satisfied hint, missing conflict, or trailing hint)
/// - `-6`: proof terminated without deriving empty clause `[]`
/// - `-7`: trailing steps after empty clause `[]`
pub fn lrat_verify(n_vars_u32: u32, formula_stream: &[i32], lrat_stream: &[i32]) -> i32 {
    if n_vars_u32 > (i32::MAX as u32) {
        return -2;
    }
    let Ok(formula_raw) = parse_dimacs_stream(n_vars_u32, formula_stream) else {
        return -2;
    };
    if lrat_stream.is_empty() {
        return -4;
    }
    let n_vars = n_vars_u32 as usize;

    // 1-based clause database: index 0 unused; `None` means tautology or unallocated slot
    let mut db: Vec<Option<Vec<u32>>> = Vec::with_capacity(formula_raw.len() + 64);
    db.push(None); // ID 0 unused
    for raw in &formula_raw {
        db.push(normalize_clause(raw));
    }
    let mut max_id: usize = formula_raw.len();

    let mut assigns: Vec<i8> = vec![UNDEF; n_vars];
    let mut trail: Vec<u32> = Vec::with_capacity(n_vars);

    let mut pos = 0usize;
    let total = lrat_stream.len();
    let mut derived_empty = false;

    while pos < total {
        if derived_empty {
            return -7;
        }
        let step_id_i32 = lrat_stream[pos];
        pos += 1;
        if step_id_i32 <= 0 {
            return -3;
        }
        let step_id = step_id_i32 as usize;
        if step_id <= max_id {
            return -3;
        }
        // Prevent sparse huge step_id OOM
        if step_id > max_id.saturating_add(1_048_576) {
            return -3;
        }

        // Read clause literals terminated by 0
        let mut raw_lits: Vec<u32> = Vec::new();
        let mut saw_cl_zero = false;
        while pos < total {
            let tok = lrat_stream[pos];
            pos += 1;
            if tok == 0 {
                saw_cl_zero = true;
                break;
            }
            let Some(lit) = dimacs_to_lit(tok, n_vars_u32) else {
                return -3;
            };
            raw_lits.push(lit);
        }
        if !saw_cl_zero {
            return -3;
        }

        // Read hint clause IDs terminated by 0
        let mut hints: Vec<usize> = Vec::new();
        let mut saw_hint_zero = false;
        while pos < total {
            let tok = lrat_stream[pos];
            pos += 1;
            if tok == 0 {
                saw_hint_zero = true;
                break;
            }
            if tok <= 0 {
                return -3;
            }
            hints.push(tok as usize);
        }
        if !saw_hint_zero {
            return -3;
        }

        let Some(norm_lits) = normalize_clause(&raw_lits) else {
            // Even on a tautological non-final clause, reject out-of-range/forward/gap hint IDs fail-closed.
            for &hid in &hints {
                if hid == 0 || hid >= db.len() {
                    return -3;
                }
            }
            if step_id >= db.len() {
                db.resize(step_id + 1, None);
            }
            max_id = step_id;
            continue;
        };

        // Assume ¬l for every l ∈ norm_lits
        for &l in &norm_lits {
            let neg = lit_neg(l);
            let v = lit_var(neg);
            let s = lit_sign(neg);
            if assigns[v] == UNDEF {
                assigns[v] = s;
                trail.push(neg);
            }
        }

        // Replay hints strictly linearly
        if hints.is_empty() {
            while let Some(tl) = trail.pop() {
                assigns[lit_var(tl)] = UNDEF;
            }
            return -5;
        }

        let mut conflict = false;
        for (h_idx, &hid) in hints.iter().enumerate() {
            if conflict {
                // Extra trailing hints after conflict -> reject!
                while let Some(tl) = trail.pop() {
                    assigns[lit_var(tl)] = UNDEF;
                }
                return -5;
            }
            if hid == 0 || hid >= db.len() {
                while let Some(tl) = trail.pop() {
                    assigns[lit_var(tl)] = UNDEF;
                }
                return -3;
            }
            let Some(ref cl) = db[hid] else {
                while let Some(tl) = trail.pop() {
                    assigns[lit_var(tl)] = UNDEF;
                }
                return -5;
            };
            let mut unit_lit: u32 = NO_REASON;
            let mut undef_cnt: usize = 0;
            let mut satisfied = false;
            for &lit in cl {
                let v = assigns[lit_var(lit)];
                if v == UNDEF {
                    undef_cnt += 1;
                    unit_lit = lit;
                    if undef_cnt > 1 {
                        break;
                    }
                } else if v == lit_sign(lit) {
                    satisfied = true;
                    break;
                }
            }
            if satisfied || undef_cnt > 1 {
                while let Some(tl) = trail.pop() {
                    assigns[lit_var(tl)] = UNDEF;
                }
                return -5;
            }
            if undef_cnt == 0 {
                if h_idx + 1 != hints.len() {
                    while let Some(tl) = trail.pop() {
                        assigns[lit_var(tl)] = UNDEF;
                    }
                    return -5;
                }
                conflict = true;
            } else {
                let v = lit_var(unit_lit);
                assigns[v] = lit_sign(unit_lit);
                trail.push(unit_lit);
            }
        }

        while let Some(tl) = trail.pop() {
            assigns[lit_var(tl)] = UNDEF;
        }

        if !conflict {
            return -5;
        }

        if step_id >= db.len() {
            db.resize(step_id + 1, None);
        }
        let is_empty = norm_lits.is_empty();
        db[step_id] = Some(norm_lits);
        max_id = step_id;

        if is_empty {
            derived_empty = true;
        }
    }

    if derived_empty { 1 } else { -6 }
}

/// Emit a strictly minimal, cone-pruned linear-time LRAT proof from any valid RUP proof,
/// independently self-checking the emitted LRAT stream with `lrat_verify` before returning.
pub fn lrat_emit_from_rup(
    n_vars_u32: u32,
    formula_stream: &[i32],
    proof_stream: &[i32],
) -> LratEmitResult {
    let fail = |code: i32| LratEmitResult {
        valid: false,
        error_code: code,
        core_formula_clauses: 0,
        lrat_steps: 0,
        total_hints: 0,
        lrat_stream: Vec::new(),
    };

    let trim_res = rup_verify_and_trim(n_vars_u32, formula_stream, proof_stream);
    if !trim_res.valid {
        return fail(trim_res.error_code);
    }

    let Ok(formula_raw) = parse_dimacs_stream(n_vars_u32, formula_stream) else {
        return fail(-2);
    };
    let Ok(trimmed_raw) = parse_dimacs_stream(n_vars_u32, &trim_res.trimmed_proof) else {
        return fail(-3);
    };

    let n_vars = n_vars_u32 as usize;
    let n_formula = formula_raw.len();

    // 1-based clause DB: index 0 unused; 1..=n_formula are original formula clauses
    let mut db: Vec<Option<Vec<u32>>> = Vec::with_capacity(n_formula + trimmed_raw.len() + 1);
    db.push(None);
    let mut watches: Vec<Vec<Watch>> = vec![Vec::new(); 2 * n_vars];
    let mut unit_cids: Vec<u32> = Vec::new();
    let mut empty_cid: Option<u32> = None;

    for raw in &formula_raw {
        let cid = db.len() as u32;
        if let Some(lits) = normalize_clause(raw) {
            if lits.is_empty() {
                if empty_cid.is_none() {
                    empty_cid = Some(cid);
                }
            } else if lits.len() == 1 {
                unit_cids.push(cid);
            } else {
                let l0 = lits[0];
                let l1 = lits[1];
                watches[lit_neg(l0) as usize].push(Watch { blocker: l1, cid });
                watches[lit_neg(l1) as usize].push(Watch { blocker: l0, cid });
            }
            db.push(Some(lits));
        } else {
            db.push(None);
        }
    }

    let mut assigns: Vec<i8> = vec![UNDEF; n_vars];
    let mut reason: Vec<u32> = vec![NO_REASON; n_vars];
    let mut trail: Vec<u32> = Vec::with_capacity(n_vars);
    let mut mark_var: Vec<bool> = vec![false; n_vars];

    // Raw steps before final LRAT backward cone pruning: `(orig_cid, norm_lits, hints)`
    let mut emitted_steps: Vec<(u32, Vec<u32>, Vec<u32>)> = Vec::with_capacity(trimmed_raw.len());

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

    for raw in &trimmed_raw {
        let Some(lits) = normalize_clause(raw) else {
            continue;
        };

        let mut hints: Vec<u32> = Vec::new();
        if let Some(ecid) = empty_cid {
            hints.push(ecid);
        } else {
            // Seed ¬l for every l ∈ lits
            for &l in &lits {
                let neg = lit_neg(l);
                let v = lit_var(neg);
                if assigns[v] == UNDEF {
                    assigns[v] = lit_sign(neg);
                    reason[v] = NO_REASON;
                    trail.push(neg);
                }
            }

            let mut confl_cid: Option<u32> = None;

            // Propagate all active unit clauses first
            for &ucid in &unit_cids {
                let u = db[ucid as usize].as_ref().unwrap()[0];
                let lv = lit_val(&assigns, u);
                if lv == FALSE_V {
                    confl_cid = Some(ucid);
                    break;
                }
                if lv == UNDEF {
                    let v = lit_var(u);
                    assigns[v] = lit_sign(u);
                    reason[v] = ucid;
                    trail.push(u);
                }
            }

            // 2WL BCP from qhead = 0
            let mut qhead: usize = 0;
            while confl_cid.is_none() && qhead < trail.len() {
                let p = trail[qhead];
                qhead += 1;
                let p_idx = p as usize;
                let false_lit = lit_neg(p);
                let mut ws = core::mem::take(&mut watches[p_idx]);
                let wlen = ws.len();
                let mut i = 0usize;
                let mut j = 0usize;

                while i < wlen {
                    let w = ws[i];
                    let cid = w.cid;
                    if lit_val(&assigns, w.blocker) == TRUE_V {
                        ws[j] = w;
                        j += 1;
                        i += 1;
                        continue;
                    }
                    let cl = db[cid as usize].as_mut().unwrap();
                    if cl[0] == false_lit {
                        cl.swap(0, 1);
                    }
                    let first = cl[0];
                    let new_w = Watch { blocker: first, cid };
                    if lit_val(&assigns, first) == TRUE_V {
                        ws[j] = new_w;
                        j += 1;
                        i += 1;
                        continue;
                    }
                    let mut found = false;
                    for k in 2..cl.len() {
                        if lit_val(&assigns, cl[k]) != FALSE_V {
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
                    if lit_val(&assigns, first) == FALSE_V {
                        confl_cid = Some(cid);
                        while i < wlen {
                            ws[j] = ws[i];
                            j += 1;
                            i += 1;
                        }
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
            }

            let Some(ccid) = confl_cid else {
                while let Some(tl) = trail.pop() {
                    let tv = lit_var(tl);
                    assigns[tv] = UNDEF;
                    reason[tv] = NO_REASON;
                }
                return fail(-5);
            };

            // Backward cone-of-influence marking from `ccid`
            for &lit in db[ccid as usize].as_ref().unwrap() {
                mark_var[lit_var(lit)] = true;
            }
            for &tlit in trail.iter().rev() {
                let tv = lit_var(tlit);
                if mark_var[tv] {
                    let r = reason[tv];
                    if r != NO_REASON {
                        for &lit in db[r as usize].as_ref().unwrap() {
                            mark_var[lit_var(lit)] = true;
                        }
                    }
                }
            }
            // Emit hints in strict forward trail order, followed by `ccid`
            for &tlit in &trail {
                let tv = lit_var(tlit);
                if mark_var[tv] {
                    let r = reason[tv];
                    if r != NO_REASON {
                        hints.push(r);
                    }
                }
            }
            hints.push(ccid);

            // Unwind trail & clear marks cleanly
            while let Some(tl) = trail.pop() {
                let tv = lit_var(tl);
                assigns[tv] = UNDEF;
                reason[tv] = NO_REASON;
                mark_var[tv] = false;
            }
            for &lit in db[ccid as usize].as_ref().unwrap() {
                mark_var[lit_var(lit)] = false;
            }
        }

        let new_cid = db.len() as u32;
        let is_empty = lits.is_empty();
        if is_empty {
            if empty_cid.is_none() {
                empty_cid = Some(new_cid);
            }
        } else if lits.len() == 1 {
            unit_cids.push(new_cid);
        } else {
            let l0 = lits[0];
            let l1 = lits[1];
            watches[lit_neg(l0) as usize].push(Watch { blocker: l1, cid: new_cid });
            watches[lit_neg(l1) as usize].push(Watch { blocker: l0, cid: new_cid });
        }
        db.push(Some(lits.clone()));
        emitted_steps.push((new_cid, lits, hints));
        if is_empty {
            break;
        }
    }

    let Some(&(final_cid, _, _)) = emitted_steps.last() else {
        return fail(-6);
    };
    if !emitted_steps.last().unwrap().1.is_empty() {
        return fail(-6);
    }

    // Backward cone-of-influence pruning on emitted LRAT graph & compact ID remapping
    let max_cid = db.len();
    let mut used = vec![false; max_cid];
    let mut step_by_cid: Vec<Option<usize>> = vec![None; max_cid];
    for (idx, &(cid, _, _)) in emitted_steps.iter().enumerate() {
        step_by_cid[cid as usize] = Some(idx);
    }
    let mut stack = vec![final_cid];
    used[final_cid as usize] = true;
    while let Some(cid) = stack.pop() {
        if let Some(sidx) = step_by_cid[cid as usize] {
            for &hid in &emitted_steps[sidx].2 {
                if !used[hid as usize] {
                    used[hid as usize] = true;
                    stack.push(hid);
                }
            }
        }
    }

    let mut core_formula_clauses: u64 = 0;
    let mut remap: Vec<u32> = vec![0; max_cid];
    for fid in 1..=n_formula {
        remap[fid] = fid as u32;
        if used[fid] {
            core_formula_clauses += 1;
        }
    }
    let mut next_id: u32 = (n_formula as u32) + 1;
    let mut lrat_stream: Vec<i32> = Vec::new();
    let mut lrat_steps: u64 = 0;
    let mut total_hints: u64 = 0;

    for &(old_cid, ref lits, ref hints) in &emitted_steps {
        if !used[old_cid as usize] {
            continue;
        }
        let mapped_id = next_id;
        next_id += 1;
        remap[old_cid as usize] = mapped_id;
        lrat_steps += 1;
        lrat_stream.push(mapped_id as i32);
        for &l in lits {
            lrat_stream.push(lit_to_dimacs(l));
        }
        lrat_stream.push(0);
        for &hid in hints {
            lrat_stream.push(remap[hid as usize] as i32);
            total_hints += 1;
        }
        lrat_stream.push(0);
    }

    // Independent zero-trust self-check with `lrat_verify`
    let vc = lrat_verify(n_vars_u32, formula_stream, &lrat_stream);
    if vc != 1 {
        return fail(vc);
    }

    LratEmitResult {
        valid: true,
        error_code: 0,
        core_formula_clauses,
        lrat_steps,
        total_hints,
        lrat_stream,
    }
}

/// C-ABI export: Emit & independently verify a minimal linear-time LRAT proof from any RUP proof.
///
/// Returns `1` on success, `-8` if `lrat_out` buffer is smaller than `*lrat_len_out`, `< 0` on error.
#[no_mangle]
pub unsafe extern "C" fn vl_lrat_emit_from_rup(
    n_vars: u32,
    formula_ptr: *const i32,
    formula_len: usize,
    proof_ptr: *const i32,
    proof_len: usize,
    lrat_out: *mut i32,
    lrat_cap: usize,
    lrat_len_out: *mut usize,
    core_clauses_out: *mut u64,
    steps_out: *mut u64,
    hints_out: *mut u64,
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
    let res = lrat_emit_from_rup(n_vars, fslice, pslice);
    if !res.valid {
        return res.error_code;
    }
    if !core_clauses_out.is_null() {
        *core_clauses_out = res.core_formula_clauses;
    }
    if !steps_out.is_null() {
        *steps_out = res.lrat_steps;
    }
    if !hints_out.is_null() {
        *hints_out = res.total_hints;
    }
    let needed = res.lrat_stream.len();
    if !lrat_len_out.is_null() {
        *lrat_len_out = needed;
    }
    if !lrat_out.is_null() {
        if needed > lrat_cap {
            return -8;
        }
        if needed > 0 {
            let oslice = slice::from_raw_parts_mut(lrat_out, needed);
            oslice.copy_from_slice(&res.lrat_stream);
        }
    }
    1
}

/// C-ABI export: Independent linear-time zero-watch-list LRAT proof verifier.
#[no_mangle]
pub unsafe extern "C" fn vl_lrat_verify(
    n_vars: u32,
    formula_ptr: *const i32,
    formula_len: usize,
    lrat_ptr: *const i32,
    lrat_len: usize,
) -> i32 {
    if (formula_len > 0 && formula_ptr.is_null()) || (lrat_len > 0 && lrat_ptr.is_null()) {
        return -1;
    }
    if formula_len.checked_mul(4).map_or(true, |b| b > isize::MAX as usize)
        || lrat_len.checked_mul(4).map_or(true, |b| b > isize::MAX as usize)
    {
        return -1;
    }
    let fslice = if formula_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(formula_ptr, formula_len)
    };
    let lslice = if lrat_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(lrat_ptr, lrat_len)
    };
    lrat_verify(n_vars, fslice, lslice)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lrat_emit_and_verify_php43_and_adversarial_tamper() {
        // Include a tautological clause [1, -1] in the formula to verify 1-based ID alignment!
        let mut f: Vec<i32> = vec![1, -1, 0];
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
        assert_eq!(solved.status, 0);

        let em = lrat_emit_from_rup(12, &f, &solved.rup_proof);
        assert!(em.valid, "LRAT emission failed: {}", em.error_code);
        assert!(em.lrat_steps > 0 && em.total_hints > 0);
        assert_eq!(lrat_verify(12, &f, &em.lrat_stream), 1);

        // Adversarial 1: tamper a hint ID to point to the tautology clause 1 -> MUST REJECT!
        let mut bad_hint = em.lrat_stream.clone();
        // Find first clause terminator 0, then next int is first hint ID
        let z0 = bad_hint.iter().position(|&x| x == 0).unwrap();
        bad_hint[z0 + 1] = 1;
        assert_ne!(lrat_verify(12, &f, &bad_hint), 1);

        // Adversarial 2: empty hint list on final empty clause -> MUST REJECT!
        assert_ne!(lrat_verify(12, &f, &[100, 0, 0]), 1);

        // Adversarial 3: non-monotonic step ID -> MUST REJECT!
        let mut bad_id = em.lrat_stream.clone();
        bad_id[0] = 1;
        assert_ne!(lrat_verify(12, &f, &bad_id), 1);

        // Adversarial 4: trailing unverified step after empty clause -> MUST REJECT!
        let mut trailing = em.lrat_stream.clone();
        trailing.extend_from_slice(&[9999, 0, 1, 0]);
        assert_ne!(lrat_verify(12, &f, &trailing), 1);

        // Adversarial 5: gap hint, self-ref hint, future hint, i32::MIN, truncated, taut-bad-hint, n_vars=0
        let f2 = vec![1, 2, 0, -1, 2, 0, 1, -2, 0, -1, -2, 0];
        assert_eq!(lrat_verify(2, &f2, &[10, 0, 7, 0]), -3); // gap hint (4 < 7 < 10)
        assert_eq!(lrat_verify(2, &f2, &[5, 0, 5, 0]), -3); // self-ref hint
        assert_eq!(lrat_verify(2, &f2, &[5, 0, 6, 0]), -3); // future hint
        assert_eq!(lrat_verify(2, &f2, &[i32::MIN, 0, 1, 0]), -3); // i32::MIN step_id
        assert_eq!(lrat_verify(2, &f2, &[5, i32::MIN, 0, 1, 0]), -3); // i32::MIN literal
        assert_eq!(lrat_verify(2, &f2, &[5, 0, i32::MIN, 0]), -3); // i32::MIN hint
        assert_eq!(lrat_verify(2, &f2, &[5, 3, 0, 1, 0]), -3); // out-of-range literal
        assert_eq!(lrat_verify(2, &f2, &[5, 1]), -3); // truncated clause
        assert_eq!(lrat_verify(2, &f2, &[5, 1, 0, 1]), -3); // truncated hints
        assert_eq!(lrat_verify(2, &f2, &[]), -4); // empty proof
        assert_eq!(
            lrat_verify(2, &f2, &[5, 1, -1, 0, 9999, 0, 6, 2, 0, 1, 2, 0, 7, 0, 6, 3, 4, 0]),
            -3
        ); // tautological step with bogus hint ID MUST fail closed
        assert_eq!(lrat_verify(0, &[0], &[2, 0, 1, 0]), 1); // n_vars=0 empty formula clause valid
    }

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
