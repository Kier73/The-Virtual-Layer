//! Zero-import `no_std` WebAssembly 2-Watched-Literal RUP Proof Verifier (`vl_wasm_rup_verify_at`).
//!
//! Uses ONLY the dynamic bump arena (`arena_alloc_u32`) and intrusive fixed-slot watch lists
//! (`2 * total_clauses` watch nodes total) — zero `std`, zero `alloc`, zero host imports.
//!
//! Return codes:
//! -  `1`: VALID RUP UNSAT proof deriving `[]` as final step
//! - `-1`: null / misaligned / overflowing pointer or length
//! - `-2`: malformed formula literal or unterminated clause
//! - `-3`: malformed proof literal or unterminated clause
//! - `-4`: empty proof stream
//! - `-5`: RUP verification FAILED on a proof step (not unit-propagation implied)
//! - `-6`: proof terminated without deriving the empty clause `[]`
//! - `-7`: unverified trailing clauses after deriving the empty clause `[]`
//! - `-8`: dynamic arena OOM

use crate::{arena_alloc_u32, arena_mark, arena_restore};

const NO_IDX: u32 = u32::MAX;
const A_UNDEF: u32 = 0;
const A_FALSE: u32 = 1;
const A_TRUE: u32 = 2;

#[inline]
fn lit_var(lit: u32) -> usize {
    (lit >> 1) as usize
}

#[inline]
fn lit_neg(lit: u32) -> u32 {
    lit ^ 1
}

#[inline]
fn lit_sign_val(lit: u32) -> u32 {
    if (lit & 1) == 0 { A_TRUE } else { A_FALSE }
}

#[inline]
fn lit_val(assigns: &[u32], lit: u32) -> u32 {
    let v = assigns[lit_var(lit)];
    if v == A_UNDEF {
        A_UNDEF
    } else if v == lit_sign_val(lit) {
        A_TRUE
    } else {
        A_FALSE
    }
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
    Some(((v - 1) << 1) | if d < 0 { 1 } else { 0 })
}

/// Validate a 0-terminated DIMACS stream and return `(clause_count, lit_count)`.
fn scan_stream(n_vars: u32, stream: &[i32]) -> Option<(usize, usize)> {
    let mut n_clauses = 0usize;
    let mut n_lits = 0usize;
    let mut cur_len = 0usize;
    for &tok in stream {
        if tok == 0 {
            n_clauses = n_clauses.checked_add(1)?;
            cur_len = 0;
        } else {
            dimacs_to_lit(tok, n_vars)?;
            n_lits = n_lits.checked_add(1)?;
            cur_len += 1;
        }
    }
    if cur_len != 0 {
        return None;
    }
    Some((n_clauses, n_lits))
}

/// Insertion-sort and deduplicate `slice` in place; returns `None` if tautological (`x ∨ ¬x`),
/// or `Some(new_len)` otherwise.
fn normalize_in_place(slice: &mut [u32]) -> Option<usize> {
    let n = slice.len();
    if n == 0 {
        return Some(0);
    }
    let mut i = 1usize;
    while i < n {
        let key = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1] > key {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
        i += 1;
    }
    let mut out = 1usize;
    let mut k = 1usize;
    while k < n {
        if slice[k] != slice[out - 1] {
            slice[out] = slice[k];
            out += 1;
        }
        k += 1;
    }
    let mut m = 0usize;
    while m + 1 < out {
        if (slice[m] ^ 1) == slice[m + 1] {
            return None;
        }
        m += 1;
    }
    Some(out)
}

/// Run 2-watched-literal BCP using intrusive linked lists (`watch_head` / `watch_next`).
/// Returns `true` if a conflict is derived, `false` if propagation reaches fixpoint.
fn bcp_intrusive(
    lit_pool: &mut [u32],
    cl_off: &[u32],
    cl_len: &[u32],
    watch_head: &mut [u32],
    watch_next: &mut [u32],
    assigns: &mut [u32],
    trail: &mut [u32],
    trail_len: &mut usize,
    qhead: &mut usize,
) -> bool {
    while *qhead < *trail_len {
        let p = trail[*qhead];
        *qhead += 1;
        let p_idx = p as usize;
        let false_lit = lit_neg(p);

        let mut cur_node = watch_head[p_idx];
        watch_head[p_idx] = NO_IDX;
        let mut kept_head = NO_IDX;
        let mut kept_tail = NO_IDX;
        let mut conflict = false;

        while cur_node != NO_IDX {
            let next_node = watch_next[cur_node as usize];
            let cid = (cur_node >> 1) as usize;
            let slot = (cur_node & 1) as usize;
            let other_slot = slot ^ 1;

            let off = cl_off[cid] as usize;
            let len = cl_len[cid] as usize;
            let other_lit = lit_pool[off + other_slot];

            if lit_val(assigns, other_lit) == A_TRUE {
                watch_next[cur_node as usize] = NO_IDX;
                if kept_tail == NO_IDX {
                    kept_head = cur_node;
                } else {
                    watch_next[kept_tail as usize] = cur_node;
                }
                kept_tail = cur_node;
                cur_node = next_node;
                continue;
            }

            // Look for replacement non-false literal in `off + 2 .. off + len`
            let mut found_k = 0usize;
            let mut k = 2usize;
            while k < len {
                if lit_val(assigns, lit_pool[off + k]) != A_FALSE {
                    found_k = k;
                    break;
                }
                k += 1;
            }

            if found_k != 0 {
                // Swap `lit_pool[off + slot]` with `lit_pool[off + found_k]` and move `cur_node`
                let tmp = lit_pool[off + slot];
                let new_l = lit_pool[off + found_k];
                lit_pool[off + slot] = new_l;
                lit_pool[off + found_k] = tmp;
                let dst_idx = lit_neg(new_l) as usize;
                watch_next[cur_node as usize] = watch_head[dst_idx];
                watch_head[dst_idx] = cur_node;
                cur_node = next_node;
                continue;
            }

            // Keep this watch node in `kept` list
            watch_next[cur_node as usize] = NO_IDX;
            if kept_tail == NO_IDX {
                kept_head = cur_node;
            } else {
                watch_next[kept_tail as usize] = cur_node;
            }
            kept_tail = cur_node;

            let ov = lit_val(assigns, other_lit);
            if ov == A_FALSE {
                // Append untouched remainder of old list to `kept_tail` so no watches are dropped!
                watch_next[kept_tail as usize] = next_node;
                conflict = true;
                break;
            } else if ov == A_UNDEF {
                let v = lit_var(other_lit);
                assigns[v] = lit_sign_val(other_lit);
                trail[*trail_len] = other_lit;
                *trail_len += 1;
            }
            cur_node = next_node;
        }

        // Prepend `kept` list onto whatever was newly added to `watch_head[p_idx]`
        if kept_head != NO_IDX {
            // Find true tail (may have linked `next_node` on conflict)
            let mut t = kept_tail;
            while watch_next[t as usize] != NO_IDX {
                t = watch_next[t as usize];
            }
            watch_next[t as usize] = watch_head[p_idx];
            watch_head[p_idx] = kept_head;
        }

        let _ = false_lit;
        if conflict {
            return true;
        }
    }
    false
}

#[inline]
fn validate_i32_region(ptr: *const i32, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if ptr.is_null() || ((ptr as usize) & 3) != 0 {
        return false;
    }
    let Some(byte_len) = len.checked_mul(4) else {
        return false;
    };
    if byte_len > (isize::MAX as usize) {
        return false;
    }
    let Some(end) = (ptr as usize).checked_add(byte_len) else {
        return false;
    };
    #[cfg(target_arch = "wasm32")]
    {
        let mem_bytes = core::arch::wasm32::memory_size(0).saturating_mul(65536);
        if end > mem_bytes {
            return false;
        }
    }
    let _ = end;
    true
}

/// Zero-import WebAssembly independent RUP proof verifier.
///
/// # Safety
///
/// `formula_ptr` must point to `formula_len` readable `i32`s and `proof_ptr` to `proof_len`
/// readable `i32`s in linear memory. Temporary buffers are allocated from the dynamic bump
/// arena and fully released via `arena_restore` before returning.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_rup_verify_at(
    n_vars: u32,
    formula_ptr: *const i32,
    formula_len: usize,
    proof_ptr: *const i32,
    proof_len: usize,
) -> i32 {
    if !validate_i32_region(formula_ptr, formula_len)
        || !validate_i32_region(proof_ptr, proof_len)
    {
        return -1;
    }
    if n_vars > (i32::MAX as u32) {
        return -2;
    }
    let fstream = if formula_len == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(formula_ptr, formula_len)
    };
    let pstream = if proof_len == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(proof_ptr, proof_len)
    };

    let Some((f_clauses, f_lits)) = scan_stream(n_vars, fstream) else {
        return -2;
    };
    let Some((p_clauses, p_lits)) = scan_stream(n_vars, pstream) else {
        return -3;
    };
    if p_clauses == 0 {
        return -4;
    }

    let Some(total_clauses) = f_clauses.checked_add(p_clauses) else {
        return -8;
    };
    let Some(total_lits) = f_lits.checked_add(p_lits) else {
        return -8;
    };
    let nv = n_vars as usize;
    let Some(two_nv) = nv.checked_mul(2) else {
        return -8;
    };
    let Some(two_tc) = total_clauses.checked_mul(2) else {
        return -8;
    };

    let mark = arena_mark();
    let result = (|| -> i32 {
        let Some(lit_pool) = arena_alloc_u32(total_lits.max(1)) else {
            return -8;
        };
        let Some(cl_off) = arena_alloc_u32(total_clauses.max(1)) else {
            return -8;
        };
        let Some(cl_len) = arena_alloc_u32(total_clauses.max(1)) else {
            return -8;
        };
        let Some(watch_head) = arena_alloc_u32(two_nv.max(1)) else {
            return -8;
        };
        let Some(watch_next) = arena_alloc_u32(two_tc.max(1)) else {
            return -8;
        };
        let Some(assigns) = arena_alloc_u32(nv.max(1)) else {
            return -8;
        };
        let Some(trail) = arena_alloc_u32(nv.max(1)) else {
            return -8;
        };

        let mut wi = 0usize;
        while wi < two_nv {
            watch_head[wi] = NO_IDX;
            wi += 1;
        }
        let mut wn = 0usize;
        while wn < two_tc {
            watch_next[wn] = NO_IDX;
            wn += 1;
        }

        let mut pool_pos = 0usize;
        let mut cid_count = 0usize;
        let mut trail_len = 0usize;
        let mut qhead = 0usize;
        let mut base_unsat = false;

        // 1. Ingest formula clauses
        let mut idx = 0usize;
        while idx < fstream.len() {
            let start_pool = pool_pos;
            while fstream[idx] != 0 {
                let Some(lit) = dimacs_to_lit(fstream[idx], n_vars) else {
                    return -2;
                };
                lit_pool[pool_pos] = lit;
                pool_pos += 1;
                idx += 1;
            }
            idx += 1; // skip 0

            let Some(norm_len) = normalize_in_place(&mut lit_pool[start_pool..pool_pos]) else {
                pool_pos = start_pool;
                continue;
            };
            pool_pos = start_pool + norm_len;
            let cid = cid_count;
            cl_off[cid] = start_pool as u32;
            cl_len[cid] = norm_len as u32;
            cid_count += 1;

            if base_unsat {
                continue;
            }
            if norm_len == 0 {
                base_unsat = true;
            } else if norm_len == 1 {
                let l = lit_pool[start_pool];
                let lv = lit_val(assigns, l);
                if lv == A_FALSE {
                    base_unsat = true;
                } else if lv == A_UNDEF {
                    assigns[lit_var(l)] = lit_sign_val(l);
                    trail[trail_len] = l;
                    trail_len += 1;
                }
            } else {
                let l0 = lit_pool[start_pool];
                let l1 = lit_pool[start_pool + 1];
                let n0 = (cid << 1) as u32;
                let n1 = ((cid << 1) | 1) as u32;
                let h0 = lit_neg(l0) as usize;
                let h1 = lit_neg(l1) as usize;
                watch_next[n0 as usize] = watch_head[h0];
                watch_head[h0] = n0;
                watch_next[n1 as usize] = watch_head[h1];
                watch_head[h1] = n1;
            }
        }

        if !base_unsat
            && bcp_intrusive(
                lit_pool,
                cl_off,
                cl_len,
                watch_head,
                watch_next,
                assigns,
                trail,
                &mut trail_len,
                &mut qhead,
            )
        {
            base_unsat = true;
        }
        let mut base_len = trail_len;

        // 2. Verify every proof step in order
        let mut pidx = 0usize;
        let mut step_num = 0usize;
        let mut derived_empty = false;

        while pidx < pstream.len() {
            step_num += 1;
            let is_last = step_num == p_clauses;
            let start_pool = pool_pos;
            while pstream[pidx] != 0 {
                let Some(lit) = dimacs_to_lit(pstream[pidx], n_vars) else {
                    return -3;
                };
                lit_pool[pool_pos] = lit;
                pool_pos += 1;
                pidx += 1;
            }
            pidx += 1; // skip 0

            let Some(norm_len) = normalize_in_place(&mut lit_pool[start_pool..pool_pos]) else {
                pool_pos = start_pool;
                if is_last {
                    return -6;
                }
                continue;
            };
            pool_pos = start_pool + norm_len;

            if !base_unsat {
                let mut rup_ok = false;
                let mut li = 0usize;
                while li < norm_len {
                    let neg = lit_neg(lit_pool[start_pool + li]);
                    let lv = lit_val(assigns, neg);
                    if lv == A_FALSE {
                        rup_ok = true;
                        break;
                    }
                    if lv == A_UNDEF {
                        assigns[lit_var(neg)] = lit_sign_val(neg);
                        trail[trail_len] = neg;
                        trail_len += 1;
                    }
                    li += 1;
                }
                if !rup_ok {
                    let mut local_qh = base_len;
                    rup_ok = bcp_intrusive(
                        lit_pool,
                        cl_off,
                        cl_len,
                        watch_head,
                        watch_next,
                        assigns,
                        trail,
                        &mut trail_len,
                        &mut local_qh,
                    );
                }
                // Always unwind assumptions
                while trail_len > base_len {
                    trail_len -= 1;
                    assigns[lit_var(trail[trail_len])] = A_UNDEF;
                }
                if !rup_ok {
                    return -5;
                }
            }

            if norm_len == 0 {
                derived_empty = true;
                if !is_last {
                    return -7;
                }
                break;
            }

            let cid = cid_count;
            cl_off[cid] = start_pool as u32;
            cl_len[cid] = norm_len as u32;
            cid_count += 1;

            if !base_unsat {
                // Maintain 2-watched-literal invariant against already-propagated level-0 units:
                // partition UNDEF literals to the front; promote to L0 unit if exactly 1 UNDEF!
                let mut satisfied_l0 = false;
                let mut undef_count = 0usize;
                let mut k = 0usize;
                while k < norm_len {
                    let lk = lit_pool[start_pool + k];
                    let lv = lit_val(assigns, lk);
                    if lv == A_TRUE {
                        satisfied_l0 = true;
                        break;
                    }
                    if lv == A_UNDEF {
                        let tmp = lit_pool[start_pool + undef_count];
                        lit_pool[start_pool + undef_count] = lk;
                        lit_pool[start_pool + k] = tmp;
                        undef_count += 1;
                    }
                    k += 1;
                }

                if !satisfied_l0 {
                    if undef_count == 0 {
                        base_unsat = true;
                    } else if undef_count == 1 {
                        let u = lit_pool[start_pool];
                        assigns[lit_var(u)] = lit_sign_val(u);
                        trail[trail_len] = u;
                        trail_len += 1;
                        let mut bq = base_len;
                        if bcp_intrusive(
                            lit_pool,
                            cl_off,
                            cl_len,
                            watch_head,
                            watch_next,
                            assigns,
                            trail,
                            &mut trail_len,
                            &mut bq,
                        ) {
                            base_unsat = true;
                        }
                        base_len = trail_len;
                    } else {
                        let l0 = lit_pool[start_pool];
                        let l1 = lit_pool[start_pool + 1];
                        let n0 = (cid << 1) as u32;
                        let n1 = ((cid << 1) | 1) as u32;
                        let h0 = lit_neg(l0) as usize;
                        let h1 = lit_neg(l1) as usize;
                        watch_next[n0 as usize] = watch_head[h0];
                        watch_head[h0] = n0;
                        watch_next[n1 as usize] = watch_head[h1];
                        watch_head[h1] = n1;
                    }
                }
            }
        }

        if derived_empty { 1 } else { -6 }
    })();

    arena_restore(mark);
    result
}
