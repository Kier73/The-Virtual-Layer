//! Zero-Import `wasm32-unknown-unknown` Universal Ternary Q16.16 Binary-Attention Transformer Core.
//!
//! Zero host imports (`WebAssembly.Module.imports(mod).length === 0`), zero floats (`no_std`).
//! Bit-exact (0 LSB) to `vl-core`, Python `HardenedUniversalQ16Transformer`, and `universal_q16_rup_core.v`.

const Q16_ONE: i32 = 65536;

#[inline]
fn q16_relu(z: i32) -> i32 {
    if z > 0 { z } else { 0 }
}

#[inline]
fn q16_heaviside(z: i32) -> i32 {
    q16_relu(z.wrapping_add(Q16_ONE)).wrapping_sub(q16_relu(z))
}

#[inline]
fn q16_clamp_unit(z: i32) -> i32 {
    q16_relu(z).wrapping_sub(q16_relu(z.wrapping_sub(Q16_ONE)))
}

/// Zero-import linear-memory Universal Q16.16 Binary-Attention Transformer block.
///
/// Uses a caller-provided `u_acc_scratch` buffer of `2 * n_vars` `i32`s (allocated via
/// `vl_wasm_arena_alloc`) so this kernel requires ZERO heap allocator and ZERO host imports!
/// Returns `0` on success (writing `a_out` and `*conf_out_ptr`), or a negative error code.
///
/// # Safety
/// All pointers must point into valid, non-overlapping WebAssembly linear memory ranges.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_universal_q16_rup_block_at(
    n_vars: u32,
    n_clauses: u32,
    a_in_ptr: *const i32,
    conf_in: i32,
    clause_lits_ptr: *const u8,
    clause_active_ptr: *const u8,
    u_acc_scratch_ptr: *mut i32,
    a_out_ptr: *mut i32,
    conf_out_ptr: *mut i32,
) -> i32 {
    let nv = n_vars as usize;
    let nc = n_clauses as usize;
    if nv == 0 {
        return -1;
    }
    let Some(l) = nv.checked_mul(2) else {
        return -2;
    };
    let Some(sum_bound) = 1usize.checked_add(nc).and_then(|x| x.checked_add(nv)) else {
        return -2;
    };
    if l >= 32768 || sum_bound >= 32768 {
        return -3;
    }
    let Some(cl_total) = nc.checked_mul(l) else {
        return -2;
    };
    if a_in_ptr.is_null()
        || u_acc_scratch_ptr.is_null()
        || a_out_ptr.is_null()
        || conf_out_ptr.is_null()
    {
        return -10;
    }
    if nc > 0 && (clause_lits_ptr.is_null() || clause_active_ptr.is_null()) {
        return -10;
    }

    let a_in = core::slice::from_raw_parts(a_in_ptr, l);
    // Enforce Lean-proved overflow-free Q16 unit-interval domain (`VLMath.Phase1Hardening`)
    if conf_in < 0 || conf_in > Q16_ONE {
        return -5;
    }
    let mut chk = 0;
    while chk < l {
        let v = a_in[chk];
        if v < 0 || v > Q16_ONE {
            return -5;
        }
        chk += 1;
    }
    let clause_lits = if cl_total == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(clause_lits_ptr, cl_total)
    };
    let clause_active = if nc == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(clause_active_ptr, nc)
    };
    let u_acc = core::slice::from_raw_parts_mut(u_acc_scratch_ptr, l);
    let a_out = core::slice::from_raw_parts_mut(a_out_ptr, l);

    let mut i = 0;
    while i < l {
        u_acc[i] = 0;
        i += 1;
    }

    let mut c_direct: i32 = 0;
    let mut j = 0;
    while j < nc {
        if clause_active[j] != 0 {
            let base = j * l;
            let mut f_q16: i32 = 0;
            let mut k_q16: i32 = 0;
            let mut ii = 0;
            while ii < l {
                if clause_lits[base + (ii ^ 1)] != 0 {
                    f_q16 = f_q16.wrapping_add(a_in[ii]);
                }
                if clause_lits[base + ii] != 0 {
                    k_q16 = k_q16.wrapping_add(Q16_ONE);
                }
                ii += 1;
            }
            let s_a = f_q16.wrapping_sub(k_q16).wrapping_add(Q16_ONE);
            let s_b = f_q16.wrapping_sub(k_q16);
            let attn_a = q16_heaviside(s_a);
            let attn_b = q16_heaviside(s_b);
            let mut kk = 0;
            while kk < l {
                if clause_lits[base + kk] != 0 {
                    u_acc[kk] = u_acc[kk].wrapping_add(attn_a);
                }
                kk += 1;
            }
            c_direct = c_direct.wrapping_add(attn_b);
        }
        j += 1;
    }

    let mut ii = 0;
    while ii < l {
        let u_sat = q16_clamp_unit(u_acc[ii]);
        let delta_a = q16_relu(u_sat.wrapping_sub(a_in[ii ^ 1]));
        let inside = Q16_ONE.wrapping_sub(a_in[ii].wrapping_add(delta_a));
        a_out[ii] = Q16_ONE.wrapping_sub(q16_relu(inside));
        ii += 1;
    }

    let mut c_var: i32 = 0;
    let mut v = 0;
    while v < nv {
        let s = a_out[2 * v].wrapping_add(a_out[2 * v + 1]).wrapping_sub(Q16_ONE);
        c_var = c_var.wrapping_add(q16_relu(s));
        v += 1;
    }

    *conf_out_ptr = q16_clamp_unit(conf_in.wrapping_add(c_direct).wrapping_add(c_var));
    0
}
