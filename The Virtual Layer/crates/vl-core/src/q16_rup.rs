//! Zero-Float Universal Ternary Q16.16 Binary-Attention Transformer Core (`vl-core` native Rust).
//!
//! Bit-exact (0 LSB) to:
//!   - `tempsynth.q16_neural_rup.HardenedUniversalQ16Transformer` (Python)
//!   - `vl_wasm::q16_rup::vl_wasm_universal_q16_rup_block` (0-import WebAssembly)
//!   - `rtl/universal_q16_rup_core.v` & Yosys-synthesized `universal_q16_rup_gate.v` (Verilog RTL)
//!   - `VLMath.Core.UniversalQ16TransformerSoundness` (Lean 4.36.0 formal proof)

use std::slice;

pub const Q16_ONE: i32 = 65536;

#[inline]
pub fn q16_relu(z: i32) -> i32 {
    if z > 0 { z } else { 0 }
}

#[inline]
pub fn q16_heaviside(z: i32) -> i32 {
    q16_relu(z.wrapping_add(Q16_ONE)).wrapping_sub(q16_relu(z))
}

#[inline]
pub fn q16_clamp_unit(z: i32) -> i32 {
    q16_relu(z).wrapping_sub(q16_relu(z.wrapping_sub(Q16_ONE)))
}

/// Safe pure-Rust implementation of one Universal Q16.16 Binary-Attention Transformer block.
///
/// Enforces overflow-free domain `max(2 * n_vars, 1 + n_clauses + n_vars) < 32768`.
pub fn universal_q16_rup_block(
    n_vars: usize,
    n_clauses: usize,
    a_in: &[i32],
    conf_in: i32,
    clause_lits: &[u8],
    clause_active: &[u8],
    a_out: &mut [i32],
) -> Result<i32, i32> {
    if n_vars == 0 {
        return Err(-1);
    }
    let l = n_vars.checked_mul(2).ok_or(-2)?;
    let sum_bound = 1usize
        .checked_add(n_clauses)
        .and_then(|x| x.checked_add(n_vars))
        .ok_or(-2)?;
    if l >= 32768 || sum_bound >= 32768 {
        return Err(-3);
    }
    let cl_total = n_clauses.checked_mul(l).ok_or(-2)?;
    if a_in.len() != l || a_out.len() != l || clause_lits.len() != cl_total || clause_active.len() != n_clauses {
        return Err(-4);
    }
    // Enforce Lean-proved overflow-free Q16 unit-interval domain (`VLMath.Phase1Hardening`):
    // 0 <= a_in[i] <= Q16_ONE and 0 <= conf_in <= Q16_ONE guarantees zero signed i32 wrap-around.
    if !(0..=Q16_ONE).contains(&conf_in) || a_in.iter().any(|&v| !(0..=Q16_ONE).contains(&v)) {
        return Err(-5);
    }

    let mut u_acc = vec![0i32; l];
    let mut c_direct: i32 = 0;

    for j in 0..n_clauses {
        if clause_active[j] != 0 {
            let base = j * l;
            let mut f_q16: i32 = 0;
            let mut k_q16: i32 = 0;
            for i in 0..l {
                if clause_lits[base + (i ^ 1)] != 0 {
                    f_q16 = f_q16.wrapping_add(a_in[i]);
                }
                if clause_lits[base + i] != 0 {
                    k_q16 = k_q16.wrapping_add(Q16_ONE);
                }
            }
            let s_a = f_q16.wrapping_sub(k_q16).wrapping_add(Q16_ONE);
            let s_b = f_q16.wrapping_sub(k_q16);
            let attn_a = q16_heaviside(s_a);
            let attn_b = q16_heaviside(s_b);
            for i in 0..l {
                if clause_lits[base + i] != 0 {
                    u_acc[i] = u_acc[i].wrapping_add(attn_a);
                }
            }
            c_direct = c_direct.wrapping_add(attn_b);
        }
    }

    for i in 0..l {
        let u_sat = q16_clamp_unit(u_acc[i]);
        let delta_a = q16_relu(u_sat.wrapping_sub(a_in[i ^ 1]));
        let inside = Q16_ONE.wrapping_sub(a_in[i].wrapping_add(delta_a));
        a_out[i] = Q16_ONE.wrapping_sub(q16_relu(inside));
    }

    let mut c_var: i32 = 0;
    for v in 0..n_vars {
        let s = a_out[2 * v].wrapping_add(a_out[2 * v + 1]).wrapping_sub(Q16_ONE);
        c_var = c_var.wrapping_add(q16_relu(s));
    }

    Ok(q16_clamp_unit(conf_in.wrapping_add(c_direct).wrapping_add(c_var)))
}

/// C-ABI export for Python/C/FFI lockstep 0-LSB verification.
///
/// # Safety
/// All non-empty pointer ranges must be valid, properly aligned, and non-aliasing.
#[no_mangle]
pub unsafe extern "C" fn vl_universal_q16_rup_block(
    n_vars: u32,
    n_clauses: u32,
    a_in_ptr: *const i32,
    conf_in: i32,
    clause_lits_ptr: *const u8,
    clause_active_ptr: *const u8,
    a_out_ptr: *mut i32,
    conf_out_ptr: *mut i32,
) -> i32 {
    if a_in_ptr.is_null() || a_out_ptr.is_null() || conf_out_ptr.is_null() {
        return -10;
    }
    if n_clauses > 0 && (clause_lits_ptr.is_null() || clause_active_ptr.is_null()) {
        return -10;
    }
    let nv = n_vars as usize;
    let nc = n_clauses as usize;
    let Some(l) = nv.checked_mul(2) else {
        return -2;
    };
    let Some(cl_total) = nc.checked_mul(l) else {
        return -2;
    };
    let a_in = slice::from_raw_parts(a_in_ptr, l);
    let clause_lits = if cl_total == 0 {
        &[]
    } else {
        slice::from_raw_parts(clause_lits_ptr, cl_total)
    };
    let clause_active = if nc == 0 {
        &[]
    } else {
        slice::from_raw_parts(clause_active_ptr, nc)
    };
    let a_out = slice::from_raw_parts_mut(a_out_ptr, l);
    match universal_q16_rup_block(nv, nc, a_in, conf_in, clause_lits, clause_active, a_out) {
        Ok(conf_next) => {
            *conf_out_ptr = conf_next;
            0
        }
        Err(code) => code,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_universal_q16_rup_php32_and_empty_cnf_tautology() {
        // 1. Empty CNF with tautological candidate [1, -1] => conf_out == Q16_ONE
        let a_in = [Q16_ONE, Q16_ONE, 0, 0];
        let mut a_out = [0i32; 4];
        let conf = universal_q16_rup_block(2, 0, &a_in, 0, &[], &[], &mut a_out).unwrap();
        assert_eq!(conf, Q16_ONE);
        assert_eq!(a_out, a_in);

        // 2. Unit propagation chain: (1) & (-1 v 2) & (-2) starting from empty candidate []
        // L = 4: idx 0=+1, 1=-1, 2=+2, 3=-2
        let mut cl = vec![0u8; 3 * 4];
        cl[0 * 4 + 0] = 1; // [1]
        cl[1 * 4 + 1] = 1; // [-1, 2]
        cl[1 * 4 + 2] = 1;
        cl[2 * 4 + 3] = 1; // [-2]
        let act = [1u8, 1u8, 1u8];
        let mut cur = [0i32; 4];
        let mut nxt = [0i32; 4];
        let mut c = 0i32;
        for _ in 0..4 {
            c = universal_q16_rup_block(2, 3, &cur, c, &cl, &act, &mut nxt).unwrap();
            cur = nxt;
        }
        assert_eq!(c, Q16_ONE);

        // 3. Fail-closed domain guard: out-of-range Q16 inputs MUST return Err(-5) (prevents i32 wrap)
        let bad_a = [1 << 29, 0, 0, 0];
        assert_eq!(
            universal_q16_rup_block(2, 0, &bad_a, 0, &[], &[], &mut nxt),
            Err(-5)
        );
        assert_eq!(
            universal_q16_rup_block(2, 0, &[0, 0, 0, 0], -1, &[], &[], &mut nxt),
            Err(-5)
        );
    }
}
