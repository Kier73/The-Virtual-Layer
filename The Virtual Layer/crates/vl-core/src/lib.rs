//! `vl-core` — Zero-dependency native Rust nucleus for **The Virtual Layer**.
//!
//! Governing invariants:
//! 1. Zero external crates: deterministic compilation across Windows, Linux, and WASM substrates.
//! 2. Contiguous raw-pointer C-ABI: eliminates Python list-marshalling overhead (`O(1)` zero-copy handoff).
//! 3. Dual-derivation verification: affine and non-linear jumps cross-check independent algebraic paths
//!    or return explicit negative error codes on invalid parameters / non-finite IEEE-754 inputs.

use std::slice;

// ============================================================================
// 1. FIPS 180-4 SHA-256 & Domain-Separated Canonical Digests
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone, Copy)]
pub struct Sha256State {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256State {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256State {
    pub const fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    #[inline]
    fn compress_block(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = self.h[0];
        let mut b = self.h[1];
        let mut c = self.h[2];
        let mut d = self.h[3];
        let mut e = self.h[4];
        let mut f = self.h[5];
        let mut g = self.h[6];
        let mut h = self.h[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = core::cmp::min(64 - self.buf_len, data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress_block(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress_block(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for slot in &mut self.buf[self.buf_len..64] {
                *slot = 0;
            }
            let blk = self.buf;
            self.compress_block(&blk);
            self.buf_len = 0;
        }
        for slot in &mut self.buf[self.buf_len..56] {
            *slot = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        self.compress_block(&blk);

        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut st = Sha256State::new();
    st.update(data);
    st.finalize()
}

pub fn domain_sha256_bytes(domain: &[u8], payload: &[u8]) -> Result<[u8; 32], i32> {
    if domain.is_empty() || domain.contains(&0u8) {
        return Err(-2);
    }
    let mut st = Sha256State::new();
    st.update(domain);
    st.update(&[0u8]);
    st.update(payload);
    Ok(st.finalize())
}

/// Compute the 32-byte FIPS 180-4 SHA-256 digest over `len` bytes at `data_ptr`.
///
/// # Safety
///
/// `out32_ptr` must be non-null and valid for 32 writable bytes. When `len > 0`, `data_ptr`
/// must be non-null, valid for `len` readable bytes, and disjoint from `out32_ptr..out32_ptr+32`.
#[no_mangle]
pub unsafe extern "C" fn vl_sha256(data_ptr: *const u8, len: usize, out32_ptr: *mut u8) -> i32 {
    if out32_ptr.is_null() || (len > 0 && data_ptr.is_null()) {
        return -1;
    }
    let data = if len > 0 {
        slice::from_raw_parts(data_ptr, len)
    } else {
        &[]
    };
    let digest = sha256_bytes(data);
    slice::from_raw_parts_mut(out32_ptr, 32).copy_from_slice(&digest);
    0
}

/// Compute the domain-separated SHA-256 digest `SHA256(domain || 0x00 || payload)`.
///
/// # Safety
///
/// `out32_ptr` must be valid for 32 writable bytes, `domain_ptr` must be valid for `domain_len`
/// readable bytes, and when `payload_len > 0`, `payload_ptr` must be valid for `payload_len`
/// readable bytes. `out32_ptr` must not alias input slices.
#[no_mangle]
pub unsafe extern "C" fn vl_domain_sha256(
    domain_ptr: *const u8,
    domain_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    out32_ptr: *mut u8,
) -> i32 {
    if out32_ptr.is_null() || domain_ptr.is_null() || (payload_len > 0 && payload_ptr.is_null()) {
        return -1;
    }
    let domain = slice::from_raw_parts(domain_ptr, domain_len);
    let payload = if payload_len > 0 {
        slice::from_raw_parts(payload_ptr, payload_len)
    } else {
        &[]
    };
    match domain_sha256_bytes(domain, payload) {
        Ok(dg) => {
            slice::from_raw_parts_mut(out32_ptr, 32).copy_from_slice(&dg);
            0
        }
        Err(code) => code,
    }
}

// ============================================================================
// 2. Kleene K3 Guard Logic (0 = FALSE, 1 = UNKNOWN, 2 = TRUE)
// ============================================================================

#[inline]
pub const fn k3_not(a: u8) -> u8 {
    match a {
        0 => 2,
        1 => 1,
        2 => 0,
        _ => 255,
    }
}

#[inline]
pub const fn k3_and(a: u8, b: u8) -> u8 {
    if a > 2 || b > 2 {
        return 255;
    }
    if a < b {
        a
    } else {
        b
    }
}

#[inline]
pub const fn k3_or(a: u8, b: u8) -> u8 {
    if a > 2 || b > 2 {
        return 255;
    }
    if a > b {
        a
    } else {
        b
    }
}

#[no_mangle]
pub extern "C" fn vl_k3_eval(op: u8, a: u8, b: u8) -> u8 {
    match op {
        0 => k3_not(a),
        1 => k3_and(a, b),
        2 => k3_or(a, b),
        _ => 255,
    }
}

/// Three-valued interval threshold guard `[lo, hi] <= tau`:
/// - `2` (`TRUE`) if `hi <= tau`
/// - `0` (`FALSE`) if `lo > tau`
/// - `1` (`UNKNOWN`) if `lo <= tau < hi` (uncertainty never guesses!)
/// - `255` on invalid/NaN bounds or `lo > hi`.
#[no_mangle]
pub extern "C" fn vl_k3_guard_interval_f64(lo: f64, hi: f64, tau: f64) -> u8 {
    if !lo.is_finite() || !hi.is_finite() || !tau.is_finite() || lo > hi {
        return 255;
    }
    if hi <= tau {
        2
    } else if lo > tau {
        0
    } else {
        1
    }
}

// ============================================================================
// 3. Dual-Derivation Affine Orbit Jump (`O(log n)` over Z/mZ)
// ============================================================================

#[inline]
pub fn lcg_jump_monoid_u64(a: u64, c: u64, modulus: u64, x0: u64, steps: u64) -> u64 {
    if modulus < 2 {
        return 0;
    }
    let m = modulus as u128;
    let mut acc_a: u128 = 1;
    let mut acc_b: u128 = 0;
    let mut cur_a: u128 = (a as u128) % m;
    let mut cur_b: u128 = (c as u128) % m;
    let mut n = steps;
    while n > 0 {
        if (n & 1) == 1 {
            acc_a = (cur_a * acc_a) % m;
            acc_b = (cur_a * acc_b + cur_b) % m;
        }
        cur_b = (cur_a * cur_b + cur_b) % m;
        cur_a = (cur_a * cur_a) % m;
        n >>= 1;
    }
    ((acc_a * ((x0 as u128) % m) + acc_b) % m) as u64
}

#[inline]
pub fn lcg_jump_matrix_u64(a: u64, c: u64, modulus: u64, x0: u64, steps: u64) -> u64 {
    if modulus < 2 {
        return 0;
    }
    let m = modulus as u128;
    // Homogeneous 2x2 upper-triangular matrix [[m00, m01], [0, 1]]
    let mut r00: u128 = 1;
    let mut r01: u128 = 0;
    let mut p00: u128 = (a as u128) % m;
    let mut p01: u128 = (c as u128) % m;
    let mut n = steps;
    while n > 0 {
        if (n & 1) == 1 {
            // R = R * P: [[r00*p00, r00*p01 + r01], [0, 1]]
            let nr00 = (r00 * p00) % m;
            let nr01 = (r00 * p01 + r01) % m;
            r00 = nr00;
            r01 = nr01;
        }
        let np00 = (p00 * p00) % m;
        let np01 = (p00 * p01 + p01) % m;
        p00 = np00;
        p01 = np01;
        n >>= 1;
    }
    ((r00 * ((x0 as u128) % m) + r01) % m) as u64
}

#[no_mangle]
pub extern "C" fn vl_lcg_jump_u64(a: u64, c: u64, modulus: u64, x0: u64, steps: u64) -> u64 {
    lcg_jump_monoid_u64(a, c, modulus, x0, steps)
}

/// Dual-derivation LCG jump cross-checking affine monoid squaring against homogeneous 2x2 matrix squaring.
///
/// # Safety
///
/// When non-null, `out_ptr` must be properly aligned and valid for writing one `u64`.
#[no_mangle]
pub unsafe extern "C" fn vl_lcg_jump_dual_u64(
    a: u64,
    c: u64,
    modulus: u64,
    x0: u64,
    steps: u64,
    out_ptr: *mut u64,
) -> i32 {
    if out_ptr.is_null() {
        return -1;
    }
    if modulus < 2 {
        return -2;
    }
    let y_monoid = lcg_jump_monoid_u64(a, c, modulus, x0, steps);
    let y_matrix = lcg_jump_matrix_u64(a, c, modulus, x0, steps);
    if y_monoid != y_matrix {
        return -3;
    }
    *out_ptr = y_monoid;
    0
}

// ============================================================================
// 4. Non-Linear Word32 Reversible Cubic Shear (`O(1)` Closed-Form & Inverse)
//    E_k(x) = (x + k * (x & 0xFFFF)^3) mod 2^32, valid iff 2^16 | k
// ============================================================================

#[inline]
pub const fn reversible_shear_jump_u32(x: u32, k: u32, steps: i64) -> Result<u32, i32> {
    if (k & 0xFFFF) != 0 {
        return Err(-2); // Non-bijective shear refused!
    }
    let low = (x & 0xFFFF) as u64;
    let cube = low.wrapping_mul(low).wrapping_mul(low) & 0xFFFF_FFFF;
    let steps_mod = (steps as i128).rem_euclid(1i128 << 32) as u64;
    let total_k = (k as u64).wrapping_mul(steps_mod) & 0xFFFF_FFFF;
    let delta = total_k.wrapping_mul(cube) & 0xFFFF_FFFF;
    Ok((x as u64).wrapping_add(delta) as u32)
}

/// Evaluate `steps` iterations (forward or inverse) of the bijective Word32 cubic shear `E_k`.
///
/// # Safety
///
/// When non-null, `out_ptr` must be properly aligned and valid for writing one `u32`.
#[no_mangle]
pub unsafe extern "C" fn vl_reversible_shear_jump_u32(
    x: u32,
    k: u32,
    steps: i64,
    out_ptr: *mut u32,
) -> i32 {
    if out_ptr.is_null() {
        return -1;
    }
    match reversible_shear_jump_u32(x, k, steps) {
        Ok(y) => {
            *out_ptr = y;
            0
        }
        Err(code) => code,
    }
}

// ============================================================================
// 5. Four-Russians SIMD-Friendly GF(2) Bit-Matrix Affine Engine (`w <= 1024`)
//    State `x` has `w = 64 * n_words` bits (`1 <= n_words <= 16`).
//    Column-major `a_cols` has `w * n_words` u64s: column `j` is `a_cols[j*W..(j+1)*W]`.
// ============================================================================

const MAX_GF2_WORDS: usize = 16;

/// Transpose a `w x w` (`w = 64 * n_words`) GF(2) bit-matrix between row-major and column-major.
pub fn gf2_transpose_u64(src: &[u64], n_words: usize, dst: &mut [u64]) -> i32 {
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let w = 64 * n_words;
    if src.len() < w * n_words || dst.len() < w * n_words {
        return -1;
    }
    for slot in &mut dst[..w * n_words] {
        *slot = 0;
    }
    for i in 0..w {
        let row = &src[i * n_words..(i + 1) * n_words];
        let i_word = i >> 6;
        let i_mask = 1u64 << (i & 63);
        for (u, &row_word) in row.iter().enumerate().take(n_words) {
            let mut bits = row_word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                let j = (u << 6) + b;
                dst[j * n_words + i_word] |= i_mask;
                bits &= bits - 1;
            }
        }
    }
    0
}

#[inline]
fn gf2_apply_col_major(a_cols: &[u64], b: &[u64], x: &[u64], n_words: usize, out: &mut [u64]) {
    out[..n_words].copy_from_slice(&b[..n_words]);
    for (u, &x_word) in x.iter().enumerate().take(n_words) {
        let mut bits = x_word;
        let base_j = u << 6;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let col = &a_cols[(base_j + tz) * n_words..(base_j + tz + 1) * n_words];
            for k in 0..n_words {
                out[k] ^= col[k];
            }
            bits &= bits - 1;
        }
    }
}

/// Const-generic SIMD-autovectorizable 8-bit Four-Russians composition for common widths (`W in {1,2,4,8}`).
#[inline]
fn gf2_compose_const<const W: usize>(
    a2_cols: &[[u64; W]],
    b2: &[u64; W],
    a1_cols: &[[u64; W]],
    b1: &[u64; W],
    out_cols: &mut [[u64; W]],
    out_b: &mut [u64; W],
) {
    let w = 64 * W;
    for slot in &mut out_cols[..w] {
        *slot = [0u64; W];
    }
    *out_b = *b2;

    let mut lut = [[0u64; W]; 256];

    for word_idx in 0..W {
        let b1_word = b1[word_idx];
        for byte_idx in 0..8usize {
            let byte_shift = byte_idx << 3;
            let base_bit = (word_idx << 6) + (byte_idx << 3);

            lut[0] = [0u64; W];
            for bit in 0..8usize {
                let step = 1usize << bit;
                let col = a2_cols[base_bit + bit];
                let (lo, hi) = lut.split_at_mut(step);
                for prev in 0..step {
                    let mut acc = lo[prev];
                    for u in 0..W {
                        acc[u] ^= col[u];
                    }
                    hi[prev] = acc;
                }
            }

            for k in 0..w {
                let byte_val = ((a1_cols[k][word_idx] >> byte_shift) & 0xFF) as usize;
                let src = lut[byte_val];
                let dst = &mut out_cols[k];
                for u in 0..W {
                    dst[u] ^= src[u];
                }
            }

            let b_byte = ((b1_word >> byte_shift) & 0xFF) as usize;
            let src_b = lut[b_byte];
            for u in 0..W {
                out_b[u] ^= src_b[u];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gf2_compose_w8_avx2(
    a2_cols: &[[u64; 8]],
    b2: &[u64; 8],
    a1_cols: &[[u64; 8]],
    b1: &[u64; 8],
    out_cols: &mut [[u64; 8]],
    out_b: &mut [u64; 8],
) {
    use core::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    for k in 0..512usize {
        let p = out_cols.as_mut_ptr().add(k) as *mut __m256i;
        _mm256_storeu_si256(p, zero);
        _mm256_storeu_si256(p.add(1), zero);
    }
    *out_b = *b2;

    // 16 nibble tables per 64-bit word: 16 * 16 * 64B = 16 KiB total -> 100% resident in L1D cache!
    let mut lut_lo = [[zero; 16]; 16];
    let mut lut_hi = [[zero; 16]; 16];

    for (word_idx, &bw) in b1.iter().enumerate() {
        for nib in 0..16usize {
            let base_col = (word_idx << 6) + (nib << 2);
            let tbl_lo = lut_lo.get_unchecked_mut(nib);
            let tbl_hi = lut_hi.get_unchecked_mut(nib);
            *tbl_lo.get_unchecked_mut(0) = zero;
            *tbl_hi.get_unchecked_mut(0) = zero;
            for bit in 0..4usize {
                let step = 1usize << bit;
                let c_ptr = a2_cols.as_ptr().add(base_col + bit) as *const __m256i;
                let c_lo = _mm256_loadu_si256(c_ptr);
                let c_hi = _mm256_loadu_si256(c_ptr.add(1));
                for prev in 0..step {
                    let prev_lo = *tbl_lo.get_unchecked(prev);
                    let prev_hi = *tbl_hi.get_unchecked(prev);
                    *tbl_lo.get_unchecked_mut(step + prev) = _mm256_xor_si256(prev_lo, c_lo);
                    *tbl_hi.get_unchecked_mut(step + prev) = _mm256_xor_si256(prev_hi, c_hi);
                }
            }
        }

        for k in 0..512usize {
            let w = (*a1_cols.get_unchecked(k))[word_idx];
            if w == 0 {
                continue;
            }
            let p = out_cols.as_mut_ptr().add(k) as *mut __m256i;
            let mut acc_lo = _mm256_loadu_si256(p);
            let mut acc_hi = _mm256_loadu_si256(p.add(1));
            for nib in 0..16usize {
                let idx = ((w >> (nib << 2)) & 0xF) as usize;
                acc_lo = _mm256_xor_si256(acc_lo, *lut_lo.get_unchecked(nib).get_unchecked(idx));
                acc_hi = _mm256_xor_si256(acc_hi, *lut_hi.get_unchecked(nib).get_unchecked(idx));
            }
            _mm256_storeu_si256(p, acc_lo);
            _mm256_storeu_si256(p.add(1), acc_hi);
        }

        if bw != 0 {
            let ob_ptr = out_b.as_mut_ptr() as *mut __m256i;
            let mut acc_lo = _mm256_loadu_si256(ob_ptr);
            let mut acc_hi = _mm256_loadu_si256(ob_ptr.add(1));
            for nib in 0..16usize {
                let idx = ((bw >> (nib << 2)) & 0xF) as usize;
                acc_lo = _mm256_xor_si256(acc_lo, *lut_lo.get_unchecked(nib).get_unchecked(idx));
                acc_hi = _mm256_xor_si256(acc_hi, *lut_hi.get_unchecked(nib).get_unchecked(idx));
            }
            _mm256_storeu_si256(ob_ptr, acc_lo);
            _mm256_storeu_si256(ob_ptr.add(1), acc_hi);
        }
    }
}

/// Compose `(A2, b2) o (A1, b1) = (A2 * A1, A2 * b1 ^ b2)` using 8-bit Four-Russians lookup tables.
pub fn gf2_compose_four_russians(
    a2_cols: &[u64],
    b2: &[u64],
    a1_cols: &[u64],
    b1: &[u64],
    n_words: usize,
    out_cols: &mut [u64],
    out_b: &mut [u64],
) {
    match n_words {
        1 => unsafe {
            gf2_compose_const::<1>(
                slice::from_raw_parts(a2_cols.as_ptr() as *const [u64; 1], 64),
                &*(b2.as_ptr() as *const [u64; 1]),
                slice::from_raw_parts(a1_cols.as_ptr() as *const [u64; 1], 64),
                &*(b1.as_ptr() as *const [u64; 1]),
                slice::from_raw_parts_mut(out_cols.as_mut_ptr() as *mut [u64; 1], 64),
                &mut *(out_b.as_mut_ptr() as *mut [u64; 1]),
            );
            return;
        },
        2 => unsafe {
            gf2_compose_const::<2>(
                slice::from_raw_parts(a2_cols.as_ptr() as *const [u64; 2], 128),
                &*(b2.as_ptr() as *const [u64; 2]),
                slice::from_raw_parts(a1_cols.as_ptr() as *const [u64; 2], 128),
                &*(b1.as_ptr() as *const [u64; 2]),
                slice::from_raw_parts_mut(out_cols.as_mut_ptr() as *mut [u64; 2], 128),
                &mut *(out_b.as_mut_ptr() as *mut [u64; 2]),
            );
            return;
        },
        4 => unsafe {
            gf2_compose_const::<4>(
                slice::from_raw_parts(a2_cols.as_ptr() as *const [u64; 4], 256),
                &*(b2.as_ptr() as *const [u64; 4]),
                slice::from_raw_parts(a1_cols.as_ptr() as *const [u64; 4], 256),
                &*(b1.as_ptr() as *const [u64; 4]),
                slice::from_raw_parts_mut(out_cols.as_mut_ptr() as *mut [u64; 4], 256),
                &mut *(out_b.as_mut_ptr() as *mut [u64; 4]),
            );
            return;
        },
        8 => unsafe {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    gf2_compose_w8_avx2(
                        slice::from_raw_parts(a2_cols.as_ptr() as *const [u64; 8], 512),
                        &*(b2.as_ptr() as *const [u64; 8]),
                        slice::from_raw_parts(a1_cols.as_ptr() as *const [u64; 8], 512),
                        &*(b1.as_ptr() as *const [u64; 8]),
                        slice::from_raw_parts_mut(out_cols.as_mut_ptr() as *mut [u64; 8], 512),
                        &mut *(out_b.as_mut_ptr() as *mut [u64; 8]),
                    );
                    return;
                }
            }
            gf2_compose_const::<8>(
                slice::from_raw_parts(a2_cols.as_ptr() as *const [u64; 8], 512),
                &*(b2.as_ptr() as *const [u64; 8]),
                slice::from_raw_parts(a1_cols.as_ptr() as *const [u64; 8], 512),
                &*(b1.as_ptr() as *const [u64; 8]),
                slice::from_raw_parts_mut(out_cols.as_mut_ptr() as *mut [u64; 8], 512),
                &mut *(out_b.as_mut_ptr() as *mut [u64; 8]),
            );
            return;
        },
        _ => {}
    }

    let w = 64 * n_words;
    for slot in &mut out_cols[..w * n_words] {
        *slot = 0;
    }
    out_b[..n_words].copy_from_slice(&b2[..n_words]);

    let mut lut = [[0u64; MAX_GF2_WORDS]; 256];
    let n_bytes = 8 * n_words;

    for g in 0..n_bytes {
        let word_idx = g >> 3;
        let byte_shift = (g & 7) << 3;
        let base_bit = g << 3;

        for bit in 0..8usize {
            let step = 1usize << bit;
            let col = &a2_cols[(base_bit + bit) * n_words..(base_bit + bit + 1) * n_words];
            let (lo, hi) = lut.split_at_mut(step);
            for prev in 0..step {
                for u in 0..n_words {
                    hi[prev][u] = lo[prev][u] ^ col[u];
                }
            }
        }

        for k in 0..w {
            let byte_val = ((a1_cols[k * n_words + word_idx] >> byte_shift) & 0xFF) as usize;
            if byte_val != 0 {
                let src_row = &lut[byte_val];
                let dst_col = &mut out_cols[k * n_words..(k + 1) * n_words];
                for u in 0..n_words {
                    dst_col[u] ^= src_row[u];
                }
            }
        }

        let b_byte = ((b1[word_idx] >> byte_shift) & 0xFF) as usize;
        if b_byte != 0 {
            let src_row = &lut[b_byte];
            for u in 0..n_words {
                out_b[u] ^= src_row[u];
            }
        }
    }
}

/// Compute the full operator power `(A^{(steps)}, b^{(steps)})` over `F_2^w` via MSB-to-LSB Four-Russians binary squaring.
pub fn gf2_operator_pow_col_major(
    a_cols: &[u64],
    b: &[u64],
    n_words: usize,
    steps: u64,
    out_cols: &mut [u64],
    out_b: &mut [u64],
) -> i32 {
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let w = 64 * n_words;
    let mat_len = w * n_words;
    if a_cols.len() < mat_len
        || out_cols.len() < mat_len
        || b.len() < n_words
        || out_b.len() < n_words
    {
        return -1;
    }
    if steps == 0 {
        for slot in &mut out_cols[..mat_len] {
            *slot = 0;
        }
        for j in 0..w {
            out_cols[j * n_words + (j >> 6)] = 1u64 << (j & 63);
        }
        for slot in &mut out_b[..n_words] {
            *slot = 0;
        }
        return 0;
    }
    out_cols[..mat_len].copy_from_slice(&a_cols[..mat_len]);
    out_b[..n_words].copy_from_slice(&b[..n_words]);
    if steps == 1 {
        return 0;
    }

    let mut stack_tmp = [0u64; 512 * 8];
    let mut heap_tmp = if mat_len > 512 * 8 {
        vec![0u64; mat_len]
    } else {
        Vec::new()
    };
    let tmp_a: &mut [u64] = if mat_len <= 512 * 8 {
        &mut stack_tmp[..mat_len]
    } else {
        &mut heap_tmp[..mat_len]
    };
    let mut tmp_b = [0u64; MAX_GF2_WORDS];

    let top_bit = 63 - steps.leading_zeros();
    for bit in (0..top_bit).rev() {
        gf2_compose_four_russians(
            &out_cols[..mat_len],
            &out_b[..n_words],
            &out_cols[..mat_len],
            &out_b[..n_words],
            n_words,
            tmp_a,
            &mut tmp_b[..n_words],
        );
        if ((steps >> bit) & 1) == 1 {
            gf2_compose_four_russians(
                &a_cols[..mat_len],
                &b[..n_words],
                tmp_a,
                &tmp_b[..n_words],
                n_words,
                &mut out_cols[..mat_len],
                &mut out_b[..n_words],
            );
        } else {
            out_cols[..mat_len].copy_from_slice(tmp_a);
            out_b[..n_words].copy_from_slice(&tmp_b[..n_words]);
        }
    }
    0
}

/// Compute `(A^{(steps)}, b^{(steps)})` over `F_2^(64 * n_words)` in column-major layout.
///
/// # Safety
///
/// For `1 <= n_words <= 16`, `a_cols_ptr` and `out_cols_ptr` must be valid for
/// `64 * n_words * n_words` aligned `u64` elements, `b_ptr` and `out_b_ptr` must be valid for
/// `n_words` aligned `u64` elements, and output pointers must not alias input slices or each other.
#[no_mangle]
pub unsafe extern "C" fn vl_gf2_operator_pow_u64(
    a_cols_ptr: *const u64,
    b_ptr: *const u64,
    n_words: usize,
    steps: u64,
    out_cols_ptr: *mut u64,
    out_b_ptr: *mut u64,
) -> i32 {
    if a_cols_ptr.is_null() || b_ptr.is_null() || out_cols_ptr.is_null() || out_b_ptr.is_null() {
        return -1;
    }
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let mat_len = 64 * n_words * n_words;
    gf2_operator_pow_col_major(
        slice::from_raw_parts(a_cols_ptr, mat_len),
        slice::from_raw_parts(b_ptr, n_words),
        n_words,
        steps,
        slice::from_raw_parts_mut(out_cols_ptr, mat_len),
        slice::from_raw_parts_mut(out_b_ptr, n_words),
    )
}

/// Symmetric Rust iterative baseline: execute `x <- A*x ^ b` step-by-step `steps` times.
pub fn gf2_affine_steps_col_major(
    a_cols: &[u64],
    b: &[u64],
    x0: &[u64],
    n_words: usize,
    steps: u64,
    out: &mut [u64],
) -> i32 {
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let w = 64 * n_words;
    if a_cols.len() < w * n_words || b.len() < n_words || x0.len() < n_words || out.len() < n_words
    {
        return -1;
    }
    let mut cur = [0u64; MAX_GF2_WORDS];
    let mut nxt = [0u64; MAX_GF2_WORDS];
    cur[..n_words].copy_from_slice(&x0[..n_words]);
    for _ in 0..steps {
        gf2_apply_col_major(a_cols, b, &cur[..n_words], n_words, &mut nxt[..n_words]);
        cur[..n_words].copy_from_slice(&nxt[..n_words]);
    }
    out[..n_words].copy_from_slice(&cur[..n_words]);
    0
}

/// Logarithmic Four-Russians GF(2) affine jump: evaluate `(A, b)^steps (x0)` in `O(w^2 / 8 * log2(steps))`.
pub fn gf2_affine_pow_col_major(
    a_cols: &[u64],
    b: &[u64],
    x0: &[u64],
    n_words: usize,
    steps: u64,
    out: &mut [u64],
) -> i32 {
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let w = 64 * n_words;
    if a_cols.len() < w * n_words || b.len() < n_words || x0.len() < n_words || out.len() < n_words
    {
        return -1;
    }
    if steps == 0 {
        out[..n_words].copy_from_slice(&x0[..n_words]);
        return 0;
    }
    if steps == 1 {
        gf2_apply_col_major(a_cols, b, x0, n_words, out);
        return 0;
    }

    let mat_len = w * n_words;
    let mut stack_cur = [0u64; 512 * 8];
    let mut stack_nxt = [0u64; 512 * 8];
    let mut heap_cur = if mat_len > 512 * 8 {
        vec![0u64; mat_len]
    } else {
        Vec::new()
    };
    let mut heap_nxt = if mat_len > 512 * 8 {
        vec![0u64; mat_len]
    } else {
        Vec::new()
    };
    let mut cur_a: &mut [u64] = if mat_len <= 512 * 8 {
        &mut stack_cur[..mat_len]
    } else {
        &mut heap_cur[..mat_len]
    };
    let mut nxt_a: &mut [u64] = if mat_len <= 512 * 8 {
        &mut stack_nxt[..mat_len]
    } else {
        &mut heap_nxt[..mat_len]
    };
    cur_a.copy_from_slice(&a_cols[..mat_len]);
    let mut cur_b = [0u64; MAX_GF2_WORDS];
    cur_b[..n_words].copy_from_slice(&b[..n_words]);
    let mut nxt_b = [0u64; MAX_GF2_WORDS];

    let mut state = [0u64; MAX_GF2_WORDS];
    state[..n_words].copy_from_slice(&x0[..n_words]);
    let mut next_state = [0u64; MAX_GF2_WORDS];

    let mut n = steps;
    while n > 0 {
        if (n & 1) == 1 {
            gf2_apply_col_major(
                cur_a,
                &cur_b[..n_words],
                &state[..n_words],
                n_words,
                &mut next_state[..n_words],
            );
            state[..n_words].copy_from_slice(&next_state[..n_words]);
        }
        n >>= 1;
        if n > 0 {
            gf2_compose_four_russians(
                cur_a,
                &cur_b[..n_words],
                cur_a,
                &cur_b[..n_words],
                n_words,
                nxt_a,
                &mut nxt_b[..n_words],
            );
            core::mem::swap(&mut cur_a, &mut nxt_a);
            cur_b[..n_words].copy_from_slice(&nxt_b[..n_words]);
        }
    }
    out[..n_words].copy_from_slice(&state[..n_words]);
    0
}

/// Symmetric native Rust byte-program executor (`O(cycles * ops.len())`).
/// Each `u32` op encodes `opcode | (dst << 8) | (arg << 16)`:
/// `0=xor, 1=xor_const, 2=rotl, 3=rotr, 4=swap, 5=copy, 6=and_const, 7=or_const, 8=set`.
pub fn gf2_byte_program_exec(ops: &[u32], initial: &[u8], cycles: u64, out: &mut [u8]) -> i32 {
    let size = initial.len();
    if size == 0 || size > 128 || out.len() < size {
        return -1;
    }
    let mut buf = [0u8; 128];
    buf[..size].copy_from_slice(initial);
    for &ins in ops {
        let op = ins & 0xFF;
        let d = ((ins >> 8) & 0xFF) as usize;
        let a = ((ins >> 16) & 0xFF) as usize;
        if d >= size || ((op == 0 || op == 4 || op == 5) && a >= size) || op > 8 {
            return -2;
        }
    }
    for _ in 0..cycles {
        for &ins in ops {
            let op = ins & 0xFF;
            let d = ((ins >> 8) & 0xFF) as usize;
            let a = ((ins >> 16) & 0xFF) as usize;
            match op {
                0 => buf[d] ^= buf[a],
                1 => buf[d] ^= a as u8,
                2 => buf[d] = buf[d].rotate_left((a & 7) as u32),
                3 => buf[d] = buf[d].rotate_right((a & 7) as u32),
                4 => buf.swap(d, a),
                5 => buf[d] = buf[a],
                6 => buf[d] &= a as u8,
                7 => buf[d] |= a as u8,
                8 => buf[d] = a as u8,
                _ => return -2,
            }
        }
    }
    out[..size].copy_from_slice(&buf[..size]);
    0
}

/// Execute `cycles` iterations of a packed byte-program over `size_bytes` (`1..=128`) bytes.
///
/// # Safety
///
/// When `n_ops > 0`, `ops_ptr` must be valid for `n_ops` aligned `u32` instructions.
/// `initial_ptr` and `out_ptr` must be valid for `size_bytes` readable/writable bytes and must not alias.
#[no_mangle]
pub unsafe extern "C" fn vl_gf2_byte_program_exec(
    ops_ptr: *const u32,
    n_ops: usize,
    initial_ptr: *const u8,
    size_bytes: usize,
    cycles: u64,
    out_ptr: *mut u8,
) -> i32 {
    if (n_ops > 0 && ops_ptr.is_null()) || initial_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    if size_bytes == 0 || size_bytes > 128 {
        return -2;
    }
    let ops = if n_ops > 0 {
        slice::from_raw_parts(ops_ptr, n_ops)
    } else {
        &[]
    };
    let initial = slice::from_raw_parts(initial_ptr, size_bytes);
    let out = slice::from_raw_parts_mut(out_ptr, size_bytes);
    gf2_byte_program_exec(ops, initial, cycles, out)
}

/// Transpose a `(64 * n_words) x (64 * n_words)` GF(2) bit-matrix between row-major and column-major.
///
/// # Safety
///
/// For `1 <= n_words <= 16`, `src_ptr` and `dst_ptr` must be valid for `64 * n_words * n_words`
/// aligned `u64` elements and must not overlap.
#[no_mangle]
pub unsafe extern "C" fn vl_gf2_transpose_u64(
    src_ptr: *const u64,
    n_words: usize,
    dst_ptr: *mut u64,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() {
        return -1;
    }
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let len = 64 * n_words * n_words;
    gf2_transpose_u64(
        slice::from_raw_parts(src_ptr, len),
        n_words,
        slice::from_raw_parts_mut(dst_ptr, len),
    )
}

/// Execute `steps` iterative applications of `x <- A*x ^ b` over `F_2^(64 * n_words)`.
///
/// # Safety
///
/// For `1 <= n_words <= 16`, `a_cols_ptr` must be valid for `64 * n_words * n_words` aligned `u64`s,
/// `b_ptr`, `x0_ptr`, and `out_ptr` must be valid for `n_words` aligned `u64`s, and `out_ptr`
/// must not alias input slices.
#[no_mangle]
pub unsafe extern "C" fn vl_gf2_affine_steps_u64(
    a_cols_ptr: *const u64,
    b_ptr: *const u64,
    x0_ptr: *const u64,
    n_words: usize,
    steps: u64,
    out_ptr: *mut u64,
) -> i32 {
    if a_cols_ptr.is_null() || b_ptr.is_null() || x0_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let mat_len = 64 * n_words * n_words;
    gf2_affine_steps_col_major(
        slice::from_raw_parts(a_cols_ptr, mat_len),
        slice::from_raw_parts(b_ptr, n_words),
        slice::from_raw_parts(x0_ptr, n_words),
        n_words,
        steps,
        slice::from_raw_parts_mut(out_ptr, n_words),
    )
}

/// Evaluate `(A, b)^steps (x0)` over `F_2^(64 * n_words)` via Four-Russians binary squaring.
///
/// # Safety
///
/// For `1 <= n_words <= 16`, `a_cols_ptr` must be valid for `64 * n_words * n_words` aligned `u64`s,
/// `b_ptr`, `x0_ptr`, and `out_ptr` must be valid for `n_words` aligned `u64`s, and `out_ptr`
/// must not alias input slices.
#[no_mangle]
pub unsafe extern "C" fn vl_gf2_affine_pow_u64(
    a_cols_ptr: *const u64,
    b_ptr: *const u64,
    x0_ptr: *const u64,
    n_words: usize,
    steps: u64,
    out_ptr: *mut u64,
) -> i32 {
    if a_cols_ptr.is_null() || b_ptr.is_null() || x0_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let mat_len = 64 * n_words * n_words;
    gf2_affine_pow_col_major(
        slice::from_raw_parts(a_cols_ptr, mat_len),
        slice::from_raw_parts(b_ptr, n_words),
        slice::from_raw_parts(x0_ptr, n_words),
        n_words,
        steps,
        slice::from_raw_parts_mut(out_ptr, n_words),
    )
}

// ============================================================================
// 6. Contiguous Zero-Copy Numerical, Dequantization, Manifold & Stream Kernels
// ============================================================================

#[inline]
fn rms_norm_f32_scalar(
    rows: usize,
    cols: usize,
    x: &[f32],
    w: &[f32],
    eps: f32,
    out: &mut [f32],
) -> i32 {
    let mut w_check = 0.0_f32;
    for &wv in w {
        w_check += wv * 0.0_f32;
    }
    if !w_check.is_finite() {
        return -2;
    }
    let inv_cols = 1.0_f64 / (cols as f64);
    let eps64 = eps as f64;
    for r in 0..rows {
        let row_in = &x[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let mut sum_sq = 0.0_f64;
        for chunk in row_in.chunks(64) {
            let mut block_sq = 0.0_f32;
            for &v in chunk {
                block_sq += v * v;
            }
            sum_sq += block_sq as f64;
        }
        if !sum_sq.is_finite() {
            return -2;
        }
        let denom = (sum_sq * inv_cols + eps64).sqrt();
        let scale = if denom > 0.0 {
            (1.0_f64 / denom) as f32
        } else {
            0.0_f32
        };
        let mut out_check = 0.0_f32;
        for c in 0..cols {
            let y = (row_in[c] * scale) * w[c];
            row_out[c] = y;
            out_check += y * 0.0_f32;
        }
        if !out_check.is_finite() {
            return -2;
        }
    }
    0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_f32_avx2(
    rows: usize,
    cols: usize,
    x: &[f32],
    w: &[f32],
    eps: f32,
    out: &mut [f32],
) -> i32 {
    use core::arch::x86_64::*;

    let mut w_nan_acc = _mm256_setzero_ps();
    let mut cw = 0usize;
    while cw + 8 <= cols {
        let vw = _mm256_loadu_ps(w.as_ptr().add(cw));
        w_nan_acc = _mm256_fmadd_ps(vw, _mm256_setzero_ps(), w_nan_acc);
        cw += 8;
    }
    let mut w_lane = [0.0f32; 8];
    _mm256_storeu_ps(w_lane.as_mut_ptr(), w_nan_acc);
    let mut w_chk = w_lane.iter().sum::<f32>();
    for &wv in &w[cw..] {
        w_chk += wv * 0.0_f32;
    }
    if !w_chk.is_finite() {
        return -2;
    }

    let inv_cols = 1.0_f64 / (cols as f64);
    let eps64 = eps as f64;
    let zero_v = _mm256_setzero_ps();

    for r in 0..rows {
        let row_ptr = x.as_ptr().add(r * cols);
        let out_ptr = out.as_mut_ptr().add(r * cols);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 32 <= cols {
            let v0 = _mm256_loadu_ps(row_ptr.add(c));
            let v1 = _mm256_loadu_ps(row_ptr.add(c + 8));
            let v2 = _mm256_loadu_ps(row_ptr.add(c + 16));
            let v3 = _mm256_loadu_ps(row_ptr.add(c + 24));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            acc2 = _mm256_fmadd_ps(v2, v2, acc2);
            acc3 = _mm256_fmadd_ps(v3, v3, acc3);
            c += 32;
        }
        let sum01 = _mm256_add_ps(acc0, acc1);
        let sum23 = _mm256_add_ps(acc2, acc3);
        let mut sum_vec = _mm256_add_ps(sum01, sum23);
        while c + 8 <= cols {
            let v0 = _mm256_loadu_ps(row_ptr.add(c));
            sum_vec = _mm256_fmadd_ps(v0, v0, sum_vec);
            c += 8;
        }
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), sum_vec);
        let mut sum_sq = ((lanes[0] as f64 + lanes[1] as f64)
            + (lanes[2] as f64 + lanes[3] as f64))
            + ((lanes[4] as f64 + lanes[5] as f64) + (lanes[6] as f64 + lanes[7] as f64));
        while c < cols {
            let v = *row_ptr.add(c) as f64;
            sum_sq += v * v;
            c += 1;
        }
        if !sum_sq.is_finite() {
            return -2;
        }

        let denom = (sum_sq * inv_cols + eps64).sqrt();
        let scale = if denom > 0.0 {
            (1.0_f64 / denom) as f32
        } else {
            0.0_f32
        };
        let vscale = _mm256_set1_ps(scale);
        let mut out_nan_acc = _mm256_setzero_ps();

        let mut k = 0usize;
        let w_ptr = w.as_ptr();
        while k + 16 <= cols {
            let x0 = _mm256_loadu_ps(row_ptr.add(k));
            let x1 = _mm256_loadu_ps(row_ptr.add(k + 8));
            let w0 = _mm256_loadu_ps(w_ptr.add(k));
            let w1 = _mm256_loadu_ps(w_ptr.add(k + 8));
            let y0 = _mm256_mul_ps(_mm256_mul_ps(x0, vscale), w0);
            let y1 = _mm256_mul_ps(_mm256_mul_ps(x1, vscale), w1);
            _mm256_storeu_ps(out_ptr.add(k), y0);
            _mm256_storeu_ps(out_ptr.add(k + 8), y1);
            out_nan_acc = _mm256_fmadd_ps(y0, zero_v, out_nan_acc);
            out_nan_acc = _mm256_fmadd_ps(y1, zero_v, out_nan_acc);
            k += 16;
        }
        let mut out_lanes = [0.0f32; 8];
        _mm256_storeu_ps(out_lanes.as_mut_ptr(), out_nan_acc);
        let mut out_chk = out_lanes.iter().sum::<f32>();
        while k < cols {
            let y = (*row_ptr.add(k) * scale) * (*w_ptr.add(k));
            *out_ptr.add(k) = y;
            out_chk += y * 0.0_f32;
            k += 1;
        }
        if !out_chk.is_finite() {
            return -2;
        }
    }
    0
}

/// Contiguous row-wise FP32 RMSNorm with AVX2+FMA dispatch and zero-branch inner loops.
///
/// # Safety
///
/// `w_ptr` must be valid for `cols` aligned `f32` elements. When `rows > 0`, `x_ptr` and `out_ptr`
/// must be valid for `rows * cols` aligned `f32` elements and `out_ptr` must not alias `x_ptr` or `w_ptr`.
#[no_mangle]
pub unsafe extern "C" fn vl_rms_norm_f32(
    rows: usize,
    cols: usize,
    x_ptr: *const f32,
    w_ptr: *const f32,
    eps: f32,
    out_ptr: *mut f32,
) -> i32 {
    if cols == 0 || (rows > 0 && (x_ptr.is_null() || out_ptr.is_null())) || w_ptr.is_null() {
        return -1;
    }
    if !eps.is_finite() || eps < 0.0 {
        return -2;
    }
    let x = if rows > 0 {
        slice::from_raw_parts(x_ptr, rows * cols)
    } else {
        &[]
    };
    let w = slice::from_raw_parts(w_ptr, cols);
    let out = if rows > 0 {
        slice::from_raw_parts_mut(out_ptr, rows * cols)
    } else {
        &mut []
    };

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return rms_norm_f32_avx2(rows, cols, x, w, eps, out);
        }
    }
    rms_norm_f32_scalar(rows, cols, x, w, eps, out)
}

/// Contiguous centered RMSNorm (`(x - mean(x)) * rsqrt(mean((x - mean(x))^2) + eps) * (1 + w)`).
///
/// # Safety
///
/// `w_ptr` must be valid for `cols` aligned `f32` elements. When `rows > 0`, `x_ptr` and `out_ptr`
/// must be valid for `rows * cols` aligned `f32` elements and `out_ptr` must not alias `x_ptr` or `w_ptr`.
#[no_mangle]
pub unsafe extern "C" fn vl_centered_rms_norm_f32(
    rows: usize,
    cols: usize,
    x_ptr: *const f32,
    w_ptr: *const f32,
    eps: f32,
    unit_offset: i32,
    out_ptr: *mut f32,
) -> i32 {
    if cols == 0 || (rows > 0 && (x_ptr.is_null() || out_ptr.is_null())) || w_ptr.is_null() {
        return -1;
    }
    if !eps.is_finite() || eps < 0.0 {
        return -2;
    }
    let x = if rows > 0 {
        slice::from_raw_parts(x_ptr, rows * cols)
    } else {
        &[]
    };
    let w = slice::from_raw_parts(w_ptr, cols);
    if w.iter().any(|v| !v.is_finite()) {
        return -2;
    }
    let out = if rows > 0 {
        slice::from_raw_parts_mut(out_ptr, rows * cols)
    } else {
        &mut []
    };
    let inv_cols = 1.0_f64 / (cols as f64);
    let eps64 = eps as f64;
    let offset = if unit_offset != 0 { 1.0_f64 } else { 0.0_f64 };

    for r in 0..rows {
        let row_in = &x[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let mut sum = 0.0_f64;
        for &v in row_in {
            sum += v as f64;
        }
        if !sum.is_finite() {
            return -2;
        }
        let mean = sum * inv_cols;
        let mut sum_sq = 0.0_f64;
        for &v in row_in {
            let d = (v as f64) - mean;
            sum_sq += d * d;
        }
        let scale = 1.0_f64 / (sum_sq * inv_cols + eps64).sqrt();
        for c in 0..cols {
            let y = (((row_in[c] as f64) - mean) * scale * (offset + (w[c] as f64))) as f32;
            if !y.is_finite() {
                return -2;
            }
            row_out[c] = y;
        }
    }
    0
}

/// StructuralLinearOperator sufficient-statistic contraction in `O(rows + cols + rows * period)`.
///
/// # Safety
///
/// When `period > 0`, `orbit_ptr` must be valid for `period` aligned `f64`s; when `cols > 0`,
/// `x_ptr` must be valid for `cols` aligned `f64`s; when `rows > 0`, `out_ptr` must be valid for
/// `rows` aligned `f64`s and must not alias `orbit_ptr` or `x_ptr`.
#[no_mangle]
pub unsafe extern "C" fn vl_bilinear_periodic_matvec_f64(
    rows: usize,
    cols: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
    orbit_ptr: *const f64,
    period: usize,
    stride: usize,
    x_ptr: *const f64,
    out_ptr: *mut f64,
) -> i32 {
    if (cols > 0 && x_ptr.is_null()) || (rows > 0 && out_ptr.is_null()) {
        return -1;
    }
    if period > 0 && orbit_ptr.is_null() {
        return -2;
    }
    let x = if cols > 0 {
        slice::from_raw_parts(x_ptr, cols)
    } else {
        &[]
    };
    let out = if rows > 0 {
        slice::from_raw_parts_mut(out_ptr, rows)
    } else {
        &mut []
    };
    let orbit = if period > 0 {
        slice::from_raw_parts(orbit_ptr, period)
    } else {
        &[]
    };

    let mut s0: f64 = 0.0;
    let mut s1: f64 = 0.0;
    let mut folded = vec![0.0_f64; period];

    for (j, &xj) in x.iter().enumerate() {
        if !xj.is_finite() {
            return -2;
        }
        s0 += xj;
        s1 += (j as f64) * xj;
        if period > 0 {
            folded[j % period] += xj;
        }
    }

    for (i, slot) in out.iter_mut().enumerate() {
        let fi = i as f64;
        let mut acc = (alpha + beta * fi) * s0 + (gamma + delta * fi) * s1;
        if period > 0 {
            let p128 = period as u128;
            let shift = (((stride % period) as u128 * (i as u128)) % p128) as usize;
            for (q, &fq) in folded.iter().enumerate() {
                let idx = (q + period - shift) % period;
                acc += orbit[idx] * fq;
            }
        }
        if !acc.is_finite() {
            return -2;
        }
        *slot = acc;
    }
    0
}

#[inline]
fn decode_f8_e4m3_byte(b: u8) -> Option<f64> {
    let sign = if (b & 0x80) != 0 { -1.0_f64 } else { 1.0_f64 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as f64;
    if exp == 15 && (b & 0x07) == 7 {
        return None;
    }
    if exp == 0 {
        Some(sign * man * (2.0_f64).powi(-9))
    } else {
        Some(sign * (1.0_f64 + man * 0.125_f64) * (2.0_f64).powi(exp - 7))
    }
}

#[inline]
fn decode_ue8m0_byte(u: u8) -> Option<f64> {
    if u == 255 {
        return None;
    }
    Some(f64::from_bits(((u as u64) + 896) << 52))
}

/// Block-scaled OCP FP8 E4M3 + UE8M0 dequantization into contiguous FP32 weights.
///
/// # Safety
///
/// `w_ptr` must be valid for `rows * cols` readable `u8`s, `s_ptr` must be valid for
/// `rows.div_ceil(block_r) * scale_cols` readable `u8`s, and `out_ptr` must be valid for
/// `rows * cols` aligned writable `f32`s disjoint from `w_ptr` and `s_ptr`.
#[no_mangle]
pub unsafe extern "C" fn vl_dequant_f8_e4m3_ue8m0_block_f32(
    rows: usize,
    cols: usize,
    block_r: usize,
    block_c: usize,
    w_ptr: *const u8,
    s_ptr: *const u8,
    scale_cols: usize,
    out_ptr: *mut f32,
) -> i32 {
    if rows == 0 || cols == 0 || block_r == 0 || block_c == 0 || scale_cols == 0 {
        return -1;
    }
    if w_ptr.is_null() || s_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    let scale_rows = rows.div_ceil(block_r);
    let req_scale_cols = cols.div_ceil(block_c);
    if scale_cols != req_scale_cols {
        return -1;
    }
    let w = slice::from_raw_parts(w_ptr, rows * cols);
    let s = slice::from_raw_parts(s_ptr, scale_rows * scale_cols);
    let out = slice::from_raw_parts_mut(out_ptr, rows * cols);

    let mut lut_e4m3 = [0.0_f64; 256];
    for (idx, slot) in lut_e4m3.iter_mut().enumerate() {
        if let Some(v) = decode_f8_e4m3_byte(idx as u8) {
            *slot = v;
        }
    }

    let mut scales_f64 = vec![0.0_f64; scale_rows * scale_cols];
    for (idx, &sb) in s.iter().enumerate() {
        match decode_ue8m0_byte(sb) {
            Some(sv) => scales_f64[idx] = sv,
            None => return -2,
        }
    }

    for r in 0..rows {
        let br = r / block_r;
        let row_w = &w[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let row_s = &scales_f64[br * scale_cols..(br + 1) * scale_cols];
        for c in 0..cols {
            let wb = row_w[c];
            if (wb & 0x7F) == 0x7F {
                return -2;
            }
            let val = (lut_e4m3[wb as usize] * row_s[c / block_c]) as f32;
            if !val.is_finite() {
                return -2;
            }
            row_out[c] = val;
        }
    }
    0
}

/// Non-linear Manifold-Constrained Hyper-Connections (`mHC`) Birkhoff Sinkhorn-Knopp projection.
///
/// # Safety
///
/// `scale_ptr` must be valid for 3 aligned `f32`s and `base_ptr` for `(2 + hc) * hc` aligned `f32`s.
/// When `n_tokens > 0`, `mixes_ptr` must be valid for `n_tokens * (2 + hc) * hc` aligned `f32`s,
/// `pre_out_ptr` and `post_out_ptr` for `n_tokens * hc` aligned `f32`s, and `comb_out_ptr` for
/// `n_tokens * hc * hc` aligned `f32`s, with all mutable output regions disjoint from inputs and one another.
#[no_mangle]
pub unsafe extern "C" fn vl_sinkhorn_birkhoff_f32(
    n_tokens: usize,
    hc: usize,
    sinkhorn_iters: usize,
    eps: f32,
    mixes_ptr: *const f32,
    scale_ptr: *const f32,
    base_ptr: *const f32,
    pre_out_ptr: *mut f32,
    post_out_ptr: *mut f32,
    comb_out_ptr: *mut f32,
) -> i32 {
    if hc == 0 || sinkhorn_iters == 0 || scale_ptr.is_null() || base_ptr.is_null() {
        return -1;
    }
    if n_tokens > 0
        && (mixes_ptr.is_null()
            || pre_out_ptr.is_null()
            || post_out_ptr.is_null()
            || comb_out_ptr.is_null())
    {
        return -1;
    }
    if !eps.is_finite() || eps < 0.0 {
        return -2;
    }
    let mix_hc = (2 + hc) * hc;
    let mixes = if n_tokens > 0 {
        slice::from_raw_parts(mixes_ptr, n_tokens * mix_hc)
    } else {
        &[]
    };
    let scale = slice::from_raw_parts(scale_ptr, 3);
    let base = slice::from_raw_parts(base_ptr, mix_hc);
    if scale.iter().any(|v| !v.is_finite()) || base.iter().any(|v| !v.is_finite()) {
        return -2;
    }
    let pre_out = if n_tokens > 0 {
        slice::from_raw_parts_mut(pre_out_ptr, n_tokens * hc)
    } else {
        &mut []
    };
    let post_out = if n_tokens > 0 {
        slice::from_raw_parts_mut(post_out_ptr, n_tokens * hc)
    } else {
        &mut []
    };
    let comb_out = if n_tokens > 0 {
        slice::from_raw_parts_mut(comb_out_ptr, n_tokens * hc * hc)
    } else {
        &mut []
    };

    let s0 = scale[0] as f64;
    let s1 = scale[1] as f64;
    let s2 = scale[2] as f64;
    let eps64 = eps as f64;
    let mut comb = vec![0.0_f64; hc * hc];
    let mut col_sum = vec![0.0_f64; hc];

    for i in 0..n_tokens {
        let m_row = &mixes[i * mix_hc..(i + 1) * mix_hc];
        if m_row.iter().any(|v| !v.is_finite()) {
            return -2;
        }
        for j in 0..hc {
            let z0 = (m_row[j] as f64) * s0 + (base[j] as f64);
            let ez0 = (-z0.abs()).exp();
            let sig0 = if z0 >= 0.0 {
                1.0_f64 / (1.0_f64 + ez0)
            } else {
                ez0 / (1.0_f64 + ez0)
            };
            pre_out[i * hc + j] = (sig0 + eps64) as f32;

            let z1 = (m_row[hc + j] as f64) * s1 + (base[hc + j] as f64);
            let ez1 = (-z1.abs()).exp();
            let sig1 = if z1 >= 0.0 {
                1.0_f64 / (1.0_f64 + ez1)
            } else {
                ez1 / (1.0_f64 + ez1)
            };
            post_out[i * hc + j] = (2.0_f64 * sig1) as f32;
        }

        for j in 0..hc {
            let mut rmax = f64::NEG_INFINITY;
            for k in 0..hc {
                let idx = 2 * hc + j * hc + k;
                let z = (m_row[idx] as f64) * s2 + (base[idx] as f64);
                comb[j * hc + k] = z;
                if z > rmax {
                    rmax = z;
                }
            }
            let mut rsum = 0.0_f64;
            for k in 0..hc {
                let e = (comb[j * hc + k] - rmax).exp();
                comb[j * hc + k] = e;
                rsum += e;
            }
            let denom = rsum + eps64;
            for k in 0..hc {
                comb[j * hc + k] /= denom;
            }
        }

        for _ in 0..sinkhorn_iters {
            for j in 0..hc {
                let mut rsum = 0.0_f64;
                for k in 0..hc {
                    rsum += comb[j * hc + k];
                }
                let denom = rsum + eps64;
                for k in 0..hc {
                    comb[j * hc + k] /= denom;
                }
            }
            col_sum[..hc].fill(0.0_f64);
            for j in 0..hc {
                for k in 0..hc {
                    col_sum[k] += comb[j * hc + k];
                }
            }
            for j in 0..hc {
                for k in 0..hc {
                    comb[j * hc + k] /= col_sum[k] + eps64;
                }
            }
        }

        for idx in 0..(hc * hc) {
            let val = comb[idx] as f32;
            if !val.is_finite() {
                return -2;
            }
            comb_out[i * hc * hc + idx] = val;
        }
    }
    0
}

/// Associative Online Flash-Stream Monoid merge:
/// `(m_A, l_A, O_A) (x) (m_B, l_B, O_B) = (m_AB, e^{m_A-m_AB}*l_A + e^{m_B-m_AB}*l_B, e^{m_A-m_AB}*O_A + e^{m_B-m_AB}*O_B)`.
///
/// # Safety
///
/// When `n_queries > 0`, `m_a_ptr`, `l_a_ptr`, `m_b_ptr`, and `l_b_ptr` must be valid for
/// `n_queries` aligned `f64`s, `o_a_ptr` and `o_b_ptr` must be valid for `n_queries * d_val`
/// aligned `f64`s, and mutable `_a` slices must be disjoint from one another and from `_b` slices.
#[no_mangle]
pub unsafe extern "C" fn vl_online_flash_merge_f64(
    n_queries: usize,
    d_val: usize,
    m_a_ptr: *mut f64,
    l_a_ptr: *mut f64,
    o_a_ptr: *mut f64,
    m_b_ptr: *const f64,
    l_b_ptr: *const f64,
    o_b_ptr: *const f64,
) -> i32 {
    if d_val == 0 {
        return -1;
    }
    if n_queries > 0
        && (m_a_ptr.is_null()
            || l_a_ptr.is_null()
            || o_a_ptr.is_null()
            || m_b_ptr.is_null()
            || l_b_ptr.is_null()
            || o_b_ptr.is_null())
    {
        return -1;
    }
    if n_queries == 0 {
        return 0;
    }
    let m_a = slice::from_raw_parts_mut(m_a_ptr, n_queries);
    let l_a = slice::from_raw_parts_mut(l_a_ptr, n_queries);
    let o_a = slice::from_raw_parts_mut(o_a_ptr, n_queries * d_val);
    let m_b = slice::from_raw_parts(m_b_ptr, n_queries);
    let l_b = slice::from_raw_parts(l_b_ptr, n_queries);
    let o_b = slice::from_raw_parts(o_b_ptr, n_queries * d_val);

    for q in 0..n_queries {
        let ma = m_a[q];
        let mb = m_b[q];
        let la = l_a[q];
        let lb = l_b[q];
        if ma.is_nan()
            || mb.is_nan()
            || ma == f64::INFINITY
            || mb == f64::INFINITY
            || la < 0.0
            || lb < 0.0
            || !la.is_finite()
            || !lb.is_finite()
        {
            return -2;
        }
        if (ma == f64::NEG_INFINITY && la != 0.0) || (mb == f64::NEG_INFINITY && lb != 0.0) {
            return -2;
        }
        if lb == 0.0 && mb == f64::NEG_INFINITY {
            continue;
        }
        if la == 0.0 && ma == f64::NEG_INFINITY {
            m_a[q] = mb;
            l_a[q] = lb;
            o_a[q * d_val..(q + 1) * d_val].copy_from_slice(&o_b[q * d_val..(q + 1) * d_val]);
            continue;
        }
        let m_new = if ma >= mb { ma } else { mb };
        let wa = (ma - m_new).exp();
        let wb = (mb - m_new).exp();
        m_a[q] = m_new;
        l_a[q] = wa * la + wb * lb;
        let row_oa = &mut o_a[q * d_val..(q + 1) * d_val];
        let row_ob = &o_b[q * d_val..(q + 1) * d_val];
        for d in 0..d_val {
            row_oa[d] = wa * row_oa[d] + wb * row_ob[d];
        }
    }
    0
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{:02x}", b)).collect()
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            to_hex(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let long = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(
            to_hex(&sha256_bytes(long)),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_k3_and_interval_guards() {
        assert_eq!(vl_k3_eval(0, 0, 0), 2);
        assert_eq!(vl_k3_eval(0, 1, 0), 1);
        assert_eq!(vl_k3_eval(1, 2, 1), 1);
        assert_eq!(vl_k3_eval(2, 0, 1), 1);
        assert_eq!(vl_k3_guard_interval_f64(0.1, 0.4, 0.5), 2);
        assert_eq!(vl_k3_guard_interval_f64(0.6, 0.8, 0.5), 0);
        assert_eq!(vl_k3_guard_interval_f64(0.4, 0.6, 0.5), 1);
        assert_eq!(vl_k3_guard_interval_f64(0.8, 0.2, 0.5), 255);
    }

    #[test]
    fn test_lcg_dual_derivation_and_large_jump() {
        let a = 6364136223846793005u64;
        let c = 1442695040888963407u64;
        let m = (1u64 << 61) - 1;
        let x0 = 42u64;
        let mut iter_x = x0;
        for _ in 0..500 {
            iter_x = (((a as u128) * (iter_x as u128) + (c as u128)) % (m as u128)) as u64;
        }
        let mut out = 0u64;
        let rc = unsafe { vl_lcg_jump_dual_u64(a, c, m, x0, 500, &mut out) };
        assert_eq!(rc, 0);
        assert_eq!(out, iter_x);
    }

    #[test]
    fn test_reversible_shear_bijection_and_jump() {
        let k = 0x0003_0000u32;
        let x0 = 0x1234_5678u32;
        let mut cur = x0;
        for _ in 0..37 {
            cur = reversible_shear_jump_u32(cur, k, 1).unwrap();
        }
        let jumped = reversible_shear_jump_u32(x0, k, 37).unwrap();
        assert_eq!(jumped, cur);
        let inverted = reversible_shear_jump_u32(jumped, k, -37).unwrap();
        assert_eq!(inverted, x0);
        // Non-multiple of 65536 must be refused!
        assert_eq!(reversible_shear_jump_u32(x0, 0x0003_0001, 1), Err(-2));
    }

    #[test]
    fn test_gf2_four_russians_512bit_equivalence() {
        let n_words = 8usize; // 512 bits
        let w = 64 * n_words;
        let mut a_cols = vec![0u64; w * n_words];
        let mut state_rng = 0x9E37_79B9_7F4A_7C15u64;
        for slot in &mut a_cols {
            state_rng ^= state_rng << 13;
            state_rng ^= state_rng >> 7;
            state_rng ^= state_rng << 17;
            *slot = state_rng;
        }
        let mut b = [0u64; 8];
        let mut x0 = [0u64; 8];
        for i in 0..8 {
            b[i] = 0xA5A5_5A5A_0123_4567u64.wrapping_mul((i as u64) + 3);
            x0[i] = 0xDEAD_BEEF_CAFE_BABEu64.wrapping_add((i as u64) * 17);
        }
        let mut out_iter = [0u64; 8];
        let mut out_pow = [0u64; 8];
        assert_eq!(
            gf2_affine_steps_col_major(&a_cols, &b, &x0, n_words, 317, &mut out_iter),
            0
        );
        assert_eq!(
            gf2_affine_pow_col_major(&a_cols, &b, &x0, n_words, 317, &mut out_pow),
            0
        );
        assert_eq!(out_iter, out_pow);
    }

    #[test]
    fn test_rms_norm_and_flash_merge() {
        let x = [1.0f32, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
        let w = [1.0f32; 8];
        let mut out = [0.0f32; 8];
        let rc = unsafe { vl_rms_norm_f32(1, 8, x.as_ptr(), w.as_ptr(), 1e-6, out.as_mut_ptr()) };
        assert_eq!(rc, 0);
        let mean_sq = (1.0 + 4.0 + 9.0 + 16.0) * 2.0 / 8.0;
        let expected0 = (1.0 / (mean_sq + 1e-6_f64).sqrt()) as f32;
        assert!((out[0] - expected0).abs() < 1e-7);

        // NaN input rejected
        let bad_x = [f32::NAN; 8];
        let rc_bad =
            unsafe { vl_rms_norm_f32(1, 8, bad_x.as_ptr(), w.as_ptr(), 1e-6, out.as_mut_ptr()) };
        assert_eq!(rc_bad, -2);
    }
}
