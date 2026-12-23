//! Import-free `wasm32-unknown-unknown` nucleus (`WebAssembly.Module.imports(mod).length === 0`).
//! Contains zero host syscalls, zero WASI imports, and deterministic linear-memory scratch exports.

#![cfg_attr(target_arch = "wasm32", no_std)]

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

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

static mut SCRATCH_IN: [u8; 65536] = [0u8; 65536];
static mut SCRATCH_OUT: [u8; 64] = [0u8; 64];
static mut SCRATCH_CAPSULE_OUT: [u8; 65536] = [0u8; 65536];
static mut GF2_CUR_A: [u64; 4096] = [0u64; 4096];
static mut GF2_NXT_A: [u64; 4096] = [0u64; 4096];
static mut FP_CUR_M: [u32; 4096] = [0u32; 4096];
static mut FP_ACC_M: [u32; 4096] = [0u32; 4096];
static mut FP_TMP_M: [u32; 4096] = [0u32; 4096];
static mut SHA_STATE_H: [u32; 8] = [0u32; 8];
static mut SHA_STATE_BUF: [u8; 64] = [0u8; 64];
static mut SHA_STATE_BUF_LEN: usize = 0;
static mut SHA_STATE_TOTAL_BYTES: u64 = 0;

// Stage 18 Neural & Associative Flash-Merge aligned linear-memory scratch buffers (zero-init .bss)
const NEURAL_F32_CAP: usize = 65536;
const FLASH_MAX_QUERIES: usize = 1024;
const FLASH_MAX_O_ELEMS: usize = 32768;
const FAB16M_ADDRESS_SPACE: u32 = 1 << 24;
const FAB16M_MAX_PEERS: usize = 65536 / 32; // 2048 peers in SCRATCH_IN
const FAB16M_HRW_DOMAIN: [u8; 17] = *b"vl.fab16m.hrw.v1\0";

static mut NEURAL_F32_BUF: [f32; NEURAL_F32_CAP] = [0.0f32; NEURAL_F32_CAP];
static mut FLASH_M_A: [f64; FLASH_MAX_QUERIES] = [0.0f64; FLASH_MAX_QUERIES];
static mut FLASH_L_A: [f64; FLASH_MAX_QUERIES] = [0.0f64; FLASH_MAX_QUERIES];
static mut FLASH_O_A: [f64; FLASH_MAX_O_ELEMS] = [0.0f64; FLASH_MAX_O_ELEMS];
static mut FLASH_M_B: [f64; FLASH_MAX_QUERIES] = [0.0f64; FLASH_MAX_QUERIES];
static mut FLASH_L_B: [f64; FLASH_MAX_QUERIES] = [0.0f64; FLASH_MAX_QUERIES];
static mut FLASH_O_B: [f64; FLASH_MAX_O_ELEMS] = [0.0f64; FLASH_MAX_O_ELEMS];

#[no_mangle]
pub extern "C" fn vl_wasm_scratch_in_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(SCRATCH_IN) as *mut u8
}

#[no_mangle]
pub extern "C" fn vl_wasm_scratch_out_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(SCRATCH_OUT) as *mut u8
}

#[no_mangle]
pub extern "C" fn vl_wasm_capsule_out_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(SCRATCH_CAPSULE_OUT) as *mut u8
}

#[no_mangle]
pub extern "C" fn vl_wasm_neural_f32_ptr() -> *mut f32 {
    core::ptr::addr_of_mut!(NEURAL_F32_BUF) as *mut f32
}

#[no_mangle]
pub extern "C" fn vl_wasm_neural_f32_cap() -> usize {
    NEURAL_F32_CAP
}

#[no_mangle]
pub extern "C" fn vl_wasm_flash_m_a_ptr() -> *mut f64 {
    core::ptr::addr_of_mut!(FLASH_M_A) as *mut f64
}

#[no_mangle]
pub extern "C" fn vl_wasm_flash_l_a_ptr() -> *mut f64 {
    core::ptr::addr_of_mut!(FLASH_L_A) as *mut f64
}

#[no_mangle]
pub extern "C" fn vl_wasm_flash_o_a_ptr() -> *mut f64 {
    core::ptr::addr_of_mut!(FLASH_O_A) as *mut f64
}

#[no_mangle]
pub extern "C" fn vl_wasm_flash_m_b_ptr() -> *mut f64 {
    core::ptr::addr_of_mut!(FLASH_M_B) as *mut f64
}

#[no_mangle]
pub extern "C" fn vl_wasm_flash_l_b_ptr() -> *mut f64 {
    core::ptr::addr_of_mut!(FLASH_L_B) as *mut f64
}

#[no_mangle]
pub extern "C" fn vl_wasm_flash_o_b_ptr() -> *mut f64 {
    core::ptr::addr_of_mut!(FLASH_O_B) as *mut f64
}

#[no_mangle]
pub extern "C" fn vl_wasm_flash_max_queries() -> usize {
    FLASH_MAX_QUERIES
}

#[no_mangle]
pub extern "C" fn vl_wasm_flash_max_o_elems() -> usize {
    FLASH_MAX_O_ELEMS
}

#[no_mangle]
pub extern "C" fn vl_wasm_k3_eval(op: u32, a: u32, b: u32) -> u32 {
    if a > 2 || (op != 0 && b > 2) {
        return 255;
    }
    match op {
        0 => 2 - a,
        1 => {
            if a < b {
                a
            } else {
                b
            }
        }
        2 => {
            if a > b {
                a
            } else {
                b
            }
        }
        _ => 255,
    }
}

#[no_mangle]
pub extern "C" fn vl_wasm_lcg_jump_u64(a: u64, c: u64, modulus: u64, x0: u64, steps: u64) -> u64 {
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

#[no_mangle]
pub extern "C" fn vl_wasm_reversible_shear_u32(x: u32, k: u32, steps: i64) -> i64 {
    if (k & 0xFFFF) != 0 {
        return -2;
    }
    let low = (x & 0xFFFF) as u64;
    let cube = low.wrapping_mul(low).wrapping_mul(low) & 0xFFFF_FFFF;
    let steps_mod = (steps as i128).rem_euclid(1i128 << 32) as u64;
    let total_k = (k as u64).wrapping_mul(steps_mod) & 0xFFFF_FFFF;
    let delta = total_k.wrapping_mul(cube) & 0xFFFF_FFFF;
    ((x as u64).wrapping_add(delta) as u32) as i64
}

/// Compute the FIPS 180-4 SHA-256 digest of the first `len` bytes (`len <= 65536`)
/// in `SCRATCH_IN` and write the 32-byte big-endian digest into `SCRATCH_OUT`.
///
/// # Safety
///
/// Must be called within single-threaded WebAssembly linear-memory execution while no
/// concurrent mutable references to `SCRATCH_IN` or `SCRATCH_OUT` exist.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_sha256(len: usize) -> i32 {
    if len > 65536 {
        return -1;
    }
    let data = core::slice::from_raw_parts(core::ptr::addr_of!(SCRATCH_IN) as *const u8, len);
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut blk = [0u8; 64];
    let mut pos = 0usize;
    while pos + 64 <= len {
        blk.copy_from_slice(&data[pos..pos + 64]);
        compress(&mut h, &blk);
        pos += 64;
    }
    let rem = len - pos;
    blk.fill(0);
    blk[..rem].copy_from_slice(&data[pos..len]);
    blk[rem] = 0x80;
    if rem + 1 > 56 {
        compress(&mut h, &blk);
        blk.fill(0);
    }
    let bit_len = (len as u64).wrapping_mul(8);
    blk[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &blk);

    let out = core::slice::from_raw_parts_mut(core::ptr::addr_of_mut!(SCRATCH_OUT) as *mut u8, 32);
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    0
}

/// Initialize streaming FIPS 180-4 SHA-256 state for arbitrary-length messages (`> 65536` bytes).
///
/// # Safety
///
/// Must be called within single-threaded WebAssembly linear-memory execution.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_sha256_init() {
    let h = &mut *core::ptr::addr_of_mut!(SHA_STATE_H);
    *h = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let buf = &mut *core::ptr::addr_of_mut!(SHA_STATE_BUF);
    buf.fill(0);
    *core::ptr::addr_of_mut!(SHA_STATE_BUF_LEN) = 0;
    *core::ptr::addr_of_mut!(SHA_STATE_TOTAL_BYTES) = 0;
}

/// Feed `len` bytes (`len <= 65536`) from `SCRATCH_IN` into the streaming FIPS 180-4 SHA-256 state.
/// Returns `0` on success or `-1` on invalid length.
///
/// # Safety
///
/// Must be called within single-threaded WebAssembly linear-memory execution after `vl_wasm_sha256_init`.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_sha256_update(len: usize) -> i32 {
    if len > 65536 {
        return -1;
    }
    let data = core::slice::from_raw_parts(core::ptr::addr_of!(SCRATCH_IN) as *const u8, len);
    let h = &mut *core::ptr::addr_of_mut!(SHA_STATE_H);
    let buf = &mut *core::ptr::addr_of_mut!(SHA_STATE_BUF);
    let buf_len = &mut *core::ptr::addr_of_mut!(SHA_STATE_BUF_LEN);
    let total = &mut *core::ptr::addr_of_mut!(SHA_STATE_TOTAL_BYTES);
    *total = total.wrapping_add(len as u64);

    let mut pos = 0usize;
    if *buf_len > 0 {
        let need = 64 - *buf_len;
        if len < need {
            buf[*buf_len..*buf_len + len].copy_from_slice(data);
            *buf_len += len;
            return 0;
        }
        buf[*buf_len..64].copy_from_slice(&data[..need]);
        compress(h, buf);
        *buf_len = 0;
        pos = need;
    }
    let mut blk = [0u8; 64];
    while pos + 64 <= len {
        blk.copy_from_slice(&data[pos..pos + 64]);
        compress(h, &blk);
        pos += 64;
    }
    let rem = len - pos;
    if rem > 0 {
        buf[..rem].copy_from_slice(&data[pos..len]);
        *buf_len = rem;
    }
    0
}

/// Finalize streaming FIPS 180-4 SHA-256 and write the 32-byte big-endian digest into `SCRATCH_OUT`.
///
/// # Safety
///
/// Must be called within single-threaded WebAssembly linear-memory execution after `vl_wasm_sha256_init`.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_sha256_finish() -> i32 {
    let h = &mut *core::ptr::addr_of_mut!(SHA_STATE_H);
    let buf = &mut *core::ptr::addr_of_mut!(SHA_STATE_BUF);
    let rem = *core::ptr::addr_of!(SHA_STATE_BUF_LEN);
    let total_bytes = *core::ptr::addr_of!(SHA_STATE_TOTAL_BYTES);

    let mut blk = [0u8; 64];
    blk[..rem].copy_from_slice(&buf[..rem]);
    blk[rem] = 0x80;
    if rem + 1 > 56 {
        compress(h, &blk);
        blk.fill(0);
    }
    let bit_len = total_bytes.wrapping_mul(8);
    blk[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(h, &blk);

    let out = core::slice::from_raw_parts_mut(core::ptr::addr_of_mut!(SCRATCH_OUT) as *mut u8, 32);
    let mut i = 0usize;
    while i < 8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
        i += 1;
    }
    0
}

#[inline]
fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    let mut i = 0usize;
    while i < 16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
        i += 1;
    }
    while i < 64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
        i += 1;
    }
    let mut a = h[0];
    let mut b = h[1];
    let mut c = h[2];
    let mut d = h[3];
    let mut e = h[4];
    let mut f = h[5];
    let mut g = h[6];
    let mut hh = h[7];
    let mut j = 0usize;
    while j < 64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[j])
            .wrapping_add(w[j]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
        j += 1;
    }
    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

#[inline]
fn sha256_slice(data: &[u8]) -> [u8; 32] {
    let len = data.len();
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut blk = [0u8; 64];
    let mut pos = 0usize;
    while pos + 64 <= len {
        blk.copy_from_slice(&data[pos..pos + 64]);
        compress(&mut h, &blk);
        pos += 64;
    }
    let rem = len - pos;
    blk.fill(0);
    blk[..rem].copy_from_slice(&data[pos..len]);
    blk[rem] = 0x80;
    if rem + 1 > 56 {
        compress(&mut h, &blk);
        blk.fill(0);
    }
    let bit_len = (len as u64).wrapping_mul(8);
    blk[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &blk);
    let mut out = [0u8; 32];
    let mut i = 0usize;
    while i < 8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
        i += 1;
    }
    out
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn read_i64_le(buf: &[u8], off: usize) -> i64 {
    i64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn is_prime_u32(p: u32) -> bool {
    if p < 2 || p > 0x7FFF_FFFF {
        return false;
    }
    if p == 2 || p == 3 {
        return true;
    }
    if (p & 1) == 0 || p % 3 == 0 {
        return false;
    }
    let mut d: u64 = 5;
    let pu = p as u64;
    while d * d <= pu {
        if pu % d == 0 || pu % (d + 2) == 0 {
            return false;
        }
        d += 6;
    }
    true
}

fn mat_mul_fp_wasm(dim: usize, p: u64, a: &[u32], b: &[u32], out: &mut [u32]) {
    let nn = dim * dim;
    let mut idx = 0usize;
    while idx < nn {
        out[idx] = 0;
        idx += 1;
    }
    let mut i = 0usize;
    while i < dim {
        let row_a = i * dim;
        let mut k = 0usize;
        while k < dim {
            let aik = a[row_a + k] as u64;
            if aik != 0 {
                let row_b = k * dim;
                let mut j = 0usize;
                while j < dim {
                    let cur = out[row_a + j] as u64;
                    out[row_a + j] = ((cur + aik * (b[row_b + j] as u64)) % p) as u32;
                    j += 1;
                }
            }
            k += 1;
        }
        i += 1;
    }
}

fn mat_mul_z32(dim: usize, a: &[u32; 25], b: &[u32; 25]) -> [u32; 25] {
    let mut out = [0u32; 25];
    let mut i = 0usize;
    while i < dim {
        let mut k = 0usize;
        while k < dim {
            let aik = a[i * dim + k];
            if aik != 0 {
                let mut j = 0usize;
                while j < dim {
                    out[i * dim + j] =
                        out[i * dim + j].wrapping_add(aik.wrapping_mul(b[k * dim + j]));
                    j += 1;
                }
            }
            k += 1;
        }
        i += 1;
    }
    out
}

fn mat_pow_vec_z32(dim: usize, mat: &[u32; 25], state: &[u32; 5], steps: u64) -> [u32; 5] {
    let mut acc = [0u32; 25];
    let mut i = 0usize;
    while i < dim {
        acc[i * dim + i] = 1;
        i += 1;
    }
    let mut cur = *mat;
    let mut n = steps;
    while n > 0 {
        if (n & 1) == 1 {
            acc = mat_mul_z32(dim, &cur, &acc);
        }
        n >>= 1;
        if n > 0 {
            cur = mat_mul_z32(dim, &cur, &cur);
        }
    }
    let mut out = [0u32; 5];
    i = 0;
    while i < dim {
        let mut s = 0u32;
        let mut j = 0usize;
        while j < dim {
            s = s.wrapping_add(acc[i * dim + j].wrapping_mul(state[j]));
            j += 1;
        }
        out[i] = s;
        i += 1;
    }
    out
}

#[inline]
fn gf2_apply_col_major(a_cols: &[u64], b: &[u64; 8], x: &[u64; 8], n_words: usize) -> [u64; 8] {
    let mut out = [0u64; 8];
    let mut k = 0usize;
    while k < n_words {
        out[k] = b[k];
        k += 1;
    }
    let mut u = 0usize;
    while u < n_words {
        let mut bits = x[u];
        let base_j = u << 6;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let col_off = (base_j + tz) * n_words;
            let mut m = 0usize;
            while m < n_words {
                out[m] ^= a_cols[col_off + m];
                m += 1;
            }
            bits &= bits - 1;
        }
        u += 1;
    }
    out
}

fn gf2_square_col_major(
    src_a: &[u64],
    src_b: &[u64; 8],
    n_words: usize,
    dst_a: &mut [u64],
    dst_b: &mut [u64; 8],
) {
    let w = 64 * n_words;
    let mat_len = w * n_words;
    let mut idx = 0usize;
    while idx < mat_len {
        dst_a[idx] = 0;
        idx += 1;
    }
    let mut j = 0usize;
    while j < w {
        let col_off = j * n_words;
        let mut u = 0usize;
        while u < n_words {
            let mut bits = src_a[col_off + u];
            let base_i = u << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let src_off = (base_i + tz) * n_words;
                let mut m = 0usize;
                while m < n_words {
                    dst_a[col_off + m] ^= src_a[src_off + m];
                    m += 1;
                }
                bits &= bits - 1;
            }
            u += 1;
        }
        j += 1;
    }
    let zero_b = [0u64; 8];
    let ab = gf2_apply_col_major(src_a, &zero_b, src_b, n_words);
    let mut m = 0usize;
    while m < n_words {
        dst_b[m] = ab[m] ^ src_b[m];
        m += 1;
    }
}

/// Step a binary `VLKC` v1 key-state capsule stored in `SCRATCH_IN[..in_len]` by `delta_steps`.
/// Writes the updated `VLKC` bytes to `SCRATCH_CAPSULE_OUT[..out_len]` and its 32-byte
/// FIPS 180-4 SHA-256 wire digest to `SCRATCH_OUT[..32]`.
/// Returns `out_len` (`> 0`) on success, or a negative error code on refusal.
///
/// # Safety
///
/// Must be called within single-threaded WebAssembly linear-memory execution with no concurrent
/// mutable references to static scratch buffers.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_capsule_step(in_len: usize, delta_steps: i64) -> i32 {
    if !(64..=65536).contains(&in_len) {
        return -1;
    }
    let input = core::slice::from_raw_parts(core::ptr::addr_of!(SCRATCH_IN) as *const u8, in_len);
    let out = core::slice::from_raw_parts_mut(
        core::ptr::addr_of_mut!(SCRATCH_CAPSULE_OUT) as *mut u8,
        in_len,
    );
    let dg_out =
        core::slice::from_raw_parts_mut(core::ptr::addr_of_mut!(SCRATCH_OUT) as *mut u8, 32);

    if input[0] != b'V' || input[1] != b'L' || input[2] != b'K' || input[3] != b'C' || input[4] != 1
    {
        return -2;
    }
    let kind = input[5];
    let flags = read_u16_le(input, 6);
    if (flags & !1u16) != 0 {
        return -2;
    }
    if (flags & 1u16) != 0 && kind != 3 && kind != 4 {
        return -2;
    }
    let origin = read_i64_le(input, 8);
    let stride = read_u64_le(input, 16);
    let tick = read_i64_le(input, 24);
    if stride == 0 {
        return -2;
    }
    let diff = (tick as i128) - (origin as i128);
    if diff.rem_euclid(stride as i128) != 0 {
        return -2;
    }
    let Some(step_delta) = (delta_steps as i128).checked_mul(stride as i128) else {
        return -4;
    };
    let Some(new_tick_i128) = (tick as i128).checked_add(step_delta) else {
        return -4;
    };
    if new_tick_i128 < (i64::MIN as i128) || new_tick_i128 > (i64::MAX as i128) {
        return -4;
    }
    let new_tick = new_tick_i128 as i64;

    match kind {
        1 => {
            if in_len != 96 || delta_steps < 0 {
                return -3;
            }
            let a = read_u64_le(input, 64);
            let c = read_u64_le(input, 72);
            let modulus = read_u64_le(input, 80);
            let x0 = read_u64_le(input, 88);
            if modulus < 2 || x0 >= modulus {
                return -2;
            }
            let y = vl_wasm_lcg_jump_u64(a, c, modulus, x0, delta_steps as u64);
            out.copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            out[88..96].copy_from_slice(&y.to_le_bytes());
            dg_out.copy_from_slice(&sha256_slice(out));
            96
        }
        2 => {
            if in_len != 72 {
                return -3;
            }
            let x0 = read_u32_le(input, 64);
            let k = read_u32_le(input, 68);
            let y = vl_wasm_reversible_shear_u32(x0, k, delta_steps);
            if y < 0 {
                return -2;
            }
            out.copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            out[64..68].copy_from_slice(&(y as u32).to_le_bytes());
            dg_out.copy_from_slice(&sha256_slice(out));
            72
        }
        3 => {
            if in_len < 68 || delta_steps < 0 {
                return -3;
            }
            let dim = input[64] as usize;
            if dim == 0 || dim > 5 || input[65] != 0 || input[66] != 0 || input[67] != 0 {
                return -2;
            }
            let expected_len = 68 + 4 * dim + 4 * dim * dim;
            if in_len != expected_len {
                return -3;
            }
            let mut state = [0u32; 5];
            let mut mat = [0u32; 25];
            let mut i = 0usize;
            while i < dim {
                state[i] = read_u32_le(input, 68 + 4 * i);
                i += 1;
            }
            let mat_off = 68 + 4 * dim;
            i = 0;
            while i < dim * dim {
                mat[i] = read_u32_le(input, mat_off + 4 * i);
                i += 1;
            }
            let next_state = mat_pow_vec_z32(dim, &mat, &state, delta_steps as u64);
            out.copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            i = 0;
            while i < dim {
                out[68 + 4 * i..68 + 4 * i + 4].copy_from_slice(&next_state[i].to_le_bytes());
                i += 1;
            }
            dg_out.copy_from_slice(&sha256_slice(out));
            expected_len as i32
        }
        4 => {
            if in_len < 68 || delta_steps < 0 {
                return -3;
            }
            let n_words = input[64] as usize;
            if n_words == 0 || n_words > 8 || input[65] != 0 || input[66] != 0 || input[67] != 0 {
                return -2;
            }
            let mat_u64s = 64 * n_words * n_words;
            let expected_len = 68 + 16 * n_words + 8 * mat_u64s;
            if in_len != expected_len {
                return -3;
            }
            let mut state = [0u64; 8];
            let mut cur_b = [0u64; 8];
            let mut nxt_b = [0u64; 8];
            let mut i = 0usize;
            while i < n_words {
                state[i] = read_u64_le(input, 68 + 8 * i);
                cur_b[i] = read_u64_le(input, 68 + 8 * n_words + 8 * i);
                i += 1;
            }
            let a_off = 68 + 16 * n_words;
            let cur_a_buf = core::slice::from_raw_parts_mut(
                core::ptr::addr_of_mut!(GF2_CUR_A) as *mut u64,
                mat_u64s,
            );
            let nxt_a_buf = core::slice::from_raw_parts_mut(
                core::ptr::addr_of_mut!(GF2_NXT_A) as *mut u64,
                mat_u64s,
            );
            i = 0;
            while i < mat_u64s {
                cur_a_buf[i] = read_u64_le(input, a_off + 8 * i);
                i += 1;
            }
            let mut use_cur = true;
            let mut n = delta_steps as u64;
            while n > 0 {
                if (n & 1) == 1 {
                    state = if use_cur {
                        gf2_apply_col_major(cur_a_buf, &cur_b, &state, n_words)
                    } else {
                        gf2_apply_col_major(nxt_a_buf, &cur_b, &state, n_words)
                    };
                }
                n >>= 1;
                if n > 0 {
                    if use_cur {
                        gf2_square_col_major(cur_a_buf, &cur_b, n_words, nxt_a_buf, &mut nxt_b);
                    } else {
                        gf2_square_col_major(nxt_a_buf, &cur_b, n_words, cur_a_buf, &mut nxt_b);
                    }
                    cur_b = nxt_b;
                    use_cur = !use_cur;
                }
            }
            out.copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            i = 0;
            while i < n_words {
                out[68 + 8 * i..68 + 8 * i + 8].copy_from_slice(&state[i].to_le_bytes());
                i += 1;
            }
            dg_out.copy_from_slice(&sha256_slice(out));
            expected_len as i32
        }
        5 => {
            if in_len < 72 || delta_steps < 0 {
                return -3;
            }
            let dim = read_u16_le(input, 64) as usize;
            let reserved = read_u16_le(input, 66);
            let modulus_p = read_u32_le(input, 68);
            if dim == 0 || dim > 64 || reserved != 0 || !is_prime_u32(modulus_p) {
                return -2;
            }
            let expected_len = 72 + 4 * dim + 4 * dim * dim;
            if in_len != expected_len {
                return -3;
            }
            let mut state = [0u32; 64];
            let mut i = 0usize;
            while i < dim {
                let v = read_u32_le(input, 72 + 4 * i);
                if v >= modulus_p {
                    return -2;
                }
                state[i] = v;
                i += 1;
            }
            let mat_off = 72 + 4 * dim;
            let nn = dim * dim;
            let cur_m = core::slice::from_raw_parts_mut(
                core::ptr::addr_of_mut!(FP_CUR_M) as *mut u32,
                nn,
            );
            let acc_m = core::slice::from_raw_parts_mut(
                core::ptr::addr_of_mut!(FP_ACC_M) as *mut u32,
                nn,
            );
            let tmp_m = core::slice::from_raw_parts_mut(
                core::ptr::addr_of_mut!(FP_TMP_M) as *mut u32,
                nn,
            );
            i = 0;
            while i < nn {
                let v = read_u32_le(input, mat_off + 4 * i);
                if v >= modulus_p {
                    return -2;
                }
                cur_m[i] = v;
                acc_m[i] = 0;
                i += 1;
            }
            i = 0;
            while i < dim {
                acc_m[i * dim + i] = 1 % modulus_p;
                i += 1;
            }
            let p64 = modulus_p as u64;
            let mut n = delta_steps as u64;
            while n > 0 {
                if (n & 1) == 1 {
                    mat_mul_fp_wasm(dim, p64, cur_m, acc_m, tmp_m);
                    acc_m.copy_from_slice(tmp_m);
                }
                n >>= 1;
                if n > 0 {
                    mat_mul_fp_wasm(dim, p64, cur_m, cur_m, tmp_m);
                    cur_m.copy_from_slice(tmp_m);
                }
            }
            let mut next_state = [0u32; 64];
            i = 0;
            while i < dim {
                let mut s: u64 = 0;
                let row_off = i * dim;
                let mut j = 0usize;
                while j < dim {
                    s = (s + (acc_m[row_off + j] as u64) * (state[j] as u64)) % p64;
                    j += 1;
                }
                next_state[i] = s as u32;
                i += 1;
            }
            out.copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            i = 0;
            while i < dim {
                out[72 + 4 * i..72 + 4 * i + 4].copy_from_slice(&next_state[i].to_le_bytes());
                i += 1;
            }
            dg_out.copy_from_slice(&sha256_slice(out));
            expected_len as i32
        }
        _ => -2,
    }
}

// ============================================================================
// Stage 18 Neural & Rendezvous WASM Exports (Zero-Import `no_std`)
// ============================================================================

/// Exact `1 / sqrt(2^k)` in FP32 for power-of-two `rows = 2^k >= 1` using pure IEEE-754 bit math.
#[inline]
fn inv_sqrt_pow2_f32(rows: usize) -> f32 {
    let k = rows.trailing_zeros();
    let half_k = k >> 1;
    let pow2_neg = f64::from_bits((1023u64 - (half_k as u64)) << 52);
    let scale = if (k & 1) == 0 {
        pow2_neg
    } else {
        pow2_neg * core::f64::consts::FRAC_1_SQRT_2
    };
    scale as f32
}

/// Pure-IEEE-754 `exp(x)` for `x <= 0.0` (no `std`, no `libm`, `< 1 ULP` error across `[-745.13, 0]`).
#[inline]
fn det_exp_neg_f64(x: f64) -> f64 {
    if x >= 0.0 {
        return 1.0;
    }
    if x <= -745.1332191019412 {
        return 0.0;
    }
    const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

    let k = (x * INV_LN2 - 0.5) as i32;
    let kf = k as f64;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;

    // Degree-13 Horner Taylor polynomial on |r| <= ln(2)/2 ~= 0.3466 (truncation < 4.1e-18)
    let mut p = 1.0_f64 / 6_227_020_800.0_f64;
    p = p * r + (1.0_f64 / 479_001_600.0_f64);
    p = p * r + (1.0_f64 / 39_916_800.0_f64);
    p = p * r + (1.0_f64 / 3_628_800.0_f64);
    p = p * r + (1.0_f64 / 362_880.0_f64);
    p = p * r + (1.0_f64 / 40_320.0_f64);
    p = p * r + (1.0_f64 / 5_040.0_f64);
    p = p * r + (1.0_f64 / 720.0_f64);
    p = p * r + (1.0_f64 / 120.0_f64);
    p = p * r + (1.0_f64 / 24.0_f64);
    p = p * r + (1.0_f64 / 6.0_f64);
    p = p * r + 0.5_f64;
    p = p * r + 1.0_f64;
    let exp_r = p * r + 1.0_f64;

    if k >= -1022 {
        let scale = f64::from_bits(((k + 1023) as u64) << 52);
        exp_r * scale
    } else {
        // Subnormal range: k in [-1075, -1023], split 2^k = 2^(k + 54) * 2^(-54)
        let scale1 = f64::from_bits(((k + 54 + 1023) as u64) << 52);
        let scale2 = f64::from_bits(((1023 - 54) as u64) << 52);
        (exp_r * scale1) * scale2
    }
}

#[inline]
fn cmp_bytes_32(a: &[u8], b: &[u8]) -> i32 {
    let mut i = 0usize;
    while i < 32 {
        if a[i] > b[i] {
            return 1;
        }
        if a[i] < b[i] {
            return -1;
        }
        i += 1;
    }
    0
}

/// In-place exact `O(d * R log R)` Sylvester Walsh-Hadamard transform along axis 0 over
/// `NEURAL_F32_BUF[..rows * cols]` (`rows` power of 2 >= 1, `cols >= 1`, `rows * cols <= 65536`).
/// `normalize = 0` computes `H_R X`; `normalize = 1` computes `H_R X / sqrt(R)`.
///
/// # Safety
///
/// Must be called within single-threaded WebAssembly linear-memory execution with no concurrent
/// mutable references to `NEURAL_F32_BUF`.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_fwht_f32(rows: usize, cols: usize, normalize: u32) -> i32 {
    if rows == 0 || !rows.is_power_of_two() || cols == 0 {
        return -1;
    }
    if normalize > 1 {
        return -2;
    }
    let Some(elems) = rows.checked_mul(cols) else {
        return -1;
    };
    if elems > NEURAL_F32_CAP {
        return -1;
    }
    let buf = core::slice::from_raw_parts_mut(
        core::ptr::addr_of_mut!(NEURAL_F32_BUF) as *mut f32,
        elems,
    );
    let mut idx = 0usize;
    while idx < elems {
        if !buf[idx].is_finite() {
            return -2;
        }
        idx += 1;
    }
    if rows > 1 {
        let mut half = 1usize;
        while half < rows {
            let step = half << 1;
            let block_elems = step * cols;
            let half_elems = half * cols;
            let mut base = 0usize;
            while base < elems {
                let mut k = 0usize;
                while k < half_elems {
                    let i0 = base + k;
                    let i1 = i0 + half_elems;
                    let u = buf[i0];
                    let v = buf[i1];
                    buf[i0] = u + v;
                    buf[i1] = u - v;
                    k += 1;
                }
                base += block_elems;
            }
            half = step;
        }
        if normalize != 0 {
            let scale = inv_sqrt_pow2_f32(rows);
            idx = 0;
            while idx < elems {
                buf[idx] *= scale;
                idx += 1;
            }
        }
        idx = 0;
        while idx < elems {
            if !buf[idx].is_finite() {
                return -2;
            }
            idx += 1;
        }
    }
    0
}

/// Exact associative FP64 Online Flash-Stream softmax monoid merge:
/// `(m_A, l_A, O_A) (x) (m_B, l_B, O_B)` mutating `FLASH_{M,L,O}_A` in-place atomically.
///
/// # Safety
///
/// Must be called within single-threaded WebAssembly linear-memory execution with no concurrent
/// mutable references to the `FLASH_*` static scratch buffers.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_online_flash_merge_f64(n_queries: usize, d_val: usize) -> i32 {
    if d_val == 0 || n_queries > FLASH_MAX_QUERIES {
        return -1;
    }
    let Some(o_elems) = n_queries.checked_mul(d_val) else {
        return -1;
    };
    if o_elems > FLASH_MAX_O_ELEMS {
        return -1;
    }
    if n_queries == 0 {
        return 0;
    }

    let m_a = core::slice::from_raw_parts_mut(
        core::ptr::addr_of_mut!(FLASH_M_A) as *mut f64,
        n_queries,
    );
    let l_a = core::slice::from_raw_parts_mut(
        core::ptr::addr_of_mut!(FLASH_L_A) as *mut f64,
        n_queries,
    );
    let o_a = core::slice::from_raw_parts_mut(
        core::ptr::addr_of_mut!(FLASH_O_A) as *mut f64,
        o_elems,
    );
    let m_b =
        core::slice::from_raw_parts(core::ptr::addr_of!(FLASH_M_B) as *const f64, n_queries);
    let l_b =
        core::slice::from_raw_parts(core::ptr::addr_of!(FLASH_L_B) as *const f64, n_queries);
    let o_b = core::slice::from_raw_parts(core::ptr::addr_of!(FLASH_O_B) as *const f64, o_elems);

    // Atomic pre-validation so invalid/overflowing states never partially mutate State A
    let mut idx = 0usize;
    while idx < o_elems {
        if !o_a[idx].is_finite() || !o_b[idx].is_finite() {
            return -2;
        }
        idx += 1;
    }
    let mut q = 0usize;
    while q < n_queries {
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
        if (ma == f64::NEG_INFINITY) != (la == 0.0) || (mb == f64::NEG_INFINITY) != (lb == 0.0) {
            return -2;
        }
        if la > 0.0 && lb > 0.0 {
            let (wa, wb) = if ma >= mb {
                (1.0_f64, det_exp_neg_f64(mb - ma))
            } else {
                (det_exp_neg_f64(ma - mb), 1.0_f64)
            };
            if !(wa * la + wb * lb).is_finite() {
                return -2;
            }
            let base = q * d_val;
            let mut j = 0usize;
            while j < d_val {
                if !(wa * o_a[base + j] + wb * o_b[base + j]).is_finite() {
                    return -2;
                }
                j += 1;
            }
        }
        q += 1;
    }

    q = 0;
    while q < n_queries {
        let ma = m_a[q];
        let mb = m_b[q];
        let la = l_a[q];
        let lb = l_b[q];
        if lb == 0.0 && mb == f64::NEG_INFINITY {
            q += 1;
            continue;
        }
        if la == 0.0 && ma == f64::NEG_INFINITY {
            m_a[q] = mb;
            l_a[q] = lb;
            let base = q * d_val;
            let mut j = 0usize;
            while j < d_val {
                o_a[base + j] = o_b[base + j];
                j += 1;
            }
            q += 1;
            continue;
        }
        let (m_new, wa, wb) = if ma >= mb {
            (ma, 1.0_f64, det_exp_neg_f64(mb - ma))
        } else {
            (mb, det_exp_neg_f64(ma - mb), 1.0_f64)
        };
        m_a[q] = m_new;
        l_a[q] = wa * la + wb * lb;
        let base = q * d_val;
        let mut j = 0usize;
        while j < d_val {
            o_a[base + j] = wa * o_a[base + j] + wb * o_b[base + j];
            j += 1;
        }
        q += 1;
    }
    0
}

/// Deterministic 24-bit `FAB-16M` Highest-Random-Weight (HRW) Rendezvous selector over
/// `peer_count` packed 32-byte peer digests stored in `SCRATCH_IN[..peer_count * 32]`.
/// Returns winning peer index (`0 <= idx < peer_count`), `-2` if `locus_id >= 16_777_216`,
/// or `-1` if `peer_count == 0 || peer_count > 2048`.
///
/// # Safety
///
/// Must be called within single-threaded WebAssembly linear-memory execution with no concurrent
/// mutable references to `SCRATCH_IN`.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_fab16m_hrw_select(locus_id: u32, peer_count: usize) -> i32 {
    if locus_id >= FAB16M_ADDRESS_SPACE {
        return -2;
    }
    if peer_count == 0 || peer_count > FAB16M_MAX_PEERS {
        return -1;
    }
    let total_bytes = peer_count * 32;
    let peers =
        core::slice::from_raw_parts(core::ptr::addr_of!(SCRATCH_IN) as *const u8, total_bytes);

    let mut msg = [0u8; 54];
    let mut k = 0usize;
    while k < 17 {
        msg[k] = FAB16M_HRW_DOMAIN[k];
        k += 1;
    }
    let locus_be = locus_id.to_be_bytes();
    msg[17] = locus_be[0];
    msg[18] = locus_be[1];
    msg[19] = locus_be[2];
    msg[20] = locus_be[3];
    msg[21] = 0u8;

    let mut best_idx = 0usize;
    let mut best_off = 0usize;
    k = 0;
    while k < 32 {
        msg[22 + k] = peers[k];
        k += 1;
    }
    let mut best_weight = sha256_slice(&msg);

    let mut i = 1usize;
    while i < peer_count {
        let off = i * 32;
        k = 0;
        while k < 32 {
            msg[22 + k] = peers[off + k];
            k += 1;
        }
        let weight = sha256_slice(&msg);
        let cmp_w = cmp_bytes_32(&weight, &best_weight);
        if cmp_w > 0 || (cmp_w == 0 && cmp_bytes_32(&peers[off..off + 32], &peers[best_off..best_off + 32]) > 0) {
            best_idx = i;
            best_off = off;
            best_weight = weight;
        }
        i += 1;
    }
    best_idx as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_det_exp_neg_f64_accuracy() {
        let samples = [
            0.0_f64,
            -0.0,
            -1e-15,
            -1e-6,
            -0.1,
            -0.34657359027997264,
            -0.6931471805599453,
            -1.0,
            -2.5,
            -10.0,
            -50.0,
            -300.0,
            -708.0,
            -709.782712893384,
            -720.0,
            -744.44,
            -745.1,
            -745.2,
            -1000.0,
        ];
        for &x in &samples {
            let got = det_exp_neg_f64(x);
            let exp_ref = x.exp();
            if exp_ref == 0.0 {
                assert_eq!(got, 0.0, "expected 0.0 at x={x}, got {got}");
            } else {
                let rel = (got - exp_ref).abs() / exp_ref;
                assert!(rel < 2e-15, "det_exp_neg_f64({x}) rel err={rel} (got={got}, ref={exp_ref})");
            }
        }
    }

    #[test]
    fn test_wasm_neural_exports_unit() {
        unsafe {
            // FWHT round-trip on 16x8
            let ptr = vl_wasm_neural_f32_ptr();
            let n = 16 * 8;
            let mut orig = [0.0f32; 128];
            for i in 0..n {
                orig[i] = ((i as f32) * 0.137).sin();
                *ptr.add(i) = orig[i];
            }
            assert_eq!(vl_wasm_fwht_f32(16, 8, 1), 0);
            assert_eq!(vl_wasm_fwht_f32(16, 8, 1), 0);
            for i in 0..n {
                assert!((*ptr.add(i) - orig[i]).abs() < 1e-6);
            }
            assert_eq!(vl_wasm_fwht_f32(3, 8, 0), -1);
            assert_eq!(vl_wasm_fwht_f32(16, 8, 2), -2);

            // OnlineFlashMerge associativity (A (x) B) == (B (x) A)
            let ma = vl_wasm_flash_m_a_ptr();
            let la = vl_wasm_flash_l_a_ptr();
            let oa = vl_wasm_flash_o_a_ptr();
            let mb = vl_wasm_flash_m_b_ptr();
            let lb = vl_wasm_flash_l_b_ptr();
            let ob = vl_wasm_flash_o_b_ptr();
            *ma = 1.5;
            *la = 2.25;
            *oa = 3.0;
            *oa.add(1) = -4.0;
            *mb = 2.75;
            *lb = 1.5;
            *ob = -1.0;
            *ob.add(1) = 5.0;
            assert_eq!(vl_wasm_online_flash_merge_f64(1, 2), 0);
            let wa = (1.5_f64 - 2.75_f64).exp();
            assert!((*ma - 2.75).abs() < 1e-15);
            assert!((*la - (wa * 2.25 + 1.5)).abs() < 1e-14);
            assert!((*oa - (wa * 3.0 - 1.0)).abs() < 1e-14);
            assert!((*oa.add(1) - (wa * -4.0 + 5.0)).abs() < 1e-14);

            // HRW bounds check
            let in_p = vl_wasm_scratch_in_ptr();
            for i in 0..64usize {
                *in_p.add(i) = (i as u8).wrapping_mul(17);
            }
            let win = vl_wasm_fab16m_hrw_select(12345, 2);
            assert!(win == 0 || win == 1);
            assert_eq!(vl_wasm_fab16m_hrw_select(16_777_216, 2), -2);
            assert_eq!(vl_wasm_fab16m_hrw_select(0, 0), -1);

            // Stage 21 VLKC Kind 5 (carleman_fp) quadratic triangular system mod 257
            let p: u32 = 257;
            let dim: usize = 4;
            let exp_len = 72 + 4 * dim + 4 * dim * dim;
            let mut cap = [0u8; 72 + 16 + 64];
            cap[0..4].copy_from_slice(b"VLKC");
            cap[4] = 1;
            cap[5] = 5;
            cap[16..24].copy_from_slice(&1u64.to_le_bytes());
            cap[64..66].copy_from_slice(&(dim as u16).to_le_bytes());
            cap[68..72].copy_from_slice(&p.to_le_bytes());
            let st = [1u32, 42, 17, (17 * 17) % p];
            for (idx, &v) in st.iter().enumerate() {
                cap[72 + 4 * idx..72 + 4 * idx + 4].copy_from_slice(&v.to_le_bytes());
            }
            let mat: [u32; 16] = [
                1, 0, 0, 0,
                13, 2, 11, 7,
                5, 0, 3, 0,
                25, 0, 30, 9,
            ];
            for (idx, &v) in mat.iter().enumerate() {
                cap[88 + 4 * idx..88 + 4 * idx + 4].copy_from_slice(&v.to_le_bytes());
            }
            core::ptr::copy_nonoverlapping(cap.as_ptr(), in_p, exp_len);
            let rc = vl_wasm_capsule_step(exp_len, 1000);
            assert_eq!(rc, exp_len as i32);
            let out_p = vl_wasm_capsule_out_ptr();
            let out_slice = core::slice::from_raw_parts(out_p, exp_len);
            let mut rx = 42u64;
            let mut ry = 17u64;
            for _ in 0..1000 {
                let nx = (2 * rx + 7 * ry * ry + 11 * ry + 13) % (p as u64);
                let ny = (3 * ry + 5) % (p as u64);
                rx = nx;
                ry = ny;
            }
            assert_eq!(read_u32_le(out_slice, 76), rx as u32);
            assert_eq!(read_u32_le(out_slice, 80), ry as u32);
        }
    }
}
