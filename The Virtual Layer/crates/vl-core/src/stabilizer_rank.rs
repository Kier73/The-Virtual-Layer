//! Stage 31 Frontier F12 — Zero-Dependency Native Rust Exact Cyclotomic QPG-6
//! Bravyi–Gosset CH-Form Stabilizer-Rank Strong Quantum Simulator.
//!
//! Mathematical & Algorithmic Architecture:
//! 1. **Exact Cyclotomic Ring $\mathbb{Z}[\zeta_8, 1/\sqrt{2}]$ with Arbitrary-Precision `BigInt`:**
//!    Every branch coefficient in QPG-6 / Pair-2 / Single-1 magic-state decompositions AND every
//!    nonzero CH-form stabilizer amplitude $\langle x | \phi_b \rangle$ is a pure cyclotomic monomial
//!    $\omega^{r_b} / (\sqrt{2})^{e_b}$ ($\omega = e^{i\pi/4}$, $\omega^4 = -1$, $\sqrt{2} = \omega - \omega^3$).
//!    Summing $B$ branches buckets exact integer signs into $O(n + 2t)$ exponent bins (`[i64; 4]`),
//!    followed by one exact arbitrary-precision `BigInt` Horner collapse and canonical reduction —
//!    guaranteeing zero floating-point drift and zero integer overflow for arbitrary qubit counts $n$.
//! 2. **Single-Pass $O(n \cdot W)$ Bit-Packed CH-Form (`W = ceil((n+t)/64)`):**
//!    - Contiguous `CHRow<W>` layout keeps `(F[p], G[p], M[p], gamma[p])` in one cache stream.
//!    - Commuting right-multiplied `CX`/`CZ`/`S` batches inside Bravyi–Gosset Proposition 4 (`apply_h`)
//!      fuse into a SINGLE $O(n \cdot W)$ linear pass instead of $O(n^2 \cdot W)$.
//!    - Direct $O(W)$ `apply_x`, `apply_y`, `apply_swap` avoid double-Hadamard overhead.
//!    - Monomorphized const-generic kernels for `W in {1, 2, 3, 4, 8}` (up to 512 qubits) plus
//!      unbounded `CHStateDyn` fallback for $> 512$ qubits.
//! 3. **Exact Commuting Segment-Tree Branching + Zero-Dependency `std::thread::scope` Parallelism:**
//!    Magic-state block $B_k$ is prepared right before the first $T$-gate consuming an ancilla in $B_k$;
//!    earlier Clifford segments act strictly on disjoint qubits and run only once per ancestor node,
//!    with preallocated per-thread DFS state stacks (zero heap allocations inside tree traversal) and
//!    exact commutative bin reduction guaranteeing bit-for-bit determinism across any thread count.

use core::cmp::Ordering;
use core::ffi::c_void;
use core::slice;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use crate::{ranges_overlap, valid_slice_span};

// ============================================================================
// 1. Gate Opcode Contract (contiguous 3x u32 per gate: [op, q0, q1])
// ============================================================================

pub const OP_I: u32 = 0;
pub const OP_H: u32 = 1;
pub const OP_S: u32 = 2;
pub const OP_SDG: u32 = 3;
pub const OP_Z: u32 = 4;
pub const OP_X: u32 = 5;
pub const OP_Y: u32 = 6;
pub const OP_CX: u32 = 7;
pub const OP_CZ: u32 = 8;
pub const OP_SWAP: u32 = 9;
pub const OP_T: u32 = 10;
pub const OP_TDG: u32 = 11;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateOp {
    pub op: u32,
    pub q0: usize,
    pub q1: usize,
}

// ============================================================================
// 2. Zero-Dependency Exact Arbitrary-Precision Signed Integer (`BigInt`)
//    and Canonical Cyclotomic Ring Z[zeta_8, 1/sqrt(2)]
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigInt {
    neg: bool,
    limbs: Vec<u64>, // little-endian base 2^64; canonical: no trailing 0 limbs, empty => !neg
}

impl BigInt {
    #[inline]
    pub fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
        }
    }

    #[inline]
    pub fn from_i64(v: i64) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self {
                neg: v < 0,
                limbs: vec![v.unsigned_abs()],
            }
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    pub fn lsb(&self) -> u64 {
        self.limbs.first().copied().unwrap_or(0) & 1
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }

    fn cmp_abs(a: &[u64], b: &[u64]) -> Ordering {
        match a.len().cmp(&b.len()) {
            Ordering::Equal => {
                for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
                    match x.cmp(&y) {
                        Ordering::Equal => continue,
                        ord => return ord,
                    }
                }
                Ordering::Equal
            }
            ord => ord,
        }
    }

    fn add_abs(a: &[u64], b: &[u64]) -> Vec<u64> {
        let len = a.len().max(b.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0u128;
        for i in 0..len {
            let av = a.get(i).copied().unwrap_or(0) as u128;
            let bv = b.get(i).copied().unwrap_or(0) as u128;
            let s = av + bv + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        out
    }

    /// Precondition: `cmp_abs(a, b) != Ordering::Less`.
    fn sub_abs(a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = Vec::with_capacity(a.len());
        let mut borrow = 0u64;
        for (i, &av) in a.iter().enumerate() {
            let bv = b.get(i).copied().unwrap_or(0);
            let (d1, b1) = av.overflowing_sub(bv);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out.push(d2);
            borrow = u64::from(b1 || b2);
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    fn add_signed(&self, other_neg: bool, other_limbs: &[u64]) -> Self {
        if other_limbs.is_empty() {
            return self.clone();
        }
        if self.limbs.is_empty() {
            return Self {
                neg: other_neg,
                limbs: other_limbs.to_vec(),
            };
        }
        if self.neg == other_neg {
            Self {
                neg: self.neg,
                limbs: Self::add_abs(&self.limbs, other_limbs),
            }
        } else {
            match Self::cmp_abs(&self.limbs, other_limbs) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self {
                    neg: self.neg,
                    limbs: Self::sub_abs(&self.limbs, other_limbs),
                },
                Ordering::Less => Self {
                    neg: other_neg,
                    limbs: Self::sub_abs(other_limbs, &self.limbs),
                },
            }
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        self.add_signed(other.neg, &other.limbs)
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add_signed(!other.neg, &other.limbs)
    }

    pub fn add_assign_i64(&mut self, v: i64) {
        if v == 0 {
            return;
        }
        let mag = [v.unsigned_abs()];
        *self = self.add_signed(v < 0, &mag);
    }

    /// Exact division by 2; precondition: `self.lsb() == 0`.
    pub fn shr1_exact(&mut self) {
        if self.limbs.is_empty() {
            return;
        }
        let n = self.limbs.len();
        for i in 0..n {
            let next_lsb = if i + 1 < n { self.limbs[i + 1] & 1 } else { 0 };
            self.limbs[i] = (self.limbs[i] >> 1) | (next_lsb << 63);
        }
        self.normalize();
    }

    pub fn shl_bits(&mut self, bits: usize) {
        if self.limbs.is_empty() || bits == 0 {
            return;
        }
        let word_shift = bits >> 6;
        let bit_shift = bits & 63;
        let old_len = self.limbs.len();
        let mut out = vec![0u64; word_shift + old_len + usize::from(bit_shift != 0)];
        if bit_shift == 0 {
            out[word_shift..word_shift + old_len].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u64;
            for (i, &w) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (w << bit_shift) | carry;
                carry = w >> (64 - bit_shift);
            }
            if carry != 0 {
                out[word_shift + old_len] = carry;
            }
        }
        self.limbs = out;
        self.normalize();
    }

    /// Minimal signed two's-complement little-endian bytes (`0` -> empty slice).
    /// Matches Python `int.from_bytes(buf, "little", signed=True)` exactly for all integers.
    pub fn to_signed_le_bytes(&self) -> Vec<u8> {
        if self.limbs.is_empty() {
            return Vec::new();
        }
        let mut bytes = Vec::with_capacity(self.limbs.len() * 8 + 1);
        for &w in &self.limbs {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        while bytes.last() == Some(&0) {
            bytes.pop();
        }
        if !self.neg {
            if (bytes[bytes.len() - 1] & 0x80) != 0 {
                bytes.push(0x00);
            }
            return bytes;
        }
        // Negative: two's complement of positive magnitude
        let mut carry = 1u16;
        for b in &mut bytes {
            let s = ((!*b) as u16) + carry;
            *b = s as u8;
            carry = s >> 8;
        }
        if (bytes[bytes.len() - 1] & 0x80) == 0 {
            bytes.push(0xFF);
        }
        while bytes.len() > 1
            && bytes[bytes.len() - 1] == 0xFF
            && (bytes[bytes.len() - 2] & 0x80) != 0
        {
            bytes.pop();
        }
        bytes
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cyclotomic8Big {
    pub a: [BigInt; 4],
    pub k: u32,
}

impl Cyclotomic8Big {
    pub fn zero() -> Self {
        Self {
            a: [
                BigInt::zero(),
                BigInt::zero(),
                BigInt::zero(),
                BigInt::zero(),
            ],
            k: 0,
        }
    }

    pub fn is_zero(&self) -> bool {
        self.a.iter().all(BigInt::is_zero)
    }

    /// Multiply `[a0, a1, a2, a3]` by `sqrt(2) = omega - omega^3`:
    /// `(a0 + a1*w + a2*w^2 + a3*w^3)(w - w^3) = (a1 - a3) + (a0 + a2)*w + (a1 + a3)*w^2 + (a2 - a0)*w^3`.
    fn mul_sqrt2_vec(a: &[BigInt; 4]) -> [BigInt; 4] {
        [
            a[1].sub(&a[3]),
            a[0].add(&a[2]),
            a[1].add(&a[3]),
            a[2].sub(&a[0]),
        ]
    }

    /// Exact Horner collapse and canonical reduction of exponent-bucketed monomials:
    /// `sum_{idx} bins[idx] / (sqrt(2))^(idx - offset)`.
    pub fn from_bins(bins: &[[i64; 4]], offset: i32) -> Self {
        let Some(lo) = bins.iter().position(|b| *b != [0, 0, 0, 0]) else {
            return Self::zero();
        };
        let hi = bins
            .iter()
            .rposition(|b| *b != [0, 0, 0, 0])
            .unwrap_or(lo);

        let mut acc = [
            BigInt::from_i64(bins[lo][0]),
            BigInt::from_i64(bins[lo][1]),
            BigInt::from_i64(bins[lo][2]),
            BigInt::from_i64(bins[lo][3]),
        ];
        for bin in &bins[(lo + 1)..=hi] {
            acc = Self::mul_sqrt2_vec(&acc);
            for (dst, &val) in acc.iter_mut().zip(bin.iter()) {
                if val != 0 {
                    dst.add_assign_i64(val);
                }
            }
        }

        if acc.iter().all(BigInt::is_zero) {
            return Self::zero();
        }

        let mut k_signed = (hi as i32) - offset;
        if k_signed < 0 {
            let pos = (-k_signed) as usize;
            let pairs = pos >> 1;
            let rem = pos & 1;
            if pairs > 0 {
                for x in &mut acc {
                    x.shl_bits(pairs);
                }
            }
            if rem == 1 {
                acc = Self::mul_sqrt2_vec(&acc);
            }
            k_signed = 0;
        }
        let mut k = k_signed as u32;

        while k >= 2 && acc.iter().all(|x| x.lsb() == 0) {
            for x in &mut acc {
                x.shr1_exact();
            }
            k -= 2;
        }

        while k >= 1
            && ((acc[0].lsb() ^ acc[2].lsb()) & 1) == 0
            && ((acc[1].lsb() ^ acc[3].lsb()) & 1) == 0
        {
            let mut b0 = acc[1].sub(&acc[3]);
            let mut b1 = acc[0].add(&acc[2]);
            let mut b2 = acc[1].add(&acc[3]);
            let mut b3 = acc[2].sub(&acc[0]);
            b0.shr1_exact();
            b1.shr1_exact();
            b2.shr1_exact();
            b3.shr1_exact();
            acc = [b0, b1, b2, b3];
            k -= 1;
        }

        if acc.iter().all(BigInt::is_zero) {
            return Self::zero();
        }
        Self { a: acc, k }
    }

    pub fn serialize_into(&self, out: &mut Vec<u8>) {
        let b0 = self.a[0].to_signed_le_bytes();
        let b1 = self.a[1].to_signed_le_bytes();
        let b2 = self.a[2].to_signed_le_bytes();
        let b3 = self.a[3].to_signed_le_bytes();
        out.extend_from_slice(&(self.k as i32).to_le_bytes());
        out.extend_from_slice(&(b0.len() as u32).to_le_bytes());
        out.extend_from_slice(&(b1.len() as u32).to_le_bytes());
        out.extend_from_slice(&(b2.len() as u32).to_le_bytes());
        out.extend_from_slice(&(b3.len() as u32).to_le_bytes());
        out.extend_from_slice(&b0);
        out.extend_from_slice(&b1);
        out.extend_from_slice(&b2);
        out.extend_from_slice(&b3);
    }
}

// ============================================================================
// 3. Monomorphized Bit-Packed CH-Form Stabilizer State `CHState<const W>`
//    (W in {1, 2, 3, 4, 8} covers 1..=512 qubits with register-level speed)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct CHRow<const W: usize> {
    f: [u64; W],
    g: [u64; W],
    m: [u64; W],
    gamma: u8, // mod 4
}

#[derive(Clone, Debug)]
pub struct CHState<const W: usize> {
    n: usize,
    rows: Vec<CHRow<W>>,
    v: [u64; W],
    s: [u64; W],
    valid_mask: [u64; W],
    omega_phase: u8, // mod 8
}

#[inline]
fn all_zero_const<const W: usize>(a: &[u64; W]) -> bool {
    let mut acc = 0u64;
    for &x in a {
        acc |= x;
    }
    acc == 0
}

#[inline]
fn first_set_bit_const<const W: usize>(a: &[u64; W]) -> usize {
    for (w, &x) in a.iter().enumerate() {
        if x != 0 {
            return (w << 6) + (x.trailing_zeros() as usize);
        }
    }
    unreachable!("first_set_bit_const called on zero mask")
}

#[inline]
fn popcount_and_const<const W: usize>(a: &[u64; W], b: &[u64; W]) -> u32 {
    let mut c = 0u32;
    for w in 0..W {
        c += (a[w] & b[w]).count_ones();
    }
    c
}

#[inline]
fn popcount_const<const W: usize>(a: &[u64; W]) -> u32 {
    let mut c = 0u32;
    for &x in a {
        c += x.count_ones();
    }
    c
}

#[inline]
fn xor_assign_const<const W: usize>(dst: &mut [u64; W], src: &[u64; W]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= s;
    }
}

#[inline]
fn xor_assign_slice(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= s;
    }
}

#[derive(Clone, Copy)]
struct QueryContext<'a> {
    x_masks: &'a [u64],
    x_words: usize,
    n_queries: usize,
    bin_offset: i32,
}

impl<const W: usize> CHState<W> {
    pub fn new(n_qubits: usize) -> Self {
        debug_assert!(n_qubits >= 1 && n_qubits <= 64 * W);
        let mut rows = Vec::with_capacity(n_qubits);
        let mut valid_mask = [0u64; W];
        for i in 0..n_qubits {
            let mut unit = [0u64; W];
            unit[i >> 6] = 1u64 << (i & 63);
            valid_mask[i >> 6] |= 1u64 << (i & 63);
            rows.push(CHRow {
                f: unit,
                g: unit,
                m: [0u64; W],
                gamma: 0,
            });
        }
        Self {
            n: n_qubits,
            rows,
            v: [0u64; W],
            s: [0u64; W],
            valid_mask,
            omega_phase: 0,
        }
    }

    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        debug_assert_eq!(self.n, src.n);
        self.rows.copy_from_slice(&src.rows);
        self.v = src.v;
        self.s = src.s;
        self.valid_mask = src.valid_mask;
        self.omega_phase = src.omega_phase;
    }

    #[inline]
    pub fn apply_s(&mut self, q: usize) {
        let row = &mut self.rows[q];
        for w in 0..W {
            row.m[w] ^= row.g[w];
        }
        row.gamma = (row.gamma + 3) & 3;
    }

    #[inline]
    pub fn apply_sdg(&mut self, q: usize) {
        let row = &mut self.rows[q];
        for w in 0..W {
            row.m[w] ^= row.g[w];
        }
        row.gamma = (row.gamma + 1) & 3;
    }

    #[inline]
    pub fn apply_z(&mut self, q: usize) {
        self.rows[q].gamma ^= 2;
    }

    #[inline]
    pub fn apply_cz(&mut self, q: usize, r: usize) {
        debug_assert_ne!(q, r);
        let gq = self.rows[q].g;
        let gr = self.rows[r].g;
        for w in 0..W {
            self.rows[q].m[w] ^= gr[w];
            self.rows[r].m[w] ^= gq[w];
        }
    }

    #[inline]
    pub fn apply_cx(&mut self, c: usize, t: usize) {
        debug_assert_ne!(c, t);
        let ft = self.rows[t].f;
        let mt = self.rows[t].m;
        let gt_gamma = self.rows[t].gamma;
        let gc = self.rows[c].g;
        let overlap = (popcount_and_const(&self.rows[c].m, &ft) & 1) as u8;
        let rc = &mut self.rows[c];
        rc.gamma = (rc.gamma + gt_gamma + (overlap << 1)) & 3;
        for w in 0..W {
            rc.f[w] ^= ft[w];
            rc.m[w] ^= mt[w];
        }
        let rt = &mut self.rows[t];
        xor_assign_const(&mut rt.g, &gc);
    }

    #[inline]
    pub fn apply_swap(&mut self, a: usize, b: usize) {
        if a != b {
            self.rows.swap(a, b);
        }
    }

    /// Direct O(W) Pauli X left-multiplication:
    /// `X_q (omega^p U_C U_H |s>) = omega^p U_C U_H (U_H^dg (i^{gamma_q} X(F_q) Z(M_q)) U_H |s>)`.
    #[inline]
    pub fn apply_x(&mut self, q: usize) {
        let row = self.rows[q];
        let mut u = [0u64; W];
        let mut sign1 = 0u32;
        for (w, uw) in u.iter_mut().enumerate() {
            let vw = self.v[w];
            let nvw = self.valid_mask[w] ^ vw;
            let sw = self.s[w];
            *uw = sw ^ (row.f[w] & nvw) ^ (row.m[w] & vw);
            sign1 += (row.m[w] & nvw & sw).count_ones()
                + (row.f[w] & vw & sw).count_ones()
                + (row.f[w] & row.m[w] & vw).count_ones();
        }
        let alpha1 = (row.gamma + (((sign1 & 1) as u8) << 1)) & 3;
        self.s = u;
        self.omega_phase = (self.omega_phase + (alpha1 << 1)) & 7;
    }

    #[inline]
    pub fn apply_y(&mut self, q: usize) {
        self.apply_z(q);
        self.apply_x(q);
        self.omega_phase = (self.omega_phase + 2) & 7;
    }

    /// Single-pass O(n * W) Bravyi–Gosset Proposition 4 Hadamard update.
    pub fn apply_h(&mut self, q: usize) {
        let row_q = self.rows[q];
        let mut not_v = [0u64; W];
        let mut t = [0u64; W];
        let mut u = [0u64; W];
        let mut beta0 = 0u32;
        let mut sign1 = 0u32;

        for w in 0..W {
            let vw = self.v[w];
            let nvw = self.valid_mask[w] ^ vw;
            not_v[w] = nvw;
            let sw = self.s[w];
            t[w] = sw ^ (row_q.g[w] & vw);
            beta0 += (row_q.g[w] & nvw & sw).count_ones();
            u[w] = sw ^ (row_q.f[w] & nvw) ^ (row_q.m[w] & vw);
            sign1 += (row_q.m[w] & nvw & sw).count_ones()
                + (row_q.f[w] & vw & sw).count_ones()
                + (row_q.f[w] & row_q.m[w] & vw).count_ones();
        }
        let alpha1 = (row_q.gamma + (((sign1 & 1) as u8) << 1)) & 3;
        let mut delta = if (beta0 & 1) != 0 {
            self.omega_phase = (self.omega_phase + 4) & 7;
            (alpha1 + 2) & 3
        } else {
            alpha1
        };

        let mut diff = [0u64; W];
        for w in 0..W {
            diff[w] = t[w] ^ u[w];
        }

        if all_zero_const(&diff) {
            self.s = t;
            if delta == 1 {
                self.omega_phase = (self.omega_phase + 1) & 7;
            } else if delta == 3 {
                self.omega_phase = (self.omega_phase + 7) & 7;
            } else {
                unreachable!("non-unitary CH-form sum collapse: t == u with even delta");
            }
            return;
        }

        let mut set0 = [0u64; W];
        let mut set1 = [0u64; W];
        for w in 0..W {
            set0[w] = diff[w] & not_v[w];
            set1[w] = diff[w] & self.v[w];
        }

        if !all_zero_const(&set0) {
            let piv = first_set_bit_const(&set0);
            let pw = piv >> 6;
            let pmask = 1u64 << (piv & 63);
            if (t[pw] & pmask) != 0 {
                core::mem::swap(&mut t, &mut u);
                self.omega_phase = (self.omega_phase + (delta << 1)) & 7;
                delta = (4 - delta) & 3;
            }
            let mut rem0 = set0;
            rem0[pw] ^= pmask;
            let rem1 = set1;
            let has_rem0 = !all_zero_const(&rem0);
            let has_rem1 = !all_zero_const(&rem1);
            let do_s = (delta & 1) != 0;

            if has_rem0 || has_rem1 || do_s {
                for row in &mut self.rows {
                    let fp_piv = (row.f[pw] & pmask) != 0;
                    if has_rem0 {
                        let g_par = (popcount_and_const(&row.g, &rem0) & 1) != 0;
                        let m_par = (popcount_and_const(&row.m, &rem0) & 1) != 0;
                        if g_par {
                            row.g[pw] ^= pmask;
                        }
                        if m_par {
                            row.m[pw] ^= pmask;
                        }
                        if fp_piv {
                            xor_assign_const(&mut row.f, &rem0);
                        }
                    }
                    if has_rem1 {
                        let f_par = (popcount_and_const(&row.f, &rem1) & 1) != 0;
                        if fp_piv {
                            xor_assign_const(&mut row.m, &rem1);
                            if f_par {
                                row.gamma ^= 2;
                            }
                        }
                        if f_par {
                            row.m[pw] ^= pmask;
                        }
                    }
                    if do_s && fp_piv {
                        row.m[pw] ^= pmask;
                        row.gamma = (row.gamma + 3) & 3;
                    }
                }
            }

            self.v[pw] |= pmask;
            self.s = t;
            if (delta & 2) != 0 {
                self.s[pw] |= pmask;
            }
        } else {
            let piv = first_set_bit_const(&set1);
            let pw = piv >> 6;
            let pmask = 1u64 << (piv & 63);
            if (t[pw] & pmask) != 0 {
                core::mem::swap(&mut t, &mut u);
                self.omega_phase = (self.omega_phase + (delta << 1)) & 7;
                delta = (4 - delta) & 3;
            }
            let mut rem1 = set1;
            rem1[pw] ^= pmask;
            let has_rem1 = !all_zero_const(&rem1);
            let do_s = (delta & 1) != 0;

            if has_rem1 || do_s {
                for row in &mut self.rows {
                    if has_rem1 {
                        if (row.g[pw] & pmask) != 0 {
                            xor_assign_const(&mut row.g, &rem1);
                        }
                        if (popcount_and_const(&row.f, &rem1) & 1) != 0 {
                            row.f[pw] ^= pmask;
                        }
                        if (row.m[pw] & pmask) != 0 {
                            xor_assign_const(&mut row.m, &rem1);
                        }
                    }
                    if do_s && (row.f[pw] & pmask) != 0 {
                        row.m[pw] ^= pmask;
                        row.gamma = (row.gamma + 3) & 3;
                    }
                }
            }

            match delta {
                0 => {
                    self.v[pw] ^= pmask;
                    self.s = t;
                }
                2 => {
                    self.v[pw] ^= pmask;
                    self.s = t;
                    self.s[pw] |= pmask;
                }
                1 => {
                    self.omega_phase = (self.omega_phase + 1) & 7;
                    self.s = t;
                    self.s[pw] |= pmask;
                }
                _ => {
                    self.omega_phase = (self.omega_phase + 7) & 7;
                    self.s = t;
                }
            }
        }
    }

    #[inline]
    pub fn apply_clifford(&mut self, gate: GateOp) {
        match gate.op {
            OP_I => {}
            OP_H => self.apply_h(gate.q0),
            OP_S => self.apply_s(gate.q0),
            OP_SDG => self.apply_sdg(gate.q0),
            OP_Z => self.apply_z(gate.q0),
            OP_X => self.apply_x(gate.q0),
            OP_Y => self.apply_y(gate.q0),
            OP_CX => self.apply_cx(gate.q0, gate.q1),
            OP_CZ => self.apply_cz(gate.q0, gate.q1),
            OP_SWAP => self.apply_swap(gate.q0, gate.q1),
            _ => unreachable!("non-Clifford op passed to CHState::apply_clifford"),
        }
    }

    /// Evaluate exact monomial `<x | phi> = omega^p / (sqrt(2))^h` (or `None` if zero)
    /// for a batch of query bitstrings, reusing precomputed `(not_v, s_not_v, s_v, h_count)`.
    fn accumulate_queries(
        &self,
        coeff_omega: u8,
        coeff_kappa: i32,
        ctx: QueryContext<'_>,
        bins_per_query: &mut [Vec<[i64; 4]>],
    ) {
        let mut not_v = [0u64; W];
        let mut s_not_v = [0u64; W];
        let mut s_v = [0u64; W];
        for w in 0..W {
            let vw = self.v[w];
            let nvw = self.valid_mask[w] ^ vw;
            not_v[w] = nvw;
            s_not_v[w] = self.s[w] & nvw;
            s_v[w] = self.s[w] & vw;
        }
        let h_count = popcount_const(&self.v) as i32;
        let bin_idx = (coeff_kappa + h_count + ctx.bin_offset) as usize;

        for (q_idx, q_bins) in bins_per_query.iter_mut().enumerate().take(ctx.n_queries) {
            let x_slice = &ctx.x_masks[q_idx * ctx.x_words..(q_idx + 1) * ctx.x_words];
            let mut u_x = [0u64; W];
            let mut w_z = [0u64; W];
            let mut phase_i = 0u8;

            for (word_idx, &word_val) in x_slice.iter().enumerate() {
                let mut bits = word_val;
                let base_p = word_idx << 6;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let p = base_p + tz;
                    let row = &self.rows[p];
                    let comm = (popcount_and_const(&w_z, &row.f) & 1) as u8;
                    phase_i = (phase_i + row.gamma + (comm << 1)) & 3;
                    xor_assign_const(&mut u_x, &row.f);
                    xor_assign_const(&mut w_z, &row.m);
                    bits &= bits - 1;
                }
            }

            let mut matched = true;
            for w in 0..W {
                if (u_x[w] & not_v[w]) != s_not_v[w] {
                    matched = false;
                    break;
                }
            }
            if !matched {
                continue;
            }

            let mut sign_cnt = 0u32;
            for w in 0..W {
                sign_cnt += (u_x[w] & w_z[w]).count_ones() + (u_x[w] & s_v[w]).count_ones();
            }
            let total_omega =
                (coeff_omega + self.omega_phase + (phase_i << 1) + (((sign_cnt & 1) as u8) << 2))
                    & 7;
            let lane = (total_omega & 3) as usize;
            let sign = if total_omega < 4 { 1i64 } else { -1i64 };
            q_bins[bin_idx][lane] += sign;
        }
    }
}

// ============================================================================
// 4. Arbitrary-Width Dynamic CH-Form (`CHStateDyn`, supports > 512 qubits)
// ============================================================================

#[derive(Clone, Debug)]
pub struct CHStateDyn {
    n: usize,
    w: usize,
    f: Vec<u64>,
    g: Vec<u64>,
    m: Vec<u64>,
    gamma: Vec<u8>,
    v: Vec<u64>,
    s: Vec<u64>,
    valid_mask: Vec<u64>,
    omega_phase: u8,
}

impl CHStateDyn {
    pub fn new(n_qubits: usize) -> Self {
        debug_assert!(n_qubits >= 1);
        let w = n_qubits.div_ceil(64);
        let mut f = vec![0u64; n_qubits * w];
        let mut g = vec![0u64; n_qubits * w];
        let m = vec![0u64; n_qubits * w];
        let gamma = vec![0u8; n_qubits];
        let mut valid_mask = vec![0u64; w];
        for i in 0..n_qubits {
            let bit = 1u64 << (i & 63);
            let wi = i >> 6;
            f[i * w + wi] = bit;
            g[i * w + wi] = bit;
            valid_mask[wi] |= bit;
        }
        Self {
            n: n_qubits,
            w,
            f,
            g,
            m,
            gamma,
            v: vec![0u64; w],
            s: vec![0u64; w],
            valid_mask,
            omega_phase: 0,
        }
    }

    pub fn copy_from(&mut self, src: &Self) {
        debug_assert_eq!(self.n, src.n);
        self.f.copy_from_slice(&src.f);
        self.g.copy_from_slice(&src.g);
        self.m.copy_from_slice(&src.m);
        self.gamma.copy_from_slice(&src.gamma);
        self.v.copy_from_slice(&src.v);
        self.s.copy_from_slice(&src.s);
        self.valid_mask.copy_from_slice(&src.valid_mask);
        self.omega_phase = src.omega_phase;
    }

    #[inline]
    fn popcount_and(a: &[u64], b: &[u64]) -> u32 {
        let mut c = 0u32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            c += (x & y).count_ones();
        }
        c
    }

    #[inline]
    fn all_zero(a: &[u64]) -> bool {
        a.iter().all(|&x| x == 0)
    }

    #[inline]
    fn first_set_bit(a: &[u64]) -> usize {
        for (wi, &x) in a.iter().enumerate() {
            if x != 0 {
                return (wi << 6) + (x.trailing_zeros() as usize);
            }
        }
        unreachable!("first_set_bit called on zero mask")
    }

    pub fn apply_s(&mut self, q: usize) {
        let off = q * self.w;
        for k in 0..self.w {
            self.m[off + k] ^= self.g[off + k];
        }
        self.gamma[q] = (self.gamma[q] + 3) & 3;
    }

    pub fn apply_sdg(&mut self, q: usize) {
        let off = q * self.w;
        for k in 0..self.w {
            self.m[off + k] ^= self.g[off + k];
        }
        self.gamma[q] = (self.gamma[q] + 1) & 3;
    }

    pub fn apply_z(&mut self, q: usize) {
        self.gamma[q] ^= 2;
    }

    pub fn apply_cz(&mut self, q: usize, r: usize) {
        let oq = q * self.w;
        let or = r * self.w;
        for k in 0..self.w {
            let gq = self.g[oq + k];
            let gr = self.g[or + k];
            self.m[oq + k] ^= gr;
            self.m[or + k] ^= gq;
        }
    }

    pub fn apply_cx(&mut self, c: usize, t: usize) {
        let oc = c * self.w;
        let ot = t * self.w;
        let overlap = (Self::popcount_and(&self.m[oc..oc + self.w], &self.f[ot..ot + self.w]) & 1)
            as u8;
        self.gamma[c] = (self.gamma[c] + self.gamma[t] + (overlap << 1)) & 3;
        for k in 0..self.w {
            let ft = self.f[ot + k];
            let mt = self.m[ot + k];
            let gc = self.g[oc + k];
            self.f[oc + k] ^= ft;
            self.m[oc + k] ^= mt;
            self.g[ot + k] ^= gc;
        }
    }

    pub fn apply_swap(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let oa = a * self.w;
        let ob = b * self.w;
        for k in 0..self.w {
            self.f.swap(oa + k, ob + k);
            self.g.swap(oa + k, ob + k);
            self.m.swap(oa + k, ob + k);
        }
        self.gamma.swap(a, b);
    }

    pub fn apply_x(&mut self, q: usize) {
        let oq = q * self.w;
        let mut sign1 = 0u32;
        for k in 0..self.w {
            let vw = self.v[k];
            let nvw = self.valid_mask[k] ^ vw;
            let sw = self.s[k];
            let fk = self.f[oq + k];
            let mk = self.m[oq + k];
            sign1 += (mk & nvw & sw).count_ones()
                + (fk & vw & sw).count_ones()
                + (fk & mk & vw).count_ones();
            self.s[k] = sw ^ (fk & nvw) ^ (mk & vw);
        }
        let alpha1 = (self.gamma[q] + (((sign1 & 1) as u8) << 1)) & 3;
        self.omega_phase = (self.omega_phase + (alpha1 << 1)) & 7;
    }

    pub fn apply_y(&mut self, q: usize) {
        self.apply_z(q);
        self.apply_x(q);
        self.omega_phase = (self.omega_phase + 2) & 7;
    }

    pub fn apply_h(&mut self, q: usize) {
        let w = self.w;
        let oq = q * w;
        let mut not_v = vec![0u64; w];
        let mut t = vec![0u64; w];
        let mut u = vec![0u64; w];
        let mut beta0 = 0u32;
        let mut sign1 = 0u32;

        for k in 0..w {
            let vw = self.v[k];
            let nvw = self.valid_mask[k] ^ vw;
            not_v[k] = nvw;
            let sw = self.s[k];
            let fk = self.f[oq + k];
            let gk = self.g[oq + k];
            let mk = self.m[oq + k];
            t[k] = sw ^ (gk & vw);
            beta0 += (gk & nvw & sw).count_ones();
            u[k] = sw ^ (fk & nvw) ^ (mk & vw);
            sign1 += (mk & nvw & sw).count_ones()
                + (fk & vw & sw).count_ones()
                + (fk & mk & vw).count_ones();
        }
        let alpha1 = (self.gamma[q] + (((sign1 & 1) as u8) << 1)) & 3;
        let mut delta = if (beta0 & 1) != 0 {
            self.omega_phase = (self.omega_phase + 4) & 7;
            (alpha1 + 2) & 3
        } else {
            alpha1
        };

        let mut diff = vec![0u64; w];
        for k in 0..w {
            diff[k] = t[k] ^ u[k];
        }

        if Self::all_zero(&diff) {
            self.s.copy_from_slice(&t);
            if delta == 1 {
                self.omega_phase = (self.omega_phase + 1) & 7;
            } else if delta == 3 {
                self.omega_phase = (self.omega_phase + 7) & 7;
            } else {
                unreachable!("non-unitary CH-form sum collapse: t == u with even delta");
            }
            return;
        }

        let mut set0 = vec![0u64; w];
        let mut set1 = vec![0u64; w];
        for k in 0..w {
            set0[k] = diff[k] & not_v[k];
            set1[k] = diff[k] & self.v[k];
        }

        if !Self::all_zero(&set0) {
            let piv = Self::first_set_bit(&set0);
            let pw = piv >> 6;
            let pmask = 1u64 << (piv & 63);
            if (t[pw] & pmask) != 0 {
                core::mem::swap(&mut t, &mut u);
                self.omega_phase = (self.omega_phase + (delta << 1)) & 7;
                delta = (4 - delta) & 3;
            }
            set0[pw] ^= pmask;
            let has_rem0 = !Self::all_zero(&set0);
            let has_rem1 = !Self::all_zero(&set1);
            let do_s = (delta & 1) != 0;

            if has_rem0 || has_rem1 || do_s {
                for p in 0..self.n {
                    let op = p * w;
                    let fp_piv = (self.f[op + pw] & pmask) != 0;
                    if has_rem0 {
                        let g_par =
                            (Self::popcount_and(&self.g[op..op + w], &set0) & 1) != 0;
                        let m_par =
                            (Self::popcount_and(&self.m[op..op + w], &set0) & 1) != 0;
                        if g_par {
                            self.g[op + pw] ^= pmask;
                        }
                        if m_par {
                            self.m[op + pw] ^= pmask;
                        }
                        if fp_piv {
                            xor_assign_slice(&mut self.f[op..op + w], &set0);
                        }
                    }
                    if has_rem1 {
                        let f_par =
                            (Self::popcount_and(&self.f[op..op + w], &set1) & 1) != 0;
                        if fp_piv {
                            xor_assign_slice(&mut self.m[op..op + w], &set1);
                            if f_par {
                                self.gamma[p] ^= 2;
                            }
                        }
                        if f_par {
                            self.m[op + pw] ^= pmask;
                        }
                    }
                    if do_s && fp_piv {
                        self.m[op + pw] ^= pmask;
                        self.gamma[p] = (self.gamma[p] + 3) & 3;
                    }
                }
            }

            self.v[pw] |= pmask;
            self.s.copy_from_slice(&t);
            if (delta & 2) != 0 {
                self.s[pw] |= pmask;
            }
        } else {
            let piv = Self::first_set_bit(&set1);
            let pw = piv >> 6;
            let pmask = 1u64 << (piv & 63);
            if (t[pw] & pmask) != 0 {
                core::mem::swap(&mut t, &mut u);
                self.omega_phase = (self.omega_phase + (delta << 1)) & 7;
                delta = (4 - delta) & 3;
            }
            set1[pw] ^= pmask;
            let has_rem1 = !Self::all_zero(&set1);
            let do_s = (delta & 1) != 0;

            if has_rem1 || do_s {
                for p in 0..self.n {
                    let op = p * w;
                    if has_rem1 {
                        if (self.g[op + pw] & pmask) != 0 {
                            xor_assign_slice(&mut self.g[op..op + w], &set1);
                        }
                        if (Self::popcount_and(&self.f[op..op + w], &set1) & 1) != 0 {
                            self.f[op + pw] ^= pmask;
                        }
                        if (self.m[op + pw] & pmask) != 0 {
                            xor_assign_slice(&mut self.m[op..op + w], &set1);
                        }
                    }
                    if do_s && (self.f[op + pw] & pmask) != 0 {
                        self.m[op + pw] ^= pmask;
                        self.gamma[p] = (self.gamma[p] + 3) & 3;
                    }
                }
            }

            match delta {
                0 => {
                    self.v[pw] ^= pmask;
                    self.s.copy_from_slice(&t);
                }
                2 => {
                    self.v[pw] ^= pmask;
                    self.s.copy_from_slice(&t);
                    self.s[pw] |= pmask;
                }
                1 => {
                    self.omega_phase = (self.omega_phase + 1) & 7;
                    self.s.copy_from_slice(&t);
                    self.s[pw] |= pmask;
                }
                _ => {
                    self.omega_phase = (self.omega_phase + 7) & 7;
                    self.s.copy_from_slice(&t);
                }
            }
        }
    }

    #[inline]
    pub fn apply_clifford(&mut self, gate: GateOp) {
        match gate.op {
            OP_I => {}
            OP_H => self.apply_h(gate.q0),
            OP_S => self.apply_s(gate.q0),
            OP_SDG => self.apply_sdg(gate.q0),
            OP_Z => self.apply_z(gate.q0),
            OP_X => self.apply_x(gate.q0),
            OP_Y => self.apply_y(gate.q0),
            OP_CX => self.apply_cx(gate.q0, gate.q1),
            OP_CZ => self.apply_cz(gate.q0, gate.q1),
            OP_SWAP => self.apply_swap(gate.q0, gate.q1),
            _ => unreachable!("non-Clifford op passed to CHStateDyn::apply_clifford"),
        }
    }

    fn accumulate_queries(
        &self,
        coeff_omega: u8,
        coeff_kappa: i32,
        ctx: QueryContext<'_>,
        bins_per_query: &mut [Vec<[i64; 4]>],
    ) {
        let w = self.w;
        let mut not_v = vec![0u64; w];
        let mut s_not_v = vec![0u64; w];
        let mut s_v = vec![0u64; w];
        let mut h_count = 0i32;
        for k in 0..w {
            let vw = self.v[k];
            let nvw = self.valid_mask[k] ^ vw;
            not_v[k] = nvw;
            s_not_v[k] = self.s[k] & nvw;
            s_v[k] = self.s[k] & vw;
            h_count += vw.count_ones() as i32;
        }
        let bin_idx = (coeff_kappa + h_count + ctx.bin_offset) as usize;
        let mut u_x = vec![0u64; w];
        let mut w_z = vec![0u64; w];

        for (q_idx, q_bins) in bins_per_query.iter_mut().enumerate().take(ctx.n_queries) {
            u_x.fill(0);
            w_z.fill(0);
            let x_slice = &ctx.x_masks[q_idx * ctx.x_words..(q_idx + 1) * ctx.x_words];
            let mut phase_i = 0u8;

            for (word_idx, &word_val) in x_slice.iter().enumerate() {
                let mut bits = word_val;
                let base_p = word_idx << 6;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let p = base_p + tz;
                    let op = p * w;
                    let comm = (Self::popcount_and(&w_z, &self.f[op..op + w]) & 1) as u8;
                    phase_i = (phase_i + self.gamma[p] + (comm << 1)) & 3;
                    xor_assign_slice(&mut u_x, &self.f[op..op + w]);
                    xor_assign_slice(&mut w_z, &self.m[op..op + w]);
                    bits &= bits - 1;
                }
            }

            let mut matched = true;
            for k in 0..w {
                if (u_x[k] & not_v[k]) != s_not_v[k] {
                    matched = false;
                    break;
                }
            }
            if !matched {
                continue;
            }

            let mut sign_cnt = 0u32;
            for k in 0..w {
                sign_cnt += (u_x[k] & w_z[k]).count_ones() + (u_x[k] & s_v[k]).count_ones();
            }
            let total_omega =
                (coeff_omega + self.omega_phase + (phase_i << 1) + (((sign_cnt & 1) as u8) << 2))
                    & 7;
            let lane = (total_omega & 3) as usize;
            let sign = if total_omega < 4 { 1i64 } else { -1i64 };
            q_bins[bin_idx][lane] += sign;
        }
    }
}

// ============================================================================
// 5. Generic CH-State Trait for Clean Zero-Duplication Segment-Tree Traversal
// ============================================================================

trait CHBackend: Clone + Send + Sync {
    fn new_zero(n_qubits: usize) -> Self;
    fn copy_state_from(&mut self, src: &Self);
    fn apply_gate(&mut self, gate: GateOp);
    fn accum_queries(
        &self,
        coeff_omega: u8,
        coeff_kappa: i32,
        ctx: QueryContext<'_>,
        bins_per_query: &mut [Vec<[i64; 4]>],
    );
}

impl<const W: usize> CHBackend for CHState<W> {
    #[inline]
    fn new_zero(n_qubits: usize) -> Self {
        CHState::<W>::new(n_qubits)
    }

    #[inline]
    fn copy_state_from(&mut self, src: &Self) {
        self.copy_from(src);
    }

    #[inline]
    fn apply_gate(&mut self, gate: GateOp) {
        self.apply_clifford(gate);
    }

    #[inline]
    fn accum_queries(
        &self,
        coeff_omega: u8,
        coeff_kappa: i32,
        ctx: QueryContext<'_>,
        bins_per_query: &mut [Vec<[i64; 4]>],
    ) {
        self.accumulate_queries(coeff_omega, coeff_kappa, ctx, bins_per_query);
    }
}

impl CHBackend for CHStateDyn {
    fn new_zero(n_qubits: usize) -> Self {
        CHStateDyn::new(n_qubits)
    }

    fn copy_state_from(&mut self, src: &Self) {
        self.copy_from(src);
    }

    fn apply_gate(&mut self, gate: GateOp) {
        self.apply_clifford(gate);
    }

    fn accum_queries(
        &self,
        coeff_omega: u8,
        coeff_kappa: i32,
        ctx: QueryContext<'_>,
        bins_per_query: &mut [Vec<[i64; 4]>],
    ) {
        self.accumulate_queries(coeff_omega, coeff_kappa, ctx, bins_per_query);
    }
}

// ============================================================================
// 6. QPG-6 / Pair-2 / Single-1 Magic-State Blocks & Commuting Segment Plan
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum BlockKind {
    Qpg6,
    Pair2,
    Single1,
}

#[derive(Clone, Copy, Debug)]
struct MagicBlock {
    kind: BlockKind,
    start_anc: usize,
}

impl MagicBlock {
    fn n_terms(self) -> usize {
        match self.kind {
            BlockKind::Qpg6 => 6,
            BlockKind::Pair2 | BlockKind::Single1 => 2,
        }
    }

    /// Monomial coefficient `(omega_pow mod 8, kappa)` representing `omega^p / (sqrt(2))^kappa`
    /// BEFORE multiplying by global injection factor `(sqrt(2))^t`.
    fn term_coeff(self, term_idx: usize) -> (u8, i32) {
        match self.kind {
            BlockKind::Qpg6 => match term_idx {
                0 => (0, 3), // 1 / (2*sqrt(2))
                1 => (3, 2), // (-1 + i) / (2*sqrt(2)) = omega^3 / 2
                2 => (5, 2), // (-1 - i) / (2*sqrt(2)) = omega^5 / 2
                3 => (7, 3), // omega^7 / (2*sqrt(2))
                4 => (2, 2), // i / 2
                5 => (4, 2), // -1 / 2
                _ => unreachable!(),
            },
            BlockKind::Pair2 | BlockKind::Single1 => match term_idx {
                0 => (0, 1), // 1 / sqrt(2)
                1 => (1, 1), // omega / sqrt(2)
                _ => unreachable!(),
            },
        }
    }

    fn apply_prep<B: CHBackend>(self, st: &mut B, term_idx: usize) {
        let q0 = self.start_anc;
        match self.kind {
            BlockKind::Qpg6 => {
                let apply_ghz_negi = |s: &mut B| {
                    s.apply_gate(GateOp { op: OP_H, q0, q1: 0 });
                    for i in 1..6 {
                        s.apply_gate(GateOp {
                            op: OP_CX,
                            q0,
                            q1: q0 + i,
                        });
                    }
                    s.apply_gate(GateOp {
                        op: OP_SDG,
                        q0,
                        q1: 0,
                    });
                };
                let apply_e6 = |s: &mut B| {
                    s.apply_gate(GateOp { op: OP_H, q0, q1: 0 });
                    for i in 1..6 {
                        s.apply_gate(GateOp {
                            op: OP_CX,
                            q0,
                            q1: q0 + i,
                        });
                    }
                    for i in 0..6 {
                        s.apply_gate(GateOp {
                            op: OP_H,
                            q0: q0 + i,
                            q1: 0,
                        });
                    }
                };
                let apply_s6_e6 = |s: &mut B| {
                    apply_e6(s);
                    for i in 0..6 {
                        s.apply_gate(GateOp {
                            op: OP_S,
                            q0: q0 + i,
                            q1: 0,
                        });
                    }
                };
                let apply_sx0 = |s: &mut B| {
                    s.apply_gate(GateOp { op: OP_X, q0, q1: 0 });
                    s.apply_gate(GateOp { op: OP_S, q0, q1: 0 });
                };
                match term_idx {
                    0 => apply_ghz_negi(st),
                    1 => apply_e6(st),
                    2 => apply_s6_e6(st),
                    3 => {
                        apply_ghz_negi(st);
                        apply_sx0(st);
                    }
                    4 => {
                        apply_e6(st);
                        apply_sx0(st);
                    }
                    5 => {
                        apply_s6_e6(st);
                        apply_sx0(st);
                    }
                    _ => unreachable!(),
                }
            }
            BlockKind::Pair2 => {
                st.apply_gate(GateOp { op: OP_H, q0, q1: 0 });
                st.apply_gate(GateOp {
                    op: OP_CX,
                    q0,
                    q1: q0 + 1,
                });
                if term_idx == 0 {
                    st.apply_gate(GateOp { op: OP_S, q0, q1: 0 });
                } else {
                    st.apply_gate(GateOp {
                        op: OP_X,
                        q0: q0 + 1,
                        q1: 0,
                    });
                }
            }
            BlockKind::Single1 => {
                if term_idx == 1 {
                    st.apply_gate(GateOp { op: OP_X, q0, q1: 0 });
                }
            }
        }
    }
}

struct CircuitPlan {
    n_qubits: usize,
    t_count: usize,
    total_qubits: usize,
    n_branches: u64,
    blocks: Vec<MagicBlock>,
    /// `segments.len() == blocks.len() + 1`:
    /// `segments[0]` runs before `blocks[0]`; `segments[k + 1]` runs after `blocks[k]` and before `blocks[k + 1]`.
    segments: Vec<Vec<GateOp>>,
}

const MAX_TOTAL_QUBITS: usize = 65_536;

fn build_circuit_plan(
    n_qubits: usize,
    raw_gates: &[u32],
    max_branches: u64,
) -> Result<CircuitPlan, i32> {
    if n_qubits == 0 || n_qubits > MAX_TOTAL_QUBITS || !raw_gates.len().is_multiple_of(3) {
        return Err(-2);
    }
    let n_gates = raw_gates.len() / 3;
    let mut parsed: Vec<GateOp> = Vec::with_capacity(n_gates);
    let mut t_count = 0usize;

    for g in 0..n_gates {
        let op = raw_gates[3 * g];
        let q0 = raw_gates[3 * g + 1] as usize;
        let q1 = raw_gates[3 * g + 2] as usize;
        match op {
            OP_I => {
                if q0 >= n_qubits {
                    return Err(-2);
                }
            }
            OP_H | OP_S | OP_SDG | OP_Z | OP_X | OP_Y => {
                if q0 >= n_qubits {
                    return Err(-2);
                }
                parsed.push(GateOp { op, q0, q1: 0 });
            }
            OP_T | OP_TDG => {
                if q0 >= n_qubits {
                    return Err(-2);
                }
                t_count += 1;
                parsed.push(GateOp { op, q0, q1: 0 });
            }
            OP_CX | OP_CZ => {
                if q0 >= n_qubits || q1 >= n_qubits || q0 == q1 {
                    return Err(-2);
                }
                parsed.push(GateOp { op, q0, q1 });
            }
            OP_SWAP => {
                if q0 >= n_qubits || q1 >= n_qubits {
                    return Err(-2);
                }
                if q0 != q1 {
                    parsed.push(GateOp { op, q0, q1 });
                }
            }
            _ => return Err(-2),
        }
    }

    let Some(total_qubits) = n_qubits.checked_add(t_count) else {
        return Err(-2);
    };
    if total_qubits > MAX_TOTAL_QUBITS {
        return Err(-2);
    }

    // Partition t_count ancillas into QPG-6, Pair-2, Single-1 blocks
    let mut blocks = Vec::new();
    let mut anc_to_block = Vec::with_capacity(t_count);
    let mut rem = t_count;
    let mut cursor = 0usize;
    while rem >= 6 {
        let b_idx = blocks.len();
        blocks.push(MagicBlock {
            kind: BlockKind::Qpg6,
            start_anc: n_qubits + cursor,
        });
        for _ in 0..6 {
            anc_to_block.push(b_idx);
        }
        cursor += 6;
        rem -= 6;
    }
    while rem >= 2 {
        let b_idx = blocks.len();
        blocks.push(MagicBlock {
            kind: BlockKind::Pair2,
            start_anc: n_qubits + cursor,
        });
        for _ in 0..2 {
            anc_to_block.push(b_idx);
        }
        cursor += 2;
        rem -= 2;
    }
    while rem >= 1 {
        let b_idx = blocks.len();
        blocks.push(MagicBlock {
            kind: BlockKind::Single1,
            start_anc: n_qubits + cursor,
        });
        anc_to_block.push(b_idx);
        cursor += 1;
        rem -= 1;
    }

    let mut n_branches = 1u64;
    for blk in &blocks {
        let Some(next) = n_branches.checked_mul(blk.n_terms() as u64) else {
            return Err(-3);
        };
        n_branches = next;
        if max_branches > 0 && n_branches > max_branches {
            return Err(-3);
        }
    }
    if max_branches > 0 && n_branches > max_branches {
        return Err(-3);
    }

    // Assign Clifford ops to commuting segments
    let mut segments: Vec<Vec<GateOp>> = (0..=blocks.len()).map(|_| Vec::new()).collect();
    let mut cur_seg = 0usize;
    let mut anc_cursor = 0usize;

    for g in parsed {
        match g.op {
            OP_T => {
                let owner_blk = anc_to_block[anc_cursor];
                cur_seg = cur_seg.max(owner_blk + 1);
                segments[cur_seg].push(GateOp {
                    op: OP_CX,
                    q0: g.q0,
                    q1: n_qubits + anc_cursor,
                });
                anc_cursor += 1;
            }
            OP_TDG => {
                let owner_blk = anc_to_block[anc_cursor];
                cur_seg = cur_seg.max(owner_blk + 1);
                segments[cur_seg].push(GateOp {
                    op: OP_CX,
                    q0: g.q0,
                    q1: n_qubits + anc_cursor,
                });
                segments[cur_seg].push(GateOp {
                    op: OP_SDG,
                    q0: g.q0,
                    q1: 0,
                });
                anc_cursor += 1;
            }
            _ => {
                segments[cur_seg].push(g);
            }
        }
    }

    Ok(CircuitPlan {
        n_qubits,
        t_count,
        total_qubits,
        n_branches,
        blocks,
        segments,
    })
}

fn validate_x_masks(n_qubits: usize, x_masks: &[u64], n_queries: usize, x_words: usize) -> i32 {
    let req_words = n_qubits.div_ceil(64);
    if x_words != req_words {
        return -2;
    }
    let Some(expected_len) = n_queries.checked_mul(x_words) else {
        return -2;
    };
    if x_masks.len() != expected_len {
        return -2;
    }
    let rem_bits = n_qubits & 63;
    if rem_bits != 0 {
        let forbidden_mask = !((1u64 << rem_bits) - 1);
        for q in 0..n_queries {
            if (x_masks[q * x_words + (x_words - 1)] & forbidden_mask) != 0 {
                return -2;
            }
        }
    }
    0
}

fn resolve_thread_count(requested: u32, n_tasks: usize) -> usize {
    if n_tasks <= 1 || requested == 1 {
        return 1;
    }
    let avail = if requested == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        (requested as usize).min(64)
    };
    avail.clamp(1, n_tasks)
}

fn choose_split_depth(plan: &CircuitPlan, req_threads: u32) -> usize {
    if req_threads == 1 || plan.blocks.is_empty() || plan.n_branches < 12 {
        return 0;
    }
    if req_threads == 0
        && plan.n_branches.saturating_mul(plan.total_qubits as u64) < 16_000
    {
        return 0;
    }
    let mut depth = 0usize;
    let mut tasks = 1usize;
    let target_tasks = 36usize;
    while depth < plan.blocks.len() && tasks < target_tasks {
        let next = tasks.saturating_mul(plan.blocks[depth].n_terms());
        if next > 216 && depth > 0 {
            break;
        }
        tasks = next;
        depth += 1;
    }
    depth
}

#[derive(Clone)]
struct PrefixTask<B: CHBackend> {
    state: B,
    omega: u8,
    kappa: i32,
}

fn expand_prefix_tasks<B: CHBackend>(
    plan: &CircuitPlan,
    split_depth: usize,
) -> Vec<PrefixTask<B>> {
    let mut root = B::new_zero(plan.total_qubits);
    for &g in &plan.segments[0] {
        root.apply_gate(g);
    }
    let init_kappa = -(plan.t_count as i32);
    let mut tasks = vec![PrefixTask {
        state: root,
        omega: 0,
        kappa: init_kappa,
    }];
    for depth in 0..split_depth {
        let blk = plan.blocks[depth];
        let seg = &plan.segments[depth + 1];
        let n_terms = blk.n_terms();
        let mut next_tasks = Vec::with_capacity(tasks.len() * n_terms);
        for parent in tasks {
            for t_idx in 0..n_terms {
                let (tw, tk) = blk.term_coeff(t_idx);
                let mut child = parent.state.clone();
                blk.apply_prep(&mut child, t_idx);
                for &g in seg {
                    child.apply_gate(g);
                }
                next_tasks.push(PrefixTask {
                    state: child,
                    omega: (parent.omega + tw) & 7,
                    kappa: parent.kappa + tk,
                });
            }
        }
        tasks = next_tasks;
    }
    tasks
}

fn dfs_eval_subtree<B: CHBackend>(
    plan: &CircuitPlan,
    depth: usize,
    omega: u8,
    kappa: i32,
    stack: &mut [B],
    ctx: QueryContext<'_>,
    bins_per_query: &mut [Vec<[i64; 4]>],
) {
    if depth == plan.blocks.len() {
        stack[depth].accum_queries(omega, kappa, ctx, bins_per_query);
        return;
    }
    let blk = plan.blocks[depth];
    let seg = &plan.segments[depth + 1];
    let n_terms = blk.n_terms();
    for t_idx in 0..n_terms {
        let (tw, tk) = blk.term_coeff(t_idx);
        let (left, right) = stack.split_at_mut(depth + 1);
        let parent = &left[depth];
        let child = &mut right[0];
        child.copy_state_from(parent);
        blk.apply_prep(child, t_idx);
        for &g in seg {
            child.apply_gate(g);
        }
        dfs_eval_subtree(
            plan,
            depth + 1,
            (omega + tw) & 7,
            kappa + tk,
            stack,
            ctx,
            bins_per_query,
        );
    }
}

fn eval_plan_with_backend<B: CHBackend>(
    plan: &CircuitPlan,
    x_masks: &[u64],
    x_words: usize,
    n_queries: usize,
    n_threads_req: u32,
) -> Vec<Cyclotomic8Big> {
    if n_queries == 0 {
        return Vec::new();
    }
    let bin_offset = plan.t_count as i32;
    let ctx = QueryContext {
        x_masks,
        x_words,
        n_queries,
        bin_offset,
    };
    let n_bins = plan.n_qubits + 2 * plan.t_count + 1;
    let split_depth = choose_split_depth(plan, n_threads_req);
    let prefix_tasks = expand_prefix_tasks::<B>(plan, split_depth);
    let n_threads = resolve_thread_count(n_threads_req, prefix_tasks.len());

    let mut total_bins: Vec<Vec<[i64; 4]>> =
        (0..n_queries).map(|_| vec![[0i64; 4]; n_bins]).collect();

    if n_threads <= 1 {
        let mut stack: Vec<B> = (0..=plan.blocks.len())
            .map(|_| B::new_zero(plan.total_qubits))
            .collect();
        for task in &prefix_tasks {
            stack[split_depth].copy_state_from(&task.state);
            dfs_eval_subtree(
                plan,
                split_depth,
                task.omega,
                task.kappa,
                &mut stack,
                ctx,
                &mut total_bins,
            );
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let tasks_ref = &prefix_tasks;
        let partial_results: Vec<Vec<Vec<[i64; 4]>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let next_ref = &next_idx;
                handles.push(scope.spawn(move || {
                    let mut local_bins: Vec<Vec<[i64; 4]>> =
                        (0..n_queries).map(|_| vec![[0i64; 4]; n_bins]).collect();
                    let mut stack: Vec<B> = (0..=plan.blocks.len())
                        .map(|_| B::new_zero(plan.total_qubits))
                        .collect();
                    loop {
                        let tid = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                        if tid >= tasks_ref.len() {
                            break;
                        }
                        let task = &tasks_ref[tid];
                        stack[split_depth].copy_state_from(&task.state);
                        dfs_eval_subtree(
                            plan,
                            split_depth,
                            task.omega,
                            task.kappa,
                            &mut stack,
                            ctx,
                            &mut local_bins,
                        );
                    }
                    local_bins
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("worker thread panicked"))
                .collect()
        });

        for local in partial_results {
            for (dst_q, src_q) in total_bins.iter_mut().zip(local.iter()) {
                for (dst_b, src_b) in dst_q.iter_mut().zip(src_q.iter()) {
                    for lane in 0..4 {
                        dst_b[lane] += src_b[lane];
                    }
                }
            }
        }
    }

    total_bins
        .iter()
        .map(|bins| Cyclotomic8Big::from_bins(bins, bin_offset))
        .collect()
}

// ============================================================================
// 7. Compiled Reusable Stabilizer-Rank Decomposition (Opaque Handle API)
// ============================================================================

struct CompiledBranch<B: CHBackend> {
    omega: u8,
    kappa: i32,
    state: B,
}

fn dfs_collect_subtree<B: CHBackend>(
    plan: &CircuitPlan,
    depth: usize,
    omega: u8,
    kappa: i32,
    stack: &mut [B],
    out: &mut Vec<CompiledBranch<B>>,
) {
    if depth == plan.blocks.len() {
        out.push(CompiledBranch {
            omega,
            kappa,
            state: stack[depth].clone(),
        });
        return;
    }
    let blk = plan.blocks[depth];
    let seg = &plan.segments[depth + 1];
    let n_terms = blk.n_terms();
    for t_idx in 0..n_terms {
        let (tw, tk) = blk.term_coeff(t_idx);
        let (left, right) = stack.split_at_mut(depth + 1);
        let parent = &left[depth];
        let child = &mut right[0];
        child.copy_state_from(parent);
        blk.apply_prep(child, t_idx);
        for &g in seg {
            child.apply_gate(g);
        }
        dfs_collect_subtree(plan, depth + 1, (omega + tw) & 7, kappa + tk, stack, out);
    }
}

fn compile_plan_with_backend<B: CHBackend>(
    plan: &CircuitPlan,
    n_threads_req: u32,
) -> Vec<CompiledBranch<B>> {
    let split_depth = choose_split_depth(plan, n_threads_req);
    let prefix_tasks = expand_prefix_tasks::<B>(plan, split_depth);
    let n_threads = resolve_thread_count(n_threads_req, prefix_tasks.len());

    if n_threads <= 1 {
        let mut out = Vec::with_capacity(plan.n_branches as usize);
        let mut stack: Vec<B> = (0..=plan.blocks.len())
            .map(|_| B::new_zero(plan.total_qubits))
            .collect();
        for task in &prefix_tasks {
            stack[split_depth].copy_state_from(&task.state);
            dfs_collect_subtree(
                plan,
                split_depth,
                task.omega,
                task.kappa,
                &mut stack,
                &mut out,
            );
        }
        return out;
    }

    let next_idx = AtomicUsize::new(0);
    let tasks_ref = &prefix_tasks;
    let chunks: Vec<Vec<CompiledBranch<B>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let next_ref = &next_idx;
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                let mut stack: Vec<B> = (0..=plan.blocks.len())
                    .map(|_| B::new_zero(plan.total_qubits))
                    .collect();
                loop {
                    let tid = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if tid >= tasks_ref.len() {
                        break;
                    }
                    let task = &tasks_ref[tid];
                    stack[split_depth].copy_state_from(&task.state);
                    dfs_collect_subtree(
                        plan,
                        split_depth,
                        task.omega,
                        task.kappa,
                        &mut stack,
                        &mut local,
                    );
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("worker thread panicked"))
            .collect()
    });

    let mut out = Vec::with_capacity(plan.n_branches as usize);
    for mut ch in chunks {
        out.append(&mut ch);
    }
    out
}

fn query_compiled_backend<B: CHBackend>(
    branches: &[CompiledBranch<B>],
    n_qubits: usize,
    t_count: usize,
    x_masks: &[u64],
    x_words: usize,
    n_queries: usize,
) -> Vec<Cyclotomic8Big> {
    if n_queries == 0 {
        return Vec::new();
    }
    let bin_offset = t_count as i32;
    let ctx = QueryContext {
        x_masks,
        x_words,
        n_queries,
        bin_offset,
    };
    let n_bins = n_qubits + 2 * t_count + 1;
    let mut total_bins: Vec<Vec<[i64; 4]>> =
        (0..n_queries).map(|_| vec![[0i64; 4]; n_bins]).collect();
    for br in branches {
        br.state
            .accum_queries(br.omega, br.kappa, ctx, &mut total_bins);
    }
    total_bins
        .iter()
        .map(|bins| Cyclotomic8Big::from_bins(bins, bin_offset))
        .collect()
}

enum CompiledBranches {
    W1(Vec<CompiledBranch<CHState<1>>>),
    W2(Vec<CompiledBranch<CHState<2>>>),
    W3(Vec<CompiledBranch<CHState<3>>>),
    W4(Vec<CompiledBranch<CHState<4>>>),
    W8(Vec<CompiledBranch<CHState<8>>>),
    Dyn(Vec<CompiledBranch<CHStateDyn>>),
}

pub struct CompiledStabilizerDecomp {
    n_qubits: usize,
    t_count: usize,
    total_qubits: usize,
    n_branches: u64,
    branches: CompiledBranches,
}

impl CompiledStabilizerDecomp {
    pub fn compile(
        n_qubits: usize,
        raw_gates: &[u32],
        max_branches: u64,
        n_threads: u32,
    ) -> Result<Self, i32> {
        let plan = build_circuit_plan(n_qubits, raw_gates, max_branches)?;
        let branches = match plan.total_qubits {
            1..=64 => CompiledBranches::W1(compile_plan_with_backend::<CHState<1>>(&plan, n_threads)),
            65..=128 => {
                CompiledBranches::W2(compile_plan_with_backend::<CHState<2>>(&plan, n_threads))
            }
            129..=192 => {
                CompiledBranches::W3(compile_plan_with_backend::<CHState<3>>(&plan, n_threads))
            }
            193..=256 => {
                CompiledBranches::W4(compile_plan_with_backend::<CHState<4>>(&plan, n_threads))
            }
            257..=512 => {
                CompiledBranches::W8(compile_plan_with_backend::<CHState<8>>(&plan, n_threads))
            }
            _ => CompiledBranches::Dyn(compile_plan_with_backend::<CHStateDyn>(&plan, n_threads)),
        };
        Ok(Self {
            n_qubits: plan.n_qubits,
            t_count: plan.t_count,
            total_qubits: plan.total_qubits,
            n_branches: plan.n_branches,
            branches,
        })
    }

    pub fn query_batch(
        &self,
        x_masks: &[u64],
        n_queries: usize,
        x_words: usize,
    ) -> Result<Vec<Cyclotomic8Big>, i32> {
        let rc = validate_x_masks(self.n_qubits, x_masks, n_queries, x_words);
        if rc != 0 {
            return Err(rc);
        }
        let res = match &self.branches {
            CompiledBranches::W1(b) => {
                query_compiled_backend(b, self.n_qubits, self.t_count, x_masks, x_words, n_queries)
            }
            CompiledBranches::W2(b) => {
                query_compiled_backend(b, self.n_qubits, self.t_count, x_masks, x_words, n_queries)
            }
            CompiledBranches::W3(b) => {
                query_compiled_backend(b, self.n_qubits, self.t_count, x_masks, x_words, n_queries)
            }
            CompiledBranches::W4(b) => {
                query_compiled_backend(b, self.n_qubits, self.t_count, x_masks, x_words, n_queries)
            }
            CompiledBranches::W8(b) => {
                query_compiled_backend(b, self.n_qubits, self.t_count, x_masks, x_words, n_queries)
            }
            CompiledBranches::Dyn(b) => {
                query_compiled_backend(b, self.n_qubits, self.t_count, x_masks, x_words, n_queries)
            }
        };
        Ok(res)
    }
}

pub fn eval_stabilizer_amplitudes(
    n_qubits: usize,
    raw_gates: &[u32],
    x_masks: &[u64],
    n_queries: usize,
    x_words: usize,
    max_branches: u64,
    n_threads: u32,
) -> Result<(Vec<Cyclotomic8Big>, [u64; 4]), i32> {
    let plan = build_circuit_plan(n_qubits, raw_gates, max_branches)?;
    let rc = validate_x_masks(plan.n_qubits, x_masks, n_queries, x_words);
    if rc != 0 {
        return Err(rc);
    }
    let amps = match plan.total_qubits {
        1..=64 => eval_plan_with_backend::<CHState<1>>(&plan, x_masks, x_words, n_queries, n_threads),
        65..=128 => {
            eval_plan_with_backend::<CHState<2>>(&plan, x_masks, x_words, n_queries, n_threads)
        }
        129..=192 => {
            eval_plan_with_backend::<CHState<3>>(&plan, x_masks, x_words, n_queries, n_threads)
        }
        193..=256 => {
            eval_plan_with_backend::<CHState<4>>(&plan, x_masks, x_words, n_queries, n_threads)
        }
        257..=512 => {
            eval_plan_with_backend::<CHState<8>>(&plan, x_masks, x_words, n_queries, n_threads)
        }
        _ => eval_plan_with_backend::<CHStateDyn>(&plan, x_masks, x_words, n_queries, n_threads),
    };
    let stats = [
        plan.t_count as u64,
        plan.n_branches,
        plan.total_qubits as u64,
        plan.segments.len() as u64,
    ];
    Ok((amps, stats))
}

fn serialize_results_to_c_buf(
    amps: &[Cyclotomic8Big],
    out_buf_ptr: *mut u8,
    out_buf_cap: usize,
    out_written_ptr: *mut usize,
) -> i32 {
    let mut wire = Vec::with_capacity(amps.len().saturating_mul(32));
    for amp in amps {
        amp.serialize_into(&mut wire);
    }
    unsafe {
        *out_written_ptr = wire.len();
    }
    if wire.len() > out_buf_cap {
        return -4;
    }
    if !wire.is_empty() {
        unsafe {
            slice::from_raw_parts_mut(out_buf_ptr, wire.len()).copy_from_slice(&wire);
        }
    }
    0
}

// ============================================================================
// 8. Contiguous Zero-Copy C-ABI Exports
// ============================================================================

/// Streaming zero-materialization exact cyclotomic QPG-6 stabilizer-rank amplitude batch evaluator.
///
/// Return codes:
/// - `0`: success (`*out_written_ptr` bytes serialized to `out_buf_ptr`)
/// - `-1`: null, unaligned, overflowed, or aliased pointer argument
/// - `-2`: invalid qubit count, gate opcode, qubit index, or query bitmask
/// - `-3`: stabilizer-rank branch count exceeded `max_branches` (or overflowed `u64`)
/// - `-4`: `out_buf_cap` too small (`*out_written_ptr` receives exact required byte count)
///
/// # Safety
///
/// Caller must ensure pointer spans match their counts and do not overlap output buffers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vl_stabilizer_eval_amplitudes(
    n_qubits: u32,
    gates_ptr: *const u32,
    n_gates: usize,
    x_masks_ptr: *const u64,
    n_queries: usize,
    x_words: usize,
    max_branches: u64,
    n_threads: u32,
    out_buf_ptr: *mut u8,
    out_buf_cap: usize,
    out_written_ptr: *mut usize,
    out_stats_ptr: *mut u64,
) -> i32 {
    let Some(gate_u32_len) = n_gates.checked_mul(3) else {
        return -1;
    };
    let Some(x_u64_len) = n_queries.checked_mul(x_words) else {
        return -1;
    };
    let (Some((g_addr, g_bytes)), Some((x_addr, x_bytes)), Some((o_addr, o_bytes)), Some((w_addr, w_bytes))) = (
        valid_slice_span(gates_ptr, gate_u32_len),
        valid_slice_span(x_masks_ptr, x_u64_len),
        valid_slice_span(out_buf_ptr as *const u8, out_buf_cap),
        valid_slice_span(out_written_ptr as *const usize, 1),
    ) else {
        return -1;
    };
    if out_written_ptr.is_null() {
        return -1;
    }
    if ranges_overlap(g_addr, g_bytes, o_addr, o_bytes)
        || ranges_overlap(x_addr, x_bytes, o_addr, o_bytes)
        || ranges_overlap(g_addr, g_bytes, w_addr, w_bytes)
        || ranges_overlap(x_addr, x_bytes, w_addr, w_bytes)
        || ranges_overlap(o_addr, o_bytes, w_addr, w_bytes)
    {
        return -1;
    }
    let stats_span = if out_stats_ptr.is_null() {
        None
    } else {
        let Some(sp) = valid_slice_span(out_stats_ptr as *const u64, 4) else {
            return -1;
        };
        if ranges_overlap(g_addr, g_bytes, sp.0, sp.1)
            || ranges_overlap(x_addr, x_bytes, sp.0, sp.1)
            || ranges_overlap(o_addr, o_bytes, sp.0, sp.1)
            || ranges_overlap(w_addr, w_bytes, sp.0, sp.1)
        {
            return -1;
        }
        Some(sp)
    };

    let raw_gates = if gate_u32_len > 0 {
        slice::from_raw_parts(gates_ptr, gate_u32_len)
    } else {
        &[]
    };
    let x_masks = if x_u64_len > 0 {
        slice::from_raw_parts(x_masks_ptr, x_u64_len)
    } else {
        &[]
    };

    match eval_stabilizer_amplitudes(
        n_qubits as usize,
        raw_gates,
        x_masks,
        n_queries,
        x_words,
        max_branches,
        n_threads,
    ) {
        Ok((amps, stats)) => {
            if stats_span.is_some() {
                slice::from_raw_parts_mut(out_stats_ptr, 4).copy_from_slice(&stats);
            }
            serialize_results_to_c_buf(&amps, out_buf_ptr, out_buf_cap, out_written_ptr)
        }
        Err(code) => code,
    }
}

/// Compile a Clifford+T circuit into a reusable opaque native CH-form stabilizer-rank handle.
///
/// # Safety
///
/// `out_handle_ptr` must be valid for writing one `*mut c_void`. When non-null, `out_stats_ptr`
/// must be valid for writing 4 `u64`s (`[t_count, n_branches, total_qubits, n_qubits]`).
/// Caller must eventually release `*out_handle_ptr` via `vl_stabilizer_free`.
#[no_mangle]
pub unsafe extern "C" fn vl_stabilizer_compile(
    n_qubits: u32,
    gates_ptr: *const u32,
    n_gates: usize,
    max_branches: u64,
    n_threads: u32,
    out_handle_ptr: *mut *mut c_void,
    out_stats_ptr: *mut u64,
) -> i32 {
    let Some(gate_u32_len) = n_gates.checked_mul(3) else {
        return -1;
    };
    let (Some((g_addr, g_bytes)), Some((h_addr, h_bytes))) = (
        valid_slice_span(gates_ptr, gate_u32_len),
        valid_slice_span(out_handle_ptr as *const *mut c_void, 1),
    ) else {
        return -1;
    };
    if out_handle_ptr.is_null() || ranges_overlap(g_addr, g_bytes, h_addr, h_bytes) {
        return -1;
    }
    let has_stats = if out_stats_ptr.is_null() {
        false
    } else {
        let Some((s_addr, s_bytes)) = valid_slice_span(out_stats_ptr as *const u64, 4) else {
            return -1;
        };
        if ranges_overlap(g_addr, g_bytes, s_addr, s_bytes)
            || ranges_overlap(h_addr, h_bytes, s_addr, s_bytes)
        {
            return -1;
        }
        true
    };

    let raw_gates = if gate_u32_len > 0 {
        slice::from_raw_parts(gates_ptr, gate_u32_len)
    } else {
        &[]
    };

    match CompiledStabilizerDecomp::compile(n_qubits as usize, raw_gates, max_branches, n_threads) {
        Ok(decomp) => {
            if has_stats {
                let stats = [
                    decomp.t_count as u64,
                    decomp.n_branches,
                    decomp.total_qubits as u64,
                    decomp.n_qubits as u64,
                ];
                slice::from_raw_parts_mut(out_stats_ptr, 4).copy_from_slice(&stats);
            }
            *out_handle_ptr = Box::into_raw(Box::new(decomp)) as *mut c_void;
            0
        }
        Err(code) => {
            *out_handle_ptr = core::ptr::null_mut();
            code
        }
    }
}

/// Evaluate exact amplitudes for a batch of basis bitstrings against a compiled stabilizer-rank handle.
///
/// # Safety
///
/// `handle` must be a live pointer returned by `vl_stabilizer_compile` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn vl_stabilizer_query_batch(
    handle: *const c_void,
    x_masks_ptr: *const u64,
    n_queries: usize,
    x_words: usize,
    out_buf_ptr: *mut u8,
    out_buf_cap: usize,
    out_written_ptr: *mut usize,
) -> i32 {
    if handle.is_null() || out_written_ptr.is_null() {
        return -1;
    }
    let Some(x_u64_len) = n_queries.checked_mul(x_words) else {
        return -1;
    };
    let (Some((x_addr, x_bytes)), Some((o_addr, o_bytes)), Some((w_addr, w_bytes))) = (
        valid_slice_span(x_masks_ptr, x_u64_len),
        valid_slice_span(out_buf_ptr as *const u8, out_buf_cap),
        valid_slice_span(out_written_ptr as *const usize, 1),
    ) else {
        return -1;
    };
    if ranges_overlap(x_addr, x_bytes, o_addr, o_bytes)
        || ranges_overlap(x_addr, x_bytes, w_addr, w_bytes)
        || ranges_overlap(o_addr, o_bytes, w_addr, w_bytes)
    {
        return -1;
    }

    let decomp = &*(handle as *const CompiledStabilizerDecomp);
    let x_masks = if x_u64_len > 0 {
        slice::from_raw_parts(x_masks_ptr, x_u64_len)
    } else {
        &[]
    };
    match decomp.query_batch(x_masks, n_queries, x_words) {
        Ok(amps) => serialize_results_to_c_buf(&amps, out_buf_ptr, out_buf_cap, out_written_ptr),
        Err(code) => code,
    }
}

/// Free a compiled stabilizer-rank handle produced by `vl_stabilizer_compile`.
///
/// # Safety
///
/// `handle` must be either null or a live pointer returned by `vl_stabilizer_compile` and freed at most once.
#[no_mangle]
pub unsafe extern "C" fn vl_stabilizer_free(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut CompiledStabilizerDecomp));
    }
}

// ============================================================================
// 9. Comprehensive Native Rust Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_signed_le_i128(bytes: &[u8]) -> i128 {
        if bytes.is_empty() {
            return 0;
        }
        assert!(bytes.len() <= 16);
        let sign_ext = if (bytes[bytes.len() - 1] & 0x80) != 0 {
            0xFFu8
        } else {
            0x00u8
        };
        let mut buf = [sign_ext; 16];
        buf[..bytes.len()].copy_from_slice(bytes);
        i128::from_le_bytes(buf)
    }

    #[test]
    fn test_bigint_arithmetic_and_signed_le_roundtrip() {
        let cases: &[i64] = &[
            0,
            1,
            -1,
            127,
            -127,
            128,
            -128,
            129,
            -129,
            255,
            -255,
            256,
            -256,
            32767,
            -32768,
            -32769,
            i64::MAX,
            i64::MIN,
            i64::MIN + 1,
        ];
        for &v in cases {
            let b = BigInt::from_i64(v);
            let enc = b.to_signed_le_bytes();
            assert_eq!(decode_signed_le_i128(&enc), v as i128, "roundtrip failed for {v}");
        }

        // Shift beyond 64 bits and verify exact 128-bit roundtrip
        let mut huge = BigInt::from_i64(-129);
        huge.shl_bits(70);
        huge.add_assign_i64(1);
        let expected: i128 = (-129i128 << 70) + 1;
        assert_eq!(decode_signed_le_i128(&huge.to_signed_le_bytes()), expected);

        let mut even_neg = BigInt::from_i64(-1024);
        even_neg.shl_bits(65);
        even_neg.shr1_exact();
        let expected2: i128 = -1024i128 << 64;
        assert_eq!(
            decode_signed_le_i128(&even_neg.to_signed_le_bytes()),
            expected2
        );
    }

    #[test]
    fn test_qpg6_magic_identity_all_64_basis_states() {
        // Prepare |T>^6 via H^6 then T^6 on 6 qubits and check all 64 amplitudes in Z[zeta_8, 1/sqrt(2)]
        let mut gates = Vec::new();
        for q in 0..6u32 {
            gates.extend_from_slice(&[OP_H, q, 0]);
        }
        for q in 0..6u32 {
            gates.extend_from_slice(&[OP_T, q, 0]);
        }
        let x_masks: Vec<u64> = (0..64u64).collect();
        let (amps, stats) = eval_stabilizer_amplitudes(6, &gates, &x_masks, 64, 1, 16, 1).unwrap();
        assert_eq!(stats[0], 6); // t_count
        assert_eq!(stats[1], 6); // QPG-6 rank-6 branches

        for (x, amp) in amps.iter().enumerate() {
            let w = (x.count_ones() & 7) as usize;
            let mut expected_bin = [[0i64; 4]; 1];
            let lane = w & 3;
            expected_bin[0][lane] = if w < 4 { 1 } else { -1 };
            let expected = Cyclotomic8Big::from_bins(&expected_bin, -6);
            assert_eq!(amp, &expected, "QPG-6 mismatch at basis state x={x}");
        }
    }

    #[test]
    fn test_direct_x_y_swap_parity_with_hzh_and_3cx_across_all_backends() {
        // Build a scrambling 10-qubit Clifford circuit with H, S, SDG, Z, X, Y, CX, CZ, SWAP
        let n = 10usize;
        let mut gates_direct: Vec<u32> = Vec::new();
        let mut gates_ref: Vec<u32> = Vec::new();
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for _ in 0..120 {
            let kind = (next_u64() % 10) as u32;
            let q0 = (next_u64() as usize) % n;
            let mut q1 = (next_u64() as usize) % n;
            if q1 == q0 {
                q1 = (q0 + 1) % n;
            }
            match kind {
                0 => {
                    gates_direct.extend_from_slice(&[OP_H, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_H, q0 as u32, 0]);
                }
                1 => {
                    gates_direct.extend_from_slice(&[OP_S, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_S, q0 as u32, 0]);
                }
                2 => {
                    gates_direct.extend_from_slice(&[OP_SDG, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_SDG, q0 as u32, 0]);
                }
                3 => {
                    gates_direct.extend_from_slice(&[OP_Z, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_Z, q0 as u32, 0]);
                }
                4 => {
                    // Direct X vs H Z H
                    gates_direct.extend_from_slice(&[OP_X, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_H, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_Z, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_H, q0 as u32, 0]);
                }
                5 => {
                    // Direct Y vs Z -> H Z H -> global phase i (S^2 on anc? instead check Y^2 = I and S X Sdg = Y!)
                    // Exact identity: Y = S X Sdg = S (H Z H) Sdg
                    gates_direct.extend_from_slice(&[OP_Y, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_SDG, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_H, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_Z, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_H, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_S, q0 as u32, 0]);
                }
                6 => {
                    gates_direct.extend_from_slice(&[OP_CX, q0 as u32, q1 as u32]);
                    gates_ref.extend_from_slice(&[OP_CX, q0 as u32, q1 as u32]);
                }
                7 => {
                    gates_direct.extend_from_slice(&[OP_CZ, q0 as u32, q1 as u32]);
                    gates_ref.extend_from_slice(&[OP_CZ, q0 as u32, q1 as u32]);
                }
                8 => {
                    gates_direct.extend_from_slice(&[OP_SWAP, q0 as u32, q1 as u32]);
                    gates_ref.extend_from_slice(&[OP_CX, q0 as u32, q1 as u32]);
                    gates_ref.extend_from_slice(&[OP_CX, q1 as u32, q0 as u32]);
                    gates_ref.extend_from_slice(&[OP_CX, q0 as u32, q1 as u32]);
                }
                _ => {
                    gates_direct.extend_from_slice(&[OP_I, q0 as u32, 0]);
                    gates_ref.extend_from_slice(&[OP_I, q0 as u32, 0]);
                }
            }
        }

        let x_masks: Vec<u64> = (0..(1u64 << n)).collect();
        let (amps_direct, _) =
            eval_stabilizer_amplitudes(n, &gates_direct, &x_masks, x_masks.len(), 1, 0, 1).unwrap();
        let (amps_ref, _) =
            eval_stabilizer_amplitudes(n, &gates_ref, &x_masks, x_masks.len(), 1, 0, 1).unwrap();
        assert_eq!(amps_direct, amps_ref);

        // Also cross-check CHState<1>, CHState<2>, CHState<4>, CHState<8>, and CHStateDyn bit-for-bit!
        let plan = build_circuit_plan(n, &gates_direct, 0).unwrap();
        let a_w1 = eval_plan_with_backend::<CHState<1>>(&plan, &x_masks, 1, x_masks.len(), 1);
        let a_w2 = eval_plan_with_backend::<CHState<2>>(&plan, &x_masks, 1, x_masks.len(), 1);
        let a_w4 = eval_plan_with_backend::<CHState<4>>(&plan, &x_masks, 1, x_masks.len(), 1);
        let a_w8 = eval_plan_with_backend::<CHState<8>>(&plan, &x_masks, 1, x_masks.len(), 1);
        let a_dyn = eval_plan_with_backend::<CHStateDyn>(&plan, &x_masks, 1, x_masks.len(), 1);
        assert_eq!(a_w1, a_w2);
        assert_eq!(a_w1, a_w4);
        assert_eq!(a_w1, a_w8);
        assert_eq!(a_w1, a_dyn);
    }

    #[test]
    fn test_multithreaded_streaming_vs_compiled_handle_determinism_and_fail_closed_guards() {
        // 16-qubit, 13-T circuit (6 * 6 * 2 = 72 branches) with interleaved T/TDG/Cliffords
        let n = 16usize;
        let mut gates = Vec::new();
        for q in 0..n as u32 {
            gates.extend_from_slice(&[OP_H, q, 0]);
        }
        for q in 0..(n as u32 - 1) {
            gates.extend_from_slice(&[if q % 2 == 0 { OP_CX } else { OP_CZ }, q, q + 1]);
        }
        for t in 0..13u32 {
            let q = (t * 5) % (n as u32);
            gates.extend_from_slice(&[if t % 2 == 0 { OP_T } else { OP_TDG }, q, 0]);
            if t % 3 == 0 {
                gates.extend_from_slice(&[OP_H, q, 0]);
                gates.extend_from_slice(&[OP_CX, q, (q + 1) % (n as u32)]);
            }
        }
        for q in 0..n as u32 {
            gates.extend_from_slice(&[OP_H, q, 0]);
        }

        let x_masks: Vec<u64> = vec![0, 1, 0xAAAA, 0x5555, 0xFFFF, 0x1357, 0xBEEF];
        let (amps_1t, stats1) =
            eval_stabilizer_amplitudes(n, &gates, &x_masks, x_masks.len(), 1, 1000, 1).unwrap();
        let (amps_4t, stats4) =
            eval_stabilizer_amplitudes(n, &gates, &x_masks, x_masks.len(), 1, 1000, 4).unwrap();
        assert_eq!(stats1, stats4);
        assert_eq!(stats1[0], 13);
        assert_eq!(stats1[1], 72);
        assert_eq!(amps_1t, amps_4t);

        let decomp = CompiledStabilizerDecomp::compile(n, &gates, 1000, 4).unwrap();
        let amps_compiled = decomp.query_batch(&x_masks, x_masks.len(), 1).unwrap();
        assert_eq!(amps_1t, amps_compiled);

        // Fail-closed checks:
        assert_eq!(
            eval_stabilizer_amplitudes(n, &gates, &x_masks, x_masks.len(), 1, 71, 1).unwrap_err(),
            -3
        );
        // Out-of-range bit in query mask (>= 2^16)
        assert_eq!(
            eval_stabilizer_amplitudes(n, &gates, &[1u64 << 16], 1, 1, 1000, 1).unwrap_err(),
            -2
        );
        // Bad qubit index
        assert_eq!(
            eval_stabilizer_amplitudes(4, &[OP_H, 4, 0], &[0], 1, 1, 100, 1).unwrap_err(),
            -2
        );
        // Self-targeted CX / CZ
        assert_eq!(
            eval_stabilizer_amplitudes(4, &[OP_CX, 2, 2], &[0], 1, 1, 100, 1).unwrap_err(),
            -2
        );
        assert_eq!(
            eval_stabilizer_amplitudes(4, &[OP_CZ, 1, 1], &[0], 1, 1, 100, 1).unwrap_err(),
            -2
        );
        // Unknown opcode
        assert_eq!(
            eval_stabilizer_amplitudes(4, &[99, 0, 0], &[0], 1, 1, 100, 1).unwrap_err(),
            -2
        );
    }

    #[test]
    fn test_wide_520q_dyn_backend_c_abi_buffer_resize() {
        // Exercises CHStateDyn (> 512 qubits) and C-ABI -4 resize protocol
        let n = 520usize;
        let x_words = n.div_ceil(64); // 9 words
        let mut gates = Vec::new();
        for q in 0..n as u32 {
            gates.extend_from_slice(&[OP_H, q, 0]);
        }
        gates.extend_from_slice(&[OP_CX, 0, 519]);
        gates.extend_from_slice(&[OP_T, 519, 0]);
        let mut x0 = vec![0u64; x_words];
        let mut x1 = vec![0u64; x_words];
        x1[0] = 1;
        x1[519 >> 6] |= 1u64 << (519 & 63);
        let mut x_all = Vec::new();
        x_all.extend_from_slice(&x0);
        x_all.extend_from_slice(&x1);

        let mut tiny = [0u8; 4];
        let mut written = 0usize;
        let mut stats = [0u64; 4];
        let rc_small = unsafe {
            vl_stabilizer_eval_amplitudes(
                n as u32,
                gates.as_ptr(),
                gates.len() / 3,
                x_all.as_ptr(),
                2,
                x_words,
                16,
                1,
                tiny.as_mut_ptr(),
                tiny.len(),
                &mut written,
                stats.as_mut_ptr(),
            )
        };
        assert_eq!(rc_small, -4);
        assert!(written > 4);
        assert_eq!(stats[0], 1);
        assert_eq!(stats[1], 2);
        assert_eq!(stats[2], 521);

        let mut buf = vec![0u8; written];
        let mut written2 = 0usize;
        let rc_ok = unsafe {
            vl_stabilizer_eval_amplitudes(
                n as u32,
                gates.as_ptr(),
                gates.len() / 3,
                x_all.as_ptr(),
                2,
                x_words,
                16,
                1,
                buf.as_mut_ptr(),
                buf.len(),
                &mut written2,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc_ok, 0);
        assert_eq!(written2, written);
        // Check first query (x=0): amplitude = 1 / (sqrt(2))^520 => k=520, a0=1
        let k0 = i32::from_le_bytes(buf[0..4].try_into().unwrap());
        let l0 = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        assert_eq!(k0, 520);
        assert_eq!(l0, 1);
        assert_eq!(buf[20], 1);
        // Ensure zeroed mask check passes too
        x0[0] = 0;
        let _ = x0;
    }

    #[test]
    fn test_cyclotomic_bigint_beyond_128bit_and_c_abi_pointer_guards() {
        // 1. Construct 1 + 1 / (sqrt(2))^280 = (2^140 + 1) / (sqrt(2))^280 (exceeds u128::MAX!)
        let mut bins = vec![[0i64; 4]; 281];
        bins[0] = [1, 0, 0, 0]; // exponent 0
        bins[280] = [1, 0, 0, 0]; // exponent 280
        let cyc = Cyclotomic8Big::from_bins(&bins, 0);
        assert_eq!(cyc.k, 280);
        let mut expected_a0 = BigInt::from_i64(1);
        expected_a0.shl_bits(140);
        expected_a0.add_assign_i64(1);
        assert_eq!(cyc.a[0], expected_a0);
        assert!(cyc.a[1].is_zero() && cyc.a[2].is_zero() && cyc.a[3].is_zero());

        // Check negative exponent path (offset=4, single bin at idx 1 => e = -3 => * 2*sqrt(2) = 2*(w - w^3))
        let neg_bins = [[0i64; 4], [1, 0, 0, 0]];
        let cyc_neg = Cyclotomic8Big::from_bins(&neg_bins, 4);
        assert_eq!(cyc_neg.k, 0);
        assert!(cyc_neg.a[0].is_zero());
        assert_eq!(cyc_neg.a[1], BigInt::from_i64(2));
        assert!(cyc_neg.a[2].is_zero());
        assert_eq!(cyc_neg.a[3], BigInt::from_i64(-2));

        // 2. C-ABI null/aliasing/empty guards
        let mut buf = [0u8; 64];
        let mut written = 999usize;
        let gates = [OP_H, 0, 0];
        let x = [0u64];

        // Null out_written_ptr -> -1
        let rc_null_w = unsafe {
            vl_stabilizer_eval_amplitudes(
                1,
                gates.as_ptr(),
                1,
                x.as_ptr(),
                1,
                1,
                16,
                1,
                buf.as_mut_ptr(),
                buf.len(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc_null_w, -1);

        // Aliased output buffer overlapping gates -> -1
        let rc_alias = unsafe {
            vl_stabilizer_eval_amplitudes(
                1,
                buf.as_ptr() as *const u32,
                1,
                x.as_ptr(),
                1,
                1,
                16,
                1,
                buf.as_mut_ptr(),
                buf.len(),
                &mut written,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc_alias, -1);

        // Null handle to query_batch -> -1; null handle to free -> safe no-op
        let rc_null_h = unsafe {
            vl_stabilizer_query_batch(
                core::ptr::null(),
                x.as_ptr(),
                1,
                1,
                buf.as_mut_ptr(),
                buf.len(),
                &mut written,
            )
        };
        assert_eq!(rc_null_h, -1);
        unsafe { vl_stabilizer_free(core::ptr::null_mut()) };

        // Empty circuit + empty queries succeeds cleanly with 0 bytes written
        let rc_empty = unsafe {
            vl_stabilizer_eval_amplitudes(
                4,
                core::ptr::null(),
                0,
                core::ptr::null(),
                0,
                1,
                16,
                1,
                buf.as_mut_ptr(),
                buf.len(),
                &mut written,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc_empty, 0);
        assert_eq!(written, 0);

        // Excessive qubit count (> MAX_TOTAL_QUBITS) fails closed with -2 without OOM
        assert_eq!(
            CompiledStabilizerDecomp::compile(MAX_TOTAL_QUBITS + 1, &[], 16, 1).err(),
            Some(-2)
        );
    }
}
