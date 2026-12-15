// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! Base-field arithmetic for secp256k1: elements of Z/pZ with p = 2^256 - 2^32 - 977.
//!
//! Written against the prime's shape rather than as general-purpose big integers, because the only
//! consumer is [`crate::schnorr`]'s verifier and that runs on the navigation path. A 512-bit
//! product is reduced by folding its high half through 2^256 mod p, twice, so a multiply costs a
//! couple of dozen limb operations instead of a division.
//!
//! The arithmetic is not constant time. It verifies signatures over values the network already
//! knows — a key, a signature, a digest — so no secret flows through a branch here. Signing would
//! be a different decision, and this crate does not sign.

/// Limbs are little-endian: `v[0]` holds the low 64 bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct F(pub [u64; 4]);

/// 64 hex digits, most significant first, read into little-endian limbs. Both published constants
/// go through this so a wrong limb split fails as a value a test can see rather than as a verifier
/// that silently refuses honest records.
pub(crate) const fn from_hex_be(hex: &str) -> [u64; 4] {
    let b = hex.as_bytes();
    let mut out = [0u64; 4];
    let mut i = 0;
    while i < 64 {
        let c = b[i];
        let v = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => panic!("not a hex digit"),
        };
        let limb = 3 - (i >> 4);
        out[limb] = (out[limb] << 4) | v as u64;
        i += 1;
    }
    out
}

/// p, from the published SEC2 string.
const P: [u64; 4] = from_hex_be("fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f");

/// The group order n, from the same source.
pub const N: [u64; 4] =
    from_hex_be("fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141");

/// 2^256 mod p. The upper three limbs of p are all ones, so the fold constant is exactly the
/// two's complement of the lowest limb, which is why no borrow chain appears here.
const R33: u64 = (u64::MAX - P[0]) + 1;

const fn sub_scalar(a: &[u64; 4], b: u64) -> [u64; 4] {
    let mut out = [0u64; 4];
    let (d, brw) = a[0].overflowing_sub(b);
    out[0] = d;
    let mut borrow = brw as u64;
    let mut i = 1;
    while i < 4 {
        let (d, brw) = a[i].overflowing_sub(borrow);
        out[i] = d;
        borrow = brw as u64;
        i += 1;
    }
    out
}

const fn add_scalar(a: &[u64; 4], b: u64) -> [u64; 4] {
    let mut out = [0u64; 4];
    let (sum, carry) = a[0].overflowing_add(b);
    out[0] = sum;
    let mut c = carry as u64;
    let mut i = 1;
    while i < 4 {
        let (s, brw) = a[i].overflowing_add(c);
        out[i] = s;
        c = brw as u64;
        i += 1;
    }
    out
}

const fn shr2(a: &[u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut i = 0;
    while i < 4 {
        let high_bits = if i + 1 < 4 { a[i + 1] << 62 } else { 0 };
        out[i] = (a[i] >> 2) | high_bits;
        i += 1;
    }
    out
}

/// p - 2, the Fermat exponent for an inverse.
const P_MINUS_2: [u64; 4] = sub_scalar(&P, 2);

/// (p + 1) / 4, the square-root exponent: p is 3 mod 4.
const SQRT_EXP: [u64; 4] = shr2(&add_scalar(&P, 1));

const ZERO: F = F([0, 0, 0, 0]);
const ONE: F = F([1, 0, 0, 0]);

/// The seven of `y² = x³ + 7`.
pub const CURVE_B: F = F([7, 0, 0, 0]);

impl F {
    pub const fn zero() -> F {
        ZERO
    }

    pub const fn one() -> F {
        ONE
    }

    pub fn is_zero(&self) -> bool {
        self.0.iter().all(|l| *l == 0)
    }

    /// A value below 2^64 is already a residue, since p is a 256-bit prime.
    pub const fn from_u64(v: u64) -> F {
        F([v, 0, 0, 0])
    }

    /// 32 big-endian bytes, BIP-340's reading of an x-coordinate. `None` when the value is not
    /// less than p, which is the range question `lift_x` asks before it touches the curve.
    pub fn from_be_bytes(b: &[u8]) -> Option<F> {
        let v = bytes_to_limbs(b)?;
        if !lt(&v, &P) {
            return None;
        }
        Some(F(v))
    }

    pub fn to_be_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, l) in self.0.iter().enumerate() {
            let bytes = l.to_be_bytes();
            out[24 - 8 * i..32 - 8 * i].copy_from_slice(&bytes);
        }
        out
    }

    pub fn is_odd(&self) -> bool {
        self.0[0] & 1 == 1
    }

    fn sub_assign(&mut self, b: &F) {
        let mut borrow: u64 = 0;
        for i in 0..4 {
            let (d, brw) = self.0[i].overflowing_sub(b.0[i]);
            let (d2, brw2) = d.overflowing_sub(borrow);
            self.0[i] = d2;
            borrow = (brw as u64) + (brw2 as u64);
        }
        debug_assert_eq!(
            borrow, 0,
            "subtraction runs on values already reduced mod p"
        );
    }

    /// `a + b mod p` for residues, so the result is a residue too. The carry out of limb 3 is a
    /// multiple of 2^256 and 2^256 is not 0 modulo p, so [`fold_carry`] settles it; dropping that
    /// carry is the mistake that makes `p-1 + p-1` come out a multiple of p away from the answer.
    pub fn add(&self, b: &F) -> F {
        let mut s = [0u64; 4];
        let mut carry = 0u128;
        for (slot, (a, bb)) in s.iter_mut().zip(self.0.iter().zip(b.0.iter())) {
            carry += *a as u128 + *bb as u128;
            *slot = carry as u64;
            carry >>= 64;
        }
        fold_carry(s, carry as u64)
    }

    /// `a - b mod p`, through the additive inverse so the borrow out of the 256-bit subtraction
    /// cannot escape the representation the way it would if `p` were added and then truncated.
    pub fn sub(&self, b: &F) -> F {
        self.add(&b.neg())
    }

    pub fn neg(&self) -> F {
        if self.is_zero() {
            return ZERO;
        }
        let mut p = F(P);
        p.sub_assign(self);
        p
    }

    pub fn mul(&self, b: &F) -> F {
        let mut t = [0u64; 8];
        for i in 0..4 {
            let ai = self.0[i] as u128;
            let mut carry = 0u128;
            for j in 0..4 {
                let x = ai * (b.0[j] as u128) + (t[i + j] as u128) + carry;
                t[i + j] = x as u64;
                carry = x >> 64;
            }
            t[i + 4] = carry as u64;
        }
        reduce512(&t)
    }

    pub fn sqr(&self) -> F {
        self.mul(self)
    }

    /// `self + self`, the doubling the curve laws ask for.
    pub fn double(&self) -> F {
        self.add(self)
    }

    /// Fermat's little theorem, the route the host verifier's field layer takes as well: no
    /// extended-Euclid branch for a second implementation to disagree about.
    pub fn invert(&self) -> Option<F> {
        if self.is_zero() {
            return None;
        }
        Some(self.pow(&P_MINUS_2))
    }

    /// Square-and-multiply over little-endian limbs, LSB first.
    pub fn pow(&self, exp: &[u64; 4]) -> F {
        let mut acc = ONE;
        let mut base = *self;
        for limb in exp.iter() {
            for bit in 0..64 {
                if (limb >> bit) & 1 == 1 {
                    acc = acc.mul(&base);
                }
                base = base.sqr();
            }
        }
        acc
    }

    pub fn sqrt(&self) -> Option<F> {
        let root = self.pow(&SQRT_EXP);
        if root.mul(&root) == *self {
            Some(root)
        } else {
            None
        }
    }
}

/// 32 big-endian bytes as limbs, with no range claim attached: a scalar and a field element are
/// read the same way and bounded differently.
pub fn bytes_to_limbs(b: &[u8]) -> Option<[u64; 4]> {
    if b.len() != 32 {
        return None;
    }
    Some(limbs_be(b))
}

/// The same reading, for a caller that has already established the length.
pub fn limbs_be(b: &[u8]) -> [u64; 4] {
    let mut limbs = [0u64; 4];
    for (i, chunk) in b.chunks(8).enumerate() {
        let mut v = 0u64;
        for x in chunk {
            v = (v << 8) | *x as u64;
        }
        limbs[3 - i] = v;
    }
    limbs
}

pub fn limbs_to_bytes(v: &[u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, l) in v.iter().enumerate() {
        let bytes = l.to_be_bytes();
        out[24 - 8 * i..32 - 8 * i].copy_from_slice(&bytes);
    }
    out
}

fn lt(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

/// Settle `s + carry·2^256` into a residue. Each fold replaces one unit of 2^256 with R33, which is
/// the same number modulo p, so the represented value only ever drops by a multiple of p and the
/// loop is bounded by how many times p fits into it.
fn fold_carry(mut s: [u64; 4], mut carry: u64) -> F {
    let mut rounds = 0;
    while carry != 0 {
        let mut c = carry as u128 * R33 as u128;
        for limb in s.iter_mut() {
            c += *limb as u128;
            *limb = c as u64;
            c >>= 64;
        }
        carry = c as u64;
        rounds += 1;
        debug_assert!(rounds < 4, "the carry fold does not settle");
    }
    let mut out = F(s);
    for _ in 0..3 {
        if lt(&out.0, &P) {
            break;
        }
        out.sub_assign(&F(P));
    }
    debug_assert!(lt(&out.0, &P), "a residue must sit below p: {:?}", out.0);
    out
}

/// Fold a 512-bit value into the field. For `L + H·2^256` the congruent form is `L + H·R33`, and
/// `H·R33` is 289 bits wide, so what sits above limb 3 is at most 33 bits and folds once more.
fn reduce512(t: &[u64; 8]) -> F {
    let r = R33 as u128;

    // m = H · R33: five limbs, the top one 33 bits wide.
    let mut m = [0u64; 5];
    let mut carry = 0u128;
    for i in 0..4 {
        let acc = (t[4 + i] as u128) * r + carry;
        m[i] = acc as u64;
        carry = acc >> 64;
    }
    m[4] = carry as u64;

    // s = L + m, with everything above 2^256 kept in `high`.
    let mut s = [0u64; 4];
    let mut carry = 0u128;
    for (slot, (lo, mm)) in s.iter_mut().zip(t.iter().zip(m.iter())) {
        carry += *lo as u128 + *mm as u128;
        *slot = carry as u64;
        carry >>= 64;
    }
    let high = carry as u64 + m[4];

    // s += high · R33. That product is below 2^67, so only limbs 0 and 1 take a term from it, and
    // `fold_carry` settles whatever sits above 2^256 afterwards.
    let fold = (high as u128) * r;
    let terms = [fold as u64, (fold >> 64) as u64, 0, 0];
    let mut carry = 0u128;
    for (slot, term) in s.iter_mut().zip(terms.iter()) {
        carry += *slot as u128 + *term as u128;
        *slot = carry as u64;
        carry >>= 64;
    }
    fold_carry(s, carry as u64)
}

/// Whether a 256-bit value is below the group order, which BIP-340 requires of `s` and of the
/// challenge it derives.
pub fn below_order(v: &[u64; 4]) -> bool {
    lt(v, &N)
}

/// Whether a 256-bit value is below p, which BIP-340 requires of `r` before it is read as an
/// x-coordinate.
pub fn below_prime(v: &[u64; 4]) -> bool {
    lt(v, &P)
}

/// `v mod n` for a `v < 2n`, which every 32-byte challenge is: n sits within 2^128 of 2^256, so
/// one conditional subtraction is exact and no general reduction is needed.
pub fn reduce_order(v: &[u64; 4]) -> [u64; 4] {
    if below_order(v) {
        return *v;
    }
    let mut out = *v;
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d, b1) = out[i].overflowing_sub(N[i]);
        let (d2, b2) = d.overflowing_sub(borrow);
        out[i] = d2;
        borrow = (b1 as u64) + (b2 as u64);
    }
    debug_assert_eq!(
        borrow, 0,
        "a value below 2n minus n does not borrow past limb 3"
    );
    out
}

pub fn scalar_is_zero(v: &[u64; 4]) -> bool {
    v.iter().all(|l| *l == 0)
}
