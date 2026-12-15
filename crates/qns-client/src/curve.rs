// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! The secp256k1 group, in Jacobian coordinates.
//!
//! Jacobian rather than affine so that a scalar multiplication costs one inversion in total instead
//! of one per addition. The affine form the reference verifier in the extension uses is the same
//! group law, so the point a windowed multiplication returns is the point double-and-add returns,
//! and the parity and x-coordinate the caller reads are unaffected.

use crate::field::{CURVE_B, F};

/// A projective point. `z == 0` is the point at infinity, which the addition laws never produce a
/// coordinate pair for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub x: F,
    pub y: F,
    pub z: F,
}

/// The generator, from the published SEC2 coordinates.
pub const G: Point = Point {
    x: F(crate::field::from_hex_be(
        "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798",
    )),
    y: F(crate::field::from_hex_be(
        "483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8",
    )),
    z: F([1, 0, 0, 0]),
};

impl Point {
    pub const fn infinity() -> Point {
        Point {
            x: F::zero(),
            y: F::zero(),
            z: F::zero(),
        }
    }

    pub fn is_infinity(&self) -> bool {
        self.z.is_zero()
    }

    pub fn from_affine(x: F, y: F) -> Point {
        Point { x, y, z: F::one() }
    }

    /// The affine coordinates, or `None` for infinity. One inversion for the whole scalar
    /// multiplication, taken here rather than in every addition law.
    pub fn to_affine(&self) -> Option<(F, F)> {
        if self.is_infinity() {
            return None;
        }
        let zin = self.z.invert()?;
        let zin2 = zin.sqr();
        let zin3 = zin2.mul(&zin);
        Some((self.x.mul(&zin2), self.y.mul(&zin3)))
    }

    pub fn double(&self) -> Point {
        if self.is_infinity() || self.y.is_zero() {
            return Point::infinity();
        }
        let a = self.x.sqr();
        let b = self.y.sqr();
        let c = b.sqr();
        let d = self.x.add(&b).sqr().sub(&a).sub(&c).double();
        let e = a.double().add(&a);
        let f = e.sqr();
        let x3 = f.sub(&d.double());
        let y3 = e.mul(&d.sub(&x3)).sub(&c.double().double().double());
        let z3 = self.y.mul(&self.z).double();
        Point {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    pub fn add(&self, other: &Point) -> Point {
        if self.is_infinity() {
            return *other;
        }
        if other.is_infinity() {
            return *self;
        }
        let z1z1 = self.z.sqr();
        let z2z2 = other.z.sqr();
        let u1 = self.x.mul(&z2z2);
        let u2 = other.x.mul(&z1z1);
        let s1 = self.y.mul(&other.z).mul(&z2z2);
        let s2 = other.y.mul(&self.z).mul(&z1z1);
        let h = u2.sub(&u1);
        let r = s2.sub(&s1);
        if h.is_zero() {
            if r.is_zero() {
                return self.double();
            }
            return Point::infinity();
        }
        let hh = h.sqr();
        let hhh = h.mul(&hh);
        let v = u1.mul(&hh);
        let x3 = r.sqr().sub(&hhh).sub(&v.double());
        let y3 = r.mul(&v.sub(&x3)).sub(&s1.mul(&hhh));
        let z3 = self.z.mul(&other.z).mul(&h);
        Point {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Negate: the y coordinate carries the sign BIP-340 reads, so subtracting a point is adding its
    /// negation with the same x.
    pub fn neg(&self) -> Point {
        Point {
            x: self.x,
            y: self.y.neg(),
            z: self.z,
        }
    }
}

/// Windowed scalar multiplication: 64 four-bit windows, most significant first, against a table of
/// the first fifteen multiples of `p`. The scalar is read LSB-first into limbs, so the window index
/// runs down from the top.
pub fn mul(k: &[u64; 4], p: &Point) -> Point {
    let table = table(p);
    let mut acc = Point::infinity();
    let mut w = 64;
    while w > 0 {
        w -= 1;
        for _ in 0..4 {
            acc = acc.double();
        }
        let d = nibble(k, w) as usize;
        if d != 0 {
            acc = acc.add(&table[d]);
        }
    }
    acc
}

/// The generator multiplied by a scalar. Kept as its own entry point so a caller that does not hold
/// a `Point` for G still goes through the same code path as one that does.
pub fn mul_base(k: &[u64; 4]) -> Point {
    mul(k, &G)
}

fn table(p: &Point) -> [Point; 16] {
    let mut t = [Point::infinity(); 16];
    t[1] = *p;
    let mut i = 2;
    while i < 16 {
        t[i] = if i % 2 == 0 {
            t[i / 2].double()
        } else {
            t[i - 1].add(p)
        };
        i += 1;
    }
    t
}

/// Four bits of a scalar at window `i`, counting from the least significant nibble. A nibble never
/// straddles a limb: 64 divides 4, so the shift is always within one limb.
fn nibble(v: &[u64; 4], i: usize) -> u8 {
    let bit = i * 4;
    (v[bit / 64] >> (bit % 64)) as u8 & 0xf
}

/// BIP-340's `lift_x`: the point with even y above `x`, or `None` when `x` is not a coordinate.
pub fn lift_x(x: &F) -> Option<Point> {
    let y2 = x.sqr().mul(x).add(&CURVE_B);
    let y = y2.sqrt()?;
    let y = if y.is_odd() { y.neg() } else { y };
    Some(Point::from_affine(*x, y))
}
