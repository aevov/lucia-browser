// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! BIP-340 Schnorr verification over secp256k1.
//!
//! Verification only. A signing key inside a browser would be readable by anything that can read
//! the profile directory, so the mesh's arrangement is that the operator's node holds the private
//! half and this holds the public one.
//!
//! Every refusal names the rule it hit, because the states above it are read differently: a
//! signature some other key really made is `untrusted_key`, and bytes no pinned key made at all is
//! `sig_invalid`. A verifier that answered a bare "invalid" could not tell those apart, and neither
//! could the page that has to explain them.

use crate::curve;
use crate::field::{self, F};
/// BIP-340's own label for the challenge hash. The record digest has a different tag, from the
/// layout that declares it; see [`qns_record_digest`].
pub const SCHNORR_TAG: &str = "BIP0340/challenge";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    PubkeyNot32Bytes,
    SignatureNot64Bytes,
    PubkeyNotOnCurve,
    ROutOfRange,
    SOutOfRange,
    MessageNot32Bytes,
    PointAtInfinity,
    OddY,
    XMismatch,
}

impl Refusal {
    pub fn name(self) -> &'static str {
        match self {
            Refusal::PubkeyNot32Bytes => "pubkey_not_32_bytes",
            Refusal::SignatureNot64Bytes => "signature_not_64_bytes",
            Refusal::PubkeyNotOnCurve => "pubkey_not_on_curve",
            Refusal::ROutOfRange => "r_out_of_range",
            Refusal::SOutOfRange => "s_out_of_range",
            Refusal::MessageNot32Bytes => "message_not_32_bytes",
            Refusal::PointAtInfinity => "point_at_infinity",
            Refusal::OddY => "odd_y",
            Refusal::XMismatch => "x_mismatch",
        }
    }
}

/// BIP-340's `H_tag(m) = SHA256(SHA256(tag) || SHA256(tag) || m)`.
pub fn tagged_hash(tag: &str, message: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let ht = Sha256::digest(tag.as_bytes());
    let mut h = Sha256::new();
    h.update(ht);
    h.update(ht);
    h.update(message);
    h.finalize().into()
}

/// The digest a QNS record's signature covers: the tagged hash of the signed span, under the tag
/// the record's own layout declares. Two levels, and getting them the other way round refuses every
/// valid record: the curve signs a 32-byte message, and that message is this digest.
pub fn qns_record_digest(span: &[u8], sign_tag: &str) -> [u8; 32] {
    tagged_hash(sign_tag, span)
}

/// One BIP-340 signature over a 32-byte message.
pub fn verify_schnorr(pubkey: &[u8], signature: &[u8], message: &[u8]) -> Result<(), Refusal> {
    if pubkey.len() != 32 {
        return Err(Refusal::PubkeyNot32Bytes);
    }
    if signature.len() != 64 {
        return Err(Refusal::SignatureNot64Bytes);
    }
    let px = F::from_be_bytes(pubkey).ok_or(Refusal::PubkeyNotOnCurve)?;
    let pub_point = curve::lift_x(&px).ok_or(Refusal::PubkeyNotOnCurve)?;

    let r = field::limbs_be(&signature[..32]);
    let s = field::limbs_be(&signature[32..]);
    if !field::below_prime(&r) {
        return Err(Refusal::ROutOfRange);
    }
    if !field::below_order(&s) {
        return Err(Refusal::SOutOfRange);
    }
    // BIP-340 signs a 32-byte message, and so does the host verifier, which always hands the curve
    // 32 bytes. Refusing anything else here keeps a short buffer from being zero-padded into a
    // different digest.
    if message.len() != 32 {
        return Err(Refusal::MessageNot32Bytes);
    }

    let mut buf = [0u8; 96];
    buf[..32].copy_from_slice(&signature[..32]);
    buf[32..64].copy_from_slice(pubkey);
    buf[64..].copy_from_slice(message);
    let e_bytes = tagged_hash(SCHNORR_TAG, &buf);
    let e_limbs = field::limbs_be(&e_bytes);
    let e = field::reduce_order(&e_limbs);

    // The check is s·G == R + e·P with R.x == r and R even. Computing R as s·G - e·P keeps it to one
    // multiplication of the public key, which is what matters when this runs per navigation.
    let big_r = curve::mul_base(&s).add(&curve::mul(&e, &pub_point.neg()));
    let (rx, ry) = match big_r.to_affine() {
        Some(p) => p,
        None => return Err(Refusal::PointAtInfinity),
    };
    if ry.is_odd() {
        return Err(Refusal::OddY);
    }
    let want = F::from_be_bytes(&signature[..32]).ok_or(Refusal::ROutOfRange)?;
    if rx != want {
        return Err(Refusal::XMismatch);
    }
    Ok(())
}

/// The verdict for a record span, with the numbers a differential compares: the digest, the span
/// length and the rule name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanOutcome {
    pub ok: bool,
    pub why: &'static str,
    pub digest: [u8; 32],
    pub span_len: usize,
}

pub fn verify_record_span(
    span: &[u8],
    signature: &[u8],
    pubkey: &[u8],
    sign_tag: &str,
) -> SpanOutcome {
    let digest = qns_record_digest(span, sign_tag);
    let verdict = verify_schnorr(pubkey, signature, &digest);
    SpanOutcome {
        ok: verdict.is_ok(),
        why: match verdict {
            Ok(()) => "verified",
            Err(r) => r.name(),
        },
        digest,
        span_len: span.len(),
    }
}
