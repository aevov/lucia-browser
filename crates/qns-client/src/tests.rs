// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! What these rows grade.
//!
//! The record rows and the field rows take their expected values from outside this crate: the byte
//! layouts, the seventeen one-rule mutants and the `OK`/`ERR` strings follow from what the record
//! schemas state, and the curve constants and the BIP-340 signature are the published ones. The
//! trust rows take their expected values from the order the gateway's verifier checks in.
//!
//! Two places here compute something the crate also computes. The record builder writes a header by
//! hand rather than walking [`crate::layout`], which makes it a second opinion about the table. The
//! signing helper runs BIP-340's signing steps, which is the only way to put a genuine signature on
//! a record span; it is anchored to published data by the requirement that it reproduce BIP-340's
//! vector 0 byte for byte, so a `trusted` row is graded on a signature an independent implementation
//! also accepts rather than on this crate agreeing with itself.

use crate::codec::{self, err_line, ok_line};
use crate::curve;
use crate::field::{self, F};
use crate::layout::{self, Layout, RECORD_V1, RECORD_V2};
use crate::proxy::{self, Proxy, Target};
use crate::schnorr::{
    qns_record_digest, tagged_hash, verify_record_span, verify_schnorr, Refusal, SCHNORR_TAG,
};
use crate::trust::{self, ClassifyInput, Headers, State, Trust};
use std::io::Cursor;

const NAME: &str = "station.q";
const OWNER: &[u8] = b"cr8os";
const TTL: u32 = 300;
const TS: u32 = 1_795_737_600;
const SIGN_TAG: &str = "CR8QNSv1/record";

/// The 64 bytes the codec fixtures carry in the signature slot: a counting pattern, not a
/// signature. Those rows grade the walk over the bytes; the curve is graded against BIP-340.
const SIG_PATTERN: &str = "030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dc\
     e3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bc";

/// The v2 record's post-quantum commitment, as the v2 fixture set carries it.
const PQ_BIND: &str = "118d25ef6299c6f96dca857561ac35e12fd53085225e3b225b92f8d6b9b96394";

/// `good.bin` in v1 layout: target_kind `ipv4`, a four-byte target, 99 bytes.
const HEAD_V1: &str = "0101010009042c01000000c8086b054000";
/// The same record in v2 layout, whose header carries the commitment: 131 bytes.
const HEAD_V2: &str = "0201010009042c01000000c8086b054000";
const BODIES_V1: &str = "73746174696f6e2e710a0002636372386f73";

fn unhex(s: &str) -> Vec<u8> {
    hex::decode(s.replace(char::is_whitespace, "")).expect("a test literal is hex")
}

fn hexed(b: &[u8]) -> String {
    hex::encode(b)
}

fn good(v: u8) -> Vec<u8> {
    match v {
        1 => unhex(&format!("{HEAD_V1}{BODIES_V1}{SIG_PATTERN}")),
        _ => unhex(&format!("{HEAD_V2}{PQ_BIND}{BODIES_V1}{SIG_PATTERN}")),
    }
}

/* ── record construction, written from the schema rather than from layout.rs ────────── */

#[derive(Clone, Copy)]
struct Spec<'a> {
    version: u8,
    record_type: u8,
    target_kind: u8,
    flags: u8,
    name: &'a str,
    target: &'a [u8],
    owner: &'a [u8],
    sig: &'a [u8],
    ttl: u32,
    ts: u32,
    pq_bind: Option<&'a [u8; 32]>,
}

impl<'a> Spec<'a> {
    /// A `api` record for `station.q`, owned by `cr8os`, with a caller-chosen target and signature.
    fn new(name: &'a str, target_kind: u8, target: &'a [u8], sig: &'a [u8]) -> Spec<'a> {
        Spec {
            version: 1,
            record_type: 1,
            target_kind,
            flags: 0,
            name,
            target,
            owner: OWNER,
            sig,
            ttl: TTL,
            ts: TS,
            pq_bind: None,
        }
    }
}

/// The header the schema states -- version, record_type, target_kind, flags, name_len, target_len,
/// ttl, timestamp, owner_len, sig_len, then `pq_bind` for v2 -- followed by the four bodies.
fn build(s: &Spec<'_>) -> Vec<u8> {
    let mut out = vec![
        s.version,
        s.record_type,
        s.target_kind,
        s.flags,
        s.name.len() as u8,
        s.target.len() as u8,
    ];
    out.extend_from_slice(&s.ttl.to_le_bytes());
    out.extend_from_slice(&s.ts.to_le_bytes());
    out.push(s.owner.len() as u8);
    out.extend_from_slice(&(s.sig.len() as u16).to_le_bytes());
    if let Some(bind) = s.pq_bind {
        out.extend_from_slice(bind);
    }
    out.extend_from_slice(s.name.as_bytes());
    out.extend_from_slice(s.target);
    out.extend_from_slice(s.owner);
    out.extend_from_slice(s.sig);
    out
}

/// The record up to and including the `owner` body, with `sig_len` already stating a width, which is
/// the span a signature covers. `sig_len` sits at offset 15 in both layouts because `pq_bind`
/// follows it.
fn span_of(s: &Spec<'_>, sig_len: u16) -> Vec<u8> {
    let mut no_sig = *s;
    no_sig.sig = &[];
    let mut bytes = build(&no_sig);
    bytes[15..17].copy_from_slice(&sig_len.to_le_bytes());
    bytes
}

/// A record carrying a real BIP-340 signature over its own span: the span already declares
/// `sig_len = 64`, so the record is that span with the signature appended to it.
fn signed_record(s: Spec<'_>, key: &[u8; 32]) -> Vec<u8> {
    let span = span_of(&s, 64);
    let sig = sign_bip340(key, &qns_record_digest(&span, SIGN_TAG), &[0u8; 32]);
    let mut record = span;
    record.extend_from_slice(&sig);
    record
}

/* ── BIP-340 signing ───────────────────────────────────────────────────────────────── */

fn sk(v: u8) -> [u8; 32] {
    let mut b = [0u8; 32];
    b[31] = v;
    b
}

fn limbs_of(bytes: &[u8]) -> [u64; 4] {
    field::limbs_be(bytes)
}

fn mul512(a: &[u64; 4], b: &[u64; 4]) -> [u64; 8] {
    let mut t = [0u64; 8];
    for i in 0..4 {
        let mut carry = 0u128;
        for j in 0..4 {
            let x = a[i] as u128 * b[j] as u128 + t[i + j] as u128 + carry;
            t[i + j] = x as u64;
            carry = x >> 64;
        }
        t[i + 4] += carry as u64;
    }
    t
}

/// `x mod n` by shift-and-subtract. Slow on purpose: a reducer that mirrors long division is
/// checkable by reading, and it runs once per signature made here.
fn mod_n(x: &[u64; 8]) -> [u64; 4] {
    let n = field::N;
    let mut rem = [0u64; 5];
    for i in (0..512).rev() {
        rem[4] = (rem[4] << 1) | (rem[3] >> 63);
        rem[3] = (rem[3] << 1) | (rem[2] >> 63);
        rem[2] = (rem[2] << 1) | (rem[1] >> 63);
        rem[1] = (rem[1] << 1) | (rem[0] >> 63);
        rem[0] = (rem[0] << 1) | ((x[i / 64] >> (i % 64)) & 1);
        let mut over = rem[4] != 0;
        if !over {
            for k in (0..4).rev() {
                if rem[k] != n[k] {
                    over = rem[k] > n[k];
                    break;
                }
            }
        }
        if over {
            let mut borrow = 0u64;
            for k in 0..4 {
                let (d, b1) = rem[k].overflowing_sub(n[k]);
                let (d2, b2) = d.overflowing_sub(borrow);
                rem[k] = d2;
                borrow = (b1 as u64) + (b2 as u64);
            }
            rem[4] -= borrow;
        }
    }
    [rem[0], rem[1], rem[2], rem[3]]
}

fn add_mod_n(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        carry += a[i] as u128 + b[i] as u128;
        out[i] = carry as u64;
        carry >>= 64;
    }
    mod_n(&[out[0], out[1], out[2], out[3], carry as u64, 0, 0, 0])
}

fn neg_mod_n(a: &[u64; 4]) -> [u64; 4] {
    if a.iter().all(|l| *l == 0) {
        return [0; 4];
    }
    let n = field::N;
    let mut out = n;
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d, b1) = out[i].overflowing_sub(a[i]);
        let (d2, b2) = d.overflowing_sub(borrow);
        out[i] = d2;
        borrow = (b1 as u64) + (b2 as u64);
    }
    out
}

/// The x-only public key of a secret: BIP-340's encoding, which is what a trust anchor holds.
fn pub_x(sk_bytes: &[u8; 32]) -> [u8; 32] {
    curve::mul_base(&limbs_of(sk_bytes))
        .to_affine()
        .expect("a scalar below n has a point")
        .0
        .to_be_bytes()
}

/// BIP-340's signing steps, deterministic, with the auxiliary input the published vectors use.
fn sign_bip340(sk_bytes: &[u8; 32], msg: &[u8; 32], aux: &[u8; 32]) -> [u8; 64] {
    let d = limbs_of(sk_bytes);
    assert!(
        field::below_order(&d) && d != [0; 4],
        "a key sits in 1..n-1"
    );
    let point = curve::mul_base(&d).to_affine().expect("G has order n");
    let pk = point.0.to_be_bytes();

    let aux_hash = tagged_hash("BIP0340/aux", aux);
    let mut t = [0u8; 32];
    for i in 0..32 {
        t[i] = sk_bytes[i] ^ aux_hash[i];
    }
    let mut seed = [0u8; 96];
    seed[..32].copy_from_slice(&t);
    seed[32..64].copy_from_slice(&pk);
    seed[64..].copy_from_slice(msg);
    let k = field::reduce_order(&limbs_of(&tagged_hash("BIP0340/nonce", &seed)));
    assert!(k != [0; 4], "a zero nonce makes no signature");

    let big_r = curve::mul_base(&k)
        .to_affine()
        .expect("a nonce below n has a point");
    let rx = big_r.0.to_be_bytes();
    let k = if big_r.1.is_odd() { neg_mod_n(&k) } else { k };

    let mut buf = [0u8; 96];
    buf[..32].copy_from_slice(&rx);
    buf[32..64].copy_from_slice(&pk);
    buf[64..].copy_from_slice(msg);
    let e = field::reduce_order(&limbs_of(&tagged_hash(SCHNORR_TAG, &buf)));
    let s = add_mod_n(&k, &mod_n(&mul512(&e, &d)));

    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&rx);
    sig[32..].copy_from_slice(&field::limbs_to_bytes(&s));
    sig
}

/* ── layout ───────────────────────────────────────────────────────────────────────── */

/// The three sizes `Layout` adds up from its own table, against the arithmetic the schema files imply.
/// `specs/qns/record.v{1,2}.json` state the ceilings on the length fields rather than on the bodies:
/// `name_len` 63, `target_len` 32, `owner_len` 32, `sig_len` 4096, and for v2 only a `pq_bind` of
/// `len` 32 sitting after `sig_len`. So v1's header is 1+1+1+1+1+1+4+4+1+2 = 17, and the totals follow
/// as 17 + 63 + 32 + 32 + 4096 and 17 + 63 + 32 + 32 for the span the signature covers.
#[test]
fn derived_sizes_reproduce_the_schemas_numbers() {
    assert_eq!(RECORD_V1.name, "qns_record_v1");
    assert_eq!(RECORD_V2.name, "qns_record_v2");
    assert_eq!(
        (
            RECORD_V1.header_len,
            RECORD_V1.max_bytes,
            RECORD_V1.signed_max
        ),
        (17, 4240, 144)
    );
    assert_eq!(
        (
            RECORD_V2.header_len,
            RECORD_V2.max_bytes,
            RECORD_V2.signed_max
        ),
        (49, 4272, 176)
    );
    assert_eq!(RECORD_V1.sign_tag, SIGN_TAG);
    assert_eq!(
        RECORD_V2.sign_tag, RECORD_V1.sign_tag,
        "the tag names a hash domain, not a record version"
    );
    assert_eq!(RECORD_V1.signature_len, 64);
    assert_eq!(RECORD_V2.signature_len, RECORD_V1.signature_len);
    assert_eq!(
        layout::RECORD_LAYOUTS
            .iter()
            .map(|l| l.name)
            .collect::<Vec<_>>(),
        vec!["qns_record_v1", "qns_record_v2"]
    );
    // The body ceilings are not separate facts in the table: each one restates its length field's
    // maximum, which is the only place the schema states it.
    for l in layout::RECORD_LAYOUTS {
        for (body, declared) in [
            ("name", "name_len"),
            ("target", "target_len"),
            ("owner", "owner_len"),
            ("sig", "sig_len"),
        ] {
            let b = l.fields[l.field(body).unwrap()];
            let d = l.fields[l.field(declared).unwrap()];
            assert_eq!(
                b.size, d.size,
                "{}: {} is capped by {}",
                l.name, body, declared
            );
            assert_eq!(
                b.length_of as usize,
                l.field(declared).unwrap(),
                "{body} reads {declared}"
            );
        }
    }
}

#[test]
fn header_offsets_are_contiguous_and_the_unsigned_body_is_last() {
    for l in layout::RECORD_LAYOUTS {
        let mut at = 0usize;
        for f in l.fields.iter().filter(|f| f.in_header) {
            assert_eq!(f.offset as usize, at, "{}: {} sits at {at}", l.name, f.id);
            at += match f.kind {
                layout::Kind::U8 => 1,
                layout::Kind::U16 => 2,
                layout::Kind::U32 => 4,
                layout::Kind::U64 => 8,
                layout::Kind::Fixed => f.size as usize,
                layout::Kind::Bytes => 0,
            };
        }
        assert_eq!(
            at, l.header_len,
            "{}: the header walk reaches header_len",
            l.name
        );
        let version = l.fields[l.field("version").unwrap()];
        assert_eq!(
            version.must_equal,
            Some(if l.name == "qns_record_v1" { 1 } else { 2 })
        );
        let last = l.fields.last().expect("a layout has fields");
        assert_eq!(
            (last.id, last.signed, last.in_header),
            ("sig", false, false),
            "the span is one prefix because the unsigned body is last"
        );
        for f in l.fields.iter().filter(|f| !f.in_header) {
            assert!(f.length_of >= 0, "{}: {} carries its length", l.name, f.id);
        }
    }
    assert_eq!(
        RECORD_V2.fields[RECORD_V2.field("pq_bind").unwrap()].offset,
        17
    );
    assert_eq!(RECORD_V1.field("pq_bind"), None);
    assert_eq!(layout::TARGET_KINDS.len(), 5);
    assert_eq!(layout::RECORD_TYPES.len(), 5);
}

#[test]
fn enum_names_come_from_the_table() {
    let f = RECORD_V1.field("target_kind").unwrap();
    let names: Vec<&str> = (0..6u64)
        .map(|v| RECORD_V1.enum_name(f, v).unwrap_or("-"))
        .collect();
    assert_eq!(names, vec!["none", "ipv4", "cip", "qik", "gateway", "-"]);
    assert_eq!(
        RECORD_V1.enum_name(RECORD_V1.field("ttl").unwrap(), 1),
        None
    );
    let r = RECORD_V1.field("record_type").unwrap();
    assert_eq!(RECORD_V1.enum_name(r, 4), Some("redirect"));
}

/* ── codec ────────────────────────────────────────────────────────────────────────── */

#[test]
fn accepted_records_print_the_reference_line() {
    let v1 = good(1);
    let d = codec::decode(&RECORD_V1, &v1).expect("the v1 record decodes");
    assert_eq!(
        ok_line(&RECORD_V1, &d),
        format!("OK qns_record_v1 99 version=1;record_type=1;target_kind=1;flags=0;name_len=9;target_len=4;ttl={TTL};timestamp={TS};owner_len=5;sig_len=64;name={};target=0a000263;owner=6372386f73;sig={SIG_PATTERN}", hexed(NAME.as_bytes()))
    );
    let v2 = good(2);
    let d2 = codec::decode(&RECORD_V2, &v2).expect("the v2 record decodes");
    assert_eq!(
        ok_line(&RECORD_V2, &d2),
        format!("OK qns_record_v2 131 version=2;record_type=1;target_kind=1;flags=0;name_len=9;target_len=4;ttl={TTL};timestamp={TS};owner_len=5;sig_len=64;pq_bind={PQ_BIND};name={};target=0a000263;owner=6372386f73;sig={SIG_PATTERN}", hexed(NAME.as_bytes()))
    );
}

#[test]
fn the_built_record_is_the_fixture_record() {
    let bind = [0x11; 32];
    let ipv4 = [0x0a, 0x00, 0x02, 0x63];
    let sig = unhex(SIG_PATTERN);
    let v1 = Spec::new(NAME, 1, &ipv4, &sig);
    assert_eq!(
        hexed(&build(&v1)),
        format!("{HEAD_V1}{BODIES_V1}{SIG_PATTERN}")
    );
    let mut v2 = v1;
    v2.version = 2;
    v2.pq_bind = Some(&bind);
    assert_eq!(
        hexed(&build(&v2)),
        format!(
            "0201010009042c01000000c8086b054000{}{BODIES_V1}{SIG_PATTERN}",
            hexed(&bind)
        )
    );
    assert_eq!(build(&v2).len() - build(&v1).len(), 32);
}

#[test]
fn every_target_kind_reads_at_its_own_width() {
    let sig = unhex(SIG_PATTERN);
    let bind = [0x11u8; 32];
    let cases: [(u8, usize, usize); 5] = [
        (0, 0, 95),
        (1, 4, 99),
        (2, 32, 127),
        (3, 32, 127),
        (4, 32, 127),
    ];
    for (kind, width, len_v1) in cases {
        let target = vec![0xa5u8; width];
        let v1 = Spec::new(NAME, kind, &target, &sig);
        let bytes = build(&v1);
        assert_eq!(bytes.len(), len_v1, "v1 target_kind {kind}");
        let d = codec::decode(&RECORD_V1, &bytes)
            .unwrap_or_else(|f| panic!("v1 target_kind {kind}: {}", err_line(&RECORD_V1, &f)));
        assert_eq!(d.value(&RECORD_V1, "target_len"), Some(width as u64));
        assert_eq!(d.bytes(&RECORD_V1, "target"), Some(&target[..]));
        let mut v2 = v1;
        v2.version = 2;
        v2.pq_bind = Some(&bind);
        let b2 = build(&v2);
        assert_eq!(b2.len(), len_v1 + 32, "v2 target_kind {kind}");
        let d2 = codec::decode(&RECORD_V2, &b2).expect("the same record in v2 layout");
        assert_eq!(d2.bytes(&RECORD_V2, "name"), Some(NAME.as_bytes()));
        assert_eq!(d2.bytes(&RECORD_V2, "pq_bind"), Some(&bind[..]));
        assert_eq!(d2.value(&RECORD_V2, "ttl"), Some(TTL as u64));
        assert_eq!(d2.value(&RECORD_V2, "timestamp"), Some(TS as u64));
    }
}

#[test]
fn signed_span_excludes_the_signature_body() {
    let v1 = good(1);
    let d = codec::decode(&RECORD_V1, &v1).unwrap();
    assert_eq!(d.signed_span().len(), 17 + 9 + 4 + 5);
    assert_eq!(d.signed_span(), &v1[..35]);
    assert_eq!(d.total, 99);
    let v2 = good(2);
    let d2 = codec::decode(&RECORD_V2, &v2).unwrap();
    assert_eq!(d2.signed_span().len(), 49 + 9 + 4 + 5);
    assert_eq!(d2.signed_span(), &v2[..67]);
    let bind = unhex(PQ_BIND);
    assert_eq!(
        &d2.signed_span()[17..49],
        &bind[..],
        "the commitment sits in the header"
    );
    assert_eq!(
        &d2.signed_span()[49..],
        &v1[17..35],
        "and the bodies follow it unchanged"
    );
    assert_eq!(d.bytes(&RECORD_V1, "sig").unwrap().len(), 64);
}

/// One header or body edit, stated as the label a failure prints, the mutation itself, and the codec
/// rule it is cut to trip.
type Mutant = (&'static str, fn(&mut Vec<u8>, &Layout), &'static str);

/// The seventeen single-rule mutants, stated as the one edit each makes. Each count of removed
/// bytes is the same for both layouts because only the header differs, so one table grades both.
#[test]
fn each_mutant_trips_the_rule_it_was_cut_for() {
    let rows: Vec<Mutant> = vec![
        (
            "version",
            |b, l| b[0] = if l.name == "qns_record_v1" { 2 } else { 3 },
            "must_equal version",
        ),
        ("flags", |b, _| b[3] = 1, "must_equal flags"),
        ("record_type", |b, _| b[1] = 5, "enum_range record_type"),
        ("target_kind", |b, _| b[2] = 5, "enum_range target_kind"),
        ("name_len", |b, _| b[4] = 64, "length_max name_len"),
        ("name_len zero", |b, _| b[4] = 0, "length_min name_len"),
        ("target_len", |b, _| b[5] = 33, "length_max target_len"),
        ("target_len zero", |b, _| b[5] = 0, "must_match target_len"),
        ("owner_len", |b, _| b[14] = 33, "length_max owner_len"),
        (
            "sig_len",
            |b, _| {
                b[15] = 1;
                b[16] = 16;
            },
            "length_max sig_len",
        ),
        (
            "name body",
            |b, _| {
                let keep = b.len() - 74;
                b.truncate(keep);
            },
            "body_truncated name",
        ),
        (
            "name charset",
            |b, l| b[l.header_len] = b'S',
            "charset name",
        ),
        (
            "target body",
            |b, _| {
                let keep = b.len() - 70;
                b.truncate(keep);
            },
            "body_truncated target",
        ),
        (
            "owner body",
            |b, _| {
                let keep = b.len() - 65;
                b.truncate(keep);
            },
            "body_truncated owner",
        ),
        (
            "sig body",
            |b, _| {
                b.pop();
            },
            "body_truncated sig",
        ),
        (
            "header",
            |b, _| {
                let keep = b.len() - 83;
                b.truncate(keep);
            },
            "header_truncated -",
        ),
        ("trailing", |b, _| b.push(0x21), "trailing_bytes -"),
    ];
    assert_eq!(rows.len(), 17);
    for (l, version) in [(&RECORD_V1, 1u8), (&RECORD_V2, 2)] {
        for (label, edit, want) in rows.iter() {
            let mut bytes = good(version);
            let whole = bytes.len();
            edit(&mut bytes, l);
            let line = match codec::decode(l, &bytes) {
                Ok(d) => ok_line(l, &d),
                Err(f) => err_line(l, &f),
            };
            assert_eq!(
                line,
                format!("ERR {} {want}", l.name),
                "{label} in {}",
                l.name
            );
            if *label != "trailing" {
                assert!(bytes.len() <= whole, "{label} only cuts or edits in place");
            }
        }
    }
}

#[test]
fn version_bytes_pick_the_table_and_a_third_version_is_refused() {
    let v1 = good(1);
    let v2 = good(2);
    assert_eq!(codec::decode_any(&v1).unwrap().1.name, "qns_record_v1");
    assert_eq!(codec::decode_any(&v2).unwrap().1.name, "qns_record_v2");
    assert_eq!(
        err_line(&RECORD_V1, &codec::decode(&RECORD_V1, &v2).unwrap_err()),
        "ERR qns_record_v1 must_equal version"
    );
    assert_eq!(
        err_line(&RECORD_V2, &codec::decode(&RECORD_V2, &v1).unwrap_err()),
        "ERR qns_record_v2 must_equal version"
    );
    let mut v3 = v2.clone();
    v3[0] = 3;
    let (l, f) = codec::decode_any(&v3).expect_err("version 3 is not a layout this crate carries");
    assert_eq!(err_line(l, &f), "ERR qns_record_v1 must_equal version");
    assert_eq!(f.err, codec::Error::MustEqual);
    assert_eq!(f.field_name(l), "version");
    assert_eq!(
        codec::decode_any(&[]).unwrap_err().1.err,
        codec::Error::BadInput
    );
    assert_eq!(codec::decode_any(&[]).unwrap_err().1.field, codec::NO_FIELD);
}

#[test]
fn a_v2_record_is_not_read_at_v1_positions() {
    let v2 = good(2);
    assert!(codec::decode(&RECORD_V1, &v2).is_err());
    let d = codec::decode(&RECORD_V2, &v2).unwrap();
    assert_eq!(d.bytes(&RECORD_V2, "pq_bind"), Some(&unhex(PQ_BIND)[..]));
    assert_eq!(d.bytes(&RECORD_V2, "name"), Some(NAME.as_bytes()));
    let taken = &v2[17..26];
    assert_ne!(
        taken,
        NAME.as_bytes(),
        "reading the commitment as the name is the mis-parse this prevents"
    );
}

#[test]
fn refusal_names_are_the_vocabulary_the_gateway_prints() {
    let all = [
        codec::Error::HeaderTruncated,
        codec::Error::MustEqual,
        codec::Error::EnumRange,
        codec::Error::LengthMax,
        codec::Error::LengthMin,
        codec::Error::MustMatch,
        codec::Error::BodyTruncated,
        codec::Error::TrailingBytes,
        codec::Error::Charset,
        codec::Error::BadInput,
    ];
    assert_eq!(
        all.iter().map(|e| e.name()).collect::<Vec<_>>(),
        vec![
            "header_truncated",
            "must_equal",
            "enum_range",
            "length_max",
            "length_min",
            "must_match",
            "body_truncated",
            "trailing_bytes",
            "charset",
            "bad_input"
        ]
    );
}

/* ── field and curve ──────────────────────────────────────────────────────────────── */

/// p - 2, read from the published prime: the answer to (p-1) + (p-1).
const P_MINUS_2: [u64; 4] =
    field::from_hex_be("fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2d");
/// 2^256 mod p, the number a carry out of the top limb is worth.
const TWO_P256_MOD_P: [u64; 4] = [0x1_0000_03d1, 0, 0, 0];

#[test]
fn addition_folds_the_carry_out_of_the_top_limb() {
    let m1 = F::one().neg();
    assert_eq!(m1.add(&m1).0, P_MINUS_2, "-1 + -1 = -2");
    assert_eq!(m1.add(&F::from_u64(3)).0, [2, 0, 0, 0], "-1 + 3 = 2");
    assert_eq!(m1.add(&F::one()).0, [0; 4], "-1 + 1 = 0");
    assert_eq!(m1.sub(&F::one()).0, P_MINUS_2, "-1 - 1 = -2");
    let two128 = F([0, 0, 1, 0]);
    assert_eq!(
        two128.mul(&two128).0,
        TWO_P256_MOD_P,
        "2^256 mod p = 2^32 + 977"
    );
    assert_eq!(m1.mul(&F::from_u64(2)).0, P_MINUS_2, "-2 as a product");
    assert_eq!(m1.mul(&m1).0, [1, 0, 0, 0], "(-1)^2 = 1");
    assert_eq!(F::from_u64(0).0, [0; 4]);
    assert!(m1.to_be_bytes()[0] == 0xff);
    for v in [1u64, 2, 3, 7, 65535, 1 << 40] {
        let a = F::from_u64(v);
        assert_eq!(a.add(&a).sub(&a), a, "{v} + {v} - {v}");
        let inv = a.invert().expect("non-zero");
        assert_eq!(a.mul(&inv), F::one(), "{v} . 1/{v}");
    }
    let r = F::from_u64(11).pow(&[3; 4]);
    assert_eq!(r.mul(&r), F::from_u64(11).pow(&[6; 4]), "(11^3)^2 = 11^6");
}

#[test]
fn square_root_only_returns_a_root_that_squares_back() {
    let x = F::from_u64(5);
    let xx = x.mul(&x);
    let r = xx.sqrt().expect("a square has a root");
    assert_eq!(r.mul(&r), xx);
    assert!(
        r == x || r == x.neg(),
        "a root is one of the two, not the smaller one"
    );
    assert_eq!(r.neg().mul(&r.neg()), xx, "the other root squares back too");
    assert!(F::zero().invert().is_none(), "zero has no inverse");
    assert!(F::zero().sqrt().map(|s| s.is_zero()).unwrap_or(true));
    assert!(!F::from_u64(2).is_odd());
    assert!(F::from_u64(3).is_odd());
    assert!(F::one().neg().sub(&F::one()).is_odd(), "p - 2 is odd");
    let bytes = x.to_be_bytes();
    assert_eq!(F::from_be_bytes(&bytes), Some(x));
    assert_eq!(
        F::from_be_bytes(&[0xffu8; 32]),
        None,
        "2^256-1 is not below p"
    );
    assert_eq!(
        F::from_be_bytes(&bytes[..31]),
        None,
        "a short read is not an element"
    );
}

#[test]
fn the_generator_is_on_the_curve_and_has_order_n() {
    let g = curve::G;
    let lhs = g.y.mul(&g.y);
    let rhs = g.x.mul(&g.x).mul(&g.x).add(&field::CURVE_B);
    assert_eq!(lhs, rhs, "y^2 = x^3 + 7 at G");
    assert!(!g.is_infinity());
    assert!(curve::mul_base(&field::N).is_infinity(), "n.G is infinity");
    let nm1 = curve::mul_base(&neg_mod_n(&[1, 0, 0, 0]));
    let (ax, ay) = nm1.to_affine().expect("(n-1).G is not infinity");
    assert_eq!((ax, ay), (g.x, g.y.neg()), "(n-1).G = -G");
    let lifted = curve::lift_x(&g.x).expect("G.x lifts");
    let aff = lifted
        .to_affine()
        .map(|(x, y)| (x.to_be_bytes(), y.to_be_bytes()));
    assert_eq!(aff, Some((g.x.to_be_bytes(), g.y.to_be_bytes())));
    assert!(!lifted.y.is_odd(), "lift_x returns the point with even y");
}

#[test]
fn the_windowed_multiplication_matches_a_double_and_add_loop() {
    for k in [[0xdead_beefu64, 0, 0, 0], [0, 0, 1, 0], [7, 9, 11, 13]] {
        let windowed = curve::mul_base(&k).to_affine();
        let mut naive = curve::Point::infinity();
        for i in (0..256).rev() {
            naive = naive.double();
            if (k[i / 64] >> (i % 64)) & 1 == 1 {
                naive = naive.add(&curve::G);
            }
        }
        assert_eq!(windowed, naive.to_affine(), "windowed mul agrees at {k:?}");
    }
    assert!(curve::mul_base(&[0; 4]).is_infinity());
    assert!(curve::mul(&[1; 4], &curve::Point::infinity()).is_infinity());
}

#[test]
fn lift_x_refuses_an_x_with_no_point_above_it() {
    let mut first = None;
    for v in 1u64..4096 {
        let x = F::from_u64(v);
        if x.sqr().mul(&x).add(&field::CURVE_B).sqrt().is_none() {
            first = Some(x);
            break;
        }
    }
    let x = first.expect("most x values have no point above them");
    assert!(curve::lift_x(&x).is_none());
}

/* ── BIP-340 ──────────────────────────────────────────────────────────────────────── */

/// BIP-340's vector 0, published by the spec's own test-vector file.
const V0_PUBKEY: &str = "f9308a019258c31049344f85f89d5229b531c845836f99b08601f113bce036f9";
const V0_SIG: &str = "e907831f80848d1069a5371b402410364bdf1c5f8307b0084c55f1ce2dca8215\
     25f66a4a85ea8b71e482a74f382d2ce5ebeee8fdb2172f477df4900d310536c0";
const P_HEX: &str = "fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f";

#[test]
fn bip340_vector_0_verifies_and_the_signer_reproduces_it() {
    let msg = [0u8; 32];
    let pk = unhex(V0_PUBKEY);
    let sig = unhex(V0_SIG);
    verify_schnorr(&pk, &sig, &msg).expect("the published vector verifies");
    assert_eq!(hexed(&pub_x(&sk(3))), V0_PUBKEY, "3.G has the published x");
    assert_eq!(
        hexed(&sign_bip340(&sk(3), &msg, &[0u8; 32])),
        hexed(&sig),
        "the signing steps reproduce the published signature"
    );
    // A different auxiliary input tweaks the secret before the nonce is derived, so the nonce, the
    // `r` half and the whole signature move. Only the zero-aux run is the published vector.
    assert_ne!(
        hexed(&sign_bip340(&sk(3), &msg, &[7u8; 32])),
        hexed(&sig),
        "a non-zero aux must change the signature"
    );
    verify_schnorr(&pk, &sign_bip340(&sk(3), &msg, &[7u8; 32]), &msg)
        .expect("and the altered one must still verify");
}

/// A case's print label, then the pubkey, signature and message bytes, then the refusal the verifier
/// is expected to name.
type RefusalCase = (String, Vec<u8>, Vec<u8>, Vec<u8>, Refusal);

#[test]
fn bip340_refusals_name_the_rule_they_hit() {
    let msg = [0u8; 32];
    let pk = unhex(V0_PUBKEY);
    let sig = unhex(V0_SIG);
    let mut r_at_p = sig.clone();
    r_at_p[..32].copy_from_slice(&unhex(P_HEX));
    let mut s_at_n = sig.clone();
    s_at_n[32..].copy_from_slice(&field::limbs_to_bytes(&field::N));
    let cases: Vec<RefusalCase> = vec![
        (
            "short pubkey".into(),
            pk[..31].to_vec(),
            sig.clone(),
            msg.to_vec(),
            Refusal::PubkeyNot32Bytes,
        ),
        (
            "short signature".into(),
            pk.clone(),
            sig[..63].to_vec(),
            msg.to_vec(),
            Refusal::SignatureNot64Bytes,
        ),
        (
            "short message".into(),
            pk.clone(),
            sig.clone(),
            msg[..31].to_vec(),
            Refusal::MessageNot32Bytes,
        ),
        (
            "r at p".into(),
            pk.clone(),
            r_at_p,
            msg.to_vec(),
            Refusal::ROutOfRange,
        ),
        (
            "s at n".into(),
            pk.clone(),
            s_at_n,
            msg.to_vec(),
            Refusal::SOutOfRange,
        ),
        (
            "pubkey at p".into(),
            unhex(P_HEX),
            sig.clone(),
            msg.to_vec(),
            Refusal::PubkeyNotOnCurve,
        ),
    ];
    for (label, p, s, m, want) in cases {
        let got = verify_schnorr(&p, &s, &m).expect_err(&label);
        assert_eq!(got, want, "{label}: {}", got.name());
    }
    for (label, p, s, m) in [
        (
            "flipped s",
            pk.clone(),
            {
                let mut s = sig.clone();
                s[63] ^= 1;
                s
            },
            msg.to_vec(),
        ),
        (
            "flipped r",
            pk.clone(),
            {
                let mut s = sig.clone();
                s[31] ^= 1;
                s
            },
            msg.to_vec(),
        ),
        ("changed message", pk.clone(), sig.clone(), {
            let mut m = msg.to_vec();
            m[0] = 1;
            m
        }),
        (
            "other key",
            unhex(&hexed(&pub_x(&sk(5)))),
            sig.clone(),
            msg.to_vec(),
        ),
    ] {
        let out = verify_schnorr(&p, &s, &m);
        assert!(out.is_err(), "{label} verifies");
        let why = out.unwrap_err();
        assert!(
            matches!(
                why,
                Refusal::XMismatch | Refusal::OddY | Refusal::PointAtInfinity
            ),
            "{label}: {}",
            why.name()
        );
    }
}

#[test]
fn record_digest_is_the_tagged_hash_of_the_span() {
    let span = unhex(HEAD_V1);
    let d = qns_record_digest(&span, SIGN_TAG);
    assert_eq!(hexed(&d), hexed(&tagged_hash(SIGN_TAG, &span)));
    let ht = crate::digest(SIGN_TAG.as_bytes());
    let mut joined = Vec::new();
    joined.extend_from_slice(&ht);
    joined.extend_from_slice(&ht);
    joined.extend_from_slice(&span);
    assert_eq!(
        hexed(&d),
        crate::digest_hex(&joined),
        "H(H(tag) || H(tag) || m)"
    );
    assert_ne!(
        hexed(&d),
        hexed(&tagged_hash("CR8QNSv1/records", &span)),
        "a different tag is a different domain"
    );
    assert_eq!(
        crate::digest_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

#[test]
fn a_record_span_verifies_under_the_key_that_signed_it() {
    let content = b"index".to_vec();
    let target = crate::digest(&content);
    let spec = Spec::new(NAME, 2, &target, &[]);
    let record = signed_record(spec, &sk(3));
    let d = codec::decode(&RECORD_V1, &record).unwrap();
    let out = verify_record_span(
        d.signed_span(),
        d.bytes(&RECORD_V1, "sig").unwrap(),
        &pub_x(&sk(3)),
        SIGN_TAG,
    );
    assert!(out.ok, "{}", out.why);
    assert_eq!(out.why, "verified");
    assert_eq!(out.span_len, 17 + NAME.len() + 32 + OWNER.len());
    assert_eq!(out.digest, qns_record_digest(d.signed_span(), SIGN_TAG));
    let other = verify_record_span(
        d.signed_span(),
        d.bytes(&RECORD_V1, "sig").unwrap(),
        &pub_x(&sk(5)),
        SIGN_TAG,
    );
    assert!(!other.ok);
    assert_eq!(
        d.value(&RECORD_V1, "target_kind")
            .and_then(|v| RECORD_V1.enum_name(RECORD_V1.field("target_kind").unwrap(), v)),
        Some("cip")
    );
}

#[test]
fn a_record_signed_and_read_through_the_layout_list() {
    let content = b"body".to_vec();
    let bind = [7u8; 32];
    let target = crate::digest(&content);
    let mut spec = Spec::new(NAME, 2, &target, &[]);
    spec.version = 2;
    spec.pq_bind = Some(&bind);
    let record = signed_record(spec, &sk(3));
    let (d, l) = codec::decode_any(&record).unwrap();
    assert_eq!(l.name, "qns_record_v2");
    assert_eq!(d.bytes(l, "name"), Some(NAME.as_bytes()));
    assert_eq!(d.bytes(l, "pq_bind"), Some(&bind[..]));
    let out = verify_record_span(
        d.signed_span(),
        d.bytes(l, "sig").unwrap(),
        &pub_x(&sk(3)),
        l.sign_tag,
    );
    assert!(out.ok, "{}", out.why);
    assert_eq!(out.span_len, l.header_len + NAME.len() + 32 + OWNER.len());
}

/* ── trust ────────────────────────────────────────────────────────────────────────── */

fn graded(
    bytes: &[u8],
    pairs: &[(&str, String)],
    anchors: &Trust,
    now: u64,
    name: Option<&str>,
) -> trust::Verdict {
    let headers = Headers::from_pairs(pairs.iter().map(|(k, v)| (*k, v.clone())));
    trust::classify(&ClassifyInput {
        bytes,
        headers: &headers,
        trust: anchors,
        now,
        name,
    })
}

fn with_record(base: &[(&'static str, String)], record: &[u8]) -> Vec<(&'static str, String)> {
    let mut pairs = base.to_vec();
    pairs.push((trust::RECORD_HEADER, hexed(record)));
    pairs
}

fn now_in_window() -> u64 {
    TS as u64 + 100
}

#[test]
fn grades_without_a_record_are_the_two_ceilings_and_two_defects() {
    let bytes = b"index".to_vec();
    let digest = crate::digest_hex(&bytes);
    let empty = Trust::empty();
    let pinned = Trust::from_keys(vec![pub_x(&sk(3))]);

    let v = graded(&bytes, &[], &empty, 0, None);
    assert_eq!(v.state, State::Unsigned);
    assert_eq!(v.got, digest);
    assert_eq!(v.claimed, None);
    assert!(!v.state.is_defect(), "no digest header is an absent claim");

    let v = graded(&bytes, &[("x-cr8-digest", digest.clone())], &empty, 0, None);
    assert_eq!(v.state, State::Digest);
    assert_eq!(v.why, Some("no_trust_anchor"));
    assert!(!v.state.is_defect());

    let v = graded(&bytes, &[("X-CR8-Digest", digest.clone())], &empty, 0, None);
    assert_eq!(
        v.state,
        State::Digest,
        "header names match case-insensitively"
    );

    let v = graded(
        &bytes,
        &[("x-cr8-digest", "zz".to_string())],
        &empty,
        0,
        None,
    );
    assert_eq!(v.state, State::Malformed);
    assert!(v.state.is_defect());

    let v = graded(
        &bytes,
        &[("x-cr8-digest", crate::digest_hex(b"other"))],
        &empty,
        0,
        None,
    );
    assert_eq!(v.state, State::Mismatch);
    assert_eq!(
        v.claimed.as_deref(),
        Some(crate::digest_hex(b"other").as_str())
    );
    assert!(v.state.is_defect());

    let v = graded(&bytes, &[("x-cr8-digest", digest)], &pinned, 0, None);
    assert_eq!(v.state, State::Digest);
    assert_eq!(v.why, Some("no_content_record"));
}

#[test]
fn a_signed_record_is_trusted_and_names_the_key_that_signed_it() {
    let content = b"index".to_vec();
    let target = crate::digest(&content);
    let record = signed_record(Spec::new(NAME, 2, &target, &[]), &sk(3));
    let base = vec![("x-cr8-digest", crate::digest_hex(&content))];
    let v = graded(
        &content,
        &with_record(&base, &record),
        &Trust::from_keys(vec![pub_x(&sk(3))]),
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(v.state, State::Trusted, "{:?} {:?}", v.state, v.detail);
    let r = v
        .record
        .as_ref()
        .expect("a trusted grade carries the record");
    assert_eq!(r.layout, Some("qns_record_v1"));
    assert_eq!(r.name.as_deref(), Some(NAME));
    assert_eq!(r.target_kind, Some("cip"));
    assert_eq!(
        r.target.as_deref(),
        Some(crate::digest_hex(&content).as_str())
    );
    assert_eq!(r.owner.as_deref(), Some(hexed(OWNER).as_str()));
    assert_eq!(r.ttl, Some(TTL));
    assert_eq!(r.timestamp, Some(TS as u64));
    assert_eq!(r.sig_len, Some(64));
    assert_eq!(r.key.as_deref(), Some(V0_PUBKEY));
    assert_eq!(r.pq_bind, None, "v1 declares no commitment");
    assert!(
        !r.owner_matches,
        "the owner body is cr8os, not the signing key"
    );
    assert_eq!(v.why, Some("trusted"));
}

#[test]
fn a_v2_record_reports_its_commitment_and_still_verifies() {
    let content = b"index".to_vec();
    let bind = [0x9eu8; 32];
    let target = crate::digest(&content);
    let mut spec = Spec::new(NAME, 2, &target, &[]);
    spec.version = 2;
    spec.pq_bind = Some(&bind);
    let record = signed_record(spec, &sk(3));
    let base = vec![("x-cr8-digest", crate::digest_hex(&content))];
    let v = graded(
        &content,
        &with_record(&base, &record),
        &Trust::from_keys(vec![pub_x(&sk(3))]),
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(v.state, State::Trusted);
    let r = v.record.unwrap();
    assert_eq!(r.layout, Some("qns_record_v2"));
    assert_eq!(r.pq_bind.as_deref(), Some(hexed(&bind).as_str()));
}

#[test]
fn an_owner_that_is_the_pinned_key_is_reported_as_matching() {
    let content = b"index".to_vec();
    let key = pub_x(&sk(3));
    let target = crate::digest(&content);
    let mut spec = Spec::new(NAME, 2, &target, &[]);
    spec.owner = &key;
    let record = signed_record(spec, &sk(3));
    let base = vec![("x-cr8-digest", crate::digest_hex(&content))];
    let v = graded(
        &content,
        &with_record(&base, &record),
        &Trust::from_keys(vec![key]),
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(v.state, State::Trusted);
    let r = v.record.unwrap();
    assert!(r.owner_matches);
    assert_eq!(r.owner.as_deref(), Some(V0_PUBKEY));
}

#[test]
fn every_named_defect_fires_on_the_bytes_that_cause_it() {
    let content = b"index".to_vec();
    let digest_hex = crate::digest_hex(&content);
    let key3 = pub_x(&sk(3));
    let anchors = Trust::from_keys(vec![key3]);
    let target = crate::digest(&content);
    let good_rec = signed_record(Spec::new(NAME, 2, &target, &[]), &sk(3));
    let base = vec![("x-cr8-digest", digest_hex.clone())];

    let mut raw = base.clone();
    raw.push((trust::RECORD_HEADER, "not hex".to_string()));
    let v = graded(&content, &raw, &anchors, now_in_window(), Some(NAME));
    assert_eq!(v.state, State::RecordNotHex);
    let v = graded(
        &content,
        &[
            ("x-cr8-digest", digest_hex.clone()),
            ("x-cr8-record", String::new()),
        ],
        &anchors,
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(
        v.state,
        State::RecordNotHex,
        "an empty record header is the same finding"
    );
    let v = graded(
        &content,
        &with_record(&base, &[1, 2, 3]),
        &anchors,
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(
        v.state,
        State::RecordBad,
        "hex that is too short for a header is the next finding"
    );
    assert_eq!(v.detail.as_deref(), Some("header_truncated:qns_record_v1"));

    let mut bad_version = good_rec.clone();
    bad_version[0] = 3;
    let v = graded(
        &content,
        &with_record(&base, &bad_version),
        &anchors,
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(v.state, State::RecordBad);
    assert_eq!(v.detail.as_deref(), Some("must_equal:qns_record_v1"));
    assert_eq!(
        v.record.as_ref().unwrap().layout,
        None,
        "no layout accepted the bytes"
    );
    assert_eq!(v.record.as_ref().unwrap().sig_len, None);

    let v = graded(
        &content,
        &with_record(&base, &good_rec),
        &anchors,
        TS as u64 - 3,
        Some(NAME),
    );
    assert_eq!(v.state, State::TimestampAhead);
    assert_eq!(v.record.as_ref().unwrap().timestamp, Some(TS as u64));

    let v = graded(
        &content,
        &with_record(&base, &good_rec),
        &anchors,
        TS as u64 + TTL as u64,
        Some(NAME),
    );
    assert_eq!(v.state, State::Expired);
    let v = graded(
        &content,
        &with_record(&base, &good_rec),
        &anchors,
        TS as u64 + TTL as u64 - 1,
        Some(NAME),
    );
    assert_eq!(
        v.state,
        State::Trusted,
        "the last second of a ttl is still fresh"
    );
    let v = graded(
        &content,
        &with_record(&base, &good_rec),
        &anchors,
        TS as u64 - 2,
        Some(NAME),
    );
    assert_eq!(v.state, State::Trusted, "the clock slack is two seconds");

    let ipv4 = [10u8, 0, 2, 99];
    let not_cip = signed_record(Spec::new(NAME, 1, &ipv4, &[]), &sk(3));
    let v = graded(
        &content,
        &with_record(&base, &not_cip),
        &anchors,
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(v.state, State::NotCip);
    assert_eq!(v.record.as_ref().unwrap().target_kind, Some("ipv4"));
    assert_eq!(
        v.record.as_ref().unwrap().target.as_deref(),
        Some("0a000263")
    );

    let v = graded(
        &content,
        &with_record(&base, &good_rec),
        &anchors,
        now_in_window(),
        Some("other.q"),
    );
    assert_eq!(v.state, State::NameMismatch);
    let v = graded(
        &content,
        &with_record(&base, &good_rec),
        &anchors,
        now_in_window(),
        Some("STATION.q"),
    );
    assert_eq!(
        v.state,
        State::Trusted,
        "the asked name is lowercased before the compare"
    );
    let v = graded(
        &content,
        &with_record(&base, &good_rec),
        &anchors,
        now_in_window(),
        None,
    );
    assert_eq!(
        v.state,
        State::Trusted,
        "a reader that asks no name checks the binding only"
    );

    let unsigned = build(&Spec::new(NAME, 2, &target, &[]));
    let v = graded(
        &content,
        &with_record(&base, &unsigned),
        &anchors,
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(v.state, State::RecordUnsigned);
    assert_eq!(v.record.as_ref().unwrap().sig_len, Some(0));

    let pattern = unhex(SIG_PATTERN);
    let narrow = build(&Spec {
        sig: &pattern[..32],
        ..Spec::new(NAME, 2, &target, &[])
    });
    let v = graded(
        &content,
        &with_record(&base, &narrow),
        &anchors,
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(v.state, State::SignatureWidth);
    assert_eq!(v.record.as_ref().unwrap().sig_len, Some(32));

    let foreign_owner = pub_x(&sk(5)).to_vec();
    let mut spec = Spec::new(NAME, 2, &target, &[]);
    spec.owner = &foreign_owner;
    let foreign = signed_record(spec, &sk(5));
    let v = graded(
        &content,
        &with_record(&base, &foreign),
        &anchors,
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(
        v.state,
        State::UntrustedKey,
        "a real signature by a key nobody pinned"
    );
    assert_eq!(v.detail.as_deref(), Some(hexed(&foreign_owner).as_str()));

    let mut forged = good_rec.clone();
    let last = forged.len() - 1;
    forged[last] ^= 1;
    let v = graded(
        &content,
        &with_record(&base, &forged),
        &anchors,
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(
        v.state,
        State::SigInvalid,
        "a broken signature is not the same finding as a foreign key"
    );
    assert!(matches!(
        v.detail.as_deref(),
        Some("x_mismatch") | Some("odd_y") | Some("point_at_infinity")
    ));

    let elsewhere = signed_record(
        Spec::new(NAME, 2, &crate::digest(b"different"), &[]),
        &sk(3),
    );
    let v = graded(
        &content,
        &with_record(&base, &elsewhere),
        &anchors,
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(
        v.state,
        State::CipMismatch,
        "the record is genuine and binds other bytes"
    );
    assert_eq!(v.detail, None);
    // `q-proxy.js:1070` spreads `key` into the record only on the trusted path, so a mismatch page
    // says which bytes the record bound and attributes no verifying key.
    let rec = v.record.unwrap();
    assert_eq!(rec.key.as_deref(), None);
    assert!(!rec.owner_matches);
    let bound = crate::digest_hex(b"different");
    assert_eq!(rec.target.as_deref(), Some(bound.as_str()));
}

#[test]
fn a_signature_by_an_unpinned_key_with_a_plain_owner_reads_as_sig_invalid() {
    let content = b"index".to_vec();
    let target = crate::digest(&content);
    let foreign = signed_record(Spec::new(NAME, 2, &target, &[]), &sk(5));
    let base = vec![("x-cr8-digest", crate::digest_hex(&content))];
    let v = graded(
        &content,
        &with_record(&base, &foreign),
        &Trust::from_keys(vec![pub_x(&sk(3))]),
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(v.state, State::SigInvalid);
    assert!(
        v.detail.is_some(),
        "the refusal the pinned key gave is the evidence"
    );
    assert_ne!(
        v.detail.as_deref(),
        Some(V0_PUBKEY),
        "the owner body is not a key, so no second question was asked"
    );
}

#[test]
fn the_record_verifier_answers_when_no_digest_was_claimed() {
    let content = b"index".to_vec();
    let target = crate::digest(&content);
    let record = signed_record(Spec::new(NAME, 2, &target, &[]), &sk(3));
    let hex = hexed(&record);
    let anchors = Trust::from_keys(vec![pub_x(&sk(3))]);
    let v = trust::verify_content_record(
        Some(&hex),
        &content,
        &Trust::empty(),
        now_in_window(),
        Some(NAME),
        None,
    );
    assert_eq!(v.state, State::NoTrustAnchor);
    assert_eq!(v.record.layout, None);
    let v =
        trust::verify_content_record(Some(&hex), &content, &anchors, now_in_window(), None, None);
    assert_eq!(
        v.state,
        State::Trusted,
        "the digest is computed from the bytes when no caller supplies one"
    );
    let v = trust::verify_content_record(
        Some(&hex),
        b"different",
        &anchors,
        now_in_window(),
        None,
        None,
    );
    assert_eq!(
        v.state,
        State::CipMismatch,
        "and the same reading refuses bytes nobody signed"
    );
    let v = trust::verify_content_record(None, &content, &anchors, now_in_window(), None, None);
    assert_eq!(v.state, State::RecordNotHex);
    let v =
        trust::verify_content_record(Some("zz"), &content, &anchors, now_in_window(), None, None);
    assert_eq!(v.state, State::RecordNotHex);
}

#[test]
fn the_defect_set_is_the_thirteen_findings_and_the_three_ceilings() {
    assert_eq!(trust::CLOCK_SLACK, 2);
    let ceilings = [State::Unsigned, State::Digest, State::Trusted];
    let defects = [
        State::Malformed,
        State::Mismatch,
        State::RecordNotHex,
        State::RecordBad,
        State::TimestampAhead,
        State::Expired,
        State::NotCip,
        State::NameMismatch,
        State::RecordUnsigned,
        State::SignatureWidth,
        State::UntrustedKey,
        State::SigInvalid,
        State::CipMismatch,
    ];
    let absent = [State::NoTrustAnchor, State::NoContentRecord];
    for s in ceilings {
        assert!(!s.is_defect(), "{} is a ceiling, not a finding", s.name());
    }
    for s in defects {
        assert!(s.is_defect(), "{} is a finding", s.name());
    }
    for s in absent {
        assert!(!s.is_defect(), "{} names an absent input", s.name());
    }
    assert_eq!(
        ceilings.len() + defects.len() + absent.len(),
        18,
        "every state is classified"
    );
    assert_eq!(State::NoTrustAnchor.name(), "no_trust_anchor");
    assert_eq!(State::NoContentRecord.name(), "no_content_record");
    assert_eq!(State::UntrustedKey.name(), "untrusted_key");
    assert_eq!(
        trust::record_layout_names(),
        vec!["qns_record_v1", "qns_record_v2"]
    );
}

#[test]
fn an_anchor_list_keeps_keys_and_drops_typographical_ones() {
    let raw = format!("{V0_PUBKEY}, {} {}", "a".repeat(63), "z".repeat(64));
    let t = Trust::from_list(&raw);
    assert_eq!(t.len(), 1);
    assert_eq!(t.keys()[0], pub_x(&sk(3)));
    assert_eq!(
        Trust::from_list(&V0_PUBKEY.to_uppercase()).len(),
        1,
        "hex case is not a defect in a pinned key"
    );
    assert!(Trust::from_list("").is_empty());
    assert!(Trust::from_list("ffff").is_empty());
    assert_eq!(Trust::from_keys(vec![pub_x(&sk(3))]).len(), 1);
    assert_eq!(Trust::empty().len(), 0);
    assert!(Trust::empty().is_empty());
    let headers = Headers::from_pairs([("X-CR8-Record", "00")]);
    assert_eq!(headers.get("x-cr8-record"), Some("00"));
    assert_eq!(headers.get("x-cr8-site"), None);
    assert_eq!(trust::DIGEST_HEADER, "x-cr8-digest");
    assert_eq!(trust::RECORD_HEADER, "x-cr8-record");
    assert_eq!(trust::PROXY_HEADER, "x-cr8-proxy");
    assert_eq!(trust::ATTESTED_HEADER, "x-cr8-attested");
    assert_eq!(trust::ATTEST_WHY_HEADER, "x-cr8-attest-why");
    assert_eq!(trust::SITE_HEADER, "x-cr8-site");
    assert_eq!(trust::BASE_HEADER, "x-cr8-base");
}

/* ── proxy ────────────────────────────────────────────────────────────────────────── */

#[test]
fn a_typed_url_splits_into_the_form_the_forwarder_wants() {
    let t = Target::parse("httqs://SPU.q/path?x=1").expect("a scheme is present");
    assert_eq!(t.typed_scheme, "httqs");
    assert_eq!(t.authority, "SPU.q");
    assert_eq!(t.path, "/path");
    assert_eq!(t.query, "x=1");
    assert_eq!(t.absolute_form(), "http://SPU.q/path?x=1");
    let bare = Target::parse("http://spu.q").unwrap();
    assert_eq!(bare.path, "/");
    assert_eq!(bare.absolute_form(), "http://spu.q/");
    assert!(Target::parse("spu.q/index.html").is_none());
    let p = Proxy::default();
    assert!(p.owns("httq://spu.q/") && p.owns("https://spu.q/"));
    assert!(!p.owns("https://example.com/"));
    assert!(!p.owns("example.com"));
}

#[test]
fn only_a_single_label_registry_name_is_forwarded() {
    let p = Proxy::loopback();
    let ok = [
        "spu.q",
        "SPU.q",
        "spu.q.",
        "spu.quantum",
        "spu.q:80",
        "a-b.q",
        "a1.q",
        "1.q",
    ];
    let refused = [
        "spu.q:8080",
        "spu.com",
        ".q",
        "q",
        "-spu.q",
        "spu-.q",
        "s_pu.q",
        "127.0.0.1",
        "",
        "spu.q/x",
        "spu.unknown",
        "x.y.q",
        "two.labels.q",
    ];
    for name in ok {
        assert!(
            p.canonical_host(name).is_some(),
            "{name} should be forwarded"
        );
    }
    for name in refused {
        assert_eq!(p.canonical_host(name), None, "{name} should be refused");
    }
    assert_eq!(p.canonical_host("SPU.q."), Some("spu.q".to_string()));
    let widened = Proxy::loopback().with_tlds(&[".aevip", " Q ", ""]);
    assert_eq!(
        widened.tlds,
        vec!["aevip".to_string(), "q".to_string()],
        "a leading dot, the case and an empty entry are settled before the list is stored"
    );
    assert!(widened.canonical_host("spu.aevip").is_some());
    let only_aevip = Proxy::loopback().with_tlds(&["aevip"]);
    assert_eq!(
        only_aevip.canonical_host("spu.q"),
        None,
        "the list the caller states is the list the shell forwards on"
    );
    let edge = format!("{}.q", "a".repeat(63));
    assert_eq!(
        p.canonical_host(&edge),
        Some(edge.clone()),
        "a 63-byte label is at the limit"
    );
    let over = format!("{}.q", "a".repeat(64));
    assert_eq!(p.canonical_host(&over), None, "a longer label is refused");
    assert!(proxy::label_ok("x"));
    assert!(!proxy::label_ok(&"y".repeat(64)));
    assert!(!proxy::label_ok("a__b"));
    assert!(!proxy::label_ok(""));
    assert!(!proxy::label_ok("a.b"));
    assert_eq!(proxy::DEFAULT_TLDS, ["q", "quantum"]);
    assert_eq!(proxy::QPROXY_DEFAULT_PORT, 47833);
    assert_eq!(proxy::GATEWAY_DEFAULT_PORT, 47832);
    assert_eq!(proxy::PAC_PATH, "/proxy.pac");
    assert_eq!(p.host, "127.0.0.1");
    assert_eq!(p.port, 47833);
}

#[test]
fn a_refused_name_costs_no_connection() {
    let p = Proxy::loopback();
    let t = Target::parse("httq://two.labels.q/").unwrap();
    assert_eq!(
        p.request_line(&t, "get").unwrap_err().name(),
        "proxy_name_refused"
    );
    let t = Target::parse("httq://spu.q/").unwrap();
    assert_eq!(
        p.request_line(&t, "get").unwrap(),
        "GET http://spu.q/ HTTP/1.1"
    );
    let t = Target::parse("httqs://spu.q/a?b=1").unwrap();
    assert_eq!(
        p.request_line(&t, "head").unwrap(),
        "HEAD http://spu.q/a?b=1 HTTP/1.1"
    );
}

fn answer(head: &str, body: &[u8]) -> Cursor<Vec<u8>> {
    let mut raw = head.as_bytes().to_vec();
    raw.extend_from_slice(b"\r\n\r\n");
    raw.extend_from_slice(body);
    Cursor::new(raw)
}

#[test]
fn a_forwarded_answer_carries_its_headers_through_to_the_grader() {
    let body = b"index".to_vec();
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nx-cr8-digest: {}\r\nX-CR8-Proxy: forwarded\r\nContent-Type: text/html",
        body.len(),
        crate::digest_hex(&body)
    );
    let r = proxy::read_response(&mut answer(&head, &body)).expect("a complete answer");
    assert_eq!(r.status, 200);
    assert_eq!(r.body, body);
    assert_eq!(r.proxy_action(), Some("forwarded"));
    assert_eq!(
        r.header("X-CR8-Digest"),
        Some(crate::digest_hex(&body).as_str())
    );
    assert_eq!(r.header("content-type"), Some("text/html"));
    let v = trust::classify(&ClassifyInput {
        bytes: &r.body,
        headers: &r.headers,
        trust: &Trust::empty(),
        now: 0,
        name: None,
    });
    assert_eq!(
        v.state,
        State::Digest,
        "a response object feeds the grader directly"
    );
}

#[test]
fn a_malformed_or_short_answer_is_named_rather_than_guessed() {
    let mut short = answer("HTTP/1.1 200 OK\r\nContent-Length: 99", b"index");
    assert_eq!(
        proxy::read_response(&mut short).unwrap_err().name(),
        "proxy_upstream_incomplete"
    );
    let mut no_len = answer("HTTP/1.1 200 OK\r\nX-CR8-Proxy: forwarded", b"index");
    assert_eq!(
        proxy::read_response(&mut no_len).unwrap_err().name(),
        "proxy_malformed_response"
    );
    let mut junk_len = answer("HTTP/1.1 200 OK\r\nContent-Length: many", b"index");
    assert_eq!(
        proxy::read_response(&mut junk_len).unwrap_err().name(),
        "proxy_malformed_response"
    );
    let mut huge = answer("HTTP/1.1 200 OK\r\nContent-Length: 999999999", b"");
    assert_eq!(
        proxy::read_response(&mut huge).unwrap_err().name(),
        "proxy_body_too_large"
    );
    let mut empty = Cursor::new(Vec::<u8>::new());
    assert_eq!(
        proxy::read_response(&mut empty).unwrap_err().name(),
        "proxy_upstream_incomplete"
    );
    let mut no_code = answer("HTTP/1.1 not-a-code\r\nContent-Length: 0", b"");
    assert_eq!(
        proxy::read_response(&mut no_code).unwrap_err().name(),
        "proxy_malformed_response"
    );
    let mut over = answer(
        "HTTP/1.1 200 OK\r\nContent-Length: 3",
        b"index that keeps going",
    );
    let r = proxy::read_response(&mut over).unwrap();
    assert_eq!(r.body, b"ind");
    let mut exact = answer("HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0", b"");
    let r = proxy::read_response(&mut exact).unwrap();
    assert_eq!(r.status, 503);
    assert!(r.body.is_empty());
    assert_eq!(r.proxy_action(), None);
}

#[test]
fn error_names_match_the_forwarders_own_vocabulary() {
    let cases = [
        (proxy::Error::BadRequestLine, "proxy_bad_request_line"),
        (proxy::Error::NotAbsoluteForm, "proxy_not_absolute_form"),
        (proxy::Error::SchemeUnsupported, "proxy_scheme_unsupported"),
        (proxy::Error::NameRefused, "proxy_name_refused"),
        (proxy::Error::Unreachable, "proxy_upstream_unreachable"),
        (proxy::Error::Incomplete, "proxy_upstream_incomplete"),
        (proxy::Error::Malformed, "proxy_malformed_response"),
        (proxy::Error::TooLarge, "proxy_body_too_large"),
        (proxy::Error::Io("timed out".into()), "proxy_io_error"),
    ];
    for (e, want) in cases {
        assert_eq!(e.name(), want);
    }
    assert_eq!(
        proxy::Error::from(std::io::Error::from(std::io::ErrorKind::ConnectionRefused)).name(),
        "proxy_upstream_unreachable"
    );
    assert_eq!(
        proxy::Error::from(std::io::Error::from(std::io::ErrorKind::UnexpectedEof)).name(),
        "proxy_upstream_incomplete"
    );
}

#[test]
fn a_request_the_forwarder_would_refuse_is_refused_before_dialling() {
    let p = Proxy::loopback();
    assert_eq!(
        p.fetch("GET", "https://spu.q/", &[]).unwrap_err().name(),
        "proxy_scheme_unsupported"
    );
    assert_eq!(
        p.fetch("GET", "spu.q", &[]).unwrap_err().name(),
        "proxy_not_absolute_form"
    );
    assert_eq!(
        p.fetch("GET", "httq://two.labels.q/", &[])
            .unwrap_err()
            .name(),
        "proxy_name_refused"
    );
    assert_eq!(
        p.fetch("GET", "ftp://spu.q/", &[]).unwrap_err().name(),
        "proxy_scheme_unsupported"
    );
}

#[test]
fn the_three_layers_agree_on_one_signed_record() {
    let content = b"index".to_vec();
    let target = crate::digest(&content);
    let record = signed_record(Spec::new(NAME, 2, &target, &[]), &sk(3));
    let (d, l) = codec::decode_any(&record).unwrap();
    let span = d.signed_span();
    assert_eq!(span.len(), record.len() - 64);
    assert_eq!(
        hexed(&qns_record_digest(span, l.sign_tag)),
        crate::digest_hex(
            &[
                &crate::digest(l.sign_tag.as_bytes())[..],
                &crate::digest(l.sign_tag.as_bytes())[..],
                span
            ]
            .concat()
        )
    );
    let v = graded(
        &content,
        &[
            ("x-cr8-digest", crate::digest_hex(&content)),
            ("x-cr8-record", hexed(&record)),
        ],
        &Trust::from_keys(vec![pub_x(&sk(3))]),
        now_in_window(),
        Some(NAME),
    );
    assert_eq!(v.state, State::Trusted);
    assert_eq!(
        v.got,
        hexed(&target),
        "the record binds the digest the grader computed"
    );
}
