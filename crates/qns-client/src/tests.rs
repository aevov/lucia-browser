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

/* ── the frame table, the encoder, and what a round trip proves ───────────────────── */

// The frame fixtures below are `specs/htq/frame.v2.json`'s own generated rows, restated here so the
// crate is gradeable without the private checkout that holds that schema. They are synthetic in every
// field: the `from` address is all `ff`, the `to` address all zero, the content type is
// `application/json`, the payload is `hello mesh`, and the signature slot is a counting pattern. No
// mesh identity is carried by them.

/// `fixtures/good.bin`: ttl 64, hop_count 0, `raw`, 16 content-type bytes, a 32-character id, a
/// 10-byte payload and a 32-byte signature. 175 bytes.
const FRAME_GOOD: &str = "0240000000102000404d1aa2010000\
 ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff\
 0000000000000000000000000000000000000000000000000000000000000000\
 0a000000\
 2000\
 6170706c69636174696f6e2f6a736f6e\
 3031323361626364343536376566383830313233616263643435363765663838\
 68656c6c6f206d657368\
 030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dc";

/// The `OK` line each case states for itself, from the same manifest. Each is one field-list away
/// from `good.bin`: an absent id, and the folded payload flag.
const FRAME_LINES: [(&str, &str); 3] = [
    (
        "frame-raw-no-id",
        "OK httq_frame_v2 143 version=2;ttl=64;hop_count=0;compression=0;content_type_len=16;id_len=0;\
         created_at=1795737600000;from=ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff;\
         to=0000000000000000000000000000000000000000000000000000000000000000;payload_len=10;sig_len=32;\
         content_type=6170706c69636174696f6e2f6a736f6e;id=;payload=68656c6c6f206d657368;\
         sig=030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dc",
    ),
    (
        "frame-raw-with-id",
        "OK httq_frame_v2 175 version=2;ttl=64;hop_count=0;compression=0;content_type_len=16;id_len=32;\
         created_at=1795737600000;from=ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff;\
         to=0000000000000000000000000000000000000000000000000000000000000000;payload_len=10;sig_len=32;\
         content_type=6170706c69636174696f6e2f6a736f6e;\
         id=3031323361626364343536376566383830313233616263643435363765663838;payload=68656c6c6f206d657368;\
         sig=030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dc",
    ),
    (
        "frame-folded-no-id",
        "OK httq_frame_v2 143 version=2;ttl=64;hop_count=0;compression=1;content_type_len=16;id_len=0;\
         created_at=1795737600000;from=ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff;\
         to=0000000000000000000000000000000000000000000000000000000000000000;payload_len=10;sig_len=32;\
         content_type=6170706c69636174696f6e2f6a736f6e;id=;payload=68656c6c6f206d657368;\
         sig=030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dc",
    ),
];

/// `from`'s 32 bytes and `to`'s, as the fixture carries them.
const FRAME_FROM: &str = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
const FRAME_TO: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const FRAME_CREATED_AT: u64 = 1_795_737_600_000;

/// The signature slot's contents: the pattern starts at 3 and steps by 7, which is what the fixture
/// bytes do at both 32 and 2420 long.
fn counting(n: usize) -> Vec<u8> {
    (0..n).map(|i| (3u32 + 7 * i as u32) as u8).collect()
}

/// A frame stated as fields, which is how `qns-native/src/query.rs:226-233` builds one. The length
/// fields are deliberately absent: [`codec::encode`] takes each from the body it measures.
fn frame_spec(compression: u8, id: &[u8], sig: &[u8]) -> codec::Encoded {
    let mut e = codec::Encoded::new(&layout::FRAME_V2);
    e.v[frame_v2_field("version")] = 2;
    e.v[frame_v2_field("ttl")] = 64;
    e.v[frame_v2_field("hop_count")] = 0;
    e.v[frame_v2_field("compression")] = u64::from(compression);
    e.v[frame_v2_field("created_at")] = FRAME_CREATED_AT;
    e.p[frame_v2_field("from")] = unhex(FRAME_FROM);
    e.p[frame_v2_field("to")] = unhex(FRAME_TO);
    e.p[frame_v2_field("content_type")] = b"application/json".to_vec();
    e.p[frame_v2_field("id")] = id.to_vec();
    e.p[frame_v2_field("payload")] = b"hello mesh".to_vec();
    e.p[frame_v2_field("sig")] = sig.to_vec();
    e
}

fn frame_v2_field(id: &str) -> usize {
    layout::FRAME_V2.field(id).expect("a frame field")
}

/// A decoded record or frame as the encoder's input, which is the shape a proxy needs when it
/// restates bytes it was handed.
fn as_encoded(d: &codec::Decoded<'_>) -> codec::Encoded {
    codec::Encoded {
        v: d.v.clone(),
        p: d.p.iter().map(|s| s.to_vec()).collect(),
    }
}

#[test]
fn the_frame_table_adds_up_and_offers_no_digest_domain() {
    // 11 header fields: 1+1+2+1+1+1+8+32+32+4+2. Two bodies sit under their length ceilings, a
    // third under payload_len, and the signature under sig_len, all 4096 at most.
    assert_eq!(
        (
            layout::FRAME_V2.name,
            layout::FRAME_V2.header_len,
            layout::FRAME_V2.max_bytes,
            layout::FRAME_V2.signed_max,
            layout::FRAME_V2.fields.len()
        ),
        ("httq_frame_v2", 85, 8404, 4308, 15)
    );
    assert!(
        !layout::FRAME_V2.is_signed(),
        "the frame schema states no digest tag, so this table must not carry the record's"
    );
    assert!(RECORD_V1.is_signed() && RECORD_V2.is_signed());
    for name in ["qns_record_v1", "qns_record_v2", "httq_frame_v2"] {
        assert_eq!(Layout::by_name(name).map(|l| l.name), Some(name));
    }
    assert!(Layout::by_name("qns_record_v3").is_none());
    assert_eq!(
        layout::LAYOUTS.iter().map(|l| l.name).collect::<Vec<_>>(),
        vec!["qns_record_v1", "qns_record_v2", "httq_frame_v2"]
    );
    let c = layout::FRAME_V2.field("compression").unwrap();
    assert_eq!(
        (0..3u64)
            .map(|v| layout::FRAME_V2.enum_name(c, v).unwrap_or("-"))
            .collect::<Vec<_>>(),
        vec!["raw", "folded", "-"]
    );
    // The header walk reaches header_len, and the unsigned body is last, as in the record tables.
    let mut at = 0usize;
    for f in layout::FRAME_V2.fields {
        if !f.in_header {
            continue;
        }
        assert_eq!(f.offset as usize, at, "{}: packed header", f.id);
        at += match f.kind {
            layout::Kind::U8 => 1,
            layout::Kind::U16 => 2,
            layout::Kind::U32 => 4,
            layout::Kind::U64 => 8,
            layout::Kind::Fixed => f.size as usize,
            layout::Kind::Bytes => 0,
        };
    }
    assert_eq!(at, layout::FRAME_V2.header_len, "header walk");
}

#[test]
fn the_encoder_writes_the_frame_the_generator_wrote() {
    let bytes = unhex(FRAME_GOOD);
    // Three reads of the fixture's own header before the table is trusted with it: the length the
    // manifest states, and the three header columns that fix their own bytes.
    assert_eq!(
        bytes.len(),
        175,
        "good.bin is the length its manifest states"
    );
    assert_eq!(
        &bytes[7..15],
        &FRAME_CREATED_AT.to_le_bytes(),
        "created_at is a little-endian u64 at offset 7"
    );
    assert_eq!(&bytes[15..47], &unhex(FRAME_FROM)[..], "`from` is 32 bytes");
    assert_eq!(&bytes[47..79], &unhex(FRAME_TO)[..], "`to` is 32 bytes");
    let built = codec::encode_vec(
        &layout::FRAME_V2,
        &frame_spec(0, &unhex(FRAME_ID), &counting(32)),
    )
    .unwrap();
    assert_eq!(built, bytes, "the frame the schema generates");
    let d = codec::decode(&layout::FRAME_V2, &built).unwrap();
    assert_eq!(ok_line(&layout::FRAME_V2, &d), FRAME_LINES[1].1);
    // And the read model is closed: the bytes that came out of the decoder go back in and come out
    // again unchanged, which is the property the parity instrument calls `equal`.
    let again = codec::encode_vec(&layout::FRAME_V2, &as_encoded(&d)).unwrap();
    assert_eq!(again, bytes);
    assert_eq!(
        d.signed_span().len(),
        143,
        "header plus the three signed bodies"
    );
}

#[test]
fn every_frame_case_reads_the_line_the_manifest_records() {
    // Each case is one field away from `good.bin`: an absent id, the folded flag. The expected lines
    // are the manifest's `ok_line` column and the expected lengths its `bytes_len` column states.
    let rows = [
        (FRAME_LINES[0], frame_spec(0, &[], &counting(32)), 143),
        (
            FRAME_LINES[1],
            frame_spec(0, &unhex(FRAME_ID), &counting(32)),
            175,
        ),
        (FRAME_LINES[2], frame_spec(1, &[], &counting(32)), 143),
    ];
    for ((name, want), spec, written) in rows {
        let bytes = codec::encode_vec(&layout::FRAME_V2, &spec).unwrap();
        assert_eq!(bytes.len(), written, "{name}: bytes written");
        let d = codec::decode(&layout::FRAME_V2, &bytes).unwrap_or_else(|f| {
            panic!(
                "{name}: the encoder wrote a frame the decoder refuses: {}",
                err_line(&layout::FRAME_V2, &f)
            )
        });
        assert_eq!(ok_line(&layout::FRAME_V2, &d), want, "{name}");
        assert_eq!(
            codec::encode_vec(&layout::FRAME_V2, &as_encoded(&d)).unwrap(),
            bytes,
            "{name}: a frame that does not survive its own read"
        );
    }
    // The fourth case is the point of `sig_len` being u16: a Dilithium-class signature fits without a
    // third version of the layout. 2 420 bytes of pattern over a 143-byte frame is 2 563, which is
    // the length that manifest records for it.
    let big = codec::encode_vec(
        &layout::FRAME_V2,
        &frame_spec(1, &unhex(FRAME_ID), &counting(2420)),
    )
    .unwrap();
    assert_eq!(big.len(), 2563);
    let d = codec::decode(&layout::FRAME_V2, &big).unwrap();
    assert_eq!(d.value(&layout::FRAME_V2, "sig_len"), Some(2420));
    assert_eq!(d.bytes(&layout::FRAME_V2, "sig").unwrap().len(), 2420);
}

/// The id body both with-id cases carry.
const FRAME_ID: &str = "3031323361626364343536376566383830313233616263643435363765663838";

/// One row of the table below: the field the edit names, the edit itself, and the rule the manifest
/// records for it.
type FrameEdit = (&'static str, fn(&mut Vec<u8>), &'static str);

/// The fourteen single-rule mutants of `specs/htq/fixtures/manifest.json`, each stated as the one
/// edit to `good.bin` that trips it.
#[test]
fn every_frame_rule_refuses_the_edit_that_breaks_it() {
    let rows: Vec<FrameEdit> = vec![
        ("version", |b| b[0] = 3, "must_equal version"),
        ("compression", |b| b[4] = 2, "enum_range compression"),
        (
            "content_type_len",
            |b| b[5] = 64,
            "length_max content_type_len",
        ),
        ("id_len", |b| b[6] = 65, "length_max id_len"),
        (
            "payload_len",
            |b| {
                b[79] = 1;
                b[80] = 16;
            },
            "length_max payload_len",
        ),
        (
            "sig_len",
            |b| {
                b[83] = 1;
                b[84] = 16;
            },
            "length_max sig_len",
        ),
        (
            "content_type body",
            |b| b.truncate(100),
            "body_truncated content_type",
        ),
        (
            "content_type charset",
            |b| b[85] = 0x00,
            "charset content_type",
        ),
        ("id body", |b| b.truncate(132), "body_truncated id"),
        ("id charset", |b| b[101] = b'A', "charset id"),
        (
            "payload body",
            |b| b.truncate(142),
            "body_truncated payload",
        ),
        ("sig body", |b| b.truncate(174), "body_truncated sig"),
        ("short header", |b| b.truncate(84), "header_truncated -"),
        ("trailing byte", |b| b.push(0x20), "trailing_bytes -"),
    ];
    for (label, edit, want) in rows {
        let mut b = unhex(FRAME_GOOD);
        edit(&mut b);
        let f = codec::decode(&layout::FRAME_V2, &b).expect_err(&format!(
            "{label}: the frame accepted a buffer built to break {want}"
        ));
        assert_eq!(
            err_line(&layout::FRAME_V2, &f),
            format!("ERR httq_frame_v2 {want}"),
            "{label}"
        );
    }
}

/// Report the refusal the encoder gives a frame spec.
fn encode_err(spec: &codec::Encoded) -> String {
    let mut buf = vec![0u8; layout::FRAME_V2.max_bytes];
    match codec::encode(&layout::FRAME_V2, spec, &mut buf) {
        Ok(n) => panic!("the encoder wrote {n} bytes of a frame it should refuse"),
        Err(f) => err_line(&layout::FRAME_V2, &f),
    }
}

#[test]
fn the_encoder_refuses_what_the_decoder_refuses() {
    // A body longer than its ceiling. `encode` caps the body before it derives the length field, so
    // a caller cannot state a prefix that lies about its payload by handing over more bytes.
    let mut s = frame_spec(0, &[], &counting(32));
    s.p[frame_v2_field("content_type")] = vec![b'a'; 64];
    assert_eq!(encode_err(&s), "ERR httq_frame_v2 length_max content_type");
    let mut s = frame_spec(0, &[], &counting(32));
    s.p[frame_v2_field("id")] = b"ABCDEF".to_vec();
    assert_eq!(encode_err(&s), "ERR httq_frame_v2 charset id");
    let mut s = frame_spec(0, &[], &counting(32));
    s.p[frame_v2_field("from")] = vec![0xff; 31];
    assert_eq!(encode_err(&s), "ERR httq_frame_v2 bad_input from");
    // A frame is not a record and a record is not a frame: each table refuses the other's bytes.
    assert!(codec::decode(&layout::FRAME_V2, &good(1)).is_err());
    assert!(codec::decode(&layout::FRAME_V2, &good(2)).is_err());
    assert!(codec::decode(&RECORD_V2, &unhex(FRAME_GOOD)).is_err());
}

#[test]
fn a_record_written_by_the_decoder_comes_back_byte_for_byte() {
    // Restating a record is not signing one: the signature body is written as the bytes that
    // arrived, so this closes the loop without any key in the crate.
    for (v, l) in [(1u8, &RECORD_V1), (2, &RECORD_V2)] {
        let bytes = good(v);
        let d = codec::decode(l, &bytes).unwrap();
        let again = codec::encode_vec(l, &as_encoded(&d)).unwrap();
        assert_eq!(again, bytes, "v{v} round trip");
        assert_eq!(
            ok_line(l, &codec::decode(l, &again).unwrap()),
            ok_line(l, &d),
            "v{v}: fields changed across a round trip"
        );
    }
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

/* ── query: the frame, the record inside it, and the resolution ─────────────────── */

/// `qns-native/src/query.rs:310-326` reads a record's signature before its claims, and the trust set a
/// query grades against holds the one key the operator pinned.
fn one_key() -> Trust {
    Trust::from_keys(vec![pub_x(&sk(3))])
}

fn answer_of(record: &[u8], now: u64) -> Vec<u8> {
    crate::query::build_answer(record, &crate::query::ZERO32, &crate::query::ZERO32, 0, now)
        .expect("a record fits in an answer frame")
}

#[test]
fn the_querier_derives_the_identifier_the_mesh_uses() {
    let pk = unhex(V0_PUBKEY);
    let expected = "7c79f3071e28344e8153bf6c73c294ebe3754aec4e2cb8cb4471b2f44cb5f22d";
    assert_eq!(
        crate::query::qik_hex(pk.as_slice().try_into().unwrap()),
        expected,
        "the QIK of BIP-340 vector 0's public key, hashed outside this crate"
    );
    let anchor: [u8; 32] = pk.as_slice().try_into().unwrap();
    assert_eq!(
        crate::query::qik(&anchor),
        crate::digest(&anchor),
        "the identifier is the plain digest, not a tagged one"
    );
    assert_ne!(
        hexed(&crate::query::qik(&anchor)),
        hexed(&tagged_hash(SCHNORR_TAG, &anchor)),
        "the verification domain and the identifier domain differ"
    );
}

#[test]
fn a_query_frame_carries_the_name_and_no_frame_signature() {
    let from = [9u8; 32];
    let to = [7u8; 32];
    let frame = crate::query::build_query(NAME, &from, &to, 3, 1_795_737_650).unwrap();
    let d =
        codec::decode(&layout::FRAME_V2, &frame).expect("the frame this crate writes reads back");
    assert_eq!(d.value(&layout::FRAME_V2, "version"), Some(2));
    assert_eq!(
        d.value(&layout::FRAME_V2, "ttl"),
        Some(crate::query::FRAME_TTL),
        "a query carries the frame's own lifetime, not the record's"
    );
    assert_eq!(d.value(&layout::FRAME_V2, "hop_count"), Some(3));
    assert_eq!(
        d.value(&layout::FRAME_V2, "created_at"),
        Some(1_795_737_650)
    );
    assert_eq!(
        d.value(&layout::FRAME_V2, "compression"),
        Some(0),
        "raw is the value the table lists first"
    );
    assert_eq!(
        d.bytes(&layout::FRAME_V2, "content_type"),
        Some(crate::query::CT_QUERY.as_bytes())
    );
    assert_eq!(
        d.bytes(&layout::FRAME_V2, "payload"),
        Some(NAME.as_bytes()),
        "the name a query asks for is the payload"
    );
    assert_eq!(d.bytes(&layout::FRAME_V2, "from"), Some(&from[..]));
    assert_eq!(d.bytes(&layout::FRAME_V2, "to"), Some(&to[..]));
    assert_eq!(d.bytes(&layout::FRAME_V2, "id").unwrap().len(), 0);
    assert_eq!(d.bytes(&layout::FRAME_V2, "sig").unwrap().len(), 0);
    assert_eq!(
        crate::query::frame_branch(&frame),
        Some("query"),
        "and the branch read back is the one written"
    );
}

#[test]
fn a_builder_refuses_a_name_over_the_payload_ceiling() {
    let long = "x".repeat(4097);
    let e = crate::query::build_query(&long, &crate::query::ZERO32, &crate::query::ZERO32, 0, 0)
        .expect_err("a name longer than the frame's payload ceiling is not a query");
    assert_eq!(
        e, "length_max at payload",
        "the refusal names the rule and the body whose derived length broke its ceiling"
    );
    let ok = "x".repeat(4096);
    assert!(
        crate::query::build_query(&ok, &crate::query::ZERO32, &crate::query::ZERO32, 0, 0).is_ok()
    );
}

#[test]
fn an_answer_frame_resolves_to_the_record_inside_it() {
    let now = now_in_window();
    let record = signed_record(Spec::new(NAME, 2, &crate::digest(b"index"), &[]), &sk(3));
    let frame = answer_of(&record, now);
    let res = crate::query::interpret(NAME, &frame, &one_key(), now);
    let a = match &res {
        crate::query::Resolution::Answered(a) => a,
        other => panic!(
            "a record the pinned key signed answers, got {}",
            other.kind()
        ),
    };
    assert_eq!(a.name, NAME);
    assert_eq!(
        a.record, record,
        "the answer carries the bytes as the frame had them"
    );
    assert_eq!(a.frame_len, frame.len());
    assert_eq!(a.layout, "qns_record_v1");
    assert_eq!(a.ttl, TTL as u64);
    assert_eq!(a.timestamp, TS as u64);
    assert_eq!(a.age, now as i64 - TS as i64);
    assert_eq!(a.target_kind, "cip");
    assert_eq!(a.target, crate::digest_hex(b"index"));
    assert_eq!(a.owner, hexed(OWNER));
    assert_eq!(a.key, hexed(&pub_x(&sk(3))));
    assert!(
        !a.qik_matches,
        "a content record does not name its publisher"
    );
    assert_eq!(a.hop_count, 0);
    assert_eq!(a.pq_bind, None);
    let span = {
        let d = codec::decode(&RECORD_V1, &record).unwrap();
        d.signed_span().to_vec()
    };
    assert_eq!(a.span, span.len());
    assert_eq!(
        hexed(&a.digest),
        hexed(&qns_record_digest(&span, SIGN_TAG)),
        "the digest the answer reports is the one the signature covers"
    );
    assert_eq!(a.remaining(now), (TS + TTL) as u64 - now);
    assert_eq!(a.remaining(TS as u64 + TTL as u64 + 10), 0);
    assert_eq!(
        res.line(),
        format!(
            "QUERY OK NAME={NAME} SPAN={} DIGEST={} TTL={TTL} TIMESTAMP={TS} AGE={} TARGETKIND=cip TARGET={} OWNER={} KEY={} QIKMATCH=no HOP=0 CT=qns/answer LAYOUT=qns_record_v1 PQBIND=none",
            a.span,
            hexed(&a.digest),
            a.age,
            a.target,
            a.owner,
            a.key
        ),
        "one line states the whole read"
    );
}

#[test]
fn a_refusal_frame_keeps_the_nodes_reason() {
    let now = now_in_window();
    let f = crate::query::build_frame(&crate::query::Frame {
        content_type: crate::query::CT_REFUSED,
        payload: b"no such name",
        from: &crate::query::ZERO32,
        to: &crate::query::ZERO32,
        ttl: crate::query::FRAME_TTL,
        hop_count: 1,
        created_at: now,
    })
    .unwrap();
    assert_eq!(crate::query::frame_branch(&f), Some("refused"));
    let res = crate::query::interpret(NAME, &f, &one_key(), now);
    assert!(
        matches!(&res, crate::query::Resolution::Refused(r) if r == "no such name"),
        "the node's reason is repeated verbatim: {}",
        res.detail()
    );
    assert_eq!(res.kind(), "refused");
    assert_eq!(res.line(), "QUERY ERR refused no such name");

    let empty = crate::query::build_frame(&crate::query::Frame {
        content_type: crate::query::CT_REFUSED,
        payload: &[],
        from: &crate::query::ZERO32,
        to: &crate::query::ZERO32,
        ttl: crate::query::FRAME_TTL,
        hop_count: 0,
        created_at: now,
    })
    .unwrap();
    assert_eq!(
        crate::query::interpret(NAME, &empty, &one_key(), now).line(),
        "QUERY ERR refused unnamed"
    );
}

#[test]
fn bytes_that_are_not_an_answer_frame_are_reported_as_malformed() {
    let now = now_in_window();
    let res = crate::query::interpret(NAME, b"not a frame at all", &one_key(), now);
    assert_eq!(res.kind(), "malformed");
    assert!(
        res.detail().starts_with("frame: "),
        "the codec rule that refused is in the message: {}",
        res.detail()
    );

    let other = crate::query::build_frame(&crate::query::Frame {
        content_type: crate::query::CT_QUERY,
        payload: NAME.as_bytes(),
        from: &crate::query::ZERO32,
        to: &crate::query::ZERO32,
        ttl: crate::query::FRAME_TTL,
        hop_count: 0,
        created_at: now,
    })
    .unwrap();
    assert_eq!(
        crate::query::interpret(NAME, &other, &one_key(), now).line(),
        "QUERY ERR malformed content_type is qns/query, not qns/answer or qns/refused",
        "a query is not an answer, even framed correctly"
    );

    let bare = answer_of(&[], now);
    assert_eq!(
        crate::query::interpret(NAME, &bare, &one_key(), now).line(),
        "QUERY ERR malformed answer frame carries no record bytes"
    );

    let no_anchor = crate::query::interpret(NAME, &bare, &Trust::empty(), now);
    assert_eq!(
        no_anchor.kind(),
        "malformed",
        "an empty trust set does not turn a frameless answer into a trust finding"
    );
}

#[test]
fn a_record_no_pinned_key_made_is_untrusted_before_it_is_argued_with() {
    let now = now_in_window();
    let target = crate::digest(b"index");
    let foreign = signed_record(Spec::new(NAME, 2, &target, &[]), &sk(5));
    let res = crate::query::interpret(NAME, &answer_of(&foreign, now), &one_key(), now);
    assert_eq!(res.kind(), "untrusted");
    assert!(res.detail().starts_with("no pinned key made these bytes"));

    // The record's own claims are not read until a pinned key has signed them, so an expired,
    // mis-named forgery is reported as the forgery it is rather than as a staleness problem.
    let mut stale = Spec::new("elsewhere.q", 2, &target, &[]);
    stale.ts = TS / 2;
    let forged = signed_record(stale, &sk(5));
    let res = crate::query::interpret(NAME, &answer_of(&forged, now), &one_key(), now);
    assert_eq!(
        res.kind(),
        "untrusted",
        "a foreign signature outranks the clock: {}",
        res.line()
    );

    let unsigned = build(&Spec::new(NAME, 2, &target, &[]));
    assert_eq!(
        crate::query::interpret(NAME, &answer_of(&unsigned, now), &one_key(), now).line(),
        "QUERY ERR untrusted record is unsigned"
    );

    let pattern = unhex(SIG_PATTERN);
    let narrow = build(&Spec {
        sig: &pattern[..32],
        ..Spec::new(NAME, 2, &target, &[])
    });
    assert_eq!(
        crate::query::interpret(NAME, &answer_of(&narrow, now), &one_key(), now).line(),
        "QUERY ERR untrusted signature field is 32 bytes"
    );

    // A real signature by a key nobody pinned, stated as that key in the record's own owner body.
    let foreign_owner = pub_x(&sk(5)).to_vec();
    let mut spec = Spec::new(NAME, 2, &target, &[]);
    spec.owner = &foreign_owner;
    let elsewhere = signed_record(spec, &sk(5));
    let res = crate::query::interpret(NAME, &answer_of(&elsewhere, now), &one_key(), now);
    assert_eq!(res.kind(), "untrusted");
    assert_eq!(
        res.detail(),
        format!(
            "signature belongs to another key: {}",
            hexed(&foreign_owner)
        ),
        "an owner that is a key is asked, and the answer is the owner"
    );
}

#[test]
fn the_querier_refuses_at_the_records_own_lifetime_boundary() {
    let target = crate::digest(b"index");
    let record = signed_record(Spec::new(NAME, 2, &target, &[]), &sk(3));
    let end = TS as u64 + TTL as u64;
    for (now, want) in [
        (TS as u64 - 2, "answer"),
        (TS as u64 + 1, "answer"),
        (end - 1, "answer"),
        (end, "invalid"),
        (end + 1, "invalid"),
        (TS as u64 - 3, "invalid"),
    ] {
        let res = crate::query::interpret(NAME, &answer_of(&record, now), &one_key(), now);
        assert_eq!(
            res.kind(),
            want,
            "the querier at clock {now}: {}",
            res.line()
        );
    }
    assert_eq!(
        crate::query::interpret(NAME, &answer_of(&record, end), &one_key(), end).line(),
        format!("QUERY ERR invalid record expired at {end}"),
        "the last second of a ttl is fresh and the second after it is not"
    );
    assert_eq!(
        crate::query::interpret(
            NAME,
            &answer_of(&record, TS as u64 - 3),
            &one_key(),
            TS as u64 - 3
        )
        .line(),
        format!(
            "QUERY ERR invalid timestamp {TS} is ahead of {}",
            TS as u64 - 3
        ),
        "two seconds of skew is believed and three is not"
    );
}

#[test]
fn a_queried_name_that_does_not_match_the_record_is_invalid() {
    let now = now_in_window();
    let target = crate::digest(b"index");
    let record = signed_record(Spec::new(NAME, 2, &target, &[]), &sk(3));
    let res = crate::query::interpret("other.q", &answer_of(&record, now), &one_key(), now);
    assert_eq!(
        res.line(),
        format!("QUERY ERR invalid record names {NAME}, queried other.q"),
        "the record was signed honestly and still is not the answer to this question"
    );
    assert_eq!(
        crate::query::interpret(NAME, &answer_of(&record, now), &one_key(), now).kind(),
        "answer",
        "the same bytes do answer the name they carry"
    );
}

#[test]
fn a_record_targeting_the_pinned_key_reports_a_matching_identifier() {
    let now = now_in_window();
    let key = pub_x(&sk(3));
    let target = crate::query::qik(&key);
    let record = signed_record(Spec::new(NAME, 3, &target, &[]), &sk(3));
    let res = crate::query::interpret(NAME, &answer_of(&record, now), &one_key(), now);
    let a = match &res {
        crate::query::Resolution::Answered(a) => a,
        other => panic!(
            "a qik record the pinned key signed answers, got {}",
            other.kind()
        ),
    };
    assert_eq!(a.target_kind, "qik");
    assert!(
        a.qik_matches,
        "the target is the identifier of the key that signed: {}",
        res.line()
    );
    assert!(res.line().contains("QIKMATCH=yes"));

    // The same record read by a browser that pinned a different key is not trusted at all, which is
    // the rotation case: a node keeps answering and the reader stops believing it.
    let other = Trust::from_keys(vec![pub_x(&sk(7))]);
    assert_eq!(
        crate::query::interpret(NAME, &answer_of(&record, now), &other, now).kind(),
        "untrusted"
    );
}

#[test]
fn a_v2_answer_reports_its_commitment_and_the_frame_table_still_signs_nothing() {
    let now = now_in_window();
    let bind = [7u8; 32];
    let target = crate::digest(b"index");
    let mut spec = Spec::new(NAME, 2, &target, &[]);
    spec.version = 2;
    spec.pq_bind = Some(&bind);
    let record = signed_record(spec, &sk(3));
    let res = crate::query::interpret(NAME, &answer_of(&record, now), &one_key(), now);
    let a = match &res {
        crate::query::Resolution::Answered(a) => a,
        other => panic!("a v2 answer resolves, got {}", other.kind()),
    };
    assert_eq!(a.layout, "qns_record_v2");
    assert_eq!(a.pq_bind.as_deref(), Some(hexed(&bind).as_str()));
    assert!(res.line().contains(&format!("PQBIND={}", hexed(&bind))));

    // The frame that carried it has no digest domain, so a caller that asks the frame table for the
    // span it signed is refused by name rather than handed a hash.
    let _ = codec::decode(&layout::FRAME_V2, &answer_of(&record, now)).unwrap();
    assert!(
        !layout::FRAME_V2.is_signed(),
        "the frame table still states no digest domain"
    );
}

#[test]
fn a_nodes_header_that_disagrees_with_its_frame_is_named() {
    assert!(crate::query::tag_agrees_with_frame(
        Some("answer"),
        Some("answer")
    ));
    assert!(crate::query::tag_agrees_with_frame(
        Some("refused"),
        Some("refused")
    ));
    assert!(crate::query::tag_agrees_with_frame(None, Some("answer")));
    assert!(crate::query::tag_agrees_with_frame(Some("answer"), None));
    assert!(
        !crate::query::tag_agrees_with_frame(Some("answer"), Some("refused")),
        "a node that says one thing in its header and another in its frame is not agreed with"
    );
    assert!(!crate::query::tag_agrees_with_frame(
        Some("no_answer"),
        Some("answer")
    ));
    assert_eq!(crate::query::frame_branch(b"junk"), None);
    assert_eq!(crate::query::QUERY_PATH, "/qns/query");
    assert_eq!(crate::query::QNS_HEADER, "x-cr8-qns");
    assert_eq!(crate::query::QNS_REASON_HEADER, "x-cr8-qns-reason");
}
