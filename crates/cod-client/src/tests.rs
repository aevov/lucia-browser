// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! Reference-vector and invariant tests for the COD v4 coordinate.
//!
//! Every expected value below was produced by an implementation written
//! separately from this crate, from the published algorithm description
//! (FNV-1a/32 over UTF-8 bytes, murmur3 `fmix32`, NUL-framed
//! `<slot><NUL><cip><NUL><key>` input, descending score, ascending `cip`
//! tie-break). The row set is synthetic: `cip-a` … `cip-f` are not mesh
//! conductors, so these vectors document the coordinate without publishing the
//! ring.

use super::*;

fn conductor(cip: &str, qpid: &str, weight: u32) -> Conductor {
    Conductor {
        qpid: qpid.to_string(),
        cip: cip.to_string(),
        domain: format!("{cip}.example"),
        vercel: format!("q3-{}.example", cip.trim_start_matches("cip-")),
        internal_cip: "192.0.2.1".to_string(),
        role: "conductor-orbital".to_string(),
        name: cip.to_string(),
        weight,
    }
}

/// The five-row synthetic ring: four rows of weight 1 and `cip-b` of weight 2.
fn synthetic_rows() -> Vec<Conductor> {
    vec![
        conductor("cip-a", "QPID-1", 1),
        conductor("cip-b", "QPID-2", 2),
        conductor("cip-c", "QPID-3", 1),
        conductor("cip-d", "QPID-4", 1),
        conductor("cip-e", "QPID-5", 1),
    ]
}

fn empty_degraded() -> HashSet<String> {
    HashSet::new()
}

fn all_degraded() -> HashSet<String> {
    ["QPID-1", "QPID-2", "QPID-3", "QPID-4", "QPID-5"]
        .iter()
        .map(|s| s.to_string())
        .collect()
}

fn row_json(cip: &str, qpid: &str, weight: u32) -> String {
    format!(
        r#"{{"name":"{cip}","cip":"{cip}","domain":"{cip}.example","vercel":"q3-{cip}.example","internalCip":"192.0.2.1","qpid":"{qpid}","id":"1","role":"conductor-orbital","weight":{weight},"compute":false}}"#
    )
}

fn rows_json() -> String {
    synthetic_rows()
        .iter()
        .map(|c| row_json(&c.cip, &c.qpid, c.weight))
        .collect::<Vec<_>>()
        .join(",")
}

/// A registry document in the canonical mesh registry shape. `ring` and `codEntry` are present so
/// the parser's optional fields are exercised on every path.
fn registry_json(conductors: &str, degraded: &str) -> String {
    format!(
        r#"{{
  "version": 4,
  "coordinate": "{}",
  "codEntry": "https://kv.example/api/cod",
  "ring": ["cip-a", "cip-b", "cip-c", "cip-d", "cip-e"],
  "conductors": [{}],
  "kvDegraded": {{{}}}
}}"#,
        COORDINATE, conductors, degraded
    )
}

fn synthetic_registry_json() -> String {
    registry_json(&rows_json(), "")
}

fn cips<'a>(rows: &[&'a Conductor]) -> Vec<&'a str> {
    rows.iter().map(|c| c.cip.as_str()).collect()
}

// ── Published vectors ───────────────────────────────────────────────────────

#[test]
fn fnv1a32_matches_the_published_vectors() {
    assert_eq!(fnv1a32(""), 0x811c_9dc5);
    assert_eq!(fnv1a32("a"), 0xe40c_292c);
    assert_eq!(fnv1a32("foobar"), 0xbf9c_f968);
    assert_eq!(fnv1a32("user:42:prefs"), 0x8903_9c32);
    assert_eq!(fnv1a32("share-7"), 0x2524_a728);
}

#[test]
fn fnv1a32_hashes_utf8_bytes_not_code_points() {
    assert_eq!(fnv1a32("ключ:42:prefs"), 0x240b_ae53);
    assert_eq!(fnv1a32("日本語/share"), 0x72dd_c383);
    assert_ne!(fnv1a32("ключ:42:prefs"), fnv1a32("user:42:prefs"));
}

#[test]
fn fmix32_matches_the_published_vectors() {
    assert_eq!(fmix32(0), 0);
    assert_eq!(fmix32(1), 0x514e_28b7);
    assert_eq!(fmix32(0x811c_9dc5), 0xab3e_7c0b);
    assert_eq!(fmix32(0xffff_ffff), 0x81f1_6f39);
    assert_eq!(fmix32(0xe40c_292c), 0x1a80_b1b3);
    assert_eq!(fmix32(0x5bd1_e995), 0xd9aa_f7d3);
}

#[test]
fn hrw_matches_the_published_vectors() {
    assert_eq!(hrw("share-0", "cip-a", 0), 0xe6b2_7413);
    assert_eq!(hrw("share-0", "cip-b", 1), 0xbf60_332c);
    assert_eq!(hrw("ключ:42:prefs", "cip-c", 0), 0xa288_12d0);
    assert_eq!(hrw("日本語/share", "cip-b", 0), 0x37c4_1944);
    assert_eq!(hrw("user:42:prefs", "cip-b", 1), 0x9d8d_5630);
    assert_eq!(hrw("share-7", "cip-e", 0), 0x97f5_d48c);
}

#[test]
fn owner_order_matches_the_published_vectors() {
    let rows = synthetic_rows();
    let deg2: HashSet<String> = ["QPID-2".to_string()].into_iter().collect();

    assert_eq!(
        cips(&owner_order(&rows, "key-0", &empty_degraded())),
        ["cip-b", "cip-e", "cip-b", "cip-d", "cip-c", "cip-a"]
    );
    assert_eq!(
        cips(&owner_order(&rows, "key-3", &deg2)),
        ["cip-e", "cip-d", "cip-a", "cip-c"]
    );
    assert_eq!(
        cips(&owner_order(&rows, "share-7", &deg2)),
        ["cip-a", "cip-e", "cip-d", "cip-c"]
    );
    assert_eq!(
        cips(&owner_order(&rows, "ключ:42:prefs", &deg2)),
        ["cip-e", "cip-a", "cip-c", "cip-d"]
    );
    assert_eq!(
        cips(&owner_order(&rows, "日本語/share", &empty_degraded())),
        ["cip-e", "cip-a", "cip-b", "cip-c", "cip-d", "cip-b"]
    );
    assert_eq!(
        cips(&owner_order(&rows, "user:42:prefs", &empty_degraded())),
        ["cip-e", "cip-b", "cip-b", "cip-a", "cip-d", "cip-c"]
    );
    assert!(owner_order(&rows, "key-0", &all_degraded()).is_empty());
}

// ── Structural invariants ───────────────────────────────────────────────────

#[test]
fn a_row_contributes_one_entry_per_weight_slot() {
    let rows = synthetic_rows();
    let order = owner_order(&rows, "key-0", &empty_degraded());
    let slots: u32 = rows.iter().map(|c| slot_count(c.weight)).sum();
    assert_eq!(slots, 6);
    assert_eq!(order.len(), slots as usize);
    assert_eq!(order.iter().filter(|c| c.cip == "cip-b").count(), 2);
}

#[test]
fn weight_below_two_counts_as_one_slot() {
    assert_eq!(slot_count(0), 1);
    assert_eq!(slot_count(1), 1);
    assert_eq!(slot_count(3), 3);
}

#[test]
fn equal_scores_order_by_cip_and_higher_scores_order_first() {
    let rows = synthetic_rows();
    let row = &rows[0];
    let key = |score: u32, cip: &'static str| (score, cip, row);
    use std::cmp::Ordering;
    assert_eq!(
        score_order(&key(5, "cip-b"), &key(9, "cip-a")),
        Ordering::Greater
    );
    assert_eq!(
        score_order(&key(9, "cip-a"), &key(5, "cip-b")),
        Ordering::Less
    );
    assert_eq!(
        score_order(&key(7, "cip-a"), &key(7, "cip-b")),
        Ordering::Less
    );
    assert_eq!(
        score_order(&key(7, "cip-b"), &key(7, "cip-a")),
        Ordering::Greater
    );
    assert_eq!(
        score_order(&key(7, "cip-a"), &key(7, "cip-a")),
        Ordering::Equal
    );
}

#[test]
fn input_row_order_does_not_change_the_result() {
    let rows = synthetic_rows();
    for key in ["key-0", "key-3", "share-7", "ключ:42:prefs", "日本語/share"] {
        let mut rotated = rows.clone();
        for _ in 0..3 {
            rotated.rotate_left(1);
            assert_eq!(
                cips(&owner_order(&rows, key, &empty_degraded())),
                cips(&owner_order(&rotated, key, &empty_degraded())),
                "row order changed the answer for {key:?}"
            );
        }
    }
}

/// The bar the coordinate exists to meet: adding a row re-homes only the keys
/// the new row wins, and leaves every other row's relative order alone. A
/// count-dependent address (`hash % N`) fails both halves, because every key's
/// divisor changes.
#[test]
fn adding_a_row_moves_only_that_rows_share() {
    let rows = synthetic_rows();
    let mut grown = rows.clone();
    grown.push(conductor("cip-f", "QPID-6", 1));
    let keys: Vec<String> = (0..4000).map(|i| format!("share-{i}")).collect();

    let mut rehommed = 0usize;
    for key in &keys {
        let before = owner_order(&rows, key, &empty_degraded());
        let after = owner_order(&grown, key, &empty_degraded());
        let without_new: Vec<&str> = after
            .iter()
            .filter(|c| c.cip != "cip-f")
            .map(|c| c.cip.as_str())
            .collect();
        assert_eq!(
            cips(&before),
            without_new,
            "inserting cip-f reordered rows it did not win for {key:?}"
        );
        if before[0].cip != after[0].cip {
            rehommed += 1;
        }
    }

    // Six rows, so the new one takes about a sixth of the ring. A modulus
    // address moves nearly every key, hence the ceiling.
    assert!(
        rehommed > keys.len() / 40 && rehommed < keys.len() / 3,
        "adding one row re-homed {rehommed} of {} keys",
        keys.len()
    );
}

/// Measured spread, not a weight ratio: the finalizer shows up in how evenly the
/// ring is covered, and a ratio test passes with `fmix32` removed (an
/// un-finalized ring still gives the weight-2 row about twice the keys, 1530 of
/// 4000 against 1343). The band is derived from the row set, so a different ring
/// recomputes its own expected share instead of inheriting these numbers.
#[test]
fn winners_spread_evenly_within_five_percent_of_weight_entitlement() {
    let rows = synthetic_rows();
    let keys: Vec<String> = (0..4000).map(|i| format!("share-{i}")).collect();
    let slots: u32 = rows.iter().map(|c| slot_count(c.weight)).sum();

    let mut wins: HashMap<String, usize> = HashMap::new();
    for key in &keys {
        let owner = owner_order(&rows, key, &empty_degraded())
            .into_iter()
            .next()
            .unwrap()
            .cip
            .clone();
        *wins.entry(owner).or_insert(0) += 1;
    }

    for c in &rows {
        let entitled = keys.len() * slot_count(c.weight) as usize / slots as usize;
        let low = entitled * 95 / 100;
        let high = entitled * 105 / 100;
        let got = wins.get(&c.cip).copied().unwrap_or(0);
        assert!(
            (low..=high).contains(&got),
            "{} won {got} of {} keys, outside the {low}..={high} band derived from \
             weight {} of {slots} slots",
            c.cip,
            keys.len(),
            c.weight
        );
    }
    assert_eq!(wins.values().sum::<usize>(), keys.len());
}

#[test]
fn a_degraded_row_is_skipped_and_the_rest_keep_their_order() {
    let rows = synthetic_rows();
    let deg: HashSet<String> = ["QPID-2".to_string()].into_iter().collect();
    let order = owner_order(&rows, "key-3", &deg);
    assert_eq!(order.len(), 4);
    assert!(order.iter().all(|c| c.qpid != "QPID-2"));

    let full = owner_order(&rows, "key-3", &empty_degraded());
    let filtered: Vec<&str> = full
        .iter()
        .filter(|c| c.qpid != "QPID-2")
        .map(|c| c.cip.as_str())
        .collect();
    assert_eq!(cips(&order), filtered);
}

#[test]
fn every_key_has_an_owner_while_any_row_is_up() {
    let rows = synthetic_rows();
    let deg: HashSet<String> = ["QPID-2".to_string()].into_iter().collect();
    for i in 0..500 {
        let key = format!("key-{i}");
        assert!(resolve(&rows, &key, &empty_degraded()).is_some());
        assert!(resolve(&rows, &key, &deg).is_some());
    }
    assert!(resolve(&rows, "key-0", &all_degraded()).is_none());
}

// ── Registry parsing ────────────────────────────────────────────────────────

#[test]
fn a_canonical_registry_parses_and_resolves() {
    let reg = Registry::from_json(&synthetic_registry_json()).unwrap();
    assert_eq!(reg.version, Some(REGISTRY_VERSION));
    assert_eq!(reg.coordinate.as_deref(), Some(COORDINATE));
    assert_eq!(reg.conductors.len(), 5);
    assert_eq!(reg.conductors[3].internal_cip, "192.0.2.1");
    let owner = reg.resolve("key-0").unwrap();
    assert_eq!(owner.cip, "cip-b");
    assert_eq!(owner.qpid, "QPID-2");
}

#[test]
fn kv_degraded_cips_are_translated_to_the_qpids_the_coordinate_skips() {
    let reg = Registry::from_json(&registry_json(
        &rows_json(),
        r#""cip-b": "ships grm-fold.js - compute tier""#,
    ))
    .unwrap();
    let want: HashSet<String> = ["QPID-2".to_string()].into_iter().collect();
    assert_eq!(reg.degraded_qpids(), &want);
    assert_eq!(reg.resolve("key-3").unwrap().cip, "cip-e");
}

#[test]
fn an_unknown_cip_in_kv_degraded_is_refused() {
    let err =
        Registry::from_json(&registry_json(&rows_json(), r#""cip-ghost": "unknown""#)).unwrap_err();
    assert!(
        matches!(err, Error::DegradedCipUnknown(ref c) if c == "cip-ghost"),
        "{err}"
    );
}

#[test]
fn a_registry_naming_another_coordinate_is_refused() {
    for found in [
        "fnv1a-mod-n",
        "rendezvous-hrw-fnv1a-fmix32-utf8-u32",
        "rendezvous-hrw-fmix32-fnv1a-utf8-u32-weighted",
        "",
    ] {
        let doc = format!(
            r#"{{"version":4,"coordinate":"{found}","conductors":[{}]}}"#,
            rows_json()
        );
        let err = Registry::from_json(&doc).unwrap_err();
        match found {
            "" => assert!(matches!(err, Error::MissingCoordinate), "{found:?}: {err}"),
            _ => assert!(
                matches!(&err, Error::UnsupportedCoordinate { found: got } if got == found),
                "{found:?}: {err}"
            ),
        }
    }
}

#[test]
fn a_registry_of_another_version_is_refused() {
    for v in [3u64, 5, 99] {
        let doc = format!(
            r#"{{"version":{v},"coordinate":"{}","conductors":[{}]}}"#,
            COORDINATE,
            rows_json()
        );
        let err = Registry::from_json(&doc).unwrap_err();
        assert!(
            matches!(&err, Error::UnsupportedVersion { found } if *found == v),
            "v{v}: {err}"
        );
    }
    let doc = format!(
        r#"{{"coordinate":"{}","conductors":[{}]}}"#,
        COORDINATE,
        rows_json()
    );
    assert!(matches!(
        Registry::from_json(&doc).unwrap_err(),
        Error::MissingVersion
    ));
}

/// `(document, what it gets wrong, which error proves the refusal)`.
type RowSetCase = (String, &'static str, fn(&Error) -> bool);

#[test]
fn a_bad_row_set_is_refused() {
    let two_rows = |a: (&str, &str, u32), b: (&str, &str, u32)| -> String {
        registry_json(
            &format!("{},{}", row_json(a.0, a.1, a.2), row_json(b.0, b.1, b.2)),
            "",
        )
    };
    let short_ring = registry_json(&rows_json(), "").replace(
        r#""ring": ["cip-a", "cip-b", "cip-c", "cip-d", "cip-e"]"#,
        r#""ring": ["cip-a", "cip-b"]"#,
    );
    let repeated_ring = registry_json(&rows_json(), "").replace(
        r#""ring": ["cip-a", "cip-b", "cip-c", "cip-d", "cip-e"]"#,
        r#""ring": ["cip-a", "cip-b", "cip-c", "cip-d", "cip-a"]"#,
    );

    let cases: Vec<RowSetCase> = vec![
        (
            format!(
                r#"{{"version":4,"coordinate":"{}","conductors":[]}}"#,
                COORDINATE
            ),
            "no conductors",
            |e| matches!(e, Error::NoConductors),
        ),
        (
            two_rows(("cip-a", "QPID-1", 1), ("cip-a", "QPID-9", 1)),
            "two rows with the same cip",
            |e| matches!(e, Error::DuplicateCip(c) if c == "cip-a"),
        ),
        (
            two_rows(("cip-a", "QPID-1", 1), ("cip-z", "QPID-1", 1)),
            "two rows with the same qpid",
            |e| matches!(e, Error::DuplicateQpid(q) if q == "QPID-1"),
        ),
        (
            registry_json(&row_json("CIP-UP", "QPID-1", 1), ""),
            "uppercase cip",
            |e| matches!(e, Error::BadCip(c) if c == "CIP-UP"),
        ),
        (
            registry_json(&row_json("cip_underscore", "QPID-1", 1), ""),
            "cip with a separator outside the pattern",
            |e| matches!(e, Error::BadCip(c) if c == "cip_underscore"),
        ),
        (
            registry_json(&row_json("cip-", "QPID-1", 1), ""),
            "cip with an empty suffix",
            |e| matches!(e, Error::BadCip(c) if c == "cip-"),
        ),
        (
            registry_json(&row_json("cip-Mixed", "QPID-1", 1), ""),
            "cip with an uppercase letter after the prefix",
            |e| matches!(e, Error::BadCip(c) if c == "cip-Mixed"),
        ),
        (
            registry_json(&row_json("cip-a.b", "QPID-1", 1), ""),
            "cip with a punctuation separator after the prefix",
            |e| matches!(e, Error::BadCip(c) if c == "cip-a.b"),
        ),
        (
            registry_json(&row_json("cip-\u{e9}", "QPID-1", 1), ""),
            "cip with a non-ASCII letter after the prefix",
            |e| matches!(e, Error::BadCip(c) if c == "cip-\u{e9}"),
        ),
        (
            registry_json(&row_json("cip-a", "qpid-1", 1), ""),
            "lowercase qpid",
            |e| matches!(e, Error::BadQpid(q) if q == "qpid-1"),
        ),
        (
            registry_json(&row_json("cip-a", "QPID-abc", 1), ""),
            "qpid that is not numeric",
            |e| matches!(e, Error::BadQpid(q) if q == "QPID-abc"),
        ),
        (
            registry_json(&row_json("cip-a", "QPID-1", 0), ""),
            "weight zero",
            |e| matches!(e, Error::ZeroWeight(c) if c == "cip-a"),
        ),
        (short_ring, "ring shorter than the row set", |e| {
            matches!(e, Error::RingMismatch { .. })
        }),
        (repeated_ring, "ring repeating a cip", |e| {
            matches!(e, Error::RingMismatch { .. })
        }),
    ];
    for (doc, what, is_expected) in cases {
        let err = Registry::from_json(&doc).expect_err(&format!("accepted: {what}"));
        assert!(is_expected(&err), "{what}: got {err}");
    }
}

/// A hyphen inside the suffix, which section 5.4 now admits. The row that parses is
/// the control for the refusals below: the same document with one doubled, one trailing
/// and one leading hyphen in the suffix, each of which still names `BadCip`. Without the
/// control the four refusals could be read as the rule refusing every hyphen, which the
/// first half of this test shows it does not.
#[test]
fn a_cip_with_an_internal_hyphen_parses_and_the_ambiguous_hyphens_are_refused() {
    let parseable = registry_json(
        &row_json("cip-parity-a", "QPID-1", 1).replace("cip-parity-a.example", "a.example"),
        "",
    )
    .replace(
        r#""ring": ["cip-a", "cip-b", "cip-c", "cip-d", "cip-e"]"#,
        r#""ring": ["cip-parity-a"]"#,
    );
    let reg = Registry::from_json(&parseable).expect("a hyphenated cip parses");
    assert_eq!(reg.conductors.len(), 1);
    let owner = reg.resolve("share-0").expect("the one row holds every key");
    assert_eq!(owner.cip, "cip-parity-a");
    assert_eq!(owner.qpid, "QPID-1");

    for bad in ["cip-a--b", "cip-a-", "cip--a", "cip-a-b-"] {
        let row = row_json(bad, "QPID-1", 1).replace(&format!("{bad}.example"), "a.example");
        let err =
            Registry::from_json(&registry_json(&row, "")).expect_err(&format!("accepted: {bad}"));
        assert!(
            matches!(&err, Error::BadCip(c) if c == bad),
            "{bad}: got {err}"
        );
    }
}

#[test]
fn malformed_json_is_reported_not_panicked() {
    let no_conductors = String::from(r#"{"version":4}"#);
    for doc in ["", "{", "not json", no_conductors.as_str()] {
        let err = Registry::from_json(doc).unwrap_err();
        assert!(
            matches!(
                err,
                Error::MalformedJson(_) | Error::MissingCoordinate | Error::MissingVersion
            ),
            "{doc:?}: {err}"
        );
    }
}

// ── Digest pin ──────────────────────────────────────────────────────────────

#[test]
fn sha256_hex_matches_known_digests() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn a_pinned_digest_that_matches_lets_the_parse_through() {
    let src = synthetic_registry_json();
    let digest = sha256_hex(src.as_bytes());
    let reg = Registry::from_json_verified(&src, &digest.to_uppercase()).unwrap();
    assert_eq!(reg.conductors.len(), 5);
}

#[test]
fn a_pinned_digest_that_does_not_match_refuses_the_document() {
    let src = synthetic_registry_json();
    let wrong = sha256_hex(b"different bytes");
    let err = Registry::from_json_verified(&src, &wrong).unwrap_err();
    assert!(matches!(err, Error::DigestMismatch { .. }), "{err}");
    let err = Registry::from_json_verified(&src, "deadbeef").unwrap_err();
    assert!(matches!(err, Error::BadDigestHex(_)), "{err}");
}

// ── URLs ────────────────────────────────────────────────────────────────────

#[test]
fn mesh_urls_are_built_from_the_registry_entry_and_the_row() {
    let reg = Registry::from_json(&synthetic_registry_json()).unwrap();
    let row = reg.resolve("key-0").unwrap();
    assert_eq!(
        reg.cod_url(row).unwrap(),
        format!("https://kv.example/api/cod/{}", row.cip)
    );
    assert_eq!(Registry::entry_url(row), format!("https://{}", row.vercel));

    let trailing = synthetic_registry_json().replace(r#""api/cod","#, r#""api/cod/","#);
    let reg = Registry::from_json(&trailing).unwrap();
    assert_eq!(
        reg.cod_url(reg.resolve("key-0").unwrap()).unwrap(),
        "https://kv.example/api/cod/cip-b"
    );

    let unentryed =
        synthetic_registry_json().replace(r#""codEntry": "https://kv.example/api/cod","#, "");
    let reg = Registry::from_json(&unentryed).unwrap();
    assert_eq!(reg.cod_url(reg.resolve("key-0").unwrap()), None);
}

#[test]
fn the_coordinate_string_is_the_one_the_mesh_publishes() {
    assert_eq!(COORDINATE, "rendezvous-hrw-fnv1a-fmix32-utf8-u32-weighted");
    assert_eq!(REGISTRY_VERSION, 4);
}
