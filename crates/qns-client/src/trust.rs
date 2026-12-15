// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! Deciding what a fetched page is entitled to claim.
//!
//! A gateway is a forwarder, not an authority. Its `x-cr8-digest` header proves that the bytes match
//! what that gateway said it would serve, which is transport integrity and not authorship. Authorship
//! needs a signature, by a key the operator vouches for, over a record whose `target` is that same
//! digest — which is what `x-cr8-record` carries. So there are two ceilings, and which one applies is
//! the operator's setting:
//!
//! * with no pinned key, a matching digest is `digest` and an absent one is `unsigned`;
//! * with a pinned key and a record that binds these bytes, it is `trusted`.
//!
//! The order the checks run in is the reference verifier's order, and each step returns its own name,
//! because an expired record is a timing problem, an untrusted key is a naming problem, and a target
//! mismatch is the one finding that says someone served bytes other than the published ones.

use crate::codec::{self, Decoded};
use crate::layout::{self, Layout};
use crate::schnorr;

/// The clock skew a record's `timestamp` may have and still be believed, in seconds. The gateway's
/// own querier allows the same amount, so a record is not fresh here and stale there.
pub const CLOCK_SLACK: u64 = 2;

pub const DIGEST_HEADER: &str = "x-cr8-digest";
pub const RECORD_HEADER: &str = "x-cr8-record";
pub const SITE_HEADER: &str = "x-cr8-site";
pub const BASE_HEADER: &str = "x-cr8-base";
pub const ATTESTED_HEADER: &str = "x-cr8-attested";
pub const ATTEST_WHY_HEADER: &str = "x-cr8-attest-why";
pub const PROXY_HEADER: &str = "x-cr8-proxy";

/// Case-insensitive header names, in the order a response carried them.
#[derive(Clone, Debug, Default)]
pub struct Headers(pub Vec<(String, String)>);

impl Headers {
    pub fn from_pairs<I, K, V>(pairs: I) -> Headers
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: Into<String>,
    {
        Headers(
            pairs
                .into_iter()
                .map(|(k, v)| (k.as_ref().to_string(), v.into()))
                .collect(),
        )
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// A pinned publisher key: the x-only public half, 32 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trust {
    keys: Vec<[u8; 32]>,
}

impl Trust {
    /// No anchors. This is a setting and not an error: with no key to check against, the best grade
    /// this crate can issue is `digest`, which is why a page is still shown.
    pub fn empty() -> Trust {
        Trust { keys: Vec::new() }
    }

    pub fn from_keys(keys: Vec<[u8; 32]>) -> Trust {
        Trust { keys }
    }

    /// The operator's list: comma- or whitespace-separated lowercase hex, anything else dropped. A
    /// malformed entry is dropped rather than refused so one typo does not take the panel's grades
    /// away, and the count is reported by [`Trust::len`] for a status line to print.
    pub fn from_list(raw: &str) -> Trust {
        Trust {
            keys: raw
                .split([',', ' ', '\t', '\n'])
                .filter_map(|k| {
                    let k = k.trim().to_ascii_lowercase();
                    if !is_lower_hex64(&k) {
                        return None;
                    }
                    let bytes = hex::decode(&k).ok()?;
                    let mut out = [0u8; 32];
                    out.copy_from_slice(&bytes);
                    Some(out)
                })
                .collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn keys(&self) -> &[[u8; 32]] {
        &self.keys
    }
}

/// The verdict for one response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Unsigned,
    Digest,
    Trusted,
    Malformed,
    Mismatch,
    NoTrustAnchor,
    NoContentRecord,
    RecordNotHex,
    RecordBad,
    TimestampAhead,
    Expired,
    NotCip,
    NameMismatch,
    RecordUnsigned,
    SignatureWidth,
    UntrustedKey,
    SigInvalid,
    CipMismatch,
}

impl State {
    pub fn name(self) -> &'static str {
        match self {
            State::Unsigned => "unsigned",
            State::Digest => "digest",
            State::Trusted => "trusted",
            State::Malformed => "malformed",
            State::Mismatch => "mismatch",
            State::NoTrustAnchor => "no_trust_anchor",
            State::NoContentRecord => "no_content_record",
            State::RecordNotHex => "record_not_hex",
            State::RecordBad => "record_bad",
            State::TimestampAhead => "timestamp_ahead",
            State::Expired => "expired",
            State::NotCip => "not_cip",
            State::NameMismatch => "name_mismatch",
            State::RecordUnsigned => "record_unsigned",
            State::SignatureWidth => "signature_width",
            State::UntrustedKey => "untrusted_key",
            State::SigInvalid => "sig_invalid",
            State::CipMismatch => "cip_mismatch",
        }
    }

    /// Whether this state says the bytes are not what a pinned key authorised for this name.
    ///
    /// `unsigned` and `digest` are absent on purpose: they report the absence of a claim, not a false
    /// one. Refusing them would refuse every site whose publisher has not published a content record,
    /// which is the opposite of what an anchor list is for.
    pub fn is_defect(self) -> bool {
        matches!(
            self,
            State::Malformed
                | State::Mismatch
                | State::RecordNotHex
                | State::RecordBad
                | State::TimestampAhead
                | State::Expired
                | State::NotCip
                | State::NameMismatch
                | State::RecordUnsigned
                | State::SignatureWidth
                | State::UntrustedKey
                | State::SigInvalid
                | State::CipMismatch
        )
    }
}

/// The fields a record contributes to a grade, in the shapes a panel prints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordView {
    /// The layout that accepted the bytes, or `None` when no record layout did.
    pub layout: Option<&'static str>,
    pub name: Option<String>,
    pub target_kind: Option<&'static str>,
    pub target: Option<String>,
    pub owner: Option<String>,
    /// The post-quantum commitment, present only when the accepted layout declares the field.
    pub pq_bind: Option<String>,
    pub ttl: Option<u32>,
    pub timestamp: Option<u64>,
    pub sig_len: Option<usize>,
    /// The key the signature verified under, set only for a trusted record.
    pub key: Option<String>,
    pub owner_matches: bool,
}

impl RecordView {
    fn unreadable() -> RecordView {
        RecordView {
            layout: None,
            name: None,
            target_kind: None,
            target: None,
            owner: None,
            pq_bind: None,
            ttl: None,
            timestamp: None,
            sig_len: None,
            key: None,
            owner_matches: false,
        }
    }

    fn read(d: &Decoded<'_>, l: &'static Layout) -> RecordView {
        let text = |id: &str| {
            d.bytes(l, id)
                .and_then(|b| std::str::from_utf8(b).ok())
                .map(|s| s.to_string())
        };
        let hexof = |id: &str| d.bytes(l, id).map(hex::encode);
        let target_kind = d
            .value(l, "target_kind")
            .and_then(|v| l.enum_name(l.field("target_kind").unwrap(), v));
        RecordView {
            layout: Some(l.name),
            name: text("name"),
            target_kind,
            target: hexof("target"),
            owner: hexof("owner"),
            pq_bind: if l.field("pq_bind").is_some() {
                hexof("pq_bind")
            } else {
                None
            },
            ttl: d.value(l, "ttl").map(|v| v as u32),
            timestamp: d.value(l, "timestamp"),
            sig_len: d.bytes(l, "sig").map(|b| b.len()),
            key: None,
            owner_matches: false,
        }
    }
}

/// What the record verifier decided, with the record fields either way so a refusal page can say
/// which record it refused.
#[derive(Clone, Debug)]
pub struct RecordVerdict {
    pub state: State,
    pub record: RecordView,
    /// The codec rule for `record_bad`, the verifier rule for `sig_invalid`, and the signing key for
    /// `untrusted_key`. Dropping this would leave the state string as the only evidence.
    pub detail: Option<String>,
    /// The signed span's length, and the digest it hashes to under the table's own tag. Both are
    /// `None` until the bytes have read as a record whose signature slot is the table's width: a
    /// record refused earlier than that has no span a key was ever applied to.
    pub span: Option<usize>,
    pub digest: Option<[u8; 32]>,
}

impl RecordVerdict {
    fn refused(state: State, record: RecordView, detail: Option<String>) -> RecordVerdict {
        RecordVerdict {
            state,
            record,
            detail,
            span: None,
            digest: None,
        }
    }

    /// A refusal of something the record itself stated, after its signature was read: the span and
    /// digest the verification ran on are part of the finding.
    fn claim(
        state: State,
        record: RecordView,
        span: Option<usize>,
        digest: Option<[u8; 32]>,
    ) -> RecordVerdict {
        RecordVerdict {
            state,
            record,
            detail: None,
            span,
            digest,
        }
    }
}

/// The record's signature and key first, then the claims the record makes about itself: its target
/// kind, its name, its lifetime, and the content it binds.
///
/// `cip_of` is the digest the served bytes hash to. `Some` is the HTTP path, where the record has to
/// authorise those exact bytes; `None` is a read that holds a record and no content yet, which is a
/// query's answer. `None` skips [`State::NotCip`] and [`State::CipMismatch`] and nothing else, so a
/// record whose target is a `qik` or an address resolves on the query path, while a record naming a
/// different content digest still refuses on the path that claims to serve it.
///
/// The signature is read before the clock because a stamp is the record's own claim: bytes no pinned
/// key made are refused as `sig_invalid` or `untrusted_key` rather than being argued about on a
/// timestamp an attacker chose. `qns-native/src/query.rs:310-326` applies the same precedence, and a
/// grade that reported "expired" for a foreign signature would describe a forgery as a staleness
/// problem.
pub fn verify_record_bytes(
    raw: &[u8],
    trust: &Trust,
    now: u64,
    name: Option<&str>,
    cip_of: Option<&str>,
) -> RecordVerdict {
    if trust.is_empty() {
        return RecordVerdict::refused(State::NoTrustAnchor, RecordView::unreadable(), None);
    }
    let (d, l) = match codec::decode_any(raw) {
        Ok(v) => v,
        Err((l, f)) => {
            // Bytes no layout accepts are still described by the first candidate, so the detail
            // stays the rule a v1-shaped defect breaks.
            return RecordVerdict::refused(
                State::RecordBad,
                RecordView::unreadable(),
                Some(format!("{}:{}", codec_err(&f), l.name)),
            );
        }
    };
    let mut record = RecordView::read(&d, l);
    let timestamp = record.timestamp.unwrap_or(0);
    let ttl = record.ttl.unwrap_or(0);
    let sig_len = record.sig_len.unwrap_or(0);
    if sig_len == 0 {
        return RecordVerdict::refused(State::RecordUnsigned, record, None);
    }
    if sig_len != l.signature_len as usize {
        return RecordVerdict::refused(State::SignatureWidth, record, None);
    }

    let span = d.signed_span();
    let sig = d.bytes(l, "sig").unwrap_or(&[]);
    let mut detail: Option<String> = None;
    let mut under: Option<[u8; 32]> = None;
    let mut digest: Option<[u8; 32]> = None;
    for pk in trust.keys() {
        let outcome = schnorr::verify_record_span(span, sig, pk, l.sign_tag);
        digest = Some(outcome.digest);
        if outcome.ok {
            under = Some(*pk);
            break;
        }
        detail = Some(outcome.why.to_string());
    }
    let span_len = Some(span.len());
    let key = match under {
        Some(k) => k,
        None => {
            // Two findings an operator reads differently: a signature some other key really made,
            // versus bytes no pinned key made at all. The second question costs one scalar
            // multiplication and runs only once the pinned set has already refused.
            let owner_is_key = record.owner.as_deref().map(is_lower_hex64).unwrap_or(false);
            if owner_is_key {
                let owner_bytes =
                    hex::decode(record.owner.as_deref().unwrap_or_default()).unwrap_or_default();
                let own = schnorr::verify_record_span(span, sig, &owner_bytes, l.sign_tag);
                digest = Some(own.digest);
                if own.ok {
                    let owner = record.owner.clone();
                    return RecordVerdict {
                        state: State::UntrustedKey,
                        record,
                        detail: owner,
                        span: span_len,
                        digest,
                    };
                }
                detail = Some(own.why.to_string());
            } else if detail.is_none() {
                detail = Some("owner_not_a_key".to_string());
            }
            return RecordVerdict {
                state: State::SigInvalid,
                record,
                detail,
                span: span_len,
                digest,
            };
        }
    };

    // Everything below is a claim the record makes about itself, so it is graded only once a pinned
    // key has signed the bytes making it.
    if cip_of.is_some() && record.target_kind != Some("cip") {
        return RecordVerdict::claim(State::NotCip, record, span_len, digest);
    }
    if let Some(asked) = name {
        let named = record.name.clone().unwrap_or_default();
        if named != asked.to_ascii_lowercase() {
            return RecordVerdict::claim(State::NameMismatch, record, span_len, digest);
        }
    }
    if timestamp > now.saturating_add(CLOCK_SLACK) {
        return RecordVerdict::claim(State::TimestampAhead, record, span_len, digest);
    }
    if timestamp.saturating_add(ttl as u64) <= now {
        return RecordVerdict::claim(State::Expired, record, span_len, digest);
    }

    if let Some(target) = cip_of {
        if record.target.as_deref() != Some(target) {
            return RecordVerdict::claim(State::CipMismatch, record, span_len, digest);
        }
    }
    let key_hex = hex::encode(key);
    record.owner_matches = record.owner.as_deref() == Some(key_hex.as_str());
    record.key = Some(key_hex);
    RecordVerdict {
        state: State::Trusted,
        record,
        detail: Some("trusted".to_string()),
        span: span_len,
        digest,
    }
}

/// [`verify_record_bytes`] with the record arriving as the hex an `x-cr8-record` header carries, and
/// the content binding checked against the bytes that were actually fetched.
pub fn verify_content_record(
    record_hex: Option<&str>,
    bytes: &[u8],
    trust: &Trust,
    now: u64,
    name: Option<&str>,
    digest_hex: Option<&str>,
) -> RecordVerdict {
    if trust.is_empty() {
        return RecordVerdict::refused(State::NoTrustAnchor, RecordView::unreadable(), None);
    }
    let raw = match record_hex
        .filter(|h| !h.is_empty())
        .and_then(|h| hex::decode(h).ok())
    {
        Some(r) => r,
        None => return RecordVerdict::refused(State::RecordNotHex, RecordView::unreadable(), None),
    };
    let target = digest_hex
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| hex::encode(crate::digest(bytes)));
    verify_record_bytes(&raw, trust, now, name, Some(&target))
}

/// Everything a grade is built from.
pub struct ClassifyInput<'a> {
    pub bytes: &'a [u8],
    pub headers: &'a Headers,
    pub trust: &'a Trust,
    pub now: u64,
    /// The name the reader asked for, lowercased without its TLD or with it: this is compared
    /// against the record's own `name` body, so the caller decides which form its records carry.
    pub name: Option<&'a str>,
}

/// The full grade for a fetched page.
#[derive(Clone, Debug)]
pub struct Verdict {
    pub state: State,
    /// The digest of the bytes actually received.
    pub got: String,
    /// The digest the gateway claimed, if it claimed one.
    pub claimed: Option<String>,
    pub why: Option<&'static str>,
    pub detail: Option<String>,
    pub record: Option<RecordView>,
}

pub fn classify(input: &ClassifyInput<'_>) -> Verdict {
    let got = hex::encode(crate::digest(input.bytes));
    let claimed = input
        .headers
        .get(DIGEST_HEADER)
        .map(|s| s.to_ascii_lowercase());
    let claimed = match claimed {
        None => {
            return Verdict {
                state: State::Unsigned,
                got,
                claimed: None,
                why: None,
                detail: None,
                record: None,
            }
        }
        Some(c) => c,
    };
    if !is_lower_hex64(&claimed) {
        return Verdict {
            state: State::Malformed,
            got,
            claimed: Some(claimed),
            why: None,
            detail: None,
            record: None,
        };
    }
    if claimed != got {
        return Verdict {
            state: State::Mismatch,
            got,
            claimed: Some(claimed),
            why: None,
            detail: None,
            record: None,
        };
    }
    if input.trust.is_empty() {
        return Verdict {
            state: State::Digest,
            got,
            claimed: Some(claimed),
            why: Some("no_trust_anchor"),
            detail: None,
            record: None,
        };
    }
    let record_hex = input.headers.get(RECORD_HEADER);
    if record_hex.is_none() {
        return Verdict {
            state: State::Digest,
            got,
            claimed: Some(claimed),
            why: Some("no_content_record"),
            detail: None,
            record: None,
        };
    }
    let v = verify_content_record(
        record_hex,
        input.bytes,
        input.trust,
        input.now,
        input.name,
        Some(&got),
    );
    Verdict {
        state: v.state,
        got,
        claimed: Some(claimed),
        why: Some(v.state.name()),
        detail: v.detail,
        record: Some(v.record),
    }
}

fn is_lower_hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn codec_err(f: &codec::Fail) -> &'static str {
    f.err.name()
}

/// The layouts a grade can be built from, so a panel can state which tables a refusal compared
/// against.
pub fn record_layout_names() -> Vec<&'static str> {
    layout::RECORD_LAYOUTS.iter().map(|l| l.name).collect()
}
