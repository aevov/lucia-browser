// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! Coordinate-On-Demand addressing: registry verification plus the weighted
//! rendezvous coordinate that keys are homed on.
//!
//! This crate implements one published coordinate, identified by the string
//! `rendezvous-hrw-fnv1a-fmix32-utf8-u32-weighted`. A registry document that
//! names any other coordinate is refused rather than guessed at, so a mesh
//! upgrade surfaces as an error instead of as silently mis-homed traffic.
//!
//! Nothing here holds a key or opens a socket unless the `gateway` feature is
//! enabled, and that reader is loopback-only by construction.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fmt;

/// The coordinate this crate implements, matching the mesh registry document's
/// `coordinate` field.
pub const COORDINATE: &str = "rendezvous-hrw-fnv1a-fmix32-utf8-u32-weighted";

/// The registry document version this crate parses.
pub const REGISTRY_VERSION: u64 = 4;

const FNV_OFFSET_BASIS_32: u32 = 0x811c_9dc5;
const FNV_PRIME_32: u32 = 0x0100_0193;

/// A registry document this client cannot honour, or a transport read that
/// cannot be trusted.
#[derive(Debug)]
pub enum Error {
    /// `coordinate` was absent or empty.
    MissingCoordinate,
    /// `version` was absent.
    MissingVersion,
    /// `coordinate` named something other than [`COORDINATE`].
    UnsupportedCoordinate { found: String },
    /// `version` was not [`REGISTRY_VERSION`].
    UnsupportedVersion { found: u64 },
    /// `conductors` was empty.
    NoConductors,
    /// A `cip` did not match `^cip-[a-z0-9]+(-[a-z0-9]+)*$`.
    BadCip(String),
    /// A `qpid` did not match `^QPID-[0-9]+$`.
    BadQpid(String),
    /// A conductor declared weight 0.
    ZeroWeight(String),
    /// Two rows carried the same `cip`.
    DuplicateCip(String),
    /// Two rows carried the same `qpid`.
    DuplicateQpid(String),
    /// `ring` was present but was not a permutation of the `cip`s.
    RingMismatch { ring: usize, conductors: usize },
    /// `kvDegraded` named a `cip` no conductor carries.
    DegradedCipUnknown(String),
    /// The document is not the JSON shape this crate parses.
    MalformedJson(String),
    /// A digest pin was not 64 hexadecimal characters.
    BadDigestHex(String),
    /// The document's sha256 did not equal the pinned digest.
    DigestMismatch { expected: String, found: String },
    /// A URL is not one this reader can serve.
    UnsupportedUrl(String),
    /// A registry was fetched from somewhere other than loopback.
    NotLoopback(String),
    /// A response was not a 2xx with a decodable body.
    Transport(String),
    /// A socket read or write failed.
    Io(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::MissingCoordinate => write!(f, "registry has no non-empty \"coordinate\" field"),
            Error::MissingVersion => write!(f, "registry has no \"version\" field"),
            Error::UnsupportedCoordinate { found } => write!(
                f,
                "registry coordinate is {found:?}; this client implements {COORDINATE:?}"
            ),
            Error::UnsupportedVersion { found } => write!(
                f,
                "registry version is {found}; this client implements version {REGISTRY_VERSION}"
            ),
            Error::NoConductors => write!(f, "registry carries no conductors"),
            Error::BadCip(c) => write!(
                f,
                "cip {c:?} does not match ^cip-[a-z0-9]+(-[a-z0-9]+)*$"
            ),
            Error::BadQpid(q) => write!(f, "qpid {q:?} does not match ^QPID-[0-9]+$"),
            Error::ZeroWeight(c) => write!(f, "conductor {c:?} declares weight 0"),
            Error::DuplicateCip(c) => write!(f, "two conductors share cip {c:?}"),
            Error::DuplicateQpid(q) => write!(f, "two conductors share qpid {q:?}"),
            Error::RingMismatch { ring, conductors } => write!(
                f,
                "ring lists {ring} entries for {conductors} conductors, or is not a permutation of them"
            ),
            Error::DegradedCipUnknown(c) => {
                write!(f, "kvDegraded names cip {c:?}, which no conductor carries")
            }
            Error::MalformedJson(m) => write!(f, "registry is not valid JSON: {m}"),
            Error::BadDigestHex(m) => write!(f, "digest pin is not 64 hex characters: {m}"),
            Error::DigestMismatch { expected, found } => {
                write!(f, "registry sha256 is {found}, pinned digest is {expected}")
            }
            Error::UnsupportedUrl(m) => write!(f, "unsupported registry URL: {m}"),
            Error::NotLoopback(host) => {
                write!(f, "registry URL host {host:?} is not loopback; refusing to fetch")
            }
            Error::Transport(m) => write!(f, "registry response unusable: {m}"),
            Error::Io(m) => write!(f, "registry read failed: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// One conductor row. `cip` and `weight` are part of the address; the rest is
/// metadata a caller uses to reach the row.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Conductor {
    pub qpid: String,
    pub cip: String,
    pub domain: String,
    pub vercel: String,
    pub internal_cip: String,
    pub role: String,
    pub name: String,
    pub weight: u32,
}

/// A verified registry document.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Registry {
    #[serde(default)]
    pub version: Option<u64>,
    #[serde(default)]
    pub coordinate: Option<String>,
    #[serde(default)]
    pub cod_entry: Option<String>,
    #[serde(default)]
    pub ring: Option<Vec<String>>,
    pub conductors: Vec<Conductor>,
    #[serde(default)]
    pub kv_degraded: HashMap<String, String>,

    /// `kvDegraded` is keyed by cip; the coordinate skips on qpid. Translating
    /// once at parse time keeps `resolve` from re-deriving the set per key.
    #[serde(skip)]
    degraded_qpids: HashSet<String>,
}

impl Registry {
    /// Parse and verify a registry document.
    pub fn from_json(src: &str) -> Result<Self, Error> {
        let mut reg: Registry =
            serde_json::from_str(src).map_err(|e| Error::MalformedJson(e.to_string()))?;
        reg.validate()?;
        reg.degraded_qpids = reg.translate_degraded()?;
        Ok(reg)
    }

    /// Parse a registry document only if its sha256 equals `expected_hex`.
    ///
    /// The pin exists because a community build ships no registry of its own:
    /// the caller carries a digest recorded at release time, so a substituted
    /// row set is refused at the boundary instead of after the first mis-homed
    /// read.
    pub fn from_json_verified(src: &str, expected_hex: &str) -> Result<Self, Error> {
        let norm = expected_hex.to_ascii_lowercase();
        if norm.len() != 64 || !norm.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::BadDigestHex(expected_hex.to_string()));
        }
        let found = sha256_hex(src.as_bytes());
        if found != norm {
            return Err(Error::DigestMismatch {
                expected: norm,
                found,
            });
        }
        Self::from_json(src)
    }

    fn validate(&self) -> Result<(), Error> {
        let version = self.version.ok_or(Error::MissingVersion)?;
        if version != REGISTRY_VERSION {
            return Err(Error::UnsupportedVersion { found: version });
        }
        let Some(coordinate) = self.coordinate.as_deref().filter(|c| !c.is_empty()) else {
            return Err(Error::MissingCoordinate);
        };
        if coordinate != COORDINATE {
            return Err(Error::UnsupportedCoordinate {
                found: coordinate.to_string(),
            });
        }
        if self.conductors.is_empty() {
            return Err(Error::NoConductors);
        }
        let mut cips = HashSet::new();
        let mut qpids = HashSet::new();
        for c in &self.conductors {
            if !is_valid_cip(&c.cip) {
                return Err(Error::BadCip(c.cip.clone()));
            }
            if !is_valid_qpid(&c.qpid) {
                return Err(Error::BadQpid(c.qpid.clone()));
            }
            if c.weight == 0 {
                return Err(Error::ZeroWeight(c.cip.clone()));
            }
            if !cips.insert(c.cip.clone()) {
                return Err(Error::DuplicateCip(c.cip.clone()));
            }
            if !qpids.insert(c.qpid.clone()) {
                return Err(Error::DuplicateQpid(c.qpid.clone()));
            }
        }
        if let Some(ring) = &self.ring {
            let permuted = ring.len() == cips.len()
                && ring.iter().all(|cip| cips.contains(cip))
                && ring.iter().collect::<HashSet<_>>().len() == ring.len();
            if !permuted {
                return Err(Error::RingMismatch {
                    ring: ring.len(),
                    conductors: cips.len(),
                });
            }
        }
        Ok(())
    }

    fn translate_degraded(&self) -> Result<HashSet<String>, Error> {
        let mut out = HashSet::new();
        for cip in self.kv_degraded.keys() {
            match self.conductors.iter().find(|c| &c.cip == cip) {
                Some(c) => {
                    out.insert(c.qpid.clone());
                }
                None => return Err(Error::DegradedCipUnknown(cip.clone())),
            }
        }
        Ok(out)
    }

    /// The qpids the coordinate skips, derived from `kvDegraded`.
    pub fn degraded_qpids(&self) -> &HashSet<String> {
        &self.degraded_qpids
    }

    /// Every conductor that may serve `key`, best first, one entry per weight
    /// slot.
    pub fn owner_order(&self, key: &str) -> Vec<&Conductor> {
        owner_order(&self.conductors, key, &self.degraded_qpids)
    }

    /// The conductor that owns `key`, or `None` when every row is degraded.
    pub fn resolve(&self, key: &str) -> Option<&Conductor> {
        self.owner_order(key).into_iter().next()
    }

    /// The mesh KV URL for a row: `codEntry/<cip>`, as `conductorCodUrl` builds
    /// it.
    pub fn cod_url(&self, conductor: &Conductor) -> Option<String> {
        let base = self.cod_entry.as_deref()?.trim_end_matches('/');
        if base.is_empty() {
            return None;
        }
        Some(format!("{base}/{}", conductor.cip))
    }

    /// The row's own entry deployment.
    pub fn entry_url(conductor: &Conductor) -> String {
        format!("https://{}", conductor.vercel)
    }
}

// PROTOCOLS.md section 5.4 publishes this grammar: single hyphens between alphanumeric segments.
fn is_valid_cip(cip: &str) -> bool {
    cip.strip_prefix("cip-").is_some_and(|rest| {
        !rest.is_empty()
            && rest.split('-').all(|seg| {
                !seg.is_empty()
                    && seg
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
            })
    })
}

fn is_valid_qpid(qpid: &str) -> bool {
    qpid.strip_prefix("QPID-")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

/// FNV-1a/32 over the UTF-8 bytes of `input`. Integer-only arithmetic, so every
/// port of the coordinate agrees without negotiating float rounding.
pub fn fnv1a32(input: &str) -> u32 {
    let mut h = FNV_OFFSET_BASIS_32;
    for b in input.as_bytes() {
        h ^= u32::from(*b);
        h = h.wrapping_mul(FNV_PRIME_32);
    }
    h
}

/// murmur3's 32-bit finalizer: avalanche over all 32 bits.
pub fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// Rendezvous score for one `(key, conductor, weight-slot)` triple.
///
/// The slot is framed first and the fields are separated by NUL. FNV-1a is
/// linear in its final byte, so a trailing slot made a weight-2 row's two slots
/// differ by the constant prime instead of looking independent; the estate's
/// measurements put that at 128 of 2000 keys won instead of the 222 two slots
/// entitle the row to.
pub fn hrw(key: &str, cip: &str, slot: u32) -> u32 {
    let mut input = String::with_capacity(cip.len() + key.len() + 4);
    input.push_str(&slot.to_string());
    input.push('\0');
    input.push_str(cip);
    input.push('\0');
    input.push_str(key);
    fmix32(fnv1a32(&input))
}

/// Slots a row contributes: `weight`, floored at one.
pub fn slot_count(weight: u32) -> u32 {
    if weight > 1 {
        weight
    } else {
        1
    }
}

/// Order over `(score, cip)` pairs: higher score first, then `cip` ascending.
///
/// Naming the comparator keeps the total-order claim testable. Two slots of one
/// row produce equal scores and equal `cip`, so no row set can expose the
/// tie-break through `owner_order` alone.
fn score_order(a: &(u32, &str, &Conductor), b: &(u32, &str, &Conductor)) -> std::cmp::Ordering {
    b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1))
}

/// Every conductor that may serve `key`, best first, one entry per weight slot.
///
/// `degraded_qpids` is matched against [`Conductor::qpid`], not against `cip`,
/// because that is the field the mesh's own callers pass.
pub fn owner_order<'a>(
    conductors: &'a [Conductor],
    key: &str,
    degraded_qpids: &HashSet<String>,
) -> Vec<&'a Conductor> {
    let mut scored: Vec<(u32, &'a str, &'a Conductor)> = Vec::new();
    for c in conductors {
        if degraded_qpids.contains(&c.qpid) {
            continue;
        }
        for slot in 0..slot_count(c.weight) {
            scored.push((hrw(key, &c.cip, slot), c.cip.as_str(), c));
        }
    }
    scored.sort_by(score_order);
    scored.into_iter().map(|(_, _, c)| c).collect()
}

/// The conductor that owns `key`, or `None` when every row is degraded.
pub fn resolve<'a>(
    conductors: &'a [Conductor],
    key: &str,
    degraded_qpids: &HashSet<String>,
) -> Option<&'a Conductor> {
    owner_order(conductors, key, degraded_qpids)
        .into_iter()
        .next()
}

/// Lowercase hex sha256, the form the mesh publishes in `x-cr8-digest`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

#[cfg(feature = "gateway")]
pub mod gateway;

#[cfg(test)]
mod tests;
