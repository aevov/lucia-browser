// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! Reading `.q` names: what a record says, and whether these bytes are what a key authorised.
//!
//! Four layers, in the order a page is graded.
//!
//! * [`codec`] walks the [`layout`] tables and turns record bytes into fields. The version byte
//!   picks the table, so a record written for a layout this crate does not carry is refused rather
//!   than read at the wrong positions.
//! * [`schnorr`] verifies BIP-340 signatures over secp256k1, and [`trust`] applies the record rules
//!   to decide a state: `unsigned`, `digest`, `trusted`, or one of the named refusals between them.
//! * [`proxy`] speaks to the operator's local forwarder, which is how a name reaches a body at all.
//! * [`query`] speaks the mesh's own name protocol: one `httq_frame_v2` asking for a name, one
//!   answer frame back, and the record inside it graded through the same [`trust`] rules.
//!
//! Nothing here holds a secret. A record's signature is checked against a *public* key the operator
//! pins, and the private half stays on the node that publishes — a browser that could sign a record
//! would be a browser whose key file is readable by whatever else can read its disk. The consequence
//! is stated in [`trust::Trust::empty`]: with no pinned key, the best grade available is `digest`,
//! which reports that the bytes match what one gateway said it would serve and nothing more.
//!
//! ```no_run
//! use qns_client::trust::{classify, ClassifyInput, Headers, Trust};
//!
//! let bytes = b"index".to_vec();
//! let headers = Headers::from_pairs([("x-cr8-digest", qns_client::digest_hex(&bytes))]);
//! let v = classify(&ClassifyInput {
//!     bytes: &bytes,
//!     headers: &headers,
//!     trust: &Trust::empty(),
//!     now: 1_700_000_000,
//!     name: Some("spu"),
//! });
//! assert_eq!(v.state.name(), "digest");
//! ```

pub mod codec;
pub mod curve;
pub mod field;
pub mod layout;
pub mod proxy;
pub mod query;
pub mod schnorr;
pub mod trust;

#[cfg(test)]
mod tests;

pub use codec::{decode, decode_any, err_line, ok_line, Decoded, Error as CodecError, Fail};
pub use layout::{Layout, RECORD_LAYOUTS, RECORD_TYPES, TARGET_KINDS};
pub use query::{
    build_answer, build_frame, build_query, frame_branch, interpret, qik, qik_hex, resolve_at,
    Answer, Frame, Resolution, CT_ANSWER, CT_QUERY, CT_REFUSED,
};
pub use schnorr::{qns_record_digest, tagged_hash, verify_schnorr, Refusal};
pub use trust::{classify, verify_content_record, ClassifyInput, State, Trust};

use sha2::{Digest, Sha256};

/// SHA-256 of a body, the value `x-cr8-digest` carries and the check a `digest` grade is built on.
pub fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// The lowercase hex of a digest, which is the form both the header and the verifier compare.
pub fn digest_hex(bytes: &[u8]) -> String {
    hex::encode(digest(bytes))
}
