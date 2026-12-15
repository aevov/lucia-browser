// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! The QNS record layouts, as data rather than as positions typed at each read.
//!
//! A record is a fixed header followed by variable bodies whose lengths the header states. The
//! two versions differ by one header field: `qns_record_v2` carries the 32-byte `pq_bind`
//! commitment after `sig_len`, which moves every body 32 bytes later. A reader that assumes one
//! version's positions and meets the other takes the first 32 bytes of `pq_bind` for the start of
//! the name, so the version byte decides the table and nothing else does.
//!
//! The ceilings here are the format's, and the sizes a decoder reports are derived from them
//! rather than written beside them: `header_len` is the sum of the header field widths,
//! `max_bytes` is that plus every body ceiling, and `signed_max` drops the unsigned body. A new
//! field joins a table and the numbers move on their own.

use Kind::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    U8,
    U16,
    U32,
    U64,
    /// A header field of a stated width, read as bytes rather than as a number.
    Fixed,
    /// A body whose length the paired header field carries.
    Bytes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Charset {
    None,
    /// Lowercase letters, digits, dot, hyphen and underscore: what a name body may hold.
    DomainLabel,
}

/// The `target_kind` values in table order, and the `target_len` each one requires. This is the
/// rule that replaces the kernel's earlier 20-byte `address[20]`, which carried an IPv4 and a
/// QIK in the same undistinguished bytes.
pub const TARGET_KINDS: [&str; 5] = ["none", "ipv4", "cip", "qik", "gateway"];
static TARGET_WIDTHS: [u8; 5] = [0, 4, 32, 32, 32];

/// The `record_type` values in table order. A value outside this range is refused before any
/// body is read, so a name can never be classified by an out-of-range tag.
pub const RECORD_TYPES: [&str; 5] = ["root", "api", "cdn", "txt", "redirect"];

const NO_REF: i16 = -1;

#[derive(Clone, Copy, Debug)]
pub struct Field {
    pub id: &'static str,
    pub kind: Kind,
    /// Byte position in the header. Bodies are read sequentially, so a body's offset is unused.
    pub offset: u16,
    /// For a `Fixed` field, its width. For a length field or a body, its ceiling.
    pub size: u16,
    pub min: u32,
    pub must_equal: Option<u64>,
    pub enum_count: u16,
    /// A length field names the body it measures.
    pub measures: i16,
    /// A body names the header field that carries its length.
    pub length_of: i16,
    /// The discriminator a length must agree with, and the width table to ask.
    pub agrees_with: i16,
    pub widths: &'static [u8],
    pub charset: Charset,
    /// Whether this field's bytes fall inside the span a signature covers.
    pub signed: bool,
    pub in_header: bool,
}

const fn field_width(f: &Field) -> usize {
    match f.kind {
        U8 => 1,
        U16 => 2,
        U32 => 4,
        U64 => 8,
        Fixed => f.size as usize,
        Bytes => 0,
    }
}

/// `header_len`, `max_bytes` and `signed_max`, added up from the table that declares them.
const fn derive(fields: &[Field]) -> (usize, usize, usize) {
    let mut header = 0usize;
    let mut total = 0usize;
    let mut signed = 0usize;
    let mut i = 0;
    while i < fields.len() {
        let f = &fields[i];
        if f.in_header {
            let w = field_width(f);
            header += w;
            total += w;
            signed += w;
        } else {
            total += f.size as usize;
            if f.signed {
                signed += f.size as usize;
            }
        }
        i += 1;
    }
    (header, total, signed)
}

#[derive(Debug)]
pub struct Layout {
    pub name: &'static str,
    pub fields: &'static [Field],
    /// The BIP-340 label the record's digest is taken under. `qns_record_v2` states the same
    /// string: the version is already inside the span, so the tag names a hash domain and not a
    /// record version.
    pub sign_tag: &'static str,
    /// The width `sig_len` must hold for a signature to be handed to the curve.
    pub signature_len: u16,
    pub header_len: usize,
    pub max_bytes: usize,
    pub signed_max: usize,
}

const fn header(id: &'static str, kind: Kind, offset: u16, size: u16, measures: i16) -> Field {
    Field {
        id,
        kind,
        offset,
        size,
        min: 0,
        must_equal: None,
        enum_count: 0,
        measures,
        length_of: NO_REF,
        agrees_with: NO_REF,
        widths: &[],
        charset: Charset::None,
        signed: true,
        in_header: true,
    }
}

const fn body(id: &'static str, length_of: i16, max: u16, min: u32, signed: bool) -> Field {
    Field {
        id,
        kind: Bytes,
        offset: 0,
        size: max,
        min,
        must_equal: None,
        enum_count: 0,
        measures: NO_REF,
        length_of,
        agrees_with: NO_REF,
        widths: &[],
        charset: Charset::None,
        signed,
        in_header: false,
    }
}

/// The ten header fields v1 states, then the four bodies. `pq_bind` is absent, which is the whole
/// difference from v2.
static FIELDS_V1: [Field; 14] = {
    let mut f = [header("", U8, 0, 0, NO_REF); 14];

    f[0] = header("version", U8, 0, 0, NO_REF);
    f[0].must_equal = Some(1);

    f[1] = header("record_type", U8, 1, 0, NO_REF);
    f[1].enum_count = RECORD_TYPES.len() as u16;

    f[2] = header("target_kind", U8, 2, 0, NO_REF);
    f[2].enum_count = TARGET_KINDS.len() as u16;

    f[3] = header("flags", U8, 3, 0, NO_REF);
    f[3].must_equal = Some(0);

    f[4] = header("name_len", U8, 4, 63, 10);
    f[4].min = 1;

    f[5] = header("target_len", U8, 5, 32, 11);
    f[5].agrees_with = 2;
    f[5].widths = &TARGET_WIDTHS;

    f[6] = header("ttl", U32, 6, 0, NO_REF);
    f[7] = header("timestamp", U32, 10, 0, NO_REF);

    f[8] = header("owner_len", U8, 14, 32, 12);

    f[9] = header("sig_len", U16, 15, 4096, 13);

    f[10] = body("name", 4, 63, 1, true);
    f[10].charset = Charset::DomainLabel;

    f[11] = body("target", 5, 32, 0, true);
    f[12] = body("owner", 8, 32, 0, true);
    f[13] = body("sig", 9, 4096, 0, false);
    f
};

static FIELDS_V2: [Field; 15] = {
    let mut f = [header("", U8, 0, 0, NO_REF); 15];

    f[0] = header("version", U8, 0, 0, NO_REF);
    f[0].must_equal = Some(2);

    f[1] = header("record_type", U8, 1, 0, NO_REF);
    f[1].enum_count = RECORD_TYPES.len() as u16;

    f[2] = header("target_kind", U8, 2, 0, NO_REF);
    f[2].enum_count = TARGET_KINDS.len() as u16;

    f[3] = header("flags", U8, 3, 0, NO_REF);
    f[3].must_equal = Some(0);

    f[4] = header("name_len", U8, 4, 63, 11);
    f[4].min = 1;

    f[5] = header("target_len", U8, 5, 32, 12);
    f[5].agrees_with = 2;
    f[5].widths = &TARGET_WIDTHS;

    f[6] = header("ttl", U32, 6, 0, NO_REF);
    f[7] = header("timestamp", U32, 10, 0, NO_REF);

    f[8] = header("owner_len", U8, 14, 32, 13);

    f[9] = header("sig_len", U16, 15, 4096, 14);

    f[10] = header("pq_bind", Fixed, 17, 32, NO_REF);

    f[11] = body("name", 4, 63, 1, true);
    f[11].charset = Charset::DomainLabel;

    f[12] = body("target", 5, 32, 0, true);
    f[13] = body("owner", 8, 32, 0, true);
    f[14] = body("sig", 9, 4096, 0, false);
    f
};

pub static RECORD_V1: Layout = Layout {
    name: "qns_record_v1",
    fields: &FIELDS_V1,
    sign_tag: "CR8QNSv1/record",
    signature_len: 64,
    header_len: derive(&FIELDS_V1).0,
    max_bytes: derive(&FIELDS_V1).1,
    signed_max: derive(&FIELDS_V1).2,
};

pub static RECORD_V2: Layout = Layout {
    name: "qns_record_v2",
    fields: &FIELDS_V2,
    sign_tag: "CR8QNSv1/record",
    signature_len: 64,
    header_len: derive(&FIELDS_V2).0,
    max_bytes: derive(&FIELDS_V2).1,
    signed_max: derive(&FIELDS_V2).2,
};

/// The record layouts in the order a decoder tries them. A version 3 schema joins this list and
/// every byte-driven reader above it follows, because the discriminator check is table data.
pub const RECORD_LAYOUTS: [&Layout; 2] = [&RECORD_V1, &RECORD_V2];

impl Layout {
    /// The index of a field by its schema id, or `None` when the layout has no such field. Used
    /// by readers that ask about an optional field — `pq_bind` — instead of assuming a position.
    pub fn field(&self, id: &str) -> Option<usize> {
        self.fields.iter().position(|f| f.id == id)
    }

    /// The declared name of a `record_type` or `target_kind` value, or `None` for a value the
    /// enum does not carry.
    pub fn enum_name(&self, field: usize, value: u64) -> Option<&'static str> {
        let names: &[&str] = match self.fields[field].id {
            "record_type" => &RECORD_TYPES,
            "target_kind" => &TARGET_KINDS,
            _ => return None,
        };
        usize::try_from(value)
            .ok()
            .and_then(|i| names.get(i).copied())
    }
}
