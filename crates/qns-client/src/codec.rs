// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! Reading a record: walk [`crate::layout`]'s tables and refuse the bytes that do not satisfy them.
//!
//! The order of the checks is part of the contract. A buffer can break two rules at once — a
//! record whose `sig_len` exceeds 4096 and whose bytes also run short — and the first refusal
//! named is the one an operator reads in a log. The order here is the order the host gateway's
//! verifier uses, so a record refused on this side for `length_max` is refused on that side for
//! `length_max` too.
//!
//! [`encode`] writes the bytes back. That is not a signing path: it frames a query, and it restates
//! bytes this crate was given so a grade can ask whether the read model is closed. Producing a
//! record's signature needs the publisher's key, which the browser deliberately never holds.

use crate::layout::{Charset, Field, Kind, Layout};

/// The field index reported when a refusal is about the buffer rather than one field.
pub const NO_FIELD: usize = usize::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    HeaderTruncated,
    MustEqual,
    EnumRange,
    LengthMax,
    LengthMin,
    MustMatch,
    BodyTruncated,
    TrailingBytes,
    Charset,
    BadInput,
}

impl Error {
    /// The name a refusal carries on the wire and in a log, so a grade is comparable across the
    /// three readers of a record rather than restated at each call site.
    pub fn name(self) -> &'static str {
        match self {
            Error::HeaderTruncated => "header_truncated",
            Error::MustEqual => "must_equal",
            Error::EnumRange => "enum_range",
            Error::LengthMax => "length_max",
            Error::LengthMin => "length_min",
            Error::MustMatch => "must_match",
            Error::BodyTruncated => "body_truncated",
            Error::TrailingBytes => "trailing_bytes",
            Error::Charset => "charset",
            Error::BadInput => "bad_input",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Fail {
    pub err: Error,
    pub field: usize,
}

impl Fail {
    fn at(err: Error, field: usize) -> Fail {
        Fail { err, field }
    }

    fn buffer(err: Error) -> Fail {
        Fail {
            err,
            field: NO_FIELD,
        }
    }

    /// The schema id of the field a refusal names, or `-` for a buffer-level refusal.
    pub fn field_name(&self, l: &Layout) -> &'static str {
        l.fields.get(self.field).map(|f| f.id).unwrap_or("-")
    }
}

/// A record read from a caller's buffer. `v` holds every header scalar (and, for a body, the
/// length that body turned out to have); `p` holds every body and every fixed header field.
#[derive(Debug)]
pub struct Decoded<'a> {
    pub v: Vec<u64>,
    pub p: Vec<&'a [u8]>,
    base: &'a [u8],
    pub header_len: usize,
    pub total: usize,
    pub signed_len: usize,
}

impl<'a> Decoded<'a> {
    pub fn value(&self, l: &Layout, id: &str) -> Option<u64> {
        l.field(id).map(|i| self.v[i])
    }

    pub fn bytes(&self, l: &Layout, id: &str) -> Option<&'a [u8]> {
        l.field(id).map(|i| self.p[i])
    }

    /// The bytes a signature covers: the header and every signed body. One contiguous prefix,
    /// because the unsigned body is last in both layouts.
    pub fn signed_span(&self) -> &'a [u8] {
        &self.base[..self.signed_len]
    }
}

fn load_le(p: &[u8], n: usize) -> u64 {
    let mut v = 0u64;
    for (i, b) in p.iter().take(n).enumerate() {
        v |= (*b as u64) << (8 * i);
    }
    v
}

/// The write half of [`load_le`]: the same little-endian order the schema's `endianness` states.
fn store_le(p: &mut [u8], n: usize, mut v: u64) {
    for slot in p.iter_mut().take(n) {
        *slot = (v & 0xff) as u8;
        v >>= 8;
    }
}

fn check_scalar(f: &Field, v: u64) -> Result<(), Error> {
    if let Some(want) = f.must_equal {
        if v != want {
            return Err(Error::MustEqual);
        }
    }
    if f.enum_count != 0 && v >= f.enum_count as u64 {
        return Err(Error::EnumRange);
    }
    if f.measures >= 0 {
        if f.size != 0 && v > f.size as u64 {
            return Err(Error::LengthMax);
        }
        if v < f.min as u64 {
            return Err(Error::LengthMin);
        }
    }
    Ok(())
}

fn check_charset(charset: Charset, p: &[u8]) -> Result<(), Error> {
    let accepts = |c: u8| match charset {
        Charset::None => true,
        Charset::DomainLabel => {
            c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'.' || c == b'-' || c == b'_'
        }
        Charset::Mime => (0x20..=0x7e).contains(&c),
        Charset::HexLower => c.is_ascii_digit() || (b'a'..=b'f').contains(&c),
    };
    if charset == Charset::None {
        return Ok(());
    }
    for &c in p {
        if !accepts(c) {
            return Err(Error::Charset);
        }
    }
    Ok(())
}

/// The width rule: a length field that names a discriminator must hold exactly the width that
/// discriminator requires. This is what makes a QIK and an IPv4 unreadable as each other.
fn check_match(l: &Layout, f: &Field, val: &[u64], own: u64) -> Result<(), Error> {
    if f.agrees_with < 0 {
        return Ok(());
    }
    let kind = &l.fields[f.agrees_with as usize];
    let k = val[f.agrees_with as usize];
    if k >= f.widths.len() as u64 || k >= kind.enum_count as u64 {
        return Err(Error::EnumRange);
    }
    if own != f.widths[k as usize] as u64 {
        return Err(Error::MustMatch);
    }
    Ok(())
}

pub fn decode<'a>(l: &Layout, buf: &'a [u8]) -> Result<Decoded<'a>, Fail> {
    let n = l.fields.len();
    let mut d = Decoded {
        v: vec![0; n],
        p: vec![&[][..]; n],
        base: buf,
        header_len: l.header_len,
        total: buf.len(),
        signed_len: 0,
    };
    if buf.is_empty() {
        return Err(Fail::buffer(Error::BadInput));
    }
    if buf.len() < l.header_len {
        return Err(Fail::buffer(Error::HeaderTruncated));
    }

    for (i, f) in l.fields.iter().enumerate() {
        if !f.in_header {
            continue;
        }
        if f.kind == Kind::Fixed {
            let end = f.offset as usize + f.size as usize;
            d.p[i] = &buf[f.offset as usize..end];
            d.v[i] = f.size as u64;
            continue;
        }
        let v = load_le(&buf[f.offset as usize..], field_width(f));
        check_scalar(f, v).map_err(|e| Fail::at(e, i))?;
        d.v[i] = v;
    }

    for (i, f) in l.fields.iter().enumerate() {
        check_match(l, f, &d.v, d.v[i]).map_err(|e| Fail::at(e, i))?;
    }

    let mut pos = l.header_len;
    let mut signed_end = l.header_len;
    for (i, f) in l.fields.iter().enumerate() {
        if f.in_header {
            continue;
        }
        if f.length_of < 0 {
            return Err(Fail::buffer(Error::BadInput));
        }
        let declared = d.v[f.length_of as usize];
        if declared > f.size as u64 {
            return Err(Fail::at(Error::LengthMax, i));
        }
        let len = declared as usize;
        if len > buf.len() - pos {
            return Err(Fail::at(Error::BodyTruncated, i));
        }
        check_charset(f.charset, &buf[pos..pos + len]).map_err(|e| Fail::at(e, i))?;
        d.p[i] = &buf[pos..pos + len];
        d.v[i] = len as u64;
        pos += len;
        if f.signed {
            signed_end = pos;
        }
    }
    if pos != buf.len() {
        return Err(Fail::buffer(Error::TrailingBytes));
    }
    d.signed_len = signed_end;
    Ok(d)
}

fn field_width(f: &Field) -> usize {
    match f.kind {
        Kind::U8 => 1,
        Kind::U16 => 2,
        Kind::U32 => 4,
        Kind::U64 => 8,
        Kind::Fixed => f.size as usize,
        Kind::Bytes => 0,
    }
}

/// Read a record with the layout its own bytes ask for. The version field is the discriminator:
/// both record tables declare it in the header with a value they require, and the header scan
/// enforces that value, so the table that accepts a record is the one whose version the bytes
/// satisfy. The refusal returned for bytes no layout accepts is the first candidate's, which is
/// the rule a record shaped like the oldest supported version breaks.
pub fn decode_any(buf: &[u8]) -> Result<(Decoded<'_>, &'static Layout), (&'static Layout, Fail)> {
    let mut first: Option<(&'static Layout, Fail)> = None;
    for l in crate::layout::RECORD_LAYOUTS {
        match decode(l, buf) {
            Ok(d) => return Ok((d, l)),
            Err(f) => {
                if first.is_none() {
                    first = Some((l, f));
                }
            }
        }
    }
    match first {
        Some(r) => Err(r),
        // Reached only if the layout list loses both record tables, which `layout.rs`'s own test
        // refuses. A list with no record in it is a build defect, not an answer about these bytes.
        None => unreachable!("the record layout list carries no record"),
    }
}

/// The refusal in the one-line form both the gateway log and the parity instrument compare:
/// `ERR <layout> <rule> <field>`.
pub fn err_line(l: &Layout, e: &Fail) -> String {
    format!("ERR {} {} {}", l.name, e.err.name(), e.field_name(l))
}

/// The acceptance in the matching form: `OK <layout> <total> field=value;...`, with a scalar in
/// decimal and every body and fixed field in hex. A record is then comparable to the gateway's
/// verifier by one string, and a panel can print what it read without naming each field.
pub fn ok_line(l: &Layout, d: &Decoded) -> String {
    let mut parts = Vec::with_capacity(l.fields.len());
    for (i, f) in l.fields.iter().enumerate() {
        let value = if f.in_header && f.kind != Kind::Fixed {
            d.v[i].to_string()
        } else {
            hex::encode(d.p[i])
        };
        parts.push(format!("{}={}", f.id, value));
    }
    format!("OK {} {} {}", l.name, d.total, parts.join(";"))
}

/// What [`encode`] has to write: one slot per field of the table, a scalar in `v` for a numeric
/// header field and bytes in `p` for every body and every fixed header field.
pub struct Encoded {
    pub v: Vec<u64>,
    pub p: Vec<Vec<u8>>,
}

impl Encoded {
    pub fn new(l: &Layout) -> Encoded {
        Encoded {
            v: vec![0u64; l.fields.len()],
            p: vec![Vec::new(); l.fields.len()],
        }
    }
}

/// Write a frame or a record. The check order is [`decode`]'s, so bytes this function accepts are
/// bytes this function reads back with the same field values.
///
/// The length fields are not arguments: each takes its value from the body it measures, so a caller
/// cannot state a prefix that lies about its payload. A body longer than its declared ceiling, and
/// a total longer than the table's `max_bytes`, are refused rather than truncated.
///
/// This is not a signing path. It writes the bytes; the signature over them comes from the node that
/// holds the key, which is why the record tables' `sig` body is normally left empty here and the
/// frame table has no digest domain at all.
pub fn encode(l: &Layout, in_: &Encoded, buf: &mut [u8]) -> Result<usize, Fail> {
    let n = l.fields.len();
    if in_.v.len() != n || in_.p.len() != n {
        return Err(Fail::buffer(Error::BadInput));
    }
    let mut val = vec![0u64; n];
    let mut total = l.header_len;

    for (i, f) in l.fields.iter().enumerate() {
        if f.in_header {
            if f.kind == Kind::Fixed && in_.p[i].len() != f.size as usize {
                return Err(Fail::at(Error::BadInput, i));
            }
            if f.kind != Kind::Fixed {
                val[i] = load_le(&in_.v[i].to_le_bytes(), field_width(f));
            }
            continue;
        }
        if f.length_of < 0 {
            return Err(Fail::buffer(Error::BadInput));
        }
        if in_.p[i].len() > f.size as usize {
            return Err(Fail::at(Error::LengthMax, i));
        }
        if in_.p[i].len() < f.min as usize {
            return Err(Fail::at(Error::LengthMin, i));
        }
        total += in_.p[i].len();
    }

    for (i, f) in l.fields.iter().enumerate() {
        if !f.in_header || f.kind == Kind::Fixed {
            continue;
        }
        if f.measures >= 0 {
            val[i] = in_.p[f.measures as usize].len() as u64;
        }
    }

    for (i, f) in l.fields.iter().enumerate() {
        if f.in_header && f.kind != Kind::Fixed {
            check_scalar(f, val[i]).map_err(|e| Fail::at(e, i))?;
        }
    }
    for (i, f) in l.fields.iter().enumerate() {
        check_match(l, f, &val, val[i]).map_err(|e| Fail::at(e, i))?;
    }
    for (i, f) in l.fields.iter().enumerate() {
        if !f.in_header {
            check_charset(f.charset, &in_.p[i]).map_err(|e| Fail::at(e, i))?;
        }
    }

    if total > buf.len() || total > l.max_bytes {
        return Err(Fail::buffer(Error::BadInput));
    }

    for (i, f) in l.fields.iter().enumerate() {
        if !f.in_header {
            continue;
        }
        let o = f.offset as usize;
        if f.kind == Kind::Fixed {
            buf[o..o + f.size as usize].copy_from_slice(&in_.p[i]);
        } else {
            store_le(&mut buf[o..], field_width(f), val[i]);
        }
    }
    let mut pos = l.header_len;
    for (i, f) in l.fields.iter().enumerate() {
        if f.in_header {
            continue;
        }
        buf[pos..pos + in_.p[i].len()].copy_from_slice(&in_.p[i]);
        pos += in_.p[i].len();
    }
    Ok(pos)
}

/// [`encode`] with the buffer sized from the table, for a caller that has the fields and not the
/// allocation.
pub fn encode_vec(l: &Layout, in_: &Encoded) -> Result<Vec<u8>, Fail> {
    let mut buf = vec![0u8; l.max_bytes];
    let n = encode(l, in_, &mut buf)?;
    buf.truncate(n);
    Ok(buf)
}
