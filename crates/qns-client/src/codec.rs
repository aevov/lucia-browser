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
//! There is no encoder in this crate. Lucia reads records and verifies them; producing one needs
//! the publisher's key, which the browser deliberately never holds.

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
    if charset != Charset::DomainLabel {
        return Ok(());
    }
    for &c in p {
        let ok =
            c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'.' || c == b'-' || c == b'_';
        if !ok {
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
