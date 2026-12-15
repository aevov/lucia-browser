// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! This crate's own read of a record file, printed as one tab-separated line per command.
//!
//! `tools/qns-parity.mjs` feeds it the record fixtures whose expectations come from
//! `specs/qns/fixtures*/manifest.json`, and diffs these lines against them. Nothing here decides
//! what is correct: the probe states what `qns-client` concludes, and the script supplies the
//! numbers the schema generator recorded.
//!
//! Four commands, one per line of the input file:
//!
//! * `layout <name>` — the sizes the field table adds up, its digest tag and its signature width.
//! * `decode <path> [table]` — the codec's own `OK`/`ERR` line. With no table it asks
//!   `decode_any`, which for bytes no layout accepts reports the first candidate's rule; the
//!   optional `qns_record_v1`/`qns_record_v2` argument states which table the row was graded
//!   against instead.
//! * `span <path>` — the signed span's length and bytes, the `sig_len` the header states, the
//!   signature body, the layout name, and the tagged digest of the span.
//! * `verify <path> <pubkey-hex>` — the BIP-340 verdict for that span under that key, with the span
//!   length and digest the verification ran on.
//!
//! Paths are tab-terminated because a checkout may sit under a directory with spaces in it.

use qns_client::{codec, schnorr};
use std::io::Write;

fn hex(bytes: &[u8]) -> String {
    hex::encode(bytes)
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap_or(0))
        .collect()
}

/// Read, decode and hand the record to one of the three readers, so all three report the same
/// refusal for bytes no layout accepts.
fn main() {
    let script = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: record-probe <commands-file>");
            std::process::exit(2);
        }
    };
    let text = std::fs::read_to_string(&script).unwrap_or_else(|e| {
        eprintln!("cannot read {script}: {e}");
        std::process::exit(2);
    });

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut failures = 0usize;

    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let mut parts = line.split('\t');
        let kind = parts.next().unwrap_or("");
        if kind == "layout" {
            let name = parts.next().unwrap_or("");
            let l = match name {
                "qns_record_v1" => &qns_client::layout::RECORD_V1,
                "qns_record_v2" => &qns_client::layout::RECORD_V2,
                _ => {
                    writeln!(out, "LAYOUT\t{name}\tno_such_table").unwrap();
                    failures += 1;
                    continue;
                }
            };
            writeln!(
                out,
                "LAYOUT\t{name}\t{}\t{}\t{}\t{}\t{}\t{}",
                l.header_len,
                l.max_bytes,
                l.signed_max,
                l.sign_tag,
                l.signature_len,
                l.fields.len()
            )
            .unwrap();
            continue;
        }
        let path = match parts.next() {
            Some(p) => p,
            None => {
                writeln!(out, "ERROR\t{line}\tmissing_path").unwrap();
                failures += 1;
                continue;
            }
        };
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                writeln!(out, "{kind}\t{path}\tunreadable\t{e}").unwrap();
                failures += 1;
                continue;
            }
        };
        // A `decode` row may name the table the fixture's generator graded it against, which is not
        // always the table `decode_any` would describe it with: a record no layout accepts is
        // reported by the first candidate, so a version-2 mutant prints a version-1 rule there.
        // The same optional field carries a `verify` row's public key, so it is read once here and
        // interpreted per command below.
        let arg = parts.next().unwrap_or("");
        let pk_hex = if kind == "verify" { arg } else { "" };
        let table = if kind == "decode" && !arg.is_empty() {
            arg
        } else {
            "any"
        };
        let chosen: Option<&'static qns_client::layout::Layout> = match table {
            "any" => None,
            "qns_record_v1" => Some(&qns_client::layout::RECORD_V1),
            "qns_record_v2" => Some(&qns_client::layout::RECORD_V2),
            other => {
                writeln!(out, "DECODE\t{path}\tunknown_table\t{other}").unwrap();
                failures += 1;
                continue;
            }
        };
        let decoded: Result<
            (codec::Decoded, &'static qns_client::layout::Layout),
            (&'static qns_client::layout::Layout, codec::Fail),
        > = match chosen {
            Some(l) => codec::decode(l, &bytes).map(|d| (d, l)).map_err(|f| (l, f)),
            None => codec::decode_any(&bytes),
        };
        match (kind, decoded) {
            ("decode", Ok((d, l))) => {
                writeln!(out, "DECODE\t{path}\t{}", codec::ok_line(l, &d)).unwrap();
            }
            ("decode", Err((l, f))) => {
                writeln!(out, "DECODE\t{path}\t{}", codec::err_line(l, &f)).unwrap();
            }
            ("span", Ok((d, l))) => {
                let span = d.signed_span();
                let digest = schnorr::qns_record_digest(span, l.sign_tag);
                let sig_len_field = d.value(l, "sig_len").unwrap_or(0);
                let sig = d.bytes(l, "sig").unwrap_or(&[]);
                writeln!(
                    out,
                    "SPAN\t{path}\t{}\t{}\t{}\t{sig_len_field}\t{}\t{}\t{}",
                    l.name,
                    span.len(),
                    hex(span),
                    sig.len(),
                    hex(sig),
                    hex(&digest)
                )
                .unwrap();
            }
            ("span", Err((l, f))) => {
                writeln!(out, "SPAN\t{path}\tERR\t{}", codec::err_line(l, &f)).unwrap();
            }
            ("verify", Ok((d, l))) => {
                let span = d.signed_span();
                let sig = d.bytes(l, "sig").unwrap_or(&[]);
                let o = schnorr::verify_record_span(span, sig, &unhex(pk_hex), l.sign_tag);
                let verdict = if o.ok {
                    "OK".to_string()
                } else {
                    o.why.to_string()
                };
                writeln!(
                    out,
                    "VERIFY\t{path}\t{pk_hex}\t{verdict}\t{}\t{}",
                    o.span_len,
                    hex(&o.digest)
                )
                .unwrap();
            }
            ("verify", Err((l, f))) => {
                writeln!(
                    out,
                    "VERIFY\t{path}\t{pk_hex}\tERR\t{}",
                    codec::err_line(l, &f)
                )
                .unwrap();
            }
            (other, _) => {
                writeln!(out, "ERROR\t{other}\tunknown_command").unwrap();
                failures += 1;
            }
        }
    }
    let _ = out.flush();
    if failures > 0 {
        eprintln!("{failures} command line(s) could not be run");
    }
}
