// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! Read one registry document the operator holds, and report what this crate's own rules say.
//!
//! `docs/cod-integration-plan.md` section 7 records that a live conductor read needs a gateway the
//! operator starts, and that starting one is a step this repository cannot take. The half that
//! needs no gateway is the parse and the verify: whether the document the operator's tooling
//! derives passes `Registry::from_json`, and whether a digest pin is honoured. This example runs
//! that half over a file named on the command line and prints rule labels and counts.
//!
//! It prints no conductor name, no domain, no address and no digest. The document carries
//! production identities, and `Error`'s own `Display` carries a cip or a qpid, so `label` below
//! names the variant and nothing else. A digest is a claim the operator carries, and printing one
//! would put the operator's release record into any log that holds this probe's output.
//!
//! Usage: cargo run -p cod-client --example registry-probe --locked -- <document.json> [pin]
//!
//! With a second argument the bytes are checked against that pin and a mismatch reports as
//! `pin refused`. With one argument no pin is graded, and the line reads `pin not-supplied`, which
//! shows the document parses and validates and says nothing about an independent record of it.
//! Exit 0 once the file was read, 2 when it was not.

use cod_client::{Error, Registry};
use std::process::exit;

/// Name an error variant without its payload, which is where the identifiers live.
fn label(err: &Error) -> &'static str {
    match err {
        Error::MissingCoordinate => "missing-coordinate",
        Error::MissingVersion => "missing-version",
        Error::UnsupportedCoordinate { .. } => "unsupported-coordinate",
        Error::UnsupportedVersion { .. } => "unsupported-version",
        Error::NoConductors => "no-conductors",
        Error::BadCip(_) => "bad-cip",
        Error::BadQpid(_) => "bad-qpid",
        Error::ZeroWeight(_) => "zero-weight",
        Error::DuplicateCip(_) => "duplicate-cip",
        Error::DuplicateQpid(_) => "duplicate-qpid",
        Error::RingMismatch { .. } => "ring-mismatch",
        Error::DegradedCipUnknown(_) => "degraded-cip-unknown",
        Error::MalformedJson(_) => "malformed-json",
        Error::BadDigestHex(_) => "bad-digest-hex",
        Error::DigestMismatch { .. } => "digest-mismatch",
        Error::UnsupportedUrl(_) => "unsupported-url",
        Error::NotLoopback(_) => "not-loopback",
        Error::Transport(_) => "transport",
        Error::Io(_) => "io",
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = match args.next() {
        Some(p) => p,
        None => {
            eprintln!("usage: registry-probe <document.json> [pin]");
            exit(2);
        }
    };
    let pin = args.next();

    let src = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("the document was not readable: {}", e.kind());
            exit(2);
        }
    };

    let outcome = match pin.as_deref() {
        Some(p) => Registry::from_json_verified(&src, p),
        None => Registry::from_json(&src),
    };

    let pin_state = match &outcome {
        Ok(_) if pin.is_some() => "pass",
        Ok(_) => "not-supplied",
        Err(Error::BadDigestHex(_)) => "bad-hex",
        Err(Error::DigestMismatch { .. }) => "refused",
        Err(_) if pin.is_some() => "accepted",
        Err(_) => "not-supplied",
    };

    println!("bytes\t{}", src.len());
    println!("pin\t{pin_state}");
    match &outcome {
        Ok(reg) => {
            println!("parse\tpass");
            println!("conductors\t{}", reg.conductors.len());
            match reg.ring.as_ref() {
                Some(ring) => println!("ring\t{}", ring.len()),
                None => println!("ring\tabsent"),
            }
        }
        Err(e) => {
            println!("parse\tfail");
            println!("rule\t{}", label(e));
        }
    }
}
