// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! Fetch one registry from a gateway the operator started, through this crate's own reader.
//!
//! `registry-probe` reads a document the caller already holds and grades the parse and the pin. It
//! opens no socket, so the rules in `crates/cod-client/src/gateway.rs` — which host is acceptable,
//! which status counts as an answer, which framing the reader honours and the byte cap it applies —
//! are never exercised by it against a live service. `docs/cod-integration-plan.md` section 7
//! records that gap: no read called `fetch_registry` against a gateway. This example is that read.
//! It calls `cod_client::gateway::fetch_registry`, so those rules stay the crate's own and no shell
//! pattern becomes a second copy of one.
//!
//! It prints the line set `registry-probe` prints, minus `bytes`: `fetch_registry` returns a
//! `Registry` and not the body it fetched, so there is no count to print, and fetching the body a
//! second time would be a second request under a second copy of the framing rule.
//!
//! One state differs from the file probe's. `fetch_registry` can refuse before it holds any body —
//! a URL it cannot parse, a host that is not loopback, a transport or a socket failure — so on that
//! path a pin is not merely ungraded but ungradable, and `pin` reads `not-graded` rather than
//! `not-supplied`. Every other state means what it means in `registry-probe`: the digest is compared
//! before the document rules, so `accepted` names bytes a well-formed pin accepted that a document
//! rule then refused.
//!
//! It prints no URL, which may name a host, no conductor name, no domain, no address and no digest.
//! `Error`'s own `Display` carries a cip or a qpid, so `rule` names the variant and nothing else.
//!
//! Usage:
//!   cargo run -p cod-client --example gateway-probe --locked --features gateway -- <url> [pin]
//!
//! Exit 0 once the reader was called and produced an outcome, whether that outcome parsed or was
//! refused, and 2 when the URL argument was missing. A missing argument is a usage error and not a
//! reading, so it exits differently from a refusal the reader itself made.

use cod_client::gateway::fetch_registry;
use cod_client::Error;
use std::process::exit;

/// Name an error variant without its payload, which is where the identifiers live. The match is
/// exhaustive over a closed enum, so a variant added to `Error` fails this example and
/// `registry-probe` at compile time rather than letting the two print a different label for one
/// variant.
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
    let url = match args.next() {
        Some(u) => u,
        None => {
            eprintln!("usage: gateway-probe <url> [pin]");
            exit(2);
        }
    };
    let pin = args.next();

    let outcome = match pin.as_deref() {
        Some(p) => fetch_registry(&url, Some(p)),
        None => fetch_registry(&url, None),
    };

    // The four variants below are the ones `fetch_registry` can return before it holds a body.
    let pin_state = match &outcome {
        Ok(_) if pin.is_some() => "pass",
        Ok(_) => "not-supplied",
        Err(Error::BadDigestHex(_)) => "bad-hex",
        Err(Error::UnsupportedUrl(_))
        | Err(Error::NotLoopback(_))
        | Err(Error::Transport(_))
        | Err(Error::Io(_)) => "not-graded",
        Err(Error::DigestMismatch { .. }) => "refused",
        Err(_) if pin.is_some() => "accepted",
        Err(_) => "not-supplied",
    };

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
