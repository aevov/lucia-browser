// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! Emits the COD coordinate's answers for `testdata/coordinate-vectors.json`.
//!
//! `tools/parity-js.mjs` evaluates the same file against the mesh's own
//! `cod-conductors.js` and prints the same rows; `tools/parity-local.sh` diffs
//! the two. Row order is part of that contract, so both sides walk: the
//! coordinate name, `fnv1aInputs` in order, one `hrw` row per (key, row, slot)
//! triple in file order, then one `order` row per (degraded case, key) pair, then
//! one `slots` row per conductor row. Inputs are hex-encoded so a NUL byte or a
//! tab inside a key stays one field.
//!
//! Usage: cargo run -p cod-client --example coordinate-probe -- <vectors.json>

use std::collections::HashSet;
use std::process::exit;

use serde::Deserialize;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Vectors {
    comment: String,
    rows: Vec<Row>,
    keys: Vec<String>,
    fnv1a_inputs: Vec<String>,
    degraded_cases: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Row {
    qpid: String,
    cip: String,
    weight: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Case {
    id: String,
    by: String,
    names: Vec<String>,
}

fn main() {
    let path = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: coordinate-probe <vectors.json>");
            exit(2);
        }
    };
    let src = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("coordinate-probe: cannot read {path}: {e}");
            exit(2);
        }
    };
    let vectors: Vectors = match serde_json::from_str(&src) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("coordinate-probe: {path} is not a vectors document: {e}");
            exit(2);
        }
    };
    if vectors.comment.is_empty() {
        eprintln!("coordinate-probe: {path} carries no comment; expected the provenance note");
        exit(2);
    }

    let conductors: Vec<cod_client::Conductor> = vectors
        .rows
        .iter()
        .map(|r| cod_client::Conductor {
            qpid: r.qpid.clone(),
            cip: r.cip.clone(),
            domain: String::new(),
            vercel: String::new(),
            internal_cip: String::new(),
            role: String::new(),
            name: String::new(),
            weight: r.weight,
        })
        .collect();

    let first_key = match vectors.keys.first() {
        Some(k) => k,
        None => {
            eprintln!("coordinate-probe: {path} declares no keys");
            exit(2);
        }
    };

    println!("coordinate\t{}", cod_client::COORDINATE);

    for input in &vectors.fnv1a_inputs {
        println!(
            "fnv1a\t{}\t{}",
            hex::encode(input.as_bytes()),
            cod_client::fnv1a32(input)
        );
    }

    for key in &vectors.keys {
        for row in &vectors.rows {
            for slot in 0..cod_client::slot_count(row.weight) {
                println!(
                    "hrw\t{slot}\t{}\t{}\t{}",
                    hex::encode(row.cip.as_bytes()),
                    hex::encode(key.as_bytes()),
                    cod_client::hrw(key, &row.cip, slot)
                );
            }
        }
    }

    for case in &vectors.degraded_cases {
        // The set is always passed as written, whatever field `by` names. A
        // cip-named set is not corrected here: the coordinate skips on qpid in both
        // implementations, so feeding it cip strings grades that keying instead of
        // hiding it behind a set the caller had already translated.
        match case.by.as_str() {
            "none" if case.names.is_empty() => {}
            "qpid" | "cip" => {
                if case.names.is_empty() {
                    eprintln!(
                        "coordinate-probe: case {:?} names no row, so it cannot grade anything",
                        case.id
                    );
                    exit(2);
                }
            }
            other => {
                eprintln!(
                    "coordinate-probe: case {:?} has by={other:?}, expected none, qpid or cip",
                    case.id
                );
                exit(2);
            }
        }
        let degraded: HashSet<String> = case.names.iter().cloned().collect();
        for key in &vectors.keys {
            let order = cod_client::owner_order(&conductors, key, &degraded);
            let cips: Vec<&str> = order.iter().map(|c| c.cip.as_str()).collect();
            println!(
                "order\t{}\t{}\t{}",
                case.id,
                hex::encode(key.as_bytes()),
                cips.join(",")
            );
        }
    }

    // Slots per row, read off the unfiltered selection rather than off the weight:
    // the mesh's `ownerOrder` is what a caller sees, so this is the row that fails
    // when a port stops honouring a weight of more than one.
    let unfiltered = cod_client::owner_order(&conductors, first_key, &HashSet::new());
    for row in &vectors.rows {
        let held = unfiltered.iter().filter(|c| c.cip == row.cip).count();
        println!("slots\t{}\t{held}", row.cip);
    }
}
