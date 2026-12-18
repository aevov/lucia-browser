// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! Print the string one addressing command returns for each address given, as JSON on stdout.
//!
//! This is the emit half of acceptance row a13's second claim. `create_tab` and `navigate` in
//! `src-tauri/src/main.rs` return the string `browser_shell::outcome` produced, and this example
//! runs the same two calls — `dispatch`, then `outcome` over the family it named — so
//! `tools/nav-front-local.sh` can grade the text a front-end would parse on a machine that does not
//! compile Tauri and needs no listener running. Every refusal `dispatch` returns comes from the
//! parse, the scheme or the name check, all three of which return before a connect, and the two
//! families that load something are decided the same way.
//!
//! Usage:
//!   cargo run -p browser-shell --example outcome_json --locked -- address [address ...]
//!
//! Stdout carries one JSON array whose entries pair the address with the string the command would
//! have returned for it, and nothing else, with no line terminator, so a redirect holds exactly the
//! bytes the front-end receives. The label follows the binary's own rule: empty for a refusal,
//! which opens no window, and `tab-1` otherwise. The case count and the byte count go to stderr.

use browser_shell::{dispatch, outcome, Family, Resolver};

/// The label a load outcome carries. The binary picks it from the windows it holds; the value does
/// not matter to any row the front-end grades, and one fixed name keeps the emit reproducible.
const ONE_LABEL: &str = "tab-1";

/// The addresses used when the command line names none: one per family, so a manual run shows a
/// refusal beside two loads. The gate passes its own list rather than reading this one.
const DEFAULT: [&str; 3] = [
    "httqs://station.q/index",
    "https://example.com/index",
    "https://station.q/index",
];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let addresses: Vec<String> = if args.is_empty() {
        DEFAULT.iter().map(|address| address.to_string()).collect()
    } else {
        args
    };

    let resolver = Resolver::default();
    let mut entries: Vec<serde_json::Value> = Vec::with_capacity(addresses.len());
    for address in &addresses {
        let family = dispatch(&resolver, address);
        let text = match family {
            // A refusal opens no window, so the command echoes no label: the state is the finding
            // and the typed address stays in the front-end's own field.
            Family::Refused { state } => outcome(family.name(), "", state),
            Family::Mesh | Family::External => outcome(family.name(), ONE_LABEL, ""),
        };
        entries.push(serde_json::json!({
            "address": address,
            "outcome": text,
        }));
    }

    let text = serde_json::to_string(&entries).expect("a string and an address always serialise");
    eprintln!(
        "outcome_json: {} cases over {} addresses, payload {} bytes",
        entries.len(),
        addresses.len(),
        text.len()
    );
    // No line terminator: stdout is byte for byte the array the front-end receives.
    print!("{text}");
}
