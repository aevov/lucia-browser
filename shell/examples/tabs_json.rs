// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! Print the tab list the binary holds as JSON on stdout.
//!
//! This is the emit half of acceptance row a11: `list_tabs` in `src-tauri/src/main.rs` returns the
//! string `browser_shell::tab_list` produced over the windows the binary holds, and this example
//! runs the same function over a list given on the command line, so
//! `tools/tab-list-local.sh` can grade the text a front-end would parse on a machine that does not
//! compile Tauri.
//!
//! Usage:
//!   cargo run -p browser-shell --example tabs_json --locked -- label=title [label=title ...]
//!
//! Each argument is split at its first `=`, so a title may carry spaces and an `=` of its own. With
//! no argument it prints the one window the bundle's config declares, which is the state the tree
//! is in before a tab command creates another. Stdout carries the JSON and nothing else, with no
//! line terminator, so a redirect holds exactly the bytes the front-end receives. The window count
//! and the byte count go to stderr, in the order the arguments were given.

use browser_shell::{tab_list, Tab};

const ONE_WINDOW: &str = "main=Lucia";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let listed: Vec<String> = if args.is_empty() {
        vec![ONE_WINDOW.to_string()]
    } else {
        args
    };

    let mut tabs = Vec::with_capacity(listed.len());
    for entry in &listed {
        match entry.split_once('=') {
            Some((label, title)) => tabs.push(Tab {
                label: label.to_string(),
                title: title.to_string(),
            }),
            None => {
                eprintln!("tabs_json: {entry:?} names no title, expected label=title");
                std::process::exit(2);
            }
        }
    }

    let text = tab_list(&tabs);
    eprintln!(
        "tabs_json: {} windows in the order given, payload {} bytes",
        tabs.len(),
        text.len()
    );
    // No line terminator: stdout is byte for byte the string the front-end receives.
    print!("{text}");
}
