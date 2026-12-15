// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! Print the draw payload for one ACL program as JSON on stdout.
//!
//! This is the command acceptance row a6 grades: it runs one program through a
//! `Session`, reads the commands the cursor returned, and writes the string
//! `browser_shell::payload` produced for them — the same function the Tauri command in
//! `src-tauri/src/main.rs` returns, so the text graded here is the text the front-end
//! parses. The example exists so that payload can be read on a machine that does not
//! compile Tauri.
//!
//! Usage:
//!   cargo run -p browser-shell --example draw_json --locked [acl-script]
//!
//! With no argument it runs the three-op program row a1 runs, which draws `acl-s-0`,
//! `acl-s-1` and `acl-s-2`. Stdout carries the payload and nothing else, with no line
//! terminator, so a redirect holds exactly the bytes the front-end would receive. The card
//! and byte counts go to stderr, which is what tools/shell-render-local.sh compares the
//! painted set against.

use browser_shell::{payload, Session};
use nara_engine::NaraRuntime;
use quantumfs::QuantumFS;
use std::sync::Arc;
use tokio::sync::RwLock;

/// The program a1 runs, restated here because an example is built without the crate's
/// `#[cfg(test)]` helpers. The card count this program draws is not assumed by the
/// front-end gate: it is read from the payload this example writes.
const THREE_OPS: &str = "◬<2> s\n⧈ s \"HADAMARD\"\n⟓ s";

#[tokio::main]
async fn main() {
    let script = std::env::args()
        .nth(1)
        .unwrap_or_else(|| THREE_OPS.to_string());

    let dir = std::env::temp_dir().join(format!("browser-shell-draw-json-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the scratch directory is creatable");

    let code = run(&script, &dir).await;

    std::fs::remove_dir_all(&dir).ok();
    std::process::exit(code);
}

async fn run(script: &str, dir: &std::path::Path) -> i32 {
    let qfs = match QuantumFS::new(dir) {
        Ok(fs) => Arc::new(RwLock::new(fs)),
        Err(e) => {
            eprintln!("draw_json: cannot open a store at {}: {e}", dir.display());
            return 2;
        }
    };
    let mut session = Session::new(NaraRuntime::new(qfs));
    if let Err(e) = session.run_acl(script).await {
        eprintln!("draw_json: the engine refused the program: {e}");
        return 2;
    }

    let mut cursor = 0usize;
    let drawn = session.draw_since(&mut cursor).await;
    match payload(&drawn) {
        Ok(text) => {
            eprintln!(
                "draw_json: {} cards, payload {} bytes",
                drawn.len(),
                text.len()
            );
            // No line terminator: stdout is byte for byte the string the front-end
            // receives, which is the property the byte-count row grades.
            print!("{text}");
            0
        }
        Err(e) => {
            eprintln!(
                "draw_json: the canvas refused one of {} commands: {e}",
                drawn.len()
            );
            2
        }
    }
}
