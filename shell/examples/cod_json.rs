// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! Print the string the bundle's conductor command returns for each case, as JSON on stdout.
//!
//! This is the emit half of acceptance row a16 in `docs/cod-integration-plan.md`. The command in
//! `src-tauri/src/main.rs` makes two calls — `browser_shell::resolve_conductor` over the gateway
//! URL, the digest and the key, then `browser_shell::cod_outcome` over the outcome those calls
//! return — and this example runs the same two calls over a registry it serves on an ephemeral
//! loopback port, so `tools/cod-front-local.sh` can grade the text a front-end would parse on a
//! machine that does not compile Tauri and holds no gateway the operator started.
//!
//! The rows come from `crates/cod-client/testdata/coordinate-vectors.json`, the file
//! `tools/parity-local.sh` grades the coordinate against and which states that no production
//! conductor identity appears in it. The document builder below mirrors the one in
//! `shell/src/cod.rs`'s test module, which an example cannot read because that module is
//! `#[cfg(test)]`. The digest every case is verified under is computed over the bytes served
//! here rather than recorded, so nothing below is a figure about another run.
//!
//! Usage:
//!   cargo run -p browser-shell --example cod_json --locked -- [key ...]
//!
//! With no argument the keys are the file's own `keys` list. Stdout carries one JSON array whose
//! entries pair each case with the string the command would have returned for it, and nothing
//! else, with no line terminator, so a redirect holds exactly the bytes the front-end receives.
//! The case count and the byte count go to stderr.

use browser_shell::{cod_outcome, resolve_conductor, CodOutcome};
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// The inputs the coordinate instrument grades, read from the committed file rather than copied
/// into this example.
const VECTORS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../crates/cod-client/testdata/coordinate-vectors.json"
);

/// The `codEntry` the served documents carry. It is a documentation-reserved name and no case
/// reads it: `cod_url` is not a field of the string this example prints, which is row a17's read.
const CODE_ENTRY: &str = "https://kv.example/api/cod";

/// A host that is not loopback, from the documentation-reserved TEST-NET-1 block. The reader
/// refuses it when it parses the URL, before a socket opens and before any name lookup.
const OFF_MACHINE: &str = "http://192.0.2.1/cod/registry.json";

/// One row exactly as the vectors file writes it.
#[derive(Clone, serde::Deserialize)]
struct FileRow {
    qpid: String,
    cip: String,
    weight: u32,
}

#[derive(serde::Deserialize)]
struct Vectors {
    rows: Vec<FileRow>,
    keys: Vec<String>,
}

/// The file's `cip` values are coordinate inputs and not registry addresses: the grammar
/// `Registry::from_json` enforces is `^cip-[a-z0-9]+$`, and `cip-parity-a` carries a hyphen
/// inside the suffix, so a document holding the file's cips verbatim is refused with `BadCip`.
/// The substitution is the same one `shell/src/cod.rs`'s test module makes, and it leaves the
/// coordinate's own grading to `tools/parity-local.sh`.
fn registry_cip(cip: &str) -> String {
    let rest = cip
        .strip_prefix("cip-")
        .expect("the vectors file's cips carry the cip- prefix");
    let mut out = String::from("cip-");
    for b in rest.bytes() {
        if b.is_ascii_lowercase() || b.is_ascii_digit() {
            out.push(b as char);
        }
    }
    out
}

/// A registry document in the shape `Registry::from_json` reads: the version this crate parses,
/// the published coordinate, one conductor per row above weight 0, and `kvDegraded` keyed by
/// `cip`. A document holding the file's weight-0 row is refused, so that row is not here.
fn registry_doc(rows: &[FileRow], degraded: &[String]) -> String {
    let live: Vec<&FileRow> = rows.iter().filter(|r| r.weight > 0).collect();
    let conductors: Vec<serde_json::Value> = live
        .iter()
        .map(|r| {
            let cip = registry_cip(&r.cip);
            serde_json::json!({
                "name": cip,
                "qpid": r.qpid,
                "cip": cip,
                "domain": format!("{cip}.example"),
                "vercel": format!("{cip}.example"),
                "internalCip": "192.0.2.10",
                "role": "worker",
                "weight": r.weight,
            })
        })
        .collect();
    let kv_degraded: serde_json::Map<String, serde_json::Value> = degraded
        .iter()
        .map(|cip| ((*cip).to_string(), serde_json::json!("degraded")))
        .collect();
    serde_json::json!({
        "version": cod_client::REGISTRY_VERSION,
        "coordinate": cod_client::COORDINATE,
        "codEntry": CODE_ENTRY,
        "conductors": conductors,
        "kvDegraded": kv_degraded,
    })
    .to_string()
}

/// A registry served on an ephemeral loopback port for as long as the value is held, answering
/// every request once with a `content-length` and a closed connection, which is what
/// `fetch_registry` reads. The digest is computed over the bytes this server holds.
struct Served {
    url: String,
    pin: String,
    stop: Arc<AtomicBool>,
    joiner: Option<std::thread::JoinHandle<()>>,
}

impl Served {
    fn new(body: String) -> Served {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().expect("read the bound port").port();
        listener
            .set_nonblocking(true)
            .expect("the listener is non-blocking");
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let served_body = body.clone();
        let joiner = std::thread::spawn(move || {
            while !flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let mut request = [0u8; 8192];
                        let _ = stream.read(&mut request);
                        let head = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                            served_body.len()
                        );
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(served_body.as_bytes());
                        let _ = stream.shutdown(Shutdown::Write);
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        Served {
            url: format!("http://127.0.0.1:{port}/cod/registry.json"),
            pin: cod_client::sha256_hex(body.as_bytes()),
            stop,
            joiner: Some(joiner),
        }
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(joiner) = self.joiner.take() {
            let _ = joiner.join();
        }
    }
}

/// One case, as the array entry the front-end's instrument reads: the scenario's name, the key it
/// was asked about, and the string the command would have returned.
fn entry(case: &str, key: &str, outcome: CodOutcome) -> serde_json::Value {
    serde_json::json!({ "case": case, "key": key, "outcome": cod_outcome(&outcome) })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let src =
        std::fs::read_to_string(VECTORS).unwrap_or_else(|e| panic!("cannot read {VECTORS}: {e}"));
    let vectors: Vectors =
        serde_json::from_str(&src).expect("the vectors file is the shape this example reads");

    let live = Served::new(registry_doc(&vectors.rows, &[]));
    let degraded: Vec<String> = vectors
        .rows
        .iter()
        .filter(|r| r.weight > 0)
        .map(|r| registry_cip(&r.cip))
        .collect();
    let all_down = Served::new(registry_doc(&vectors.rows, &degraded));
    let wrong_pin = cod_client::sha256_hex(b"the bytes this example did not serve");

    let keys: Vec<String> = if args.is_empty() {
        vectors.keys.clone()
    } else {
        args
    };
    let first = keys
        .first()
        .cloned()
        .expect("the vectors file carries keys and the command line carries some");

    let mut entries: Vec<serde_json::Value> = Vec::with_capacity(keys.len() + 3);
    for key in &keys {
        entries.push(entry(
            "resolved",
            key,
            resolve_conductor(&live.url, &live.pin, key),
        ));
    }
    entries.push(entry(
        "unhomed",
        &first,
        resolve_conductor(&all_down.url, &all_down.pin, &first),
    ));
    entries.push(entry(
        "digest-refused",
        &first,
        resolve_conductor(&live.url, &wrong_pin, &first),
    ));
    entries.push(entry(
        "loopback-refused",
        &first,
        resolve_conductor(OFF_MACHINE, &live.pin, &first),
    ));

    let text =
        serde_json::to_string(&entries).expect("a case name and an outcome always serialise");
    eprintln!(
        "cod_json: {} cases over {} keys, payload {} bytes",
        entries.len(),
        keys.len(),
        text.len()
    );
    // No line terminator: stdout is byte for byte the array the front-end receives.
    print!("{text}");
}
