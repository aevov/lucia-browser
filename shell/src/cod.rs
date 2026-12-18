// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! The COD path: a digest-pinned registry read from a loopback gateway, and the
//! conductor URL a key resolves to.
//!
//! `cod-client` owns every rule that decides whether a registry document is one it
//! can honour: the coordinate string, the document version, a conductor declaring
//! weight 0, a repeated `cip` or `qpid`, a `ring` that is not a permutation of the
//! rows, a `kvDegraded` naming a `cip` no conductor carries, and a URL whose host is
//! not loopback, refused at both the URL and the resolved address. Nothing here
//! restates them.
//!
//! Two rules are added, and they belong to the community edition rather than to the
//! crate. The first is that a registry is read only under a digest the caller
//! carries: `fetch_registry` accepts no pin at all, and a community build ships no
//! registry of its own, so the sha256 recorded at release time is the only evidence
//! that the bytes a gateway served are the bytes that were verified. The second is
//! that a key the coordinate homes on no conductor reports no home, because a caller
//! that fell back to the first row in the document would send the read to a
//! conductor the mesh has marked down.

use cod_client::gateway::fetch_registry;
use cod_client::{Error, Registry};

/// Where a key resolves, or the finding that says why it does not.
#[derive(Debug)]
pub enum CodOutcome {
    /// The conductor the coordinate names for the key, with the mesh KV URL the
    /// registry's `codEntry` puts it behind. `cod_url` is `None` when the document
    /// names no `codEntry`, which is a document [`Registry::from_json`] accepts.
    Resolved {
        cip: String,
        cod_url: Option<String>,
    },
    /// Every row the coordinate could use is degraded, so the key has no home. This
    /// is its own outcome rather than an empty `Resolved`, so a caller cannot read it
    /// as a conductor.
    Unhomed,
    /// The registry was refused: by its digest, by a coordinate or version this client
    /// does not implement, by a row that fails validation, or by a gateway that is not
    /// on this machine.
    Refused(Error),
}

/// Read the registry a loopback gateway holds under `pin`, and resolve `key`.
///
/// `pin` is the sha256 of the registry bytes, recorded at release time. No argument
/// here reads a registry without one.
pub fn resolve_conductor(url: &str, pin: &str, key: &str) -> CodOutcome {
    match fetch_registry(url, Some(pin)) {
        Ok(reg) => home(&reg, key),
        Err(e) => CodOutcome::Refused(e),
    }
}

fn home(reg: &Registry, key: &str) -> CodOutcome {
    match reg.resolve(key) {
        Some(c) => CodOutcome::Resolved {
            cip: c.cip.clone(),
            cod_url: reg.cod_url(c),
        },
        None => CodOutcome::Unhomed,
    }
}

/// The string a bundle command returns for an outcome: three fields, and nothing the
/// registry document held.
///
/// `serde_json` builds it and `format!` could not. A refusal's state is what [`Error`]'s
/// `Display` impl renders, and ten of its nineteen branches carry a literal quote character: two
/// from an escaped `\"` around a field name, so `MissingCoordinate` renders
/// `registry has no non-empty "coordinate" field`, and eight from a `{:?}` value. Spliced
/// into a quoted JSON field by `format!`, those quotes end the string early and the page's
/// `JSON.parse` rejects the whole reply. Serialising escapes them, which is why this function
/// exists beside [`crate::outcome`] rather than under it: that one takes strings the dispatch
/// already grammar-checked, and this one takes a finding a document or an operator can write.
///
/// `cod_url` is not a field, for the reason `docs/cod-integration-plan.md` section 4 gives:
/// the value is the document's unvalidated `codEntry` text in front of a `cip`, and no caller
/// in this tree reads it.
pub fn cod_outcome(outcome: &CodOutcome) -> String {
    let (family, cip, state) = match outcome {
        CodOutcome::Resolved { cip, .. } => ("resolved", cip.clone(), String::new()),
        CodOutcome::Unhomed => ("unhomed", String::new(), String::new()),
        CodOutcome::Refused(e) => ("refused", String::new(), e.to_string()),
    };
    serde_json::json!({ "family": family, "cip": cip, "state": state }).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{ErrorKind, Read, Write};
    use std::net::{Shutdown, TcpListener};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    /// The inputs `tools/parity-local.sh` grades the coordinate against, read from the
    /// committed file rather than copied into this module. The file states that no
    /// production conductor identity appears in it: the qpids, cips and keys are made
    /// up to exercise weight slots, multibyte UTF-8, embedded NUL framing and the
    /// degraded-set keying.
    const VECTORS: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../crates/cod-client/testdata/coordinate-vectors.json"
    );

    /// The `codEntry` the documents under test carry. It is a documentation-reserved
    /// name, not a host any test reaches: every fetch here goes to 127.0.0.1, and the
    /// entry is read only for the string it puts in front of a `cip`.
    const CODE_ENTRY: &str = "https://kv.example/api/cod";

    /// The index of the key the rows that resolve a single key use. It is read from
    /// the file's own `keys` list rather than typed, so the row grades a key the
    /// coordinate instrument also grades.
    const KEY_INDEX: usize = 1;

    /// One row exactly as the vectors file writes it.
    #[derive(Debug, serde::Deserialize)]
    struct FileRow {
        qpid: String,
        cip: String,
        weight: u32,
    }

    /// One row as it enters a registry document: the file's `qpid` and `weight`, and a
    /// `cip` in the form the registry grammar accepts. See [`registry_cip`].
    #[derive(Debug, Clone)]
    struct Row {
        qpid: String,
        cip: String,
        weight: u32,
    }

    #[derive(Debug, serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Vectors {
        rows: Vec<FileRow>,
        keys: Vec<String>,
        degraded_cases: Vec<DegradedCase>,
    }

    #[derive(Debug, serde::Deserialize)]
    struct DegradedCase {
        id: String,
        by: String,
        names: Vec<String>,
    }

    /// The file's `cip` values are coordinate inputs, not registry addresses: the
    /// grammar `Registry::from_json` enforces is `^cip-[a-z0-9]+$`, and `cip-parity-a`
    /// carries a hyphen inside the suffix, so it is refused with `BadCip`. Measured
    /// 2026-12-15, every row this module tried to serve was refused on that first row.
    ///
    /// So the documents under test carry each file `cip` with the characters the
    /// grammar refuses removed from the suffix, and the row that reads the file's cips
    /// verbatim grades that refusal rather than assuming it away. The coordinate is
    /// unaffected by the substitution in the sense that matters here: every home in
    /// these rows is computed over the same substituted cips, so what is graded is the
    /// path from a key to a conductor URL and not the score table, which
    /// `tools/parity-local.sh` grades.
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

    fn vectors() -> Vectors {
        let src = std::fs::read_to_string(VECTORS)
            .unwrap_or_else(|e| panic!("cannot read {VECTORS}: {e}"));
        serde_json::from_str(&src).expect("the vectors file is the shape this module reads")
    }

    fn document_row(row: &FileRow) -> Row {
        Row {
            qpid: row.qpid.clone(),
            cip: registry_cip(&row.cip),
            weight: row.weight,
        }
    }

    fn verbatim_row(row: &FileRow) -> Row {
        Row {
            qpid: row.qpid.clone(),
            cip: row.cip.clone(),
            weight: row.weight,
        }
    }

    impl Vectors {
        /// Every row of the file, with each `cip` in the registry grammar.
        fn all_rows(&self) -> Vec<Row> {
            self.rows.iter().map(document_row).collect()
        }

        /// The rows a document carries: the file's rows at a weight above 0. The file
        /// carries one row at weight 0 and a document holding it is refused, which its
        /// own row grades.
        fn document_rows(&self) -> Vec<Row> {
            self.all_rows()
                .into_iter()
                .filter(|r| r.weight > 0)
                .collect()
        }

        /// The file's rows with their cips verbatim, at a weight above 0, for the row
        /// that grades the grammar refusal.
        fn verbatim_rows(&self) -> Vec<Row> {
            self.rows
                .iter()
                .map(verbatim_row)
                .filter(|r| r.weight > 0)
                .collect()
        }

        fn degraded_case(&self, id: &str) -> &DegradedCase {
            self.degraded_cases
                .iter()
                .find(|c| c.id == id)
                .unwrap_or_else(|| panic!("the vectors file carries no degraded case {id:?}"))
        }

        /// The file's weight-0 `cip`, for the row that grades the weight refusal.
        fn zero_weight_cip(&self) -> &str {
            &self
                .rows
                .iter()
                .find(|r| r.weight == 0)
                .expect("the vectors file carries a weight-0 row")
                .cip
        }
    }

    /// A registry document in the shape `Registry::from_json` reads: the version this
    /// crate parses, the published coordinate, one conductor per row, and `kvDegraded`
    /// keyed by `cip`. The metadata fields carry no host a test reaches.
    fn registry_doc(rows: &[Row], degraded: &[String]) -> String {
        let conductors: Vec<serde_json::Value> = rows
            .iter()
            .map(|r| {
                serde_json::json!({
                    "name": r.cip,
                    "qpid": r.qpid,
                    "cip": r.cip,
                    "domain": format!("{}.example", r.cip),
                    "vercel": format!("{}.example", r.cip),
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

    /// The home read independently of the crate: the highest score over every
    /// `(key, cip, slot)` triple the document carries, ties broken by `cip` ascending,
    /// computed from `hrw` and `slot_count` and not from `Registry::resolve`. A path
    /// that returned the first row in the document would agree with nothing here.
    fn independent_home(rows: &[Row], key: &str) -> String {
        let mut best: Option<(u32, String)> = None;
        for row in rows {
            for slot in 0..cod_client::slot_count(row.weight) {
                let score = cod_client::hrw(key, &row.cip, slot);
                let better = match &best {
                    None => true,
                    Some((s, cip)) => score > *s || (score == *s && row.cip < *cip),
                };
                if better {
                    best = Some((score, row.cip.clone()));
                }
            }
        }
        best.map(|(_, cip)| cip)
            .expect("the document carries at least one row")
    }

    /// A registry served on an ephemeral loopback port for as long as the test holds
    /// the value. Every request is answered once with `content-length` and a closed
    /// connection, which is what `fetch_registry` reads.
    struct Served {
        body: String,
        port: u16,
        stop: Arc<AtomicBool>,
        joiner: Option<std::thread::JoinHandle<()>>,
    }

    impl Served {
        fn new(body: String) -> Served {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let port = listener.local_addr().expect("read the bound port").port();
            listener
                .set_nonblocking(true)
                .expect("the test listener is non-blocking");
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
                body,
                port,
                stop,
                joiner: Some(joiner),
            }
        }

        fn url(&self) -> String {
            format!("http://127.0.0.1:{}/cod/registry.json", self.port)
        }

        /// The digest of the bytes this server holds, which is the pin a caller who
        /// recorded it at release time would carry.
        fn pin(&self) -> String {
            cod_client::sha256_hex(self.body.as_bytes())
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

    /// a4 — the home and the URL it sits behind, over every key the vectors file
    /// carries.
    #[test]
    fn a_key_resolves_to_the_conductor_url_the_coordinate_names() {
        let vectors = vectors();
        let rows = vectors.document_rows();
        assert!(!rows.is_empty(), "the file carries rows above weight 0");
        let served = Served::new(registry_doc(&rows, &[]));
        let pin = served.pin();

        for key in &vectors.keys {
            let home = independent_home(&rows, key);
            match resolve_conductor(&served.url(), &pin, key) {
                CodOutcome::Resolved { cip, cod_url } => {
                    assert_eq!(
                        cip, home,
                        "key {key:?} was homed on {cip}, the coordinate names {home}"
                    );
                    assert_eq!(
                        cod_url,
                        Some(format!("{CODE_ENTRY}/{home}")),
                        "the URL is the registry's codEntry in front of the home"
                    );
                }
                other => panic!("key {key:?} did not resolve: {other:?}"),
            }
        }
    }

    /// a4 — the digest. One key, one pin, and two documents differing in a single
    /// weight. The substituted document parses on its own, so the digest is the only
    /// thing that refuses it.
    #[test]
    fn a_substituted_registry_is_refused_by_its_digest() {
        let vectors = vectors();
        let rows = vectors.document_rows();
        let key = &vectors.keys[KEY_INDEX];
        let doc = registry_doc(&rows, &[]);
        let pin = cod_client::sha256_hex(doc.as_bytes());

        let pinned = Served::new(doc.clone());
        match resolve_conductor(&pinned.url(), &pin, key) {
            CodOutcome::Resolved { .. } => {}
            other => panic!("the pinned document did not resolve: {other:?}"),
        }

        let mut substituted = rows.clone();
        substituted[0].weight += 1;
        let sub_doc = registry_doc(&substituted, &[]);
        assert_ne!(sub_doc, doc, "the substitution changed the bytes");
        assert!(
            Registry::from_json(&sub_doc).is_ok(),
            "the substituted document is valid on its own, so the digest is what refuses it"
        );

        let served = Served::new(sub_doc);
        match resolve_conductor(&served.url(), &pin, key) {
            CodOutcome::Refused(Error::DigestMismatch { expected, found }) => {
                assert_eq!(
                    expected, pin,
                    "the refusal names the digest the caller pinned"
                );
                assert_ne!(found, expected, "and the digest the served bytes carry");
            }
            other => panic!("the substituted registry was not refused by its digest: {other:?}"),
        }
    }

    /// a4 — the degraded set. The vectors file's `all-by-qpid` case names every row it
    /// carries; read against the cips the document holds, that leaves the coordinate
    /// with no conductor to home on, and the outcome says so instead of naming a row.
    #[test]
    fn every_row_degraded_reports_no_home_rather_than_the_first_row() {
        let vectors = vectors();
        let rows = vectors.document_rows();
        let case = vectors.degraded_case("all-by-qpid");
        assert_eq!(
            case.by, "qpid",
            "the case is keyed by qpid, as the file states"
        );
        let degraded: Vec<String> = case
            .names
            .iter()
            .filter_map(|qpid| rows.iter().find(|r| &r.qpid == qpid).map(|r| r.cip.clone()))
            .collect();
        assert_eq!(
            degraded.len(),
            rows.len(),
            "every row the document carries is named by the case"
        );

        let doc = registry_doc(&rows, &degraded);
        let reg =
            Registry::from_json(&doc).expect("a registry whose rows are all degraded still parses");
        assert_eq!(reg.degraded_qpids().len(), rows.len());
        assert!(
            reg.resolve(&vectors.keys[KEY_INDEX]).is_none(),
            "the coordinate names no conductor for this key, which is what the document is for"
        );

        let served = Served::new(doc);
        match resolve_conductor(&served.url(), &served.pin(), &vectors.keys[KEY_INDEX]) {
            CodOutcome::Unhomed => {}
            other => panic!("an all-degraded registry reported {other:?} rather than no home"),
        }
    }

    /// a4 — the gateway's address. The entry point takes a URL, and a URL naming a host
    /// off this machine is refused before a socket opens. The addresses are
    /// documentation-reserved and public resolver literals; none of them is reached,
    /// and the refusal names the host it refused.
    #[test]
    fn a_registry_url_off_this_machine_is_refused_before_a_socket_opens() {
        let vectors = vectors();
        let rows = vectors.document_rows();
        let pin = cod_client::sha256_hex(registry_doc(&rows, &[]).as_bytes());
        for authority in ["192.0.2.1", "192.0.2.2:47832", "169.254.169.254", "8.8.8.8"] {
            let url = format!("http://{authority}/cod/registry.json");
            match resolve_conductor(&url, &pin, &vectors.keys[KEY_INDEX]) {
                CodOutcome::Refused(Error::NotLoopback(named)) => {
                    let host = authority
                        .split(':')
                        .next()
                        .expect("an authority carries a host");
                    assert_eq!(named, host, "{authority}");
                }
                other => panic!("{authority} was not refused at the URL: {other:?}"),
            }
        }
    }

    /// a4 — the vectors file's weight-0 row. The document carrying all seven rows is
    /// refused for that row, and removing it is all it takes for the same document to
    /// parse, so the refusal names the row the file carries rather than the shape.
    #[test]
    fn a_document_carrying_every_vector_row_is_refused_for_the_zero_weight_row() {
        let vectors = vectors();
        let served = Served::new(registry_doc(&vectors.all_rows(), &[]));
        match resolve_conductor(&served.url(), &served.pin(), &vectors.keys[KEY_INDEX]) {
            CodOutcome::Refused(Error::ZeroWeight(cip)) => {
                assert_eq!(
                    cip,
                    registry_cip(vectors.zero_weight_cip()),
                    "the refusal names the row the vectors file carries at weight 0"
                );
            }
            other => {
                panic!("the all-rows document was not refused for its weight-0 row: {other:?}")
            }
        }

        let homed = registry_doc(&vectors.document_rows(), &[]);
        assert!(
            Registry::from_json(&homed).is_ok(),
            "the same rows with the weight-0 row removed parse"
        );
    }

    /// a4 — the cip grammar. The file's cips are coordinate inputs and `cip-parity-a`
    /// is not a registry address: the grammar refuses the hyphen in the suffix. This
    /// row grades that refusal, so the substitution `registry_cip` makes is shown to be
    /// required rather than cosmetic. The control is the document built from the same
    /// rows with the grammar-satisfying cips, which parses.
    #[test]
    fn a_document_using_the_file_cips_verbatim_is_refused_for_the_cip_grammar() {
        let vectors = vectors();
        let verbatim = vectors.verbatim_rows();
        assert_ne!(
            verbatim[0].cip,
            registry_cip(&verbatim[0].cip),
            "the substitution changes the value, so the refusal below is about the file's bytes"
        );
        let served = Served::new(registry_doc(&verbatim, &[]));
        match resolve_conductor(&served.url(), &served.pin(), &vectors.keys[KEY_INDEX]) {
            CodOutcome::Refused(Error::BadCip(cip)) => {
                assert_eq!(
                    cip, vectors.rows[0].cip,
                    "the refusal names the cip the file carries"
                );
            }
            other => panic!("the file's cips were not refused by the grammar: {other:?}"),
        }

        let substituted = registry_doc(&vectors.document_rows(), &[]);
        assert!(
            Registry::from_json(&substituted).is_ok(),
            "the same rows with cips the grammar accepts parse"
        );
    }

    /// a16 — the string a bundle command returns. Three fields and three family values, over
    /// every variant, and a refusal whose state carries the characters [`Error`]'s `Display`
    /// impl puts in it. That last half is the reason the function serialises rather than
    /// formats: a state containing a quote spliced into a quoted JSON field ends the field
    /// early, so the assertion below is the read that refuses the `format!` spelling. The
    /// control on the field set is each variant's sorted key list, which a fourth field can
    /// only enter through an edit to this function.
    #[test]
    fn the_string_a_command_returns_carries_three_fields_and_no_document_text() {
        let cases = [
            (
                CodOutcome::Resolved {
                    cip: "cip-abc".to_string(),
                    cod_url: Some("https://kv.example/api/cod/cip-abc".to_string()),
                },
                "resolved",
                "cip-abc",
                "",
            ),
            (CodOutcome::Unhomed, "unhomed", "", ""),
            (
                CodOutcome::Refused(Error::MissingCoordinate),
                "refused",
                "",
                "registry has no non-empty \"coordinate\" field",
            ),
        ];
        for (outcome, family, cip, state) in cases {
            let text = cod_outcome(&outcome);
            let parsed: serde_json::Value =
                serde_json::from_str(&text).expect("every variant serialises as one JSON object");
            let mut keys: Vec<&str> = parsed
                .as_object()
                .expect("the string is an object")
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            assert_eq!(
                keys,
                ["cip", "family", "state"],
                "the field set moved: {text}"
            );
            assert_eq!(
                parsed["family"], family,
                "the family is not the value a16 names"
            );
            assert_eq!(parsed["cip"], cip);
            assert_eq!(parsed["state"], state);
            assert!(
                parsed.get("cod_url").is_none(),
                "the string carries a mesh address: {text}"
            );
        }

        for state in [
            Error::BadCip("ci\"p".to_string()),
            Error::NotLoopback("192.0.2.1".to_string()),
            Error::UnsupportedCoordinate {
                found: "some-other-coordinate".to_string(),
            },
        ] {
            let rendered = state.to_string();
            assert!(
                rendered.contains('"'),
                "the control needs a state carrying a quote, or the loop proves nothing: {rendered}"
            );
            let text = cod_outcome(&CodOutcome::Refused(state));
            let parsed: serde_json::Value =
                serde_json::from_str(&text).expect("a refusal whose state carries a quote parses");
            assert_eq!(
                parsed["state"], rendered,
                "the state is what the crate rendered"
            );
        }
    }
}
