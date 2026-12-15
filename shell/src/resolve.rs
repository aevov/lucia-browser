// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! The forwarder path: a typed address in, one of two outcomes out.
//!
//! `qns_client::proxy` already decides which addresses a forwarder accepts and already names
//! every finding it makes, so nothing here restates those rules. What this module adds is the
//! split the shell needs and the crate does not: an answer that reached a forwarder carries both
//! the bytes and a trust grade, and a request that never reached one carries neither. A tab that
//! printed "unverified" for a name the mesh never answered would be a claim about the mesh rather
//! than about the connection, and the two are read differently by whoever looks at the panel.
//!
//! The resolver is not a method on [`crate::Session`]. `Session` reads the draw queue through
//! tokio locks while `Proxy::fetch` is blocking `std::net` I/O, so a command that needs both runs
//! the fetch on a blocking thread and the two are kept apart here.

use qns_client::proxy::{Error as ProxyError, Proxy, Response, Target};
use qns_client::trust::{classify, ClassifyInput, Trust, Verdict};
use std::time::{SystemTime, UNIX_EPOCH};

/// What one fetch produced.
#[derive(Clone, Debug)]
pub enum Outcome {
    /// A forwarder answered. `body` is what the webview loads, `verdict` is `qns_client`'s grade
    /// of those same bytes, and `status` and `proxy_action` are what the forwarder reported about
    /// the request itself. The grade is boxed because it carries a record view with several owned
    /// strings, and an unboxed variant would make every `Outcome` that large.
    Answered {
        status: u16,
        /// What the forwarder said it did: `forwarded`, `refused` or `pac`.
        proxy_action: Option<String>,
        body: Vec<u8>,
        verdict: Box<Verdict>,
    },
    /// The request never reached an answer: the address was refused, nothing was listening, or a
    /// head never ended. There are no bytes and no verdict here, because there was nothing to
    /// grade.
    Transport(ProxyError),
}

impl Outcome {
    /// The trust state, or `None` when nothing answered.
    ///
    /// This is the read acceptance row a3 grades. A transport finding has no state to report, and
    /// the variant that would carry one is absent, so a caller cannot print a state by accident.
    pub fn trust_state(&self) -> Option<&'static str> {
        match self {
            Outcome::Answered { verdict, .. } => Some(verdict.state.name()),
            Outcome::Transport(_) => None,
        }
    }

    /// The name the forwarder uses for a transport finding, or `None` when it answered.
    pub fn transport(&self) -> Option<&'static str> {
        match self {
            Outcome::Transport(e) => Some(e.name()),
            Outcome::Answered { .. } => None,
        }
    }
}

/// One resolver: a forwarder endpoint and the key set the grade is built against.
#[derive(Clone)]
pub struct Resolver {
    proxy: Proxy,
    trust: Trust,
}

impl Default for Resolver {
    fn default() -> Resolver {
        Resolver {
            proxy: Proxy::loopback(),
            trust: Trust::empty(),
        }
    }
}

impl Resolver {
    /// A resolver over a given forwarder. `Trust::empty` is what the browser starts with: by the
    /// ruling in `PROTOCOLS.md` section 6.1 Lucia holds no key, so the best grade available is
    /// `digest`, which reports that the bytes match what one gateway said it would serve.
    pub fn new(proxy: Proxy, trust: Trust) -> Resolver {
        Resolver { proxy, trust }
    }

    pub fn proxy(&self) -> &Proxy {
        &self.proxy
    }

    /// Whether the forwarder would take this address at all. This keeps a plain `https://`
    /// navigation from being dialled into a listener that refuses it.
    pub fn owns(&self, url: &str) -> bool {
        self.proxy.owns(url)
    }

    /// Fetch one address through the forwarder. The typed scheme is kept for display and the
    /// request line goes out as `http` whatever was typed, which is `qns_client`'s rule and not
    /// this module's.
    pub fn fetch(&self, url: &str) -> Outcome {
        match self.proxy.fetch("GET", url, &[]) {
            Ok(resp) => Outcome::Answered {
                status: resp.status,
                proxy_action: resp.proxy_action().map(str::to_string),
                body: resp.body.clone(),
                verdict: Box::new(self.grade(url, &resp)),
            },
            Err(e) => Outcome::Transport(e),
        }
    }

    fn grade(&self, url: &str, resp: &Response) -> Verdict {
        let name = Target::parse(url).map(|t| t.authority.to_ascii_lowercase());
        classify(&ClassifyInput {
            bytes: &resp.body,
            headers: &resp.headers,
            trust: &self.trust,
            now: now_seconds(),
            name: name.as_deref(),
        })
    }
}

/// Seconds since the epoch, the form `trust` compares a record's timestamp against.
fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qns_client::digest_hex;
    use qns_client::trust::{State, DIGEST_HEADER, PROXY_HEADER};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::Duration;

    /// The fixture name `qns_client`'s own tests use, so the shell does not carry a second opinion
    /// about which names exist.
    const NAME: &str = "station.q";
    const BODY: &[u8] = b"<html>station index</html>";

    /// A listener on an ephemeral loopback port that answers one absolute-form request the way the
    /// forwarder does: a status line, the digest of the body it sends, and the action header. It
    /// counts the connections it accepted and keeps every request line, which is what lets a test
    /// show that a refusal cost no connection rather than infer it from a missing response.
    struct TestForwarder {
        port: u16,
        accepted: Arc<AtomicUsize>,
        lines: Arc<Mutex<Vec<String>>>,
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl TestForwarder {
        fn start(digest: &str) -> TestForwarder {
            let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral loopback port");
            let port = listener.local_addr().expect("the bound port").port();
            listener
                .set_nonblocking(true)
                .expect("a non-blocking accept");

            let accepted = Arc::new(AtomicUsize::new(0));
            let lines = Arc::new(Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let (counter, recorded, flag) = (accepted.clone(), lines.clone(), stop.clone());
            let body = BODY.to_vec();
            let digest = digest.to_string();

            let handle = std::thread::spawn(move || {
                while !flag.load(Ordering::Relaxed) {
                    let mut stream = match listener.accept() {
                        Ok((stream, _)) => stream,
                        Err(_) => {
                            std::thread::sleep(Duration::from_millis(5));
                            continue;
                        }
                    };
                    counter.fetch_add(1, Ordering::Relaxed);

                    let mut buf: Vec<u8> = Vec::new();
                    let mut chunk = [0u8; 4096];
                    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                        match stream.read(&mut chunk) {
                            Ok(0) => break,
                            Ok(n) => buf.extend_from_slice(&chunk[..n]),
                            Err(_) => break,
                        }
                    }
                    let line = String::from_utf8_lossy(&buf)
                        .lines()
                        .next()
                        .unwrap_or_default()
                        .to_string();
                    recorded.lock().expect("the request lines").push(line);

                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n{}: {}\r\n{}: forwarded\r\nConnection: close\r\n\r\n",
                        body.len(),
                        DIGEST_HEADER,
                        digest,
                        PROXY_HEADER
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&body);
                    let _ = stream.flush();
                }
            });

            TestForwarder {
                port,
                accepted,
                lines,
                stop,
                handle: Some(handle),
            }
        }

        /// The same loopback host and name set `Proxy::loopback` carries, on this listener's port.
        fn resolver(&self) -> Resolver {
            let mut proxy = Proxy::loopback();
            proxy.port = self.port;
            Resolver::new(proxy, Trust::empty())
        }

        fn connections(&self) -> usize {
            self.accepted.load(Ordering::Relaxed)
        }

        fn request_lines(&self) -> Vec<String> {
            self.lines.lock().expect("the request lines").clone()
        }
    }

    impl Drop for TestForwarder {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    #[test]
    fn a_name_answers_when_a_loopback_forwarder_is_listening() {
        let fwd = TestForwarder::start(&digest_hex(BODY));
        let want = digest_hex(BODY);
        let outcome = fwd.resolver().fetch(&format!("httqs://{NAME}/index"));

        match &outcome {
            Outcome::Answered {
                status,
                proxy_action,
                body,
                verdict,
            } => {
                assert_eq!(*status, 200);
                assert_eq!(proxy_action.as_deref(), Some("forwarded"));
                assert_eq!(body.as_slice(), BODY);
                assert_eq!(verdict.state, State::Digest);
                assert_eq!(verdict.got, want);
                assert_eq!(verdict.claimed.as_deref(), Some(want.as_str()));
            }
            Outcome::Transport(e) => {
                panic!(
                    "the forwarder answered and the outcome is a transport finding: {}",
                    e.name()
                )
            }
        }
        assert_eq!(outcome.trust_state(), Some(State::Digest.name()));
        assert_eq!(fwd.connections(), 1);
        // The typed scheme was rewritten and the request line went out absolute-form, which is the
        // form the forwarder requires.
        assert_eq!(
            fwd.request_lines(),
            vec![format!("GET http://{NAME}/index HTTP/1.1")]
        );
    }

    #[test]
    fn with_no_forwarder_listening_the_outcome_carries_no_trust_state() {
        // The port is released before the fetch, so nothing answers it. That is the state this
        // host is in when the operator's client is not running, and the row is what turns it into
        // a named finding rather than a hung tab or a grade about bytes never received.
        let port = {
            let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral loopback port");
            listener.local_addr().expect("the bound port").port()
        };
        let mut proxy = Proxy::loopback();
        proxy.port = port;
        let outcome = Resolver::new(proxy, Trust::empty()).fetch(&format!("httqs://{NAME}/"));

        assert_eq!(outcome.transport(), Some(ProxyError::Unreachable.name()));
        assert_eq!(outcome.trust_state(), None);
    }

    #[test]
    fn an_address_the_forwarder_would_refuse_never_reaches_a_connection() {
        let fwd = TestForwarder::start(&digest_hex(BODY));
        let resolver = fwd.resolver();
        let refused = [
            (format!("https://{NAME}/"), ProxyError::SchemeUnsupported),
            (format!("ftp://{NAME}/"), ProxyError::SchemeUnsupported),
            (
                format!("httq://two.labels.{NAME}/"),
                ProxyError::NameRefused,
            ),
            (format!("httqs://{NAME}:8080/"), ProxyError::NameRefused),
        ];
        for (url, want) in refused {
            let outcome = resolver.fetch(&url);
            assert_eq!(outcome.transport(), Some(want.name()), "{url}");
            assert_eq!(outcome.trust_state(), None, "{url}");
        }
        assert_eq!(fwd.connections(), 0);
        assert!(fwd.request_lines().is_empty());
    }

    #[test]
    fn an_answer_whose_digest_does_not_match_the_bytes_reports_a_defect_state() {
        // The contrast to the row above: an answer that reached a forwarder does carry a state, and
        // a state that says the bytes are not what the gateway claimed is a defect rather than an
        // absence.
        let fwd = TestForwarder::start(&digest_hex(b"a different body"));
        let outcome = fwd.resolver().fetch(&format!("http://{NAME}/"));

        assert_eq!(outcome.trust_state(), Some(State::Mismatch.name()));
        match &outcome {
            Outcome::Answered { verdict, .. } => assert!(verdict.state.is_defect()),
            Outcome::Transport(e) => panic!("the forwarder answered: {}", e.name()),
        }
    }

    #[test]
    fn the_resolver_takes_only_the_names_the_forwarder_would_take() {
        let resolver = Resolver::default();
        assert!(resolver.owns(&format!("httqs://{NAME}/")));
        assert!(!resolver.owns("https://example.com/"));
        assert!(!resolver.owns(&format!("https://two.labels.{NAME}/")));
    }
}
