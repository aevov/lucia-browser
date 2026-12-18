// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! The loopback forwarder the shell's rows read against, in one place.
//!
//! `shell/src/resolve.rs` needs a listener that answers an absolute-form request the way the
//! forwarder does, counts the connections it accepted and keeps every request line, because row a3
//! is about what a refusal costs rather than about a missing response. `shell/src/surface.rs` needs
//! the same three reads to show that one address costs one connection. Two copies of that listener
//! would be two opinions about what the forwarder sent, so it lives here and both modules read it.
//!
//! The digest it claims is a parameter rather than a constant: a row that grades a mismatch starts
//! the same listener with a digest of different bytes, which is what makes the contrast between
//! `State::Digest` and `State::Mismatch` a difference in the fixture's argument and not in the
//! listener's behaviour.

use crate::resolve::Resolver;
use qns_client::proxy::Proxy;
use qns_client::trust::{Trust, DIGEST_HEADER, PROXY_HEADER};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

/// The fixture name `qns_client`'s own tests use, so the shell does not carry a second opinion
/// about which names exist.
pub const NAME: &str = "station.q";

/// The body the forwarder serves, and the bytes a row compares a served document against.
pub const BODY: &[u8] = b"<html>station index</html>";

/// A listener on an ephemeral loopback port that answers one absolute-form request the way the
/// forwarder does: a status line, the content type it claims, the digest of the body it sends, and
/// the action header.
pub struct TestForwarder {
    port: u16,
    accepted: Arc<AtomicUsize>,
    lines: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl TestForwarder {
    /// Start a listener answering with `digest` as the claimed digest of [`BODY`].
    pub fn start(digest: &str) -> TestForwarder {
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
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\n{}: {}\r\n{}: forwarded\r\nConnection: close\r\n\r\n",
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
    pub fn resolver(&self) -> Resolver {
        let mut proxy = Proxy::loopback();
        proxy.port = self.port;
        Resolver::new(proxy, Trust::empty())
    }

    /// How many connections this listener has accepted, which is the read row a9 makes: a refusal
    /// costs zero and one address costs one.
    pub fn connections(&self) -> usize {
        self.accepted.load(Ordering::Relaxed)
    }

    /// Every request line this listener has read, in the order it read them.
    pub fn request_lines(&self) -> Vec<String> {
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
