// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! Talking to the operator's local `.q` forwarder.
//!
//! The listener on `127.0.0.1:47833` is a forwarder, not a resolver the shell re-implements: it
//! takes an absolute-form request line (`GET http://spu.q/ HTTP/1.1`), turns the host into the
//! gateway's path-prefixed form, and copies the gateway's answer back with its attestation headers.
//! Two consequences for a caller:
//!
//! * the scheme has to be `http`, `httq` or `httqs`. Anything else — `https`, `ftp` — is refused
//!   with `proxy_scheme_unsupported`, so the shell keeps the scheme it was given for its own
//!   display and the request line goes out as `http` whatever was typed;
//! * only a single-label registry name is forwarded. A host with two labels, another TLD, a
//!   non-default port, or an IP address is refused, and the answer says `proxy_name_refused`.
//!
//! The PAC file is fetched from the forwarder's own `/proxy.pac` rather than regenerated here. One
//! generator decides which hosts are dialled through 47833, and a second copy in this crate would be
//! a second opinion about that set.

use crate::trust::Headers;
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

/// The forwarder's documented port, and the gateway behind it.
pub const QPROXY_DEFAULT_PORT: u16 = 47833;
pub const GATEWAY_DEFAULT_PORT: u16 = 47832;

/// The TLD set the mesh publishes names under. The forwarder reads its own from the QNS registry;
/// a caller that has configured another set passes it to [`Proxy::with_tlds`].
pub const DEFAULT_TLDS: [&str; 2] = ["q", "quantum"];

/// The origin-form path the forwarder serves its PAC from.
pub const PAC_PATH: &str = "/proxy.pac";

/// How long a connect may take before the shell reports the forwarder absent. A `.q` fetch has no
/// DNS fallback, so this bound is what turns "cr8-client is not running" into a named state rather
/// than a hung tab.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
pub const READ_TIMEOUT: Duration = Duration::from_secs(20);

/// The largest response this reader will hold. A forwarded document's `content-length` is the
/// gateway's claim, and a caller that trusts it without a bound lets one header allocate freely.
pub const MAX_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The request line has no method or no target.
    BadRequestLine,
    /// The target is origin-form: the caller is not dialling as a proxy.
    NotAbsoluteForm,
    /// The target's scheme is not `http`.
    SchemeUnsupported,
    /// The host is not a single-label registry name on the default port.
    NameRefused,
    /// Nothing is listening, or the connect was refused.
    Unreachable,
    /// The head never ended, or the body was shorter than `content-length` claimed.
    Incomplete,
    /// A header value the reader cannot use: a status line with no code, a non-numeric length.
    Malformed,
    /// The response is larger than [`MAX_RESPONSE_BYTES`].
    TooLarge,
    /// A transport error, by the std kind name so a log line states which one.
    Io(String),
}

impl Error {
    /// The name the forwarder uses for the same finding, so a status line prints one vocabulary for
    /// both halves of the path.
    pub fn name(&self) -> &'static str {
        match self {
            Error::BadRequestLine => "proxy_bad_request_line",
            Error::NotAbsoluteForm => "proxy_not_absolute_form",
            Error::SchemeUnsupported => "proxy_scheme_unsupported",
            Error::NameRefused => "proxy_name_refused",
            Error::Unreachable => "proxy_upstream_unreachable",
            Error::Incomplete => "proxy_upstream_incomplete",
            Error::Malformed => "proxy_malformed_response",
            Error::TooLarge => "proxy_body_too_large",
            Error::Io(_) => "proxy_io_error",
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        match e.kind() {
            ErrorKind::ConnectionRefused
            | ErrorKind::AddrNotAvailable
            | ErrorKind::HostUnreachable => Error::Unreachable,
            ErrorKind::UnexpectedEof => Error::Incomplete,
            _ => Error::Io(e.to_string()),
        }
    }
}

/// A URL as the address bar handed it: the scheme the reader typed, the host, and the rest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    /// The scheme exactly as typed, kept so the panel can show `httqs://` for a name fetched over
    /// the forwarder's plain `http` request line.
    pub typed_scheme: String,
    pub authority: String,
    pub path: String,
    pub query: String,
}

impl Target {
    /// Split a URL the way the forwarder splits its request line. `None` when there is no `://`.
    pub fn parse(url: &str) -> Option<Target> {
        let (scheme, rest) = url.split_once("://")?;
        let (authority, tail) = match rest.split_once('/') {
            Some((a, t)) => (a.to_string(), format!("/{t}")),
            None => (rest.to_string(), "/".to_string()),
        };
        let (path, query) = match tail.split_once('?') {
            Some((p, q)) => (p.to_string(), q.to_string()),
            None => (tail, String::new()),
        };
        Some(Target {
            typed_scheme: scheme.to_ascii_lowercase(),
            authority,
            path,
            query,
        })
    }

    /// The absolute-form target the forwarder asks for: always `http`, whatever the reader typed.
    pub fn absolute_form(&self) -> String {
        if self.query.is_empty() {
            format!("http://{}{}", self.authority, self.path)
        } else {
            format!("http://{}{}?{}", self.authority, self.path, self.query)
        }
    }
}

/// One forwarder endpoint, with the name set it is expected to accept.
#[derive(Clone, Debug)]
pub struct Proxy {
    pub host: String,
    pub port: u16,
    pub tlds: Vec<String>,
}

impl Default for Proxy {
    fn default() -> Proxy {
        Proxy::loopback()
    }
}

impl Proxy {
    pub fn loopback() -> Proxy {
        Proxy {
            host: "127.0.0.1".to_string(),
            port: QPROXY_DEFAULT_PORT,
            tlds: DEFAULT_TLDS.iter().map(|t| t.to_string()).collect(),
        }
    }

    pub fn with_tlds(mut self, tlds: &[&str]) -> Proxy {
        self.tlds = tlds
            .iter()
            .map(|t| t.trim().trim_start_matches('.').to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        self
    }

    /// Whether a typed URL belongs to the forwarder at all. This is the client's share of the same
    /// decision the PAC text encodes, and it is what keeps a plain `https://` navigation from being
    /// dialled into a listener that would refuse it.
    pub fn owns(&self, url: &str) -> bool {
        match Target::parse(url) {
            Some(t) => self.canonical_host(&t.authority).is_some(),
            None => false,
        }
    }

    /// The normalized authority for a host, or `None` when the name is not a registry name. Mirrors
    /// the forwarder's rule: strip a trailing dot, lowercase, one label, a registry TLD, and either
    /// no port or the default HTTP port.
    pub fn canonical_host(&self, authority: &str) -> Option<String> {
        let (host, port) = match authority.rsplit_once(':') {
            Some((h, p)) if p.parse::<u16>().is_ok() => (h, Some(p)),
            _ => (authority, None),
        };
        if !matches!(port, None | Some("80")) {
            return None;
        }
        let host = host.trim_end_matches('.').to_ascii_lowercase();
        let dot = host.find('.')?;
        let (label, suffix) = (&host[..dot], &host[dot + 1..]);
        if label.is_empty() || suffix.is_empty() {
            return None;
        }
        if !self.tlds.iter().any(|t| t == suffix) {
            return None;
        }
        if !label_ok(label) {
            return None;
        }
        Some(host)
    }

    /// The request line for a target, after the same name check the forwarder applies. Returning the
    /// refusal here means a name the forwarder would reject never costs a connection.
    pub fn request_line(&self, target: &Target, method: &str) -> Result<String, Error> {
        if self.canonical_host(&target.authority).is_none() {
            return Err(Error::NameRefused);
        }
        Ok(format!(
            "{} {} HTTP/1.1",
            method.to_ascii_uppercase(),
            target.absolute_form()
        ))
    }

    /// Fetch one absolute-form request. `extra` headers are sent after `Host`, which the caller fills
    /// with the registry name rather than with this address.
    pub fn fetch(
        &self,
        method: &str,
        url: &str,
        extra: &[(&str, String)],
    ) -> Result<Response, Error> {
        let target = Target::parse(url).ok_or(Error::NotAbsoluteForm)?;
        if target.typed_scheme != "http"
            && target.typed_scheme != "httq"
            && target.typed_scheme != "httqs"
        {
            return Err(Error::SchemeUnsupported);
        }
        let line = self.request_line(&target, method)?;
        let host = self
            .canonical_host(&target.authority)
            .expect("request_line checked the name");

        let addr = (self.host.as_str(), self.port);
        let sock = addr
            .to_socket_addrs()
            .map_err(|_| Error::Unreachable)?
            .next()
            .ok_or(Error::Unreachable)?;
        let mut stream = TcpStream::connect_timeout(&sock, CONNECT_TIMEOUT)?;
        stream.set_read_timeout(Some(READ_TIMEOUT))?;
        stream.set_write_timeout(Some(READ_TIMEOUT))?;

        let mut head = format!("{line}\r\nHost: {host}\r\n");
        for (k, v) in extra {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        head.push_str("Connection: close\r\n\r\n");
        stream.write_all(head.as_bytes())?;
        stream.flush()?;

        read_response(&mut stream)
    }

    /// The PAC text the forwarder serves, which is what a system proxy configuration should be given.
    pub fn pac(&self) -> Result<String, Error> {
        // The PAC path is origin-form on purpose: the forwarder answers `/proxy.pac` before it asks
        // whether the line is absolute, so this request must not be rewritten into absolute form.
        let sock = (self.host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|_| Error::Unreachable)?
            .next()
            .ok_or(Error::Unreachable)?;
        let mut stream = TcpStream::connect_timeout(&sock, CONNECT_TIMEOUT)?;
        stream.set_read_timeout(Some(READ_TIMEOUT))?;
        stream.write_all(
            format!(
                "GET {PAC_PATH} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
                self.host, self.port
            )
            .as_bytes(),
        )?;
        let resp = read_response(&mut stream)?;
        String::from_utf8(resp.body).map_err(|_| Error::Malformed)
    }
}

/// A response that reached this reader, with the headers in the form [`crate::trust`] grades.
#[derive(Clone, Debug)]
pub struct Response {
    pub status: u16,
    pub headers: Headers,
    pub body: Vec<u8>,
}

impl Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name)
    }

    /// What the forwarder did with the request: `forwarded`, `refused`, or `pac`.
    pub fn proxy_action(&self) -> Option<&str> {
        self.header(crate::trust::PROXY_HEADER)
    }
}

pub(crate) fn read_response<S: Read>(stream: &mut S) -> Result<Response, Error> {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        if let Some(at) = find_head_end(&buf) {
            break at;
        }
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Err(Error::Incomplete);
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > 64 * 1024 {
            return Err(Error::TooLarge);
        }
    };

    let head = std::str::from_utf8(&buf[..head_end]).map_err(|_| Error::Malformed)?;
    let mut lines = head.lines();
    let status_line = lines.next().ok_or(Error::Malformed)?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .ok_or(Error::Malformed)?;
    let mut headers: Vec<(String, String)> = Vec::new();
    for line in lines {
        if line.is_empty() {
            break;
        }
        let (k, v) = line.split_once(':').ok_or(Error::Malformed)?;
        headers.push((k.trim().to_string(), v.trim().to_string()));
    }
    /* The forwarder rewrites every answer's content-length from the frame it copied, so a response
     * that reaches here without a usable one did not come from the forwarder. Reading to EOF instead
     * would accept an answer whose length nobody stated, and treating a non-numeric length as 0
     * would report an empty body for a document that has one. */
    let claimed = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .map(|(_, v)| v.trim().parse::<usize>().ok())
        .ok_or(Error::Malformed)?
        .ok_or(Error::Malformed)?;
    if claimed > MAX_RESPONSE_BYTES {
        return Err(Error::TooLarge);
    }

    let mut body: Vec<u8> = buf[head_end + 4..].to_vec();
    if body.len() > claimed {
        body.truncate(claimed);
    }
    while body.len() < claimed {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Err(Error::Incomplete);
        }
        body.extend_from_slice(&chunk[..n]);
        if body.len() > MAX_RESPONSE_BYTES {
            return Err(Error::TooLarge);
        }
    }
    body.truncate(claimed);
    Ok(Response {
        status,
        headers: Headers(headers),
        body,
    })
}

fn find_head_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

/// The label rule the gateway applies before it will serve a name: 1 to 63 characters, an alphanumeric
/// at each end, and only alphanumeric or hyphen between them.
pub fn label_ok(label: &str) -> bool {
    let b = label.as_bytes();
    if b.is_empty() || b.len() > 63 {
        return false;
    }
    let alnum = |c: u8| c.is_ascii_digit() || c.is_ascii_lowercase();
    alnum(b[0]) && alnum(b[b.len() - 1]) && b.iter().all(|c| alnum(*c) || *c == b'-')
}
