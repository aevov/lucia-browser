// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! Loopback registry reader.
//!
//! The community edition carries no registry of its own, so it reads one from a
//! gateway already running on this machine. That is the only reason a socket
//! appears in this crate, and the reader refuses any host that is not loopback:
//! a build that reaches a remote address by accident should fail here rather
//! than send a name query to an unknown host.

use std::io::{Read, Write};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

use crate::{Error, Registry};

const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_RESPONSE_BYTES: usize = 1 << 20;

/// Parse, verify and (when pinned) digest-check a registry held by a local
/// gateway.
///
/// `url` must be `http://` on a loopback host. `expected_digest_hex` is the
/// sha256 recorded at release time; pass `None` only where the caller has
/// already authenticated the bytes some other way.
pub fn fetch_registry(url: &str, expected_digest_hex: Option<&str>) -> Result<Registry, Error> {
    let pin = match expected_digest_hex {
        Some(hex) => {
            let norm = hex.to_ascii_lowercase();
            if norm.len() != 64 || !norm.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(Error::BadDigestHex(hex.to_string()));
            }
            Some(norm)
        }
        None => None,
    };
    let target = Target::parse(url)?;
    let body = target.get()?;
    if let Some(expected) = pin {
        let found = crate::sha256_hex(&body);
        if found != expected {
            return Err(Error::DigestMismatch { expected, found });
        }
    }
    let src = String::from_utf8(body)
        .map_err(|e| Error::Transport(format!("registry body is not UTF-8: {e}")))?;
    Registry::from_json(&src)
}

#[derive(Debug)]
struct Target {
    host_header: String,
    addr_host: String,
    port: u16,
    path: String,
}

impl Target {
    fn parse(url: &str) -> Result<Self, Error> {
        let (scheme, rest) = url
            .split_once("://")
            .ok_or_else(|| Error::UnsupportedUrl("missing scheme".to_string()))?;
        if scheme != "http" {
            return Err(Error::UnsupportedUrl(format!(
                "scheme {scheme:?}; this reader speaks plain HTTP on loopback only"
            )));
        }
        let (authority, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/"),
        };
        if authority.is_empty() {
            return Err(Error::UnsupportedUrl("missing host".to_string()));
        }
        if authority.contains('@') {
            return Err(Error::UnsupportedUrl(
                "userinfo is not accepted in a registry URL".to_string(),
            ));
        }
        if path.contains('#') {
            return Err(Error::UnsupportedUrl(
                "fragment is not accepted in a registry URL".to_string(),
            ));
        }
        let (host, port) = split_authority(authority)?;
        if !is_loopback(host) {
            return Err(Error::NotLoopback(host.to_string()));
        }
        let host_header = match (host.contains(':'), port) {
            (true, 80) => format!("[{host}]"),
            (true, p) => format!("[{host}]:{p}"),
            (false, 80) => host.to_string(),
            (false, p) => format!("{host}:{p}"),
        };
        Ok(Target {
            host_header,
            addr_host: host.to_string(),
            port,
            path: path.to_string(),
        })
    }

    fn get(&self) -> Result<Vec<u8>, Error> {
        let addr = (self.addr_host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|e| Error::Io(e.to_string()))?
            .next()
            .ok_or_else(|| Error::Io("no address for host".to_string()))?;
        if !addr.ip().is_loopback() {
            return Err(Error::NotLoopback(addr.ip().to_string()));
        }
        let mut stream = TcpStream::connect_timeout(&addr, TIMEOUT)
            .map_err(|e| Error::Io(format!("connect {} : {e}", addr)))?;
        stream
            .set_read_timeout(Some(TIMEOUT))
            .map_err(|e| Error::Io(e.to_string()))?;
        stream
            .set_write_timeout(Some(TIMEOUT))
            .map_err(|e| Error::Io(e.to_string()))?;
        let request = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: lucia-cod-client/{}\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
            self.path,
            self.host_header,
            env!("CARGO_PKG_VERSION")
        );
        stream
            .write_all(request.as_bytes())
            .map_err(|e| Error::Io(format!("write: {e}")))?;

        let mut raw = Vec::new();
        (&mut stream)
            .take(MAX_RESPONSE_BYTES as u64 + 1)
            .read_to_end(&mut raw)
            .map_err(|e| Error::Io(format!("read: {e}")))?;
        if raw.len() > MAX_RESPONSE_BYTES {
            return Err(Error::Transport(format!(
                "response exceeds the {} byte cap",
                MAX_RESPONSE_BYTES
            )));
        }
        let (head, body) = split_response(&raw)?;
        let headers = parse_headers(head)?;
        let body = match headers.transfer_encoding {
            Some(_) => decode_chunked(body)?,
            None => match headers.content_length {
                Some(len) => {
                    if len > body.len() {
                        return Err(Error::Transport(format!(
                            "content-length {len} exceeds the {len0} bytes received",
                            len0 = body.len()
                        )));
                    }
                    body[..len].to_vec()
                }
                None => body.to_vec(),
            },
        };
        Ok(body)
    }
}

fn is_loopback(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => false,
    }
}

/// Split `host[:port]`, bracket-aware, and drop the brackets from an IPv6
/// literal so the result is usable both as a connect target and as an IP.
fn split_authority(authority: &str) -> Result<(&str, u16), Error> {
    if let Some(rest) = authority.strip_prefix('[') {
        let (host, tail) = rest
            .split_once(']')
            .ok_or_else(|| Error::UnsupportedUrl(format!("unclosed bracket in {authority:?}")))?;
        let port = match tail {
            "" => 80,
            t => t
                .strip_prefix(':')
                .and_then(|p| p.parse::<u16>().ok())
                .ok_or_else(|| Error::UnsupportedUrl(format!("bad port {t:?}")))?,
        };
        return Ok((host, port));
    }
    match authority.split_once(':') {
        Some((host, p)) => {
            if p.contains(':') {
                return Err(Error::UnsupportedUrl(format!(
                    "bare IPv6 literal {authority:?} needs brackets"
                )));
            }
            let port = p
                .parse::<u16>()
                .map_err(|_| Error::UnsupportedUrl(format!("bad port {p:?}")))?;
            Ok((host, port))
        }
        None => Ok((authority, 80)),
    }
}

fn split_response(raw: &[u8]) -> Result<(&[u8], &[u8]), Error> {
    const SEP: &[u8] = b"\r\n\r\n";
    let idx = raw
        .windows(SEP.len())
        .position(|w| w == SEP)
        .ok_or_else(|| Error::Transport("no header terminator in response".to_string()))?;
    Ok((&raw[..idx], &raw[idx + SEP.len()..]))
}

struct Headers {
    content_length: Option<usize>,
    transfer_encoding: Option<String>,
}

fn parse_headers(head: &[u8]) -> Result<Headers, Error> {
    let text = std::str::from_utf8(head)
        .map_err(|e| Error::Transport(format!("response headers are not UTF-8: {e}")))?;
    let mut lines = text.lines();
    let status_line = lines
        .next()
        .ok_or_else(|| Error::Transport("empty response".to_string()))?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .ok_or_else(|| Error::Transport(format!("unparsable status line {status_line:?}")))?;
    if !(200..300).contains(&status) {
        return Err(Error::Transport(format!("status {status}")));
    }
    let mut content_length = None;
    let mut transfer_encoding = None;
    for line in lines {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let v = v.trim();
        if k.trim().eq_ignore_ascii_case("content-length") {
            content_length = Some(
                v.parse::<usize>()
                    .map_err(|_| Error::Transport(format!("bad content-length {v:?}")))?,
            );
        } else if k.trim().eq_ignore_ascii_case("transfer-encoding") {
            transfer_encoding = Some(v.to_ascii_lowercase());
        }
    }
    if let Some(te) = &transfer_encoding {
        if te != "chunked" {
            return Err(Error::Transport(format!(
                "unsupported transfer-encoding {te:?}"
            )));
        }
    }
    Ok(Headers {
        content_length,
        transfer_encoding,
    })
}

/// Decode an HTTP/1.1 chunked body.
fn decode_chunked(mut body: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    loop {
        let idx = find_crlf(body).ok_or_else(|| {
            Error::Transport("chunk size line is missing its terminator".to_string())
        })?;
        let line = std::str::from_utf8(&body[..idx])
            .map_err(|e| Error::Transport(format!("chunk size line is not UTF-8: {e}")))?;
        let size_token = line.split(';').next().map(str::trim).unwrap_or_default();
        let size = usize::from_str_radix(size_token, 16)
            .map_err(|e| Error::Transport(format!("bad chunk size {size_token}: {e}")))?;
        body = &body[idx + 2..];
        if size == 0 {
            return Ok(out);
        }
        if body.len() < size + 2 {
            return Err(Error::Transport(format!(
                "chunk of {size} bytes is truncated at {}",
                body.len()
            )));
        }
        out.extend_from_slice(&body[..size]);
        if &body[size..size + 2] != b"\r\n" {
            return Err(Error::Transport(
                "chunk is not followed by CRLF".to_string(),
            ));
        }
        body = &body[size + 2..];
    }
}

fn find_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\r\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::mpsc::channel;

    /// A registry in the canonical shape, written out rather than derived so the
    /// fetch path is graded against a document that looks like the served one.
    const REGISTRY: &str = r#"{
      "version": 4,
      "coordinate": "rendezvous-hrw-fnv1a-fmix32-utf8-u32-weighted",
      "codEntry": "https://kv.example/api/cod",
      "conductors": [
        {"name":"A","cip":"cip-a","domain":"a.example","vercel":"q3-a.example","internalCip":"192.0.2.1","qpid":"QPID-1","role":"conductor-orbital","weight":1},
        {"name":"B","cip":"cip-b","domain":"b.example","vercel":"q3-b.example","internalCip":"192.0.2.2","qpid":"QPID-2","role":"orchestrator","weight":2},
        {"name":"C","cip":"cip-c","domain":"c.example","vercel":"q3-c.example","internalCip":"192.0.2.3","qpid":"QPID-3","role":"worker","weight":1}
      ],
      "kvDegraded": {}
    }"#;

    fn url(host: &str) -> String {
        format!("http://{host}/cod/registry.json")
    }

    /// Serve `response` once on loopback and hand back the port plus the request
    /// bytes the reader sent.
    fn serve_once(response: &'static [u8]) -> (u16, std::sync::mpsc::Receiver<Vec<u8>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let mut stream = match listener.accept() {
                Ok((s, _)) => s,
                Err(_) => return,
            };
            let mut buf = vec![0u8; 2048];
            let n = stream.read(&mut buf).unwrap_or(0);
            let _ = tx.send(buf[..n].to_vec());
            let _ = stream.write_all(response);
            let _ = stream.shutdown(std::net::Shutdown::Write);
        });
        (port, rx)
    }

    fn full_response(body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    fn chunked_response(body: &str) -> Vec<u8> {
        let mut out =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nconnection: close\r\n\r\n".to_vec();
        let bytes = body.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let take = (700).min(bytes.len() - i);
            out.extend_from_slice(format!("{:x}\r\n", take).as_bytes());
            out.extend_from_slice(&bytes[i..i + take]);
            out.extend_from_slice(b"\r\n");
            i += take;
        }
        out.extend_from_slice(b"0\r\n\r\n");
        out
    }

    #[test]
    fn a_loopback_registry_is_fetched_and_parsed() {
        let response = Box::leak(full_response(REGISTRY).into_boxed_slice());
        let (port, rx) = serve_once(response);
        let reg = fetch_registry(&url(&format!("127.0.0.1:{port}")), None).unwrap();
        assert_eq!(reg.conductors.len(), 3);
        assert_eq!(reg.resolve("key-0").unwrap().cip, "cip-b");

        let request = String::from_utf8(rx.recv().unwrap()).unwrap();
        let first = request.lines().next().unwrap();
        assert_eq!(first, "GET /cod/registry.json HTTP/1.1");
        assert!(
            request.contains(&format!("Host: 127.0.0.1:{port}\r\n")),
            "request carried no port in Host: {first}"
        );
        assert!(request.contains("Connection: close"));
    }

    #[test]
    fn a_chunked_loopback_registry_is_decoded_in_order() {
        let response = Box::leak(chunked_response(REGISTRY).into_boxed_slice());
        let (port, _rx) = serve_once(response);
        let reg = fetch_registry(&url(&format!("127.0.0.1:{port}")), None).unwrap();
        assert_eq!(reg.conductors.len(), 3);
        assert_eq!(reg.conductors[2].internal_cip, "192.0.2.3");
    }

    #[test]
    fn localhost_and_the_ipv6_loopback_address_are_accepted() {
        for host in ["localhost:1", "[::1]:1"] {
            let target = Target::parse(&url(host)).unwrap();
            assert_eq!(target.path, "/cod/registry.json");
        }
        assert_eq!(
            Target::parse("http://[::1]:47999/x").unwrap().host_header,
            "[::1]:47999"
        );
        assert_eq!(Target::parse("http://localhost/x").unwrap().port, 80);
    }

    /// The URL-level guard, graded without a name lookup or a socket.
    #[test]
    fn a_remote_host_is_refused_when_the_url_is_parsed() {
        for host in [
            "kv.example",
            "192.0.2.1",
            "169.254.169.254",
            "8.8.8.8:47999",
            "0.0.0.0",
        ] {
            let err = Target::parse(&url(host)).unwrap_err();
            assert!(matches!(err, Error::NotLoopback(_)), "{host}: {err}");
        }
    }

    /// The address-level guard, for a name whose answer is not loopback. The
    /// target is built by hand so the check runs without depending on what the
    /// test environment resolves.
    #[test]
    fn a_name_that_resolves_away_from_loopback_is_refused_before_connect() {
        let mut target = Target::parse(&url("127.0.0.1:47999")).unwrap();
        target.addr_host = "8.8.8.8".to_string();
        let err = target.get().unwrap_err();
        assert!(matches!(err, Error::NotLoopback(_)), "{err}");

        target.addr_host = "127.0.0.1".to_string();
        target.port = 1;
        let err = target.get().unwrap_err();
        assert!(matches!(err, Error::Io(_)), "loopback connect: {err}");
    }

    #[test]
    fn a_non_loopback_url_shape_is_refused() {
        let cases = [
            ("https://127.0.0.1/x", "TLS"),
            ("127.0.0.1/x", "no scheme"),
            ("ftp://127.0.0.1/x", "other scheme"),
            ("http://user:pw@127.0.0.1/x", "userinfo"),
            ("http://127.0.0.1/x#frag", "fragment"),
            ("http://[::1/x", "unclosed bracket"),
            ("http://127.0.0.1:99999/x", "port out of range"),
            ("http://::1/x", "bare ipv6"),
            ("http://127.0.0.1:notaport/x", "port not numeric"),
        ];
        for (u, what) in cases {
            let err = Target::parse(u).unwrap_err();
            assert!(
                matches!(err, Error::UnsupportedUrl(_)),
                "{what} ({u}): {err}"
            );
        }
        assert_eq!(Target::parse("http://127.0.0.1").unwrap().port, 80);
        assert_eq!(Target::parse("http://127.0.0.1").unwrap().path, "/");
    }

    #[test]
    fn a_pinned_digest_mismatch_refuses_a_served_registry() {
        let response = Box::leak(full_response(REGISTRY).into_boxed_slice());
        let (port, _rx) = serve_once(response);
        let err = fetch_registry(
            &url(&format!("127.0.0.1:{port}")),
            Some("f".repeat(64).as_str()),
        )
        .unwrap_err();
        assert!(matches!(err, Error::DigestMismatch { .. }), "{err}");
        let err = fetch_registry(&url(&format!("127.0.0.1:{port}")), Some("nope")).unwrap_err();
        assert!(matches!(err, Error::BadDigestHex(_)), "{err}");

        let pin = crate::sha256_hex(REGISTRY.as_bytes());
        let (port, _rx) = serve_once(response);
        let reg = fetch_registry(&url(&format!("127.0.0.1:{port}")), Some(&pin)).unwrap();
        assert_eq!(reg.conductors.len(), 3);
    }

    /// Each body here is a valid registry, so a status guard is the only thing
    /// that can refuse the response.
    #[test]
    fn a_non_2xx_status_is_refused_even_when_the_body_parses() {
        for code in ["404 Not Found", "302 Found", "500 Internal Server Error"] {
            let raw = format!(
                "HTTP/1.1 {code}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{REGISTRY}",
                REGISTRY.len()
            )
            .into_bytes();
            let response = Box::leak(raw.into_boxed_slice());
            let (port, _rx) = serve_once(response);
            let err = fetch_registry(&url(&format!("127.0.0.1:{port}")), None).unwrap_err();
            assert!(matches!(err, Error::Transport(_)), "{code}: {err}");
        }
    }

    #[test]
    fn an_unparsable_response_is_refused() {
        let cases = [
            (
                b"garbage without a status line\r\n\r\n".to_vec(),
                "no status line",
            ),
            (
                b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nshort".to_vec(),
                "body shorter than content-length",
            ),
            (
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\nx".to_vec(),
                "unsupported transfer-encoding",
            ),
            (b"HTTP/1.1 200 OK\r\n\r\n".to_vec(), "empty body"),
            (b"nothing at all".to_vec(), "no header terminator"),
        ];
        for (raw, what) in cases {
            let response = Box::leak(raw.into_boxed_slice());
            let (port, _rx) = serve_once(response);
            let err = fetch_registry(&url(&format!("127.0.0.1:{port}")), None).unwrap_err();
            assert!(
                matches!(err, Error::Transport(_) | Error::MalformedJson(_)),
                "{what}: {err}"
            );
        }
    }

    #[test]
    fn chunked_decoding_handles_extensions_and_refuses_damage() {
        assert_eq!(decode_chunked(b"3\r\nabc\r\n0\r\n\r\n").unwrap(), b"abc");
        assert_eq!(
            decode_chunked(b"3;ext=1\r\nabc\r\n0\r\ntrailer: x\r\n\r\n").unwrap(),
            b"abc"
        );
        assert_eq!(decode_chunked(b"0\r\n\r\n").unwrap(), b"");
        assert_eq!(
            decode_chunked(b"2\r\nab\r\n2\r\ncd\r\n0\r\n\r\n").unwrap(),
            b"abcd"
        );
        for bad in [
            b"3\r\nab\r\n0\r\n\r\n".to_vec(),
            b"3\r\nabcdef\r\n0\r\n\r\n".to_vec(),
            b"zz\r\nabc\r\n0\r\n\r\n".to_vec(),
            b"3 abc\r\n0\r\n\r\n".to_vec(),
            b"3\r\nabc".to_vec(),
        ] {
            let err = decode_chunked(&bad).unwrap_err();
            assert!(
                matches!(err, Error::Transport(_)),
                "{:?}: {err}",
                String::from_utf8_lossy(&bad)
            );
        }
    }
}
