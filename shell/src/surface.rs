// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! The document surface: one typed address in, one of three outcomes out, and exactly one
//! forwarder connection for the outcome that carries bytes.
//!
//! [`crate::navigate::dispatch`] decides which family a typed address belongs to and
//! [`crate::resolve::Resolver::fetch`] reads one response. What this module adds is the response
//! Lucia serves on its own scheme: the bytes that fetch read, the status the forwarder reported,
//! the content type it stated, and the policy every such response carries. The policy is written
//! here rather than inherited because `set_csp` reaches only asset-protocol HTML responses
//! (`tauri-2.13.1/src/manager/mod.rs:456`), so a document a handler Lucia registers serves would
//! otherwise run with no policy at all — a weaker position than the app page is in today under
//! `src-tauri/tauri.conf.json:20`.
//!
//! One address costs one connection. [`serve`] fetches once and builds the response from that one
//! outcome; nothing here dials again to read a header, and acceptance row a9 counts the connections
//! a loopback forwarder accepted and requires one. The same read is what makes a refusal visible as
//! a count of zero rather than inferred from a missing response.
//!
//! No Tauri type reaches this crate, so the protocol handler in `src-tauri/src/main.rs` is an
//! adapter over this function rather than a second opinion about what a served document carries.
//! Row a5 in `docs/browser-shell-plan.md` is what keeps that split, and rows a9 and a10 in
//! `docs/navigation-plan.md` section 6 grade it.

use crate::navigate::{dispatch, Family};
use crate::resolve::{Outcome, Resolver};

/// The policy every response the surface returns carries.
///
/// Every source named here is one the bundle config names too, which is the read
/// `tools/check-bundle-config.mjs` makes for `surface-csp-names-no-remote-origin` against the same
/// source set it applies to `app.security.csp`. The document families are closed on purpose:
/// `Proxy::fetch` sends one absolute-form request and reads one response
/// (`crates/qns-client/src/proxy.rs:223-260`), and this crate rewrites no subresource URL, so a
/// policy that permitted a fetch, a frame or a worker would be a permission Lucia cannot honour.
/// `docs/navigation-plan.md` section 7 records that absence, and this constant is what makes it
/// visible on the response rather than silent.
pub const CSP: &str = "default-src 'none'; script-src 'none'; style-src 'self'; img-src 'self' data:; connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'";

/// What one typed address produced.
#[derive(Debug)]
pub enum Served {
    /// The mesh family answered. `body` and `status` are what the forwarder sent and reported,
    /// `headers` are the ones the surface wrote onto it, and `trust` is the state `qns_client`
    /// graded those same bytes at. By the ruling in `PROTOCOLS.md` section 6.1 Lucia holds no
    /// signing key, so the best this reads is `digest`.
    Body {
        status: u16,
        /// In the order written. The first entry is always `content-security-policy`; a
        /// `content-type` follows it when the forwarder stated one.
        headers: Vec<(&'static str, String)>,
        body: Vec<u8>,
        trust: &'static str,
    },
    /// No bytes and one named state: either the dispatch refused the address or the forwarder never
    /// answered it. To whoever looks at the panel both are the same finding, and neither is an
    /// empty document, which is what acceptance row a13 reads.
    Refused { state: &'static str },
    /// The external family. A webview loads it, so the surface has nothing to serve for it.
    External,
}

/// Serve one typed address.
///
/// The address is fetched exactly once, and only in the mesh family. A refusal returns before any
/// dial because `dispatch` returns before any dial, and an external address is reported so the
/// caller creates a window instead of asking for bytes it will not display.
pub fn serve(resolver: &Resolver, url: &str) -> Served {
    match dispatch(resolver, url) {
        Family::External => Served::External,
        Family::Refused { state } => Served::Refused { state },
        Family::Mesh => match resolver.fetch(url) {
            Outcome::Answered {
                status,
                content_type,
                body,
                verdict,
                ..
            } => {
                let mut headers = Vec::with_capacity(2);
                headers.push(("content-security-policy", CSP.to_string()));
                if let Some(kind) = content_type {
                    headers.push(("content-type", kind));
                }
                Served::Body {
                    status,
                    headers,
                    body,
                    trust: verdict.state.name(),
                }
            }
            Outcome::Transport(e) => Served::Refused { state: e.name() },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testserver::{TestForwarder, BODY, NAME};
    use qns_client::digest_hex;
    use qns_client::proxy::{Error as ProxyError, Proxy};
    use qns_client::trust::Trust;
    use std::net::TcpListener;

    /// The policy header, read off the response rather than read off the constant beside it.
    fn policy_of<'a>(headers: &'a [(&'static str, String)]) -> Option<&'a str> {
        headers
            .iter()
            .find(|(name, _)| *name == "content-security-policy")
            .map(|(_, value)| value.as_str())
    }

    /// Row a9. One mesh address, one connection, and the bytes in the response are the bytes the
    /// listener sent — not a second read of it, which would be a different answer from the one the
    /// trust grade was built against.
    #[test]
    fn one_mesh_address_costs_one_connection_and_serves_the_bytes_the_forwarder_read() {
        let fwd = TestForwarder::start(&digest_hex(BODY));
        let served = serve(&fwd.resolver(), &format!("httqs://{NAME}/index"));

        match &served {
            Served::Body {
                status,
                headers,
                body,
                trust,
            } => {
                assert_eq!(*status, 200);
                assert_eq!(body.as_slice(), BODY);
                assert_eq!(*trust, "digest");
                assert!(
                    headers.iter().any(|(n, v)| *n == "content-type" && v == "text/html"),
                    "the forwarder stated a content type and the response does not carry it: {headers:?}"
                );
            }
            other => panic!("the forwarder answered and the surface served no body: {other:?}"),
        }
        assert_eq!(fwd.connections(), 1);
        assert_eq!(
            fwd.request_lines(),
            vec![format!("GET http://{NAME}/index HTTP/1.1")]
        );
    }

    /// Row a10. Every typed scheme the forwarder accepts produces a response, and every one of
    /// those responses carries the policy with the value this crate writes rather than an empty
    /// header that reads as present.
    #[test]
    fn every_response_the_surface_returns_carries_a_policy() {
        let fwd = TestForwarder::start(&digest_hex(BODY));
        let resolver = fwd.resolver();
        for scheme in ["httqs", "httq", "http"] {
            let served = serve(&resolver, &format!("{scheme}://{NAME}/index"));
            match &served {
                Served::Body { headers, .. } => {
                    let policy = policy_of(headers).unwrap_or_else(|| {
                        panic!("the response for {scheme}://{NAME}/ carries no policy header")
                    });
                    assert_eq!(
                        policy, CSP,
                        "the policy for {scheme} is not the one this crate writes"
                    );
                }
                other => panic!(
                    "{scheme} is a family the forwarder accepts and the surface served nothing: {other:?}"
                ),
            }
        }
        assert_eq!(fwd.connections(), 3);
    }

    /// A refusal costs nothing. The address below is the one `dispatch` exists for: `owns` reads the
    /// authority alone and returns true for it, so a caller that dispatched on `owns` would dial a
    /// listener that refuses the request line.
    #[test]
    fn an_address_the_dispatch_refuses_costs_no_connection() {
        let fwd = TestForwarder::start(&digest_hex(BODY));
        let served = serve(&fwd.resolver(), &format!("https://{NAME}/"));

        match &served {
            Served::Refused { state } => {
                assert_eq!(*state, ProxyError::SchemeUnsupported.name());
            }
            other => panic!(
                "the dispatch refused this address and the surface served something: {other:?}"
            ),
        }
        assert_eq!(fwd.connections(), 0);
        assert!(fwd.request_lines().is_empty());
    }

    /// A mesh address with no forwarder listening is a named finding rather than an empty document.
    /// The port is released before the fetch, so nothing answers it; that is the state this host is
    /// in when the operator's client is not running.
    #[test]
    fn a_mesh_address_with_no_forwarder_listening_is_a_refusal_rather_than_an_empty_document() {
        let port = {
            let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral loopback port");
            listener.local_addr().expect("the bound port").port()
        };
        let mut proxy = Proxy::loopback();
        proxy.port = port;
        let resolver = Resolver::new(proxy, Trust::empty());

        match serve(&resolver, &format!("httqs://{NAME}/")) {
            Served::Refused { state } => {
                assert_eq!(state, ProxyError::Unreachable.name());
            }
            other => panic!("nothing was listening and the surface served something: {other:?}"),
        }
    }

    /// An ordinary web address is not the surface's to serve. Reporting the family lets the caller
    /// create a window instead of asking for bytes it will not display, and it costs no connection.
    #[test]
    fn an_external_address_is_not_the_surfaces_to_serve() {
        let fwd = TestForwarder::start(&digest_hex(BODY));
        match serve(&fwd.resolver(), "https://example.com/index") {
            Served::External => {}
            other => panic!("an address the forwarder does not own was served: {other:?}"),
        }
        assert_eq!(fwd.connections(), 0);
    }
}
