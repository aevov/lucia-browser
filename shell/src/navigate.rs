// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! Which family one typed address belongs to, and the state a refused address carries.
//!
//! `Resolver::owns` reads the authority and nothing else: it returns true for `https://station.q/`
//! because `canonical_host` never looks at the scheme, while `Proxy::fetch` refuses that same
//! address with `proxy_scheme_unsupported`. A bundle that dispatched on `owns` alone would send a
//! registry name typed with `https` down a path that refuses it and then report nothing about why.
//! The rule below reads both halves.
//!
//! Every refusal it returns names a state `Proxy::fetch` would have returned for that address, in
//! the order the crate checks them: the parse at `crates/qns-client/src/proxy.rs:229`, the scheme at
//! `:230-235`, and the name at `:236` through `request_line`, whose own check reads `:211`. So the
//! dispatch invents no vocabulary of its own, and a test can call `fetch` on every address it
//! refuses and require the two names to agree. All three of those refusals return before a connect,
//! which is what makes that comparison possible with no listener running.
//!
//! This is a rule about a typed string, so it lives here rather than in the bundle: no Tauri type
//! reaches this crate, and `cargo test -p browser-shell` grades it on a machine with no webkit
//! headers. `docs/navigation-plan.md` section 4 is the table it implements, and acceptance rows a8
//! and a13 grade it.

use qns_client::proxy::{Error as ProxyError, Target};

use crate::resolve::Resolver;

/// What one typed address belongs to. The three are exclusive: an address in no family is a
/// refusal rather than a mesh fetch, so a caller cannot read a family and a state at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// The forwarder takes it. The typed address is handed to [`Resolver::fetch`] unchanged,
    /// because the request line goes out as `http` whatever was typed and that is the crate's rule
    /// rather than this module's.
    Mesh,
    /// A webview takes it: `http` or `https` over an authority that is not a registry name.
    External,
    /// Neither takes it. `state` is the name the forwarder uses for the same finding, so the panel
    /// prints one vocabulary for both halves of the path.
    Refused { state: &'static str },
}

impl Family {
    /// The state a refusal carries, or `None` for the two families that load something. A caller
    /// that prints a state for a family it did not refuse would be reporting a finding for bytes it
    /// never asked for, which is the read acceptance row a3 makes impossible for a fetch and this
    /// makes impossible for a dispatch.
    pub fn refusal(&self) -> Option<&'static str> {
        match self {
            Family::Refused { state } => Some(state),
            Family::Mesh | Family::External => None,
        }
    }
}

/// The three schemes the forwarder accepts. `qns_client::proxy` checks these before it looks at the
/// name, so an address that fails both gets the scheme's state.
fn forwarder_accepts_scheme(scheme: &str) -> bool {
    matches!(scheme, "http" | "httq" | "httqs")
}

/// The schemes a webview loads. `WebviewUrl::External` carries http or https only, so a typed
/// address in neither set is refused by both halves and no family takes it.
fn webview_accepts_scheme(scheme: &str) -> bool {
    matches!(scheme, "http" | "https")
}

/// Which family `url` belongs to, measured against the resolver's forwarder and the TLD set that
/// forwarder is expected to accept.
///
/// A registry name typed with `https` is refused rather than rewritten. The scheme rule is the
/// forwarder's, and a rewrite here would be a second opinion about it, which is the argument
/// `crates/qns-client/src/proxy.rs:17-19` already makes about the PAC file.
pub fn dispatch(resolver: &Resolver, url: &str) -> Family {
    let Some(target) = Target::parse(url) else {
        return Family::Refused {
            state: ProxyError::NotAbsoluteForm.name(),
        };
    };
    let scheme = target.typed_scheme.as_str();
    if resolver.proxy().canonical_host(&target.authority).is_some() {
        return if forwarder_accepts_scheme(scheme) {
            Family::Mesh
        } else {
            Family::Refused {
                state: ProxyError::SchemeUnsupported.name(),
            }
        };
    }
    if webview_accepts_scheme(scheme) {
        return Family::External;
    }
    if forwarder_accepts_scheme(scheme) {
        return Family::Refused {
            state: ProxyError::NameRefused.name(),
        };
    }
    Family::Refused {
        state: ProxyError::SchemeUnsupported.name(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolve::Outcome;
    use qns_client::proxy::Proxy;
    use qns_client::trust::Trust;

    /// The fixture name `resolve`'s own tests use, so the shell does not carry a second opinion
    /// about which names exist.
    const NAME: &str = "station.q";

    /// The three states this module can refuse with, read from the crate rather than typed.
    fn refusals() -> [&'static str; 3] {
        [
            ProxyError::NotAbsoluteForm.name(),
            ProxyError::SchemeUnsupported.name(),
            ProxyError::NameRefused.name(),
        ]
    }

    /// A resolver whose forwarder port has been released, so a dispatch that let a refused address
    /// through to a connection would read `proxy_upstream_unreachable` rather than the state it
    /// named.
    fn unlistened_resolver() -> Resolver {
        let port = {
            let listener =
                std::net::TcpListener::bind("127.0.0.1:0").expect("an ephemeral loopback port");
            listener.local_addr().expect("the bound port").port()
        };
        let mut proxy = Proxy::loopback();
        proxy.port = port;
        Resolver::new(proxy, Trust::empty())
    }

    #[test]
    fn a_registry_name_in_each_scheme_the_forwarder_accepts_is_a_mesh_fetch() {
        let resolver = unlistened_resolver();
        let taken = [
            format!("httq://{NAME}/index"),
            format!("httqs://{NAME}/index"),
            format!("http://{NAME}/index"),
            format!("HTTP://{NAME}/index"),
            format!("httqs://{NAME}:80/index"),
        ];
        for url in taken {
            assert_eq!(dispatch(&resolver, &url), Family::Mesh, "{url}");
            assert_eq!(Family::Mesh.refusal(), None, "{url}");
        }
    }

    #[test]
    fn a_registry_name_typed_with_https_is_refused_rather_than_rewritten() {
        let resolver = unlistened_resolver();
        // The two reads disagree, and that disagreement is the reason this row exists: `owns` reads
        // the authority and returns true, while the dispatch reads the scheme and refuses. A bundle
        // that asked `owns` and then fetched would reach a refusal and print no state for it.
        for url in [format!("https://{NAME}/"), format!("https://{NAME}/index")] {
            assert!(resolver.owns(&url), "{url}");
            assert_eq!(
                dispatch(&resolver, &url),
                Family::Refused {
                    state: ProxyError::SchemeUnsupported.name()
                },
                "{url}"
            );
        }
    }

    #[test]
    fn a_string_with_no_scheme_is_not_absolute_form() {
        let resolver = unlistened_resolver();
        let bare = [NAME, "/index", "//station.q/", "", "station"];
        for url in bare {
            assert_eq!(
                dispatch(&resolver, url),
                Family::Refused {
                    state: ProxyError::NotAbsoluteForm.name()
                },
                "{url:?}"
            );
        }
    }

    #[test]
    fn an_ordinary_web_address_is_external_and_the_forwarder_does_not_own_it() {
        let resolver = unlistened_resolver();
        let outside = [
            "https://example.com/",
            "http://example.com/path?q=1",
            "https://two.labels.station.q/",
            "http://127.0.0.1:47833/",
        ];
        for url in outside {
            assert_eq!(dispatch(&resolver, url), Family::External, "{url}");
            assert_eq!(Family::External.refusal(), None, "{url}");
            assert!(!resolver.owns(url), "{url}");
        }
    }

    #[test]
    fn a_name_the_forwarder_would_refuse_is_not_handed_to_the_webview() {
        let resolver = unlistened_resolver();
        // `httq` and `httqs` are schemes the forwarder accepts and a webview cannot load, so a name
        // the forwarder refuses by name is a refusal here rather than an external navigation that
        // would fail with no finding.
        let refused = [
            format!("httq://two.labels.{NAME}/"),
            format!("httqs://two.labels.{NAME}/"),
            format!("httq://{NAME}:8080/"),
            format!("httqs://{NAME}:8080/"),
        ];
        for url in refused {
            assert_eq!(
                dispatch(&resolver, &url),
                Family::Refused {
                    state: ProxyError::NameRefused.name()
                },
                "{url}"
            );
            assert!(!resolver.owns(&url), "{url}");
        }
    }

    #[test]
    fn every_refusal_names_the_state_the_forwarder_would_have_returned() {
        let resolver = unlistened_resolver();
        // The table is `docs/navigation-plan.md` section 4's refusals. Each address is dispatched
        // and then handed to the crate that owns the rule, and the two names must agree: a dispatch
        // that named a state the forwarder would not have returned would be a second vocabulary.
        // All three refusals return before a connect, so this row costs no connection.
        let refused = [
            (format!("https://{NAME}/"), ProxyError::SchemeUnsupported),
            (format!("ftp://{NAME}/"), ProxyError::SchemeUnsupported),
            (
                "ftp://example.com/".to_string(),
                ProxyError::SchemeUnsupported,
            ),
            (format!("gopher://{NAME}/"), ProxyError::SchemeUnsupported),
            (format!("aevov://{NAME}/"), ProxyError::SchemeUnsupported),
            (
                format!("httq://two.labels.{NAME}/"),
                ProxyError::NameRefused,
            ),
            (format!("httqs://{NAME}:8080/"), ProxyError::NameRefused),
            (NAME.to_string(), ProxyError::NotAbsoluteForm),
        ];
        for (url, want) in refused {
            let family = dispatch(&resolver, &url);
            assert_eq!(family, Family::Refused { state: want.name() }, "{url}");
            match resolver.fetch(&url) {
                Outcome::Transport(e) => assert_eq!(e.name(), want.name(), "{url}"),
                Outcome::Answered { .. } => {
                    panic!("{url} was refused before a connect and the forwarder answered it")
                }
            }
        }
    }

    #[test]
    fn a_mesh_address_is_never_one_the_forwarder_would_refuse_by_scheme_or_name() {
        let resolver = unlistened_resolver();
        // The complement of the row above: an address in the mesh family is not one the forwarder
        // would turn away by name or scheme. Nothing is listening on the released port, and that
        // absence is itself a transport finding the row a3 grades rather than one of the three
        // refusals `refusals` reads.
        let taken = [
            format!("httq://{NAME}/"),
            format!("httqs://{NAME}/"),
            format!("http://{NAME}/"),
        ];
        for url in taken {
            match resolver.fetch(&url) {
                Outcome::Transport(e) => assert!(
                    !refusals().contains(&e.name()),
                    "{url} was refused by the forwarder as {}",
                    e.name()
                ),
                // A live forwarder happened to be listening on the released port. That is an
                // answer, not a refusal, so the row's claim still holds.
                Outcome::Answered { .. } => {}
            }
        }
    }
}
