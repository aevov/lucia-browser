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
    /// The name the front-end reads for this family: `mesh`, `external` or `refused`.
    ///
    /// The three names live here rather than beside the command that prints them because a
    /// vocabulary stated in two places drifts, and because [`Family::refusal`] and [`outcome`] both
    /// read it: a refusal's name and a refusal's state are produced by one call, so a row can
    /// require that the string a command returns carries the state the dispatch named under the
    /// name the dispatch gave that family.
    pub fn name(self) -> &'static str {
        match self {
            Family::Mesh => "mesh",
            Family::External => "external",
            Family::Refused { .. } => "refused",
        }
    }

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

/// The scheme Lucia serves its own documents on.
///
/// One name in one place: the binary registers its protocol handler under this constant and
/// [`document_url`] builds a URL from it, so the two cannot drift. The name is this repository's
/// product name and not an operator's, because a scheme is published in every document the bundle
/// serves and in the origin a platform reports for it.
pub const SCHEME: &str = "lucia";

/// The URL a webview loads for a mesh address: Lucia's own scheme, with the typed address carried
/// in the path.
///
/// The address is not encoded. A URL path admits `:` and `//` as literal characters, so
/// `httqs://station.q/index` survives a parse as the path `/httqs://station.q/index` and
/// [`address_of`] reads it back unchanged; a query survives beside it. Two bounds are measured
/// rather than assumed and are recorded in `docs/navigation-plan.md` section 4: a fragment is not
/// part of a request's path, so `#frag` is dropped, and a space is percent-encoded to `%20`,
/// which is what a request line should carry anyway.
pub fn document_url(address: &str) -> String {
    format!("{SCHEME}://localhost/{address}")
}

/// The typed address a served document URL carries.
///
/// `path_and_query` is what the protocol handler reads off the request the webview made
/// (`http::Uri::path_and_query`), which is the path plus `?query` and always begins with the `/`
/// that separates it from the authority. Reading the path alone would drop a query.
pub fn address_of(path_and_query: &str) -> &str {
    path_and_query.strip_prefix('/').unwrap_or(path_and_query)
}

/// The value one addressing command returns, as JSON.
///
/// The shape is decided here rather than in the binary for the reason `payload` and `tab_list` are
/// decided here: the front-end reads it and the binary writes it, and a shape stated in two places
/// drifts between them. Three names and nothing else. `family` is one of the three the dispatch
/// names, `label` is the window a command resolved against the windows the binary holds, and
/// `state` is the name `qns_client` chose.
///
/// The premise that lets this be built by formatting rather than by escaping is narrow and is
/// stated here rather than assumed downstream: none of the three values is text from the address
/// field. `family` is one of three fixed names, `state` is either empty or a name the forwarder
/// crate chose, and `label` is a key read out of `Manager::webview_windows`, which the binary
/// fills with `tab-<n>` or with the label `src-tauri/tauri.conf.json` declares. An address typed
/// into the field reaches none of them, which is what acceptance row a13 reads: the string carries
/// the finding and the typed address stays in the front-end's own field.
pub fn outcome(family: &str, label: &str, state: &str) -> String {
    format!(r#"{{"family":"{family}","label":"{label}","state":"{state}"}}"#)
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

    /// The four addresses the mesh family takes, read from the `docs/navigation-plan.md` section 4
    /// table: one per typed scheme the forwarder accepts, and one carrying a query.
    const MESH: [&str; 4] = [
        "httq://station.q/index",
        "httqs://station.q/",
        "http://station.q/index?q=1",
        "httqs://station.q:80/index",
    ];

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

    /// The pair the protocol handler reads with has to round trip. The handler rebuilds the typed
    /// address from the request the webview made and then serves that address, so if the pair did
    /// not agree, a mesh document would be served from a different address from the one the
    /// operator typed and the bytes would be a second read rather than the read the dispatch
    /// graded. This is the edit a9's claim depends on: one address, one connection.
    #[test]
    fn the_address_read_back_from_a_document_url_is_the_one_that_was_typed() {
        let resolver = unlistened_resolver();
        let prefix = format!("{SCHEME}://localhost/");
        for url in MESH {
            let document = document_url(url);
            let path = document.strip_prefix(&prefix).unwrap_or_else(|| {
                panic!("the document URL for {url} does not begin with {prefix}")
            });
            // A request the webview made carries the path with the `/` that separated it from the
            // authority, which is the form `address_of` is given.
            let request_path = format!("/{path}");
            assert_eq!(address_of(&request_path), url);
            assert_eq!(
                dispatch(&resolver, address_of(&request_path)),
                dispatch(&resolver, url),
                "{url} did not come back as the family it was dispatched in"
            );
        }
    }

    /// A document URL is not an address the forwarder would take, which is why the handler rebuilds
    /// the address rather than handing the request URI to `serve`. `dispatch` reads the scheme and
    /// `lucia` is in neither set, so the document URL on its own would be refused with
    /// `proxy_scheme_unsupported` and every mesh document would arrive blank.
    #[test]
    fn a_document_url_handed_to_the_dispatch_is_a_refusal_rather_than_a_mesh_fetch() {
        let resolver = unlistened_resolver();
        for url in MESH {
            assert_eq!(
                dispatch(&resolver, &document_url(url)),
                Family::Refused {
                    state: ProxyError::SchemeUnsupported.name()
                },
                "{url}"
            );
        }
    }

    /// The string a command returns for a refusal carries the name this module gave that family and
    /// the state the forwarder named for the same address. Both halves are read out of `dispatch`
    /// rather than written twice, so a row can require that they agree.
    #[test]
    fn the_string_a_command_returns_carries_the_name_and_the_state_the_dispatch_named() {
        let resolver = unlistened_resolver();
        let refused = ["station.q", "/index", &format!("https://{NAME}/")];
        for address in refused {
            let family = dispatch(&resolver, address);
            let state = match family.refusal() {
                Some(state) => state,
                None => panic!("{address} dispatched to a family that loads something"),
            };
            let text = outcome(family.name(), "", state);
            let read: serde_json::Value = serde_json::from_str(&text)
                .unwrap_or_else(|error| panic!("{text} is not the JSON this wrote: {error}"));
            let mut keys: Vec<&str> = match read.as_object() {
                Some(object) => object.keys().map(String::as_str).collect(),
                None => panic!("{text} is not one object"),
            };
            keys.sort();
            assert_eq!(keys, ["family", "label", "state"], "{text}");
            assert_eq!(read["family"], "refused", "{text}");
            assert_eq!(read["label"], "", "{text}");
            assert_eq!(read["state"], state, "{text}");
        }
    }

    /// The two families that load something return no state, so a command cannot print a finding for
    /// bytes it never asked for. `refusal` already reads `None` for both; this reads the string the
    /// command would return for them.
    #[test]
    fn the_two_families_that_load_something_return_no_state() {
        let resolver = unlistened_resolver();
        let mut names = Vec::new();
        for address in MESH {
            let family = dispatch(&resolver, address);
            names.push(family.name());
            let text = outcome(family.name(), "tab-1", family.refusal().unwrap_or(""));
            let read: serde_json::Value =
                serde_json::from_str(&text).expect("the outcome is one object");
            assert_eq!(read["family"], "mesh", "{address}");
            assert_eq!(read["label"], "tab-1", "{address}");
            assert_eq!(read["state"], "", "{address}");
        }
        let outside = dispatch(&resolver, "https://example.com/");
        names.push(outside.name());
        let text = outcome(outside.name(), "tab-1", outside.refusal().unwrap_or(""));
        let read: serde_json::Value =
            serde_json::from_str(&text).expect("the outcome is one object");
        assert_eq!(read["family"], "external");
        assert_eq!(read["state"], "");
        names.sort();
        assert_eq!(names, ["external", "mesh", "mesh", "mesh", "mesh"]);
    }

    /// Row a13's premise, read on the string rather than on the code that builds it: the address the
    /// operator typed reaches no part of the return value. The finding travels and the address does
    /// not, which is what lets the front-end keep the typed text in its own field across a refusal.
    #[test]
    fn the_typed_address_is_not_in_the_string_a_command_returns() {
        let resolver = unlistened_resolver();
        let mut every: Vec<String> = MESH.iter().map(|address| address.to_string()).collect();
        every.push("https://example.com/".to_string());
        every.push("station.q".to_string());
        every.push(format!("https://{NAME}/"));
        for address in &every {
            let family = dispatch(&resolver, address);
            let text = outcome(family.name(), "tab-1", family.refusal().unwrap_or(""));
            assert!(
                !text.contains(address.as_str()),
                "the typed address reached the return value: {text} for {address}"
            );
        }
    }
}
