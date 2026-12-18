// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! The Lucia bundle: one front-end, twelve commands and one document protocol.
//!
//! No card field is named here. `draw_payload` returns the string `browser_shell::payload`
//! produced, which is the same function `shell/examples/draw_json.rs` runs and the same
//! string `tools/shell-render-test.mjs` grades, so the front-end's contract lives in one
//! crate rather than in three places that can disagree. `tools/shell-render-local.sh`
//! greps this directory for the payload's field names and fails if one appears.
//!
//! `list_tabs` follows the same split one step later: it returns the string
//! `browser_shell::tab_list` produced over the windows the binary holds, and
//! `tools/tab-list-local.sh` greps this directory for that call so the graded text is the
//! text the command returns.
//!
//! The addressing commands read five rules out of `browser_shell` and adapt them to a window:
//! `dispatch` says which family a typed address belongs to, `Family::name` and `outcome` decide the
//! string a command returns, `document_url` and `address_of` carry a mesh address across the scheme
//! boundary, and `serve` decides what a served document carries. Nothing below decides a family,
//! names a forwarder state, builds a URL shape or writes the JSON a front-end parses, which is what
//! keeps `docs/navigation-plan.md` rows a8 to a13 gradable on a machine with no webkit headers.

use browser_shell::Session;
use nara_engine::NaraRuntime;
use quantumfs::QuantumFS;
use std::sync::Arc;
use tokio::sync::RwLock;

/// The one state in this file that no crate named.
///
/// Every refusal from the forwarder carries a state `qns_client` chose and those arrive from
/// `browser_shell`. Closing the last window is the one refusal this binary makes on its own
/// account: it would leave a running process with no window and no way to open one from the
/// interface, so the command refuses and says why. `docs/navigation-plan.md` section 5 records it.
const LAST_WINDOW: &str = "last-window";

/// The session, the cursor the window keeps over its draw queue, and the store directory
/// the session was opened against.
struct Shell {
    session: Session,
    cursor: usize,
}

type Shared = tokio::sync::Mutex<Shell>;

/// What one typed address asks the binary to do.
///
/// The three variants are the three families `docs/navigation-plan.md` section 4 names, so a
/// caller cannot hold a family and a state at once. `name` is the string `browser_shell` gives that
/// family, so the vocabulary is decided in the crate and not written twice here. A refusal is not
/// an error: the command returns it as an outcome the front-end prints, which is acceptance row
/// a13's read. `Err` is reserved for a URL the crate produced and the platform's parser will not
/// read.
enum Read {
    Mesh {
        name: &'static str,
        url: tauri::Url,
    },
    External {
        name: &'static str,
        url: tauri::Url,
    },
    Refused {
        name: &'static str,
        state: &'static str,
    },
}

/// Read one typed address the way both addressing commands read it.
fn read(address: &str) -> Result<Read, String> {
    let resolver = browser_shell::Resolver::default();
    let family = browser_shell::dispatch(&resolver, address);
    let name = family.name();
    match family {
        browser_shell::Family::Refused { state } => Ok(Read::Refused { name, state }),
        browser_shell::Family::Mesh => Ok(Read::Mesh {
            name,
            url: tauri::Url::parse(&browser_shell::document_url(address))
                .map_err(|e| format!("cannot build a document URL for {address}: {e}"))?,
        }),
        browser_shell::Family::External => Ok(Read::External {
            name,
            url: tauri::Url::parse(address)
                .map_err(|e| format!("cannot read {address} as a URL: {e}"))?,
        }),
    }
}

/// The window a command names, or the error that says the binary holds no such window.
fn held<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    label: &str,
) -> Result<tauri::webview::WebviewWindow<R>, String> {
    use tauri::Manager;
    app.get_webview_window(label)
        .ok_or_else(|| format!("the binary holds no window labelled {label}"))
}

/// The label the next window takes: the first `tab-<n>` the binary does not already hold.
///
/// Tauri refuses two windows with one label and the strip prints labels, so the name is chosen
/// against the windows that exist rather than counted. A closed window frees its name, and this
/// reads the map again each time instead of keeping a counter that would drift from it.
fn next_label<R: tauri::Runtime>(app: &tauri::AppHandle<R>) -> String {
    use tauri::Manager;
    let held = app.webview_windows();
    let mut n = 1usize;
    loop {
        let candidate = format!("tab-{n}");
        if !held.contains_key(&candidate) {
            return candidate;
        }
        n += 1;
    }
}

/// One response the document protocol builds.
///
/// The policy is present on every response this function returns, whether `serve` wrote it or the
/// handler had to add it: a document served on Lucia's own scheme would otherwise run with no
/// policy at all, because `set_csp` reaches only asset-protocol responses
/// (`tauri-2.13.1/src/manager/mod.rs:456`).
fn response(
    status: u16,
    headers: &[(&'static str, String)],
    body: Vec<u8>,
) -> tauri::http::Response<Vec<u8>> {
    let mut written: Vec<(&'static str, String)> = headers.to_vec();
    if !written
        .iter()
        .any(|(name, _)| *name == "content-security-policy")
    {
        written.insert(
            0,
            ("content-security-policy", browser_shell::CSP.to_string()),
        );
    }
    let mut builder = tauri::http::Response::builder().status(status);
    for (name, value) in &written {
        // A content type the forwarder stated is a value from outside this process, and `http`
        // refuses a header value it cannot represent. Skipping that one header keeps the bytes and
        // the policy; an abort in the spawned thread would answer the request with no response at
        // all, so the thread keeps serving and the one header is the thing dropped.
        if let Ok(parsed) = tauri::http::HeaderValue::from_str(value) {
            builder = builder.header(*name, parsed);
        }
    }
    builder
        .body(body)
        .expect("every header was accepted, and a status code always builds")
}

/// Serve one document Lucia produced, on the scheme `browser_shell::SCHEME` names.
///
/// The asynchronous form because `Resolver::fetch` is blocking `std::net` I/O, which
/// `shell/src/resolve.rs` records; a synchronous handler would hold the webview's resource thread
/// for up to `CONNECT_TIMEOUT` plus `READ_TIMEOUT`, 25 seconds, per request. The work runs on a
/// thread of its own and the responder moves into it.
///
/// The address is read back out of the request with `browser_shell::address_of`, because the
/// document URL's own scheme is Lucia's and `dispatch` would refuse it. A row in the shell suite
/// grades that read: handing a document URL to the dispatch is a refusal rather than a mesh fetch.
fn document_protocol(
    _context: tauri::UriSchemeContext<'_, tauri::Wry>,
    request: tauri::http::Request<Vec<u8>>,
    responder: tauri::UriSchemeResponder,
) {
    let path = request
        .uri()
        .path_and_query()
        .map(|pair| pair.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());
    std::thread::spawn(move || {
        let address = browser_shell::address_of(&path);
        let resolver = browser_shell::Resolver::default();
        responder.respond(match browser_shell::serve(&resolver, address) {
            browser_shell::Served::Body {
                status,
                headers,
                body,
                ..
            } => response(status, &headers, body),
            // A refusal is a named finding rather than an empty document, which is the read
            // acceptance row a13 makes. The body says which state, so a blank tab never appears.
            browser_shell::Served::Refused { state } => response(
                tauri::http::StatusCode::SERVICE_UNAVAILABLE.as_u16(),
                &[("content-type", "text/plain; charset=utf-8".to_string())],
                format!("{state}\n").into_bytes(),
            ),
            // An address in the external family is not served on Lucia's scheme. A webview loads
            // it directly, and serving it here would be a second path to the same document.
            browser_shell::Served::External => response(
                tauri::http::StatusCode::NOT_FOUND.as_u16(),
                &[("content-type", "text/plain; charset=utf-8".to_string())],
                b"the address belongs to the external family\n".to_vec(),
            ),
        });
    });
}

#[tauri::command]
async fn run_acl(shell: tauri::State<'_, Shared>, script: String) -> Result<String, String> {
    let mut guard = shell.lock().await;
    guard.session.run_acl(&script).await
}

/// The payload for whatever this window has not read from the queue yet, as JSON.
#[tauri::command]
async fn draw_payload(shell: tauri::State<'_, Shared>) -> Result<String, String> {
    let mut guard = shell.lock().await;
    let state = &mut *guard;
    let drawn = state.session.draw_since(&mut state.cursor).await;
    browser_shell::payload(&drawn).map_err(|e| e.to_string())
}

/// Every window the binary holds, as the labels and titles the front-end reads.
///
/// The order is decided in `browser_shell::tab_list`, not here: `Manager::webview_windows`
/// returns a `HashMap`, so the order this loop reads the windows in is not a rule anything
/// states, and a strip that printed it would move a tab when an unrelated one closed.
#[tauri::command]
async fn list_tabs(app: tauri::AppHandle) -> String {
    use tauri::Manager;
    let mut tabs = Vec::new();
    for (label, window) in app.webview_windows() {
        // A title that cannot be read is reported as the label rather than dropping the entry.
        // The label is what a close command resolves against either way, and a window missing
        // from the list is the defect acceptance row a11 names.
        let title = window.title().unwrap_or_else(|_| label.clone());
        tabs.push(browser_shell::Tab { label, title });
    }
    browser_shell::tab_list(&tabs)
}

/// Open one typed address in a window the binary does not hold yet.
///
/// A refusal opens nothing and comes back as the state the dispatch named, which is acceptance
/// row a13's read: no tab is left showing a blank page for an address neither family takes.
#[tauri::command]
async fn create_tab(app: tauri::AppHandle, address: String) -> Result<String, String> {
    let label = next_label(&app);
    let (family, form) = match read(&address)? {
        Read::Refused { name, state } => return Ok(browser_shell::outcome(name, "", state)),
        Read::Mesh { name, url } => (name, tauri::WebviewUrl::CustomProtocol(url)),
        Read::External { name, url } => (name, tauri::WebviewUrl::External(url)),
    };
    tauri::webview::WebviewWindowBuilder::new(&app, label.clone(), form)
        .title(address.clone())
        .build()
        .map_err(|e| format!("cannot open {label}: {e}"))?;
    Ok(browser_shell::outcome(family, &label, ""))
}

/// Move one window the binary already holds to a typed address.
///
/// The window is resolved before the address is read, so the label echoed back names a window the
/// binary holds rather than text the caller sent.
#[tauri::command]
async fn navigate(app: tauri::AppHandle, label: String, address: String) -> Result<String, String> {
    let window = held(&app, &label)?;
    let (family, url) = match read(&address)? {
        Read::Refused { name, state } => return Ok(browser_shell::outcome(name, "", state)),
        Read::Mesh { name, url } => (name, url),
        Read::External { name, url } => (name, url),
    };
    window
        .navigate(url)
        .map_err(|e| format!("cannot move {label} to {address}: {e}"))?;
    Ok(browser_shell::outcome(family, &label, ""))
}

/// Close one window. The last one is refused rather than closed.
#[tauri::command]
async fn close_tab(app: tauri::AppHandle, label: String) -> Result<(), String> {
    use tauri::Manager;
    if app.webview_windows().len() <= 1 {
        return Err(LAST_WINDOW.to_string());
    }
    held(&app, &label)?
        .close()
        .map_err(|e| format!("cannot close {label}: {e}"))
}

/// Give one window the input focus.
#[tauri::command]
async fn focus_tab(app: tauri::AppHandle, label: String) -> Result<(), String> {
    held(&app, &label)?
        .set_focus()
        .map_err(|e| format!("cannot focus {label}: {e}"))
}

/// Step one window back through its own history.
///
/// Tauri 2.13.1 exposes `navigate`, `reload`, `url` and `eval` on a `WebviewWindow` and no history
/// method. `docs/navigation-plan.md` section 3 records the alternative this rejects: a direct
/// `wry` dependency would be a second path to the same webview and a version to keep in step with
/// the one tauri-runtime-wry already selects.
#[tauri::command]
async fn go_back(app: tauri::AppHandle, label: String) -> Result<(), String> {
    held(&app, &label)?
        .eval("history.back()")
        .map_err(|e| format!("cannot step {label} back: {e}"))
}

/// Step one window forward through its own history, for the reason `go_back` records.
#[tauri::command]
async fn go_forward(app: tauri::AppHandle, label: String) -> Result<(), String> {
    held(&app, &label)?
        .eval("history.forward()")
        .map_err(|e| format!("cannot step {label} forward: {e}"))
}

/// Reload one window's current document.
#[tauri::command]
async fn reload(app: tauri::AppHandle, label: String) -> Result<(), String> {
    held(&app, &label)?
        .reload()
        .map_err(|e| format!("cannot reload {label}: {e}"))
}

/// The address one window is showing, as the text it reports.
///
/// The front-end reads this rather than composing an origin of its own, because a custom-scheme
/// document is `<scheme>://localhost/<path>` on Linux and `http://<scheme>.localhost/<path>` on
/// Windows (`tauri-2.13.1/src/app.rs:2387-2394`), and a literal would be wrong on one of them.
#[tauri::command]
async fn get_url(app: tauri::AppHandle, label: String) -> Result<String, String> {
    held(&app, &label)?
        .url()
        .map(|url| url.to_string())
        .map_err(|e| format!("cannot read the address of {label}: {e}"))
}

/// The conductor one share key resolves to, under a digest the caller carries.
///
/// This is the one command that reads no window and holds no session state, so it takes no
/// `AppHandle` and no `tauri::State`: all three arguments arrive from the page, and the digest is
/// one the operator typed into the window rather than a figure recorded in this repository.
/// `docs/cod-integration-plan.md` section 3 records the ruling.
///
/// Two calls, in the order `shell/examples/cod_json.rs` runs them, so the string that example prints
/// is the string this command returns and not a similar one. The pin reaches
/// `browser_shell::resolve_conductor` and nothing else: `fetch_registry` accepts no pin of its own,
/// so a route that dropped it would compare a substituted row set against nothing. The read is
/// bounded by the five-second timeouts in `crates/cod-client/src/gateway.rs:17`, which is what makes
/// blocking inside an async command acceptable here.
#[tauri::command]
async fn resolve_conductor(url: String, pin: String, key: String) -> Result<String, String> {
    let outcome = browser_shell::resolve_conductor(&url, &pin, &key);
    Ok(browser_shell::cod_outcome(&outcome))
}

fn main() {
    tauri::Builder::default()
        // Chained before `.run`, which is what creates the first window, so a document the bundle
        // serves is reachable from the first navigation rather than only after one.
        .register_asynchronous_uri_scheme_protocol(browser_shell::SCHEME, document_protocol)
        .setup(|app| {
            use tauri::Manager;
            let dir = app
                .path()
                .app_data_dir()
                .map_err(|e| format!("no data directory: {e}"))?;
            std::fs::create_dir_all(&dir)
                .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
            let store = QuantumFS::new(&dir).map_err(|e| format!("cannot open the store: {e}"))?;
            let session = Session::new(NaraRuntime::new(Arc::new(RwLock::new(store))));
            app.manage(Shared::new(Shell { session, cursor: 0 }));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            run_acl,
            draw_payload,
            list_tabs,
            create_tab,
            close_tab,
            focus_tab,
            navigate,
            go_back,
            go_forward,
            reload,
            get_url,
            resolve_conductor
        ])
        .run(tauri::generate_context!())
        .expect("error while running the Lucia browser");
}
