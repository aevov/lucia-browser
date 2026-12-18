# Navigation increment plan: an address bar, a tab strip and a document surface

Written 2026-12-18T18:56:37Z for task #27. `docs/browser-shell-plan.md` section 7 records
navigation as outside that plan, and `docs/release-checklist.md` section 8 names it as one of
the two halves a `0.1.x` release does not claim. This document is the plan for that half:
what the tree has today, the API the increment is built against and the three decisions that
API forces, the address families and where each one goes, seven acceptance rows a8 to a14
each of which fails when the code it grades is broken, and what the increment does not do.

No implementation code is in this document. The rows in section 6 are the deliverable: each
one names the edit that makes it fail, and none of them is satisfied by a build that exits 0.

Status as of 2026-12-18T19:13:42Z, task #28: the shell half of section 5 has landed.
`shell/src/navigate.rs` carries `Family` and `dispatch`, exported at `shell/src/lib.rs:31` beside
the resolver, and no Tauri type reaches it, so row a5 still reads green. Row a8 is graded by seven
rows of `cargo test -p browser-shell --locked` — one per family, one per refusal, and one that
hands every refusal to `Proxy::fetch` and requires the two state names to agree — plus two mutants
in `tools/shell-mutants.sh`: `authority-only-dispatch`, which drops the scheme check and is the
edit a8 names, and `refusal-becomes-a-navigation`, which lets the webview family take `httq` and
`httqs`. Row a13 is graded in its shell half by the same suite through `Family::refusal()`.

Status as of 2026-12-18T19:41:23Z, task #29: the document surface's rule has landed in `shell/`.
`shell/src/surface.rs` carries `serve`, `Served` and the `CSP` constant, exported at
`shell/src/lib.rs:37`, and no Tauri type reaches it, so row a5 still reads green. Row a9 is graded
by a row that counts the connections a loopback forwarder accepted and requires one for a mesh
address and none for a refusal; row a10 by a row that reads the `content-security-policy` header
off each of the three responses the forwarder's accepted schemes produce. Both read the listener
`resolve.rs` used to carry privately, which now lives in `shell/src/testserver.rs` so that one
fixture answers both modules rather than two that can disagree.
`tools/check-bundle-config.mjs` gained `surface-csp-names-no-remote-origin`, reading that constant
against the same `CSP_SOURCES` set it applies to the config's policy.

Status as of 2026-12-18T19:55:58Z, task #30: the tab list's rule has landed in `shell/`.
`shell/src/tabs.rs` carries `Tab` and `tab_list`, exported at `shell/src/lib.rs:40`, and no Tauri
type reaches it, so row a5 still reads green. `list_tabs` in `src-tauri/src/main.rs` returns that
string over `Manager::webview_windows`, so a11's first half — the labels and titles the binary
holds — is in the tree, and its second half, a strip that prints them, is not: `src/` still holds no
tab strip and no address bar. Row a11 is graded by `tools/tab-list-local.sh`, which emits through
`shell/examples/tabs_json.rs` and grades `tools/tab-list-test.mjs` over an unedited copy and then
over three encoder breaks.

The bundle half is now partly in the tree: one command, no protocol handler, and no address bar in
`src/`. So `ARCHITECTURE.md:27-29` and `docs/release-checklist.md` section 8 remain true as written
and are corrected in the commit that lands the rest. Rows a12 and a14 are unchanged by this commit,
and a13's bundle half is unchanged.

Status as of 2026-12-18T20:12:39Z, task #31: the nine commands and the protocol handler have landed
in `src-tauri/src/main.rs`. Row a13's bundle half is in the tree — `navigate` returns the outcome
string `outcome` builds, so a refusal arrives as the state the dispatch named rather than as a
success that loaded nothing — and the address bar that keeps what was typed is still not there, so
the second half of that row is unlanded. Row a12 still reads 0 for `initialization_script` in
`src-tauri/src`, and the three reads of a14 still read green: 0 matching lines for the card payload's
field names in that directory, no offender against the config's source set, and no `wry` in
`src-tauri/Cargo.toml`.

`ARCHITECTURE.md` is corrected in this commit for the one clause that became false: there is now a
document surface, and the resolved bytes of a registry name reach a webview on Lucia's own scheme.
The tab strip and the address bar are still absent, and `docs/release-checklist.md` section 8 still
names navigation as one of the two halves a `0.1.x` release does not claim, which stays true until
`src/` lands.

The compile read that ships belongs to the `bundle` job of `.github/workflows/ci.yml`. It was also
the only read on this file until task #31, and the first run over the tab-list commit failed on it
with `no method named 'window' found for struct 'tauri::WebviewWindow<R>'`; the correction was
`WebviewWindow::title` at `tauri-2.13.1/src/webview/webview_window.rs:1979`, which delegates to the
window it holds. A `window()` accessor exists at `tauri-2.13.1/src/webview/mod.rs:1933`, but on
`Webview<R>` rather than on `WebviewWindow<R>`, and reading the two as one is what the failed run
measured.

Because that run had failed and the nine commands had no read of any kind, a local
`cargo check --manifest-path src-tauri/Cargo.toml --locked --all-targets` was run for task #31:
exit 0 over 0 lines matching `^warning` or `^error`, in 1m 10s. This is a compile read and not a
bundle build, so the owner's instruction against local builds is not what it spends; the external
drive read 244,297,728 B available and the root partition 211,762,561,024 B at 2026-12-18T20:18:13Z,
so `CARGO_TARGET_DIR` was set to a directory on the root partition and nothing under
`/mnt/cr8os-data` was written. The bundle job remains the read on the packed artifact.

Status as of 2026-12-18T20:44:37Z, task #32: the front-end half has landed in `src/`, so a11's
second half and a13's second claim are both in the tree. `src/render/nav.js` is the navigation
renderer and exports five functions, four of which are pure: `readOutcome`, `strip`, `barValue`,
`statusText` and the one that touches a document, `paintStrip`. `src/main.js` binds them to
`#tabs`, `#address`, `#typed` and `#nav-status` and holds one piece of state, `selected`, which is
null before a window is opened and stays null across a refusal. `src/index.html` gained the
`nav.browser` element above the existing header, and `src/styles.css` gained the rules for it using
the page's existing five hues. The outcome string is built by `browser_shell::outcome` and the
family name by `Family::name`, both in `shell/src/navigate.rs`, so the vocabulary the front-end
reads is decided in the crate rather than in `src/`; `src-tauri/src/main.rs` calls both and names no
field of its own, which is what row a14's first read counts.

The instrument is `tools/nav-front-local.sh`. It emits through `shell/examples/outcome_json.rs`
and `shell/examples/tabs_json.rs` — the same two calls `create_tab`, `navigate` and `list_tabs`
run — and grades `tools/nav-front-test.mjs` over an unedited copy and then over six breaks. The
page was also loaded in a browser with the two emits fetched over HTTP, which is the read on
`paintStrip` and on the three handlers' no-binary paths; `tools/nav-front-test.mjs` calls only the
pure functions and says so in its own header. Row a12 still reads 0 for `initialization_script` in
`src-tauri/src`, and a14's three reads are unchanged.

Two documents were corrected in this commit for claims this one falsified. `ARCHITECTURE.md` read
that a tab strip and an address bar are not in this repository, `README.md` read that the binary is
one window with two commands, `SECURITY.md` read that the bundle has no address bar, and
`docs/release-checklist.md` section 8 named navigation as an absent half; all four now state the
tree as it is. `docs/browser-shell-plan.md` section 7 likewise. What no commit here changes is that
the bundle has not been built or run on this machine: the compile read is still the `bundle` job,
and the owner's report that opening Lucia showed an ACL entry and nothing else is answered by the
page this commit lands, not by a run of the packed deb.

## 1. What the tree has today

The bundle was one window, one page and two commands when this plan was written; it stood at eleven
commands and one protocol handler as of the status paragraph below. What follows describes the
state the plan was written against, and each command's contract is in section 5.

- `src/index.html` (48 lines) is a header holding an ACL program form, a main section holding
  `#canvas` and `#count`, and a footer naming `browser_shell::payload`. There is no element
  that can hold a document, no field for an address and no list of tabs.
- `src/main.js` (52 lines) makes two calls, `draw_payload` and `run_acl`, and reads
  `window.__TAURI__.core.invoke` at `src/main.js:16`, refusing with "This page is the shell's
  front-end: open it inside the Lucia bundle" when it is absent.
- `src-tauri/src/main.rs` (59 lines) holds `struct Shell { session, cursor }`,
  `type Shared = tokio::sync::Mutex<Shell>`, and `run_acl` / `draw_payload` registered at
  `:56`. Nothing in that directory imports `browser_shell::Resolver`.
- `src-tauri/tauri.conf.json:10-18` declares one window with no label, so the schema default
  `main` applies; `:9` sets `withGlobalTauri`; `:20` is the policy `default-src 'self';
  script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self' ipc:
  http://ipc.localhost`; `:25` names `["deb"]` as the only target.
- `src-tauri/capabilities/default.json:4-5` grants `core:default` to window `main`.
- `shell/src/resolve.rs` (347 lines, 5 test rows) is the resolver, exported at
  `shell/src/lib.rs:27-31` as `Outcome` and `Resolver`. `Outcome::Answered` carries `status`,
  `proxy_action`, `body` and `verdict`; `Outcome::Transport` carries the finding, and
  `resolve.rs:42-59` makes the two mutually exclusive so a caller cannot print a trust state
  for a request that reached no forwarder. `Resolver::owns` (`:92`) and `Resolver::fetch`
  (`:99`) exist and have no caller outside the crate's own tests.

The two documents that describe this state agree with the code: `ARCHITECTURE.md:27-29` reads
"Nothing in this repository implements it. There is no tab strip, no address bar and no
document surface", and `docs/release-checklist.md` section 8 names navigation as absent. Both
sentences become false when this increment lands, and both are corrected in the same commit
that lands it.

## 2. The API this increment is built against

Every read below is of the versions `src-tauri/Cargo.lock` pins: tauri 2.13.1 (`:2958-2959`),
tauri-runtime-wry 2.14.0 (`:3092-3093`), tauri-utils 2.11.1 (`:3116-3117`), wry 0.58.2
(`:4041-4042`). Sources are read from the local cargo registry, not from a build.

| Read | Value | Where |
| --- | --- | --- |
| create another window | `WebviewWindowBuilder::new(manager, label, WebviewUrl)`, then `.build()` | tauri-2.13.1/src/webview/webview_window.rs:101 and :489 |
| the three URL forms a window can be given | `WebviewUrl::External(Url)` (http or https only), `App(PathBuf)`, `CustomProtocol(Url)` | tauri-utils-2.11.1/src/config.rs:79-88 |
| move a window, reload it, read its address, run script in it | `navigate(Url)` :2566, `reload()` :2571, `url()` :2561, `eval(js)` :2631 | tauri-2.13.1/src/webview/webview_window.rs |
| read a window's title | `title()` | tauri-2.13.1/src/webview/webview_window.rs:1979 |
| back and forward | no history method on tauri's public surface; wry has `go_back` and `go_forward` | a grep for `fn go_back` over tauri-2.13.1 returns nothing; wry-0.58.2/src/lib.rs:2262 and :2267 |
| serve bytes Lucia produced | `Builder::register_uri_scheme_protocol` (synchronous, returns `http::Response`) and `register_asynchronous_uri_scheme_protocol` (responder) | tauri-2.13.1/src/app.rs:2396 and :2464 |
| the Origin of a custom-scheme page | macOS, iOS and Linux `<scheme>://localhost/<path>`; Windows and Android `http://<scheme>.localhost/<path>` | tauri-2.13.1/src/app.rs:2387-2394 |
| the switch for that difference | `WebviewBuilder::use_https_scheme(enabled)` | tauri-2.13.1/src/webview/mod.rs:1326 |
| refuse a navigation before the document loads | `WebviewBuilder::on_navigation(Fn(&Url) -> bool)` | tauri-2.13.1/src/webview/mod.rs:630 |
| where the config policy is applied | only to asset-protocol HTML responses, and to the isolation pattern | tauri-2.13.1/src/manager/mod.rs:456 and src/protocol/isolation.rs:43; the doc comment at :52 says it sets the CSP on the asset HTML |
| a handler's response is sent as built | the registered scheme is dispatched straight to the handler | tauri-2.13.1/src/manager/webview.rs:236-248 |
| the app's own schemes are not displaced | `tauri` and `ipc` are registered unless a handler already took that name | tauri-2.13.1/src/manager/webview.rs:274-295 |
| the JS-side webview permissions | `core:webview:allow-create-webview-window`, `allow-get-all-webviews`, `allow-webview-close`, `allow-set-webview-focus` and others | tauri-2.13.1/permissions/webview/autogenerated/reference.md |
| enumerate the windows the binary holds | `Manager::webview_windows` returns `HashMap<String, WebviewWindow<R>>`, ungated | tauri-2.13.1/src/lib.rs:617 and :605 for one label |
| put a second webview inside one window | `Window::add_child`, gated `#[cfg(any(test, all(desktop, feature = "unstable")))]`, so a stable build cannot reach it | tauri-2.13.1/src/window/mod.rs:1237 |
| read a window's title and address | `title()` and `url()` | tauri-2.13.1/src/window/mod.rs:1696 and src/webview/mod.rs:2014 |

The forwarder side is already in the tree and is not restated here: `Proxy::owns`
(`crates/qns-client/src/proxy.rs:175`) parses the target and applies `canonical_host`
(`:185-206`), which requires one label, a TLD in `DEFAULT_TLDS = ["q", "quantum"]` (`:32`) and
either no port or port 80. `Proxy::fetch` (`:223`) refuses any typed scheme other than
`http`, `httq` or `httqs` with `proxy_scheme_unsupported` (`:230-235`, named at `:76`), and
sends the request line as `http` whatever was typed (`:131-137`).

## 3. The three decisions the API forces

Back and forward. Tauri 2.13.1 exposes `navigate`, `reload`, `url` and `eval` on a
`WebviewWindow` and no history method. The alternative is to depend on wry directly in
`src-tauri/`, which acceptance row a5 permits because a5 grades `browser-shell` and not the
bundle, but which adds a second path to the same webview and a version to keep in step with
the wry that tauri-runtime-wry 2.14.0 already selects. The increment issues `history.back()`
and `history.forward()` through `eval` on the document's own window. That is wry's bridge, not
the page's `script-src`, and row a14 is what keeps the manifest from gaining a `wry` dependency
to do the same thing directly.

The document surface carries its own policy or carries none. `set_csp` is called only on the
asset path and on the isolation pattern, so a response returned from a handler Lucia registers
is sent with whatever headers the handler built. That is a decision the increment has to make
deliberately rather than inherit: bytes served on Lucia's own scheme would otherwise run with
no policy at all, which is weaker than the position the app page is in today under
`tauri.conf.json:20`. Every response the surface returns therefore carries a
`content-security-policy` header the increment writes, and row a10 grades its presence. The
app's config policy is not relaxed to cover documents, and `tools/check-bundle-config.mjs:66`
keeps its source set at the five tokens it holds today.

The Origin differs by platform, so no origin string is typed twice. A custom-scheme document
is `lucia://localhost/...` on Linux and `http://lucia.localhost/...` on Windows unless
`use_https_scheme` is set, the scheme being `browser_shell::SCHEME`. The front-end displays the
address the binary reports through
`url()`, and neither the address bar nor the status row reads a literal origin.
`use_https_scheme` is not set in this increment, because changing it between
releases moves the IndexedDB, cookie and localstorage location, which the doc comment at
`tauri-2.13.1/src/webview/mod.rs:1311-1319` records.

One claim this paragraph cannot make: the status row does not report a trust state for a served
document, because no code path gives the app page one. A tab is its own `WebviewWindow`, the bytes
`serve` read go to that window's document and not to the page holding the strip, and the one way to
carry a grade back would be an initialization script in a document webview, which acceptance row a12
refuses. The status row therefore reports the family the dispatch named and the state a refusal
carried, and section 7 records the absence rather than leaving the sentence above to imply a grade
the tree cannot produce.

## 4. The address families, and where each one goes

`Resolver::owns` reads the authority only. It returns true for `https://name.q/` because
`canonical_host` never looks at the scheme, while `Proxy::fetch` refuses that address with
`proxy_scheme_unsupported`. The dispatch in this increment therefore reads both, and the three
outcomes are exclusive:

| Typed address | Dispatch | What the webview loads |
| --- | --- | --- |
| `httq://name.q/path`, `httqs://name.q/path`, or `http://name.q/path` where `name.q` is a registry name | mesh: `owns` true and the scheme in `http`, `httq`, `httqs` | `WebviewUrl::CustomProtocol` on Lucia's own scheme, the body `Resolver::fetch` returned |
| `http://host/path`, `https://host/path` where the authority is not a registry name | external | `WebviewUrl::External(Url)` in a new `WebviewWindow` |
| anything else, including `https://name.q/` and a bare word | refusal | nothing loaded; the state string is returned |

A mesh name typed with `https` is refused rather than rewritten. The crate's scheme rule is the
forwarder's rule, and a rewrite in the browser would be a second opinion about it, which is the
argument `crates/qns-client/src/proxy.rs:17-19` already makes about the PAC file. The refusal
names `proxy_scheme_unsupported` and the follow-up is recorded in section 7.

The mesh and external families do not overlap for an ordinary web address: `canonical_host`
requires a TLD in `DEFAULT_TLDS`, so `https://example.com` is not owned and goes to the external
family. The one address that reads as both is a registry name typed with `https`, which is why the
dispatch reads the scheme and why this table refuses it.

## 5. What changes in each directory

`shell/` gains pure code and no Tauri type. The dispatch of section 4 is a rule about a typed
string, so it belongs with the resolver rather than in the bundle: it takes a string and returns
which family the address belongs to and, for the mesh family, the address to hand
`Resolver::fetch`. The document surface is the same argument one step later. Which bytes a served
document carries and which policy it runs under is a rule about an address rather than about a
window, so `serve` lives here and the handler in `src-tauri/` is an adapter over it. The tab list
is the same argument a third time: which names one window travels under, and in what order the list
prints them, is a rule about a value the front-end reads rather than about a window, so `tab_list`
lives here and the command in `src-tauri/` supplies the windows. All three landed in
`shell/src/navigate.rs`, `shell/src/surface.rs` and `shell/src/tabs.rs`, and the loopback forwarder
their rows read against is `shell/src/testserver.rs`, so one fixture answers both modules. No Tauri
type reaches this crate, which is what row a5 grades and what keeps `cargo test -p browser-shell`
runnable on this machine without webkit headers.

`src-tauri/` gains the commands and the protocol handler. The commands are `create_tab`,
`close_tab`, `focus_tab`, `navigate`, `go_back`, `go_forward`, `reload`, `get_url` and
`list_tabs`, registered beside `run_acl` and `draw_payload`, the two that exist already. The document
surface is one `register_asynchronous_uri_scheme_protocol` handler, chained on the `Builder` before
`.run`, which is what creates the first window: it is a `Builder` method and not something a
`setup` closure can call, and chaining it there is what makes a served document reachable from the
first navigation rather than only after one. It is the asynchronous form because `Resolver::fetch`
is blocking `std::net` I/O, which `shell/src/resolve.rs:14-15` records and which is the reason the
resolver is not a `Session` method; a synchronous handler would block the webview's resource thread
for up to `CONNECT_TIMEOUT` plus `READ_TIMEOUT`, 25 seconds, per request.

Two rules the handler needs are in `shell/src/navigate.rs` beside the dispatch, because they are
rules about an address and not about a window. `SCHEME` is the one name for the scheme Lucia serves
documents on, and the binary registers its handler under it, so the two cannot drift.
`document_url` builds `lucia://localhost/<typed address>` and `address_of` reads the typed address
back out of the request's path and query. The address is not encoded: a URL path admits `:` and
`//` as literal characters, so `httqs://station.q/index` survives a parse as the path
`/httqs://station.q/index` and reads back unchanged, and a query survives beside it. Two bounds
were measured with the pinned `url` 2.5.9 rather than assumed, and both are recorded here because
neither is visible in the code: a fragment is not part of a request's path, so a `#frag` in a typed
address is dropped, and a space is percent-encoded to `%20`, which is what a request line should
carry anyway. Two rows of the shell suite grade the pair: the address read back is the one that was
typed and dispatches in the same family, and a document URL handed to the dispatch is a refusal
rather than a mesh fetch, which is why the handler rebuilds the address instead of passing the
request URI to `serve`.

`close_tab` refuses the last window with `last-window`, the one state in the binary no crate named.
Every forwarder refusal carries a state `qns_client` chose; closing the last window would leave a
running process with no window and no way to open one from the interface, so the command refuses and
says why rather than ending the session.

`src-tauri/src/main.rs` keeps naming no card field. `tools/shell-render-local.sh:151` counts
`color|resonance|placement|extent|cards` in `src-tauri/src/*.rs` and requires zero, so the tab
list and the status row are serialised under names outside that set.

`src/` gains an address bar, a tab strip and a status row beside the canvas, and no second
renderer. `src/render/cards.js` stays the only reader of the draw payload; the tab strip reads
the JSON `list_tabs` returns, which is a different value with different names, and
`tools/shell-render-test.mjs` continues to grade the card half alone.

`src-tauri/capabilities/default.json` gains nothing. The commands above are Rust-side
`#[tauri::command]` functions, and the permission ids in section 2 govern the JS-side API. An
entry is added only if the front-end calls one of those JS APIs directly, and
`tools/check-bundle-config.mjs:345-370` grades that whatever is added resolves against the
window labels `app.windows` declares.

The premium tree's tab code is not copied. `Luci/src-tauri/Cargo.toml` declares no license and
`Luci/` carries no LICENSE file, so its tab and webview modules cannot enter this MIT
repository; `tools/check-licensing.sh` grades the split that `docs/browser-shell-plan.md`
section 3 describes. The commands are written here against the API in section 2.

## 6. Acceptance rows

Each row names the edit that makes it fail. None is satisfied by a build that exits 0.

- a8 — the address dispatch is total and exclusive: every string in the table of section 4 maps
  to exactly one family, and a string that maps to none is a refusal naming a state rather than
  a mesh fetch. Graded as a table over `shell/`, headless, with one row per family and one row
  per refusal. Fails when the dispatch tests only the authority, because `Resolver::owns` reads
  `Target`'s authority and never the scheme (`crates/qns-client/src/proxy.rs:175-179`), so
  `https://name.q/` would be dispatched as a mesh fetch and then refused inside `fetch`. Landed as
  `shell/src/navigate.rs`: seven rows of the shell suite read the section 4 table, and the mutant
  `authority-only-dispatch` in `tools/shell-mutants.sh` is that edit.
- a9 — the document surface serves the bytes `Resolver::fetch` returned, and one address costs
  one forwarder connection. Graded against the test server a3 uses, counting accepted
  connections. Fails when the handler dials a second time, because the bytes displayed would
  then be a different read from the bytes `classify` graded. Landed as `shell/src/surface.rs`:
  `serve` fetches once and builds the response from that one outcome, and
  `one_mesh_address_costs_one_connection_and_serves_the_bytes_the_forwarder_read` reads the
  connection count and the request line off the same fixture row a3 uses, now in
  `shell/src/testserver.rs`. The protocol handler that calls `serve` landed with task #31; the rows
  above grade `serve` itself, and the handler's own read is the compile half of section 8.
- a10 — every response the surface returns carries a `content-security-policy` header. Graded
  by reading the header off the response the handler builds. Fails when the header is dropped,
  because `set_csp` reaches only asset-protocol responses (`tauri-2.13.1/src/manager/mod.rs:456`)
  and a document on Lucia's own scheme would then run with no policy. Landed as
  `shell/src/surface.rs`: `every_response_the_surface_returns_carries_a_policy` reads the header
  off each of the three responses the accepted schemes produce and requires the value to be the
  constant rather than an empty string, and the mutant `document-surface-serves-an-empty-policy`
  in `tools/shell-mutants.sh` is that edit. The sources the constant names are read against the
  config's own set by `surface-csp-names-no-remote-origin` in `tools/check-bundle-config.mjs`.
- a11 — the tab list is one value and the front-end reads it: `list_tabs` returns the labels and
  titles the binary holds, and every window the binary creates is in that list. Graded by a Node
  test over the emitted JSON, in the shape `tools/shell-render-test.mjs` grades the card
  payload. Fails when a window is created and not recorded, because the strip then shows fewer
  tabs than the binary holds and a close command targets a label the strip never printed. Landed
  as `shell/src/tabs.rs`: `tab_list` emits one key holding one array of `{label, title}` in
  ascending label order, because `Manager::webview_windows` returns a `HashMap` and the order it
  yields is not a rule anything states. `list_tabs` in `src-tauri/src/main.rs` returns that string
  over the windows the binary holds, and a title that cannot be read is reported as the label
  rather than dropping the entry. `tools/tab-list-local.sh` emits through
  `shell/examples/tabs_json.rs` and grades `tools/tab-list-test.mjs`, whose expected labels and
  titles come from its own command line rather than from the encoder's output. The front-end half
  landed with task #32: `strip` in `src/render/nav.js` reads the two names and sorts nothing, and
  `src/main.js` paints it onto `#tabs` after every command that changes the window list.
  `tools/nav-front-local.sh` emits through the same example and grades `tools/nav-front-test.mjs`,
  whose expected labels likewise come from its own command line. One cell of that gate reverses the
  strip and requires `the_strip_prints_the_entries_in_the_order_the_list_gave` to report it, because
  the membership row sorts both sides and a strip that reordered would agree with it. Both halves
  run locally: `npm run test:tabs` runs `tools/tab-list-local.sh` and `npm run test:nav` runs
  `tools/nav-front-local.sh`, and `npm run check` carries both. Before task #34 no script and no CI
  job ran the first of them, so the row's first instrument was written and unrun.
- a12 — the increment adds no initialization script to a document webview. Graded by a grep over
  `src-tauri/src` for `initialization_script` (`tauri-2.13.1/src/webview/mod.rs:1043`) requiring
  zero, carrying the app page's own count as the case where a match is expected. Fails when a
  bridge is injected into a document the mesh served, which would give mesh-served script the
  same reach the app page has. Landed as `tools/document-webview-local.sh`, run by
  `npm run test:webview`. The read counts `initialization_script` over `src-tauri/src` and requires
  zero. The control this row first described — the app page's own count — is not what landed, and
  the reason is recorded here rather than left as an intention: a count taken in a place this tree
  expects to match still leaves the pattern free to be mistyped, because the injected copy carries
  whatever string the script writes. What landed instead is
  `the-pattern-matches-the-identifier-tauri-names`, which reads the tauri version
  `src-tauri/Cargo.lock` pins, finds that crate's source under CARGO_HOME and requires
  `pub fn initialization_script(` to be declared in its `src/webview/mod.rs`. On this host that read
  names `src/webview/mod.rs:1043`, the line above. `the-grep-fires-on-the-injected-script` is the
  other control: it copies `src-tauri/src` under TMPDIR, appends the call to the one builder chain
  the tree holds — `create_tab`, which opens a typed address in a window the binary does not hold
  yet — and requires the count to rise from 0 to 1. The copy is not compiled; the read is that the
  grep fires on the edit this row refuses. Both controls were read against an edited copy of the
  tree: the injected call turns the first row red at its own line, and a pattern spelled
  `initialisation_script` leaves the first two rows green and turns the third red, which is the case
  the third exists for.
- a13 — a refusal reaches the front-end as a named state and never as an empty document:
  `navigate` on a refused address returns the state string from the dispatch table or from
  `Outcome::transport()`, and the address bar keeps what was typed. Graded over each refusal in
  the section 4 table. Fails when a refusal is returned as `Ok(())`, because the tab then shows
  a blank page and no finding. The shell half landed with a8: `Family::refusal()` returns the
  state for a refusal and `None` for the two families that load something, and
  `every_refusal_names_the_state_the_forwarder_would_have_returned` hands each refusal to
  `Proxy::fetch` and requires the crate's own state name to equal the one the dispatch returned.
  The mutant `refusal-becomes-a-navigation` in `tools/shell-mutants.sh` is the edit that routes a
  refusal into a family instead. The command half landed with task #31: `navigate` and `create_tab`
  return the string `outcome` builds, whose `state` field carries the dispatch's state and whose
  `label` field is empty, so a refusal is a value the front-end prints rather than a success that
  loaded nothing. The address bar that keeps what was typed landed with task #32: `barValue` in
  `src/render/nav.js` returns the typed address for a refusal and `null` for the two families that
  load something, and `src/main.js` writes that value into `#typed`, reading the window's own
  address through `get_url` when it is `null` rather than composing an origin, because a
  custom-scheme document is `lucia://localhost/…` on one platform and `http://lucia.localhost/…` on
  another. `tools/nav-front-test.mjs` grades it over the strings `shell/examples/outcome_json.rs`
  emitted, and `tools/nav-front-local.sh` breaks `barValue` in the cell
  `the-address-field-loses-what-was-typed`, requiring
  `a_refusal_keeps_the_typed_address_and_a_load_does_not` to report it.
- a14 — the three boundary reads that cover the new code still read green:
  `the-binary-names-no-card-field` in `tools/shell-render-local.sh:151` reads 0 matching lines in
  `src-tauri/src`; `csp-names-no-remote-origin` in `tools/check-bundle-config.mjs:230` reads no
  offender against the source set at `:66`; and `src-tauri/Cargo.toml` names no `wry` dependency.
  Fails when a command returns a struct whose serialised field is one of the five names, when the
  config names an origin that set does not carry, or when the manifest takes wry directly. Landed as
  three reads: the first two already ran, under `npm run test:render` and `npm run test:bundle`;
  the third is `manifest-names-no-wry-dependency` in `tools/check-bundle-config.mjs`, which reads
  `[dependencies]` of `src-tauri/Cargo.toml` with the line reader the `[profile.release]` row uses
  and is broken by the self-test case `manifest-takes-wry-directly`. It ran nowhere before task
  #34, and `npm run test:bundle` now carries it beside the other two, with the self-test reading
  fifteen breaks.

## 7. What this increment does not do

Persistence of any kind. A tab list, a history and a session restore are account data, which
`docs/browser-shell-plan.md` section 6 records as task #15 and as waiting on the storage tier
read there. Tabs live for the lifetime of the process.

A signing key, and any claim above `digest`. The ruling in `PROTOCOLS.md` section 6.1 leaves
identity with the operator's node, so the best grade the tree can produce is `digest` and a tab
that printed `verified` would be a claim this tree cannot make.

A trust state on the status row for a served document. `serve` grades the bytes it returns and
writes the grade into the response, but that response goes to the tab's own document and not to the
page holding the strip, and the one way to carry a grade back would be an initialization script in a
document webview, which row a12 refuses. Section 3 records this. The status row reports the family
the dispatch named and the state a refusal carried; a grade for bytes the app page never read is not
something it can print, and printing one anyway would be a claim about a document nobody showed the
operator.

Remote content on the mesh path beyond what the forwarder already serves. `Proxy::fetch` sends
one absolute-form request and reads one response (`crates/qns-client/src/proxy.rs:223-260`),
and a document that pulls subresources needs either a rewrite of those URLs into Lucia's own
scheme or a second family. Neither is in this increment, and the CSP header of a10 is what makes
the absence visible rather than silent.

Rewriting `https://name.q/` into a form the forwarder accepts. Section 4 refuses it and names
the state. The follow-up is a decision about whether the browser or the forwarder owns the
scheme rule, and it is not this increment's to make.

A bundle build on this machine. The compile read for every row above belongs to the `bundle` job
of `.github/workflows/ci.yml`, by the owner's standing instruction. Rows a8 to a13 are graded by
instruments that need no webkit headers: a8 and a9 by `cargo test -p browser-shell --locked`
with mutants in `tools/shell-mutants.sh`, a10 and a13 by rows of the same suite, a11 and a12 by
a Node test and a grep, and a14 by the three reads section 6 names. a11's second half and a13's
second claim are graded by `tools/nav-front-local.sh`, which compiles `browser-shell` and its two
examples and needs no webkit headers either.

## 8. The instruments, and which run them

| Row | Instrument | Runs where |
| --- | --- | --- |
| a8 | `cargo test -p browser-shell --locked`, mutants in `tools/shell-mutants.sh` | this machine |
| a9 | `cargo test -p browser-shell --locked`, over the fixture in `shell/src/testserver.rs` | this machine |
| a10 | the same suite, and `document-surface-serves-an-empty-policy` in `tools/shell-mutants.sh` | this machine |
| a11 | `tools/tab-list-local.sh` over `shell/examples/tabs_json.rs`, grading `tools/tab-list-test.mjs`, run by `npm run test:tabs`; the front-end half by `tools/nav-front-local.sh` over the same example, grading `tools/nav-front-test.mjs`, run by `npm run test:nav` | this machine |
| a12 | `tools/document-webview-local.sh`, run by `npm run test:webview` | this machine |
| a13 | the same suite as a8, and `tools/nav-front-local.sh` over `shell/examples/outcome_json.rs` | this machine |
| a14 | `tools/shell-render-local.sh`, and `node tools/check-bundle-config.mjs`, which carries the card-payload read's neighbour, the policy read and the manifest read | this machine |
| the compile half | the `bundle` job of `.github/workflows/ci.yml` | the runner |

The instrument mapping at the end of `docs/browser-shell-plan.md` section 5 is the pattern this
table follows: each row is read by a named instrument, and the one read that cannot run here says
so and names where it runs instead.