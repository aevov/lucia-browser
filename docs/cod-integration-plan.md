# COD integration plan: the conductor path the browser cannot reach

Written 2026-12-18T21:32:06Z for task #35, and amended twice the same evening: once to record the
owner's ruling on the digest, and once to record what landing the command found in the code it reads.
`shell/src/cod.rs` resolves a share key to the conductor the coordinate names for it, and at `da9fc9f`
no window in the running browser could call it. This plan closes that gap: one command in the bundle,
three input fields and one output row in the front-end, and five acceptance rows, a15 to a19. The one
decision this plan left to the owner is made: the registry digest is typed into the window by the
operator, and section 3 records the ruling with the two options it passed over. The second amendment
is in sections 1, 2, 4, 5, 6 and 8. Reading
`cod_client::Error`'s `Display` impl at `crates/cod-client/src/lib.rs:73-112` settled how the reply is
built: of its nineteen branches, ten render text carrying a literal quote character, so the reply is
serialised and not spliced with `format!`, which would end the `state` field early and hand the page a
string its `JSON.parse` rejects. And `shell/src/` gains one function rather than changing nothing,
because a serialiser the bundle command held alone would let the example grade a string the command
does not return. A third amendment followed task #38 landing the front-end half: section 1 records the
two front-end reads as they stand now, section 5 names the instrument the four row gates landed as, and
section 9 records what was read after the landing.

## 1. What the tree has today

The conductor path is complete, exported and graded. `shell/src/cod.rs` is 603 lines and exports two
functions through `shell/src/lib.rs:34`:

```rust
pub fn resolve_conductor(url: &str, pin: &str, key: &str) -> CodOutcome
pub fn cod_outcome(outcome: &CodOutcome) -> String
```

`CodOutcome` at `shell/src/cod.rs:27` has three variants. `Resolved` carries a `cip` and an optional
`cod_url`; `Unhomed` says every row the coordinate could use is degraded, and is its own variant
rather than an empty `Resolved` so a caller cannot read it as a conductor; `Refused` carries the
`cod_client::Error` that says why the read did not happen. Seven rows of the shell suite grade these,
six of them reading their inputs from `crates/cod-client/testdata/coordinate-vectors.json` at test time
rather than copying them in; the seventh builds its outcomes and its errors by hand, because a
serialiser has no document to read. And `tools/shell-mutants.sh` breaks each of the four rules this
module adds once: answering with the first row of the document, reading the registry with the pin
dropped, and — the two the second amendment adds with the two functions above — naming the resolved
family something other than `resolved`, and building the returned string with `format!` where
`serde_json` is what escapes the quote characters.

The reader is `crates/cod-client/src/gateway.rs:26`, `fetch_registry(url, expected_digest_hex)`. It
refuses a scheme that is not `http` at `:65`, a host that is not loopback at `:86-87` with
`Error::NotLoopback`, and a resolved address that is not loopback at `:109-110`. The second check is
over the address a DNS name resolved to, so a name that points off the machine is refused after the
lookup and before the request. Nothing in this path dials a host that is not this one.

The bundle reached none of it before this increment. At `da9fc9f`, the commit that carried this plan,
`src-tauri/src/main.rs` exposed eleven commands — `run_acl` at `:202`, `draw_payload` at `:209`,
`list_tabs` at `:222`, `create_tab` at `:240`, `navigate` at `:259`, `close_tab` at `:274`,
`focus_tab` at `:286`, `go_back` at `:299`, `go_forward` at `:307`, `reload` at `:315` and `get_url`
at `:327` — and `grep -rnw cod src-tauri/src/` returned 0 lines.

Landing the twelfth moved both reads, so both are recorded as they stand now. The file exposes twelve
commands, and the eleven line numbers above are unchanged because `resolve_conductor` was appended
after `get_url` at `:348` rather than inserted among them. `grep -rnw cod src-tauri/src/` returns 2
lines, `:339` and `:345`, and neither is a call: both are path references inside the new command's doc
comment, to this plan and to `crates/cod-client/src/gateway.rs:17`, and `cod_outcome` and
`resolve_conductor` carry `cod` only inside a longer word. `grep -rn cod src-tauri/src/main.rs`
returns 5 lines — `:150`, the word "accepted" inside an `expect`, then `:339`, `:341`, `:345` and
`:350`, the last of them `Ok(browser_shell::cod_outcome(&outcome))`. On the front-end side nothing
moved when that command landed: `grep -rnw cod src/` returned 0 lines and `grep -rn cod src/` returned
six, every one inside a longer word — "code" and "encoder" across `src/index.html`, `src/render/nav.js`
and `src/styles.css`. The bundle half was then reachable from a window an operator can open and the
front-end half was not, which was task #38. That is the gap this increment closes, and it is the
integration the owner described as already in place.

Task #38 landed the front-end half, and both front-end reads moved with it: `grep -rnw cod src/` now
returns 10 lines and `grep -rn cod src/` returns 29. All ten name a path or an identifier — the import
at `src/main.js:16`, the `codStatus` element at `:36`, the output row at `src/index.html:83`, and the
references to this plan inside `src/render/cod.js`'s header comment — and none carries a gateway
address or a digest, which is row a18's read over the same directory. The bundle-side reads did not
move: `grep -rnw cod src-tauri/src/` still returns 2 lines and `grep -rn cod src-tauri/src/` still
returns 5, because the front-end added no file there.

On this host the registry exists. The operator's checkout carries a canonical registry and a sync
tool that derives one registry per consumer from it and writes the derived files under a sites root
the tool names by environment variable. The survey read both files: the derived one is 6,285 bytes
and the canonical one 7,494 bytes, so the served file is derived rather than copied, which is what
the tool's own header says it does. Neither path nor either digest is recorded in this plan. The
repository carries neither, a digest written here would be a pin to bytes the next re-derivation does
not match, and the path names a directory outside this repository.

Nothing serves that route over HTTP at the moment of writing. A probe of the loopback ports this
host listens on read 404 at three of them, 401 at a fourth and a refused connection at a fifth, so a
live conductor read today would fail at the connection and not at verification. This plan does not
assume a gateway and does not start one; section 7 records what a live read needs.

The fixture the shell suite reads carries no production conductor identity. Its own header says the
qpids, cips and keys are made up to exercise weight slots, multibyte UTF-8, embedded NUL framing and
the degraded-set keying, and `shell/src/cod.rs:98-102` repeats that the file states it. The example
section 5 names therefore builds its registry from that file and needs no operator data.

## 2. The API this increment is built against

Three arguments, and the shape of each is forced by the code above rather than chosen here.

`url` is the gateway's address. It must be `http://` on a loopback host (`gateway.rs:65`, `:86-87`),
so it is a local address and it is not stable across a restart: an ephemeral port is what the shell
suite's own listener binds (`shell/src/cod.rs:308`) and nothing guarantees a served registry keeps
one. The command takes it as an argument for the same reason `create_tab` takes an address: the tree
does not invent it.

`pin` is the sha256 of the registry bytes. `resolve_conductor` passes it to `fetch_registry` as
`Some(pin)` (`shell/src/cod.rs:50`), and the function's signature has no argument that omits it.
PROTOCOLS.md section 5.4 states why: "the community build ships no registry: the row set comes from
the operator, or from a release that recorded a digest", and section 5.6 rule 1 draws the
consequence — a build that ships no registry has no other evidence that the bytes a gateway served
are the bytes verified. So the pin is not a value this repository can hold, and section 3's first
decision is about who holds it.

`key` is the share key the coordinate homes. It is the operator's input, the same shape as the
address the navigation increment's address bar takes.

The outcome is a three-variant enum, and the front-end needs a string rather than an enum. The
navigation increment solved the same problem once: `create_tab` and `navigate` return the string
`browser_shell::outcome` produced, and `src/render/nav.js`'s `barValue` reads it. The command this
plan adds returns a JSON string in the same `family` shape, so the page parses named fields rather
than a Rust `Debug` rendering that would change if the enum were reordered. It does not parse it with
`readOutcome`, which section 4 shows refuses this reply's key set and family list.

## 3. The three decisions the API forces

The first is the owner's. The other two the API settles.

The pin comes from a source outside this repository, and three were available. The owner ruled on
2026-12-18 that the operator types it into the window, which is (a).

(a) The operator types the digest into the window each session. This needs no new process and cannot
fail in the direction that matters: a wrong digest is refused by `fetch_registry` and reported as
`Refused`, so a typo costs a refusal and never a silent pass. What it costs is that the pin is a
claim the operator makes, and the tree verifies the bytes against that claim rather than against an
independent record.

(b) A release of this repository records the digest. This is the shape PROTOCOLS.md section 5.4
names, and it is the only option that lets a reader check the bytes without trusting the window. It
needs a release step that runs after the registry is derived, and it goes stale on every
re-derivation: the survey's two digests differ precisely because the derived file is rebuilt.

(c) The pin is read at runtime from a file beside the registry the gateway serves. This is the only
option needing no operator action, and it is circular: a reader that takes the digest from the same
directory as the bytes has no independent evidence, which is the exact failure section 5.6 rule 1
exists to refuse. This plan refuses it.

(b) stays the follow-up. The row that grades the source (a15) reads that the call site passes a pin,
which is the same row under either source, so moving to (b) later changes where the operator reads
the digest from and not what the code checks.

The gateway address is not in the repository. A hard-coded address would put the operator's service
layout in a public repository, and the port is not stable across a restart, so a literal would be
wrong within a day. The command takes the URL as an argument and the front-end holds it for the
session, which is row a18's subject.

The front-end prints the family and the `cip`, and not the URL a resolved outcome carries. Section 4
states that rule and section 5 places the reads.

## 4. What the front-end may print, and what it must not

PROTOCOLS.md section 5.4 keeps the registry out of this repository because "publishing the row set
would publish every conductor hostname and mesh address in it". The two values a resolved outcome
carries fall on different sides of that line.

`cod_url` is a mesh URL: the address the registry puts a conductor behind. It is not printable, and
this increment does not return it at all. The first draft of this plan had the command return it and
the page not read it; reading `crates/cod-client/src/lib.rs` settled the question differently. The
document's `codEntry` field is an unvalidated `Option<String>` (`:140`) and `cod_url` is
`format!("{base}/{}", conductor.cip)` over it (`:264-270`), so the value carries whatever text the
registry document held. Every other command in the bundle builds its JSON string with `format!` —
`browser_shell::outcome` at `shell/src/navigate.rs:163-165` is the shape — and serialising unvalidated
document text into a quoted JSON field would put a registry author one quote away from a string the
page's `JSON.parse` rejects. No caller in this tree reads the value, so the command returns `family`,
`cip` and `state`, and a caller that needs the URL reaches `Registry::cod_url` in the crate rather
than through the page. Row a17 grades the weaker claim this supports: `src/` names no `cod_url`, and
the command never puts one in the string it returns.

The stronger reason is about the `state` field and not about the registry document, and the first
draft of this section stopped short of it. A refusal's state is `cod_client::Error`'s `Display`
rendering, and of the nineteen branches at `crates/cod-client/src/lib.rs:73-112` ten carry a literal
quote character: two from an escaped quote around a field name, so `MissingCoordinate` renders
`registry has no non-empty "coordinate" field`, and eight from a debug-formatted value, so
`NotLoopback` renders `registry URL host "192.0.2.1" is not loopback; refusing to fetch`. Spliced into
a quoted JSON field by `format!`, either kind ends the field early and the whole reply fails to parse,
which is a refusal the page cannot report. The reply is therefore built by `serde_json::json!` in
`browser_shell::cod_outcome`, which escapes what it is given, and the mutant
`cod-outcome-built-by-format` in `tools/shell-mutants.sh` makes that edit on purpose and grades the
row that refuses it.

`cip` is a conductor identifier, and its grammar is `cip-[a-z0-9]+(-[a-z0-9]+)*` (PROTOCOLS.md
section 5.4, widened 2026-12-19; section 7 records the measurement that forced it). It is
not a hostname and not an address. The repository already carries `cip` values of this shape in
`crates/cod-client/testdata/coordinate-vectors.json`, whose header states they are made up, so a
`cip` on a status row is the same class of value the tree already publishes. The page prints it.

The family names are `resolved`, `unhomed` and `refused`, and they are not the navigation families.
`src/render/nav.js:32` freezes `FAMILIES` as `mesh`, `external` and `refused`, and `readOutcome` at
`:38-59` refuses any text whose key set is not `FIELDS.outcome` — `family`, `label`, `state` at `:28` —
or whose family is not in that list. The conductor reply carries `cip` and no `label`, and two of its
three families are absent from the list, so `readOutcome` returns `null` for it. The front-end gains
its own reader rather than reusing that one, which is the function section 5 places in `src/render/`;
the single shared word, `refused`, is a spelling overlap and not a shared value.

`ok` and `refused` are the status row's state and not a family, which the first draft of this
paragraph took for one. `src/main.js:130` derives the state from the family with
`read.family === "refused" ? "refused" : "ok"`, `src/styles.css:121` colours on the `data-state`
attribute, and the text beside it comes from `src/render/nav.js:97`'s `statusText`, which prints
`refused: ${read.state}` for a refusal and the family name otherwise. This row prints the family and
the `cip` and colours itself on the same attribute, and it does not go through `statusText`, which
reads a shape this reply is not.

A refusal prints the state `cod_client::Error` renders through its `Display` impl at
`crates/cod-client/src/lib.rs:73`. The first draft also claimed that no refusal state carries a
hostname and then named `NotLoopback` as carrying one, which contradicted itself. The enumeration at
`:32-71` is the read, and two variants need accounting for. `NotLoopback(String)` at `:66` carries the
gateway address that was refused, which is the operator's own typed input echoed back and not a
registry value, so printing it discloses nothing the operator did not type.
`DigestMismatch { expected, found }` at `:62` carries two
64-character hex digests: the pin the window held and the digest of the bytes the gateway served.
Printing both is what a refusal needs as its evidence, and row a18 grades the source text rather than
the DOM, so a digest appearing at runtime is not the edit that row refuses. Row a17 reads both halves.

## 5. What changes in each directory

`src-tauri/src/main.rs` gains one command, `resolve_conductor(url, pin, key) -> Result<String,
String>`, at `:348`, appended after `get_url` so the eleven line numbers section 1 cites are unchanged.
It calls `browser_shell::resolve_conductor` and returns `browser_shell::cod_outcome` of the result,
which is the JSON shape a16 names: `family` naming one of `resolved`, `unhomed` and `refused`, `cip`
carrying the conductor identifier when one was named and empty otherwise, and `state` carrying what
`cod_client::Error` rendered when the read was refused and empty otherwise. `cod_url` is not a field,
for the reason section 4 gives. The command holds no serialiser of its own, for the reason the
`shell/src/` paragraph below gives. No existing command changes, and the `tauri::State` the shell holds
is not involved: this command reads no window and holds no session state, so it takes no `AppHandle`
and no `tauri::State`, and its one blocking read is bounded by the five-second timeouts at
`crates/cod-client/src/gateway.rs:17`.

`src-tauri/Cargo.toml` changes nothing. `browser-shell` is already a dependency and
`resolve_conductor` is already exported from it.

`src/index.html` gains one row of controls beside the ACL form: a gateway field, a pin field and a
key field, and one output row. All three inputs are empty on load and the page says nothing until the
operator fills them, which is the rule `src/main.js` already applies to the address field — an empty
address is refused with "Type an address first." rather than dispatched.

`src/main.js` gains one handler. It reads the three fields, refuses an empty one by name, calls the
command, and writes the family and the `cip` to the output row. It does not read `cod_url`, and it
does not hold either input across a call beyond what the fields hold.

`src/render/` gains one small function that turns the JSON into the strings the page prints, in the
same position `src/render/nav.js`'s `barValue` and `statusText` hold for the navigation rows. It is
its own reader and not a call to `readOutcome`, for the reason section 4 gives: that function refuses
a key set it does not know and a family it does not list. It is pure, so the Node test in section 8
grades it without a bundle.

`shell/src/` gains one function and one test row, which is the second amendment's correction. The
first draft of this section said the directory changed nothing, on the reasoning that the path was
already exported and graded. Landing the command found a reason it could not be left that way:
`browser_shell::cod_outcome` builds the reply with `serde_json`, and a serialiser the bundle command
held alone would let `shell/examples/cod_json.rs` grade a string the command does not return. The
function is exported beside `browser_shell::outcome` at `shell/src/lib.rs:34`, and both the command
and the example call it, so the example's output is evidence about the command's output rather than
about a similar one. The row that grades it is
`cod::tests::the_string_a_command_returns_carries_three_fields_and_no_document_text`, which reads the
key set of all three variants and then reads three `Error` values whose rendered text carries a quote,
so the escaping claim has a control and not only an assertion.

`shell/examples/cod_json.rs` is new, 227 lines. It binds an ephemeral loopback port as `shell/src/cod.rs`'s
own listener does, serves a registry built from `crates/cod-client/testdata/coordinate-vectors.json`
under that file's digest, and prints the JSON the command would return for keys the file carries. It
mirrors that module's `#[cfg(test)]` builders rather than calling them, because an example cannot read
a test module. The file's `cip` values enter the document as written: section 5.4's grammar admits a
hyphen inside the suffix, so the substitution this paragraph carried before 2026-12-19 is gone. Every
digest is computed over the bytes served at run time, so no digest literal is
committed and row a19's read stays at 0. It runs the same two calls the command runs, in the same
order. It needs no operator registry, no gateway the operator starts and no webkit headers, so it runs
on this machine in the position `shell/examples/outcome_json.rs` holds for row a13.

`tools/cod-front-local.sh` and `tools/cod-front-test.mjs` are new, following `nav-front-local.sh` and
`nav-front-test.mjs`: the shell script compiles the example and feeds it the test's keys, and the
Node script grades the JSON. The gate's mutation rows break the front-end renderer rather than the
Rust path, because the Rust path is already broken by the four mutants in `tools/shell-mutants.sh`,
two of them new with `cod_outcome`.

`tools/cod-rows-local.sh` is new and carries rows a15, a17, a18 and a19, which section 8's last
paragraph left as one script or three. It prints 42 reads: seven over the bundle's call site with two
controls, seven over the three `cod_url` subjects with one plant per subject, twenty-one over the four
page patterns with one plant per spelling, and seven over the tracked paths with a scratch git
repository as its control. It runs no compiler. Two of its reads are narrower than section 6's first
draft and both are recorded there: a17's third read is scoped to `cod_outcome`'s body because the name
appears on eight lines of `shell/src/cod.rs` the row does not refuse, and a18's four patterns are named
because the bare word `localhost` is carried by four lines describing a custom-scheme origin.

`tools/check-no-operator-name.sh` is unchanged and must still read 4 rows over the new text; a19 is
its neighbour, not a replacement.

`package.json` gains `test:codfront`, and `check` carries it between `test:webview` and `test:nav`.

## 6. Acceptance rows

Each row names the edit that makes it fail. None is satisfied by a build that exits 0.

- a15 — the bundle exposes the conductor path, and no route to a registry drops the pin. The command
  takes all three arguments and its body passes the pin it received to
  `browser_shell::resolve_conductor`. Fails when the pin argument is removed from the signature or
  when the body calls `fetch_registry(url, None)`, because that is the edit PROTOCOLS.md section 5.6
  rule 1 refuses: `fetch_registry` accepts no pin of its own, so a call that passes `None` accepts a
  substituted row set before a single row is read. Graded by a read over `src-tauri/src` requiring the
  call site to pass a pin expression — an argument the signature carries, and neither the literal `""`
  nor `None` — with one control per edit planted in a scratch copy. The first hop is already graded:
  `shell/src/cod.rs:50` passes `Some(pin)` and the mutant `pin-ignored` refuses its removal. This row
  grades the second hop, from the page's arguments to that call. The compile half is the `bundle` job
  of `.github/workflows/ci.yml`, since `src-tauri` is its own workspace (`src-tauri/Cargo.toml:1`)
  and root `cargo test --workspace` never resolves it.
- a16 — the outcome the command returns is one the front-end parses rather than one it guesses at.
  The JSON carries a `family` field naming one of `resolved`, `unhomed` and `refused`, a `cip` field
  and a `state` field, and nothing else. Fails when the command returns `CodOutcome`'s Rust `Debug`
  output, because that string is a field name the front-end does not read and reordering the enum
  would change what the page prints with no row noticing. It also fails when the command builds its
  own string with `format!` rather than calling `browser_shell::cod_outcome`, because the example
  would then grade a string the command does not return, which is the defect section 5's second
  amendment removes. Graded by a Node test over `shell/examples/cod_json.rs`, mirroring
  `tools/nav-front-test.mjs`, with one row per variant and a row reading the field set of each, plus a
  read over `src-tauri/src` requiring the command's body to call `browser_shell::cod_outcome` with a
  control planting a `format!`-built string in its place. On the Rust side the same two edits are
  graded by the mutants `cod-outcome-family-renamed` and `cod-outcome-built-by-format` in
  `tools/shell-mutants.sh`, each of which must fail exactly one row,
  `cod::tests::the_string_a_command_returns_carries_three_fields_and_no_document_text`.
- a17 — neither half carries a mesh address. `src/` reads no `cod_url`, and the string
  `browser_shell::cod_outcome` builds has no `cod_url` field and the command's body names none.
  Fails when either half changes: the front-end rendering a URL, or the serialiser adding one. The
  reason is two-fold and section 4 gives both — the value is a mesh URL, which PROTOCOLS.md section
  5.4 keeps out of this repository, and it is unvalidated text from the registry document, which a
  `format!`-built JSON string would carry into a quoted field. Graded by three reads, one over `src/`,
  one over `src-tauri/src/`, and one over the body of `cod_outcome` in `shell/src/cod.rs`, each
  requiring 0 matching lines and each with a control that plants the edit in a scratch copy. The third
  read is scoped to that function's body and not to the file, because the name appears on eight lines
  of the file today — the doc comment at `:29`, the `Resolved` variant's field at `:33`, `home` at
  `:60`, the doc comment above the function at `:78`, and four lines of the test module — and the edit
  the row refuses, the serialiser adding the field to the string it builds, is inside the body.
- a18 — the page holds no gateway address and no pin. `src/` names no `127.0.0.1` literal, no `[::1]`
  literal, no `http://localhost` literal and no 64-character hex string. Fails when either input is
  hard-coded, because a hard-coded pin is a claim about bytes nobody re-verified and a hard-coded
  gateway puts the operator's service layout in a public repository. The four patterns are the
  spellings a hard-coded loopback gateway can take, and the length a sha256 renders as. The bare word
  `localhost` is not one of them: four lines of the tree carry it today, `src/main.js:62-63` and
  `src/render/nav.js:16-17`, describing the origin a custom-scheme document has on each platform, and
  no edit to the three new fields moves those lines. A generic scheme read is not one either, because
  `src/index.html:22` carries `httqs://station.q/index` as the address field's placeholder, so that
  read would grade a line this row does not grade. Graded by a read with one control per spelling, so
  a planted address trips its own pattern and the other three stay at 0.
- a19 — the increment commits no registry and no digest of the operator's row set. No tracked file
  under `src/`, `shell/src/` or `src-tauri/src/` carries a 64-character hex string, and no tracked
  file anywhere in the repository is named `registry.json`. Fails when a fixture derived from the
  operator's registry is committed, because a derived file still carries the `cip` set and the ring
  order, which is the row set in a different spelling. Graded by a read over the tracked paths, with
  a control that plants two files in a scratch git repository: one named `registry.json` and one
  carrying a 64-character hex string. The three directories read 0 today and the
  repository tracks no `registry.json`, so the control is what makes the read a grade rather than an
  absence.

## 7. What this increment does not do

A committed registry, and a committed digest of one. Section 5.4 of PROTOCOLS.md is the reason and
row a19 is the read on it. The pin the operator types is therefore the operator's, and the tree's
evidence that a read was verified is that `fetch_registry` compared the bytes it fetched against the
digest the window carried.

A live conductor read. Nothing serves `/cod/registry.json` over loopback on this host at the moment
of writing (section 1), and starting a gateway that serves the operator's registry is a step this
repository cannot take: the registry is not here, and the tool that derives and serves it lives in
the operator's checkout. What a live read needs, recorded rather than done, is a gateway the operator
starts, a digest the operator carries — which section 3's ruling has them type into the window — and
an instrument of the shape `tools/qns-live-read.sh` already holds: cells that agree, a count, and a
finding for the cell that does not, with no hostname printed. Row a13's instrument and section 8's
table are the pattern. Re-read on 2026-12-19T02:08Z: the node listening on `127.0.0.1:47832`
registers `/qns/records` and no route under `/cod`, so the statement still holds at that stamp.
-
The instrument half of that need is built, as of 2026-12-19: `tools/cod-live-read.sh`, run as
`npm run cod:live`, in the shape `tools/qns-live-read.sh` holds — cells that agree, a count, a finding
for the cell that does not, and no hostname, cip, domain, address or digest printed. It grades five
things: that the route answers and how many bytes it sent, that this crate parses what it sent, that
the byte count the probe read equals the count the fetch wrote, that a digest pin the caller
carries is compared against those bytes, and that `fetch_registry` itself fetches and parses the same
gateway. Three control cells keep those readings attributed: an unregistered path is compared against
cell 1's own refusal, so a route that exists and refuses cannot be read as an absent route; the
fetched bytes are graded under a pin that is certainly wrong before the caller's pin is graded, so a
passing pin is not read from an ungraded path; and the crate's reader is handed a URL whose host is
not loopback and must refuse it, which is the refusal `Target::parse` makes before `to_socket_addrs`
and before any connect, so the authority over which host this instrument may reach is the crate's own
and not a shell pattern's copy of it. The gateway and
the operator's digest remain the two needs this repository cannot supply, and a run against a node
that serves no registry therefore reports the absent-route finding and names the cells it did not
reach. It is not in `npm run check`, matching `parity:qns:live`.
-
The second re-read, on 2026-12-19T17:16Z, is sharper than the first about what the node answers.
`GET /cod/registry.json` returns 400 with a 66-byte body that names the router's own label for it —
`not_a_site_path` — and a path certainly not registered returns the same 400 with the same label, so
the refusal is the absent-route shape rather than a route that exists and refuses. `/cod`, `/cod/`,
`/cod/registry`, `/cod/registry.jsonx` and `/cod/status` return the same shape, and `/qns/records`
still returns 200 on the same listener. That is the finding `tools/cod-live-read.sh` reports on this
host today, and it is a transport finding about the operator's gateway, not a rule this crate
breaks.

The third re-read, on 2026-12-19T18:19Z, changes the live status rather than the instrument: a
gateway now runs on this host. It is `127.0.0.1:47834`, served by a Node script the operator's
checkout carries at `tools/cod-gateway.mjs` beside the tool that derives the registry, started and
enabled as the systemd user unit `cod-gateway.service`. It binds loopback only, answers
`GET /cod/registry.json` with the document read from disk on every request, answers any other path
404 and any other method 405, logs no request body and no document path, and sends no digest on the
wire — the digest a read is verified under is a claim the operator types into the window, so a
response carrying it would put the operator's release record into every log between here and the
browser. It does not re-grade the document either: `Registry::from_json` decides whether a document
is one this crate reads, and a second copy of that rule in the server would be a copy no crate read
grades, which is the same reason `tools/cod-live-read.sh` applies no authority rule of its own.

Which document it serves was decided by two reads. The version-4 file at the operator's checkout
root parses under the crate's rules with 17 conductors and ring 17. The file the derive tool names
as canonical, under `bitcoin-node/q3-perpetual/`, carries `"version": 3` and is refused with
`unsupported-version`, because `REGISTRY_VERSION` in `crates/cod-client/src/lib.rs` is 4. Serving
the version-3 file would hand the bundle a document it refuses, so the server defaults to the
version-4 file and the derive tool's canonical source is stale against this crate. Restating that
source is the operator's repository's work and not this one's, and it is recorded here because it
decides what the live read reads.

The first live read against that gateway is in the `WORKLOG.md` row for this increment: five cells
agree and one is named as not reached — the absent-path control, which the instrument skips once
cell 1 answers 200 — at exit 0, and the same run with no `COD_PIN` reads four cells agree and two
not reached, also exit 0. `cargo test -p cod-client --locked --features gateway` reads 36 passed.
What no read here proves is that `fetch_registry` was called against this gateway: the instrument
fetches with curl and grades the bytes through `Registry::from_json`, and the crate's own gateway
tests read a server sending the header shape this one sends, since `parse_headers` refuses any
status outside 200..300 as `Error::Transport` and honours `content-length`. A conductor resolution
against the gateway would also need a share key the operator carries, which no file in either
repository holds.

The fourth re-read, on 2026-12-19T18:46Z, closes that gap. `crates/cod-client/examples/gateway-probe.rs`
calls `fetch_registry` itself, and `tools/cod-live-read.sh` builds it beside `registry-probe` under
`--features gateway` and runs it over the same URL. Both runs read exit 0. With no `COD_PIN` the
instrument reads 7 cells agree with the gateway and 2 not reached and named; with the pin the caller
carries it reads 8 agree and 1 not reached and named. The four run logs and the three mutants are at
`~/tmp/lucia-gateway-probe-20261219T184509Z/`, host scratch outside the repository, which may be
reclaimed. The digest is in neither log: a count of the 64-hex shape returns 0 on each file.

Three cells are new. The first hands `fetch_registry` the gateway and reads what it fetched and
parsed: 17 conductors and ring 17, with the pin `pass` under the digest the caller carries and
`not-supplied` with no digest. The second compares the two probes over the same gateway, so the bytes
`fetch_registry` fetched are the bytes curl wrote — 17 conductors and ring 17 from each. The third
hands that reader a URL whose host is not loopback and requires the rule `not-loopback` with the pin
`not-graded`, which is the refusal `Target::parse` makes before `to_socket_addrs` and before any
connect, so the authority over which host this instrument may reach is the crate's own and not a
shell pattern's copy of it.

Three one-line mutants were run, each moving exactly the cell it names: one changing the control's
required rule, one changing the agreement cell's required ring, one changing the reader's required
parse. Each read 7 `ok` lines and one `FAIL` over 8 graded cells, exit 1. The third exposed a defect
in the first version of the agreement cell rather than in the bar it grades: while that read sat
inside the branch requiring a parse, a parse failure removed the cell from the tally, so the run
printed fewer cells than the instrument had run and named nothing that was missing. The agreement
read is now its own block gated on whether the reader produced any reading, with two named skip
reasons, and all three mutants then read the same 8 graded.

The endpoint the instrument defaults to was wrong until 2026-12-19T19:20Z, and the read of it is
`tools/cod-live-read.sh:49`. It named `127.0.0.1:47832`, copied from `tools/qns-live-read.sh:24`, where
that port is the node serving `/qns/records`. Measured on the tree before the change, a run naming no
`COD_GATEWAY` read exit 1 with `GET /cod/registry.json answered 400 with 66 bytes`, 1 of 3 graded cells
failed and 4 named as not reached, while the same script with `COD_GATEWAY=http://127.0.0.1:47834` read
exit 0 with 7 cells agreeing and 2 not reached. Every recorded run of the gateway in this plan and in the
log is stated as being against `127.0.0.1:47834` — the task #47 section's own words at `WORKLOG.md:2186` —
which under that default could only mean naming `COD_GATEWAY`, so the published one-command form reported a
transport finding about a service that is not the gateway.

The default is now the gateway's port. `npm run cod:live` was re-run on the changed tree with
`CARGO_TARGET_DIR`, `COD_GATEWAY` and `COD_PIN` all absent from the environment: exit 0, 7 cells agree
and 2 not reached and named (the digest-pin cell, and the absent-path control that cell 1's own 200
makes unreachable), and no scratch directory survives the run — `ls -d /tmp/lucia-cod-live.*` reads
nothing afterwards, which is the script's own `trap` at `tools/cod-live-read.sh:58` and not a cleanup
done by hand. The override in the other direction still reads exit 1,
and its control cell still attributes the refusal — `127.0.0.1:47832` answers `/cod/registry.json` and an
unregistered path with the same 400 and the same `not_a_site_path`, which is the absent-route shape — so
what that run prints is the absence of a gateway at the endpoint named, not the absence of a reading. The
file goes from 296 to 299 lines, 5 insertions over 2 deletions, `sh -n` exits 0 on it and its sha256 reads
`7255d61029a22c5dfdb67a5b9d647024ea65428e2d0ea75393150e9952b9fd65`.

What no read here proves has narrowed to one item. The crate's rules are now read against the live
service by the crate that owns them, and a conductor resolution still needs the share key the
operator carries, which no file in either repository holds.

The standing claim at the head of this section — that nothing serves `/cod/registry.json` over
loopback on this host — no longer holds at this stamp. The two dated re-reads above are left exactly
as they are: each was true at its stamp, and each records what was read then.

The rule that refused the operator's document, measured on 2026-12-19 with
`cargo run -p cod-client --example registry-probe --locked -- <document>` over the document the
operator's tooling derives. It was refused with `BadCip`: section 5.4 of PROTOCOLS.md then stated the
grammar as `^cip-[a-z0-9]+$` and the derived document's `cip` suffixes carry a hyphen. The same
document, with those characters removed from each suffix and the same substitution applied to
`ring` and to `kvDegraded`'s keys, parses with every other rule section 5.4 states satisfied —
version, coordinate, a non-empty row set, unique `cip` and `qpid`, non-zero weights, `ring` a
permutation of the `cip` set, and `kvDegraded` naming only rows that exist. So the grammar was the
one rule between this tree and a document it can read, and the choice it forced was not this
repository's: widen section 5.4 and the crate's `is_valid_cip`, or derive `cip` values inside it.

That choice is taken, and the widening landed 2026-12-19. Section 5.4 now states
`^cip-[a-z0-9]+(-[a-z0-9]+)*` — one or more alphanumeric segments joined by single hyphens — and
`is_valid_cip` in `crates/cod-client/src/lib.rs` enforces it. The second branch is not this
repository's work: the tool that derives `cip` values lives in the operator's checkout, and changing
it would put a rule about the operator's identifiers into a tree that reads them. Four reads decided
it. Section 5.4 stated the narrow grammar with no reason for the hyphen's absence. The repository's
own coordinate fixture carries seven cips with an internal hyphen, and section 5.6 had to substitute
them to build a document at all, so the grammar refused identifiers this tree publishes. `tools/parity-js.mjs`
treats a `cip` as an opaque hash input and validates no grammar, so widening cannot move the read
section 5.5 grades. And all six `BadCip` rows in `crates/cod-client/src/tests.rs` still refuse under
a segment grammar, so the widening removes no rule the crate stated before.

What the widening costs is recorded rather than hidden. Section 5.6's substitution existed only while
the committed fixture's own `cip` values sat outside the grammar, so `registry_cip` is gone from both
`shell/src/cod.rs` and `shell/examples/cod_json.rs`, and the row that required `BadCip` naming
`cip-parity-a` is re-pointed at `a_document_built_from_the_file_cips_resolves_without_substitution`:
a document built from the file's cips with nothing removed parses, and the key homes on a cip the
file carries. That row fails when the grammar is narrowed again, which is the read the old row could
not give. The boundary of the widened grammar is `cod-client`'s own row
`a_cip_with_an_internal_hyphen_parses_and_the_ambiguous_hyphens_are_refused`, which requires
`cip-a--b`, `cip-a-`, `cip--a` and `cip-a-b-` to be refused while `cip-parity-a` parses. Planting the
narrow grammar over the widened `is_valid_cip` fails exactly that one row and moves no other, which
is the read that separates it from a row that merely passes. `tools/cod-front-test.mjs` carries a
copy of the grammar and cell 8 of `tools/cod-front-local.sh` narrows it in a scratch copy, requiring
`a_resolved_case_carries_a_conductor_identifier_in_the_registry_grammar` to fail alone. The probe
prints rule labels and counts and no conductor name, domain, address or digest, so it reads on a host
that holds the document without putting an identity into a log.

A signing key, and any claim above `digest`. The ruling in PROTOCOLS.md section 6.1 leaves identity
with the operator's node, so the best grade this tree can produce for a resolved conductor is `digest`
and a status row that printed `verified` would be a claim it cannot make.

Persistence of a resolved conductor. A tab list, a history and a session restore are account data,
which `docs/browser-shell-plan.md` section 6 records as task #15 and as waiting on the storage tier
read there. The three fields this increment adds are held by the page for one call and written by no
store.

A second consumer of the registry. The sync tool in the operator's checkout derives one registry per
consumer; this increment reads one. Adding a consumer means adding a derived file and a row in that
tool's check, which is that repository's work and not this one's.

The two decisions `docs/navigation-plan.md` section 7 still records — whether the browser or the
forwarder owns the scheme rule for a registry name typed with `https`, and whether a document's
subresources are rewritten into Lucia's own scheme. The second is adjacent: a conductor document that
pulls subresources would need the same rewrite the navigation plan refuses, and the CSP header row
a10 landed is what makes that absence visible rather than silent.

## 8. The instruments, and which run them

| Row | Instrument | Runs where |
| --- | --- | --- |
| a15 | `tools/cod-rows-local.sh`: a read over `src-tauri/src` requiring the call site to pass a pin expression, with one control per edit planted | this machine |
| a16 | `tools/cod-front-local.sh` over `shell/examples/cod_json.rs`, grading `tools/cod-front-test.mjs`, plus a read over `src-tauri/src` | this machine |
| a17 | `tools/cod-rows-local.sh`: three reads, one over `src/`, one over `src-tauri/src/` and one over the body of `cod_outcome` in `shell/src/cod.rs`, each requiring 0 matching lines with a control | this machine |
| a18 | `tools/cod-rows-local.sh`: a read over `src/` with one control per spelling | this machine |
| a19 | `tools/cod-rows-local.sh`: a read over the tracked paths with a control planting two files | this machine |
| the compile half | the `bundle` job of `.github/workflows/ci.yml` | the runner |
| the Rust path's own rows | `cargo test -p browser-shell --locked` and the four mutants in `tools/shell-mutants.sh` | this machine |
| the live read | `tools/cod-live-read.sh`, run as `npm run cod:live`: the route, the parse, the byte count the fetch wrote against the count the probe read, the digest pin, the reading `fetch_registry` itself makes of the gateway and the two probes' agreement over it, with three control cells — one per reading, and one handing the crate's reader a non-loopback URL. Its default endpoint is the gateway on `127.0.0.1:47834`, and `COD_GATEWAY` overrides it | wherever the operator's gateway runs; not in `npm run check`, matching `parity:qns:live` |

The a16 read requires the command's body to call `browser_shell::cod_outcome`, and `npm run
test:codfront` is the chain that runs the example and the Node test. The four mutants are
`home-is-the-first-row`, `pin-ignored`, `cod-outcome-family-renamed` and `cod-outcome-built-by-format`,
and the last two are new with the second amendment. The shell suite reads 46 rows, seven of them over
`shell/src/cod.rs`.

Rows a15, a17, a18 and a19 are reads over text and share one gate script, `tools/cod-rows-local.sh`,
which follows the navigation increment's `tools/document-webview-local.sh`: one discipline per row and
a control per break. It prints 42 reads and runs no compiler, so it reads green on a machine that has
never built the bundle. `npm run test:codfront` runs it after `tools/cod-front-local.sh`, and `check`
carries the pair between `test:webview` and `test:nav`. The table follows the pattern
`docs/navigation-plan.md` section 8 names: each row is read by a named instrument, and the one read
that cannot run here says so and names where it runs instead.

`tools/cod-live-read.sh` is the one entry that reads a service rather than text, so it is absent from
`check` and from every CI job, matching `parity:qns:live`. Its six cells were read on 2026-12-19
against two temporary loopback listeners serving this crate's own public synthetic fixture from
`crates/cod-client/src/gateway.rs`, and once against the running node. The fixture cases prove each
branch: the route answering with a document that parses and the pin passing, the same bytes under a
certainly-wrong pin reporting a mismatch, a document carrying `cip-a--b` reporting `bad-cip` with the
pin cell named as not reached, a `COD_PIN` that is not 64 hex reporting that it is not a digest, and
no pin at all naming the verification cell as not reached rather than reporting a pass. The live case
reports the absent-route finding and names the two cells it did not reach. Each run's exit code and
verdict line are in the `WORKLOG.md` row for this increment. A third run followed on 2026-12-19
against the gateway section 7 names: five cells agree, the absent-path control is named as not
reached because cell 1 answered 200, and the exit code is 0.

## 9. What landed, and what was read after it

The front-end half landed over thirteen paths, plus the row in `WORKLOG.md` that records it. Four are
new: `src/render/cod.js`, `tools/cod-front-local.sh`, `tools/cod-front-test.mjs` and
`tools/cod-rows-local.sh`. Nine changed: `src/index.html`, `src/main.js`, `src/styles.css`,
`package.json`, `tools/check-bundle-config.mjs`, `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md` and
this file.

The page was not opened in a window. Building the bundle locally is what the owner's standing
instruction rules out, and the `bundle` job is the compile read that produces a deb, so no figure in
this record is a visual read of the conductor section. What grades it is `tools/cod-front-test.mjs`
over the JSON `shell/examples/cod_json.rs` emits, which runs the same two calls `resolve_conductor`
runs. A renderer that prints the wrong word or the wrong colour fails a row there. Whether the row is
legible on screen is read by no instrument in this repository, and no row in section 6 claims it is.

The grammar widening landed 2026-12-19 over nine paths, plus the row in `WORKLOG.md` that records it.
Five changed in code and four in documents: `crates/cod-client/src/lib.rs` states the widened grammar
in its `BadCip` doc comment and in `Error`'s `Display` arm, and `is_valid_cip` splits the suffix on
hyphens and requires every segment to be non-empty and alphanumeric; `crates/cod-client/src/tests.rs`
gains `a_cip_with_an_internal_hyphen_parses_and_the_ambiguous_hyphens_are_refused`; `shell/src/cod.rs`
loses `registry_cip`, `verbatim_row` and `verbatim_rows` and re-points the row that graded the
refusal; `shell/examples/cod_json.rs` loses its copy of `registry_cip`; `tools/cod-front-test.mjs`
widens `CIP_GRAMMAR`; and `tools/cod-front-local.sh` gains cell 8 and reads the rows from the scratch
copy so that cell edits a copy of the grammar rather than the tracked file. `PROTOCOLS.md` sections
5.4 and 5.6, `docs/browser-shell-plan.md` row a4 and this file record the change. The example's
payload grew from 1637 to 1645 bytes because the cips it emits are the file's own and carry a hyphen
each; the figure in `WORKLOG.md` that reads 1637 is a dated record and stays as written.

| Read | Figure | Where it runs |
| --- | --- | --- |
| `tools/cod-front-local.sh` | PASS: 11 rows on the control, and the five breaks move 1, 1, 2, 3 and 1 rows each | this machine |
| `tools/cod-front-test.mjs` | 11 rows: four parse the reply and grade what the command returned, two read it through `src/render/cod.js` alone, two read both, and three read neither | run by the gate above |
| `tools/cod-rows-local.sh` | PASS over 42 reads and exit 0: 7 for a15, 7 for a17, 21 for a18, 7 for a19 | this machine |
| `cargo test -p browser-shell --locked` | 46 passed, 0 failed | this machine |
| `tools/shell-mutants.sh` | PASS: control 46 of 46, and 14 mutants each moving exactly the rows named | this machine |
| `tools/shell-render-local.sh` | PASS over 8 rows | this machine |
| `tools/tab-list-local.sh` | PASS over 4 rows | this machine |
| `tools/nav-front-local.sh` | PASS over 10 rows | this machine |
| `node tools/check-bundle-config.mjs` | PASS over 13 rows, and its self-test PASS over 16 breaks | this machine |
| `sh tools/check-no-operator-name.sh` | PASS over 4 rows | this machine |
| `cargo test --workspace --locked` | 184 passed, 0 failed over 14 `test result:` lines | this machine |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | 0 lines matching `^warning` or `^error` | this machine |
| `cargo check --manifest-path src-tauri/Cargo.toml` | finished in 1m 47s with no warning line | this machine |
| `cargo fmt --all --check` | exit 0 | this machine |
| the deb compile | the `bundle` job of the CI workflow | the runner |

Three citations moved because `src/main.js` grew. Section 4's read of the state derivation is the one
this landing repairs: `src/main.js:122` became `:130`, where `say(status, read.family === "refused" ?
"refused" : "ok", statusText(outcome))` sits. The other two are dated records that stay frozen and are
named here rather than edited: `docs/navigation-plan.md:117` cites `src/main.js:16` for the
`window.__TAURI__.core.invoke` read, which is at `:39` now, and `WORKLOG.md:826` cites
`src/main.js:111-112` for the typed text handed to `create_tab` or `navigate`, which is at `:119-120`
now. The file is 229 lines; `docs/navigation-plan.md` section 1 records 52, the count before task #32
landed the address bar.

Section 7 is unchanged by the landing. This increment holds no signing key, ships no remote
persistence, and leaves the two scheme decisions `docs/navigation-plan.md` section 7 records open.