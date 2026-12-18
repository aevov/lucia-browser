# COD integration plan: the conductor path the browser cannot reach

Written 2026-12-18T21:32:06Z for task #35, and amended the same evening to record the owner's ruling.
`shell/src/cod.rs` resolves a share key to the conductor the coordinate names for it, and no window in
the running browser can call it. This plan closes that gap: one command in the bundle, three fields in
the front-end, and five acceptance rows, a15 to a19. The one decision this plan left to the owner is
made: the registry digest is typed into the window by the operator, and section 3 records the ruling
with the two options it passed over.

## 1. What the tree has today

The conductor path is complete, exported and graded. `shell/src/cod.rs` is 530 lines and exports one
function through `shell/src/lib.rs:34`:

```rust
pub fn resolve_conductor(url: &str, pin: &str, key: &str) -> CodOutcome
```

`CodOutcome` at `shell/src/cod.rs:27` has three variants. `Resolved` carries a `cip` and an optional
`cod_url`; `Unhomed` says every row the coordinate could use is degraded, and is its own variant
rather than an empty `Resolved` so a caller cannot read it as a conductor; `Refused` carries the
`cod_client::Error` that says why the read did not happen. Six rows of the shell suite grade these,
reading their inputs from `crates/cod-client/testdata/coordinate-vectors.json` at test time rather
than copying them in, and `tools/shell-mutants.sh` breaks each of the two rules the module adds once:
answering with the first row of the document, and reading the registry with the pin dropped.

The reader is `crates/cod-client/src/gateway.rs:26`, `fetch_registry(url, expected_digest_hex)`. It
refuses a scheme that is not `http` at `:65`, a host that is not loopback at `:86-87` with
`Error::NotLoopback`, and a resolved address that is not loopback at `:109-110`. The second check is
over the address a DNS name resolved to, so a name that points off the machine is refused after the
lookup and before the request. Nothing in this path dials a host that is not this one.

The bundle uses none of it. `src-tauri/src/main.rs` exposes eleven commands — `run_acl` at `:202`,
`draw_payload` at `:209`, `list_tabs` at `:222`, `create_tab` at `:240`, `navigate` at `:259`,
`close_tab` at `:274`, `focus_tab` at `:286`, `go_back` at `:299`, `go_forward` at `:307`, `reload`
at `:315` and `get_url` at `:327`. The word-boundary read is the evidence: `grep -rnw cod
src-tauri/src/` returns 0 lines and `grep -rnw cod src/` returns 0 lines. The substring reads are
not evidence and are recorded so the next reader does not take them for any: `grep -rn cod
src-tauri/src/main.rs` returns one line, the word "accepted" inside an `expect` at `:150`, and
`grep -rn cod src/` returns six, every one inside a longer word — "code" and "encoder" across
`src/index.html`, `src/render/nav.js` and `src/styles.css`. So the conductor path is reachable from
`cargo test -p browser-shell --locked` and from no window an operator can open. That is the gap, and
it is the integration the owner described as already in place.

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
the degraded-set keying, and `shell/src/cod.rs:74-78` repeats that the file states it. The example
section 5 names therefore builds its registry from that file and needs no operator data.

## 2. The API this increment is built against

Three arguments, and the shape of each is forced by the code above rather than chosen here.

`url` is the gateway's address. It must be `http://` on a loopback host (`gateway.rs:65`, `:86-87`),
so it is a local address and it is not stable across a restart: an ephemeral port is what the shell
suite's own listener binds (`shell/src/cod.rs:284`) and nothing guarantees a served registry keeps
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
navigation increment already solved this: `create_tab` and `navigate` return the string
`browser_shell::outcome` produced, and `src/render/nav.js`'s `barValue` reads it. The command this
plan adds returns a JSON string in the same `family` shape, so the front-end parses one field it
already knows how to parse rather than a Rust `Debug` rendering that would change if the enum were
reordered.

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

`cip` is a conductor identifier, and its grammar is `cip-[a-z0-9]+` (PROTOCOLS.md section 5.4). It is
not a hostname and not an address. The repository already carries `cip` values of this shape in
`crates/cod-client/testdata/coordinate-vectors.json`, whose header states they are made up, so a
`cip` on a status row is the same class of value the tree already publishes. The page prints it.

The family is printed as it is everywhere else in this front-end: `ok` or `refused`, read by
`src/main.js`'s `say` and coloured by `src/styles.css`. A refusal prints the state
`cod_client::Error` renders through its `Display` impl at `crates/cod-client/src/lib.rs:73`. The first
draft of this paragraph claimed that no refusal state carries a hostname and then named `NotLoopback`
as carrying one, which contradicted itself. The enumeration at `:32-71` is the read, and two variants
need accounting for. `NotLoopback(String)` at `:66` carries the gateway address that was refused,
which is the operator's own typed input echoed back and not a registry value, so printing it
discloses nothing the operator did not type. `DigestMismatch { expected, found }` at `:62` carries two
64-character hex digests: the pin the window held and the digest of the bytes the gateway served.
Printing both is what a refusal needs as its evidence, and row a18 grades the source text rather than
the DOM, so a digest appearing at runtime is not the edit that row refuses. Row a17 reads both halves.

## 5. What changes in each directory

`src-tauri/src/main.rs` gains one command, `resolve_conductor(url, pin, key) -> Result<String,
String>`, which calls `browser_shell::resolve_conductor` and serialises the three outcomes into the
JSON shape a16 names: `family` naming one of `resolved`, `unhomed` and `refused`, `cip` carrying the
conductor identifier when one was named and empty otherwise, and `state` carrying what
`cod_client::Error` rendered when the read was refused and empty otherwise. `cod_url` is not a field,
for the reason section 4 gives. No existing command changes, and the `tauri::State` the shell holds is
not involved: this command reads no window and holds no session state, so it takes no `AppHandle`.

`src-tauri/Cargo.toml` changes nothing. `browser-shell` is already a dependency and
`resolve_conductor` is already exported from it.

`src/index.html` gains one row of controls beside the ACL form: a gateway field, a pin field and a
key field, and one output row. All three inputs are empty on load and the page says nothing until the
operator fills them, which is the rule `src/main.js` already applies to the address field — an empty
address is refused with "Type an address first." rather than dispatched.

`src/main.js` gains one handler. It reads the three fields, refuses an empty one by name, calls the
command, and writes the family and the `cip` to the output row. It does not read `cod_url`, and it
does not hold either input across a call beyond what the fields hold.

`src/render/` gains one small function that turns the JSON into the two strings the page prints, in
the same position `src/render/nav.js`'s `barValue` and `statusText` hold for the navigation rows. It
is pure, so the Node test in section 8 grades it without a bundle.

`shell/src/` changes nothing. The path is exported and graded already; a change here would need new
rows in the shell suite and new mutants in `tools/shell-mutants.sh`, and this increment adds none.

`shell/examples/cod_json.rs` is new. It binds an ephemeral loopback port as `shell/src/cod.rs`'s own
listener does, serves a registry built from `crates/cod-client/testdata/coordinate-vectors.json`
under that file's digest, and prints the JSON the command would return for keys the file carries. It
needs no operator registry, no gateway the operator starts and no webkit headers, so it runs on this
machine in the position `shell/examples/outcome_json.rs` holds for row a13.

`tools/cod-front-local.sh` and `tools/cod-front-test.mjs` are new, following `nav-front-local.sh` and
`nav-front-test.mjs`: the shell script compiles the example and feeds it the test's keys, and the
Node script grades the JSON. The gate's mutation rows break the front-end renderer rather than the
Rust path, because the Rust path is already broken by the two mutants in `tools/shell-mutants.sh`.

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
  substituted row set before a single row is read. Graded by a read over `src-tauri/src` requiring
  the call site to pass a pin expression, with a control that plants the `None` edit in a scratch
  copy; the compile half is the `bundle` job of `.github/workflows/ci.yml`, since `src-tauri` is its
  own workspace (`src-tauri/Cargo.toml:1`) and root `cargo test --workspace` never resolves it.
- a16 — the outcome the command returns is one the front-end parses rather than one it guesses at.
  The JSON carries a `family` field naming one of three values, and a resolved entry carries a `cip`.
  Fails when the command returns `CodOutcome`'s Rust `Debug` output, because that string is a field
  name the front-end does not read and reordering the enum would change what the page prints with no
  row noticing. Graded by a Node test over `shell/examples/cod_json.rs`, mirroring
  `tools/nav-front-test.mjs`, with one row per variant and a row reading the field set of each.
- a17 — neither half carries a mesh address. `src/` reads no `cod_url`, and the string
  `src-tauri/src/main.rs` builds for this command has no `cod_url` field. Fails when either half
  changes: the front-end rendering a URL, or the command serialising one. The reason is two-fold and
  section 4 gives both — the value is a mesh URL, which PROTOCOLS.md section 5.4 keeps out of this
  repository, and it is unvalidated text from the registry document, which a `format!`-built JSON
  string would carry into a quoted field. Graded by two reads, one over `src/` and one over
  `src-tauri/src/`, each requiring 0 matching lines and each with a control that plants the edit in a
  scratch copy.
- a18 — the page holds no gateway address and no pin. `src/` names no `http://127.0.0.1` literal, no
  hostname and no 64-character hex string. Fails when either input is hard-coded, because a
  hard-coded pin is a claim about bytes nobody re-verified and a hard-coded gateway puts the
  operator's service layout in a public repository. Graded by a read with one control per half, so a
  planted address trips the first and a planted digest trips the second.
- a19 — the increment commits no registry and no digest of the operator's row set. No tracked file
  under `src/`, `shell/src/` or `src-tauri/src/` carries a 64-character hex string, and no tracked
  file anywhere in the repository is named `registry.json`. Fails when a fixture derived from the
  operator's registry is committed, because a derived file still carries the `cip` set and the ring
  order, which is the row set in a different spelling. Graded by a read over the tracked paths, with
  a control that plants one file in a scratch copy. The three directories read 0 today and the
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
table are the pattern.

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
| a15 | a read over `src-tauri/src` requiring the call site to pass a pin, with a control planting `None` | this machine |
| a16 | `tools/cod-front-local.sh` over `shell/examples/cod_json.rs`, grading `tools/cod-front-test.mjs`, run by `npm run test:codfront` | this machine |
| a17 | two reads, one over `src/` and one over `src-tauri/src/`, each requiring 0 matching lines with a control planting the edit | this machine |
| a18 | a read over `src/` with one control per half | this machine |
| a19 | a read over the tracked paths with a control planting one file | this machine |
| the compile half | the `bundle` job of `.github/workflows/ci.yml` | the runner |
| the Rust path's own rows | `cargo test -p browser-shell --locked` and the two mutants in `tools/shell-mutants.sh`, both already in the tree | this machine |

Rows a15, a17, a18 and a19 are reads over text and can share one gate script; the navigation
increment's `tools/document-webview-local.sh` is the pattern, one `PATTERN`-style discipline per row
and a control per break. Whether they land as one script or three is an implementation choice and
this plan does not fix it. The table follows the pattern `docs/navigation-plan.md` section 8 names:
each row is read by a named instrument, and the one read that cannot run here says so and names where
it runs instead.