# Browser shell plan: the host that paints the draw queue

Written 2026-12-15 for task #13, and revised the same day after the owner's answer on
persistence and five times more as increments landed. This document states what
was in the tree, the route recommended and the measurement behind it, the split that
keeps the heavy build off this machine, seven acceptance rows each of which fails
when the code it grades is broken, and where user data is to live — section 6, which
records what the aevovq3 account publishes today and why this increment does not
depend on it.

Status as of the sixth revision: `shell/`, package `browser-shell`, carries the session,
the card layout, the two resolution paths and the draw payload. Rows a1, a2, a3, a4 and a7
are graded against it by `cargo test -p browser-shell --locked` and by the mutants in
`tools/shell-mutants.sh`; a5 by the `cargo tree` step of `.github/workflows/ci.yml`; the
reads are recorded in `WORKLOG.md` under "browser shell (task #13)". Row a6 landed with the
fifth revision: `src-tauri/` is the bundle, `src/` is the front-end, and the row's two
halves are graded by two instruments. The renderer half is
`tools/shell-render-local.sh`, which runs on this machine against the drive and needs no
webkit headers because it builds only the shell crate. The compile half is the `bundle` job
of the workflow, whose read belongs to the Actions run and not to this document — the
WORKLOG names the run it was read from. That job has now been read once. Run 49632280172
reported `compile the bundle binary` success and `bundle the deb` failure, the second ending
with `failed to build bundler settings: invalid category` because `bundle.category` named
`Network`, a value Tauri does not document. The field is corrected to a documented kind and
`node tools/check-bundle-config.mjs` grades eleven rows over that config, the capability file, the
icons, `src/`, the bundle manifest's release profile and the bundle job's compiler flags on this
machine, before a runner spends minutes compiling to discover the same
class of mistake. Run 49638124907 carried that correction and produced `Lucia_0.1.0_amd64.deb`,
3,313,794 bytes, sha256 `500d6074a4d3799e8d0ba92ed0524875fb639046b5a6d9223e86b0b9c658023c`, with
29,132 symbol entries and 261 strings beginning `/home/runner`. Run 49642144085 carried the release
profile into the manifest the bundle build actually reads and produced the current artifact:
`Lucia_0.1.0_amd64.deb`, 2,587,848 bytes, sha256
`35fadb7ea220a0d0e8ed64b307afab2bb5595b5108af9edfbc9710c06d98eb80`, 0 defined symbols and 0 strings
beginning `/home`. Both reads are in `WORKLOG.md`. Section 1
below is the read taken before the shell landed, so its crate count is one short of the tree
today and its statement that no `src/` or `src-tauri/` exists is a statement about that
earlier tree.

## 1. What is in the tree

Six library crates and no binary target: `acl-interpreter`, `nara-engine`,
`quantumfs`, `io-uring-layer`, `cod-client`, `qns-client` (the root manifest's `members` list).
A glob for `main.rs` across the workspace returns nothing, so nothing runs the
engine today except through its tests. There is no front-end anywhere in this
repository: no `src/`, no `src-tauri/`, no HTML, CSS or JS file, and no UI or HTTP
dependency in any manifest or in `Cargo.lock`. Both citations were line numbers that have
moved; `ARCHITECTURE.md` §3 now reads "in the tree". `WORKLOG.md` names the old numbers.

The engine's public surface, read at `crates/nara-engine/src/lib.rs`:

- `NaraRuntime` (`:12-18`) holds a shared QuantumFS, a shared draw queue, an ACL
  interpreter, a UOE and an execution log.
- `execute_acl` (`:365-515`) is `async`, takes `&mut self`, and appends
  `DrawCommand::CreateCard` entries at `:442-490` — one per interpreter draw op,
  coloured by op name and positioned by index.
- `get_draw_queue` (`:360-362`) hands out a clone of the `Arc<RwLock<Vec<DrawCommand>>>`
  handle. Nothing in the crate drains or clears that queue, so a reader has to keep
  its own cursor. The test at `:706-732` reads the whole queue and asserts three
  cards named `acl-s-0`, `acl-s-1`, `acl-s-2`.
- `DrawCommand` (`:20-35`) is `Serialize`/`Deserialize` with two variants, so the
  queue can cross to a UI as JSON without a second representation.

The storage surface, read at `crates/quantumfs/src/lib.rs`: `store_state` (`:169`),
`retrieve_state` (`:214`), `retrieve_states_batch` (`:239`), `list_chunks` (`:280`),
`delete_state` (`:303`), `stats` (`:316`), plus `QuantumState::to_bytes`/`from_bytes`
(`:89`, `:103`). There is no API that writes arbitrary bytes as a chunk.

The two resolution paths a shell would use:

- `crates/cod-client`: with the `gateway` feature, `gateway::fetch_registry`
  (`src/gateway.rs:26-48`) reads a loopback registry and refuses any non-loopback
  host twice; `Registry::resolve` and `owner_order` (`src/lib.rs:253-260`) pick the
  conductor for a key; `cod_url` (`:264-270`) builds the served URL. The crate
  fetches the registry and nothing else — retrieving the body at that URL is new
  work, and `from_json_verified` (`:169-182`) is the digest pin.
- `crates/qns-client`: `proxy` resolves a name through the operator's local
  forwarder on `127.0.0.1:47833`, and `query` reads a frame answer. Neither holds a
  key, by the ruling in `PROTOCOLS.md` §6.1.

## 2. The route, and what was measured

Two desktop stacks are available on this host, and both need the same system
libraries:

| Read | Value |
| --- | --- |
| `pkg-config --modversion webkit2gtk-4.1` | 2.52.6 |
| `pkg-config --modversion gtk+-3.0` | 3.24.41 |
| `pkg-config --modversion libsoup-3.0` | 3.4.4 |
| `cargo tauri --version` | tauri-cli 2.9.5 |
| `~/.cargo/registry` | 2.2 GB, holding `tauri-2.11.5.crate` and `dioxus-0.6.3.crate` |
| the host's other desktop GUI | `cr8-client-gui` 3.0.0, Dioxus 0.6 desktop, whose lock also carries `wry-0.45.0` and `webkit2gtk-2.0.1` |

Recommendation: Tauri v2. Three reasons, in order of weight. The product is web
content — `ARCHITECTURE.md` §2 describes tabs and a spatial mesh of WebsiteCards,
which is a webview surface, not a native widget set. The tool is already installed
and `README.md`'s Prerequisites list names this route. And the host's Dioxus GUI is a
different product against a different backend, so reusing its stack would couple
two releases for no reduction in system dependencies: Dioxus desktop on Linux links
the same webkit2gtk that Tauri links.

The cost is stated rather than hidden: a Tauri bundle is the heaviest thing this
repository will compile, and it is the reason section 3 splits the crate. No part of
it is built on the system partition.

## 3. The split that keeps local verification cheap

Two crates, not one, and the directory is decided by the licensing boundary rather
than by preference. `LICENSE` §1 puts "the general browser shell, UI components, and
integrated frontend logic" under MIT and §2 puts the orchestration backplane under
GPL-3.0 inside `crates/`; `CONTRIBUTING.md` under "Architecture Awareness" states the
same split and
`tools/check-licensing.sh` grades it, requiring every manifest under `crates/` to
declare GPL and refusing a GPL manifest anywhere else. So the shell cannot live under
`crates/`:

1. `shell/` — the library, package `browser-shell`, MIT, and a workspace member so
   `cargo test --workspace` covers it. It has no Tauri, webview or HTTP-stack
   dependency. It holds the session: the draw-queue cursor, the card layout math, the
   ACL run, and name resolution over the two loopback paths. Every rule in it is
   headless-testable, so `cargo test -p browser-shell` runs on this machine against
   the drive and covers the shell's logic without a window.
2. `src-tauri/` — a binary that depends on that library by path and does nothing but
   expose it as commands and load the front-end in `src/`. It sits outside the
   workspace and is excluded from it, so no command run at the repository root
   compiles Tauri. CI builds it, where the runner installs `libwebkit2gtk-4.1-dev`.

The dependency boundary is graded, not assumed: acceptance row a5 fails if a Tauri
type reaches `browser-shell`, which is the one edit that would make the heavy build a
local one. The license boundary is graded by the existing checker, which the new
directory extends rather than replaces: `shell/Cargo.toml` declares MIT, ships the MIT
text at `shell/LICENSE`, and no manifest under `crates/` changes.

The wire form of a card is decided in one place. `shell/src/wire.rs` holds `DrawPayload`,
`placements` and `payload`; `src-tauri/src/main.rs` returns the string that function
produces and names no field of it; `src/render/cards.js` is the only reader. A third place
that restated the names would be a third place for two of them to disagree, so
`tools/shell-render-local.sh` counts the payload's field names inside `src-tauri/src` and
requires that count to be zero, carrying the renderer's own count for the same pattern as
the case where a match is expected.

## 4. The draw-queue cursor

The queue is append-only and the engine does not drain it, so the shell keeps a
cursor: `Session::draw_since(&mut cursor)` reads the shared handle, returns the
commands added since the cursor's length, and advances the cursor. The engine is
not changed. Two reasons: the queue's semantics are the engine's public contract and
already have fixtures in its own tests, and a drain would take `&mut self` on a
handle the engine hands out by value, which is a different lifetime story than the
one `:360-362` promises.

## 5. Acceptance rows

Each row names the edit that makes it fail. None of them is satisfied by a build
that exits 0.

- a1 — a script that draws three cards yields exactly three commands through
  `draw_since`, with the ids the engine's own test names. Fails when the cursor
  returns the whole queue on every call, because the second call would repeat
  `acl-s-0`.
- a2 — card layout is a total function: every `DrawCommand` the engine can emit maps
  to a position and colour inside a bounded range, and a command outside that range
  is refused rather than clamped. Graded over all five op colours at `:450-486`.
  Fails when an out-of-range value is silently clamped.
- a3 — a `.q` name resolves through the forwarder path only where a loopback
  forwarder answers, and with no forwarder the session reports `transport`, never a
  trust state. Graded against a test server on an ephemeral port whose expectations
  come from the proxy rules already in `qns-client`, not from new numbers.
- a4 — a COD key resolves to a conductor URL through a digest-pinned registry, and a
  substituted registry is refused by digest. Graded with the same vectors
  `tools/parity-local.sh` uses. Landed as `shell/src/cod.rs`: the vectors file's
  `cip` values are refused by the registry grammar `^cip-[a-z0-9]+$`, so the
  documents under test carry each one with the characters the grammar refuses removed
  from the suffix, which `PROTOCOLS.md` section 5.6 records and one row grades.
- a5 — `cargo tree -p browser-shell` contains no `tauri`, `wry` or `webkit` entry.
  Fails when the split in section 3 is undone.
- a6 — the bundle compiles in CI, and the front-end's card renderer is graded by a
  Node test over the JSON that the Rust command emits, using the same `DrawCommand`
  values a1 reads. Fails when the renderer and the command disagree about a field.
- a7 — a layout round-trips: `serde_json` over the commands a session has drawn
  returns an equal `Vec<DrawCommand>`, and the session holds no layout state outside
  that value. Graded over the same three cards a1 reads. Fails when a position or a
  colour is kept somewhere the serialised form does not carry, because the round trip
  then reads short and the account store in section 6 would write a partial layout.

Which instrument reads each row, as of the sixth revision. a1, a2, a3, a4, a6's encoder
rules and a7 are rows of `cargo test -p browser-shell --locked`, and each refusal among
them has a mutant in `tools/shell-mutants.sh` that names the rows it must move. a5 is the
`cargo tree -p browser-shell --locked` step of the `shell-mutants` job. a6's two halves are
read apart from each other: `tools/shell-render-local.sh` grades the renderer against the
payload `shell/examples/draw_json.rs` emits, and the `bundle` job of
`.github/workflows/ci.yml` grades the compile. The first runs on this machine; the second
does not, and the reason is the owner's standing instruction to keep builds off this host,
not a missing dependency: `pkg-config --modversion webkit2gtk-4.1` reads 2.52.6 here and
`/usr/include/webkitgtk-4.1/webkit2/webkit2.h` is present, so a local compile is possible and
is the one this repository declines to run. The config that job reads is graded here by
`tools/check-bundle-config.mjs`, added
after run 49632280172 reached its bundling step and stopped there.

## 6. Where user data lives

The owner's answer: browser users' data is to live automatically in their aevovq3
account, and aevovq3 is being readied. That is a direction, not a dependency this
increment can be graded against, so the two are kept apart here: what the account
publishes today is measured below, and what this increment builds is the part that does
not move while that measurement changes.

What the aevovq3 backend publishes, read in that checkout's `packages/backend/src`,
without writing to it:

- Identity. `POST /auth/exchange` (`routes/auth/Exchange.ts`) takes
  `{token, userId, tier?}`, validates the token against an Aevov auth URL
  (`utils/AevovAuth.ts:65`, 5 s timeout), upserts a local `users` row and mints a
  30-day JWT returned in the body and set as an httpOnly cookie. Tokens whose value
  begins `local-anon:`, `tok-` or `test-` skip validation, which the handler states in
  a comment as trusting local cr8-client tokens. This is the bridge a browser uses:
  the operator's node holds the Aevov identity by the ruling in `PROTOCOLS.md` §6.1,
  and the browser never holds a key of its own.
- The account key is the username. `utils/AevovAuth.ts` states on
  `resolveStorageUserId` that file-index and empress-seed keys are written by
  cr8-client using the Aevov identity, and that for an Exchange user the username is
  that identity, so the uuid is not a storage key.
- Bytes. `routes/files/Upload.ts` (`POST /upload`) returns a presigned URL for a
  direct upload to network storage, with the size and name charged against the
  account's quota; `routes/files/UploadProcess.ts` (`POST /upload/process`) then
  records the object and returns its uuid. So account bytes take three requests — ask,
  put, record — and `GET /user/me` (`routes/user/Me.ts`) reports used quota.
- Not a general store. `routes/empress/ChunkPut.ts` and `ChunkGet.ts` move bytes, but
  `utils/Empress.ts:16` restricts the key to `^(res|sig|nwc)-[a-f0-9]{64}$`, so that
  route carries COD coordinate keys and nothing else. A listing of every `url:` in
  `packages/backend/src/routes` shows no per-user key-value or document route: the
  account-scoped ones are `/upload`, `/upload/process`, `/file/:uuid`, `/files`,
  `/user/me`, `/user/tokens` and `/users/me/profile`.
- Durability is mid-change. `GET /api/empress/ping` on the two local deployments at
  2026-12-15T15:37:40Z answers `storage: "memory"` on `127.0.0.1:24424` and
  `storage: "tiered"` on `127.0.0.1:24425`. The durable tier is landing on one of them
  under another lane, and the other has none, so a browser increment that wrote to
  either today would be writing to a target that moves.

The layout is a separate question from the account, and it is the one this repository
already answers in writing. Before this revision `ARCHITECTURE.md:29` read

> The canvas is backed by **QuantumFS**, the content-addressed chunk store, so a layout
> survives restarts on the storage path it was written to.

Nothing in this repository wrote a layout: `execute_acl` persists the quantum states a
program declared (`crates/nara-engine/src/lib.rs:409-440`), no card or position reached
storage, and QuantumFS has no API for arbitrary bytes.

Three consequences, and they are the plan for this increment:

1. Correct that sentence, which this revision does: it now states that QuantumFS
   persists the quantum states a program declares and that a card layout is not
   persisted, because no code in this repository writes one. The aevovq3 path is then
   recorded as absent rather than implied, which is what section 3 of `ARCHITECTURE.md`
   already does for replication.
2. Build the shell with no remote persistence. The only write to storage in this
   increment is the one `execute_acl` already makes. A layout is one
   `serde_json`-serialisable value and the session keeps nothing else about it, which
   is what a7 grades, so the account store later writes the same value this
   increment reads.
3. Do not add a bytes-chunk API to `quantumfs` for the layout. That crate is graded
   against published storage behaviour — amplitude encoding, compression and BLAKE3
   ids — and changing it inside the shell increment would make a single failure
   ambiguous about which crate caused it. The layout is account data, not a quantum
   state, and the account's file store already accepts arbitrary bytes.

The aevovq3-backed store is therefore its own task, and the contract it will use is
recorded above so that task is a fill-in rather than a redesign: an identity from the
operator's node, an exchange at `/auth/exchange`, and account bytes through the files
route. It waits on the tier question above settling, on a decision about which of the
two local deployments is the one a browser talks to, and on `blockedExtensions` and
quota being read rather than assumed.

## 7. Not in this plan

Cross-device and cross-identity replication (`ARCHITECTURE.md` §3 already records it
as absent). Any signing key in the shell — the ruling in `PROTOCOLS.md` §6.1 leaves
identity with the operator's node. An aevovq3 account store for layouts and user data,
which section 6 records as the next task and which waits on the tier read there. A
bundle build on this machine. And a second renderer: the draw queue is the only source
of painted frames, which is why a1 and a2 grade the queue rather than a screenshot.

Navigation is outside this plan too, and the distinction matters for what the front-end in
`src/` may be said to do. That page runs an ACL program and paints the cards the engine
drew. `shell/src/resolve.rs` turns a `.q` name into bytes and a status through the local
forwarder, and `docs/navigation-plan.md` is the plan that carries the rest. As of
2026-12-18 the bundle has an address bar, a tab strip and a status row in `src/`, and a
document surface that passes resolved bytes to a webview on Lucia's own scheme.
`ARCHITECTURE.md` §2 describes both modes as the shape of the product: Mode B's spatial
canvas is `shell/` plus `src/render/cards.js`, and Mode A's tab strip is `src/render/nav.js`
beside it.
