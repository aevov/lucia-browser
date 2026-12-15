# Browser shell plan: the host that paints the draw queue

Written 2026-12-15 for task #13. No code has been written for it. This document
states what is in the tree, the route recommended and the measurement behind it,
the split that keeps the heavy build off this machine, six acceptance rows each of
which fails when the code it grades is broken, and one decision that is the
owner's.

## 1. What is in the tree

Six library crates and no binary target: `acl-interpreter`, `nara-engine`,
`quantumfs`, `io-uring-layer`, `cod-client`, `qns-client` (root `Cargo.toml:3-10`).
A glob for `main.rs` across the workspace returns nothing, so nothing runs the
engine today except through its tests. There is no front-end anywhere in this
repository: no `src/`, no `src-tauri/`, no HTML, CSS or JS file, and no UI or HTTP
dependency in any manifest or in `Cargo.lock`. `README.md:73` and `ARCHITECTURE.md:50`
already record that.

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
and `README.md:35` already names this route. And the host's Dioxus GUI is a
different product against a different backend, so reusing its stack would couple
two releases for no reduction in system dependencies: Dioxus desktop on Linux links
the same webkit2gtk that Tauri links.

The cost is stated rather than hidden: a Tauri bundle is the heaviest thing this
repository will compile, and it is the reason section 3 splits the crate. No part of
it is built on the system partition.

## 3. The split that keeps local verification cheap

Two crates, not one:

1. `crates/browser-shell` — a library with no Tauri, webview or HTTP-stack
   dependency. It holds the session: the draw-queue cursor, the card layout math,
   the ACL run, and name resolution over the two loopback paths. Every rule in it is
   headless-testable, so `cargo test -p browser-shell` runs on this machine against
   the drive and covers the shell's logic without a window.
2. `src-tauri/` — a binary that depends on that library and does nothing but expose
   it as commands and load the front-end in `src/`. It is compiled by CI, where the
   runner installs `libwebkit2gtk-4.1-dev`.

The dependency boundary is graded, not assumed: acceptance row a5 fails if a Tauri
type reaches `crates/browser-shell`, which is the one edit that would make the
heavy build a local one.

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
  `tools/parity-local.sh` uses.
- a5 — `cargo tree -p browser-shell` contains no `tauri`, `wry` or `webkit` entry.
  Fails when the split in section 3 is undone.
- a6 — the bundle compiles in CI, and the front-end's card renderer is graded by a
  Node test over the JSON that the Rust command emits, using the same `DrawCommand`
  values a1 reads. Fails when the renderer and the command disagree about a field.

## 6. The one decision

`ARCHITECTURE.md:29` states that the canvas is backed by QuantumFS "so a layout
survives restarts on the storage path it was written to". Nothing in this repository
writes a layout: `execute_acl` persists declared quantum states (`:409-440`) and no
card or position reaches storage, and QuantumFS has no API for arbitrary bytes.

Either:

- (a) correct that sentence — the layout lives in the session and in the front-end,
  and QuantumFS backs state, not layout. One doc edit, no code, and the claim stops
  running ahead of the tests; or
- (b) add a bytes-chunk API to `quantumfs` and persist layouts as chunks. That is a
  change to a crate whose tests grade amplitude encoding, compression and BLAKE3
  ids, so it carries its own fixtures and its own mutation rows.

Recommendation: (a) now, and (b) as a separate task with its own acceptance rows.
The reason is scope, not difficulty: (b) touches a crate that is graded against
published storage behaviour, and mixing it into the shell increment would make a
single failure ambiguous about which crate caused it.

## 7. Not in this plan

Cross-device and cross-identity replication (`ARCHITECTURE.md` §3 already records it
as absent). Any signing key in the shell — the ruling in `PROTOCOLS.md` §6.1 leaves
identity with the operator's node. A bundle build on this machine. And a second
renderer: the draw queue is the only source of painted frames, which is why a1 and
a2 grade the queue rather than a screenshot.
