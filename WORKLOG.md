# Lucia worklog

One row per session task, stamped in UTC. The rows record what was changed, the
command that verified it, and what is still absent. Capability claims that the
code does not support belong here rather than in the README.

## 2026-12-15 — engine, CI and COD integration pass

| Task | Change | Verification read |
| --- | --- | --- |
| #1 Make the repository buildable | Root `Cargo.toml` workspace over five crates with `resolver = "2"`; `crates/io-uring-layer` split out; `Cargo.lock` committed; `NaraRuntime::execute_acl` now parses with `try_parse` and persists the states the AST declares (`collect_superpositions`, `persistable_state`) instead of filtering live variables, so a measured target still stores its pre-measurement state; `ExecutionRecord.states_persisted` added; `MAX_QUBITS` drift guard between `acl-interpreter` and `quantumfs` | `cargo test --workspace --locked` from a clean checkout: 70 passed, 0 failed (acl-interpreter 14, cod-client 25, io-uring-layer 4, nara-engine 20, quantumfs 7); `cargo test -p nara-engine --locked`: 20 passed |
| #2 CI and `package.json` | `.github/workflows/ci.yml` (fmt, `clippy -D warnings`, release build, five-entry feature matrix, licensing job); `package.json` scripts `fmt`, `fmt:check`, `lint`, `test`, `test:cod`, `test:engine`, `test:licensing`, `check`; the false `"main": "index.js"` removed and `"private": true` set | `npm run fmt:check` rc 0, `npm run lint` rc 0, `npm test` rc 0 (70 tests), `npm run test:licensing` rc 0 |
| #3 `cod-client` crate | COD v4 coordinate (`fnv1a32`, `fmix32`, `hrw`, `slot_count`, `owner_order`, `resolve`), registry parse plus validation, sha256 digest pin, `gateway` feature behind a loopback-only fetch | `cargo test -p cod-client --locked`: 25 passed; `--features gateway`: 35 passed |
| #4 Cross-language parity read | `crates/cod-client/examples/coordinate-probe.rs`, `crates/cod-client/testdata/coordinate-vectors.json`, `tools/parity-js.mjs`, `tools/parity-local.sh` | `sh tools/parity-local.sh`: 153 rows agree; five mutants move 58–270 rows; identity sweep harvested 102 production row fields and printed 0 of them |
| #5 QuantumFS claim audit | Module doc now states what the layer does not do; `ErrorCorrectionLevel`, `CompressionType::Zstd`, `CompressionType::MPS`, `ChunkMetadata.{error_correction, replica_nodes, parent_hash}` and the unused `states/` directory deleted; `MAX_QUBITS = 20` with `QuantumState::try_new`; `from_bytes` rejects a width above the bound and an amplitude count that disagrees with it; tests moved to unique directories under `std::env::temp_dir()`; FFI handles gated behind `feature = "ffi"` | `cargo test -p quantumfs --locked --features io_uring,ffi`: 8 passed; `--features io_uring` row also green; no `/tmp/quantumfs_test` left behind |
| #6 Protocol and setup documentation | `PROTOCOLS.md` section 5 (COD coordinate, address contents, degraded keying, registry verification, parity read); `ARCHITECTURE.md` protocol stack plus a path table marking `src/` and `src-tauri/` absent; `README.md` setup section replaced with the commands that exist; `CONTRIBUTING.md` gate list corrected | Prose re-read against `crates/cod-client/src/lib.rs:184-231` and `:247` for the validation and degraded claims; anchor in `README.md` and `ARCHITECTURE.md` matches the `PROTOCOLS.md` heading |
| #7 This log | `WORKLOG.md` added | Rows map to the session task list; each verification read was run in this session |

## 2026-12-15 — QNS record layer (task #8)

| Task | Change | Verification read |
| --- | --- | --- |
| #8 `qns-client` crate | New GPL crate at `crates/qns-client`: `layout.rs` carries the v1 and v2 field tables as data, with `header_len`, `max_bytes` and `signed_max` summed from the table by `derive`; `codec.rs` decodes either layout and picks it from the version byte (`decode_any`); `field.rs`/`curve.rs` are secp256k1 over the p = 2^256 − 2^32 − 977 fold, with Jacobian doubling at `8C` and an addition law whose `z3` is `z1·z2·H`; `schnorr.rs` exposes BIP-340 verification only — the crate holds no signing key, the owner ruling of 2026-12-14 below; `trust.rs` grades a fetched page through the 18 states in the reference verifier's order; `proxy.rs` builds the absolute-form request the `127.0.0.1:47833` forwarder takes and reads its answer with a 32 MiB bound. Two defects found while grading this crate against `qns-native`: `codec::check_match` compared the length field's ceiling instead of its own value, which refused every `ipv4` and `cip` record, and `curve::add` returned `2·z1·z2·H` for a span written for `z1·z2·H`, which scaled every multiplied point by 1/4 in x and 1/8 in y | `cargo test -p qns-client --locked`: 38 passed, 0 failed, plus 1 doctest; `bip340_vector_0_verifies_and_the_signer_reproduces_it` reproduces BIP-340 vector 0 byte for byte; `derived_sizes_reproduce_the_schemas_numbers` asserts (17, 4240, 144) and (49, 4272, 176) and that each body ceiling restates its length field's `max`; `each_mutant_trips_the_rule_it_was_cut_for` runs 17 header/body edits over both layouts and compares the printed `ERR` line; restoring the old `z3` line turns 12 of the 38 rows red, read from `/mnt/cr8os-data/target/lucia-qns-mutant` and reverted by `sha256sum -c` |
| #2 follow-up | `package.json` gained `test:qns` and the `check` script now runs it; `crates/qns-client` added to the workspace members | `cargo fmt --all --check` rc 0; `cargo clippy --workspace --all-targets --locked -- -D warnings` rc 0; `cargo test --workspace --locked` 109 passed, 0 failed (acl-interpreter 14, cod-client 25, io-uring-layer 4, nara-engine 20, qns-client 38, quantumfs 7, 1 doctest); `sh tools/check-licensing.sh` PASS over 6 crates; `sh tools/check-licensing-mutants.sh` 7 of 7 rows fire |
| #10 QNS parity instrument | `crates/qns-client/examples/record-probe.rs` prints one tab-separated line per command (`layout`, `decode <path> [table]`, `span`, `verify <path> <pubkey-hex>`) and decides nothing itself; `tools/qns-parity.mjs` supplies the expectations from `specs/qns/fixtures*/manifest.json` and derives the signed-span ceiling from the schema field table rather than reading a recorded number; `tools/qns-mutate.mjs` holds the eight Rust-side rule breaks; `tools/qns-parity-local.sh` builds the probe, runs the control, then copies the crate to scratch and rebuilds it per mutant; `tools/qns-live-read.sh` reads the running node. `decode` takes a table argument because `decode_any` reports the first candidate's rule for bytes no layout accepts, so a v2 mutant prints a v1 rule; the table selection the argument skips is still graded by every `span` row, which goes through `decode_any` and prints the layout name. | `sh tools/qns-parity-local.sh` (TMPDIR on `/dev/sda1`): PASS, control 87 of 87 rows agree, and the eight mutants move 4, 4, 17, 4, 19, 55, 2 and 2 rows, each with the same 87-row set graded; `sh tools/qns-live-read.sh`: 9 of 10 cells pass, 28 published records inside the v1 ceilings (span 144, total 4240) with `bytes − span = 64` on every one, `proxy_not_absolute_form` on origin-form, status 200 with `x-cr8-proxy: forwarded` and `x-cr8-site` on a published name. The failing cell is `cache-control: no-store` on `/qns/records`: the node binary here is `~/.local/bin/cr8-client` dated 2026-12-03 and that header entered `cr8-client-rs/src/qns_records.rs` in `fbc6f4f8` on 2026-12-04, so the deployment predates the contract. |
| #11 QNS documentation | `PROTOCOLS.md` gained §6 (record layout as table data, the BIP-340 rule names, §6.1 the no-signing-key ruling with both consequences, §6.2 the two instruments and their reads); `README.md` maintainer-only check section names both scripts; `CONTRIBUTING.md` step 3 asks for them on a QNS change and lists `test:qns`; this worklog's item 7 now states what is left on the QNS path | `grep -c` finds §6 and both subsections in `PROTOCOLS.md`; every new table row carries 4 pipes (3 cells); `sh tools/check-licensing.sh` PASS after the prose change; the commands in §6.2 are the ones this run executed, with the row counts quoted from its own output |
| #12 frame table and encoder (first increment of task #12) | `crates/qns-client/src/layout.rs` gained `FRAME_V2`, the table for `specs/htq/frame.v2.json` — 11 header fields and 4 bodies, `content_type` under printable ASCII, `id` under lowercase hex, `sign_tag` empty and `signature_len` 0 because the schema states no digest domain — plus `Charset::Mime`, `Charset::HexLower`, `COMPRESSIONS`, `LAYOUTS`, `Layout::by_name` and `Layout::is_signed`; `codec::encode` and `codec::encode_vec` write either shape, deriving every length field from the body it measures and refusing a body over its ceiling rather than truncating it; `examples/record-probe.rs` gained `roundtrip <path> <table>` and an optional table on `span` and `verify`, and zeroes each length field before the write so the row grades the derivation; `tools/qns-parity.mjs` reads `specs/htq/fixtures` as a third set and compares 17 encoder rows and 2 `unsigned_table` rows beside the existing decode and verdict rows; `tools/qns-mutate.mjs` gained `encode-no-derived-lengths`, and `charset-not-applied` was re-pointed at the rewritten `check_charset`; `src/tests.rs` gained six tests over the derived sizes, the four manifest cases, 14 single-edit rule refusals and the encoder's own refusals. One defect fixed on the way: `encode` called `check_match` with 3 of its 4 arguments, so every length-vs-discriminator agreement was compared against the field's ceiling instead of its value | `sh tools/qns-parity-local.sh` with `TMPDIR` and `CARGO_TARGET_DIR` on `/dev/sda1`: PASS — control 126 of 126 rows agree, and the nine mutants move 3, 4, 4, 4, 4, 17, 17, 25 and 61 rows each against the same graded total; of those, `encode-no-derived-lengths` moves 5 rows named `encode:frame:*` and `charset-not-applied` moves 2 (`decode:frame:mutant-id-bad-charset.bin`, `decode:frame:mutant-content_type-bad-charset.bin`), so the frame set is graded rather than merely present; `cargo test -p qns-client --locked`: 44 passed, 0 failed, plus 1 doctest; `cargo fmt --all --check` rc 0, `cargo clippy --workspace --all-targets --locked --offline -- -D warnings` rc 0, `cargo test --workspace --locked --offline` rc 0 (acl-interpreter 14, cod-client 25, io-uring-layer 4, nara-engine 20, qns-client 44, quantumfs 7, 1 doctest), `sh tools/check-licensing.sh` PASS over 6 crates, `sh tools/check-licensing-mutants.sh` 7 of 7 rows fire |
| #12 query path and a signed resolution (second increment of task #12) | `crates/qns-client/src/query.rs` is new. `qik` and `qik_hex` derive the mesh's key identifier as the plain SHA-256 of the 32-byte x-only public key; `build_frame`, `build_query` and `build_answer` write an `httq_frame_v2` from a `Frame` through `codec::encode`; `decode_frame` reads one back; `frame_branch` and `tag_agrees_with_frame` compare a node's `x-cr8-qns` header with the branch its body takes; `interpret` and `resolve_at` return a `Resolution` of `answer`, `refused`, `invalid`, `untrusted`, `malformed` or `transport`. `trust::verify_record_bytes` now reads the signature before the name and before the clock, matching the order at `qns-native/src/query.rs:310-326`, and a refusal of a claim the record itself made carries the span and digest it was graded on (new `RecordVerdict::claim`), so a forgery is reported `untrusted` rather than argued with as `expired`. `examples/record-probe.rs` gained `qik <pubkey-hex>`, `queryframe <name> <now>`, `query <path> <pubkey-hex> <now> <name>` and `answer <path> <pubkey-hex> <now> <name>`; the last one is the querier over bytes this crate did not write, and every row echoes the name it asked for so two rows over one file cannot collide. `tools/qns-parity.mjs` reads each record's `ttl`, `timestamp`, `name`, `target`, `owner` and `pq_bind` from the manifest's recorded span at the widths `record.v1.json` and `record.v2.json` state, and emits 120 clock rows (five clocks for each of 12 writable records under each of 2 keys), 24 rows that ask for a different name, 3 `qik` rows against the manifest's recorded identifiers and 15 `answer` rows over the frame fixtures. `tools/qns-mutate.mjs` gained `expiry-window-open`, `clock-slack-zero`, `queried-name-ignored`, `target-kind-always-required` and `qik-is-a-tagged-hash`. `src/tests.rs` gained twelve tests over the frame, the precedence, the lifetime boundary second, an independently computed QIK literal, the rotation to a second pinned key and the header disagreement. `tools/qns-parity-local.sh` takes the differing row from `sed` instead of `grep`, because `grep` printed "binary file matches" for the frame fixture whose `content_type` body is not valid UTF-8 and left that mutant's row unnamed, and one probe defect fixed on the way: the wrong-key error line printed a `QUERY` tag on an `ANSWER` row, so the row's tag now comes from the command that asked for it. | `sh tools/qns-parity-local.sh` with `TMPDIR` and `CARGO_TARGET_DIR` on `/dev/sda1`: PASS — control 288 of 288 rows agree, and the fourteen mutants move 28, 28, 41, 28, 49, 181, 4, 6, 161, 4, 4, 4, 24 and 3 rows each against the same graded total, every one naming its first differing row. The four breaks in the record-claim order name `query:station-a.bin:A:expired`, `query:station-a.bin:A:within-slack`, `query:station-a.bin:A:wrong-name` and `query:station-a.bin:A:fresh`, and the QIK break names `qik:A`, so the query path is graded rather than merely present. `cargo test -p qns-client --locked --offline`: 56 passed, 0 failed, plus 1 doctest. `sh tools/qns-live-read.sh`: 11 of 12 cells pass — this crate's QIK of the advertised `key.pubkey` equals the `key.qik` the same advertisement publishes, and `POST /qns/query` answers 401 from the `cr8-peer-v1` gate, which the cell reports as the transport finding §6.1's third consequence states rather than as a refusal of this crate's frame; the failing cell is still the 2026-12-03 node binary missing `cache-control: no-store`. Nothing was written into the private checkout and no site name was printed. |

## Licensing and gate work in the same pass

| Change | Verification read |
| --- | --- |
| `crates/*/LICENSE` added to all five crates with the canonical GPL-3 text; the README link to `crates/nara-engine/LICENSE` resolves | `sha256sum` of each: `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986` |
| `// SPDX-License-Identifier: GPL-3.0-only` and `// SPDX-FileCopyrightText: 2026 WPWakanda LLC` at the top of all seven Rust sources plus the new example | `tools/check-licensing.sh` walks `src`, `examples` and `tests` per crate |
| `description`, `license`, `repository` added to `acl-interpreter`, `nara-engine`, `quantumfs` manifests | `sh tools/check-licensing.sh`: 5 crate rows plus the outside-`crates` row, PASS |
| `tools/check-licensing.sh` and `tools/check-licensing-mutants.sh` | `sh tools/check-licensing-mutants.sh`: 7 of 7 rows fire (license line removed, license text modified, license file deleted, header stripped in `src`, header stripped in `examples`, GPL declared outside `crates`, plus the unmutated control) |

## I/O path evidence

`crates/io-uring-layer` prints its own verdict. When the kernel grants a ring, the
test writes `ring-path row: a ring was acquired, the submission path ran`; when the
kernel or a seccomp policy refuses `io_uring_setup`, it writes
`SKIP ring-path row: ...` and the run stays green.

| Read | Result |
| --- | --- |
| `cargo test -p io-uring-layer --locked --features io_uring -- --nocapture` on this host | 5 passed, and the ring line printed, so the submission path rather than the `spawn_blocking` fallback was exercised here |
| CI matrix entry `io-uring` | same command, with `--nocapture` so the line reaches `test-output.log`; the `io_uring path` summary step greps it, so a green-but-skipped runner is distinguishable from a ring read |

## What is not implemented

Recorded here so the README and ARCHITECTURE can stay shorter than the truth.

1. QuantumFS stores and reads chunks. It does not replicate, erasure-code, or
   correct errors, and it distributes nothing across the mesh. A chunk exists at
   the path it was written to. Compression is LZ4 only; the Zstd and MPS variants
   were removed rather than left aliasing to LZ4.
2. The ACL builtins `anyon_compress` and `ARS_4_0_sync` return fixed strings
   (`compressed_state`, `sync_lock_active`) at `crates/acl-interpreter/src/lib.rs:879-880`.
   They exist so programs using those names parse and evaluate. The anyonic
   locking mechanism is not implemented in this repository.
   `crates/acl-interpreter/src/lib.rs:1096-1106` pins that they are placeholders.
3. `Value::NeuralOutput` carries a fixed activation vector `[0.8, 0.6, 0.9, 0.7]`
   (`crates/acl-interpreter/src/lib.rs:836-839`). No inference runs in this crate.
4. Re-read 2026-12-19: the sentence this item carried since 2026-12-15 is withdrawn, because the
   tree contradicts it. The shell exists — `src/`, `src-tauri/` and `shell/` are all in the tree —
   and the engine's draw queue reaches the window through them. `Session::new` takes the queue handle
   from `NaraRuntime::get_draw_queue` at `shell/src/session.rs:16`, `Session::draw_since` returns the
   commands past a reader's cursor at `shell/src/session.rs:31`, the `draw_payload` command reads it
   at `src-tauri/src/main.rs:212` and registers at `src-tauri/src/main.rs:373`, and `src/main.js:55`
   paints that payload into the element `src/index.html:88` declares. What is still true of the queue
   is that nothing drains it: `get_draw_queue` hands the handle out by value and the engine only
   appends, so the cursor is the reader's only state and the second read of one run returns no
   commands (`shell/src/session.rs:25-36`).
5. Lucia verifies QNS signatures and never makes one. `qns-client` exposes
   `schnorr::verify_schnorr` and `schnorr::verify_record_span`; the BIP-340 signer
   its tests use is a test helper at `crates/qns-client/src/tests.rs:243`, not a
   library export. The owner decision of 2026-12-14 is that the peer identity comes
   from `cr8-client` over loopback, so Lucia holds no signing key and a `.q` name
   resolves only where `cr8-client` is running. `crates/cod-client/src/gateway.rs`
   is loopback-only for the same reason.
6. The conductor row set is not vendored. `tools/parity-local.sh` reads it from a
   private checkout through `CR8OS_PATH` and therefore runs on a maintainer host,
   not in CI.
7. Blocked on the owner: publishing `qns-native` and the schemas under `specs/qns`
   and `specs/htq`, which are not in this repository. The three layouts exist as a table in
   `crates/qns-client/src/layout.rs`, and `tools/qns-parity-local.sh` compares
   those tables against the schema-generated fixture expectations, but it reads
   both directories from the private checkout, so the comparison runs on a
   maintainer host and nothing in CI grades a table against a published schema.
   The query path exists now: `crates/qns-client/src/query.rs` builds the frame,
   reads an answer's frame, derives the `qik` a node identifies a key by, and
   grades the record inside against a pinned key (`PROTOCOLS.md` §6). What is
   absent on this path is a peer identity. The node's `POST /qns/query` sits behind
   the `cr8-peer-v1` signature gate and answers 401 to an unsigned frame, and Lucia
   holds no key by the owner's ruling, so a signed resolution over the mesh's own
   query protocol needs a peer key the operator supplies. Until then the browser's
   route to a name is the forwarder on `127.0.0.1:47833`, which
   `tools/qns-live-read.sh` reads on this host.

## 2026-12-15 — browser shell (task #13)

| Change | Verification read |
| --- | --- |
| `shell/` is a new MIT workspace member, package `browser-shell`, placed outside `crates/` because `LICENSE` §1 puts the browser shell under MIT and §2 puts the orchestration backplane under GPL-3.0 inside `crates/`. `shell/src/session.rs` holds `Session::run_acl` and `Session::draw_since(&mut cursor)`, which reads the engine's append-only draw queue from the cursor's length and advances the cursor; `nara-engine` is unchanged. `shell/src/layout.rs` holds `place`, `Placement`, `LayoutError` and `EXTENT`, refusing a coordinate outside the extent, a colour channel or a resonance outside 0.0 to 1.0, and an empty id, rather than clamping any of them — a clamped position would put two cards on one coordinate and the run would report a layout it never drew. The five-op test drives the engine with one op of each kind and reads the colours and rows the engine emits, so no colour is a number written in this crate. `shell/LICENSE` carries the MIT text and `CONTRIBUTING.md` names the directory in the boundary list | `cargo test --workspace --locked` with `CARGO_TARGET_DIR` on `/dev/sda1`: 136 passed, 0 failed across the seven library targets and their doc tests; `cargo test -p browser-shell --locked`: 9 passed, 0 failed; `cargo fmt --all --check` rc 0; `cargo clippy --workspace --all-targets --locked -- -D warnings` rc 0; `cargo tree -p browser-shell` 79 lines with 0 matching `tauri`, `wry` or `webkit` |
| `tools/shell-mutants.sh` grades the three refusal rows. It copies the workspace once under a scratch directory, applies one rule break per mutant to that copy, restores `shell/src` from a digest read of the real tree between mutants, and requires each named row to fail and no other row to fail. It does not honour an external `CARGO_TARGET_DIR`: measured 2026-12-15, a target directory left behind by a previous run relinked that run's last mutant into the next run's control, which then reported three failing rows on an unmutated copy | `sh tools/shell-mutants.sh` with `TMPDIR` on `/dev/sda1`: PASS — control 9 of 9, `clamp-coordinate` moves 2 rows, `cursor-does-not-advance` moves 2, `placement-drops-colour` moves 3, each named. Re-run with `CARGO_TARGET_DIR` pointed at the stale directory: the same PASS, which is the read that shows the script ignores it |
| `ARCHITECTURE.md:29` no longer claims a canvas layout survives restarts on QuantumFS. It states that QuantumFS persists the quantum states a program declares and that no code in this repository writes a layout, with a link to `docs/browser-shell-plan.md` section 6 | `grep -c 'survives restarts' ARCHITECTURE.md` reads 0 after the edit |
| `docs/browser-shell-plan.md` section 6 rewritten around the owner's answer that browser users' data lives in their aevovq3 account, section 3 re-placed from `crates/browser-shell` to `shell/` for the licensing reason above, acceptance row a7 added for the layout round trip, and the header paragraph rewritten to stop claiming no code has been written: it now names `shell/` as landed with a1, a2, a5 and a7 graded and a3, a4 and a6 absent, and marks section 1 as the read taken before the shell landed. The aevovq3 surface is recorded as measured: `POST /auth/exchange` mints a 30-day session from an Aevov token, account bytes take three requests through the presigned upload path, `empress/chunk/:key` is restricted to COD coordinate keys, and no per-user key-value route exists | `sh tools/check-licensing.sh`: PASS over 6 crates, with no manifest outside `crates/` declaring GPL. The header claim is corrected by the same edit that lands the code, so `grep -c 'No code has been written' docs/browser-shell-plan.md` reads 0 in the committed tree |

What this increment does not do, against the plan's seven rows: a3 (a `.q` name
through the forwarder) and a4 (a COD key through a digest-pinned registry) are not
implemented, so `shell/` resolves nothing yet; a6 needs `src-tauri/` and `src/`,
which are not in the tree. a1, a2, a5 and a7 are graded above.

## 2026-12-15 — the forwarder path in the shell (task #13, acceptance row a3)

| Change | Verification read |
| --- | --- |
| `shell/src/resolve.rs` adds `Resolver` and `Outcome`, and `shell/Cargo.toml` gains `qns-client` as a dependency. `Resolver::fetch` returns `Outcome::Answered` with the bytes, the status, the forwarder's own action and `qns-client`'s grade of those bytes, or `Outcome::Transport` with the finding's name and no grade, because there were no bytes to grade. `Outcome::trust_state` returns `None` for a transport finding, so a panel cannot print a trust state for a name the mesh never answered. The resolver adds no rule of its own: the scheme gate, the single-label name rule, the absolute-form request line, the error names, the digest header and the action header are all read from `qns_client`. Five rows grade it against a listener on an ephemeral loopback port that counts the connections it accepted, so a refused address is shown to cost no connection rather than inferred from a missing response | `cargo test -p browser-shell --locked`: 14 passed, 0 failed, the five new rows named `resolve::tests::*`; `cargo test --workspace --locked` rc 0 with 14 result lines, 141 passed, 0 failed; `cargo clippy --workspace --all-targets --locked -- -D warnings` rc 0 after the verdict was boxed, which that lint required at 352 bytes for the enum; `cargo tree -p browser-shell` 93 lines with 0 matching `tauri`, `wry` or `webkit`, so row a5 still holds with the new dependency in it |
| `tools/shell-mutants.sh` no longer pins the number of tests the control must pass. It derives it from the sources as the count of test attributes under `shell/src`, in both the plain and the `tokio::test` form, and the restore check now reads its file list from the directory rather than naming three files, so a module added later is covered without an edit here. Two mutants were added for a3: `transport-becomes-answer`, which grades an empty response as though a forwarder had answered it, and `proxy-action-lost`, which drops the action header | `sh tools/shell-mutants.sh` with `TMPDIR` on `/dev/sda1`: PASS, control 14 of 14, `clamp-coordinate` 2 rows, `cursor-does-not-advance` 2, `placement-drops-colour` 3, `transport-becomes-answer` 2, `proxy-action-lost` 1, each named. The derived bar was measured two-sided: the real run reads 14 of 14, and feeding the run's own result-line grammar a 13-passed report through the script's `sed` reads 13 against 14 attributes, so the control branch fires for a test that stops running |
| `crates/qns-client/src/proxy.rs:11-13` claimed a typed `httq://` or `httqs://` address is refused with `proxy_scheme_unsupported`, while `fetch` at `:230-235` accepts all three schemes and the crate's own test at `tests.rs:2129-2134` proves `httq` passes the scheme gate by expecting `proxy_name_refused` for it. The comment now states the three accepted schemes and names `https` and `ftp` as the refused ones | `cargo test -p qns-client --locked`: 56 passed, 0 failed, 1 doc test passed. The corrected claim is graded by the shell's own row, which fetches `httqs://station.q/index` and reads the request line the listener recorded as `GET http://station.q/index HTTP/1.1` |
| `PROTOCOLS.md` gains section 6.3, which records the answer-or-transport split, where each expected value in the five rows comes from, and why the resolver is not a method on `Session`. `shell/LICENSE` and `shell/src/lib.rs` now state that a binary linking `browser-shell` and `qns-client` is distributed under GPL-3.0, and that the MIT text covers this directory's own source. `docs/browser-shell-plan.md` moves a3 from absent to graded | `sh tools/check-licensing.sh`: PASS over 6 crates, with `shell/Cargo.toml` still declaring MIT and no manifest outside `crates/` declaring GPL. `grep -c '### 6.3 The shell' PROTOCOLS.md` reads 1 |

What this increment does not do: a4 (a COD key through a digest-pinned registry) and
a6 (`src-tauri/` plus `src/`, the CI bundle build and the renderer test) are still
absent, and the resolver has not been pointed at a running forwarder on this host —
`tools/qns-live-read.sh` is the read that does that, and it needs the node's gateway
on `127.0.0.1:47832`.

## 2026-12-15 — the COD path in the shell (task #13, acceptance row a4)

| Change | Verification read |
| --- | --- |
| `shell/src/cod.rs` adds `resolve_conductor` and `CodOutcome`, and `shell/Cargo.toml` gains `cod-client` with its `gateway` feature. The module reads a registry a loopback gateway holds under a digest the caller carries and resolves a share key to the URL the registry puts that conductor behind. Two rules are the shell's rather than the crate's: `fetch_registry` accepts no pin at all and the entry point takes one with no argument that omits it, and a key the coordinate homes on no conductor returns `CodOutcome::Unhomed` rather than the first row in the document, because a caller that fell back would send the read to a conductor the mesh marked down in `kvDegraded`. `cod-client` owns every validation rule and the loopback refusal, so nothing is restated. Six rows grade the path against a registry served on an ephemeral loopback port, with their inputs read at test time from `crates/cod-client/testdata/coordinate-vectors.json`, the file `tools/parity-local.sh` grades | `cargo test -p browser-shell --locked`: 20 passed, 0 failed, the six new rows named `cod::tests::*`. `cargo test --workspace --locked` rc 0 with 14 result lines, 157 passed, 0 failed; the 16 rows above the previous read's 141 are the six new shell rows plus 10 in `cod-client`, whose `gateway.rs` test module was previously compiled out because no build in the workspace enabled the feature — `cod-client` now reads 35 rather than 25, which is its 25 plus those 10. `cargo fmt --all --check` rc 0; `cargo clippy --workspace --all-targets --locked -- -D warnings` rc 0; `cargo tree -p browser-shell --locked` 98 lines with 0 matching `tauri`, `wry` or `webkit`, so row a5 still holds; `sh tools/check-licensing.sh` PASS over 6 crates |
| The vectors file's `cip` values are coordinate inputs, not registry addresses, and that was measured rather than assumed: `Registry::from_json` enforces `^cip-[a-z0-9]+$` and `cip-parity-a` carries a hyphen inside the suffix, so every document built from the file's rows verbatim was refused with `BadCip` on the first row before any key resolved. The documents under test therefore carry each file `cip` with the characters the grammar refuses removed from the suffix, and the row `a_document_using_the_file_cips_verbatim_is_refused_for_the_cip_grammar` serves the file's cips verbatim, requires the refusal to name `cip-parity-a`, and reads the same rows with grammar-satisfying cips as its control so the substitution is shown to be required rather than cosmetic. The home each key resolves to is computed independently of `Registry::resolve`, from `cod_client::hrw` and `slot_count` over the file's rows and all eight of its keys with ties broken on `cip` ascending, so a path returning the first row would disagree with it | The four rows that failed on the first run are the four named here plus the two that read a resolved home; all six pass after the substitution. `PROTOCOLS.md` §5.6 records the finding and the substitution, and states that the coordinate's score table is §5.5's read and not this one |
| `tools/shell-mutants.sh` gained two mutants for a4: `home-is-the-first-row`, which answers with `reg.conductors.first()` instead of the row the coordinate names, and `pin-ignored`, which reads the registry with the pin dropped. Its derived control count now reads 20 | `sh tools/shell-mutants.sh` with `TMPDIR` on `/dev/sda1`: PASS — control 20 of 20, `clamp-coordinate` 2 rows, `cursor-does-not-advance` 2, `placement-drops-colour` 3, `transport-becomes-answer` 2, `proxy-action-lost` 1, `home-is-the-first-row` 2, `pin-ignored` 1, each named and no other row failing |
| `PROTOCOLS.md` gains §5.6, which records the two added rules, the cip-grammar finding and the independent home read. `shell/src/lib.rs`, `shell/LICENSE` and `shell/Cargo.toml`'s description now name two GPL dependencies rather than one, since `cod-client` is GPL-3.0-only like `qns-client`. `docs/browser-shell-plan.md` moves a4 from absent to graded and leaves a6 as the one row not implemented | `grep -c '### 5.6 The shell' PROTOCOLS.md` reads 1; `grep -c 'Rows a4 and a6 are not implemented' docs/browser-shell-plan.md` reads 0; `sh tools/check-licensing.sh` PASS with `shell/Cargo.toml` still declaring MIT |

What this increment does not do: a6 (`src-tauri/` plus `src/`, the CI bundle build and
the renderer test) is the only plan row left. The COD path has not been pointed at a
running gateway on this host, and it cannot be yet: the registry a community build
reads comes from the operator's gateway with a digest recorded at release, and no
digest exists because the row set is not published (§5.4 of `PROTOCOLS.md`). The
conductor URL this path returns is also not fetched — `cod-client` reads the registry
and nothing else, which `docs/browser-shell-plan.md` section 1 already records.

## 2026-12-15 — the bundle and the front-end (task #13, acceptance row a6)

| Change | Verification read |
| --- | --- |
| `shell/src/wire.rs` adds `DrawPayload`, `placements` and `payload`: the wire form of a card is decided there, and a command the canvas refuses aborts the batch rather than being left out of it, because a front-end handed four of five cards would paint a layout the engine never drew. `extent` travels beside the cards so the projection in the renderer is not a second copy of `EXTENT`. `shell/src/session.rs` and `shell/src/layout.rs` moved `THREE_OPS`, `FIVE_OPS` and the session builder to module level so the new module reads the same program a1 reads instead of a second one that could drift. `shell/examples/draw_json.rs` runs that program and writes the payload to stdout with no line terminator, and the card and byte counts to stderr, so stdout is the byte-for-byte artifact the renderer is graded against | `cargo test -p browser-shell --locked`: 25 passed, 0 failed, the five new rows named `wire::tests::*`. `cargo test --workspace --locked` rc 0: 162 passed, 0 failed over 14 result lines. `cargo fmt --all --check` rc 0, `cargo clippy --workspace --all-targets --locked -- -D warnings` rc 0, both with `CARGO_TARGET_DIR=/mnt/cr8os-data/target/lucia-ws` |
| `src/` is the front-end: `index.html` (program bar, status line, canvas, footer rule), `styles.css`, `main.js` (calls `invoke("run_acl")` and `invoke("draw_payload")` and reads no card field name), and `src/render/cards.js` (`FIELDS`, `position`, `color`, `cardSpec`, `specs`, `paint`). The renderer validates nothing, since `layout::place` already refused the coordinate, the channel and the id, and a second check would be a second mechanism for one property. Root `package.json` gained `"type": "module"` so Node imports the renderer with no bundler and no `node_modules` | `sh tools/shell-render-local.sh` cell 1 reads the two links of the chain, `index.html` naming `./main.js` and `main.js` naming `./render/cards.js`. No window was opened on this machine, so the stylesheet is not graded by a row: the projection and the colour mapping in `cards.js` are, on rows 5 to 7 |
| `tools/shell-render-test.mjs` is the grader. Eight rows, the two name tables written on the Node side rather than read from Rust (that is what makes a rename on either side fail), and each row requiring its own payload name to be present and finite before it compares. The last part was a defect found by running it: the first version's behavioural rows compared the renderer's output against `entry.resonance` read by the same name, so after the crate break both sides were `undefined`, agreed, and the row stayed green. `println!` in the example also left the byte-count row one byte short, which is why stdout has no terminator | `node --check` rc 0; the control run below reads 8 rows, 0 failing |
| `tools/shell-render-local.sh` is the gate: the chain grep, the binary grep with the renderer's own count as its nonzero control, the control run, four renderer breaks and one crate break. `src-tauri/src/main.rs` returns `browser_shell::payload`'s string and names none of its fields, which the second cell counts rather than trusts | `sh tools/shell-render-local.sh` with `TMPDIR=/mnt/cr8os-data/tmp`: PASS — control 8 rows green; `reads-a-renamed-resonance` 1 row, `scales-a-colour-channel` 1, `projects-one-axis-twice` 1, `paints-a-missing-colour` 1, `renames-a-serialised-field` 2 (`every_card_carries_the_five_names_the_renderer_reads` and `the_resonance_reaches_the_stylesheet_as_a_number`), each named and no other row failing. The binary grep reads 0 matching lines in `src-tauri/src` against 16 in the renderer |
| `src-tauri/` is the bundle: its own cargo workspace, `main.rs` with `run_acl` and `draw_payload` over a `tokio::sync::Mutex<Shell>`, `tauri.conf.json` with `frontendDist: ../src`, four generated PNG icons from `tools/make-icon.mjs` (554, 1503, 3077 and 6692 bytes), `capabilities/default.json` granting `core:default` to the `main` window, and `LICENSE` carrying the MIT text with the closing note that the distributed bundle ships under GPL-3.0. Root `Cargo.toml` gained `exclude = ["src-tauri"]`, and `.github/workflows/ci.yml` gained the `front-end` job, the `bundle` job (webkit packages, `cargo build --release --locked`, `tauri build --bundles deb`, artifact digest in the step summary, the deb uploaded) and the `cargo tree` step in `shell-mutants` that reads row a5 | `cd src-tauri && cargo fmt --all --check` rc 0 after one `app.manage` call was placed on one line; `src-tauri/Cargo.lock` is 401 packages over 100,681 bytes, written by `cargo generate-lockfile`, which resolves metadata and compiles nothing. The compile is not read on this host: no Tauri crate was built here, so the claim "the bundle compiles" is graded by the `bundle` job of the run for this push, and the digest it prints is filed in the next section of this log rather than asserted now |
| `tools/shell-mutants.sh` needed no bar edit — it derives the control count from the test attributes under `shell/src`, which is 25 now — but it needed its row lists re-read, because the payload rows sit downstream of two rules it already breaks. Measured by applying each break to a scratch copy of the checkout and restoring by digest (`sha256sum -c` reading OK): `placement-drops-colour` moves 5 rows, the three named plus `wire::tests::the_payload_carries_exactly_the_fields_the_renderer_reads` and `wire::tests::an_update_entry_carries_a_null_colour_rather_than_no_colour`; `clamp-coordinate` moves 3, the two named plus `wire::tests::a_command_the_canvas_refuses_refuses_the_whole_payload`. A mutant for the new abort rule was added, `refused-card-dropped`, which turns the refusal into a filter | `sh tools/shell-mutants.sh` with `TMPDIR=/mnt/cr8os-data/tmp`: PASS — control 25 of 25, `clamp-coordinate` 3, `cursor-does-not-advance` 2, `placement-drops-colour` 5, `refused-card-dropped` 1, `transport-becomes-answer` 2, `proxy-action-lost` 1, `home-is-the-first-row` 2, `pin-ignored` 1, each named |
| `sh tools/check-licensing.sh` and its grading run are unchanged and both still hold with the new directories in the tree; `docs/browser-shell-plan.md` records the one-encoder rule in section 3, names the instrument behind each row in section 5, and adds navigation to section 7; `README.md` replaces "not in this tree yet" with what the bundle does and does not do; `ARCHITECTURE.md` splits the layer table row for `src/` and `src-tauri/` and states that Mode A has no code here; `CONTRIBUTING.md` names the renderer gate in the PR process and records that a bundle built from these directories ships under GPL-3.0 | `sh tools/check-licensing.sh`: PASS over 6 crates, with `src-tauri/Cargo.toml` and `shell/Cargo.toml` declaring MIT and no manifest outside `crates/` declaring GPL. `sh tools/check-licensing-mutants.sh`: PASS, 7 of 7 rows. `cargo tree -p browser-shell --locked` rc 0 with 0 lines matching `tauri`, `wry` or `webkit`, which is row a5 with the bundle now in the tree |

What this increment does not do: the bundle has not been compiled or opened on this host, so
the deb exists only once the CI run says it does, and no screenshot read exists. The page
paints the draw queue and nothing else — no tab strip, no address bar, and neither the `.q`
resolver nor the COD path reaches the webview. The layout is still process-only: the session
keeps it as one `serde_json`-serialisable value, and the aevovq3 account store of
`docs/browser-shell-plan.md` section 6 is task #15. The forwarder has still not been read
live, and the COD path still has no published registry digest to pin (§5.4).

## 2026-12-15 — the release line: bundler settings, one version, and the disclosure surface (tasks #14, #19)

| Change | Verification read |
| --- | --- |
| Run `49632280172`, the run the previous push (`7eb8764`) started, is what this increment answers. Its `bundle` job compiled the binary and then stopped in the bundler settings: `src-tauri/tauri.conf.json` set `bundle.category` to `"Network"`, which is not one of the 40 application kinds Tauri documents for that field. The field now reads `"Productivity"`. Nothing in the tree read that field before this, so the failure cost one runner compile and one round trip to find | `gh run view 49632280172 --json jobs --jq '.jobs[] \| {name, conclusion}'` reads 9 jobs: 8 `success`, and `tauri bundle (deb)` `failure`. Inside that job `compile the bundle binary` is `success` and `bundle the deb` is `failure`. `gh run view 49632280172 --log \| grep -m2 'failed to build bundler settings'` prints `failed to build bundler settings: invalid category` twice, stamped `2026-12-15T19:54:44.795Z`. So a6's other half was green: the `card renderer against the payload` job and all five feature-matrix entries and the mutation job passed. The rejected value is reproduced without editing the tree — the `category-undocumented` case in the new gate's self-test writes `"Network"` into a scratch copy of the config and requires exactly the `category-is-documented` row to report it |
| `tools/check-bundle-config.mjs` is new: nine rows over `src-tauri/tauri.conf.json`, `src-tauri/capabilities/default.json`, the icon files and `src/`. It reads the config against the field names the bundler documents rather than against a number: `bundle.active` and `bundle.targets` include `deb`, `category` is inside the 40-kind list, `bundle.linux.deb.depends` names `libwebkit2gtk-4.1-0` (the runtime half of the package the CI job installs as a build dependency), every `bundle.icon` entry is a non-empty file in the tree, `build.frontendDist` resolves to a directory holding `index.html`, `app.security.csp` is present and names no origin outside `self`, `none`, `data:`, `ipc:` and `http://ipc.localhost`, `src/index.html` and the two scripts need no inline style for the `style-src 'self'` that policy sets, and every window a capability names resolves — `WindowConfig.label` defaults to `"main"`, so a capability written for the default window is graded against `"main"` and not against nothing. Its `self-test` copies the config, `src-tauri/capabilities`, `src-tauri/icons` and `src/` to a scratch root under `TMPDIR`, applies one break there, and requires exactly the row named for it to report: nine cases, two of them (`csp-names-a-remote-origin`, `config-only-csp-absent`) pointed at the CSP row because a policy that names a remote origin and a policy that is absent are different defects with the same consequence | `node tools/check-bundle-config.mjs` → `PASS bundle config: 9 rows over src-tauri and src`; `node tools/check-bundle-config.mjs self-test` → `PASS bundle config self-test: 9 breaks each tripped the row named for them and no other`; `node --check` rc 0. No dependency is imported and no `node_modules` exists, so the file is run by Node alone, as `CONTRIBUTING.md` now states |
| The tree carried two labels: the seven workspace member manifests already read `0.1.0`, while `package.json`, `src-tauri/Cargo.toml`, that package's entry in `src-tauri/Cargo.lock` and a `version` field in `src-tauri/tauri.conf.json` read `1.0.0`. The bundle's three numbers now read `0.1.0` and the `version` field is gone from the config, so the ten declarations agree and one file labels the artifact. `0.x` is the honest line: the bundle has no address bar, no tab strip and no document surface, and stores nothing, which `README.md` and `docs/browser-shell-plan.md` section 7 already state. `tools/check-version.sh` is the gate — it derives the member list from the root manifest's `members` array and holds no version of its own, so it stays green through the release whose job is to move the number and red the moment two declarations disagree. Its five rows: `root-manifests-present`, `members-derive`, `member-manifests-present`, `one-release-version`, `bundle-config-declares-no-version` | `git show HEAD:package.json \| grep -m1 version` reads `1.0.0` and `git show HEAD:crates/cod-client/Cargo.toml \| grep -m1 '^version'` reads `0.1.0`, which is the disagreement being removed. `sh tools/check-version.sh` prints 10 `read` lines, then `ok one-release-version: 0.1.0 declared by 10 manifest(s) and nothing else` and `PASS release version`; its self-test → `PASS version self-test: 6 breaks each tripped the row named for them and no other` over `version-drift`, `config-carries-version`, `member-manifest-missing`, `no-npm-manifest`, `empty-member-list` and `lock-entry-drift`, with the control line reading `the unmutated copy passes all 5 rows`. `dash -n` rc 0. The lockfile line was edited by hand and is graded rather than trusted: `cd src-tauri && cargo metadata --locked` exits 0, which is the read that `cargo build --release --locked` in the bundle job will not refuse the lock, and it compiled nothing — `/mnt/cr8os-data/target/` still holds only `lucia-qns` and `lucia-ws` after the call |
| `SECURITY.md` is new. It states the supported line (`0.1.x`), where a report goes (the private advisory form, with the administrator step it depends on named as outstanding), what the shipped code registers (`run_acl`, `draw_payload`) and what it therefore rules out: no signing key and so `digest` as the best grade a `.q` name reaches, unauthenticated loopback forwarder and gateway, the ACL interpreter as an evaluator and not a sandbox, nothing persisted remotely, no published registry digest to pin. The last section maps six properties to the command that grades each, so a fix that stops being visible to a check is a change in the tree rather than a claim | Both command names in the table exist as registered commands: `grep -c 'run_acl\|draw_payload' src-tauri/src/main.rs` is nonzero and `cargo tree -p browser-shell --locked` is a CI step. The advisory URL is the remote's own path (`git remote -v` → `https://github.com/aevov/lucia-browser.git`). Two things in the file are the owner's to confirm and are not measured here: the response windows (five business days to acknowledge, thirty to state a fix or a decline, 90 days before disclosure) are a draft commitment, and private vulnerability reporting is not yet enabled, which step 7 of the checklist records |
| `docs/release-checklist.md` is new: eight steps from the pre-flight reads to the artifact read, each with the command and what it must print. Two published commands in it were wrong as written and were found by running them: `gh run list --json jobs` fails with `Unknown JSON field: "jobs"`, so the step-by-step read is a separate `gh run view`, and `gh api` fills `{owner}/{repo}` from the git remote and takes no repository flag, so the protection read is written to run from inside the checkout. Its step 7 records the state of `main` as measured rather than as hoped | `gh api repos/{owner}/{repo}/branches/main/protection --jq '.required_status_checks'`, run from the checkout, prints `{"message":"Branch not protected","documentation_url":"…","status":"404"}` and `gh: Branch not protected (HTTP 404)` and exits 1, so branch protection is an open step and the document says so. `gh run list --workflow ci --limit 1 --json databaseId,headSha,status,conclusion` returns `49632280172` with `headSha` `7eb8764b44a7…`, which is the read the step is written against |
| `.github/dependabot.yml` is new: three reviewable entries — cargo at the root, cargo at `src-tauri`, and github-actions — weekly on Tuesday, five open pull requests for each cargo entry and three for the actions entry, prefixed `deps(engine)`, `deps(bundle)`, `deps(ci)`. npm is deliberately absent and the file says why: the repository has no npm dependency, `package.json` exists to carry the `npm run` aliases and declares no `dependencies` or `devDependencies`, so an npm entry would open pull requests against nothing | `node -e` loading the host's `js-yaml` (`~/aevovq3/node_modules/js-yaml`, reached by its path on this host; this repository installs no dependency of its own) prints `[["cargo","/","weekly","tuesday",5,"deps(engine)"],["cargo","/src-tauri","weekly","tuesday",5,"deps(bundle)"],["github-actions","/","weekly","tuesday",3,"deps(ci)"]]`; both cargo directories exist (`Cargo.toml`, `src-tauri/Cargo.toml`); `grep -c '"dependencies"' package.json` reads 0 |
| Wiring: `package.json` gained `test:bundle` and `test:version`, each running its gate and then its `self-test`, and `check` now runs both before the cargo suites so a configuration mistake is printed before anything compiles. `.github/workflows/ci.yml` gained a `release` job that runs `tools/check-version.sh` in both modes, and a step in the `bundle` job before the webkit package install that runs `tools/check-bundle-config.mjs` in both modes, so the class of failure run `49632280172` reached after several minutes of compiling costs seconds and is reproducible with `npm run test:bundle` | `node -e` loading `js-yaml` by absolute path parses the file into six jobs, `rust`, `shell-mutants`, `front-end`, `licensing`, `release`, `bundle`, and reads the `bundle` job's steps in order: `actions/checkout@v4`, `actions/cache@v4`, `actions/setup-node@v4`, `bundle configuration is graded before the build`, `webkit and bundling packages`, `bundle sources are formatted`, `compile the bundle binary`, `bundle the deb`, `report the artifact`, `actions/upload-artifact@v4`. The runner prints that last entry as `Run actions/upload-artifact@v4`, which is how run `49632280172` names it |
| Documentation aligned to what was measured. `docs/browser-shell-plan.md`'s header now states the sixth revision and names the run and its stopping point; its section 5 carried two copies of the instrument-mapping paragraph from the previous revision and the older one is deleted. `PROTOCOLS.md` §6.2 records that the live read was reproduced against the same deployment on 2026-12-15 with the same result, replacing the earlier single-run wording. `README.md` gained the security section, the two new `npm run` aliases, the release-line paragraph and the Node prerequisite note (two gates run Node directly with no `node_modules`). `CONTRIBUTING.md` gained steps 6 and 7 and a pointer from the issue-reporting section to `SECURITY.md`. The claim that the forwarder path has never been read live is removed from the checklist's last section, because `PROTOCOLS.md` §6.2 already carries that read | `sh tools/qns-live-read.sh` re-run on this host: 11 of 12 cells ok, the failing one still `FAIL the advertisement is cacheable as deployed: no cache-control: no-store on http://127.0.0.1:47832/qns/records`, which is the 2026-12-03 node binary and not this tree's code. Duplicate prose was searched across the eight markdown files with `for f in …; do awk -v F="$f" 'length($0)>40 {printf \"%s\\t%s\\n\", F, $0}' \"$f\"; done \| sort -t'\t' -k2 \| awk -F'\t' 'p==$2{print \"DUP: \"p}'`, which after the paragraph deletion reports two copies of the footer line `© 2026 WPWakanda LLC / Aevov AI Technologies.` in `README.md` and `PROTOCOLS.md` — one per document, not a duplication within one — and nothing else; `uniq -d` over the non-table lines of `WORKLOG.md` reads 0. `sh tools/check-licensing.sh` PASS and `sh tools/check-licensing-mutants.sh` 7 of 7 after the prose change |
| The full suite was re-run on this host with the drive exports. One defect in the run itself was found first: `npm run check` reported 3 failing `browser-shell` rows on an unmutated tree, with `Ok(Placement { x: 4.0 … })` where `shell/src/layout.rs:99` refuses the coordinate. That is the stale-object hazard the previous section records for `tools/shell-mutants.sh`: `/mnt/cr8os-data/target/lucia-ws` still held an object relinked from the mutation run's last scratch copy, so `cargo test` never recompiled the restored source. `touch shell/src/*.rs` before the run is what made it read the tree | `npm run check` with `TMPDIR=/mnt/cr8os-data/tmp` and `CARGO_TARGET_DIR=/mnt/cr8os-data/target/lucia-ws`: rc 0 — 26 cargo result lines, 312 passed, 0 failed, `browser-shell` 25 of 25, `ring-path row: a ring was acquired, the submission path ran` printed by the `io-uring` matrix entry, `PASS release version`, `PASS version self-test`, `PASS bundle config`, `PASS bundle config self-test`, `PASS shell render: 8 rows pass on the control and each break moves the rows named for it`, `PASS license boundary`, `PASS licensing gate names each rule it claims (7/7 rows)`, and 0 `FAIL` lines in the log |

What this increment does not do: the deb still does not exist. `bundle the deb` is graded by
the run this push starts, and its path, byte count and sha256 belong in the next section of this
log, per `docs/release-checklist.md` step 6 — a commit cannot carry the read of the run it
starts. Nothing is tagged and no GitHub release is created yet, because both are cut against a
commit whose checks have been read, and the tag's own procedure is step 4. The two administrator
steps in `docs/release-checklist.md` section 7 — private vulnerability reporting and branch
protection on `main` — are not done, and this increment does not do them. `SECURITY.md`'s
response windows are a draft pending the owner's confirmation. The version number is set, not
released: the tree carries `0.1.0` in ten declarations, and the artifact that would carry it does
not exist until the bundle job finishes.

## 2026-12-15 — the deb that run produced (closing read for a6, run 49638124907)

The section above leaves one claim open: that a bundle exists. It does, and the numbers below
come from the run for `f3ed72d` rather than from an assertion.

| Read | Result |
| --- | --- |
| `gh run list --workflow ci --limit 20 --json databaseId,headSha,event,status,conclusion`, filtered to `event=="push"` | run `49638124907`, `headSha` `f3ed72d`, `completed` / `success`, created 2026-12-15T20:19:53Z |
| `gh run view 49638124907 --json jobs --jq '.jobs[] \| "\(.name) -> \(.conclusion)"'` | 10 jobs, all `success`: the five feature-matrix entries, `browser shell mutation rows`, `card renderer against the payload`, `license boundary`, `one release version`, and `tauri bundle (deb)`. Run 49632280172 failed one step of that last job; this one clears it, so acceptance row a6 is read on both halves — the renderer rows locally, the compile and the bundle on the runner |
| The bundle job's `bundle the deb` step | `Bundling Lucia_0.1.0_amd64.deb (…/src-tauri/target/release/bundle/deb/Lucia_0.1.0_amd64.deb)`, reported at 3.16 MiB, stamped 2026-12-15T20:23:36Z |
| `gh run download 49638124907 -n lucia-deb -D /mnt/cr8os-data/tmp/lucia-deb-f3ed72d`, then `sha256sum` and `stat -c %s` on the downloaded file | `Lucia_0.1.0_amd64.deb`, 3,313,794 bytes, sha256 `500d6074a4d3799e8d0ba92ed0524875fb639046b5a6d9223e86b0b9c658023c` |
| `dpkg-deb -f` and `dpkg-deb -c` on that file | `Package: lucia`, `Version: 0.1.0`, `Architecture: amd64`, `Depends: libwebkit2gtk-4.1-0, libwebkit2gtk-4.1-0, libgtk-3-0`. The webkit runtime appears twice because `bundle.linux.deb.depends` states it and the bundler adds it as well; the duplicate is kept on purpose, since the explicit entry is what `tools/check-bundle-config.mjs` grades and dropping it would leave the package's webkit requirement resting on an implied default. Payload: `usr/bin/lucia-browser`, `usr/share/applications/Lucia.desktop`, the icons |
| `nm` and `strings` over the extracted `usr/bin/lucia-browser` | 29,132 symbols and 261 absolute `/home/…` strings, all of them the runner's `/home/runner/work/lucia-browser/…` build paths, because the release profile strips nothing. Recorded because it is the same disclosure the installed proprietary 1.1.0 build carries at larger scale, and one profile key (`strip = true` with `--remap-path-prefix`) is the fix for both. Not applied in this increment |

No tag is cut and no GitHub release exists yet: `docs/release-checklist.md` steps 4 and 5 remain,
and they run against this commit — `v0.1.0` plus a release carrying the deb above.

Six Dependabot pull requests opened against `main` within a minute of `.github/dependabot.yml`
landing (numbers 1 to 6, at 20:20:32Z–20:20:44Z): `deps(ci)` for `actions/upload-artifact` 4→7,
`actions/checkout` 4→7 and `actions/cache` 4→6; `deps(engine)` for `bincode` 1.3.3→3.0.0 and
`sha2` 0.10.9→0.11.3; `deps(bundle)` for the same `bincode` major bump under `/src-tauri`. None
is merged here. A dependency upgrade is the owner's call, two of these are major versions, and
the `sha2` pull request's own run (`49638298654`) already reports `failure`.

## Storage discipline
The constraint for this pass was no compilation on the system partition. Every
build ran with `CARGO_TARGET_DIR=/mnt/cr8os-data/tmp/lucia-cod/target` (device read
with `df --output=source`, `/dev/sda1`), and `tools/parity-local.sh` defaults
`CARGO_TARGET_DIR` to a scratch directory when the caller leaves it unset so a run
cannot drop a `target/` tree into the checkout. CI compiles on the runner.

The a6 increment kept the same discipline and extended it in one direction: the
workspace build went to `CARGO_TARGET_DIR=/mnt/cr8os-data/target/lucia-ws`, which an
earlier section of this log already used, and both gates that mutate a copy of the tree
ran with `TMPDIR=/mnt/cr8os-data/tmp` so their scratch roots and their own target
directories stayed on `/dev/sda1`. Free space on that device read 2,808,631,296 bytes at
the end of the runs, after the finished scratch directories were removed and after 26
`browser-shell-*` QuantumFS directories older than thirty minutes were cleared (456 KB in
total, none of them held by a process and none touched inside the window). No Tauri crate
was compiled here: `/mnt/cr8os-data` holds no `src-tauri` target, and the checkout holds
no `target/` directory, which is the read that the bundle build left for the runner.

The release-line increment kept the same boundary and needed one new read. Both gates it
added are manifest and source reads, not builds: `sh tools/check-version.sh` parses ten
manifests with `awk`, and `node tools/check-bundle-config.mjs` reads one JSON file, four
PNG headers and three source files. `npm run check` ran with
`TMPDIR=/mnt/cr8os-data/tmp` and `CARGO_TARGET_DIR=/mnt/cr8os-data/target/lucia-ws`, which
is the directory an earlier section already used, and its log went to the same drive path.
The lockfile was checked with `cd src-tauri && cargo metadata --locked`, run with
`CARGO_TARGET_DIR=/mnt/cr8os-data/target/lucia-tauri-meta` so it could not write into the
checkout; it resolved metadata and created no directory. At the end of the runs
`df --output=source /mnt/cr8os-data` reads `/dev/sda1`, `df -B1 --output=avail` reads
2,814,566,400 B on that device and 319,699,898,368 B on `/`, `/mnt/cr8os-data/target/`
holds only `lucia-qns` and `lucia-ws`, and the checkout still holds no `target/`. The deb
is not built here by design: it is the `bundle` job's output, and the artifact read lands in
the next section.

The closing read fetched one artifact to this host: the run's `lucia-deb`, 3,313,794 bytes, with
its `dpkg-deb -x` extraction, 15,674,455 bytes in total under
`/mnt/cr8os-data/tmp/lucia-deb-f3ed72d`. After that write the device read 2,745,229,312 B free
and `/` read 319,652,913,152 B, both from the same command as the claim. Nothing was added to the
checkout, which still holds no `target/`.

## 2026-12-15 — the release profile that reaches the shipped binary (task #21)

The deb section above records 29,132 symbol entries and 261 lines beginning with a runner build
path. Those numbers are the subject of this section, and the cause was not an omitted setting: the
repository's root `Cargo.toml` does declare `[profile.release]` with `lto = "thin"` and
`codegen-units = 1`, and none of it applies to the bundle, because `src-tauri/Cargo.toml` begins
with `[workspace]` and a Cargo profile is read from the workspace root of the package being built.
The bundle therefore linked with the default release profile, which keeps the symbol table.

| Read | Result |
| --- | --- |
| `nm --defined-only` and `readelf -S \| grep '\.symtab'` over `/mnt/cr8os-data/tmp/lucia-deb-f3ed72d/x/usr/bin/lucia-browser` | 28,589 defined symbols of 29,132 entries, and one `.symtab` section present. 261 `strings -n 8` lines begin `/home/runner` and 264 contain it; the three-line difference is entries with a prefix before the path |
| `rustc -O -C codegen-units=1 -C lto=thin probe.rs`, then the same with `-C strip=symbols --remap-path-prefix <dir>=/build` | the mechanism, measured without building Tauri: 2,172,072 bytes / 776 defined symbols / 2 lines naming the source directory became 332,768 bytes / 0 symbols / 0 such lines, and the embedded location reads `/build/probe.rs`. Probe and its binaries are 5,009,807 bytes under `/mnt/cr8os-data/tmp/lucia-profile-probe-2026-12-15T2032Z` |
| `src-tauri/Cargo.toml` | a `[profile.release]` table added to the bundle's own manifest: `strip = true`, `lto = "thin"`, `codegen-units = 1`. A comment names the workspace boundary, because the root manifest's identical table is what a reader expects to govern this build and does not |
| `.github/workflows/ci.yml`, `bundle` job | job-level `RUSTFLAGS` with `--remap-path-prefix` for `${{ github.workspace }}` and for the cargo registry, so the `cargo build --release --locked` step and the `tauri build` step that relinks see the same flags |
| `.github/workflows/ci.yml`, new step `report what the binary discloses` | prints `nm --defined-only \| wc -l`, `strings -n 8 \| grep -c '^/home/runner'` and the byte count of the binary into the job summary. It reports and does not gate: the gate is the config check, and a threshold on a number dependencies contribute would fail for a reason nobody can read in the log |
| `node tools/check-bundle-config.mjs` | 11 rows, all `ok`, now covering `src-tauri/Cargo.toml` and the workflow beside the config, capability, icons and `src/`. Two new rows: `bundle-binary-is-stripped` and `bundle-build-remaps-build-paths` |
| `node tools/check-bundle-config.mjs self-test` | `PASS bundle config self-test: 12 breaks each tripped the row named for them and no other`. The three added breaks delete the `strip = true` line, rename the table to `[profile.dev]`, and replace each `--remap-path-prefix` value with an unrelated flag |

Two published sentences were wrong and are corrected here rather than left standing.
`docs/release-checklist.md` step 2 and `docs/browser-shell-plan.md` section 3 both said the bundle
is not built locally because it needs webkit development headers this host lacks. Measured:
`pkg-config --modversion webkit2gtk-4.1` reads 2.52.6 and
`/usr/include/webkitgtk-4.1/webkit2/webkit2.h` exists. A local compile is possible. It is still not
run, for the owner's standing reason — keep large builds off this host — and both documents now
state that reason instead of a missing dependency. `SECURITY.md` gains the graded row for the
profile and the paragraph that separates the setting it grades from the count the run prints.

Open: the two counts for a build made under these settings. They belong to the next run and the
next filing, not to the commit that adds them.

## 2026-12-15 — what the stripped build discloses (closing read for task #21, run 49642144085)

The section above ends with a number that belongs to the next run. Here it is, read from the
artifact that run built for `0c7e659`.

| Read | Result |
| --- | --- |
| `gh run view 49642144085 --json status,conclusion,jobs` | `completed` / `success`. The `tauri bundle (deb)` job lists 16 steps, all `success`, including the new `report what the binary discloses` between `bundle the deb` and `report the artifact` |
| `gh run download 49642144085 -n lucia-deb -D /mnt/cr8os-data/tmp/lucia-deb-0c7e659` | `Lucia_0.1.0_amd64.deb`, 2,587,848 bytes, sha256 `35fadb7ea220a0d0e8ed64b307afab2bb5595b5108af9edfbc9710c06d98eb80`. The deb from run 49638124907 was 3,313,794 bytes, so 725,946 bytes less |
| `dpkg-deb -x` then `stat -c %s` on `usr/bin/lucia-browser` | 6,610,504 bytes against 12,153,968 in the earlier artifact: 45.6 % smaller from `strip = true` alone |
| `nm --defined-only` and `readelf -S \| grep -c '\.symtab'` on that binary | 0 defined symbols, 0 `.symtab` sections, and `nm` answers `no symbols`. Against 28,589 defined symbols and one `.symtab` before the profile was moved into this manifest |
| `strings -n 8` on that binary | 0 lines begin `/home`. 262 begin `/cargo`, which is what `/home/runner/.cargo` was remapped to, and 6 contain `/build/lucia`, the checkout's replacement. The build machine is no longer named in the artifact |
| `dpkg-deb -f` and `dpkg-deb -c` | `Package: lucia`, `Version: 0.1.0`, `Installed-Size: 6729`, `Depends: libwebkit2gtk-4.1-0, libwebkit2gtk-4.1-0, libgtk-3-0`. Payload unchanged: the binary, `usr/share/applications/Lucia.desktop` (171 bytes), the icons |
| `ldd` on the extracted binary, run on this host | 0 lines report `not found`; `libwebkit2gtk-4.1.so.0` and `libgtk-3.so.0` resolve to `/lib/x86_64-linux-gnu`. This says the linked library set is one this machine satisfies; it is not the GUI launch test, which is row a7 |

Scratch for this read: `du -sb /mnt/cr8os-data/tmp/lucia-deb-0c7e659` reads 9,405,045 bytes, the
deb plus its extraction. `df -B1 --output=source,avail /mnt/cr8os-data` read
`/dev/sda1` 2,772,676,608 B after that write, from the same command as the measurement.

The community line's disclosure is therefore closed at the artifact level: what a user can learn
from `Lucia_0.1.0_amd64.deb` is now what the published MIT and GPL sources already state. The
installed proprietary build is a different case and is untouched by this repository — `/usr/bin/luci-browser`
still answers 101,526 symbols and 1,131 strings beginning with the build machine's home path, and the same two settings
close it there.

## 2026-12-15 — the confidential-name boundary for this repository (task #26)

The proprietary tree hides its operator names by substitution: `tools/redaction-names.txt` lists the
literals, `tools/prepare-public-tree.sh` replaces each with a placeholder, and
`tools/check-redaction.sh` grades the derived tree. This repository has no derivation step, since it is
published as it stands, so the boundary here is a read of what the tracked files carry, taken against
the same list rather than a copy of it.

| Task | Change | Verification read |
| --- | --- | --- |
| #26 Confidential-name gate and the five lines it named | `tools/check-no-operator-name.sh` is new. Four rows over tracked files in the working tree: the register is reachable, no shipped source (`crates`, `src-tauri`, `shell`, `src`, `tools`, `index.html`) carries an absolute user-home path, no entry of the register appears in any tracked path, and this repository holds no copy of the register. The list is read from `../Luci/tools/redaction-names.txt`, or from `$LUCI_NAME_LIST`, and never from the graded tree. A failing row prints the path and the register's entry number, not the matched text. Its self-test builds a scratch git repository and applies four breaks, one per row. `package.json` gained `test:names`, deliberately outside `check`. `docs/release-checklist.md` step 2 now carries the command and states why CI cannot run it; `CONTRIBUTING.md` gained step 8 and the three steps after it were renumbered. The private register gained two entries naming the deployment's registry document, which is what the two doc comments below cited. Scrubbed: this log's two host paths written as `~/.local/bin/cr8-client` and `~/aevovq3/node_modules/js-yaml`, this log's string-count line reworded to name the build machine's home path instead of printing it, and `crates/cod-client/src/lib.rs:19` plus `crates/cod-client/src/tests.rs:64` reworded to "the mesh registry document" | First run over HEAD, before the scrub: `FAIL operator names: 1 of 4 rows did not hold`, `register entry 1 appears in these tracked paths: WORKLOG.md`, rc 1. After it: `sh tools/check-no-operator-name.sh` prints 7 entries read and `PASS operator names: 4 rows`, rc 0; `sh tools/check-no-operator-name.sh self-test` prints `PASS operator-name self-test: 4 breaks each tripped the row named for them and no other`, rc 0; `npm run test:names` rc 0. In the proprietary checkout `sh tools/check-redaction.sh self-test` prints `PASS redaction self-test: 6 breaks ...` with the list now at 7 entries, and neither new entry matches any line of that checkout. `cargo fmt --all --check` rc 0 over the two doc comments. One defect in the instrument surfaced while proving it: the self-test's fixture path was written as a literal inside `tools/`, so the machine-path row fired on the gate's own source once the script became a tracked file — `git add -N` then a run printed `FAIL no-machine-path-in-shipped-source` naming `tools/check-no-operator-name.sh`. The fixture is now assembled from two variables at run time, and both runs read rc 0 with the script tracked. |

What this step does not close. `git grep` reads the tree, so a string removed here stays in the commits
already published to `aevov/lucia-browser`: the two host paths and the registry file name are still
reachable in that history, and the only read that removes them rewrites published commits, which is the
owner's decision and not taken here. Second, CI cannot run this gate, because its register is a file of
the other checkout; giving the runner the same read needs a token for a private repository in this one's
secrets, also the owner's decision. Until one of the two is done, the row holds only on a machine that
holds both checkouts, and `docs/release-checklist.md` step 2 says so where the command is given.

## 2026-12-18 — the navigation increment plan (task #27)

`docs/browser-shell-plan.md` section 7 records navigation as outside that plan and
`docs/release-checklist.md` section 8 names it as one of the two halves a `0.1.x` release does not
claim. This task is the plan for that half. The deliverable is the plan and its acceptance rows;
no implementation code is in this repository yet.

| Task | Change | Verification read |
| --- | --- | --- |
| #27 The navigation increment plan | `docs/navigation-plan.md` is new, 242 lines over eight sections. Section 1 reads the tree as it stands: one window, one page, two commands, and `shell/src/resolve.rs` with no caller outside its own tests. Section 2 tabulates thirteen API reads against the versions `src-tauri/Cargo.lock` pins. Section 3 records the three decisions those reads force: back and forward through `eval` because tauri 2.13.1 exposes no history method; a `content-security-policy` header on every response the document surface returns because `set_csp` reaches only asset-protocol responses; and no origin string typed twice because the custom-scheme Origin differs by platform. Section 4 is the address table with three exclusive families, and it refuses a registry name typed with `https` rather than rewriting the scheme. Section 5 is what changes per directory, including that `src-tauri/capabilities/default.json` gains nothing because the commands are Rust-side. Section 6 is acceptance rows a8 to a14, each naming the edit that fails it. Section 7 is what the increment does not do. Section 8 maps each row to its instrument and to where it runs. | `sh tools/check-no-operator-name.sh` rc 0: 7 entries read, 4 rows pass. A Node read over the file's three tables found 30 rows consistent in cell count, 4 cells each. A grep for the figurative words this repository's writing rule bans found none, and the file carries no bold span. Every line citation was read back against its source before the commit; six were wrong on the first draft and were corrected: `resolve.rs:41-56` to `:42-59`, `Resolver::owns` at `:88` to `:92`, `Resolver::fetch` at `:96` to `:99`, the blocking-I/O note at `:9-13` to `:14-15`, `DEFAULT_TLDS` at `:33` to `:32`, `canonical_host` at `:184-205` to `:185-206`, and the scheme check at `:230-236` to `:230-235`. The wry line numbers were read from `wry-0.58.2/src/lib.rs:2262` and `:2267`, and the absence of a history method was proved by a grep for `fn go_back` over the whole tauri-2.13.1 crate, which returns nothing. |

What this plan does not decide. Whether the browser or the forwarder owns the scheme rule for a
registry name typed with `https`; whether a document that pulls subresources gets its URLs
rewritten into Lucia's own scheme; and whether tabs are separate windows or child webviews in one
window. The first is a decision about another crate's contract, the second is graded by row a10
rather than solved here, and the third is an implementation choice section 5 leaves open. No row
in section 6 needs a window, so every one of them is readable on this machine; the compile read
for the increment belongs to the `bundle` job of `.github/workflows/ci.yml`, by the owner's
standing instruction to keep builds off this host.

## 2026-12-18 — the shell address dispatch (task #28)

The shell half of `docs/navigation-plan.md` section 5, and nothing else: one pure function in
`shell/`, no Tauri type, no window and no bundle build. `shell/src/navigate.rs` is new, 286 lines,
and exports `Family` and `dispatch` at `shell/src/lib.rs:31` beside the resolver.

The rule it carries is the gap row a8 exists to close. `Resolver::owns` reads `Target`'s authority
and never the scheme, so it returns true for `https://station.q/` while `Proxy::fetch` refuses that
same address with `proxy_scheme_unsupported`. `dispatch` reads both halves: `canonical_host` for the
authority, then the typed scheme, in the order the crate checks them. Every refusal it returns names
a state `Proxy::fetch` would have returned for that address, so the dispatch carries no vocabulary
of its own, and one test row hands each refused address to the crate and requires the two names to
agree. All three refusals return before a connect, which is what makes that comparison readable with
no listener running.

| Task | Change | Verification read |
| --- | --- | --- |
| #28 The shell address dispatch | `shell/src/navigate.rs` is new: `Family` with three exclusive variants, `Family::refusal()`, two scheme predicates and `dispatch(resolver, url)`. `shell/src/lib.rs` gains `mod navigate;` and the export, and its module doc names the family a typed address belongs to. Seven test rows read the section 4 table: one per accepted scheme, the `https`-typed registry name that `owns` accepts and the dispatch refuses, a string with no scheme, an ordinary web address, a name the forwarder refuses by name, the agreement row over eight refusals, and the complement that a mesh address is never one the forwarder turns away. `tools/shell-mutants.sh` gains two mutants and a header paragraph naming rows a8 and a13. | `cargo test -p browser-shell --locked` reads 32 passed, 0 failed, seven of them `navigate::tests::*`. `sh tools/shell-mutants.sh` reads PASS with the control at 32 of 32 and ten mutants each moving exactly the rows named: the two new ones are `authority-only-dispatch` at 2 rows and `refusal-becomes-a-navigation` at 2 rows. `cargo fmt --all --check` and `cargo clippy --workspace --all-targets --locked -- -D warnings` are clean; clippy found one `useless_format` in the new test table on the first read and it is corrected. Row a5 reads 0 lines matching tauri, wry or webkit in `cargo tree -p browser-shell --locked`. Row a14 reads green on all three of its reads: `the-binary-names-no-card-field` at 0 matching lines in `src-tauri/src` and 16 in the renderer, `node tools/check-bundle-config.mjs` PASS over 11 rows including `csp-names-no-remote-origin`, and no wry entry in `src-tauri/Cargo.toml`. The other checkers read PASS as well: `sh tools/check-no-operator-name.sh` over 4 rows, `sh tools/check-licensing.sh`, `sh tools/check-version.sh`, and `sh tools/shell-render-local.sh`. Logs at `$HOME/tmp/lucia-shell-mutants-nav-20261218-final.log`, started after every edit to `shell/src` was finished, with the three earlier runs beside it under the same prefix. |

One pre-existing mutant grade was wrong and is corrected here rather than left as a stale number.
The first run of this instrument reported `FAIL transport-becomes-answer: 3 rows failed and 2 were
named`. The mutant rewrites the `Err` branch of `Resolver::fetch`, and the new agreement row reads
that same branch, so a third row moves with it. A grep for every `.fetch(` caller in `shell/src`
reads six in tests: four in `resolve.rs`, of which two take the error path and are already named,
and two in `navigate.rs`, of which the agreement row requires a transport outcome and the
complement row accepts either. The grade is now 3 rows with the third named, and the re-run reads
`ok transport-becomes-answer: 3 rows fail, each named`.

The first run of the instrument also failed before it graded anything, for a reason about the host
rather than this change. `/mnt/cr8os-data` read 247,967,744 B available at 100 percent, and the run's
cold target directory could not write while compiling `lz4-sys`: `fatal error: error writing to
/mnt/cr8os-data/tmp/ccmpy6WF.s: No space left on device`. The second run set `TMPDIR` at the root
partition's own tmp directory, where `/dev/nvme0n1p2` read 213,474,144,256 B available, and reached
the mutants, where it read the stale grade above. That is the ruling section 7c of
`~/.qoder/AGENTS.md` records: when the drive is the constraint, put the build on `/` and say so.
The 45 GB under `/mnt/cr8os-data/tmp` is other lanes' scratch and was left alone.

A third run was started and stopped, and a fourth was started after the last edit and is the one
cited above. A doc-comment edit to `shell/src/navigate.rs` landed while the third was in flight, and
the instrument copies the tree once and then re-reads the real `shell/src` by digest before every
mutant, so a mid-run edit reads as drift and the run would have reported a failure about its own
substitution rather than about the code.

What this commit does not change. `ARCHITECTURE.md:27-29` still reads that there is no tab strip, no
address bar and no document surface, and `docs/release-checklist.md` section 8 still names
navigation as absent, because both remain true: `src-tauri/src/main.rs` still registers two commands
and no protocol handler, and `src/` still holds no address field. Rows a9 to a12 are untouched, and
the bundle half of a13 — a `navigate` command that returns a state rather than `Ok(())`, and an
address bar that keeps what was typed — lands with the commands section 5 names.

## 2026-12-18 — the document surface (task #29)

The first unit of the bundle half of `docs/navigation-plan.md` section 5 that is readable on this
machine. `shell/src/surface.rs` is new: `serve(resolver, url)` reads the family from `dispatch`,
fetches once in the mesh family, and returns the bytes the forwarder sent with the status it
reported, the content type it stated and the policy the surface writes. `Served` has three variants
and no fourth — a body, a refusal carrying one named state, and the external family the surface does
not serve — so a caller cannot print a trust state for an address that reached no forwarder, which
is the split `shell/src/resolve.rs:41-59` already makes for an `Outcome`.

The policy is written here rather than inherited because `set_csp` reaches only asset-protocol HTML
responses (`tauri-2.13.1/src/manager/mod.rs:456`), so a response a handler builds is sent with the
headers that handler wrote. A document served on Lucia's own scheme would otherwise run with no
policy at all, weaker than the position the app page is in today under `src-tauri/tauri.conf.json:20`.
Every source the constant names is one `tools/check-bundle-config.mjs:64` already carries, and the
document families are closed on purpose: `Proxy::fetch` reads one response and this crate rewrites
no subresource URL, so a policy permitting a fetch, a frame or a worker would be a permission the
surface cannot honour. Section 7 of the plan records that absence, and the header is what makes it
visible on the response rather than silent.

One address costs one connection, which is the read row a9 makes. `serve` fetches once and builds
the response from that one outcome, and nothing dials again to read a header. The fixture that
counts accepted connections used to live inside `resolve.rs`'s test module and is now
`shell/src/testserver.rs`, so rows a3 and a9 read one listener rather than two that can disagree
about what the forwarder sent. That listener now answers `Content-Type: text/html` beside the digest
header, and `Outcome::Answered` carries the content type the forwarder stated, because a response
built from those bytes would otherwise have to guess the type again.

| Task | Change | Verification read |
| --- | --- | --- |
| #29 The document surface | `shell/src/surface.rs` is new, 226 lines: `serve`, `Served` with three variants, and `CSP`. `shell/src/testserver.rs` is new, 136 lines: the loopback forwarder `resolve.rs`'s tests carried privately, now answering a content type beside the digest header and exposing `NAME` and `BODY`. `shell/src/resolve.rs` goes from 347 to 243 lines: the fixture is gone, `Outcome::Answered` carries `content_type: Option<String>`, and the row a3 grades reads it. `shell/src/lib.rs` gains `mod surface;` at :27, `#[cfg(test)] mod testserver;` at :28-29 and the export at :37. `tools/check-bundle-config.mjs` gains the cell `surface-csp-names-no-remote-origin`, which reads that constant against the same `CSP_SOURCES` set it applies to `app.security.csp`, a thirteenth self-test break, and a scratch copy of `shell/src`. `tools/shell-mutants.sh` gains two mutants and a header paragraph naming a9, a10 and the state read. | `cargo test -p browser-shell --locked` reads 37 passed, 0 failed, five of them `surface::tests::*`. `sh tools/shell-mutants.sh` reads PASS with the control at 37 of 37 and twelve mutants each moving exactly the rows named; the two new ones are `document-surface-serves-an-empty-policy` at 1 row and `the-surface-prints-a-state-it-did-not-grade` at 1 row. `cargo fmt --all --check` reads exit 0 over 0 lines and `cargo clippy --workspace --all-targets --locked -- -D warnings` reads exit 0 over 0 warning or error lines. Row a5 reads 98 lines of `cargo tree -p browser-shell --locked` with 0 matching tauri, wry or webkit. `node tools/check-bundle-config.mjs` reads PASS over 12 rows and `node tools/check-bundle-config.mjs self-test` reads PASS over 13 breaks. Row a14 reads green on all three of its reads: `the-binary-names-no-card-field` at 0 matching lines in `src-tauri/src` and 16 in the renderer, `surface-csp-names-no-remote-origin` inside the 12 rows above, and 0 `wry` entries in `src-tauri/Cargo.toml`. `sh tools/shell-render-local.sh` reads PASS over 8 rows, `sh tools/check-no-operator-name.sh` PASS over 4 rows, `sh tools/check-licensing.sh` PASS and `sh tools/check-version.sh` PASS. Logs at `$HOME/tmp/lucia-surface-test-20261218-run2.log`, `$HOME/tmp/lucia-shell-mutants-surface-20261218-run2.log`, `$HOME/tmp/bundle-config-selftest.log` and `$HOME/tmp/shell-render-local.log`, the last three started after every edit to `shell/src` and to `tools/shell-mutants.sh` was finished. |

One pre-existing mutant grade was wrong and is corrected here rather than left as a stale number.
The first run of this instrument reported `FAIL transport-becomes-answer` with a compile error at
`shell/src/resolve.rs:111`: the mutant rewrites the `Err` branch of `Resolver::fetch` into an
`Outcome::Answered`, and adding `content_type` to that variant left the substitution one field short.
The mutant now names the field, and the grade moved from 3 rows to 4 because the new surface row
`a_mesh_address_with_no_forwarder_listening_is_a_refusal_rather_than_an_empty_document` reads the same
branch: with the mutant in place `serve` returns a body where nothing was listening, and the row
requires a refusal. The re-run reads `ok transport-becomes-answer: 4 rows fail, each named`. The
other three rows that read that branch are unchanged in their grade.

The build went to the root partition rather than the external drive, and the read that decided it is
in the same command as the claim. `df --output=source /mnt/cr8os-data` printed `/dev/sda1` and
`df -B1 --output=avail` read 246,394,880 B there against 213,344,301,056 B on `/`, so `TMPDIR` was
set to the root partition's own tmp directory for every run cited above. That is the ruling section
7c of `~/.qoder/AGENTS.md` records: when the drive is the constraint, put the build on `/` and say
so. The scratch under `/mnt/cr8os-data/tmp` is other lanes' and was left alone.

What this commit does not change. `src-tauri/src/main.rs` still registers two commands and no
protocol handler, so nothing calls `serve` yet and rows a9 and a10 are graded on the rule rather than
on a running window; `ARCHITECTURE.md:27-29` and `docs/release-checklist.md` section 8 remain true as
written and are corrected in the commit that lands the commands. Row a11 needs a tab list the binary
holds, row a12 a grep over `src-tauri/src` for `initialization_script`, and a13's bundle half a
`navigate` command that returns a state rather than `Ok(())`; none of the three is touched here. The
tabs question section 3 left open is now answered from the vendored sources and recorded in section
2's table: `Window::add_child` is `#[cfg(any(test, all(desktop, feature = "unstable")))]` at
`tauri-2.13.1/src/window/mod.rs:1237`, so a tab inside one window would require enabling tauri's
`unstable` feature, while `Manager::webview_windows` at `tauri-2.13.1/src/lib.rs:617` is ungated and
gives `list_tabs` its read.

## 2026-12-18 — the tab list (task #30)

The first piece of the bundle half's shell side to land. `shell/src/tabs.rs` is new: `Tab` carries a
label and a title, and `tab_list` emits one top-level key holding one array of those two names in
ascending label order. `list_tabs` in `src-tauri/src/main.rs` is the third command the binary
registers and it returns that string over `Manager::webview_windows` rather than keeping a list of
its own, so a window the binary holds cannot be absent from what the front-end reads.

The order is decided in the crate and not in the command because `Manager::webview_windows` returns a
`HashMap` (`tauri-2.13.1/src/lib.rs:617`), and the order a `HashMap` yields is not a rule anything
states. A strip that printed it would move a tab when an unrelated one closed, and two runs over one
set of windows would print two orders. The label travels beside the title rather than instead of it
because two callers read them: the operator reads a title, and a close or focus command resolves
against a label. A strip that printed titles only would offer the operator a name the binary cannot
resolve, which is the failure acceptance row a11 names.

A title that cannot be read is reported as the label rather than dropping the entry. `Window::title`
returns a result (`tauri-2.13.1/src/window/mod.rs:1696`) and the read can fail against a window that
closed between the enumeration and the read. Dropping the entry there would produce exactly the short
list the row refuses, and the label is what a command resolves against either way.

The instrument is `tools/tab-list-local.sh`, which emits through the new
`shell/examples/tabs_json.rs` — the same function the command returns — and grades the new
`tools/tab-list-test.mjs`. The pairs the test reads as expected are the pairs on the test's own
command line, not anything the encoder wrote, so a list that dropped a window, printed the order it
was given, or renamed a field disagrees with them. Three breaks each move exactly one row: dropping
an entry after the sort moves the count row, removing the sort moves the order row, and a
`#[serde(rename)]` on the title moves the names row. A fourth read is a grep, not an edit: the run
requires `browser_shell::tab_list` to appear in `src-tauri/src`, which is what makes the graded text
the text the command returns.

| Task | Change | Verification read |
| --- | --- | --- |
| #30 The tab list | `shell/src/tabs.rs` is new, 139 lines: `Tab` and `tab_list`, sorted by label, emitting `{"tabs":[{"label":…,"title":…}]}`. `shell/examples/tabs_json.rs` is new, 54 lines: the emit the gate reads, taking `label=title` pairs and reporting the window and byte counts on stderr. `tools/tab-list-test.mjs` is new, 137 lines: four rows. `tools/tab-list-local.sh` is new, 234 lines: the grep, the control and three encoder breaks. `shell/src/lib.rs` gains `mod tabs;` at :29 and the export at :40. `src-tauri/src/main.rs` goes from 59 to 83 lines: `list_tabs` at :52 and the third name in `generate_handler!` at :80. `docs/navigation-plan.md` gains a status paragraph, a "Landed as" clause on a11, the command sentence in section 5 and the instrument row for a11 in section 8. | `cargo test -p browser-shell --locked` reads 40 passed, 0 failed, three of them `tabs::tests::*`. `sh tools/tab-list-local.sh` reads PASS with the control at 4 rows and the three breaks each moving exactly one row named for it. `sh tools/shell-render-local.sh` reads PASS over 8 rows, which carries row a14's first read: `the-binary-names-no-card-field` at 0 matching lines in `src-tauri/src` and 16 in the renderer. `cargo fmt --all --check` reads exit 0 over 0 lines and `cargo clippy --workspace --all-targets --locked -- -D warnings` reads exit 0 over 0 warning or error lines. `node tools/check-bundle-config.mjs` reads PASS over 12 rows and its self-test PASS over 13 breaks. `sh tools/check-no-operator-name.sh` reads PASS over 4 rows, `sh tools/check-licensing.sh` PASS and `sh tools/check-version.sh` PASS. Row a12's grep reads 0 matching lines for `initialization_script` in `src-tauri/src`, and `src-tauri/Cargo.toml` reads 0 `wry` entries. Logs at `$HOME/tmp/lucia-tabs-test2.log`, `$HOME/tmp/lucia-tab-list-20261218-run3.log`, `$HOME/tmp/shell-render-tabs.log`, `$HOME/tmp/bundle-config-tabs.log` and `$HOME/tmp/bundle-config-tabs-selftest.log`. |

The instrument's first two runs failed, and both failures are recorded rather than quietly fixed.
The first stopped in the control: `ar` reported `liblz4.a: error reading …lz4hc.o: file truncated`
while building in a scratch directory on the external drive, which read 245,436,416 B available of
114 GB in the same command that read the failure. The scratch moved to the root partition, which read
213,037,260,800 B available at that moment, and the run repeated. The second was a defect in the
script itself: two cells wrote their output under one name and read it under another, so both
reported that no row had failed while the rows had in fact run and the emit had in fact been
produced. The labels now agree. Both runs are at `$HOME/tmp/lucia-tab-list-20261218.log` and
`$HOME/tmp/lucia-tab-list-20261218-run2.log`, and the run cited above is the third, started after
the last edit to `shell/src` and to `tools/tab-list-local.sh`.

The drive is still the constraint and the ruling is the one section 7c of `~/.qoder/AGENTS.md`
records: when the drive is the smaller figure, put the build on `/` and say so. Nothing under
`/mnt/cr8os-data/tmp` was deleted; that 45 GB is other lanes' scratch.

What this commit does not change. `src-tauri/src/main.rs` registers three commands and no protocol
handler, so nothing calls `serve` yet and rows a9 and a10 remain graded on the rule rather than on a
running window. The other eight commands section 5 names are not registered, and `src/` still holds no
tab strip, no address bar and no status row, so a11's second half and a13's bundle half are not
landed; `ARCHITECTURE.md:27-29` and `docs/release-checklist.md` section 8 remain true as written and
are corrected in the commit that lands those. Row a12's grep is read here at 0 but the row's own
claim — that no document webview carries an initialization script — is not yet testable, because the
tree creates no document webview.

## 2026-12-18 — the nine commands and the document protocol (task #31)

The bundle half's rule side is complete as of this commit. `src-tauri/src/main.rs` goes from 83 to
363 lines and registers eleven commands: `run_acl` and `draw_payload`, which existed; `list_tabs`,
which task #30 landed; and the eight addressing commands this commit adds, `create_tab`,
`close_tab`, `focus_tab`, `navigate`, `go_back`, `go_forward`, `reload` and `get_url`. One
`register_asynchronous_uri_scheme_protocol` handler on `browser_shell::SCHEME` is chained on the
`Builder` before `.run`, so a document Lucia serves is reachable from the first navigation rather
than only after one. Every rule in `docs/navigation-plan.md` sections 3 to 5 that can be decided
without webkit headers now has code in the tree, and the rules that need a webview are named in
section 7 as unlanded rather than assumed.

The document URL is decided in the crate and not in the handler. `shell/src/navigate.rs` gains
`SCHEME`, `document_url` and `address_of`, 83 added lines over 286 existing, and the address travels
in the path unencoded because `Target::parse` splits on `://` and then at the first `/` and `?`
(`crates/qns-client/src/proxy.rs:112`), so a query survives the round trip. Two rows grade that
round trip: `the_address_read_back_from_a_document_url_is_the_one_that_was_typed` requires
`address_of(&format!("/{path}"))` to equal the typed address and `dispatch` on the read-back to
return the same family as `dispatch` on the typed address, and
`a_document_url_handed_to_the_dispatch_is_a_refusal_rather_than_a_mesh_fetch` requires the document
URL itself to be refused with `ProxyError::SchemeUnsupported`. The second row is the reason the
handler calls `address_of` at all: `lucia://localhost/…` is not a scheme the forwarder owns, so
handing the document URL to `dispatch` directly would be a refusal rather than a fetch.

A refusal is an outcome and not an error. `read` returns three variants — `Mesh`, `External` and
`Refused { state }` — which are the three families section 4 names, so a caller cannot hold a family
and a state at once, and `Refused` arrives as `Ok(outcome("refused", "", state))`. That is
acceptance row a13's bundle-half read: the front-end reads one value either way and a refused
address never arrives as a success that loaded nothing. `navigate` resolves the window before it
reads the address, so the label echoed back names a window the binary holds rather than text the
caller sent, which is what makes the hand-built JSON in `outcome` safe without escaping. `close_tab`
refuses the last window with `LAST_WINDOW`, the one state in this file that no crate named, because
closing it would leave a running process with no window and no way to open one from the interface.
`go_back` and `go_forward` call `eval` with `history.back()` and `history.forward()` because tauri
2.13.1 exposes `navigate`, `reload`, `url` and `eval` on a `WebviewWindow` and no history method;
the alternative this rejects is a direct `wry` dependency, which would be a second path to the same
webview and a second version to keep in step with the one tauri-runtime-wry selects.

The handler is an adapter over `serve` and not a second opinion about what a document carries.
`response` puts the policy on every response it returns, whether `serve` wrote it or the handler had
to add it, because `set_csp` reaches only asset-protocol HTML responses
(`tauri-2.13.1/src/manager/mod.rs:456`) and a document served on Lucia's own scheme would otherwise
run with no policy at all. A content type the forwarder stated is a value from outside the process,
so one header the `http` crate cannot represent is dropped while the bytes and the policy are kept;
dropping the whole response instead would leave the request with no answer. No Tauri type reaches
`shell/`, which row a5 grades, and the read was re-taken here: 98 lines of
`cargo tree -p browser-shell --locked` and 0 matching for `tauri`, `wry` or `webkit`.

| Task | Change | Verification read |
| --- | --- | --- |
| #31 The commands and the protocol handler | `src-tauri/src/main.rs` goes from 83 to 363 lines: `LAST_WINDOW` at :35, `outcome` at :52, `Read` and `read` at :62 and :69, `held` at :86, `next_label` at :100, `response` at :119, `document_protocol` at :159, the eight addressing commands at :236 to :328, `list_tabs` corrected at :225, and the handler and eight command names in `main` at :334 and :348. `shell/src/navigate.rs` gains `SCHEME`, `document_url` and `address_of` plus two test rows, 286 to 369 lines. `shell/src/lib.rs` exports `address_of`, `document_url`, `SCHEME` and `CSP`; `CSP` had not been exported and the handler needs it to stamp the refusals. `docs/navigation-plan.md` gains a status paragraph, two paragraphs in the front matter on the compile read and the local check, the command list in section 5, and a status row dated 2026-12-18T20:12:39Z. `ARCHITECTURE.md:27-29` is corrected for the one clause that became false. | `cargo check --manifest-path src-tauri/Cargo.toml --locked --all-targets` reads exit 0 over 0 lines matching `^warning` or `^error` in 1m 10s, with `CARGO_TARGET_DIR` on the root partition because the drive read 244,297,728 B available at 2026-12-18T20:18:13Z. `cargo test -p browser-shell --locked` reads 42 passed, 0 failed, including the two document-URL rows named above. `cargo fmt --all --check` and `cargo fmt --manifest-path src-tauri/Cargo.toml --check` both read exit 0 over 0 lines. `cargo clippy --workspace --all-targets --locked -- -D warnings` reads exit 0 over 0 warning or error lines. `sh tools/shell-render-local.sh` reads PASS over 8 rows with the two card-field breaks each moving the rows named for them. `sh tools/tab-list-local.sh` reads PASS over 4 rows after the `main.rs` edit, each break moving exactly one row. `sh tools/shell-mutants.sh` reads PASS with the control at 42 of 42 tests. `node tools/check-bundle-config.mjs` reads PASS over 12 rows. Row a12's grep reads 0 for `initialization_script` in `src-tauri/src`, row a14 reads 0 card-field names in that directory and 0 `wry` entries in `src-tauri/Cargo.toml`, and row a5 reads 0 matches over 98 lines of the dependency tree. `sh tools/check-no-operator-name.sh` reads PASS over 4 rows, `sh tools/check-licensing.sh` PASS over 6 crates and `sh tools/check-version.sh` PASS. Logs at `$HOME/tmp/bundle-check-nav.log`, `$HOME/tmp/lucia-nav-test3.log`, `$HOME/tmp/fmt-bundle-nav3.log`, `$HOME/tmp/shell-render-nav2.log`, `$HOME/tmp/tab-list-nav.log`, `$HOME/tmp/bundle-config-nav2.log` and `$HOME/tmp/operator-nav3.log`. |

The previous CI run over `c78986e` failed on this file and the failure is recorded rather than fixed
silently. The `tauri bundle (deb)` job reported `error[E0599]: no method named 'window' found for
struct 'tauri::WebviewWindow<R>'` because `list_tabs` called `window.window().title()`. The
`window()` accessor at `tauri-2.13.1/src/webview/mod.rs:1933` is on `Webview<R>` and not on
`WebviewWindow<R>`; the correction is `WebviewWindow::title` at
`tauri-2.13.1/src/webview/webview_window.rs:1979`, which delegates to the window it holds. That was
the first compile read `list_tabs` had ever had, since task #30 landed it with no read on it and the
root workspace excludes `src-tauri` (`Cargo.toml:16`). A local `cargo check` was run for this commit
for the same reason: the nine commands had no read of any kind and pushing them unverified would
have spent the runner on a known-unknown. The drive read 244,297,728 B available, so the target
directory went on the root partition, which read 211,762,561,024 B in the same command, and nothing
under `/mnt/cr8os-data` was written. The bundle job remains the read on the packed artifact.

What this commit does not change. `src/` still holds no tab strip, no address bar and no status row,
so the eleven commands have no front-end that calls them and the owner's report that opening Lucia
shows an ACL entry and nothing else is not yet answered by this commit. Acceptance row a11's second
half and row a13's second claim — that the address bar keeps what was typed — remain unlanded, and
`docs/release-checklist.md` section 8 stays true as written. The status row cannot report a trust
state in this increment: a tab is its own `WebviewWindow`, the grade goes into that window's
document response headers, and the one way back to the front-end would be an initialization script,
which row a12 refuses. `docs/navigation-plan.md` section 7 records that absence rather than leaving
a reader to infer it.

## 2026-12-18 — the front-end half: address bar, tab strip and status row (task #32)

This commit answers the owner's report that opening Lucia showed an ACL entry and nothing else.
`src/index.html` goes from 48 to 70 lines and gains a `nav.browser` element at :12 above the existing
header, holding `ul#tabs` at :13, the address form with `input#typed` and four buttons, and
`p#nav-status` at :29. `src/main.js` goes from 52 to 177 lines and binds those elements to the
commands task #31 landed: `refreshStrip` at :66 calls `list_tabs`, `select` at :74 calls `focus_tab`,
`close` at :81 calls `close_tab` and catches `last-window`, `open` at :96 calls `create_tab` when no
window is selected and `navigate` otherwise, `step` at :129 calls `go_back`, `go_forward` or
`reload`, and `showAddress` at :56 calls `get_url`. `src/styles.css` goes from 205 to 336 lines with
the new element's rules at :132 to :263, using the five hues the page already declares. One piece of
state lives here and nowhere else: `selected` at :38, null before a window is opened and staying null
across a refusal, because a refusal opens no window and deselecting would lose the window the
operator was working in.

`src/render/nav.js` is new, 126 lines, and follows `src/render/cards.js`'s shape: pure functions
reading names the crate decides, beside one function that touches a document. `readOutcome` at :38
requires exactly the three names `FIELDS.outcome` holds and a family in `FAMILIES` at :32, and
returns null for anything else rather than a family of `undefined`. `strip` at :65 reads the two
names and sorts nothing, because `tab_list` already emits ascending label order and a second sort
here would be a second mechanism for one property that could disagree with the first. `barValue` at
:79 returns the typed address for a refusal and null for the two families that load something, which
is acceptance row a13's second claim as a property a row can grade. `statusText` at :92 names the
family and carries a refusal's state. `paintStrip` at :105 builds every entry through `textContent`
or an attribute, so a title carrying markup prints as text. The file holds no origin literal: a
custom-scheme document is `lucia://localhost/…` on Linux and `http://lucia.localhost/…` on Windows,
so the address the binary reports through `get_url` is the only one printed.

The outcome string moved into the crate rather than staying a local function. `shell/src/navigate.rs`
goes from 369 to 479 lines, gaining `Family::name` at :51 and `outcome` at :163 plus three test rows,
and `shell/src/lib.rs:36` exports both. The reason is that a vocabulary stated in two places drifts:
the three family names are now produced by one call that both `Family::refusal` and `outcome` read,
so a row can require that the string a command returns carries the state the dispatch named under the
name the dispatch gave that family. `src-tauri/src/main.rs` then deletes its local `outcome` and
carries the crate's name in `Read`: `read` calls `family.name()` once at :73 and both commands print
`browser_shell::outcome` at :243, :251, :262 and :269, which is what the gate's first two cells count.

The instrument is `tools/nav-front-local.sh`, new and 318 lines, over `tools/nav-front-test.mjs`, new
and 268 lines with ten rows, and a new example `shell/examples/outcome_json.rs`, 68 lines. The
example runs the same two calls `create_tab` and `navigate` run — `dispatch`, then `outcome` over the
family it named — over addresses given on the command line, so the strings under test are ones Rust
wrote rather than fixtures the gate holds. The gate copies the workspace once into a scratch
directory, emits both strings, grades the ten rows over the unedited copy, and then applies six
breaks, each requiring the rows named for it to report a failure and no other row to: `barValue`
returning null for a refusal, `strip` reading `entry.name`, `statusText` dropping the state, the
encoder renaming `family`, two families answering to one name, and `strip` reversing the order it was
given. `tools/check-bundle-config.mjs` now reads `src/render/nav.js` for an inline style beside the
two files it already read, with a fourteenth self-test break named for it, so the module cannot
escape that row by being absent from its list. `package.json` gains `test:nav` and the aggregate
`check` runs it.

| Task | Change | Verification read |
| --- | --- | --- |
| #32 The front-end half | `src/index.html` 48 to 70 lines: the `nav.browser` element at :12 with `ul#tabs` at :13, the address form and `p#nav-status` at :29, and a footer sentence naming the two commands the page reads. `src/main.js` 52 to 177: `OUTSIDE` at :36, `selected` at :38, `showAddress` at :56, `refreshStrip` at :66, `select` at :74, `close` at :81, `open` at :96, `step` at :129. `src/render/nav.js` new, 126 lines, exporting `FIELDS`, `FAMILIES`, `readOutcome`, `strip`, `barValue`, `statusText` and `paintStrip`. `src/styles.css` 205 to 336: `.browser` at :132 through `.browser .report` at :256. `shell/src/navigate.rs` 369 to 479: `Family::name` at :51, `outcome` at :163, three test rows. `shell/src/lib.rs:36` exports `outcome`. `shell/examples/outcome_json.rs` new, 68 lines. `src-tauri/src/main.rs` 363 to 367: the local `outcome` deleted, `read` naming the family at :73, four `browser_shell::outcome` calls. `tools/nav-front-test.mjs` new, 268 lines, ten rows. `tools/nav-front-local.sh` new, 318 lines: two grep cells, a control and six breaks. `tools/check-bundle-config.mjs`: `src/render/nav.js` in `inlineForms` and a fourteenth self-test case. `package.json`: `test:nav`, and it in `check`. Five documents corrected for claims this commit falsified: `ARCHITECTURE.md` Mode A and two table rows, `README.md` "What the bundle does today", `SECURITY.md`'s reason for `0.x`, `docs/browser-shell-plan.md` section 7, and `docs/release-checklist.md` sections 5 and 8. `docs/navigation-plan.md` gains a status row dated 2026-12-18T20:44:37Z, the landed-as text of rows a11 and a13, section 7's instrument sentence and section 8's two table rows. | `sh tools/nav-front-local.sh` reads PASS with exit 0: two grep cells at 4 and 1 matching lines in `src-tauri/src`, control 10 rows green, six breaks each moving exactly the rows named for them. Log `$HOME/tmp/lucia-nav-front-gate.log`. `cargo test -p browser-shell --locked` reads 45 passed, 0 failed. `cargo fmt --all --check` reads exit 0 after `cargo fmt --all` added the trailing newline `shell/examples/outcome_json.rs` lacked. `cargo clippy --workspace --all-targets --locked -- -D warnings` reads exit 0. `cargo check --manifest-path src-tauri/Cargo.toml --locked --all-targets` reads exit 0 in 57.69s. `node tools/check-bundle-config.mjs` reads PASS over 12 rows and its `self-test` PASS over 14 breaks. `sh tools/check-no-operator-name.sh` reads PASS over 4 rows, `sh tools/check-licensing.sh` PASS over 6 crates, `sh tools/check-version.sh` PASS. Browser read, the page served over HTTP on 127.0.0.1:8731: the nav computes as a grid over 41 stylesheet rules with the four buttons present; `paintStrip` over the real tabs emit (125 bytes, sha256 `adc6e723…`) produced three `li.lucia-tab` in the encoder's order alpha, main, zulu, each carrying a focus button with the title as its text and a close button with `aria-label` "Close &lt;title&gt;"; the four outcome strings (464 bytes, sha256 `9a55c2a3…`) read as mesh, external, refused, refused, with `statusText` giving "mesh", "external", "refused: proxy_scheme_unsupported" and "refused: proxy_not_absolute_form", and `barValue` giving null, null, the typed address and the typed address; a selected tab computes a `rgb(0, 204, 255)` border and glow against an unselected `rgb(38, 48, 77)`; the accessibility tree lists all six buttons by name; and the console carries no message. The screenshot read failed with `NATIVE_BROWSER_VIEWPORT_UNAVAILABLE`, so visual appearance is not confirmed from pixels. |

The CI read for task #31's commit is recorded here rather than in that section, because a landing
cannot carry its own read. `gh run view 50380471360` reads `completed` with conclusion `success` over
headSha `f88f13802c7564e132ecc720586337f7865977ed`, 10 jobs and 0 non-success, which is the first
green read on the eleven commands and the protocol handler.

Two defects in this commit's own instrument are recorded rather than fixed silently. The control's
first run failed on `the_strip_prints_one_entry_per_window_the_caller_asked_for` with
`the labels printed are [alpha,main,zulu], the labels asked for are [zulu,main,alpha]`, because the
test compared printed labels against command-line order while `tab_list` emits ascending label order.
The correction is the sorted comparison `tools/tab-list-test.mjs:97-98` already uses, plus a tenth row
`the_strip_prints_the_entries_in_the_order_the_list_gave`: a membership row that sorts both sides
cannot see a reordering, so without it a `strip` that sorted or shuffled would pass every row and
rule 2 in `src/render/nav.js`'s header would be ungraded. The sixth cell's first run then reported two
failing rows instead of one, and the cause was the restore: `cp -a` put the original mtime back, cargo
reads a source's mtime against the build it already has, so the previous cell's binary was reused and
the emit graded was the previous break's. The restore now uses a plain `cp`, which stamps the file
with now, and reads both files back against their pristine copies with `cmp`. The first version of
this script also ended on `echo` without `exit "$fail"`, so a failing run printed FAIL and exited 0;
`tools/tab-list-local.sh` and `tools/shell-render-local.sh` both end on `exit "$fail"` and this one
does now.

What this commit does not change. The bundle has not been built or run on this machine, and the page
was verified by loading it over HTTP with the two emits fetched rather than inside a webview, so the
owner's report is answered by the markup, the renderer and the bindings this commit lands and not by a
run of the packed deb. The compile read is still the `bundle` job of `.github/workflows/ci.yml`. The
status row reports no trust grade for a served document, which `docs/navigation-plan.md` section 7
records, and persistence is still absent. `docs/release-checklist.md` section 8 now names navigation
as landed and persistence as the one absent half; the tag `v0.1.0` remains the owner's to cut. Two
locators in the task #31 section above are now a few lines off, since `src-tauri/src/main.rs` went
from 363 to 367 lines and `shell/src/navigate.rs` from 369 to 479; that section is a dated record and
is not rewritten. `tools/tab-list-local.sh` still has no script in `package.json`, which is pre-existing
and not changed here.

## 2026-12-18 — the mutation gate's named-row count, and the instrument the check chain did not carry (task #33)

The CI read over `cb8ffcb` arrived after that commit was pushed, and it is red in one job of ten. Run
50385470644 completed as a failure with `browser shell mutation rows` at the step `every mutant moves
exactly the rows named for it`, reading `FAIL authority-only-dispatch: 3 rows failed and 2 were named`.
The other nine jobs were green, `tauri bundle (deb)` among them, and that bundle job is the compile read
on the packed artifact which task #32's section above held back for a later filing: the tree compiles and
bundles at `cb8ffcb`. The control in the same run read 45 of 45 tests passing, so the three rows task #32
added to `shell/src/navigate.rs` were in the suite and green.

The third row is reproduced here rather than assumed. A scratch copy under `/tmp` took the same
substitution the cell applies, which replaces the `if forwarder_accepts_scheme(scheme)` block inside the
authority branch with an unconditional `return Family::Mesh`, and `cargo test -p browser-shell --locked
--no-fail-fast` read `test result: FAILED. 42 passed; 3 failed`, naming
`a_registry_name_typed_with_https_is_refused_rather_than_rewritten`,
`every_refusal_names_the_state_the_forwarder_would_have_returned` and
`the_string_a_command_returns_carries_the_name_and_the_state_the_dispatch_named`. That last one is the row
task #32 added at `shell/src/navigate.rs:408`. It lists `https://{NAME}/` among the addresses it reads as
refusals and requires `family.refusal()` to return a state for each, so a dispatch that answers that
address with the mesh family leaves it reading `None` and panicking on an address that loaded nothing. The
row sees the rule it is for; the count the gate named was the stale figure, and the repair is the count
and the name.

No document pins that count, so nothing else changes. `docs/navigation-plan.md:310` says the mutant
`authority-only-dispatch` is the edit row a8 names and states no row count, and `docs/navigation-plan.md:15`
is a dated status paragraph about task #28's two mutants rather than about rows per mutant, so it stays
true as written and is not rewritten.

The gap that let a red run through is the second half of this unit. `npm run check` did not carry
`mutants:shell`: the chain read `fmt:check`, `lint`, `test:version`, `test:bundle`, `test`, `test:cod`,
`test:qns`, `test:engine`, `test:render`, `test:nav` and `test:licensing`, so a change to a test row under
`shell/` could leave the local chain green and CI red, which is what happened. `mutants:shell` is inserted
after `npm test`, the suite its own control reads. The same read shows `test:names` in no chain and in no
CI job: the run over `cb8ffcb` carries a license boundary job and a one release version job and no
operator-name job. That absence is recorded here and not changed, because it is a second gap and this unit
was opened for the first.

What this commit does not change. No file under `shell/src` or `src/` is touched, so the suite task #32
landed is the suite this unit grades. The page is still verified by loading it over HTTP with the two emits
fetched rather than inside a webview, and the proprietary tree's `esu` package is still unbuilt.

| Task | Change | Verification read |
| --- | --- | --- |
| #33 The mutation gate's named-row count | `tools/shell-mutants.sh` raises the `authority-only-dispatch` cell from 2 named rows to 3, adding `navigate::tests::the_string_a_command_returns_carries_the_name_and_the_state_the_dispatch_named`, and its comment names run 50385470644, the row task #32 added and why that row moves; `package.json` `check` gains `npm run mutants:shell` between `npm test` and `npm run test:cod`. | `sh tools/shell-mutants.sh` reads PASS with the control at 45 of 45 and thirteen mutants each moving exactly the rows named, `authority-only-dispatch: 3 rows fail, each named`, exit 0, log `$HOME/tmp/shell-mutants-front.log`. The reproduction read `test result: FAILED. 42 passed; 3 failed` over the three names above. `npm run check` after both edits reads exit 0 over 724 lines and 40,983 bytes, log `$HOME/tmp/npm-check-front-repair.log`: 332 tests passed over 26 `test result:` lines with 0 failed, and PASS for release version, version self-test 6 breaks, bundle config 12 rows, bundle config self-test 14 breaks, shell mutants 45 of 45, shell render 8 rows, nav front-end 10 rows, license boundary 6 crates and licensing 7 of 7. A scan of that log for `^FAIL`, `^error`, `error[` or `failed` reads 26 lines and every one is a `test result: ok. N passed; 0 failed` line. `node tools/check-bundle-identity.mjs` and its `self-test` belong to the proprietary tree and are not run here. |

## 2026-12-18 — the two instruments rows a12 and a14 name, and the gate that ran nowhere (task #34)

`docs/navigation-plan.md` section 8 names one instrument per acceptance row and says where each
runs. Reading that table against the tree showed three of those reads carried by no file. Row a12 is
graded by "a grep over `src-tauri/src` for `initialization_script` ... beside
`tools/shell-render-local.sh:151`", and a scan of every tracked path for that identifier returned two
files, `WORKLOG.md` and `docs/navigation-plan.md`: the read existed in the plan and in prose about
the plan, and in no script. Row a14's third claim, that `src-tauri/Cargo.toml` names no `wry`
dependency, was read by no script; its first two reads run, under `npm run test:render` and
`npm run test:bundle`. Row a11's first instrument, `tools/tab-list-local.sh`, is 234 lines and is
named by no script in `package.json` and by no job in `.github/workflows/ci.yml`, so it had been
written and never run.

Row a12 lands as `tools/document-webview-local.sh`, 149 lines, three reads and no compile. The first
counts `initialization_script` over `src-tauri/src` and requires zero, counted over the directory
rather than over a glob of `*.rs`, so a source file added under that directory later is counted
without this script changing. One variable `PATTERN` serves all three reads, so no read can drift
from another. The second control copies `src-tauri/src` under TMPDIR and appends the call to the one
builder chain the tree holds, `create_tab` at `src-tauri/src/main.rs:247-249`, which opens a typed
address in a window the binary does not hold yet; the copy is not compiled, and the read is that the
grep counts the edit this row refuses. The third reads the tauri version `src-tauri/Cargo.lock`
pins, finds that crate's source under CARGO_HOME and requires `pub fn initialization_script(` to be
declared in its `src/webview/mod.rs`.

The plan's a12 text described the control as "the app page's own count", and that is not what landed.
The reason is recorded in the plan rather than left as an intention: a count taken in a place this
tree expects to match still leaves the pattern free to be mistyped, because the injected copy carries
whatever string the script writes. Both controls were read against an edited copy of the tree rather
than assumed. On the unedited tree all three read green and the third names `src/webview/mod.rs:1043`,
the line the plan cites. With `.initialization_script("window.__luciaBridge = 1")` appended to
`create_tab`, the first row reads FAIL at `src-tauri/src/main.rs:249` and the run exits 1. With
`PATTERN` spelled `initialisation_script`, the first two rows stay green and the third reads FAIL,
which is the case the third read exists for: without it a mistyped pattern would satisfy the zero
count forever. When the registry holds no copy of the pinned version the third row reports the path
it could not read instead of passing, because an unread control is a gap in the grade and not a pass.

Row a14's third read lands in `tools/check-bundle-config.mjs` as `manifest-names-no-wry-dependency`,
beside the two rows that already ran there. A new reader `dependencyKeys` returns the keys written
under `[dependencies]`, or null when the table is absent, using the same line reader as
`profileRelease` and for the same reason: the tree carries no TOML dependency, and what the row reads
is Cargo's own rule about which table a dependency is written in. A manifest declaring no
`[dependencies]` table reports that the read is not graded rather than passing it. The script's
self-test gains the case `manifest-takes-wry-directly`, which appends
`wry = { version = "2", features = [] }` to the copied manifest, and its header now reads fifteen
breaks with three of them editing the bundle manifest. The gate reads 13 rows. The bundle job of
`.github/workflows/ci.yml` runs this script, so the third read runs on the runner as well as locally;
row a12's script stays local, by the plan's section 8.

`package.json` gains `test:tabs` and `test:webview`, and `check` carries both between `test:render`
and `test:nav`. `test:names` is still in no chain and in no CI job; task #33 recorded that absence
and this unit does not change it, because it is a different gate's gap.

One frozen record is corrected here and not rewritten. Task #33's section ends with "the proprietary
tree's `esu` package is still unbuilt", and that is wrong: a depth-limited `find` above the
target-triple directory reported nothing while the artifacts sat under
`src-tauri/target/x86_64-unknown-linux-gnu/release/bundle/`. The reads of 2026-12-18: release
`v1.2.0` on `aevov/luci-browser` is not a draft, is named "Luci Browser v1.2.0", was published
2026-12-16T12:54:46Z and carries four assets; `esu_1.2.0_amd64.deb` is 74,032,202 bytes published and
74,032,202 bytes on this host with sha256
`96a8a6c932a06895521279ff9e273015dae77f6ba7b3b21b056f57f7535f81bf`, and
`esu_1.2.0_amd64.AppImage` is 233,777,656 bytes on both sides with sha256
`d743061842360d06a37a4180f42ecf0076f30ba9f124b5f3226c3fd877d0b84f`. Tag `v1.2.0` is `0782aae`, an
ancestor of the commit the packages were built from, `384f882`, and 3 commits behind it; `origin/main`
is `1986041`, 10 commits ahead of the build commit and 13 ahead of the tag. On this host
`luci-browser` 1.1.0 is installed, `esu` is not, and `/usr/bin/esu` is absent. The dated section is
left as written and this paragraph is the correction.

What this commit does not change. No file under `shell/src`, `crates/` or `src-tauri/src` is touched,
so the workspace suite grades the source task #33 landed, and the 332 tests it passes are the same 332
that section's read reported. The page is still verified by loading it over HTTP with the two emits
fetched rather than inside a webview. The installed `luci-browser` 1.1.0 is untouched and `esu` is not
installed: the deb declares `Conflicts: luci-browser` and `Replaces: luci-browser`, so installing it
removes that package, and that step needs the owner's decision and root. The drive read 237,735,936
bytes available and `/` read 209,642,889,216 bytes in the same command as the tab-list run, so its
scratch went to the default TMPDIR on `/` and the gate took 18.8 seconds.

| Task | Change | Verification read |
| --- | --- | --- |
| #34 The instruments rows a12 and a14 name | New `tools/document-webview-local.sh`, 149 lines, reading row a12 in three rows with one `PATTERN` serving all three. `tools/check-bundle-config.mjs` gains `dependencyKeys`, the row `manifest-names-no-wry-dependency` and the self-test case `manifest-takes-wry-directly`, and its header reads fifteen breaks. `package.json` gains `test:tabs` and `test:webview`, and `check` carries both between `test:render` and `test:nav`. `docs/navigation-plan.md` records where a11, a12 and a14 land, replaces a12's described control with the one that landed and why, corrects a14's two stale line citations to `:230` and `:66`, and updates the section 8 table. | `dash tools/document-webview-local.sh` reads three `ok` lines and PASS, exit 0, the third naming `src/webview/mod.rs:1043`. Against a copy of the tree with the call appended to `create_tab`, the first row reads FAIL at `src-tauri/src/main.rs:249` and exit 1; against a copy with `PATTERN` spelled `initialisation_script`, rows one and two read `ok` and the third reads FAIL, exit 1. `node tools/check-bundle-config.mjs` reads PASS over 13 rows, exit 0, and its `self-test` reads PASS over 15 breaks each tripping the row named for it and no other, exit 0. `sh tools/tab-list-local.sh` reads PASS with the control at 4 rows and three breaks each moving one named row, exit 0, 18.8 s. `npm run check` over this tree reads CHECK_RC=0 over 716 lines and 40,188 bytes, log `$HOME/tmp/npm-check-task34.log`: 332 tests passed over 26 `test result:` lines with 0 failed, and PASS for release version, version self-test 6 breaks, bundle config 13 rows, bundle config self-test 15 breaks, shell mutants 45 of 45, shell render 8 rows, tab list 4 rows, document webview 3 rows, nav front-end 10 rows, license boundary 6 crates and licensing 7 of 7. A scan of that log for `^FAIL`, `^error` or `error[` reads no line, and the three lines matching `panicked` are the test name `tests::malformed_json_is_reported_not_panicked ... ok`. The rooted scan `git ls-files -z \| xargs -0 grep -c initialization_script` read two files before this commit, both prose, and `grep -n wry src-tauri/Cargo.toml` read no line, rc 1. |

## 2026-12-18 — the two citations task #34's own edit moved, and one false clause in the checker's comment (task #34, continued)

Task #34 added `dependencyKeys` and the row `manifest-names-no-wry-dependency` to
`tools/check-bundle-config.mjs`, which moved every line below the insertion point down. Two
citations in `docs/navigation-plan.md` then named lines that no longer held what they said:
`:190` cited `:64` for the `CSP_SOURCES` constant, which now sits at `:66`, and `:292` cited
`:268-293` for the `capability-window-labels-resolve` block, which now runs `:345-370`. A third
citation written in the same commit, `:395`, names `:230` and `:66` and was correct when written;
it reads correct now and was not touched. The defect is mine and it is the ordinary cost of
editing a file other documents cite by line: the edit is right and the pointers to it are stale.

The repair was read against the file rather than against the numbers I remembered. `sed -n
'66p;230p;345p;370p' tools/check-bundle-config.mjs` prints `const CSP_SOURCES = new Set(...)`,
`emit("csp-names-no-remote-origin", cspProblem);`, `const capDir = join(root,
"src-tauri/capabilities");` and `);`, which is what each citation claims those lines hold. The
comment edit below that constant was written to the same three lines it replaced, so it moves no
anchor: the file reads 569 lines before the commit and 569 after, and `:66`, `:230` and `:345-370`
are the same numbers on both sides. A first draft of that comment ran to four lines and was
rewritten to three for exactly this reason, since a one-line growth would have made `:190` and
`:395` stale again in the same commit that repaired them.

The false clause is the one that mattered more than the citations. The comment above `CSP_SOURCES`
said the front-end "has no address bar", and task #32 landed one: `src/index.html` carries `#address`,
`#typed` and the three step buttons, and `src/main.js:111-112` hands the typed text to
`invoke("create_tab")` or `invoke("navigate")` rather than to the network. The row's conclusion is
unaffected and was re-read rather than assumed: `grep -Rnw` over `src/` for `fetch`,
`XMLHttpRequest`, `WebSocket`, `EventSource` and `importScripts` returns 0 lines, so the page still
requests no remote origin of its own and the five tokens remain the whole set it needs. What was
wrong was the stated reason, and a reader who graded that row against the comment would be grading
a page that is no longer in the tree. The comment now names what the page does.

`WORKLOG.md:409` cites `tools/check-bundle-config.mjs:64`. That section is dated and closed, so it
is not rewritten; its citation reads one line above the constant it names. This section is the
correction, and the next reader who follows that pointer should read `:66`.

What this commit does not change. No file under `shell/src`, `crates/`, `src-tauri/src` or `src/` is
touched, and no gate's logic changes: the whole diff is one comment and two prose citations, four
lines replaced by four lines. The installed `luci-browser` 1.1.0 is untouched and `esu` is still not
installed, so the owner's decision about replacing one with the other is still open, as are the two
decisions `docs/navigation-plan.md` records about the scheme rule and about rewriting a document's
subresources.

The read that closes task #34. CI run `50390594014` over `dfc0be6` completed success: all ten jobs,
including `tauri bundle (deb)`, which is the only compile read on `src-tauri` because that directory
declares its own workspace at `src-tauri/Cargo.toml:1` and root `cargo test --workspace` never
resolves it. Task #34's board row recorded this run as `in_progress` at the time of that append;
this sentence is the completed read.

| Task | Change | Verification read |
| --- | --- | --- |
| #34 continued The citations its own edit moved | `docs/navigation-plan.md:190` reads `tools/check-bundle-config.mjs:66` where it read `:64`, and `:292` reads `:345-370` where it read `:268-293`. `tools/check-bundle-config.mjs:63-65` no longer says the front-end has no address bar; it says the page loads one same-origin page, hands the address bar's text to `invoke` instead of to the network, and reaches Rust by IPC. No other file changes. | `sed -n '66p;230p;345p;370p' tools/check-bundle-config.mjs` prints the constant, the `csp-names-no-remote-origin` emit, the capability block's first line and its closing `);`, so each citation resolves to what it claims. `wc -l` reads 569 before and after the comment edit, and a `grep -rn "check-bundle-config\.mjs:[0-9]"` over the tree reads four citations: three in the plan at `:66`, `:230` and `:345-370`, all resolving, and one in this file at `:409`, which is the dated record left frozen. `grep -Rnw` over `src/` for the five network entry points reads 0 lines, which is the read that keeps row a14's conclusion true after the address bar landed. `npm run test:bundle` reads PASS over 13 rows and PASS over 15 self-test breaks, exit 0. `sh tools/check-no-operator-name.sh` reads PASS over 4 rows, exit 0. `gh run view 50390594014 --json status,conclusion,jobs` reads `{"conclusion":"success"}` with ten jobs all `success`, including `tauri bundle (deb)`. The drive source read `/dev/sda1` and `/` read 209,651,081,216 bytes available in the same command as the stamp above; no build ran, so no scratch was redirected. |

## 2026-12-18 — the COD conductor integration plan (task #35)

`docs/release-checklist.md` section 8 names three things a `0.1.x` release does not claim: navigation,
persistence, and what a live conductor read needs. The first landed with tasks #28 to #34. The second
is task #15 and waits on the storage tier recorded in `docs/browser-shell-plan.md` section 6. The
third is this task's subject, and the survey behind it read a fact the checklist does not record: the
conductor path is not merely unread by a live conductor, it is unreachable from the browser at all.
`shell/src/cod.rs` is exported at `shell/src/lib.rs:34` and graded by six rows of the shell suite and
two mutants, and no command in `src-tauri/src/main.rs` calls it.

`docs/cod-integration-plan.md` is new, 277 lines over eight sections. Section 1 reads the tree as it
stands: the path, the reader's three refusals, the eleven commands the bundle exposes, and the host
survey — a derived registry is served under the operator's sites root, its size differs from the
canonical file the sync tool derives it from, and no loopback HTTP endpoint answers that route today,
so a live read would fail at the connection and not at verification. Section 2 tabulates the three
arguments `resolve_conductor` takes and why none of them is a value this repository can hold. Section
3 records the three decisions those reads force, and the first is the owner's: where the registry
digest comes from. Section 4 is the rule about what the page may print, which separates the `cip` —
an identifier whose grammar section 5.4 already states and whose values the committed fixture carries
— from `cod_url`, a mesh URL the page must not render. Section 5 is what changes per directory,
including that `shell/src/` changes nothing and that a new `shell/examples/cod_json.rs` binds an
ephemeral loopback port as the module's own listener does. Section 6 is acceptance rows a15 to a19,
each naming the edit that fails it. Section 7 is what the increment does not do. Section 8 maps each
row to its instrument and to where it runs.

| Task | Change | Verification read |
| --- | --- | --- |
| #35 The COD conductor integration plan | `docs/cod-integration-plan.md` is new, 277 lines. No file under `shell/`, `crates/`, `src/`, `src-tauri/` or `tools/` changes, and no code lands. The plan takes the operator typing the digest as this increment's pin source and records a release recording it as the follow-up, and it refuses the third option — a digest read from a file beside the registry — as circular, which is the failure PROTOCOLS.md section 5.6 rule 1 exists to prevent. | Every line citation was read back against its source before the commit: `shell/src/lib.rs:34` for the export, `shell/src/cod.rs:27` for the enum, `:50` for the `Some(pin)` call, `:284` for the ephemeral listener and `:74-78` for the fixture's own statement that it carries no production conductor identity; `crates/cod-client/src/gateway.rs:26` for `fetch_registry`, `:65` for the scheme refusal, `:86-87` for the URL's loopback check and `:109-110` for the resolved address's; the eleven command line numbers in `src-tauri/src/main.rs` and the `expect` at `:150`; and `src-tauri/Cargo.toml:1` for the workspace split. The absence read is a word-boundary one: `grep -rnw cod src-tauri/src/` and `grep -rnw cod src/` each return 0 lines, while the substring reads return 1 and 6 and are all inside longer words ("accepted", "code", "encoder"), so the plan records both readings rather than the one that looks like a hit. The host survey read the derived registry at 6,285 bytes and the canonical file at 7,494, and probed five loopback ports for `/cod/registry.json`, reading 404 at three, 401 at a fourth and a refused connection at a fifth; no path and no digest is recorded in the plan, because the repository carries neither and a digest written here would be a pin the next re-derivation does not match. `sh tools/check-no-operator-name.sh` reads PASS over 4 rows with the new file in the tracked set. The house-rule reads over the plan return 0 bold spans, 0 lines matching the banned figurative words, 0 SPDX lines and 0 occurrences of the confidential path strings, at 277 lines. |

What this plan does not decide. Where the registry digest a read is verified under comes from: the
operator typing it into the window, a release of this repository recording it, or a file beside the
registry the gateway serves. The plan takes the first because it lands inside the bundle without a
release process and because a wrong digest is refused rather than accepted, and it refuses the third
as circular. The second is recorded as the follow-up and changes where the operator reads the digest
from, not what the code checks, so row a15 is the same row under either. Whether a live conductor read
ships is also undecided and is not this increment's: it needs a gateway the operator starts, a digest
from an independent record, and an instrument of the shape `tools/qns-live-read.sh` already holds. No
row in section 6 needs that gateway, so every one of them is readable on this machine; the compile
read belongs to the `bundle` job of `.github/workflows/ci.yml`, by the owner's standing instruction
to keep builds off this host.


## 2026-12-18 — the bundle command, the serialiser it could not hold alone, and a gate that exited 0 on a FAIL (task #37)

`docs/cod-integration-plan.md` section 5 said `shell/src/` changes nothing, on the reasoning that the
conductor path was already exported and graded. Landing the command found the reason that sentence is
wrong, and the reason is about the `state` field rather than about the registry document. A refusal's
state is `cod_client::Error`'s `Display` rendering, and of the nineteen branches at
`crates/cod-client/src/lib.rs:73-112` ten carry a literal quote character: eight debug-format a value
and two quote a field name, so `MissingCoordinate` renders
`registry has no non-empty "coordinate" field`. Every other command in the bundle builds its reply
with `format!`, and splicing that text into a quoted JSON field ends the field early, so the page's
`JSON.parse` rejects the whole reply and the refusal an operator needs to see is the one that cannot
be printed. The reply is therefore built by `serde_json::json!` in a new `browser_shell::cod_outcome`,
and the function lives in `shell/src/` rather than in the command because a serialiser the command held
alone would let `shell/examples/cod_json.rs` grade a string the command does not return. The example
and the command now call one function, so the example's output is evidence about the command's output
and not about a similar one.

| Task | Change | Verification read |
| --- | --- | --- |
| #37 The bundle command, the serialiser and the two mutants | `shell/src/cod.rs` goes from 530 to 631 lines: `cod_outcome`, and the row `cod::tests::the_string_a_command_returns_carries_three_fields_and_no_document_text`, which reads the key set of all three variants and then reads three `Error` values whose rendered text carries a quote, so the escaping claim has a control rather than only an assertion. `shell/src/lib.rs:34` exports it beside `resolve_conductor` and `CodOutcome`. `shell/examples/cod_json.rs` is new, 241 lines: it binds an ephemeral loopback port, substitutes each fixture `cip` into the registry grammar `^cip-[a-z0-9]+$`, serves one clean document and one with every `cip` in `kvDegraded`, computes each digest over the bytes it serves at run time, and prints one JSON object per case in the order the command runs the two calls. `src-tauri/src/main.rs` goes from 367 to 387 lines: line 3 reads twelve, `resolve_conductor(url, pin, key)` is appended after `get_url` at `:348` so the eleven line numbers section 1 cites are unchanged, and the handler list ends with it. `tools/shell-mutants.sh` goes from 510 to 561 lines: two mutants, `cod-outcome-family-renamed` and `cod-outcome-built-by-format`, and the exit-code repair the paragraph below records. `docs/cod-integration-plan.md` goes from 299 to 384 lines as the second amendment, in sections 1, 2, 4, 5, 6 and 8. `README.md` gains 4 lines and `ARCHITECTURE.md` changes 3 lines without moving one: both read twelve commands and name `resolve_conductor`, and `ARCHITECTURE.md:33` no longer says the path returns a URL no command consumes. `docs/navigation-plan.md:109` changes one word and no line moves. | `cargo fmt --all --check` and `cargo fmt --manifest-path src-tauri/Cargo.toml --check` both exit 0 over 0 lines. `cargo test -p browser-shell --locked` reads 46 passed, 0 failed over 2 `test result:` lines, the new row among them. `cargo run -q -p browser-shell --example cod_json --locked` reads `cod_json: 11 cases over 8 keys, payload 1637 bytes` and exits 0; the payload parses as 11 entries, every `outcome` parses, all 11 carry exactly the key set `cip,family,state`, and the families read 8 `resolved`, 1 `unhomed` and 2 `refused`. The `loopback-refused` state reads `registry URL host \"192.0.2.1\" is not loopback; refusing to fetch` with the quotes escaped, which is the reading that separates `serde_json` from `format!` on this payload rather than on a claim. `cargo clippy --workspace --all-targets --locked -- -D warnings` exits 0 over 0 lines matching `^warning` or `^error`. `cargo check --manifest-path src-tauri/Cargo.toml --locked --all-targets` exits 0 over 0 warning or error lines in 0.86s. `sh tools/shell-mutants.sh` reads PASS with the control at 46 of 46 and 14 mutants each moving exactly the rows named, exit 0, including `ok cod-outcome-family-renamed: 1 rows fail, each named` and `ok cod-outcome-built-by-format: 1 rows fail, each named`. Row a19's reads hold: `grep -rnE '[0-9a-fA-F]{64}'` over `src/`, `shell/` and `src-tauri/src/` reads 0 lines and `git ls-files` carries no path named `registry.json`, so no digest literal is committed; the example's digests are computed at run time and appear only in the log. The build ran on the root partition: the drive source read `/dev/sda1` with 234,438,656 B available and `/` read 207,768,412,160 B in the same command as the stamp 2026-12-18T22:07:43Z, so `CARGO_TARGET_DIR` and `TMPDIR` were both set to `$HOME/tmp`. Logs at `$HOME/tmp/lucia-cod-verify/rust.log` and `$HOME/tmp/lucia-cod-verify/mutants.log`. CI run 50394820813 for the parent tip `9a6ed55` reads `success` over ten jobs, including `tauri bundle (deb)` and `browser shell mutation rows`. |
| #36 The pin-source ruling, filed late | `9a6ed55` changed one file and added no row here, so this row is the record that commit owed: the owner's ruling of 2026-12-18 that the operator types the registry digest into the window each session, written into section 3 with the two options it passed over and the third refused as circular, and `cod_url` taken out of the fields the command returns because the value is the registry document's unvalidated `codEntry` text in front of a `cip` and no caller in this tree reads it. | `git show --stat 9a6ed55` reads 1 file changed, 54 insertions and 32 deletions, all in `docs/cod-integration-plan.md`. `git show 9a6ed55:docs/cod-integration-plan.md \| wc -l` reads 299, which is the count the second amendment starts from and the count `git show HEAD:` reads for the same path. No code read was owed by that commit, since no code changed in it. |

A defect in the mutation gate, found while adding to it and repaired in this commit.
`tools/shell-mutants.sh` ended in an `echo`, so a run that printed `FAIL` exited 0, and
`npm run check` chains the script — the chain would have gone on past a broken row. Measured both ways
with `fail=1`: the verdict block alone prints `FAIL` and exits 0, and with `[ "$fail" -eq 0 ] || exit 1`
at `:561` the same block exits 1. The repair is one line and it is why the PASS above can be read as a
verdict rather than as a print.

What this commit does not change, and what its own edit moved. Three reads are recorded rather than
repaired.

- `WORKLOG.md:565` cites the handler and the command names in `main` at `:334` and `:348`. `main()` is
  at `:353` now, because the new command added 20 lines to `src-tauri/src/main.rs`. That row is a dated
  record and stays frozen; this bullet names the move.
- `docs/browser-shell-plan.md:46` cites `README.md:73` and `ARCHITECTURE.md:50` as recording that there
  is no front-end in the repository. Neither citation was created by this task and both were already
  stale: `README.md:73` reads "Results are on the Actions tab." and `ARCHITECTURE.md:50` is a blank
  line. The sentence at `:44-46` is also false now that `src/` exists. Repairing two line numbers would
  leave the false claim standing, and the claim belongs to the plan that owns it, so it is named here
  and not fixed.
- `docs/navigation-plan.md:109` said the bundle "is eleven commands". That section is explicitly about
  the state the plan was written against, so the word changed to "stood" and no line moved: `wc -l`
  reads 456 before and after, and the dated rows citing that file at `:15`, `:190`, `:292` and `:310`
  still resolve.

The front-end half is task #38 and is not in this commit. No file under `src/` changes, so no field
calls `resolve_conductor` yet, rows a15 to a19 have no instrument for their front-end reads, and
`tools/cod-front-local.sh` and `tools/cod-front-test.mjs` are still to land. The bundle command is
reachable from the invoke list and from the example, and not from a click.

## 2026-12-18 — the conductor row, the reader that could not be shared, and three instrument defects landing found (task #38)

The front-end half of the COD increment landed over thirteen paths, and three of the defects it found
were in the instruments rather than in the page. The renderer could not be a call to
`src/render/nav.js`'s `readOutcome`: that function refuses a key set of `family`, `label` and `state`
and a family list of `mesh`, `external` and `refused`, and this reply carries `cip` with two of its
three families absent from that list, so `readOutcome` returns null for every one of them and the
single shared word `refused` is a spelling overlap and not a shared value. `src/render/cod.js` is
therefore its own reader. Row a17's first read then failed on the page's own comment: the rule-2 note
in that file named the field the row refuses, so `grep -REwn cod_url src/` read 1 on a file that
prints no address. The comment was reworded and no line moved, rather than the read narrowed, because
a narrowed read would have stopped grading the file the row is about. The a15 call-site read then read
0 over a tree that carries the call: `grep -REn 'browser_shell::resolve_conductor('` is an ERE pattern
and an unescaped `(` opens a group, grep errored, and the `2>/dev/null` in the helper turned the error
into a zero, so escaping the parenthesis was the repair and not relaxing the read. The third defect is
in POSIX sh, which has no `local`: the helper `check_copy` in `tools/cod-rows-local.sh` took its
parameters positionally, so its second parameter overwrote the caller's loop variable and copies 2 to
4 compared against `the-plant` on every iteration, reporting false failures on three controls that had
in fact applied. Every parameter in that helper is now prefixed `copy_`, the reason is a comment in
the file, and the plant counter moved to a separate `slot` variable because `fired + 1` reuses a slot
when a plant fails.

| Task | Change | Verification read |
| --- | --- | --- |
| #38 The front-end half | `src/render/cod.js` is new, 87 lines: `FIELDS`, `FAMILIES`, `readCod`, `codText` and `codState`, with a header comment carrying the three rules and the reason the file is not a call to `readOutcome`. `src/index.html` goes from 70 to 108 lines: `<section class="conductor">` at `:51` holds a three-field form at `:53` — gateway, registry digest, share key, all three empty on load — and the output row `#cod-status` at `:83`, between the canvas and the mesh section at `:86`. `src/main.js` goes from 177 to 229 lines: the import at `:16`, the element reads at `:32`, `resolveConductor` at `:159` which trims all three fields, refuses an empty one before any call and clears none of them whatever the reply said, and the submit binding at `:214`. `src/styles.css` gains 62 lines and removes none. `package.json` gains `test:codfront` and carries it in `check` between `test:webview` and `test:nav`, which keeps section 5's own claim about the ordering true without editing section 5. `tools/check-bundle-config.mjs` gains `src/render/cod.js` in `inlineForms` and one self-test case, `conductor-paints-an-inline-style`, which is what shows that path reads the file rather than passing because the file holds no DOM code today. | `node tools/check-bundle-config.mjs` reads PASS over 13 rows and its self-test PASS over 16 breaks. `sh tools/cod-front-local.sh` reads PASS and exits 0: the page imports `./render/cod.js`, 1 matching line in `src-tauri/src` calls `browser_shell::cod_outcome`, the read over that pattern falls to 0 on a copy carrying a `format!`-built reply while that copy still carries 1 call, the control reads 11 rows over the emitted payload, and the four breaks move 1, 1, 2 and 3 rows each named. `sh tools/document-webview-local.sh` still reads PASS over 3 rows. `cargo test -p browser-shell --locked` reads 46 passed, 0 failed. The page was not opened in a window: building the bundle locally is the owner's standing instruction to avoid, so no figure in this row is a visual read and the renderer is graded headlessly over the JSON `shell/examples/cod_json.rs` emits. |
| #38 The four row instruments and the check wiring | `tools/cod-front-test.mjs` is new, 336 lines and 11 rows. Seven read the reply with their own `JSON.parse` and grade what the command returned; four read it through `src/render/cod.js` and grade what the page reads, so a renderer that refuses a family the command sent fails its own rows and leaves the emit's rows green. Row 11 feeds three strings that are not from the payload, the third being the navigation outcome shape, which is the claim `src/render/nav.js` cannot grade. `tools/cod-front-local.sh` is new, 281 lines: 7 cells and one compile, with `CARGO_TARGET_DIR` under `TMPDIR`. `tools/cod-rows-local.sh` is new, 372 lines and 42 reads with no compiler: 7 for a15, 7 for a17, 21 for a18 and 7 for a19, each read carrying a control that plants the edit the row refuses in a scratch copy. Two reads were scoped after measuring rather than by assumption: a17's third read is `awk '/^pub fn cod_outcome/,/^}/'` because the token appears on eight lines of `shell/src/cod.rs` the row does not refuse, and a17's first read is a word match because the eight lines it does refuse include the renderer's comment. a18 refuses four patterns and not the bare word `localhost`, which reads 4 today on lines describing a custom-scheme origin. `docs/cod-integration-plan.md` goes from 384 to 459 lines as the third amendment: section 1's front-end paragraph in the present tense with the current reads, section 4's citation repaired, section 5 naming the gate and the 42 reads, sections 6 and 8 updated, and section 9 new. `README.md`, `ARCHITECTURE.md` and `CONTRIBUTING.md` describe the conductor row and the four local-only gates, and CONTRIBUTING item 6's figures are repaired to thirteen rows and sixteen breaks, the counts its own instrument prints. | `TMPDIR=$HOME/tmp/lucia-cod-scratch sh tools/cod-rows-local.sh` reads 42 `ok` lines and PASS, exit 0, including `the-front-end-names-no-cod-url-field: 0`, `the-page-names-no-localhost-url: 0`, `the-page-names-no-64-character-hex-string: 0`, `the-four-controls-applied: 4` and `the-control-plants-both-files: 2`. `sh tools/shell-mutants.sh` reads PASS with the control at 46 of 46 and 14 mutants each moving exactly the rows named, exit 0, the four COD mutants among them at 2, 1, 1 and 1 rows. `sh tools/shell-render-local.sh` reads PASS over 8 rows, `sh tools/tab-list-local.sh` over 4 and `sh tools/nav-front-local.sh` over 10. `cargo test --workspace --locked` reads 183 passed, 0 failed over 14 `test result:` lines. `cargo clippy --workspace --all-targets --locked -- -D warnings` reads 0 lines matching `^warning` or `^error`. `cargo check --manifest-path src-tauri/Cargo.toml` finishes in 1m 47s with no warning line. `cargo fmt --all --check` exits 0. `sh tools/check-no-operator-name.sh` reads PASS over 4 rows. The build ran on the root partition: at the stamp 2026-12-18T22:45:08Z the drive source read `/dev/sda1` with 234,336,256 B available and `/` read 205,475,004,416 B, so `TMPDIR` was `$HOME/tmp/lucia-cod-scratch`. Logs at `$HOME/tmp/lucia-cod-scratch/verify.log`, `mutants-full.log`, `front-gates.log` and `rows-renamed.log`. |

What the frozen row above now covers. The task #37 section ends by recording that rows a15 to a19 had
no instrument for their front-end reads and that the bundle command was reachable from the invoke list
and from the example and not from a click. Both are closed here: a16 is read by
`tools/cod-front-test.mjs` over the emit, a15, a17, a18 and a19 by `tools/cod-rows-local.sh`, and the
command is reachable from a click through `#conductor-form`. That section stays as written and this
paragraph is the record it owed.

Two citations moved by this landing and are named in section 9 of the plan rather than repaired here.
`docs/navigation-plan.md:117` cites `src/main.js:16` for the `window.__TAURI__.core.invoke` read, which
is at `:39` now, and `WORKLOG.md:826` cites `src/main.js:111-112` for the typed text handed to
`create_tab` or `navigate`, which is at `:119-120` now. Both are dated records and stay frozen. The
citation this landing did repair is section 4's, where `src/main.js:122` became `:130`.

What is still open after this commit is section 7 of the plan and is unchanged by it: no signing key in
the page, no remote persistence, a resolved conductor held by the page for one call, and the two scheme
decisions `docs/navigation-plan.md` section 7 records. Neither half of `npm run test:codfront` runs in
CI, so the compile read for the deb is the `bundle` job and the front-end reads are this machine's.

## 2026-12-18 — the row split the conductor test's own comment misassigned (task #38, continued)

The task #38 row above carries a figure its own instrument contradicts. `tools/cod-front-test.mjs`'s
header comment said rows 3 to 8 read the reply with their own `JSON.parse` and rows 4, 9, 10 and 11
read it through `src/render/cod.js`. Row 4 is in both lists and rows 1, 2 and 8 are in neither. The
split was measured off each row's body rather than assumed: rows 3, 5, 6 and 7 call `rawOutcome`;
rows 4 and 11 call the renderer alone; rows 9 and 10 call both, taking the expected text from the
parse and the printed text from the renderer; and rows 1, 2 and 8 call neither, one grading the file's
bytes against the report, one grading the report's key count and one grading that no case carries a
field name the page must not read. The comment now carries that split and names the rows a renderer
defect fails, 4, 9, 10 and 11, and the rows the same defect leaves green, 3, 5, 6 and 7.

The same figure was carried into section 9's table in `docs/cod-integration-plan.md`, and that row is
repaired here: it now reads four parse the reply and grade what the command returned, two read it
through `src/render/cod.js` alone, two read both, and three read neither. The task #38 row above is a
dated record and stays as written; this section is the correction it owed. The plan reads 460 lines
after the repair where that row recorded 459 at the commit, because the paragraph the repair added
about the worklog row is one line longer than the sentence it replaced.

Reads, run after the repair rather than carried over from before it. `sh tools/cod-front-local.sh`
reads PASS and exits 0 over the edited file: 11 rows on the control, listed by name, and the four
renderer breaks moving 1, 1, 2 and 3 rows each named. `wc -l tools/cod-front-test.mjs` reads 340, up
from 336, the four added comment lines. `docs/cod-integration-plan.md` reads 460 lines and its section
9 table carries 4 pipes in every row. CI run 50405092664 for the tip `191a75c` reads `completed
success` over ten jobs, `tauri bundle (deb)` among them, which is the compile read for the deb and the
only place the bundle is built.

## 2026-12-18 — the documents' own claims, and the instrument that reads them (task #14)

Task #14's criterion is that every published document states the capability surface the tests grade and
that no claim in `README.md` or `ARCHITECTURE.md` runs ahead of the code. Reading the two documents
against the tree found five claims that did not hold. Four repairs are line-neutral in
`ARCHITECTURE.md`, which reads 87 lines before and after; the fifth adds lines to `README.md`.

- `ARCHITECTURE.md:17-19` said the spatial canvas was the half with code in this repository and that
  Mode A is a design. That has been false since task #32: `src/index.html` holds the tab strip, the
  address bar, the status row and the conductor section, and `src/main.js` binds each of them to a
  command the binary registers. The three lines now name both modes as code in the tree and state that
  neither persists a layout, which task #15 has not landed.
- `ARCHITECTURE.md:29` said `src/main.js` binds the three widgets to `list_tabs` and the nine window
  commands. `list_tabs` is one of the nine, so the phrase named ten. It now names the nine and points
  at `README.md` for the list rather than restating a total, because the twelfth command is not a
  window command and a second figure here would be a second thing to keep in step.
- `ARCHITECTURE.md:72`'s path table named `src/render/nav.js` and not `src/render/cod.js`, which task
  #38 added.
- `README.md:34-36` said two aliases run Node directly and named `tools/shell-render-test.mjs` for
  `test:render`. Measured off `package.json`: exactly one alias carries `node` in its command,
  `test:bundle`; twelve carry `sh tools/`; eight call `cargo`; and `check` chains fifteen aliases plus
  `npm test`. The bullet now states that split without a script count, because a count of scripts goes
  stale on the next alias and no instrument reads it. The bullet keeps its five lines, so the Tauri
  route at `:39-42` did not move.
- `README.md:69-77` said "Every check above also runs in CI". False in both directions: four aliases
  run on this machine and in no job, `npm run check` itself is in no job, and no job count was stated.
  The paragraph now names seven jobs, says each runs its own script rather than an alias, and leaves
  the sentence about the four machine-only gates that follows it unchanged.

Two instruments are new. `tools/doc-claims-test.mjs`, 490 lines and nine rows, reads each published
figure off the file that carries it and compares it against the number the document prints: the
manifest's script keys against the aliases `README.md` names; every backticked path token in both
documents against the tree; the `#[tauri::command]` registrations in `src-tauri/src/main.rs` against
the command count both documents publish, skipping a figure the word `window` qualifies; the job keys
and the matrix entries in `.github/workflows/ci.yml` against the two counts `README.md` publishes; the
sentence naming the machine-only gates, requiring its printed count to equal the alias count it lists
and requiring none of those aliases to appear in a job's command lines; and the two row counts against
what `tools/cod-rows-local.sh` and `tools/cod-front-test.mjs` print. No count in the reader is a
constant. A token that does not resolve in this tree is accepted only when a `tools/*.sh` script reads
it from a path variable, which is how `specs/qns` and `specs/htq` pass without the instrument carrying
a skip list.

`tools/check-doc-claims.sh`, 276 lines and eleven cells, drives the reader and carries the controls.
Cell 1 runs `tools/cod-rows-local.sh` over the tree and reads 42. Cell 1b copies the tree, inserts one
more assertion into it, requires the plant to be visible in the copy and requires the count to read 43,
which is the read showing that figure is derived and not pinned. Cells 3 to 11 each copy the tree, run
the plant written for one row, require the plant to be visible there, run the reader and require the
named row to fail and no other. Plants are files written by quoted heredocs rather than strings handed
to `eval`: two of them name a backticked path, and `eval` re-parses its argument, so a backtick inside
a double-quoted plant string would have run as a command substitution.

Three paths carry the change. `package.json` gains `test:docs` and carries it at the end of `check`.
`.github/workflows/ci.yml` gains the `documents` job before `bundle`, the seventh, and the reader's row
7 drops comment lines before testing whether a job runs a machine-only gate: the new job's own comment
names `tools/cod-rows-local.sh`, and a whole-file read would have read that comment as a job running
the gate it names. `CONTRIBUTING.md` gains step 9 and the three steps after it are renumbered; its
step 1 no longer says CI runs the whole list, and its narrower-alias line carries `npm run test:docs`.

| Task | Change | Verification read |
| --- | --- | --- |
| #14 The five document claims | `ARCHITECTURE.md` changes 5 lines and moves none: `:17-19` states both modes as code, `:29` names the nine window commands without adding `list_tabs` to them, `:72` carries `src/render/cod.js`. `README.md` changes 15 lines for 11: the Node bullet states the one-alias-that-runs-Node split it measured, the checks block gains `npm run test:docs` with its comment, and the CI paragraph names seven jobs and says no job runs `npm run check`. | `git show HEAD:README.md \| wc -l` reads 171 and `wc -l README.md` reads 175; `ARCHITECTURE.md` reads 87 before and after. Every path token the reader tests is a `git ls-files` path except two, which the driver's own read attributes to `tools/qns-parity-local.sh`. `grep -c '^#\[tauri::command\]' src-tauri/src/main.rs` reads 12. |
| #14 The instrument, the script key and the CI job | `tools/doc-claims-test.mjs` is new, 490 lines, nine rows, no constant count in it. `tools/check-doc-claims.sh` is new, 276 lines, eleven cells, POSIX sh, no compiler, `dash -n` clean. `package.json` gains one script line and one term in `check`. `.github/workflows/ci.yml` gains 20 lines and the `documents` job. `CONTRIBUTING.md` goes from 72 to 84 lines: step 1 corrected, `test:docs` added to the alias list, step 9 new, steps 9 to 11 renumbered to 10 to 12. | `TMPDIR=$HOME/tmp/lucia-doc-scratch sh tools/check-doc-claims.sh` reads `rows graded: 9, failing: 0`, eleven `ok` cells, nine controls each printing "the planted edit fails the named row and the other 8 rows stay green", and `PASS document claims` at rc 0. `npm run test:docs` runs verbatim and reads the same PASS at rc 0. `node tools/check-bundle-config.mjs` still reads PASS over 13 rows. `package.json` parses with 10 top-level keys and 22 scripts, and all 14 aliases the narrower list names exist as keys. No file in the tree cites a `CONTRIBUTING.md` line number, so the renumbering moves no anchor. Build placement: at the stamp 2026-12-18T23:24:30Z the drive source read `/dev/sda1` with 208,637,952 B available and `/` read 205,135,499,264 B, so `TMPDIR` was `$HOME/tmp/lucia-doc-scratch` and no compile ran. |

What this pass moves and what it records rather than repairs.

- `README.md:73` moved to `:77`. The checks block gained three lines above it and the CI paragraph
  gained one. `docs/browser-shell-plan.md:46` cites `README.md:73`, and that citation was already
  recorded stale at `WORKLOG.md:932-937` for a different reason — the sentence it points at no longer
  supports the claim the plan makes with it — under the ruling that repairing two line numbers would
  leave the false claim standing and the claim belongs to the plan that owns it. That ruling is not
  revisited here; this bullet names the four-line move the repair caused. `WORKLOG.md:934` quotes the
  old line number and is a dated record, so it stays frozen.
- `docs/browser-shell-plan.md:97` cites `README.md:35` as naming the Tauri route. The route is at
  `:39-42`. Recorded and not repaired: the defect is in a plan document's own citation set, task #14
  grades `README.md` and `ARCHITECTURE.md`, and repairing one line number there would leave the rest of
  that file's citations unread.
- `CONTRIBUTING.md` and `docs/` carry figures no instrument reads. Step 9 now says so in as many words,
  so the boundary of the gate is stated in the document a contributor reads rather than only in the
  gate's own header. Extending the reader to those paths is not this task's scope.
- `tools/check-doc-claims.sh` runs `tools/cod-rows-local.sh` ten times, once per copy, and that script
  reads a git index. Each copy therefore carries `.git` and excludes every `target` directory; the
  first version excluded `.git` and cell 1b failed with a message about row a19 having no subject.

## 2026-12-18 — the release checklist's own list of what `npm run check` runs (task #14, continued)

`docs/release-checklist.md` section 2 enumerates the chain `npm run check` runs, and that enumeration
was six terms short. It ended at "the renderer rows and their breaks, and the licensing boundary and
its mutants", omitting `mutants:shell`, the four front-end reads `test:tabs`, `test:webview`,
`test:codfront` and `test:nav`, and `test:docs` — the last of which the previous section of this log
added to `check` and not to the checklist. The paragraph now names all sixteen in the chain's order,
read off `package.json`'s `check` key rather than written from memory.

Its closing claim moved with it. "The last two are the slowest" named whatever followed the renderer
rows under the old list, and no instrument in this repository measures how long a gate takes, so the
sentence is gone. The ordering claim that is readable is kept and stated as a position: the version
and bundle-config gates are third and fourth in the chain, which is why a configuration mistake is
printed before anything compiles.

Reads. A `node` read of `package.json` prints the chain as `fmt:check > lint > test:version >
test:bundle > test > mutants:shell > test:cod > test:qns > test:engine > test:render > test:tabs >
test:webview > test:codfront > test:nav > test:licensing > test:docs`, sixteen terms, and the repaired
paragraph names each of them. `sh tools/check-version.sh` reads PASS over
`one-release-version: 0.1.0 declared by 10 manifest(s) and nothing else`, which is the figure section
3 publishes: seven members in the root `Cargo.toml`'s `members` array, `src-tauri/Cargo.toml`, the
`lucia-browser` entry in `src-tauri/Cargo.lock` and `package.json`. No file in the tree cites a line
number in `docs/release-checklist.md`; seven references name a section or a step, and neither moves.
The file reads 226 lines before and 229 after, 7 insertions over 4 deletions. `sh
tools/check-doc-claims.sh` is not re-run for this edit: the instrument reads `README.md`,
`ARCHITECTURE.md`, `package.json`, `src-tauri/src/main.rs`, `.github/workflows/ci.yml` and
`tools/cod-front-test.mjs`, and none of those changed.

One measurement is recorded and not acted on. Section 2 opens with `export TMPDIR=/mnt/cr8os-data/tmp`
and `export CARGO_TARGET_DIR=/mnt/cr8os-data/target/lucia-ws`. At the stamp 2026-12-18T23:29:25Z the
drive read 208,629,760 B available and `/` read 205,146,001,408 B, and the target directory the
checklist names already holds 1,384,919,006 B. A warm cache means a release run may need no new
bytes, but the drive's figure is three orders of magnitude below the root partition's and this log's
storage rows record that when the drive is the constraint the build goes on `/` and the fact is
stated. Where a release compiles is a host-policy statement rather than a capability claim, so it is
named here and left to the owner rather than edited inside a document-accuracy pass.

CI run 50410413542 for `7efa261` reads `completed success` on the job this pass added, "what the
published documents claim about the tree", which is the read the previous section owed and could not
carry: a landing cannot report the run its own push started. The remaining jobs were still running at
this append.

## 2026-12-18 — the tag, the release and the artifact read (task #14)

The owner's instruction was to tag `v0.1.0` and create the release. Both are done, in the order
`docs/release-checklist.md` sections 4, 5 and 6 leave them, and the tag was held until the run for
the commit it names read `completed success`.

The tag. Annotated `v0.1.0` over `d86ac35` and pushed: the tag object reads
`630ba4289c3170e00b45954c684607a41ae501c5` and `^{}` reads
`d86ac355229b4bd87216269db10060454061e656`. Run 50410882768 for `d86ac35` read `completed success`
on all 11 jobs, the seven job keys with `rust` expanded to its five matrix entries, and no job read
anything else, before the tag was cut. The bundle job's steps all read `success`, among them the five
section 6 names. The two log counts section 6 requires read one
`Built application at:` line and zero `failed to build bundler settings` lines.

The artifact read. `gh run download 50410882768 -n lucia-deb` produced `Lucia_0.1.0_amd64.deb`,
2,749,922 bytes, sha256
`650b16e9bf273e27dcf99971eb6abe11c416531bddd404955cb5566ea69aeef6`, into a scratch directory under
the operator's home and off the checkout. `gh run download` refuses outside a repository with
`failed to run git: fatal: not a git repository`, so the command runs from the repository root with
`-D` naming that directory. `dpkg-deb -x` produced seven files: the binary, one library, the desktop
entry and four icons. The two counts section 6 names, read over `usr/bin/lucia-browser`, answer 0
and 0. `nm --defined-only` prints one line, which is `no symbols` on stderr, and the count with
stderr suppressed is 0; `file` reads the binary `stripped`. That is the pair run 49642144085
answered against 28,589 and 261 for run 49638124907.

The wider read, which section 6 did not previously ask for and now does. `strings -n 8 | grep -c
'^/home'` over every extracted file answers 2, both inside
`usr/lib/Lucia/gstreamer-1.0/libgsttauriasset.so`: one naming
`gstreamer-base-0.25.4/src/subclass/base_src.rs` and one naming `gstreamer-0.25.4/src/buffer.rs`,
both under `/home/runner/.cargo/registry/`. Those are the CI runner's own cargo paths embedded by a
vendored crate's sources, which is the case `SECURITY.md` states a build is reproducible in what it
discloses only as far as this repository's own sources reach. The app binary reads 0, and no file in
the deb carries a path under an operator's home.

The release. `gh release create v0.1.0 --target <sha> --title "Lucia v0.1.0" --notes-file <notes>
--latest <deb>` published it, the deb attached rather than committed to the tree as section 5
requires. `--target v0.1.0` was refused with `HTTP 422: Validation Failed ... Release.target_commitish
is invalid`, because that field takes a commitish and not a tag name; the tagged commit's sha is what
it accepted. Read back from the API: `tagName` `v0.1.0`, `isDraft` false, `isPrerelease` false,
`latest` true, `targetCommitish` `d86ac355229b4bd87216269db10060454061e656`, `publishedAt`
2026-12-18T23:47:33Z, and the asset `Lucia_0.1.0_amd64.deb` at 2,749,922 bytes with digest
`sha256:650b16e9bf273e27dcf99971eb6abe11c416531bddd404955cb5566ea69aeef6`, which is the digest read
locally. The page is
`https://github.com/aevov/lucia-browser/releases/tag/v0.1.0`.

Four documents had run behind the tree, and `fc5435c` repairs them. None of the four is code, so the
artifact the release attaches was built from the same tree the tag names and the repairs change no
byte of it; the tag stays at `d86ac35` and is not moved, because moving a published tag is a
force-push and the release is cut from the tag section 4 names. `SECURITY.md` said
`src-tauri/src/main.rs` registers two commands and nothing else and that no bytes the browser
resolves reach the webview; at `d86ac35` the binary registers twelve commands and one protocol
handler, `navigate` and `create_tab` serve a mesh document to a webview on
`lucia://localhost/<address>`, and `resolve_conductor` returns three fields the page prints. Its
command table now lists all twelve, its untrusted-document-surface gap states what landed and what
policy bounds it, and its disclosure paragraph names the command each figure came from. The figures
themselves were two readings of one binary presented as one pair: run 49638124907 answered 28,589 to
`nm --defined-only` over a symbol table of 29,132 entries, and 261 to
`strings -n 8 | grep -c '^/home/runner'` where 264 strings contain that prefix. The row at
`WORKLOG.md:260` above carries that read, and it is the authority for both numbers; `SECURITY.md`
and the comment above the `report what the binary discloses` step in `ci.yml` had quoted the other
two.

The other three repairs. `docs/release-checklist.md` section 5 listed "a COD conductor read reaches
no page" among what the deb cannot do, false since task #38, and its user-facing list stopped at
closing a window; the conductor row and `go_back`, `go_forward`, `reload` and `get_url` are named and
the false clause is gone. Section 6 named `grep -c '^/home'` while quoting the figure
`grep -c '^/home/runner'` prints; it now names the step's own two commands, says both read
`usr/bin/lucia-browser` and nothing else, and states that a zero for the binary is not a zero for the
extracted tree. `CONTRIBUTING.md` step 5 said neither half of `test:codfront` runs in CI; the second
half does, because the `documents` job runs `tools/check-doc-claims.sh`, which runs
`tools/cod-rows-local.sh` over a copy of the tree and grades the read count that script prints.

`SECURITY.md` also states the gap the tree holds, measured rather than assumed: four gates read the
navigation and the conductor surface, `tools/tab-list-local.sh`, `tools/document-webview-local.sh`,
`tools/cod-front-local.sh` and `tools/nav-front-local.sh`; `npm run check` runs all four through
`test:tabs`, `test:webview`, `test:codfront` and `test:nav`; and each of the four scripts has zero
occurrences in `.github/workflows/ci.yml`. A fifth, `tools/check-no-operator-name.sh`, is in neither,
and needs the register in a private checkout. Adding the four to CI is a workflow change that starts
a full bundle rebuild, so it is recorded here and left to the owner rather than made inside a
document-accuracy pass.

Reads for the repair commit. `npm run test:docs` passes 9 rows with 0 failing and each of the nine
controls moves the row named for it and no other, so the `ci.yml` edit inside a comment broke nothing
the gate reads; `npm run test:bundle` passes 13 rows and its 16 self-test breaks. No instrument reads
`SECURITY.md` or `CONTRIBUTING.md`, so neither repair is graded and both are stated rather than
proved. Line counts: `SECURITY.md` 139 to 175, `docs/release-checklist.md` 229 to 236, `ci.yml` 299
to 301, `CONTRIBUTING.md` 84 unchanged. No file in the tree cites a line number in any of the four,
which was read before each edit. Space, read in the same command as the gate runs: `/` read
205,103,214,592 B available and `/mnt/cr8os-data` read 206,725,120 B, so the gates' scratch stayed on
`/` and neither was relocated.

Run 50413030689 for `fc5435c` reads `completed success` on all 11 jobs with no job reading anything
else, and the bundle job's 16 steps all read `success`. That run built a second deb from a
document-only commit, so the two artifacts were compared rather than assumed identical. All seven
payload files match by digest, `usr/bin/lucia-browser` among them, and the control archive matches;
the containers differ by 8 bytes, 2,749,922 against 2,749,930. The difference is in `data.tar.gz`
alone, 2,749,149 against 2,749,158, because each tar entry carries the build's own time, read by
`tar tvz` as `2026-12-18 15:36` against `2026-12-18 15:51`, and `ar` pads each member to a two-byte
boundary so the 9-byte member change answers as an 8-byte file change. The payload is reproducible
across runs and the container bytes are not, so a digest compared between two runs is not a
reproducibility claim and the per-file comparison is the read that answers it. The release keeps the
artifact from run 50410882768, the run for the commit the tag names, because section 4 cuts a release
from the tag and not from the tip.

The three repository settings section 7 lists, read at 2026-12-18T23:47Z rather than carried over
from an earlier read. Private vulnerability reporting answers `{"enabled":false}`. Branch protection
on `main` answers `404 {"message":"Branch not protected"}`. Dependabot alerts answer `403
{"message":"Dependabot alerts are disabled for this repository."}`. `SECURITY.md` sends a reporter to
`https://github.com/aevov/lucia-browser/security/advisories/new` and states in the same paragraph
that the form is reachable only once an administrator enables it, so the document is honest about the
precondition; the release notes state the same, because a reporter arriving from the release page
should not spend a turn on a sign-in page. All three are repository-administrator actions and none
was taken: the owner named the tag and the release, and changing settings is not either.

## 2026-12-19 — the two live reads, and the rule that refuses the operator's registry (task #39)

The instruction was "go on" after the release filing closed. Two live reads ran, two published
figures they contradict are repaired, and the COD half produced a finding that is the owner's
decision rather than this repository's.

`sh tools/qns-live-read.sh` reads green against the node running on this host. Twelve cells agree,
taken at 2026-12-19T02:08:27Z with `/` at 204,789,002,240 B available, read in the same command as
the run. `ss -ltnp` puts cr8-client on `127.0.0.1:47832` and cr8-qproxy on `127.0.0.1:47833`, and
the script reads both: the advertisement answers 200 with 353,429 bytes and lists 50 records
against its own `recordCount` of 50, every one inside the v1 ceilings this crate derives with
exactly the signature width between span and total length, 0 refused and 0 unattested names, a
published name resolving through the forwarder with status 200 and `x-cr8-proxy: forwarded`, an
origin-form request refused with `proxy_not_absolute_form`, the QIK this crate derives from the
advertised pubkey equal to the one the advertisement publishes, and `POST /qns/query` answered 401
from the peer signature gate. That last cell is the transport finding §6.1 records, not a defect.
The script is wired as `parity:qns:live` in package.json and runs in no CI job, which is correct:
it reads a service this repository does not own.

Two documents said otherwise, and the measurement says why. `PROTOCOLS.md` stated "12 cells, 11 of
them agreeing. 28 records" and named `cache-control: no-store` as the cell that fails, with a
cause: the node binary on this host dated 2026-12-03 and that header arriving in the mesh's
`qns_records.rs` on 2026-12-04, so the deployment was older than the contract it is graded against.
`README.md` repeated it as "Expect 11 of its 12 cells on a host running the node". Both are false
now. `stat -L` on the listening process's `exe` reads the binary written 2026-12-18 15:15:07 -0800
at 6,428,520 bytes, and `curl -D -` on the advertisement reads `cache-control: no-store` on the
response, so the deployment moved past the contract rather than the contract past the deployment.
PROTOCOLS.md keeps the 2026-12-15 reproduction as the dated record it is and gains the 2026-12-19
read with its cause; the undated present-tense figures are gone from it, because a count about a
deployment this repository does not own goes stale on the next redeploy and no reader can tell
which redeploy a figure describes. README now states that the read answers 12 cells and that how
many agree is the deployment's property and not the tree's. No instrument reads either document:
`tools/check-doc-claims.sh` reads README.md, ARCHITECTURE.md, package.json,
`src-tauri/src/main.rs`, `.github/workflows/ci.yml` and `tools/cod-front-test.mjs`, and none of
those but README changed, so both repairs are stated rather than proved. `npm run test:docs` still
passes 9 rows with 0 failing and all nine controls still move the row named for them and no other.

The COD half, re-measured rather than carried. `docs/cod-integration-plan.md` section 7 records
that a live conductor read needs a gateway the operator starts; that statement was re-taken at
2026-12-19T02:08Z instead of quoted: `cr8-client-rs/src/server.rs:358` registers
`.route("/qns/records", ...)` and a grep for any route under `/cod` across `cr8-client-rs/src`
returns nothing, so nothing serves a registry over loopback on this host at that stamp either. The
parse half needs no gateway, so `crates/cod-client/examples/registry-probe.rs` was added: 100
lines, one document named on the command line, `Registry::from_json` or
`Registry::from_json_verified` when a pin is supplied, and one line per rule — `bytes`, `pin`,
`parse`, then `conductors` and `ring` when the document parses, or the refusing rule's name when it
does not. `label` matches all nineteen `Error` variants and returns a `&'static str`, so no payload
reaches stdout: `Error`'s own `Display` carries a cip or a qpid, and the document carries production
identities. A digest is never printed either, because section 7 rules out committing one and a
printed digest lands in whatever log holds the run.

What the probe found. Over the document the operator's tooling derives, 7,494 bytes, the crate
refuses it with `BadCip`. PROTOCOLS.md §5.4 states the grammar as `^cip-[a-z0-9]+$` and
`is_valid_cip` at `crates/cod-client/src/lib.rs:278` implements exactly that; 13 of the document's
17 rows carry a `cip` whose suffix holds a hyphen, and all 13 are explained by the hyphen alone — 0
rows carry a character outside `[a-z0-9-]` and all 13 have exactly two segments after the prefix.
Every other rule the crate enforces the document already satisfies: version 4, the coordinate string
equal to `COORDINATE`, a non-empty row set, no duplicate `cip` and no duplicate `qpid`, no zero
weight, `ring` of 17 a permutation of the `cip` set, and `kvDegraded`'s four keys all naming rows
that exist. A scratch copy under `TMPDIR` with the refused characters removed from each suffix, and
the same substitution applied to `ring` and to `kvDegraded`'s keys, reads `parse pass` with 17
conductors and a ring of 17 at 7,465 bytes. So the grammar is the one rule between this tree and a
document it can read. The substituted copy was removed after the read; the operator's document was
not touched, and no cip, domain, address, digest or document path is in this row.

That resolution is the owner's and neither branch was taken. Widening §5.4 and `is_valid_cip` to
accept a hyphen inside the suffix is not free: §5.6's substitution exists only while the committed
fixture's own `cip` values sit outside the grammar — `crates/cod-client/testdata/coordinate-vectors.json`
carries seven rows, `cip-parity-a` through `cip-parity-g`, and all seven fail `^cip-[a-z0-9]+$` —
so the row that requires `BadCip` naming `cip-parity-a` would have to be re-pointed at a refusal
that still occurs, and §5.6's paragraph describing the substitution would have to be rewritten. The
other resolution is in the operator's derivation tooling, which is not this repository. Both are
recorded in section 7 with the measurement and the date.

Reads for this commit. `cargo build -p cod-client --example registry-probe --locked` finishes.
`cargo fmt --all --check` is clean over the workspace and `cargo clippy -p cod-client
--all-targets --locked -- -D warnings` passes, both after `cargo fmt --all` touched only the new
file; the first run of the check found two differences in it, a multi-line `if` inside a
`println!` and a missing final newline, and the rewrite above is the formatted form.
`cargo test -p cod-client --locked` reads 25 passed and 0 failed, counted over both `test result:`
lines the run prints rather than over the last one. Exit codes: 0 once a document was read, 2 with
no argument and printing the usage line, and 2 with a path that does not resolve and printing
`the document was not readable: entity not found` without the path. The pin path separates from the
rule path in three readings: the document's own sha256 reads `pin accepted` with the same `BadCip`
refusal, 64 zeros read `pin refused` with `rule digest-mismatch`, and the string `nothex` reads
`pin bad-hex` with `rule bad-digest-hex`. `npm run test:names` passes 4 rows and its 4 self-test
breaks, each tripping the row named for it and no other. `sh tools/check-licensing.sh` passes over
the 6 crates under `crates/`. Line counts: PROTOCOLS.md 340 to 350, README.md 175 to 177,
CONTRIBUTING.md 84 unchanged in length with step 2 lengthened inside its own line,
docs/cod-integration-plan.md 460 to 477. Two citations in `docs/browser-shell-plan.md` name README
line numbers, at :46 and at :97, and both are already recorded stale under the ruling that a false
claim in a plan belongs to the plan owning it; the README edit sits below line 103, so neither
citation moves. No package.json alias was added for the probe: the row that reads the manifest reads
it in the direction README names a script and the manifest must carry it, so an alias the README does
not name is inert, and `parity:qns:live` is the precedent for a live read that needs a service this
repository does not own while the probe needs only a file the operator names. CONTRIBUTING.md step 2
therefore carries the command itself.

## 2026-12-19 — the CI read of `b190d24`, and three citations that had moved (task #40)

The instruction was "go on", taken after the two findings in the section above were reported. A
landing cannot carry its own read, so this section files the Actions read of the commit that
landed the registry probe and the two corrected live-read figures, and repairs the three
line-number citations `WORKLOG.md:932-937` and `:1092-1095` had recorded and declined to repair.

### The read of `b190d24`

Run 50430565460, at commit `b190d249b933d5e00ed4178e7031e8f427228419`, conclusion `success`, created
2026-12-19T02:16:33Z and updated 2026-12-19T02:21:15Z. The watch launched before the break printed
`RUN 50430565460 completed success at 2026-12-19T02:21:17Z`. The run produced eleven job entries
from the seven job definitions in `.github/workflows/ci.yml`, the `rust` job expanding into its
five matrix entries, and all eleven concluded `success`: `fmt, lint, test` under `default`,
`io-uring`, `storage`, `engine-with-ring` and `cod-gateway`; `browser shell mutation rows`;
`card renderer against the payload`; `license boundary`; `one release version`; `what the published
documents claim about the tree`; and `tauri bundle (deb)`. The run before it, 50414071469 for
`3192232`, also concluded `success`. This section is the filing that read owed. The read of the
commit this section lands in is owed to the next one.

### The three citations, and what each held when it was written

Each was read off `b4570ed`, the commit that first carried `docs/browser-shell-plan.md`, so each
is a locator that was correct when written and has since moved.

- `README.md:73` read "`src/` and `src-tauri/` (the browser shell) are still to come, so". The
  same line today reads "job that reads what these two documents claim about the tree and plants
  each refused edit in a copy;", which is the documents job and carries no statement about a
  front-end.
- `ARCHITECTURE.md:50` read a table row placing `src/` and `src-tauri/` as "not yet in the tree".
  Today that line is blank. The layer table the row sat in is under the heading "Where each layer
  lives", inside section 3, and its rows for `src/` and `src-tauri/` now read "in the tree".
- `README.md:35` read the Tauri CLI as `cargo install tauri-cli`, "for the browser shell once
  `src-tauri/` lands". Today the Tauri route is the Prerequisites bullet at `:39`, which says the
  CLI is not needed on your machine and that the `bundle` job builds it.

A fourth had moved in the same paragraph. `Cargo.toml:3-10` cited the six-member list; the members
list now runs `:3-11` with seven entries and `shell` at `:10`, so the cited range holds one crate
more than the sentence names.

### Why the earlier ruling no longer bars the repair

`WORKLOG.md:932-937` declined on the ground that repairing two line numbers "would leave the false
claim standing, and the claim belongs to the plan that owns it". Two things differ now. The claim
is not standing unqualified: `docs/browser-shell-plan.md:34-37`, added by `7eb8764` on
2026-12-15 11:51:07 -0800, states that section 1 "is the read taken before the shell landed" and
that "its statement that no `src/` or `src-tauri/` exists is a statement about that earlier tree".
That declaration predates the ruling by three days, so the ruling saw it and the objection it
recorded was about scope rather than about the claim being unlabelled. And the repair puts no new
line number in: each citation becomes a heading or a name — the Prerequisites list of `README.md`,
the layer table in `ARCHITECTURE.md` section 3, the root manifest's `members` list — so none of
them decays on the next move, which is the defect a replaced number would carry into the next
revision.

### The hunk is line-neutral

`wc -l` reads 292 before and after, and the diff reads 4 insertions over 4 deletions in one path.
That matters because three frozen rows in this file cite `docs/browser-shell-plan.md` by line:
`:46` at `WORKLOG.md:932` and `:1086`, and `:97` at `:1092`. Those rows are dated records and stay
frozen, so the edit was held to the same line count and all three citations still resolve.

### The other five citations were read, and hold

- `crates/cod-client/src/gateway.rs:26-48`: `fetch_registry` is at `:26` and its closing brace at
  `:48`.
- `crates/cod-client/src/lib.rs:253-260`: `owner_order` at `:253`, `resolve` at `:258`.
- `:264-270`: `cod_url` at `:264`.
- `ARCHITECTURE.md:29`, cited at `docs/browser-shell-plan.md:241`: the sentence says "Before this
  revision" and quotes the text, so it is a labelled historical quotation and carries no locator
  that can move.
- `crates/nara-engine/src/lib.rs:409-440`, cited at `:247`: this names the persistence block
  inside `execute_acl`, not the signature. The signature is at `:365`, and `:409-440` is step 6,
  which collects the declared superpositions and stores each state. The citation is correct as
  written and was not touched.

### What is stated and not proved

`tools/check-doc-claims.sh` reads `README.md`, `ARCHITECTURE.md`, `package.json`,
`src-tauri/src/main.rs`, `.github/workflows/ci.yml` and `tools/cod-front-test.mjs`, and not
`docs/browser-shell-plan.md`, so no instrument grades this repair and none can. The control run
reads `rows graded: 9, failing: 0` and then nine lines of the form "the planted edit fails the
named row and the other 8 rows stay green", exit 0. That read shows the edit moved nothing the gate
reads; it does not show the plan document is right. Extending the reader to `docs/` was ruled out
of scope at `WORKLOG.md:1096-1098` and is not reopened here. The added lines carry none of the
seven confidential substrings in the register: a count of 0 over `git diff -U0`'s added lines.

### Space

`df --output=source /mnt/cr8os-data | tail -1` read `/dev/sda1`, so the drive is mounted. In the
same command `df -B1 --output=avail /` read 204,704,608,256 B and the drive read 170,778,624 B.
The drive is the constraint, and the gate compiles nothing, so the run was on `/` with no `TMPDIR`
export and no cargo invocation.

## 2026-12-19 — the CI read of `d109543`, and the node after another lane restarted it (task #41)

The watch launched for run 50431651940 completed, and a landing cannot carry its own read, so this
section files that read. Two further measurements came from the same minute and are recorded here
rather than left in a terminal: the QNS live read re-taken against the node after another lane
restarted it, and the control that settles what this node answers for a path under `/cod`.

### The read of `d109543`

Run 50431651940, at commit `d109543e7c05a120c252c34e63f6837b6b92b0e3`, conclusion `success`, the
watch printing `RUN 50431651940 completed success at 2026-12-19T02:32:12Z`. Eleven job entries from
the seven job definitions in `.github/workflows/ci.yml`, the `rust` job expanding into its five
matrix entries, and all eleven concluded `success`: `fmt, lint, test` under `default`, `io-uring`,
`storage`, `engine-with-ring` and `cod-gateway`; `browser shell mutation rows`; `card renderer
against the payload`; `license boundary`; `one release version`; `what the published documents claim
about the tree`; and `tauri bundle (deb)`. That is the read `d109543` owed and the section above
filed. The read of the commit this section lands in is owed to the next one.

### The node was restarted between the two live reads

The shared board row at 2026-12-19T02:31:27Z records `systemctl --user restart cr8-client.service`
at 02:29:47Z with MainPID 1706599 and NRestarts=0. The live read filed in the section above ran at
02:08:27Z, so it measured the node before that restart. `ps -o pid,lstart,etime` reads the same pid
started `Fri Dec 18 18:29:47 2026`, which is 02:29:47Z at this host's UTC−8 offset, with 03:10
elapsed at the read below. The restart is another lane's work in another repository and is recorded
here only because it changes what a live read measures.

### The live read after the restart

`sh tools/qns-live-read.sh` ran from 02:32:58Z to 02:33:01Z and exited 0 with `PASS qns live read:
12 cell(s) agree with the running node`. The advertisement answers 200 with `cache-control:
no-store` and 353,429 bytes, and a separate `curl -w %{size_download}` in the same minute read
353,429 for the same route. The body's own fields agree with the script's cells: `recordCount` 50,
`records` an array of 50, `contentCount` 50, `refused` and `unattested` both empty. `POST
/qns/query` answers 401 from the peer signature gate, which is the transport finding the owner's
ruling states a keyless browser cannot pass.

`CARGO_TARGET_DIR` was unset, so the probe compiled into the script's scratch target. The build is
real rather than assumed: `tools/qns-live-read.sh:40` fails the run when `cargo build` does not
exit 0, and `:46` fails it when the probe binary is missing after a build that reported success.
The run exited 0, so the ceilings the script graded against came from a binary built from this tree.

### The control that settles `/cod`

`/cod`, `/cod/registry.json` and `/registry.json` each answer 400 with a body of the form
`{"error":"not_a_site_path","ok":false,"path":"…"}`. The control, a path that cannot exist,
`/definitely-not-a-route`, answers the same 400 with the same body shape and the same key order.
`/qns/records` and `/status` answer 200 in the same run. So 400 with `not_a_site_path` is this
node's answer for a path its router does not register, and `docs/cod-integration-plan.md` section 7
holds against the restarted node: `/qns/records` is registered and nothing under `/cod` is. The
earlier read recorded the absence; this one records the label the router gives it, which is the
detail a later reader needs in order to tell a missing route from a refused one. No body printed
here carries any of the seven confidential substrings in the register: a count of 0.

### What is stated and not proved

No instrument in this repository reads the node, so all three reads above are measurements and none
of them is a grade. The 50-record figure changes no published number. `PROTOCOLS.md` section 6.2
publishes no count and states that how many cells agree is a property of the deployment rather than
of the tree, and its paragraph about the record set growing since the 2026-12-15 run carries no
figure, so a deployment that lists a different number of records on the next run contradicts
nothing the document says. That is the reason the section above replaced two published counts with
a rule rather than with a third number.

The shared board was read before this append and stood at 58,879 lines. Row 58,877 is this lane's
own from task #40, row 58,878 is the restart, and row 58,879 at 02:32:17Z is another lane pushing
`merge-gates-identity` in a different checkout, which is not this branch. No row was rewritten.

### Space

The probe build went to `/tmp` on `/`. `df -B1 --output=avail` read 204,704,608,256 B on `/` and
170,778,624 B on `/mnt/cr8os-data` in the same command earlier this session, so the drive is the
constraint and the build stayed on `/` with no `TMPDIR` export. The script's scratch directory is
removed by its own `trap` at `tools/qns-live-read.sh:33`, and the three files this section read
into `/tmp` for the independent count were removed after the read.

### The gate read that came after the push

The paragraph above states that no body printed here carries a register entry, and that was a count
over my own grep. The tree's cleanliness is proved rather than stated, by a read taken after
`1ec1837` was pushed: `npm run test:names` exits 0 with 4 rows over this repository and 7 entries
read from the register in the private checkout. Row 3, `no-confidential-name-in-tracked-paths`,
grades every tracked path regardless of directory, so this file is inside the set it grades and not
beside it. The self-test then trips each of the four named rows and no other: `name-list-is-reachable`
on an unreadable register, `no-machine-path-in-shipped-source` on a machine path,
`no-confidential-name-in-tracked-paths` on a register entry in a tracked path, and
`no-name-list-committed-here` on a register copy. This gate is in no CI job and in no local chain,
which is why the claim it proves had been left as a statement.

## 2026-12-19 — the cip grammar widened, and the CI read of `b41d75a` (task #42)

Task #39 measured the rule that stood between this tree and a registry document the operator's
tooling derives, and section 7 of `docs/cod-integration-plan.md` recorded the choice that measurement
forced: widen section 5.4 and the crate's `is_valid_cip`, or derive `cip` values inside the narrow
grammar. The second branch lives in the operator's checkout and not in this repository, so the
widening is the branch this tree can execute. It landed here.

### What changed

Ten paths, this row the eleventh.

- `crates/cod-client/src/lib.rs` goes from 393 to 400 lines. `Error::BadCip`'s doc comment and the
  `Display` impl's line for it name `^cip-[a-z0-9]+(-[a-z0-9]+)*$`, and `is_valid_cip` splits the
  suffix on hyphens and requires every segment to be non-empty with every byte of it ASCII lowercase
  or a digit. So `cip-a--b`, `cip-a-`, `cip--a` and `cip-a-b-` refuse and `cip-parity-a` parses.
- `crates/cod-client/src/tests.rs` goes from 585 to 617 lines: one row,
  `a_cip_with_an_internal_hyphen_parses_and_the_ambiguous_hyphens_are_refused`, which builds a
  single-row document carrying `cip-parity-a` and a `ring` of one, requires it to parse and
  `share-0` to resolve to that cip, then requires the four ambiguous spellings above to refuse with
  `BadCip` naming the spelling. The six existing `BadCip` rows are unchanged and still refuse, which
  is the read showing the widening removes no rule the crate stated before.
- `shell/src/cod.rs` goes from 631 to 603 lines: `registry_cip`, `verbatim_row` and `verbatim_rows`
  are gone, `document_row` clones the file's `cip`, and the row
  `a_document_using_the_file_cips_verbatim_is_refused_for_the_cip_grammar` is re-pointed as
  `a_document_built_from_the_file_cips_resolves_without_substitution`. The new row requires every cip
  in the document to be bytes the file carries, requires the row count to be the file's rows minus
  its weight-0 one, and requires the key to resolve to a cip the file carries. It fails when the
  grammar is narrowed again. The old row could not: it passed only while the grammar refused a
  hyphen, so a narrowing that restored its premise would have left it green.
- `shell/examples/cod_json.rs` goes from 241 to 227 lines: its copy of `registry_cip` is gone and the
  degraded list clones the file's cip.
- `tools/cod-front-test.mjs` goes from 340 to 342 lines: `CIP_GRAMMAR` takes the widened pattern. Its
  own comment states the constant is the grammar `Registry::from_json` enforces, so leaving it narrow
  would have the front-end refuse a cip the crate emits.
- `tools/cod-front-local.sh` goes from 281 to 300 lines: `run_test` reads the rows from `$work` and
  not from `$REPO`, so a break can edit the grammar constant, and cell 8 narrows `CIP_GRAMMAR` in the
  scratch copy and requires
  `a_resolved_case_carries_a_conductor_identifier_in_the_registry_grammar` to fail alone. Without the
  `run_test` change that cell would have edited a copy nothing read, and the gate would have printed
  `ok` for a break it never applied.
- `PROTOCOLS.md` section 5.4 states the pattern with the clause naming it, and section 5.6 records
  that the file's cips enter a document as written and names the row that fails on a narrowing.
- `docs/browser-shell-plan.md` row a4 says the grammar admits the file's cips as written. The edit is
  six lines for six lines, so the three frozen citations at `:46`, `:47` and `:97` do not move; the
  file reads 292 lines before and after and those three lines read 89, 88 and 85 characters as they
  read before.
- `docs/cod-integration-plan.md`: section 1 reads 603 lines for `shell/src/cod.rs`, where it read 631
  and where 631 was true at the commit it was written against; section 4's grammar sentence names the
  widened pattern; section 5's example paragraph drops the substitution and reads 227 lines for the
  example; section 7 records the decision with its four pieces of evidence and what the widening
  costs; section 9 gains the landing paragraph and its read.
- `CONTRIBUTING.md` step 5 names five breaks and adds the grammar constant to the paths that trigger
  the gate.

### The measurement the decision came from

`cargo run -p cod-client --example registry-probe --locked -- <document>` over the document the
operator's tooling derives, read 2026-12-19: 13 of its 17 rows were refused with `BadCip`, and every
one of the 13 was explained by an internal hyphen alone. With those characters removed from each
suffix and the same substitution applied to `ring` and to `kvDegraded`'s keys, the same document
parses with 17 conductors and a ring of 17. Three further reads went with it. Section 5.4 stated the
narrow pattern with no reason recorded for the hyphen's absence, so the rule was not defending
anything the document states. The repository's own coordinate fixture carries seven cips with an
internal hyphen and section 5.6 had to substitute them to build a document at all, so the grammar
refused identifiers this tree publishes. `tools/parity-js.mjs` treats a cip as an opaque hash input
and validates no grammar, so widening cannot move the read section 5.5 grades.

### The reads

`cargo fmt --all --check` exits 0. `cargo test -p cod-client --locked` reads 26 passed, 0 failed over
2 `test result:` lines, and the same with `--features gateway` reads 36 passed, 0 failed over 2.
`cargo test -p browser-shell --locked` reads 46 passed, 0 failed over 2, the renamed row among them.
`cargo test --workspace --locked --no-fail-fast` reads 184 passed, 0 failed over 14 `test result:`
lines, against 183 before this change. `cargo clippy --workspace --all-targets --locked -- -D
warnings` exits 0 over 0 lines matching `^warning` or `^error`. `npm run check` exits 0 with 194
`PASS` or `ok` lines and 0 `FAIL` lines, over 26 `test result:` lines reading 336 passed and 0
failed. `sh tools/cod-front-local.sh` reads PASS with 11 rows on the control and the five breaks
moving 1, 1, 2, 3 and 1 rows each, exit 0, including
`ok the-test-script-s-cip-grammar-refuses-a-hyphen: 1 rows fail, each named`.
`sh tools/shell-mutants.sh` reads PASS with the control at 46 of 46 and 14 mutants each moving
exactly the rows named, exit 0. `npm run test:docs` reads PASS over 9 rows, each moving on the edit
it refuses. `npm run test:names` reads PASS over 4 rows and its self-test over 4 breaks.
`cargo run -q -p browser-shell --example cod_json --locked` reads
`cod_json: 11 cases over 8 keys, payload 1645 bytes` and exits 0; the payload parses as 11 entries
whose key set is `cip,family,state`, the families read 8 `resolved`, 1 `unhomed` and 2 `refused`, and
all 8 resolved cips match the widened pattern.

The mutation read that separates the new crate row from a row that merely passes: planting the
previous `is_valid_cip` over the widened one and running `cargo test -p cod-client --locked
--no-fail-fast` reads `test result: FAILED. 25 passed; 1 failed`, the one failure being
`tests::a_cip_with_an_internal_hyphen_parses_and_the_ambiguous_hyphens_are_refused`, and no other row
moves. Restoring the widened function and re-running reads 26 passed, 0 failed, and `diff` against a
copy taken before the mutation reads no difference.

### The CI read of `b41d75a`

Run 50432530705 completed `success` at 2026-12-19T02:40:40Z with 0 not-success jobs over the 11 job
runs the `rust` job's five-entry matrix produces. That read is owed to this filing because a landing
cannot carry its own read. The CI read of this commit is owed to the next one.

### Space

`df --output=source /mnt/cr8os-data | tail -1` read `/dev/sda1`, and `df -B1 --output=avail` read
204,920,213,504 B on `/` and 1,399,705,600 B on the drive in the same command as the stamp
2026-12-19T02:56:33Z. The drive is the constraint and every build went on `/` with no `TMPDIR`
export. The crate's `target/` is git-ignored, and this section wrote no file into the tree beyond the
ten paths it names.

### What is stated and not proved

No live conductor read is made by this change. Section 7 of `docs/cod-integration-plan.md` still
records that nothing serves `/cod/registry.json` over loopback on this host, and the operator's
gateway is not started here. What the widening proves is that a document whose cips carry an internal
hyphen parses and resolves through this crate's own rules. It does not prove that the operator's
tooling derives such a document, because the tool that derives it is not in this repository. The
figure 1645 bytes is this run's read of the example's stdout and not a published artifact: `WORKLOG.md`
row #37 reads 1637 and stays as written, because a dated record is frozen.

## 2026-12-19 — the CI reads of `0cf26a0` and `b975e05` (task #42, continued)

Two runs, for two commits this repository already carries, and one attribution that came out of reading
them. The section above filed the local reads of the grammar widening and stated that the CI read of
`0cf26a0` is owed to the next filing. This is that filing. No local gate is re-run here and the widening
is not restated.

### The two runs

| Run | Commit | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50434887618 | `0cf26a0` | completed | success | 11 | 0 | 2026-12-19T02:59:46Z | 2026-12-19T03:04:25Z |
| 50435073169 | `b975e05` | completed | success | 11 | 0 | 2026-12-19T03:01:24Z | 2026-12-19T03:06:25Z |

Both runs carry the same eleven jobs. Five come from the `rust` job's matrix, one per entry — `default`,
`io-uring`, `storage`, `cod-gateway` and `engine-with-ring`, each printing its own `fmt`, `lint` and
`test` — and six are single jobs: `browser shell mutation rows`, `card renderer against the payload`,
`license boundary`, `one release version`, `what the published documents claim about the tree` and
`tauri bundle (deb)`. The matrix carries `fail-fast: false`, so one entry failing would not have stopped
the other four, and a green run means all five read green rather than one being skipped after a failure.

The `bundle` job is the compile read no local instrument in this repository produces, and it is the read
the standing instruction to avoid local bundle builds points at. Its second run's eleven steps all read
`success`, counting neither the `Set up job` and `Complete job` wrappers nor the three `Post Run` steps:
`bundle configuration is graded before the build`, `webkit and bundling packages`, `bundle sources are
formatted`, `compile the bundle binary`, `bundle the deb`, `report what the binary discloses`,
`report the artifact` and the four setup and upload steps.

### The artifact, and why the two debs differ in size

Each run uploaded one artifact named `lucia-deb`. Downloaded, they read 2,750,190 B and 2,750,112 B —
78 B apart, with the earlier commit's deb the larger of the two. A commit between them that changed one
line of a document cannot have changed the program, so the figure was read to an attribution rather than
left as a difference.

Both debs were extracted and every file compared by digest:

- the extracted trees are byte-identical over all seven files. `usr/bin/lucia-browser` reads 6,993,568 B
  with sha256 prefix `657920524e01136b` in both, `usr/lib/Lucia/gstreamer-1.0/libgsttauriasset.so` reads
  194,696 B with prefix `7e94585bd146e200`, and the four icons and `Lucia.desktop` are equal.
- the two control archives carry the same seven `md5sums` rows. The sets are equal once one comparator is
  applied to both sides; the rows sit in a different order in each.
- `dpkg-deb -c` prints the same paths and the same sizes in both, with the archive entry stamps at 19:04
  and 19:06 in this host's UTC−8 zone. Those are the two runs' own completion times read as 03:04:25Z and
  03:06:25Z.

So the 78 B is packaging metadata — entry order and the recorded stamps — and not a source or binary
change. What follows from it is that a deb's byte total is not a signal that a commit changed the
program, and a figure quoted from it must be quoted together with the extracted tree's digests.

One figure is deliberately not used. The API's `size_in_bytes` for the same two artifacts reads
2,739,005 B and 2,739,359 B, which is not the byte total of either downloaded file, and the gap to the
measured totals is not the same in both cases. No cause for that difference is claimed here; the totals
above are the ones measured on the downloaded files.

The four reads above are re-takeable with four commands, in this order: `gh run download <run> -D <dir>
--name lucia-deb` for each run, `dpkg-deb -x` on each deb, `sha256sum` over every file in both extracted
trees, and `dpkg-deb -e` with `dpkg-deb -c` on each. The scratch is a dated directory under `~/tmp/`,
outside this repository, holding both debs, both extracted trees, both control archives and the three
comparison lists. It is not committed, and `.gitignore` covers only `/target` and `/node_modules`, so
nothing in it can reach a graded tree. The directory is host scratch and may be reclaimed; the commands
are the record, not the path.

### Space

`df --output=source /mnt/cr8os-data | tail -1` read `/dev/sda1`, and `df -B1 --output=avail` read
202,838,122,496 B on `/` and 1,398,657,024 B on the drive in the same command as the stamp
2026-12-19T16:24:12Z. No build ran. The only writes were 5,500,302 B of downloads into the scratch
directory above and this section; the drive was not written to.

### What is owed, and what is not proved

The read of the commit that carries this section is owed to the filing after it. No live conductor read
is made by it: the deb was downloaded and extracted, not installed, and section 7 of
`docs/cod-integration-plan.md` still records that nothing serves `/cod/registry.json` over loopback on
this host. That the two extracted trees are byte-identical says the second commit did not change the
program. It does not say the program is correct, and no row in this section grades it.

## 2026-12-19 — the COD live-read instrument, and the node it reads today (task #43)

`docs/cod-integration-plan.md` section 7 records what a live conductor read needs and names the shape
the instrument must hold: cells that agree, a count, a finding for the cell that does not, and no
hostname printed. That instrument did not exist. This section lands it, reads it over six cases, and
files what the running node answers. Four paths change. `tools/cod-live-read.sh` is new at 205 lines
and sha256/16 `871ca16c07ada1b4`. `package.json` gains one script, `cod:live`, and gains no entry in
`check`, matching `parity:qns:live`. `docs/cod-integration-plan.md` gains the section 7 paragraph, the
section 8 table row and the paragraph under that table. `CONTRIBUTING.md` step 2 names the run and what
it prints. `sh -n` and `dash -n` both read clean over the script.

### What each cell grades, and what each control is for

Cell 1 reads the route and the byte count it sent. Its control fetches a path that is certainly not
registered and requires the same status and the same label from the refusal body, which separates "this
gateway holds no `/cod` route" from "a `/cod` route exists and is refusing this request". Without that
control a 400 would be read as the second case and reported as a defect in the document. Cell 2 runs
`crates/cod-client/examples/registry-probe.rs` over the bytes the route served and requires the parse to
read `pass`, then compares the byte count the probe read against the count curl wrote, so a truncated
fetch cannot be read as a document that parses. Cell 3 re-reads the same bytes under a pin that is
certainly wrong and requires `refused` before the caller's own pin is graded, which separates "the pin
passed" from "the pin was not graded at all"; it then grades `COD_PIN` as 64 lowercase hex and reads one
of the probe's four pin states.

The gateway's authority is graded nowhere in the script, and that is deliberate. The loopback rule is
`cod_client::gateway::fetch_registry`'s, and `crates/cod-client/src/gateway.rs` grades it with
`a_remote_host_is_refused_when_the_url_is_parsed` and `localhost_and_the_ipv6_loopback_address_are_accepted`.
The first draft of this instrument carried its own shell `case` pattern over the gateway URL to read
that rule. It did not match a URL carrying a port, so the first live run failed that cell wrongly, and
the patch was not a wider pattern: a second copy of the rule in a place no crate read grades is a rule
that can drift from the one the crate enforces. The cell was removed and replaced with the comment
naming the two rows that grade it. The script does not call `fetch_registry`, so an authority it accepts
is an authority the crate's reader would refuse, and the script says so.

### The six cases

Cases (a) to (e) ran against two temporary loopback listeners serving documents derived from the
crate's own public synthetic `REGISTRY` fixture in `crates/cod-client/src/gateway.rs` — three conductors
with the cips `cip-a`, `cip-b` and `cip-c`, 625 bytes, no `ring`. Case (d) is that fixture with one cip
written as `cip-a--b`, 628 bytes. Case (f) ran against the node on `127.0.0.1:47832`. Each run's exit
code was read as well as its verdict line.

| Case | Verdict line | Exit |
| --- | --- | --- |
| (a) a document that parses, no pin | PASS: 4 cell(s) agree with the gateway, and 2 cell(s) not reached and named above | 0 |
| (b) the fixture's own sha256 as the pin | PASS: 5 cell(s) agree with the gateway, and 1 cell(s) not reached and named above | 0 |
| (c) a pin that is certainly wrong | FAIL: the served bytes do not match the digest the caller carries | 1 |
| (d) one cip carrying a doubled hyphen | FAIL: the document does not parse, refused with `bad-cip`; the pin cell named as not reached | 1 |
| (e) `COD_PIN` set to `nope` | FAIL: not 64 lowercase hex, so not a digest this crate can compare | 1 |
| (f) the running loopback node | FAIL: answered 400 with 66 bytes, so no document was read; two cells not reached | 1 |

Two readings came out of building case (d), and both are in the landed script. The first is a dependency
defect the case found: cell 3 ran whenever the route opened, so a document that fails to parse made the
certainly-wrong control read `accepted` rather than `refused` — the probe maps any non-digest error with
a pin present to `accepted` — and the run reported a pin mismatch for a document that had no verified
reading to mismatch against. A `parsed` flag now gates cell 3, and the case reports the parse failure
with the pin cell named as not reached. The second is that the control's own value is derived at run
time from bytes the instrument did not fetch, so it is not a constant that could be copied into the
fixture; and case (b)'s pin is the fixture's sha256 computed by the harness, which grades the
verification rule and says nothing about the operator's release record, since no operator digest was
supplied to any case.

### What the running node answers

At 2026-12-19T17:16Z the listener on `127.0.0.1:47832` is `cr8-client` at pid 1929631 and
`systemctl --user is-active cr8-client` reads active, with `cr8-qproxy` at pid 1655 on `127.0.0.1:47833`.
`GET /cod/registry.json` answers 400 over a 66-byte body naming the router's own label for it,
`not_a_site_path`, and a path certainly not registered answers the same 400 with the same label.
`/cod`, `/cod/`, `/cod/registry`, `/cod/registry.jsonx` and `/cod/status` all answer the same shape, and
`/qns/records` still answers 200. Section 7's earlier re-read at 02:08Z stated that the node registers
no route under `/cod`; this read is sharper about what it answers instead of what it does not register,
and both stamps are in section 7. Case (f) is that finding reported by the instrument: one graded cell
failing, the control cell agreeing, and the two document cells named as not reached. That is a transport
finding about the operator's gateway, not a rule this crate breaks.

### The gates, and the space

`npm run test:names` reads PASS over 4 rows with its self-test at 4 breaks, and the register scan over
the four changed paths reads 0 matching lines for each of the 7 entries, printed as counts only so no
entry is reprinted. `npm run test:docs` reads PASS over 9 rows with its self-test at 8 breaks, which
includes `the-manifest-carries-every-script-the-readme-names`: the new script is in the manifest and not
in the README, and that row grades the README's direction. `npm run check` was not run; the change adds
no Rust, no renderer and no bundler input, and the two gates that read text are the two above.

The harness's two listeners are stopped and no process matching the harness name remains; that read was
taken with a command that does not match its own wrapper, after an earlier `pkill -f` in this session
terminated the command carrying it. Scratch stayed outside the repository, under `~/tmp/`, and the trap
in the script removes its own directory. `df -B1 --output=avail` in the same command as the
2026-12-19T17:27:35Z stamp reads 202,463,424,512 B on `/` and 1,398,001,664 B on the drive, whose
source device reads `/dev/sda1`; the drive was read and not written, and the cargo target the six cases
used was set to a directory under host scratch.

### What is owed, and what is not proved

The CI read of this commit is owed to the next filing, as every landing here is. The instrument has not
been run against a gateway that serves the operator's registry, because none serves one on this host, so
case (b) proves the verification rule over a synthetic document and no figure in this section is a read
of a conductor identity. The four front-end gates — `tools/tab-list-local.sh`,
`tools/document-webview-local.sh`, `tools/cod-front-local.sh` and `tools/nav-front-local.sh` — still run
on no push; giving one of them a CI job is a change to `.github/workflows/ci.yml`, which is not this
lane's to make unasked.

## 2026-12-19 — the CI read of `71b5a95`, and an intermittent engine row (task #44)

The section above owed this read. It arrived red on the first attempt and green on the second, over the
same commit, and the cause is in a test helper rather than in the commit.

### The two attempts

Run 50517448955 for `71b5a95`, attempt 1, created 2026-12-19T17:28:58Z and updated 17:33:41Z, reads
`conclusion: failure` with 11 jobs of which 10 succeeded and one did not: `fmt, lint, test
(engine-with-ring)`. Every other step in that job read success — checkout, cache, rustup components,
format, clippy, build in the release profile, and the summary step that surfaces the io_uring path
taken — and the `test` step is the one that failed.

The failing row is `tests::a_measured_state_is_stored_as_the_basis_vector_it_collapsed_to`, panicking at
`crates/nara-engine/src/lib.rs:781` with `called Result::unwrap() on an Err value: "ACL state could not
be stored: No such file or directory (os error 2) (0 of 1 written)"`, and the step's own tally reads
`FAILED. 19 passed; 1 failed`. The matrix entry is `cargo test -p nara-engine --features
quantumfs/io_uring --locked` at `.github/workflows/ci.yml:40`, so this is the ring path.

`gh run rerun 50517448955 --failed` produced attempt 2 on the same commit `71b5a9529018b289c726e1d8b4660e021c3b043c`,
which completed `success` at 17:36:26Z over all 11 jobs, the same job set and no not-success job. Two
attempts of one commit, one failure and one pass, is an intermittent read rather than a deterministic
one, and the commit is not a candidate for it: its five paths are a new shell script, one line in
`package.json`, two documents and `WORKLOG.md`, and it changes no Rust, no renderer and no bundler
input. One reading error is recorded here because it nearly carried a false conclusion: `gh run watch
... | tail -20; echo rc=$?` prints the status of `tail`, which is 0 over a run whose conclusion is
`failure`. The grade in this section is the API's `conclusion` field, not a pipeline's exit status.

### The census, and the one helper that differs

There are five scratch-directory helpers in the workspace, each naming a directory under
`std::env::temp_dir()`. Four carry a discriminator beyond the clock: `crates/quantumfs/src/lib.rs:411`
takes a `tag` argument, `crates/io-uring-layer/src/lib.rs:297` takes one, `shell/src/session.rs:48`
takes one and documents that the tag keeps two modules' rows from colliding, and
`shell/examples/draw_json.rs:38` is an example that runs once per process. The fifth,
`runtime()` at `crates/nara-engine/src/lib.rs:554`, carries the process id and a clock reading and
nothing else, and its eleven rows are the ones that share it.

The mechanism is a hypothesis, not a reproduced cause, and it is stated as one. If the platform clock's
resolution is coarser than a nanosecond — a VM whose realtime clocksource is jiffies-based rather than
TSC-based can be — two rows calling `runtime()` in the same process can be handed the same directory
name. `QuantumFS::new` creates it with `create_dir_all`, which succeeds over an existing directory, so
both rows write into one place; the row that finishes calls `remove_dir_all` on it, and a row still
writing then reads ENOENT. `write_one` at `crates/io-uring-layer/src/lib.rs:274` re-creates the parent
with `create_dir_all` before opening the file, so the window is between that call and the open, which is
narrow and consistent with a failure that appears once in sixteen runs. The error text matches it: the
first and only declared state failed to write, with 0 of 1 written, and the store's own directories were
created by the same process moments earlier.

### The fix

`runtime()` now takes a process-local counter from an `AtomicU64` and puts it in the name between the
process id and the clock reading. A counter is monotonic within a process by construction, so distinctness
no longer depends on any platform clock property, and the clock reading stays where it helps a reader
tell two leftover directories apart. Eleven insertions and one deletion in one file, no call site
changed, and no new dependency.

What no read in this repository proves is recorded rather than implied. No row can deterministically
reproduce a clock collision, so no mutation row is added for this: a row requiring two `runtime()` calls
to return different directories would pass on the old name wherever the clock is fine-grained, and a row
that cannot fail where it runs is not a read. The liburing headers are absent on this host, so the ring
build is read only by the runner; the local read exercises the same helper without the feature, and the
feature changes `quantumfs`'s io layer rather than this test helper.

### The local reads, and the space

`cargo fmt --all --check` reads rc 0. `cargo test -p nara-engine --locked` reads 20 passed, 0 failed, 0
ignored. `cargo clippy -p nara-engine --all-targets --locked -- -D warnings` reads rc 0. All three ran
against the repository's own git-ignored `target/`, which read 2.3 GB before the run, rather than a
scratch copy, because reusing the cache writes less than compiling the crate and its dependencies from
nothing. `df -B1 --output=source,avail /` in the same command as the 2026-12-19T17:38:23Z stamp reads
`/dev/nvme0n1p2` with 202,185,953,280 B available, and the drive's source device reads `/dev/sda1`; the
drive was read and not written.

The CI read of this commit is owed to the next filing, as every landing here is.

## 2026-12-19 — the four front-end gates read locally, and the CI read of `128ba7c` (task #45)

Two reads that were owed. The first is the CI run of the commit the previous section pushed. The second
is the four front-end gates, which grade rows a9 to a14 and which run on no push and in no CI job, so
the tree's state under them had not been read since they landed. Both were taken on a clean tree at
`128ba7c`, and `git status --short` printed nothing before either.

### The CI read of `128ba7c`

Run 50518564299, attempt 1, created 2026-12-19T17:39:35Z and updated 17:43:32Z, reads `conclusion:
success` over 11 jobs with 11 `success` and no other conclusion. That is the same job set the previous
section tallied — the five matrix entries `default`, `io-uring`, `storage`, `engine-with-ring` and
`cod-gateway`, plus `browser shell mutation rows`, `card renderer against the payload`, `license
boundary`, `one release version`, `what the published documents claim about the tree` and `tauri bundle
(deb)` — and the run took 3 minutes 57 seconds. The `engine-with-ring` entry that failed on attempt 1 of
run 50517448955 is green here on the first attempt, which is consistent with the attribution the
previous section filed rather than a fix being proved by it: one green run of an intermittent read is one
sample, and the counter in `runtime()` is argued from its monotonicity, not from this run.

### The four gates

All four were run with `npm run`, in this order, over 128 lines of log at
`~/tmp/lucia-front-gates-20261219T174429Z.log`, which is host scratch outside the repository and may be
reclaimed. Each exit code was read as the command's own status rather than after a pipe.

| Gate | Verdict as printed | Exit |
| --- | --- | --- |
| `npm run test:tabs` | PASS tab list: 4 rows pass on the control and each break moves the rows named for it | 0 |
| `npm run test:nav` | PASS nav front-end: 10 rows pass on the control and each break moves the rows named for it | 0 |
| `npm run test:webview` | PASS document webview: 3 rows over `src-tauri/src` and the cargo registry copy of the pinned tauri | 0 |
| `npm run test:codfront` | PASS cod front-end: 11 rows pass on the control and each break moves the rows named for it, then PASS cod rows: a15, a17, a18 and a19 read green, and every control moved the read it grades | 0 |

The cod-rows half of the last gate printed 42 `ok` lines, counted from the log rather than copied, which
agrees with the figure `docs/cod-integration-plan.md` section 9 publishes for `tools/cod-rows-local.sh`.
The three build-bearing gates compiled the `browser-shell` examples into the repository's own
git-ignored `target/`, and `tools/document-webview-local.sh` read the pinned tauri from the cargo
registry copy at version 2.13.1, naming `src/webview/mod.rs:1043` for the identifier it grades.

What this read closes and what it does not. It closes the gap where rows a9 to a14 had no read at any
push: they are now read locally and recorded here. It does not put them in CI. `tools/tab-list-local.sh`
and `tools/nav-front-local.sh` compile a `browser-shell` example, `tools/document-webview-local.sh` needs
the registry copy of the pinned tauri, and `tools/cod-front-local.sh` builds an example in a scratch copy
under `TMPDIR`; a CI job for them is a change to `.github/workflows/ci.yml`, which is not this lane's to
make unasked, and the question stands recorded in the previous section.

### The space

`df -B1 --output=source,avail /` in the same command as the 2026-12-19T17:46:24Z stamp reads
`/dev/nvme0n1p2` with 202,269,896,704 B available, and the repository's git-ignored `target/` reads 2.3 GB
after the four gates' compiles, the same figure it read before them at 17:38:23Z; the drive's source
device reads `/dev/sda1` and was read and not written. The four gates' own scratch went to `/tmp` under
their own `mktemp` directories, which each script removes.

## 2026-12-19 — the gateway the registry is served from, and the first live read against it (task #46)

The owner asked for the gateway section 7 of `docs/cod-integration-plan.md` records this repository
cannot start, so that the live read has a real document rather than a fixture. It is running now:
`127.0.0.1:47834`, served by a Node script the operator's checkout carries at `tools/cod-gateway.mjs`
beside the tool that derives the registry, started and enabled as the systemd user unit
`cod-gateway.service`. Nothing about it is in this repository: the document is not here, and neither
the script, the unit nor the document path is a tracked path of this tree.

| What was decided | The read that decided it |
| --- | --- |
| the port | `ss -ltnp` reads `127.0.0.1:47832` held by `cr8-client` at pid 1929631, `47833` by `cr8-qproxy` at pid 1655, and `47841` and `47842` by `cr8-client` at pids 1653 and 1654; `47834` through `47840` read free, and `47832` is the listener section 7's 17:16Z re-read found answering `/cod/registry.json` 400 with `not_a_site_path`, so the gateway took 47834 |
| the interpreter | `command -v node` resolves to an fnm multishell path under `/run/user/1000/`, which belongs to a shell session and not to a service; the fnm default alias resolves to v22.23.5 but is user-managed and moves when the default changes, so the unit names `/usr/bin/node`, which reads v18.19.1 at a system path |
| the document | `registry-probe` over the version-4 file at the operator's checkout root reads `parse pass`, 17 conductors and ring 17 over 7494 bytes; over the file the derive tool names as canonical it reads `parse fail` with `unsupported-version`, because that file carries `"version": 3` and `REGISTRY_VERSION` in `crates/cod-client/src/lib.rs` is 4 |
| the names | two candidate names for the script and the unit each carry one entry of the redaction register as a substring, and the pair actually used carries none, so both were renamed before any record named them |
| the response shape | `crates/cod-client/src/gateway.rs`'s `parse_headers` refuses any status outside 200..300 as `Error::Transport` and honours `content-length`, and the crate's own gateway tests read a server sending `content-length` with `connection: close`; `curl -D` over this gateway reads `200`, `content-type: application/json`, `content-length: 7494`, `cache-control: no-store` and `connection: close`, and `cmp` against the document reads byte-identical |

### What the server does, and what it does not

It binds `127.0.0.1` and no other address, reads the document from disk on every request so a
re-derive needs no restart, answers any path other than `/cod/registry.json` with 404 and any method
other than GET with 405, and exits non-zero when the port is held rather than falling back to another
port. It logs one line per request carrying the time, the method, the requested path, the status and
the wall time: no request body, no document path and no conductor field. It sends no digest, because
the digest a read is verified under is a claim the operator types into the window and a response
carrying it would put the operator's release record into every log between here and the browser. It
does not re-grade the document either, for the same reason `tools/cod-live-read.sh` applies no
authority rule of its own: `Registry::from_json` owns that decision, and a second copy of it in the
server would be a copy no crate read grades.

The request-time reading was proved rather than asserted. A second instance was started on port 47898
over a scratch copy of the document, served 7494 bytes, the copy was rewritten to 90 bytes, and the
same instance then served 90 bytes with no restart. The copy and its scratch directory were removed.
The instance's process identity was read from `/proc/<pid>/cmdline` before it was stopped, because the
first stop did not take and `ss -ltnp` afterwards still showed it; a second read of the listener table
now shows 47834 held by the unit's node process alone.

### The first live read

| Run | Verdict as printed | Exit |
| --- | --- | --- |
| `COD_GATEWAY=http://127.0.0.1:47834 sh tools/cod-live-read.sh` | PASS cod live read: 4 cell(s) agree with the gateway, and 2 cell(s) not reached and named above | 0 |
| the same run with `COD_PIN` carrying the document's sha256 | PASS cod live read: 5 cell(s) agree with the gateway, and 1 cell(s) not reached and named above | 0 |

The cell not reached in both runs is the absent-path control, which the instrument skips once cell 1
answers 200 because there is no refusal to compare; the second run reaches the verification cell and
reads `pass`. Both logs are at `~/tmp/lucia-cod-gateway-20261219T181921Z/`, host scratch outside the
repository and reclaimable, and a `grep -c` over each for the digest that was carried reads 0.
`cargo test -p cod-client --locked --features gateway` prints two `test result:` lines, 36 passed and
0 passed for the doc-tests, for 36 passed, 0 failed and 0 ignored at exit 0. `node --check` over the
script and `systemd-analyze --user verify` over the unit each read exit 0; the unit reads active, and
reads enabled after the enable created the `default.target.wants` symlink.

### A formatting defect found in the plan, repaired line-neutrally

`docs/cod-integration-plan.md` section 7 carried 22 prose lines each beginning with a literal `-` and
no space, so the two re-read paragraphs appended earlier on 2026-12-19 rendered as a bulleted list in
which every wrapped line was a separate item. The pattern `^-[^- ]` reads 0 in every other markdown
file in the tree and reads 5 legitimate `- ` bullets inside the plan, so the strip was scoped to lines
373 through 396 of that one file. `wc -l` reads 549 before and after, `git diff --numstat` reads 22
insertions and 22 deletions, and `git show HEAD:` with the same strip applied diffs empty against the
working file, so no word changed. The repair is recorded here because bytes moved in paragraphs that
carry dated stamps even though no claim in them moved.

### What no read here proves

No read calls `fetch_registry` against this gateway. The instrument fetches with curl and grades the
bytes through `Registry::from_json`, so what is proved is that the route answers, that the document
parses under this crate's rules, that the byte count the fetch wrote equals the count the probe read,
and that a pin the caller carries is compared against those bytes. The status code and the framing are
read separately, by `curl -D` over this gateway and by the crate's own gateway tests over a server
sending the same header shape, but the two were not run as one. A conductor resolution against the
gateway would also need a share key the operator carries, which no file in either repository holds, so
no row here resolves one conductor to another.

The digest is published nowhere in this tree, and the operator computes it on this machine over the
document when they carry it. Two things are owed. The derive tool's canonical source names a
version-3 file that this crate refuses, and restating it at version 4 is the operator's repository's
work rather than this one's. And the CI read of this commit is owed to the filing after it.

### The space

`df -B1 --output=source,avail /` at 2026-12-19T18:21:37Z reads `/dev/nvme0n1p2` with 199,932,477,440 B
available, 468G total and 59% used; the drive's source device reads `/dev/sda1` and was read and not
written. The repository's git-ignored `target/` reads 2.3G, unchanged by this task, which compiled one
example that was already built.

## 2026-12-19 — the CI reads of `7bfad51` and `666b909` (task #46, continued)

Two runs, for the two commits this repository carries that have no CI read filed against them. The
section for task #45 filed the run of `128ba7c` and pushed `7bfad51`, whose run was not read before that
section landed. The section for task #46 pushed `666b909` and stated that its run is owed to the filing
after it. This is that filing. No local gate is re-run here and the gateway is not restated.

### The two runs

| Run | Commit | Attempt | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50519307607 | `7bfad51` | 1 | completed | success | 11 | 0 | 2026-12-19T17:46:47Z | 2026-12-19T17:51:10Z |
| 50523182379 | `666b909` | 1 | completed | success | 11 | 0 | 2026-12-19T18:23:37Z | 2026-12-19T18:28:21Z |

The first takes 4 minutes 23 seconds and the second 4 minutes 44 seconds. Both carry the same eleven job
names the sections for `0cf26a0` and `b975e05` tallied: the five matrix entries `default`, `io-uring`,
`storage`, `cod-gateway` and `engine-with-ring`, each printing its own `fmt`, `lint` and `test`, plus
`browser shell mutation rows`, `card renderer against the payload`, `license boundary`, `one release
version`, `what the published documents claim about the tree` and `tauri bundle (deb)`. Neither needed a
second attempt. The `engine-with-ring` entry that failed on attempt 1 of run 50517448955 is green on the
first attempt in both runs here, which is a third and a fourth green sample of that intermittent read and
still not a fix proved by a run.

`tauri bundle (deb)` carries 16 steps in each run and all 16 read `success`. Counting neither the
`Set up job` and `Complete job` wrappers nor the three `Post Run` steps leaves 11, the tally the
`0cf26a0` section filed for that job.

### The two debs, and a second pair that agrees with the first

Each run uploaded one artifact named `lucia-deb`. The API's `size_in_bytes` reads 2,739,343 B for the
first and 2,739,030 B for the second, while the downloaded files read 2,750,110 B and 2,750,200 B by both
`stat -c %s` and `du -b`. The gaps to the downloaded totals are 10,767 B and 11,170 B, which are not
equal, and the API figure orders the two runs the other way from the download totals. No cause for that
difference is claimed here, and the totals below are the ones measured on the downloaded files.

The download totals are 90 B apart with the second commit's deb the larger, against the 78 B the
`0cf26a0` section measured with the earlier commit's deb the larger. That section attributed its 78 B to
packaging metadata rather than to a program change, so this pair was read the same way to see whether the
attribution holds on a second pair. It does.

- the extracted trees are byte-identical over all seven files. `usr/bin/lucia-browser` reads 6,993,568 B
  with sha256 `657920524e01136bd07343dc56882c4e59c413992bd7adf1ae2bf1022b21b867` in both,
  `usr/lib/Lucia/gstreamer-1.0/libgsttauriasset.so` reads 194,696 B, and the four icons and
  `Lucia.desktop` are equal.
- the two control archives carry the same seven `md5sums` rows once one comparator, `LC_ALL=C sort`, is
  applied to both sides.
- `dpkg-deb -c` prints the same 24 paths and the same sizes in both. All 24 archive entries carry the
  stamp `2026-12-19 09:51` in the first and `2026-12-19 10:28` in the second, in this host's UTC-8 zone,
  and those are the two runs' own completion times read as 17:51:10Z and 18:28:21Z.

So the 90 B is entry order and the recorded stamps, and the one commit between the two runs — two
document paths, 148 insertions and 23 deletions, no source — changed no program byte. The conclusion the
second pair reaches is the same one the first reached and is now stated over two pairs: a deb's byte total
is not a signal that a commit changed the program, and the figure that is a signal is the extracted
tree's per-file digest.

The reads are re-takeable in this order: `gh run download <run> -D <dir> --name lucia-deb` for each run,
then `dpkg-deb -x`, `dpkg-deb -e` and `dpkg-deb -c` on each, then `sha256sum` over every file in both
extracted trees, then `LC_ALL=C sort` on both `md5sums` files. The scratch is
`~/tmp/lucia-ci-read-20261219T182900Z/`, host scratch outside this repository, 19,909,026 B by `du -sb`,
of which 5,500,310 B is the two downloads. It is not committed, and `.gitignore` covers only `/target` and
`/node_modules`, so nothing in it can reach a graded tree. The directory is reclaimable; the commands are
the record, not the path.

### The space

`df --output=source /mnt/cr8os-data | tail -1` read `/dev/sda1`, and `df -B1 --output=source,avail,size,pcent /`
read `/dev/nvme0n1p2` with 197,091,049,472 B available, 502,392,610,816 B total and 59% used, in the same
command as the 2026-12-19T18:33:55Z stamp. No build ran: the debs were downloaded and extracted, not
compiled, and the repository's git-ignored `target/` still reads 2.3G. The drive was read and not written.

### What no read here proves

A green run says the tree at that commit passes the eleven jobs. It does not say the gateway works. The
gateway is not in this repository — no tracked path holds the script, the unit or the document — and no CI
job reaches `127.0.0.1:47834`, so the eleven green jobs and the running unit are two unrelated reads. The
read that grades the gateway is `tools/cod-live-read.sh` against it, filed in the task #46 section. No
conductor resolution is proved by either: the fetch is a curl and the parse is `Registry::from_json`, and
no row here resolves one conductor to another.

One item the task #46 section listed as owed is closed by this one, the CI read of `666b909`. The other
stands: the derive tool's canonical source names a version-3 file that this crate refuses, and restating
it at version 4 is the operator's repository's work rather than this one's. The read of the commit
carrying this section is owed to the filing after it.

## 2026-12-19 — the crate's own reader against the live gateway, and the CI read of `a0de98d` (task #47)

Two reads. The first is the CI run of the commit the task #46 section pushed, which that section left
owed to the filing after it. The second is the read the task #46 section named as the one no read there
proved: that `fetch_registry` was called against the gateway. It is now called, by a committed example
the instrument builds and runs.

### The CI read of `a0de98d`

Run 50524619470, attempt 1, event `push`, branch `main`, created 2026-12-19T18:37:10Z and updated
18:41:12Z, reads `conclusion: success` over 11 jobs with 0 not `success`, a run of 4 minutes 2 seconds.
`headSha` reads `a0de98db05ab876cccfe343e96c4c099eb29c628`, the commit `main` pointed at when the task
#46 section pushed. The eleven job names are the set the previous sections tallied: the five matrix
entries `default`, `io-uring`, `storage`, `engine-with-ring` and `cod-gateway`, each with its own `fmt`,
`lint` and `test`, plus `browser shell mutation rows`, `card renderer against the payload`, `license
boundary`, `one release version`, `what the published documents claim about the tree` and `tauri bundle
(deb)`. That last job carries 16 steps and all 16 read `success`, the same tally the `0cf26a0` section
filed for it.

### What the instrument gained

`crates/cod-client/examples/gateway-probe.rs` is new, 111 lines. It calls
`cod_client::gateway::fetch_registry` and prints the line set `registry-probe` prints minus `bytes`,
because `fetch_registry` returns a `Registry` and not the body, and a second fetch to recover the body
would be a second copy of the framing rule in `crates/cod-client/src/gateway.rs`. Its `label()` match
is exhaustive over the 19-variant `Error` enum at `crates/cod-client/src/lib.rs:32-71`, counted from the
enum rather than assumed, so a variant added to `Error` fails this example and `registry-probe` at
compile time instead of letting the two print different labels for one variant. One state differs from
`registry-probe`'s: `not-graded`, for the four variants the reader can return before it holds a body. It
prints no URL, conductor name, domain, address or digest, exits 0 once the reader produced an outcome
and 2 when the URL argument is missing.

`crates/cod-client/Cargo.toml` gained an `[[example]]` stanza with `required-features = ["gateway"]`.
The measurement that decided it: with the stanza removed,
`cargo clippy -p cod-client --all-targets --locked -- -D warnings` — the crate-scoped form of the
command `.github/workflows/ci.yml:63` runs, and that command carries no features — exits 101 with E0432
"unresolved import `cod_client::gateway`" and "could not compile `cod-client` (example
"gateway-probe")". With the stanza restored the same command exits 0. The manifest was restored from a
copy taken before the removal, and both reads of its sha256 match.

`tools/cod-live-read.sh` grew from 205 to 296 lines. It builds both examples under `--features
gateway`, requires each binary to exist before running it, and gained three cells: the reader's own
fetch and parse, the two probes' agreement over the same gateway, and the non-loopback control. Its
header now names a third half and a third control cell.

### The runs

Both against `127.0.0.1:47834`, with `cod-gateway.service` `active` and `enabled` and node pid 2912848
holding the listener, read at 2026-12-19T18:52:36Z.

| Run | Verdict as printed | Exit |
| --- | --- | --- |
| no `COD_PIN` | PASS cod live read: 7 cell(s) agree with the gateway, and 2 cell(s) not reached and named above | 0 |
| `COD_PIN` carried | PASS cod live read: 8 cell(s) agree with the gateway, and 1 cell(s) not reached and named above | 0 |

The crate's reader read 17 conductors and ring 17 in both runs, with the pin `pass` under the digest
the caller carries and `not-supplied` with none. The agreement cell read 17 conductors and ring 17 from
each probe, so the bytes `fetch_registry` fetched are the bytes curl wrote. The control read the rule
`not-loopback` with the pin `not-graded`, which is the refusal `Target::parse` makes before
`to_socket_addrs` and before any connect, cited at `crates/cod-client/src/gateway.rs:86-87`; the
address it hands the reader is from the documentation-reserved TEST-NET-1 block already committed in
`registry-probe.rs`, and it is not printed. The digest is in neither log: a count of the 64-hex shape
returns 0 on each file. The four run logs and the three mutants are at
`~/tmp/lucia-gateway-probe-20261219T184509Z/`, 61,966 B by `du -sb`, host scratch outside this
repository and reclaimable; the commands above are the record and not the path.

### Three mutants, and the defect the third one found

Each mutant is one line of `tools/cod-live-read.sh`, each moved exactly the cell it names, and each read
7 `ok` lines with one `FAIL` over 8 graded cells at exit 1: the control's required rule changed to
`unsupported-url`, the agreement cell's required ring changed to `16`, and the reader's required parse
changed to `fail`.

The third exposed a defect in the instrument rather than in the bar it grades. While the agreement read
sat inside the branch requiring a parse, a parse failure removed that cell from the tally: the run
printed 1 of 7 graded and named no cell that was missing, so the verdict reported fewer cells than the
instrument had run. The agreement read is now its own block gated on whether the reader produced any
reading at all, with two named skip reasons, and all three mutants then read the same 8 graded. What
this leaves for the next cell added here: a cell that can be skipped has to be its own block with a
named skip reason, because a cell nested inside a branch that did not fire disappears from the count.

### The documents

`CONTRIBUTING.md` line 48 names the third half and the third control cell.
`docs/cod-integration-plan.md` section 7 now describes the instrument as grading five things with three
control cells, and carries a fourth dated re-read paragraph at 2026-12-19T18:46Z; the three earlier
dated re-reads and the first-live-read paragraph above them are left exactly as written. Section 8's
live-read row names the reading `fetch_registry` makes, the two probes' agreement and the three control
cells.

### The gates

`npm run check` read exit 0 over 822 log lines, with 14 `PASS` lines and 0 `FAIL` lines. It ran on the
tree carrying the example, the manifest stanza, the tool's three new cells and the fourth-re-read
paragraph, but before the section-7 edit that restates the instrument as grading five things and before
this section. No tool or source file reads `docs/cod-integration-plan.md`: a grep over `tools/`, `src/`
and `crates/` finds the path only inside comments, so that edit cannot move a read the suite took. The
other reads, taken before this section and re-taken on the tree as committed:
`npm run test:names` at exit 0 with its 4 self-test breaks each tripping the row named for them,
`npm run test:docs` at exit 0 with its nine rows each moving on the edit it refuses,
`cargo fmt --all --check` at exit 0, `cargo test -p cod-client --locked --features gateway` at exit 0
with 36 passed, `cargo clippy --workspace --all-targets --locked -- -D warnings` at exit 0 with 0
warning or error lines, and `sh -n` on the tool at exit 0. The scratch is
`~/tmp/lucia-task47-gates-20261219T1852Z/`, 57,963 B by `du -sb`.

### The space

`df --output=source /mnt/cr8os-data | tail -1` read `/dev/sda1` with 1,394,528,256 B available, and
`df -B1 --output=source,avail,size,pcent /` read `/dev/nvme0n1p2` with 196,261,879,808 B available of
502,392,610,816 B, 59% used, in the same command as the 2026-12-19T18:56:06Z stamp. The repository's
git-ignored `target/` reads 2.4G after the builds here, against 2.3G before them. The two scratch
directories are on `/` under `~/tmp`, which is where this host's cross-lane scratch lives, and together
they read 119,929 B.

### What no read here proves

The crate's rules are now read against the live service by the crate that owns them, which is what task
#46's section left open. A conductor resolution is still not proved: resolving one conductor to another
needs the share key the operator carries, which no file in either repository holds. The gateway is not
in this repository — no tracked path holds the script, the unit or the document — and no CI job reaches
`127.0.0.1:47834`, so the eleven green jobs and the running unit remain two unrelated reads. The derive
tool's canonical source still names a version-3 file this crate refuses. The read of the commit carrying
this section is owed to the filing after it.

## 2026-12-19 — the CI read of `1b6620e`, and a third deb pair whose commit changes build inputs (task #47, continued)

The read the task #47 section left owed, plus the artifact read that commit makes possible. `7bfad51`,
`666b909`, `a0de98d` and `1b6620e` differ from one another only in documents and in build inputs of a
crate whose examples do not ship; `1b6620e` is the first of them to add a Rust target and a manifest
stanza, so it is the pair member where a difference in the deb could honestly mean a difference in the
program. It does not.

### The run

| Run | Commit | Attempt | Event | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50526770188 | `1b6620e` | 1 | push | completed | success | 11 | 0 | 2026-12-19T18:58:20Z | 2026-12-19T19:02:04Z |

The run takes 3 minutes 44 seconds, `headSha` reads `1b6620e1fc0d3cc4135157b92bdcb96bb45beaca`, and the
eleven job names are the set the previous sections tallied. No job needed a second attempt.

### What the run reads about the new example

The five matrix jobs each carry the steps `format`, `clippy`, `build (release profile)` and `test`, and
every one of those twenty steps reads `success`. Read against `.github/workflows/ci.yml:59-69`:

- `format` runs `cargo fmt --all --check`, which takes no features, so all five entries grade the new
  example's formatting.
- `clippy` runs `cargo clippy --workspace --all-targets --locked -- -D warnings` with no features in
  any entry. This is the CI confirmation of the measurement the manifest's comment records: without the
  `[[example]]` stanza that command exits 101 with E0432, and with it all five entries pass, because the
  stanza keeps `gateway-probe` out of a feature-free target list.
- `build (release profile)` runs `cargo build --workspace --release --locked`, which selects no
  examples, so it neither compiles nor links the new target into anything that ships.
- `test` runs the matrix command, and for `cod-gateway` that is `cargo test -p cod-client --features
  gateway --locked`. Measured locally on the committed tree, after deleting both
  `target/debug/examples/gateway-probe` and its hashed artifact and touching the source, the same
  command prints `Compiling cod-client` and re-creates `gateway-probe`, so `cargo test` builds the
  example target and the `cod-gateway` entry's `test` step is the step where CI compiles it.

### The third deb pair

Run 50524619470 (`a0de98d`) and run 50526770188 (`1b6620e`) each uploaded one `lucia-deb` artifact.

- the extracted trees are byte-identical over all seven files: one `sha256sum` list per tree, both
  sorted with `LC_ALL=C sort`, diffing at exit 0. `usr/bin/lucia-browser` reads 6,993,568 B with sha256
  `657920524e01136bd07343dc56882c4e59c413992bd7adf1ae2bf1022b21b867` in both, which is the same digest
  the task #46 section's pair recorded, so three commits in a row ship identical program bytes.
- the two control archives each carry a 274 B `control` file, diffing at exit 0, and equal `md5sums`
  rows under one comparator.
- `dpkg-deb -c` prints 24 entries in each with the same names and the same sizes, diffing at exit 0. The
  two archives differ in the recorded stamps: all 24 entries carry `2026-12-19 10:41` in the first and
  `2026-12-19 11:01` in the second, which is this host's UTC-8 reading of each run's own `bundle the deb`
  step end, 2026-12-19T18:41:06Z and 19:01:59Z. That is a sharper attribution than the job-level
  `updated_at` the earlier sections named, and it is the step end rather than the job end.
- the downloaded files read 2,750,200 B and 2,750,188 B by `stat -c %s`, 12 B apart with the later
  commit's deb smaller. The API's `size_in_bytes` reads 2,739,035 and 2,738,993, gaps of 11,165 B and
  11,195 B, which are again not equal to each other, nor to the 10,767 B and 11,170 B the earlier
  sections measured, and again no cause is claimed for that field.

So the rule the `0cf26a0` section filed and the task #46 section confirmed over a second pair now holds
over a third, and this third pair tests it on the case that matters: a commit that changes a workspace
crate's build inputs. The byte total moved by 12 B and no program byte moved at all.

The reads are re-takeable in this order: `gh run download <run> -D <dir> --name lucia-deb` for each run,
`dpkg-deb -x` and `dpkg-deb -e` on each, `find . -type f | LC_ALL=C sort | xargs sha256sum` in each
extracted tree, `LC_ALL=C sort` on both `md5sums`, `dpkg-deb -c` on both, and for the local `cargo test`
read `rm -f target/debug/examples/gateway-probe target/debug/examples/gateway_probe-*` followed by
`cargo test -p cod-client --locked --features gateway --no-run`. The scratch is
`~/tmp/lucia-ci-read-20261219T190330Z/`, host scratch outside this repository and reclaimable.

### The space

`df -B1 --output=source,avail /` read `/dev/nvme0n1p2` with 195,838,246,912 B available at the
2026-12-19T19:03:35Z stamp. The two deb downloads and their extracted trees account for the change since
the task #47 section's read. No bundle compile ran here: the binaries were downloaded, and the only
local build was the `--no-run` test-profile read above, which writes into the repository's git-ignored
`target/`.

### What no read here proves

A green run says the tree at that commit passes the eleven jobs. It does not grade the gateway: no
tracked path in this repository holds the script, the unit or the document, and no CI job reaches
`127.0.0.1:47834`, so the eleven green jobs and the running unit stay two unrelated reads. A conductor
resolution is still not proved — it needs the share key the operator carries, which no file in either
repository holds — and the derive tool's canonical source still names a version-3 file this crate
refuses.

## 2026-12-19 — the CI read of `c6b0ec2`, and section 2's exports are made conditional (task #47, continued)

The read the section above left owed, and the repair of a measurement that the 2026-12-18
document-accuracy section recorded and stated it was leaving.

### The run

| Run | Commit | Attempt | Event | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50527629226 | `c6b0ec2` | 1 | push | completed | success | 11 | 0 | 2026-12-19T19:06:31Z | 2026-12-19T19:11:46Z |

The run takes 5 minutes 15 seconds and `headSha` reads `c6b0ec23607d4980a10c1089c42bfeeae4be8e18`. No
job is on a second attempt: `gh run view 50527629226 --json jobs --jq '.jobs[].conclusion'` prints
`success` eleven times, the not-success name list is empty, and `gh run watch 50527629226 --exit-status`
exits 0. The eleven job names are the set the earlier sections tallied, `tauri bundle (deb)` among them.

### What section 2 said before this commit

`docs/release-checklist.md` section 2 opened with `export TMPDIR=/mnt/cr8os-data/tmp`, then `export
CARGO_TARGET_DIR=/mnt/cr8os-data/target/lucia-ws`, then `npm run check`, and said nothing about when
those two exports are the wrong choice. The 2026-12-18 section recorded the comparison — the drive at
2026-12-18T23:29:25Z read 208,629,760 B available against `/` at 205,146,001,408 B, with the directory
the export names already holding 1,384,919,006 B — and left the decision unstated in the published
document because that pass was graded on document accuracy. This commit puts the decision in the
section.

The three reads that decide it, at the 2026-12-19T19:08:03Z stamp:

- `du -sh target` in this checkout reads 2.4G. It is all `target/debug` and there is no
  `target/release`: `deps` 1.3G, `incremental` 590M, `build` 368M, `examples` 159M. The newest writes in
  that tree are stamped 2026-12-19T19:04:47Z and are the two example binaries and their fingerprints,
  from the `cargo test -p cod-client --locked --features gateway --no-run` read the section above filed,
  so the figure is what a checkout's `target/` holds after the chain plus the probe reads the chain also
  runs. It is a measure of this tree, not a ceiling for a cold one.
- `df -B1 --output=source,avail,size,pcent /mnt/cr8os-data` read `/dev/sda1` with 1,394,180,096 B
  available of 122,064,527,360 B, 99% used.
- `ls /mnt/cr8os-data/target` reads one entry, `lucia-qns`, and `du -sh` over that directory reads 653M.
  The directory the export names, `lucia-ws`, does not exist, so a release run under that export starts
  with no warm cache on the drive.

2.4 GB against 1,394,180,096 B: at this stamp the drive is smaller than the tree the chain writes, and
the exports would fill it partway through the run. Both figures were re-taken at 19:13:53Z, after the
commit this section reads had been pushed: the drive read 1,394,151,424 B available and `/` read
195,202,494,464 B, so the ordering is not a one-minute number. The board carries rows from two other
sessions stamped 19:04:30Z and 19:04:52Z, which is what the paragraph's instruction to re-read both
figures at the moment of the run is for.

### Where each claim in the inserted text is read

"The front-end gates in the chain take their scratch from `mktemp -d`" is read from six files.
`tools/shell-mutants.sh:74`, `tools/shell-render-local.sh:51`, `tools/tab-list-local.sh:52`,
`tools/cod-front-local.sh:53`, `tools/nav-front-local.sh:43` and `tools/document-webview-local.sh:54`
each call `mktemp -d "${TMPDIR:-/tmp}/lucia-…XXXXXX"`, so they follow `TMPDIR` with nothing stated. Five
of the six then point `CARGO_TARGET_DIR` inside that scratch root — `tools/shell-mutants.sh:113`,
`tools/shell-render-local.sh:130`, `tools/tab-list-local.sh:133`, `tools/cod-front-local.sh:130` and
`tools/nav-front-local.sh:148` and `:155` — so those builds follow `TMPDIR` and not the caller's
`CARGO_TARGET_DIR`. `tools/document-webview-local.sh:46` names no `cargo` in its tool list and builds
nothing. `.github/workflows/ci.yml:109` and `:150` already give that behaviour as the reason those two
steps set no `CARGO_TARGET_DIR`.

Line counts and citations. `docs/release-checklist.md` reads 236 lines at `c6b0ec2` and 252 after this
edit: 16 insertions, 0 deletions, all inside section 2 and above the paragraph that enumerates the chain.
Every reference to that file in a tracked path names a section or a step, and none carries a line number:
`git grep -n -E 'release-checklist[^ ]*:[0-9]+' -- .` prints nothing, which is why 16 inserted lines move
no citation. The one line count that file carries in this log is `docs/release-checklist.md` 229 to 236 in
the 2026-12-18 section, which stays as the read of its own stamp.

### Checks on the tree carrying this section

`npm run test:names` exits 0 over 4 rows and its self-test exits 0 over 4 planted breaks. `npm run
test:docs` exits 0: 9 rows graded, 0 failing, and each of the nine moves on the edit its row refuses.
`cargo fmt --all --check` exits 0. Those three ran on the tree carrying the checklist paragraph before
this section was appended; `npm run test:names` ran again afterwards, because `WORKLOG.md` is one of the
tracked paths its third row scans, and no path was edited between that run and the commit.

### What no read here proves

Nothing grades the inserted paragraph. No term of `npm run check`, no CI job and none of the six gate
scripts reads `docs/release-checklist.md`; the closest instrument, `tools/doc-claims-test.mjs:98-99`,
takes `README.md` and `ARCHITECTURE.md` as its subjects. The paragraph is a host-policy instruction
whose inputs are two `df` reads and one `du` read, and a reader re-takes all three rather than trusting
the stamps recorded above — several agents write on this host, and `/mnt/cr8os-data/target` belonged to
another lane at both stamps here. The gateway is still ungraded by CI, a conductor resolution is still
unproved, and the derive tool's canonical source still names a version-3 file this crate refuses. The
read of the commit carrying this section is owed to the filing after it.

## 2026-12-19 — `npm run cod:live` reaches the gateway with no override, and the CI read of `e367742` (task #48)

The read the section above left owed, and a one-line defect in an instrument that section made readable.

### The run

| Run | Commit | Attempt | Event | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50528793375 | `e367742` | 1 | push | completed | success | 11 | 0 | 2026-12-19T19:17:47Z | 2026-12-19T19:21:23Z |

3 minutes 36 seconds, no job on a second attempt, and the not-success name list is empty.

### The defect

`tools/cod-live-read.sh` took its default endpoint from `tools/qns-live-read.sh:24`, where
`127.0.0.1:47832` is the node that serves `/qns/records`. For the COD read that port is the wrong service:
measured on `e367742` at 2026-12-19T19:21:12Z, `curl` gets 400 with 66 bytes there for
`/cod/registry.json`, while `127.0.0.1:47834` — the port `docs/cod-integration-plan.md` section 7 records
the gateway on — answers 200 with 7,494 bytes. The two runs that show what that cost:

| Command | Exit | Verdict as printed |
| --- | --- | --- |
| `sh tools/cod-live-read.sh`, no `COD_GATEWAY` | 1 | `FAIL cod live read: 1 of 3 graded cell(s) failed, and 4 cell(s) not reached` |
| `COD_GATEWAY=http://127.0.0.1:47834 sh tools/cod-live-read.sh` | 0 | `PASS cod live read: 7 cell(s) agree with the gateway, and 2 cell(s) not reached and named above` |

So the published one-command form reported a transport finding about a service that is not the gateway on
every host where the gateway was running, and the instrument's own control cell made that reading honest
rather than merely red: `47832` answers the registry route and an unregistered path with the same 400 and
the same `not_a_site_path`, which the instrument names as the absent-route shape. Nothing in the record had
caught it because every run in this log and in the plan states its endpoint, and the task #47 section's
runs are recorded as "Both against `127.0.0.1:47834`" at `WORKLOG.md:2186`, which under the old default
could only mean passing `COD_GATEWAY`.

### The change

`tools/cod-live-read.sh` goes from 296 to 299 lines, 5 insertions over 2 deletions: the default at :49 is
`http://127.0.0.1:47834` and the header at :38-41 names the port, the document section that records it and
what overriding it to `47832` reads. Its sha256 reads
`7255d61029a22c5dfdb67a5b9d647024ea65428e2d0ea75393150e9952b9fd65` and `sh -n` exits 0 on it. No other
tracked path named that default: `git grep -n "COD_GATEWAY"` over `e367742` returns the script's two lines
and one `WORKLOG.md` row, so no citation moved.

Two documents follow it. `docs/cod-integration-plan.md` 622 to 644 lines (+23/−1) gains a dated paragraph in
section 7 carrying both tables of reads above and names the trap at `tools/cod-live-read.sh:58` as the
reason no scratch survives, and its section 8 live-read row now states the default endpoint beside the
override. `docs/release-checklist.md` 252 to 256 (+6/−2) adds `npm run cod:live` to the list of what grades
the COD path in section 8, which named only fixtures and `tools/parity-local.sh` before, and states in the
same bullet that none of the three resolves a conductor. No tracked path cites a line number in either
document: `git grep -n -E 'cod-integration-plan\.md:[0-9]+' -- .` and the same expression for
`release-checklist` both print nothing.

### Reads on the final tree

`npm run cod:live` with `CARGO_TARGET_DIR`, `COD_GATEWAY` and `COD_PIN` absent from the environment exits 0
and prints `PASS cod live read: 7 cell(s) agree with the gateway, and 2 cell(s) not reached and named
above`, and `ls -d /tmp/lucia-cod-live.*` reads nothing after it. `COD_GATEWAY=http://127.0.0.1:47832 sh
tools/cod-live-read.sh` still exits 1 with the same absent-route attribution, which is the direction the
control cell exists to keep working. Before those, `systemctl --user status cod-gateway.service` read
`loaded active running` and `ss -ltnp` put `127.0.0.1:47834` on node pid 2912848 at 19:21Z.

`npm run test:names` exits 0 over its 4 rows and its self-test's 4 planted breaks, re-run after this section
was appended because `WORKLOG.md` is in the paths its third row scans. `npm run test:docs` exits 0: 9 rows
graded, 0 failing, each moving on its own planted edit; its subjects are `README.md` and `ARCHITECTURE.md`,
neither of which this commit changes. `cargo fmt --all --check` exits 0. The five run logs are at
`~/tmp/lucia-cod-live-default-20261219T192112Z/`, 24K of host scratch outside this repository. No bundle
build ran: the only compiles were the two example targets, once against this checkout's warm `target/` and
once cold into the instrument's own scratch on `/`, which read 195,642,953,728 B available at 19:22:09Z
while the drive read 1,393,991,680 B at 99% used.

### What no read here proves

The default port is a host fact about the operator's gateway, not a rule this crate grades, and no offline
instrument can reach it: `tools/cod-live-read.sh` is absent from `npm run check` and from every CI job, and
`tools/doc-claims-test.mjs:98-99` takes `README.md` and `ARCHITECTURE.md` as its subjects. A host with no
gateway on `47834` reads the same exit 1 with the absent-route finding, which is the correct report and is
not a pass. The gateway still serves a document whose digest is not published, the digest cell is still
graded only when the caller supplies `COD_PIN`, a conductor resolution still needs the share key no file in
either repository holds, and the derive tool's canonical source still names a version-3 file this crate
refuses. The read of the commit carrying this section is owed to the filing after it.

## 2026-12-19 — the chain of section 2 run verbatim, and the CI read of `4c307be` (task #48, continued)

The read the section above left owed, and the read that checks the published command form the section
before that put in the checklist.

### The run

| Run | Commit | Attempt | Event | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50529677765 | `4c307be` | 1 | push | completed | success | 11 | 0 | 2026-12-19T19:26:24Z | 2026-12-19T19:29:49Z |

3 minutes 25 seconds, no job on a second attempt, the not-success name list empty and `gh run watch
50529677765 --exit-status` exiting 0.

### `npm run check` with no exports

`docs/release-checklist.md` section 2 publishes two forms of the chain run, and the second one — no
`TMPDIR`, no `CARGO_TARGET_DIR` — is the branch the `e367742` section added for a host where the drive is
smaller than the tree the chain writes. No section of this log records the chain having been run in that
form. The environment
was read first at 2026-12-19T19:26:45Z: `TMPDIR=[unset]`, `CARGO_TARGET_DIR=[unset]`, `/` at
195,542,478,848 B available, `/dev/sda1` at 1,393,823,744 B and 99% used, this checkout's `target/` at 2.4G.
`npm run check` was then run in that environment, with nothing prepended to it.

It exits 0. Start 19:26:50Z, end 19:28:55Z, 2 minutes 5 seconds, log at
`~/tmp/lucia-check-chain-20261219T192650Z.log` (827 lines, host scratch outside this repository): 14 `PASS`
lines, 0 `FAIL` lines, and 26 `test result: ok` lines against 0 `test result: FAILED`. The named verdicts,
in the order the chain prints them:

| Gate | Verdict as printed |
| --- | --- |
| `sh tools/check-version.sh` and its self-test | `PASS release version`, then 6 breaks each tripping the row named for them |
| `node tools/check-bundle-config.mjs` and its self-test | 13 rows over `src-tauri`, `src`, `shell` and the bundle job, then 16 breaks each tripping one row |
| the workspace tests | 26 `test result: ok`, largest counts 56, 46, 36, 26 and 20 passed |
| `tools/shell-mutants.sh` | `PASS shell mutants: the control passes 46 of 46 tests and each mutant moves exactly the rows named` |
| `tools/shell-render-local.sh` | 8 rows on the control, each break moving the rows named for it |
| `tools/tab-list-local.sh` | 4 rows, same discipline |
| `tools/document-webview-local.sh` | 3 rows over `src-tauri/src` and the cargo registry copy of the pinned tauri |
| `tools/cod-front-local.sh` and `tools/cod-rows-local.sh` | 11 rows, then a15, a17, a18 and a19 green with every control moving the read it grades |
| `tools/nav-front-local.sh` | 10 rows, same discipline |
| `tools/check-licensing.sh` and its mutants | `PASS license boundary`, 7/7 rows named, each mutant's rc 1 |
| `tools/check-doc-claims.sh` | 9 rows graded, 0 failing, each moving on its own planted edit |

The two filesystem reads bracket the run: `/` went from 195,542,478,848 B to 195,537,883,136 B, a
difference of 4,595,712 B, and the drive from 1,393,823,744 B to 1,393,741,824 B. Several agents write on
this host, so the first figure is an upper bound on what this run added rather than an attribution, and the
second is what the run put on the drive: nothing, since `TMPDIR` was unset and the five building front-end
gates take their scratch from `mktemp -d` under `/tmp`. That is the behaviour the section now states.

What this run does not measure is a cold chain. `target/` held 2.4G before it and the run added at most
4.6 MB to `/`, because the workspace, the examples and the mutant copies' dependencies were already built.
The 2.4 GB the checklist publishes is the size of the target tree such a run occupies, which is the figure
the drive comparison needs, not the bytes one warm run writes.

### What the chain does not reach

`check` excludes `test:names` and both live reads, as section 2 records. The `cod:live` default that the
task #48 section changed is therefore not graded by this run either: it was graded by the two live runs
filed there, `npm run cod:live` at exit 0 with 7 cells agreeing and the `127.0.0.1:47832` override at exit 1
with the absent-route attribution, and by no CI job, since none reaches the gateway.

`npm run test:names` (4 rows, self-test 4 breaks) and `npm run test:docs` (9 rows) were re-run after this
section was appended, with `cargo fmt --all --check`, and all three exit 0 on the tree carrying it; no path
was edited between those runs and the commit.

### What no read here proves

A green chain says the tree at `4c307be` passes the sixteen terms of `check` on this host with a warm cache.
It says nothing about a cold release run, nothing about the gateway, and nothing about a conductor
resolution, which still needs the share key no file in either repository holds. `docs/release-checklist.md`
section 7's two repository settings and its branch-protection read-back remain undone and are the owner's,
the v0.1.0 tag remains the only release line cut, and the derive tool's canonical source still names a
version-3 file this crate refuses. The read of the commit carrying this section is owed to the filing after
it.

## 2026-12-19 — the CI read of `5c6e51b`, and the drive read again at 0 B available (task #48, continued)

### The run

| Run | Commit | Attempt | Event | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50530169476 | `5c6e51b` | 1 | push | completed | success | 11 | 0 | 2026-12-19T19:31:19Z | 2026-12-19T19:36:07Z |

4 minutes 48 seconds, no job on a second attempt, the not-success name list empty, and
`gh run watch 50530169476 --exit-status` exiting 0. The read was taken at 2026-12-19T20:21:00Z, after the
run had closed, and prints `headSha` `5c6e51b42f43b17d409a54830612b946eec8b615`. The eleven job names are
the seven `.github/workflows/ci.yml` declares with `rust` expanded over the five `matrix.include` entries
at `:31-43`. Eleven is not one of the two figures `tools/doc-claims-test.mjs` grades: `ciJobKeys` at `:291`
compares the declared keys to the number in README's "Seven CI jobs" line at `README.md:69`, and
`ciMatrixEntries` at `:313` compares the matrix rows to the "five-entry feature matrix" phrase at
`README.md:70-71`, which the reader's `\s+` matches across the line break.

### The drive figure section 2's condition was written against moved again within the hour

`e367742` made section 2's two `CARGO_TARGET_DIR` exports depend on a `df` read of the drive and added the
sentence "Re-take both `df` reads at the moment of the run." Three reads of `/dev/sda1` taken after that
commit:

| Instant | Available | Percentage used |
| --- | --- | --- |
| 2026-12-19T19:28:55Z | 1,393,741,824 B | 99% |
| 2026-12-19T20:15:00Z | 0 B | 100% |
| 2026-12-19T20:19:45Z | 1,011,068,928 B | 100% |

The first row is the closing read of the chain run filed in the section above; the second and third were
taken in this one, each in the same command as the `df` claim. Across 51 minutes the drive therefore went
from 1.39 GB free to nothing and back to 1.01 GB, against a target tree the checklist sizes at 2.4 GB. A
chain run with the exports set unconditionally in that window stops with an ENOSPC finding inside the
build rather than a code finding, and the second row above is the shape the no-export branch of section 2
exists for. `df` reports 100% for both of the last two rows because it rounds the percentage up; the
available column is the figure that distinguishes them. `/dev/nvme0n1p2` read 195,081,732,096 B available
and 60% used at the 20:19:45Z instant.

None of the growth belongs to this repository. `find /mnt/cr8os-data -xdev -type f -newermt @1797708300`
walked the drive from 2026-12-19T20:20:00Z to 20:20:10Z and printed 201 files totalling 418,558,070 B,
grouped here by the second path component: 382,218,240 B over 6 files under `tmp/cr8os-fold`,
29,484,238 B over 6 files under `tmp/m779-63bstrap`, 6,848,776 B over 182 files under `lanes/luci-merge`,
and 6,816 B over 7 files under `connect-aevov/miniodata`. The bound is passed as an epoch because a date
string in `-newermt` is parsed in this host's UTC−8 zone, so `2026-12-19 19:25` names 03:25Z on the 20th.
The walk ran after the 0 B read, so it sees only files still present: bytes written and removed inside the
window are absent from the 418,558,070 B figure, which is a lower bound on what was written rather than a
complete account. No path in that list is a tracked path of this repository, and nothing was deleted from
the drive to file this section; the removal of another lane's scratch is that lane's decision.

### State at filing

Reads taken before this section was appended:

- `git status --short` empty, `git rev-parse HEAD origin/main` both printing
  `5c6e51b42f43b17d409a54830612b946eec8b615`, `git rev-list --count origin/main..HEAD` 0 and the reverse
  direction 0, so the pushed tip and the working tree were the same commit.
- `systemctl --user is-active cod-gateway.service` reads `active`, and
  `curl -s -o /dev/null -w '%{http_code} %{size_download}' http://127.0.0.1:47834/cod/registry.json`
  printed `200 7494` at 20:21:00Z. The endpoint `tools/cod-live-read.sh` now defaults to was serving the
  document the plan records at the moment this section was filed. The system manager reads that unit
  `inactive`: it is a user unit, so `--user` is the read.
- The cited scratch, re-read: `~/tmp/lucia-check-chain-20261219T192650Z.log` 47,659 B over 827 lines;
  `~/tmp/lucia-cod-live-default-20261219T192112Z` 5,324 B of content in 5 logs, occupying 24K of blocks;
  `~/tmp/lucia-ci-read-20261219T190330Z` 19,908,107 B. All three are host scratch outside the repository.
  `ls -d /tmp/lucia-cod-live.*` matches nothing, which is the `rm -rf` trap at
  `tools/cod-live-read.sh:58` having run after each live read.
- Tasks: #48 is closed. #15 stays blocked on the account store the owner is preparing, and #20 stays
  paused by the owner's ruling of 2026-12-15.

`npm run test:names`, `npm run test:docs` and `cargo fmt --all --check` were run after this section was
appended, on the tree carrying it, and all three exit 0; no path was edited between those runs and the
commit.

### What no read here proves

The CI read above grades `5c6e51b`, and the tree carrying this section is one commit later, so the read of
that commit is owed to the filing after it. Nothing here grades a conductor resolution, which needs the
share key no file in either repository holds, and nothing here reaches the gateway from CI: no job on
either runner connects to `127.0.0.1:47834`, so the live read stays a host-local instrument.
`docs/release-checklist.md` section 7's two repository settings and its branch-protection read-back remain
the owner's, `v0.1.0` remains the only release line cut, and the derive tool's canonical source still names
a version-3 file this crate refuses.

## 2026-12-19 — the fold panel plan, and the CI read of `b5cf227` (task #49)

### The run

| Run | Commit | Attempt | Event | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50535501392 | `b5cf227` | 1 | push | completed | success | 11 | 0 | 2026-12-19T20:24:01Z | 2026-12-19T20:29:05Z |

5 minutes 4 seconds, no job on a second attempt, the not-success name list empty and
`gh run watch 50535501392 --exit-status` exiting 0.

### What the plan was written against

`docs/fold-panel-plan.md` is 182 lines and is the only path that commit carries. Its two load-bearing reads
are both in the node's own source. `cr8-client-rs/src/server.rs` maps `/` to `panel_html` at `:293` and
declares the fold routes beside it — `/q3-tier-status` `:314`, `/q3-fold-weights` `:315`, `/q3-rotate` `:316`,
`/upload` `:295`, `/upload-status` `:296`, `/upload-jobs` `:297` and `DELETE /upload-jobs/:job_id` `:331` — so
the panel page and the fold are one loopback server on 47832 (`:28`, bound at `:244`), not two services.
`cr8-client-rs/src/q_cors.rs:153-154` admits an origin only when the scheme is `http`, the host is
`127.0.0.1` or `localhost` and the port is 47832, which is why the plan puts the request in `shell/src`
rather than in the page. The three byte-moving routes are gated (`:624`, `:1275`, `:1333` through
`bare_refusal` at `:590`) and the two fold-status handlers read only `State`, so phase 1 needs no session
token. Live reads at 2026-12-19T20:32:50Z, taken without starting a fold: `/q3-tier-status` answers 200 with
6 connected orbitals, `lastFoldTs` 0 and `shardCount` 0 on every orbital, and `/upload-jobs` answers 200 with
`{"count":0,"jobs":[],"ok":true}`. `POST /q3-fold-weights` was not called, because it starts work on the
owner's node. The panel page itself is `~/.cr8os/panel/index.html`, 3,855 lines, whose fold button is at `:823`
and whose `q3FoldWeights` handler fetches `http://localhost:47832/q3-fold-weights` at `:3128`.

The absence read: `git grep -in -E 'cr8panel|cr8-panel|cr8gui' -- .` returns 0 lines over tracked paths, while
24 lines name `cr8-client` as the mesh transport. So this is new surface, not a repair of a claim the
repository already makes.

### The build the owner can run today, and what was read on it

No local build was run. The deb was taken from CI: artifact `lucia-deb` of run 50530169476, 2,750,202 B,
sha256 `f6714bcdadf11128caf79e0ea0103d77d33e5dbb658ed3a8673b6be628309717`, carrying `usr/bin/lucia-browser`
at 6,993,568 B with sha256 `657920524e01136bd07343dc56882c4e59c413992bd7adf1ae2bf1022b21b867` — the digest
three earlier runs also produced. `ldd` on that binary prints no `not found`, `libwebkit2gtk-4.1-0` 2.52.6 is
installed, and the three loopback services the page uses are listening: 47832 (`cr8-client`, pid 1929631),
47833 (`cr8-qproxy`, pid 1655) and 47834 (the COD gateway, pid 2912848).

The extracted binary was run on display `:0` at 20:26:51Z. It stayed up (pid 3299534, 183,504 KB resident)
with an empty stderr log, and `wmctrl -lp` listed a window named `Lucia`. The captured frame shows the tab
strip, the `ADDRESS` row with `Open`, `Back`, `Forward` and `Reload`, the `ACL PROGRAM` row with `Run`, the
`CONDUCTOR` row with `GATEWAY`, `REGISTRY DIGEST`, `SHARE KEY` and `Resolve`, and the `MESH` grid — which is
the surface the owner's report of 2026-12-18 did not have, because `/usr/bin/lucia-browser` is the 2026-12-15
v0.1.0 binary and names neither `render/nav.js` nor `render/cod.js`.

What this section does not verify is the address row driven from the desktop. `xdotool windowactivate`,
`windowfocus`, a pointer click inside the address field and `type` plus `Return` left the rendered state
unchanged, and `gnome-screenshot -w` returned a byte-identical PNG (md5 `d09af636d6c00fbc910ab6eed34835a7`)
for two captures 45 seconds apart, so that capture path cannot tell a stale frame from an unchanged one. The
owner's Chrome session was active on the other monitor, so further focus-stealing was stopped rather than
pursued. The mesh path itself is measured from this host outside the app: `curl -x http://127.0.0.1:47833`
fetched `http://cr8panel.q/` at 200 over 136,860 B and `http://aevov.q/` at 200. Whether the same fetch
happens when a person types into Lucia's `ADDRESS` row is a read the next section owes, and it needs the
owner's own keystrokes or a capture path that is not cached.

Installing the deb is the owner's: it replaces the root-owned `/usr/bin/lucia-browser`. The command is
`pkexec dpkg -i ~/tmp/lucia-deb-use-20261219T2026Z/art/Lucia_0.1.0_amd64.deb`, and the trial process above
was left running so the window is on the desktop now.

### What no read here proves

The plan settles no code path: sections 3 to 6 of `docs/fold-panel-plan.md` are proposals graded by
instruments that do not exist yet, and its section 9 names the three decisions that are the owner's. Nothing
here grades a conductor resolution, which needs the share key no file in either repository holds, and no CI
job reaches 47832 or 47833. The CI read of `2aa8de6` and of the commit carrying this section are owed to the
filing after it.

## 2026-12-19 — the fold plan's citations re-read at the node, and the CI reads of `2aa8de6` and `b5b218d` (task #49, continued)

### The runs

| Run | Commit | Attempt | Event | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50536503774 | `2aa8de6` | 1 | push | completed | success | 11 | 0 | 2026-12-19T20:33:48Z | 2026-12-19T20:38:37Z |
| 50536762795 | `b5b218d` | 1 | push | completed | success | 11 | 0 | 2026-12-19T20:36:21Z | 2026-12-19T20:40:45Z |

4 minutes 49 seconds and 4 minutes 24 seconds. `gh run watch 50536503774 --exit-status` and
`gh run watch 50536762795 --exit-status` both exited 0, and the not-success name list is taken after the
completed read: a job still in flight has an empty `conclusion`, so the same filter run early reports
`tauri bundle (deb)` as not-success when it has only not yet finished.

### What the re-read found, and it was not only coordinates

`docs/fold-panel-plan.md` section 2 was written from an excerpt rather than the file, and eight of its line
numbers pointed elsewhere: `panel_html`'s candidate list `:450-459` is `:389-396`, `upload` `:617` is `:544`,
`upload_status` `:793` is `:720`, `upload_jobs_list` `:815` is `:742`, `q3_tier_status` `:1806` is `:1748`,
`q3_fold_weights` `:1859` is `:1801`, `q3_rotate` `:1900` is `:1842`, and the gate sites `bare_refusal`
`:590`, `upload` `:624`, `retrieve` `:1275`, `get_file` `:1333` are `:517`, `:550`, `:1201`, `:1259`. The
subject of `d9dfc90` says "six" and the list above is the correct count; the body of that commit carries the
same eight. The reads that hold unchanged from the first filing are `server.rs:28` and `:244` for the loopback
bind, `:293` and the route declarations `:295-:297`, `:314-:316`, `:331`, the fold library's `grm_fold`
`fold.rs:70`, `fold_tier` `:334`, `fold_range` `:452`, the 2 MiB threshold `:17` and the checkpoint directory
`:216`, and the panel page's 3,855 lines with the Fold button at `:823` and its fetch at `:3128`. The tree was
pinned as the checkout that builds the running node: server.rs 3,575 lines, sha256 prefix `9efd9f6d44ce`,
mtime 2026-12-02T14:37:36Z. Two other `cr8-client-rs` copies exist on this host, at 2,346 and 2,381 lines, so
an unqualified `server.rs` line number cannot be reproduced by a reader who does not know which tree it came
from. That is why the plan now states the tree.

Two claims moved with the citations, and both were in the direction of more exposure, not less. First,
`byte_path_refusal` at `:482-489` returns `None` for `Anonymous` (`:487`) on the bare route, so a loopback ask
that presents nothing is served: the file fold never needed a token that Lucia could supply, and the draft's
Decision C — where would a token come from — was answering a question the node does not ask. Second, six of
the seven routes in the table read no headers at all: `POST /q3-rotate` (`:1842`) moves about 10% of the shard
ring per call, and `DELETE /upload-jobs/:job_id` (`:2319`) calls `std::fs::remove_file` at `:2340` on a path
built from the job's own record. So section 3's Decision C is now which routes the shell is allowed to name,
and section 6 gained row f10 for it: a literal search of `shell/src/fold.rs` must find the two phase-1 route
names and neither `q3-rotate` nor `upload` nor `upload-jobs`. The counter-reading that keeps phase 1 bounded
is also in the tree: `perform_tier3_fold` at `q3_manager.rs:272` works over in-memory chunks, and `q3_manager.rs`
(490 lines) carries no `fs::write`, `File::create` or `temp_dir` call, so the weights fold writes nothing. The
disk path belongs to `fold.rs:164` and `:216`, which the upload side reaches.

The CORS paragraph said the node admits loopback origins "and nothing else". `q_cors::allows` at `:158-166`
has four branches: `loopback_origin` `:153-154`, `extension_origin` `:128-135`, `served_q_origin` `:141-142`,
and the operator's configured list at `:165`. Decision A survives that correction because of the scheme test,
not the host test: the bundle registers its assets under the `tauri` scheme, so the page's origin is
`tauri://localhost`, and both `http`-requiring branches fail before the host or port is read. The plan now
names that reason and says the live read prints the status the node returns rather than leaving the refusal
inferred.

### The row that fired while the correction was being written

The first draft of the new paragraph carried an absolute path into the tracked file, and
`npm run test:names` returned FAIL on `no-confidential-name-in-tracked-paths` for it. The path is out and the
row is green again. Recorded because the register worked on a document nobody had reviewed yet, which is the
case it was written for, and because the failure arrived in the same command that was meant to confirm a pass.

### State at filing

`docs/fold-panel-plan.md` is 209 lines, one path changed in `d9dfc90`, 68 insertions and 41 deletions, no
source or tool file in that commit. `origin/main` read `d9dfc9019cc50ae85545a8ebfddaf2eff5fe884b` after the
push with `git rev-list --count origin/main..HEAD` at 0. Gates on this tree: `npm run test:names` rc 0 (4 rows,
self-test 4 breaks), `npm run test:docs` rc 0 (9 rows, 0 failing), `cargo fmt --all --check` rc 0. The loopback
services are still up at the same pids: 47832 (`cr8-client`, 1929631), 47833 (`cr8-qproxy`, 1655), 47834
(COD gateway, 2912848), and a fresh `curl` of `http://127.0.0.1:47834/cod/registry.json` read 200 over 7,494 B
at 2026-12-19T20:43:58Z with the bytes and their digest left unread on this page.

### What no read here proves

Sections 4 to 8 of the plan are still proposals: rows f1 to f10 are graded by `tools/fold-panel-local.sh` and
`tools/fold-live-read.sh`, neither of which exists, and no code has landed for the fold surface. The trial
window is still running (pid 3299534) and its address row is still unverified from the desktop, for the
capture reason recorded in the section above. Nothing here grades a conductor resolution, which needs the
share key no file in either repository holds. The CI read of `d9dfc90` (run 50537388884, queued 20:42:46Z) and
of the commit carrying this section are owed to the filing after it.

## 2026-12-19 — the licensing boundary in `LICENSE`, and the CI reads of `d9dfc90` and `1693cd2` (task #50)

### The runs

| Run | Commit | Attempt | Event | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50537388884 | `d9dfc90` | 1 | push | completed | success | 11 | 0 | 2026-12-19T20:42:46Z | 2026-12-19T20:47:54Z |
| 50537548344 | `1693cd2` | 1 | push | completed | success | 11 | 0 | 2026-12-19T20:44:24Z | 2026-12-19T20:48:52Z |

5 m 8 s and 4 m 28 s. `gh run watch 50537388884 --exit-status` and `gh run watch 50537548344 --exit-status` both
exited 0, and both not-success lists are empty on a read taken after the completed status, which is the
discipline the section above names. `1693cd2` is the commit that filed the reads of `2aa8de6` and `b5b218d` and
owed its own; the two rows above close that debt.

### What the owner ruled, and what this tree states now

The instruction of 2026-12-19T21:05Z was about the proprietary tree's settings message, and the ruling it carries
has a public side: which components may be licensed outward, and which two may not. `LICENSE` had §1 on the
browser shell and UI under MIT and §2 on the orchestration backplane under GPL-3.0, and nothing about that
boundary, so a reader of this repository could not tell what a licence conversation with the operator would
cover. §3 now states it: the GRM fold engine (crate `grm-fold`) and the compression engine carried by the
proprietary Luci build are outside this repository and outside both grants above, and the remaining proprietary
components may be licensed by the operator to this browser or to any other party, on request. The README's
license list gained the matching third line.

`crates/cod-client/src/tests.rs:346` already carries the string `grm-fold.js` inside a registry-record fixture,
and no `grm-fold` crate or `compression.rs` is in this tree: a rooted search over the repository returns that
fixture and two object-file names under `target/` whose hash strings happen to contain `grm`, and nothing else.
So §3 names two engines this repository does not hold, which makes it checkable here rather than a reference to
text a reader cannot open.

### What the Luci side carries

`baed3d3`, on branch `license-notice` of the proprietary tree over `c64256e`, puts the same ruling on the settings
About tile and extends that tree's `tools/check-settings-wiring.mjs` with an eighth row,
`licensing-notice-names-both-exclusions`, which bounds the notice's own block and refuses it when either
exclusion is unnamed. That tree reads `PASS settings wiring: 8 rows` rc 0 and `PASS settings wiring self-test:
11 breaks each tripped the row named for them and no other` rc 0, two of those breaks being a dropped exclusion
and a deleted notice. Unit 45 of that tree's `docs/meshwork-plan.md` carries the record.

### Gates on this tree

`npm run test:licensing` rc 0 — `PASS license boundary`, then `PASS licensing gate names each rule it claims
(7/7 rows)`. `npm run test:names` rc 0 over 4 rows and 4 self-test breaks. `npm run test:docs` rc 0 over 9 rows.
`cargo fmt --all --check` rc 0. Two paths carry the change, `LICENSE` at 8 added lines and `README.md` at 1;
the commit carrying this section adds `WORKLOG.md`.

### What no read here proves

Nothing in this section grants anything. §3 states a boundary the owner sets: a licence is given per request, and
no request has been made, granted or recorded here. This repository holds a copy of neither engine, so no row
here grades one. The CI read of the commit carrying this section is owed to the filing after it.

## 2026-12-19 — the CI read of `6703cee` (task #50)

### The run

| Run | Commit | Attempt | Event | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50543756298 | `6703cee` | 1 | push | completed | success | 11 | 0 | 2026-12-19T21:46:32Z | 2026-12-19T21:51:06Z |

4 m 34 s, <https://github.com/aevov/lucia-browser/actions/runs/50543756298>. `gh run watch 50543756298
--exit-status` exited 0, and the per-job list below was read after the run reported `completed`, so no row here is
a snapshot of a run still in flight:

| Job | Status | Conclusion |
| --- | --- | --- |
| fmt, lint, test (default) | completed | success |
| fmt, lint, test (engine-with-ring) | completed | success |
| fmt, lint, test (io-uring) | completed | success |
| fmt, lint, test (storage) | completed | success |
| fmt, lint, test (cod-gateway) | completed | success |
| browser shell mutation rows | completed | success |
| card renderer against the payload | completed | success |
| license boundary | completed | success |
| one release version | completed | success |
| tauri bundle (deb) | completed | success |
| what the published documents claim about the tree | completed | success |

Two of those jobs grade what `6703cee` changed. `license boundary` runs `npm run test:licensing` and
`what the published documents claim about the tree` runs `npm run test:docs`. The commit is 62 added lines over
three paths — `LICENSE` 8, `README.md` 1, `WORKLOG.md` 53, 0 deletions — so those two runs are the first reading of
§3 by the published-document gates, and the other nine jobs passing is the read that the addition broke nothing
else in the set CI covers.

### What this run does not reach

The proprietary side of the same ruling is not in this run. `aevov/luci-browser`'s private workflow has only a
`workflow_dispatch` trigger, so a push there starts nothing, and the reads that grade the settings notice —
`tools/check-settings-wiring.mjs` at 8 rows and 11 self-test breaks, and the stub render in
`build/unit45-licensing-notice/about-render.log` — are local runs filed in that tree's Unit 45 record rather than
CI results. `tauri bundle (deb)` in the table above builds this repository's own bundle, which holds neither
engine. And the CI read of the commit carrying this section is owed to the filing after it.

## 2026-12-19 — the standing list re-read, a tenth document row, and the CI read of `fae5f1c` (task #51)

### What the log said and what the tree holds

`## What is not implemented` is the one section of this log written in the present tense, so a reader takes it as
current. Item 4 stated: "The browser shell is absent: no `src/`, no `src-tauri/`, so no window, tab or canvas
consumes `NaraRuntime::get_draw_queue`, and `cargo tauri build` has nothing to build." That was the state on
2026-12-15, when the section was written, and it is not the state now. `src/`, `src-tauri/` and `shell/` are all in
the tree, and the engine's queue is read: `Session::new` takes the handle from `NaraRuntime::get_draw_queue` at
`shell/src/session.rs:16`, `Session::draw_since` returns the commands past a cursor at `shell/src/session.rs:31`,
the `draw_payload` command reads it at `src-tauri/src/main.rs:212` and registers at `src-tauri/src/main.rs:373`,
and `src/main.js:55` paints that payload into the element declared at `src/index.html:88`. Item 4 now says that,
keeps the half of the original that is still true — nothing drains the queue — and is 11 added lines for 4 removed.

Item 7 gained the clause "which are not in this repository" after `specs/qns` and `specs/htq`. `ls specs` prints
`No such file or directory`, so the clause is true, and it is what keeps the section carrying an absence claim the
new row can read after item 4 stopped making one.

### The tenth row

`tools/doc-claims-test.mjs` gained `the-log-calls-no-carried-path-absent`. It reads the region between the
`## What is not implemented` heading and the next `## ` heading, splits it into sentences, keeps a sentence only
when it carries one of ten phrases (`is absent`, `are absent`, `` no ` ``, `does not exist`, `do not exist`,
`were removed`, and the singular and plural forms of `is not in this tree` and `is not in this repository`), and
refuses any backticked token of path shape whose path exists. Rows 2 and 3 read the opposite direction, that a path
a document names must exist, so they could not grade this defect. The phrase list leaves out `not a library export`
and `is not vendored`, which deny a property of a file the tree holds rather than the file.

Before the log edit, the reader over the tree printed
`FAIL the-log-calls-no-carried-path-absent: 2 path(s) called absent and carried by the tree: src …; src-tauri …`
with `rows graded: 10, failing: 1` and exit 1. After it, the row prints
`note the-log-calls-no-carried-path-absent: 2 path(s) the standing list asserts absent, 0 of them in the tree` and
holds. The note is there so a reader of a green run can see the row read two claims rather than zero.

`tools/check-doc-claims.sh` gained the matching plant, which inserts
`8. The navigation surface is absent: no `src/render/`.` into the section of a scratch copy, and the control that
requires that edit to fail the named row and leave the other nine green. The driver no longer pins its row count:
`declared_names` reads the row names out of the reader's own source (`^row(` and `^pathRow(` at column 0), cell 2
requires one verdict line per declared name and requires the green count to equal that number, and the PASS
sentence prints the figure it read. The reader is 563 lines over ten rows and the driver 315 lines over twelve
cells.

### Gate reads on this tree

`sh tools/check-doc-claims.sh` rc 0 — `PASS document claims: README.md, ARCHITECTURE.md and the standing list in
WORKLOG.md state the surface the tree holds, and each of the 10 rows moves on the edit it refuses`. `sh
tools/check-no-operator-name.sh` and the same with `self-test` rc 0 (4 rows, 4 breaks). `sh tools/check-licensing.sh`
rc 0 with `PASS license boundary`, and `sh tools/check-licensing-mutants.sh` rc 0 with 7/7 rows firing. Four paths
change: README.md 1 for 1 (the `npm run test:docs` comment names the third document), WORKLOG.md, and the two
instruments.

### The CI read of `fae5f1c`

| Run | Number | Commit | Event | Status | Conclusion | Jobs | Not-success | Created | Updated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50544330962 | 66 | `fae5f1c` | push | completed | success | 11 | 0 | 2026-12-19T21:52:26Z | 2026-12-19T21:56:11Z |

3 m 45 s, <https://github.com/aevov/lucia-browser/actions/runs/50544330962>. `gh run view 50544330962 --json jobs`
reports 11 jobs and a list of 0 whose conclusion is not `success`, read after the run reported `completed`; the two
that grade the log are `license boundary` and `what the published documents claim about the tree`. This closes the
debt the section above names. The CI read of the commit carrying this section is owed to the filing after it.

### What no read here proves

The row reads the standing section's sentences and nothing else. A false absence phrased without one of the ten
phrases, or written in a dated entry below the section, passes unseen. The coordinates item 4 now prints are
readable file and line numbers, verified by opening those files on this host; no row in this gate compares a
line number in a document against the file it cites.
