# Fold panel plan: the node's EmpressFold routes behind a Lucia command

This plan answers the owner's request of 2026-12-19 to let a person fold from inside the Lucia browser
interface rather than only from the Cr8Panel page. It is filed with no code in the tree: sections 1 and 2
record what was read, sections 3 to 6 state what would change and how each change is graded, and sections 7
to 9 state what this increment leaves alone and what it waits on.

Reads were taken on 2026-12-19 against repository commit `b5cf227` and against the node binary
`~/.local/bin/cr8-client`, 6,428,520 B, sha256 beginning `e535add983838bb1eaf29164c740ab54`, dated
2026-12-18, listening on `127.0.0.1:47832` as user unit `cr8-client.service`.

## 1. What the tree has today

Twelve commands are registered in `src-tauri/src/main.rs:371-384`: `run_acl`, `draw_payload`, `list_tabs`,
`create_tab`, `close_tab`, `focus_tab`, `navigate`, `go_back`, `go_forward`, `reload`, `get_url`,
`resolve_conductor`. The shell modules behind them are the eleven files in `shell/src`. The renderer reaches
them through `window.__TAURI__.core.invoke` read at `src/main.js:38-39`, and the two paint-only renderers
`src/render/nav.js` and `src/render/cod.js` hold no origin literal and no secret — the rule their gates
grade, recorded at `src/render/nav.js:16-18` and `src/render/cod.js:23-24`.

The page has five sections: the tab strip and address row (`src/index.html:13-29`), the ACL program form
(`:35-47`), the conductor form (`:52-83`) and the mesh canvas (`:87-89`).

Nothing in this repository names the panel. The rooted read
`git grep -in -E 'cr8panel|cr8-panel|cr8gui' -- .` returns 0 lines over tracked paths. The 24 lines that
match `cr8-client` are the mesh transport already documented at `ARCHITECTURE.md:77-78` and
`SECURITY.md:95`. The word `fold` in this tree names two unrelated things: the field carry fold at
`crates/qns-client/src/field.rs:290` and a fixture string at `crates/cod-client/src/tests.rs:346`.

The installed package is one release behind the tree. `/usr/bin/lucia-browser` is 6,610,504 B dated
2026-12-15 and names neither `render/nav.js` nor `render/cod.js`; the deb built by CI run 50530169476
carries `usr/bin/lucia-browser` at 6,993,568 B, sha256
`657920524e01136bd07343dc56882c4e59c413992bd7adf1ae2bf1022b21b867`, and names both. That is the difference
between the page the owner saw on 2026-12-18 and the page this plan starts from.

## 2. The API this increment is built against

The panel and the fold share one server: the node. Its routes are declared in
`cr8-client-rs/src/server.rs`, and the panel page is served by that same node — `:293` maps `/` to
`panel_html`, whose candidate files are listed at `:389-396`, the operator's copy being
`~/.cr8os/panel/index.html` (3,855 lines, title at `:6`). The fold button on that page is `:823`, and its
handler `q3FoldWeights` at `:3124` fetches `http://localhost:47832/q3-fold-weights` at `:3128`. So Lucia is
not integrating with a separate service; it is calling the routes the panel already calls.

Every line below is read at the `cr8-client-rs` checkout this host builds the running node from: server.rs
3,575 lines, sha256 prefix `9efd9f6d44ce`, mtime 2026-12-02T14:37:36Z. Cite that tree, not another copy of
the crate: three exist on this host and they differ by over a thousand lines, so an unqualified `server.rs`
line number is not reproducible.

| Route | Declared | Handler | Credential on the bare route | What it returns |
| --- | --- | --- | --- | --- |
| `POST /upload` | `:295` | `:544` | refused only if a credential is presented and the node cannot name it (`:550`) | `{ok, jobId}`; the job is inserted at `:634` with `status` `folding` (`:637`), and `done`/`error` are the completed forms the list filter reads at `:754` |
| `GET /upload-status` | `:296` | `:720` | none read — `State` and `Query` only | one job's `status`, `percent`, `label`, `merkle` |
| `GET /upload-jobs` | `:297` | `:742` | none read | `{ok, count, jobs[]}`, and jobs older than 60 s are dropped at `:752` |
| `DELETE /upload-jobs/:job_id` | `:331` | `:2319` | none read | removes the job and `std::fs::remove_file`s its temp upload at `:2340` |
| `GET /q3-tier-status` | `:314` | `:1748` | none read | `totalFolds`, `totalShards`, `totalMoth`, `totalQueen`, `totalMother`, `totalEmpress`, `totalBytesFolded`, `lastFoldTs`, `rotationCount`, `connectedOrbitals`, `totalOrbitals`, `orbitals[]` |
| `POST /q3-fold-weights` | `:315` | `:1801` | none read | `foldId`, `status`, `inputSize`, `mothCount`, `queenCount`, `motherCount`, `empressCount`, `shardCount`, `modelsFolded`, `note`; or `ok:false` with the node's own untrained-weights message at `:1806` |
| `POST /q3-rotate` | `:316` | `:1842` | none read | the rotation result; it moves about 10% of shards across the ring (`:1843`) |

`BYTE_PATHS` at `:466` names five routes — `upload`, `upload-status`, `upload-jobs`, `retrieve`, `file` — and
the comment at `:462-465` says the last two of the first three carry the gate on the site form only. On the
bare loopback route the gate is `byte_path_refusal(false, …)` at `:482-489`, applied in `upload` at `:550`,
`retrieve` at `:1201` and `get_file` at `:1259`, and it returns `None` for `Anonymous` at `:487`. So an ask
that presents nothing is served, and only `Unresolvable` — a token the node could not name — is refused with
`session_expired` through `bare_refusal` (`:517`), whose detail text at `:523` is "this route moves file
bytes; present a session this node can name, or ask it under a site prefix". The fold-status, fold-weights,
rotate, jobs-list and delete handlers take no headers at all, so they need no credential.

The fold itself is library code in the node, not in this repository: `grm_fold` at
`cr8-client-rs/src/fold.rs:70`, `fold_tier` at `:334`, `fold_range` at `:452`, over a 2 MiB disk-tier
threshold at `:17`, writing checkpoints into `std::env::temp_dir()/cr8os-fold` at `:216`.

Two transport facts govern where Lucia's half of the call can live. The node binds loopback only
(`server.rs:28` names port 47832, `:244` binds `[127, 0, 0, 1]`). And the node's cross-origin answer is one
function: `q_cors::allows` at `cr8-client-rs/src/q_cors.rs:158-166` admits an `Origin` when it is a loopback
`http` origin on the node's own port (`:153-154`; the port is `CR8_CLIENT_PORT` else `DEFAULT_NODE_PORT`
47832, `:38` and `:112-115`), or a `chrome-extension`/`moz-extension` origin (`:128-135`), or the `http`
origin of a `.q` site the node serves (`:141-142`), or a name in the operator's configured list (`:165`). The
shipped bundle registers its assets under the `tauri` scheme, so the page's own origin is
`tauri://localhost`: `split_origin` yields scheme `tauri`, and the two `http`-requiring branches fail on it.
That is the citation behind Decision A, and the live read in section 8 prints the status the node returns for
a renderer-originated ask rather than leaving the refusal to be inferred.

Measured on the running node at 2026-12-19T20:32:50Z, without triggering a fold: `GET /q3-tier-status` answers
200 with `connectedOrbitals` 6, `lastFoldTs` 0 and `shardCount` 0 on every orbital; `GET /upload-jobs`
answers 200 with `{"count":0,"jobs":[],"ok":true}`. Both asks carried no credential, which is the table's
"Credential on the bare route" column confirmed rather than inferred. `POST /q3-fold-weights` was not called:
it starts a fold on the owner's node, and that is the owner's to trigger.

## 3. The three decisions the API forces

Decision A: the call lives in the shell, not in the page. The four branches of `allows` do not name the
bundle's own origin, so a `fetch` from the `tauri://localhost` webview is answered without an
`Access-Control-Allow-Origin` header and the browser withholds the body. It also keeps any credential out of
the renderer, which is where the conductor form already put that boundary (`src/render/cod.js:23-24`). The
new code therefore follows the `navigate` shape: the page invokes a command, `shell/src` performs the request
and returns a string the renderer paints. This tree already hand-rolls loopback HTTP twice over —
`crates/qns-client/src/proxy.rs:23,247,271` and `crates/cod-client/src/gateway.rs:105,112` — so the fold
client adds no dependency and reuses the `MAX_RESPONSE_BYTES` discipline at
`crates/qns-client/src/proxy.rs:45`.

Decision B: "fold" is two operations and they are not the same risk. The weights fold sends no file bytes and
returns tier counts; `perform_tier3_fold` at `q3_manager.rs:272` works over in-memory chunks, and the file
carries no `fs::write`, `File::create` or `temp_dir` call in its 490 lines, so phase 1 writes nothing to disk.
The file fold is the other case: it streams a document to `POST /upload`, the node writes it under its temp
directory, and the fold library spills checkpoints into `std::env::temp_dir()/cr8os-fold` once a residual is
over the 2 MiB threshold (`fold.rs:164`, path at `:216`). Phase 1 ships the weights fold and the tier read.
Phase 2, the file fold, is separated on two reads: the bare route needs no credential at all
(`server.rs:487`), so the ask is not gated by anything Lucia could add, and the volume those checkpoints land
on measured 0 B available at 2026-12-19T20:15:00Z and 1,011,068,928 B at 20:19:45Z, holding
`/mnt/cr8os-data/tmp/cr8os-fold` where 382,218,240 B of another lane's checkpoints already sit. A fold that
cannot write is a fold that fails midway, and it fails on the owner's node.

Decision C: which routes Lucia offers, given that six of the seven above read no credential. `POST /q3-rotate`
(`server.rs:1842`) moves about 10% of the shard ring per call, `POST /q3-fold-weights` starts a fold, and
`DELETE /upload-jobs/:job_id` (`:2319`) removes a file from disk at `:2340`. None of them asks who is asking.
So the surface Lucia compiles in is the whole answer to "can a page fold my node": phase 1 takes
`GET /q3-tier-status` and `POST /q3-fold-weights` only, and the gate row f10 below refuses a shell that can
reach a third route. Where a token would come from, if the owner later wants the authenticated site form, is
the owner's ruling of 2026-12-18 on the registry digest applied by analogy: typed into the window for that
session, held for one request, never stored, never logged, never printed. The alternative — asking under a
site prefix — would put a mesh site label into a tracked file of a public repository, which the name register
in `tools/check-no-operator-name.sh` exists to refuse.

## 4. What the front-end may print, and what it must not

May print: the six tier counts, `foldId`, `status`, `shardCount`, `totalBytesFolded`, `lastFoldTs`, the
orbital count, a job's `percent` and `label`, and the node's own error text when it refuses.

Must not print: a session token, an orbital's `domain` or `qpid`, any absolute path the node reports, the
contents of a folded document, or any entry of the name register. `orbitals[]` carries site labels, so the
shell reads the array's length and nothing else, and a row in the new gate plants a label in a fixture and
requires that it does not reach the printed line.

The section is labelled by what it does — "Fold" with the node's tier names beside it — and no control
claims a result the read did not produce.

## 5. What changes in each directory

| Path | Change |
| --- | --- |
| `shell/src/fold.rs` | new: the loopback request for `q3-tier-status` and `q3-fold-weights`, the response's typed shape, the byte ceiling, and the two refusals (non-loopback target, oversized answer) |
| `shell/src/lib.rs` | export `fold_status` and `fold_weights`, beside the existing `outcome` and `cod` exports |
| `src-tauri/src/main.rs` | two commands appended to the `generate_handler!` list at `:371-384`, taking the node address as an argument so no address literal is compiled in |
| `src/index.html` | one section after the conductor form: a status row, a Fold button, and the tier counts as labelled cells |
| `src/render/fold.js` | new: paints the counts and the refusal text, reads exactly the names in its `FIELDS`, holds no address literal |
| `src/main.js` | import the renderer, wire the button, and keep the missing-`invoke` guard the other sections use |
| `src/styles.css` | rules for the new section, matching the existing panel classes |
| `tools/fold-panel-local.sh`, `tools/fold-panel-test.mjs` | new gate: the rows in section 6 and their planted breaks |
| `tools/fold-live-read.sh` | new read against a running node, published as `npm run fold:live` |
| `package.json` | `test:fold`, `fold:live`, and `test:fold` appended to `check` |
| `README.md` | `:78` "Four gates" becomes five with the new alias named, which the doc-claims row re-grades |
| `PROTOCOLS.md`, `ARCHITECTURE.md`, `docs/release-checklist.md` | the fold routes as a protocol section, the new paths in the table, one checklist line for `fold:live` |
| `WORKLOG.md` | one section per landing task, with its reads |

## 6. Acceptance rows

The gate is `sh tools/fold-panel-local.sh`, and each row is graded by a control that plants the edit it
refuses, in the form `tools/cod-front-local.sh` already uses.

| Row | Read | Break that must trip it |
| --- | --- | --- |
| f1 | the shell reads `totalMoth`, `totalQueen`, `totalMother`, `totalEmpress` from the tier answer and prints all four | rename one key in the fixture: the row fails, the other rows stay green |
| f2 | a fold answer's `foldId` and `status` reach the printed line together | drop `foldId` from the typed shape |
| f3 | the renderer reads exactly the names in its `FIELDS` and no others | add a field to the Rust side only |
| f4 | the renderer holds no address literal and prints the node's answer, not a constructed URL | plant a `127.0.0.1:47832` literal in the renderer |
| f5 | a non-loopback target is refused before any connect, naming the rule | delete the loopback check in `shell/src/fold.rs` |
| f6 | an answer over the byte ceiling is refused rather than truncated | raise the ceiling past the fixture's answer |
| f7 | an orbital's `domain` and `qpid` never reach a printed line, over a fixture that carries both | let one label through |
| f8 | `ok:false` from the node prints the node's own message and no count is invented | substitute a local error string |
| f9 | the two commands are registered and reachable in the handler list | remove one from `generate_handler!` |
| f10 | the shell's path set is exactly `q3-tier-status` and `q3-fold-weights`: a literal search of `shell/src/fold.rs` finds those two route names and neither `q3-rotate` nor `upload` nor `upload-jobs` | add a third route to the shell's path table |

`tools/fold-live-read.sh` grades the same shapes against the running node and prints one line per cell with
a verdict that sets the exit code: the tier read, the jobs-list read, the non-loopback control, and the
`/q3-fold-weights` cell — which the script only reaches when the operator names it, because it starts work
on the owner's node.

## 7. What this increment does not do

- It runs no fold inside Lucia. `grm_fold` and `fold_range` stay in the node; Lucia is a client of the
  routes, which is the same division the conductor path uses.
- Phase 1 moves no file bytes, so it needs no session token and writes no checkpoint.
- It adds no CI job. The new gate is machine-only like the four already named at `README.md:78-79`, and
  adding a job to `.github/workflows/ci.yml` is a change the owner has not asked for.
- It changes no storage tier rule and deletes no checkpoint. The node owns `$TMPDIR/cr8os-fold`; the
  382,218,240 B measured there on 2026-12-19 belongs to another lane's run and is that lane's to remove.
- It adds no dependency, no signing key, no persistence and no conductor resolution. A resolution still
  needs the share key no file in either repository holds.
- It does not touch the proprietary `luci` tree. If the owner wants the fold surface there as well, the
  same seven routes apply, and the Dioxus/esu packaging question stays where it was paused on
  2026-12-15.

## 8. The instruments, and which run them

| Instrument | Command | Runs in |
| --- | --- | --- |
| `tools/fold-panel-local.sh` | `npm run test:fold` | `npm run check`, and no CI job |
| `tools/fold-live-read.sh` | `npm run fold:live` | neither: it reaches the operator's node, as `cod:live` does |
| `tools/check-no-operator-name.sh` | `npm run test:names` | `npm run check`, and it grades the new tracked paths |
| `tools/check-doc-claims.sh` | `npm run test:docs` | `npm run check`, and it re-grades README's gate count |

## 9. Status

Filed 2026-12-19 with no code landed. Three things are the owner's to settle before phase 1 is cut: which
tree carries it (this public one, or the proprietary `luci` tree, or both), whether phase 2's file fold is in
scope now that the drive it checkpoints onto measured 0 B available on 2026-12-19, and whether the owner
wants `POST /q3-fold-weights` reachable from the browser at all, since it starts work on the node that also
serves the panel.
