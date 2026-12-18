# Security policy

This is the community edition of the Lucia browser, published by WPWakanda LLC. The
document states what the shipped code does, which parts of it a report about is useful,
which parts a report about is not, and how to send a report privately.

The claims below are bounded by what is in this tree. Where a capability is described in
[ARCHITECTURE.md](ARCHITECTURE.md) and has no code, it says so.

## Supported versions

| Version | Supported |
| --- | --- |
| `0.1.x` | yes |
| anything earlier | no |

`0.1.x` is the release line cut by [docs/release-checklist.md](docs/release-checklist.md).
One number names one release: every workspace member manifest, `src-tauri/Cargo.toml` and
`package.json` declare it, and the tag carries the same digits. That is read, not assumed:

```bash
sh tools/check-version.sh
```

The line is `0.x` rather than `1.x` deliberately. The bundle has an address bar, a tab strip and
a document surface as of 2026-12-18, so the part of a browser that meets untrusted content is in
this tree; it has not been run against hostile content, and no read here measures what a served
document can reach beyond the policy `browser_shell::CSP` states. Two absences keep the number
below `1.0.0` on their own: nothing of an operator's is stored, since tabs live for the lifetime
of the process and a card layout is written nowhere, and there is no signing key here, so the best
trust grade a tab can print is `digest`. `docs/browser-shell-plan.md` section 6 records the store
as the next task and `docs/navigation-plan.md` section 7 records what the navigation increment
does not do. A `1.0.0` tag would describe a product this repository does not build.

## How to report

Report a vulnerability privately rather than as an issue:

1. Open the repository's Security tab and choose **Report a vulnerability**, at
   `https://github.com/aevov/lucia-browser/security/advisories/new`. That form reaches the
   maintainers and no one else. It is only reachable once a repository administrator has
   enabled it under Settings, Code security and analysis, and that step is recorded in
   `docs/release-checklist.md`.
2. Include: the commit or tag, the operating system, what you ran, what you expected, and
   what the code did. A transcript of the command is more useful than a description.
3. Do not include anything that identifies your own infrastructure. Operator node
   addresses, hostnames, registry digests, name records you actually own and any private
   key material are yours, and a report does not need them. If a reproduction needs a
   node, say so and a maintainer will build one.
4. Do not post the details in an issue, a pull request, a discussion or a commit message
   while the report is private.

We aim to acknowledge a report within five business days and to state a fix, a mitigation
or a reasoned decline within thirty days. Findings are credited in the release notes unless
you ask not to be. Please give us the chance to ship before disclosing: 90 days from our
first reply is what we ask.

## What the shipped code actually does

The bundle is one window that runs one page. `src-tauri/src/main.rs` registers two commands
and nothing else:

| Command | What it does |
| --- | --- |
| `run_acl` | runs an ACL program against the engine and returns a card count |
| `draw_payload` | returns the next draw batch as JSON, or the cards already placed |

The page in `src/` renders those cards on a canvas. No bytes the browser resolves reach the
webview: `shell/src/resolve.rs` and `shell/src/cod.rs` return results to their caller and no
call site passes them to the page. See `docs/browser-shell-plan.md` section 7.

Consequences that follow from that shape, and that a reporter should know before spending
time on them:

- The browser holds no signing key. This is the owner's ruling of 2026-12-14, recorded in
  `PROTOCOLS.md` section 6.1. Peer identity is delegated to `cr8-client`, so a `.q` name
  resolves only through the operator's local forwarder on `127.0.0.1:47833`, and the node's
  own `POST /qns/query` answers 401 to an unsigned frame.
- With no key pinned, the best trust state a resolved name reaches is `digest`: the bytes
  match what one gateway said it would serve. The page reports that state rather than
  presenting it as trust. A report that a node can lie about a record it serves is a
  description of this design, not a vulnerability in it.
- The forwarder and the gateway behind it are loopback services with no authentication of
  their own. A process already running as your user on the same machine can read and answer
  those requests. That is the operator's node, not this repository, and a report needs to
  show what the browser does with the answer that it should not do.
- The ACL interpreter is an evaluator for programs the page runs. It is not a sandbox and no
  claim is made that it is one. A finding that an ACL program can do what ACL programs do is
  not a vulnerability; a finding that it can reach a command the bundle does not register is.

## Known gaps, stated plainly

These are absent because they are not built, not because they were reviewed and passed:

- There is no content sandbox between the page and the process, because there is no
  untrusted document surface yet. When navigation lands, this section changes.
- Nothing is persisted remotely. User data and card layouts are not stored: no code in this
  repository writes either, so a layout does not survive a restart. The account store that
  will hold them is `docs/browser-shell-plan.md` section 6 and task `#15`.
- QuantumFS stores and retrieves content-addressed chunks. It has no replication, erasure
  coding or error correction. See `ARCHITECTURE.md` section 3.
- The COD conductor path in `shell/src/cod.rs` verifies a registry against a digest the
  caller pins. There is no published registry digest to pin yet, so the path is graded by
  fixtures rather than by a live conductor. See `PROTOCOLS.md` section 5.4.

## What is graded, so a fix stays fixed

Every item below is a check in this repository that fails when the property is broken, and
each one is run on every push by `.github/workflows/ci.yml`.

| Property | Command | Breaks when |
| --- | --- | --- |
| The shell library reaches no webview, so no windowing dependency is in its graph | `cargo tree -p browser-shell --locked` | a `tauri`, `wry` or `webkit` entry appears |
| The bundle config is what the bundler accepts, before anything compiles | `node tools/check-bundle-config.mjs` | a documented field takes an undocumented value, the CSP names a remote origin, or the front-end needs an inline style the policy would drop |
| The shipped binary publishes neither an internal symbol nor the tree it was built in | `node tools/check-bundle-config.mjs` | `src-tauri/Cargo.toml` loses `strip = true` from its own `[profile.release]` table, or the `bundle` job stops passing `--remap-path-prefix` |
| One release version | `sh tools/check-version.sh` | two declarations disagree, or `src-tauri/tauri.conf.json` grows a version field that would label the artifact instead of the manifest |
| The license boundary | `sh tools/check-licensing.sh` | a crate under `crates/` stops naming GPL-3.0-only, or a manifest outside it claims GPL |
| The shell refuses what it is written to refuse | `sh tools/shell-mutants.sh` | a rule about a refusal stops being visible to the acceptance rows |
| The renderer reads the payload field for field | `sh tools/shell-render-local.sh` | the front-end and the Rust encoder disagree about a name or a value |

The two gates that end with `self-test` grade themselves the same way: they copy their inputs
to a scratch directory, break one rule there, and require exactly the row that names that rule
to report it.

The row about the binary is graded twice, once as a setting and once as a number. The gate reads
that `src-tauri/Cargo.toml` declares `strip = true` and that the bundle job sets
`--remap-path-prefix`; the `report what the binary discloses` step of the same job then prints
`nm --defined-only | wc -l` and `strings -n 8 | grep -c '^/home/runner'` for the artifact that run
built. Run 49638124907 predates both settings and answered 29,132 and 264. A build is reproducible
in what it discloses only as far as this repository's own sources reach: a dependency that embeds
an absolute path through a macro no remap covers would still appear, which is why the step prints
counts rather than asserting zero.

## Scope

Out of scope: the operator's node, `cr8-client`, the mesh services behind the forwarder,
denial of service against any third-party host, and anything that requires already having the
user's account or their machine. Reports about this repository's own code, its dependency
manifests and its workflows are in scope.
