# Release checklist

This is the procedure for cutting a release of the Lucia browser from this repository. Each
step states the command and what the command has to print for the step to pass. Steps that
cannot be run on the writing machine say so and name the machine that runs them.

Two things are deliberately not released here. No crate is published: the version fields in
the manifests name the artifact, not a crates.io release, and `browser-shell`, `qns-client`
and `cod-client` are consumed by path. And no macOS or Windows bundle is produced:
`src-tauri/tauri.conf.json` sets `bundle.targets` to `["deb"]`, which
`node tools/check-bundle-config.mjs` grades, so there is no binary to sign, notarize or
timestamp for this release line.

## 1. Pre-flight reads

Nothing in this section changes the tree.

```bash
git status --short
git log --oneline origin/main..HEAD | wc -l
df -B1 --output=avail /mnt/cr8os-data | tail -1
df -B1 --output=avail / | tail -1
```

Expected: an empty status, a count of the commits this release is about, and the free space
at the moment of the read. Several agents work on this host, so a figure from an earlier turn
describes a filesystem that no longer exists.

On the aevovq3-native board, read `~/aevovq3-native/docs/CROSS-AGENT-STATUS.md` before the
first write and again before staging, then append a row naming the release and the branch it
goes out on. A gate pass in flight re-checks its instruments' modification times, so writing
a file it grades invalidates the grade while leaving every digest matching.

## 2. Run the checks that need no bundle build

```bash
export TMPDIR=/mnt/cr8os-data/tmp
export CARGO_TARGET_DIR=/mnt/cr8os-data/target/lucia-ws
npm run check
```

Those two exports are a decision and not a default, and the `df` reads above decide it. The chain writes
a target tree of the size `du -sh target` reads on a checkout that has run it: 2.4 GB at the test
profile, measured on 2026-12-19T19:08:03Z in this repository's own git-ignored `target/`. On that same
stamp `df -B1 --output=source,avail,size,pcent /mnt/cr8os-data` read `/dev/sda1` with 1,394,180,096 B
available of 122,064,527,360 B, 99% used, and `/mnt/cr8os-data/target` holds 653M in total. So on this
host at this stamp the drive is the smaller of the two figures and the exports above would fill it
partway through the run.

When that comparison puts the drive under the build's own size, run the chain without both exports and
let `CARGO_TARGET_DIR` fall back to the checkout's `target/` on `/`, which read 195,838,246,912 B
available at the 19:03:35Z stamp, and let `TMPDIR` fall back to the host default rather than to
`/mnt/cr8os-data/tmp`. The front-end gates in the chain take their scratch from `mktemp -d`, so they
follow `TMPDIR` and need nothing stated. Re-take both `df` reads at the moment of the run: several
agents write on this host, and a half-filled workspace target on a full drive costs a cleanup on top of
the failed run.

`npm run check` runs, in this order: `cargo fmt --all --check`, `cargo clippy --workspace
--all-targets --locked -- -D warnings`, `sh tools/check-version.sh` and its self-test,
`node tools/check-bundle-config.mjs` and its self-test, the workspace tests, the shell mutants,
the COD and QNS feature entries, the engine tests, the renderer rows and their breaks, the four
front-end reads `test:tabs`, `test:webview`, `test:codfront` and `test:nav`, the licensing
boundary and its mutants, and the document claims. The version and bundle-config gates are third
and fourth in that order, so a configuration mistake is printed before anything compiles. Every
term here is a key in `package.json`; a gate that lands without its term in `check` is a gate no
release run reads.

Then the confidential-name boundary, which is not in that chain:

```bash
npm run test:names
```

`tools/check-no-operator-name.sh` grades four rows: the register of names is reachable, no shipped
source carries an absolute user-home path, no entry of that register appears in a tracked path, and
this repository holds no copy of the register. It reads the list from `../Luci/tools/redaction-names.txt`,
a file of the private checkout, and the runner has no such directory, so the row named
`name-list-is-reachable` would fail on every CI run and publishing the list into the runner's
environment is the disclosure the gate exists to catch. That is why it is a step here rather than a
line of `check`. Giving CI the same read needs a second repository's access token in this one's
secrets, which is the owner's decision and is not assumed by this document.

The rows take tracked files in the working tree rather than the last commit, so the pre-flight
status read above is what makes this step's result a statement about the commit about to be made.

The bundle itself is not built here. That is the owner's standing instruction to keep builds off
this host, not a missing dependency: `pkg-config --modversion webkit2gtk-4.1` reads 2.52.6 on this
machine and `/usr/include/webkitgtk-4.1/webkit2/webkit2.h` is present, so a local compile would
run. It is not run, because a release compile of the Tauri graph writes gigabytes into a target
directory and several agents share this filesystem. The runner pays that cost once per release.
This is recorded in `docs/browser-shell-plan.md`
section 3 and in the storage rows of `WORKLOG.md`.

## 3. Set the release number in the declarations

One number names one release, and ten declarations carry it: the seven workspace member
manifests, `src-tauri/Cargo.toml`, that package's entry in `src-tauri/Cargo.lock`, and
`package.json`. `src-tauri/tauri.conf.json` carries none, because Tauri labels a bundle from
that field when it is present and falls back to the bundle manifest when it is absent, and a
tree with both can ship an artifact labelled from a field no check reads.

Read them all:

```bash
sh tools/check-version.sh
```

The script derives the member list from the `members` array in the root `Cargo.toml`, so a
crate added to the workspace is graded without an edit to the script. To move the release
number, edit each manifest it prints, then the `lucia-browser` entry in
`src-tauri/Cargo.lock` beside them, and re-run the script until one value is reported. The
lockfile edit is not optional: the bundle job compiles with `cargo build --release --locked`,
which refuses a lock that disagrees with its manifest.

Then confirm the boundary that number sits inside:

```bash
sh tools/check-licensing.sh
node tools/check-bundle-config.mjs
```

## 4. Commit, push, then tag

Commit the release changes, push the named commit, and read the pushed tip back:

```bash
git push origin HEAD:main
git ls-remote origin refs/heads/main
```

Expected: the remote tip is the commit just pushed. Read the range before pushing
(`git log --oneline origin/main..HEAD`); if a commit in it belongs to another lane, stop and
establish whose it is before publishing it.

Then tag, on the commit the checks passed against and not before it:

```bash
git tag -a "v$(node -p "JSON.parse(require('fs').readFileSync('package.json','utf8')).version")" \
  -m "Lucia <version>: the draw-queue shell, the .q forwarder path and the COD conductor path"
git push origin "$(git describe --tags --abbrev=0)"
git ls-remote --tags origin
```

Expected: the tag's digits equal the number `sh tools/check-version.sh` printed, and
`git ls-remote --tags origin` shows it on the remote. A tag cut from a commit whose checks
were not read against it is a claim about a tree that was never checked.

## 5. Create the release and write its notes

```bash
gh release create "v<version>" --title "Lucia v<version>" --notes-file notes.md --latest
```

The notes state four things, and each one has to be true of this tree rather than of the
design documents:

- what a user can do with the built deb today: open one window, run an ACL program, watch the
  cards the engine drew appear and advance, type an address and open it in a window of its own,
  then move between windows, give one the focus, step it back and forward, reload it, read the
  address it is showing and close one. The conductor row takes a gateway, a registry digest and a
  share key, all three typed by the operator, and prints the conductor a share key resolves to.
  `README.md` "What the bundle does today" is the text to keep in step with.
- what it cannot do: nothing of an operator's is stored, no card layout survives a restart, tabs
  live for the lifetime of the process, a resolved conductor is held by the page for one call, and
  the status row reports no trust grade for a served document: a tab is its own `WebviewWindow` and
  no code path gives the page a grade, which `src/render/nav.js` states.
  `docs/browser-shell-plan.md` section 6 and `docs/navigation-plan.md` section 7.
- what is stored: nothing remotely, and no card layout at all. `ARCHITECTURE.md` section 2.
- how to report a problem: `SECURITY.md`.

Attach the deb from step 6 to the release rather than committing it to the tree.

## 6. File the artifact read

The bundle job prints the artifact it made in its `report the artifact` step, which runs
`find src-tauri/target/release/bundle -name '*.deb' -printf '%s\t%p\n'` and `sha256sum` over
the result, writes both to the job summary, and uploads the file as the `lucia-deb` artifact.

```bash
gh run list --workflow ci --limit 1 --json databaseId,headSha,status,conclusion
gh run view <run-id> --json jobs --jq '.jobs[] | select(.name=="tauri bundle (deb)")
  | {status, conclusion, steps: [.steps[] | {name, conclusion}]}'
gh run view <run-id> --log | grep -E 'Built application at|failed to build bundler settings'
```

`gh run list` does not accept `jobs` in its `--json` field list, so the step-by-step read is a
separate `gh run view`. Expected from the job read: `compile the bundle binary`,
`bundle the deb`, `report what the binary discloses`, `report the artifact` and
`Run actions/upload-artifact@v4` all `success`.
Expected from the log read: one `Built application at:` line naming the binary and no
`failed to build bundler settings` line, which is how run 49632280172 ended at step 8.

The `report what the binary discloses` step writes its counts into `$GITHUB_STEP_SUMMARY`, and
`gh api repos/aevov/lucia-browser/actions/runs/<run-id>/summary` answers `404 Not Found` from this
host for a run whose job list the same client reads correctly, so the summary is not the place to
read them from. The artifact is: `gh run download <run-id> -n lucia-deb`, then `dpkg-deb -x`, then
`nm --defined-only <binary> | wc -l` and `strings -n 8 <binary> | grep -c '^/home/runner'`, which
are the two commands the step itself runs and both read `usr/bin/lucia-browser` and nothing else.
Run 49642144085 answered 0 and 0 against 28,589 and 261 for run 49638124907, which is the pair a
later release is compared against. A zero for the binary is not a zero for the tree: `grep -c
'^/home'` over every extracted file is a wider read, and a vendored library in the deb can carry the
runner's own cargo paths. File that wider read with the release rather than assuming it.

Copy into the next `WORKLOG.md` section: the run id, the deb's path and byte count, its
sha256, and the artifact link. The commit that adds a release cannot carry the read of the run
that commit starts, so the read is filed in the following section of the log.

## 7. One-time repository settings

A repository administrator does these once per repository, not once per release. They are
recorded here because `SECURITY.md` and the artifact retention depend on them. The page is the
same for all three: Settings, then Code security and analysis.

- Private vulnerability reporting, enabled. Without it the form `SECURITY.md` points reporters
  at returns 404. Read it back with the report URL:
  `https://github.com/aevov/lucia-browser/security/advisories/new` must open the form.
- Dependabot alerts and Dependabot security updates, enabled. `.github/dependabot.yml` carries
  the version-update side, over the two cargo resolutions and the actions in this repository.
- Branch protection on `main` requiring the `ci` checks to pass before a merge. Read it back from
  inside the checkout: `gh api` fills `{owner}` and `{repo}` from the git remote and takes no
  repository flag.

  ```bash
  gh api repos/{owner}/{repo}/branches/main/protection --jq '.required_status_checks'
  ```

  A repository with no protection prints `404 Branch not protected` and exits 1. That is what
  this repository answers today, so this is a step left to do rather than one already done.
- Artifact retention: the bundle job uploads with `retention-days: 30`. A deb that must outlive
  that window belongs in a release asset, not in the artifact store.

## 8. What this release line does not claim

`0.1.x` says the tree does what `README.md` and `ARCHITECTURE.md` say it does, and no more. The
number reaches `1.0.0` when the absent halves land, and each is tracked rather than implied:

- navigation: landed on 2026-12-18. An address bar, a tab strip, a status row and a document
  surface are in `src/` and `src-tauri/`, and the resolved bytes of a `.q` name reach a webview on
  Lucia's own scheme. What that increment does not do is recorded in `docs/navigation-plan.md`
  section 7, and the two decisions still open there — whether the browser or the forwarder owns the
  scheme rule for a registry name typed with `https`, and whether a document's subresources are
  rewritten into Lucia's own scheme — are not this line's to settle.
- persistence: user data and card layouts in the operator's account. Task `#15`, with the
  contract recorded in `docs/browser-shell-plan.md` section 6 and the storage tier left open
  there.
- what a live conductor read needs: the COD path in `shell/src/cod.rs` verifies a registry
  against a digest the caller pins, and there is no published registry digest to pin, so that
  path is graded by fixtures, by `tools/parity-local.sh` and, since 2026-12-19, by `npm run
  cod:live` reading the operator's loopback gateway through `fetch_registry` itself
  (`docs/cod-integration-plan.md` section 7). None of the three resolves a conductor: the live run
  grades its digest cell only when the caller supplies `COD_PIN`, and a resolution needs the share
  key, which no file in either repository holds (`PROTOCOLS.md` section 5.4). The `.q` forwarder
  path is not in that list: `PROTOCOLS.md`
  section 6.2 records `sh tools/qns-live-read.sh` read on this host, 11 of its 12 cells
  agreeing, and the cell that does not is the deployment's missing `cache-control: no-store`
  header rather than this repository's code.
