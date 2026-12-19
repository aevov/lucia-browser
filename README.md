> [!NOTE]
> This repository is a core component of the **Aevov AI Technologies** ecosystem. For the complete lineage and orchestration hub, visit the [Alexandria Hub](https://github.com/aevov/alexandria-hub).

# Lucia Browser: Hybrid Orchestration Engine (OSS Reference)

Developed by **WPWakanda LLC** (officially recognized since 2019).

> [!IMPORTANT]
> Lucia is the open-source community edition of the **Luci** browser. It is designed as a **Hybrid Orchestrator**, bridging the gap between traditional "Tabs-First" browsing and the infinite spatial mesh of the **Nara Engine**.

## 🚀 The Nara Advantage
Lucia is powered by the **Nara Engine**, the world's first Hyper-Orchestration browser engine. While it provides a familiar Chromium-like experience by default, it unlocks the following capabilities:

### 1. Hybrid UI Model
- **Standard Tabs**: Productive, familiar, and optimized for traditional web workflows.
- **Nara Mesh (Spatial Mode)**: Hit the toggle to zoom out into an infinite 3D spatial canvas where tabs become **WebsiteCards**.
- **Tab Promotion**: Promoted tabs become living entities in the spatial mesh, capable of clustering and neural linking.

### 2. Quantum Protocols
- Native support for `httq://` and `httqs://` via the Nara Orchestration backplane.
- QNS Decentralized Naming resolution.
- Tansu Relay support for anonymous, censor-proof transit.

### 3. Aevov Intelligence Core
- Built-in **Aevov 4.0** pattern recognition for proactive intent prediction.
- Local-first intelligence that evolves with your browsing without compromising privacy.

---

## 🛠️ Setup & Local Development

### Prerequisites
- **Rust Toolchain**: Install via [rustup.rs](https://rustup.rs/).
- **Node.js**: used by the `npm run` aliases. One runs Node itself, `npm run test:bundle` against
  `tools/check-bundle-config.mjs`; the others run `sh` against a script under `tools/`, call `cargo`,
  or call another alias. No package is installed and there is no
  `node_modules` directory: `package.json` sets `"type": "module"` so Node imports the
  front-end sources as they are.
- **Tauri CLI**: not needed on your machine. `src-tauri/` is a cargo workspace of its own and
  the root manifest excludes that directory, so no command run at the repository root
  resolves Tauri. The `bundle` job of `.github/workflows/ci.yml` builds it, on a runner that
  installs `libwebkit2gtk-4.1-dev`.

### Checks that run today
```bash
# Engine tests for the whole workspace
cargo test --workspace --locked

# The shell's rules, headless: the cursor, the layout, the two resolution paths, the payload
cargo test -p browser-shell --locked

# The card renderer against the payload Rust writes. No window, no webkit.
npm run test:render

# The bundle's own configuration: the fields only the bundler reads. No compile.
npm run test:bundle

# One release number across the ten declarations that carry it. No compile.
npm run test:version

# What README.md, ARCHITECTURE.md and the standing list in WORKLOG.md claim about the tree. No compile.
npm run test:docs

# The engine tests through npm, then the whole set
npm test
npm run check
```

Seven CI jobs grade the checks named above (`.github/workflows/ci.yml`), each running its own script
rather than an alias: the format check, `clippy -D warnings`, a release build and a five-entry
feature matrix; the shell's mutation rows and its dependency-boundary read; the card-renderer
gate; the licensing gate and the run that grades it; the release-version gate and its self-test; a
job that reads what these two documents claim about the tree and plants each refused edit in a copy;
and a Tauri bundle job that grades `src-tauri/tauri.conf.json` before it compiles, then prints the
artifact digest in its job summary. `npm run check` is the local aggregate and no job runs it.
Nothing here has to be compiled locally.
Results are on the Actions tab.
Four gates run on this machine and in no CI job: `npm run test:tabs`, `npm run test:webview`,
`npm run test:nav` and `npm run test:codfront`. The last of them builds
`shell/examples/cod_json.rs` in a scratch copy under `TMPDIR`, grades eleven rows over the JSON that
example emits, breaks the conductor renderer in four named places and requires the rows named for each
to fail, then reads rows a15, a17, a18 and a19 of
[docs/cod-integration-plan.md](docs/cod-integration-plan.md) in `tools/cod-rows-local.sh`, 42 reads
each with a control that plants the edit the row refuses.
When you do compile, point the output outside the tree:

```bash
export CARGO_TARGET_DIR="$HOME/.cache/lucia-cod/target"
```

### Maintainer-only check
`sh tools/parity-local.sh` diffs the Rust COD coordinate against the mesh's own
JavaScript module over the synthetic vectors in
`crates/cod-client/testdata/coordinate-vectors.json`. It needs a private checkout
and reads `CR8OS_PATH`, so it is not part of CI. See
[PROTOCOLS.md](PROTOCOLS.md#5-cod-coordinate-on-demand-conductor-addressing).

`sh tools/qns-parity-local.sh` does the same for the QNS record, frame and query
layer: it compares `qns-client`'s decoder, encoder and name querier against the
expectations recorded beside
the schemas under `specs/qns/` and `specs/htq/`, and rebuilds the crate with one rule
broken at a time to show the comparison moves.
`sh tools/qns-live-read.sh` needs no checkout — it reads the local node's published
records through the ceilings this crate derives. Neither is in CI. It answers 12 cells
and how many agree is the deployment's property, not the tree's: the run of
2026-12-19T02:08Z found all 12 agreeing on this host, and the cell about the
deployment's `cache-control: no-store` is the one that failed while the node binary
here was older than the contract, its cause and the later read both recorded in
[PROTOCOLS.md](PROTOCOLS.md#62-checking-the-codec-and-the-querier-against-the-meshs).

### What the bundle does today
`src-tauri/` and `src/` are in the tree. The binary is one window with twelve commands and one
protocol handler. `run_acl` and `draw_payload` run an ACL program and paint the cards the engine
appended to its draw queue; `list_tabs`, `create_tab`, `close_tab`, `focus_tab`, `navigate`,
`go_back`, `go_forward`, `reload` and `get_url` hold, move and read windows; `resolve_conductor`
reads a COD registry over loopback under a digest the operator types into the window and returns the
conductor a share key resolves to as three fields; the handler serves a document on Lucia's own
scheme. The page holds an address bar, a tab strip, a status row and a conductor row beside that
canvas. It is built by CI, not here: acceptance row a6 of
[docs/browser-shell-plan.md](docs/browser-shell-plan.md) is graded by the `bundle` job for the
compile and by `tools/shell-render-local.sh` for the renderer, and the deb's digest is printed
in that job's summary.

What is finished, and what is not. `shell/src/resolve.rs` resolves a `.q` name through the local
forwarder and those bytes reach a webview, and the conductor path is reachable from a click:
`shell/src/cod.rs` resolves a share key to a conductor, `resolve_conductor` returns the three
fields, and `src/render/cod.js` turns the reply into the text and the colour the output row carries.
`src/index.html` holds a gateway field, a registry-digest field and a share-key field, all three
empty on load, and nothing in `src/` holds a gateway address or a digest — which is the ruling
[docs/cod-integration-plan.md](docs/cod-integration-plan.md) section 3 records, and which row a18
grades. What is not finished is persistence: tabs live for the lifetime of the process, a card
layout is written nowhere, and a resolved conductor is held by the page for one call. Mode A of
[ARCHITECTURE.md](ARCHITECTURE.md) has code in this repository as of 2026-12-18, in
`src/render/nav.js`, `src/render/cod.js` beside `src/render/cards.js`. The engine crates under
`crates/` are complete and tested.

The release line is `0.1.x`. [docs/release-checklist.md](docs/release-checklist.md) is the
procedure that cuts one: the ten places a version is declared, the tag, the release notes, and
the read of the deb the bundle job produced. Section 8 of that file states what a `1.0.0`
release would require and does not have today.

## 🔒 Security

Report a vulnerability through [SECURITY.md](SECURITY.md), which also states the trust model in
force: the browser holds no signing key, a `.q` name resolves only through the operator's local
forwarder, and the best grade a resolved page reaches without a pinned key is `digest`. That
file lists the known absences as plainly as it can, so a reviewer is not reporting the shape of
the product as a defect.

## 🏛️ Architecture & Lineage
Lucia is a core component of the **Wakanda Technologies 4.0 Generation**.

- **Generational Hub**: [Wakanda Technologies 4.0](https://github.com/aevov/wakanda-tech-4.0)
- **Engine Core**: [Nara Engine](https://github.com/aevov/nara-engine) (GPL-3.0)
- **Logic Engine**: [ACL 3.0](https://github.com/aevov/acl-3.0) (GPL-3.0)
- **Worklog**: [WORKLOG.md](WORKLOG.md) records what each pass changed, the command that verified it, and which capabilities are still absent.

> [!TIP]
> **Deep Dive**: For a detailed explanation of the **Nara Spatial Canvas**, the **Hybrid Orchestration Model**, and the **UOE (Universal Optimization Engine)**, read the [ARCHITECTURE.md](ARCHITECTURE.md) guide.

## Position Layer

The fourth-wave placement this browser is built to serve is graded against bands published in
[quantum-web-standards/WAVE-LADDER.md](https://github.com/aevov/quantum-web-standards/blob/main/WAVE-LADDER.md), and the position behind those bands is published as seven papers
in [aevov/philosophy-of-intelligence](https://github.com/aevov/philosophy-of-intelligence), whose attribution record names Ifá cosmology as the root and whose
pages are carried on [spaces/wpwakanda/philosophy-of-intelligence](https://huggingface.co/spaces/wpwakanda/philosophy-of-intelligence).
[aevov/physics-of-intelligence](https://github.com/aevov/physics-of-intelligence) states the conditions. Lucia Browser states a client implementation and
adds no premise to that position.

## 📄 License
This repository uses a **Hybrid Licensing Model**:
- **Browser Shell & UI**: [MIT License](LICENSE)
- **Core Orchestration Engine**: [GPL-3.0 License](crates/nara-engine/LICENSE) (See individual components in `crates/`)
- **GRM fold engine and compression engine**: proprietary to the Luci build and outside this repository, so no grant here reaches them — see [LICENSE §3](LICENSE)

---
© 2026 WPWakanda LLC / Aevov AI Technologies.
*The Fourth Wave is here.* 🌊⚛️
