# Lucia Browser: Architecture & Core Technologies

Lucia is not a traditional Chromium fork; it is a **Hybrid Orchestrator** built on top of the **Nara Engine**, a decentralization-first hyper-orchestration backplane.

## 1. The Nara Engine (Core Orchestrant)
The heart of Lucia is the **Nara Engine**, written in Rust. Unlike V8 or Blink, which focus on document rendering, Nara focuses on **State Orchestration**.

### ⚛️ Neural Patterns & ACL
Nara uses **ACL (Afolabi Computing Language)** as its native logic. ACL allows the engine to evaluate complex "neural resonance" patterns that determine how web content is displayed and synchronized across the mesh.

### 🚀 UOE (Universal Optimization Engine)
The **UOE** is responsible for real-time resource allocation. It uses cognitive load prediction (via Aevov AI) to determine which components of a page or spatial environment require the most bandwidth or compute, enabling a 33,333:1 theoretical data compression ratio.

---

## 2. Hybrid Orchestration Model
Lucia's interface has two modes and both have code in this repository as of 2026-12-18. Mode A is
the tab strip, the address bar, the status row and the conductor row, each bound to a command the
binary holds; Mode B is the canvas the engine's draw queue paints. Neither persists a layout.

### 🏙️ Mode A: Unified Tabs (Traditional)
For standard browsing, Lucia presents a familiar tabbed interface. In this mode:
- Each tab is an isolated **NaraViewport**.
- The engine prioritizes linear document reading and standard JS execution.
- Performance is tuned for low latency and high compatibility with Gen3 web protocols.

The tab strip, the address bar and the status row are in this repository as of 2026-12-18:
`src/index.html` holds them above the canvas, `src/render/nav.js` reads the two strings the binary
returns and `src/main.js` binds them to the nine window commands `README.md` names. The document
surface is there too: `src-tauri/src/main.rs` registers an asynchronous protocol handler on the
scheme `browser_shell::SCHEME` names, and that handler calls `browser_shell::serve`, so the bytes
`Resolver::fetch` read reach a webview on Lucia's own scheme. The COD resolution path is complete on
both halves: `shell/src/cod.rs` resolves a share key to a conductor, `resolve_conductor` returns the
family, the `cip` and the state, and `src/render/cod.js` reads those three names into the text and
the colour of a conductor row in `src/index.html`. The page holds no gateway address and no registry
digest; the operator types both into the window for the session, which
[docs/cod-integration-plan.md](docs/cod-integration-plan.md) section 3 records as the owner's ruling
and row a18 grades.

### 🌌 Mode B: Nara Spatial Mesh (Spatial Canvas)
With a single click, Lucia enters the **Infinite Spatial Canvas**. Here:
- Tabs are "unpinned" and become **WebsiteCards** in a 3D grid.
- Users can cluster related cards together, forming "Neural Links" that synchronize state between disparate domains.
- The canvas is backed by **QuantumFS**, the content-addressed chunk store, which persists the quantum states an ACL program declares. A card layout is not persisted: no code in this repository writes one, so a layout does not survive a restart. Cross-device and cross-identity replication is not implemented in this repository; see section 3, and the persistence route is recorded in [docs/browser-shell-plan.md](docs/browser-shell-plan.md) section 6.

What is built of Mode B is its painted half: the engine appends a draw command per ACL draw
op, `shell/src/layout.rs` places it inside the canvas extent, `shell/src/wire.rs` serialises
the batch and `src/render/cards.js` turns that payload into positions and colours. A card on
screen today is therefore a draw op the engine emitted, not a site that was loaded.

---

## 3. Protocol Stack
Lucia supports the next generation of decentralized communication:

- **HTTQ (Hyper-Text Transport Quantum)**: A p2p protocol that uses quantum-resistant encryption and neural routing via Tansu Relays.
- **QNS (Quantum Name System)**: A decentralized DNS alternative where `.q` domains (e.g., `wakanda.q`) are resolved via the Aevov Mesh Orbitals.
- **AevIP**: The underlying mesh networking layer that enables anonymous, censor-proof data transit.
- **COD (Coordinate-On-Demand)**: The conductor addressing layer. A COD read names a key and the coordinate answers which orbital serves it; see [PROTOCOLS.md](PROTOCOLS.md#5-cod-coordinate-on-demand-conductor-addressing) section 5 and `crates/cod-client`.

### Where each layer lives

| Path | Layer | Status |
| --- | --- | --- |
| `crates/acl-interpreter` | ACL 3.0 tokenizer, AST and evaluator | in the tree |
| `crates/nara-engine` | orchestration backplane, UOE pass, draw queue | in the tree |
| `crates/quantumfs` | content-addressed chunk store (BLAKE3 ids, LZ4 records) | in the tree |
| `crates/io-uring-layer` | file I/O, io_uring when the kernel grants a ring | in the tree |
| `crates/cod-client` | COD coordinate and registry verification | in the tree |
| `crates/qns-client` | QNS record layout, codec, BIP-340 verification, forwarder path | in the tree |
| `shell/` | browser shell library: the draw-queue session, the card layout, the `.q` forwarder path and the COD conductor path | in the tree |
| `src/` | the front-end: the canvas and the card renderer `src/render/cards.js`, beside the address bar, tab strip and status row and the renderers `src/render/nav.js` and `src/render/cod.js` | in the tree |
| `src-tauri/` | the Tauri binary: twelve commands and one protocol handler over `browser-shell`, built by CI | in the tree |

QuantumFS stores and retrieves chunks. Replication, erasure coding and error
correction are not implemented there; a state exists on the storage path it was
written to. The mesh transport half of QNS resolution runs through `cr8-client`'s
local gateway, so a `.q` name resolves only where `cr8-client` is running.

---

## 4. Why This Matters
Traditional browsers treat the web as a collection of silos. Lucia treats the web as a **Collaborative Cognitive Mesh**. By combining the familiarity of a tabbed browser with the power of a spatial engine, we are enabling the transition to **Web 4.0**.

---
© 2026 WPWakanda LLC / Aevov AI Technologies.
*The Fourth Wave is here.* 🌊⚛️
