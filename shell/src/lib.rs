// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! The Lucia browser shell: a session over the Nara draw queue, the card layout that
//! queue paints, the payload a front-end reads, the list of windows a tab strip prints,
//! the family a typed address belongs to, the response one typed address is served
//! with, the forwarder path a `.q` address takes to reach a body, and the COD path a
//! share key takes to reach a conductor.
//!
//! This crate carries no Tauri, webview or HTTP-stack dependency, so
//! `cargo test -p browser-shell` grades the shell's rules on any machine that can
//! build the engine. The binary that exposes it as commands lives in `src-tauri/`,
//! outside the workspace, and CI compiles that; the boundary is graded by
//! acceptance row a5 in `docs/browser-shell-plan.md`. Because no card field is named in
//! that binary, the JSON a front-end parses is decided here and nowhere else.
//!
//! Two dependencies reach outside this directory, and both are GPL-3.0-only:
//! `qns-client`, which supplies the forwarder rules the `resolve` module reads, and
//! `cod-client`, which supplies the registry verification and the coordinate the
//! `cod` module reads. A binary that links this crate is therefore distributed under
//! GPL-3.0, and the MIT text at `shell/LICENSE` covers this directory's own source
//! rather than that combination.

mod cod;
mod layout;
mod navigate;
mod resolve;
mod session;
mod surface;
mod tabs;
#[cfg(test)]
mod testserver;
mod wire;

pub use cod::{cod_outcome, resolve_conductor, CodOutcome};
pub use layout::{place, LayoutError, Placement, EXTENT};
pub use navigate::{address_of, dispatch, document_url, outcome, Family, SCHEME};
pub use resolve::{Outcome, Resolver};
pub use session::Session;
pub use surface::{serve, Served, CSP};
pub use tabs::{tab_list, Tab};
pub use wire::{payload, placements, DrawPayload};
