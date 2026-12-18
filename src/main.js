// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// The glue between this page and the commands `src-tauri/src/main.rs` exposes. It reads no field by
// name: the draw payload is parsed by src/render/cards.js, the two navigation strings by
// src/render/nav.js and the conductor reply by src/render/cod.js, whose rows
// tools/shell-render-test.mjs, tools/nav-front-test.mjs and tools/cod-front-test.mjs grade against
// the text Rust writes.
//
// One piece of state lives here and nowhere else: `selected`, the label of the window the strip
// holds. It is null before a tab is opened and stays null across a refusal, because a refusal
// opens no window and deselecting would lose the window the operator was working in.

import { paint } from "./render/cards.js";
import { barValue, paintStrip, statusText } from "./render/nav.js";
import { codState, codText, readCod } from "./render/cod.js";

const canvas = document.getElementById("canvas");
const report = document.getElementById("report");
const count = document.getElementById("count");
const form = document.getElementById("program");
const script = document.getElementById("script");

const tabs = document.getElementById("tabs");
const addressForm = document.getElementById("address");
const typed = document.getElementById("typed");
const status = document.getElementById("nav-status");
const back = document.getElementById("back");
const forward = document.getElementById("forward");
const reload = document.getElementById("reload");

const conductorForm = document.getElementById("conductor-form");
const gateway = document.getElementById("gateway");
const pin = document.getElementById("pin");
const shareKey = document.getElementById("share-key");
const codStatus = document.getElementById("cod-status");

const invoke =
  window.__TAURI__ && window.__TAURI__.core ? window.__TAURI__.core.invoke : null;

// What the page says when it is not inside the bundle. One sentence for all four handlers that
// would otherwise reach `invoke`: a TypeError from a missing function tells an operator nothing
// about why the window holds no list, and the load path below already says this.
const OUTSIDE = "This page is the shell's front-end: open it inside the Lucia bundle.";

let selected = null;

function say(node, state, text) {
  node.dataset.state = state;
  node.textContent = text;
}

async function draw() {
  const payload = JSON.parse(await invoke("draw_payload"));
  paint(canvas, payload);
  count.textContent = `${payload.cards.length} card${
    payload.cards.length === 1 ? "" : "s"
  } on a canvas ${payload.extent} units wide`;
}

/// The address field holds whatever the selected window reports, which is not the text typed when
/// the scheme was rewritten. A custom-scheme document is `lucia://localhost/…` on Linux and
/// `http://lucia.localhost/…` on Windows, so no origin is composed here.
async function showAddress() {
  if (selected === null) {
    return;
  }
  typed.value = await invoke("get_url", { label: selected });
}

async function refreshStrip() {
  const list = JSON.parse(await invoke("list_tabs"));
  paintStrip(tabs, list);
  for (const item of tabs.children) {
    const label = item.dataset.tab;
    item.classList.toggle("selected", label === selected);
    item.querySelector(".lucia-tab-focus").addEventListener("click", () => select(label));
    item.querySelector(".lucia-tab-close").addEventListener("click", () => close(label));
  }
}

async function select(label) {
  selected = label;
  await invoke("focus_tab", { label });
  await refreshStrip();
  await showAddress();
}

async function close(label) {
  try {
    await invoke("close_tab", { label });
  } catch (error) {
    say(status, "refused", String(error));
    return;
  }
  if (selected === label) {
    selected = null;
  }
  await refreshStrip();
}

/// Open the typed address. With no window selected this creates one; with one selected it moves
/// that window, which is the difference `create_tab` and `navigate` draw in `src-tauri`.
async function open(event) {
  event.preventDefault();
  if (invoke === null) {
    say(status, "refused", OUTSIDE);
    return;
  }
  const address = typed.value.trim();
  if (address === "") {
    say(status, "refused", "Type an address first.");
    return;
  }
  let outcome;
  try {
    outcome =
      selected === null
        ? await invoke("create_tab", { address })
        : await invoke("navigate", { label: selected, address });
  } catch (error) {
    say(status, "refused", String(error));
    return;
  }
  const read = JSON.parse(outcome);
  if (read.family !== "refused") {
    selected = read.label;
    await refreshStrip();
  }
  say(status, read.family === "refused" ? "refused" : "ok", statusText(outcome));
  // A refusal keeps what was typed, which is acceptance row a13's second claim: the finding is the
  // state and the address is the operator's, so the text they would edit stays in the field.
  const kept = barValue(outcome, address);
  typed.value = kept === null ? await invoke("get_url", { label: selected }) : kept;
}

async function step(command) {
  if (invoke === null) {
    say(status, "refused", OUTSIDE);
    return;
  }
  if (selected === null) {
    say(status, "refused", "Open or select a window first.");
    return;
  }
  try {
    await invoke(command, { label: selected });
  } catch (error) {
    say(status, "refused", String(error));
    return;
  }
  await showAddress();
}

/// Read the registry the operator's gateway serves under the digest they typed, and home the key
/// they typed. All three are the operator's for this session: the page holds no gateway address and
/// no digest of its own, which is acceptance row a18's read over `src/`, and the reply it gets back
/// is parsed by src/render/cod.js rather than by the navigation reader, which refuses this key set.
async function resolveConductor(event) {
  event.preventDefault();
  if (invoke === null) {
    say(codStatus, "refused", OUTSIDE);
    return;
  }
  const url = gateway.value.trim();
  const digest = pin.value.trim();
  const key = shareKey.value.trim();
  if (url === "") {
    say(codStatus, "refused", "Type the gateway address first.");
    return;
  }
  if (digest === "") {
    say(codStatus, "refused", "Type the registry digest first.");
    return;
  }
  if (key === "") {
    say(codStatus, "refused", "Type a share key first.");
    return;
  }
  let reply;
  try {
    reply = await invoke("resolve_conductor", { url, pin: digest, key });
  } catch (error) {
    say(codStatus, "refused", String(error));
    return;
  }
  if (readCod(reply) === null) {
    say(codStatus, "refused", "The command returned text this page does not read.");
    return;
  }
  say(codStatus, codState(reply), codText(reply));
  // None of the three fields is cleared, whatever the reply said. A refusal's state is the evidence
  // the operator reads to correct one of them, and the digest is a claim they carry between
  // sessions, so clearing a field would destroy the text they would edit.
}

async function run(event) {
  event.preventDefault();
  const program = script.value.trim();
  if (program === "") {
    say(report, "refused", "Type an ACL program first.");
    return;
  }
  try {
    say(report, "ok", await invoke("run_acl", { script: program }));
    await draw();
  } catch (error) {
    say(report, "refused", String(error));
  }
}

form.addEventListener("submit", run);
addressForm.addEventListener("submit", open);
conductorForm.addEventListener("submit", resolveConductor);
back.addEventListener("click", () => step("go_back"));
forward.addEventListener("click", () => step("go_forward"));
reload.addEventListener("click", () => step("reload"));

if (invoke === null) {
  say(report, "refused", OUTSIDE);
  say(status, "refused", OUTSIDE);
  say(codStatus, "refused", OUTSIDE);
} else {
  refreshStrip().catch(() => {
    say(status, "refused", "The binary holds no window list: open it inside the Lucia bundle.");
  });
  draw().catch(() => {
    say(report, "refused", "The session drew nothing: no program has run in this window yet.");
  });
}