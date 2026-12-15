// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// The glue between this page and the two commands `src-tauri/src/main.rs` exposes. It
// reads no card field by name: the payload is parsed by src/render/cards.js, whose rows
// tools/shell-render-test.mjs grades against the payload Rust writes.

import { paint } from "./render/cards.js";

const canvas = document.getElementById("canvas");
const report = document.getElementById("report");
const count = document.getElementById("count");
const form = document.getElementById("program");
const script = document.getElementById("script");

const invoke = (window.__TAURI__ && window.__TAURI__.core) ? window.__TAURI__.core.invoke : null;

function say(state, text) {
  report.dataset.state = state;
  report.textContent = text;
}

async function draw() {
  const payload = JSON.parse(await invoke("draw_payload"));
  paint(canvas, payload);
  count.textContent = `${payload.cards.length} card${payload.cards.length === 1 ? "" : "s"} on a canvas ${payload.extent} units wide`;
}

async function run(event) {
  event.preventDefault();
  const program = script.value.trim();
  if (program === "") {
    say("refused", "Type an ACL program first.");
    return;
  }
  try {
    say("ok", await invoke("run_acl", { script: program }));
    await draw();
  } catch (error) {
    say("refused", String(error));
  }
}

form.addEventListener("submit", run);

if (invoke === null) {
  say("refused", "This page is the shell's front-end: open it inside the Lucia bundle.");
} else {
  draw().catch(() => {
    say("refused", "The session drew nothing: no program has run in this window yet.");
  });
}
