// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// The navigation renderer. It turns the two strings the binary returns into what a strip prints,
// what the address field holds and what the status row says, and nothing else.
//
// Two shapes reach this file and both are decided in Rust: the tab list by `browser_shell::tab_list`
// (shell/src/tabs.rs) and the outcome by `browser_shell::outcome` (shell/src/navigate.rs). Three
// rules follow from that split, and tools/nav-front-test.mjs grades them:
//
// 1. This file reads exactly the names in FIELDS and no others. A field added, renamed or dropped
//    on either side fails a row rather than painting a strip with a missing title.
// 2. This file sorts nothing. `tab_list` already emits ascending label order, and
//    `Manager::webview_windows` returns a HashMap whose order states no rule, so a second sort here
//    would be a second mechanism for one property and could disagree with the first.
// 3. This file holds no origin literal. A custom-scheme document is `lucia://localhost/…` on Linux
//    and `http://lucia.localhost/…` on Windows, so the address the binary reports through `url()`
//    is the only address printed, and `docs/navigation-plan.md` section 3 records that absence.
//
// What this file does not do is validate values. It does not check that a state is a state the
// forwarder named, nor that a label is a window the binary holds; both are decided upstream. It
// reads the shape it needs in order to choose between two outputs, and a string that is not that
// shape has no value to print.

export const FIELDS = Object.freeze({
  list: Object.freeze(["tabs"]),
  tab: Object.freeze(["label", "title"]),
  outcome: Object.freeze(["family", "label", "state"]),
});

/// The three names `browser_shell::Family::name` gives. A fourth is not a family and prints nothing.
export const FAMILIES = Object.freeze(["mesh", "external", "refused"]);

/// The outcome's three names as one object, or `null` when the text is not that shape.
///
/// The caller cannot print a state it cannot read, so an unreadable outcome is reported as no
/// outcome rather than as a family of `undefined`.
export function readOutcome(text) {
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    return null;
  }
  const keys = Object.keys(parsed).sort();
  if (keys.join(",") !== [...FIELDS.outcome].sort().join(",")) {
    return null;
  }
  if (!FAMILIES.includes(parsed.family)) {
    return null;
  }
  if (typeof parsed.label !== "string" || typeof parsed.state !== "string") {
    return null;
  }
  return { family: parsed.family, label: parsed.label, state: parsed.state };
}

/// The entries a strip prints, in the order the encoder gave.
///
/// A list that is not one key holding one array prints nothing, which is visible as an empty strip
/// rather than as entries with missing titles.
export function strip(list) {
  if (list === null || typeof list !== "object" || !Array.isArray(list.tabs)) {
    return [];
  }
  return list.tabs.map((entry) => ({ label: entry.label, title: entry.title }));
}

/// What the address field holds after one command returned.
///
/// A refusal keeps what was typed, which is acceptance row a13's second claim: the finding is the
/// state and the address is the operator's, so replacing the field with anything else would lose
/// the text they would edit. A load returns `null` because the window now shows something and its
/// own address is the truth — a typed `httqs://` is not what the document carries — so the caller
/// reads it through `get_url` instead of composing one.
export function barValue(outcome, typed) {
  const read = readOutcome(outcome);
  if (read === null) {
    return null;
  }
  return read.family === "refused" ? typed : null;
}

/// What the status row says: the family the dispatch named, and the state a refusal carried.
///
/// It does not report a trust grade for a served document. A tab is its own `WebviewWindow` and the
/// bytes `serve` read go to that window's document, so no code path gives this page a grade;
/// `docs/navigation-plan.md` section 7 records that absence.
export function statusText(outcome) {
  const read = readOutcome(outcome);
  if (read === null) {
    return "";
  }
  return read.family === "refused" ? `refused: ${read.state}` : read.family;
}

/// Write one strip onto a real element, which is a list.
///
/// This is the only function here that touches a document, and the test rows call the functions
/// above rather than this one. Every value reaches the page through `textContent` or an attribute,
/// so a title carrying markup prints as text.
export function paintStrip(container, list) {
  const doc = container.ownerDocument;
  const entries = strip(list);
  container.textContent = "";
  return entries.map((entry) => {
    const item = doc.createElement("li");
    item.className = "lucia-tab";
    item.dataset.tab = entry.label;
    const focus = doc.createElement("button");
    focus.type = "button";
    focus.className = "lucia-tab-focus";
    focus.textContent = entry.title;
    const close = doc.createElement("button");
    close.type = "button";
    close.className = "lucia-tab-close";
    close.dataset.close = entry.label;
    close.setAttribute("aria-label", `Close ${entry.title}`);
    close.textContent = "×";
    item.append(focus, close);
    container.append(item);
    return item;
  });
}