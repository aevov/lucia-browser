// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// The conductor renderer. It turns the one string `resolve_conductor` returns into what the output
// row says and the colour that row carries, and nothing else.
//
// This file is its own reader and not a call to src/render/nav.js's `readOutcome`, for the reason
// docs/cod-integration-plan.md section 4 gives. That function refuses a key set it does not know —
// `family`, `label`, `state` — and a family it does not list — `mesh`, `external`, `refused`. This
// reply carries `cip` and two of its three families are absent from that list, so `readOutcome`
// returns null for every one of them. The single shared word `refused` is a spelling overlap and
// not a shared value.
//
// Three rules follow from the split between this file and the crate, and tools/cod-front-test.mjs
// grades them over the text the example emitted:
//
// 1. This file reads exactly the names in FIELDS and no others. A field added, renamed or dropped
//    on either side fails a row rather than printing a row with a missing `cip`.
// 2. This file prints no address. A resolved outcome carries one value more than the three this file
//    reads, which docs/cod-integration-plan.md section 4 names and refuses; the only text here that
//    could carry a host is a refusal's state, which is what `cod_client::Error` rendered and which
//    echoes the gateway the operator typed.
// 3. This file holds no gateway literal and no digest. Both are the operator's for the session
//    (docs/cod-integration-plan.md section 3), so a default here would be a claim about bytes
//    nobody re-verified, and row a18 refuses one.

export const FIELDS = Object.freeze({
  outcome: Object.freeze(["cip", "family", "state"]),
});

/// The three names `browser_shell::cod_outcome` writes. The navigation families are not among them.
export const FAMILIES = Object.freeze(["resolved", "unhomed", "refused"]);

/// The reply's three names as one object, or `null` when the text is not that shape.
///
/// The caller cannot print a state it cannot read, so an unreadable reply is reported as no reply
/// rather than as a family of `undefined`.
export function readCod(text) {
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
  if (typeof parsed.cip !== "string" || typeof parsed.state !== "string") {
    return null;
  }
  return { family: parsed.family, cip: parsed.cip, state: parsed.state };
}

/// What the output row says: the family, the conductor a resolved outcome named, and the state a
/// refusal carried.
///
/// An unhomed outcome names no conductor and carries no state, so it prints the family alone rather
/// than the family with two empty fields after it.
export function codText(text) {
  const read = readCod(text);
  if (read === null) {
    return "";
  }
  if (read.family === "refused") {
    return `refused: ${read.state}`;
  }
  if (read.cip === "") {
    return read.family;
  }
  return `${read.family}: ${read.cip}`;
}

/// The output row's `data-state`, which src/styles.css colours on. It is the row's state and not
/// the family: a reply the page cannot read is a refusal of the page, not a success.
export function codState(text) {
  const read = readCod(text);
  if (read === null || read.family === "refused") {
    return "refused";
  }
  return "ok";
}