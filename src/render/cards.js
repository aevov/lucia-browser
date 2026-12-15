// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// The card renderer. It turns one draw payload into paint instructions, and nothing else.
//
// The payload's shape is decided in Rust by `browser_shell::payload` (shell/src/wire.rs),
// and this file is the only reader of it. Two rules follow from that split and are graded
// by tools/shell-render-test.mjs:
//
// 1. The renderer reads exactly the names in FIELDS and no others. A field added, renamed
//    or dropped on either side fails a row rather than painting a partial card.
// 2. The renderer validates nothing. A coordinate outside the canvas extent, a colour
//    channel outside 0.0 to 1.0 and an empty id are refused by `browser_shell::payload`
//    before a payload exists, so a second check here would be a second mechanism for one
//    property, and a payload that reached this file already passed the first.
//
// The projection lives here as one function, `position`, and takes the extent from the
// payload rather than restating it.

export const FIELDS = Object.freeze({
  payload: Object.freeze(["cards", "extent"]),
  card: Object.freeze(["color", "id", "resonance", "x", "y"]),
});

/// One world coordinate as a percentage of the canvas, with the extent's centre at 50 %.
export function position(value, extent) {
  return `${(((value + extent) / (2 * extent)) * 100).toFixed(4)}%`;
}

/// One colour channel triple as the CSS colour it paints.
export function color([red, green, blue]) {
  const channel = (value) => Math.round(value * 255);
  return `rgb(${channel(red)}, ${channel(green)}, ${channel(blue)})`;
}

/// The paint instructions for one payload entry.
///
/// An entry whose `color` is null is a move rather than a repaint, so it carries no
/// background of its own and the element keeps the one it was created with.
export function cardSpec(entry, extent) {
  const style = {
    left: position(entry.x, extent),
    top: position(entry.y, extent),
    "--lucia-resonance": String(entry.resonance),
  };
  if (entry.color !== null) {
    style.background = color(entry.color);
  }
  return {
    tag: "div",
    attrs: { class: "lucia-card", "data-card": entry.id },
    style,
  };
}

/// Every entry's instructions, in payload order.
export function specs(payload) {
  return payload.cards.map((entry) => cardSpec(entry, payload.extent));
}

/// Write one spec onto a real element, creating it the first time a card id appears.
///
/// This is the only function here that touches a document, and the test rows call the
/// functions above rather than this one.
export function paint(canvas, payload) {
  const doc = canvas.ownerDocument;
  return specs(payload).map((spec) => {
    let element = canvas.querySelector(`[data-card="${spec.attrs["data-card"]}"]`);
    if (element === null) {
      element = doc.createElement(spec.tag);
      canvas.append(element);
    }
    for (const [name, value] of Object.entries(spec.attrs)) {
      element.setAttribute(name, value);
    }
    for (const [name, value] of Object.entries(spec.style)) {
      if (name.startsWith("--")) {
        element.style.setProperty(name, value);
      } else {
        element.style[name] = value;
      }
    }
    return element;
  });
}
