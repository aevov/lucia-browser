// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// Grade what README.md, ARCHITECTURE.md and the standing list in WORKLOG.md claim about the tree they
// are published beside.
//
//   node tools/doc-claims-test.mjs [repo-root] [--cod-rows-ok=N]
//
// Ten rows. Each one names the edit that makes it fail, and tools/check-doc-claims.sh plants that
// edit in a scratch copy, requires the named row to fail there and requires no other row to move,
// so a row that cannot fail is reported rather than counted.
//
// 1  the-manifest-carries-every-script-the-readme-names
//    fails when package.json renames or drops a script the README still calls by name.
// 2  the-tree-carries-every-path-architecture-names
//    fails when ARCHITECTURE.md names a path or a local link target the tree does not hold.
// 3  the-tree-carries-every-path-the-readme-names
//    the same read over README.md.
//    A token that does not resolve is only accepted when a script under tools/ reads it from a path
//    variable rather than from this repository. `specs/qns` and `specs/htq` are the two that are,
//    and the row prints the file that attributes each one, so an exemption nobody can read back is
//    not an exemption.
// 4  the-binary-registers-the-command-count-the-documents-publish
//    fails when src-tauri/src/main.rs gains or loses a command and a document keeps the total it
//    prints. A figure qualified by the word `window` is a subset claim and is not read here.
// 5  ci-declares-the-job-count-the-readme-publishes
//    fails when a job leaves or joins .github/workflows/ci.yml and README keeps its figure.
// 6  ci-declares-the-matrix-entry-count-the-readme-publishes
//    fails when a feature-matrix entry leaves or joins and README keeps its figure.
// 7  no-ci-job-runs-the-four-gates-the-readme-calls-machine-only
//    fails when a CI step runs one of the gates the README lists as machine-only, and when the list
//    the README prints is not the list of aliases it names in that sentence.
// 8  the-row-count-the-readme-publishes-is-the-count-cod-rows-prints
//    fails when tools/cod-rows-local.sh gains or loses a read and README's figure stays. The count
//    arrives from the driver, which runs that script; this reader holds no figure for it.
// 9  the-row-count-the-readme-publishes-is-the-count-cod-front-prints
//    fails when tools/cod-front-test.mjs gains or loses a row and README's figure stays.
// 10 the-log-calls-no-carried-path-absent
//    fails when the standing list in WORKLOG.md says a path is not in the tree and the tree holds it.
//    Rows 2 and 3 read the opposite direction: a path a document names must exist. This row reads the
//    claims that a path does not, which those two cannot grade, over the one section of the log that
//    is written as a present-tense description of the tree rather than as a dated entry.
//
// No count in this file is a constant. Every figure is read off the file that carries it and
// compared against the figure the document prints, so a gate that gains a row turns the document
// red rather than turning the gate red.
//
// Exit code: 0 when every row holds, 1 when any fails.

import { readFileSync, existsSync, readdirSync } from "node:fs";
import { join } from "node:path";

const argv = process.argv.slice(2);
const positional = argv.filter((a) => !a.startsWith("--"));
const root = positional[0] ?? ".";

const codRowsOk = (() => {
  const hit = argv.find((a) => a.startsWith("--cod-rows-ok="));
  if (hit === undefined) {
    return null;
  }
  const value = Number(hit.slice("--cod-rows-ok=".length));
  return Number.isInteger(value) && value > 0 ? value : null;
})();

let failures = 0;
let graded = 0;

function row(name, body) {
  graded += 1;
  let detail = "";
  try {
    detail = body() ?? "";
  } catch (error) {
    detail = `threw: ${error.message}`;
  }
  if (detail === "") {
    console.log(`ok   ${name}`);
  } else {
    console.log(`FAIL ${name}: ${detail}`);
    failures += 1;
  }
}

const WORDS = [
  "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
  "seventeen", "eighteen", "nineteen", "twenty",
];

function wordCount(word) {
  const index = WORDS.indexOf(word);
  return index < 0 ? null : index;
}

function read(path) {
  const full = join(root, path);
  if (!existsSync(full)) {
    return null;
  }
  return readFileSync(full, "utf8");
}

const readme = read("README.md");
const architecture = read("ARCHITECTURE.md");

/// The extensions this repository's own files carry. A backticked token is read as a path only when
/// it holds a slash or ends with one of them, so `.q`, `wakanda.q` and `libwebkit2gtk-4.1-dev` are
/// not paths and are not graded as though they were.
const EXTENSIONS = [
  ".md", ".rs", ".js", ".mjs", ".cjs", ".sh", ".json", ".toml", ".css", ".html",
  ".yml", ".yaml", ".lock", ".txt", ".deb", ".bin", ".png", ".svg",
];

function isPathShape(token) {
  if (/\s/.test(token)) {
    return false;
  }
  if (token.includes("://")) {
    return false;
  }
  if (/^[0-9.x]+$/.test(token)) {
    return false;
  }
  if (token.includes("/")) {
    return true;
  }
  return EXTENSIONS.some((extension) => token.endsWith(extension));
}

/// Every backticked token in a document that has the shape of a path. `sh tools/x.sh` holds
/// whitespace and is a command; `httq://` holds a scheme; `0.1.x` and `127.0.0.1` are made only of
/// digits, dots and `x`. The third set below is read separately, because the scripts a document
/// names inside a command line are the ones most often renamed.
function pathTokens(text) {
  const found = new Set();
  for (const match of text.matchAll(/`([^`\n]+)`/g)) {
    const token = match[1].trim();
    if (isPathShape(token)) {
      found.add(token.replace(/\/+$/, ""));
    }
  }
  for (const match of text.matchAll(/tools\/[A-Za-z0-9._-]+/g)) {
    found.add(match[0]);
  }
  return [...found].sort();
}

/// Every local link target: `](target)` where the target is not a scheme and not a bare fragment.
function linkTargets(text) {
  const found = new Set();
  for (const match of text.matchAll(/\]\(([^)\s]+)\)/g)) {
    const target = match[1];
    if (/^[a-z][a-z0-9+.-]*:\/\//i.test(target) || target.startsWith("#")) {
      continue;
    }
    const path = target.split("#")[0].split("?")[0];
    if (path !== "") {
      found.add(path);
    }
  }
  return [...found].sort();
}

function escapeRe(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/// The file under tools/ that reads this path from a variable rather than from the repository root.
/// A token is accepted only when such a file exists, so the exemption is derived from the tree and
/// not written into this one.
function attributedElsewhere(token) {
  const toolsDir = join(root, "tools");
  if (!existsSync(toolsDir)) {
    return null;
  }
  const pattern = new RegExp(`\\$[A-Z_][A-Z0-9_]*/${escapeRe(token)}\\b`);
  for (const name of readdirSync(toolsDir).sort()) {
    if (!name.endsWith(".sh")) {
      continue;
    }
    const text = readFileSync(join(toolsDir, name), "utf8");
    if (pattern.test(text)) {
      return name;
    }
  }
  return null;
}

function pathRow(name, document, label) {
  row(name, () => {
    if (document === null) {
      return `the tree holds no ${label}`;
    }
    const missing = [];
    const attributed = [];
    for (const token of [...pathTokens(document), ...linkTargets(document)]) {
      if (existsSync(join(root, token))) {
        continue;
      }
      const holder = attributedElsewhere(token);
      if (holder === null) {
        missing.push(token);
      } else {
        attributed.push(`${token} (read by tools/${holder} from a path variable)`);
      }
    }
    if (attributed.length > 0) {
      // A distinct prefix, so a reader counting `ok` rows is not counting an exemption twice.
      console.log(`note ${name}: ${attributed.length} token(s) live in another checkout: ${attributed.join(", ")}`);
    }
    if (missing.length > 0) {
      return `${missing.length} named path(s) the tree does not hold: ${missing.join(", ")}`;
    }
    return "";
  });
}

const manifest = read("package.json");
const manifestScripts = manifest === null ? null : JSON.parse(manifest).scripts;

row("the-manifest-carries-every-script-the-readme-names", () => {
  if (readme === null) {
    return "the tree holds no README.md";
  }
  if (manifestScripts === null) {
    return "the tree holds no readable package.json";
  }
  const named = new Set();
  for (const match of readme.matchAll(/npm run ([A-Za-z0-9:_-]+)/g)) {
    named.add(match[1]);
  }
  if (/\bnpm test\b/.test(readme)) {
    named.add("test");
  }
  if (named.size === 0) {
    return "README.md names no npm script, so this row grades nothing";
  }
  const absent = [...named].filter((name) => manifestScripts[name] === undefined).sort();
  if (absent.length > 0) {
    return `${absent.length} script(s) README names and package.json does not carry: ${absent.join(", ")}`;
  }
  return "";
});

pathRow("the-tree-carries-every-path-architecture-names", architecture, "ARCHITECTURE.md");
pathRow("the-tree-carries-every-path-the-readme-names", readme, "README.md");

const mainRs = read("src-tauri/src/main.rs");

row("the-binary-registers-the-command-count-the-documents-publish", () => {
  if (mainRs === null) {
    return "the tree holds no src-tauri/src/main.rs";
  }
  const open = mainRs.indexOf("tauri::generate_handler![");
  if (open < 0) {
    return "src-tauri/src/main.rs registers no command handler";
  }
  const close = mainRs.indexOf("]", open);
  if (close < 0) {
    return "the handler list is not closed, so its length cannot be read";
  }
  const registered = mainRs
    .slice(open + "tauri::generate_handler![".length, close)
    .split(",")
    .map((entry) => entry.trim())
    .filter((entry) => entry !== "");
  if (registered.length === 0) {
    return "the handler list holds no command";
  }
  for (const [label, text] of [["README.md", readme], ["ARCHITECTURE.md", architecture]]) {
    if (text === null) {
      return `the tree holds no ${label}`;
    }
    let stated = 0;
    for (const match of text.matchAll(/([a-z]+) commands\b/g)) {
      const count = wordCount(match[1]);
      // A figure the word `window` qualifies is a subset of the registered commands, not the
      // total, so it is not read here. `window` is not a number word and drops out of the filter.
      if (count === null) {
        continue;
      }
      stated += 1;
      if (count !== registered.length) {
        return `${label} prints "${match[1]} commands" and src-tauri/src/main.rs registers ${registered.length}: ${registered.join(", ")}`;
      }
    }
    if (stated === 0) {
      return `${label} prints no total for the ${registered.length} commands src-tauri/src/main.rs registers`;
    }
  }
  return "";
});

const ci = read(".github/workflows/ci.yml");

function ciJobKeys(text) {
  const lines = text.split("\n");
  const keys = [];
  let inside = false;
  for (const line of lines) {
    if (!inside) {
      if (/^jobs:\s*$/.test(line)) {
        inside = true;
      }
      continue;
    }
    if (/^[A-Za-z]/.test(line)) {
      break;
    }
    const hit = /^  ([A-Za-z][A-Za-z0-9_-]*):\s*$/.exec(line);
    if (hit !== null) {
      keys.push(hit[1]);
    }
  }
  return keys;
}

function ciMatrixEntries(text) {
  const lines = text.split("\n");
  let inside = false;
  let count = 0;
  for (const line of lines) {
    if (!inside) {
      if (/^\s+include:\s*$/.test(line)) {
        inside = true;
      }
      continue;
    }
    if (/^\S/.test(line)) {
      break;
    }
    if (/^ {10}- name: /.test(line)) {
      count += 1;
    }
  }
  return count;
}

row("ci-declares-the-job-count-the-readme-publishes", () => {
  if (ci === null) {
    return "the tree holds no .github/workflows/ci.yml";
  }
  if (readme === null) {
    return "the tree holds no README.md";
  }
  const jobs = ciJobKeys(ci);
  if (jobs.length === 0) {
    return "ci.yml declares no job";
  }
  const printed = [...readme.matchAll(/([A-Za-z]+) CI jobs\b/g)];
  if (printed.length === 0) {
    return "README.md prints no CI job count";
  }
  for (const match of printed) {
    const count = wordCount(match[1].toLowerCase());
    if (count === null) {
      return `README.md prints "${match[1]} CI jobs", which is not a count this reader holds`;
    }
    if (count !== jobs.length) {
      return `README.md prints ${count} CI jobs and ci.yml declares ${jobs.length}: ${jobs.join(", ")}`;
    }
  }
  return "";
});

row("ci-declares-the-matrix-entry-count-the-readme-publishes", () => {
  if (ci === null) {
    return "the tree holds no .github/workflows/ci.yml";
  }
  if (readme === null) {
    return "the tree holds no README.md";
  }
  const entries = ciMatrixEntries(ci);
  if (entries === 0) {
    return "ci.yml declares no feature matrix";
  }
  const printed = [...readme.matchAll(/([A-Za-z]+)-entry\s+feature matrix/g)];
  if (printed.length === 0) {
    return "README.md prints no feature-matrix entry count";
  }
  for (const match of printed) {
    const count = wordCount(match[1].toLowerCase());
    if (count === null) {
      return `README.md prints "${match[1]}-entry feature matrix", which is not a count this reader holds`;
    }
    if (count !== entries) {
      return `README.md prints ${count} matrix entries and ci.yml declares ${entries}`;
    }
  }
  return "";
});

/// The lines of ci.yml that are not comments. A step a job runs is a command line; a sentence in a
/// comment naming one of the machine-only gates is not a job running it, and grading the comment
/// would fail the row for a document the runner never executes.
function ciBody(text) {
  return text
    .split("\n")
    .filter((line) => !/^\s*#/.test(line))
    .join("\n");
}

row("no-ci-job-runs-the-four-gates-the-readme-calls-machine-only", () => {
  if (ci === null) {
    return "the tree holds no .github/workflows/ci.yml";
  }
  if (readme === null) {
    return "the tree holds no README.md";
  }
  if (manifestScripts === null) {
    return "the tree holds no readable package.json";
  }
  const body = ciBody(ci);
  const sentence = readme
    .split("\n")
    .find((line) => /gates? run on this machine/.test(line));
  if (sentence === undefined) {
    return "README.md carries no sentence naming its machine-only gates";
  }
  const printedWord = /([A-Za-z]+) gates? run on this machine/.exec(sentence);
  if (printedWord === null) {
    return "the sentence naming the machine-only gates carries no count this reader can hold";
  }
  const window = readme.slice(readme.indexOf(sentence), readme.indexOf(sentence) + 700);
  const aliases = [...window.matchAll(/npm run ([A-Za-z0-9:_-]+)/g)].map((m) => m[1]);
  if (aliases.length === 0) {
    return "README.md names no machine-only gate, so this row grades nothing";
  }
  const printed = wordCount(printedWord[1].toLowerCase());
  if (printed === null) {
    return `README.md prints "${printedWord[1]}" machine-only gates, which is not a count this reader holds`;
  }
  if (printed !== aliases.length) {
    return `README.md prints ${printed} machine-only gates and names ${aliases.length} aliases: ${aliases.join(", ")}`;
  }
  for (const alias of aliases) {
    const command = manifestScripts[alias];
    if (command === undefined) {
      return `README.md names npm run ${alias} and package.json does not carry it`;
    }
    for (const file of command.match(/tools\/[A-Za-z0-9._-]+/g) ?? []) {
      if (body.includes(file)) {
        return `${file} is the script npm run ${alias} runs, and a job in ci.yml runs it, so it is not machine-only`;
      }
    }
    if (body.includes(alias)) {
      return `ci.yml names the alias ${alias}`;
    }
  }
  return "";
});

row("the-row-count-the-readme-publishes-is-the-count-cod-rows-prints", () => {
  if (readme === null) {
    return "the tree holds no README.md";
  }
  if (codRowsOk === null) {
    return "no count was supplied for the reads tools/cod-rows-local.sh prints";
  }
  const printed = [...readme.matchAll(/([0-9]+) reads\b/g)];
  if (printed.length !== 1) {
    return `README.md carries ${printed.length} figures of the form "N reads", expected one`;
  }
  const count = Number(printed[0][1]);
  if (count !== codRowsOk) {
    return `README.md prints ${count} reads and tools/cod-rows-local.sh printed ${codRowsOk}`;
  }
  return "";
});

const codFront = read("tools/cod-front-test.mjs");

row("the-row-count-the-readme-publishes-is-the-count-cod-front-prints", () => {
  if (readme === null) {
    return "the tree holds no README.md";
  }
  if (codFront === null) {
    return "the tree holds no tools/cod-front-test.mjs";
  }
  const declared = codFront.split("\n").filter((line) => /^row\(/.test(line)).length;
  if (declared === 0) {
    return "tools/cod-front-test.mjs declares no row";
  }
  const printed = [...readme.matchAll(/([a-z]+) rows\b/g)].filter((m) => wordCount(m[1]) !== null);
  if (printed.length !== 1) {
    return `README.md carries ${printed.length} figures of the form "N rows", expected one`;
  }
  const count = wordCount(printed[0][1]);
  if (count !== declared) {
    return `README.md prints ${count} rows and tools/cod-front-test.mjs declares ${declared}`;
  }
  return "";
});

const worklog = read("WORKLOG.md");

/// The standing list at the head of the log: from its heading to the next `## ` heading. Everything
/// below that is a dated entry describing the tree as it stood on its own date, so it is not read
/// here; this section is written in the present tense and is the one a reader takes as current.
function standingList(text) {
  const heading = "## What is not implemented";
  const at = text.indexOf(heading);
  if (at < 0) {
    return null;
  }
  const rest = text.slice(at + heading.length);
  const next = rest.search(/^## /m);
  return next < 0 ? rest : rest.slice(0, next);
}

/// Phrases the standing list uses to say a path is not in the tree. The list is short on purpose:
/// "not a library export" and "is not vendored" deny a property of something the tree holds, and
/// grading those as absence claims would refuse a true sentence.
const ABSENCE_PHRASES = [
  "is absent",
  "are absent",
  "no `",
  "does not exist",
  "do not exist",
  "were removed",
  "is not in this tree",
  "are not in this tree",
  "is not in this repository",
  "are not in this repository",
];

row("the-log-calls-no-carried-path-absent", () => {
  if (worklog === null) {
    return "the tree holds no WORKLOG.md";
  }
  const section = standingList(worklog);
  if (section === null) {
    return "WORKLOG.md carries no `## What is not implemented` heading, so there is no standing list to read";
  }
  const carried = new Set();
  let asserted = 0;
  for (const sentence of section.split(/(?<=[.!?])\s+/)) {
    if (!ABSENCE_PHRASES.some((phrase) => sentence.includes(phrase))) {
      continue;
    }
    for (const match of sentence.matchAll(/`([^`\n]+)`/g)) {
      const quoted = match[1].trim();
      // isPathShape runs on the token as written: `src/` is a path and `src` is a word, so the
      // trailing slash and the `:243` line suffix come off only after the shape test.
      if (!isPathShape(quoted)) {
        continue;
      }
      const token = quoted.replace(/:[0-9][0-9,-]*$/, "").replace(/\/+$/, "");
      asserted += 1;
      if (existsSync(join(root, token))) {
        carried.add(`${token} (in "${sentence.trim().slice(0, 72)}…")`);
      }
    }
  }
  console.log(`note the-log-calls-no-carried-path-absent: ${asserted} path(s) the standing list asserts absent, ${carried.size} of them in the tree`);
  if (carried.size > 0) {
    return `${carried.size} path(s) called absent and carried by the tree: ${[...carried].join("; ")}`;
  }
  return "";
});

console.log(`rows graded: ${graded}, failing: ${failures}`);
process.exit(failures === 0 ? 0 : 1);