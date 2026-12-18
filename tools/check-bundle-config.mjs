#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//
// What the bundle job reads before it compiles: src-tauri/tauri.conf.json, the capability
// files beside it, the front-end directory the config names, the shell source carrying the
// policy a served document runs under, the manifest whose release profile links the binary,
// and the workflow whose bundle job sets the compiler flags.
//
//   node tools/check-bundle-config.mjs               grade this checkout
//   node tools/check-bundle-config.mjs self-test      grade this script
//
// Why this is a file and not a runner step alone: `.github/workflows/ci.yml` is the only place
// a bundle is built, so a configuration field nobody reads locally says nothing until a runner
// has already compiled the binary. Run 49632280172 on 2026-12-15 is the measured case. Its steps
// 6 and 7 passed, the sources were formatted and `cargo build --release` linked
// `lucia-browser`, and step 8 exited with `failed to build bundler settings: invalid category`
// because `bundle.category` named `Network`, which is not one of the kinds Tauri accepts. The
// compile read a6 needed was on that same step's line above the failure, and the deb was not
// produced. Each row below grades something the runner reads and no check in the tree did, and
// self-test breaks it.
//
// The category list is copied from the schema this config names in its own $schema field. Read
// from https://schema.tauri.app/config/2 on 2026-12-15, it is the text of
// definitions.BundleConfig.properties.category.description. The bundle targets come from the
// same document at definitions.BundleConfig.properties.targets.description.
//
// self-test copies the files these rows read into a scratch directory and applies one break at a
// time, requiring exactly the row named for that break to report it. Fifteen breaks: seven edit the
// copied config, two edit the front-end source, one edits the capability, three edit the bundle
// manifest, one edits the workflow and one edits the shell source that carries the served
// document's policy. No break removes an input another row reads, so a case that trips two rows is a
// defect in these rows and fails the run.
//
// Nothing here compiles and no network access is needed. The scratch directory is under TMPDIR.

import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, "..");

const mode = process.argv[2] === "self-test" ? "self-test" : "check";
if (process.argv[2] !== undefined && mode !== "self-test") {
  console.error("usage: node tools/check-bundle-config.mjs [self-test]");
  process.exit(2);
}

// The application kinds Tauri documents for bundle.category. "Network" is absent, which is the
// value that failed run 49632280172.
const CATEGORIES = [
  "Business", "DeveloperTool", "Education", "Entertainment", "Finance",
  "Game", "ActionGame", "AdventureGame", "ArcadeGame", "BoardGame", "CardGame", "CasinoGame",
  "DiceGame", "EducationalGame", "FamilyGame", "KidsGame", "MusicGame", "PuzzleGame",
  "RacingGame", "RolePlayingGame", "SimulationGame", "SportsGame", "StrategyGame", "TriviaGame",
  "WordGame", "GraphicsAndDesign", "HealthcareAndFitness", "Lifestyle", "Medical", "Music",
  "News", "Photography", "Productivity", "Reference", "SocialNetworking", "Sports", "Travel",
  "Utility", "Video", "Weather",
];

// Source expressions the policy may name. Everything else is a remote origin, a wildcard, or an
// unsafe-eval/inline form, and the front-end needs none of them: it loads one same-origin page,
// hands the address bar's text to `invoke` instead of to the network, and reaches Rust by IPC.
const CSP_SOURCES = new Set(["'self'", "'none'", "data:", "ipc:", "http://ipc.localhost"]);

const WEBKIT_RUNTIME = "libwebkit2gtk-4.1-0";

function readJson(path) {
  return JSON.parse(readFileSync(path, "utf8"));
}

// profileRelease returns the key/value pairs written under [profile.release], or null when the
// manifest declares no such table. A line reader rather than a TOML parser because the tree carries
// no TOML dependency and Cargo's own rule is what this row is about: a profile is read from the
// workspace root of the package being built.
function profileRelease(text) {
  const reads = {};
  let inside = false;
  let seen = false;
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (line.startsWith("[")) {
      inside = line.replace(/[[\]]/g, "").trim() === "profile.release";
      if (inside) seen = true;
      continue;
    }
    if (!inside || line.startsWith("#")) continue;
    const eq = line.indexOf("=");
    if (eq === -1) continue;
    reads[line.slice(0, eq).trim()] = line.slice(eq + 1).trim();
  }
  return seen ? reads : null;
}

// dependencyKeys returns the keys written under [dependencies], or null when the manifest declares
// no such table. The same line reader as profileRelease, for the same reason: the tree carries no
// TOML dependency, and what this row reads is Cargo's own rule about which table a dependency is
// written in.
function dependencyKeys(text) {
  const reads = {};
  let inside = false;
  let seen = false;
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (line.startsWith("[")) {
      inside = line.replace(/[[\]]/g, "").trim() === "dependencies";
      if (inside) seen = true;
      continue;
    }
    if (!inside || line.startsWith("#")) continue;
    const eq = line.indexOf("=");
    if (eq === -1) continue;
    reads[line.slice(0, eq).trim()] = line.slice(eq + 1).trim();
  }
  return seen ? reads : null;
}

// jobBlock returns the text of one job from a GitHub Actions workflow, from its two-space key to
// the next key at that indentation, or null when the job is not there.
function jobBlock(text, jobId) {
  const lines = text.split(/\r?\n/);
  let start = -1;
  for (let i = 0; i < lines.length; i += 1) {
    if (start === -1) {
      if (lines[i].trimEnd() === `  ${jobId}:`) start = i;
      continue;
    }
    if (/^ {2}[A-Za-z0-9_-]+:\s*$/.test(lines[i])) return lines.slice(start, i).join("\n");
  }
  return start === -1 ? null : lines.slice(start).join("\n");
}

// grade ROOT out prints one line per row into `out` and returns the names that failed.
function grade(root, out) {
  const failed = [];
  const emit = (name, problem) => {
    if (problem === undefined || problem === null || problem === "") {
      out.push(`ok   ${name}`);
    } else {
      failed.push(name);
      out.push(`FAIL ${name}: ${problem}`);
    }
  };

  const confPath = join(root, "src-tauri/tauri.conf.json");
  if (!existsSync(confPath)) {
    emit("bundle-config-reads", `no ${confPath}`);
    return failed;
  }
  let conf;
  try {
    conf = readJson(confPath);
  } catch (error) {
    emit("bundle-config-reads", `${confPath} is not JSON: ${error.message}`);
    return failed;
  }
  emit("bundle-config-reads", "");

  const bundle = conf.bundle ?? {};

  const targets = bundle.targets;
  const debListed = targets === "all" || (Array.isArray(targets) && targets.includes("deb"));
  emit(
    "bundle-is-active-and-targets-deb",
    bundle.active !== true
      ? `bundle.active reads ${JSON.stringify(bundle.active)}: the bundle step of the CI job produces nothing unless this is true`
      : !debListed
        ? `bundle.targets reads ${JSON.stringify(targets)}: it must name deb, or be "all"`
        : "",
  );

  emit(
    "category-is-documented",
    CATEGORIES.includes(bundle.category)
      ? ""
      : `bundle.category reads ${JSON.stringify(bundle.category)} and the bundler refuses a value it does not document, which is what ended run 49632280172 at step 8`,
  );

  const depends = bundle.linux?.deb?.depends ?? [];
  emit(
    "deb-depends-on-webkit",
    depends.includes(WEBKIT_RUNTIME)
      ? ""
      : `bundle.linux.deb.depends reads ${JSON.stringify(depends)} and does not name ${WEBKIT_RUNTIME}: the runner installs the development package for the build, so a deb without this line installs on a machine that cannot start the binary`,
  );

  const icons = bundle.icon ?? [];
  const missingIcons = icons.filter((rel) => !existsSync(join(root, "src-tauri", rel)));
  emit(
    "bundle-icons-are-present",
    icons.length === 0
      ? "bundle.icon names no file"
      : missingIcons.length > 0
        ? `bundle.icon names files that are not in src-tauri: ${missingIcons.join(", ")}`
        : "",
  );

  const dist = conf.build?.frontendDist;
  const distPath = typeof dist === "string" ? resolve(root, "src-tauri", dist) : null;
  emit(
    "frontend-dist-resolves",
    dist === undefined
      ? "build.frontendDist names no directory"
      : distPath === null || !existsSync(distPath) || !statSync(distPath).isDirectory()
        ? `build.frontendDist reads ${JSON.stringify(dist)} and does not resolve to a directory from src-tauri`
        : !existsSync(join(distPath, "index.html"))
          ? `build.frontendDist resolves to ${distPath}, which holds no index.html`
          : "",
  );

  const csp = conf.app?.security?.csp;
  let cspProblem = "";
  if (typeof csp !== "string" || csp.trim() === "") {
    cspProblem = `app.security.csp reads ${JSON.stringify(csp)}: the config is expected to state its own policy rather than rely on the one the bundler injects`;
  } else {
    const offenders = [];
    for (const directive of csp.split(";")) {
      const tokens = directive.trim().split(/\s+/).filter((t) => t !== "");
      if (tokens.length === 0) continue;
      for (const source of tokens.slice(1)) {
        if (!CSP_SOURCES.has(source)) offenders.push(`${tokens[0]} ${source}`);
      }
    }
    if (offenders.length > 0) {
      cspProblem = `the policy names sources outside the local set: ${offenders.join(", ")}`;
    }
  }
  emit("csp-names-no-remote-origin", cspProblem);

  // The document surface writes its own policy in Rust, because `set_csp` reaches only
  // asset-protocol HTML responses and a response a handler builds is sent with the headers that
  // handler wrote (tauri-2.13.1/src/manager/mod.rs:456, and the dispatch at
  // src/manager/webview.rs:236-248). That constant is read against the same source set as the
  // config's above, so one copy of the set grades both and a policy that names a remote origin
  // fails here rather than in a served document.
  const surfacePath = join(root, "shell/src/surface.rs");
  let surfaceProblem = "";
  if (!existsSync(surfacePath)) {
    surfaceProblem = `no ${surfacePath}, so the policy a document served on Lucia's own scheme runs under is not readable`;
  } else {
    const declared = readFileSync(surfacePath, "utf8").match(/^pub const CSP: &str = "([^"]*)"/mu);
    if (declared === null) {
      surfaceProblem =
        "shell/src/surface.rs declares no `pub const CSP: &str`, so the served document's policy is not readable from the tree";
    } else {
      const offenders = [];
      for (const directive of declared[1].split(";")) {
        const tokens = directive.trim().split(/\s+/).filter((t) => t !== "");
        if (tokens.length === 0) continue;
        for (const source of tokens.slice(1)) {
          if (!CSP_SOURCES.has(source)) offenders.push(`${tokens[0]} ${source}`);
        }
      }
      if (offenders.length > 0) {
        surfaceProblem = `the surface policy names sources outside the local set: ${offenders.join(", ")}`;
      }
    }
  }
  emit("surface-csp-names-no-remote-origin", surfaceProblem);

  // A style attribute or a <style> block in the shipped page is dropped by style-src 'self', so
  // the card colour and the strip's selected tab would vanish only in the built app. The renderers
  // write through the CSSOM and class names instead, which the policy does not touch, and this row
  // keeps that from being an assumption.
  const inlineForms = [
    [join(root, "src/index.html"), [/<style\b/i, /\sstyle\s*=\s*["']/i]],
    [join(root, "src/render/cards.js"), [/setAttribute\(\s*["']style["']/, /\.style\.cssText\s*=/]],
    [join(root, "src/render/nav.js"), [/setAttribute\(\s*["']style["']/, /\.style\.cssText\s*=/]],
    [join(root, "src/render/cod.js"), [/setAttribute\(\s*["']style["']/, /\.style\.cssText\s*=/]],
    [join(root, "src/main.js"), [/setAttribute\(\s*["']style["']/, /\.style\.cssText\s*=/]],
  ];
  const unpainted = [];
  for (const [path, patterns] of inlineForms) {
    if (!existsSync(path)) {
      unpainted.push(`${path} is not in the tree`);
      continue;
    }
    const text = readFileSync(path, "utf8");
    for (const pattern of patterns) {
      if (pattern.test(text)) unpainted.push(`${path} matches ${pattern}`);
    }
  }
  emit(
    "page-and-renderer-need-no-inline-style",
    unpainted.length > 0 ? `style-src 'self' would drop what these carry: ${unpainted.join("; ")}` : "",
  );

  // The three rows below grade how the shipped binary is linked and what it is allowed to link
  // against, rather than what the bundler packs. They are here because the bundle is its own Cargo
  // workspace: the [profile.release] table in the repository's root Cargo.toml is not read by this
  // build, so nothing else in the tree states whether the artifact keeps its symbol table or which
  // webview crate the manifest names.
  const manifestPath = join(root, "src-tauri/Cargo.toml");
  if (!existsSync(manifestPath)) {
    emit("bundle-binary-is-stripped", `no ${manifestPath}`);
    emit("manifest-names-no-wry-dependency", `no ${manifestPath}`);
  } else {
    const manifestText = readFileSync(manifestPath, "utf8");
    const profile = profileRelease(manifestText);
    emit(
      "bundle-binary-is-stripped",
      profile === null
        ? "src-tauri/Cargo.toml declares no [profile.release] table, so the bundle links with the default profile and the shipped binary keeps its symbol table"
        : profile.strip !== "true"
          ? `[profile.release] strip reads ${JSON.stringify(profile.strip)}: an unstripped binary publishes every internal function name of the engine it links`
          : "",
    );

    // Row a14's third read, which docs/navigation-plan.md section 6 names beside the two above. The
    // manifest takes `tauri` and not `wry`: tauri depends on wry, so the binary reaches the webview
    // through the wrapper the window and capability APIs are written against. Naming wry here would
    // put the raw webview builder in the same graph as the commands `browser-shell` produces, and
    // `src-tauri` is excluded from the root workspace, so the bundle job's `cargo build --release`
    // is the only compile read on this manifest.
    const dependencies = dependencyKeys(manifestText);
    emit(
      "manifest-names-no-wry-dependency",
      dependencies === null
        ? "src-tauri/Cargo.toml declares no [dependencies] table, so this read is not graded"
        : "wry" in dependencies
          ? `src-tauri/Cargo.toml names wry = ${JSON.stringify(dependencies.wry)} in [dependencies]: the manifest takes the webview directly rather than through tauri`
          : "",
    );
  }

  const workflowPath = join(root, ".github/workflows/ci.yml");
  if (!existsSync(workflowPath)) {
    emit("bundle-build-remaps-build-paths", `no ${workflowPath}`);
  } else {
    const block = jobBlock(readFileSync(workflowPath, "utf8"), "bundle");
    const flags = block === null ? null : (block.match(/^\s*RUSTFLAGS:\s*(.*)$/m) ?? [null, ""])[1];
    emit(
      "bundle-build-remaps-build-paths",
      block === null
        ? "the workflow names no bundle job, so nothing builds the deb"
        : flags === null || flags === ""
          ? "the bundle job sets no RUSTFLAGS, so a panic location compiled on the build machine stays in the binary as an absolute path"
          : !flags.includes("--remap-path-prefix")
            ? `the bundle job's RUSTFLAGS read ${flags.trim()} and carry no --remap-path-prefix`
            : "",
    );
  }

  const capDir = join(root, "src-tauri/capabilities");
  const windowLabels = (conf.app?.windows ?? []).map((w) => w.label ?? "main");
  if (!existsSync(capDir) || !statSync(capDir).isDirectory()) {
    emit("capability-window-labels-resolve", `no capability directory at ${capDir}`);
    return failed;
  }
  const capFiles = readdirSync(capDir).filter((f) => f.endsWith(".json")).sort();
  if (capFiles.length === 0) {
    emit("capability-window-labels-resolve", "src-tauri/capabilities holds no .json file, so no window is granted any permission");
    return failed;
  }
  const unmatched = [];
  for (const file of capFiles) {
    const cap = readJson(join(capDir, file));
    for (const target of cap.windows ?? []) {
      if (target !== "*" && !windowLabels.includes(target)) {
        unmatched.push(`${file} names window ${JSON.stringify(target)}, which app.windows does not declare`);
      }
    }
  }
  emit(
    "capability-window-labels-resolve",
    unmatched.length > 0
      ? `${unmatched.join("; ")}; app.windows declares ${JSON.stringify(windowLabels)}, taking the schema default "main" where no label is written`
      : "",
  );

  return failed;
}

const out = [];
const failed = grade(repoRoot, out);
for (const line of out) console.log(line);

if (mode === "check") {
  if (failed.length === 0) {
    console.log(`PASS bundle config: ${out.filter((l) => l.startsWith("ok   ")).length} rows over src-tauri, src, shell and the bundle job`);
    process.exit(0);
  }
  console.log(`FAIL bundle config: ${failed.length} row(s): ${failed.join(", ")}`);
  process.exit(1);
}

// self-test. One break per row this script can fail, and each case copies its own scratch tree
// so no case depends on the previous case's edit.
const CASES = [
  {
    name: "bundle-inactive",
    row: "bundle-is-active-and-targets-deb",
    conf: (c) => {
      c.bundle.active = false;
    },
  },
  {
    name: "category-undocumented",
    row: "category-is-documented",
    conf: (c) => {
      c.bundle.category = "Network";
    },
  },
  {
    name: "deb-without-webkit",
    row: "deb-depends-on-webkit",
    conf: (c) => {
      c.bundle.linux.deb.depends = c.bundle.linux.deb.depends.filter((d) => d !== WEBKIT_RUNTIME);
    },
  },
  {
    name: "icon-missing",
    row: "bundle-icons-are-present",
    conf: (c) => {
      c.bundle.icon = ["icons/not-in-the-tree.png"];
    },
  },
  {
    name: "frontend-dist-absent",
    row: "frontend-dist-resolves",
    conf: (c) => {
      c.build.frontendDist = "../no-such-directory";
    },
  },
  {
    name: "csp-names-a-remote-origin",
    row: "csp-names-no-remote-origin",
    conf: (c) => {
      c.app.security.csp = `${c.app.security.csp}; connect-src https://example.com`;
    },
  },
  {
    name: "config-only-csp-absent",
    row: "csp-names-no-remote-origin",
    conf: (c) => {
      delete c.app.security.csp;
    },
  },
  {
    name: "page-carries-an-inline-style",
    row: "page-and-renderer-need-no-inline-style",
    file: "src/render/cards.js",
    text: (t) => `${t}\nexport const painted = document.createElement("div").setAttribute("style", "background: red");\n`,
  },
  {
    // The navigation renderer is in the row's list because a module that is not named there escapes
    // it without reporting: `inlineForms` reads only the paths it holds. This break is the read that
    // the list holds it.
    name: "navigation-paints-an-inline-style",
    row: "page-and-renderer-need-no-inline-style",
    file: "src/render/nav.js",
    text: (t) => `${t}\nexport const painted = document.createElement("li").setAttribute("style", "background: red");\n`,
  },
  {
    // The same read for the conductor renderer, which the COD increment added to src/render/. It
    // holds no DOM code at all today, so the break is what shows the list reads the file rather than
    // passing because the file is empty of style writes.
    name: "conductor-paints-an-inline-style",
    row: "page-and-renderer-need-no-inline-style",
    file: "src/render/cod.js",
    text: (t) => `${t}\nexport const painted = document.createElement("p").setAttribute("style", "color: red");\n`,
  },
  {
    name: "capability-names-an-unknown-window",
    row: "capability-window-labels-resolve",
    file: "src-tauri/capabilities/default.json",
    json: (cap) => {
      cap.windows = ["secondary"];
    },
  },
  {
    name: "profile-without-strip",
    row: "bundle-binary-is-stripped",
    file: "src-tauri/Cargo.toml",
    text: (t) => t.replace(/^strip = true\n/mu, ""),
  },
  {
    name: "release-profile-absent",
    row: "bundle-binary-is-stripped",
    file: "src-tauri/Cargo.toml",
    text: (t) => t.replace("[profile.release]", "[profile.dev]"),
  },
  {
    name: "manifest-takes-wry-directly",
    row: "manifest-names-no-wry-dependency",
    file: "src-tauri/Cargo.toml",
    text: (t) => t.replace("[dependencies]\n", "[dependencies]\nwry = { version = \"2\", features = [] }\n"),
  },
  {
    name: "bundle-job-sets-no-remap",
    row: "bundle-build-remaps-build-paths",
    file: ".github/workflows/ci.yml",
    text: (t) => t.replace(/--remap-path-prefix=\S+/gu, "-C opt-level=3"),
  },
  {
    name: "surface-csp-names-a-remote-origin",
    row: "surface-csp-names-no-remote-origin",
    file: "shell/src/surface.rs",
    text: (t) =>
      t.replace(
        /form-action 'none'"/u,
        "form-action 'none'; connect-src https://example.com\"",
      ),
  },
];

function buildScratch(work) {
  rmSync(work, { recursive: true, force: true });
  mkdirSync(join(work, "src-tauri"), { recursive: true });
  mkdirSync(join(work, ".github/workflows"), { recursive: true });
  cpSync(join(repoRoot, "src-tauri/tauri.conf.json"), join(work, "src-tauri/tauri.conf.json"), { force: true });
  cpSync(join(repoRoot, "src-tauri/Cargo.toml"), join(work, "src-tauri/Cargo.toml"), { force: true });
  cpSync(join(repoRoot, ".github/workflows/ci.yml"), join(work, ".github/workflows/ci.yml"), { force: true });
  cpSync(join(repoRoot, "src-tauri/capabilities"), join(work, "src-tauri/capabilities"), { recursive: true, force: true });
  cpSync(join(repoRoot, "src-tauri/icons"), join(work, "src-tauri/icons"), { recursive: true, force: true });
  cpSync(join(repoRoot, "src"), join(work, "src"), { recursive: true, force: true });
  cpSync(join(repoRoot, "shell/src"), join(work, "shell/src"), { recursive: true, force: true });
}

const scratch = mkdtempSync(join(tmpdir(), "lucia-bundle-config-"));
let cases = 0;
let broken = 0;

try {
  const control = join(scratch, "control");
  buildScratch(control);
  const controlOut = [];
  const controlFailed = grade(control, controlOut);
  cases += 1;
  if (controlFailed.length > 0) {
    for (const line of controlOut) console.log(`       ${line}`);
    console.log(`FAIL self-test/control: the unmutated copy reports ${controlFailed.join(", ")}`);
    broken += 1;
  } else {
    console.log(`ok   self-test/control: the unmutated copy passes ${controlOut.length} rows`);
  }

  for (const testCase of CASES) {
    const work = join(scratch, "case");
    buildScratch(work);
    if (testCase.conf) {
      const confPath = join(work, "src-tauri/tauri.conf.json");
      const conf = readJson(confPath);
      testCase.conf(conf);
      writeFileSync(confPath, `${JSON.stringify(conf, null, 2)}\n`);
    }
    if (testCase.file) {
      const target = join(work, testCase.file);
      if (testCase.json) {
        const doc = readJson(target);
        testCase.json(doc);
        writeFileSync(target, `${JSON.stringify(doc, null, 2)}\n`);
      } else {
        writeFileSync(target, testCase.text(readFileSync(target, "utf8")));
      }
    }
    const caseOut = [];
    grade(work, caseOut);
    const reported = caseOut.filter((l) => l.startsWith("FAIL ")).map((l) => l.slice(5).split(":")[0]);
    cases += 1;
    if (reported.length !== 1 || reported[0] !== testCase.row) {
      console.log(`FAIL self-test/${testCase.name}: ${reported.length} row(s) reported [${reported.join(", ")}], expected [${testCase.row}]`);
      broken += 1;
      continue;
    }
    console.log(`ok   self-test/${testCase.name}: ${testCase.row} reported the break`);
  }
} finally {
  rmSync(scratch, { recursive: true, force: true });
}

if (broken === 0 && cases === CASES.length + 1) {
  console.log(`PASS bundle config self-test: ${CASES.length} breaks each tripped the row named for them and no other`);
  process.exit(0);
}
console.log(`FAIL bundle config self-test: ${broken} of ${cases} cases did not report as named`);
process.exit(1);
