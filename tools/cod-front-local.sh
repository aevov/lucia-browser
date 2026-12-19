#!/bin/sh
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 WPWakanda LLC
#
# Grade acceptance row a16 of docs/cod-integration-plan.md: is the outcome the command returns one
# the front-end parses rather than one it guesses at?
#
#   sh tools/cod-front-local.sh
#
# Two cells read text and four run the rows.
#
# Cell 1 reads that `src/main.js` imports the renderer this gate grades, so the rows below are about
# the file the page loads and not about a copy of it.
#
# Cell 2 is the text half of the row: `src-tauri/src` must carry at least one line calling
# `browser_shell::cod_outcome`. One control makes that count decidable, and it is the edit the row
# refuses: a body that builds its own JSON with `format!`. The edit is planted in a scratch copy of
# `src-tauri/src`, the read is required to report 0 there against 1 in the tree, and the planted copy
# is required to carry the `format!` call the read stopped seeing — a copy that lost the line for
# another reason would report the same 0 and prove nothing.
#
# Cell 3 builds `shell/examples/cod_json.rs` once in a scratch copy of the workspace and runs
# `tools/cod-front-test.mjs` over its stdout, requiring every row green. The five breaks after it edit
# the copy in that scratch directory: four edit `src/render/cod.js` and one edits the grammar constant
# in `tools/cod-front-test.mjs`, so the emit cell 3 built serves all of them and nothing here compiles
# twice. The Rust path is not broken in this gate: `tools/shell-mutants.sh` already breaks it four
# ways, two of them with the serialiser `cod_outcome` adds, and a second instrument breaking the same
# two edits would grade the same defect twice.
#
# Nothing is written into the repository: the workspace is copied once into a scratch directory under
# TMPDIR, every edit lands there, and the trap removes the directory on exit. `src-tauri` is not
# built here and the example needs no webkit headers, so this runs on a machine that has never built
# the bundle.
#
# Exit code: 0 when every cell holds, 1 when any fails.

set -u
LC_ALL=C
export LC_ALL

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

for tool in cargo node mktemp cp tar grep sed cmp; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done

for path in shell/src/cod.rs shell/examples/cod_json.rs src/render/cod.js src/main.js \
            tools/cod-front-test.mjs crates/cod-client/testdata/coordinate-vectors.json \
            src-tauri/src; do
    [ -e "$REPO/$path" ] || { echo "FAIL $REPO/$path is not in the tree, so this gate would grade nothing"; exit 1; }
done

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-cod-front.XXXXXX") || {
    echo "FAIL cannot create a scratch directory"
    exit 1
}
trap 'rm -rf "$scratch"' EXIT INT TERM

work="$scratch/work"
target="$scratch/target"
pristine="$scratch/pristine"
planted="$scratch/planted"
mkdir -p "$work" "$target" "$pristine" "$planted" || { echo "FAIL cannot lay out $scratch"; exit 1; }

(cd "$REPO" && tar -cf - --exclude=./.git --exclude=./target --exclude=./node_modules .) |
    (cd "$work" && tar -xf -) || { echo "FAIL cannot copy the workspace into $work"; exit 1; }
cp -a "$work/src/render/cod.js" "$pristine/cod.js" || { echo "FAIL cannot read the conductor renderer"; exit 1; }
cp -R "$REPO/src-tauri/src" "$planted/src" || { echo "FAIL cannot copy src-tauri/src into $scratch"; exit 1; }

fail=0

# record_rows <file> — the FAIL lines one run printed, one name per line.
record_rows() {
    sed -n 's/^FAIL \([a-z0-9_-]*\).*/\1/p' "$1"
}

# check_rows <label> <expected-count> <row>... — the run must print a FAIL line for every named row,
# and for no other row. A count that disagrees with the names is a break that moved a row nothing
# named, which is the shape this gate exists to refuse.
check_rows() {
    label=$1
    expected=$2
    shift 2
    moved=$(record_rows "$scratch/$label.out" | sort -u | tr '\n' ' ')
    count=$(record_rows "$scratch/$label.out" | grep -c .)
    missing=
    for row in "$@"; do
        grep -q "^$row\$" "$scratch/$label.rows" || missing="$missing $row"
    done
    if [ -n "$missing" ]; then
        echo "FAIL $label: no row reported a failure for$missing"
        fail=1
    elif [ "$count" != "$expected" ]; then
        echo "FAIL $label: $count rows failed and $expected were named ($moved)"
        fail=1
    else
        echo "ok   $label: $count rows fail, each named"
    fi
}

# apply_edit <file> <from> <to> — an exact substitution that must match once, so a pattern that
# matches twice or not at all fails the run instead of grading nothing.
apply_edit() {
    EDIT_FILE="$1" EDIT_FROM="$2" EDIT_TO="$3" node -e '
        const fs = require("node:fs");
        const path = process.env.EDIT_FILE;
        const src = fs.readFileSync(path, "utf8");
        const from = process.env.EDIT_FROM;
        const to = process.env.EDIT_TO;
        const hits = src.split(from).length - 1;
        if (hits !== 1) {
            console.error("the pattern matched " + hits + " times, it must match exactly one");
            process.exit(1);
        }
        fs.writeFileSync(path, src.replace(from, to));
    '
}

restore_renderer() {
    cp "$pristine/cod.js" "$work/src/render/cod.js"
    if ! cmp -s "$pristine/cod.js" "$work/src/render/cod.js"; then
        echo "FAIL restore: the restored renderer does not match its pristine copy, so the next cell would grade an edit this run did not name"
        fail=1
    fi
}

# emit — run the example once. Every break below edits JavaScript only, so this one emit serves the
# control and all four of them.
emit() {
    ( cd "$work" && CARGO_TARGET_DIR="$target" TMPDIR="${TMPDIR:-/tmp}" \
        cargo run -q --example cod_json --locked ) \
        >"$scratch/payload.json" 2>"$scratch/payload.err"
}

# run_test <label> — grade the renderer under $work against the emit, keeping the run's output in a
# file named for the label. The rows themselves are read from $work and not from $REPO, so the break
# in cell 8 edits a copy of the grammar and not the file this repository tracks.
run_test() {
    ( cd "$REPO" && node "$work/tools/cod-front-test.mjs" \
        "$work/src/render/cod.js" "$scratch/payload.json" "$scratch/payload.err" ) \
        >"$scratch/$1.out" 2>&1
}

# grade_break <label> <expected-count> <row>... — the caller has already edited the renderer in
# $work; this re-runs the rows over the same emit and requires the named ones to move.
grade_break() {
    label=$1
    shift
    run_test "$label"
    rc=$?
    record_rows "$scratch/$label.out" >"$scratch/$label.rows"
    graded=$(grep -cE '^(ok|FAIL) ' "$scratch/$label.out")
    if [ "$graded" = "0" ]; then
        echo "FAIL $label: the run graded no rows"
        fail=1
        return
    fi
    if [ "$rc" = "0" ]; then
        echo "FAIL $label: the break did not move any row"
        sed -n '1,20p' "$scratch/$label.out" | sed 's/^/       /'
        fail=1
        return
    fi
    check_rows "$label" "$@"
}

echo "scratch: $scratch"

# Cell 1 — the page imports the renderer this gate grades.
if grep -qF './render/cod.js' "$REPO/src/main.js"; then
    echo "ok   the-page-imports-the-renderer-this-gate-grades: src/main.js imports ./render/cod.js"
else
    echo "FAIL the-page-imports-the-renderer-this-gate-grades: src/main.js names no ./render/cod.js, so the rows below would grade a renderer the page never loads"
    fail=1
fi

# Cell 2 — the command builds its reply by calling the crate's serialiser.
SERIALISER='browser_shell::cod_outcome'
serialiser_calls=$(grep -REwn "$SERIALISER" "$REPO"/src-tauri/src/*.rs | wc -l)
if [ "$serialiser_calls" -ge 1 ]; then
    echo "ok   the-command-calls-the-crate-s-serialiser: $serialiser_calls matching lines in src-tauri/src"
else
    echo "FAIL the-command-calls-the-crate-s-serialiser: 0 matching lines in src-tauri/src, so the string the command returns is not the string the example emits"
    fail=1
fi

# Control for cell 2 — the edit the row refuses, planted in the copy above.
if apply_edit "$planted/src/main.rs" \
    '    Ok(browser_shell::cod_outcome(&outcome))' \
    '    Ok(format!(r#"{"family":"resolved","cip":"","state":""}"#))'; then
    planted_calls=$(grep -REwn "$SERIALISER" "$planted/src" | wc -l)
    planted_format=$(grep -REwn 'Ok\(format!' "$planted/src" | wc -l)
    if [ "$planted_calls" = "0" ] && [ "$planted_format" -ge 1 ] && [ "$serialiser_calls" -ge 1 ]; then
        echo "ok   the-read-is-sensitive-to-a-format-built-reply: $serialiser_calls matching lines in the tree, $planted_calls after the planted edit and $planted_format format! calls in that copy"
    else
        echo "FAIL the-read-is-sensitive-to-a-format-built-reply: the planted copy reads $planted_calls serialiser calls and $planted_format format! calls against the tree's $serialiser_calls, so the read above is not the read this control grades"
        fail=1
    fi
else
    echo "FAIL the-read-is-sensitive-to-a-format-built-reply: the substitution did not apply to the copy of src-tauri/src/main.rs"
    fail=1
fi

# Cell 3 — the control. Build the example once, run the rows, require every one green.
echo "control: building the example in $work"
restore_renderer
if ! emit; then
    echo "FAIL control: the example did not run"
    tail -8 "$scratch/payload.err" 2>/dev/null | sed 's/^/       /'
    exit 1
fi
run_test control
control_rc=$?
record_rows "$scratch/control.out" >"$scratch/control.rows"
graded=$(grep -cE '^(ok|FAIL) ' "$scratch/control.out")
if [ "$control_rc" != "0" ] || [ "$graded" = "0" ]; then
    echo "FAIL control: the unedited renderer does not pass the rows"
    sed -n '1,24p' "$scratch/control.out" | sed 's/^/       /'
    exit 1
fi
echo "ok   control: $graded rows pass on the unedited renderer and the emitted payload"
sed -n 's/^ok   \(.*\)/       row \1/p' "$scratch/control.out"

# Cell 4 — the output row drops the conductor a resolved case named.
restore_renderer
if apply_edit "$work/src/render/cod.js" \
    '  return `${read.family}: ${read.cip}`;' \
    '  return read.family;'; then
    grade_break the-output-row-drops-the-conductor-a-resolved-case-named 1 \
        the_output_row_names_the_family_and_a_resolved_case_names_its_conductor
else
    echo "FAIL the-output-row-drops-the-conductor-a-resolved-case-named: the substitution did not apply to src/render/cod.js"
    fail=1
fi

# Cell 5 — the output row is coloured as a success when the command refused the read.
restore_renderer
if apply_edit "$work/src/render/cod.js" \
    '  if (read === null || read.family === "refused") {' \
    '  if (read === null) {'; then
    grade_break the-output-row-is-coloured-ok-for-a-refusal 1 \
        the_output_row_is_coloured_refused_only_for_a_refusal
else
    echo "FAIL the-output-row-is-coloured-ok-for-a-refusal: the substitution did not apply to src/render/cod.js"
    fail=1
fi

# Cell 6 — the renderer returns a name the reply does not carry, so every case reads a fourth field
# and an undefined one.
restore_renderer
if apply_edit "$work/src/render/cod.js" \
    '  return { family: parsed.family, cip: parsed.cip, state: parsed.state };' \
    '  return { family: parsed.family, conductor: parsed.cip, state: parsed.state };'; then
    grade_break the-renderer-reads-a-name-the-reply-does-not-carry 2 \
        every_case_carries_the_three_fields_and_no_fourth \
        the_output_row_names_the_family_and_a_resolved_case_names_its_conductor
else
    echo "FAIL the-renderer-reads-a-name-the-reply-does-not-carry: the substitution did not apply to src/render/cod.js"
    fail=1
fi

# Cell 7 — the renderer refuses a family the command sent, which is the shape `readOutcome` in
# src/render/nav.js would produce if this file called it: a key set and a family list of its own.
restore_renderer
if apply_edit "$work/src/render/cod.js" \
    'export const FAMILIES = Object.freeze(["resolved", "unhomed", "refused"]);' \
    'export const FAMILIES = Object.freeze(["resolved", "refused"]);'; then
    grade_break the-renderer-refuses-a-family-the-command-sent 3 \
        every_case_carries_the_three_fields_and_no_fourth \
        the_output_row_names_the_family_and_a_resolved_case_names_its_conductor \
        the_output_row_is_coloured_refused_only_for_a_refusal
else
    echo "FAIL the-renderer-refuses-a-family-the-command-sent: the substitution did not apply to src/render/cod.js"
    fail=1
fi

restore_renderer

# Cell 8 — the test script's copy of the cip grammar refuses a hyphen inside the suffix. The payload
# this run emitted carries eight resolved cases whose cips are the vectors file's own, `cip-parity-a`
# and the rest, so the narrowed grammar refuses all eight and the row that grades the grammar moves
# alone. This is the read that fails when section 5.4's grammar and the front-end's copy of it are
# edited apart: the crate admits a hyphen, the command emits one, and the front-end refuses it.
if apply_edit "$work/tools/cod-front-test.mjs" \
    'const CIP_GRAMMAR = /^cip-[a-z0-9]+(-[a-z0-9]+)*$/;' \
    'const CIP_GRAMMAR = /^cip-[a-z0-9]+$/;'; then
    grade_break the-test-script-s-cip-grammar-refuses-a-hyphen 1 \
        a_resolved_case_carries_a_conductor_identifier_in_the_registry_grammar
else
    echo "FAIL the-test-script-s-cip-grammar-refuses-a-hyphen: the substitution did not apply to tools/cod-front-test.mjs"
    fail=1
fi

restore_renderer

if [ "$fail" -eq 0 ]; then
    echo "PASS cod front-end: $graded rows pass on the control and each break moves the rows named for it"
else
    echo "FAIL cod front-end"
fi
exit "$fail"