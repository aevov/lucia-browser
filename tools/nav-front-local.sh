#!/bin/sh
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 WPWakanda LLC
#
# Grade acceptance row a13's second claim and row a11's second half: does the front-end keep what was
# typed across a refusal, and does the strip print every window the binary holds?
#
#   sh tools/nav-front-local.sh
#
# The two strings under test are the ones the crate writes, not fixtures this script holds. Cell 3
# builds `shell/examples/outcome_json.rs` and `shell/examples/tabs_json.rs` in a scratch copy of the
# workspace, runs `tools/nav-front-test.mjs` over their stdout, and requires every row green. The
# later cells then break the front-end and the encoder in named places, each requiring the rows
# named for it to report `FAIL <row>` and no other row to.
#
# Nothing is written into the repository: the workspace is copied once into a scratch directory under
# TMPDIR, every edit lands there, and the trap removes the directory on exit. An external
# CARGO_TARGET_DIR is not honoured, because a target directory outside the scratch would outlive the
# run and would be written by the mutants rather than by the control.
#
# Every cell compiles the crate, because the restore stamps `shell/src/navigate.rs` with a newer mtime
# than the build the previous cell left (see `restore_both`). The run takes a few minutes on a cold
# target directory. The compile is of `browser-shell` and its two examples only; `src-tauri` is not
# built here and CI's bundle job is the only read on it.
#
# Exit code: 0 when every cell holds, 1 when any fails.

set -u
LC_ALL=C
export LC_ALL

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

for tool in cargo node mktemp cp tar grep sed cmp; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done

for path in shell/src/navigate.rs shell/examples/outcome_json.rs shell/examples/tabs_json.rs \
            src/render/nav.js tools/nav-front-test.mjs src-tauri/src; do
    [ -e "$REPO/$path" ] || { echo "FAIL $REPO/$path is not in the tree, so this gate would grade nothing"; exit 1; }
done

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-nav-front.XXXXXX") || {
    echo "FAIL cannot create a scratch directory"
    exit 1
}
trap 'rm -rf "$scratch"' EXIT INT TERM

work="$scratch/work"
target="$scratch/target"
pristine="$scratch/pristine"
mkdir -p "$work" "$target" "$pristine" || { echo "FAIL cannot lay out $scratch"; exit 1; }

(cd "$REPO" && tar -cf - --exclude=./.git --exclude=./target --exclude=./node_modules .) |
    (cd "$work" && tar -xf -) || { echo "FAIL cannot copy the workspace into $work"; exit 1; }
cp -a "$work/src/render/nav.js" "$pristine/nav.js" || { echo "FAIL cannot read the navigation renderer"; exit 1; }
cp -a "$work/shell/src/navigate.rs" "$pristine/navigate.rs" || { echo "FAIL cannot read the navigation module"; exit 1; }

# The addresses the case emit is asked for. Two of them refuse and two load, so the run supplies a
# case for each of the three families: a run with no refusal grades nothing about row a13's claim,
# and a run with no load grades nothing about what the address field holds after one.
A1='httqs://station.q/index'
A2='https://example.com/index'
A3='https://station.q/index'
A4='station.q'

# The windows the tab emit is asked for, in an order no map produces and no sort produces either.
W1='zulu=Zulu station'
W2='main=Lucia'
W3='alpha=Alpha station'

fail=0

# record_rows <file> — the FAIL lines one run printed, one name per line.
record_rows() {
    sed -n 's/^FAIL \([a-z0-9_-]*\).*/\1/p' "$1"
}

# run_test <label> — grade one pair of emits, keeping the run's output in a file named for the label.
# The label and title pairs the test reads as expected are the pairs the emits were asked for.
run_test() {
    ( cd "$REPO" && node tools/nav-front-test.mjs \
        "$work/src/render/nav.js" \
        "$scratch/$1.cases.json" "$scratch/$1.cases.err" \
        "$scratch/$1.tabs.json" "$scratch/$1.tabs.err" \
        "$W1" "$W2" "$W3" ) >"$scratch/$1.out" 2>&1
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

restore_both() {
    # `cp` and not `cp -a`, and the reason is cargo. Cargo reads a source's mtime against the build
    # it already has, so a restore that put the original mtime back reads as "nothing changed" and
    # the previous cell's binary is reused: a break in shell/src/navigate.rs would then be graded
    # against the emit of the break before it. A plain copy stamps the file with now, which is newer
    # than every artifact here, so each cell compiles the source it names.
    cp "$pristine/nav.js" "$work/src/render/nav.js"
    cp "$pristine/navigate.rs" "$work/shell/src/navigate.rs"
    if ! cmp -s "$pristine/nav.js" "$work/src/render/nav.js" ||
       ! cmp -s "$pristine/navigate.rs" "$work/shell/src/navigate.rs"; then
        echo "FAIL restore: a restored file does not match its pristine copy, so the next cell would grade an edit this run did not name"
        fail=1
    fi
}

# emit_cases <label> — run the outcome example over the four addresses named above.
emit_cases() {
    ( cd "$work" && CARGO_TARGET_DIR="$target" TMPDIR="${TMPDIR:-/tmp}" \
        cargo run -q --example outcome_json --locked -- "$A1" "$A2" "$A3" "$A4" ) \
        >"$scratch/$1.cases.json" 2>"$scratch/$1.cases.err"
}

# emit_tabs <label> — run the tab example over the three windows named above.
emit_tabs() {
    ( cd "$work" && CARGO_TARGET_DIR="$target" TMPDIR="${TMPDIR:-/tmp}" \
        cargo run -q --example tabs_json --locked -- "$W1" "$W2" "$W3" ) \
        >"$scratch/$1.tabs.json" 2>"$scratch/$1.tabs.err"
}

# grade_break <label> <expected-count> <row>... — apply no edit here; the caller has already broken
# the tree, and this emits both strings, runs the rows and requires the named ones to move.
grade_break() {
    label=$1
    shift
    if ! emit_cases "$label"; then
        echo "FAIL $label: the outcome example did not run"
        tail -8 "$scratch/$label.cases.err" | sed 's/^/       /'
        fail=1
        return
    fi
    if ! emit_tabs "$label"; then
        echo "FAIL $label: the tab example did not run"
        tail -8 "$scratch/$label.tabs.err" | sed 's/^/       /'
        fail=1
        return
    fi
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

# Cell 1 — the binary returns the crate's outcome rather than a string of its own.
outcome_calls=$(grep -REwn 'browser_shell::outcome' "$REPO"/src-tauri/src/*.rs | wc -l)
if [ "$outcome_calls" -ge 1 ]; then
    echo "ok   the-binary-returns-the-crate-s-outcome: $outcome_calls matching lines in src-tauri/src"
else
    echo "FAIL the-binary-returns-the-crate-s-outcome: 0 matching lines in src-tauri/src, so the graded text is not the text outcome builds"
    fail=1
fi

# Cell 2 — the binary names the family with the crate's name rather than one it chose.
name_calls=$(grep -REwn 'family\.name\(\)' "$REPO"/src-tauri/src/*.rs | wc -l)
if [ "$name_calls" -ge 1 ]; then
    echo "ok   the-binary-names-the-family-with-the-crate-s-name: $name_calls matching lines in src-tauri/src"
else
    echo "FAIL the-binary-names-the-family-with-the-crate-s-name: 0 matching lines in src-tauri/src, so the family a command reports is a second vocabulary"
    fail=1
fi

# Cell 3 — the control. Build both examples, run the rows, and require every one green.
echo "control: building the two examples in $work"
restore_both
if ! emit_cases control || ! emit_tabs control; then
    echo "FAIL control: an example did not run"
    tail -8 "$scratch/control.cases.err" 2>/dev/null | sed 's/^/       /'
    tail -8 "$scratch/control.tabs.err" 2>/dev/null | sed 's/^/       /'
    exit 1
fi
run_test control
control_rc=$?
record_rows "$scratch/control.out" >"$scratch/control.rows"
graded=$(grep -cE '^(ok|FAIL) ' "$scratch/control.out")
if [ "$control_rc" != "0" ] || [ "$graded" = "0" ]; then
    echo "FAIL control: the unedited front-end and encoder do not pass the rows"
    sed -n '1,24p' "$scratch/control.out" | sed 's/^/       /'
    exit 1
fi
echo "ok   control: $graded rows pass on the unedited front-end and encoder"
sed -n 's/^ok   \(.*\)/       row \1/p' "$scratch/control.out"

# Cell 4 — the front-end discards what was typed when the dispatch refuses.
restore_both
if apply_edit "$work/src/render/nav.js" \
    '  return read.family === "refused" ? typed : null;' \
    '  return read.family === "refused" ? null : null;'; then
    grade_break the-address-field-loses-what-was-typed 1 \
        a_refusal_keeps_the_typed_address_and_a_load_does_not
else
    echo "FAIL the-address-field-loses-what-was-typed: the substitution did not apply to src/render/nav.js"
    fail=1
fi

# Cell 5 — the strip reads a name the tab list does not carry.
restore_both
if apply_edit "$work/src/render/nav.js" \
    '  return list.tabs.map((entry) => ({ label: entry.label, title: entry.title }));' \
    '  return list.tabs.map((entry) => ({ label: entry.label, title: entry.name }));'; then
    grade_break the-strip-reads-a-name-the-list-does-not-carry 1 \
        each_entry_carries_the_two_names_the_strip_reads
else
    echo "FAIL the-strip-reads-a-name-the-list-does-not-carry: the substitution did not apply to src/render/nav.js"
    fail=1
fi

# Cell 6 — the status row prints a family and drops the state the refusal carried.
restore_both
if apply_edit "$work/src/render/nav.js" \
    '  return read.family === "refused" ? `refused: ${read.state}` : read.family;' \
    '  return read.family;'; then
    grade_break the-status-row-drops-the-state-a-refusal-carried 1 \
        the_status_row_names_the_family_and_a_refusal_carries_its_state
else
    echo "FAIL the-status-row-drops-the-state-a-refusal-carried: the substitution did not apply to src/render/nav.js"
    fail=1
fi

# Cell 7 — the encoder renames the one name the front-end reads to choose between two outputs.
restore_both
if apply_edit "$work/shell/src/navigate.rs" \
    '    format!(r#"{{"family":"{family}","label":"{label}","state":"{state}"}}"#)' \
    '    format!(r#"{{"name":"{family}","label":"{label}","state":"{state}"}}"#)'; then
    grade_break the-outcome-renames-the-family-name 2 \
        every_case_carries_one_of_the_three_families \
        the_run_supplied_a_case_for_each_family
else
    echo "FAIL the-outcome-renames-the-family-name: the substitution did not apply to shell/src/navigate.rs"
    fail=1
fi

# Cell 8 — two families answer to one name, so the run's case for the second is attributed to the
# first and the row that requires one case per family reads a count of zero for it.
restore_both
if apply_edit "$work/shell/src/navigate.rs" \
    '            Family::External => "external",' \
    '            Family::External => "mesh",'; then
    grade_break two-families-answer-to-one-name 1 \
        the_run_supplied_a_case_for_each_family
else
    echo "FAIL two-families-answer-to-one-name: the substitution did not apply to shell/src/navigate.rs"
    fail=1
fi

# Cell 9 — the strip reverses the order the list gave. Rule 2 in src/render/nav.js's header says it
# sorts nothing, and this is the break that read would refuse: the membership row above sorts both
# sides, so a strip that reordered agrees with it, and only the order row disagrees.
restore_both
if apply_edit "$work/src/render/nav.js" \
    '  return list.tabs.map((entry) => ({ label: entry.label, title: entry.title }));' \
    '  return list.tabs.slice().reverse().map((entry) => ({ label: entry.label, title: entry.title }));'; then
    grade_break the-strip-reverses-the-order-the-list-gave 1 \
        the_strip_prints_the_entries_in_the_order_the_list_gave
else
    echo "FAIL the-strip-reverses-the-order-the-list-gave: the substitution did not apply to src/render/nav.js"
    fail=1
fi

restore_both

if [ "$fail" -eq 0 ]; then
    echo "PASS nav front-end: $graded rows pass on the control and each break moves the rows named for it"
else
    echo "FAIL nav front-end"
fi
exit "$fail"