#!/bin/sh
# Acceptance row a11: is the tab list one value, and does the front-end read it?
#
#   sh tools/tab-list-local.sh
#
# The graded chain is three links long. `cargo run -p browser-shell --example tabs_json` writes the
# JSON `browser_shell::tab_list` produced over a list of windows; the pairs on that command's own
# line are the windows the caller asked for; `tools/tab-list-test.mjs` compares the two and prints
# one row per property. This script runs the chain on an unedited copy, then breaks the encoder in
# three places and requires the rows named for each break to fail and no others to. A row that stays
# green while its own input is wrong grades nothing, so the run reports the number of rows it moved
# as well as the number it passed.
#
# The three breaks are:
#
#   - `the-encoder-drops-a-window` removes one entry after the sort. This is the edit acceptance
#     row a11 names: a window the binary holds and the list does not carry, so the strip shows fewer
#     tabs than the binary holds and a close command targets a label the strip never printed.
#   - `the-encoder-emits-the-order-it-was-given` removes the sort. The order a `HashMap` yields is
#     not a rule anything states, so a strip that printed it would move a tab when an unrelated one
#     closed.
#   - `renames-a-serialised-field` puts a `#[serde(rename)]` on one field. This is the Rust half of
#     the boundary: a front-end reading `title` against a binary writing `name` fails here rather
#     than in a release.
#
# A fourth read is not an encoder edit: `the-binary-returns-the-crate-s-list` greps `src-tauri/src`
# for `browser_shell::tab_list`, which is what makes the text graded here the text `list_tabs`
# returns rather than a second value some other place wrote.
#
# Nothing is written into the repository. The workspace is copied once under a scratch directory and
# every edit is applied there. This script does not honour an external CARGO_TARGET_DIR, for the
# reason recorded in the header of tools/shell-mutants.sh: a target directory that outlives one run
# is a lever on what the control grades.
#
# TMPDIR is honoured and should point at the external drive: the scratch workspace and the example's
# target directory both live under it.

set -u
LC_ALL=C
export LC_ALL

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

for tool in cargo node mktemp cp tar grep sed; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done

for path in shell/src/tabs.rs shell/examples/tabs_json.rs tools/tab-list-test.mjs src-tauri/src; do
    [ -e "$REPO/$path" ] || { echo "FAIL $REPO/$path is not in the tree, so this gate would grade nothing"; exit 1; }
done

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-tab-list.XXXXXX") || {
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
cp -a "$work/shell/src/tabs.rs" "$pristine/tabs.rs" || { echo "FAIL cannot read the tab module"; exit 1; }

# The windows the emit is asked for. The order is one no map produces and no sort produces either,
# so a list that printed its input reads out of order and a list that dropped one reads a count the
# command line disagrees with.
W1='zulu=Zulu station'
W2='main=Lucia'
W3='alpha=Alpha station'

fail=0

# record_rows <file> — the FAIL lines one run printed, one name per line.
record_rows() {
    sed -n 's/^FAIL \([a-z0-9_-]*\).*/\1/p' "$1"
}

# run_test <label> <json> — grade one emitted list, keeping its output in a file named for the
# label. The pairs the test reads as expected are the pairs the emit was asked for.
run_test() {
    ( cd "$REPO" && node tools/tab-list-test.mjs "$2" "$W1" "$W2" "$W3" ) >"$scratch/$1.out" 2>&1
}

# check_rows <label> <expected-count> <row>... — the run must print a FAIL line for every named
# row, and for no other row.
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

restore_tabs() {
    cp -a "$pristine/tabs.rs" "$work/shell/src/tabs.rs"
}

emit_list() {
    ( cd "$work" && CARGO_TARGET_DIR="$target" TMPDIR="${TMPDIR:-/tmp}" \
        cargo run -q --example tabs_json --locked -- "$W1" "$W2" "$W3" ) \
        >"$scratch/$1.json" 2>"$scratch/$1.err"
}

echo "scratch: $scratch"

# Cell 1 — the binary returns the crate's list rather than a value of its own.
binary_calls=$(grep -REwn 'browser_shell::tab_list' "$REPO"/src-tauri/src/*.rs | wc -l)
if [ "$binary_calls" -ge 1 ]; then
    echo "ok   the-binary-returns-the-crate-s-list: $binary_calls matching lines in src-tauri/src"
else
    echo "FAIL the-binary-returns-the-crate-s-list: 0 matching lines in src-tauri/src, so the graded text is not the text list_tabs returns"
    fail=1
fi

# Cell 2 — the control. Build the example, emit the list, and require every row green.
echo "control: building the example in $work"
if ! emit_list control; then
    echo "FAIL control: the example did not run"
    tail -8 "$scratch/control.err" | sed 's/^/       /'
    exit 1
fi
run_test control "$scratch/control.json"
control_rc=$?
record_rows "$scratch/control.out" >"$scratch/control.rows"
graded=$(grep -cE '^(ok|FAIL) ' "$scratch/control.out")
if [ "$control_rc" != "0" ] || [ "$graded" = "0" ]; then
    echo "FAIL control: the unedited encoder does not pass the rows"
    sed -n '1,20p' "$scratch/control.out" | sed 's/^/       /'
    exit 1
fi
echo "ok   control: $graded rows pass on the unedited encoder"
sed -n 's/^ok   \(.*\)/       row \1/p' "$scratch/control.out"

# Cell 3 — a window the binary holds and the list does not carry.
restore_tabs
if apply_edit "$work/shell/src/tabs.rs" \
    '    let mut ordered = tabs.to_vec();' \
    '    let mut ordered = tabs.to_vec();
    ordered.pop();'; then
    if ! emit_list the-encoder-drops-a-window; then
        echo "FAIL the-encoder-drops-a-window: the edited crate did not build"
        tail -8 "$scratch/the-encoder-drops-a-window.err" | sed 's/^/       /'
        fail=1
    else
        run_test the-encoder-drops-a-window "$scratch/the-encoder-drops-a-window.json"
        record_rows "$scratch/the-encoder-drops-a-window.out" >"$scratch/the-encoder-drops-a-window.rows"
        check_rows the-encoder-drops-a-window 1 one_entry_per_window_the_caller_asked_for
    fi
else
    echo "FAIL the-encoder-drops-a-window: the substitution did not apply to shell/src/tabs.rs"
    fail=1
fi

# Cell 4 — the order the map happened to yield.
restore_tabs
if apply_edit "$work/shell/src/tabs.rs" \
    '    ordered.sort_by(|left, right| left.label.cmp(&right.label));' \
    ''; then
    if ! emit_list the-encoder-emits-the-order-it-was-given; then
        echo "FAIL the-encoder-emits-the-order-it-was-given: the edited crate did not build"
        tail -8 "$scratch/the-encoder-emits-the-order-it-was-given.err" | sed 's/^/       /'
        fail=1
    else
        run_test the-encoder-emits-the-order-it-was-given "$scratch/the-encoder-emits-the-order-it-was-given.json"
        record_rows "$scratch/the-encoder-emits-the-order-it-was-given.out" >"$scratch/the-encoder-emits-the-order-it-was-given.rows"
        check_rows the-encoder-emits-the-order-it-was-given 1 the_list_is_in_label_order
    fi
else
    echo "FAIL the-encoder-emits-the-order-it-was-given: the substitution did not apply to shell/src/tabs.rs"
    fail=1
fi

# Cell 5 — the Rust half of the boundary: one serialised name changes and the front-end's name does
# not follow it.
restore_tabs
if apply_edit "$work/shell/src/tabs.rs" \
    '    pub title: String,' \
    '    #[serde(rename = "name")]
    pub title: String,'; then
    if ! emit_list renames-a-serialised-field; then
        echo "FAIL renames-a-serialised-field: the edited crate did not build"
        tail -8 "$scratch/renames-a-serialised-field.err" | sed 's/^/       /'
        fail=1
    else
        run_test renames-a-serialised-field "$scratch/renames-a-serialised-field.json"
        record_rows "$scratch/renames-a-serialised-field.out" >"$scratch/renames-a-serialised-field.rows"
        check_rows renames-a-serialised-field 1 each_entry_carries_the_two_names_the_strip_reads
    fi
else
    echo "FAIL renames-a-serialised-field: the substitution did not apply to shell/src/tabs.rs"
    fail=1
fi

restore_tabs

if [ "$fail" -eq 0 ]; then
    echo "PASS tab list: $graded rows pass on the control and each break moves the rows named for it"
else
    echo "FAIL tab list"
fi
exit "$fail"