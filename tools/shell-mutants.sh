#!/bin/sh
# Mutation rows for the browser shell's acceptance criteria.
#
# docs/browser-shell-plan.md section 5 names seven rows a1 to a7. Three of them are
# rules about what the code refuses to do — a1 the cursor advances, a2 a coordinate
# outside the extent is refused rather than moved, a7 the round trip keeps every
# field — and a test that only ever passes proves nothing about a refusal. This
# script breaks each rule in a scratch copy of the repository, runs
# `cargo test -p browser-shell` there, and requires the named rows to fail and to be
# the only rows that fail. A mutant that leaves the suite green means the row cannot
# see that rule, which is a defect in the row and not in the mutant.
#
# Nothing is written into the repository. The whole workspace is copied once under a
# scratch directory, every mutant is applied to that copy, and the copy's `shell/src`
# is restored from a digest read of the real one before the next mutant.
#
# This script does not honour an external CARGO_TARGET_DIR, and that is deliberate.
# Measured 2026-12-15: pointed at a target directory a previous run had left behind,
# the control run of the next invocation linked the previous run's last mutant and
# reported three failing rows on an unmutated copy. A target directory that outlives
# one run is a lever on what the control grades, so every invocation builds into its
# own directory under the scratch root. Within one run the four invocations share it,
# which is safe because the engine's dependencies are then compiled once and only
# `browser-shell` rebuilds per mutant.
#
# Usage (from the repository root):
#   sh tools/shell-mutants.sh
# TMPDIR is honoured and should point at the external drive: the tests write their
# QuantumFS directories there, and the scratch root and its target directory sit
# under it.

set -u
LC_ALL=C
export LC_ALL

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
SHELL_SRC="$REPO/shell/src"
EXPECTED_TESTS=9

for tool in cargo node mktemp cp tar sha256sum; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done
[ -d "$SHELL_SRC" ] || { echo "FAIL $SHELL_SRC not found; run from the repository root"; exit 1; }

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-shell-mutants.XXXXXX") || {
    echo "FAIL cannot create a scratch directory"
    exit 1
}
trap 'rm -rf "$scratch"' EXIT INT TERM

work="$scratch/work"
pristine="$scratch/pristine"
target="$scratch/target"
mkdir -p "$work" "$pristine" "$target" || { echo "FAIL cannot lay out $scratch"; exit 1; }

(cd "$REPO" && tar -cf - --exclude=./.git --exclude=./target --exclude=./node_modules .) |
    (cd "$work" && tar -xf -) || { echo "FAIL cannot copy the workspace into $work"; exit 1; }
cp -a "$SHELL_SRC/." "$pristine/" || { echo "FAIL cannot read $SHELL_SRC"; exit 1; }

fail=0

# restore_pristine — put the copy's shell sources back to the real tree's bytes and
# prove it by digest. A restore that drifted would make the next mutant's row
# unattributable, so this refuses rather than continuing.
restore_pristine() {
    cp -a "$pristine/." "$work/shell/src/" || return 1
    for f in lib.rs layout.rs session.rs; do
        a=$(sha256sum "$SHELL_SRC/$f" | cut -d' ' -f1)
        b=$(sha256sum "$work/shell/src/$f" | cut -d' ' -f1)
        if [ "$a" != "$b" ]; then
            echo "FAIL restore drifted on shell/src/$f"
            return 1
        fi
    done
    return 0
}

# run_suite <label> — run the copy's shell tests, writing the output to a file named
# for the label so a row can be read back after the run.
run_suite() {
    ( cd "$work" && CARGO_TARGET_DIR="$target" TMPDIR="${TMPDIR:-/tmp}" \
        cargo test -p browser-shell --locked ) >"$scratch/$1.out" 2>&1
}

# apply_mutant <file> <from> <to> — an exact substitution that must match once. A
# pattern matching zero or several times is a defect here, because the row it names
# would then grade nothing and the run would still be reported.
apply_mutant() {
    FILE="$work/shell/src/$1" FROM="$2" TO="$3" node -e '
        const fs = require("fs");
        const path = process.env.FILE;
        const src = fs.readFileSync(path, "utf8");
        const from = process.env.FROM;
        const to = process.env.TO;
        const hits = src.split(from).length - 1;
        if (hits !== 1) {
            console.error("the pattern matched " + hits + " times, it must match exactly one");
            process.exit(1);
        }
        fs.writeFileSync(path, src.replace(from, to));
    '
}

# grade_mutant <label> <expected-failures> <row>... — the run must exit non-zero,
# every named row must report FAILED, and no other row may fail.
grade_mutant() {
    label=$1
    expected=$2
    shift 2
    row_fail=0
    for row in "$@"; do
        if ! grep -qF "test $row ... FAILED" "$scratch/$label.out"; then
            echo "FAIL $label: $row did not fail, so the row cannot see the rule"
            row_fail=1
        fi
    done
    moved=$(sed -n 's/^test result: FAILED\. [0-9][0-9]* passed; \([0-9][0-9]*\) failed.*/\1/p' \
        "$scratch/$label.out" | head -1)
    if [ -z "$moved" ]; then
        echo "FAIL $label: the run reported no failed rows, so the mutant did not compile or did not run"
        tail -6 "$scratch/$label.out" | sed 's/^/       /'
        row_fail=1
    elif [ "$moved" != "$expected" ]; then
        echo "FAIL $label: $moved rows failed and $expected were named"
        row_fail=1
    fi
    if [ "$row_fail" -eq 0 ]; then
        echo "ok   $label: $moved rows fail, each named"
    else
        fail=1
    fi
}

echo "control: the unmutated copy at $work"
if ! restore_pristine; then
    exit 1
fi
if ! run_suite control; then
    echo "FAIL control: the suite is not green with an unmutated copy, so nothing below it is a read"
    tail -12 "$scratch/control.out" | sed 's/^/       /'
    exit 1
fi
control_tests=$(sed -n 's/^test result: ok\. \([0-9][0-9]*\) passed.*/\1/p' "$scratch/control.out" | head -1)
if [ "$control_tests" != "$EXPECTED_TESTS" ]; then
    echo "FAIL control: read $control_tests passing tests, expected $EXPECTED_TESTS"
    exit 1
fi
echo "ok   control: $control_tests of $control_tests tests pass"

# a2 — the refusal. Clamping a coordinate onto the extent turns a refusal into a
# silent move, which is the edit the plan names as the one that breaks a2.
clamp_from=$(cat <<'FROM'
    if (-EXTENT..=EXTENT).contains(&value) {
        Ok(value)
    } else {
        Err(LayoutError::Coordinate { field, value })
    }
FROM
)
clamp_to=$(cat <<'TO'
    let _ = field;
    Ok(value.clamp(-EXTENT, EXTENT))
TO
)
if restore_pristine && apply_mutant layout.rs "$clamp_from" "$clamp_to"; then
    if run_suite clamp-coordinate; then
        echo "FAIL clamp-coordinate: the suite is green with a coordinate clamped onto the extent"
        tail -6 "$scratch/clamp-coordinate.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant clamp-coordinate 2 \
            layout::tests::an_out_of_range_coordinate_is_refused_and_not_moved \
            layout::tests::a_y_beyond_the_extent_is_refused_too
    fi
else
    echo "FAIL clamp-coordinate: the substitution did not apply to shell/src/layout.rs"
    fail=1
fi

# a1 — the cursor. Reading the whole queue without advancing the cursor makes the
# second read repeat the cards the first run drew.
cursor_from=$(cat <<'FROM'
        let drawn = queue[*cursor..].to_vec();
        *cursor = queue.len();
        drawn
FROM
)
cursor_to=$(cat <<'TO'
        let _ = cursor;
        queue.to_vec()
TO
)
if restore_pristine && apply_mutant session.rs "$cursor_from" "$cursor_to"; then
    if run_suite cursor-does-not-advance; then
        echo "FAIL cursor-does-not-advance: the suite is green with a cursor that never advances"
        tail -6 "$scratch/cursor-does-not-advance.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant cursor-does-not-advance 2 \
            session::tests::three_drawn_cards_arrive_once_through_the_cursor \
            session::tests::a_second_run_appends_to_the_first_rather_than_replacing_it
    fi
else
    echo "FAIL cursor-does-not-advance: the substitution did not apply to shell/src/session.rs"
    fail=1
fi

# a7 — the per-field scan. A placement that carries no colour is the edit that makes
# the round-trip row read short. It also removes the call that grades a colour
# channel, so the channel-refusal row fails with it and the engine row that unwraps
# the colour fails too: one edit, three rows, all named here.
colour_from='            color: Some(checked_color(*color)?),'
colour_to='            color: None,'
if restore_pristine && apply_mutant layout.rs "$colour_from" "$colour_to"; then
    if run_suite placement-drops-colour; then
        echo "FAIL placement-drops-colour: the suite is green with a placement that carries no colour"
        tail -6 "$scratch/placement-drops-colour.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant placement-drops-colour 3 \
            layout::tests::the_layout_a_session_drew_round_trips_and_loses_no_field \
            layout::tests::every_op_the_engine_emits_places_inside_the_extent \
            layout::tests::a_colour_channel_outside_the_unit_range_is_refused
    fi
else
    echo "FAIL placement-drops-colour: the substitution did not apply to shell/src/layout.rs"
    fail=1
fi

if [ "$fail" -eq 0 ]; then
    echo "PASS shell mutants: the control passes $EXPECTED_TESTS tests and each mutant moves exactly the rows named"
else
    echo "FAIL shell mutants"
fi
exit "$fail"