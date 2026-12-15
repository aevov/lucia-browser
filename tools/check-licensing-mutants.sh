#!/bin/sh
# Mutant harness for tools/check-licensing.sh.
#
# The licensing gate asserts a property of the tree. This script grades the gate
# itself: it copies the licensing inputs to a scratch directory, breaks one rule
# per row, and requires the gate to report that exact rule. A gate row that comes
# back green while its subject is broken means the gate cannot see the defect, so
# this script exits non-zero when that happens.
#
# Nothing under the repository working tree is modified: every mutation is
# applied to a fresh copy. Run it from the repository root.

set -u
LC_ALL=C
export LC_ALL

GATE=tools/check-licensing.sh

[ -f "$GATE" ] || { echo "FAIL $GATE not found; run from the repository root"; exit 1; }
[ -d crates ] || { echo "FAIL crates/ not found; run from the repository root"; exit 1; }

snap=$(mktemp -d "${TMPDIR:-/tmp}/lucia-licensing-snap.XXXXXX") || exit 1
work=$(mktemp -d "${TMPDIR:-/tmp}/lucia-licensing-work.XXXXXX") || exit 1
trap 'rm -rf "$snap" "$work"' EXIT INT TERM

# Copy only what the gate reads. A target/ or node_modules/ tree would make the
# copy slow and would add manifests the gate deliberately skips.
mkdir -p "$snap/tools"
cp -a crates "$snap/" || exit 1
cp -a "$GATE" "$snap/tools/" || exit 1
copied=0
for manifest in ./*.toml; do
    [ -f "$manifest" ] || continue
    cp -a "$manifest" "$snap/" && copied=$((copied + 1))
done

# The subject of each mutation, derived from the tree so the rows survive a crate
# being added or renamed.
subject=$(ls -d crates/*/Cargo.toml | head -1)
[ -n "$subject" ] || { echo "FAIL no crate manifest to mutate"; exit 1; }
subject_dir=$(dirname "$subject")
subject_src="$subject_dir/src/lib.rs"
[ -f "$subject_src" ] || { echo "FAIL $subject_src missing; a crate needs src to be graded"; exit 1; }
[ -f "$subject_dir/LICENSE" ] || { echo "FAIL $subject_dir/LICENSE missing; two rows cannot run"; exit 1; }
# The gate scans src, examples and tests. A header row for each tree it can reach
# keeps an added directory from going ungraded.
subject_example=$(find crates/*/examples -name '*.rs' 2>/dev/null | sort | head -1)
rows=6
[ -n "$subject_example" ] && rows=$((rows + 1))
echo "subject crate: $subject_dir (source $subject_src, example ${subject_example:-none}, root manifests copied: $copied)"

passes=0
failures=0

reset_scratch() {
    rm -rf "${work:?}"/*
    cp -a "$snap"/. "$work"/
}

# rewrite FILE EXPR  — portably apply a sed expression to a scratch file
rewrite() {
    target=$1
    expr=$2
    sed "$expr" "$target" > "$snap/rewrite.tmp" && mv "$snap/rewrite.tmp" "$target"
}

run_row() {
    name=$1
    marker=$2
    apply=$3
    reset_scratch
    out="$snap/$name.out"
    if ! ( cd "$work" && eval "$apply" ); then
        echo "FAIL $name: the mutation itself did not apply"
        failures=$((failures + 1))
        return
    fi
    ( cd "$work" && sh "$GATE" ) >"$out" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "FAIL $name: the gate exited 0 with $name broken"
        failures=$((failures + 1))
        return
    fi
    if ! grep -Fq -- "$marker" "$out"; then
        echo "FAIL $name: the gate exited $rc but never named the rule ('$marker')"
        sed 's/^/       /' "$out"
        failures=$((failures + 1))
        return
    fi
    echo "ok   $name: rc=$rc, reported $(grep -F -m1 -- "$marker" "$out" | sed 's/^ *//')"
    passes=$((passes + 1))
}

run_row manifest-license-removed \
    'manifest-has-no-license' \
    "rewrite '$subject' 's/^license *= *\"GPL-3.0-only\"/# license line removed by mutant/'"

run_row license-text-modified \
    'license-text-digest-mismatch' \
    "printf '\nnot the canonical text\n' >> '$subject_dir/LICENSE'"

run_row license-file-deleted \
    'no-license-file' \
    "rm '$subject_dir/LICENSE'"

run_row spdx-header-stripped \
    'missing-spdx-header' \
    "rewrite '$subject_src' '1,2d'"

if [ -n "$subject_example" ]; then
    run_row example-spdx-header-stripped \
        'missing-spdx-header' \
        "rewrite '$subject_example' '1,2d'"
fi

run_row gpl-outside-crates \
    'outside crates' \
    "mkdir -p shell && printf '[package]\nname = \"shell\"\nlicense = \"GPL-3.0-only\"\n' > shell/Cargo.toml"

# Control row: the unmutated copy must pass, so the five rows above cannot be
# passing because the scratch copy is unusable.
reset_scratch
( cd "$work" && sh "$GATE" ) >"$snap/baseline.out" 2>&1
baseline_rc=$?
if [ "$baseline_rc" -eq 0 ] && grep -Fq 'PASS license boundary' "$snap/baseline.out"; then
    echo "ok   baseline: the unmutated copy exits 0"
    passes=$((passes + 1))
else
    echo "FAIL baseline: the unmutated copy exited $baseline_rc"
    sed 's/^/       /' "$snap/baseline.out"
    failures=$((failures + 1))
fi

total=$((passes + failures))
if [ "$total" -ne "$rows" ]; then
    echo "FAIL graded $total row(s), expected $rows; a row did not run"
    exit 1
fi
if [ "$failures" -eq 0 ]; then
    echo "PASS licensing gate names each rule it claims ($total/$total rows)"
    exit 0
fi
echo "FAIL $failures of $total rows did not report the broken rule"
exit 1
