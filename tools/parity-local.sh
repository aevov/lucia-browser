#!/bin/sh
# Local-only parity read for the COD coordinate.
#
# cod-client re-implements the mesh's rendezvous coordinate in Rust, and the
# JavaScript original lives in the private cr8OS checkout (aevov-network/api/
# cod-conductors.js). Two ports of one address function drift silently, so this
# script runs both over the same synthetic vector file and diffs the rows.
#
# It is deliberately absent from .github/workflows/ci.yml: the module it imports
# is not published, so the read belongs on a maintainer host that has the
# checkout. CI grades the Rust side alone.
#
# Nothing is written into the repository. Compilation goes to CARGO_TARGET_DIR,
# defaulted below to a scratch directory rather than ./target, and every mutant is
# applied to an in-memory copy of the module.
#
# Usage (from the repository root):
#   CR8OS_PATH=/path/to/cr8OS sh tools/parity-local.sh
# CARGO_TARGET_DIR and TMPDIR are honoured if set.

set -u
LC_ALL=C
export LC_ALL

VECTORS=crates/cod-client/testdata/coordinate-vectors.json
JS_SIDE=tools/parity-js.mjs
ROWS_EXPECTED=7
MUTANTS='slot-last sort-ascending degraded-by-cip weight-ignored fnv-basis-off-by-one'

repo=$(pwd -P)
CR8OS_PATH=${CR8OS_PATH:-$(cd "$repo/.." && pwd)}
MODULE=$CR8OS_PATH/aevov-network/api/cod-conductors.js

for tool in node cargo diff grep; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done
[ -f "$VECTORS" ] || { echo "FAIL $VECTORS not found; run from the repository root"; exit 1; }
[ -f "$JS_SIDE" ] || { echo "FAIL $JS_SIDE not found; run from the repository root"; exit 1; }
[ -r "$MODULE" ] || { echo "FAIL cannot read $MODULE; set CR8OS_PATH to the cr8OS checkout"; exit 1; }

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-parity.XXXXXX") || exit 1
trap 'rm -rf "$scratch"' EXIT INT TERM
if [ -z "${CARGO_TARGET_DIR:-}" ]; then
    CARGO_TARGET_DIR=$scratch/cargo-target
    export CARGO_TARGET_DIR
    echo "note: CARGO_TARGET_DIR was unset, so this run compiles into $CARGO_TARGET_DIR"
fi

echo "cr8OS checkout: $CR8OS_PATH"
echo "vectors: $VECTORS"

passes=0
failures=0
graded=0

ok() {
    echo "ok   $1"
    passes=$((passes + 1))
    graded=$((graded + 1))
}
bad() {
    echo "FAIL $1"
    failures=$((failures + 1))
    graded=$((graded + 1))
}

cargo build -p cod-client --example coordinate-probe --locked >/dev/null 2>&1
probe=$CARGO_TARGET_DIR/debug/examples/coordinate-probe
if [ ! -x "$probe" ]; then
    echo "FAIL the coordinate probe did not build; rerun with the build output visible:"
    cargo build -p cod-client --example coordinate-probe --locked
    exit 1
fi

if ! "$probe" "$VECTORS" >"$scratch/rust.tsv" 2>"$scratch/rust.err"; then
    echo "FAIL the coordinate probe exited non-zero"
    sed 's/^/       /' "$scratch/rust.err"
    exit 1
fi
if ! node "$JS_SIDE" --module "$MODULE" --vectors "$VECTORS" >"$scratch/js.tsv" 2>"$scratch/js.err"; then
    echo "FAIL the JavaScript side exited non-zero"
    sed 's/^/       /' "$scratch/js.err"
    exit 1
fi

rust_lines=$(wc -l <"$scratch/rust.tsv" | tr -d ' ')
js_lines=$(wc -l <"$scratch/js.tsv" | tr -d ' ')
if [ "$rust_lines" -eq 0 ] || [ "$rust_lines" != "$js_lines" ]; then
    bad "baseline: row counts differ (rust $rust_lines, js $js_lines)"
elif diff -u "$scratch/rust.tsv" "$scratch/js.tsv" >"$scratch/baseline.diff"; then
    ok "baseline: $rust_lines rows agree on coordinate, fnv1a, hrw, owner order and slot counts"
else
    bad "baseline: $(grep -c '^-[^-]' "$scratch/baseline.diff") row(s) differ, first ones:"
    grep '^[+-][^+-]' "$scratch/baseline.diff" | head -6 | sed 's/^/       /'
fi

for mutant in $MUTANTS; do
    if ! node "$JS_SIDE" --module "$MODULE" --vectors "$VECTORS" \
        --mutant "$mutant" >"$scratch/js-$mutant.tsv" 2>"$scratch/js-$mutant.err"; then
        bad "$mutant: the mutant could not be applied"
        sed 's/^/       /' "$scratch/js-$mutant.err"
        continue
    fi
    if diff -q "$scratch/rust.tsv" "$scratch/js-$mutant.tsv" >/dev/null 2>&1; then
        bad "$mutant: parity stayed green with the mesh side broken"
        continue
    fi
    differing=$(diff "$scratch/rust.tsv" "$scratch/js-$mutant.tsv" | grep -c '^[<>]')
    if [ "$differing" -eq 0 ]; then
        bad "$mutant: diff reported a change but named no row"
        continue
    fi
    ok "$mutant: $differing row(s) diverge"
done

# The vector rows are synthetic, so nothing this script prints may carry a
# production conductor identity. Counted, never quoted: a leak check that echoes
# what it found puts the identity in the log.
node -e '
const { readFileSync, writeFileSync } = require("node:fs");
const src = readFileSync(process.argv[1], "utf8");
const ids = new Set();
for (const field of ["cip", "domain", "vercel", "internalCip", "qpid", "name"]) {
    for (const m of src.matchAll(new RegExp(field + ": *\\x27([^\\x27]+)\\x27", "g"))) ids.add(m[1]);
}
writeFileSync(process.argv[2], [...ids].join("\n") + "\n");
' "$MODULE" "$scratch/identities.txt" 2>"$scratch/identities.err" || {
    bad "identity sweep: the module's row fields could not be harvested"
    sed 's/^/       /' "$scratch/identities.err"
}
if [ -f "$scratch/identities.txt" ]; then
    identity_rows=$(grep -c -F -f "$scratch/identities.txt" "$scratch/rust.tsv" "$scratch/js.tsv" |
        awk -F: '{ s += $2 } END { print s + 0 }')
    harvested=$(wc -l <"$scratch/identities.txt" | tr -d ' ')
    if [ "$harvested" -eq 0 ]; then
        bad "identity sweep: 0 row fields harvested, so the check graded nothing"
    elif [ "$identity_rows" -ne 0 ]; then
        bad "identity sweep: $identity_rows printed row(s) contain a production identity"
    else
        ok "identity sweep: $harvested production row fields harvested, 0 of them printed"
    fi
fi

if [ "$graded" -ne "$ROWS_EXPECTED" ]; then
    echo "FAIL graded $graded row(s), expected $ROWS_EXPECTED; a row did not run"
    exit 1
fi
if [ "$failures" -eq 0 ]; then
    echo "PASS cod parity: the Rust port and the mesh module agree, and each broken rule moves a row"
    exit 0
fi
echo "FAIL cod parity: $failures of $graded rows failed"
exit 1
