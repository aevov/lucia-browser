#!/bin/sh
# QNS record parity, and the mutation run that shows the comparison is sensitive.
#
# qns-client re-implements the record codec, the frame codec and the BIP-340 verifier the mesh uses.
# The schemas and the fixture sets that state what each decoder must print live in the private cr8OS
# checkout under `specs/qns/` and `specs/htq/`, so this read runs on a maintainer host and not in CI:
# CI grades the crate's own tests alone. `tools/qns-parity.mjs` does the comparing; this script builds
# the probe, runs the unmutated control, then rebuilds the crate once per mutant listed in
# `tools/qns-mutate.mjs`, each with one rule broken, and requires each of those runs to report the same
# number of rows with a different answer. A mutant that leaves parity green means the instrument cannot
# see that rule, which is a defect in the instrument.
#
# Nothing is written into the repository. Every mutant is applied to a copy of `crates/qns-client`
# under a scratch directory, and that copy compiles into its own target directory so a mutated
# object file is never linked back into the control's build.
#
# Usage (from the repository root):
#   CR8OS_PATH=/path/to/cr8OS sh tools/qns-parity-local.sh
# CARGO_TARGET_DIR and TMPDIR are honoured if set. TMPDIR should point at the external drive: this run
# compiles the crate once for the control and once more for every mutant.

set -u
LC_ALL=C
export LC_ALL

CRATE=crates/qns-client
PARITY=tools/qns-parity.mjs
MUTATE=tools/qns-mutate.mjs

repo=$(pwd -P)
CR8OS_PATH=${CR8OS_PATH:-$(cd "$repo/.." && pwd)}
FIXTURE_ROOT=$CR8OS_PATH/specs/qns

for tool in node cargo grep mktemp; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done
[ -f "$PARITY" ] || { echo "FAIL $PARITY not found; run from the repository root"; exit 1; }
[ -f "$MUTATE" ] || { echo "FAIL $MUTATE not found; run from the repository root"; exit 1; }
for f in record.v1.json record.v2.json fixtures/manifest.json fixtures-v2/manifest.json \
    fixtures-signed/manifest.json; do
    [ -r "$FIXTURE_ROOT/$f" ] || { echo "FAIL cannot read $FIXTURE_ROOT/$f; set CR8OS_PATH to the cr8OS checkout"; exit 1; }
done
HTQ_ROOT=$CR8OS_PATH/specs/htq
for f in frame.v2.json fixtures/manifest.json fixtures/cases.txt; do
    [ -r "$HTQ_ROOT/$f" ] || { echo "FAIL cannot read $HTQ_ROOT/$f; set CR8OS_PATH to the cr8OS checkout"; exit 1; }
done

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-qns-parity.XXXXXX") || exit 1
# shellcheck disable=SC2064
trap 'rm -rf "$scratch"' EXIT INT TERM
if [ -z "${CARGO_TARGET_DIR:-}" ]; then
    CARGO_TARGET_DIR=$scratch/control-target
    export CARGO_TARGET_DIR
    echo "note: CARGO_TARGET_DIR was unset, so the control compiles into $CARGO_TARGET_DIR"
fi
MUTANT_TARGET=$scratch/mutant-target

echo "cr8OS checkout: $CR8OS_PATH"
echo "crate: $CRATE"

passes=0
failures=0
graded=0
ok() { echo "ok   $1"; passes=$((passes + 1)); graded=$((graded + 1)); }
bad() { echo "FAIL $1"; failures=$((failures + 1)); graded=$((graded + 1)); }

if ! cargo build -p qns-client --example record-probe --locked >"$scratch/control-build.log" 2>&1; then
    echo "FAIL the record probe did not build; last lines of the build log:"
    tail -12 "$scratch/control-build.log" | sed 's/^/       /'
    exit 1
fi
probe=$CARGO_TARGET_DIR/debug/examples/record-probe
[ -x "$probe" ] || { echo "FAIL $probe is not executable after a build that reported success"; exit 1; }

if ! node "$MUTATE" --list >"$scratch/mutants.txt" 2>"$scratch/mutants.err"; then
    echo "FAIL the mutant set could not be listed"
    sed 's/^/       /' "$scratch/mutants.err"
    exit 1
fi
mutants=$(tr ' ' '\n' <"$scratch/mutants.txt" | grep -c '[a-z]')
if [ "$mutants" -lt 5 ]; then
    echo "FAIL only $mutants mutants are defined; this script's purpose is the comparison of more than 4"
    exit 1
fi

if ! node "$PARITY" --spec "$CR8OS_PATH" --probe "$probe" >"$scratch/control.out" 2>"$scratch/control.err"; then
    echo "FAIL control: parity is not green with an unmutated crate, so nothing below it is a read"
    grep '^FAIL' "$scratch/control.out" | head -8 | sed 's/^/       /'
    sed 's/^/       /' "$scratch/control.err"
    exit 1
fi
rows=$(sed -n 's/^PASS qns parity: \([0-9][0-9]*\) rows agree$/\1/p' "$scratch/control.out")
if [ -z "$rows" ] || [ "$rows" -eq 0 ]; then
    echo "FAIL control: the parity run did not report a row count"
    tail -3 "$scratch/control.out" | sed 's/^/       /'
    exit 1
fi
ok "control: $rows rows agree with the schema generator's recorded lines"

for mutant in $(tr ' ' '\n' <"$scratch/mutants.txt"); do
    copy=$scratch/copy-$mutant
    cp -R "$CRATE" "$copy" || { bad "$mutant: the crate could not be copied"; continue; }
    cp Cargo.lock "$copy/Cargo.lock" 2>/dev/null
    if ! node "$MUTATE" --crate "$copy" --mutant "$mutant" >"$scratch/$mutant.apply" 2>&1; then
        bad "$mutant: the edit could not be applied"
        tail -2 "$scratch/$mutant.apply" | sed 's/^/       /'
        continue
    fi
    if ! CARGO_TARGET_DIR=$MUTANT_TARGET cargo build --offline --manifest-path "$copy/Cargo.toml" \
        --example record-probe >"$scratch/$mutant.build" 2>&1; then
        bad "$mutant: the mutated copy did not build, so no row was read"
        grep -m2 '^error' "$scratch/$mutant.build" | sed 's/^/       /'
        continue
    fi
    node "$PARITY" --spec "$CR8OS_PATH" --probe "$MUTANT_TARGET/debug/examples/record-probe" \
        >"$scratch/$mutant.out" 2>"$scratch/$mutant.err"
    rc=$?
    rm -rf "$copy"
    if [ "$rc" -eq 0 ]; then
        bad "$mutant: parity stayed green with the rule broken"
        continue
    fi
    if [ "$rc" -eq 2 ]; then
        bad "$mutant: the instrument aborted (rc 2) instead of reporting differing rows"
        tail -2 "$scratch/$mutant.err" | sed 's/^/       /'
        continue
    fi
    total=$(sed -n 's/^FAIL qns parity: [0-9][0-9]* of \([0-9][0-9]*\) rows differ$/\1/p' "$scratch/$mutant.out")
    differ=$(sed -n 's/^FAIL qns parity: \([0-9][0-9]*\) of .*$/\1/p' "$scratch/$mutant.out")
    if [ "$total" != "$rows" ]; then
        bad "$mutant: it graded ${total:-no rows} instead of $rows, so the row set itself changed"
        continue
    fi
    if [ -z "$differ" ] || [ "$differ" -eq 0 ]; then
        bad "$mutant: rc $rc but no differing row was named"
        continue
    fi
    ok "$mutant: $differ of $rows rows diverge ($(grep -m1 '^FAIL ' "$scratch/$mutant.out" | sed 's/^FAIL //' | cut -c1-40))"
done

expected=$((1 + mutants))
if [ "$graded" -ne "$expected" ]; then
    echo "FAIL graded $graded cell(s), expected $expected; a cell did not run"
    exit 1
fi
if [ "$failures" -eq 0 ]; then
    echo "PASS qns parity: the crate agrees with the schema generator on $rows rows, and each of the $mutants broken rules moves at least one of them"
    exit 0
fi
echo "FAIL qns parity: $failures of $graded cells failed"
exit 1
