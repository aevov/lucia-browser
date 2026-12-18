#!/bin/sh
# Acceptance row a12: does the binary add an initialization script to a document webview?
#
#   sh tools/document-webview-local.sh
#
# The read is acceptance row a12 of docs/navigation-plan.md: `src-tauri/src` must carry zero
# occurrences of `initialization_script`, the builder method tauri-2.13.1 exposes at
# src/webview/mod.rs:1043. A script injected into a window that shows a document the mesh served
# would run with the same reach the app page has, so the grade for bytes the app page never read
# could be carried back into it — and row a12 refuses that, because section 7 of the plan records
# the status row printing no trust state for that reason.
#
# A count of zero on its own is not a grade: a pattern that matches nothing anywhere reports a pass
# it did not read. One variable `PATTERN` serves all three reads below, and two controls make the
# zero decidable. Neither control is an assertion; both are reads.
#
#   - `the-grep-fires-on-the-injected-script` copies `src-tauri/src` under a scratch directory and
#     appends a call to `$PATTERN` on the one builder chain the tree holds, in `create_tab`, which
#     opens a typed address in a window the binary does not hold yet. The copy is not compiled and
#     nothing in the repository is written: the read is that the grep counts the edit this row
#     refuses, so a pattern that matched nothing would report the same zero it reports today.
#   - `the-pattern-matches-the-identifier-tauri-names` reads the tauri version
#     `src-tauri/Cargo.lock` pins, finds that crate's source in the cargo registry, and requires
#     `pub fn $PATTERN(` to be declared there. This is what ties the read above to tauri's spelling
#     rather than to this script's: a pattern mistyped as `initialisation_script` still reads 0 over
#     `src-tauri/src` and still fires on the injected copy, because the injected copy carries the
#     same mistyped string, and only this row can see that the identifier the plan cites is not the
#     one being counted. When the registry holds no copy of the pinned version the row reports the
#     path it could not read rather than passing: an unread control is a gap in the grade, not a
#     pass.
#
# Nothing here compiles, so no webkit development headers are needed and this script runs on a
# machine that has never built the bundle. The registry read needs the crate source the lock pins,
# which is present after any `cargo build` in `src-tauri` or any `cargo fetch` of the workspace;
# CARGO_HOME is honoured.
#
# TMPDIR is honoured and should point at the drive when `/` is the constraint: the scratch copy is
# small, and this script reads no external target directory.

set -u
LC_ALL=C
export LC_ALL

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

for tool in mktemp cp grep sed find awk wc sort head mv; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done

for path in src-tauri/src src-tauri/Cargo.lock; do
    [ -e "$REPO/$path" ] || { echo "FAIL $REPO/$path is not in the tree, so this gate would grade nothing"; exit 1; }
done

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-document-webview.XXXXXX") || {
    echo "FAIL cannot create a scratch directory"
    exit 1
}
trap 'rm -rf "$scratch"' EXIT INT TERM

fail=0

# The identifier one spelling serves. tauri-2.13.1/src/webview/mod.rs:1043 is the declaration this
# script counts against; `PATTERN` is the string the three reads below use, so no read can drift
# from another.
PATTERN=initialization_script

# The read the row names. Counted over the directory rather than over a glob of `*.rs`, so a source
# file added under `src-tauri/src` later is counted without this script changing.
binary_hits=$(grep -REwn "$PATTERN" "$REPO/src-tauri/src" 2>/dev/null | wc -l)
if [ "$binary_hits" = "0" ]; then
    echo "ok   the-binary-adds-no-initialization-script: 0 matching lines over src-tauri/src"
else
    echo "FAIL the-binary-adds-no-initialization-script: $binary_hits matching lines over src-tauri/src"
    grep -REwn "$PATTERN" "$REPO/src-tauri/src" | sed 's/^/       /'
    fail=1
fi

# Control A — the edit the row refuses. The anchor is the `.title` call in `create_tab`'s builder
# chain, the one place the tree builds a window for a document it did not author.
planted="$scratch/planted"
mkdir -p "$planted" || {
    echo "FAIL cannot lay out $scratch"
    exit 1
}
cp -R "$REPO/src-tauri/src" "$planted/src" || {
    echo "FAIL cannot copy src-tauri/src into $scratch"
    exit 1
}
edit_failed=0
# The sed script is built by concatenation rather than one double-quoted string, because the `a`
# command needs a literal newline and a backslash before `$`, `(` and `.` that double quotes would
# consume.
sed_script='/^        \.title(address\.clone())$/a\
        .'"$PATTERN"'("window.__luciaBridge = 1")'
for file in "$planted"/src/*.rs; do
    [ -f "$file" ] || continue
    if ! sed "$sed_script" "$file" >"$file.edit"; then
        echo "FAIL the-grep-fires-on-the-injected-script: sed could not read $file"
        edit_failed=1
        continue
    fi
    mv "$file.edit" "$file" || {
        echo "FAIL the-grep-fires-on-the-injected-script: cannot replace $file"
        edit_failed=1
    }
done
if [ "$edit_failed" != "0" ]; then
    fail=1
else
    planted_hits=$(grep -REwn "$PATTERN" "$planted/src" | wc -l)
    if [ "$planted_hits" -ge "1" ]; then
        echo "ok   the-grep-fires-on-the-injected-script: $planted_hits matching lines after the injected script, $binary_hits before it"
    else
        echo "FAIL the-grep-fires-on-the-injected-script: the copied tree carries the injected script and the grep reads $planted_hits matching lines, so the row above grades a pattern that matches nothing"
        fail=1
    fi
fi

# Control B — the spelling is tauri's, not this script's. Read from the crate the lock pins.
tauri_version=$(awk '/^name = "tauri"$/ {
    getline
    if ($0 ~ /^version = /) { gsub(/"/, "", $3); print $3 }
}' "$REPO/src-tauri/Cargo.lock" 2>/dev/null | sort | head -1)
if [ -z "$tauri_version" ]; then
    echo "FAIL the-pattern-matches-the-identifier-tauri-names: src-tauri/Cargo.lock names no package \"tauri\", so the identifier is not readable from a pinned source"
    fail=1
else
    registry="${CARGO_HOME:-$HOME/.cargo}/registry/src"
    webview_mod=$(find "$registry" -maxdepth 5 -path "*/tauri-$tauri_version/src/webview/mod.rs" -print 2>/dev/null | sort | head -1)
    if [ -z "$webview_mod" ]; then
        echo "FAIL the-pattern-matches-the-identifier-tauri-names: the lock pins tauri $tauri_version and no source for it is under $registry, so the identifier is not readable from a pinned source"
        fail=1
    else
        # Basic grep, so the `(` is the literal character and not a group opener.
        api=$(grep -n "pub fn ${PATTERN}(" "$webview_mod" | head -1)
        if [ -z "$api" ]; then
            echo "FAIL the-pattern-matches-the-identifier-tauri-names: $webview_mod declares no \`pub fn ${PATTERN}(\`, so the pattern this gate counts is not the identifier tauri $tauri_version exposes"
            fail=1
        else
            echo "ok   the-pattern-matches-the-identifier-tauri-names: tauri $tauri_version declares it at ${webview_mod##*/tauri-$tauri_version/}:${api%%:*}"
        fi
    fi
fi

if [ "$fail" = "0" ]; then
    echo "PASS document webview: 3 rows over src-tauri/src and the cargo registry copy of the pinned tauri"
    exit 0
fi
echo "FAIL document webview: row a12 did not read green"
exit 1