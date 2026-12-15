#!/bin/sh
# License boundary check for the Lucia repository.
#
# The rule (LICENSE, README, CONTRIBUTING): everything under crates/ is the
# orchestration engine and is GPL-3.0-only; the browser shell that lives outside
# crates/ is MIT. This script grades both halves: each crate names GPL-3.0-only
# in its manifest, ships the canonical license text, and carries the SPDX header
# in every source; and no manifest outside crates/ claims a GPL license.
#
# It prints one row per crate plus the boundary row, and exits non-zero if any
# row fails. tools/check-licensing-mutants.sh grades this script by breaking
# each rule in a scratch copy and requiring the matching row.

set -u
LC_ALL=C
export LC_ALL

CRATES_DIR=crates
EXPECTED_SPDX='// SPDX-License-Identifier: GPL-3.0-only'
# sha256 of the canonical GNU GPL version 3 text.
EXPECTED_DIGEST=3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986

fail=0
checked=0

if [ ! -d "$CRATES_DIR" ]; then
    echo "FAIL no $CRATES_DIR directory in $(pwd)"
    exit 1
fi

for manifest in "$CRATES_DIR"/*/Cargo.toml; do
    [ -f "$manifest" ] || continue
    dir=$(dirname "$manifest")
    crate=$(basename "$dir")
    checked=$((checked + 1))
    problems=

    if grep -q '^license *= *"GPL-3.0-only"' "$manifest"; then
        :
    else
        declared=$(grep '^license' "$manifest" | head -1 | sed 's/.*= *//; s/"//g')
        if [ -n "$declared" ]; then
            problems="$problems manifest-declares-$declared"
        else
            problems="$problems manifest-has-no-license"
        fi
    fi

    if [ -f "$dir/LICENSE" ]; then
        digest=$(sha256sum "$dir/LICENSE" | cut -d' ' -f1)
        if [ "$digest" != "$EXPECTED_DIGEST" ]; then
            problems="$problems license-text-digest-mismatch"
        fi
    else
        problems="$problems no-license-file"
    fi

    missing_header=
    for tree in src examples tests; do
        for source in $(find "$dir/$tree" -name '*.rs' 2>/dev/null | sort); do
            if ! head -2 "$source" | grep -Fq "$EXPECTED_SPDX"; then
                missing_header="$missing_header ${tree}/$(basename "$source")"
            fi
        done
    done
    if [ -n "$missing_header" ]; then
        problems="$problems missing-spdx-header:$missing_header"
    fi

    if [ -n "$problems" ]; then
        echo "FAIL $crate:$problems"
        fail=1
    else
        echo "ok   $crate GPL-3.0-only, text and SPDX headers present"
    fi
done

if [ "$checked" -eq 0 ]; then
    echo "FAIL no crate manifests found under $CRATES_DIR"
    exit 1
fi

# The UI half of the boundary. Build output and dependency checkouts are not
# this repository's licensing statement, so they are skipped rather than scanned.
outside=$(grep -rn --include=*.toml \
    --exclude-dir=target --exclude-dir=node_modules --exclude-dir=.git \
    '^license *= *"GPL' . 2>/dev/null | grep -v '^\./crates/' || true)
if [ -n "$outside" ]; then
    echo "FAIL a manifest outside $CRATES_DIR declares a GPL license"
    printf '%s\n' "$outside" | sed 's/^/       /'
    fail=1
else
    echo "ok   no manifest outside $CRATES_DIR declares GPL"
fi

echo "checked $checked crate(s) under $CRATES_DIR"
if [ "$fail" -eq 0 ]; then
    echo "PASS license boundary"
else
    echo "FAIL license boundary"
fi
exit "$fail"
