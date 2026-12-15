#!/bin/sh
# Release-version boundary for the Lucia repository.
#
# The rule: one number names one release. Every workspace member's Cargo.toml, the bundle
# manifest at src-tauri/Cargo.toml, that package's own entry in src-tauri/Cargo.lock and
# package.json declare it, and the release tag carries the same digits
# (docs/release-checklist.md step 4).
#
# src-tauri/tauri.conf.json declares no version at all. Tauri labels a bundle from that
# field when it is present and falls back to src-tauri/Cargo.toml when it is absent, so a
# tree that carries both can ship an artifact labelled from a field this script never reads.
# Absence there is the rule, and one row below grades it.
#
# No expected number is written into this file. The check compares the set of declarations
# the tree carries and requires it to have one member. A script that matched each manifest
# against a literal copied here would stay green while every declaration moved together, and
# would fail on the release whose job is to move them.
#
# Usage (from any directory):
#   sh tools/check-version.sh             grade this checkout
#   sh tools/check-version.sh self-test   grade this script
#
# self-test copies the declaration files into a scratch root, breaks one rule there at a
# time, and requires this script run against the copy to report that break and no other. The
# six breaks are a version that differs from the rest, a version field added back to
# tauri.conf.json, a member manifest removed, package.json removed, an empty workspace member
# list, and a bundle lockfile whose own entry disagrees. Every row this script prints is the
# named expectation of one of them, so a row that can no longer fire fails the self-test.
# Without that run the script's own reach is unproven, and a reader would be taking the word
# of the file they are grading.
#
# Nothing here compiles. TMPDIR is honoured, and self-test writes only under a scratch
# directory created there.

set -u
LC_ALL=C
export LC_ALL

mode=${1:-check}
if [ "$mode" != check ] && [ "$mode" != self-test ]; then
    echo "usage: sh tools/check-version.sh [check|self-test]"
    exit 2
fi

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH= cd -- "$here/.." && pwd)

# version_of prints the release number a Cargo manifest declares: the first `version = "…"`
# line before any dependencies table, so a dependency pinned by version is never read as the
# crate's own number.
version_of() {
    awk '
        /^\[dependencies\]|^\[build-dependencies\]|^\[dev-dependencies\]/ { exit }
        /^version[ ]*=/ { gsub(/^version[ ]*=[ ]*"/, ""); gsub(/".*$/, ""); print; exit }
    ' "$1"
}

# npm_version_of prints the version package.json declares.
npm_version_of() {
    grep -m1 '"version"[ ]*:' "$1" | cut -d'"' -f4
}

# members_of prints the workspace member paths from the root manifest, one per line. The list
# is read rather than duplicated here so a crate added to the workspace is graded without an
# edit to this script.
members_of() {
    awk '
        /^members[ ]*=[ ]*\[/ { inlist = 1; next }
        inlist && /^\]/ { inlist = 0; next }
        inlist {
            gsub(/[",]/, "")
            gsub(/^[ \t]+|[ \t]+$/, "")
            if (length($0) > 0) print
        }
    ' "$1"
}

# grade ROOT prints one verdict row per rule plus the read it based each row on.
grade() {
    root=$1
    fails=0
    values=
    count=0

    if [ ! -f "$root/Cargo.toml" ] || [ ! -f "$root/package.json" ]; then
        echo "FAIL root-manifests-present: $root has no Cargo.toml or no package.json"
        return 1
    fi
    echo "ok   root-manifests-present: $root has both Cargo.toml and package.json"

    members=$(members_of "$root/Cargo.toml")
    if [ -z "$members" ]; then
        echo "FAIL members-derive: no workspace members read from $root/Cargo.toml"
        return 1
    fi
    set -- $members
    echo "ok   members-derive: $# workspace member(s) read from $root/Cargo.toml"

    missing=
    for member in $members; do
        manifest="$root/$member/Cargo.toml"
        if [ ! -f "$manifest" ]; then
            missing="$missing $member"
            continue
        fi
        value=$(version_of "$manifest")
        if [ -z "$value" ]; then
            missing="$missing $member(no-version-line)"
            continue
        fi
        printf '       read %-34s %s\n' "$member/Cargo.toml" "$value"
        values="$values
$value"
        count=$((count + 1))
    done

    if [ -n "$missing" ]; then
        echo "FAIL member-manifests-present: unreadable workspace member manifests:$missing"
        fails=$((fails + 1))
    else
        echo "ok   member-manifests-present: $count workspace member manifests each declare a version"
    fi

    bundle_manifest="$root/src-tauri/Cargo.toml"
    if [ -f "$bundle_manifest" ]; then
        bundle_version=$(version_of "$bundle_manifest")
        if [ -n "$bundle_version" ]; then
            printf '       read %-34s %s\n' "src-tauri/Cargo.toml" "$bundle_version"
            values="$values
$bundle_version"
            count=$((count + 1))
        else
            echo "FAIL member-manifests-present: src-tauri/Cargo.toml declares no version line"
            fails=$((fails + 1))
        fi
    else
        echo "FAIL member-manifests-present: no src-tauri/Cargo.toml"
        fails=$((fails + 1))
    fi

    npm_manifest="$root/package.json"
    npm_version=$(npm_version_of "$npm_manifest")
    if [ -n "$npm_version" ]; then
        printf '       read %-34s %s\n' "package.json" "$npm_version"
        values="$values
$npm_version"
        count=$((count + 1))
    else
        echo "FAIL member-manifests-present: package.json declares no version field"
        fails=$((fails + 1))
    fi

    # The bundle's own entry in its lockfile. `cargo build --locked` in the bundle job refuses a
    # lock that disagrees with the manifest, so a release that edits src-tauri/Cargo.toml without
    # the lock fails on a runner after several minutes of compiling rather than here.
    bundle_lock="$root/src-tauri/Cargo.lock"
    if [ ! -f "$bundle_lock" ]; then
        echo "FAIL member-manifests-present: no src-tauri/Cargo.lock"
        fails=$((fails + 1))
    else
        lock_version=$(grep -A1 '^name = "lucia-browser"$' "$bundle_lock" \
            | grep -m1 '^version = ' | sed 's/.*"\([^"]*\)".*/\1/')
        if [ -z "$lock_version" ]; then
            echo "FAIL member-manifests-present: src-tauri/Cargo.lock carries no lucia-browser version line"
            fails=$((fails + 1))
        else
            printf '       read %-34s %s\n' "src-tauri/Cargo.lock" "$lock_version"
            values="$values
$lock_version"
            count=$((count + 1))
        fi
    fi

    distinct=$(printf '%s\n' "$values" | grep -v '^$' | sort -u)
    distinct_count=$(printf '%s\n' "$distinct" | grep -c .)
    if [ "$distinct_count" -eq 1 ] && [ "$count" -gt 0 ]; then
        echo "ok   one-release-version: $distinct declared by $count manifest(s) and nothing else"
    else
        echo "FAIL one-release-version: $distinct_count distinct versions across $count declarations:"
        printf '%s\n' "$distinct" | sed 's/^/       /'
        fails=$((fails + 1))
    fi

    conf="$root/src-tauri/tauri.conf.json"
    if [ ! -f "$conf" ]; then
        echo "FAIL bundle-config-declares-no-version: no src-tauri/tauri.conf.json to read"
        fails=$((fails + 1))
    elif grep -q '"version"[ ]*:' "$conf"; then
        found=$(grep -m1 '"version"[ ]*:' "$conf")
        echo "FAIL bundle-config-declares-no-version: src-tauri/tauri.conf.json carries a version field, so the bundle is labelled from it and not from src-tauri/Cargo.toml"
        printf '       %s\n' "$found"
        fails=$((fails + 1))
    else
        echo "ok   bundle-config-declares-no-version: src-tauri/tauri.conf.json has no version field, so the bundle takes its label from src-tauri/Cargo.toml"
    fi

    [ "$fails" -eq 0 ]
}

if [ "$mode" = check ]; then
    if grade "$repo"; then
        echo "PASS release version"
        exit 0
    fi
    echo "FAIL release version"
    exit 1
fi

# self-test. Each case rebuilds a scratch root from the checkout, so no case restores state
# and no case depends on the previous one's edit.

scratch=$(mktemp -d) || { echo "FAIL self-test: mktemp -d returned no directory"; exit 1; }
trap 'rm -rf "$scratch"' EXIT INT TERM

build_scratch() {
    work=$1
    rm -rf "$work"
    mkdir -p "$work" || return 1
    cp "$repo/Cargo.toml" "$work/Cargo.toml" || return 1
    cp "$repo/package.json" "$work/package.json" || return 1
    mkdir -p "$work/src-tauri" || return 1
    cp "$repo/src-tauri/Cargo.toml" "$work/src-tauri/Cargo.toml" || return 1
    cp "$repo/src-tauri/Cargo.lock" "$work/src-tauri/Cargo.lock" || return 1
    cp "$repo/src-tauri/tauri.conf.json" "$work/src-tauri/tauri.conf.json" || return 1
    for member in $(members_of "$repo/Cargo.toml"); do
        mkdir -p "$work/$member" || return 1
        cp "$repo/$member/Cargo.toml" "$work/$member/Cargo.toml" || return 1
    done
}

first_member=$(members_of "$repo/Cargo.toml" | sort | head -1)
if [ -z "$first_member" ]; then
    echo "FAIL self-test: no workspace member to break"
    exit 1
fi

cases=0
broken=0

# expect_case NAME EXPECTED_ROW
#
# Runs grade against the scratch root, requires the named row to fail, and requires every
# other row to pass. A break that trips two rows means the rows do not grade one rule each.
expect_case() {
    name=$1
    expected=$2
    out=$(grade "$scratch/tree" 2>&1)
    rc=$?
    failed_rows=$(printf '%s\n' "$out" | grep '^FAIL ' | sed 's/^FAIL \([^:]*\):.*/\1/')
    n_failed=$(printf '%s\n' "$failed_rows" | grep -c .)

    if [ "$rc" -eq 0 ]; then
        echo "FAIL self-test/$name: the break left the grade at rc 0"
        printf '%s\n' "$out" | sed 's/^/       /'
        broken=$((broken + 1))
        cases=$((cases + 1))
        return
    fi
    if [ "$n_failed" -ne 1 ]; then
        echo "FAIL self-test/$name: $n_failed rows failed, expected 1 ($expected)"
        printf '%s\n' "$failed_rows" | sed 's/^/       /'
        broken=$((broken + 1))
        cases=$((cases + 1))
        return
    fi
    if [ "$(printf '%s\n' "$failed_rows")" != "$expected" ]; then
        echo "FAIL self-test/$name: the break tripped $(printf '%s\n' "$failed_rows") instead of $expected"
        broken=$((broken + 1))
        cases=$((cases + 1))
        return
    fi
    echo "ok   self-test/$name: $expected reported the break"
    cases=$((cases + 1))
}

build_scratch "$scratch/tree" || { echo "FAIL self-test: could not build the scratch tree"; exit 1; }
if control_out=$(grade "$scratch/tree" 2>&1); then
    echo "ok   self-test/control: the unmutated copy passes all $(printf '%s\n' "$control_out" | grep -c '^ok   ') rows"
else
    echo "FAIL self-test/control: the unmutated copy does not pass"
    printf '%s\n' "$control_out" | sed 's/^/       /'
    exit 1
fi

# Case 1: one member manifest disagrees with the rest.
build_scratch "$scratch/tree" || { echo "FAIL self-test: could not rebuild the scratch tree"; exit 1; }
mv "$scratch/tree/$first_member/Cargo.toml" "$scratch/tree/$first_member/Cargo.toml.orig"
awk '{ if ($0 ~ /^version[ ]*=/ && !done) { sub(/"[^"]*"$/, "\"9.9.9\""); done = 1 } print }' \
    "$scratch/tree/$first_member/Cargo.toml.orig" > "$scratch/tree/$first_member/Cargo.toml"
expect_case version-drift one-release-version

# Case 2: the bundle config gains the version field step 2 of the checklist forbids.
build_scratch "$scratch/tree" || { echo "FAIL self-test: could not rebuild the scratch tree"; exit 1; }
{ head -1 "$scratch/tree/src-tauri/tauri.conf.json"; printf '  "version": "9.9.9",\n'; tail -n +2 "$scratch/tree/src-tauri/tauri.conf.json"; } \
    > "$scratch/tree/src-tauri/tauri.conf.json.new"
mv "$scratch/tree/src-tauri/tauri.conf.json.new" "$scratch/tree/src-tauri/tauri.conf.json"
expect_case config-carries-version bundle-config-declares-no-version

# Case 3: a workspace member loses its manifest, which is the row that keeps a moved or
# renamed crate from dropping out of the comparison unnoticed.
build_scratch "$scratch/tree" || { echo "FAIL self-test: could not rebuild the scratch tree"; exit 1; }
rm -f "$scratch/tree/$first_member/Cargo.toml"
expect_case member-manifest-missing member-manifests-present

# Case 4 and 5: the two rows that fire before any declaration is read. Each returns early, so
# each still trips exactly one row.
build_scratch "$scratch/tree" || { echo "FAIL self-test: could not rebuild the scratch tree"; exit 1; }
rm -f "$scratch/tree/package.json"
expect_case no-npm-manifest root-manifests-present

build_scratch "$scratch/tree" || { echo "FAIL self-test: could not rebuild the scratch tree"; exit 1; }
printf '[workspace]\nmembers = [\n]\n' > "$scratch/tree/Cargo.toml"
expect_case empty-member-list members-derive

# Case 6: the bundle lockfile's own entry disagrees with its manifest, which is the state
# `cargo build --locked` in the bundle job refuses, after the runner has compiled.
build_scratch "$scratch/tree" || { echo "FAIL self-test: could not rebuild the scratch tree"; exit 1; }
awk '
    /^name = "lucia-browser"$/ { hit = 1; print; next }
    hit == 1 && /^version = / { print "version = \"9.9.9\""; hit = 0; next }
    { print }
' "$scratch/tree/src-tauri/Cargo.lock" > "$scratch/tree/src-tauri/Cargo.lock.new"
mv "$scratch/tree/src-tauri/Cargo.lock.new" "$scratch/tree/src-tauri/Cargo.lock"
expect_case lock-entry-drift one-release-version

if [ "$broken" -eq 0 ] && [ "$cases" -eq 6 ]; then
    echo "PASS version self-test: 6 breaks each tripped the row named for them and no other"
    exit 0
fi
echo "FAIL version self-test: $broken of $cases cases did not report as named"
exit 1
