#!/bin/sh
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 WPWakanda LLC
#
# Acceptance rows a15, a17, a18 and a19 of docs/cod-integration-plan.md, in one script.
#
#   sh tools/cod-rows-local.sh
#
# Section 8 of that plan says these four are reads over text and may share one gate script, and names
# tools/document-webview-local.sh as the pattern: one discipline per row, and a control per break.
# Four of the five rows here are counts that must read 0 or at least 1, and a count on its own is not
# a grade — a pattern that matches nothing anywhere reports the same number it reports today. Every
# read below therefore carries a control that plants the edit the row refuses in a scratch copy and
# requires the count to move there.
#
# Row a15 reads two things over src-tauri/src: that the command's signature carries a `pin: String`
# parameter, and that the line calling `browser_shell::resolve_conductor` passes a pin expression and
# neither the literal `""` nor `None`. The second read also refuses the third spelling of the edit,
# because a line naming `fetch_registry` is never counted as a pin-passing call: replacing the call
# with `fetch_registry(url, None)` in the bundle drops the count to 0 the same way dropping the
# argument does. Two controls, one per edit the row names, in two separate copies so neither hides
# the other.
#
# Row a17 reads 0 occurrences of `cod_url` in three places: `src/`, `src-tauri/src/`, and the body of
# `cod_outcome` in shell/src/cod.rs. The third read is scoped to that function's body rather than to
# the file, and the reason is recorded there: the name appears eight times in that file today, in the
# `CodOutcome::Resolved` field declaration, in the doc comments that explain why the field is not
# returned, and in the test that asserts it is absent. A file-wide read would grade those, and the
# edit the row refuses — the serialiser adding the field to the string it builds — is inside the body.
#
# Row a18 reads four patterns over src/: `127.0.0.1`, `[::1]`, `http://localhost` and a 64-character
# hex string. The bare word `localhost` is not one of them, and the reason is that four lines in the
# tree carry it today: src/main.js:62-63 and src/render/nav.js:16-17, all describing the origin a
# custom-scheme document has on each platform. No edit to the three fields this row grades could move
# those lines, so a count over the bare word would be a count about lines the row does not grade, and
# a control planting an address in the gateway field would not change it. The four patterns below are
# the spellings a hard-coded gateway could take. One control per spelling, each in its own copy of
# src/, so a mistyped pattern reports 0 on its own copy instead of firing on another's plant.
#
# Row a19 reads the tracked paths rather than the working tree, because the row is about what the
# increment commits: no tracked file under src/, shell/src/ or src-tauri/src/ carries a 64-character
# hex string, and no tracked file anywhere is named registry.json. The control builds a scratch git
# repository, copies the three directories into it, plants src/registry.json and a file carrying a
# 64-hex string, runs `git add -A` and requires both reads to fire there.
#
# Nothing is written into the repository: every copy lands under TMPDIR and the trap removes it on
# exit. No compiler runs, so this reads green on a machine that has never built the bundle.
#
# Exit code: 0 when every read and every control holds, 1 when any does not.

set -u
LC_ALL=C
export LC_ALL

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

for tool in cp tar grep sed wc mktemp node git; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done

for path in src-tauri/src/main.rs src/render/cod.js src/index.html shell/src/cod.rs; do
    [ -e "$REPO/$path" ] || { echo "FAIL $REPO/$path is not in the tree, so this gate would grade nothing"; exit 1; }
done

git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1 || {
    echo "FAIL $REPO is not a git repository, so row a19's read over the tracked paths has no subject"
    exit 1
}

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-cod-rows.XXXXXX") || {
    echo "FAIL cannot create a scratch directory"
    exit 1
}
trap 'rm -rf "$scratch"' EXIT INT TERM

fail=0

# want <label> <expected> <actual> — a read that must report exactly this number.
want() {
    if [ "$3" = "$2" ]; then
        echo "ok   $1: $3"
    else
        echo "FAIL $1: read $3, expected $2"
        fail=1
    fi
}

# at_least <label> <minimum> <actual> — a read that must report this number or more.
at_least() {
    if [ "$3" -ge "$2" ]; then
        echo "ok   $1: $3, at least $2"
    else
        echo "FAIL $1: read $3, at least $2 required"
        fail=1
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

# hex64 — a 64-character hex string, synthetic: four passes of the first sixteen hex digits. It is a
# control fixture, not a digest of anything, and it is the length the rows read for.
hex64=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
if [ "$(printf '%s' "$hex64" | wc -c)" != "64" ]; then
    echo "FAIL the control fixture is not 64 characters"
    exit 1
fi

# ---------------------------------------------------------------- row a15

# The two reads, each taking a directory and counting lines in it. The `(` is escaped because these
# are extended regular expressions, where an unescaped one opens a group and grep reports an error
# rather than a count.
pin_signature() { grep -REwn 'pin: String' "$1" 2>/dev/null | wc -l; }
pin_call() {
    grep -REn 'browser_shell::resolve_conductor\(' "$1" 2>/dev/null |
        grep -E '&pin[,)]' |
        grep -cvE '&""|&None|fetch_registry'
}
names_the_call() { grep -REn 'browser_shell::resolve_conductor\(' "$1" 2>/dev/null | wc -l; }

tree_signature=$(pin_signature "$REPO/src-tauri/src")
tree_call=$(pin_call "$REPO/src-tauri/src")
want the-command-signature-carries-a-pin-argument 1 "$tree_signature"
at_least the-call-site-passes-the-pin-it-received 1 "$tree_call"

# Control A — the pin argument dropped at the call site.
mkdir -p "$scratch/a15" || { echo "FAIL cannot lay out $scratch"; exit 1; }
cp -R "$REPO/src-tauri/src" "$scratch/a15/body" || { echo "FAIL cannot copy src-tauri/src"; exit 1; }
if apply_edit "$scratch/a15/body/main.rs" \
    'browser_shell::resolve_conductor(&url, &pin, &key)' \
    'browser_shell::resolve_conductor(&url, &"", &key)'; then
    planted_calls=$(names_the_call "$scratch/a15/body")
    want the-pin-argument-dropped-at-the-call-site-drops-the-call-read 0 \
        "$(pin_call "$scratch/a15/body")"
    at_least the-pin-argument-dropped-at-the-call-site-leaves-the-signature 1 \
        "$(pin_signature "$scratch/a15/body")"
    at_least the-planted-copy-still-carries-the-call 1 "$planted_calls"
else
    echo "FAIL the-pin-argument-dropped-at-the-call-site-drops-the-call-read: the substitution did not apply"
    fail=1
fi

# Control B — the pin argument removed from the signature. A separate copy, so this read is not
# taken after control A's edit and cannot be read as control A's result.
cp -R "$REPO/src-tauri/src" "$scratch/a15/signature" || { echo "FAIL cannot copy src-tauri/src"; exit 1; }
if apply_edit "$scratch/a15/signature/main.rs" \
    'async fn resolve_conductor(url: String, pin: String, key: String)' \
    'async fn resolve_conductor(url: String, key: String)'; then
    want the-pin-argument-removed-from-the-signature-drops-the-signature-read 0 \
        "$(pin_signature "$scratch/a15/signature")"
    at_least the-signature-edit-leaves-the-other-two-arguments 1 \
        "$(grep -REwn 'async fn resolve_conductor' "$scratch/a15/signature" | wc -l)"
else
    echo "FAIL the-pin-argument-removed-from-the-signature-drops-the-signature-read: the substitution did not apply"
    fail=1
fi

# ---------------------------------------------------------------- row a17

CODE_URL='cod_url'
src_hits=$(grep -REwn "$CODE_URL" "$REPO/src" 2>/dev/null | wc -l)
tauri_hits=$(grep -REwn "$CODE_URL" "$REPO/src-tauri/src" 2>/dev/null | wc -l)
# Scoped to the body: from the declaration to the first line that closes it.
serialiser_hits=$(awk '/^pub fn cod_outcome/,/^}/' "$REPO/shell/src/cod.rs" | grep -c "$CODE_URL")
serialiser_body=$(awk '/^pub fn cod_outcome/,/^}/' "$REPO/shell/src/cod.rs" | wc -l)
want the-front-end-names-no-cod-url-field 0 "$src_hits"
want the-command-names-no-cod-url-field 0 "$tauri_hits"
want the-serialiser-names-no-cod-url-field 0 "$serialiser_hits"
if [ "$serialiser_body" -lt 5 ]; then
    echo "FAIL the-serialiser-read-is-scoped-to-a-body: awk read $serialiser_body lines between the declaration and the first closing brace, so the third read above has no subject"
    fail=1
fi

mkdir -p "$scratch/a17" || { echo "FAIL cannot lay out $scratch"; exit 1; }
cp -R "$REPO/src" "$scratch/a17/src" || { echo "FAIL cannot copy src"; exit 1; }
cp -R "$REPO/src-tauri/src" "$scratch/a17/tauri" || { echo "FAIL cannot copy src-tauri/src"; exit 1; }
cp "$REPO/shell/src/cod.rs" "$scratch/a17/cod.rs" || { echo "FAIL cannot copy shell/src/cod.rs"; exit 1; }

planted=0
if apply_edit "$scratch/a17/src/render/cod.js" \
    '  return { family: parsed.family, cip: parsed.cip, state: parsed.state };' \
    '  return { family: parsed.family, cip: parsed.cip, state: parsed.state, cod_url: parsed.cod_url };'; then
    planted=$((planted + 1))
else
    echo "FAIL the-front-end-plant-did-not-apply: the return in src/render/cod.js did not match once"
    fail=1
fi
if apply_edit "$scratch/a17/tauri/main.rs" \
    '    Ok(browser_shell::cod_outcome(&outcome))' \
    '    Ok(format!(r#"{"family":"resolved","cip":"","state":"","cod_url":""}"#))'; then
    planted=$((planted + 1))
else
    echo "FAIL the-command-plant-did-not-apply: the Ok line in src-tauri/src/main.rs did not match once"
    fail=1
fi
if apply_edit "$scratch/a17/cod.rs" \
    '    serde_json::json!({ "family": family, "cip": cip, "state": state }).to_string()' \
    '    serde_json::json!({ "family": family, "cip": cip, "state": state, "cod_url": "" }).to_string()'; then
    planted=$((planted + 1))
else
    echo "FAIL the-serialiser-plant-did-not-apply: the serde_json line in shell/src/cod.rs did not match once"
    fail=1
fi
want the-control-plants-the-field-in-each-of-the-three-subjects 3 "$planted"
at_least the-planted-front-end-names-the-field 1 "$(grep -REwn "$CODE_URL" "$scratch/a17/src" 2>/dev/null | wc -l)"
at_least the-planted-command-names-the-field 1 "$(grep -REwn "$CODE_URL" "$scratch/a17/tauri" 2>/dev/null | wc -l)"
at_least the-planted-serialiser-names-the-field 1 \
    "$(awk '/^pub fn cod_outcome/,/^}/' "$scratch/a17/cod.rs" | grep -c "$CODE_URL")"

# ---------------------------------------------------------------- row a18

PAGE_V4='127\.0\.0\.1'
PAGE_V6='\[::1\]'
PAGE_LOCAL='http://localhost'
PAGE_HEX='[0-9a-fA-F]{64}'

page_read() {
    grep -REn "$1" "$2" 2>/dev/null | wc -l
}

want the-page-names-no-loopback-v4-address 0 "$(page_read "$PAGE_V4" "$REPO/src")"
want the-page-names-no-loopback-v6-address 0 "$(page_read "$PAGE_V6" "$REPO/src")"
want the-page-names-no-localhost-url 0 "$(page_read "$PAGE_LOCAL" "$REPO/src")"
want the-page-names-no-64-character-hex-string 0 "$(page_read "$PAGE_HEX" "$REPO/src")"

# One copy per spelling. Each carries exactly one plant, in the field that spelling belongs to: an
# address in the gateway field, a digest in the registry-digest field.
mkdir -p "$scratch/a18" || { echo "FAIL cannot lay out $scratch/a18"; exit 1; }
GATEWAY_FIELD='placeholder="the address this session'"'"'s gateway serves"'
PIN_FIELD='placeholder="sha256 of the bytes it serves"'

fired=0
slot=0
for plant in "$PAGE_V4|http://127.0.0.1:8080" \
             "$PAGE_V6|http://[::1]:8080" \
             "$PAGE_LOCAL|http://localhost:8080"; do
    pattern=${plant%%|*}
    text=${plant#*|}
    slot=$((slot + 1))
    index=$slot
    cp -R "$REPO/src" "$scratch/a18/copy-$index" || { echo "FAIL cannot copy src for $pattern"; fail=1; continue; }
    if apply_edit "$scratch/a18/copy-$index/index.html" "$GATEWAY_FIELD" \
        "placeholder=\"$text\""; then
        fired=$((fired + 1))
    else
        echo "FAIL the-$pattern-plant-did-not-apply: the gateway placeholder in the copy of src/index.html did not match once"
        fail=1
    fi
done
slot=$((slot + 1))
cp -R "$REPO/src" "$scratch/a18/copy-$slot" || { echo "FAIL cannot copy src for the digest plant"; fail=1; }
if apply_edit "$scratch/a18/copy-$slot/index.html" "$PIN_FIELD" "placeholder=\"$hex64\""; then
    fired=$((fired + 1))
else
    echo "FAIL the-hex-plant-did-not-apply: the registry-digest placeholder in the copy of src/index.html did not match once"
    fail=1
fi
want the-four-controls-applied 4 "$fired"

# Each planted copy must fire its own pattern and the other three, so a mistyped pattern cannot hide
# behind a plant written for a different spelling. The parameters carry a `copy_` prefix because a
# POSIX shell function has no `local`: a parameter named `name` would overwrite the loop's `name` on
# the first call and every later comparison would read the wrong value.
check_copy() {
    copy_index=$1
    copy_name=$2
    copy_pattern=$3
    copy_dir="$scratch/a18/copy-$copy_index"
    [ -d "$copy_dir" ] || {
        echo "FAIL planted-copy-$copy_name-is-missing: $copy_dir is not on the drive"
        fail=1
        return
    }
    copy_hits=$(page_read "$copy_pattern" "$copy_dir")
    if [ "$copy_name" = "the-plant" ]; then
        at_least "planted-copy-$copy_index-fires-$copy_name" 1 "$copy_hits"
    else
        want "planted-copy-$copy_index-carries-no-$copy_name" 0 "$copy_hits"
    fi
}

for entry in 1:v4:$PAGE_V4 2:v6:$PAGE_V6 3:localhost:$PAGE_LOCAL 4:hex:$PAGE_HEX; do
    index=${entry%%:*}
    rest=${entry#*:}
    name=${rest%%:*}
    pattern=${rest#*:}
    for other in v4 v6 localhost hex; do
        case "$other" in
            v4) other_pattern=$PAGE_V4 ;;
            v6) other_pattern=$PAGE_V6 ;;
            localhost) other_pattern=$PAGE_LOCAL ;;
            hex) other_pattern=$PAGE_HEX ;;
        esac
        if [ "$other" = "$name" ]; then
            check_copy "$index" "the-plant" "$other_pattern"
        else
            check_copy "$index" "$other" "$other_pattern"
        fi
    done
done

# ---------------------------------------------------------------- row a19

tracked_hex() {
    git -C "$1" ls-files -- src shell/src src-tauri/src 2>/dev/null |
        while IFS= read -r file; do
            [ -f "$1/$file" ] && grep -REo "$PAGE_HEX" "$1/$file" 2>/dev/null
        done | wc -l
}
tracked_registry() {
    git -C "$1" ls-files 2>/dev/null | grep -cE '(^|/)registry\.json$'
}

want the-tracked-paths-carry-no-64-character-hex-string 0 "$(tracked_hex "$REPO")"
want the-repository-tracks-no-file-named-registry-json 0 "$(tracked_registry "$REPO")"

# Control — a scratch repository holding the same three directories plus the two planted files.
control="$scratch/a19/repo"
mkdir -p "$control/shell" "$control/src-tauri" || { echo "FAIL cannot lay out $scratch/a19"; exit 1; }
cp -R "$REPO/src" "$control/src" || { echo "FAIL cannot copy src into the control"; exit 1; }
cp -R "$REPO/shell/src" "$control/shell/src" || { echo "FAIL cannot copy shell/src into the control"; exit 1; }
cp -R "$REPO/src-tauri/src" "$control/src-tauri/src" || { echo "FAIL cannot copy src-tauri/src into the control"; exit 1; }

planted_files=0
if printf '%s\n' '{"rows": [], "note": "planted by the control, carries no registry content"}' \
        >"$control/src/registry.json"; then
    planted_files=$((planted_files + 1))
fi
if printf '%s\n' "export const PIN = \"$hex64\";" >"$control/src/render/planted-pin.js"; then
    planted_files=$((planted_files + 1))
fi
want the-control-plants-both-files 2 "$planted_files"

git -C "$control" init -q || { echo "FAIL git init failed in the control repository"; exit 1; }
git -C "$control" add -A || { echo "FAIL git add failed in the control repository"; exit 1; }

listed=$(git -C "$control" ls-files -- src shell/src src-tauri/src | wc -l)
at_least the-control-repository-tracks-the-three-directories 1 "$listed"
if git -C "$control" ls-files -- src | grep -qE '(^|/)registry\.json$' &&
    git -C "$control" ls-files -- src | grep -q 'planted-pin\.js$'; then
    echo "ok   the-control-repository-lists-both-planted-paths: src/registry.json and src/render/planted-pin.js"
else
    echo "FAIL the-control-repository-lists-both-planted-paths: one of the two is not tracked, so the reads below could report 0 from an empty repository"
    fail=1
fi

at_least the-planted-tracked-paths-fire-the-hex-read 1 "$(tracked_hex "$control")"
at_least the-planted-repository-fires-the-registry-read 1 "$(tracked_registry "$control")"

# ---------------------------------------------------------------- verdict

if [ "$fail" -eq 0 ]; then
    echo "PASS cod rows: a15, a17, a18 and a19 read green, and every control moved the read it grades"
else
    echo "FAIL cod rows"
fi
exit "$fail"