#!/bin/sh
# Confidential-name boundary for the public Luci repository.
#
# This repository is published as it stands, so the boundary here is not a derivation: it is a read of
# what the tracked files carry. Four rows are graded:
#
#   name-list-is-reachable          the register of names that may not appear here lives outside this
#                                   repository, and a run that cannot read it has graded nothing
#   no-machine-path-in-shipped-source  no absolute user-home path appears in the code that builds the
#                                       product, whatever the register says
#   no-confidential-name-in-tracked-paths  no entry of the register appears in any tracked path
#   no-name-list-committed-here     this repository holds no copy of the register, because a public
#                                   tree that stores the names it scrubs publishes them
#
# The register is `Luci/tools/redaction-names.txt` in the private checkout, the same list
# `tools/prepare-public-tree.sh` substitutes in the proprietary tree. It is read from there rather than
# copied so one list governs both repositories, and so publishing this one cannot leak the other's key.
#
# The reads take tracked files in the working tree rather than HEAD, so an edit is graded the moment it
# is made. At release time the two agree, because the checklist's pre-flight requires an empty status.
#
# A failing row prints the path and the register's entry number, never the matched text: printing the
# text is what the row exists to prevent.
#
# Usage (from any directory):
#   sh tools/check-no-operator-name.sh                  grade this checkout
#   sh tools/check-no-operator-name.sh <repo>           grade another checkout of this repository
#   LUCI_NAME_LIST=<file> sh tools/check-no-operator-name.sh   grade against a register elsewhere
#   sh tools/check-no-operator-name.sh self-test        grade this script, by breaking four rules
#
# Exit code: 0 when every graded row holds, 1 when any fails, 2 on a usage error.

set -u
LC_ALL=C
export LC_ALL

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
default_repo=$(CDPATH= cd -- "$here/.." && pwd)

# The shipped source trees. A machine path anywhere else is a record's problem, and row 3 grades
# every tracked path against the register regardless of directory.
source_prefixes="crates src-tauri shell src tools index.html"

# The names a register file may carry under, which row 4 refuses to see committed here.
list_pattern='(^|/)(redaction-names|redaction-delete|operator-names)\.txt$'

mode=check
repo=$default_repo
if [ "${1:-}" = self-test ]; then
    mode=self-test
elif [ -n "${1:-}" ]; then
    repo=$1
fi

namelist=${LUCI_NAME_LIST:-}
if [ -z "$namelist" ]; then
    for guess in "$default_repo/../Luci/tools/redaction-names.txt" \
                 "$repo/../Luci/tools/redaction-names.txt"; do
        if [ -f "$guess" ]; then
            namelist=$(CDPATH= cd -- "$(dirname -- "$guess")" && pwd)/$(basename -- "$guess")
            break
        fi
    done
    : "${namelist:=$default_repo/../Luci/tools/redaction-names.txt}"
fi

fails=0

# report prints one row and counts the failure.
report() {
    if [ "$2" = ok ]; then
        printf 'ok   %s\n' "$1"
    else
        printf 'FAIL %s\n' "$1"
        fails=$((fails + 1))
    fi
}

# entries_of prints a list file's entries: blanks trimmed, comment and empty lines dropped.
entries_of() {
    [ -f "$1" ] || return 0
    sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' "$1" | grep -v '^#' | grep -v '^$' || true
}

# check_tree grades one checkout. Output is captured by the self-test, which reads the printed rows.
check_tree() {
    target=$1
    namelist_arg=$2

    entries=""
    entry_count=0
    if [ -n "$namelist_arg" ] && [ -f "$namelist_arg" ] && [ -r "$namelist_arg" ]; then
        entries=$(entries_of "$namelist_arg")
        entry_count=$(printf '%s\n' "$entries" | grep -c . || true)
    fi
    if [ "$entry_count" -gt 0 ]; then
        printf '       %s entries read from %s\n' "$entry_count" "$namelist_arg"
        report "name-list-is-reachable" ok
    else
        printf '       no register was read, so rows 3 graded nothing. Put the file at\n'
        printf '       <this repo>/../Luci/tools/redaction-names.txt or name it in LUCI_NAME_LIST.\n'
        report "name-list-is-reachable" fail
    fi

    machine_hits=""
    for prefix in $source_prefixes; do
        found=$(git -C "$target" grep -l -E '/(home|Users)/[a-z0-9._-]+' -- "$prefix" 2>/dev/null || true)
        [ -n "$found" ] && machine_hits="$machine_hits
$found"
    done
    machine_hits=$(printf '%s\n' "$machine_hits" | grep -v '^$' | sort -u || true)
    if [ -z "$machine_hits" ]; then
        report "no-machine-path-in-shipped-source" ok
    else
        printf '%s\n' "$machine_hits" | sed 's/^/       /'
        report "no-machine-path-in-shipped-source" fail
    fi

    survivors=0
    if [ "$entry_count" -gt 0 ]; then
        idx=0
        while IFS= read -r lit; do
            [ -n "$lit" ] || continue
            idx=$((idx + 1))
            # The register's own file names are excluded here because row 4 grades them: a list
            # necessarily contains its own entries, so leaving them to both rows would make one
            # break trip two rows.
            found=$(git -C "$target" grep -l -F -e "$lit" 2>/dev/null |
                grep -vE "$list_pattern" || true)
            if [ -n "$found" ]; then
                printf '       register entry %s appears in these tracked paths:\n' "$idx"
                printf '%s\n' "$found" | sed 's/^/         /'
                survivors=$((survivors + 1))
            fi
        done <<LISTEOF
$entries
LISTEOF
    fi
    if [ "$survivors" = 0 ]; then
        report "no-confidential-name-in-tracked-paths" ok
    else
        report "no-confidential-name-in-tracked-paths" fail
    fi

    carried=$(git -C "$target" ls-files | grep -E "$list_pattern" || true)
    if [ -z "$carried" ]; then
        report "no-name-list-committed-here" ok
    else
        printf '%s\n' "$carried" | sed 's/^/       /'
        report "no-name-list-committed-here" fail
    fi
}

if [ "$mode" = check ]; then
    if [ ! -d "$repo" ]; then
        echo "no such checkout to grade: $repo"
        exit 2
    fi
    if ! git -C "$repo" rev-parse --verify -q HEAD >/dev/null; then
        echo "no commit to grade in $repo"
        exit 2
    fi
    check_tree "$repo" "$namelist"
    if [ "$fails" = 0 ]; then
        printf 'PASS operator names: 4 rows over %s\n' "$repo"
        exit 0
    fi
    printf 'FAIL operator names: %s of 4 rows did not hold over %s\n' "$fails" "$repo"
    exit 1
fi

# ---- self-test ----
# A scratch git repository stands in for the published checkout, and the token below stands in for a
# register entry. Neither the real register nor any operator name is read, written or printed.
scratch=$(mktemp -d "${TMPDIR:-/tmp}/luci-names-selftest.XXXXXX")
trap 'rm -rf "$scratch"' EXIT INT TERM

base="$scratch/base"
mkdir -p "$base/src" "$base/tools"
printf 'export const bridge = "ready";\n' > "$base/src/bridge.ts"
printf '#!/bin/sh\necho ready\n' > "$base/tools/helper.sh"

names_file="$scratch/register.txt"
token=selftest-markered-value
printf '# scratch register\n%s\n' "$token" > "$names_file"

# The machine-path fixture is assembled at run time from these two. Written as one literal it would be
# a tracked line of this script matching the rule it exists to trip, and the gate would fail on its own
# source.
home_word=/home
fixture_user=someone

make_commit() {
    subject_dir=$1
    git -C "$subject_dir" init -q 2>/dev/null
    git -C "$subject_dir" -c user.name=selftest -c user.email=selftest@example.invalid \
        add -A >/dev/null 2>&1
    git -C "$subject_dir" -c user.name=selftest -c user.email=selftest@example.invalid \
        commit -q -m selftest >/dev/null 2>&1
}
make_commit "$base"

out=$(check_tree "$base" "$names_file" 2>/dev/null)
okc=$(printf '%s\n' "$out" | grep -c '^ok' || true)
fc=$(printf '%s\n' "$out" | grep -c '^FAIL' || true)
if [ "$okc" = 4 ] && [ "$fc" = 0 ]; then
    printf 'ok   self-test/control: the unmutated checkout passes 4 rows\n'
else
    printf 'FAIL self-test/control: the unmutated checkout passed %s rows and failed %s\n' "$okc" "$fc"
    fails=$((fails + 1))
fi

# grade applies one break to a copy and requires exactly the row named for it to fail and no other.
grade() {
    subject=$1
    expect=$2
    copy="$scratch/copy-$subject"
    used_names=$names_file
    rm -rf "$copy"
    cp -R "$base" "$copy"
    case "$subject" in
        register-unreadable)
            used_names="$scratch/absent-register.txt" ;;
        machine-path-in-source)
            printf 'const p = "%s/%s/.local/bin/cr8-client";\n' "$home_word" "$fixture_user" \
                >> "$copy/src/bridge.ts" ;;
        register-entry-in-tracked-path)
            printf '// %s\n' "$token" >> "$copy/src/bridge.ts" ;;
        register-committed-here)
            cp "$names_file" "$copy/tools/redaction-names.txt" ;;
        *)
            printf 'FAIL self-test/%s: no such break is defined\n' "$subject"
            fails=$((fails + 1))
            return ;;
    esac
    make_commit "$copy"
    out=$(check_tree "$copy" "$used_names" 2>/dev/null)
    fcount=$(printf '%s\n' "$out" | grep -c '^FAIL' || true)
    failed=$(printf '%s\n' "$out" | grep '^FAIL' | sed 's/^FAIL //' | head -1)
    if [ "$fcount" = 1 ] && [ "$failed" = "$expect" ]; then
        printf 'ok   self-test/%s: %s reported the break\n' "$subject" "$expect"
    else
        printf 'FAIL self-test/%s: expected only %s, saw %s failing it\n' "$subject" "$expect" "$failed"
        fails=$((fails + 1))
    fi
}

grade register-unreadable name-list-is-reachable
grade machine-path-in-source no-machine-path-in-shipped-source
grade register-entry-in-tracked-path no-confidential-name-in-tracked-paths
grade register-committed-here no-name-list-committed-here

if [ "$fails" = 0 ]; then
    printf 'PASS operator-name self-test: 4 breaks each tripped the row named for them and no other\n'
    exit 0
fi
printf 'FAIL operator-name self-test: %s rows disagreed\n' "$fails"
exit 1
