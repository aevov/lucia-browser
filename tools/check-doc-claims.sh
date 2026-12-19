#!/bin/sh
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 WPWakanda LLC
#
# Grade what README.md, ARCHITECTURE.md and the standing list in WORKLOG.md claim about the tree they
# are published beside.
#
#   sh tools/check-doc-claims.sh
#
# Twelve cells, no compiler.
#
# Cell 1 reads the count `tools/cod-rows-local.sh` prints. That script holds no figure for this gate
# to compare against, so the count is taken from its own run and handed to the reader as
# `--cod-rows-ok`. Cell 1b then derives the same count from a copy carrying one more assertion and
# requires it to read one higher: a count this gate had pinned instead of read would answer the same
# number in both cells and prove nothing.
#
# Cell 2 runs `tools/doc-claims-test.mjs` over the tree and requires a green verdict for every row the
# reader declares. The row names are read from the reader's own source rather than written here, so a
# reader that gains a row does not turn this driver red for the wrong reason, and a declared row that
# prints no verdict is reported instead of passing unseen.
#
# Cells 3 to 12 are the controls. Each copies the tree, runs the plant written for its row, requires
# the plant to be visible in the copy, runs the reader there and requires the named row to fail and
# no other row to move. A row that stays green on a copy carrying the edit it refuses is reported
# rather than counted.
#
# The ten plants live in files written by quoted heredocs, not in strings passed to `eval`: three of
# them append a backticked path to a document, and a backtick inside a double-quoted `eval` argument
# is a command substitution rather than the character the row grades.
#
# Nothing is written into the repository: each copy is a tar of the tree with every `target`
# directory left out, the edits land there, and the trap removes the directory on exit.
#
# Exit code: 0 when every cell holds, 1 when any fails.

set -u
LC_ALL=C
export LC_ALL

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

for tool in node tar grep sed wc mktemp git awk; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done

for path in README.md ARCHITECTURE.md package.json src-tauri/src/main.rs \
            .github/workflows/ci.yml tools/cod-front-test.mjs tools/cod-rows-local.sh \
            tools/doc-claims-test.mjs; do
    [ -e "$REPO/$path" ] || { echo "FAIL $REPO/$path is not in the tree, so this gate would grade nothing"; exit 1; }
done

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-doc-claims.XXXXXX") || {
    echo "FAIL cannot create a scratch directory"
    exit 1
}
trap 'rm -rf "$scratch"' EXIT INT TERM

fail=0

# ---------------------------------------------------------------- the tree copy

# copy_tree <dest> — a tar of the repository. `.git` is carried, because cell 1b runs
# `tools/cod-rows-local.sh` inside the copy and that script refuses a root that is not a git
# repository. Every `target` directory is left out: the root one is 2.2 GB and `src-tauri/target`
# is 1.1 GB, and neither is a subject of any row here.
copy_tree() {
    p_dir="$1"
    mkdir -p "$p_dir" || return 1
    ( cd "$REPO" && tar -cf - --exclude=target . ) | ( cd "$p_dir" && tar -xf - )
}

# ---------------------------------------------------------------- cell 1

# count_reads <root> <outfile> — run the script under that root and print how many reads it
# reported. Nothing is printed and the status is non-zero when the script did not run.
count_reads() {
    c_root="$1"
    c_out="$2"
    ( cd "$c_root" && sh tools/cod-rows-local.sh ) >"$c_out" 2>&1
    c_rc=$?
    if [ "$c_rc" -ne 0 ]; then
        return 1
    fi
    grep -c '^ok' "$c_out"
}

reads_out="$scratch/cod-rows-tree.out"
cod_rows_ok=$(count_reads "$REPO" "$reads_out")
case "$cod_rows_ok" in
    ''|*[!0-9]*) cod_rows_ok="" ;;
esac
if [ -z "$cod_rows_ok" ] || [ "$cod_rows_ok" -lt 1 ]; then
    echo "FAIL cell 1: tools/cod-rows-local.sh did not run over the tree, so the figure README prints cannot be graded"
    tail -5 "$reads_out"
    exit 1
fi
echo "ok   cell 1: tools/cod-rows-local.sh printed $cod_rows_ok reads over the tree"

# ---------------------------------------------------------------- cell 1b

derive_dir="$scratch/derive"
copy_tree "$derive_dir" || { echo "FAIL cell 1b: the copy of the tree failed"; exit 1; }

awk '
    index($0, "# ---------------------------------------------------------------- verdict") == 1 && !seen {
        print "want the-planted-extra-read 1 1"
        seen = 1
    }
    { print }
' "$derive_dir/tools/cod-rows-local.sh" >"$scratch/derive.sh" || {
    echo "FAIL cell 1b: the planted copy of tools/cod-rows-local.sh could not be written"
    exit 1
}
cp "$scratch/derive.sh" "$derive_dir/tools/cod-rows-local.sh"

if ! grep -qF 'want the-planted-extra-read 1 1' "$derive_dir/tools/cod-rows-local.sh"; then
    echo "FAIL cell 1b: the extra assertion is not in the planted copy, so this cell would grade nothing"
    exit 1
fi

derive_out="$scratch/cod-rows-derive.out"
derive_count=$(count_reads "$derive_dir" "$derive_out")
case "$derive_count" in
    ''|*[!0-9]*)
        echo "FAIL cell 1b: the planted copy of tools/cod-rows-local.sh did not run, so the count cannot be read"
        tail -5 "$derive_out"
        exit 1
        ;;
esac
if [ "$derive_count" -ne $((cod_rows_ok + 1)) ]; then
    echo "FAIL cell 1b: the planted copy printed $derive_count reads and the tree printed $cod_rows_ok, expected $((cod_rows_ok + 1))"
    exit 1
fi
echo "ok   cell 1b: one more assertion in the copy moved the count to $derive_count, so the figure is read and not pinned"

# ---------------------------------------------------------------- cell 2

tree_out="$scratch/tree.out"
node "$REPO/tools/doc-claims-test.mjs" "$REPO" --cod-rows-ok="$cod_rows_ok" >"$tree_out" 2>&1
tree_rc=$?
cat "$tree_out"
if [ "$tree_rc" -ne 0 ]; then
    echo "FAIL cell 2: the reader exited $tree_rc over the tree"
    fail=1
fi
# declared_names prints the row names the reader declares. A top-level declaration starts at column
# 0; the `row(` call inside `pathRow` is indented and drops out, so one `pathRow` line is one row.
declared_names() {
    awk '/^row\("/ { sub(/^row\("/, ""); sub(/".*/, ""); print; next }
         /^pathRow\("/ { sub(/^pathRow\("/, ""); sub(/".*/, ""); print }' \
        "$REPO/tools/doc-claims-test.mjs"
}

tree_ok=$(grep -c '^ok   ' "$tree_out")
declared=$(declared_names | wc -l | tr -d ' ')
if [ "$declared" -lt 1 ]; then
    echo "FAIL cell 2: no row declaration could be read out of tools/doc-claims-test.mjs, so this gate would grade nothing"
    exit 1
fi
if [ "$tree_ok" -ne "$declared" ]; then
    echo "FAIL cell 2: the reader graded $tree_ok rows over the tree and declares $declared in its own source"
    fail=1
fi
for name in $(declared_names); do
    if ! grep -qE "^(ok   |FAIL )$name\$" "$tree_out"; then
        echo "FAIL cell 2: the reader declares $name and printed no verdict line for it"
        fail=1
    fi
done

# ---------------------------------------------------------------- the plants

cat >"$scratch/plant-manifest.sh" <<'PLANT'
sed -i 's/"test:render":/"test:renderx":/' package.json
PLANT

cat >"$scratch/plant-architecture-path.sh" <<'PLANT'
printf '\nThe canvas renderer is `src/render/absent.js`.\n' >> ARCHITECTURE.md
PLANT

cat >"$scratch/plant-readme-path.sh" <<'PLANT'
printf '\nThe conductor gate is `tools/absent-gate.sh`.\n' >> README.md
PLANT

cat >"$scratch/plant-command-count.sh" <<'PLANT'
sed -i 's/^            resolve_conductor$/            resolve_conductor,\n            planted_command/' src-tauri/src/main.rs
PLANT

cat >"$scratch/plant-job-count.sh" <<'PLANT'
awk '/^  release:/{skip=1} skip && /^  bundle:/{skip=0} !skip' .github/workflows/ci.yml > ci-tmp.yml
mv ci-tmp.yml .github/workflows/ci.yml
PLANT

cat >"$scratch/plant-matrix-count.sh" <<'PLANT'
awk '/^          - name: cod-gateway$/{skip=2} skip>0{skip--; next} {print}' .github/workflows/ci.yml > ci-tmp.yml
mv ci-tmp.yml .github/workflows/ci.yml
PLANT

cat >"$scratch/plant-machine-only.sh" <<'PLANT'
awk '/^  bundle:$/{print "      - name: the planted step"; print "        run: sh tools/nav-front-local.sh"; print ""} {print}' .github/workflows/ci.yml > ci-tmp.yml
mv ci-tmp.yml .github/workflows/ci.yml
PLANT

cat >"$scratch/plant-cod-rows-count.sh" <<'PLANT'
sed -i 's/, 42 reads/, 43 reads/' README.md
PLANT

cat >"$scratch/plant-cod-front-count.sh" <<'PLANT'
sed -i 's/grades eleven rows/grades ten rows/' README.md
PLANT

cat >"$scratch/plant-log-absence-claim.sh" <<'PLANT'
awk '
    !done && /^## What is not implemented$/ { insec = 1; print; next }
    insec && /^## / {
        print "8. The navigation surface is absent: no `src/render/`."
        print ""
        done = 1
    }
    { print }
' WORKLOG.md >worklog-plant.md && mv worklog-plant.md WORKLOG.md
PLANT

# ---------------------------------------------------------------- cells 3 to 11

# control <row-name> <plant-file> <verify> — copy the tree, run the plant, require the plant to be
# visible, run the reader there, and require the named row to be the only failure.
control() {
    k_name="$1"
    k_plant="$2"
    k_verify="$3"
    k_dir="$scratch/$k_name"
    k_out="$scratch/$k_name.out"

    copy_tree "$k_dir" || { echo "FAIL $k_name: the copy of the tree failed"; fail=1; return; }
    if ! ( cd "$k_dir" && sh "$k_plant" ) >"$scratch/$k_name.plant.log" 2>&1; then
        echo "FAIL $k_name: the plant did not run"
        cat "$scratch/$k_name.plant.log"
        fail=1
        return
    fi
    if ! ( cd "$k_dir" && sh -c "$k_verify" ) >/dev/null 2>&1; then
        echo "FAIL $k_name: the plant is not visible in the copy, so its row would not grade the edit"
        fail=1
        return
    fi

    node "$REPO/tools/doc-claims-test.mjs" "$k_dir" --cod-rows-ok="$cod_rows_ok" >"$k_out" 2>&1
    k_rc=$?
    if [ "$k_rc" -eq 0 ]; then
        echo "FAIL $k_name: the reader exited 0 on a copy carrying the planted edit"
        fail=1
        return
    fi

    k_named=$(grep -c "^FAIL $k_name" "$k_out")
    k_other=$(grep '^FAIL ' "$k_out" | grep -vc "^FAIL $k_name")
    k_ok=$(grep -c '^ok   ' "$k_out")
    if [ "$k_named" -ne 1 ] || [ "$k_other" -ne 0 ]; then
        echo "FAIL $k_name: the planted edit moved $k_other row(s) other than the named one"
        grep '^FAIL ' "$k_out"
        fail=1
        return
    fi
    echo "ok   $k_name: the planted edit fails the named row and the other $k_ok rows stay green"
}

control the-manifest-carries-every-script-the-readme-names \
    "$scratch/plant-manifest.sh" \
    'grep -qF "\"test:renderx\":" package.json'

control the-tree-carries-every-path-architecture-names \
    "$scratch/plant-architecture-path.sh" \
    'grep -qF "src/render/absent.js" ARCHITECTURE.md'

control the-tree-carries-every-path-the-readme-names \
    "$scratch/plant-readme-path.sh" \
    'grep -qF "tools/absent-gate.sh" README.md'

control the-binary-registers-the-command-count-the-documents-publish \
    "$scratch/plant-command-count.sh" \
    'grep -qF "planted_command" src-tauri/src/main.rs'

control ci-declares-the-job-count-the-readme-publishes \
    "$scratch/plant-job-count.sh" \
    '! grep -q "^  release:" .github/workflows/ci.yml'

control ci-declares-the-matrix-entry-count-the-readme-publishes \
    "$scratch/plant-matrix-count.sh" \
    '! grep -q "cod-gateway" .github/workflows/ci.yml'

control no-ci-job-runs-the-four-gates-the-readme-calls-machine-only \
    "$scratch/plant-machine-only.sh" \
    'grep -qF "tools/nav-front-local.sh" .github/workflows/ci.yml'

control the-row-count-the-readme-publishes-is-the-count-cod-rows-prints \
    "$scratch/plant-cod-rows-count.sh" \
    'grep -qF "43 reads" README.md'

control the-row-count-the-readme-publishes-is-the-count-cod-front-prints \
    "$scratch/plant-cod-front-count.sh" \
    'grep -qF "grades ten rows" README.md'

control the-log-calls-no-carried-path-absent \
    "$scratch/plant-log-absence-claim.sh" \
    'grep -qF "The navigation surface is absent" WORKLOG.md'

# ---------------------------------------------------------------- verdict

if [ "$fail" -eq 0 ]; then
    echo "PASS document claims: README.md, ARCHITECTURE.md and the standing list in WORKLOG.md state the surface the tree holds, and each of the $declared rows moves on the edit it refuses"
else
    echo "FAIL document claims"
fi
exit "$fail"