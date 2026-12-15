#!/bin/sh
# Acceptance row a6: does the front-end's card renderer read the payload the Rust command
# writes, field for field?
#
#   sh tools/shell-render-local.sh
#
# The graded chain is three links long. `cargo run -p browser-shell --example draw_json`
# writes the payload `browser_shell::payload` produced; `src/render/cards.js` turns that
# payload into paint instructions; `tools/shell-render-test.mjs` compares the two and prints
# one row per property. This script runs the chain on an unedited copy, then breaks it in
# five places — four in the renderer, one in the crate — and requires the rows named for each
# break to fail and no others to. A row that stays green while its own input is wrong grades
# nothing, so the run reports the number of rows it moved as well as the number it passed.
#
# Three cells are not renderer edits:
#
#   - `renames-a-serialised-field` puts a `#[serde(rename)]` on one field of `Placement` in
#     a scratch copy of the crate and re-emits the payload. This is the Rust half of the
#     boundary: it is what makes the claim "the rows fail when the two sides disagree" a
#     read rather than an assertion. A row can only report that disagreement if it first
#     requires the name it grades to be present in the payload, so every behavioural row in
#     tools/shell-render-test.mjs checks its own input before it compares.
#   - `the-page-loads-the-graded-renderer` and `the-binary-names-no-card-field` are greps over
#     the tree. The first asks that the script tags reach the file under test; the second
#     counts the payload's field names inside `src-tauri/src`, where the binary is supposed to
#     hand over the library's string untouched. A field name appearing there means a third
#     place decided the wire form, which is the shape this whole split exists to avoid.
#
# Nothing is written into the repository. The workspace is copied once under a scratch
# directory and every edit is applied there. This script does not honour an external
# CARGO_TARGET_DIR, for the reason recorded in the header of tools/shell-mutants.sh: a
# target directory that outlives one run is a lever on what the control grades.
#
# TMPDIR is honoured and should point at the external drive: the scratch workspace, its
# target directory and the example's QuantumFS store all live under it.

set -u
LC_ALL=C
export LC_ALL

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

for tool in cargo node mktemp cp tar grep sed; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done

for path in src/render/cards.js src/index.html src/main.js src-tauri/src shell/src; do
    [ -e "$REPO/$path" ] || { echo "FAIL $REPO/$path is not in the tree, so this gate would grade nothing"; exit 1; }
done

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-shell-render.XXXXXX") || {
    echo "FAIL cannot create a scratch directory"
    exit 1
}
trap 'rm -rf "$scratch"' EXIT INT TERM

work="$scratch/work"
target="$scratch/target"
pristine="$scratch/pristine"
mkdir -p "$work" "$target" "$pristine" || { echo "FAIL cannot lay out $scratch"; exit 1; }

(cd "$REPO" && tar -cf - --exclude=./.git --exclude=./target --exclude=./node_modules .) |
    (cd "$work" && tar -xf -) || { echo "FAIL cannot copy the workspace into $work"; exit 1; }
cp -a "$work/src/render/cards.js" "$pristine/cards.js" || { echo "FAIL cannot read the renderer"; exit 1; }
cp -a "$work/shell/src/layout.rs" "$pristine/layout.rs" || { echo "FAIL cannot read the layout module"; exit 1; }

fail=0

# record_rows <file> — the FAIL lines one run printed, one name per line.
record_rows() {
    sed -n 's/^FAIL \([a-z0-9_-]*\).*/\1/p' "$1"
}

# run_test <label> <renderer> <payload> <report> — grade one renderer copy, keeping its
# output in a file named for the label.
run_test() {
    ( cd "$REPO" && node tools/shell-render-test.mjs "$2" "$3" "$4" ) >"$scratch/$1.out" 2>&1
}

# check_rows <label> <expected-count> <row>... — the run must print a FAIL line for every
# named row, and for no other row.
check_rows() {
    label=$1
    expected=$2
    shift 2
    moved=$(record_rows "$scratch/$label.out" | sort -u | tr '\n' ' ')
    count=$(record_rows "$scratch/$label.out" | grep -c .)
    missing=
    for row in "$@"; do
        grep -q "^$row\$" "$scratch/$label.rows" || missing="$missing $row"
    done
    if [ -n "$missing" ]; then
        echo "FAIL $label: no row reported a failure for$missing"
        fail=1
    elif [ "$count" != "$expected" ]; then
        echo "FAIL $label: $count rows failed and $expected were named ($moved)"
        fail=1
    else
        echo "ok   $label: $count rows fail, each named"
    fi
}

# apply_edit <file> <from> <to> — an exact substitution that must match once, so a pattern
# that matches twice or not at all fails the run instead of grading nothing.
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

restore_renderer() {
    cp -a "$pristine/cards.js" "$work/src/render/cards.js"
}

restore_layout() {
    cp -a "$pristine/layout.rs" "$work/shell/src/layout.rs"
}

emit_payload() {
    ( cd "$work" && CARGO_TARGET_DIR="$target" TMPDIR="${TMPDIR:-/tmp}" \
        cargo run -q --example draw_json --locked ) >"$scratch/$1.json" 2>"$scratch/$1.err"
}

echo "scratch: $scratch"

# Cell 1 — the chain of script tags reaches the renderer this gate grades. `src/index.html`
# loads `src/main.js`, and that module is what imports `src/render/cards.js`, so the two
# files are checked as the two links they are rather than for the same string.
if grep -qF './render/cards.js' "$REPO/src/main.js" && grep -qF './main.js' "$REPO/src/index.html"; then
    echo "ok   the-page-loads-the-graded-renderer: index.html loads main.js and main.js imports the renderer under test"
else
    main_line=$(grep -cF './render/cards.js' "$REPO/src/main.js")
    page_line=$(grep -cF './main.js' "$REPO/src/index.html")
    echo "FAIL the-page-loads-the-graded-renderer: main.js names ./render/cards.js $main_line times, index.html names ./main.js $page_line times, and each must name the other once"
    fail=1
fi

# Cell 2 — the binary hands over the library's string untouched. The grep's opposite is the
# renderer: the same pattern must match there, so a run where the pattern matches nothing
# anywhere reports a pass it did not grade.
binary_names=$(grep -REwn 'color|resonance|placement|extent|cards' "$REPO"/src-tauri/src/*.rs | wc -l)
renderer_names=$(grep -Ewn 'color|resonance|placement|extent|cards' "$REPO"/src/render/cards.js | wc -l)
if [ "$binary_names" = "0" ] && [ "$renderer_names" -gt 0 ]; then
    echo "ok   the-binary-names-no-card-field: 0 matching lines in src-tauri/src, $renderer_names in the renderer"
else
    echo "FAIL the-binary-names-no-card-field: $binary_names matching lines in src-tauri/src, $renderer_names in the renderer"
    grep -REwn 'color|resonance|placement|extent|cards' "$REPO"/src-tauri/src/*.rs | sed 's/^/       /'
    fail=1
fi

# Cell 3 — the control. Build the example, emit the payload, and require every row green.
echo "control: building the example in $work"
if ! emit_payload control; then
    echo "FAIL control: the example did not run"
    tail -8 "$scratch/control.err" | sed 's/^/       /'
    exit 1
fi
run_test control "$work/src/render/cards.js" "$scratch/control.json" "$scratch/control.err"
control_rc=$?
record_rows "$scratch/control.out" >"$scratch/control.rows"
graded=$(grep -cE '^(ok|FAIL) ' "$scratch/control.out")
if [ "$control_rc" != "0" ] || [ "$graded" = "0" ]; then
    echo "FAIL control: the unedited renderer does not pass the rows"
    sed -n '1,20p' "$scratch/control.out" | sed 's/^/       /'
    exit 1
fi
echo "ok   control: $graded rows pass on the unedited renderer"
sed -n 's/^ok   \(.*\)/       row \1/p' "$scratch/control.out"

# Cell 4 — the renderer reads a name the payload does not carry.
restore_renderer
if apply_edit "$work/src/render/cards.js" 'String(entry.resonance)' 'String(entry.strength)'; then
    run_test reads-a-renamed-resonance "$work/src/render/cards.js" "$scratch/control.json" "$scratch/control.err"
    record_rows "$scratch/reads-a-renamed-resonance.out" >"$scratch/reads-a-renamed-resonance.rows"
    check_rows reads-a-renamed-resonance 1 the_resonance_reaches_the_stylesheet_as_a_number
else
    echo "FAIL reads-a-renamed-resonance: the substitution did not apply to the renderer"
    fail=1
fi

# Cell 5 — the colour scale. The mapping is one channel of the payload times 255; a
# renderer that scales it differently paints a colour the engine never declared.
restore_renderer
if apply_edit "$work/src/render/cards.js" 'Math.round(value * 255)' 'Math.round(value * 2.55)'; then
    run_test scales-a-colour-channel "$work/src/render/cards.js" "$scratch/control.json" "$scratch/control.err"
    record_rows "$scratch/scales-a-colour-channel.out" >"$scratch/scales-a-colour-channel.rows"
    check_rows scales-a-colour-channel 1 each_painted_background_is_the_payload_triple
else
    echo "FAIL scales-a-colour-channel: the substitution did not apply to the renderer"
    fail=1
fi

# Cell 6 — the axes. A card whose left comes from its y coordinate is a card in the wrong
# place, and only the projection row can see it.
restore_renderer
if apply_edit "$work/src/render/cards.js" 'left: position(entry.x, extent),' 'left: position(entry.y, extent),'; then
    run_test projects-one-axis-twice "$work/src/render/cards.js" "$scratch/control.json" "$scratch/control.err"
    record_rows "$scratch/projects-one-axis-twice.out" >"$scratch/projects-one-axis-twice.rows"
    check_rows projects-one-axis-twice 1 each_painted_position_is_the_payload_coordinate
else
    echo "FAIL projects-one-axis-twice: the substitution did not apply to the renderer"
    fail=1
fi

# Cell 7 — the colourless branch. Choosing on the wrong field still paints every created
# card correctly, so only the update row can see it: that is what makes the branch graded
# rather than merely present.
restore_renderer
if apply_edit "$work/src/render/cards.js" 'if (entry.color !== null) {' 'if (entry.resonance !== null) {'; then
    run_test paints-a-missing-colour "$work/src/render/cards.js" "$scratch/control.json" "$scratch/control.err"
    record_rows "$scratch/paints-a-missing-colour.out" >"$scratch/paints-a-missing-colour.rows"
    check_rows paints-a-missing-colour 1 a_card_without_a_colour_paints_no_background
else
    echo "FAIL paints-a-missing-colour: the substitution did not apply to the renderer"
    fail=1
fi

# Cell 8 — the Rust half of the boundary. One serialised name changes in a scratch copy of
# the crate, the payload is re-emitted, and the rows that read that name must report the
# disagreement.
restore_renderer
if apply_edit "$work/shell/src/layout.rs" '    pub resonance: f32,' '    #[serde(rename = "q")]
    pub resonance: f32,'; then
    if ! emit_payload renamed; then
        echo "FAIL renames-a-serialised-field: the edited crate did not build"
        tail -8 "$scratch/renamed.err" | sed 's/^/       /'
        fail=1
    else
        run_test renames-a-serialised-field "$work/src/render/cards.js" "$scratch/renamed.json" "$scratch/renamed.err"
        record_rows "$scratch/renames-a-serialised-field.out" >"$scratch/renames-a-serialised-field.rows"
        check_rows renames-a-serialised-field 2 \
            every_card_carries_the_five_names_the_renderer_reads \
            the_resonance_reaches_the_stylesheet_as_a_number
    fi
else
    echo "FAIL renames-a-serialised-field: the substitution did not apply to shell/src/layout.rs"
    fail=1
fi

restore_renderer
restore_layout

if [ "$fail" -eq 0 ]; then
    echo "PASS shell render: $graded rows pass on the control and each break moves the rows named for it"
else
    echo "FAIL shell render"
fi
exit "$fail"
