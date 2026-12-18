#!/bin/sh
# Mutation rows for the browser shell's acceptance criteria.
#
# docs/browser-shell-plan.md section 5 names seven rows a1 to a7. Six of them are
# rules about what the code refuses to do — a1 the cursor advances, a2 a coordinate
# outside the extent is refused rather than moved, a3 a request that reached no
# forwarder reports a transport finding and no trust state, a4 a registry is read only
# under the digest the caller pinned and a key with no home reports no home rather than
# the first row, a6 a draw command the canvas refuses takes the whole payload with it
# rather than leaving a shorter one, a7 the round trip keeps every field — and a test
# that only ever passes
# proves nothing about a refusal. This script breaks each rule in a scratch copy of the
# repository, runs
# `cargo test -p browser-shell` there, and requires the named rows to fail and to be
# the only rows that fail. A mutant that leaves the suite green means the row cannot
# see that rule, which is a defect in the row and not in the mutant.
#
# Four of the mutants below grade rows of `docs/navigation-plan.md` section 6. Two grade the
# shell's address dispatch: a8 that the dispatch reads the scheme as well as the authority, and
# a13 that a refusal never arrives as a family that loads something. Two grade the document
# surface: a10 that every response carries the policy this crate writes rather than an empty
# header, and that the state printed for a served document is the state `qns_client` graded those
# bytes at rather than one the surface chose.
#
# Two more grade rows of `docs/cod-integration-plan.md` section 6, both on the string a bundle command
# returns for a conductor read: a16 that the family it names is one of the three that plan lists, and
# that the string is serialised rather than spliced, because a refusal's state carries the quote
# characters `cod_client::Error`'s `Display` impl puts in it and a `format!`-built reply would then be
# one the page cannot parse.
#
# Nothing is written into the repository. The whole workspace is copied once under a
# scratch directory, every mutant is applied to that copy, and the copy's `shell/src`
# is restored from a digest read of the real one before the next mutant.
#
# The number of tests the control must pass is derived from the sources rather than
# pinned: it is the count of test attributes under `shell/src`, in both the plain
# `#[test]` and `#[tokio::test]` forms, so a test that stops being compiled into the
# target, or one marked `#[ignore]`, fails the run instead of quietly lowering the
# bar this script was written against.
#
# This script does not honour an external CARGO_TARGET_DIR, and that is deliberate.
# Measured 2026-12-15: pointed at a target directory a previous run had left behind,
# the control run of the next invocation linked the previous run's last mutant and
# reported three failing rows on an unmutated copy. A target directory that outlives
# one run is a lever on what the control grades, so every invocation builds into its
# own directory under the scratch root. Within one run the invocations share it,
# which is safe because the engine's dependencies are then compiled once and only
# `browser-shell` rebuilds per mutant.
#
# Usage (from the repository root):
#   sh tools/shell-mutants.sh
# TMPDIR is honoured and should point at the external drive: the tests write their
# QuantumFS directories there, the resolver tests bind ephemeral loopback ports, and
# the scratch root and its target directory sit under it.

set -u
LC_ALL=C
export LC_ALL

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
SHELL_SRC="$REPO/shell/src"

for tool in cargo node mktemp cp tar sha256sum grep; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done
[ -d "$SHELL_SRC" ] || { echo "FAIL $SHELL_SRC not found; run from the repository root"; exit 1; }

source_tests=$(cat "$SHELL_SRC"/*.rs | grep -cE '^[[:space:]]*#\[[A-Za-z_:]*test\][[:space:]]*$')
if [ "$source_tests" -lt 1 ]; then
    echo "FAIL no test attributes found under $SHELL_SRC, so this script would grade nothing"
    exit 1
fi

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-shell-mutants.XXXXXX") || {
    echo "FAIL cannot create a scratch directory"
    exit 1
}
trap 'rm -rf "$scratch"' EXIT INT TERM

work="$scratch/work"
pristine="$scratch/pristine"
target="$scratch/target"
mkdir -p "$work" "$pristine" "$target" || { echo "FAIL cannot lay out $scratch"; exit 1; }

(cd "$REPO" && tar -cf - --exclude=./.git --exclude=./target --exclude=./node_modules .) |
    (cd "$work" && tar -xf -) || { echo "FAIL cannot copy the workspace into $work"; exit 1; }
cp -a "$SHELL_SRC/." "$pristine/" || { echo "FAIL cannot read $SHELL_SRC"; exit 1; }

fail=0

# restore_pristine — put the copy's shell sources back to the real tree's bytes and
# prove it by digest. A restore that drifted would make the next mutant's row
# unattributable, so this refuses rather than continuing. The file list is read from
# the directory rather than typed, so a module added later is covered by the same
# check without an edit here.
restore_pristine() {
    cp -a "$pristine/." "$work/shell/src/" || return 1
    for f in "$SHELL_SRC"/*.rs; do
        base=${f##*/}
        a=$(sha256sum "$SHELL_SRC/$base" | cut -d' ' -f1)
        b=$(sha256sum "$work/shell/src/$base" | cut -d' ' -f1)
        if [ "$a" != "$b" ]; then
            echo "FAIL restore drifted on shell/src/$base"
            return 1
        fi
    done
    return 0
}

# run_suite <label> — run the copy's shell tests, writing the output to a file named
# for the label so a row can be read back after the run.
run_suite() {
    ( cd "$work" && CARGO_TARGET_DIR="$target" TMPDIR="${TMPDIR:-/tmp}" \
        cargo test -p browser-shell --locked ) >"$scratch/$1.out" 2>&1
}

# apply_mutant <file> <from> <to> — an exact substitution that must match once. A
# pattern matching zero or several times is a defect here, because the row it names
# would then grade nothing and the run would still be reported.
apply_mutant() {
    FILE="$work/shell/src/$1" FROM="$2" TO="$3" node -e '
        const fs = require("fs");
        const path = process.env.FILE;
        const src = fs.readFileSync(path, "utf8");
        const from = process.env.FROM;
        const to = process.env.TO;
        const hits = src.split(from).length - 1;
        if (hits !== 1) {
            console.error("the pattern matched " + hits + " times, it must match exactly one");
            process.exit(1);
        }
        fs.writeFileSync(path, src.replace(from, to));
    '
}

# grade_mutant <label> <expected-failures> <row>... — the run must exit non-zero,
# every named row must report FAILED, and no other row may fail.
grade_mutant() {
    label=$1
    expected=$2
    shift 2
    row_fail=0
    for row in "$@"; do
        if ! grep -qF "test $row ... FAILED" "$scratch/$label.out"; then
            echo "FAIL $label: $row did not fail, so the row cannot see the rule"
            row_fail=1
        fi
    done
    moved=$(sed -n 's/^test result: FAILED\. [0-9][0-9]* passed; \([0-9][0-9]*\) failed.*/\1/p' \
        "$scratch/$label.out" | head -1)
    if [ -z "$moved" ]; then
        echo "FAIL $label: the run reported no failed rows, so the mutant did not compile or did not run"
        tail -6 "$scratch/$label.out" | sed 's/^/       /'
        row_fail=1
    elif [ "$moved" != "$expected" ]; then
        echo "FAIL $label: $moved rows failed and $expected were named"
        row_fail=1
    fi
    if [ "$row_fail" -eq 0 ]; then
        echo "ok   $label: $moved rows fail, each named"
    else
        fail=1
    fi
}

echo "control: the unmutated copy at $work"
if ! restore_pristine; then
    exit 1
fi
if ! run_suite control; then
    echo "FAIL control: the suite is not green with an unmutated copy, so nothing below it is a read"
    tail -12 "$scratch/control.out" | sed 's/^/       /'
    exit 1
fi
control_tests=$(sed -n 's/^test result: ok\. \([0-9][0-9]*\) passed.*/\1/p' "$scratch/control.out" | head -1)
if [ "$control_tests" != "$source_tests" ]; then
    echo "FAIL control: read $control_tests passing tests, the sources under shell/src carry $source_tests test attributes"
    exit 1
fi
echo "ok   control: $control_tests of $source_tests tests pass"

# a2 — the refusal. Clamping a coordinate onto the extent turns a refusal into a
# silent move, which is the edit the plan names as the one that breaks a2.
clamp_from=$(cat <<'FROM'
    if (-EXTENT..=EXTENT).contains(&value) {
        Ok(value)
    } else {
        Err(LayoutError::Coordinate { field, value })
    }
FROM
)
clamp_to=$(cat <<'TO'
    let _ = field;
    Ok(value.clamp(-EXTENT, EXTENT))
TO
)
if restore_pristine && apply_mutant layout.rs "$clamp_from" "$clamp_to"; then
    if run_suite clamp-coordinate; then
        echo "FAIL clamp-coordinate: the suite is green with a coordinate clamped onto the extent"
        tail -6 "$scratch/clamp-coordinate.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant clamp-coordinate 3 \
            layout::tests::an_out_of_range_coordinate_is_refused_and_not_moved \
            layout::tests::a_y_beyond_the_extent_is_refused_too \
            wire::tests::a_command_the_canvas_refuses_refuses_the_whole_payload
    fi
else
    echo "FAIL clamp-coordinate: the substitution did not apply to shell/src/layout.rs"
    fail=1
fi

# a1 — the cursor. Reading the whole queue without advancing the cursor makes the
# second read repeat the cards the first run drew.
cursor_from=$(cat <<'FROM'
        let drawn = queue[*cursor..].to_vec();
        *cursor = queue.len();
        drawn
FROM
)
cursor_to=$(cat <<'TO'
        let _ = cursor;
        queue.to_vec()
TO
)
if restore_pristine && apply_mutant session.rs "$cursor_from" "$cursor_to"; then
    if run_suite cursor-does-not-advance; then
        echo "FAIL cursor-does-not-advance: the suite is green with a cursor that never advances"
        tail -6 "$scratch/cursor-does-not-advance.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant cursor-does-not-advance 2 \
            session::tests::three_drawn_cards_arrive_once_through_the_cursor \
            session::tests::a_second_run_appends_to_the_first_rather_than_replacing_it
    fi
else
    echo "FAIL cursor-does-not-advance: the substitution did not apply to shell/src/session.rs"
    fail=1
fi

# a7 — the per-field scan. A placement that carries no colour is the edit that makes
# the round-trip row read short. It also removes the call that grades a colour
# channel, so the channel-refusal row fails with it and the engine row that unwraps
# the colour fails too. The same edit reaches the payload encoder: the row that lists
# the names a card carries requires the colour to be an array, and the row that builds
# an update entry by hand compares it against a created card. One edit, five rows, all
# named here.
colour_from='            color: Some(checked_color(*color)?),'
colour_to='            color: None,'
if restore_pristine && apply_mutant layout.rs "$colour_from" "$colour_to"; then
    if run_suite placement-drops-colour; then
        echo "FAIL placement-drops-colour: the suite is green with a placement that carries no colour"
        tail -6 "$scratch/placement-drops-colour.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant placement-drops-colour 5 \
            layout::tests::the_layout_a_session_drew_round_trips_and_loses_no_field \
            layout::tests::every_op_the_engine_emits_places_inside_the_extent \
            layout::tests::a_colour_channel_outside_the_unit_range_is_refused \
            wire::tests::the_payload_carries_exactly_the_fields_the_renderer_reads \
            wire::tests::an_update_entry_carries_a_null_colour_rather_than_no_colour
    fi
else
    echo "FAIL placement-drops-colour: the substitution did not apply to shell/src/layout.rs"
    fail=1
fi

# a6 — the batch the encoder refuses. Dropping a refused card rather than aborting
# leaves a front-end with four of five cards, which is a layout the engine never drew,
# and the payload would then be shorter instead of absent. The row that grades this
# asserts both halves — that `placements` returns the refusal and that `payload`
# returns no text — and keeps the five accepted cards as its control, so only it
# moves.
drop_from='    commands.iter().map(place).collect()'
drop_to='    Ok(commands.iter().filter_map(|c| place(c).ok()).collect())'
if restore_pristine && apply_mutant wire.rs "$drop_from" "$drop_to"; then
    if run_suite refused-card-dropped; then
        echo "FAIL refused-card-dropped: the suite is green with a payload that drops the card the canvas refused"
        tail -6 "$scratch/refused-card-dropped.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant refused-card-dropped 1 \
            wire::tests::a_command_the_canvas_refuses_refuses_the_whole_payload
    fi
else
    echo "FAIL refused-card-dropped: the substitution did not apply to shell/src/wire.rs"
    fail=1
fi

# a3 — the transport finding. Grading an empty response as though a forwarder had
# answered it turns "nothing was listening" into a trust state about bytes never
# received, which is the claim the row refuses. Four rows read that branch: the one
# with no listener, the one whose addresses are refused before a connection, the
# navigation row that hands every refusal to `Proxy::fetch` and requires the state it
# named to be the state the crate returned, and the surface row that requires a refusal
# rather than a body when nothing was listening. A refusal reported as an answer would let
# those rows print a trust state for bytes they never asked for.
transport_from='            Err(e) => Outcome::Transport(e),'
transport_to=$(cat <<'TO'
            Err(_) => Outcome::Answered {
                status: 0,
                content_type: None,
                proxy_action: None,
                body: Vec::new(),
                verdict: Box::new(self.grade(
                    url,
                    &qns_client::proxy::Response {
                        status: 0,
                        headers: qns_client::trust::Headers(vec![]),
                        body: Vec::new(),
                    },
                )),
            },
TO
)
if restore_pristine && apply_mutant resolve.rs "$transport_from" "$transport_to"; then
    if run_suite transport-becomes-answer; then
        echo "FAIL transport-becomes-answer: the suite is green with a transport finding graded as an answer"
        tail -6 "$scratch/transport-becomes-answer.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant transport-becomes-answer 4 \
            resolve::tests::with_no_forwarder_listening_the_outcome_carries_no_trust_state \
            resolve::tests::an_address_the_forwarder_would_refuse_never_reaches_a_connection \
            navigate::tests::every_refusal_names_the_state_the_forwarder_would_have_returned \
            surface::tests::a_mesh_address_with_no_forwarder_listening_is_a_refusal_rather_than_an_empty_document
    fi
else
    echo "FAIL transport-becomes-answer: the substitution did not apply to shell/src/resolve.rs"
    fail=1
fi

# a3 — the action header. A resolver that drops what the forwarder said it did cannot
# tell a forwarded answer from a refused one, which is the field the panel reads.
action_from='                proxy_action: resp.proxy_action().map(str::to_string),'
action_to='                proxy_action: None,'
if restore_pristine && apply_mutant resolve.rs "$action_from" "$action_to"; then
    if run_suite proxy-action-lost; then
        echo "FAIL proxy-action-lost: the suite is green with the forwarder's own action dropped"
        tail -6 "$scratch/proxy-action-lost.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant proxy-action-lost 1 \
            resolve::tests::a_name_answers_when_a_loopback_forwarder_is_listening
    fi
else
    echo "FAIL proxy-action-lost: the substitution did not apply to shell/src/resolve.rs"
    fail=1
fi

# a4 — the home. Answering with the first row in the document instead of the row the
# coordinate names sends a read to a conductor it did not pick, and it also answers a
# key whose every row is degraded, which is the second half of the same rule.
home_from=$(cat <<'FROM'
    match reg.resolve(key) {
        Some(c) => CodOutcome::Resolved {
FROM
)
home_to=$(cat <<'TO'
    let picked = reg.conductors.first();
    match picked {
        Some(c) => CodOutcome::Resolved {
TO
)
if restore_pristine && apply_mutant cod.rs "$home_from" "$home_to"; then
    if run_suite home-is-the-first-row; then
        echo "FAIL home-is-the-first-row: the suite is green with the first row answering every key"
        tail -6 "$scratch/home-is-the-first-row.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant home-is-the-first-row 2 \
            cod::tests::a_key_resolves_to_the_conductor_url_the_coordinate_names \
            cod::tests::every_row_degraded_reports_no_home_rather_than_the_first_row
    fi
else
    echo "FAIL home-is-the-first-row: the substitution did not apply to shell/src/cod.rs"
    fail=1
fi

# a4 — the pin. Reading the registry with no digest turns a substituted row set into an
# answer, which is the one thing the community edition's digest exists to prevent: the
# build ships no registry of its own, so the bytes a gateway served are otherwise
# verified against nothing.
pin_from='    match fetch_registry(url, Some(pin)) {'
pin_to=$(cat <<'TO'
    let _ = pin;
    match fetch_registry(url, None) {
TO
)
if restore_pristine && apply_mutant cod.rs "$pin_from" "$pin_to"; then
    if run_suite pin-ignored; then
        echo "FAIL pin-ignored: the suite is green with the digest pin dropped"
        tail -6 "$scratch/pin-ignored.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant pin-ignored 1 \
            cod::tests::a_substituted_registry_is_refused_by_its_digest
    fi
else
    echo "FAIL pin-ignored: the substitution did not apply to shell/src/cod.rs"
    fail=1
fi

# a16 of `docs/cod-integration-plan.md` — the family value. The string a bundle command returns names
# one of three families, and the front-end reads that name rather than guessing at the variant. Renaming
# one is the edit that makes the page print a family it has no row for.
family_from='("resolved", cip.clone(), String::new()),'
family_to='("resolvedx", cip.clone(), String::new()),'
if restore_pristine && apply_mutant cod.rs "$family_from" "$family_to"; then
    if run_suite cod-outcome-family-renamed; then
        echo "FAIL cod-outcome-family-renamed: the suite is green with a family value the plan does not name"
        tail -6 "$scratch/cod-outcome-family-renamed.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant cod-outcome-family-renamed 1 \
            cod::tests::the_string_a_command_returns_carries_three_fields_and_no_document_text
    fi
else
    echo "FAIL cod-outcome-family-renamed: the substitution did not apply to shell/src/cod.rs"
    fail=1
fi

# a16 of `docs/cod-integration-plan.md` — the serialiser. Building the reply with `format!` is the
# spelling this function's own doc comment refuses: a refusal's state is what `cod_client::Error`'s
# `Display` renders, and ten of its nineteen branches carry a literal quote character — eight of them
# debug-formatting a value and two quoting a field name. Spliced into a quoted field those quotes end
# the field early, so one row moves: the one that parses every variant.
serial_from='    serde_json::json!({ "family": family, "cip": cip, "state": state }).to_string()'
serial_to='    format!(r#"{{"family":"{family}","cip":"{cip}","state":"{state}"}}"#)'
if restore_pristine && apply_mutant cod.rs "$serial_from" "$serial_to"; then
    if run_suite cod-outcome-built-by-format; then
        echo "FAIL cod-outcome-built-by-format: the suite is green with a reply spliced by format!"
        tail -6 "$scratch/cod-outcome-built-by-format.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant cod-outcome-built-by-format 1 \
            cod::tests::the_string_a_command_returns_carries_three_fields_and_no_document_text
    fi
else
    echo "FAIL cod-outcome-built-by-format: the substitution did not apply to shell/src/cod.rs"
    fail=1
fi

# a8 — the authority alone. `Resolver::owns` reads `Target`'s authority and never the scheme, so
# a dispatch that asked only that question routes `https://station.q/` to the mesh family and then
# reports no finding for it, which is the edit `docs/navigation-plan.md` section 6 names as the one
# that breaks a8. Three rows move: the one that reads the disagreement between `owns` and the
# dispatch, the one that hands every refusal to the crate which owns the rule and requires the
# two names to agree, and the one that reads the string a command returns for `https://station.q/`
# and requires it to carry the state the dispatch named. The third moved with task #32, which added
# that row: it lists the same addresses as refusals, so a dispatch that answers `https://station.q/`
# with the mesh family leaves it reading `None` from `Family::refusal` and panicking on the address
# that loads nothing. CI run 50385470644 over cb8ffcb read this cell at "3 rows failed and 2 were
# named", which is the read that named the third row here.
authority_from=$(cat <<'FROM'
    if resolver.proxy().canonical_host(&target.authority).is_some() {
        return if forwarder_accepts_scheme(scheme) {
            Family::Mesh
        } else {
            Family::Refused {
                state: ProxyError::SchemeUnsupported.name(),
            }
        };
    }
FROM
)
authority_to=$(cat <<'TO'
    if resolver.proxy().canonical_host(&target.authority).is_some() {
        return Family::Mesh;
    }
TO
)
if restore_pristine && apply_mutant navigate.rs "$authority_from" "$authority_to"; then
    if run_suite authority-only-dispatch; then
        echo "FAIL authority-only-dispatch: the suite is green with a dispatch that reads the authority alone"
        tail -6 "$scratch/authority-only-dispatch.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant authority-only-dispatch 3 \
            navigate::tests::a_registry_name_typed_with_https_is_refused_rather_than_rewritten \
            navigate::tests::every_refusal_names_the_state_the_forwarder_would_have_returned \
            navigate::tests::the_string_a_command_returns_carries_the_name_and_the_state_the_dispatch_named
    fi
else
    echo "FAIL authority-only-dispatch: the substitution did not apply to shell/src/navigate.rs"
    fail=1
fi

# a13 — the refusal becomes a navigation. A webview that also accepted `httq` and `httqs` would
# route a name the forwarder refuses into a window that loads nothing and reports no state, which
# is the shape a13 refuses: a refusal returned as though it had loaded. Two rows move, the one
# that reads those addresses as refusals and the agreement row.
webview_from='matches!(scheme, "http" | "https")'
webview_to='matches!(scheme, "http" | "https" | "httq" | "httqs")'
if restore_pristine && apply_mutant navigate.rs "$webview_from" "$webview_to"; then
    if run_suite refusal-becomes-a-navigation; then
        echo "FAIL refusal-becomes-a-navigation: the suite is green with a refusal routed to the webview family"
        tail -6 "$scratch/refusal-becomes-a-navigation.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant refusal-becomes-a-navigation 2 \
            navigate::tests::a_name_the_forwarder_would_refuse_is_not_handed_to_the_webview \
            navigate::tests::every_refusal_names_the_state_the_forwarder_would_have_returned
    fi
else
    echo "FAIL refusal-becomes-a-navigation: the substitution did not apply to shell/src/navigate.rs"
    fail=1
fi

# a10 — the policy is present but empty. A response whose `content-security-policy` header carries
# no value reads as present to a caller that checks only for the name, and the served document then
# runs with no policy, which is weaker than the position the app page is in under
# `src-tauri/tauri.conf.json:20`. One row moves: the one that reads the header off the response
# rather than off the constant beside it.
policy_from='                headers.push(("content-security-policy", CSP.to_string()));'
policy_to='                headers.push(("content-security-policy", String::new()));'
if restore_pristine && apply_mutant surface.rs "$policy_from" "$policy_to"; then
    if run_suite document-surface-serves-an-empty-policy; then
        echo "FAIL document-surface-serves-an-empty-policy: the suite is green with a policy header that carries no value"
        tail -6 "$scratch/document-surface-serves-an-empty-policy.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant document-surface-serves-an-empty-policy 1 \
            surface::tests::every_response_the_surface_returns_carries_a_policy
    fi
else
    echo "FAIL document-surface-serves-an-empty-policy: the substitution did not apply to shell/src/surface.rs"
    fail=1
fi

# The state printed for a served document is the state graded. `Resolver::fetch` grades the bytes
# the forwarder sent and returns that verdict; a surface that wrote a state of its own would report
# a finding about bytes it never read, which is the shape row a3 of `docs/browser-shell-plan.md`
# makes impossible for a transport finding and this makes impossible for a served document.
# One row moves: the one that reads the state off the response.
trust_from='                    trust: verdict.state.name(),'
trust_to='                    trust: "unsigned",'
if restore_pristine && apply_mutant surface.rs "$trust_from" "$trust_to"; then
    if run_suite the-surface-prints-a-state-it-did-not-grade; then
        echo "FAIL the-surface-prints-a-state-it-did-not-grade: the suite is green with a state the grade never returned"
        tail -6 "$scratch/the-surface-prints-a-state-it-did-not-grade.out" | sed 's/^/       /'
        fail=1
    else
        grade_mutant the-surface-prints-a-state-it-did-not-grade 1 \
            surface::tests::one_mesh_address_costs_one_connection_and_serves_the_bytes_the_forwarder_read
    fi
else
    echo "FAIL the-surface-prints-a-state-it-did-not-grade: the substitution did not apply to shell/src/surface.rs"
    fail=1
fi

if [ "$fail" -eq 0 ]; then
    echo "PASS shell mutants: the control passes $control_tests of $source_tests tests and each mutant moves exactly the rows named"
else
    echo "FAIL shell mutants"
fi

# The verdict has to reach the caller: `npm run check` chains this script, and the block above ends in
# an `echo`, so a run that printed FAIL exited 0 and the chain went on. This line makes the same flag
# the exit status.
[ "$fail" -eq 0 ] || exit 1
exit "$fail"