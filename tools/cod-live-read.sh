#!/bin/sh
# The live COD read: what a gateway serves at /cod/registry.json, graded through this crate's own rules.
#
# `docs/cod-integration-plan.md` section 7 records what a live conductor read needs: a gateway the
# operator starts, a digest the operator carries, and an instrument of the shape
# `tools/qns-live-read.sh` holds — cells that agree, a count, and a finding for the cell that does not,
# with no hostname printed. This is that instrument. The halves it joins are the fetch, which curl
# does, and the rules, which `crates/cod-client/examples/registry-probe.rs` does: the probe reads a
# document and prints rule labels and counts, and nothing else. A third half calls
# `cod_client::gateway::fetch_registry` itself, through
# `crates/cod-client/examples/gateway-probe.rs`, so the loopback rule, the status rule and the
# framing rule in `crates/cod-client/src/gateway.rs` are read against the live service by the crate
# that owns them rather than by a shell pattern's copy of them.
#
# What it prints: status codes, byte counts, rule labels, pin states and counts. What it never prints:
# the gateway URL, which may name a host; the document, which carries conductor identities; any `cip`,
# domain, address or digest. The digest pin is a claim the operator carries and a log that held it would
# hold the operator's release record, so only its state is read out.
#
# Three control cells carry the sensitivity. The first fetches a path that is certainly not registered and
# requires the same refusal, which separates "this gateway holds no /cod route" from "a /cod route
# exists and is refusing this request"; without it a 400 would be read as the second and reported as a
# defect in the document. The second re-reads the bytes with a pin that is certainly wrong and requires
# `refused`, which separates "the pin passed" from "the pin was not graded at all". The third hands the
# crate's reader a URL whose host is not loopback and requires `not-loopback` with the pin `not-graded`,
# which separates "the crate's reader is the authority over which host this instrument may reach" from
# "the instrument fetched with curl and the crate only parsed the result".
#
# A run with no pin grades the parse and not the verification. That is reported as a cell not reached
# and named in the verdict, never as a pass, because section 3's ruling has the operator type the digest
# into the window and this shell has no window.
#
# It writes nothing outside its scratch directory, which the trap removes. It is not in `npm run check`,
# matching `parity:qns:live`, because it reads a live service.
#
# Usage (from the repository root):
#   sh tools/cod-live-read.sh
# COD_GATEWAY overrides the endpoint the registry is fetched from. The default is 127.0.0.1:47834, the
# port the gateway of `docs/cod-integration-plan.md` section 7 serves `/cod/registry.json` on. The .q
# node on 127.0.0.1:47832 answers that route 400 with `not_a_site_path`, so pointing the override there
# reads the absent-route finding and not a document.
# COD_PIN carries the digest the operator holds, as 64 hex; without it cell 3 is not reached.
# CARGO_TARGET_DIR and TMPDIR are honoured.

set -u
LC_ALL=C
export LC_ALL

GATEWAY=${COD_GATEWAY:-http://127.0.0.1:47834}
PIN=${COD_PIN:-}

for tool in curl node cargo grep sed; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-cod-live.XXXXXX") || exit 1
# shellcheck disable=SC2064
trap 'rm -rf "$scratch"' EXIT INT TERM
if [ -z "${CARGO_TARGET_DIR:-}" ]; then
    CARGO_TARGET_DIR=$scratch/cargo-target
    export CARGO_TARGET_DIR
    echo "note: CARGO_TARGET_DIR was unset, so the probe compiles into $CARGO_TARGET_DIR"
fi

if ! cargo build -p cod-client --example registry-probe --example gateway-probe --locked \
    --features gateway >"$scratch/build.log" 2>&1; then
    echo "FAIL the two probes did not build:"
    tail -12 "$scratch/build.log" | sed 's/^/       /'
    exit 1
fi
probe=$CARGO_TARGET_DIR/debug/examples/registry-probe
[ -x "$probe" ] || { echo "FAIL $probe is missing after a build that reported success"; exit 1; }
gwprobe=$CARGO_TARGET_DIR/debug/examples/gateway-probe
[ -x "$gwprobe" ] || { echo "FAIL $gwprobe is missing after a build that reported success"; exit 1; }

failures=0
graded=0
not_reached=0
ok() { echo "ok   $1"; graded=$((graded + 1)); }
bad() { echo "FAIL $1"; failures=$((failures + 1)); graded=$((graded + 1)); }
skip() { echo "note $1"; not_reached=$((not_reached + 1)); }

# The gateway's authority is graded nowhere here, and that is deliberate. The loopback rule is
# `cod_client::gateway::fetch_registry`'s, and `crates/cod-client/src/gateway.rs` grades it with
# `a_remote_host_is_refused_when_the_url_is_parsed` and `localhost_and_the_ipv6_loopback_address_are_accepted`.
# A shell pattern would be a second copy of that rule in a place no crate read grades, so this
# instrument fetches with curl and applies no authority rule of its own. It does not call
# `fetch_registry`: an authority this instrument accepts is an authority the crate's reader would
# refuse, and the two are not the same gate.

# ── cell 1: the route answers ──────────────────────────────────────────────────────

status=$(curl -s -o "$scratch/registry.json" -D "$scratch/registry.h" -w '%{http_code}' \
    --max-time 10 "$GATEWAY/cod/registry.json" 2>"$scratch/fetch.err") || status=000
bytes=$(wc -c <"$scratch/registry.json" 2>/dev/null | tr -d ' ')
[ -n "$bytes" ] || bytes=0

route_open=0
label=none
if [ "$status" = "200" ] && [ "$bytes" -gt 0 ]; then
    route_open=1
    ok "GET /cod/registry.json answered $status with $bytes bytes"
else
    bad "GET /cod/registry.json answered $status with $bytes bytes, so this run read no document"
    # The refusal body names the router's own label for it. Only that label is read out: the body can
    # carry a document, and a label cannot.
    label=$(sed -n 's/.*"error":"\([a-z_]*\)".*/\1/p' "$scratch/registry.json" 2>/dev/null | head -1)
    [ -n "$label" ] || label="none"
fi

# ── cell 1 control: an unregistered path answers the same refusal ───────────────────
#
# This is what separates the two readings of a refusal. A gateway that registers no /cod route answers
# every unknown path the same way; a gateway that registers one and refuses the request answers this path
# differently. The two answers agreeing is the evidence that cell 1's refusal means the route is absent.

if [ "$route_open" = 1 ]; then
    skip "the absent-path control is not reached: the route answered 200, so there is no refusal to compare"
else
    absent=$(node -e 'process.stdout.write(require("node:crypto").randomBytes(8).toString("hex"))')
    absent_status=$(curl -s -o "$scratch/absent.json" -w '%{http_code}' --max-time 10 \
        "$GATEWAY/cod/$absent" 2>"$scratch/absent.err") || absent_status=000
    absent_label=$(sed -n 's/.*"error":"\([a-z_]*\)".*/\1/p' "$scratch/absent.json" 2>/dev/null | head -1)
    [ -n "$absent_label" ] || absent_label="none"
    if [ "$absent_status" = "$status" ] && [ "$absent_label" = "$label" ]; then
        ok "an unregistered path answers the same $absent_status with the same $absent_label, so cell 1's refusal is the absent-route shape and not a route refusing"
    else
        bad "an unregistered path answered $absent_status with $absent_label while the registry path answered $status with $label, so the two refusals are not the same shape and cell 1's finding is not attributed"
    fi
fi

# ── cell 2: the bytes read through this crate's rules ───────────────────────────────

parsed=0
if [ "$route_open" != 1 ]; then
    skip "the document read is not reached: the route returned no bytes"
else
    "$probe" "$scratch/registry.json" >"$scratch/probe.out" 2>"$scratch/probe.err"
    probe_rc=$?
    if [ "$probe_rc" -ne 0 ]; then
        bad "the probe exited $probe_rc over the bytes the route served, so it could not read them as a document"
    else
        parse=$(sed -n 's/^parse\t\(.*\)$/\1/p' "$scratch/probe.out" | head -1)
        rule=$(sed -n 's/^rule\t\(.*\)$/\1/p' "$scratch/probe.out" | head -1)
        conductors=$(sed -n 's/^conductors\t\([0-9]*\)$/\1/p' "$scratch/probe.out" | head -1)
        ring=$(sed -n 's/^ring\t\(.*\)$/\1/p' "$scratch/probe.out" | head -1)
        doc_bytes=$(sed -n 's/^bytes\t\([0-9]*\)$/\1/p' "$scratch/probe.out" | head -1)
        if [ "$parse" = "pass" ]; then
            parsed=1
            ok "the document parses under this crate's rules: $conductors conductor(s), ring $ring, $doc_bytes bytes as the probe read them"
            if [ "$doc_bytes" = "$bytes" ]; then
                ok "the byte count the probe read equals the count curl wrote, so the document reached the probe whole"
            else
                bad "the probe read $doc_bytes bytes where curl wrote $bytes, so the fetch and the read disagree"
            fi
        else
            bad "the document does not parse: this crate refuses it with $rule"
        fi
    fi
fi

# ── cell 3: the digest pin, and the control that proves it is graded ────────────────
#
# A pin verifies bytes that parsed. A document this crate refuses has no verified reading to compare a
# digest against, so the cell is not reached rather than reported as a mismatch.

if [ "$route_open" != 1 ]; then
    skip "the digest pin is not reached: the route returned no bytes"
elif [ "$parsed" != 1 ]; then
    skip "the digest pin is not reached: the document does not parse, so a pin has nothing to verify"
else
    wrong_pin=$(node -e '
const { createHash } = require("node:crypto");
process.stdout.write(createHash("sha256").update("the bytes this instrument did not fetch").digest("hex"));
')
    "$probe" "$scratch/registry.json" "$wrong_pin" >"$scratch/probe-wrong-pin.out" 2>/dev/null
    wrong_state=$(sed -n 's/^pin\t\(.*\)$/\1/p' "$scratch/probe-wrong-pin.out" | head -1)
    if [ "$wrong_state" = "refused" ]; then
        ok "the same bytes under a pin that is certainly wrong read refused, so the pin is graded and not ignored"
    else
        bad "the same bytes under a certainly wrong pin read $wrong_state, so this run cannot tell a passing pin from an ungraded one"
    fi

    if [ -z "$PIN" ]; then
        skip "no digest pin was supplied, so the verification rule is not graded by this run; COD_PIN carries it as 64 hex"
    elif ! printf '%s' "$PIN" | grep -qE '^[0-9a-f]{64}$'; then
        bad "COD_PIN is not 64 lowercase hex, so it is not a digest this crate can compare"
    else
        "$probe" "$scratch/registry.json" "$PIN" >"$scratch/probe-pin.out" 2>/dev/null
        pin_state=$(sed -n 's/^pin\t\(.*\)$/\1/p' "$scratch/probe-pin.out" | head -1)
        pin_parse=$(sed -n 's/^parse\t\(.*\)$/\1/p' "$scratch/probe-pin.out" | head -1)
        case "$pin_state" in
            pass)
                if [ "$pin_parse" = "pass" ]; then
                    ok "the served bytes match the digest the caller carries, so a substituted row set would have been refused before any row was read"
                else
                    bad "the pin read $pin_state while the parse read $pin_parse, so the two halves of the verified read disagree"
                fi ;;
            refused)
                bad "the served bytes do not match the digest the caller carries: the gateway served a different document than the one verified" ;;
            bad-hex)
                bad "the crate refused the pin as $pin_state, so the hex it carries is not a digest" ;;
            *)
                bad "the probe printed pin state $pin_state, which is not one of the states it documents" ;;
        esac
    fi
fi

# ── cell 4: this crate's own reader against the gateway ─────────────────────────────
#
# Cells 1 to 3 fetch with curl and hand the bytes to `registry-probe`, which reads a file and so
# exercises neither the loopback rule nor the status rule nor the framing rule in
# `crates/cod-client/src/gateway.rs`. This cell calls `fetch_registry` through `gateway-probe`, so
# those rules are the crate's own and not a shell pattern's copy of them. The agreement read compares
# the two probes over the same gateway: one fetched the bytes and one was handed the bytes curl
# wrote, so a difference between their conductor counts or their ring is a difference the fetch made.

gw_pin=""
gw_parse=""
gw_rule=""
gw_conductors=""
gw_ring=""
gw_read=0
if [ "$route_open" != 1 ]; then
    skip "the crate's own reader is not reached: the route returned no bytes"
else
    if [ -n "$PIN" ]; then
        "$gwprobe" "$GATEWAY/cod/registry.json" "$PIN" >"$scratch/gw.out" 2>"$scratch/gw.err"
    else
        "$gwprobe" "$GATEWAY/cod/registry.json" >"$scratch/gw.out" 2>"$scratch/gw.err"
    fi
    gw_rc=$?
    if [ "$gw_rc" -ne 0 ]; then
        bad "the crate's reader exited $gw_rc over the gateway, so it produced no reading"
    else
        gw_pin=$(sed -n 's/^pin\t\(.*\)$/\1/p' "$scratch/gw.out" | head -1)
        gw_parse=$(sed -n 's/^parse\t\(.*\)$/\1/p' "$scratch/gw.out" | head -1)
        gw_rule=$(sed -n 's/^rule\t\(.*\)$/\1/p' "$scratch/gw.out" | head -1)
        gw_conductors=$(sed -n 's/^conductors\t\([0-9]*\)$/\1/p' "$scratch/gw.out" | head -1)
        gw_ring=$(sed -n 's/^ring\t\([0-9]*\)$/\1/p' "$scratch/gw.out" | head -1)
        gw_read=1
        if [ "$gw_parse" = "pass" ]; then
            ok "the crate's own reader fetched the gateway and parsed what it fetched: $gw_conductors conductor(s), ring $gw_ring, pin $gw_pin"
        else
            bad "the crate's own reader refused the gateway with $gw_rule, so no reading of it came from fetch_registry"
        fi
    fi
fi

# The agreement read is its own cell and not a branch inside the one above. A cell that could not be
# reached is named and counted, which is what the verdict line reports; a cell nested inside a branch
# that did not fire leaves the tally with fewer cells than the instrument ran and no reading naming
# the one that is missing.

if [ "$gw_read" != 1 ]; then
    skip "the agreement read is not reached: the crate's own reader produced no reading"
elif [ "$parsed" != 1 ] || [ "$gw_parse" != "pass" ]; then
    skip "the agreement read is not reached: one of the two probes did not parse what it read"
elif [ "$gw_conductors" = "$conductors" ] && [ "$gw_ring" = "$ring" ]; then
    ok "the two probes agree over the same gateway, so the bytes fetch_registry fetched are the bytes curl wrote: $gw_conductors conductor(s) and ring $gw_ring from each"
else
    bad "the two probes disagree over the same gateway: the fetch read $gw_conductors conductor(s) and ring $gw_ring where curl's bytes read $conductors and $ring"
fi

# ── cell 4 control: the authority is the crate's, and it refuses before a socket opens ─
#
# curl would have sent this request. `fetch_registry` refuses a host that is not loopback inside
# `Target::parse`, before `to_socket_addrs` and before any connect, which is the rule section 2 of
# `docs/cod-integration-plan.md` cites at `crates/cod-client/src/gateway.rs:86-87` and the test
# `a_remote_host_is_refused_when_the_url_is_parsed` grades. The address is from the
# documentation-reserved TEST-NET-1 block, already committed in `registry-probe.rs`, and it is not
# printed here. The pin is well-formed and is never compared, because the reader refused the URL
# before it held any body; requiring `not-graded` for it is what shows that ordering.

off_pin=$(node -e '
const { randomBytes } = require("node:crypto");
process.stdout.write(randomBytes(32).toString("hex"));
')
"$gwprobe" "http://192.0.2.1/cod/registry.json" "$off_pin" \
    >"$scratch/gw-off.out" 2>"$scratch/gw-off.err"
off_rc=$?
off_rule=$(sed -n 's/^rule\t\(.*\)$/\1/p' "$scratch/gw-off.out" | head -1)
off_pin_state=$(sed -n 's/^pin\t\(.*\)$/\1/p' "$scratch/gw-off.out" | head -1)
if [ "$off_rc" -eq 0 ] && [ "$off_rule" = "not-loopback" ] && [ "$off_pin_state" = "not-graded" ]; then
    ok "the crate's reader refused a non-loopback URL with the rule $off_rule and the pin $off_pin_state, so no socket opened and the authority over which host this instrument may reach is the crate's and not this shell's"
else
    bad "the crate's reader answered a non-loopback URL with exit $off_rc, rule $off_rule and pin $off_pin_state, so the authority is not the one section 2 of the plan names"
fi

if [ "$failures" -eq 0 ]; then
    if [ "$not_reached" -eq 0 ]; then
        echo "PASS cod live read: $graded cell(s) agree with the gateway"
    else
        echo "PASS cod live read: $graded cell(s) agree with the gateway, and $not_reached cell(s) not reached and named above"
    fi
    exit 0
fi
echo "FAIL cod live read: $failures of $graded graded cell(s) failed, and $not_reached cell(s) not reached"
exit 1
