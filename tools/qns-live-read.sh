#!/bin/sh
# The first live QNS read: what the running node publishes, through the crate's own numbers.
#
# The two loopback services are already wired on this host — `cr8-client` on 47832 answers
# `GET /qns/records`, and the `cr8-qproxy` forwarder on 47833 turns an absolute-form
# `http://<name>.q/` request into that resolution. This script reads both, and grades the
# advertisement against the layout ceilings `qns-client` derives, so a record the browser would
# refuse to decode is caught here rather than on a navigation.
#
# It reads no private checkout: the ceilings come from the probe this repository builds, so the
# comparison is live data against this crate. It writes nothing outside its scratch directory.
#
# Site names on this mesh are production identities. The script prints counts, rule names and status
# codes, and never a name; the harvested name goes into the scratch file that the trap removes.
#
# Usage (from the repository root):
#   sh tools/qns-live-read.sh
# QNS_GATEWAY and QNS_PROXY override the loopback endpoints. CARGO_TARGET_DIR and TMPDIR are honoured.

set -u
LC_ALL=C
export LC_ALL

GATEWAY=${QNS_GATEWAY:-http://127.0.0.1:47832}
FORWARDER=${QNS_PROXY:-http://127.0.0.1:47833}

for tool in curl node cargo grep sed; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FAIL $tool is not on PATH"; exit 1; }
done

scratch=$(mktemp -d "${TMPDIR:-/tmp}/lucia-qns-live.XXXXXX") || exit 1
# shellcheck disable=SC2064
trap 'rm -rf "$scratch"' EXIT INT TERM
if [ -z "${CARGO_TARGET_DIR:-}" ]; then
    CARGO_TARGET_DIR=$scratch/cargo-target
    export CARGO_TARGET_DIR
    echo "note: CARGO_TARGET_DIR was unset, so the probe compiles into $CARGO_TARGET_DIR"
fi

if ! cargo build -p qns-client --example record-probe --locked >"$scratch/build.log" 2>&1; then
    echo "FAIL the record probe did not build:"
    tail -12 "$scratch/build.log" | sed 's/^/       /'
    exit 1
fi
probe=$CARGO_TARGET_DIR/debug/examples/record-probe
[ -x "$probe" ] || { echo "FAIL $probe is missing after a build that reported success"; exit 1; }

printf 'layout\tqns_record_v1\nlayout\tqns_record_v2\n' >"$scratch/ask.tsv"
"$probe" "$scratch/ask.tsv" >"$scratch/tables.tsv" 2>/dev/null || {
    echo "FAIL the probe refused its own layout tables"
    exit 1
}

passes=0
failures=0
graded=0
ok() { echo "ok   $1"; passes=$((passes + 1)); graded=$((graded + 1)); }
bad() { echo "FAIL $1"; failures=$((failures + 1)); graded=$((graded + 1)); }

echo "gateway: $GATEWAY"
echo "forwarder: $FORWARDER"

# ── cell 1: the node answers, and says which key it publishes under ────────────────

status=$(curl -s -o "$scratch/records.json" -D "$scratch/records.h" -w '%{http_code}' \
    --max-time 10 "$GATEWAY/qns/records" 2>"$scratch/records.err") || status=000
if [ "$status" = "200" ] && [ -s "$scratch/records.json" ]; then
    ok "GET /qns/records answered $status with $(wc -c <"$scratch/records.json" | tr -d ' ') bytes"
else
    bad "GET /qns/records answered $status; is cr8-client running on 47832?"
fi
if grep -qi '^cache-control: no-store' "$scratch/records.h" 2>/dev/null; then
    ok "the advertisement is no-store, so a freshness read cannot be served from a cache"
else
    bad "the advertisement is cacheable as deployed: no cache-control: no-store on $GATEWAY/qns/records"
fi

# ── cell 2: every advertised record fits the layout this crate derives ─────────────

verdict=$(node -e '
const fs = require("node:fs");
const [recordsPath, tablesPath] = process.argv.slice(1);
let adv;
try {
    adv = JSON.parse(fs.readFileSync(recordsPath, "utf8"));
} catch (e) {
    process.stdout.write("PARSE cannot read the advertisement: " + e.message);
    process.exit(0);
}
const tables = new Map();
for (const line of fs.readFileSync(tablesPath, "utf8").split("\n")) {
    const p = line.split("\t");
    if (p[0] !== "LAYOUT") continue;
    tables.set(p[1], { header: Number(p[2]), max: Number(p[3]), signedMax: Number(p[4]), sigLen: Number(p[6]) });
}
const recs = Array.isArray(adv.records) ? adv.records : [];
const pubkey = adv.key && adv.key.pubkey ? adv.key.pubkey : "";
const nums = {
    records: recs.length,
    count_field: typeof adv.recordCount === "number" ? adv.recordCount : -1,
    refused: Array.isArray(adv.refused) ? adv.refused.length : -1,
    unattested: Array.isArray(adv.unattested) ? adv.unattested.length : -1,
    key_hex: /^[0-9a-f]{64}$/.test(pubkey) ? 1 : 0,
    oversize: 0,
    bad_span: 0,
    bad_sig: 0,
    unknown_table: 0,
    v1: 0,
    v2: 0,
};
const v2 = tables.get("qns_record_v2");
const v1 = tables.get("qns_record_v1");
if (!v1 || !v2) {
    process.stdout.write("PARSE the probe printed no LAYOUT row for one of the two tables");
    process.exit(0);
}
for (const r of recs) {
    const span = Number(r.span), bytes = Number(r.bytes);
    const t = span > v1.signedMax ? v2 : v1;
    if (!t) { nums.unknown_table += 1; continue; }
    if (t === v2) nums.v2 += 1; else nums.v1 += 1;
    if (bytes > t.max) nums.oversize += 1;
    if (span > t.signedMax) nums.bad_span += 1;
    if (bytes - span !== t.sigLen) nums.bad_sig += 1;
}
process.stdout.write(
    `NUMS ${nums.records} ${nums.count_field} ${nums.refused} ${nums.unattested} ${nums.key_hex} ` +
    `${nums.oversize} ${nums.bad_span} ${nums.bad_sig} ${nums.unknown_table} ${nums.v1} ${nums.v2} ` +
    `${v1 ? v1.max : -1} ${v1 ? v1.signedMax : -1} ${v2 ? v2.max : -1} ${v2 ? v2.signedMax : -1}`
);
' "$scratch/records.json" "$scratch/tables.tsv") || verdict=""

case "$verdict" in
    NUMS\ *) ;;
    *) bad "the advertisement could not be read: ${verdict:-node exited non-zero}" ;;
esac
if [ "${verdict#NUMS }" != "$verdict" ]; then
    set -- $verdict
    advertised=$2; count_field=$3; refused=$4; unattested=$5; keyed=$6
    oversize=$7; bad_span=$8; bad_sig=$9; unknown_table=${10}; n_v1=${11}; n_v2=${12}
    v1_max=${13}; v1_signed=${14}; v2_max=${15}; v2_signed=${16}
    if [ "$advertised" -gt 0 ] && [ "$advertised" = "$count_field" ]; then
        ok "the advertisement lists $advertised records, matching its own recordCount"
    else
        bad "the advertisement lists $advertised records against recordCount $count_field"
    fi
    if [ "$keyed" = "1" ]; then
        ok "it names a 64-hex verifying key, which is what a signed read needs"
    else
        bad "it carries no 64-hex pubkey under key.pubkey, so nothing published here is verifiable"
    fi
    if [ "$refused" = "0" ] && [ "$unattested" = "0" ]; then
        ok "0 refused and 0 unattested names in the publication"
    else
        bad "$refused refused and $unattested unattested name(s) in the publication"
    fi
    if [ "$oversize" = "0" ] && [ "$bad_span" = "0" ] && [ "$bad_sig" = "0" ]; then
        ok "$advertised live record(s) fit the ceilings this crate derives (v1 $v1_signed/$v1_max, v2 $v2_signed/$v2_max) and every one leaves exactly the signature width between span and bytes"
    else
        bad "this crate would refuse live data: $oversize over max_bytes, $bad_span over signed_span, $bad_sig with span+sig != bytes"
    fi
    if [ "$unknown_table" = "0" ]; then
        ok "every record's span length falls inside one of the two tables ($n_v1 v1, $n_v2 v2)"
    else
        bad "$unknown_table record(s) have a span length no table in this crate describes"
    fi
fi

# ── cell 3: the forwarder refuses a request that is not absolute-form ──────────────

origin_status=$(curl -s -o "$scratch/origin.json" -D "$scratch/origin.h" -w '%{http_code}' \
    --max-time 10 "$FORWARDER/" 2>/dev/null) || origin_status=000
if [ "$origin_status" = "400" ] && grep -qi '^x-cr8-proxy: refused' "$scratch/origin.h" 2>/dev/null \
    && grep -q 'proxy_not_absolute_form' "$scratch/origin.json" 2>/dev/null; then
    ok "an origin-form request is refused with proxy_not_absolute_form, as proxy.rs documents"
else
    bad "an origin-form request answered $origin_status without the proxy_not_absolute_form refusal"
fi

# ── cell 4: a published name is reachable through the forwarder ────────────────────

node -e '
const fs = require("node:fs");
const adv = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
const name = (adv.records || []).map((r) => r.name).filter((n) => /\.(q|quantum)$/.test(n || ""))[0] || "";
process.stdout.write(name);
' "$scratch/records.json" >"$scratch/name" 2>/dev/null || : >"$scratch/name"
name=$(cat "$scratch/name")
if [ -z "$name" ]; then
    bad "the advertisement carries no single-label .q or .quantum name to fetch"
else
    fwd_status=$(curl -s -o /dev/null -D "$scratch/fwd.h" -w '%{http_code}' --max-time 15 \
        -x "$FORWARDER" "http://$name/" 2>"$scratch/fwd.err") || fwd_status=000
    if grep -qi '^x-cr8-proxy: forwarded' "$scratch/fwd.h" 2>/dev/null; then
        if [ "$fwd_status" = "200" ]; then
            ok "a published name resolves through $FORWARDER with status $fwd_status and x-cr8-proxy: forwarded"
        else
            bad "the forwarder resolved a published name but answered $fwd_status, not 200"
        fi
    else
        bad "the forwarder did not mark the request forwarded (status $fwd_status)"
    fi
    if grep -qi '^x-cr8-site:' "$scratch/fwd.h" 2>/dev/null; then
        ok "the answer carries the site header the extension reads to label the page"
    else
        bad "the answer carries no x-cr8-site header"
    fi
fi

if [ "$failures" -eq 0 ]; then
    echo "PASS qns live read: $graded cell(s) agree with the running node"
    exit 0
fi
echo "FAIL qns live read: $failures of $graded cells failed"
exit 1
