# HTTQ / HTTQS: Hyper-Text Transport Quantum

The **Lucia Browser** natively supports the **HTTQ** and **HTTQS** protocols, the foundational transport layers of the Nara Web 4.0 ecosystem. These protocols replace traditional TCP/IP addressing with cryptographic identity routing.

## 1. What is HTTQ?
**HTTQ (Hyper-Text Transport Quantum)** is a decentralized, peer-to-peer transport protocol that routes requests based on **Quantum Identity Keys (QIK)** rather than IP addresses.

### Key Features:
- **Identity-Based Routing**: Data is routed securely to a specific cryptographic identity, regardless of its physical location or IP address.
- **Mesh Propagation**: Requests traverse the **AevIP Mesh**, utilizing optimal paths calculated by the **Nara Engine**.
- **Censorship Resistance**: By decoupling content from location, HTTQ ensures data availability even if individual nodes are blocked.

---

## 2. HTTQS (Secure Transport)
**HTTQS** adds an additional layer of end-to-end encryption using **Quantum-Resistant Cryptography (QRC)**.

### Security Model:
- **Handshake**: A Diffie-Hellman key exchange secured by post-quantum algorithms (e.g., Kyber/Dilithium).
- **Session Keys**: Ephemeral keys are generated for each session, ensuring perfect forward secrecy.
- **Privacy**: Traffic analysis is mitigated by **Tansu Relays**, which obfuscate the origin and destination of packets.

---

## 3. URL Structure
Nara Web 4.0 URLs follow this format:

```
httq://[orbital-identity]/[resource-path]
```

- **Scheme**: `httq://` or `httqs://`
- **Orbital Identity**: A `.q` domain (e.g., `wakanda.q`) or a raw public key hash.
- **Resource Path**: Standard path to the requested content or service.

### Example:
`httqs://wakanda.q/manifesto.md`

1.  **Resolution**: The browser queries the **QNS (Quantum Name System)** to resolve `wakanda.q` to its current orbital identity hash.
2.  **Routing**: The request is routed through the mesh to the nearest node hosting that identity.
3.  **Transport**: Data is retrieved securely via HTTQS.

---

## 4. Integration
Lucia handles these protocols natively via the **Nara Engine**. Developers can build dApps that utilize HTTQ without needing to manage the underlying cryptographic complexity.

## 5. COD: Coordinate-On-Demand conductor addressing

Lucia reaches conductor orbitals through COD. A COD read names a key; the
coordinate answers which orbital serves it, in what order to try next. The
implementation is `crates/cod-client` and the coordinate of record is:

```
rendezvous-hrw-fnv1a-fmix32-utf8-u32-weighted
```

### 5.1 The score

For one (key, orbital, weight-slot) triple:

1. Frame the fields as `<slot>` NUL `<cip>` NUL `<key>`, with the slot first.
2. Take FNV-1a/32 over the UTF-8 bytes of that string.
3. Pass the hash through murmur3's `fmix32` finalizer.

The highest score owns the key. Ties break on `cip` ascending, so the order is
total: two peers holding the same row list reach the same answer without
negotiating, without a shared clock and without a coordinator.

Both choices come from measurements of load share. FNV-1a is linear in its final
byte, so a trailing slot made one orbital's slots differ by a constant factor
rather than looking independent, which overstates a weighted orbital's share.
FNV-1a's low bits see mainly the last few key bytes, so sequential keys such as
`share-1`, `share-2` cluster on the same few orbitals; the finalizer spreads them.
Load share is the point of the coordinate, so skew is the defect.

### 5.2 What is part of the address

A row's `cip` and `weight`, and nothing else. A row of weight `w` holds `w` slots,
so it wins about `w` times as many keys. Row order in the list is irrelevant.
Adding or removing a row re-homes about `1/N` of keys. Renaming a `cip` re-homes
every key that row held.

`domain`, `vercel`, `internalCip`, `role` and `name` say how to reach a row. No
score reads them, so moving a deployment between hosts does not move a single key.

### 5.3 Degraded rows

The caller passes a set of qpids and the coordinate skips each row whose `qpid` is
in the set. The mesh's KV degraded list names rows by `cip`, so a client must
translate `cip` to `qpid` before calling. `cod-client` does that once, at parse
time, and `Registry::degraded_qpids` returns the result. A set of `cip` strings
filters nothing.

### 5.4 Registry verification

Row data arrives as a versioned JSON document. `Registry::from_json` refuses a
document that is not version 4, that omits `coordinate` or names a different
scheme, that declares no rows, that repeats a `cip` or a `qpid`, that gives a row
zero weight, that carries a `cip` outside `cip-[a-z0-9]+(-[a-z0-9]+)*` — one or
more alphanumeric segments joined by single hyphens — or a `qpid` outside
`QPID-<digits>`, whose `ring` (when present) is not a permutation of the `cip`
set, or whose `kvDegraded` names a `cip` no row holds.
`Registry::from_json_verified` additionally refuses a document whose sha256 does
not equal the pinned digest.

The community build ships no registry: the row set comes from the operator, or
from a release that recorded a digest. Publishing the row set would publish every
conductor hostname and mesh address in it, so it stays out of this repository.

### 5.5 Checking a second port

`tools/parity-local.sh` evaluates `cod-client` and the mesh's own JavaScript module
over the same synthetic inputs in
`crates/cod-client/testdata/coordinate-vectors.json` and diffs the printed rows.
The script also breaks one rule at a time on the JavaScript side (slot framing,
sort direction, degraded key, weight handling, FNV basis) and requires the diff to
move, so a green run means the read is sensitive and not merely unreached. It
imports a file from the private checkout, so it runs on a maintainer host; CI
grades the Rust side alone.

### 5.6 The shell's route to a conductor

`shell/src/cod.rs` is the code path that uses the coordinate from the browser: it
reads a registry a loopback gateway holds and resolves a share key to the URL the
registry puts that conductor behind. `cod-client` owns every rule that decides
whether a document is one it can honour (§5.4), so nothing is restated there. Two
rules are added, and both are the community edition's:

1. A registry is read only under a digest the caller carries. `fetch_registry`
   accepts no pin at all, and the shell's entry point takes one and has no argument
   that omits it, so a substituted row set is refused before a single row is read.
   This is the consequence of §5.4's last paragraph: a build that ships no registry
   has no other evidence that the bytes a gateway served are the bytes verified.
2. A key the coordinate homes on no conductor reports no home. `CodOutcome::Unhomed`
   is its own variant rather than an empty answer, because a caller that fell back to
   the first row in the document would send the read to a conductor the mesh has
   marked down in `kvDegraded`.

Six rows grade this, and their inputs are the file §5.5 grades, read from
`crates/cod-client/testdata/coordinate-vectors.json` at test time rather than copied
into the module. The file's `cip` values enter a document exactly as the file writes
them: §5.4's grammar admits a hyphen inside the suffix, so `cip-parity-a` is a
registry address this crate reads. It was not before 2026-12-19, when §5.4 stated
`^cip-[a-z0-9]+$` and every document built from the file's rows verbatim was refused
with `BadCip` on the first row, so the documents under test carried each file `cip`
with the characters the grammar refuses removed from the suffix. One row builds a
document from the file's cips with nothing removed, requires the key to resolve to a
cip the file carries, and fails if §5.4's grammar is narrowed again to refuse a
hyphen. The boundary of the grammar is `cod-client`'s own row
`a_cip_with_an_internal_hyphen_parses_and_the_ambiguous_hyphens_are_refused`, which
requires `cip-a--b`, `cip-a-`, `cip--a` and `cip-a-b-` to be refused while
`cip-parity-a` parses. The coordinate's score table is §5.5's read and not this one:
every home here is computed over the file's own cips.

The home each key resolves to is computed independently of `Registry::resolve`, from
`cod_client::hrw` and `slot_count` over the file's own rows and keys, with ties
broken on `cip` ascending as §5.1 states. So a path that returned the first row in the
document would disagree with the row that reads all eight keys the file carries. The
rows also cover the file's degraded cases (the `all-by-qpid` case translated to the
cips the document holds), the file's weight-0 row (refused by name, with the same
rows minus that one parsing), and four non-loopback authorities refused before a
socket opens.

`tools/shell-mutants.sh` breaks each of the two rules once — answering with the first
row of the document, and reading the registry with the pin dropped — and requires the
rows named for each break to fail and no others.

## 6. QNS: name records and the local forwarder

`crates/qns-client` reads `.q` records. A record is a fixed header followed by
variable bodies whose lengths the header states, and the two published versions
differ by one field: `qns_record_v2` carries a 32-byte post-quantum binding
commitment after `sig_len`, which moves every body 32 bytes later. The version
byte decides which table reads the bytes, so the tables are data
(`crates/qns-client/src/layout.rs`) rather than positions repeated at each read,
and a record written for a layout this crate does not carry is refused instead of
read at the wrong offsets. `header_len`, `max_bytes` and the signed-span ceiling
are sums over the field table, not numbers written beside it.

The same crate carries the packet a query travels in. Its schema is
`specs/htq/frame.v2.json` and the table that mirrors it is `FRAME_V2`: eleven
header fields and four bodies — `ttl`, `hop_count`, `compression`,
`content_type_len`/`content_type`, `id_len`/`id`, `created_at`, `from`, `to`,
`payload_len`/`payload` and `sig_len`/`sig`. Its sizes are the same sums over the
same kind of table, so a field that joins it moves the numbers on its own. The
frame declares no digest domain: `qns-native/src/query.rs:226-233` leaves the `id`
and `sig` bodies empty when it builds one, because the record inside an answer is
the signed artifact, so asking this table for a signed span or a verdict on one
answers `unsigned_table` instead of hashing bytes no key was ever meant to cover.
`sig_len` is u16 with a 4 096 ceiling, which is what lets a Dilithium-class
signature travel inside a frame without a version 3 of the layout.

`codec::encode` writes both shapes. It is not a signing path: it derives each
length field from the body it measures, caps every body at its ceiling, runs
`decode`'s checks in `decode`'s order, and restates a signature body as the bytes
that arrived. A caller that states a length which lies about its payload is
refused, and what the function writes is what it reads back with the same fields.

The signature is BIP-340 Schnorr over secp256k1, taken over the header plus every
body except the signature, hashed with the record's own tag. A verification
answers with the rule it hit — `signature_not_64_bytes`, `x_mismatch`, `odd_y`,
`point_at_infinity` and the rest — because the page has to distinguish a signature
some other pinned key really made from bytes no key made at all.

`crates/qns-client/src/query.rs` puts that frame to use. It writes a frame
whose `content_type` is `qns/query`, whose `to` body is the name
asked for, and whose `id` and `sig` bodies are empty; it writes a `qns/answer`
frame around a record too, which is what lets the parity instrument put a fixture
record in front of the querier instead of only in front of the codec. A node names
a publishing key by its QIK: the plain SHA-256 of the 32-byte x-only public key,
the same derivation `user/httq.c:42-44` uses and the same value the running node's
advertisement carries under `key.qik`. `qik` implements it, so an operator pins a
key and the identifier follows.

`interpret` grades what comes back in the order the mesh's querier checks in
(`qns-native/src/query.rs:310-326`): the signature against the pinned keys, then
the name, then a timestamp ahead of the clock by more than two seconds, then
expiry, then the content binding. The order is deliberate. A stamp,
a name and a target are claims the record makes about itself, so bytes no pinned
key signed never reach them: `untrusted` is reported rather than `expired`, and a
refusal page does not argue with a forgery. `trust::verify_record_bytes` applies
the same order to a record that arrives by another route, and a `RecordVerdict`
carries the span and digest a claim was graded on, since a claim is made about
bytes a key was applied to.

`resolve_at` runs the whole exchange and adds one check of its own: it compares
the node's `x-cr8-qns` header with the branch the frame body takes, and reports a
disagreement as `invalid` naming both, because a header that does not match its
body is a finding about the node. On this host the exchange does not complete.
`POST /qns/query` answers 401 from the `cr8-peer-v1` gate, which requires a peer
signature a browser that holds no key does not have, so the route to a name is the
forwarder on `127.0.0.1:47833` and not the node's query endpoint.

### 6.1 Who holds the key

Lucia holds no signing key, by the owner's ruling of 2026-12-14. The operator's
node holds the private half and publishes records; the browser verifies them
against a public key it pins. The consequences are accepted, and all three are
measured:

1. A `.q` name resolves only where the node's local forwarder is running, because
   the browser does not ask the mesh directly. The forwarder answers on
   `127.0.0.1:47833` and the gateway behind it on `127.0.0.1:47832`.
2. With no pinned key the best grade available is `digest`: the bytes match what
   one gateway said it would serve, and nothing more. That is a state the page
   reports, not a fallback that reads as trust.
3. With no signing key the browser cannot use the node's own `POST /qns/query`
   either: that endpoint sits behind the mesh's peer signature gate and answers
   401 to an unsigned frame. The query path in `query.rs` is complete and tested
   against fixtures, and its first live use needs a peer identity the operator
   supplies, which is what the forwarder already holds.

### 6.2 Checking the codec and the querier against the mesh's

`tools/qns-parity-local.sh` runs `crates/qns-client/examples/record-probe.rs` over
the record fixtures under `specs/qns/` and the frame fixtures under `specs/htq/` in
the private checkout and diffs its lines against the expectations
`tools/qschema.mjs` and `tools/qns-sign.mjs` recorded per fixture: the three tables'
sizes, the codec's `OK`/`ERR` line for 51 fixtures and 14 named cases, the `ENC`
line each case records (17 rows, written with every length field zeroed first, so
what a row grades is the encoder deriving a length from its body rather than
repeating one the decode half supplied), the signed span, the tagged digest, the
BIP-340 verdict under each fixture key, and the frame table's `unsigned_table`
answer to both commands that would consume a digest.

The query path is graded by 162 further rows, and every expected value in them is
data the manifests already carry. 144 `query:` rows put each signed record fixture
in an answer frame and read it back through `interpret` under each fixture key at
five clocks the record's own `ttl` and `timestamp` fields set — one second after
issue, the last second before expiry, the expiry second itself, two seconds before
issue (inside the mesh's clock slack) and three (outside it) — plus one row per
record and key that asks for a different name. The record's fields come from the
manifest's recorded span bytes, read at the widths `record.v1.json` and
`record.v2.json` state, so no clock boundary is a number written in the script.
Whether a row resolves or reads `untrusted` comes from the manifest's per-key
verdict. 3 `qik:` rows compare `qik` with the `keys[*].qik` values the signed
manifest publishes, and 15 `answer:` rows read the generator's own frame fixtures
through the querier, expecting the codec rule the frame manifest records, or the
frame's `content_type` body when it decodes.

The same script then rebuilds the crate once per mutant in
`tools/qns-mutate.mjs`, each with one rule broken, and requires
each break to move rows — a mutant that leaves the comparison passing is a rule the
instrument cannot see. Measured on this host: 288 rows agree, and the fourteen
breaks move 28, 28, 41, 28, 49, 181, 4, 6, 161, 4, 4, 4, 24 and 3 rows. Four of
those edits land in `trust.rs`'s lifetime and name checks and one in `query.rs`'s
QIK derivation; the run names their first differing row as
`query:station-a.bin:A:expired`, `query:station-a.bin:A:within-slack`,
`query:station-a.bin:A:wrong-name`, `query:station-a.bin:A:fresh` and `qik:A`,
which is the read showing the query path is graded rather than merely present. Both
halves of that run read the private checkout, so neither runs in CI.

`tools/qns-live-read.sh` needs no checkout. It reads the running node's
`GET /qns/records` advertisement and checks every published record against the
ceilings this crate derives, then asks the forwarder for a name in both request
shapes, and answers 12 cells. How many of them agree is a property of the deployment
the run reads and not of this repository, so no figure below is one the tree promises:
the advertisement's own `recordCount` against the records it lists, every record
inside the v1 ceilings with exactly the signature width between its span and its total
length; an origin-form request refused with `proxy_not_absolute_form`; a published name
forwarded with status 200; the QIK this crate derives from the advertised `key.pubkey`
equal to the `key.qik` the same advertisement publishes; and `POST /qns/query` answered
401 from the peer signature gate, which is the transport finding §6.1's third
consequence records.

`cache-control: no-store` on the advertisement is the cell that failed while this
paragraph was first written. The node binary on this host was then dated 2026-12-03
and that header arrived in the mesh's `qns_records.rs` on 2026-12-04, so the
deployment was older than the contract it is graded against. Reproduced on
2026-12-15 against that deployment, with 11 of 12 and that cell failing; `WORKLOG.md`
carries that run's row.

Read again on 2026-12-19T02:08Z, and all 12 cells agreeing. The node binary on this
host was replaced on 2026-12-18 and sends the header, and the advertisement publishes
a larger record set than the 2026-12-15 run read, its own `recordCount` agreeing with
the records it lists. The earlier cause is therefore closed on this host rather than
worked around, and the cell still reads the header on every run, so a deployment that
drops it again fails the read rather than being described past.

### 6.3 The shell's route to a name

`shell/src/resolve.rs` is the code path that uses the forwarder, and it adds one rule
the crate does not carry: an outcome is either an answer or a transport finding, and
the two never mix. `Outcome::Answered` carries the bytes, the status, what the
forwarder said it did, and `qns-client`'s own grade of those bytes.
`Outcome::Transport` carries the finding's name and no grade, because there were no
bytes to grade. `Outcome::trust_state` returns `None` for a transport finding, so a
panel cannot print a trust state for a name the mesh never answered. A resolver
starts with `Trust::empty()`, which is §6.1's second consequence: the best grade
available is `digest`.

Five rows grade this against a listener on an ephemeral loopback port, and every
expected value in them is read from `qns-client` rather than written in the shell:
the digest header name and the action header name, the state names `digest` and
`mismatch`, the three finding names `proxy_upstream_unreachable`,
`proxy_scheme_unsupported` and `proxy_name_refused`, and the absolute-form request
line the forwarder requires. One of those rows counts the connections the listener
accepted, so a refused address is shown to cost no connection rather than inferred
from a missing response. `tools/shell-mutants.sh` breaks the rule twice — grading an
empty response as though a forwarder had answered it, and dropping the action header
— and requires the rows named for each break to fail and no others.

The resolver is not a method on `Session`: `Session` reads the draw queue through
tokio locks while `Proxy::fetch` is blocking `std::net` I/O, so a command that needs
both runs the fetch on a blocking thread.


---

**See Also**: [ARCHITECTURE.md](ARCHITECTURE.md) for engine details.

---
© 2026 WPWakanda LLC / Aevov AI Technologies.
*Secure the mesh.* 🔒QM
