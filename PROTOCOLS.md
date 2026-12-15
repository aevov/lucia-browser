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
zero weight, that carries a `cip` outside `cip-[a-z0-9]+` or a `qpid` outside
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

### 6.1 Who holds the key

Lucia holds no signing key, by the owner's ruling of 2026-12-14. The operator's
node holds the private half and publishes records; the browser verifies them
against a public key it pins. The consequences are both accepted:

1. A `.q` name resolves only where the node's local forwarder is running, because
   the browser does not ask the mesh directly. The forwarder answers on
   `127.0.0.1:47833` and the gateway behind it on `127.0.0.1:47832`.
2. With no pinned key the best grade available is `digest`: the bytes match what
   one gateway said it would serve, and nothing more. That is a state the page
   reports, not a fallback that reads as trust.

### 6.2 Checking this codec against the mesh's

`tools/qns-parity-local.sh` runs `crates/qns-client/examples/record-probe.rs` over
the record fixtures under `specs/qns/` and the frame fixtures under `specs/htq/` in
the private checkout and diffs its lines against the expectations
`tools/qschema.mjs` and `tools/qns-sign.mjs` recorded per fixture: the three tables'
sizes, the codec's `OK`/`ERR` line for 51 fixtures and 14 named cases, the `ENC`
line each case records (17 rows, written with every length field zeroed first, so
what a row grades is the encoder deriving a length from its body rather than
repeating one the decode half supplied), the signed span, the tagged digest, the
BIP-340 verdict under each fixture key, and the frame table's `unsigned_table`
answer to both commands that would consume a digest. It then rebuilds the crate
once per mutant in `tools/qns-mutate.mjs`, each with one rule broken, and requires
each break to move rows — a mutant that leaves parity green is a rule the instrument
cannot see. Measured on this host: 126 rows agree, and the nine breaks move 3, 4, 4,
4, 4, 17, 17, 25 and 61 rows. Two of them move frame rows: the charset break moves
2 and the derived-length break moves 5, which is the read that shows the frame set
is graded rather than merely present. Both scripts read the private checkout, so
neither runs in CI.

`tools/qns-live-read.sh` needs no checkout. It reads the running node's
`GET /qns/records` advertisement and checks every published record against the
ceilings this crate derives, then asks the forwarder for a name in both request
shapes. Measured on this host: 28 records, all inside the v1 ceilings, each with
exactly the signature width between its span and its total length; an origin-form
request refused with `proxy_not_absolute_form`; a published name forwarded with
status 200. The one cell that fails is `cache-control: no-store` on the
advertisement — the node binary on this host is dated 2026-12-03 and that header
arrived in the mesh's `qns_records.rs` on 2026-12-04, so the deployment is older
than the contract it is graded against.

---

**See Also**: [ARCHITECTURE.md](ARCHITECTURE.md) for engine details.

---
© 2026 WPWakanda LLC / Aevov AI Technologies.
*Secure the mesh.* 🔒QM
