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

---

**See Also**: [ARCHITECTURE.md](ARCHITECTURE.md) for engine details.

---
© 2026 WPWakanda LLC / Aevov AI Technologies.
*Secure the mesh.* 🔒QM
