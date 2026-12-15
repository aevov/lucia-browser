// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC

//! Asking a node for a name in the frame the mesh puts on the wire.
//!
//! [`crate::proxy`] reaches a page through the operator's forwarder and grades the HTTP answer. This
//! module is the other half of the same path: one `httq_frame_v2` in, one frame back, with the record
//! inside that frame as the thing under test. The frame itself carries no signature — see
//! [`crate::layout::FRAME_V2`]'s note on its empty digest domain — so a resolution is graded by what
//! the record says and by which pinned key made its signature.
//!
//! Three states stay separate because an operator reads them differently:
//!
//! * `refused` — the node heard the query and says the name is not its to answer;
//! * `untrusted` — something answered, with bytes the pinned key did not sign;
//! * `transport` — nothing answered, or the answer never became a frame.
//!
//! A fourth distinction belongs to the querier rather than to the record: an answer whose frame and
//! HTTP header disagree about which branch they are is a transport finding, not a naming one, so
//! [`resolve_at`] reports it as `invalid` with both readings in the message instead of trusting
//! either one alone.

use crate::codec::{self, Encoded};
use crate::layout::{COMPRESSIONS, FRAME_V2};
use crate::proxy::{read_response, CONNECT_TIMEOUT, READ_TIMEOUT};
use crate::trust::{self, RecordVerdict, State, Trust};
use std::io::Write;
use std::net::{TcpStream, ToSocketAddrs};

/// The three `content_type` values a name query moves through. The node's handler
/// (`cr8-client-rs/src/qns_records.rs`) matches these strings exactly, so a frame tagged any other
/// way is not a name answer at all.
pub const CT_QUERY: &str = "qns/query";
pub const CT_ANSWER: &str = "qns/answer";
pub const CT_REFUSED: &str = "qns/refused";

/// The `ttl` a query frame carries, and the path the node's listener answers it on. Both are the
/// mesh's numbers rather than this crate's: `FRAME_TTL` is the frame's own lifetime in seconds, and
/// the querier is the same code a mesh peer runs.
pub const FRAME_TTL: u64 = 64;
pub const QUERY_PATH: &str = "/qns/query";

/// The header the node uses to state which branch an answer frame is, and the one after it for a
/// refusal's reason. A caller that wants the short read uses these; a caller that wants to be sure
/// the header was not written by hand reads the frame.
pub const QNS_HEADER: &str = "x-cr8-qns";
pub const QNS_REASON_HEADER: &str = "x-cr8-qns-reason";

/// The 32 bytes an unaddressed frame carries: a client with no identity asks with `from` zeroed,
/// which the answering side reads as "unaddressed", and `to` zeroed asks any node.
pub const ZERO32: [u8; 32] = [0u8; 32];

/// The QIK a key is known by: SHA-256 over the x-only public half. This is the number a record's
/// `target` holds when `target_kind` is `qik`, and the number a node reports as its own identifier.
/// `user/httq.c:42-44` (`httq_qik_derive`) is the same function over the same 32 bytes, which is why
/// the live read can compare the two: an operator pins a public key and this derives the identifier
/// the mesh uses for it, rather than being handed a second number to trust.
pub fn qik(pubkey: &[u8; 32]) -> [u8; 32] {
    crate::digest(pubkey)
}

/// The lowercase hex of a QIK, the form a record's `target` body and an advertisement carry.
pub fn qik_hex(pubkey: &[u8; 32]) -> String {
    hex::encode(qik(pubkey))
}

/// What to put in a frame. The length fields are deliberately absent: `codec::encode` derives each
/// from the body it measures, so a frame cannot state a prefix that lies about its payload.
#[derive(Clone, Debug)]
pub struct Frame<'a> {
    pub content_type: &'a str,
    pub payload: &'a [u8],
    pub from: &'a [u8; 32],
    pub to: &'a [u8; 32],
    pub ttl: u64,
    pub hop_count: u64,
    /// The frame's own creation stamp. A parameter rather than a clock read because every test and
    /// every gate row that grades a lifetime needs the stamp it assumed, and a builder that called
    /// the system clock could not be shown an expired frame.
    pub created_at: u64,
}

/// One frame carrying one payload, written through the table rather than by hand. `id` and `sig` stay
/// empty: the record inside an answer is the signed artifact, and a second, unsigned frame signature
/// would restate the all-zero slot the format removed.
pub fn build_frame(f: &Frame) -> Result<Vec<u8>, String> {
    let l = &FRAME_V2;
    let raw = COMPRESSIONS
        .iter()
        .position(|c| *c == "raw")
        .ok_or("the frame table declares no raw compression value")?;
    let version = l
        .field("version")
        .and_then(|i| l.fields[i].must_equal)
        .ok_or("the frame table states no version to write")?;
    let mut in_ = Encoded::new(l);
    for (i, field) in l.fields.iter().enumerate() {
        match field.id {
            "version" => in_.v[i] = version,
            "ttl" => in_.v[i] = f.ttl,
            "hop_count" => in_.v[i] = f.hop_count,
            "compression" => in_.v[i] = raw as u64,
            "created_at" => in_.v[i] = f.created_at,
            "content_type" => in_.p[i] = f.content_type.as_bytes().to_vec(),
            "from" => in_.p[i] = f.from.to_vec(),
            "to" => in_.p[i] = f.to.to_vec(),
            "payload" => in_.p[i] = f.payload.to_vec(),
            _ => {}
        }
    }
    codec::encode_vec(l, &in_).map_err(|e| format!("{} at {}", e.err.name(), e.field_name(l)))
}

/// The query frame for one name. `name` goes out as the payload, in the form the record carries it:
/// a registry name with its TLD, which is what the node's `decode_query` compares against its own
/// published set.
pub fn build_query(
    name: &str,
    from: &[u8; 32],
    to: &[u8; 32],
    hop_count: u64,
    created_at: u64,
) -> Result<Vec<u8>, String> {
    build_frame(&Frame {
        content_type: CT_QUERY,
        payload: name.as_bytes(),
        from,
        to,
        ttl: FRAME_TTL,
        hop_count,
        created_at,
    })
}

/// An answer frame around record bytes. The querier does not publish — it holds no key, so it cannot
/// sign a record — and this is the constructor the parity probe and the tests use to put a
/// generator's record inside a frame and read the pair back.
pub fn build_answer(
    record: &[u8],
    from: &[u8; 32],
    to: &[u8; 32],
    hop_count: u64,
    created_at: u64,
) -> Result<Vec<u8>, String> {
    build_frame(&Frame {
        content_type: CT_ANSWER,
        payload: record,
        from,
        to,
        ttl: FRAME_TTL,
        hop_count,
        created_at,
    })
}

/// Read a frame, or name the codec rule that refused it.
fn decode_frame(bytes: &[u8]) -> Result<codec::Decoded<'_>, String> {
    codec::decode(&FRAME_V2, bytes).map_err(|f| f.err.name().to_string())
}

/// Which branch a response frame states, independently of whether this querier believes it. This is
/// the read the header agreement is checked against, and it is deliberately a second one: a node
/// whose header and frame disagree has either a handler and a publisher written by different people
/// or a proxy that rewrote one of them.
pub fn frame_branch(body: &[u8]) -> Option<&'static str> {
    let d = decode_frame(body).ok()?;
    let ct = d.bytes(&FRAME_V2, "content_type").unwrap_or(&[]);
    let ct = std::str::from_utf8(ct).ok()?;
    if ct == CT_ANSWER {
        Some("answer")
    } else if ct == CT_REFUSED {
        Some("refused")
    } else if ct == CT_QUERY {
        Some("query")
    } else {
        None
    }
}

/// Whether a node's `x-cr8-qns` tag and the branch its frame states agree. A missing header or an
/// unreadable frame is not a disagreement — one of the two is simply absent, and [`interpret`] reports
/// the frame it has.
pub fn tag_agrees_with_frame(tag: Option<&str>, branch: Option<&str>) -> bool {
    match (tag, branch) {
        (Some(t), Some(b)) => t == b,
        _ => true,
    }
}

/// A record this querier accepted, with the numbers a panel prints and the bytes a fetch needs next.
#[derive(Clone, Debug)]
pub struct Answer {
    pub name: String,
    /// The record's bytes, exactly as the frame carried them.
    pub record: Vec<u8>,
    pub frame_len: usize,
    /// The signed span's length, and the digest the signature was taken over.
    pub span: usize,
    pub digest: [u8; 32],
    pub ttl: u64,
    pub timestamp: u64,
    /// `now - timestamp`, which is negative for a record stamped slightly ahead of this clock.
    pub age: i64,
    pub target_kind: &'static str,
    pub target: String,
    pub owner: String,
    /// The pinned key that made the signature, and whether the record's target is that key's own QIK.
    /// The second is a different claim from the first: a signed record can name a content digest, an
    /// address, or another node, and only the last says "go to the publisher for this".
    pub key: String,
    pub qik_matches: bool,
    pub hop_count: u64,
    pub layout: &'static str,
    pub pq_bind: Option<String>,
}

impl Answer {
    /// Seconds of life left at `now`, saturating at zero for a record that has none.
    pub fn remaining(&self, now: u64) -> u64 {
        self.timestamp.saturating_add(self.ttl).saturating_sub(now)
    }
}

/// Why a name did not resolve, with the node's reason kept verbatim where the reason is the node's.
#[derive(Clone, Debug)]
pub enum Resolution {
    /// Boxed because `Answer` carries the record's bytes and five strings, and a refusal — the
    /// commoner answer on a mesh — should not pay for that every time it is moved.
    Answered(Box<Answer>),
    Refused(String),
    Invalid(String),
    Untrusted(String),
    Malformed(String),
    Transport(String),
}

impl Resolution {
    pub fn kind(&self) -> &'static str {
        match self {
            Resolution::Answered(_) => "answer",
            Resolution::Refused(_) => "refused",
            Resolution::Invalid(_) => "invalid",
            Resolution::Untrusted(_) => "untrusted",
            Resolution::Malformed(_) => "malformed",
            Resolution::Transport(_) => "transport",
        }
    }

    /// The message, without the kind word in front of it.
    pub fn detail(&self) -> &str {
        match self {
            Resolution::Answered(a) => &a.name,
            Resolution::Refused(r)
            | Resolution::Invalid(r)
            | Resolution::Untrusted(r)
            | Resolution::Malformed(r)
            | Resolution::Transport(r) => r,
        }
    }

    /// One line, so an instrument compares printed fields rather than re-deriving a state from a
    /// process. A refusal names its kind and then the reason, which is the shape the other reads in
    /// this crate use.
    pub fn line(&self) -> String {
        match self {
            Resolution::Answered(a) => format!(
                "QUERY OK NAME={} SPAN={} DIGEST={} TTL={} TIMESTAMP={} AGE={} TARGETKIND={} TARGET={} OWNER={} KEY={} QIKMATCH={} HOP={} CT={} LAYOUT={} PQBIND={}",
                a.name,
                a.span,
                hex::encode(a.digest),
                a.ttl,
                a.timestamp,
                a.age,
                a.target_kind,
                a.target,
                a.owner,
                a.key,
                if a.qik_matches { "yes" } else { "no" },
                a.hop_count,
                CT_ANSWER,
                a.layout,
                a.pq_bind.clone().unwrap_or_else(|| "none".to_string())
            ),
            other => format!("QUERY ERR {} {}", other.kind(), other.detail()),
        }
    }
}

/// Turn a node's answer frame into a verdict, against a clock the caller states.
///
/// `now` is a parameter because the record's life is the thing under test: a fixture signed at a
/// stated stamp with a stated `ttl` can be read inside that window and after it, and only a caller
/// that supplies the clock can produce both findings from one file.
pub fn interpret(name: &str, body: &[u8], trust: &Trust, now: u64) -> Resolution {
    let d = match decode_frame(body) {
        Ok(d) => d,
        Err(why) => return Resolution::Malformed(format!("frame: {why}")),
    };
    let ct = match std::str::from_utf8(d.bytes(&FRAME_V2, "content_type").unwrap_or(&[])) {
        Ok(s) => s.to_string(),
        Err(_) => return Resolution::Malformed("frame content_type is not UTF-8".to_string()),
    };
    let payload = d.bytes(&FRAME_V2, "payload").unwrap_or(&[]).to_vec();
    let hop = d.value(&FRAME_V2, "hop_count").unwrap_or(0);
    if ct == CT_REFUSED {
        let reason = String::from_utf8_lossy(&payload).to_string();
        return Resolution::Refused(if reason.is_empty() {
            "unnamed".to_string()
        } else {
            reason
        });
    }
    if ct != CT_ANSWER {
        return Resolution::Malformed(format!(
            "content_type is {ct}, not {CT_ANSWER} or {CT_REFUSED}"
        ));
    }
    if payload.is_empty() {
        return Resolution::Malformed("answer frame carries no record bytes".to_string());
    }

    let v = trust::verify_record_bytes(&payload, trust, now, Some(name), None);
    match v.state {
        State::Trusted => answered(name, body, &payload, &v, hop, now),
        State::NameMismatch => Resolution::Invalid(format!(
            "record names {}, queried {name}",
            v.record.name.clone().unwrap_or_default()
        )),
        State::TimestampAhead => Resolution::Invalid(format!(
            "timestamp {} is ahead of {now}",
            v.record.timestamp.unwrap_or(0)
        )),
        State::Expired => Resolution::Invalid(format!(
            "record expired at {}",
            v.record
                .timestamp
                .unwrap_or(0)
                .saturating_add(v.record.ttl.unwrap_or(0) as u64)
        )),
        State::RecordBad => {
            Resolution::Malformed(format!("record: {}", v.detail.unwrap_or_default()))
        }
        State::RecordUnsigned => Resolution::Untrusted("record is unsigned".to_string()),
        State::SignatureWidth => Resolution::Untrusted(format!(
            "signature field is {} bytes",
            v.record.sig_len.unwrap_or(0)
        )),
        State::UntrustedKey => Resolution::Untrusted(format!(
            "signature belongs to another key: {}",
            v.detail.unwrap_or_default()
        )),
        State::SigInvalid => Resolution::Untrusted(format!(
            "no pinned key made these bytes: {}",
            v.detail.unwrap_or_default()
        )),
        State::NoTrustAnchor => Resolution::Untrusted("no key is pinned".to_string()),
        // Not reachable through this call: the two content-binding states need a `cip_of`, and a
        // query answer has none. Named rather than folded into the line above so a caller that ever
        // starts binding content here sees a state that says so.
        other => Resolution::Untrusted(other.name().to_string()),
    }
}

fn answered(
    name: &str,
    body: &[u8],
    payload: &[u8],
    v: &RecordVerdict,
    hop: u64,
    now: u64,
) -> Resolution {
    let r = &v.record;
    let key = r.key.clone().unwrap_or_default();
    let key_bytes = hex::decode(&key).unwrap_or_default();
    let qik_matches = key_bytes.len() == 32
        && r.target
            .as_deref()
            .is_some_and(|t| t == qik_hex(key_bytes.as_slice().try_into().unwrap()));
    let timestamp = r.timestamp.unwrap_or(0);
    Resolution::Answered(Box::new(Answer {
        name: r.name.clone().unwrap_or_else(|| name.to_string()),
        record: payload.to_vec(),
        frame_len: body.len(),
        span: v.span.unwrap_or(0),
        digest: v.digest.unwrap_or([0u8; 32]),
        ttl: r.ttl.unwrap_or(0) as u64,
        timestamp,
        age: now as i64 - timestamp as i64,
        target_kind: r.target_kind.unwrap_or("none"),
        target: r.target.clone().unwrap_or_default(),
        owner: r.owner.clone().unwrap_or_default(),
        key,
        qik_matches,
        hop_count: hop,
        layout: r.layout.unwrap_or("unknown"),
        pq_bind: r.pq_bind.clone(),
    }))
}

/// One query frame to one node's listener, and its answer.
///
/// This is an origin-form request to the node itself, not an absolute-form request to the forwarder:
/// `/qns/query` is a route on the node's loopback listener, which the forwarder does not export.
pub fn post_frame(endpoint: &str, body: &[u8]) -> Result<(u16, trust::Headers, Vec<u8>), String> {
    let addr = endpoint
        .to_socket_addrs()
        .map_err(|e| format!("{endpoint}: {e}"))?
        .next()
        .ok_or_else(|| format!("{endpoint} resolved to nothing"))?;
    let mut stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
        .map_err(|e| format!("{endpoint}: {e}"))?;
    stream
        .set_read_timeout(Some(READ_TIMEOUT))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(READ_TIMEOUT))
        .map_err(|e| e.to_string())?;
    let head = format!(
        "POST {QUERY_PATH} HTTP/1.1\r\nHost: {endpoint}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(head.as_bytes())
        .map_err(|e| e.to_string())?;
    stream.write_all(body).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;
    let resp = read_response(&mut stream).map_err(|e| e.name().to_string())?;
    Ok((resp.status, resp.headers, resp.body))
}

/// Query one node for one name, and grade the answer against `trust` at `now`.
pub fn resolve_at(
    endpoint: &str,
    name: &str,
    from: &[u8; 32],
    trust: &Trust,
    now: u64,
) -> Resolution {
    let frame = match build_query(name, from, &ZERO32, 0, now) {
        Ok(f) => f,
        Err(why) => return Resolution::Malformed(format!("query: {why}")),
    };
    let (status, headers, body) = match post_frame(endpoint, &frame) {
        Ok(x) => x,
        Err(why) => return Resolution::Transport(why),
    };
    if status != 200 {
        return Resolution::Transport(format!("node answered {status}"));
    }
    let res = interpret(name, &body, trust, now);
    let tag = headers.get(QNS_HEADER);
    let branch = frame_branch(&body);
    if !tag_agrees_with_frame(tag, branch) {
        return Resolution::Invalid(format!(
            "header says {}, the frame is {}",
            tag.unwrap_or("-"),
            branch.unwrap_or("-")
        ));
    }
    res
}

/// The wall clock in seconds, for a caller that has no clock of its own to state.
pub fn now_secs() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
