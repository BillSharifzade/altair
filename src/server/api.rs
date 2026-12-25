//! Routing and request handling.

use super::State;
use crate::attrs::{attrs_from_json, attrs_to_json};
use crate::error::Error;
use crate::filter::Filter;
use crate::index::{Event, Hit, SearchOptions, SearchStats, Strategy, Trace};
use crate::limits::{MAX_BATCH, MAX_ID};
use crate::wal::Op;
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::Incoming;
use hyper::header::{self, HeaderMap, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Instant;
use subtle::ConstantTimeEq;

const PAGE: &str = include_str!("page.html");

type Resp = Response<Full<Bytes>>;

/// A failure that becomes an error response.
pub(crate) struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    fn bad(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request", message)
    }
}

impl From<Error> for ApiError {
    fn from(e: Error) -> Self {
        match e {
            Error::Invalid(_) | Error::Vector(_) => Self::bad(e.to_string()),
            Error::NotFound(_) => Self::new(StatusCode::NOT_FOUND, "not_found", e.to_string()),
            Error::Full { .. } => Self::new(
                StatusCode::INSUFFICIENT_STORAGE,
                "index_full",
                e.to_string(),
            ),
            Error::Failed => Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "database_failed",
                e.to_string(),
            ),
            // Details of storage failures go to the log, not to the client.
            Error::Corrupt { .. } | Error::Io { .. } | Error::Locked(_) => {
                eprintln!("altair: internal error: {e}");
                Self::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal",
                    "internal error; see the server log",
                )
            }
        }
    }
}

fn respond(status: StatusCode, content_type: &'static str, body: impl Into<Bytes>) -> Resp {
    let mut r = Response::new(Full::new(body.into()));
    *r.status_mut() = status;
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    h.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    h.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    r
}

fn json_response(status: StatusCode, v: &Value) -> Resp {
    respond(
        status,
        "application/json",
        serde_json::to_vec(v).unwrap_or_else(|_| b"{}".to_vec()),
    )
}

fn error_response(e: &ApiError) -> Resp {
    let mut r = json_response(
        e.status,
        &json!({"error": {"code": e.code, "message": e.message}}),
    );
    if e.status == StatusCode::UNAUTHORIZED {
        r.headers_mut()
            .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    }
    if e.status == StatusCode::SERVICE_UNAVAILABLE {
        r.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    }
    r
}

/// The host part of a `Host` header value, lower-cased, without port or brackets.
fn host_name(value: &str) -> String {
    let name = if let Some(rest) = value.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        value.split(':').next().unwrap_or("")
    };
    name.trim_end_matches('.').to_ascii_lowercase()
}

/// Refuse requests that a web page could make on a visitor's behalf.
///
/// A page the user is looking at can send requests to a server on their own machine. Browsers
/// do not let it read the answers, but a request can still do harm, and with DNS rebinding the
/// page can pass for the server's own origin and read as well. Two checks stop both:
///
/// * `Host` must be `localhost`, an IP address, or a name given with `--allow-host`. A rebound
///   page always arrives under the attacker's own name.
/// * On `/v1/` routes, an `Origin` header (sent by browsers on cross-origin and on every `POST`)
///   must match `Host`, and `Sec-Fetch-Site`, if present, must say the request is not cross-site.
///
/// Clients that are not browsers send neither header and pass.
fn guard(headers: &HeaderMap, allowed_hosts: &[String], api: bool) -> Result<(), ApiError> {
    let forbidden = |m: &str| ApiError::new(StatusCode::FORBIDDEN, "forbidden", m.to_owned());
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok());
    if let Some(h) = host {
        let name = host_name(h);
        let ok = name == "localhost"
            || name.parse::<std::net::IpAddr>().is_ok()
            || allowed_hosts.contains(&name);
        if !ok {
            return Err(forbidden(&format!(
                "the Host {h:?} is not one this server answers to; use localhost or an IP address, \
                 or start the server with --allow-host {name}"
            )));
        }
    }
    if !api {
        return Ok(());
    }
    if let Some(origin) = headers.get(header::ORIGIN) {
        let origin = origin.to_str().unwrap_or("");
        let authority = origin.split_once("://").map(|(_, a)| a);
        let same = matches!((authority, host), (Some(a), Some(h)) if a.eq_ignore_ascii_case(h));
        if !same {
            return Err(forbidden(
                "this request comes from another origin; browsers may only use this API from the page it serves",
            ));
        }
    }
    if let Some(site) = headers.get("sec-fetch-site")
        && !matches!(site.to_str(), Ok("same-origin" | "none"))
    {
        return Err(forbidden("this request was made by a page on another site"));
    }
    Ok(())
}

pub(crate) async fn handle(st: Arc<State>, req: Request<Incoming>) -> Resp {
    match route(&st, req).await {
        Ok(r) => r,
        Err(e) => error_response(&e),
    }
}

fn authorised(st: &State, req: &Request<Incoming>) -> bool {
    let Some(want) = &st.cfg.token else {
        return true;
    };
    let got = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or("");
    got.as_bytes().ct_eq(want.as_bytes()).into()
}

async fn route(st: &Arc<State>, req: Request<Incoming>) -> Result<Resp, ApiError> {
    // HEAD answers like GET; hyper leaves the body out.
    let method = match req.method() {
        &Method::HEAD => Method::GET,
        m => m.clone(),
    };
    let path = req.uri().path().to_owned();
    guard(
        req.headers(),
        &st.cfg.allowed_hosts,
        path.starts_with("/v1/") || path == "/v1",
    )?;
    let segs: Vec<&str> = path.trim_matches('/').split('/').collect();
    match (method.clone(), segs.as_slice()) {
        (Method::GET, [""]) => {
            let mut r = respond(StatusCode::OK, "text/html; charset=utf-8", PAGE);
            r.headers_mut().insert(
                header::CONTENT_SECURITY_POLICY,
                HeaderValue::from_static(
                    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; \
                     connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
                ),
            );
            return Ok(r);
        }
        (Method::GET, ["health"]) => {
            return Ok(json_response(StatusCode::OK, &json!({"status": "ok"})));
        }
        _ => {}
    }
    if segs.first() != Some(&"v1") {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("no route {path}"),
        ));
    }
    if !authorised(st, &req) {
        return Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "this server requires an `Authorization: Bearer <token>` header",
        ));
    }
    match (method, &segs[1..]) {
        (Method::GET, ["info"]) => {
            let db = Arc::clone(&st.db);
            let v = blocking(st, move || Ok(info_json(&db))).await?;
            Ok(json_response(StatusCode::OK, &v))
        }
        (Method::GET, ["vectors", id]) => {
            let id = parse_id(id)?;
            let db = Arc::clone(&st.db);
            let got = blocking(st, move || Ok(db.get(id))).await?;
            let (vector, attrs) = got.ok_or(Error::NotFound(id))?;
            Ok(json_response(
                StatusCode::OK,
                &json!({"id": id, "vector": vector, "attrs": attrs_to_json(&attrs)}),
            ))
        }
        (Method::PUT, ["vectors", id]) => {
            let id = parse_id(id)?;
            let body: PutBody = parse_json(&read_body(st, req).await?)?;
            let op = Op::Upsert {
                id,
                vector: body.vector,
                attrs: attrs_of(body.attrs)?,
            };
            let db = Arc::clone(&st.db);
            let o = blocking(st, move || db.apply(vec![op])).await?;
            let status = if o.replaced > 0 {
                StatusCode::OK
            } else {
                StatusCode::CREATED
            };
            Ok(json_response(
                status,
                &json!({"id": id, "replaced": o.replaced > 0, "seq": o.seq}),
            ))
        }
        (Method::DELETE, ["vectors", id]) => {
            let id = parse_id(id)?;
            let db = Arc::clone(&st.db);
            let o = blocking(st, move || db.delete(id)).await?;
            Ok(json_response(
                StatusCode::OK,
                &json!({"id": id, "deleted": true, "seq": o.seq}),
            ))
        }
        (Method::POST, ["batch"]) => {
            let body: BatchBody = parse_json(&read_body(st, req).await?)?;
            if body.ops.len() > MAX_BATCH {
                return Err(ApiError::bad(format!(
                    "a batch may hold at most {MAX_BATCH} operations, got {}",
                    body.ops.len()
                )));
            }
            let ops = body
                .ops
                .into_iter()
                .map(|o| match o {
                    BatchOp::Upsert { id, vector, attrs } => Ok(Op::Upsert {
                        id,
                        vector,
                        attrs: attrs_of(attrs)?,
                    }),
                    BatchOp::Delete { id } => Ok(Op::Delete { id }),
                })
                .collect::<Result<Vec<_>, ApiError>>()?;
            let db = Arc::clone(&st.db);
            let o = blocking(st, move || db.apply(ops)).await?;
            Ok(json_response(
                StatusCode::OK,
                &json!({"upserted": o.upserted, "replaced": o.replaced, "deleted": o.deleted, "seq": o.seq}),
            ))
        }
        (Method::POST, ["search"]) => {
            let body: SearchBody = parse_json(&read_body(st, req).await?)?;
            let db = Arc::clone(&st.db);
            let v = blocking(st, move || {
                let started = Instant::now();
                let (q, opts) = body.options(None)?;
                let (hits, stats) = db.search(&q, &opts)?;
                let micros = started.elapsed().as_micros();
                Ok(json!({
                    "hits": hits_json(&db, &hits, body.with_attrs, body.with_vectors),
                    "stats": stats_json(&stats, micros),
                }))
            })
            .await?;
            Ok(json_response(StatusCode::OK, &v))
        }
        (Method::POST, ["search", "trace"]) => {
            let body: SearchBody = parse_json(&read_body(st, req).await?)?;
            let db = Arc::clone(&st.db);
            let v = blocking(st, move || {
                let started = Instant::now();
                let sample = body.sample.then(|| {
                    let seed = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(1, |d| d.as_nanos() as u64);
                    db.index().sample(seed)
                });
                let from = match sample {
                    Some(Some(s)) => Some(s),
                    Some(None) => {
                        return Err(Error::invalid(
                            "the database is empty; there is nothing to trace",
                        ));
                    }
                    None => None,
                };
                let (q, opts) = body.options(from.as_ref())?;
                let (hits, stats, trace) = db.search_traced(&q, &opts)?;
                let micros = started.elapsed().as_micros();
                Ok(json!({
                    "query": {"from_id": from.as_ref().map(|f| f.0), "vector": q},
                    "hits": hits_json(&db, &hits, body.with_attrs, false),
                    "stats": stats_json(&stats, micros),
                    "trace": trace_json(&trace),
                    "metric": db.config().metric.as_str(),
                }))
            })
            .await?;
            Ok(json_response(StatusCode::OK, &v))
        }
        (Method::POST, ["checkpoint"]) => {
            let db = Arc::clone(&st.db);
            let seq = blocking(st, move || db.checkpoint()).await?;
            Ok(json_response(StatusCode::OK, &json!({"seq": seq})))
        }
        (Method::POST, ["compact"]) => {
            let db = Arc::clone(&st.db);
            blocking(st, move || db.compact()).await?;
            Ok(json_response(StatusCode::OK, &json!({"ok": true})))
        }
        (m, s) => {
            let known = matches!(
                s,
                ["info"]
                    | ["vectors", _]
                    | ["batch"]
                    | ["search"]
                    | ["search", "trace"]
                    | ["checkpoint"]
                    | ["compact"]
            );
            if known {
                Err(ApiError::new(
                    StatusCode::METHOD_NOT_ALLOWED,
                    "method_not_allowed",
                    format!("{m} is not allowed on {path}"),
                ))
            } else {
                Err(ApiError::new(
                    StatusCode::NOT_FOUND,
                    "not_found",
                    format!("no route {path}"),
                ))
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PutBody {
    vector: Vec<f32>,
    #[serde(default)]
    attrs: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchBody {
    ops: Vec<BatchOp>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
enum BatchOp {
    Upsert {
        id: u64,
        vector: Vec<f32>,
        #[serde(default)]
        attrs: Option<Value>,
    },
    Delete {
        id: u64,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchBody {
    #[serde(default)]
    vector: Option<Vec<f32>>,
    #[serde(default = "default_k")]
    k: usize,
    #[serde(default)]
    ef: Option<usize>,
    #[serde(default)]
    filter: Option<Value>,
    #[serde(default)]
    strategy: Option<String>,
    #[serde(default)]
    full_precision: bool,
    #[serde(default)]
    with_attrs: bool,
    #[serde(default)]
    with_vectors: bool,
    /// Trace only: use a stored vector, slightly perturbed, as the query.
    #[serde(default)]
    sample: bool,
    #[serde(default = "default_jitter")]
    jitter: f32,
}

fn default_k() -> usize {
    10
}

fn default_jitter() -> f32 {
    0.15
}

impl SearchBody {
    fn options(
        &self,
        sampled: Option<&(u64, Vec<f32>)>,
    ) -> Result<(Vec<f32>, SearchOptions), Error> {
        let q = match (&self.vector, sampled) {
            (Some(_), Some(_)) => {
                return Err(Error::invalid("give either `vector` or `sample`, not both"));
            }
            (Some(v), None) => v.clone(),
            (None, Some((_, v))) => {
                if !(0.0..=2.0).contains(&self.jitter) {
                    return Err(Error::invalid("jitter must be between 0 and 2"));
                }
                jittered(v, self.jitter)
            }
            (None, None) => return Err(Error::invalid("`vector` is required")),
        };
        let strategy = match self.strategy.as_deref() {
            None => Strategy::Auto,
            Some(s) => Strategy::parse(s).ok_or_else(|| {
                Error::invalid(format!(
                    "strategy must be \"auto\", \"walk\" or \"scan\", got {s:?}"
                ))
            })?,
        };
        let filter = self.filter.as_ref().map(Filter::from_json).transpose()?;
        let ef = self.ef.unwrap_or_else(|| self.k.max(64));
        Ok((
            q,
            SearchOptions {
                k: self.k,
                ef,
                filter,
                strategy,
                full_precision: self.full_precision,
            },
        ))
    }
}

/// `v` plus Gaussian noise, scaled to the typical size of a component.
fn jittered(v: &[f32], jitter: f32) -> Vec<f32> {
    let rms = (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    let mut s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(7, |d| d.as_nanos() as u64);
    let mut next = move || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 + 1e-7
    };
    v.iter()
        .map(|x| {
            let g = (-2.0 * next().ln()).sqrt() * (std::f32::consts::TAU * next()).cos();
            x + g * rms * jitter
        })
        .collect()
}

fn attrs_of(v: Option<Value>) -> Result<crate::attrs::Attrs, ApiError> {
    v.map_or(Ok(Vec::new()), |v| {
        attrs_from_json(&v).map_err(ApiError::from)
    })
}

fn parse_id(s: &str) -> Result<u64, ApiError> {
    s.parse::<u64>()
        .ok()
        .filter(|&i| i <= MAX_ID)
        .ok_or_else(|| ApiError::bad(format!("id {s:?} must be an integer from 0 to {MAX_ID}")))
}

fn parse_json<T: serde::de::DeserializeOwned>(b: &[u8]) -> Result<T, ApiError> {
    if b.is_empty() {
        return Err(ApiError::bad("the request needs a JSON body"));
    }
    serde_json::from_slice(b).map_err(|e| ApiError::bad(format!("invalid JSON body: {e}")))
}

async fn read_body(st: &State, req: Request<Incoming>) -> Result<Bytes, ApiError> {
    let max = st.cfg.max_body;
    let too_big = || {
        ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "too_large",
            format!("the request body may be at most {max} bytes"),
        )
    };
    let declared = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok());
    if declared.is_some_and(|len| len > max) {
        return Err(too_big());
    }
    let collect = Limited::new(req.into_body(), max).collect();
    match tokio::time::timeout(st.cfg.body_timeout, collect).await {
        Err(_) => Err(ApiError::new(
            StatusCode::REQUEST_TIMEOUT,
            "timeout",
            "the request body arrived too slowly",
        )),
        Ok(Err(_)) => Err(too_big()),
        Ok(Ok(c)) => Ok(c.to_bytes()),
    }
}

/// Run blocking work on the thread pool, at most `max_inflight` pieces at a time.
async fn blocking<T: Send + 'static>(
    st: &State,
    f: impl FnOnce() -> Result<T, Error> + Send + 'static,
) -> Result<T, ApiError> {
    let permit = Arc::clone(&st.inflight).try_acquire_owned().map_err(|_| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "busy",
            "the server is handling as many requests as it allows; retry shortly",
        )
    })?;
    let joined = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        f()
    })
    .await;
    match joined {
        Ok(r) => r.map_err(ApiError::from),
        Err(_) => Err(ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "internal error; see the server log",
        )),
    }
}

fn round(x: f32) -> f64 {
    (f64::from(x) * 1e6).round() / 1e6
}

fn hits_json(db: &crate::db::Db, hits: &[Hit], attrs: bool, vectors: bool) -> Value {
    Value::Array(
        hits.iter()
            .map(|h| {
                let mut o = json!({"id": h.id, "distance": round(h.distance)});
                if let Some((v, a)) = db.get(h.id).filter(|_| attrs || vectors) {
                    if attrs {
                        o["attrs"] = attrs_to_json(&a);
                    }
                    if vectors {
                        o["vector"] = json!(v);
                    }
                }
                o
            })
            .collect(),
    )
}

fn stats_json(s: &SearchStats, micros: u128) -> Value {
    json!({
        "method": s.method.as_str(),
        "evals": s.evals,
        "matches": s.matches,
        "fell_back": s.fell_back,
        "took_us": micros as u64,
    })
}

fn info_json(db: &crate::db::Db) -> Value {
    let i = db.info();
    json!({
        "dim": i.config.dim,
        "metric": i.config.metric.as_str(),
        "m": i.config.m,
        "ef_construction": i.config.ef_construction,
        "max_nodes": i.config.max_nodes,
        "quantize": i.config.quantize,
        "live": i.index.live,
        "deleted": i.index.deleted,
        "layers": i.index.layers,
        "quantizer_trained": i.index.quantized,
        "memory_bytes": i.index.memory_bytes,
        "wal_seq": i.wal_seq,
        "wal_bytes": i.wal_bytes,
        "snapshot_bytes": i.snapshot_bytes,
        "fsync": match i.fsync { crate::wal::Fsync::Always => "always", crate::wal::Fsync::Never => "never" },
        "kernels": i.kernels,
        "version": env!("CARGO_PKG_VERSION"),
    })
}

fn trace_json(t: &Trace) -> Value {
    let node = |n: &crate::index::TraceNode| json!([n.id, n.level, round(n.dist), round(n.angle)]);
    let events: Vec<Value> = t
        .events
        .iter()
        .map(|e| match *e {
            Event::Enter { layer, node, dist } => json!([0, layer, node, -1, round(dist), 0, 0]),
            Event::Expand { layer, node, dist } => json!([1, layer, node, -1, round(dist), 0, 0]),
            Event::Touch {
                layer,
                from,
                node,
                dist,
                kept,
            } => json!([2, layer, node, from, round(dist), u8::from(kept), 0]),
            Event::Rescore {
                node,
                approx,
                exact,
            } => json!([3, 0, node, -1, round(approx), 0, round(exact)]),
        })
        .collect();
    json!({
        "layers": t.layers,
        "nodes": t.nodes.iter().map(node).collect::<Vec<_>>(),
        "background": t.background.iter().map(node).collect::<Vec<_>>(),
        "events": events,
        "results": t.results,
        "truncated": t.truncated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(*k, HeaderValue::from_str(v).unwrap());
        }
        h
    }

    fn allowed(h: &[(&'static str, &str)], api: bool) -> bool {
        guard(&headers(h), &["db.internal".to_owned()], api).is_ok()
    }

    #[test]
    fn host_names_are_taken_apart() {
        assert_eq!(host_name("LocalHost:7700"), "localhost");
        assert_eq!(host_name("localhost."), "localhost");
        assert_eq!(host_name("[::1]:7700"), "::1");
        assert_eq!(host_name("127.0.0.1"), "127.0.0.1");
        assert_eq!(host_name(""), "");
    }

    #[test]
    fn only_local_names_addresses_and_listed_hosts_pass() {
        for ok in [
            "localhost:7700",
            "LOCALHOST",
            "127.0.0.1:21300",
            "[::1]:7700",
            "10.1.2.3:80",
            "db.internal:7700",
        ] {
            assert!(allowed(&[("host", ok)], false), "{ok}");
        }
        for bad in [
            "evil.example",
            "evil.example:7700",
            "localhost.evil.example",
            "127.0.0.1.evil.example",
            "db.internal.evil.example",
            "",
            "[",
        ] {
            assert!(!allowed(&[("host", bad)], false), "{bad:?}");
        }
        // No Host at all is an HTTP/1.0 client, not a browser.
        assert!(allowed(&[], true));
    }

    #[test]
    fn a_browser_may_only_use_the_api_from_the_page_the_server_serves() {
        let host = ("host", "127.0.0.1:7700");
        assert!(allowed(&[host, ("origin", "http://127.0.0.1:7700")], true));
        assert!(allowed(&[host, ("sec-fetch-site", "same-origin")], true));
        assert!(allowed(&[host, ("sec-fetch-site", "none")], true));
        for origin in [
            "http://evil.example",
            "http://127.0.0.1:7701",
            "http://localhost:7700",
            "null",
            "",
        ] {
            assert!(!allowed(&[host, ("origin", origin)], true), "{origin:?}");
        }
        for site in ["cross-site", "same-site", "", "same-origin, cross-site"] {
            assert!(
                !allowed(&[host, ("sec-fetch-site", site)], true),
                "{site:?}"
            );
        }
        // The page itself and the health check are not subject to the origin rules.
        assert!(allowed(&[host, ("sec-fetch-site", "cross-site")], false));
    }
}
