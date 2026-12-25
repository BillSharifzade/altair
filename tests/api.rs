#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! The HTTP API, driven against the real binary.

mod common;

use common::{BIN, Server, cli, request, request_full, request_with};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Ports 21300-21309 belong to this file; each test uses its own.
fn new_db(dir: &std::path::Path, dim: usize, metric: &str) -> String {
    let d = dir.join("db");
    let (ok, _, err) = cli(&[
        "create",
        d.to_str().unwrap(),
        "--dim",
        &dim.to_string(),
        "--metric",
        metric,
        "--max-nodes",
        "5000",
    ]);
    assert!(ok, "{err}");
    d.to_str().unwrap().to_owned()
}

fn json_of(r: (u16, String)) -> (u16, Value) {
    let v = serde_json::from_str(&r.1).unwrap_or(Value::Null);
    (r.0, v)
}

#[test]
fn store_search_filter_update_delete() {
    let tmp = tempfile::tempdir().unwrap();
    let db = new_db(tmp.path(), 3, "l2");
    let s = Server::start(std::path::Path::new(&db), 21300, &[]);
    for i in 0..30u32 {
        let body = json!({"vector": [i as f32, 0.0, 1.0], "attrs": {"parity": i % 2, "name": format!("v{i}")}}).to_string();
        let (code, v) = json_of(s.req("PUT", &format!("/v1/vectors/{i}"), Some(&body)));
        assert_eq!((code, v["replaced"].as_bool()), (201, Some(false)), "{v}");
    }
    let (code, v) = json_of(s.req(
        "PUT",
        "/v1/vectors/3",
        Some(&json!({"vector": [3.0, 0.0, 1.0], "attrs": {"parity": 1}}).to_string()),
    ));
    assert_eq!((code, v["replaced"].as_bool()), (200, Some(true)));

    let (code, v) = json_of(s.req("GET", "/v1/vectors/7", None));
    assert_eq!(code, 200);
    assert_eq!(v["vector"], json!([7.0, 0.0, 1.0]));
    assert_eq!(v["attrs"], json!({"name": "v7", "parity": 1}));

    let q = json!({"vector": [10.2, 0.0, 1.0], "k": 3, "with_attrs": true}).to_string();
    let (code, v) = json_of(s.req("POST", "/v1/search", Some(&q)));
    assert_eq!(code, 200, "{v}");
    let ids: Vec<u64> = v["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["id"].as_u64().unwrap())
        .collect();
    assert_eq!(ids, vec![10, 11, 9]);
    assert_eq!(v["hits"][0]["attrs"]["name"], "v10");
    assert!(v["stats"]["took_us"].is_u64());

    let q = json!({"vector": [10.2, 0.0, 1.0], "k": 3, "filter": {"parity": 1, "name": {"$ne": "v11"}}}).to_string();
    let (_, v) = json_of(s.req("POST", "/v1/search", Some(&q)));
    let ids: Vec<u64> = v["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["id"].as_u64().unwrap())
        .collect();
    assert_eq!(ids, vec![9, 13, 7]);

    let (code, v) = json_of(s.req("DELETE", "/v1/vectors/10", None));
    assert_eq!((code, v["deleted"].as_bool()), (200, Some(true)));
    assert_eq!(s.req("DELETE", "/v1/vectors/10", None).0, 404);
    assert_eq!(s.req("GET", "/v1/vectors/10", None).0, 404);

    let batch = json!({"ops": [
        {"op": "upsert", "id": 100, "vector": [100.0, 0.0, 1.0]},
        {"op": "delete", "id": 0},
        {"op": "upsert", "id": 101, "vector": [101.0, 0.0, 1.0], "attrs": {"x": true}},
    ]})
    .to_string();
    let (code, v) = json_of(s.req("POST", "/v1/batch", Some(&batch)));
    assert_eq!(
        (code, v["upserted"].as_u64(), v["deleted"].as_u64()),
        (200, Some(2), Some(1)),
        "{v}"
    );

    let (_, v) = json_of(s.req("GET", "/v1/info", None));
    assert_eq!(
        (v["live"].as_u64(), v["dim"].as_u64(), v["metric"].as_str()),
        (Some(30), Some(3), Some("l2"))
    );
}

#[test]
fn bad_requests_get_useful_messages() {
    let tmp = tempfile::tempdir().unwrap();
    let db = new_db(tmp.path(), 3, "cosine");
    let s = Server::start(std::path::Path::new(&db), 21301, &[]);
    let put =
        |id: &str, body: &str| json_of(s.req("PUT", &format!("/v1/vectors/{id}"), Some(body)));
    let msg = |v: &Value| v["error"]["message"].as_str().unwrap_or("").to_owned();

    let (code, v) = put("1", r#"{"vector": [1, 2]}"#);
    assert_eq!(code, 400);
    assert!(
        msg(&v).contains("2 components") && msg(&v).contains("expects 3"),
        "{v}"
    );
    let (code, v) = put("1", r#"{"vector": [1, 1e999, 2]}"#);
    assert_eq!(code, 400, "{v}");
    let (code, v) = put("1", r#"{"vector": [1, NaN, 2]}"#);
    assert_eq!(code, 400);
    assert!(msg(&v).contains("invalid JSON"), "{v}");
    let (code, v) = put("1", r#"{"vector": [0, 0, 0]}"#);
    assert_eq!(code, 400);
    assert!(msg(&v).contains("zero length"), "{v}");
    let (code, v) = put("1", r#"{"vector": [1, 2, 3], "colour": "red"}"#);
    assert_eq!(code, 400);
    assert!(msg(&v).contains("unknown field `colour`"), "{v}");
    let (code, v) = put("1", r#"{"vector": [1, 2, 3], "attrs": {"a": 1.5}}"#);
    assert_eq!(code, 400);
    assert!(msg(&v).contains("not a 64-bit integer"), "{v}");
    let (code, v) = put("1", r#"{"vector": [1, 2, 3], "attrs": {"a": [1]}}"#);
    assert_eq!(code, 400, "{v}");
    let (code, _) = put("abc", r#"{"vector": [1, 2, 3]}"#);
    assert_eq!(code, 400);
    let (code, v) = put("9007199254740992", r#"{"vector": [1, 2, 3]}"#);
    assert_eq!(code, 400);
    assert!(msg(&v).contains("9007199254740991"), "{v}");
    assert_eq!(s.req("PUT", "/v1/vectors/1", None).0, 400);
    assert_eq!(s.req("PUT", "/v1/vectors/1", Some("")).0, 400);
    assert_eq!(s.req("PUT", "/v1/vectors/1", Some("{{{{")).0, 400);

    let search = |body: &str| json_of(s.req("POST", "/v1/search", Some(body)));
    let (code, v) = search(r#"{"vector": [1, 2, 3], "k": 0}"#);
    assert_eq!(code, 400);
    assert!(msg(&v).contains("k must be"), "{v}");
    assert_eq!(search(r#"{"vector": [1, 2, 3], "k": 100000}"#).0, 400);
    assert_eq!(search(r#"{"vector": [1, 2, 3], "ef": 100000000}"#).0, 400);
    let (code, v) = search(r#"{"vector": [1, 2, 3], "strategy": "magic"}"#);
    assert_eq!(code, 400);
    assert!(msg(&v).contains("auto"), "{v}");
    let (code, v) = search(r#"{"vector": [1, 2, 3], "filter": {"a": {"$bogus": 1}}}"#);
    assert_eq!(code, 400);
    assert!(msg(&v).contains("filter.a.$bogus"), "{v}");
    let deep = "{\"$not\":".repeat(40) + "{\"a\":1}" + &"}".repeat(40);
    assert_eq!(
        search(&format!(r#"{{"vector": [1,2,3], "filter": {deep}}}"#)).0,
        400
    );
    let nested = "[".repeat(5000) + &"]".repeat(5000);
    assert_eq!(search(&format!(r#"{{"vector": {nested}}}"#)).0, 400);
    assert_eq!(search(r#"{}"#).0, 400);

    assert_eq!(s.req("GET", "/v1/nowhere", None).0, 404);
    assert_eq!(s.req("GET", "/elsewhere", None).0, 404);
    let (code, head, _) = request_full(s.addr, "DELETE", "/v1/search", None, None).unwrap();
    assert_eq!(code, 405, "{head}");
    assert_eq!(s.req("POST", "/v1/vectors/1", Some("{}")).0, 405);

    // Nothing above stored anything.
    let (_, v) = json_of(s.req("GET", "/v1/info", None));
    assert_eq!(v["live"], 0);
    // An empty database answers searches with no hits rather than an error.
    let (code, v) = search(r#"{"vector": [1, 2, 3]}"#);
    assert_eq!((code, v["hits"].as_array().map(Vec::len)), (200, Some(0)));
}

#[test]
fn oversized_and_slow_requests_are_cut_off() {
    let tmp = tempfile::tempdir().unwrap();
    let db = new_db(tmp.path(), 3, "l2");
    let s = Server::start(
        std::path::Path::new(&db),
        21302,
        &["--header-timeout-secs", "1"],
    );

    // A declared body larger than the limit is refused before it is read.
    let mut c = TcpStream::connect(s.addr).unwrap();
    c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    c.write_all(b"POST /v1/search HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 99999999\r\n\r\n").unwrap();
    let mut out = String::new();
    c.read_to_string(&mut out).unwrap();
    assert!(out.starts_with("HTTP/1.1 413"), "{out}");

    // A client that never finishes its headers is dropped.
    let mut c = TcpStream::connect(s.addr).unwrap();
    c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    c.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n")
        .unwrap();
    let t = Instant::now();
    let mut buf = [0u8; 64];
    let n = c.read(&mut buf).unwrap_or(0);
    assert!(
        t.elapsed() < Duration::from_secs(8),
        "the connection stayed open for {:?}",
        t.elapsed()
    );
    assert!(
        n == 0 || String::from_utf8_lossy(&buf[..n]).contains("408"),
        "{:?}",
        &buf[..n]
    );

    // The server is still fine.
    assert_eq!(s.req("GET", "/health", None).0, 200);
}

#[test]
fn bearer_token_protects_the_api_but_not_the_page() {
    let tmp = tempfile::tempdir().unwrap();
    let db = new_db(tmp.path(), 3, "l2");
    let tok = tmp.path().join("token");
    std::fs::write(&tok, "correct-horse-battery-staple\n").unwrap();
    let s = Server::start(
        std::path::Path::new(&db),
        21303,
        &["--token-file", tok.to_str().unwrap()],
    );
    let get = |path: &str, token: Option<&str>| request(s.addr, "GET", path, None, token).unwrap();
    assert_eq!(get("/v1/info", None).0, 401);
    assert_eq!(get("/v1/info", Some("wrong")).0, 401);
    assert_eq!(get("/v1/info", Some("correct-horse-battery-stapl")).0, 401);
    assert_eq!(get("/v1/info", Some("correct-horse-battery-staple")).0, 200);
    let (code, head, _) = request_full(s.addr, "GET", "/v1/info", None, None).unwrap();
    assert!(
        code == 401 && head.to_lowercase().contains("www-authenticate: bearer"),
        "{head}"
    );
    let (code, _) = request(
        s.addr,
        "PUT",
        "/v1/vectors/1",
        Some(r#"{"vector":[1,2,3]}"#),
        None,
    )
    .unwrap();
    assert_eq!(code, 401);
    assert_eq!(get("/health", None).0, 200);
    let (code, head, body) = request_full(s.addr, "GET", "/", None, None).unwrap();
    assert_eq!(code, 200);
    assert!(
        body.contains("<title>altair") && !body.contains("http://") && !body.contains("https://")
    );
    assert!(
        head.to_lowercase()
            .contains("content-security-policy: default-src 'none'"),
        "{head}"
    );
}

#[test]
fn the_server_refuses_to_listen_openly_without_a_token_or_with_a_short_one() {
    let tmp = tempfile::tempdir().unwrap();
    let db = new_db(tmp.path(), 3, "l2");
    let (ok, _, err) = cli(&["serve", &db, "--addr", "0.0.0.0:21304"]);
    assert!(!ok && err.contains("not a loopback address"), "{err}");
    let tok = tmp.path().join("short");
    std::fs::write(&tok, "abc").unwrap();
    let (ok, _, err) = cli(&[
        "serve",
        &db,
        "--addr",
        "127.0.0.1:21304",
        "--token-file",
        tok.to_str().unwrap(),
    ]);
    assert!(!ok && err.contains("at least 16"), "{err}");
}

#[test]
fn a_trace_is_consistent_with_the_search_it_describes() {
    let tmp = tempfile::tempdir().unwrap();
    let db = new_db(tmp.path(), 4, "l2");
    // Enough vectors for several layers.
    let (ok, _, err) = cli(&[
        "create",
        &format!("{db}2"),
        "--dim",
        "4",
        "--m",
        "4",
        "--ef-construction",
        "16",
    ]);
    assert!(ok, "{err}");
    let db2 = format!("{db}2");
    let mut lines = String::new();
    for i in 0..600u32 {
        let (a, b) = ((i % 25) as f32, (i / 25) as f32);
        lines.push_str(&json!({"id": i, "vector": [a, b, a * 0.5, b * 0.25]}).to_string());
        lines.push('\n');
    }
    let file = tmp.path().join("v.jsonl");
    std::fs::write(&file, lines).unwrap();
    let (ok, _, err) = cli(&["load", &db2, file.to_str().unwrap()]);
    assert!(ok, "{err}");
    let s = Server::start(std::path::Path::new(&db2), 21305, &[]);
    let (code, v) = json_of(s.req(
        "POST",
        "/v1/search/trace",
        Some(r#"{"sample": true, "k": 5}"#),
    ));
    assert_eq!(code, 200, "{v}");
    let t = &v["trace"];
    let nodes = t["nodes"].as_array().unwrap();
    let events = t["events"].as_array().unwrap();
    assert!(!events.is_empty() && !nodes.is_empty());
    assert!(t["layers"].as_u64().unwrap() >= 2);
    for e in events {
        let e = e.as_array().unwrap();
        assert_eq!(e.len(), 7);
        assert!((e[2].as_u64().unwrap() as usize) < nodes.len());
    }
    let results = t["results"].as_array().unwrap();
    assert_eq!(results.len(), v["hits"].as_array().unwrap().len());
    for (r, h) in results.iter().zip(v["hits"].as_array().unwrap()) {
        assert_eq!(nodes[r.as_u64().unwrap() as usize][0], h["id"]);
    }
    let (code, v) = json_of(s.req(
        "POST",
        "/v1/search/trace",
        Some(r#"{"sample": true, "vector": [1,2,3,4]}"#),
    ));
    assert_eq!(code, 400, "{v}");
}

#[test]
fn terminating_the_server_writes_a_snapshot_and_exits_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    let db = new_db(tmp.path(), 3, "l2");
    let mut child = Command::new(BIN)
        .args(["serve", &db, "--addr", "127.0.0.1:21306"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let addr = "127.0.0.1:21306".parse().unwrap();
    let t = Instant::now();
    while request(addr, "GET", "/health", None, None).is_err() {
        assert!(t.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(
        request(
            addr,
            "PUT",
            "/v1/vectors/5",
            Some(r#"{"vector":[1,2,3]}"#),
            None
        )
        .unwrap()
        .0,
        201
    );
    Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap();
    let status = child.wait().unwrap();
    assert!(status.success(), "{status}");
    assert!(std::path::Path::new(&db).join("snapshot.alt").exists());
    let (ok, out, err) = cli(&["info", &db, "--check"]);
    assert!(ok, "{err}");
    assert!(
        out.contains("snapshot") && out.contains("log position 1"),
        "{out}"
    );
}

#[test]
fn pages_on_other_sites_cannot_use_the_api() {
    let tmp = tempfile::tempdir().unwrap();
    let db = new_db(tmp.path(), 3, "l2");
    let s = Server::start(
        std::path::Path::new(&db),
        21311,
        &["--allow-host", "vectors.internal"],
    );
    let body = r#"{"ops":[{"op":"upsert","id":1,"vector":[1,2,3]}]}"#;
    let call = |method: &str, path: &str, body: Option<&str>, extra: &[(&str, &str)]| {
        let (code, _, text) = request_with(s.addr, method, path, body, None, extra).unwrap();
        (code, text)
    };
    let port = s.addr.port();
    let own_origin = format!("http://localhost:{port}");

    // A page on another site posting a "simple" request: the browser sends Origin and no preflight.
    for extra in [
        vec![
            ("Origin", "http://evil.example"),
            ("Content-Type", "text/plain"),
        ],
        vec![("Origin", "null"), ("Content-Type", "text/plain")],
        vec![("Sec-Fetch-Site", "cross-site")],
        vec![("Sec-Fetch-Site", "same-site")],
    ] {
        for path in ["/v1/batch", "/v1/compact", "/v1/checkpoint"] {
            let b = (path == "/v1/batch").then_some(body);
            let (code, text) = call("POST", path, b, &extra);
            assert_eq!(code, 403, "{path} {extra:?}: {text}");
            assert!(text.contains("forbidden"), "{text}");
        }
    }
    // Nothing was stored by those requests.
    assert_eq!(call("GET", "/v1/info", None, &[]).0, 200);
    assert!(call("GET", "/v1/info", None, &[]).1.contains("\"live\":0"));

    // DNS rebinding: the page arrives under the attacker's own name.
    for path in ["/", "/health", "/v1/info", "/v1/vectors/1"] {
        let (code, text) = call("GET", path, None, &[("Host", "evil.example:21311")]);
        assert_eq!(code, 403, "{path}: {text}");
    }
    assert_eq!(
        call(
            "GET",
            "/v1/info",
            None,
            &[("Host", "localhost.evil.example")]
        )
        .0,
        403
    );

    // What a legitimate client sends still works: no headers, the page's own origin, an IP
    // address, and a host the operator allowed.
    assert_eq!(call("POST", "/v1/batch", Some(body), &[]).0, 200);
    let origin = [
        ("Origin", own_origin.as_str()),
        ("Sec-Fetch-Site", "same-origin"),
    ];
    assert_eq!(call("GET", "/v1/info", None, &origin).0, 200);
    assert_eq!(
        call("GET", "/v1/info", None, &[("Host", "127.0.0.1")]).0,
        200
    );
    assert_eq!(
        call("GET", "/v1/info", None, &[("Host", "[::1]:7700")]).0,
        200
    );
    assert_eq!(
        call("GET", "/v1/info", None, &[("Host", "Vectors.Internal:9")]).0,
        200
    );
}

#[test]
fn head_answers_like_get_without_a_body() {
    let tmp = tempfile::tempdir().unwrap();
    let db = new_db(tmp.path(), 3, "l2");
    let s = Server::start(std::path::Path::new(&db), 21312, &[]);
    for path in ["/", "/health", "/v1/info"] {
        let (code, head, body) = request_full(s.addr, "HEAD", path, None, None).unwrap();
        let (gcode, ghead, _) = request_full(s.addr, "GET", path, None, None).unwrap();
        assert_eq!((code, body.as_str()), (gcode, ""), "{path}");
        let len = |h: &str| {
            h.lines()
                .find(|l| l.to_lowercase().starts_with("content-length"))
                .map(str::to_lowercase)
        };
        assert_eq!(len(&head), len(&ghead), "{path}");
    }
    assert_eq!(
        request_full(s.addr, "HEAD", "/v1/nowhere", None, None)
            .unwrap()
            .0,
        404
    );
}
