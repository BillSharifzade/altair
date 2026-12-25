#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! The command line, and recovery from a damaged log, driven against the real binary.

mod common;

use common::cli;
use std::fs;
use std::io::Write;

/// A database loaded with the `load` command, which leaves a snapshot and an empty log.
fn loaded(n: u32) -> (tempfile::TempDir, String) {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db").to_str().unwrap().to_owned();
    assert!(cli(&["create", &db, "--dim", "3", "--no-quantize"]).0);
    let mut lines = String::new();
    for i in 0..n {
        lines.push_str(&format!(
            "{{\"id\":{i},\"vector\":[{i},0,1],\"attrs\":{{\"even\":{}}}}}\n",
            i % 2 == 0
        ));
    }
    let f = tmp.path().join("v.jsonl");
    fs::write(&f, lines).unwrap();
    let (ok, _, err) = cli(&["load", &db, f.to_str().unwrap(), "--batch", "10"]);
    assert!(ok, "{err}");
    // Progress is for terminals; a log or a pipe gets nothing but the result.
    assert_eq!(err, "", "stderr is not a terminal");
    (tmp, db)
}

/// A database whose log holds `n / 10` records and which has no snapshot: it is loaded through a
/// server that is then killed, as `load` and a clean shutdown both leave a snapshot behind.
fn setup(n: u32, port: u16) -> (tempfile::TempDir, String) {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db").to_str().unwrap().to_owned();
    assert!(cli(&["create", &db, "--dim", "3", "--no-quantize"]).0);
    let server = common::Server::start(std::path::Path::new(&db), port, &[]);
    for start in (0..n).step_by(10) {
        let ops: Vec<String> = (start..start + 10)
            .map(|i| format!("{{\"op\":\"upsert\",\"id\":{i},\"vector\":[{i},0,1],\"attrs\":{{\"even\":{}}}}}", i % 2 == 0))
            .collect();
        let body = format!("{{\"ops\":[{}]}}", ops.join(","));
        assert_eq!(server.req("POST", "/v1/batch", Some(&body)).0, 200);
    }
    server.kill9();
    (tmp, db)
}

#[test]
fn create_load_search_and_inspect() {
    let (_tmp, db) = loaded(50);
    let (ok, out, err) = cli(&["search", &db, "--vector", "7.4,0,1", "-k", "3", "--attrs"]);
    assert!(ok, "{err}");
    let ids: Vec<&str> = out
        .lines()
        .skip(2)
        .take(3)
        .map(|l| l.split_whitespace().nth(1).unwrap())
        .collect();
    assert_eq!(ids, ["7", "8", "6"], "{out}");
    assert!(out.contains("even=false"), "{out}");
    let (ok, out, _) = cli(&[
        "search",
        &db,
        "--like",
        "20",
        "-k",
        "2",
        "--filter",
        r#"{"even": false}"#,
    ]);
    assert!(ok);
    assert!(
        out.lines().nth(2).unwrap().split_whitespace().nth(1) == Some("19")
            || out.lines().nth(2).unwrap().split_whitespace().nth(1) == Some("21"),
        "{out}"
    );
    let (ok, out, _) = cli(&["info", &db]);
    assert!(ok && out.contains("50") && out.contains("kernels"), "{out}");
    let (ok, out, _) = cli(&["info", &db, "--check"]);
    assert!(
        ok && out.contains("50 nodes") && out.contains("0 records"),
        "{out}"
    );
}

#[test]
fn the_command_line_reports_mistakes_plainly() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db").to_str().unwrap().to_owned();
    let (ok, _, err) = cli(&["info", &db]);
    assert!(
        !ok && err.starts_with("error:") && err.contains("holds no altair database"),
        "{err}"
    );
    assert!(!cli(&["create", &db, "--dim", "0"]).0);
    assert!(cli(&["create", &db, "--dim", "3"]).0);
    let (ok, _, err) = cli(&["create", &db, "--dim", "3"]);
    assert!(!ok && err.contains("already holds"), "{err}");
    let (ok, _, err) = cli(&["search", &db, "--vector", "1,two,3"]);
    assert!(!ok && err.contains("\"two\" is not a number"), "{err}");
    let (ok, _, err) = cli(&["search", &db, "--vector", "1,2"]);
    assert!(!ok && err.contains("expects 3"), "{err}");
    let (ok, _, err) = cli(&["search", &db, "--vector", "1,2,3", "--filter", "{"]);
    assert!(!ok && err.contains("not valid JSON"), "{err}");
    let bad = tmp.path().join("bad.jsonl");
    fs::write(&bad, "{\"id\":1,\"vector\":[1,2,3]}\nnot json\n").unwrap();
    let (ok, _, err) = cli(&["load", &db, bad.to_str().unwrap()]);
    assert!(!ok && err.contains("line 2"), "{err}");
}

#[test]
fn a_torn_log_tail_is_removed_on_the_next_open() {
    let (_tmp, db) = setup(50, 41308);
    let wal = std::path::Path::new(&db).join("wal.log");
    let whole = fs::read(&wal).unwrap();
    // Half of a record, as left by a crash in the middle of a write.
    let mut f = fs::OpenOptions::new().append(true).open(&wal).unwrap();
    f.write_all(&whole[whole.len() - 100..whole.len() - 30])
        .unwrap();
    drop(f);
    let (ok, out, err) = cli(&["info", &db, "--check"]);
    assert!(ok, "{err}");
    assert!(
        out.contains("torn tail") && out.contains("70 bytes"),
        "{out}"
    );
    let (ok, out, err) = cli(&["info", &db]);
    assert!(ok, "{err}");
    assert!(out.contains("70 torn bytes removed"), "{out}");
    assert_eq!(fs::read(&wal).unwrap(), whole);
    let (ok, out, _) = cli(&["info", &db]);
    assert!(ok && out.contains("0 torn bytes removed"), "{out}");
}

#[test]
fn damage_in_the_middle_of_the_log_is_refused_until_repair() {
    let (_tmp, db) = setup(50, 41309);
    let wal = std::path::Path::new(&db).join("wal.log");
    let mut bytes = fs::read(&wal).unwrap();
    let mid = bytes.len() / 3;
    bytes[mid] ^= 0xff;
    fs::write(&wal, &bytes).unwrap();
    let (ok, _, err) = cli(&["info", &db]);
    assert!(
        !ok && err.contains("refusing to discard acknowledged writes"),
        "{err}"
    );
    let (ok, _, err) = cli(&["search", &db, "--vector", "1,0,1"]);
    assert!(!ok, "{err}");
    let (ok, out, err) = cli(&["repair", &db]);
    assert!(ok, "{err}");
    assert!(out.contains("bytes removed"), "{out}");
    let (ok, out, err) = cli(&["info", &db]);
    assert!(ok, "{err}");
    assert!(
        !out.contains(" 50 "),
        "records after the damage were dropped: {out}"
    );
}

#[test]
fn a_second_process_cannot_open_a_database_in_use() {
    let (_tmp, db) = loaded(5);
    let s = common::Server::start(std::path::Path::new(&db), 41307, &[]);
    let (ok, _, err) = cli(&["info", &db]);
    assert!(
        !ok && err.contains("locked by another altair process"),
        "{err}"
    );
    // Checking is read-only and allowed.
    assert!(cli(&["info", &db, "--check"]).0);
    drop(s);
}
