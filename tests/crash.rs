#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Kill the real server with SIGKILL at random moments and check what survived.
//!
//! Writers send upserts, deletes and multi-operation batches over HTTP and note which were
//! acknowledged. After each kill the database is checked on disk, reopened, and compared with
//! what was acknowledged: every acknowledged write must be there, an operation that was in
//! flight may be there or not, a batch must be there entirely or not at all, and nothing may
//! be corrupt.
//!
//! SIGKILL ends the process but leaves the operating system's page cache intact, so this test
//! shows that nothing acknowledged is lost when this process dies. It cannot show what happens
//! when power is lost; see the README on fsync.
//!
//! The number of rounds comes from `ALTAIR_CRASH_ROUNDS` (default 6). Ports 21310-21319.

mod common;

use common::{Server, cli};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const WRITERS: u64 = 3;
const DIM: usize = 8;

/// The vector stored for `id` at `version`.
fn vector(id: u64, version: u64) -> Vec<f32> {
    (0..DIM)
        .map(|i| ((id * 31 + version * 7 + i as u64 * 13) % 1000) as f32 / 10.0 + version as f32)
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
enum State {
    Absent,
    Version(u64),
}

/// What a client knows about one id: the state of the last acknowledged operation, and the
/// states the one unacknowledged operation (if any) would produce.
#[derive(Clone, Debug)]
struct Knowledge {
    acked: State,
    maybe: Option<State>,
    next_version: u64,
}

/// An operation sent as one request: for each id, the state before and the state it would produce.
struct Sent {
    results: Vec<(u64, State, State)>,
}

struct Shared {
    know: Mutex<HashMap<u64, Knowledge>>,
    in_flight: Mutex<HashMap<u64, Sent>>,
    acked_ops: Mutex<u64>,
}

fn rng(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn writer(
    addr: std::net::SocketAddr,
    who: u64,
    shared: Arc<Shared>,
    stop: Arc<AtomicBool>,
    mut seed: u64,
) {
    let pick_id = |r: u64| (r % 400) * WRITERS + who;
    while !stop.load(Ordering::Relaxed) {
        let r = rng(&mut seed);
        // 1 in 4 requests is a batch of up to five operations on distinct ids.
        let n = if r.is_multiple_of(4) {
            2 + (rng(&mut seed) % 4) as usize
        } else {
            1
        };
        let mut ids = Vec::new();
        while ids.len() < n {
            let id = pick_id(rng(&mut seed));
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        let mut ops = Vec::new();
        let mut results = Vec::new();
        {
            let mut know = shared.know.lock().unwrap();
            for &id in &ids {
                let k = know.entry(id).or_insert(Knowledge {
                    acked: State::Absent,
                    maybe: None,
                    next_version: 1,
                });
                let before = k.acked.clone();
                if rng(&mut seed).is_multiple_of(5) && k.acked != State::Absent {
                    ops.push(json!({"op": "delete", "id": id}));
                    results.push((id, before, State::Absent));
                } else {
                    let v = k.next_version;
                    k.next_version += 1;
                    ops.push(json!({"op": "upsert", "id": id, "vector": vector(id, v), "attrs": {"v": v, "w": who}}));
                    results.push((id, before, State::Version(v)));
                }
                k.maybe = Some(results.last().unwrap().2.clone());
            }
        }
        shared.in_flight.lock().unwrap().insert(
            who,
            Sent {
                results: results.clone(),
            },
        );
        let body = json!({"ops": ops}).to_string();
        let ok = common::request(addr, "POST", "/v1/batch", Some(&body), None)
            .is_ok_and(|(c, _)| c == 200);
        if !ok {
            return; // The server died; the operation stays "maybe".
        }
        let mut know = shared.know.lock().unwrap();
        for (id, _, st) in results {
            if let Some(k) = know.get_mut(&id) {
                k.acked = st;
                k.maybe = None;
            }
        }
        shared.in_flight.lock().unwrap().remove(&who);
        *shared.acked_ops.lock().unwrap() += 1;
    }
}

/// Read the stored state of `id` from a running server.
fn observe(s: &Server, id: u64) -> State {
    let (code, body) = s.req("GET", &format!("/v1/vectors/{id}"), None);
    match code {
        404 => State::Absent,
        200 => {
            let v: Value = serde_json::from_str(&body).unwrap();
            let ver = v["attrs"]["v"].as_u64().unwrap();
            let got: Vec<f32> = v["vector"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(
                got,
                vector(id, ver),
                "id {id} holds a vector that does not belong to version {ver}"
            );
            State::Version(ver)
        }
        other => panic!("GET {id} answered {other}: {body}"),
    }
}

#[test]
fn acknowledged_writes_survive_sigkill() {
    let rounds: usize = std::env::var("ALTAIR_CRASH_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("db");
    let dbs = db.to_str().unwrap();
    assert!(
        cli(&[
            "create",
            dbs,
            "--dim",
            &DIM.to_string(),
            "--no-quantize",
            "--ef-construction",
            "32"
        ])
        .0
    );
    let shared = Arc::new(Shared {
        know: Mutex::new(HashMap::new()),
        in_flight: Mutex::new(HashMap::new()),
        acked_ops: Mutex::new(0),
    });
    let mut seed = 0xa17a_1124u64;
    let (mut total_in_flight, mut total_maybe_applied, mut torn_tails, mut checkpoints) =
        (0usize, 0usize, 0usize, 0usize);

    for round in 0..rounds {
        let server = Server::start(&db, 21310, &[]);
        // Resolve what the previous round left undecided, now that the data has been recovered.
        let ids: Vec<u64> = shared.know.lock().unwrap().keys().copied().collect();
        let sent: Vec<Sent> = std::mem::take(&mut *shared.in_flight.lock().unwrap())
            .into_values()
            .collect();
        total_in_flight += sent.len();
        for id in &ids {
            let seen = observe(&server, *id);
            let mut know = shared.know.lock().unwrap();
            let k = know.get_mut(id).unwrap();
            let allowed = std::iter::once(k.acked.clone())
                .chain(k.maybe.clone())
                .collect::<Vec<_>>();
            assert!(
                allowed.contains(&seen),
                "round {round}: id {id} is {seen:?}, but only {allowed:?} are possible (acknowledged: {:?})",
                k.acked
            );
            if k.maybe.as_ref() == Some(&seen) && k.acked != seen {
                total_maybe_applied += 1;
            }
            k.acked = seen;
            k.maybe = None;
            if let State::Version(v) = k.acked {
                k.next_version = k.next_version.max(v + 1);
            }
        }
        // A batch is applied entirely or not at all.
        for batch in sent.iter().filter(|b| b.results.len() > 1) {
            // An element is informative if applying it changes the state: an upsert always does,
            // a delete only if the id was present.
            let applied: Vec<bool> = batch
                .results
                .iter()
                .filter(|(_, before, after)| before != after)
                .map(|(id, _, after)| shared.know.lock().unwrap()[id].acked == *after)
                .collect();
            assert!(
                applied.iter().all(|&a| a) || applied.iter().all(|&a| !a),
                "round {round}: a batch was applied in part: {applied:?} {:?}",
                batch.results
            );
        }
        // The server's own count agrees with what is readable.
        let present = shared
            .know
            .lock()
            .unwrap()
            .values()
            .filter(|k| k.acked != State::Absent)
            .count();
        let (_, info) = server.req("GET", "/v1/info", None);
        let info: Value = serde_json::from_str(&info).unwrap();
        assert_eq!(
            info["live"].as_u64().unwrap() as usize,
            present,
            "round {round}: item count"
        );
        // Stored vectors are found by searching for them: always by the exact scan, and nearly
        // always by the walk, which is approximate and may miss one in a few hundred.
        let stored: Vec<(u64, u64)> = shared
            .know
            .lock()
            .unwrap()
            .iter()
            .filter_map(|(&id, k)| match k.acked {
                State::Version(v) => Some((id, v)),
                State::Absent => None,
            })
            .take(40)
            .collect();
        let finds = |id: u64, v: u64, strategy: &str| {
            let body = json!({"vector": vector(id, v), "k": 1, "strategy": strategy}).to_string();
            let (code, out) = server.req("POST", "/v1/search", Some(&body));
            assert_eq!(code, 200, "{out}");
            let out: Value = serde_json::from_str(&out).unwrap();
            out["hits"][0]["distance"]
                .as_f64()
                .is_some_and(|d| d < 1e-3)
        };
        let mut missed = Vec::new();
        for &(id, v) in &stored {
            assert!(
                finds(id, v, "scan"),
                "round {round}: the scan did not find {id}"
            );
            if !finds(id, v, "walk") {
                missed.push(id);
            }
        }
        assert!(
            missed.len() * 10 <= stored.len(),
            "round {round}: the walk missed {missed:?} of {} stored vectors",
            stored.len()
        );

        // Write until a random moment, then kill.
        let stop = Arc::new(AtomicBool::new(false));
        let handles: Vec<_> = (0..WRITERS)
            .map(|w| {
                let (sh, st, s) = (Arc::clone(&shared), Arc::clone(&stop), rng(&mut seed));
                let addr = server.addr;
                std::thread::spawn(move || writer(addr, w, sh, st, s))
            })
            .collect();
        let maint = {
            let (st, addr, mut s) = (Arc::clone(&stop), server.addr, rng(&mut seed));
            std::thread::spawn(move || {
                let mut n = 0;
                while !st.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(20 + rng(&mut s) % 60));
                    let path = if rng(&mut s).is_multiple_of(4) {
                        "/v1/compact"
                    } else {
                        "/v1/checkpoint"
                    };
                    if common::request(addr, "POST", path, None, None).is_ok_and(|(c, _)| c == 200)
                    {
                        n += 1;
                    }
                }
                n
            })
        };
        std::thread::sleep(Duration::from_millis(40 + rng(&mut seed) % 400));
        server.kill9();
        stop.store(true, Ordering::Relaxed);
        for h in handles {
            h.join().unwrap();
        }
        checkpoints += maint.join().unwrap();

        // Without opening the database for writing, every checksum on disk must verify.
        let (ok, out, err) = cli(&["info", dbs, "--check"]);
        assert!(ok, "round {round}: the files on disk are damaged: {err}");
        if out.contains("torn tail") {
            torn_tails += 1;
        }
    }
    // One last recovery, to resolve the final round.
    let server = Server::start(&db, 21310, &[]);
    let ids: Vec<u64> = shared.know.lock().unwrap().keys().copied().collect();
    for id in &ids {
        let seen = observe(&server, *id);
        let k = shared.know.lock().unwrap()[id].clone();
        let allowed = std::iter::once(k.acked).chain(k.maybe).collect::<Vec<_>>();
        assert!(
            allowed.contains(&seen),
            "id {id} is {seen:?}, allowed {allowed:?}"
        );
    }
    drop(server);
    println!(
        "crash test: {rounds} SIGKILLs, {} acknowledged requests, {total_in_flight} in flight at a kill ({total_maybe_applied} of them had been applied), {torn_tails} torn log tails, {checkpoints} checkpoints/compactions; no acknowledged write lost",
        shared.acked_ops.lock().unwrap()
    );
}
