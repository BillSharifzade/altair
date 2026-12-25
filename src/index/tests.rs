use super::Strategy;
use super::*;
use crate::attrs::Scalar;
use crate::metric::{Builtin, MetricKind};
use crate::testutil::{Rng, clustered};
use proptest::prelude::*;
use proptest::strategy::Strategy as _;
use std::collections::{HashMap, HashSet};

fn index(kind: MetricKind, dim: usize, quantize: bool) -> Index<Builtin> {
    let mut cfg = Config::new(dim);
    cfg.quantize = quantize;
    cfg.ef_construction = 100;
    Index::new(Builtin::new(kind), cfg).unwrap()
}

fn demo_attrs(id: u64) -> Attrs {
    let h = |m: u64| (id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 20) % m;
    vec![
        ("s1000".to_owned(), Scalar::Int(h(1000) as i64)),
        ("s10".to_owned(), Scalar::Int(h(10) as i64)),
        ("s100".to_owned(), Scalar::Int(h(100) as i64)),
        ("s2".to_owned(), Scalar::Int(h(2) as i64)),
    ]
}

fn fill(ix: &Index<Builtin>, data: &[Vec<f32>]) {
    let items: Vec<Upsert> = data
        .iter()
        .enumerate()
        .map(|(i, v)| Upsert {
            id: i as u64,
            vector: v.clone(),
            attrs: demo_attrs(i as u64),
        })
        .collect();
    ix.upsert_many(&items, 2).unwrap();
}

/// Exact nearest `k` ids among `ids`, by the metric.
fn brute(
    m: &Builtin,
    data: &HashMap<u64, Vec<f32>>,
    q: &[f32],
    k: usize,
    keep: impl Fn(u64) -> bool,
) -> Vec<u64> {
    let mut q = q.to_vec();
    m.prepare(&mut q).unwrap();
    let mut all: Vec<(f32, u64)> = data
        .iter()
        .filter(|(id, _)| keep(**id))
        .map(|(id, v)| {
            let mut v = v.clone();
            m.prepare(&mut v).unwrap();
            (m.distance(&q, &v), *id)
        })
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    all.into_iter().take(k).map(|x| x.1).collect()
}

fn recall(got: &[Hit], want: &[u64]) -> f64 {
    if want.is_empty() {
        return 1.0;
    }
    let set: HashSet<u64> = want.iter().copied().collect();
    got.iter().filter(|h| set.contains(&h.id)).count() as f64 / want.len() as f64
}

fn mean_recall(
    ix: &Index<Builtin>,
    data: &HashMap<u64, Vec<f32>>,
    queries: &[Vec<f32>],
    opts: &SearchOptions,
    keep: impl Fn(u64) -> bool + Copy,
) -> f64 {
    let mut total = 0.0;
    for q in queries {
        let (hits, _) = ix.search(q, opts).unwrap();
        total += recall(&hits, &brute(ix.metric(), data, q, opts.k, keep));
    }
    total / queries.len() as f64
}

fn world(n: usize, dim: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut all = clustered(n + 40, dim, 7);
    let queries = all.split_off(n);
    (all, queries)
}

fn as_map(data: &[Vec<f32>]) -> HashMap<u64, Vec<f32>> {
    data.iter()
        .cloned()
        .enumerate()
        .map(|(i, v)| (i as u64, v))
        .collect()
}

#[test]
fn recall_is_high_for_every_metric_with_and_without_codes() {
    let (data, queries) = world(2500, 24);
    let map = as_map(&data);
    for kind in [MetricKind::L2, MetricKind::Cosine, MetricKind::Dot] {
        for quantize in [false, true] {
            let ix = index(kind, 24, quantize);
            fill(&ix, &data);
            assert_eq!(ix.stats().quantized, quantize);
            ix.graph.read().validate().unwrap();
            let opts = SearchOptions {
                k: 10,
                ef: 80,
                ..Default::default()
            };
            let r = mean_recall(&ix, &map, &queries, &opts, |_| true);
            assert!(r >= 0.93, "{kind:?} quantize={quantize}: recall {r}");
        }
    }
}

#[test]
fn results_are_sorted_with_exact_distances() {
    let (data, queries) = world(1500, 16);
    let ix = index(MetricKind::L2, 16, true);
    fill(&ix, &data);
    let (hits, stats) = ix.search(&queries[0], &SearchOptions::default()).unwrap();
    assert_eq!(stats.method, Method::QuantizedWalk);
    assert_eq!(hits.len(), 10);
    for w in hits.windows(2) {
        assert!(w[0].distance <= w[1].distance);
    }
    for h in &hits {
        let want: f32 = queries[0]
            .iter()
            .zip(&data[h.id as usize])
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        assert!(
            (h.distance - want).abs() <= 1e-3 * want.max(1.0),
            "{} vs {want}",
            h.distance
        );
    }
}

#[test]
fn filters_stay_correct_down_to_a_tenth_of_a_percent() {
    let (data, queries) = world(6000, 16);
    let map = as_map(&data);
    let ix = index(MetricKind::L2, 16, true);
    fill(&ix, &data);
    for (field, share) in [("s2", 0.5), ("s10", 0.1), ("s100", 0.01), ("s1000", 0.001)] {
        let filter = Filter::from_json(&serde_json::json!({ field: 1 })).unwrap();
        let keep = |id: u64| {
            demo_attrs(id)
                .iter()
                .any(|(n, v)| n == field && *v == Scalar::Int(1))
        };
        let matching = (0..6000u64).filter(|&i| keep(i)).count();
        assert!(matching > 0, "{field} matches nothing");
        let opts = SearchOptions {
            k: 10,
            ef: 64,
            filter: Some(filter),
            ..Default::default()
        };
        let r = mean_recall(&ix, &map, &queries, &opts, keep);
        assert!(r >= 0.95, "{field} ({share}, {matching} items): recall {r}");
        let (hits, stats) = ix.search(&queries[1], &opts).unwrap();
        assert!(
            hits.iter().all(|h| keep(h.id)),
            "a result violates the filter"
        );
        assert_eq!(stats.matches, Some(matching));
        if share <= 0.01 {
            assert_eq!(stats.method, Method::Scan, "{field} should be scanned");
        }
    }
}

#[test]
fn a_filter_that_matches_nothing_returns_nothing() {
    let (data, queries) = world(1200, 8);
    let ix = index(MetricKind::L2, 8, false);
    fill(&ix, &data);
    let f = Filter::from_json(&serde_json::json!({"s10": 99})).unwrap();
    for strategy in [Strategy::Auto, Strategy::Walk, Strategy::Scan] {
        let opts = SearchOptions {
            filter: Some(f.clone()),
            strategy,
            ..Default::default()
        };
        assert!(ix.search(&queries[0], &opts).unwrap().0.is_empty());
    }
}

#[test]
fn forced_walk_with_a_rare_filter_may_miss_but_never_returns_wrong_items() {
    let (data, queries) = world(4000, 16);
    let ix = index(MetricKind::L2, 16, false);
    fill(&ix, &data);
    let f = Filter::from_json(&serde_json::json!({"s1000": 5})).unwrap();
    let opts = SearchOptions {
        filter: Some(f),
        strategy: Strategy::Walk,
        ef: 32,
        ..Default::default()
    };
    let (hits, _) = ix.search(&queries[0], &opts).unwrap();
    for h in hits {
        assert!(demo_attrs(h.id).contains(&("s1000".to_owned(), Scalar::Int(5))));
    }
}

#[test]
fn deleting_and_updating_most_of_the_data_keeps_recall_up() {
    let (data, queries) = world(3000, 16);
    let ix = index(MetricKind::L2, 16, true);
    fill(&ix, &data);
    let mut live = as_map(&data);
    let mut rng = Rng(99);
    for id in 0..3000u64 {
        match rng.next_u64() % 10 {
            0..=4 => {
                assert!(ix.delete(id));
                live.remove(&id);
            }
            5 | 6 => {
                let v: Vec<f32> = (0..16).map(|_| rng.gauss() * 4.0).collect();
                assert!(ix.upsert(id, &v, &demo_attrs(id)).unwrap());
                live.insert(id, v);
            }
            _ => {}
        }
    }
    assert!(!ix.delete(0) || live.contains_key(&0));
    let s = ix.stats();
    assert_eq!(s.live, live.len());
    assert!(s.deleted > 1000);
    ix.graph.read().validate().unwrap();
    let opts = SearchOptions {
        k: 10,
        ef: 100,
        ..Default::default()
    };
    let before = mean_recall(&ix, &live, &queries, &opts, |_| true);
    assert!(before >= 0.9, "before compaction: {before}");
    ix.compact(2).unwrap();
    let s = ix.stats();
    assert_eq!((s.live, s.deleted), (live.len(), 0));
    ix.graph.read().validate().unwrap();
    let after = mean_recall(&ix, &live, &queries, &opts, |_| true);
    assert!(after >= 0.93, "after compaction: {after}");
    for q in &queries {
        for h in ix.search(q, &opts).unwrap().0 {
            assert!(live.contains_key(&h.id));
        }
    }
}

#[test]
fn upsert_replaces_and_get_returns_the_new_value() {
    let ix = index(MetricKind::L2, 3, false);
    assert!(
        !ix.upsert(5, &[1.0, 2.0, 3.0], &vec![("a".into(), Scalar::Int(1))])
            .unwrap()
    );
    assert!(
        ix.upsert(5, &[9.0, 9.0, 9.0], &vec![("a".into(), Scalar::Int(2))])
            .unwrap()
    );
    let (v, a) = ix.get(5).unwrap();
    assert_eq!(v, vec![9.0, 9.0, 9.0]);
    assert_eq!(a, vec![("a".to_owned(), Scalar::Int(2))]);
    assert_eq!(ix.stats().live, 1);
    let (hits, _) = ix
        .search(&[9.0, 9.0, 9.0], &SearchOptions::default())
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, 5);
    assert!(ix.delete(5));
    assert!(!ix.delete(5));
    assert!(ix.get(5).is_none());
    assert!(
        ix.search(&[9.0; 3], &SearchOptions::default())
            .unwrap()
            .0
            .is_empty()
    );
    // The index recovers from being emptied.
    ix.upsert(6, &[0.0, 0.0, 0.0], &vec![]).unwrap();
    assert_eq!(
        ix.search(&[1.0; 3], &SearchOptions::default()).unwrap().0[0].id,
        6
    );
}

#[test]
fn bad_input_is_refused_and_changes_nothing() {
    let ix = index(MetricKind::Cosine, 3, false);
    for bad in [
        vec![f32::NAN, 0.0, 1.0],
        vec![f32::INFINITY, 0.0, 1.0],
        vec![f32::NEG_INFINITY, 0.0, 1.0],
        vec![1.0, 2.0],
        vec![0.0, 0.0, 0.0],
        vec![1.0e30, 0.0, 0.0],
    ] {
        assert!(ix.upsert(1, &bad, &vec![]).is_err(), "{bad:?}");
        assert!(
            ix.search(&bad, &SearchOptions::default()).is_err(),
            "{bad:?}"
        );
    }
    let items = vec![
        Upsert {
            id: 1,
            vector: vec![1.0, 0.0, 0.0],
            attrs: vec![],
        },
        Upsert {
            id: 2,
            vector: vec![f32::NAN, 0.0, 0.0],
            attrs: vec![],
        },
    ];
    assert!(ix.upsert_many(&items, 2).is_err());
    assert_eq!(ix.stats().live, 0);
    let dup = vec![items[0].clone(), items[0].clone()];
    assert!(ix.upsert_many(&dup, 1).is_err());
    let opts = SearchOptions {
        k: 0,
        ..Default::default()
    };
    assert!(ix.search(&[1.0, 0.0, 0.0], &opts).is_err());
    let opts = SearchOptions {
        ef: usize::MAX,
        ..Default::default()
    };
    assert!(ix.search(&[1.0, 0.0, 0.0], &opts).is_err());
}

#[test]
fn the_node_limit_is_enforced() {
    let mut cfg = Config::new(2);
    cfg.max_nodes = 5;
    cfg.quantize = false;
    let ix = Index::new(Builtin::new(MetricKind::L2), cfg).unwrap();
    for i in 0..5 {
        ix.upsert(i, &[i as f32, 0.0], &vec![]).unwrap();
    }
    assert!(matches!(
        ix.upsert(9, &[0.0, 0.0], &vec![]),
        Err(Error::Full { .. })
    ));
    ix.delete(0);
    assert!(matches!(
        ix.upsert(9, &[0.0, 0.0], &vec![]),
        Err(Error::Full { deleted: 1, .. })
    ));
    ix.compact(1).unwrap();
    ix.upsert(9, &[0.0, 0.0], &vec![]).unwrap();
}

#[test]
fn searches_run_while_writers_insert_update_and_delete() {
    let (data, queries) = world(2000, 16);
    let ix = index(MetricKind::L2, 16, true);
    fill(&ix, &data[..1200]);
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        for t in 0..3 {
            let (ix, queries, stop) = (&ix, &queries, &stop);
            s.spawn(move || {
                let mut n = 0;
                while !stop.load(Ordering::Relaxed) {
                    let (hits, _) = ix
                        .search(&queries[(n + t) % queries.len()], &SearchOptions::default())
                        .unwrap();
                    assert!(hits.len() <= 10);
                    assert!(hits.windows(2).all(|w| w[0].distance <= w[1].distance));
                    n += 1;
                }
            });
        }
        let writer = s.spawn(|| {
            for (i, v) in data.iter().enumerate().skip(1200) {
                ix.upsert(i as u64, v, &demo_attrs(i as u64)).unwrap();
                if i % 4 == 0 {
                    ix.delete((i - 1200) as u64);
                }
                if i % 7 == 0 {
                    ix.upsert((i - 1000) as u64, v, &vec![]).unwrap();
                }
            }
        });
        writer.join().unwrap();
        stop.store(true, Ordering::Relaxed);
    });
    ix.graph.read().validate().unwrap();
    // Every stored item is its own nearest neighbour.
    let mut missed = 0;
    for id in ix.ids(usize::MAX) {
        let (v, _) = ix.get(id).unwrap();
        let opts = SearchOptions {
            k: 1,
            ef: 64,
            ..Default::default()
        };
        let (hits, _) = ix.search(&v, &opts).unwrap();
        if hits[0].distance > 1e-3 {
            missed += 1;
        }
    }
    assert!(missed <= 10, "{missed} items not found by their own vector");
}

#[test]
fn a_trace_describes_a_real_walk() {
    let (data, queries) = world(1500, 16);
    let ix = index(MetricKind::L2, 16, true);
    fill(&ix, &data);
    let (hits, _, trace) = ix
        .search_traced(&queries[0], &SearchOptions::default())
        .unwrap();
    assert_eq!(trace.results.len(), hits.len());
    for (r, h) in trace.results.iter().zip(&hits) {
        assert_eq!(trace.nodes[*r as usize].id, h.id);
        assert!((trace.nodes[*r as usize].dist - h.distance).abs() < 1e-3);
    }
    assert!(trace.layers >= 2);
    assert!(
        trace
            .events
            .iter()
            .any(|e| matches!(e, Event::Rescore { .. }))
    );
    for e in &trace.events {
        let n = match e {
            Event::Enter { node, .. }
            | Event::Expand { node, .. }
            | Event::Rescore { node, .. } => *node,
            Event::Touch { node, from, .. } => {
                assert!((*from as usize) < trace.nodes.len());
                *node
            }
        };
        assert!((n as usize) < trace.nodes.len());
    }
    assert!(!trace.background.is_empty());
}

#[derive(Debug, Clone)]
enum Op {
    Put(u8, [i8; 4]),
    Del(u8),
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn index_matches_a_simple_model(ops in prop::collection::vec(
        prop_oneof![
            (0u8..30, prop::array::uniform4(-20i8..20)).prop_map(|(i, v)| Op::Put(i, v)),
            (0u8..30).prop_map(Op::Del),
        ], 1..120)
    ) {
        let mut cfg = Config::new(4);
        cfg.m = 4;
        cfg.ef_construction = 16;
        cfg.quantize = false;
        let ix = Index::new(Builtin::new(MetricKind::L2), cfg).unwrap();
        let mut model: HashMap<u64, Vec<f32>> = HashMap::new();
        for op in ops {
            match op {
                Op::Put(i, v) => {
                    let v: Vec<f32> = v.iter().map(|&x| f32::from(x)).collect();
                    ix.upsert(u64::from(i), &v, &vec![]).unwrap();
                    model.insert(u64::from(i), v);
                }
                Op::Del(i) => {
                    prop_assert_eq!(ix.delete(u64::from(i)), model.remove(&u64::from(i)).is_some());
                }
            }
        }
        ix.graph.read().validate().map_err(TestCaseError::fail)?;
        prop_assert_eq!(ix.stats().live, model.len());
        let q = [1.0, -2.0, 3.0, 0.5];
        let want = brute(ix.metric(), &model, &q, 5, |_| true);
        let scan = SearchOptions { k: 5, strategy: Strategy::Scan, ..Default::default() };
        let got: Vec<u64> = ix.search(&q, &scan).unwrap().0.iter().map(|h| h.id).collect();
        // Equal distances may order differently; compare as distance lists.
        let d = |ids: &[u64]| ids.iter().map(|i| {
            let v = &model[i];
            q.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum::<f32>()
        }).collect::<Vec<_>>();
        prop_assert_eq!(d(&got), d(&want));
        let walk = SearchOptions { k: 5, ef: 200, ..Default::default() };
        for h in ix.search(&q, &walk).unwrap().0 {
            prop_assert!(model.contains_key(&h.id));
        }
    }
}

fn items_of(data: &[Vec<f32>], range: std::ops::Range<usize>) -> Vec<Upsert> {
    range
        .map(|i| Upsert {
            id: i as u64,
            vector: data[i].clone(),
            attrs: demo_attrs(i as u64),
        })
        .collect()
}

#[test]
fn a_single_threaded_batch_insert_is_deterministic() {
    let (data, queries) = world(1800, 16);
    let build = || {
        let ix = index(MetricKind::L2, 16, true);
        ix.upsert_many(&items_of(&data, 0..900), 1).unwrap();
        ix.upsert_many(&items_of(&data, 900..1800), 1).unwrap();
        ix
    };
    let (a, b) = (build(), build());
    a.graph.read().validate().unwrap();
    let opts = SearchOptions {
        k: 10,
        ef: 40,
        ..Default::default()
    };
    for q in &queries {
        let (ha, sa) = a.search(q, &opts).unwrap();
        let (hb, sb) = b.search(q, &opts).unwrap();
        let ids = |h: &[Hit]| {
            h.iter()
                .map(|x| (x.id, x.distance.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&ha), ids(&hb));
        assert_eq!(sa.evals, sb.evals, "the two walks visited different graphs");
    }
}

#[test]
fn grouped_inserts_replace_ids_and_stay_searchable() {
    let (data, queries) = world(2400, 16);
    let ix = index(MetricKind::L2, 16, false);
    // Past the point where groups start, with a batch that replaces some stored ids and
    // inserts new ones, from several threads.
    ix.upsert_many(&items_of(&data, 0..1500), 3).unwrap();
    let mut batch = items_of(&data, 1500..2000);
    for (k, item) in batch.iter_mut().enumerate().take(100) {
        item.id = k as u64 * 3;
    }
    ix.upsert_many(&batch, 3).unwrap();
    ix.graph.read().validate().unwrap();
    for (k, item) in batch.iter().enumerate().take(100) {
        let (v, _) = ix.get(k as u64 * 3).unwrap();
        assert_eq!(v, item.vector, "id {} was not replaced", item.id);
    }
    assert_eq!(ix.stats().live, 1900);
    let mut model: HashMap<u64, Vec<f32>> = as_map(&data[..1500]);
    for item in &batch {
        model.insert(item.id, item.vector.clone());
    }
    let opts = SearchOptions {
        k: 10,
        ef: 80,
        ..Default::default()
    };
    let r = mean_recall(&ix, &model, &queries, &opts, |_| true);
    assert!(r >= 0.93, "recall after grouped inserts: {r}");
}

/// A walk is approximate even for a vector that is stored: it may settle on a neighbour.
/// The README gives the figures this prints.
#[test]
fn a_stored_vector_almost_always_finds_itself() {
    let (n, dim) = (5000u64, 32);
    let mut rng = Rng(11);
    let data: Vec<Vec<f32>> = (0..n)
        .map(|_| (0..dim).map(|_| rng.gauss()).collect())
        .collect();
    let ix = index(MetricKind::L2, dim, false);
    fill(&ix, &data);
    let missed = |ef: usize, strategy: Strategy, every: usize| {
        let opts = SearchOptions {
            k: 1,
            ef,
            strategy,
            ..Default::default()
        };
        (0..n)
            .step_by(every)
            .filter(|&id| ix.search(&data[id as usize], &opts).unwrap().0[0].id != id)
            .count()
    };
    let (narrow, wide) = (
        missed(64, Strategy::Walk, 1),
        missed(400, Strategy::Walk, 1),
    );
    println!(
        "of {n} stored vectors, the walk missed {narrow} with ef = 64 and {wide} with ef = 400"
    );
    assert!(narrow <= 50 && wide <= 10, "missed {narrow} and {wide}");
    assert_eq!(missed(64, Strategy::Scan, 50), 0, "the scan is exact");
}
