//! `altair bench`: recall, speed, memory and build time against exact search.
//!
//! The exact answers are computed here by brute force over the raw vectors,
//! with the distance kernels but without touching the index, so recall is a
//! measurement and not an estimate.

use crate::attrs::Scalar;
use crate::demo;
use crate::error::{Error, Result};
use crate::filter::Filter;
use crate::fvecs::{self, Vectors};
use crate::index::{Config, Hit, Index, SearchOptions, Strategy, Upsert};
use crate::metric::{Builtin, MetricKind};
use crate::simd::Kernels;
use crate::style::{self, Style};
use crate::svg;
use serde::{Deserialize, Serialize};
use std::collections::BinaryHeap;
use std::path::PathBuf;
use std::time::Instant;

/// Arguments of `altair bench`.
#[derive(Debug, clap::Args)]
pub struct Args {
    /// `.fvecs` file with the vectors to index.
    #[arg(long)]
    base: Option<PathBuf>,
    /// `.fvecs` file with the query vectors.
    #[arg(long)]
    queries: Option<PathBuf>,
    /// Index the first this many vectors.
    #[arg(long, default_value_t = 100_000)]
    n: usize,
    /// Use the first this many queries.
    #[arg(long, default_value_t = 1000)]
    nq: usize,
    /// Results per query.
    #[arg(short, default_value_t = 10)]
    k: usize,
    /// Walk on 8-bit codes (`on`) or on full vectors (`off`). The index is built to match.
    #[arg(long, default_value = "on")]
    quantize: String,
    /// Links per node on upper layers.
    #[arg(long, default_value_t = 16)]
    m: usize,
    /// Candidate-list width while inserting.
    #[arg(long, default_value_t = 128)]
    ef_construction: usize,
    /// Threads for building and for the throughput figure.
    #[arg(long)]
    threads: Option<usize>,
    /// Candidate-list widths to sweep.
    #[arg(long, default_value = "10,16,24,32,48,64,96,128,192,256,384")]
    ef_list: String,
    /// Also measure recall under filters at 50%, 10%, 1% and 0.1% selectivity.
    #[arg(long)]
    filters: bool,
    /// Also measure recall after deleting and updating a large share of the items.
    #[arg(long)]
    mutate: bool,
    /// Name of this run in the report; defaults to `full` or `quantized`.
    #[arg(long)]
    label: Option<String>,
    /// Write the results to this JSON file.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Instead of measuring, merge these result files into tables.
    #[arg(long, num_args = 1.., conflicts_with_all = ["base", "queries"])]
    report: Vec<PathBuf>,
    /// With --report, write the recall-against-throughput chart here.
    #[arg(long)]
    svg: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Machine {
    cpu: String,
    threads: usize,
    load_average: String,
    kernels: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Point {
    ef: usize,
    recall: f64,
    qps: f64,
    p50_us: f64,
    p99_us: f64,
    evals: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FilterRow {
    field: String,
    share: f64,
    matches: usize,
    auto_method: String,
    auto_recall: f64,
    auto_qps: f64,
    walk_recall: f64,
    walk_qps: f64,
    scan_qps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MutateRow {
    stage: String,
    live: usize,
    deleted: usize,
    recall: f64,
    qps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct KernelTime {
    name: String,
    l2_ns: f64,
    dot_ns: f64,
    l2_u8_ns: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Run {
    label: String,
    machine: Machine,
    n: usize,
    dim: usize,
    nq: usize,
    k: usize,
    m: usize,
    ef_construction: usize,
    quantize: bool,
    build_secs: f64,
    build_threads: usize,
    rss_per_vector: f64,
    accounted_per_vector: f64,
    ground_truth_secs: f64,
    kernel_ns: Vec<KernelTime>,
    sweep: Vec<Point>,
    throughput_threads: usize,
    throughput_ef: usize,
    throughput_qps: f64,
    filters: Vec<FilterRow>,
    mutate: Vec<MutateRow>,
}

type Truth = Vec<Vec<(f32, u32)>>;

fn bad(msg: impl Into<String>) -> Error {
    Error::invalid(msg)
}

fn io(what: &str, e: std::io::Error) -> Error {
    Error::io(what.to_owned(), e)
}

/// The `k` nearest of `ids` (or of everything) by squared Euclidean distance.
fn exact_topk(
    base: &Vectors,
    ids: Option<&[u32]>,
    q: &[f32],
    k: usize,
    kern: &Kernels,
) -> Vec<(f32, u32)> {
    let mut heap: BinaryHeap<(u32, u32)> = BinaryHeap::with_capacity(k + 1);
    let mut visit = |i: u32| {
        let d = (kern.l2)(q, base.get(i as usize));
        // Squared distances are never negative, so the bits order like the numbers.
        let key = (d.to_bits(), i);
        if heap.len() < k {
            heap.push(key);
        } else if heap.peek().is_some_and(|&top| key < top) {
            heap.pop();
            heap.push(key);
        }
    };
    match ids {
        Some(ids) => ids.iter().for_each(|&i| visit(i)),
        None => (0..base.len() as u32).for_each(&mut visit),
    }
    let mut v: Vec<(f32, u32)> = heap
        .into_iter()
        .map(|(b, i)| (f32::from_bits(b), i))
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    v
}

fn ground_truth(
    base: &Vectors,
    queries: &Vectors,
    ids: Option<&[u32]>,
    k: usize,
    threads: usize,
) -> Truth {
    let kern = Kernels::detect();
    let mut out: Truth = vec![Vec::new(); queries.len()];
    let per = queries.len().div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (c, slot) in out.chunks_mut(per).enumerate() {
            s.spawn(move || {
                for (j, o) in slot.iter_mut().enumerate() {
                    *o = exact_topk(base, ids, queries.get(c * per + j), k, kern);
                }
            });
        }
    });
    out
}

/// Fraction of the true `k` nearest that were returned. A result also counts when its distance
/// equals the k-th true distance, so ties between duplicate vectors cannot lower recall.
fn recall_of(hits: &[Hit], truth: &[(f32, u32)]) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let kth = truth[truth.len() - 1].0;
    let tol = kth * 1e-5 + 1e-6;
    let found = truth
        .iter()
        .filter(|(d, id)| {
            hits.iter().any(|h| {
                h.id == u64::from(*id) || (h.distance - *d).abs() <= tol && h.distance <= kth + tol
            })
        })
        .count();
    found as f64 / truth.len() as f64
}

fn mean_recall(all: &[Vec<Hit>], truth: &Truth) -> f64 {
    all.iter()
        .zip(truth)
        .map(|(h, t)| recall_of(h, t))
        .sum::<f64>()
        / all.len().max(1) as f64
}

fn rss_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| {
            s.split_whitespace()
                .nth(1)
                .and_then(|p| p.parse::<u64>().ok())
        })
        .map_or(0, |pages| pages * 4096)
}

fn machine(threads: usize) -> Machine {
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().to_owned())
        })
        .unwrap_or_else(|| "unknown".to_owned());
    let load = std::fs::read_to_string("/proc/loadavg")
        .map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
        .unwrap_or_default();
    Machine {
        cpu,
        threads,
        load_average: load,
        kernels: Kernels::detect().name.to_owned(),
    }
}

fn build(
    base: &Vectors,
    cfg: &Config,
    with_attrs: bool,
    threads: usize,
) -> Result<(Index<Builtin>, f64)> {
    let ix = Index::new(Builtin::new(MetricKind::L2), cfg.clone())?;
    let t = Instant::now();
    for start in (0..base.len()).step_by(5000) {
        let end = (start + 5000).min(base.len());
        let items: Vec<Upsert> = (start..end)
            .map(|i| Upsert {
                id: i as u64,
                vector: base.get(i).to_vec(),
                attrs: if with_attrs {
                    demo::attrs(i as u64)
                } else {
                    Vec::new()
                },
            })
            .collect();
        ix.upsert_many(&items, threads)?;
    }
    Ok((ix, t.elapsed().as_secs_f64()))
}

struct Pass {
    hits: Vec<Vec<Hit>>,
    micros: Vec<f64>,
    secs: f64,
    evals: f64,
}

fn run_queries(ix: &Index<Builtin>, queries: &Vectors, opts: &SearchOptions) -> Result<Pass> {
    let mut hits = Vec::with_capacity(queries.len());
    let mut micros = Vec::with_capacity(queries.len());
    let mut evals = 0usize;
    let all = Instant::now();
    for i in 0..queries.len() {
        let t = Instant::now();
        let (h, s) = ix.search(queries.get(i), opts)?;
        micros.push(t.elapsed().as_secs_f64() * 1e6);
        evals += s.evals;
        hits.push(h);
    }
    Ok(Pass {
        hits,
        micros,
        secs: all.elapsed().as_secs_f64(),
        evals: evals as f64 / queries.len().max(1) as f64,
    })
}

/// Nanoseconds per distance at this dimension, for each kernel set this CPU has.
fn kernel_times(dim: usize) -> Vec<KernelTime> {
    let mut rng = Rng(42);
    let f: Vec<f32> = (0..dim * 512)
        .map(|_| (rng.next() % 2000) as f32 / 10.0)
        .collect();
    let u: Vec<u8> = (0..dim * 512).map(|_| rng.next() as u8).collect();
    let mut sets = vec![Kernels::scalar()];
    sets.extend(Kernels::accelerated());
    let reps = 400_000usize;
    sets.into_iter()
        .map(|k| {
            let time = |mut one: Box<dyn FnMut(usize) -> f64>| {
                let t = Instant::now();
                let mut sink = 0.0;
                for i in 0..reps {
                    sink += one(i);
                }
                std::hint::black_box(sink);
                t.elapsed().as_secs_f64() * 1e9 / reps as f64
            };
            let (fa, fb) = (f.clone(), f.clone());
            let (ua, ub) = (u.clone(), u.clone());
            let (l2, dot) = (k.l2, k.dot);
            let (l2u, _) = (k.l2_u8, k.dot_u8);
            KernelTime {
                name: k.name.to_owned(),
                l2_ns: time(Box::new(move |i| {
                    f64::from(l2(
                        &fa[(i % 512) * dim..][..dim],
                        &fb[((i * 7 + 1) % 512) * dim..][..dim],
                    ))
                })),
                dot_ns: time(Box::new({
                    let (a, b) = (f.clone(), f.clone());
                    move |i| {
                        f64::from(dot(
                            &a[(i % 512) * dim..][..dim],
                            &b[((i * 7 + 1) % 512) * dim..][..dim],
                        ))
                    }
                })),
                l2_u8_ns: time(Box::new(move |i| {
                    f64::from(l2u(
                        &ua[(i % 512) * dim..][..dim],
                        &ub[((i * 7 + 1) % 512) * dim..][..dim],
                    ))
                })),
            }
        })
        .collect()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[(((sorted.len() - 1) as f64) * p).round() as usize]
}

/// Time `passes` runs of all queries and report the median throughput and pooled latencies.
fn measure(
    ix: &Index<Builtin>,
    queries: &Vectors,
    opts: &SearchOptions,
    truth: &Truth,
    passes: usize,
) -> Result<Point> {
    let _warm = run_queries(ix, queries, opts)?;
    let mut secs = Vec::new();
    let mut lat = Vec::new();
    let mut last = None;
    for _ in 0..passes {
        let p = run_queries(ix, queries, opts)?;
        secs.push(p.secs);
        lat.extend_from_slice(&p.micros);
        last = Some(p);
    }
    let last = last.ok_or_else(|| bad("no passes"))?;
    secs.sort_by(f64::total_cmp);
    lat.sort_by(f64::total_cmp);
    Ok(Point {
        ef: opts.ef,
        recall: mean_recall(&last.hits, truth),
        qps: queries.len() as f64 / secs[secs.len() / 2],
        p50_us: percentile(&lat, 0.5),
        p99_us: percentile(&lat, 0.99),
        evals: last.evals,
    })
}

fn throughput(
    ix: &Index<Builtin>,
    queries: &Vectors,
    opts: &SearchOptions,
    threads: usize,
) -> Result<f64> {
    let t = Instant::now();
    let failed = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                for _ in 0..3 {
                    for i in 0..queries.len() {
                        if ix.search(queries.get(i), opts).is_err() {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(bad("a search failed during the throughput run"));
    }
    Ok((threads * 3 * queries.len()) as f64 / t.elapsed().as_secs_f64())
}

fn opts(k: usize, ef: usize) -> SearchOptions {
    SearchOptions {
        k,
        ef,
        ..Default::default()
    }
}

/// Run the benchmark, or merge earlier results when `--report` is given.
///
/// # Errors
/// Fails if the data cannot be read or the index rejects it.
pub fn run(a: &Args, out: Style) -> Result<()> {
    if !a.report.is_empty() {
        return report(a, out);
    }
    let (Some(bp), Some(qp)) = (&a.base, &a.queries) else {
        return Err(bad(
            "give --base and --queries (.fvecs files), or --report with result files",
        ));
    };
    let quantize = match a.quantize.as_str() {
        "on" => true,
        "off" => false,
        other => return Err(bad(format!("--quantize must be on or off, got {other:?}"))),
    };
    let threads = a
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get()));
    let base = fvecs::read(bp, a.n).map_err(|e| io("reading the base vectors", e))?;
    let queries = fvecs::read(qp, a.nq).map_err(|e| io("reading the queries", e))?;
    if base.dim != queries.dim {
        return Err(bad(format!(
            "base has {} dimensions but the queries have {}",
            base.dim, queries.dim
        )));
    }
    let efs: Vec<usize> = a
        .ef_list
        .split(',')
        .map(|t| {
            t.trim()
                .parse()
                .map_err(|_| bad(format!("{t:?} in --ef-list is not a number")))
        })
        .collect::<Result<_>>()?;
    println!(
        "{}  {}",
        out.accent("altair bench"),
        out.dim(&format!(
            "{} vectors · {} dims · {} queries · k={} · walk on {}",
            style::count(base.len()),
            base.dim,
            queries.len(),
            a.k,
            if quantize {
                "8-bit codes + exact rescore"
            } else {
                "full vectors"
            }
        ))
    );
    println!("{}", out.rule(78));

    let t = Instant::now();
    let truth = ground_truth(&base, &queries, None, a.k, threads);
    let gt_secs = t.elapsed().as_secs_f64();
    println!("exact answers by brute force: {gt_secs:.1} s on {threads} threads");

    let mut cfg = Config::new(base.dim);
    cfg.m = a.m;
    cfg.ef_construction = a.ef_construction;
    cfg.quantize = quantize;
    let rss0 = rss_bytes();
    let (ix, build_secs) = build(&base, &cfg, false, threads)?;
    let rss1 = rss_bytes();
    let stats = ix.stats();
    let rss_per = (rss1.saturating_sub(rss0)) as f64 / base.len().max(1) as f64;
    let acc_per = stats.memory_bytes as f64 / base.len().max(1) as f64;
    println!(
        "built in {build_secs:.1} s on {threads} threads · {rss_per:.0} B per vector resident ({acc_per:.0} B accounted) · {} layers",
        stats.layers
    );
    println!("{}", out.rule(78));
    println!(
        "{:>6} {:>9} {:>10} {:>10} {:>10} {:>10}",
        "ef", "recall", "qps", "p50 µs", "p99 µs", "evals"
    );
    let mut sweep = Vec::new();
    for &ef in &efs {
        let p = measure(&ix, &queries, &opts(a.k, ef), &truth, 3)?;
        println!(
            "{:>6} {:>9.4} {:>10.0} {:>10.0} {:>10.0} {:>10.0}",
            p.ef, p.recall, p.qps, p.p50_us, p.p99_us, p.evals
        );
        sweep.push(p);
    }
    let tef = *efs.iter().find(|&&e| e >= 64).or(efs.last()).unwrap_or(&64);
    let tq = throughput(&ix, &queries, &opts(a.k, tef), threads)?;
    println!(
        "{}",
        out.dim(&format!(
            "throughput at ef={tef}: {} queries per second on {threads} threads",
            style::count(tq as usize)
        ))
    );

    let mut run = Run {
        label: a
            .label
            .clone()
            .unwrap_or_else(|| if quantize { "quantized" } else { "full" }.to_owned()),
        machine: machine(threads),
        n: base.len(),
        dim: base.dim,
        nq: queries.len(),
        k: a.k,
        m: a.m,
        ef_construction: a.ef_construction,
        quantize,
        build_secs,
        build_threads: threads,
        rss_per_vector: rss_per,
        accounted_per_vector: acc_per,
        ground_truth_secs: gt_secs,
        kernel_ns: kernel_times(base.dim),
        sweep,
        throughput_threads: threads,
        throughput_ef: tef,
        throughput_qps: tq,
        filters: Vec::new(),
        mutate: Vec::new(),
    };
    drop(ix);
    if a.filters || a.mutate {
        let (ix, secs) = build(&base, &cfg, true, threads)?;
        println!(
            "{}",
            out.dim(&format!(
                "rebuilt with four integer attributes per vector in {secs:.1} s"
            ))
        );
        if a.filters {
            run.filters = filter_stage(&ix, &base, &queries, a.k, threads, out)?;
        }
        if a.mutate {
            run.mutate = mutate_stage(&ix, &base, &queries, a.k, threads, out)?;
        }
    }
    if let Some(p) = &a.out {
        let json = serde_json::to_vec_pretty(&run).map_err(|e| bad(e.to_string()))?;
        std::fs::write(p, json).map_err(|e| io("writing the results", e))?;
    }
    Ok(())
}

fn filter_stage(
    ix: &Index<Builtin>,
    base: &Vectors,
    queries: &Vectors,
    k: usize,
    threads: usize,
    out: Style,
) -> Result<Vec<FilterRow>> {
    println!("{}", out.rule(78));
    println!(
        "filters, ef=64: the exact answer is the brute-force nearest among the items that match"
    );
    println!(
        "{:>7} {:>8} {:>16} {:>9} {:>9} {:>11} {:>9} {:>10}",
        "share", "matches", "auto chose", "recall", "qps", "walk-only", "walk qps", "scan qps"
    );
    let mut rows = Vec::new();
    for (field, share) in demo::SELECTIVITIES {
        let ids: Vec<u32> = (0..base.len() as u32)
            .filter(|&i| {
                demo::attrs(u64::from(i))
                    .iter()
                    .any(|(n, v)| n == field && *v == Scalar::Int(0))
            })
            .collect();
        let truth = ground_truth(base, queries, Some(&ids), k, threads);
        let filter = Filter::from_json(&serde_json::json!({ field: 0 }))?;
        let with = |strategy| SearchOptions {
            k,
            ef: 64,
            filter: Some(filter.clone()),
            strategy,
            full_precision: false,
        };
        let auto = measure(ix, queries, &with(Strategy::Auto), &truth, 3)?;
        let method = ix.search(queries.get(0), &with(Strategy::Auto))?.1;
        let walk = measure(ix, queries, &with(Strategy::Walk), &truth, 1)?;
        let scan = measure(ix, queries, &with(Strategy::Scan), &truth, 1)?;
        let name = format!("{:.1}%", share * 100.0);
        println!(
            "{name:>7} {:>8} {:>16} {:>9.4} {:>9.0} {:>11.4} {:>9.0} {:>10.0}",
            style::count(ids.len()),
            method.method.as_str(),
            auto.recall,
            auto.qps,
            walk.recall,
            walk.qps,
            scan.qps
        );
        rows.push(FilterRow {
            field: field.to_owned(),
            share,
            matches: ids.len(),
            auto_method: method.method.as_str().to_owned(),
            auto_recall: auto.recall,
            auto_qps: auto.qps,
            walk_recall: walk.recall,
            walk_qps: walk.qps,
            scan_qps: scan.qps,
        });
    }
    Ok(rows)
}

fn mutate_stage(
    ix: &Index<Builtin>,
    base: &Vectors,
    queries: &Vectors,
    k: usize,
    threads: usize,
    out: Style,
) -> Result<Vec<MutateRow>> {
    println!("{}", out.rule(78));
    println!("deleting 40% of the items and replacing the vector of 30% of the rest, ef=64");
    let n = base.len();
    let mut rng = Rng(0x5eed);
    let mut current: Vec<Option<Vec<f32>>> = (0..n).map(|i| Some(base.get(i).to_vec())).collect();
    for (i, slot) in current.iter_mut().enumerate() {
        match rng.next() % 100 {
            0..=39 => {
                *slot = None;
                ix.delete(i as u64);
            }
            40..=60 => {
                // About 30% of the 60% that remain: a different vector plus noise.
                let src = base.get((rng.next() % n as u64) as usize);
                let v: Vec<f32> = src
                    .iter()
                    .map(|x| x + (rng.next() % 2001) as f32 / 1000.0 - 1.0)
                    .collect();
                *slot = Some(v);
            }
            _ => {}
        }
    }
    let updates: Vec<Upsert> = current
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            let v = v.as_ref()?;
            (v.as_slice() != base.get(i)).then(|| Upsert {
                id: i as u64,
                vector: v.clone(),
                attrs: demo::attrs(i as u64),
            })
        })
        .collect();
    for chunk in updates.chunks(5000) {
        ix.upsert_many(chunk, threads)?;
    }
    let live: Vec<usize> = (0..n).filter(|&i| current[i].is_some()).collect();
    let flat = Vectors {
        dim: base.dim,
        data: live
            .iter()
            .flat_map(|&i| current[i].clone().unwrap_or_default())
            .collect(),
    };
    let mut truth = ground_truth(&flat, queries, None, k, threads);
    // Translate positions in the survivor set back to ids.
    for t in &mut truth {
        for e in t.iter_mut() {
            e.1 = live[e.1 as usize] as u32;
        }
    }
    let mut rows = Vec::new();
    let mut stage = |name: &str, ix: &Index<Builtin>| -> Result<()> {
        let s = ix.stats();
        let p = measure(ix, queries, &opts(k, 64), &truth, 3)?;
        println!(
            "{name:<22} {:>8} live {:>8} deleted  recall {:.4}  {:>7.0} qps",
            style::count(s.live),
            style::count(s.deleted),
            p.recall,
            p.qps
        );
        rows.push(MutateRow {
            stage: name.to_owned(),
            live: s.live,
            deleted: s.deleted,
            recall: p.recall,
            qps: p.qps,
        });
        Ok(())
    };
    stage("before compaction", ix)?;
    let t = Instant::now();
    ix.compact(threads)?;
    println!(
        "{}",
        out.dim(&format!("compacted in {:.1} s", t.elapsed().as_secs_f64()))
    );
    stage("after compaction", ix)?;
    Ok(rows)
}

/// A tiny generator for the benchmark's own choices.
pub(crate) struct Rng(pub u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn report(a: &Args, out: Style) -> Result<()> {
    let mut runs: Vec<Run> = Vec::new();
    for p in &a.report {
        let raw = std::fs::read(p).map_err(|e| io(&format!("reading {}", p.display()), e))?;
        runs.push(serde_json::from_slice(&raw).map_err(|e| bad(format!("{}: {e}", p.display())))?);
    }
    let Some(first) = runs.first() else {
        return Err(bad("no result files"));
    };
    println!(
        "Machine: {} · {} threads · load average {} · kernels {}",
        first.machine.cpu, first.machine.threads, first.machine.load_average, first.machine.kernels
    );
    println!(
        "Data: {} vectors, {} dimensions, {} queries, k={}, m={}, ef_construction={}\n",
        style::count(first.n),
        first.dim,
        first.nq,
        first.k,
        first.m,
        first.ef_construction
    );
    println!(
        "| walk on | build | resident per vector | recall | ef | queries/s (1 thread) | p50 | p99 |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for r in &runs {
        let name = match (r.machine.kernels.as_str(), r.quantize) {
            ("scalar", _) => "8-bit codes, scalar kernels",
            (_, true) => "8-bit codes, exact rescore",
            (_, false) => "full vectors",
        };
        if r.machine.kernels == "scalar" {
            // A short sweep: list its points instead of picking recall targets.
            for p in &r.sweep {
                println!(
                    "| {name} | {:.1} s ({} threads) | {:.0} B | {:.3} | {} | {} | {:.0} µs | {:.0} µs |",
                    r.build_secs,
                    r.build_threads,
                    r.rss_per_vector,
                    p.recall,
                    p.ef,
                    style::count(p.qps as usize),
                    p.p50_us,
                    p.p99_us
                );
            }
            continue;
        }
        for target in [0.90, 0.95, 0.99] {
            match r.sweep.iter().find(|p| p.recall >= target) {
                Some(p) => println!(
                    "| {name} | {:.1} s ({} threads) | {:.0} B | ≥ {target:.2} ({:.3}) | {} | {} | {:.0} µs | {:.0} µs |",
                    r.build_secs,
                    r.build_threads,
                    r.rss_per_vector,
                    p.recall,
                    p.ef,
                    style::count(p.qps as usize),
                    p.p50_us,
                    p.p99_us
                ),
                None => println!(
                    "| {name} | {:.1} s | {:.0} B | ≥ {target:.2} | not reached | | | |",
                    r.build_secs, r.rss_per_vector
                ),
            }
        }
    }
    println!();
    if let Some(r) = runs.iter().find(|r| !r.kernel_ns.is_empty()) {
        println!(
            "| distance kernel, {} dimensions | l2 f32 | dot f32 | l2 on u8 codes |",
            r.dim
        );
        println!("|---|---|---|---|");
        for k in &r.kernel_ns {
            println!(
                "| {} | {:.1} ns | {:.1} ns | {:.1} ns |",
                k.name, k.l2_ns, k.dot_ns, k.l2_u8_ns
            );
        }
        println!();
    }
    for r in &runs {
        println!(
            "Throughput, {} ({} threads, ef={}): {} queries/s",
            match (r.machine.kernels.as_str(), r.quantize) {
                ("scalar", _) => "scalar kernels",
                (_, true) => "8-bit codes",
                (_, false) => "full vectors",
            },
            r.throughput_threads,
            r.throughput_ef,
            style::count(r.throughput_qps as usize)
        );
    }
    for r in runs.iter().filter(|r| !r.filters.is_empty()) {
        println!(
            "\n| share matching | items | auto chose | recall (auto) | queries/s (auto) | recall (walk only) | queries/s (walk only) | queries/s (scan) |"
        );
        println!("|---|---|---|---|---|---|---|---|");
        for f in &r.filters {
            println!(
                "| {:.1}% | {} | {} | {:.4} | {} | {:.4} | {} | {} |",
                f.share * 100.0,
                style::count(f.matches),
                f.auto_method,
                f.auto_recall,
                style::count(f.auto_qps as usize),
                f.walk_recall,
                style::count(f.walk_qps as usize),
                style::count(f.scan_qps as usize)
            );
        }
    }
    for r in runs.iter().filter(|r| !r.mutate.is_empty()) {
        println!(
            "\n| after deleting 40% and updating 30% of the rest | live | deleted | recall@{} (ef=64) | queries/s |",
            r.k
        );
        println!("|---|---|---|---|---|");
        for m in &r.mutate {
            println!(
                "| {} | {} | {} | {:.4} | {} |",
                m.stage,
                style::count(m.live),
                style::count(m.deleted),
                m.recall,
                style::count(m.qps as usize)
            );
        }
    }
    if let Some(path) = &a.svg {
        let series: Vec<svg::Series> = runs
            .iter()
            .filter(|r| r.machine.kernels != "scalar")
            .map(|r| svg::Series {
                name: if r.quantize {
                    "walk on 8-bit codes, exact rescore".to_owned()
                } else {
                    "walk on full f32 vectors".to_owned()
                },
                accent: r.quantize,
                points: r.sweep.iter().map(|p| (p.recall, p.qps)).collect(),
            })
            .collect();
        let sub = format!(
            "{} · {} vectors, {} dims · {} queries · ef from {} to {}",
            short_cpu(&first.machine.cpu),
            style::count(first.n),
            first.dim,
            first.nq,
            first.sweep.first().map_or(0, |p| p.ef),
            first.sweep.last().map_or(0, |p| p.ef)
        );
        let s = svg::recall_qps("recall against speed", &sub, &series);
        std::fs::write(path, s).map_err(|e| io("writing the chart", e))?;
        eprintln!("{}", out.dim(&format!("wrote {}", path.display())));
    }
    Ok(())
}

pub(crate) fn short_cpu(s: &str) -> String {
    s.replace("(R)", "")
        .replace("(TM)", "")
        .replace("  ", " ")
        .trim()
        .to_owned()
}
