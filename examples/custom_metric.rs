//! Plugging a new distance into the index: Manhattan (L1) distance.
//!
//! Run with `cargo run --release --example custom_metric`.
//!
//! A metric needs a name and a distance function. Everything else has a default:
//! `prepare` leaves vectors alone, and `quantized` returns `None`, which makes the
//! graph walk use full vectors. A metric whose ordering matches squared L2 or the
//! negated inner product can return `Some(QuantForm::...)` to walk on 8-bit codes.

use altair::index::{Config, Index, SearchOptions};
use altair::metric::Metric;

/// Sum of absolute differences.
struct Manhattan;

impl Metric for Manhattan {
    fn name(&self) -> &str {
        "manhattan"
    }

    fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
    }
}

/// A small deterministic generator, so the example prints the same thing every time.
struct Lcg(u64);

impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn main() -> altair::Result<()> {
    let (dim, n, queries, k) = (16, 5000, 200, 10);
    let mut rng = Lcg(7);
    let data: Vec<Vec<f32>> = (0..n)
        .map(|_| (0..dim).map(|_| rng.next_f32()).collect())
        .collect();

    let index = Index::new(Manhattan, Config::new(dim))?;
    for (id, v) in data.iter().enumerate() {
        index.upsert(id as u64, v, &Vec::new())?;
    }

    let opts = SearchOptions {
        k,
        ef: 80,
        ..Default::default()
    };
    let mut found = 0;
    for _ in 0..queries {
        let q: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let (hits, stats) = index.search(&q, &opts)?;
        assert_eq!(
            stats.method.as_str(),
            "walk",
            "this metric walks on full vectors"
        );

        // The exact answer, by looking at everything.
        let mut all: Vec<(f32, u64)> = data
            .iter()
            .enumerate()
            .map(|(i, v)| (Manhattan.distance(&q, v), i as u64))
            .collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let truth: Vec<u64> = all.iter().take(k).map(|t| t.1).collect();
        found += hits.iter().filter(|h| truth.contains(&h.id)).count();
    }
    println!(
        "manhattan: recall@{k} = {:.3} over {queries} queries on {n} random {dim}-dimensional vectors",
        found as f64 / (queries * k) as f64
    );
    Ok(())
}
