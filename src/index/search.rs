//! The graph walk and the exact scan.

use super::Strategy;
use super::graph::Graph;
use super::heap::{Scratch, key, unkey, with_scratch};
use super::trace::Tracer;
use crate::filter::Filter;
use crate::metric::{Metric, QuantForm};
use crate::quant::Quantizer;
use crate::simd::Kernels;
use roaring::RoaringBitmap;
use std::borrow::Cow;
use std::cmp::Reverse;

/// Scores a node against the query. Smaller is closer.
pub(crate) trait Scorer {
    fn score(&self, g: &Graph, id: u32) -> f32;
}

/// Full-precision scores through the metric.
pub(crate) struct ExactScorer<'a, M: Metric> {
    pub q: &'a [f32],
    pub metric: &'a M,
}

impl<M: Metric> Scorer for ExactScorer<'_, M> {
    #[inline]
    fn score(&self, g: &Graph, id: u32) -> f32 {
        self.metric.distance(self.q, g.vector(id))
    }
}

/// 8-bit scores. Only ordering matters; exact distances come later.
pub(crate) struct CodeScorer<'a> {
    pub quant: Quantizer,
    pub form: QuantForm,
    pub kernels: &'static Kernels,
    pub codes: &'a [u8],
    pub sum: u32,
}

impl Scorer for CodeScorer<'_> {
    #[inline]
    fn score(&self, g: &Graph, id: u32) -> f32 {
        self.quant.score(
            self.form,
            self.kernels,
            (self.codes, self.sum),
            (g.code(id), g.code_sums[id as usize]),
        )
    }
}

/// Decides which nodes may appear in the results.
pub(crate) trait Accept {
    fn ok(&self, id: u32) -> bool;
}

/// Every node that is not deleted.
pub(crate) struct Live<'a>(pub &'a Graph);

impl Accept for Live<'_> {
    #[inline]
    fn ok(&self, id: u32) -> bool {
        !self.0.is_deleted(id)
    }
}

/// Nodes in a set that holds only live nodes.
pub(crate) struct InSet<'a>(pub &'a RoaringBitmap);

impl Accept for InSet<'_> {
    #[inline]
    fn ok(&self, id: u32) -> bool {
        self.0.contains(id)
    }
}

/// The walk used more distance evaluations than it was allowed.
pub(crate) struct OverBudget;

/// What a search did, for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchStats {
    /// The method that produced the answer.
    pub method: Method,
    /// Distance evaluations made.
    pub evals: usize,
    /// Live nodes matching the filter, when there was one.
    pub matches: Option<usize>,
    /// Whether the walk gave up and an exact scan answered instead.
    pub fell_back: bool,
}

/// How a search was answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Graph walk on full vectors.
    Walk,
    /// Graph walk on 8-bit codes, then exact rescoring.
    QuantizedWalk,
    /// Exact scan of every candidate.
    Scan,
}

impl Method {
    /// Short name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Method::Walk => "walk",
            Method::QuantizedWalk => "walk+rescore",
            Method::Scan => "scan",
        }
    }
}

/// Parameters of one search, after validation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Request<'a> {
    pub k: usize,
    pub ef: usize,
    pub filter: Option<&'a Filter>,
    pub strategy: Strategy,
    pub use_codes: bool,
}

impl Graph {
    /// Move greedily towards the query on one layer.
    pub(crate) fn greedy_step<S: Scorer, T: Tracer>(
        &self,
        scorer: &S,
        layer: u8,
        mut cur: (f32, u32),
        evals: &mut usize,
        tr: &mut T,
    ) -> (f32, u32) {
        tr.enter(layer, cur.1, cur.0);
        loop {
            let mut moved = false;
            tr.expand(layer, cur.1, cur.0);
            let from = cur.1;
            for &n in self.neighbors(from, layer) {
                let d = scorer.score(self, n);
                *evals += 1;
                let better = d < cur.0;
                tr.touch(layer, from, n, d, better);
                if better {
                    cur = (d, n);
                    moved = true;
                }
            }
            if !moved {
                return cur;
            }
        }
    }

    /// Best-first search of one layer. Every node is used to navigate, but
    /// only nodes the `accept` rule allows enter the result, so a filter
    /// steers the walk instead of trimming its output.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_layer<S: Scorer, A: Accept, T: Tracer>(
        &self,
        sc: &mut Scratch,
        scorer: &S,
        entries: &[(f32, u32)],
        ef: usize,
        layer: u8,
        accept: &A,
        budget: usize,
        evals: &mut usize,
        tr: &mut T,
    ) -> Result<Vec<(f32, u32)>, OverBudget> {
        sc.visited.reset(self.len());
        sc.frontier.clear();
        sc.best.clear();
        for &(d, id) in entries {
            if sc.visited.seen(id) {
                continue;
            }
            tr.enter(layer, id, d);
            sc.frontier.push(Reverse(key(d, id)));
            if accept.ok(id) {
                sc.best.push(key(d, id));
                if sc.best.len() > ef {
                    sc.best.pop();
                }
            }
        }
        let start = *evals;
        while let Some(Reverse(top)) = sc.frontier.pop() {
            let (cd, cid) = unkey(top);
            if sc.best.len() >= ef && sc.best.peek().is_some_and(|&w| cd > unkey(w).0) {
                break;
            }
            tr.expand(layer, cid, cd);
            for &n in self.neighbors(cid, layer) {
                if sc.visited.seen(n) {
                    continue;
                }
                let d = scorer.score(self, n);
                *evals += 1;
                let room = sc.best.len() < ef || sc.best.peek().is_some_and(|&w| d < unkey(w).0);
                tr.touch(layer, cid, n, d, room);
                if room {
                    sc.frontier.push(Reverse(key(d, n)));
                    if accept.ok(n) {
                        sc.best.push(key(d, n));
                        if sc.best.len() > ef {
                            sc.best.pop();
                        }
                    }
                }
            }
            if *evals - start > budget {
                return Err(OverBudget);
            }
        }
        let mut out: Vec<u64> = sc.best.iter().copied().collect();
        out.sort_unstable();
        Ok(out.into_iter().map(unkey).collect())
    }

    /// Exact search over `ids`, using full vectors.
    fn scan<M: Metric>(
        &self,
        metric: &M,
        q: &[f32],
        k: usize,
        ids: impl Iterator<Item = u32>,
        evals: &mut usize,
    ) -> Vec<(f32, u32)> {
        let mut best: std::collections::BinaryHeap<u64> =
            std::collections::BinaryHeap::with_capacity(k + 1);
        for id in ids {
            let d = metric.distance(q, self.vector(id));
            *evals += 1;
            if best.len() < k {
                best.push(key(d, id));
            } else if best.peek().is_some_and(|&w| key(d, id) < w) {
                best.pop();
                best.push(key(d, id));
            }
        }
        let mut out: Vec<u64> = best.into_vec();
        out.sort_unstable();
        out.into_iter().map(unkey).collect()
    }

    /// Answer a query. `q` must already be prepared by the metric.
    pub(crate) fn search<M: Metric, T: Tracer>(
        &self,
        metric: &M,
        q: &[f32],
        req: &Request<'_>,
        tr: &mut T,
    ) -> (Vec<(f32, u32)>, SearchStats) {
        let mut stats = SearchStats {
            method: Method::Scan,
            evals: 0,
            matches: None,
            fell_back: false,
        };
        let live = self.live_len();
        let Some(entry) = self.entry.filter(|_| live > 0) else {
            return (Vec::new(), stats);
        };
        let allowed: Option<Cow<'_, RoaringBitmap>> =
            req.filter.map(|f| self.postings.eval(&self.interner, f));
        if let Some(set) = &allowed {
            stats.matches = Some(set.len() as usize);
            if set.is_empty() {
                return (Vec::new(), stats);
            }
        }
        let ef = req.ef.max(req.k);
        let count = allowed.as_ref().map_or(live, |s| s.len() as usize);
        let walk_cost = ef * self.m0;
        let scan_it = match req.strategy {
            Strategy::Scan => true,
            Strategy::Walk => false,
            Strategy::Auto => {
                // A filtered walk needs about `walk_cost * live / count` evaluations; a scan needs `count`.
                // Scanning reads memory in order, so it is allowed to cost more evaluations than the walk.
                req.filter.is_some()
                    && (count as f64) <= 2.0 * ((walk_cost as f64) * (live as f64)).sqrt()
            }
        };
        let run_scan = |evals: &mut usize| match &allowed {
            Some(set) => self.scan(metric, q, req.k, set.iter(), evals),
            None => self.scan(metric, q, req.k, self.postings.live().iter(), evals),
        };
        if scan_it {
            let hits = run_scan(&mut stats.evals);
            return (hits, stats);
        }
        let budget = match (req.strategy, req.filter.is_some()) {
            (Strategy::Auto, true) => {
                let est = 8.0 * walk_cost as f64 * live as f64 / count as f64;
                (est.min(2.0 * count as f64) as usize).max(4 * walk_cost)
            }
            _ => usize::MAX,
        };
        let form = metric.quantized().filter(|_| req.use_codes);
        let (coded, walked) = with_scratch(|sc| match (form, self.quant) {
            (Some(form), Some(quant)) => {
                let enc = quant.encode(q);
                let scorer = CodeScorer {
                    quant,
                    form,
                    kernels: Kernels::detect(),
                    codes: &enc.codes,
                    sum: enc.sum,
                };
                let r = self.walk(
                    sc,
                    &scorer,
                    entry,
                    ef,
                    allowed.as_deref(),
                    budget,
                    &mut stats.evals,
                    tr,
                );
                (true, r)
            }
            _ => {
                let scorer = ExactScorer { q, metric };
                let r = self.walk(
                    sc,
                    &scorer,
                    entry,
                    ef,
                    allowed.as_deref(),
                    budget,
                    &mut stats.evals,
                    tr,
                );
                (false, r)
            }
        });
        let Ok(mut hits) = walked else {
            stats.fell_back = true;
            let hits = run_scan(&mut stats.evals);
            return (hits, stats);
        };
        if coded {
            stats.method = Method::QuantizedWalk;
            for h in &mut hits {
                let exact = metric.distance(q, self.vector(h.1));
                tr.rescore(h.1, h.0, exact);
                h.0 = exact;
            }
            hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        } else {
            stats.method = Method::Walk;
        }
        hits.truncate(req.k);
        (hits, stats)
    }

    /// Descend from the entry point through the upper layers, then search layer 0.
    #[allow(clippy::too_many_arguments)]
    fn walk<S: Scorer, T: Tracer>(
        &self,
        sc: &mut Scratch,
        scorer: &S,
        entry: u32,
        ef: usize,
        allowed: Option<&RoaringBitmap>,
        budget: usize,
        evals: &mut usize,
        tr: &mut T,
    ) -> Result<Vec<(f32, u32)>, OverBudget> {
        let mut cur = (scorer.score(self, entry), entry);
        *evals += 1;
        for layer in (1..=self.top).rev() {
            cur = self.greedy_step(scorer, layer, cur, evals, tr);
        }
        match allowed {
            Some(set) => {
                self.search_layer(sc, scorer, &[cur], ef, 0, &InSet(set), budget, evals, tr)
            }
            None => self.search_layer(sc, scorer, &[cur], ef, 0, &Live(self), budget, evals, tr),
        }
    }
}
