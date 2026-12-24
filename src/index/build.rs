//! Inserting a node: find neighbours (read-only), then link it in (exclusive).

use super::graph::Graph;
use super::heap::with_scratch;
use super::search::{ExactScorer, Live, Scorer};
use super::trace::NoTrace;
use crate::attrs::Attrs;
use crate::metric::Metric;

/// Neighbours chosen for a node that is about to be inserted.
#[derive(Debug)]
pub(crate) struct Plan {
    /// Graph generation the plan was made against.
    pub epoch: u64,
    /// Level of the new node.
    pub level: u8,
    /// Chosen neighbours for each layer from 0 to `level` (empty where the graph had no node).
    pub links: Vec<Vec<u32>>,
}

impl Graph {
    /// Search the current graph for the neighbours of a new vector. Takes `&self`,
    /// so many plans can be made at once and searches are not blocked.
    pub(crate) fn plan_insert<M: Metric>(
        &self,
        metric: &M,
        v: &[f32],
        level: u8,
        epoch: u64,
    ) -> Plan {
        let mut links = vec![Vec::new(); usize::from(level) + 1];
        let Some(entry) = self.entry else {
            return Plan {
                epoch,
                level,
                links,
            };
        };
        let scorer = ExactScorer { q: v, metric };
        let mut evals = 0usize;
        let mut cur = (scorer.score(self, entry), entry);
        let mut tr = NoTrace;
        for layer in ((level + 1)..=self.top).rev() {
            cur = self.greedy_step(&scorer, layer, cur, &mut evals, &mut tr);
        }
        let mut entries = vec![cur];
        with_scratch(|sc| {
            for layer in (0..=level.min(self.top)).rev() {
                let found = self
                    .search_layer(
                        sc,
                        &scorer,
                        &entries,
                        self.cfg.ef_construction,
                        layer,
                        &Live(self),
                        usize::MAX,
                        &mut evals,
                        &mut tr,
                    )
                    .unwrap_or_default();
                if found.is_empty() {
                    continue;
                }
                self.select(metric, &found, self.cfg.m, &mut links[usize::from(layer)]);
                entries = found;
            }
        });
        Plan {
            epoch,
            level,
            links,
        }
    }

    /// Add the node and its links. Needs exclusive access, and is short: no searching happens here
    /// except the distance checks that keep neighbour lists within capacity.
    pub(crate) fn commit_insert<M: Metric>(
        &mut self,
        metric: &M,
        ext: u64,
        v: &[f32],
        attrs: &Attrs,
        plan: &Plan,
    ) -> u32 {
        let id = self.push_node(ext, v, attrs, plan.level);
        for layer in 0..=plan.level {
            let chosen: Vec<u32> = plan.links[usize::from(layer)]
                .iter()
                .copied()
                .filter(|&n| {
                    n != id && (n as usize) < id as usize && self.levels[n as usize] >= layer
                })
                .collect();
            self.set_neighbors(id, layer, &chosen);
            for &nb in &chosen {
                self.add_reverse(metric, nb, id, layer);
            }
        }
        // A node that found nobody (for example, when every other node is deleted) must still be reachable.
        if let Some(e) = self
            .entry
            .filter(|&e| e != id && self.neighbors(id, 0).is_empty())
        {
            self.set_neighbors(id, 0, &[e]);
            self.add_reverse(metric, e, id, 0);
        }
        if self.entry.is_none() || plan.level > self.top {
            self.entry = Some(id);
            self.top = plan.level;
        }
        id
    }

    /// Add `new` to the neighbour list of `nb`, pruning with the selection heuristic if the list is full.
    fn add_reverse<M: Metric>(&mut self, metric: &M, nb: u32, new: u32, layer: u8) {
        let cap = self.cap(layer);
        let cur = self.neighbors(nb, layer);
        if cur.contains(&new) {
            return;
        }
        if cur.len() < cap {
            let mut next = cur.to_vec();
            next.push(new);
            self.set_neighbors(nb, layer, &next);
            return;
        }
        let vnb = self.vector(nb);
        let mut cands: Vec<(f32, u32)> = cur
            .iter()
            .copied()
            .chain(std::iter::once(new))
            .map(|x| (metric.distance(vnb, self.vector(x)), x))
            .collect();
        cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut kept = Vec::with_capacity(cap);
        self.select(metric, &cands, cap, &mut kept);
        self.set_neighbors(nb, layer, &kept);
    }
}
