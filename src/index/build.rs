//! Inserting a node: find neighbours (read-only), then link it in (exclusive).

use super::graph::{Graph, select_by};
use super::heap::with_scratch;
use super::search::{ExactScorer, Live, Scorer};
use super::trace::NoTrace;
use crate::attrs::Attrs;
use crate::metric::Metric;

/// Most recent nodes considered when a plan turns out to be stale.
const MAX_LATE: usize = 1024;

/// Marks a neighbour in a [`Plan`] that is another member of the same group insert, by its
/// position in the group, rather than a node already in the graph.
pub(crate) const PEER: u32 = 1 << 31;

/// An earlier member of a group insert, as later members see it while planning.
#[derive(Clone, Copy)]
pub(crate) struct Peer<'a> {
    pub vector: &'a [f32],
    pub level: u8,
}

/// Neighbours chosen for a node that is about to be inserted.
#[derive(Debug)]
pub(crate) struct Plan {
    /// Graph generation the plan was made against.
    pub epoch: u64,
    /// Nodes the graph held when the plan was made. Later ones are unknown to the plan.
    pub seen: usize,
    /// Level of the new node.
    pub level: u8,
    /// Chosen neighbours for each layer from 0 to `level`: node numbers, or `PEER | position`
    /// for an earlier member of the group (empty where the graph had no node).
    pub links: Vec<Vec<u32>>,
}

impl Graph {
    /// Search the current graph for the neighbours of a new vector. Takes `&self`,
    /// so many plans can be made at once and searches are not blocked.
    ///
    /// `peers` are the earlier members of the group this vector is inserted with. They are not
    /// in the graph yet, but they compete for a place among the neighbours exactly as stored nodes
    /// do, so a group ends up linked as a one-by-one insertion would link it.
    pub(crate) fn plan_insert<M: Metric>(
        &self,
        metric: &M,
        v: &[f32],
        level: u8,
        epoch: u64,
        peers: &[Peer<'_>],
    ) -> Plan {
        let layers = usize::from(level) + 1;
        let mut found: Vec<Vec<(f32, u32)>> = vec![Vec::new(); layers];
        if let Some(entry) = self.entry {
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
                    let got = self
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
                    if got.is_empty() {
                        continue;
                    }
                    entries.clone_from(&got);
                    found[usize::from(layer)] = got;
                }
            });
        }
        let mut links = vec![Vec::new(); layers];
        for (layer, mut cands) in found.into_iter().enumerate() {
            let before = cands.len();
            cands.extend(
                peers
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| usize::from(p.level) >= layer)
                    .map(|(i, p)| (metric.distance(v, p.vector), PEER | i as u32)),
            );
            if cands.len() > before {
                cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            }
            select_by(metric, &cands, self.cfg.m, &mut links[layer], |n| {
                if n & PEER == 0 {
                    self.vector(n)
                } else {
                    peers[(n & !PEER) as usize].vector
                }
            });
        }
        Plan {
            epoch,
            seen: self.len(),
            level,
            links,
        }
    }

    /// Add the node and its links. Needs exclusive access, and is short: no searching happens here
    /// except the distance checks that keep neighbour lists within capacity.
    ///
    /// `peers` are the node numbers of the earlier members of the group, in order, which the plan
    /// refers to by position.
    pub(crate) fn commit_insert<M: Metric>(
        &mut self,
        metric: &M,
        ext: u64,
        v: &[f32],
        attrs: &Attrs,
        plan: &Plan,
        peers: &[u32],
    ) -> u32 {
        // Nodes other writers added after the plan was made, which it could not have chosen.
        let late: Vec<(f32, u32)> = (plan.seen.max(self.len().saturating_sub(MAX_LATE))
            ..self.len())
            .map(|n| n as u32)
            .filter(|&n| !self.is_deleted(n) && !peers.contains(&n))
            .map(|n| (metric.distance(v, self.vector(n)), n))
            .collect();
        let id = self.push_node(ext, v, attrs, plan.level);
        for layer in 0..=plan.level {
            let mut chosen: Vec<u32> = plan.links[usize::from(layer)]
                .iter()
                .map(|&n| {
                    if n & PEER == 0 {
                        n
                    } else {
                        peers[(n & !PEER) as usize]
                    }
                })
                .filter(|&n| {
                    n != id && (n as usize) < id as usize && self.levels[n as usize] >= layer
                })
                .collect();
            self.admit_late(metric, v, layer, &late, &mut chosen);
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

    /// Let nodes added since the plan was made compete for a place among `chosen`: only those that
    /// would have made the list are weighed, and then the usual selection rule decides.
    fn admit_late<M: Metric>(
        &self,
        metric: &M,
        v: &[f32],
        layer: u8,
        late: &[(f32, u32)],
        chosen: &mut Vec<u32>,
    ) {
        if late.is_empty() {
            return;
        }
        let m = self.cfg.m;
        let mut cands: Vec<(f32, u32)> = chosen
            .iter()
            .map(|&n| (metric.distance(v, self.vector(n)), n))
            .collect();
        let bar = if cands.len() < m {
            f32::INFINITY
        } else {
            cands.iter().map(|c| c.0).fold(f32::MIN, f32::max)
        };
        let before = cands.len();
        cands.extend(
            late.iter()
                .filter(|&&(d, n)| d < bar && self.levels[n as usize] >= layer)
                .copied(),
        );
        if cands.len() > before {
            cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            self.select(metric, &cands, m, chosen);
        }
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
