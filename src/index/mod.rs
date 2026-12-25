//! The HNSW index.
//!
//! One [`Index`] owns a layered proximity graph behind a read-write lock.
//! Searches take the lock shared. An insert first searches for its
//! neighbours under the shared lock, then takes the lock exclusively just
//! long enough to append the node and rewrite the affected neighbour lists.

mod build;
mod graph;
mod heap;
mod persist;
mod search;
mod trace;
mod viz;

pub use search::{Method, SearchStats};
pub use trace::Event;
pub use viz::{Trace, TraceNode};

use crate::attrs::Attrs;
use crate::error::{Error, Result};
use crate::filter::Filter;
use crate::metric::{MAX_DIM, Metric, VectorError, validate_vector};
use crate::quant::Quantizer;
use graph::Graph;
use parking_lot::{Mutex, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};

/// Highest layer a node can be assigned to.
pub(crate) const MAX_LEVEL: u8 = 15;
/// Largest `max_nodes`; node numbers and arena offsets must fit in `u32`.
pub const MAX_NODES_LIMIT: usize = 50_000_000;

/// Fixed properties of an index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Components per vector.
    pub dim: usize,
    /// Links per node on upper layers; layer 0 allows twice as many.
    pub m: usize,
    /// Width of the candidate list while inserting.
    pub ef_construction: usize,
    /// Most nodes the index will hold, counting deleted ones until compaction.
    pub max_nodes: usize,
    /// Score the walk on 8-bit codes and rescore exactly.
    pub quantize: bool,
}

impl Config {
    /// Defaults for vectors of dimension `dim`.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            m: 16,
            ef_construction: 128,
            max_nodes: 10_000_000,
            quantize: true,
        }
    }

    /// Check the values against the supported ranges.
    ///
    /// # Errors
    /// Returns [`Error::Invalid`] naming the first value out of range.
    pub fn validate(&self) -> Result<()> {
        let check = |name: &str, v: usize, lo: usize, hi: usize| {
            if (lo..=hi).contains(&v) {
                Ok(())
            } else {
                Err(Error::invalid(format!(
                    "{name} must be between {lo} and {hi}, got {v}"
                )))
            }
        };
        check("dim", self.dim, 1, MAX_DIM)?;
        check("m", self.m, 4, 64)?;
        check("ef_construction", self.ef_construction, self.m, 2000)?;
        check("max_nodes", self.max_nodes, 1, MAX_NODES_LIMIT)
    }
}

/// How a filtered search is carried out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Strategy {
    /// Choose from the number of matches: scan when few match, walk otherwise.
    #[default]
    Auto,
    /// Always walk the graph, however few items match.
    Walk,
    /// Always scan every candidate exactly.
    Scan,
}

impl Strategy {
    /// Parse the name used in the API.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Strategy::Auto),
            "walk" => Some(Strategy::Walk),
            "scan" => Some(Strategy::Scan),
            _ => None,
        }
    }
}

/// Options of one search.
#[derive(Debug, Clone)]
pub struct SearchOptions {
    /// Results wanted.
    pub k: usize,
    /// Width of the candidate list during the walk; larger is slower and more accurate.
    pub ef: usize,
    /// Only items matching this filter may be returned.
    pub filter: Option<Filter>,
    /// Walk or scan.
    pub strategy: Strategy,
    /// Walk on full vectors even if the index holds 8-bit codes.
    pub full_precision: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            k: 10,
            ef: 64,
            filter: None,
            strategy: Strategy::Auto,
            full_precision: false,
        }
    }
}

/// One search result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Id given at insert.
    pub id: u64,
    /// Distance from the query under the index's metric.
    pub distance: f32,
}

/// A vector to insert.
#[derive(Debug, Clone)]
pub struct Upsert {
    /// Id; an existing item with this id is replaced.
    pub id: u64,
    /// The vector.
    pub vector: Vec<f32>,
    /// Metadata.
    pub attrs: Attrs,
}

/// Counts and sizes of an index.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexStats {
    /// Items that can be found.
    pub live: usize,
    /// Nodes that are deleted but still occupy space.
    pub deleted: usize,
    /// Layers in the graph.
    pub layers: usize,
    /// Whether the 8-bit codes are in use yet.
    pub quantized: bool,
    /// Estimated bytes of heap in use.
    pub memory_bytes: usize,
}

/// An HNSW index over vectors, safe to share between threads.
#[derive(Debug)]
pub struct Index<M: Metric> {
    metric: M,
    cfg: Config,
    graph: RwLock<Graph>,
    epoch: AtomicU64,
    level_counter: AtomicU64,
    /// Held shared by writers and exclusively by compaction.
    gate: RwLock<()>,
    compacting: Mutex<()>,
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl<M: Metric> Index<M> {
    /// An empty index.
    ///
    /// # Errors
    /// Returns [`Error::Invalid`] if `cfg` is out of range.
    pub fn new(metric: M, cfg: Config) -> Result<Self> {
        cfg.validate()?;
        Ok(Self::from_graph(metric, Graph::new(&cfg, None), 0))
    }

    fn from_graph(metric: M, graph: Graph, level_counter: u64) -> Self {
        Self {
            metric,
            cfg: graph.cfg.clone(),
            graph: RwLock::new(graph),
            epoch: AtomicU64::new(0),
            level_counter: AtomicU64::new(level_counter),
            gate: RwLock::new(()),
            compacting: Mutex::new(()),
        }
    }

    /// The configuration.
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// The metric.
    pub fn metric(&self) -> &M {
        &self.metric
    }

    fn random_level(&self) -> u8 {
        let n = self.level_counter.fetch_add(1, Ordering::Relaxed);
        let u = (splitmix(n) >> 11) as f64 / (1u64 << 53) as f64;
        let ml = 1.0 / (self.cfg.m as f64).ln();
        let level = (-(1.0 - u).ln() * ml).floor();
        level.clamp(0.0, f64::from(MAX_LEVEL)) as u8
    }

    fn prepared(&self, v: &[f32]) -> Result<Vec<f32>> {
        validate_vector(v, self.cfg.dim)?;
        let mut v = v.to_vec();
        self.metric.prepare(&mut v).map_err(VectorError::Rejected)?;
        Ok(v)
    }

    /// Insert a vector, replacing any item with the same id. Returns whether one was replaced.
    ///
    /// # Errors
    /// Fails for an invalid vector or when the index is full.
    pub fn upsert(&self, id: u64, vector: &[f32], attrs: &Attrs) -> Result<bool> {
        let v = self.prepared(vector)?;
        let _gate = self.gate.read();
        self.insert_prepared(id, &v, attrs)
    }

    fn insert_prepared(&self, id: u64, v: &[f32], attrs: &Attrs) -> Result<bool> {
        let level = self.random_level();
        insert_into(&self.metric, &self.graph, &self.epoch, id, v, attrs, level)
    }

    /// Insert many vectors with distinct ids using `threads` threads. Either all are accepted
    /// by validation or none is inserted.
    ///
    /// # Errors
    /// Fails for an invalid vector, a repeated id, or when there is not room for all of them.
    pub fn upsert_many(&self, items: &[Upsert], threads: usize) -> Result<()> {
        let mut seen = std::collections::HashSet::with_capacity(items.len());
        if let Some(dup) = items.iter().find(|i| !seen.insert(i.id)) {
            return Err(Error::invalid(format!(
                "id {} appears more than once in the batch",
                dup.id
            )));
        }
        let prepared = items
            .iter()
            .map(|i| self.prepared(&i.vector))
            .collect::<Result<Vec<_>>>()?;
        let _gate = self.gate.read();
        {
            let g = self.graph.read();
            if g.len() + items.len() > self.cfg.max_nodes {
                return Err(Error::Full {
                    nodes: g.len(),
                    limit: self.cfg.max_nodes,
                    deleted: g.deleted_count,
                });
            }
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failure: Mutex<Option<Error>> = Mutex::new(None);
        let warm = SEQUENTIAL_UNTIL.saturating_sub(self.node_count());
        let work = || {
            loop {
                // The graph is small at first and every node matters to its neighbours, so the
                // first ones go in one at a time.
                let size = |from: usize| if from < warm { 1 } else { GROUP };
                let start = next.load(Ordering::Relaxed);
                let n = size(start);
                let start = next.fetch_add(n, Ordering::Relaxed);
                if start >= items.len() {
                    break;
                }
                let end = (start + n).min(items.len());
                let batch: Vec<GroupItem<'_>> = (start..end)
                    .map(|i| GroupItem {
                        id: items[i].id,
                        vector: &prepared[i],
                        attrs: &items[i].attrs,
                        level: self.random_level(),
                    })
                    .collect();
                if let Err(e) = insert_group_into(&self.metric, &self.graph, &self.epoch, &batch) {
                    *failure.lock() = Some(e);
                    break;
                }
            }
        };
        let threads = threads.clamp(1, 64).min(items.len().max(1));
        if threads == 1 {
            work();
        } else {
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(work);
                }
            });
        }
        failure.into_inner().map_or(Ok(()), Err)
    }

    /// Delete an item. Returns whether it existed.
    pub fn delete(&self, id: u64) -> bool {
        let _gate = self.gate.read();
        let mut g = self.graph.write();
        match g.keys.get(&id).copied() {
            Some(n) => {
                g.delete_node(n);
                true
            }
            None => false,
        }
    }

    /// Check that a vector would be accepted by [`Index::upsert`], without storing it.
    ///
    /// # Errors
    /// Returns the reason the vector is refused.
    pub fn check_vector(&self, v: &[f32]) -> Result<()> {
        self.prepared(v).map(|_| ())
    }

    /// Nodes stored, counting deleted ones that have not been compacted away.
    pub fn node_count(&self) -> usize {
        self.graph.read().len()
    }

    /// Whether an item with this id exists.
    pub fn contains(&self, id: u64) -> bool {
        self.graph.read().keys.contains_key(&id)
    }

    /// The stored vector (normalised, for cosine) and attributes of an item.
    pub fn get(&self, id: u64) -> Option<(Vec<f32>, Attrs)> {
        let g = self.graph.read();
        let n = *g.keys.get(&id)?;
        Some((g.vector(n).to_vec(), g.attrs_of(n)))
    }

    /// Ids of up to `limit` live items, in an unspecified but stable order.
    pub fn ids(&self, limit: usize) -> Vec<u64> {
        let g = self.graph.read();
        g.postings
            .live()
            .iter()
            .take(limit)
            .map(|n| g.ext_ids[n as usize])
            .collect()
    }

    /// A live item chosen by `seed`, with its stored vector.
    pub fn sample(&self, seed: u64) -> Option<(u64, Vec<f32>)> {
        let g = self.graph.read();
        let live = g.postings.live();
        let n = live.len();
        if n == 0 {
            return None;
        }
        let node = live.select((seed % n) as u32)?;
        Some((g.ext_ids[node as usize], g.vector(node).to_vec()))
    }

    /// Counts and sizes.
    pub fn stats(&self) -> IndexStats {
        let g = self.graph.read();
        IndexStats {
            live: g.live_len(),
            deleted: g.deleted_count,
            layers: if g.entry.is_some() {
                usize::from(g.top) + 1
            } else {
                0
            },
            quantized: g.quant.is_some(),
            memory_bytes: g.memory_bytes(),
        }
    }

    fn check_options(opts: &SearchOptions) -> Result<()> {
        if opts.k == 0 || opts.k > crate::limits::MAX_K {
            return Err(Error::invalid(format!(
                "k must be between 1 and {}",
                crate::limits::MAX_K
            )));
        }
        if opts.ef > crate::limits::MAX_EF {
            return Err(Error::invalid(format!(
                "ef must be at most {}",
                crate::limits::MAX_EF
            )));
        }
        Ok(())
    }

    /// Find the nearest items to `query`.
    ///
    /// # Errors
    /// Fails for an invalid query vector or out-of-range options.
    pub fn search(&self, query: &[f32], opts: &SearchOptions) -> Result<(Vec<Hit>, SearchStats)> {
        Self::check_options(opts)?;
        let q = self.prepared(query)?;
        let g = self.graph.read();
        let req = search::Request {
            k: opts.k,
            ef: opts.ef,
            filter: opts.filter.as_ref(),
            strategy: opts.strategy,
            use_codes: !opts.full_precision,
        };
        let (hits, stats) = g.search(&self.metric, &q, &req, &mut trace::NoTrace);
        let hits = hits
            .into_iter()
            .map(|(distance, n)| Hit {
                id: g.ext_ids[n as usize],
                distance,
            })
            .collect();
        Ok((hits, stats))
    }

    /// Search while recording every step of the walk, with positions for drawing it.
    ///
    /// # Errors
    /// Fails for an invalid query vector or out-of-range options.
    pub fn search_traced(
        &self,
        query: &[f32],
        opts: &SearchOptions,
    ) -> Result<(Vec<Hit>, SearchStats, Trace)> {
        Self::check_options(opts)?;
        let q = self.prepared(query)?;
        let g = self.graph.read();
        let req = search::Request {
            k: opts.k,
            ef: opts.ef,
            filter: opts.filter.as_ref(),
            strategy: opts.strategy,
            use_codes: !opts.full_precision,
        };
        let mut rec = trace::Recorder::new(viz::MAX_EVENTS);
        let (hits, stats) = g.search(&self.metric, &q, &req, &mut rec);
        let trace = viz::build(&g, &self.metric, &q, &rec, &hits);
        let hits = hits
            .into_iter()
            .map(|(distance, n)| Hit {
                id: g.ext_ids[n as usize],
                distance,
            })
            .collect();
        Ok((hits, stats, trace))
    }

    /// Rebuild the graph from live items, dropping deleted nodes and relearning the
    /// quantiser range. Searches continue on the old graph meanwhile; inserts and
    /// deletes wait. Needs memory for a second copy of the index while it runs.
    ///
    /// # Errors
    /// Fails only if an insert into the new graph fails, which cannot happen for data that was already stored.
    pub fn compact(&self, threads: usize) -> Result<()> {
        let _only_one = self.compacting.lock();
        let _gate = self.gate.write();
        let old = self.graph.read();
        if old.deleted_count == 0 && (old.quant.is_some() || !self.cfg.quantize) {
            return Ok(());
        }
        let live: Vec<u32> = old.postings.live().iter().collect();
        let quant = if self.cfg.quantize && live.len() >= graph::QUANT_TRAIN_AT {
            let step = live.len().div_ceil(8192);
            let mut sample = Vec::new();
            for &n in live.iter().step_by(step) {
                sample.extend_from_slice(old.vector(n));
            }
            Quantizer::train(&sample)
        } else {
            None
        };
        let fresh = RwLock::new(Graph::new(&self.cfg, quant));
        let fresh_epoch = AtomicU64::new(0);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&n) = live.get(i) else { break };
                let level = old.levels[n as usize];
                let (v, attrs, ext) = (old.vector(n), old.attrs_of(n), old.ext_ids[n as usize]);
                // Ids are distinct and the new graph is as large as the old one, so this cannot fail.
                let _ = insert_into(&self.metric, &fresh, &fresh_epoch, ext, v, &attrs, level);
            }
        };
        let threads = threads.clamp(1, 64);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(work);
            }
        });
        let new_graph = fresh.into_inner();
        drop(old);
        let mut g = self.graph.write();
        *g = new_graph;
        self.epoch.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }
}

/// Plan under the shared lock, then link under the exclusive lock. If the graph was
/// replaced in between, plan again.
fn insert_into<M: Metric>(
    metric: &M,
    graph: &RwLock<Graph>,
    epoch: &AtomicU64,
    id: u64,
    v: &[f32],
    attrs: &Attrs,
    level: u8,
) -> Result<bool> {
    loop {
        let plan = {
            let g = graph.read();
            g.plan_insert(metric, v, level, epoch.load(Ordering::Acquire), &[])
        };
        let mut g = graph.write();
        if plan.epoch != epoch.load(Ordering::Acquire) {
            continue;
        }
        if g.len() >= g.cfg.max_nodes {
            return Err(Error::Full {
                nodes: g.len(),
                limit: g.cfg.max_nodes,
                deleted: g.deleted_count,
            });
        }
        let old = g.keys.get(&id).copied();
        if let Some(old) = old {
            g.delete_node(old);
        }
        g.commit_insert(metric, id, v, attrs, &plan, &[]);
        return Ok(old.is_some());
    }
}

/// Items a thread plans and links under one exclusive hold. Larger groups hand the lock over
/// less often but keep readers out longer; 8 was the best balance measured.
const GROUP: usize = 8;
/// A batch inserts this many nodes one at a time before grouping: while the graph is small each
/// node matters to the next one's neighbourhood.
const SEQUENTIAL_UNTIL: usize = 1000;

/// One item of a group insert.
struct GroupItem<'a> {
    id: u64,
    vector: &'a [f32],
    attrs: &'a Attrs,
    level: u8,
}

/// Insert several items with one shared-lock pass to plan and one exclusive hold to link, so that
/// the lock changes hands once per group instead of once per item. Items are linked in order and
/// each also considers the ones linked before it in the group as neighbours. Returns how many
/// items were replaced.
fn insert_group_into<M: Metric>(
    metric: &M,
    graph: &RwLock<Graph>,
    epoch: &AtomicU64,
    items: &[GroupItem<'_>],
) -> Result<usize> {
    loop {
        let at = epoch.load(Ordering::Acquire);
        let peers: Vec<build::Peer<'_>> = items
            .iter()
            .map(|i| build::Peer {
                vector: i.vector,
                level: i.level,
            })
            .collect();
        // Each plan takes the shared lock on its own, so a writer waiting for the exclusive lock
        // never has to wait for more than one of them.
        let mut plans = Vec::with_capacity(items.len());
        for (k, i) in items.iter().enumerate() {
            let g = graph.read();
            if epoch.load(Ordering::Acquire) != at {
                break;
            }
            plans.push(g.plan_insert(metric, i.vector, i.level, at, &peers[..k]));
        }
        if plans.len() < items.len() {
            continue;
        }
        let mut g = graph.write();
        if at != epoch.load(Ordering::Acquire) {
            continue;
        }
        let mut replaced = 0;
        let mut peers: Vec<u32> = Vec::with_capacity(items.len());
        for (item, plan) in items.iter().zip(&plans) {
            if g.len() >= g.cfg.max_nodes {
                return Err(Error::Full {
                    nodes: g.len(),
                    limit: g.cfg.max_nodes,
                    deleted: g.deleted_count,
                });
            }
            if let Some(old) = g.keys.get(&item.id).copied() {
                g.delete_node(old);
                replaced += 1;
            }
            let node = g.commit_insert(metric, item.id, item.vector, item.attrs, plan, &peers);
            peers.push(node);
        }
        return Ok(replaced);
    }
}

#[cfg(test)]
mod tests;
