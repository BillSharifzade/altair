//! Storage for the layered graph.
//!
//! Everything is held in flat vectors indexed by node number so that a walk
//! touches as few cache lines as possible. Level 0 uses a fixed stride per
//! node; upper levels, which hold few nodes, live in a second arena.

use super::Config;
use crate::attrs::{Attrs, IVal, Interner};
use crate::filter::Postings;
use crate::metric::Metric;
use crate::quant::Quantizer;
use std::collections::HashMap;

/// Number of stored vectors at which the quantiser range is learned.
pub(crate) const QUANT_TRAIN_AT: usize = 1024;

#[derive(Debug)]
pub(crate) struct Graph {
    pub cfg: Config,
    pub m0: usize,
    pub vectors: Vec<f32>,
    pub quant: Option<Quantizer>,
    pub codes: Vec<u8>,
    pub code_sums: Vec<u32>,
    pub levels: Vec<u8>,
    pub ext_ids: Vec<u64>,
    pub deleted: Vec<u64>,
    pub deleted_count: usize,
    pub l0: Vec<u32>,
    pub up_off: Vec<u32>,
    pub up: Vec<u32>,
    pub attrs: Vec<Box<[(u32, IVal)]>>,
    pub interner: Interner,
    pub postings: Postings,
    pub keys: HashMap<u64, u32>,
    pub entry: Option<u32>,
    pub top: u8,
}

impl Graph {
    pub(crate) fn new(cfg: &Config, quant: Option<Quantizer>) -> Self {
        Self {
            cfg: cfg.clone(),
            m0: cfg.m * 2,
            vectors: Vec::new(),
            quant,
            codes: Vec::new(),
            code_sums: Vec::new(),
            levels: Vec::new(),
            ext_ids: Vec::new(),
            deleted: Vec::new(),
            deleted_count: 0,
            l0: Vec::new(),
            up_off: Vec::new(),
            up: Vec::new(),
            attrs: Vec::new(),
            interner: Interner::default(),
            postings: Postings::default(),
            keys: HashMap::new(),
            entry: None,
            top: 0,
        }
    }

    /// Nodes stored, live or deleted.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.ext_ids.len()
    }

    /// Nodes not deleted.
    pub(crate) fn live_len(&self) -> usize {
        self.len() - self.deleted_count
    }

    #[inline]
    pub(crate) fn vector(&self, id: u32) -> &[f32] {
        let d = self.cfg.dim;
        let s = id as usize * d;
        &self.vectors[s..s + d]
    }

    #[inline]
    pub(crate) fn code(&self, id: u32) -> &[u8] {
        let d = self.cfg.dim;
        let s = id as usize * d;
        &self.codes[s..s + d]
    }

    #[inline]
    pub(crate) fn is_deleted(&self, id: u32) -> bool {
        self.deleted
            .get((id >> 6) as usize)
            .is_none_or(|w| (w >> (id & 63)) & 1 == 1)
    }

    #[inline]
    pub(crate) fn cap(&self, layer: u8) -> usize {
        if layer == 0 { self.m0 } else { self.cfg.m }
    }

    /// Which arena holds the `[count, ids...]` slot of `id` at `layer`, and where.
    #[inline]
    fn slot(&self, id: u32, layer: u8) -> (bool, usize) {
        if layer == 0 {
            (true, id as usize * (self.m0 + 1))
        } else {
            let off = self.up_off[id as usize] as usize;
            (false, off + (usize::from(layer) - 1) * (self.cfg.m + 1))
        }
    }

    /// Neighbours of `id` at `layer`.
    #[inline]
    pub(crate) fn neighbors(&self, id: u32, layer: u8) -> &[u32] {
        let (zero, s) = self.slot(id, layer);
        let arena = if zero { &self.l0 } else { &self.up };
        let n = (arena[s] as usize).min(self.cap(layer));
        &arena[s + 1..s + 1 + n]
    }

    /// Replace the neighbours of `id` at `layer`; ids beyond capacity are dropped.
    pub(crate) fn set_neighbors(&mut self, id: u32, layer: u8, ids: &[u32]) {
        let (zero, s) = self.slot(id, layer);
        let n = ids.len().min(self.cap(layer));
        let arena = if zero { &mut self.l0 } else { &mut self.up };
        arena[s] = n as u32;
        arena[s + 1..s + 1 + n].copy_from_slice(&ids[..n]);
    }

    /// Learn the quantiser once there is enough data, and encode what is stored.
    pub(crate) fn maybe_train(&mut self) {
        if self.cfg.quantize && self.quant.is_none() && self.len() >= QUANT_TRAIN_AT {
            self.quant = Quantizer::train(&self.vectors);
            self.encode_all();
        }
    }

    pub(crate) fn encode_all(&mut self) {
        self.codes.clear();
        self.code_sums.clear();
        let Some(q) = self.quant else { return };
        self.codes.reserve(self.vectors.len());
        let mut tmp = Vec::with_capacity(self.cfg.dim);
        for v in self.vectors.chunks_exact(self.cfg.dim) {
            let sum = q.encode_into(v, &mut tmp);
            self.codes.extend_from_slice(&tmp);
            self.code_sums.push(sum);
        }
    }

    /// Append a node with empty links and return its number.
    pub(crate) fn push_node(&mut self, ext: u64, v: &[f32], attrs: &Attrs, level: u8) -> u32 {
        let id = self.len() as u32;
        self.vectors.extend_from_slice(v);
        if let Some(q) = self.quant {
            let mut tmp = Vec::with_capacity(v.len());
            let sum = q.encode_into(v, &mut tmp);
            self.codes.extend_from_slice(&tmp);
            self.code_sums.push(sum);
        }
        self.levels.push(level);
        self.ext_ids.push(ext);
        if self.deleted.len() <= (id >> 6) as usize {
            self.deleted.push(0);
        }
        self.l0.resize(self.l0.len() + self.m0 + 1, 0);
        if level == 0 {
            self.up_off.push(u32::MAX);
        } else {
            // `max_nodes` is capped at 50 million, so the arena stays far below 2^32 entries.
            self.up_off.push(self.up.len() as u32);
            let n = usize::from(level) * (self.cfg.m + 1);
            self.up.resize(self.up.len() + n, 0);
        }
        let mut items: Vec<(u32, IVal)> = attrs
            .iter()
            .map(|(name, v)| (self.interner.field(name), self.interner.intern(v)))
            .collect();
        items.sort_unstable_by_key(|(f, _)| *f);
        self.postings.add(id, &items);
        self.attrs.push(items.into_boxed_slice());
        self.keys.insert(ext, id);
        self.maybe_train();
        id
    }

    /// Mark a node deleted. It stays in the graph so that walks can pass through it.
    pub(crate) fn delete_node(&mut self, id: u32) {
        if self.is_deleted(id) {
            return;
        }
        self.deleted[(id >> 6) as usize] |= 1 << (id & 63);
        self.deleted_count += 1;
        let items = std::mem::take(&mut self.attrs[id as usize]);
        self.postings.remove(id, &items);
        self.attrs[id as usize] = items;
        let ext = self.ext_ids[id as usize];
        if self.keys.get(&ext) == Some(&id) {
            self.keys.remove(&ext);
        }
    }

    /// Attributes of a node as names and values.
    pub(crate) fn attrs_of(&self, id: u32) -> Attrs {
        self.interner.resolve(&self.attrs[id as usize])
    }

    /// Pick up to `limit` neighbours from `cands` (nearest first), keeping a
    /// candidate only if it is closer to the query than to every neighbour
    /// already kept. This spreads links over directions instead of piling
    /// them into one cluster.
    pub(crate) fn select<M: Metric>(
        &self,
        metric: &M,
        cands: &[(f32, u32)],
        limit: usize,
        out: &mut Vec<u32>,
    ) {
        select_by(metric, cands, limit, out, |n| self.vector(n));
    }

    /// Approximate heap size in bytes.
    pub(crate) fn memory_bytes(&self) -> usize {
        self.vectors.capacity() * 4
            + self.codes.capacity()
            + self.code_sums.capacity() * 4
            + self.levels.capacity()
            + self.ext_ids.capacity() * 8
            + self.deleted.capacity() * 8
            + (self.l0.capacity() + self.up_off.capacity() + self.up.capacity()) * 4
            + self.attrs.iter().map(|a| a.len() * 24 + 16).sum::<usize>()
            + self.interner.memory_bytes()
            + self.postings.memory_bytes()
            + self.keys.capacity() * 20
    }

    /// Check every structural invariant a search or insert relies on.
    pub(crate) fn validate(&self) -> Result<(), String> {
        let n = self.len();
        let d = self.cfg.dim;
        if self.vectors.len() != n * d
            || self.levels.len() != n
            || self.attrs.len() != n
            || self.l0.len() != n * (self.m0 + 1)
            || self.up_off.len() != n
        {
            return Err("array lengths disagree".to_owned());
        }
        if self.quant.is_some() && (self.codes.len() != n * d || self.code_sums.len() != n) {
            return Err("quantised codes do not match the vectors".to_owned());
        }
        if n >= u32::MAX as usize {
            return Err("too many nodes".to_owned());
        }
        match self.entry {
            None if self.live_len() > 0 => return Err("no entry point".to_owned()),
            Some(e) if e as usize >= n => return Err("entry point out of range".to_owned()),
            Some(e) if self.levels[e as usize] != self.top => {
                return Err("entry point level does not match the top level".to_owned());
            }
            _ => {}
        }
        for id in 0..n as u32 {
            let level = self.levels[id as usize];
            if level > super::MAX_LEVEL {
                return Err(format!("node {id} has level {level}"));
            }
            if level > self.top {
                return Err(format!("node {id} is above the top level"));
            }
            for layer in 0..=level {
                let (zero, s) = self.slot(id, layer);
                let arena = if zero { &self.l0 } else { &self.up };
                let Some(&count) = arena.get(s) else {
                    return Err(format!("node {id} has no slot at layer {layer}"));
                };
                if count as usize > self.cap(layer) || s + 1 + count as usize > arena.len() {
                    return Err(format!(
                        "node {id} lists {count} neighbours at layer {layer}"
                    ));
                }
                for &nb in &arena[s + 1..s + 1 + count as usize] {
                    if nb as usize >= n || nb == id || self.levels[nb as usize] < layer {
                        return Err(format!("node {id} links to {nb} at layer {layer}"));
                    }
                }
            }
        }
        Ok(())
    }
}

/// The selection rule of [`Graph::select`] over candidates whose vectors come from `vector_of`.
pub(crate) fn select_by<'a, M: Metric>(
    metric: &M,
    cands: &[(f32, u32)],
    limit: usize,
    out: &mut Vec<u32>,
    vector_of: impl Fn(u32) -> &'a [f32],
) {
    out.clear();
    for &(d, c) in cands {
        if out.len() >= limit {
            break;
        }
        let vc = vector_of(c);
        if out.iter().all(|&s| metric.distance(vc, vector_of(s)) >= d) {
            out.push(c);
        }
    }
}
