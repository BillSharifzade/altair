//! Snapshots: the whole graph, written as checksummed frames.
//!
//! Layout: magic, version, a header frame, any number of node frames, and a
//! trailer frame. A file without its trailer is incomplete and refused.
//! Everything read back is validated before an index is built from it.

use super::graph::Graph;
use super::{Config, Index};
use crate::attrs::{self, Attrs};
use crate::codec::{Reader, put_f32s};
use crate::error::{Error, Result};
use crate::frame;
use crate::metric::Metric;
use crate::quant::Quantizer;
use std::io::{Read, Write};
use std::sync::atomic::Ordering;

const MAGIC: &[u8; 8] = b"ALTAIRSN";
const VERSION: u32 = 1;
const TRAILER: &[u8; 4] = b"END!";
const CHUNK_TARGET: usize = 1 << 20;
const NO_ENTRY: u32 = u32::MAX;

fn bad(detail: impl Into<String>) -> Error {
    Error::corrupt("snapshot", detail)
}

fn io(e: std::io::Error) -> Error {
    Error::io("writing the snapshot", e)
}

impl<M: Metric> Index<M> {
    /// Write the whole index to `w`, recording `wal_seq`, the last log record it includes.
    ///
    /// # Errors
    /// Fails if the writer does.
    pub fn write_snapshot<W: Write>(&self, w: &mut W, wal_seq: u64) -> Result<()> {
        let g = self.graph.read();
        let mut head = Vec::new();
        head.extend_from_slice(&(g.cfg.dim as u32).to_le_bytes());
        head.extend_from_slice(&(g.cfg.m as u32).to_le_bytes());
        head.extend_from_slice(&(g.cfg.ef_construction as u32).to_le_bytes());
        head.extend_from_slice(&(g.cfg.max_nodes as u64).to_le_bytes());
        head.push(u8::from(g.cfg.quantize));
        head.push(self.metric.name().len().min(255) as u8);
        head.extend_from_slice(&self.metric.name().as_bytes()[..self.metric.name().len().min(255)]);
        head.extend_from_slice(&wal_seq.to_le_bytes());
        head.extend_from_slice(&self.level_counter.load(Ordering::Relaxed).to_le_bytes());
        head.extend_from_slice(&(g.len() as u64).to_le_bytes());
        head.extend_from_slice(&g.entry.unwrap_or(NO_ENTRY).to_le_bytes());
        head.push(g.top);
        match g.quant {
            Some(q) => {
                head.push(1);
                head.extend_from_slice(&q.min.to_le_bytes());
                head.extend_from_slice(&q.scale.to_le_bytes());
            }
            None => head.push(0),
        }
        w.write_all(MAGIC).map_err(io)?;
        w.write_all(&VERSION.to_le_bytes()).map_err(io)?;
        frame::write(w, &head).map_err(io)?;

        let mut chunk = Vec::with_capacity(CHUNK_TARGET + 4096);
        let mut in_chunk = 0u32;
        for id in 0..g.len() as u32 {
            let deleted = g.is_deleted(id);
            chunk.extend_from_slice(&g.ext_ids[id as usize].to_le_bytes());
            chunk.push(g.levels[id as usize]);
            chunk.push(u8::from(deleted));
            put_f32s(&mut chunk, g.vector(id));
            let attrs: Attrs = if deleted { Vec::new() } else { g.attrs_of(id) };
            attrs::encode(&attrs, &mut chunk);
            for layer in 0..=g.levels[id as usize] {
                let nb = g.neighbors(id, layer);
                chunk.push(nb.len() as u8);
                for n in nb {
                    chunk.extend_from_slice(&n.to_le_bytes());
                }
            }
            in_chunk += 1;
            if chunk.len() >= CHUNK_TARGET {
                flush_chunk(w, &mut chunk, &mut in_chunk)?;
            }
        }
        flush_chunk(w, &mut chunk, &mut in_chunk)?;
        let mut trailer = TRAILER.to_vec();
        trailer.extend_from_slice(&(g.len() as u64).to_le_bytes());
        frame::write(w, &trailer).map_err(io)?;
        Ok(())
    }

    /// Read an index back from a snapshot, returning it with the log position it covers.
    ///
    /// # Errors
    /// Returns [`Error::Corrupt`] for anything that is not a complete, internally consistent snapshot.
    pub fn read_snapshot<R: Read>(metric: M, r: &mut R) -> Result<(Self, u64)> {
        let mut magic = [0u8; 12];
        r.read_exact(&mut magic)
            .map_err(|_| bad("shorter than its header"))?;
        if &magic[..8] != MAGIC {
            return Err(bad("wrong magic bytes; this is not an altair snapshot"));
        }
        let version = u32::from_le_bytes([magic[8], magic[9], magic[10], magic[11]]);
        if version != VERSION {
            return Err(bad(format!(
                "format version {version}, this build reads {VERSION}"
            )));
        }
        let head = next_frame(r)?.ok_or_else(|| bad("no header"))?;
        let mut h = Reader::new(&head);
        let s = |e: String| bad(format!("header: {e}"));
        let cfg = Config {
            dim: h.u32().map_err(s)? as usize,
            m: h.u32().map_err(s)? as usize,
            ef_construction: h.u32().map_err(s)? as usize,
            max_nodes: usize::try_from(h.u64().map_err(s)?).map_err(|_| bad("max_nodes"))?,
            quantize: h.u8().map_err(s)? == 1,
        };
        cfg.validate()
            .map_err(|e| bad(format!("header holds an unusable configuration: {e}")))?;
        let name_len = usize::from(h.u8().map_err(s)?);
        let name = String::from_utf8_lossy(h.bytes(name_len).map_err(s)?).into_owned();
        if name != metric.name() {
            return Err(Error::invalid(format!(
                "the snapshot was written with the {name:?} metric but {:?} was requested",
                metric.name()
            )));
        }
        let wal_seq = h.u64().map_err(s)?;
        let level_counter = h.u64().map_err(s)?;
        let count = usize::try_from(h.u64().map_err(s)?).map_err(|_| bad("node count"))?;
        let entry = h.u32().map_err(s)?;
        let top = h.u8().map_err(s)?;
        let quant = match h.u8().map_err(s)? {
            0 => None,
            1 => {
                let (min, scale) = (h.f32().map_err(s)?, h.f32().map_err(s)?);
                if !min.is_finite() || !scale.is_finite() || scale <= 0.0 {
                    return Err(bad("header: quantiser range is not usable"));
                }
                Some(Quantizer { min, scale })
            }
            t => return Err(bad(format!("header: quantiser flag {t}"))),
        };
        if count > cfg.max_nodes {
            return Err(bad(format!(
                "{count} nodes exceed the limit of {}",
                cfg.max_nodes
            )));
        }
        if quant.is_some() && !cfg.quantize {
            return Err(bad("header: codes present although quantisation is off"));
        }
        let mut g = Graph::new(&cfg, quant);
        let mut links: Vec<Vec<Vec<u32>>> = Vec::new();
        loop {
            let payload = next_frame(r)?
                .ok_or_else(|| bad("the snapshot has no trailer; it is incomplete"))?;
            if payload.starts_with(TRAILER) && payload.len() == 12 {
                let n = u64::from_le_bytes(payload[4..12].try_into().map_err(|_| bad("trailer"))?);
                if n as usize != g.len() || g.len() != count {
                    return Err(bad(format!(
                        "trailer says {n} nodes, {} were read, header says {count}",
                        g.len()
                    )));
                }
                break;
            }
            let mut c = Reader::new(&payload);
            let node_err = |e: String| bad(format!("node data: {e}"));
            while !c.is_empty() {
                if g.len() >= count {
                    return Err(bad("more nodes than the header declares"));
                }
                let ext = c.u64().map_err(node_err)?;
                let level = c.u8().map_err(node_err)?;
                if level > super::MAX_LEVEL {
                    return Err(bad(format!("node level {level}")));
                }
                let deleted = match c.u8().map_err(node_err)? {
                    0 => false,
                    1 => true,
                    b => return Err(bad(format!("deleted flag {b}"))),
                };
                let v = c.f32s(cfg.dim).map_err(node_err)?;
                crate::metric::validate_vector(&v, cfg.dim)
                    .map_err(|e| bad(format!("stored vector: {e}")))?;
                let a = attrs::decode(&mut c).map_err(node_err)?;
                let mut per_layer = Vec::with_capacity(usize::from(level) + 1);
                for layer in 0..=level {
                    let n = usize::from(c.u8().map_err(node_err)?);
                    if n > g.cap(layer) {
                        return Err(bad(format!("{n} neighbours on layer {layer}")));
                    }
                    let mut ids = Vec::with_capacity(n);
                    for _ in 0..n {
                        ids.push(c.u32().map_err(node_err)?);
                    }
                    per_layer.push(ids);
                }
                if !deleted
                    && g.keys.contains_key(&ext)
                    && g.keys.get(&ext).is_some_and(|&n| !g.is_deleted(n))
                {
                    return Err(bad(format!("id {ext} is stored twice")));
                }
                let prior = g.keys.get(&ext).copied();
                let id = g.push_node(ext, &v, &a, level);
                if deleted {
                    g.delete_node(id);
                    if let Some(p) = prior {
                        g.keys.insert(ext, p);
                    }
                }
                links.push(per_layer);
            }
        }
        if next_frame(r)?.is_some() {
            return Err(bad("data after the trailer"));
        }
        for (id, per_layer) in links.iter().enumerate() {
            for (layer, ids) in per_layer.iter().enumerate() {
                g.set_neighbors(id as u32, layer as u8, ids);
            }
        }
        g.entry = (entry != NO_ENTRY).then_some(entry);
        g.top = top;
        g.validate()
            .map_err(|e| bad(format!("inconsistent graph: {e}")))?;
        let index = Index::from_graph(metric, g, level_counter);
        Ok((index, wal_seq))
    }
}

fn flush_chunk<W: Write>(w: &mut W, chunk: &mut Vec<u8>, n: &mut u32) -> Result<()> {
    if *n > 0 {
        frame::write(w, chunk).map_err(io)?;
        chunk.clear();
        *n = 0;
    }
    Ok(())
}

fn next_frame<R: Read>(r: &mut R) -> Result<Option<Vec<u8>>> {
    frame::read(r).map_err(|e| bad(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::super::{Index, SearchOptions};
    use super::*;
    use crate::metric::{Builtin, MetricKind};
    use crate::testutil::clustered;
    use proptest::prelude::*;

    fn built(quantize: bool) -> Index<Builtin> {
        let mut cfg = Config::new(6);
        cfg.m = 6;
        cfg.ef_construction = 30;
        cfg.quantize = quantize;
        let ix = Index::new(Builtin::new(MetricKind::L2), cfg).unwrap();
        let data = clustered(1100, 6, 2);
        for (i, v) in data.iter().enumerate() {
            let attrs = vec![("k".to_owned(), crate::attrs::Scalar::Int((i % 5) as i64))];
            ix.upsert(i as u64, v, &attrs).unwrap();
        }
        for i in (0..1100u64).step_by(9) {
            ix.delete(i);
        }
        ix
    }

    fn snapshot_of(ix: &Index<Builtin>) -> Vec<u8> {
        let mut buf = Vec::new();
        ix.write_snapshot(&mut buf, 77).unwrap();
        buf
    }

    #[test]
    fn a_snapshot_reproduces_the_index_exactly() {
        for quantize in [false, true] {
            let ix = built(quantize);
            let buf = snapshot_of(&ix);
            let (back, seq) =
                Index::read_snapshot(Builtin::new(MetricKind::L2), &mut buf.as_slice()).unwrap();
            assert_eq!(seq, 77);
            assert_eq!(back.stats().live, ix.stats().live);
            assert_eq!(back.stats().deleted, ix.stats().deleted);
            assert_eq!(back.stats().quantized, quantize);
            let q = clustered(30, 6, 99);
            for v in &q {
                let o = SearchOptions::default();
                assert_eq!(ix.search(v, &o).unwrap().0, back.search(v, &o).unwrap().0);
            }
            assert_eq!(
                snapshot_of(&back),
                buf,
                "writing the reloaded index gives the same bytes"
            );
        }
    }

    #[test]
    fn the_wrong_metric_is_refused() {
        let buf = snapshot_of(&built(false));
        let r = Index::read_snapshot(Builtin::new(MetricKind::Cosine), &mut buf.as_slice());
        assert!(r.err().unwrap().to_string().contains("metric"));
    }

    #[test]
    fn truncation_anywhere_is_refused() {
        let buf = snapshot_of(&built(false));
        for cut in (0..buf.len()).step_by(buf.len() / 100 + 1) {
            assert!(
                Index::read_snapshot(Builtin::new(MetricKind::L2), &mut &buf[..cut]).is_err(),
                "cut {cut}"
            );
        }
    }

    /// Split a snapshot into its frames so tests can alter a payload and re-checksum it.
    fn frames(buf: &[u8]) -> Vec<Vec<u8>> {
        let mut r = &buf[12..];
        let mut out = Vec::new();
        while let Some(p) = frame::read(&mut r).unwrap() {
            out.push(p);
        }
        out
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(300))]

        /// Alter a byte, then fix the checksum so only the structural checks stand in the way.
        #[test]
        fn altered_but_validly_checksummed_snapshots_never_panic(
            frame_pick in any::<prop::sample::Index>(),
            byte_pick in any::<prop::sample::Index>(),
            xor in 1u8..=255,
        ) {
            let buf = {
                let mut cfg = Config::new(4);
                cfg.m = 4;
                cfg.ef_construction = 8;
                let ix = Index::new(Builtin::new(MetricKind::L2), cfg).unwrap();
                for (i, v) in clustered(60, 4, 1).iter().enumerate() {
                    ix.upsert(i as u64, v, &vec![("a".into(), crate::attrs::Scalar::Str("x".into()))]).unwrap();
                }
                ix.delete(5);
                snapshot_of(&ix)
            };
            let mut fr = frames(&buf);
            let f = frame_pick.index(fr.len());
            let b = byte_pick.index(fr[f].len());
            fr[f][b] ^= xor;
            let mut out = buf[..12].to_vec();
            for p in &fr { frame::write(&mut out, p).unwrap(); }
            if let Ok((ix, _)) = Index::read_snapshot(Builtin::new(MetricKind::L2), &mut out.as_slice()) {
                // Accepted: it must be fully usable.
                let o = SearchOptions { k: 5, ..Default::default() };
                let _ = ix.search(&[0.0; 4], &o);
                let _ = ix.upsert(1_000, &[1.0; 4], &vec![]);
                let _ = ix.search(&[0.0; 4], &o);
            }
        }
    }
}
