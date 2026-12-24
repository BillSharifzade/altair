//! Turns a recorded walk into data a page can draw.
//!
//! A vector in 100 dimensions cannot be drawn faithfully on a plane, so the
//! picture uses a polar layout whose radius is exact: every node sits at its
//! true distance from the query. Only the angle is approximate. It is the
//! direction of the node's offset from the query projected on the two
//! leading principal components of a sample of the data.

use super::graph::Graph;
use super::trace::{Event, Recorder};
use crate::metric::Metric;
use std::collections::HashMap;

/// Most events kept for one trace.
pub(crate) const MAX_EVENTS: usize = 12_000;
const BACKGROUND_FLAT: usize = 320;
const BACKGROUND_UPPER: usize = 240;
const PCA_SAMPLE: usize = 1500;

/// A node that appears in a trace.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceNode {
    /// Id given at insert.
    pub id: u64,
    /// Highest layer the node is on.
    pub level: u8,
    /// Exact distance from the query.
    pub dist: f32,
    /// Direction from the query in the principal plane, in radians.
    pub angle: f32,
}

/// A recorded search.
#[derive(Debug, Clone)]
pub struct Trace {
    /// Steps in order; node numbers index `nodes`.
    pub events: Vec<Event>,
    /// Nodes the walk touched.
    pub nodes: Vec<TraceNode>,
    /// A sample of other nodes, to show the shape of the data.
    pub background: Vec<TraceNode>,
    /// Positions in `nodes` of the final results, best first.
    pub results: Vec<u32>,
    /// Whether the event limit cut the recording short.
    pub truncated: bool,
    /// Layers in the graph.
    pub layers: usize,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The two leading principal directions of `vectors`, by power iteration.
fn principal_axes(vectors: &[&[f32]], dim: usize) -> [Vec<f32>; 2] {
    let n = vectors.len().max(1) as f32;
    let mut mean = vec![0f32; dim];
    for v in vectors {
        for (m, x) in mean.iter_mut().zip(*v) {
            *m += x / n;
        }
    }
    let mut axes: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    for k in 0..2 {
        // A fixed, non-degenerate start vector keeps the result reproducible.
        let mut e: Vec<f32> = (0..dim)
            .map(|i| (((i * 7919 + k * 104_729) % 97) as f32) - 48.0)
            .collect();
        for _ in 0..24 {
            for prev in axes.iter().take(k) {
                let p = dot(&e, prev);
                for (x, y) in e.iter_mut().zip(prev) {
                    *x -= p * y;
                }
            }
            let mut next = vec![0f32; dim];
            for v in vectors {
                let s: f32 = v
                    .iter()
                    .zip(&mean)
                    .zip(&e)
                    .map(|((x, m), w)| (x - m) * w)
                    .sum();
                for ((o, x), m) in next.iter_mut().zip(*v).zip(&mean) {
                    *o += s * (x - m);
                }
            }
            let norm = dot(&next, &next).sqrt();
            if norm < 1e-20 {
                break;
            }
            e = next.iter().map(|x| x / norm).collect();
        }
        axes[k] = e;
    }
    axes
}

pub(crate) fn build<M: Metric>(
    g: &Graph,
    metric: &M,
    q: &[f32],
    rec: &Recorder,
    hits: &[(f32, u32)],
) -> Trace {
    let step = g.len().div_ceil(PCA_SAMPLE).max(1);
    let sample: Vec<&[f32]> = (0..g.len() as u32)
        .step_by(step)
        .filter(|&n| !g.is_deleted(n))
        .map(|n| g.vector(n))
        .collect();
    let [e1, e2] = principal_axes(&sample, g.cfg.dim);

    let place = |n: u32| {
        let x = g.vector(n);
        let (mut a, mut b) = (0f32, 0f32);
        for i in 0..x.len() {
            let d = x[i] - q[i];
            a += d * e1[i];
            b += d * e2[i];
        }
        TraceNode {
            id: g.ext_ids[n as usize],
            level: g.levels[n as usize],
            dist: metric.distance(q, x),
            angle: if a == 0.0 && b == 0.0 {
                0.0
            } else {
                b.atan2(a)
            },
        }
    };

    let mut index: HashMap<u32, u32> = HashMap::new();
    let mut nodes = Vec::new();
    let mut intern = |n: u32, nodes: &mut Vec<TraceNode>| -> u32 {
        *index.entry(n).or_insert_with(|| {
            nodes.push(place(n));
            (nodes.len() - 1) as u32
        })
    };
    let mut events = Vec::with_capacity(rec.events.len());
    for e in &rec.events {
        events.push(match *e {
            Event::Enter { layer, node, dist } => Event::Enter {
                layer,
                node: intern(node, &mut nodes),
                dist,
            },
            Event::Expand { layer, node, dist } => Event::Expand {
                layer,
                node: intern(node, &mut nodes),
                dist,
            },
            Event::Touch {
                layer,
                from,
                node,
                dist,
                kept,
            } => {
                let from = intern(from, &mut nodes);
                Event::Touch {
                    layer,
                    from,
                    node: intern(node, &mut nodes),
                    dist,
                    kept,
                }
            }
            Event::Rescore {
                node,
                approx,
                exact,
            } => Event::Rescore {
                node: intern(node, &mut nodes),
                approx,
                exact,
            },
        });
    }
    let results: Vec<u32> = hits.iter().map(|&(_, n)| intern(n, &mut nodes)).collect();

    let mut background = Vec::new();
    let flat_step = g.len().div_ceil(BACKGROUND_FLAT).max(1);
    let mut upper = 0;
    for n in 0..g.len() as u32 {
        if g.is_deleted(n) || index.contains_key(&n) {
            continue;
        }
        let lvl = g.levels[n as usize];
        let take = if lvl > 0 {
            upper += 1;
            upper <= BACKGROUND_UPPER
        } else {
            (n as usize).is_multiple_of(flat_step)
        };
        if take {
            background.push(place(n));
        }
    }
    Trace {
        events,
        nodes,
        background,
        results,
        truncated: rec.truncated,
        layers: if g.entry.is_some() {
            usize::from(g.top) + 1
        } else {
            0
        },
    }
}
