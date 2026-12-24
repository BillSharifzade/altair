//! Small pieces of the graph walk: sortable keys, a visited set, scratch space.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Pack a distance and a node id into one `u64` that sorts by distance first.
/// Any `f32` order is kept, with negative values below positive ones.
#[inline]
pub(crate) fn key(dist: f32, id: u32) -> u64 {
    let b = dist.to_bits();
    let ordered = if b >> 31 == 1 { !b } else { b | 0x8000_0000 };
    (u64::from(ordered) << 32) | u64::from(id)
}

/// Inverse of [`key`].
#[inline]
pub(crate) fn unkey(k: u64) -> (f32, u32) {
    let ordered = (k >> 32) as u32;
    let b = if ordered >> 31 == 1 {
        ordered & 0x7fff_ffff
    } else {
        !ordered
    };
    (f32::from_bits(b), k as u32)
}

/// Marks nodes seen during one walk without clearing memory between walks.
#[derive(Debug, Default)]
pub(crate) struct Visited {
    stamp: u32,
    marks: Vec<u32>,
}

impl Visited {
    /// Start a new walk over a graph of `n` nodes.
    pub(crate) fn reset(&mut self, n: usize) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.marks.fill(0);
            self.stamp = 1;
        }
        if self.marks.len() < n {
            self.marks.resize(n, 0);
        }
    }

    /// Mark `id` and say whether it had been marked already.
    #[inline]
    pub(crate) fn seen(&mut self, id: u32) -> bool {
        match self.marks.get_mut(id as usize) {
            Some(m) => {
                let was = *m == self.stamp;
                *m = self.stamp;
                was
            }
            None => true,
        }
    }
}

/// Reusable buffers for one thread.
#[derive(Debug, Default)]
pub(crate) struct Scratch {
    pub visited: Visited,
    /// Frontier, nearest first.
    pub frontier: BinaryHeap<Reverse<u64>>,
    /// Best results so far, farthest on top.
    pub best: BinaryHeap<u64>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Run `f` with this thread's scratch space. Calls must not nest.
pub(crate) fn with_scratch<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
    SCRATCH.with(|s| match s.try_borrow_mut() {
        Ok(mut s) => f(&mut s),
        // Only reachable if a caller nests; fall back to a private buffer.
        Err(_) => f(&mut Scratch::default()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn keys_sort_like_floats(a in -1.0e30f32..1.0e30, b in -1.0e30f32..1.0e30, i in any::<u32>(), j in any::<u32>()) {
            let (ka, kb) = (key(a, i), key(b, j));
            if a < b { prop_assert!(ka < kb); }
            if a > b { prop_assert!(ka > kb); }
            prop_assert_eq!(unkey(ka), (a, i));
        }
    }

    #[test]
    fn visited_resets_between_walks() {
        let mut v = Visited::default();
        v.reset(4);
        assert!(!v.seen(2));
        assert!(v.seen(2));
        v.reset(4);
        assert!(!v.seen(2));
        assert!(v.seen(99), "out-of-range ids count as seen");
    }
}
