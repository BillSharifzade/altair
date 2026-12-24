//! 8-bit scalar quantisation used for the graph walk.
//!
//! One affine map is shared by every component: `x ≈ min + scale * code`.
//! A single scale keeps the integer kernels simple (no per-dimension weights)
//! and keeps squared L2 on codes proportional to squared L2 on the originals.

use crate::metric::QuantForm;
use crate::simd::Kernels;

/// Fraction of values clipped at each end when the range is learned.
const CLIP: f64 = 0.001;
/// At most this many values are looked at when learning the range.
const MAX_SAMPLE: usize = 1 << 20;

/// An affine map between `f32` components and `u8` codes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quantizer {
    /// Value of code 0.
    pub min: f32,
    /// Distance between adjacent codes.
    pub scale: f32,
}

/// A vector turned into codes, with the sum of its codes.
#[derive(Debug, Clone, Default)]
pub struct Encoded {
    /// One code per component.
    pub codes: Vec<u8>,
    /// Sum of all codes, needed for inner-product scores.
    pub sum: u32,
}

impl Quantizer {
    /// Learn the range from components of stored vectors, ignoring the most
    /// extreme 0.1% on each side. Returns `None` for an empty sample.
    #[must_use]
    pub fn train(values: &[f32]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        let step = values.len().div_ceil(MAX_SAMPLE);
        let mut sample: Vec<f32> = values.iter().copied().step_by(step).collect();
        sample.sort_unstable_by(f32::total_cmp);
        let n = sample.len();
        let cut = ((n as f64 * CLIP) as usize).min((n - 1) / 2);
        let (lo, hi) = (sample[cut], sample[n - 1 - cut]);
        let span = hi - lo;
        let scale = if span > 1.0e-12 { span / 255.0 } else { 1.0 };
        Some(Self { min: lo, scale })
    }

    /// Encode `v` into `out`, clipping values outside the learned range.
    /// Returns the sum of the codes.
    pub fn encode_into(&self, v: &[f32], out: &mut Vec<u8>) -> u32 {
        out.clear();
        let inv = 1.0 / self.scale;
        let mut sum = 0u32;
        for &x in v {
            let c = ((x - self.min) * inv).round().clamp(0.0, 255.0) as u8;
            sum += u32::from(c);
            out.push(c);
        }
        sum
    }

    /// Encode a vector into a fresh [`Encoded`].
    #[must_use]
    pub fn encode(&self, v: &[f32]) -> Encoded {
        let mut codes = Vec::with_capacity(v.len());
        let sum = self.encode_into(v, &mut codes);
        Encoded { codes, sum }
    }

    /// Score two encoded vectors so that smaller is closer, for the given form.
    #[inline]
    #[must_use]
    pub fn score(&self, form: QuantForm, k: &Kernels, a: (&[u8], u32), b: (&[u8], u32)) -> f32 {
        match form {
            QuantForm::SquaredL2 => {
                let d = (k.l2_u8)(a.0, b.0) as f32;
                d * self.scale * self.scale
            }
            QuantForm::NegDot => {
                let dim = a.0.len() as f32;
                let cc = (k.dot_u8)(a.0, b.0) as f32;
                let s = self.scale;
                let m = self.min;
                -(s * s * cc + m * s * (a.1 as f32 + b.1 as f32) + dim * m * m)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn range_ignores_outliers() {
        let mut v: Vec<f32> = (0..10_000).map(|i| (i % 100) as f32).collect();
        v.push(1.0e9);
        v.push(-1.0e9);
        let q = Quantizer::train(&v).unwrap();
        assert!(q.min >= -1.0 && q.min <= 1.0, "{q:?}");
        let top = q.min + 255.0 * q.scale;
        assert!((95.0..=105.0).contains(&top), "{q:?}");
    }

    #[test]
    fn constant_data_does_not_divide_by_zero() {
        let q = Quantizer::train(&[3.0; 50]).unwrap();
        assert!(q.scale.is_finite() && q.scale > 0.0);
        let e = q.encode(&[3.0, 3.0]);
        assert_eq!(e.codes, vec![0, 0]);
    }

    #[test]
    fn empty_sample_gives_none() {
        assert!(Quantizer::train(&[]).is_none());
    }

    proptest! {
        #[test]
        fn scores_track_true_distances(
            a in prop::collection::vec(-10.0f32..10.0, 24),
            b in prop::collection::vec(-10.0f32..10.0, 24),
        ) {
            let mut train = a.clone();
            train.extend(&b);
            let q = Quantizer::train(&train).unwrap();
            let (ea, eb) = (q.encode(&a), q.encode(&b));
            let k = Kernels::scalar();
            let l2: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
            let dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let s_l2 = q.score(QuantForm::SquaredL2, k, (&ea.codes, ea.sum), (&eb.codes, eb.sum));
            let s_dot = q.score(QuantForm::NegDot, k, (&ea.codes, ea.sum), (&eb.codes, eb.sum));
            // Rounding error is at most scale/2 per component.
            let tol_l2 = 24.0 * q.scale * (2.0 * 20.0 + q.scale);
            prop_assert!((s_l2 - l2).abs() <= tol_l2, "{s_l2} vs {l2}");
            let tol_dot = 24.0 * q.scale * (10.0 + 10.0 + q.scale);
            prop_assert!((s_dot + dot).abs() <= tol_dot, "{s_dot} vs {}", -dot);
        }
    }
}
