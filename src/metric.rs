//! Distance functions and the [`Metric`] extension point.

use crate::simd::Kernels;
use serde::{Deserialize, Serialize};

/// Largest absolute value accepted in a vector component. Keeps squared
/// distances inside the `f32` range for every supported dimension.
pub const MAX_COMPONENT: f32 = 1.0e15;

/// Largest supported dimension.
pub const MAX_DIM: usize = 4096;

/// Why a vector was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum VectorError {
    /// The vector has the wrong number of components.
    #[error("vector has {got} components but the index expects {want}")]
    Dimension {
        /// Components supplied.
        got: usize,
        /// Components expected.
        want: usize,
    },
    /// A component is NaN or infinite.
    #[error("component {index} is not a finite number")]
    NotFinite {
        /// Position of the first offending component.
        index: usize,
    },
    /// A component is finite but too large to compute distances safely.
    #[error("component {index} has magnitude above 1e15")]
    TooLarge {
        /// Position of the first offending component.
        index: usize,
    },
    /// The metric refused the vector.
    #[error("{0}")]
    Rejected(String),
}

/// Check the shape and values of an incoming vector.
///
/// # Errors
/// Returns the first problem found: wrong length, NaN or infinity, or a
/// magnitude that could overflow a squared distance.
pub fn validate_vector(v: &[f32], dim: usize) -> Result<(), VectorError> {
    if v.len() != dim {
        return Err(VectorError::Dimension {
            got: v.len(),
            want: dim,
        });
    }
    for (index, x) in v.iter().enumerate() {
        if !x.is_finite() {
            return Err(VectorError::NotFinite { index });
        }
        if x.abs() > MAX_COMPONENT {
            return Err(VectorError::TooLarge { index });
        }
    }
    Ok(())
}

/// How a metric can be evaluated on 8-bit codes during the graph walk.
///
/// The walk only needs scores that order candidates like the real distance;
/// exact distances are recomputed from the full vectors afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantForm {
    /// Ordering equals that of squared Euclidean distance.
    SquaredL2,
    /// Ordering equals that of the negated inner product.
    NegDot,
}

/// A distance function. Implement this to plug a new notion of "close" into
/// the index; see `examples/custom_metric.rs`.
pub trait Metric: Send + Sync + 'static {
    /// Stable name, stored in snapshots so an index is reopened with the same metric.
    fn name(&self) -> &str;

    /// Distance between two prepared vectors of equal length. Smaller means
    /// closer. The result must be finite for finite input and must not be
    /// negative infinity; it does not need to satisfy the triangle inequality.
    fn distance(&self, a: &[f32], b: &[f32]) -> f32;

    /// Rewrite a vector before it is stored or used as a query, for example
    /// to normalise it. The default leaves it unchanged.
    ///
    /// # Errors
    /// Return a message when the vector cannot be used with this metric.
    fn prepare(&self, v: &mut [f32]) -> Result<(), String> {
        let _ = v;
        Ok(())
    }

    /// Whether the graph walk may score 8-bit codes for this metric. The
    /// default is `None`, which makes the walk use full vectors.
    fn quantized(&self) -> Option<QuantForm> {
        None
    }
}

/// The three metrics that ship with the crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricKind {
    /// Squared Euclidean distance.
    L2,
    /// One minus the cosine similarity. Vectors are normalised on the way in.
    Cosine,
    /// Negated inner product, so that larger products rank first.
    Dot,
}

impl MetricKind {
    /// Name used in files and on the command line.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            MetricKind::L2 => "l2",
            MetricKind::Cosine => "cosine",
            MetricKind::Dot => "dot",
        }
    }

    /// Parse the name produced by [`MetricKind::as_str`].
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "l2" => Some(MetricKind::L2),
            "cosine" => Some(MetricKind::Cosine),
            "dot" => Some(MetricKind::Dot),
            _ => None,
        }
    }
}

/// The built-in metrics, evaluated with the kernels selected at start-up.
#[derive(Debug, Clone, Copy)]
pub struct Builtin {
    kind: MetricKind,
    kernels: &'static Kernels,
}

impl Builtin {
    /// A built-in metric using the best kernels for this CPU.
    #[must_use]
    pub fn new(kind: MetricKind) -> Self {
        Self::with_kernels(kind, Kernels::detect())
    }

    /// A built-in metric using the given kernels. Used to compare scalar and SIMD runs.
    #[must_use]
    pub fn with_kernels(kind: MetricKind, kernels: &'static Kernels) -> Self {
        Self { kind, kernels }
    }

    /// Which metric this is.
    #[must_use]
    pub fn kind(&self) -> MetricKind {
        self.kind
    }

    /// The kernels in use.
    #[must_use]
    pub fn kernels(&self) -> &'static Kernels {
        self.kernels
    }
}

impl Metric for Builtin {
    fn name(&self) -> &str {
        self.kind.as_str()
    }

    #[inline]
    fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.kind {
            MetricKind::L2 => (self.kernels.l2)(a, b),
            MetricKind::Cosine => 1.0 - (self.kernels.dot)(a, b),
            MetricKind::Dot => -(self.kernels.dot)(a, b),
        }
    }

    fn prepare(&self, v: &mut [f32]) -> Result<(), String> {
        if self.kind != MetricKind::Cosine {
            return Ok(());
        }
        let norm = (self.kernels.dot)(v, v).sqrt();
        if !norm.is_finite() || norm < 1.0e-20 {
            return Err(
                "a vector with (almost) zero length has no direction, so cosine \
                        distance is undefined for it"
                    .to_owned(),
            );
        }
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
        Ok(())
    }

    fn quantized(&self) -> Option<QuantForm> {
        Some(match self.kind {
            MetricKind::L2 => QuantForm::SquaredL2,
            MetricKind::Cosine | MetricKind::Dot => QuantForm::NegDot,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_rejects_bad_vectors() {
        assert!(validate_vector(&[1.0, 2.0], 2).is_ok());
        assert_eq!(
            validate_vector(&[1.0], 2),
            Err(VectorError::Dimension { got: 1, want: 2 })
        );
        assert_eq!(
            validate_vector(&[1.0, f32::NAN], 2),
            Err(VectorError::NotFinite { index: 1 })
        );
        assert_eq!(
            validate_vector(&[f32::INFINITY, 0.0], 2),
            Err(VectorError::NotFinite { index: 0 })
        );
        assert_eq!(
            validate_vector(&[f32::NEG_INFINITY, 0.0], 2),
            Err(VectorError::NotFinite { index: 0 })
        );
        assert_eq!(
            validate_vector(&[0.0, 1.0e16], 2),
            Err(VectorError::TooLarge { index: 1 })
        );
    }

    #[test]
    fn cosine_normalises_and_rejects_zero() {
        let m = Builtin::new(MetricKind::Cosine);
        let mut v = vec![3.0, 4.0];
        m.prepare(&mut v).unwrap();
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        assert!(m.prepare(&mut [0.0, 0.0]).is_err());
        assert!(m.distance(&v, &v).abs() < 1e-6);
    }

    #[test]
    fn names_round_trip() {
        for k in [MetricKind::L2, MetricKind::Cosine, MetricKind::Dot] {
            assert_eq!(MetricKind::parse(k.as_str()), Some(k));
        }
        assert_eq!(MetricKind::parse("manhattan"), None);
    }
}
