//! Distance kernels, chosen at run time.
//!
//! Every kernel exists in a portable scalar form. On x86-64 an AVX2 + FMA form
//! is selected when the CPU reports both features. The two are compared by
//! property tests in this module. All `unsafe` code in the crate lives in
//! [`x86`].

use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
mod x86;

/// A set of distance kernels that agree with each other up to rounding.
#[derive(Clone, Copy)]
pub struct Kernels {
    /// Name of the instruction set the kernels use.
    pub name: &'static str,
    /// Squared Euclidean distance between two `f32` vectors.
    pub l2: fn(&[f32], &[f32]) -> f32,
    /// Inner product of two `f32` vectors.
    pub dot: fn(&[f32], &[f32]) -> f32,
    /// Sum of squared differences of two `u8` code vectors.
    pub l2_u8: fn(&[u8], &[u8]) -> u32,
    /// Inner product of two `u8` code vectors.
    pub dot_u8: fn(&[u8], &[u8]) -> u32,
}

impl std::fmt::Debug for Kernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kernels").field("name", &self.name).finish()
    }
}

static SCALAR: Kernels = Kernels {
    name: "scalar",
    l2: l2_scalar,
    dot: dot_scalar,
    l2_u8: l2_u8_scalar,
    dot_u8: dot_u8_scalar,
};

impl Kernels {
    /// The portable kernels.
    #[must_use]
    pub fn scalar() -> &'static Kernels {
        &SCALAR
    }

    /// The fastest kernels this CPU supports. Setting `ALTAIR_SIMD=scalar`
    /// forces the portable ones.
    #[must_use]
    pub fn detect() -> &'static Kernels {
        static CHOSEN: OnceLock<&'static Kernels> = OnceLock::new();
        CHOSEN.get_or_init(|| {
            if std::env::var("ALTAIR_SIMD").is_ok_and(|v| v == "scalar") {
                return &SCALAR;
            }
            Self::accelerated().unwrap_or(&SCALAR)
        })
    }

    /// The SIMD kernels, if this CPU supports them.
    #[must_use]
    pub fn accelerated() -> Option<&'static Kernels> {
        #[cfg(target_arch = "x86_64")]
        {
            x86::kernels()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            None
        }
    }
}

const LANES: usize = 8;

/// Squared Euclidean distance, portable form. Eight independent accumulators
/// let the compiler vectorise the loop without changing the result.
#[must_use]
pub fn l2_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; LANES];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..LANES {
            let d = x[i] - y[i];
            acc[i] += d * d;
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        let d = x - y;
        sum += d * d;
    }
    sum
}

/// Inner product, portable form.
#[must_use]
pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; LANES];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..LANES {
            acc[i] += x[i] * y[i];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        sum += x * y;
    }
    sum
}

/// Sum of squared differences of code vectors. Exact for up to 33 000 codes.
#[must_use]
pub fn l2_u8_scalar(a: &[u8], b: &[u8]) -> u32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = u32::from(x.abs_diff(y));
            d * d
        })
        .sum()
}

/// Inner product of code vectors. Exact for up to 33 000 codes.
#[must_use]
pub fn dot_u8_scalar(a: &[u8], b: &[u8]) -> u32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| u32::from(x) * u32::from(y))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn all() -> Vec<&'static Kernels> {
        let mut v = vec![Kernels::scalar()];
        v.extend(Kernels::accelerated());
        v
    }

    /// Reference in f64, one term at a time.
    fn ref_l2(a: &[f32], b: &[f32]) -> (f64, f64) {
        let mut s = 0f64;
        let mut mag = 0f64;
        for (x, y) in a.iter().zip(b) {
            let d = f64::from(*x) - f64::from(*y);
            s += d * d;
            mag += d * d;
        }
        (s, mag)
    }

    fn ref_dot(a: &[f32], b: &[f32]) -> (f64, f64) {
        let mut s = 0f64;
        let mut mag = 0f64;
        for (x, y) in a.iter().zip(b) {
            let t = f64::from(*x) * f64::from(*y);
            s += t;
            mag += t.abs();
        }
        (s, mag)
    }

    fn pair(max_len: usize, range: f32) -> impl Strategy<Value = (Vec<f32>, Vec<f32>)> {
        (0..max_len).prop_flat_map(move |n| {
            (
                prop::collection::vec(-range..range, n),
                prop::collection::vec(-range..range, n),
            )
        })
    }

    proptest! {
        #[test]
        fn f32_kernels_agree_with_reference((a, b) in pair(300, 1000.0)) {
            for k in all() {
                let (want, mag) = ref_l2(&a, &b);
                let got = f64::from((k.l2)(&a, &b));
                prop_assert!((got - want).abs() <= 1e-5 * mag + 1e-6, "{} l2 {got} vs {want}", k.name);
                let (want, mag) = ref_dot(&a, &b);
                let got = f64::from((k.dot)(&a, &b));
                prop_assert!((got - want).abs() <= 1e-5 * mag + 1e-6, "{} dot {got} vs {want}", k.name);
            }
        }

        #[test]
        fn simd_matches_scalar_on_tiny_and_huge_values((a, b) in pair(70, 1.0e18)) {
            let s = Kernels::scalar();
            for k in all() {
                // Squares of 1e18 overflow f32 to infinity; both must say so.
                let (x, y) = ((k.l2)(&a, &b), (s.l2)(&a, &b));
                prop_assert!(x == y || (x - y).abs() <= 1e-4 * y.abs() || (x.is_infinite() && y.is_infinite()),
                    "{} l2 {x} vs {y}", k.name);
            }
        }

        #[test]
        fn u8_kernels_are_exact(
            (a, b) in (0usize..600).prop_flat_map(|n| (
                prop::collection::vec(any::<u8>(), n),
                prop::collection::vec(any::<u8>(), n),
            ))
        ) {
            for k in all() {
                prop_assert_eq!((k.l2_u8)(&a, &b), l2_u8_scalar(&a, &b), "{}", k.name);
                prop_assert_eq!((k.dot_u8)(&a, &b), dot_u8_scalar(&a, &b), "{}", k.name);
            }
        }

        /// Non-finite inputs are rejected at the API, but the kernels must
        /// still treat them identically if one ever reaches them.
        #[test]
        fn non_finite_inputs_behave_the_same(
            (mut a, b) in pair(100, 100.0),
            pos in any::<prop::sample::Index>(),
            which in 0u8..4,
        ) {
            prop_assume!(!a.is_empty());
            let i = pos.index(a.len());
            a[i] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0][which as usize];
            let s = Kernels::scalar();
            // Rounding grows with the terms, not with their sum: an inner
            // product can cancel to almost nothing.
            let (l2_mag, dot_mag) = (ref_l2(&a, &b).1, ref_dot(&a, &b).1);
            for k in all() {
                for (x, y, mag) in [
                    ((k.l2)(&a, &b), (s.l2)(&a, &b), l2_mag),
                    ((k.dot)(&a, &b), (s.dot)(&a, &b), dot_mag),
                ] {
                    let near = x.is_finite()
                        && y.is_finite()
                        && (f64::from(x) - f64::from(y)).abs() <= 1e-5 * mag + 1e-6;
                    prop_assert!(
                        (x.is_nan() && y.is_nan()) || x == y || near,
                        "{} {x} vs {y} with {}", k.name, a[i]
                    );
                }
            }
        }
    }

    #[test]
    fn detection_reports_a_name() {
        assert!(!Kernels::detect().name.is_empty());
    }

    #[test]
    fn empty_and_mismatched_lengths_do_not_panic() {
        for k in all() {
            assert_eq!((k.l2)(&[], &[]), 0.0);
            assert_eq!((k.l2)(&[1.0, 2.0], &[1.0]), 0.0);
            assert_eq!((k.dot_u8)(&[1, 2, 3], &[4]), 4);
        }
    }
}
