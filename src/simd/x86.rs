//! AVX2 + FMA kernels. This is the only module in the crate that uses `unsafe`.
//!
//! Every `unsafe fn` here is `#[target_feature(enable = "avx2,fma")]`. They are
//! reachable only through the safe wrappers below, and the wrappers are
//! reachable only through [`kernels`], which returns `Some` after checking that
//! the CPU has both features.

#![allow(unsafe_code)]

use super::Kernels;
use std::arch::x86_64::{
    __m128i, __m256, __m256i, _mm_add_ps, _mm_cvtss_f32, _mm_loadu_si128, _mm_movehl_ps,
    _mm_shuffle_ps, _mm256_add_epi32, _mm256_add_ps, _mm256_castps256_ps128, _mm256_cvtepu8_epi16,
    _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_madd_epi16, _mm256_setzero_ps,
    _mm256_setzero_si256, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_sub_ps,
};

static AVX2: Kernels = Kernels {
    name: "avx2+fma",
    l2: l2,
    dot: dot,
    l2_u8: l2_u8,
    dot_u8: dot_u8,
};

/// The AVX2 kernels, when the running CPU can execute them.
pub(super) fn kernels() -> Option<&'static Kernels> {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        Some(&AVX2)
    } else {
        None
    }
}

// The wrappers below are only stored in `AVX2`, which `kernels` hands out
// after the feature check, so the `unsafe` calls cannot reach a CPU without
// AVX2 and FMA.

fn l2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    // SAFETY: AVX2 and FMA were detected before `AVX2` could be obtained, and
    // both slices have at least `n` elements.
    unsafe { l2_impl(a.as_ptr(), b.as_ptr(), n) }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    // SAFETY: as for `l2`.
    unsafe { dot_impl(a.as_ptr(), b.as_ptr(), n) }
}

fn l2_u8(a: &[u8], b: &[u8]) -> u32 {
    let n = a.len().min(b.len());
    // SAFETY: as for `l2`.
    unsafe { u8_impl::<true>(a.as_ptr(), b.as_ptr(), n) }
}

fn dot_u8(a: &[u8], b: &[u8]) -> u32 {
    let n = a.len().min(b.len());
    // SAFETY: as for `l2`.
    unsafe { u8_impl::<false>(a.as_ptr(), b.as_ptr(), n) }
}

/// Sum the eight lanes of `v`.
#[target_feature(enable = "avx2,fma")]
fn hsum(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ps(s, _mm_shuffle_ps::<0b01>(s, s));
    _mm_cvtss_f32(s)
}

/// # Safety
/// The CPU must support AVX2 and FMA, and `a` and `b` must each point to `n`
/// readable `f32` values.
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_impl(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`, so both 8-lane loads stay inside the slices.
        let (d0, d1) = unsafe {
            (
                _mm256_sub_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i))),
                _mm256_sub_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8))),
            )
        };
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        i += 16;
    }
    if i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let d = unsafe { _mm256_sub_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i))) };
        acc0 = _mm256_fmadd_ps(d, d, acc0);
        i += 8;
    }
    let mut sum = hsum(_mm256_add_ps(acc0, acc1));
    while i < n {
        // SAFETY: `i < n`.
        let d = unsafe { *a.add(i) - *b.add(i) };
        sum += d * d;
        i += 1;
    }
    sum
}

/// # Safety
/// Same contract as [`l2_impl`].
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_impl(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`, so both 8-lane loads stay inside the slices.
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 8)),
                _mm256_loadu_ps(b.add(i + 8)),
                acc1,
            );
        }
        i += 16;
    }
    if i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
        }
        i += 8;
    }
    let mut sum = hsum(_mm256_add_ps(acc0, acc1));
    while i < n {
        // SAFETY: `i < n`.
        sum += unsafe { *a.add(i) * *b.add(i) };
        i += 1;
    }
    sum
}

/// Sum of squared differences (`SQUARED_DIFF`) or of products of `u8` codes.
///
/// # Safety
/// The CPU must support AVX2, and `a` and `b` must each point to `n` readable
/// bytes.
#[target_feature(enable = "avx2,fma")]
unsafe fn u8_impl<const SQUARED_DIFF: bool>(a: *const u8, b: *const u8, n: usize) -> u32 {
    let mut acc: __m256i = _mm256_setzero_si256();
    let mut i = 0;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`, so each 16-byte load stays inside the slices.
        let (va, vb) = unsafe {
            (
                _mm256_cvtepu8_epi16(_mm_loadu_si128(a.add(i).cast::<__m128i>())),
                _mm256_cvtepu8_epi16(_mm_loadu_si128(b.add(i).cast::<__m128i>())),
            )
        };
        let prod = if SQUARED_DIFF {
            let d = _mm256_sub_epi16(va, vb);
            _mm256_madd_epi16(d, d)
        } else {
            _mm256_madd_epi16(va, vb)
        };
        acc = _mm256_add_epi32(acc, prod);
        i += 16;
    }
    let mut lanes = [0i32; 8];
    // SAFETY: `lanes` is 32 writable bytes and the store is unaligned.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), acc) };
    // Lane values are sums of at most `n / 16 * 2` products below 2^17.
    let mut sum: u32 = lanes.iter().map(|&l| l.cast_unsigned()).sum();
    while i < n {
        // SAFETY: `i < n`.
        let (x, y) = unsafe { (u32::from(*a.add(i)), u32::from(*b.add(i))) };
        sum += if SQUARED_DIFF {
            let d = x.abs_diff(y);
            d * d
        } else {
            x * y
        };
        i += 1;
    }
    sum
}
