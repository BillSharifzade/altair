//! Synthetic metadata used by the benchmark and by `load --demo-attrs`.
//!
//! Each id gets four integer attributes drawn from a hash of the id, so they
//! are unrelated to where the vector lies. `s2 == 0` matches about 50% of the
//! items, `s10 == 0` about 10%, `s100 == 0` about 1%, `s1000 == 0` about 0.1%.

use crate::attrs::{Attrs, Scalar};

fn hash(id: u64) -> u64 {
    let mut z = id.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The attributes of item `id`.
#[must_use]
pub fn attrs(id: u64) -> Attrs {
    let h = hash(id);
    let part = |shift: u32, m: u64| Scalar::Int(((h >> shift) % m) as i64);
    vec![
        ("s10".to_owned(), part(8, 10)),
        ("s100".to_owned(), part(16, 100)),
        ("s1000".to_owned(), part(28, 1000)),
        ("s2".to_owned(), part(48, 2)),
    ]
}

/// The attribute name and the share of items matched by `name == 0`.
pub const SELECTIVITIES: [(&str, f64); 4] =
    [("s2", 0.5), ("s10", 0.1), ("s100", 0.01), ("s1000", 0.001)];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_are_close_to_their_names() {
        let n = 100_000u64;
        for (name, share) in SELECTIVITIES {
            let hits = (0..n)
                .filter(|&i| {
                    attrs(i)
                        .iter()
                        .any(|(k, v)| k == name && *v == Scalar::Int(0))
                })
                .count() as f64;
            let got = hits / n as f64;
            assert!(
                (got - share).abs() < share * 0.2,
                "{name}: {got} vs {share}"
            );
        }
    }
}
