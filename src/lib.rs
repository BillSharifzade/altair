//! Altair: a vector search database.
#![deny(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod attrs;
pub mod codec;
pub mod error;
pub mod filter;
pub mod index;
pub mod limits;
pub mod metric;
pub mod quant;
pub mod simd;

pub use error::{Error, Result};

#[cfg(test)]
pub(crate) mod testutil;
