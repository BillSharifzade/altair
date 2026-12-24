//! Altair: a vector search database.
#![deny(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod attrs;
pub mod codec;
pub mod db;
pub mod error;
pub mod filter;
pub mod frame;
pub mod index;
pub mod limits;
pub mod metric;
pub mod quant;
pub mod simd;
pub mod wal;

pub use error::{Error, Result};

#[cfg(test)]
pub(crate) mod testutil;
