//! Altair: a vector search database.
#![deny(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod attrs;
pub mod bench;
pub mod cli;
pub mod codec;
pub mod db;
pub mod demo;
pub mod error;
pub mod filter;
pub mod frame;
pub mod fvecs;
pub mod index;
pub mod limits;
pub mod metric;
pub mod quant;
pub mod server;
pub mod simd;
pub mod style;
pub mod svg;
pub mod wal;

pub use error::{Error, Result};

#[cfg(test)]
pub(crate) mod testutil;
