//! Bounds on everything that arrives from outside.

/// Most results one search may ask for.
pub const MAX_K: usize = 1000;
/// Largest candidate-list width a search may use.
pub const MAX_EF: usize = 10_000;
/// Most operations in one batch.
pub const MAX_BATCH: usize = 10_000;
/// Largest id, so that JSON clients that use doubles keep ids exact.
pub const MAX_ID: u64 = (1 << 53) - 1;
/// Largest request body, in bytes.
pub const MAX_BODY: usize = 32 * 1024 * 1024;
