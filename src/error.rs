//! The error type shared by the library.

use crate::metric::VectorError;
use std::io;

/// Anything that can go wrong in the database.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The caller sent something that is not acceptable. Safe to show to the caller.
    #[error("{0}")]
    Invalid(String),
    /// A vector was refused.
    #[error(transparent)]
    Vector(#[from] VectorError),
    /// No vector has this id.
    #[error("no vector with id {0}")]
    NotFound(u64),
    /// The index holds as many nodes as it may.
    #[error(
        "the index is full: {nodes} nodes stored (limit {limit}), {deleted} of them deleted; \
         compact it or raise max_nodes"
    )]
    Full {
        /// Nodes stored, live or deleted.
        nodes: usize,
        /// Configured limit.
        limit: usize,
        /// Of those, how many are deleted.
        deleted: usize,
    },
    /// Stored data failed a checksum or a structural check.
    #[error("{what} is corrupt: {detail}")]
    Corrupt {
        /// Which file or structure.
        what: &'static str,
        /// What was wrong.
        detail: String,
    },
    /// An earlier internal failure left the database unable to promise durability, so it
    /// refuses writes until it is restarted and recovers from what is on disk.
    #[error("the database hit an internal error earlier and refuses writes; restart it to recover")]
    Failed,
    /// The database directory is in use by another process.
    #[error("{0} is locked by another altair process")]
    Locked(String),
    /// An operating-system error, with context.
    #[error("{context}: {source}")]
    Io {
        /// What was being done.
        context: String,
        /// The underlying error.
        #[source]
        source: io::Error,
    },
}

impl Error {
    /// Build an [`Error::Invalid`].
    pub fn invalid(msg: impl Into<String>) -> Self {
        Error::Invalid(msg.into())
    }

    /// Build an [`Error::Corrupt`].
    pub fn corrupt(what: &'static str, detail: impl Into<String>) -> Self {
        Error::Corrupt {
            what,
            detail: detail.into(),
        }
    }

    /// Wrap an I/O error with a description of what was being attempted.
    pub fn io(context: impl Into<String>, source: io::Error) -> Self {
        Error::Io {
            context: context.into(),
            source,
        }
    }
}

/// Result alias for the library.
pub type Result<T, E = Error> = std::result::Result<T, E>;
