# Testing

`cargo test` runs 96 tests: unit and property tests in the library, and integration tests that start the real binary (`tests/api.rs`, `tests/cli.rs`, `tests/crash.rs`). Integration tests use ports 21300 to 21319.

| where | what it covers |
|---|---|
| `src/simd` | AVX2 kernels against portable code and an `f64` reference, including infinities, NaN and values of 1e15; empty and mismatched lengths |
| `src/index/tests.rs` | recall for every metric with and without codes, filters correct to 0.1%, a forced walk never returns a wrong item, delete and update then compact, concurrent readers and writers, a model-based property test |
| `src/filter.rs`, `src/attrs.rs` | the filter engine against a naive evaluator on random filters; limits on depth and size |
| `src/wal.rs`, `src/frame.rs` | the log cut at every byte offset, bit flips in the tail, damage mid-log, sequence gaps, group commit, and random histories on a simulated disk that drops unsynced bytes |
| `src/db.rs` | reopening with and without a checkpoint, a crash between snapshot and log switch, a failure injected at each step of a checkpoint, a failed log sync, flipped snapshot bits |
| `tests/api.rs` | every route, error messages, body and header limits, tokens, cross-site and rebinding requests, HEAD |
| `tests/cli.rs` | the commands, a torn log tail and mid-log damage with the real binary, a second process refused |
| `tests/crash.rs` | SIGKILL of the real server, below |

## The SIGKILL test

`scripts/crash.sh` starts the real `altair serve`, drives it with concurrent writers (single upserts, deletes and multi-operation batches) while another thread triggers checkpoints and compactions, kills it with SIGKILL at a random moment, and then checks that every acknowledged write is present with the exact vector and attributes, that an operation in flight at the kill is either entirely applied or not at all, that a batch is not applied in part, that 40 stored vectors are each found by an exact scan and at least 36 of them by a walk, and that `altair info --check` verifies every checksum on disk. One run of `scripts/crash.sh 200` (a debug-profile test build, 3 writer threads, 8-dimensional vectors) did 200 SIGKILLs, 290 637 acknowledged requests and 767 checkpoints or compactions, and found no acknowledged write missing and nothing corrupt. 597 requests were in flight at a kill and 212 of them turned out to have been applied, which is allowed. No kill left a torn log tail: a record is written with one `write` call, so a process kill rarely lands inside one. Torn tails are covered by other tests: the log's unit tests cut it at every byte offset and flip bits in its last record, the database tests reopen a log cut at every seventh offset, and `tests/cli.rs` appends half a record to a log and damages the middle of one, using the real binary.

**What this does not show.** SIGKILL stops the process but the operating system keeps what it had been given, so this test cannot tell whether `fdatasync` was called. Surviving power loss depends on `fsync`, which the default mode (`--fsync always`) does before acknowledging a write, and on the disk obeying it. The log's logic under lost writes is tested against a simulated disk that drops everything not yet synced. No real power cut was tried. With `--fsync never` an acknowledged write survives the process dying, not the machine.
