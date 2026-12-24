# altair

A vector search database in one Rust binary: an HNSW index with filters applied during the walk, a checksummed write-ahead log, atomic snapshots, an HTTP API, and a page that replays a real search through the graph.

![A search for one stored vector in 100 000 SIFT vectors, drawn layer by layer on the page served at `/`.](assets/walk.png)

*The page at `/`, replaying one search over 100 000 SIFT vectors. Each dot is a stored vector at its true distance from the query (the cross). The angle is only a hint. Everything drawn comes from the search's own trace.*

## Try it

The manifest declares Rust 1.89 as the minimum; it has only been built with 1.100.

```sh
cargo build --release

# 20 000 random 8-dimensional vectors, each with a group number
awk 'BEGIN{srand(1); for(i=0;i<20000;i++){printf "{\"id\":%d,\"vector\":[",i;
  for(j=0;j<8;j++) printf "%s%.4f",(j?",":""),rand();
  printf "],\"attrs\":{\"group\":%d}}\n", i%10}}' > vectors.jsonl

./target/release/altair create demo --dim 8
./target/release/altair load demo vectors.jsonl
./target/release/altair search demo --like 42 -k 5 --filter '{"group": 2}'
./target/release/altair serve demo        # http://127.0.0.1:7700/
```

The same over HTTP:

```sh
curl -s localhost:7700/v1/search -d '{"vector":[0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5],"k":3,"filter":{"group":{"$in":[1,2]}}}'
curl -s -X PUT localhost:7700/v1/vectors/99999 -d '{"vector":[0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5],"attrs":{"group":1}}'
curl -s -X DELETE localhost:7700/v1/vectors/99999
```

Routes: `GET /`, `GET /health`, `GET /v1/info`, `GET|PUT|DELETE /v1/vectors/{id}`, `POST /v1/batch`, `POST /v1/search`, `POST /v1/search/trace`, `POST /v1/checkpoint`, `POST /v1/compact`. A wrong request gets `{"error":{"code":"invalid_request","message":"..."}}` with a message that says what is wrong and where. To listen on another address, give a token of at least 16 characters (`--token-file`, or `ALTAIR_TOKEN`); the server refuses to start on a non-loopback address without one.

## How it works

```
 PUT / batch ──► validate ──► log (crc32 per record) ──► apply to index ──► fdatasync ──► ack
                                   │                           │
                  snapshot + new log (atomic rename)    in-memory HNSW graph
                                                              ▲
 search ──► filter ──► exact set of matching nodes ───────────┤  walk on 8-bit codes,
            (posting lists, no vectors read)                  │  rescore the best ef from f32
                         few matches ──► scan them exactly ───┘
```

- **Index.** HNSW with flat arrays: vectors, links and codes live in a few `Vec`s indexed by node number. An insert searches for its neighbours under a shared lock and then takes the exclusive lock briefly to link itself in, so searches continue during writes.
- **Distances.** L2, cosine and negated dot product. The kernels are chosen when the program starts: AVX2 with FMA where the CPU has it, portable code otherwise (`ALTAIR_SIMD=scalar` forces that).
- **Quantisation.** The walk can score 8-bit codes and then rescore the best `ef` candidates exactly from the full vectors. Returned distances are always exact.
- **Filters.** A filter is turned into the exact set of matching nodes using posting lists, before any distance is computed. The walk uses all nodes to navigate but admits only matching nodes to the result. If the set is small, the search scans it instead; if a walk runs over its budget, it falls back to the scan.
- **Durability.** One log record per write or batch. A checkpoint writes a snapshot to a temporary file, syncs it, renames it into place and starts a fresh log. On open, records already in the snapshot are skipped and a torn final record is cut off. Damage anywhere else is refused, not repaired silently.

[docs/DESIGN.md](docs/DESIGN.md) goes through each part in detail.

## Measured results

All figures: **100 000 vectors** (the first 100 000 of the SIFT1M base set, 128 dimensions, L2), the 1 000 official queries, k = 10, `m` = 16, `ef_construction` = 128. Intel Core i7-13620H, restricted to 6 threads on a machine that was shared with other work (load average 4.65 at the start of the run). One run; the numbers move by several percent between runs. Recall is against exact brute-force search over the raw vectors, computed by the benchmark itself.

Reproduce with `scripts/bench.sh` (downloads the 168 MB SIFT archive once; the run that produced these figures took 2 min 43 s after the build, with the data already on disk).

![Recall against queries per second](assets/recall-qps.svg)

| walk on | build | resident per vector | recall@10 | ef | queries/s, 1 thread | p50 | p99 |
|---|---|---|---|---|---|---|---|
| full vectors | 16.2 s | 803 B | 0.918 | 24 | 26 848 | 36 µs | 73 µs |
| full vectors | 16.2 s | 803 B | 0.974 | 48 | 15 736 | 62 µs | 124 µs |
| full vectors | 16.2 s | 803 B | 0.995 | 96 | 7 522 | 135 µs | 227 µs |
| 8-bit codes, exact rescore | 15.8 s | 935 B | 0.918 | 24 | 44 759 | 22 µs | 34 µs |
| 8-bit codes, exact rescore | 15.8 s | 935 B | 0.974 | 48 | 22 953 | 44 µs | 70 µs |
| 8-bit codes, exact rescore | 15.8 s | 935 B | 0.994 | 96 | 12 936 | 79 µs | 113 µs |

Builds used 6 threads. "Resident" is the growth of the process's resident memory per stored vector. A vector is 512 bytes by itself.

With ef = 64, six threads together answered 47 301 queries/s on full vectors and 64 744 queries/s on codes.

**Quantisation costs memory here.** The index keeps the 8-bit codes next to the `f32` vectors (it needs the vectors for exact rescoring), so memory goes up by about a sixth (803 B to 935 B), and in exchange the walk is 1.5 to 1.7 times faster at equal recall. It does not make the index smaller.

**SIMD.** Per distance at 128 dimensions: L2 on `f32` takes 19.4 ns in the portable kernel and 10.6 ns with AVX2; L2 on `u8` codes takes 39.7 ns and 7.4 ns. The same quantised search at ef = 64 on one thread: 9 983 queries/s with the portable kernels, 17 495 with AVX2.

### Filters

Each vector in this run carries four synthetic integer attributes, so that `s2`, `s10`, `s100`, `s1000` select 50%, 10%, 1% and 0.1% of the items. ef = 64. The exact answer is the brute-force nearest among the items that match.

| matching | items | auto chose | recall | queries/s | walk only: recall | walk only: queries/s | scan: queries/s |
|---|---|---|---|---|---|---|---|
| 50% | 50 023 | walk | 0.9958 | 7 195 | 0.9958 | 7 239 | 246 |
| 10% | 9 913 | scan | 1.0000 | 2 352 | 0.9999 | 2 475 | 2 722 |
| 1% | 968 | scan | 1.0000 | 48 099 | 1.0000 | 496 | 62 634 |
| 0.1% | 93 | scan | 1.0000 | 387 884 | 1.0000 | 56 | 435 349 |

"Walk only" forces the filtered walk with no budget and no fallback, so it shows that the walk itself stays correct at 0.1% (it just takes a long time). The attributes are unrelated to where a vector sits in space. A filter that picks a region of the space, such as "documents from this one customer", is harder for a graph walk and was not measured here.

### Deleting and updating

Delete 40% of the items and replace the vector of 30% of what is left (ef = 64, 8-bit codes):

| | live | deleted | recall@10 | queries/s |
|---|---|---|---|---|
| before compaction | 60 218 | 60 951 | 0.9935 | 9 538 |
| after compaction (9.3 s) | 60 218 | 0 | 0.9876 | 21 341 |

Compaction rebuilds the graph, so its recall is that of a new build with a retrained quantiser; here it came out slightly lower, and it doubles the speed. Searches keep running during compaction; writes wait.

### Crash test

`scripts/crash.sh` starts the real `altair serve`, drives it with concurrent writers (single upserts, deletes and multi-operation batches) while another thread triggers checkpoints and compactions, kills it with SIGKILL at a random moment, and then checks that every acknowledged write is present with the exact vector and attributes, that an operation in flight at the kill is either entirely applied or not at all, that a batch is not applied in part, and that `altair info --check` verifies every checksum on disk. One run of `scripts/crash.sh 200` (a debug-profile test build, 3 writer threads, 8-dimensional vectors) did 200 SIGKILLs, 290 637 acknowledged requests and 767 checkpoints or compactions, and found no acknowledged write missing and nothing corrupt. 597 requests were in flight at a kill and 212 of them turned out to have been applied, which is allowed. No kill left a torn log tail: a record is written with one `write` call, so a process kill rarely lands inside one. Torn tails are covered by other tests: the log's unit tests cut it at every byte offset and flip bits in its last record, the database tests reopen a log cut at every seventh offset, and `tests/cli.rs` appends half a record to a log and damages the middle of one, using the real binary.

**What this does not show.** SIGKILL stops the process but the operating system keeps what it had been given, so this test cannot tell whether `fdatasync` was called. Surviving power loss depends on `fsync`, which the default mode (`--fsync always`) does before acknowledging a write, and on the disk obeying it. The log's logic under lost writes is tested against a simulated disk that drops everything not yet synced. No real power cut was tried. With `--fsync never` an acknowledged write survives the process dying, not the machine.

## Extending: your own distance

A metric is a type with a name and a distance. [`examples/custom_metric.rs`](examples/custom_metric.rs) adds Manhattan distance in about 20 lines and checks its recall against brute force:

```sh
cargo run --release --example custom_metric
```

`Metric` has two optional hooks. `prepare` rewrites a vector on the way in (cosine uses it to normalise). `quantized` says the metric orders like squared L2 or negated dot product, so the walk may use 8-bit codes.

## Design decisions

- **Plain `hyper`, no web framework.** Ten routes do not need one, and every limit (header time, body size, concurrent requests) is set in one place.
- **Writes are serialised through a log.** Log order equals apply order, so replay gives the same index. The cost is that one process takes one writer at a time; a large batch is inserted in parallel inside that.
- **Deletes leave tombstones.** Removing a node would cut paths through the graph. Compaction rebuilds when a quarter of the nodes are dead.
- **The filter is evaluated to an exact set first.** That costs memory for posting lists but gives the match count up front, which is what makes the walk-or-scan decision possible.
- **One global quantiser scale.** Simple and fast; data with very uneven component ranges would want one per dimension.
- **Unsafe code is confined to `src/simd/x86.rs`.** The rest of the crate denies it. The AVX2 kernels are compared with the portable ones by property tests, including infinities and values of 1e15.

## Limits

- One collection per server. No replication, no sharding.
- Everything is in memory. The database is as large as its vectors, codes, links and posting lists; opening it reads the snapshot into RAM. The server accounts about 118 MB for the 100 000-vector, 128-dimension database used above.
- Writes are serialised; checkpoints and compaction block writers (not readers). Compaction needs room for a second copy of the graph.
- A write is visible to searches a moment before it is durable.
- Attributes are integers, booleans and strings (32 per vector). No floats, no text search.
- AVX2 only; other CPUs use the portable kernels and have not been measured. NEON is not implemented.
- The server speaks plain HTTP. The token travels unencrypted, so put TLS in front of it if it is reachable from anywhere you do not trust. There has been no independent security review.
- Opening a database replays only the log written since the last snapshot, but a snapshot is read whole. Opening 100 000 vectors from a log alone (no snapshot) rebuilds the graph and took about a minute and a half on the shared machine; `load` and a clean shutdown both leave a snapshot behind.
- Ids are integers up to 2^53 − 1, so they survive JSON.
- Benchmarks use 100 000 vectors, not a million. Nothing here is claimed for larger sets.

## Data and licence

The benchmark uses SIFT1M from the [TEXMEX corpora](http://corpus-texmex.irisa.fr/): H. Jégou, M. Douze, C. Schmid, "Product quantization for nearest neighbor search", IEEE TPAMI 2011. The authors have waived all copyright and related rights in it. `scripts/bench.sh` downloads it into `data/`, which git ignores; it is never committed.

Altair is released under either the MIT or the Apache-2.0 licence, at your option.
