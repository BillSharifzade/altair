# altair

A vector search database in one Rust binary: an HNSW index with filters applied during the walk, a checksummed write-ahead log, atomic snapshots, an HTTP API, and a page that replays a real search through the graph.

![A search for one stored vector in 100 000 SIFT vectors, drawn layer by layer on the page served at `/`.](assets/walk.png)

*The page at `/`, replaying one search. Each dot is a stored vector at its true distance from the query (the cross); the angle is only a hint. Everything drawn comes from the search's own trace.*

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

Other routes: `GET /v1/info`, `GET /v1/vectors/{id}`, `POST /v1/batch`, `POST /v1/search/trace`, `POST /v1/checkpoint`, `POST /v1/compact`. A wrong request gets `{"error":{"code":"invalid_request","message":"..."}}` saying what is wrong and where.

The server binds to 127.0.0.1. To listen elsewhere, give it a token of at least 16 characters (`--token-file`, or `ALTAIR_TOKEN`); it refuses to start otherwise. It also refuses requests whose `Host` is not `localhost`, an IP address or a name given with `--allow-host`, and browser requests from another origin, so a web page you visit cannot use it.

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

- **Index.** HNSW over flat arrays. An insert finds its neighbours under a shared lock and links itself in under a brief exclusive one, so searches continue during writes.
- **Distances.** L2, cosine and negated dot product. AVX2 kernels are chosen at start-up where the CPU has them; `ALTAIR_SIMD=scalar` forces the portable ones.
- **Quantisation.** The walk can score 8-bit codes, then the best `ef` candidates are rescored exactly from the full vectors. Returned distances are always exact.
- **Filters.** A filter becomes the exact set of matching nodes via posting lists, before any distance is computed. The walk navigates through all nodes but admits only matching ones. A small set is scanned instead, and a walk over its budget falls back to the scan.
- **Durability.** One log record per write or batch. A checkpoint writes a snapshot, renames it into place and starts a fresh log. On open, a torn final record is cut off; damage anywhere else is refused, not repaired silently.

[docs/DESIGN.md](docs/DESIGN.md) goes through each part in detail.

## Measured results

**100 000 vectors** (the first 100 000 of the SIFT1M base set, 128 dimensions, L2), the 1 000 official queries, k = 10. Intel Core i7-13620H, 10 threads, otherwise idle. One run; expect several percent of variation. Recall is against exact brute-force search over the raw vectors, computed by the benchmark.

Reproduce with `scripts/bench.sh`. It downloads the 168 MB SIFT archive once and takes about three minutes after the build.

![Recall against queries per second](assets/recall-qps.svg)

| walk on | build | resident per vector | recall@10 | ef | queries/s, 1 thread | p50 | p99 |
|---|---|---|---|---|---|---|---|
| full vectors | 3.6 s | 853 B | 0.920 | 24 | 30 855 | 32 µs | 53 µs |
| full vectors | 3.6 s | 853 B | 0.974 | 48 | 18 849 | 54 µs | 87 µs |
| full vectors | 3.6 s | 853 B | 0.995 | 96 | 10 292 | 97 µs | 147 µs |
| 8-bit codes, exact rescore | 4.2 s | 995 B | 0.920 | 24 | 37 212 | 26 µs | 40 µs |
| 8-bit codes, exact rescore | 4.2 s | 995 B | 0.975 | 48 | 24 446 | 41 µs | 59 µs |
| 8-bit codes, exact rescore | 4.2 s | 995 B | 0.994 | 96 | 14 216 | 70 µs | 102 µs |

Builds used 10 threads. "Resident" is the growth of the process's resident memory per stored vector; a vector alone is 512 bytes. With ef = 64, ten threads together answered 82 311 queries/s on full vectors and 108 399 on codes.

**Quantisation costs memory here.** The index keeps the 8-bit codes next to the `f32` vectors, which it needs for exact rescoring, so memory goes up by about a sixth and the walk gets 1.2 to 1.4 times faster at equal recall. It does not make the index smaller.

More in [docs/BENCHMARKS.md](docs/BENCHMARKS.md):

- **Filters.** At 50%, 10%, 1% and 0.1% of items matching, recall is 0.996 to 1.000. The automatic choice is a walk at 50% and an exact scan below that. The attributes are unrelated to where a vector sits in space, which makes this easier than a filter that picks a region; that case was not measured.
- **Deleting and updating.** After deleting 40% and replacing the vector of 30% of the rest, recall@10 is 0.993 before compaction and 0.988 after.
- **SIMD.** One L2 distance at 128 dimensions takes 8.8 ns with AVX2 and 17.0 ns in the portable kernel; on 8-bit codes, 6.3 ns and 33.2 ns.

### Crash test

`scripts/crash.sh` kills the real server with SIGKILL at random moments while writers, checkpoints and compactions run, then checks every acknowledged write and every checksum on disk. One run of 200 kills (290 637 acknowledged requests) lost nothing. The method and the torn-log tests are in [docs/TESTING.md](docs/TESTING.md).

**What this does not show.** SIGKILL stops the process but the operating system keeps what it had been given, so this test cannot tell whether `fdatasync` was called. Surviving power loss depends on `fsync`, which the default mode (`--fsync always`) does before acknowledging a write, and on the disk obeying it. The log's logic under lost writes is tested against a simulated disk that drops everything not yet synced. No real power cut was tried. With `--fsync never` an acknowledged write survives the process dying, not the machine.

## Extending: your own distance

A metric is a type with a name and a distance. [`examples/custom_metric.rs`](examples/custom_metric.rs) adds Manhattan distance and checks its recall against brute force:

```sh
cargo run --release --example custom_metric
```

Two optional hooks, `prepare` and `quantized`, are described in [docs/DESIGN.md](docs/DESIGN.md#metric-extension).

## Design decisions

- **Plain `hyper`, no web framework.** Ten routes do not need one, and every limit is set in one place.
- **One serialised writer.** Log order equals apply order, so replay gives the same index. Large batches are inserted in parallel inside that.
- **Deletes leave tombstones** until compaction, because removing a node would cut paths through the graph.
- **One global quantiser scale.** Simple and fast; data with very uneven component ranges would want one per dimension.
- **`unsafe` only in `src/simd/x86.rs`.** The AVX2 kernels are checked against the portable ones by property tests, including infinities and values of 1e15.

## Limits

- One collection per server; no replication or sharding. Ids are integers up to 2^53 − 1.
- The walk is approximate, even for a vector that is stored: of 5 000 random 32-dimensional vectors searched for by their own value, it missed 2 with ef = 64 and 1 with ef = 400. `"strategy": "scan"` is exact.
- Everything is in memory: about 118 MB for the 100 000-vector database above.
- Writes are serialised; checkpoints and compaction block writers (not readers). Compaction needs room for a second copy of the graph.
- A write is visible to searches a moment before it is durable.
- Attributes are integers, booleans and strings (32 per vector). No floats, no text search.
- AVX2 only; other CPUs use the portable kernels and have not been measured. NEON is not implemented.
- Plain HTTP only: the token travels unencrypted, so put TLS in front of it on any network you do not trust. There has been no independent security review.
- Opening from a log alone rebuilds the graph: 100 000 vectors written in batches of 1 000 took 5.5 seconds on 10 threads. `load` and a clean shutdown leave a snapshot, which opens much faster.
- Benchmarks use 100 000 vectors; nothing is claimed for larger sets.

## Data and licence

The benchmark uses SIFT1M from the [TEXMEX corpora](http://corpus-texmex.irisa.fr/): H. Jégou, M. Douze, C. Schmid, "Product quantization for nearest neighbor search", IEEE TPAMI 2011. The authors have waived all copyright and related rights in it. `scripts/bench.sh` downloads it into `data/`, which git ignores; it is never committed.

Altair is released under either the MIT or the Apache-2.0 licence, at your option.
