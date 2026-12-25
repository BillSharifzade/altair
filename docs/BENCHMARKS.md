# Benchmarks

Every figure here comes from `scripts/bench.sh`, which runs `altair bench` three times and merges the results with `altair bench --report`. The README holds the headline table and the chart; this file has the rest.

**Conditions.** 100 000 vectors (the first 100 000 of the SIFT1M base set, 128 dimensions, L2), the 1 000 official queries, k = 10, `m` = 16, `ef_construction` = 128. Intel Core i7-13620H restricted to 10 threads, with no other program using more than a few percent of the CPU. One run; the numbers move by several percent between runs. Recall is against exact brute-force search over the raw vectors, computed by the benchmark itself, with ties counted as hits.

## Distance kernels

Per distance at 128 dimensions: L2 on `f32` takes 17.0 ns in the portable kernel and 8.8 ns with AVX2; L2 on `u8` codes takes 33.2 ns and 6.3 ns. The same quantised search at ef = 64 on one thread: 9 169 queries/s with the portable kernels, 19 619 with AVX2.

## Filters

Each vector in this run carries four synthetic integer attributes, so that `s2`, `s10`, `s100`, `s1000` select 50%, 10%, 1% and 0.1% of the items. ef = 64. The exact answer is the brute-force nearest among the items that match.

| matching | items | auto chose | recall | queries/s | walk only: recall | walk only: queries/s | scan: queries/s |
|---|---|---|---|---|---|---|---|
| 50% | 50 023 | walk | 0.9955 | 10 162 | 0.9955 | 11 726 | 413 |
| 10% | 9 913 | scan | 1.0000 | 4 116 | 1.0000 | 3 909 | 4 165 |
| 1% | 968 | scan | 1.0000 | 64 860 | 1.0000 | 543 | 69 751 |
| 0.1% | 93 | scan | 1.0000 | 436 706 | 1.0000 | 75 | 453 214 |

"Walk only" forces the filtered walk with no budget and no fallback, so it shows that the walk itself stays correct at 0.1% (it just takes a long time). The attributes are unrelated to where a vector sits in space. A filter that picks a region of the space, such as "documents from this one customer", is harder for a graph walk and was not measured here.

## Deleting and updating

Delete 40% of the items and replace the vector of 30% of what is left (ef = 64, 8-bit codes):

| | live | deleted | recall@10 | queries/s |
|---|---|---|---|---|
| before compaction | 60 218 | 60 951 | 0.9932 | 9 317 |
| after compaction (6.0 s) | 60 218 | 0 | 0.9880 | 29 036 |

Compaction rebuilds the graph, so its recall is that of a new build with a retrained quantiser; here it came out slightly lower, and searches are three times as fast. Searches keep running during compaction; writes wait.
