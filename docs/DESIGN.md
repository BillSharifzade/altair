# Design

Altair keeps one HNSW graph in memory, makes every change durable through a
write-ahead log, and bounds the log with atomic snapshots. This document records
what each part does, why it was built that way, and where it stops.

## The graph

The index is a hierarchical navigable small-world graph (Malkov and Yashunin).
A node draws its top layer as `floor(-ln(u) / ln m)` for a uniform `u`, capped at 15, so each layer holds about `1/m` of the one below.
A search enters at the top, moves greedily down to layer 1, then runs a
best-first search of width `ef` on layer 0.

Layout is flat. Vectors, 8-bit codes, levels, ids and layer-0 links are
separate `Vec`s indexed by node number; layer-0 links use a fixed stride of
`2m + 1` words (a count, then the neighbours). Layers above 0 hold few nodes and
live in a second arena. A walk therefore reads one contiguous slot per node and
never follows a pointer.

Neighbour selection uses the heuristic of the paper: a candidate is kept only if
it is closer to the new node than to every neighbour already kept. When a
neighbour's list overflows, the same rule prunes it.

### Concurrency

The graph sits behind one `RwLock`. A search holds it shared. An insert is
split in two:

1. **Plan**, under the shared lock: search for the new node's neighbours at each
   layer. This is nearly all of the work.
2. **Commit**, under the exclusive lock: append the node, write its links, add
   the reverse links and prune. This touches `m` to `2m` lists and is short.

Many inserts can plan at once while searches run. Two inserts that plan at the
same moment do not see each other, so each also looks, at commit time, at the
nodes added since its plan was made (up to the last 1024) and lets those that
would have made its neighbour list compete for a place under the usual selection
rule. This keeps recall where one-at-a-time insertion puts it, however many
threads insert.

A batch of 64 or more upserts uses several threads, and each thread takes
items eight at a time. For a group it plans every item (each plan under its
own short shared lock, so a waiting writer never waits for more than one plan),
then links the whole group under one exclusive hold. A group member also
competes for neighbours with the members planned before it, which are not in
the graph yet. This hands the lock over once per eight items instead of once per
item. Handing it over is the expensive part on a loaded machine, because a
thread that loses its CPU while others queue for the lock stalls them all. The
first 1000 nodes of a batch are inserted one at a time, since in a tiny graph
every node shapes the next one's neighbourhood. With one thread the order is
fixed and the result is deterministic.

Measured with alternating runs on a machine under other load, 6 threads on 6 CPUs
(a throwaway probe, not part of the repository): building 100 000 SIFT vectors took
6.0 s with groups of 8 against 16 s with one lock hold per item, and recall@10 at
ef 24, 48 and 96 stayed within 0.001. With 30 000 vectors inserted while another
thread searched, the median exclusive hold went from under 8 µs to under 66 µs and
the longest from about 0.6 ms to between 0.8 and 1.5 ms. Searches got faster all
the same, because writers take the lock far less often: median latency 0.56 ms to
0.23 ms, 99th percentile 2.9 to 3.8 ms down to 0.8 to 0.9 ms.

A graph can be replaced by compaction. Plans carry an epoch and are discarded if
it changed.

### Deletes and updates

A delete clears the node from the live set and from every posting list, and sets
a tombstone bit. The node stays in the graph, because removing it would cut the
paths that run through it. Walks pass through tombstones but never return them.
An update is a delete followed by an insert under the same external id, done in
one exclusive section so a concurrent search sees the old item or the new one.

Tombstones cost memory and walk time. Compaction rebuilds the graph from live
nodes, keeping each node's level. It runs on request, when the log asks for it,
or when a quarter of the nodes are tombstones. Searches continue on the old graph
while the new one is built; writers wait. It needs memory for a second copy.

## Quantisation

With `quantize` on, the index keeps an 8-bit code per component next to the
`f32` vector. One affine map (`min`, `scale`) is shared by all components; it is
learned from the stored vectors with the lowest and highest 0.1% clipped, once
there are 1024 vectors, and again at every compaction.

The walk scores codes with integer kernels. Squared L2 on codes is the
squared L2 of the originals times `scale²`. The inner product needs the code
sums, which are stored with each node: `-(s²·Σab + m·s·(Σa+Σb) + d·m²)`. The
walk only needs scores that order candidates correctly. The `ef` candidates it
finds are then rescored from the full vectors, and those exact distances are
what a caller sees. Quantisation error can therefore cost recall by dropping a
true neighbour from the candidates, but it never changes a returned distance.

This design stores both forms, so it uses about a quarter *more* memory per
vector, not less. What it buys is speed: the walk reads a quarter of the bytes.
Dropping the full vectors from RAM would save memory but would put a disk read
into every rescore; that is not built.

A shared scale is a compromise. Data whose components have very different ranges
loses precision in the narrow ones. A scale per dimension would need a weighted
kernel.

## Filters

A filter is parsed into a small tree (`$and`, `$or`, `$not`, equality, `$in`,
integer ranges, `$exists`). It is evaluated **without looking at any vector**,
against posting lists: for each attribute value a compressed bitmap of the nodes
that hold it, plus an ordered map for integer attributes so ranges are unions of
a few lists. The result is the exact set of live nodes that match.

Knowing the set gives two things. It gives the match count before any distance
is computed, and it gives the walk a constant-time test of membership.

The walk uses every node to navigate but lets only matching nodes into the result
list, and it stops when the best unexplored candidate is worse than the worst
of `ef` matches. This is a filter applied during the walk: a restrictive filter
makes the walk go further, and no result is thrown away afterwards.

The cost of that grows as the filter gets narrower: about `ef · 2m · live/matches`
distance evaluations. A scan of the matches costs `matches`. The search takes the
scan when `matches ≤ 2·sqrt(ef · 2m · live)`, which is where the two costs meet
once the scan's sequential memory access is allowed to be a little dearer per item.
The factor 2 is a conservative choice, not a fitted one; the filter table in the
README shows the walk and the scan side by side at each share, and at 10% they are
within about 10% of each other, which is the neighbourhood of the crossover. If a walk
runs past its evaluation budget anyway (the matching nodes may sit far from the
query) it is abandoned and the scan answers, so the result is exact whenever the
walk would have been unreliable.

`strategy: "walk"` and `"scan"` force either method. They exist for diagnosis
and for the benchmark, which uses them to show what the automatic choice buys.

Limits. Attributes are integers, booleans and strings. Strings are interned.
There are no floats and no full-text. `$ne` and `$not` match items that lack the
attribute.

## Durability

### Log

A log file is a header (magic, version, first sequence number, checksum) and a
series of records. A record is `[len][crc32][seq][operations]`. A batch is one
record, so it is applied entirely or not at all.

A write goes: validate, take the write gate, append to the log, apply to the
index, release the gate, wait until the log is synced, acknowledge. The gate
makes log order equal apply order. The wait happens outside the gate, and one
caller does the `fdatasync` for every record appended up to that moment (group
commit), so concurrent writers share syncs.

A search can see a write before it is durable, because the index is updated
before the sync. A crash in that window loses a write nobody was told about, but
a reader may have seen it.

### Recovery

Open takes the snapshot, if any, then reads the log:

- Records at or below the snapshot's sequence number are skipped.
- The first record that is incomplete or fails its checksum ends the log. If
  nothing intact follows it, it is a torn write from a crash, and the file is cut
  there. If an intact record follows, or an intact record has the wrong sequence
  number, a crash cannot have caused it; the open fails and names the byte. The
  `repair` command cuts the log at that point and discards what follows.
- A gap between the snapshot and the first record is an error.

### Snapshots

A checkpoint writes `snapshot.tmp`, syncs it, renames it over `snapshot.alt`,
syncs the directory, and then does the same for a fresh log whose first sequence
number follows the snapshot. A crash between the two renames leaves a new
snapshot and an old log; recovery skips the records the snapshot already holds.

The snapshot is a stream of checksummed frames: a header, node frames, and a
trailer with the node count. A file with no trailer is refused. After reading, the
graph is checked: array lengths, level bounds, every neighbour id in range, entry
point consistent. A snapshot whose checksums are intact but whose contents are
nonsense is therefore rejected rather than searched.

Writes pause while a checkpoint runs; searches do not.

The switch to the new log is arranged so that no failure can leave the database
writing to a file that has lost its name. Everything that can fail short of the
final `rename` is done first: the new log is written, synced and opened under a
temporary name, and its sync handle is duplicated. A failure up to and including
that rename changes nothing in memory or on disk that matters (the new snapshot,
if already in place, is covered by the old log, which is still current), and the
checkpoint can simply be retried. The in-memory switch after the rename cannot
fail. If the directory sync after the rename fails, the rename may not survive a
power cut, and records written to the new log would then be lost; so the database
marks itself failed and refuses every later write (and checkpoint) with its own
error, `database_failed`, until it is restarted and recovers from what is on disk.
A failed `fdatasync` of the log does the same: the write that hit it gets an
internal error, and later writes get `database_failed`. Reads keep working.
The unit tests inject a failure at each step of a checkpoint and at the log sync,
and check that every acknowledged write is present after a restart.

Creating a database syncs the parent of each directory it makes, so that the
directory itself, and not only the files in it, survives a power cut.

### fsync

`--fsync always` (the default) acknowledges a write after `fdatasync` of the log.
Creating or replacing a file is followed by a sync of the directory. This is
what a power cut needs.

`--fsync never` acknowledges after the `write` system call. The data is in the
operating system's page cache: it survives this process being killed, not the
machine losing power.

The SIGKILL test checks that no acknowledged write is lost when the process dies
at an arbitrary instant. SIGKILL does not discard the page cache, so that test
cannot tell the two modes apart and does not exercise the effect of `fdatasync`.
What stands in for a power-loss test is a simulated disk in the log's unit tests:
appended bytes are lost unless a sync has covered them, and a crash may keep any
prefix of what was not synced. Over random histories it checks that everything
acknowledged is recovered and that recovery returns an exact prefix of what was
written. It tests the log's logic, not the hardware or the file system, and
nothing here was run with a real power cut.

## HTTP

The server uses `hyper` directly. Connections, request-header time, body size,
body time and concurrent requests are all bounded. A client that has not finished
its headers after the timeout is dropped. A body larger than 32 MiB is refused
from its `Content-Length` before it is read, and a body without one is cut off by a
limiting reader. At most 32 requests run at once, and a request that finds
no free slot gets 503 instead of waiting; the work itself runs on tokio's blocking
threads, so a slow search does not hold up connection handling. JSON is parsed with `serde_json`'s depth limit
and `deny_unknown_fields`, so a misspelt field is an error and not ignored.

Web pages can send requests to a server on the visitor's own machine. Two checks
keep a page from using this one. The `Host` header must name `localhost`, an IP
address or a host given with `--allow-host`; a page reaching the server through
DNS rebinding always arrives under the attacker's name, so it is refused, and
with it the ability to read answers. On `/v1/` routes an `Origin` header, which
browsers send on every cross-origin request and on every `POST`, must equal the
`Host`, and a `Sec-Fetch-Site` other than `same-origin` or `none` is refused. A
simple cross-site `POST` of a `text/plain` body, which needs no preflight, is
stopped by the `Origin` check. Clients that are not browsers send none of these
headers and are unaffected. No CORS headers are ever sent. `HEAD` is answered
like `GET`.

A bearer token, if configured, is compared in constant time. The server will not
listen on a non-loopback address without one. A token is at least 16 characters
and comes from a file or the environment, never from the command line.

The page at `/` needs no token and holds no data; it asks for one if the API
answers 401. Its content security policy allows scripts and styles that are
inlined in the page itself and connections to the same origin, nothing else.

## The walk page

A trace records every step of a real search: the entry to each layer, each node
expanded, each neighbour scored and whether it entered the candidate set, and
each exact rescore. The page plays it back.

A vector in 128 dimensions cannot be drawn faithfully on a plane. The picture
makes one thing exact and one thing a hint. The radius of a node is its true
distance from the query. The angle is the direction of the node's offset from the
query, projected on the first two principal components of a sample of the data.
Close in the picture implies close in fact; far apart in angle implies nothing.

## Metric extension

`Metric` has a name and a distance, and two optional hooks: `prepare` (normalise
a vector on the way in or refuse it) and `quantized` (say that the ordering is
that of squared L2 or of the negated inner product, so the walk may use codes).
The built-in cosine metric is `prepare` plus negated inner product. A snapshot
records the metric's name and refuses to open under another.

A metric should return finite values for finite input. It need not satisfy the
triangle inequality, but graph search works badly without something like it.

## What is not built

- Several collections in one process.
- Replication and sharding.
- Product quantisation, or keeping full vectors on disk.
- Floating-point attributes, text search, or ranking by a mix of filter and score.
- Background compaction: it blocks writers.
- Non-x86 SIMD. Other CPUs use the portable kernels.
