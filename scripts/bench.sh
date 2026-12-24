#!/usr/bin/env bash
# Reproduces every performance figure in the README.
#
# Data: SIFT1M from http://corpus-texmex.irisa.fr/ (its authors waived all rights). The script downloads the 168 MB
# archive once, checks its MD5, keeps the first 100 000 base vectors and the first 1 000
# query vectors in data/ (git-ignored), and removes the archive.
#
# Usage: scripts/bench.sh            # about two to three minutes on a quiet machine
# Env:   ALTAIR_BENCH_N, ALTAIR_BENCH_NQ, ALTAIR_BENCH_THREADS, ALTAIR_DATA_DIR
set -euo pipefail
cd "$(dirname "$0")/.."

N=${ALTAIR_BENCH_N:-100000}
NQ=${ALTAIR_BENCH_NQ:-1000}
DATA=${ALTAIR_DATA_DIR:-data}
OUT=${ALTAIR_BENCH_OUT:-bench-out}
THREADS=()
if [[ -n "${ALTAIR_BENCH_THREADS:-}" ]]; then THREADS=(--threads "$ALTAIR_BENCH_THREADS"); fi
URL=ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
MD5=b23d1b3b2ee8469d819b61ca900ef0ed

mkdir -p "$DATA" "$OUT" assets
BASE="$DATA/base_${N}.fvecs"
QUERY="$DATA/query_${NQ}.fvecs"

if [[ ! -s "$BASE" || ! -s "$QUERY" ]]; then
  ARCHIVE="$DATA/sift.tar.gz"
  if [[ ! -s "$ARCHIVE" ]]; then
    echo "downloading SIFT1M (168 MB) from $URL" >&2
    curl --fail --silent --show-error -o "$ARCHIVE" "$URL"
  fi
  echo "$MD5  $ARCHIVE" | md5sum --check --quiet - || { echo "checksum mismatch for $ARCHIVE" >&2; exit 1; }
  # Each record is 4 + 128 * 4 = 516 bytes.
  tar -xzO -f "$ARCHIVE" sift/sift_query.fvecs | head -c $((NQ * 516)) > "$QUERY" || true
  tar -xzO -f "$ARCHIVE" sift/sift_base.fvecs | head -c $((N * 516)) > "$BASE" || true
  rm -f "$ARCHIVE"
fi

cargo build --release --locked --quiet
BIN=target/release/altair

COMMON=(--base "$BASE" --queries "$QUERY" --n "$N" --nq "$NQ" "${THREADS[@]}")

echo "== walk on full vectors" >&2
"$BIN" bench "${COMMON[@]}" --quantize off --out "$OUT/full.json"
echo "== walk on 8-bit codes, with filters and deletions" >&2
"$BIN" bench "${COMMON[@]}" --quantize on --filters --mutate --out "$OUT/quantized.json"
echo "== the same walk with the portable scalar kernels" >&2
ALTAIR_SIMD=scalar "$BIN" bench "${COMMON[@]}" --quantize on --ef-list 64,128 --label scalar --out "$OUT/scalar.json"

echo
echo "== results (paste into the README)"
"$BIN" bench --report "$OUT/full.json" "$OUT/quantized.json" "$OUT/scalar.json" --svg assets/recall-qps.svg
