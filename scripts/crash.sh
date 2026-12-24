#!/usr/bin/env bash
# Kill the real server with SIGKILL at random moments, many times, and check every acknowledged write.
# Usage: scripts/crash.sh [rounds]     (default 100)
set -euo pipefail
cd "$(dirname "$0")/.."
ALTAIR_CRASH_ROUNDS=${1:-100} cargo test --locked --release --test crash -- --nocapture
