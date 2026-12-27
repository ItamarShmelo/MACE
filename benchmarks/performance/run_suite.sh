#!/usr/bin/env bash
# run_suite.sh <tree> <label> <threads> <reps> <case>...
# Times each case with both solvers via bench_matrix.py and appends JSON lines
# to build/perf/logs/suite_<label>.jsonl.  Call through node.sh.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
tree="$1"; label="$2"; threads="$3"; reps="$4"; shift 4
out="$repo/build/perf/logs/suite_${label}.jsonl"
for case in "$@"; do
    for solver in hybrid standard; do
        "$repo/benchmarks/performance/run_matrix.sh" "$tree" "$threads" \
            --case "$case" --solver "$solver" --reps "$reps" | tee -a "$out"
    done
done
