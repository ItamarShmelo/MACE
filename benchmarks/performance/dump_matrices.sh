#!/usr/bin/env bash
# dump_matrices.sh <tree> <threads> <case>...: save mat_<tree>_<case>_<solver>.npy
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
tree="$1"; threads="$2"; shift 2
for case in "$@"; do
    for solver in hybrid standard; do
        "$repo/benchmarks/performance/run_matrix.sh" "$tree" "$threads" --case "$case" \
            --solver "$solver" --reps 0 --warmup 1 \
            --dump "$repo/build/perf/data/mat_${tree}_${case}_${solver}.npy" > /dev/null
    done
done
