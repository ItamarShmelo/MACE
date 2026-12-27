#!/usr/bin/env bash
# run_matrix.sh <tree> <threads> <bench_matrix.py args...>
# Runs bench_matrix.py against build/perf/<tree>/pkg on the benchmark node.
# Serial runs are pinned to core 2; parallel runs use OMP_PLACES=cores with
# OMP_PROC_BIND (default close) unless the caller overrides them.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
tree="$1"; threads="$2"; shift 2
run_dir="$repo/build/perf/runs"
mkdir -p "$run_dir"
if [[ "$threads" == 1 ]]; then
    pin=(taskset -c 2)
else
    pin=()
fi
cd "$run_dir"
exec env PYTHONPATH="$repo/build/perf/$tree/pkg" OMP_NUM_THREADS="$threads" \
    OMP_PLACES="${OMP_PLACES:-cores}" OMP_PROC_BIND="${OMP_PROC_BIND:-close}" \
    "${pin[@]}" "$repo/build/perf/pyenv/bin/python" \
    "$repo/benchmarks/performance/bench_matrix.py" "$@"
