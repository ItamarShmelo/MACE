#!/usr/bin/env bash
# time_branches.sh <tree> <case>...: ns per call of each branch subset
# (sub_<case>_<solver>_<branch>.bin from split_branches.py), pinned to core 2.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
tree="$1"; shift
P="$repo/build/perf/$tree-harness/compton_points"
cd "$repo/build/perf/data"
for case in "$@"; do
    for f in sub_${case}_*.bin; do
        rest="${f#sub_${case}_}"; rest="${rest%.bin}"
        solver="${rest%%_*}"; branch="${rest#*_}"
        out=$(OMP_NUM_THREADS=1 taskset -c 2 "$P" time --in "$f" --solver "$solver" --reps 5)
        echo "$tree $case $solver $branch $out"
    done
done
