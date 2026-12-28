#!/usr/bin/env bash
# check_accuracy.sh <label> [tree=current] [previous label]
# Accuracy gate of one optimization step (run via aux.sh):
#   1. evaluate the 643k-point accuracy set with both solvers,
#   2. apply the pointwise contract (compare_accuracy.py) against the baseline,
#   3. dump the M1 matrices and compare them with the baseline matrices.
# Output goes to build/perf/logs/accuracy_<label>.txt.
set -uo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
label="$1"; tree="${2:-current}"; previous="${3:-}"
data="$repo/build/perf/data"
py="$repo/build/perf/pyenv/bin/python"
P="$repo/build/perf/$tree-harness/compton_points"
log="$repo/build/perf/logs/accuracy_${label}.txt"
status=0
{
    echo "# accuracy check '$label' ($(git -C "$repo" rev-parse --short HEAD), tree $tree)"
    for s in hybrid standard; do
        "$P" eval --in "$data/acc.bin" --solver $s --out "$data/acc_${label}_$s.bin" --threads 16 > /dev/null
        "$py" "$repo/benchmarks/performance/compare_accuracy.py" compare "$data" \
            "$data/base_$s.bin" "$data/acc_${label}_$s.bin" --label "$s" || status=1
        if [[ -n "$previous" ]]; then
            "$py" "$repo/benchmarks/performance/compare_accuracy.py" compare "$data" \
                "$data/acc_${previous}_$s.bin" "$data/acc_${label}_$s.bin" \
                --label "$s vs $previous" | grep -E "==|bit-exact"
        fi
    done
    "$repo/benchmarks/performance/dump_matrices.sh" "$tree" 16 m1_uniform_0.01 m1_uniform_1 \
        m1_uniform_25 m1_uniform_100 m1_uniform_200 m1_planck_100 m1_planck_dT_100 m1_full_100
    for f in "$data"/mat_${tree}_*.npy; do
        cp "$f" "${f/mat_${tree}_/mat_${label}_}"
    done
    echo "== matrices vs baseline"
    "$py" "$repo/benchmarks/performance/compare_matrices.py" "$data" baseline "$label" || status=1
    if [[ -n "$previous" ]]; then
        echo "== matrices vs $previous"
        "$py" "$repo/benchmarks/performance/compare_matrices.py" "$data" "$previous" "$label"
    fi
    echo "status $status"
} 2>&1 | tee "$log"
# The block above runs in a subshell, so read its status from the log.
exit "$(awk '/^status /{print $2}' "$log")"
