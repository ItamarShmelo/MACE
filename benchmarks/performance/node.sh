#!/usr/bin/env bash
# Run a command on the dedicated benchmark node under one global lock, so
# that no two measurements (or a build and a measurement) ever overlap.
#
#   benchmarks/performance/node.sh <command> [args...]
#
# The Slurm allocation is the running job named "no-shell" (what
# `salloc --no-shell` creates); set COMPTON_PERF_JOB to choose another one.
# COMPTON_PERF_NOLOCK=1 skips the lock (only for work on a second node).
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
job="${COMPTON_PERF_JOB:-}"
if [[ -z "$job" ]]; then
    job="$(squeue --noheader --user "$(id -un)" --name no-shell \
        --states RUNNING --format %A)"
    if [[ ! "$job" =~ ^[0-9]+$ ]]; then
        echo "node.sh: need exactly one running no-shell job, found:" \
            "${job:-none}; set COMPTON_PERF_JOB" >&2
        exit 1
    fi
fi
lock="${repo}/build/perf/node.lock"
mkdir -p "$(dirname "$lock")"
if [[ "${COMPTON_PERF_NOLOCK:-0}" == 1 ]]; then
    exec srun --jobid="$job" --overlap -n1 -c 16 --cpu-bind=none "$@"
fi
exec srun --jobid="$job" --overlap -n1 -c 16 --cpu-bind=none \
    flock "$lock" "$@"
