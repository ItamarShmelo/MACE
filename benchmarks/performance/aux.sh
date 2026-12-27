#!/usr/bin/env bash
# Run untimed work (accuracy, references, classification, pytest).  With
# COMPTON_PERF_AUX_JOB set it runs in that second allocation, without the
# measurement lock; otherwise it runs on the benchmark node under the lock,
# so that it never overlaps a timing.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${COMPTON_PERF_AUX_JOB:-}" ]]; then
    exec env COMPTON_PERF_JOB="$COMPTON_PERF_AUX_JOB" COMPTON_PERF_NOLOCK=1 \
        "$here/node.sh" "$@"
fi
exec "$here/node.sh" "$@"
