"""Compare matrices dumped by bench_matrix.py (mat_<tree>_<case>_<solver>.npy).

    python compare_matrices.py <data dir> <base tree> <new tree> [case ...]

Per case and solver prints whether the matrices are bit-identical, the
relative L1 difference and the largest relative difference over significant
cells (|ref| > 1e-8 of the peak), as in benchmarks/benchmark_rational.cpp.
Exit status 1 if a significant cell differs by more than 1e-6 (the plan's
contract is ~1e-8; 1e-6 is the hard stop, far below the 1e-4 matrix target).
"""

import sys
from pathlib import Path

import numpy as np

SIGNIFICANT = 1e-8
HARD_LIMIT = 1e-6


def compare(ref: np.ndarray, new: np.ndarray) -> tuple[bool, float, float]:
    peak = np.max(np.abs(ref))
    diff = np.abs(new - ref)
    l1 = diff.sum() / np.abs(ref).sum()
    mask = np.abs(ref) > SIGNIFICANT * peak
    worst = float(np.max(diff[mask] / np.abs(ref[mask]))) if mask.any() else 0.0
    return bool(np.array_equal(ref, new)), float(l1), worst


def main() -> int:
    data = Path(sys.argv[1])
    base, new = sys.argv[2], sys.argv[3]
    cases = sys.argv[4:]
    if not cases:
        prefix = f"mat_{new}_"
        cases = sorted(
            {p.stem[len(prefix) :].rsplit("_", 1)[0] for p in data.glob(f"{prefix}*.npy")}
        )
    status = 0
    for case in cases:
        for solver in ["hybrid", "standard"]:
            a = data / f"mat_{base}_{case}_{solver}.npy"
            b = data / f"mat_{new}_{case}_{solver}.npy"
            if not (a.exists() and b.exists()):
                continue
            same, l1, worst = compare(np.load(a), np.load(b))
            flag = "bit-identical" if same else f"L1 {l1:.2e}  max significant {worst:.2e}"
            print(f"{case:18s} {solver:8s} {flag}")
            if worst > HARD_LIMIT:
                status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
