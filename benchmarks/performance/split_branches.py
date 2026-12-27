"""Split recorded matrix nodes by dispatch branch.

    python split_branches.py <data dir> <case> [<case> ...]

Reads rec_<case>.bin (points) and cls_rec_<case>.bin (branches from
`compton_points classify`) and writes sub_<case>_<solver>_<branch>.bin with
the points the given solver sends to that branch (keeping the recorded op).
Prints the branch shares.
"""

import sys
from pathlib import Path

import numpy as np

NAMES = {
    0: "asym_double",
    1: "asym_dd",
    2: "power_highE",
    3: "power_short",
    4: "rational_rej",
    5: "rational_direct",
    6: "power_double",
    7: "power_dd",
    9: "failed",
}


def branches(points: np.ndarray, cls: np.ndarray) -> dict[str, np.ndarray]:
    """Branch per point for the operation actually recorded."""
    derivative = points[:, 4] == 1
    return {
        "hybrid": np.where(derivative, cls[:, 1], cls[:, 0]),
        "standard": np.where(derivative, cls[:, 3], cls[:, 2]),
    }


def main() -> None:
    data = Path(sys.argv[1])
    for case in sys.argv[2:]:
        points = np.fromfile(data / f"rec_{case}.bin").reshape(-1, 5)
        cls = np.fromfile(data / f"cls_rec_{case}.bin", dtype=np.int32).reshape(-1, 4)
        for solver, branch in branches(points, cls).items():
            for code in np.unique(branch):
                subset = points[branch == code]
                subset.tofile(data / f"sub_{case}_{solver}_{NAMES[int(code)]}.bin")
                print(f"{case} {solver} {NAMES[int(code)]} {len(subset)} {len(subset) / len(points):.4f}")


if __name__ == "__main__":
    main()
