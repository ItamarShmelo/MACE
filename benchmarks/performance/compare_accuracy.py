"""Accuracy contract of the performance study.

    python compare_accuracy.py make-set <data dir>
        Build acc.bin: the 3,024-point grid, the 100k hot and 100k wide random
        points and up to 40k nodes from each recorded matrix (fixed stride).

    python compare_accuracy.py compare <data dir> <old eval> <new eval> [--label L]
        Apply the contract to two `compton_points eval` outputs over acc.bin.

The reference is the solvers' own output: base_hybrid.bin and
base_standard.bin hold the value and the self-reported relative error of both
solvers at the baseline.  When a step that corrects values is accepted, its
output replaces these files (so far: step 8, hybrid solver).  At each point the value with the smaller reported error is `ref`,
and that error is `err_ref`.

Contract, per point and operation (sigma_E, dsigma_E_dT):
  * pass if |new - old| / |old| <= 1e-10 (the point did not move), otherwise
  * pass if |new - ref| / |ref| <= 1e-7 + err_ref, otherwise the point is
    "outside".

The old values can be outside too: the double power series of
ComptonKernelSolver is accepted up to a self-error of 1e-7, and last-bit
changes move its points across the limit in both directions.  An operation
therefore passes if
  * no value became non-finite,
  * the moved points outside the limit are at most 1% more than they were
    with the old values (none, if there were none), and
  * the worst of them is at most twice as far from ref as the old worst.
Exit status 1 if an operation fails.

A failure means "look at these points", not "the new value is wrong": the
baseline underestimates its own error at a few points, and a more accurate
new value is then flagged.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

AGREE = 1e-10
TARGET = 1e-7
SUBSAMPLE = 40000


def load_eval(path: Path) -> np.ndarray:
    return np.fromfile(path).reshape(-1, 8)


def make_set(data: Path) -> None:
    parts = []
    names = []
    for name in ["grid", "hot", "wide"]:
        parts.append(np.fromfile(data / f"{name}.bin").reshape(-1, 5))
        names.append(name)
    for rec in sorted(data.glob("rec_*.bin")):
        pts = np.fromfile(rec).reshape(-1, 5)
        stride = max(1, len(pts) // SUBSAMPLE)
        parts.append(pts[::stride][:SUBSAMPLE])
        names.append(rec.stem)
    acc = np.concatenate(parts)
    acc.tofile(data / "acc.bin")
    with open(data / "acc_sources.txt", "w") as f:
        start = 0
        for name, part in zip(names, parts):
            f.write(f"{name} {start} {start + len(part)}\n")
            start += len(part)
    print(f"acc.bin: {len(acc)} points from {len(parts)} sources")


def rel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(a - b) / (np.abs(b) + 1e-300)


def reference(data: Path, column: int) -> tuple[np.ndarray, np.ndarray]:
    """Baseline value with the smaller self-reported error, and that error."""
    hybrid = load_eval(data / "base_hybrid.bin")
    standard = load_eval(data / "base_standard.bin")
    err_h, err_s = hybrid[:, column + 2], standard[:, column + 2]
    ref = np.where(err_s < err_h, standard[:, column], hybrid[:, column])
    return ref, np.minimum(err_h, err_s)


def compare(data: Path, old_path: Path, new_path: Path, label: str) -> int:
    points = np.fromfile(data / "acc.bin").reshape(-1, 5)
    old = load_eval(old_path)
    new = load_eval(new_path)
    assert len(old) == len(new) == len(points)

    status = 0
    print(f"== {label}: {len(points)} points")
    for d, op in enumerate(["sigma_E", "dsigma_E_dT"]):
        c = 4 * d
        o, n = old[:, c], new[:, c]
        ref, err_ref = reference(data, c)
        assert np.isfinite(ref).all() and np.isfinite(err_ref).all()
        limit = TARGET + err_ref

        diff = rel(n, o)
        moved = ~(diff <= AGREE)
        dist_o, dist_n = rel(o, ref), rel(n, ref)
        out_o = moved & ~(dist_o <= limit)
        out_n = moved & ~(dist_n <= limit)
        broken = ~np.isfinite(n)

        finite = diff[np.isfinite(diff)]
        q = np.quantile(finite, [0.5, 0.99, 1.0]) if finite.size else np.full(3, np.nan)
        print(
            f"  {op:12s} bit-exact {(o == n).sum():7d}  moved>1e-10 {moved.sum():6d}  "
            f"outside {out_o.sum()} -> {out_n.sum()}  non-finite {broken.sum()}  "
            f"|new-old|/|old| median {q[0]:.2e} p99 {q[1]:.2e} max {q[2]:.2e}"
        )
        worst_o = dist_o[out_o].max(initial=0.0)
        worst_n = dist_n[out_n & ~broken].max(initial=0.0)
        if out_o.any() or out_n.any():
            print(f"      worst distance from ref, outside points: {worst_o:.2e} -> {worst_n:.2e}")
        ok = not broken.any() and out_n.sum() <= 1.01 * out_o.sum() and worst_n <= 2.0 * worst_o
        if ok:
            continue
        status = 1
        for i in np.flatnonzero(out_n & ~out_o)[:10]:
            E, Ep, xi, T = points[i, :4]
            print(
                f"      LOOK i={i} E={E:.6e} Ep={Ep:.6e} xi={xi:.6f} T={T:.6e} "
                f"old={o[i]:.12e} new={n[i]:.12e} ref={ref[i]:.12e} "
                f"err_ref={err_ref[i]:.1e} distance={dist_n[i]:.1e}"
            )
    return status


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-set")
    p.add_argument("data", type=Path)
    p = sub.add_parser("compare")
    p.add_argument("data", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--label", default="")
    args = parser.parse_args()
    if args.cmd == "make-set":
        make_set(args.data)
        return 0
    return compare(args.data, args.old, args.new, args.label)


if __name__ == "__main__":
    sys.exit(main())
