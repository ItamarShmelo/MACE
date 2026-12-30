"""Error of the default quadrature against stored converged matrices.

    python quad_study.py run OUT_DIR CONFIG CASE...
    python quad_study.py compare REF_DIR OUT_DIR...

A case is a slice of the production grid (128 geometric groups from 1e-5 to
300 keV):  <weight>_<first group>_<groups>_<T in K>[_<angle bins>], 100 bins by
default.  CONFIG is a JSON object of MGIntegrationConfig arguments.  The error is
the largest relative error over elements above 1% of the largest one in their row
(all outgoing groups and angle bins of one incoming group).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

EDGES_KEV = 1e-5 * (300.0 / 1e-5) ** (np.arange(129) / 128.0)


def run(out_dir: Path, config: dict, cases: list[str]) -> None:
    import compton_matrix as cm

    kernel = cm.ComptonKernelHybridSolver()
    for case in cases:
        weight_name, first, groups, T, *bins = case.split("_")
        edges = list(EDGES_KEV[int(first) : int(first) + int(groups) + 1] * cm.kev)
        if weight_name == "uniform":
            weight = cm.UniformWeightFunction()
        elif weight_name == "wien":
            weight = cm.WienWeightFunction(group_boundaries=edges)
        else:
            weight = cm.PlanckWeightFunction(cap_x=25.0, group_boundaries=edges)
        multigroup = cm.ComptonMultigroupKernel(edges, weight, cm.MGIntegrationConfig(**config))
        start = time.perf_counter()
        sigma, dsigma_dT = multigroup.compute_sigma_and_dsigma_dT(kernel, int(bins[0]) if bins else 100, float(T))
        seconds = time.perf_counter() - start
        np.savez(out_dir / f"{case}.npz", sigma=sigma, dsigma_dT=dsigma_dT, seconds=seconds)


def error(new: np.ndarray, reference: np.ndarray) -> float:
    rows = np.abs(reference).reshape(len(reference), -1)
    counted = rows > 0.01 * rows.max(axis=1, keepdims=True)
    difference = np.abs(new - reference).reshape(rows.shape)
    return float(np.max(difference[counted] / rows[counted]))


def compare(ref_dir: Path, out_dirs: list[Path]) -> None:
    for ref_path in sorted(ref_dir.glob("*.npz")):
        reference = np.load(ref_path)["matrix"]
        case = ref_path.stem.removesuffix("_dT")
        name = "sigma" if case == ref_path.stem else "dsigma_dT"
        columns = []
        for out_dir in out_dirs:
            path = out_dir / f"{case}.npz"
            if path.exists():
                new = np.load(path)
                columns.append(f"{error(new[name], reference):8.1e} {float(new['seconds']):6.2f} s")
        print(f"{case:20s} {name:9s}  " + " | ".join(columns))


if __name__ == "__main__":
    command, directory, *rest = sys.argv[1:]
    if command == "run":
        Path(directory).mkdir(parents=True, exist_ok=True)
        run(Path(directory), json.loads(rest[0]), rest[1:])
    else:
        compare(Path(directory), [Path(d) for d in rest])
