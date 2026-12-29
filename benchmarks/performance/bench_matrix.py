"""Time multigroup matrix computations through the compiled Python modules.

The matrix call is a single C++ call, so Python overhead is negligible and this
times exactly what users run.  OMP_NUM_THREADS must be set in the environment
(OpenMP reads it at start-up).  Prints one JSON line per case.

    python bench_matrix.py --case m1_uniform_100 --solver hybrid --reps 5 \
        [--dump out.npy]

Cases
-----
M1: the 4-group benchmark of benchmarks/benchmark_rational.cpp, edges
    0.1, 1, 10, 100, 1000 keV, 4 angle bins, no cutoff.
    m1_uniform_<kT>   uniform weight, sigma, all orders 8, kT in keV
    m1_planck_100     Planck weight (cap 25), sigma, orders 8
    m1_planck_dT_100  Planck weight, full dsigma/dT, orders 8
    m1_planck_both_100  the same, sigma and dsigma/dT
    m1_full_100       uniform weight, sigma, orders 24/16/24/24/8
M2: G log-spaced groups from 0.1 to 1000 keV, default orders and cutoff,
    8 angle bins, Planck weight (cap 25).
    m2g<G>_sigma_<kT> sigma (we use G = 32)
    m2g<G>_dT_<kT>    full dsigma/dT (we use G = 16)
    m2g<G>_both_<kT>  sigma and dsigma/dT
    m2g<G>_bothfull_<kT>  the same without the cutoff

Builds before step 14 of PERFORMANCE_REPORT_STEPS.md have one function for sigma
and one for dsigma/dT, which never uses the cutoff.  They run here too: "both"
calls the two functions.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

import compton_matrix as cm

M1_EDGES_KEV = [0.1, 1.0, 10.0, 100.0, 1000.0]


def compute_sigma(mg, kernel, angle_bins, T):
    if hasattr(mg, "compute_sigma_and_dsigma_dT"):
        return mg.compute_sigma_and_dsigma_dT(kernel, angle_bins, T)[0]
    return mg.compute_sigma_matrix(kernel, angle_bins, T)


def compute_dsigma_dT(mg, kernel, angle_bins, T):
    if hasattr(mg, "compute_sigma_and_dsigma_dT"):
        return mg.compute_sigma_and_dsigma_dT(kernel, angle_bins, T)[1]
    return mg.compute_dsigma_dT_matrix(kernel, angle_bins, T)


def compute_both(mg, kernel, angle_bins, T):
    if hasattr(mg, "compute_sigma_and_dsigma_dT"):
        return mg.compute_sigma_and_dsigma_dT(kernel, angle_bins, T)
    return mg.compute_sigma_matrix(kernel, angle_bins, T), mg.compute_dsigma_dT_matrix(kernel, angle_bins, T)


def m1_config(full_order: bool):
    order = 24 if full_order else 8
    return cm.MGIntegrationConfig(
        cutoff_ratio=None,
        xi_order=order,
        xi_peak_k=5.0,
        xi_tail_order=16 if full_order else 8,
        ep_k_cut=5.0,
        ep_k_in=2.0,
        ep_edge_order=order,
        ep_interior_order=order,
        e_panel_order=8,
    )


def build_case(name: str):
    """Return (description, callable(kernel) -> matrix)."""
    parts = name.split("_")
    if parts[0] == "m1":
        edges = [e * cm.kev for e in M1_EDGES_KEV]
        kind = parts[1]
        kT = float(parts[-1])
        T = kT * cm.kev_kelvin
        if kind == "uniform":
            mg = cm.ComptonMultigroupKernel(edges, cm.UniformWeightFunction(), m1_config(False))
            return lambda k: compute_sigma(mg, k, 4, T)
        if kind == "full":
            mg = cm.ComptonMultigroupKernel(edges, cm.UniformWeightFunction(), m1_config(True))
            return lambda k: compute_sigma(mg, k, 4, T)
        if kind == "planck":
            weight = cm.PlanckWeightFunction(cap_x=25.0, group_boundaries=edges)
            mg = cm.ComptonMultigroupKernel(edges, weight, m1_config(False))
            if parts[2] == "dT":
                return lambda k: compute_dsigma_dT(mg, k, 4, T)
            if parts[2] == "both":
                return lambda k: compute_both(mg, k, 4, T)
            return lambda k: compute_sigma(mg, k, 4, T)
    if parts[0].startswith("m2g"):
        groups = int(parts[0][3:])
        edges = list(np.geomspace(0.1, 1000.0, groups + 1) * cm.kev)
        kT = float(parts[-1])
        T = kT * cm.kev_kelvin
        weight = cm.PlanckWeightFunction(cap_x=25.0, group_boundaries=edges)
        config = cm.MGIntegrationConfig()
        if parts[1] == "bothfull":
            config = cm.MGIntegrationConfig(cutoff_ratio=None)
        mg = cm.ComptonMultigroupKernel(edges, weight, config)
        if parts[1] == "sigma":
            return lambda k: compute_sigma(mg, k, 8, T)
        if parts[1] == "dT":
            return lambda k: compute_dsigma_dT(mg, k, 8, T)
        if parts[1] in ("both", "bothfull"):
            return lambda k: compute_both(mg, k, 8, T)
    raise ValueError(f"unknown case {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--solver", choices=["hybrid", "standard"], default="hybrid")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--dump")
    args = parser.parse_args()

    kernel = cm.ComptonKernelHybridSolver() if args.solver == "hybrid" else cm.ComptonKernelSolver()
    compute = build_case(args.case)
    matrix = None
    for _ in range(args.warmup):
        matrix = compute(kernel)
    times = []
    for _ in range(args.reps):
        start = time.perf_counter()
        matrix = compute(kernel)
        times.append(time.perf_counter() - start)
    matrix = np.asarray(matrix)
    if args.dump:
        np.save(args.dump, matrix)
    record = {
        "case": args.case,
        "solver": args.solver,
        "threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "groups": int(args.case.split("_")[0][3:]) if args.case.startswith("m2g") else 4,
        "module": os.path.dirname(cm.__file__),
        "times": times,
        "median": float(np.median(times)) if times else None,
        "min": float(np.min(times)) if times else None,
        "checksum": float(np.sum(np.abs(matrix))),
    }
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    sys.exit(main())
