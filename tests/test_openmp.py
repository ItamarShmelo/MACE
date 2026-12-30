"""
OpenMP parallelization correctness tests.

Validates that:
  1. Deterministic results are bitwise identical across thread counts.
  2. Monte Carlo results agree statistically across thread counts.

Since OMP_NUM_THREADS is read at process startup, each case runs in a
separate subprocess that writes results to a temp .npy file.
"""

import os
import subprocess
import sys
import textwrap

import numpy as np
from numerics import assert_statistically_equal, mean_and_standard_error

WORKER_DETERMINISTIC = textwrap.dedent("""\
    import sys, os, numpy as np
    import compton_matrix._compton_multigroup as cm
    import compton_matrix._compton_differential_cross_section as cq
    from compton_matrix._units import kev, kev_kelvin

    boundaries = [0.5 * kev, 1.0 * kev, 5.0 * kev, 10.0 * kev, 50.0 * kev]
    wf = cm.CappedWienWeightFunction(cap_x=25.0)
    kernel = cq.ComptonKernelSolver()
    mg = cm.ComptonMultigroupKernel(
        energy_group_boundaries=boundaries,
        weight_function=wf,
        config=cm.MGIntegrationConfig(
            xi_order=8,
            xi_tail_order=8,
            ep_edge_order=8,
            ep_interior_order=8,
            e_panel_order=8))

    T = 10.0 * kev_kelvin
    S = mg.compute_sigma_and_dsigma_dT(kernel=kernel, num_angle_bins=2, T=T)
    np.save(sys.argv[1], S)
""")

WORKER_MONTE_CARLO = textwrap.dedent("""\
    import sys, os, numpy as np
    import compton_matrix._compton_multigroup as cm
    from compton_matrix._units import kev, kev_kelvin

    boundaries = [0.5 * kev, 1.0 * kev, 5.0 * kev, 10.0 * kev, 50.0 * kev]
    wf = cm.CappedWienWeightFunction(cap_x=25.0)

    def sigma(seed):
        mc = cm.ComptonMonteCarloKernel(
            energy_group_boundaries=boundaries,
            weight_function=wf,
            config=cm.MCIntegrationConfig(num_samples=200_000, seed=seed))
        return mc.compute_sigma_matrix(num_angle_bins=2, T=10.0 * kev_kelvin)

    np.save(sys.argv[1], [sigma(seed) for seed in range(1, 17)])
""")


def _run_worker(script: str, num_threads: int, out_path: str):
    """Run a Python worker script in a subprocess with given OMP_NUM_THREADS."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(num_threads)
    result = subprocess.run([sys.executable, "-c", script, out_path], env=env, capture_output=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(
            f"Worker failed (OMP_NUM_THREADS={num_threads}):\n"
            f"stdout: {result.stdout.decode()}\n"
            f"stderr: {result.stderr.decode()}"
        )


def _run_with_1_and_4_threads(script, directory):
    results = []
    for num_threads in (1, 4):
        path = directory / f"threads_{num_threads}.npy"
        _run_worker(script, num_threads, str(path))
        results.append(np.load(path))
    return results


def test_deterministic_is_bitwise_identical(tmp_path):
    one, four = _run_with_1_and_4_threads(WORKER_DETERMINISTIC, tmp_path)
    assert np.any(one != 0.0)
    np.testing.assert_array_equal(one, four)


def test_monte_carlo_agrees_statistically(tmp_path):
    """The threads use different random numbers, so the means over seeds agree within their errors."""
    one, four = (
        mean_and_standard_error(samples) for samples in _run_with_1_and_4_threads(WORKER_MONTE_CARLO, tmp_path)
    )
    significant = one[0] > 1e-2 * one[0].max()
    error = np.hypot(one[1], four[1])
    assert_statistically_equal(four[0][significant], error[significant], one[0][significant])
