"""
Bit-exactness verification for the rational-kernel and hybrid-solver refactoring.

Compares the Kershaw Section 5 rational kernel, the hybrid solver, the complex
scaled exponential integral, the pole terms and hybrid-solver matrices against
pre-refactor snapshots.  Every float is compared by its 64-bit pattern, so even
a sign-of-zero or last-ulp change fails.  The snapshots are machine dependent;
generate them once before refactoring by running this file with --snapshot.
"""

import math
import os
import sys

import compton_matrix as cm
import compton_matrix._compton_differential_cross_section as cq
import numpy as np
import pytest

SNAPSHOT_DIR = os.path.join(os.path.dirname(__file__), "refactor_snapshots")

RATIONAL = cm.ComptonKernelRational()
HYBRID = cm.ComptonKernelHybridSolver()

# Exception codes stored next to each result.
OK, VALUE_ERROR, RUNTIME_ERROR = 0.0, 1.0, 2.0


def _snapshot_path(name: str) -> str:
    return os.path.join(SNAPSHOT_DIR, f"rational_{name}.npy")


def _call(function, *args):
    """Return (result, exception code) without letting the exception escape."""
    try:
        return function(*args), OK
    except ValueError:
        return None, VALUE_ERROR
    except RuntimeError:
        return None, RUNTIME_ERROR


# ---------------------------------------------------------------------------
# Phase-space points
# ---------------------------------------------------------------------------


def _structured_points():
    """The benchmark grid of benchmarks/point_grid.hpp, extended to hotter plasmas."""
    points = []
    for kT_kev in [0.01, 0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 70.0, 100.0, 200.0, 500.0]:
        tau = kT_kev * cm.kev / cm.me_c2
        for ratio in [1e-3, 1e-2, 0.1, 1.0, 3.0, 10.0]:
            E = ratio * kT_kev * cm.kev
            gamma = E / cm.me_c2
            for xi in [-0.999, -0.9, -0.5, 0.0, 0.5, 0.9, 0.99, 0.999]:
                cold_line = gamma / (1.0 + gamma * (1.0 - xi))
                for offset in [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0]:
                    gamma_prime = cold_line * math.exp(offset * math.sqrt(2.0 * tau * (1.0 - xi)))
                    points.append((E, gamma_prime * cm.me_c2, xi, kT_kev * cm.kev_kelvin))
    return points


def _dimensionless_points():
    """Dimensionless energies down to 1e-7 m_e c^2, where the pole sum is the only short method."""
    points = []
    for gamma in np.geomspace(1e-7, 0.99, 12):
        for factor in [0.5, 0.9, 1.0, 1.1, 1.01]:
            gamma_prime = min(gamma * factor, 0.995)
            for xi in [-0.999, -0.85, -0.3, 0.0, 0.4, 0.9, 0.999]:
                for tau in np.geomspace(1e-3, 1.0, 8):
                    points.append((gamma * cm.me_c2, gamma_prime * cm.me_c2, xi, tau * cm.me_c2 / cm.k_boltz))
    return points


def _random_points():
    """Same sampling as check_hot_points in benchmarks/benchmark_rational.cpp."""
    rng = np.random.default_rng(23034)
    points = []
    for _ in range(4000):
        gamma = 10.0 ** (0.3 - 2.7 * rng.uniform())
        xi = 2.0 * rng.uniform() - 1.0
        tau = 10.0 ** (-1.8 * rng.uniform())
        offset = (rng.uniform() - 0.5) * 12.0
        cold_line = gamma / (1.0 + gamma * (1.0 - xi))
        gamma_prime = cold_line * math.exp(offset * math.sqrt(2.0 * tau * (1.0 - xi)))
        points.append((gamma * cm.me_c2, gamma_prime * cm.me_c2, xi, tau * cm.me_c2 / cm.k_boltz))
    return points


def _special_points():
    """Dispatch thresholds, domain edges, invalid inputs and underflow."""
    points = []
    # Asymptotic threshold of the hybrid solver.
    g = 0.1
    transition = 0.035 * math.hypot(math.sqrt(1 + g**2 / 2) - g, 1) * cm.me_c2 / cm.k_boltz
    for sign in [-1, 0, 1]:
        points.append((g * cm.me_c2, g * cm.me_c2, 0.0, transition * (1 + sign * 1e-8)))
    # Cancellation threshold gamma * gamma' * a = 0.005.
    xi = -0.5
    energy = math.sqrt(0.005 / (1 - xi)) * cm.me_c2
    for sign in [-1, 0, 1]:
        E = energy * (1 + sign * 1e-8)
        points.append((E, E, xi, 0.195 * cm.me_c2 / cm.k_boltz))
    # Cost threshold: larger Poisson mean equal to two.
    g = 0.2
    rho_minus = math.sqrt(1 + g**2 / 2) - g
    tau_transition = (math.hypot(rho_minus, 1) - rho_minus) / 4
    for sign in [-1, 0, 1]:
        T = tau_transition * (1 + sign * 1e-8) * cm.me_c2 / cm.k_boltz
        points.append((g * cm.me_c2, g * cm.me_c2, 0.0, T))
    # Photon energies at and around m_e c^2.
    for gamma in [1.0 - 1e-15, 1.0 - 1e-12, 1.0, 1.0 + 1e-12, 1.5]:
        for gamma_prime in [0.8, 1.0 - 1e-15, 1.0, 1.2]:
            points.append((gamma * cm.me_c2, gamma_prime * cm.me_c2, -0.5, 100 * cm.kev_kelvin))
    # Derivatives near zero and small derivative error estimates.
    points += [
        (150 * cm.kev, 74.505 * cm.kev, 0.0, 50 * cm.kev_kelvin),
        (25 * cm.kev, 32.586 * cm.kev, 0.0, 25 * cm.kev_kelvin),
        (75 * cm.kev, 42 * cm.kev, -0.5, 25 * cm.kev_kelvin),
        (
            0.043586948757778535 * cm.me_c2,
            0.022143083170657354 * cm.me_c2,
            0.17497843704813132,
            0.18212834273648712 * cm.me_c2 / cm.k_boltz,
        ),
    ]
    # Invalid inputs and exponential underflow.
    points += [
        (cm.kev, cm.kev, 1.0, cm.kev_kelvin),
        (cm.kev, cm.kev, 1.0, 100 * cm.kev_kelvin),
        (cm.kev, cm.kev, -1.0, 100 * cm.kev_kelvin),
        (0.0, cm.kev, 0.0, 100 * cm.kev_kelvin),
        (cm.kev, cm.kev, 0.0, -1.0),
        (cm.kev, cm.kev, math.nan, 100 * cm.kev_kelvin),
        (cm.kev, 300 * cm.kev, 0.9, cm.kev_kelvin),
        (cm.kev, 300 * cm.kev, 0.9, 100 * cm.kev_kelvin),
    ]
    return points


ALL_POINTS = _structured_points() + _dimensionless_points() + _random_points() + _special_points()


# ---------------------------------------------------------------------------
# Snapshot scenarios
# ---------------------------------------------------------------------------


def _pointwise(kernel, op):
    rows = []
    for point in ALL_POINTS:
        result, code = _call(getattr(kernel, op), *point)
        if result is None:
            rows.append([math.nan, math.nan, math.nan, math.nan, code])
        else:
            rows.append([result.value, result.estimated_abs_error, result.estimated_rel_error, result.terms_used, code])
    return np.array(rows, dtype=np.float64)


def _vectorized(kernel, op):
    columns = []
    for E_kev, xi, T_kev in [(12, 0.0, 60), (100, -0.5, 25), (300, 0.7, 100), (0.5, -0.9, 5)]:
        energies = np.geomspace(0.05, 20, 41) * E_kev * cm.kev
        if kernel is RATIONAL:
            # The raw kernel raises above m_e c^2.
            energies = energies[energies < 0.99 * cm.me_c2]
        values, errors = getattr(kernel, op + "_vec")(E_kev * cm.kev, energies, xi, T_kev * cm.kev_kelvin)
        columns += [values, errors]
    return np.concatenate(columns).astype(np.float64)


def _scaled_expint():
    real_parts = [1e-8, 1e-3, 0.1, 0.5, 0.99, 1.0, 1.5, 2.9, 3.0, 5.0, 20.0, 100.0, 127.9, 128.0, 200.0, 1e4]
    imag_parts = [0.0, 1e-6, -1e-6, 0.5, -0.5, 2.9, -2.9, 3.0, 10.0, -10.0, 127.99, 128.0, -128.0, 1e3]
    arguments = [complex(x, y) for x in real_parts for y in imag_parts]
    arguments += [1e170 - 1e170j, 1e-5 + 128j * (1 - 1e-13), 1e-5 + 128j * (1 + 1e-13)]
    arguments += [0j, -1 + 0j, -1j, complex(math.inf, 0), complex(1, math.nan)]
    rows = []
    for m in range(0, 19):
        for z in arguments:
            value, code = _call(cq._scaled_expint, m, z)
            if value is None:
                rows.append([math.nan, math.nan, code])
            else:
                rows.append([value.real, value.imag, code])
    return np.array(rows, dtype=np.float64)


def _poles():
    return np.array([[z.real, z.imag, r.real, r.imag] for z, r in cq._rational_poles()], dtype=np.float64)


def _pole_arguments():
    zetas = []
    for Delta in [1.0, 1.01, 1.5, 3.0]:
        for omega in [0.05, 0.5, 1.0, 3.0, 20.0]:
            zetas += [Delta - omega * z for z, _ in cq._rational_poles()]
    zetas += [1.3 - 0.7j, 1.01 - 0.5j, 1.4 - 15j, 1.5 - 0.5j, 1 + 0j]
    epsilons = [1e-9, 1e-4, 0.01, 0.03, 0.0312, 0.032, 0.05, 0.1, 0.3, 0.6, 0.99]
    taus = [1e-3, 0.03, 0.2, 1.0, 5.0]
    return [(zeta, epsilon, tau) for zeta in zetas for epsilon in epsilons for tau in taus]


def _pole_terms(function):
    rows = []
    for zeta, epsilon, tau in _pole_arguments():
        result, code = _call(function, zeta, epsilon, tau)
        if result is None:
            rows.append([math.nan] * 14 + [code])
            continue
        terms, derivatives, count, cancellation = result
        row = []
        for value in (*terms, *derivatives):
            row += [value.real, value.imag]
        rows.append(row + [count, float(cancellation), code])
    return np.array(rows, dtype=np.float64)


def _matrices():
    bounds = np.array([0.1, 1.0, 10.0, 100.0, 1000.0]) * cm.kev
    config = cm.MGIntegrationConfig(
        cutoff_ratio=None, xi_order=6, xi_tail_order=6, ep_edge_order=6, ep_interior_order=6, e_panel_order=6
    )
    matrices = []
    for weight in [cm.UniformWeightFunction(), cm.CappedPlanckWeightFunction(cap_x=25)]:
        kernel = cm.ComptonMultigroupKernel(bounds, weight, config)
        for kT_kev in [1.0, 25.0, 100.0]:
            T = kT_kev * cm.kev_kelvin
            matrices.append(kernel.compute_sigma_matrix(HYBRID, num_angle_bins=2, T=T))
            matrices.append(kernel.compute_dsigma_dT_matrix(HYBRID, num_angle_bins=2, T=T))
    return np.stack(matrices)


SCENARIOS = {
    "rational_sigma": lambda: _pointwise(RATIONAL, "sigma_E"),
    "rational_dsigma": lambda: _pointwise(RATIONAL, "dsigma_E_dT"),
    "hybrid_sigma": lambda: _pointwise(HYBRID, "sigma_E"),
    "hybrid_dsigma": lambda: _pointwise(HYBRID, "dsigma_E_dT"),
    "rational_sigma_vec": lambda: _vectorized(RATIONAL, "sigma_E"),
    "rational_dsigma_vec": lambda: _vectorized(RATIONAL, "dsigma_E_dT"),
    "hybrid_sigma_vec": lambda: _vectorized(HYBRID, "sigma_E"),
    "hybrid_dsigma_vec": lambda: _vectorized(HYBRID, "dsigma_E_dT"),
    "scaled_expint": _scaled_expint,
    "poles": _poles,
    "closed_form": lambda: _pole_terms(cq._rational_closed),
    "taylor_series": lambda: _pole_terms(cq._rational_taylor),
    "pole": lambda: _pole_terms(cq._rational_pole),
    "matrices": _matrices,
}


# ---------------------------------------------------------------------------
# Snapshot generation (run once before refactoring)
# ---------------------------------------------------------------------------


def generate_snapshots():
    """Generate .npy snapshots for all scenarios."""
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    for name, scenario in SCENARIOS.items():
        array = scenario()
        np.save(_snapshot_path(name), array)
        print(f"  saved {name}: shape={array.shape}")
    print(f"Snapshots written to {SNAPSHOT_DIR}/")


# ---------------------------------------------------------------------------
# Bit-exact comparison tests
# ---------------------------------------------------------------------------


class TestBitExact:
    """Post-refactor output must be bitwise identical to pre-refactor snapshots."""

    @pytest.mark.parametrize("name", list(SCENARIOS.keys()))
    def test_bitwise_equal(self, name):
        snapshot = _snapshot_path(name)
        if not os.path.exists(snapshot):
            pytest.skip(f"snapshot rational_{name}.npy not found; run with --snapshot")
        expected = np.load(snapshot)
        actual = SCENARIOS[name]()
        assert actual.shape == expected.shape
        mismatched = actual.view(np.uint64) != expected.view(np.uint64)
        if mismatched.any():
            rows = np.unique(np.nonzero(mismatched)[0])
            difference = np.abs(actual - expected) / (np.abs(expected) + 1e-300)
            pytest.fail(
                f"bit-exact mismatch for scenario '{name}': {rows.size} rows differ, "
                f"first rows {rows[:5].tolist()}, max relative difference {np.nanmax(difference):.3e}"
            )


# ---------------------------------------------------------------------------
# CLI entry point for snapshot generation
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if "--snapshot" in sys.argv:
        generate_snapshots()
    else:
        print("Usage: python test_rational_bit_exact.py --snapshot")
        print("  Generates .npy reference files in tests/refactor_snapshots/")
