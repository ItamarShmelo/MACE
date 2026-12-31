"""
Tests for ComptonKernelSolver, the default solver: dispatch thresholds, and the interface that all solvers share.

The accuracy in every dispatch regime is tested in test_kernel_accuracy.py, and
the thresholds of ComptonKernelSeriesSolver in test_kernel_series_solver.py.
"""

import math

import compton_matrix as cm
import numpy as np
import pytest

SOLVER = cm.ComptonKernelSolver()
SERIES_SOLVER = cm.ComptonKernelSeriesSolver()
RATIONAL = cm.ComptonKernelRational()
POWER_SERIES = cm.ComptonPowerSeries(eps_rel=1e-10)
DD_SERIES = cm.ComptonPowerSeries(high_precision=True, eps_rel=1e-13)
OPS = ["sigma_E", "dsigma_E_dT"]


# ── Dispatch: which method supplies the result ───────────────────────────────────────────────


class TestDispatch:
    @pytest.mark.parametrize("op", OPS)
    def test_asymptotic_threshold(self, op):
        gamma = 0.1
        E = gamma * cm.me_c2
        transition = 0.035 * math.hypot(math.sqrt(1 + gamma**2 / 2) - gamma, 1) * cm.me_c2 / cm.k_boltz
        for sign, expected in [(-1, SERIES_SOLVER), (1, RATIONAL)]:
            args = (E, E, 0, transition * (1 + sign * 1e-8))
            assert getattr(SOLVER, op)(*args).value == getattr(expected, op)(*args).value

    @pytest.mark.parametrize("op", OPS)
    @pytest.mark.parametrize("gamma,gamma_p", [(0.1, 0.1), (1.2, 1.2), (0.8, 0.85)])
    def test_cold_dispatch(self, op, gamma, gamma_p):
        args = (gamma * cm.me_c2, gamma_p * cm.me_c2, -0.5, cm.kev_kelvin)
        result = getattr(SOLVER, op)(*args)
        series = getattr(SERIES_SOLVER, op)(*args)
        assert result.value == series.value
        assert result.estimated_abs_error == series.estimated_abs_error

    # Integrals of the unfitted Eq. (11a) with 50 digits. The first two points
    # cancel in double-double, the last two are close to the threshold.
    @pytest.mark.parametrize(
        "op,args,expected",
        [
            (
                "sigma_E",
                (1.602176634e-14, 1.6015428234143125e-14, 0.999, 116045.18121550081),
                1.3509307779061711e-09,
            ),
            (
                "sigma_E",
                (1.602176634e-14, 1.601859697343867e-14, 0.999, 116045.18121550081),
                6.055006694316359e-09,
            ),
            (
                "dsigma_E_dT",
                (2.924811118979097e-08, 2.026148320367499e-08, -0.36150895008534445, 215737879.57664937),
                -3.0722531127740183e-29,
            ),
            (
                "dsigma_E_dT",
                (3.233106390327722e-08, 2.219246825304778e-08, 0.3671360451878487, 366390567.2800945),
                4.1993983551857325e-28,
            ),
        ],
    )
    def test_inaccurate_asymptotic_series_selects_rational(self, op, args, expected):
        series = getattr(SERIES_SOLVER, op)(*args)
        assert series.estimated_rel_error >= 1e-7
        result = getattr(SOLVER, op)(*args)
        assert result.estimated_rel_error < series.estimated_rel_error
        assert result.value == getattr(RATIONAL, op)(*args).value
        assert result.value == pytest.approx(expected, rel=1e-8, abs=0)

    @pytest.mark.parametrize("op", OPS)
    def test_power_series_cancellation_threshold(self, op):
        xi = -0.5
        transition = math.sqrt(0.005 / (1 - xi)) * cm.me_c2
        for sign, expected in [(-1, RATIONAL), (1, POWER_SERIES)]:
            E = transition * (1 + sign * 1e-8)
            args = (E, E, xi, 0.195 * cm.me_c2 / cm.k_boltz)
            result = getattr(SOLVER, op)(*args)
            assert result.value == getattr(expected, op)(*args).value
            assert result.value == pytest.approx(getattr(DD_SERIES, op)(*args).value, rel=1e-7, abs=0)

    @pytest.mark.parametrize("op", OPS)
    def test_power_series_cost_threshold(self, op):
        gamma = 0.2
        rho_minus = math.sqrt(1 + gamma**2 / 2) - gamma
        # For xi = 0, omega = 1. The larger Poisson mean equals two here.
        transition = (math.hypot(rho_minus, 1) - rho_minus) / 4
        for sign, expected in [(-1, RATIONAL), (1, POWER_SERIES)]:
            T = transition * (1 + sign * 1e-8) * cm.me_c2 / cm.k_boltz
            args = (gamma * cm.me_c2, gamma * cm.me_c2, 0, T)
            result = getattr(SOLVER, op)(*args)
            assert result.value == getattr(expected, op)(*args).value
            assert result.value == pytest.approx(getattr(DD_SERIES, op)(*args).value, rel=1e-7, abs=0)

    def test_power_series_error_selects_rational(self):
        args = (75 * cm.kev, 42 * cm.kev, -0.5, 25 * cm.kev_kelvin)
        assert POWER_SERIES.sigma_E(*args).estimated_rel_error < 3e-10
        assert POWER_SERIES.dsigma_E_dT(*args).estimated_rel_error >= 3e-10
        assert SOLVER.sigma_E(*args).value == RATIONAL.sigma_E(*args).value
        assert SOLVER.dsigma_E_dT(*args).value == RATIONAL.dsigma_E_dT(*args).value

    @pytest.mark.parametrize("op", OPS)
    @pytest.mark.parametrize("gamma,gamma_p", [(1, 0.8), (0.8, 1), (1.5, 1.5)])
    def test_energy_domain(self, op, gamma, gamma_p):
        args = (gamma * cm.me_c2, gamma_p * cm.me_c2, -0.5, 100 * cm.kev_kelvin)
        with pytest.raises(ValueError, match="below"):
            getattr(RATIONAL, op)(*args)
        result = getattr(SOLVER, op)(*args)
        assert result.value == getattr(POWER_SERIES, op)(*args).value
        assert result.value == pytest.approx(getattr(DD_SERIES, op)(*args).value, rel=1e-7, abs=0)

    @pytest.mark.parametrize("E_kev,Ep_kev,T_kev", [(150, 74.505, 50), (25, 32.586, 25)])
    def test_rational_derivative_near_zero_without_retry(self, E_kev, Ep_kev, T_kev):
        args = (E_kev * cm.kev, Ep_kev * cm.kev, 0.0, T_kev * cm.kev_kelvin)
        direct = RATIONAL.dsigma_E_dT(*args)
        assert direct.estimated_rel_error >= 1e-7
        result = SOLVER.dsigma_E_dT(*args)
        assert result.value == direct.value
        assert result.estimated_rel_error == direct.estimated_rel_error
        assert result.value == pytest.approx(DD_SERIES.dsigma_E_dT(*args).value, rel=1e-7, abs=0)

    def test_error_estimate_at_small_derivative(self):
        # A small change in the kernel can be large relative to its slope.
        args = (
            0.043586948757778535 * cm.me_c2,
            0.022143083170657354 * cm.me_c2,
            0.17497843704813132,
            0.18212834273648712 * cm.me_c2 / cm.k_boltz,
        )
        result = SOLVER.dsigma_E_dT(*args)
        error = abs(result.value - DD_SERIES.dsigma_E_dT(*args).value)
        assert result.estimated_rel_error >= 1e-7
        assert error <= result.estimated_abs_error
        assert error * args[-1] < 1e-10 * DD_SERIES.sigma_E(*args).value


# ── Vec methods: verify vectorized wrappers match scalar calls ────────────

VEC_KERNELS = [
    ("quadrature", lambda: cm.ComptonKernelQuadrature(64)),
    ("power_series", lambda: cm.ComptonPowerSeries()),
    ("asymptotic", lambda: cm.ComptonKernelAsymptoticSeries()),
    ("solver", lambda: cm.ComptonKernelSolver()),
    ("series_solver", lambda: cm.ComptonKernelSeriesSolver()),
    ("approximate_solver", lambda: cm.ComptonKernelApproximateSolver()),
]

VEC_E_PRIME_KEV = np.array([9.5, 10.0, 10.5, 11.0, 12.0])


class TestVecMethods:
    """sigma_E_vec / dsigma_E_dT_vec must match element-wise scalar calls."""

    @pytest.mark.parametrize("name,make_kernel", VEC_KERNELS, ids=[k[0] for k in VEC_KERNELS])
    def test_sigma_E_vec(self, name, make_kernel):
        kernel = make_kernel()
        E = 10.0 * cm.kev
        Ep_arr = VEC_E_PRIME_KEV * cm.kev
        xi, T = 0.0, 1.0 * cm.kev_kelvin

        values, errors = kernel.sigma_E_vec(E, Ep_arr, xi, T)

        for i, Ep in enumerate(Ep_arr):
            scalar = kernel.sigma_E(E, float(Ep), xi, T)
            assert values[i] == pytest.approx(scalar.value, rel=0, abs=0), f"value mismatch at i={i}"
            assert errors[i] == pytest.approx(scalar.estimated_abs_error, rel=0, abs=0), f"error mismatch at i={i}"

    @pytest.mark.parametrize("name,make_kernel", VEC_KERNELS, ids=[k[0] for k in VEC_KERNELS])
    def test_dsigma_E_dT_vec(self, name, make_kernel):
        kernel = make_kernel()
        E = 10.0 * cm.kev
        Ep_arr = VEC_E_PRIME_KEV * cm.kev
        xi, T = 0.0, 1.0 * cm.kev_kelvin

        values, errors = kernel.dsigma_E_dT_vec(E, Ep_arr, xi, T)

        for i, Ep in enumerate(Ep_arr):
            scalar = kernel.dsigma_E_dT(E, float(Ep), xi, T)
            assert values[i] == pytest.approx(scalar.value, rel=0, abs=0), f"value mismatch at i={i}"
            assert errors[i] == pytest.approx(scalar.estimated_abs_error, rel=0, abs=0), f"error mismatch at i={i}"


# ── All solvers ──────────────────────────────────────────────────────────


SOLVERS = [cm.ComptonKernelSolver(), cm.ComptonKernelSeriesSolver(), cm.ComptonKernelApproximateSolver()]
SOLVER_IDS = ["default", "series", "approximate"]


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_both_values_equal_separate_calls(solver):
    """sigma_E and dsigma_E_dT return the values of sigma_E_and_dsigma_E_dT."""
    rng = np.random.default_rng(1)
    for _ in range(1000):
        T = 10.0 ** rng.uniform(-2, 3) * cm.kev_kelvin
        E = 10.0 ** rng.uniform(-1, 3) * cm.kev
        E_prime = E * 10.0 ** rng.uniform(-1, 1)
        args = E, E_prime, rng.uniform(-1, 1), T
        sigma, dsigma_dT = solver.sigma_E_and_dsigma_E_dT(*args)
        assert sigma.value == solver.sigma_E(*args).value
        assert dsigma_dT.value == solver.dsigma_E_dT(*args).value


@pytest.mark.parametrize("solver", SOLVERS, ids=SOLVER_IDS)
def test_multigroup_accepts_every_solver(solver):
    """The multigroup integral of each solver agrees with the default within the 5% of the approximation."""
    assert isinstance(solver, cm.ComptonKernelSolverBase)
    bounds = np.array([1, 10, 100]) * cm.kev
    multigroup = cm.ComptonMultigroupKernel(bounds, cm.UniformWeightFunction())
    args = {"num_angle_bins": 2, "T": 10 * cm.kev_kelvin}
    actual, _ = multigroup.compute_sigma_and_dsigma_dT(solver, **args)
    expected, _ = multigroup.compute_sigma_and_dsigma_dT(SOLVER, **args)
    np.testing.assert_allclose(actual, expected, rtol=0.05)


def test_thresholds_are_rejected():
    """The thresholds belong to the series solver. A positional one must not turn on verbose."""
    with pytest.raises(TypeError):
        cm.ComptonKernelSolver(0.03)
    with pytest.raises(TypeError):
        cm.ComptonKernelSolver(power_series_self_tol=0.0)


def test_base_is_abstract():
    with pytest.raises(TypeError, match="No constructor"):
        cm.ComptonKernelSolverBase()
