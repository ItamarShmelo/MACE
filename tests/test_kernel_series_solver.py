"""
Tests for ComptonKernelSeriesSolver: thresholds and past failures.

The accuracy in every dispatch regime is tested in test_kernel_accuracy.py.
"""

import compton_matrix._compton_kernels as cq
import numpy as np
import pytest
from compton_matrix._compton_kernels import (
    ComptonKernelAsymptoticSeries,
    ComptonKernelSeriesSolver,
    ComptonPowerSeries,
)
from compton_matrix._units import kev, kev_kelvin, me_c2

QUAD_REF = cq.ComptonKernelQuadrature(256, cq.QuadratureForm.PostIBP)
DD_SERIES = ComptonPowerSeries(high_precision=True)
SOLVER = ComptonKernelSeriesSolver()


def _rel_diff(a, b):
    return abs(a - b) / (abs(b) + 1e-300)


# ── Dispatch: which method supplies the result ───────────────────────────

METHODS = {
    "asymptotic": ComptonKernelAsymptoticSeries(),
    "asymptotic-dd": ComptonKernelAsymptoticSeries(high_precision=True),
    "power": ComptonPowerSeries(),
    "power-dd": ComptonPowerSeries(high_precision=True),
}

# (E, E', xi, kT), energies in keV. The solver selects the named method here.
DISPATCH_POINTS = {
    "asymptotic": (10.0, 10.5, 0.0, 0.5),
    "asymptotic-dd": (0.1, 0.101, 0.9, 0.1),
    "power": (100.0, 101.0, 0.0, 100.0),
    "power-dd": (1.0, 1.01, 0.0, 100.0),
}


def _results(kernel, point):
    """Value and error estimate of both quantities."""
    E, Ep, xi, kT = point
    args = E * kev, Ep * kev, xi, kT * kev_kelvin
    results = kernel.sigma_E(*args), kernel.dsigma_E_dT(*args)
    return [(r.value, r.estimated_abs_error) for r in results]


class TestDispatch:
    """The solver returns exactly the result of the method that its thresholds select."""

    @pytest.mark.parametrize("name", METHODS)
    def test_default_thresholds(self, name):
        point = DISPATCH_POINTS[name]
        assert _results(SOLVER, point) == _results(METHODS[name], point)
        other_precision = name.removesuffix("-dd") if name.endswith("-dd") else f"{name}-dd"
        assert _results(SOLVER, point) != _results(METHODS[other_precision], point)

    @pytest.mark.parametrize(
        ("thresholds", "default", "selected"),
        [
            ({"power_series_self_tol": 0.0}, "power", "power-dd"),
            ({"power_series_self_tol": 1.0}, "power-dd", "power"),
            ({"asymp_self_tol": 0.0}, "asymptotic", "asymptotic-dd"),
            ({"asymp_self_tol": 1.0}, "asymptotic-dd", "asymptotic"),
        ],
    )
    def test_self_tolerance_selects_the_precision(self, thresholds, default, selected):
        point = DISPATCH_POINTS[default]
        assert _results(ComptonKernelSeriesSolver(**thresholds), point) == _results(METHODS[selected], point)

    def test_series_switch(self):
        """The series changes where tau * max(alpha+, alpha-) crosses 0.035."""
        gamma, xi = 0.1, 0.0
        rho_minus = np.sqrt(1.0 + gamma**2 / 2.0) - gamma
        kT = 0.035 * np.hypot(rho_minus, 1.0) * me_c2 / kev
        for factor, name in [(1.0 - 1e-8, "asymptotic"), (1.0 + 1e-8, "power")]:
            point = (gamma * me_c2 / kev, gamma * me_c2 / kev, xi, kT * factor)
            any_precision = ComptonKernelSeriesSolver(asymp_self_tol=1.0, power_series_self_tol=1.0)
            assert _results(any_precision, point) == _results(METHODS[name], point)

    @pytest.mark.parametrize(
        ("tolerance", "name"), [("dd_asymp_self_tol", "asymptotic-dd"), ("dd_power_series_self_tol", "power-dd")]
    )
    def test_rejected_double_double_result_is_flagged(self, tolerance, name):
        """There is no further method after double-double: the result is zero with unit error."""
        solver = ComptonKernelSeriesSolver(**{tolerance: 0.0})
        assert _results(solver, DISPATCH_POINTS[name]) == [(0.0, 1.0), (0.0, 1.0)]


# ── Series false convergence ──────────────────────────────────────────────

# omega0 = 10, theta = 10^-0.5, omega'/omega0 = 0.6994. In a ~1e-5 wide band
# of xi around 0.7721104 the change of the P+ - P- difference vanished at a
# single n by cancellation, the power series stopped at n = 6, and the
# double-double result was accepted with a 63% error.
FALSE_CONVERGENCE_POINT = (5109.989506933239, 3573.72722041962, 161.59205661469812)
FALSE_CONVERGENCE_XI = np.linspace(0.7721103633 - 2e-5, 0.7721103633 + 2e-5, 201)


class TestSeriesFalseConvergence:
    @pytest.mark.parametrize("op", ["sigma_E", "dsigma_E_dT"])
    def test_band_vs_q256(self, op):
        E_kev, Ep_kev, T_kev = FALSE_CONVERGENCE_POINT
        E, Ep, T = E_kev * kev, Ep_kev * kev, T_kev * kev_kelvin
        worst = 0.0
        for xi in FALSE_CONVERGENCE_XI:
            qres = getattr(QUAD_REF, op)(E, Ep, xi, T)
            assert qres.estimated_rel_error < 1e-12
            sres = getattr(SOLVER, op)(E, Ep, xi, T)
            worst = max(worst, _rel_diff(sres.value, qres.value))
        assert worst < 1e-7, f"max reldiff={worst:.2e}"


# ── DD power series under extreme P+ - P- cancellation ────────────────────

# omega0 ~ 1e-4 in a relativistic plasma: x+ ~ x- and P+ - P- cancels by ~1e13,
# so any double-rounded input to the DD series shows up at the 1e-5 level.
# References: 60-digit adaptive quadrature of the pre-IBP Kershaw integral.
# Before the fix the DD series returned errors of 5e-5 (sigma) and 4e-4
# (dsigma) with self-reported errors below 1e-7.
EXTREME_CANCELLATION_POINTS = [
    # (E_kev, Ep_kev, xi, T_kev, sigma_ref, dsigma_ref)
    (
        0.06014780586977525,
        0.004823388541701934,
        0.3272052552830874,
        444.1757162303742,
        6.048319393025396e-19,
        1.1049038505990403e-28,
    ),
    (
        0.059184928497752684,
        0.005681327669580214,
        -0.8805526688864665,
        266.7166781675484,
        2.6024330782832904e-18,
        2.75878253735444e-28,
    ),
]


class TestDDPowerSeriesCancellation:
    @pytest.mark.parametrize("E_kev,Ep_kev,xi,T_kev,sigma_ref,dsigma_ref", EXTREME_CANCELLATION_POINTS)
    def test_sigma_E(self, E_kev, Ep_kev, xi, T_kev, sigma_ref, dsigma_ref):
        E, Ep, T = E_kev * kev, Ep_kev * kev, T_kev * kev_kelvin
        assert _rel_diff(DD_SERIES.sigma_E(E, Ep, xi, T).value, sigma_ref) < 1e-10
        assert _rel_diff(SOLVER.sigma_E(E, Ep, xi, T).value, sigma_ref) < 1e-10

    @pytest.mark.parametrize("E_kev,Ep_kev,xi,T_kev,sigma_ref,dsigma_ref", EXTREME_CANCELLATION_POINTS)
    def test_dsigma_E_dT(self, E_kev, Ep_kev, xi, T_kev, sigma_ref, dsigma_ref):
        E, Ep, T = E_kev * kev, Ep_kev * kev, T_kev * kev_kelvin
        assert _rel_diff(DD_SERIES.dsigma_E_dT(E, Ep, xi, T).value, dsigma_ref) < 1e-10
        assert _rel_diff(SOLVER.dsigma_E_dT(E, Ep, xi, T).value, dsigma_ref) < 1e-10


# ── Error estimates under exact cancellation ──────────────────────────────

# In double, sums in the estimates of the power series cancel to exactly zero at
# some points of this band, and quotients with such a denominator overflowed
# (SIGFPE in host codes that trap it). Where Psi + P+ - P- is zero, 0 * inf = NaN
# also hid the roundoff of the derivative: a value 170 times too large reported a
# relative error of 1e-303. Which points cancel depends on the compiler flags.
CANCELLATION_POINT = (6.4014275458529546e-12, 6.4771542821325233e-12, 0.98629010979345111, 1.2e10)
CANCELLATION_XI = [CANCELLATION_POINT[2], *(CANCELLATION_POINT[2] + np.linspace(-1e-6, 1e-6, 2001))]


class TestErrorEstimates:
    @pytest.mark.parametrize("op", ["sigma_E", "dsigma_E_dT"])
    def test_exact_cancellation_in_the_power_series(self, op):
        E, Ep, _, T = CANCELLATION_POINT
        for xi in CANCELLATION_XI:
            result = getattr(METHODS["power"], op)(E, Ep, xi, T)
            reference = getattr(DD_SERIES, op)(E, Ep, xi, T)
            assert np.isfinite([result.estimated_abs_error, result.estimated_rel_error]).all()
            assert abs(result.value - reference.value) <= result.estimated_abs_error
            # Nothing is left of the double result, so a solver must reject it.
            assert result.estimated_rel_error > 1.0

    @pytest.mark.parametrize("op", ["sigma_E", "dsigma_E_dT"])
    @pytest.mark.parametrize("kernel", [METHODS["asymptotic"], QUAD_REF], ids=["asymptotic", "quadrature"])
    def test_value_below_the_denominator_floor(self, kernel, op):
        """10 to 75 keV at kT = 1 keV: the floor of 1e-200 must not hide the relative error of 1e-243."""
        result = getattr(kernel, op)(10.0 * kev, 75.0 * kev, 0.0, kev_kelvin)
        assert 0.0 < abs(result.value) < 1e-240
        ratio = result.estimated_abs_error / abs(result.value)
        assert result.estimated_rel_error == pytest.approx(ratio, rel=1e-12, abs=0.0)


# ── All backends fail: the zero result is flagged ─────────────────────────

# A 1 meV photon scattered forward at 100 keV: both asymptotic series report
# self-errors above 100, and y exceeds the limit of both power series.
ALL_BACKENDS_FAIL_POINT = (1e-6, 0.9999e-6, 1.0 - 1e-11, 100.0)


class TestAllBackendsFail:
    @pytest.mark.parametrize("op", ["sigma_E", "dsigma_E_dT"])
    def test_zero_with_unit_relative_error(self, op):
        E_kev, Ep_kev, xi, T_kev = ALL_BACKENDS_FAIL_POINT
        E, Ep, T = E_kev * kev, Ep_kev * kev, T_kev * kev_kelvin
        result = getattr(SOLVER, op)(E, Ep, xi, T)
        assert result.value == 0.0
        assert result.estimated_rel_error == 1.0
