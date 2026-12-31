"""
Tests for the Kershaw Section 5 rational kernel and the hybrid solver.

Checks the complex scaled exponential integral, the pole decomposition, the
closed-form and Taylor-series pole terms with their analytic derivatives, the
kernel against independent high-precision references, the hybrid solver's
dispatch thresholds, vectorization and complete multigroup matrices.  The
references were generated at 90 decimal digits by
benchmarks/generate_rational_references.py on the performance-analysis branch.
"""

import json
import math
from pathlib import Path

import compton_matrix as cm
import compton_matrix._compton_differential_cross_section as cq
import numpy as np
import pytest
from scipy.special import expn, kve

REFERENCE = json.loads(Path(__file__).with_name("rational_references.json").read_text())
RATIONAL = cm.ComptonKernelRational()
HYBRID = cm.ComptonKernelHybridSolver()
STANDARD = cm.ComptonKernelSolver()
POWER_SERIES = cm.ComptonPowerSeries(eps_rel=1e-10)
DD_SERIES = cm.ComptonPowerSeries(high_precision=True, eps_rel=1e-13)
OPS = ["sigma_E", "dsigma_E_dT"]


# ── Complex scaled exponential integral ──────────────────────────────────


class TestScaledExpint:
    @pytest.mark.parametrize("m,z,expected", REFERENCE["expint"])
    def test_against_references(self, m, z, expected):
        z = complex(*z)
        value = cq._scaled_expint(m, z)
        assert value == pytest.approx(complex(*expected), rel=5e-13, abs=0)
        assert cq._scaled_expint(m, z.conjugate()) == value.conjugate()

    @pytest.mark.parametrize("x", [0.01, 0.99, 1, 3, 10, 50, 127.99, 128, 1000])
    def test_real_axis_and_recurrence(self, x):
        for m in range(1, 17):
            value = cq._scaled_expint(m, x)
            expected = math.exp(x) * expn(m, x) if x < 1 else cq.ehat_cf(m, x)
            assert value == pytest.approx(expected, rel=2e-12, abs=0)
            assert m * cq._scaled_expint(m + 1, x) + x * value == pytest.approx(1.0, rel=3e-13, abs=0)

    @pytest.mark.parametrize(
        "m,z", [(0, 1), (18, 1), (1, 0), (2, -1j), (2, -3), (1, math.inf), (1, complex(1, math.nan))]
    )
    def test_invalid_arguments(self, m, z):
        with pytest.raises(ValueError, match="scaled expint"):
            cq._scaled_expint(m, z)

    def test_extreme_argument(self):
        z = 1e170 - 1e170j
        assert z * cq._scaled_expint(2, z) == pytest.approx(1.0, rel=1e-13, abs=0)

    @pytest.mark.parametrize("m", [1, 2, 5, 17])
    def test_continuity_at_continued_fraction_switch(self, m):
        z = 1e-5 + 128j
        left = cq._scaled_expint(m, z * (1 - 1e-13))
        right = cq._scaled_expint(m, z * (1 + 1e-13))
        assert left == pytest.approx(right, rel=2e-12, abs=0)


# ── Poles of the order-15 fit ────────────────────────────────────────────


class TestPoles:
    def test_poles_and_residues(self):
        poles = cq._rational_poles()
        assert len(poles) == 8
        assert len({z for z, _ in poles}) == 8
        for z, residue in poles:
            assert abs(z) == pytest.approx(1, rel=1e-13, abs=0)
            assert z.real < 0 < z.imag
            assert residue == pytest.approx(z / (8 * (z - 1)), rel=1e-13, abs=0)
        assert 2 * sum(residue.real for _, residue in poles) == pytest.approx(1, rel=1e-13, abs=0)

    @pytest.mark.parametrize("z", np.geomspace(1e-6, 1e6, 13))
    def test_pole_sum_against_rational_fit(self, z):
        def fit(x):
            return 2 * sum((residue / (x - pole)).real for pole, residue in cq._rational_poles())

        root = math.hypot(1, z)
        u = ((1 + z - root) / (1 + z + root)) ** 16
        assert fit(z) == pytest.approx((1 - u) / ((1 + u) * root), rel=1e-13, abs=0)
        assert fit(z) == pytest.approx(fit(1 / z) / z, rel=1e-13, abs=0)
        assert abs(1 - root * fit(z)) <= 2 * (3 - 2 * math.sqrt(2)) ** 16 + 1e-13


# ── Pole terms S, T, U and their τ-derivatives ───────────────────────────


class TestPoleTerms:
    @pytest.mark.parametrize("z,eps,tau,values,slopes", REFERENCE["poles"])
    def test_terms_and_log_derivatives(self, z, eps, tau, values, slopes):
        zeta = complex(*z)
        closed = cq._rational_closed(zeta, eps, tau)
        selected = cq._rational_pole(zeta, eps, tau)
        evaluations = [selected]
        if abs(eps / zeta) <= 0.1:
            evaluations.append(cq._rational_taylor(zeta, eps, tau))
        if closed[3]:
            assert selected[2] >= 2
        else:
            evaluations.append(closed)
        for terms, derivatives, _, _ in evaluations:
            for actual, expected in [(terms, values), (derivatives, slopes)]:
                np.testing.assert_allclose(actual, [complex(*v) for v in expected], rtol=1e-11, atol=0)

    def test_cancellation_and_switch_continuity(self):
        zeta = 1.5 - 0.5j
        assert cq._rational_closed(zeta, 1e-9, 0.2)[3]
        assert not cq._rational_closed(zeta, 0.2, 0.2)[3]
        threshold = abs(zeta) / 32
        left = cq._rational_pole(zeta, threshold * (1 - 1e-12), 0.2)
        right = cq._rational_pole(zeta, threshold * (1 + 1e-12), 0.2)
        assert left[2] > 0
        assert right[2] == 0
        np.testing.assert_allclose(left[:2], right[:2], rtol=1e-10, atol=0)
        with pytest.raises(RuntimeError, match="Taylor argument"):
            cq._rational_taylor(zeta, 0.2, 0.2)

    def test_cancellation_outside_small_ratio_shortcut(self):
        # Just above 1/32 the closed form is tried first. At large tau it
        # still loses over ten bits in U, so the detector must retry the pole.
        args = (1 + 0j, 0.032, 5.0)
        assert cq._rational_closed(*args)[3]
        assert cq._rational_pole(*args) == cq._rational_taylor(*args)


# ── Rational kernel accuracy ─────────────────────────────────────────────


class TestRationalKernel:
    @pytest.mark.parametrize("gamma,gamma_p,xi,tau,kernel,slope", REFERENCE["kernels"])
    def test_against_direct_high_precision_integration(self, gamma, gamma_p, xi, tau, kernel, slope):
        E, Ep, T = gamma * cm.me_c2, gamma_p * cm.me_c2, tau * cm.me_c2 / cm.k_boltz
        delta = math.sqrt(
            (1 + gamma * gamma_p * (1 - xi) / 2) * (1 + (gamma_p - gamma) ** 2 / (2 * gamma * gamma_p * (1 - xi)))
        )
        lambda_plus = delta + (gamma_p - gamma) / 2
        prefactor = 3 * cm.sigma_thomson * cm.me_c2 / (32 * math.pi * E**2 * tau)
        sigma0 = prefactor * math.exp(-(lambda_plus - 1) / tau) / kve(2, 1 / tau)
        for op, expected in [("sigma_E", sigma0 * kernel), ("dsigma_E_dT", sigma0 * slope / T)]:
            result = getattr(RATIONAL, op)(E, Ep, xi, T)
            assert result.value == pytest.approx(expected, rel=1e-8, abs=0)
            assert abs(result.value - expected) <= result.estimated_abs_error
            assert result.estimated_abs_error == pytest.approx(
                abs(result.value) * result.estimated_rel_error, rel=1e-13, abs=0
            )

    @pytest.mark.parametrize("op", OPS)
    @pytest.mark.parametrize("E_kev,Ep_kev,xi,T_kev", [(10, 10.5, 0, 60), (100, 105, 0.5, 100), (100, 85, -0.9, 100)])
    def test_against_quadrature_and_dd(self, op, E_kev, Ep_kev, xi, T_kev):
        args = (E_kev * cm.kev, Ep_kev * cm.kev, xi, T_kev * cm.kev_kelvin)
        quadrature = cm.ComptonKernelQuadrature(256, cm.QuadratureForm.PreIBP)
        reference = getattr(DD_SERIES, op)(*args).value
        integrated = getattr(quadrature, op)(*args).value
        for kernel in (RATIONAL, HYBRID):
            result = getattr(kernel, op)(*args)
            assert result.value == pytest.approx(integrated, rel=1e-8, abs=0)
            assert result.value == pytest.approx(reference, rel=1e-8, abs=0)

    @pytest.mark.parametrize("E_kev,Ep_kev,xi", [(0.01, 0.011, -0.8), (10, 10.5, 0), (300, 250, 0.6)])
    def test_detailed_balance_and_finite_difference(self, E_kev, Ep_kev, xi):
        E, Ep, T = E_kev * cm.kev, Ep_kev * cm.kev, 100 * cm.kev_kelvin
        forward = RATIONAL.sigma_E(E, Ep, xi, T).value
        reverse = RATIONAL.sigma_E(Ep, E, xi, T).value
        assert forward > 0
        assert forward / reverse == pytest.approx((Ep / E) ** 2 * math.exp((E - Ep) / (cm.k_boltz * T)), rel=1e-12)
        step = 1e-4 * T
        slope = (RATIONAL.sigma_E(E, Ep, xi, T + step).value - RATIONAL.sigma_E(E, Ep, xi, T - step).value) / (2 * step)
        assert RATIONAL.dsigma_E_dT(E, Ep, xi, T).value == pytest.approx(slope, rel=1e-7, abs=0)

    @pytest.mark.parametrize("op", OPS)
    def test_invalid_inputs_and_underflow(self, op):
        with pytest.raises(ValueError, match="xi"):
            getattr(RATIONAL, op)(cm.kev, cm.kev, 1.0, cm.kev_kelvin)
        failure = getattr(HYBRID, op)(cm.kev, cm.kev, 1.0, 100 * cm.kev_kelvin)
        assert (failure.value, failure.estimated_abs_error, failure.estimated_rel_error) == (0.0, 1.0, 1.0)
        assert getattr(RATIONAL, op)(cm.kev, 300 * cm.kev, 0.9, cm.kev_kelvin).value == 0.0

    @pytest.mark.parametrize("op", OPS)
    @pytest.mark.parametrize("kernel", [RATIONAL, HYBRID])
    def test_vectorization(self, op, kernel):
        E, T = 12 * cm.kev, 60 * cm.kev_kelvin
        energies = np.array([6, 10, 12, 14, 50]) * cm.kev
        values, errors = getattr(kernel, op + "_vec")(E, energies, 0, T)
        results = [getattr(kernel, op)(E, Ep, 0, T) for Ep in energies]
        np.testing.assert_array_equal(values, [r.value for r in results])
        np.testing.assert_array_equal(errors, [r.estimated_abs_error for r in results])


# ── Hybrid solver dispatch ───────────────────────────────────────────────


class TestHybridDispatch:
    @pytest.mark.parametrize("op", OPS)
    def test_asymptotic_threshold(self, op):
        gamma = 0.1
        E = gamma * cm.me_c2
        transition = 0.035 * math.hypot(math.sqrt(1 + gamma**2 / 2) - gamma, 1) * cm.me_c2 / cm.k_boltz
        for sign, expected in [(-1, STANDARD), (1, RATIONAL)]:
            args = (E, E, 0, transition * (1 + sign * 1e-8))
            assert getattr(HYBRID, op)(*args).value == getattr(expected, op)(*args).value

    @pytest.mark.parametrize("op", OPS)
    @pytest.mark.parametrize("gamma,gamma_p", [(0.1, 0.1), (1.2, 1.2), (0.8, 0.85)])
    def test_cold_dispatch(self, op, gamma, gamma_p):
        args = (gamma * cm.me_c2, gamma_p * cm.me_c2, -0.5, cm.kev_kelvin)
        result = getattr(HYBRID, op)(*args)
        standard = getattr(STANDARD, op)(*args)
        assert result.value == standard.value
        assert result.estimated_abs_error == standard.estimated_abs_error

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
        standard = getattr(STANDARD, op)(*args)
        assert standard.estimated_rel_error >= 1e-7
        result = getattr(HYBRID, op)(*args)
        assert result.estimated_rel_error < standard.estimated_rel_error
        assert result.value == getattr(RATIONAL, op)(*args).value
        assert result.value == pytest.approx(expected, rel=1e-8, abs=0)

    @pytest.mark.parametrize("op", OPS)
    def test_power_series_cancellation_threshold(self, op):
        xi = -0.5
        transition = math.sqrt(0.005 / (1 - xi)) * cm.me_c2
        for sign, expected in [(-1, RATIONAL), (1, POWER_SERIES)]:
            E = transition * (1 + sign * 1e-8)
            args = (E, E, xi, 0.195 * cm.me_c2 / cm.k_boltz)
            result = getattr(HYBRID, op)(*args)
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
            result = getattr(HYBRID, op)(*args)
            assert result.value == getattr(expected, op)(*args).value
            assert result.value == pytest.approx(getattr(DD_SERIES, op)(*args).value, rel=1e-7, abs=0)

    def test_power_series_error_selects_rational(self):
        args = (75 * cm.kev, 42 * cm.kev, -0.5, 25 * cm.kev_kelvin)
        assert POWER_SERIES.sigma_E(*args).estimated_rel_error < 3e-10
        assert POWER_SERIES.dsigma_E_dT(*args).estimated_rel_error >= 3e-10
        assert HYBRID.sigma_E(*args).value == RATIONAL.sigma_E(*args).value
        assert HYBRID.dsigma_E_dT(*args).value == RATIONAL.dsigma_E_dT(*args).value

    @pytest.mark.parametrize("op", OPS)
    @pytest.mark.parametrize("gamma,gamma_p", [(1, 0.8), (0.8, 1), (1.5, 1.5)])
    def test_energy_domain(self, op, gamma, gamma_p):
        args = (gamma * cm.me_c2, gamma_p * cm.me_c2, -0.5, 100 * cm.kev_kelvin)
        with pytest.raises(ValueError, match="below"):
            getattr(RATIONAL, op)(*args)
        result = getattr(HYBRID, op)(*args)
        assert result.value == getattr(POWER_SERIES, op)(*args).value
        assert result.value == pytest.approx(getattr(DD_SERIES, op)(*args).value, rel=1e-7, abs=0)

    @pytest.mark.parametrize("E_kev,Ep_kev,T_kev", [(150, 74.505, 50), (25, 32.586, 25)])
    def test_rational_derivative_near_zero_without_retry(self, E_kev, Ep_kev, T_kev):
        args = (E_kev * cm.kev, Ep_kev * cm.kev, 0.0, T_kev * cm.kev_kelvin)
        direct = RATIONAL.dsigma_E_dT(*args)
        assert direct.estimated_rel_error >= 1e-7
        result = HYBRID.dsigma_E_dT(*args)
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
        result = HYBRID.dsigma_E_dT(*args)
        error = abs(result.value - DD_SERIES.dsigma_E_dT(*args).value)
        assert result.estimated_rel_error >= 1e-7
        assert error <= result.estimated_abs_error
        assert error * args[-1] < 1e-10 * DD_SERIES.sigma_E(*args).value


# ── Multigroup matrices ──────────────────────────────────────────────────


class TestMultigroup:
    @pytest.mark.parametrize("weight", [cm.UniformWeightFunction(), cm.CappedPlanckWeightFunction(cap_x=25)])
    def test_against_dd_verified_solver(self, weight):
        bounds = np.array([0.1, 1, 10, 100]) * cm.kev
        config = cm.MGIntegrationConfig(
            cutoff_ratio=None, xi_order=4, xi_tail_order=4, ep_edge_order=4, ep_interior_order=4, e_panel_order=4
        )
        compute = cm.ComptonMultigroupKernel(bounds, weight, config).compute_sigma_and_dsigma_dT
        args = {"num_angle_bins": 2, "T": 100 * cm.kev_kelvin}
        # Cellwise cancellation in the full derivative can expose roundoff
        # in the baseline double power series. Force its DD verification path.
        references = compute(cm.ComptonKernelSolver(power_series_self_tol=0.0), **args)
        baselines = compute(STANDARD, **args)
        actuals = compute(HYBRID, **args)
        assert (actuals[0] >= 0).all()
        for actual, baseline, reference in zip(actuals, baselines, references, strict=True):
            assert np.isfinite(actual).all()
            assert np.abs(actual - baseline).sum() <= 1e-7 * np.abs(reference).sum()
            assert np.abs(actual - reference).sum() <= 1e-7 * np.abs(reference).sum()
            np.testing.assert_allclose(actual, reference, rtol=1e-7, atol=1e-15 * np.abs(reference).max())
