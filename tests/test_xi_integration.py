"""
Tests for the xi (mu) integration strategy.

Validates the integration branches:
  1. Matrices against a higher order for each position of the peak:
     - endpoint-localized (peak near xi=1 and narrow): rlog over full bin
     - interior peak (three-region split): left tail + core + right tail
     - peak left or right of a bin, or wider than it: plain GL over full bin
  2. Extreme energy ratios: no exceptions, positive finite results
  3. Log/rlog clustering sanity check
  4. Endpoint-localized predicate: direct unit tests
  5. Regression sweep: last-bin accuracy across temperatures
"""

import math

import compton_matrix._compton_multigroup as cm
import numpy as np
import pytest
from compton_matrix._compton_differential_cross_section import ComptonKernelSolver
from compton_matrix._units import kev, kev_kelvin
from numerics import max_rel_diff, uniform_order_config

KERNEL = ComptonKernelSolver()

# At order 24 the largest error against converged matrices is 1.1e-4, and 6e-4 in
# the last bin at 1e-4 keV. Order 48 is converged to 1e-5 or better in all cases.
ORDER = 24
REFERENCE_ORDER = 48
MAX_REL_ERROR = 5e-3
SIGNIFICANT = 1e-4  # of the largest matrix element


def _make_mg(bounds_erg, *, order=ORDER):
    return cm.ComptonMultigroupKernel(
        energy_group_boundaries=bounds_erg,
        weight_function=cm.UniformWeightFunction(),
        config=uniform_order_config(order, xi_peak_k=10.0),
    )


def _matrices(bounds_erg, T, num_angle_bins=8):
    """sigma at the tested and at the reference order."""
    return [
        _make_mg(bounds_erg, order=order).compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=num_angle_bins, T=T)[0]
        for order in (ORDER, REFERENCE_ORDER)
    ]


# ---------------------------------------------------------------------------
# 1. Matrices for each position of the peak in xi
# ---------------------------------------------------------------------------


def _bounds(gammas, half_width):
    """Group boundaries around photon energies given in units of m_e c^2."""
    return [factor * gamma * 511.0 * kev for gamma in gammas for factor in (1.0 - half_width, 1.0 + half_width)]


class TestPeakPositions:
    @pytest.mark.parametrize(
        ("gammas", "half_width", "T_kev"),
        [
            # Peak at xi = 1 and narrow: reflected-log rule
            pytest.param([0.1], 0.05, 0.1, id="endpoint"),
            # Peak wider than the bins: no reflected-log rule
            pytest.param([1.0, 2.0], 0.1, 511.0, id="broad"),
            # Groups far apart: xi_pk = -7 from 0.1 to 0.5, so the peak lies left of all bins
            pytest.param([0.1, 0.5], 0.1, 0.1, id="left"),
        ],
    )
    def test_vs_reference(self, gammas, half_width, T_kev):
        S, S_ref = _matrices(_bounds(gammas, half_width), T_kev * kev_kelvin)
        assert max_rel_diff(S, S_ref, significant=SIGNIFICANT) < MAX_REL_ERROR


class TestInteriorPeak:
    """gamma = 10, gamma_p = 15, T = 0.1 keV: narrow peak inside the last bin.

    d = 5, xi_pk = 1 - 5/150 ≈ 0.967, sigma_xi ≈ 5.5e-4,
    half_w ≈ 0.013.  Peak window [0.954, 0.980] sits inside the last
    8-bin angle bin [0.75, 1 - 1e-10] and far right of the first bin [-1, -0.75].
    """

    @pytest.fixture(scope="class")
    @classmethod
    def matrices(cls):
        return _matrices(_bounds([10.0, 15.0], 0.05), 0.1 * kev_kelvin)

    def test_vs_reference(self, matrices):
        S, S_ref = matrices
        assert np.all(np.isfinite(S))
        assert max_rel_diff(S, S_ref, significant=SIGNIFICANT) < MAX_REL_ERROR

    def test_downscatter_is_in_the_last_bin(self, matrices):
        """15 -> 10 m_e c^2 has all of its cross section in the bin that holds the peak."""
        S, S_ref = matrices
        assert S_ref[2, 0, -1] > SIGNIFICANT * S_ref.max()
        assert max_rel_diff(S[2, 0, -1], S_ref[2, 0, -1]) < MAX_REL_ERROR
        assert np.all(S[2, 0, :-1] <= 1e-12 * S_ref[2, 0, -1])

    def test_no_upscatter_in_a_cold_plasma(self, matrices):
        for S in matrices:
            assert np.all(S[0, 2] == 0.0)


# ---------------------------------------------------------------------------
# 2. Extreme energy ratios
# ---------------------------------------------------------------------------


class TestExtremeEnergyRatios:
    """gamma_p/gamma in {0.01, 100}: xi_pk far left, results positive/finite."""

    @pytest.mark.parametrize("ratio", [0.01, 100.0])
    def test_positive_finite(self, ratio):
        E_in = 10.0 * kev
        E_out = ratio * E_in
        lo = min(E_in, E_out) * 0.5
        hi = max(E_in, E_out) * 2.0
        mid = math.sqrt(lo * hi)
        bounds = sorted({lo, mid, hi})
        T = 1.0 * kev_kelvin

        mg = _make_mg(bounds)
        S = mg.compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=4, T=T)[0]

        assert np.all(np.isfinite(S)), "non-finite entries at extreme ratio"
        assert np.all(S >= 0), "negative entries at extreme ratio"
        assert np.all(np.einsum("ggx->g", S) > 0), "no scattering within a group"


# ---------------------------------------------------------------------------
# 3. Log/rlog clustering sanity check
# ---------------------------------------------------------------------------


class TestLogRlogClustering:
    """Verify log clusters near lower end and rlog near upper end."""

    def test_left_peaked_function(self):
        """log should outperform rlog for f(x) = exp(-1000*x)."""
        span = 1.0
        eps = 1e-10

        def f(x):
            return math.exp(-1000.0 * x)

        from scipy.integrate import quad

        ref, _ = quad(f, eps, span)

        log_val = cm.adaptive_log_legendre_integrate(f, 8, eps, span, tol=1e-15, max_depth=0)
        rlog_val = cm.adaptive_rlog_legendre_integrate(f, 8, eps, span, tol=1e-15, max_depth=0)

        log_err = abs(log_val - ref) / abs(ref)
        rlog_err = abs(rlog_val - ref) / abs(ref)

        assert log_err < rlog_err, (
            f"log should be more accurate for left-peaked: log_err={log_err:.2e}, rlog_err={rlog_err:.2e}"
        )

    def test_right_peaked_function(self):
        """rlog should outperform log for g(x) = exp(-1000*(span-x))."""
        span = 1.0
        eps = 1e-10

        def g(x):
            return math.exp(-1000.0 * (span - x))

        from scipy.integrate import quad

        ref, _ = quad(g, eps, span)

        log_val = cm.adaptive_log_legendre_integrate(g, 8, eps, span, tol=1e-15, max_depth=0)
        rlog_val = cm.adaptive_rlog_legendre_integrate(g, 8, eps, span, tol=1e-15, max_depth=0)

        log_err = abs(log_val - ref) / abs(ref)
        rlog_err = abs(rlog_val - ref) / abs(ref)

        assert rlog_err < log_err, (
            f"rlog should be more accurate for right-peaked: log_err={log_err:.2e}, rlog_err={rlog_err:.2e}"
        )


# ---------------------------------------------------------------------------
# 4. Endpoint-localized predicate: direct unit tests
# ---------------------------------------------------------------------------


class TestEndpointLocalizedPredicate:
    """Direct unit tests for the endpoint-localized branch selection predicate."""

    def test_threshold_constant(self):
        assert cm.XI_ENDPOINT_EPS == 0.1

    def test_exactly_elastic(self):
        """gamma = gamma_p: peak_distance = 0, sigma_xi = 0 -> True."""
        assert cm.endpoint_localized_xi(1.0, 1.0, 0.001) is True

    def test_narrow_near_endpoint(self):
        """Small delta_gamma, small sigma_xi -> True."""
        assert cm.endpoint_localized_xi(1.0, 1.001, 0.001) is True

    def test_broad_kernel_rejected(self):
        """Large sigma_xi (~0.87) exceeds XI_ENDPOINT_EPS -> False."""
        assert cm.endpoint_localized_xi(1.0, 2.0, 1.0) is False

    def test_peak_far_from_endpoint(self):
        """Peak distance > sigma_xi -> False, even if sigma_xi is small."""
        assert cm.endpoint_localized_xi(0.1, 0.5, 1e-6) is False

    def test_zero_tau_elastic(self):
        """T=0, gamma=gamma_p: sigma_xi=0, peak_distance=0 -> True."""
        assert cm.endpoint_localized_xi(1.0, 1.0, 0.0) is True

    def test_zero_tau_nonelastic(self):
        """T=0, gamma != gamma_p: sigma_xi=0 but peak_distance > 0 -> False."""
        assert cm.endpoint_localized_xi(1.0, 2.0, 0.0) is False

    def test_near_elastic_cusp_hot(self):
        """Hot T, same-group: |dg|/gamma <= eps and the peak touches xi = 1 -> True."""
        # gamma=0.1, gamma_p=0.105, tau=2.0
        # |dg|/gamma = 0.05 <= 0.1
        assert cm.endpoint_localized_xi(0.1, 0.105, 2.0) is True

    def test_near_elastic_cusp_cold_rejected(self):
        """Cold T, same-group: the peak lies many sigma_xi below xi = 1 -> False."""
        # gamma=0.1, gamma_p=0.105, tau=1e-8
        # peak_distance = 0.005/0.0105 = 0.48, sigma_xi = 9.5e-4
        assert cm.endpoint_localized_xi(0.1, 0.105, 1e-8) is False

    def test_near_elastic_cusp_cold_thermal_photon(self):
        """Cool T, low-energy photon: sigma_xi > eps, but the forward cusp dominates -> True."""
        # kT = 0.1 keV, E = 1 keV, E'/E = 1 + 3e-4
        # sigma_xi = 0.43 > 0.1, so condition A fails, and |dg|/gamma = 3e-4
        tau = 0.1 / 511.0
        gamma = 1.0 / 511.0
        assert cm.endpoint_localized_xi(gamma, gamma * (1.0 + 3e-4), tau) is True

    def test_far_group_hot(self):
        """Hot T, far groups: |dg|/gamma >> eps -> False."""
        # gamma=0.1, gamma_p=0.5, tau=2.0
        # |dg|/gamma = 0.4/0.1 = 4.0 >> 0.1
        assert cm.endpoint_localized_xi(0.1, 0.5, 2.0) is False

    def test_near_elastic_cusp_resolvable_peak_rejected(self):
        """High-energy photon: |dg|/gamma <= eps but the peak is many sigma_xi from 1."""
        # gamma=10, gamma_p=9.28, tau=10^-2.5
        # peak_distance = 0.72/92.8 = 7.8e-3, sigma_xi = 8.5e-4
        assert cm.endpoint_localized_xi(10.0, 9.28, 10**-2.5) is False


class TestNearElasticHighEnergyXiIntegral:
    """Full-range xi integral where the near-elastic cusp shortcut used to misfire.

    The reflected-log rule over [-1, 1] missed the narrow interior peak and
    returned a value 98% low at the default orders.
    """

    def test_default_orders_vs_adaptive(self):
        from scipy.integrate import quad

        me_c2 = 511.0 * kev
        gamma, gamma_p, tau = 10.0, 9.28, 10**-2.5
        E, Ep = gamma * me_c2, gamma_p * me_c2
        T = tau * 511.0 * kev_kelvin

        mg = cm.ComptonMultigroupKernel(
            energy_group_boundaries=[1e-3 * me_c2, 100.0 * me_c2],
            weight_function=cm.UniformWeightFunction(),
            config=cm.MGIntegrationConfig(),
        )
        value = mg.compute_xi_integral_sigma(KERNEL, E, Ep, 1, T)[0]

        dg = abs(gamma_p - gamma)
        xi_pk = 1.0 - dg / (gamma * gamma_p)
        sigma_xi = math.sqrt(tau * dg * (2.0 + dg)) / (gamma * gamma_p)
        xi_max = 1.0 - 1e-14
        interior = [xi_pk + k * sigma_xi for k in (-30, -10, -3, 0, 3, 10, 30)]
        edges = [-1.0] + [x for x in interior if -1.0 < x < xi_max] + [xi_max]
        ref = sum(
            quad(lambda x: KERNEL.sigma_E(E, Ep, x, T).value, a, b, epsabs=0.0, epsrel=1e-12, limit=400)[0]
            for a, b in zip(edges[:-1], edges[1:], strict=True)
        )
        rel = abs(value / ref - 1.0)
        assert rel < 1e-3, f"default-order xi integral rel err = {rel:.2e}"


class TestNearElasticColdXiIntegral:
    """Full-range xi integral for a near-elastic thermal photon below tau = 1e-3.

    The forward cusp makes the integrand rise steeply toward xi = 1. When the
    near-elastic condition was limited to tau > 1e-3, plain GL integrated it
    and the default-order value was off by up to 1e-2.
    """

    @pytest.mark.parametrize("ratio", [1.0 + 1e-4, 1.0 + 3e-4, 1.0 - 3e-4])
    def test_default_orders_vs_adaptive(self, ratio):
        from scipy.integrate import quad

        E, Ep, T = 1.0 * kev, ratio * kev, 0.1 * kev_kelvin

        mg = cm.ComptonMultigroupKernel(
            energy_group_boundaries=[0.5 * kev, 2.0 * kev],
            weight_function=cm.UniformWeightFunction(),
            config=cm.MGIntegrationConfig(),
        )
        value = mg.compute_xi_integral_sigma(KERNEL, E, Ep, 1, T)[0]

        xi_max = 1.0 - 1e-14
        edges = [-1.0, 0.0, 0.9, 0.99] + [1.0 - 10.0**-k for k in range(3, 14)] + [xi_max]
        ref = sum(
            quad(lambda x: KERNEL.sigma_E(E, Ep, x, T).value, a, b, epsabs=0.0, epsrel=1e-8, limit=400)[0]
            for a, b in zip(edges[:-1], edges[1:], strict=True)
        )
        rel = abs(value / ref - 1.0)
        assert rel < 1e-6, f"default-order xi integral rel err = {rel:.2e}"


# ---------------------------------------------------------------------------
# 5. Regression sweep: last-bin accuracy across temperatures
# ---------------------------------------------------------------------------


class TestEndpointLocalizedRegression:
    """Last-bin convergence at 9 log-spaced T points, one in every regime of the xi rule."""

    @pytest.mark.parametrize("T_kev", [1e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    def test_last_bin_convergence(self, T_kev):
        S, S_ref = _matrices(_bounds([0.1], 0.05), T_kev * kev_kelvin)
        assert S_ref[0, 0, -1] > 0.0
        assert max_rel_diff(S[0, 0, -1], S_ref[0, 0, -1]) < MAX_REL_ERROR
