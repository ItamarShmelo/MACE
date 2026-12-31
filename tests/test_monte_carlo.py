"""
Monte Carlo multigroup kernel tests.

Validates ComptonMonteCarloKernel against:
  1. Weight functions
  2. Kernel multipliers
  3. Seed reproducibility
  4. Deterministic matrices, within the statistical error
"""

import math

import compton_matrix._compton_multigroup as cm
import numpy as np
import pytest
from compton_matrix._compton_differential_cross_section import ComptonKernelSolver
from compton_matrix._units import kev, kev_kelvin
from numerics import assert_statistically_equal, mean_and_standard_error

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

BOUNDARIES_KEV = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
BOUNDARIES_ERG = [b * kev for b in BOUNDARIES_KEV]
G = len(BOUNDARIES_ERG) - 1

NUM_SAMPLES = 2_000_000
SEED = 42


def _make_mc(bounds, *, weight_function=None, num_samples=NUM_SAMPLES, seed=SEED):
    if weight_function is None:
        weight_function = cm.CappedWienWeightFunction(cap_x=25.0)
    return cm.ComptonMonteCarloKernel(
        energy_group_boundaries=bounds,
        weight_function=weight_function,
        config=cm.MCIntegrationConfig(num_samples=num_samples, seed=seed, discard_out_of_grid=True),
    )


# ---------------------------------------------------------------------------
# 1. Weight function invariance
# ---------------------------------------------------------------------------


class TestWeightFunctionInvariance:
    """Wien vs Planck produce different but valid matrices."""

    def test_different_weights_different_results(self):
        T = 10.0 * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev]

        mc_wien = _make_mc(bounds, weight_function=cm.CappedWienWeightFunction(cap_x=25.0))
        mc_planck = _make_mc(bounds, weight_function=cm.CappedPlanckWeightFunction(cap_x=25.0))

        S_wien = mc_wien.compute_sigma_matrix(T=T)
        S_planck = mc_planck.compute_sigma_matrix(T=T)

        assert S_wien.shape == S_planck.shape
        assert not np.allclose(S_wien, S_planck, rtol=0.01, atol=0), (
            "Wien and Planck should produce meaningfully different matrices"
        )

    def test_all_weights_positive(self):
        """All weight functions produce non-negative matrices."""
        T = 10.0 * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev]

        for wf in [
            cm.CappedWienWeightFunction(cap_x=25.0),
            cm.CappedPlanckWeightFunction(cap_x=25.0),
            cm.UniformWeightFunction(),
        ]:
            mc_obj = _make_mc(bounds, weight_function=wf)
            S = mc_obj.compute_sigma_matrix(T=T)
            assert np.all(S >= 0), f"negative entries with {type(wf).__name__}"

    def test_row_sums_positive(self):
        """Row sums are positive for all weight functions."""
        T = 10.0 * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev]

        for wf in [
            cm.CappedWienWeightFunction(cap_x=25.0),
            cm.CappedPlanckWeightFunction(cap_x=25.0),
            cm.UniformWeightFunction(),
        ]:
            mc_obj = _make_mc(bounds, weight_function=wf)
            S = mc_obj.compute_sigma_matrix(T=T)
            rs = S.sum(axis=1)
            assert np.all(rs > 0), f"non-positive row sums with {type(wf).__name__}"


# ---------------------------------------------------------------------------
# 2. Kernel multiplier correctness
# ---------------------------------------------------------------------------


class TestKernelMultiplier:
    """Explicit ConstantMultiplier matches default-argument call."""

    def test_constant_multiplier_matches_default(self):
        T = 10.0 * kev_kelvin

        mc_default = _make_mc(BOUNDARIES_ERG, seed=99)
        mc_explicit = _make_mc(BOUNDARIES_ERG, seed=99)

        S_default = mc_default.compute_sigma_matrix(T=T)
        S_explicit = mc_explicit.compute_sigma_matrix(T=T, multiplier=cm.ConstantMultiplier())

        np.testing.assert_allclose(S_default, S_explicit, rtol=1e-12, atol=0)

    def test_constant_multiplier_multiangle(self):
        T = 10.0 * kev_kelvin

        mc_default = _make_mc(BOUNDARIES_ERG, seed=99)
        mc_explicit = _make_mc(BOUNDARIES_ERG, seed=99)

        S_default = mc_default.compute_sigma_matrix(num_angle_bins=4, T=T)
        S_explicit = mc_explicit.compute_sigma_matrix(num_angle_bins=4, T=T, multiplier=cm.ConstantMultiplier())

        np.testing.assert_allclose(S_default, S_explicit, rtol=1e-12, atol=0)


# ---------------------------------------------------------------------------
# 3. Seed reproducibility
# ---------------------------------------------------------------------------


class TestSeedReproducibility:
    """Same seed produces reproducible results (within FP reduction noise)."""

    def test_same_seed_same_result(self):
        T = 10.0 * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev]

        mc1 = _make_mc(bounds, seed=123)
        mc2 = _make_mc(bounds, seed=123)

        S1 = mc1.compute_sigma_matrix(T=T)
        S2 = mc2.compute_sigma_matrix(T=T)

        np.testing.assert_allclose(S1, S2, rtol=1e-12, atol=0)

    def test_different_seed_different_result(self):
        T = 10.0 * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev]

        mc1 = _make_mc(bounds, seed=123)
        mc2 = _make_mc(bounds, seed=456)

        S1 = mc1.compute_sigma_matrix(T=T)
        S2 = mc2.compute_sigma_matrix(T=T)

        assert not np.array_equal(S1, S2), "different seeds should produce different results"


# ---------------------------------------------------------------------------
# 4. Basic sanity checks
# ---------------------------------------------------------------------------


class TestBasicSanity:
    """Smoke tests for API and output shape."""

    def test_num_groups(self):
        mc_obj = _make_mc(BOUNDARIES_ERG)
        assert mc_obj.num_groups == G

    def test_group_centers_geometric_mean(self):
        mc_obj = _make_mc(BOUNDARIES_ERG)
        for i in range(G):
            expected = math.sqrt(BOUNDARIES_ERG[i] * BOUNDARIES_ERG[i + 1])
            assert mc_obj.group_centers[i] == pytest.approx(expected, rel=1e-6, abs=0.0)

    def test_output_shape_2d(self):
        mc_obj = _make_mc(BOUNDARIES_ERG, num_samples=1000)
        S = mc_obj.compute_sigma_matrix(T=10.0 * kev_kelvin)
        assert S.shape == (G, G)

    def test_output_shape_3d(self):
        mc_obj = _make_mc(BOUNDARIES_ERG, num_samples=1000)
        S = mc_obj.compute_sigma_matrix(num_angle_bins=4, T=10.0 * kev_kelvin)
        assert S.shape == (G, G, 4)

    def test_angle_sum_matches_integrated(self):
        """Sum over angle bins ~ angle-integrated result."""
        T = 10.0 * kev_kelvin
        mc_obj = _make_mc(BOUNDARIES_ERG)

        S_int = mc_obj.compute_sigma_matrix(T=T)

        mc_obj2 = _make_mc(BOUNDARIES_ERG, seed=SEED)
        S_ang = mc_obj2.compute_sigma_matrix(num_angle_bins=1, T=T)
        S_summed = S_ang.sum(axis=2)

        np.testing.assert_allclose(S_int, S_summed, rtol=1e-12, atol=0)

    def test_invalid_boundaries(self):
        with pytest.raises(ValueError, match="boundaries"):
            cm.ComptonMonteCarloKernel(
                energy_group_boundaries=[5.0 * kev, 1.0 * kev], weight_function=cm.CappedWienWeightFunction(cap_x=25.0)
            )

    @pytest.mark.parametrize("T", [0.0, -1.0, np.nan, np.inf])
    @pytest.mark.parametrize(
        "method",
        ["compute_sigma_matrix", "compute_kernel_derivative_contribution", "compute_dsigma_dT_matrix"],
    )
    def test_invalid_temperature(self, method, T):
        mc_obj = _make_mc(BOUNDARIES_ERG, num_samples=100)
        with pytest.raises(ValueError, match="T must be finite"):
            getattr(mc_obj, method)(T=T)


# ---------------------------------------------------------------------------
# 5. Derivative of the kernel
# ---------------------------------------------------------------------------


class TestKernelDerivative:
    """compute_kernel_derivative_contribution."""

    def test_same_seed_same_result(self):
        T = 10.0 * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev]

        mc1 = _make_mc(bounds, seed=42, num_samples=100_000)
        mc2 = _make_mc(bounds, seed=42, num_samples=100_000)

        dS1 = mc1.compute_kernel_derivative_contribution(T=T)
        dS2 = mc2.compute_kernel_derivative_contribution(T=T)

        np.testing.assert_allclose(dS1, dS2, rtol=1e-12, atol=0)

    def test_derivative_output_shape_2d(self):
        mc_obj = _make_mc(BOUNDARIES_ERG, num_samples=1000)
        dS = mc_obj.compute_kernel_derivative_contribution(T=10.0 * kev_kelvin)
        assert dS.shape == (G, G)

    def test_derivative_output_shape_3d(self):
        mc_obj = _make_mc(BOUNDARIES_ERG, num_samples=1000)
        dS = mc_obj.compute_kernel_derivative_contribution(num_angle_bins=4, T=10.0 * kev_kelvin)
        assert dS.shape == (G, G, 4)


# ---------------------------------------------------------------------------
# 6. Full derivative
# ---------------------------------------------------------------------------


class TestFullDerivative:
    def test_mc_uniform_sanity(self):
        """MC full derivative matches MC kernel-only derivative for Uniform."""
        T = 10.0 * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev]
        wf = cm.UniformWeightFunction()

        mc1 = _make_mc(bounds, weight_function=wf, num_samples=100_000, seed=42)
        mc2 = _make_mc(bounds, weight_function=wf, num_samples=100_000, seed=42)

        full = mc1.compute_dsigma_dT_matrix(T=T)
        kernel_only = mc2.compute_kernel_derivative_contribution(T=T)

        np.testing.assert_allclose(full, kernel_only, rtol=1e-12, atol=0)


# ---------------------------------------------------------------------------
# 7. Monte Carlo against deterministic
# ---------------------------------------------------------------------------


class TestAgainstDeterministic:
    """Both integrators give the same matrices within the statistical error.

    The error is the scatter between seeds, so the test holds for any number of
    threads, although that number changes the random numbers.
    """

    BOUNDS = [1.0 * kev, 5.0 * kev, 10.0 * kev]
    SEEDS = range(1, 33)

    @pytest.mark.parametrize(
        "weight_function",
        [
            pytest.param(cm.UniformWeightFunction(), id="Uniform"),
            pytest.param(cm.CappedPlanckWeightFunction(cap_x=25.0), id="CappedPlanck"),
            pytest.param(cm.CappedWienWeightFunction(cap_x=25.0), id="CappedWien"),
            pytest.param(cm.PlanckWeightFunction(cap_x=25.0, group_boundaries=BOUNDS), id="Planck"),
            pytest.param(cm.WienWeightFunction(group_boundaries=BOUNDS), id="Wien"),
        ],
    )
    def test_sigma_and_derivative(self, weight_function):
        T = 10.0 * kev_kelvin
        deterministic = cm.ComptonMultigroupKernel(
            energy_group_boundaries=self.BOUNDS,
            weight_function=weight_function,
            config=cm.MGIntegrationConfig(cutoff_ratio=None),
        ).compute_sigma_and_dsigma_dT(ComptonKernelSolver(), num_angle_bins=2, T=T)

        kernels = [
            _make_mc(self.BOUNDS, weight_function=weight_function, num_samples=200_000, seed=seed)
            for seed in self.SEEDS
        ]
        for name, reference in zip(["compute_sigma_matrix", "compute_dsigma_dT_matrix"], deterministic, strict=True):
            samples = [getattr(kernel, name)(num_angle_bins=2, T=T) for kernel in kernels]
            assert_statistically_equal(*mean_and_standard_error(samples), reference)
