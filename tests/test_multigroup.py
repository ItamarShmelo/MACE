"""
Multigroup-multiangle kernel tests.

Validates the ComptonMultigroupKernel integration against:
  1. Analytic Planck integral for the denominator
  2. Quadrature convergence (increasing order)
  3. Angle-bin summation consistency
  4. Analytic denominator comparison (numerical vs analytic)
  5. Positivity checks
  6. Conservation / opacity-sum checks
"""

import compton_matrix._compton_multigroup as cm
import numpy as np
import pytest
from compton_matrix._compton_differential_cross_section import ComptonKernelSolver
from compton_matrix._units import k_boltz, kev, kev_kelvin, me_c2
from numerics import central_difference, max_rel_diff, uniform_order_config
from scipy.integrate import quad as scipy_quad

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

BOUNDARIES_KEV = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
BOUNDARIES_ERG = [b * kev for b in BOUNDARIES_KEV]

KERNEL = ComptonKernelSolver()


# ---------------------------------------------------------------------------
# 1. Cold recoil band functions
# ---------------------------------------------------------------------------


class TestColdRecoilBounds:
    """Validate cold_recoil_lo/hi bindings (backed by compute_ridge_bounds at T=0)."""

    def test_forward_scatter_identity(self):
        """At xi=1 (forward scatter), E'=E (no energy change)."""
        for E_kev in [0.1, 1.0, 10.0, 100.0]:
            E_erg = E_kev * kev
            assert cm.cold_recoil_hi(E_erg, 1.0) == pytest.approx(E_erg, rel=1e-12, abs=0.0)

    def test_backscatter_formula(self):
        """At xi=-1 (backscatter), E' = E/(1+2*gamma)."""
        for E_kev in [1.0, 10.0, 100.0, 511.0]:
            E_erg = E_kev * kev
            gamma = E_erg / me_c2
            expected = E_erg / (1.0 + 2.0 * gamma)
            assert cm.cold_recoil_lo(E_erg, -1.0) == pytest.approx(expected, rel=1e-10, abs=0.0)

    def test_monotonic_in_xi(self):
        """cold_recoil is monotonically increasing in xi."""
        E_erg = 10.0 * kev
        xis = np.linspace(-1, 1, 20)
        vals = [cm.cold_recoil_lo(E_erg, xi) for xi in xis]
        assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))

    def test_band_contains_E_for_full_range(self):
        """For xi in [-1, 1], the band is [E/(1+2*gamma), E]."""
        for E_kev in [0.1, 1.0, 50.0, 300.0]:
            E_erg = E_kev * kev
            lo = cm.cold_recoil_lo(E_erg, -1.0)
            hi = cm.cold_recoil_hi(E_erg, 1.0)
            assert lo < E_erg
            assert hi == pytest.approx(E_erg, rel=1e-12, abs=0.0)

    def test_soft_photon_limit(self):
        """For E << m_e c^2, band is very narrow (gamma << 1)."""
        E_erg = 0.01 * kev
        lo = cm.cold_recoil_lo(E_erg, -1.0)
        hi = cm.cold_recoil_hi(E_erg, 1.0)
        band_width = hi - lo
        assert band_width / E_erg < 0.001


# ---------------------------------------------------------------------------
# 2. Angle-integrated matrix
# ---------------------------------------------------------------------------


class TestAngleIntegratedMatrix:
    """Omitting num_angle_bins gives the matrix of a single angle bin."""

    def test_equals_single_bin(self):
        T = 10.0 * kev_kelvin
        mg = cm.ComptonMultigroupKernel(
            energy_group_boundaries=[1.0 * kev, 5.0 * kev, 10.0 * kev],
            weight_function=cm.CappedPlanckWeightFunction(cap_x=25.0),
            config=uniform_order_config(8),
        )
        integrated = mg.compute_sigma_and_dsigma_dT(KERNEL, T=T)
        binned = mg.compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=1, T=T)
        for matrix, single_bin in zip(integrated, binned, strict=True):
            assert np.all(matrix != 0.0)
            np.testing.assert_array_equal(matrix, single_bin[:, :, 0])


# ---------------------------------------------------------------------------
# 3. Hard physics regression tests
# ---------------------------------------------------------------------------


class TestHardPhysicsRegression:
    """Regression tests for physically challenging cases."""

    def test_cold_plasma_narrow_peak(self):
        """Cold-ish plasma (T=1 keV): peak is narrow relative to group width."""
        T = 1.0 * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev]

        mg = cm.ComptonMultigroupKernel(
            energy_group_boundaries=bounds,
            weight_function=cm.CappedPlanckWeightFunction(cap_x=25.0),
            config=uniform_order_config(8),
        )

        S = mg.compute_sigma_and_dsigma_dT(KERNEL, T=T)[0]
        row_sums = S.sum(axis=1)
        assert np.all(row_sums >= 0), "negative row sums"
        assert np.any(row_sums > 0), "all row sums zero at cold T"

    def test_high_energy_backscatter(self):
        """High-energy recoil-shifted backscatter bins."""
        T = 10.0 * kev_kelvin
        bounds = [10.0 * kev, 50.0 * kev, 100.0 * kev]

        mg = cm.ComptonMultigroupKernel(
            energy_group_boundaries=bounds,
            weight_function=cm.CappedPlanckWeightFunction(cap_x=25.0),
            config=uniform_order_config(8),
        )

        S = mg.compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=4, T=T)[0]
        assert S.shape == (2, 2, 4)
        row_sums = S.sum(axis=(1, 2))
        assert np.all(row_sums >= 0), "negative row sums"


# ---------------------------------------------------------------------------
# 4. Group cutoff (outward-from-peak early termination)
# ---------------------------------------------------------------------------


class TestGroupCutoff:
    """Verify outward-from-peak group cutoff produces correct results."""

    def _make_mg(self, bounds, *, order=8, tol=1e-3, cutoff=1e-8):
        return cm.ComptonMultigroupKernel(
            energy_group_boundaries=bounds,
            weight_function=cm.CappedPlanckWeightFunction(cap_x=25.0),
            config=uniform_order_config(order, cutoff_ratio=cutoff),
        )

    def test_cutoff_none_disables_cutoff(self):
        """Setting cutoff_ratio=None disables early termination."""
        cfg = cm.MGIntegrationConfig(cutoff_ratio=None)
        assert cfg.cutoff_ratio is None

    def test_cutoff_zero_rejected(self):
        """cutoff_ratio=0.0 is rejected; use None to disable."""
        with pytest.raises(ValueError, match="cutoff_ratio must be > 0"):
            cm.MGIntegrationConfig(cutoff_ratio=0.0)

    def test_default_cutoff(self):
        assert cm.MGIntegrationConfig().cutoff_ratio == 1e-8

    def test_cutoff_preserves_row_sums(self):
        """Cutoff at 1e-8 should preserve row sums vs very tight cutoff."""
        T = 10.0 * kev_kelvin

        mg_full = self._make_mg(BOUNDARIES_ERG, cutoff=1e-30)
        mg_cut = self._make_mg(BOUNDARIES_ERG, cutoff=1e-8)

        S_full = mg_full.compute_sigma_and_dsigma_dT(KERNEL, T=T)[0]
        S_cut = mg_cut.compute_sigma_and_dsigma_dT(KERNEL, T=T)[0]

        rs_full = S_full.sum(axis=1)
        rs_cut = S_cut.sum(axis=1)

        assert max_rel_diff(rs_cut, rs_full) < 1e-7

    def test_cutoff_skips_groups(self):
        """A cutoff leaves out groups, and only groups that are far from the peak."""
        T = 1.0 * kev_kelvin

        S_full = self._make_mg(BOUNDARIES_ERG, cutoff=None).compute_sigma_and_dsigma_dT(KERNEL, T=T)[0]
        S_cut = self._make_mg(BOUNDARIES_ERG, cutoff=1e-3).compute_sigma_and_dsigma_dT(KERNEL, T=T)[0]

        skipped = (S_cut == 0.0) & (S_full != 0.0)
        assert skipped.any()
        np.testing.assert_array_equal(S_cut[~skipped], S_full[~skipped])
        assert np.all((S_full < 1e-3 * np.diagonal(S_full)[:, np.newaxis])[skipped])

    def test_cutoff_multiangle(self):
        """Cutoff works correctly with multiple angle bins."""
        T = 10.0 * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev]

        mg_full = self._make_mg(bounds, cutoff=1e-30)
        mg_cut = self._make_mg(bounds, cutoff=1e-8)

        S_full = mg_full.compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=4, T=T)[0]
        S_cut = mg_cut.compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=4, T=T)[0]

        rs_full = S_full.sum(axis=(1, 2))
        rs_cut = S_cut.sum(axis=(1, 2))

        assert max_rel_diff(rs_cut, rs_full) < 1e-7

    @pytest.mark.parametrize("T_kev", [1.0, 10.0, 100.0])
    def test_cutoff_is_shared_by_both_matrices(self, T_kev):
        """Both matrices skip the same groups, and the kept elements do not change."""
        T = T_kev * kev_kelvin
        bounds = np.geomspace(0.1, 1000.0, 17) * kev

        full = self._make_mg(bounds, cutoff=None).compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=2, T=T)
        cut = self._make_mg(bounds, cutoff=1e-8).compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=2, T=T)

        # sigma[g, g'] of the outermost evaluated group is below the cutoff.
        kept = full[0].sum(axis=2) >= 1e-8 * np.diagonal(full[0].sum(axis=2))[:, np.newaxis]
        evaluated = kept.copy()
        evaluated[:, 1:] |= kept[:, :-1]
        evaluated[:, :-1] |= kept[:, 1:]
        assert not evaluated.all()

        for matrix_cut, matrix_full in zip(cut, full, strict=True):
            np.testing.assert_array_equal(matrix_cut, np.where(evaluated[:, :, np.newaxis], matrix_full, 0.0))
            lost = np.abs(matrix_full - matrix_cut).sum(axis=(1, 2))
            assert np.all(lost < 1e-7 * np.abs(matrix_full).sum(axis=(1, 2)))


# ---------------------------------------------------------------------------
# 5. Analytic denominator comparison (numerical panel-based vs analytic)
# ---------------------------------------------------------------------------


def _numerical_denom_via_gl(wf, E_lo, E_hi, T, order=24):
    """Compute numerical denominator via high-order GL for reference."""
    ref, _ = scipy_quad(lambda E: wf.weight(E, T), E_lo, E_hi, limit=200)
    return ref


class TestAnalyticDenominatorComparison:
    """Compare numerical denominator (from panel-based GL) against analytic."""

    @pytest.mark.parametrize("T_kev", [1.0, 10.0, 100.0])
    @pytest.mark.parametrize(
        "x_range,rel",
        [
            ((0.1, 5.0), 1e-8),
            ((1.0, 20.0), 1e-8),
            # planck_integral joins two approximations at x = 2; its error here is 5.8e-7.
            ((0.5, 2.5), 5e-6),
        ],
    )
    def test_planck_denom_convergence(self, T_kev, x_range, rel):
        """Numerical GL denominator converges to analytic Planck denominator."""
        T = T_kev * kev_kelvin
        kT = k_boltz * T
        x_lo, x_hi = x_range
        E_lo, E_hi = x_lo * kT, x_hi * kT

        wf = cm.CappedPlanckWeightFunction(cap_x=25.0)
        analytic = wf.compute_denominator(E_lo, E_hi, T)

        ref_scipy = _numerical_denom_via_gl(wf, E_lo, E_hi, T)
        assert analytic == pytest.approx(ref_scipy, rel=rel, abs=0.0), (
            f"analytic vs scipy at T={T_kev} keV, x=[{x_lo},{x_hi}]"
        )

    @pytest.mark.parametrize("T_kev", [1.0, 10.0, 100.0])
    def test_wien_denom(self, T_kev):
        T = T_kev * kev_kelvin
        kT = k_boltz * T
        E_lo, E_hi = 0.5 * kT, 10.0 * kT

        wf = cm.CappedWienWeightFunction(cap_x=25.0)
        analytic = wf.compute_denominator(E_lo, E_hi, T)
        ref_scipy = _numerical_denom_via_gl(wf, E_lo, E_hi, T)
        assert analytic == pytest.approx(ref_scipy, rel=1e-8, abs=0.0)

    @pytest.mark.parametrize("T_kev", [1.0, 10.0])
    def test_uniform_denom(self, T_kev):
        T = T_kev * kev_kelvin
        kT = k_boltz * T
        E_lo, E_hi = 1.0 * kT, 5.0 * kT

        wf = cm.UniformWeightFunction()
        analytic = wf.compute_denominator(E_lo, E_hi, T)
        assert analytic == pytest.approx(E_hi - E_lo, rel=1e-14, abs=0.0)


# ---------------------------------------------------------------------------
# 6. Quadrature convergence (panel order 8, 12, 16, 24)
# ---------------------------------------------------------------------------


class TestPanelOrderConvergence:
    """Verify successive differences decrease as e_panel_order increases."""

    def test_convergence_sequence(self):
        T = 10.0 * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev]
        orders = [8, 12, 16, 24]
        matrices = []

        for order in orders:
            cfg = uniform_order_config(24, e_panel_order=order)
            mg = cm.ComptonMultigroupKernel(
                energy_group_boundaries=bounds, weight_function=cm.CappedPlanckWeightFunction(cap_x=25.0), config=cfg
            )
            S = mg.compute_sigma_and_dsigma_dT(KERNEL, T=T)[0]
            matrices.append(S)

        diffs = [max_rel_diff(matrix, matrices[-1]) for matrix in matrices[:-1]]
        assert diffs[-1] < diffs[0]
        assert diffs[-1] < 1e-4


# ---------------------------------------------------------------------------
# 7. Positivity checks
# ---------------------------------------------------------------------------


class TestPositivity:
    """All matrix entries should be non-negative."""

    @pytest.mark.parametrize("T_kev", [1.0, 10.0, 100.0])
    def test_sigma_nonnegative(self, T_kev):
        T = T_kev * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev, 50.0 * kev]

        mg = cm.ComptonMultigroupKernel(
            energy_group_boundaries=bounds,
            weight_function=cm.CappedPlanckWeightFunction(cap_x=25.0),
            config=uniform_order_config(24),
        )

        S = mg.compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=4, T=T)[0]
        assert np.all(S >= 0), f"negative entries found at T={T_kev} keV: min={S.min():.2e}"


# ---------------------------------------------------------------------------
# 8. Conservation / opacity-sum checks
# ---------------------------------------------------------------------------


class TestConservationSums:
    """Row sums at different panel orders should agree."""

    def test_row_sums_converge(self):
        T = 10.0 * kev_kelvin
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev, 50.0 * kev]

        cfg_lo = uniform_order_config(24, e_panel_order=8)
        cfg_hi = uniform_order_config(24, e_panel_order=24)

        mg_lo = cm.ComptonMultigroupKernel(
            energy_group_boundaries=bounds, weight_function=cm.CappedPlanckWeightFunction(cap_x=25.0), config=cfg_lo
        )
        mg_hi = cm.ComptonMultigroupKernel(
            energy_group_boundaries=bounds, weight_function=cm.CappedPlanckWeightFunction(cap_x=25.0), config=cfg_hi
        )

        S_lo = mg_lo.compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=4, T=T)[0]
        S_hi = mg_hi.compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=4, T=T)[0]

        rs_lo = S_lo.sum(axis=(1, 2))
        rs_hi = S_hi.sum(axis=(1, 2))

        assert max_rel_diff(rs_lo, rs_hi) < 1e-2


# ---------------------------------------------------------------------------
# 9. New config fields
# ---------------------------------------------------------------------------


class TestNewConfigFields:
    """Verify new MGIntegrationConfig fields work correctly."""

    def test_e_panel_order_default(self):
        cfg = cm.MGIntegrationConfig()
        assert cfg.effective_e_panel_order() == 16

    def test_e_panel_order_explicit(self):
        cfg = cm.MGIntegrationConfig(e_panel_order=12)
        assert cfg.effective_e_panel_order() == 12

    def test_log_e_panel_ratio_default(self):
        cfg = cm.MGIntegrationConfig()
        assert cfg.log_e_panel_ratio == 2.0

    def test_log_e_panel_ratio_explicit(self):
        cfg = cm.MGIntegrationConfig(log_e_panel_ratio=3.0)
        assert cfg.log_e_panel_ratio == 3.0

    def test_log_e_panel_ratio_validation(self):
        with pytest.raises(ValueError, match="log_e_panel_ratio"):
            cm.MGIntegrationConfig(log_e_panel_ratio=1.0)
        with pytest.raises(ValueError, match="log_e_panel_ratio"):
            cm.MGIntegrationConfig(log_e_panel_ratio=0.5)

    def test_xi_tail_order_validation(self):
        with pytest.raises(ValueError, match="xi_tail_order"):
            cm.MGIntegrationConfig(xi_tail_order=0)

    def test_e_panel_order_validation(self):
        with pytest.raises(ValueError, match="e_panel_order"):
            cm.MGIntegrationConfig(e_panel_order=0)


# ---------------------------------------------------------------------------
# Full temperature derivative
# ---------------------------------------------------------------------------


def _assert_derivative_matches_differences(weight_function, T_kev, *, rows):
    """dsigma/dT equals a difference quotient of sigma, within the error of that quotient.

    Elements below 1e-3 of the largest one are not compared: rounding in sigma
    dominates their differences. The same holds for row sums that cancel, so the
    rows are compared only where the weight dominates the derivative.
    """
    T = T_kev * kev_kelvin
    mg = cm.ComptonMultigroupKernel(
        energy_group_boundaries=DERIVATIVE_BOUNDS,
        weight_function=weight_function,
        config=cm.MGIntegrationConfig(cutoff_ratio=None),
    )
    derivative = mg.compute_sigma_and_dsigma_dT(KERNEL, T=T)[1]
    # A smaller step leaves mostly rounding noise where sigma barely depends on T.
    differences, error = central_difference(lambda t: mg.compute_sigma_and_dsigma_dT(KERNEL, T=t)[0], T, 6e-3 * T)

    significant = np.abs(derivative) > 1e-3 * np.abs(derivative).max()
    pairs = [(derivative[significant], differences[significant], error[significant])]
    if rows:
        pairs.append((derivative.sum(axis=1), differences.sum(axis=1), error.sum(axis=1)))
    for actual, expected, uncertainty in pairs:
        assert np.all(uncertainty < 1e-2 * np.abs(expected))
        assert np.all(np.abs(actual - expected) < 3.0 * uncertainty + 1e-3 * np.abs(expected))


DERIVATIVE_BOUNDS = [0.1 * kev, 1.0 * kev, 10.0 * kev, 50.0 * kev]


class TestFullDerivative:
    """Validate dsigma_dT against finite differences of sigma."""

    @pytest.mark.parametrize("T_kev", [1.0, 10.0, 100.0])
    @pytest.mark.parametrize(
        "weight_function",
        [
            pytest.param(cm.CappedPlanckWeightFunction(cap_x=25.0), id="CappedPlanck"),
            pytest.param(cm.CappedWienWeightFunction(cap_x=25.0), id="CappedWien"),
            pytest.param(cm.PlanckWeightFunction(cap_x=25.0, group_boundaries=DERIVATIVE_BOUNDS), id="Planck"),
            pytest.param(cm.WienWeightFunction(group_boundaries=DERIVATIVE_BOUNDS), id="Wien"),
        ],
    )
    def test_weighted(self, T_kev, weight_function):
        _assert_derivative_matches_differences(weight_function, T_kev, rows=True)

    @pytest.mark.parametrize("T_kev", [1.0, 10.0, 100.0])
    def test_uniform(self, T_kev):
        """With a uniform weight only the kernel depends on T. At 100 keV the row sums nearly cancel."""
        _assert_derivative_matches_differences(cm.UniformWeightFunction(), T_kev, rows=False)


# ---------------------------------------------------------------------------
# Shifted weight functions -- analytic denominator comparison
# ---------------------------------------------------------------------------

SHIFTED_BOUNDS_3G = [0.1 * kev, 1.0 * kev, 10.0 * kev, 50.0 * kev]


class TestShiftedAnalyticDenominator:
    """Compare shifted compute_denominator against scipy(weight)."""

    @pytest.mark.parametrize("T_kev", [1.0, 10.0, 100.0])
    def test_wien_denom(self, T_kev):
        T = T_kev * kev_kelvin
        wf = cm.WienWeightFunction(group_boundaries=SHIFTED_BOUNDS_3G)
        for i in range(len(SHIFTED_BOUNDS_3G) - 1):
            E_lo = SHIFTED_BOUNDS_3G[i]
            E_hi = SHIFTED_BOUNDS_3G[i + 1]
            computed = wf.compute_denominator(E_lo, E_hi, T)
            ref, _ = scipy_quad(lambda E: wf.weight(E, T), E_lo, E_hi)
            assert computed == pytest.approx(ref, rel=1e-8, abs=0.0), f"Wien group {i}, T={T_kev} keV"

    @pytest.mark.parametrize("T_kev", [1.0, 10.0, 100.0])
    def test_planck_denom(self, T_kev):
        T = T_kev * kev_kelvin
        wf = cm.PlanckWeightFunction(cap_x=25.0, group_boundaries=SHIFTED_BOUNDS_3G)
        for i in range(len(SHIFTED_BOUNDS_3G) - 1):
            E_lo = SHIFTED_BOUNDS_3G[i]
            E_hi = SHIFTED_BOUNDS_3G[i + 1]
            computed = wf.compute_denominator(E_lo, E_hi, T)
            ref, _ = scipy_quad(lambda E: wf.weight(E, T), E_lo, E_hi)
            assert computed == pytest.approx(ref, rel=1e-8, abs=0.0), f"Planck group {i}, T={T_kev} keV"


# ---------------------------------------------------------------------------
# Shifted weight functions -- kernel matrix integration tests
# ---------------------------------------------------------------------------


class TestShiftedWeightKernelMatrix:
    """Verify shifted weight functions produce valid kernel matrices."""

    BOUNDS = SHIFTED_BOUNDS_3G

    @pytest.mark.parametrize("T_kev", [1.0, 10.0, 100.0])
    @pytest.mark.parametrize(
        "wf_factory",
        [
            lambda b: cm.WienWeightFunction(group_boundaries=b),
            lambda b: cm.PlanckWeightFunction(cap_x=25.0, group_boundaries=b),
        ],
        ids=["Wien", "Planck"],
    )
    def test_sigma_finite_and_positive_diagonal(self, T_kev, wf_factory):
        T = T_kev * kev_kelvin
        wf = wf_factory(self.BOUNDS)
        cfg = cm.MGIntegrationConfig(cutoff_ratio=None)
        mg = cm.ComptonMultigroupKernel(
            energy_group_boundaries=self.BOUNDS,
            weight_function=wf,
            config=cfg,
        )
        sigma = mg.compute_sigma_and_dsigma_dT(KERNEL, T=T)[0]
        assert np.all(np.isfinite(sigma))
        assert np.all(np.diag(sigma) > 0)


# ---------------------------------------------------------------------------
# Integrals at fixed incident energy
# ---------------------------------------------------------------------------


class TestGroupsWideInKT:
    """Planck and Wien weights that decay within a small part of the group."""

    @pytest.mark.parametrize("weight", ["planck", "wien"])
    def test_default_e_order_is_converged(self, weight):
        # groups 200 to 300 kT wide
        T = 1e6
        bounds = [100.0 * kev, 120.0 * kev, 145.0 * kev]
        if weight == "planck":
            weight_function = cm.PlanckWeightFunction(cap_x=25.0, group_boundaries=bounds)
        else:
            weight_function = cm.WienWeightFunction(group_boundaries=bounds)

        def matrices(**config):
            multigroup = cm.ComptonMultigroupKernel(bounds, weight_function, cm.MGIntegrationConfig(**config))
            return multigroup.compute_sigma_and_dsigma_dT(KERNEL, num_angle_bins=1, T=T)

        sigma, dsigma_dT = matrices()
        sigma_ref, dsigma_dT_ref = matrices(e_panel_order=128)

        assert max_rel_diff(sigma, sigma_ref, significant=0.01) < 1e-6
        assert max_rel_diff(dsigma_dT, dsigma_dT_ref, significant=0.01) < 1e-4


class TestPartialIntegrals:
    """The integrals over xi, and over E' and xi, at fixed E."""

    @pytest.fixture
    def mg(self):
        bounds = [1.0 * kev, 5.0 * kev, 10.0 * kev]
        return cm.ComptonMultigroupKernel(
            energy_group_boundaries=bounds, weight_function=cm.UniformWeightFunction(), config=uniform_order_config(8)
        )

    def test_xi_integral_sigma_shape(self, mg):
        E = 5.0 * kev
        Ep = 4.0 * kev
        T = 10.0 * kev_kelvin
        n_bins = 4
        result = mg.compute_xi_integral_sigma(KERNEL, E=E, Ep=Ep, num_xi_bins=n_bins, T=T)
        assert result.shape == (n_bins,)
        assert np.all(np.isfinite(result))
        assert np.any(result != 0.0)

    def test_xi_integral_dsigma_dT_shape(self, mg):
        E = 5.0 * kev
        Ep = 4.0 * kev
        T = 10.0 * kev_kelvin
        n_bins = 4
        result = mg.compute_xi_integral_dsigma_dT(KERNEL, E=E, Ep=Ep, num_xi_bins=n_bins, T=T)
        assert result.shape == (n_bins,)
        assert np.all(np.isfinite(result))

    def test_Ep_xi_integral_sigma_shape(self, mg):
        E = 5.0 * kev
        T = 10.0 * kev_kelvin
        n_bins = 4
        result = mg.compute_Ep_xi_integral_sigma(
            KERNEL, E=E, Ep_lo=1.0 * kev, Ep_hi=10.0 * kev, num_xi_bins=n_bins, T=T
        )
        assert result.shape == (n_bins,)
        assert np.all(np.isfinite(result))
        assert np.any(result != 0.0)

    def test_Ep_xi_integral_dsigma_dT_shape(self, mg):
        E = 5.0 * kev
        T = 10.0 * kev_kelvin
        n_bins = 4
        result = mg.compute_Ep_xi_integral_dsigma_dT(
            KERNEL, E=E, Ep_lo=1.0 * kev, Ep_hi=10.0 * kev, num_xi_bins=n_bins, T=T
        )
        assert result.shape == (n_bins,)
        assert np.all(np.isfinite(result))

    @pytest.mark.parametrize("T", [0.0, -1.0, np.nan, np.inf])
    def test_invalid_temperature(self, mg, T):
        E, Ep_lo, Ep_hi = 5.0 * kev, 1.0 * kev, 10.0 * kev
        with pytest.raises(ValueError, match="T must be finite"):
            mg.compute_sigma_and_dsigma_dT(KERNEL, T=T)
        for integral in (mg.compute_xi_integral_sigma, mg.compute_xi_integral_dsigma_dT):
            with pytest.raises(ValueError, match="T must be finite"):
                integral(KERNEL, E, Ep_lo, 1, T)
        for integral in (mg.compute_Ep_xi_integral_sigma, mg.compute_Ep_xi_integral_dsigma_dT):
            with pytest.raises(ValueError, match="T must be finite"):
                integral(KERNEL, E, Ep_lo, Ep_hi, 1, T)

    def test_xi_integral_bin_sum_consistency(self, mg):
        """Sum of N-bin xi integrals should approximate 1-bin result."""
        E = 5.0 * kev
        Ep = 4.0 * kev
        T = 10.0 * kev_kelvin

        result_1 = mg.compute_xi_integral_sigma(KERNEL, E=E, Ep=Ep, num_xi_bins=1, T=T)
        result_4 = mg.compute_xi_integral_sigma(KERNEL, E=E, Ep=Ep, num_xi_bins=4, T=T)

        assert max_rel_diff(result_4.sum(), result_1.sum()) < 0.05
