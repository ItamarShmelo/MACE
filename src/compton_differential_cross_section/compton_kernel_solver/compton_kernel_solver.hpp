#ifndef COMPTON_KERNEL_SOLVER_HPP
#define COMPTON_KERNEL_SOLVER_HPP
/**
 * @file compton_kernel_solver.hpp
 * @brief Adaptive dispatch kernel for Compton scattering.
 *
 * ComptonKernelSolver selects the fastest accurate method at each
 * phase-space point via mutually exclusive regime dispatch:
 *
 *   Asymptotic regime (tau_alpha_max < threshold):
 *     A1. Asymptotic series (double) -- accepted if both self-errors are below
 *         asymp_self_tol.  The roundoff-aware error estimator reports large
 *         errors at ultra-low gamma, triggering escalation to DD.
 *     A2. Asymptotic series (DD) -- each value is accepted if its self-error
 *         is below dd_asymp_self_tol.
 *
 *   Power series regime (tau_alpha_max >= threshold):
 *     P1. Power series (double) -- accepted if both self-errors are below
 *         power_series_self_tol.
 *     P2. Power series (DD, n_max=500) -- each value is accepted if its
 *         self-error is below dd_power_series_self_tol.
 *
 * Every method returns Σ_E and ∂Σ_E/∂T together.  If one of them is not
 * accurate enough in double, both are recomputed in DD.  A value that DD does
 * not deliver either is FAILED_RESULT.  A negative Σ_E is set to zero.
 *
 * Known limitation near the threshold: the threshold is the cost crossover of
 * the two series, not an accuracy boundary. For tau_alpha_max between about
 * 0.025 and the threshold, the divergent asymptotic series is
 * truncation-limited for dsigma_E_dT, and DD does not help. A2 then returns a
 * result whose error exceeds 1e-7 but is reported in estimated_rel_error (at
 * ~1% of these points, up to ~3e-3). sigma_E stays below 1e-7. Replacing these
 * values by the converged DD power series changes group matrices by at most
 * ~1e-7 of the row maximum, so the dispatch keeps its loose DD tolerances and
 * never crosses regimes. Pointwise callers that need dsigma_E_dT to 1e-7
 * should check estimated_rel_error. Any cross-regime fallback must guard
 * against the DD power series, which deep in the asymptotic regime
 * (E/kT <~ 1e-6) can stall with a tiny self-error and a value wrong by many
 * orders of magnitude.
 *
 * All dispatch thresholds are configurable at construction time.
 */

#include "compton_common/compton_common.hpp"
#include "compton_differential_cross_section/compton_kernel_asymptotic_series/compton_kernel_asymptotic_series.hpp"
#include "compton_differential_cross_section/compton_kernel_power_series/compton_kernel_power_series.hpp"

namespace compton {

namespace constants {
constexpr double ASYMP_TAU_ALPHA_THRESHOLD = 0.035;
} // namespace constants

/// Whether both relative error estimates are below tolerance.
[[nodiscard]] inline bool
is_accurate(KernelResults const& results, double const tolerance)
{
    return results.sigma.estimated_rel_error < tolerance &&
           results.dsigma_dT.estimated_rel_error < tolerance;
}

class ComptonKernelSolver {
  public:
    /**
     * @param asymp_tau_alpha_threshold  Dispatch to asymptotic series when
     *        tau * max(alpha+, alpha-) falls below this value.
     * @param power_series_self_tol  Accept the double power series when the
     *        self-reported relative errors of Σ_E and ∂Σ_E/∂T are both below
     *        this tolerance.
     * @param asymp_self_tol  The same for the double asymptotic series.  When
     *        exceeded, the solver escalates to DD within the regime.
     * @param dd_power_series_self_tol  Accept a value of the DD power series
     *        when its self-reported relative error is below this (looser)
     *        tolerance.
     * @param dd_asymp_self_tol  The same for the DD asymptotic series.
     * @param verbose  Print a warning when a value is FAILED_RESULT.
     */
    ComptonKernelSolver(
        double asymp_tau_alpha_threshold = constants::ASYMP_TAU_ALPHA_THRESHOLD,
        double power_series_self_tol = 1e-7,
        double asymp_self_tol = 1e-7,
        double dd_power_series_self_tol = 0.5,
        double dd_asymp_self_tol = 0.5,
        bool verbose = false);

    virtual ~ComptonKernelSolver() = default;

    /**
     * @brief Σ_E and ∂Σ_E/∂T at one point, in one evaluation.
     *
     * Never throws: for invalid arguments both values are FAILED_RESULT.
     */
    [[nodiscard]] virtual KernelResults
    sigma_E_and_dsigma_E_dT(double E, double E_prime, double xi, double T)
        const;

    /// Σ_E alone.  Costs as much as sigma_E_and_dsigma_E_dT.
    [[nodiscard]] virtual ComptonResult
    sigma_E(double E, double E_prime, double xi, double T) const;

    /// ∂Σ_E/∂T alone.  Costs as much as sigma_E_and_dsigma_E_dT.
    [[nodiscard]] virtual ComptonResult
    dsigma_E_dT(double E, double E_prime, double xi, double T) const;

  protected:
    /// Chooses the method and evaluates it.
    [[nodiscard]] virtual KernelResults
    evaluate(KernelParams<double> const& params) const;

  private:
    double asymp_tau_alpha_threshold_;
    double power_series_self_tol_;
    double asymp_self_tol_;
    double dd_power_series_self_tol_;
    double dd_asymp_self_tol_;
    bool verbose_;

    ComptonKernelAsymptoticSeries asymp_series_;
    ComptonKernelAsymptoticSeries asymp_series_dd_;
    ComptonPowerSeries power_series_;
    ComptonPowerSeries power_series_dd_;
};

} // namespace compton

#endif
