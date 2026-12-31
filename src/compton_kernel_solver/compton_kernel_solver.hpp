#ifndef COMPTON_KERNEL_SOLVER_HPP
#define COMPTON_KERNEL_SOLVER_HPP
/**
 * @file compton_kernel_solver.hpp
 * @brief Default Compton kernel solver, combining the asymptotic series, the
 *        double power series and Kershaw's Section 5 rational kernel.
 *
 *   1. asymptotic: τ·max(α₊, α₋) < constants::ASYMP_TAU_ALPHA_THRESHOLD.  The
 *      series is evaluated in double, and in double-double if Σ_E or ∂Σ_E/∂T
 *      reports a relative error of 1e-7 or more.  If one of them still does
 *      and max(γ, γ') < 1, the rational kernel is evaluated too, and each
 *      value is taken from the method that reports the smaller error
 *   2. power series: max(γ, γ') ≥ 1, outside the rational kernel's domain
 *   3. power series: the double power series is short and well conditioned
 *      (γγ'a ≥ 0.005 and Poisson mean y₋ ≤ 2) and reports relative errors
 *      below 3e-10 for both Σ_E and ∂Σ_E/∂T
 *   4. rational kernel otherwise
 *
 * Case 2 has no double-double retry: at hot points with an energy above
 * m_e c² the double series does not cancel enough to need one.
 *
 * A failure returns ComptonResult{0, 1, 1, 0} and prints a warning when
 * verbose.  In case 1 with max(γ, γ') ≥ 1, ∂Σ_E/∂T can have a relative error
 * above 1e-7, which estimated_rel_error reports.  See
 * ComptonKernelSeriesSolver, which uses the two series alone and has
 * adjustable thresholds.
 */

#include "compton_common/compton_common.hpp"
#include "compton_kernel_solver/compton_kernel_asymptotic_series/compton_kernel_asymptotic_series.hpp"
#include "compton_kernel_solver/compton_kernel_power_series/compton_kernel_power_series.hpp"
#include "compton_kernel_solver/compton_kernel_rational/compton_kernel_rational.hpp"
#include "compton_kernel_solver/compton_kernel_solver_base.hpp"

namespace compton {

class ComptonKernelSolver final : public ComptonKernelSolverBase {
  public:
    /// @param verbose  Print a warning when a value is FAILED_RESULT.
    explicit ComptonKernelSolver(bool verbose = false);

    /// Both values come from one evaluation.
    [[nodiscard]] KernelResults
    sigma_E_and_dsigma_E_dT(double E, double E_prime, double xi, double T)
        const override;

  private:
    /// Chooses the method and evaluates it.
    [[nodiscard]] KernelResults
    evaluate(KernelParams<double> const& params) const;

    bool verbose_;
    ComptonKernelAsymptoticSeries asymptotic_;
    ComptonKernelAsymptoticSeries asymptotic_dd_;
    ComptonPowerSeries power_;
    ComptonKernelRational rational_;
};

} // namespace compton

#endif
