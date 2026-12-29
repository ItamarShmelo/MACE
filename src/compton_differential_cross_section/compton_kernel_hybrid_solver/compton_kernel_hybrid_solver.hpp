#ifndef COMPTON_KERNEL_HYBRID_SOLVER_HPP
#define COMPTON_KERNEL_HYBRID_SOLVER_HPP
/**
 * @file compton_kernel_hybrid_solver.hpp
 * @brief Compton kernel dispatcher combining the asymptotic series, the
 *        double power series and Kershaw's Section 5 rational kernel.
 *
 * The dispatch keeps the standard asymptotic branch and uses Eq. (38) where
 * the double power series is long or ill conditioned:
 *
 *   1. asymptotic: τ·max(α₊, α₋) < constants::ASYMP_TAU_ALPHA_THRESHOLD,
 *      evaluated by the inherited ComptonKernelSolver.  If the result reports
 *      a relative error of 1e-7 or more and max(γ, γ') < 1, the rational
 *      kernel replaces it, provided that it reports an error below 1e-7
 *   2. power series: max(γ, γ') ≥ 1, outside the rational kernel's domain
 *   3. power series: the double power series is short and well conditioned
 *      (γγ'a ≥ 0.005 and Poisson mean y₋ ≤ 2) and reports a relative error
 *      below 3e-10
 *   4. rational kernel otherwise
 *
 * sigma_E and dsigma_E_dT choose their method independently.  In cases 2-4 a
 * non-finite result, or a negative sigma_E, is a failure.  A failure returns
 * ComptonResult{0, 1, 1, 0} and prints a warning when verbose.
 */

#include "compton_common/compton_common.hpp"
#include "compton_differential_cross_section/compton_kernel_power_series/compton_kernel_power_series.hpp"
#include "compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.hpp"
#include "compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.hpp"

namespace compton {

class ComptonKernelHybridSolver : public ComptonKernelSolver {
  public:
    explicit ComptonKernelHybridSolver(bool verbose = false);

    [[nodiscard]] ComptonResult
    sigma_E(double E, double E_prime, double xi, double T) const override;

    [[nodiscard]] ComptonResult
    dsigma_E_dT(double E, double E_prime, double xi, double T) const override;

  private:
    bool verbose_;
    ComptonKernelRational rational_;
    ComptonPowerSeries power_;

    /// Case 1; throws on failure.
    template <KernelOp Op>
    [[nodiscard]] ComptonResult
    asymptotic(KernelParams<double> const& params) const;

    /// Cases 1-4; throws on failure.
    template <KernelOp Op>
    [[nodiscard]] ComptonResult
    dispatch(KernelParams<double> const& params) const;
};

} // namespace compton

#endif
