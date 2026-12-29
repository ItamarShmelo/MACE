#ifndef COMPTON_KERNEL_HYBRID_SOLVER_HPP
#define COMPTON_KERNEL_HYBRID_SOLVER_HPP
/**
 * @file compton_kernel_hybrid_solver.hpp
 * @brief Compton kernel dispatcher combining the asymptotic series, the
 *        double power series and Kershaw's Section 5 rational kernel.
 *
 *   1. asymptotic: τ·max(α₊, α₋) < constants::ASYMP_TAU_ALPHA_THRESHOLD,
 *      evaluated by the inherited ComptonKernelSolver.  If Σ_E or ∂Σ_E/∂T
 *      reports a relative error of 1e-7 or more and max(γ, γ') < 1, the
 *      rational kernel is evaluated too, and each value is taken from the
 *      method that reports the smaller error
 *   2. power series: max(γ, γ') ≥ 1, outside the rational kernel's domain
 *   3. power series: the double power series is short and well conditioned
 *      (γγ'a ≥ 0.005 and Poisson mean y₋ ≤ 2) and reports relative errors
 *      below 3e-10 for both Σ_E and ∂Σ_E/∂T
 *   4. rational kernel otherwise
 *
 * A failure returns ComptonResult{0, 1, 1, 0} and prints a warning when
 * verbose.
 */

#include "compton_common/compton_common.hpp"
#include "compton_differential_cross_section/compton_kernel_power_series/compton_kernel_power_series.hpp"
#include "compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.hpp"
#include "compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.hpp"

namespace compton {

class ComptonKernelHybridSolver : public ComptonKernelSolver {
  public:
    explicit ComptonKernelHybridSolver(bool verbose = false);

  protected:
    [[nodiscard]] KernelResults
    evaluate(KernelParams<double> const& params) const override;

  private:
    ComptonKernelRational rational_;
    ComptonPowerSeries power_;
};

} // namespace compton

#endif
