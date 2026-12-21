#ifndef COMPTON_KERNEL_RATIONAL_SOLVER_HPP
#define COMPTON_KERNEL_RATIONAL_SOLVER_HPP

#include "compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.hpp"

namespace compton {

/// Keep the standard asymptotic branch. For hotter points use the double
/// power series where it is short and well conditioned, and Kershaw's
/// Eq. (38) elsewhere within its sub-rest-energy domain.
class ComptonKernelRationalSolver : public ComptonKernelSolver {
  public:
    explicit ComptonKernelRationalSolver(bool verbose = false);

    [[nodiscard]] ComptonResult
    sigma_E(double E, double E_prime, double xi, double T) const override;

    [[nodiscard]] ComptonResult
    dsigma_E_dT(double E, double E_prime, double xi, double T) const override;

  private:
    bool verbose_;
    ComptonPowerSeries power_;

    template <KernelOp Op>
    [[nodiscard]] ComptonResult
    dispatch(double E, double E_prime, double xi, double T) const;
};

} // namespace compton

#endif
