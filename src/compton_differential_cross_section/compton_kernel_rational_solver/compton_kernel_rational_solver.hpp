#ifndef COMPTON_KERNEL_RATIONAL_SOLVER_HPP
#define COMPTON_KERNEL_RATIONAL_SOLVER_HPP

#include "compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.hpp"

namespace compton {

/// Try Eq. (38) in the power-series regime below the electron rest energy.
/// Retry rejected results in double-double precision. Use the standard
/// solver for cold points, higher energies and final failure handling.
class ComptonKernelRationalSolver : public ComptonKernelSolver {
  public:
    explicit ComptonKernelRationalSolver(bool verbose = false);

    [[nodiscard]] ComptonResult
    sigma_E(double E, double E_prime, double xi, double T) const override;

    [[nodiscard]] ComptonResult
    dsigma_E_dT(double E, double E_prime, double xi, double T) const override;

  private:
    template <KernelOp Op>
    [[nodiscard]] ComptonResult
    dispatch(double E, double E_prime, double xi, double T) const;
};

} // namespace compton

#endif
