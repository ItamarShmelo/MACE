#ifndef COMPTON_KERNEL_SOLVER_BASE_HPP
#define COMPTON_KERNEL_SOLVER_BASE_HPP
/**
 * @file compton_kernel_solver_base.hpp
 * @brief Interface of the kernel solvers.
 *
 * A solver selects a method for every phase-space point.  ComptonKernelSolver
 * is the default.  compton_kernel_alternatives/ has the others.  The
 * multigroup integration accepts any of them.
 */

#include "compton_common/compton_common.hpp"

namespace compton {

class ComptonKernelSolverBase {
  public:
    virtual ~ComptonKernelSolverBase() = default;

    /**
     * @brief Σ_E and ∂Σ_E/∂T at one point.
     *
     * Never throws: a value that cannot be computed is FAILED_RESULT.  For
     * invalid arguments both are.
     */
    [[nodiscard]] virtual KernelResults
    sigma_E_and_dsigma_E_dT(double E, double E_prime, double xi, double T)
        const = 0;

    /// Σ_E alone.  Unless overridden, costs as much as both values.
    [[nodiscard]] virtual ComptonResult
    sigma_E(double E, double E_prime, double xi, double T) const;

    /// ∂Σ_E/∂T alone.  Unless overridden, costs as much as both values.
    [[nodiscard]] virtual ComptonResult
    dsigma_E_dT(double E, double E_prime, double xi, double T) const;
};

} // namespace compton

#endif
