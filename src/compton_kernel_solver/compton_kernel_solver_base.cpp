#include "compton_kernel_solver/compton_kernel_solver_base.hpp"
#include "compton_common/compton_common.hpp"

namespace compton {

ComptonResult ComptonKernelSolverBase::sigma_E(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    return sigma_E_and_dsigma_E_dT(E, E_prime, xi, T).sigma;
}

ComptonResult ComptonKernelSolverBase::dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    return sigma_E_and_dsigma_E_dT(E, E_prime, xi, T).dsigma_dT;
}

} // namespace compton
