#ifndef COMPTON_KERNEL_RATIONAL_HPP
#define COMPTON_KERNEL_RATIONAL_HPP

#include "compton_common/compton_common.hpp"

namespace compton {

/**
 * @brief Section 5 of Kershaw, Prasad and Beason (1986), Eq. (38).
 *
 * Evaluate the order-15 rational approximation directly for photon energies
 * below m_e c². Inputs are in erg and K. The derivative is per kelvin.
 * Use ComptonKernelRationalSolver for regime selection and recovery.
 */
class ComptonKernelRational {
  public:
    [[nodiscard]] ComptonResult
    sigma_E(double E, double E_prime, double xi, double T) const;

    [[nodiscard]] ComptonResult
    dsigma_E_dT(double E, double E_prime, double xi, double T) const;
};

} // namespace compton

#endif
