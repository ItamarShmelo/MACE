#include "compton_differential_cross_section/compton_kernel_rational_solver/compton_kernel_rational_solver.hpp"
#include "compton_differential_cross_section/compton_kernel_rational/rational_details.hpp"
#include "utilities/units.hpp"

#include <algorithm>
#include <cmath>
#include <exception>

namespace compton {

ComptonKernelRationalSolver::ComptonKernelRationalSolver(bool const verbose)
    : ComptonKernelSolver(
          constants::ASYMP_TAU_ALPHA_THRESHOLD,
          1e-7,
          1e-7,
          0.5,
          0.5,
          verbose)
{}

template <ComptonKernelSolver::KernelOp Op>
ComptonResult ComptonKernelRationalSolver::dispatch(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    constexpr bool derivative = Op == KernelOp::dsigma_dT;
    auto const standard = [&] {
        return derivative ? ComptonKernelSolver::dsigma_E_dT(E, E_prime, xi, T)
                          : ComptonKernelSolver::sigma_E(E, E_prime, xi, T);
    };
    if (std::max(E, E_prime) >= units::me_c2) {
        return standard();
    }
    auto const acceptable = [](ComptonResult const& r) {
        return std::isfinite(r.value) && (derivative || r.value >= 0.0) &&
               r.estimated_rel_error < 1e-7;
    };
    try {
        rational::KernelPoint const point(E, E_prime, xi, T);
        auto const& p = point.params;
        if (point.tau * std::max(p.alpha_plus, p.alpha_minus) <
            constants::ASYMP_TAU_ALPHA_THRESHOLD) {
            return standard();
        }
        auto const result = point.evaluate<derivative>();
        if (acceptable(result)) {
            return result;
        }

        // Near a derivative zero the double power series can also lose
        // digits. Retry directly in DD with a tighter tail test.
        ComptonPowerSeries const retry(true, 1e-13);
        auto const precise = derivative ? retry.dsigma_E_dT(E, E_prime, xi, T)
                                        : retry.sigma_E(E, E_prime, xi, T);
        if (acceptable(precise)) {
            return precise;
        }
    } catch (std::exception const&) {
        // Preserve the base solver's validation and failure reporting.
    }
    return standard();
}

ComptonResult ComptonKernelRationalSolver::sigma_E(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    return dispatch<KernelOp::sigma>(E, E_prime, xi, T);
}

ComptonResult ComptonKernelRationalSolver::dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    return dispatch<KernelOp::dsigma_dT>(E, E_prime, xi, T);
}

} // namespace compton
