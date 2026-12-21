#include "compton_differential_cross_section/compton_kernel_rational_solver/compton_kernel_rational_solver.hpp"
#include "compton_differential_cross_section/compton_kernel_rational/rational_details.hpp"
#include "utilities/units.hpp"

#include <algorithm>
#include <cmath>
#include <print>
#include <stdexcept>

namespace compton {

namespace {

constexpr double POWER_SERIES_SELF_TOL = 3e-10;

bool prefer_power_series(rational::KernelPoint const& point)
{
    auto const& p = point.params;

    // At small gamma * gamma' * a, the large terms in P+ and P-
    // cancel. Go directly to the pole sum in that regime.
    constexpr double min_product_a = 0.005;
    if (point.product * p.a < min_product_a) {
        return false;
    }

    // The larger Poisson mean controls the length of the power series.
    // Compare y- = (1/alpha- - rho-) / (2 tau) without subtracting.
    constexpr double max_mean = 2.0;
    return 1.0 / p.alpha_minus <= p.rho_minus + 2.0 * point.tau * max_mean;
}

} // namespace

ComptonKernelRationalSolver::ComptonKernelRationalSolver(bool const verbose)
    : ComptonKernelSolver(
          constants::ASYMP_TAU_ALPHA_THRESHOLD,
          1e-7,
          1e-7,
          0.5,
          0.5,
          verbose),
      verbose_(verbose),
      power_(false, 1e-10)
{}

template <ComptonKernelSolver::KernelOp Op>
ComptonResult ComptonKernelRationalSolver::dispatch(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    constexpr bool derivative = Op == KernelOp::dsigma_dT;
    auto const asymptotic = [&] {
        return derivative ? ComptonKernelSolver::dsigma_E_dT(E, E_prime, xi, T)
                          : ComptonKernelSolver::sigma_E(E, E_prime, xi, T);
    };

    // lambda+ >= 1 implies 1/alpha± >= 1 - gamma'. Avoid computing the
    // kinematics twice when this bound already guarantees the cold branch.
    constexpr double threshold = constants::ASYMP_TAU_ALPHA_THRESHOLD;
    double const tau = T * units::k_boltz / units::me_c2;
    if (tau < threshold * (1.0 - E_prime / units::me_c2)) {
        return asymptotic();
    }

    try {
        rational::KernelPoint const point(E, E_prime, xi, T);
        auto const& p = point.params;
        if (tau * std::max(p.alpha_plus, p.alpha_minus) < threshold) {
            return asymptotic();
        }

        auto const valid = [](ComptonResult const& result) {
            return std::isfinite(result.value) &&
                   (derivative || result.value >= 0.0);
        };
        auto const power = [&] {
            return derivative ? power_.dsigma_E_dT(E, E_prime, xi, T)
                              : power_.sigma_E(E, E_prime, xi, T);
        };
        if (!point.in_domain) {
            auto const result = power();
            if (!valid(result)) {
                throw std::runtime_error("invalid power-series result");
            }
            return result;
        }

        if (prefer_power_series(point)) {
            try {
                auto const result = power();
                if (valid(result) &&
                    result.estimated_rel_error < POWER_SERIES_SELF_TOL) {
                    return result;
                }
            } catch (std::runtime_error const&) {
                // The pole sum does not depend on power-series convergence.
            }
        }

        auto const result = point.evaluate<derivative>();
        if (!valid(result)) {
            throw std::runtime_error("invalid rational result");
        }
        return result;
    } catch (std::exception const& error) {
        if (verbose_) {
            std::println(
                stderr,
                "WARNING rational solver {} failed: {} "
                "(gamma={:.6e}, gamma'={:.6e}, T={:.6e} keV, xi={:.6e})",
                derivative ? "dsigma_E_dT" : "sigma_E",
                error.what(),
                E / units::me_c2,
                E_prime / units::me_c2,
                T / units::kev_kelvin,
                xi);
        }
        return {0.0, 1.0, 1.0, 0};
    }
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
