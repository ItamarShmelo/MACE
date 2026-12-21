#include "compton_differential_cross_section/compton_kernel_hybrid_solver/compton_kernel_hybrid_solver.hpp"
#include "compton_common/compton_common.hpp"
#include "utilities/units.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <print>
#include <stdexcept>
#include <string_view>

namespace compton {

namespace constants {
/// Accept the double power series below this self-reported relative error.
constexpr double HYBRID_POWER_SERIES_SELF_TOL = 3e-10;
/// Convergence tolerance of the double power series.
constexpr double HYBRID_POWER_SERIES_EPS_REL = 1e-10;
/// Below this γγ'a the large terms in P₊ and P₋ cancel.
constexpr double HYBRID_MIN_GAMMA_GAMMA_PRIME_A = 0.005;
/// Largest Poisson mean y₋ for which the double power series counts as short.
constexpr double HYBRID_MAX_POISSON_MEAN = 2.0;
} // namespace constants

ComptonKernelHybridSolver::ComptonKernelHybridSolver(bool const verbose)
    : ComptonKernelSolver(
          constants::ASYMP_TAU_ALPHA_THRESHOLD,
          1e-7,
          1e-7,
          0.5,
          0.5,
          verbose),
      verbose_(verbose),
      power_(false, constants::HYBRID_POWER_SERIES_EPS_REL)
{}

namespace {

template <ComptonKernelSolver::KernelOp Op, typename Kernel>
ComptonResult evaluate_kernel(
    Kernel const& kernel,
    double const E,
    double const E_prime,
    double const xi,
    double const T)
{
    if constexpr (Op == ComptonKernelSolver::KernelOp::sigma) {
        return kernel.sigma_E(E, E_prime, xi, T);
    } else {
        return kernel.dsigma_E_dT(E, E_prime, xi, T);
    }
}

template <ComptonKernelSolver::KernelOp Op>
bool is_valid(ComptonResult const& result)
{
    return std::isfinite(result.value) &&
           (Op == ComptonKernelSolver::KernelOp::dsigma_dT ||
            result.value >= 0.0);
}

/// Whether the double power series is short and well conditioned (case 3).
bool prefer_power_series(
    double const gamma_gamma_p,
    double const tau,
    KershawParams<double> const& p)
{
    // At small γγ'a the large terms in P₊ and P₋ cancel.  Go directly to the
    // pole sum in that regime.
    if (gamma_gamma_p * p.a < constants::HYBRID_MIN_GAMMA_GAMMA_PRIME_A) {
        return false;
    }

    // The larger Poisson mean controls the length of the power series.
    // Compare y₋ = (1/α₋ − ρ₋) / (2τ) without subtracting.
    return 1.0 / p.alpha_minus <=
           p.rho_minus + 2.0 * tau * constants::HYBRID_MAX_POISSON_MEAN;
}

void print_failure(
    std::string_view const method,
    std::exception const& error,
    double const E,
    double const E_prime,
    double const xi,
    double const T)
{
    std::println(
        stderr,
        "WARNING hybrid solver {} failed: {} "
        "(gamma={:.6e}, gamma'={:.6e}, T={:.6e} keV, xi={:.6e})",
        method,
        error.what(),
        E / units::me_c2,
        E_prime / units::me_c2,
        T / units::kev_kelvin,
        xi);
}

} // namespace

template <ComptonKernelSolver::KernelOp Op>
ComptonResult ComptonKernelHybridSolver::asymptotic(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    // Qualified calls: the overrides in this class would recurse.
    if constexpr (Op == KernelOp::sigma) {
        return ComptonKernelSolver::sigma_E(E, E_prime, xi, T);
    } else {
        return ComptonKernelSolver::dsigma_E_dT(E, E_prime, xi, T);
    }
}

template <ComptonKernelSolver::KernelOp Op>
ComptonResult ComptonKernelHybridSolver::dispatch(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    using namespace constants;

    // Case 1: asymptotic series.  λ₊ ≥ 1 implies 1/α± ≥ 1 − γ', so skip the
    // kinematics when this bound already guarantees the branch.
    double const tau = T * units::k_boltz / units::me_c2;
    if (tau < ASYMP_TAU_ALPHA_THRESHOLD * (1.0 - E_prime / units::me_c2)) {
        return asymptotic<Op>(E, E_prime, xi, T);
    }

    assert_parameters(E, E_prime, xi, T);
    double const gamma = E / units::me_c2;
    double const gamma_p = E_prime / units::me_c2;
    KershawParams<double> const p =
        compute_params<double>(gamma, gamma_p, xi, tau);
    if (tau * std::max(p.alpha_plus, p.alpha_minus) <
        ASYMP_TAU_ALPHA_THRESHOLD) {
        return asymptotic<Op>(E, E_prime, xi, T);
    }

    // Case 2: outside the rational kernel's domain.
    if (!(std::max(gamma, gamma_p) < 1.0)) {
        auto const result = evaluate_kernel<Op>(power_, E, E_prime, xi, T);
        if (!is_valid<Op>(result)) {
            throw std::runtime_error("invalid power-series result");
        }
        return result;
    }

    // Case 3: short, well-conditioned double power series.
    if (prefer_power_series(gamma * gamma_p, tau, p)) {
        try {
            auto const result = evaluate_kernel<Op>(power_, E, E_prime, xi, T);
            if (is_valid<Op>(result) &&
                result.estimated_rel_error < HYBRID_POWER_SERIES_SELF_TOL) {
                return result;
            }
        } catch (std::runtime_error const&) { // NOLINT(bugprone-empty-catch)
            // The pole sum does not depend on power-series convergence.
        }
    }

    // Case 4: rational kernel, reusing the kinematics.
    auto const result = [&] {
        if constexpr (Op == KernelOp::sigma) {
            return rational_.sigma_E_from_params(E, E_prime, T, p);
        } else {
            return rational_.dsigma_E_dT_from_params(E, E_prime, T, p);
        }
    }();
    if (!is_valid<Op>(result)) {
        throw std::runtime_error("invalid rational result");
    }
    return result;
}

ComptonResult ComptonKernelHybridSolver::sigma_E(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    try {
        return dispatch<KernelOp::sigma>(E, E_prime, xi, T);
    } catch (std::exception const& error) {
        if (verbose_) {
            print_failure("sigma_E", error, E, E_prime, xi, T);
        }
        return ComptonResult{0.0, 1.0, 1.0, 0};
    }
}

ComptonResult ComptonKernelHybridSolver::dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    try {
        return dispatch<KernelOp::dsigma_dT>(E, E_prime, xi, T);
    } catch (std::exception const& error) {
        if (verbose_) {
            print_failure("dsigma_E_dT", error, E, E_prime, xi, T);
        }
        return ComptonResult{0.0, 1.0, 1.0, 0};
    }
}

} // namespace compton
