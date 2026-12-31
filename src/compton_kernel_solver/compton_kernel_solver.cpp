#include "compton_kernel_solver/compton_kernel_solver.hpp"
#include "compton_common/compton_common.hpp"
#include "compton_kernel_solver/series_dispatch.hpp"

#include <algorithm>

namespace compton {

namespace constants {
/// Accept the double power series below this self-reported relative error.
constexpr double POWER_SERIES_SELF_TOL = 3e-10;
/// Convergence tolerance of the double power series.
constexpr double POWER_SERIES_EPS_REL = 1e-10;
/// Below this γγ'a the large terms in P₊ and P₋ cancel.
constexpr double MIN_GAMMA_GAMMA_PRIME_A = 0.005;
/// Largest Poisson mean y₋ for which the double power series counts as short.
constexpr double MAX_POISSON_MEAN = 2.0;
/// Accept the asymptotic series below this self-reported relative error.
/// Otherwise try double-double, and then the rational kernel.
constexpr double ASYMPTOTIC_SELF_TOL = 1e-7;
/// A value of the double-double asymptotic series fails unless it reports a
/// relative error below this.
constexpr double DD_ASYMPTOTIC_SELF_TOL = 0.5;
} // namespace constants

ComptonKernelSolver::ComptonKernelSolver(bool const verbose)
    : verbose_(verbose),
      asymptotic_(false),
      asymptotic_dd_(true),
      power_(false, constants::POWER_SERIES_EPS_REL)
{}

namespace {

/// Whether the double power series is short and well conditioned (case 3).
bool prefer_power_series(KernelParams<double> const& params)
{
    KershawParams<double> const& p = params.kershaw;

    // At small γγ'a the large terms in P₊ and P₋ cancel.  Go directly to the
    // pole sum in that regime.
    if (params.gamma * params.gamma_p * p.a <
        constants::MIN_GAMMA_GAMMA_PRIME_A) {
        return false;
    }

    // The larger Poisson mean controls the length of the power series.
    // Compare y₋ = (1/α₋ − ρ₋) / (2τ) without subtracting.
    return 1.0 / p.alpha_minus <=
           p.rho_minus + 2.0 * params.tau * constants::MAX_POISSON_MEAN;
}

ComptonResult more_accurate(ComptonResult const& a, ComptonResult const& b)
{
    return b.estimated_rel_error < a.estimated_rel_error ? b : a;
}

} // namespace

KernelResults
ComptonKernelSolver::evaluate(KernelParams<double> const& params) const
{
    using namespace constants;

    bool const rational_is_valid = std::max(params.gamma, params.gamma_p) < 1.0;

    // Case 1: asymptotic series.
    if (max_tau_alpha(params) < ASYMP_TAU_ALPHA_THRESHOLD) {
        KernelResults const series = evaluate_with_dd_retry(
            params,
            asymptotic_,
            ASYMPTOTIC_SELF_TOL,
            asymptotic_dd_,
            DD_ASYMPTOTIC_SELF_TOL);
        if (is_accurate(series, ASYMPTOTIC_SELF_TOL) || !rational_is_valid) {
            return series;
        }
        // Even in double-double the series can miss the tolerance: it diverges
        // too early near the threshold, and cancels at very small γγ'a/τ².
        KernelResults const rational = rational_.evaluate(params);
        return {
            .sigma = more_accurate(series.sigma, rational.sigma),
            .dsigma_dT = more_accurate(series.dsigma_dT, rational.dsigma_dT)};
    }

    // Case 2: outside the rational kernel's domain.
    if (!rational_is_valid) {
        return power_.evaluate(params);
    }

    // Case 3: short, well-conditioned double power series.
    if (prefer_power_series(params)) {
        KernelResults const series = power_.evaluate(params);
        if (is_accurate(series, POWER_SERIES_SELF_TOL)) {
            return series;
        }
    }

    // Case 4: rational kernel.
    return rational_.evaluate(params);
}

KernelResults ComptonKernelSolver::sigma_E_and_dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    return evaluate_checked(
        E,
        E_prime,
        xi,
        T,
        verbose_,
        [this](KernelParams<double> const& params) {
            return evaluate(params);
        });
}

} // namespace compton
