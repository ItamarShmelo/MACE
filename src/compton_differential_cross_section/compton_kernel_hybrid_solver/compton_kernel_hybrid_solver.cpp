#include "compton_differential_cross_section/compton_kernel_hybrid_solver/compton_kernel_hybrid_solver.hpp"
#include "compton_common/compton_common.hpp"
#include "compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.hpp"

#include <algorithm>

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
/// Also try the rational kernel when the asymptotic series reports a relative
/// error that is not below this.
constexpr double HYBRID_ASYMPTOTIC_SELF_TOL = 1e-7;
} // namespace constants

ComptonKernelHybridSolver::ComptonKernelHybridSolver(bool const verbose)
    : ComptonKernelSolver(
          constants::ASYMP_TAU_ALPHA_THRESHOLD,
          1e-7,
          1e-7,
          0.5,
          0.5,
          verbose),
      power_(false, constants::HYBRID_POWER_SERIES_EPS_REL)
{}

namespace {

/// Whether the double power series is short and well conditioned (case 3).
bool prefer_power_series(KernelParams<double> const& params)
{
    KershawParams<double> const& p = params.kershaw;

    // At small γγ'a the large terms in P₊ and P₋ cancel.  Go directly to the
    // pole sum in that regime.
    if (params.gamma * params.gamma_p * p.a <
        constants::HYBRID_MIN_GAMMA_GAMMA_PRIME_A) {
        return false;
    }

    // The larger Poisson mean controls the length of the power series.
    // Compare y₋ = (1/α₋ − ρ₋) / (2τ) without subtracting.
    return 1.0 / p.alpha_minus <=
           p.rho_minus + 2.0 * params.tau * constants::HYBRID_MAX_POISSON_MEAN;
}

ComptonResult more_accurate(ComptonResult const& a, ComptonResult const& b)
{
    return b.estimated_rel_error < a.estimated_rel_error ? b : a;
}

} // namespace

KernelResults
ComptonKernelHybridSolver::evaluate(KernelParams<double> const& params) const
{
    using namespace constants;

    bool const rational_is_valid = std::max(params.gamma, params.gamma_p) < 1.0;

    // Case 1: asymptotic series.
    if (params.tau *
            std::max(params.kershaw.alpha_plus, params.kershaw.alpha_minus) <
        ASYMP_TAU_ALPHA_THRESHOLD) {
        KernelResults const series = ComptonKernelSolver::evaluate(params);
        if (is_accurate(series, HYBRID_ASYMPTOTIC_SELF_TOL) ||
            !rational_is_valid) {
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
        if (is_accurate(series, HYBRID_POWER_SERIES_SELF_TOL)) {
            return series;
        }
    }

    // Case 4: rational kernel.
    return rational_.evaluate(params);
}

} // namespace compton
