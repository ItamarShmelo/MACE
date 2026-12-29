#include "compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.hpp"
#include "compton_common/compton_common.hpp"
#include "utilities/units.hpp"

#include <algorithm>
#include <exception>
#include <print>

namespace compton {

ComptonKernelSolver::ComptonKernelSolver(
    double const asymp_tau_alpha_threshold,
    double const power_series_self_tol,
    double const asymp_self_tol,
    double const dd_power_series_self_tol,
    double const dd_asymp_self_tol,
    bool const verbose)
    : asymp_tau_alpha_threshold_(asymp_tau_alpha_threshold),
      power_series_self_tol_(power_series_self_tol),
      asymp_self_tol_(asymp_self_tol),
      dd_power_series_self_tol_(dd_power_series_self_tol),
      dd_asymp_self_tol_(dd_asymp_self_tol),
      verbose_(verbose),
      asymp_series_(false),
      asymp_series_dd_(true),
      power_series_(false),
      power_series_dd_(true, 1e-8, 4, 500)
{}

namespace {

ComptonResult
fail_unless_below(double const tolerance, ComptonResult const& result)
{
    return result.estimated_rel_error < tolerance ? result : FAILED_RESULT;
}

} // namespace

KernelResults
ComptonKernelSolver::evaluate(KernelParams<double> const& params) const
{
    double const tau_alpha_max = std::max(
        params.tau * params.kershaw.alpha_plus,
        params.tau * params.kershaw.alpha_minus);
    bool const asymptotic = tau_alpha_max < asymp_tau_alpha_threshold_;

    // A1, P1: in double.
    KernelResults const results = asymptotic ? asymp_series_.evaluate(params)
                                             : power_series_.evaluate(params);
    if (is_accurate(
            results,
            asymptotic ? asymp_self_tol_ : power_series_self_tol_)) {
        return results;
    }

    // A2, P2: in double-double.
    KernelResults const results_dd = asymptotic
                                         ? asymp_series_dd_.evaluate(params)
                                         : power_series_dd_.evaluate(params);
    double const tolerance_dd =
        asymptotic ? dd_asymp_self_tol_ : dd_power_series_self_tol_;
    return {
        .sigma = fail_unless_below(tolerance_dd, results_dd.sigma),
        .dsigma_dT = fail_unless_below(tolerance_dd, results_dd.dsigma_dT)};
}

KernelResults ComptonKernelSolver::sigma_E_and_dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    KernelResults results;
    try {
        results = evaluate(make_kernel_params<double>(E, E_prime, xi, T));
    } catch (std::exception const&) { // NOLINT(bugprone-empty-catch)
        // Invalid parameters: both values stay FAILED_RESULT.
    }
    // Rounding can make a tiny Σ_E negative.
    results.sigma.value = std::max(results.sigma.value, 0.0);

    if (verbose_ &&
        (has_failed(results.sigma) || has_failed(results.dsigma_dT))) {
        std::println(
            stderr,
            "WARNING no method succeeded, returning 0 for{}{}"
            "  (gamma={:.6e}, gamma'={:.6e}, T={:.6e} keV, xi={:.6e})",
            has_failed(results.sigma) ? " sigma_E" : "",
            has_failed(results.dsigma_dT) ? " dsigma_E_dT" : "",
            E / units::me_c2,
            E_prime / units::me_c2,
            T / units::kev_kelvin,
            xi);
    }
    return results;
}

ComptonResult ComptonKernelSolver::sigma_E(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    return sigma_E_and_dsigma_E_dT(E, E_prime, xi, T).sigma;
}

ComptonResult ComptonKernelSolver::dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    return sigma_E_and_dsigma_E_dT(E, E_prime, xi, T).dsigma_dT;
}

} // namespace compton
