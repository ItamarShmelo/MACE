#ifndef COMPTON_SERIES_DISPATCH_HPP
#define COMPTON_SERIES_DISPATCH_HPP
/**
 * @file series_dispatch.hpp
 * @brief Rules shared by ComptonKernelSolver and ComptonKernelSeriesSolver:
 *        the switch to the asymptotic series, the double-double retry, and
 *        the treatment of invalid arguments and failed values.
 */

#include "compton_common/compton_common.hpp"
#include "utilities/units.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <print>

namespace compton {

namespace constants {
/// Use the asymptotic series when τ·max(α₊, α₋) is below this value.
constexpr double ASYMP_TAU_ALPHA_THRESHOLD = 0.035;
} // namespace constants

/// τ·max(α₊, α₋), the expansion parameter of the asymptotic series.
[[nodiscard]] inline double max_tau_alpha(KernelParams<double> const& params)
{
    return std::max(
        params.tau * params.kershaw.alpha_plus,
        params.tau * params.kershaw.alpha_minus);
}

/// Whether both relative error estimates are below tolerance.
[[nodiscard]] inline bool
is_accurate(KernelResults const& results, double const tolerance)
{
    return results.sigma.estimated_rel_error < tolerance &&
           results.dsigma_dT.estimated_rel_error < tolerance;
}

/// The result, or FAILED_RESULT if its relative error estimate is not below
/// tolerance.
[[nodiscard]] inline ComptonResult
fail_unless_below(double const tolerance, ComptonResult const& result)
{
    return result.estimated_rel_error < tolerance ? result : FAILED_RESULT;
}

/**
 * @brief Evaluate a series in double, and again in double-double if one of
 *        the two values is not accurate enough.
 *
 * @param series        The series in double.
 * @param tolerance     Accept its results when both relative error estimates
 *                      are below this.
 * @param series_dd     The same series in double-double.
 * @param tolerance_dd  Accept each of its values when the relative error
 *                      estimate is below this.  Otherwise it is FAILED_RESULT.
 */
template <typename Series>
[[nodiscard]] KernelResults evaluate_with_dd_retry(
    KernelParams<double> const& params,
    Series const& series,
    double const tolerance,
    Series const& series_dd,
    double const tolerance_dd)
{
    KernelResults const results = series.evaluate(params);
    if (is_accurate(results, tolerance)) {
        return results;
    }
    KernelResults const results_dd = series_dd.evaluate(params);
    return {
        .sigma = fail_unless_below(tolerance_dd, results_dd.sigma),
        .dsigma_dT = fail_unless_below(tolerance_dd, results_dd.dsigma_dT)};
}

/**
 * @brief Compute the kernel parameters, call evaluate(params), and clean up.
 *
 * Never throws: for invalid arguments both values are FAILED_RESULT.  A
 * negative Σ_E is set to zero.
 *
 * @param evaluate  Function KernelParams<double> const& → KernelResults.
 * @param verbose   Print a warning when a value is FAILED_RESULT.
 */
template <typename Evaluate>
[[nodiscard]] KernelResults evaluate_checked(
    double const E,
    double const E_prime,
    double const xi,
    double const T,
    bool const verbose,
    Evaluate const& evaluate)
{
    KernelResults results;
    try {
        results = evaluate(make_kernel_params<double>(E, E_prime, xi, T));
    } catch (std::exception const&) { // NOLINT(bugprone-empty-catch)
        // Invalid parameters: both values stay FAILED_RESULT.
    }
    // Rounding can make a tiny Σ_E negative.
    results.sigma.value = std::max(results.sigma.value, 0.0);

    if (verbose &&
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

} // namespace compton

#endif
