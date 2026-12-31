#include "compton_kernel_alternatives/compton_kernel_series_solver/compton_kernel_series_solver.hpp"
#include "compton_common/compton_common.hpp"
#include "compton_kernel_solver/series_dispatch.hpp"

namespace compton {

ComptonKernelSeriesSolver::ComptonKernelSeriesSolver(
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

KernelResults
ComptonKernelSeriesSolver::evaluate(KernelParams<double> const& params) const
{
    // A1, A2
    if (max_tau_alpha(params) < asymp_tau_alpha_threshold_) {
        return evaluate_with_dd_retry(
            params,
            asymp_series_,
            asymp_self_tol_,
            asymp_series_dd_,
            dd_asymp_self_tol_);
    }
    // P1, P2
    return evaluate_with_dd_retry(
        params,
        power_series_,
        power_series_self_tol_,
        power_series_dd_,
        dd_power_series_self_tol_);
}

KernelResults ComptonKernelSeriesSolver::sigma_E_and_dsigma_E_dT(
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
