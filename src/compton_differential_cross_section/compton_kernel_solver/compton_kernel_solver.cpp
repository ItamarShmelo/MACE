#include "compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.hpp"
#include "compton_common/compton_common.hpp"
#include "utilities/units.hpp"

#include <algorithm>
#include <print>
#include <stdexcept>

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

template <ComptonKernelSolver::KernelOp Op, typename Solver>
ComptonResult eval_kernel(Solver const& s, KernelParams<double> const& params)
{
    if constexpr (Op == ComptonKernelSolver::KernelOp::sigma) {
        return s.sigma_E_from_params(params);
    } else {
        return s.dsigma_E_dT_from_params(params);
    }
}

/// The double-double solvers compute their own double-double kinematics.
template <ComptonKernelSolver::KernelOp Op, typename Solver>
ComptonResult
eval_kernel_dd(Solver const& s, KernelParams<double> const& params)
{
    if constexpr (Op == ComptonKernelSolver::KernelOp::sigma) {
        return s.sigma_E(params.E, params.E_prime, params.xi, params.T);
    } else {
        return s.dsigma_E_dT(params.E, params.E_prime, params.xi, params.T);
    }
}

} // namespace

template <ComptonKernelSolver::KernelOp Op>
ComptonResult
ComptonKernelSolver::dispatch(KernelParams<double> const& params) const
{
    double const tau_alpha_max = std::max(
        params.tau * params.kershaw.alpha_plus,
        params.tau * params.kershaw.alpha_minus);

    if (tau_alpha_max < asymp_tau_alpha_threshold_) {
        // --- Asymptotic regime ---

        // A1: double asymptotic (roundoff estimator flags cancellation)
        try {
            auto const r = eval_kernel<Op>(asymp_series_, params);
            if (r.estimated_rel_error < asymp_self_tol_) {
                return r;
            }
        } catch (...) { // NOLINT(bugprone-empty-catch) -- fallthrough to next
                        // backend
        }

        // A2: DD asymptotic
        try {
            auto const r = eval_kernel_dd<Op>(asymp_series_dd_, params);
            if (r.estimated_rel_error < dd_asymp_self_tol_) {
                return r;
            }
        } catch (...) { // NOLINT(bugprone-empty-catch) -- fallthrough to next
                        // backend
        }
    } else {
        // --- Power series regime ---

        // P1: double power series
        try {
            auto const r = eval_kernel<Op>(power_series_, params);
            if (r.estimated_rel_error < power_series_self_tol_ &&
                (Op == KernelOp::dsigma_dT || r.value >= 0.0)) {
                return r;
            }
        } catch (...) { // NOLINT(bugprone-empty-catch) -- fallthrough to next
                        // backend
        }

        // P2: DD power series
        try {
            auto const r = eval_kernel_dd<Op>(power_series_dd_, params);
            if (r.estimated_rel_error < dd_power_series_self_tol_ &&
                (Op == KernelOp::dsigma_dT || r.value >= 0.0)) {
                return r;
            }
        } catch (...) { // NOLINT(bugprone-empty-catch) -- fallthrough to next
                        // backend
        }
    }

    throw std::runtime_error("all kernel backends failed");
}

template ComptonResult
ComptonKernelSolver::dispatch<ComptonKernelSolver::KernelOp::sigma>(
    KernelParams<double> const&) const;
template ComptonResult
ComptonKernelSolver::dispatch<ComptonKernelSolver::KernelOp::dsigma_dT>(
    KernelParams<double> const&) const;

ComptonResult ComptonKernelSolver::sigma_E(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    try {
        auto const params = make_kernel_params<double>(E, E_prime, xi, T);
        return clamp_negative(dispatch<KernelOp::sigma>(params), params);
    } catch (...) {
        if (verbose_) {
            double const gamma = E / units::me_c2;
            double const gamma_p = E_prime / units::me_c2;
            double const T_kev = T / units::kev_kelvin;
            double const tau = T * units::k_boltz / units::me_c2;
            std::println(
                stderr,
                "WARNING sigma_E: all backends failed, returning 0"
                "  (gamma={:.6e}, gamma'={:.6e}, T={:.6e} keV, tau={:.6e}, "
                "xi={:.6e})",
                gamma,
                gamma_p,
                T_kev,
                tau,
                xi);
        }
        return ComptonResult{0.0, 1.0, 1.0, 0};
    }
}

ComptonResult ComptonKernelSolver::clamp_negative(
    ComptonResult result,
    KernelParams<double> const& params) const
{
    if (result.value < 0.0) {
        if (verbose_) {
            std::println(
                stderr,
                "WARNING sigma_E: {:.6e} clamped to 0"
                "  (gamma={:.6e}, gamma'={:.6e}, T={:.6e} keV, tau={:.6e}, "
                "xi={:.6e}, "
                "err={:.3e})",
                result.value,
                params.gamma,
                params.gamma_p,
                params.T / units::kev_kelvin,
                params.tau,
                params.xi,
                result.estimated_rel_error);
        }
        result.value = 0.0;
    }
    return result;
}

ComptonResult ComptonKernelSolver::dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    try {
        return dispatch<KernelOp::dsigma_dT>(
            make_kernel_params<double>(E, E_prime, xi, T));
    } catch (...) {
        if (verbose_) {
            double const gamma = E / units::me_c2;
            double const gamma_p = E_prime / units::me_c2;
            double const T_kev = T / units::kev_kelvin;
            double const tau = T * units::k_boltz / units::me_c2;
            std::println(
                stderr,
                "WARNING dsigma_E_dT: all backends failed, returning 0"
                "  (gamma={:.6e}, gamma'={:.6e}, T={:.6e} keV, tau={:.6e}, "
                "xi={:.6e})",
                gamma,
                gamma_p,
                T_kev,
                tau,
                xi);
        }
        return ComptonResult{0.0, 1.0, 1.0, 0};
    }
}

} // namespace compton
