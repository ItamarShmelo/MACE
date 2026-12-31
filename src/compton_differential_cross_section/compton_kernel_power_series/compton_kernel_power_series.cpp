#include "compton_differential_cross_section/compton_kernel_power_series/compton_kernel_power_series.hpp"
#include "compton_common/compton_common.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace compton {

namespace constants {
constexpr double POISSON_Y_MAX = 500.0;
} // namespace constants

ComptonPowerSeries::ComptonPowerSeries(
    bool const high_precision,
    double const eps_rel,
    int const n_min,
    int const n_max)
    : high_precision_(high_precision),
      eps_rel_(eps_rel),
      n_min_(n_min),
      n_max_(n_max)
{}

namespace {

constexpr double EPS_TINY = 1e-300;

/// The sums over n of the power series and what their error estimates need.
template <typename T> struct SeriesSums {
    T P_plus = T(0.0);
    T P_minus = T(0.0);
    T P_term_mag = T(0.0);
    T P_diff_change = T(0.0);

    T dP_plus = T(0.0);
    T dP_minus = T(0.0);
    T dP_term_mag = T(0.0);
    T dP_diff_change = T(0.0);

    int terms_used = 0;
};

/// Σ_E = σ₀ (Ψ + P₊ − P₋) with its error estimate.
template <typename T>
ComptonResult
sigma_result(SeriesSums<T> const& sums, T const& Psi, double const sigma0)
{
    using namespace details;

    T const diff = sums.P_plus - sums.P_minus;
    T const normalized = Psi + diff;
    T const value = sigma0 * normalized;

    constexpr double T_EPS = MachineEps<T>::value;
    T const norm_abs = param_abs(normalized) + EPS_TINY;

    T const cancel_P = (param_abs(sums.P_plus) + param_abs(sums.P_minus)) /
                       (param_abs(diff) + T(EPS_TINY));
    T const cancel_Psi = (param_abs(Psi) + param_abs(diff)) /
                         (param_abs(normalized) + T(EPS_TINY));

    T const trunc_rel = sums.P_term_mag / norm_abs;
    T const round_rel = T(sums.terms_used) * T_EPS * cancel_P * cancel_Psi;
    T const rel_error = std::max(trunc_rel, round_rel);
    T const abs_error = rel_error * param_abs(value);

    return ComptonResult{
        to_double(value),
        to_double(abs_error),
        to_double(rel_error),
        sums.terms_used};
}

/// ∂Σ_E/∂τ = σ₀ [∂Ψ/∂τ + ∂(P₊ − P₋)/∂τ + ∂ln σ₀/∂τ (Ψ + P₊ − P₋)] with its
/// error estimate.
template <typename T>
ComptonResult dsigma_dtau_result(
    SeriesSums<T> const& sums,
    T const& Psi,
    double const sigma0,
    T const& dPsi_const,
    T const& dlnSig0)
{
    using namespace details;

    T const diff = sums.P_plus - sums.P_minus;
    T const ddiff = sums.dP_plus - sums.dP_minus;
    T const sigma_term = dlnSig0 * (Psi + diff);
    T const deriv_normalized = dPsi_const + ddiff + sigma_term;
    T const value = sigma0 * deriv_normalized;

    constexpr double T_EPS = MachineEps<T>::value;
    T const norm_abs = param_abs(deriv_normalized) + EPS_TINY;

    T const dPsi_plus_ddiff = dPsi_const + ddiff;

    T const cancel_dP = (param_abs(sums.dP_plus) + param_abs(sums.dP_minus)) /
                        (param_abs(ddiff) + T(EPS_TINY));
    T const cancel_dPsi = (param_abs(dPsi_const) + param_abs(ddiff)) /
                          (param_abs(dPsi_plus_ddiff) + T(EPS_TINY));

    T const cancel_P = (param_abs(sums.P_plus) + param_abs(sums.P_minus)) /
                       (param_abs(diff) + T(EPS_TINY));
    T const cancel_Psi = (param_abs(Psi) + param_abs(diff)) /
                         (param_abs(Psi + diff) + T(EPS_TINY));

    T const abs_err_dP_path =
        param_abs(dPsi_plus_ddiff) * cancel_dP * cancel_dPsi;
    T const abs_err_P_path = param_abs(sigma_term) * cancel_P * cancel_Psi;

    T const trunc_rel =
        (sums.dP_term_mag + param_abs(dlnSig0) * sums.P_term_mag) / norm_abs;
    T const round_rel = T(sums.terms_used) * T_EPS *
                        (abs_err_dP_path + abs_err_P_path) /
                        (param_abs(deriv_normalized) + T(EPS_TINY));
    T const rel_error = std::max(trunc_rel, round_rel);
    T const abs_error = rel_error * param_abs(value);

    return ComptonResult{
        to_double(value),
        to_double(abs_error),
        to_double(rel_error),
        sums.terms_used};
}

} // namespace

template <typename T>
KernelResults
ComptonPowerSeries::power_series(KernelParams<T> const& params) const
{
    using namespace details;
    using namespace constants;

    KershawParams<T> const& p = params.kershaw;
    double const sigma0 =
        sigma0_E(params.E, params.tau, to_double(p.lambda_plus));

    T const omega = param_sqrt(p.omega2);
    T const tau_t(params.tau);
    T const b = omega / (tau_t * 2.0);

    // exp(asinh(z)) = z + sqrt(z^2+1);  since (z+r)(r-z) = 1, use y = b/(z+r)
    // to avoid cancellation in the subtraction r - z.
    T const z_plus = p.rho_plus / omega;
    T const z_minus = p.rho_minus / omega;
    T const r_plus = param_sqrt(z_plus * z_plus + T(1.0));
    T const r_minus = param_sqrt(z_minus * z_minus + T(1.0));
    T const x_plus = b * (z_plus + r_plus);
    T const y_plus = b / (z_plus + r_plus);
    T const x_minus = b * (z_minus + r_minus);
    T const y_minus = b / (z_minus + r_minus);

    if (y_plus > POISSON_Y_MAX || y_minus > POISSON_Y_MAX) {
        return {}; // the Poisson weights underflow
    }

    T w_plus = param_exp(-y_plus);
    T w_minus = param_exp(-y_minus);

    T ehat_plus = ehat(1, x_plus);
    T ehat_minus = ehat(1, x_minus);
    // Ê₀(x) = 1/x
    T ehat_prev_plus = T(1.0) / x_plus;
    T ehat_prev_minus = T(1.0) / x_minus;
    T amp_plus(1.0);
    T amp_minus(1.0);

    T const two_over_a = T(2.0) / p.a;
    T const s_over_tau_a2 = p.s / (tau_t * (p.a * p.a));
    T coeff_inc_plus = p.G - s_over_tau_a2;  // A_+
    T coeff_inc_minus = p.G + s_over_tau_a2; // A_-

    T const lk = T(to_double(p.lambda_plus)) - T(kappa_ratio(params.tau));
    T const s_over_tau2_a2 = p.s / (tau_t * tau_t * p.a * p.a);
    T const tau2 = tau_t * tau_t;
    T const rho_p_over_tau2 = p.rho_plus / tau2;
    T const rho_m_over_tau2 = p.rho_minus / tau2;
    T const inv_tau = T(1.0) / tau_t;
    T const x_plus_over_tau = x_plus * inv_tau;
    T const x_minus_over_tau = x_minus * inv_tau;
    T const dPsi_const = T(2.0 * params.gamma * params.gamma_p) / p.q;
    T const dlnSig0 = lk / tau2 - T(3.0) * inv_tau;
    T const abs_dlnSig0 = param_abs(dlnSig0);
    T const Psi = Psi_Kershaw(p, params.gamma, params.gamma_p, params.tau);

    SeriesSums<T> sums;
    int streak = 0;

    for (int n = 0; n < n_max_; ++n) {
        T const t_plus = w_plus * coeff_inc_plus * ehat_plus;
        T const t_minus = w_minus * coeff_inc_minus * ehat_minus;

        sums.P_plus = sums.P_plus + t_plus;
        sums.P_minus = sums.P_minus + t_minus;
        sums.P_diff_change = param_abs(t_plus - t_minus);
        sums.P_term_mag = param_abs(t_plus) + param_abs(t_minus);
        sums.terms_used = n + 1;

        T const normalized = Psi + (sums.P_plus - sums.P_minus);

        T const n_over_tau = T(static_cast<double>(n)) * inv_tau;

        T const dcoeff_plus_ehat =
            (s_over_tau2_a2 - (rho_p_over_tau2 + n_over_tau) * coeff_inc_plus) *
                ehat_plus +
            x_plus_over_tau * coeff_inc_plus * ehat_prev_plus;
        T const dcoeff_minus_ehat =
            (-s_over_tau2_a2 -
             (rho_m_over_tau2 + n_over_tau) * coeff_inc_minus) *
                ehat_minus +
            x_minus_over_tau * coeff_inc_minus * ehat_prev_minus;

        T const dt_plus = w_plus * dcoeff_plus_ehat;
        T const dt_minus = w_minus * dcoeff_minus_ehat;

        sums.dP_plus = sums.dP_plus + dt_plus;
        sums.dP_minus = sums.dP_minus + dt_minus;
        sums.dP_diff_change = param_abs(dt_plus - dt_minus);
        sums.dP_term_mag = param_abs(dt_plus) + param_abs(dt_minus);

        T const deriv_normalized =
            dPsi_const + (sums.dP_plus - sums.dP_minus) + dlnSig0 * normalized;
        T const sigma_change =
            sums.P_diff_change / (param_abs(normalized) + EPS_TINY);
        T const dsigma_change =
            (sums.dP_diff_change + abs_dlnSig0 * sums.P_diff_change) /
            (param_abs(deriv_normalized) + EPS_TINY);
        bool const small =
            n >= n_min_ && sigma_change < eps_rel_ && dsigma_change < eps_rel_;
        streak = small ? streak + 1 : 0;
        if (streak >= SERIES_CONVERGED_STREAK) {
            return {
                .sigma = sigma_result(sums, Psi, sigma0),
                .dsigma_dT = per_kelvin(dsigma_dtau_result(
                    sums,
                    Psi,
                    sigma0,
                    dPsi_const,
                    dlnSig0))};
        }

        T const inv_np1 = T(1.0) / T(n + 1.0);

        w_plus = w_plus * y_plus * inv_np1;
        w_minus = w_minus * y_minus * inv_np1;

        ehat_prev_plus = ehat_plus;
        ehat_prev_minus = ehat_minus;

        amp_plus = amp_plus * x_plus * inv_np1;
        if (amp_plus < EhatAmpBudget<T>::value) {
            ehat_plus = (T(1.0) - x_plus * ehat_plus) * inv_np1;
        } else {
            ehat_plus = ehat(n + 2, x_plus);
            amp_plus = T(1.0);
        }

        amp_minus = amp_minus * x_minus * inv_np1;
        if (amp_minus < EhatAmpBudget<T>::value) {
            ehat_minus = (T(1.0) - x_minus * ehat_minus) * inv_np1;
        } else {
            ehat_minus = ehat(n + 2, x_minus);
            amp_minus = T(1.0);
        }

        coeff_inc_plus = coeff_inc_plus + two_over_a;
        coeff_inc_minus = coeff_inc_minus + two_over_a;
    }

    return {}; // not converged
}

KernelResults
ComptonPowerSeries::evaluate(KernelParams<double> const& params) const
{
    if (high_precision_) {
        return power_series(
            make_kernel_params<DD>(
                params.E,
                params.E_prime,
                params.xi,
                params.T));
    }
    return power_series(params);
}

ComptonResult ComptonPowerSeries::sigma_E(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    ComptonResult const result =
        evaluate(make_kernel_params<double>(E, E_prime, xi, T)).sigma;
    if (has_failed(result)) {
        throw std::runtime_error("power series failed to converge");
    }
    return result;
}

ComptonResult ComptonPowerSeries::dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    ComptonResult const result =
        evaluate(make_kernel_params<double>(E, E_prime, xi, T)).dsigma_dT;
    if (has_failed(result)) {
        throw std::runtime_error("power series failed to converge");
    }
    return result;
}

double ComptonPowerSeries::sigma_E_precision_check(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    ComptonResult const dd_res =
        power_series(make_kernel_params<DD>(E, E_prime, xi, T)).sigma;
    ComptonResult const dbl_res =
        power_series(make_kernel_params<double>(E, E_prime, xi, T)).sigma;

    return std::abs(dd_res.value - dbl_res.value) /
           (std::abs(dd_res.value) + constants::REL_ERROR_TINY_SCALE);
}

double ComptonPowerSeries::dsigma_E_dT_precision_check(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    ComptonResult const dd_res =
        power_series(make_kernel_params<DD>(E, E_prime, xi, T)).dsigma_dT;
    ComptonResult const dbl_res =
        power_series(make_kernel_params<double>(E, E_prime, xi, T)).dsigma_dT;

    return std::abs(dd_res.value - dbl_res.value) /
           (std::abs(dd_res.value) + constants::REL_ERROR_TINY_SCALE);
}

} // namespace compton
