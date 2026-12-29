#include "compton_differential_cross_section/compton_kernel_asymptotic_series/compton_kernel_asymptotic_series.hpp"
#include "compton_common/compton_common.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace compton {

ComptonKernelAsymptoticSeries::ComptonKernelAsymptoticSeries(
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

/// Sum of a divergent series up to convergence or its smallest term.
template <typename T> class SmallestTermSum {
  public:
    SmallestTermSum(T const& base, double const eps_rel, int const n_min)
        : base_(base),
          eps_rel_(eps_rel),
          n_min_(n_min)
    {}

    /// Adds term n, unless the sum is already finished.
    void add(int const n, T const& term, double const term_roundoff)
    {
        using details::param_abs;
        using details::to_double;

        if (finished_) {
            return;
        }
        roundoff_ += term_roundoff;
        sum_ += term;
        terms_used_ = n + 1;
        double const magnitude = to_double(param_abs(term));

        if (magnitude < smallest_magnitude_) {
            smallest_magnitude_ = magnitude;
            best_sum_ = sum_;
            best_roundoff_ = roundoff_;
        }

        double const sum_so_far = to_double(param_abs(base_ + sum_));
        if (n >= n_min_ &&
            magnitude / (sum_so_far + constants::REL_ERROR_TINY_SCALE) <
                eps_rel_) {
            ++small_streak_;
        } else {
            small_streak_ = 0;
        }
        if (small_streak_ >= constants::SERIES_CONVERGED_STREAK) {
            finish(sum_, std::max(magnitude, roundoff_));
            return;
        }

        if (n >= n_min_ && magnitude > previous_magnitude_) {
            ++increase_count_;
            if (increase_count_ >= 2) {
                finish(
                    best_sum_,
                    std::max(smallest_magnitude_, best_roundoff_));
                return;
            }
        } else {
            increase_count_ = 0;
        }

        previous_magnitude_ = magnitude;
    }

    [[nodiscard]] bool finished() const { return finished_; }

    /// The sum times prefactor, or FAILED_RESULT if it did not finish.
    [[nodiscard]] ComptonResult result(double const prefactor) const
    {
        if (!finished_) {
            return FAILED_RESULT;
        }
        double const value = prefactor * value_;
        double const abs_error = std::abs(prefactor) * abs_error_;
        return ComptonResult{
            .value = value,
            .estimated_abs_error = abs_error,
            .estimated_rel_error =
                abs_error / (std::abs(value) + constants::REL_ERROR_TINY_SCALE),
            .terms_used = terms_used_};
    }

  private:
    void finish(T const& sum, double const abs_error)
    {
        value_ = details::to_double(base_ + sum);
        abs_error_ = abs_error;
        finished_ = true;
    }

    T base_;
    double eps_rel_;
    int n_min_;

    T sum_ = static_cast<T>(0.0);
    T best_sum_ = static_cast<T>(0.0);
    double roundoff_ = 0.0;
    double best_roundoff_ = 0.0;
    double smallest_magnitude_ = std::numeric_limits<double>::infinity();
    double previous_magnitude_ = std::numeric_limits<double>::infinity();
    int increase_count_ = 0;
    int small_streak_ = 0;

    double value_ = 0.0;
    double abs_error_ = 0.0;
    int terms_used_ = 0;
    bool finished_ = false;
};

} // namespace

template <typename T>
KernelResults ComptonKernelAsymptoticSeries::asymptotic_series(
    KernelParams<T> const& params) const
{
    using namespace details;

    KershawParams<T> const& p = params.kershaw;
    double const sigma0 =
        sigma0_E(params.E, params.tau, to_double(p.lambda_plus));

    T const a = p.a;
    T const a2 = a * a;

    T const one = static_cast<T>(1.0);
    T const neg_one = static_cast<T>(-1.0);

    T const zeta_plus = param_clamp(p.rho_plus * p.alpha_plus, neg_one, one);
    T const zeta_minus = param_clamp(p.rho_minus * p.alpha_minus, neg_one, one);

    T const eta_plus = p.alpha_plus * (p.s / a2 + p.rho_plus / a);
    T const eta_minus = p.alpha_minus * (-p.s / a2 + p.rho_minus / a);

    T const gamma_t = static_cast<T>(params.gamma);
    T const gamma_p_t = static_cast<T>(params.gamma_p);
    T const tau_t = static_cast<T>(params.tau);

    T const base_term = static_cast<T>(2.0) * tau_t * gamma_t * gamma_p_t / p.q;
    SmallestTermSum<T> sigma_sum(base_term, eps_rel_, n_min_);

    T const lk = p.lambda_plus - static_cast<T>(kappa_ratio(params.tau));
    T const lk_over_tau2 = lk / (tau_t * tau_t);
    T const base_deriv = static_cast<T>(2.0) * gamma_t * gamma_p_t / p.q *
                         (lk / tau_t - static_cast<T>(2.0));
    SmallestTermSum<T> dsigma_sum(base_deriv, eps_rel_, n_min_);

    T const neg_tau_alpha_plus = -tau_t * p.alpha_plus;
    T const neg_tau_alpha_minus = -tau_t * p.alpha_minus;

    constexpr double EPS_T = details::MachineEps<T>::value;

    T factorial_n = one;
    T power_plus = neg_tau_alpha_plus;
    T power_minus = neg_tau_alpha_minus;

    T Pp_prev = one;
    T Pp_curr = zeta_plus;
    T Pm_prev = one;
    T Pm_curr = zeta_minus;

    for (int n = 0; n <= n_max_; ++n) {
        if (n > 0) {
            factorial_n = factorial_n * static_cast<double>(n);
            power_plus *= neg_tau_alpha_plus;
            power_minus *= neg_tau_alpha_minus;
        }

        double const n_plus_1 = n + 1.0;
        T const factorial_n1 = factorial_n * n_plus_1;

        T const Pp_n = Pp_prev;
        T const Pp_n1 = Pp_curr;
        T const Pm_n = Pm_prev;
        T const Pm_n1 = Pm_curr;

        // Rearranged accumulation: groups the G contribution so that
        // the massive G*n! terms cancel analytically rather than
        // numerically.  See docs/asymptotic_rearrangement_derivation.md.
        T const d_plus = power_plus * Pp_n;
        T const d_minus = power_minus * Pm_n;
        T const f_plus = eta_plus * power_plus * Pp_n1;
        T const f_minus = eta_minus * power_minus * Pm_n1;
        double const d_plus_mag = std::abs(to_double(d_plus));
        double const d_minus_mag = std::abs(to_double(d_minus));
        double const f_plus_mag = std::abs(to_double(f_plus));
        double const f_minus_mag = std::abs(to_double(f_minus));

        T const D_n = d_minus - d_plus;
        T const F_n1 = f_minus - f_plus;
        T const coeff_D = (p.G - n_plus_1 / a) * factorial_n;
        T const term = coeff_D * D_n + factorial_n1 * F_n1;

        double const coeff_D_mag = std::abs(to_double(coeff_D));
        double const D_roundoff = EPS_T * (d_plus_mag + d_minus_mag);
        double const F_roundoff = EPS_T * (f_plus_mag + f_minus_mag);
        double const term_roundoff =
            coeff_D_mag * D_roundoff +
            std::abs(to_double(factorial_n1)) * F_roundoff;

        sigma_sum.add(n, term, term_roundoff);
        T const weight = lk_over_tau2 + (n - 2.0) / tau_t;
        dsigma_sum.add(
            n,
            weight * term,
            std::abs(to_double(weight)) * term_roundoff);
        if ((sigma_sum.finished() && dsigma_sum.finished()) ||
            !param_isfinite(factorial_n)) {
            break;
        }

        double const two_n_plus_3 = 2.0 * n + 3.0;
        double const n_plus_2 = n + 2.0;
        T const Pp_next =
            (two_n_plus_3 * zeta_plus * Pp_curr - n_plus_1 * Pp_prev) /
            n_plus_2;
        Pp_prev = Pp_curr;
        Pp_curr = Pp_next;

        T const Pm_next =
            (two_n_plus_3 * zeta_minus * Pm_curr - n_plus_1 * Pm_prev) /
            n_plus_2;
        Pm_prev = Pm_curr;
        Pm_curr = Pm_next;
    }

    return {
        .sigma = sigma_sum.result(sigma0),
        .dsigma_dT = per_kelvin(dsigma_sum.result(sigma0))};
}

KernelResults ComptonKernelAsymptoticSeries::evaluate(
    KernelParams<double> const& params) const
{
    if (high_precision_) {
        return asymptotic_series(
            make_kernel_params<DD>(
                params.E,
                params.E_prime,
                params.xi,
                params.T));
    }
    return asymptotic_series(params);
}

ComptonResult ComptonKernelAsymptoticSeries::sigma_E(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    ComptonResult const result =
        evaluate(make_kernel_params<double>(E, E_prime, xi, T)).sigma;
    if (has_failed(result)) {
        throw std::runtime_error("asymptotic series failed to converge");
    }
    return result;
}

ComptonResult ComptonKernelAsymptoticSeries::dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    ComptonResult const result =
        evaluate(make_kernel_params<double>(E, E_prime, xi, T)).dsigma_dT;
    if (has_failed(result)) {
        throw std::runtime_error("asymptotic series failed to converge");
    }
    return result;
}

double ComptonKernelAsymptoticSeries::sigma_E_precision_check(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    ComptonResult const dd_res =
        asymptotic_series(make_kernel_params<DD>(E, E_prime, xi, T)).sigma;
    ComptonResult const dbl_res =
        asymptotic_series(make_kernel_params<double>(E, E_prime, xi, T)).sigma;

    return std::abs(dd_res.value - dbl_res.value) /
           (std::abs(dd_res.value) + constants::REL_ERROR_TINY_SCALE);
}

double ComptonKernelAsymptoticSeries::dsigma_E_dT_precision_check(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    ComptonResult const dd_res =
        asymptotic_series(make_kernel_params<DD>(E, E_prime, xi, T)).dsigma_dT;
    ComptonResult const dbl_res =
        asymptotic_series(make_kernel_params<double>(E, E_prime, xi, T))
            .dsigma_dT;

    return std::abs(dd_res.value - dbl_res.value) /
           (std::abs(dd_res.value) + constants::REL_ERROR_TINY_SCALE);
}

} // namespace compton
