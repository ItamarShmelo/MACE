#include "compton_kernel_solver/compton_kernel_asymptotic_series/compton_kernel_asymptotic_series.hpp"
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

/// Sum of a divergent series up to convergence or its smallest terms.
///
/// Where the terms change sign, one of them can be tiny by chance while the
/// next ones are not.  The size of the terms at n is therefore the larger of
/// |T_{n−1}| and |T_n|.  The sum is cut where this size is smallest.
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
        double const magnitude = to_double(param_abs(term));
        double const size = std::max(previous_magnitude_, magnitude);

        // Term n is the first one left out, so save the sum before adding it.
        if (size < smallest_size_) {
            smallest_size_ = size;
            best_sum_ = sum_;
            best_roundoff_ = roundoff_;
        }

        roundoff_ += term_roundoff;
        sum_ += term;
        terms_used_ = n + 1;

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

        if (n >= n_min_ && size > previous_size_) {
            ++increase_count_;
            if (increase_count_ >= 2) {
                finish(best_sum_, std::max(smallest_size_, best_roundoff_));
                return;
            }
        } else {
            increase_count_ = 0;
        }

        previous_magnitude_ = magnitude;
        previous_size_ = size;
    }

    [[nodiscard]] bool finished() const { return finished_; }

    /// The sum times prefactor, or FAILED_RESULT if it did not finish.
    [[nodiscard]] ComptonResult result(double const prefactor) const
    {
        if (!finished_) {
            return FAILED_RESULT;
        }
        // The prefactor is left out of the relative error: at low temperature
        // it can be below the floor of the denominator.
        return ComptonResult{
            .value = prefactor * value_,
            .estimated_abs_error = std::abs(prefactor) * abs_error_,
            .estimated_rel_error =
                abs_error_ /
                (std::abs(value_) + constants::REL_ERROR_TINY_SCALE),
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
    double previous_magnitude_ = std::numeric_limits<double>::infinity();
    double previous_size_ = std::numeric_limits<double>::infinity();
    double smallest_size_ = std::numeric_limits<double>::infinity();
    int increase_count_ = 0;
    int small_streak_ = 0;

    double value_ = 0.0;
    double abs_error_ = 0.0;
    int terms_used_ = 0;
    bool finished_ = false;
};

/// L_n = n! (−τα)^{n+1} P_n(ζ) and L_{n+1}, starting at n = 0.
///
/// The recurrence of the Legendre polynomials P_n gives
///
///     L_{n+1} = (2n+1) (−τα ζ) L_n − n² (τα)² L_{n−1},
///
/// without a division and without separate powers and factorials.
template <typename T> struct ScaledLegendre {
    ScaledLegendre(T const& tau_alpha, T const& zeta)
        : tau_alpha2(tau_alpha * tau_alpha),
          factor(-tau_alpha * zeta),
          current(-tau_alpha),
          next(factor * current)
    {}

    /// Moves from L_n, L_{n+1} to L_{n+1}, L_{n+2}.
    void advance(int const n)
    {
        double const m = n + 1.0;
        T const after_next =
            factor * next * (2.0 * m + 1.0) - tau_alpha2 * current * (m * m);
        current = next;
        next = after_next;
    }

    T tau_alpha2;
    T factor;
    T current;
    T next;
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
    if (sigma0 == 0.0) {
        return {.sigma = ComptonResult{}, .dsigma_dT = ComptonResult{}};
    }

    T const one = static_cast<T>(1.0);
    T const gamma_t = static_cast<T>(params.gamma);
    T const gamma_p_t = static_cast<T>(params.gamma_p);
    T const tau_t = static_cast<T>(params.tau);
    T const inv_tau = one / tau_t;
    T const inv_a = one / p.a;

    T const base_over_tau = static_cast<T>(2.0) * gamma_t * gamma_p_t / p.q;
    SmallestTermSum<T> sigma_sum(base_over_tau * tau_t, eps_rel_, n_min_);

    T const lk_over_tau =
        (p.lambda_plus - static_cast<T>(kappa_ratio(params.tau))) * inv_tau;
    SmallestTermSum<T> dsigma_sum(
        base_over_tau * (lk_over_tau - 2.0),
        eps_rel_,
        n_min_);

    ScaledLegendre<T> L_plus(tau_t * p.alpha_plus, p.rho_plus * p.alpha_plus);
    ScaledLegendre<T> L_minus(
        tau_t * p.alpha_minus,
        p.rho_minus * p.alpha_minus);

    T const s_over_a = p.s * inv_a;
    T const coeff_next_plus = -(p.rho_plus + s_over_a) * inv_a * inv_tau;
    T const coeff_next_minus = -(p.rho_minus - s_over_a) * inv_a * inv_tau;

    constexpr double EPS_T = details::MachineEps<T>::value;

    for (int n = 0; n <= n_max_; ++n) {
        T const next_plus = coeff_next_plus * L_plus.next;
        T const next_minus = coeff_next_minus * L_minus.next;

        // Subtract the plus and minus series before multiplying by G, which
        // is large where they nearly cancel.
        T const coeff_current = p.G - (n + 1.0) * inv_a;
        T const term = coeff_current * (L_minus.current - L_plus.current) +
                       (next_minus - next_plus);

        double const term_roundoff =
            EPS_T *
            (std::abs(to_double(coeff_current)) *
                 (std::abs(to_double(L_plus.current)) +
                  std::abs(to_double(L_minus.current))) +
             std::abs(to_double(next_plus)) + std::abs(to_double(next_minus)));

        sigma_sum.add(n, term, term_roundoff);
        T const weight = (lk_over_tau + (n - 2.0)) * inv_tau;
        dsigma_sum.add(
            n,
            weight * term,
            std::abs(to_double(weight)) * term_roundoff);
        if (sigma_sum.finished() && dsigma_sum.finished()) {
            break;
        }
        L_plus.advance(n);
        L_minus.advance(n);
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
