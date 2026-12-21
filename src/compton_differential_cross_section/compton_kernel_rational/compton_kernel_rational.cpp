#include "compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.hpp"
#include "compton_differential_cross_section/compton_kernel_rational/rational_details.hpp"
#include "utilities/units.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace compton::rational {

std::array<Pole, 8> const& poles()
{
    static auto const table = [] {
        std::array<Pole, 8> result{};
        for (std::size_t k = 0; k < result.size(); ++k) {
            // Eqs. (26) and (30), N = n + 1 = 16.
            double const s = std::sin(std::numbers::pi * (k + 0.5) / 16.0);
            double const re = -s * s;
            Complex const z{re, std::sqrt(1.0 - re * re)};
            result[k] = {z, z / (8.0 * (z - 1.0))};
        }
        return result;
    }();
    return table;
}

namespace {

// The pole arguments have positive real parts and are bounded away from
// zero in the sub-rest-energy domain. Reuse their reciprocals across
// terms. Fall back to scaled division if the norm overflows.
Complex reciprocal(Complex const z)
{
    double const norm = std::norm(z);
    if (!std::isfinite(norm) || norm == 0.0) {
        return 1.0 / z;
    }
    return std::conj(z) * (1.0 / norm);
}

} // namespace

template <bool Derivative>
PoleEvaluation
closed_form(Complex const zeta, double const epsilon, double const tau)
{
    // Eqs. (38e-g). Use the same shifted argument in both factors
    // of exp(x) E_2(x), in particular for the plus term in (38f).
    Complex const ym = zeta - epsilon;
    Complex const yp = zeta + epsilon;
    Complex const em = scaled_expint(2, ym / tau);
    Complex const ep = scaled_expint(2, yp / tau);
    Complex const inv_m = reciprocal(ym);
    Complex const inv_p = reciprocal(yp);
    Complex const hm = em * inv_m;
    Complex const hp = ep * inv_p;
    Complex const difference = hm - hp;
    Complex const first = (epsilon * tau) * inv_m * inv_p;
    Complex const second = (0.5 * tau) * difference;
    Complex const S = first - second;
    Complex const T = (0.5 * zeta) * difference;
    Complex const U = (0.5 * epsilon) * (hm + hp) - S;

    // Kershaw's 2^10 cancellation test, squared to avoid square roots.
    constexpr double limit2 = 1024.0 * 1024.0;
    double const h2 = std::max(std::norm(hm), std::norm(hp));
    bool const cancellation =
        h2 >= limit2 * std::norm(difference) ||
        std::max(std::norm(first), std::norm(second)) >=
            limit2 * std::norm(S) ||
        std::max(std::norm(S), 0.25 * epsilon * epsilon * h2) >=
            limit2 * std::norm(U);

    PoleTerms derivative{};
    if constexpr (Derivative) {
        // For x=y/tau and A_m=exp(x) E_m(x), tau dA_m/dtau =
        // 1 - (x + m - 1) A_m. Hold all kinematic quantities fixed.
        Complex const dhm = (1.0 - (ym / tau + 1.0) * em) * inv_m;
        Complex const dhp = (1.0 - (yp / tau + 1.0) * ep) * inv_p;
        derivative.S = S - (0.5 * tau) * (dhm - dhp);
        derivative.T = (0.5 * zeta) * (dhm - dhp);
        derivative.U = (0.5 * epsilon) * (dhm + dhp) - derivative.S;
    }
    return {{S, T, U}, derivative, 0, cancellation};
}

template <bool Derivative>
PoleEvaluation
taylor_series(Complex const zeta, double const epsilon, double const tau)
{
    // Eqs. (38b-d). U starts at r^3. Count powers relative to this
    // leading term, since even a tiny absolute error is amplified by 1/p.
    Complex const inv_zeta = reciprocal(zeta);
    Complex const r = epsilon * inv_zeta;
    double const v = std::norm(r);
    if (!(v <= 0.01)) {
        throw std::runtime_error("rational kernel: Taylor argument too large");
    }
    int count = 2;
    for (double tail = v; tail > 2e-14; tail *= v) {
        ++count;
    }
    int const last = 2 * count + 1; // at most 17
    Complex const x = zeta / tau;
    std::array<Complex, 18> A{};
    // Recur toward the well-conditioned orders. At large |x| a forward
    // recurrence would amplify roundoff by successive factors |x|/k.
    if (std::norm(x) < 36.0) {
        A[2] = scaled_expint(2, x);
        for (int k = 2; k < last; ++k) {
            A[k + 1] = (1.0 - x * A[k]) / static_cast<double>(k);
        }
    } else {
        Complex const inverse = tau * inv_zeta;
        A[last] = scaled_expint(last, x);
        for (int k = last - 1; k >= 2; --k) {
            A[k] = (1.0 - static_cast<double>(k) * A[k + 1]) * inverse;
        }
    }

    PoleTerms value{};
    PoleTerms derivative{};
    Complex power = r;
    Complex const r2 = r * r;
    for (int m = 0; m < count; ++m) {
        int const k = 2 * m + 2;
        Complex const s = power * A[k];
        value.S += s;
        value.T += static_cast<double>(k) * power * A[k + 1];
        value.U += (2.0 * m) * s;
        if constexpr (Derivative) {
            Complex const ds = power * (1.0 - (x + (k - 1.0)) * A[k]);
            derivative.S += ds;
            derivative.T += static_cast<double>(k) * power *
                            (1.0 - (x + static_cast<double>(k)) * A[k + 1]);
            derivative.U += (2.0 * m) * ds;
        }
        power *= r2;
    }
    return {value, derivative, count, false};
}

template <bool Derivative>
PoleEvaluation
evaluate_pole(Complex const zeta, double const epsilon, double const tau)
{
    // Avoid two shifted special functions when U would lose about ten
    // bits or more. Check the actual cancellations elsewhere.
    if (epsilon * epsilon <= std::norm(zeta) / 1024.0) {
        return taylor_series<Derivative>(zeta, epsilon, tau);
    }
    auto const closed = closed_form<Derivative>(zeta, epsilon, tau);
    if (closed.cancellation) {
        return taylor_series<Derivative>(zeta, epsilon, tau);
    }
    return closed;
}

// Also used by the numerical tests through the internal Python bindings.
template PoleEvaluation closed_form<true>(Complex, double, double);
template PoleEvaluation taylor_series<true>(Complex, double, double);
template PoleEvaluation evaluate_pole<true>(Complex, double, double);

KernelPoint::KernelPoint(
    double const energy,
    double const E_prime,
    double const xi,
    double const temperature)
    : E(energy),
      T(temperature),
      tau(T * units::k_boltz / units::me_c2)
{
    assert_parameters(E, E_prime, xi, T);
    double const gamma = E / units::me_c2;
    double const gamma_p = E_prime / units::me_c2;
    in_domain = std::max(gamma, gamma_p) < 1.0;
    product = gamma * gamma_p;
    epsilon = 0.5 * (gamma + gamma_p);
    params = compute_params<double>(gamma, gamma_p, xi, tau);
}

template <bool Derivative> ComptonResult KernelPoint::evaluate() const
{
    if (!in_domain) {
        throw std::invalid_argument(
            "rational kernel requires both energies below m_e c^2");
    }
    auto const& p = params;
    double const sigma0 = sigma0_E(E, tau, p.lambda_plus);
    if (sigma0 == 0.0) {
        return {};
    }
    double const omega = std::sqrt(p.omega2);
    double const coeff_S = product - 2.0 / p.a;
    double const coeff_U = 2.0 / (product * p.a * p.a);

    // Eq. (38a) has already combined the fitted boundary term and the
    // integrals. Only the pole sum is doubled for conjugate symmetry.
    double const leading = 2.0 * tau * product / p.q;
    double sum = leading;
    double derivative = leading;
    double magnitude = leading;
    int terms = 0;
    for (auto const& pole : poles()) {
        Complex const w = omega * pole.z;
        Complex const zeta = p.Delta - w;
        Complex const coeff_T = -w * reciprocal(zeta) / p.a;
        auto const result = evaluate_pole<Derivative>(zeta, epsilon, tau);
        auto contribution = [&](PoleTerms const& v) {
            Complex const bracket =
                coeff_S * v.S + coeff_T * v.T + coeff_U * v.U;
            return 4.0 * (pole.residue * bracket).real();
        };
        double const term = contribution(result.value);
        sum += term;
        magnitude += std::abs(term);
        terms += 1 + result.terms;
        if constexpr (Derivative) {
            derivative += contribution(result.log_derivative);
        }
    }

    // Heuristic error scale for the order-15 fit, Taylor tail and
    // binary64 pole sum, amplified by cancellation in the final result.
    constexpr double fit_error = 2e-10;
    constexpr double arithmetic_error = 2e-12;
    double error = fit_error * std::abs(sum) + arithmetic_error * magnitude;
    double scale = sigma0;
    if constexpr (Derivative) {
        double const log_slope = (p.lambda_plus - kappa_ratio(tau)) / tau - 3.0;
        error = std::abs(log_slope) * error + fit_error * std::abs(derivative) +
                arithmetic_error * magnitude * (1.0 + p.Delta / tau);
        sum = derivative + log_slope * sum;
        scale /= T;
    }
    double const relative =
        error / (std::abs(sum) + constants::REL_ERROR_TINY_SCALE);
    return {scale * sum, scale * error, relative, terms};
}

template ComptonResult KernelPoint::evaluate<true>() const;
template ComptonResult KernelPoint::evaluate<false>() const;

} // namespace compton::rational

namespace compton {

ComptonResult ComptonKernelRational::sigma_E(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    return rational::KernelPoint(E, E_prime, xi, T).evaluate<false>();
}

ComptonResult ComptonKernelRational::dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    return rational::KernelPoint(E, E_prime, xi, T).evaluate<true>();
}

} // namespace compton
