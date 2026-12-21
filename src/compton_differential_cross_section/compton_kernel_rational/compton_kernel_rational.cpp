#include "compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.hpp"
#include "compton_common/compton_common.hpp"
#include "utilities/units.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>

namespace compton {

namespace constants {
/// Kershaw's cancellation test: 2¹⁰ lost bits, squared to compare norms.
constexpr double RATIONAL_CANCELLATION_LIMIT2 = 1024.0 * 1024.0;
/// Largest |ε/ζ|² accepted by the Taylor series.
constexpr double RATIONAL_TAYLOR_MAX_RATIO2 = 0.01;
/// The Taylor series stops once |ε/ζ|^(2n) relative to its first term is
/// below this tolerance.
constexpr double RATIONAL_TAYLOR_TAIL_TOL = 2e-14;
/// Below this |ζ/τ|² the Ehat_m recurrence runs forward, otherwise backward.
constexpr double RATIONAL_FORWARD_RECURRENCE_MAX_X2 = 36.0;
/// Use the Taylor series directly when |ε/ζ|² ≤ 1 / this (|ε/ζ| ≤ 1/32).
constexpr double RATIONAL_DIRECT_TAYLOR_INV_RATIO2 = 1024.0;
/// Relative error scale of the order-15 fit.
constexpr double RATIONAL_FIT_REL_ERROR = 2e-10;
/// Relative roundoff scale of the Taylor tail and binary64 pole sum.
constexpr double RATIONAL_ARITHMETIC_REL_ERROR = 2e-12;
} // namespace constants

namespace {

/**
 * @brief 1/z via the conjugate.
 *
 * The pole arguments have positive real parts and are bounded away from zero
 * in the sub-rest-energy domain, so their reciprocals are reused across
 * terms.  Falls back to complex division if the norm overflows.
 */
std::complex<double> reciprocal(std::complex<double> const z)
{
    double const norm = std::norm(z);
    if (!std::isfinite(norm) || norm == 0.0) {
        return 1.0 / z;
    }
    return std::conj(z) * (1.0 / norm);
}

/**
 * @brief Row 0: poles z_k of the order-15 fit (Eqs. 26 and 30,
 *        N = n + 1 = 16).  Row 1: residues r_k = z_k / (8 (z_k − 1)).
 *
 * Keep z_k and r_k in one loop.  GCC then folds both at compile time.
 * Dividing the stored z_k at run time instead rounds three residues
 * differently in the last bit.
 */
std::array<std::array<std::complex<double>, 8>, 2> const& pole_table()
{
    static auto const table = [] {
        std::array<std::array<std::complex<double>, 8>, 2> result{};
        for (std::size_t k = 0; k < result[0].size(); ++k) {
            double const s = std::sin(std::numbers::pi * (k + 0.5) / 16.0);
            double const re = -s * s;
            std::complex<double> const z{re, std::sqrt(1.0 - re * re)};
            result[0][k] = z;
            result[1][k] = z / (8.0 * (z - 1.0));
        }
        return result;
    }();
    return table;
}

} // namespace

std::array<std::complex<double>, 8> const& ComptonKernelRational::poles()
{
    return pole_table()[0];
}

std::array<std::complex<double>, 8> const&
ComptonKernelRational::pole_residues()
{
    return pole_table()[1];
}

template <bool Derivative>
ComptonKernelRational::PoleTerms ComptonKernelRational::pole_closed_form(
    std::complex<double> const zeta,
    double const epsilon,
    double const tau)
{
    using namespace constants;

    // Eqs. (38e-g).  Use the same shifted argument in both factors of
    // exp(x) E_2(x), in particular for the plus term in (38f).
    std::complex<double> const y_minus = zeta - epsilon;
    std::complex<double> const y_plus = zeta + epsilon;
    std::complex<double> const ehat_minus = complex_ehat(2, y_minus / tau);
    std::complex<double> const ehat_plus = complex_ehat(2, y_plus / tau);
    std::complex<double> const inv_y_minus = reciprocal(y_minus);
    std::complex<double> const inv_y_plus = reciprocal(y_plus);
    std::complex<double> const h_minus = ehat_minus * inv_y_minus;
    std::complex<double> const h_plus = ehat_plus * inv_y_plus;
    std::complex<double> const h_difference = h_minus - h_plus;
    std::complex<double> const first =
        (epsilon * tau) * inv_y_minus * inv_y_plus;
    std::complex<double> const second = (0.5 * tau) * h_difference;

    PoleTerms result{};
    result.S_pole = first - second;
    result.T_pole = (0.5 * zeta) * h_difference;
    result.U_pole = (0.5 * epsilon) * (h_minus + h_plus) - result.S_pole;

    // Kershaw's 2¹⁰ cancellation test, squared to avoid square roots.
    double const h_norm = std::max(std::norm(h_minus), std::norm(h_plus));
    result.cancellation =
        h_norm >= RATIONAL_CANCELLATION_LIMIT2 * std::norm(h_difference) ||
        std::max(std::norm(first), std::norm(second)) >=
            RATIONAL_CANCELLATION_LIMIT2 * std::norm(result.S_pole) ||
        std::max(std::norm(result.S_pole), 0.25 * epsilon * epsilon * h_norm) >=
            RATIONAL_CANCELLATION_LIMIT2 * std::norm(result.U_pole);

    if constexpr (Derivative) {
        // For x = y/τ, τ dEhat_m(x)/dτ = 1 − (x + m − 1) Ehat_m(x).  Hold all
        // kinematic quantities fixed.
        std::complex<double> const dh_minus =
            (1.0 - (y_minus / tau + 1.0) * ehat_minus) * inv_y_minus;
        std::complex<double> const dh_plus =
            (1.0 - (y_plus / tau + 1.0) * ehat_plus) * inv_y_plus;
        result.dS_pole_dlntau =
            result.S_pole - (0.5 * tau) * (dh_minus - dh_plus);
        result.dT_pole_dlntau = (0.5 * zeta) * (dh_minus - dh_plus);
        result.dU_pole_dlntau =
            (0.5 * epsilon) * (dh_minus + dh_plus) - result.dS_pole_dlntau;
    }
    return result;
}

template <bool Derivative>
ComptonKernelRational::PoleTerms ComptonKernelRational::pole_taylor_series(
    std::complex<double> const zeta,
    double const epsilon,
    double const tau)
{
    using namespace constants;

    // Eqs. (38b-d).  U starts at r³.  Count powers relative to this leading
    // term, since even a tiny absolute error is amplified by 1/p.
    std::complex<double> const inv_zeta = reciprocal(zeta);
    std::complex<double> const ratio = epsilon * inv_zeta;
    double const ratio_norm2 = std::norm(ratio);
    if (!(ratio_norm2 <= RATIONAL_TAYLOR_MAX_RATIO2)) {
        throw std::runtime_error("rational kernel: Taylor argument too large");
    }
    int num_terms = 2;
    for (double tail = ratio_norm2; tail > RATIONAL_TAYLOR_TAIL_TOL;
         tail *= ratio_norm2) {
        ++num_terms;
    }
    int const max_order = 2 * num_terms + 1; // at most 17

    // Recur toward the well-conditioned orders.  At large |x| a forward
    // recurrence would amplify roundoff by successive factors |x|/k.
    std::complex<double> const x = zeta / tau;
    std::array<std::complex<double>, details::COMPLEX_EHAT_MAX_ORDER + 1>
        ehat_by_order{};
    if (std::norm(x) < RATIONAL_FORWARD_RECURRENCE_MAX_X2) {
        ehat_by_order[2] = complex_ehat(2, x);
        for (int k = 2; k < max_order; ++k) {
            ehat_by_order[k + 1] =
                (1.0 - x * ehat_by_order[k]) / static_cast<double>(k);
        }
    } else {
        std::complex<double> const inv_x = tau * inv_zeta;
        ehat_by_order[max_order] = complex_ehat(max_order, x);
        for (int k = max_order - 1; k >= 2; --k) {
            ehat_by_order[k] =
                (1.0 - static_cast<double>(k) * ehat_by_order[k + 1]) * inv_x;
        }
    }

    PoleTerms result{};
    std::complex<double> power = ratio;
    std::complex<double> const ratio2 = ratio * ratio;
    for (int m = 0; m < num_terms; ++m) {
        int const k = 2 * m + 2;
        std::complex<double> const s = power * ehat_by_order[k];
        result.S_pole += s;
        result.T_pole += static_cast<double>(k) * power * ehat_by_order[k + 1];
        result.U_pole += (2.0 * m) * s;
        if constexpr (Derivative) {
            std::complex<double> const ds =
                power * (1.0 - (x + (k - 1.0)) * ehat_by_order[k]);
            result.dS_pole_dlntau += ds;
            result.dT_pole_dlntau +=
                static_cast<double>(k) * power *
                (1.0 - (x + static_cast<double>(k)) * ehat_by_order[k + 1]);
            result.dU_pole_dlntau += (2.0 * m) * ds;
        }
        power *= ratio2;
    }
    result.terms_used = num_terms;
    return result;
}

template <bool Derivative>
ComptonKernelRational::PoleTerms ComptonKernelRational::pole_terms(
    std::complex<double> const zeta,
    double const epsilon,
    double const tau)
{
    // Avoid two shifted special functions when U would lose about ten bits
    // or more.  Check the actual cancellations elsewhere.
    if (epsilon * epsilon <=
        std::norm(zeta) / constants::RATIONAL_DIRECT_TAYLOR_INV_RATIO2) {
        return pole_taylor_series<Derivative>(zeta, epsilon, tau);
    }
    PoleTerms const closed = pole_closed_form<Derivative>(zeta, epsilon, tau);
    if (closed.cancellation) {
        return pole_taylor_series<Derivative>(zeta, epsilon, tau);
    }
    return closed;
}

// Also used by the numerical tests through the Python bindings.
template ComptonKernelRational::PoleTerms
ComptonKernelRational::pole_closed_form<true>(
    std::complex<double>,
    double,
    double);
template ComptonKernelRational::PoleTerms
ComptonKernelRational::pole_taylor_series<true>(
    std::complex<double>,
    double,
    double);
template ComptonKernelRational::PoleTerms
ComptonKernelRational::pole_terms<true>(std::complex<double>, double, double);

template <bool Derivative>
ComptonResult ComptonKernelRational::evaluate(
    double const E,
    double const E_prime,
    double const T,
    KershawParams<double> const& p) const
{
    using namespace constants;

    double const tau = T * units::k_boltz / units::me_c2;
    double const gamma = E / units::me_c2;
    double const gamma_p = E_prime / units::me_c2;
    if (!(std::max(gamma, gamma_p) < 1.0)) {
        throw std::invalid_argument(
            "rational kernel requires both energies below m_e c^2");
    }
    double const sigma0 = sigma0_E(E, tau, p.lambda_plus);
    if (sigma0 == 0.0) {
        return ComptonResult{};
    }

    double const gamma_gamma_p = gamma * gamma_p;
    double const epsilon = 0.5 * (gamma + gamma_p);
    double const omega = std::sqrt(p.omega2);
    double const coeff_S = gamma_gamma_p - 2.0 / p.a;
    double const coeff_U = 2.0 / (gamma_gamma_p * p.a * p.a);

    // Eq. (38a) has already combined the fitted boundary term and the
    // integrals.  Only the pole sum is doubled for conjugate symmetry.
    double const leading = 2.0 * tau * gamma_gamma_p / p.q;
    double sum = leading;
    double dsum_dlntau = leading;
    double magnitude = leading;
    int terms_used = 0;
    auto const& z = poles();
    auto const& residues = pole_residues();
    for (std::size_t k = 0; k < z.size(); ++k) {
        std::complex<double> const w = omega * z[k];
        std::complex<double> const zeta = p.Delta - w;
        std::complex<double> const coeff_T = -w * reciprocal(zeta) / p.a;
        PoleTerms const terms = pole_terms<Derivative>(zeta, epsilon, tau);
        auto const contribution = [&](std::complex<double> const S_pole,
                                      std::complex<double> const T_pole,
                                      std::complex<double> const U_pole) {
            std::complex<double> const bracket =
                coeff_S * S_pole + coeff_T * T_pole + coeff_U * U_pole;
            return 4.0 * (residues[k] * bracket).real();
        };
        double const term =
            contribution(terms.S_pole, terms.T_pole, terms.U_pole);
        sum += term;
        magnitude += std::abs(term);
        terms_used += 1 + terms.terms_used;
        if constexpr (Derivative) {
            dsum_dlntau += contribution(
                terms.dS_pole_dlntau,
                terms.dT_pole_dlntau,
                terms.dU_pole_dlntau);
        }
    }

    // Heuristic error scale for the order-15 fit, Taylor tail and binary64
    // pole sum, amplified by cancellation in the final result.
    double normalized = sum;
    double abs_error = RATIONAL_FIT_REL_ERROR * std::abs(sum) +
                       RATIONAL_ARITHMETIC_REL_ERROR * magnitude;
    double prefactor = sigma0;
    if constexpr (Derivative) {
        double const dlnsigma0_dlntau =
            (p.lambda_plus - kappa_ratio(tau)) / tau - 3.0;
        abs_error =
            std::abs(dlnsigma0_dlntau) * abs_error +
            RATIONAL_FIT_REL_ERROR * std::abs(dsum_dlntau) +
            RATIONAL_ARITHMETIC_REL_ERROR * magnitude * (1.0 + p.Delta / tau);
        normalized = dsum_dlntau + dlnsigma0_dlntau * sum;
        prefactor = sigma0 / T;
    }
    double const rel_error =
        abs_error / (std::abs(normalized) + constants::REL_ERROR_TINY_SCALE);
    return ComptonResult{
        prefactor * normalized,
        prefactor * abs_error,
        rel_error,
        terms_used};
}

ComptonResult ComptonKernelRational::sigma_E(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    assert_parameters(E, E_prime, xi, T);
    double const tau = T * units::k_boltz / units::me_c2;
    KershawParams<double> const p = compute_params<double>(
        E / units::me_c2,
        E_prime / units::me_c2,
        xi,
        tau);
    return evaluate<false>(E, E_prime, T, p);
}

ComptonResult ComptonKernelRational::dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    assert_parameters(E, E_prime, xi, T);
    double const tau = T * units::k_boltz / units::me_c2;
    KershawParams<double> const p = compute_params<double>(
        E / units::me_c2,
        E_prime / units::me_c2,
        xi,
        tau);
    return evaluate<true>(E, E_prime, T, p);
}

ComptonResult ComptonKernelRational::sigma_E_from_params(
    double const E,
    double const E_prime,
    double const T,
    KershawParams<double> const& params) const
{
    return evaluate<false>(E, E_prime, T, params);
}

ComptonResult ComptonKernelRational::dsigma_E_dT_from_params(
    double const E,
    double const E_prime,
    double const T,
    KershawParams<double> const& params) const
{
    return evaluate<true>(E, E_prime, T, params);
}

} // namespace compton
