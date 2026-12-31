#include "compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.hpp"
#include "compton_common/compton_common.hpp"
#include "utilities/complex_simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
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
            double const s = std::sin(
                std::numbers::pi * (static_cast<double>(k) + 0.5) / 16.0);
            double const re = -s * s;
            std::complex<double> const z{re, std::sqrt(1.0 - re * re)};
            result[0][k] = z;
            result[1][k] = z / (8.0 * (z - 1.0));
        }
        return result;
    }();
    return table;
}

/// As many poles as one vector register holds.
struct PoleGroup {
    ComplexSimd z;
    ComplexSimd residue;
};

static_assert(8 % Simd::size() == 0);

std::array<PoleGroup, 8 / Simd::size()> const& pole_groups()
{
    static auto const groups = [] {
        std::array<PoleGroup, 8 / Simd::size()> result{};
        auto const& [z, residues] = pole_table();
        for (std::size_t k = 0; k < z.size(); ++k) {
            PoleGroup& group = result[k / Simd::size()];
            std::size_t const i = k % Simd::size();
            group.z.re[i] = z[k].real();
            group.z.im[i] = z[k].imag();
            group.residue.re[i] = residues[k].real();
            group.residue.im[i] = residues[k].imag();
        }
        return result;
    }();
    return groups;
}

/// Whether all these poles use the Taylor series, with the backward recurrence
/// and the Padé form of Ehat.
bool use_common_series(
    ComplexSimd const& zeta,
    double const epsilon,
    double const tau)
{
    Simd const zeta_norm = norm(zeta);
    double const min_norm = smallest(zeta_norm);
    double const tau2 = tau * tau;
    return epsilon * epsilon * constants::RATIONAL_DIRECT_TAYLOR_INV_RATIO2 <=
               min_norm &&
           min_norm >= constants::RATIONAL_FORWARD_RECURRENCE_MAX_X2 * tau2 &&
           largest(zeta_norm) < details::COMPLEX_EHAT_CF_MIN_NORM * tau2;
}

using compton::complex_ehat;

/// Ehat_m for the arguments that use_common_series accepts.
ComplexSimd complex_ehat(int const m, ComplexSimd const& x)
{
    return details::complex_ehat_pade(m, x);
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

    // For x = y/τ, τ dEhat_m(x)/dτ = 1 − (x + m − 1) Ehat_m(x).  Hold all
    // kinematic quantities fixed.
    std::complex<double> const dh_minus =
        (1.0 - (y_minus / tau + 1.0) * ehat_minus) * inv_y_minus;
    std::complex<double> const dh_plus =
        (1.0 - (y_plus / tau + 1.0) * ehat_plus) * inv_y_plus;
    result.dS_pole_dlntau = result.S_pole - (0.5 * tau) * (dh_minus - dh_plus);
    result.dT_pole_dlntau = (0.5 * zeta) * (dh_minus - dh_plus);
    result.dU_pole_dlntau =
        (0.5 * epsilon) * (dh_minus + dh_plus) - result.dS_pole_dlntau;
    return result;
}

namespace {

// Inlined into the loop over the poles: as a separate function, GCC reads the
// Ehat table 16 bytes at a time right after writing it in 8-byte halves, which
// stalls.
template <typename Complex>
[[gnu::always_inline]] inline ComptonKernelRational::BasicPoleTerms<Complex>
taylor_series(Complex const& zeta, double const epsilon, double const tau)
{
    using namespace constants;

    // Eqs. (38b-d).  U starts at r³.  Count powers relative to this leading
    // term, since even a tiny absolute error is amplified by 1/p.
    Complex const inv_zeta = reciprocal(zeta);
    Complex const ratio = epsilon * inv_zeta;
    double const ratio_norm2 = largest(norm(ratio));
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
    Complex const x = zeta / tau;

    using EhatTable = std::array<Complex, details::COMPLEX_EHAT_MAX_ORDER + 1>;
    // Static, because a local array would be zeroed on every call.
    static thread_local EhatTable ehat_by_order{};

    if (largest(norm(x)) < RATIONAL_FORWARD_RECURRENCE_MAX_X2) {
        ehat_by_order[2] = complex_ehat(2, x);
        for (int k = 2; k < max_order; ++k) {
            ehat_by_order[k + 1] =
                (1.0 - x * ehat_by_order[k]) / static_cast<double>(k);
        }
    } else {
        Complex const inv_x = tau * inv_zeta;
        ehat_by_order[max_order] = complex_ehat(max_order, x);
        for (int k = max_order - 1; k >= 2; --k) {
            ehat_by_order[k] =
                (1.0 - static_cast<double>(k) * ehat_by_order[k + 1]) * inv_x;
        }
    }

    ComptonKernelRational::BasicPoleTerms<Complex> result{};
    Complex power = ratio;
    Complex const ratio2 = ratio * ratio;
    for (int m = 0; m < num_terms; ++m) {
        int const k = 2 * m + 2;
        Complex const s = power * ehat_by_order[k];
        result.S_pole += s;
        result.T_pole += static_cast<double>(k) * power * ehat_by_order[k + 1];
        result.U_pole += (2.0 * m) * s;
        Complex const ds = power * (1.0 - (x + (k - 1.0)) * ehat_by_order[k]);
        result.dS_pole_dlntau += ds;
        result.dT_pole_dlntau +=
            static_cast<double>(k) * power *
            (1.0 - (x + static_cast<double>(k)) * ehat_by_order[k + 1]);
        result.dU_pole_dlntau += (2.0 * m) * ds;
        power *= ratio2;
    }
    result.terms_used = num_terms;
    return result;
}

} // namespace

// used: the Python bindings of the numerical tests call these functions too.
[[gnu::used, gnu::always_inline]] inline ComptonKernelRational::PoleTerms
ComptonKernelRational::pole_taylor_series(
    std::complex<double> const zeta,
    double const epsilon,
    double const tau)
{
    return taylor_series(zeta, epsilon, tau);
}

[[gnu::used, gnu::always_inline]] inline ComptonKernelRational::PoleTerms
ComptonKernelRational::pole_terms(
    std::complex<double> const zeta,
    double const epsilon,
    double const tau)
{
    // Avoid two shifted special functions when U would lose about ten bits
    // or more.  Check the actual cancellations elsewhere.
    if (epsilon * epsilon <=
        std::norm(zeta) / constants::RATIONAL_DIRECT_TAYLOR_INV_RATIO2) {
        return pole_taylor_series(zeta, epsilon, tau);
    }
    PoleTerms const closed = pole_closed_form(zeta, epsilon, tau);
    if (closed.cancellation) {
        return pole_taylor_series(zeta, epsilon, tau);
    }
    return closed;
}

KernelResults
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
ComptonKernelRational::evaluate(KernelParams<double> const& params) const
{
    using namespace constants;

    KershawParams<double> const& p = params.kershaw;
    double const tau = params.tau;
    double const gamma = params.gamma;
    double const gamma_p = params.gamma_p;
    if (!(std::max(gamma, gamma_p) < 1.0)) {
        throw std::invalid_argument(
            "rational kernel requires both energies below m_e c^2");
    }
    double const sigma0 = sigma0_E(params.E, tau, p.lambda_plus);
    if (sigma0 == 0.0) {
        return {.sigma = ComptonResult{}, .dsigma_dT = ComptonResult{}};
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

    auto const add_poles = [&](auto const& w,
                               auto const& zeta,
                               auto const& residue,
                               auto const& terms) {
        using std::abs;
        auto const coeff_T = -w * reciprocal(zeta) / p.a;
        auto const contribution =
            [&](auto const& S_pole, auto const& T_pole, auto const& U_pole) {
                auto const bracket =
                    coeff_S * S_pole + coeff_T * T_pole + coeff_U * U_pole;
                return 4.0 * (residue * bracket).real();
            };
        auto const term =
            contribution(terms.S_pole, terms.T_pole, terms.U_pole);
        sum += total(term);
        magnitude += total(abs(term));
        dsum_dlntau += total(contribution(
            terms.dS_pole_dlntau,
            terms.dT_pole_dlntau,
            terms.dU_pole_dlntau));
    };

    auto const& z = poles();
    auto const& residues = pole_residues();
    for (std::size_t first = 0; first < z.size(); first += Simd::size()) {
        PoleGroup const& group = pole_groups()[first / Simd::size()];
        ComplexSimd const group_w = omega * group.z;
        ComplexSimd const group_zeta = p.Delta - group_w;
        if (use_common_series(group_zeta, epsilon, tau)) {
            auto const terms = taylor_series(group_zeta, epsilon, tau);
            add_poles(group_w, group_zeta, group.residue, terms);
            terms_used +=
                static_cast<int>(Simd::size()) * (1 + terms.terms_used);
            continue;
        }
        for (std::size_t k = first; k < first + Simd::size(); ++k) {
            std::complex<double> const w = omega * z[k];
            std::complex<double> const zeta = p.Delta - w;
            PoleTerms const terms = pole_terms(zeta, epsilon, tau);
            add_poles(w, zeta, residues[k], terms);
            terms_used += 1 + terms.terms_used;
        }
    }

    auto const make_result = [&](double const prefactor,
                                 double const normalized,
                                 double const abs_error) {
        return ComptonResult{
            .value = prefactor * normalized,
            .estimated_abs_error = prefactor * abs_error,
            .estimated_rel_error =
                abs_error /
                (std::abs(normalized) + constants::REL_ERROR_TINY_SCALE),
            .terms_used = terms_used};
    };

    // Heuristic error scale for the order-15 fit, Taylor tail and binary64
    // pole sum, amplified by cancellation in the final result.
    double const abs_error = RATIONAL_FIT_REL_ERROR * std::abs(sum) +
                             RATIONAL_ARITHMETIC_REL_ERROR * magnitude;
    double const dlnsigma0_dlntau =
        (p.lambda_plus - kappa_ratio(tau)) / tau - 3.0;
    ComptonResult const dsigma_dT = make_result(
        sigma0 / params.T,
        dsum_dlntau + dlnsigma0_dlntau * sum,
        std::abs(dlnsigma0_dlntau) * abs_error +
            RATIONAL_FIT_REL_ERROR * std::abs(dsum_dlntau) +
            RATIONAL_ARITHMETIC_REL_ERROR * magnitude * (1.0 + p.Delta / tau));
    return {
        .sigma = make_result(sigma0, sum, abs_error),
        .dsigma_dT = dsigma_dT};
}

ComptonResult ComptonKernelRational::sigma_E(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    return evaluate(make_kernel_params<double>(E, E_prime, xi, T)).sigma;
}

ComptonResult ComptonKernelRational::dsigma_E_dT(
    double const E,
    double const E_prime,
    double const xi,
    double const T) const
{
    return evaluate(make_kernel_params<double>(E, E_prime, xi, T)).dsigma_dT;
}

} // namespace compton
