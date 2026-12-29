#ifndef COMPTON_COMMON_HPP
#define COMPTON_COMMON_HPP
/**
 * @file compton_common.hpp
 * @brief Shared kinematics and normalization for the Kershaw-Prasad-Beason
 *        Compton scattering kernel.
 *
 * Header-only common utilities used by both direct quadrature and series
 * evaluation modules.
 */

#include <algorithm>
#include <array>
#include <boost/math/special_functions/bessel.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <ostream>
#include <sstream>
#include <stdexcept>

#include "utilities/double_double.hpp"
#include "utilities/units.hpp"

namespace compton {

using DD = dd::DoubleDouble;

inline std::ostream& operator<<(std::ostream& os, DD const& x)
{
    os << "(" << x.upper << ", " << x.lower << ")";
    return os;
}

namespace details {

inline double dd_to_double(DD const& x)
{
    return x.upper + x.lower;
}

inline double to_double(double const value)
{
    return value;
}

inline double to_double(DD const& value)
{
    return dd_to_double(value);
}

inline DD dd_abs(DD const& x)
{
    if (x.upper < 0.0 || (x.upper == 0.0 && x.lower < 0.0)) {
        return -x;
    }
    return x;
}

/**
 * @brief Inverse hyperbolic sine in double-double precision.
 *
 * asinh(x) = log(x + sqrt(x^2 + 1))
 */
inline DD dd_asinh(DD const& x)
{
    return (x + (x * x + 1.0).sqrt()).log();
}

inline double param_abs(double const value)
{
    return std::abs(value);
}

inline DD param_abs(DD const& value)
{
    return dd_abs(value);
}

inline double param_sqrt(double const value)
{
    return std::sqrt(value);
}

inline DD param_sqrt(DD const& value)
{
    return value.sqrt();
}

inline double param_exp(double const value)
{
    return std::exp(value);
}

inline DD param_exp(DD const& value)
{
    return value.exp();
}

inline double param_asinh(double const value)
{
    return std::asinh(value);
}

inline DD param_asinh(DD const& value)
{
    return dd_asinh(value);
}

inline double param_log(double const value)
{
    return std::log(value);
}

inline DD param_log(DD const& value)
{
    return value.log();
}

inline double param_clamp(double const value, double const lo, double const hi)
{
    return std::clamp(value, lo, hi);
}

inline DD param_clamp(DD const& value, DD const& lo, DD const& hi)
{
    if (value < lo) {
        return lo;
    }
    if (value > hi) {
        return hi;
    }
    return value;
}

inline bool param_isfinite(double const value)
{
    return std::isfinite(value);
}

inline bool param_isfinite(DD const& value)
{
    return std::isfinite(value.upper);
}

template <typename T> struct MachineEps;

template <> struct MachineEps<double> {
    static constexpr double value = std::numeric_limits<double>::epsilon();
};

template <> struct MachineEps<DD> {
    static constexpr double value = std::numeric_limits<double>::epsilon() *
                                    std::numeric_limits<double>::epsilon();
};

template <typename T> struct EhatCfConfig;

template <> struct EhatCfConfig<double> {
    static constexpr double cf_tol = 1e-14;
    static constexpr int max_iter = 1000;
};

/// The tolerance must sit near DD machine epsilon (~5e-32): the E_1 series
/// cancels by up to ~500x for x < 4, and the power-series P+ - P- difference
/// can cancel by 1e13, so a looser tolerance leaks into the kernel at the
/// 1e-5 level without showing in the roundoff estimate.
template <> struct EhatCfConfig<DD> {
    static constexpr double cf_tol = 1e-30;
    static constexpr int max_iter = 2000;
};

template <typename T> struct EhatAmpBudget;

template <> struct EhatAmpBudget<double> {
    static constexpr double value = 1e3;
};

template <> struct EhatAmpBudget<DD> {
    static constexpr double value = 1e15;
};

template <typename T> struct EulerMascheroni;

template <> struct EulerMascheroni<double> {
    static constexpr double value = std::numbers::egamma_v<double>;
};

template <> struct EulerMascheroni<DD> {
    static constexpr DD value{
        5.772156649015328655e-01,
        -4.942915152430644834e-18};
};

/**
 * @brief Evaluate Ehat_1(x) via the Taylor series for E_1(x).
 *
 * Uses E_1(x) = -gamma - ln(x) + sum_{k=1}^N (-1)^{k+1} x^k / (k * k!)
 * then Ehat_1(x) = exp(x) * E_1(x).
 *
 * The series converges for all x > 0 but is used only for x < 4 where
 * the continued fraction is slow.  For x < 1 the sum has no cancellation
 * (all terms positive); in [1, 4) mild cancellation is well within double
 * precision (~2 digits lost at x = 4).
 */
template <typename T> inline T ehat_series(T const& x, double const tol)
{
    T const gamma_euler = EulerMascheroni<T>::value;
    T const ln_x = param_log(x);

    // S = sum_{k=1}^N (-1)^{k+1} x^k / (k * k!)
    // Recurrence: term_{k+1} = term_k * (-x) * k / ((k+1)^2)
    T const neg_x = -x;
    T term(x);
    T S = term;
    for (int k = 1; k <= 80; ++k) {
        // k/(k+1)^2 is not exact in double; rounding it would cap the DD
        // series at double accuracy, and E_1 = -gamma - ln x + S cancels
        // by up to ~500x for x < 4.
        T const recur_factor = T(static_cast<double>(k)) /
                               T(static_cast<double>((k + 1) * (k + 1)));
        term = term * neg_x * recur_factor;
        S = S + term;
        if (param_abs(term) < tol * param_abs(S)) {
            break;
        }
    }

    T const E1 = -gamma_euler - ln_x + S;
    return param_exp(x) * E1;
}

/**
 * @brief Hankel asymptotic sum for exp(x) K_ν(x) · √(2x/π), with μ = 4ν².
 *
 * The k-th term is Π_{j=1}^{k} (μ − (2j−1)²) / (8 x j).  Summation stops once
 * a term falls below double-precision resolution of the running sum.  For
 * x ≥ 50 and ν ≤ 2 this takes at most 13 terms, far below the k ≈ 2x where
 * the asymptotic series starts to diverge.
 */
inline double hankel_scaled_K_sum(double const mu, double const x)
{
    double const inv8x = 1.0 / (8.0 * x);
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; k <= 40; ++k) {
        double const odd = 2.0 * k - 1.0;
        term *= (mu - odd * odd) * inv8x / k;
        sum += term;
        if (std::abs(term) < 1e-17 * std::abs(sum)) {
            break;
        }
    }
    return sum;
}

/**
 * @brief Nodes t_i of the 24-point Gaussian rule for exp(−t) / (t+4)²⁴ on
 *        [0, ∞), used by complex_ehat_pade.
 *
 * The rule matches moments at z = 4 and z = ∞.  Reproduce the nodes and
 * weights with `benchmarks/generate_rational_references.py --rule`.
 */
inline constexpr std::array<double, 24> COMPLEX_EHAT_NODES = {
    0.015242734716085997, 0.08086102652713055, 0.20116494267925691,
    0.38010197873432994,  0.62347452054839425, 0.93909427343201013,
    1.3369392583473698,   1.8293144342000978,  2.4310005102857448,
    3.1593782230868679,   4.0345262091668914,  5.0793104661487138,
    6.3195122075982981,   7.7840774429333743,  9.5056159012377357,
    11.521335660416396,   13.874695358547058,  16.618243310122903,
    19.818524159118276,   23.564914237850665,  27.9868447980258,
    33.291941258969679,   39.869755381143719,  48.706573860958443};

/// Weights of the rule above with the factor (t_i+4)²⁴ absorbed.
inline constexpr std::array<double, 24> COMPLEX_EHAT_NODE_WEIGHTS = {
    0.038587468133564999,   0.085267409471258035,   0.12169626813858732,
    0.14361356765976066,    0.14904006771550707,    0.13875190347354527,
    0.11631580185533712,    0.087381679144009447,   0.058214466868082813,
    0.033884749852771852,   0.016914067168315707,   0.0070827889407937853,
    0.0024262041520462809,  0.00066080012236695935, 0.0001385919096996922,
    2.1584304148142471e-05, 2.3928449633351399e-06, 1.7946464131409733e-07,
    8.540508156229401e-09,  2.3669538179457849e-10, 3.3762780391629936e-12,
    2.0358585785818723e-14, 3.6019076972042474e-17, 7.5729686815929442e-21};

/// Highest order supported by complex_ehat (Kershaw's Eq. 38 needs m ≤ 17).
inline constexpr int COMPLEX_EHAT_MAX_ORDER = 17;

/// Below this |z|², and for Re z < 1, complex_ehat sums the E₁ series.
inline constexpr double COMPLEX_EHAT_SERIES_MAX_NORM = 9.0;

/// From this |z|² on, complex_ehat uses the continued fraction.
inline constexpr double COMPLEX_EHAT_CF_MIN_NORM = 128.0 * 128.0;

/// Continued-fraction depth sufficient at |z| ≥ 128 for m ≤ 17.
inline constexpr int COMPLEX_EHAT_CF_LEVELS = 6;

/// Row m−1 holds the order-m weights w_i t_i^(m−1) / (m−1)!.
inline constexpr auto COMPLEX_EHAT_WEIGHTS = [] {
    std::array<
        std::array<double, COMPLEX_EHAT_NODES.size()>,
        COMPLEX_EHAT_MAX_ORDER>
        table{};
    for (std::size_t i = 0; i < COMPLEX_EHAT_NODES.size(); ++i) {
        table[0][i] = COMPLEX_EHAT_NODE_WEIGHTS[i];
        for (int m = 1; m < COMPLEX_EHAT_MAX_ORDER; ++m) {
            table[m][i] = table[m - 1][i] * COMPLEX_EHAT_NODES[i] / m;
        }
    }
    return table;
}();

/**
 * @brief Ehat_m(z) near the logarithmic singularity (|z| < 3, Re z < 1).
 *
 * Sums the Taylor series of E₁(z), as ehat_series does on the real axis, then
 * recurs upward with Ehat_{k+1}(z) = (1 − z Ehat_k(z)) / k.  For |z| < 3 the
 * recurrence amplifies errors only modestly.
 */
inline std::complex<double>
complex_ehat_series(int const m, std::complex<double> const z)
{
    std::complex<double> term = z;
    std::complex<double> sum = term;
    for (int k = 1; k <= 40; ++k) {
        double const next = k + 1;
        term *= -z * (k / (next * next));
        sum += term;
        if (std::norm(term) < 1e-32 * std::norm(sum)) {
            break;
        }
    }
    std::complex<double> value =
        std::exp(z) * (sum - std::numbers::egamma - std::log(z));
    for (int k = 1; k < m; ++k) {
        value = (1.0 - z * value) / static_cast<double>(k);
    }
    return value;
}

/**
 * @brief Ehat_m(z) for |z| ≥ 128 by the continued fraction of ehat.
 *
 * Evaluated backwards from a fixed depth, which avoids the squared
 * denominators of the equivalent partial fractions.
 */
inline std::complex<double>
complex_ehat_cf(int const m, std::complex<double> const z)
{
    std::complex<double> tail{};
    for (int j = COMPLEX_EHAT_CF_LEVELS; j >= 1; --j) {
        tail = static_cast<double>((m + j - 1) * j) /
               (z + static_cast<double>(m + 2 * j) - tail);
    }
    return 1.0 / (z + static_cast<double>(m) - tail);
}

/**
 * @brief Ehat_m(z) by multipoint Padé approximation of its Stieltjes integral.
 *
 *   Ehat_m(z) = ∫₀^∞ exp(−t) t^(m−1) / ((m−1)! (t + z)) dt
 *             ≈ Σᵢ wᵢ t_i^(m−1) / ((m−1)! (t_i + z))
 *
 * All orders share the poles −t_i.  Real and imaginary parts are summed
 * separately with one real division per node.
 */
inline std::complex<double>
complex_ehat_pade(int const m, std::complex<double> const z)
{
    auto const& weights = COMPLEX_EHAT_WEIGHTS[m - 1];
    double real = 0.0;
    double imag = 0.0;
    double const y2 = z.imag() * z.imag();
    for (std::size_t i = 0; i < COMPLEX_EHAT_NODES.size(); ++i) {
        double const x = z.real() + COMPLEX_EHAT_NODES[i];
        double const factor = weights[i] / (x * x + y2);
        real += x * factor;
        imag += factor;
    }
    return {real, -z.imag() * imag};
}

} // namespace details

/**
 * @brief Scaled exponential integral: Ehat_m(x) = exp(x) * E_m(x).
 *
 * Evaluated via the convergents of the continued fraction (DLMF 8.9.2):
 *   Ehat_m(x) = 1/(x+m - m*1/(x+m+2 - (m+1)*2/(x+m+4 - ...)))
 */
template <typename T>
inline T ehat(
    int const m,
    T const& x,
    double const cf_tol = details::EhatCfConfig<T>::cf_tol,
    int const max_iter = details::EhatCfConfig<T>::max_iter)
{
    using namespace details;

    if (!(x > 0.0)) {
        throw std::invalid_argument("ehat requires x > 0");
    }
    if (m < 1) {
        throw std::invalid_argument("ehat requires m >= 1");
    }

    if (m == 1 && x < T(4.0)) {
        return ehat_series(x, cf_tol);
    }

    // Convergents f_j = A_j / B_j of the continued fraction 1 / Ehat_m(x):
    //   A_j = b_j A_{j-1} + a_j A_{j-2},  and the same for B_j,
    // with b_j = x + m + 2j and a_j = -(m + j - 1) j.  A_j and B_j are
    // positive.
    T A_prev = 1.0;
    T A = x + m;
    T B_prev = 0.0;
    T B = 1.0;
    // |A_j B_{j-1} - A_{j-1} B_j|, which equals the product of the |a_j|.
    double determinant = 1.0;

    // A_j and B_j grow like factorials.  A power of two rescales them exactly.
    constexpr double SCALE_LIMIT = 0x1p256;
    constexpr double SCALE = 0x1p-256;

    for (int j = 1; j <= max_iter; ++j) {
        double const aj =
            -static_cast<double>(m + j - 1) * static_cast<double>(j);
        T const bj = x + (m + 2 * j);

        T const A_next = bj * A + A_prev * aj;
        T const B_next = bj * B + B_prev * aj;
        A_prev = A;
        A = A_next;
        B_prev = B;
        B = B_next;
        determinant *= -aj;

        // |f_j / f_{j-1} - 1| < cf_tol
        if (determinant < cf_tol * to_double(A_prev) * to_double(B)) {
            return B / A;
        }

        if (to_double(A) > SCALE_LIMIT) {
            A = A * SCALE;
            A_prev = A_prev * SCALE;
            B = B * SCALE;
            B_prev = B_prev * SCALE;
            determinant *= SCALE * SCALE;
        }
    }

    std::ostringstream message;
    message << "ehat failed to converge: m=" << m;
    message << ", x=" << x;
    message << ", max_iter=" << max_iter << ", tol=" << cf_tol;
    throw std::runtime_error(message.str());
}

/**
 * @brief Scaled exponential integral of complex argument:
 *        Ehat_m(z) = exp(z) · E_m(z) for Re z > 0 and 1 ≤ m ≤ 17.
 *
 * Used by the pole terms of Kershaw's rational kernel (Eq. 38).  Three
 * branches:
 *   - |z| < 3, Re z < 1: series for E₁ plus upward recurrence
 *     (details::complex_ehat_series)
 *   - |z| ≥ 128:         continued fraction (details::complex_ehat_cf)
 *   - otherwise:         24-point multipoint Padé (details::complex_ehat_pade)
 */
inline std::complex<double>
complex_ehat(int const m, std::complex<double> const z)
{
    if (m < 1 || m > details::COMPLEX_EHAT_MAX_ORDER || !(z.real() > 0.0) ||
        !std::isfinite(z.real()) || !std::isfinite(z.imag())) {
        throw std::invalid_argument(
            "scaled expint requires 1 <= m <= 17 and finite Re(z) > 0");
    }
    double const magnitude2 = std::norm(z);
    if (z.real() < 1.0 && magnitude2 < details::COMPLEX_EHAT_SERIES_MAX_NORM) {
        return details::complex_ehat_series(m, z);
    }
    if (magnitude2 >= details::COMPLEX_EHAT_CF_MIN_NORM) {
        return details::complex_ehat_cf(m, z);
    }
    return details::complex_ehat_pade(m, z);
}

/**
 * @brief Scaled modified Bessel function: K̃₂(x) = exp(x) · K₂(x).
 *
 * Uses Boost cyl_bessel_k for x < 50 (numerically stable after multiplying
 * by exp(x)), and the Hankel asymptotic expansion summed to double precision
 * for x ≥ 50 where the direct computation would overflow/underflow.
 */
inline double scaled_K2(double x)
{
    if (!(x > 0.0) || !std::isfinite(x)) {
        throw std::invalid_argument("scaled_K2 requires finite x > 0");
    }

    if (x < 50.0) {
        return std::exp(x) * boost::math::cyl_bessel_k(2, x);
    }

    constexpr double mu = 16.0;
    return std::sqrt(std::numbers::pi / (2.0 * x)) *
           details::hankel_scaled_K_sum(mu, x);
}

/**
 * @brief Scaled modified Bessel function: K̃₁(x) = exp(x) · K₁(x).
 *
 * Same strategy as scaled_K2: Boost cyl_bessel_k for x < 50, Hankel
 * asymptotic for x >= 50.  Hankel parameter mu = 4·1² = 4 (vs 16 for K₂).
 */
inline double scaled_K1(double const x)
{
    if (!(x > 0.0) || !std::isfinite(x)) {
        throw std::invalid_argument("scaled_K1 requires finite x > 0");
    }

    if (x < 50.0) {
        return std::exp(x) * boost::math::cyl_bessel_k(1, x);
    }

    constexpr double mu = 4.0;
    return std::sqrt(std::numbers::pi / (2.0 * x)) *
           details::hankel_scaled_K_sum(mu, x);
}

/**
 * @brief Last temperature-only Bessel values evaluated by this thread.
 *
 * A multigroup matrix evaluates the kernel millions of times at one
 * temperature, and K₁(1/τ), K₂(1/τ) are expensive for 1/τ < 50, where they
 * use Boost's long-double Bessel functions.
 */
struct K2Cache {
    bool valid = false;
    double tau = 0.0;
    double value = 0.0;
};

struct KappaCache {
    bool valid = false;
    double tau = 0.0;
    double value = 0.0;
};

/// K̃₂(1/τ), cached per thread for the last τ.
inline double scaled_K2_of_inverse_tau(double const tau)
{
    static thread_local K2Cache cache;
    if (!cache.valid || cache.tau != tau) {
        cache.value = scaled_K2(1.0 / tau);
        cache.tau = tau;
        cache.valid = true;
    }
    return cache.value;
}

/**
 * @brief Bessel ratio κ(τ) = K₁(1/τ) / K₂(1/τ).
 *
 * Computed via scaled Bessel functions to avoid overflow for small τ.
 * Asymptotics: κ → 1 as τ → 0, κ → 1/(2τ) as τ → ∞.
 */
inline double kappa_ratio(double const tau)
{
    static thread_local KappaCache cache;
    if (!cache.valid || cache.tau != tau) {
        double const x = 1.0 / tau;
        cache.value = scaled_K1(x) / scaled_K2(x);
        cache.tau = tau;
        cache.valid = true;
    }
    return cache.value;
}

namespace constants {

/// Floor added to relative-error denominators to avoid division by zero.
constexpr double REL_ERROR_TINY_SCALE = 1e-300;

/// Number of consecutive below-tolerance terms required before a series is
/// accepted as converged.  The convergence tests compare the change of a
/// difference of two series, which can vanish at a single n by cancellation
/// while both series are still far from converged.
constexpr int SERIES_CONVERGED_STREAK = 2;

} // namespace constants

/**
 * @brief Pre-computed kinematic parameters for a given (γ, γ', ξ, τ).
 *
 * Derived quantities used by both quadrature and series evaluations:
 *   a  = 1 − ξ                         (related to momentum transfer)
 *   s  = 1/γ + 1/γ'                    (sum of inverse energies)
 *   q  = √[(γ'−γ)² + 2γγ'a]           (momentum transfer magnitude)
 *   Δ  = √[(1 + γγ'a/2)(1 + (γ'−γ)²/(2γγ'a))]
 *   λ₊ = (γ'−γ)/2 + Δ                  (min electron Lorentz factor)
 *   ρ₊ = λ₊ + γ,  ρ₋ = λ₊ − γ'        (shifted momentum parameters)
 *   α± = 1/√(ρ±² + ω²)                 (appear in boundary terms)
 *   G, A±, Ψ                            (combined constants for the integrand)
 */
template <typename T> struct KershawParams {
    T a, s, q, omega2;
    T Delta, lambda_plus, rho_plus, rho_minus;
    T alpha_plus, alpha_minus;
    T G, A_plus, A_minus, Psi;
};

/**
 * @brief Compute all kinematic parameters from dimensionless energies.
 *
 * This is a pure function (no state); it derives (a, s, q, Δ, λ₊, ρ±, α±,
 * G, A±, Ψ) from the inputs.  Used by both quadrature and series modules.
 */
template <typename T>
inline KershawParams<T> compute_params(
    double const gamma,
    double const gamma_p,
    double const xi,
    double const tau)
{

    KershawParams<T> p{};

    T const gamma_t = static_cast<T>(gamma);
    T const gamma_p_t = static_cast<T>(gamma_p);
    T const xi_t = static_cast<T>(xi);
    T const tau_t = static_cast<T>(tau);
    T const one = static_cast<T>(1.0);
    T const two = static_cast<T>(2.0);

    p.a = one - xi_t;
    p.s = one / gamma_t + one / gamma_p_t;

    T const dg = gamma_p_t - gamma_t;
    T const q2 = dg * dg + two * gamma_t * gamma_p_t * p.a;
    p.q = details::param_sqrt(q2);

    p.omega2 = (one + xi_t) / p.a;

    T const gg_a = gamma_t * gamma_p_t * p.a;
    T const factor1 = one + gg_a / two;
    T const factor2 = one + (dg * dg) / (two * gg_a);
    p.Delta = details::param_sqrt(factor1 * factor2);

    p.lambda_plus = dg / two + p.Delta;

    if (p.lambda_plus < one - 1e-12) {
        throw std::runtime_error("lambda_plus significantly below 1");
    }
    if (p.lambda_plus < one) {
        p.lambda_plus = one;
    }

    p.rho_plus = p.lambda_plus + gamma_t;
    p.rho_minus = p.lambda_plus - gamma_p_t;

    T const Rp0 = p.rho_plus * p.rho_plus + p.omega2;
    T const Rm0 = p.rho_minus * p.rho_minus + p.omega2;
    p.alpha_plus = one / details::param_sqrt(Rp0);
    p.alpha_minus = one / details::param_sqrt(Rm0);

    T const a2 = p.a * p.a;
    p.G = -gamma_t * gamma_p_t + two / p.a + two / (gamma_t * gamma_p_t * a2);

    T const s_over_tau_a2 = p.s / (tau_t * a2);
    p.A_plus = p.G - s_over_tau_a2;
    p.A_minus = p.G + s_over_tau_a2;

    p.Psi = two * tau_t * gamma_t * gamma_p_t / p.q +
            p.s / a2 * (p.alpha_plus + p.alpha_minus) +
            (p.rho_plus * p.alpha_plus - p.rho_minus * p.alpha_minus) / p.a;

    return p;
}

/**
 * @brief Compute the microscopic prefactor σ₀ = r_e² m_e c² / (4E²τ)
 *                                               × exp(−(λ₊−1)/τ) / K̃₂(1/τ).
 *
 * The exponential suppression factor exp(−(λ₊−1)/τ) controls the kernel
 * magnitude: elastic scattering (λ₊→1) has no suppression, while large
 * energy transfers (λ₊≫1) are exponentially suppressed.
 */
inline double
sigma0_E(double const E, double const tau, double const lambda_plus)
{
    return units::r_e2 * units::me_c2 / (4.0 * E * E * tau) *
           std::exp(-(lambda_plus - 1.0) / tau) / scaled_K2_of_inverse_tau(tau);
}

/// Result of a kernel evaluation: value plus heuristic error estimates.
struct ComptonResult {
    /// Σ_E in [cm²/erg] (microscopic, per free electron)
    double value = 0.0;
    double estimated_abs_error = 0.0;
    /// abs_error / |value|
    double estimated_rel_error = 0.0;
    /// number of series terms evaluated (0 for quadrature)
    int terms_used = 0;
};

/// A value that could not be computed.
constexpr ComptonResult FAILED_RESULT{
    .value = 0.0,
    .estimated_abs_error = 1.0,
    .estimated_rel_error = 1.0,
    .terms_used = 0};

/// Σ_E and ∂Σ_E/∂T at one point.
struct KernelResults {
    ComptonResult sigma = FAILED_RESULT;
    ComptonResult dsigma_dT = FAILED_RESULT;
};

[[nodiscard]] inline bool has_failed(ComptonResult const& result)
{
    return result.estimated_abs_error == FAILED_RESULT.estimated_abs_error;
}

/// Converts a derivative with respect to τ into one with respect to T.
inline ComptonResult per_kelvin(ComptonResult const& per_tau)
{
    if (has_failed(per_tau)) {
        return per_tau;
    }
    constexpr double dtau_dT = units::k_boltz / units::me_c2;
    return ComptonResult{
        .value = per_tau.value * dtau_dT,
        .estimated_abs_error = per_tau.estimated_abs_error * dtau_dT,
        .estimated_rel_error = per_tau.estimated_rel_error,
        .terms_used = per_tau.terms_used};
}

/**
 * @brief Validate the four common kernel parameters.
 *
 * Throws std::invalid_argument when any precondition is violated.
 *
 * @param E        Incident photon energy [erg]
 * @param E_prime  Scattered photon energy [erg]
 * @param xi       cos(scattering angle), strictly in (-1, 1)
 * @param T        Electron temperature [K]
 */
inline void assert_parameters(
    double const E,
    double const E_prime,
    double const xi,
    double const T)
{
    if (!(E > 0.0) || !std::isfinite(E)) {
        throw std::invalid_argument("E must be finite and > 0");
    }
    if (!(E_prime > 0.0) || !std::isfinite(E_prime)) {
        throw std::invalid_argument("E_prime must be finite and > 0");
    }
    if (!(T > 0.0) || !std::isfinite(T)) {
        throw std::invalid_argument("T must be finite and > 0");
    }
    if (xi <= -1.0 || xi >= 1.0 || !std::isfinite(xi)) {
        throw std::invalid_argument(
            "xi must be finite and strictly inside (-1, 1)");
    }
    if (1.0 - xi < 1e-14) {
        throw std::invalid_argument("xi too close to 1");
    }
}

/**
 * @brief The inputs of one kernel evaluation and everything derived from them.
 *
 * Built by make_kernel_params, so the inputs it holds are valid.  Real is the
 * precision of the kinematics (double or double-double).
 */
template <typename Real> struct KernelParams {
    double E;       ///< incident photon energy [erg]
    double E_prime; ///< scattered photon energy [erg]
    double xi;      ///< cos(scattering angle)
    double T;       ///< electron temperature [K]
    double gamma;   ///< E / m_e c²
    double gamma_p; ///< E' / m_e c²
    double tau;     ///< kT / m_e c²
    KershawParams<Real> kershaw;
};

/// Validates the inputs and computes the parameters of a kernel evaluation.
template <typename Real>
inline KernelParams<Real> make_kernel_params(
    double const E,
    double const E_prime,
    double const xi,
    double const T)
{
    assert_parameters(E, E_prime, xi, T);
    double const gamma = E / units::me_c2;
    double const gamma_p = E_prime / units::me_c2;
    double const tau = T * units::k_boltz / units::me_c2;
    return KernelParams<Real>{
        E,
        E_prime,
        xi,
        T,
        gamma,
        gamma_p,
        tau,
        compute_params<Real>(gamma, gamma_p, xi, tau)};
}

} // namespace compton

#endif
