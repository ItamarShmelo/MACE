#ifndef COMPTON_KERNEL_ASYMPTOTIC_SERIES_HPP
#define COMPTON_KERNEL_ASYMPTOTIC_SERIES_HPP
/**
 * @file compton_kernel_asymptotic_series.hpp
 * @brief Low-temperature asymptotic expansion of the Compton frequency kernel
 *        using Legendre polynomials.
 *
 * Implements the asymptotic series evaluation of the differential scattering
 * kernel Σ_E(E→E', ξ; τ):
 *
 *   Σ_E / Σ₀ = 2τγγ'/q + S₊ + S₋
 *   S± = Σₙ T_n±
 *
 * with terms built from powers (−τα±)^{n+1}, factorials, and Legendre
 * polynomials P_n(ζ±).  This is a divergent asymptotic series truncated at
 * its smallest terms; best suited for τ·max(α₊, α₋) < 0.05.
 *
 * The constructor flag `high_precision` selects double (~15 digits) or
 * double-double (~31 digits) arithmetic for the internal summation.
 */

#include "compton_common/compton_common.hpp"

namespace compton {

class ComptonKernelAsymptoticSeries {
  public:
    /**
     * @param high_precision  When true, use double-double (~31 digits)
     *                        arithmetic; when false, use double (~15 digits).
     * @param eps_rel  Relative convergence tolerance.
     * @param n_min    Minimum number of terms before convergence is tested.
     * @param n_max    Maximum number of terms; if reached without convergence,
     *                 sigma_E and dsigma_E_dT throw std::runtime_error and
     *                 evaluate returns FAILED_RESULT.
     */
    ComptonKernelAsymptoticSeries(
        bool high_precision = false,
        double eps_rel = 1e-8,
        int n_min = 4,
        int n_max = 200);

    /**
     * @brief Evaluate Σ_E(E → E', ξ; T) using the asymptotic series.
     *
     * @param E        Incident photon energy [erg]
     * @param E_prime  Scattered photon energy [erg]
     * @param xi       cos(scattering angle), strictly in (−1, 1)
     * @param T        Electron temperature [K]
     * @return ComptonResult with value and error estimates
     */
    ComptonResult sigma_E(double E, double E_prime, double xi, double T) const;

    /**
     * @brief Evaluate ∂Σ_E/∂T at a single phase-space point.
     *
     * Temperature derivative of the Compton kernel with respect to T [K],
     * computed analytically via asymptotic series expansion and applying
     * the chain rule dτ/dT = k_B / (m_e c²).
     *
     * @param E        Incident photon energy [erg]
     * @param E_prime  Scattered photon energy [erg]
     * @param xi       cos(scattering angle), strictly in (−1, 1)
     * @param T        Electron temperature [K]
     * @return ComptonResult with value and error estimates
     */
    ComptonResult
    dsigma_E_dT(double E, double E_prime, double xi, double T) const;

    /**
     * @brief Σ_E and ∂Σ_E/∂T, from parameters computed by the caller.
     *
     * Costs about as much as the derivative alone, because the derivative
     * needs the terms of Σ_E.  A value that does not converge is
     * FAILED_RESULT.
     */
    [[nodiscard]] KernelResults
    evaluate(KernelParams<double> const& params) const;

    /**
     * @brief Run both double and DD asymptotic series, return the relative
     * error.
     *
     * Computes |dd_value - dbl_value| / (|dd_value| + 1e-200).
     * Independent of the high_precision flag.  Useful for checking
     * whether double precision is sufficient for a given set of parameters.
     */
    double
    sigma_E_precision_check(double E, double E_prime, double xi, double T)
        const;

    /**
     * @brief Run both double and DD asymptotic series derivatives, return the
     *        relative error.
     *
     * Computes |dd_value - dbl_value| / (|dd_value| + 1e-200) on the
     * derivative.  Useful for checking whether double precision is
     * sufficient for the temperature derivative at a given parameter point.
     */
    double
    dsigma_E_dT_precision_check(double E, double E_prime, double xi, double T)
        const;

  private:
    /**
     * @brief Low-temperature asymptotic expansion using Legendre polynomials.
     *
     * Setup:
     *   ζ± = ρ± · α±
     *   η₊ = α₊ · (s/a² + ρ₊/a)
     *   η₋ = α₋ · (−s/a² + ρ₋/a)
     *
     * Term structure:
     *   T_n⁺ = (−τα₊)^{n+1}
     *          · [(−G·n! + (n+1)!/a) P_n(ζ₊) − η₊ (n+1)! P_{n+1}(ζ₊)]
     *   T_n⁻ = (−τα₋)^{n+1}
     *          · [(G·n! − (n+1)!/a) P_n(ζ₋) + η₋ (n+1)! P_{n+1}(ζ₋)]
     *
     * Result:
     *   Σ_E / Σ₀ = 2τγγ'/q + Σₙ (T_n⁺ + T_n⁻)
     *
     * The code sums T_n = T_n⁺ + T_n⁻ in terms of the scaled Legendre values
     *
     *   L_n^± = n! (−τα±)^{n+1} P_n(ζ±)
     *
     * which follow from the recurrence of the Legendre polynomials:
     *
     *   L_0^±     = −τα±
     *   L_{n+1}^± = (2n+1) (−τα± ζ±) L_n^± − n² (τα±)² L_{n−1}^±
     *
     * Since (n+1)! (−τα±)^{n+1} P_{n+1}(ζ±) = −L_{n+1}^± / (τα±),
     *
     *   T_n = (G − (n+1)/a) · (L_n⁻ − L_n⁺) + c₋ L_{n+1}⁻ − c₊ L_{n+1}⁺
     *
     *   c± = −η± / (τα±) = −(ρ± ± s/a) / (τa)
     *
     * In the code, (G − (n+1)/a) is coeff_current, c± is coeff_next_plus and
     * coeff_next_minus, L_n^± is L_plus.current and L_minus.current, and
     * L_{n+1}^± is L_plus.next and L_minus.next.
     *
     * This is a divergent asymptotic series; truncation at the smallest
     * term gives accuracy ~ exp(−1/(τα)).  Best suited for
     * τ · max(α₊, α₋) < 0.05.  A single term can be small by chance, so the
     * truncation looks for the smallest max(|T_n|, |T_{n+1}|).
     *
     * Derivative: since α±, ζ±, η±, G, a are all τ-independent, each term is
     * the term itself times a weight:
     *
     *   weight(n) = (λ₊ − κ)/τ² + (n − 2)/τ
     *
     * and the base term is 2γγ'/q · [(λ₊ − κ)/τ − 2].  Both series share their
     * terms, but each is truncated at its own smallest terms.
     *
     * Template parameter T selects double (~15 digits) or
     * double-double (~31 digits) arithmetic.
     */
    template <typename T>
    [[nodiscard]] KernelResults
    asymptotic_series(KernelParams<T> const& params) const;

    bool high_precision_;
    double eps_rel_;
    int n_min_, n_max_;
};

} // namespace compton

#endif
