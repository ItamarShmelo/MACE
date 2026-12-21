#ifndef COMPTON_KERNEL_RATIONAL_HPP
#define COMPTON_KERNEL_RATIONAL_HPP
/**
 * @file compton_kernel_rational.hpp
 * @brief Kershaw-Prasad-Beason thermal Compton frequency kernel via the
 *        order-15 rational approximation of Section 5.
 *
 * Implements Eq. (38) for the differential scattering kernel
 * Σ_E(E→E', ξ; τ).  The fitted rational approximation turns the electron
 * integral into a sum over the eight upper-half-plane poles z_k with
 * residues r_k:
 *
 *   Σ_E / Σ₀ = 2τγγ'/q + 4 Re Σ_k r_k [c_S S_k + c_T,k T_k + c_U U_k]
 *
 * where
 *   ζ_k   = Δ − ω z_k,        ε = (γ + γ')/2
 *   c_S   = γγ' − 2/a,        c_T,k = −ω z_k / (ζ_k a),   c_U = 2/(γγ' a²)
 *
 * and S_k, T_k, U_k are evaluated either in closed form from
 * Ehat_2((ζ_k ∓ ε)/τ) (Eqs. 38e-g) or by a Taylor series in ε/ζ_k
 * (Eqs. 38b-d) where the closed form cancels.  The temperature derivative
 * is analytic.  The approximation requires γ, γ' < 1.
 *
 * Use ComptonKernelHybridSolver for automatic regime selection.
 *
 * ─────────────────────────────────────────────────────────────────────────
 * REFERENCE
 * ─────────────────────────────────────────────────────────────────────────
 *
 *   D. S. Kershaw, M. K. Prasad, and J. D. Beason, "A simple and fast method
 *   for computing the relativistic Compton scattering kernel for radiative
 *   transfer," Journal of Quantitative Spectroscopy and Radiative Transfer
 *   36(4):273-282, 1986. doi:10.1016/0022-4073(86)90050-6.
 */

#include "compton_common/compton_common.hpp"

#include <array>
#include <complex>

namespace compton {

class ComptonKernelRational {
  public:
    /**
     * @brief Kershaw's S, T, U of Eqs. (38b-g) for one pole, and their
     *        temperature derivatives.
     *
     * The d*_pole_dlntau members hold τ ∂X/∂τ = ∂X/∂ln τ at fixed ζ and ε.
     * This form is natural for the closed form, where for x = y/τ
     *
     *   τ dEhat_m(x)/dτ = 1 − (x + m − 1) Ehat_m(x).
     *
     * dsigma_E_dT adds τ ∂ln σ₀/∂τ times the value sum to the derivative sum
     * and multiplies by σ₀/T, since ∂/∂T = (τ/T) ∂/∂τ.  The derivative
     * members are zero unless the derivative was requested.
     */
    struct PoleTerms {
        std::complex<double> S_pole;
        std::complex<double> T_pole;
        std::complex<double> U_pole;
        std::complex<double> dS_pole_dlntau;
        std::complex<double> dT_pole_dlntau;
        std::complex<double> dU_pole_dlntau;
        int terms_used;    ///< Taylor terms summed (0 for the closed form)
        bool cancellation; ///< Closed form lost about ten bits or more
    };

    /**
     * @brief Evaluate Σ_E(E → E', ξ; T) by Eq. (38).
     *
     * Throws std::invalid_argument unless both energies are below m_e c².
     *
     * @param E        Incident photon energy [erg]
     * @param E_prime  Scattered photon energy [erg]
     * @param xi       cos(scattering angle), strictly in (−1, 1)
     * @param T        Electron temperature [K]
     * @return ComptonResult with value and error estimates
     */
    [[nodiscard]] ComptonResult
    sigma_E(double E, double E_prime, double xi, double T) const;

    /**
     * @brief Evaluate ∂Σ_E/∂T [per K] by differentiating Eq. (38)
     *        analytically.
     *
     * @param E        Incident photon energy [erg]
     * @param E_prime  Scattered photon energy [erg]
     * @param xi       cos(scattering angle), strictly in (−1, 1)
     * @param T        Electron temperature [K]
     * @return ComptonResult with value and error estimates
     */
    [[nodiscard]] ComptonResult
    dsigma_E_dT(double E, double E_prime, double xi, double T) const;

    /**
     * @brief sigma_E from kinematic parameters computed by the caller.
     *
     * Skips input validation.  ComptonKernelHybridSolver computes the same
     * parameters for its dispatch and reuses them here.
     *
     * @param E        Incident photon energy [erg]
     * @param E_prime  Scattered photon energy [erg]
     * @param T        Electron temperature [K]
     * @param params   compute_params<double>(E/m_e c², E'/m_e c², ξ, kT/m_e c²)
     */
    [[nodiscard]] ComptonResult sigma_E_from_params(
        double E,
        double E_prime,
        double T,
        KershawParams<double> const& params) const;

    /// dsigma_E_dT from kinematic parameters computed by the caller.
    [[nodiscard]] ComptonResult dsigma_E_dT_from_params(
        double E,
        double E_prime,
        double T,
        KershawParams<double> const& params) const;

    /**
     * @brief Upper-half-plane poles z_k of the order-15 fit (Eqs. 26 and 30,
     *        N = 16).  Each represents a conjugate pair.
     */
    [[nodiscard]] static std::array<std::complex<double>, 8> const& poles();

    /// Residues r_k = z_k / (8 (z_k − 1)) of the poles.
    [[nodiscard]] static std::array<std::complex<double>, 8> const&
    pole_residues();

    /**
     * @brief Closed form of S, T, U for one pole (Eqs. 38e-g).
     *
     * Sets PoleTerms::cancellation when Kershaw's 2¹⁰ test detects lost
     * bits in the differences.
     *
     * @param zeta     ζ_k = Δ − ω z_k
     * @param epsilon  ε = (γ + γ')/2
     * @param tau      Dimensionless temperature kT / m_e c²
     */
    template <bool Derivative>
    [[nodiscard]] static PoleTerms
    pole_closed_form(std::complex<double> zeta, double epsilon, double tau);

    /**
     * @brief Taylor series of S, T, U in ε/ζ for one pole (Eqs. 38b-d).
     *
     * Throws std::runtime_error when |ε/ζ|² > 0.01.  Arguments as in
     * pole_closed_form.
     */
    template <bool Derivative>
    [[nodiscard]] static PoleTerms
    pole_taylor_series(std::complex<double> zeta, double epsilon, double tau);

    /**
     * @brief S, T, U for one pole: the Taylor series for |ε/ζ| ≤ 1/32 or when
     *        the closed form cancels, otherwise the closed form.
     */
    template <bool Derivative>
    [[nodiscard]] static PoleTerms
    pole_terms(std::complex<double> zeta, double epsilon, double tau);

  private:
    /**
     * @brief Eq. (38) and its error estimate at precomputed kinematics.
     *
     * Value sum:      Σ_E / Σ₀ (see the file comment)
     * Derivative sum: τ ∂(Σ_E/Σ₀)/∂τ + [(λ₊ − κ)/τ − 3] Σ_E/Σ₀, times σ₀/T
     */
    template <bool Derivative>
    [[nodiscard]] ComptonResult evaluate(
        double E,
        double E_prime,
        double T,
        KershawParams<double> const& params) const;
};

} // namespace compton

#endif
