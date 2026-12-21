#ifndef COMPTON_RATIONAL_DETAILS_HPP
#define COMPTON_RATIONAL_DETAILS_HPP

#include "compton_common/compton_common.hpp"

#include <array>
#include <complex>

namespace compton::rational {

/// Compute the kinematics once for both dispatch and the pole sum.
struct KernelPoint {
    KernelPoint(double E, double E_prime, double xi, double T);

    double E, T, tau, product, epsilon;
    bool in_domain;
    KershawParams<double> params;

    template <bool Derivative> [[nodiscard]] ComptonResult evaluate() const;
};

using Complex = std::complex<double>;

struct Pole {
    Complex z;
    Complex residue;
};

/// Each upper half-plane pole represents a conjugate pair.
std::array<Pole, 8> const& poles();

/// exp(z) E_m(z), Re(z) > 0, for the orders used by Eq. (38).
Complex scaled_expint(int m, Complex z);

struct PoleTerms {
    Complex S, T, U;
};

struct PoleEvaluation {
    PoleTerms value;
    PoleTerms log_derivative; // tau times the partial derivative w.r.t. tau
    int terms;
    bool cancellation;
};

template <bool Derivative>
PoleEvaluation closed_form(Complex zeta, double epsilon, double tau);

template <bool Derivative>
PoleEvaluation taylor_series(Complex zeta, double epsilon, double tau);

template <bool Derivative>
PoleEvaluation evaluate_pole(Complex zeta, double epsilon, double tau);

} // namespace compton::rational

#endif
