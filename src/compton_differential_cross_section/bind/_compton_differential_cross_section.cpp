#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "compton_common/compton_common.hpp"
#include "compton_differential_cross_section/compton_kernel_approximate/compton_kernel_approximate.hpp"
#include "compton_differential_cross_section/compton_kernel_approximate_solver/compton_kernel_approximate_solver.hpp"
#include "compton_differential_cross_section/compton_kernel_asymptotic_series/compton_kernel_asymptotic_series.hpp"
#include "compton_differential_cross_section/compton_kernel_hybrid_solver/compton_kernel_hybrid_solver.hpp"
#include "compton_differential_cross_section/compton_kernel_power_series/compton_kernel_power_series.hpp"
#include "compton_differential_cross_section/compton_kernel_quadrature/compton_kernel_quadrature.hpp"
#include "compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.hpp"
#include "compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.hpp"
#include "utilities/bind_helpers.hpp"
#include "utilities/gauss_laguerre.hpp"

#include <complex>
#include <cstddef>
#include <utility>

namespace py = pybind11;
using namespace pybind11::literals;
using namespace compton;

namespace {

constexpr char const* VEC_DOC =
    "Return (values, estimated_abs_error), one element per E' in E_prime_arr";

/// ((S, T, U), (τ∂S/∂τ, τ∂T/∂τ, τ∂U/∂τ), terms_used, cancellation)
py::tuple pole_terms_to_tuple(ComptonKernelRational::PoleTerms const& terms)
{
    return py::make_tuple(
        py::make_tuple(terms.S_pole, terms.T_pole, terms.U_pole),
        py::make_tuple(
            terms.dS_pole_dlntau,
            terms.dT_pole_dlntau,
            terms.dU_pole_dlntau),
        terms.terms_used,
        terms.cancellation);
}

} // namespace

PYBIND11_MODULE(_compton_differential_cross_section, m)
{
    m.doc() = "Compton differential cross-section kernels: approximation, "
              "rational, power and asymptotic series, quadrature, and "
              "adaptive solvers";

    py::module_::import("compton_matrix._compton_common");

    // --- Fast K_G5 approximation ---
    py::class_<ComptonKernelApproximate>(m, "ComptonKernelApproximate")
        .def(py::init<>())
        .def(
            "sigma_E",
            &ComptonKernelApproximate::sigma_E,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "sigma_E_vec",
            [](ComptonKernelApproximate const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelApproximate::sigma_E);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC)
        .def(
            "dsigma_E_dT",
            &ComptonKernelApproximate::dsigma_E_dT,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "dsigma_E_dT_vec",
            [](ComptonKernelApproximate const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelApproximate::dsigma_E_dT);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC);

    // --- Power Series ---
    py::class_<ComptonPowerSeries>(m, "ComptonPowerSeries")
        .def(
            py::init<bool, double, int, int>(),
            "high_precision"_a = false,
            "eps_rel"_a = 1e-8,
            "n_min"_a = 4,
            "n_max"_a = 500)
        .def(
            "sigma_E",
            &ComptonPowerSeries::sigma_E,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "sigma_E_precision_check",
            &ComptonPowerSeries::sigma_E_precision_check,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "sigma_E_vec",
            [](ComptonPowerSeries const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonPowerSeries::sigma_E);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC)
        .def(
            "dsigma_E_dT",
            &ComptonPowerSeries::dsigma_E_dT,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "dsigma_E_dT_vec",
            [](ComptonPowerSeries const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonPowerSeries::dsigma_E_dT);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC)
        .def(
            "dsigma_E_dT_precision_check",
            &ComptonPowerSeries::dsigma_E_dT_precision_check,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a);

    m.def(
        "ehat_cf",
        [](int const m_order, double const x) { return ehat(m_order, x); },
        "m"_a,
        "x"_a,
        "Scaled exponential integral via continued fraction: Ehat_m(x) = "
        "exp(x) * E_m(x)");

    // --- Asymptotic Series ---
    py::class_<ComptonKernelAsymptoticSeries>(
        m,
        "ComptonKernelAsymptoticSeries")
        .def(
            py::init<bool, double, int, int>(),
            "high_precision"_a = false,
            "eps_rel"_a = 1e-8,
            "n_min"_a = 4,
            "n_max"_a = 200)
        .def(
            "sigma_E",
            &ComptonKernelAsymptoticSeries::sigma_E,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "sigma_E_precision_check",
            &ComptonKernelAsymptoticSeries::sigma_E_precision_check,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "sigma_E_vec",
            [](ComptonKernelAsymptoticSeries const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelAsymptoticSeries::sigma_E);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC)
        .def(
            "dsigma_E_dT",
            &ComptonKernelAsymptoticSeries::dsigma_E_dT,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "dsigma_E_dT_vec",
            [](ComptonKernelAsymptoticSeries const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelAsymptoticSeries::dsigma_E_dT);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC)
        .def(
            "dsigma_E_dT_precision_check",
            &ComptonKernelAsymptoticSeries::dsigma_E_dT_precision_check,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a);

    // --- Quadrature ---
    py::enum_<QuadratureForm>(m, "QuadratureForm")
        .value("PostIBP", QuadratureForm::PostIntegrationByParts)
        .value("PreIBP", QuadratureForm::PreIntegrationByParts);

    py::class_<ComptonKernelQuadrature>(m, "ComptonKernelQuadrature")
        .def(
            py::init<int, QuadratureForm>(),
            "NL"_a = 64,
            "form"_a = QuadratureForm::PostIntegrationByParts)
        .def(
            "sigma_E",
            &ComptonKernelQuadrature::sigma_E,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "sigma_E_vec",
            [](ComptonKernelQuadrature const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelQuadrature::sigma_E);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC)
        .def(
            "dsigma_E_dT",
            &ComptonKernelQuadrature::dsigma_E_dT,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "dsigma_E_dT_vec",
            [](ComptonKernelQuadrature const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelQuadrature::dsigma_E_dT);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC);

    m.def(
        "scaled_K2",
        &scaled_K2,
        "x"_a,
        "Returns kve(2, x) = exp(x) * K_2(x)");

    m.def(
        "scaled_K1",
        &scaled_K1,
        "x"_a,
        "Returns kve(1, x) = exp(x) * K_1(x)");

    m.def(
        "kappa_ratio",
        &kappa_ratio,
        "tau"_a,
        "Returns K_1(1/tau) / K_2(1/tau)");

    m.def(
        "gauss_laguerre_rule",
        [](int N) { return bind::rule_to_numpy(compute_gauss_laguerre(N)); },
        "N"_a,
        "Compute N-point Gauss-Laguerre nodes and weights");

    // --- Solver ---
    py::class_<ComptonKernelSolver>(
        m,
        "ComptonKernelSolver",
        "Adaptive solver.  Never raises: a value that it cannot compute is 0 "
        "with both error estimates equal to 1.")
        .def(
            py::init<double, double, double, double, double, bool>(),
            "asymp_tau_alpha_threshold"_a =
                constants::ASYMP_TAU_ALPHA_THRESHOLD,
            "power_series_self_tol"_a = 1e-7,
            "asymp_self_tol"_a = 1e-7,
            "dd_power_series_self_tol"_a = 0.5,
            "dd_asymp_self_tol"_a = 0.5,
            "verbose"_a = false)
        .def(
            "sigma_E",
            &ComptonKernelSolver::sigma_E,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "dsigma_E_dT",
            &ComptonKernelSolver::dsigma_E_dT,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "sigma_E_and_dsigma_E_dT",
            [](ComptonKernelSolver const& self,
               double E,
               double E_prime,
               double xi,
               double T) {
                KernelResults const results =
                    self.sigma_E_and_dsigma_E_dT(E, E_prime, xi, T);
                return std::pair{results.sigma, results.dsigma_dT};
            },
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "sigma_E_vec",
            [](ComptonKernelSolver const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelSolver::sigma_E);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC)
        .def(
            "dsigma_E_dT_vec",
            [](ComptonKernelSolver const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelSolver::dsigma_E_dT);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC);

    // --- Hybrid solver ---
    py::class_<ComptonKernelHybridSolver, ComptonKernelSolver>(
        m,
        "ComptonKernelHybridSolver")
        .def(py::init<bool>(), "verbose"_a = false)
        .def(
            "sigma_E",
            &ComptonKernelHybridSolver::sigma_E,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "dsigma_E_dT",
            &ComptonKernelHybridSolver::dsigma_E_dT,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "sigma_E_vec",
            [](ComptonKernelHybridSolver const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelHybridSolver::sigma_E);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC)
        .def(
            "dsigma_E_dT_vec",
            [](ComptonKernelHybridSolver const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelHybridSolver::dsigma_E_dT);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC);

    // --- Rational kernel (Kershaw Section 5) ---
    py::class_<ComptonKernelRational>(m, "ComptonKernelRational")
        .def(py::init<>())
        .def(
            "sigma_E",
            &ComptonKernelRational::sigma_E,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "dsigma_E_dT",
            &ComptonKernelRational::dsigma_E_dT,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "sigma_E_vec",
            [](ComptonKernelRational const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelRational::sigma_E);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC)
        .def(
            "dsigma_E_dT_vec",
            [](ComptonKernelRational const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelRational::dsigma_E_dT);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC);

    // Private access to the individual terms for independent accuracy tests.
    m.def(
        "_scaled_expint",
        &complex_ehat,
        "m"_a,
        "z"_a,
        "Scaled exponential integral of complex argument: exp(z) * E_m(z)");

    m.def(
        "_rational_poles",
        [] {
            auto const& poles = ComptonKernelRational::poles();
            auto const& residues = ComptonKernelRational::pole_residues();
            py::list result;
            for (std::size_t k = 0; k < poles.size(); ++k) {
                result.append(py::make_tuple(poles[k], residues[k]));
            }
            return result;
        },
        "Upper-half-plane poles and residues of the order-15 fit");

    m.def(
        "_rational_closed",
        [](std::complex<double> const zeta,
           double const epsilon,
           double const tau) {
            return pole_terms_to_tuple(
                ComptonKernelRational::pole_closed_form(zeta, epsilon, tau));
        },
        "zeta"_a,
        "epsilon"_a,
        "tau"_a,
        "Closed-form pole terms, Eqs. (38e-g)");

    m.def(
        "_rational_taylor",
        [](std::complex<double> const zeta,
           double const epsilon,
           double const tau) {
            return pole_terms_to_tuple(
                ComptonKernelRational::pole_taylor_series(zeta, epsilon, tau));
        },
        "zeta"_a,
        "epsilon"_a,
        "tau"_a,
        "Taylor-series pole terms, Eqs. (38b-d)");

    m.def(
        "_rational_pole",
        [](std::complex<double> const zeta,
           double const epsilon,
           double const tau) {
            return pole_terms_to_tuple(
                ComptonKernelRational::pole_terms(zeta, epsilon, tau));
        },
        "zeta"_a,
        "epsilon"_a,
        "tau"_a,
        "Pole terms by the method the rational kernel selects");

    // --- Fast three-case solver ---
    py::class_<ComptonKernelApproximateSolver, ComptonKernelSolver>(
        m,
        "ComptonKernelApproximateSolver")
        .def(py::init<bool>(), "verbose"_a = false)
        .def(
            "sigma_E",
            &ComptonKernelApproximateSolver::sigma_E,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "dsigma_E_dT",
            &ComptonKernelApproximateSolver::dsigma_E_dT,
            "E"_a,
            "E_prime"_a,
            "xi"_a,
            "T"_a)
        .def(
            "sigma_E_vec",
            [](ComptonKernelApproximateSolver const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelApproximateSolver::sigma_E);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC)
        .def(
            "dsigma_E_dT_vec",
            [](ComptonKernelApproximateSolver const& self,
               double E,
               py::array_t<
                   double,
                   py::array::c_style | py::array::forcecast> const&
                   E_prime_arr,
               double xi,
               double T) {
                return compton::bind::vectorize_sigma(
                    self,
                    E,
                    E_prime_arr,
                    xi,
                    T,
                    &ComptonKernelApproximateSolver::dsigma_E_dT);
            },
            "E"_a,
            "E_prime_arr"_a,
            "xi"_a,
            "T"_a,
            VEC_DOC);
}
