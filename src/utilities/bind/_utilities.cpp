#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "utilities/bind_helpers.hpp"
#include "utilities/gauss_laguerre.hpp"
#include "utilities/gauss_legendre.hpp"

using namespace pybind11::literals;

PYBIND11_MODULE(_utilities, m)
{
    m.doc() = "Quadrature utilities: Gauss-Legendre and Gauss-Laguerre rules";

    m.def(
        "gauss_legendre_rule",
        [](int N) {
            return compton::bind::rule_to_numpy(
                compton::compute_gauss_legendre(N));
        },
        "N"_a,
        "Compute N-point Gauss-Legendre nodes and weights on [-1, 1]");

    m.def(
        "gauss_laguerre_rule",
        [](int N) {
            return compton::bind::rule_to_numpy(
                compton::compute_gauss_laguerre(N));
        },
        "N"_a,
        "Compute N-point Gauss-Laguerre nodes and weights");
}
