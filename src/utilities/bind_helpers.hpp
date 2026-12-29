#ifndef COMPTON_BIND_HELPERS_HPP
#define COMPTON_BIND_HELPERS_HPP
/**
 * @file bind_helpers.hpp
 * @brief Pybind11 utilities shared across binding translation units.
 *
 * Provides flat-vector-to-numpy reshaping helpers used by both the
 * multigroup and Monte Carlo pybind11 modules, plus a vectorized-sigma
 * helper shared by the kernel binding modules.
 */

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "compton_common/compton_common.hpp"

#include <vector>

namespace py = pybind11;

namespace compton::bind {

/** @brief Copy a vector to a 1-D numpy array. */
inline py::array_t<double> to_numpy(std::vector<double> const& v)
{
    return py::array_t<double>(static_cast<py::ssize_t>(v.size()), v.data());
}

/** @brief The (nodes, weights) of a quadrature rule as numpy arrays. */
template <typename Rule> py::tuple rule_to_numpy(Rule const& rule)
{
    return py::make_tuple(to_numpy(rule.nodes), to_numpy(rule.weights));
}

/**
 * @brief Reshape a flat G*G*A vector into a 3-D numpy array [G, G, A].
 *
 * @tparam Fn  Callable returning std::vector<double>.
 * @param G               Number of energy groups.
 * @param num_angle_bins  Number of angle bins (A).
 * @param fn              Callable that produces the flat data.
 */
template <typename Fn>
py::array_t<double>
flat_to_numpy_3d(int const G, int const num_angle_bins, Fn const& fn)
{
    std::vector<double> const flat = fn();
    return py::array_t<double>({G, G, num_angle_bins}, flat.data());
}

/**
 * @brief Reshape a flat G*G vector into a 2-D numpy array [G, G].
 *
 * @tparam Fn  Callable returning std::vector<double>.
 * @param G   Number of energy groups.
 * @param fn  Callable that produces the flat data.
 */
template <typename Fn>
py::array_t<double> flat_to_numpy_2d(int const G, Fn const& fn)
{
    std::vector<double> const flat = fn();
    return py::array_t<double>({G, G}, flat.data());
}

/**
 * @brief Vectorize a scalar kernel method over an array of E' values.
 *
 * Calls (self.*fn)(E, E'[i], xi, T) for each element, collecting
 * ComptonResult::value and ComptonResult::estimated_abs_error into two
 * numpy arrays returned as a tuple.
 *
 * @tparam Class           Kernel class (e.g. ComptonKernelQuadrature).
 * @tparam MemberFunction  Pointer-to-member returning ComptonResult.
 */
template <typename Class, typename MemberFunction>
py::tuple vectorize_sigma(
    Class const& self,
    double E,
    py::array_t<double, py::array::c_style | py::array::forcecast> const&
        E_prime_arr,
    double xi,
    double T,
    MemberFunction fn)
{
    auto in = E_prime_arr.unchecked<1>();
    py::ssize_t const n = in.shape(0);

    py::array_t<double> values(n);
    py::array_t<double> errors(n);
    auto out_values = values.mutable_unchecked<1>();
    auto out_errors = errors.mutable_unchecked<1>();

    for (py::ssize_t i = 0; i < n; ++i) {
        ComptonResult const r = (self.*fn)(E, in(i), xi, T);
        out_values(i) = r.value;
        out_errors(i) = r.estimated_abs_error;
    }
    return py::make_tuple(values, errors);
}

} // namespace compton::bind

#endif
