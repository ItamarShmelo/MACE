#ifndef COMPTON_BENCHMARK_POINT_GRID_HPP
#define COMPTON_BENCHMARK_POINT_GRID_HPP

#include "utilities/units.hpp"

#include <array>
#include <cmath>
#include <vector>

/// One phase-space point of the benchmark grids.
struct Point {
    double E;
    double E_prime;
    double xi;
    double T;
};

/**
 * @brief Structured benchmark grid: temperatures from 0.01 to 100 keV, photon
 *        energies from 1e-3 to 10 kT, eight angles, and scattered energies
 *        at seven thermal widths around the cold Compton line.
 */
inline std::vector<Point> make_grid()
{
    std::array<double, 9> const temperatures =
        {0.01, 0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 70.0, 100.0};
    std::array<double, 6> const ratios = {1e-3, 1e-2, 0.1, 1.0, 3.0, 10.0};
    std::array<double, 8> const angles =
        {-0.999, -0.9, -0.5, 0.0, 0.5, 0.9, 0.99, 0.999};
    std::array<double, 7> const offsets =
        {-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0};

    std::vector<Point> points;
    points.reserve(
        temperatures.size() * ratios.size() * angles.size() * offsets.size());
    for (double const kT_kev : temperatures) {
        double const tau = kT_kev * units::kev / units::me_c2;
        for (double const ratio : ratios) {
            double const E = ratio * kT_kev * units::kev;
            double const gamma = E / units::me_c2;
            for (double const xi : angles) {
                double const cold_line = gamma / (1.0 + gamma * (1.0 - xi));
                for (double const offset : offsets) {
                    double const gamma_prime =
                        cold_line *
                        std::exp(offset * std::sqrt(2.0 * tau * (1.0 - xi)));
                    points.push_back(
                        {E,
                         gamma_prime * units::me_c2,
                         xi,
                         kT_kev * units::kev_kelvin});
                }
            }
        }
    }
    return points;
}

#endif
