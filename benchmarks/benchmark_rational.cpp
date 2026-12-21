#include "compton_differential_cross_section/compton_kernel_hybrid_solver/compton_kernel_hybrid_solver.hpp"
#include "compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.hpp"
#include "compton_multigroup/compton_multigroup_deterministic/compton_multigroup_deterministic.hpp"
#include "point_grid.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

/// Wall-clock budget of all timings; the benchmark aborts beyond it.
constexpr auto TIMING_BUDGET = std::chrono::minutes(4);
/// Target duration of one baseline plus one candidate batch [s].
constexpr double BATCH_PAIR_SECONDS = 0.04;
constexpr double MAX_BATCH_REPEATS = 128.0;
/// Random hot points sampled by check_hot_points.
constexpr int SAMPLE_COUNT = 100000;
constexpr unsigned SAMPLE_SEED = 23034;
/// Skip sampled points whose reference value is below this.
constexpr double MIN_REFERENCE_VALUE = 1e-280;
/// Pointwise relative-error target of the hybrid solver.
constexpr double REL_ERROR_TARGET = 1e-7;
/// Matrix entries above this fraction of the peak count as significant.
constexpr double SIGNIFICANT_ENTRY_FRACTION = 1e-8;

template <typename Function>
double time_batch(Function const& run, int const repeats, double& checksum)
{
    auto const start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        checksum += run();
    }
    std::chrono::duration<double> const elapsed =
        std::chrono::steady_clock::now() - start;
    return elapsed.count() / repeats;
}

double percentile(std::vector<double> const& sorted, double const fraction)
{
    return sorted.at(static_cast<std::size_t>((sorted.size() - 1) * fraction));
}

// Warm up both solvers, then alternate their order to reduce timing bias.
// Short point batches are repeated until each sample takes about 20 ms.
template <typename Baseline, typename Candidate>
void compare(
    Baseline const& baseline,
    Candidate const& candidate,
    double const scale,
    std::chrono::steady_clock::time_point const deadline,
    double& checksum)
{
    double const warm =
        time_batch(baseline, 1, checksum) + time_batch(candidate, 1, checksum);
    int const repeats = static_cast<int>(
        std::clamp(BATCH_PAIR_SECONDS / warm, 1.0, MAX_BATCH_REPEATS));
    int const trials = warm < 0.5 ? 7 : 3;
    std::vector<double> baseline_times;
    std::vector<double> candidate_times;
    for (int i = 0; i < trials; ++i) {
        std::chrono::duration<double> const remaining =
            deadline - std::chrono::steady_clock::now();
        if (remaining.count() < 1.5 * repeats * warm) {
            throw std::runtime_error("timing budget exhausted");
        }
        if (i % 2 == 0) {
            baseline_times.push_back(time_batch(baseline, repeats, checksum));
        }
        candidate_times.push_back(time_batch(candidate, repeats, checksum));
        if (i % 2 != 0) {
            baseline_times.push_back(time_batch(baseline, repeats, checksum));
        }
    }
    std::ranges::sort(baseline_times);
    std::ranges::sort(candidate_times);
    double const before = percentile(baseline_times, 0.5);
    double const after = percentile(candidate_times, 0.5);
    std::cout << " base " << before * scale << " candidate " << after * scale
              << " speedup " << before / after << " trials " << trials
              << std::endl;
}

template <typename Kernel>
compton::ComptonResult
evaluate(Kernel const& kernel, Point const& point, bool const derivative)
{
    return derivative
               ? kernel.dsigma_E_dT(point.E, point.E_prime, point.xi, point.T)
               : kernel.sigma_E(point.E, point.E_prime, point.xi, point.T);
}

bool in_asymptotic_regime(Point const& point)
{
    double const tau = point.T * units::k_boltz / units::me_c2;
    auto const p = compton::compute_params<double>(
        point.E / units::me_c2,
        point.E_prime / units::me_c2,
        point.xi,
        tau);
    return tau * std::max(p.alpha_plus, p.alpha_minus) <
           compton::constants::ASYMP_TAU_ALPHA_THRESHOLD;
}

double relative_error(
    compton::ComptonResult const& result,
    compton::ComptonResult const& reference)
{
    if (!std::isfinite(result.value) || !std::isfinite(reference.value) ||
        (result.value == 0.0 && result.estimated_abs_error == 1.0)) {
        throw std::runtime_error("invalid kernel result");
    }
    return std::abs(result.value - reference.value) /
           (std::abs(reference.value) +
            compton::constants::REL_ERROR_TINY_SCALE);
}

void print_errors(std::string_view const name, std::vector<double> errors)
{
    std::ranges::sort(errors);
    std::cout << name << " median " << percentile(errors, 0.5) << " p95 "
              << percentile(errors, 0.95) << " max " << errors.back() << '\n';
}

void point_benchmark(
    bool const derivative,
    std::chrono::steady_clock::time_point const deadline,
    double& checksum)
{
    compton::ComptonKernelSolver const standard;
    compton::ComptonKernelHybridSolver const hybrid;
    compton::ComptonKernelRational const rational;
    compton::ComptonPowerSeries const power_series(false, 1e-10);
    compton::ComptonPowerSeries const power_series_dd(true);
    compton::ComptonPowerSeries const reference(true, 1e-13);
    auto const grid = make_grid();
    std::vector<Point> hot;
    std::vector<Point> power_selected;
    std::vector<double> rational_errors;
    std::vector<double> hybrid_errors;
    std::vector<double> standard_errors;
    std::vector<double> power_series_errors;
    std::vector<double> high_energy_errors;
    for (auto const& point : grid) {
        if (in_asymptotic_regime(point)) {
            continue;
        }
        auto const expected = evaluate(reference, point, derivative);
        auto const dispatched = evaluate(hybrid, point, derivative);
        auto const series = evaluate(power_series, point, derivative);
        auto const matches = [&](compton::ComptonResult const& result) {
            return result.value == dispatched.value &&
                   result.terms_used == dispatched.terms_used &&
                   result.estimated_rel_error == dispatched.estimated_rel_error;
        };
        if (std::max(point.E, point.E_prime) >= units::me_c2) {
            if (!matches(series)) {
                throw std::runtime_error("unexpected high-energy method");
            }
            high_energy_errors.push_back(relative_error(dispatched, expected));
            continue;
        }
        hot.push_back(point);
        auto const direct = evaluate(rational, point, derivative);
        if (matches(series)) {
            power_selected.push_back(point);
        } else if (!matches(direct)) {
            throw std::runtime_error("unexpected hot kernel method");
        }
        rational_errors.push_back(relative_error(direct, expected));
        hybrid_errors.push_back(relative_error(dispatched, expected));
        standard_errors.push_back(
            relative_error(evaluate(standard, point, derivative), expected));
        power_series_errors.push_back(relative_error(series, expected));
    }
    std::cout << (derivative ? "derivative" : "sigma") << " eligible "
              << hot.size() << " power " << power_selected.size()
              << " rational " << hot.size() - power_selected.size()
              << " high_energy_power " << high_energy_errors.size() << '\n';
    print_errors("raw_vs_reference", rational_errors);
    print_errors("solver_vs_reference", hybrid_errors);
    print_errors("standard_vs_reference", standard_errors);
    print_errors("double_vs_reference", power_series_errors);
    print_errors("high_energy_vs_reference", high_energy_errors);

    auto const time_points = [&](std::string_view const label,
                                 std::vector<Point> const& points,
                                 auto const& baseline,
                                 auto const& candidate) {
        auto const sum_values = [&](auto const& kernel) {
            double sum = 0.0;
            for (auto const& point : points) {
                sum += evaluate(kernel, point, derivative).value;
            }
            return sum;
        };
        std::cout << label << " points " << points.size() << " ns";
        compare(
            [&] { return sum_values(baseline); },
            [&] { return sum_values(candidate); },
            1e9 / points.size(),
            deadline,
            checksum);
    };
    time_points("double", hot, power_series, rational);
    time_points("double_double", hot, power_series_dd, rational);
    time_points(
        "selected_rational_vs_power",
        power_selected,
        rational,
        power_series);
    time_points("rational_vs_dispatch", hot, rational, hybrid);
    time_points("hot_dispatch", hot, standard, hybrid);
    time_points("full_dispatch", grid, standard, hybrid);
}

// Sample a wider range of energies and tails, including small derivatives
// that are easy to miss on the structured timing grid.
void check_hot_points(bool const derivative)
{
    compton::ComptonKernelHybridSolver const hybrid;
    compton::ComptonPowerSeries const reference(true, 1e-13);
    std::mt19937 generator(SAMPLE_SEED);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<double> errors;
    int above_target = 0;
    for (int i = 0; i < SAMPLE_COUNT; ++i) {
        double const gamma = std::pow(10.0, 0.3 - 2.7 * uniform(generator));
        double const xi = 2.0 * uniform(generator) - 1.0;
        double const tau = std::pow(10.0, -1.8 * uniform(generator));
        double const offset = (uniform(generator) - 0.5) * 12.0;
        double const cold_line = gamma / (1.0 + gamma * (1.0 - xi));
        double const gamma_p =
            cold_line * std::exp(offset * std::sqrt(2.0 * tau * (1.0 - xi)));
        Point const point{
            gamma * units::me_c2,
            gamma_p * units::me_c2,
            xi,
            tau * units::me_c2 / units::k_boltz};
        if (in_asymptotic_regime(point)) {
            continue;
        }
        auto const expected = evaluate(reference, point, derivative);
        if (std::abs(expected.value) < MIN_REFERENCE_VALUE) {
            continue;
        }
        auto const result = evaluate(hybrid, point, derivative);
        double const error = relative_error(result, expected);
        errors.push_back(error);
        if (error > REL_ERROR_TARGET) {
            ++above_target;
        }
    }
    std::cout << (derivative ? "derivative" : "sigma") << " sampled "
              << errors.size() << " above_target " << above_target << ' ';
    print_errors("solver_vs_reference", errors);
}

void print_matrix_errors(
    std::vector<double> const& candidate,
    std::vector<double> const& reference)
{
    double const peak = std::abs(
        *std::ranges::max_element(reference, {}, [](double const value) {
            return std::abs(value);
        }));
    double norm = 0.0;
    double difference = 0.0;
    double significant = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        double const error = std::abs(reference[i] - candidate[i]);
        if (!std::isfinite(error)) {
            throw std::runtime_error("non-finite matrix");
        }
        norm += std::abs(reference[i]);
        difference += error;
        if (std::abs(reference[i]) > SIGNIFICANT_ENTRY_FRACTION * peak) {
            significant = std::max(significant, error / std::abs(reference[i]));
        }
    }
    std::cout << " L1 " << difference / norm << " significant " << significant;
}

void matrix_benchmark(
    double const kT_kev,
    bool const planck,
    bool const derivative,
    bool const full_order,
    std::chrono::steady_clock::time_point const deadline,
    double& checksum)
{
    std::vector<double> bounds = {0.1, 1.0, 10.0, 100.0, 1000.0};
    for (auto& bound : bounds) {
        bound *= units::kev;
    }
    std::shared_ptr<compton::WeightFunction> weight;
    if (planck) {
        weight = std::make_shared<compton::PlanckWeightFunction>(25.0, bounds);
    } else {
        weight = std::make_shared<compton::UniformWeightFunction>();
    }
    int const order = full_order ? 24 : 8;
    compton::MGIntegrationConfig const config(
        std::nullopt,
        order,
        5.0,
        full_order ? 16 : 8,
        5.0,
        2.0,
        order,
        order,
        8);
    compton::ComptonMultigroupKernel const multigroup(bounds, weight, config);
    compton::ComptonKernelSolver const standard;
    compton::ComptonKernelHybridSolver const hybrid;
    double const T = kT_kev * units::kev_kelvin;
    auto const compute = [&](compton::ComptonKernelSolver const& kernel) {
        return derivative ? multigroup.compute_dsigma_dT_matrix(
                                kernel,
                                4,
                                T,
                                compton::ConstantMultiplier{})
                          : multigroup.compute_sigma_matrix(
                                kernel,
                                4,
                                T,
                                compton::ConstantMultiplier{});
    };
    // Force DD in the power-series regime only. Keep the cold branch
    // and all matrix quadrature nodes unchanged for the comparison.
    compton::ComptonKernelSolver const verify(
        compton::constants::ASYMP_TAU_ALPHA_THRESHOLD,
        0.0);
    auto const reference = compute(verify);
    auto const baseline = compute(standard);
    auto const candidate = compute(hybrid);
    std::cout << (planck ? "Planck" : "uniform")
              << (derivative ? " derivative " : " sigma ") << kT_kev
              << " keV order " << order << " standard_vs_DD";
    print_matrix_errors(baseline, reference);
    std::cout << " hybrid_vs_DD";
    print_matrix_errors(candidate, reference);
    std::cout << " hybrid_vs_standard";
    print_matrix_errors(candidate, baseline);
    std::cout << " ms";
    compare(
        [&] { return compute(standard).front(); },
        [&] { return compute(hybrid).front(); },
        1e3,
        deadline,
        checksum);
}

} // namespace

int main()
{
    auto const deadline = std::chrono::steady_clock::now() + TIMING_BUDGET;
    double checksum = 0.0;
    std::cout << std::setprecision(6);
#ifdef _OPENMP
    int const threads = std::min(4, omp_get_max_threads());
    omp_set_dynamic(0);
    omp_set_num_threads(1);
#endif
    try {
        point_benchmark(false, deadline, checksum);
        point_benchmark(true, deadline, checksum);
        check_hot_points(false);
        check_hot_points(true);
        std::cout << "matrix threads 1\n";
        for (double const kT_kev : {1.0, 25.0, 50.0, 100.0, 200.0}) {
            matrix_benchmark(kT_kev, false, false, false, deadline, checksum);
        }
        matrix_benchmark(100.0, true, false, false, deadline, checksum);
        matrix_benchmark(100.0, true, true, false, deadline, checksum);
        matrix_benchmark(100.0, false, false, true, deadline, checksum);
#ifdef _OPENMP
        if (threads > 1) {
            omp_set_num_threads(threads);
            std::cout << "matrix threads " << threads << '\n';
            matrix_benchmark(100.0, false, false, false, deadline, checksum);
        }
#endif
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "checksum " << checksum << '\n';
}
