#include "compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.hpp"
#include "compton_differential_cross_section/compton_kernel_rational_solver/compton_kernel_rational_solver.hpp"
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

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;
using Values = std::vector<double>;

auto const deadline = Clock::now() + std::chrono::minutes(4);
double checksum = 0.0;

template <typename Function>
double time_batch(Function const& run, int const repeats)
{
    auto const start = Clock::now();
    for (int i = 0; i < repeats; ++i) {
        checksum += run();
    }
    return Seconds(Clock::now() - start).count() / repeats;
}

double percentile(Values const& sorted, double const fraction)
{
    return sorted.at(static_cast<std::size_t>((sorted.size() - 1) * fraction));
}

// Warm up both solvers, then alternate their order to reduce timing bias.
// Short point batches are repeated until each sample takes about 20 ms.
template <typename Baseline, typename Candidate>
void compare(
    Baseline const& base,
    Candidate const& candidate,
    double const scale)
{
    double const warm = time_batch(base, 1) + time_batch(candidate, 1);
    int const repeats = static_cast<int>(std::clamp(0.04 / warm, 1.0, 128.0));
    int const trials = warm < 0.5 ? 7 : 3;
    Values old_times, new_times;
    for (int i = 0; i < trials; ++i) {
        if (Seconds(deadline - Clock::now()).count() < 1.5 * repeats * warm) {
            throw std::runtime_error("timing budget exhausted");
        }
        if (i % 2 == 0) {
            old_times.push_back(time_batch(base, repeats));
        }
        new_times.push_back(time_batch(candidate, repeats));
        if (i % 2 != 0) {
            old_times.push_back(time_batch(base, repeats));
        }
    }
    std::ranges::sort(old_times);
    std::ranges::sort(new_times);
    double const before = percentile(old_times, 0.5);
    double const after = percentile(new_times, 0.5);
    std::cout << " base " << before * scale << " candidate " << after * scale
              << " speedup " << before / after << " trials " << trials
              << std::endl;
}

template <typename Kernel>
compton::ComptonResult
evaluate(Kernel const& k, Point const& p, bool derivative)
{
    return derivative ? k.dsigma_E_dT(p.E, p.E_prime, p.xi, p.T)
                      : k.sigma_E(p.E, p.E_prime, p.xi, p.T);
}

bool asymptotic(Point const& point)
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
           (std::abs(reference.value) + 1e-300);
}

void errors(std::string_view name, Values differences)
{
    std::ranges::sort(differences);
    std::cout << name << " median " << percentile(differences, 0.5) << " p95 "
              << percentile(differences, 0.95) << " max " << differences.back()
              << '\n';
}

void point_benchmark(bool const derivative)
{
    compton::ComptonKernelSolver const standard;
    compton::ComptonKernelRationalSolver const solver;
    compton::ComptonKernelRational const raw;
    compton::ComptonPowerSeries const power(false, 1e-10), dd(true),
        reference(true, 1e-13);
    auto const grid = make_grid();
    std::vector<Point> hot, selected_power;
    Values raw_errors, solver_errors, standard_errors, double_errors,
        high_energy_errors;
    for (auto const& p : grid) {
        if (asymptotic(p)) {
            continue;
        }
        auto const ref = evaluate(reference, p, derivative);
        auto const dispatched = evaluate(solver, p, derivative);
        auto const series = evaluate(power, p, derivative);
        auto matches = [&](compton::ComptonResult const& r) {
            return r.value == dispatched.value &&
                   r.terms_used == dispatched.terms_used &&
                   r.estimated_rel_error == dispatched.estimated_rel_error;
        };
        if (std::max(p.E, p.E_prime) >= units::me_c2) {
            if (!matches(series)) {
                throw std::runtime_error("unexpected high-energy method");
            }
            high_energy_errors.push_back(relative_error(dispatched, ref));
            continue;
        }
        hot.push_back(p);
        auto const direct = evaluate(raw, p, derivative);
        if (matches(series)) {
            selected_power.push_back(p);
        } else if (!matches(direct)) {
            throw std::runtime_error("unexpected hot kernel method");
        }
        raw_errors.push_back(relative_error(direct, ref));
        solver_errors.push_back(relative_error(dispatched, ref));
        standard_errors.push_back(
            relative_error(evaluate(standard, p, derivative), ref));
        double_errors.push_back(relative_error(series, ref));
    }
    std::cout << (derivative ? "derivative" : "sigma") << " eligible "
              << hot.size() << " power " << selected_power.size()
              << " rational " << hot.size() - selected_power.size()
              << " high_energy_power " << high_energy_errors.size() << '\n';
    errors("raw_vs_reference", raw_errors);
    errors("solver_vs_reference", solver_errors);
    errors("standard_vs_reference", standard_errors);
    errors("double_vs_reference", double_errors);
    errors("high_energy_vs_reference", high_energy_errors);

    auto time_points = [&](std::string_view label,
                           auto const& points,
                           auto const& base,
                           auto const& candidate) {
        auto run = [&](auto const& kernel) {
            double sum = 0.0;
            for (auto const& p : points) {
                sum += evaluate(kernel, p, derivative).value;
            }
            return sum;
        };
        std::cout << label << " points " << points.size() << " ns";
        compare(
            [&] { return run(base); },
            [&] { return run(candidate); },
            1e9 / points.size());
    };
    time_points("double", hot, power, raw);
    time_points("double_double", hot, dd, raw);
    time_points("selected_rational_vs_power", selected_power, raw, power);
    time_points("rational_vs_dispatch", hot, raw, solver);
    time_points("hot_dispatch", hot, standard, solver);
    time_points("full_dispatch", grid, standard, solver);
}

// Sample a wider range of energies and tails, including small derivatives
// that are easy to miss on the structured timing grid.
void check_hot_points(bool const derivative)
{
    compton::ComptonKernelRationalSolver const solver;
    compton::ComptonPowerSeries const reference(true, 1e-13);
    std::mt19937 generator(23034);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    Values differences;
    int above_target = 0;
    for (int i = 0; i < 100000; ++i) {
        double const gamma = std::pow(10.0, 0.3 - 2.7 * uniform(generator));
        double const xi = 2.0 * uniform(generator) - 1.0;
        double const tau = std::pow(10.0, -1.8 * uniform(generator));
        double const offset = (uniform(generator) - 0.5) * 12.0;
        double const line = gamma / (1.0 + gamma * (1.0 - xi));
        double const gamma_p =
            line * std::exp(offset * std::sqrt(2.0 * tau * (1.0 - xi)));
        Point const p{
            gamma * units::me_c2,
            gamma_p * units::me_c2,
            xi,
            tau * units::me_c2 / units::k_boltz};
        if (asymptotic(p)) {
            continue;
        }
        auto const ref = evaluate(reference, p, derivative);
        if (std::abs(ref.value) < 1e-280) {
            continue;
        }
        auto const result = evaluate(solver, p, derivative);
        double const error = relative_error(result, ref);
        differences.push_back(error);
        if (error > 1e-7) {
            ++above_target;
        }
    }
    std::cout << (derivative ? "derivative" : "sigma") << " sampled "
              << differences.size() << " above_target " << above_target << ' ';
    errors("solver_vs_reference", differences);
}

void matrix_errors(Values const& candidate, Values const& ref)
{
    double const peak =
        std::abs(*std::ranges::max_element(ref, {}, [](double v) {
            return std::abs(v);
        }));
    double norm = 0.0, difference = 0.0, significant = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        double const error = std::abs(ref[i] - candidate[i]);
        if (!std::isfinite(error)) {
            throw std::runtime_error("non-finite matrix");
        }
        norm += std::abs(ref[i]);
        difference += error;
        if (std::abs(ref[i]) > 1e-8 * peak) {
            significant = std::max(significant, error / std::abs(ref[i]));
        }
    }
    std::cout << " L1 " << difference / norm << " significant " << significant;
}

void matrix_benchmark(
    double const kT,
    bool const planck,
    bool const derivative,
    bool const full_order)
{
    Values bounds = {0.1, 1.0, 10.0, 100.0, 1000.0};
    for (auto& value : bounds) {
        value *= units::kev;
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
    compton::ComptonMultigroupKernel const mg(bounds, weight, config);
    compton::ComptonKernelSolver const standard;
    compton::ComptonKernelRationalSolver const solver;
    double const T = kT * units::kev_kelvin;
    auto compute = [&](compton::ComptonKernelSolver const& kernel) {
        return derivative ? mg.compute_dsigma_dT_matrix(
                                kernel,
                                4,
                                T,
                                compton::ConstantMultiplier{})
                          : mg.compute_sigma_matrix(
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
    auto const candidate = compute(solver);
    std::cout << (planck ? "Planck" : "uniform")
              << (derivative ? " derivative " : " sigma ") << kT
              << " keV order " << order << " standard_vs_DD";
    matrix_errors(baseline, reference);
    std::cout << " rational_vs_DD";
    matrix_errors(candidate, reference);
    std::cout << " rational_vs_standard";
    matrix_errors(candidate, baseline);
    std::cout << " ms";
    compare(
        [&] { return compute(standard).front(); },
        [&] { return compute(solver).front(); },
        1e3);
}

} // namespace

int main()
{
    std::cout << std::setprecision(6);
#ifdef _OPENMP
    int const threads = std::min(4, omp_get_max_threads());
    omp_set_dynamic(0);
    omp_set_num_threads(1);
#endif
    try {
        point_benchmark(false);
        point_benchmark(true);
        check_hot_points(false);
        check_hot_points(true);
        std::cout << "matrix threads 1\n";
        for (double const kT : {1.0, 25.0, 50.0, 100.0, 200.0}) {
            matrix_benchmark(kT, false, false, false);
        }
        matrix_benchmark(100.0, true, false, false);
        matrix_benchmark(100.0, true, true, false);
        matrix_benchmark(100.0, false, false, true);
#ifdef _OPENMP
        if (threads > 1) {
            omp_set_num_threads(threads);
            std::cout << "matrix threads " << threads << '\n';
            matrix_benchmark(100.0, false, false, false);
        }
#endif
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "checksum " << checksum << '\n';
}
