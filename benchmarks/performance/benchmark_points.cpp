/**
 * @file benchmark_points.cpp
 * @brief Point-kernel harness for the performance study.
 *
 * Uses only the public API, so the same source builds against the frozen
 * baseline tree and against the working tree (see CMakeLists.txt here).
 *
 * Point files are raw float64 records of five values (E, E', xi, T, op),
 * where op = 0 for sigma_E, 1 for dsigma_E_dT and -1 for "both".
 *
 *   gen      --set grid|hot|wide --out F
 *            grid: benchmarks/point_grid.hpp (3,024 points)
 *            hot:  the 100k-point sampler of benchmark_rational.cpp
 *            wide: 100k points from 5 eV to 511 keV, E from 1e-3 to 1e3 kT
 *   record   --case C --solver hybrid|standard --stride N --out F
 *            every N-th kernel call of a matrix computation (serial)
 *   time     --in F --solver S [--op sigma|dsigma|recorded] [--reps R]
 *            ns per call, median of R passes over the file
 *   eval     --in F --solver S --out F2 [--threads N]
 *            S in hybrid, standard, dd_power, dd_asym, quad256, rational;
 *            writes 8 doubles per point: value, abs_err, rel_err, terms
 *            for sigma_E then dsigma_E_dT (NaN value on exception)
 *   trace    --case C --solver S --threads N --out F
 *            which thread evaluated which bin, and when: CSV rows
 *            g, gp, angle, E, thread, start [s], end [s], one per E node
 *   classify --in F --out F2
 *            dispatch branch of both solvers for both operations
 *            (int32 x4 per point: hybrid sigma, hybrid dsigma,
 *             standard sigma, standard dsigma), see Branch below
 */

#include "compton_differential_cross_section/compton_kernel_asymptotic_series/compton_kernel_asymptotic_series.hpp"
#include "compton_differential_cross_section/compton_kernel_hybrid_solver/compton_kernel_hybrid_solver.hpp"
#include "compton_differential_cross_section/compton_kernel_power_series/compton_kernel_power_series.hpp"
#include "compton_differential_cross_section/compton_kernel_quadrature/compton_kernel_quadrature.hpp"
#include "compton_differential_cross_section/compton_kernel_rational/compton_kernel_rational.hpp"
#include "compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.hpp"
#include "compton_multigroup/compton_multigroup_deterministic/compton_multigroup_deterministic.hpp"
#include "compton_multigroup/weight_function.hpp"
#include "point_grid.hpp"
#include "utilities/units.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using compton::ComptonKernelSolver;
using compton::ComptonResult;

struct Record {
    double E;
    double E_prime;
    double xi;
    double T;
    double op;
};

// ---------------------------------------------------------------- arguments

std::map<std::string, std::string> parse_args(int argc, char** argv)
{
    std::map<std::string, std::string> args;
    for (int i = 2; i < argc; ++i) {
        std::string key = argv[i];
        if (key.rfind("--", 0) != 0 || i + 1 >= argc) {
            throw std::invalid_argument("bad argument " + key);
        }
        args[key.substr(2)] = argv[++i];
    }
    return args;
}

std::string
get(std::map<std::string, std::string> const& args,
    std::string const& key,
    std::optional<std::string> const& fallback = std::nullopt)
{
    auto const it = args.find(key);
    if (it != args.end()) {
        return it->second;
    }
    if (fallback) {
        return *fallback;
    }
    throw std::invalid_argument("missing --" + key);
}

// ---------------------------------------------------------------- file I/O

void write_records(std::string const& path, std::vector<Record> const& records)
{
    std::ofstream out(path, std::ios::binary);
    out.write(
        reinterpret_cast<char const*>(records.data()),
        static_cast<std::streamsize>(records.size() * sizeof(Record)));
}

std::vector<Record> read_records(std::string const& path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    auto const bytes = static_cast<std::size_t>(in.tellg());
    std::vector<Record> records(bytes / sizeof(Record));
    in.seekg(0);
    in.read(
        reinterpret_cast<char*>(records.data()),
        static_cast<std::streamsize>(records.size() * sizeof(Record)));
    return records;
}

template <typename T>
void write_array(std::string const& path, std::vector<T> const& values)
{
    std::ofstream out(path, std::ios::binary);
    out.write(
        reinterpret_cast<char const*>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(T)));
}

// ---------------------------------------------------------------- solvers

/// Forwards to an inner solver and keeps every stride-th call.
class RecordingSolver : public ComptonKernelSolver {
  public:
    RecordingSolver(ComptonKernelSolver const& inner, std::uint64_t stride)
        : inner_(inner),
          stride_(stride)
    {}

    ComptonResult sigma_E(
        double const E,
        double const E_prime,
        double const xi,
        double const T) const override
    {
        keep(E, E_prime, xi, T, 0);
        return inner_.sigma_E(E, E_prime, xi, T);
    }

    ComptonResult dsigma_E_dT(
        double const E,
        double const E_prime,
        double const xi,
        double const T) const override
    {
        keep(E, E_prime, xi, T, 1);
        return inner_.dsigma_E_dT(E, E_prime, xi, T);
    }

    std::vector<Record> const& records() const { return records_; }
    std::array<std::uint64_t, 2> const& counts() const { return counts_; }

  private:
    void keep(
        double const E,
        double const E_prime,
        double const xi,
        double const T,
        int const op) const
    {
        if (counts_[0] + counts_[1] == next_) {
            records_.push_back({E, E_prime, xi, T, static_cast<double>(op)});
            next_ += stride_;
        }
        ++counts_[op];
    }

    ComptonKernelSolver const& inner_;
    std::uint64_t stride_;
    mutable std::uint64_t next_ = 0;
    mutable std::array<std::uint64_t, 2> counts_{};
    mutable std::vector<Record> records_;
};

/// A stretch of consecutive kernel calls of one thread at one E node of a bin.
struct Segment {
    int g;
    int gp;
    int angle;
    double E;
    double start;
    double end;
};

/// Records on which thread and when each bin is evaluated.
class TracingSolver : public ComptonKernelSolver {
  public:
    TracingSolver(
        ComptonKernelSolver const& inner,
        std::vector<double> const& edges,
        int const angle_bins,
        int const threads)
        : inner_(inner),
          edges_(edges),
          angle_bins_(angle_bins),
          segments_(threads)
    {}

    ComptonResult sigma_E(
        double const E,
        double const E_prime,
        double const xi,
        double const T) const override
    {
        double const start = now();
        ComptonResult const result = inner_.sigma_E(E, E_prime, xi, T);
        keep(E, E_prime, xi, start);
        return result;
    }

    ComptonResult dsigma_E_dT(
        double const E,
        double const E_prime,
        double const xi,
        double const T) const override
    {
        double const start = now();
        ComptonResult const result = inner_.dsigma_E_dT(E, E_prime, xi, T);
        keep(E, E_prime, xi, start);
        return result;
    }

    double now() const
    {
        std::chrono::duration<double> const elapsed =
            std::chrono::steady_clock::now() - origin_;
        return elapsed.count();
    }

    std::vector<std::vector<Segment>> const& segments() const
    {
        return segments_;
    }

  private:
    int group(double const E) const
    {
        auto const upper = std::upper_bound(edges_.begin(), edges_.end(), E);
        return static_cast<int>(upper - edges_.begin()) - 1;
    }

    void keep(
        double const E,
        double const E_prime,
        double const xi,
        double const start) const
    {
#ifdef _OPENMP
        int const thread = omp_get_thread_num();
#else
        int const thread = 0;
#endif
        auto& own = segments_[thread];
        int const gp = group(E_prime);
        int const angle = static_cast<int>((xi + 1.0) / 2.0 * angle_bins_);
        if (own.empty() || own.back().E != E || own.back().gp != gp ||
            own.back().angle != angle) {
            own.push_back({group(E), gp, angle, E, start, start});
        }
        own.back().end = now();
    }

    ComptonKernelSolver const& inner_;
    std::vector<double> edges_;
    int angle_bins_;
    std::chrono::steady_clock::time_point origin_ =
        std::chrono::steady_clock::now();
    mutable std::vector<std::vector<Segment>> segments_;
};

/// Hides the dynamic type so that calls stay virtual, as from the driver.
[[gnu::noinline]] ComptonKernelSolver const&
opaque(ComptonKernelSolver const& solver)
{
    asm volatile("" : : "r"(&solver) : "memory");
    return solver;
}

/// Uniform interface over the solvers and the reference methods.
struct Evaluator {
    std::unique_ptr<ComptonKernelSolver> solver;
    std::unique_ptr<compton::ComptonPowerSeries> dd_power;
    std::unique_ptr<compton::ComptonKernelAsymptoticSeries> dd_asym;
    std::unique_ptr<compton::ComptonKernelQuadrature> quad;
    std::unique_ptr<compton::ComptonKernelRational> rational;

    explicit Evaluator(std::string const& name)
    {
        if (name == "hybrid") {
            solver = std::make_unique<compton::ComptonKernelHybridSolver>();
        } else if (name == "standard") {
            solver = std::make_unique<ComptonKernelSolver>();
        } else if (name == "dd_power") {
            dd_power =
                std::make_unique<compton::ComptonPowerSeries>(true, 1e-13);
        } else if (name == "dd_asym") {
            dd_asym = std::make_unique<compton::ComptonKernelAsymptoticSeries>(
                true,
                1e-13);
        } else if (name == "quad256") {
            quad = std::make_unique<compton::ComptonKernelQuadrature>(256);
        } else if (name == "rational") {
            rational = std::make_unique<compton::ComptonKernelRational>();
        } else {
            throw std::invalid_argument("unknown solver " + name);
        }
    }

    ComptonResult evaluate(Record const& r, bool const derivative) const
    {
        if (solver) {
            return derivative ? solver->dsigma_E_dT(r.E, r.E_prime, r.xi, r.T)
                              : solver->sigma_E(r.E, r.E_prime, r.xi, r.T);
        }
        if (dd_power) {
            return derivative ? dd_power->dsigma_E_dT(r.E, r.E_prime, r.xi, r.T)
                              : dd_power->sigma_E(r.E, r.E_prime, r.xi, r.T);
        }
        if (dd_asym) {
            return derivative ? dd_asym->dsigma_E_dT(r.E, r.E_prime, r.xi, r.T)
                              : dd_asym->sigma_E(r.E, r.E_prime, r.xi, r.T);
        }
        if (rational) {
            return derivative ? rational->dsigma_E_dT(r.E, r.E_prime, r.xi, r.T)
                              : rational->sigma_E(r.E, r.E_prime, r.xi, r.T);
        }
        return derivative ? quad->dsigma_E_dT(r.E, r.E_prime, r.xi, r.T)
                          : quad->sigma_E(r.E, r.E_prime, r.xi, r.T);
    }
};

// ---------------------------------------------------------------- matrix cases

struct MatrixCase {
    std::vector<double> edges;
    std::shared_ptr<compton::WeightFunction const> weight;
    compton::MGIntegrationConfig config;
    int angle_bins;
    double T;
    bool full_derivative;
};

compton::MGIntegrationConfig m1_config(bool const full_order)
{
    int const order = full_order ? 24 : 8;
    return compton::MGIntegrationConfig(
        std::nullopt,
        order,
        5.0,
        full_order ? 16 : 8,
        5.0,
        2.0,
        order,
        order,
        8);
}

/// Mirrors benchmarks/performance/bench_matrix.py.
MatrixCase make_case(std::string const& name)
{
    auto const last = name.rfind('_');
    double const kT = std::stod(name.substr(last + 1));
    double const T = kT * units::kev_kelvin;
    if (name.rfind("m1_", 0) == 0) {
        std::vector<double> edges = {0.1, 1.0, 10.0, 100.0, 1000.0};
        for (auto& e : edges) {
            e *= units::kev;
        }
        auto const uniform = std::make_shared<compton::UniformWeightFunction>();
        if (name.rfind("m1_uniform_", 0) == 0) {
            return {edges, uniform, m1_config(false), 4, T, false};
        }
        if (name.rfind("m1_full_", 0) == 0) {
            return {edges, uniform, m1_config(true), 4, T, false};
        }
        auto const planck =
            std::make_shared<compton::PlanckWeightFunction>(25.0, edges);
        if (name.rfind("m1_planck_dT_", 0) == 0) {
            return {edges, planck, m1_config(false), 4, T, true};
        }
        if (name.rfind("m1_planck_", 0) == 0) {
            return {edges, planck, m1_config(false), 4, T, false};
        }
    }
    if (name.rfind("m2g", 0) == 0) {
        int const groups = std::stoi(name.substr(3, name.find('_') - 3));
        std::vector<double> edges(groups + 1);
        for (int i = 0; i <= groups; ++i) {
            // np.geomspace(0.1, 1000, groups + 1)
            edges[i] = 0.1 * std::pow(1e4, static_cast<double>(i) / groups) *
                       units::kev;
        }
        auto const planck =
            std::make_shared<compton::PlanckWeightFunction>(25.0, edges);
        bool const derivative = name.find("_dT_") != std::string::npos;
        return {
            edges,
            planck,
            compton::MGIntegrationConfig(),
            8,
            T,
            derivative};
    }
    throw std::invalid_argument("unknown case " + name);
}

// ---------------------------------------------------------------- point sets

std::vector<Record> make_hot_points()
{
    // Same draws as check_hot_points() in benchmarks/benchmark_rational.cpp.
    std::mt19937 generator(23034);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<Record> points;
    for (int i = 0; i < 100000; ++i) {
        double const gamma = std::pow(10.0, 0.3 - 2.7 * uniform(generator));
        double const xi = 2.0 * uniform(generator) - 1.0;
        double const tau = std::pow(10.0, -1.8 * uniform(generator));
        double const offset = (uniform(generator) - 0.5) * 12.0;
        double const cold_line = gamma / (1.0 + gamma * (1.0 - xi));
        double const gamma_p =
            cold_line * std::exp(offset * std::sqrt(2.0 * tau * (1.0 - xi)));
        points.push_back(
            {gamma * units::me_c2,
             gamma_p * units::me_c2,
             xi,
             tau * units::me_c2 / units::k_boltz,
             -1.0});
    }
    return points;
}

std::vector<Record> make_wide_points()
{
    // Cold to hot: tau from 1e-5 to 1, gamma from 1e-3 to 1e3 tau (<= 2).
    std::mt19937 generator(4242);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<Record> points;
    while (points.size() < 100000) {
        double const tau = std::pow(10.0, -5.0 * uniform(generator));
        double const gamma =
            tau * std::pow(10.0, 6.0 * uniform(generator) - 3.0);
        double const xi =
            std::clamp(2.0 * uniform(generator) - 1.0, -0.999999, 0.999999);
        double const offset = (uniform(generator) - 0.5) * 12.0;
        if (gamma > 2.0) {
            continue;
        }
        double const cold_line = gamma / (1.0 + gamma * (1.0 - xi));
        double const gamma_p =
            cold_line * std::exp(offset * std::sqrt(2.0 * tau * (1.0 - xi)));
        points.push_back(
            {gamma * units::me_c2,
             gamma_p * units::me_c2,
             xi,
             tau * units::me_c2 / units::k_boltz,
             -1.0});
    }
    return points;
}

// ---------------------------------------------------------------- classify

/// Dispatch branches (see compton_kernel_hybrid_solver.cpp,
/// compton_kernel_solver.cpp).
namespace branch {
enum Branch : std::int32_t {
    asym_double = 0,       ///< A1: double asymptotic accepted
    asym_dd = 1,           ///< A2: double-double asymptotic
    power_high_energy = 2, ///< hybrid case 2: max(gamma, gamma') >= 1
    power_short = 3,       ///< hybrid case 3: short double power series
    rational_rejected = 4, ///< hybrid case 4 after a rejected power series
    rational_direct = 5,   ///< hybrid case 4, power series not tried
    power_double = 6,      ///< standard P1
    power_dd = 7,          ///< standard P2
    failed = 9,
};
} // namespace branch

bool same(ComptonResult const& a, ComptonResult const& b)
{
    return (a.value == b.value ||
            (std::isnan(a.value) && std::isnan(b.value))) &&
           a.terms_used == b.terms_used &&
           a.estimated_rel_error == b.estimated_rel_error;
}

struct Classifier {
    compton::ComptonKernelHybridSolver hybrid;
    ComptonKernelSolver standard;
    compton::ComptonKernelAsymptoticSeries asym{false};
    compton::ComptonKernelAsymptoticSeries asym_dd{true};
    compton::ComptonPowerSeries power{false};
    compton::ComptonPowerSeries power_dd{true, 1e-8, 4, 500};
    compton::ComptonPowerSeries power_hybrid{false, 1e-10};
    compton::ComptonKernelRational rational;

    template <typename Kernel>
    static std::optional<ComptonResult>
    run(Kernel const& kernel, Record const& r, bool const derivative)
    {
        try {
            return derivative ? kernel.dsigma_E_dT(r.E, r.E_prime, r.xi, r.T)
                              : kernel.sigma_E(r.E, r.E_prime, r.xi, r.T);
        } catch (std::exception const&) {
            return std::nullopt;
        }
    }

    /// Identify the branch by matching the solver result bit for bit.
    std::int32_t hybrid_branch(Record const& r, bool const derivative) const
    {
        auto const result = run(hybrid, r, derivative);
        if (!result ||
            (result->value == 0.0 && result->estimated_abs_error == 1.0)) {
            return branch::failed;
        }
        auto const matches = [&](std::optional<ComptonResult> const& other) {
            return other && same(*other, *result);
        };
        double const tau = r.T * units::k_boltz / units::me_c2;
        auto const p = compton::compute_params<double>(
            r.E / units::me_c2,
            r.E_prime / units::me_c2,
            r.xi,
            tau);
        if (tau * std::max(p.alpha_plus, p.alpha_minus) <
            compton::constants::ASYMP_TAU_ALPHA_THRESHOLD) {
            return matches(run(asym, r, derivative)) ? branch::asym_double
                                                     : branch::asym_dd;
        }
        if (std::max(r.E, r.E_prime) >= units::me_c2) {
            return branch::power_high_energy;
        }
        if (matches(run(power_hybrid, r, derivative))) {
            return branch::power_short;
        }
        // Was the power series attempted?  Mirror prefer_power_series().
        double const gamma_gamma_p =
            (r.E / units::me_c2) * (r.E_prime / units::me_c2);
        bool const tried = gamma_gamma_p * p.a >= 0.005 &&
                           1.0 / p.alpha_minus <= p.rho_minus + 2.0 * tau * 2.0;
        return tried ? branch::rational_rejected : branch::rational_direct;
    }

    std::int32_t standard_branch(Record const& r, bool const derivative) const
    {
        auto const result = run(standard, r, derivative);
        if (!result ||
            (result->value == 0.0 && result->estimated_abs_error == 1.0)) {
            return branch::failed;
        }
        auto const matches = [&](std::optional<ComptonResult> const& other) {
            return other && same(*other, *result);
        };
        double const tau = r.T * units::k_boltz / units::me_c2;
        auto const p = compton::compute_params<double>(
            r.E / units::me_c2,
            r.E_prime / units::me_c2,
            r.xi,
            tau);
        if (tau * std::max(p.alpha_plus, p.alpha_minus) <
            compton::constants::ASYMP_TAU_ALPHA_THRESHOLD) {
            return matches(run(asym, r, derivative)) ? branch::asym_double
                                                     : branch::asym_dd;
        }
        return matches(run(power, r, derivative)) ? branch::power_double
                                                  : branch::power_dd;
    }
};

// ---------------------------------------------------------------- commands

int cmd_gen(std::map<std::string, std::string> const& args)
{
    std::string const set = get(args, "set");
    std::vector<Record> points;
    if (set == "grid") {
        for (auto const& p : make_grid()) {
            points.push_back({p.E, p.E_prime, p.xi, p.T, -1.0});
        }
    } else if (set == "hot") {
        points = make_hot_points();
    } else if (set == "wide") {
        points = make_wide_points();
    } else {
        throw std::invalid_argument("unknown set " + set);
    }
    write_records(get(args, "out"), points);
    std::cout << set << " points " << points.size() << '\n';
    return 0;
}

int cmd_record(std::map<std::string, std::string> const& args)
{
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    std::string const name = get(args, "case");
    Evaluator const inner(get(args, "solver"));
    auto const stride =
        static_cast<std::uint64_t>(std::stoull(get(args, "stride", "1")));
    RecordingSolver const recorder(*inner.solver, stride);
    MatrixCase const c = make_case(name);
    compton::ComptonMultigroupKernel const mg(c.edges, c.weight, c.config);
    compton::ConstantMultiplier const one;
    auto const start = std::chrono::steady_clock::now();
    auto const matrix =
        c.full_derivative
            ? mg.compute_dsigma_dT_matrix(recorder, c.angle_bins, c.T, one)
            : mg.compute_sigma_matrix(recorder, c.angle_bins, c.T, one);
    std::chrono::duration<double> const elapsed =
        std::chrono::steady_clock::now() - start;
    write_records(get(args, "out"), recorder.records());
    std::cout << name << " calls_sigma " << recorder.counts()[0]
              << " calls_dsigma " << recorder.counts()[1] << " kept "
              << recorder.records().size() << " seconds " << elapsed.count()
              << " entries " << matrix.size() << '\n';
    return 0;
}

int cmd_time(std::map<std::string, std::string> const& args)
{
    auto const points = read_records(get(args, "in"));
    Evaluator const evaluator(get(args, "solver"));
    std::string const op = get(args, "op", "recorded");
    int const reps = std::stoi(get(args, "reps", "5"));
    std::vector<char> derivative(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        derivative[i] =
            op == "dsigma" || (op == "recorded" && points[i].op == 1.0);
    }
    double checksum = 0.0;
    std::vector<double> times;
    for (int rep = 0; rep <= reps; ++rep) {
        auto const start = std::chrono::steady_clock::now();
        if (evaluator.solver) {
            ComptonKernelSolver const& solver = opaque(*evaluator.solver);
            for (std::size_t i = 0; i < points.size(); ++i) {
                Record const& r = points[i];
                checksum +=
                    derivative[i]
                        ? solver.dsigma_E_dT(r.E, r.E_prime, r.xi, r.T).value
                        : solver.sigma_E(r.E, r.E_prime, r.xi, r.T).value;
            }
        } else {
            for (std::size_t i = 0; i < points.size(); ++i) {
                try {
                    checksum +=
                        evaluator.evaluate(points[i], derivative[i]).value;
                } catch (std::exception const&) {
                }
            }
        }
        std::chrono::duration<double> const elapsed =
            std::chrono::steady_clock::now() - start;
        if (rep > 0) { // rep 0 warms up
            times.push_back(elapsed.count() * 1e9 / points.size());
        }
    }
    std::ranges::sort(times);
    std::cout << "points " << points.size() << " ns_per_call_median "
              << times[times.size() / 2] << " min " << times.front() << " max "
              << times.back() << " checksum " << checksum << '\n';
    return 0;
}

int cmd_eval(std::map<std::string, std::string> const& args)
{
    auto const points = read_records(get(args, "in"));
    Evaluator const evaluator(get(args, "solver"));
    int const threads = std::stoi(get(args, "threads", "1"));
    std::vector<double> out(points.size() * 8);
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (int d = 0; d < 2; ++d) {
            double* slot = &out[i * 8 + 4 * d];
            try {
                ComptonResult const r = evaluator.evaluate(points[i], d == 1);
                slot[0] = r.value;
                slot[1] = r.estimated_abs_error;
                slot[2] = r.estimated_rel_error;
                slot[3] = r.terms_used;
            } catch (std::exception const&) {
                slot[0] = std::numeric_limits<double>::quiet_NaN();
                slot[1] = slot[2] = slot[3] = -1.0;
            }
        }
    }
    write_array(get(args, "out"), out);
    std::cout << "evaluated " << points.size() << '\n';
    return 0;
}

int cmd_trace(std::map<std::string, std::string> const& args)
{
    int const threads = std::stoi(get(args, "threads", "1"));
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    Evaluator const inner(get(args, "solver"));
    MatrixCase const c = make_case(get(args, "case"));
    compton::ComptonMultigroupKernel const mg(c.edges, c.weight, c.config);
    compton::ConstantMultiplier const one;
    auto const run = [&](ComptonKernelSolver const& solver) {
        return c.full_derivative
                   ? mg.compute_dsigma_dT_matrix(solver, c.angle_bins, c.T, one)
                   : mg.compute_sigma_matrix(solver, c.angle_bins, c.T, one);
    };
    run(*inner.solver); // warm-up
    TracingSolver const tracer(*inner.solver, c.edges, c.angle_bins, threads);
    run(tracer);
    double const wall = tracer.now();
    std::ofstream out(get(args, "out"));
    out.precision(9);
    out << "g,gp,angle,E,thread,start,end\n";
    for (int thread = 0; thread < threads; ++thread) {
        for (Segment const& s : tracer.segments()[thread]) {
            out << s.g << ',' << s.gp << ',' << s.angle << ',' << s.E << ','
                << thread << ',' << s.start << ',' << s.end << '\n';
        }
    }
    std::cout << "wall " << wall << '\n';
    return 0;
}

int cmd_classify(std::map<std::string, std::string> const& args)
{
    auto const points = read_records(get(args, "in"));
    int const threads = std::stoi(get(args, "threads", "1"));
    Classifier const classifier;
    std::vector<std::int32_t> out(points.size() * 4);
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
    for (std::size_t i = 0; i < points.size(); ++i) {
        out[i * 4 + 0] = classifier.hybrid_branch(points[i], false);
        out[i * 4 + 1] = classifier.hybrid_branch(points[i], true);
        out[i * 4 + 2] = classifier.standard_branch(points[i], false);
        out[i * 4 + 3] = classifier.standard_branch(points[i], true);
    }
    write_array(get(args, "out"), out);
    std::cout << "classified " << points.size() << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: compton_points "
                     "gen|record|time|eval|trace|classify ...\n";
        return 2;
    }
    try {
        std::string const command = argv[1];
        auto const args = parse_args(argc, argv);
        if (command == "gen") {
            return cmd_gen(args);
        }
        if (command == "record") {
            return cmd_record(args);
        }
        if (command == "time") {
            return cmd_time(args);
        }
        if (command == "eval") {
            return cmd_eval(args);
        }
        if (command == "trace") {
            return cmd_trace(args);
        }
        if (command == "classify") {
            return cmd_classify(args);
        }
        std::cerr << "unknown command " << command << '\n';
        return 2;
    } catch (std::exception const& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
