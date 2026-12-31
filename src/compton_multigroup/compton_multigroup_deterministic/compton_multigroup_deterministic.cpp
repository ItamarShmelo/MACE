#include "compton_multigroup/compton_multigroup_deterministic/compton_multigroup_deterministic.hpp"
#include "compton_common/compton_common.hpp"
#include "compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.hpp"
#include "compton_multigroup/weight_function.hpp"
#include "utilities/compute_logger.hpp"
#include "utilities/gauss_legendre.hpp"
#include "utilities/units.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <format>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace compton {

namespace constants {
static constexpr double XI_UPPER_EPS = 1e-10;
static constexpr double DOUBLE_PEAK_RATIO_THRESHOLD = 10.0;
static constexpr int TASKS_PER_GROUP_PAIR = 64;
static constexpr double WEIGHT_CUT_KT = 25.0;
static constexpr double NEGLIGIBLE_WEIGHT = 1e-8;
} // namespace constants

// ── MGIntegrationConfig ─────────────────────────────────────────────────

MGIntegrationConfig::MGIntegrationConfig(
    std::optional<double> const cutoff_ratio,
    std::optional<int> const xi_order,
    double const xi_peak_k,
    std::optional<int> const xi_tail_order,
    double const ep_k_cut,
    double const ep_k_in,
    std::optional<int> const ep_edge_order,
    std::optional<int> const ep_interior_order,
    std::optional<int> const e_panel_order,
    double const log_e_panel_ratio,
    double const e_boundary_k)
    : xi_order(xi_order),
      xi_tail_order(xi_tail_order),
      cutoff_ratio(cutoff_ratio),
      xi_peak_k(xi_peak_k),
      ep_k_cut(ep_k_cut),
      ep_k_in(ep_k_in),
      ep_edge_order(ep_edge_order),
      ep_interior_order(ep_interior_order),
      e_panel_order(e_panel_order),
      log_e_panel_ratio(log_e_panel_ratio),
      e_boundary_k(e_boundary_k)
{
    if (cutoff_ratio.has_value() && !(cutoff_ratio.value() > 0.0)) {
        throw std::invalid_argument(
            "cutoff_ratio must be > 0 when provided; use nullopt to disable");
    }
    if (xi_order.has_value() && xi_order.value() < 1) {
        throw std::invalid_argument("xi_order must be >= 1");
    }
    if (xi_tail_order.has_value() && xi_tail_order.value() < 1) {
        throw std::invalid_argument("xi_tail_order must be >= 1");
    }
    if (!(xi_peak_k > 0.0)) {
        throw std::invalid_argument("xi_peak_k must be > 0");
    }
    if (!(ep_k_cut > 0.0)) {
        throw std::invalid_argument("ep_k_cut must be > 0");
    }
    if (!(ep_k_in >= 0.0)) {
        throw std::invalid_argument("ep_k_in must be >= 0");
    }
    if (!(ep_k_cut > ep_k_in)) {
        throw std::invalid_argument(
            "ep_k_cut must be > ep_k_in "
            "(semantic constraint: the edge region must be narrower than the "
            "retained interval)");
    }
    if (ep_edge_order.has_value() && ep_edge_order.value() < 1) {
        throw std::invalid_argument("ep_edge_order must be >= 1");
    }
    if (ep_interior_order.has_value() && ep_interior_order.value() < 1) {
        throw std::invalid_argument("ep_interior_order must be >= 1");
    }
    if (e_panel_order.has_value() && e_panel_order.value() < 1) {
        throw std::invalid_argument("e_panel_order must be >= 1");
    }
    if (!(log_e_panel_ratio > 1.0)) {
        throw std::invalid_argument("log_e_panel_ratio must be > 1.0");
    }
    if (!(e_boundary_k > 0.0)) {
        throw std::invalid_argument("e_boundary_k must be > 0");
    }
}

ComptonMultigroupKernel::ComptonMultigroupKernel(
    std::vector<double> const& energy_group_boundaries,
    std::shared_ptr<WeightFunction const> weight_function,
    MGIntegrationConfig const& config)
    : group_boundaries_(energy_group_boundaries),
      weight_func_(std::move(weight_function)),
      xi_rule_(compute_gauss_legendre(config.effective_xi_order())),
      xi_tail_rule_(compute_gauss_legendre(config.effective_xi_tail_order())),
      ep_edge_rule_(compute_gauss_legendre(config.effective_ep_edge_order())),
      ep_interior_rule_(
          compute_gauss_legendre(config.effective_ep_interior_order())),
      ep_elastic_core_rule_(compute_gauss_legendre(8)),
      e_panel_rule_(compute_gauss_legendre(config.effective_e_panel_order())),
      xi_peak_k_(config.xi_peak_k),
      ep_k_cut_(config.ep_k_cut),
      ep_k_in_(config.ep_k_in),
      group_cutoff_ratio_(config.cutoff_ratio),
      log_e_panel_ratio_(config.log_e_panel_ratio),
      e_boundary_k_(config.e_boundary_k)
{
    if (energy_group_boundaries.size() < 2) {
        throw std::invalid_argument("need at least 2 boundaries (1 group)");
    }

    for (auto const& boundary : energy_group_boundaries) {
        if (!(boundary > 0.0) || !std::isfinite(boundary)) {
            throw std::invalid_argument(
                "all boundaries must be finite and > 0");
        }
    }

    for (std::size_t i = 0; i + 1 < energy_group_boundaries.size(); ++i) {
        if (energy_group_boundaries[i] >= energy_group_boundaries[i + 1]) {
            throw std::invalid_argument(
                "boundaries must be strictly increasing");
        }
    }
}

namespace {

/// Maximum over ξ in [xi_lo, xi_hi] of
///
///     E'_pk(ξ) + k δE'(ξ),
///
/// the highest E' within k thermal widths of the ridge. E'_pk is the cold
/// Compton energy and δE' the thermal width. In general this is larger than
///
///     max(E'_pk(xi_lo) + k δE'(xi_lo), E'_pk(xi_hi) + k δE'(xi_hi)),
///
/// because in the most forward bin the maximum can lie between the two edges.
///
/// Near ξ = 1 the sum is E (1 - γ(1-ξ) + k sqrt(2τ(1-ξ))), which is largest at
/// 1-ξ = k²τ / (2γ²). If that angle is outside the bin, the nearest edge is
/// used.
double max_peak_plus_k_widths(
    double const E,
    double const xi_lo,
    double const xi_hi,
    double const T,
    double const k)
{
    double const gamma = E / units::me_c2;
    double const tau = T * units::k_boltz / units::me_c2;
    double const xi_max = 1.0 - k * k * tau / (2.0 * gamma * gamma);
    double const xi = std::clamp(xi_max, xi_lo, xi_hi);
    return E / (1.0 + gamma * (1.0 - xi)) + k * ridge_thermal_width(E, xi, T);
}

} // anonymous namespace

template <typename F>
KernelValues ComptonMultigroupKernel::integrate_Ep_ridge(
    F const& f,
    double const E,
    double const Ep_lo,
    double const Ep_hi,
    double const xi_lo,
    double const xi_hi,
    double const T) const
{
    auto const rb = compute_ridge_bounds(E, xi_lo, xi_hi, T);

    double const keep_lo =
        std::max(Ep_lo, rb.cold_lo - ep_k_cut_ * rb.sigma_lo);
    double const keep_hi =
        std::min(Ep_hi, max_peak_plus_k_widths(E, xi_lo, xi_hi, T, ep_k_cut_));

    // ── Double-peak path: isolate the narrow elastic endpoint feature ────
    //
    // When sigma_lo >> sigma_hi the xi-integrated E' integrand has two
    // features at very different scales: a broad thermally-broadened
    // Compton ridge (width ~ sigma_lo) and a narrow near-forward elastic
    // endpoint feature (width ~ sigma_hi) centred at cold_hi ~ E.
    // The standard 3-region scheme collapses to a single GL panel that
    // cannot resolve the meV-scale elastic feature.  Split into 4 regions:
    //   left-tail | broad-left | elastic-core | broad-right | right-tail
    if (rb.sigma_lo / rb.sigma_hi > constants::DOUBLE_PEAK_RATIO_THRESHOLD) {
        double const ec_lo =
            std::max(keep_lo, rb.cold_hi - ep_k_cut_ * rb.sigma_hi);
        double const ec_hi =
            std::min(keep_hi, rb.cold_hi + ep_k_cut_ * rb.sigma_hi);

        if (ec_hi > ec_lo && ec_hi > Ep_lo && ec_lo < Ep_hi) {
            KernelValues dp_result;

            if (keep_lo > Ep_lo) {
                assert(Ep_lo > 0.0);
                dp_result +=
                    rlog_legendre_integrate(f, ep_edge_rule_, Ep_lo, keep_lo);
            }

            if (ec_lo > keep_lo) {
                dp_result +=
                    legendre_integrate(f, ep_edge_rule_, keep_lo, ec_lo);
            }

            dp_result +=
                legendre_integrate(f, ep_elastic_core_rule_, ec_lo, ec_hi);

            if (keep_hi > ec_hi) {
                dp_result +=
                    legendre_integrate(f, ep_interior_rule_, ec_hi, keep_hi);
            }

            if (Ep_hi > keep_hi) {
                assert(keep_hi > 0.0);
                if (Ep_hi / keep_hi > 2.0) {
                    dp_result += log_legendre_integrate(
                        f,
                        ep_edge_rule_,
                        keep_hi,
                        Ep_hi);
                } else {
                    dp_result +=
                        legendre_integrate(f, ep_edge_rule_, keep_hi, Ep_hi);
                }
            }

            return dp_result;
        }
    }

    // Ridge entirely outside [Ep_lo, Ep_hi]: integrate the full group range.
    if (keep_lo >= keep_hi) {
        assert(Ep_lo > 0.0);
        if (Ep_hi <= rb.cold_lo) {
            return rlog_legendre_integrate(f, ep_edge_rule_, Ep_lo, Ep_hi);
        }
        if (Ep_hi / Ep_lo > 2.0) {
            return log_legendre_integrate(f, ep_edge_rule_, Ep_lo, Ep_hi);
        }
        return legendre_integrate(f, ep_edge_rule_, Ep_lo, Ep_hi);
    }

    KernelValues result;

    if (keep_lo > Ep_lo) {
        assert(Ep_lo > 0.0);
        result += rlog_legendre_integrate(f, ep_edge_rule_, Ep_lo, keep_lo);
    }

    double const edge_lo = rb.cold_lo + ep_k_in_ * rb.sigma_lo;
    double const edge_hi = rb.cold_hi - ep_k_in_ * rb.sigma_hi;

    if (edge_lo >= edge_hi) {
        result += legendre_integrate(f, ep_interior_rule_, keep_lo, keep_hi);
    } else {
        double const left_hi = std::min(keep_hi, edge_lo);
        double const mid_lo = std::max(keep_lo, edge_lo);
        double const mid_hi = std::min(keep_hi, edge_hi);
        double const right_lo = std::max(keep_lo, edge_hi);

        if (left_hi > keep_lo) {
            result += legendre_integrate(f, ep_edge_rule_, keep_lo, left_hi);
        }
        if (mid_hi > mid_lo) {
            result += legendre_integrate(f, ep_interior_rule_, mid_lo, mid_hi);
        }
        if (keep_hi > right_lo) {
            result += legendre_integrate(f, ep_edge_rule_, right_lo, keep_hi);
        }
    }

    if (Ep_hi > keep_hi) {
        assert(keep_hi > 0.0);
        if (Ep_hi / keep_hi > 2.0) {
            result += log_legendre_integrate(f, ep_edge_rule_, keep_hi, Ep_hi);
        } else {
            result += legendre_integrate(f, ep_edge_rule_, keep_hi, Ep_hi);
        }
    }

    return result;
}

KernelValues ComptonMultigroupKernel::integrate_xi_bin(
    ComptonKernelSolver const& kernel,
    double const E,
    double const Ep,
    double const xi_lo,
    double const xi_hi,
    double const T,
    KernelMultiplier const& multiplier) const
{
    double const tau = T * units::k_boltz / units::me_c2;

    auto f = [&](double const xi) {
        KernelResults const point =
            kernel.sigma_E_and_dsigma_E_dT(E, Ep, xi, T);
        return multiplier(E, Ep, xi) * KernelValues{
                                           .sigma = point.sigma.value,
                                           .dsigma_dT = point.dsigma_dT.value};
    };

    double const gamma = E / units::me_c2;
    double const gamma_p = Ep / units::me_c2;
    double const abs_dg = std::abs(gamma - gamma_p);

    double const peak_distance_from_one = abs_dg / (gamma * gamma_p);
    double const sigma_xi =
        std::sqrt(tau * abs_dg * (2.0 + abs_dg)) / (gamma * gamma_p);

    bool const endpoint_localized = endpoint_localized_xi(gamma, gamma_p, tau);

    if (endpoint_localized) {
        double const span = xi_hi - xi_lo;
        double const eps = span * 1e-14;
        return rlog_legendre_integrate(
            [&](double const s) { return f(xi_lo + s); },
            xi_rule_,
            eps,
            span);
    }

    double const xi_pk = 1.0 - peak_distance_from_one;
    double const half_w = xi_peak_k_ * sigma_xi;
    double const bin_span = xi_hi - xi_lo;

    double const peak_lo = xi_pk - half_w;
    double const peak_hi = xi_pk + half_w;

    if (peak_hi <= xi_lo) {
        return legendre_integrate(f, xi_rule_, xi_lo, xi_hi);
    }

    if (peak_lo >= xi_hi) {
        return legendre_integrate(f, xi_rule_, xi_lo, xi_hi);
    }

    double const core_lo = std::max(xi_lo, peak_lo);
    double const core_hi = std::min(xi_hi, peak_hi);

    KernelValues result;

    if (core_lo > xi_lo) {
        double const span = core_lo - xi_lo;
        if (span > 1e-14 * bin_span) {
            result += legendre_integrate(f, xi_tail_rule_, xi_lo, core_lo);
        }
    }

    if (core_hi > core_lo) {
        result += legendre_integrate(f, xi_rule_, core_lo, core_hi);
    }

    if (core_hi < xi_hi) {
        double const span = xi_hi - core_hi;
        if (span > 1e-14 * bin_span) {
            result += legendre_integrate(f, xi_tail_rule_, core_hi, xi_hi);
        }
    }

    return result;
}

KernelValues ComptonMultigroupKernel::integrate_Ep_xi_bin(
    ComptonKernelSolver const& kernel,
    double const E,
    double const Ep_lo,
    double const Ep_hi,
    double const xi_lo,
    double const xi_hi,
    double const T,
    KernelMultiplier const& multiplier) const
{
    auto ep_integrand = [&](double const Ep) {
        return integrate_xi_bin(kernel, E, Ep, xi_lo, xi_hi, T, multiplier);
    };

    return integrate_Ep_ridge(ep_integrand, E, Ep_lo, Ep_hi, xi_lo, xi_hi, T);
}

double ComptonMultigroupKernel::E_upper_limit(int const g, double const T) const
{
    double const E_lo = group_boundaries_[g];
    double const E_hi = group_boundaries_[g + 1];
    double const E_cut = E_lo + constants::WEIGHT_CUT_KT * units::k_boltz * T;

    if (E_cut < E_hi &&
        weight_func_->weight(E_cut, T) <
            constants::NEGLIGIBLE_WEIGHT * weight_func_->weight(E_lo, T)) {
        return E_cut;
    }
    return E_hi;
}

template <typename F>
KernelValues
ComptonMultigroupKernel::integrate_E(F const& f, int const g, double const T)
    const
{
    double const E_lo = group_boundaries_[g];
    double const E_hi = E_upper_limit(g, T);

    auto integrate_sub = [&](double const a, double const b) -> KernelValues {
        if (!(b > a)) {
            return {};
        }
        if (b / a <= log_e_panel_ratio_) {
            return legendre_integrate(f, e_panel_rule_, a, b);
        }
        if (weight_func_->weight(a, T) >= weight_func_->weight(b, T)) {
            return log_legendre_integrate(f, e_panel_rule_, a, b);
        }
        return rlog_legendre_integrate(f, e_panel_rule_, a, b);
    };

    // The panels are added in separate statements because
    // integrate_E_from_node_values() relies on their order, and the operands
    // of a + b may be evaluated in any order.
    auto integrate_middle = [&](double const a,
                                double const b) -> KernelValues {
        auto const Epk = weight_func_->peak_energy(T);
        if (Epk && *Epk > a && *Epk < b) {
            KernelValues result = integrate_sub(a, *Epk);
            result += integrate_sub(*Epk, b);
            return result;
        }
        return integrate_sub(a, b);
    };

    double const sigma_lo = ridge_thermal_width(E_lo, -1.0, T);
    double const sigma_hi = ridge_thermal_width(E_hi, -1.0, T);
    double const bl_lo = E_lo + e_boundary_k_ * sigma_lo;
    double const bl_hi = E_hi - e_boundary_k_ * sigma_hi;

    if (bl_lo < bl_hi) {
        KernelValues result = integrate_sub(E_lo, bl_lo);
        result += integrate_middle(bl_lo, bl_hi);
        result += integrate_sub(bl_hi, E_hi);
        return result;
    }
    return integrate_middle(E_lo, E_hi);
}

std::vector<double>
ComptonMultigroupKernel::determine_E_nodes(int const g, double const T) const
{
    std::vector<double> E_nodes;
    integrate_E(
        [&](double const E) {
            E_nodes.push_back(E);
            return KernelValues{};
        },
        g,
        T);
    return E_nodes;
}

ComptonMultigroupKernel::WeightedENodes
ComptonMultigroupKernel::weighted_E_nodes(int const g, double const T) const
{
    double const E_lo = group_boundaries_[g];
    double const E_hi = group_boundaries_[g + 1];
    double const denom = weight_func_->compute_denominator(E_lo, E_hi, T);
    double const d_log_denom_dT =
        weight_func_->d_denominator_dT(E_lo, E_hi, T) / denom;

    WeightedENodes nodes;
    nodes.E = determine_E_nodes(g, T);
    nodes.inv_denom = 1.0 / denom;
    for (double const E : nodes.E) {
        double const w = weight_func_->weight(E, T);
        nodes.weight.push_back(w);
        nodes.weight_derivative.push_back(
            w * (weight_func_->d_log_weight_dT(E, T) - d_log_denom_dT));
    }
    return nodes;
}

KernelValues ComptonMultigroupKernel::integrate_E_from_node_values(
    std::span<KernelValues const> const node_values,
    int const g,
    double const T) const
{
    std::size_t next = 0;
    return integrate_E([&](double) { return node_values[next++]; }, g, T);
}

// One flat loop over (angle bin, E node): with GCC's runtime, a thread that
// waits at the end of a taskloop only runs tasks of that loop, so a further
// level of nesting would leave threads idle.
// TASKS_PER_GROUP_PAIR: if more than 64 tasks per thread would be waiting,
// GCC's runtime runs the whole taskloop on the calling thread.  A thread is in
// one taskloop at a time, so 64 tasks per loop always stay within that limit.
// default(shared): otherwise GCC makes the reference `multiplier` firstprivate,
// copying it as the abstract KernelMultiplier.
std::vector<KernelValues> ComptonMultigroupKernel::integrate_kernel_at_E_nodes(
    ComptonKernelSolver const& kernel,
    std::vector<double> const& E_nodes,
    int const gp,
    int const num_angle_bins,
    double const T,
    KernelMultiplier const& multiplier) const
{
    double const dxi = 2.0 / static_cast<double>(num_angle_bins);
    std::size_t const num_nodes = E_nodes.size();

    std::vector<KernelValues> node_values(num_angle_bins * num_nodes);
#pragma omp taskloop num_tasks(constants::TASKS_PER_GROUP_PAIR)                \
    collapse(2) default(shared)
    for (int a = 0; a < num_angle_bins; ++a) {
        for (std::size_t i = 0; i < num_nodes; ++i) {
            double const xi_lo = -1.0 + a * dxi;
            double const xi_hi =
                std::min(-1.0 + (a + 1) * dxi, 1.0 - constants::XI_UPPER_EPS);
            node_values[a * num_nodes + i] = integrate_Ep_xi_bin(
                kernel,
                E_nodes[i],
                group_boundaries_[gp],
                group_boundaries_[gp + 1],
                xi_lo,
                xi_hi,
                T,
                multiplier);
        }
    }
    return node_values;
}

double ComptonMultigroupKernel::compute_group_pair(
    ComptonKernelSolver const& kernel,
    int const g,
    int const gp,
    WeightedENodes const& E_nodes,
    double const T,
    KernelMultiplier const& multiplier,
    std::span<double> const sigma_bins,
    std::span<double> const dsigma_dT_bins) const
{
    std::vector<KernelValues> const kernel_values = integrate_kernel_at_E_nodes(
        kernel,
        E_nodes.E,
        gp,
        static_cast<int>(sigma_bins.size()),
        T,
        multiplier);

    std::size_t const num_nodes = E_nodes.E.size();
    std::vector<KernelValues> integrand(num_nodes);
    double magnitude = 0.0;
    for (std::size_t a = 0; a < sigma_bins.size(); ++a) {
        for (std::size_t i = 0; i < num_nodes; ++i) {
            KernelValues const& K = kernel_values[a * num_nodes + i];
            double const w = E_nodes.weight[i];
            double const dw_dT = E_nodes.weight_derivative[i];
            integrand[i] = {
                .sigma = w * K.sigma,
                .dsigma_dT = w * K.dsigma_dT + dw_dT * K.sigma};
        }
        KernelValues const numerator =
            integrate_E_from_node_values(integrand, g, T);
        sigma_bins[a] =
            2.0 * std::numbers::pi * numerator.sigma * E_nodes.inv_denom;
        dsigma_dT_bins[a] =
            2.0 * std::numbers::pi * numerator.dsigma_dT * E_nodes.inv_denom;
        magnitude += std::abs(sigma_bins[a]);
    }
    return magnitude;
}

std::vector<KernelValues> ComptonMultigroupKernel::compute_xi_integral(
    ComptonKernelSolver const& kernel,
    double const E,
    double const Ep,
    int const num_xi_bins,
    double const T,
    KernelMultiplier const& multiplier) const
{
    if (num_xi_bins < 1) {
        throw std::invalid_argument("num_xi_bins must be >= 1");
    }
    if (!(E > 0.0) || !std::isfinite(E)) {
        throw std::invalid_argument("E must be finite and > 0");
    }
    if (!(Ep > 0.0) || !std::isfinite(Ep)) {
        throw std::invalid_argument("Ep must be finite and > 0");
    }
    if (!(T > 0.0) || !std::isfinite(T)) {
        throw std::invalid_argument("T must be finite and > 0");
    }

    double const dxi = 2.0 / static_cast<double>(num_xi_bins);

    std::vector<KernelValues> result(num_xi_bins);
    for (int a = 0; a < num_xi_bins; ++a) {
        double const xi_lo = -1.0 + a * dxi;
        double const xi_hi =
            std::min(-1.0 + (a + 1) * dxi, 1.0 - constants::XI_UPPER_EPS);
        result[a] =
            integrate_xi_bin(kernel, E, Ep, xi_lo, xi_hi, T, multiplier);
    }
    return result;
}

std::vector<KernelValues> ComptonMultigroupKernel::compute_Ep_xi_integral(
    ComptonKernelSolver const& kernel,
    double const E,
    double const Ep_lo,
    double const Ep_hi,
    int const num_xi_bins,
    double const T,
    KernelMultiplier const& multiplier) const
{
    if (num_xi_bins < 1) {
        throw std::invalid_argument("num_xi_bins must be >= 1");
    }
    if (!(E > 0.0) || !std::isfinite(E)) {
        throw std::invalid_argument("E must be finite and > 0");
    }
    if (!(Ep_lo > 0.0) || !std::isfinite(Ep_lo)) {
        throw std::invalid_argument("Ep_lo must be finite and > 0");
    }
    if (!(Ep_hi > 0.0) || !std::isfinite(Ep_hi)) {
        throw std::invalid_argument("Ep_hi must be finite and > 0");
    }
    if (Ep_lo >= Ep_hi) {
        throw std::invalid_argument("Ep_lo must be < Ep_hi");
    }
    if (!(T > 0.0) || !std::isfinite(T)) {
        throw std::invalid_argument("T must be finite and > 0");
    }

    double const dxi = 2.0 / static_cast<double>(num_xi_bins);

    std::vector<KernelValues> result(num_xi_bins);
    for (int a = 0; a < num_xi_bins; ++a) {
        double const xi_lo = -1.0 + a * dxi;
        double const xi_hi =
            std::min(-1.0 + (a + 1) * dxi, 1.0 - constants::XI_UPPER_EPS);
        result[a] = integrate_Ep_xi_bin(
            kernel,
            E,
            Ep_lo,
            Ep_hi,
            xi_lo,
            xi_hi,
            T,
            multiplier);
    }
    return result;
}

// ── Core 3D integration ─────────────────────────────────────────────────
//
// Assembles the σ and dσ/dT matrices, each G × G × num_angle_bins.
//
// For each incoming group g the method:
//
//   1. Precomputes the weight w(E,T), its normalisation D(g) = ∫ w(E,T) dE
//      over the group, and D · d(w/D)/dT at the E nodes.
//
//   2. Iterates over target groups gp using outward-from-peak traversal:
//          - Identify gp_peak: the target group whose energy range
//            contains the geometric-mean energy of group g.
//          - Evaluate gp_peak first; its angle-summed σ is the
//            reference "peak_sum".
//          - When cutoff_ratio is set, expand rightward
//            (gp_peak+1, gp_peak+2, …) until the angle-summed σ
//            drops below cutoff_ratio × peak_sum, then leftward similarly.
//            Unevaluated groups are left at zero in both matrices.
//          - When cutoff_ratio is nullopt, all target groups are evaluated.
//
//      This exploits the physical locality of Compton scattering:
//      most of the scattered energy stays near the incoming energy,
//      so distant target groups contribute negligibly.
//
//   3. Each selected group pair is evaluated by compute_group_pair().
//
// OpenMP: threads take one incoming group g at a time.  Its E nodes are tasks
// (see integrate_kernel_at_E_nodes()), which threads that find no further g
// run at the end of the loop.  The gp traversal stays serial within g because
// each cutoff test needs the previous gp.  The loop over g is not a taskloop:
// with more than 64 groups per thread, GCC's runtime would run it on a single
// thread.
//
// E' uses fixed-order GL via integrate_Ep_ridge (no adaptive refinement).
// Convergence is controlled by ep_edge_order and ep_interior_order.

MultigroupMatrices ComptonMultigroupKernel::compute_sigma_and_dsigma_dT(
    ComptonKernelSolver const& kernel,
    int const num_angle_bins,
    double const T,
    KernelMultiplier const& multiplier) const
{
    if (num_angle_bins < 1) {
        throw std::invalid_argument("num_angle_bins must be >= 1");
    }
    if (!(T > 0.0) || !std::isfinite(T)) {
        throw std::invalid_argument("T must be finite and > 0");
    }

    int const G = num_groups();

    // Output buffers: flat row-major [g][gp][angle_bin], initialised to zero.
    // Unevaluated entries (skipped by the cutoff) remain at zero.
    std::size_t const size = static_cast<std::size_t>(G) * G * num_angle_bins;
    MultigroupMatrices result{
        .sigma = std::vector<double>(size, 0.0),
        .dsigma_dT = std::vector<double>(size, 0.0)};

    ComputeLogger logger(
        "deterministic",
        std::format(
            "G={}, angle_bins={}, T={:.4g} keV",
            G,
            num_angle_bins,
            T / units::kev_kelvin));

// --- Main loop over incoming groups g ---
#pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < G; ++g) {
        // The same for every target group and angle bin.
        WeightedENodes const E_nodes = weighted_E_nodes(g, T);

        // Fills the angle bins of (g, gp) and returns the summed magnitude
        // of σ.
        auto const compute_target_group = [&](int const gp) {
            std::size_t const first_bin =
                (static_cast<std::size_t>(g) * G + gp) * num_angle_bins;
            return compute_group_pair(
                kernel,
                g,
                gp,
                E_nodes,
                T,
                multiplier,
                std::span(result.sigma).subspan(first_bin, num_angle_bins),
                std::span(result.dsigma_dT).subspan(first_bin, num_angle_bins));
        };

        // --- Outward-from-peak target-group traversal ---
        int const gp_peak = g;

        double const peak_sum = compute_target_group(gp_peak);

        if (group_cutoff_ratio_.has_value()) {
            double const cutoff = group_cutoff_ratio_.value() * peak_sum;

            // Expand rightward (higher E' groups) until below cutoff.
            for (int gp = gp_peak + 1; gp < G; ++gp) {
                if (compute_target_group(gp) < cutoff) {
                    break;
                }
            }
            // Expand leftward (lower E' groups) until below cutoff.
            for (int gp = gp_peak - 1; gp >= 0; --gp) {
                if (compute_target_group(gp) < cutoff) {
                    break;
                }
            }
        } else {
            for (int gp = gp_peak + 1; gp < G; ++gp) {
                compute_target_group(gp);
            }
            for (int gp = gp_peak - 1; gp >= 0; --gp) {
                compute_target_group(gp);
            }
        }
    }

    logger.done();

    return result;
}

} // namespace compton
