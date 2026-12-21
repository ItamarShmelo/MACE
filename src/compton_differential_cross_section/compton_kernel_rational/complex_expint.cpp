#include "compton_differential_cross_section/compton_kernel_rational/rational_details.hpp"

#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace compton::rational {
namespace {

// Multipoint Padé approximation to the Stieltjes integral
//   exp(z) E_m(z) = integral exp(-t) t^(m-1) / ((m-1)! (t+z)) dt.
// A Gaussian rule for exp(-t)/(t+4)^24 matches moments at z=4 and
// infinity. Absorb (t+4)^24 into the weights. All orders share the poles.
// Reproduce with benchmarks/generate_rational_references.py --rule.
struct Node {
    double t, weight;
};

constexpr std::array<Node, 24> nodes = {{
    {0.015242734716085997, 0.038587468133564999},
    {0.08086102652713055, 0.085267409471258035},
    {0.20116494267925691, 0.12169626813858732},
    {0.38010197873432994, 0.14361356765976066},
    {0.62347452054839425, 0.14904006771550707},
    {0.93909427343201013, 0.13875190347354527},
    {1.3369392583473698, 0.11631580185533712},
    {1.8293144342000978, 0.087381679144009447},
    {2.4310005102857448, 0.058214466868082813},
    {3.1593782230868679, 0.033884749852771852},
    {4.0345262091668914, 0.016914067168315707},
    {5.0793104661487138, 0.0070827889407937853},
    {6.3195122075982981, 0.0024262041520462809},
    {7.7840774429333743, 0.00066080012236695935},
    {9.5056159012377357, 0.0001385919096996922},
    {11.521335660416396, 2.1584304148142471e-05},
    {13.874695358547058, 2.3928449633351399e-06},
    {16.618243310122903, 1.7946464131409733e-07},
    {19.818524159118276, 8.540508156229401e-09},
    {23.564914237850665, 2.3669538179457849e-10},
    {27.9868447980258, 3.3762780391629936e-12},
    {33.291941258969679, 2.0358585785818723e-14},
    {39.869755381143719, 3.6019076972042474e-17},
    {48.706573860958443, 7.5729686815929442e-21},
}};

constexpr int max_order = 17;

constexpr auto weights = [] {
    std::array<std::array<double, nodes.size()>, max_order> table{};
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        table[0][i] = nodes[i].weight;
        for (int m = 1; m < max_order; ++m) {
            table[m][i] = table[m - 1][i] * nodes[i].t / m;
        }
    }
    return table;
}();

// Near the logarithmic singularity expand E_1, then recur upwards.
// This branch has |z| < 3, so recurrence errors grow only modestly.
Complex small_expint(int const m, Complex const z)
{
    Complex term = z;
    Complex sum = term;
    for (int k = 1; k <= 40; ++k) {
        double const next = k + 1;
        term *= -z * (k / (next * next));
        sum += term;
        if (std::norm(term) < 1e-32 * std::norm(sum)) {
            break;
        }
    }
    Complex value = std::exp(z) * (sum - std::numbers::egamma - std::log(z));
    for (int k = 1; k < m; ++k) {
        value = (1.0 - z * value) / static_cast<double>(k);
    }
    return value;
}

} // namespace

Complex scaled_expint(int const m, Complex const z)
{
    if (m < 1 || m > max_order || !(z.real() > 0.0) ||
        !std::isfinite(z.real()) || !std::isfinite(z.imag())) {
        throw std::invalid_argument(
            "scaled expint requires 1 <= m <= 17 and finite Re(z) > 0");
    }
    double const magnitude2 = std::norm(z);
    if (z.real() < 1.0 && magnitude2 < 9.0) {
        return small_expint(m, z);
    }
    if (magnitude2 >= 128.0 * 128.0) {
        // The same continued fraction as real ehat, evaluated backwards.
        // Six levels suffice at |z| >= 128 for m <= 17, and this form
        // avoids the squared denominators of the partial fractions.
        Complex tail{};
        for (int j = 6; j >= 1; --j) {
            tail = static_cast<double>((m + j - 1) * j) /
                   (z + static_cast<double>(m + 2 * j) - tail);
        }
        return 1.0 / (z + static_cast<double>(m) - tail);
    }
    auto const& row = weights[m - 1];
    double real = 0.0;
    double imag = 0.0;
    double const y2 = z.imag() * z.imag();
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        double const x = z.real() + nodes[i].t;
        double const factor = row[i] / (x * x + y2);
        real += x * factor;
        imag += factor;
    }
    return {real, -z.imag() * imag};
}

} // namespace compton::rational
