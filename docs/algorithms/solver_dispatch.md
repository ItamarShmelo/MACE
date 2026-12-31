# Choosing the method

No single method is accurate and fast everywhere. The three solvers look at the
point $(\gamma, \gamma', \xi, \tau)$, pick a method, and check the error it reports.
All three can be passed to the [multigroup integration](multigroup_quadrature.md).
The methods are described in [kernel evaluation](kernel_evaluation.md).

The common switch is

$$
\tau\alpha = \tau\max(\alpha_+, \alpha_-)
$$

## ComptonKernelSolver

The default. It covers all energies, and repeats the calculation in
double-double when double is not enough.

| $\tau\alpha$ | First try | Second try |
|---|---|---|
| below 0.035 | asymptotic series in double | the same in double-double |
| 0.035 or more | power series in double | the same in double-double |

- The first result is accepted if the reported relative errors of $\Sigma_E$ and of
  $\partial\Sigma_E/\partial T$ are both below 1e-7. Otherwise both are recomputed.
- In the second try each value is accepted on its own if its reported error is
  below 0.5. Otherwise it becomes `FAILED_RESULT`.
- A negative $\Sigma_E$ is set to 0.
- It never throws. Invalid input gives `FAILED_RESULT` for both values.

All five numbers are constructor arguments.

*Why 0.035.* It is where the two series cost the same, not where one becomes
inaccurate (header of `ComptonKernelSolver`; Section 3 of the MACE paper shows
the number of terms). It was 0.02 before.

*Why 0.5.* Near the threshold the asymptotic series cannot reach 1e-7, in
double-double either. A stricter version, which then tried the other series, was
added in 2240d03 and removed in c311463: it changed group matrices by at most
1e-7 of the row maximum. A switch to the other series also needs protection
against [false convergence](kernel_evaluation.md#power-series) of the power
series.

The MACE paper describes the dispatch separately for the value and the
derivative. The code now computes both together, and accepts double only if both
are accurate.

## ComptonKernelHybridSolver

It replaces the double-double power series by the
[rational kernel](../theory/rational.md), which is much cheaper. The cases are
tested in this order:

| Case | Condition | Method |
|---|---|---|
| 1 | $\tau\alpha < 0.035$ | `ComptonKernelSolver`. If one of the reported errors is 1e-7 or more and $\gamma, \gamma' < 1$, also the rational kernel; for each value keep the result with the smaller reported error |
| 2 | $\max(\gamma, \gamma') \ge 1$ | power series in double |
| 3 | $\gamma\gamma'a \ge 0.005$ and $y_- \le 2$ | power series in double, if both reported errors are below 3e-10 |
| 4 | everything else | rational kernel |

Its power series uses `eps_rel` = 1e-10. In case 2 there is no double-double
repetition, and the reported error is returned as it is.

*Why* (rational kernel report and comments in the source):

- **$y_- \le 2$**: the power series is short there and faster than the pole sum. The
  advantage is gone near $y_- = 6$.
- **$\gamma\gamma'a \ge 0.005$**: below this the large terms of $P_+$ and $P_-$
  cancel. Raising the limit from 0.001 to 0.005 raised the share of accepted
  derivatives from 78% to 96%.
- **1e-10 and 3e-10**: the smaller tolerance of the series avoids rejections that
  are caused only by the truncation estimate. The acceptance limit is stricter
  than 1e-7 because the power series underestimates its roundoff.
- **Case 1**: the asymptotic series misses 1e-7 for $\tau\alpha$ between about 0.025
  and 0.035, and at very small $\gamma\gamma'a/\tau^2$, where even double-double
  cancels too much.

**When to use it.** The report recommends it for low photon energy in hot
plasma, where the standard solver often needs double-double. On 16 threads, 32
groups at $kT = 100$ keV took 3.97 s with the hybrid and 8.35 s with the standard
solver (steps report, commit fe7b5c1, Intel Xeon Gold 6534). In cold plasma both
use the same series.

## ComptonKernelApproximateSolver

It uses the [fifth-order approximation](../theory/approximate.md) wherever that
is good enough for a group matrix with an error of 5% per significant entry.

| Case | Condition | Method |
|---|---|---|
| 1 | $\tau\alpha < 0.035$ and $\tau < 0.02$ | asymptotic series |
| 2 | $\tau \le 0.45$ and $\max(\gamma, \gamma') \le 2.4$ | approximation |
| 3 | otherwise, $\tau\alpha < 0.035$ | asymptotic series |
| 4 | otherwise | power series |

- For $\partial\Sigma_E/\partial T$, case 2 also requires a reported error below 1e-6.
  For $\Sigma_E$ the approximation is accepted whenever its value and its reported
  error are finite, however large the error is.
- The series are accepted in double with a reported error below 5e-3 for $\Sigma_E$ and
  1e-7 for the derivative, and in double-double below 5e-3. $\Sigma_E$ must also not be
  negative. If neither passes, the result is `FAILED_RESULT`.
- $\Sigma_E$ and $\partial\Sigma_E/\partial T$ are dispatched separately, so
  `sigma_E_and_dsigma_E_dT` costs two evaluations.

*Why* (approximate kernel report): 0.45 (230 keV) and 2.4 (1.23 MeV) were found
by moving both limits until the largest error of a significant matrix entry was
just below 5%; it is 4.98%. With 2.5 it was 5.17%. The variable
`asymptotic_is_fastest` gives the reason for case 1. Raising the switch from 0.035 to
0.10 gave errors of 33% in a matrix at 50 keV.

The report states the limit $\tau < 0.02$ of case 1 without a measurement. As far as
the author knows it was set empirically. A parameter study to justify it is planned
([todo.md](../../todo.md)).

Single points can be off by much more than 5%; see
[accuracy](../theory/approximate.md#accuracy).

## Known weak points

**Near the switch.** For $0.025 < \tau\alpha < 0.035$, `ComptonKernelSolver` returns
derivatives with errors above 1e-7 at about 1% of the points. They reach 2.5e-3 if both
energies are below $m_ec^2$, and are reported
([known_limitations.md](../../known_limitations.md)). The effect on group matrices is
at most about 1e-7 of the row maximum. The hybrid solver replaces such values by the
rational kernel if both energies are below $m_ec^2$ and that kernel reports a smaller
error.

**Failing derivative.** In rare cases with $\rho_- \approx 0$ the derivative cannot be
computed, and all three solvers can return `FAILED_RESULT` for it, while $\Sigma_E$ is
right. Every second term of the asymptotic series is then small, and the
[stopping rule](kernel_evaluation.md#asymptotic-series) is never met. In a random scan
this happened at 25 of 114 million points with $0.01 < \tau\alpha < 0.035$, all with
$\tau\alpha > 0.029$ and both energies above $m_ec^2$ (checked for these docs). The power
series gives the derivative there. Details are in
[known_limitations.md](../../known_limitations.md), and a fix is planned in
[todo.md](../../todo.md).

Before commit 5b0207e a few values in this range were wrong without a large reported
error; see [asymptotic series](kernel_evaluation.md#asymptotic-series). In a random
scan of 33 million points with $0.005 < \tau\alpha < 0.035$, compared with the rational
kernel at commit 0820449, no error above 1e-7 was more than 1.4 times the reported one.
Points at which the rational kernel itself reports more than 1e-8, such as those near a
zero of the derivative, and values suppressed by more than $e^{-600}$ were left out
(checked for these docs).

**Very soft photons.** For $\gamma$ below about 1e-6 neither series converges in part
of the domain, and `ComptonKernelSolver` returns `FAILED_RESULT` (revision notes of
the MACE paper). The hybrid solver can still give the value with the rational kernel. For
$E = 0.01$ eV, $E' = E(1 - 10^{-5})$, $1 - \xi = 10^{-8}$ and $kT = 10$ keV it is right to
2e-13 where the standard solver fails (checked for these docs).

**Extreme suppression.** If $\sigma_0$ is below about 1e-308, it has lost digits and
the result has a large relative error that is not reported. The values are far too
small to matter in an integral.

**Accuracy in numbers.** The largest relative errors at 8,000 random points, against
50-digit references (steps report, commit fe7b5c1, before the change of the truncation
in 5b0207e):

| | $\Sigma_E$ | $\partial\Sigma_E/\partial T$ |
|---|---|---|
| `ComptonKernelHybridSolver` | 5.6e-8 | 2.8e-7 |
| `ComptonKernelSolver` | 3.1e-7 | 1.7e-6 |

<!-- documents: src/compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.cpp, src/compton_differential_cross_section/compton_kernel_solver/compton_kernel_solver.hpp, src/compton_differential_cross_section/compton_kernel_hybrid_solver/compton_kernel_hybrid_solver.cpp, src/compton_differential_cross_section/compton_kernel_approximate_solver/compton_kernel_approximate_solver.cpp, src/compton_differential_cross_section/compton_kernel_approximate_solver/compton_kernel_approximate_solver.hpp; at: 0820449 -->
