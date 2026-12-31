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

The default. It covers all energies and uses the two
[series](../theory/series.md) and the [rational kernel](../theory/rational.md). The
cases are tested in this order:

| Case | Condition | Method |
|---|---|---|
| 1 | $\tau\alpha < 0.035$ | asymptotic series, see below |
| 2 | $\max(\gamma, \gamma') \ge 1$ | power series in double |
| 3 | $\gamma\gamma'a \ge 0.005$ and $y_- \le 2$ | power series in double, if both reported errors are below 3e-10 |
| 4 | everything else | rational kernel |

Case 1 has up to three steps:

1. The asymptotic series in double. It is accepted if the reported relative errors
   of $\Sigma_E$ and of $\partial\Sigma_E/\partial T$ are both below 1e-7.
2. Otherwise both are recomputed in double-double. A value that reports an error of
   0.5 or more becomes `FAILED_RESULT`.
3. If one of the two errors is still 1e-7 or more and $\gamma, \gamma' < 1$, the
   rational kernel is evaluated too. Each value is taken from the method that reports
   the smaller error.

The power series uses `eps_rel` = 1e-10. In case 2 its reported error is returned as
it is, without a repetition in double-double.

For any solver:

- A negative $\Sigma_E$ is set to 0.
- It never throws. Invalid input gives `FAILED_RESULT` for both values.

*Why* (rational kernel report and comments in the source):

- **0.035**: here the two series cost the same. It is not a limit of accuracy (header
  of `ComptonKernelSeriesSolver`; Section 3 of the MACE paper shows the number of
  terms). It was 0.02 before.
- **Step 3 of case 1**: the asymptotic series misses 1e-7 for $\tau\alpha$ between
  about 0.025 and 0.035, and at very small $\gamma\gamma'a/\tau^2$, where even
  double-double cancels too much.
- **$\max(\gamma, \gamma') \ge 1$**: the rational kernel is not valid there. The power
  series needs no double-double at these energies; see the
  [comparison](#why-it-is-the-default).
- **$y_- \le 2$**: the power series is short there and faster than the pole sum. The
  advantage is gone near $y_- = 6$.
- **$\gamma\gamma'a \ge 0.005$**: below this the large terms of $P_+$ and $P_-$
  cancel. Raising the limit from 0.001 to 0.005 raised the share of accepted
  derivatives from 78% to 96%.
- **1e-10 and 3e-10**: the smaller tolerance of the series avoids rejections that
  are caused only by the truncation estimate. The acceptance limit is stricter
  than 1e-7 because the power series underestimates its roundoff.

### Why it is the default

Until commit f61d8d6 the default was the series solver described below, which had the
name `ComptonKernelSolver`. The present default was called `ComptonKernelHybridSolver`.
Only the names changed, not the rules. The performance reports and the MACE paper use
the old names or describe the old default.

The series solver repeats many hot points in double-double, which is slow. The rational
kernel avoids this and is more accurate there. The table compares both at random points
with $\tau\alpha \ge 0.035$ and $0.02 < \tau < 2$. The reference is the power series in
double-double, at points where it reports an error below 1e-10. Values suppressed by more
than $e^{-300}$ were left out (checked for these docs at commit f61d8d6).

| | `ComptonKernelSolver` | `ComptonKernelSeriesSolver` |
|---|---|---|
| **2.0 million points, $\gamma, \gamma' < 0.99$** | | |
| largest error of $\Sigma_E$ | 3.2e-9 | 4.6e-6 |
| $\Sigma_E$ off by more than 1e-7 | 0 | about 3,960 |
| largest error of $\partial\Sigma_E/\partial T$ | 3.2e-6 | 1.6e-5 |
| $\partial\Sigma_E/\partial T$ off by more than 1e-7 | 67 | about 21,700 |
| largest ratio of the error to the reported one, where the derivative is off by more than 1e-7 | 0.07 | 415 |
| **2.4 million points, $\gamma$ or $\gamma' \ge 1$** | | |
| largest error of $\Sigma_E$ | 2.7e-8 | 2.7e-8 |
| $\partial\Sigma_E/\partial T$ off by more than 1e-7 | 13 | 11 |
| largest error of $\partial\Sigma_E/\partial T$ | 3.8e-5 | 2.9e-7 |

Above $m_ec^2$ the 13 points are all next to a zero of the derivative, with
$|T \partial\Sigma_E/\partial T| < 10^{-3} \Sigma_E$. Relative to $\Sigma_E/T$ the error
of 3.8e-5 is only 2e-11. At two of the points the series solver removes the error with
its repetition in double-double. The reported error can be too small there, by a factor
of up to 34.

At hot points below $m_ec^2$ one call takes about half the time of the series solver. In
cold gas and above $m_ec^2$ both take about the same time (checked for these docs). On 16
threads, 32 groups at $kT = 100$ keV took 3.97 s, and 8.35 s with the series solver
(steps report, commit fe7b5c1, Intel Xeon Gold 6534).

## ComptonKernelSeriesSolver

It uses only the two series, and repeats the calculation in double-double when double is
not enough. It is the former default. It serves as a check that does not depend on the
rational kernel, and its thresholds can be changed.

| $\tau\alpha$ | First try | Second try |
|---|---|---|
| below 0.035 | asymptotic series in double | the same in double-double |
| 0.035 or more | power series in double | the same in double-double |

- The first result is accepted if both reported relative errors are below 1e-7.
  Otherwise both values are recomputed.
- In the second try each value is accepted on its own if its reported error is
  below 0.5. Otherwise it becomes `FAILED_RESULT`.

All five numbers are constructor arguments.

*Why 0.5.* Near the threshold the asymptotic series cannot reach 1e-7, in
double-double either. A stricter version, which then tried the other series, was
added in 2240d03 and removed in c311463: it changed group matrices by at most
1e-7 of the row maximum. A switch to the other series also needs protection
against [false convergence](kernel_evaluation.md#power-series) of the power
series.

The MACE paper describes the dispatch of this solver, separately for the value and the
derivative. The code now computes both together, and accepts double only if both
are accurate.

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

**Near the switch.** For $0.025 < \tau\alpha < 0.035$, the asymptotic series gives
derivatives with errors above 1e-7 at about 1% of the points. They reach 2.5e-3 if both
energies are below $m_ec^2$, and are reported
([known_limitations.md](../../known_limitations.md)). The effect on group matrices is
at most about 1e-7 of the row maximum. `ComptonKernelSolver` replaces such values by the
rational kernel if both energies are below $m_ec^2$ and that kernel reports a smaller
error. Above $m_ec^2$, and in `ComptonKernelSeriesSolver` at any energy, they remain.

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
of the domain, and `ComptonKernelSeriesSolver` returns `FAILED_RESULT` (revision notes of
the MACE paper). `ComptonKernelSolver` can still give the value with the rational kernel. For
$E = 0.01$ eV, $E' = E(1 - 10^{-5})$, $1 - \xi = 10^{-8}$ and $kT = 10$ keV it is right to
2e-13 where the series solver fails (checked for these docs).

**Extreme suppression.** If $\sigma_0$ is below about 1e-308, it has lost digits and
the result has a large relative error that is not reported. The values are far too
small to matter in an integral.

**Accuracy in numbers.** The largest relative errors at 8,000 random points, against
50-digit references (steps report, commit fe7b5c1, before the change of the truncation
in 5b0207e):

| | $\Sigma_E$ | $\partial\Sigma_E/\partial T$ |
|---|---|---|
| `ComptonKernelSolver` | 5.6e-8 | 2.8e-7 |
| `ComptonKernelSeriesSolver` | 3.1e-7 | 1.7e-6 |

<!-- documents: src/compton_kernel_solver/compton_kernel_solver.cpp, src/compton_kernel_solver/compton_kernel_solver.hpp, src/compton_kernel_solver/compton_kernel_solver_base.hpp, src/compton_kernel_solver/series_dispatch.hpp, src/compton_kernel_alternatives/compton_kernel_series_solver/compton_kernel_series_solver.cpp, src/compton_kernel_alternatives/compton_kernel_series_solver/compton_kernel_series_solver.hpp, src/compton_kernel_alternatives/compton_kernel_approximate_solver/compton_kernel_approximate_solver.cpp, src/compton_kernel_alternatives/compton_kernel_approximate_solver/compton_kernel_approximate_solver.hpp; at: f61d8d6 -->
