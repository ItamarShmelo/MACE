# Evaluating the kernel

This page describes how each method computes $\Sigma_E$ and
$\partial\Sigma_E/\partial T$, when it stops, and what error it reports. The
equations are on the theory pages. How a solver chooses between the methods is
described in [solver dispatch](solver_dispatch.md).

Every evaluation returns a `ComptonResult` with the value, an absolute and a
relative error estimate, and the number of terms. The estimates are heuristic.
They are not bounds. A value that could not be computed has the value 0 and both
errors equal to 1 (`FAILED_RESULT`).

All methods except the fifth-order approximation first compute the kinematic
quantities with `compute_params`. It throws if $\lambda_+ < 1 - 10^{-12}$, and sets
values between that and 1 to 1. The approximation computes its own, with a tolerance of
256 machine epsilons, and returns `FAILED_RESULT` instead of throwing.

## Gauss–Laguerre quadrature

`ComptonKernelQuadrature(NL, form)` applies the $N$-point Gauss–Laguerre rule to
one of the two integral forms of the [kernel](../theory/kernel.md):
`PostIBP` (default, after integration by parts) or `PreIBP`.

- $N$ is 32, 64, 128 or 256. Other values throw `std::invalid_argument`.
- The reported absolute error is the difference between the results with $N$ and
  $N/2$ points. `terms_used` is 0.
- The reported relative error is the absolute error of the factor that multiplies
  $\sigma_0$, divided by that factor. $\sigma_0$ is left out because at low temperature it
  can be below the [floor of the denominator](#power-series), and the relative error of
  such a value would be reported too small.
- For `PreIBP` the derivative multiplies the integrand by
  $(\lambda_+ + \tau x - 3\tau - \kappa)/\tau^2$. For `PostIBP` it differentiates
  $\Psi$ and $H$ analytically.

It is simple and independent of the series, and serves as a reference. It is not
adaptive. For $E = 1$ keV, $E' = 1.3$ keV, $\xi = -0.5$, $kT = 1$ keV the default
order has a relative error of 1.3e-8 and reports 1.1e-7 (checked for these docs).

## Power series

`ComptonPowerSeries` sums the [power series](../theory/series.md#power-series)
in double or, with `high_precision=True`, in double-double.

1. Compute $\sigma_0$, $\Psi$, $x_\pm$ and $y_\pm$. If $y_+$ or $y_-$ exceeds 500,
   fail.
2. Start with $w_\pm = e^{-y_\pm}$ and $\widehat E_1(x_\pm)$.
3. For $n = 0, 1, \dots, n_{max} - 1$: add term $n$ of $P_+$ and $P_-$ and of their
   derivatives. Test for convergence. Then go to $n+1$: $w y/(n+1)$, $A + 2/a$, and
   $\widehat E_{n+2}$ by the recurrence or by a
   [new evaluation](special_functions.md#upward-recurrence-in-the-power-series).
4. If the test never succeeds, fail.

**Convergence test.** For $n \ge n_{min}$, both of these must be below `eps_rel`,
for two consecutive $n$:

$$
\frac{|t_+ - t_-|}{|\Psi + P_+ - P_-|}, \qquad
\frac{|\partial_\tau t_+ - \partial_\tau t_-| + |\partial_\tau\ln\sigma_0|\,|t_+ - t_-|}{|B|}
$$

$t_\pm$ are the terms just added, $\partial_\tau$ is $\partial/\partial\tau$, and $B$
is the bracket in the [formula](../theory/series.md#power-series) for
$\partial\Sigma_E/\partial\tau$.

*Why two.* $t_+ - t_-$ can vanish at a single $n$ by chance. Before commit 14e4a96
one small change was enough, and in a band of $\xi$ about 1e-5 wide the series
stopped with an error of 63%.

**Error estimate.** The larger of a truncation and a roundoff estimate:

$$
\text{truncation} = \frac{|t_+| + |t_-|}{|\Psi + P_+ - P_-|}
$$

$$
\text{roundoff} = N_{terms}\,\varepsilon\;
\frac{|P_+| + |P_-|}{|P_+ - P_-|}\;
\frac{|\Psi| + |P_+ - P_-|}{|\Psi + P_+ - P_-|}
$$

$\varepsilon$ is 2.2e-16 in double and its square in double-double. The two
quotients say how much the subtractions cancel. The estimate for the derivative adds
the same products for $\partial_\tau P_\pm$ and for
$\partial_\tau\ln\sigma_0 (\Psi + P_+ - P_-)$.

Both estimates are relative to the sum. The reported absolute error is $\sigma_0$ times
the same expressions without the last division, by $|\Psi + P_+ - P_-|$ or, for the
derivative, by $|B|$. It therefore also holds where the value is 0.

*Exact cancellation.* At high temperature and low photon energy, the sums in these
denominators can be exactly zero in double. Two choices keep the estimates usable
there:

- The code computes the absolute error of the sum first and divides by the sum once, at
  the end. Before, each quotient was evaluated as written above. In the derivative,
  $\Psi + P_+ - P_-$ also multiplies the quotient that it divides. Where it is zero this
  gave $0\cdot\infty$, a NaN that the maximum ignored.
- Every denominator has the floor $10^{-200}$ added (`REL_ERROR_TINY_SCALE`, used by all
  kernels). It was $10^{-300}$, and the quotient overflowed for numerators above
  1.8e8, which occur here. The result was rejected as intended, but a host code that
  traps `FE_OVERFLOW` stopped with SIGFPE. Now the limit is 1e108.

The estimate can be too small where $P_+ - P_-$ cancels: among 10,000 random points,
18 values of $\Sigma_E$ and 52 of the derivative were off by more than 1e-7, and most
of them reported less ([known_limitations.md](../../known_limitations.md)).

**Limits.** 500 for $y$ is a deliberately early guard, according to the author. The
Poisson weight itself does not underflow there ($e^{-500} \approx 7\times10^{-218}$),
but it is then multiplied by other factors, and the product can. The first index at
which the convergence test applies, $n_{min} = 4$, was set empirically as far as the
author knows. Since the test must succeed twice, the sum stops at $n = 5$ at the
earliest. A parameter study to justify it is planned ([todo.md](../../todo.md)).

**Do not use it for small $\tau\alpha$.** If $y$ is large, the first weights
$e^{-y}y^n/n!$ are tiny. The test then succeeds before the sum has reached its main
terms near $n \approx y$. The result is wrong, sometimes by many orders of magnitude,
and the reported error is small. For $E = 1$ keV, $E' = 1.3$ keV, $\xi = -0.5$,
$kT = 1$ keV, `ComptonPowerSeries` returns 9.8e-11 instead of 4.5e-19, with a
reported relative error of 8e-12. In a random scan of 6.9 million points with
$\gamma, \gamma' < 1$ and $kT$ from 0.16 to 511 keV, compared with the rational kernel
for these docs, an error above 1e-6 that was also 100 times larger than reported
occurred at the shares below. $\ln\gamma$, $\ln\tau$ and $\xi$ were uniform, and
$\ln(\gamma'/\gamma)$ normal with the width $2\sqrt{2\tau}$. The shares depend on this
choice.

| $\tau\alpha$ | Share of the points |
|---|---|
| below 0.005 | 60% |
| 0.005 – 0.01 | 23% |
| 0.01 – 0.02 | 0.6% |
| 0.02 – 0.035 | 0.03% |
| above 0.035 | 0.004% |

With their default settings, the solvers do not use this series below
$\tau\alpha = 0.035$.

## Asymptotic series

`ComptonKernelAsymptoticSeries` sums the
[asymptotic series](../theory/series.md#asymptotic-series). $\Sigma_E$ and its
derivative are two sums over the same $L_n$, and each stops on its own
(`SmallestTermSum`).

1. If $\sigma_0 = 0$ because the exponential underflows, return zero with zero error.
2. For $n = 0, \dots, n_{max}$: add $T_n$ to the first sum, and $T_n$ times its weight
   to the second.
3. Measure the size of the terms at $n$ by $t_n = \max(|T_{n-1}|, |T_n|)$. A sum is
   finished when either
   - two consecutive terms, with $n \ge n_{min}$, are below `eps_rel` relative to the
     sum: it returns the full sum, or
   - $t_n$ grows twice in a row, with $n \ge n_{min}$: it returns the partial sum
     that ends with $T_{n-1}$, for the $n$ at which $t_n$ was smallest.
4. A sum that is not finished after $n_{max}$ fails. This can happen to the derivative
   where [every second term is small](solver_dispatch.md#known-weak-points).

For the derivative, $T_n$ stands for the term times its weight.

**Error estimate.** The larger of the truncation error and the accumulated roundoff.
The truncation error is $|T_n|$ of the last term in the first case, and the smallest
$t_n$ in the second. The roundoff is

$$
\sum_n \varepsilon\left\{\left|G - \frac{n+1}{a}\right|\left(|L_n^+| + |L_n^-|\right)
+ |c_+L_{n+1}^+| + |c_-L_{n+1}^-|\right\}
$$

These are absolute errors of the factor that multiplies $\sigma_0$, and the reported
relative error is their maximum divided by that factor. As in the
[quadrature](#gausslaguerre-quadrature), $\sigma_0$ is left out because it can be below
the floor of the denominator.

*Why the roundoff part.* At very low photon energy the terms cancel, and the
smallest term says nothing about it: at $\gamma \approx$ 2e-5 it was too small by a
factor of about 1e11 (design notes at commit 9d27888).

*Why two terms in $t_n$.* The terms change sign, so a single one can be small by
chance while the next ones are not. Before commit 5b0207e the size was $|T_n|$ alone.
Near the upper end of the range, $\tau\alpha > 0.025$, the sum was sometimes cut at
such a term, and the error was much larger than reported: up to 2.8e-4 in $\Sigma_E$
and 1.3e-3 in the derivative, with less than 1e-7 reported
([known_limitations.md](../../known_limitations.md)).

## Rational kernel

`ComptonKernelRational` evaluates the [pole sum](../theory/rational.md) in
double. For each of the 8 poles:

1. If $|\varepsilon/\zeta| \le 1/32$, use the Taylor form.
2. Otherwise compute the closed form. If one of its subtractions loses 10 bits
   or more, use the Taylor form instead. The three tests are

   $$
   \begin{aligned}
   \max(|h_-|, |h_+|) &\ge 2^{10}\,|h_- - h_+| \\
   \max(|S_1|, |S_2|) &\ge 2^{10}\,|S| \\
   \max\left(|S|, \tfrac{\varepsilon}{2}\max|h_\pm|\right) &\ge 2^{10}\,|U|
   \end{aligned}
   $$

   where $S_1$ and $S_2$ are the two terms of $S$. The code compares squared
   magnitudes with a factor $2^{20}$.

**Taylor form.** It uses the smallest number of terms $N \ge 2$ for which
$|\varepsilon/\zeta|^{2(N-1)}$ is 2e-14 or less, which is at most 8. If
$|\varepsilon/\zeta|^2 > 0.01$, it throws `std::runtime_error`. The
$\widehat E_m(\zeta/\tau)$ come from one evaluation and the recurrence, which runs
upward from $m = 2$ if $|\zeta/\tau|^2 < 36$ and downward from the highest order
otherwise.

*Why.* $2^{10}$ is the test of KPB. The shortcut at 1/32 avoids two evaluations of
$\widehat E$ where $U$, of order $r^3$, would be computed from parts of order $r$. The
direction of the recurrence is the one in which errors do not grow (rational kernel
report).

**Error estimate.**

$$
2\times10^{-10}\,|\text{sum}| + 2\times10^{-12}\,(\text{sum of the magnitudes of all terms})
$$

and a corresponding expression for the derivative. The report calls both numbers
empirical margins for the fit and for the arithmetic. The estimate is never below
2e-10, although the error is usually smaller: 3e-13 to 6e-11 at the seven points
of the [theory page](../theory/rational.md#what-was-checked).

It throws `std::invalid_argument` if $\gamma$ or $\gamma'$ is 1 or more, and returns
zero with zero error if $\sigma_0 = 0$.

## Fifth-order approximation

`ComptonKernelApproximate` evaluates the [formula](../theory/approximate.md) in
double:

1. $\lambda_+$, for $\gamma' < \gamma$ in a form that does not cancel, with
   $A = \gamma\gamma'a$:

   $$
   \lambda_+ = \frac{1 + A/2 + (\gamma'-\gamma)^2/(2A)}{\Delta - (\gamma'-\gamma)/2}
   $$
2. The six coefficients $C_n$ and an estimate of their roundoff.
3. The two Padé approximants, from a $2\times2$ and a $3\times3$ linear system. The
   blend is computed with both denominators divided by the larger of the two.
4. $N(\tau)$, the exponential and the product.

**Error estimate.** The larger of the coefficient roundoff and the relative
difference between the two Padé approximants. It does not include the error of
$N(\tau)$ or of the truncation after $\tau^5$. `terms_used` is 6.

It never throws. Invalid input, a singular system or an amplitude that is not
positive gives `FAILED_RESULT`. If the exponential underflows it returns zero.

<!-- documents: src/compton_kernel_alternatives/compton_kernel_quadrature/compton_kernel_quadrature.cpp, src/compton_kernel_solver/compton_kernel_power_series/compton_kernel_power_series.cpp, src/compton_kernel_solver/compton_kernel_asymptotic_series/compton_kernel_asymptotic_series.cpp, src/compton_kernel_solver/compton_kernel_rational/compton_kernel_rational.cpp, src/compton_kernel_alternatives/compton_kernel_approximate/compton_kernel_approximate.cpp; at: a575438 -->
