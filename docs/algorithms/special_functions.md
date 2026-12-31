# Special functions

The kernel formulas contain $K_1$, $K_2$ and the exponential integrals $E_m$. They
underflow or overflow for the arguments that occur, so all of them are computed
with the exponential divided out. The code is in
[compton_common.hpp](../../src/compton_common/compton_common.hpp).

## Bessel functions

$$
\widetilde K_n(x) = e^x K_n(x), \qquad n = 1, 2, \qquad x = 1/\tau
$$

| $x$ | Method |
|---|---|
| $x < 50$ | $e^x$ times `cyl_bessel_k` from Boost |
| $x \ge 50$ | Hankel's asymptotic series, below |

$$
\widetilde K_n(x) = \sqrt{\frac{\pi}{2x}}\sum_k t_k, \qquad t_0 = 1, \qquad
t_k = t_{k-1}\,\frac{4n^2 - (2k-1)^2}{8xk}
$$

The sum stops when $|t_k|$ is below 1e-17 of the sum. This takes at most 13 terms
for $x \ge 50$, according to the comment in `hankel_scaled_K_sum`.

*Why.* The switch at 50 was chosen for an earlier version with five fixed terms,
which had a relative error of about 1e-9 there. The derivative
$\partial\ln\sigma_0/\partial\tau$ contains $\kappa/\tau^2$ and magnifies that error.
Commit 27e62a1 therefore sums the series to double precision and leaves the switch
where it was. The MACE paper still describes five terms.

$\kappa(\tau) = \widetilde K_1(1/\tau)/\widetilde K_2(1/\tau)$ and
$\widetilde K_2(1/\tau)$ are stored for the last $\tau$ in each thread, because a
matrix needs them millions of times at one temperature. Both are computed in double,
also when the series run in double-double.

`scaled_K1` and `scaled_K2` throw `std::invalid_argument` unless $x$ is finite and
positive.

## Real exponential integral

$$
\widehat E_m(x) = e^x E_m(x) = \int_0^\infty \frac{e^{-t}\, t^{m-1}}{(m-1)!\,(t + x)}\, dt,
\qquad x > 0, \quad m \ge 1
$$

`ehat(m, x)` works in double and in double-double.

**For $m = 1$ and $x < 4$**: Taylor series

$$
E_1(x) = -\gamma_E - \ln x + \sum_{k=1}^\infty \frac{(-1)^{k+1} x^k}{k\cdot k!}
$$

with Euler's constant $\gamma_E$. The sum stops when a term is below the tolerance
times the sum, and after 80 steps in any case.

**Otherwise**: the continued fraction

$$
\widehat E_m(x) = \cfrac{1}{x + m - \cfrac{1\cdot m}{x + m + 2 - \cfrac{2(m+1)}{x + m + 4 - \cdots}}}
$$

It is evaluated through its convergents $B_j/A_j$. Both obey the same recurrence:

$$
A_j = b_j A_{j-1} + a_j A_{j-2}, \qquad b_j = x + m + 2j, \qquad a_j = -(m + j - 1)\,j
$$

$$
A_{-1} = 1, \quad A_0 = x + m, \quad B_{-1} = 0, \quad B_0 = 1
$$

It stops when two successive convergents agree to the tolerance. Since
$|A_j B_{j-1} - A_{j-1} B_j| = \prod_i |a_i|$, the test is
$\prod_i |a_i| < \mathrm{tol}\cdot A_{j-1} B_j$, without a division. When $A_j$
exceeds $2^{256}$, all four values are multiplied by $2^{-256}$, which is exact.

| | Tolerance | Maximum number of steps |
|---|---|---|
| double | 1e-14 | 1000 |
| double-double | 1e-30 | 2000 |

*Why.*

- At small $x$ the continued fraction converges slowly. For $m = 1$ and $x = 0.05$ it
  needs 1042 steps in double and 5267 in double-double, more than the limits in the
  table. For $x < 4$ the Taylor series needs at most 28 terms in double and 45 in
  double-double (checked for these docs).
- Before commit ae46da8 the factor $k/(k+1)^2$ between two terms of the Taylor series was
  rounded to double, and the double-double tolerance of the fraction was 1e-20.
  $P_+ - P_-$ can cancel by 1e13, so these errors became visible in the kernel: 5e-5 in
  $\Sigma_E$ and 4e-4 in the derivative, while the reported error stayed below 1e-7
  (commit message).

`ehat` throws `std::invalid_argument` for $x \le 0$ or $m < 1$, and
`std::runtime_error` if the fraction does not converge.

## Upward recurrence in the power series

Consecutive orders are related by

$$
\widehat E_{m+1}(x) = \frac{1 - x\,\widehat E_m(x)}{m}
$$

which costs much less than a new evaluation, but multiplies the error by $x/m$.
`ComptonPowerSeries` keeps the product of these factors. When it reaches 1e3 in
double or 1e15 in double-double, it calls `ehat` instead and starts again from 1.
A double-double value then still has about 16 correct digits (design notes at
commit 9d27888).

## Complex exponential integral

`complex_ehat(m, z)` evaluates $\widehat E_m(z)$ for $\mathrm{Re}(z) > 0$ and
$1 \le m \le 17$. The [rational kernel](../theory/rational.md) needs it.

| Region | Method |
|---|---|
| $\mathrm{Re}(z) < 1$ and $\lvert z\rvert < 3$ | Taylor series of $E_1$ (at most 40 steps), then the upward recurrence |
| $\lvert z\rvert \ge 128$ | continued fraction of depth 6, evaluated from the inside out |
| otherwise | 24-point rule |

The 24-point rule is a Gauss rule for the weight $e^{-t}/(t+4)^{24}$, applied to the
integral above:

$$
\widehat E_m(z) \approx \sum_{i=1}^{24} \frac{w_i\, t_i^{m-1}}{(m-1)!\,(t_i + z)}
$$

All orders share the nodes $t_i$. The rule matches moments at $z = 4$ and
$z = \infty$. The nodes can be regenerated with `generate_rational_references.py --rule`
on the `performance-analysis` branch.

*Why.* From the rational kernel report: the radius of the first region limits
the growth of errors in the recurrence. The rule replaces an iteration with a
complex division at every step. The order and the limits were chosen to keep the
errors near double rounding; the largest error over 32 reference values was
1.57e-14. Order 17 is the highest that the Taylor form of the pole terms needs.

It throws `std::invalid_argument` outside its range.

<!-- documents: src/compton_common/compton_common.hpp; at: 0820449 -->
