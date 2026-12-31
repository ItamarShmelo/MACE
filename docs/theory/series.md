# Two series for the kernel

KPB replace the remaining integral of the [kernel](kernel.md) by two series.
One converges everywhere but needs many terms when $\tau\alpha$ is small. The
other is asymptotic: it is accurate after a few terms when $\tau\alpha$ is small,
and never converges. Here $\tau\alpha$ stands for $\tau\max(\alpha_+, \alpha_-)$.
The symbols are those of the kernel page.

## Power series

KPB Eq. (15), coded in
[compton_kernel_power_series.cpp](../../src/compton_differential_cross_section/compton_kernel_power_series/compton_kernel_power_series.cpp):

$$
\Sigma_E = \sigma_0 (\Psi + P_+ - P_-), \qquad
P_\pm = \sum_{n=0}^\infty w_n^\pm A_n^\pm \widehat E_{n+1}(x_\pm)
$$

$$
w_n^\pm = e^{-y_\pm}\frac{y_\pm^n}{n!}, \qquad
A_n^\pm = G \mp \frac{s}{\tau a^2} + \frac{2n}{a}
$$

$$
b = \frac{\omega}{2\tau}, \qquad
z_\pm = \frac{\rho_\pm}{\omega}, \qquad
x_\pm = b\left(z_\pm + \sqrt{z_\pm^2 + 1}\right), \qquad
y_\pm = \frac{b}{z_\pm + \sqrt{z_\pm^2 + 1}}
$$

The $w_n$ are Poisson probabilities with mean $y$. The series therefore needs
somewhat more than $y$ terms, and $y$ is of order $1/(\tau\alpha)$: it lies
between $1/(2\tau\alpha)$ and $1/(\tau\alpha)$ if $\rho_\pm \le 0$, and below
$1/(2\tau\alpha)$ if $\rho_\pm > 0$.

$y$ is written as $b/(z + \sqrt{z^2+1})$ and not as $b(\sqrt{z^2+1} - z)$, which
would cancel for large $z$. The two are equal because
$(z + \sqrt{z^2+1})(\sqrt{z^2+1} - z) = 1$.

**Derivative.** With $\partial x/\partial\tau = -x/\tau$,
$\partial y/\partial\tau = -y/\tau$, $x + y = 2b\sqrt{z^2+1}$, $x - y = \rho/\tau$,
and $\widehat E_m'(x) = \widehat E_m(x) - \widehat E_{m-1}(x)$, the derivative of
term $n$ is

$$
\frac{\partial}{\partial\tau}\left[w_n A_n \widehat E_{n+1}\right] = w_n \left\{
\left[\pm\frac{s}{\tau^2a^2} - \left(\frac{\rho_\pm}{\tau^2} + \frac{n}{\tau}\right)A_n\right]\widehat E_{n+1}(x_\pm)
+ \frac{x_\pm}{\tau}\, A_n \widehat E_n(x_\pm)\right\}
$$

with $\widehat E_0(x) = 1/x$. The full derivative is

$$
\frac{\partial\Sigma_E}{\partial\tau} = \sigma_0 \left\{
\frac{2\gamma\gamma'}{q} + \frac{\partial P_+}{\partial\tau} - \frac{\partial P_-}{\partial\tau}
+ \frac{\partial\ln\sigma_0}{\partial\tau}(\Psi + P_+ - P_-)\right\}
$$

$2\gamma\gamma'/q$ is $\partial\Psi/\partial\tau$, since only the first term of
$\Psi$ depends on $\tau$.

**Cancellation.** $P_+$ and $P_-$ contain $G$ and $s/(\tau a^2)$, which grow like
$1/(\gamma\gamma'a^2)$ and $1/(\gamma\tau a^2)$. At small photon energies both sums
are much larger than their difference, and the difference partly cancels $\Psi$.
This is why the code estimates the roundoff error of each result and can repeat
the sum in double-double.

## Asymptotic series

KPB Eq. (16), in the arrangement of the MACE paper's appendix, coded in
[compton_kernel_asymptotic_series.cpp](../../src/compton_differential_cross_section/compton_kernel_asymptotic_series/compton_kernel_asymptotic_series.cpp):

$$
\Sigma_E = \sigma_0\left[\frac{2\tau\gamma\gamma'}{q} + \sum_n T_n\right]
$$

$$
T_n = \left(G - \frac{n+1}{a}\right)\left(L_n^- - L_n^+\right) + \left(c_- L_{n+1}^- - c_+ L_{n+1}^+\right)
$$

$$
L_n^\pm = n!\,(-\tau\alpha_\pm)^{n+1} P_n(\zeta_\pm), \qquad \zeta_\pm = \rho_\pm\alpha_\pm
$$

$$
c_+ = -\frac{\rho_+ + s/a}{\tau a}, \qquad c_- = -\frac{\rho_- - s/a}{\tau a}
$$

$P_n$ is the Legendre polynomial. Because of the factor $n!$ the terms first shrink
and then grow. The best result is obtained by stopping at the smallest term.
Its size depends on $\tau\alpha$, which is why the series is used only for small
$\tau\alpha$. The terms change sign, so a single term can be small by chance. The code
therefore looks at [two terms at a time](../algorithms/kernel_evaluation.md#asymptotic-series).

$L^-$ and $L^+$ are subtracted before the multiplication by $G$. The two are nearly
equal at low photon energy. At $\gamma \approx 10^{-8}$, where $G \approx 10^{16}$,
this order keeps about eight more digits than the opposite one (design notes,
`IMPLEMENTATION.md` at commit 9d27888).

$L_n$ follows from the Legendre recurrence without divisions and without separate
factorials:

$$
L_0 = -\tau\alpha, \qquad L_1 = (-\tau\alpha\zeta)\,L_0, \qquad
L_{n+1} = (2n+1)(-\tau\alpha\zeta)\,L_n - n^2(\tau\alpha)^2 L_{n-1}
$$

**Derivative.** $L_n$ is proportional to $\tau^{n+1}$, so $T_n$ is proportional to
$\tau^{n+1}$ and each term only gets a factor:

$$
\frac{\partial\Sigma_E}{\partial\tau} = \sigma_0\left\{\frac{2\gamma\gamma'}{q}\left[\frac{\lambda_+ - \kappa}{\tau} - 2\right]
+ \sum_n \frac{T_n}{\tau}\left[\frac{\lambda_+ - \kappa}{\tau} + n - 2\right]\right\}
$$

## Which one to use

Both are exact expansions of the same function, so the choice is one of cost and
of rounding error. `ComptonKernelSolver` switches at $\tau\alpha = 0.035$; see
[solver dispatch](../algorithms/solver_dispatch.md).

## What was checked

Checked for these docs by summing the formulas above in 28-digit arithmetic and
comparing with the integral of the kernel page:

- Power series, four points with $\tau\alpha$ from 0.08 to 0.12: equal to 1e-21 or
  better.
- Asymptotic series and its derivative with 10 terms: equal to 2e-18 at
  $\tau\alpha = 0.0014$ and to 1e-17 at $\tau\alpha = 0.0002$. At
  $\tau\alpha = 0.043$, with 14 terms, 1.8e-7 for $\Sigma_E$ and 5.6e-6 for the
  derivative, which shows the limit of this series.

The derivative of the power series was compared only through the output of the
solver, which agrees with the integral to 2.4e-10.

<!-- documents: src/compton_differential_cross_section/compton_kernel_power_series/compton_kernel_power_series.cpp, src/compton_differential_cross_section/compton_kernel_asymptotic_series/compton_kernel_asymptotic_series.cpp; at: 0820449 -->
