# The thermal Compton kernel

## Definition

$\Sigma_E(E\to E', \xi; T)$ is the Klein–Nishina cross section for scattering of
a photon by a free electron, transformed to the lab frame and averaged over an
isotropic relativistic Maxwell (Maxwell–Jüttner) distribution of electron
velocities. It is differential in the scattered energy $E'$ and in solid angle.
The photons are unpolarized and stimulated scattering is not included. In terms
of the electron Lorentz factor $\lambda$, the distribution is

$$
f(\lambda)\,d\lambda = \frac{\beta\lambda^2 e^{-\lambda/\tau}}{\tau K_2(1/\tau)}\,d\lambda,
\qquad \beta = \sqrt{1 - \frac{1}{\lambda^2}},
\qquad \lambda \ge 1
$$

The derivation from the Klein–Nishina formula is in KPB and in Section 2 of the
MACE paper. The code starts from the results of KPB, in which the average over
the electron directions has been done analytically. One integral, over
$\lambda$, remains.

## Kinematic quantities

`compute_params` in [compton_common.hpp](../../src/compton_common/compton_common.hpp)
computes these from $\gamma$, $\gamma'$ and $\xi$. They do not depend on
temperature.

$$
\begin{aligned}
a &= 1 - \xi \\
s &= \frac{1}{\gamma} + \frac{1}{\gamma'} \\
q &= \sqrt{(\gamma' - \gamma)^2 + 2\gamma\gamma' a} \\
\omega^2 &= \frac{1 + \xi}{a} \\
\Delta &= \sqrt{\left(1 + \frac{\gamma\gamma' a}{2}\right)\left(1 + \frac{(\gamma' - \gamma)^2}{2\gamma\gamma' a}\right)} \\
\lambda_+ &= \frac{\gamma' - \gamma}{2} + \Delta \\
\rho_+ &= \lambda_+ + \gamma, \qquad \rho_- = \lambda_+ - \gamma' \\
\alpha_\pm &= \frac{1}{\sqrt{\rho_\pm^2 + \omega^2}} \\
G &= -\gamma\gamma' + \frac{2}{a} + \frac{2}{\gamma\gamma' a^2}
\end{aligned}
$$

$q$ is the momentum transfer in units of $m_ec$. $\lambda_+$ is the smallest
Lorentz factor that an electron must have to scatter a photon from $\gamma$ to
$\gamma'$ through $\xi$ (KPB Eq. 6). $\lambda_+ = 1$ means that an electron at
rest can do it, which is the case on the cold Compton line

$$
E'_c = \frac{E}{1 + \gamma(1 - \xi)}
$$

Far from this line $\lambda_+$ is large, and few electrons are fast enough.

## The kernel as an integral

With $\lambda = \lambda_+ + \tau x$, the kernel is (KPB Eq. 11a)

$$
\Sigma_E = \sigma_0 M, \qquad M = \tau \int_0^\infty F(\tau x)\, e^{-x}\, dx
$$

$$
\sigma_0 = \frac{r_e^2 m_ec^2}{4E^2\tau}\, \frac{e^{-\lambda_+/\tau}}{K_2(1/\tau)}
$$

$$
\begin{aligned}
F(\rho) = \frac{2\gamma\gamma'}{q}
&+ \frac{1}{a^2}\left[\frac{r_- s + 1 + \xi}{R_-^{3/2}} + \frac{r_+ s - 1 - \xi}{R_+^{3/2}}\right] \\
&+ G\left[\frac{1}{\sqrt{R_+}} - \frac{1}{\sqrt{R_-}}\right]
\end{aligned}
$$

$$
r_\pm = \rho + \rho_\pm, \qquad R_\pm = r_\pm^2 + \omega^2
$$

$\sigma_0$ carries the thermal suppression $e^{-(\lambda_+-1)/\tau}$ and $M$ is a
smooth factor. The code computes $\sigma_0$ in `sigma0_E` as

$$
\sigma_0 = \frac{r_e^2 m_ec^2}{4E^2\tau}\, \frac{e^{-(\lambda_+ - 1)/\tau}}{\widetilde K_2(1/\tau)}
$$

because $K_2(1/\tau)$ underflows at low temperature and $\widetilde K_2$ does not.

Integrating the terms with $R^{3/2}$ by parts gives a form without them (KPB
Eq. 12a):

$$
M = \Psi + \tau \int_0^\infty H(\tau x)\, e^{-x}\, dx
$$

$$
\Psi = \frac{2\tau\gamma\gamma'}{q} + \frac{s}{a^2}(\alpha_+ + \alpha_-)
     + \frac{\rho_+\alpha_+ - \rho_-\alpha_-}{a}
$$

$$
H(\rho) = \frac{A_+ - r_+/(\tau a)}{\sqrt{R_+}} + \frac{-A_- + r_-/(\tau a)}{\sqrt{R_-}},
\qquad A_\pm = G \mp \frac{s}{\tau a^2}
$$

$\Psi$ is computed by `Psi_Kershaw`. The two forms are equal. All methods in MACE
evaluate one of them:

| Method | Starts from | Page |
|---|---|---|
| Gauss–Laguerre quadrature | either form | [kernel evaluation](../algorithms/kernel_evaluation.md#gausslaguerre-quadrature) |
| Convergent power series | second form | [series](series.md) |
| Asymptotic series | expansion of the integral in $\tau$ | [series](series.md) |
| Rational kernel | second form, with $1/\sqrt{R}$ replaced by a pole sum | [rational](rational.md) |
| Fifth-order approximation | first form, $F$ expanded about $\rho = 0$ | [approximate](approximate.md) |

## Temperature derivative

Only $\sigma_0$ and $M$ depend on temperature:

$$
\frac{\partial\Sigma_E}{\partial T} = \frac{k}{m_ec^2}\,\sigma_0
\left[\frac{\partial M}{\partial\tau} + M\,\frac{\partial\ln\sigma_0}{\partial\tau}\right]
$$

$$
\frac{\partial\ln\sigma_0}{\partial\tau} = \frac{\lambda_+ - \kappa(\tau)}{\tau^2} - \frac{3}{\tau},
\qquad \kappa(\tau) = \frac{K_1(1/\tau)}{K_2(1/\tau)}
$$

The second line follows from the derivative of
$-\ln\tau - \lambda_+/\tau - \ln K_2(1/\tau)$ with respect to $\tau$, with
$K_2'(x) = -K_1(x) - 2K_2(x)/x$. The limits of $\kappa$ are 1 for $\tau \to 0$ and
$1/(2\tau)$ for $\tau \to \infty$.

In the first integral form the derivative acts only on the electron
distribution, so it becomes a weight:

$$
\frac{\partial\Sigma_E}{\partial\tau} = \sigma_0\tau \int_0^\infty
\left[\frac{\lambda_+ + \tau x - \kappa}{\tau^2} - \frac{3}{\tau}\right] F(\tau x)\, e^{-x}\, dx
$$

$\partial\Sigma_E/\partial T$ is negative near the cold Compton line, where
heating removes photons, and positive far from it. Relative errors are therefore
large near its zeros.

## Properties

**Detailed balance** (KPB Eq. 13):

$$
E^2 e^{-E/kT}\, \Sigma_E(E\to E', \xi) = E'^2 e^{-E'/kT}\, \Sigma_E(E'\to E, \xi)
$$

**Peak in the angle** at fixed $E$, $E'$: $\lambda_+$ is smallest at

$$
\xi_{pk} = 1 - \frac{|\gamma' - \gamma|}{\gamma\gamma'}, \qquad
\lambda_+(\xi_{pk}) = 1 + \max(\gamma' - \gamma, 0)
$$

if $\xi_{pk} \ge -1$. Near it, $e^{-\lambda_+/\tau}$ is a Gaussian of width

$$
\sigma_\xi = \frac{\sqrt{\tau\,|\gamma' - \gamma|\,(2 + |\gamma' - \gamma|)}}{\gamma\gamma'}
$$

**Peak in the scattered energy** at fixed $E$, $\xi$: at $E'_c$, with the width

$$
\sigma_{E'} = \frac{E}{(1 + \gamma u)^2}\sqrt{\tau u\,(2 + 2\gamma u + \gamma^2 u)},
\qquad u = 1 - \xi
$$

The multigroup integration places its panels with these widths.

**Forward direction.** For $E' = E$ the kernel diverges as $\xi \to 1$ like $1/q$,
where $q = \gamma\sqrt{2a}$, so the integral over $\xi$ is finite. (Seen
numerically for these docs: at $E = 50$ keV and $kT = 20$ keV, $q\Sigma_E$ is
constant to 0.1% for $1 - \xi$ from 1e-3 to 1e-9.)

## Validity

The inputs $E$, $E'$ and $T$ must be finite and positive. The cosine must satisfy
$-1 < \xi < 1$ and $1 - \xi \ge 10^{-14}$. `assert_parameters` throws
`std::invalid_argument` otherwise. What happens then depends on the class; see
[kernels](../api/kernels.md#errors).

## What was checked

Checked for these docs at seven points with $kT$ from 0.5 to 100 keV and $E$ from
0.1 to 300 keV. Both integral forms were evaluated from the equations above in
28-digit arithmetic.

| $E$ [keV] | $E'$ [keV] | $\xi$ | $kT$ [keV] |
|---|---|---|---|
| 10 | 9 | 0.3 | 100 |
| 1 | 1.3 | -0.5 | 50 |
| 100 | 60 | -0.2 | 60 |
| 200 | 100 | -0.7 | 20 |
| 10 | 10.5 | 0 | 1 |
| 0.1 | 0.101 | 0.9 | 0.5 |
| 300 | 250 | 0.5 | 100 |

- They agree with each other to 3e-18 or better.
- `ComptonKernelSolver` agrees with them to 4.4e-11 for $\Sigma_E$ and 2.2e-10 for
  $\partial\Sigma_E/\partial T$, and `ComptonKernelSeriesSolver` to 3.4e-10 and 2.4e-10.
- Both satisfy detailed balance to 4e-11.
- Other points can be less accurate, since the solvers accept reported errors of up to
  1e-7.
- Both widths and both peak positions agree with finite differences of
  $\lambda_+$.

<!-- documents: src/compton_common/compton_common.hpp; at: a575438 -->
