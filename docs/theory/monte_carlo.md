# Monte Carlo estimate

`ComptonMonteCarloKernel` computes the same [group matrices](multigroup.md) by
simulating the scattering. It does not use the kernel formulas of KPB, which
makes it an independent check of the deterministic integration. The derivation
is in the appendix "Monte-Carlo Integration" of the MACE paper. The code is
[compton_multigroup_monte_carlo.cpp](../../src/compton_multigroup/compton_multigroup_monte_carlo/compton_multigroup_monte_carlo.cpp).

## Estimator

Each of the $N$ samples consists of an electron (Lorentz factor $\lambda$, speed
$\beta$, direction cosine $\mu_e$ to the photon), a scattering direction in the rest
frame of the electron, and one incident energy $E$ in every group. The estimate is a
sum over the samples $j$ that end in the scattered group $g'$ and the angle bin $i$:

$$
\sigma(g\to g', i) \approx \frac{\sigma_T}{N\,\langle\beta\rangle\,\langle w\rangle_g}
\sum_{j\,\in\,(g',\,i)} X_j
$$

$$
X = f(E, E', \xi)\; w(E, T)\; \beta\;\cdot\;\frac34\,\frac{D_0}{\lambda}\,A^2
\left(A + \frac1A - \sin^2\theta_0\right)
$$

| Symbol | Meaning |
|---|---|
| $f$, $w$ | multiplier and spectral weight |
| $D_0 = \lambda(1 - \beta\mu_e)$ | photon energy in the electron rest frame divided by $E$ |
| $A = 1/\left(1 + (1 - \cos\theta_0)\,D_0E/(m_ec^2)\right)$ | energy ratio of the scattering in the rest frame |
| $\theta_0$ | scattering angle in the rest frame |
| $\langle\beta\rangle$, $\langle w\rangle_g$ | averages of $\beta$ and $w$ over the samples |

- $\frac34 A^2(A + 1/A - \sin^2\theta_0)$ is the Klein–Nishina cross section for a
  direction chosen uniformly on the sphere, in units of $\sigma_T$. It is 1 on
  average for $A = 1$.
- $D_0/\lambda = 1 - \beta\mu_e$ is the relative flux of photons seen by the
  electron.
- $\beta$ corrects the distribution of $\lambda$, which is sampled without this
  factor.

There is no factor $2\pi$ here: the scattering directions already cover the full
sphere.

$\langle w\rangle_g$ is the average over the samples, not the exact
$D_g/(E_{g+1} - E_g)$, where $D_g$ is the normalization of the weight. The result is
therefore a ratio of two estimates.

## Temperature derivative

$T$ enters through the electron distribution and through the weight. The first
gives a factor per sample, and the second is treated as in the deterministic
code:

$$
\frac{\partial\ln[\text{distribution}]}{\partial T} = \frac{k}{m_ec^2}
\left[\frac{\lambda - \kappa}{\tau^2} - \frac{3}{\tau}\right]
$$

$$
\frac{d\sigma}{dT} = J_1 + J_2 - \frac{\sigma}{D_g}\frac{dD_g}{dT}
$$

$J_1$ is the estimate with the factor above and $J_2$ the one with
$\partial\ln w/\partial T$. The code runs three separate simulations, for $J_1$,
$J_2$ and $\sigma$. $D_g$ and its derivative are exact here.

`compute_kernel_derivative_contribution` returns $J_1$ alone.

$T$ times the factor in $J_1$ is $(\lambda - \kappa)/\tau - 3$. It is of order 1 for a
single sample, and its average over the electron distribution is zero. $J_1$ is
therefore noisy wherever $T\,\partial\sigma/\partial T$ is much smaller than
$\sigma$.

## Comparison with the deterministic result

`TestAgainstDeterministic` in [test_monte_carlo.py](../../tests/test_monte_carlo.py)
compares $\sigma$ and the full $d\sigma/dT$ for all five weights, at $kT = 10$ keV
with two groups between 1 and 10 keV and two angle bins, over 32 seeds with 200,000
samples each. The test passes at commit 0820449. There is no such comparison at
other temperatures or for wider grids
([known_limitations.md](../../known_limitations.md)).

<!-- documents: src/compton_multigroup/compton_multigroup_monte_carlo/compton_multigroup_monte_carlo.cpp, src/compton_multigroup/compton_multigroup_monte_carlo/compton_multigroup_monte_carlo.hpp; at: 0820449 -->
