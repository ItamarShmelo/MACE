# Multigroup matrices

## Definition

For the incident group $g$ with energies $[E_g, E_{g+1}]$, the scattered group $g'$
and the angle bin $i$:

$$
\sigma(g\to g', i; T) = 2\pi \int_g dE \int_{g'} dE' \int_i d\xi\;
p(E,T)\, f(E,E',\xi)\, \Sigma_E(E\to E', \xi; T)
$$

$$
p(E,T) = \frac{w(E,T)}{D_g(T)}, \qquad D_g(T) = \int_g w(E,T)\, dE
$$

| Symbol | Meaning | Page |
|---|---|---|
| $\Sigma_E$ | [thermal Compton kernel](kernel.md), $\mathrm{cm^2/erg}$ per steradian | |
| $w$ | spectral weight of the incident photons, dimensionless | [weights](weights.md) |
| $D_g$ | normalization of the weight, erg | [weights](weights.md) |
| $f$ | multiplier, 1 by default | [below](#multipliers) |

$2\pi$ is the integral over the azimuthal angle, on which the kernel does not
depend. The $N$ angle bins are equal and cover $-1 \le \xi \le 1$. The last one
ends at $\xi = 1 - 10^{-10}$.

With $f = 1$, $\sigma$ is in $\mathrm{cm^2}$ per free electron. The sum over $g'$
and $i$ is the average total scattering cross section of the group, as far as the
scattered photons stay inside the energy grid. Photons that leave the grid are not
counted.

## Temperature derivative

`compute_sigma_and_dsigma_dT` returns the derivative of the whole expression,
including the weight and its normalization:

$$
\frac{d\sigma}{dT} = 2\pi \int_g dE \int_{g'} dE' \int_i d\xi\; f
\left[p\,\frac{\partial\Sigma_E}{\partial T} + \frac{\partial p}{\partial T}\,\Sigma_E\right]
$$

$$
\frac{\partial p}{\partial T} = p\left[\frac{\partial\ln w}{\partial T} - \frac{1}{D_g}\frac{dD_g}{dT}\right]
$$

$f$ is treated as independent of $T$. Both matrices need $\Sigma_E$ and
$\partial\Sigma_E/\partial T$ at the same points, so they are computed in one
sweep.

The MACE paper mostly shows the first term alone, which it calls the
kernel-derivative contribution. The deterministic class does not return this
term separately. It is obtained with a weight that does not depend on
temperature (`UniformWeightFunction`), or for any weight from the Monte Carlo
method `compute_kernel_derivative_contribution`.

## Integrals at fixed energy

Two further quantities can be computed, without the factor $2\pi$ and without a
weight:

| Methods | Integral | Unit for $\Sigma_E$, $f = 1$ |
|---|---|---|
| `compute_xi_integral_sigma`, `compute_xi_integral_dsigma_dT` | $\int_i d\xi\, f\,\Sigma_E$ | $\mathrm{cm^2/erg}$ |
| `compute_Ep_xi_integral_sigma`, `compute_Ep_xi_integral_dsigma_dT` | $\int dE' \int_i d\xi\, f\,\Sigma_E$ | $\mathrm{cm^2}$ |

The methods ending in `dsigma_dT` integrate $\partial\Sigma_E/\partial T$ instead of
$\Sigma_E$.

## Multipliers

A multiplier $f(E, E', \xi)$ turns the matrix into a moment of the scattering. The
result is not divided by the integral of $f$. The available ones are defined in
[_compton_kernel_multipliers.cpp](../../src/kernel_multipliers/bind/_compton_kernel_multipliers.cpp).
$\overline E_g$ is the energy that represents group $g$; the user supplies it.

| Class | $f$ |
|---|---|
| `ConstantMultiplier` | $1$ |
| `EpMultiplier` | $E'$ |
| `EpOverEMultiplier` | $E'/E$ |
| `EpOverETimesXiMultiplier` | $\xi E'/E$ |
| `EMinusEpMultiplier` | $E - E'$ |
| `EnergyMomentMultiplier(n)` | $((E' - E)/E)^n$, $n \ge 0$ |
| `LegendreMultiplier0123(n)` | Legendre polynomial $P_n(\xi)$, $n = 0, \dots, 3$ |
| `EnergyTransferMultiplier` | $(E' - E)/(\overline E_{g'} - \overline E_g)$ if $g \ne g'$, $1$ if $g = g'$ |
| `NumberWeightMultiplier` | $\overline E_g/E$ |
| `NumberWeightedEnergyTransferMultiplier` | product of the two above: $(\overline E_g/E)(E' - E)/(\overline E_{g'} - \overline E_g)$ if $g \ne g'$, $\overline E_g/E$ if $g = g'$ |

`EpOverEMultiplier` gives the inscattering matrix $\sigma_{in}$ of an energy-based
transport equation, and $f = 1$ the outscattering matrix $\sigma_{out}$.

### Energy-transfer multipliers

These multipliers belong to a group operator that conserves the number of photons.
It is derived in the section "Compton Scattering Coefficients" of the multigroup
Compton paper ([references](../README.md#references)). With the radiation energy
density $U_g$ and the photon occupation number $n_g$ of group $g$, the scattering
terms of the operator are

$$
c\sum_{g'} S_{g'g}\, U_{g'}, \qquad
S_{g'g} = \frac{\overline E_g}{\overline E_{g'}}\, \sigma(g'\to g)(1 + n_g)
- \delta_{g'g}\sum_{g''}\sigma(g'\to g'')(1 + n_{g''})
$$

where $c$ is the speed of light and $\sigma$ is multiplied by the free-electron
density. A transfer moves photons from the energy $\overline E_g$ to the energy
$\overline E_{g'}$. The same number of photons leaves $g$ and enters $g'$, so
$\sum_g U_g/\overline E_g$ is conserved for any $\sigma$ and any $n_g$. The paper
takes the geometric mean of the group boundaries as $\overline E_g$.

**The energy factor.** A scattering changes the photon energy by $E' - E$, but a
transfer between the group energies carries $\overline E_{g'} - \overline E_g$.
Each scattering is therefore counted with the weight
$(E' - E)/(\overline E_{g'} - \overline E_g)$, which is positive for $g \ne g'$.

**The number weight.** $\sigma(g\to g')$ acts as a rate per photon, so the paper
averages it over the photon number spectrum $w/E$ and not over the energy spectrum
$w$, normalized to the photon number $D_g/\overline E_g$. This is the factor
$\overline E_g/E$. The paper uses the product of both factors, which is
`NumberWeightedEnergyTransferMultiplier`, with a Planck weight. The energy
exchange is then exact for a spectrum $w$ within the group:

$$
\sigma(g\to g', i)\left(\frac{\overline E_{g'}}{\overline E_g} - 1\right)
= \frac{2\pi}{D_g}\int_g dE \int_{g'} dE' \int_i d\xi\; w\,\Sigma_E\,\frac{E' - E}{E}
$$

Since the right-hand side is $\sigma_{in} - \sigma_{out}$, this is the relation given
in the comment of the class:

$$
\sigma(g\to g', i) = \frac{\overline E_g\,(\sigma_{in} - \sigma_{out})}{\overline E_{g'} - \overline E_g},
\qquad g \ne g'
$$

`EnergyTransferMultiplier` has the energy factor alone. It averages over $w$, so its
energy exchange contains $1/\overline E_g$ in place of $1/E$.

**The diagonal.** The energy factor is not defined for $g = g'$, and the paper
neglects scatterings that stay within a group. In $S_{gg}$ the diagonal element
$\sigma(g\to g)$ appears once with each sign and cancels, so the value chosen in the
code has no effect on this operator (derived for these docs from the equation
above).

## What was checked

Checked for these docs with a Wien weight, $kT = 50$ keV and the groups 10–30 and
30–70 keV: $\sigma(0\to 1)$ for $-1 < \xi < 0$ agrees to 1e-13 with the definition
above, evaluated by plain composite Gauss–Legendre quadrature. $d\sigma/dT$ agrees
with a central difference of $\sigma$ to 2e-7 of $\sigma/T$.

<!-- documents: src/compton_multigroup/compton_multigroup_deterministic/compton_multigroup_deterministic.hpp, src/compton_multigroup/compton_multigroup_deterministic/compton_multigroup_deterministic.cpp, src/kernel_multipliers/bind/_compton_kernel_multipliers.cpp; at: 0820449 -->
