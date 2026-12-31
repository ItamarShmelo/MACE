# MACE documentation

MACE computes the thermal Compton scattering kernel: the cross section for a
photon of energy $E$ to scatter to energy $E'$ through an angle with cosine
$\xi$, off free electrons in thermal equilibrium at temperature $T$. It then
integrates this kernel over energy groups and angle bins, which gives the
scattering matrices of a multigroup radiation-transport calculation. It also
computes the temperature derivatives of both.

The numerical code is C++23 in [src/](../src/). It is called from Python
through the package [compton_matrix](../python/compton_matrix/__init__.py).
Installation is described in the [project README](../README.md).

## Pages

Read the theory page of a topic first. The algorithm pages use its symbols, and
the API pages link back to both.

| Topic | Theory | How it is evaluated | How to call it |
|---|---|---|---|
| Pointwise kernel $\Sigma_E$ and $\partial\Sigma_E/\partial T$ | [kernel](theory/kernel.md) | [kernel evaluation](algorithms/kernel_evaluation.md), [special functions](algorithms/special_functions.md) | [kernels](api/kernels.md) |
| Two series for the kernel | [series](theory/series.md) | [kernel evaluation](algorithms/kernel_evaluation.md) | [kernels](api/kernels.md) |
| Rational (pole sum) kernel | [rational](theory/rational.md) | [kernel evaluation](algorithms/kernel_evaluation.md) | [kernels](api/kernels.md) |
| Fifth-order approximation | [approximate](theory/approximate.md) | [kernel evaluation](algorithms/kernel_evaluation.md) | [kernels](api/kernels.md) |
| Choosing between the methods | – | [solver dispatch](algorithms/solver_dispatch.md) | [kernels](api/kernels.md) |
| Group matrices $\sigma$ and $d\sigma/dT$ | [multigroup](theory/multigroup.md) | [multigroup quadrature](algorithms/multigroup_quadrature.md) | [multigroup](api/multigroup.md) |
| Spectral weights | [weights](theory/weights.md) | same page | [weights](api/weights.md) |
| Factors inside the group integral | [multigroup](theory/multigroup.md#multipliers) | – | [multipliers](api/multipliers.md) |
| Monte Carlo estimate of the matrices | [Monte Carlo](theory/monte_carlo.md) | [Monte Carlo sampling](algorithms/monte_carlo.md) | [Monte Carlo](api/monte_carlo.md) |
| Constants, quadrature rules, diagnostics | – | – | [utilities](api/utilities.md) |

Measured errors and what to do about them are in
[known_limitations.md](../known_limitations.md). Planned work is in
[todo.md](../todo.md).

## Which class to use

| Task | Class |
|---|---|
| $\Sigma_E$ or $\partial\Sigma_E/\partial T$ at a point, any energy | `ComptonKernelSolver` |
| A check that does not depend on the rational kernel | `ComptonKernelSeriesSolver` |
| Matrices for which errors of a few percent per entry are acceptable | `ComptonKernelApproximateSolver` |
| Group matrices $\sigma$ and $d\sigma/dT$ | `ComptonMultigroupKernel` with one of the three solvers above |
| An independent check of a matrix | `ComptonMonteCarloKernel` |

`ComptonPowerSeries`, `ComptonKernelAsymptoticSeries`, `ComptonKernelRational`,
`ComptonKernelApproximate` and `ComptonKernelQuadrature` each evaluate one
method. They are meant for comparisons. Some of them return wrong values
without an error outside their range; see [kernels](api/kernels.md).

## Units

| Quantity | Unit in every interface |
|---|---|
| Photon energies $E$, $E'$ and group boundaries | erg |
| Temperature $T$ | K |
| $\xi = \cos\theta$ | – |
| $\Sigma_E$ | $\mathrm{cm^2/erg}$ per steradian, per free electron |
| $\partial\Sigma_E/\partial T$ | the same, per K |
| $\sigma$, $d\sigma/dT$ | $\mathrm{cm^2}$, $\mathrm{cm^2/K}$, per free electron |

The matrices contain the factor $2\pi$ from the azimuthal angle, so $\Sigma_E$ is
differential in solid angle.

Multiply by the free-electron density for macroscopic coefficients. The
constants `kev` (erg per keV) and `kev_kelvin` (K per keV) convert from keV.

## Notation

These symbols have the same meaning on all pages.

| Symbol | Definition | Name in the code |
|---|---|---|
| $E$, $E'$ | energy of the incident and the scattered photon | `E`, `E_prime` (`Ep` in the multigroup code) |
| $\xi$ | cosine of the lab-frame scattering angle | `xi` |
| $m_ec^2$ | electron rest energy, 8.187105787993617e-07 erg | `me_c2` |
| $r_e^2$ | classical electron radius squared, $3\sigma_T/(8\pi)$ | `r_e2` |
| $\sigma_T$ | Thomson cross section, 6.65245873216e-25 $\mathrm{cm^2}$ | `sigma_thomson` |
| $k$ | Boltzmann constant, 1.380649e-16 erg/K | `k_boltz` |
| $\gamma$, $\gamma'$ | $E/(m_ec^2)$, $E'/(m_ec^2)$ | `gamma`, `gamma_p` |
| $\tau$ | $kT/(m_ec^2)$ | `tau` (`theta` in the Monte Carlo code) |
| $K_1$, $K_2$ | modified Bessel functions of the second kind | – |
| $\widetilde K_n(x)$ | $e^x K_n(x)$ | `scaled_K1`, `scaled_K2` |
| $\kappa(\tau)$ | $K_1(1/\tau)/K_2(1/\tau)$ | `kappa_ratio` |
| $E_m(x)$, $\widehat E_m(x)$ | exponential integral, $e^x E_m(x)$ | `ehat` |
| $g$, $g'$ | index of the incident and the scattered group | `g`, `gp` |

The kinematic symbols $a$, $s$, $q$, $\omega$, $\Delta$, $\lambda_+$,
$\rho_\pm$, $\alpha_\pm$ and $G$ are defined in
[kernel](theory/kernel.md#kinematic-quantities).

The comments in the code write the same formulas in Unicode, for example `λ₊` for
$\lambda_+$.

"Double" is IEEE binary64. "Double-double" (DD) is a sum of two doubles, with
about 32 significant digits, implemented in
[double_double.hpp](../src/utilities/double_double.hpp).

## References

- **KPB**: D. S. Kershaw, M. K. Prasad, J. D. Beason, *JQSRT* 36(4), 273–282
  (1986), [doi:10.1016/0022-4073(86)90050-6](https://doi.org/10.1016/0022-4073(86)90050-6).
  The source of the kernel formulas. Equation numbers "KPB Eq. (n)" refer to it.
- **MACE paper**: I. Giron, M. Krief, E. Steinberg,
  [arXiv:2610.25117](https://arxiv.org/abs/2610.25117) (2026). It writes
  $\mathcal K$ for $\Sigma_E$. The code has changed in some points since then;
  each page says where.
- **Multigroup Compton paper**: I. Giron, M. Krief, E. Steinberg, "Multigroup
  Radiation Diffusion with Compton Scattering on a Moving Mesh: Implementation in
  RICH and Application to Tidal Disruption Events", manuscript. It uses the
  matrices of MACE and derives the
  [energy-transfer multipliers](theory/multigroup.md#energy-transfer-multipliers).
- **Performance reports** on the `performance-analysis` branch:
  [steps](https://github.com/ItamarShmelo/MACE/blob/performance-analysis/benchmarks/PERFORMANCE_REPORT_STEPS.md),
  [rational kernel](https://github.com/ItamarShmelo/MACE/blob/performance-analysis/benchmarks/COMPTON_KERNEL_RATIONAL_REPORT.md),
  [approximate kernel](https://github.com/ItamarShmelo/MACE/blob/performance-analysis/benchmarks/COMPTON_KERNEL_APPROXIMATE_REPORT.md).
  They use the [old names](algorithms/solver_dispatch.md#why-it-is-the-default) of the
  solvers.

"Checked for these docs" marks a comparison that was run while writing them, with a
build of commit bf33ecc. The points on the [kernel](theory/kernel.md) page and all
Python examples were checked again at commit f61d8d6.

<!-- documents: src/utilities/units.hpp, python/compton_matrix/__init__.py; at: f61d8d6 -->
