<div align="center">

# MACE

**Multigroup-Multiangle Integrated Thermal Compton Scattering Kernel**

Exact thermal Compton scattering for radiation transport:<br>
the pointwise kernel, its multigroup matrices, and their temperature derivatives.

[![Tests](https://github.com/ItamarShmelo/MACE/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/ItamarShmelo/MACE/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2610.25117-b31b1b)](https://arxiv.org/abs/2610.25117)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab)
![C++23](https://img.shields.io/badge/C%2B%2B-23-00599c)

[Installation](#installation) ·
[Quick start](#quick-start) ·
[Documentation](docs/README.md) ·
[Online tables](https://itamarshmelo.github.io/MACE-Website/) ·
[Citing](#citing-mace)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/kernel_map_dark.svg">
  <img src="docs/figures/kernel_map_light.svg" alt="Heat maps of the thermal Compton kernel for a 100 keV photon at electron temperatures of 0.5, 5 and 50 keV. The distribution around the Compton line of an electron at rest gets wider with temperature." width="100%">
</picture>

</div>

*The kernel for a 100 keV photon. In cold gas the scattered energy $E'$ follows the
Compton formula for an electron at rest (orange). The thermal motion of the electrons
spreads it out.*

## Overview

A photon that scatters off a hot electron changes both its direction and its energy.
Radiation-transport codes need the probability of each change, averaged over the
relativistic Maxwellian distribution of the electrons and over the energy groups and
angle bins of the simulation. MACE computes these averages from the exact kernel
$\Sigma_E(E\to E',\xi;T)$. For an incident group $\Delta E_g$, a scattered group
$\Delta E_{g'}$ and an angle bin $\Delta\xi_i$ it returns

$$
\sigma_{g\rightarrow g',i}(T) = \frac{2\pi \int_{\Delta E_g} \int_{\Delta E_{g'}} \int_{\Delta\xi_i} w(E,T)\,\Sigma_E(E\rightarrow E',\xi;T) \,d\xi\,dE'\,dE}{\int_{\Delta E_g} w(E,T)\,dE}
$$

where $w(E,T)$ is the spectral weight and $\xi=\cos\theta$. The numerical core is
written in C++23 and is called from Python.

**Features**

- **Pointwise kernel** $\Sigma_E$ and $\partial\Sigma_E/\partial T$, each with an error
  estimate. The solver chooses the best of three methods at every point.
- **Group matrices**, optionally resolved in angle, with quadrature panels that follow
  the Compton ridge. They run in parallel with OpenMP.
- **Full temperature derivatives** $d\sigma/dT$, including the spectral weight and its
  normalization, from the same sweep as $\sigma$.
- **Spectral weights**: Planck, Wien, their capped versions, and uniform.
- **Multipliers** for angular and energy moments, and for operators that conserve the
  photon number.
- **Independent Monte Carlo estimate** of every matrix.

No local installation is needed for standard tables. The
[web interface](https://itamarshmelo.github.io/MACE-Website/) generates them from
precomputed results.

## Gallery

### Spectra of scattered photons

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/spectra_dark.svg">
  <img src="docs/figures/spectra_light.svg" alt="Left: spectra of scattered photons for an incident energy of 10 keV at four temperatures from 0.1 to 100 keV, getting wider with temperature. Right: their temperature derivatives, negative at the center and positive in the wings." width="100%">
</picture>

A 10 keV photon, integrated over all angles. Heating the gas moves photons from the
center of the line to its wings, mostly to higher energies.

### Group matrices

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/matrices_dark.svg">
  <img src="docs/figures/matrices_light.svg" alt="Matrices with 60 groups from 1 to 1000 keV at temperatures of 1, 10 and 100 keV. The upper row shows the cross sections, the lower row their temperature derivatives." width="100%">
</picture>

60 groups from 1 to 1000 keV with a uniform weight: $\sigma_{g\to g'}$ (top) and its
temperature derivative (bottom). Above 100 keV the recoil pulls photons to lower
energies. At $kT=100$ keV softer photons gain energy from the electrons.

## Installation

MACE needs Python 3.11 or newer, CMake 3.25 or newer, a C++23 compiler (tested
with GCC 14 and 15) and Boost. OpenMP is optional.

```bash
git clone https://github.com/ItamarShmelo/MACE.git
cd MACE
uv sync
uv pip install -e .
```

The build downloads the
[`planck_integral`](https://github.com/menahemkrief/planck_integral) dependency from
GitHub.

<details>
<summary><b>Portable builds and older assemblers</b></summary>

The modules are compiled for the CPU of the machine that builds them and may not
run on a different type of CPU. For a build that runs on any x86-64 CPU, for
example a wheel to share, turn this off:

```bash
uv pip install -e . -C cmake.define.COMPTON_NATIVE=OFF
```

The native build is up to 15% faster. Results differ between the two by
rounding, at most about 1e-7 in a matrix element. See Step 12 of the
[performance report](https://github.com/ItamarShmelo/MACE/blob/performance-analysis/benchmarks/PERFORMANCE_REPORT_STEPS.md).

If a native build stops with `no such instruction: vmovw`, the assembler is
older than the CPU. Use a newer one (binutils 2.38 or later), or add
`-C cmake.define.CMAKE_CXX_FLAGS=-mno-avx512fp16`.

</details>

## Quick start

**The kernel at a point.** Energies are in erg and temperatures in K. `kev` and
`kev_kelvin` convert from keV.

```python
import compton_matrix as MACE

kernel = MACE.ComptonKernelSolver()

sigma_E, dsigma_E_dT = kernel.sigma_E_and_dsigma_E_dT(
    E=10.0 * MACE.kev,
    E_prime=9.5 * MACE.kev,
    xi=0.2,
    T=5.0 * MACE.kev_kelvin,
)
print(sigma_E.value, sigma_E.estimated_rel_error)  # cm²/erg/sr, relative error
```

**A group matrix.**

```python
import compton_matrix as MACE

boundaries = [0.1 * MACE.kev, 1.0 * MACE.kev, 10.0 * MACE.kev, 100.0 * MACE.kev]

multigroup = MACE.ComptonMultigroupKernel(
    energy_group_boundaries=boundaries,
    weight_function=MACE.PlanckWeightFunction(cap_x=25.0, group_boundaries=boundaries),
)
sigma, dsigma_dT = multigroup.compute_sigma_and_dsigma_dT(
    MACE.ComptonKernelSolver(),
    num_angle_bins=4,
    T=10.0 * MACE.kev_kelvin,
)
print(sigma.shape)  # (3 incident groups, 3 scattered groups, 4 angle bins)
```

- All cross sections are microscopic, in cm² per free electron. Multiply by the density
  of free electrons for macroscopic coefficients.
- Groups far from the diagonal, where `sigma` falls below 1e-8 of the diagonal, are
  skipped and stay zero. Pass `config=MACE.MGIntegrationConfig(cutoff_ratio=None)` to
  compute every group.

The [`examples`](examples/) directory has complete scripts with plots:

| Script | Shows |
|---|---|
| [`point_kernel.py`](examples/point_kernel.py) | The pointwise kernel and its temperature derivative |
| [`multigroup_matrix.py`](examples/multigroup_matrix.py) | Matrices resolved in angle, and their full temperature derivatives |
| [`monte_carlo_comparison.py`](examples/monte_carlo_comparison.py) | A deterministic matrix next to its Monte Carlo estimate |

```bash
uv run python examples/point_kernel.py   # writes to examples/output/
```

## Choosing a solver

No single method is fast and accurate everywhere. `ComptonKernelSolver`, the default,
chooses at every point between an asymptotic series, a convergent power series and the
rational approximation of Kershaw et al.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/methods_dark.svg">
  <img src="docs/figures/methods_light.svg" alt="Left: map of the method chosen by the solver. The asymptotic series is used below a temperature of about 20 keV, the rational kernel above it, and the power series above it at high photon energies. Right: share of points with an error above a given value; nearly all errors are below 1e-8." width="100%">
</picture>

*Left: the method used for $\Sigma_E$. Right: the errors at 100,000 random points in hot
gas, where a series in double-double precision serves as the reference.*

| Solver | When to use it |
|---|---|
| `ComptonKernelSolver` | The default, for all energies and temperatures |
| `ComptonKernelSeriesSolver` | A check that does not depend on the rational approximation. It uses only the two series, is slower in hot gas, and has adjustable thresholds |
| `ComptonKernelApproximateSolver` | Matrices for which errors of a few percent per entry are acceptable |

The rules and the reasons behind them are in
[choosing the method](docs/algorithms/solver_dispatch.md).

## Validation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/validation_dark.svg">
  <img src="docs/figures/validation_light.svg" alt="Left: total cross section against photon energy at four temperatures. The coldest curve lies on the Klein-Nishina formula. Right: three rows of a matrix at 20 keV, where Monte Carlo points lie on the deterministic result over five decades." width="100%">
</picture>

- **Cold limit.** At $kT = 0.1$ keV the total cross section agrees with the Klein–Nishina
  formula within 0.03% from 3 keV to 2 MeV.
- **Monte Carlo.** The deterministic matrix and an independent simulation with 64 million
  samples differ by 0.03% in total. This is statistical noise.
- **Pointwise.** At the 100,000 points shown above, 99.9% of the errors are below 3e-10
  for $\Sigma_E$ and below 4e-9 for its derivative.

Comparisons with published kernels, moments and mean free paths are in the
[paper](https://arxiv.org/abs/2610.25117).

**Known limitations.** The default quadrature settings are not converged in every regime.
In cold material, single matrix entries for photons with $E \gg kT$ need a higher order in
$E$. [`known_limitations.md`](known_limitations.md) lists the measured errors and the
settings to use, and [`todo.md`](todo.md) the planned fixes.

## Performance

Time for $\sigma$ and $d\sigma/dT$ together, with 8 angle bins, a Planck weight and the
default solver and settings, on 16 threads of an Intel Xeon Gold 6534:

| Groups, 0.1–1000 keV | $kT=1$ keV | $kT=10$ keV | $kT=100$ keV |
|---|---:|---:|---:|
| 16 | 0.25 s | 0.42 s | 1.1 s |
| 32 | 0.62 s | 1.3 s | 4.0 s |

Measured at commit `fe7b5c1`. See the
[performance report](https://github.com/ItamarShmelo/MACE/blob/performance-analysis/benchmarks/PERFORMANCE_REPORT_STEPS.md),
which uses the old name of the solver.

## Documentation

| | |
|---|---|
| [Overview](docs/README.md) | Map of the pages, units and notation |
| Theory | [Kernel](docs/theory/kernel.md) · [Series](docs/theory/series.md) · [Rational kernel](docs/theory/rational.md) · [Approximation](docs/theory/approximate.md) · [Multigroup](docs/theory/multigroup.md) · [Weights](docs/theory/weights.md) · [Monte Carlo](docs/theory/monte_carlo.md) |
| Algorithms | [Kernel evaluation](docs/algorithms/kernel_evaluation.md) · [Choosing the method](docs/algorithms/solver_dispatch.md) · [Special functions](docs/algorithms/special_functions.md) · [Multigroup quadrature](docs/algorithms/multigroup_quadrature.md) · [Monte Carlo sampling](docs/algorithms/monte_carlo.md) |
| API | [Kernels](docs/api/kernels.md) · [Group matrices](docs/api/multigroup.md) · [Weights](docs/api/weights.md) · [Multipliers](docs/api/multipliers.md) · [Monte Carlo](docs/api/monte_carlo.md) · [Utilities](docs/api/utilities.md) |

## Development

```bash
just setup   # install in editable mode
just test    # run the tests
just check   # lint, test and build the package
```

[GitHub Actions](.github/workflows/tests.yml) builds MACE and runs the tests and the Python
style checks for every pull request and every push to `master`.

`uv run python docs/figures/make_figures.py` draws the figures of this page again.

## Citing MACE

If you use MACE, please cite:

> I. Giron, M. Krief, and E. Steinberg, "MACE: Multigroup-Multiangle Integrated Thermal
> Compton Scattering Kernel," [arXiv:2610.25117](https://arxiv.org/abs/2610.25117) (2026).

```bibtex
@misc{giron2026mace,
  author        = {Giron, Itamar and Krief, Menahem and Steinberg, Elad},
  title         = {{MACE}: Multigroup-Multiangle Integrated Thermal Compton Scattering Kernel},
  year          = {2026},
  eprint        = {2610.25117},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM},
  url           = {https://arxiv.org/abs/2610.25117}
}
```

The kernel formulas follow D. S. Kershaw, M. K. Prasad, and J. D. Beason, "A simple and
fast method for computing the relativistic Compton scattering kernel for radiative
transfer," *Journal of Quantitative Spectroscopy and Radiative Transfer* 36(4), 273–282
(1986), [doi:10.1016/0022-4073(86)90050-6](https://doi.org/10.1016/0022-4073(86)90050-6).

## License

MACE is released under the [MIT License](LICENSE).
