# MACE

**Multigroup-Multiangle Integrated Thermal Compton Scattering Kernel**

MACE computes the exact thermal Compton scattering kernel and reduces it to
multigroup, angle-resolved redistribution matrices for radiation-transport
calculations. The numerical core is written in C++23 and exposed through
Python bindings.

## What MACE computes

For an incident-energy group $\Delta E_g$, scattered-energy group
$\Delta E_{g'}$, and angular bin $\Delta\xi_i$, MACE calculates

$$
\sigma_{g\rightarrow g',i}(T) = \frac{2\pi \int_{\Delta E_g} \int_{\Delta E_{g'}} \int_{\Delta\xi_i} w(E,T)\,\Sigma_E(E\rightarrow E',\xi;T) \,d\xi\,dE'\,dE}{\int_{\Delta E_g} w(E,T)\,dE}
$$

Here $\Sigma_E$ is the exact thermal Compton kernel and $w(E,T)$ is the
incident-spectrum weight. The factor $2\pi$ accounts for azimuthal symmetry.
The result is a group-to-group redistribution matrix, optionally resolved into
angular bins.

## Capabilities

- Pointwise thermal Compton kernels and temperature derivatives.
- Adaptive evaluation using convergent and asymptotic series and Kershaw's
  rational approximation.
- Deterministic multigroup and multiangle integration.
- Independent Monte Carlo matrix estimation.
- Full multigroup temperature derivatives, including the spectral weight and
  normalization terms.
- Planck, Wien, capped, and uniform spectral weights, plus angular and energy
  moment multipliers.
- Number-weighted photon-transfer multipliers for photon-number-conserving
  multigroup operators.

All cross sections are microscopic, per free electron. Multiply by the free
electron number density to obtain macroscopic coefficients.

## Online tables

The [MACE web interface](https://itamarshmelo.github.io/MACE-Website/) generates
tables from precomputed results without requiring a local installation.

## Installation

MACE requires Python 3.11 or newer, CMake 3.25 or newer, a C++23 compiler,
Boost, and optionally OpenMP.

```bash
uv sync
uv pip install -e .
```

The `planck_integral` build dependency is fetched over SSH, so the current
build configuration requires GitHub SSH access to that repository.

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

## Quick start

```python
import compton_matrix as MACE

boundaries = [0.1 * MACE.kev, 1.0 * MACE.kev, 10.0 * MACE.kev, 100.0 * MACE.kev]

kernel = MACE.ComptonKernelSolver()
weight = MACE.PlanckWeightFunction(
    cap_x=25.0,
    group_boundaries=boundaries,
)
multigroup = MACE.ComptonMultigroupKernel(
    energy_group_boundaries=boundaries,
    weight_function=weight,
)

sigma, dsigma_dT = multigroup.compute_sigma_and_dsigma_dT(
    kernel,
    num_angle_bins=4,
    T=10.0 * MACE.kev_kelvin,
)

print(sigma.shape)  # (3 incident groups, 3 scattered groups, 4 angle bins)
```

`dsigma_dT` is the full temperature derivative of `sigma`, including the
weight function. Both matrices come from one sweep over the quadrature points.
Going outward from the diagonal, groups after the first one whose `sigma`,
summed over angles, is below `cutoff_ratio` times the diagonal are skipped and
stay zero in both matrices. The default is 1e-8. Pass
`config=MACE.MGIntegrationConfig(cutoff_ratio=None)` to compute every group.

### Kernel solvers

A solver chooses a method for every point and returns the kernel and its
analytic temperature derivative together. `ComptonKernelSolver` is the default:

- At cold points it uses the asymptotic series. Where that series reports a
  relative error of 1e-7 or more for either value, even in double-double, and
  both photon energies are below the electron rest energy (about 511 keV), it
  also evaluates Kershaw's rational approximation of order 15, Eq. (38). It
  keeps, for each value, the result with the smaller reported error.
- At hotter points it uses the double-precision power series when the sum is
  short and both values pass the error check, and Eq. (38) for long sums and
  cancellation.
- If either photon energy reaches 511 keV, hot points use the double-precision
  power series alone.

Two other solvers can be passed to the multigroup integration in its place:

| Solver | Use |
|---|---|
| `ComptonKernelSeriesSolver` | A check that does not depend on Eq. (38). It uses only the two series, is slower at hot points, and has adjustable thresholds |
| `ComptonKernelApproximateSolver` | Matrices for which errors of a few percent per entry are acceptable |

**Changed names.** `ComptonKernelSolver` used to be the series solver, which is
now `ComptonKernelSeriesSolver`. The present default was called
`ComptonKernelHybridSolver`, a name that no longer exists. Code that passes
thresholds needs `ComptonKernelSeriesSolver`. Results of code that uses
`ComptonKernelSolver` can change slightly.

For pointwise comparisons, `ComptonKernelRational` evaluates Eq. (38)
directly, for photon energies below 511 keV. All of these classes support
`sigma_E`, `dsigma_E_dT` and their `_vec` variants. The solvers also have
`sigma_E_and_dsigma_E_dT`. See
[choosing the method](docs/algorithms/solver_dispatch.md) for the rules, the
reasons and the measured accuracy.

## Examples

The [`examples`](examples/) directory contains runnable demonstrations:

| Script | Demonstrates |
|---|---|
| `point_kernel.py` | Pointwise kernel and temperature derivative |
| `multigroup_matrix.py` | Deterministic angle-resolved matrices and full temperature derivatives |
| `monte_carlo_comparison.py` | Deterministic and Monte Carlo matrix comparison |

Run an example from the repository root:

```bash
uv run python examples/point_kernel.py
```

Plots and NumPy data files are written to `examples/output/`.

## Accuracy and known limitations

The default quadrature settings are not converged in every regime: in cold
material, single matrix entries for photons with E >> kT need a higher E-panel
order. See
[`known_limitations.md`](known_limitations.md) for the measured errors and the
settings to use, and [`todo.md`](todo.md) for planned fixes.

## Development

```bash
just test
just check
```

## Citing MACE

If you use MACE, please cite:

I. Giron, M. Krief, and E. Steinberg, "MACE: Multigroup-Multiangle Integrated
Thermal Compton Scattering Kernel," arXiv:2610.25117 (2026).
[arXiv:2610.25117](https://arxiv.org/abs/2610.25117)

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

## Reference

D. S. Kershaw, M. K. Prasad, and J. D. Beason, "A simple and fast method for
computing the relativistic Compton scattering kernel for radiative transfer,"
*Journal of Quantitative Spectroscopy and Radiative Transfer* 36(4), 273-282
(1986). [doi:10.1016/0022-4073(86)90050-6](https://doi.org/10.1016/0022-4073(86)90050-6)
