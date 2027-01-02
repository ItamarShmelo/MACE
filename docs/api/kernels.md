# Pointwise kernels

All classes are available as `compton_matrix.<name>`. Energies are in erg and
temperatures in K.

```python
import numpy as np
import compton_matrix as cm

kernel = cm.ComptonKernelSolver()

E = 10.0 * cm.kev
T = 5.0 * cm.kev_kelvin

r = kernel.sigma_E(E, 9.5 * cm.kev, 0.2, T)
print(r.value, r.estimated_rel_error)          # cm²/erg/sr, relative

d = kernel.dsigma_E_dT(E, 9.5 * cm.kev, 0.2, T)
print(d.value)                                 # cm²/erg/sr/K

E_prime = np.geomspace(5.0, 20.0, 50) * cm.kev
values, abs_errors = kernel.sigma_E_vec(E, E_prime, 0.2, T)
```

## Common methods

| Method | Returns |
|---|---|
| `sigma_E(E, E_prime, xi, T)` | `ComptonResult` with $\Sigma_E(E\to E', \xi; T)$ |
| `dsigma_E_dT(E, E_prime, xi, T)` | `ComptonResult` with $\partial\Sigma_E/\partial T$ |
| `sigma_E_vec(E, E_prime_arr, xi, T)` | `(values, errors)`, two arrays |
| `dsigma_E_dT_vec(E, E_prime_arr, xi, T)` | the same for $\partial\Sigma_E/\partial T$ |
| `sigma_E_and_dsigma_E_dT(E, E_prime, xi, T)` | pair of `ComptonResult`; the three solvers only |

| Parameter | Meaning | Range |
|---|---|---|
| `E` | energy of the incident photon [erg] | finite, > 0 |
| `E_prime` | energy of the scattered photon [erg] | finite, > 0 |
| `E_prime_arr` | one-dimensional array of such energies | |
| `xi` | cosine $\xi$ of the scattering angle | $-1 < \xi < 1$ and $1 - \xi \ge 10^{-14}$ |
| `T` | electron temperature [K] | finite, > 0 |

The second array of the `_vec` methods is the **absolute** error. The definition
of the kernel is in [theory](../theory/kernel.md).

For `ComptonKernelSolver` and `ComptonKernelSeriesSolver`, `sigma_E` or
`dsigma_E_dT` alone costs as much as both values together.

## ComptonResult

| Attribute | Meaning |
|---|---|
| `value` | $\Sigma_E$ [$\mathrm{cm^2/erg/sr}$] or $\partial\Sigma_E/\partial T$ [$\mathrm{cm^2/erg/sr/K}$] |
| `estimated_abs_error` | in the unit of `value` |
| `estimated_rel_error` | relative to the magnitude of `value` |
| `terms_used` | number of terms; its meaning depends on the method, and it is 0 for quadrature |

The errors are [heuristic estimates](../algorithms/kernel_evaluation.md), not
bounds. If the value could not be computed, `value` is 0 and both errors are
exactly 1.

`ComptonPowerSeries` can also return the value 0 with a very large, finite relative error.
Its terms have then cancelled completely.

## Solvers

They choose a method for every point. See
[solver dispatch](../algorithms/solver_dispatch.md) for the rules and the
accuracy. All three derive from the abstract class `ComptonKernelSolverBase`, which is
what [`ComptonMultigroupKernel`](multigroup.md) accepts. To test for any solver, use
`isinstance(kernel, cm.ComptonKernelSolverBase)`; the solvers are not subclasses of each
other.

### `ComptonKernelSolver(*, verbose=False)`

The default: the two series and the rational kernel. With `verbose=True` it prints a
warning to stderr if a value fails. The argument must be given by name; anything else
raises `TypeError`.

Until commit f61d8d6 this class was called `ComptonKernelHybridSolver`, and
`ComptonKernelSolver` was the class below. Code that passes thresholds needs
`ComptonKernelSeriesSolver` now.

### `ComptonKernelSeriesSolver(...)`

The two series alone. Use it to check a result without the rational kernel.

| Parameter | Default | Meaning |
|---|---|---|
| `asymp_tau_alpha_threshold` | 0.035 | asymptotic series if $\tau\max(\alpha_+, \alpha_-)$ is below, power series otherwise |
| `power_series_self_tol` | 1e-7 | accept the power series in double if both reported relative errors are below |
| `asymp_self_tol` | 1e-7 | the same for the asymptotic series |
| `dd_power_series_self_tol` | 0.5 | accept a value of the power series in double-double |
| `dd_asymp_self_tol` | 0.5 | the same for the asymptotic series |
| `verbose` | `False` | print a warning to stderr if a value fails |

The arguments are not checked. A threshold much below 0.035 lets the power
series run where it can
[converge falsely](../algorithms/kernel_evaluation.md#power-series).

### `ComptonKernelApproximateSolver(verbose=False)`

Uses the fifth-order approximation where it is good enough for group matrices
with an error of 5%. Single points can be much worse. $\Sigma_E$ and
$\partial\Sigma_E/\partial T$ are computed separately, also by
`sigma_E_and_dsigma_E_dT`.

## Single methods

For comparisons and tests. They do not check whether they are suitable for the
point.

| Class | Constructor | Theory |
|---|---|---|
| `ComptonPowerSeries` | `(high_precision=False, eps_rel=1e-8, n_min=4, n_max=500)` | [series](../theory/series.md#power-series) |
| `ComptonKernelAsymptoticSeries` | `(high_precision=False, eps_rel=1e-8, n_min=4, n_max=200)` | [series](../theory/series.md#asymptotic-series) |
| `ComptonKernelRational` | `()` | [rational](../theory/rational.md) |
| `ComptonKernelApproximate` | `()` | [approximate](../theory/approximate.md) |
| `ComptonKernelQuadrature` | `(NL=64, form=QuadratureForm.PostIBP)` | [kernel](../theory/kernel.md#the-kernel-as-an-integral) |

| Parameter | Meaning |
|---|---|
| `high_precision` | sum in double-double |
| `eps_rel` | relative tolerance of the convergence test |
| `n_min` | first index at which the convergence test applies; the sum stops one index later at the earliest |
| `n_max` | largest number of terms (power series) or largest index (asymptotic series) |
| `NL` | number of quadrature points: 32, 64, 128 or 256 |
| `form` | `QuadratureForm.PostIBP` or `QuadratureForm.PreIBP`, the integral after or before integration by parts |

**Warning.** `ComptonPowerSeries` returns wrong values with a small reported error
when $\tau\max(\alpha_+, \alpha_-)$ is well below 0.035, that is, in cold gas. See the
[measurements](../algorithms/kernel_evaluation.md#power-series).

Both series classes also have `sigma_E_precision_check` and
`dsigma_E_dT_precision_check`, with the same four arguments. They return
$|v_{DD} - v_{double}|/|v_{DD}|$ as a number, the relative difference between the
values $v$ in the two precisions.

## Errors

| Situation | Solvers and `ComptonKernelApproximate` | `ComptonKernelQuadrature`, both series, `ComptonKernelRational` |
|---|---|---|
| Argument out of range | value 0, errors 1 | `ValueError` |
| Method fails to converge | value 0, errors 1 | `RuntimeError` |
| $\gamma$ or $\gamma' \ge 1$ (511 keV) | supported | `ValueError` from `ComptonKernelRational`, supported by the others |
| `NL` not supported | – | `ValueError` from the constructor |

With the solvers, compare `estimated_abs_error` with 1 to recognize a failure. A
value of 0 with an error of 0 is not a failure: the kernel is then too small for
a double.

<!-- documents: src/compton_kernel_solver/bind/_compton_kernels.cpp, src/compton_common/bind/_compton_common.cpp, src/utilities/bind_helpers.hpp; at: f61d8d6 -->
